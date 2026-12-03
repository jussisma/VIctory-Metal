#![cfg(any(windows, test, target_os = "macos"))]
//! Guest half of the xmem -> texture upload seam (ADR-069, texture half).
//!
//! A title can write a texture's contents into guest RAM (a mapped upload
//! heap, a `DStorage`-style CPU write) and then sample that texture. The host
//! registers the texture handle without a guest address, so the guest is the
//! only side that can name the bytes. This module turns one guest byte range
//! plus one destination subresource into the existing version 3
//! `CopyBufferToTexture` command:
//!
//! 1. [`register_guest_buffer`] resolves the range to a share allocation and
//!    registers it with the host (kind 2), exactly as a buffer binding does;
//! 2. [`plan_guest_texture_upload`] validates the range and computes the
//!    in-allocation byte offset, the pitch and the destination box;
//! 3. [`MetalProducer::copy_buffer_to_texture`] records the command, so the
//!    wire encoding is the one the producer already owns (no second framing);
//! 4. the producer's own [`WireV3Sink`] submission carries it.
//!
//! Nothing here reads the guest bytes: the host performs the copy from the
//! registered share file. An unregistered or unrepresentable range is a named
//! [`GuestTextureUploadError`], never a silent skip.

use victory_metal::wire::Reply;
use victory_metal::wire_v3::TextureSubresource;

use crate::native_metal::bindings::{GuestRange, PAGE};
use crate::native_metal::producer::{MetalProducer, ProducerError, ResourceId, WireV3Sink};
use crate::native_metal::queue::{BufferRegistrationError, register_guest_buffer};

/// One guest CPU-written texture upload.
///
/// `guest_address` is the GPU virtual address of the first source row and
/// `guest_len` its byte extent; both name a range the installed
/// [`GuestRangeResolver`](crate::native_metal::bindings::GuestRangeResolver)
/// can resolve. `destination` is the host-registered texture allocation and
/// the exact mip/slice the box writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestTextureUpload {
    /// Guest GPU virtual address of the first source row; never zero.
    pub guest_address: u64,
    /// Byte length of the pitched source data; never zero.
    pub guest_len: u64,
    /// Command-list identity the upload is submitted under.
    pub list_id: u64,
    /// Command-list generation; never zero.
    pub list_generation: u32,
    /// Destination texture subresource.
    pub destination: TextureSubresource,
    /// Source row pitch in bytes; never zero.
    pub bytes_per_row: u32,
    /// Destination box size in texels; every component nonzero and depth 1.
    pub extent: [u32; 3],
    /// Destination box origin in texels.
    pub origin: [u32; 3],
}

/// The validated shape of one guest upload, before any command exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestTextureUploadPlan {
    /// Share allocation id the source range resolved to.
    pub allocation_id: u64,
    /// Allocation generation the host registered.
    pub generation: u32,
    /// Byte offset of the first source row inside the share allocation.
    pub source_offset: u64,
    /// Source row pitch in bytes.
    pub bytes_per_row: u32,
    /// Destination box size in texels.
    pub extent: [u32; 3],
    /// Destination box origin in texels.
    pub origin: [u32; 3],
    /// Destination texture subresource.
    pub destination: TextureSubresource,
}

/// Why a guest texture upload could not be planned or issued.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuestTextureUploadError {
    /// The guest range names no registered share allocation.
    UnregisteredRange {
        /// Guest GPU virtual address the upload named.
        address: u64,
        /// Byte length the upload named.
        len: u64,
    },
    /// The range or box cannot be carried as one pitched copy.
    InvalidRange(&'static str),
    /// The share allocation could not be registered with the host.
    Registration(BufferRegistrationError),
    /// The producer or its sink refused the copy.
    Producer(ProducerError),
}

impl std::fmt::Display for GuestTextureUploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnregisteredRange { address, len } => write!(
                f,
                "guest upload 0x{address:x}+{len} does not resolve to a registered share allocation"
            ),
            Self::InvalidRange(why) => write!(f, "guest upload cannot be carried: {why}"),
            Self::Registration(error) => write!(f, "{error}"),
            Self::Producer(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GuestTextureUploadError {}

impl GuestTextureUploadError {
    /// The fixed census reason this refusal is counted under.
    ///
    /// The vocabulary lives in [`crate::list::census::UploadRefusal`] so one
    /// cumulative line can say *why* every refused upload was refused: Boot
    /// #48 carried three refusals and no name for any of them.
    pub(crate) fn refusal(&self) -> crate::list::census::UploadRefusal {
        use crate::list::census::UploadRefusal as Reason;
        match self {
            Self::UnregisteredRange { .. } => Reason::NoXmemBacking,
            Self::InvalidRange(why) => invalid_range_reason(why),
            Self::Registration(error) => registration_reason(error),
            Self::Producer(_) => Reason::ProducerRefused,
        }
    }
}

/// The census name of one [`GuestTextureUploadError::InvalidRange`] reason.
fn invalid_range_reason(why: &'static str) -> crate::list::census::UploadRefusal {
    use crate::list::census::UploadRefusal as Reason;
    match why {
        "the guest upload address is zero" => Reason::ZeroAddress,
        "the guest upload byte range is empty" => Reason::ZeroLength,
        "the guest upload row pitch is zero" => Reason::ZeroPitch,
        "the guest upload box has a zero extent" => Reason::ZeroExtent,
        "a guest upload covers exactly one destination depth slice" => Reason::DepthNotOne,
        "the destination texture identity is zero" => Reason::DestinationUnbound,
        "the guest range leaves the backing window it resolved to" => Reason::SizeExceedsRange,
        "the guest upload offset is not 4-byte aligned" => Reason::OffsetMisaligned,
        "the guest upload range overflows" | "the guest upload offset overflows" => {
            Reason::RangeOverflow
        }
        _ => Reason::RangeInvalid,
    }
}

/// The census name of one failed share registration.
///
/// A missing share file is `no-xmem-backing`; a share table that knows the
/// range but refuses it is split into the two measured share-table reasons:
/// `fragmented-xmem` (a page-index jump inside one allocation) and
/// `fragmented-foreign-page` (a page with no share file), plus
/// `backend-committed` (memory this backend committed with no host-visible
/// backing). The longer spelling is matched first because both carry the
/// fixed "contiguous" word.
fn registration_reason(
    error: &BufferRegistrationError,
) -> crate::list::census::UploadRefusal {
    use crate::list::census::UploadRefusal as Reason;
    use crate::native_metal::bindings::ResolveError;
    match error {
        BufferRegistrationError::NoResolver => Reason::NoResolver,
        BufferRegistrationError::InvalidBinding { .. } => Reason::RangeInvalid,
        BufferRegistrationError::Unresolved { reason, .. } => match reason {
            ResolveError::Unmapped { .. } => Reason::NoXmemBacking,
            // The share provider reports a fragmented allocation as
            // `Invalid("... not one contiguous shared allocation ...")` and
            // committed title memory as `Unsupported("... host-visible ...")`.
            // A page with no share file is the longer fragmented spelling.
            ResolveError::Unsupported(why) | ResolveError::Invalid(why)
                if why.contains("no share file") =>
            {
                Reason::FragmentedForeignPage
            }
            ResolveError::Unsupported(why) | ResolveError::Invalid(why)
                if why.contains("contiguous") =>
            {
                Reason::FragmentedXmem
            }
            ResolveError::Unsupported(why) | ResolveError::Invalid(why)
                if why.contains("host-visible") =>
            {
                Reason::BackendCommitted
            }
            ResolveError::Unsupported(_) => Reason::RangeNotShared,
            ResolveError::Invalid(_) | ResolveError::Retain(_) | ResolveError::Retire(_) => {
                Reason::RangeInvalid
            }
        },
        BufferRegistrationError::InvalidRange { reason, .. } => {
            if reason.contains("no backing bytes") {
                Reason::NoXmemBacking
            } else {
                Reason::RangeInvalid
            }
        }
        BufferRegistrationError::ShareDirectory(_)
        | BufferRegistrationError::MissingShareBacking { .. }
        | BufferRegistrationError::EmptyShareBacking { .. } => Reason::NoXmemBacking,
        BufferRegistrationError::Decreasing { .. } => Reason::RangeInvalid,
        BufferRegistrationError::Queue(_) => Reason::ProducerRefused,
    }
}

impl From<BufferRegistrationError> for GuestTextureUploadError {
    fn from(error: BufferRegistrationError) -> Self {
        Self::Registration(error)
    }
}

impl From<ProducerError> for GuestTextureUploadError {
    fn from(error: ProducerError) -> Self {
        Self::Producer(error)
    }
}

/// Validates one guest upload against the registered range it resolved to.
///
/// `None` is the unregistered case: the guest range did not resolve to a share
/// allocation, so no submission could name it. The in-allocation offset is
/// `byte_offset + (address & (PAGE - 1))`, the same relation a root buffer view
/// uses, so an unaligned address stays exact. An unaligned offset is legal:
/// a placed-footprint row or a boxed `CopyTextureRegion` may start on a 16-bit
/// boundary, and the host re-aligns it through a staging buffer when it
/// encodes the copy (Cycle 53).
pub fn plan_guest_texture_upload(
    range: Option<&GuestRange>,
    request: &GuestTextureUpload,
) -> Result<GuestTextureUploadPlan, GuestTextureUploadError> {
    let Some(range) = range else {
        return Err(GuestTextureUploadError::UnregisteredRange {
            address: request.guest_address,
            len: request.guest_len,
        });
    };
    if request.guest_address == 0 {
        return Err(GuestTextureUploadError::InvalidRange(
            "the guest upload address is zero",
        ));
    }
    if request.guest_len == 0 {
        return Err(GuestTextureUploadError::InvalidRange(
            "the guest upload byte range is empty",
        ));
    }
    if request.bytes_per_row == 0 {
        return Err(GuestTextureUploadError::InvalidRange(
            "the guest upload row pitch is zero",
        ));
    }
    if request.extent.contains(&0) {
        return Err(GuestTextureUploadError::InvalidRange(
            "the guest upload box has a zero extent",
        ));
    }
    if request.extent[2] != 1 {
        return Err(GuestTextureUploadError::InvalidRange(
            "a guest upload covers exactly one destination depth slice",
        ));
    }
    if request.destination.allocation_id == 0 || request.destination.generation == 0 {
        return Err(GuestTextureUploadError::InvalidRange(
            "the destination texture identity is zero",
        ));
    }

    let within = request.guest_address & (PAGE - 1);
    let end =
        within
            .checked_add(request.guest_len)
            .ok_or(GuestTextureUploadError::InvalidRange(
                "the guest upload range overflows",
            ))?;
    if end > range.size {
        return Err(GuestTextureUploadError::InvalidRange(
            "the guest range leaves the backing window it resolved to",
        ));
    }
    let source_offset =
        range
            .byte_offset
            .checked_add(within)
            .ok_or(GuestTextureUploadError::InvalidRange(
                "the guest upload offset overflows",
            ))?;

    Ok(GuestTextureUploadPlan {
        allocation_id: range.allocation_id,
        generation: range.generation,
        source_offset,
        bytes_per_row: request.bytes_per_row,
        extent: request.extent,
        origin: request.origin,
        destination: request.destination,
    })
}

/// The validated source shape of one D3D12 placed-footprint upload.
///
/// `source_offset` is the **in-allocation** byte offset of the first source
/// row: the share range's own page offset plus the footprint/box offset. The
/// wire copy names an allocation id and an offset inside it, never a guest
/// resource offset, so a resource placed partway into a share file keeps its
/// exact bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferFootprintUpload {
    /// In-allocation byte offset of the first source row.
    pub source_offset: u64,
    /// Source row pitch in bytes.
    pub bytes_per_row: u32,
    /// Copy box size in texels; depth is always one.
    pub extent: [u32; 3],
    /// Destination box origin in texels.
    pub origin: [u32; 3],
}

/// Lowers a guest `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` source into the one
/// pitched copy Wire v3 carries.
///
/// `range` is the share window resolved for `guest_address + footprint_offset`;
/// `guest_address` is the buffer resource's guest GPU address. The returned
/// offset is `window_offset(range, guest_address + footprint_offset) + first
/// row`, i.e. inside the named share allocation, so a buffer placed at a
/// nonzero share offset lands at its real bytes. A box outside the footprint,
/// a depth other than one, or a box outside the destination subresource is
/// refused by name and never approximated.
#[allow(clippy::too_many_arguments)]
pub fn plan_buffer_footprint_upload(
    range: &GuestRange,
    guest_address: u64,
    footprint_offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
    destination_extent: [u32; 3],
    destination_origin: [u32; 3],
    source_box: Option<[u32; 6]>,
) -> Result<BufferFootprintUpload, &'static str> {
    if row_pitch == 0 || width == 0 || height == 0 || depth == 0 {
        return Err("CopyTextureRegion: an empty buffer footprint");
    }
    let footprint = crate::resource::PlacedFootprint {
        offset: footprint_offset,
        format,
        width,
        height,
        depth,
        row_pitch,
    };
    let (at, size) = match source_box {
        Some([left, top, front, right, bottom, back]) => {
            let (Some(width), Some(height), Some(depth)) = (
                right.checked_sub(left),
                bottom.checked_sub(top),
                back.checked_sub(front),
            ) else {
                return Err("CopyTextureRegion: an inverted buffer-upload box");
            };
            ([left, top, front], [width, height, depth])
        }
        None => ([0, 0, 0], [width, height, depth]),
    };
    if size.contains(&0) {
        return Err("CopyTextureRegion: an empty buffer-upload box");
    }
    if size[2] != 1 {
        return Err("CopyTextureRegion: a buffer upload of more than one depth slice");
    }
    let rows = footprint
        .rows(at, size)
        .ok_or("CopyTextureRegion: the upload box is outside its footprint")?;
    let Some(&(first, _)) = rows.first() else {
        return Err("CopyTextureRegion: the upload box is outside its footprint");
    };
    let upload_address = guest_address
        .checked_add(footprint_offset)
        .ok_or("CopyTextureRegion: the upload address overflows")?;
    let base = crate::native_metal::queue::window_offset(range, upload_address)
        .ok_or("CopyTextureRegion: the upload offset overflows")?;
    let source_offset = base
        .checked_add(first)
        .ok_or("CopyTextureRegion: the upload offset overflows")?;
    for ((start, extent), limit) in destination_origin.into_iter().zip(size).zip(destination_extent)
    {
        if start.checked_add(extent).is_none_or(|end| end > limit) {
            return Err("CopyTextureRegion: the upload box is outside its destination subresource");
        }
    }
    Ok(BufferFootprintUpload {
        source_offset,
        bytes_per_row: row_pitch,
        extent: size,
        origin: destination_origin,
    })
}

/// Plans one upload and records it on a producer that is already recording a
/// list's commands (ADR-069, the command-list bind path).
///
/// Unlike [`upload_guest_texture_range`], which owns a producer and submits it
/// immediately, this appends the `CopyBufferToTexture` to `producer`'s stream:
/// a texture bind must upload before the draw or copy that samples it, inside
/// the same list submission. The source range is registered first (idempotent
/// for a range another bind already registered), exactly as the standalone
/// upload does.
pub fn record_guest_texture_upload(
    producer: &mut MetalProducer,
    request: &GuestTextureUpload,
) -> Result<GuestTextureUploadPlan, GuestTextureUploadError> {
    let range = register_guest_buffer(request.guest_address, request.guest_len)?;
    let plan = plan_guest_texture_upload(Some(&range), request)?;
    let source = ResourceId::new(plan.allocation_id, plan.generation)?;
    producer.copy_buffer_to_texture(
        source,
        plan.destination,
        plan.source_offset,
        plan.bytes_per_row,
        plan.extent,
        plan.origin,
    )?;
    Ok(plan)
}

/// Records and submits one upload for an already registered range.
///
/// This is the seam the tests drive directly: it does no resolution, so a
/// recorded sink sees exactly the version 3 submission the producer builds.
fn submit_resolved_upload<S: WireV3Sink + ?Sized>(
    sink: &mut S,
    range: &GuestRange,
    request: &GuestTextureUpload,
) -> Result<Reply, GuestTextureUploadError> {
    let plan = plan_guest_texture_upload(Some(range), request)?;
    let source = ResourceId::new(plan.allocation_id, plan.generation)?;
    let mut producer = MetalProducer::new(request.list_id, request.list_generation)?;
    producer.copy_buffer_to_texture(
        source,
        plan.destination,
        plan.source_offset,
        plan.bytes_per_row,
        plan.extent,
        plan.origin,
    )?;
    // `MetalProducer::submit` already maps a non-`Ok` host status to
    // `ProducerError::SinkRejected`; no second status check belongs here.
    producer
        .submit(sink)
        .map_err(GuestTextureUploadError::Producer)
}

/// Resolves a guest byte range and submits one buffer -> texture copy.
///
/// The share allocation is registered first (idempotent for a range another
/// bind already registered), then the copy is recorded through the producer
/// and carried by `sink`. The host performs the copy from the share file, so
/// this function never dereferences `guest_address`.
pub fn upload_guest_texture_range<S: WireV3Sink + ?Sized>(
    sink: &mut S,
    request: &GuestTextureUpload,
) -> Result<Reply, GuestTextureUploadError> {
    let range = register_guest_buffer(request.guest_address, request.guest_len)?;
    submit_resolved_upload(sink, &range, request)
}

/// One validated texture -> buffer readback.
///
/// `destination_offset` is the in-footprint byte offset of the first row, so a
/// caller that names the footprint's own base as the share window adds only
/// this value. `needed` is the exact byte span from the footprint start through
/// the final copied row: a destination buffer shorter than that cannot hold the
/// readback and is refused, never truncated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureReadbackPlan {
    /// In-footprint byte offset of the first destination row.
    pub destination_offset: u64,
    /// Exact bytes the footprint's copied rows span, from its start.
    pub needed: u64,
    /// Destination row pitch in bytes.
    pub bytes_per_row: u32,
    /// Source box origin in texels.
    pub source_origin: [u32; 3],
    /// Copied box size in texels.
    pub extent: [u32; 3],
}

/// Validates one texture -> buffer readback against the live source extent and
/// the title's destination footprint.
///
/// D3D12 semantics: a null source box is the whole source subresource and a
/// present box is `[left, top, front, right, bottom, back]` **inside** that
/// subresource. `destination_origin` is the destination footprint texel the box
/// starts at. The destination pitch must be at least one source row and a
/// multiple of the format's texel (or block) size, and the box must fit both
/// the source subresource and the destination footprint. Every refusal is a
/// fixed name; nothing is rounded, truncated or zero-filled.
pub fn plan_texture_readback(
    source_extent: [u32; 3],
    source_format: u32,
    footprint_format: u32,
    footprint_width: u32,
    footprint_height: u32,
    row_pitch: u32,
    footprint_offset: u64,
    destination_len: u64,
    destination_origin: [u32; 3],
    source_box: Option<[u32; 6]>,
) -> Result<TextureReadbackPlan, &'static str> {
    let footprint = crate::resource::PlacedFootprint {
        offset: 0,
        format: footprint_format,
        width: footprint_width,
        height: footprint_height,
        depth: 1,
        row_pitch,
    };
    if footprint.format != source_format {
        return Err("CopyTextureRegion: a readback footprint format differs from its source");
    }
    if footprint.row_pitch == 0 || footprint.width == 0 || footprint.height == 0 {
        return Err("CopyTextureRegion: an empty readback footprint");
    }
    let (source_origin, extent) = decode_texture_box(source_extent, source_box)?;
    // One array slice (or one 3D image) per readback, matching the host blit.
    if extent[2] != 1 {
        return Err("CopyTextureRegion: a readback of more than one depth slice");
    }
    if destination_origin[2] != 0 {
        return Err("CopyTextureRegion: a readback destination starts on a depth slice");
    }
    for (start, size, limit) in [
        (
            destination_origin[0],
            extent[0],
            footprint.width,
        ),
        (
            destination_origin[1],
            extent[1],
            footprint.height,
        ),
    ] {
        if start.checked_add(size).is_none_or(|end| end > limit) {
            return Err("CopyTextureRegion: the readback box leaves its destination footprint");
        }
    }
    let (element, block) = crate::resource::element(footprint.format)
        .ok_or("CopyTextureRegion: a readback footprint format has no texel size")?;
    let row_blocks = u64::from(extent[0]).div_ceil(block);
    let row_bytes = row_blocks
        .checked_mul(element)
        .ok_or("CopyTextureRegion: the readback row overflows")?;
    let pitch = u64::from(footprint.row_pitch);
    if pitch < row_bytes {
        return Err("CopyTextureRegion: the readback row pitch is smaller than one row");
    }
    if !pitch.is_multiple_of(element) {
        return Err("CopyTextureRegion: the readback row pitch is misaligned for its format");
    }
    // `rows` yields the exact first-row offset (which includes the X origin's
    // texel bytes) and the last row's extent, so a pitched copy from that
    // offset reads only bytes the footprint owns.
    let rows = footprint
        .rows([destination_origin[0], destination_origin[1], 0], extent)
        .ok_or("CopyTextureRegion: the readback box leaves its destination footprint")?;
    let first = rows
        .first()
        .copied()
        .ok_or("CopyTextureRegion: an empty readback box")?;
    let last = rows
        .last()
        .copied()
        .ok_or("CopyTextureRegion: an empty readback box")?;
    let needed = last
        .0
        .checked_add(last.1)
        .ok_or("CopyTextureRegion: the readback range overflows")?;
    if footprint_offset
        .checked_add(needed)
        .is_none_or(|end| end > destination_len)
    {
        return Err("CopyTextureRegion: the readback footprint is outside its buffer");
    }
    Ok(TextureReadbackPlan {
        destination_offset: first.0,
        needed,
        bytes_per_row: footprint.row_pitch,
        source_origin,
        extent,
    })
}

/// One validated texture -> texture region copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureRegionBox {
    /// Source box origin inside the source subresource.
    pub source_origin: [u32; 3],
    /// Destination box origin inside the destination subresource.
    pub destination_origin: [u32; 3],
    /// Copied box size in texels.
    pub size: [u32; 3],
}

/// Decodes a `CopyTextureRegion` source box against the source subresource.
///
/// A null box is the whole source subresource. A present box is
/// `[left, top, front, right, bottom, back]` **inside** that subresource, so
/// the source origin is the box's left/top/front and the size is its extent.
/// Conflating the destination offset with the source origin (the pre-Cycle-74
/// shape) silently read the wrong texels and refused valid boxes whose
/// destination X/Y was nonzero, because it checked `dest.x + size` against the
/// *source* extent instead of the box's own `right`.
pub fn decode_texture_box(
    source_extent: [u32; 3],
    source_box: Option<[u32; 6]>,
) -> Result<([u32; 3], [u32; 3]), &'static str> {
    let (origin, size) = match source_box {
        Some([left, top, front, right, bottom, back]) => {
            let (Some(width), Some(height), Some(depth)) = (
                right.checked_sub(left),
                bottom.checked_sub(top),
                back.checked_sub(front),
            ) else {
                return Err("CopyTextureRegion: an inverted source box");
            };
            ([left, top, front], [width, height, depth])
        }
        None => ([0, 0, 0], source_extent),
    };
    if size.contains(&0) {
        return Err("CopyTextureRegion: an empty source box");
    }
    for (start, extent, limit) in [
        (origin[0], size[0], source_extent[0]),
        (origin[1], size[1], source_extent[1]),
        (origin[2], size[2], source_extent[2]),
    ] {
        if start.checked_add(extent).is_none_or(|end| end > limit) {
            return Err("CopyTextureRegion: source box outside its subresource");
        }
    }
    Ok((origin, size))
}

/// Plans one texture -> texture region copy: the source box against its own
/// subresource, the destination origin against the destination subresource.
pub fn plan_texture_region_box(
    source_extent: [u32; 3],
    destination_extent: [u32; 3],
    destination_origin: [u32; 3],
    source_box: Option<[u32; 6]>,
    block_to_texel: bool,
) -> Result<TextureRegionBox, &'static str> {
    let (source_origin, size) = decode_texture_box(source_extent, source_box)?;
    let destination_size = if block_to_texel {
        [size[0].div_ceil(4), size[1].div_ceil(4), size[2]]
    } else {
        size
    };
    for (start, extent, limit) in [
        (destination_origin[0], destination_size[0], destination_extent[0]),
        (destination_origin[1], destination_size[1], destination_extent[1]),
        (destination_origin[2], destination_size[2], destination_extent[2]),
    ] {
        if start.checked_add(extent).is_none_or(|end| end > limit) {
            return Err("CopyTextureRegion: destination box outside its subresource");
        }
    }
    Ok(TextureRegionBox {
        source_origin,
        destination_origin,
        size,
    })
}

/// Exact bytes one footprint spans, as a `usize` length for a staging ring.
pub(crate) fn upload_ring_len(
    footprint: &crate::resource::PlacedFootprint,
) -> Result<usize, &'static str> {
    upload_ring_len_fields(
        footprint.format,
        footprint.width,
        footprint.height,
        footprint.depth,
        footprint.row_pitch,
    )
}

/// [`upload_ring_len`] for a caller that has only the footprint's fields (a
/// test or an encoder that already decoded them).
pub fn upload_ring_len_fields(
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
) -> Result<usize, &'static str> {
    let footprint = crate::resource::PlacedFootprint {
        offset: 0,
        format,
        width,
        height,
        depth,
        row_pitch,
    };
    let bytes = footprint
        .bytes()
        .ok_or("CopyTextureRegion: an upload footprint's format")?;
    usize::try_from(bytes).map_err(|_| "CopyTextureRegion: the upload footprint exceeds usize")
}

/// Copies exactly `ring.len()` source bytes into the ring, never zero-filling
/// and never reading past the source.
///
/// This is the whole fallback copy: the ring is sized to the footprint's exact
/// `needed` bytes, so the destination pitches and row layout are unchanged and
/// a short source is a named refusal instead of a partly-copied ring.
pub fn stage_upload_ring(ring: &mut [u8], source: &[u8]) -> Result<(), &'static str> {
    if source.len() < ring.len() {
        return Err("CopyTextureRegion: the upload source is shorter than its footprint");
    }
    ring.copy_from_slice(&source[..ring.len()]);
    Ok(())
}

/// Why a guest upload could not be staged into a share-backed ring.
#[derive(Debug)]
pub enum UploadStagingError {
    /// No share directory is configured, so no host-visible file can be made.
    NoShareDirectory,
    /// The share directory could not be scanned or opened.
    Directory(String),
    /// A share file could not be created.
    Create(String),
    /// The staged bytes could not be written or the file could not be sized.
    Write(String),
    /// An empty footprint is not an upload.
    Empty,
    /// The host refused the new allocation registration.
    Registration(BufferRegistrationError),
}

impl std::fmt::Display for UploadStagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoShareDirectory => {
                write!(f, "no VICTORY_METAL_SHARE_DIR for the upload ring")
            }
            Self::Directory(error) | Self::Create(error) | Self::Write(error) => {
                write!(f, "{error}")
            }
            Self::Empty => write!(f, "an empty upload footprint is not an upload"),
            Self::Registration(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for UploadStagingError {}

impl UploadStagingError {
    /// The fixed census/refusal name this staging failure is counted under.
    pub(crate) fn refusal(&self) -> &'static str {
        match self {
            Self::NoShareDirectory => "the upload ring has no share directory",
            Self::Directory(_) => "the upload ring's share directory could not be scanned",
            Self::Create(_) => "the upload ring's share file could not be created",
            Self::Write(_) => "the upload ring's share file could not be written",
            Self::Empty => "an empty upload footprint is not an upload",
            Self::Registration(_) => "the upload ring allocation was refused by the host",
        }
    }
}

/// Creates a share-backed allocation holding exactly `bytes` and registers it
/// with the live host session, returning the in-allocation range it names.
///
/// The guest's committed staging memory has no host-visible share backing, so
/// the direct range registration cannot name it. This is the fallback transport
/// for exactly that class: the bytes are written once into a fresh share file
/// (the same mechanism the launcher's own allocations use), the file is
/// registered through the existing kind 2 path, and the wire copy then names
/// that allocation. The allocation id is the next free share id, so the id
/// ordering the host enforces is preserved and the share provider's own
/// `create_new` file naming skips it rather than colliding with it.
///
/// Each call creates a distinct allocation: a ring cannot be rewritten until
/// the GPU completion of the submission that reads it, and the guest has no
/// per-allocation release frame, so reuse would risk a torn upload. The cost is
/// one small share file per fallback upload, the class the boot measured at
/// most a few per world load.
#[cfg(windows)]
pub fn stage_share_backed_upload(bytes: &[u8]) -> Result<GuestRange, UploadStagingError> {
    if bytes.is_empty() {
        return Err(UploadStagingError::Empty);
    }
    let shares = crate::native_metal::pso::shares_up_to(u64::MAX)
        .map_err(UploadStagingError::Directory)?;
    let mut next = shares
        .iter()
        .map(|(id, _)| *id)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| UploadStagingError::Create("the share id space is exhausted".to_string()))?;
    // The share provider increments its own counter and skips an existing
    // name, so claiming the next free id here cannot steal a later section.
    for _ in 0..64 {
        let path = crate::native_metal::pso::allocation_path(next)
            .ok_or(UploadStagingError::NoShareDirectory)?;
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                use std::io::Write;
                let written = file
                    .write_all(bytes)
                    .and_then(|()| file.flush())
                    .and_then(|()| file.set_len(bytes.len() as u64));
                if let Err(error) = written {
                    drop(file);
                    let _ = std::fs::remove_file(&path);
                    return Err(UploadStagingError::Write(format!(
                        "{}: {error}",
                        path.display()
                    )));
                }
                drop(file);
                crate::native_metal::queue::register_allocation_entry(next)
                    .map_err(UploadStagingError::Registration)?;
                return Ok(GuestRange {
                    allocation_id: next,
                    generation: 1,
                    byte_offset: 0,
                    size: bytes.len() as u64,
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                next = next.checked_add(1).ok_or_else(|| {
                    UploadStagingError::Create("the share id space is exhausted".to_string())
                })?;
            }
            Err(error) => {
                return Err(UploadStagingError::Create(format!(
                    "{}: {error}",
                    path.display()
                )));
            }
        }
    }
    Err(UploadStagingError::Create(
        "no free share file name after 64 attempts".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_metal::producer::RecordingSink;
    use victory_metal::wire::ReplyStatus;
    use victory_metal::wire_v3::CommandV3;

    const ALLOCATION: u64 = 7;

    fn registered(byte_offset: u64) -> GuestRange {
        GuestRange {
            allocation_id: ALLOCATION,
            generation: 1,
            byte_offset,
            size: PAGE,
        }
    }

    fn request(address: u64, len: u64) -> GuestTextureUpload {
        GuestTextureUpload {
            guest_address: address,
            guest_len: len,
            list_id: 3,
            list_generation: 1,
            destination: TextureSubresource {
                allocation_id: 11,
                generation: 1,
                mip_level: 2,
                slice: 1,
            },
            bytes_per_row: 256,
            extent: [4, 4, 1],
            origin: [1, 2, 0],
        }
    }

    #[test]
    fn an_unregistered_guest_range_is_refused_by_name() {
        let error = plan_guest_texture_upload(None, &request(0x1000, 4096))
            .expect_err("an unregistered range cannot be uploaded");
        assert_eq!(
            error,
            GuestTextureUploadError::UnregisteredRange {
                address: 0x1000,
                len: 4096,
            }
        );
        assert!(error.to_string().contains("does not resolve"));
    }

    #[test]
    fn a_registered_range_plans_the_exact_copy_shape() {
        // The second share page carries the data, the guest address is 0x41c
        // bytes into it.
        let range = registered(2 * PAGE);
        let plan = plan_guest_texture_upload(Some(&range), &request(0x41c, 4096))
            .expect("a registered range with a 4-byte aligned offset");
        assert_eq!(plan.allocation_id, ALLOCATION);
        assert_eq!(plan.generation, 1);
        assert_eq!(plan.source_offset, 2 * PAGE + 0x41c);
        assert_eq!(plan.bytes_per_row, 256);
        assert_eq!(plan.extent, [4, 4, 1]);
        assert_eq!(plan.origin, [1, 2, 0]);
        assert_eq!(plan.destination.allocation_id, 11);
        assert_eq!(plan.destination.mip_level, 2);
        assert_eq!(plan.destination.slice, 1);
    }

    #[test]
    fn a_registered_range_issues_one_buffer_to_texture_command() {
        let mut sink = RecordingSink::new();
        let reply = submit_resolved_upload(&mut sink, &registered(0), &request(0x40, 4096))
            .expect("a registered upload must be expressible");
        assert_eq!(reply.status, ReplyStatus::Ok);
        let submissions = sink.submissions();
        assert_eq!(submissions.len(), 1, "one submission per upload");
        assert_eq!(submissions[0].commands.len(), 1, "one copy command");
        match &submissions[0].commands[0] {
            CommandV3::CopyBufferToTexture(copy) => {
                assert_eq!(copy.allocation_id, ALLOCATION);
                assert_eq!(copy.generation, 1);
                assert_eq!(copy.destination_allocation_id, 11);
                assert_eq!(copy.destination_generation, 1);
                assert_eq!(copy.offset, 0x40);
                assert_eq!(copy.bytes_per_row, 256);
                assert_eq!(copy.bytes_per_image, 0);
                assert_eq!(copy.extent, [4, 4, 1]);
                assert_eq!(copy.origin, [1, 2, 0]);
                assert_eq!(copy.mip_level, 2);
                assert_eq!(copy.slice, 1);
            }
            other => panic!("expected one CopyBufferToTexture, got {other:?}"),
        }
    }

    #[test]
    fn a_range_that_leaves_its_backing_window_is_refused() {
        let range = registered(0);
        let error = plan_guest_texture_upload(Some(&range), &request(PAGE - 4, 16))
            .expect_err("the range must stay inside the resolved window");
        assert_eq!(
            error,
            GuestTextureUploadError::InvalidRange(
                "the guest range leaves the backing window it resolved to"
            )
        );
    }

    #[test]
    fn an_unaligned_source_offset_is_planned_exactly() {
        let range = registered(0);
        // A placed row may start two bytes into a word; the plan keeps the
        // exact offset and the host re-aligns it at encode time (Cycle 53).
        let plan = plan_guest_texture_upload(Some(&range), &request(0x42, 4096))
            .expect("a 2-byte-aligned source offset is a legal copy");
        assert_eq!(plan.source_offset, 0x42);
    }

    #[test]
    fn a_deep_or_empty_upload_is_refused_before_any_command() {
        let range = registered(0);
        let mut deep = request(0x40, 4096);
        deep.extent = [4, 4, 2];
        assert_eq!(
            plan_guest_texture_upload(Some(&range), &deep).expect_err("one depth slice per copy"),
            GuestTextureUploadError::InvalidRange(
                "a guest upload covers exactly one destination depth slice"
            )
        );

        assert_eq!(
            plan_guest_texture_upload(Some(&range), &request(0x40, 0))
                .expect_err("an empty range is not a copy"),
            GuestTextureUploadError::InvalidRange("the guest upload byte range is empty")
        );
        assert_eq!(
            plan_guest_texture_upload(Some(&range), &request(0, 4096))
                .expect_err("a zero address is not a range"),
            GuestTextureUploadError::InvalidRange("the guest upload address is zero")
        );
    }

    #[test]
    fn a_zero_destination_identity_is_refused() {
        let range = registered(0);
        let mut unbound = request(0x40, 4096);
        unbound.destination.allocation_id = 0;
        assert_eq!(
            plan_guest_texture_upload(Some(&range), &unbound)
                .expect_err("the destination texture must be named"),
            GuestTextureUploadError::InvalidRange("the destination texture identity is zero")
        );
    }

    /// Every refusal carries one fixed census name: the boot's per-reason
    /// counters can only be read if an empty range is never counted as a
    /// missing backing or the other way round.
    #[test]
    fn every_upload_refusal_has_one_fixed_census_reason() {
        use crate::list::census::UploadRefusal as Reason;
        use crate::native_metal::bindings::ResolveError;
        use crate::native_metal::queue::BufferRegistrationError as Registration;

        let unregistered = plan_guest_texture_upload(None, &request(0x1000, 4096))
            .expect_err("an unregistered range cannot be uploaded");
        assert_eq!(unregistered.refusal(), Reason::NoXmemBacking);

        let range = registered(0);
        let empty = plan_guest_texture_upload(Some(&range), &request(0x40, 0))
            .expect_err("an empty range is not a copy");
        assert_eq!(empty.refusal(), Reason::ZeroLength);

        let too_wide = plan_guest_texture_upload(Some(&range), &request(PAGE - 4, 16))
            .expect_err("the range must stay inside its window");
        assert_eq!(too_wide.refusal(), Reason::SizeExceedsRange);

        let fragmented = GuestTextureUploadError::Registration(Registration::Unresolved {
            address: 0x1000,
            len: 4096,
            reason: ResolveError::Invalid(
                "the range is not one contiguous shared allocation: its pages are not \
                 consecutive in the section",
            ),
        });
        assert_eq!(fragmented.refusal(), Reason::FragmentedXmem);

        // The fixed "contiguous" word is shared, but a page with no share file
        // is a different fix and keeps its own class.
        let foreign_page = GuestTextureUploadError::Registration(Registration::Unresolved {
            address: 0x1000,
            len: 4096,
            reason: ResolveError::Unsupported(
                "the range is not one contiguous shared allocation: a page belongs to a \
                 section with no share file",
            ),
        });
        assert_eq!(foreign_page.refusal(), Reason::FragmentedForeignPage);

        let committed = GuestTextureUploadError::Registration(Registration::Unresolved {
            address: 0x1000,
            len: 4096,
            reason: ResolveError::Unsupported(
                "the range is committed title memory with no host-visible share backing",
            ),
        });
        assert_eq!(committed.refusal(), Reason::BackendCommitted);

        let missing = GuestTextureUploadError::Registration(Registration::MissingShareBacking {
            allocation_id: 7,
            path: "share".to_string(),
        });
        assert_eq!(missing.refusal(), Reason::NoXmemBacking);

        let no_resolver =
            GuestTextureUploadError::Registration(Registration::NoResolver);
        assert_eq!(no_resolver.refusal(), Reason::NoResolver);
    }

    fn r16_footprint() -> crate::resource::PlacedFootprint {
        crate::resource::PlacedFootprint {
            offset: 0x100,
            format: 57, // DXGI_FORMAT_R16_UINT, two bytes per texel.
            width: 4,
            height: 2,
            depth: 1,
            row_pitch: 16,
        }
    }

    #[test]
    fn a_boxed_source_reads_from_the_box_and_keeps_the_destination_offset() {
        // A 2x1 box at (1,1) copied to destination (3,0): the source origin is
        // the box's own left/top, never the destination offset.
        let plan = plan_texture_region_box(
            [8, 4, 1],
            [8, 4, 1],
            [3, 0, 0],
            Some([1, 1, 0, 3, 2, 1]),
            false,
        )
        .expect("a box inside both subresources");
        assert_eq!(plan.source_origin, [1, 1, 0]);
        assert_eq!(plan.destination_origin, [3, 0, 0]);
        assert_eq!(plan.size, [2, 1, 1]);
    }

    #[test]
    fn a_block_source_keeps_its_texel_box_for_the_wire() {
        let plan = plan_texture_region_box(
            [16, 16, 1],
            [4, 4, 1],
            [1, 1, 0],
            Some([4, 4, 0, 16, 16, 1]),
            true,
        )
        .expect("three source blocks fit the remaining destination texels");
        assert_eq!(plan.source_origin, [4, 4, 0]);
        assert_eq!(plan.destination_origin, [1, 1, 0]);
        assert_eq!(plan.size, [12, 12, 1]);
    }

    #[test]
    fn a_null_box_is_the_whole_source_and_must_fit_the_destination() {
        let plan = plan_texture_region_box([8, 4, 1], [8, 4, 1], [0, 0, 0], None, false)
            .expect("the whole source fits an equal destination");
        assert_eq!(plan.source_origin, [0, 0, 0]);
        assert_eq!(plan.size, [8, 4, 1]);

        assert_eq!(
            plan_texture_region_box([8, 4, 1], [8, 4, 1], [1, 0, 0], None, false)
                .expect_err("a whole-source copy at X=1 does not fit"),
            "CopyTextureRegion: destination box outside its subresource"
        );
    }

    #[test]
    fn a_box_that_leaves_the_source_is_refused_by_its_own_right_edge() {
        // The pre-Cycle-74 check compared `dest.x + size` with the source
        // extent. The box's right edge is what decides it.
        assert_eq!(
            plan_texture_region_box([8, 4, 1], [8, 4, 1], [0, 0, 0], Some([0, 0, 0, 9, 4, 1]), false)
                .expect_err("right beyond the source"),
            "CopyTextureRegion: source box outside its subresource"
        );
        assert!(
            plan_texture_region_box([8, 4, 1], [8, 4, 1], [4, 0, 0], Some([0, 0, 0, 4, 4, 1]), false)
                .is_ok(),
            "a valid box copied to a nonzero destination is not a source overflow"
        );
    }

    #[test]
    fn a_readback_names_its_exact_bytes() {
        let plan = plan_texture_readback([4, 2, 1], 57, 57, 4, 2, 16, 0, 24, [0, 0, 0], None)
            .expect("a 4x2 R16 readback");
        assert_eq!(plan.bytes_per_row, 16);
        assert_eq!(plan.destination_offset, 0);
        // One 16-byte row plus the last row's 8 bytes: 24, not 32.
        assert_eq!(plan.needed, 24);
        assert_eq!(plan.source_origin, [0, 0, 0]);
        assert_eq!(plan.extent, [4, 2, 1]);
    }

    #[test]
    fn a_readback_into_a_short_destination_is_refused() {
        assert_eq!(
            // A 24-byte footprint at offset 8 needs 32 bytes; 31 is short.
            plan_texture_readback([4, 2, 1], 57, 57, 4, 2, 16, 8, 31, [0, 0, 0], None)
                .expect_err("a short destination cannot hold the readback"),
            "CopyTextureRegion: the readback footprint is outside its buffer"
        );
        assert!(
            plan_texture_readback([4, 2, 1], 57, 57, 4, 2, 16, 8, 32, [0, 0, 0], None).is_ok(),
            "exactly enough bytes is a legal readback"
        );
    }

    #[test]
    fn a_readback_rejects_a_misaligned_pitch_and_a_foreign_format() {
        assert_eq!(
            plan_texture_readback([4, 2, 1], 57, 57, 4, 2, 17, 0, 64, [0, 0, 0], None)
                .expect_err("an R16 pitch must be a multiple of two"),
            "CopyTextureRegion: the readback row pitch is misaligned for its format"
        );
        let mut foreign = r16_footprint();
        foreign.format = 23; // B8G8R8A8_UNORM, four bytes per texel.
        assert_eq!(
            plan_texture_readback(
                [4, 2, 1],
                57,
                foreign.format,
                foreign.width,
                foreign.height,
                foreign.row_pitch,
                foreign.offset,
                64,
                [0, 0, 0],
                None,
            )
            .expect_err("a different format is not the same readback"),
            "CopyTextureRegion: a readback footprint format differs from its source"
        );
    }

    #[test]
    fn the_upload_fallback_copies_exactly_needed_bytes_and_nothing_more() {
        let footprint = r16_footprint();
        let needed = upload_ring_len(&footprint).expect("the footprint's exact bytes");
        // `bytes()` is one pitched row plus the last row: 16 + 8 = 24.
        assert_eq!(needed, 24);
        let source: Vec<u8> = (0..64).map(|byte| byte as u8 | 0x80).collect();
        let mut ring = [0u8; 24];
        stage_upload_ring(&mut ring, &source).expect("a source longer than the ring");
        assert_eq!(ring.as_slice(), &source[..needed]);
        // The ring never gained a byte outside `needed`.
        assert!(stage_upload_ring(&mut ring, &source[..needed - 1]).is_err());
    }
}
