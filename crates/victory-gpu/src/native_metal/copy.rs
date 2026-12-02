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
}
