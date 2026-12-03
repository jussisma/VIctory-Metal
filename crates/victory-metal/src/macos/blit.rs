//! Texture region copies and subresource resolves (ADR-015).
//!
//! This module owns `copyFromTexture` with an explicit source/destination
//! subresource plus origin/size box, and multisample resolve into a
//! single-sample target.
//!
//! # Resolve selector
//!
//! Metal has no `resolveTexture:sourceTexture:` message on
//! `MTLBlitCommandEncoder` (searched `MTLBlitCommandEncoder.h`); multisample
//! resolve is a render-pass store action. [`encode_resolve`] therefore builds a
//! one-attachment `MTLRenderPassDescriptor` whose colour attachment is the
//! multisample source, sets `resolveTexture` to the destination and
//! `MTLStoreActionStoreAndMultisampleResolve`, and opens/closes an empty render
//! encoder on the caller's command buffer. The result is the same GPU resolve a
//! blit encoder would perform, without a CPU readback.
//!
//! All sizes are texels. Every box is checked against the live texture geometry
//! (`width`, `height`, `depth`, `mipmapLevelCount`) before a selector is sent.

use std::sync::{Mutex, OnceLock};

use crate::macos::device::DirectMetalTransport;
use crate::macos::objc::{self, AutoreleasePool, MTLSize, ObjcObject};
use crate::macos::registry::TextureFormat;
use crate::macos::render::{PixelFormat, RenderTarget};
use crate::transport::MetalError;

/// Largest number of distinct destination textures the bounded copy trace
/// remembers. A title can create thousands of textures; the trace keeps the
/// first 16 it sees and counts the rest as dropped, so memory is fixed.
pub(crate) const COPY_TRACE_MAX_KEYS: usize = 16;

/// Largest number of recent copy events (source, destination, kind) kept for
/// the composition census. Only the copies between two presents are needed, so
/// a fixed ring is bounded and a long boot cannot grow it.
pub(crate) const COPY_EVENT_MAX: usize = 256;

/// One host copy between two texture objects, as the composition census sees it.
///
/// Counts only: both fields are process-local object addresses and never reach
/// telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CopyEvent {
    /// Copy kind.
    pub(crate) kind: BlitCopyKind,
    /// Monotonic event ordinal (1-based); orders events across presents.
    pub(crate) ordinal: u64,
    /// Source texture object.
    pub(crate) source: usize,
    /// Destination texture object.
    pub(crate) destination: usize,
}

/// The copy operation a host blit encoder ran into a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlitCopyKind {
    /// `MTLBlitCommandEncoder` texture-to-texture region copy. Guest
    /// `CopyResource` lowers to this once its subresources are expanded.
    CopyTextureRegion,
    /// Multisample resolve through a render pass store action.
    ResolveSubresource,
}

impl BlitCopyKind {
    #[cfg(test)]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CopyTextureRegion => "copy_texture_region",
            Self::ResolveSubresource => "resolve_subresource",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct CopyTraceCount {
    copy_texture_region: u64,
    resolve_subresource: u64,
    last: Option<BlitCopyKind>,
}

#[derive(Debug, Default)]
struct CopyTrace {
    keys: Vec<(usize, CopyTraceCount)>,
    dropped_keys: u64,
    /// The most recent copies, bounded to [`COPY_EVENT_MAX`].
    events: Vec<CopyEvent>,
    /// Copies observed since the process started.
    events_total: u64,
    /// Copies dropped from the bounded event ring.
    dropped_events: u64,
    /// How many copies ran through each encoder shape, and why any refused.
    paths: CopyPathTotals,
}

static COPY_TRACE: OnceLock<Mutex<CopyTrace>> = OnceLock::new();

fn copy_trace() -> &'static Mutex<CopyTrace> {
    COPY_TRACE.get_or_init(|| Mutex::new(CopyTrace::default()))
}

/// Host copy shapes since the process started, counted by encoder shape.
///
/// A boot must be able to say exactly how many copies were plain, how many went
/// through an sRGB/linear view, how many recast one texel to one block, and why
/// any pair was refused - never a bare "copies" count. Both accepted classes are
/// bounded counters and the refusal classes are a small fixed set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CopyPathTotals {
    /// Copies with one `MTLPixelFormat` on both ends.
    pub identical: u64,
    /// Copies through a pixel-format view (an sRGB/linear pair).
    pub view_relabel: u64,
    /// Copies through a transient buffer (one texel per 4x4 block).
    pub texel_recast: u64,
    /// Copies whose two addressed boxes were bridged row-for-row through a
    /// transient buffer because no single blit can move those formats.
    pub staged_bytes: u64,
    /// Copies of the float depth plane out of a depth/stencil texture.
    pub depth_plane: u64,
    /// Refused copy format pairs, every one with a named class.
    pub refused: u64,
    /// The subset of `refused` that was a `recast-texel-size` pair: one side is
    /// block-compressed and the other is not, but their storage widths differ,
    /// so no byte-identical one-texel-per-block move exists. Counted here as
    /// well so the D3D12 block rule is visible without parsing `classes`.
    pub texel_recast_refused: u64,
    /// Refusals by named class, bounded to [`COPY_REFUSAL_MAX_CLASSES`].
    pub refusal_classes: Vec<(&'static str, u64)>,
}

/// Largest number of distinct copy-refusal classes the census remembers.
///
/// The classifier declares four classes, so this bound can never drop one; it
/// exists so the census stays fixed-size if a class is ever added.
pub(crate) const COPY_REFUSAL_MAX_CLASSES: usize = 8;

impl CopyPathTotals {
    /// The counters as one greppable `key=value` line.
    pub fn summary(&self) -> String {
        let classes = self
            .refusal_classes
            .iter()
            .map(|(class, count)| format!("{class}:{count}"))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "identical={} view_relabel={} texel_recast={} staged_bytes={} refused={} texel_recast_refused={} classes={{{classes}}} depth_plane={}",
            self.identical,
            self.view_relabel,
            self.texel_recast,
            self.staged_bytes,
            self.refused,
            self.texel_recast_refused,
            self.depth_plane
        )
    }

    /// Records one accepted copy shape, or one named refusal.
    ///
    /// Returns `true` when this is the first copy of that shape since the
    /// process started, so the caller can name it once without printing a line
    /// per copy.
    fn observe(&mut self, relation: CopyRelation) -> bool {
        match relation {
            CopyRelation::Identical => {
                let first = self.identical == 0;
                self.identical = self.identical.saturating_add(1);
                first
            }
            CopyRelation::ViewRelabel => {
                let first = self.view_relabel == 0;
                self.view_relabel = self.view_relabel.saturating_add(1);
                first
            }
            CopyRelation::TexelRecast(_) => {
                let first = self.texel_recast == 0;
                self.texel_recast = self.texel_recast.saturating_add(1);
                first
            }
            CopyRelation::StagedBytes => {
                let first = self.staged_bytes == 0;
                self.staged_bytes = self.staged_bytes.saturating_add(1);
                first
            }
            CopyRelation::DepthPlane => {
                let first = self.depth_plane == 0;
                self.depth_plane = self.depth_plane.saturating_add(1);
                first
            }
            CopyRelation::Refuse(reason) => {
                self.refused = self.refused.saturating_add(1);
                if reason == CopyRefusal::RecastTexelSize {
                    self.texel_recast_refused = self.texel_recast_refused.saturating_add(1);
                }
                let name = reason.name();
                match self
                    .refusal_classes
                    .iter_mut()
                    .find(|(class, _)| *class == name)
                {
                    Some((_, count)) => {
                        *count = count.saturating_add(1);
                        false
                    }
                    None => {
                        if self.refusal_classes.len() < COPY_REFUSAL_MAX_CLASSES {
                            self.refusal_classes.push((name, 1));
                        }
                        true
                    }
                }
            }
        }
    }
}

/// Counts one copy shape (accepted or refused) into the bounded census.
///
/// The first copy of each shape is named once on the host diagnostics stream,
/// so a live boot says which new relation it performed without printing a line
/// per copy. The census itself is always the exact count.
pub(crate) fn note_copy_path(relation: CopyRelation) {
    let first = {
        let Ok(mut trace) = copy_trace().lock() else {
            return;
        };
        trace.paths.observe(relation)
    };
    if first {
        eprintln!(
            "victory-metal-host: host copy path first-seen relation={} {}",
            relation.name(),
            copy_path_totals().summary()
        );
    }
}

/// The copy-shape census since the process started.
#[doc(hidden)]
pub fn copy_path_totals() -> CopyPathTotals {
    copy_trace()
        .lock()
        .map_or_else(|_| CopyPathTotals::default(), |trace| trace.paths.clone())
}

/// Names one refused copy box with its numeric shape (bounded).
///
/// The reason text stays a fixed word inside the stable class; this line is
/// what tells a boot whether the title's box left the subresource or whether
/// the host texture was built with another extent.
fn note_copy_box_refusal(region: &TextureRegion, error: &MetalError) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NOTES: AtomicU64 = AtomicU64::new(0);
    if NOTES.fetch_add(1, Ordering::Relaxed) >= 8 {
        return;
    }
    eprintln!(
        "victory-metal-host: copy box refused reason={error} \
         src_level={} src_slice={} src_origin={:?} dst_level={} dst_slice={} \
         dst_origin={:?} size={:?}",
        region.source.level,
        region.source.slice,
        region.source_origin,
        region.destination.level,
        region.destination.slice,
        region.destination_origin,
        region.size,
    );
}

/// Records one host copy into `texture`.
///
/// Counts only: the key is the texture's object address, which is process-local
/// and names no title asset. The trace is bounded to
/// [`COPY_TRACE_MAX_KEYS`] distinct destinations.
pub(crate) fn note_copy_destination(kind: BlitCopyKind, texture: objc::Id) {
    if texture.is_null() {
        return;
    }
    let key = texture as usize;
    let Ok(mut trace) = copy_trace().lock() else {
        return;
    };
    let entry = match trace.keys.iter_mut().find(|(seen, _)| *seen == key) {
        Some((_, counts)) => counts,
        None => {
            if trace.keys.len() >= COPY_TRACE_MAX_KEYS {
                trace.dropped_keys = trace.dropped_keys.saturating_add(1);
                return;
            }
            trace.keys.push((key, CopyTraceCount::default()));
            &mut trace.keys.last_mut().expect("just pushed").1
        }
    };
    match kind {
        BlitCopyKind::CopyTextureRegion => {
            entry.copy_texture_region = entry.copy_texture_region.saturating_add(1);
        }
        BlitCopyKind::ResolveSubresource => {
            entry.resolve_subresource = entry.resolve_subresource.saturating_add(1);
        }
    }
    entry.last = Some(kind);
}

/// Records one host copy as a `(source, destination)` event for the composition
/// census, in addition to the destination count.
///
/// The events answer "did the title copy the pass target into the presented
/// surface between two presents?" without a CPU readback. Counts only.
pub(crate) fn note_copy_event(kind: BlitCopyKind, source: objc::Id, destination: objc::Id) {
    note_copy_destination(kind, destination);
    if source.is_null() || destination.is_null() {
        return;
    }
    let Ok(mut trace) = copy_trace().lock() else {
        return;
    };
    trace.events_total = trace.events_total.saturating_add(1);
    let event = CopyEvent {
        kind,
        ordinal: trace.events_total,
        source: source as usize,
        destination: destination as usize,
    };
    if trace.events.len() >= COPY_EVENT_MAX {
        trace.events.remove(0);
        trace.dropped_events = trace.dropped_events.saturating_add(1);
    }
    trace.events.push(event);
}

/// Copies observed since the process started (the composition marker).
pub(crate) fn copy_event_total() -> u64 {
    let Ok(trace) = copy_trace().lock() else {
        return 0;
    };
    trace.events_total
}

/// The copy events after `mark`, oldest first (bounded to [`COPY_EVENT_MAX`]).
///
/// A boot that copied more than the ring bound reports the copies it still
/// holds; `copy_event_total() - mark` is the exact count.
pub(crate) fn copy_events_since(mark: u64) -> Vec<CopyEvent> {
    let Ok(trace) = copy_trace().lock() else {
        return Vec::new();
    };
    trace
        .events
        .iter()
        .filter(|event| event.ordinal > mark)
        .copied()
        .collect()
}

/// The most recent host copy kind into `texture`, if any.
pub(crate) fn copy_kind_for(texture: objc::Id) -> Option<BlitCopyKind> {
    if texture.is_null() {
        return None;
    }
    let key = texture as usize;
    let trace = copy_trace().lock().ok()?;
    trace
        .keys
        .iter()
        .find(|(seen, _)| *seen == key)
        .and_then(|(_, counts)| counts.last)
}

/// Total host copies (region and resolve) into `texture`.
pub(crate) fn copy_count_for(texture: objc::Id) -> u64 {
    if texture.is_null() {
        return 0;
    }
    let key = texture as usize;
    let Ok(trace) = copy_trace().lock() else {
        return 0;
    };
    trace
        .keys
        .iter()
        .find(|(seen, _)| *seen == key)
        .map_or(0, |(_, counts)| {
            counts
                .copy_texture_region
                .saturating_add(counts.resolve_subresource)
        })
}

/// `(copy_texture_region, resolve_subresource, dropped_keys)` totals.
#[cfg(test)]
pub(crate) fn copy_trace_totals() -> (u64, u64, u64) {
    let Ok(trace) = copy_trace().lock() else {
        return (0, 0, 0);
    };
    let mut region = 0u64;
    let mut resolve = 0u64;
    for (_, counts) in &trace.keys {
        region = region.saturating_add(counts.copy_texture_region);
        resolve = resolve.saturating_add(counts.resolve_subresource);
    }
    (region, resolve, trace.dropped_keys)
}

/// Clears the copy trace for an integration test's identity and copy census.
///
/// Public and hidden so a hardware case starts with no earlier copy; the host
/// never calls it.
#[doc(hidden)]
pub fn reset_copy_trace_for_test() {
    reset_copy_trace();
}

pub(crate) fn reset_copy_trace() {
    if let Ok(mut trace) = copy_trace().lock() {
        *trace = CopyTrace::default();
    }
}

/// `MTLLoadActionLoad`.
const MTL_LOAD_ACTION_LOAD: usize = 1;
/// `MTLStoreActionStoreAndMultisampleResolve`.
const MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE: usize = 3;
/// `MTLTextureType2DMultisample`.
const MTL_TEXTURE_TYPE_2D_MULTISAMPLE: usize = 4;
/// `MTLStorageModePrivate`.
const MTL_STORAGE_MODE_PRIVATE: usize = 2;
/// `MTLResourceStorageModeShared` for a transient blit buffer.
const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
/// `MTLTextureUsageShaderRead`.
const MTL_TEXTURE_USAGE_SHADER_READ: usize = 1;
/// `MTLTextureUsageRenderTarget`.
const MTL_TEXTURE_USAGE_RENDER_TARGET: usize = 4;
/// Largest supported level-0 texture edge.
const MAX_TEXTURE_DIMENSION: u32 = 16_384;

/// How one host copy relates its two ends, and whether Metal can run it.
///
/// Metal's blit compares the two textures' raw `MTLPixelFormat` and refuses a
/// copy between different ones. Two legal D3D12 families still differ there:
///
/// * an sRGB/linear pair keeps byte-identical storage and only changes the
///   sampling interpretation, so the copy runs through a pixel-format view of
///   the source ([`CopyRelation::ViewRelabel`]);
/// * a guest that type-puns a compressed surface as an uncompressed UINT
///   surface makes one source texel byte-identical to one destination 4x4
///   block, so the copy runs through a transient buffer
///   ([`CopyRelation::TexelRecast`]).
///
/// Every other pair is [`CopyRelation::Refuse`] with a named, counted reason:
/// no single encoder shape moves those bytes, and a silent no-op would be a
/// wrong frame rather than a diagnostic. The submission policy decides whether
/// a named refusal is a hard error or a counted pre-encode drop; a
/// `recast-texel-size` pair is the drop because the D3D12 block rule says the
/// two boxes are not the same shape, so there are no bytes to move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CopyRelation {
    /// One pixel format on both ends: the plain `copyFromTexture`.
    Identical,
    /// Same storage bytes, different sampling format: copy through a
    /// pixel-format view that reports the destination's format.
    ViewRelabel,
    /// One texel of the uncompressed end is one block of the compressed end.
    TexelRecast(RecastDirection),
    /// The two addressed boxes hold the same number of bytes in whole rows;
    /// copy each side's exact rows through one transient buffer. This moves
    /// bytes only: no channel conversion, no sRGB interpretation, no invented
    /// compression.
    StagedBytes,
    /// The float32 depth plane of a packed depth/stencil texture.
    DepthPlane,
    /// A pair no single blit shape can move, refused by this name.
    Refuse(CopyRefusal),
}

impl CopyRelation {
    /// Stable diagnostic word for this relation.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Identical => "identical",
            Self::ViewRelabel => "view-relabel",
            Self::TexelRecast(direction) => direction.name(),
            Self::StagedBytes => "staged-bytes",
            Self::DepthPlane => "depth-plane",
            Self::Refuse(reason) => reason.name(),
        }
    }
}

/// Which way a texel-per-block recast runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecastDirection {
    /// Uncompressed source into a block-compressed destination.
    TexelToBlock,
    /// Block-compressed source into an uncompressed destination.
    BlockToTexel,
}

impl RecastDirection {
    const fn name(self) -> &'static str {
        match self {
            Self::TexelToBlock => "texel-recast-texel-to-block",
            Self::BlockToTexel => "texel-recast-block-to-texel",
        }
    }
}

/// The named reason a copy pair is refused.
///
/// The name is a static word so a boot's refusal census can carry it, and the
/// pair is never turned into a silent no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CopyRefusal {
    /// The two formats are in different byte families: neither an sRGB twin
    /// nor a one-texel-per-block recast.
    FormatFamily,
    /// One side is block-compressed and the other is not, but a source texel
    /// is not byte-identical to a destination block.
    RecastTexelSize,
    /// The two boxes are not exactly one texel per block, or the block box
    /// leaves the destination level.
    RecastExtent,
    /// A depth or stencil plane has no byte-identical colour twin to view.
    DepthFormat,
    /// The bound mip level or array slice does not exist on the live texture.
    ///
    /// The guest names a subresource from its own resource view, which may
    /// carry more mips or layers than the `MTLTexture` the host created. Metal
    /// rejects such a blit at execution (`destination mip level is out of
    /// range`), so this is decided against the live `mipmapLevelCount` and
    /// `arrayLength` before any encoder exists.
    SubresourceRange,
}

impl CopyRefusal {
    /// Stable diagnostic word for this refusal.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::FormatFamily => "copy-format-family",
            Self::RecastTexelSize => "recast-texel-size",
            Self::RecastExtent => "recast-extent",
            Self::DepthFormat => "copy-depth-format",
            Self::SubresourceRange => "copy-subresource-range",
        }
    }
}

/// One classified copy: the relation plus the exact box each side receives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CopyPlan {
    /// How the two ends relate.
    pub(crate) relation: CopyRelation,
    /// Source box in source texels.
    pub(crate) source_box: [usize; 3],
    /// Destination box in destination texels.
    pub(crate) destination_box: [usize; 3],
}

/// Storage width of one texel or one 4x4 block, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageBytes {
    /// Bytes in one uncompressed texel.
    Texel(usize),
    /// Bytes in one 4x4 block.
    Block(usize),
}

/// The storage width the registry's one format table reports for `mtl`.
///
/// A format outside the table has no byte layout this host can compare, so a
/// pair involving it stays [`CopyRefusal::FormatFamily`].
fn storage_bytes(mtl: usize) -> Option<StorageBytes> {
    let format = TextureFormat::from_mtl_pixel_format(mtl)?;
    if let Some(bytes) = format.bytes_per_pixel() {
        return Some(StorageBytes::Texel(bytes as usize));
    }
    format
        .block_bytes()
        .map(|bytes| StorageBytes::Block(bytes as usize))
}

/// Classifies one copy from the two raw pixel formats and the two boxes.
///
/// `size` is the box the guest addressed, in the *uncompressed* side's texel
/// units: a guest that type-puns a compressed surface as an uncompressed one
/// addresses its blocks as texels, so the compressed box is four times the
/// addressed one in each axis. `source_level` and `destination_level` are the
/// copied mip levels' extents, used to refuse a recast whose block box would
/// leave the destination rather than letting a later box check guess why.
///
/// The rules are enforced, never assumed:
///
/// * an sRGB/linear twin must be the *other* pixel format exactly, so the view
///   changes interpretation and not one stored byte;
/// * a recast needs `bytes_per_texel(uncompressed) == bytes_per_block(compressed)`;
/// * each uncompressed texel maps to one compressed block, including a
///   partial block at a block-aligned mip edge.
pub(crate) fn classify_copy(
    src_mtl: usize,
    dst_mtl: usize,
    size: [usize; 3],
    source_level: [usize; 3],
    destination_level: [usize; 3],
) -> CopyPlan {
    let refuse = |reason| CopyPlan {
        relation: CopyRelation::Refuse(reason),
        source_box: size,
        destination_box: size,
    };
    let even = |relation| CopyPlan {
        relation,
        source_box: size,
        destination_box: size,
    };
    if src_mtl == dst_mtl {
        return even(CopyRelation::Identical);
    }
    if src_mtl == TextureFormat::Depth32FloatStencil8.mtl_pixel_format()
        && dst_mtl == TextureFormat::Depth32Float.mtl_pixel_format()
    {
        return even(CopyRelation::DepthPlane);
    }
    // A depth or stencil plane has no colour twin: its bytes are not a pixel
    // buffer and no view may reinterpret them. Checked before the storage
    // widths, which a depth row does not report.
    if is_depth_stencil_mtl(src_mtl) || is_depth_stencil_mtl(dst_mtl) {
        return refuse(CopyRefusal::DepthFormat);
    }
    let (Some(src), Some(dst)) = (storage_bytes(src_mtl), storage_bytes(dst_mtl)) else {
        return refuse(CopyRefusal::FormatFamily);
    };
    if is_srgb_twin(src_mtl, dst_mtl) {
        return even(CopyRelation::ViewRelabel);
    }
    let recast = match (src, dst) {
        (StorageBytes::Texel(bytes), StorageBytes::Block(block)) => {
            Some((RecastDirection::TexelToBlock, bytes, block))
        }
        (StorageBytes::Block(block), StorageBytes::Texel(bytes)) => {
            Some((RecastDirection::BlockToTexel, bytes, block))
        }
        _ => None,
    };
    if let Some((direction, uncompressed_bytes, block_bytes)) = recast {
        if uncompressed_bytes != block_bytes {
            // One texel is not one block. A texel -> block pair whose two
            // storage widths differ has no byte-exact rows either, so it stays
            // the named refusal the earlier cycles pinned (c63).
            return refuse(CopyRefusal::RecastTexelSize);
        }
        match classify_recast(direction, size, source_level, destination_level) {
            Ok(plan) => return plan,
            Err(reason) => {
                // A box wider than the one-texel-per-block map can still be a
                // whole-row byte move: the addressed source bytes may fill
                // whole destination rows under another height.
                if direction == RecastDirection::TexelToBlock
                    && let Some(plan) =
                        staged_bytes_plan(src_mtl, dst_mtl, size, source_level, destination_level)
                {
                    return plan;
                }
                return refuse(reason);
            }
        }
    }
    // Two uncompressed formats never recast. When the addressed source bytes
    // fill whole destination rows with an equal total, bridge them through a
    // transient buffer. Block sources stay out: their addressed box is in
    // block units and no live title pair needs that direction.
    if let Some(plan) = staged_bytes_plan(src_mtl, dst_mtl, size, source_level, destination_level) {
        return plan;
    }
    refuse(CopyRefusal::FormatFamily)
}

/// The legal one-texel-per-block recast, or the named reason it cannot run.
fn classify_recast(
    direction: RecastDirection,
    size: [usize; 3],
    source_level: [usize; 3],
    destination_level: [usize; 3],
) -> Result<CopyPlan, CopyRefusal> {
    if size.contains(&0) {
        return Err(CopyRefusal::RecastExtent);
    }
    let compressed_level = match direction {
        RecastDirection::TexelToBlock => destination_level,
        RecastDirection::BlockToTexel => source_level,
    };
    let mut block_box = size;
    for axis in 0..2 {
        if size[axis] > compressed_level[axis].div_ceil(4) {
            return Err(CopyRefusal::RecastExtent);
        }
        block_box[axis] = size[axis].saturating_mul(4).min(compressed_level[axis]);
    }
    let (source_box, destination_box) = match direction {
        RecastDirection::TexelToBlock => (size, block_box),
        RecastDirection::BlockToTexel => (block_box, size),
    };
    if box_leaves_level(source_box, source_level)
        || box_leaves_level(destination_box, destination_level)
    {
        return Err(CopyRefusal::RecastExtent);
    }
    Ok(CopyPlan {
        relation: CopyRelation::TexelRecast(direction),
        source_box,
        destination_box,
    })
}

/// The byte-exact staged bridge, or `None` when the bytes cannot correspond.
///
/// The addressed `size` is the source box. Its exact rows are concatenated in
/// a transient buffer; the destination consumes the same byte stream in its
/// own exact rows, spanning the destination level from the origin. The bridge
/// is legal only when:
///
/// * the source is uncompressed (its box is already in source texels);
/// * the source bytes are a whole number of destination rows;
/// * those rows (four texels each for a block-compressed destination) fit the
///   destination level.
///
/// Every other shape returns `None` and the caller emits the existing named
/// refusal: no byte is dropped, padded or reinterpreted.
fn staged_bytes_plan(
    src_mtl: usize,
    dst_mtl: usize,
    size: [usize; 3],
    source_level: [usize; 3],
    destination_level: [usize; 3],
) -> Option<CopyPlan> {
    if size.contains(&0) || size[2] != 1 {
        return None;
    }
    let StorageBytes::Texel(source_texel) = storage_bytes(src_mtl)? else {
        return None;
    };
    let destination_storage = storage_bytes(dst_mtl)?;
    if box_leaves_level(size, source_level) {
        return None;
    }
    let source_row = size[0].checked_mul(source_texel)?;
    let source_total = source_row.checked_mul(size[1])?;
    if source_total == 0 {
        return None;
    }
    // The destination lays the byte stream in whole rows of the remaining
    // level width. A block-compressed destination needs whole block rows.
    let destination_width = destination_level[0];
    if destination_width == 0 {
        return None;
    }
    if matches!(destination_storage, StorageBytes::Block(_)) && !destination_width.is_multiple_of(4)
    {
        return None;
    }
    let destination_row = exact_row_bytes(dst_mtl, destination_width)?;
    if destination_row == 0 || !source_total.is_multiple_of(destination_row) {
        return None;
    }
    let destination_buffer_rows = source_total / destination_row;
    let destination_height = match destination_storage {
        StorageBytes::Texel(_) => destination_buffer_rows,
        StorageBytes::Block(_) => destination_buffer_rows.checked_mul(4)?,
    };
    if destination_height == 0 || destination_height > destination_level[1] {
        return None;
    }
    let destination_box = [destination_width, destination_height, 1];
    if box_leaves_level(destination_box, destination_level) {
        return None;
    }
    Some(CopyPlan {
        relation: CopyRelation::StagedBytes,
        source_box: size,
        destination_box,
    })
}

/// Whether a box is outside a level on any axis.
fn box_leaves_level(box_size: [usize; 3], level: [usize; 3]) -> bool {
    (0..3).any(|axis| box_size[axis] > level[axis])
}

/// Whether a raw pixel format is a depth or stencil plane.
fn is_depth_stencil_mtl(mtl: usize) -> bool {
    TextureFormat::from_mtl_pixel_format(mtl).is_some_and(TextureFormat::is_depth_stencil)
}

/// Whether the two raw pixel formats are one sRGB/linear pair with the same
/// storage bytes.
///
/// The registry's table owns the pair relation ([`TextureFormat::srgb_pair`]),
/// so a pair the table does not declare stays a refusal rather than becoming a
/// guess. Both directions are checked because the table's `srgb_pair` maps a
/// linear row to its sRGB twin and back.
fn is_srgb_twin(src_mtl: usize, dst_mtl: usize) -> bool {
    let Some(src) = TextureFormat::from_mtl_pixel_format(src_mtl) else {
        return false;
    };
    let Some(dst) = TextureFormat::from_mtl_pixel_format(dst_mtl) else {
        return false;
    };
    if src.is_block_compressed() != dst.is_block_compressed() {
        return false;
    }
    src.srgb_pair()
        .is_some_and(|pair| pair.mtl_pixel_format() == dst_mtl)
        || dst
            .srgb_pair()
            .is_some_and(|pair| pair.mtl_pixel_format() == src_mtl)
}

/// Apple `MTLOrigin` (`NSUInteger x, y, z`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MTLOrigin {
    x: usize,
    y: usize,
    z: usize,
}

/// One texture and the subresource a copy or resolve addresses.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextureSubresourceRef {
    /// Registry-held `MTLTexture`.
    pub(crate) texture: objc::Id,
    /// Array slice.
    pub(crate) slice: usize,
    /// Mip level.
    pub(crate) level: usize,
}

/// One explicit texel-box copy between two subresources.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextureRegion {
    /// Source subresource.
    pub(crate) source: TextureSubresourceRef,
    /// Source box origin in texels.
    pub(crate) source_origin: [usize; 3],
    /// Destination subresource.
    pub(crate) destination: TextureSubresourceRef,
    /// Destination box origin in texels.
    pub(crate) destination_origin: [usize; 3],
    /// Box size in texels; every component nonzero.
    pub(crate) size: [usize; 3],
}

impl TextureRegion {
    /// Validates the box against both live textures.
    pub(crate) fn validate(&self) -> Result<(), MetalError> {
        validate_box("source", self.source, self.source_origin, self.size)?;
        validate_box(
            "destination",
            self.destination,
            self.destination_origin,
            self.size,
        )
    }
}

/// Geometry and subresource counts of one live `MTLTexture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TextureGeometry {
    width: usize,
    height: usize,
    depth: usize,
    mip_levels: usize,
    slices: usize,
    pixel_format: usize,
    sample_count: usize,
}

fn texture_geometry(texture: objc::Id) -> Result<TextureGeometry, MetalError> {
    if texture.is_null() {
        return Err(MetalError::InvalidArg("texture is nil"));
    }
    // SAFETY: `texture` is a live `MTLTexture` and these accessors only read
    // immutable texture properties.
    let (width, height, depth, mip_levels, slices, pixel_format, sample_count) = unsafe {
        (
            objc::msg_send_usize_0(texture, objc::sel(c"width")),
            objc::msg_send_usize_0(texture, objc::sel(c"height")),
            objc::msg_send_usize_0(texture, objc::sel(c"depth")),
            objc::msg_send_usize_0(texture, objc::sel(c"mipmapLevelCount")),
            objc::msg_send_usize_0(texture, objc::sel(c"arrayLength")),
            objc::msg_send_usize_0(texture, objc::sel(c"pixelFormat")),
            objc::msg_send_usize_0(texture, objc::sel(c"sampleCount")),
        )
    };
    if width == 0 || height == 0 {
        return Err(MetalError::InvalidArg(
            "texture width and height must be nonzero",
        ));
    }
    if mip_levels == 0 || slices == 0 || sample_count == 0 {
        return Err(MetalError::InvalidArg(
            "texture mip, slice and sample counts must be nonzero",
        ));
    }
    Ok(TextureGeometry {
        width,
        height,
        depth: depth.max(1),
        mip_levels,
        slices,
        pixel_format,
        sample_count,
    })
}

/// Level dimensions, halved per mip level and floored at one texel.
fn level_extent(geometry: &TextureGeometry, level: usize) -> [usize; 3] {
    let shift = u32::try_from(level).unwrap_or(u32::MAX);
    let half = |value: usize| value.checked_shr(shift).unwrap_or(0).max(1);
    [
        half(geometry.width),
        half(geometry.height),
        half(geometry.depth),
    ]
}

fn validate_subresource(
    field: &'static str,
    subresource: TextureSubresourceRef,
) -> Result<TextureGeometry, MetalError> {
    let geometry = texture_geometry(subresource.texture)?;
    if subresource.level >= geometry.mip_levels {
        return Err(MetalError::InvalidArg(match field {
            "source" => "source mip level is out of range",
            _ => "destination mip level is out of range",
        }));
    }
    if subresource.slice >= geometry.slices {
        return Err(MetalError::InvalidArg(match field {
            "source" => "source slice is out of range",
            _ => "destination slice is out of range",
        }));
    }
    Ok(geometry)
}

fn validate_box(
    field: &'static str,
    subresource: TextureSubresourceRef,
    origin: [usize; 3],
    size: [usize; 3],
) -> Result<(), MetalError> {
    if size.contains(&0) {
        return Err(MetalError::InvalidArg(
            "copy region width, height and depth must be nonzero",
        ));
    }
    let geometry = validate_subresource(field, subresource)?;
    let extent = level_extent(&geometry, subresource.level);
    for axis in 0..3 {
        let end = origin[axis]
            .checked_add(size[axis])
            .ok_or(MetalError::InvalidArg("copy region box overflows usize"))?;
        if end > extent[axis] {
            return Err(MetalError::InvalidArg(match (field, axis) {
                ("source", 0) => "copy region exceeds the source width",
                ("source", 1) => "copy region exceeds the source height",
                ("source", _) => "copy region exceeds the source depth",
                (_, 0) => "copy region exceeds the destination width",
                (_, 1) => "copy region exceeds the destination height",
                _ => "copy region exceeds the destination depth",
            }));
        }
    }
    Ok(())
}

/// Copies one explicit texel box between two textures on a live blit encoder.
pub(crate) fn copy_texture_region(enc: objc::Id, region: &TextureRegion) -> Result<(), MetalError> {
    copy_texture_region_from(enc, region, region.source.texture, CopyRelation::Identical)
}

/// Copies one explicit texel box, reading from `source_texture`.
///
/// `source_texture` is the object the box is read from: the registered source
/// for a plain copy, or a pixel-format view of it for an sRGB/linear relabel.
/// The registry's own texture is never relabelled, and the view is a temporary
/// object that lives exactly as long as the encoded copy.
pub(crate) fn copy_texture_region_from(
    enc: objc::Id,
    region: &TextureRegion,
    source_texture: objc::Id,
    relation: CopyRelation,
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    if source_texture.is_null() {
        return Err(MetalError::InvalidArg("texture copy source is nil"));
    }
    if let Err(error) = region.validate() {
        // Numbers only, bounded: which box left which attachment, so a boot
        // can tell a title box outside the subresource from a host geometry
        // mismatch without a second run.
        note_copy_box_refusal(region, &error);
        return Err(error);
    }
    note_copy_path(relation);
    note_copy_event(
        BlitCopyKind::CopyTextureRegion,
        region.source.texture,
        region.destination.texture,
    );
    // The copy destination joins the present path's object identity census, so
    // a surface, pass target and copy target of one guest texture are proven to
    // be the same `MTLTexture`.
    crate::macos::present::note_copy_destination_object(region.destination.texture);
    let origin = |values: [usize; 3]| MTLOrigin {
        x: values[0],
        y: values[1],
        z: values[2],
    };
    let size = MTLSize {
        width: region.size[0],
        height: region.size[1],
        depth: region.size[2],
    };
    // SAFETY: `enc` is a live blit encoder, both textures are registry-held,
    // and every level/slice/origin/size was checked against live geometry.
    unsafe {
        type Fn = unsafe extern "C" fn(
            objc::Id,
            objc::Sel,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
            MTLSize,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
        );
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            source_texture,
            region.source.slice,
            region.source.level,
            origin(region.source_origin),
            size,
            region.destination.texture,
            region.destination.slice,
            region.destination.level,
            origin(region.destination_origin),
        );
    }
    Ok(())
}

/// One pitched upload-heap to private-texture copy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BufferTextureCopy {
    /// Registry-held source `MTLBuffer`.
    pub(crate) buffer: objc::Id,
    /// Byte offset of the first source texel.
    pub(crate) source_offset: usize,
    /// Source row pitch in bytes.
    pub(crate) bytes_per_row: usize,
    /// Source slice pitch in bytes; zero for a single-slice copy.
    pub(crate) bytes_per_image: usize,
    /// Destination subresource.
    pub(crate) destination: TextureSubresourceRef,
    /// Destination box origin in texels.
    pub(crate) destination_origin: [usize; 3],
    /// Box size in texels; every component nonzero.
    pub(crate) size: [usize; 3],
}

impl BufferTextureCopy {
    /// Validates the copy against the live destination texture geometry.
    pub(crate) fn validate(&self) -> Result<(), MetalError> {
        if self.buffer.is_null() {
            return Err(MetalError::InvalidArg("copy source buffer is nil"));
        }
        if self.bytes_per_row == 0 {
            return Err(MetalError::InvalidArg(
                "copy source row pitch must be nonzero",
            ));
        }
        if self.size.contains(&0) {
            return Err(MetalError::InvalidArg(
                "copy width, height and depth must be nonzero",
            ));
        }
        let rows = self.size[1];
        let row_bytes = self
            .bytes_per_row
            .checked_mul(rows)
            .ok_or(MetalError::InvalidArg("copy source row pitch overflows"))?;
        if self.size[2] > 1 {
            if self.bytes_per_image == 0 {
                return Err(MetalError::InvalidArg(
                    "copy source image pitch must be nonzero for a volume copy",
                ));
            }
            if self.bytes_per_image < row_bytes {
                return Err(MetalError::InvalidArg(
                    "copy source image pitch is smaller than one image",
                ));
            }
        } else if self.bytes_per_image != 0 && self.bytes_per_image < row_bytes {
            return Err(MetalError::InvalidArg(
                "copy source image pitch is smaller than one image",
            ));
        }
        validate_box(
            "destination",
            self.destination,
            self.destination_origin,
            self.size,
        )
    }
}

/// One pitched texture-to-readback-buffer copy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TextureBufferCopy {
    /// Source texture subresource.
    pub(crate) source: TextureSubresourceRef,
    /// Source box origin in texels.
    pub(crate) source_origin: [usize; 3],
    /// Box size in texels; every component nonzero.
    pub(crate) size: [usize; 3],
    /// Registry-held destination `MTLBuffer`.
    pub(crate) buffer: objc::Id,
    /// Byte offset of the first destination row.
    pub(crate) destination_offset: usize,
    /// Destination row pitch in bytes.
    pub(crate) bytes_per_row: usize,
    /// Destination slice pitch in bytes; zero for a single-slice copy.
    pub(crate) bytes_per_image: usize,
}

impl TextureBufferCopy {
    /// Validates the copy before any encoder call.
    pub(crate) fn validate(&self) -> Result<(), MetalError> {
        if self.buffer.is_null() {
            return Err(MetalError::InvalidArg("readback destination buffer is nil"));
        }
        if self.source.texture.is_null() {
            return Err(MetalError::InvalidArg("readback source texture is nil"));
        }
        if self.bytes_per_row == 0 {
            return Err(MetalError::InvalidArg(
                "readback destination row pitch must be nonzero",
            ));
        }
        if self.size.contains(&0) {
            return Err(MetalError::InvalidArg(
                "readback width, height and depth must be nonzero",
            ));
        }
        let rows = self.size[1];
        let row_bytes = self
            .bytes_per_row
            .checked_mul(rows)
            .ok_or(MetalError::InvalidArg("readback destination row pitch overflows"))?;
        if self.size[2] > 1 {
            if self.bytes_per_image == 0 {
                return Err(MetalError::InvalidArg(
                    "readback destination image pitch must be nonzero for a volume copy",
                ));
            }
            if self.bytes_per_image < row_bytes {
                return Err(MetalError::InvalidArg(
                    "readback destination image pitch is smaller than one image",
                ));
            }
        } else if self.bytes_per_image != 0 && self.bytes_per_image < row_bytes {
            return Err(MetalError::InvalidArg(
                "readback destination image pitch is smaller than one image",
            ));
        }
        validate_box("source", self.source, self.source_origin, self.size)
    }
}

/// Copies one texture subresource box into a pitched buffer footprint.
///
/// The row pitch and destination offset are supplied by the caller and were
/// validated against the live source geometry and the destination buffer's
/// length before this call; a mismatch is therefore an internal invariant, not
/// a silently truncated copy.
pub(crate) fn encode_texture_to_buffer(
    enc: objc::Id,
    copy: &TextureBufferCopy,
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    copy.validate()?;
    let origin = MTLOrigin {
        x: copy.source_origin[0],
        y: copy.source_origin[1],
        z: copy.source_origin[2],
    };
    let size = MTLSize {
        width: copy.size[0],
        height: copy.size[1],
        depth: copy.size[2],
    };
    // SAFETY: `enc` is a live blit encoder, the texture is registry-held and
    // the buffer is retained for the synchronous submission; every
    // level/slice/origin/size/pitch was checked before the selector is sent.
    unsafe {
        type Fn = unsafe extern "C" fn(
            objc::Id,
            objc::Sel,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
            MTLSize,
            objc::Id,
            usize,
            usize,
            usize,
        );
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:bytesPerRow:bytesPerImage:"),
            copy.source.texture,
            copy.source.slice,
            copy.source.level,
            origin,
            size,
            copy.buffer,
            copy.destination_offset,
            copy.bytes_per_row,
            copy.bytes_per_image,
        );
    }
    Ok(())
}

/// Copies one pitched buffer image into a texture subresource.
///
/// The row pitch is supplied by the caller and validated against the live
/// destination extent by [`BufferTextureCopy::validate`], so a stride mismatch
/// is an explicit error before any encoder call.
pub(crate) fn copy_buffer_to_texture(
    enc: objc::Id,
    copy: &BufferTextureCopy,
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    copy.validate()?;
    crate::macos::present::note_copy_destination_object(copy.destination.texture);
    let origin = MTLOrigin {
        x: copy.destination_origin[0],
        y: copy.destination_origin[1],
        z: copy.destination_origin[2],
    };
    let size = MTLSize {
        width: copy.size[0],
        height: copy.size[1],
        depth: copy.size[2],
    };
    // SAFETY: `enc` is a live blit encoder, the buffer is registry-held for the
    // synchronous submission, the texture is registry-held, and every
    // level/slice/origin/size/pitch was checked before the selector is sent.
    unsafe {
        type Fn = unsafe extern "C" fn(
            objc::Id,
            objc::Sel,
            objc::Id,
            usize,
            usize,
            usize,
            MTLSize,
            objc::Id,
            usize,
            usize,
            MTLOrigin,
        );
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            copy.buffer,
            copy.source_offset,
            copy.bytes_per_row,
            copy.bytes_per_image,
            size,
            copy.destination.texture,
            copy.destination.slice,
            copy.destination.level,
            origin,
        );
    }
    Ok(())
}

/// Exact row layout of one texel box in a texture's storage format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegionLayout {
    /// Exact bytes one copied row occupies, without any pitch padding.
    pub(crate) row_bytes: usize,
    /// Byte alignment one row pitch and source offset must respect: one texel
    /// for an uncompressed format, one 4x4 block for a BC format.
    pub(crate) alignment: usize,
}

/// Exact row layout of `size` texels starting at `origin` in `format`.
///
/// A depth/stencil format has no CPU texel layout here and is
/// [`MetalError::NotSupported`]. A block-compressed box must cover whole 4x4
/// blocks in X and Y: Metal refuses a partially covered block, so the origin
/// and extent are checked before any encoder call.
pub(crate) fn region_layout(
    format: TextureFormat,
    origin: [usize; 3],
    size: [usize; 3],
) -> Result<RegionLayout, MetalError> {
    if size.contains(&0) {
        return Err(MetalError::InvalidArg(
            "texture region width, height and depth must be nonzero",
        ));
    }
    if format.is_depth_stencil() {
        return Err(MetalError::NotSupported(
            "a depth or stencil texture has no CPU texel byte layout",
        ));
    }
    if let Some(bytes_per_pixel) = format.bytes_per_pixel() {
        let alignment = bytes_per_pixel as usize;
        let row_bytes = size[0]
            .checked_mul(alignment)
            .ok_or(MetalError::InvalidArg("texture row size overflows usize"))?;
        return Ok(RegionLayout {
            row_bytes,
            alignment,
        });
    }
    let block_bytes = format.block_bytes().ok_or(MetalError::NotSupported(
        "texture format has no texel byte layout",
    ))? as usize;
    for axis in 0..2 {
        if !origin[axis].is_multiple_of(4) || !size[axis].is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "a block-compressed region must cover whole 4x4 blocks",
            ));
        }
    }
    let row_bytes = (size[0] / 4)
        .checked_mul(block_bytes)
        .ok_or(MetalError::InvalidArg("texture row size overflows usize"))?;
    Ok(RegionLayout {
        row_bytes,
        alignment: block_bytes,
    })
}

/// Validates one CPU byte range against the destination box it uploads.
///
/// Returns the exact row size. The pitch must be at least one exact row,
/// aligned to one texel (or one BC block), and `len` must cover the pitched
/// rows plus the exact bytes of the final row. `size[2]` must be one: the seam
/// copies one destination depth slice per call, so a deeper box is a named
/// error rather than a silently truncated copy.
fn upload_layout(
    format: TextureFormat,
    origin: [usize; 3],
    size: [usize; 3],
    bytes_per_row: usize,
    len: usize,
) -> Result<usize, MetalError> {
    if size[2] != 1 {
        return Err(MetalError::InvalidArg(
            "a CPU upload covers exactly one destination depth slice",
        ));
    }
    let layout = region_layout(format, origin, size)?;
    if bytes_per_row == 0 {
        return Err(MetalError::InvalidArg(
            "texture upload row pitch must be nonzero",
        ));
    }
    if bytes_per_row < layout.row_bytes {
        return Err(MetalError::InvalidArg(
            "texture upload row pitch is smaller than one exact row",
        ));
    }
    if !bytes_per_row.is_multiple_of(layout.alignment) {
        return Err(MetalError::InvalidArg(
            "texture upload row pitch is not aligned to one texel or block",
        ));
    }
    // A block-compressed copy has one buffer row per 4x4 block row, so an
    // 8-texel-tall BC box is two buffer rows, not eight.
    let rows = if format.is_block_compressed() {
        size[1] / 4
    } else {
        size[1]
    };
    let needed = bytes_per_row
        .checked_mul(rows - 1)
        .and_then(|pitched_rows| pitched_rows.checked_add(layout.row_bytes))
        .ok_or(MetalError::InvalidArg(
            "texture upload byte range overflows",
        ))?;
    if len < needed {
        return Err(MetalError::InvalidArg(
            "the CPU byte range is smaller than the pitched upload box",
        ));
    }
    Ok(layout.row_bytes)
}

/// Uploads a host byte range into one texture subresource (ADR-069).
///
/// The bytes are staged into a shared `MTLBuffer` and encoded with the same
/// `copyFromBuffer:...toTexture:...` selector as [`copy_buffer_to_texture`];
/// the caller owns the command buffer and must commit and complete it before
/// the texture is read. `bytes` is host memory: this function never
/// dereferences a guest address, so an xmem-backed texture must first copy or
/// otherwise resolve its guest range to host bytes.
///
/// The live texture's pixel format decides the exact row size, so a format
/// without a CPU texel layout (depth/stencil) is [`MetalError::NotSupported`].
/// An out-of-range subresource or box, a short pitch or a short byte range is
/// a named [`MetalError`], never a silent no-op.
pub(crate) fn upload_texture_bytes(
    enc: objc::Id,
    texture: objc::Id,
    subresource: TextureSubresourceRef,
    bytes: &[u8],
    bytes_per_row: usize,
    origin: [usize; 3],
    size: [usize; 3],
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    if bytes.is_empty() {
        return Err(MetalError::InvalidArg("texture upload byte range is empty"));
    }
    let geometry = validate_subresource("destination", subresource)?;
    validate_box("destination", subresource, origin, size)?;
    let format = TextureFormat::from_mtl_pixel_format(geometry.pixel_format).ok_or(
        MetalError::NotSupported("texture pixel format has no CPU upload layout"),
    )?;
    upload_layout(format, origin, size, bytes_per_row, bytes.len())?;

    // Stage into a shared buffer so the GPU reads host bytes without a
    // second copy on the guest side. The blit encoder references the buffer
    // until the command buffer completes, so releasing our +1 here is safe.
    // SAFETY: `texture` is live; `device` is its MTLDevice property.
    let device = unsafe { objc::msg_send_id_0(texture, objc::sel(c"device")) };
    if device.is_null() {
        return Err(MetalError::InternalError(
            "MTLTexture.device is nil".to_string(),
        ));
    }
    // SAFETY: `device` is live, `bytes.len()` is nonzero, and storage mode `0`
    // is `MTLResourceStorageModeShared`; the result is retained (+1).
    let buffer =
        ObjcObject::from_retained(unsafe { objc::msg_send_new_buffer(device, bytes.len(), 0) })
            .ok_or_else(|| {
                MetalError::InternalError("texture upload staging buffer is null".to_string())
            })?;
    // SAFETY: a shared buffer exposes writable `contents` for its length.
    let contents = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) };
    if contents.is_null() {
        return Err(MetalError::InternalError(
            "texture upload staging buffer has no CPU-visible contents".to_string(),
        ));
    }
    // SAFETY: `bytes` is valid for `bytes.len()` reads and `contents` is
    // writable for the same length; the ranges do not overlap.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.cast::<u8>(), bytes.len());
    }

    copy_buffer_to_texture(
        enc,
        &BufferTextureCopy {
            buffer: buffer.as_raw(),
            source_offset: 0,
            bytes_per_row,
            bytes_per_image: 0,
            destination: subresource,
            destination_origin: origin,
            size,
        },
    )
}

/// Aligned row pitch a texture<->buffer blit hop uses, in bytes.
///
/// Metal's blit encoder is strictest about a buffer-side row pitch on macOS, so
/// the recast uses one 256-byte-aligned pitch on both hops. The registry's own
/// texture readback already copies BCn rows at the same 256-byte alignment, so
/// this is the pitch the existing hardware proofs validate, not a guess. A row
/// is `k * 8` or `k * 16` bytes for the formats this path accepts, so 256 never
/// splits a texel or a block.
const RECAST_ROW_ALIGNMENT: usize = 256;

/// Largest number of transient recast buffers the process keeps.
///
/// One buffer per size class, reused across copies and submissions, so a live
/// path never allocates per texel or per row. The bound keeps the retained GPU
/// memory fixed; a ninth size class evicts the least recently used one.
const RECAST_BUFFER_MAX: usize = 8;

/// Largest recast buffer the process keeps cached, in bytes.
///
/// A bigger recast allocates its buffer for that copy and drops it with the
/// submission, so one huge copy cannot pin its whole staging size for the
/// process lifetime.
const RECAST_BUFFER_CACHE_MAX_BYTES: usize = 4 << 20;

/// One cached transient buffer, keyed by device and length.
struct RecastBuffer {
    device: usize,
    len: usize,
    buffer: ObjcObject,
}

static RECAST_BUFFERS: OnceLock<Mutex<Vec<RecastBuffer>>> = OnceLock::new();

/// Returns a retained transient buffer of at least `len` bytes on `device`.
///
/// The cache holds one buffer per `(device, len)` size class so repeated
/// recasts of the same shape reuse the same allocation. The returned reference
/// keeps the buffer alive until the encoded copy has completed.
fn recast_buffer(device: objc::Id, len: usize) -> Result<ObjcObject, MetalError> {
    if device.is_null() {
        return Err(MetalError::InternalError(
            "texture has no MTLDevice".to_string(),
        ));
    }
    let device_key = device as usize;
    let retained = |buffer: &ObjcObject| {
        // SAFETY: `buffer` is a live `MTLBuffer`; `retain` returns the same
        // object with one more reference.
        ObjcObject::from_retained(unsafe {
            objc::msg_send_id_0(buffer.as_raw(), objc::sel(c"retain"))
        })
    };
    if len <= RECAST_BUFFER_CACHE_MAX_BYTES
        && let Ok(mut cache) = RECAST_BUFFERS.get_or_init(|| Mutex::new(Vec::new())).lock()
        && let Some(position) = cache
            .iter()
            .position(|entry| entry.device == device_key && entry.len >= len)
    {
        let entry = cache.remove(position);
        let held = retained(&entry.buffer).ok_or_else(|| {
            MetalError::InternalError("recast buffer retain returned null".to_string())
        })?;
        cache.insert(0, entry);
        return Ok(held);
    }
    // SAFETY: `device` is a live `MTLDevice`, `len` is nonzero, and storage
    // mode `0` is `MTLResourceStorageModeShared`; the result is retained (+1).
    let buffer = ObjcObject::from_retained(unsafe {
        objc::msg_send_new_buffer(device, len, MTL_RESOURCE_STORAGE_MODE_SHARED)
    })
    .ok_or_else(|| {
        MetalError::InternalError(format!(
            "recast staging MTLBuffer allocation of {len} bytes returned null"
        ))
    })?;
    let held = retained(&buffer).ok_or_else(|| {
        MetalError::InternalError("recast buffer retain returned null".to_string())
    })?;
    if len > RECAST_BUFFER_CACHE_MAX_BYTES {
        return Ok(held);
    }
    if let Ok(mut cache) = RECAST_BUFFERS.get_or_init(|| Mutex::new(Vec::new())).lock() {
        cache.insert(
            0,
            RecastBuffer {
                device: device_key,
                len,
                buffer,
            },
        );
        cache.truncate(RECAST_BUFFER_MAX);
    }
    Ok(held)
}

/// Exact bytes in one row of `width` texels at raw pixel format `mtl`.
fn exact_row_bytes(mtl: usize, width: usize) -> Option<usize> {
    match storage_bytes(mtl)? {
        StorageBytes::Texel(bytes) => width.checked_mul(bytes),
        StorageBytes::Block(bytes) => width.div_ceil(4).checked_mul(bytes),
    }
}

/// Texel rows one blit hop of `height` texels covers on a texture of `mtl`.
///
/// A block-compressed texture has one buffer row per 4x4 block row, so an
/// 8-texel-tall BC box is two rows.
fn buffer_rows(mtl: usize, height: usize) -> usize {
    match storage_bytes(mtl) {
        Some(StorageBytes::Block(_)) => height.div_ceil(4),
        _ => height,
    }
}

/// One legal texel-per-block recast copy.
///
/// A guest may type-pun a block-compressed surface as an uncompressed UINT
/// surface, so one source texel is byte-identical to one destination 4x4 block
/// and the byte counts agree. Metal has no texture-to-texture blit for that
/// pair, so the copy runs through one transient `MTLBuffer` on the caller's
/// blit encoder: `copyFromTexture:...toBuffer:...` followed by
/// `copyFromBuffer:...toTexture:...`, in submission order. No CPU staging of
/// pixel data, no `getBytes:`/`replaceRegion:`, no wait.
pub(crate) struct TextureRecast {
    /// Source subresource.
    source: TextureSubresourceRef,
    /// Source box origin, in source texels.
    source_origin: [usize; 3],
    /// Source box size, in source texels.
    source_size: [usize; 3],
    /// Destination subresource.
    destination: TextureSubresourceRef,
    /// Destination box origin, in destination texels.
    destination_origin: [usize; 3],
    /// Destination box size, in destination texels.
    destination_size: [usize; 3],
    /// The classified staging operation.
    relation: CopyRelation,
    /// Transient buffer both hops share, owned until the copy has completed.
    buffer: ObjcObject,
    /// Aligned row pitch used on both hops, in bytes.
    bytes_per_row: usize,
}

impl TextureRecast {
    /// Validates both boxes and acquires the transient buffer.
    ///
    /// Both hops use one pitch and one row count: a source box and a
    /// destination box of one texel per block have the same exact row bytes and
    /// the same number of buffer rows, so the bytes the first hop writes are
    /// exactly the bytes the second hop reads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        source: TextureSubresourceRef,
        source_origin: [usize; 3],
        source_size: [usize; 3],
        destination: TextureSubresourceRef,
        destination_origin: [usize; 3],
        destination_size: [usize; 3],
        relation: CopyRelation,
    ) -> Result<Self, MetalError> {
        let source_geometry = validate_subresource("source", source)?;
        let destination_geometry = validate_subresource("destination", destination)?;
        validate_box("source", source, source_origin, source_size)?;
        validate_box(
            "destination",
            destination,
            destination_origin,
            destination_size,
        )?;
        let (source_row, rows) = if relation == CopyRelation::DepthPlane {
            if source_size != destination_size || source_size[2] != 1
                || source_geometry.sample_count != 1 || destination_geometry.sample_count != 1
            {
                return Err(MetalError::InvalidArg("depth-plane copy requires matching single-sample 2D boxes"));
            }
            let row = source_size[0].checked_mul(size_of::<f32>())
                .ok_or(MetalError::InvalidArg("depth-plane row size overflows"))?;
            (row, source_size[1])
        } else {
            let source_row = exact_row_bytes(source_geometry.pixel_format, source_size[0]).ok_or(
                MetalError::InvalidArg("recast source row is not one whole texel or block"),
            )?;
            let destination_row =
                exact_row_bytes(destination_geometry.pixel_format, destination_size[0]).ok_or(
                    MetalError::InvalidArg("recast destination row is not one whole texel or block"),
                )?;
            if source_row != destination_row {
                return Err(MetalError::InvalidArg(
                    "recast source and destination rows are not byte-identical",
                ));
            }
            let rows = buffer_rows(source_geometry.pixel_format, source_size[1]);
            if rows != buffer_rows(destination_geometry.pixel_format, destination_size[1]) {
                return Err(MetalError::InvalidArg(
                    "recast source and destination rows do not agree",
                ));
            }
            (source_row, rows)
        };
        let bytes_per_row = source_row.next_multiple_of(RECAST_ROW_ALIGNMENT);
        if bytes_per_row == 0 || rows == 0 {
            return Err(MetalError::InvalidArg("recast copy box is empty"));
        }
        let len = bytes_per_row
            .checked_mul(rows)
            .ok_or(MetalError::InvalidArg(
                "recast staging size overflows usize",
            ))?;
        // SAFETY: `source.texture` is a live `MTLTexture` and `device` is its
        // immutable `MTLDevice` property.
        let device = unsafe { objc::msg_send_id_0(source.texture, objc::sel(c"device")) };
        Ok(Self {
            source,
            source_origin,
            source_size,
            destination,
            destination_origin,
            destination_size,
            relation,
            buffer: recast_buffer(device, len)?,
            bytes_per_row,
        })
    }
}

/// Encodes one texel-per-block recast as texture -> buffer -> texture.
///
/// Both hops are recorded on the same `MTLBlitCommandEncoder` in submission
/// order, so Metal's own encoder ordering is the only synchronisation needed:
/// no fence, no commit, no wait, and no host read.
pub(crate) fn copy_texture_recast(enc: objc::Id, recast: &TextureRecast) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    note_copy_path(recast.relation);
    note_copy_event(
        BlitCopyKind::CopyTextureRegion,
        recast.source.texture,
        recast.destination.texture,
    );
    crate::macos::present::note_copy_destination_object(recast.destination.texture);
    let origin = |values: [usize; 3]| MTLOrigin {
        x: values[0],
        y: values[1],
        z: values[2],
    };
    // SAFETY: `enc` is a live blit encoder, both textures and the buffer are
    // held for this submission, and both boxes were checked against live
    // geometry with a pitch that never splits a texel or a block.
    unsafe {
        copy_texture_to_buffer(
            enc,
            recast.source.texture,
            recast.source.slice,
            recast.source.level,
            origin(recast.source_origin),
            MTLSize {
                width: recast.source_size[0],
                height: recast.source_size[1],
                depth: recast.source_size[2],
            },
            recast.buffer.as_raw(),
            0,
            recast.bytes_per_row,
            // MTLBlitOptionDepthFromDepthStencil.
            usize::from(recast.relation == CopyRelation::DepthPlane),
        );
    }
    copy_buffer_to_texture(
        enc,
        &BufferTextureCopy {
            buffer: recast.buffer.as_raw(),
            source_offset: 0,
            bytes_per_row: recast.bytes_per_row,
            bytes_per_image: 0,
            destination: recast.destination,
            destination_origin: recast.destination_origin,
            size: recast.destination_size,
        },
    )
}

/// One byte-exact staged copy: exact source rows -> transient buffer -> exact
/// destination rows.
///
/// Both hops use their own exact row bytes, so the transient buffer is one
/// contiguous byte stream: no padding on either side, no channel or sRGB
/// interpretation, no invented compression. The constructor proves the two
/// addressed boxes cover the same byte count before any selector exists.
pub(crate) struct TextureStaged {
    /// Source subresource.
    source: TextureSubresourceRef,
    /// Source box origin, in source texels.
    source_origin: [usize; 3],
    /// Source box size, in source texels.
    source_size: [usize; 3],
    /// Destination subresource.
    destination: TextureSubresourceRef,
    /// Destination box origin, in destination texels.
    destination_origin: [usize; 3],
    /// Destination box size, in destination texels.
    destination_size: [usize; 3],
    /// Transient buffer both hops share, owned until the copy has completed.
    buffer: ObjcObject,
    /// Exact source row bytes: the first hop's buffer pitch.
    source_bytes_per_row: usize,
    /// Exact destination row bytes: the second hop's buffer pitch.
    destination_bytes_per_row: usize,
}

impl TextureStaged {
    /// Validates both boxes, proves equal byte totals and acquires the buffer.
    pub(crate) fn new(
        source: TextureSubresourceRef,
        source_origin: [usize; 3],
        source_size: [usize; 3],
        destination: TextureSubresourceRef,
        destination_origin: [usize; 3],
        destination_size: [usize; 3],
    ) -> Result<Self, MetalError> {
        let source_geometry = validate_subresource("source", source)?;
        let destination_geometry = validate_subresource("destination", destination)?;
        // A block-compressed side addresses its origin in blocks; the encoder
        // takes texels, exactly as the recast path already scales it.
        let source_origin = scale_block_origin(source_origin, source_geometry.pixel_format);
        let destination_origin =
            scale_block_origin(destination_origin, destination_geometry.pixel_format);
        validate_box("source", source, source_origin, source_size)?;
        validate_box(
            "destination",
            destination,
            destination_origin,
            destination_size,
        )?;
        let source_row = exact_row_bytes(source_geometry.pixel_format, source_size[0]).ok_or(
            MetalError::InvalidArg("staged source row is not one whole texel or block"),
        )?;
        let destination_row =
            exact_row_bytes(destination_geometry.pixel_format, destination_size[0]).ok_or(
                MetalError::InvalidArg("staged destination row is not one whole texel or block"),
            )?;
        let source_rows = buffer_rows(source_geometry.pixel_format, source_size[1]);
        let destination_rows = buffer_rows(destination_geometry.pixel_format, destination_size[1]);
        let source_total = source_row
            .checked_mul(source_rows)
            .ok_or(MetalError::InvalidArg("staged source byte range overflows"))?;
        let destination_total = destination_row
            .checked_mul(destination_rows)
            .ok_or(MetalError::InvalidArg("staged destination byte range overflows"))?;
        if source_total == 0 || source_total != destination_total {
            return Err(MetalError::InvalidArg(
                "staged copy sides do not cover the same bytes",
            ));
        }
        // SAFETY: `source.texture` is a live `MTLTexture` and `device` is its
        // immutable `MTLDevice` property.
        let device = unsafe { objc::msg_send_id_0(source.texture, objc::sel(c"device")) };
        Ok(Self {
            source,
            source_origin,
            source_size,
            destination,
            destination_origin,
            destination_size,
            buffer: recast_buffer(device, source_total)?,
            source_bytes_per_row: source_row,
            destination_bytes_per_row: destination_row,
        })
    }
}

/// A wire origin in texels for a block-compressed side that addresses blocks.
fn scale_block_origin(origin: [usize; 3], mtl: usize) -> [usize; 3] {
    if matches!(storage_bytes(mtl), Some(StorageBytes::Block(_))) {
        [
            origin[0].saturating_mul(4),
            origin[1].saturating_mul(4),
            origin[2],
        ]
    } else {
        origin
    }
}

/// Encodes one byte-exact staged copy as texture -> buffer -> texture.
///
/// Both hops are recorded on the same blit encoder in submission order. The
/// first hop lays down exact source rows with no padding; the second reads the
/// same contiguous bytes back as exact destination rows with no padding.
pub(crate) fn copy_texture_staged(
    enc: objc::Id,
    staged: &TextureStaged,
) -> Result<(), MetalError> {
    if enc.is_null() {
        return Err(MetalError::InternalError("blit encoder is nil".to_string()));
    }
    note_copy_path(CopyRelation::StagedBytes);
    note_copy_event(
        BlitCopyKind::CopyTextureRegion,
        staged.source.texture,
        staged.destination.texture,
    );
    crate::macos::present::note_copy_destination_object(staged.destination.texture);
    let origin = |values: [usize; 3]| MTLOrigin {
        x: values[0],
        y: values[1],
        z: values[2],
    };
    // SAFETY: `enc` is a live blit encoder, both textures and the buffer are
    // held for this submission, and both boxes were checked against live
    // geometry with exact row pitches.
    unsafe {
        copy_texture_to_buffer(
            enc,
            staged.source.texture,
            staged.source.slice,
            staged.source.level,
            origin(staged.source_origin),
            MTLSize {
                width: staged.source_size[0],
                height: staged.source_size[1],
                depth: staged.source_size[2],
            },
            staged.buffer.as_raw(),
            0,
            staged.source_bytes_per_row,
            0,
        );
    }
    copy_buffer_to_texture(
        enc,
        &BufferTextureCopy {
            buffer: staged.buffer.as_raw(),
            source_offset: 0,
            bytes_per_row: staged.destination_bytes_per_row,
            bytes_per_image: 0,
            destination: staged.destination,
            destination_origin: staged.destination_origin,
            size: staged.destination_size,
        },
    )
}

/// Encodes `copyFromTexture:...toBuffer:...` for one 2D image.
///
/// # Safety
///
/// `enc` must be a live blit encoder, `texture` and `buffer` must be live
/// resources held for the submission, and the box, offset and row pitch must
/// stay inside both.
unsafe fn copy_texture_to_buffer(
    enc: objc::Id,
    texture: objc::Id,
    slice: usize,
    level: usize,
    origin: MTLOrigin,
    size: MTLSize,
    buffer: objc::Id,
    offset: usize,
    bytes_per_row: usize,
    options: usize,
) {
    type Fn = unsafe extern "C" fn(
        objc::Id,
        objc::Sel,
        objc::Id,
        usize,
        usize,
        MTLOrigin,
        MTLSize,
        objc::Id,
        usize,
        usize,
        usize,
        usize,
    );
    // SAFETY: caller supplies a live blit encoder and live Metal objects; the
    // per-image stride is `0` because one call copies one depth image.
    let send: Fn = unsafe { std::mem::transmute(objc::msg_send_entry()) };
    // SAFETY: argument layout matches the selector declaration.
    unsafe {
        send(
            enc,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:"),
            texture,
            slice,
            level,
            origin,
            size,
            buffer,
            offset,
            bytes_per_row,
            0,
            options,
        );
    }
}

/// Validates a multisample resolve against both live textures.
pub(crate) fn validate_resolve(
    source: TextureSubresourceRef,
    destination: TextureSubresourceRef,
) -> Result<(), MetalError> {
    let src = validate_subresource("source", source)?;
    let dst = validate_subresource("destination", destination)?;
    if src.sample_count <= 1 {
        return Err(MetalError::InvalidArg(
            "resolve source must be a multisample texture",
        ));
    }
    if dst.sample_count != 1 {
        return Err(MetalError::InvalidArg(
            "resolve destination must be a single-sample texture",
        ));
    }
    if src.pixel_format != dst.pixel_format {
        return Err(MetalError::InvalidArg(
            "resolve source and destination pixel formats must match",
        ));
    }
    if level_extent(&src, source.level) != level_extent(&dst, destination.level) {
        return Err(MetalError::InvalidArg(
            "resolve source and destination dimensions must match",
        ));
    }
    Ok(())
}

/// Resolves one multisample subresource into a single-sample subresource.
///
/// `command_buffer` is the caller's uncommitted `MTLCommandBuffer`; no encoder
/// may be open when this is called. The resolve is encoded as an empty render
/// pass with a `StoreAndMultisampleResolve` colour attachment.
pub(crate) fn encode_resolve(
    command_buffer: objc::Id,
    source: TextureSubresourceRef,
    destination: TextureSubresourceRef,
) -> Result<(), MetalError> {
    if command_buffer.is_null() {
        return Err(MetalError::InvalidArg("command buffer is nil"));
    }
    validate_resolve(source, destination)?;
    note_copy_event(
        BlitCopyKind::ResolveSubresource,
        source.texture,
        destination.texture,
    );
    crate::macos::present::note_copy_destination_object(destination.texture);

    let _pool = AutoreleasePool::new();
    let cls = objc::class(c"MTLRenderPassDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class factory and the descriptor is
    // autoreleased into the pool above.
    let descriptor = unsafe { objc::msg_send_id_0(cls, objc::sel(c"renderPassDescriptor")) };
    if descriptor.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor creation returned null".to_string(),
        ));
    }
    // SAFETY: `descriptor` is a live render pass descriptor.
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor.colorAttachments is nil".to_string(),
        ));
    }
    // SAFETY: index 0 is below the declared 1..=8 colour attachment limit.
    let attachment =
        unsafe { objc::msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), 0) };
    if attachment.is_null() {
        return Err(MetalError::InternalError(
            "colour attachment descriptor is nil".to_string(),
        ));
    }
    // SAFETY: both textures are registry-held and validated; the values are
    // documented `MTLLoadAction`/`MTLStoreAction` encodings and subresource
    // indices.
    unsafe {
        objc::msg_send_void_1(attachment, objc::sel(c"setTexture:"), source.texture);
        objc::msg_send_void_1(
            attachment,
            objc::sel(c"setResolveTexture:"),
            destination.texture,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setLoadAction:"),
            MTL_LOAD_ACTION_LOAD,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setStoreAction:"),
            MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE,
        );
        objc::msg_send_void_usize(attachment, objc::sel(c"setLevel:"), source.level);
        objc::msg_send_void_usize(attachment, objc::sel(c"setSlice:"), source.slice);
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setResolveLevel:"),
            destination.level,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setResolveSlice:"),
            destination.slice,
        );
    }

    // SAFETY: `command_buffer` is live and uncommitted with no open encoder;
    // `descriptor` is live for this pool.
    let encoder =
        crate::macos::gpu_fault::begin_render_encoder(command_buffer, descriptor, 0, 0);
    if encoder.is_null() {
        return Err(MetalError::InternalError(
            "MTLCommandBuffer.renderCommandEncoderWithDescriptor returned null".to_string(),
        ));
    }
    // SAFETY: `encoder` is a live render encoder that recorded only the resolve
    // store action.
    unsafe { objc::msg_send_void_0(encoder, objc::sel(c"endEncoding")) };
    Ok(())
}

/// Creates a private multisample colour target for resolve proofs.
///
/// Metal resolves multisample content through a render-pass store action, so
/// producing a multisample source needs a texture type the single-sample
/// [`DirectMetalTransport::create_render_target_2d`] cannot create. This helper
/// keeps that creation in the blit module and out of production paths.
pub fn create_multisample_render_target(
    transport: &DirectMetalTransport,
    width: u32,
    height: u32,
    format: PixelFormat,
    sample_count: usize,
) -> Result<RenderTarget, MetalError> {
    if width == 0 || height == 0 || width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION
    {
        return Err(MetalError::InvalidArg(
            "multisample target dimensions are zero or oversized",
        ));
    }
    if !format.is_color() {
        return Err(MetalError::InvalidArg(
            "multisample target must use a colour pixel format",
        ));
    }
    if !matches!(sample_count, 2 | 4 | 8) {
        return Err(MetalError::InvalidArg(
            "multisample target sample count must be 2, 4 or 8",
        ));
    }

    let _pool = AutoreleasePool::new();
    let cls = objc::class(c"MTLTextureDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLTextureDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class; the selector takes documented
    // `MTLPixelFormat`, `NSUInteger` and `BOOL` arguments.
    let described = unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, usize, u8) -> objc::Id;
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            cls,
            objc::sel(c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            format.mtl_pixel_format(),
            width as usize,
            height as usize,
            0,
        )
    };
    // The class factory returns an autoreleased descriptor; it is owned by the
    // pool above, so it must not be adopted as a retained object (doing so
    // over-releases it when the pool drains and crashes).
    if described.is_null() {
        return Err(MetalError::InternalError(
            "MTLTextureDescriptor creation returned null".to_string(),
        ));
    }
    let descriptor = described;
    // SAFETY: `descriptor` is a live texture descriptor and each value is a
    // documented `MTLTextureType`/sample count/storage/usage encoding.
    unsafe {
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setTextureType:"),
            MTL_TEXTURE_TYPE_2D_MULTISAMPLE,
        );
        objc::msg_send_void_usize(descriptor, objc::sel(c"setSampleCount:"), sample_count);
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setStorageMode:"),
            MTL_STORAGE_MODE_PRIVATE,
        );
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setUsage:"),
            MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_RENDER_TARGET,
        );
    }

    // SAFETY: `transport` owns a valid `MTLDevice` and `descriptor` is a live
    // descriptor; the returned texture is retained (+1).
    let texture = unsafe {
        objc::msg_send_id_1(
            transport.device_raw(),
            objc::sel(c"newTextureWithDescriptor:"),
            descriptor,
        )
    };
    let texture = ObjcObject::from_retained(texture).ok_or_else(|| {
        MetalError::InternalError("MTLDevice.newTextureWithDescriptor returned null".to_string())
    })?;
    RenderTarget::from_objc(texture)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macos::registry::TextureFormat;

    /// Exact rows, padded pitches, block layouts and every rejection the seam
    /// makes before an encoder selector exists.
    #[test]
    fn upload_layout_accepts_padded_pitches_and_rejects_short_ranges() {
        let rgba8 = TextureFormat::Rgba8Unorm;
        // Width 6 is 24 exact bytes; pitch 32 is legal padding.
        assert_eq!(
            upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 32, 32 * 4 + 24)
                .expect("a padded pitch with a full final row"),
            24
        );
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 32, 32 * 4 + 23).is_err());
        // A pitch below one exact row, misaligned, or zero is named.
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 20, 4096).is_err());
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 30, 4096).is_err());
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 1], 0, 4096).is_err());
        // One call copies one destination depth slice.
        assert!(upload_layout(rgba8, [0, 0, 0], [6, 5, 2], 32, 1 << 20).is_err());
    }

    #[test]
    fn upload_layout_handles_rgba16f_and_block_compressed_rows() {
        let rgba16f = TextureFormat::Rgba16Float;
        // 5 texels * 8 bytes = 40 exact bytes; 48 is a legal pitch.
        assert_eq!(
            upload_layout(rgba16f, [0, 0, 0], [5, 3, 1], 48, 48 * 2 + 40)
                .expect("an 8-byte texel pitch"),
            40
        );
        // 44 is not a multiple of the 8-byte texel.
        assert!(upload_layout(rgba16f, [0, 0, 0], [5, 3, 1], 44, 4096).is_err());

        let bc1 = TextureFormat::Bc1Rgba;
        // 8x8 is 2x2 blocks: 16 bytes per block row, two block rows of data.
        assert_eq!(
            upload_layout(bc1, [0, 0, 0], [8, 8, 1], 16, 16 * 1 + 16)
                .expect("a block-aligned BC1 box"),
            16
        );
        // A 6-wide or 6-tall box does not cover whole blocks.
        assert!(upload_layout(bc1, [0, 0, 0], [6, 8, 1], 16, 4096).is_err());
        assert!(upload_layout(bc1, [2, 0, 0], [4, 4, 1], 8, 8).is_err());
        assert!(upload_layout(bc1, [4, 0, 0], [4, 4, 1], 8, 8).is_ok());

        let bc3 = TextureFormat::Bc3Rgba;
        // 16 bytes per block: an 8-wide row is 32 bytes, one block row.
        assert_eq!(
            upload_layout(bc3, [0, 0, 0], [8, 4, 1], 32, 32).expect("a BC3 block row"),
            32
        );

        // A depth format has no CPU texel layout at all.
        assert!(matches!(
            upload_layout(TextureFormat::Depth32Float, [0, 0, 0], [4, 4, 1], 16, 64),
            Err(MetalError::NotSupported(_))
        ));
    }

    #[test]
    fn upload_texture_bytes_rejects_nil_resources_and_empty_bytes() {
        let subresource = TextureSubresourceRef {
            texture: std::ptr::null_mut(),
            slice: 0,
            level: 0,
        };
        assert!(matches!(
            upload_texture_bytes(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                subresource,
                &[1, 2, 3, 4],
                4,
                [0; 3],
                [1, 1, 1],
            ),
            Err(MetalError::InternalError(_))
        ));
        assert!(matches!(
            upload_texture_bytes(
                0x10 as objc::Id,
                std::ptr::null_mut(),
                subresource,
                &[],
                4,
                [0; 3],
                [1, 1, 1],
            ),
            Err(MetalError::InvalidArg("texture upload byte range is empty"))
        ));
        assert!(matches!(
            upload_texture_bytes(
                0x10 as objc::Id,
                std::ptr::null_mut(),
                subresource,
                &[1, 2, 3, 4],
                4,
                [0; 3],
                [1, 1, 1],
            ),
            Err(MetalError::InvalidArg("texture is nil"))
        ));
    }

    #[test]
    fn copies_classify_into_identical_view_and_recast() {
        let level = [64, 64, 1];
        // One raw pixel format on both ends.
        assert_eq!(
            classify_copy(70, 70, [64, 64, 1], level, level).relation,
            CopyRelation::Identical
        );
        // Every sRGB/linear pair is a view relabel, both directions.
        for (linear, srgb) in [(70usize, 71usize), (80, 81), (130, 131), (135, 134)] {
            assert_eq!(
                classify_copy(linear, srgb, [64, 64, 1], level, level).relation,
                CopyRelation::ViewRelabel,
                "{linear} -> {srgb}"
            );
            assert_eq!(
                classify_copy(srgb, linear, [64, 64, 1], level, level).relation,
                CopyRelation::ViewRelabel,
                "{srgb} -> {linear}"
            );
        }
        // One texel per block, in both directions, expands the block box.
        let plan = classify_copy(103, 130, [16, 16, 1], [16, 16, 1], level);
        assert_eq!(
            plan.relation,
            CopyRelation::TexelRecast(RecastDirection::TexelToBlock)
        );
        assert_eq!(plan.source_box, [16, 16, 1]);
        assert_eq!(plan.destination_box, [64, 64, 1]);
        let plan = classify_copy(130, 103, [16, 16, 1], level, [16, 16, 1]);
        assert_eq!(
            plan.relation,
            CopyRelation::TexelRecast(RecastDirection::BlockToTexel)
        );
        assert_eq!(plan.source_box, [64, 64, 1]);
        assert_eq!(plan.destination_box, [16, 16, 1]);
        for edge in [1usize, 2, 3, 5, 7] {
            let blocks = edge.div_ceil(4);
            let plan = classify_copy(
                123, 153, [blocks, blocks, 1], [blocks, blocks, 1], [edge, edge, 1],
            );
            assert_eq!(plan.relation, CopyRelation::TexelRecast(RecastDirection::TexelToBlock));
            assert_eq!(plan.destination_box, [edge, edge, 1]);
        }
        // A 16-byte texel against an 8-byte block is not one texel per block.
        assert_eq!(
            classify_copy(123, 130, [64, 64, 1], level, level).relation,
            CopyRelation::Refuse(CopyRefusal::RecastTexelSize)
        );
        // Cycle 63: the live 8-byte texel (R32G32_UINT, mtl 103) into a
        // 16-byte block (BC3_UNORM, mtl 134), 128x128 texels -> the whole
        // 512x512 compressed level. One source texel is 8 bytes and one
        // destination block is 16, so no byte-identical one-texel-per-block
        // move exists; the named refusal carries the addressed box unchanged
        // (both ends 128x128) so the host reports exactly what it received.
        let plan = classify_copy(103, 134, [128, 128, 1], [128, 128, 1], [512, 512, 1]);
        assert_eq!(
            plan.relation,
            CopyRelation::Refuse(CopyRefusal::RecastTexelSize)
        );
        assert_eq!(plan.source_box, [128, 128, 1]);
        assert_eq!(plan.destination_box, [128, 128, 1]);
        assert_eq!(CopyRefusal::RecastTexelSize.name(), "recast-texel-size");
        // The same 8-byte texel against an 8-byte block (BC1, mtl 130) is
        // exactly one texel per block and remains the legal recast.
        let plan = classify_copy(103, 130, [128, 128, 1], [128, 128, 1], [512, 512, 1]);
        assert_eq!(
            plan.relation,
            CopyRelation::TexelRecast(RecastDirection::TexelToBlock)
        );
        assert_eq!(plan.source_box, [128, 128, 1]);
        assert_eq!(plan.destination_box, [512, 512, 1]);
        // Boot #173b's exact pair and shape: a 512x512 `R32G32B32A32_UINT`
        // source into a whole 2048x2048 `BC1_UNORM_SRGB` level. One 16-byte
        // source texel is two 8-byte destination blocks, so no byte-identical
        // recast exists and the copy stays a named refusal.
        assert_eq!(
            classify_copy(123, 131, [512, 512, 1], [512, 512, 1], [2048, 2048, 1]).relation,
            CopyRelation::Refuse(CopyRefusal::RecastTexelSize)
        );
        // The same source against a 16-byte block (BC3_UNORM_SRGB) is exactly
        // one texel per block and stays the legal recast.
        let plan = classify_copy(123, 135, [512, 512, 1], [512, 512, 1], [2048, 2048, 1]);
        assert_eq!(
            plan.relation,
            CopyRelation::TexelRecast(RecastDirection::TexelToBlock)
        );
        assert_eq!(plan.destination_box, [2048, 2048, 1]);
        // A source box of 32 texels cannot be one block of a 64-texel level.
        assert_eq!(
            classify_copy(103, 130, [32, 32, 1], [32, 32, 1], level).relation,
            CopyRelation::Refuse(CopyRefusal::RecastExtent)
        );
        // Two compressed formats with different block sizes are neither.
        assert_eq!(
            classify_copy(130, 152, [64, 64, 1], level, level).relation,
            CopyRelation::Refuse(CopyRefusal::FormatFamily)
        );
        assert_eq!(
            classify_copy(130, 70, [64, 64, 1], level, level).relation,
            CopyRelation::Refuse(CopyRefusal::RecastTexelSize)
        );
        // A depth plane has no byte-identical colour twin.
        assert_eq!(
            classify_copy(252, 253, [64, 64, 1], level, level).relation,
            CopyRelation::Refuse(CopyRefusal::DepthFormat)
        );
        // The names are the diagnostic words a boot counts.
        assert_eq!(CopyRelation::Identical.name(), "identical");
        assert_eq!(CopyRelation::ViewRelabel.name(), "view-relabel");
        assert_eq!(
            CopyRelation::TexelRecast(RecastDirection::TexelToBlock).name(),
            "texel-recast-texel-to-block"
        );
        assert_eq!(CopyRefusal::RecastExtent.name(), "recast-extent");
    }

    #[test]
    fn staged_bytes_classifies_equal_byte_boxes_and_refuses_the_rest() {
        // Pair 2's live shape: 128x128 RGBA32_UINT (256 KiB) into a 512x512
        // R16_UNORM level. The source bytes fill 256 whole destination rows.
        let plan = classify_copy(123, 20, [128, 128, 1], [128, 128, 1], [512, 512, 1]);
        assert_eq!(plan.relation, CopyRelation::StagedBytes);
        assert_eq!(plan.source_box, [128, 128, 1]);
        assert_eq!(plan.destination_box, [512, 256, 1]);

        // Pair 1's fitting shape: 512x128 RGBA32_UINT (1 MiB) into a whole
        // 1024x1024 BC7_UNORM level. The width exceeds the one-texel-per-block
        // map, so the staged bridge is the only legal path.
        let plan = classify_copy(123, 152, [512, 128, 1], [512, 512, 1], [1024, 1024, 1]);
        assert_eq!(plan.relation, CopyRelation::StagedBytes);
        assert_eq!(plan.source_box, [512, 128, 1]);
        assert_eq!(plan.destination_box, [1024, 1024, 1]);

        // Pair 1's live shape does not fit: 4 MiB of addressed source bytes
        // cannot fit a 1 MiB destination level, so it keeps the named refusal.
        assert_eq!(
            classify_copy(123, 152, [512, 512, 1], [512, 512, 1], [1024, 1024, 1]).relation,
            CopyRelation::Refuse(CopyRefusal::RecastExtent)
        );

        // Two uncompressed formats of equal storage width that are not an
        // sRGB twin are byte-identical and stage.
        let plan = classify_copy(123, 124, [64, 64, 1], [64, 64, 1], [64, 64, 1]);
        assert_eq!(plan.relation, CopyRelation::StagedBytes);
        assert_eq!(plan.destination_box, [64, 64, 1]);

        // Three 16-byte rows are 144 bytes, not whole 1024-byte destination
        // rows, so the bytes cannot correspond and the pair stays refused.
        assert_eq!(
            classify_copy(123, 20, [3, 3, 1], [3, 3, 1], [512, 512, 1]).relation,
            CopyRelation::Refuse(CopyRefusal::FormatFamily)
        );

        // The C63 pair stays a storage-width refusal: 8-byte texel into
        // 16-byte block is not a staged byte stream.
        assert_eq!(
            classify_copy(103, 134, [128, 128, 1], [128, 128, 1], [512, 512, 1]).relation,
            CopyRelation::Refuse(CopyRefusal::RecastTexelSize)
        );
        assert_eq!(CopyRelation::StagedBytes.name(), "staged-bytes");
    }

    #[test]
    fn the_copy_path_census_counts_every_class_and_names_refusals() {
        reset_copy_trace();
        note_copy_path(CopyRelation::Identical);
        note_copy_path(CopyRelation::ViewRelabel);
        note_copy_path(CopyRelation::TexelRecast(RecastDirection::TexelToBlock));
        note_copy_path(CopyRelation::StagedBytes);
        note_copy_path(CopyRelation::DepthPlane);
        note_copy_path(CopyRelation::Refuse(CopyRefusal::FormatFamily));
        note_copy_path(CopyRelation::Refuse(CopyRefusal::FormatFamily));
        note_copy_path(CopyRelation::Refuse(CopyRefusal::RecastExtent));
        note_copy_path(CopyRelation::Refuse(CopyRefusal::RecastTexelSize));
        note_copy_path(CopyRelation::Refuse(CopyRefusal::SubresourceRange));
        let totals = copy_path_totals();
        assert_eq!(totals.identical, 1);
        assert_eq!(totals.view_relabel, 1);
        assert_eq!(totals.texel_recast, 1);
        assert_eq!(totals.staged_bytes, 1);
        assert_eq!(totals.depth_plane, 1);
        assert_eq!(totals.refused, 5);
        assert_eq!(totals.texel_recast_refused, 1);
        assert_eq!(
            totals.refusal_classes,
            vec![
                ("copy-format-family", 2),
                ("recast-extent", 1),
                ("recast-texel-size", 1),
                ("copy-subresource-range", 1),
            ]
        );
        assert_eq!(
            totals.summary(),
            "identical=1 view_relabel=1 texel_recast=1 staged_bytes=1 refused=5 \
             texel_recast_refused=1 classes={copy-format-family:2,recast-extent:1,\
recast-texel-size:1,copy-subresource-range:1} depth_plane=1"
        );
        reset_copy_trace();
        assert_eq!(copy_path_totals(), CopyPathTotals::default());
    }

    #[test]
    fn macos_blit_level_extent_halves_and_floors_at_one() {
        let geometry = TextureGeometry {
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 7,
            slices: 1,
            pixel_format: 70,
            sample_count: 1,
        };
        assert_eq!(level_extent(&geometry, 0), [64, 64, 1]);
        assert_eq!(level_extent(&geometry, 1), [32, 32, 1]);
        assert_eq!(level_extent(&geometry, 6), [1, 1, 1]);
        assert_eq!(level_extent(&geometry, 9), [1, 1, 1]);
    }

    #[test]
    fn macos_blit_rejects_a_nil_texture_before_any_selector() {
        let subresource = TextureSubresourceRef {
            texture: std::ptr::null_mut(),
            slice: 0,
            level: 0,
        };
        assert!(matches!(
            copy_texture_region(
                std::ptr::null_mut(),
                &TextureRegion {
                    source: subresource,
                    source_origin: [0; 3],
                    destination: subresource,
                    destination_origin: [0; 3],
                    size: [1; 3],
                },
            ),
            Err(MetalError::InternalError(_))
        ));
        assert!(matches!(
            validate_resolve(subresource, subresource),
            Err(MetalError::InvalidArg("texture is nil"))
        ));
    }

    #[test]
    fn the_copy_trace_counts_by_kind_and_is_bounded() {
        reset_copy_trace();
        let first = 0x1000 as objc::Id;
        let second = 0x2000 as objc::Id;
        note_copy_destination(BlitCopyKind::CopyTextureRegion, first);
        note_copy_destination(BlitCopyKind::CopyTextureRegion, first);
        note_copy_destination(BlitCopyKind::ResolveSubresource, second);
        assert_eq!(copy_kind_for(first), Some(BlitCopyKind::CopyTextureRegion));
        assert_eq!(
            copy_kind_for(second),
            Some(BlitCopyKind::ResolveSubresource)
        );
        assert_eq!(
            BlitCopyKind::CopyTextureRegion.as_str(),
            "copy_texture_region"
        );
        assert_eq!(copy_trace_totals(), (2, 1, 0));

        reset_copy_trace();
        for index in 0..(COPY_TRACE_MAX_KEYS + 3) {
            note_copy_destination(
                BlitCopyKind::CopyTextureRegion,
                (0x3000 + index) as objc::Id,
            );
        }
        let (region, resolve, dropped) = copy_trace_totals();
        assert_eq!(region, COPY_TRACE_MAX_KEYS as u64);
        assert_eq!(resolve, 0);
        assert_eq!(dropped, 3);
    }

    #[test]
    fn copy_events_name_source_and_destination_and_are_bounded() {
        reset_copy_trace();
        assert_eq!(copy_event_total(), 0);
        let source = 0x4000 as objc::Id;
        let destination = 0x5000 as objc::Id;
        note_copy_event(BlitCopyKind::CopyTextureRegion, source, destination);
        note_copy_event(BlitCopyKind::ResolveSubresource, source, destination);
        assert_eq!(copy_event_total(), 2);
        let events = copy_events_since(0);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].source, 0x4000);
        assert_eq!(events[0].destination, 0x5000);
        assert_eq!(events[1].kind, BlitCopyKind::ResolveSubresource);
        // A marker at the second event sees only later copies.
        assert!(copy_events_since(2).is_empty());
        // The ring keeps the newest COPY_EVENT_MAX events and counts drops.
        reset_copy_trace();
        for index in 0..(COPY_EVENT_MAX + 4) {
            note_copy_event(
                BlitCopyKind::CopyTextureRegion,
                (0x6000 + index) as objc::Id,
                destination,
            );
        }
        let events = copy_events_since(0);
        assert_eq!(events.len(), COPY_EVENT_MAX);
        assert_eq!(events[0].ordinal, 5);
        assert_eq!(copy_event_total(), (COPY_EVENT_MAX + 4) as u64);
        reset_copy_trace();
    }
}
