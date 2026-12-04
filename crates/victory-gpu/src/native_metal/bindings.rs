//! Guest D3D12 descriptor and root-binding resolution for the native backend.
//!
//! This module is the seam between the Win64 guest and the native host's
//! allocation registry. `victory-gpu` cannot depend on `victory-hle` (the
//! dependency runs the other way), so the guest memory provider is installed
//! at run time as a [`GuestRangeResolver`] and the producer-side helpers below
//! turn guest GPU virtual addresses into the Wire v3 root/descriptor bindings.
//!
//! The contract (ADR-010):
//!
//! * a guest descriptor-table handle resolves to
//!   `(allocation_id, generation, byte_offset, size)` for every descriptor the
//!   table covers, through `xmem::share`;
//! * a root CBV/SRV/UAV GPU virtual address resolves the same way;
//! * resolved ranges populate the Wire v3 root/descriptor bindings;
//! * every referenced backing range stays registered (fence-pinned) until the
//!   GPU completion that retires the submission.
//!
//! [`GuestRange`] is the *pinned backing window*: `byte_offset` is the first
//! covered page's offset in the share file and `size` the page-rounded span
//! (both multiples of [`PAGE`]). A wire binding offsets into that window by
//! the guest address's in-page byte, so an unaligned guest address keeps its
//! exact offset instead of being rounded down.
//!
//! A zero address or handle, an unmapped range, a stale generation and an
//! unsupported descriptor kind are explicit [`ResolveError`]s, never a
//! zero-filled binding.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock};

use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    DescriptorHeapRefV3, DescriptorHeapsV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, IndexBufferBinding, IndexFormat, MAX_DESCRIPTOR_BINDINGS_V3,
    MAX_ROOT_CONSTANT_BYTES_V3, RootBufferView, RootConstantsV3, VertexBuffer,
};
use victory_metal::wire::MAX_RESOURCE_LEN;
use victory_shader::native::{NativeProgram, RootType};

/// The share provider's page: descriptor windows are rounded to it.
pub const PAGE: u64 = 64 * 1024;

/// Why a guest binding could not be resolved into a native range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveError {
    /// The guest address or descriptor handle is zero or malformed.
    Invalid(&'static str),
    /// No shared `xmem` range covers the requested bytes.
    Unmapped { address: u64, len: u64 },
    /// A descriptor entry names a handle this backend cannot express.
    Unsupported(&'static str),
    /// The provider could not pin the resolved backing range.
    Retain(&'static str),
    /// The provider could not retire a pin (a second retirement included).
    Retire(&'static str),
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(why) => write!(f, "invalid guest binding: {why}"),
            Self::Unmapped { address, len } => {
                write!(f, "no shared xmem range for 0x{address:x}+{len}")
            }
            Self::Unsupported(why) => write!(f, "unsupported guest binding: {why}"),
            Self::Retain(why) => write!(f, "guest backing not pinned: {why}"),
            Self::Retire(why) => write!(f, "guest backing not retired: {why}"),
        }
    }
}

impl std::error::Error for ResolveError {}

/// A guest range resolved to one share allocation.
///
/// `byte_offset` and `size` are the page-aligned backing window the provider
/// keeps alive, not necessarily the caller's exact byte range. The wire
/// binding's offset is computed from the original guest address
/// ([`binding_offset`]) so unaligned addresses stay exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GuestRange {
    /// Share allocation id; never zero, never reused.
    pub allocation_id: u64,
    /// Allocation generation; never zero.
    pub generation: u32,
    /// First covered page's byte offset in the share file; a multiple of
    /// [`PAGE`].
    pub byte_offset: u64,
    /// Page-rounded byte length covering the guest range; a non-zero multiple
    /// of [`PAGE`].
    pub size: u64,
}

/// The guest memory registry the native backend resolves and pins through.
///
/// Implemented by the HLE's `xmem::share` provider. `retain` returns a token
/// that names the pin; `retire` releases it after the GPU completion and must
/// refuse a second retirement of the same token (submission bookkeeping that
/// goes wrong is visible, not swallowed).
pub trait GuestRangeResolver: Send + Sync {
    /// Resolves `[guest_address, guest_address + len)` to the share allocation
    /// and backing window that covers it.
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError>;

    /// Resolves only the page that contains `guest_address`, for a caller that
    /// needs the allocation identity and not the bytes (a kind 2
    /// registration).
    ///
    /// A registration names a share allocation, and the host's length for it
    /// is the share file's own length, so the whole multi-chunk resource need
    /// not be one window. Defaults to a one-byte resolution; the created-range
    /// census wrapper overrides this so an allocation probe that succeeds
    /// after a whole-resource gap is not counted as a refusal.
    fn resolve_prefix(&self, guest_address: u64) -> Result<GuestRange, ResolveError> {
        self.resolve(guest_address, 1)
    }

    /// Resolves the longest prefix of `[guest_address, guest_address + len)`
    /// that one share allocation backs contiguously, returning the range and
    /// the prefix's byte length (`1..=len`).
    ///
    /// This is for a *bounds* claim, not an access: a console buffer
    /// descriptor's `NUM_RECORDS × STRIDE` is the hardware's clamp, and an
    /// unbounded one saturates at the wire's 4 GiB cap
    /// ([`MAX_RESOURCE_LEN`]). Its base lies inside a registered allocation;
    /// its claimed end does not. Binding the allocation's remaining bytes is
    /// exactly what the shader can reach without faulting, so the table entry
    /// resolves instead of refusing the whole table.
    ///
    /// The first byte must still resolve: an address no share allocation
    /// backs keeps the provider's own refusal, never a fabricated range. The
    /// returned range must come from a final [`resolve`](Self::resolve) of
    /// the clamped length, so [`retain`](Self::retain) pins exactly it.
    ///
    /// The default is a binary search over [`resolve`](Self::resolve), which
    /// any provider whose resolution is monotone in `len` satisfies; the share
    /// provider overrides it with one page walk.
    fn resolve_clamped(
        &self,
        guest_address: u64,
        len: u64,
    ) -> Result<(GuestRange, u64), ResolveError> {
        let refusal = match self.resolve(guest_address, len) {
            Ok(range) => return Ok((range, len)),
            Err(error) => error,
        };
        if len <= 1 || self.resolve(guest_address, 1).is_err() {
            return Err(refusal);
        }
        // Invariant: `good` resolves, `bad` does not.
        let (mut good, mut bad) = (1u64, len);
        while bad - good > 1 {
            let mid = good + (bad - good) / 2;
            if self.resolve(guest_address, mid).is_ok() {
                good = mid;
            } else {
                bad = mid;
            }
        }
        let range = self.resolve(guest_address, good)?;
        Ok((range, good))
    }

    /// Pins the backing window named by `range` until [`retire`](Self::retire).
    fn retain(&self, range: &GuestRange) -> Result<u64, ResolveError>;

    /// Releases the pin `token` names. A second retirement is an error.
    fn retire(&self, token: u64) -> Result<(), ResolveError>;

    /// Every guest VA range currently backed by a host-visible share file
    /// (ADR-055).
    ///
    /// This is the source of the title-memory page table's address relation:
    /// only ranges the guest actually maps appear, and a provider that cannot
    /// enumerate returns nothing (the default), so a translated shader reads
    /// the zero fallback instead of a guessed page.
    fn mappings(&self) -> Vec<GuestMapping> {
        Vec::new()
    }
}

/// One guest VA range backed by a share allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GuestMapping {
    /// First guest GPU virtual address of the range; 64 KiB aligned.
    pub guest_address: u64,
    /// Share allocation id; never zero.
    pub allocation_id: u64,
    /// Allocation generation; never zero.
    pub generation: u32,
    /// First byte of the range in the share file; 64 KiB aligned.
    pub byte_offset: u64,
    /// Range length; a non-zero multiple of 64 KiB.
    pub length: u64,
}

/// Merges address-sorted mappings that continue one another exactly: the same
/// allocation and generation, contiguous guest addresses and contiguous share
/// file offsets. The page relation is unchanged (each page still names the
/// same allocation byte); only the range count shrinks, so the host's
/// `MAX_RANGES` no longer truncates a title with many adjacent 64 KiB views.
pub fn coalesce_mappings(sorted: Vec<GuestMapping>) -> Vec<GuestMapping> {
    let mut out: Vec<GuestMapping> = Vec::with_capacity(sorted.len());
    for mapping in sorted {
        if let Some(last) = out.last_mut()
            && last.allocation_id == mapping.allocation_id
            && last.generation == mapping.generation
            && last.guest_address.checked_add(last.length) == Some(mapping.guest_address)
            && last.byte_offset.checked_add(last.length) == Some(mapping.byte_offset)
            && let Some(length) = last.length.checked_add(mapping.length)
        {
            last.length = length;
            continue;
        }
        out.push(mapping);
    }
    out
}

#[cfg(test)]
mod coalesce_tests {
    use super::{GuestMapping, coalesce_mappings};

    fn m(guest_address: u64, allocation_id: u64, byte_offset: u64, length: u64) -> GuestMapping {
        GuestMapping {
            guest_address,
            allocation_id,
            generation: 1,
            byte_offset,
            length,
        }
    }

    /// Adjacent views of one file merge; a gap in VA, a jump in file offset or
    /// another allocation each start a new range.
    #[test]
    fn only_exactly_continuing_views_merge() {
        const P: u64 = 0x1_0000;
        let merged = coalesce_mappings(vec![
            m(0x10_0000, 7, 0, P),
            m(0x10_0000 + P, 7, P, P),
            m(0x10_0000 + 2 * P, 7, 2 * P, 2 * P),
            // VA continues but the file offset jumps: kept apart.
            m(0x10_0000 + 4 * P, 7, 9 * P, P),
            // Another allocation.
            m(0x10_0000 + 5 * P, 8, 10 * P, P),
            // A VA gap.
            m(0x20_0000, 8, 11 * P, P),
        ]);
        assert_eq!(
            merged,
            vec![
                m(0x10_0000, 7, 0, 4 * P),
                m(0x10_0000 + 4 * P, 7, 9 * P, P),
                m(0x10_0000 + 5 * P, 8, 10 * P, P),
                m(0x20_0000, 8, 11 * P, P),
            ]
        );
    }

    /// 70,000 adjacent 64 KiB views of one file become one range, so the
    /// 65,536-range cap no longer drops the top of the title's VA space.
    #[test]
    fn many_adjacent_views_fit_under_the_cap() {
        const P: u64 = 0x1_0000;
        let views: Vec<_> = (0..70_000u64)
            .map(|index| m(0x1_0000_0000 + index * P, 3, index * P, P))
            .collect();
        let merged = coalesce_mappings(views);
        assert_eq!(merged, vec![m(0x1_0000_0000, 3, 0, 70_000 * P)]);
    }
}

static RESOLVER: LazyLock<RwLock<Option<Arc<dyn GuestRangeResolver>>>> =
    LazyLock::new(|| RwLock::new(None));

/// Incremented whenever the installed resolver changes.
///
/// The per-thread fast-path cache below compares this once per call instead of
/// taking [`RESOLVER`]'s read lock and cloning the `Arc` (two costs the guest
/// paid on every indirect, descriptor and dispatch operation). A change of
/// resolver invalidates every thread's cached handle.
static RESOLVER_GENERATION: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The installed resolver and the generation it was read at.
    static CACHED_RESOLVER: std::cell::RefCell<Option<(u64, Option<Arc<dyn GuestRangeResolver>>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Installs the process-wide resolver (the HLE installs it under
/// `VICTORY_BACKEND=metal`).
///
/// Returns the resolver it replaced, if any.
pub fn set_resolver<R>(resolver: R) -> Option<Arc<dyn GuestRangeResolver>>
where
    R: GuestRangeResolver + 'static,
{
    set_resolver_arc(Arc::new(resolver))
}

/// Installs an already shared resolver.
pub fn set_resolver_arc(resolver: Arc<dyn GuestRangeResolver>) -> Option<Arc<dyn GuestRangeResolver>> {
    let replaced = RESOLVER
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .replace(resolver);
    RESOLVER_GENERATION.fetch_add(1, Ordering::Release);
    replaced
}

/// Removes the process-wide resolver, if one was installed.
pub fn clear_resolver() -> Option<Arc<dyn GuestRangeResolver>> {
    let removed = RESOLVER
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    RESOLVER_GENERATION.fetch_add(1, Ordering::Release);
    removed
}

/// The generation of the installed resolver (see [`RESOLVER_GENERATION`]).
///
/// A caller caching a resolution compares this to the generation its entries
/// were built under. It changes when the resolver is replaced or cleared, and
/// when a title page is remapped ([`invalidate_resolver_cache`]).
#[inline]
pub fn resolver_generation() -> u64 {
    RESOLVER_GENERATION.load(Ordering::Acquire)
}

/// Invalidates every cached guest resolution.
///
/// Called when the address relation the resolver reports can have changed:
/// the resolver was replaced, or a title page was remapped or aliased. Cheap:
/// one relaxed atomic increment, no lock.
pub fn invalidate_resolver_cache() {
    RESOLVER_GENERATION.fetch_add(1, Ordering::Release);
}

/// The installed resolver without taking the read lock or cloning the `Arc`
/// on the steady-state path.
///
/// The first call on each thread (and every call after the installed resolver
/// changes) reads [`RESOLVER`] once and keeps the `Arc` for the thread; later
/// calls cost one relaxed atomic load and a thread-local borrow. The closure
/// receives the cached handle, so no `Arc` is cloned per operation. Holding a
/// second `Arc` for the thread is harmless: it keeps the resolver alive, which
/// the process installs for its lifetime anyway.
#[inline]
pub fn with_cached_resolver<R>(f: impl FnOnce(Option<&Arc<dyn GuestRangeResolver>>) -> R) -> R {
    let generation = RESOLVER_GENERATION.load(Ordering::Acquire);
    CACHED_RESOLVER.with(|cell| {
        let mut slot = cell.borrow_mut();
        let fresh = matches!(slot.as_ref(), Some((cached, _)) if *cached == generation);
        if !fresh {
            let installed = RESOLVER
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            *slot = Some((generation, installed));
        }
        let (_, resolver) = slot.as_ref().expect("just filled");
        f(resolver.as_ref())
    })
}

/// The installed resolver, if any.
pub fn resolver() -> Option<Arc<dyn GuestRangeResolver>> {
    RESOLVER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// One guest descriptor's or root view's GPU virtual address and byte length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestBinding {
    /// Guest GPU virtual address; never zero.
    pub address: u64,
    /// Referenced byte length; never zero.
    pub len: u64,
}

/// Bytes between consecutive live view descriptors (CBV/SRV/UAV) in a guest
/// descriptor heap.
///
/// This is the view entry of `descriptor.rs`'s per-heap increments
/// `[32, 16, 128, 128]`; the unit tests below compare it with
/// `crate::descriptor::increment_size` so the two cannot drift.
pub const VIEW_DESCRIPTOR_INCREMENT: u64 = 32;

/// Bytes between consecutive live sampler descriptors in a guest descriptor
/// heap (the sampler entry of the same per-heap increments).
pub const SAMPLER_DESCRIPTOR_INCREMENT: u64 = 16;

/// The identity words one bound descriptor heap carries on the wire.
///
/// `resolved` is the share range the [`GuestRangeResolver`] returned for the
/// heap's first descriptor, or `None` when the descriptor memory is not
/// host-visible (runtime-owned host memory, or committed title memory with no
/// share file). A resolved range names a kind-2 allocation id and its
/// allocation byte offset; the offset adds the guest address's in-page byte
/// because the resolver returns a page-aligned window.
///
/// With no range the reference keeps the guest's *provisional* identity:
/// `allocation_id = start` (a guest virtual address, never a kind-2 id),
/// generation 1 and offset 0. The wire requires a nonzero handle, so the
/// provisional form still encodes; the host names it `provisional_identity`
/// instead of pretending it is a lookup miss. A guest virtual address and a
/// kind-2 allocation id are different namespaces, so this function only ever
/// equates them in the provisional case, and that case is never registered.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn descriptor_heap_reference(
    start: u64,
    stride: u32,
    count: u32,
    resolved: Option<GuestRange>,
) -> DescriptorHeapRefV3 {
    let (allocation_id, generation, offset) = match resolved {
        Some(range) if range.allocation_id != 0 && range.generation != 0 => (
            range.allocation_id,
            range.generation,
            range
                .byte_offset
                .saturating_add(start & (PAGE - 1)),
        ),
        _ => (
            // Never zero: a wire heap identity with allocation id 0 is a
            // malformed record the host would refuse before this point.
            start.max(1),
            1,
            0,
        ),
    };
    DescriptorHeapRefV3 {
        allocation_id,
        generation,
        offset,
        gpu_base: start,
        stride,
        count,
        active: true,
    }
}

/// The guest stride of one descriptor of `kind`.
///
/// `kind` must already be known: a field whose kind is not yet classified goes
/// through [`classify_table_field`], and a field whose declared kind and
/// descriptors disagree is [`TableFieldKind::Ambiguous`], which has no
/// increment ([`TableFieldKind::increment`] returns `None`). Nothing in this
/// module picks a kind by default and then asks this function for its stride.
pub fn descriptor_increment(kind: DescriptorKind) -> u64 {
    match kind {
        DescriptorKind::Sampler => SAMPLER_DESCRIPTOR_INCREMENT,
        DescriptorKind::Cbv | DescriptorKind::Srv | DescriptorKind::Uav => {
            VIEW_DESCRIPTOR_INCREMENT
        }
    }
}

/// The fixed word a descriptor-table field publishes when the kind its
/// converter reflection declares and the descriptors the field actually holds
/// disagree.
///
/// The word is part of the census vocabulary: `kind-ambiguous` says the field
/// was *not* classified rather than classified by guessing.
pub const KIND_AMBIGUOUS: &str = "kind-ambiguous";

/// The fixed word for a field no live descriptor names (an all-null table).
pub const NO_LIVE_DESCRIPTOR: &str = "no-live-descriptor";

/// What one converted descriptor-table field's descriptors actually are.
///
/// A converted field has two independent descriptions of its kind:
///
/// * the **declared** kind, which the converter's reflection names for the
///   field (`Sampler`, a CBV/SRV/UAV range kind, or the kind-less `Table` the
///   reflection reports when it has no range kind); and
/// * the **descriptors** in the guest heap, whose bytes distinguish exactly one
///   thing: a sampler descriptor is 16 bytes and a view descriptor is 32, so
///   [`rdna2_sampler_descriptor_slot`] and [`rdna2_view_descriptor_slot`] name
///   a sampler or a view (`crate::descriptor::View` does the same for the
///   registry). The heap bytes cannot tell CBV from SRV from UAV; only the
///   registry record can.
///
/// A field the reflection calls `Sampler` whose slots name texture or buffer
/// views is *not* a sampler table, and stepping it at the sampler increment
/// would read every second descriptor's bytes as a sampler (and the reverse
/// reads two samplers as one view). The two descriptions must agree on the
/// sampler/view distinction, and where they do not the field is
/// [`Ambiguous`](Self::Ambiguous) with [`KIND_AMBIGUOUS`] as its word: the
/// typed path refuses it, and only a path that knows the entry shapes (the
/// adopted resource array) may bind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableFieldKind {
    /// View descriptors (CBV/SRV/UAV), one per [`VIEW_DESCRIPTOR_INCREMENT`].
    View(DescriptorKind),
    /// Sampler descriptors, one per [`SAMPLER_DESCRIPTOR_INCREMENT`].
    Sampler,
    /// The declared kind and the slot's descriptor disagree; the field is
    /// [`KIND_AMBIGUOUS`] and has no typed increment.
    Ambiguous {
        /// The declared kind's fixed word (`Sampler`, `Cbv`, `Srv`, `Uav` or
        /// `Unspecified`).
        declared: &'static str,
        /// What the first live descriptor is (`sampler` or `view`).
        evidence: &'static str,
    },
    /// No live descriptor names the field.
    NoDescriptor,
}

impl TableFieldKind {
    /// The kind's fixed word for counters, refusals and the census.
    pub fn name(self) -> &'static str {
        match self {
            Self::View(kind) => descriptor_kind_name(kind),
            Self::Sampler => "Sampler",
            Self::Ambiguous { .. } => KIND_AMBIGUOUS,
            Self::NoDescriptor => NO_LIVE_DESCRIPTOR,
        }
    }

    /// The concrete wire kind, when the field is classified.
    pub fn kind(self) -> Option<DescriptorKind> {
        match self {
            Self::View(kind) => Some(kind),
            Self::Sampler => Some(DescriptorKind::Sampler),
            Self::Ambiguous { .. } | Self::NoDescriptor => None,
        }
    }

    /// How far apart consecutive descriptors of this field are, in guest bytes.
    ///
    /// `None` for an ambiguous or unnamed field: there is no honest stride to
    /// step by, so no run is enumerated.
    pub fn increment(self) -> Option<u64> {
        self.kind().map(descriptor_increment)
    }
}

/// The fixed word of one concrete kind.
fn descriptor_kind_name(kind: DescriptorKind) -> &'static str {
    match kind {
        DescriptorKind::Cbv => "Cbv",
        DescriptorKind::Srv => "Srv",
        DescriptorKind::Uav => "Uav",
        DescriptorKind::Sampler => "Sampler",
    }
}

/// Whether one slot's descriptors are views or samplers, as the bytes say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotClass {
    View(DescriptorKind),
    Sampler,
}

/// The class one resolved slot's descriptor belongs to, if it names anything.
fn slot_class(slot: DescriptorSlot) -> Option<SlotClass> {
    match slot {
        DescriptorSlot::Live(kind, _) | DescriptorSlot::Texture(kind, _) => {
            Some(SlotClass::View(kind))
        }
        DescriptorSlot::Sampler(_) => Some(SlotClass::Sampler),
        DescriptorSlot::Empty | DescriptorSlot::Unresolvable(_) => None,
    }
}

/// Classifies one converted descriptor-table field from its declared kind and
/// the descriptor its first live slot holds.
///
/// `declared` is the range kind the converter reflection names for the field
/// (`None` when the reflection reported its kind-less `Table`). The result is
/// the *only* source of the field's increment: a field whose declared kind and
/// descriptor disagree is [`TableFieldKind::Ambiguous`] and has none, so the
/// typed path refuses it instead of stepping at half or double the real stride.
///
/// Within the view family the descriptor's own kind wins: the raw heap bytes
/// cannot distinguish CBV/SRV/UAV, so a registry record (or a raw image read,
/// which is always `Srv`) is the only discriminator there is, and the declared
/// range kind is never used to relabel a live view's kind.
pub fn classify_table_field(
    declared: Option<DescriptorKind>,
    first: DescriptorSlot,
) -> TableFieldKind {
    match (declared, slot_class(first)) {
        (None, Some(SlotClass::View(kind))) => TableFieldKind::View(kind),
        (None, Some(SlotClass::Sampler)) => TableFieldKind::Sampler,
        (None, None) => TableFieldKind::NoDescriptor,
        (Some(declared), Some(SlotClass::Sampler)) => {
            if declared == DescriptorKind::Sampler {
                TableFieldKind::Sampler
            } else {
                TableFieldKind::Ambiguous {
                    declared: descriptor_kind_name(declared),
                    evidence: "sampler",
                }
            }
        }
        (Some(declared), Some(SlotClass::View(kind))) => {
            if declared == DescriptorKind::Sampler {
                TableFieldKind::Ambiguous {
                    declared: descriptor_kind_name(declared),
                    evidence: "view",
                }
            } else {
                TableFieldKind::View(kind)
            }
        }
        (Some(_), None) => TableFieldKind::NoDescriptor,
    }
}

/// One expressible descriptor-table entry before it is resolved or encoded.
///
/// A buffer entry still has to resolve and pin its guest range; a texture or
/// sampler entry already names a handle the host registered (kind 8 or the
/// sampler-registration frame). Wire v3 tags each entry individually, so one
/// table may carry buffers and registered resources side by side in guest
/// order; the table kind still decides which shapes are legal at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorEntry {
    /// A guest buffer range, resolved through [`GuestRangeResolver`].
    Buffer(GuestBinding),
    /// A registered texture handle (`gpuResourceID` resolved on the host).
    Texture(u64),
    /// A registered sampler-state handle.
    Sampler(u64),
}

impl DescriptorEntry {
    /// Whether this entry shape can be carried by a table of `kind`.
    pub fn is_compatible_with(&self, kind: DescriptorKind) -> bool {
        match self {
            Self::Buffer(_) => kind != DescriptorKind::Sampler,
            Self::Texture(_) => matches!(kind, DescriptorKind::Srv | DescriptorKind::Uav),
            Self::Sampler(_) => kind == DescriptorKind::Sampler,
        }
    }

    /// The guest buffer range, when this is a buffer entry.
    pub fn as_buffer(&self) -> Option<&GuestBinding> {
        match self {
            Self::Buffer(binding) => Some(binding),
            Self::Texture(_) | Self::Sampler(_) => None,
        }
    }

    /// The registered resource handle, when this is a texture or sampler entry.
    pub fn resource_handle(&self) -> Option<u64> {
        match self {
            Self::Texture(handle) | Self::Sampler(handle) => Some(*handle),
            Self::Buffer(_) => None,
        }
    }

    /// A short name for error messages and diagnostics.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Buffer(_) => "buffer",
            Self::Texture(_) => "texture",
            Self::Sampler(_) => "sampler",
        }
    }
}

/// One guest descriptor slot as a table run reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorSlot {
    /// A live buffer descriptor and the kind its entry declares.
    Live(DescriptorKind, GuestBinding),
    /// A live texture descriptor and its registered texture handle.
    Texture(DescriptorKind, u64),
    /// A live sampler descriptor and its registered sampler handle.
    Sampler(u64),
    /// No live descriptor names this slot (freed, stale or never written).
    Empty,
    /// A live descriptor this backend cannot put in a table entry.
    Unresolvable(&'static str),
}

/// Where a descriptor slot's meaning came from (the ADR-064 follow-up).
///
/// The live-slot registry knows a descriptor this backend wrote (a
/// [`crate::descriptor::VIEW_TAG`] record names the exact CBV/SRV/UAV or
/// sampler). A descriptor the title wrote or copied itself as console bytes
/// has no such record: only its raw RDNA 2 bits in the heap it lives in name
/// it. The registry is tried first, then the heap's bytes, then the slot
/// reads as empty. Naming the source is what a boot log needs to tell a
/// genuinely empty table from one whose bytes were never consulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotSource {
    /// The live-slot registry record named the slot.
    Registry,
    /// A descriptor in a heap (active, or one this process tracks) named the
    /// slot through its raw RDNA 2 bits.
    HeapBytes,
    /// Neither source holds the slot: no registry record, and no heap this
    /// process tracks covers the handle.
    Untracked,
}

/// One descriptor slot and the source that named it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedSlot {
    /// The slot the winning source names (never invented: an empty or
    /// unresolvable slot is reported as such).
    pub slot: DescriptorSlot,
    /// Which source named it.
    pub source: SlotSource,
}

/// Resolves one descriptor slot in the ADR-064 follow-up's order: the
/// live-slot registry record, then the raw bytes of the descriptor in the
/// heap that holds it, then empty.
///
/// `registry` returns `Some` only for a slot this backend recorded (a live
/// record: a stale tag is still a record and is not re-read as console
/// bytes, whose twenty trailing bytes would be another descriptor's).
/// `heap` returns `Some` for a handle that lies inside a heap the caller can
/// read, classified from its own bits. A slot neither source names is
/// [`DescriptorSlot::Empty`] with [`SlotSource::Untracked`]: a genuinely
/// empty slot stays empty, and a named refusal is never replaced by one.
pub fn resolve_descriptor_slot<R, H>(
    handle: u64,
    mut registry: R,
    mut heap: H,
) -> ResolvedSlot
where
    R: FnMut(u64) -> Option<DescriptorSlot>,
    H: FnMut(u64) -> Option<DescriptorSlot>,
{
    if let Some(slot) = registry(handle) {
        return ResolvedSlot {
            slot,
            source: SlotSource::Registry,
        };
    }
    match heap(handle) {
        Some(slot) => ResolvedSlot {
            slot,
            source: SlotSource::HeapBytes,
        },
        None => ResolvedSlot {
            slot: DescriptorSlot::Empty,
            source: SlotSource::Untracked,
        },
    }
}

/// Why a descriptor-table run could not be enumerated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TableRunError {
    /// The table handle is zero (`Set*RootDescriptorTable(null)`).
    HandleZero,
    /// The buffer-only [`enumerate_descriptor_table`] met a first slot that
    /// holds no live descriptor. The typed enumerators never return this: a
    /// leading null descriptor is a legal live suffix
    /// ([`TableRunOutcome::NullLeading`]) and an all-null table is a null
    /// binding ([`TableRunOutcome::AllNull`]).
    Empty,
    /// The first slot names a descriptor this backend cannot express.
    Unsupported(&'static str),
    /// The typed enumerator met a slot it cannot express. The whole table is
    /// refused instead of binding a prefix, and the reason names the slot.
    UnsupportedAt {
        /// Index of the offending slot in register order (the first slot is
        /// 0).
        index: usize,
        /// The shape the slot names.
        why: &'static str,
    },
    /// A run of more than [`MAX_DESCRIPTOR_BINDINGS_V3`] same-kind descriptors
    /// was seen. It is refused instead of silently truncated.
    OverCap {
        /// Entries the run would need (the cap plus one at the time it is
        /// detected).
        count: usize,
    },
    /// A run changes descriptor kind inside one table. Wire v3 carries one
    /// kind per table, so the boundary must be a separate root parameter.
    MixedKind {
        /// Kind of the entries already enumerated.
        run_kind: DescriptorKind,
        /// Kind of the slot that ended the run.
        next_kind: DescriptorKind,
    },
    /// The field's declared kind and its descriptors disagree on the one
    /// distinction the heap bytes make (sampler against view). The field is
    /// [`KIND_AMBIGUOUS`]: no honest increment exists, so the typed path
    /// refuses it instead of stepping at half or double the real stride.
    KindAmbiguous {
        /// The declared kind's fixed word.
        declared: &'static str,
        /// What the first live descriptor is.
        evidence: &'static str,
    },
    /// The table's base handle does not fall on a descriptor of an active
    /// heap. ADR-064: once a list bound `SetDescriptorHeaps`, a table outside
    /// those heaps is a named refusal, never the registry fallback.
    OutsideHeap {
        /// The handle the title passed.
        handle: u64,
    },
    /// A descriptor inside the requested heap range names nothing. The range
    /// is the root signature's table (or the rest of the heap when its size is
    /// unknown), so an empty slot is a refusal rather than an early end.
    EmptyInHeap {
        /// Index of the empty descriptor in the table run (the base is 0).
        index: usize,
        /// Descriptors the run covers.
        count: usize,
    },
    /// The heap geometry itself cannot describe a table.
    InvalidHeap(&'static str),
}

impl std::fmt::Display for TableRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HandleZero => write!(f, "the descriptor-table handle is zero"),
            Self::Empty => write!(f, "the descriptor table's first slot holds no live descriptor"),
            Self::Unsupported(why) => write!(f, "the descriptor table entry is not expressible: {why}"),
            Self::UnsupportedAt { index, why } => write!(
                f,
                "the descriptor table entry at slot {index} is not expressible: {why}"
            ),
            Self::OverCap { count } => write!(
                f,
                "the descriptor table run needs {count} entries, more than the {} a v3 table carries",
                MAX_DESCRIPTOR_BINDINGS_V3
            ),
            Self::MixedKind { run_kind, next_kind } => write!(
                f,
                "the descriptor table mixes {run_kind:?} and {next_kind:?} entries; \
                 bind each range as its own root descriptor table"
            ),
            Self::KindAmbiguous { declared, evidence } => write!(
                f,
                "the descriptor table field is {KIND_AMBIGUOUS}: the reflection declares \
                 {declared} but its descriptors are {evidence}"
            ),
            Self::OutsideHeap { handle } => write!(
                f,
                "descriptor table handle 0x{handle:016x} is outside the active descriptor heaps"
            ),
            Self::EmptyInHeap { index, count } => write!(
                f,
                "descriptor table slot {index} of {count} holds no live descriptor; \
                 the active-heap run is not truncated at an empty slot"
            ),
            Self::InvalidHeap(why) => write!(f, "invalid descriptor heap: {why}"),
        }
    }
}

impl std::error::Error for TableRunError {}

/// How a typed table run anchored (ADR-008: no outcome is silent).
///
/// A guest descriptor table is a run of slots, and D3D12 (and the console)
/// allow a *leading* null descriptor: the title writes none at all for an
/// absent binding and still binds the table. Such a table is a live suffix,
/// never "the table is empty", so the runner names the anchor it chose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TableRunOutcome {
    /// The requested base slot held a live descriptor: nothing was skipped.
    #[default]
    Anchored,
    /// `nulls` leading slots held no live descriptor. The run starts `nulls`
    /// entries after the requested base, so a caller that positions entries by
    /// descriptor slot binds them starting at `base + nulls`.
    NullLeading {
        /// Leading slots that held no live descriptor.
        nulls: usize,
    },
    /// Every slot of the table held no live descriptor: a legal null table
    /// (each register binds a null descriptor), counted and named, never a
    /// refusal.
    AllNull,
}

impl TableRunOutcome {
    /// Leading slots the run skipped before its first live descriptor.
    pub fn null_leading(&self) -> usize {
        match self {
            Self::NullLeading { nulls } => *nulls,
            Self::Anchored | Self::AllNull => 0,
        }
    }

    /// Whether the table bound nothing because every slot was null.
    pub fn is_all_null(&self) -> bool {
        matches!(self, Self::AllNull)
    }
}

/// Tables bound as their live suffix because a leading run of slots held no
/// live descriptor (a legal leading null descriptor).
static NULL_LEADING_TABLE: AtomicU64 = AtomicU64::new(0);
/// Tables whose every slot held no live descriptor and were bound as null.
static ALL_NULL_TABLE: AtomicU64 = AtomicU64::new(0);

/// Count of tables bound as their live suffix after leading null descriptors.
pub fn null_leading_table_count() -> u64 {
    NULL_LEADING_TABLE.load(Ordering::Relaxed)
}

/// Count of tables bound as null because every slot held no live descriptor.
pub fn all_null_table_count() -> u64 {
    ALL_NULL_TABLE.load(Ordering::Relaxed)
}

/// Buffer table entries whose claimed length passed their allocation's end
/// and were bound to the allocation's remaining bytes.
static CLAMPED_DESCRIPTOR: AtomicU64 = AtomicU64::new(0);

/// Count of buffer table entries bound clamped to their allocation's end.
pub fn clamped_descriptor_count() -> u64 {
    CLAMPED_DESCRIPTOR.load(Ordering::Relaxed)
}

/// Counts one clamped entry; names the first of each power-of-two count.
fn note_clamped_descriptor() {
    let count = CLAMPED_DESCRIPTOR.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    if count.is_power_of_two() {
        tracing::debug!(
            counter = "clamped_descriptor",
            count,
            "a buffer descriptor's bounds passed its allocation; bound to the allocation's end"
        );
    }
}

/// Counts and names one table outcome.
fn note_table_outcome(outcome: TableRunOutcome) {
    match outcome {
        TableRunOutcome::Anchored => {}
        TableRunOutcome::NullLeading { nulls } => {
            NULL_LEADING_TABLE.fetch_add(1, Ordering::Relaxed);
            // A leading null descriptor is legal; the live suffix keeps its
            // entries. Name the shift so a boot log can attribute it.
            tracing::debug!(
                nulls,
                "a descriptor table's leading null descriptors are skipped; binding the live suffix"
            );
        }
        TableRunOutcome::AllNull => {
            ALL_NULL_TABLE.fetch_add(1, Ordering::Relaxed);
            tracing::debug!("every descriptor table slot is null; binding the table as null");
        }
    }
}

/// Where a homogeneous descriptor-table run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableRunBoundary {
    /// The next slot held no live descriptor: the normal table end. A null
    /// descriptor also reads as empty, so a trailing null ends the table the
    /// same way an unwritten slot does.
    Empty,
    /// The next slot held a descriptor this backend cannot express. Only the
    /// buffer-only [`enumerate_descriptor_table`] still stops here; the typed
    /// enumerator refuses the whole table with the slot index instead.
    Unresolvable(&'static str),
    /// The next slot held another `kind`: the boundary of the next root
    /// parameter's table. A table still carries one kind across all its
    /// entries; only the entry *shape* (buffer range versus registered
    /// resource) may vary inside it.
    KindChange {
        /// Kind of the slot that ended the run.
        kind: DescriptorKind,
    },
    /// The requested range reached the end of the active heap (ADR-064): the
    /// normal end of a run whose table size is unknown.
    HeapEnd,
}

/// One homogeneous run of consecutive buffer descriptors in register order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorTableRun {
    /// The kind every entry carries.
    pub kind: DescriptorKind,
    /// The buffer entries, in register order.
    pub entries: Vec<GuestBinding>,
    /// Why the run stopped.
    pub boundary: TableRunBoundary,
}

impl DescriptorTableRun {
    /// Number of entries enumerated.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the run has no entries (never: a run always has at least one).
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Refuses a run that ended on a different descriptor kind.
    ///
    /// The binding paths in `list.rs` stop at the kind change and bind the
    /// homogeneous prefix: a descriptor heap commonly holds tables of
    /// different kinds back to back, and each is named by its own
    /// `Set*RootDescriptorTable`, so a kind change is the normal boundary.
    /// A caller that knows one root parameter is a single mixed range can use
    /// this to refuse instead of binding its first range.
    pub fn require_homogeneous(&self) -> Result<(), TableRunError> {
        self.boundary.require_homogeneous(self.kind)
    }
}

impl TableRunBoundary {
    /// Refuses a boundary that is a descriptor-kind change.
    pub fn require_homogeneous(&self, run_kind: DescriptorKind) -> Result<(), TableRunError> {
        match self {
            Self::KindChange { kind } => Err(TableRunError::MixedKind {
                run_kind,
                next_kind: *kind,
            }),
            _ => Ok(()),
        }
    }
}

/// Enumerates the consecutive same-kind buffer descriptors of one table.
///
/// `read` returns the slot at a guest descriptor handle. The run starts at
/// `base_handle`, always includes that slot, and walks forward by the kind's
/// real per-entry increment ([`descriptor_increment`]) until it meets an empty
/// slot, an unresolvable slot or a slot of another kind. It never reads past
/// [`MAX_DESCRIPTOR_BINDINGS_V3`]: a 33rd same-kind live entry is
/// [`TableRunError::OverCap`], never a silent truncation.
///
/// This buffer-only form is kept for callers that predate registered-resource
/// entries. A sampler or texture slot is [`TableRunError::Unsupported`];
/// [`enumerate_descriptor_table_typed`] enumerates every entry shape.
pub fn enumerate_descriptor_table<F>(
    base_handle: u64,
    mut read: F,
) -> Result<DescriptorTableRun, TableRunError>
where
    F: FnMut(u64) -> DescriptorSlot,
{
    if base_handle == 0 {
        return Err(TableRunError::HandleZero);
    }
    let (kind, first) = match read(base_handle) {
        DescriptorSlot::Live(kind, binding) => (kind, binding),
        DescriptorSlot::Empty => return Err(TableRunError::Empty),
        DescriptorSlot::Unresolvable(why) => return Err(TableRunError::Unsupported(why)),
        DescriptorSlot::Texture(..) | DescriptorSlot::Sampler(_) => {
            return Err(TableRunError::Unsupported(
                "the buffer-only enumerator cannot carry a registered resource entry",
            ));
        }
    };
    if kind == DescriptorKind::Sampler {
        return Err(TableRunError::Unsupported(
            "sampler descriptor tables have no buffer binding",
        ));
    }
    let increment = descriptor_increment(kind);
    let mut entries = Vec::with_capacity(4);
    entries.push(first);
    let mut distance = increment;
    let boundary = loop {
        let Some(next_handle) = base_handle.checked_add(distance) else {
            break TableRunBoundary::Empty;
        };
        match read(next_handle) {
            DescriptorSlot::Empty => break TableRunBoundary::Empty,
            DescriptorSlot::Unresolvable(why) => break TableRunBoundary::Unresolvable(why),
            DescriptorSlot::Texture(..) | DescriptorSlot::Sampler(_) => {
                break TableRunBoundary::Unresolvable(
                    "the buffer-only enumerator cannot carry a registered resource entry",
                );
            }
            DescriptorSlot::Live(next_kind, binding) => {
                if next_kind != kind {
                    break TableRunBoundary::KindChange { kind: next_kind };
                }
                if entries.len() >= MAX_DESCRIPTOR_BINDINGS_V3 {
                    return Err(TableRunError::OverCap {
                        count: MAX_DESCRIPTOR_BINDINGS_V3 + 1,
                    });
                }
                entries.push(binding);
                distance += increment;
            }
        }
    };
    Ok(DescriptorTableRun {
        kind,
        entries,
        boundary,
    })
}

/// One homogeneous run of consecutive typed descriptors in register order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedDescriptorTableRun {
    /// The kind every entry carries.
    pub kind: DescriptorKind,
    /// What the field is, as [`classify_table_field`] decided it. The
    /// classification is what produced `kind` and the run's increment; it is
    /// never re-derived from `kind` by a caller.
    pub field: TableFieldKind,
    /// The entries (buffer, texture or sampler), in register order.
    pub entries: Vec<DescriptorEntry>,
    /// Why the run stopped.
    pub boundary: TableRunBoundary,
    /// How the run anchored: a leading null run is skipped and named, and an
    /// all-null table is a null binding (never a refusal).
    pub outcome: TableRunOutcome,
}

impl TypedDescriptorTableRun {
    /// Number of entries enumerated.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the run bound no entry. Only an [`TableRunOutcome::AllNull`]
    /// table (every slot null) is empty; every other run has at least one.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Refuses a run that ended on a different descriptor kind.
    pub fn require_homogeneous(&self) -> Result<(), TableRunError> {
        self.boundary.require_homogeneous(self.kind)
    }

    /// Refuses a field whose declared kind and descriptors disagree
    /// ([`TableFieldKind::Ambiguous`]).
    ///
    /// A caller that needs the field's own increment (the typed encoder) calls
    /// this first: an ambiguous field has no honest stride, so a path that must
    /// step it refuses instead of binding entries read at the wrong stride.
    pub fn require_unambiguous(&self) -> Result<(), TableRunError> {
        match self.field {
            TableFieldKind::Ambiguous { declared, evidence } => {
                Err(TableRunError::KindAmbiguous { declared, evidence })
            }
            TableFieldKind::View(_) | TableFieldKind::Sampler | TableFieldKind::NoDescriptor => {
                Ok(())
            }
        }
    }
}

/// The widest leading index a [`enumerate_descriptor_table_typed`] scan walks
/// before it names the table as unrepresentable.
///
/// The scan does not know the table's kind (and so its descriptor increment)
/// until a live slot names it, so it steps on the 16-byte lattice both
/// increments share. A leading null run wider than the wire cap times the
/// larger increment cannot be carried at its slots anyway.
const MAX_LEADING_NULL_BYTES: u64 =
    MAX_DESCRIPTOR_BINDINGS_V3 as u64 * VIEW_DESCRIPTOR_INCREMENT;

/// Enumerates the consecutive same-kind descriptors of one table, keeping each
/// entry's shape (buffer range, registered texture handle or sampler handle).
///
/// This is the evidence-only form: the field's kind comes from its descriptors
/// alone. A caller that holds the converter reflection's declared kind for the
/// field uses [`enumerate_descriptor_table_typed_with`], which classifies the
/// two together (see [`classify_table_field`]) and refuses a disagreement.
///
/// Sampler tables advance at the 16-byte sampler increment and view tables at
/// the 32-byte view increment. A *leading* run of empty slots is a legal run of
/// null descriptors: the run anchors at the first live slot, names the skipped
/// count in [`TypedDescriptorTableRun::outcome`], and keeps every live entry
/// that follows it. A slot that is empty *after* the anchor ends the run: a
/// null descriptor names no resource, so it reads as empty exactly like an
/// unwritten slot (`crate::descriptor::view`), and later entries are never slid
/// into its slot. A slot the backend cannot express refuses the whole table as
/// [`TableRunError::UnsupportedAt`] with its index, never a silent prefix. A
/// later slot of the same kind is included even when its entry shape differs,
/// so [`descriptor_table_typed`] can carry a mixed buffer/texture table (the
/// wire tags every entry).
///
/// The kind — and so the increment — is only known once a live slot names it,
/// so the leading scan steps on the 16-byte lattice both increments share. A
/// handle that is not a descriptor start reads as empty in every resolver
/// (`crate::descriptor::tracked_descriptor` rejects a misaligned handle).
pub fn enumerate_descriptor_table_typed<F>(
    base_handle: u64,
    read: F,
) -> Result<TypedDescriptorTableRun, TableRunError>
where
    F: FnMut(u64) -> DescriptorSlot,
{
    enumerate_descriptor_table_typed_with(None, base_handle, read)
}

/// [`enumerate_descriptor_table_typed`] with the field's declared kind.
///
/// `declared` is the range kind the converter reflection names for the field
/// (`None` for the reflection's kind-less `Table`). The run's kind and
/// increment come from [`classify_table_field(declared, first_live_slot)`]:
///
/// * the declared kind and the descriptors agree (both sampler, or both views)
///   — the run anchors and steps at that class's increment;
/// * they disagree — the field is [`TableFieldKind::Ambiguous`] and the call is
///   [`TableRunError::KindAmbiguous`]: nothing is anchored and no entry is read
///   at half or double its real stride. A path that knows each entry's shape
///   (the adopted resource array) may still bind the table; a path that only
///   has an increment must not.
///
/// The leading-null scan still steps on the 16-byte lattice the two increments
/// share, and the anchor must land on the classified increment's boundary;
/// otherwise the table is the named "not on its kind's descriptor boundary"
/// refusal.
pub fn enumerate_descriptor_table_typed_with<F>(
    declared: Option<DescriptorKind>,
    base_handle: u64,
    mut read: F,
) -> Result<TypedDescriptorTableRun, TableRunError>
where
    F: FnMut(u64) -> DescriptorSlot,
{
    if base_handle == 0 {
        return Err(TableRunError::HandleZero);
    }
    let mut offset = 0u64;
    let (anchor_slot, first) = loop {
        let handle =
            base_handle
                .checked_add(offset)
                .ok_or(TableRunError::UnsupportedAt {
                    index: 0,
                    why: "the descriptor table base overflows the guest address space",
                })?;
        match read(handle) {
            slot @ (DescriptorSlot::Live(..) | DescriptorSlot::Texture(..)) => {
                let first = match slot {
                    DescriptorSlot::Live(_, binding) => DescriptorEntry::Buffer(binding),
                    DescriptorSlot::Texture(_, handle) => DescriptorEntry::Texture(handle),
                    _ => unreachable!("the arm matched a live view slot"),
                };
                break (slot, first);
            }
            slot @ DescriptorSlot::Sampler(_) => {
                let DescriptorSlot::Sampler(handle) = slot else {
                    unreachable!("the arm matched a sampler slot")
                };
                break (slot, DescriptorEntry::Sampler(handle));
            }
            DescriptorSlot::Unresolvable(why) => {
                return Err(TableRunError::UnsupportedAt { index: 0, why });
            }
            DescriptorSlot::Empty => {
                // A leading null descriptor: legal, so keep looking for the
                // table's first live slot instead of calling the table empty.
                if offset >= MAX_LEADING_NULL_BYTES {
                    return Err(TableRunError::UnsupportedAt {
                        index: 0,
                        why: "the table's leading null descriptors are wider than a v3 table carries",
                    });
                }
                offset = offset.saturating_add(SAMPLER_DESCRIPTOR_INCREMENT);
            }
        }
    };
    // The one classification that names the field, and so the only source of
    // the run's kind and increment.
    let field = classify_table_field(declared, anchor_slot);
    let Some(kind) = field.kind() else {
        return match field {
            TableFieldKind::Ambiguous { declared, evidence } => {
                Err(TableRunError::KindAmbiguous { declared, evidence })
            }
            // The anchor loop only breaks on a live slot, so an unnamed field
            // cannot reach here; keep the honest refusal if it ever does.
            _ => Err(TableRunError::Unsupported(
                "the descriptor table's first live descriptor names no kind",
            )),
        };
    };
    let increment = field
        .increment()
        .expect("a classified field's kind has an increment");
    if !offset.is_multiple_of(increment) {
        return Err(TableRunError::UnsupportedAt {
            index: 0,
            why: "the table's first live descriptor is not on its kind's descriptor boundary",
        });
    }
    let nulls = (offset / increment) as usize;
    if !first.is_compatible_with(kind) {
        return Err(TableRunError::Unsupported(
            "the descriptor table's first entry shape does not match its kind",
        ));
    }
    let anchor = base_handle + offset;
    let mut entries = Vec::with_capacity(4);
    entries.push(first);
    let mut distance = increment;
    let boundary = loop {
        let Some(next_handle) = anchor.checked_add(distance) else {
            break TableRunBoundary::Empty;
        };
        match read(next_handle) {
            DescriptorSlot::Empty => break TableRunBoundary::Empty,
            // A slot this backend cannot express refuses the table as a
            // whole. Binding the entries before it would be a silent prefix.
            DescriptorSlot::Unresolvable(why) => {
                return Err(TableRunError::UnsupportedAt {
                    index: entries.len(),
                    why,
                });
            }
            DescriptorSlot::Live(next_kind, binding) => {
                if next_kind != kind {
                    break TableRunBoundary::KindChange { kind: next_kind };
                }
                if entries.len() >= MAX_DESCRIPTOR_BINDINGS_V3 {
                    return Err(TableRunError::OverCap {
                        count: MAX_DESCRIPTOR_BINDINGS_V3 + 1,
                    });
                }
                entries.push(DescriptorEntry::Buffer(binding));
                distance += increment;
            }
            DescriptorSlot::Texture(next_kind, handle) => {
                if next_kind != kind {
                    break TableRunBoundary::KindChange { kind: next_kind };
                }
                if entries.len() >= MAX_DESCRIPTOR_BINDINGS_V3 {
                    return Err(TableRunError::OverCap {
                        count: MAX_DESCRIPTOR_BINDINGS_V3 + 1,
                    });
                }
                entries.push(DescriptorEntry::Texture(handle));
                distance += increment;
            }
            DescriptorSlot::Sampler(handle) => {
                if kind != DescriptorKind::Sampler {
                    break TableRunBoundary::KindChange {
                        kind: DescriptorKind::Sampler,
                    };
                }
                if entries.len() >= MAX_DESCRIPTOR_BINDINGS_V3 {
                    return Err(TableRunError::OverCap {
                        count: MAX_DESCRIPTOR_BINDINGS_V3 + 1,
                    });
                }
                entries.push(DescriptorEntry::Sampler(handle));
                distance += increment;
            }
        }
    };
    let outcome = if nulls > 0 {
        TableRunOutcome::NullLeading { nulls }
    } else {
        TableRunOutcome::Anchored
    };
    note_table_outcome(outcome);
    Ok(TypedDescriptorTableRun {
        kind,
        field,
        entries,
        boundary,
        outcome,
    })
}

/// One raw descriptor read from an active heap, classified by its RDNA 2
/// bits (ADR-064).
///
/// Guest descriptors this backend wrote carry a [`crate::descriptor::VIEW_TAG`]
/// record and resolve through the live-slot registry instead. A descriptor the
/// title wrote or copied as console bytes has no such record: the RDNA 2 image,
/// buffer or sampler bits are all there is. The bits distinguish an image from
/// a buffer and a sampler from either, but not CBV/SRV/UAV (D3D12 stores no
/// such discriminator in the descriptor); those come from the registry record
/// when present.
pub const RDNA2_VIEW_DESCRIPTOR_WORDS: usize = 8;
/// Words of one RDNA 2 sampler descriptor (16 bytes).
pub const RDNA2_SAMPLER_DESCRIPTOR_WORDS: usize = 4;

/// GFX10 image descriptor `TYPE` is `word 3 [31:28]`; 8..=15 are images.
const RDNA2_IMAGE_TYPE_FIRST: u32 = 8;
const RDNA2_IMAGE_TYPE_LAST: u32 = 15;

/// Classifies one raw view-heap descriptor (`32` bytes) as a buffer range or a
/// texture address.
pub fn rdna2_view_descriptor_slot(words: &[u32; 8]) -> DescriptorSlot {
    if words.iter().all(|&word| word == 0) {
        return DescriptorSlot::Empty;
    }
    let kind = words[3] >> 28;
    if (RDNA2_IMAGE_TYPE_FIRST..=RDNA2_IMAGE_TYPE_LAST).contains(&kind) {
        // BASE_ADDRESS is in 256-byte units, bits 39:8.
        let address = (u64::from(words[0]) | (u64::from(words[1] & 0xFF) << 32)) << 8;
        if address == 0 {
            return DescriptorSlot::Unresolvable(
                "a raw RDNA 2 image descriptor names no memory",
            );
        }
        // The resource's guest memory base is the host's texture identity; a
        // table entry the session has not registered is refused later by
        // `require_registered_handles`, never replaced by a default texture.
        return DescriptorSlot::Texture(DescriptorKind::Srv, address);
    }
    let address = u64::from(words[0]) | (u64::from(words[1] & 0xFFFF) << 32);
    let stride = u64::from((words[1] >> 16) & 0x3FFF);
    let records = u64::from(words[2]);
    let len = if stride == 0 {
        records
    } else {
        stride.saturating_mul(records)
    };
    if address == 0 || len == 0 {
        return DescriptorSlot::Unresolvable("a raw RDNA 2 buffer descriptor is empty");
    }
    // A V# carries no CBV/SRV/UAV discriminator; the registry record or the
    // reflected range names that. Buffer ranges bind alike on the host.
    DescriptorSlot::Live(
        DescriptorKind::Srv,
        GuestBinding {
            address,
            len: len.min(victory_metal::wire::MAX_RESOURCE_LEN),
        },
    )
}

/// The identity fields of a raw RDNA 2 image descriptor that a whole-heap
/// slot can name. The format is the console's GFX10 code, never a DXGI number,
/// and is reported as evidence only; a host registration takes its codes from
/// the live resource's own description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawImageDescriptor {
    /// Guest memory base in bytes (the image's `BASE_ADDRESS`).
    pub address: u64,
    /// GFX10 `TYPE` (`word 3 [31:28]`); 8..=15 for images.
    pub image_type: u32,
    /// GFX10 `FORMAT` (`word 1 [28:20]`).
    pub format: u32,
    /// Top-level width in texels.
    pub width: u32,
    /// Top-level height in texels.
    pub height: u32,
    /// Mip levels (`word 3 [19:16]` plus one).
    pub mip_levels: u32,
}

/// Decodes the identity fields of a raw RDNA 2 image descriptor (ADR-064).
///
/// This is the inverse of the encoding the descriptor tests write: the base
/// address is in 256-byte units, the format in `word 1 [28:20]`, the low two
/// width bits in `word 1 [31:30]`, the rest of the width in `word 2 [11:0]`,
/// the height in `word 2 [27:14]` and the mip count in `word 3 [19:16]`.
/// `None` means the eight words are not an image descriptor (a buffer `V#`, a
/// sampler record or a zeroed slot). This reads words only, never memory.
pub fn rdna2_image_descriptor(words: &[u32; 8]) -> Option<RawImageDescriptor> {
    // A tagged live-view record is not raw descriptor bytes. Its later words
    // are whatever the slot held before the record, so never decode it as an
    // image even when a stale word happens to look like one.
    if words[0] == crate::descriptor::VIEW_TAG {
        return None;
    }
    let image_type = words[3] >> 28;
    if !(RDNA2_IMAGE_TYPE_FIRST..=RDNA2_IMAGE_TYPE_LAST).contains(&image_type) {
        return None;
    }
    Some(RawImageDescriptor {
        address: (u64::from(words[0]) | (u64::from(words[1] & 0xFF) << 32)) << 8,
        image_type,
        format: (words[1] >> 20) & 0x1FF,
        width: (((words[1] >> 30) & 0x3) | ((words[2] & 0xFFF) << 2)) + 1,
        height: ((words[2] >> 14) & 0x3FFF) + 1,
        mip_levels: ((words[3] >> 16) & 0xF) + 1,
    })
}

/// One live guest texture object at a raw image descriptor's address, reduced
/// to the kind-8 registration fields the host keys a texture by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawTextureObject {
    /// Base address encoded by the guest descriptor.
    pub address: u64,
    /// Kind-8 handle for this storage shape.
    pub host_handle: u64,
    /// Kind-8 dimension code.
    pub dimension: u8,
    /// Kind-8 format code.
    pub format: u8,
    /// Kind-8 usage code (`0` sampled, `1` colour, `2` depth, `3` storage).
    pub usage: u8,
    /// Sample count.
    pub sample_count: u8,
    /// Top-level width.
    pub width: u32,
    /// Top-level height.
    pub height: u32,
    /// Depth for a 3D texture, otherwise 1.
    pub depth: u32,
    /// Mip levels.
    pub mip_levels: u16,
    /// Array layers (1 for a 3D texture).
    pub array_layers: u16,
}

/// What resolving one raw image descriptor in a whole-heap snapshot found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawTextureResolution {
    /// The host already knows this address; its texture can be sampled.
    Registered(u64),
    /// A live guest object exists but has no host registration yet. The
    /// object carries the exact kind-8 request to send.
    NeedsRegistration(RawTextureObject),
    /// No live guest texture object starts at the descriptor's address.
    NoObject {
        /// The address the descriptor named.
        address: u64,
    },
    /// The live objects at the address disagree about a kind-8 field, so a
    /// registration would be a guess.
    Ambiguous {
        /// The address the descriptor named.
        address: u64,
        /// How many live objects were found there.
        candidates: usize,
    },
    /// The live object exists but its description cannot be a kind-8 request.
    ObjectRefused(&'static str),
    /// The image descriptor names address zero.
    NoMemory,
    /// The words are not an image descriptor (a buffer, a sampler or a
    /// tagged live-view record).
    NotAnImage,
}

impl RawTextureResolution {
    /// The bounded reason recorded for a slot that stays unresolved. A
    /// resolution that did not resolve is never reported as resolved.
    pub fn reason(self) -> &'static str {
        match self {
            Self::Registered(_) => "a raw image descriptor is already registered",
            Self::NeedsRegistration(_) => "a raw image descriptor has a live object to register",
            Self::NoObject { .. } => "a raw image descriptor names no live guest texture object",
            Self::Ambiguous { .. } => "a raw image address has several disagreeing texture objects",
            Self::ObjectRefused(reason) => reason,
            Self::NoMemory => "a raw image descriptor names no memory",
            Self::NotAnImage => "a raw descriptor is not an image",
        }
    }
}

/// Decides whether a raw image descriptor can resolve to a real registered
/// texture (ADR-064 follow-up).
///
/// `registered` and `objects` are the live session's own answers, so the
/// decision is pure and testable: an object that exists but was never
/// registered becomes [`RawTextureResolution::NeedsRegistration`] and is
/// registered from its own description; an address with no object stays
/// [`RawTextureResolution::NoObject`] instead of becoming a placeholder; and
/// several disagreeing objects are refused rather than one being chosen.
pub fn raw_texture_resolution(
    words: &[u32; 8],
    registered: impl FnOnce(u64) -> bool,
    objects: impl FnOnce(u64) -> Result<Vec<RawTextureObject>, &'static str>,
) -> RawTextureResolution {
    let Some(image) = rdna2_image_descriptor(words) else {
        return RawTextureResolution::NotAnImage;
    };
    if image.address == 0 {
        return RawTextureResolution::NoMemory;
    }
    if registered(image.address) {
        return RawTextureResolution::Registered(image.address);
    }
    let mut candidates = match objects(image.address) {
        Ok(candidates) => candidates,
        Err(reason) => return RawTextureResolution::ObjectRefused(reason),
    };
    if candidates.len() > 1 {
        let has_matching_extent = candidates.iter().any(|object| {
            (object.width, object.height) == (image.width, image.height)
        });
        if has_matching_extent {
            candidates.retain(|object| {
                (object.width, object.height) == (image.width, image.height)
            });
        }
    }
    let Some(&first) = candidates.first() else {
        return RawTextureResolution::NoObject {
            address: image.address,
        };
    };
    if candidates.iter().any(|object| *object != first) {
        return RawTextureResolution::Ambiguous {
            address: image.address,
            candidates: candidates.len(),
        };
    }
    RawTextureResolution::NeedsRegistration(first)
}

/// Maps one GFX10 sampler address code to `MTLSamplerAddressMode`.
fn rdna2_address_mode(code: u32) -> Option<u32> {
    Some(match code {
        0 => 2,     // WRAP -> repeat
        1 => 3,     // MIRROR -> mirrorRepeat
        2 | 4 => 0, // CLAMP / CLAMP_BORDER? -> clampToEdge
        5 => 1,     // MIRROR_ONCE -> mirrorClampToEdge
        6 => 4,     // BORDER -> clampToZero
        _ => return None,
    })
}

/// Classifies one raw sampler descriptor (`16` bytes) as a registered sampler
/// handle, converting its GFX10 S# filter and addressing fields.
pub fn rdna2_sampler_descriptor_slot(words: &[u32; 4]) -> DescriptorSlot {
    if words.iter().all(|&word| word == 0) {
        return DescriptorSlot::Empty;
    }
    let desc = match rdna2_sampler_state(words) {
        Ok(desc) => desc,
        Err(reason) => return DescriptorSlot::Unresolvable(reason),
    };
    match crate::native_metal::sampler::sampler_handle(&desc) {
        Ok(handle) if handle != 0 => DescriptorSlot::Sampler(handle),
        Ok(_) => DescriptorSlot::Unresolvable("a raw RDNA 2 sampler produced handle zero"),
        Err(_) => DescriptorSlot::Unresolvable(
            "a raw RDNA 2 sampler has no host sampler-state slot",
        ),
    }
}

/// Decodes the same sampler state for a heap slot and for a root table.
pub(crate) fn rdna2_sampler_state(
    words: &[u32; 4],
) -> Result<crate::native_metal::sampler::SamplerStateDesc, &'static str> {
    // `[14:12]` is the depth-compare function; nonzero is a comparison
    // sampler, which the host's reduced `MTLSamplerState` cannot express.
    if (words[0] >> 12) & 7 != 0 {
        return Err("a raw RDNA 2 comparison sampler has no host shape");
    }
    let Some(s) = rdna2_address_mode(words[0] & 7) else {
        return Err("a raw RDNA 2 sampler address mode is unknown");
    };
    let Some(t) = rdna2_address_mode((words[0] >> 3) & 7) else {
        return Err("a raw RDNA 2 sampler address mode is unknown");
    };
    let Some(r) = rdna2_address_mode((words[0] >> 6) & 7) else {
        return Err("a raw RDNA 2 sampler address mode is unknown");
    };
    // MAG/MIN filter: 1 (bilinear) and 3 (anisotropic linear) are linear.
    let mag = u32::from(((words[2] >> 20) & 3) & 1 == 1);
    let min = u32::from(((words[2] >> 22) & 3) & 1 == 1);
    Ok(crate::native_metal::sampler::SamplerStateDesc {
        min_filter: min,
        mag_filter: mag,
        s_address_mode: s,
        t_address_mode: t,
        r_address_mode: r,
    })
}

/// The end of an active heap's descriptor range, if its geometry is valid.
fn heap_end(heap: &DescriptorHeapRefV3) -> Option<u64> {
    let span = u64::from(heap.stride).checked_mul(u64::from(heap.count))?;
    heap.gpu_base.checked_add(span)
}

/// The active heap `handle` belongs to, with whether it is the sampler heap.
///
/// A handle is in a heap when it lies in `[gpu_base, end)` at a whole stride.
/// The view heap is tried first; the two ranges never overlap when the title
/// is well-formed.
pub fn heap_for_handle(
    heaps: &DescriptorHeapsV3,
    handle: u64,
) -> Option<(DescriptorHeapRefV3, bool)> {
    for (heap, samplers) in [
        (heaps.cbv_srv_uav.as_ref(), false),
        (heaps.sampler.as_ref(), true),
    ] {
        let Some(heap) = heap else { continue };
        if !heap.active {
            continue;
        }
        let Some(end) = heap_end(heap) else { continue };
        let stride = u64::from(heap.stride);
        if handle >= heap.gpu_base
            && handle < end
            && stride != 0
            && (handle - heap.gpu_base).is_multiple_of(stride)
        {
            return Some((*heap, samplers));
        }
    }
    None
}

/// Enumerates a table from an active descriptor heap (ADR-064).
///
/// `base_handle` is indexed by `(handle - heap.gpu_base) / heap.stride`; the
/// run covers `table_size` descriptors, or the rest of the heap when the
/// root signature's table size is unknown. A leading run of null descriptors is
/// legal: the run anchors at the first live slot, names the skipped count in
/// [`TypedDescriptorTableRun::outcome`], and keeps the live entries that follow.
/// An empty or unresolvable slot *after* the anchor keeps its slot (an
/// unknown-size run ends there, a known-size table refuses with its index), so
/// no table is silently inert and no later entry is slid down. `read` maps a
/// guest handle to the slot the descriptor names (the registry record for
/// views this backend wrote, or [`rdna2_view_descriptor_slot`]/
/// [`rdna2_sampler_descriptor_slot`] for raw console bytes).
pub fn enumerate_descriptor_table_in_heap<F>(
    base_handle: u64,
    heap: &DescriptorHeapRefV3,
    samplers: bool,
    table_size: Option<usize>,
    read: F,
) -> Result<TypedDescriptorTableRun, TableRunError>
where
    F: FnMut(u64) -> DescriptorSlot,
{
    enumerate_descriptor_table_in_heap_with(base_handle, heap, samplers, None, table_size, read)
}

/// [`enumerate_descriptor_table_in_heap`] with the field's declared kind.
///
/// `declared` is the range kind the converter reflection names for the field
/// (`None` for the reflection's kind-less `Table`), and `samplers` is the heap
/// the handle was bound in. The run's kind comes from
/// [`classify_table_field(declared, first_live_slot)`], never from a default:
///
/// * the declared kind and the descriptors agree — the run's kind is the
///   descriptors' kind and its `field` records that class;
/// * they disagree (a `Sampler` field whose heap holds views, or the reverse) —
///   the run's `kind` is the kind its own entries carry (a v3 table's entries
///   must match its kind) and its `field` is [`TableFieldKind::Ambiguous`];
///   [`TypedDescriptorTableRun::require_unambiguous`] refuses the typed path,
///   and a caller that knows each entry's shape may still bind the entries (the
///   heap stride, not the field's increment, placed them);
/// * no slot is live — the kind is the declared kind when there is one, and
///   only otherwise the kind of the heap the handle was bound in; the `field`
///   is [`TableFieldKind::NoDescriptor`], so the census can tell an all-null
///   field from a classified one.
pub fn enumerate_descriptor_table_in_heap_with<F>(
    base_handle: u64,
    heap: &DescriptorHeapRefV3,
    samplers: bool,
    declared: Option<DescriptorKind>,
    table_size: Option<usize>,
    mut read: F,
) -> Result<TypedDescriptorTableRun, TableRunError>
where
    F: FnMut(u64) -> DescriptorSlot,
{
    if base_handle == 0 {
        return Err(TableRunError::HandleZero);
    }
    if heap.stride == 0 {
        return Err(TableRunError::InvalidHeap(
            "the descriptor stride is zero",
        ));
    }
    if heap.count == 0 {
        return Err(TableRunError::InvalidHeap(
            "the descriptor heap holds no descriptors",
        ));
    }
    let stride = u64::from(heap.stride);
    let Some(offset) = base_handle.checked_sub(heap.gpu_base) else {
        return Err(TableRunError::OutsideHeap {
            handle: base_handle,
        });
    };
    if !offset.is_multiple_of(stride) {
        return Err(TableRunError::OutsideHeap {
            handle: base_handle,
        });
    }
    let first = offset / stride;
    if first >= u64::from(heap.count) {
        return Err(TableRunError::OutsideHeap {
            handle: base_handle,
        });
    }
    let remaining = (u64::from(heap.count) - first) as usize;
    // ADR-064 correction: the root signature's table size is authoritative. A
    // v3 table carries at most `MAX_DESCRIPTOR_BINDINGS_V3` entries, so when the
    // guest does not know the size (the table handle alone carries none), the
    // run is bounded by that cap and ends at the first slot the heap does not
    // fill, exactly as a heap-allocated table ends. A *known* size that exceeds
    // the cap is still a named refusal: binding a prefix of it would be a
    // silent truncation.
    let known_size = table_size.is_some();
    let count = match table_size {
        Some(size) if size == 0 || size > remaining => {
            return Err(TableRunError::OutsideHeap {
                handle: base_handle,
            });
        }
        Some(size) if size > MAX_DESCRIPTOR_BINDINGS_V3 => {
            return Err(TableRunError::OverCap { count: size });
        }
        Some(size) => size,
        None => remaining.min(MAX_DESCRIPTOR_BINDINGS_V3),
    };
    let mut boundary = TableRunBoundary::HeapEnd;
    let mut entries = Vec::with_capacity(count);
    let mut run_kind: Option<DescriptorKind> = None;
    let mut first_live: Option<DescriptorSlot> = None;
    let mut leading_nulls = 0usize;
    for index in 0..count {
        let handle = heap.gpu_base + (first + index as u64) * stride;
        let slot = read(handle);
        // A leading null descriptor is legal: D3D12 and the console let the
        // title write none at all for an absent binding and still bind the
        // table. It is skipped, counted and named ([`TableRunOutcome`]), never
        // a refusal, and the live slots after it are kept. An interior null
        // keeps its slot: it ends the run (or refuses a known-size table)
        // instead of sliding later entries down into it.
        if run_kind.is_none() && slot == DescriptorSlot::Empty {
            leading_nulls += 1;
            continue;
        }
        let (kind, entry) = match slot {
            DescriptorSlot::Live(kind, binding) => (kind, DescriptorEntry::Buffer(binding)),
            DescriptorSlot::Texture(kind, handle) => (kind, DescriptorEntry::Texture(handle)),
            DescriptorSlot::Sampler(handle) => {
                (DescriptorKind::Sampler, DescriptorEntry::Sampler(handle))
            }
            DescriptorSlot::Empty => {
                if known_size {
                    return Err(TableRunError::EmptyInHeap { index, count });
                }
                boundary = TableRunBoundary::Empty;
                break;
            }
            DescriptorSlot::Unresolvable(why) => {
                // The first *live* slot is the entry a table must carry: a slot
                // this backend cannot name there is a named refusal, never the
                // `Empty` a boot would read as "the table is genuinely empty"
                // (the ADR-064 follow-up). Past the anchor an unknown-size run
                // ends at the slot, because the table's real size is not known
                // and a slot beyond it may be leftover heap.
                if run_kind.is_none() {
                    return Err(TableRunError::UnsupportedAt { index, why });
                }
                boundary = TableRunBoundary::Empty;
                break;
            }
        };
        if samplers != (kind == DescriptorKind::Sampler) {
            if run_kind.is_none() {
                return Err(TableRunError::UnsupportedAt {
                    index,
                    why: if samplers {
                        "a sampler heap holds a view descriptor"
                    } else {
                        "a view heap holds a sampler descriptor"
                    },
                });
            }
            if !known_size {
                boundary = TableRunBoundary::KindChange { kind };
                break;
            }
            return Err(TableRunError::UnsupportedAt {
                index,
                why: if samplers {
                    "a sampler heap holds a view descriptor"
                } else {
                    "a view heap holds a sampler descriptor"
                },
            });
        }
        if let Some(run_kind) = run_kind {
            if run_kind != kind {
                if !known_size {
                    boundary = TableRunBoundary::KindChange { kind };
                    break;
                }
                return Err(TableRunError::UnsupportedAt {
                    index,
                    why: "the active-heap run changes descriptor kind",
                });
            }
        } else {
            run_kind = Some(kind);
            first_live = Some(slot);
        }
        entries.push(entry);
    }
    let outcome = match run_kind {
        Some(_) if leading_nulls > 0 => TableRunOutcome::NullLeading {
            nulls: leading_nulls,
        },
        Some(_) => TableRunOutcome::Anchored,
        // Every slot in the requested range held no live descriptor: a null
        // table, which the title bound as a null descriptor per register.
        None => TableRunOutcome::AllNull,
    };
    note_table_outcome(outcome);
    // The field's kind comes from its declaration and its descriptors, never
    // from a default: `classify_table_field` names the class and the mismatch
    // when the two disagree. The run's `kind` is always the kind its own
    // entries carry (the heap stride placed them, and a v3 table's entries must
    // match its kind); the `field` member names the disagreement, and
    // `require_unambiguous` refuses the typed path. Only an all-null field with
    // no declared kind falls back to the heap it was bound in, and the
    // `NoDescriptor` field word says that is what happened.
    let field = classify_table_field(declared, first_live.unwrap_or(DescriptorSlot::Empty));
    let kind = run_kind
        .or_else(|| field.kind())
        .or(declared)
        .unwrap_or(if samplers {
            DescriptorKind::Sampler
        } else {
            DescriptorKind::Srv
        });
    Ok(TypedDescriptorTableRun {
        kind,
        field,
        entries,
        boundary,
        outcome,
    })
}

/// A Wire v3 entry together with the pins its ranges hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved<T> {
    /// The entry to record into the producer.
    pub entry: T,
    /// Tokens returned by [`GuestRangeResolver::retain`], one per range.
    pub tokens: Vec<u64>,
}

impl<T> Resolved<T> {
    /// Splits the entry from its pins.
    pub fn into_parts(self) -> (T, Vec<u64>) {
        (self.entry, self.tokens)
    }
}

/// Rejects ranges that cannot name a live share allocation.
fn checked_range(range: &GuestRange) -> Result<(), ResolveError> {
    if range.allocation_id == 0 {
        return Err(ResolveError::Invalid("the range names no share allocation"));
    }
    if range.generation == 0 {
        return Err(ResolveError::Invalid("the range's generation is zero"));
    }
    if range.size == 0 {
        return Err(ResolveError::Invalid("the range's backing window is empty"));
    }
    if !range.byte_offset.is_multiple_of(PAGE) {
        return Err(ResolveError::Invalid(
            "the backing window does not start on a share page",
        ));
    }
    if !range.size.is_multiple_of(PAGE) {
        return Err(ResolveError::Invalid(
            "the backing window is not a whole number of share pages",
        ));
    }
    Ok(())
}

/// Rejects a generation the host's kind 2 registry does not carry.
///
/// The host registers every allocation as generation 1
/// (`victory_metal::guest_ipc::REGISTRATION_GENERATION`) and validates every
/// binding against it, so a range the provider reports with another generation
/// is refused here instead of producing a submission the host must reject.
fn check_generation(range: &GuestRange) -> Result<(), ResolveError> {
    if range.generation != victory_metal::guest_ipc::REGISTRATION_GENERATION {
        return Err(ResolveError::Unsupported(
            "the range's allocation generation is not the host's kind 2 generation",
        ));
    }
    Ok(())
}

/// Checks a known writable bind range against the opt-in placed-heap watch.
pub fn guard_uav_range(
    operation: &'static str,
    address: u64,
    length: u64,
) -> Result<(), ResolveError> {
    use crate::descriptor::tail_watch;
    let overlap = tail_watch::gpu_write_guard(operation, address, length);
    tail_watch::note_gpu_write_shaped(operation, address, length, true);
    if overlap.is_some() {
        return Err(ResolveError::Invalid("a UAV overlaps a placed-heap page trailer"));
    }
    Ok(())
}

/// Checks each resolved UAV buffer range, including table bindings reused by
/// the recording cache. The wire length includes the resolver's clamp.
pub(super) fn guard_uav_table(
    entries: &[DescriptorEntry],
    table: &DescriptorTableV3,
) -> Result<(), ResolveError> {
    if table.kind != DescriptorKind::Uav || !crate::descriptor::tail_watch::gpu_watch_enabled() {
        return Ok(());
    }
    for (guest, wire) in entries.iter().zip(&table.bindings) {
        if let (Some(guest), Some(wire)) = (guest.as_buffer(), wire.as_buffer()) {
            guard_uav_range("UAV.descriptor", guest.address, wire.length)?;
        }
    }
    Ok(())
}

/// The wire byte offset of `[address, address + len)` inside `range`.
fn binding_offset(range: &GuestRange, address: u64, len: u64) -> Result<u64, ResolveError> {
    address
        .checked_add(len)
        .ok_or(ResolveError::Invalid("the guest address range overflows"))?;
    let within = address & (PAGE - 1);
    let end = within
        .checked_add(len)
        .ok_or(ResolveError::Invalid("the guest range overflows"))?;
    if end > range.size {
        return Err(ResolveError::Invalid(
            "the guest range leaves the backing window it resolved to",
        ));
    }
    range
        .byte_offset
        .checked_add(end)
        .ok_or(ResolveError::Invalid("the share offset range overflows"))?;
    Ok(range.byte_offset + within)
}

/// Resolves and pins the range a root CBV/SRV/UAV names.
///
/// The guest call carries only the GPU virtual address; `len` is the caller's
/// knowledge of what the shader may read. The returned entry's offset is the
/// exact in-allocation byte offset of `address`, so an unaligned address is
/// preserved rather than rounded down to its page.
pub fn root_buffer_view(
    resolver: &dyn GuestRangeResolver,
    slot: u16,
    address: u64,
    len: u64,
) -> Result<Resolved<RootBufferView>, ResolveError> {
    if address == 0 {
        return Err(ResolveError::Invalid("the root view address is zero"));
    }
    if len == 0 {
        return Err(ResolveError::Invalid("the root view length is zero"));
    }
    if len > MAX_RESOURCE_LEN {
        return Err(ResolveError::Unsupported("the root view is too large"));
    }
    let range = resolver.resolve(address, len)?;
    checked_range(&range)?;
    let offset = binding_offset(&range, address, len)?;
    let token = {
        let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::SeamRetain);
        resolver.retain(&range)?
    };
    Ok(Resolved {
        entry: RootBufferView {
            slot,
            allocation_id: range.allocation_id,
            generation: range.generation,
            offset,
            length: len,
        },
        tokens: vec![token],
    })
}

/// Resolves and pins a root view whose guest call carries no byte length
/// (D3D12's `SetGraphicsRoot*View` passes only the GPU virtual address).
///
/// The view covers the rest of the page window the address resolves into, and
/// its offset is the exact in-allocation byte offset of the address.
pub fn root_buffer_view_page(
    resolver: &dyn GuestRangeResolver,
    slot: u16,
    address: u64,
) -> Result<Resolved<RootBufferView>, ResolveError> {
    if address == 0 {
        return Err(ResolveError::Invalid("the root view address is zero"));
    }
    let range = resolver.resolve(address, 1)?;
    checked_range(&range)?;
    let within = address & (PAGE - 1);
    let len = range
        .size
        .checked_sub(within)
        .ok_or(ResolveError::Invalid(
            "the root view address leaves the backing window",
        ))?;
    if len == 0 {
        return Err(ResolveError::Invalid("the root view has no backing bytes"));
    }
    if len > MAX_RESOURCE_LEN {
        return Err(ResolveError::Unsupported("the root view is too large"));
    }
    let offset = binding_offset(&range, address, len)?;
    let token = {
        let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::SeamRetain);
        resolver.retain(&range)?
    };
    Ok(Resolved {
        entry: RootBufferView {
            slot,
            allocation_id: range.allocation_id,
            generation: range.generation,
            offset,
            length: len,
        },
        tokens: vec![token],
    })
}

/// Resolves and pins one homogeneous descriptor table of buffer ranges.
///
/// This is the buffer-only form kept for callers that already enumerated
/// [`GuestBinding`]s; [`descriptor_table_typed`] is the full encoder for
/// buffer, registered-texture and registered-sampler entries.
pub fn descriptor_table(
    resolver: &dyn GuestRangeResolver,
    handle: u64,
    set: u16,
    base_register: u16,
    kind: DescriptorKind,
    descriptors: &[GuestBinding],
) -> Result<Resolved<DescriptorTableV3>, ResolveError> {
    let entries: Vec<DescriptorEntry> = descriptors
        .iter()
        .copied()
        .map(DescriptorEntry::Buffer)
        .collect();
    descriptor_table_typed(resolver, handle, set, base_register, kind, &entries)
}

/// Resolves and pins one descriptor table, keeping each entry's shape.
///
/// `handle` is the D3D12 GPU descriptor handle of the table's first entry; it
/// is validated (non-zero) but the Wire frame carries the resolved entries, not
/// the handle. `entries` are the table entries in register order, as the caller
/// read them from guest descriptor memory; the encoder never splits, reorders,
/// truncates or pads them.
///
/// Wire v3 tags every entry individually
/// (`DESCRIPTOR_ENTRY_TAGGED`, ADR-044), so a table may mix buffer ranges and
/// registered-resource handles. A table whose entries all share the legacy
/// shape keeps the old single-tag layout. An entry the reflected range kind
/// cannot express (a texture in a CBV table, a sampler in a view table, a
/// buffer in a sampler table) and a zero registered handle stay fatal: those
/// entries name something the guest could not have bound either.
pub fn descriptor_table_typed(
    resolver: &dyn GuestRangeResolver,
    handle: u64,
    set: u16,
    base_register: u16,
    kind: DescriptorKind,
    entries: &[DescriptorEntry],
) -> Result<Resolved<DescriptorTableV3>, ResolveError> {
    if handle == 0 {
        return Err(ResolveError::Invalid("the descriptor-table handle is zero"));
    }
    if entries.is_empty() {
        // The runners only produce an empty run for an all-null table
        // ([`TableRunOutcome::AllNull`]): every register binds a null
        // descriptor, and Wire v3 carries no null table entry, so the table
        // cannot be recorded. Named here instead of a bare "empty table".
        return Err(ResolveError::Invalid(
            "a descriptor table whose every slot is null has no Wire v3 entry",
        ));
    }
    if entries.len() > MAX_DESCRIPTOR_BINDINGS_V3 {
        return Err(ResolveError::Unsupported(
            "the descriptor table has more bindings than a v3 table carries",
        ));
    }

    for entry in entries {
        if !entry.is_compatible_with(kind) {
            return Err(ResolveError::Unsupported(
                "the descriptor table entry shape does not match the reflected range kind",
            ));
        }
    }

    let mut bindings = Vec::with_capacity(entries.len());
    let mut tokens = Vec::with_capacity(entries.len());
    for entry in entries {
        let encoded = match entry {
            DescriptorEntry::Buffer(descriptor) => {
                let resolved = match resolve_descriptor(resolver, descriptor, kind) {
                    Ok(resolved) => resolved,
                    Err(error) => {
                        retire_all(resolver, &tokens);
                        return Err(error);
                    }
                };
                tokens.push(resolved.1);
                DescriptorTableEntryV3::Buffer(resolved.0)
            }
            DescriptorEntry::Texture(handle) => {
                if *handle == 0 {
                    retire_all(resolver, &tokens);
                    return Err(ResolveError::Invalid(
                        "a texture table entry's registered handle is zero",
                    ));
                }
                DescriptorTableEntryV3::Texture(*handle)
            }
            DescriptorEntry::Sampler(handle) => {
                if *handle == 0 {
                    retire_all(resolver, &tokens);
                    return Err(ResolveError::Invalid(
                        "a sampler table entry's registered handle is zero",
                    ));
                }
                DescriptorTableEntryV3::Sampler(*handle)
            }
        };
        bindings.push(encoded);
    }
    Ok(Resolved {
        entry: DescriptorTableV3 {
            set,
            base_register,
            kind,
            bindings,
        },
        tokens,
    })
}

/// Why a table names a handle this session did not register.
///
/// This is refused before the producer records the table, so an unregistered
/// handle can never reach a native submission (and never becomes a default
/// resource or sampler).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HandleError {
    /// No texture registration accepted this handle in the session.
    UnregisteredTexture(u64),
    /// No sampler registration accepted this handle in the session.
    UnregisteredSampler(u64),
}

impl std::fmt::Display for HandleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnregisteredTexture(handle) => write!(
                f,
                "descriptor table names unregistered texture handle 0x{handle:016x}"
            ),
            Self::UnregisteredSampler(handle) => write!(
                f,
                "descriptor table names unregistered sampler handle 0x{handle:016x}"
            ),
        }
    }
}

impl std::error::Error for HandleError {}

/// Checks every registered-resource entry against the session's registrations.
///
/// Buffer entries are validated by the host's allocation registry and are not
/// checked here. The two predicates are the live client's per-session sets, so
/// a handle from another session (or a hand-built one) is an explicit
/// [`HandleError`] rather than a silent default.
pub fn require_registered_handles(
    table: &DescriptorTableV3,
    texture_registered: impl Fn(u64) -> bool,
    sampler_registered: impl Fn(u64) -> bool,
) -> Result<(), HandleError> {
    for entry in &table.bindings {
        match entry {
            DescriptorTableEntryV3::Buffer(_) => {}
            DescriptorTableEntryV3::Texture(handle) => {
                if !texture_registered(*handle) {
                    return Err(HandleError::UnregisteredTexture(*handle));
                }
            }
            DescriptorTableEntryV3::Sampler(handle) => {
                if !sampler_registered(*handle) {
                    return Err(HandleError::UnregisteredSampler(*handle));
                }
            }
        }
    }
    Ok(())
}

/// Resolves, validates and pins one table entry.
fn resolve_descriptor(
    resolver: &dyn GuestRangeResolver,
    descriptor: &GuestBinding,
    kind: DescriptorKind,
) -> Result<(BufferBinding, u64), ResolveError> {
    if descriptor.address == 0 {
        return Err(ResolveError::Invalid("a descriptor's address is zero"));
    }
    if descriptor.len == 0 {
        return Err(ResolveError::Invalid("a descriptor's length is zero"));
    }
    if descriptor.len > MAX_RESOURCE_LEN {
        return Err(ResolveError::Unsupported("a descriptor range is too large"));
    }
    // A table entry's length is the descriptor's bounds clamp, not an access:
    // an unbounded console descriptor (`NUM_RECORDS × STRIDE` saturated at the
    // 4 GiB wire cap) or one whose claimed end passes its allocation binds the
    // allocation's remaining bytes (`resolve_clamped`). Its base must still be
    // share-backed, so an unmapped address keeps its named refusal.
    let (range, len) = {
        let _resolve = crate::guest_timing::guard(crate::guest_timing::Bucket::SeamResolve);
        resolver.resolve_clamped(descriptor.address, descriptor.len)?
    };
    if len == 0 || len > descriptor.len {
        return Err(ResolveError::Invalid(
            "the clamped descriptor range is empty or grew past its descriptor",
        ));
    }
    if len < descriptor.len {
        note_clamped_descriptor();
    }
    checked_range(&range)?;
    let offset = binding_offset(&range, descriptor.address, len)?;
    // Both ordinary tables and independently published translated entries
    // use this resolver. Check the clamped range before pinning it.
    if kind == DescriptorKind::Uav {
        guard_uav_range("UAV.descriptor", descriptor.address, len)?;
    }
    let token = {
        let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::SeamRetain);
        resolver.retain(&range)?
    };
    Ok((
        BufferBinding {
            allocation_id: range.allocation_id,
            generation: range.generation,
            offset,
            length: len,
        },
        token,
    ))
}

/// Best-effort rollback of pins taken for a binding that was then refused.
///
/// Retirement failures are ignored here: the primary error is the one the
/// caller reports, and the provider's registry makes a duplicate or unknown
/// retirement visible to the queue that owns the established pins.
pub fn retire_all(resolver: &dyn GuestRangeResolver, tokens: &[u64]) {
    for &token in tokens {
        let _ = resolver.retire(token);
    }
}

/// Builds the inline root-constant entry the Wire v3 stream carries.
///
/// Root constants are guest values, not guest addresses: an all-zero value is
/// valid, but an empty or oversized constant block is not.
pub fn root_constants(slot: u16, bytes: &[u8]) -> Result<RootConstantsV3, ResolveError> {
    if bytes.is_empty() {
        return Err(ResolveError::Invalid("the root constant block is empty"));
    }
    if bytes.len() > MAX_ROOT_CONSTANT_BYTES_V3 {
        return Err(ResolveError::Unsupported(
            "the root constant block is larger than a v3 command carries",
        ));
    }
    Ok(RootConstantsV3 {
        slot,
        bytes: bytes.to_vec(),
    })
}

/// Resolves and pins one D3D12 vertex-buffer view (`IASetVertexBuffers`).
///
/// The title passes the GPU virtual address of the first element and the byte
/// length visible to the shader; the Wire v3 binding carries the share
/// allocation, the exact in-allocation offset and that length, so the host can
/// validate the range against its kind 2 registration. The allocation id and
/// generation come from the resolver, never from the address.
pub fn vertex_buffer(
    resolver: &dyn GuestRangeResolver,
    address: u64,
    len: u64,
    stride: u32,
) -> Result<Resolved<VertexBuffer>, ResolveError> {
    if address == 0 {
        return Err(ResolveError::Invalid("the vertex buffer address is zero"));
    }
    if len == 0 {
        return Err(ResolveError::Invalid("the vertex buffer length is zero"));
    }
    if stride == 0 {
        return Err(ResolveError::Invalid("the vertex buffer stride is zero"));
    }
    if len > MAX_RESOURCE_LEN {
        return Err(ResolveError::Unsupported("the vertex buffer is too large"));
    }
    let range = resolver.resolve(address, len)?;
    checked_range(&range)?;
    check_generation(&range)?;
    let offset = binding_offset(&range, address, len)?;
    let token = {
        let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::SeamRetain);
        resolver.retain(&range)?
    };
    Ok(Resolved {
        entry: VertexBuffer {
            allocation_id: range.allocation_id,
            generation: range.generation,
            offset,
            stride,
            length: len,
        },
        tokens: vec![token],
    })
}

/// Resolves and pins one D3D12 index-buffer view (`IASetIndexBuffer`).
///
/// `format` is the wire's element width, converted by the caller from the DXGI
/// format number; a range the title names but the backing window does not cover
/// is an explicit error, never a clamped binding.
pub fn index_buffer(
    resolver: &dyn GuestRangeResolver,
    address: u64,
    len: u64,
    format: IndexFormat,
) -> Result<Resolved<IndexBufferBinding>, ResolveError> {
    if address == 0 {
        return Err(ResolveError::Invalid("the index buffer address is zero"));
    }
    if len == 0 {
        return Err(ResolveError::Invalid("the index buffer length is zero"));
    }
    if len > MAX_RESOURCE_LEN {
        return Err(ResolveError::Unsupported("the index buffer is too large"));
    }
    let range = resolver.resolve(address, len)?;
    checked_range(&range)?;
    check_generation(&range)?;
    let offset = binding_offset(&range, address, len)?;
    let token = {
        let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::SeamRetain);
        resolver.retain(&range)?
    };
    Ok(Resolved {
        entry: IndexBufferBinding {
            allocation_id: range.allocation_id,
            generation: range.generation,
            offset,
            length: len,
            format,
        },
        tokens: vec![token],
    })
}

/// [`root_constants`] for a title's 32-bit words, little-endian as the wire
/// requires.
pub fn root_constants_words(slot: u16, words: &[u32]) -> Result<RootConstantsV3, ResolveError> {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    root_constants(slot, &bytes)
}

/// One title root-constant parameter's place in a translated stage's single
/// `USER_DATA_SPACE` block.
///
/// The translated root signature declares one constants parameter per stage
/// (`ParameterKind::Constants`, register 0, [`USER_DATA_SPACE`]); a title's
/// root-constant parameter does not occupy a parameter of its own there. Its
/// words live at a dword range of that block instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantsSlot {
    /// Title root-parameter index (`Set*Root32BitConstant(s)` names it).
    pub slot: u16,
    /// First user-data dword of the translated block the parameter fills.
    pub base: u32,
    /// Dwords the parameter spans.
    pub dwords: u32,
}

impl ConstantsSlot {
    /// A `(slot, base, dwords)` table entry.
    pub const fn new(slot: u16, base: u32, dwords: u32) -> Self {
        Self { slot, base, dwords }
    }

    /// The dword one past the parameter's last word, or `None` on overflow.
    pub fn end(self) -> Option<u32> {
        self.base.checked_add(self.dwords)
    }
}

/// The `(title slot -> base user-data dword, dword count)` table of a
/// translated program, from the console program's own root layout.
///
/// A [`NativeProgram`]'s `RootParam` records, for each title root parameter,
/// the first user-data dword it fills (`user_data`, "First user-data dword
/// ([`HwStage::user_sgpr`])") and how many dwords it spans (`sgprs`). A
/// [`RootType::Constants`] parameter's range is therefore exactly the dword
/// range of the translated `USER_DATA_SPACE` block the shader reads
/// (`victory_shader::emit::UserData::index` is that same user-data index).
///
/// Parameters that are not constants are not part of the table: the host fills
/// their user-data dwords from the bound root views/tables, not from
/// `Set*Root32BitConstant(s)`.
///
/// Stages can disagree about a title slot's range. The first definition in
/// `programs` order wins and later ones are ignored, so the table is
/// deterministic; [`constants_layout_conflicts`] reports the disagreement so a
/// caller can keep it visible instead of guessing between them.
pub fn constants_layout(programs: &[NativeProgram]) -> Vec<ConstantsSlot> {
    let mut table: Vec<ConstantsSlot> = Vec::new();
    for program in programs {
        for param in &program.layout {
            if param.root != RootType::Constants || param.sgprs == 0 {
                continue;
            }
            let slot = u16::from(param.slot);
            let entry = ConstantsSlot::new(slot, u32::from(param.user_data), param.sgprs);
            if !table.iter().any(|known| known.slot == slot) {
                table.push(entry);
            }
        }
    }
    table.sort_by_key(|entry| entry.slot);
    table
}

/// The title slots whose `(base, dwords)` range two stages define differently.
///
/// A caller that must build one packed block for every stage cannot honour both
/// ranges; this names them instead of silently applying one.
pub fn constants_layout_conflicts(programs: &[NativeProgram]) -> Vec<u16> {
    let mut conflicts: Vec<u16> = Vec::new();
    let mut table: Vec<ConstantsSlot> = Vec::new();
    for program in programs {
        for param in &program.layout {
            if param.root != RootType::Constants || param.sgprs == 0 {
                continue;
            }
            let slot = u16::from(param.slot);
            let entry = ConstantsSlot::new(slot, u32::from(param.user_data), param.sgprs);
            match table.iter().find(|known| known.slot == slot) {
                Some(known) if *known != entry => {
                    if !conflicts.contains(&slot) {
                        conflicts.push(slot);
                    }
                }
                Some(_) => {}
                None => table.push(entry),
            }
        }
    }
    conflicts.sort_unstable();
    conflicts
}

// --------------------------------------------------------------- root arguments
//
// A title sets a root argument by *root parameter index*, which names a
// register, a register space and an argument kind only in the title's root
// signature. Under `VICTORY_BACKEND=metal` the converter derives its own root
// signature from the translated DXIL (`victory_shader::emit`): per-stage user
// data in [`USER_DATA_SPACE`], root CBV/SRV/UAV views and descriptor tables in
// [`ROOT_CBV_SPACE`], the title-memory page table in `MEMORY_SPACE`, and
// static samplers in [`SAMPLER_SPACE`]. The wire's `RootConstantsV3`,
// `RootBufferView` and `DescriptorTableV3` carry a root parameter *index* only,
// so an encoded plan that names `(root_parameter, space, kind, register/offset,
// size)` gives the host everything it needs to find the translated parameter.
//
// A record names the *declaration* the translated signature makes, not the
// title's descriptor placement. A root CBV/SRV/UAV view and a descriptor table
// are declared at `register = <title root-parameter index>` in the space
// [`victory_shader::emit`] binds their kind in, and the stage's single
// constants block is declared at `(USER_DATA_SPACE, 0)` with each title slot's
// words at the dword `offset` the packing writes them to. The host resolves a
// plan entry by exactly that `(space, register, kind)` identity
// (`RootParameterMap` / `root_parameter_for_argument`), so recording a
// descriptor's base register instead would name no declared parameter.
//
// The plan is versioned so a reader that predates the `space` field keeps
// decoding the old shape: version 1 records carry no space and decode with the
// kind's default space, version 2 records carry it explicitly. An older reader
// that sees version 2 refuses it by version instead of mis-reading the bytes as
// a legacy record.

use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};

/// The largest register space a captured root argument may name.
///
/// D3D12 register spaces are sparse but a plan is not a root signature: an
/// argument past this is not a space this backend can have translated.
pub const MAX_ROOT_SPACE: u16 = 15;

/// The most root arguments one encoded plan carries.
pub const MAX_ROOT_ARGUMENTS: usize = 256;

/// Magic of the versioned root-argument plan (`VRAB`).
pub const ROOT_ARGUMENT_MAGIC: [u8; 4] = *b"VRAB";

/// The plan version that carries the register space.
pub const ROOT_ARGUMENT_VERSION: u8 = 2;

/// The plan version before the space field existed.
///
/// Its records decode with [`RootArgumentKind::translated_space`], which is
/// exactly the space the translated signature gives that kind.
pub const ROOT_ARGUMENT_VERSION_LEGACY: u8 = 1;

/// Bytes of one version 2 record (space included):
/// `root_parameter(2) space(2) kind(1) register(2) offset(4) size(4)`.
const ROOT_ARGUMENT_RECORD_V2: usize = 15;

/// Bytes of one version 1 record (no space):
/// `root_parameter(2) kind(1) register(2) offset(4) size(4)`.
const ROOT_ARGUMENT_RECORD_V1: usize = 13;

/// Bytes of the plan header: magic, version, count.
const ROOT_ARGUMENT_HEADER: usize = 7;

/// Which translated root argument a captured title root parameter feeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RootArgumentKind {
    /// A 32-bit-constants block (`Set*Root32BitConstants`).
    Constants = 0,
    /// A root CBV, SRV or UAV (`Set*Root*View`).
    RootView = 1,
    /// A descriptor table of CBV, SRV or UAV ranges.
    DescriptorTable = 2,
    /// A descriptor table of sampler states.
    SamplerTable = 3,
}

impl RootArgumentKind {
    /// The wire code of this kind.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// The kind a wire code names, or `None` for an unknown code.
    pub const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Constants,
            1 => Self::RootView,
            2 => Self::DescriptorTable,
            3 => Self::SamplerTable,
            _ => return None,
        })
    }

    /// The translated register space this kind is bound in.
    ///
    /// This is the mapping `victory_shader::emit` gives the translated root
    /// signature; it is the space a version 1 record (which has no space
    /// field) is decoded with.
    pub const fn translated_space(self) -> u16 {
        match self {
            Self::Constants => USER_DATA_SPACE as u16,
            Self::RootView | Self::DescriptorTable => ROOT_CBV_SPACE as u16,
            Self::SamplerTable => SAMPLER_SPACE as u16,
        }
    }

    /// A short name for errors and diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Constants => "root constants",
            Self::RootView => "root view",
            Self::DescriptorTable => "descriptor table",
            Self::SamplerTable => "sampler table",
        }
    }
}

/// One captured root argument as the translated root signature addresses it.
///
/// `root_parameter` keeps the title's root-parameter index, which is also the
/// index the wire's root commands carry today. `space`, `kind` and `register`
/// let the host find the translated parameter; `offset` and `size` describe the
/// argument's extent (constants bytes, or a view/table range).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootArgument {
    /// Title root-parameter index the title set.
    pub root_parameter: u16,
    /// Register space the translated root signature binds it in.
    pub space: u16,
    /// What the argument is.
    pub kind: RootArgumentKind,
    /// The declaration's register: the title root-parameter index for a view
    /// or table (the register the translated signature declares it at), or the
    /// constants block's base register (`0`).
    pub register: u16,
    /// Constants block's starting dword; `0` for a view or table.
    pub offset: u32,
    /// Bytes of a constants block or view, or entries of a table.
    pub size: u32,
}

impl RootArgument {
    /// A constants block: `words` dwords written at dword `offset`.
    pub fn constants(
        root_parameter: u16,
        space: u16,
        offset: u32,
        words: usize,
    ) -> Result<Self, RootArgumentError> {
        let size = u32::try_from(words)
            .ok()
            .and_then(|words| words.checked_mul(4))
            .ok_or(RootArgumentError::Invalid(
                "the root constant block is too large",
            ))?;
        Self {
            root_parameter,
            space,
            kind: RootArgumentKind::Constants,
            register: 0,
            offset,
            size,
        }
        .checked()
    }

    /// A root CBV/SRV/UAV view.
    ///
    /// The translated signature declares a root view at register
    /// `root_parameter` (the title's index) in `space`, so that is the
    /// declaration's register, not the title's descriptor register.
    pub const fn root_view(root_parameter: u16, space: u16, length: u32) -> Self {
        Self {
            root_parameter,
            space,
            kind: RootArgumentKind::RootView,
            register: root_parameter,
            offset: 0,
            size: length,
        }
    }

    /// A descriptor table of `entries` at the declaration `root_parameter`
    /// names.
    ///
    /// A translated descriptor-table parameter's register is the title's
    /// root-parameter index. `_base_register` is the title's descriptor base
    /// register: it is not part of the declaration identity and is kept only
    /// so a caller that already carries the wire table keeps its call shape.
    pub const fn descriptor_table(
        root_parameter: u16,
        space: u16,
        _base_register: u16,
        kind: RootArgumentKind,
        entries: u32,
    ) -> Self {
        Self {
            root_parameter,
            space,
            kind,
            register: root_parameter,
            offset: 0,
            size: entries,
        }
    }

    /// Checks the argument against the spaces and shapes this backend names.
    pub fn validate(&self) -> Result<(), RootArgumentError> {
        if self.space > MAX_ROOT_SPACE {
            return Err(RootArgumentError::UnknownSpace { space: self.space });
        }
        if self.kind == RootArgumentKind::SamplerTable && self.space != SAMPLER_SPACE as u16 {
            return Err(RootArgumentError::SamplerNonSamplerSpace { space: self.space });
        }
        if self.size == 0 {
            return Err(RootArgumentError::Invalid("the root argument is empty"));
        }
        Ok(())
    }

    fn checked(self) -> Result<Self, RootArgumentError> {
        self.validate()?;
        Ok(self)
    }
}

/// Why a root-argument plan could not be validated or decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RootArgumentError {
    /// The plan is malformed.
    Invalid(&'static str),
    /// The space is past [`MAX_ROOT_SPACE`].
    UnknownSpace {
        /// The space the argument named.
        space: u16,
    },
    /// A sampler table is not in [`SAMPLER_SPACE`].
    SamplerNonSamplerSpace {
        /// The space the table named.
        space: u16,
    },
    /// A constants write extends past the block the pipeline declared.
    ConstantsBeyondBlock {
        /// Dword offset of the write.
        offset: u32,
        /// Bytes the write reaches.
        end: u32,
        /// Bytes the translated block declares.
        block: u32,
    },
    /// The plan names a version this reader does not know.
    UnsupportedVersion(u8),
    /// The plan carries more than [`MAX_ROOT_ARGUMENTS`].
    TooMany(usize),
    /// The plan ends in the middle of a record.
    Truncated,
}

impl std::fmt::Display for RootArgumentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(why) => write!(f, "invalid root argument: {why}"),
            Self::UnknownSpace { space } => {
                write!(f, "root argument names unknown register space {space}")
            }
            Self::SamplerNonSamplerSpace { space } => write!(
                f,
                "a sampler table is in space {space}, not the sampler space {}",
                SAMPLER_SPACE
            ),
            Self::ConstantsBeyondBlock { offset, end, block } => write!(
                f,
                "root constants at dword {offset} reach {end} bytes past the declared {block}"
            ),
            Self::UnsupportedVersion(version) => {
                write!(f, "root-argument plan version {version} is not supported")
            }
            Self::TooMany(count) => write!(
                f,
                "the root-argument plan carries {count}, more than {MAX_ROOT_ARGUMENTS}"
            ),
            Self::Truncated => write!(f, "the root-argument plan ends mid-record"),
        }
    }
}

impl std::error::Error for RootArgumentError {}

/// Encodes a root-argument plan in the current (version 2) shape.
///
/// The header names the version, so a reader can tell a legacy record from one
/// that carries a space before it reads any record.
pub fn encode_root_arguments(
    arguments: &[RootArgument],
) -> Result<Vec<u8>, RootArgumentError> {
    if arguments.len() > MAX_ROOT_ARGUMENTS {
        return Err(RootArgumentError::TooMany(arguments.len()));
    }
    let mut out = Vec::with_capacity(
        ROOT_ARGUMENT_HEADER + ROOT_ARGUMENT_RECORD_V2 * arguments.len(),
    );
    out.extend_from_slice(&ROOT_ARGUMENT_MAGIC);
    out.push(ROOT_ARGUMENT_VERSION);
    out.extend_from_slice(&(arguments.len() as u16).to_le_bytes());
    for argument in arguments {
        argument.validate()?;
        out.extend_from_slice(&argument.root_parameter.to_le_bytes());
        out.extend_from_slice(&argument.space.to_le_bytes());
        out.push(argument.kind.code());
        out.extend_from_slice(&argument.register.to_le_bytes());
        out.extend_from_slice(&argument.offset.to_le_bytes());
        out.extend_from_slice(&argument.size.to_le_bytes());
    }
    Ok(out)
}

/// Decodes a root-argument plan, accepting both the legacy (version 1, no
/// space) and current (version 2) record shapes.
///
/// A version 1 record decodes with the kind's translated space, which is where
/// the pre-space encoder implicitly put it. An unknown version is refused
/// before any record is read, so an older reader never mis-interprets a newer
/// payload as a legacy one.
pub fn decode_root_arguments(bytes: &[u8]) -> Result<Vec<RootArgument>, RootArgumentError> {
    let header = bytes.get(..ROOT_ARGUMENT_HEADER).ok_or(RootArgumentError::Truncated)?;
    if header[..4] != ROOT_ARGUMENT_MAGIC {
        return Err(RootArgumentError::Invalid("the plan magic is not VRAB"));
    }
    let version = header[4];
    let count = usize::from(u16::from_le_bytes([header[5], header[6]]));
    if count > MAX_ROOT_ARGUMENTS {
        return Err(RootArgumentError::TooMany(count));
    }
    let record = match version {
        ROOT_ARGUMENT_VERSION_LEGACY => ROOT_ARGUMENT_RECORD_V1,
        ROOT_ARGUMENT_VERSION => ROOT_ARGUMENT_RECORD_V2,
        other => return Err(RootArgumentError::UnsupportedVersion(other)),
    };
    let expected = ROOT_ARGUMENT_HEADER
        .checked_add(record.checked_mul(count).ok_or(RootArgumentError::TooMany(count))?)
        .ok_or(RootArgumentError::TooMany(count))?;
    if bytes.len() < expected {
        return Err(RootArgumentError::Truncated);
    }
    if bytes.len() > expected {
        return Err(RootArgumentError::Invalid(
            "the plan has trailing bytes after its last record",
        ));
    }
    let mut arguments = Vec::with_capacity(count);
    let mut at = ROOT_ARGUMENT_HEADER;
    for _ in 0..count {
        let root_parameter = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let (space, kind_at) = match version {
            ROOT_ARGUMENT_VERSION => (
                u16::from_le_bytes([bytes[at + 2], bytes[at + 3]]),
                at + 4,
            ),
            _ => (0, at + 2),
        };
        let code = bytes[kind_at];
        let kind = RootArgumentKind::from_code(code)
            .ok_or(RootArgumentError::Invalid("the plan names an unknown root-argument kind"))?;
        let space = if version == ROOT_ARGUMENT_VERSION_LEGACY {
            kind.translated_space()
        } else {
            space
        };
        let register_at = kind_at + 1;
        let offset_at = register_at + 2;
        let size_at = offset_at + 4;
        let register = u16::from_le_bytes([bytes[register_at], bytes[register_at + 1]]);
        let offset = u32::from_le_bytes(bytes[offset_at..offset_at + 4].try_into().unwrap());
        let size = u32::from_le_bytes(bytes[size_at..size_at + 4].try_into().unwrap());
        let argument = RootArgument {
            root_parameter,
            space,
            kind,
            register,
            offset,
            size,
        };
        argument.validate()?;
        arguments.push(argument);
        at += record;
    }
    Ok(arguments)
}

/// Refuses a constants write that reaches past the block a translated pipeline
/// declared for `(root_parameter, space)`.
///
/// `declared_dwords` is the block size the translated stage's user data has;
/// a write the title makes past it would be silently unreadable by the
/// translated shader, so it is named instead.
pub fn check_constant_block(
    _root_parameter: u16,
    _space: u16,
    offset: u32,
    words: usize,
    declared_dwords: u32,
) -> Result<(), RootArgumentError> {
    let start = offset
        .checked_mul(4)
        .ok_or(RootArgumentError::Invalid("the constants offset overflows"))?;
    let bytes = u32::try_from(words)
        .ok()
        .and_then(|words| words.checked_mul(4))
        .ok_or(RootArgumentError::Invalid("the root constant write is too large"))?;
    let end = start
        .checked_add(bytes)
        .ok_or(RootArgumentError::Invalid("the constants write overflows"))?;
    let block = declared_dwords
        .checked_mul(4)
        .ok_or(RootArgumentError::Invalid("the declared block overflows"))?;
    if end > block {
        return Err(RootArgumentError::ConstantsBeyondBlock {
            offset,
            end,
            block,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use victory_metal::wire_v3::DescriptorKind;

    #[test]
    fn guest_and_share_range_ends_must_both_fit_in_u64() {
        let mut range = GuestRange {
            allocation_id: 1,
            generation: 1,
            byte_offset: PAGE,
            size: PAGE,
        };
        assert_eq!(binding_offset(&range, PAGE + 4, PAGE - 4), Ok(PAGE + 4));
        assert_eq!(
            binding_offset(&range, u64::MAX - 3, 4),
            Err(ResolveError::Invalid("the guest address range overflows")),
        );
        range.byte_offset = u64::MAX & !(PAGE - 1);
        assert_eq!(
            binding_offset(&range, PAGE, PAGE),
            Err(ResolveError::Invalid("the share offset range overflows")),
        );
    }

    /// A resolver over one synthetic share allocation of `pages` pages.
    struct FakeResolver {
        base: u64,
        allocation_id: u64,
        generation: u32,
        pages: u64,
        retained: Mutex<HashMap<u64, GuestRange>>,
        pins: AtomicU64,
        retires: AtomicU64,
    }

    impl FakeResolver {
        fn new() -> Self {
            Self {
                base: 0x1_0000_0000,
                allocation_id: 7,
                generation: 1,
                pages: 4,
                retained: Mutex::new(HashMap::new()),
                pins: AtomicU64::new(1),
                retires: AtomicU64::new(0),
            }
        }

        fn page_address(&self, page: u64) -> u64 {
            self.base + page * PAGE
        }

        fn live(&self) -> usize {
            self.retained.lock().unwrap_or_else(|e| e.into_inner()).len()
        }
    }

    impl GuestRangeResolver for FakeResolver {
        fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
            if guest_address == 0 || len == 0 {
                return Err(ResolveError::Invalid("zero address or length"));
            }
            if guest_address < self.base {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            let first = (guest_address - self.base) / PAGE;
            let last = (guest_address - self.base + len - 1) / PAGE;
            if last >= self.pages {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            Ok(GuestRange {
                allocation_id: self.allocation_id,
                generation: self.generation,
                byte_offset: first * PAGE,
                size: (last - first + 1) * PAGE,
            })
        }

        fn retain(&self, range: &GuestRange) -> Result<u64, ResolveError> {
            let token = self.pins.fetch_add(1, Ordering::Relaxed);
            self.retained
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(token, *range);
            Ok(token)
        }

        fn retire(&self, token: u64) -> Result<(), ResolveError> {
            self.retires.fetch_add(1, Ordering::Relaxed);
            if self
                .retained
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&token)
                .is_some()
            {
                Ok(())
            } else {
                Err(ResolveError::Retire("the token is unknown or already retired"))
            }
        }
    }

    #[test]
    fn unaligned_addresses_resolve_to_a_page_window_and_exact_offsets() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let address = page + 0x123;

        let resolved = root_buffer_view(&resolver, 3, address, 0x456).expect("an unaligned view");
        let (view, tokens) = resolved.into_parts();
        assert_eq!(view.allocation_id, 7);
        assert_eq!(view.generation, 1);
        assert_eq!(view.slot, 3);
        assert_eq!(view.offset, 0x123, "the in-page byte is preserved");
        assert_eq!(view.length, 0x456);
        assert_eq!(tokens.len(), 1);
        assert_eq!(resolver.live(), 1);

        // The same range resolved directly is the page-aligned window.
        let range = resolver.resolve(address, 0x456).expect("the resolved range");
        assert_eq!(
            range,
            GuestRange {
                allocation_id: 7,
                generation: 1,
                byte_offset: 0,
                size: PAGE,
            }
        );

        // A root view whose guest call carries no length covers the rest of
        // its page window, still at the exact offset.
        let window = root_buffer_view_page(&resolver, 1, address)
            .expect("a root view with no guest length");
        assert_eq!(window.entry.offset, 0x123);
        assert_eq!(window.entry.length, PAGE - 0x123);
        assert_eq!(window.tokens.len(), 1);
        assert_eq!(resolver.live(), 2);
        retire_all(&resolver, &window.tokens);

        // A range that starts in page 0 and reaches page 1 resolves to both.
        let spanning = resolver
            .resolve(page + PAGE - 0x10, 0x20)
            .expect("a spanning range");
        assert_eq!(
            (spanning.byte_offset, spanning.size),
            (0, 2 * PAGE),
            "the covered window is page rounded"
        );

        resolver.retire(tokens[0]).expect("retire the pin");
        assert_eq!(resolver.live(), 0);
    }

    /// `IASetIndexBuffer` keeps the allocation, the exact in-page byte offset
    /// and the element width the title named — the three fields a silently
    /// defaulted zero would change the draw.
    #[test]
    fn an_index_buffer_keeps_its_allocation_offset_and_element_width() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(1);
        let address = page + 0x200;

        for format in [IndexFormat::Uint16, IndexFormat::Uint32] {
            let resolved = index_buffer(&resolver, address, 0x180, format)
                .expect("an index buffer in a mapped page");
            let (binding, tokens) = resolved.into_parts();
            assert_eq!(binding.allocation_id, 7, "the share allocation, never 0");
            assert_eq!(binding.generation, 1);
            assert_eq!(
                binding.offset,
                PAGE + 0x200,
                "the byte offset inside the allocation is exact"
            );
            assert_eq!(binding.length, 0x180, "the length is the title's range");
            assert_eq!(
                binding.format, format,
                "R16_UINT and R32_UINT keep their own width"
            );
            assert_eq!(tokens.len(), 1, "the backing range stays pinned");
            retire_all(&resolver, &tokens);
        }
        assert_eq!(
            resolver.live(),
            0,
            "each resolution is retired exactly once"
        );

        // The empty and zero-address views are named refusals, not a binding
        // the host would read as allocation 0.
        assert!(index_buffer(&resolver, 0, 0x100, IndexFormat::Uint32).is_err());
        assert!(index_buffer(&resolver, address, 0, IndexFormat::Uint32).is_err());
        assert!(
            index_buffer(
                &resolver,
                address,
                MAX_RESOURCE_LEN + 1,
                IndexFormat::Uint32
            )
            .is_err()
        );
        assert!(resolver.live() == 0, "a refused view pins nothing");
    }

    #[test]
    fn descriptor_tables_bind_every_entry_at_its_exact_offset() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let descriptors = [
            GuestBinding {
                address: page + 0x20,
                len: 0x100,
            },
            GuestBinding {
                address: page + PAGE + 0x10,
                len: 0x40,
            },
        ];
        let resolved = descriptor_table(
            &resolver,
            0xdead_0000,
            2,
            5,
            DescriptorKind::Cbv,
            &descriptors,
        )
        .expect("a two-entry table");
        let (table, tokens) = resolved.into_parts();
        assert_eq!((table.set, table.base_register), (2, 5));
        assert_eq!(table.kind, DescriptorKind::Cbv);
        assert_eq!(table.bindings.len(), 2);
        let first = table.bindings[0].as_buffer().expect("first buffer entry");
        let second = table.bindings[1].as_buffer().expect("second buffer entry");
        assert_eq!((first.offset, first.length), (0x20, 0x100));
        assert_eq!((second.offset, second.length), (PAGE + 0x10, 0x40));
        assert_eq!(tokens.len(), 2);
        assert_eq!(resolver.live(), 2);

        retire_all(&resolver, &tokens);
        assert_eq!(resolver.live(), 0);
        assert_eq!(resolver.retires.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn zero_addresses_handles_and_lengths_are_rejected_before_resolving() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);

        assert!(matches!(
            root_buffer_view(&resolver, 0, 0, 16),
            Err(ResolveError::Invalid(_))
        ));
        assert!(matches!(
            root_buffer_view(&resolver, 0, page, 0),
            Err(ResolveError::Invalid(_))
        ));
        assert!(matches!(
            descriptor_table(&resolver, 0, 0, 0, DescriptorKind::Srv, &[
                GuestBinding {
                    address: page,
                    len: 16
                }
            ]),
            Err(ResolveError::Invalid(_))
        ));
        assert!(matches!(
            descriptor_table(&resolver, 0x100, 0, 0, DescriptorKind::Srv, &[
                GuestBinding {
                    address: 0,
                    len: 16
                }
            ]),
            Err(ResolveError::Invalid(_))
        ));
        assert!(matches!(
            descriptor_table(&resolver, 0x100, 0, 0, DescriptorKind::Srv, &[
                GuestBinding {
                    address: page,
                    len: 0
                }
            ]),
            Err(ResolveError::Invalid(_))
        ));
        assert!(matches!(
            descriptor_table(&resolver, 0x100, 0, 0, DescriptorKind::Srv, &[]),
            Err(ResolveError::Invalid(_))
        ));
        assert_eq!(resolver.live(), 0, "a refusal pins nothing");
    }

    #[test]
    fn unmapped_ranges_are_explicit_errors() {
        let resolver = FakeResolver::new();
        // One page past the allocation.
        let outside = resolver.page_address(resolver.pages);
        assert_eq!(
            root_buffer_view(&resolver, 0, outside, 1).unwrap_err(),
            ResolveError::Unmapped {
                address: outside,
                len: 1
            }
        );
        // A range that starts inside but ends outside the last page.
        let late = resolver.page_address(resolver.pages - 1) + PAGE - 8;
        assert_eq!(
            root_buffer_view(&resolver, 0, late, 16).unwrap_err(),
            ResolveError::Unmapped {
                address: late,
                len: 16
            }
        );
        assert_eq!(resolver.live(), 0);
    }

    #[test]
    fn unsupported_kinds_and_oversized_blocks_are_explicit_errors() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);

        assert!(matches!(
            descriptor_table(
                &resolver,
                0x100,
                0,
                0,
                DescriptorKind::Sampler,
                &[GuestBinding {
                    address: page,
                    len: 16
                }]
            ),
            Err(ResolveError::Unsupported(_))
        ));

        let too_many: Vec<GuestBinding> = (0..=MAX_DESCRIPTOR_BINDINGS_V3)
            .map(|_| GuestBinding {
                address: page,
                len: 16,
            })
            .collect();
        assert!(matches!(
            descriptor_table(&resolver, 0x100, 0, 0, DescriptorKind::Srv, &too_many),
            Err(ResolveError::Unsupported(_))
        ));

        assert!(matches!(
            root_constants(0, &[]),
            Err(ResolveError::Invalid(_))
        ));
        assert!(matches!(
            root_constants(0, &vec![0u8; MAX_ROOT_CONSTANT_BYTES_V3 + 1]),
            Err(ResolveError::Unsupported(_))
        ));
        let constants = root_constants_words(4, &[0x1122_3344, 0]).expect("root constants");
        assert_eq!(constants.slot, 4);
        assert_eq!(constants.bytes, [0x44, 0x33, 0x22, 0x11, 0, 0, 0, 0]);
        assert_eq!(resolver.live(), 0);
    }

    /// The packed-block table is read from the console program's own root
    /// layout: a constants parameter's first user-data dword and its `sgprs`.
    #[test]
    fn a_constants_layout_names_each_slots_user_data_range() {
        use victory_shader::native::{
            ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo,
        };

        let param = |root, user_data, sgprs, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let program = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                param(RootType::Constants, 0, 4, 0),
                param(RootType::Table, 4, 1, 1),
                param(RootType::Constants, 5, 2, 2),
            ],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1,
                threads: [1, 1, 1],
            }),
            code: Vec::new(),
        };
        assert_eq!(
            constants_layout(&[program]),
            vec![ConstantsSlot::new(0, 0, 4), ConstantsSlot::new(2, 5, 2)],
            "the table range consumes user data but is not a constants slot"
        );
    }

    /// A root table whose only constants parameter is title slot 1 with a
    /// non-zero first user-data dword yields exactly that slot, at that base:
    /// the title's root-parameter index is the slot, never the dword.
    #[test]
    fn a_slot_one_constants_parameter_keeps_its_user_data_base() {
        use victory_shader::native::{
            ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo,
        };

        let program = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 4,
                slot: 1,
            }],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 7 << 1,
                threads: [1, 1, 1],
            }),
            code: Vec::new(),
        };
        let layout = constants_layout(&[program]);
        assert_eq!(
            layout,
            vec![ConstantsSlot::new(1, 4, 2)],
            "title slot 1 reads user-data dwords 4..6"
        );
        assert!(!layout.is_empty(), "the layout is not empty");
        assert_eq!(layout[0].end(), Some(6));
    }

    #[test]
    fn a_failed_later_descriptor_rolls_back_the_earlier_pins() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let outside = resolver.page_address(resolver.pages);
        let descriptors = [
            GuestBinding {
                address: page,
                len: 16,
            },
            GuestBinding {
                address: outside,
                len: 16,
            },
        ];
        assert!(matches!(
            descriptor_table(&resolver, 0x100, 0, 0, DescriptorKind::Uav, &descriptors),
            Err(ResolveError::Unmapped { .. })
        ));
        assert_eq!(resolver.live(), 0, "the first entry's pin was released");
        assert_eq!(resolver.retires.load(Ordering::Relaxed), 1);
    }

    /// Cycle 60: an unbounded console buffer descriptor (the decoded V#'s
    /// `NUM_RECORDS × STRIDE` saturated at the 4 GiB wire cap) whose base is
    /// inside a registered allocation binds the allocation's remaining bytes
    /// instead of refusing the table as `no shared xmem range for
    /// <addr>+4294967296`; a base outside every allocation still refuses with
    /// the full requested pair, and a root view stays exact.
    #[test]
    fn an_unbounded_descriptor_binds_its_allocations_remaining_bytes() {
        fn v_sharp(address: u64, stride: u64, records: u64) -> [u32; 8] {
            let mut words = [0u32; 8];
            words[0] = address as u32;
            words[1] = ((address >> 32) as u32 & 0xFFFF) | ((stride as u32) & 0x3FFF) << 16;
            words[2] = records as u32;
            words
        }
        let resolver = FakeResolver::new();
        let base = resolver.page_address(1) + 0x40;
        let DescriptorSlot::Live(kind, unbounded) =
            rdna2_view_descriptor_slot(&v_sharp(base, 4, u64::from(u32::MAX)))
        else {
            panic!("an unbounded V# decodes live");
        };
        assert_eq!(unbounded.len, MAX_RESOURCE_LEN, "the decode saturates at the cap");
        assert_eq!(
            resolver.resolve(base, unbounded.len).unwrap_err().to_string(),
            format!("no shared xmem range for {base:#x}+4294967296"),
            "the full claim is the boot's refusal pair"
        );

        let before = clamped_descriptor_count();
        let resolved = descriptor_table_typed(
            &resolver,
            0xbeef_0000,
            1,
            0,
            kind,
            &[DescriptorEntry::Buffer(GuestBinding {
                address: resolver.page_address(0) + 0x10,
                len: 0x20,
            }), DescriptorEntry::Buffer(unbounded)],
        )
        .expect("an unbounded descriptor inside an allocation resolves");
        assert!(clamped_descriptor_count() > before, "the clamp is counted");
        let (table, tokens) = resolved.into_parts();
        assert_eq!(tokens.len(), 2, "both entries are pinned");
        let DescriptorTableEntryV3::Buffer(bounded) = table.bindings[0] else {
            panic!("a buffer entry");
        };
        assert_eq!((bounded.offset, bounded.length), (0x10, 0x20), "a bounded entry is untouched");
        let DescriptorTableEntryV3::Buffer(clamped) = table.bindings[1] else {
            panic!("a buffer entry");
        };
        assert_eq!(clamped.allocation_id, resolver.allocation_id);
        assert_eq!(clamped.offset, PAGE + 0x40, "the exact in-allocation offset");
        assert_eq!(
            clamped.length,
            resolver.pages * PAGE - (PAGE + 0x40),
            "exactly the allocation's remaining bytes"
        );
        retire_all(&resolver, &tokens);
        assert_eq!(resolver.live(), 0);

        // An unbacked base refuses with the full pair, never a fabricated range.
        let outside = resolver.page_address(resolver.pages) + 0x40;
        assert_eq!(
            descriptor_table_typed(
                &resolver,
                0xbeef_0000,
                1,
                0,
                kind,
                &[DescriptorEntry::Buffer(GuestBinding {
                    address: outside,
                    len: MAX_RESOURCE_LEN,
                })],
            )
            .unwrap_err(),
            ResolveError::Unmapped {
                address: outside,
                len: MAX_RESOURCE_LEN
            }
        );
        // A root view is an access, not a bounds claim: no clamp.
        assert!(matches!(
            root_buffer_view(&resolver, 0, base, PAGE * 8),
            Err(ResolveError::Unmapped { .. })
        ));
        assert_eq!(resolver.live(), 0);
    }

    #[test]
    fn stale_generations_are_explicit_errors() {
        let mut resolver = FakeResolver::new();
        resolver.generation = 0;
        let page = resolver.page_address(0);
        assert_eq!(
            root_buffer_view(&resolver, 0, page, 16).unwrap_err(),
            ResolveError::Invalid("the range's generation is zero")
        );
        assert_eq!(resolver.live(), 0);
    }

    #[test]
    fn retire_is_single_use_and_double_retire_is_refused() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let token = resolver
            .retain(&resolver.resolve(page, 16).expect("a range"))
            .expect("retain");
        resolver.retire(token).expect("the first retirement");
        assert!(matches!(
            resolver.retire(token),
            Err(ResolveError::Retire(_))
        ));
        assert_eq!(resolver.live(), 0);
        assert_eq!(resolver.retires.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_installed_resolver_is_process_wide() {
        // Tests run with `--test-threads=1`, and this guard keeps a parallel
        // run from replacing another test's resolver.
        static LOCK: Mutex<()> = Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_resolver();
        assert!(resolver().is_none());
        set_resolver(FakeResolver::new());
        let installed = resolver().expect("the installed resolver");
        let page = 0x1_0000_0000;
        assert!(installed.resolve(page, 16).is_ok());
        let replaced = clear_resolver().expect("the installed resolver");
        assert!(Arc::ptr_eq(&replaced, &installed));
        assert!(resolver().is_none());
    }

    /// A synthetic guest descriptor heap: entry `i` lives at
    /// `TABLE_BASE + i * VIEW_DESCRIPTOR_INCREMENT`.
    const TABLE_BASE: u64 = 0x2000_0000;

    fn binding_for(index: usize) -> GuestBinding {
        GuestBinding {
            address: 0x1_0000 + index as u64 * 0x100,
            len: 16,
        }
    }

    fn entry_for(index: usize) -> DescriptorEntry {
        DescriptorEntry::Buffer(binding_for(index))
    }

    /// Enumerates a heap whose first `kinds.len()` slots are `kinds[i]` and
    /// whose following slot is empty unless `unresolvable` names it.
    fn enumerate_heap(
        kinds: &[Option<DescriptorKind>],
        unresolvable: Option<(usize, &'static str)>,
    ) -> Result<DescriptorTableRun, TableRunError> {
        let slots: Vec<DescriptorSlot> = kinds
            .iter()
            .enumerate()
            .map(|(index, kind)| match kind {
                Some(kind) => DescriptorSlot::Live(*kind, binding_for(index)),
                None => DescriptorSlot::Empty,
            })
            .collect();
        enumerate_descriptor_table(TABLE_BASE, |handle| {
            let index = ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize;
            if let Some((at, why)) = unresolvable
                && at == index
            {
                return DescriptorSlot::Unresolvable(why);
            }
            slots.get(index).copied().unwrap_or(DescriptorSlot::Empty)
        })
    }

    #[test]
    fn descriptor_runs_enumerate_one_two_four_and_thirty_two_entries() {
        for count in [1usize, 2, 4, MAX_DESCRIPTOR_BINDINGS_V3] {
            let mut kinds = vec![Some(DescriptorKind::Cbv); count];
            kinds.push(None);
            let run = enumerate_heap(&kinds, None).expect("a homogeneous table");
            assert_eq!(run.kind, DescriptorKind::Cbv, "run kind");
            assert_eq!(run.len(), count, "entry count");
            assert_eq!(run.boundary, TableRunBoundary::Empty, "table end");
            assert_eq!(run.entries[0], binding_for(0), "first entry");
            assert_eq!(
                run.entries[count - 1],
                binding_for(count - 1),
                "last entry keeps register order"
            );
            run.require_homogeneous().expect("no kind change");
        }
    }

    #[test]
    fn a_thirty_third_same_kind_entry_is_refused_not_truncated() {
        let kinds = vec![Some(DescriptorKind::Srv); MAX_DESCRIPTOR_BINDINGS_V3 + 1];
        assert_eq!(
            enumerate_heap(&kinds, None),
            Err(TableRunError::OverCap {
                count: MAX_DESCRIPTOR_BINDINGS_V3 + 1
            })
        );
        // The message names the cap instead of silently dropping entry 33.
        let message = TableRunError::OverCap { count: 33 }.to_string();
        assert!(message.contains("33"), "{message}");
    }

    #[test]
    fn an_empty_second_slot_leaves_a_one_entry_run() {
        let run = enumerate_heap(&[Some(DescriptorKind::Srv), None], None)
            .expect("a one-entry table followed by an empty slot");
        assert_eq!(run.len(), 1);
        assert_eq!(run.entries[0], binding_for(0));
        assert_eq!(run.boundary, TableRunBoundary::Empty);
    }

    #[test]
    fn a_kind_change_stops_the_run_and_a_mixed_run_is_refused() {
        let run = enumerate_heap(
            &[
                Some(DescriptorKind::Cbv),
                Some(DescriptorKind::Cbv),
                Some(DescriptorKind::Srv),
                Some(DescriptorKind::Srv),
            ],
            None,
        )
        .expect("the homogeneous prefix");
        assert_eq!(run.kind, DescriptorKind::Cbv);
        assert_eq!(run.len(), 2, "the next root parameter's table is not consumed");
        assert_eq!(
            run.boundary,
            TableRunBoundary::KindChange {
                kind: DescriptorKind::Srv
            }
        );
        let error = run
            .require_homogeneous()
            .expect_err("a single mixed range cannot be carried by one v3 table");
        assert_eq!(
            error,
            TableRunError::MixedKind {
                run_kind: DescriptorKind::Cbv,
                next_kind: DescriptorKind::Srv,
            }
        );
        let message = error.to_string();
        assert!(message.contains("own root descriptor table"), "{message}");
    }

    #[test]
    fn an_unresolvable_slot_stops_the_run() {
        let run = enumerate_heap(
            &[
                Some(DescriptorKind::Uav),
                Some(DescriptorKind::Uav),
                Some(DescriptorKind::Uav),
            ],
            Some((2, "a texture descriptor cannot be carried by a buffer table")),
        )
        .expect("the resolvable prefix");
        assert_eq!(run.len(), 2);
        assert_eq!(
            run.boundary,
            TableRunBoundary::Unresolvable(
                "a texture descriptor cannot be carried by a buffer table"
            )
        );
        run.require_homogeneous()
            .expect("an unresolvable end is not a kind change");
    }

    #[test]
    fn a_zero_handle_or_empty_first_slot_is_refused() {
        assert_eq!(
            enumerate_descriptor_table(0, |_| DescriptorSlot::Empty),
            Err(TableRunError::HandleZero)
        );
        assert_eq!(
            enumerate_descriptor_table(TABLE_BASE, |_| DescriptorSlot::Empty),
            Err(TableRunError::Empty)
        );
        assert_eq!(
            enumerate_descriptor_table(TABLE_BASE, |_| {
                DescriptorSlot::Unresolvable("a sampler descriptor has no host equivalent")
            }),
            Err(TableRunError::Unsupported(
                "a sampler descriptor has no host equivalent"
            ))
        );
    }

    /// A null descriptor (`Create*View` with a null resource) reads as
    /// [`DescriptorSlot::Empty`] from `crate::descriptor::view`, exactly like
    /// an unwritten slot, so the run ends there. The live prefix binds and the
    /// dispatch records it.
    #[test]
    fn a_null_slot_ends_the_run_and_the_prefix_binds_and_dispatches() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let run = enumerate_descriptor_table_typed(TABLE_BASE, |handle| {
            match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Live(
                    DescriptorKind::Uav,
                    GuestBinding {
                        address: page,
                        len: 0x40,
                    },
                ),
                1 => DescriptorSlot::Live(
                    DescriptorKind::Uav,
                    GuestBinding {
                        address: page + 0x80,
                        len: 0x40,
                    },
                ),
                // The NULL descriptor (and everything the guest left empty).
                _ => DescriptorSlot::Empty,
            }
        })
        .expect("a table that ends at a null slot");
        assert_eq!(run.kind, DescriptorKind::Uav);
        assert_eq!(run.len(), 2, "no live descriptor is dropped");
        assert_eq!(run.boundary, TableRunBoundary::Empty);

        let resolved = descriptor_table_typed(&resolver, TABLE_BASE, 1, 0, run.kind, &run.entries)
            .expect("the live prefix resolves");
        let (table, tokens) = resolved.into_parts();
        assert_eq!(table.bindings.len(), 2);

        let mut producer =
            crate::native_metal::producer::MetalProducer::new(9, 1).expect("producer");
        producer
            .set_compute_pipeline(0xb00)
            .expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([64, 1, 1])
            .expect("threadgroup size");
        producer
            .set_compute_descriptor_table(table)
            .expect("the table binds");
        producer.dispatch(1, 1, 1).expect("dispatch");
        let submission = producer.flush().expect("flush");
        let recorded = submission
            .commands
            .iter()
            .find_map(|command| match command {
                victory_metal::wire_v3::CommandV3::SetDescriptorTable(table) => Some(table.clone()),
                _ => None,
            })
            .expect("the table command");
        assert_eq!(
            recorded.bindings.len(),
            2,
            "the bound table is the enumerated live prefix"
        );
        assert!(
            submission
                .commands
                .iter()
                .any(|command| matches!(
                    command,
                    victory_metal::wire_v3::CommandV3::Dispatch3d(_)
                )),
            "the dispatch follows the bound table"
        );
        retire_all(&resolver, &tokens);
    }

    /// A slot the backend cannot express refuses the typed table as a whole
    /// and names its index, instead of binding the entries before it.
    #[test]
    fn an_unrepresentable_typed_slot_refuses_the_table_with_its_index() {
        const SHAPE: &str = "a descriptor names neither a buffer nor a texture";
        let error = enumerate_descriptor_table_typed(TABLE_BASE, |handle| {
            match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Live(DescriptorKind::Srv, binding_for(0)),
                1 => DescriptorSlot::Live(DescriptorKind::Srv, binding_for(1)),
                2 => DescriptorSlot::Unresolvable(SHAPE),
                _ => DescriptorSlot::Empty,
            }
        })
        .expect_err("a malformed later slot refuses the table");
        assert_eq!(
            error,
            TableRunError::UnsupportedAt { index: 2, why: SHAPE }
        );
        let message = error.to_string();
        assert!(message.contains("slot 2"), "{message}");
        assert!(message.contains(SHAPE), "{message}");

        // A malformed first slot names index 0 too.
        let first = enumerate_descriptor_table_typed(TABLE_BASE, |_| {
            DescriptorSlot::Unresolvable("a console sampler descriptor has no D3D12-to-Metal mapping")
        })
        .expect_err("a malformed first slot refuses the table");
        assert_eq!(
            first,
            TableRunError::UnsupportedAt {
                index: 0,
                why: "a console sampler descriptor has no D3D12-to-Metal mapping",
            }
        );
        assert!(first.to_string().contains("slot 0"), "{first}");
    }

    #[test]
    fn a_sampler_table_enumerates_registered_sampler_handles() {
        const HANDLE: u64 = 0x5300_0000_0000_0042;
        let run = enumerate_descriptor_table_typed(TABLE_BASE, |handle| {
            if handle == TABLE_BASE {
                DescriptorSlot::Sampler(HANDLE)
            } else {
                DescriptorSlot::Empty
            }
        })
        .expect("a one-entry sampler table");
        assert_eq!(run.kind, DescriptorKind::Sampler);
        assert_eq!(run.len(), 1);
        assert_eq!(run.entries[0], DescriptorEntry::Sampler(HANDLE));
        assert_eq!(run.boundary, TableRunBoundary::Empty);
        assert_eq!(
            descriptor_increment(DescriptorKind::Sampler),
            SAMPLER_DESCRIPTOR_INCREMENT,
            "the sampler run advances at the sampler increment"
        );
        // The buffer-only enumerator still refuses a sampler slot.
        assert!(matches!(
            enumerate_descriptor_table(TABLE_BASE, |_| DescriptorSlot::Sampler(HANDLE)),
            Err(TableRunError::Unsupported(_))
        ));
    }

    /// A reflected `SRV`/texture descriptor array is a view field: it is never
    /// classified `Sampler`, and its entries advance at the view increment.
    ///
    /// This is the measured shape of the fragment field the adoption path
    /// binds: a 24-byte converted element per descriptor, read in guest memory
    /// 32 bytes apart. Reading it at the 16-byte sampler increment would take
    /// the second descriptor's bytes as a sampler, which is the type confusion
    /// the classification exists to prevent.
    #[test]
    fn a_texture_array_field_is_never_classified_sampler() {
        const FIRST: u64 = 0x3000;
        const SECOND: u64 = 0x3001;
        let run = enumerate_descriptor_table_typed_with(
            Some(DescriptorKind::Srv),
            TABLE_BASE,
            |handle| match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Texture(DescriptorKind::Srv, FIRST),
                1 => DescriptorSlot::Texture(DescriptorKind::Srv, SECOND),
                _ => DescriptorSlot::Empty,
            },
        )
        .expect("a two-entry texture array");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert_eq!(run.field, TableFieldKind::View(DescriptorKind::Srv));
        assert_eq!(
            run.field.increment(),
            Some(VIEW_DESCRIPTOR_INCREMENT),
            "a view field advances at the view increment"
        );
        assert_ne!(
            run.field.increment(),
            Some(SAMPLER_DESCRIPTOR_INCREMENT),
            "a view field never advances at the sampler increment"
        );
        assert_eq!(
            run.entries,
            vec![
                DescriptorEntry::Texture(FIRST),
                DescriptorEntry::Texture(SECOND),
            ],
            "both entries are read at the view increment, not half of it"
        );
        assert_eq!(run.boundary, TableRunBoundary::Empty);
        run.require_unambiguous().expect("a view field is classified");

        // The classification itself: a declared `Sampler` over view
        // descriptors is the ambiguity, never a sampler field.
        assert_eq!(
            classify_table_field(
                Some(DescriptorKind::Sampler),
                DescriptorSlot::Texture(DescriptorKind::Srv, FIRST)
            ),
            TableFieldKind::Ambiguous {
                declared: "Sampler",
                evidence: "view",
            }
        );
        // A plain reflection `Table` (no declared kind) takes the descriptors'
        // class, not a default.
        assert_eq!(
            classify_table_field(None, DescriptorSlot::Live(DescriptorKind::Srv, binding_for(0))),
            TableFieldKind::View(DescriptorKind::Srv)
        );
    }

    /// A genuine sampler table advances at the sampler increment, and a buffer
    /// field is never classified `Sampler` either.
    #[test]
    fn a_genuine_sampler_table_advances_at_the_sampler_increment() {
        const HANDLES: [u64; 3] = [
            0x5300_0000_0000_0001,
            0x5300_0000_0000_0002,
            0x5300_0000_0000_0003,
        ];
        let run = enumerate_descriptor_table_typed_with(
            Some(DescriptorKind::Sampler),
            TABLE_BASE,
            |handle| match ((handle - TABLE_BASE) / SAMPLER_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Sampler(HANDLES[0]),
                1 => DescriptorSlot::Sampler(HANDLES[1]),
                2 => DescriptorSlot::Sampler(HANDLES[2]),
                _ => DescriptorSlot::Empty,
            },
        )
        .expect("a three-entry sampler table");
        assert_eq!(run.kind, DescriptorKind::Sampler);
        assert_eq!(run.field, TableFieldKind::Sampler);
        assert_eq!(run.field.increment(), Some(SAMPLER_DESCRIPTOR_INCREMENT));
        assert_eq!(
            run.entries,
            vec![
                DescriptorEntry::Sampler(HANDLES[0]),
                DescriptorEntry::Sampler(HANDLES[1]),
                DescriptorEntry::Sampler(HANDLES[2]),
            ],
            "every sampler is read at the 16-byte increment"
        );
        run.require_unambiguous()
            .expect("a sampler field is classified");
        // The evidence-only path keeps the same answer with no declaration.
        assert_eq!(
            classify_table_field(None, DescriptorSlot::Sampler(HANDLES[0])),
            TableFieldKind::Sampler
        );
        // A buffer field is a view, never a sampler.
        assert_eq!(
            classify_table_field(None, DescriptorSlot::Live(DescriptorKind::Srv, binding_for(0))),
            TableFieldKind::View(DescriptorKind::Srv)
        );
    }

    /// The ambiguous field publishes its fixed word and refuses the typed path
    /// instead of stepping it at either increment.
    #[test]
    fn the_ambiguous_field_publishes_its_word_and_refuses_the_typed_path() {
        let error = enumerate_descriptor_table_typed_with(
            Some(DescriptorKind::Sampler),
            TABLE_BASE,
            |handle| match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3000),
                1 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3001),
                _ => DescriptorSlot::Empty,
            },
        )
        .expect_err("a sampler declaration over view descriptors is ambiguous");
        assert_eq!(
            error,
            TableRunError::KindAmbiguous {
                declared: "Sampler",
                evidence: "view",
            },
            "the field is refused, not anchored at the sampler increment"
        );
        let message = error.to_string();
        assert!(message.contains(KIND_AMBIGUOUS), "{message}");
        assert!(message.contains("Sampler") && message.contains("view"), "{message}");

        // The declared kind is a `Sampler` field's own word, so the reverse
        // ambiguity (a view declaration over sampler descriptors) is named too.
        assert_eq!(
            classify_table_field(
                Some(DescriptorKind::Srv),
                DescriptorSlot::Sampler(0x5300_0000_0000_0001)
            ),
            TableFieldKind::Ambiguous {
                declared: "Srv",
                evidence: "sampler",
            }
        );

        // From an active heap the run publishes the same fixed word, keeps the
        // declared kind and refuses the typed path; the entries are placed by
        // the heap's stride, so a caller that knows each shape may still bind
        // them.
        let heap = DescriptorHeapRefV3 {
            allocation_id: 11,
            generation: 1,
            offset: 0,
            gpu_base: 0x4000,
            stride: 32,
            count: 4,
            active: true,
        };
        let run = enumerate_descriptor_table_in_heap_with(
            0x4000,
            &heap,
            false,
            Some(DescriptorKind::Sampler),
            Some(2),
            |handle| match ((handle - heap.gpu_base) / 32) as usize {
                0 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3000),
                1 => DescriptorSlot::Live(DescriptorKind::Srv, binding_for(1)),
                _ => DescriptorSlot::Empty,
            },
        )
        .expect("the heap run enumerates by heap stride");
        assert_eq!(run.field.name(), KIND_AMBIGUOUS);
        assert_eq!(
            run.kind,
            DescriptorKind::Srv,
            "the run keeps the kind its own entries carry; the field word names the conflict"
        );
        assert_eq!(run.entries.len(), 2, "the entries keep their heap slots");
        assert_eq!(
            run.require_unambiguous(),
            Err(TableRunError::KindAmbiguous {
                declared: "Sampler",
                evidence: "view",
            })
        );

        // The typed encoder refuses the shapes the declared kind cannot carry,
        // so an ambiguous field can never be recorded as a sampler table.
        let resolver = FakeResolver::new();
        assert!(matches!(
            descriptor_table_typed(
                &resolver,
                0x500,
                0,
                0,
                DescriptorKind::Sampler,
                &[
                    DescriptorEntry::Texture(0x3000),
                    DescriptorEntry::Buffer(GuestBinding {
                        address: resolver.page_address(0),
                        len: 16,
                    }),
                ]
            ),
            Err(ResolveError::Unsupported(_))
        ));
    }

    /// An all-null field takes the declared kind when there is one; only a
    /// field with no declaration and no descriptor falls back to the heap it
    /// was bound in, and the `NoDescriptor` word says so.
    #[test]
    fn an_all_null_field_takes_its_declared_kind_not_the_heaps() {
        let sampler_heap = DescriptorHeapRefV3 {
            allocation_id: 12,
            generation: 1,
            offset: 0,
            gpu_base: 0x6000,
            stride: 16,
            count: 4,
            active: true,
        };
        let declared = enumerate_descriptor_table_in_heap_with(
            0x6000,
            &sampler_heap,
            true,
            Some(DescriptorKind::Srv),
            Some(2),
            |_| DescriptorSlot::Empty,
        )
        .expect("an all-null field with a declared kind");
        assert_eq!(
            declared.kind,
            DescriptorKind::Srv,
            "the declaration wins over the heap's kind"
        );
        assert_eq!(declared.field, TableFieldKind::NoDescriptor);
        assert_eq!(declared.field.name(), NO_LIVE_DESCRIPTOR);
        assert_eq!(declared.outcome, TableRunOutcome::AllNull);

        // With no declaration the heap the handle was bound in is the only
        // evidence there is, and that is exactly what the field word reports.
        let heap_kind =
            enumerate_descriptor_table_in_heap(0x6000, &sampler_heap, true, Some(2), |_| {
                DescriptorSlot::Empty
            })
            .expect("an all-null field in a sampler heap");
        assert_eq!(heap_kind.kind, DescriptorKind::Sampler);
        assert_eq!(heap_kind.field, TableFieldKind::NoDescriptor);

        // A leading null run in a view field still anchors on the view
        // increment and is named, not slid down.
        let run = enumerate_descriptor_table_typed_with(
            Some(DescriptorKind::Srv),
            TABLE_BASE,
            |handle| match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Empty,
                1 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3000),
                _ => DescriptorSlot::Empty,
            },
        )
        .expect("one leading null descriptor");
        assert_eq!(run.field, TableFieldKind::View(DescriptorKind::Srv));
        assert_eq!(run.entries, vec![DescriptorEntry::Texture(0x3000)]);
        assert_eq!(run.outcome, TableRunOutcome::NullLeading { nulls: 1 });
    }

    #[test]
    fn an_entry_shape_the_kind_cannot_represent_is_refused() {
        // A buffer entry in a sampler table.
        assert!(matches!(
            enumerate_descriptor_table_typed(TABLE_BASE, |_| {
                DescriptorSlot::Live(DescriptorKind::Sampler, binding_for(0))
            }),
            Err(TableRunError::Unsupported(_))
        ));
        // A texture entry in a sampler table.
        assert!(matches!(
            enumerate_descriptor_table_typed(TABLE_BASE, |_| {
                DescriptorSlot::Texture(DescriptorKind::Sampler, 0x3000)
            }),
            Err(TableRunError::Unsupported(_))
        ));
        // A texture entry in a constant-buffer table.
        assert!(matches!(
            enumerate_descriptor_table_typed(TABLE_BASE, |_| {
                DescriptorSlot::Texture(DescriptorKind::Cbv, 0x3000)
            }),
            Err(TableRunError::Unsupported(_))
        ));
        // A buffer after a texture in one SRV range is kept, so the typed
        // encoder carries the mixed table in guest order instead of binding a
        // prefix.
        let run = enumerate_descriptor_table_typed(TABLE_BASE, |handle| {
            match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3000),
                1 => DescriptorSlot::Live(DescriptorKind::Srv, binding_for(1)),
                _ => DescriptorSlot::Empty,
            }
        })
        .expect("the mixed run enumerates");
        assert_eq!(run.entries.len(), 2);
        assert_eq!(run.entries[0], DescriptorEntry::Texture(0x3000));
        assert_eq!(run.entries[1], entry_for(1));
    }

    #[test]
    fn typed_runs_enumerate_two_texture_entries_in_register_order() {
        let run = enumerate_descriptor_table_typed(TABLE_BASE, |handle| {
            match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                0 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3000),
                1 => DescriptorSlot::Texture(DescriptorKind::Srv, 0x3001),
                _ => DescriptorSlot::Empty,
            }
        })
        .expect("a two-entry texture range");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert_eq!(
            run.entries,
            vec![
                DescriptorEntry::Texture(0x3000),
                DescriptorEntry::Texture(0x3001),
            ]
        );
        assert_eq!(run.boundary, TableRunBoundary::Empty);
    }

    #[test]
    fn typed_texture_and_sampler_tables_keep_their_entry_shape() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);

        let textures = descriptor_table_typed(
            &resolver,
            0x100,
            1,
            0,
            DescriptorKind::Srv,
            &[
                DescriptorEntry::Texture(0x3000),
                DescriptorEntry::Texture(0x3001),
            ],
        )
        .expect("a two-entry texture table");
        let (texture_table, texture_tokens) = textures.into_parts();
        assert_eq!(texture_table.kind, DescriptorKind::Srv);
        assert_eq!(
            texture_table.bindings,
            vec![
                DescriptorTableEntryV3::Texture(0x3000),
                DescriptorTableEntryV3::Texture(0x3001),
            ]
        );
        assert!(
            texture_table.bindings[0].as_buffer().is_none(),
            "a texture handle is not a buffer range"
        );
        assert_eq!(texture_table.bindings[0].resource_handle(), Some(0x3000));
        assert!(texture_tokens.is_empty(), "a texture entry pins no range");

        let samplers = descriptor_table_typed(
            &resolver,
            0x200,
            2,
            1,
            DescriptorKind::Sampler,
            &[DescriptorEntry::Sampler(0x5300_0000_0000_0042)],
        )
        .expect("a one-entry sampler table");
        let (sampler_table, sampler_tokens) = samplers.into_parts();
        assert_eq!(sampler_table.kind, DescriptorKind::Sampler);
        assert_eq!(
            sampler_table.bindings,
            vec![DescriptorTableEntryV3::Sampler(0x5300_0000_0000_0042)]
        );
        assert_eq!(
            sampler_table.bindings[0].resource_handle(),
            Some(0x5300_0000_0000_0042)
        );
        assert!(sampler_tokens.is_empty());

        // A buffer entry in a sampler table and vice versa are refused.
        let buffer = DescriptorEntry::Buffer(GuestBinding {
            address: page,
            len: 16,
        });
        assert!(matches!(
            descriptor_table_typed(
                &resolver,
                0x300,
                0,
                0,
                DescriptorKind::Sampler,
                &[buffer]
            ),
            Err(ResolveError::Unsupported(_))
        ));
        assert!(matches!(
            descriptor_table_typed(
                &resolver,
                0x301,
                0,
                0,
                DescriptorKind::Cbv,
                &[DescriptorEntry::Texture(0x3000)]
            ),
            Err(ResolveError::Unsupported(_))
        ));
        // A sampler entry in a view table stays fatal: no root parameter can
        // carry a sampler beside views.
        assert!(matches!(
            descriptor_table_typed(
                &resolver,
                0x304,
                0,
                0,
                DescriptorKind::Srv,
                &[DescriptorEntry::Sampler(0x5300_0000_0000_0042)]
            ),
            Err(ResolveError::Unsupported(_))
        ));
        // A mixed buffer/texture table is legal now: the wire tags each entry,
        // so both shapes are kept in guest order and only the buffer pins.
        let mixed = descriptor_table_typed(
            &resolver,
            0x302,
            3,
            7,
            DescriptorKind::Srv,
            &[buffer, DescriptorEntry::Texture(0x3000)],
        )
        .expect("a mixed buffer/texture table");
        let (mixed_table, mixed_tokens) = mixed.into_parts();
        assert_eq!((mixed_table.set, mixed_table.base_register), (3, 7));
        assert_eq!(mixed_table.kind, DescriptorKind::Srv);
        assert_eq!(
            mixed_table.bindings,
            vec![
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: 7,
                    generation: 1,
                    offset: 0,
                    length: 16,
                }),
                DescriptorTableEntryV3::Texture(0x3000),
            ],
            "the mixed table keeps the guest's order and kinds"
        );
        assert_eq!(mixed_tokens.len(), 1, "only the buffer entry pins a range");
        assert_eq!(resolver.live(), 1);
        retire_all(&resolver, &mixed_tokens);
        assert_eq!(resolver.live(), 0, "the mixed table's pin was released");
        // A zero registered handle is refused before any submission.
        assert!(matches!(
            descriptor_table_typed(
                &resolver,
                0x303,
                0,
                0,
                DescriptorKind::Srv,
                &[DescriptorEntry::Texture(0)]
            ),
            Err(ResolveError::Invalid(_))
        ));
        assert_eq!(resolver.live(), 0, "no refusal pinned a range");
    }

    #[test]
    fn unregistered_resource_handles_are_a_typed_error() {
        let table = DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![
                DescriptorTableEntryV3::Texture(0x3000),
                DescriptorTableEntryV3::Texture(0x3001),
            ],
        };
        assert_eq!(
            require_registered_handles(&table, |_| false, |_| false),
            Err(HandleError::UnregisteredTexture(0x3000))
        );
        assert!(require_registered_handles(&table, |handle| handle == 0x3000, |_| false)
            .is_err());

        let sampler = DescriptorTableV3 {
            set: 1,
            base_register: 0,
            kind: DescriptorKind::Sampler,
            bindings: vec![DescriptorTableEntryV3::Sampler(0x5300_0000_0000_0042)],
        };
        assert_eq!(
            require_registered_handles(&sampler, |_| false, |_| false),
            Err(HandleError::UnregisteredSampler(0x5300_0000_0000_0042))
        );
        require_registered_handles(&sampler, |_| false, |handle| {
            handle == 0x5300_0000_0000_0042
        })
        .expect("a registered sampler");
        let message = HandleError::UnregisteredSampler(1).to_string();
        assert!(message.contains("sampler"), "{message}");
    }

    #[test]
    fn the_enumeration_increments_match_the_guest_descriptor_heap() {
        // `descriptor.rs` owns the heap increments `[32, 16, 128, 128]`; the
        // enumeration must walk views at 32 and samplers at 16.
        assert_eq!(
            VIEW_DESCRIPTOR_INCREMENT,
            u64::from(crate::descriptor::increment_size(std::ptr::null(), 0))
        );
        assert_eq!(
            SAMPLER_DESCRIPTOR_INCREMENT,
            u64::from(crate::descriptor::increment_size(std::ptr::null(), 1))
        );
        assert_eq!(descriptor_increment(DescriptorKind::Cbv), 32);
        assert_eq!(descriptor_increment(DescriptorKind::Srv), 32);
        assert_eq!(descriptor_increment(DescriptorKind::Uav), 32);
        assert_eq!(descriptor_increment(DescriptorKind::Sampler), 16);
    }

    #[test]
    fn a_mixed_buffer_and_texture_table_round_trips_in_guest_order() {
        use victory_metal::wire_v3::{
            CommandV3, SubmissionV3, decode_submission_v3, encode_submission_v3,
        };

        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let entries = [
            DescriptorEntry::Buffer(GuestBinding {
                address: page + 0x40,
                len: 0x80,
            }),
            DescriptorEntry::Texture(0x3000),
            DescriptorEntry::Buffer(GuestBinding {
                address: page,
                len: 16,
            }),
            DescriptorEntry::Texture(0x3001),
        ];
        let resolved =
            descriptor_table_typed(&resolver, 0x200, 4, 2, DescriptorKind::Srv, &entries)
                .expect("a mixed buffer+texture table");
        let (table, tokens) = resolved.into_parts();
        assert_eq!((table.set, table.base_register), (4, 2));
        assert_eq!(table.kind, DescriptorKind::Srv);
        assert_eq!(
            table.bindings,
            vec![
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: 7,
                    generation: 1,
                    offset: 0x40,
                    length: 0x80,
                }),
                DescriptorTableEntryV3::Texture(0x3000),
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: 7,
                    generation: 1,
                    offset: 0,
                    length: 16,
                }),
                DescriptorTableEntryV3::Texture(0x3001),
            ],
            "no entry is split, reordered, truncated or padded"
        );
        assert_eq!(tokens.len(), 2, "one pin per buffer entry");
        assert_eq!(resolver.live(), 2);

        let submission = SubmissionV3 {
            sequence: 1,
            list: None,
            commands: vec![CommandV3::SetDescriptorTable(table)],
        };
        let frame = encode_submission_v3(&submission).expect("the mixed table encodes");
        assert_eq!(
            decode_submission_v3(&frame).expect("the mixed table decodes"),
            submission,
            "the wire round trip keeps every entry and its shape"
        );

        retire_all(&resolver, &tokens);
        assert_eq!(resolver.live(), 0);
    }

    #[test]
    fn a_mixed_table_retires_earlier_pins_when_a_later_entry_is_refused() {
        let resolver = FakeResolver::new();
        let page = resolver.page_address(0);
        let entries = [
            DescriptorEntry::Buffer(GuestBinding {
                address: page,
                len: 16,
            }),
            DescriptorEntry::Texture(0x3000),
            DescriptorEntry::Buffer(GuestBinding {
                address: page,
                len: 16,
            }),
            DescriptorEntry::Texture(0),
        ];
        assert_eq!(
            descriptor_table_typed(&resolver, 0x400, 0, 0, DescriptorKind::Uav, &entries),
            Err(ResolveError::Invalid(
                "a texture table entry's registered handle is zero"
            ))
        );
        assert_eq!(resolver.live(), 0, "both buffer pins were released");
        assert_eq!(resolver.retires.load(Ordering::Relaxed), 2);
    }

    // ------------------------------------------------------ root arguments

    #[test]
    fn a_root_argument_plan_round_trips_with_its_space() {
        let arguments = [
            RootArgument::constants(3, USER_DATA_SPACE as u16, 4, 2).expect("constants"),
            RootArgument::root_view(5, ROOT_CBV_SPACE as u16, 0x80),
            // The table's wire base register (0 and 1) is not its declaration
            // identity: every kind is declared at the title root-parameter
            // index.
            RootArgument::descriptor_table(
                7,
                ROOT_CBV_SPACE as u16,
                0,
                RootArgumentKind::DescriptorTable,
                3,
            ),
            RootArgument::descriptor_table(
                9,
                SAMPLER_SPACE as u16,
                1,
                RootArgumentKind::SamplerTable,
                2,
            ),
        ];
        assert_eq!(arguments[1].register, 5, "a view is declared at its title index");
        assert_eq!(arguments[2].register, 7, "a table is declared at its title index");
        assert_eq!(arguments[3].register, 9, "a sampler table is declared at its title index");
        let encoded = encode_root_arguments(&arguments).expect("the plan encodes");
        assert_eq!(&encoded[..4], b"VRAB");
        assert_eq!(encoded[4], ROOT_ARGUMENT_VERSION);
        assert_eq!(
            decode_root_arguments(&encoded).expect("the plan decodes"),
            arguments,
            "space, kind, register, offset and size all survive"
        );
    }

    /// The literal contract of requirement 3: two constants at the same title
    /// root parameter but different spaces do not collapse into one record.
    #[test]
    fn two_root_constants_with_the_same_slot_but_different_spaces_stay_distinct() {
        let first = RootArgument::constants(2, 0, 0, 1).expect("space 0 constants");
        let second = RootArgument::constants(2, 1, 0, 1).expect("space 1 constants");
        assert_ne!(first, second);
        let encoded = encode_root_arguments(&[first, second]).expect("the plan encodes");
        assert_eq!(
            decode_root_arguments(&encoded).expect("the plan decodes"),
            vec![first, second],
            "both records keep their own space"
        );
    }

    /// A reader that predates the space field decodes the legacy shape; here
    /// the same decoder reads a hand-built version 1 payload. The space comes
    /// from the kind, which is exactly where the legacy encoder meant it.
    #[test]
    fn a_legacy_plan_decodes_with_the_kinds_translated_space() {
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&ROOT_ARGUMENT_MAGIC);
        legacy.push(ROOT_ARGUMENT_VERSION_LEGACY);
        legacy.extend_from_slice(&2u16.to_le_bytes());
        // Constants at root parameter 0, register 0, offset 0, 8 bytes.
        legacy.extend_from_slice(&0u16.to_le_bytes());
        legacy.push(RootArgumentKind::Constants.code());
        legacy.extend_from_slice(&0u16.to_le_bytes());
        legacy.extend_from_slice(&0u32.to_le_bytes());
        legacy.extend_from_slice(&8u32.to_le_bytes());
        // A root view at root parameter 1, register 1, 64 bytes.
        legacy.extend_from_slice(&1u16.to_le_bytes());
        legacy.push(RootArgumentKind::RootView.code());
        legacy.extend_from_slice(&1u16.to_le_bytes());
        legacy.extend_from_slice(&0u32.to_le_bytes());
        legacy.extend_from_slice(&64u32.to_le_bytes());

        let decoded = decode_root_arguments(&legacy).expect("the legacy plan decodes");
        assert_eq!(decoded[0].space, USER_DATA_SPACE as u16);
        assert_eq!(decoded[1].space, ROOT_CBV_SPACE as u16);
        assert_eq!(decoded[0].size, 8);
        assert_eq!(decoded[1].size, 64);
    }

    /// A newer payload is refused by version, never mis-read as a legacy one
    /// (which would take the space bytes for the kind).
    #[test]
    fn an_unknown_plan_version_is_refused_before_any_record() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&ROOT_ARGUMENT_MAGIC);
        bytes.push(ROOT_ARGUMENT_VERSION + 1);
        bytes.extend_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            decode_root_arguments(&bytes),
            Err(RootArgumentError::UnsupportedVersion(
                ROOT_ARGUMENT_VERSION + 1
            ))
        );
    }

    #[test]
    fn unknown_spaces_and_samplers_outside_the_sampler_space_are_named() {
        let unknown = RootArgument {
            root_parameter: 0,
            space: MAX_ROOT_SPACE + 1,
            kind: RootArgumentKind::RootView,
            register: 0,
            offset: 0,
            size: 4,
        };
        assert_eq!(
            unknown.validate(),
            Err(RootArgumentError::UnknownSpace {
                space: MAX_ROOT_SPACE + 1
            })
        );
        let sampler = RootArgument::descriptor_table(
            1,
            ROOT_CBV_SPACE as u16,
            1,
            RootArgumentKind::SamplerTable,
            2,
        );
        assert_eq!(
            sampler.validate(),
            Err(RootArgumentError::SamplerNonSamplerSpace {
                space: ROOT_CBV_SPACE as u16
            })
        );
        assert_eq!(
            encode_root_arguments(&[sampler]),
            Err(RootArgumentError::SamplerNonSamplerSpace {
                space: ROOT_CBV_SPACE as u16
            })
        );
    }

    #[test]
    fn a_constants_write_past_the_declared_block_is_refused() {
        // A 4-dword block accepts dwords 0..=3 and refuses a write at dword 4.
        assert!(check_constant_block(0, USER_DATA_SPACE as u16, 0, 4, 4).is_ok());
        assert_eq!(
            check_constant_block(0, USER_DATA_SPACE as u16, 3, 2, 4),
            Err(RootArgumentError::ConstantsBeyondBlock {
                offset: 3,
                end: 20,
                block: 16
            })
        );
    }

    #[test]
    fn a_truncated_or_trailing_plan_is_refused() {
        let argument = RootArgument::constants(0, 0, 0, 1).expect("constants");
        let mut encoded = encode_root_arguments(&[argument]).expect("the plan encodes");
        encoded.pop();
        assert_eq!(
            decode_root_arguments(&encoded),
            Err(RootArgumentError::Truncated)
        );

        let mut trailing = encode_root_arguments(&[argument]).expect("the plan encodes");
        trailing.push(0);
        assert_eq!(
            decode_root_arguments(&trailing),
            Err(RootArgumentError::Invalid(
                "the plan has trailing bytes after its last record"
            ))
        );
    }

    /// ADR-064: descriptors built as raw RDNA 2 bytes in guest memory
    /// enumerate as texture and buffer entries from an active view heap,
    /// without the live-slot registry.
    #[test]
    fn active_view_heap_enumerates_raw_texture_and_buffer_descriptors() {
        const BASE: u64 = 0x1000_0000;
        let mut memory = vec![0u32; 4 * RDNA2_VIEW_DESCRIPTOR_WORDS];
        // Slot 0: a 2D image at 0x12_3456_7800 (type 9, 256x128, RGBA8).
        let texture_address: u64 = 0x12_3456_7800;
        let image = rdna2_image_words(texture_address, 9, 256, 128, 1, 1);
        memory[..8].copy_from_slice(&image);
        // Slot 1: a raw 16-byte-stride buffer of 64 records at 0x2000_0000.
        let buffer_address: u64 = 0x2000_0000;
        let buffer = rdna2_buffer_words(buffer_address, 16, 64);
        memory[8..12].copy_from_slice(&buffer);
        let heap = DescriptorHeapRefV3 {
            allocation_id: 7,
            generation: 1,
            offset: 0,
            gpu_base: memory.as_ptr() as u64,
            stride: 32,
            count: 4,
            active: true,
        };
        let heaps = DescriptorHeapsV3 {
            cbv_srv_uav: Some(heap),
            sampler: None,
        };
        let (found, samplers) =
            heap_for_handle(&heaps, heap.gpu_base + 32).expect("slot 1 is in the view heap");
        assert_eq!(found.allocation_id, 7);
        assert!(!samplers);
        let run = enumerate_descriptor_table_in_heap(
            heap.gpu_base,
            &found,
            false,
            Some(2),
            |handle| {
                let mut words = [0u32; 8];
                let index = ((handle - heap.gpu_base) / 32) as usize;
                // SAFETY: the synthetic guest heap holds four 32-byte slots.
                words.copy_from_slice(unsafe {
                    std::slice::from_raw_parts(memory.as_ptr().add(index * 8), 8)
                });
                rdna2_view_descriptor_slot(&words)
            },
        )
        .expect("the raw descriptors enumerate");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert_eq!(
            run.entries,
            vec![
                DescriptorEntry::Texture(texture_address),
                DescriptorEntry::Buffer(GuestBinding {
                    address: buffer_address,
                    len: 16 * 64,
                }),
            ]
        );
        assert_eq!(run.boundary, TableRunBoundary::HeapEnd);
    }

    /// ADR-064: a raw RDNA 2 sampler descriptor in an active sampler heap
    /// yields a registered sampler entry (not a buffer).
    #[test]
    fn active_sampler_heap_enumerates_a_raw_sampler_descriptor() {
        let mut memory = [0u32; RDNA2_SAMPLER_DESCRIPTOR_WORDS];
        // WRAP/WRAP/WRAP, no comparison, bilinear MAG and MIN.
        memory[0] = 0;
        memory[2] = 1 << 20 | 1 << 22;
        let heap = DescriptorHeapRefV3 {
            allocation_id: 9,
            generation: 1,
            offset: 0,
            gpu_base: memory.as_ptr() as u64,
            stride: 16,
            count: 1,
            active: true,
        };
        let heaps = DescriptorHeapsV3 {
            cbv_srv_uav: None,
            sampler: Some(heap),
        };
        let (found, samplers) =
            heap_for_handle(&heaps, heap.gpu_base).expect("slot 0 is in the sampler heap");
        assert!(samplers);
        let run = enumerate_descriptor_table_in_heap(
            heap.gpu_base,
            &found,
            true,
            Some(1),
            |_| rdna2_sampler_descriptor_slot(&memory),
        )
        .expect("the raw sampler enumerates");
        assert_eq!(run.kind, DescriptorKind::Sampler);
        match run.entries.as_slice() {
            [DescriptorEntry::Sampler(handle)] => assert_ne!(*handle, 0),
            other => panic!("expected one sampler entry, got {other:?}"),
        }
        assert_eq!(run.boundary, TableRunBoundary::HeapEnd);
    }

    /// ADR-064: a table base outside every active heap is a named refusal,
    /// and an empty slot inside the requested range is too (never a silent
    /// prefix, never an inert table).
    #[test]
    fn active_heap_tables_refuse_outside_bases_and_empty_slots() {
        let heap = DescriptorHeapRefV3 {
            allocation_id: 3,
            generation: 1,
            offset: 0,
            gpu_base: 0x1000,
            stride: 32,
            count: 4,
            active: true,
        };
        let heaps = DescriptorHeapsV3 {
            cbv_srv_uav: Some(heap),
            sampler: None,
        };
        assert!(heap_for_handle(&heaps, 0x800).is_none());
        assert_eq!(
            enumerate_descriptor_table_in_heap(0x800, &heap, false, None, |_| {
                DescriptorSlot::Empty
            }),
            Err(TableRunError::OutsideHeap { handle: 0x800 })
        );
        // Aligned but past the end.
        assert_eq!(
            enumerate_descriptor_table_in_heap(0x1080, &heap, false, None, |_| {
                DescriptorSlot::Empty
            }),
            Err(TableRunError::OutsideHeap { handle: 0x1080 })
        );
        // In range, but the second slot names nothing.
        let error = enumerate_descriptor_table_in_heap(0x1000, &heap, false, Some(2), |handle| {
            if handle == 0x1000 {
                DescriptorSlot::Live(
                    DescriptorKind::Cbv,
                    GuestBinding {
                        address: 0x20_0000,
                        len: 16,
                    },
                )
            } else {
                DescriptorSlot::Empty
            }
        })
        .expect_err("an empty slot in the range refuses the table");
        assert_eq!(
            error,
            TableRunError::EmptyInHeap {
                index: 1,
                count: 2
            }
        );
    }

    /// ADR-064: when the guest does not name the table size, the run is bounded
    /// by the wire cap and ends at the first slot the heap does not fill, so a
    /// large active heap is an enumerated table, not a refusal.
    #[test]
    fn unknown_table_size_is_capped_and_ends_at_the_first_empty_slot() {
        let heap = DescriptorHeapRefV3 {
            allocation_id: 4,
            generation: 1,
            offset: 0,
            gpu_base: 0x4000,
            stride: 32,
            count: 1_000,
            active: true,
        };
        let live = |handle: u64| {
            if handle < 0x4000 + 3 * 32 {
                DescriptorSlot::Live(
                    DescriptorKind::Cbv,
                    GuestBinding {
                        address: 0x80_0000,
                        len: 16,
                    },
                )
            } else {
                DescriptorSlot::Empty
            }
        };
        let run = enumerate_descriptor_table_in_heap(0x4000, &heap, false, None, live)
            .expect("an unknown-size run over a large heap enumerates");
        assert_eq!(run.entries.len(), 3);
        assert_eq!(run.boundary, TableRunBoundary::Empty);
        // A heap that never ends is still bounded by the wire cap.
        let run = enumerate_descriptor_table_in_heap(0x4000, &heap, false, None, |_| {
            DescriptorSlot::Live(
                DescriptorKind::Cbv,
                GuestBinding {
                    address: 0x80_0000,
                    len: 16,
                },
            )
        })
        .expect("a full heap binds up to the cap");
        assert_eq!(run.entries.len(), MAX_DESCRIPTOR_BINDINGS_V3);
        // A known size above the cap stays a named refusal.
        assert_eq!(
            enumerate_descriptor_table_in_heap(0x4000, &heap, false, Some(33), |_| {
                DescriptorSlot::Live(
                    DescriptorKind::Cbv,
                    GuestBinding {
                        address: 0x80_0000,
                        len: 16,
                    },
                )
            }),
            Err(TableRunError::OverCap { count: 33 })
        );
    }

    /// ADR-064 follow-up: a descriptor slot resolves through the live-slot
    /// registry first, then the raw bytes of the heap that holds it, and only
    /// then reads as empty. The source is named so a boot can tell a table whose
    /// bytes were classified from one nobody ever looked at.
    #[test]
    fn first_slot_resolution_tries_registry_then_heap_then_empty() {
        let recorded = DescriptorSlot::Live(
            DescriptorKind::Cbv,
            GuestBinding {
                address: 0x10_0000,
                len: 16,
            },
        );
        let from_registry = resolve_descriptor_slot(
            0x1000,
            |_| Some(recorded),
            |_| Some(DescriptorSlot::Texture(DescriptorKind::Srv, 0x20_0000)),
        );
        assert_eq!(from_registry.source, SlotSource::Registry);
        assert_eq!(from_registry.slot, recorded);

        let from_heap = resolve_descriptor_slot(
            0x1000,
            |_| None,
            |_| Some(DescriptorSlot::Texture(DescriptorKind::Srv, 0x20_0000)),
        );
        assert_eq!(from_heap.source, SlotSource::HeapBytes);
        assert_eq!(
            from_heap.slot,
            DescriptorSlot::Texture(DescriptorKind::Srv, 0x20_0000)
        );

        // No record and no heap covers the handle: the slot is empty, and the
        // census says nobody resolved it instead of claiming a heap did.
        let untracked = resolve_descriptor_slot(0x1000, |_| None, |_| None);
        assert_eq!(untracked.source, SlotSource::Untracked);
        assert_eq!(untracked.slot, DescriptorSlot::Empty);
    }

    /// ADR-064 follow-up: a compute table over descriptors the title wrote
    /// itself (no live-slot registry record) enumerates from the heap's raw
    /// RDNA 2 bits with the right entry kinds. This is the path the title's compute
    /// tables take: they are packed by its own code, not through this
    /// backend's view creators.
    #[test]
    fn title_written_view_and_sampler_descriptors_enumerate_by_kind() {
        // One view heap: a 2D image then a raw buffer V#.
        let texture_address: u64 = 0x12_3456_7800;
        let buffer_address: u64 = 0x2000_0000;
        let mut views = vec![0u32; 4 * RDNA2_VIEW_DESCRIPTOR_WORDS];
        views[..8].copy_from_slice(&rdna2_image_words(texture_address, 9, 256, 128, 1, 1));
        views[8..12].copy_from_slice(&rdna2_buffer_words(buffer_address, 16, 64));
        let view_heap = DescriptorHeapRefV3 {
            allocation_id: 11,
            generation: 1,
            offset: 0,
            gpu_base: views.as_ptr() as u64,
            stride: 32,
            count: 4,
            active: true,
        };
        // One sampler heap with a raw S#.
        let mut samplers = [0u32; RDNA2_SAMPLER_DESCRIPTOR_WORDS];
        samplers[2] = 1 << 20 | 1 << 22;
        let sampler_heap = DescriptorHeapRefV3 {
            allocation_id: 12,
            generation: 1,
            offset: 0,
            gpu_base: samplers.as_ptr() as u64,
            stride: 16,
            count: 1,
            active: true,
        };

        // The registry has no record for either heap: the title wrote the
        // bytes, so only the RDNA 2 bits can name them.
        let registry = |_: u64| None;
        let view_words = |handle: u64| -> Option<DescriptorSlot> {
            let index = ((handle - view_heap.gpu_base) / 32) as usize;
            if index >= view_heap.count as usize {
                return None;
            }
            let mut words = [0u32; 8];
            words.copy_from_slice(&views[index * 8..index * 8 + 8]);
            Some(rdna2_view_descriptor_slot(&words))
        };
        let mut first = true;
        let run = enumerate_descriptor_table_in_heap(
            view_heap.gpu_base,
            &view_heap,
            false,
            None,
            |handle| {
                let resolved = resolve_descriptor_slot(handle, registry, view_words);
                if first {
                    first = false;
                    assert_eq!(resolved.source, SlotSource::HeapBytes);
                }
                resolved.slot
            },
        )
        .expect("title-written view descriptors enumerate");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert_eq!(
            run.entries,
            vec![
                DescriptorEntry::Texture(texture_address),
                DescriptorEntry::Buffer(GuestBinding {
                    address: buffer_address,
                    len: 16 * 64,
                }),
            ]
        );

        let sampler_words = |_: u64| {
            Some(rdna2_sampler_descriptor_slot(
                &[samplers[0], samplers[1], samplers[2], samplers[3]],
            ))
        };
        let run = enumerate_descriptor_table_in_heap(
            sampler_heap.gpu_base,
            &sampler_heap,
            true,
            None,
            |handle| resolve_descriptor_slot(handle, registry, sampler_words).slot,
        )
        .expect("a title-written sampler descriptor enumerates");
        assert_eq!(run.kind, DescriptorKind::Sampler);
        match run.entries.as_slice() {
            [DescriptorEntry::Sampler(handle)] => assert_ne!(*handle, 0),
            other => panic!("expected one sampler entry, got {other:?}"),
        }
    }

    /// ADR-064 follow-up: an all-null first slot is a legal null table (bound,
    /// counted, never a refusal), while a slot that carries bits this backend
    /// cannot name is a named refusal at its index even when the table size is
    /// unknown. Neither is a silent empty.
    #[test]
    fn an_all_null_table_stays_null_and_an_unresolvable_one_is_named() {
        let heap = DescriptorHeapRefV3 {
            allocation_id: 13,
            generation: 1,
            offset: 0,
            gpu_base: 0x8000,
            stride: 32,
            count: 8,
            active: true,
        };
        // Genuinely empty: no registry record, all-zero bytes. Every register
        // binds a null descriptor, so the table binds as null.
        let run = enumerate_descriptor_table_in_heap(0x8000, &heap, false, None, |_| {
            DescriptorSlot::Empty
        })
        .expect("an all-null table is a null binding, not a refusal");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert!(run.entries.is_empty(), "a null table binds no descriptor");
        assert_eq!(run.boundary, TableRunBoundary::HeapEnd);
        assert_eq!(run.outcome, TableRunOutcome::AllNull);
        // Unresolvable at the base: refused by name, with its reason, not
        // reported as an empty table.
        assert_eq!(
            enumerate_descriptor_table_in_heap(0x8000, &heap, false, None, |_| {
                DescriptorSlot::Unresolvable("a raw RDNA 2 buffer descriptor is empty")
            }),
            Err(TableRunError::UnsupportedAt {
                index: 0,
                why: "a raw RDNA 2 buffer descriptor is empty"
            })
        );
        // A view descriptor bound in a sampler heap is named for its slot
        // too, instead of degrading to `Empty` because the run never started.
        assert_eq!(
            enumerate_descriptor_table_in_heap(0x8000, &heap, true, None, |_| {
                DescriptorSlot::Texture(DescriptorKind::Srv, 0x40_0000)
            }),
            Err(TableRunError::UnsupportedAt {
                index: 0,
                why: "a sampler heap holds a view descriptor"
            })
        );
    }

    /// The guest's `SetComputeRootDescriptorTable` names a table whose leading
    /// slot is a null descriptor (the title writes none for an absent
    /// binding). Boot #39 refused every such table (`refusals=[9:1]`), which
    /// discarded the frame list. The runner now binds the live suffix at the
    /// shifted slot and counts the outcome.
    #[test]
    fn a_leading_null_descriptor_binds_the_live_suffix_and_is_counted() {
        let heap = DescriptorHeapRefV3 {
            allocation_id: 21,
            generation: 1,
            offset: 0,
            gpu_base: 0x9000,
            stride: 32,
            count: 8,
            active: true,
        };
        let read = |handle: u64| match ((handle - heap.gpu_base) / 32) as usize {
            1 => DescriptorSlot::Live(DescriptorKind::Uav, binding_for(1)),
            2 => DescriptorSlot::Live(DescriptorKind::Uav, binding_for(2)),
            _ => DescriptorSlot::Empty,
        };
        let before = null_leading_table_count();
        let run = enumerate_descriptor_table_in_heap(0x9000, &heap, false, None, read)
            .expect("a leading null descriptor is not an empty table");
        assert_eq!(run.kind, DescriptorKind::Uav);
        assert_eq!(
            run.entries,
            vec![entry_for(1), entry_for(2)],
            "the live suffix is bound in register order; no live slot is dropped"
        );
        assert_eq!(run.boundary, TableRunBoundary::Empty);
        assert_eq!(run.outcome, TableRunOutcome::NullLeading { nulls: 1 });
        assert_eq!(run.outcome.null_leading(), 1, "the base moves by one slot");
        assert!(!run.outcome.is_all_null());
        assert_eq!(
            null_leading_table_count(),
            before + 1,
            "null_leading_table is counted"
        );
    }

    /// A null *interior* descriptor keeps its slot: the live entries before it
    /// stay where they were, the later live entry is never slid into the null
    /// slot, and a known-size table keeps its named refusal.
    #[test]
    fn an_interior_null_descriptor_keeps_its_slot() {
        let heap = DescriptorHeapRefV3 {
            allocation_id: 22,
            generation: 1,
            offset: 0,
            gpu_base: 0xA000,
            stride: 32,
            count: 4,
            active: true,
        };
        let read = |handle: u64| match ((handle - heap.gpu_base) / 32) as usize {
            0 => DescriptorSlot::Live(DescriptorKind::Cbv, binding_for(0)),
            2 => DescriptorSlot::Live(DescriptorKind::Cbv, binding_for(2)),
            _ => DescriptorSlot::Empty,
        };
        let run = enumerate_descriptor_table_in_heap(0xA000, &heap, false, None, read)
            .expect("the prefix before the interior null enumerates");
        assert_eq!(run.entries, vec![entry_for(0)], "slot 1 stays null");
        assert_eq!(run.boundary, TableRunBoundary::Empty);
        assert_eq!(
            run.outcome,
            TableRunOutcome::Anchored,
            "an interior null is not a leading null"
        );
        // A known-size table refuses by name instead of shifting entry 2 down
        // into slot 1.
        assert_eq!(
            enumerate_descriptor_table_in_heap(0xA000, &heap, false, Some(3), read),
            Err(TableRunError::EmptyInHeap { index: 1, count: 3 })
        );
    }

    /// An all-null table (every slot null) binds null and is counted; it is a
    /// named outcome, never a refusal.
    #[test]
    fn an_all_null_table_binds_null_and_does_not_refuse() {
        let heap = DescriptorHeapRefV3 {
            allocation_id: 23,
            generation: 1,
            offset: 0,
            gpu_base: 0xB000,
            stride: 32,
            count: 4,
            active: true,
        };
        let before = all_null_table_count();
        let run = enumerate_descriptor_table_in_heap(0xB000, &heap, false, None, |_| {
            DescriptorSlot::Empty
        })
        .expect("an all-null table binds null");
        assert!(run.entries.is_empty());
        assert_eq!(run.outcome, TableRunOutcome::AllNull);
        assert!(run.outcome.is_all_null());
        assert_eq!(run.outcome.null_leading(), 0);
        assert_eq!(run.len(), 0);
        assert_eq!(
            all_null_table_count(),
            before + 1,
            "all_null_table is counted"
        );
        // A known-size all-null table is the same outcome, not a refusal.
        let run = enumerate_descriptor_table_in_heap(0xB000, &heap, true, Some(4), |_| {
            DescriptorSlot::Empty
        })
        .expect("a known-size all-null sampler table binds null");
        assert_eq!(run.kind, DescriptorKind::Sampler, "the heap declares the kind");
        assert_eq!(run.outcome, TableRunOutcome::AllNull);
        // Wire v3 carries no null table entry, so the encoder cannot record an
        // all-null table; the residual refusal names that instead of claiming
        // the table was empty for no reason.
        let resolver = FakeResolver::new();
        let error = descriptor_table_typed(&resolver, 0x100, 1, 0, run.kind, &run.entries)
            .expect_err("an all-null table has no wire entry");
        assert!(error.to_string().contains("every slot is null"), "{error}");
    }

    /// A table whose entries are all unrepresentable still refuses by name,
    /// with or without leading nulls: a live suffix is only bound when a live
    /// slot exists.
    #[test]
    fn a_table_of_unrepresentable_slots_still_refuses_by_name() {
        const WHY: &str = "a raw RDNA 2 comparison sampler has no host shape";
        let heap = DescriptorHeapRefV3 {
            allocation_id: 24,
            generation: 1,
            offset: 0,
            gpu_base: 0xC000,
            stride: 16,
            count: 4,
            active: true,
        };
        assert_eq!(
            enumerate_descriptor_table_in_heap(0xC000, &heap, true, None, |_| {
                DescriptorSlot::Unresolvable(WHY)
            }),
            Err(TableRunError::UnsupportedAt { index: 0, why: WHY })
        );
        // Leading nulls do not excuse an unrepresentable first live slot: the
        // refusal names the slot it actually met.
        let error = enumerate_descriptor_table_in_heap(0xC000, &heap, true, None, |handle| {
            if handle == 0xC000 {
                DescriptorSlot::Empty
            } else {
                DescriptorSlot::Unresolvable(WHY)
            }
        })
        .expect_err("the first live slot is unrepresentable");
        assert_eq!(error, TableRunError::UnsupportedAt { index: 1, why: WHY });
        assert!(error.to_string().contains("slot 1"), "{error}");
    }

    /// The registry-path runner (no heap geometry) also anchors past a leading
    /// null descriptor instead of calling the table empty.
    #[test]
    fn the_registry_runner_skips_a_leading_null_at_the_kind_increment() {
        let run = enumerate_descriptor_table_typed(TABLE_BASE, |handle| {
            match ((handle - TABLE_BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize {
                1 => DescriptorSlot::Live(DescriptorKind::Srv, binding_for(1)),
                2 => DescriptorSlot::Live(DescriptorKind::Srv, binding_for(2)),
                _ => DescriptorSlot::Empty,
            }
        })
        .expect("a leading null descriptor in the registry path");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert_eq!(run.entries, vec![entry_for(1), entry_for(2)]);
        assert_eq!(run.outcome, TableRunOutcome::NullLeading { nulls: 1 });
        // The registry runner still names an unrepresentable slot.
        assert!(matches!(
            enumerate_descriptor_table_typed(TABLE_BASE, |_| {
                DescriptorSlot::Unresolvable("a placed descriptor names no device memory")
            }),
            Err(TableRunError::UnsupportedAt { index: 0, .. })
        ));
    }

    fn rdna2_image_words(
        address: u64,
        image_type: u32,
        width: u32,
        height: u32,
        mips: u32,
        format: u32,
    ) -> [u32; 8] {
        let (w, h) = (width.max(1) - 1, height.max(1) - 1);
        [
            (address >> 8) as u32,
            (((address >> 40) as u32) & 0xFF) | (format & 0x1FF) << 20 | (w & 3) << 30,
            (w >> 2) & 0xFFF | (h & 0x3FFF) << 14,
            (mips.saturating_sub(1) & 0xF) << 16 | image_type << 28,
            0,
            0,
            0,
            0,
        ]
    }

    fn rdna2_buffer_words(address: u64, stride: u32, records: u32) -> [u32; 4] {
        [
            address as u32,
            ((address >> 32) as u32 & 0xFFFF) | (stride & 0x3FFF) << 16,
            records,
            0,
        ]
    }
}
