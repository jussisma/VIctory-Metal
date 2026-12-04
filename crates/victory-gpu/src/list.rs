//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (Grand Theft Auto VI asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: Grand Theft Auto VI's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    /// The host lists the calls record into, in order: one, and one more
    /// for every wait the title records after commands ([`wait`]). Shared
    /// with the queues that hold them until their waits hold
    /// (`crate::hold`), so they outlive a list the title releases first.
    #[cfg(windows)]
    hosts: std::sync::Mutex<Vec<std::sync::Arc<crate::host::HostList>>>,
    /// Which of them the calls record into.
    #[cfg(windows)]
    segment: std::sync::atomic::AtomicUsize,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The native Metal producer when `VICTORY_BACKEND=metal` (ADR-008):
    /// this list records Wire v3 submissions instead of host D3D12 work.
    #[cfg(any(windows, test))]
    metal: std::sync::Mutex<Option<crate::native_metal::producer::MetalList>>,
    /// Guest backing pins taken for this list's native bindings, retired by
    /// the queue after the GPU completion that runs them
    /// ([`take_retained`]).
    #[cfg(windows)]
    metal_retained: std::sync::Mutex<Vec<u64>>,
    /// The pipeline pointer the title last set on this list on the native
    /// path. A 0x470 state flush takes a state pointer; comparing it tells a
    /// re-application of the tracked pipeline from a new state block
    /// ([`note_state_flush`]).
    #[cfg(windows)]
    last_pipeline: std::sync::atomic::AtomicU64,
    /// Guest texture uploads recorded for this list's current submission
    /// (ADR-069): the per-submission cap ([`MAX_GUEST_TEXTURE_UPLOADS`]) is
    /// counted here, cleared by `Reset` and `Close`.
    #[cfg(windows)]
    metal_uploads: std::sync::atomic::AtomicU32,
    /// Whether a stage's translated-table entries may have to be published
    /// before the next command that can read them (`Graphics == 0`,
    /// `Compute == 1`).
    ///
    /// Set by every call that can create a request (a stage's user data, a
    /// root table bind) and cleared by a publish that ran to completion. It is
    /// an atomic, so the draw, indirect and dispatch entries can skip
    /// `publish_translated_table_entries` — a list lock, a `BTreeMap` build and
    /// a `Vec` allocation — with one relaxed load when nothing changed. This is
    /// the common case: a title binds a pipeline's tables once and then issues
    /// thousands of draws and dispatches.
    #[cfg(windows)]
    translated_dirty: [std::sync::atomic::AtomicBool; 2],
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The host list a title list's calls record into (its current segment),
/// if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed);
    let hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    let current: *const crate::host::HostList = std::sync::Arc::as_ptr(hosts.get(k)?);
    // SAFETY: the list holds this host list until it is reset or released
    // (an `Arc` does not move it), and the title records into a list from
    // one thread at a time.
    Some(unsafe { &*current })
}

/// A title list's host lists, in order: what a submission of it runs.
#[cfg(windows)]
pub(crate) fn segments(this: This) -> Vec<std::sync::Arc<crate::host::HostList>> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed);
    let hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    hosts.iter().take(k + 1).cloned().collect()
}

/// List identifiers for the native path; never zero.
#[cfg(any(windows, test))]
fn metal_list_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

/// What a [`with_metal`] call did.
///
/// Not `#[must_use]`: most call sites are state setters whose result does not
/// matter, while the command census matches on it.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetalRun {
    /// No producer ran (another backend, a null list, no native list).
    NotRun,
    /// The producer recorded the command.
    Forwarded,
    /// The producer refused the command by name.
    Refused,
}

/// Runs `f` on the native producer of a title list, when `VICTORY_BACKEND`
/// selects Metal.
///
/// The backend is read from the cached `GpuBackend` once per call; when the
/// backend is `D3d12` the closure never runs and the host recording below it
/// stays untouched. A refusal is remembered by the [`MetalList`] and returns
/// its HRESULT from `Close`; nothing falls back to D3D12/D3DMetal (ADR-008).

/// Runs `f` on the native producer and reports what happened.
///
/// `NotRun` means the call did not reach a producer (another backend, a null
/// list, or no native list attached); `Forwarded` means the producer recorded
/// the command; `Refused` means it refused it by name (the refusal is already
/// in the telemetry and is returned from `Close`). The command census uses
/// this to tell a forwarded command from a refusal or a drop.
#[cfg(any(windows, test))]
pub(crate) fn with_metal(
    this: This,
    f: impl FnOnce(
        &mut crate::native_metal::producer::MetalProducer,
    ) -> Result<(), crate::native_metal::producer::ProducerError>,
) -> MetalRun {
    with_metal_core(this, |list| f(list.producer_mut()))
}

/// [`with_metal`] with the whole list record, for a call that also has to note
/// a refusal the operation itself did not produce (a translated-table publish
/// that failed before the command).
///
/// The list lock is taken exactly once. A closure that returns `Err` is noted
/// here, at the point the refusal happens, so the opcode and the operation are
/// still in the telemetry when the list records thousands of later calls.
/// Diagnostics-only list-lock attribution.
///
/// The live Cycle 65 boot spent 0.12-0.36 ms in each list sub-bucket while the
/// same operation costs hundreds of nanoseconds on native aarch64. A per-list
/// mutex shared by the title's threads is one way that gap appears: the time
/// attributed to one op can be another thread's hold. This separates the two
/// so the next boot can name it instead of guessing.
#[cfg(all(windows, feature = "diagnostics"))]
mod lock_attribution {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) static WAITS: AtomicU64 = AtomicU64::new(0);
    pub(super) static WAIT_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static HOLD_NS: AtomicU64 = AtomicU64::new(0);
    /// One bounded log line every this many recorded operations.
    const LOG_EVERY: u64 = 250_000;

    /// Records one acquisition: time blocked on the lock, time holding it.
    pub(super) fn note(wait_ns: u64, hold_ns: u64) {
        WAIT_NS.fetch_add(wait_ns, Ordering::Relaxed);
        HOLD_NS.fetch_add(hold_ns, Ordering::Relaxed);
        let count = WAITS.fetch_add(1, Ordering::Relaxed) + 1;
        if count % LOG_EVERY == 0 {
            let waits = count;
            let wait = WAIT_NS.load(Ordering::Relaxed) as f64 / waits as f64 / 1000.0;
            let hold = HOLD_NS.load(Ordering::Relaxed) as f64 / waits as f64 / 1000.0;
            tracing::info!(
                ops = waits,
                mean_wait_us = format!("{wait:.3}"),
                mean_hold_us = format!("{hold:.3}"),
                "c66 list lock attribution"
            );
        }
    }
}

#[cfg(any(windows, test))]
pub(crate) fn with_metal_core(
    this: This,
    f: impl FnOnce(&mut crate::native_metal::producer::MetalList) -> Result<(), crate::native_metal::producer::ProducerError>,
) -> MetalRun {
    // `from_env` is cached once per process in `backend.rs` (a `OnceLock`), so
    // this is one load, never a getenv/parse on the record path. The aarch64
    // unit tests attach a producer directly and skip the environment switch.
    #[cfg(windows)]
    if !crate::backend::metal_selected() || this.is_null() {
        return MetalRun::NotRun;
    }
    #[cfg(all(test, not(windows)))]
    if this.is_null() {
        return MetalRun::NotRun;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    #[cfg(all(windows, feature = "diagnostics"))]
    let entered = std::time::Instant::now();
    let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(all(windows, feature = "diagnostics"))]
    let locked = std::time::Instant::now();
    let Some(metal) = metal.as_mut() else {
        return MetalRun::NotRun;
    };
    let outcome = match f(metal) {
        Ok(()) => MetalRun::Forwarded,
        Err(error) => {
            // Record the refusal where it happens: `Close` returns the
            // HRESULT and the list submits nothing, so waiting until
            // `ExecuteCommandLists` would lose the opcode.
            crate::native_metal::telemetry::note_unsupported_opcode(error.opcode());
            if let Some(operation) = error.operation() {
                crate::native_metal::telemetry::note_named_refusal(operation);
            }
            metal.note_error(error);
            MetalRun::Refused
        }
    };
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        let done = std::time::Instant::now();
        lock_attribution::note(
            (locked - entered).as_nanos() as u64,
            (done - locked).as_nanos() as u64,
        );
    }
    outcome
}

/// Whether `this` is a list the native backend records.
///
/// The same guard [`with_metal`] makes, for the decision points that resolve
/// and register before handing work to the producer.
#[cfg(windows)]
fn metal_list(this: This) -> bool {
    crate::backend::metal_selected() && !this.is_null()
}

/// The translated-table stage index (`Graphics == 0`, `Compute == 1`).
#[cfg(windows)]
#[inline]
fn translated_stage(domain: crate::native_metal::producer::RootSignatureStage) -> usize {
    match domain {
        crate::native_metal::producer::RootSignatureStage::Graphics => 0,
        crate::native_metal::producer::RootSignatureStage::Compute => 1,
    }
}

/// Marks `domain`'s translated-table entries as possibly needing a publish.
///
/// Called by every path that changes `translated_table_requests`' inputs. One
/// relaxed store; no lock (a list records from one thread at a time).
#[cfg(windows)]
#[inline]
pub(crate) fn note_translated_dirty(
    this: This,
    domain: crate::native_metal::producer::RootSignatureStage,
) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    list.translated_dirty[translated_stage(domain)]
        .store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `domain`'s translated-table entries may need a publish.
#[cfg(windows)]
#[inline]
pub(crate) fn translated_dirty(
    this: This,
    domain: crate::native_metal::producer::RootSignatureStage,
) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    list.translated_dirty[translated_stage(domain)]
        .load(std::sync::atomic::Ordering::Relaxed)
}

/// Marks `domain`'s translated-table entries published.
#[cfg(windows)]
#[inline]
fn clear_translated_dirty(
    this: This,
    domain: crate::native_metal::producer::RootSignatureStage,
) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    list.translated_dirty[translated_stage(domain)]
        .store(false, std::sync::atomic::Ordering::Relaxed);
}

/// CPU-written texture uploads one list submission carries at most
/// (ADR-069). A bind that needs more leaves the rest pending and counts them
/// as dropped, so a later submission retries rather than losing the write.
#[cfg(windows)]
pub(crate) const MAX_GUEST_TEXTURE_UPLOADS: u32 = 64;

/// The current submission's upload count.
#[cfg(windows)]
fn metal_uploads(this: This) -> &'static std::sync::atomic::AtomicU32 {
    // SAFETY: the title passes one of our lists, and the field lives as long
    // as the list the caller is recording into.
    unsafe { &(*this.cast::<List>()).metal_uploads }
}

/// Records one `CopyBufferToTexture` per dirty texture, before the bind or
/// copy that samples it is recorded.
///
/// The upload is taken only after the cap is checked, so a texture over the
/// cap stays pending for the next submission (and is counted dropped here by
/// [`take_dirty_texture_uploads`]). A refused upload is put back so a later
/// bind can retry it once the cause (a missing resolver, a full host
/// registry) is gone. A texture with no pending write costs one map lookup.
#[cfg(windows)]
pub(crate) fn flush_dirty_texture_uploads(
    producer: &mut crate::native_metal::producer::MetalProducer,
    handles: &[u64],
    recorded: &std::sync::atomic::AtomicU32,
) {
    use std::sync::atomic::Ordering;

    if handles.is_empty() {
        return;
    }
    let used = u64::from(recorded.load(Ordering::Relaxed));
    let remaining = usize::try_from(u64::from(MAX_GUEST_TEXTURE_UPLOADS).saturating_sub(used))
        .unwrap_or(0);
    let batch = crate::resource::take_dirty_texture_uploads(handles, remaining);
    for pending in batch.uploads {
        let request = pending.request(producer.identity());
        match crate::native_metal::copy::record_guest_texture_upload(producer, &request) {
            Ok(_) => {
                recorded.fetch_add(1, Ordering::Relaxed);
                census::note_texture_upload(request.guest_len);
            }
            Err(error) => {
                crate::resource::restore_dirty_texture_upload(pending);
                census::note_texture_upload_refused(error.refusal());
                tracing::warn!(
                    handle = format_args!("{:#x}", request.destination.allocation_id),
                    reason = error.refusal().name(),
                    %error,
                    "VICTORY_BACKEND=metal: a CPU-written texture upload was refused"
                );
            }
        }
    }
}

/// Texture handles in a descriptor table, inline for the common small table.
///
/// A table of buffer descriptors (the dominant shape) has no texture, so this
/// never allocates on the common bind; the heap form is only for a table with
/// more than [`SMALL_TEXTURE_HANDLES`] distinct textures.
#[cfg(windows)]
pub(crate) enum TextureHandles {
    Inline([u64; SMALL_TEXTURE_HANDLES], usize),
    Heap(Vec<u64>),
}

#[cfg(windows)]
impl TextureHandles {
    pub(crate) fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline(handles, count) => &handles[..*count],
            Self::Heap(handles) => handles,
        }
    }
}

/// Distinct textures kept in the inline buffer before the heap form is used.
#[cfg(windows)]
const SMALL_TEXTURE_HANDLES: usize = 8;

/// [`table_texture_handles`] without a `Vec` for a table that fits inline.
#[cfg(windows)]
pub(crate) fn table_texture_handles_small(
    table: &victory_metal::wire_v3::DescriptorTableV3,
) -> TextureHandles {
    use victory_metal::wire_v3::DescriptorTableEntryV3;

    let textures = table
        .bindings
        .iter()
        .filter(|entry| matches!(entry, DescriptorTableEntryV3::Texture(_)))
        .count();
    if textures > SMALL_TEXTURE_HANDLES {
        return TextureHandles::Heap(table_texture_handles(table));
    }
    let mut handles = [0u64; SMALL_TEXTURE_HANDLES];
    let mut count = 0;
    for entry in &table.bindings {
        let DescriptorTableEntryV3::Texture(handle) = entry else {
            continue;
        };
        // Insertion into a tiny sorted set: a repeat is skipped, so the
        // result matches `table_texture_handles`' sort+dedup.
        let at = handles[..count].partition_point(|known| *known < *handle);
        if handles.get(at).copied() != Some(*handle) || at == count {
            handles.copy_within(at..count, at + 1);
            handles[at] = *handle;
            count += 1;
        }
    }
    TextureHandles::Inline(handles, count)
}

/// The distinct registered texture handles of one descriptor table, in a
/// stable order. Sampler entries and buffers are not textures.
#[cfg(windows)]
fn table_texture_handles(
    table: &victory_metal::wire_v3::DescriptorTableV3,
) -> Vec<u64> {
    use victory_metal::wire_v3::DescriptorTableEntryV3;

    let mut handles: Vec<u64> = table
        .bindings
        .iter()
        .filter_map(|entry| match entry {
            DescriptorTableEntryV3::Texture(handle) => Some(*handle),
            DescriptorTableEntryV3::Buffer(_) | DescriptorTableEntryV3::Sampler(_) => None,
        })
        .collect();
    handles.sort_unstable();
    handles.dedup();
    handles
}

/// Guest-side command census.
///
/// Every command-list entry point that can produce GPU work records one of
/// five outcomes: the call reached the entry point (`calls`), the producer
/// recorded a wire command (`forwarded`), the producer refused it by name
/// (`refused`), the call was classified as needing no command
/// (`noop`, with a reason), or no producer ran and no reason was recorded
/// (`dropped`). [`Entry`] makes the last case impossible to forget: a call
/// that is not marked forwarded, refused or a no-op is counted as a drop when
/// the guard falls out of scope.
///
/// The totals are logged by [`crate::queue`] on the power-of-two
/// "frame presented" cadence, with field names that match the host's
/// `*_encoded` counters one-to-one. The first call of each distinct method is
/// logged once with its argument shape (counts, strides and byte sizes only;
/// never an address, a path or a payload).
pub(crate) mod census {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Every entry point the census tracks.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Method {
        DrawInstanced = 0,
        DrawIndexed,
        Dispatch,
        DispatchMesh,
        ExecuteIndirect,
        CopyTexture,
        CopyResource,
        CopyBuffer,
        Resolve,
        ClearRtv,
        ClearDsv,
        Discard,
        ClearUnordered,
        WriteSubresource,
        CopyMemory,
        BarrierGroups,
    }

    /// The number of [`Method`] values.
    pub(crate) const METHODS: usize = 16;

    /// The fake kinds [`signature_miss`] uses for a signature that could not
    /// be read at all, or that names more than one argument record.
    pub(crate) const SIG_MISS_NO_LAYOUT: u32 = u32::MAX;
    pub(crate) const SIG_MISS_MULTI_ARGUMENT: u32 = u32::MAX - 1;

    impl Method {
        /// Every method, in counter order.
        pub(crate) const ALL: [Method; METHODS] = [
            Method::DrawInstanced,
            Method::DrawIndexed,
            Method::Dispatch,
            Method::DispatchMesh,
            Method::ExecuteIndirect,
            Method::CopyTexture,
            Method::CopyResource,
            Method::CopyBuffer,
            Method::Resolve,
            Method::ClearRtv,
            Method::ClearDsv,
            Method::Discard,
            Method::ClearUnordered,
            Method::WriteSubresource,
            Method::CopyMemory,
            Method::BarrierGroups,
        ];

        pub(crate) const fn index(self) -> usize {
            self as usize
        }

        pub(crate) const fn name(self) -> &'static str {
            match self {
                Self::DrawInstanced => "DrawInstanced",
                Self::DrawIndexed => "DrawIndexedInstanced",
                Self::Dispatch => "Dispatch",
                Self::DispatchMesh => "DispatchMesh",
                Self::ExecuteIndirect => "ExecuteIndirect",
                Self::CopyTexture => "CopyTextureRegion",
                Self::CopyResource => "CopyResource",
                Self::CopyBuffer => "CopyBufferRegion",
                Self::Resolve => "ResolveSubresource",
                Self::ClearRtv => "ClearRenderTargetView",
                Self::ClearDsv => "ClearDepthStencilView",
                Self::Discard => "DiscardResource",
                Self::ClearUnordered => "ClearUnorderedAccessView",
                Self::WriteSubresource => "WriteToSubresource",
                Self::CopyMemory => "CopyMemoryToMemoryX",
                Self::BarrierGroups => "BarrierGroups",
            }
        }
    }

    static CALLS: [AtomicU64; METHODS] = [const { AtomicU64::new(0) }; METHODS];
    static FORWARDED: [AtomicU64; METHODS] = [const { AtomicU64::new(0) }; METHODS];
    static REFUSED: [AtomicU64; METHODS] = [const { AtomicU64::new(0) }; METHODS];
    static DROPPED: [AtomicU64; METHODS] = [const { AtomicU64::new(0) }; METHODS];
    /// Calls that were classified as a no-op with a named reason: the call is
    /// understood and orders nothing the host must express as a command, so
    /// it is neither forwarded nor a silent drop. Only `BarrierGroups` uses
    /// this today.
    static NOOP: [AtomicU64; METHODS] = [const { AtomicU64::new(0) }; METHODS];
    /// Set once per method, so the shape line is bounded.
    static FIRST: [AtomicBool; METHODS] = [const { AtomicBool::new(false) }; METHODS];

    /// A slot whose handler is a sentinel (`ignored_state`, the state flush,
    /// or a platform no-op) was called this many times.
    static SENTINELS: Mutex<Option<BTreeMap<&'static str, u64>>> = Mutex::new(None);
    /// List slots still bound to the table's unknown stub, by slot index.
    /// The census line lists at most [`MAX_REPORTED_SLOTS`] of them.
    static SENTINEL_SLOTS: Mutex<Option<BTreeMap<usize, u64>>> = Mutex::new(None);
    /// The named reasons a classified no-op was counted under.
    static NOOP_REASONS: Mutex<Option<BTreeMap<&'static str, u64>>> = Mutex::new(None);

    /// How many distinct sentinel slots the census line lists; the rest are
    /// summarised by a count, so the line stays bounded.
    pub(crate) const MAX_REPORTED_SLOTS: usize = 16;
    /// ExecuteIndirect signatures whose layout could not be lowered, by
    /// argument kind (or one of the `SIG_MISS_*` pseudo-kinds).
    static SIGNATURE_MISSES: Mutex<Option<BTreeMap<u32, u64>>> = Mutex::new(None);

    /// One entry point call in progress.
    pub(crate) struct Entry {
        method: Method,
        done: bool,
    }

    /// Counts a call and logs its shape the first time the method is seen.
    ///
    /// `shape` is four numbers that describe the call's arguments: counts,
    /// strides, indices, flags or byte sizes. Never pass an address, a path or
    /// a pointer value.
    pub(crate) fn enter(method: Method, shape: [u64; 4]) -> Entry {
        CALLS[method.index()].fetch_add(1, Ordering::Relaxed);
        if !FIRST[method.index()].swap(true, Ordering::Relaxed) {
            tracing::info!(
                method = method.name(),
                arg0 = shape[0],
                arg1 = shape[1],
                arg2 = shape[2],
                arg3 = shape[3],
                "first call of this command (counts, strides or byte sizes only)"
            );
        }
        Entry { method, done: false }
    }

    impl Entry {
        /// The producer recorded the command.
        pub(crate) fn forwarded(mut self) {
            FORWARDED[self.method.index()].fetch_add(1, Ordering::Relaxed);
            self.done = true;
        }

        /// The producer refused the command by name.
        pub(crate) fn refused(mut self) {
            REFUSED[self.method.index()].fetch_add(1, Ordering::Relaxed);
            self.done = true;
        }

        /// The call produced neither a command nor a named refusal. This is
        /// the visible form of a silent drop; prefer a refusal where the
        /// operation is expressible.
        pub(crate) fn dropped(mut self) {
            DROPPED[self.method.index()].fetch_add(1, Ordering::Relaxed);
            self.done = true;
        }

        /// The call was handled correctly without a wire command (for example
        /// `ExecuteIndirect` with a maximum count of zero, which D3D12 defines
        /// as executing nothing). It is neither forwarded nor a drop.
        pub(crate) fn dismissed(mut self) {
            self.done = true;
        }

        /// The call is understood and needs no wire command: it only orders
        /// GPU work the host already orders, or carries a hint. `reason` names
        /// the classification, so the census shows why the call produced no
        /// command instead of counting it as lost work.
        ///
        /// This is for calls whose semantics are fully accounted for. A call
        /// whose effect is lost stays a drop.
        pub(crate) fn noop(mut self, reason: &'static str) {
            NOOP[self.method.index()].fetch_add(1, Ordering::Relaxed);
            let mut reasons = NOOP_REASONS.lock().unwrap_or_else(|e| e.into_inner());
            let count = reasons
                .get_or_insert_with(BTreeMap::new)
                .entry(reason)
                .or_insert(0);
            *count += 1;
            if *count == 1 {
                tracing::debug!(
                    method = self.method.name(),
                    reason,
                    "a call was classified as a no-op (cumulative)"
                );
            }
            self.done = true;
        }
    }

    impl Drop for Entry {
        fn drop(&mut self) {
            if !self.done {
                DROPPED[self.method.index()].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Counts a call that landed on a sentinel handler instead of a real
    /// producer. The first call per name is logged, so a mis-mapped console
    /// slot shows up as a count and a name rather than silence.
    pub(crate) fn sentinel(name: &'static str) {
        let mut map = SENTINELS.lock().unwrap_or_else(|e| e.into_inner());
        let count = map
            .get_or_insert_with(BTreeMap::new)
            .entry(name)
            .or_insert(0);
        *count += 1;
        if *count == 1 {
            tracing::warn!(
                sentinel = name,
                "a list slot bound to a sentinel handler was called"
            );
        }
    }

    /// Counts a call to list slot `slot`, whose handler is the table's
    /// unknown stub (no producer, no named refusal). Reported as a slot index
    /// and its count only: never a pointer, an address or a module offset.
    ///
    /// The first call per slot is logged once, so a method a newer title
    /// added is visible by slot instead of silent.
    pub(crate) fn sentinel_slot(slot: usize) {
        let mut map = SENTINEL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let count = map
            .get_or_insert_with(BTreeMap::new)
            .entry(slot)
            .or_insert(0);
        *count += 1;
        if *count == 1 {
            tracing::warn!(
                slot,
                "a list slot bound to the unknown stub was called (slot index only)"
            );
        }
    }

    /// Counts one ExecuteIndirect argument kind that no wire command can
    /// express. `kind` is the D3D12 indirect argument type, or one of the
    /// `SIG_MISS_*` pseudo-kinds.
    pub(crate) fn signature_miss(kind: u32) {
        signature_miss_shape(kind, 0, 0);
    }

    /// As [`signature_miss`], also recording the signature's record stride and
    /// the largest argument count the title asked for.
    ///
    /// The first miss of one kind logs once, with numbers only: the stride is
    /// what separates a hideable record shape (a 12-byte dispatch record) from
    /// one this host cannot run at all (a 100-byte ray-dispatch record), and
    /// without it the log names the type but not what it would take to encode
    /// it. `stride` and `max` are zero for the pseudo-kinds, which have no
    /// record.
    pub(crate) fn signature_miss_shape(kind: u32, stride: u32, max: u32) {
        let mut map = SIGNATURE_MISSES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let count = map
            .get_or_insert_with(BTreeMap::new)
            .entry(kind)
            .or_insert(0);
        *count += 1;
        if *count == 1 {
            tracing::warn!(
                kind,
                stride,
                max,
                "ExecuteIndirect: a signature layout no wire command can express"
            );
        }
    }

    /// Bytes the guest named to a forwarded copy: `CopyBufferRegion`, a
    /// buffer `CopyResource`, a buffer-footprint `CopyTextureRegion` upload, a
    /// texture-region copy and a whole-resource texture `CopyResource` all add
    /// their extent here. One relaxed add per forwarded copy, never per draw.
    static COPY_BYTES: AtomicU64 = AtomicU64::new(0);

    /// Bytes the `DStorage` seam finished decompressing into guest memory.
    ///
    /// The decompressor lives in `victory-hle` (`modules/dstorage.rs`), which
    /// calls [`crate::resource::note_dstorage_completed_bytes`] at each
    /// completion. It is published here so one census line carries the whole
    /// upload story: decompressed bytes, CPU-written texture ranges, and the
    /// copies that name them.
    static DSTORAGE_COMPLETED_BYTES: AtomicU64 = AtomicU64::new(0);

    /// Counts the extent of one forwarded copy (see [`COPY_BYTES`]).
    pub(crate) fn note_copy_bytes(bytes: u64) {
        if bytes != 0 {
            COPY_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Counts bytes the `DStorage` seam completed into guest memory.
    pub(crate) fn note_dstorage_completed_bytes(bytes: u64) {
        if bytes != 0 {
            DSTORAGE_COMPLETED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// The copy and `DStorage` byte totals (tests).
    #[cfg(test)]
    pub(crate) fn copy_byte_counts() -> [u64; 2] {
        [
            COPY_BYTES.load(Ordering::Relaxed),
            DSTORAGE_COMPLETED_BYTES.load(Ordering::Relaxed),
        ]
    }

    /// Guest texture uploads (ADR-069): the CPU-written ranges that reached
    /// the host before a draw or copy sampled them, their bytes, and the
    /// writes no upload could carry. Counters only, never payloads.
    static TEXTURE_UPLOADS: AtomicU64 = AtomicU64::new(0);
    static TEXTURE_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
    static TEXTURE_UPLOAD_REFUSED: AtomicU64 = AtomicU64::new(0);
    static TEXTURE_UPLOAD_DROPPED: AtomicU64 = AtomicU64::new(0);

    /// The fixed vocabulary one guest texture-upload refusal is counted
    /// under.
    ///
    /// Boot #48's whole boot carried three refused uploads and no name for
    /// any of them. A refusal is now counted under one of these names, never
    /// under free text, so the census key count is bounded by the vocabulary
    /// (see [`MAX_UPLOAD_REFUSAL_REASONS`]) rather than by what a title does.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) enum UploadRefusal {
        /// The guest range resolved to no share allocation (`no shared xmem
        /// range`) or a share file that is missing or empty.
        NoXmemBacking,
        /// The share table knows the range but it is not one contiguous
        /// shared allocation (the fragmented startup allocation).
        FragmentedXmem,
        /// A page of the range belongs to a section with no share file. The
        /// fixed "not one contiguous shared allocation" word is shared with
        /// [`Self::FragmentedXmem`], but the fix is not: this page has no share
        /// id to merge, rather than a page-index jump inside one file.
        FragmentedForeignPage,
        /// The range is memory this backend committed (a heap it created, a
        /// title-mapped address) with no host-visible share backing.
        BackendCommitted,
        /// The share table refused the range for a reason other than backing.
        RangeNotShared,
        /// No [`GuestRangeResolver`](crate::native_metal::bindings::GuestRangeResolver)
        /// is installed in this process.
        NoResolver,
        /// The upload names a zero guest address.
        ZeroAddress,
        /// The upload's byte range is empty.
        ZeroLength,
        /// The upload's source row pitch is zero.
        ZeroPitch,
        /// The destination box has a zero extent.
        ZeroExtent,
        /// The destination box covers more than the one depth slice a wire
        /// copy carries.
        DepthNotOne,
        /// The destination texture identity (allocation or generation) is zero.
        DestinationUnbound,
        /// The byte range leaves the backing window it resolved to.
        SizeExceedsRange,
        /// Kept for the fixed census vocabulary; the upload seam no longer
        /// produces it because an unaligned placed-footprint row is legal and
        /// the host re-aligns it at encode time (Cycle 53).
        OffsetMisaligned,
        /// A guest or in-allocation byte offset overflowed.
        RangeOverflow,
        /// The format has no texel layout the upload seam can carry.
        FormatUnsupported,
        /// The texture's console layout is not linear, so no one pitched row
        /// range can name it.
        LayoutNotLinear,
        /// The box, pitch or block shape is not one pitched range of rows.
        ShapeUnsupported,
        /// The resource names no guest memory or no console layout at all.
        NoGuestRange,
        /// The bounded pending-upload registry is full.
        RegistryFull,
        /// The producer or its sink refused the recorded copy.
        ProducerRefused,
        /// A refusal with no more specific name.
        RangeInvalid,
    }

    impl UploadRefusal {
        /// Every name, in discriminant order.
        pub(crate) const NAMES: [&'static str; 22] = [
            "no-xmem-backing",
            "fragmented-xmem",
            "fragmented-foreign-page",
            "backend-committed",
            "range-not-shared",
            "no-resolver",
            "zero-address",
            "zero-length",
            "zero-pitch",
            "zero-extent",
            "depth-not-one",
            "destination-unbound",
            "size-exceeds-range",
            "offset-misaligned",
            "range-overflow",
            "format-unsupported",
            "layout-not-linear",
            "shape-unsupported",
            "no-guest-range",
            "registry-full",
            "producer-refused",
            "range-invalid",
        ];

        /// The census name of this refusal.
        pub(crate) fn name(self) -> &'static str {
            Self::NAMES[self as usize]
        }
    }

    /// The most distinct upload-refusal names one census line lists.
    ///
    /// The vocabulary is closed at [`UploadRefusal::NAMES`], so this cap
    /// cannot bind today; it keeps the line bounded if the vocabulary ever
    /// grows past it, and the tail is then folded into `omitted`.
    pub(crate) const MAX_UPLOAD_REFUSAL_REASONS: usize = 24;

    static UPLOAD_REFUSED_BY_REASON: [AtomicU64; UploadRefusal::NAMES.len()] =
        [const { AtomicU64::new(0) }; UploadRefusal::NAMES.len()];

    /// Folds a reason list to [`MAX_UPLOAD_REFUSAL_REASONS`] keys, summing
    /// the tail into `omitted` so the published line stays bounded.
    pub(crate) fn bounded_reason_pairs(
        mut pairs: Vec<(&'static str, u64)>,
    ) -> Vec<(&'static str, u64)> {
        if pairs.len() <= MAX_UPLOAD_REFUSAL_REASONS {
            return pairs;
        }
        let omitted: u64 = pairs[MAX_UPLOAD_REFUSAL_REASONS..]
            .iter()
            .map(|(_, count)| *count)
            .sum();
        pairs.truncate(MAX_UPLOAD_REFUSAL_REASONS - 1);
        pairs.push(("omitted", omitted));
        pairs
    }

    /// The upload refusals by reason, in vocabulary order, with zeroes
    /// omitted.
    pub(crate) fn texture_upload_refusals_by_reason() -> Vec<(&'static str, u64)> {
        let pairs: Vec<(&'static str, u64)> = UploadRefusal::NAMES
            .iter()
            .copied()
            .zip(UPLOAD_REFUSED_BY_REASON.iter())
            .map(|(name, count)| (name, count.load(Ordering::Relaxed)))
            .filter(|(_, count)| *count != 0)
            .collect();
        bounded_reason_pairs(pairs)
    }

    /// Counts one upload recorded before a bind, with its pitched byte range
    /// length. Logs the four upload counters at the first upload and each
    /// power of two after it: bounded, and at the same cadence as the command
    /// census.
    pub(crate) fn note_texture_upload(bytes: u64) {
        let uploads = TEXTURE_UPLOADS.fetch_add(1, Ordering::Relaxed) + 1;
        let total = TEXTURE_UPLOAD_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if uploads.is_power_of_two() {
            tracing::info!(
                guest_texture_uploads = uploads,
                guest_texture_upload_bytes = total,
                guest_texture_upload_refused = TEXTURE_UPLOAD_REFUSED.load(Ordering::Relaxed),
                guest_texture_upload_dropped = TEXTURE_UPLOAD_DROPPED.load(Ordering::Relaxed),
                "guest texture upload census (cumulative; CPU-written ranges carried to the host)"
            );
        }
    }

    /// Counts one write or upload the seam could not carry, under a fixed
    /// reason: the total stays comparable with earlier boots and the reason
    /// is what says which fix is missing.
    pub(crate) fn note_texture_upload_refused(reason: UploadRefusal) {
        TEXTURE_UPLOAD_REFUSED.fetch_add(1, Ordering::Relaxed);
        UPLOAD_REFUSED_BY_REASON[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Counts dirty texture uploads left for a later submission (the
    /// per-submission cap, a superseded write, or a full registry).
    pub(crate) fn note_texture_upload_dropped(count: u64) {
        if count != 0 {
            TEXTURE_UPLOAD_DROPPED.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// The four upload counters: uploads, bytes, refused, dropped (tests).
    #[cfg(test)]
    pub(crate) fn texture_upload_counts() -> [u64; 4] {
        [
            TEXTURE_UPLOADS.load(Ordering::Relaxed),
            TEXTURE_UPLOAD_BYTES.load(Ordering::Relaxed),
            TEXTURE_UPLOAD_REFUSED.load(Ordering::Relaxed),
            TEXTURE_UPLOAD_DROPPED.load(Ordering::Relaxed),
        ]
    }

    /// Zeroes the upload counters (tests only: process-wide).
    #[cfg(test)]
    pub(crate) fn reset_texture_uploads_for_test() {
        TEXTURE_UPLOADS.store(0, Ordering::Relaxed);
        TEXTURE_UPLOAD_BYTES.store(0, Ordering::Relaxed);
        TEXTURE_UPLOAD_REFUSED.store(0, Ordering::Relaxed);
        TEXTURE_UPLOAD_DROPPED.store(0, Ordering::Relaxed);
        for count in &UPLOAD_REFUSED_BY_REASON {
            count.store(0, Ordering::Relaxed);
        }
        COPY_BYTES.store(0, Ordering::Relaxed);
        DSTORAGE_COMPLETED_BYTES.store(0, Ordering::Relaxed);
    }

    /// Five counters for one method.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Counts {
        pub calls: u64,
        pub forwarded: u64,
        pub refused: u64,
        pub dropped: u64,
        /// Calls classified as no-ops with a named reason (not lost work).
        pub noop: u64,
    }

    /// A consistent-enough read of the census for one log line.
    pub(crate) struct Snapshot {
        pub methods: [Counts; METHODS],
        pub sentinels: Vec<(&'static str, u64)>,
        pub signature_misses: Vec<(u32, u64)>,
        /// List slots still bound to the unknown stub, by slot index.
        pub sentinel_slots: Vec<(usize, u64)>,
        /// Classified no-ops by reason.
        pub noop_reasons: Vec<(&'static str, u64)>,
    }

    impl Snapshot {
        /// The counters of one method.
        pub(crate) fn method(&self, method: Method) -> Counts {
            self.methods[method.index()]
        }

        /// Summed calls over every method.
        pub(crate) fn calls(&self) -> u64 {
            self.methods.iter().map(|c| c.calls).sum()
        }

        /// Summed forwarded commands over every method.
        pub(crate) fn forwarded(&self) -> u64 {
            self.methods.iter().map(|c| c.forwarded).sum()
        }

        /// Summed named refusals over every method.
        pub(crate) fn refused(&self) -> u64 {
            self.methods.iter().map(|c| c.refused).sum()
        }

        /// Summed silent drops over every method.
        pub(crate) fn dropped(&self) -> u64 {
            self.methods.iter().map(|c| c.dropped).sum()
        }

        /// Summed classified no-ops over every method. `Entry::noop` is only
        /// used by `BarrierGroups`, so this is the `barriers_noop` field.
        pub(crate) fn noops(&self) -> u64 {
            self.methods.iter().map(|c| c.noop).sum()
        }

        /// How many calls to list slot `slot` reached the unknown stub.
        pub(crate) fn sentinel_slot_count(&self, slot: usize) -> u64 {
            self.sentinel_slots
                .iter()
                .find(|(seen, _)| *seen == slot)
                .map_or(0, |(_, count)| *count)
        }

        /// How many classified no-ops carry this reason.
        pub(crate) fn noop_reason_count(&self, reason: &str) -> u64 {
            self.noop_reasons
                .iter()
                .find(|(seen, _)| *seen == reason)
                .map_or(0, |(_, count)| *count)
        }

        /// How many times a sentinel handler with this name was called.
        pub(crate) fn sentinel_count(&self, name: &str) -> u64 {
            self.sentinels
                .iter()
                .find(|(seen, _)| *seen == name)
                .map_or(0, |(_, count)| *count)
        }

        /// How many ExecuteIndirect signatures of this kind could not be
        /// lowered.
        pub(crate) fn signature_miss_count(&self, kind: u32) -> u64 {
            self.signature_misses
                .iter()
                .find(|(seen, _)| *seen == kind)
                .map_or(0, |(_, count)| *count)
        }
    }

    /// Reads every counter.
    pub(crate) fn snapshot() -> Snapshot {
        let methods = std::array::from_fn(|index| Counts {
            calls: CALLS[index].load(Ordering::Relaxed),
            forwarded: FORWARDED[index].load(Ordering::Relaxed),
            refused: REFUSED[index].load(Ordering::Relaxed),
            dropped: DROPPED[index].load(Ordering::Relaxed),
            noop: NOOP[index].load(Ordering::Relaxed),
        });
        let sentinels = SENTINELS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|map| map.iter().map(|(&name, &count)| (name, count)).collect())
            .unwrap_or_default();
        let signature_misses = SIGNATURE_MISSES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|map| map.iter().map(|(&kind, &count)| (kind, count)).collect())
            .unwrap_or_default();
        let sentinel_slots = SENTINEL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|map| map.iter().map(|(&slot, &count)| (slot, count)).collect())
            .unwrap_or_default();
        let noop_reasons = NOOP_REASONS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|map| map.iter().map(|(&reason, &count)| (reason, count)).collect())
            .unwrap_or_default();
        Snapshot {
            methods,
            sentinels,
            signature_misses,
            sentinel_slots,
            noop_reasons,
        }
    }

    /// Publishes the cumulative census at a bounded rate.
    ///
    /// The caller names the frame it reached. It must be the frame boundary the
    /// title's own path takes: the DXGI `Present` vtable slot is not the only
    /// one, so the native present path calls this too (ADR-071).
    ///
    /// Field names match the host counters one for one (`draws_encoded`,
    /// `draw_indexed_encoded`, ...), so a boot log compares without a mapping.
    pub(crate) fn log_at_frame(frame: u64) {
        if !frame.is_power_of_two() {
            return;
        }
        let census = snapshot();
        let forwarded = |method| census.method(method).forwarded;
        let calls = |method| census.method(method).calls;
        let refused = |method| census.method(method).refused;
        // Read once, published under both upload names in the same line.
        let upload_refusals = texture_upload_refusals_by_reason();
        tracing::info!(
            frame,
            draws = forwarded(Method::DrawInstanced),
            draw_indexed = forwarded(Method::DrawIndexed),
            dispatch = forwarded(Method::Dispatch),
            dispatch_mesh = forwarded(Method::DispatchMesh),
            indirect = forwarded(Method::ExecuteIndirect),
            copy_tex = forwarded(Method::CopyTexture),
            copy_res = forwarded(Method::CopyResource),
            copy_buf = forwarded(Method::CopyBuffer),
            resolve = forwarded(Method::Resolve),
            clear_rtv = forwarded(Method::ClearRtv),
            clear_dsv = forwarded(Method::ClearDsv),
            // Calls, not only forwarded commands: `copy_tex = 0` alone cannot
            // tell "the title issued no copy" from "every copy was refused".
            copy_tex_calls = calls(Method::CopyTexture),
            copy_tex_refused = refused(Method::CopyTexture),
            copy_res_calls = calls(Method::CopyResource),
            copy_res_refused = refused(Method::CopyResource),
            copy_buf_calls = calls(Method::CopyBuffer),
            copy_buf_refused = refused(Method::CopyBuffer),
            write_subresource_calls = calls(Method::WriteSubresource),
            write_subresource_refused = refused(Method::WriteSubresource),
            copy_memory_calls = calls(Method::CopyMemory),
            // Lowered onto `CopyBuffer` (no named drop left): a forwarded
            // call is a wire copy, a refused one names its reason in the
            // telemetry refusal census.
            copy_memory_forwarded = forwarded(Method::CopyMemory),
            copy_memory_refused = refused(Method::CopyMemory),
            copy_bytes = COPY_BYTES.load(Ordering::Relaxed),
            calls = census.calls(),
            dropped = census.dropped(),
            barriers_noop = census.noops(),
            refused = census.refused(),
            guest_texture_uploads = TEXTURE_UPLOADS.load(Ordering::Relaxed),
            guest_texture_upload_bytes = TEXTURE_UPLOAD_BYTES.load(Ordering::Relaxed),
            guest_texture_upload_refused = TEXTURE_UPLOAD_REFUSED.load(Ordering::Relaxed),
            guest_texture_upload_dropped = TEXTURE_UPLOAD_DROPPED.load(Ordering::Relaxed),
            // The same four ranges under the names the upload audit reads:
            // CPU-written (`xmem`) texture ranges and their pitched bytes.
            xmem_tex_uploads = TEXTURE_UPLOADS.load(Ordering::Relaxed),
            xmem_tex_upload_bytes = TEXTURE_UPLOAD_BYTES.load(Ordering::Relaxed),
            xmem_tex_upload_refused = TEXTURE_UPLOAD_REFUSED.load(Ordering::Relaxed),
            xmem_tex_upload_dropped = TEXTURE_UPLOAD_DROPPED.load(Ordering::Relaxed),
            // Why each refusal happened, under the fixed `UploadRefusal`
            // vocabulary: Boot #48's three refusals had no name anywhere.
            guest_texture_upload_refused_by_reason = ?upload_refusals,
            xmem_tex_upload_refused_by_reason = ?upload_refusals,
            // The created-range resolver's own refusals (heap table,
            // title-mapped address, fragmented xmem, committed title memory).
            created_range_refused_by_reason = ?crate::native_metal::queue::created_range_refusal_pairs(),
            dstorage_completed_bytes = DSTORAGE_COMPLETED_BYTES.load(Ordering::Relaxed),
            "guest command census (cumulative; forwarded commands per entry point, and calls dropped or refused by name)"
        );
        if !census.sentinels.is_empty() {
            tracing::info!(
                frame,
                sentinel_slots = ?census.sentinels,
                "guest command census: list slots that reached a sentinel handler"
            );
        }
        if !census.signature_misses.is_empty() {
            tracing::info!(
                frame,
                signature_misses = ?census.signature_misses,
                "guest command census: ExecuteIndirect signature layouts no command can express, by kind"
            );
        }
        // A no-op is a call whose meaning is accounted for but which needs no
        // wire command. Its reason is published so "no command" never hides a
        // classification the reader cannot check.
        if !census.noop_reasons.is_empty() {
            tracing::info!(
                frame,
                barriers_noop_by_reason = ?census.noop_reasons,
                "guest command census: classified no-ops, by reason"
            );
        }
        // List slots still bound to the unknown stub, by index and count only.
        // Bounded: the first `MAX_REPORTED_SLOTS` slots are listed and the
        // total number of distinct slots follows.
        if !census.sentinel_slots.is_empty() {
            let limit = census.sentinel_slots.len().min(MAX_REPORTED_SLOTS);
            let shown = &census.sentinel_slots[..limit];
            tracing::info!(
                frame,
                unknown_slots = ?shown,
                unknown_slots_total = census.sentinel_slots.len(),
                "guest command census: list slots bound to the unknown stub, by slot index"
            );
        }
        // A call that reached an entry point and produced no command is a
        // silent drop unless it is named. List it by method so Cycle 22 can
        // close each one instead of chasing a total.
        let dropped_by_method: Vec<(&'static str, u64)> = census
            .methods
            .iter()
            .enumerate()
            .filter(|(_, counts)| counts.dropped > 0)
            .map(|(index, counts)| {
                let method = Method::ALL[index];
                (method.name(), counts.dropped)
            })
            .collect();
        if !dropped_by_method.is_empty() {
            tracing::info!(
                frame,
                dropped_by_method = ?dropped_by_method,
                "guest command census: calls that produced no command, by entry point"
            );
        }
    }

    /// Zeroes every counter. Tests only: the counters are process-wide.
    #[cfg(test)]
    pub(crate) fn reset_for_test() {
        for index in 0..METHODS {
            CALLS[index].store(0, Ordering::Relaxed);
            FORWARDED[index].store(0, Ordering::Relaxed);
            REFUSED[index].store(0, Ordering::Relaxed);
            DROPPED[index].store(0, Ordering::Relaxed);
            NOOP[index].store(0, Ordering::Relaxed);
            FIRST[index].store(false, Ordering::Relaxed);
        }
        *SENTINELS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *SENTINEL_SLOTS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *NOOP_REASONS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *SIGNATURE_MISSES.lock().unwrap_or_else(|e| e.into_inner()) = None;
        reset_texture_uploads_for_test();
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        static LOCK: Mutex<()> = Mutex::new(());

        /// Serializes and zeroes the process-wide counters.
        fn fresh() -> std::sync::MutexGuard<'static, ()> {
            let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
            reset_for_test();
            guard
        }

        #[test]
        fn a_call_that_reaches_an_entry_point_is_counted() {
            let _guard = fresh();
            let entry = enter(Method::DrawInstanced, [3, 1, 0, 0]);
            entry.forwarded();
            let snapshot = snapshot();
            let counts = snapshot.method(Method::DrawInstanced);
            assert_eq!(counts.calls, 1);
            assert_eq!(counts.forwarded, 1);
            assert_eq!(counts.refused, 0);
            assert_eq!(counts.dropped, 0);
        }

        #[test]
        fn a_wired_path_and_a_named_refusal_are_separate() {
            let _guard = fresh();
            enter(Method::DrawIndexed, [6, 1, 0, 0]).forwarded();
            enter(Method::DrawIndexed, [0, 1, 0, 0]).refused();
            let counts = snapshot().method(Method::DrawIndexed);
            assert_eq!(counts.calls, 2);
            assert_eq!(counts.forwarded, 1);
            assert_eq!(counts.refused, 1);
            assert_eq!(counts.dropped, 0);
        }

        #[test]
        fn an_unmarked_call_is_counted_as_a_drop_and_never_as_forwarded() {
            let _guard = fresh();
            drop(enter(Method::Dispatch, [1, 1, 1, 0]));
            let counts = snapshot().method(Method::Dispatch);
            assert_eq!(counts.calls, 1);
            assert_eq!(counts.forwarded, 0);
            assert_eq!(counts.refused, 0);
            assert_eq!(counts.dropped, 1);
        }

        /// A `BarrierGroups` batch that is understood and needs no wire
        /// command is a no-op, not lost work: Boot #41's 24,530 "drops" were
        /// all this case.
        #[test]
        fn barrier_groups_are_counted_as_no_ops_and_never_as_drops() {
            let _guard = fresh();
            for _ in 0..3 {
                enter(Method::BarrierGroups, [1, 1, 1, 0]).noop("global_order");
            }
            let census = snapshot();
            let counts = census.method(Method::BarrierGroups);
            assert_eq!(counts.calls, 3);
            assert_eq!(counts.noop, 3);
            assert_eq!(counts.forwarded, 0);
            assert_eq!(counts.dropped, 0, "a classified no-op is not lost work");
            assert_eq!(census.noops(), 3, "barriers_noop counts the class");
            assert_eq!(census.noop_reason_count("global_order"), 3);
            // No other entry point was reclassified to make the total look
            // better: only BarrierGroups uses `Entry::noop`.
            for method in Method::ALL {
                if method != Method::BarrierGroups {
                    assert_eq!(
                        census.method(method).noop,
                        0,
                        "{} was reclassified as a no-op",
                        method.name()
                    );
                }
            }
        }

        /// An unclassified call that produces no command still counts as a
        /// drop: only an explicit reason makes a call a no-op.
        #[test]
        fn a_barrier_call_without_a_classification_is_still_a_drop() {
            let _guard = fresh();
            drop(enter(Method::BarrierGroups, [1, 0, 0, 0]));
            let counts = snapshot().method(Method::BarrierGroups);
            assert_eq!(counts.calls, 1);
            assert_eq!(counts.dropped, 1);
            assert_eq!(counts.noop, 0);
        }

        /// A batch whose group kind the classification does not know stays
        /// lost work: the settlement keeps it in `dropped`, never in
        /// `barriers_noop`.
        #[test]
        fn an_unknown_barrier_group_kind_stays_a_drop() {
            let _guard = fresh();
            let class = super::super::classify_barrier_groups(
                1,
                &[super::super::BarrierGroupHeader {
                    kind: 9,
                    count: 1,
                }],
            );
            assert_eq!(class.reason, "unknown_group_kind");
            assert!(class.unknown > 0);
            super::super::count_barrier_groups(1, 1, &class);
            let census = snapshot();
            let counts = census.method(Method::BarrierGroups);
            assert_eq!(counts.calls, 1);
            assert_eq!(counts.dropped, 1, "an unknown kind is never benign");
            assert_eq!(counts.noop, 0, "it must not join barriers_noop");
            assert_eq!(census.noops(), 0);

            // A known batch through the same settlement is a no-op.
            let known = super::super::classify_barrier_groups(
                1,
                &[super::super::BarrierGroupHeader {
                    kind: super::super::BARRIER_GROUP_GLOBAL,
                    count: 1,
                }],
            );
            super::super::count_barrier_groups(1, 1, &known);
            let census = snapshot();
            let counts = census.method(Method::BarrierGroups);
            assert_eq!(counts.calls, 2);
            assert_eq!(counts.dropped, 1);
            assert_eq!(counts.noop, 1);
            assert_eq!(census.noop_reason_count("global_order"), 1);
        }

        /// A call that lands on the list's unknown stub is reported by slot
        /// index and count only (slot 5 is the first slot no handler fills).
        #[test]
        fn a_called_unknown_slot_is_reported_by_index_and_count() {
            let _guard = fresh();
            let stub = super::super::unknown_slot::<5>;
            let _ = stub(std::ptr::null(), 0, 0, 0);
            let _ = stub(std::ptr::null(), 0, 0, 0);
            let census = snapshot();
            assert_eq!(census.sentinel_slot_count(5), 2);
            assert_eq!(census.sentinel_slots, vec![(5, 2)]);
        }

        #[test]
        fn the_sentinel_counter_fires_for_an_unknown_slot() {
            let _guard = fresh();
            sentinel("list_slot_0x4a8");
            sentinel("list_slot_0x4a8");
            let snapshot = snapshot();
            assert_eq!(
                snapshot.sentinel_count("list_slot_0x4a8"),
                2,
                "a sentinel hit must be visible as a count"
            );
        }

        /// A no-op state slot (the non-Windows stand-in for a console method)
        /// records itself as a sentinel when called.
        #[cfg(not(windows))]
        #[test]
        fn a_no_op_state_slot_counts_as_a_sentinel() {
            let _guard = fresh();
            super::super::state::unknown_state_flush(std::ptr::null());
            assert_eq!(
                snapshot().sentinel_count("unknown_state_flush"),
                1,
                "a call on a sentinel slot must not disappear"
            );
        }

        #[test]
        fn execute_indirect_signature_misses_are_counted_by_kind() {
            let _guard = fresh();
            signature_miss(7);
            signature_miss(7);
            signature_miss(SIG_MISS_MULTI_ARGUMENT);
            let snapshot = snapshot();
            assert_eq!(snapshot.signature_miss_count(7), 2);
            assert_eq!(snapshot.signature_miss_count(SIG_MISS_MULTI_ARGUMENT), 1);
        }

        /// The copy and decompression byte totals are cumulative, and a
        /// zero-byte completion is not a byte: a boot can read `copy_bytes = 0`
        /// as "no copy extent reached the host" rather than as an unset field.
        #[test]
        fn copy_and_decompression_bytes_are_cumulative() {
            let _guard = fresh();
            assert_eq!(copy_byte_counts(), [0, 0], "a fresh boot starts at zero");
            note_copy_bytes(4096);
            note_copy_bytes(96);
            note_copy_bytes(0);
            note_dstorage_completed_bytes(0);
            note_dstorage_completed_bytes(1 << 20);
            assert_eq!(copy_byte_counts(), [4192, 1 << 20]);
            reset_for_test();
            assert_eq!(copy_byte_counts(), [0, 0], "the reset clears both totals");
        }

        /// The extent a copy names in texels, in the bytes it occupies: blocks
        /// are rounded up, an unknown format contributes nothing and a large
        /// surface does not overflow.
        #[test]
        fn a_texel_box_counts_the_bytes_it_names() {
            let bytes = super::super::texel_box_bytes;
            // RGBA8: one byte a channel, one texel a block.
            assert_eq!(bytes([4, 4, 1], 28), 64);
            assert_eq!(bytes([1280, 720, 1], 28), 1280 * 720 * 4);
            // BC1: 8 bytes for each 4x4 block, rounded up at the edges.
            assert_eq!(bytes([4, 4, 1], 70), 8);
            assert_eq!(bytes([8, 8, 1], 70), 32);
            assert_eq!(bytes([5, 5, 1], 70), 32);
            // A volume copy counts every slice; an unknown format no bytes.
            assert_eq!(bytes([4, 4, 2], 28), 128);
            assert_eq!(bytes([4, 4, 1], 0), 0);
            // 16K x 16K RGBA8 stays inside u64.
            assert_eq!(bytes([16384, 16384, 1], 28), 16384u64 * 16384 * 4);
        }

        #[test]
        fn the_first_call_shape_is_logged_only_once_per_method() {
            let _guard = fresh();
            assert!(!census_first(Method::ExecuteIndirect));
            enter(Method::ExecuteIndirect, [4, 16, 0, 0]).forwarded();
            assert!(census_first(Method::ExecuteIndirect));
            // A later entry does not clear the first-call latch.
            enter(Method::ExecuteIndirect, [8, 16, 0, 0]).forwarded();
            assert!(census_first(Method::ExecuteIndirect));
        }

        fn census_first(method: Method) -> bool {
            FIRST[method.index()].load(Ordering::Relaxed)
        }
    }
}

/// Sends one kind 8 attachment registration over the live queue.
///
/// The transport error is flattened to its text for the caller's named refusal
/// (the precise reason is logged there, never carried as a silent success).
#[cfg(windows)]
fn register_attachment_host(
    registration: &crate::resource::TextureTableRegistration,
) -> Result<(bool, Option<String>), String> {
    registration.send().map_err(|error| error.to_string())
}

/// The native submissions of a list finished by `Close`, each with the
/// root-argument plan its producer recorded, for the queue/bridge task to carry
/// over the wire.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn take_submissions(
    this: This,
) -> Vec<crate::native_metal::producer::RecordedSubmission> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    metal
        .as_mut()
        .map(|metal| metal.take_with_root_arguments())
        .unwrap_or_default()
}

/// Ordered native segments (submissions, wait conditions, and bottom-of-pipe
/// writes) of a list finished by `Close`, for the native queue FIFO.
#[cfg(any(windows, test))]
#[allow(dead_code)]
pub(crate) fn take_native_segments(
    this: This,
) -> Vec<crate::native_metal::producer::NativeSegment> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    metal
        .as_mut()
        .map(|metal| metal.take_segments())
        .unwrap_or_default()
}

/// Calls the native producer refused on this list so far.
///
/// A refused list submits nothing: `Close` returns the first refusal's
/// HRESULT and the batch the queue would carry is empty. The count lets the
/// queue attribute such a frame instead of reporting a silent gap; the refused
/// opcode itself is not retained anywhere readable (it lives in `MetalList`'s
/// private `failed` field), so the telemetry histogram cannot name it yet.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn metal_failures(this: This) -> u64 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    metal.as_ref().map(|metal| metal.failures()).unwrap_or(0)
}

/// The guest backing pins this list's native bindings hold, for the queue to
/// retire ([`crate::native_metal::bindings::GuestRangeResolver::retire`])
/// after the GPU completion that ran them.
///
/// A descriptor table served by the Cycle 47 cache contributes a lease word
/// instead of resolver pins: the cache holds one pin set per table and every
/// list that binds it names a lease. The words are returned unsplit, because
/// both the lease release and the resolver retirement have to wait for the
/// completion that ran the list (ADR-017: the reply follows commit, not
/// completion). `native_metal::queue` splits and retires them once the shared
/// page proves the submission retired.
#[cfg(windows)]
pub(crate) fn take_retained(this: This) -> Vec<u64> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    std::mem::take(&mut *list.metal_retained.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Retires the guest pins a finished native recording still holds.
///
/// [`take_retained`] returns the list's retained words: cached-table leases
/// and real resolver pins. Both must stay alive until the GPU finished the
/// recorded work. On the native path the version-3 reply is written after
/// `commit`, not completion (ADR-017), so `Reset` (which D3D12 titles perform
/// as soon as the list is submitted) cannot retire them. The words are held in
/// `native_metal::queue` behind the newest submitted sequence and released by
/// the fence poll that observes the shared page pass it.
///
/// The D3D12 reference host is synchronous (`ExecuteCommandLists` has run the
/// work before it returns), so it still retires at the same point.
#[cfg(windows)]
fn retire_list_pins(this: This) {
    let retained = take_retained(this);
    if retained.is_empty() {
        return;
    }
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        crate::native_metal::queue::hold_retained_after_last(&retained);
        return;
    }
    if let Some(resolver) = crate::native_metal::bindings::resolver() {
        let tokens = crate::native_metal::table_cache::split_retained(retained);
        crate::native_metal::bindings::retire_all(&*resolver, &tokens);
    }
}

/// Remembers pins a recorded native binding holds until the queue retires
/// them.
#[cfg(windows)]
fn retain_on_list(this: This, tokens: &[u64]) {
    if tokens.is_empty() || this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    list.metal_retained
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend_from_slice(tokens);
}

/// Refuses a native binding that could not be resolved, with the precise
/// reason in the log and a fixed operation name on the wire path.
#[cfg(windows)]
fn refuse_binding(this: This, why: &'static str, error: impl std::fmt::Display) {
    tracing::warn!(error = %error, "{why}");
    with_metal(this, |producer| producer.refuse(why, None));
}

/// Refuses a binding whose guest allocation the host has not registered.
///
/// The operation is expressible, so the title sees `E_FAIL`, not `E_NOTIMPL`:
/// nothing about the command list is unimplemented, the backing is simply not
/// visible to the host (no share file, no resolver range, or a refused kind 2).
#[cfg(windows)]
fn refuse_unregistered(this: This, why: &'static str, error: impl std::fmt::Display) {
    tracing::warn!(error = %error, "{why}");
    crate::native_metal::telemetry::note_registration_failure();
    with_metal(this, |_| {
        Err(crate::native_metal::producer::ProducerError::unregistered(why))
    });
}

/// Refuses a native binding whose guest range could not be resolved.
///
/// The operation is expressible; the guest address names no range the resolver
/// can pin, so the title sees `E_FAIL` (not `E_NOTIMPL`) with the exact
/// resolver error in the log.
#[cfg(windows)]
fn refuse_unresolved(this: This, why: &'static str, error: impl std::fmt::Display) {
    tracing::warn!(error = %error, "{why}");
    with_metal(this, |_| {
        Err(crate::native_metal::producer::ProducerError::unresolved(why))
    });
}

/// Maps a lazy first-bind registration refusal to the producer error a copy or
/// indirect call records.
///
/// A missing resolver or an unresolvable range is `ProducerError::unresolved`;
/// every other refusal (no share backing, a non-increasing id, a host refusal)
/// is `ProducerError::unregistered`, because the operation is expressible and
/// only the host-visible backing is missing. Both are `E_FAIL`; the reason is
/// logged, counted and returned to the title, never skipped or fallen back.
#[cfg(windows)]
fn registration_refusal(
    operation: &'static str,
    error: crate::native_metal::queue::BufferRegistrationError,
) -> crate::native_metal::producer::ProducerError {
    use crate::native_metal::producer::ProducerError;
    use crate::native_metal::queue::BufferRegistrationError;

    tracing::warn!(%error, "{operation}");
    match error {
        BufferRegistrationError::NoResolver | BufferRegistrationError::Unresolved { .. } => {
            ProducerError::unresolved(operation)
        }
        _ => {
            crate::native_metal::telemetry::note_registration_failure();
            ProducerError::unregistered(operation)
        }
    }
}

/// Why a compute root buffer view could not be resolved for recording.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, PartialEq, Eq)]
enum ComputeBindingRefusal {
    /// The resolver could not map the guest address to a share range.
    Unresolved(crate::native_metal::bindings::ResolveError),
    /// The host's kind 2 registry does not know the resolved allocation.
    Unregistered(String),
}

#[cfg(any(windows, test))]
impl ComputeBindingRefusal {
    /// The producer error the recording is refused with.
    ///
    /// Both cases are `E_FAIL`: the operation is expressible, the guest
    /// backing is what is missing.
    fn producer_error(&self, operation: &'static str) -> crate::native_metal::producer::ProducerError {
        match self {
            Self::Unresolved(_) => {
                crate::native_metal::producer::ProducerError::unresolved(operation)
            }
            Self::Unregistered(_) => {
                crate::native_metal::producer::ProducerError::unregistered(operation)
            }
        }
    }
}

/// Resolves a root CBV/SRV/UAV address, whether it names buffer storage or one
/// of this backend's live `vVIE` view records.
///
/// The call normally carries a GPU virtual address. A title may instead pass
/// the GPU descriptor handle of a CBV/SRV/UAV slot (the live vector-text
/// pipeline does): those bytes are a registry record, not buffer storage. A
/// record is authoritative exactly as it is for a descriptor-table slot, so it
/// resolves through the live-view registry to the range it references and is
/// never bound as its own storage. Everything else stays the existing page
/// window: an ordinary buffer address, and a title-written raw descriptor that
/// is not one of our records, keep their previous classification.
#[cfg(windows)]
fn resolve_root_view_address(
    this: This,
    resolver: &dyn crate::native_metal::bindings::GuestRangeResolver,
    slot: u16,
    address: u64,
    uav_operation: Option<&'static str>,
) -> Result<
    crate::native_metal::bindings::Resolved<victory_metal::wire_v3::RootBufferView>,
    crate::native_metal::bindings::ResolveError,
> {
    use crate::native_metal::bindings::{self, DescriptorSlot, ResolveError};

    let _ = this;
    let (address, length) = if crate::descriptor::tagged(address) {
        match descriptor_view_slot(crate::descriptor::view(address)) {
            DescriptorSlot::Live(_, binding) if binding.address != 0 && binding.len != 0 => {
                (binding.address, Some(binding.len))
            }
            DescriptorSlot::Unresolvable(why) => return Err(ResolveError::Invalid(why)),
            _ => return Err(ResolveError::Invalid(
                "a root view descriptor names no live buffer",
            )),
        }
    } else {
        (address, None)
    };
    if let Some(operation) = uav_operation {
        // A raw root descriptor carries only an address. Only its base
        // is known to belong to the view, even when the backing page is larger.
        bindings::guard_uav_range(operation, address, length.unwrap_or(1))?;
    }
    let resolved = match length {
        Some(length) => bindings::root_buffer_view(resolver, slot, address, length),
        None => bindings::root_buffer_view_page(resolver, slot, address),
    }?;
    if let (Some(operation), None) = (uav_operation, length) {
        note_gpu_write_shaped(operation, address, resolved.entry.length);
    }
    Ok(resolved)
}

/// Resolves and pins one compute root CBV/SRV/UAV and checks the host
/// registry.
///
/// The guest call carries only the GPU virtual address (the compute root
/// signature declares the extent), so the view covers the rest of the page
/// window the address resolves into, like the graphics path. `registered`
/// answers whether the allocation is visible to the host; a refusal retires the
/// pin the resolution took, so a refused call leaves no backing pinned.
#[cfg(any(windows, test))]
#[cfg_attr(not(test), allow(dead_code))]
fn resolve_compute_root_view(
    resolver: &dyn crate::native_metal::bindings::GuestRangeResolver,
    slot: u16,
    address: u64,
    registered: impl FnOnce(u64) -> Result<(), String>,
) -> Result<
    crate::native_metal::bindings::Resolved<victory_metal::wire_v3::RootBufferView>,
    ComputeBindingRefusal,
> {
    use crate::native_metal::bindings;
    let resolved = bindings::root_buffer_view_page(resolver, slot, address)
        .map_err(ComputeBindingRefusal::Unresolved)?;
    if let Err(why) = registered(resolved.entry.allocation_id) {
        bindings::retire_all(resolver, &resolved.tokens);
        return Err(ComputeBindingRefusal::Unregistered(why));
    }
    Ok(resolved)
}

/// Resolves and records a compute root CBV/SRV/UAV as a Wire v3 root buffer
/// view, pinning its guest backing until the queue retires the list.
///
/// A failed void setter marks the slot unavailable. A dispatch that uses it
/// reports the failure, while a list that never consumes the slot can close.
#[cfg(windows)]
fn bind_compute_root_view(this: This, slot: u32, address: u64, uav: bool) {
    use crate::native_metal::{bindings, queue};
    let Ok(slot) = u16::try_from(slot) else {
        with_metal(this, |p| {
            p.refuse(
                "SetComputeRoot*View: the root parameter slot does not fit the wire",
                Some(victory_metal::wire_v3::OP_SET_ROOT_BUFFER_VIEW),
            )
        });
        return;
    };
    let Some(resolver) = bindings::resolver() else {
        with_metal(this, |producer| {
            producer.set_unavailable_compute_view(
                slot,
                crate::native_metal::producer::ProducerError::unresolved(
                    "a compute root view needs the guest range resolver",
                ),
            );
            Ok(())
        });
        return;
    };
    let resolved = match resolve_root_view_address(
        this, &*resolver, slot, address, uav.then_some("UAV.root.compute"),
    ) {
        Ok(resolved) => resolved,
        Err(error) => {
            let backing_table = if address == 0 {
                "none"
            } else {
                crate::resource::guest_range_branch(address, 1).name()
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                uav,
                slot,
                backing_table,
                allocation_event = ?crate::guest_va::allocation_event(address as usize),
                error = %error,
                "a compute root view could not be resolved"
            );
            let refusal = ComputeBindingRefusal::Unresolved(error);
            with_metal(this, |producer| {
                producer.set_unavailable_compute_view(
                    slot,
                    refusal.producer_error("a compute root view could not be resolved"),
                );
                Ok(())
            });
            return;
        }
    };
    if let Err(error) = queue::register_allocation_entry(resolved.entry.allocation_id) {
        bindings::retire_all(&*resolver, &resolved.tokens);
        tracing::warn!(
            %error,
            "a compute root view's allocation is not registered with the host"
        );
        crate::native_metal::telemetry::note_registration_failure();
        let refusal = ComputeBindingRefusal::Unregistered(error.to_string());
        with_metal(this, |producer| {
            producer.set_unavailable_compute_view(
                slot,
                refusal.producer_error(
                    "a compute root view's allocation is not registered with the host",
                ),
            );
            Ok(())
        });
        return;
    }
    let (view, tokens) = resolved.into_parts();
    let mut recorded = None;
    with_metal(this, |producer| {
        let result = producer.set_compute_root_buffer_view_at(
            view,
            victory_shader::emit::ROOT_CBV_SPACE as u16,
        );
        if result.is_ok() {
            producer.record_user_data_view(
                crate::native_metal::producer::RootSignatureStage::Compute,
                slot,
                address,
            );
        }
        recorded = Some(result.is_ok());
        result
    });
    match recorded {
        Some(true) => retain_on_list(this, &tokens),
        _ => bindings::retire_all(&*resolver, &tokens),
    }
}

/// Resolves and records a graphics root CBV/SRV/UAV as a Wire v3 root buffer
/// view, pinning its guest backing until the queue retires the list.
///
/// The guest call carries only the GPU virtual address (the root signature
/// declares the extent), so the view covers the rest of the page window the
/// address resolves into. The Wire root view's offset is the exact
/// in-allocation byte offset of the address; the host binds that offset.
#[cfg(windows)]
fn bind_graphics_root_view(this: This, slot: u32, address: u64, uav: bool) {
    use crate::native_metal::bindings;
    let Ok(slot) = u16::try_from(slot) else {
        crate::native_metal::telemetry::note_graphics_root_argument_dropped();
        refuse_binding(
            this,
            "a root view slot does not fit the wire",
            "slot exceeds 65535",
        );
        return;
    };
    let Some(resolver) = bindings::resolver() else {
        crate::native_metal::telemetry::note_graphics_root_argument_dropped();
        refuse_binding(
            this,
            "a root view needs the guest range resolver",
            "VICTORY_BACKEND=metal without the xmem share resolver",
        );
        return;
    };
    let resolved = match resolve_root_view_address(
        this, &*resolver, slot, address, uav.then_some("UAV.root.graphics"),
    ) {
        Ok(resolved) => resolved,
        Err(error) => {
            crate::native_metal::telemetry::note_graphics_root_argument_dropped();
            refuse_binding(this, "a root view could not be resolved", error);
            return;
        }
    };
    let (view, tokens) = resolved.into_parts();
    if let Err(error) = crate::native_metal::queue::register_allocation_entry(view.allocation_id) {
        crate::native_metal::telemetry::note_graphics_root_argument_dropped();
        bindings::retire_all(&*resolver, &tokens);
        refuse_unregistered(
            this,
            "a root view's allocation is not registered with the host",
            error,
        );
        return;
    }
    let mut recorded = None;
    with_metal(this, |producer| {
        let result = producer.set_graphics_root_buffer_view_at(
            view,
            victory_shader::emit::ROOT_CBV_SPACE as u16,
        );
        if result.is_ok() {
            producer.record_user_data_view(
                crate::native_metal::producer::RootSignatureStage::Graphics,
                slot,
                address,
            );
        }
        recorded = Some(result.is_ok());
        result
    });
    match recorded {
        Some(true) => {
            crate::native_metal::telemetry::note_graphics_root_argument_recorded();
            let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::DescRetain);
            retain_on_list(this, &tokens);
        }
        Some(false) => {
            crate::native_metal::telemetry::note_graphics_root_argument_dropped();
            bindings::retire_all(&*resolver, &tokens);
        }
        None => bindings::retire_all(&*resolver, &tokens),
    }
}

/// Records the `StrideInBytes` values of one `IASetVertexBuffers` call for the
/// ADR-061 guest layout encoder.
///
/// D3D12 states a vertex buffer's stride only here, while the guest builds its
/// `VMVD` v2 layout at pipeline creation — usually after the streams are bound.
/// A zero stride is "not stated" (D3D12's null form), so it stays unknown: the
/// encoder sends zero for that slot and the host counts it rather than
/// inventing a packed stride.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn record_vertex_strides(start_slot: u32, strides: &[u32]) {
    let observed: Vec<Option<u32>> = strides
        .iter()
        .map(|stride| (*stride != 0).then_some(*stride))
        .collect();
    crate::native_metal::state::note_vertex_buffer_strides(start_slot, &observed);
}

/// Records a null `IASetVertexBuffers`: D3D12's legal unbind of `count` slots.
fn clear_vertex_strides(start_slot: u32, count: u32) {
    let count = usize::try_from(count)
        .unwrap_or(0)
        .min(crate::native_metal::state::VERTEX_SLOTS);
    let cleared = vec![None; count];
    crate::native_metal::state::note_vertex_buffer_strides(start_slot, &cleared);
}

/// Resolves and records a title list's vertex buffers, pinning their backing.
///
/// Each view's GPU virtual address goes through the `GuestRangeResolver` seam,
/// so the wire carries the share allocation id, generation and exact offset
/// instead of the address. The host validates every binding against its kind 2
/// registry at execution, so an allocation that is not registered is refused
/// here (and its pins released) rather than producing a submission the host
/// must reject: no silent skip and no D3DMetal fallback.
#[cfg(windows)]
fn bind_vertex_buffers(this: This, start: u32, views: &[MetalVertexView]) {
    use crate::native_metal::{bindings, queue};
    // The guest's own call is recorded before any refusal: the layout encoder
    // must see the stride the title stated, not just the ones this host could
    // resolve.
    let strides: Vec<u32> = views.iter().map(|view| view.stride).collect();
    record_vertex_strides(start, &strides);
    let Some(resolver) = bindings::resolver() else {
        refuse_binding(
            this,
            "a vertex buffer needs the guest range resolver",
            "VICTORY_BACKEND=metal without the xmem share resolver",
        );
        return;
    };
    let mut entries = Vec::with_capacity(views.len());
    let mut tokens = Vec::new();
    for view in views {
        let resolved = match bindings::vertex_buffer(
            &*resolver,
            view.address,
            u64::from(view.size),
            view.stride,
        ) {
            Ok(resolved) => resolved,
            Err(error) => {
                bindings::retire_all(&*resolver, &tokens);
                refuse_binding(this, "a vertex buffer could not be resolved", error);
                return;
            }
        };
        let (entry, mut held) = resolved.into_parts();
        if let Err(error) = queue::register_allocation_entry(entry.allocation_id) {
            bindings::retire_all(&*resolver, &held);
            bindings::retire_all(&*resolver, &tokens);
            refuse_unregistered(
                this,
                "a vertex buffer's allocation is not registered with the host",
                error,
            );
            return;
        }
        entries.push(entry);
        tokens.append(&mut held);
    }
    let mut recorded = None;
    with_metal(this, |producer| {
        let result = producer.set_vertex_buffers_bound(start, &entries);
        recorded = Some(result.is_ok());
        result
    });
    match recorded {
        Some(true) => retain_on_list(this, &tokens),
        _ => bindings::retire_all(&*resolver, &tokens),
    }
}

/// Resolves and records a title list's index buffer (`IASetIndexBuffer`).
#[cfg(windows)]
fn bind_index_buffer(this: This, address: u64, len: u64, format: u32) {
    use crate::native_metal::{bindings, producer, queue};
    let index_format = match producer::index_format(format) {
        Ok(index_format) => index_format,
        Err(error) => {
            with_metal(this, |_| Err(error));
            return;
        }
    };
    let Some(resolver) = bindings::resolver() else {
        refuse_binding(
            this,
            "an index buffer needs the guest range resolver",
            "VICTORY_BACKEND=metal without the xmem share resolver",
        );
        return;
    };
    let resolved = match bindings::index_buffer(&*resolver, address, len, index_format) {
        Ok(resolved) => resolved,
        Err(error) => {
            refuse_binding(this, "an index buffer could not be resolved", error);
            return;
        }
    };
    let (entry, tokens) = resolved.into_parts();
    if let Err(error) = queue::register_allocation_entry(entry.allocation_id) {
        bindings::retire_all(&*resolver, &tokens);
        refuse_unregistered(
            this,
            "an index buffer's allocation is not registered with the host",
            error,
        );
        return;
    }
    let mut recorded = None;
    with_metal(this, |producer| {
        let result = producer.set_index_buffer_bound(entry);
        recorded = Some(result.is_ok());
        result
    });
    match recorded {
        Some(true) => retain_on_list(this, &tokens),
        _ => bindings::retire_all(&*resolver, &tokens),
    }
}

/// The active descriptor heaps a list bound, if it ever called
/// `SetDescriptorHeaps` (ADR-064).
///
/// `None` means the list never bound a heap, so root descriptor tables keep
/// the live-slot registry fallback. `Some` is authoritative: a table outside
/// those heaps is refused by name instead of silently falling back.
#[cfg(windows)]
fn active_descriptor_heaps(this: This) -> Option<victory_metal::wire_v3::DescriptorHeapsV3> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    metal.as_ref()?.producer().descriptor_heaps().copied()
}

/// Classifies one descriptor from its raw RDNA 2 bytes (ADR-064).
#[cfg(windows)]
fn raw_descriptor_slot(
    samplers: bool,
    words: &[u32; 8],
) -> crate::native_metal::bindings::DescriptorSlot {
    if samplers {
        crate::native_metal::bindings::rdna2_sampler_descriptor_slot(&[
            words[0], words[1], words[2], words[3],
        ])
    } else {
        crate::native_metal::bindings::rdna2_view_descriptor_slot(words)
    }
}

/// The honest bounds of one slot read: `(samplers, stride)` for a heap the
/// list bound, `None` for a lookup in the heaps the process tracks.
#[cfg(windows)]
type BoundHeap = Option<(bool, u32)>;

/// Reads the raw RDNA 2 bytes of one descriptor of a bound heap.
///
/// The heap enumerator proved `handle` is a whole-stride descriptor inside
/// the heap, whose memory lives while the list records, so the read never
/// passes the descriptor.
#[cfg(windows)]
fn bound_heap_words(stride: u32, handle: u64) -> [u32; 8] {
    let words = (stride as usize / 4).clamp(1, 8);
    let mut raw = [0u32; 8];
    // SAFETY: see the function comment.
    raw[..words]
        .copy_from_slice(unsafe { std::slice::from_raw_parts(handle as *const u32, words) });
    raw
}

/// One descriptor slot in the ADR-064 follow-up's order: this backend's
/// live-slot record, then the raw RDNA 2 descriptor the title wrote in the
/// heap that holds it, then empty.
///
/// `bound` names the heap the list itself bound, when it bound one; without
/// it the handle is looked up in the shader-visible heaps this process
/// tracks, so a table bound on a list that never recorded
/// `SetDescriptorHeaps` still resolves its console bytes instead of reading
/// `Empty`.
#[cfg(windows)]
fn read_descriptor_slot(
    bound: BoundHeap,
    handle: u64,
) -> crate::native_metal::bindings::ResolvedSlot {
    use crate::native_metal::bindings;
    bindings::resolve_descriptor_slot(
        handle,
        |slot| crate::descriptor::tagged(slot).then(|| descriptor_slot(slot)),
        |slot| match bound {
            Some((samplers, stride)) => {
                Some(raw_descriptor_slot(samplers, &bound_heap_words(stride, slot)))
            }
            None => crate::descriptor::tracked_descriptor(slot)
                .map(|(samplers, words)| raw_descriptor_slot(samplers, &words)),
        },
    )
}

/// Enumerates one root descriptor table: from the active heaps when the list
/// bound any, then from the heaps this process tracks, through the live-slot
/// registry as the last resort (ADR-064).
///
/// `heaps` is the list's active heap set, read once by the caller: the same
/// value keys the descriptor-table cache, so a table enumerated from one heap
/// set is never served a resolution of another (and the producer lock is taken
/// once per bind, not twice).
///
/// `stage` only names the caller in the first-slot census.
#[cfg(windows)]
fn enumerate_table_run(
    handle: u64,
    stage: &'static str,
    heaps: Option<victory_metal::wire_v3::DescriptorHeapsV3>,
) -> Result<
    crate::native_metal::bindings::TypedDescriptorTableRun,
    crate::native_metal::bindings::TableRunError,
> {
    use crate::native_metal::bindings::{self, TableRunError};

    // The heap this list bound, when it bound one. A base outside those heaps
    // stays a named refusal (ADR-064): the title named heaps, and this handle
    // is not among them.
    let mut bound: BoundHeap = None;
    let mut samplers = false;
    let heap = match heaps {
        Some(heaps) => {
            let Some((heap, is_samplers)) = bindings::heap_for_handle(&heaps, handle) else {
                crate::native_metal::telemetry::note_named_refusal(
                    "a descriptor table base is outside the active descriptor heaps",
                );
                return Err(TableRunError::OutsideHeap { handle });
            };
            bound = Some((is_samplers, heap.stride));
            samplers = is_samplers;
            Some(heap)
        }
        // No heap on the list: the descriptor may still sit in a
        // shader-visible heap this process tracks (the title's own bytes,
        // the ADR-064 follow-up), so classify from its geometry before falling
        // back to the live-slot registry. Its slots are read through
        // `descriptor::tracked_descriptor`, which finds the live heap per
        // slot instead of trusting a snapshot.
        None => crate::descriptor::tracked_heap(handle).map(|tracked| {
            samplers = tracked.samplers;
            victory_metal::wire_v3::DescriptorHeapRefV3 {
                // Only the geometry is read here; the wire identity belongs
                // to the `SetDescriptorHeaps` command this list never
                // recorded.
                allocation_id: tracked.start,
                generation: 1,
                offset: 0,
                gpu_base: tracked.start,
                stride: tracked.stride,
                count: tracked.count,
                active: true,
            }
        }),
    };
    let Some(heap) = heap else {
        // No heap names this handle: the live-slot registry is the last
        // resort, exactly as before ADR-064.
        let mut first = true;
        return bindings::enumerate_descriptor_table_typed(handle, |slot| {
            let resolved = read_descriptor_slot(None, slot);
            if first {
                first = false;
                table_slot_census::note(stage, resolved.source, resolved.slot);
                #[cfg(all(windows, feature = "diagnostics"))]
                audit_table_first_slot(handle, &resolved.slot);
            }
            resolved.slot
        });
    };
    let mut first = true;
    bindings::enumerate_descriptor_table_in_heap(
        handle,
        &heap,
        samplers,
        // The root signature's table size is not tracked on this path; the
        // run then covers the rest of the heap, never stopping at the first
        // empty descriptor.
        None,
        |slot| {
            let resolved = read_descriptor_slot(bound, slot);
            if first {
                first = false;
                table_slot_census::note(stage, resolved.source, resolved.slot);
                #[cfg(all(windows, feature = "diagnostics"))]
                audit_table_first_slot(handle, &resolved.slot);
            }
            resolved.slot
        },
    )
}

/// Cycle 39 audit: the first descriptor of each distinct table run the title
/// binds (by kind and record contents, so per-frame handle moves do not
/// repeat), its resolved guest range and the first 64-byte records of that
/// range. Off by default, bounded to 32 distinct tables.
#[cfg(all(windows, feature = "diagnostics"))]
fn audit_table_first_slot(
    handle: u64,
    slot: &crate::native_metal::bindings::DescriptorSlot,
) {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_none() {
        return;
    }
    use crate::native_metal::bindings::DescriptorSlot;
    let (line, token) = match slot {
        DescriptorSlot::Live(kind, view) => {
            let mut line = format!(
                "c39b1024 table handle={handle:#x} kind={kind:?} address={:#x} len={:#x}",
                view.address, view.len
            );
            let mut token = format!("live:{kind:?}:{:#x}:", view.len);
            let readable = usize::try_from(view.len.min(4 * 64)).unwrap_or(0);
            if readable > 0 && view.address != 0 {
                // SAFETY: the guest's own title memory, bounded to the view.
                let bytes = unsafe {
                    std::slice::from_raw_parts(view.address as *const u8, readable)
                };
                for record in 0..4u64 {
                    let off = (record * 64) as usize;
                    if off + 64 > readable {
                        break;
                    }
                    let dwords: Vec<u32> = bytes[off..off + 64]
                        .chunks_exact(4)
                        .take(16)
                        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                        .collect();
                    let text: Vec<String> =
                        dwords.iter().map(|w| format!("{w:#010x}")).collect();
                    line.push_str(&format!(" rec{record}=[{}]", text.join(",")));
                    token.push_str(&format!("|{}", text.join(",")));
                }
            }
            (line, token)
        }
        DescriptorSlot::Texture(kind, address) => (
            format!("c39b1024 table handle={handle:#x} kind={kind:?} texture={address:#x}"),
            "texture".to_string(),
        ),
        DescriptorSlot::Sampler(sampler) => (
            format!("c39b1024 table handle={handle:#x} sampler={sampler:#x}"),
            "sampler".to_string(),
        ),
        DescriptorSlot::Empty => (
            format!("c39b1024 table handle={handle:#x} empty"),
            "empty".to_string(),
        ),
        DescriptorSlot::Unresolvable(why) => (
            format!("c39b1024 table handle={handle:#x} unresolvable:{why}"),
            format!("unresolvable:{why}"),
        ),
    };
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 32 || seen.iter().any(|known| *known == token) {
            return;
        }
        seen.push(token);
    }
    eprintln!("{line}");
}

/// Records the title's `SetDescriptorHeaps` on the native producer (ADR-064).
///
/// Each non-null heap is classified by its D3D12 kind and forwarded with the
/// backing identity the guest knows (the share allocation when the descriptor
/// memory is shared, otherwise the heap's own start address and generation
/// `1`), the guest GPU handle base, its descriptor stride and count, and the
/// active flag. A null slot is a legal unbind and leaves that kind unbound; a
/// heap with no stride or count is a counted, named refusal.
#[cfg(windows)]
fn record_active_heaps(this: This, heaps: &[This]) {
    use victory_metal::wire_v3::DescriptorHeapsV3;

    let mut set = DescriptorHeapsV3::default();
    for &handle in heaps {
        if handle.is_null() {
            // Counted by the existing heap-binding census; both kinds stay
            // unbound for this call.
            continue;
        }
        let heap = crate::descriptor::heap(handle);
        let Some(stride) = heap.descriptor_stride() else {
            crate::native_metal::telemetry::note_named_refusal(
                "a bound descriptor heap has no descriptor stride",
            );
            continue;
        };
        let count = heap.descriptor_count();
        if stride == 0 || count == 0 {
            crate::native_metal::telemetry::note_named_refusal(
                "a bound descriptor heap has no descriptors",
            );
            continue;
        }
        let start = heap.start;
        let samplers = heap.samplers();
        // Only CBV_SRV_UAV (32-byte views) and sampler (16-byte) heaps are
        // expressible: a render-target or depth heap is a named refusal, never
        // forwarded as a view heap.
        if !samplers && u64::from(stride) != crate::native_metal::bindings::VIEW_DESCRIPTOR_INCREMENT
        {
            crate::native_metal::telemetry::note_named_refusal(
                "a bound descriptor heap is not a CBV_SRV_UAV or sampler heap",
            );
            continue;
        }
        if samplers && u64::from(stride) != crate::native_metal::bindings::SAMPLER_DESCRIPTOR_INCREMENT
        {
            crate::native_metal::telemetry::note_named_refusal(
                "a bound sampler heap has a non-sampler descriptor stride",
            );
            continue;
        }
        if samplers {
            set.sampler = Some(crate::native_metal::bindings::descriptor_heap_reference(
                start, stride, count, None,
            ));
            continue;
        }
        // Resolve once, then register exactly what resolved. The identity line
        // below reports all three facts the attribution needs: whether the
        // heap start resolves, whether any enumerated mapping contains it, and
        // whether a kind-2 registration ran (and why it was refused).
        let resolution = crate::native_metal::bindings::resolver()
            .map(|resolver| resolver.resolve(start, 1));
        let resolved = resolution
            .as_ref()
            .and_then(|result| result.as_ref().ok())
            .filter(|range| range.allocation_id != 0 && range.generation != 0)
            .copied();
        let registration = resolved
            .map(|range| crate::native_metal::queue::register_resolved_range(&range));
        if resolved.is_none() || registration.as_ref().is_some_and(|result| result.is_err()) {
            note_heap_identity_refusal(
                this,
                start,
                stride,
                count,
                samplers,
                resolution.as_ref(),
                resolved.as_ref(),
                registration.as_ref(),
            );
        }
        let reference = crate::native_metal::bindings::descriptor_heap_reference(
            start,
            stride,
            count,
            resolved,
        );
        set.cbv_srv_uav = Some(reference);
    }
    with_metal(this, |producer| producer.set_descriptor_heaps(set));
}

/// Bound on the identity lines a boot prints for a heap the share resolver
/// could not prove.
#[cfg(windows)]
const HEAP_IDENTITY_LINES: u32 = 8;

/// Counts one bound heap whose descriptor memory the share resolver could not
/// prove or whose resolved allocation could not be registered, and prints its
/// identity words for the first few.
///
/// This is the guest half of the whole-heap attribution: the host only sees the
/// wire identity, so the guest must say whether the range resolved at all, why
/// not, whether any host-visible mapping contains the heap start, and whether
/// a kind-2 registration ran and why it was refused. No descriptor byte and no
/// title name is ever printed.
#[cfg(windows)]
fn note_heap_identity_refusal(
    this: This,
    start: u64,
    stride: u32,
    count: u32,
    samplers: bool,
    resolution: Option<
        &Result<
            crate::native_metal::bindings::GuestRange,
            crate::native_metal::bindings::ResolveError,
        >,
    >,
    resolved: Option<&crate::native_metal::bindings::GuestRange>,
    registration: Option<
        &Result<(), crate::native_metal::queue::BufferRegistrationError>,
    >,
) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static LINES: AtomicU32 = AtomicU32::new(0);
    if LINES.fetch_add(1, Ordering::Relaxed) >= HEAP_IDENTITY_LINES {
        return;
    }
    let (mut list_id, mut list_generation) = (0u64, 0u32);
    let _ = with_metal(this, |producer| {
        let identity = producer.identity();
        list_id = identity.list_id;
        list_generation = identity.list_generation;
        Ok(())
    });
    let kind = if samplers { "sampler" } else { "resource" };
    let (resolved_word, resolver_reason) = match resolution {
        None => (
            "no_resolver",
            "no guest range resolver is installed".to_owned(),
        ),
        Some(Err(error)) => ("no", error.to_string()),
        Some(Ok(range)) if range.allocation_id == 0 || range.generation == 0 => (
            "zero_identity",
            format!(
                "resolved to a zero identity id={} generation={}",
                range.allocation_id, range.generation
            ),
        ),
        Some(Ok(_)) => ("yes", "resolved".to_owned()),
    };
    let (mappings, containing) = match crate::native_metal::bindings::resolver() {
        None => (0usize, 0u64),
        Some(resolver) => {
            let mappings = resolver.mappings();
            let containing = mappings
                .iter()
                .find(|mapping| {
                    start >= mapping.guest_address
                        && start < mapping.guest_address.saturating_add(mapping.length)
                })
                .map(|mapping| mapping.allocation_id)
                .unwrap_or(0);
            (mappings.len(), containing)
        }
    };
    let (registration_word, registration_class, registration_reason) = match registration {
        None => ("not_attempted", "none", "none".to_owned()),
        Some(Ok(())) => ("accepted", "none", "none".to_owned()),
        Some(Err(error)) => {
            let class = crate::native_metal::queue::heap_registration_refusals::class(error);
            crate::native_metal::queue::heap_registration_refusals::note(class);
            (
                "refused",
                crate::native_metal::queue::heap_registration_refusals::NAMES[class],
                format!("{error:?}"),
            )
        }
    };
    let allocation_id = resolved.map(|range| range.allocation_id).unwrap_or(0);
    let provisional = resolved.is_none();
    eprintln!(
        "victory-gpu: heap_identity kind={kind} start={start:#x} stride={stride} \
         count={count} list={list_id} list_generation={list_generation} \
         resolved={resolved_word} allocation_id={allocation_id:#x} \
         resolver_reason={resolver_reason:?} mappings={mappings} \
         containing_allocation={containing:#x} registration={registration_word} \
         registration_class={registration_class} registration_reason={registration_reason:?} \
         provisional={provisional}"
    );
}

/// One descriptor slot as the guest's descriptor memory describes it.
///
/// The slot record (`[tag, index, generation]`) is read at `handle`; a slot
/// that holds no live view is [`DescriptorSlot::Empty`], while a live view this
/// backend cannot put in a table entry is [`DescriptorSlot::Unresolvable`] so
/// the enumeration can stop there instead of mis-reading the next slot.
///
/// The entry shape follows the resource the descriptor names, never the root
/// parameter alone: a buffer SRV/UAV becomes a buffer range, a texture SRV/UAV
/// names the texture's registered handle (registering it as a sampled texture
/// when the session has not seen it), and a sampler names the sampler handle
/// the guest content registry derived.
#[cfg(windows)]
fn descriptor_slot(handle: u64) -> crate::native_metal::bindings::DescriptorSlot {
    descriptor_view_slot(crate::descriptor::view(handle))
}

#[cfg(windows)]
pub(crate) fn descriptor_view_slot(
    view: Option<crate::descriptor::ViewPin>,
) -> crate::native_metal::bindings::DescriptorSlot {
    use crate::descriptor::View;
    use crate::native_metal::bindings::{DescriptorSlot, GuestBinding};
    use victory_metal::wire_v3::DescriptorKind;

    let Some(view) = view else {
        return DescriptorSlot::Empty;
    };
    match &*view {
        View::Constant(address, size) => {
            if *address == 0 || *size == 0 {
                return DescriptorSlot::Unresolvable("a constant buffer descriptor is null");
            }
            DescriptorSlot::Live(
                DescriptorKind::Cbv,
                GuestBinding {
                    address: *address,
                    len: u64::from(*size),
                },
            )
        }
        View::Shader(resource, described) => {
            // The view's own first element, extended to the resource's real
            // end. A translated shader may index past `NumElements` (the
            // console reads the underlying resource), so a table that carried
            // only the declared `NumElements * element` bytes stops the
            // shader short of the records it reads. `translated_buffer_span`
            // bounds the reach by the resource itself, never a constant, and
            // keeps the `FirstElement` offset.
            if let Some(words) = described
                && let Some((base, resource_len)) =
                    crate::resource::buffer_bytes(*resource as This)
                && !base.is_null()
                && resource_len != 0
                && let Some(span) = crate::descriptor::translated_buffer_span(words, resource_len)
                && let Some(address) = (base as u64).checked_add(span.offset)
                && span.len != 0
            {
                crate::descriptor::note_translated_buffer_span(&span);
                #[cfg(all(windows, feature = "diagnostics"))]
                audit_native_view(&view, Some((address, span.len)));
                return DescriptorSlot::Live(
                    DescriptorKind::Srv,
                    GuestBinding { address, len: span.len },
                );
            }
            // No decodable buffer description: the reference path's own range
            // (its first element and element count) stays the answer, and a
            // texture view falls through to the resource's full range.
            if let Some((address, len)) = crate::descriptor::host::buffer_range(&*view)
                && address != 0
                && len != 0
            {
                let native = Some((address, len));
                #[cfg(all(windows, feature = "diagnostics"))]
                audit_native_view(&view, native);
                return DescriptorSlot::Live(
                    DescriptorKind::Srv,
                    GuestBinding { address, len },
                );
            }
            let native = buffer_entry(*resource, DescriptorKind::Srv);
            #[cfg(all(windows, feature = "diagnostics"))]
            audit_native_view(&view, native.as_ref().ok().map(|(_, b)| (b.address, b.len)));
            match native {
                Ok((kind, binding)) => DescriptorSlot::Live(kind, binding),
                Err(_) => match texture_entry(*resource, 0) {
                    Ok(handle) => DescriptorSlot::Texture(DescriptorKind::Srv, handle),
                    Err(why) => DescriptorSlot::Unresolvable(why),
                },
            }
        }
        View::Unordered(resource, _, _) => {
            if let Some((address, len)) = crate::descriptor::host::buffer_range(&*view)
                && address != 0
                && len != 0
            {
                let native = Some((address, len));
                #[cfg(all(windows, feature = "diagnostics"))]
                audit_native_view(&view, native);
                return DescriptorSlot::Live(
                    DescriptorKind::Uav,
                    GuestBinding { address, len },
                );
            }
            let native = buffer_entry(*resource, DescriptorKind::Uav);
            #[cfg(all(windows, feature = "diagnostics"))]
            audit_native_view(&view, native.as_ref().ok().map(|(_, b)| (b.address, b.len)));
            match native {
                Ok((kind, binding)) => DescriptorSlot::Live(kind, binding),
                Err(_) => match texture_entry(*resource, 3) {
                    Ok(handle) => DescriptorSlot::Texture(DescriptorKind::Uav, handle),
                    Err(why) => DescriptorSlot::Unresolvable(why),
                },
            }
        }
        View::Sampler(words) => match sampler_entry(words) {
            Ok(handle) => DescriptorSlot::Sampler(handle),
            Err(why) => DescriptorSlot::Unresolvable(why),
        },
        View::ConsoleSampler(_) => DescriptorSlot::Unresolvable(
            "a console sampler descriptor has no D3D12-to-Metal mapping",
        ),
        View::Placed(unordered, resource, desc) => {
            placed_slot(*unordered, resource, desc, register_texture_handle)
        }
    }
}

/// Cycle 39 audit: compare the guest buffer range the native path carries for
/// a view (`buffer_entry`, the resource base and full length) with the range
/// the view itself names (`buffer_range`, `FirstElement` and element count
/// applied). A difference means the translated table entry is offset by the
/// view's first element. Off by default, bounded.
#[cfg(all(windows, feature = "diagnostics"))]
fn audit_native_view(
    view: &crate::descriptor::View,
    native: Option<(u64, u64)>,
) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static LINES: AtomicU32 = AtomicU32::new(0);
    if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_none() {
        return;
    }
    let range = crate::descriptor::host::buffer_range(&*view);
    let differs = match (native, range) {
        (Some((address, len)), Some((range_address, range_len))) => {
            address != range_address || len != range_len
        }
        _ => false,
    };
    let ordinal = LINES.fetch_add(1, Ordering::Relaxed);
    let interesting = native.is_some() || range.is_some();
    if ordinal >= 32 {
        return;
    }
    if !interesting && ordinal >= 8 {
        return;
    }
    eprintln!(
        "c39b1024 view native={native:?} range={range:?} differs={differs}"
    );
}

/// ADR-040's placed-view census: two fixed resolution counters, never one per
/// view. A refusal goes through the existing named-refusal census
/// ([`crate::native_metal::telemetry::note_named_refusal`]) under its own
/// static string, so a boot can compare the two totals.
#[cfg(any(windows, test))]
mod placed_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// A placed buffer view resolved to a guest buffer range.
    pub(super) const BUFFER_RESOLVED: usize = 0;
    /// A placed texture view resolved to a registered host handle.
    pub(super) const TEXTURE_RESOLVED: usize = 1;

    static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// Counts one placed resolution and logs the whole census at the first
    /// one and at each power of two after it: bounded log volume, and enough
    /// for a boot to show the refused tables became resolutions.
    pub(super) fn note(outcome: usize) {
        let count = COUNTS[outcome].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            let [buffers, textures] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
            tracing::info!(
                placed_buffer_resolved = buffers,
                placed_texture_resolved = textures,
                "placed view census"
            );
        }
    }

    #[cfg(test)]
    pub(super) fn counts() -> [u64; 2] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }

    #[cfg(test)]
    pub(super) fn reset() {
        for count in &COUNTS {
            count.store(0, Relaxed);
        }
    }
}

/// The ADR-064 follow-up's first-slot census: which source named the base
/// slot of each descriptor table a list enumerated, and what that slot was.
///
/// A boot that refused 4,135 compute tables as empty needs one bounded line
/// that says whether their bytes were ever classified: `registry` means this
/// backend's own record named the slot, `heap_bytes` means the title's raw
/// RDNA 2 descriptor did, `untracked` means neither — and only then is
/// `empty` a statement about the table rather than about the lookup. Counters
/// are two fixed sets (one per stage), printed at the first table and at each
/// power of two after it.
#[cfg(any(windows, test))]
mod table_slot_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::native_metal::bindings::{DescriptorSlot, SlotSource};

    /// The live-slot registry named the first slot.
    pub(super) const REGISTRY: usize = 0;
    /// The slot's raw RDNA 2 bytes in a heap named it.
    pub(super) const HEAP_BYTES: usize = 1;
    /// No record and no tracked heap covered the handle.
    pub(super) const UNTRACKED: usize = 2;
    /// The first slot is genuinely empty (zero bytes, or no live record).
    pub(super) const EMPTY: usize = 3;
    /// The first slot carries bits this backend cannot name.
    pub(super) const UNRESOLVABLE: usize = 4;
    /// A buffer entry began the table.
    pub(super) const BUFFERS: usize = 5;
    /// A texture address began the table.
    pub(super) const TEXTURES: usize = 6;
    /// A sampler handle began the table.
    pub(super) const SAMPLERS: usize = 7;
    const FIELDS: usize = 8;

    static COMPUTE: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];
    static GRAPHICS: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];
    static TABLES: AtomicU64 = AtomicU64::new(0);

    /// Counts one table's first slot and logs the census when due.
    pub(super) fn note(stage: &'static str, source: SlotSource, slot: DescriptorSlot) {
        let counts = if stage == "compute" {
            &COMPUTE
        } else {
            &GRAPHICS
        };
        let field = match source {
            SlotSource::Registry => REGISTRY,
            SlotSource::HeapBytes => HEAP_BYTES,
            SlotSource::Untracked => UNTRACKED,
        };
        counts[field].fetch_add(1, Relaxed);
        let outcome = match slot {
            DescriptorSlot::Empty => Some(EMPTY),
            DescriptorSlot::Unresolvable(_) => Some(UNRESOLVABLE),
            DescriptorSlot::Live(..) => Some(BUFFERS),
            DescriptorSlot::Texture(..) => Some(TEXTURES),
            DescriptorSlot::Sampler(_) => Some(SAMPLERS),
        };
        if let Some(outcome) = outcome {
            counts[outcome].fetch_add(1, Relaxed);
        }
        let tables = TABLES.fetch_add(1, Relaxed) + 1;
        if tables.is_power_of_two() {
            tracing::info!(
                compute = %summary(&COMPUTE),
                graphics = %summary(&GRAPHICS),
                "descriptor table first-slot census"
            );
        }
    }

    fn summary(counts: &[AtomicU64; FIELDS]) -> String {
        let [registry, heap_bytes, untracked, empty, unresolvable, buffers, textures, samplers] =
            std::array::from_fn(|i| counts[i].load(Relaxed));
        format!(
            "registry={registry} heap_bytes={heap_bytes} untracked={untracked} empty={empty} \
             unresolvable={unresolvable} buffers={buffers} textures={textures} samplers={samplers}"
        )
    }

    #[cfg(test)]
    pub(super) fn counts(stage: &'static str) -> [u64; FIELDS] {
        let counts = if stage == "compute" {
            &COMPUTE
        } else {
            &GRAPHICS
        };
        std::array::from_fn(|i| counts[i].load(Relaxed))
    }
}

/// The resource-description dimension of a buffer
/// (`D3D12_RESOURCE_DIMENSION_BUFFER`).
#[cfg(any(windows, test))]
const PLACED_BUFFER: u32 = 1;

/// A placed view's named refusal: counted under its own string in the
/// existing refusal census, never returned as a generic one.
#[cfg(any(windows, test))]
fn refuse_placed(why: &'static str) -> crate::native_metal::bindings::DescriptorSlot {
    crate::native_metal::telemetry::note_named_refusal(why);
    crate::native_metal::bindings::DescriptorSlot::Unresolvable(why)
}

/// Resolves one placed view (ADR-040) to a guest buffer range or a registered
/// host texture handle.
///
/// A placed view names no resource object, so its bytes come from the words
/// the title passed to device 0x230/0x238:
///
/// * the resource description (words 0-13 of `resource`) is the same 56-byte
///   layout a title resource uses: word 0 the dimension (1 buffer, 2-4
///   textures), words 4-5 the buffer's byte length (its whole footprint);
/// * the view description's memory address (a guest GPU virtual address) is
///   words 10-11 of `desc`;
/// * a buffer view's union is words 4-9 (the console's 40-byte view
///   description puts the shader-4-component mapping at word 2 and a
///   console-only dword at 3): first element words 4-5, element count word 6,
///   structure stride word 7, flags word 8.
///
/// The resource description's dimension decides buffer against texture, never
/// the root parameter. A buffer resolves to `(address + first * element,
/// count * element)`, bounded by the resource footprint; a view with no
/// element count (or a format the table does not know) reads the whole
/// buffer. A texture resolves to its guest memory address, registered with the
/// host on first use exactly as a resource-backed texture is. A well-formed
/// texture view with a zero address denotes a null descriptor. Invalid buffer
/// ranges and mismatched view dimensions are named refusals.
#[cfg(any(windows, test))]
fn placed_slot(
    unordered: bool,
    resource: &[u32; 14],
    desc: &[u32; 16],
    register_texture: impl FnOnce(
        &crate::resource::TextureTableRegistration,
    ) -> Result<u64, &'static str>,
) -> crate::native_metal::bindings::DescriptorSlot {
    use crate::native_metal::bindings::{DescriptorSlot, GuestBinding};
    use victory_metal::wire_v3::DescriptorKind;

    let dimension = resource[0];
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let footprint = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let view_dimension = desc[1];
    let first = u64::from(desc[4]) | u64::from(desc[5]) << 32;
    let count = u64::from(desc[6]);
    let stride = desc[7];

    if dimension == PLACED_BUFFER {
        if address == 0 {
            return refuse_placed("a placed buffer view names no device memory");
        }
        let kind = if unordered {
            match view_dimension {
                // An unordered view has no constant-buffer form.
                0 => return refuse_placed("a placed view's view dimension is unknown"),
                1 => DescriptorKind::Uav,
                2..=11 => {
                    return refuse_placed("a placed buffer view is described as a texture");
                }
                _ => return refuse_placed("a placed view's view dimension is unknown"),
            }
        } else {
            match view_dimension {
                // A constant-buffer description carries no view dimension at
                // all (word 1 is zero): it names the buffer's whole footprint.
                0 => {
                    if footprint == 0 {
                        return refuse_placed("a placed buffer view has no bytes");
                    }
                    if footprint > victory_metal::wire::MAX_RESOURCE_LEN {
                        return refuse_placed("a placed buffer view is larger than a wire binding");
                    }
                    placed_census::note(placed_census::BUFFER_RESOLVED);
                    return DescriptorSlot::Live(
                        DescriptorKind::Cbv,
                        GuestBinding {
                            address,
                            len: footprint,
                        },
                    );
                }
                1 => DescriptorKind::Srv,
                2..=11 => {
                    return refuse_placed("a placed buffer view is described as a texture");
                }
                _ => return refuse_placed("a placed view's view dimension is unknown"),
            }
        };
        return placed_buffer_slot(kind, address, footprint, first, count, stride, desc[0]);
    }

    if (2..=4).contains(&dimension) {
        if view_dimension == 1 {
            return refuse_placed("a placed texture view is described as a buffer");
        }
        if !(2..=11).contains(&view_dimension) {
            return refuse_placed("a placed view's view dimension is unknown");
        }
        if address == 0 {
            return DescriptorSlot::Empty;
        }
        let kind = if unordered {
            DescriptorKind::Uav
        } else {
            DescriptorKind::Srv
        };
        let usage = if unordered { 3 } else { 0 };
        return match crate::resource::placed_texture_registration(address, resource, usage) {
            Ok(registration) => match register_texture(&registration) {
                Ok(handle) => {
                    placed_census::note(placed_census::TEXTURE_RESOLVED);
                    DescriptorSlot::Texture(kind, handle)
                }
                Err(why) => refuse_placed(why),
            },
            Err(why) => refuse_placed(why),
        };
    }

    refuse_placed("a placed view's resource dimension is unknown")
}

/// A placed buffer view's range inside its resource: `(address + first *
/// element, count * element)`, bounded by the resource footprint.
///
/// `first`, `count` and `stride` are the console view description's buffer
/// union (words 4-7), `format` its word 0. A view with no element count, or a
/// format this build does not know, reads the whole buffer (footprint) exactly
/// as the host path does. Every out-of-range case is a named refusal.
#[cfg(any(windows, test))]
fn placed_buffer_slot(
    kind: victory_metal::wire_v3::DescriptorKind,
    address: u64,
    footprint: u64,
    first: u64,
    count: u64,
    stride: u32,
    format: u32,
) -> crate::native_metal::bindings::DescriptorSlot {
    use crate::native_metal::bindings::{DescriptorSlot, GuestBinding};

    let element = if stride > 0 {
        Some(u64::from(stride))
    } else {
        crate::resource::element(format).map(|(bytes, _)| bytes)
    };
    let range = element
        .filter(|_| count > 0)
        .and_then(|element| {
            Some((
                first.checked_mul(element)?,
                count.checked_mul(element)?,
            ))
        });
    // A view with no element count (or a format the table does not know)
    // reads the whole buffer.
    let (offset, len) = range.unwrap_or((0, footprint));
    if len == 0 {
        return refuse_placed("a placed buffer view has no bytes");
    }
    if len > victory_metal::wire::MAX_RESOURCE_LEN {
        return refuse_placed("a placed buffer view is larger than a wire binding");
    }
    let Some(end) = offset.checked_add(len) else {
        return refuse_placed("a placed buffer view's range overflows its address");
    };
    if end > footprint {
        return refuse_placed(
            "a placed buffer view's range is not within its resource footprint",
        );
    }
    let Some(address) = address.checked_add(offset) else {
        return refuse_placed("a placed buffer view's range overflows its address");
    };
    placed_census::note(placed_census::BUFFER_RESOLVED);
    DescriptorSlot::Live(kind, GuestBinding { address, len })
}

/// A texture resource's host registration handle for a table entry.
///
/// The handle is the resource's guest memory base, the same identity kind 8
/// uses. A texture the session has not registered is registered as a sampled
/// texture here (idempotent), so an SRV table never binds a blank or guessed
/// handle. A session without a live host connection is an explicit error.
#[cfg(windows)]
fn texture_entry(resource: usize, usage: u8) -> Result<u64, &'static str> {
    let this = resource as This;
    let Some(registration) = crate::resource::texture_table_registration(this, usage) else {
        return Err("a descriptor names neither a buffer nor a texture");
    };
    let registration = match registration {
        Ok(registration) => registration,
        Err(why) => {
            tracing::warn!(why, "texture SRV table");
            return Err("a sampled texture has no host registration code");
        }
    };
    register_texture_handle(&registration)
}

/// Registers a texture with the host on first use and returns its handle.
///
/// This is the one registration path for a descriptor table entry: a
/// resource-backed texture's first bind ([`texture_entry`]) and a placed
/// texture view ([`placed_slot`]) both come through it, so neither can bind a
/// handle the session has not registered. Registration is idempotent and
/// bounded by the host's content map; a refusal is an explicit error, never a
/// default texture.
#[cfg(windows)]
fn register_texture_handle(
    registration: &crate::resource::TextureTableRegistration,
) -> Result<u64, &'static str> {
    use crate::native_metal::queue;

    let handle = registration.handle;
    if queue::texture_registered(handle) {
        return Ok(handle);
    }
    match queue::register_texture(
        handle,
        1,
        registration.dimension,
        registration.format,
        registration.usage,
        registration.sample_count,
        registration.width,
        registration.height,
        registration.depth,
        registration.mip_levels,
        registration.array_layers,
    ) {
        Ok(true) => Ok(handle),
        Ok(false) => {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                "the host refused a sampled texture registration"
            );
            Err("the host refused a sampled texture registration")
        }
        Err(error) => {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                %error,
                "a sampled texture could not be registered"
            );
            Err("a sampled texture could not be registered with the host")
        }
    }
}

/// A D3D12 sampler descriptor's registered handle for a table entry.
#[cfg(windows)]
pub(crate) fn sampler_entry(words: &[u32; 13]) -> Result<u64, &'static str> {
    use crate::native_metal::{queue, sampler::SamplerStateDesc};

    let desc = match SamplerStateDesc::from_d3d12(words) {
        Ok(desc) => desc,
        Err(error) => {
            tracing::warn!(%error, "a D3D12 sampler has no host equivalent");
            return Err("a sampler descriptor has no host equivalent");
        }
    };
    match queue::register_sampler_state(&desc) {
        Ok(handle) => Ok(handle),
        Err(error) => {
            tracing::warn!(%error, "a sampler could not be registered with the host");
            Err("a sampler could not be registered with the host")
        }
    }
}

/// A buffer resource's guest range as a descriptor table entry.
#[cfg(windows)]
fn buffer_entry(
    resource: usize,
    kind: victory_metal::wire_v3::DescriptorKind,
) -> Result<
    (
        victory_metal::wire_v3::DescriptorKind,
        crate::native_metal::bindings::GuestBinding,
    ),
    &'static str,
> {
    let this = resource as This;
    let Some((base, size)) = crate::resource::buffer_bytes(this) else {
        return Err("a texture descriptor cannot be carried by a buffer table");
    };
    if base.is_null() || size == 0 {
        return Err("a buffer descriptor is empty");
    }
    Ok((
        kind,
        crate::native_metal::bindings::GuestBinding {
            address: base as u64,
            len: size,
        },
    ))
}

/// Publishes the live descriptors a stage reads beyond a table's first typed run.
///
/// The fast gate: one relaxed load of the list's dirty flag. Only a call that
/// changed a stage's user data, root table or table entries can create a
/// request, so the common draw/dispatch/indirect op never takes the producer
/// lock or builds `translated_table_requests`' `BTreeMap` here.
#[cfg(windows)]
fn publish_translated_table_entries(
    this: This,
    domain: crate::native_metal::producer::RootSignatureStage,
) {
    if !translated_dirty(this, domain) {
        return;
    }
    crate::native_metal::bindings::with_cached_resolver(|resolver| {
        let Some(resolver) = resolver else {
            return;
        };
        let uploads = (!this.is_null()).then(|| metal_uploads(this));
        with_metal_core(this, |list| {
            // Publish failures do not refuse the command: the publish body
            // notes them on the list and leaves the stage dirty for the next
            // operation, exactly as the per-call path did.
            publish_translated_tables_locked(list, this, &**resolver, uploads, domain);
            Ok(())
        });
    });
}

/// The descriptor a root table already bound for the buffer whose bytes cover
/// `handle`, when a later entry of that same table reads there.
///
/// A title may place a root table's first descriptor immediately before the
/// constant buffer it names (its per-draw block), so the table's next entry is
/// read at `handle + stride`, a byte inside the block. Those bytes are record
/// data, not a descriptor: decoding them as an RDNA 2 buffer can name the view
/// registry page itself. When the slot lies inside a buffer the same root table
/// already enumerated, that bound descriptor *is* the block the program names —
/// the console program reads the per-draw constant block it wrote there — so
/// return its kind and range instead of reading the block's bytes as a
/// descriptor. A slot outside every bound buffer is not this case and stays the
/// caller's named gap; this never invents a descriptor from data bytes.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn bound_buffer_at(
    entries: &[crate::native_metal::bindings::DescriptorEntry],
    kind: victory_metal::wire_v3::DescriptorKind,
    handle: u64,
) -> Option<(
    victory_metal::wire_v3::DescriptorKind,
    crate::native_metal::bindings::GuestBinding,
)> {
    use crate::native_metal::bindings::DescriptorEntry;
    entries.iter().find_map(|entry| match entry {
        DescriptorEntry::Buffer(binding)
            if binding.len != 0
                && handle >= binding.address
                && handle - binding.address < binding.len =>
        {
            Some((kind, *binding))
        }
        _ => None,
    })
}

/// One descriptor entry a translated shader names: its index within the root
/// table's run and the guest descriptor handle the requirement reads.
#[cfg(any(windows, test, target_os = "macos"))]
pub type NamedTableEntry = (u16, u64);

/// Resolves the descriptor entries a translated shader names, and only those.
///
/// A console program may read a table entry past the run the guest enumerated:
/// the indexed vector-glyph program reads entry 1 at byte `0x20` although the
/// title committed one 32-byte descriptor. That slot can lie inside the
/// per-draw constant block the same table bound, so reading it naively decodes
/// record data as an RDNA 2 descriptor. This rule binds the committed
/// descriptor record at the named slot only when its own name proves it points
/// into guest memory (`target_resolves`); otherwise it keeps the descriptor the
/// table already bound for a buffer covering that handle (`reuse`), and
/// otherwise leaves the slot exactly as the committed bytes describe it. It
/// never invents a descriptor from data bytes.
///
/// A committed record whose named range lands in the slot's own 4 KiB page is
/// the view-registry page itself (a record's storage or a page table), not a
/// resource view: its bytes are record data. The block `reuse` already bound
/// for that slot wins there, while a record naming another page keeps the c77
/// priority. Raw descriptors and ordinary buffer addresses are untouched.
///
/// The reach is bounded twice: only `named` indices at or beyond `run_len` are
/// inspected, and an index outside the active descriptor heap is skipped. No
/// other slot is read, so an unnamed entry stays unbound.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn reach_named_table_entries<R, T, B>(
    heap: Option<&victory_metal::wire_v3::DescriptorHeapRefV3>,
    run_len: usize,
    named: &[NamedTableEntry],
    mut read_slot: R,
    mut target_resolves: T,
    mut reuse: B,
) -> Vec<(u16, crate::native_metal::bindings::DescriptorSlot)>
where
    R: FnMut(u64) -> crate::native_metal::bindings::DescriptorSlot,
    T: FnMut(&crate::native_metal::bindings::DescriptorSlot) -> bool,
    B: FnMut(
        u64,
    ) -> Option<(
        victory_metal::wire_v3::DescriptorKind,
        crate::native_metal::bindings::GuestBinding,
    )>,
{
    use crate::native_metal::bindings::DescriptorSlot;

    let mut resolved = Vec::with_capacity(named.len());
    for &(index, handle) in named {
        // Entries the enumeration already bound are never re-resolved: the
        // staged run owns them. A zero handle names nothing.
        if usize::from(index) < run_len || handle == 0 {
            continue;
        }
        if let Some(heap) = heap {
            let stride = u64::from(heap.stride);
            let Some(end) = stride
                .checked_mul(u64::from(heap.count))
                .and_then(|span| heap.gpu_base.checked_add(span))
            else {
                continue;
            };
            let inside = heap.active
                && stride != 0
                && handle >= heap.gpu_base
                && handle < end
                && (handle - heap.gpu_base).is_multiple_of(stride);
            if !inside {
                // Outside the guest's committed table: the requirement stays
                // the existing named gap, never a read past the heap.
                continue;
            }
        }
        let committed = read_slot(handle);
        let is_record = matches!(
            &committed,
            DescriptorSlot::Live(..) | DescriptorSlot::Texture(..) | DescriptorSlot::Sampler(_)
        ) && target_resolves(&committed);
        // The buffer the same root table already bound at/around this slot.
        let reused = match reuse(handle) {
            Some((kind, binding)) if binding.address != 0 && binding.len != 0 => {
                Some((kind, binding))
            }
            _ => None,
        };
        // A "record" whose named range lands in the slot's own 4 KiB page is
        // the view registry page itself (the record's storage or a page table),
        // not a resource view: its bytes are record data. The constant block
        // the same table already bound for this slot is the one the program
        // reads. A record naming a different page is a real committed
        // descriptor and keeps its existing priority (the c74/c77 shape).
        let record_names_own_page = match &committed {
            DescriptorSlot::Live(_, binding) => (binding.address >> 12) == (handle >> 12),
            _ => false,
        };
        let slot = if is_record {
            match reused {
                Some((kind, binding)) if record_names_own_page => {
                    DescriptorSlot::Live(kind, binding)
                }
                _ => committed,
            }
        } else {
            match reused {
                Some((kind, binding)) => DescriptorSlot::Live(kind, binding),
                None => committed,
            }
        };
        resolved.push((index, slot));
    }
    resolved
}

/// Whether a committed descriptor's own name proves it lives in guest memory.
///
/// A slot that decodes to a buffer range is a descriptor record only if the
/// range it names can be mapped; record bytes that happen to decode as a `V#`
/// usually name an address outside every allocation (the live glyph block's
/// first record words decode to an unmapped high address). Images must already
/// have a host registration; a sampler handle the decoder produced is already a
/// host identity.
#[cfg(windows)]
fn named_entry_target_resolves(
    resolver: &dyn crate::native_metal::bindings::GuestRangeResolver,
    slot: &crate::native_metal::bindings::DescriptorSlot,
) -> bool {
    use crate::native_metal::bindings::DescriptorSlot;
    match slot {
        DescriptorSlot::Live(_, binding) => {
            binding.address != 0
                && binding.len != 0
                && resolver.resolve(binding.address, 1).is_ok()
        }
        DescriptorSlot::Texture(_, address) => {
            crate::native_metal::queue::texture_registered(*address)
        }
        DescriptorSlot::Sampler(_) => true,
        DescriptorSlot::Empty | DescriptorSlot::Unresolvable(_) => false,
    }
}

/// Publishes one stage's translated-table entries with the list lock already
/// held.
///
/// Returns nothing: a failed entry is noted on the list and leaves the stage
/// dirty so a later operation retries it. The shared body of the draw-path
/// gate above and the three fast list cores.
#[cfg(windows)]
pub(crate) fn publish_translated_tables_locked(
    list: &mut crate::native_metal::producer::MetalList,
    this: This,
    resolver: &dyn crate::native_metal::bindings::GuestRangeResolver,
    uploads: Option<&std::sync::atomic::AtomicU32>,
    domain: crate::native_metal::producer::RootSignatureStage,
) {
    use crate::native_metal::bindings::{self, DescriptorEntry, DescriptorSlot};
    use crate::native_metal::queue;
    use victory_metal::wire_v3::DescriptorKind;

    let requests = list.producer_mut().translated_table_requests(domain);
    if requests.is_empty() {
        list.producer_mut().note_translated_tables_published(domain);
        clear_translated_dirty(this, domain);
        return;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if crate::native_metal::late_audit::armed() {
        for request in &requests {
            crate::native_metal::late_audit::note(
                this as usize,
                if domain == crate::native_metal::producer::RootSignatureStage::Graphics {
                    "graphics_entry"
                } else {
                    "compute_entry"
                },
                request.root,
                request.index,
                request.mask,
                request.address,
                1,
            );
        }
    }
    let upload_slot = uploads;
    let heaps = list.producer().descriptor_heaps().copied();
    let stage = match domain {
        crate::native_metal::producer::RootSignatureStage::Graphics => 0,
        crate::native_metal::producer::RootSignatureStage::Compute => 1,
    };
    for request in requests {
        let root = request.root;
        let index = request.index;
        let handle = request.address;
        let stage_mask = request.mask;
        let bound_heap = heaps
            .as_ref()
            .and_then(|heaps| bindings::heap_for_handle(heaps, handle));
        let bound = bound_heap
            .as_ref()
            .map(|(heap, samplers)| (*samplers, heap.stride));
        let slot = if heaps.is_none() || bound.is_some() {
            // A tagged live record is the guest's own object; it is
            // authoritative exactly as before — except when the range it names
            // is its own page (the view registry page), which is record data,
            // not the constant block the program reads. There the block this
            // root table already bound for the slot is the one it names.
            if crate::descriptor::tagged(handle) {
                let committed = read_descriptor_slot(bound, handle).slot;
                // Resolve the entry against the table the *reading stage*
                // bound, so a fragment stage's table cannot hide the vertex
                // stage's constant block at the same root slot.
                let reused = list
                    .last_table_bind(stage, root, stage_mask)
                    .and_then(|bind| bound_buffer_at(&bind.entries, bind.kind, handle));
                match (committed, reused) {
                    (DescriptorSlot::Live(_, named), Some((kind, block)))
                        if (named.address >> 12) == (handle >> 12) =>
                    {
                        DescriptorSlot::Live(kind, block)
                    }
                    (committed, _) => committed,
                }
            } else {
                // The one index this requirement names, and nothing else: a
                // slot that decodes to a record whose target is guest memory
                // wins; otherwise the buffer this root table already bound for
                // the same first byte wins (the live per-draw block shape).
                let mut reused = list
                    .last_table_bind(stage, root, stage_mask)
                    .and_then(|bind| bound_buffer_at(&bind.entries, bind.kind, handle));
                let mut resolved = reach_named_table_entries(
                    bound_heap.as_ref().map(|(heap, _)| heap),
                    0,
                    &[(index, handle)],
                    |slot| read_descriptor_slot(bound, slot).slot,
                    |candidate| named_entry_target_resolves(resolver, candidate),
                    |_| reused.take(),
                );
                resolved
                    .pop()
                    .map_or(DescriptorSlot::Empty, |(_, slot)| slot)
            }
        } else {
            DescriptorSlot::Empty
        };
        // Cycle 39 heap audit: the descriptor a translated table read resolves
        // to, its title range and the first 64-byte records of that buffer.
        // Off by default, bounded, no payload beyond the records.
        #[cfg(all(windows, feature = "diagnostics"))]
        if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some() {
            use std::sync::Mutex;
            static SEEN: Mutex<Vec<(u16, u16, String)>> = Mutex::new(Vec::new());
            let token = match &slot {
                DescriptorSlot::Live(kind, view) => {
                    format!("live:{kind:?}:{:#x}:{:#x}", view.address, view.len)
                }
                DescriptorSlot::Texture(kind, _) => format!("texture:{kind:?}"),
                DescriptorSlot::Sampler(_) => "sampler".to_string(),
                DescriptorSlot::Empty => "empty".to_string(),
                DescriptorSlot::Unresolvable(why) => format!("unresolvable:{why}"),
            };
            let fresh = {
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() >= 512
                    || seen
                        .iter()
                        .any(|(r, i, t)| *r == root && *i == index && *t == token)
                {
                    false
                } else {
                    seen.push((root, index, token.clone()));
                    true
                }
            };
            if fresh {
                let mut line = format!(
                    "c39b1024 resolve root={root} index={index} handle={handle:#x} slot={token}"
                );
                if let DescriptorSlot::Live(_, view) = &slot {
                    // The view's own range, as the reference path's
                    // `buffer_range` sees it (FirstElement applied). Compared
                    // with the entry the native path built, this names a
                    // dropped element offset.
                    let mut read_address = view.address;
                    if let Some(pinned) = crate::descriptor::view(handle) {
                        if let Some((range_address, range_len)) =
                            crate::descriptor::host::buffer_range(&pinned)
                        {
                            line.push_str(&format!(
                                " range={range_address:#x}+{range_len:#x}"
                            ));
                            read_address = range_address;
                        }
                        // The raw `D3D12_BUFFER_SRV` words and the resource's
                        // own byte length: what the decoder reads and what
                        // bounds the reachable span the translated table must
                        // carry.
                        if let crate::descriptor::View::Shader(resource, described) = &*pinned {
                            if let Some(words) = described {
                                line.push_str(&format!(" desc={words:?}"));
                            }
                            if let Some((_, resource_len)) =
                                crate::resource::buffer_bytes(*resource as This)
                            {
                                line.push_str(&format!(" resource_len={resource_len:#x}"));
                            }
                        }
                    }
                    // The title's buffer is CPU-addressable here (unified
                    // memory); read at most the four records the audit shows.
                    let readable = usize::try_from(view.len.min(4 * 64)).unwrap_or(0);
                    if readable > 0 && read_address != 0 {
                        // SAFETY: `address`/`len` name a live title buffer
                        // (the guest's own memory), and the read is bounded to
                        // the lesser of 256 bytes and the view's length.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(read_address as *const u8, readable)
                        };
                        for record in 0..4u64 {
                            let off = (record * 64) as usize;
                            if off + 64 > readable {
                                break;
                            }
                            let dwords: Vec<String> = bytes[off..off + 64]
                                .chunks_exact(4)
                                .take(16)
                                .map(|w| {
                                    format!(
                                        "{:#010x}",
                                        u32::from_le_bytes([w[0], w[1], w[2], w[3]])
                                    )
                                })
                                .collect();
                            line.push_str(&format!(" rec{record}=[{}]", dwords.join(",")));
                        }
                    }
                    // The projection window the translated text programs read
                    // (`+0x160`): the dwords are the block's own bytes when the
                    // binding names a constant block, and a view record when it
                    // names a registry page.
                    if read_address != 0 && view.len >= 0x1a0 {
                        let at = read_address + 0x160;
                        // SAFETY: the block spans `+0x1a0` by the length check.
                        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 64) };
                        let dwords: Vec<String> = bytes
                            .chunks_exact(4)
                            .map(|w| format!("{:#010x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                            .collect();
                        line.push_str(&format!(" proj=[{}]", dwords.join(",")));
                    }
                }
                eprintln!("{line}");
            }
        }
        let (kind, entry) = match slot {
            DescriptorSlot::Live(kind, view) => (kind, DescriptorEntry::Buffer(view)),
            DescriptorSlot::Texture(kind, texture) => (kind, DescriptorEntry::Texture(texture)),
            DescriptorSlot::Sampler(sampler) => {
                (DescriptorKind::Sampler, DescriptorEntry::Sampler(sampler))
            }
            DescriptorSlot::Empty
            | DescriptorSlot::Unresolvable("a raw RDNA 2 buffer descriptor is empty") => {
                list.producer_mut().record_translated_table_entry(
                    domain,
                    root,
                    index,
                    stage_mask,
                    None,
                );
                continue;
            }
            DescriptorSlot::Unresolvable(why) => {
                tracing::warn!(
                    error = %why,
                    "a translated table entry could not be resolved"
                );
                list.note_error(crate::native_metal::producer::ProducerError::unresolved(
                    "a translated table entry could not be resolved",
                ));
                return;
            }
        };
        let resolved = match bindings::descriptor_table_typed(
            resolver,
            handle,
            root,
            root,
            kind,
            &[entry],
        ) {
            Ok(resolved) => resolved,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "a translated table entry could not be resolved"
                );
                list.note_error(crate::native_metal::producer::ProducerError::unresolved(
                    "a translated table entry could not be resolved",
                ));
                return;
            }
        };
        let (table, tokens) = resolved.into_parts();
        // Diagnostic: the exact wire binding each named entry publishes. Off
        // by default, bounded, no payload beyond the binding identity.
        #[cfg(all(windows, feature = "diagnostics"))]
        if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some() {
            use std::sync::Mutex;
            static SEEN: Mutex<Vec<(u16, u16, u64)>> = Mutex::new(Vec::new());
            let fresh = {
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() >= 512 || seen.iter().any(|&(r, i, h)| r == root && i == index && h == handle) {
                    false
                } else {
                    seen.push((root, index, handle));
                    true
                }
            };
            if fresh {
                for (i, entry) in table.bindings.iter().enumerate() {
                    if let Some(buffer) = entry.as_buffer() {
                        eprintln!(
                            "c39b1024 wire root={root} index={index} entry={i} \
                             alloc={} gen={} offset={:#x} length={:#x}",
                            buffer.allocation_id, buffer.generation, buffer.offset, buffer.length,
                        );
                    }
                }
            }
        }
        if let Err(error) = bindings::require_registered_handles(
            &table,
            queue::texture_registered,
            queue::sampler_registered,
        ) {
            bindings::retire_all(resolver, &tokens);
            tracing::warn!(
                %error,
                "a translated table names an unregistered resource"
            );
            list.note_error(crate::native_metal::producer::ProducerError::unregistered(
                "a translated table names an unregistered resource",
            ));
            return;
        }
        if let Some(buffer) = table.bindings[0].as_buffer()
            && let Err(error) = queue::register_allocation_cached(buffer.allocation_id)
        {
            bindings::retire_all(resolver, &tokens);
            tracing::warn!(
                %error,
                "a translated table names an unregistered allocation"
            );
            crate::native_metal::telemetry::note_registration_failure();
            list.note_error(crate::native_metal::producer::ProducerError::unregistered(
                "a translated table names an unregistered allocation",
            ));
            return;
        }

        let texture_handles = table_texture_handles(&table);
        if let Some(upload_slot) = upload_slot {
            flush_dirty_texture_uploads(list.producer_mut(), &texture_handles, upload_slot);
        }
        list.producer_mut()
            .record_translated_table_entry(domain, root, index, stage_mask, Some(table));
        retain_on_list(this, &tokens);
    }
    list.producer_mut().note_translated_tables_published(domain);
    clear_translated_dirty(this, domain);
}

/// Resolves and records a graphics descriptor table, pinning every referenced
/// buffer's guest backing until the queue retires the list.
///
/// `base_register` is the table's root parameter slot: this backend's local
/// convention (root views and root constants already use the root parameter
/// slot as the Metal buffer index).
///
/// The table's entries are enumerated from the base handle by walking
/// consecutive live slots of the same descriptor kind at the kind's real guest
/// increment (`descriptor.rs`'s 32 bytes for views, 16 for samplers). The run
/// stops at the first empty, unresolvable or different-kind slot; a different
/// kind is the boundary of the next root parameter's table in the same heap, so
/// a genuinely mixed range must be split into separate root parameters (wire
/// v3 carries one kind per table). Each slot's entry shape follows the resource
/// it names: a buffer range, a registered texture handle or a registered
/// sampler handle.
#[cfg(windows)]
fn bind_graphics_descriptor_table(this: This, slot: u32, handle: u64) {
    use crate::native_metal::bindings;
    let Ok(slot) = u16::try_from(slot) else {
        crate::native_metal::telemetry::note_graphics_root_argument_dropped();
        refuse_binding(
            this,
            "a descriptor table slot does not fit the wire",
            "slot exceeds 65535",
        );
        return;
    };
    if handle == 0 {
        crate::native_metal::telemetry::note_graphics_root_argument_dropped();
        refuse_binding(
            this,
            "a descriptor table handle is zero",
            "SetGraphicsRootDescriptorTable(null)",
        );
        return;
    }
    bindings::with_cached_resolver(|resolver| {
        let Some(resolver) = resolver else {
            crate::native_metal::telemetry::note_graphics_root_argument_dropped();
            refuse_binding(
                this,
                "a descriptor table needs the guest range resolver",
                "VICTORY_BACKEND=metal without the xmem share resolver",
            );
            return;
        };
        bind_graphics_descriptor_table_resolved(this, slot, handle, resolver);
    });
}

/// [`bind_graphics_descriptor_table`] with the resolver already in hand.
#[cfg(windows)]
fn bind_graphics_descriptor_table_resolved(
    this: This,
    slot: u16,
    handle: u64,
    resolver: &std::sync::Arc<dyn crate::native_metal::bindings::GuestRangeResolver>,
) {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::native_metal::late_audit::note(this as usize, "graphics_bind", slot, 0, 0, handle, 8);
    let heaps = active_descriptor_heaps(this);
    let run = match {
        let _enumerate =
            crate::guest_timing::guard(crate::guest_timing::Bucket::DescEnumerate);
        enumerate_table_run(handle, "graphics", heaps)
    } {
        Ok(run) => run,
        Err(error) => {
            crate::native_metal::telemetry::note_graphics_root_argument_dropped();
            refuse_binding(this, "a descriptor table could not be enumerated", error);
            return;
        }
    };
    // Cycle 39C heap audit: the candidate glyph-record table a graphics draw
    // binds — a live Srv run whose first buffer is larger than two records —
    // with its pipeline, title range and first record. Off by default,
    // bounded, no payload beyond one record.
    #[cfg(all(windows, feature = "diagnostics"))]
    if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some() {
        use crate::native_metal::bindings::DescriptorEntry;
        use std::sync::Mutex;
        if run.kind == victory_metal::wire_v3::DescriptorKind::Srv
            && let Some(DescriptorEntry::Buffer(view)) = run.entries.first()
            && view.len >= 0x100
        {
            static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
            let mut pipeline = None;
            with_metal(this, |p| {
                pipeline = p.graphics_pipeline();
                Ok(())
            });
            let token = format!("{:#x}:{:#x}", view.address, view.len);
            let fresh = {
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() >= 32 || seen.iter().any(|known| *known == token) {
                    false
                } else {
                    seen.push(token);
                    true
                }
            };
            if fresh {
                let mut line = format!(
                    "c39c bind frame={} pipeline={pipeline:?} slot={slot} handle={handle:#x} \
                     kind={:?} null_leading={} entries={} address={:#x} len={:#x}",
                    crate::frame::current(),
                    run.kind,
                    run.outcome.null_leading(),
                    run.entries.len(),
                    view.address,
                    view.len,
                );
                let readable = usize::try_from(view.len.min(64)).unwrap_or(0);
                if readable > 0 && view.address != 0 {
                    // SAFETY: the guest's own title memory, bounded to one
                    // 64-byte record.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(view.address as *const u8, readable)
                    };
                    let dwords: Vec<String> = bytes
                        .chunks_exact(4)
                        .map(|w| format!("{:#010x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                        .collect();
                    line.push_str(&format!(" rec0=[{}]", dwords.join(",")));
                }
                eprintln!("{line}");
            }
        }
    }
    let site = crate::native_metal::list_fast::RecordSite {
        handle: this as usize,
        uploads: (!this.is_null()).then(|| metal_uploads(this)),
    };
    let mut pinned = None;
    let _bind = crate::guest_timing::guard(crate::guest_timing::Bucket::DescBind);
    let run_outcome = with_metal_core(this, |list| {
        match crate::native_metal::list_fast::record_bind_descriptor_table(
            list,
            resolver,
            slot,
            handle,
            &run,
            heaps,
            site,
            crate::native_metal::list_fast::DescriptorStage::Graphics,
            false,
        ) {
            Ok(pins) => {
                pinned = Some(pins);
                Ok(())
            }
            Err(error) => Err(error),
        }
    });
    match run_outcome {
        MetalRun::Forwarded => {
            crate::native_metal::telemetry::note_graphics_root_argument_recorded();
            let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::DescRetain);
            if let Some(crate::native_metal::list_fast::DescriptorPins::Held(pins)) = pinned.take()
            {
                let retained = pins.into_retained();
                retain_on_list(this, &retained);
            }
        }
        MetalRun::Refused => {
            crate::native_metal::telemetry::note_graphics_root_argument_dropped();
            if let Some(crate::native_metal::list_fast::DescriptorPins::Held(pins)) = pinned.take()
            {
                pins.release();
            }
        }
        MetalRun::NotRun => {
            if let Some(crate::native_metal::list_fast::DescriptorPins::Held(pins)) = pinned.take()
            {
                pins.release();
            }
        }
    }
}

/// Resolves and records a compute descriptor table, pinning every referenced
/// buffer's guest backing until the queue retires the list.
///
/// The rules are the graphics table's: the root parameter slot is the Metal
/// buffer index, entries are enumerated from the base handle by consecutive
/// same-kind live slots at the kind's guest increment, and the run stops at the
/// first empty, unresolvable or different-kind slot. A different kind is the
/// next root parameter's table boundary (a genuinely mixed range must be split
/// into separate root parameters). Each slot's entry shape follows the resource
/// it names: a buffer range, a registered texture handle or a registered
/// sampler handle. A table whose first entry is not expressible increments the
/// opcode histogram with [`victory_metal::wire_v3::OP_DESCRIPTOR_TABLE`].
#[cfg(windows)]
fn bind_compute_descriptor_table(this: This, slot: u32, handle: u64) {
    use crate::native_metal::bindings;
    let Ok(slot) = u16::try_from(slot) else {
        with_metal(this, |p| {
            p.refuse(
                "SetComputeRootDescriptorTable: the table slot does not fit the wire",
                Some(victory_metal::wire_v3::OP_DESCRIPTOR_TABLE),
            )
        });
        return;
    };
    if handle == 0 {
        with_metal(this, |p| {
            p.refuse(
                "SetComputeRootDescriptorTable: the table handle is zero",
                Some(victory_metal::wire_v3::OP_DESCRIPTOR_TABLE),
            )
        });
        return;
    }
    bindings::with_cached_resolver(|resolver| {
        let Some(resolver) = resolver else {
            refuse_unresolved(
                this,
                "a compute descriptor table needs the guest range resolver",
                "VICTORY_BACKEND=metal without the xmem share resolver",
            );
            return;
        };
        bind_compute_descriptor_table_resolved(this, slot, handle, resolver);
    });
}

/// [`bind_compute_descriptor_table`] with the resolver already in hand.
#[cfg(windows)]
fn bind_compute_descriptor_table_resolved(
    this: This,
    slot: u16,
    handle: u64,
    resolver: &std::sync::Arc<dyn crate::native_metal::bindings::GuestRangeResolver>,
) {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::native_metal::late_audit::note(this as usize, "compute_bind", slot, 0, 0, handle, 8);
    let heaps = active_descriptor_heaps(this);
    let run = match enumerate_table_run(handle, "compute", heaps) {
        Ok(run) => run,
        Err(error) => {
            tracing::warn!(%error, "a compute descriptor table could not be enumerated");
            with_metal(this, |p| {
                p.refuse(
                    "SetComputeRootDescriptorTable: the table could not be enumerated",
                    Some(victory_metal::wire_v3::OP_DESCRIPTOR_TABLE),
                )
            });
            return;
        }
    };
    let site = crate::native_metal::list_fast::RecordSite {
        handle: this as usize,
        uploads: (!this.is_null()).then(|| metal_uploads(this)),
    };
    let mut pinned = None;
    let _bind = crate::guest_timing::guard(crate::guest_timing::Bucket::DescBind);
    let run_outcome = with_metal_core(this, |list| {
        match crate::native_metal::list_fast::record_bind_descriptor_table(
            list,
            resolver,
            slot,
            handle,
            &run,
            heaps,
            site,
            crate::native_metal::list_fast::DescriptorStage::Compute,
            false,
        ) {
            Ok(pins) => {
                pinned = Some(pins);
                Ok(())
            }
            Err(error) => Err(error),
        }
    });
    match run_outcome {
        MetalRun::Forwarded => {
            let _retain = crate::guest_timing::guard(crate::guest_timing::Bucket::DescRetain);
            if let Some(crate::native_metal::list_fast::DescriptorPins::Held(pins)) = pinned.take()
            {
                let retained = pins.into_retained();
                retain_on_list(this, &retained);
            }
        }
        MetalRun::Refused | MetalRun::NotRun => {
            if let Some(crate::native_metal::list_fast::DescriptorPins::Held(pins)) = pinned.take()
            {
                pins.release();
            }
        }
    }
}

/// The provisional native identity of a title resource: its guest allocation
/// base address, generation 1.
///
/// The IPC bridge owns the allocation registry (`WIRE-V3-HOST-BRIDGE`); until
/// it registers a range, the guest address is the key both sides can agree
/// on, and nonzero.
#[cfg(any(windows, test))]
fn metal_resource(this: This) -> Option<crate::native_metal::producer::ResourceId> {
    use crate::native_metal::producer::ResourceId;
    let address = match crate::resource::texture_memory(this) {
        Some(_) => crate::resource::native_texture_handle(this)?,
        None => crate::resource::buffer_bytes(this)?.0 as u64,
    };
    ResourceId::from_guest_address(address).ok()
}

/// The identity of a texture used as a render or depth attachment, with the
/// kind 8 registration that makes the host resolve it (ADR-054).
///
/// `usage` is the attachment code ([`crate::resource::ATTACHMENT_USAGE_COLOR`]
/// or [`crate::resource::ATTACHMENT_USAGE_DEPTH`]); `operation` names the
/// D3D12 call in a refusal. `registered` short-circuits a handle this session
/// already holds, so re-binding the same target sends no second request;
/// `register` is the live wire send in production and is injected by tests.
///
/// Every outcome other than a registered texture is a named refusal of
/// `operation`: a resource that is not a texture, a shape the kind 8 codes
/// cannot express, and a host refusal. No format is guessed, and a pass never
/// names an unregistered handle.
#[cfg(any(windows, test))]
fn attachment_resource(
    resource: This,
    usage: u8,
    operation: &'static str,
    registered: impl Fn(u64) -> bool,
    register: impl FnOnce(
        &crate::resource::TextureTableRegistration,
    ) -> Result<(bool, Option<String>), String>,
) -> Result<crate::native_metal::producer::ResourceId, crate::native_metal::producer::ProducerError>
{
    use crate::native_metal::producer::{ProducerError, ResourceId};
    let Some(registration) = crate::resource::texture_attachment_registration(resource, usage)
    else {
        tracing::warn!(usage, "{operation}: the render target is not a texture");
        return Err(ProducerError::unsupported(operation));
    };
    let registration = match registration {
        Ok(registration) => registration,
        Err(reason) => {
            tracing::warn!(
                usage,
                reason,
                "{operation}: the texture has no host registration code"
            );
            return Err(ProducerError::unregistered(operation));
        }
    };
    let handle = registration.handle;
    if let Some((_, desc)) = crate::resource::texture_memory(resource) {
        crate::resource::note_pass_attachment(handle, &desc);
        if usage == crate::resource::ATTACHMENT_USAGE_COLOR {
            // The last colour pass before a present is the frame the presenter
            // must show when the title composes by pass-target identity (no
            // copy). Only colour attachments are candidates.
            crate::resource::note_colour_target(handle, &desc);
        }
    }
    if registered(handle) {
        return ResourceId::from_guest_address(handle);
    }
    match register(&registration) {
        Ok((true, _)) => {
            tracing::debug!(
                handle = format_args!("{handle:#x}"),
                usage,
                "native attachment texture registered"
            );
        }
        Ok((false, reason)) => {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                usage,
                reason = reason
                    .as_deref()
                    .unwrap_or("the host refused the registration"),
                "{operation}: the host refused the attachment registration"
            );
            return Err(ProducerError::unregistered(operation));
        }
        Err(error) => {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                usage,
                error,
                "{operation}: the attachment registration did not reach the host"
            );
            return Err(ProducerError::unregistered(operation));
        }
    }
    ResourceId::from_guest_address(handle)
}

/// One texture subresource as the wire names it, from a D3D12 subresource
/// index.
#[cfg(windows)]
fn metal_subresource(
    this: This,
    index: u32,
) -> Result<victory_metal::wire_v3::TextureSubresource, crate::native_metal::producer::ProducerError>
{
    use crate::native_metal::producer::{ProducerError, ResourceId};
    let (_, mip_level, slice, _extent) =
        crate::resource::texture_subresource(this, index).ok_or(
            ProducerError::unsupported_opcode(
                "a texture subresource index names no subresource",
                victory_metal::wire_v3::OP_COPY_TEXTURE_REGION,
            ),
        )?;
    let handle = crate::resource::native_texture_handle(this)
        .ok_or(ProducerError::unregistered("a copied texture has no host registration code"))?;
    let resource = ResourceId::from_guest_address(handle)?;
    Ok(victory_metal::wire_v3::TextureSubresource {
        allocation_id: resource.allocation_id,
        generation: resource.generation,
        mip_level,
        slice,
    })
}

/// Whole-resource byte length for a barrier range, when the guest knows it.
#[cfg(windows)]
fn metal_resource_len(this: This) -> Option<u64> {
    if let Some((_, size)) = crate::resource::buffer_bytes(this) {
        return Some(size.max(1));
    }
    let (_, desc) = crate::resource::texture_memory(this)?;
    Some(crate::resource::texture_layout(&desc)?.size.max(1))
}

/// `crate::draw::VertexView` as the title passes it: the same `repr(C)`
/// layout, mirrored here because its fields are private to `draw`.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MetalVertexView {
    address: u64,
    size: u32,
    stride: u32,
}
#[cfg(windows)]
const _: () = assert!(size_of::<MetalVertexView>() == size_of::<crate::draw::VertexView>());

/// `crate::draw::IndexView`, mirrored the same way.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MetalIndexView {
    address: u64,
    size: u32,
    format: u32,
}
#[cfg(windows)]
const _: () = assert!(size_of::<MetalIndexView>() == size_of::<crate::draw::IndexView>());

/// Waits recorded after commands: the title list goes on in a new host
/// list, which runs once the wait holds.
static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lists reset or released while a queue still held some of their host
/// lists: D3D12 lets a list be reset as soon as it is submitted (Grand
/// Theft Auto VI does, 0-21 times a world frame).
static EARLY_RESETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cuts and early resets since the last call (the frame line).
pub(crate) fn take_cuts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (CUTS.swap(0, Relaxed), EARLY_RESETS.swap(0, Relaxed))
}

/// `Wait32BitValueX(address, comparison, reference, mask, flags)` and
/// `Wait64BitValueX(address, comparison, reference, flags)`: the GPU waits
/// until the value compares true. Recorded at the start of the current host
/// list, or, after commands, at the start of a new one the rest of the
/// title list records into (the queue runs each once its waits hold,
/// `crate::hold`); bottom-of-pipe writes recorded before it land when the
/// part before it has run.
extern "system" fn wait32(this: This, address: u64, comparison: u32, reference: u32, mask: u32, _flags: u32) {
    wait(this, crate::hold::ValueWait { address, bytes: 4, comparison, reference: u64::from(reference), mask: u64::from(mask) });
}
pub(crate) extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, _flags: u32) {
    wait(this, crate::hold::ValueWait { address, bytes: 8, comparison, reference, mask: u64::MAX });
}

fn wait(this: This, wait: crate::hold::ValueWait) {
    #[cfg(windows)]
    if crate::backend::metal_selected() {
        defer_native_wait(this, wait);
        return;
    }
    #[cfg(windows)]
    {
        let Some(current) = host_list(this) else { return };
        if !current.is_empty() {
            let Some(next) = next_segment(this) else { return };
            CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            current.close();
            // SAFETY: the title passes one of our lists.
            let list = unsafe { &*this.cast::<List>() };
            list.state.lock().unwrap_or_else(|e| e.into_inner()).cut(next);
            next.defer_wait(wait);
            return;
        }
        current.defer_wait(wait);
    }
    #[cfg(not(windows))]
    {
        let _ = (this, wait);
    }
}

#[cfg(any(windows, test))]
#[allow(dead_code)]
pub(crate) fn defer_native_wait(this: This, wait: crate::hold::ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let Some(metal) = metal.as_mut() else {
        return;
    };
    match metal.defer_wait(wait) {
        Ok(true) => {
            CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(false) => {}
        Err(error) => metal.note_error(error),
    }
}

/// Moves a title list's recording on to its next host list (made, or one
/// it held since an earlier recording, reset then): that host list.
#[cfg(windows)]
fn next_segment<'a>(this: This) -> Option<&'a crate::host::HostList> {
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed) + 1;
    let mut hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    if hosts.len() <= k {
        let made = crate::host::host()?.new_list().ok()?;
        hosts.push(std::sync::Arc::new(made));
    }
    list.segment.store(k, std::sync::atomic::Ordering::Relaxed);
    let next: *const crate::host::HostList = std::sync::Arc::as_ptr(&hosts[k]);
    drop(hosts);
    // SAFETY: as in `host_list`.
    Some(unsafe { &*next })
}

/// After the title list's last submission: its host lists start again,
/// and a host list a queue still holds (`crate::hold`) is left to the
/// queue and replaced. The last one left so, which should keep what the
/// title list owned.
#[cfg(windows)]
fn restart(this: This) -> Option<std::sync::Arc<crate::host::HostList>> {
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let used = list.segment.swap(0, std::sync::atomic::Ordering::Relaxed);
    let mut hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    let mut left = None;
    for (k, h) in hosts.iter_mut().enumerate() {
        if std::sync::Arc::strong_count(h) > 1 {
            EARLY_RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::debug!(segment = k, "a list reset while a queue still holds part of it: that part keeps its own host list");
            let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
            match spare.map(Ok).or_else(|| crate::host::host().map(|host| host.new_list())) {
                Some(Ok(fresh)) => left = Some(std::mem::replace(h, std::sync::Arc::new(fresh))),
                _ => continue,
            }
        } else if k <= used {
            h.reset();
        }
    }
    left
}

/// Host lists [`restart`] left to a queue, back once they ran: the next
/// ones it hands out (a host list and its allocators are not free to make;
/// Grand Theft Auto VI resets up to 21 lists a frame while they are held).
#[cfg(windows)]
static SPARE: std::sync::Mutex<Vec<crate::host::HostList>> = std::sync::Mutex::new(Vec::new());

/// A host list a queue has run: one no title list holds any more is reset
/// and kept for [`restart`].
#[cfg(windows)]
pub(crate) fn recycle(list: std::sync::Arc<crate::host::HostList>) {
    const KEPT: usize = 64;
    if let Ok(list) = std::sync::Arc::try_unwrap(list) {
        list.reset();
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < KEPT {
            spare.push(list);
        }
    }
}

/// What a title list owned that the host list a queue still holds, if any,
/// may read: its upload memory (list 0x4a0) and its draw state's dynamic
/// descriptor slots and title-memory page table. Freed once that host list
/// (the list's last held one, so the last to run) is gone.
#[cfg(windows)]
fn leave(to: Option<std::sync::Arc<crate::host::HostList>>, uploads: Vec<Upload>, state: crate::draw::State) {
    struct Kept(#[allow(dead_code)] Vec<Upload>, #[allow(dead_code)] crate::draw::State);
    // SAFETY: only dropped, with the host list, after it has run.
    unsafe impl Send for Kept {}
    if let Some(held) = to {
        let kept = Kept(uploads, state);
        held.defer_after(move || {
            let _ = &kept;
        });
    }
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    // On aarch64 unit tests a producer is attached unconditionally so the
    // initial-PSO bind can be proven without the Windows entry points.
    #[cfg(all(test, not(windows)))]
    let metal_selected = true;
    #[cfg(windows)]
    let metal_selected =
        crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal;
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        hosts: std::sync::Mutex::new(if metal_selected {
            // No host D3D12 command list exists on the native path.
            Vec::new()
        } else {
            crate::host::host()
                .and_then(|h| match h.new_list() {
                    Ok(list) => Some(std::sync::Arc::new(list)),
                    Err(e) => {
                        tracing::warn!(error = %e, "no host command list");
                        None
                    }
                })
                .into_iter()
                .collect()
        }),
        #[cfg(windows)]
        segment: Default::default(),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(any(windows, test))]
        metal: std::sync::Mutex::new(if metal_selected {
            match crate::native_metal::producer::MetalList::new(metal_list_id()) {
                Ok(metal) => Some(metal),
                Err(error) => {
                    tracing::warn!(%error, "no native Metal producer for this list");
                    None
                }
            }
        } else {
            None
        }),
        #[cfg(windows)]
        metal_retained: Default::default(),
        #[cfg(windows)]
        last_pipeline: Default::default(),
        #[cfg(windows)]
        metal_uploads: Default::default(),
        #[cfg(windows)]
        translated_dirty: Default::default(),
    });
    let hr = object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    if hr == S_OK {
        crate::pipeline::bound(pipeline);
        // D3D12 stores `pInitialState` on the new list; the native producer
        // needs the same stage(s) recorded, or its first indirect dispatch
        // has no pipeline. Only the actual argument is used: a null initial
        // PSO binds nothing.
        // SAFETY: `hand_out` stored this list's handle in `out` when it
        // returned `S_OK`.
        let this = unsafe { *out };
        bind_initial_pipeline(this, pipeline);
    }
    hr
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    // A queue may still hold some of its host lists; they are its own, and
    // the last of them takes what the list owned.
    #[cfg(windows)]
    if !this.is_null() && object::refs(this) == 1 {
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &*this.cast::<List>() };
        let held = list.hosts.lock().unwrap_or_else(|e| e.into_inner()).iter().rfind(|h| std::sync::Arc::strong_count(h) > 1).cloned();
        if held.is_some() {
            EARLY_RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::debug!("a list released while a queue still holds part of it: that part runs on its own");
            let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
            leave(held, uploads, state);
        }
        // A list released without a final `Reset` keeps its native pins until
        // here: release them before the object goes.
        if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
            retire_list_pins(this);
        }
    }
    // A list released without being executed drops the bottom-of-pipe writes
    // its recording staged: no host ran that list, so nothing may write.
    #[cfg(any(windows, test))]
    if !this.is_null() && object::refs(this) == 1 {
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &*this.cast::<List>() };
        let metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(metal) = metal.as_ref() {
            crate::native_metal::queue::discard_native_writes(
                metal.producer().identity().list_id,
            );
        }
    }
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    #[cfg(windows)]
    {
        if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
            // The native path submits nothing on refusal; Close returns the
            // failure HRESULT instead of falling back (ADR-008).
            if !this.is_null() {
                // SAFETY: the title passes one of our lists.
                let list = unsafe { &*this.cast::<List>() };
                let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(metal) = metal.as_mut()
                    && let Err(error) = metal.close()
                {
                    return error.hresult();
                }
                // The next submission starts with a fresh upload budget.
                list.metal_uploads
                    .store(0, std::sync::atomic::Ordering::Relaxed);
            }
            return S_OK;
        }
    }
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // A queue may still hold what the list recorded (`restart`, `leave`).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let uploads = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(windows)]
    {
        let held = restart(this);
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &*this.cast::<List>() };
        list.metal_uploads
            .store(0, std::sync::atomic::Ordering::Relaxed);
        if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
            // The new generation starts with an empty native producer: the
            // previous recording's pipeline and bindings never leak.
            reset_native(this);
            // The list has run (or its recording was dropped); release the
            // descriptor-table leases and retarget pins it still holds so the
            // cache can evict and the seam can recycle its backing.
            retire_list_pins(this);
        }
        let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::take(&mut *state);
        state.reset(pipeline);
        drop(state);
        leave(held, uploads, old);
    }
    #[cfg(not(windows))]
    drop(uploads);
    // The aarch64 unit tests drive `Reset` without the host D3D12 block, so
    // they reset the attached producer here; production reaches the same
    // helper inside the block above.
    #[cfg(all(test, not(windows)))]
    reset_native(this);
    crate::pipeline::bound(pipeline);
    // `Reset(allocator, pInitialState)` binds the initial PSO on the fresh
    // generation exactly as `CreateCommandList` does. A null initial PSO binds
    // nothing here: the generation keeps the compute binding carried by
    // `reset_native` (D3D12 leaves command-list state undefined after Reset)
    // and carries no graphics or mesh state.
    bind_initial_pipeline(this, pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(&texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// A transition barrier between two read-only states (diagnostics: such a
/// barrier on a buffer orders nothing, but still becomes a global UAV
/// barrier). A transition has the subresource and the state before packed
/// in `second` (low, high 32 bits) and the state after in `last`. States
/// are the PC bits (the console's compression hints are higher); common
/// (none) is not counted, as it may stand for a write the title promoted
/// from.
#[cfg(any(all(windows, feature = "diagnostics"), test))]
fn read_only_transition(b: &Barrier) -> bool {
    // Vertex and constant buffer, index buffer, depth read, non-pixel and
    // pixel shader resource, indirect argument, copy source, resolve
    // source, ray tracing acceleration structure read, shading rate source.
    const READ_ONLY: u32 =
        0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x40_0000 | 0x100_0000;
    const PC: u32 = 0x01ff_ffff;
    let read_only = |state: u32| {
        let state = state & PC;
        state != 0 && state & !READ_ONLY == 0
    };
    b.kind == 0 && read_only((b.second >> 32) as u32) && read_only(b.last as u32)
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListBarrier);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        if !barriers.is_null() && count > 0 {
            // SAFETY: the title passes `count` barriers.
            let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
            with_metal(this, |producer| {
                let mut entries = Vec::with_capacity(barriers.len());
                for barrier in barriers {
                    // D3D12_RESOURCE_STATE_UNORDERED_ACCESS.
                    const UNORDERED_ACCESS: u32 = 0x8;
                    let (handle, before, after) = match barrier.kind {
                        0 => {
                            // A split barrier's first half records no transition.
                            const BEGIN_ONLY: u32 = 1;
                            if barrier.flags & BEGIN_ONLY != 0 {
                                return producer
                                    .refuse(
                                        "ResourceBarrier: split barrier begin",
                                        Some(victory_metal::wire_v3::OP_RESOURCE_BARRIER),
                                    );
                            }
                            (
                                barrier.first,
                                (barrier.second >> 32) as u32,
                                barrier.last as u32,
                            )
                        }
                        1 => return producer.refuse(
                            "ResourceBarrier: aliasing barrier",
                            Some(victory_metal::wire_v3::OP_RESOURCE_BARRIER),
                        ),
                        2 if barrier.first.is_null() => {
                            entries.push(victory_metal::wire_v3::GLOBAL_UAV_BARRIER);
                            continue;
                        }
                        2 => (barrier.first, UNORDERED_ACCESS, UNORDERED_ACCESS),
                        _ => return producer.refuse(
                            "ResourceBarrier: unknown barrier type",
                            Some(victory_metal::wire_v3::OP_RESOURCE_BARRIER),
                        ),
                    };
                    let resource = metal_resource(handle).ok_or(
                        crate::native_metal::producer::ProducerError::unsupported(
                            "ResourceBarrier: resource without a guest allocation",
                        ),
                    )?;
                    entries.push(crate::native_metal::producer::BarrierEntry {
                        allocation_id: resource.allocation_id,
                        generation: resource.generation,
                        offset: 0,
                        length: metal_resource_len(handle).unwrap_or(1),
                        before_state: before,
                        after_state: after,
                    });
                }
                producer.resource_barrier(&entries)
            });
        }
        return 0;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("barrier kinds {:?}", barriers.iter().map(|b| b.kind).collect::<Vec<_>>()));
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        let on_buffer = |b: &Barrier| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        };
        let buffer_barrier = barriers.iter().any(on_buffer);
        let global_uav = barriers.iter().any(|b| b.kind == 2 && b.first.is_null());
        if buffer_barrier {
            host.push(UAV_BARRIER);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let (buffers, read_only) = barriers
                    .iter()
                    .filter(|b| on_buffer(b))
                    .fold((0, 0), |(n, r), b| {
                        (n + 1, r + u64::from(read_only_transition(b)))
                    });
                add(C::BufferBarriers, buffers);
                add(C::BufferReadOnly, read_only);
                add(C::BufferUav, 1);
                add(C::BufferUavSkippable, u64::from(buffers == read_only));
            }
        }
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
        if buffer_barrier || global_uav {
            list.sync_widened();
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(&texture, state);
        let barrier = crate::host::transition(&texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// Notes one GPU write destination against the live page-tail registry.
///
/// Called after the producer accepted the command and before submission. The
/// check is arithmetic over the registry (`VICTORY_GPU_WRITE_WATCH`); it does
/// not read or wait for GPU work.
#[cfg(windows)]
fn note_gpu_write(op: &'static str, address: u64, len: u64) {
    crate::descriptor::tail_watch::note_gpu_write(op, address, len);
}

/// [`note_gpu_write`] for a conservatively shaped texture destination.
#[cfg(windows)]
fn note_gpu_write_shaped(op: &'static str, address: u64, len: u64) {
    crate::descriptor::tail_watch::note_gpu_write_shaped(op, address, len, true);
}

/// Refuses a GPU write destination that would touch a placed descriptor-heap
/// page trailer (the frame-arena aliasing the live frame-arena fault shows).
///
/// Returns the overlapped tail for the refusal line; `None` when clear or when
/// `VICTORY_GPU_WRITE_WATCH` is off.
#[cfg(windows)]
fn gpu_write_guard(op: &'static str, address: u64, len: u64) -> Option<u64> {
    let tail = crate::descriptor::tail_watch::gpu_write_guard(op, address, len)?;
    // Name the would-be writer before refusing it: the refusal is the fix, the
    // overlap line is what proves which operation and range produced it.
    note_gpu_write(op, address, len);
    Some(tail)
}

/// A texture's whole guest allocation as `(base, byte length)`, for a
/// conservative GPU-destination check. `None` for a buffer or a description
/// the layout library cannot size.
#[cfg(windows)]
fn texture_write_range(this: This) -> Option<(u64, u64)> {
    let (base, desc) = crate::resource::texture_memory(this)?;
    let size = crate::resource::texture_layout(&desc)?.size.max(1);
    Some((base as u64, size))
}

/// [`texture_write_range`] only while the GPU-write watch is armed, so the
/// disarmed path pays one cached boolean and derives no layout.
#[cfg(windows)]
fn watched_texture_range(this: This) -> Option<(u64, u64)> {
    crate::descriptor::tail_watch::gpu_watch_enabled()
        .then(|| texture_write_range(this))
        .flatten()
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListCopy);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        let entry = census::enter(
            census::Method::CopyBuffer,
            [dst_offset, src_offset, len, 0],
        );
        match with_metal(this, |producer| {
            use crate::native_metal::queue;

            let (src_address, src_size) = crate::resource::buffer_bytes(src).ok_or(
                crate::native_metal::producer::ProducerError::unsupported(
                    "CopyBufferRegion: source is not a buffer",
                ),
            )?;
            let (dst_address, dst_size) = crate::resource::buffer_bytes(dst).ok_or(
                crate::native_metal::producer::ProducerError::unsupported(
                    "CopyBufferRegion: destination is not a buffer",
                ),
            )?;
            if src_offset.checked_add(len).is_none_or(|end| end > src_size)
                || dst_offset.checked_add(len).is_none_or(|end| end > dst_size)
            {
                return producer.refuse(
                    "CopyBufferRegion: range outside its buffer",
                    Some(victory_metal::wire_v3::OP_COPY_BUFFER),
                );
            }
            // Both ranges are resolved and registered before the copy is
            // recorded: a copy names share allocations, never guest addresses,
            // and a source or destination the host cannot map is refused by
            // name (no silent skip, no D3DMetal fallback). The copy touches
            // exactly `len` bytes at each offset, so that subrange is what is
            // resolved; the wire keeps the exact in-allocation offset of each
            // first byte, never the whole multi-chunk resource.
            if len == 0 {
                return producer.refuse(
                    "CopyBufferRegion: zero bytes",
                    Some(victory_metal::wire_v3::OP_COPY_BUFFER),
                );
            }
            let (Some(src_region), Some(dst_region)) = (
                queue::buffer_region(src_address as u64, src_size, src_offset, len),
                queue::buffer_region(dst_address as u64, dst_size, dst_offset, len),
            ) else {
                return producer.refuse(
                    "CopyBufferRegion: range outside its buffer",
                    Some(victory_metal::wire_v3::OP_COPY_BUFFER),
                );
            };
            let windows = queue::register_guest_windows(&[src_region, dst_region]).map_err(
                |error| {
                    registration_refusal(
                        "CopyBufferRegion: a buffer is not registered with the host",
                        error,
                    )
                },
            )?;
            let src = crate::native_metal::producer::ResourceId::from_range(&windows[0].range)?;
            let dst = crate::native_metal::producer::ResourceId::from_range(&windows[1].range)?;
            let destination = (dst_address as u64).saturating_add(dst_offset);
            if gpu_write_guard("CopyBufferRegion", destination, len).is_some() {
                return producer.refuse(
                    "CopyBufferRegion: the destination overlaps a placed descriptor-heap page trailer",
                    Some(victory_metal::wire_v3::OP_COPY_BUFFER),
                );
            }
            let result = producer.copy_buffer(src, windows[0].offset, dst, windows[1].offset, len);
            if result.is_ok() {
                note_gpu_write("CopyBufferRegion", destination, len);
            }
            result
        }) {
            MetalRun::Forwarded => {
                census::note_copy_bytes(len);
                entry.forwarded();
            }
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        list.defer_copy(to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Expands a whole-resource `CopyResource` into one wire texture-region copy
/// per subresource, and answers the texel bytes those copies name.
///
/// D3D12 `CopyResource` copies every mip/slice of an identically described
/// resource. The wire has no whole-texture command, so each subresource is
/// copied with its exact texel extent: no implicit format conversion, no
/// implicit resize and no silent skip. A descriptor mismatch or a multisample
/// source is refused by name.
#[cfg(windows)]
fn copy_texture_resource(
    producer: &mut crate::native_metal::producer::MetalProducer,
    dst: This,
    src: This,
) -> Result<u64, crate::native_metal::producer::ProducerError> {
    use crate::native_metal::producer::ProducerError;
    let refuse = |why: &'static str| {
        ProducerError::unsupported_opcode(why, victory_metal::wire_v3::OP_COPY_TEXTURE)
    };
    let destination = crate::resource::texture_copy_layout(dst)
        .ok_or(refuse("CopyResource: destination is not a texture"))?;
    let source = crate::resource::texture_copy_layout(src)
        .ok_or(refuse("CopyResource: source is not a texture"))?;
    if destination.sample_count != 1 || source.sample_count != 1 {
        return Err(refuse(
            "CopyResource: a multisample resource must use ResolveSubresource",
        ));
    }
    if destination != source {
        return Err(refuse("CopyResource: source and destination descriptions differ"));
    }
    let subresources = destination.subresources;
    let mut bytes = 0u64;
    if let Some(handle) = crate::resource::native_texture_handle(dst) {
        crate::resource::note_copy_destination(handle);
    }
    tracing::debug!(
        copy_kind = "copy_resource",
        subresources,
        "present_copy_trace=copy_kind=copy_resource"
    );
    for index in 0..subresources {
        let (_, _, _, to_extent) = crate::resource::texture_subresource(dst, index)
            .ok_or(refuse("CopyResource: destination subresource"))?;
        let (_, _, _, from_extent) = crate::resource::texture_subresource(src, index)
            .ok_or(refuse("CopyResource: source subresource"))?;
        if to_extent != from_extent {
            return Err(refuse("CopyResource: subresource extents differ"));
        }
        let to = metal_subresource(dst, index)?;
        let from = metal_subresource(src, index)?;
        producer.copy_texture_region(from, to, [0, 0, 0], [0, 0, 0], to_extent)?;
        bytes = bytes.saturating_add(texel_box_bytes(to_extent, destination.format));
    }
    Ok(bytes)
}

/// The bytes a texel box of `format` occupies, blocks rounded up: the extent
/// a copy names on the wire, not a host allocation size.
#[cfg(any(windows, test))]
fn texel_box_bytes(extent: [u32; 3], format: u32) -> u64 {
    let Some((bytes, block)) = crate::resource::element(format) else {
        return 0;
    };
    let block = u64::from(block.max(1));
    u64::from(extent[0])
        .div_ceil(block)
        .saturating_mul(u64::from(extent[1]).div_ceil(block))
        .saturating_mul(u64::from(extent[2]))
        .saturating_mul(bytes)
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListCopy);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        use crate::native_metal::queue;

        let entry = census::enter(
            census::Method::CopyResource,
            [
                crate::resource::buffer_bytes(dst).map_or(0, |(_, size)| size),
                crate::resource::buffer_bytes(src).map_or(0, |(_, size)| size),
                0,
                0,
            ],
        );
        let source_texture = crate::resource::texture_memory(src)
            .is_some()
            .then(|| texture_entry(src as usize, 0).ok())
            .flatten();
        let upload_slot = (!this.is_null()).then(|| metal_uploads(this));
        let mut copied = 0u64;
        match with_metal(this, |producer| {
            if let (Some((to, to_size)), Some((from, from_size))) = (
                crate::resource::buffer_bytes(dst),
                crate::resource::buffer_bytes(src),
            ) {
                let length = to_size.min(from_size);
                if length == 0 {
                    return producer.refuse(
                        "CopyResource: empty buffer",
                        Some(victory_metal::wire_v3::OP_COPY_BUFFER),
                    );
                }
                // Register the source and destination before recording; the
                // returned ranges name the share allocations the wire carries.
                // Only the bytes this copy moves are resolved: a gap elsewhere
                // in a multi-chunk buffer cannot refuse a copy that does not
                // touch it.
                let (source, destination) = queue::register_copy_buffers(
                    (from as u64, length),
                    (to as u64, length),
                )
                .map_err(|error| {
                    registration_refusal(
                        "CopyResource: a buffer is not registered with the host",
                        error,
                    )
                })?;
                let to = crate::native_metal::producer::ResourceId::from_range(&destination)?;
                let from = crate::native_metal::producer::ResourceId::from_range(&source)?;
                let result = producer.copy_buffer(from, 0, to, 0, length);
                if result.is_ok() {
                    copied = length;
                }
                return result;
            }
            if crate::resource::texture_memory(dst).is_some()
                && crate::resource::texture_memory(src).is_some()
            {
                if let (Some(handle), Some(slot)) = (source_texture, upload_slot) {
                    flush_dirty_texture_uploads(producer, &[handle], slot);
                }
                return copy_texture_resource(producer, dst, src).map(|bytes| {
                    copied = bytes;
                });
            }
            producer.refuse(
                "CopyResource: a resource is neither a buffer nor a texture",
                Some(victory_metal::wire_v3::OP_COPY_TEXTURE),
            )
        }) {
            MetalRun::Forwarded => {
                census::note_copy_bytes(copied);
                entry.forwarded();
            }
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if crate::texture::title_written(&from) {
                crate::texture::upload(list, src, &from);
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            crate::texture::host_writes(list, dst);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(&to, &from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            list.defer_copy(to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Logs one upload footprint the host could not register, numbers only and at
/// most once per process: the format, box and buffer geometry are what make
/// the refusal attributable, and the resolver already names the range class.
fn note_upload_footprint_refused(
    footprint: &crate::resource::PlacedFootprint,
    address: u64,
    needed: u64,
) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            format = footprint.format,
            width = footprint.width,
            height = footprint.height,
            depth = footprint.depth,
            row_pitch = footprint.row_pitch,
            offset = footprint.offset,
            address = format_args!("{address:#x}"),
            needed,
            "VICTORY_BACKEND=metal: a CopyTextureRegion upload footprint has no host backing"
        );
    });
}

/// Logs one texture -> buffer readback footprint the host could not register,
/// numbers only and at most once per process. A readback whose destination has
/// no host-visible share backing cannot be named on the wire, so this records
/// the exact geometry the refusal loses; it never turns the readback into a
/// fabricated result.
fn note_readback_footprint_refused(
    dst: &CopyLocation,
    src: &CopyLocation,
    at: [u32; 3],
    source_box: Option<&[u32; 6]>,
) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            source_kind = src.kind,
            destination_kind = dst.kind,
            format = dst.footprint.format,
            width = dst.footprint.width,
            height = dst.footprint.height,
            depth = dst.footprint.depth,
            row_pitch = dst.footprint.row_pitch,
            offset = dst.footprint.offset,
            at = ?at,
            box = ?source_box,
            "VICTORY_BACKEND=metal: a CopyTextureRegion readback footprint is not expressible"
        );
    });
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission; texture to buffer through readback memory
/// ([`read_back`]).
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListCopy);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        use crate::native_metal::producer::ProducerError;
        let entry = census::enter(
            census::Method::CopyTexture,
            [u64::from(x), u64::from(y), u64::from(z), 0],
        );
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(&dst), Some(&src)) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }) else {
            match with_metal(this, |producer| {
                producer.refuse(
                    "CopyTextureRegion: no location",
                    Some(victory_metal::wire_v3::OP_COPY_TEXTURE_REGION),
                )
            }) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        };
        let copy_refused = |why: &'static str| {
            ProducerError::unsupported_opcode(why, victory_metal::wire_v3::OP_COPY_TEXTURE_REGION)
        };
        let source_texture = (src.kind == 0)
            .then(|| texture_entry(src.resource as usize, 0).ok())
            .flatten();
        let upload_slot = (!this.is_null()).then(|| metal_uploads(this));
        let mut copied = 0u64;
        match with_metal(this, |producer| {
            // A buffer footprint is an upload (buffer -> texture) or a
            // readback (texture -> buffer). The upload has a Wire v3 command;
            // a readback still does not.
            if src.kind == 1 && dst.kind == 0 {
                let (address, size) = crate::resource::buffer_bytes(src.resource).ok_or(
                    copy_refused("CopyTextureRegion: an upload source is not a buffer"),
                )?;
                let to = metal_subresource(dst.resource, dst.footprint.offset as u32)?;
                let to_extent =
                    crate::resource::texture_subresource(dst.resource, dst.footprint.offset as u32)
                        .map(|(_, _, _, extent)| extent)
                        .ok_or(copy_refused("CopyTextureRegion: destination subresource"))?;
                let footprint = src.footprint;
                let needed = footprint
                    .bytes()
                    .ok_or(copy_refused("CopyTextureRegion: an upload footprint's format"))?;
                if footprint.offset.checked_add(needed).is_none_or(|end| end > size) {
                    return producer.refuse(
                        "CopyTextureRegion: the upload footprint is outside its buffer",
                        Some(victory_metal::wire_v3::OP_COPY_BUFFER_TO_TEXTURE),
                    );
                }
                // The staging buffer is a guest buffer like any other: resolve
                // and register its share allocation before the upload names
                // it. Only the footprint's own bytes are resolved: a gap
                // elsewhere in the buffer cannot refuse an upload that does
                // not touch it, and the wire still names the exact
                // in-allocation offset.
                let upload_address = (address as u64)
                    .checked_add(footprint.offset)
                    .ok_or(copy_refused("CopyTextureRegion: the upload address overflows"))?;
                // A committed staging buffer whose pages have no host-visible
                // share backing cannot be named by a kind 2 registration. The
                // guest can still read its own bytes: copy exactly the
                // footprint into a fresh share-backed ring and name that. The
                // wire copy then reads the same pitch and box, so the bytes
                // land unchanged. A ring that cannot be made stays a named
                // refusal with the footprint's operands.
                let (source, source_base, source_footprint_offset) =
                    match crate::native_metal::queue::register_guest_buffer(
                        upload_address,
                        needed.max(1),
                    ) {
                        Ok(range) => (range, address as u64, footprint.offset),
                        Err(error) => {
                            note_upload_footprint_refused(&footprint, upload_address, needed);
                            tracing::debug!(
                                %error,
                                "VICTORY_BACKEND=metal: the upload staging range has no share backing; staging it"
                            );
                            let ring_len =
                                crate::native_metal::copy::upload_ring_len(&footprint).map_err(
                                    |why| {
                                        ProducerError::unsupported_opcode(
                                            why,
                                            victory_metal::wire_v3::OP_COPY_BUFFER_TO_TEXTURE,
                                        )
                                    },
                                )?;
                            // SAFETY: the earlier bound proves
                            // `footprint.offset + needed` lies inside the
                            // source buffer, so `upload_address` covers
                            // `ring_len` readable guest bytes.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(
                                    upload_address as *const u8,
                                    ring_len,
                                )
                            };
                            match crate::native_metal::copy::stage_share_backed_upload(bytes) {
                                Ok(range) => {
                                    tracing::debug!(
                                        bytes = ring_len,
                                        allocation = range.allocation_id,
                                        "VICTORY_BACKEND=metal: an upload was staged into a share-backed ring"
                                    );
                                    (range, 0u64, 0u64)
                                }
                                Err(staging) => {
                                    return producer.refuse(
                                        staging.refusal(),
                                        Some(
                                            victory_metal::wire_v3::OP_COPY_BUFFER_TO_TEXTURE,
                                        ),
                                    );
                                }
                            }
                        }
                    };
                // SAFETY: the title passes a source box or null.
                let copy = crate::native_metal::copy::plan_buffer_footprint_upload(
                    &source,
                    source_base,
                    source_footprint_offset,
                    footprint.format,
                    footprint.width,
                    footprint.height,
                    footprint.depth,
                    footprint.row_pitch,
                    to_extent,
                    [x, y, z],
                    unsafe { source_box.as_ref() }.copied(),
                )
                .map_err(|why| {
                    ProducerError::unsupported_opcode(
                        why,
                        victory_metal::wire_v3::OP_COPY_BUFFER_TO_TEXTURE,
                    )
                })?;
                let source = crate::native_metal::producer::ResourceId::from_range(&source)?;
                if let Some(handle) = crate::resource::native_texture_handle(dst.resource) {
                    crate::resource::note_copy_destination(handle);
                }
                let destination_range = watched_texture_range(dst.resource);
                if let Some((base, size)) = destination_range
                    && gpu_write_guard("CopyTextureRegion.upload", base, size).is_some()
                {
                    return producer.refuse(
                        "CopyTextureRegion: the destination texture overlaps a placed descriptor-heap page trailer",
                        Some(victory_metal::wire_v3::OP_COPY_BUFFER_TO_TEXTURE),
                    );
                }
                let result = producer.copy_buffer_to_texture(
                    source,
                    to,
                    copy.source_offset,
                    copy.bytes_per_row,
                    copy.extent,
                    copy.origin,
                );
                if result.is_ok() {
                    copied = u64::from(copy.bytes_per_row)
                        .saturating_mul(u64::from(copy.extent[1]));
                    if let Some((base, size)) = destination_range {
                        note_gpu_write_shaped("CopyTextureRegion.upload", base, size);
                    }
                }
                return result;
            }
            // A texture -> buffer readback names one pitched copy: the source
            // texture subresource box and a guest buffer footprint. The
            // destination must resolve to a share allocation so the guest can
            // read the bytes after the fence; a destination with no
            // host-visible backing is refused by name with its operands and
            // never written to.
            if dst.kind == 1 && src.kind == 0 {
                let (address, size) = crate::resource::buffer_bytes(dst.resource).ok_or(
                    copy_refused("CopyTextureRegion: a readback destination is not a buffer"),
                )?;
                let from = metal_subresource(src.resource, src.footprint.offset as u32)?;
                let from_extent = crate::resource::texture_subresource(
                    src.resource,
                    src.footprint.offset as u32,
                )
                .map(|(_, _, _, extent)| extent)
                .ok_or(copy_refused("CopyTextureRegion: source subresource"))?;
                let format = crate::resource::title_format(src.resource).unwrap_or(0);
                let footprint = dst.footprint;
                // SAFETY: the title passes a source box or null.
                let plan = crate::native_metal::copy::plan_texture_readback(
                    from_extent,
                    format,
                    footprint.format,
                    footprint.width,
                    footprint.height,
                    footprint.row_pitch,
                    footprint.offset,
                    size,
                    [x, y, z],
                    unsafe { source_box.as_ref() }.copied(),
                )
                .map_err(|why| {
                    ProducerError::unsupported_opcode(
                        why,
                        victory_metal::wire_v3::OP_COPY_TEXTURE_TO_BUFFER,
                    )
                })?;
                let upload_address = (address as u64)
                    .checked_add(footprint.offset)
                    .ok_or(copy_refused("CopyTextureRegion: the readback address overflows"))?;
                let destination = crate::native_metal::queue::register_guest_buffer(
                    upload_address,
                    plan.needed.max(1),
                )
                .map_err(|error| {
                    let (origin, heap_kind) = crate::resource::backing_provenance(dst.resource);
                    tracing::warn!(
                        address = format_args!("{upload_address:#x}"),
                        bytes = plan.needed,
                        origin,
                        heap_kind,
                        allocation_event = ?crate::guest_va::allocation_event(upload_address as usize),
                        "readback destination backing provenance"
                    );
                    note_readback_footprint_refused(&dst, &src, [x, y, z], unsafe {
                        source_box.as_ref()
                    });
                    registration_refusal(
                        "CopyTextureRegion: the readback destination is not registered with the host",
                        error,
                    )
                })?;
                let offset = crate::native_metal::queue::window_offset(
                    &destination,
                    upload_address,
                )
                .ok_or(copy_refused("CopyTextureRegion: the readback offset overflows"))?
                .checked_add(plan.destination_offset)
                .ok_or(copy_refused("CopyTextureRegion: the readback offset overflows"))?;
                let destination =
                    crate::native_metal::producer::ResourceId::from_range(&destination)?;
                if let Some(handle) = crate::resource::native_texture_handle(dst.resource) {
                    crate::resource::note_copy_destination(handle);
                }
                // The source texture may itself have CPU-written subresources
                // pending; a bind would flush them, so a readback must too or
                // it would read stale texels.
                if let (Some(handle), Some(slot)) = (source_texture, upload_slot) {
                    flush_dirty_texture_uploads(producer, &[handle], slot);
                }
                if gpu_write_guard(
                    "CopyTextureRegion.readback",
                    upload_address,
                    plan.needed,
                )
                .is_some()
                {
                    return producer.refuse(
                        "CopyTextureRegion: the readback destination overlaps a placed descriptor-heap page trailer",
                        Some(victory_metal::wire_v3::OP_COPY_TEXTURE_TO_BUFFER),
                    );
                }
                let result = producer.copy_texture_to_buffer(
                    from,
                    destination,
                    offset,
                    plan.bytes_per_row,
                    0,
                    plan.extent,
                    plan.source_origin,
                );
                if result.is_ok() {
                    copied = texel_box_bytes(plan.extent, format);
                    note_gpu_write(
                        "CopyTextureRegion.readback",
                        upload_address,
                        plan.needed,
                    );
                }
                return result;
            }
            if dst.kind != 0 || src.kind != 0 {
                note_readback_footprint_refused(&dst, &src, [x, y, z], unsafe {
                    source_box.as_ref()
                });
                return Err(copy_refused(
                    "CopyTextureRegion: a copy location pair has no wire v3 command",
                ));
            }
            let to = metal_subresource(dst.resource, dst.footprint.offset as u32)?;
            let from = metal_subresource(src.resource, src.footprint.offset as u32)?;
            let to_extent = crate::resource::texture_subresource(
                dst.resource,
                dst.footprint.offset as u32,
            )
            .map(|(_, _, _, extent)| extent)
            .ok_or(copy_refused("CopyTextureRegion: destination subresource"))?;
            let from_extent = crate::resource::texture_subresource(
                src.resource,
                src.footprint.offset as u32,
            )
            .map(|(_, _, _, extent)| extent)
            .ok_or(copy_refused("CopyTextureRegion: source subresource"))?;
            // A null box is the whole source subresource and a present box is
            // [left, top, front, right, bottom, back] inside it, so the source
            // origin is the box's own left/top/front and the destination origin
            // is (x, y, z). The pre-Cycle-74 shape read `x + (right-left)`
            // against the *source* extent, which refused every valid box whose
            // destination X/Y was nonzero; the box's right/bottom/back is what
            // decides whether it leaves the source.
            // SAFETY: the title passes a source box or null.
            let format = crate::resource::title_format(dst.resource).unwrap_or(0);
            let block_to_texel = crate::resource::title_format(src.resource)
                .and_then(crate::resource::element)
                .zip(crate::resource::element(format))
                .is_some_and(|((_, source_block), (_, destination_block))| {
                    source_block == 4 && destination_block == 1
                });
            let region = crate::native_metal::copy::plan_texture_region_box(
                from_extent,
                to_extent,
                [x, y, z],
                unsafe { source_box.as_ref() }.copied(),
                block_to_texel,
            )
            .map_err(|why| {
                ProducerError::unsupported_opcode(
                    why,
                    victory_metal::wire_v3::OP_COPY_TEXTURE_REGION,
                )
            })?;
            if let Some(handle) = crate::resource::native_texture_handle(dst.resource) {
                crate::resource::note_copy_destination(handle);
            }
            if let (Some(handle), Some(slot)) = (source_texture, upload_slot) {
                flush_dirty_texture_uploads(producer, &[handle], slot);
            }
            let destination_range = watched_texture_range(dst.resource);
            if let Some((base, size)) = destination_range
                && gpu_write_guard("CopyTextureRegion", base, size).is_some()
            {
                return producer.refuse(
                    "CopyTextureRegion: the destination texture overlaps a placed descriptor-heap page trailer",
                    Some(victory_metal::wire_v3::OP_COPY_TEXTURE_REGION),
                );
            }
            let result = producer.copy_texture_region(
                from,
                to,
                region.source_origin,
                region.destination_origin,
                region.size,
            );
            if result.is_ok() {
                copied = texel_box_bytes(region.size, format);
                if let Some((base, size)) = destination_range {
                    note_gpu_write_shaped("CopyTextureRegion", base, size);
                }
            }
            result
        }) {
            MetalRun::Forwarded => {
                census::note_copy_bytes(copied);
                entry.forwarded();
            }
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            if dst.kind == FOOTPRINT && src.kind != FOOTPRINT {
                read_back(list, &dst, [x, y, z], &src, source_box);
            }
            return;
        };
        let mut from = src;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let Some(bytes) = src.footprint.bytes() else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let Some((buffer, at, staging)) = list.upload(bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize);
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = at;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() } + at, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            if crate::texture::title_written(&texture) {
                crate::texture::upload(list, src.resource, &texture);
            }
            ensure_state(list, src.resource, COPY_SOURCE);
            from.resource = texture.as_raw().cast_const().cast();
        }
        ensure_state(list, dst.resource, COPY_DEST);
        crate::texture::host_writes(list, dst.resource);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

#[cfg(test)]
impl CopyLocation {
    /// A placed footprint in `resource` (tests).
    pub(crate) fn placed(resource: This, footprint: crate::resource::PlacedFootprint) -> Self {
        Self { resource, kind: 1, footprint }
    }
    /// Subresource 0 of `resource` (tests).
    pub(crate) fn whole(resource: This) -> Self {
        Self { resource, kind: 0, footprint: crate::resource::PlacedFootprint::new(0, 0, 0, 0, 0) }
    }
}

/// Texture read backs since the last frame-rate line: how many, bytes
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static READ_BACKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Buffer footprint to texture copies since the last frame-rate line: how
/// many, bytes, and how many of them were larger than a scratch chunk (a
/// buffer of their own; the rest take the list's scratch) (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static FOOTPRINT_UPLOADS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// (texture, buffer) pairs read back so far, each logged once (diagnostics).
#[cfg(feature = "diagnostics")]
static READ_BACK_PAIRS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Texture to buffer (a read back): the region is copied on the host into
/// readback memory laid out as the title's footprint, and once the list has
/// run its rows go into the title's buffer (the title reads them on the CPU
/// after its fence).
#[cfg(windows)]
pub(crate) fn read_back(list: &crate::host::HostList, dst: &CopyLocation, at: [u32; 3], src: &CopyLocation, source_box: *const [u32; 6]) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    use windows::core::Interface;
    macro_rules! refused {
        ($why:literal) => {{
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(concat!("texture to buffer copy refused: ", $why)));
            return;
        }};
    }
    let (Some(host), Some(texture)) = (crate::host::host(), crate::resource::host_resource(src.resource)) else {
        refused!("no host texture");
    };
    // SAFETY: the title's box (same layout as the host's) or null; a live texture.
    let (b, desc) = unsafe { (source_box.cast::<D3D12_BOX>().as_ref(), texture.GetDesc()) };
    let size = match b {
        Some(b) => [b.right.saturating_sub(b.left), b.bottom.saturating_sub(b.top), b.back.saturating_sub(b.front)],
        None => {
            // A subresource index shares the footprint's first dword.
            let mip = src.footprint.offset as u32 % u32::from(desc.MipLevels.max(1));
            let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { u32::from(desc.DepthOrArraySize) } else { 1 };
            [((desc.Width >> mip) as u32).max(1), (desc.Height >> mip).max(1), (depth >> mip).max(1)]
        }
    };
    // The host takes footprints of 256-byte pitches only (as the console).
    if !dst.footprint.row_pitch.is_multiple_of(256) {
        refused!("a row pitch not a multiple of 256");
    }
    // shortcut: depth and stencil planes copy out in typeless formats of
    // their own; refused until a title is seen reading one back.
    if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        refused!("a depth or stencil texture");
    }
    // The host copies into a footprint only within a buffer that holds all
    // of it, so readback memory spans the footprint, not just the region.
    let (Some(rows), Some(len)) = (dst.footprint.rows(at, size), dst.footprint.bytes()) else {
        refused!("a region outside its footprint");
    };
    let (Some(title), Some((buffer, data))) = (buffer_range(dst.resource, dst.footprint.offset, len), list.readback(host, len)) else {
        return;
    };
    if crate::texture::title_written(&texture) {
        crate::texture::upload(list, src.resource, &texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let (mut to, mut from) = (*dst, *src);
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint.offset = 0;
    from.resource = texture.as_raw().cast_const().cast();
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            let mem = crate::resource::texture_memory(src.resource).map_or(0, |(at, _)| at as usize);
            format!(
                "read back {:?} (mem {mem:#x}, {}x{} f{} sub {}) {size:?} at {at:?} into {:?}+{:#x}, {len} bytes",
                src.resource,
                desc.Width,
                desc.Height,
                desc.Format.0,
                src.footprint.offset as u32,
                dst.resource,
                dst.footprint.offset
            )
        };
        READ_BACKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        READ_BACKS[1].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
        let pair = (src.resource as usize, dst.resource as usize);
        let mut seen = READ_BACK_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&pair) {
            seen.push(pair);
            tracing::info!("a texture read back (first of this pair): {}", text());
        }
        list.note_op(text);
    }
    // SAFETY: an open list; both locations in the host's layout, naming live
    // resources; the region lies in the footprint (checked).
    unsafe {
        list.list.CopyTextureRegion(
            (&raw const to).cast(),
            at[0],
            at[1],
            at[2],
            (&raw const from).cast(),
            b.map(std::ptr::from_ref),
        )
    };
    let (data, title) = (data as usize, title as usize);
    list.defer_after(move || {
        for &(at, n) in &rows {
            let (at, n) = (at as usize, n as usize);
            let _writing = crate::watch::writing(title + at, n);
            crate::host::write_mapped((title + at) as *mut u8, (data + at) as *const u8, n);
        }
    });
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListResolve);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        let _ = format;
        let entry = census::enter(
            census::Method::Resolve,
            [u64::from(dst_sub), u64::from(src_sub), u64::from(format), 0],
        );
        let source_handle = crate::resource::native_texture_handle(src)
            .filter(|handle| crate::native_metal::queue::texture_registered(*handle));
        let upload_slot = (!this.is_null()).then(|| metal_uploads(this));
        match with_metal(this, |producer| {
            let to = metal_subresource(dst, dst_sub)?;
            let from = metal_subresource(src, src_sub)?;
            crate::resource::note_copy_destination(to.allocation_id);
            if let (Some(handle), Some(slot)) = (source_handle, upload_slot) {
                flush_dirty_texture_uploads(producer, &[handle], slot);
            }
            let destination_range = watched_texture_range(dst);
            if let Some((base, size)) = destination_range
                && gpu_write_guard("ResolveSubresource", base, size).is_some()
            {
                return producer.refuse(
                    "ResolveSubresource: the destination texture overlaps a placed descriptor-heap page trailer",
                    None,
                );
            }
            let result = producer.resolve_subresource(from, to);
            if result.is_ok()
                && let Some((base, size)) = destination_range
            {
                note_gpu_write_shaped("ResolveSubresource", base, size);
            }
            result
        }) {
            MetalRun::Forwarded => entry.forwarded(),
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_writes(list, dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = DXGI_FORMAT(format as i32);
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(&to, dst_sub, &from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    &to,
                    dst_sub,
                    0,
                    0,
                    &from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListClear);
    #[cfg(windows)]
    if metal_list(this) {
        use crate::native_metal::producer::ProducerError;
        let entry = census::enter(census::Method::ClearRtv, [u64::from(count), 0, 0, 0]);
        // SAFETY: the title passes four floats (null is tolerated).
        let color = unsafe { color.as_ref() }.copied();
        let Some(color) = color else {
            match with_metal(this, |producer| {
                producer.refuse(
                    "ClearRenderTargetView: no clear colour",
                    Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                )
            }) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        };
        if count > 0 || !rects.is_null() {
            match with_metal(this, |producer| {
                producer.refuse(
                    "ClearRenderTargetView: partial rectangles",
                    Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                )
            }) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        let resolved: Result<_, ProducerError> = (|| {
            let record = crate::descriptor::rtv_record(handle)
                .ok_or(ProducerError::unsupported("ClearRenderTargetView: no recorded view"))?;
            let resource = attachment_resource(
                record.resource,
                crate::resource::ATTACHMENT_USAGE_COLOR,
                "ClearRenderTargetView: render target is not registered with the host",
                crate::native_metal::queue::texture_registered,
                register_attachment_host,
            )?;
            let subresource = attachment_view_subresource(&record)?;
            Ok((
                resource,
                subresource,
                record.color_view_format(),
                record.resource,
            ))
        })();
        let result = match resolved {
            Ok((resource, subresource, view_format, target)) => {
                let destination_range = watched_texture_range(target);
                if let Some((base, size)) = destination_range
                    && gpu_write_guard("ClearRenderTargetView", base, size).is_some()
                {
                    with_metal(this, |producer| {
                        producer.refuse(
                            "ClearRenderTargetView: the target overlaps a placed descriptor-heap page trailer",
                            Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                        )
                    })
                } else {
                    let result = with_metal(this, |producer| {
                        producer.clear_render_target_subresource(
                            resource,
                            subresource,
                            view_format,
                            color,
                        )
                    });
                    if matches!(result, MetalRun::Forwarded)
                        && let Some((base, size)) = destination_range
                    {
                        note_gpu_write_shaped("ClearRenderTargetView", base, size);
                    }
                    result
                }
            }
            Err(error) => with_metal(this, |_| Err(error)),
        };
        match result {
            MetalRun::Forwarded => entry.forwarded(),
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(&texture, record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    &texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

#[cfg(windows)]
fn attachment_view_subresource(
    record: &crate::descriptor::RtvRecord,
) -> Result<(u16, u16), crate::native_metal::producer::ProducerError> {
    record.attachment_subresource().ok_or(
        crate::native_metal::producer::ProducerError::unsupported(
            "attachment view subresource exceeds the wire range",
        ),
    )
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListClear);
    #[cfg(windows)]
    if metal_list(this) {
        use crate::native_metal::producer::ProducerError;
        let entry = census::enter(
            census::Method::ClearDsv,
            [
                u64::from(flags),
                u64::from(count),
                u64::from(depth.to_bits()),
                u64::from(stencil),
            ],
        );
        if count > 0 || !rects.is_null() {
            match with_metal(this, |producer| {
                producer.refuse(
                    "ClearDepthStencilView: partial rectangles",
                    Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                )
            }) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        let resolved: Result<_, ProducerError> = (|| {
            let record = crate::descriptor::dsv_record(handle)
                .ok_or(ProducerError::unsupported("ClearDepthStencilView: no recorded view"))?;
            let resource = attachment_resource(
                record.resource,
                crate::resource::ATTACHMENT_USAGE_DEPTH,
                "ClearDepthStencilView: depth target is not registered with the host",
                crate::native_metal::queue::texture_registered,
                register_attachment_host,
            )?;
            let subresource = attachment_view_subresource(&record)?;
            Ok((resource, subresource, record.resource))
        })();
        let result = match resolved {
            Ok((resource, subresource, target)) => {
                let destination_range = watched_texture_range(target);
                if let Some((base, size)) = destination_range
                    && gpu_write_guard("ClearDepthStencilView", base, size).is_some()
                {
                    with_metal(this, |producer| {
                        producer.refuse(
                            "ClearDepthStencilView: the target overlaps a placed descriptor-heap page trailer",
                            Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                        )
                    })
                } else {
                    let result = with_metal(this, |producer| {
                        producer.clear_depth_stencil_subresource(
                            resource,
                            subresource,
                            flags & 1 != 0,
                            depth,
                            flags & 2 != 0,
                            stencil,
                        )
                    });
                    if matches!(result, MetalRun::Forwarded)
                        && let Some((base, size)) = destination_range
                    {
                        note_gpu_write_shaped("ClearDepthStencilView", base, size);
                    }
                    result
                }
            }
            Err(error) => with_metal(this, |_| Err(error)),
        };
        match result {
            MetalRun::Forwarded => entry.forwarded(),
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        ensure_state(list, record.resource, DEPTH_WRITE);
        let dsv = host.dsv(&texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list.ClearDepthStencilView(
                dsv,
                D3D12_CLEAR_FLAGS(flags as i32 & 3),
                depth,
                stencil,
                rects,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (`copy_mapped`:
/// an unmapped source page reads as zeros). Overlapping ranges move with
/// `memmove` when both ranges are committed.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        // Wire v3 has no CopyMemoryToMemoryX command, but it does carry the
        // equivalent `CopyBuffer`: both guest ranges are resolved, registered
        // and lowered exactly as `CopyBufferRegion`'s are, so the call is no
        // longer a named drop.
        let entry = census::enter(census::Method::CopyMemory, [len, dst, src, 0]);
        match with_metal(this, |producer| {
            let (source, destination) =
                crate::native_metal::queue::register_copy_buffers((src, len), (dst, len))
                    .map_err(|error| {
                        registration_refusal(
                            "CopyMemoryToMemoryX: a range is not registered with the host",
                            error,
                        )
                    })?;
            if gpu_write_guard("CopyMemoryToMemoryX", dst, len).is_some() {
                return producer.refuse(
                    "CopyMemoryToMemoryX: the destination overlaps a placed descriptor-heap page trailer",
                    Some(victory_metal::wire_v3::OP_COPY_BUFFER),
                );
            }
            let result = lower_copy_memory(producer, &source, src, &destination, dst, len);
            if result.is_ok() {
                note_gpu_write("CopyMemoryToMemoryX", dst, len);
            }
            result
        }) {
            MetalRun::Forwarded => {
                census::note_copy_bytes(len);
                entry.forwarded();
            }
            MetalRun::Refused => entry.refused(),
            // A null list names no producer; the call is still counted, not
            // silently lost.
            MetalRun::NotRun => entry.dropped(),
        }
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        if src.abs_diff(dst) >= len {
            list.defer_copy(dst as *mut u8, src as *const u8, len as usize);
        } else {
            list.defer_move(dst as *mut u8, src as *const u8, len as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// The in-allocation byte offset of `address` inside the resolved `range`.
///
/// The same relation a root buffer view and a guest texture upload use: the
/// share window starts at the allocation's `byte_offset` and the guest
/// address's page offset is exact, so an unaligned address stays exact.
#[cfg(any(windows, test))]
fn range_offset(range: &crate::native_metal::bindings::GuestRange, address: u64) -> Option<u64> {
    range
        .byte_offset
        .checked_add(address & (crate::native_metal::bindings::PAGE - 1))
}

/// Lowers one `CopyMemoryToMemoryX` of two already-resolved ranges onto a
/// `CopyBuffer` command.
///
/// `CopyMemoryToMemoryX` names guest GPU addresses, so the caller resolves
/// both ranges (and registers their allocations) first. Same-allocation
/// overlap is refused by name: a wire buffer copy has no `memmove` ordering,
/// so one command reading and writing the same bytes is undefined.
#[cfg(any(windows, test))]
fn lower_copy_memory(
    producer: &mut crate::native_metal::producer::MetalProducer,
    source: &crate::native_metal::bindings::GuestRange,
    source_address: u64,
    destination: &crate::native_metal::bindings::GuestRange,
    destination_address: u64,
    len: u64,
) -> Result<(), crate::native_metal::producer::ProducerError> {
    use crate::native_metal::producer::{ProducerError, ResourceId};

    let refuse = |why: &'static str| {
        ProducerError::unsupported_opcode(why, victory_metal::wire_v3::OP_COPY_BUFFER)
    };
    if len == 0 || !len.is_multiple_of(4) {
        return Err(refuse(
            "CopyMemoryToMemoryX: the byte length is zero or not 4-byte aligned",
        ));
    }
    let source_offset = range_offset(source, source_address)
        .ok_or_else(|| refuse("CopyMemoryToMemoryX: the source offset overflows"))?;
    let destination_offset = range_offset(destination, destination_address)
        .ok_or_else(|| refuse("CopyMemoryToMemoryX: the destination offset overflows"))?;
    if !source_offset.is_multiple_of(4) || !destination_offset.is_multiple_of(4) {
        return Err(refuse(
            "CopyMemoryToMemoryX: a guest address is not 4-byte aligned",
        ));
    }
    if source.allocation_id == destination.allocation_id
        && source_offset.abs_diff(destination_offset) < len
    {
        return Err(refuse(
            "CopyMemoryToMemoryX: the source and destination overlap in one allocation",
        ));
    }
    let source = ResourceId::from_range(source)?;
    let destination = ResourceId::from_range(destination)?;
    producer.copy_buffer(
        source,
        source_offset,
        destination,
        destination_offset,
        len,
    )
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, which the
/// host has no use for (the ray-tracing builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListDispatch);
    #[cfg(windows)]
    state::dispatch(this, x, y, z);
    #[cfg(not(windows))]
    {
        let _ = (this, x, y, z);
        count_dispatch();
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        note_last_pipeline(this, pipeline);
        set_native_pipeline(this, pipeline);
        return;
    }
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// The named operation a compute dispatch reports after its PSO bind was
/// refused.
///
/// It carries the refusal's static class word, so the command-drop census names
/// the translation or host failure instead of collapsing into a bare
/// `missing_pipeline`. The command still drops; nothing is fabricated.
#[cfg(any(windows, test))]
fn compute_refusal_operation(refusal: &crate::pipeline::Refusal) -> &'static str {
    use crate::native_metal::pso::RefusalClass;
    match refusal.class() {
        RefusalClass::Translation => {
            "the compute PSO's DXIL translation was refused (translation)"
        }
        RefusalClass::HostTranslation => {
            "the host refused to translate the compute PSO (host-translation)"
        }
        RefusalClass::NoDxil | RefusalClass::Container => {
            "the compute PSO carries no usable DXIL module"
        }
        RefusalClass::UnsupportedStage => {
            "the compute PSO names a stage this host cannot register"
        }
        RefusalClass::ConverterUnavailable => {
            "no converter was available for the compute PSO"
        }
        RefusalClass::HostRefused | RefusalClass::LibraryCreate => {
            "the host refused to create the compute PSO"
        }
        _ => "the compute PSO could not be registered with the host",
    }
}

/// The native host pipeline of a PSO being bound, with the aarch64 unit test
/// consulting its synthetic registry instead of translating.
#[cfg(windows)]
fn native_pipeline_for_bind(
    pipeline: This,
) -> Result<crate::pipeline::NativePipeline, crate::pipeline::Refusal> {
    crate::pipeline::native_pipeline(pipeline)
}

#[cfg(all(test, not(windows)))]
fn native_pipeline_for_bind(
    pipeline: This,
) -> Result<crate::pipeline::NativePipeline, crate::pipeline::Refusal> {
    test_pipelines::native_pipeline(pipeline)
}

/// Binds the `pInitialState` a list generation was created or reset with into
/// the native producer.
///
/// D3D12 keeps the initial PSO on the list; the producer would otherwise start
/// every generation with no pipeline, so an `ExecuteIndirect(dispatch)` on a
/// list whose only bind was that initial PSO is refused with "no compute
/// pipeline was bound on this list generation". Only the actual argument is
/// used — a null initial PSO binds nothing here (and, on `Reset`, leaves the
/// compute binding carried by `reset_native` in place).
///
/// A non-Windows build has no producer to bind into, so this is a no-op there.
fn bind_initial_pipeline(this: This, pipeline: This) {
    if pipeline.is_null() {
        return;
    }
    // Only the native backend has a producer to bind into; the D3D12 path
    // keeps the initial PSO in `draw::State` and must not start a native
    // translation here.
    #[cfg(windows)]
    if !crate::backend::metal_selected() {
        return;
    }
    #[cfg(windows)]
    note_last_pipeline(this, pipeline);
    #[cfg(any(windows, test))]
    set_native_pipeline(this, pipeline);
    #[cfg(not(any(windows, test)))]
    let _ = this;
}

/// Clears the attached native producer for a new list generation.
///
/// `Reset` starts the generation empty except for the compute binding the list
/// carried over (see `MetalList::reset`); the previous recording's graphics,
/// mesh, bindings and commands never leak into it. The subsequent initial-PSO
/// bind, if any, is applied after this and replaces the carried compute
/// binding when it names a compute PSO.
#[cfg(any(windows, test))]
fn reset_native(this: This) {
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(metal) = metal.as_mut() {
        // The generation being reset never reached `ExecuteCommandLists` (or
        // already did and its writes were attached at enqueue), so anything
        // still staged is a recording that must not run.
        crate::native_metal::queue::discard_native_writes(metal.producer().identity().list_id);
        if let Err(error) = metal.reset() {
            metal.note_error(error);
        }
    }
}

/// Test-only native pipeline registry for the aarch64 unit test.
///
/// The Metal producer and the list wiring compile on aarch64, but title PSO
/// translation lives behind `cfg(windows)`. The unit test registers a synthetic
/// compute PSO's host id here; `set_native_pipeline` consults this map instead
/// of translating, so the proof runs against the real producer and the real
/// list entry points without a host conversion. A pointer that was not
/// registered is refused, never treated as a pipeline.
#[cfg(all(test, not(windows)))]
mod test_pipelines {
    use super::This;
    use crate::native_metal::producer::StageUserData;
    use crate::pipeline::{NativePipeline, Refusal};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    struct Registered {
        stages: Vec<&'static str>,
        id: u64,
    }

    static REGISTERED: Mutex<Option<HashMap<usize, Registered>>> = Mutex::new(None);

    fn with<R>(f: impl FnOnce(&mut HashMap<usize, Registered>) -> R) -> R {
        let mut map = REGISTERED.lock().unwrap_or_else(|e| e.into_inner());
        f(map.get_or_insert_with(HashMap::new))
    }

    /// Registers `pipeline`'s synthetic host id and stages.
    pub(super) fn register(pipeline: This, id: u64, stages: &[&'static str]) {
        with(|map| {
            map.insert(
                pipeline as usize,
                Registered {
                    stages: stages.to_vec(),
                    id,
                },
            );
        });
    }

    /// Forgets a registration (the test releases the PSO afterwards).
    pub(super) fn forget(pipeline: This) {
        with(|map| {
            map.remove(&(pipeline as usize));
        });
    }

    /// The stages `set_native_pipeline` would read from the PSO.
    pub(super) fn stages(pipeline: This) -> Vec<&'static str> {
        with(|map| {
            map.get(&(pipeline as usize))
                .map(|registered| registered.stages.clone())
                .unwrap_or_else(|| vec!["unregistered"])
        })
    }

    /// The synthetic host pipeline, or a refusal for an unregistered pointer.
    pub(super) fn native_pipeline(pipeline: This) -> Result<NativePipeline, Refusal> {
        with(|map| match map.get(&(pipeline as usize)) {
            Some(registered) => Ok(NativePipeline {
                id: registered.id,
                user_data: Arc::<[StageUserData]>::from(Vec::new()),
                placeholder: false,
            }),
            None => Err(Refusal::new(
                crate::native_metal::pso::AttemptKind::Compute,
                crate::native_metal::pso::RefusalClass::UnsupportedStage,
                "no synthetic native pipeline is registered for this pointer",
            )),
        })
    }
}

/// `SetPipelineState` on the native path: the list names the host's own
/// pipeline id, never the title's pointer.
///
/// Every PSO family is registered on first use (`pipeline::native_pipeline`):
/// a compute PSO uses the original kind 4 v1 frame, and a graphics or mesh PSO
/// uses the version 2 frame with one library per stage, the encoded
/// `PipelineState`, the ABI and the root-signature bytes. The id the host
/// answers with (kind 129) is what the producer records for
/// `SetComputePipeline`, `SetPipeline` or `SetMeshPipeline`.
///
/// A refusal is a fail-safe state, not a failed creation: the PSO stays a
/// valid, non-null COM object, the stage's previous host pipeline is cleared so
/// a following draw or dispatch is refused (and counted) instead of running
/// with an id the host never registered, and the refusal is counted exactly
/// once with its class. Nothing is silently skipped and nothing falls back to
/// D3DMetal.
#[cfg(any(windows, test))]
fn set_native_pipeline(list: This, pipeline: This) {
    use victory_metal::wire_v3::{
        OP_SET_COMPUTE_PIPELINE, OP_SET_GRAPHICS_PIPELINE, OP_SET_MESH_PIPELINE,
    };

    if pipeline.is_null() {
        with_metal(list, |producer| {
            // `SetPipelineState(NULL)` leaves no stage bound: a following draw
            // or dispatch must not reuse the previous pipeline.
            producer.clear_pipeline_state();
            producer.refuse("SetPipelineState(null)", Some(OP_SET_GRAPHICS_PIPELINE))
        });
        return;
    }
    #[cfg(windows)]
    let stages = crate::pipeline::stage_names(pipeline);
    #[cfg(all(test, not(windows)))]
    let stages = test_pipelines::stages(pipeline);
    if stages.iter().all(|stage| *stage == "compute") {
        match native_pipeline_for_bind(pipeline) {
            Ok(pipeline) => {
                if pipeline.placeholder {
                    // The host made the no-op placeholder for a compute PSO
                    // whose own program the lowering refused. Binding it keeps
                    // the title's state valid; every dispatch is a counted
                    // no-op (see `MetalProducer::set_compute_placeholder`).
                    with_metal(list, |producer| {
                        producer.set_compute_placeholder(pipeline.id);
                        Ok(())
                    });
                } else {
                    with_metal(list, |producer| {
                        producer.bind_stage_user_data(
                            crate::native_metal::producer::RootSignatureStage::Compute,
                            pipeline.user_data,
                        );
                        producer.set_compute_pipeline(pipeline.id)
                    });
                    #[cfg(windows)]
                    note_translated_dirty(
                        list,
                        crate::native_metal::producer::RootSignatureStage::Compute,
                    );
                }
            }
            Err(refusal) => {
                // A PSO with no stage is counted as graphics by the census;
                // only a real compute attempt clears the compute binding.
                let refused = if refusal.kind() == crate::native_metal::pso::AttemptKind::Compute {
                    crate::native_metal::producer::RefusedStage::Compute
                } else {
                    crate::native_metal::producer::RefusedStage::Graphics
                };
                with_metal(list, |producer| {
                    // Clear the stage first: a dispatch after this bind must be
                    // refused, never run with the previous (registered) id.
                    // The refusal class travels with the cleared stage, so the
                    // following dispatch names the translation/host failure
                    // instead of a bare missing pipeline.
                    if matches!(
                        refused,
                        crate::native_metal::producer::RefusedStage::Compute
                    ) {
                        producer.set_compute_pipeline_refused(compute_refusal_operation(&refusal));
                    } else {
                        producer.set_pipeline_refused(refused);
                    }
                    producer.refuse(
                        "SetPipelineState: the compute PSO could not be registered with the host",
                        Some(OP_SET_COMPUTE_PIPELINE),
                    )
                });
                tracing::warn!(
                    error = refusal.reason(),
                    class = refusal.class().name(),
                    "native compute pipeline registration refused"
                );
            }
        }
        return;
    }
    let (stage, opcode) = if stages.iter().any(|stage| *stage == "mesh") {
        ("mesh", OP_SET_MESH_PIPELINE)
    } else {
        ("graphics", OP_SET_GRAPHICS_PIPELINE)
    };
    match native_pipeline_for_bind(pipeline) {
        Ok(registered) => {
            let id = registered.id;
            tracing::info!(?pipeline, stage, id, "native pipeline registered");
            with_metal(list, |producer| {
                producer.bind_stage_user_data(
                    crate::native_metal::producer::RootSignatureStage::Graphics,
                    registered.user_data,
                );
                if stage == "mesh" {
                    producer.set_mesh_pipeline(id)
                } else {
                    producer.set_pipeline(id)
                }
            });
            #[cfg(windows)]
            note_translated_dirty(
                list,
                crate::native_metal::producer::RootSignatureStage::Graphics,
            );
        }
        Err(refusal) => {
            tracing::warn!(
                ?pipeline,
                stage,
                error = refusal.reason(),
                class = refusal.class().name(),
                "VICTORY_BACKEND=metal: the {stage} PSO could not be registered with the host"
            );
            // `native_pipeline` already counted this refusal exactly once
            // (the registrant records its own outcome; the earlier paths
            // record through the pipeline's `Registration`), so nothing is
            // counted again here.
            let operation = if refusal.reason().contains("Vertex") {
                "SetPipelineState: the vertex stage could not be registered with the host"
            } else if refusal.reason().contains("Pixel") {
                "SetPipelineState: the pixel stage could not be registered with the host"
            } else if refusal.reason().contains("Mesh") {
                "SetPipelineState: the mesh stage could not be registered with the host"
            } else if stage == "mesh" {
                "SetPipelineState: the mesh PSO could not be registered with the host"
            } else {
                "SetPipelineState: the graphics PSO could not be registered with the host"
            };
            let refused = if stage == "mesh" {
                crate::native_metal::producer::RefusedStage::Mesh
            } else {
                crate::native_metal::producer::RefusedStage::Graphics
            };
            with_metal(list, |producer| {
                producer.set_pipeline_refused(refused);
                producer.refuse(operation, Some(opcode))
            });
        }
    }
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. Host lists order
/// their own work and every submission is waited for, so there is nothing
/// to do.
extern "system" fn sync(_: This, _flags: u32, _control: u32, _address: u64, _size: u64) {}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. Grand Theft Auto VI's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size)
        .ok()
        .and_then(|s| s.checked_add(align))
    else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Memory [`allocate_upload`] hands out, zeroed, freed when the list is
/// reset. On Windows it lies in [4 GiB, 2^40), where translated shaders
/// find title memory by address (`crate::memory`; the console's GPU
/// addresses have 40 bits), and is a buffer of its own to the host copies
/// (`crate::shadow`), so its copy is exactly it.
struct Upload {
    #[cfg(windows)]
    at: usize,
    #[cfg(windows)]
    len: usize,
    #[cfg(not(windows))]
    block: Vec<u8>,
}

impl Upload {
    #[cfg(windows)]
    fn new(len: usize) -> Option<Upload> {
        use windows_sys::Win32::System::Memory::{
            MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE,
            MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut _,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut _,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // Watched like the title's pools: copies take only written pages.
        // SAFETY: a fresh allocation; the parameter points at `requirements`,
        // which outlives the call.
        let at = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                &mut parameter,
                1,
            )
        } as usize;
        if at == 0 {
            return None;
        }
        crate::shadow::register(at, at as u64, len as u64);
        UPLOADS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS[1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
        Some(Upload { at, len })
    }

    #[cfg(not(windows))]
    fn new(len: usize) -> Option<Upload> {
        Some(Upload {
            block: vec![0; len],
        })
    }

    fn start(&self) -> *mut u8 {
        #[cfg(windows)]
        return self.at as *mut u8;
        #[cfg(not(windows))]
        return self.block.as_ptr().cast_mut();
    }
}

#[cfg(windows)]
impl Drop for Upload {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        crate::shadow::unregister(self.at, self.at as u64);
        UPLOADS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS[1].fetch_sub(self.len as u64, std::sync::atomic::Ordering::Relaxed);
        // Not guarded any more: memory allocated here next is new.
        crate::watch::title_memory_remapped(self.at, self.len);
        // SAFETY: our allocation; lists that still use its copy hold that.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

// SAFETY: plain memory, handed out once.
#[cfg(windows)]
unsafe impl Send for Upload {}

/// Live list upload blocks and their bytes (the statistics).
#[cfg(windows)]
pub(crate) static UPLOADS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Draw state the host has no use for (depth bounds, depth order and shading
/// rate hints): any arguments, nothing returned.
///
/// Every table slot that used to point here is now wired to a named handler
/// or refused by name; the stub remains only as the sentinel the table audit
/// ([`tests::no_list_slot_is_a_silent_state_drop`]) asserts against, so a
/// silent drop added later fails the suite.
#[allow(dead_code)]
extern "system" fn ignored_state(_: This) {
    census::sentinel("ignored_state");
}

extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    #[cfg(windows)]
    with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    #[cfg(not(windows))]
    let _ = (this, min, max);
}

/// The 0x470 `SetStateX` state-flush census.
///
/// The console's command list has a `SetStateX(state)` method that commits a
/// state block the title already built for its current pipeline. The title
/// calls it only after a pipeline change and skips it when the block pointer
/// equals the last one it committed, so by the time it reaches the list every
/// state it carries was already recorded through `SetPipelineState`, the root
/// signature and the explicit setters. The call is therefore consumed without
/// a Wire v3 command, but it is never dropped silently: the census below names
/// it `state_flush` and reports whether its block matched the tracked pipeline
/// and which shape its argument had.
#[cfg(any(windows, test))]
mod state_flush {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Every 0x470 call the list consumed.
    pub(super) const CALLS: usize = 0;
    /// The block pointer equalled the pipeline last set on this list.
    pub(super) const SAME_PIPELINE: usize = 1;
    /// The block pointer differed from a non-zero last pipeline.
    pub(super) const CHANGED_PIPELINE: usize = 2;
    /// No pipeline had been set on this list yet.
    pub(super) const NO_PIPELINE: usize = 3;
    /// The argument was zero.
    pub(super) const VALUE_ZERO: usize = 4;
    /// The argument fitted in 16 bits (a flag or an index, not an address).
    pub(super) const VALUE_SMALL: usize = 5;
    /// The argument fitted in 32 bits.
    pub(super) const VALUE_LOW: usize = 6;
    /// The argument looked like the title's low-memory window (below 2^40).
    pub(super) const VALUE_GUEST: usize = 7;
    /// The argument was above 2^40: a title image or allocator address, as
    /// Boot #19's 0x6fff... block pointer was.
    pub(super) const VALUE_HIGH: usize = 8;
    /// The static counter names, in the order of the constants above.
    pub(super) const NAMES: [&str; 9] = [
        "state_flush",
        "state_flush_same_pipeline",
        "state_flush_changed_pipeline",
        "state_flush_no_pipeline",
        "state_flush_value_zero",
        "state_flush_value_small",
        "state_flush_value_low",
        "state_flush_value_guest",
        "state_flush_value_high",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// Which shape the state pointer has. Only the class is kept: the value
    /// itself may name title memory and is never logged.
    fn value_class(value: u64) -> usize {
        match value {
            0 => VALUE_ZERO,
            v if v < 0x1_0000 => VALUE_SMALL,
            v if v < 1 << 32 => VALUE_LOW,
            v if v < 1 << 40 => VALUE_GUEST,
            _ => VALUE_HIGH,
        }
    }

    /// Counts one consumed state flush. `value` is the title's state-block
    /// pointer and `last` the pipeline last set on the list; neither is
    /// logged, only which class the call fell into.
    pub(super) fn note(value: u64, last: u64) {
        let count = COUNTS[CALLS].fetch_add(1, Relaxed) + 1;
        if value != 0 && value == last {
            COUNTS[SAME_PIPELINE].fetch_add(1, Relaxed);
        } else if last != 0 {
            COUNTS[CHANGED_PIPELINE].fetch_add(1, Relaxed);
        } else {
            COUNTS[NO_PIPELINE].fetch_add(1, Relaxed);
        }
        COUNTS[value_class(value)].fetch_add(1, Relaxed);
        if count.is_power_of_two() {
            let [calls, same, changed, none, zero, small, low, guest, high] =
                std::array::from_fn(|i| COUNTS[i].load(Relaxed));
            tracing::info!(
                state_flush = calls,
                state_flush_same_pipeline = same,
                state_flush_changed_pipeline = changed,
                state_flush_no_pipeline = none,
                state_flush_value_zero = zero,
                state_flush_value_small = small,
                state_flush_value_low = low,
                state_flush_value_guest = guest,
                state_flush_value_high = high,
                "draw-list state flush census"
            );
        }
    }

    /// The counters, in [`NAMES`] order.
    #[cfg(test)]
    pub(super) fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }
}

/// Records the pipeline a title set on this list, for [`state_flush`].
#[cfg(windows)]
fn note_last_pipeline(this: This, pipeline: This) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    list.last_pipeline
        .store(pipeline as usize as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Consumes one 0x470 `SetStateX` state flush and counts it.
#[cfg(windows)]
fn note_state_flush(this: This, value: u64) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let last = list
        .last_pipeline
        .load(std::sync::atomic::Ordering::Relaxed);
    state_flush::note(value, last);
}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{
        MetalRun, This, clear_vertex_strides, metal_resource, record_class, with_metal, with_state,
    };
    use crate::backend::GpuBackend;
    use crate::draw::{IndexView, VertexView};
    use crate::native_metal::producer::{
        DepthTarget, ProducerError, RenderTarget, RootSignatureStage,
    };
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    fn metal() -> bool {
        GpuBackend::from_env() == GpuBackend::Metal
    }

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        if metal() {
            with_metal(this, |p| p.set_topology_value(topology));
            return;
        }
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);

        if metal() {
            let views = items(viewports, count);
            with_metal(this, |p| match views {
                [view] => p.set_viewport(
                    view.TopLeftX,
                    view.TopLeftY,
                    view.Width,
                    view.Height,
                    view.MinDepth,
                    view.MaxDepth,
                ),
                _ => p.refuse(
                    "RSSetViewports: more than one viewport",
                    Some(victory_metal::wire_v3::OP_SET_VIEWPORT),
                ),
            });
            return;
        }
        with_state(this, |list, s| s.viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        if metal() {
            let rects = items(rects, count);
            with_metal(this, |p| match rects {
                [rect] => p.set_scissor_edges(rect.left, rect.top, rect.right, rect.bottom),
                _ => p.refuse(
                    "RSSetScissorRects: more than one rectangle",
                    Some(victory_metal::wire_v3::OP_SET_SCISSOR),
                ),
            });
            return;
        }
        with_state(this, |list, s| s.scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        // SAFETY: the title passes four floats or null.
        with_state(this, |list, s| {
            s.blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        with_state(this, |list, s| s.stencil_ref(list, reference));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        let slots = items(heaps, count);
        // The native backend has no host D3D12 list, so `with_state` returns
        // before recording: audit the title's binding directly, else the bind
        // is dropped silently and the census stays at zero.
        #[cfg(windows)]
        if metal() {
            crate::draw::State::record_native_heaps(slots);
            // ADR-064: the active heaps must reach the producer even though
            // the native backend has no host D3D12 list.
            super::record_active_heaps(this, slots);
            return;
        }
        with_state(this, |_, s| s.set_heaps(slots));
    }

    /// `SetComputeRootSignature(root signature)`: recorded on the producer.
    ///
    /// Wire v3 has no root-signature command: the host binds the PSO's own
    /// root signature when it registers that PSO, so the commit is carried as
    /// producer state (a later PSO comparison can see it). A null pointer
    /// unbinds the signature, as D3D12 allows.
    pub(super) extern "system" fn compute_root_signature(this: This, signature: This) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListRootBind);
        if metal() {
            with_metal(this, |p| {
                p.commit_root_signature(RootSignatureStage::Compute, signature as usize as u64)
            });
        }
    }

    /// `SetGraphicsRootSignature(root signature)`: the graphics twin of
    /// [`compute_root_signature`].
    pub(super) extern "system" fn graphics_root_signature(this: This, signature: This) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListRootBind);
        if metal() {
            with_metal(this, |p| {
                p.commit_root_signature(RootSignatureStage::Graphics, signature as usize as u64)
            });
        }
    }

    /// `D3D12_DISCARD_REGION`: rectangles, then the subresource range.
    #[repr(C)]
    pub(super) struct DiscardRegion {
        rects: u32,
        rectangles: *const RECT,
        first_subresource: u32,
        subresources: u32,
    }

    /// `DiscardResource(resource, region)`: discarded contents are undefined,
    /// so clearing the bound target to zero is a valid outcome and reuses the
    /// existing clear lowering. A partial discard (rectangles or a subresource
    /// range) has no Wire v3 equivalent and is refused by name.
    pub(super) extern "system" fn discard_resource(
        this: This,
        resource: This,
        region: *const DiscardRegion,
    ) {        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListOther);

        if !metal() {
            let _ = (this, resource, region);
            return;
        }
        let entry = super::census::enter(
            super::census::Method::Discard,
            [
                u64::from(!resource.is_null()),
                u64::from(!region.is_null()),
                0,
                0,
            ],
        );
        let result = with_metal(this, |producer| {
            use victory_metal::wire_v3::OP_BEGIN_RENDER_PASS;
            let discard_refused = |why: &'static str| {
                ProducerError::unsupported_opcode(why, OP_BEGIN_RENDER_PASS)
            };
            if resource.is_null() {
                return producer.refuse("DiscardResource: no resource", Some(OP_BEGIN_RENDER_PASS));
            }
            // SAFETY: the title passes a region description or null.
            if let Some(region) = unsafe { region.as_ref() } {
                // D3D12's "all subresources" is `-1`; a range that names the
                // only subresource is the same discard.
                let whole_range = region.first_subresource == 0
                    && (region.subresources == u32::MAX
                        || (region.subresources == 1
                            && crate::resource::texture_subresource(resource, 1).is_none()));
                if region.rects != 0 || !region.rectangles.is_null() || !whole_range {
                    return Err(discard_refused(
                        "DiscardResource: a partial discard (rectangles or subresources)",
                    ));
                }
            }
            let target = metal_resource(resource)
                .ok_or(discard_refused("DiscardResource: no guest allocation"))?;
            match producer.clear_render_target(target, [0.0; 4]) {
                Ok(()) => Ok(()),
                Err(_) => producer
                    .clear_depth_stencil(target, true, 1.0, true, 0)
                    .map_err(|_| discard_refused(
                        "DiscardResource: the resource is not a bound render target",
                    )),
            }
        });
        match result {
            MetalRun::Forwarded => entry.forwarded(),
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
    }

    /// 0x248: a pixel-shader depth-order hint. Wire v3 carries no command for
    /// it, so the producer records the value and counts it; the hint is never
    /// a refusal and never drops a draw.
    pub(super) extern "system" fn pixel_depth_order(this: This, order: u32) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        if metal() {
            with_metal(this, |producer| {
                producer.set_pixel_shader_depth_order(order)
            });
        }
    }

    /// 0x3e0: a shading-rate hint. Wire v3 carries no command for it, so the
    /// producer records the value and counts it; the hint is never a refusal
    /// and never drops a draw.
    pub(super) extern "system" fn shading_rate(this: This, flags: u32) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);
        if metal() {
            with_metal(this, |producer| producer.set_shading_rate(flags));
        }
    }

    /// 0x470 `(u64)` on newer lists: `SetStateX`, the title's state flush.
    ///
    /// The title commits a state block it already built for its current
    /// pipeline; every state in it (pipeline, root signature, the explicit
    /// setters) was recorded through those calls first. Consuming it adds no
    /// Wire v3 command; [`super::state_flush`] names and counts it.
    pub(super) extern "system" fn unknown_state_flush(this: This, value: u64) {
        super::census::sentinel("unknown_state_flush");
        if metal() {
            super::note_state_flush(this, value);
        }
    }
    /// `ClearUnorderedAccessViewUint(GPU handle, CPU handle, resource,
    /// values, rectangle count, rectangles)`.
    pub(super) extern "system" fn clear_unordered_uint(
        this: This,
        _gpu: u64,
        cpu: u64,
        _resource: This,
        values: *const [u32; 4],
        count: u32,
        rects: *const RECT,
    ) {        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListClear);

        clear_unordered(this, cpu, values, false, items(rects, count));
    }
    /// `ClearUnorderedAccessViewFloat`, the same with four floats.
    pub(super) extern "system" fn clear_unordered_float(
        this: This,
        _gpu: u64,
        cpu: u64,
        _resource: This,
        values: *const [u32; 4],
        count: u32,
        rects: *const RECT,
    ) {        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListClear);

        clear_unordered(this, cpu, values, true, items(rects, count));
    }
    fn clear_unordered(this: This, cpu: u64, values: *const [u32; 4], float: bool, rects: &[RECT]) {
        if metal() {
            // Wire v3 has no ClearUnorderedAccessView command: the call is
            // counted as a drop instead of vanishing into a no-op host-state
            // setter (which the native backend does not run).
            super::census::enter(
                super::census::Method::ClearUnordered,
                [rects.len() as u64, u64::from(float), 0, 0],
            )
            .dropped();
            return;
        }
        // SAFETY: the title passes four values (null is tolerated).
        let Some(&values) = (unsafe { values.as_ref() }) else {
            return;
        };
        with_state(this, |list, s| {
            s.clear_unordered(list, cpu, values, float, rects);
        });
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListDescriptorBind);
        let _table = crate::guest_timing::guard(crate::guest_timing::Bucket::DescriptorXlate);
        if metal() {
            super::bind_compute_descriptor_table(this, slot, handle);
            return;
        }
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    /// Descriptor tables and root views carry guest GPU addresses; the
    /// native path resolves them through the installed
    /// `crate::native_metal::bindings` resolver, pins the backing ranges and
    /// records the Wire v3 entry. A table whose layout cannot be determined
    /// is refused, never guessed.
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListDescriptorBind);
        let _table = crate::guest_timing::guard(crate::guest_timing::Bucket::DescriptorXlate);
        if metal() {
            super::bind_graphics_descriptor_table(this, slot, handle);
            return;
        }
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        if metal() {
            with_metal(this, |p| {
                p.set_compute_root_constants_at(
                    slot,
                    victory_shader::emit::USER_DATA_SPACE as u16,
                    &[value],
                    offset,
                )
            });
            return;
        }
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        if metal() {
            let mut recorded = None;
            with_metal(this, |p| {
                let result = p.set_graphics_root_constants_at(
                    slot,
                    victory_shader::emit::USER_DATA_SPACE as u16,
                    &[value],
                    offset,
                );
                recorded = Some(result.is_ok());
                result
            });
            match recorded {
                Some(true) => crate::native_metal::telemetry::note_graphics_root_argument_recorded(),
                Some(false) => crate::native_metal::telemetry::note_graphics_root_argument_dropped(),
                None => {}
            }
            return;
        }
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        if metal() {
            let values = items(values, count);
            with_metal(this, |p| {
                p.set_compute_root_constants_at(
                    slot,
                    victory_shader::emit::USER_DATA_SPACE as u16,
                    values,
                    offset,
                )
            });
            return;
        }
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        if metal() {
            let values = items(values, count);
            let mut recorded = None;
            with_metal(this, |p| {
                let result = p.set_graphics_root_constants_at(
                    slot,
                    victory_shader::emit::USER_DATA_SPACE as u16,
                    values,
                    offset,
                );
                recorded = Some(result.is_ok());
                result
            });
            match recorded {
                Some(true) => crate::native_metal::telemetry::note_graphics_root_argument_recorded(),
                Some(false) => crate::native_metal::telemetry::note_graphics_root_argument_dropped(),
                None => {}
            }
            return;
        }
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
        if metal() {
            super::bind_compute_root_view(this, slot, address, true);
            return;
        }
        compute_view(this, slot, address);
    }
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        if metal() {
            super::bind_compute_root_view(this, slot, address, false);
            return;
        }
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
        if metal() {
            super::bind_graphics_root_view(this, slot, address, true);
            return;
        }
        graphics_view(this, slot, address);
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        if metal() {
            super::bind_graphics_root_view(this, slot, address, false);
            return;
        }
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        if metal() {
            // SAFETY: the title passes a view or null; `MetalIndexView` has
            // the same `repr(C)` layout.
            let view = unsafe { view.cast::<super::MetalIndexView>().as_ref() }.copied();
            match view {
                Some(view) => {
                    super::bind_index_buffer(this, view.address, u64::from(view.size), view.format)
                }
                // A null view is D3D12's legal unbind: clear the recorded
                // binding (no wire command) and count it, never a refusal.
                None => {
                    with_metal(this, |p| p.unbind_index_buffer());
                }
            }
            return;
        }
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);

        if metal() {
            if views.is_null() {
                clear_vertex_strides(start, count);
                with_metal(this, |p| p.clear_vertex_buffers(start, count));
            } else {
                super::bind_vertex_buffers(
                    this,
                    start,
                    items(views.cast::<super::MetalVertexView>(), count),
                );
            }
            return;
        }
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListStateBind);

        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        if super::metal_list(this) {
            // Resolve and register every attachment before the producer is
            // locked: registration is blocking I/O (a kind 8 frame), and a
            // target this session has not registered would make the host refuse
            // the pass with `UnknownHandle` (ADR-054).
            let mut colors = Vec::with_capacity(handles.len());
            for &handle in &handles {
                let resolved: Result<_, ProducerError> = (|| {
                    let record =
                        crate::descriptor::rtv_record(handle).ok_or(ProducerError::unsupported(
                            "OMSetRenderTargets: render target with no recorded view",
                        ))?;
                    let resource = super::attachment_resource(
                        record.resource,
                        crate::resource::ATTACHMENT_USAGE_COLOR,
                        "OMSetRenderTargets: render target is not registered with the host",
                        crate::native_metal::queue::texture_registered,
                        super::register_attachment_host,
                    )?;
                    let (mip_level, slice) = super::attachment_view_subresource(&record)?;
                    Ok((
                        RenderTarget {
                            mip_level,
                            slice,
                            view_format: record.color_view_format(),
                            ..RenderTarget::new(resource)
                        },
                        record.resource,
                    ))
                })();
                match resolved {
                    Ok((target, resource)) => {
                        let destination_range = super::watched_texture_range(resource);
                        if let Some((base, size)) = destination_range
                            && super::gpu_write_guard("OMSetRenderTargets.color", base, size).is_some()
                        {
                            with_metal(this, |producer| {
                                producer.refuse(
                                    "OMSetRenderTargets: a colour target overlaps a placed descriptor-heap page trailer",
                                    Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                                )
                            });
                            return;
                        }
                        if let Some((base, size)) = destination_range {
                            super::note_gpu_write_shaped("OMSetRenderTargets.color", base, size);
                        }
                        colors.push(target);
                    }
                    Err(error) => {
                        with_metal(this, |_| Err(error));
                        return;
                    }
                }
            }
            let depth = if depth == 0 {
                None
            } else {
                let resolved: Result<_, ProducerError> = (|| {
                    let record = crate::descriptor::dsv_record(depth).ok_or(
                        ProducerError::unsupported(
                            "OMSetRenderTargets: depth target with no recorded view",
                        ),
                    )?;
                    let resource = super::attachment_resource(
                        record.resource,
                        crate::resource::ATTACHMENT_USAGE_DEPTH,
                        "OMSetRenderTargets: depth target is not registered with the host",
                        crate::native_metal::queue::texture_registered,
                        super::register_attachment_host,
                    )?;
                    let (mip_level, slice) = super::attachment_view_subresource(&record)?;
                    Ok((
                        DepthTarget {
                            mip_level,
                            slice,
                            ..DepthTarget::new(resource)
                        },
                        record.resource,
                    ))
                })();
                match resolved {
                    Ok((target, resource)) => {
                        let destination_range = super::watched_texture_range(resource);
                        if let Some((base, size)) = destination_range
                            && super::gpu_write_guard("OMSetRenderTargets.depth", base, size).is_some()
                        {
                            with_metal(this, |producer| {
                                producer.refuse(
                                    "OMSetRenderTargets: a depth target overlaps a placed descriptor-heap page trailer",
                                    Some(victory_metal::wire_v3::OP_BEGIN_RENDER_PASS),
                                )
                            });
                            return;
                        }
                        if let Some((base, size)) = destination_range {
                            super::note_gpu_write_shaped("OMSetRenderTargets.depth", base, size);
                        }
                        Some(target)
                    }
                    Err(error) => {
                        with_metal(this, |_| Err(error));
                        return;
                    }
                }
            };
            with_metal(this, |p| p.set_render_targets(&colors, depth));
            return;
        }
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListDraw);
        super::count_draw();
        if metal() {
            let entry = super::census::enter(
                super::census::Method::DrawInstanced,
                [
                    u64::from(vertices),
                    u64::from(instances),
                    u64::from(first),
                    u64::from(first_instance),
                ],
            );
            super::publish_translated_table_entries(
                this,
                crate::native_metal::producer::RootSignatureStage::Graphics,
            );
            match with_metal(this, |p| p.draw(vertices, instances, first, first_instance)) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListDispatch);
        super::count_dispatch();
        if metal() {
            let entry = super::census::enter(
                super::census::Method::Dispatch,
                [u64::from(x), u64::from(y), u64::from(z), 0],
            );
            let site = crate::native_metal::list_fast::RecordSite {
                handle: this as usize,
                uploads: (!this.is_null()).then(|| super::metal_uploads(this)),
            };
            // One list lock: the core publishes the compute stage only when
            // the list says it is dirty, then records the dispatch.
            let run = super::with_metal_core(this, |list| {
                crate::native_metal::bindings::with_cached_resolver(|resolver| {
                    crate::native_metal::list_fast::record_dispatch(
                        list,
                        resolver.map(|resolver| &**resolver),
                        x,
                        y,
                        z,
                        site,
                        false,
                    )
                })
            });
            match run {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        with_state(this, |list, s| s.dispatch(list, x, y, z));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListDispatch);
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        if metal() {
            let entry = super::census::enter(
                super::census::Method::DispatchMesh,
                [u64::from(x), u64::from(y), u64::from(z), 0],
            );
            super::publish_translated_table_entries(
                this,
                crate::native_metal::producer::RootSignatureStage::Graphics,
            );
            match with_metal(this, |p| p.dispatch_mesh(x, y, z)) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if metal() {
            let entry = super::census::enter(
                super::census::Method::DispatchMesh,
                [u64::from(x), u64::from(indirect != 0), 0, 0],
            );
            if indirect == 0 {
                super::publish_translated_table_entries(
                    this,
                    crate::native_metal::producer::RootSignatureStage::Graphics,
                );
            }
            match with_metal(this, |p| {
                if indirect != 0 {
                    p.refuse(
                        "DispatchMeshX: indirect mesh dispatch",
                        Some(victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DISPATCH_MESH),
                    )
                } else {
                    p.dispatch_mesh(x, 1, 1)
                }
            }) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
        let _class = record_class(crate::guest_timing::Bucket::ListDrawIndexed);
        super::count_draw();
        if metal() {
            let entry = super::census::enter(
                super::census::Method::DrawIndexed,
                [
                    u64::from(indices),
                    u64::from(instances),
                    u64::from(first),
                    u64::from(first_instance),
                ],
            );
            super::publish_translated_table_entries(
                this,
                crate::native_metal::producer::RootSignatureStage::Graphics,
            );
            match with_metal(this, |p| {
                p.draw_indexed(indices, instances, first, base, first_instance)
            }) {
                MetalRun::Forwarded => entry.forwarded(),
                MetalRun::Refused => entry.refused(),
                MetalRun::NotRun => {}
            }
            return;
        }
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is a distinct no-op entry point.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;

    /// One named entry point per state method, so no slot aliases the
    /// `ignored_state` sentinel: the table audit can tell a wired slot from a
    /// silent one on every platform. These are never called: the guest calls
    /// only exist on Windows.
    macro_rules! no_op_state {
        ($($name:ident),* $(,)?) => {
            $(
                pub(super) extern "system" fn $name(_: super::This) {
                    // A table slot that binds here is a sentinel, not a
                    // producer: count the call so a mis-mapped console slot
                    // shows up instead of silence.
                    super::census::sentinel(stringify!($name));
                }
            )*
        };
    }
    no_op_state!(
        blend_factor,
        clear_unordered_float,
        clear_unordered_uint,
        compute_constant,
        compute_constants,
        compute_root_signature,
        compute_table,
        compute_view,
        compute_uav,
        discard_resource,
        graphics_constant,
        graphics_constants,
        graphics_root_signature,
        graphics_table,
        graphics_view,
        graphics_uav,
        heaps,
        index_buffer,
        pixel_depth_order,
        scissors,
        shading_rate,
        stencil_ref,
        targets,
        topology,
        unknown_state_flush,
        vertex_buffers,
        viewports,
    );
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Starts one list-operation class sub-bucket.
///
/// The guard nests inside the entry point's [`Bucket::ListRecord`] guard, so
/// the class time is reported for attribution and never subtracted again
/// (`guest_timing` keeps the `list` accounting). Diagnostics builds only: a
/// shipped build returns an idle guard without a clock read.
#[inline]
fn record_class(class: crate::guest_timing::Bucket) -> crate::guest_timing::Guard {
    crate::guest_timing::guard(class)
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. Grand Theft Auto VI's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListIndirect);
    count_draw();
    #[cfg(windows)]
    if crate::backend::metal_selected() {
        let entry = census::enter(
            census::Method::ExecuteIndirect,
            [
                u64::from(max),
                offset,
                count_offset,
                u64::from(!count.is_null()),
            ],
        );
        // Everything the title's handles name is read once, before the list
        // lock; the core below is the target-independent recording body.
        let layout = crate::signature::layout(signature);
        let plan = crate::native_metal::list_fast::IndirectPlan {
            layout: layout.map(|(stride, args)| crate::native_metal::list_fast::IndirectLayout {
                kind: args.first().map_or(0, |argument| argument[0]),
                stride,
                multi_argument: args.len() != 1,
            }),
            arguments: crate::resource::buffer_bytes(arguments)
                .map(|(address, size)| (address as u64, size)),
            offset,
            max,
            count_present: !count.is_null(),
            count: if count.is_null() {
                None
            } else {
                crate::resource::buffer_bytes(count)
                    .map(|(address, size)| (address as u64, size, count_offset))
            },
        };
        let site = crate::native_metal::list_fast::RecordSite {
            handle: this as usize,
            uploads: (!this.is_null()).then(|| metal_uploads(this)),
        };
        let run = with_metal_core(this, |list| {
            crate::native_metal::bindings::with_cached_resolver(|resolver| {
                let Some(resolver) = resolver else {
                    return Err(crate::native_metal::producer::ProducerError::unresolved(
                        "ExecuteIndirect: a buffer is not registered with the host",
                    ));
                };
                crate::native_metal::list_fast::record_execute_indirect(
                    list,
                    &**resolver,
                    &plan,
                    site,
                    false,
                )
            })
        });
        match run {
            // A maximum count of zero is D3D12's defined "execute nothing":
            // the producer correctly records no command, so it is neither a
            // forwarded command nor a drop.
            MetalRun::Forwarded if max == 0 => entry.dismissed(),
            MetalRun::Forwarded => entry.forwarded(),
            MetalRun::Refused => entry.refused(),
            MetalRun::NotRun => {}
        }
        return;
    }
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE {
            DISPATCH
        } else {
            *kind
        };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}


/// One enhanced-barrier group header: 16 bytes of `(kind, count, pointer)`.
/// Only the kind and the count are read here, so no resource pointer ever
/// reaches a log or a decision through this path.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BarrierGroupHeader {
    /// The group's kind, as the recorded diagnostics note decodes it:
    /// 0 global, 1 texture, 2 buffer.
    pub kind: u32,
    /// How many barriers the group names.
    pub count: u32,
}

/// How a `BarrierGroups` call is accounted for.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BarrierClass {
    /// The named reason the call is a no-op.
    pub reason: &'static str,
    /// Barrier count over the groups that were read.
    pub barriers: u64,
    /// Groups read, by kind.
    pub global: u32,
    pub texture: u32,
    pub buffer: u32,
    pub unknown: u32,
}

/// How many group headers a classification reads. Bounded so an enormous
/// `count` cannot make the guest's barrier call walk guest memory.
pub(crate) const BARRIER_GROUP_SCAN_LIMIT: u32 = 32;

/// The group kinds the recorded diagnostics note names.
pub(crate) const BARRIER_GROUP_GLOBAL: u32 = 0;
pub(crate) const BARRIER_GROUP_TEXTURE: u32 = 1;
pub(crate) const BARRIER_GROUP_BUFFER: u32 = 2;

/// Classifies an enhanced-barrier batch from its group headers.
///
/// The batch is an explicit no-op for the native producer:
///
/// - A global group names no resource and only orders shader work. Wire v3
///   has no global-barrier command (`ResourceBarrier` names resources), so a
///   global group cannot be lowered at all.
/// - A buffer or texture group names sync/access masks, not the before/after
///   `D3D12_RESOURCE_STATES` a `CommandV3::ResourceBarrier` entry carries.
///   The recorded payload documents the 16-byte group header and the 40-byte
///   buffer-barrier body's *size* only, not its field offsets, so no group's
///   descriptor is complete enough to lower without guessing at its layout.
///   None is lowered.
///
/// A known call is counted as a no-op with the reason below, never as a silent
/// drop. A group with a kind this list does not know is named
/// `unknown_group_kind` and the whole call stays a **drop**: an unrecognised
/// group may carry a synchronisation the host cannot express, so it is never
/// assumed benign.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn classify_barrier_groups(count: u32, groups: &[BarrierGroupHeader]) -> BarrierClass {
    let mut class = BarrierClass {
        reason: "empty_batch",
        barriers: 0,
        global: 0,
        texture: 0,
        buffer: 0,
        unknown: 0,
    };
    if count == 0 {
        return class;
    }
    let scanned = count.min(BARRIER_GROUP_SCAN_LIMIT) as usize;
    let read = &groups[..groups.len().min(scanned)];
    if read.is_empty() {
        class.reason = "no_payload";
        return class;
    }
    for group in read {
        class.barriers += u64::from(group.count);
        match group.kind {
            BARRIER_GROUP_GLOBAL => class.global += 1,
            BARRIER_GROUP_TEXTURE => class.texture += 1,
            BARRIER_GROUP_BUFFER => class.buffer += 1,
            _ => class.unknown += 1,
        }
    }
    class.reason = if count > BARRIER_GROUP_SCAN_LIMIT {
        "large_batch"
    } else if class.unknown > 0 {
        "unknown_group_kind"
    } else if class.texture > 0 {
        "texture_sync_access"
    } else if class.buffer > 0 {
        "buffer_sync_access"
    } else if class.global > 0 {
        "global_order"
    } else {
        "empty_group"
    };
    class
}

/// Reads one group header. The fields are read unaligned: the array is
/// 16-byte aligned in practice, but the ABI promises bytes.
#[cfg(windows)]
fn barrier_group_header(groups: *const u8, index: u32) -> BarrierGroupHeader {
    /// The header the diagnostics note records: kind, count, pointer.
    const GROUP_BYTES: usize = 16;
    // SAFETY: the caller proves `index < count` groups of 16 bytes exist.
    unsafe {
        let at = groups.add(index as usize * GROUP_BYTES);
        BarrierGroupHeader {
            kind: std::ptr::read_unaligned(at.cast::<u32>()),
            count: std::ptr::read_unaligned(at.add(4).cast::<u32>()),
        }
    }
}

/// Settles one enhanced-barrier batch in the census.
///
/// A batch whose groups are all recognised produced no command but is fully
/// accounted for: it counts as a no-op with its named reason. A batch that
/// carries a group kind the classification does not know stays a **drop**: the
/// host cannot prove it ordered nothing, so it must never look benign.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn count_barrier_groups(count: u32, scanned: u32, class: &BarrierClass) {
    let entry = census::enter(
        census::Method::BarrierGroups,
        [
            u64::from(count),
            u64::from(scanned),
            class.barriers,
            u64::from(class.unknown),
        ],
    );
    if class.unknown > 0 {
        entry.dropped();
    } else {
        entry.noop(class.reason);
    }
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
///
/// The native producer has no command that expresses an enhanced barrier, so
/// each call is classified by [`classify_barrier_groups`] and settled by
/// [`count_barrier_groups`]: a known batch is a no-op with its reason, an
/// unrecognised group kind is still lost work and stays a drop.
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    let _record = crate::guest_timing::guard(crate::guest_timing::Bucket::ListRecord);
    let _class = record_class(crate::guest_timing::Bucket::ListBarrier);
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        let mut headers = [BarrierGroupHeader::default(); BARRIER_GROUP_SCAN_LIMIT as usize];
        let scanned = count.min(BARRIER_GROUP_SCAN_LIMIT);
        let read = if _groups.is_null() {
            0
        } else {
            for index in 0..scanned {
                headers[index as usize] = barrier_group_header(_groups, index);
            }
            scanned as usize
        };
        let class = classify_barrier_groups(count, &headers[..read]);
        count_barrier_groups(count, scanned, &class);
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        // Which kinds of barriers (0 global, 1 texture, 2 buffer) and how many.
        #[cfg(feature = "diagnostics")]
        if !_groups.is_null() {
            // SAFETY: the title passes `count` groups of 16 bytes: kind, count, pointer.
            let groups = unsafe { std::slice::from_raw_parts(_groups.cast::<[u32; 4]>(), count as usize) };
            list.note_op(|| format!("barrier groups {:?}", groups.iter().map(|g| (g[0], g[1])).collect::<Vec<_>>()));
            crate::copystat::add(
                crate::copystat::C::GroupBarriers,
                groups.iter().map(|g| u64::from(g[1])).sum(),
            );
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GroupCalls, 1);
        // SAFETY: the same layout; no resource named.
        let barrier =
            unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        list.sync_widened();
    }
    #[cfg(not(windows))]
    let _ = (this, count);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}
pub(crate) extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    // The native path has no host list to carry the write. Stage it with the
    // recording's identity instead of storing at record time: a list that is
    // reset or released before `ExecuteCommandLists` never ran, so its
    // bottom-of-pipe write must not touch guest memory. The queue attaches the
    // staged writes to the submission's wire sequence and applies them when
    // the shared completion page proves that sequence retired.
    #[cfg(any(windows, test))]
    if stage_native_write(this, address, what, bytes) {
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// Stages a bottom-of-pipe write on this list's native producer.
///
/// Returns `false` when the list has no native producer (the D3D12 path, or a
/// list whose producer could not be created), so the existing immediate write
/// stays the fallback. The write is keyed by the producer's list identity, the
/// same identity its submissions carry.
#[cfg(any(windows, test))]
fn stage_native_write(this: This, address: u64, what: Written, bytes: usize) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let mut metal = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let Some(metal) = metal.as_mut() else {
        return false;
    };
    metal.defer_write(address, what, bytes)
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, state::compute_root_signature as *const ()), // 0x108 compute root signature
    (34, state::graphics_root_signature as *const ()), // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_uav as *const ()),       // 0x168 UAV
    (46, state::graphics_uav as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, depth_bounds as *const ()),              // 0x220
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait32 as *const ()),                    // 0x238 (newer 0x248)
    (72, wait64 as *const ()),                    // 0x240 (newer 0x250)
    (73, state::pixel_depth_order as *const ()),  // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, state::shading_rate as *const ()),      // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 12] = [
    (53, state::clear_unordered_uint as *const ()), // 0x1a8
    (54, state::clear_unordered_float as *const ()), // 0x1b0
    (55, state::discard_resource as *const ()),     // 0x1b8 DiscardResource
    (28, query_mark as *const ()),                  // 0xe0 BeginQuery
    (29, query_mark as *const ()),                  // 0xe8 EndQuery
    (30, resolve_queries as *const ()),             // 0xf0
    (78, dispatch_x as *const ()),                  // 0x270
    (98, state::dispatch_mesh_x as *const ()),      // 0x310
    (99, driver_hint as *const ()),                 // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// Grand Theft Auto VI's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from Grand Theft Auto VI's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown and Wire v3 has no command for it, so
/// it is refused by name (never silently ignored).
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, state::unknown_state_flush as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

/// A list slot no handler fills: the table's unknown stub. It answers
/// `E_NOTIMPL` exactly as the shared object stub does, and counts the call by
/// slot index so a method a newer title added is visible as a slot number and
/// a count, never as a pointer or a module offset.
extern "system" fn unknown_slot<const SLOT: usize>(
    _: This,
    _: usize,
    _: usize,
    _: usize,
) -> object::HRESULT {
    census::sentinel_slot(SLOT);
    object::E_NOTIMPL
}

/// A table of every slot the list layout can reach, each bound to its own
/// unknown stub, before [`list_table`] overwrites the slots with handlers.
macro_rules! unknown_slots {
    ($($slot:literal)*) => {
        [$(unknown_slot::<$slot> as *const ()),*]
    };
}

const fn unknown_table() -> [*const (); 160] {
    unknown_slots!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    )
}

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(unknown_table());
    // The object methods every table carries (the shared stubs set these).
    f[1] = object::add_ref as *const ();
    f[2] = object::release as *const ();
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(all(test, windows))]
pub(crate) fn has_newer_table(list: This) -> bool {
    // SAFETY: one of our lists; its first field is the table. The device
    // tests can switch layouts, so use this list's table.
    let table = unsafe { *list.cast::<*const *const ()>() };
    table == NEWER_LIST_FUNCTIONS.0.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tracing::{Event, Metadata, Subscriber, span};

    /// Cycle 74/81: a table read that starts or lies inside a buffer the same
    /// root table already bound resolves to that bound descriptor, never to the
    /// record bytes at the slot (which can decode to the view registry page).
    #[test]
    fn a_table_slot_that_starts_a_bound_buffer_reuses_that_descriptor() {
        use crate::native_metal::bindings::{DescriptorEntry, GuestBinding};
        use victory_metal::wire_v3::DescriptorKind;

        let block = GuestBinding {
            address: 0x2000,
            len: 0x600,
        };
        let entries = [DescriptorEntry::Buffer(block)];
        assert_eq!(
            bound_buffer_at(&entries, DescriptorKind::Cbv, 0x2000),
            Some((DescriptorKind::Cbv, block)),
            "the slot is the bound block's first byte: the block's own CBV"
        );
        assert_eq!(
            bound_buffer_at(&entries, DescriptorKind::Cbv, 0x2020),
            Some((DescriptorKind::Cbv, block)),
            "a slot inside the bound block reads the block the program names"
        );
        assert_eq!(
            bound_buffer_at(&entries, DescriptorKind::Cbv, 0x2600),
            None,
            "a slot past the block's end is not inside it"
        );
        assert_eq!(
            bound_buffer_at(&entries, DescriptorKind::Cbv, 0x1fff),
            None,
            "a slot before the block's start is not inside it"
        );
        let textures = [DescriptorEntry::Texture(7)];
        assert_eq!(
            bound_buffer_at(&textures, DescriptorKind::Srv, 0x2000),
            None,
            "a texture entry names no buffer to reuse"
        );
        let empty = GuestBinding {
            address: 0x2000,
            len: 0,
        };
        assert_eq!(
            bound_buffer_at(&[DescriptorEntry::Buffer(empty)], DescriptorKind::Cbv, 0x2000),
            None,
            "a zero-length range is not a descriptor"
        );
    }

    /// Cycle 77: a requirement that names an entry past the enumerated run
    /// binds the committed descriptor record at that slot when the record's own
    /// target is guest memory, and keeps the already-bound block otherwise.
    #[test]
    fn a_named_entry_prefers_a_committed_record_over_the_bound_block() {
        use crate::native_metal::bindings::{DescriptorSlot, GuestBinding};
        use victory_metal::wire_v3::{DescriptorHeapRefV3, DescriptorKind};

        let base = 0x101b_79e0u64;
        let slot_one = base + 0x20;
        let block = GuestBinding {
            address: slot_one,
            len: 0x600,
        };
        let record = GuestBinding {
            address: 0x1019_8000,
            len: 0x200,
        };
        let heap = DescriptorHeapRefV3 {
            allocation_id: 0x1_0000,
            generation: 1,
            offset: 0,
            gpu_base: base,
            stride: 32,
            count: 8,
            active: true,
        };
        let read = |slot: u64| {
            if slot == slot_one {
                DescriptorSlot::Live(DescriptorKind::Srv, record)
            } else {
                DescriptorSlot::Empty
            }
        };
        let resolves = |slot: &DescriptorSlot| {
            matches!(slot, DescriptorSlot::Live(_, binding) if binding.address == record.address)
        };
        let reuse = |_: u64| Some((DescriptorKind::Cbv, block));

        assert_eq!(
            reach_named_table_entries(Some(&heap), 1, &[(1, slot_one)], read, resolves, reuse),
            vec![(1, DescriptorSlot::Live(DescriptorKind::Srv, record))],
            "the named slot resolves to the committed record, not the block at the same address"
        );

        // The live bytes at `base + 0x20` are the per-draw block's first
        // record words, which decode to an unmapped address: the record's
        // target does not resolve, so the block the table already bound wins.
        assert_eq!(
            reach_named_table_entries(
                Some(&heap),
                1,
                &[(1, slot_one)],
                read,
                |_| false,
                reuse
            ),
            vec![(1, DescriptorSlot::Live(DescriptorKind::Cbv, block))],
            "an unresolvable record leaves the existing bound-block fallback"
        );

        // No requirement names slot 1 here: no slot is read, so nothing is
        // bound beyond the run.
        assert!(
            reach_named_table_entries(
                Some(&heap),
                1,
                &[],
                |_| panic!("an unnamed slot is never read"),
                |_| true,
                |_| Some((DescriptorKind::Cbv, block)),
            )
            .is_empty(),
            "an unnamed entry stays unbound"
        );

        // A named index outside the committed heap is the existing named gap,
        // never a read past the heap.
        assert!(
            reach_named_table_entries(
                Some(&heap),
                1,
                &[(9, base + 9 * 32)],
                |_| panic!("an out-of-heap slot is never read"),
                |_| true,
                |_| Some((DescriptorKind::Cbv, block)),
            )
            .is_empty(),
            "a requirement outside the committed heap stays unbound"
        );
    }

    struct PipelineBinds(Arc<AtomicUsize>);

    impl Subscriber for PipelineBinds {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "victory_gpu::pipeline"
                && metadata.fields().field("pipeline").is_some()
                && metadata.fields().field("frame").is_some()
        }

        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            unreachable!()
        }

        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            if self.enabled(event.metadata()) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn lists_bind_the_initial_pipeline_on_creation() {
        use crate::pipeline::{ComputeHead, create_compute};

        // A synthetic compute description matching the public ABI.
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let desc = ListDesc {
            kind: 0,
            flags: 0,
            nodes: 0,
            barrier_batch: 0,
        };
        let bytes = [0xa5, 0xb6, 0xc7];
        let compute = ComputeDesc {
            root: null,
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let compute = std::ptr::from_ref(&compute).cast::<ComputeHead>();
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let binds = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing::Dispatch::new(PipelineBinds(binds.clone()));

        tracing::dispatcher::with_default(&subscriber, || {
            for console in [false, true] {
                let create = |pipeline, out| {
                    if console {
                        create_list_x(null, &desc, allocator, pipeline, &LIST_IIDS[1], out)
                    } else {
                        create_list(null, 0, 0, allocator, pipeline, &LIST_IIDS[1], out)
                    }
                };
                let mut pipeline = null;
                let mut list = null;
                assert_eq!(
                    create_compute(null, compute, &PAGEABLE_IIDS[0], &mut pipeline),
                    S_OK
                );
                let before = binds.load(Ordering::Relaxed);

                assert_eq!(create(null, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before);
                assert_eq!(release(list), 0);

                assert_eq!(create(pipeline, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before + 1);
                assert_eq!(release(list), 0);
                assert_eq!(release(pipeline), 0);
            }
        });
        assert_eq!(release(allocator), 0);
    }

    /// Cycle 74: `pInitialState` must reach the native producer, not only
    /// `pipeline::bound`.
    ///
    /// A list created with a compute PSO, then given an
    /// `ExecuteIndirect(dispatch)`, must encode the `SetComputePipeline` bind
    /// ahead of the dispatch. On the base revision the producer has no compute
    /// pipeline and `execute_indirect_dispatch` returns
    /// `ComputePipelineUnavailable` ("no compute pipeline was bound on this
    /// list generation").
    ///
    /// `Reset` to a different initial PSO binds the new one and encodes no bind
    /// to the old one. `Reset` with a null initial PSO binds nothing but keeps
    /// the compute binding the list carried over: D3D12 leaves command-list
    /// state undefined after `Reset`, so the dispatch on the new generation
    /// runs with the last compute PSO the list bound (here B), counted as a
    /// carried dispatch rather than refused. A fresh list inherits no carry.
    #[cfg(not(windows))]
    #[test]
    fn an_initial_compute_pso_binds_before_an_indirect_dispatch() {
        use crate::native_metal::producer::MetalList;
        use crate::pipeline::{ComputeHead, create_compute};
        use victory_metal::wire_v3::{CommandV3, IndirectArguments};

        /// The synthetic host ids the unit-test registry resolves.
        const PIPELINE_A: u64 = 0xC74_0001;
        const PIPELINE_B: u64 = 0xC74_0002;

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);

        // A synthetic compute description matching the public ABI.
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }

        fn compute_pso(bytes: &[u8]) -> This {
            let desc = ComputeDesc {
                root: std::ptr::null(),
                code: bytes.as_ptr(),
                size: bytes.len(),
            };
            let head = std::ptr::from_ref(&desc).cast::<ComputeHead>();
            let mut pipeline = std::ptr::null();
            assert_eq!(
                create_compute(std::ptr::null(), head, &PAGEABLE_IIDS[0], &mut pipeline),
                S_OK
            );
            assert!(!pipeline.is_null());
            pipeline
        }

        fn indirect() -> IndirectArguments {
            IndirectArguments {
                allocation_id: 0xC74_0003,
                generation: 1,
                offset: 0,
                max_count: 1,
                count: None,
            }
        }

        /// Records one indirect compute dispatch and returns the encoded
        /// commands.
        fn dispatch_and_flush(metal: &mut MetalList) -> Vec<CommandV3> {
            metal
                .producer_mut()
                .set_compute_threadgroup_size([4, 1, 1])
                .expect("threadgroup");
            metal
                .producer_mut()
                .execute_indirect_dispatch(indirect())
                .expect("the indirect dispatch is encoded");
            metal
                .producer_mut()
                .flush_all()
                .expect("flush")
                .into_iter()
                .flat_map(|submission| submission.commands)
                .collect()
        }

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let a = compute_pso(&[0xa5, 0xb6, 0xc7]);
        let b = compute_pso(&[0xd8, 0xe9, 0xfa]);
        test_pipelines::register(a, PIPELINE_A, &["compute"]);
        test_pipelines::register(b, PIPELINE_B, &["compute"]);

        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, a, &LIST_IIDS[1], &mut list),
            S_OK
        );

        {
            // SAFETY: `create_list` returned one of our lists.
            let record = unsafe { &*list.cast::<List>() };
            let mut metal = record.metal.lock().unwrap_or_else(|e| e.into_inner());
            let metal = metal.as_mut().expect("a native producer is attached");
            let commands = dispatch_and_flush(metal);
            let bind = commands
                .iter()
                .position(|command| matches!(command, CommandV3::SetComputePipeline(_)))
                .unwrap_or_else(|| {
                    panic!("the initial PSO bind is in the encoded stream: {commands:?}")
                });
            let dispatch = commands
                .iter()
                .position(|command| matches!(command, CommandV3::ExecuteIndirectDispatch(_)))
                .expect("the indirect dispatch is encoded");
            assert_eq!(bind, 0, "the initial bind is the first command");
            assert!(bind < dispatch, "the bind precedes the dispatch");
            assert!(matches!(
                &commands[bind],
                CommandV3::SetComputePipeline(pipeline) if pipeline.pipeline_id == PIPELINE_A
            ));
        }

        // Reset to a different initial PSO: the new generation binds B, not A.
        assert_eq!(reset(list, allocator, b), S_OK);
        {
            // SAFETY: the title passes one of our lists.
            let record = unsafe { &*list.cast::<List>() };
            let mut metal = record.metal.lock().unwrap_or_else(|e| e.into_inner());
            let metal = metal.as_mut().expect("a native producer is attached");
            let commands = dispatch_and_flush(metal);
            let binds: Vec<u64> = commands
                .iter()
                .filter_map(|command| match command {
                    CommandV3::SetComputePipeline(pipeline) => Some(pipeline.pipeline_id),
                    _ => None,
                })
                .collect();
            assert_eq!(
                binds,
                vec![PIPELINE_B],
                "the new generation binds the new initial PSO and drops the old"
            );
        }

        // Reset with a null initial PSO: nothing is bound by the reset, but the
        // compute binding carries over (D3D12 leaves post-Reset state
        // undefined). The new generation dispatches with B, counted as carried.
        let carried_before = crate::native_metal::telemetry::compute_dispatch_carried_count();
        assert_eq!(reset(list, allocator, null), S_OK);
        {
            // SAFETY: the title passes one of our lists.
            let record = unsafe { &*list.cast::<List>() };
            let mut metal = record.metal.lock().unwrap_or_else(|e| e.into_inner());
            let metal = metal.as_mut().expect("a native producer is attached");
            let commands = dispatch_and_flush(metal);
            assert!(
                commands.iter().any(|command| matches!(
                    command,
                    CommandV3::ExecuteIndirectDispatch(dispatch)
                        if dispatch.pipeline_id == PIPELINE_B
                )),
                "the null reset carries the last compute PSO: {commands:?}"
            );
            assert_eq!(
                crate::native_metal::telemetry::compute_dispatch_carried_count(),
                carried_before + 1,
                "the dispatch on the carried binding is counted"
            );
        }

        // A fresh list does not inherit another list's carry: it starts with no
        // compute binding, so the same indirect dispatch is the named refusal.
        let mut fresh = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut fresh),
            S_OK
        );
        {
            // SAFETY: `create_list` returned one of our lists.
            let record = unsafe { &*fresh.cast::<List>() };
            let mut metal = record.metal.lock().unwrap_or_else(|e| e.into_inner());
            let metal = metal.as_mut().expect("a native producer is attached");
            metal
                .producer_mut()
                .set_compute_threadgroup_size([4, 1, 1])
                .expect("threadgroup");
            let error = metal
                .producer_mut()
                .execute_indirect_dispatch(indirect())
                .expect_err("a fresh list carries no compute binding");
            assert!(
                error
                    .to_string()
                    .contains("no compute pipeline was bound on this list generation"),
                "the fresh list names its own empty generation: {error}"
            );
        }
        assert_eq!(release(fresh), 0);

        test_pipelines::forget(a);
        test_pipelines::forget(b);
        assert_eq!(release(list), 0);
        assert_eq!(release(b), 0);
        assert_eq!(release(a), 0);
        assert_eq!(release(allocator), 0);
    }

    /// ClearUnorderedAccessViewUint/Float and DiscardResource come before
    /// the methods newer lists insert: the AMD upscaler calls them there.
    #[test]
    fn unordered_access_clears_have_the_same_slots_in_both_layouts() {
        for table in [&LIST_FUNCTIONS, &NEWER_LIST_FUNCTIONS] {
            assert_eq!(table.0[0x1a8 / 8], state::clear_unordered_uint as *const ());
            assert_eq!(
                table.0[0x1b0 / 8],
                state::clear_unordered_float as *const ()
            );
            assert_eq!(table.0[0x1b8 / 8], state::discard_resource as *const ());
        }
    }

    /// ADR-030: no list slot may be the silent `ignored_state` stub. A future
    /// method wired to it (a state drop with no translation and no refusal)
    /// fails here instead of disappearing at runtime.
    #[test]
    fn no_list_slot_is_a_silent_state_drop() {
        for (layout, table) in [
            ("legacy", &LIST_FUNCTIONS),
            ("newer", &NEWER_LIST_FUNCTIONS),
        ] {
            for (slot, method) in table.0.iter().enumerate() {
                assert_ne!(
                    *method,
                    ignored_state as *const (),
                    "{layout} list slot {slot:#x} is the silent ignored_state stub"
                );
            }
        }
    }

    /// A slot no handler fills is the counting unknown stub, not the shared
    /// object stub: a call a newer title makes is reported by slot index.
    #[test]
    fn unfilled_list_slots_are_the_counting_unknown_stub() {
        for (layout, table) in [
            ("legacy", &LIST_FUNCTIONS),
            ("newer", &NEWER_LIST_FUNCTIONS),
        ] {
            // Slot 5 (GetDevice) is the first slot the handlers leave unfilled.
            assert_eq!(
                table.0[5],
                unknown_slot::<5> as *const (),
                "{layout}: unfilled slot 5"
            );
            // The last slot of the table too, so a method a newer title added
            // is counted instead of jumping past the table.
            assert_eq!(
                table.0[159],
                unknown_slot::<159> as *const (),
                "{layout}: unfilled slot 159"
            );
            // A wired slot is not the stub.
            assert_ne!(
                table.0[0x60 / 8],
                unknown_slot::<12> as *const (),
                "{layout}: DrawInstanced is wired"
            );
        }
    }

    /// An enhanced-barrier group is classified by kind. None of the kinds
    /// the recorded payload documents carries a complete
    /// `CommandV3::ResourceBarrier` descriptor, so each is a named no-op.
    #[test]
    fn enhanced_barrier_groups_are_classified_and_none_is_lowered() {
        use BarrierGroupHeader as H;
        let global = [H {
            kind: BARRIER_GROUP_GLOBAL,
            count: 1,
        }];
        assert_eq!(classify_barrier_groups(1, &global).reason, "global_order");

        let buffer = [H {
            kind: BARRIER_GROUP_BUFFER,
            count: 2,
        }];
        let class = classify_barrier_groups(1, &buffer);
        assert_eq!(class.reason, "buffer_sync_access");
        assert_eq!(class.barriers, 2);

        let texture = [H {
            kind: BARRIER_GROUP_TEXTURE,
            count: 1,
        }];
        assert_eq!(
            classify_barrier_groups(1, &texture).reason,
            "texture_sync_access"
        );

        let unknown = [H {
            kind: 99,
            count: 1,
        }];
        assert_eq!(
            classify_barrier_groups(1, &unknown).reason,
            "unknown_group_kind",
            "a kind this list does not know is named, not assumed benign"
        );

        assert_eq!(classify_barrier_groups(0, &[]).reason, "empty_batch");
        assert_eq!(classify_barrier_groups(2, &[]).reason, "no_payload");
        assert_eq!(
            classify_barrier_groups(BARRIER_GROUP_SCAN_LIMIT + 1, &global).reason,
            "large_batch",
            "a batch past the scan bound is named, not guessed"
        );

        // A mixed batch names the strongest class it carries, and counts the
        // barriers of every group it read.
        let mixed = [
            H {
                kind: BARRIER_GROUP_GLOBAL,
                count: 1,
            },
            H {
                kind: BARRIER_GROUP_BUFFER,
                count: 3,
            },
        ];
        let class = classify_barrier_groups(2, &mixed);
        assert_eq!(class.reason, "buffer_sync_access");
        assert_eq!((class.global, class.buffer, class.barriers), (1, 1, 4));
    }

    /// Every state once dropped silently now names its handler: root
    /// signatures are recorded, DiscardResource reuses the clear path, and the
    /// remaining console hints are refused by name.
    #[test]
    fn former_ignored_slots_bind_their_named_handlers() {
        for (layout, table, newer) in [
            ("legacy", &LIST_FUNCTIONS, false),
            ("newer", &NEWER_LIST_FUNCTIONS, true),
        ] {
            let slot = |legacy: usize| if newer { newer_slot(legacy) } else { legacy };
            assert_eq!(
                table.0[0x108 / 8],
                state::compute_root_signature as *const (),
                "{layout}: compute root signature"
            );
            assert_eq!(
                table.0[0x110 / 8],
                state::graphics_root_signature as *const (),
                "{layout}: graphics root signature"
            );
            assert_eq!(
                table.0[0x1b8 / 8],
                state::discard_resource as *const (),
                "{layout}: DiscardResource"
            );
            assert_eq!(
                table.0[slot(73)],
                state::pixel_depth_order as *const (),
                "{layout}: pixel-shader depth order at {:#x}",
                slot(73) * 8
            );
            assert_eq!(
                table.0[slot(124)],
                state::shading_rate as *const (),
                "{layout}: shading rate at {:#x}",
                slot(124) * 8
            );
        }
        assert_eq!(
            NEWER_LIST_FUNCTIONS.0[142],
            state::unknown_state_flush as *const (),
            "0x470 state flush"
        );
    }

    /// 0x470 is consumed, never refused: its census splits the calls into
    /// the block pointer repeating the tracked pipeline, changing it, or
    /// arriving before any pipeline. Boot #19 saw only the changing shape
    /// (a non-zero last pipeline, always a different block); the other
    /// classes keep a future title from landing in an unnamed bucket.
    #[test]
    fn the_state_flush_is_consumed_and_counted() {
        let before = state_flush::counts();
        state_flush::note(0x1234_5670, 0);
        state_flush::note(0x1234_5670, 0x1234_5670);
        state_flush::note(0x1234_5670, 0x1234_5670);
        state_flush::note(0x1234_5678, 0x1234_5670);
        let after = state_flush::counts();
        assert_eq!(after[state_flush::CALLS] - before[state_flush::CALLS], 4);
        assert_eq!(
            after[state_flush::NO_PIPELINE] - before[state_flush::NO_PIPELINE],
            1
        );
        assert_eq!(
            after[state_flush::SAME_PIPELINE] - before[state_flush::SAME_PIPELINE],
            2
        );
        assert_eq!(
            after[state_flush::CHANGED_PIPELINE] - before[state_flush::CHANGED_PIPELINE],
            1
        );
        // All four arguments name title memory below 4 GiB.
        assert_eq!(
            after[state_flush::VALUE_LOW] - before[state_flush::VALUE_LOW],
            4
        );
    }

    /// The value histogram keeps pointer-shaped arguments without logging
    /// them, and still separates the shapes a future title may use.
    #[test]
    fn the_state_flush_value_histogram_classes() {
        let before = state_flush::counts();
        state_flush::note(0, 0);
        state_flush::note(0x20, 0);
        state_flush::note(0x1_0000, 0);
        state_flush::note(0x1_0000_0000, 0);
        state_flush::note(1 << 40, 0);
        let after = state_flush::counts();
        assert_eq!(
            after[state_flush::VALUE_ZERO] - before[state_flush::VALUE_ZERO],
            1
        );
        assert_eq!(
            after[state_flush::VALUE_SMALL] - before[state_flush::VALUE_SMALL],
            1
        );
        assert_eq!(
            after[state_flush::VALUE_LOW] - before[state_flush::VALUE_LOW],
            1
        );
        assert_eq!(
            after[state_flush::VALUE_GUEST] - before[state_flush::VALUE_GUEST],
            1
        );
        assert_eq!(
            after[state_flush::VALUE_HIGH] - before[state_flush::VALUE_HIGH],
            1
        );
    }

    /// 0x470 has a handler; the next newer method slot (0x478, 143) is still
    /// unknown and keeps refusing by name with E_NOTIMPL.
    #[test]
    fn an_unknown_slot_after_the_state_flush_still_refuses() {
        assert_eq!(
            NEWER_LIST_FUNCTIONS.0[142],
            state::unknown_state_flush as *const (),
            "0x470 state flush"
        );
        assert_ne!(
            NEWER_LIST_FUNCTIONS.0[143],
            state::unknown_state_flush as *const (),
            "0x478 must not alias the state flush"
        );

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        // SAFETY: the list is ours and the unknown slot is the refusing stub
        // (this, second, third, fourth) -> HRESULT.
        let unknown =
            slot::<extern "system" fn(This, usize, usize, usize) -> HRESULT>(list, 143 * 8);
        assert_eq!(
            unknown(list, 0, 0, 0),
            crate::object::E_NOTIMPL,
            "0x478 should refuse"
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// A guest buffer footprint lowers to one pitched wire copy: the first
    /// row's in-allocation byte offset (the share window plus the footprint,
    /// row and texel offset), the row pitch, the texel box and the destination
    /// origin. Boxes the wire cannot carry are refused by name.
    #[test]
    fn a_buffer_footprint_lowers_to_one_pitched_copy() {
        use crate::native_metal::bindings::{GuestRange, PAGE};
        use crate::native_metal::copy::plan_buffer_footprint_upload;

        // The buffer starts at a page-aligned guest address whose share bytes
        // are the page window itself, so the in-allocation offset is the
        // footprint-relative one.
        const GUEST: u64 = 0x1_0000_0000;
        let range = GuestRange {
            allocation_id: 0x1000,
            generation: 1,
            byte_offset: 0,
            size: PAGE,
        };
        let plan = |footprint: &crate::resource::PlacedFootprint,
                    extent: [u32; 3],
                    origin: [u32; 3],
                    source_box: Option<[u32; 6]>| {
            plan_buffer_footprint_upload(
                &range,
                GUEST,
                footprint.offset,
                footprint.format,
                footprint.width,
                footprint.height,
                footprint.depth,
                footprint.row_pitch,
                extent,
                origin,
                source_box,
            )
        };

        // 64x32 R8G8B8A8 rows at a 256-byte pitch, starting 0x100 into the
        // staging buffer.
        let footprint = crate::resource::PlacedFootprint::new(0x100, 28, 64, 32, 256);
        let copy = plan(&footprint, [64, 32, 1], [0, 0, 0], None)
            .expect("the whole footprint");
        assert_eq!(copy.source_offset, 0x100);
        assert_eq!(copy.bytes_per_row, 256);
        assert_eq!(copy.extent, [64, 32, 1]);
        assert_eq!(copy.origin, [0, 0, 0]);

        // A box at texel (8, 4): four pitched rows plus eight RGBA texels.
        let boxed = plan(
            &footprint,
            [32, 16, 1],
            [0, 0, 0],
            Some([8, 4, 0, 24, 20, 1]),
        )
        .expect("a boxed upload");
        assert_eq!(boxed.source_offset, 0x100 + 4 * 256 + 8 * 4);
        assert_eq!(boxed.extent, [16, 16, 1]);

        // A 16-bit placed row starting at texel 1 lands two bytes into a
        // word: a legal D3D12 row address the wire must carry exactly.
        let r16 = crate::resource::PlacedFootprint::new(0x100, 56, 8, 4, 32);
        let unaligned = plan(
            &r16,
            [8, 8, 1],
            [0, 0, 0],
            Some([1, 0, 0, 5, 4, 1]),
        )
        .expect("a 2-byte-aligned R16 row is a legal upload");
        assert_eq!(unaligned.source_offset, 0x100 + 2);
        assert_eq!(unaligned.bytes_per_row, 32);
        assert_eq!(unaligned.extent, [4, 4, 1]);

        // A volume footprint needs one command per slice.
        let volume = crate::resource::PlacedFootprint {
            offset: 0,
            format: 28,
            width: 8,
            height: 8,
            depth: 2,
            row_pitch: 32,
        };
        assert_eq!(
            plan(&volume, [8, 8, 1], [0, 0, 0], None),
            Err("CopyTextureRegion: a buffer upload of more than one depth slice")
        );
        // A box outside the footprint is refused, not clipped.
        assert_eq!(
            plan(&footprint, [64, 32, 1], [0, 0, 0], Some([60, 0, 0, 68, 4, 1])),
            Err("CopyTextureRegion: the upload box is outside its footprint")
        );
        // The destination subresource bounds are checked too.
        assert_eq!(
            plan(&footprint, [32, 16, 1], [8, 0, 0], None),
            Err("CopyTextureRegion: the upload box is outside its destination subresource")
        );
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as Grand Theft Auto VI asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, below 2^40 (where
        // shaders find title memory), gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        #[cfg(windows)]
        assert!((1 << 32..1 << 40).contains(&(p as usize)), "{p:p}");
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(
            allocate_upload(list, 8, 0x30).is_null(),
            "not a power of two"
        );
        assert_eq!(reset(list, allocator, null), S_OK);
        assert!(
            // SAFETY: the list is ours.
            unsafe { &(*list.cast::<List>()).uploads }
                .lock()
                .unwrap()
                .is_empty()
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// Transitions between two read-only states are told from those that
    /// write, from common, and from other barrier kinds.
    #[test]
    fn read_only_transitions_need_both_states_read_only() {
        const COMMON: u32 = 0;
        const INDEX: u32 = 0x2;
        const UNORDERED: u32 = 0x8;
        const NON_PIXEL: u32 = 0x40;
        const PIXEL: u32 = 0x80;
        const COPY_DEST: u32 = 0x400;
        const GENERIC_READ: u32 = 0xac3;
        // The console's compression hints live above the PC bits.
        const HINT: u32 = 1 << 26;
        let transition = |kind, before: u32, after: u32| Barrier {
            kind,
            flags: 0,
            first: 8 as This,
            second: 0xffff_ffff | (u64::from(before) << 32),
            last: u64::from(after),
        };
        assert!(read_only_transition(&transition(0, NON_PIXEL, PIXEL)));
        let both = |before, after| read_only_transition(&transition(0, before, after));
        assert!(both(GENERIC_READ, INDEX | PIXEL));
        assert!(both(NON_PIXEL | HINT, PIXEL));
        assert!(!read_only_transition(&transition(0, UNORDERED, PIXEL)));
        assert!(!read_only_transition(&transition(0, PIXEL, UNORDERED)));
        assert!(!read_only_transition(&transition(0, NON_PIXEL, COPY_DEST)));
        assert!(!read_only_transition(&transition(0, COMMON, PIXEL)));
        assert!(!read_only_transition(&transition(0, NON_PIXEL, COMMON)));
        assert!(!read_only_transition(&transition(2, NON_PIXEL, PIXEL)));
        assert!(!read_only_transition(&UAV_BARRIER));
    }

    // ------------------------------------------------ compute root bindings

    /// A resolver over one synthetic share page for the compute-root helper.
    struct ComputePageResolver {
        address: u64,
        pins: std::sync::Mutex<Vec<u64>>,
        next: std::sync::atomic::AtomicU64,
    }

    impl ComputePageResolver {
        fn new(address: u64) -> Self {
            Self {
                address,
                pins: std::sync::Mutex::new(Vec::new()),
                next: std::sync::atomic::AtomicU64::new(1),
            }
        }

        fn live(&self) -> usize {
            self.pins.lock().unwrap_or_else(|e| e.into_inner()).len()
        }
    }

    impl crate::native_metal::bindings::GuestRangeResolver for ComputePageResolver {
        fn resolve(
            &self,
            guest_address: u64,
            len: u64,
        ) -> Result<crate::native_metal::bindings::GuestRange, crate::native_metal::bindings::ResolveError>
        {
            use crate::native_metal::bindings::{GuestRange, ResolveError, PAGE};
            let within = guest_address.checked_sub(self.address);
            let fits = within.is_some_and(|within| {
                within < PAGE && len != 0 && within.saturating_add(len) <= PAGE
            });
            if !fits {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            Ok(GuestRange {
                allocation_id: 7,
                generation: 1,
                byte_offset: 0,
                size: PAGE,
            })
        }

        fn retain(
            &self,
            _range: &crate::native_metal::bindings::GuestRange,
        ) -> Result<u64, crate::native_metal::bindings::ResolveError> {
            let token = self.next.fetch_add(1, Ordering::Relaxed);
            self.pins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(token);
            Ok(token)
        }

        fn retire(&self, token: u64) -> Result<(), crate::native_metal::bindings::ResolveError> {
            let mut pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
            match pins.iter().position(|held| *held == token) {
                Some(index) => {
                    pins.remove(index);
                    Ok(())
                }
                None => Err(crate::native_metal::bindings::ResolveError::Retire(
                    "the token is unknown or already retired",
                )),
            }
        }
    }

    /// A compute root view resolves to the page window at the exact offset,
    /// pins its backing once, and both refusal kinds are `E_FAIL` with a named
    /// reason: an unregistered allocation and an unmapped address.
    #[test]
    fn compute_root_views_pin_and_refuse_unregistered_or_unmapped() {
        use crate::native_metal::bindings::PAGE;
        use crate::native_metal::producer::ProducerError;

        let resolver = ComputePageResolver::new(0x1_0000_0000);
        let address = resolver.address + 0x40;
        let resolved = resolve_compute_root_view(&resolver, 2, address, |allocation_id| {
            (allocation_id == 7)
                .then_some(())
                .ok_or_else(|| "no share file".to_string())
        })
        .expect("a registered allocation");
        assert_eq!(resolved.entry.slot, 2);
        assert_eq!(resolved.entry.allocation_id, 7);
        assert_eq!(resolved.entry.generation, 1);
        assert_eq!(resolved.entry.offset, 0x40, "the in-page byte is exact");
        assert_eq!(resolved.entry.length, PAGE - 0x40);
        assert_eq!(resolved.tokens.len(), 1);
        assert_eq!(resolver.live(), 1);

        let refusal = resolve_compute_root_view(&resolver, 0, resolver.address, |_| {
            Err("no share file".to_string())
        })
        .expect_err("an unregistered allocation is refused");
        assert!(matches!(refusal, ComputeBindingRefusal::Unregistered(_)));
        let error = refusal.producer_error(
            "a compute root view's allocation is not registered with the host",
        );
        assert_eq!(
            error,
            ProducerError::Unregistered {
                operation: "a compute root view's allocation is not registered with the host"
            }
        );
        assert_eq!(error.hresult(), 0x8000_4005_u32 as i32);
        assert_eq!(
            resolver.live(),
            1,
            "the refused binding's pin was released"
        );

        let refusal = resolve_compute_root_view(&resolver, 0, resolver.address + 2 * PAGE, |_| {
            Ok(())
        })
        .expect_err("an unmapped address is refused");
        assert!(matches!(refusal, ComputeBindingRefusal::Unresolved(_)));
        let error = refusal.producer_error("a compute root view could not be resolved");
        assert_eq!(
            error,
            ProducerError::Unresolved {
                operation: "a compute root view could not be resolved"
            }
        );
        assert_eq!(error.hresult(), 0x8000_4005_u32 as i32);
        assert_eq!(resolver.live(), 1, "an unresolved range pins nothing");

        // Clean up the pin the successful resolution holds.
        crate::native_metal::bindings::retire_all(&resolver, &resolved.tokens);
        assert_eq!(resolver.live(), 0);
    }

    /// A placed buffer's resource description: `len` bytes.
    fn placed_buffer_resource(len: u64) -> [u32; 14] {
        let mut resource = [0u32; 14];
        resource[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
        resource[4] = len as u32;
        resource[5] = (len >> 32) as u32;
        resource
    }

    /// A placed texture's resource description: `width` x `height`, one mip,
    /// one array slice, one sample.
    fn placed_texture_resource(width: u64, height: u32, format: u32) -> [u32; 14] {
        let mut resource = [0u32; 14];
        resource[0] = 3; // D3D12_RESOURCE_DIMENSION_TEXTURE2D
        resource[4] = width as u32;
        resource[5] = (width >> 32) as u32;
        resource[6] = height;
        resource[7] = 1 | (1 << 16); // one array slice, one mip
        resource[8] = format;
        resource[9] = 1; // one sample
        resource
    }

    /// A placed view description: the console union begins at word 4.
    fn placed_view_desc(
        address: u64,
        view_dimension: u32,
        format: u32,
        first: u64,
        count: u32,
        stride: u32,
    ) -> [u32; 16] {
        let mut desc = [0u32; 16];
        desc[0] = format;
        desc[1] = view_dimension;
        desc[2] = 0x1688; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
        desc[4] = first as u32;
        desc[5] = (first >> 32) as u32;
        desc[6] = count;
        desc[7] = stride;
        desc[10] = address as u32;
        desc[11] = (address >> 32) as u32;
        desc
    }

    #[test]
    fn a_placed_buffer_view_resolves_to_its_exact_range() {
        use crate::native_metal::bindings::{DescriptorSlot, GuestBinding};
        use victory_metal::wire_v3::DescriptorKind;

        const ADDRESS: u64 = 0x1_2345_6000;
        let resource = placed_buffer_resource(0x400);
        // An SRV of 0x40 elements of 16 bytes, at the buffer's start.
        let view = placed_view_desc(ADDRESS, 1, 0, 0, 0x40, 16);
        assert_eq!(
            placed_slot(false, &resource, &view, |_| panic!("a buffer binds no texture")),
            DescriptorSlot::Live(
                DescriptorKind::Srv,
                GuestBinding {
                    address: ADDRESS,
                    len: 0x400,
                },
            )
        );
        // The same view as a UAV.
        assert_eq!(
            placed_slot(true, &resource, &view, |_| panic!("a buffer binds no texture")),
            DescriptorSlot::Live(
                DescriptorKind::Uav,
                GuestBinding {
                    address: ADDRESS,
                    len: 0x400,
                },
            )
        );
        // A constant-buffer description (no view dimension): the whole
        // footprint, at the view's exact address.
        let cbv = placed_view_desc(ADDRESS, 0, 0, 0, 0, 0);
        assert_eq!(
            placed_slot(false, &resource, &cbv, |_| panic!("a buffer binds no texture")),
            DescriptorSlot::Live(
                DescriptorKind::Cbv,
                GuestBinding {
                    address: ADDRESS,
                    len: 0x400,
                },
            )
        );
        // A view off the buffer's start keeps its exact in-resource offset.
        let offset = placed_view_desc(ADDRESS, 1, 0, 2, 8, 4);
        assert_eq!(
            placed_slot(false, &resource, &offset, |_| panic!("a buffer binds no texture")),
            DescriptorSlot::Live(
                DescriptorKind::Srv,
                GuestBinding {
                    address: ADDRESS + 8,
                    len: 32,
                },
            )
        );
    }

    #[test]
    fn a_placed_texture_view_yields_its_registration_handle() {
        use crate::native_metal::bindings::DescriptorSlot;
        use victory_metal::wire_v3::DescriptorKind;

        const ADDRESS: u64 = 0x2_3456_7000;
        let resource = placed_texture_resource(4, 4, 28);
        let view = placed_view_desc(ADDRESS, 4, 28, 0, 0, 0);
        let mut registered = 0;
        for (unordered, usage, kind) in [
            (false, 0u8, DescriptorKind::Srv),
            (true, 3u8, DescriptorKind::Uav),
        ] {
            let slot = placed_slot(unordered, &resource, &view, |registration| {
                assert_eq!(registration.handle, ADDRESS, "the guest memory address");
                assert_eq!(registration.usage, usage);
                assert_eq!(registration.width, 4);
                assert_eq!(registration.height, 4);
                assert_eq!(registration.mip_levels, 1);
                registered += 1;
                Ok(registration.handle)
            });
            assert_eq!(slot, DescriptorSlot::Texture(kind, ADDRESS));
        }
        assert_eq!(registered, 2);

        // A host refusal is the same named refusal the resource-backed path
        // returns, never a guessed handle.
        let refused = placed_slot(false, &resource, &view, |_| {
            Err("the host refused a sampled texture registration")
        });
        assert_eq!(
            refused,
            DescriptorSlot::Unresolvable("the host refused a sampled texture registration")
        );
    }

    #[test]
    fn a_zero_address_placed_texture_is_an_empty_table_slot() {
        use crate::native_metal::bindings::DescriptorSlot;

        let resource = placed_texture_resource(4, 4, 28);
        let view = placed_view_desc(0, 4, 28, 0, 0, 0);
        for unordered in [false, true] {
            let slot = placed_slot(unordered, &resource, &view, |_| {
                panic!("a null view must not register a texture")
            });
            assert_eq!(slot, DescriptorSlot::Empty);
        }
    }

    #[test]
    fn placed_view_refusals_are_named() {
        use crate::native_metal::bindings::DescriptorSlot;

        let buffer = placed_buffer_resource(64);
        let assert_refused = |slot, why: &'static str| {
            assert_eq!(slot, DescriptorSlot::Unresolvable(why));
        };

        // No device memory.
        assert_refused(
            placed_slot(
                false,
                &buffer,
                &placed_view_desc(0, 1, 0, 0, 16, 4),
                |_| unreachable!(),
            ),
            "a placed buffer view names no device memory",
        );
        // A range past the resource footprint.
        assert_refused(
            placed_slot(
                false,
                &buffer,
                &placed_view_desc(0x1000, 1, 0, 0, 32, 4),
                |_| unreachable!(),
            ),
            "a placed buffer view's range is not within its resource footprint",
        );
        // An unknown resource dimension.
        let mut unknown = buffer;
        unknown[0] = 99;
        assert_refused(
            placed_slot(
                false,
                &unknown,
                &placed_view_desc(0x1000, 1, 0, 0, 1, 4),
                |_| unreachable!(),
            ),
            "a placed view's resource dimension is unknown",
        );
        // A buffer resource named through a texture view description.
        assert_refused(
            placed_slot(
                false,
                &buffer,
                &placed_view_desc(0x1000, 4, 0, 0, 0, 0),
                |_| unreachable!(),
            ),
            "a placed buffer view is described as a texture",
        );
        // A zero-length buffer.
        assert_refused(
            placed_slot(
                false,
                &placed_buffer_resource(0),
                &placed_view_desc(0x1000, 1, 0, 0, 0, 0),
                |_| unreachable!(),
            ),
            "a placed buffer view has no bytes",
        );
        // A texture resource named through a buffer view description.
        let texture = placed_texture_resource(4, 4, 28);
        assert_refused(
            placed_slot(
                false,
                &texture,
                &placed_view_desc(0x1000, 1, 28, 0, 0, 0),
                |_| unreachable!(),
            ),
            "a placed texture view is described as a buffer",
        );
        // A zero address does not make a mismatched texture view valid.
        assert_refused(
            placed_slot(
                false,
                &texture,
                &placed_view_desc(0, 1, 28, 0, 0, 0),
                |_| unreachable!(),
            ),
            "a placed texture view is described as a buffer",
        );
    }

    #[test]
    fn a_placed_buffer_slot_enumerates_in_a_buffer_only_table() {
        use crate::native_metal::bindings::{
            DescriptorSlot, GuestBinding, TableRunError, enumerate_descriptor_table,
        };
        use victory_metal::wire_v3::DescriptorKind;

        const BASE: u64 = 0x3000_0000;
        const ADDRESS: u64 = 0x1_2345_6000;
        let buffer = placed_buffer_resource(0x400);
        let view = placed_view_desc(ADDRESS, 1, 0, 0, 0x40, 16);
        let run = enumerate_descriptor_table(BASE, |handle| {
            if handle == BASE {
                placed_slot(false, &buffer, &view, |_| unreachable!())
            } else {
                DescriptorSlot::Empty
            }
        })
        .expect("a placed buffer slot is a live buffer entry");
        assert_eq!(run.kind, DescriptorKind::Srv);
        assert_eq!(
            run.entries,
            vec![GuestBinding {
                address: ADDRESS,
                len: 0x400,
            }]
        );

        // The same buffer-only table still refuses a placed texture slot.
        let texture = placed_texture_resource(4, 4, 28);
        let texture_view = placed_view_desc(ADDRESS, 4, 28, 0, 0, 0);
        let error = enumerate_descriptor_table(BASE, |handle| {
            if handle == BASE {
                placed_slot(false, &texture, &texture_view, |r| Ok(r.handle))
            } else {
                DescriptorSlot::Empty
            }
        })
        .expect_err("the buffer-only enumerator cannot carry a registered resource");
        assert!(matches!(error, TableRunError::Unsupported(_)));
    }

    #[test]
    fn a_mixed_placed_run_is_refused_not_mis_bound() {
        use crate::native_metal::bindings::{
            DescriptorEntry, DescriptorSlot, TableRunBoundary, TableRunError,
            VIEW_DESCRIPTOR_INCREMENT, enumerate_descriptor_table_typed,
        };
        use victory_metal::wire_v3::DescriptorKind;

        const BASE: u64 = 0x4000_0000;
        const ADDRESS: u64 = 0x1_2345_6000;
        let buffer = placed_buffer_resource(0x400);
        let buffer_view = placed_view_desc(ADDRESS, 1, 0, 0, 0x40, 16);
        let texture = placed_texture_resource(4, 4, 28);
        let texture_view = placed_view_desc(ADDRESS, 4, 28, 0, 0, 0);
        let slot = |handle: u64| ((handle - BASE) / VIEW_DESCRIPTOR_INCREMENT) as usize;

        // A placed UAV buffer and a placed SRV texture end the run as a kind
        // change, never as one table with the texture mis-bound into it.
        let run = enumerate_descriptor_table_typed(BASE, |handle| match slot(handle) {
            0 => placed_slot(true, &buffer, &buffer_view, |_| unreachable!()),
            1 => placed_slot(false, &texture, &texture_view, |r| Ok(r.handle)),
            _ => DescriptorSlot::Empty,
        })
        .expect("the homogeneous prefix enumerates");
        assert_eq!(run.kind, DescriptorKind::Uav);
        assert_eq!(run.len(), 1);
        assert_eq!(
            run.boundary,
            TableRunBoundary::KindChange {
                kind: DescriptorKind::Srv
            }
        );
        assert_eq!(
            run.require_homogeneous(),
            Err(TableRunError::MixedKind {
                run_kind: DescriptorKind::Uav,
                next_kind: DescriptorKind::Srv,
            })
        );

        // Two same-kind placed SRV entries (one buffer, one texture) enumerate
        // both shapes, so the encoder refuses the mixed table instead of
        // binding a prefix.
        let run = enumerate_descriptor_table_typed(BASE, |handle| match slot(handle) {
            0 => placed_slot(false, &buffer, &buffer_view, |_| unreachable!()),
            1 => placed_slot(false, &texture, &texture_view, |r| Ok(r.handle)),
            _ => DescriptorSlot::Empty,
        })
        .expect("the mixed run enumerates");
        assert_eq!(run.len(), 2);
        assert!(matches!(run.entries[0], DescriptorEntry::Buffer(_)));
        assert!(matches!(run.entries[1], DescriptorEntry::Texture(_)));
    }

    #[test]
    fn the_placed_census_counts_resolutions_and_names_refusals() {
        placed_census::reset();
        const BUFFER_REFUSAL: &str = "a placed buffer view names no device memory";

        let buffer = placed_buffer_resource(64);
        let buffer_view = placed_view_desc(0x1000, 1, 0, 0, 16, 4);
        let _ = placed_slot(false, &buffer, &buffer_view, |_| unreachable!());
        let texture = placed_texture_resource(4, 4, 28);
        let texture_view = placed_view_desc(0x2000, 4, 28, 0, 0, 0);
        let _ = placed_slot(false, &texture, &texture_view, |r| Ok(r.handle));
        assert_eq!(placed_census::counts(), [1, 1]);

        let before = crate::native_metal::telemetry::named_refusal_histogram()
            .get(BUFFER_REFUSAL)
            .copied()
            .unwrap_or(0);
        let _ = placed_slot(
            false,
            &buffer,
            &placed_view_desc(0, 1, 0, 0, 1, 4),
            |_| unreachable!(),
        );
        let after = crate::native_metal::telemetry::named_refusal_histogram()
            .get(BUFFER_REFUSAL)
            .copied()
            .unwrap_or(0);
        assert_eq!(after, before + 1, "the refusal is in the named census");
        assert_eq!(placed_census::counts(), [1, 1], "a refusal is not a resolution");
    }

    /// ADR-054: a texture created with `flags == 0` — here an at-address
    /// texture, the class Boot #26 refused at `BeginRenderPass` — has no
    /// creation-time registration. The first `OMSetRenderTargets` bind
    /// registers it once with usage 1 (colour); a second bind of the same
    /// handle sends nothing.
    #[test]
    fn binding_an_unregistered_colour_target_registers_it_once() {
        use crate::resource::{
            ATTACHMENT_USAGE_COLOR, test_texture_at_address, test_texture_desc,
        };
        use std::cell::RefCell;

        const OPERATION: &str =
            "OMSetRenderTargets: render target is not registered with the host";
        let address = 0x2_E2A6_A000u64;
        // DXGI 28 = R8G8B8A8_UNORM, flags 0: only an RTV ever names it.
        let resource = test_texture_at_address(test_texture_desc(64, 64, 28, 0), address);
        let session: RefCell<Vec<u64>> = RefCell::new(Vec::new());
        let sent: RefCell<Vec<(u8, u8)>> = RefCell::new(Vec::new());

        let first = attachment_resource(
            resource,
            ATTACHMENT_USAGE_COLOR,
            OPERATION,
            |handle| session.borrow().contains(&handle),
            |request| {
                sent.borrow_mut().push((request.usage, request.format));
                session.borrow_mut().push(request.handle);
                Ok((true, None))
            },
        )
        .expect("the first bind registers the colour target");
        assert_eq!(first.allocation_id, address, "the kind 8 handle is the memory");
        assert_eq!(first.generation, 1);
        assert_eq!(
            sent.borrow().as_slice(),
            [(ATTACHMENT_USAGE_COLOR, 0)],
            "one colour registration with the RGBA8 wire code"
        );

        // The same target again: the session holds it, so no second request.
        attachment_resource(
            resource,
            ATTACHMENT_USAGE_COLOR,
            OPERATION,
            |handle| session.borrow().contains(&handle),
            |_| panic!("a registered attachment must not be sent again"),
        )
        .expect("a second bind reuses the registration");
        assert_eq!(sent.borrow().len(), 1, "a second bind sends nothing");
    }

    /// A depth bind registers with usage 2, and a typeless-free depth format
    /// keeps its concrete host code: the depth plane is never sent as colour.
    #[test]
    fn binding_an_unregistered_depth_target_registers_usage_2() {
        use crate::resource::{
            ATTACHMENT_USAGE_DEPTH, test_texture_at_address, test_texture_desc,
        };
        use std::cell::RefCell;

        // DXGI 55 = D16_UNORM -> kind 8 wire code 54.
        let resource = test_texture_at_address(test_texture_desc(64, 64, 55, 0), 0x2_E2A6_B000);
        let sent: RefCell<Vec<(u8, u8)>> = RefCell::new(Vec::new());
        attachment_resource(
            resource,
            ATTACHMENT_USAGE_DEPTH,
            "OMSetRenderTargets: depth target is not registered with the host",
            |_| false,
            |request| {
                sent.borrow_mut().push((request.usage, request.format));
                Ok((true, None))
            },
        )
        .expect("the depth target registers");
        assert_eq!(
            sent.borrow().as_slice(),
            [(ATTACHMENT_USAGE_DEPTH, 54)],
            "depth usage 2 with the D16_UNORM host code"
        );
    }

    /// A host refusal keeps the pass from being encoded and is a named refusal
    /// of the operation; the handle is in the log line. Nothing is guessed and
    /// the pass is not recorded.
    #[test]
    fn a_refused_attachment_registration_refuses_the_pass() {
        use crate::native_metal::producer::ProducerError;
        use crate::resource::{test_texture_at_address, test_texture_desc};

        const OPERATION: &str =
            "OMSetRenderTargets: render target is not registered with the host";
        let resource = test_texture_at_address(test_texture_desc(64, 64, 28, 0), 0x2_E2A6_C000);
        let mut sent = 0;
        let result = attachment_resource(
            resource,
            crate::resource::ATTACHMENT_USAGE_COLOR,
            OPERATION,
            |_| false,
            |_| {
                sent += 1;
                Ok((
                    false,
                    Some("texture was not registered with render_target usage".to_string()),
                ))
            },
        );
        assert_eq!(sent, 1);
        assert_eq!(
            result,
            Err(ProducerError::unregistered(OPERATION)),
            "the pass is refused by name, not encoded with a guessed format"
        );
    }

    /// A texture the kind 8 codes cannot express is a named refusal before any
    /// request, and a buffer is not treated as an attachment.
    #[test]
    fn an_inexpressible_attachment_is_a_named_refusal() {
        use crate::native_metal::producer::ProducerError;
        use crate::resource::{test_buffer, test_texture_at_address, test_texture_desc};

        // DXGI 0 has no host code.
        let resource = test_texture_at_address(test_texture_desc(64, 64, 0, 0), 0x2_E2A6_D000);
        let mut sent = 0;
        let result = attachment_resource(
            resource,
            crate::resource::ATTACHMENT_USAGE_COLOR,
            "ClearRenderTargetView: render target is not registered with the host",
            |_| false,
            |_| {
                sent += 1;
                Ok((true, None))
            },
        );
        assert_eq!(sent, 0, "no request for a shape it cannot express");
        assert_eq!(
            result,
            Err(ProducerError::unregistered(
                "ClearRenderTargetView: render target is not registered with the host"
            ))
        );

        let buffer = test_buffer(64);
        let result = attachment_resource(
            buffer,
            crate::resource::ATTACHMENT_USAGE_COLOR,
            "ClearDepthStencilView: depth target is not registered with the host",
            |_| false,
            |_| unreachable!("a buffer is refused before any request"),
        );
        assert!(matches!(result, Err(ProducerError::Unsupported { .. })));
    }

    /// A clear of a target `OMSetRenderTargets` never bound still registers it:
    /// both clear paths go through the same decision point with their own
    /// usage.
    #[test]
    fn clearing_an_unbound_target_registers_it() {
        use crate::resource::{test_texture_at_address, test_texture_desc};
        use std::cell::RefCell;

        let colour = test_texture_at_address(test_texture_desc(64, 64, 28, 0), 0x2_E2A6_E000);
        let depth = test_texture_at_address(test_texture_desc(64, 64, 55, 0), 0x2_E2A6_F000);
        let sent: RefCell<Vec<(u64, u8)>> = RefCell::new(Vec::new());

        attachment_resource(
            colour,
            crate::resource::ATTACHMENT_USAGE_COLOR,
            "ClearRenderTargetView: render target is not registered with the host",
            |_| false,
            |request| {
                sent.borrow_mut().push((request.handle, request.usage));
                Ok((true, None))
            },
        )
        .expect("the colour clear registers its target");
        attachment_resource(
            depth,
            crate::resource::ATTACHMENT_USAGE_DEPTH,
            "ClearDepthStencilView: depth target is not registered with the host",
            |_| false,
            |request| {
                sent.borrow_mut().push((request.handle, request.usage));
                Ok((true, None))
            },
        )
        .expect("the depth clear registers its target");

        assert_eq!(
            sent.borrow().as_slice(),
            [(0x2_E2A6_E000, 1), (0x2_E2A6_F000, 2)],
            "each clear registers with its own attachment usage"
        );
    }

    /// ADR-061: the stride a title states in `IASetVertexBuffers` is what the
    /// v2 layout encoder sends, per slot, and an unstated slot stays counted
    /// instead of being given an invented packed stride.
    #[test]
    fn vertex_buffer_strides_reach_the_guest_layout_encoder() {
        use crate::native_metal::state::{self, GuestInputElement, GuestInputLayout};

        state::reset_vertex_layout_telemetry();

        // A multi-slot bind starting at slot 1; slot 2 states no stride.
        record_vertex_strides(1, &[32, 0, 48]);
        let strides = state::vertex_strides();
        assert_eq!(strides[0], None, "a slot before the start is untouched");
        assert_eq!(strides[1], Some(32));
        assert_eq!(strides[2], None, "a zero stride is never adopted");
        assert_eq!(strides[3], Some(48));

        let elements = vec![
            GuestInputElement {
                index: 11,
                format: 2,
                offset: 0,
                slot: 1,
                per_instance: false,
                step_rate: 0,
            },
            GuestInputElement {
                index: 12,
                format: 4,
                offset: 0,
                slot: 2,
                per_instance: false,
                step_rate: 0,
            },
        ];
        let layout = GuestInputLayout::from_elements(elements, &state::vertex_strides())
            .expect("both slots are declared");
        let chunk = layout.encode();
        // Six-byte header, eleven bytes per attribute: the stride is at +7.
        assert_eq!(
            u32::from_le_bytes(chunk[6 + 7..6 + 11].try_into().unwrap()),
            32,
            "the observed stride reaches the encoder"
        );
        let second = 6 + 11;
        assert_eq!(
            u32::from_le_bytes(chunk[second + 7..second + 11].try_into().unwrap()),
            0,
            "an unobserved slot is encoded zero, never a packed guess"
        );
        assert_eq!(
            state::ia_stride_unknown(),
            1,
            "the unstated slot is counted"
        );

        // A null bind unbinds exactly the slots it names.
        clear_vertex_strides(1, 2);
        let strides = state::vertex_strides();
        assert_eq!(strides[1], None);
        assert_eq!(strides[2], None);
        assert_eq!(
            strides[3],
            Some(48),
            "a slot outside the clear keeps its stride"
        );

        state::reset_vertex_layout_telemetry();
        assert_eq!(state::vertex_strides(), [None; state::VERTEX_SLOTS]);
    }

    /// ADR-064 follow-up: the first-slot census counts the source that named a
    /// table's base slot and the kind it named, per stage, so a boot can tell a
    /// compute table that was classified from one nobody could look at.
    #[test]
    fn first_slot_census_counts_source_and_kind_per_stage() {
        use crate::native_metal::bindings::{DescriptorSlot, SlotSource};
        use victory_metal::wire_v3::DescriptorKind;

        let before = table_slot_census::counts("compute");
        table_slot_census::note(
            "compute",
            SlotSource::HeapBytes,
            DescriptorSlot::Texture(DescriptorKind::Srv, 0x1000),
        );
        table_slot_census::note("compute", SlotSource::Untracked, DescriptorSlot::Empty);
        table_slot_census::note(
            "compute",
            SlotSource::Registry,
            DescriptorSlot::Live(
                DescriptorKind::Cbv,
                crate::native_metal::bindings::GuestBinding {
                    address: 0x2000,
                    len: 16,
                },
            ),
        );
        table_slot_census::note(
            "compute",
            SlotSource::HeapBytes,
            DescriptorSlot::Unresolvable("a raw RDNA 2 buffer descriptor is empty"),
        );
        let after = table_slot_census::counts("compute");
        let delta = std::array::from_fn::<u64, 8, _>(|i| after[i] - before[i]);
        assert_eq!(
            delta,
            [
                1, // registry
                2, // heap_bytes
                1, // untracked
                1, // empty
                1, // unresolvable
                1, // buffers (registry, CBV)
                1, // textures (heap bytes)
                0, // samplers
            ],
            "each source, refusal and kind is counted under its own name"
        );
    }

    /// `CopyMemoryToMemoryX` is lowered onto the wire's `CopyBuffer`, not a
    /// named drop: the offsets are the exact allocation-relative addresses the
    /// guest named, so the host copies the bytes the call named.
    #[test]
    fn copy_memory_lowers_to_one_copy_buffer_with_allocation_offsets() {
        use crate::native_metal::bindings::{GuestRange, PAGE};
        use crate::native_metal::producer::{MetalProducer, RecordingSink};
        use victory_metal::wire_v3::CommandV3;

        let source = GuestRange {
            allocation_id: 5,
            generation: 1,
            byte_offset: 0x1_0000,
            size: PAGE,
        };
        let destination = GuestRange {
            allocation_id: 9,
            generation: 1,
            byte_offset: 0x3_0000,
            size: PAGE,
        };
        let mut producer = MetalProducer::new(2, 1).expect("a list identity");
        lower_copy_memory(
            &mut producer,
            &source,
            0x1_0a00,
            &destination,
            0x3_0040,
            0x100,
        )
        .expect("two registered, non-overlapping ranges are copyable");

        let mut sink = RecordingSink::new();
        producer.submit(&mut sink).expect("the copy records");
        let submissions = sink.submissions();
        assert_eq!(submissions.len(), 1);
        assert_eq!(submissions[0].commands.len(), 1);
        match &submissions[0].commands[0] {
            CommandV3::CopyBuffer(copy) => {
                assert_eq!(copy.src_allocation_id, 5);
                assert_eq!(copy.src_offset, 0x10000 + 0xa00);
                assert_eq!(copy.dst_allocation_id, 9);
                assert_eq!(copy.dst_offset, 0x30000 + 0x40);
                assert_eq!(copy.length, 0x100);
            }
            other => panic!("expected one CopyBuffer, got {other:?}"),
        }
    }

    /// A same-allocation copy whose ranges overlap is refused by name: the
    /// wire copy has no `memmove` ordering, so lowering it would be undefined.
    #[test]
    fn copy_memory_overlap_in_one_allocation_is_refused_by_name() {
        use crate::native_metal::bindings::{GuestRange, PAGE};
        use crate::native_metal::producer::MetalProducer;

        let range = GuestRange {
            allocation_id: 5,
            generation: 1,
            byte_offset: 0,
            size: PAGE,
        };
        let mut producer = MetalProducer::new(2, 1).expect("a list identity");
        let error = lower_copy_memory(&mut producer, &range, 0x100, &range, 0x180, 0x100)
            .expect_err("overlapping ranges cannot be one wire copy");
        let shown = error.to_string();
        assert!(shown.contains("overlap"), "{shown}");

        // The adjacent case is not an overlap and still lowers.
        lower_copy_memory(&mut producer, &range, 0x100, &range, 0x200, 0x100)
            .expect("adjacent ranges do not overlap");
    }

    /// Every upload refusal is counted under a fixed name, and the published
    /// list cannot grow past its cap: an overflow is folded into `omitted`.
    #[test]
    fn upload_refusal_reasons_are_fixed_and_the_published_list_is_bounded() {
        use census::UploadRefusal as Reason;

        census::reset_texture_uploads_for_test();
        census::note_texture_upload_refused(Reason::FormatUnsupported);
        census::note_texture_upload_refused(Reason::FormatUnsupported);
        census::note_texture_upload_refused(Reason::NoXmemBacking);
        assert_eq!(
            census::texture_upload_refusals_by_reason(),
            vec![("no-xmem-backing", 1), ("format-unsupported", 2)]
        );
        assert_eq!(census::texture_upload_counts()[2], 3, "the total agrees");

        // The cap is enforced by the fold, not by the caller: one pair per
        // reason plus a tail becomes `MAX - 1` pairs and one `omitted`.
        let pairs: Vec<(&'static str, u64)> = (0..census::MAX_UPLOAD_REFUSAL_REASONS + 2)
            .map(|index| (Reason::NAMES[index % Reason::NAMES.len()], 1))
            .collect();
        let folded = census::bounded_reason_pairs(pairs);
        assert_eq!(folded.len(), census::MAX_UPLOAD_REFUSAL_REASONS);
        assert_eq!(folded.last(), Some(&("omitted", 2)));

        census::reset_texture_uploads_for_test();
    }

    /// A native list stages `Write32BitValueBottomOfPipe` with its producer
    /// instead of storing at record time, and a `Reset` before the list runs
    /// discards it.
    ///
    /// On the base revision `defer_write` fell through to an immediate store on
    /// the native path (there is no host list), so the word moved while the
    /// list was still being recorded.
    #[cfg(not(windows))]
    #[test]
    fn a_native_bottom_of_pipe_write_is_staged_not_stored_at_record_time() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );

        let mut word = 0u32;
        let target = std::ptr::from_mut(&mut word) as u64;
        write32(list, target, 0xABCD_1234, 0, 0);
        assert_eq!(
            word, 0,
            "recording a native list's bottom-of-pipe write must not store into guest memory"
        );

        // The generation never reached `ExecuteCommandLists`: `Reset` must drop
        // the staged write rather than leave it to a later submission.
        assert_eq!(reset(list, allocator, null), S_OK);
        assert_eq!(word, 0, "a reset generation's write must never land");

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }
}
