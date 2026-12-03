//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::native_metal::abi_trace;
use crate::resource::{Memory, PAGEABLE_IIDS};
#[cfg(any(windows, test, target_os = "macos"))]
use crate::native_metal::telemetry::{self, call_names};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
#[path = "descriptor/native_heap.rs"]
pub(crate) mod native_heap;
// Also built for tests, which run where `host` cannot.
#[cfg(any(windows, test))]
mod paged;
/// C81: the bounded tail watch over placed guest ranges.
pub mod tail_watch;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (Grand Theft Auto VI) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    #[cfg(windows)]
    native_snapshot: std::sync::Mutex<native_heap::Snapshot>,
    /// A shader-visible heap in the title's memory, tracked: the title also
    /// copies descriptors into it itself, as bytes (`sync_heaps`).
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

#[cfg(windows)]
pub(crate) use host::fallback_samplers;

/// A title heap's host copy.
pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of Grand Theft Auto VI's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        // Submissions held off while a view heap is made and filled
        // (`Host::quiet`), from before `pending` is taken: `mirror` waits
        // for that with `SHADER_HEAPS` held, which a submission waits for.
        let _quiet = (self.desc.kind == VIEWS_KIND)
            .then(|| crate::host::host()?.quiet())
            .flatten();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// Bytes between consecutive descriptors, when this heap's kind has a
    /// descriptor increment (ADR-064).
    pub(crate) fn descriptor_stride(&self) -> Option<u32> {
        increment(self.desc.kind)
    }

    /// Descriptors this heap was created with.
    pub(crate) fn descriptor_count(&self) -> u32 {
        self.desc.count
    }

    /// The raw descriptor bytes at `handle`, zero-padded to eight words.
    ///
    /// The guest leaves either its own live-slot record or an RDNA 2
    /// descriptor here; the table enumerator classifies whichever it finds.
    /// `None` when `handle` is not a stride-aligned descriptor of this heap,
    /// so a caller never reads past the heap's memory.
    pub(crate) fn read_descriptor(&self, handle: u64) -> Option<[u32; 8]> {
        let step = self.descriptor_stride()?;
        let index = self.index(handle)?;
        let offset = u64::from(index).checked_mul(u64::from(step))?;
        if handle.checked_sub(self.start)? != offset {
            return None;
        }
        let offset = usize::try_from(offset).ok()?;
        let mut words = [0u32; 8];
        // SAFETY: `index` proved the descriptor is inside this heap's
        // `count * stride` bytes, which live until the heap is released; the
        // caller holds the heap for the duration of the read.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self.start as *const u8).add(offset),
                words.as_mut_ptr().cast::<u8>(),
                (step as usize).min(size_of::<[u32; 8]>()),
            );
        }
        Some(words)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

#[cfg(any(windows, test))]
type Registration = (u64, u64, usize);

/// Registers a heap, retiring any range it overlaps. Descriptor handles carry
/// no heap identity, so two live heaps cannot unambiguously own one address.
#[cfg(any(windows, test))]
fn register_heap(heaps: &mut Vec<Registration>, (start, end): (u64, u64), at: usize) {
    heaps.retain(|&(old_start, old_end, _)| old_end <= start || end <= old_start);
    heaps.push((start, end, at));
}

/// Removes only this heap's registration.
#[cfg(any(windows, test))]
fn unregister_heap(heaps: &mut Vec<Registration>, at: usize) {
    heaps.retain(|&(_, _, heap)| heap != at);
}

#[cfg(any(windows, test))]
static AMBIGUOUS_RANGE: std::sync::Once = std::sync::Once::new();

/// The heap owning `handle`, if exactly one registered range contains it.
#[cfg(any(windows, test))]
fn heap_at(heaps: &[Registration], handle: u64) -> Option<usize> {
    let mut found = None;
    for &(start, end, at) in heaps {
        if (start..end).contains(&handle) && found.replace(at).is_some() {
            AMBIGUOUS_RANGE.call_once(|| {
                tracing::warn!(
                    handle,
                    "overlapping descriptor heaps: descriptor write refused"
                )
            });
            return None;
        }
    }
    found
}

/// A shader-visible heap this process still tracks, as a descriptor-slot
/// reader needs it (an ADR-064 follow-up).
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrackedHeap {
    /// Whether the heap holds sampler descriptors (16 bytes) rather than
    /// views (32 bytes).
    pub(crate) samplers: bool,
    /// Bytes between consecutive descriptors.
    pub(crate) stride: u32,
    /// Descriptors the heap was created with.
    pub(crate) count: u32,
    /// The first descriptor.
    pub(crate) start: u64,
}

/// The shader-visible heap that owns `handle`, if this process still tracks
/// one exactly.
///
/// Descriptor handles carry no heap identity, so a handle is in a heap when
/// it lies in `[start, start + stride * count)` at a whole stride. `None`
/// means no tracked heap covers it: the caller must not read the memory.
#[cfg(windows)]
pub(crate) fn tracked_heap(handle: u64) -> Option<TrackedHeap> {
    if handle == 0 {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let at = heap_at(&heaps, handle)?;
    // SAFETY: registered heaps stay alive until `Heap::drop`, which removes
    // their registration under the write lock we share here.
    let heap = unsafe { &*(at as *const Heap) };
    let stride = heap.descriptor_stride()?;
    if heap.index(handle).is_none() {
        return None;
    }
    Some(TrackedHeap {
        samplers: heap.samplers(),
        stride,
        count: heap.descriptor_count(),
        start: heap.start,
    })
}

/// The raw descriptor bytes at `handle` in a tracked shader-visible heap and
/// whether that heap holds samplers.
///
/// This is the console-bytes read an ADR-064 follow-up added for a table bound on a list
/// that never recorded `SetDescriptorHeaps`: the descriptor sits in a heap
/// the process still tracks, so its own RDNA 2 bits name it. `None` when no
/// tracked heap covers `handle`, so a caller never reads past a heap's
/// memory.
#[cfg(windows)]
pub(crate) fn tracked_descriptor(handle: u64) -> Option<(bool, [u32; 8])> {
    if handle == 0 {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let at = heap_at(&heaps, handle)?;
    // SAFETY: as in `tracked_heap`.
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap.samplers(), heap.read_descriptor(handle)?))
}

/// Whether the slot at `handle` carries this backend's live-slot record.
///
/// A tagged slot is the registry's to name, even when its record has gone
/// stale: the twenty bytes after the three-word record are not another
/// descriptor, so classifying them as console bytes would name a resource
/// nobody bound.
#[cfg(windows)]
pub(crate) fn tagged(handle: u64) -> bool {
    // SAFETY: the title passes a descriptor handle it owns, as `view`
    // already reads from it.
    handle != 0 && unsafe { (handle as *const u32).read_unaligned() } == VIEW_TAG
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    #[cfg(feature = "diagnostics")]
    let waited = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MirrorWaitUs);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    drop(waited);
    let Some(at) = heap_at(&heaps, handle) else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors what the title wrote into its shader-visible heaps without a
/// call: Grand Theft Auto VI copies descriptors (our records) into its heap
/// as bytes, so only a change of its memory shows them. Each slot of a page
/// written since the last sync is made again if its record changed (in the
/// world 1,300-14,400 slots a frame, against a few hundred views made by
/// calls). Called before each submission: shaders take descriptors from the
/// heap at indices in their data, where a slot never mirrored reads nothing.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    /// A heap's start, its address, and `(from, to, fallback_check)` byte ranges.
    type Written = (u64, usize, Vec<(usize, usize, bool)>);
    let frame = crate::frame::current();
    let page_size = crate::watch::PAGE;
    // The written ranges of every heap, taken in one short hold of the lock.
    let work: Vec<Written> = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            .filter_map(|&(start, end, at)| {
                // SAFETY: registered heaps are live (removed when dropped).
                let heap = unsafe { &*(at as *const Heap) };
                // As before: ranges are taken only once the heap has its
                // host heap, so writes before that are not lost.
                let (Some(Some(_)), Some(written), Some(step)) =
                    (heap.host.get(), &heap.written, increment(heap.desc.kind))
                else {
                    return None;
                };
                let mut parts: Vec<(usize, usize, bool)> = Vec::new();
                if crate::port_descriptors::adopted(start) {
                    // Renderer port #2: the slots the title's patched stores and our
                    // calls marked, plus periodic fallback pages from the write watch.
                    let step = step as usize;
                    for (first, n) in crate::port_descriptors::take(start).unwrap_or_default() {
                        let from = start as usize + first as usize * step;
                        let to = (from + n as usize * step).min(end as usize);
                        if from < to {
                            parts.push((from, to, false));
                        }
                    }
                    if crate::port_descriptors::ask_due(frame) {
                        let taken = written.take(start as usize, usize::MAX);
                        crate::port_descriptors::asked(&taken);
                    }
                    for page in crate::port_descriptors::to_check(frame) {
                        let from = page.max(start as usize);
                        let to = page.saturating_add(page_size).min(end as usize);
                        if from < to {
                            parts.push((from, to, true));
                        }
                    }
                } else {
                    for (from, to) in written.take(start as usize, usize::MAX) {
                        let from = from.max(start as usize);
                        let to = to.min(end as usize);
                        if from < to {
                            parts.push((from, to, false));
                        }
                    }
                }
                Some((start, at, parts))
            })
            .collect()
    };
    // Then page by page, the lock held for one page at a time: title
    // threads writing views (`mirror`) wait on it, and held across every
    // page of every heap they waited ~100 ms a frame in the world (some
    // 650,000 slots checked a frame, 29 submissions). A heap is not dropped
    // while its page is made: `Heap::drop` takes the write lock to leave the
    // list, so a heap still listed under the lock is alive.
    let mut page_buf = vec![0u8; page_size];
    for (start, at, ranges) in work {
        for (from, to, check) in ranges {
            let checking = check.then(std::time::Instant::now);
            for base in (from & !(page_size - 1)..to).step_by(page_size) {
                let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
                if !heaps.iter().any(|&(s, _, h)| (s, h) == (start, at)) {
                    break;
                }
                // SAFETY: listed under the lock we hold, so not yet dropped.
                let heap = unsafe { &*(at as *const Heap) };
                let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind))
                else {
                    break;
                };
                let step = u64::from(step);
                let (page, end) = (base.max(from), (base + page_size).min(to));
                let len = end - page;
                // By page: read the whole mapped range once; one with nothing
                // mapped (the title unmaps heap pages too) holds no records.
                if !crate::host::read_into(page as *const u8, &mut page_buf[..len]) {
                    continue;
                }
                let (first, last) = (
                    (page as u64 - start) / step,
                    (end as u64 - start).div_ceil(step),
                );
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::SyncSlots,
                    last.min(u64::from(heap.desc.count)).saturating_sub(first),
                );
                host.sync_slots_bytes_checked(
                    first as u32,
                    last.min(u64::from(heap.desc.count)) as u32,
                    start,
                    step,
                    page as u64,
                    &page_buf[..len],
                    check,
                );
            }
            if let Some(began) = checking {
                crate::port_descriptors::CHECKED[4].fetch_add(
                    began.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
    }
}

/// Makes the views of slots `slots` that were left null (textures the title
/// placed itself, textures given up) in every shader-visible view heap, now
/// that shaders read them (`crate::shadow::take_reads`), and stamps what
/// they view as used (`crate::resource::evict`).
#[cfg(windows)]
pub(crate) fn make_read(slots: &[u32]) {
    // The placed textures those slots view are made first, without the
    // heaps' lock, which every title thread writing a view waits on (making
    // a texture takes up to milliseconds; title threads waited 1-6 s a frame,
    // runs evict2, noevict1). They are never released, so they outlive it;
    // the lock is held only to look the slots up and to make the views.
    let placed: Vec<View> = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            // SAFETY: registered heaps are live (removed when dropped).
            .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
            .filter(|heap| heap.desc.kind == VIEWS_KIND)
            .filter_map(|heap| heap.host.get()?.as_ref().map(|host| (heap, host)))
            .flat_map(|(heap, host)| slots.iter().filter(|&&i| i < heap.desc.count).filter_map(|&i| host.unmade_placed(i)))
            .collect()
    };
    #[cfg(test)]
    tests::while_making(slots);
    // Several at a time (each a committed texture; hundreds in a new shot,
    // 7 % of the submitting thread when made one by one, run evict5).
    crate::texture::in_parallel(placed.len(), |i| {
        let _ = host::placed_texture(&placed[i]);
    });
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        for &i in slots.iter().filter(|&&i| i < heap.desc.count) {
            host.mirror(i, start + u64::from(i) * u64::from(step), true);
            host.stamp_read(i);
        }
    }
}

/// Makes again, in every shader-visible view heap, the unordered texture
/// views left null when their textures were given up
/// (`VICTORY_EVICT_HEAP_UAV`): from now on shaders write through heaps.
#[cfg(windows)]
pub(crate) fn remake_unordered() {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut made = 0;
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), Some(step), VIEWS_KIND) = (heap.host.get(), increment(heap.desc.kind), heap.desc.kind) {
            made += host.remake_unordered(start, u64::from(step));
        }
    }
    tracing::info!(made, "shaders write through heaps: unordered texture views made again");
}

/// The host textures (raw pointers) that slots `slots` of the
/// shader-visible view heaps view.
#[cfg(windows)]
pub(crate) fn read_textures(slots: &[u32]) -> std::collections::HashSet<usize> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut textures = std::collections::HashSet::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            textures.extend(host.textures_at(slots));
        }
    }
    textures
}

/// Every shader-visible view heap's title slots viewing one of the host
/// textures `textures` (raw pointers) are left null, made again when read
/// (`crate::resource::evict` gives those textures up). Dynamic slots stay
/// made for the lists that recorded them.
#[cfg(windows)]
pub(crate) fn evict(textures: &std::collections::HashSet<usize>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            host.evict(textures);
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the host heap behind the title heap at `heap` while that
/// heap cannot be released; None if it is gone or has no host heap.
#[cfg(windows)]
pub(crate) fn with_host<R>(heap: usize, f: impl FnOnce(&host::HostHeap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == heap) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped, which waits
    // for the lock we hold).
    let host = unsafe { &*(heap as *const Heap) }.host.get()?.as_ref()?;
    Some(f(host))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        unregister_heap(&mut heaps, at);
        // Nothing can find the heap by now. The table's lock is taken
        // inside the heaps' lock (`memory::bind`), never the other way
        // round, so it is taken here after the heaps' lock is let go.
        drop(heaps);
        crate::port_descriptors::let_go(self.start);
        crate::memory::release(at);
        // C81: the placed heap's block tails are no longer readable.
        if let Some(size) = increment(self.desc.kind)
            .map(|step| u64::from(step) * u64::from(self.desc.count))
        {
            tail_watch::unregister(self.start, size);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(this: This, kind: u32) -> u32 {
    let size = increment(kind).unwrap_or(0);
    // The vtable passes the device; the engine's own layout helpers pass null,
    // so only the guest's query is traced (one line per query).
    if !this.is_null() {
        abi_trace::record(
            abi_trace::calls::GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE,
            &[u64::from(kind), u64::from(size)],
        );
    }
    size
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    pub(crate) fn color_view_format(&self) -> u32 {
        if self.described != 0 && self.desc[0] != 0 {
            crate::resource::pc_format(self.desc[0])
        } else {
            crate::resource::title_format(self.resource).map_or(0, crate::resource::pc_format)
        }
    }

    /// The mip and first array slice addressed by this attachment view.
    #[cfg(any(windows, test))]
    pub(crate) fn attachment_subresource(&self) -> Option<(u16, u16)> {
        if self.described == 0 {
            return Some((0, 0));
        }
        let [_, dimension, a, b, c, _] = self.desc;
        // The DSV flags word precedes its union. MSAA array views have
        // a first slice but no mip field.
        let (mip, slice) = match (self.tag, dimension) {
            (RTV_TAG, 2 | 4 | 8) => (a, 0),
            (RTV_TAG, 3 | 5) => (a, b),
            (RTV_TAG, 7) => (0, a),
            (DSV_TAG, 1 | 3) => (b, 0),
            (DSV_TAG, 2 | 4) => (b, c),
            (DSV_TAG, 6) => (0, b),
            _ => (0, 0),
        };
        Some((mip.try_into().ok()?, slice.try_into().ok()?))
    }

    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        words[0] = crate::resource::pc_format(words[0]);
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Records a view creation that wrote nothing because its handle was zero.
///
/// The export's documented behaviour does not change; the latch makes the
/// silent zero output visible once per name.
fn note_view_failure(name: &'static str, handle: u64, resource: This) {
    #[cfg(any(windows, test, target_os = "macos"))]
    telemetry::note_call_failure(
        name,
        crate::object::S_OK,
        [handle, resource as usize as u64, 0],
    );
    #[cfg(not(any(windows, test, target_os = "macos")))]
    let _ = (name, handle, resource);
}

/// Records a render-target or depth view at `handle`.
///
/// `tag` is the view kind's tag and `usage` its kind 8 attachment usage code,
/// so a depth view is registered as depth on its first (and only) eager
/// attempt instead of first as a colour view (ADR-054).
fn record_attachment_view(resource: This, desc: *const [u32; 6], handle: u64, tag: u32, usage: u8) {
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // C80: where this record lands, so a fault dump can tell a runtime write
    // from the title's own descriptor stores on the same 64 KiB block.
    abi_trace::record(
        "AttachmentView",
        &[handle & 0xffff_ffff, handle >> 32, u64::from(tag)],
    );
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
    // C81: name an attachment record store that lands on a watched tail.
    tail_watch::note_write(
        "descriptor.attachment",
        handle,
        std::mem::size_of::<RtvRecord>() as u64,
    );
    // ADR-054: an RTV/DSV is the earliest point a texture is known to be an
    // attachment, so register it with the host now. Best-effort: view creation
    // has no D3D12 failure contract, and the bind path still refuses a pass
    // whose handle stays unregistered.
    #[cfg(windows)]
    register_created_view(resource, usage);
    #[cfg(not(windows))]
    let _ = (resource, usage);
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        note_view_failure(call_names::CREATE_RENDER_TARGET_VIEW, handle, resource);
        return;
    }
    record_attachment_view(
        resource,
        desc,
        handle,
        RTV_TAG,
        crate::resource::ATTACHMENT_USAGE_COLOR,
    );
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        note_view_failure(call_names::CREATE_DEPTH_STENCIL_VIEW, handle, resource);
        return;
    }
    record_attachment_view(
        resource,
        desc,
        handle,
        DSV_TAG,
        crate::resource::ATTACHMENT_USAGE_DEPTH,
    );
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// Best-effort eager kind 8 registration of a view's texture (ADR-054).
///
/// `usage` is the attachment code the view names (colour for an RTV, depth for
/// a DSV); `registered` short-circuits a handle this session already holds, so
/// creating a second view over one texture sends nothing. `register` is the
/// live wire send in production and is injected by tests.
///
/// Never fails view creation: a shape without kind 8 codes, a host refusal and
/// a transport failure are all counted and named
/// ([`crate::resource::note_view_registration_refusal`]), and the lazy bind
/// path refuses the pass if the handle stays unregistered.
#[cfg(any(windows, test))]
fn register_view_attachment(
    resource: This,
    usage: u8,
    registered: impl Fn(u64) -> bool,
    register: impl FnOnce(
        &crate::resource::TextureTableRegistration,
    ) -> Result<(bool, Option<String>), String>,
) -> bool {
    let Some(registration) = crate::resource::texture_attachment_registration(resource, usage)
    else {
        // A buffer (or no texture memory): no kind 8 handle to register.
        return false;
    };
    let registration = match registration {
        Ok(registration) => registration,
        Err(reason) => {
            crate::resource::note_view_registration_refusal(0, usage, reason);
            return false;
        }
    };
    let handle = registration.handle;
    if registered(handle) {
        return true;
    }
    match register(&registration) {
        Ok((true, _)) => true,
        Ok((false, reason)) => {
            crate::resource::note_view_registration_refusal(
                handle,
                usage,
                reason
                    .as_deref()
                    .unwrap_or("the host refused the registration"),
            );
            false
        }
        Err(error) => {
            crate::resource::note_view_registration_refusal(handle, usage, &error);
            false
        }
    }
}

/// Eagerly registers a created view's texture with the live session.
///
/// Only the native backend has a host registry to fill: the D3D12 path keeps
/// its own host resources and must not connect the Wire v3 session from a view
/// creation.
#[cfg(windows)]
fn register_created_view(resource: This, usage: u8) {
    if !crate::backend::metal_selected() {
        return;
    }
    register_view_attachment(
        resource,
        usage,
        crate::native_metal::queue::texture_registered,
        |registration| registration.send().map_err(|error| error.to_string()),
    );
}

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// A stable small code per view kind (ADR-036 trace; never the payload).
    fn tag(&self) -> u64 {
        match self {
            View::Constant(..) => 1,
            View::Shader(..) => 2,
            View::Unordered(..) => 3,
            View::Sampler(_) => 4,
            View::ConsoleSampler(_) => 5,
            View::Placed(..) => 6,
        }
    }

    /// Whether this view names a resource object. D3D12 writes a *null
    /// resource view* when `CreateShaderResourceView`/
    /// `CreateUnorderedAccessView` is called with a null resource; such a slot
    /// names neither a buffer nor a texture. It is not a live view, so a
    /// descriptor-table run treats it like an unwritten slot and ends there.
    /// The record stays in [`Views`] so the host view heap still makes its
    /// null view ([`crate::descriptor::host`] reads [`view_at`], not
    /// [`view`]). A null CBV keeps its own named refusal instead: it names a
    /// range, not a resource, and has a separate classification.
    #[cfg(any(windows, test))]
    fn names_a_resource(&self) -> bool {
        match *self {
            View::Shader(resource, _) | View::Unordered(resource, _, _) => resource != 0,
            View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) | View::Placed(..) => {
                true
            }
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
/// shortcut: views without a resource object (constant buffers, memory
/// views, samplers) are kept for the run; they are bounded by the title's
/// memory and sampler states.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
}

/// Read by every view written and every slot a draw binds, on the
/// title's threads at once; written when a view is first seen or its
/// resource released.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        abi_trace::record("DescriptorWrite", &[0, 0, 0]);
        return;
    }
    // ADR-036: every descriptor write, by where it lands (the two address
    // halves) and what it is. A write the title then cannot read back, or a
    // heap slot outside the memory it was handed, shows up here.
    abi_trace::record(
        "DescriptorWrite",
        &[handle & 0xffff_ffff, handle >> 32, view.tag()],
    );
    // A view seen before, as most are: its entry is found under the shared
    // lock, which keeps `forget` from making it stale while it is written.
    let known = {
        let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
        let found = views.index.get(&view).map(|&i| (i, views.list[i as usize].1));
        if let Some((i, generation)) = found {
            // SAFETY: the handle is a descriptor slot, at least 16 bytes.
            unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
            // C81: name a descriptor store that lands on a watched block tail.
            tail_watch::note_write("descriptor.record", handle, 12);
        }
        found.is_some()
    };
    if known {
        #[cfg(windows)]
        mirror(handle);
        return;
    }
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let i = match views.index.get(&view) {
        Some(&i) => i,
        None => {
            let i = match views.free.pop() {
                Some(i) => {
                    views.list[i as usize].0 = view.clone();
                    i
                }
                None => {
                    views.list.push((view.clone(), 1));
                    views.list.len() as u32 - 1
                }
            };
            for r in view.resources().into_iter().filter(|&r| r != 0) {
                views.by_resource.entry(r).or_default().push(i);
            }
            views.index.insert(view, i);
            i
        }
    };
    let generation = views.list[i as usize].1;
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    // C81: name a descriptor store that lands on a watched block tail.
    tail_watch::note_write("descriptor.record", handle, 12);
    drop(views);
    #[cfg(windows)]
    mirror(handle);
}

/// Bumped whenever [`forget`] invalidates a recorded view while holding `VIEWS`.
static VIEWS_FORGOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(any(windows, test))]
pub(crate) fn views_forgot() -> u64 {
    VIEWS_FORGOT.load(std::sync::atomic::Ordering::Acquire)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    let mut removed = false;
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        views.list[i as usize].1 = generation.wrapping_add(1).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        removed = true;
    }
    if removed {
        VIEWS_FORGOT.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// A current view whose resources cannot be freed while it is used: it holds
/// a reference on each resource object the view names (and none is made for
/// a resource the title's last release had already reached). The title's
/// release never waits for it. A release that would have been the last runs
/// at the pin's drop instead, on whichever thread drops it, so a pin is
/// dropped outside the locks the destructor takes (`VIEWS`, `bindless`,
/// `shadow`).
#[cfg(any(windows, test))]
pub(crate) struct ViewPin {
    view: View,
    held: [usize; 2],
}

#[cfg(any(windows, test))]
impl std::ops::Deref for ViewPin {
    type Target = View;

    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

#[cfg(any(windows, test))]
impl std::fmt::Debug for ViewPin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.view.fmt(f)
    }
}

#[cfg(any(windows, test))]
impl Drop for ViewPin {
    fn drop(&mut self) {
        for r in self.held.into_iter().filter(|&r| r != 0) {
            crate::object::release_ref(r as This);
        }
    }
}

/// The view of entry `i` if `generation` is still its own, pinned until the
/// returned value is dropped.
///
/// The references are taken under the shared lock. `Resource::drop` takes
/// the exclusive one (`forget`) before its memory goes, so the address of a
/// current entry's resource is still there to count on. A resource whose
/// count already reached zero is on its way out, and the view is not current
/// for it.
#[cfg(any(windows, test))]
fn view_at(i: u32, generation: u32) -> Option<ViewPin> {
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    let (view, current) = views.list.get(i as usize)?;
    if *current != generation {
        return None;
    }
    let view = view.clone();
    let mut held = [0usize; 2];
    let mut all = true;
    for (slot, r) in view.resources().into_iter().enumerate() {
        if r == 0 {
            continue;
        }
        if crate::object::try_add_ref(r as This) {
            held[slot] = r;
        } else {
            all = false;
        }
    }
    drop(views);
    // Dropped here, with the lock released, if a resource was already gone:
    // the references taken on the others may be their last.
    let pin = ViewPin { view, held };
    all.then_some(pin)
}

/// For each record (tag, index, generation): whether it names a view that
/// is current, as [`view_at`] would find it (one lock for them all).
fn views_current_into(records: &[[u32; 3]], out: &mut Vec<bool>) {
    out.clear();
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    out.extend(records.iter().map(|&[tag, i, generation]| {
        tag == VIEW_TAG && views.list.get(i as usize).is_some_and(|(_, current)| *current == generation)
    }));
}

/// The view recorded at `handle`, if one is (and its resource is alive),
/// pinned until the returned value is dropped.
///
/// A slot holding a *null resource view* (an SRV/UAV that names no resource)
/// has no live view: it reads as [`None`] here, exactly like a slot never
/// written, so a descriptor-table run ends at it instead of misclassifying it
/// as a buffer or a texture. The record itself is kept for the host view heap,
/// which reads [`view_at`] directly and still makes the null view of the
/// title's kind.
#[cfg(any(windows, test))]
pub(crate) fn view(handle: u64) -> Option<ViewPin> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()?;
    view.names_a_resource().then_some(view)
}

/// The guest range a live constant-buffer view record names.
///
/// A descriptor-table slot or a root CBV may hold one of this backend's own
/// [`VIEW_TAG`] records instead of a console descriptor. The record is a
/// *reference*, not the constant block it names: binding the record's own
/// storage makes a shader read `[tag, index, generation]` (and the slot's
/// trailing bytes) as constants. Every binding path that is handed a guest
/// descriptor handle resolves it here before treating the address as buffer
/// storage.
///
/// Returns `None` when `handle` holds no current record or the record names
/// something other than a constant buffer. A stale record is not a constant
/// view: the caller keeps its own classification instead of inventing one.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn constant_view(handle: u64) -> Option<(u64, u32)> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    let (view, current) = views.list.get(i as usize)?;
    if *current != generation {
        return None;
    }
    match view {
        View::Constant(address, size) => Some((*address, *size)),
        _ => None,
    }
}

/// Writes a constant-buffer view registry record at `handle`.
///
/// The live producer writes this from `CreateConstantBufferView`. Host-side
/// tests and the binding proofs use it to build a real record without a guest
/// device, so the resolver they exercise is the one the live path uses.
#[cfg(any(test, target_os = "macos"))]
#[doc(hidden)]
pub fn write_constant_view(handle: u64, address: u64, size: u32) {
    record(handle, View::Constant(address, size));
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
///
/// A null `desc` writes a null CBV (`Constant(0, 0)`), matching D3D12's
/// `CreateConstantBufferView` with a null description. Leaving the slot
/// untouched would keep a stale view active.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if handle == 0 {
        note_view_failure(call_names::CREATE_CONSTANT_BUFFER_VIEW, handle, std::ptr::null());
    }
    let view = match words(desc) {
        Some([lo, hi, size, _]) => {
            let address = u64::from(lo) | u64::from(hi) << 32;
            View::Constant(address, size)
        }
        None => View::Constant(0, 0),
    };
    record(handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    if handle == 0 {
        note_view_failure(call_names::CREATE_SHADER_RESOURCE_VIEW, handle, resource);
    }
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    if handle == 0 {
        note_view_failure(call_names::CREATE_UNORDERED_ACCESS_VIEW, handle, resource);
    }
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if resource.is_null() || desc.is_null() || handle == 0 {
        note_view_failure(
            call_names::CREATE_SHADER_RESOURCE_VIEW,
            handle,
            std::ptr::null(),
        );
    }
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if resource.is_null() || desc.is_null() || handle == 0 {
        note_view_failure(
            call_names::CREATE_UNORDERED_ACCESS_VIEW,
            handle,
            std::ptr::null(),
        );
    }
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        #[cfg(any(windows, test, target_os = "macos"))]
        telemetry::note_call_failure(
            call_names::COPY_DESCRIPTORS_SIMPLE,
            E_INVALIDARG,
            [u64::from(kind), u64::from(count), 0],
        );
        return;
    };
    let len = u64::from(count) * step;
    if dst == 0 || src == 0 {
        #[cfg(any(windows, test, target_os = "macos"))]
        telemetry::note_call_failure(
            call_names::COPY_DESCRIPTORS_SIMPLE,
            crate::object::S_OK,
            [dst, src, u64::from(count)],
        );
    }
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    this: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let mut facts = HeapFacts::default();
    let result = create_heap_impl(this, desc_ptr, iid, out, &mut facts);
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        // SAFETY: read only to name the failing arguments; null is tolerated.
        let (kind, count, flags) = unsafe { desc_ptr.as_ref() }
            .map(|desc| {
                (
                    u64::from(desc.kind),
                    u64::from(desc.count),
                    u64::from(desc.flags),
                )
            })
            .unwrap_or((0, 0, 0));
        telemetry::note_call_result(
            call_names::CREATE_DESCRIPTOR_HEAP,
            result,
            [kind, count, flags],
        );
        if result == crate::object::S_OK && out.is_null() {
            telemetry::note_call_failure(
                call_names::CREATE_DESCRIPTOR_HEAP,
                result,
                [kind, count, flags],
            );
        }
    }
    // One line per guest query. The engine's own helpers pass a null device,
    // so a heap made for the runtime is not reported as a title query.
    if !this.is_null() {
        // SAFETY: read only for the numeric description; null is tolerated.
        let (kind, count, flags) = unsafe { desc_ptr.as_ref() }
            .map(|desc| {
                (
                    u64::from(desc.kind),
                    u64::from(desc.count),
                    u64::from(desc.flags),
                )
            })
            .unwrap_or((0, 0, 0));
        abi_trace::record(
            abi_trace::calls::CREATE_DESCRIPTOR_HEAP,
            &[
                kind,
                count,
                flags,
                u64::from(facts.start as u32),
                facts.start >> 32,
                facts.source,
            ],
        );
    }
    result
}

/// What one heap creation handed back, for the ABI trace: the first
/// descriptor and the backing class (`0` host, `1` title allocator, `2`
/// placement).
#[derive(Default)]
struct HeapFacts {
    start: u64,
    source: u64,
}

fn create_heap_impl(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
    facts: &mut HeapFacts,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    // D3D12's contract is at least one descriptor per heap: the host reference
    // returns E_INVALIDARG for zero, so the console path does too instead of
    // quietly allocating a one-slot heap.
    if desc.count == 0 {
        return E_INVALIDARG;
    }
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count)) else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    // The class the heap's memory comes from. On a failure this is the class
    // the path would have used, so the trace still names the branch.
    facts.source = if placed {
        2
    } else if crate::resource::allocator_installed() {
        1
    } else {
        0
    };
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::for_descriptors(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    facts.start = start;
    // The real backing: an installed allocator may refuse, in which case the
    // heap is on host memory after all.
    if memory.is_some() {
        facts.source = if placed {
            2
        } else if memory.as_ref().is_some_and(Memory::from_title_allocator) {
            1
        } else {
            0
        };
    }
    // One bounded line per heap: what it is and where its memory came from
    // (a placement's memory is the title's own; never its bytes).
    let source = if placed || memory.as_ref().is_some_and(Memory::from_title_allocator) {
        "title"
    } else {
        "host"
    };
    tracing::debug!(
        kind = desc.kind,
        count = desc.count,
        size,
        flags = format_args!("{:#x}", desc.flags),
        start = format_args!("{start:#x}"),
        allocator = source,
        "descriptor heap memory"
    );
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        native_snapshot: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    let at = std::ptr::from_ref::<Heap>(&heap) as usize;
    #[cfg(not(windows))]
    let _ = visible;
    let result = object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out);
    // C70: a title-placed heap's first descriptor is the address the title
    // gets as both its CPU and its GPU handle; the runtime's own memory is
    // recorded by `Memory`, so it is not recorded twice.
    if placed && result == crate::object::S_OK {
        crate::guest_va::record(
            crate::guest_va::Op::Map,
            start as usize,
            usize::try_from(size).unwrap_or(usize::MAX),
            crate::guest_va::PAGE_READWRITE,
            "gpu.heap.placed",
        );
        // C81: watch the 64 KiB tails of the placed heap whose last block a
        // title deferred-release record was found in.
        tail_watch::register_placed(start, size);
    }
    #[cfg(windows)]
    if visible && result == crate::object::S_OK {
        if placed && desc.kind == VIEWS_KIND {
            crate::port_descriptors::adopt(start, desc.count);
        }
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        register_heap(&mut heaps, (start, start + size), at);
    }
    result
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
fn start_checked(this: This, name: &'static str) -> u64 {
    let heap = heap(this);
    let start = heap.start;
    #[cfg(any(windows, test, target_os = "macos"))]
    if start == 0 {
        telemetry::note_call_failure(name, crate::object::S_OK, [0, 0, 0]);
    }
    #[cfg(not(any(windows, test, target_os = "macos")))]
    let _ = name;
    // A heap whose memory exists always has a real start: a lost address is
    // repaired from the memory itself (and recorded above).
    let start = match heap.memory.as_ref().map(Memory::address) {
        Some(address) if start == 0 => address,
        _ => start,
    };
    // One line per guest query: the handle's two 32-bit halves and the kind.
    abi_trace::record(
        name,
        &[
            u64::from(start as u32),
            start >> 32,
            u64::from(heap.desc.kind),
        ],
    );
    start
}

extern "system" fn cpu_start(this: This) -> u64 {
    start_checked(
        this,
        abi_trace::calls::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
    )
}

extern "system" fn gpu_start(this: This) -> u64 {
    start_checked(
        this,
        abi_trace::calls::GET_GPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
    )
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = cpu_start as *const (); // 0x48 CPU
    f[10] = gpu_start as *const (); // 0x50 GPU
    Table(f)
};

/// The byte offset of a buffer view's first element inside its resource, and
/// the byte length it covers: `FirstElement * element` and
/// `NumElements * element`, both checked.
///
/// A translated shader indexes the *view's* records from its first element, so
/// a host binding that carries the resource's base and full length instead
/// makes every record read land `FirstElement` elements early. `buffer_range`
/// (reference path) and the native table conversion both use this rule.
pub(crate) fn element_span(
    first_element: u64,
    num_elements: u64,
    element: u64,
) -> Option<(u64, u64)> {
    let offset = first_element.checked_mul(element)?;
    let len = num_elements.checked_mul(element)?;
    Some((offset, len))
}

/// `D3D12_SRV_DIMENSION_BUFFER`.
const SRV_DIMENSION_BUFFER: u32 = 1;
/// `D3D12_BUFFER_SRV_FLAG_RAW`.
const BUFFER_SRV_FLAG_RAW: u32 = 1;

/// One buffer view as the translated-table path decodes it: its element
/// width, the span its `NumElements` declares, and the *reachable* span of the
/// resource from its first element.
///
/// A structured-buffer view may declare fewer elements than the shader indexes:
/// the console reads the underlying resource past `NumElements`, and the host's
/// translated table carries only the declared span when it copies
/// `NumElements * element`. The reachable span keeps the view's own
/// `FirstElement` offset but extends to the resource's real end, never past it
/// and never to a guessed constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) struct BufferSpan {
    /// The PC format the view names (`pc_format` applied).
    pub format: u32,
    /// `FirstElement` from the descriptor (64-bit union member).
    pub first_element: u64,
    /// `NumElements` from the descriptor.
    pub num_elements: u64,
    /// Bytes per element: `StructureByteStride`, 4 for a raw view, else the
    /// format's element size.
    pub element: u64,
    /// Byte offset of `FirstElement` inside the resource.
    pub offset: u64,
    /// The byte length the translated table should carry: the resource from
    /// `offset` to its end, never shorter than the declared span.
    pub len: u64,
    /// `NumElements * element`: the span the view itself declares.
    pub declared_len: u64,
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
impl BufferSpan {
    /// Whether the reachable span is wider than the view's declared span.
    pub fn widened(&self) -> bool {
        self.len > self.declared_len
    }
}

/// Decodes the ten `D3D12_SHADER_RESOURCE_VIEW_DESC` words a buffer SRV names,
/// with the resource's byte length, and returns the span a translated table
/// must carry for it. `None` for a non-buffer view, an unknown element width,
/// or a view whose first element starts past the resource.
///
/// The words are the title's own layout: `Format`, `ViewDimension`,
/// `FirstElement` (64-bit, words 2 and 3), `NumElements` (word 4),
/// `StructureByteStride` (word 5), `Flags` (word 6). `NumElements` is word 4,
/// not the high half of `FirstElement`; this decode pins that.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn translated_buffer_span(words: &[u32; 10], resource_len: u64) -> Option<BufferSpan> {
    let format = crate::resource::pc_format(words[0]);
    if words[1] != SRV_DIMENSION_BUFFER {
        return None;
    }
    let first_element = u64::from(words[2]) | (u64::from(words[3]) << 32);
    let num_elements = u64::from(words[4]);
    let structure_byte_stride = words[5];
    let raw = words[6] & BUFFER_SRV_FLAG_RAW != 0;
    let element = if structure_byte_stride > 0 {
        u64::from(structure_byte_stride)
    } else if raw {
        4
    } else {
        crate::resource::element(format)?.0
    };
    let (offset, declared_len) = element_span(first_element, num_elements, element)?;
    // Keep the declared span when the resource cannot reach further (a shorter
    // resource is the resolver's to refuse by name, never shrunk here).
    let len = resource_len.saturating_sub(offset).max(declared_len);
    Some(BufferSpan {
        format,
        first_element,
        num_elements,
        element,
        offset,
        len,
        declared_len,
    })
}

/// Translated descriptor-table buffer entries whose reach extended past the
/// view's declared element count (diagnostics; monotonic).
static TRANSLATED_REACH_WIDENED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts one translated-table buffer span when it reaches past the declared
/// count. The widening is named by [`translated_buffer_span`] and is never
/// silent: this counter is what a boot reads back.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn note_translated_buffer_span(span: &BufferSpan) {
    if span.widened() {
        TRANSLATED_REACH_WIDENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Widened translated-table spans seen so far.
#[cfg(any(test, windows))]
pub(crate) fn translated_reach_widened() -> u64 {
    TRANSLATED_REACH_WIDENED.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) mod tests {
    /// Work to run while `make_read` makes the textures of a read slot (the
    /// slot), outside the heaps' lock.
    pub(crate) static WHILE_MAKING: std::sync::Mutex<Option<(u32, Work)>> = std::sync::Mutex::new(None);

    /// The work [`WHILE_MAKING`] runs.
    pub(crate) type Work = Box<dyn FnOnce() + Send>;

    pub(crate) fn while_making(slots: &[u32]) {
        let mut hook = WHILE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
        if hook.as_ref().is_some_and(|(slot, _)| slots.contains(slot))
            && let Some((_, work)) = hook.take()
        {
            drop(hook);
            work();
        }
    }

    use super::*;
    use crate::object::{S_OK, slot};
    use std::alloc::Layout;
    use std::ffi::c_void;

    /// A buffer view's own range starts at its first element: a descriptor
    /// with `FirstElement = 1` on a 64-byte record buffer names bytes
    /// `64..128`, not the resource's `0..64`. The native table path must carry
    /// this offset (the live text path's glyph-record view does), so the rule
    /// is pinned here independently of any host object.
    #[test]
    fn a_buffer_view_starts_at_its_first_element() {
        assert_eq!(super::element_span(0, 1, 64), Some((0, 64)));
        assert_eq!(super::element_span(1, 1, 64), Some((64, 64)));
        assert_eq!(super::element_span(3, 5, 16), Some((48, 80)));
        // A span that overflows is refused, never wrapped.
        assert_eq!(
            super::element_span(u64::MAX, 2, 64),
            None
        );
    }

    /// The ten words of a structured-buffer SRV: `Format`, `ViewDimension`,
    /// `FirstElement` (64-bit), `NumElements`, `StructureByteStride`, `Flags`,
    /// then the union's unused tail.
    fn structured_buffer_words(
        format: u32,
        first_element: u64,
        num_elements: u32,
        stride: u32,
        flags: u32,
    ) -> [u32; 10] {
        [
            format,
            1,
            first_element as u32,
            (first_element >> 32) as u32,
            num_elements,
            stride,
            flags,
            0,
            0,
            0,
        ]
    }

    /// The live text table's measured shape: a structured buffer of 64-byte
    /// records that declares two records (`len=0x80` in the live audit) while
    /// its selector indexes up to record 255. The translated table must reach
    /// the whole resource, not stop at the declared 128 bytes. The first two
    /// records start `[0x3f800000, 0, 0, 0]` (`1.0`), which is why an audit
    /// bounded to the view cannot see the records the shader actually reads.
    #[test]
    fn a_translated_buffer_view_reaches_its_resource_past_its_declared_count() {
        let words = structured_buffer_words(0, 0, 2, 64, 0);
        let span = super::translated_buffer_span(&words, 16 * 1024)
            .expect("a structured buffer view decodes");
        // The decoder's own output for the ten words above.
        assert_eq!(span.format, 0);
        assert_eq!(span.first_element, 0);
        assert_eq!(span.num_elements, 2);
        assert_eq!(span.element, 64);
        // The view itself declares only 128 bytes ...
        assert_eq!(span.declared_len, 128);
        // ... but its resource reaches the selector-implied 256 records.
        assert_eq!((span.offset, span.len), (0, 16 * 1024));
        assert!(span.widened());
    }

    /// `NumElements` is word 4; it is not the high half of the 64-bit
    /// `FirstElement`. A title writing `FirstElement = 0x1_0000_0000` with two
    /// elements must decode two elements, not one.
    #[test]
    fn num_elements_is_word_four_not_the_first_element_high_half() {
        let words = structured_buffer_words(0, 0x1_0000_0000, 2, 64, 0);
        let span = super::translated_buffer_span(&words, 256)
            .expect("a structured buffer view decodes");
        assert_eq!(span.first_element, 0x1_0000_0000);
        assert_eq!(span.num_elements, 2);
        assert_eq!(span.element, 64);
    }

    /// The reach keeps the view's `FirstElement` offset. A view of two
    /// 64-byte records starting at element 3 names bytes `192..320`, and its
    /// resource reaches from 192 to the resource's end.
    #[test]
    fn the_reachable_span_keeps_the_views_first_element() {
        let words = structured_buffer_words(0, 3, 2, 64, 0);
        let span = super::translated_buffer_span(&words, 16 * 1024)
            .expect("a structured buffer view decodes");
        assert_eq!((span.offset, span.declared_len), (192, 128));
        assert_eq!((span.offset, span.len), (192, 16 * 1024 - 192));
        assert!(span.widened());
    }

    /// A resource that ends at the declared span is not widened: the fix
    /// never invents a longer range than the resource covers.
    #[test]
    fn a_resource_as_short_as_the_declared_span_is_not_widened() {
        let words = structured_buffer_words(0, 0, 2, 64, 0);
        let span = super::translated_buffer_span(&words, 128)
            .expect("a structured buffer view decodes");
        assert_eq!((span.offset, span.len), (0, 128));
        assert!(!span.widened());
        // And a resource shorter than the view keeps the declared span; the
        // resolver names the shortfall rather than a guessed longer range.
        let short = super::translated_buffer_span(&words, 64)
            .expect("a structured buffer view decodes");
        assert_eq!(short.len, 128);
        assert!(!short.widened());
    }

    /// Only a buffer view decodes; a texture SRV has no byte span here, and an
    /// unknown element width is refused rather than guessed.
    #[test]
    fn a_texture_or_untyped_view_has_no_translated_buffer_span() {
        let mut texture = structured_buffer_words(0, 0, 2, 64, 0);
        texture[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
        assert_eq!(super::translated_buffer_span(&texture, 16 * 1024), None);
        // Typed view with an unknown format and no stride: no element width.
        let untyped = structured_buffer_words(0xffff, 0, 2, 0, 0);
        assert_eq!(super::translated_buffer_span(&untyped, 16 * 1024), None);
    }

    /// The counter names a widening exactly when the reach is wider than the
    /// declared span.
    #[test]
    fn the_widening_counter_names_each_widened_span() {
        let before = super::translated_reach_widened();
        let words = structured_buffer_words(0, 0, 2, 64, 0);
        let widened = super::translated_buffer_span(&words, 16 * 1024).unwrap();
        super::note_translated_buffer_span(&widened);
        assert_eq!(super::translated_reach_widened(), before + 1);
        let exact = super::translated_buffer_span(&words, 128).unwrap();
        super::note_translated_buffer_span(&exact);
        assert_eq!(super::translated_reach_widened(), before + 1);
    }

    /// The view record a slot holds, *without* [`view`]'s null-descriptor
    /// filter: what the host view heap reads through [`view_at`].
    fn recorded(handle: u64) -> Option<ViewPin> {
        if handle == 0 {
            return None;
        }
        // SAFETY: the handle is a descriptor slot in the test's slot array.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten()
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    /// A released view heap takes its title memory page table with it, also
    /// when no heap is made at its address afterwards (else the table, its
    /// 16.8 MiB mapping and the copies it names live on).
    #[cfg(windows)]
    #[test]
    fn a_released_view_heap_drops_its_page_table() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 1000,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let key = h as usize;
        assert!(heap(h).host().is_some(), "a host heap");
        let list = host.new_list().unwrap();
        assert!(crate::memory::bind(&list, key).is_some(), "a page table");
        assert!(crate::memory::has_table(key));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
        assert!(!crate::memory::has_table(key), "released with its heap");
    }

    #[test]
    fn registering_a_heap_retires_overlapping_ranges_but_keeps_adjacent_ones() {
        let mut heaps = vec![(10, 20, 1), (20, 30, 2), (30, 40, 3), (40, 50, 4)];
        register_heap(&mut heaps, (15, 35), 5);
        assert_eq!(heaps, [(40, 50, 4), (15, 35, 5)]);
        register_heap(&mut heaps, (35, 40), 6);
        assert_eq!(heaps, [(40, 50, 4), (15, 35, 5), (35, 40, 6)]);
    }

    #[test]
    fn lookup_is_half_open_and_refuses_ambiguous_ranges() {
        let heaps = [(10, 20, 1), (20, 30, 2)];
        assert_eq!(heap_at(&heaps, 10), Some(1));
        assert_eq!(heap_at(&heaps, 19), Some(1));
        assert_eq!(heap_at(&heaps, 20), Some(2));
        assert_eq!(heap_at(&heaps, 30), None);
        assert_eq!(heap_at(&[(10, 30, 1), (20, 40, 2)], 25), None);
    }

    #[test]
    fn unregistering_a_retired_heap_keeps_its_replacement() {
        let mut heaps = vec![(10, 20, 1)];
        register_heap(&mut heaps, (10, 20), 2);
        unregister_heap(&mut heaps, 1);
        assert_eq!(heaps, [(10, 20, 2)]);
    }

    #[cfg(windows)]
    struct HeapOwner(This);

    #[cfg(windows)]
    impl Drop for HeapOwner {
        fn drop(&mut self) {
            if !self.0.is_null() {
                slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
            }
        }
    }

    #[cfg(windows)]
    fn owner(desc: HeapDesc, placement: Placement) -> HeapOwner {
        let mut this = std::ptr::null();
        assert_eq!(create(desc, placement, &mut this), S_OK);
        HeapOwner(this)
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// ADR-064: a heap reads back the raw descriptor words the title (or this
    /// backend) wrote at a stride-aligned handle, and refuses an unaligned or
    /// out-of-range handle instead of reading past the heap.
    #[test]
    fn a_heap_reads_raw_descriptor_words_at_aligned_handles_only() {
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 3,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let start = heap(h).start;
        assert_eq!(heap(h).descriptor_stride(), Some(32));
        assert_eq!(heap(h).descriptor_count(), 3);
        // A 2D image descriptor's TYPE bits, written where the title would.
        let words = [0x1234u32, 9 << 28, 0, 9 << 28, 0, 0, 0, 0];
        // SAFETY: slot 1 is inside the three-slot heap's memory.
        unsafe { ((start + 32) as *mut [u32; 8]).write_unaligned(words) };
        assert_eq!(heap(h).read_descriptor(start + 32), Some(words));
        assert_eq!(
            heap(h).read_descriptor(start + 8),
            None,
            "an unaligned handle is refused"
        );
        assert_eq!(
            heap(h).read_descriptor(start + 3 * 32),
            None,
            "a handle past the heap is refused"
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
    }

    /// The host reference refuses a heap of zero descriptors with
    /// `E_INVALIDARG`; the console path used to make a one-slot heap instead.
    #[test]
    fn a_zero_count_heap_is_refused_like_the_host_reference() {
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 0,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), E_INVALIDARG);
        assert!(h.is_null(), "no heap is handed out");
    }

    /// One bounded row per guest query, in the documented order:
    /// `[kind, count, flags, start_lo, start_hi, source]` for the heap and
    /// `[start_lo, start_hi, kind]` for each handle query. The guest passes
    /// the device; the engine's own helpers pass null and are not traced.
    #[test]
    fn the_heap_queries_record_one_row_each() {
        let _serial = abi_trace::test_serial();
        let device = crate::device::device();
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 4,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        abi_trace::begin_test_trace();
        let mut h = std::ptr::null();
        assert_eq!(
            create_heap(device, &Extended(desc, none).0, &HEAP_IIDS[0], &mut h),
            S_OK
        );
        let start = heap(h).start;
        assert_eq!(increment_size(device, 0), 32);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), start);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), start);
        let lines = abi_trace::end_test_trace();
        let (lo, hi) = (u64::from(start as u32), start >> 32);
        for expected in [
            format!("abi_trace call=CreateDescriptorHeap values=[0, 4, 1, {lo}, {hi}, 0]"),
            format!(
                "abi_trace call=GetCPUDescriptorHandleForHeapStart values=[{lo}, {hi}, 0]"
            ),
            format!(
                "abi_trace call=GetGPUDescriptorHandleForHeapStart values=[{lo}, {hi}, 0]"
            ),
            "abi_trace call=GetDescriptorHandleIncrementSize values=[0, 32]".to_string(),
        ] {
            assert!(
                lines.iter().any(|line| line == &expected),
                "missing {expected:?} in {lines:?}"
            );
        }
        for name in [
            "CreateDescriptorHeap",
            "GetCPUDescriptorHandleForHeapStart",
            "GetGPUDescriptorHandleForHeapStart",
            "GetDescriptorHandleIncrementSize",
        ] {
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| line.contains(&format!("call={name} ")))
                    .count(),
                1,
                "one row for {name}: {lines:?}"
            );
        }
        release(h);
    }

    /// A heap placed in title memory says so (`source` = 2), which is the
    /// class the title's allocator check needs to see.
    #[test]
    fn a_placed_heap_records_the_placement_source() {
        let _serial = abi_trace::test_serial();
        let mut memory = vec![0u8; 4 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 4,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address,
            size: 4 * 32,
        };
        abi_trace::begin_test_trace();
        let mut h = std::ptr::null();
        assert_eq!(
            create_heap(
                crate::device::device(),
                &Extended(desc, placement).0,
                &HEAP_IIDS[0],
                &mut h
            ),
            S_OK
        );
        let lines = abi_trace::end_test_trace();
        let (lo, hi) = (u64::from(address as u32), address >> 32);
        let expected =
            format!("abi_trace call=CreateDescriptorHeap values=[0, 4, 1, {lo}, {hi}, 2]");
        assert!(lines.iter().any(|line| line == &expected), "{lines:?}");
        release(h);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0).as_deref(), Some(&View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        // A null descriptor names no live view, so a table run ends there;
        // the record is still kept for the host view heap.
        assert!(view(s1).is_none(), "a null SRV names no live view");
        assert_eq!(recorded(s1).as_deref(), Some(&View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2).as_deref(), view(s0).as_deref());
        assert_eq!(view(s3).as_deref(), view(s1).as_deref());
        assert!(view(at(0) + 8).is_none());
        heap[0] = 0;
    }

    /// An object of ours that frees itself at its last release, as a
    /// resource does: its views go stale first (`forget`), and `FREED` notes
    /// its address.
    static FREED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

    fn freed(address: usize) -> bool {
        FREED.lock().unwrap().contains(&address)
    }

    extern "system" fn release_resource_like(this: This) -> u32 {
        if crate::object::refs(this) == 1 {
            forget(this as usize);
            FREED.lock().unwrap().push(this as usize);
        }
        crate::object::release_boxed::<crate::object::Object>(this)
    }

    /// A null CBV description overwrites the slot (D3D12 null CBV), so a
    /// later read does not see the previous view.
    #[test]
    fn null_cbv_clears_a_stale_view() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let a = slots.as_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], a);
        assert_eq!(view(a).as_deref(), Some(&View::Constant(0x1_0000_1000, 256)));
        create_cbv(null, std::ptr::null(), a);
        // A null CBV is still a view of its own kind (it names a range, not a
        // resource); only SRV/UAV null resource views read as no live view.
        assert_eq!(view(a).as_deref(), Some(&View::Constant(0, 0)));
        create_srv(null, null, std::ptr::null(), a);
        assert!(view(a).is_none(), "a null SRV names no live view");
        assert_eq!(recorded(a).as_deref(), Some(&View::Shader(0, None)));
        create_cbv(null, std::ptr::null(), a);
        assert_eq!(view(a).as_deref(), Some(&View::Constant(0, 0)));
    }

    /// A null texture SRV, a null buffer SRV and a null UAV all name no
    /// resource: table enumeration must see no live view for them, while the
    /// host heap still gets their recorded shape.
    #[test]
    fn every_null_resource_view_reads_as_no_live_view() {
        let null = std::ptr::null();
        let slots = [0u64; 4 * 4];
        let at = |i: usize| slots.as_ptr() as u64 + 32 * i as u64;
        let texture = [0u32, 3, 0, 0, 0, 1, 0, 0, 0, 0];
        let buffer = [0u32, 1, 0, 0, 64, 0, 0, 0, 0, 0];
        // Resource null, view description naming a 2D texture.
        create_srv(null, null, &raw const texture, at(0));
        assert!(view(at(0)).is_none());
        assert_eq!(
            recorded(at(0)).as_deref(),
            Some(&View::Shader(0, Some(texture)))
        );
        // Resource null, view description naming a buffer.
        create_srv(null, null, &raw const buffer, at(1));
        assert!(view(at(1)).is_none());
        // Resource null UAV with a null counter: still no UAV to bind.
        create_uav(null, null, null, &raw const buffer, at(2));
        assert!(view(at(2)).is_none());
        // A null SRV with no description: the all-zero-descriptor shape.
        create_srv(null, null, std::ptr::null(), at(3));
        assert!(view(at(3)).is_none());
        assert_eq!(recorded(at(3)).as_deref(), Some(&View::Shader(0, None)));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = crate::object::test_object(release_resource_like);
        let address = resource as usize;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a).as_deref(), Some(&View::Shader(address, None)));
        // The last release frees the object, and its views go stale.
        assert_eq!(crate::object::release_ref(resource), 0);
        assert!(view(a).is_none(), "stale after release");
        let again = crate::object::test_object(release_resource_like);
        create_srv(null, again, std::ptr::null(), b);
        assert_eq!(
            view(b).as_deref(),
            Some(&View::Shader(again as usize, None))
        );
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old[1..], new[1..], "a new entry or generation");
        assert_eq!(crate::object::release_ref(again), 0);
    }

    /// A final release with the view pinned does not wait: the title's call
    /// returns at once, the resource is kept alive, and the last pin's drop
    /// does the freeing (which makes the views stale then).
    #[test]
    fn a_pinned_resource_is_freed_by_the_last_pin() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let at = slots.as_ptr() as u64;
        let resource = crate::object::test_object(release_resource_like);
        let address = resource as usize;
        FREED.lock().unwrap().retain(|&a| a != address);
        create_srv(null, resource, std::ptr::null(), at);
        let first = view(at).expect("a current view");
        let second = view(at).expect("the same current view again");

        // The title releases its last reference with both pins held; the
        // call returns while the object is held by them.
        assert_eq!(crate::object::release_ref(resource), 2);
        assert!(!freed(address));
        assert!(view(at).is_some(), "the entry stays current while pinned");
        drop(first);
        assert!(!freed(address));
        drop(second);
        assert!(freed(address), "the last pin freed it");
        assert!(view(at).is_none(), "stale after the last pin");
    }

    /// A record the title copies into its shader-visible heap as bytes (no
    /// call) is made on the host at the next sync, and only then.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        let memory = crate::watch::tests::pool(1);
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            // Our record, written where no heap sees it, then copied in.
            let mut elsewhere = [0u64; 2];
            let at = elsewhere.as_mut_ptr() as u64;
            create_sampler(std::ptr::null(), &[21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0], at);
            let slot = memory as u64 + 5 * 16;
            // SAFETY: 16 bytes of each, ours; the heap's page is guarded
            // (our handler opens it).
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, slot as *mut u8, 16) };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5), "made at the sync");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// A placed heap reused at the same address replaces the stale range;
    /// descriptor writes go only to the new heap.
    #[cfg(windows)]
    #[test]
    fn overlapping_placed_heaps_mirror_into_the_replacement() {
        let mut memory = vec![0u8; 2 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let placement = Placement {
            address,
            size: 2 * 32,
        };
        let old = owner(desc, placement);
        let new = owner(desc, placement);
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                heaps
                    .iter()
                    .filter(|&&(start, end, _)| (start..end).contains(&address))
                    .count(),
                1
            );
            assert_eq!(heap_at(&heaps, address), Some(new.0 as usize));
        }

        create_cbv(std::ptr::null(), &[0x1000, 1, 256, 0], address);
        assert!(heap(old.0).pending.lock().unwrap().is_empty());
        assert_eq!(heap(new.0).pending.lock().unwrap().as_slice(), [0]);

        drop(old);
        create_cbv(std::ptr::null(), &[0x2000, 1, 256, 0], address + 32);
        assert_eq!(heap(new.0).pending.lock().unwrap().as_slice(), [0, 1]);
    }

    /// A creation that does not hand out a heap must not retire an existing
    /// registration for the same memory.
    #[cfg(windows)]
    #[test]
    fn failed_overlapping_creation_keeps_the_existing_heap() {
        let mut memory = vec![0u8; 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 1,
            flags: SHADER_VISIBLE,
            nodes: 0,
        };
        let placement = Placement { address, size: 32 };
        let existing = owner(desc, placement);
        let extended = Extended(desc, placement);
        let bad_iid = [0xff; 16];
        let mut out = std::ptr::null();
        assert_ne!(
            create_heap(std::ptr::null(), &extended.0, &bad_iid, &mut out),
            S_OK
        );
        assert!(out.is_null());
        assert_eq!(
            create_heap(
                std::ptr::null(),
                &extended.0,
                &HEAP_IIDS[0],
                std::ptr::null_mut()
            ),
            crate::object::S_FALSE
        );
        {
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(heap_at(&heaps, address), Some(existing.0 as usize));
        }
        create_cbv(std::ptr::null(), &[0x3000, 1, 256, 0], address);
        assert_eq!(heap(existing.0).pending.lock().unwrap().as_slice(), [0]);
    }

    /// Grand Theft Auto VI places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement { address, size: 64 * 32 };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Remove the placed heap from the registry before its memory can
        // be reused by another heap.
        release(h);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        release(h);

        #[cfg(windows)]
        {
            // Reuse the address without relying on the allocator to give it
            // to another test. The descriptor write must reach the new heap.
            assert_eq!(create(desc, placement, &mut h), S_OK);
            create_srv(std::ptr::null(), std::ptr::null(), std::ptr::null(), address);
            let reused = heap(h);
            let queued = reused.pending.lock().unwrap().as_slice() == [0];
            release(h);
            assert!(queued, "the descriptor write reached the heap at the reused address");
        }
    }

    /// A test allocator: records what it hands out, zeroes it, and frees it
    /// with the same layout. Descriptor heaps only, single-threaded tests.
    #[derive(Clone, Copy)]
    struct Allocation {
        ptr: usize,
        layout: Layout,
        size: usize,
        attributes: u64,
    }

    static HEAP_ALLOCATIONS: std::sync::Mutex<Vec<Allocation>> = std::sync::Mutex::new(Vec::new());
    static HEAP_FREES: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());

    extern "system" fn test_alloc(size: usize, attributes: u64) -> *mut c_void {
        let align = 1usize << ((attributes >> 24) & 0x1f).max(4);
        let Ok(layout) = Layout::from_size_align(size.max(1), align) else {
            return std::ptr::null_mut();
        };
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return ptr.cast();
        }
        HEAP_ALLOCATIONS.lock().unwrap().push(Allocation {
            ptr: ptr as usize,
            layout,
            size,
            attributes,
        });
        ptr.cast()
    }

    extern "system" fn test_free(ptr: *mut c_void, attributes: u64) {
        HEAP_FREES.lock().unwrap().push((ptr as usize, attributes));
        let record = {
            let mut records = HEAP_ALLOCATIONS.lock().unwrap();
            records
                .iter()
                .position(|record| record.ptr == ptr as usize)
                .map(|i| records.swap_remove(i))
        };
        if let Some(record) = record {
            // SAFETY: allocated by `test_alloc` with this layout.
            unsafe { std::alloc::dealloc(record.ptr as *mut u8, record.layout) };
        }
    }

    /// Refuses every allocation (returns null).
    extern "system" fn refusing_alloc(_: usize, _: u64) -> *mut c_void {
        std::ptr::null_mut()
    }

    /// Installs a test allocator (or forces the host path) for one test.
    struct AllocatorGuard;

    impl AllocatorGuard {
        fn install(
            alloc: crate::resource::AllocRoutine,
            free: crate::resource::FreeRoutine,
        ) -> Self {
            HEAP_ALLOCATIONS.lock().unwrap().clear();
            HEAP_FREES.lock().unwrap().clear();
            crate::resource::set_allocator_for_test(Some((alloc, free)));
            Self
        }

        fn fake() -> Self {
            Self::install(test_alloc, test_free)
        }

        fn refusing() -> Self {
            Self::install(refusing_alloc, test_free)
        }

        fn host() -> Self {
            HEAP_ALLOCATIONS.lock().unwrap().clear();
            HEAP_FREES.lock().unwrap().clear();
            crate::resource::set_allocator_for_test(None);
            Self
        }
    }

    impl Drop for AllocatorGuard {
        fn drop(&mut self) {
            crate::resource::clear_allocator_for_test();
        }
    }

    fn heap_allocations() -> Vec<Allocation> {
        HEAP_ALLOCATIONS.lock().unwrap().clone()
    }

    fn heap_frees() -> Vec<(usize, u64)> {
        HEAP_FREES.lock().unwrap().clone()
    }

    fn unplaced() -> Placement {
        Placement {
            address: 0,
            size: 0,
        }
    }

    /// A non-placed heap of 3,128 CBV_SRV_UAV descriptors is allocated
    /// through the title's allocator, and starts (and frees) exactly there.
    #[test]
    fn descriptor_heap_memory_comes_from_the_title_allocator() {
        let _allocator = AllocatorGuard::fake();
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 3128,
            flags: 0,
            nodes: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, unplaced(), &mut h), S_OK);
        let start = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        let gpu = slot::<extern "system" fn(This) -> u64>(h, 0x50)(h);
        let allocated = heap_allocations();
        assert_eq!(allocated.len(), 1, "one allocation for the heap");
        assert_eq!(allocated[0].size, 3128 * 32);
        assert_eq!(
            (allocated[0].attributes >> 24) & 0x1f,
            6,
            "the heap's own alignment, 64"
        );
        assert_eq!(allocated[0].attributes >> 29, 3, "cacheable, CPU-visible");
        assert_eq!(start, allocated[0].ptr as u64);
        assert_eq!(gpu, start);
        assert_ne!(start, 0);
        release(h);
        assert_eq!(
            heap_frees(),
            [(allocated[0].ptr, allocated[0].attributes)],
            "freed once, through the same allocator"
        );
        assert!(heap_allocations().is_empty(), "the allocation went back");
    }

    /// Without an installed allocator the host path is unchanged: non-zero,
    /// 64-byte-aligned memory freed on Drop, and no failure recorded.
    #[test]
    fn descriptor_heaps_use_host_memory_without_an_allocator() {
        let _allocator = AllocatorGuard::host();
        let telemetry = crate::native_metal::telemetry::global();
        telemetry.reset_call_failures();
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 4,
            flags: 0,
            nodes: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, unplaced(), &mut h), S_OK);
        let start = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_ne!(start, 0, "a live heap has a real start");
        assert_eq!(start % 64, 0, "the heap's alignment");
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), start);
        assert_eq!(
            telemetry.call_failure_count(),
            0,
            "a live heap's handles must not record a zero start"
        );
        assert!(heap_allocations().is_empty());
        release(h);
        assert!(
            heap_frees().is_empty(),
            "host memory does not go to the title's free"
        );
    }

    /// A title allocator that refuses an allocation leaves the host path:
    /// the heap still exists with a real start.
    #[test]
    fn a_refusing_title_allocator_falls_back_to_host_memory() {
        let _allocator = AllocatorGuard::refusing();
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 4,
            flags: 0,
            nodes: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, unplaced(), &mut h), S_OK);
        let start = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_ne!(start, 0);
        assert!(heap_allocations().is_empty());
        release(h);
        assert!(heap_frees().is_empty());
    }

    /// A placed heap keeps using the title's own memory and never allocates.
    #[test]
    fn placed_descriptor_heaps_never_allocate() {
        let _allocator = AllocatorGuard::fake();
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: 0,
            nodes: 0,
        };
        let placement = Placement {
            address,
            size: 64 * 32,
        };
        let mut h = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        assert!(
            heap_allocations().is_empty(),
            "the title's memory is used as is"
        );
        release(h);
        assert!(heap_frees().is_empty());
    }

    /// 64 live heaps get distinct starts, each inside its own allocation,
    /// and every allocation is freed exactly once.
    #[test]
    fn repeated_descriptor_heaps_stay_inside_their_own_allocations() {
        let _allocator = AllocatorGuard::fake();
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 16,
            flags: 0,
            nodes: 0,
        };
        let mut heaps = Vec::new();
        for _ in 0..64 {
            let mut h = std::ptr::null();
            assert_eq!(create(desc, unplaced(), &mut h), S_OK);
            heaps.push(h);
        }
        let allocated = heap_allocations();
        assert_eq!(allocated.len(), 64, "one allocation per heap");
        let mut starts = Vec::new();
        for &h in &heaps {
            let start = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
            assert_ne!(start, 0);
            let inside = allocated.iter().any(|allocation| {
                let first = allocation.ptr as u64;
                (first..first + allocation.size as u64).contains(&start)
            });
            assert!(inside, "start {start:#x} lies in one of the allocations");
            starts.push(start);
        }
        let distinct = {
            let mut sorted = starts.clone();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len()
        };
        assert_eq!(distinct, 64, "no two live heaps alias");
        for h in heaps {
            release(h);
        }
        assert_eq!(heap_frees().len(), 64, "each allocation freed once");
        assert!(heap_allocations().is_empty());
        let mut freed: Vec<usize> = heap_frees().iter().map(|&(ptr, _)| ptr).collect();
        freed.sort_unstable();
        let mut allocated_ptrs: Vec<usize> = allocated.iter().map(|a| a.ptr).collect();
        allocated_ptrs.sort_unstable();
        assert_eq!(freed, allocated_ptrs, "every allocation went back");
    }

    /// ADR-054: creating an RTV/DSV is the earliest point a `flags == 0`
    /// texture is known to be an attachment. The eager registration uses the
    /// view's own usage code, and a depth view never registers as colour first.
    #[test]
    fn a_created_view_registers_its_texture_with_the_view_usage() {
        use crate::resource::{
            ATTACHMENT_USAGE_COLOR, ATTACHMENT_USAGE_DEPTH, test_texture_at_address,
            test_texture_desc,
        };
        use std::cell::RefCell;

        let colour = test_texture_at_address(test_texture_desc(64, 64, 28, 0), 0x2_E2A6_1000);
        let depth = test_texture_at_address(test_texture_desc(64, 64, 55, 0), 0x2_E2A6_2000);
        let sent: RefCell<Vec<(u64, u8, u8)>> = RefCell::new(Vec::new());

        assert!(register_view_attachment(
            colour,
            ATTACHMENT_USAGE_COLOR,
            |_| false,
            |request| {
                sent.borrow_mut()
                    .push((request.handle, request.usage, request.format));
                Ok((true, None))
            },
        ));
        assert!(register_view_attachment(
            depth,
            ATTACHMENT_USAGE_DEPTH,
            |_| false,
            |request| {
                sent.borrow_mut()
                    .push((request.handle, request.usage, request.format));
                Ok((true, None))
            },
        ));
        assert_eq!(
            sent.borrow().as_slice(),
            [
                (0x2_E2A6_1000, ATTACHMENT_USAGE_COLOR, 0),
                (0x2_E2A6_2000, ATTACHMENT_USAGE_DEPTH, 54),
            ],
            "each view registers exactly its own attachment usage"
        );
    }

    /// View creation has no D3D12 failure contract: a host refusal is counted
    /// and named, and the eager path still answers `false` so the lazy bind
    /// path refuses the pass.
    #[test]
    fn a_refused_eager_registration_does_not_fail_the_view() {
        use crate::resource::{test_texture_at_address, test_texture_desc};

        let resource = test_texture_at_address(test_texture_desc(64, 64, 28, 0), 0x2_E2A6_3000);
        let before = crate::resource::texture_registration_refusals();
        let registered = register_view_attachment(
            resource,
            crate::resource::ATTACHMENT_USAGE_COLOR,
            |_| false,
            |_| Ok((false, Some("texture was not registered with render_target usage".to_string()))),
        );
        assert!(!registered, "the view exists but the texture is unregistered");
        assert!(
            crate::resource::texture_registration_refusals() > before,
            "the refusal is counted"
        );
    }

    /// A DSV record is a depth record, never a colour record that is then
    /// relabelled: `create_dsv` writes one record with the depth tag.
    #[test]
    fn a_depth_view_record_is_not_a_colour_view_record() {
        use crate::resource::{test_texture_at_address, test_texture_desc};

        let resource = test_texture_at_address(test_texture_desc(64, 64, 55, 0), 0x2_E2A6_4000);
        let mut slot = [0u8; 112];
        let handle = slot.as_mut_ptr() as u64;
        create_dsv(std::ptr::null(), resource, std::ptr::null(), handle);
        assert!(dsv_record(handle).is_some(), "the depth view is recorded");
        assert!(rtv_record(handle).is_none(), "it is not a colour view");

        let mut rtv_slot = [0u8; 112];
        let rtv_handle = rtv_slot.as_mut_ptr() as u64;
        create_rtv(std::ptr::null(), resource, std::ptr::null(), rtv_handle);
        assert!(rtv_record(rtv_handle).is_some(), "the colour view is recorded");
        assert!(dsv_record(rtv_handle).is_none());
    }
}


#[cfg(test)]
#[test]
fn attachment_views_decode_mips_and_array_slices_from_their_own_union() {
    let subresource = |tag, desc| RtvRecord {
        tag,
        described: 1,
        resource: std::ptr::null_mut(),
        desc,
    }
    .attachment_subresource();
    assert_eq!(subresource(RTV_TAG, [0, 5, 2, 3, 1, 0]), Some((2, 3)));
    assert_eq!(subresource(DSV_TAG, [0, 4, 1, 2, 3, 1]), Some((2, 3)));
    assert_eq!(subresource(DSV_TAG, [0, 3, 1, 2, 0, 0]), Some((2, 0)));
    assert_eq!(subresource(RTV_TAG, [0, 7, 3, 1, 0, 0]), Some((0, 3)));
    assert_eq!(subresource(DSV_TAG, [0, 6, 1, 3, 1, 0]), Some((0, 3)));
    assert_eq!(subresource(DSV_TAG, [0, 3, 0, u32::MAX, 0, 0]), None);
}
