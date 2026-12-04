//! Live title-memory page table on the native Metal host (ADR-055).
//!
//! The guest sends its VA → (allocation, offset) map as
//! [`crate::title_map`] chunks; [`crate::ipc_host`] resolves each allocation id
//! to the live [`crate::abi::VmBufferId`] and hands the transport
//! [`TitleRange`]s. This module keeps that map and builds, from the already
//! registered share-file buffers, the dword table [`crate::macos::pagetable`]
//! documents:
//!
//! * one MTLBuffer per share allocation is named by a heap pair (raw SRV, raw
//!   UAV) in the converter's resource descriptor heap argument buffer at
//!   Metal `buffer(0)`;
//! * the page table's `t0` names each 64 KiB page's heap pair and the title
//!   address its allocation starts at;
//! * index 0/1 of the heap is the null pair, pointing at a zero-filled buffer,
//!   so a page no range names reads 0 and a write there is discarded.
//!
//! A new mapping generation, or a changed range set, drops the built table so
//! the next submission rebuilds it. Nothing here copies resource data: the
//! table and heap argument buffer hold device addresses only.
//!
//! The write bitmap `u0` is allocated zeroed and bound beside the table. Its
//! set bits name pages shaders wrote; the copy-back that consumes them is a
//! later step, so the bitmap is not yet cleared or read back here.

use std::collections::HashMap;
use std::sync::Arc;

use crate::abi::VmBufferId;
use crate::macos::device::RegisteredBuffer;
use crate::macos::objc::{self, Id, ObjcObject};
use crate::macos::pagetable::{self, Target};
use crate::transport::MetalError;

/// Guest range the IPC host resolved to a live Metal buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitleRange {
    /// First guest address of the range; 64 KiB aligned.
    pub guest_address: u64,
    /// Registered share allocation holding the page.
    pub buffer: VmBufferId,
    /// First byte of the range in the share file; 64 KiB aligned.
    pub byte_offset: u64,
    /// Range length; a non-zero multiple of 64 KiB.
    pub length: u64,
}

/// A null descriptor can receive any 32-bit byte offset. Leave room for
/// a wide load or store starting at the end of that offset range.
const NULL_BYTES: usize = (1 << 32) + crate::title_map::PAGE_BYTES as usize;

/// Built table, heap and null buffers, plus the map they were built from.
pub(crate) struct TitleMemory {
    generation: u32,
    ranges: Vec<TitleRange>,
    built: Option<Built>,
    empty: Option<Built>,
    null: Option<Arc<NullBuffers>>,
    /// Accepted map applications that changed the range set (ADR-058).
    updates: u64,
    /// Built tables dropped because the map or an allocation changed.
    invalidations: u64,
    /// Flushes that bound a live table.
    bindings: u64,
    /// Flushes that needed a table and could not build one (an allocation
    /// missing or a range outside its buffer), so the zero fallback stayed.
    misses: u64,
    /// Pages in the table most recently built; 0 when nothing is built.
    pages: u64,
    /// Heap pairs the built table names (one per referenced allocation window).
    heap_pairs: u64,
}

/// Exact live-title-memory counters for one device (ADR-058).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stats {
    /// Map applications that changed the range set.
    pub updates: u64,
    /// Pages in the table most recently built (a gauge).
    pub pages: u64,
    /// Built tables invalidated by a changed map or registration.
    pub invalidations: u64,
    /// Flushes that bound a live table.
    pub bindings: u64,
    /// Flushes that needed a table and could not build one.
    pub misses: u64,
    /// Ranges the installed map names.
    pub ranges: u64,
    /// Heap pairs the built table names.
    pub heap_pairs: u64,
}

struct NullBuffers {
    read: ObjcObject,
    write: ObjcObject,
}

struct Built {
    table: ObjcObject,
    bitmap: ObjcObject,
    heap: ObjcObject,
    null: Arc<NullBuffers>,
    /// Buffers named by this immutable page table and heap pair array.
    allocations: Vec<ObjcObject>,
    table_bytes: u64,
    bitmap_bytes: u64,
    heap_bytes: u64,
    /// Pages the built table names explicitly (ADR-058 gauge).
    pages: u64,
    /// Heap pairs the built table names.
    heap_pairs: u64,
}

/// One submission's title-memory bindings: raw handles plus byte sizes.
pub(crate) struct Binding {
    pub table: Id,
    pub bitmap: Id,
    pub heap: Id,
    pub table_bytes: u64,
    pub bitmap_bytes: u64,
    pub heap_bytes: u64,
    /// Every resource the argument buffers reference (table, bitmap, heap,
    /// null and the allocations), for `useResource:`/residency.
    pub resources: Vec<Id>,
    pub pages: u64,
    pub shares: usize,
    pub live: bool,
}

impl TitleMemory {
    /// A map with nothing bound.
    pub fn new() -> Self {
        Self {
            generation: 0,
            ranges: Vec::new(),
            built: None,
            empty: None,
            null: None,
            updates: 0,
            invalidations: 0,
            bindings: 0,
            misses: 0,
            pages: 0,
            heap_pairs: 0,
        }
    }

    /// Replaces the map when `generation` is newer; older generations are
    /// ignored and an identical one is idempotent.
    ///
    /// A map that arrives before its share allocations are registered is kept
    /// whole, never discarded: [`Self::binding`] resolves it lazily against the
    /// current registered buffers. A later identical application changes
    /// nothing and rebuilds nothing (ADR-058).
    pub fn set_map(&mut self, generation: u32, ranges: Vec<TitleRange>) {
        if generation < self.generation {
            return;
        }
        if generation == self.generation && ranges == self.ranges {
            return;
        }
        self.invalidate();
        self.generation = generation;
        self.ranges = ranges;
        self.updates = self.updates.saturating_add(1);
        crate::macos::memory_space_bind::note_map_application(self.ranges.len() as u64);
    }

    pub fn invalidate_buffer(&mut self, id: VmBufferId) {
        if self.ranges.iter().any(|range| range.buffer == id) {
            self.invalidate();
        }
    }

    fn invalidate(&mut self) {
        if self.built.take().is_some() {
            self.invalidations = self.invalidations.saturating_add(1);
            crate::macos::memory_space_bind::note_invalidation();
        }
        self.pages = 0;
        self.heap_pairs = 0;
    }

    /// Exact counters of this device's live map and built table.
    ///
    /// Used by the ADR-058 tests; a future device-state accessor publishes the
    /// same numbers without touching `DirectMetalTransport`.
    #[allow(dead_code)]
    pub fn stats(&self) -> Stats {
        Stats {
            updates: self.updates,
            pages: self.pages,
            invalidations: self.invalidations,
            bindings: self.bindings,
            misses: self.misses,
            ranges: self.ranges.len() as u64,
            heap_pairs: self.heap_pairs,
        }
    }

    /// Builds the table and heap if the map changed, or returns the built
    /// binding. `Ok(None)` when no map is installed or a named allocation is
    /// not registered yet; the caller then leaves the zero fallback in place.
    pub fn binding(
        &mut self,
        device: Id,
        buffers: &HashMap<u64, RegisteredBuffer>,
    ) -> Result<Option<Binding>, MetalError> {
        // Every call is one flush that wanted the page table; a request with no
        // installed map is counted apart from one that had a map and could not
        // build from it (ADR-058).
        crate::macos::memory_space_bind::note_table_request(!self.ranges.is_empty());
        if self.ranges.is_empty() {
            return Ok(None);
        }
        if self.built.is_none() {
            let resolved = resolve(&self.ranges, |id| {
                buffers.get(&id).map(|registered| {
                    let raw = registered.buffer.as_raw();
                    let metal_len = unsafe { objc::msg_send_usize_0(raw, objc::sel(c"length")) };
                    (registered.len.min(metal_len), raw)
                })
            })?;
            let built = match resolved {
                Some(resolved) => build(device, resolved, null_buffers(device, &mut self.null)?)?,
                None => None,
            };
            match built {
                Some(built) => {
                    self.pages = built.pages;
                    self.heap_pairs = built.heap_pairs;
                    self.built = Some(built);
                }
                None => {
                    // Every registered allocation was present last time, so a
                    // refused build means the map or a length changed under a
                    // live table: drop it and try again on the next flush.
                    self.misses = self.misses.saturating_add(1);
                    self.pages = 0;
                    self.heap_pairs = 0;
                    crate::macos::memory_space_bind::note_binding(
                        self.pages,
                        self.heap_pairs,
                        false,
                    );
                    return Ok(None);
                }
            }
        }
        self.bindings = self.bindings.saturating_add(1);
        crate::macos::memory_space_bind::note_binding(self.pages, self.heap_pairs, true);
        let built = self.built.as_ref().expect("built above");
        Ok(Some(built.binding(true)))
    }

    /// The shader walks a full level-1 index and null block even with no map.
    /// A zero root view sized to its 64-bit pointer cannot serve as that table.
    pub fn empty_binding(&mut self, device: Id) -> Result<Binding, MetalError> {
        if self.empty.is_none() {
            let empty = Resolved {
                windows: Vec::new(),
                targets: Vec::new(),
            };
            self.empty = build(device, empty, null_buffers(device, &mut self.null)?)?;
        }
        self.empty
            .as_ref()
            .map(|built| built.binding(false))
            .ok_or(MetalError::InvalidArg("invalid empty title-memory table"))
    }
}

impl Built {
    fn binding(&self, live: bool) -> Binding {
        let mut resources = vec![
            self.table.as_raw(),
            self.bitmap.as_raw(),
            self.heap.as_raw(),
            self.null.read.as_raw(),
            self.null.write.as_raw(),
        ];
        resources.extend(self.allocations.iter().map(ObjcObject::as_raw));
        Binding {
            table: self.table.as_raw(),
            bitmap: self.bitmap.as_raw(),
            heap: self.heap.as_raw(),
            table_bytes: self.table_bytes,
            bitmap_bytes: self.bitmap_bytes,
            heap_bytes: self.heap_bytes,
            resources,
            pages: self.pages,
            shares: self.allocations.len(),
            live,
        }
    }
}

impl Default for TitleMemory {
    fn default() -> Self {
        Self::new()
    }
}

/// The shader adds a 32-bit offset to the GPU address in each heap descriptor.
const WINDOW_BYTES: u64 = 1 << 32;

struct ShareWindow {
    raw: Id,
    start: u64,
    pair: u32,
}

/// A map resolved against the currently registered share allocations.
struct Resolved {
    windows: Vec<ShareWindow>,
    targets: Vec<Target>,
}

/// Resolves every range against the actual Metal buffer extent. Large buffers
/// use multiple heap pairs so a title page always has an exact 32-bit byte
/// offset relative to its descriptor. Pages in one 4 GiB window share a pair.
fn resolve(
    ranges: &[TitleRange],
    mut registered: impl FnMut(u64) -> Option<(usize, Id)>,
) -> Result<Option<Resolved>, MetalError> {
    let mut windows = Vec::new();
    let mut window_pairs = HashMap::new();
    let mut allocations = HashMap::new();
    let mut targets = Vec::with_capacity(ranges.len());
    for range in ranges {
        let (len, raw) = match allocations.entry(range.buffer.0) {
            std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let Some(buffer) = registered(range.buffer.0) else {
                    return Ok(None);
                };
                *entry.insert(buffer)
            }
        };
        let end = range
            .byte_offset
            .checked_add(range.length)
            .ok_or(MetalError::InvalidArg("title-memory range overflows"))?;
        let guest_end = range
            .guest_address
            .checked_add(range.length)
            .ok_or(MetalError::InvalidArg("title-memory address overflows"))?;
        let page = crate::title_map::PAGE_BYTES;
        if range.length == 0
            || !range.length.is_multiple_of(page)
            || !range.guest_address.is_multiple_of(page)
            || !range.byte_offset.is_multiple_of(page)
            || end > len as u64
        {
            return Ok(None);
        }
        let mut offset = range.byte_offset;
        let mut address = range.guest_address;
        while address < guest_end {
            let start = offset & !(WINDOW_BYTES - 1);
            let relative = offset - start;
            let length = (end - offset).min(WINDOW_BYTES - relative);
            let heap_pair = *window_pairs
                .entry((range.buffer.0, start))
                .or_insert_with(|| {
                    let pair = pagetable::FIRST_ALLOCATION_HEAP_INDEX + 2 * windows.len() as u32;
                    windows.push(ShareWindow { raw, start, pair });
                    pair
                });
            targets.push(Target {
                guest_address: address,
                length,
                heap_pair,
                start_low: address.wrapping_sub(relative) as u32,
            });
            offset += length;
            address += length;
        }
    }
    Ok(Some(Resolved { windows, targets }))
}

/// Builds a fresh table/bitmap/heap without rewriting any older snapshot.
fn build(
    device: Id,
    Resolved { windows, targets }: Resolved,
    null: &Arc<NullBuffers>,
) -> Result<Option<Built>, MetalError> {
    let heap_entries = pagetable::FIRST_ALLOCATION_HEAP_INDEX + 2 * windows.len() as u32;
    let mut heap = vec![0u8; pagetable::heap_bytes(heap_entries)];
    pagetable::write_heap_entry(&mut heap, 0, gpu_address(null.read.as_raw()));
    pagetable::write_heap_entry(&mut heap, 1, gpu_address(null.write.as_raw()));
    for window in &windows {
        let base = gpu_address(window.raw);
        let Some(address) = base.checked_add(window.start).filter(|_| base != 0) else {
            return Ok(None);
        };
        pagetable::write_heap_entry(&mut heap, window.pair, address);
        pagetable::write_heap_entry(&mut heap, window.pair + 1, address);
    }

    let table = match pagetable::build(&targets) {
        Ok(table) => table,
        // A map the page table cannot express is refused whole, never
        // truncated into guessed pages.
        Err(_) => return Ok(None),
    };
    let bitmap_bytes = write_bitmap_bytes();
    let bitmap = vec![0u8; bitmap_bytes];

    let table_buffer = create_buffer_with(device, &table.bytes)?;
    let bitmap_buffer = create_buffer_with(device, &bitmap)?;
    let heap_buffer = create_buffer_with(device, &heap)?;
    let mut allocations = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for raw in windows
        .iter()
        .map(|window| window.raw)
        .filter(|raw| seen.insert(*raw))
    {
        let Some(retained) = retain(raw) else {
            return Ok(None);
        };
        allocations.push(retained);
    }
    Ok(Some(Built {
        table: table_buffer,
        bitmap: bitmap_buffer,
        heap: heap_buffer,
        null: Arc::clone(null),
        table_bytes: table.bytes.len() as u64,
        bitmap_bytes: bitmap_bytes as u64,
        heap_bytes: heap.len() as u64,
        pages: table.pages,
        heap_pairs: windows.len() as u64,
        allocations,
    }))
}

/// Byte size of the write bitmap: one bit per level-2 entry across all blocks.
pub fn write_bitmap_bytes() -> usize {
    // (MAX_BLOCKS + 1 null block) * 4096 pages, 8 bits a byte, 256-aligned.
    (((pagetable::MAX_BLOCKS + 1) * pagetable::BLOCK_ENTRIES).div_ceil(8)).next_multiple_of(256)
}

/// Metal initializes new shared storage to zero. A CPU memset would fault in
/// every page of the two null allocations even when shaders never touch them.
fn zero_buffer(device: Id, len: usize) -> Result<ObjcObject, MetalError> {
    let raw = unsafe { objc::msg_send_new_buffer(device, len, 0) };
    ObjcObject::from_retained(raw).ok_or_else(|| {
        MetalError::InternalError(format!(
            "title-memory buffer allocation failed ({len} bytes)"
        ))
    })
}

fn null_buffers(
    device: Id,
    cache: &mut Option<Arc<NullBuffers>>,
) -> Result<&Arc<NullBuffers>, MetalError> {
    if cache.is_none() {
        let max_length = unsafe { objc::msg_send_usize_0(device, objc::sel(c"maxBufferLength")) };
        if max_length < NULL_BYTES {
            return Err(MetalError::InvalidArg(
                "device cannot represent a full title-memory null view",
            ));
        }
        // A store to a missing page must never pollute later missing reads.
        *cache = Some(Arc::new(NullBuffers {
            read: zero_buffer(device, NULL_BYTES)?,
            write: zero_buffer(device, NULL_BYTES)?,
        }));
    }
    Ok(cache.as_ref().expect("null buffers initialized"))
}

fn create_buffer_with(device: Id, bytes: &[u8]) -> Result<ObjcObject, MetalError> {
    let raw = zero_buffer(device, bytes.len())?;
    let contents = unsafe { objc::msg_send_ptr_0(raw.as_raw(), objc::sel(c"contents")) };
    if contents.is_null() {
        return Err(MetalError::InternalError(
            "title-memory buffer has no CPU-visible contents".to_string(),
        ));
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.cast::<u8>(), bytes.len());
    }
    Ok(raw)
}

fn gpu_address(buffer: Id) -> u64 {
    unsafe { objc::msg_send_u64_0(buffer, objc::sel(c"gpuAddress")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = crate::title_map::PAGE_BYTES;

    fn range(address: u64, allocation: u64, offset: u64, length: u64) -> TitleRange {
        TitleRange {
            guest_address: address,
            buffer: VmBufferId(allocation),
            byte_offset: offset,
            length,
        }
    }

    /// ADR-058: the map may arrive before the share allocations it names. The
    /// unresolved ranges keep the whole map pending; once the allocation
    /// registers, the same stored map resolves to its heap pair and target.
    #[test]
    fn a_map_applied_before_its_allocation_resolves_after_registration() {
        let ranges = [range(0x1_0000, 7, 0, PAGE)];
        let mut lengths: HashMap<u64, usize> = HashMap::new();
        let raw = 0x1000usize as Id;
        assert!(
            resolve(&ranges, |id| lengths.get(&id).map(|len| (*len, raw)))
                .expect("resolution")
                .is_none(),
            "an unregistered allocation keeps the map pending"
        );
        lengths.insert(7, 2 * PAGE as usize);
        let resolved = resolve(&ranges, |id| lengths.get(&id).map(|len| (*len, raw)))
            .expect("resolution")
            .expect("the map now resolves");
        assert_eq!(resolved.windows.len(), 1);
        assert_eq!(resolved.windows[0].raw, raw);
        assert_eq!(
            resolved.windows[0].pair,
            pagetable::FIRST_ALLOCATION_HEAP_INDEX
        );
        assert_eq!(resolved.targets.len(), 1);
        assert_eq!(resolved.targets[0].guest_address, 0x1_0000);
        assert_eq!(
            resolved.targets[0].heap_pair,
            pagetable::FIRST_ALLOCATION_HEAP_INDEX
        );
        assert_eq!(resolved.targets[0].start_low, 0x1_0000);
    }

    #[test]
    fn one_unregistered_allocation_refuses_the_whole_map() {
        let ranges = [range(0x1_0000, 1, 0, PAGE), range(0x2_0000, 2, 0, PAGE)];
        let raw = 0x1000usize as Id;
        let resolved =
            resolve(&ranges, |id| (id == 1).then_some((PAGE as usize, raw))).expect("resolution");
        assert!(resolved.is_none(), "no partial table is ever built");
    }

    #[test]
    fn an_out_of_range_offset_keeps_the_map_pending() {
        let ranges = [range(0x1_0000, 1, PAGE, 2 * PAGE)];
        let raw = 0x1000usize as Id;
        let resolved = resolve(&ranges, |_| Some((PAGE as usize, raw))).expect("resolution");
        assert!(resolved.is_none(), "a range past its buffer is not built");
    }

    #[test]
    fn splits_a_range_at_the_32_bit_offset_limit() {
        let start = WINDOW_BYTES - PAGE;
        let raw = 0x1000usize as Id;
        let ranges = [range(0x1_0000, 1, start, 2 * PAGE)];
        assert!(
            resolve(&ranges, |_| Some(((WINDOW_BYTES + PAGE - 1) as usize, raw)))
                .unwrap()
                .is_none()
        );
        let resolved = resolve(&ranges, |_| Some(((WINDOW_BYTES + PAGE) as usize, raw)))
            .unwrap()
            .unwrap();
        assert_eq!(resolved.windows.len(), 2);
        assert_eq!(resolved.windows[0].start, 0);
        assert_eq!(resolved.windows[1].start, WINDOW_BYTES);
        assert_eq!(resolved.targets[0].length, PAGE);
        assert_eq!(resolved.targets[1].length, PAGE);
        assert_eq!(resolved.targets[1].guest_address, 0x2_0000);
        assert_eq!(resolved.targets[1].start_low, 0x2_0000);
        assert_eq!(resolved.targets[1].heap_pair, resolved.windows[1].pair);
    }

    #[test]
    fn identical_map_applications_are_idempotent_and_counted() {
        let mut memory = TitleMemory::new();
        let ranges = vec![range(0x1_0000, 1, 0, PAGE)];
        memory.set_map(1, ranges.clone());
        assert_eq!(memory.stats().updates, 1);
        assert_eq!(memory.stats().ranges, 1);
        memory.set_map(1, ranges.clone());
        assert_eq!(
            memory.stats().updates,
            1,
            "an identical application is a no-op"
        );
        memory.set_map(2, ranges.clone());
        assert_eq!(
            memory.stats().updates,
            2,
            "a changed generation is an update"
        );
        memory.set_map(1, Vec::new());
        assert_eq!(memory.stats().updates, 2, "an older generation is ignored");
        assert_eq!(memory.stats().ranges, 1);
    }

    /// ADR-058: a flush that declares `MEMORY_SPACE` before the map arrives asks
    /// for a table; that request is counted apart from a refused build, so a
    /// boot can name the map path rather than the emit decision. An empty map
    /// returns before the device is touched, so this needs no GPU.
    #[test]
    fn a_binding_request_with_no_installed_map_is_counted_not_bound() {
        let before = crate::macos::memory_space_bind::telemetry();
        let mut memory = TitleMemory::new();
        let buffers = HashMap::new();
        assert!(
            memory
                .binding(std::ptr::null_mut(), &buffers)
                .expect("no map is not an error")
                .is_none(),
            "no map leaves the zero fallback"
        );
        let after = crate::macos::memory_space_bind::telemetry();
        assert_eq!(
            after.requests,
            before.requests + 1,
            "the flush asked for a table"
        );
        assert_eq!(after.no_map, before.no_map + 1, "and there was no map");
        assert_eq!(after.misses, before.misses, "no map is not a refused build");
        assert_eq!(after.bindings, before.bindings, "nothing was bound");
    }
}

fn retain(raw: Id) -> Option<ObjcObject> {
    if raw.is_null() {
        return None;
    }
    unsafe { ObjcObject::from_retained(objc::msg_send_id_0(raw, objc::sel(c"retain"))) }
}
