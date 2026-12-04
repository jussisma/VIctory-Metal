//! Cycle 84: the opt-in GPU-write overlap watch names a GPU destination that
//! covers a live placed-heap page trailer.
//!
//! The CPU `PAGE_READONLY` trap (Cycle 82) cannot see a GPU store. This watch
//! (`VICTORY_GPU_WRITE_WATCH=1`) compares every recorded GPU write destination
//! against the tail registry the tail watch already owns, reports one line per
//! `(operation, destination page)`, and refuses a write whose destination
//! covers a placed descriptor-heap trailer (the frame-arena aliasing shape the
//! live frame-arena fault shows).
//!
//! Run one process at a time (the registry is process-global):
//!
//! ```text
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c84_gpu_write_overlap -- --test-threads=1
//! ```

use std::alloc::{Layout, alloc_zeroed, dealloc};

use victory_gpu::descriptor::tail_watch::{self, BLOCK, TAIL};

/// A zeroed buffer whose first byte is 64 KiB-aligned.
struct Block {
    ptr: *mut u8,
    layout: Layout,
}

impl Block {
    fn new(blocks: u64) -> Self {
        let layout = Layout::from_size_align((blocks * BLOCK) as usize, BLOCK as usize)
            .expect("a block layout");
        // SAFETY: the layout has a nonzero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "a 64 KiB-aligned buffer");
        Self { ptr, layout }
    }

    fn base(&self) -> u64 {
        self.ptr as u64
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// The registry is process-global; serialise and reset it per test.
fn armed(on: bool) -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|error| error.into_inner());
    tail_watch::gpu_force(on);
    tail_watch::reset();
    assert_eq!(tail_watch::gpu_watch_enabled(), on);
    guard
}

/// (a) A write ending exactly at the trailer's first byte touches no trailer
/// byte and is not reported.
#[test]
fn a_write_ending_at_the_trailer_boundary_is_not_reported() {
    let _serial = armed(true);
    let memory = Block::new(2);
    let base = memory.base();
    tail_watch::register_placed(base, 2 * BLOCK);

    // The whole data area of block 0, ending at `base + BLOCK - TAIL`.
    assert_eq!(
        tail_watch::note_gpu_write("CopyBufferRegion", base, BLOCK - TAIL),
        0,
        "the trailer's first byte is not written"
    );
    tail_watch::poll(1);
    assert!(
        tail_watch::last_gpu_report().is_none(),
        "a boundary-exact write is not an overlap"
    );
}

/// (b) A write over the last 0x18 bytes is reported with the exact
/// destination, length, tail and page.
#[test]
fn a_write_over_the_last_bytes_is_reported_with_exact_ranges() {
    let _serial = armed(true);
    let memory = Block::new(1);
    let base = memory.base();
    tail_watch::register_placed(base, BLOCK);
    let tail = base + BLOCK - TAIL;
    let at = tail - 4;
    let len = TAIL + 8;

    assert_eq!(
        tail_watch::note_gpu_write("CopyBufferRegion", at, len),
        1,
        "one destination page overlaps its tail"
    );
    tail_watch::poll(42);
    let line = tail_watch::last_gpu_report().expect("a GPU overlap line");
    assert!(line.contains("op=CopyBufferRegion"), "{line}");
    assert!(line.contains(&format!("at={at:#x}")), "{line}");
    assert!(line.contains(&format!("len={len:#x}")), "{line}");
    assert!(line.contains(&format!("tail={tail:#x}")), "{line}");
    assert!(line.contains("page=0"), "{line}");
    assert!(line.contains("seq=42"), "{line}");
    assert_eq!(tail_watch::gpu_summary().0, 1);

    // Once per (operation, destination page): no second line.
    assert_eq!(tail_watch::note_gpu_write("CopyBufferRegion", at, len), 0);
    tail_watch::poll(43);
    assert_eq!(tail_watch::gpu_summary().0, 1, "deduplicated");
}

/// (c) A write in one page is not attributed to another page's trailer.
#[test]
fn a_write_in_another_page_is_not_reported() {
    let _serial = armed(true);
    let memory = Block::new(2);
    let base = memory.base();
    tail_watch::register_placed(base, 2 * BLOCK);

    // Well inside block 0's data, far from both trailers.
    assert_eq!(tail_watch::note_gpu_write("CopyBufferRegion", base + 8, 8), 0);

    let tail = base + 2 * BLOCK - TAIL;
    assert_eq!(tail_watch::note_gpu_write("CopyBufferRegion", tail, TAIL), 1);
    tail_watch::poll(1);
    let line = tail_watch::last_gpu_report().expect("a GPU overlap line");
    assert!(line.contains(&format!("tail={tail:#x}")), "{line}");
    assert!(line.contains("page=1"), "the second block: {line}");
}

/// (d) The disarmed path records nothing, reports nothing and refuses nothing.
#[test]
fn a_disarmed_watch_stays_silent() {
    let _serial = armed(false);
    let memory = Block::new(1);
    let base = memory.base();
    tail_watch::register_placed(base, BLOCK);
    let tail = base + BLOCK - TAIL;

    assert_eq!(
        tail_watch::note_gpu_write("CopyBufferRegion", tail, TAIL),
        0
    );
    assert_eq!(
        tail_watch::gpu_write_guard("CopyBufferRegion", tail, TAIL),
        None
    );
    tail_watch::poll(1);
    assert!(tail_watch::last_gpu_report().is_none());
    assert_eq!(tail_watch::gpu_summary(), (0, 0, 0));
}

/// (e) The fix: a destination that covers a placed-heap trailer is refused,
/// while the same operation wholly before it (and in an unplaced range) is
/// allowed.
#[test]
fn the_fix_refuses_a_write_over_a_placed_page_trailer() {
    let _serial = armed(true);
    let memory = Block::new(2);
    let base = memory.base();
    tail_watch::register_placed(base, 2 * BLOCK);
    let tail = base + BLOCK - TAIL;

    // A 16-byte destination straddling the trailer is refused by the guard.
    assert_eq!(
        tail_watch::gpu_write_guard("CopyBufferRegion", tail - 8, 16),
        Some(tail),
        "the defective write is rejected"
    );
    // The whole data area before it is allowed.
    assert_eq!(
        tail_watch::gpu_write_guard("CopyBufferRegion", base, BLOCK - TAIL),
        None
    );
    // A range outside every placed tail is allowed.
    let other = Block::new(1);
    assert_eq!(
        tail_watch::gpu_write_guard("CopyBufferRegion", other.base(), 16),
        None
    );
}

/// The copy path's own arithmetic feeds the guard the same destination: a
/// `CopyBufferRegion` at `BLOCK - TAIL - 8` for 16 bytes is the defective
/// shape, and the completion poll completes its line.
#[test]
fn the_copy_path_arithmetic_names_the_overlapping_subrange() {
    let _serial = armed(true);
    let memory = Block::new(1);
    let base = memory.base();
    tail_watch::register_placed(base, BLOCK);
    let tail = base + BLOCK - TAIL;

    let (address, len) =
        victory_gpu::native_metal::queue::buffer_region(base, BLOCK, BLOCK - TAIL - 8, 16)
            .expect("the copy subrange is inside the buffer");
    assert_eq!(address, tail - 8);
    assert_eq!(
        tail_watch::gpu_write_guard("CopyBufferRegion", address, len),
        Some(tail)
    );
    assert_eq!(
        tail_watch::note_gpu_write("CopyBufferRegion", address, len),
        1
    );
    tail_watch::poll(9);
    let line = tail_watch::last_gpu_report().expect("a GPU overlap line");
    assert!(line.contains("seq=9"), "{line}");
    assert!(line.contains(&format!("tail={tail:#x}")), "{line}");
}

/// (g) Cycle 84 `c84-armed1`: 96 conservative render-target hits on secondary
/// resource tails exhausted the shared report budget by frame 914. A later
/// placed-heap hit must still be reported, with `primary=1`, because only a
/// placed-heap overlap can explain the frame-arena trailer fault.
#[test]
fn secondary_hits_cannot_exhaust_the_placed_heap_report_budget() {
    let _serial = armed(true);
    let blocks = tail_watch::MAX_GPU_REPORTS as u64 + 8;
    let resource = Block::new(blocks);
    tail_watch::register_resource(resource.base(), blocks * BLOCK);
    // One whole-allocation render-target write overlaps every block's tail.
    let noted =
        tail_watch::note_gpu_write("OMSetRenderTargets.color", resource.base(), blocks * BLOCK);
    assert_eq!(noted, blocks, "one pending hit per secondary block");
    tail_watch::poll(1);
    let (reports, _, refused) = tail_watch::gpu_summary();
    assert_eq!(reports, tail_watch::MAX_GPU_REPORTS as u64, "secondary budget spent");
    assert_eq!(refused, 8, "the surplus secondary hits are dropped");
    let last = tail_watch::last_gpu_report().expect("secondary lines printed");
    assert!(last.contains("primary=0"), "{last}");

    let heap = Block::new(2);
    tail_watch::register_placed(heap.base(), 2 * BLOCK);
    let tail = heap.base() + BLOCK - TAIL;
    assert_eq!(tail_watch::note_gpu_write("CopyBufferRegion", tail, 8), 1);
    tail_watch::poll(2);
    let line = tail_watch::last_gpu_report().expect("the placed-heap hit is reported");
    assert!(line.contains("op=CopyBufferRegion"), "{line}");
    assert!(line.contains(&format!("tail={tail:#x}")), "{line}");
    assert!(line.contains("primary=1"), "{line}");
    let (reports, _, _) = tail_watch::gpu_summary();
    assert_eq!(reports, tail_watch::MAX_GPU_REPORTS as u64 + 1);
}

#[test]
fn the_uav_guard_blocks_a_primary_overlap_and_keeps_a_boundary_exact_bind() {
    use victory_gpu::native_metal::bindings::guard_uav_range;

    let _serial = armed(true);
    let memory = Block::new(1);
    let base = memory.base();
    let tail = base + BLOCK - TAIL;
    tail_watch::register_placed(base, BLOCK);

    assert!(guard_uav_range("UAV.descriptor", tail - 4, 4).is_ok());
    assert!(guard_uav_range("UAV.descriptor", tail - 4, 5).is_err());
    assert!(guard_uav_range("UAV.root.compute", tail, 1).is_err());
    assert!(guard_uav_range("UAV.root.graphics", tail, 1).is_err());
    tail_watch::poll(42);
    assert_eq!(tail_watch::gpu_summary().0, 3);
}

#[test]
fn a_translated_uav_refusal_retires_earlier_table_pins() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use victory_gpu::native_metal::bindings::{
        DescriptorEntry, GuestBinding, GuestRange, GuestRangeResolver, ResolveError,
        descriptor_table_typed, retire_all,
    };
    use victory_metal::wire_v3::DescriptorKind;

    #[derive(Default)]
    struct Share {
        pins: AtomicUsize,
    }

    impl GuestRangeResolver for Share {
        fn resolve(&self, _address: u64, _len: u64) -> Result<GuestRange, ResolveError> {
            Ok(GuestRange {
                allocation_id: 1,
                generation: 1,
                byte_offset: 0,
                size: BLOCK,
            })
        }

        fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
            Ok(self.pins.fetch_add(1, Ordering::Relaxed) as u64 + 1)
        }

        fn retire(&self, token: u64) -> Result<(), ResolveError> {
            assert_eq!(self.pins.fetch_sub(1, Ordering::Relaxed) as u64, token);
            Ok(())
        }
    }

    let _serial = armed(true);
    let memory = Block::new(1);
    let base = memory.base();
    tail_watch::register_placed(base, BLOCK);
    let tail = base + BLOCK - TAIL;
    let share = Share::default();
    let first = DescriptorEntry::Buffer(GuestBinding {
        address: tail - 4,
        len: 4,
    });
    let overlap = DescriptorEntry::Buffer(GuestBinding {
        address: tail - 4,
        len: 5,
    });
    let bind = |kind, entries: &[DescriptorEntry]| {
        descriptor_table_typed(&share, base, 0, 0, kind, entries)
    };
    let exact = bind(DescriptorKind::Uav, &[first]).expect("the range ends before the trailer");
    assert_eq!(exact.entry.bindings[0].as_buffer().unwrap().length, 4);
    retire_all(&share, &exact.tokens);
    for entries in [&[overlap][..], &[first, overlap][..]] {
        assert_eq!(
            bind(DescriptorKind::Uav, entries),
            Err(ResolveError::Invalid(
                "a UAV overlaps a placed-heap page trailer"
            )),
        );
        assert_eq!(share.pins.load(Ordering::Relaxed), 0);
    }
    let srv = bind(DescriptorKind::Srv, &[overlap]).expect("read-only ranges may overlap");
    retire_all(&share, &srv.tokens);
    assert_eq!(share.pins.load(Ordering::Relaxed), 0);
}
