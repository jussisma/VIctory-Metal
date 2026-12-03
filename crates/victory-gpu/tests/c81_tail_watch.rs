//! Cycle 81: the tail watch names a host write into the last `0x18` bytes of
//! a 64 KiB block in a placed guest range, and reports a title change with no
//! host site.
//!
//! The fault at `+0x4e9b54a` follows a garbage `next` read from a title record
//! that sits at `0x...ffe8` inside a placed heap's 64 KiB block. The watch is
//! opt-in (`VICTORY_METAL_TAIL_WATCH`); this target is the portable proof that
//! it records the site and the before/after bytes on the first overlap.
//!
//! Run one process at a time (the watch is process-global):
//!
//! ```text
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c81_tail_watch -- --test-threads=1 --nocapture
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
        let layout = Layout::from_size_align(
            (blocks * BLOCK) as usize,
            BLOCK as usize,
        )
        .expect("a block layout");
        // SAFETY: the layout has a nonzero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "a 64 KiB-aligned buffer");
        Self { ptr, layout }
    }

    fn base(&self) -> u64 {
        self.ptr as u64
    }

    /// The byte offset of block `index`'s tail inside the buffer.
    fn tail(&self, index: u64) -> usize {
        ((index + 1) * BLOCK - TAIL) as usize
    }

    fn write(&mut self, at: usize, bytes: &[u8]) {
        // SAFETY: `at + bytes.len()` is inside the allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(at), bytes.len());
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// The watch must be armed before the first registration. The tests are also
/// serialised because the watch is process-global and reads live buffers.
fn arm() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|error| error.into_inner());
    // SAFETY: this test binary runs one test at a time; the value is set
    // before any watch call in this process.
    unsafe { std::env::set_var(tail_watch::ARM_ENV, "1") };
    tail_watch::reset();
    assert!(tail_watch::enabled(), "the trace is armed for this test");
    guard
}

#[test]
fn tail_watch_names_a_host_write_into_a_live_block_tail() {
    let _serial = arm();
    let before = tail_watch::summary();

    let mut memory = Block::new(2);
    let base = memory.base();
    tail_watch::register_placed(base, 2 * BLOCK);

    // A linked title record at the second block's tail: next points into the
    // buffer, object is a nonzero guest pointer.
    let tail = memory.tail(1);
    memory.write(tail, &base.to_le_bytes());
    memory.write(tail + 8, &0x1_0000_0000u64.to_le_bytes());
    // Let the watch accept the title's record birth, so the host store is a
    // corruption of a live record.
    tail_watch::poll(1);
    assert!(tail_watch::summary().3 >= before.3 + 2, "two block tails watched");

    // A host copy of eight bytes over the record's first word: two packed
    // 32-bit halves, the corruption class the fault shows.
    let corrupt = 0x8e77_0000_662bu64.to_le_bytes();
    memory.write(tail, &corrupt);
    tail_watch::note_write("c81.test.copy", base + tail as u64, 8);

    let after = tail_watch::summary();
    assert!(after.1 > before.1, "the overlap is reported");
    let report = tail_watch::last_report().expect("a report line");
    assert!(
        report.contains("site=c81.test.copy"),
        "the writer is named: {report}"
    );
    assert!(
        report.contains(&format!("at={:#x}", base + tail as u64)),
        "the tail address is named: {report}"
    );
    assert!(
        report.contains("before=") && report.contains("after="),
        "the before/after bytes are recorded: {report}"
    );

    // A second store to the same tail is not reported twice.
    let reported = tail_watch::summary().1;
    tail_watch::note_write("c81.test.copy", base + tail as u64, 8);
    assert_eq!(tail_watch::summary().1, reported, "one report per tail");
}

#[test]
fn tail_watch_reports_a_title_change_with_no_host_site() {
    let _serial = arm();
    let before = tail_watch::summary();

    let mut memory = Block::new(1);
    let base = memory.base();
    tail_watch::register_placed(base, BLOCK);
    let tail = memory.tail(0);

    // The title's own record birth: a plausible linked node.
    memory.write(tail, &base.to_le_bytes());
    memory.write(tail + 8, &0x1_0000_0000u64.to_le_bytes());
    tail_watch::poll(1);
    assert_eq!(
        tail_watch::summary().2,
        before.2 + 1,
        "the birth is accepted, not reported"
    );

    // The title overwrites its own `next` with two packed 32-bit halves.
    memory.write(tail, &0xe19a_0000_9e9cu64.to_le_bytes());
    tail_watch::poll(2);
    assert!(tail_watch::summary().1 > before.1, "the corruption is reported");
    let report = tail_watch::last_report().expect("a report line");
    assert!(
        report.contains("site=title"),
        "a change with no host site is the title: {report}"
    );
}
