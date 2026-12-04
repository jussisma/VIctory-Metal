//! Cycle 82: the opt-in tail write trap names the instruction that writes a
//! live linked 64 KiB block tail in a placed `gpu.heap.placed` range.
//!
//! The trap (`VICTORY_TAIL_WRITE_TRAP=1`) is independent of the tail watch. It
//! arms a small FIFO of tails whose snapshot is a live linked node, guards
//! their 4 KiB pages, and records `(rip, accessed address, before, after,
//! thread, sequence)` for a write inside `[tail, tail + TAIL)`. The target is
//! the portable state machine: fault -> remember before -> store -> re-arm on
//! the single-step -> record after. The Windows handler that feeds it is
//! compiled by the guest all-targets check; these tests drive the same entry
//! points deterministically and prove the bounds and the false-hit filter.
//!
//! Run one process at a time (the trap is process-global):
//!
//! ```text
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c82_tail_write_trap -- --test-threads=1
//! ```

use std::alloc::{Layout, alloc_zeroed, dealloc};

use victory_gpu::descriptor::tail_watch::{
    self, BLOCK, MAX_ARMED, TAIL, TRAP_RING, TrapKind,
};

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

    /// The 24 bytes at `at`.
    fn read(&self, at: usize) -> [u8; TAIL as usize] {
        let mut bytes = [0u8; TAIL as usize];
        // SAFETY: `at + TAIL` is inside the allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(at), bytes.as_mut_ptr(), TAIL as usize)
        };
        bytes
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout in `new`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

/// The trap is process-global; serialise and reset it per test.
fn armed(on: bool) -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|error| error.into_inner());
    tail_watch::trap_force(on);
    tail_watch::trap_reset();
    assert_eq!(tail_watch::trap_enabled(), on);
    guard
}

fn record(memory: &mut Block, at: usize, next: u64, object: u64) {
    memory.write(at, &next.to_le_bytes());
    memory.write(at + 8, &object.to_le_bytes());
}

#[test]
fn a_disarmed_trap_arms_nothing_and_records_nothing() {
    let _serial = armed(false);
    let mut memory = Block::new(1);
    let tail = memory.tail(0);
    let base = memory.base();
    record(&mut memory, tail, base, 0x1_0000_0000);

    assert!(!tail_watch::trap_arm(memory.base() + tail as u64));
    assert_eq!(
        tail_watch::trap_write(0x401234, memory.base() + tail as u64, 8),
        TrapKind::Disabled
    );
    tail_watch::trap_finalize();
    assert_eq!(tail_watch::trap_ring_len(), 0);
    assert_eq!(tail_watch::trap_summary(), (0, 0, 0, 0, 0));
}

#[test]
fn a_write_inside_an_armed_tail_records_the_writing_rip_and_both_byte_views() {
    let _serial = armed(true);
    let mut memory = Block::new(1);
    let tail = memory.tail(0);
    let base = memory.base();
    record(&mut memory, tail, base, 0x1_0000_0000);
    let at = memory.base() + tail as u64;
    assert!(tail_watch::trap_arm(at), "the live node is armed");

    let before = memory.read(tail);
    // A caller's return address on the stack, captured with the fault.
    let stack = [0x401200u64];
    let rsp = stack.as_ptr() as u64;
    // The fault happens before the store: record the RIP, then store, then
    // the single-step completes the entry.
    assert_eq!(
        tail_watch::trap_write_frame(0x401234, at + 4, 8, rsp),
        TrapKind::Tail
    );
    let after_bytes = 0x0000_007e_ffff_007eu64.to_le_bytes();
    memory.write(tail + 4, &after_bytes);
    tail_watch::trap_finalize();

    let hits = tail_watch::trap_hits(at);
    assert_eq!(hits.len(), 1, "one recorded write");
    let hit = &hits[0];
    assert_eq!(hit.rip, 0x401234, "the writing instruction");
    assert_eq!(hit.caller, 0x401200, "a return address from the fault");
    assert_eq!(hit.address, at + 4, "the accessed address");
    assert_eq!(hit.before, before, "the tail before the store");
    assert_eq!(hit.after, memory.read(tail), "the tail after the store");
    assert_ne!(hit.before, hit.after, "the write changed the tail");
    let (hits_n, false_n, re_arms, dropped, armed_n) = tail_watch::trap_summary();
    assert_eq!((hits_n, false_n, re_arms, dropped, armed_n), (1, 0, 1, 0, 1));
}

#[test]
fn a_write_outside_the_tail_is_a_false_hit_and_never_a_tail_report() {
    let _serial = armed(true);
    let mut memory = Block::new(1);
    let tail = memory.tail(0);
    let base = memory.base();
    record(&mut memory, tail, base, 0x1_0000_0000);
    let at = memory.base() + tail as u64;
    assert!(tail_watch::trap_arm(at));

    // The same 4 KiB page, 0x100 bytes before the tail.
    let outside = at - 0x100;
    assert_eq!(
        tail_watch::trap_write(0x402000, outside, 8),
        TrapKind::Outside
    );
    memory.write(tail - 0x100, &0x1122_3344_5566_7788u64.to_le_bytes());
    tail_watch::trap_finalize();

    assert!(tail_watch::trap_hits(at).is_empty(), "no false tail report");
    let (hits_n, false_n, re_arms, _, armed_n) = tail_watch::trap_summary();
    assert_eq!((hits_n, false_n, re_arms, armed_n), (0, 1, 1, 1));
}

#[test]
fn the_ring_and_the_armed_set_stay_bounded_and_re_arm_once_per_write() {
    let _serial = armed(true);
    let mut memory = Block::new(2);
    let tail = memory.tail(0);
    let base = memory.base();
    record(&mut memory, tail, base, 0x1_0000_0000);
    let at = memory.base() + tail as u64;
    assert!(tail_watch::trap_arm(at));

    let writes = TRAP_RING + 50;
    for i in 0..writes {
        assert_eq!(
            tail_watch::trap_write(0x403000 + i as u64, at, 8),
            TrapKind::Tail
        );
        memory.write(tail, &(i as u64).to_le_bytes());
        tail_watch::trap_finalize();
    }
    assert_eq!(tail_watch::trap_ring_len(), TRAP_RING, "the ring is bounded");
    let hits = tail_watch::trap_hits(at);
    assert_eq!(hits.len(), TRAP_RING);
    assert_eq!(
        hits.first().expect("an oldest retained hit").sequence,
        (writes - TRAP_RING + 1) as u64,
        "the oldest entries were evicted"
    );
    let (hits_n, _, re_arms, dropped, _) = tail_watch::trap_summary();
    assert_eq!(hits_n, writes as u64);
    assert_eq!(re_arms, writes as u64, "one re-arm per write, never a spin");
    assert_eq!(dropped, 0, "the recording lock was always free");
}

#[test]
fn at_most_max_armed_tails_are_armed_and_the_oldest_gives_way() {
    let _serial = armed(true);
    let blocks = (MAX_ARMED as u64) + 4;
    let mut memory = Block::new(blocks);
    let base = memory.base();
    let mut tails = Vec::new();
    for index in 0..blocks {
        let tail = memory.tail(index);
        record(&mut memory, tail, base, 0x1_0000_0000);
        tails.push(base + tail as u64);
    }
    for &tail in &tails {
        assert!(tail_watch::trap_arm(tail), "every distinct page arms");
    }
    assert_eq!(
        tail_watch::trap_summary().4,
        MAX_ARMED as u64,
        "the armed set is capped"
    );
    // The first four were evicted; arming the oldest again evicts the next
    // oldest and keeps the cap.
    assert!(tail_watch::trap_arm(tails[0]));
    assert_eq!(tail_watch::trap_summary().4, MAX_ARMED as u64);
    assert!(
        tail_watch::trap_hits(tails[0]).is_empty(),
        "the stress loop recorded nothing"
    );
}
