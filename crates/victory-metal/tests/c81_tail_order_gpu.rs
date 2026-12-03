//! Cycle 81 hardware proof: a live record at a placed 64 KiB block tail is not
//! touched while a committed submission is still running, and the completion
//! page does not advance at commit.
//!
//! The guest fault at `+0x4e9b54a` follows a title record at `0x...ffe8` in a
//! placed heap. The portable target `c81_tail_watch` proves the watch names a
//! host write over a live tail; this target puts the same tail beside a real
//! committed Metal dispatch and pins the ordering: the completion page does not
//! advance before the GPU retires the work, and the tail keeps its record
//! across that completion.
//!
//! Run serialised under the GPU lock:
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c81_tail_order_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::fence_page::FencePageMapping;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::wire::{BufferBinding, Dispatch1d, ReplyStatus};
use victory_metal::wire_v3::{CommandV3, SubmissionV3};

/// The tail window the title's record occupies at the end of a 64 KiB block.
const TAIL: usize = 0x18;
const BLOCK: usize = 64 * 1024;
const PAGE: usize = 16 * 1024;
const THREADS: u32 = 1 << 18;
const BYTES: usize = THREADS as usize * 4;
const WORK_ALLOCATION: u64 = 1;
const GENERATION: u32 = 1;
const COMPLETION_TIMEOUT: Duration = Duration::from_secs(20);
const COMPLETION_POLL: Duration = Duration::from_micros(500);

const WORK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void work(device uint *work [[buffer(0)]],
                 uint tid [[thread_position_in_grid]]) {
    uint x = tid * 2654435761u;
    for (uint step = 0u; step < 256u; step++) {
        x = x * 1664525u + 1013904223u;
    }
    work[tid] = x ^ 0x5A5A5A5Au;
}
"#;

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

/// A page-aligned host range whose second 64 KiB block tail holds a plausible
/// linked record.
struct TailPage {
    ptr: *mut c_void,
    len: usize,
}

impl TailPage {
    fn new() -> Self {
        Self::new_len(2 * BLOCK)
    }

    fn new_len(len: usize) -> Self {
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: posix_memalign fills a page-aligned allocation of `len`
        // bytes on success; the pointer is owned by the returned value.
        let rc = unsafe { posix_memalign(&mut ptr, PAGE, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!ptr.is_null());
        // SAFETY: `ptr` is a live `len`-byte allocation.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self { ptr, len }
    }

    fn base(&self) -> u64 {
        self.ptr as u64
    }

    fn tail_offset(&self) -> usize {
        2 * BLOCK - TAIL
    }

    /// Writes a plausible linked node (guest pointers and a nonzero object).
    fn write_record(&self) {
        let at = self.tail_offset();
        let next = self.base().to_le_bytes();
        let object = (self.base() + BLOCK as u64).to_le_bytes();
        // SAFETY: both writes are inside the allocation, 8 bytes each.
        unsafe {
            std::ptr::copy_nonoverlapping(next.as_ptr(), self.ptr.cast::<u8>().add(at), 8);
            std::ptr::copy_nonoverlapping(
                object.as_ptr(),
                self.ptr.cast::<u8>().add(at + 8),
                8,
            );
        }
    }

    fn bytes(&self) -> [u8; TAIL] {
        let mut out = [0u8; TAIL];
        // SAFETY: the tail is inside the live allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.ptr.cast::<u8>().add(self.tail_offset()),
                out.as_mut_ptr(),
                TAIL,
            );
        }
        out
    }

    fn register(&self, transport: &DirectMetalTransport) -> VmBufferId {
        // SAFETY: the page outlives every command buffer and the transport.
        unsafe { transport.register_zerocopy(self.ptr.cast::<u8>(), self.len) }
            .expect("zero-copy registration")
    }
}

impl Drop for TailPage {
    fn drop(&mut self) {
        // SAFETY: the pointer came from posix_memalign and is freed once.
        unsafe { free(self.ptr) };
    }
}

fn dispatch(pipeline: u64) -> CommandV3 {
    CommandV3::Dispatch1d(Dispatch1d {
        pipeline_id: pipeline,
        threads: THREADS,
        threads_per_group: 256,
        bindings: vec![BufferBinding {
            allocation_id: WORK_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: BYTES as u64,
        }],
    })
}

fn submission(sequence: u32, pipeline: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![dispatch(pipeline)],
    }
}

struct TempPage(std::path::PathBuf);

impl TempPage {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "victory-c81-tail-order-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        Self(path)
    }
}

impl Drop for TempPage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A committed dispatch beside a live block tail: the completion page does not
/// advance at commit, and the tail keeps its record until the GPU retires the
/// submission. A host path that wrote the tail early fails this test.
#[test]
fn a_live_block_tail_survives_a_committed_submission() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pipeline = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let page = TailPage::new();
    page.write_record();
    let record = page.bytes();
    // The GPU work buffer is a separate page: the tail is not a GPU input.
    let work = TailPage::new_len(BYTES);
    let work_id = work.register(&transport);

    let allocations = HashMap::from([((WORK_ALLOCATION, GENERATION), work_id)]);
    let page_path = TempPage::new();
    let completion = Arc::new(
        FencePageMapping::open_or_create(page_path.0.as_path()).expect("a session completion page"),
    );
    transport
        .attach_shared_fence_page(Arc::clone(&completion))
        .expect("the completion page attaches");

    let reply = transport
        .submit_v3(&submission(1, pipeline.0), &allocations)
        .expect("the submission is accepted");
    assert_eq!(reply.status, ReplyStatus::Ok);

    // The reply follows commit, not completion: the page may not have moved,
    // and the live tail must be untouched either way.
    let immediate = completion.page().completed();
    assert!(
        immediate < 1,
        "the page advanced to {immediate} at commit, before submission 1 retired"
    );
    assert_eq!(
        page.bytes(),
        record,
        "a host path wrote the live block tail before the submission retired"
    );

    let deadline = Instant::now() + COMPLETION_TIMEOUT;
    while completion.page().completed() < 1 {
        assert!(
            Instant::now() < deadline,
            "the completion page never reached the submission (at {})",
            completion.page().completed()
        );
        std::thread::sleep(COMPLETION_POLL);
    }

    assert_eq!(
        page.bytes(),
        record,
        "the live block tail changed across a completed submission"
    );

    transport
        .detach_shared_fence_page()
        .expect("the pipeline drains on detach");
}
