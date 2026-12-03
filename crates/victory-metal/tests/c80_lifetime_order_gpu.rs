//! Hardware proof of the completion/lifetime order the native path relies on.
//!
//! An asynchronous commit returns after `commit`, not after the GPU retired the
//! command buffer (ADR-017). Two things follow, and a title that frees backing
//! memory at the reply violates both:
//!
//! 1. the shared completion page must stay behind a submission that is still
//!    running, so a guest `GetCompletedValue`/fence `Signal` cannot observe it
//!    early;
//! 2. a caller resource pinned behind the submitted fence must stay held until
//!    that same page proves the GPU finished, then be released exactly once.
//!
//! The test commits a genuinely long compute dispatch to a zero-copy page,
//! reads the page immediately (still behind), pins a caller resource, waits for
//! real completion, and checks the release order and the GPU's writes.
//!
//! Run serialised under the GPU lock and with the Metal validation layer:
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c80_lifetime_order_gpu -- --test-threads=1 --nocapture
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

/// Metal page size used for the zero-copy work buffer.
const PAGE: usize = 16 * 1024;
/// Grid size: large enough that the GPU is still running when the submitting
/// thread reads the completion page immediately after `submit_v3` returns.
const WORK_THREADS: u32 = 1 << 22;
/// Bytes the work kernel writes.
const WORK_BYTES: usize = WORK_THREADS as usize * 4;
/// Wire allocation id of the work buffer.
const WORK_ALLOCATION: u64 = 1;
const GENERATION: u32 = 1;
/// Caller id pinned behind the submitted fence.
const PINNED_ID: u64 = 0xA55A;
/// Bounded wait for real GPU completion.
const COMPLETION_TIMEOUT: Duration = Duration::from_secs(20);
/// Poll interval while waiting for the page.
const COMPLETION_POLL: Duration = Duration::from_micros(500);

/// A few hundred dependent integer steps per thread keep the dispatch above the
/// microsecond window between `commit` and the page read; 512 steps over four
/// million threads is still well under a second.
const WORK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void work(device uint *work [[buffer(0)]],
                 uint tid [[thread_position_in_grid]]) {
    uint x = tid * 2654435761u;
    for (uint step = 0u; step < 512u; step++) {
        x = x * 1664525u + 1013904223u;
    }
    work[tid] = x ^ 0x5A5A5A5Au;
}
"#;

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

/// Page-aligned host memory registered zero-copy with Metal.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn zeroed(len: usize) -> Self {
        assert!(
            len.is_multiple_of(PAGE),
            "a zero-copy page must be a multiple of {PAGE} bytes"
        );
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a page-aligned allocation of `len`
        // bytes on success; the pointer is owned by `HostPage`.
        let rc = unsafe { posix_memalign(&mut ptr, PAGE, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!ptr.is_null(), "posix_memalign returned null");
        // SAFETY: `ptr` is a live `len`-byte allocation.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self { ptr, len }
    }

    fn register(&self, transport: &DirectMetalTransport) -> VmBufferId {
        // SAFETY: the page outlives every command buffer and the transport, which
        // is the documented zero-copy registration contract.
        unsafe { transport.register_zerocopy(self.ptr.cast::<u8>(), self.len) }
            .expect("zero-copy registration should succeed")
    }

    fn words(&self) -> &[u32] {
        // SAFETY: `ptr` is a live allocation of `len` bytes, a multiple of 4.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), self.len / 4) }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `posix_memalign` and is freed exactly once.
        unsafe { free(self.ptr) };
    }
}

fn dispatch(pipeline: u64) -> CommandV3 {
    CommandV3::Dispatch1d(Dispatch1d {
        pipeline_id: pipeline,
        threads: WORK_THREADS,
        threads_per_group: 256,
        bindings: vec![BufferBinding {
            allocation_id: WORK_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: WORK_BYTES as u64,
        }],
    })
}

/// One page file this test maps and attaches, removed on drop.
struct TempPage(std::path::PathBuf);

impl TempPage {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "victory-c80-lifetime-order-{}-{}",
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

/// The guest must not observe the submission complete before the GPU retired
/// it, and a resource pinned behind that submission must not be released before
/// the page proves it.
#[test]
fn completion_is_never_visible_before_the_gpu_retired_the_submission() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pipeline = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let work = HostPage::zeroed(WORK_BYTES);
    let work_id = work.register(&transport);
    let allocations = HashMap::from([((WORK_ALLOCATION, GENERATION), work_id)]);
    let page_path = TempPage::new();
    let page = Arc::new(
        FencePageMapping::open_or_create(page_path.0.as_path())
            .expect("a session completion page"),
    );
    // Attach before the first submission: Metal publishes into the page that
    // was current when a buffer was committed.
    transport
        .attach_shared_fence_page(Arc::clone(&page))
        .expect("the completion page attaches");

    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![dispatch(pipeline.0)],
            },
            &allocations,
        )
        .expect("a valid submission is accepted");
    assert_eq!(reply.status, ReplyStatus::Ok);

    // `submit_v3` returns after `commit`: the long dispatch is still running,
    // so the page must not cover submission 1 yet. (If it does, the host told
    // the guest the GPU retired work it had only committed.)
    let immediate = page.page().completed();
    assert!(
        immediate < 1,
        "the completion page advanced to {immediate} at the commit reply, before the GPU \
         retired submission 1"
    );

    // A caller resource pinned behind the newest committed fence is live work:
    // it must stay held until that fence is observed complete.
    let fence = transport
        .pin_until_complete(PINNED_ID)
        .expect("a pin behind in-flight work must be accepted")
        .expect("the long submission is still in flight");
    assert!(fence >= 1, "the pin is behind fence {fence}");
    assert!(
        transport.drain_retired().is_empty(),
        "a caller resource was released before its fence completed"
    );

    // Wait for real completion rather than assuming a duration.
    let deadline = Instant::now() + COMPLETION_TIMEOUT;
    while page.page().completed() < fence {
        assert!(
            Instant::now() < deadline,
            "the completion page never reached fence {fence} (at {})",
            page.page().completed()
        );
        std::thread::sleep(COMPLETION_POLL);
    }

    // The page now proves the GPU retired the submission: the pinned resource
    // is released exactly once, in order.
    assert_eq!(
        transport.drain_retired(),
        vec![PINNED_ID],
        "the pinned resource must be released after completion, exactly once"
    );
    assert!(
        transport.drain_retired().is_empty(),
        "a second drain must not repeat the release"
    );

    // The dispatch really ran: the zero-copy page carries the kernel's writes,
    // so the completion that was observed belongs to that GPU work.
    assert!(
        work.words().iter().any(|word| *word != 0),
        "the completion was observed but the GPU did not write the work page"
    );

    // Drain before the page and buffer go away.
    transport
        .detach_shared_fence_page()
        .expect("the pipeline drains on detach");
}
