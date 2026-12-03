//! Cycle 81 hardware proof: a submission committed behind a long GPU dispatch
//! cannot be observed complete — and a fence signal covering it cannot move —
//! until the dispatch actually retires.
//!
//! The host's version-3 reply is written after `commit`, not after GPU
//! completion (ADR-017), so only the shared completion page proves retirement.
//! This test commits a multi-second dispatch followed by a second submission
//! (the copy-queue stand-in: the transport has one Metal queue and numbers
//! every submission into the same contiguous watermark), reads the page
//! immediately, and then waits for real completion.
//!
//! Run serialised under the GPU lock:
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c81_fence_order_gpu -- --test-threads=1 --nocapture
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

const PAGE: usize = 16 * 1024;
const LONG_THREADS: u32 = 1 << 22;
const SHORT_THREADS: u32 = 1 << 12;
const BYTES: usize = LONG_THREADS as usize * 4;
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

struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn zeroed(len: usize) -> Self {
        assert!(len.is_multiple_of(PAGE));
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

    fn register(&self, transport: &DirectMetalTransport) -> VmBufferId {
        // SAFETY: the page outlives every command buffer and the transport.
        unsafe { transport.register_zerocopy(self.ptr.cast::<u8>(), self.len) }
            .expect("zero-copy registration")
    }

    fn words(&self) -> &[u32] {
        // SAFETY: live allocation, length is a multiple of four.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), self.len / 4) }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: the pointer came from posix_memalign and is freed once.
        unsafe { free(self.ptr) };
    }
}

fn dispatch(pipeline: u64, threads: u32) -> CommandV3 {
    CommandV3::Dispatch1d(Dispatch1d {
        pipeline_id: pipeline,
        threads,
        threads_per_group: 256,
        bindings: vec![BufferBinding {
            allocation_id: WORK_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: BYTES as u64,
        }],
    })
}

fn submission(sequence: u32, pipeline: u64, threads: u32) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![dispatch(pipeline, threads)],
    }
}

struct TempPage(std::path::PathBuf);

impl TempPage {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "victory-c81-fence-order-{}-{}",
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

/// The page must stay behind a committed submission until the GPU retires it,
/// for every submission numbered after a long one.
#[test]
fn a_later_submission_is_never_visible_before_the_earlier_one_retires() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pipeline = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let work = HostPage::zeroed(BYTES);
    let work_id = work.register(&transport);
    let allocations = HashMap::from([((WORK_ALLOCATION, GENERATION), work_id)]);
    let page_path = TempPage::new();
    let page = Arc::new(
        FencePageMapping::open_or_create(page_path.0.as_path()).expect("a session completion page"),
    );
    transport
        .attach_shared_fence_page(Arc::clone(&page))
        .expect("the completion page attaches");

    // A long dispatch, then a short second submission (the copy-queue stand-in:
    // one transport, one contiguous completion watermark).
    let long = transport
        .submit_v3(&submission(1, pipeline.0, LONG_THREADS), &allocations)
        .expect("the long submission is accepted");
    assert_eq!(long.status, ReplyStatus::Ok);
    let short = transport
        .submit_v3(&submission(2, pipeline.0, SHORT_THREADS), &allocations)
        .expect("the following submission is accepted");
    assert_eq!(short.status, ReplyStatus::Ok);

    // Both replies returned at `commit`. Neither may be visible yet: the
    // second submission is behind the first in the contiguous watermark, and
    // the first is a multi-millisecond dispatch.
    let immediate = page.page().completed();
    assert!(
        immediate < 1,
        "the page advanced to {immediate} at commit, before submission 1 retired"
    );

    // A guest-visible signal covering the second submission cannot move until
    // the page reaches it.
    let deadline = Instant::now() + COMPLETION_TIMEOUT;
    while page.page().completed() < 2 {
        assert!(
            Instant::now() < deadline,
            "the completion page never reached the second submission (at {})",
            page.page().completed()
        );
        std::thread::sleep(COMPLETION_POLL);
    }

    // Both submissions really ran: the zero-copy page carries the kernel's
    // writes, so the completion belongs to that GPU work.
    assert!(
        work.words().iter().any(|word| *word != 0),
        "the completion was observed but the GPU did not write the work page"
    );

    transport
        .detach_shared_fence_page()
        .expect("the pipeline drains on detach");
}

/// After a reconnect, the new session's page is cleared and its submissions
/// are numbered from `1` again. The transport is shared across connections, so
/// its internal fence state must be rebased at attach: otherwise the first
/// completion publishes the old session's `next_fence + 1` — above every wire
/// sequence the new session has received — and a guest signal for still-running
/// work retires early.
#[test]
fn a_new_session_never_publishes_above_its_last_wire_sequence() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pipeline = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let work = HostPage::zeroed(BYTES);
    let work_id = work.register(&transport);
    let allocations = HashMap::from([((WORK_ALLOCATION, GENERATION), work_id)]);

    // First connection: two submissions advance the internal fence to 2.
    let first_path = TempPage::new();
    let first_page = Arc::new(
        FencePageMapping::open_or_create(first_path.0.as_path())
            .expect("a first-session completion page"),
    );
    first_page.page().begin_session();
    transport
        .attach_shared_fence_page(Arc::clone(&first_page))
        .expect("the first completion page attaches");
    for sequence in 1..=2u32 {
        let reply = transport
            .submit_v3(
                &submission(sequence, pipeline.0, SHORT_THREADS),
                &allocations,
            )
            .expect("the first session accepts its submission");
        assert_eq!(reply.status, ReplyStatus::Ok);
    }
    let deadline = Instant::now() + COMPLETION_TIMEOUT;
    while first_page.page().completed() < 2 {
        assert!(
            Instant::now() < deadline,
            "the first session never completed (at {})",
            first_page.page().completed()
        );
        std::thread::sleep(COMPLETION_POLL);
    }
    transport
        .detach_shared_fence_page()
        .expect("the first session drains on detach");

    // Second connection: the host clears the page and numbers from 1 again.
    let second_path = TempPage::new();
    let second_page = Arc::new(
        FencePageMapping::open_or_create(second_path.0.as_path())
            .expect("a second-session completion page"),
    );
    second_page.page().begin_session();
    transport
        .attach_shared_fence_page(Arc::clone(&second_page))
        .expect("the second completion page attaches");

    // One long submission is wire sequence 1. No value above 1 may ever be
    // published: a guest signal that covers sequence 2 must stay pending until
    // the new session actually hands the host a second submission.
    let reply = transport
        .submit_v3(
            &submission(1, pipeline.0, LONG_THREADS),
            &allocations,
        )
        .expect("the second session accepts its submission");
    assert_eq!(reply.status, ReplyStatus::Ok);
    let deadline = Instant::now() + COMPLETION_TIMEOUT;
    loop {
        let completed = second_page.page().completed();
        assert!(
            completed <= 1,
            "the new session published {completed}, above its last wire sequence 1"
        );
        if completed == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the second session never completed its submission"
        );
        std::thread::sleep(COMPLETION_POLL);
    }

    transport
        .detach_shared_fence_page()
        .expect("the pipeline drains on detach");
}
