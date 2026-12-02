//! Hardware proof of the guest/host fence and present retirement contract
//! (Cycle 71, ADR-017/ADR-019).
//!
//! The live opening screen flickers in two ways: the UI briefly disappears and
//! geometry intermittently shows its correct (non-extruded) shape. Both are
//! what a GPU reading a buffer that the guest already overwrote looks like, so
//! this file pins the three retirement rules the live path relies on:
//!
//! 1. [`the_completion_page_advances_only_from_the_completion_handler`] — a
//!    long command buffer is committed, the shared page is read immediately
//!    (still behind), and only the real `addCompletedHandler:` publication
//!    reaches the submitted sequence.
//! 2. [`a_reused_staging_page_requires_an_explicit_gpu_wait`] — the same
//!    zero-copy page cannot be rewritten between commit and completion: the
//!    page is still in flight, and only the explicit `wait_for_gpu` barrier
//!    makes the rewrite ordered.
//! 3. [`present_drawn_waits_for_the_work_already_submitted`] — the present path
//!    hands a surface to its sink only after the GPU work already submitted
//!    against it has finished.
//!
//! Run serialised under the GPU lock and with the Metal validation layer:
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock \
//!   --wait 2400 -- cargo test --locked --profile diag -p victory-metal \
//!   --target aarch64-apple-darwin --test c71_fence_sync_gpu -- \
//!   --test-threads=1 --include-ignored
//! ```
//! `MTL_DEBUG_LAYER=1` must print `Metal API Validation Enabled` and no
//! resource-lifetime warning.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::fence_page::FencePageMapping;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::present::{PresentPath, RecordingSink, SurfaceImage};
use victory_metal::wire::{BufferBinding, Dispatch1d};
use victory_metal::wire_v3::{CommandV3, SubmissionV3};

/// Metal page size used by every zero-copy registration.
const PAGE: usize = 16 * 1024;
/// Grid size of the work kernel: big enough that the GPU is still running when
/// the submitting thread immediately reads the completion page.
const WORK_THREADS: u32 = 1 << 22;
/// Bytes the work kernel writes.
const WORK_BYTES: usize = WORK_THREADS as usize * 4;
/// Wire allocation id of the work page.
const WORK_ALLOCATION: u64 = 1;
/// Wire allocation id of the staging/consumer page.
const STAGING_ALLOCATION: u64 = 2;
/// Wire allocation id of the consumer result page.
const RESULT_ALLOCATION: u64 = 3;
const GENERATION: u32 = 1;

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

/// Page-aligned host memory, registered zero-copy with Metal.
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
        // SAFETY: `posix_memalign` writes a page-aligned allocation on success.
        let rc = unsafe { posix_memalign(&mut ptr, PAGE, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!ptr.is_null(), "posix_memalign returned null");
        // SAFETY: `ptr` is a live `len`-byte allocation.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self { ptr, len }
    }

    fn words(&self) -> &[u32] {
        // SAFETY: `ptr` is a live allocation of `len` bytes, a multiple of 4.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), self.len / 4) }
    }

    /// Writes one dword from the CPU. The caller owns ordering: it may only
    /// rewrite a page after the GPU is done reading it.
    fn set_word(&self, index: usize, value: u32) {
        assert!(index < self.len / 4, "word index out of range");
        // SAFETY: `index` is in range of the live allocation.
        unsafe { self.ptr.cast::<u32>().add(index).write(value) };
    }

    fn register(&self, transport: &DirectMetalTransport) -> VmBufferId {
        // SAFETY: the page outlives every submission and `wait_for_gpu`, which
        // is the documented zero-copy registration lifetime.
        unsafe { transport.register_zerocopy(self.ptr.cast::<u8>(), self.len) }
            .expect("zero-copy registration should succeed")
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `posix_memalign` and is freed exactly once.
        unsafe { free(self.ptr) };
    }
}

/// Writes a per-thread value into the work page after a dependent chain, so the
/// command buffer is genuinely still running when `commit` returns.
const WORK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void work(device uint *work [[buffer(0)]],
                 uint tid [[thread_position_in_grid]]) {
    uint x = tid * 2654435761u;
    for (uint step = 0u; step < 256u; step++) {
        x = x * 1664525u + 1013904223u;
    }
    // The chain cannot be folded away: its value feeds a branch the compiler
    // must keep, while the observed output stays a deterministic function of
    // the thread id.
    if (x == 0xDEADBEEFu) {
        work[tid] = x;
    }
    work[tid] = tid ^ 0x5A5A5A5Au;
}
"#;

/// Reads one dword and stores it inverted: the second consumer's output names
/// exactly which staging content the GPU observed.
const CONSUME_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void consume(device const uint *input [[buffer(0)]],
                    device uint *result [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        result[0] = ~input[0];
    }
}
"#;

fn dispatch(
    pipeline: u64,
    threads: u32,
    threads_per_group: u32,
    bindings: Vec<BufferBinding>,
) -> CommandV3 {
    CommandV3::Dispatch1d(Dispatch1d {
        pipeline_id: pipeline,
        threads,
        threads_per_group,
        bindings,
    })
}

fn binding(allocation_id: u64, length: u64) -> BufferBinding {
    BufferBinding {
        allocation_id,
        generation: GENERATION,
        offset: 0,
        length,
    }
}

fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    sequence: u32,
    commands: Vec<CommandV3>,
) -> victory_metal::wire::ReplyStatus {
    let submission = SubmissionV3 {
        sequence,
        list: None,
        commands,
    };
    transport
        .submit_v3(&submission, allocations)
        .expect("a valid submission should be accepted")
        .status
}

/// Polls `predicate` until it holds or the deadline expires.
fn wait_until(mut predicate: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !predicate() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::yield_now();
    }
}

/// Attaches a fresh `MAP_SHARED` page to `transport` and returns both the host
/// mapping Metal publishes into and the guest mapping a second process would
/// read.
fn attach_page(transport: &DirectMetalTransport) -> (Arc<FencePageMapping>, FencePageMapping) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let path = std::env::temp_dir().join(format!(
        "victory-c71-fence-{}-{stamp}.page",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let host = Arc::new(FencePageMapping::create(&path).expect("create the fence page"));
    host.page().begin_session();
    let guest = FencePageMapping::open(&path).expect("open the guest fence page");
    transport
        .attach_shared_fence_page(Arc::clone(&host))
        .expect("attach the shared fence page");
    (host, guest)
}

/// (a) The shared page advances only from the GPU completion handler.
#[test]
fn the_completion_page_advances_only_from_the_completion_handler() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pipeline = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let work = HostPage::zeroed(WORK_BYTES);
    let work_id = work.register(&transport);
    let mut allocations = HashMap::new();
    allocations.insert((WORK_ALLOCATION, GENERATION), work_id);
    let (_host, guest) = attach_page(&transport);

    let status = submit(
        &transport,
        &allocations,
        1,
        vec![dispatch(pipeline.0, WORK_THREADS, 256, vec![binding(WORK_ALLOCATION, WORK_BYTES as u64)])],
    );
    assert_eq!(status, victory_metal::wire::ReplyStatus::Ok);

    // `commit` returned; the GPU is still executing. A completion handler has
    // not run, so the guest-visible word cannot name sequence 1 yet.
    // The in-process transport publishes the completion watermark only (no
    // `ipc_host` stamps `submitted_fence` here), so this is the word the live
    // guest's `GetCompletedValue` reads.
    assert_eq!(
        guest.page().completed(),
        0,
        "the completion page advanced before the command buffer completed"
    );

    // From here on only completion-handler publication may move the word.
    wait_until(
        || guest.page().completed() >= 1,
        "the completion handler publication",
    );
    assert_eq!(guest.page().completed(), 1);
    assert!(!guest.page().now_pending());
    assert_eq!(transport.completed_fence(), 1);
    transport.wait_for_gpu().expect("the pipeline should drain");
    let last = WORK_THREADS as usize - 1;
    assert_eq!(work.words()[last], (last as u32) ^ 0x5A5A_5A5A);
}

/// (b) A rewritten staging page is only ordered after an explicit GPU wait.
#[test]
fn a_reused_staging_page_requires_an_explicit_gpu_wait() {
    const FIRST: u32 = 0x1122_3344;
    const SECOND: u32 = 0x5566_7788;

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let consume = transport
        .compile_msl(CONSUME_MSL, "consume")
        .expect("consume kernel should compile");
    let work = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let staging = HostPage::zeroed(PAGE);
    let result = HostPage::zeroed(PAGE);
    let work_page = HostPage::zeroed(WORK_BYTES);
    let staging_id = staging.register(&transport);
    let result_id = result.register(&transport);
    let work_id = work_page.register(&transport);
    let mut allocations = HashMap::new();
    allocations.insert((STAGING_ALLOCATION, GENERATION), staging_id);
    allocations.insert((RESULT_ALLOCATION, GENERATION), result_id);
    allocations.insert((WORK_ALLOCATION, GENERATION), work_id);
    let (_host, guest) = attach_page(&transport);
    staging.set_word(0, FIRST);

    // A long command buffer that also consumes the staging page. It is still
    // in flight when the submission returns.
    let status = submit(
        &transport,
        &allocations,
        1,
        vec![
            dispatch(work.0, WORK_THREADS, 256, vec![binding(WORK_ALLOCATION, WORK_BYTES as u64)]),
            dispatch(
                consume.0,
                1,
                1,
                vec![
                    binding(STAGING_ALLOCATION, 4),
                    binding(RESULT_ALLOCATION, 4),
                ],
            ),
        ],
    );
    assert_eq!(status, victory_metal::wire::ReplyStatus::Ok);
    assert_eq!(
        guest.page().completed(),
        0,
        "the staging page is still in flight, so it must not be reused yet"
    );

    // The explicit barrier: after it returns, the GPU no longer reads the page.
    transport.wait_for_gpu().expect("the pipeline should drain");
    assert_eq!(guest.page().completed(), 1);
    assert_eq!(result.words()[0], !FIRST);

    // Only now is the rewrite ordered. The second consumer must observe it.
    staging.set_word(0, SECOND);
    let status = submit(
        &transport,
        &allocations,
        2,
        vec![dispatch(
            consume.0,
            1,
            1,
            vec![
                binding(STAGING_ALLOCATION, 4),
                binding(RESULT_ALLOCATION, 4),
            ],
        )],
    );
    assert_eq!(status, victory_metal::wire::ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the second consumer should drain");
    assert_eq!(
        result.words()[0],
        !SECOND,
        "the rewrite after an explicit wait must be what the GPU reads"
    );
    assert_eq!(transport.async_submit_stats().in_flight, 0);
    assert_eq!(transport.async_submit_stats().completed, 2);
}

/// (c) A present only hands the surface over after the GPU work submitted
/// against it has completed.
#[test]
fn present_drawn_waits_for_the_work_already_submitted() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let pipeline = transport
        .compile_msl(WORK_MSL, "work")
        .expect("work kernel should compile");
    let work = HostPage::zeroed(WORK_BYTES);
    let work_id = work.register(&transport);
    let mut allocations = HashMap::new();
    allocations.insert((WORK_ALLOCATION, GENERATION), work_id);
    let (_host, guest) = attach_page(&transport);
    let mut image = SurfaceImage::create(&transport, 64, 64).expect("create the present surface");
    let mut sink = RecordingSink::new();

    let status = submit(
        &transport,
        &allocations,
        1,
        vec![dispatch(pipeline.0, WORK_THREADS, 256, vec![binding(WORK_ALLOCATION, WORK_BYTES as u64)])],
    );
    assert_eq!(status, victory_metal::wire::ReplyStatus::Ok);
    assert_eq!(
        guest.page().completed(),
        0,
        "the frame's command buffer is still in flight when present starts"
    );

    {
        // `present_drawn` commits an empty command buffer behind the frame and
        // waits for it, so returning means every earlier queue buffer finished.
        let mut path = PresentPath::new(&transport);
        path.present_drawn(&mut image, &mut sink)
            .expect("the drawn frame should present");
        assert_eq!(
            sink.frames().len(),
            1,
            "the sink accepts exactly one frame"
        );
        path.finish_present().expect("the presented frame finishes");
    }

    // The empty present buffer fences every earlier queue buffer, so the work
    // the surface shows is final the moment `present_drawn` returns. The
    // completion *publication* is asynchronous and may still be in flight.
    let last = WORK_THREADS as usize - 1;
    assert_eq!(
        work.words()[last],
        (last as u32) ^ 0x5A5A_5A5A,
        "present returned before the frame's work was final"
    );
    wait_until(
        || guest.page().completed() >= 1,
        "the frame completion publication",
    );
    assert_eq!(guest.page().completed(), 1);
    transport.wait_for_gpu().expect("the pipeline should drain");
}
