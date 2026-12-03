//! C78: one parked submission must not hold the device state lock.
//!
//! C77's host stall parked the submitting thread inside
//! `submit_v3_with_stats_and_plan -> commit_async -> await_slot ->
//! waitUntilCompleted` while the single `DirectMetalTransport::state` mutex was
//! still held. Every other connection's submit, every pipeline registration and
//! every present then queued behind a GPU wait owned by one submission.
//!
//! This test makes that shape deterministic:
//!
//! 1. The in-flight cap is 1 and one slow dispatch is committed, so the next
//!    submission parks in `await_slot`'s `waitUntilCompleted`.
//! 2. While it is parked, a duplicate command list is resubmitted (its reply is
//!    `AlreadyExecuted`, so it encodes no GPU work) and a pipeline registration
//!    runs. Both must complete with a device-state lock wait below 5 ms.
//!
//! The base revision fails both measurements because the parked submission
//! still holds the state mutex for the whole GPU wait.
//!
//! Clean room: synthetic MSL and fixed numbers only.
//!
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c78_submit_lock_gpu \
//!   -- --test-threads=1 --include-ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, state_lock_wait_stats};
use victory_metal::macos::registry::{PipelineStage, PipelineState};
use victory_metal::wire::{BufferBinding, Dispatch1d, ListIdentity, ReplyStatus};
use victory_metal::wire_v3::{CommandV3, SubmissionV3};

/// In-flight capacity this test drives: one committed buffer parks the next one.
const IN_FLIGHT_CAP: usize = 1;
/// Registered wire allocation id of the work buffer.
const WORK_ALLOCATION: u64 = 0xC780_0001;
const GENERATION: u32 = 1;
/// Threads and dependent multiply steps of the slow dispatch.
const WORK_THREADS: u32 = 1 << 22;
const WORK_BYTES: usize = WORK_THREADS as usize * 4;
/// A second, small dispatch that parks behind the slow one.
const SMALL_THREADS: u32 = 1 << 10;
/// Dispatches inside the slow command buffer. One 4M-thread dependent chain is
/// shorter than the park observation bound on a fast GPU; eight keep the buffer
/// in flight for the whole measured window.
const SLOW_DISPATCHES: usize = 8;
/// The decisive assertion: no lock wait may exceed this.
const MAX_LOCK_WAIT: Duration = Duration::from_millis(5);
/// Watchdog: a regression that deadlocks must abort the process, not hang the
/// suite.
const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(60);

const WORK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c78_work(device uint *work [[buffer(0)]],
                     uint tid [[thread_position_in_grid]]) {
    uint x = tid * 2654435761u + 7u;
    for (uint step = 0u; step < 262144u; step++) {
        x = x * 1664525u + 1013904223u;
    }
    work[tid] = x ^ 0x5A5A5A5Au;
}
"#;

const VERTEX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c78_vertex(uint vid [[vertex_id]],
                       constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment float4 c78_fragment() {
    return float4(0.5, 0.25, 1.0, 1.0);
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
        assert!(len.is_multiple_of(16 * 1024), "page must be 16 KiB aligned");
        let mut ptr: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut ptr, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!ptr.is_null());
        // SAFETY: fresh `len`-byte allocation.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self { ptr, len }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` came from `posix_memalign` and is freed once.
        unsafe { free(self.ptr) };
    }
}

struct Watchdog {
    done: Arc<AtomicBool>,
}

impl Watchdog {
    fn arm(test_name: &'static str) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&done);
        std::thread::spawn(move || {
            let deadline = Instant::now() + WATCHDOG_TIMEOUT;
            while Instant::now() < deadline {
                if flag.load(Ordering::Acquire) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            eprintln!("watchdog: {test_name} did not finish within {WATCHDOG_TIMEOUT:?}");
            std::process::abort();
        });
        Self { done }
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "victory-c78-submit-{label}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join(format!("{stem}.metal"));
    let air = dir.join(format!("{stem}.air"));
    let library = dir.join(format!("{stem}.metallib"));
    fs::write(&source, source_text).expect("write MSL source");
    let compiled = Command::new(metal)
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(metallib)
        .arg(&air)
        .arg("-o")
        .arg(&library)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    Some(fs::read(&library).expect("read compiled metallib"))
}

/// The lock wait accumulated by the calling thread while `call` runs.
fn measured_lock_wait<R>(call: impl FnOnce() -> R) -> (R, Duration) {
    let before = state_lock_wait_stats().total_us;
    let value = call();
    let after = state_lock_wait_stats().total_us;
    (value, Duration::from_micros(after.saturating_sub(before)))
}

fn dispatch_command(pipeline: u64, threads: u32) -> CommandV3 {
    CommandV3::Dispatch1d(Dispatch1d {
        pipeline_id: pipeline,
        threads,
        threads_per_group: 256,
        bindings: vec![BufferBinding {
            allocation_id: WORK_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: WORK_BYTES as u64,
        }],
    })
}

fn dispatch(sequence: u32, pipeline: u64, threads: u32) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![dispatch_command(pipeline, threads)],
    }
}

/// One command buffer carrying [`SLOW_DISPATCHES`] dependent work dispatches.
fn slow_dispatch(sequence: u32, pipeline: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: (0..SLOW_DISPATCHES)
            .map(|_| dispatch_command(pipeline, WORK_THREADS))
            .collect(),
    }
}

fn empty_list(sequence: u32, list_id: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: Some(ListIdentity {
            list_id,
            list_generation: 1,
        }),
        commands: Vec::new(),
    }
}

#[test]
fn a_parked_submission_does_not_block_a_second_submit_or_a_registration() {
    // The probe must be armed before the transport's first lock acquisition.
    // SAFETY: single-threaded test setup; no other thread reads the environment
    // concurrently.
    unsafe {
        std::env::set_var("VICTORY_METAL_STATE_LOCK_PROBE", "1");
        std::env::set_var("VICTORY_METAL_FRAMES_IN_FLIGHT", IN_FLIGHT_CAP.to_string());
    }
    let _watchdog = Watchdog::arm("c78_submit_lock");
    let dir = TempDir::new("submit");
    let Some(_work_library) = compile_metallib(dir.path(), "c78_work", WORK_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the proof did not run");
        return;
    };
    let Some(graphics_library) = compile_metallib(dir.path(), "c78_gfx", VERTEX_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the proof did not run");
        return;
    };

    let transport = Arc::new(DirectMetalTransport::new().expect("this proof needs a Metal device"));
    let pipeline = transport
        .compile_msl(WORK_MSL, "c78_work")
        .expect("work kernel compiles");
    let work = HostPage::zeroed(WORK_BYTES);
    // SAFETY: the page is 16 KiB aligned and outlives every submission and the
    // transport, which is the documented zero-copy contract.
    let work_id = unsafe { transport.register_zerocopy(work.ptr.cast::<u8>(), work.len) }
        .expect("work page registers");
    let allocations = HashMap::from([((WORK_ALLOCATION, GENERATION), VmBufferId(work_id.0))]);

    // Precompile a graphics pipeline so the registration measured below takes
    // only the registry's state lock, never the compiler.
    let graphics_state = PipelineState {
        color_formats: vec![victory_metal::macos::registry::TextureFormat::Bgra8Unorm],
        depth_format: None,
        fragment_entry: Some("c78_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            0xC780_1001,
            &graphics_library,
            "c78_vertex",
            &graphics_state,
            victory_metal::macos::device::PipelineAbi::default(),
        )
        .expect("the control pipeline registers");

    // 1. Mark a list executed so its resubmission takes the AlreadyExecuted
    //    path, which encodes no GPU work.
    let list_id = 0xC780_2001;
    transport
        .submit_v3(&empty_list(1, list_id), &allocations)
        .expect("the list claim submission succeeds");
    transport.wait_for_gpu().expect("GPU drains");

    // 2. Commit one slow dispatch under capacity 1.
    transport
        .submit_v3(&slow_dispatch(2, pipeline.0), &allocations)
        .expect("the slow dispatch is accepted");

    // 3. Park a second submission in `await_slot` on another thread.
    let parked_started = Arc::new(AtomicBool::new(false));
    let (parked_done_tx, parked_done_rx) = std::sync::mpsc::channel();
    let flag = Arc::clone(&parked_started);
    let parked = {
        let transport = Arc::clone(&transport);
        let allocations = allocations.clone();
        let pipeline = pipeline.0;
        std::thread::spawn(move || {
            flag.store(true, Ordering::Release);
            let result = transport.submit_v3(&dispatch(3, pipeline, SMALL_THREADS), &allocations);
            let _ = parked_done_tx.send(format!("{result:?}"));
            result
        })
    };
    while !parked_started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    // `backpressure_waits` is counted only after `waitUntilCompleted` returns,
    // so observe the park directly: the second submission has started, has not
    // returned, and the slow command buffer is still in flight. Give it enough
    // time to pass its brief state-lock phase and reach the GPU wait.
    std::thread::sleep(Duration::from_millis(20));
    if let Ok(finished) = parked_done_rx.try_recv() {
        panic!("the second submission returned before the park was observed: {finished}");
    }
    assert!(
        transport.completed_fence() < 2,
        "the slow dispatch finished before the park was observed: {:?}",
        transport.async_submit_stats()
    );
    assert!(
        transport.completed_fence() < 2,
        "the slow dispatch must still be in flight while the second submission parks"
    );

    // 4. A duplicate list submission on this thread must answer AlreadyExecuted
    //    without waiting for the parked submission's GPU fence.
    let (reply, duplicate_wait) = measured_lock_wait(|| {
        transport
            .submit_v3(&empty_list(4, list_id), &allocations)
            .expect("the duplicate submission is answered")
    });
    assert_eq!(reply.status, ReplyStatus::AlreadyExecuted);
    assert!(
        duplicate_wait < MAX_LOCK_WAIT,
        "duplicate submit waited {duplicate_wait:?} for the device state lock"
    );

    // 5. A pipeline registration on this thread must not queue behind the parked
    //    submission either.
    let (registration, registration_wait) = measured_lock_wait(|| {
        transport.register_content_hashed_graphics_pipeline(
            0xC780_1002,
            &graphics_library,
            "c78_vertex",
            &graphics_state,
            victory_metal::macos::device::PipelineAbi::default(),
        )
    });
    registration.expect("the registration completes");
    assert!(
        registration_wait < MAX_LOCK_WAIT,
        "pipeline registration waited {registration_wait:?} for the device state lock"
    );

    let parked_result = parked.join().expect("the parked submission joins");
    parked_result.expect("the parked submission succeeds");
    assert!(
        transport.async_submit_stats().backpressure_waits >= 1,
        "the second submission must have waited on the in-flight fence"
    );
    transport.wait_for_gpu().expect("GPU drains");
    drop(work);

    eprintln!(
        "c78submit verdict: cap={IN_FLIGHT_CAP} duplicate_lock_wait_us={} \
         registration_lock_wait_us={} max_lock_wait_us={}",
        duplicate_wait.as_micros(),
        registration_wait.as_micros(),
        MAX_LOCK_WAIT.as_micros(),
    );
}
