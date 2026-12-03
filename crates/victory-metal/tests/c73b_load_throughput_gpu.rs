//! Cycle 73B: name and remove the throughput limiter on the world-load path.
//!
//! Boot `c73-armed1` never finished its world load inside a 540 s window. The
//! guest ledger shows 126 first binds spending 177-219 ms in `ipc/upload`
//! while the guest's own stage work is 1-30 ms, and the Cycle 72 host summary
//! names the device state lock as the dominant wait (`state_lock=160,966 ms` of
//! `request=191,766 ms`) with a 199 ms slowest-bind hold. That lock is held by
//! a *submission*, not by the bind, and `sync_residency` re-adds every live
//! buffer and texture on every submission while the guard is held. The
//! residency set's duplicate check is a linear scan, so the hold grows with the
//! square of the live resource count — exactly the "load gets slower the
//! further it gets" signature.
//!
//! This harness measures that on the real host path, on real Metal:
//!
//! 1. **latency** — `LATENCY_SAMPLES` v3 submissions (a registered buffer copy)
//!    with a small and then a large live working set. Each submission takes the
//!    device state lock and runs the residency walk, so the median is the hold
//!    the registration threads wait behind.
//! 2. **throughput** — `REG_THREADS` threads re-register their own
//!    already-compiled content keys while one thread keeps submitting copies,
//!    so registrations genuinely contend for the same state lock with the
//!    frame path. The reported rate is registrations per second.
//! 3. **attribution** — the process-wide `pipeline_timing` buckets are sampled
//!    before and after each phase. `residency_ms` is the nested part of
//!    `submit_hold_ms`, which is the guard the bind waits on.
//!
//! What this does **not** cover: the title's DXIL translation, its command-list
//! recording, the IPC round trip, or its real GPU frame cost. The copies here
//! are tiny and the submit thread waits for the GPU between bursts, so GPU
//! backpressure is kept out of the measured hold. It runs the same registration
//! and submission functions the host daemon runs.
//!
//! Run under the repository GPU lock (serialized hardware):
//! ```text
//! .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c73b_load_throughput_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, StageLibrary, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::transport::MetalTransport;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{CommandV3, CopyBuffer, SubmissionV3};

/// Live buffers/textures for the small working set.
const SMALL_BUFFERS: usize = 128;
const SMALL_TEXTURES: usize = 32;
/// Live buffers/textures for the world-shaped working set.
const LARGE_BUFFERS: usize = 2048;
const LARGE_TEXTURES: usize = 256;

/// Registration fan-out: one already-compiled content key per thread, so the
/// only lock they share is the device state lock.
const REG_THREADS: usize = 6;
const REG_PER_THREAD: usize = 400;

/// Submission samples per phase, timed individually with the GPU drained.
const LATENCY_SAMPLES: usize = 24;
/// Pause between submissions so six registration threads get a fair shot at
/// the lock instead of being starved outright.
const SUBMIT_PAUSE: Duration = Duration::from_millis(2);
/// Bytes moved by the copy that makes a submission non-empty.
const COPY_BYTES: u64 = 4096;

/// Steady-state gate: with the large set already synced once, a submission
/// must not still be walking the whole set for every live resource. Calibrated
/// between the pre-fix hold (tens of milliseconds) and the fixed one.
const LARGE_MEDIAN_HOLD_CEILING: Duration = Duration::from_millis(4);

struct Page(*mut c_void);

impl Drop for Page {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `posix_memalign` and is only freed here.
        unsafe { host_free(self.0) };
    }
}

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

unsafe fn host_free(ptr: *mut c_void) {
    // SAFETY: the caller passes a live `posix_memalign` allocation.
    unsafe { free(ptr) }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path =
            std::env::temp_dir().join(format!("victory-{label}-{}-{stamp}", std::process::id()));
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

fn tool_path(name: &str) -> PathBuf {
    let output = Command::new("xcrun")
        .args(["-f", name])
        .output()
        .unwrap_or_else(|error| panic!("xcrun -f {name} failed: {error}"));
    assert!(
        output.status.success(),
        "xcrun -f {name} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    PathBuf::from(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn compile_compute_metallib(dir: &Path) -> Vec<u8> {
    let source = dir.join("c73b.metal");
    let air = dir.join("c73b.air");
    let library = dir.join("c73b.metallib");
    fs::write(
        &source,
        r#"
#include <metal_stdlib>
using namespace metal;

kernel void c73b_kernel(device uint* out [[buffer(0)]],
                        uint tid [[thread_position_in_grid]]) {
    out[tid] = 1u;
}
"#,
    )
    .expect("write MSL source");
    let compiled = Command::new(tool_path("metal"))
        .args(["-c"])
        .arg(&source)
        .args(["-o"])
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(tool_path("metallib"))
        .arg(&air)
        .args(["-o"])
        .arg(&library)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    fs::read(&library).expect("read the compiled metallib")
}

fn texture_desc() -> TextureDesc {
    TextureDesc {
        width: 8,
        height: 8,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsage::sampled(),
        label: None,
    }
}

fn register_buffer(transport: &DirectMetalTransport, page: usize) -> (Page, u64) {
    let mut raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: `posix_memalign` writes a valid aligned allocation of `page` bytes.
    let rc = unsafe { posix_memalign(&mut raw, page, page) };
    assert_eq!(rc, 0, "posix_memalign failed");
    let guard = Page(raw);
    // SAFETY: the page is page-aligned, page-sized and outlives the transport.
    let id = unsafe { transport.register_zerocopy(raw.cast::<u8>(), page) }
        .expect("a page-aligned no-copy buffer registers");
    (guard, id.0)
}

/// The process-wide timing buckets as `name -> (total_ms, max_ms, count)`.
fn timing_buckets() -> HashMap<String, (u128, u128, u64)> {
    let line = victory_metal::pipeline_timing::report();
    let body = line
        .split_once("buckets=[")
        .map(|(_, rest)| rest.trim_end_matches(']'))
        .unwrap_or_default();
    let mut out = HashMap::new();
    for field in body.split(';') {
        let Some((name, values)) = field.trim().split_once('=') else {
            continue;
        };
        let mut pieces = values.split('/');
        let total = pieces.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        let max = pieces.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        let count = pieces.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        out.insert(name.to_string(), (total, max, count));
    }
    out
}

fn delta(
    before: &HashMap<String, (u128, u128, u64)>,
    after: &HashMap<String, (u128, u128, u64)>,
    bucket: &str,
) -> (u128, u128, u64) {
    let a = after.get(bucket).copied().unwrap_or((0, 0, 0));
    let b = before.get(bucket).copied().unwrap_or((0, 0, 0));
    (a.0.saturating_sub(b.0), a.1, a.2.saturating_sub(b.2))
}

fn median_p95(mut samples: Vec<Duration>) -> (Duration, Duration) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95).div_ceil(100).saturating_sub(1)];
    (median, p95)
}

fn copy_submission(sequence: u32, src: u64, dst: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![CommandV3::CopyBuffer(CopyBuffer {
            src_allocation_id: src,
            src_generation: 1,
            src_offset: 0,
            dst_allocation_id: dst,
            dst_generation: 1,
            dst_offset: 0,
            length: COPY_BYTES,
        })],
    }
}

fn timed_submit(
    transport: &DirectMetalTransport,
    sequence: u32,
    src: u64,
    dst: u64,
    allocations: &HashMap<(u64, u32), VmBufferId>,
) -> Duration {
    let started = Instant::now();
    let (reply, _stats) = transport
        .submit_v3_with_stats(&copy_submission(sequence, src, dst), allocations)
        .expect("the registered buffer copy encodes");
    assert_eq!(reply.status, ReplyStatus::Ok, "the copy must be accepted");
    started.elapsed()
}

#[test]
fn first_residency_sync_handles_a_large_texture_batch() {
    const TEXTURES: u64 = 16_384;
    let transport = DirectMetalTransport::new().expect("a Metal device is required");
    let page = transport.device_info().unwrap().page_size as usize;
    let (source, src) = register_buffer(&transport, page);
    let (destination, dst) = register_buffer(&transport, page);
    let allocations = HashMap::from([((src, 1), VmBufferId(src)), ((dst, 1), VmBufferId(dst))]);
    let len = COPY_BYTES as usize;
    // SAFETY: the aligned source allocation is live and at least one full page.
    unsafe { source.0.cast::<u8>().write_bytes(0x75, len) };
    for id in 0x10000..0x10000 + TEXTURES {
        transport.register_registry_texture(id, texture_desc()).unwrap();
    }
    let first = timed_submit(&transport, 1, src, dst, &allocations);
    transport.wait_for_gpu().unwrap();
    assert_eq!(transport.residency_allocation_count().unwrap(), TEXTURES as usize + 2);
    // SAFETY: the GPU has completed the copy into the still-mapped allocation.
    let result = unsafe { std::slice::from_raw_parts(destination.0.cast::<u8>(), len) };
    assert!(result.iter().all(|&byte| byte == 0x75));
    let repeat = timed_submit(&transport, 2, src, dst, &allocations);
    transport.wait_for_gpu().unwrap();
    assert_eq!(transport.residency_allocation_count().unwrap(), TEXTURES as usize + 2);
    drop(transport);
    eprintln!(
        "c75 residency textures={TEXTURES} copied_bytes={len} first_submit_us={} repeat_submit_us={}",
        first.as_micros(), repeat.as_micros()
    );
}

#[derive(Debug)]
struct PhaseReport {
    label: &'static str,
    live_buffers: usize,
    live_textures: usize,
    median: Duration,
    p95: Duration,
    registrations: u64,
    throughput: f64,
    residency_ms: u128,
    submit_hold_ms: u128,
    encode_ms: u128,
    backpressure_ms: u128,
}

fn measure_phase(
    label: &'static str,
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    src: u64,
    dst: u64,
    stages: &[StageLibrary<'_>],
    sequence: &AtomicU64,
    handle_base: u64,
    live_buffers: usize,
    live_textures: usize,
) -> PhaseReport {
    // --- 1. submission hold with the GPU drained (no backpressure). ---------
    let mut samples = Vec::with_capacity(LATENCY_SAMPLES);
    for _ in 0..LATENCY_SAMPLES {
        let sequence = sequence.fetch_add(1, Ordering::Relaxed) as u32 + 1;
        samples.push(timed_submit(transport, sequence, src, dst, allocations));
        transport.wait_for_gpu().expect("the copy completes");
    }
    let (median, p95) = median_p95(samples);

    // --- 2. registration throughput under a live submit thread. -------------
    let before = timing_buckets();
    let failures = AtomicU64::new(0);
    let finished = AtomicU64::new(0);
    let started = Instant::now();
    std::thread::scope(|scope| {
        // The submit thread runs until every registration thread is done. The
        // wall-clock deadline only keeps a panicking registration from leaving
        // this thread spinning forever.
        scope.spawn(|| {
            let deadline = Instant::now() + Duration::from_secs(300);
            while finished.load(Ordering::Relaxed) < REG_THREADS as u64 && Instant::now() < deadline
            {
                let sequence = sequence.fetch_add(1, Ordering::Relaxed) as u32 + 1;
                if transport
                    .submit_v3_with_stats(&copy_submission(sequence, src, dst), allocations)
                    .is_err()
                {
                    failures.fetch_add(1, Ordering::Relaxed);
                }
                let _ = transport.wait_for_gpu();
                std::thread::sleep(SUBMIT_PAUSE);
            }
        });
        for thread in 0..REG_THREADS {
            let failures = &failures;
            let finished = &finished;
            scope.spawn(move || {
                // Every thread re-registers its own content key over and over.
                let thread = thread as u8;
                let state = [thread, 0x73, 0x5a, 0x01];
                for slot in 0..REG_PER_THREAD {
                    let handle = handle_base + (thread as u64) * 10_000 + slot as u64;
                    if transport
                        .register_content_hashed_compute_pipeline_stages(
                            handle,
                            stages,
                            &state,
                            PipelineAbi::default(),
                        )
                        .is_err()
                    {
                        failures.fetch_add(1, Ordering::Relaxed);
                    }
                }
                finished.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    let elapsed = started.elapsed();

    let after = timing_buckets();
    let registrations = (REG_THREADS * REG_PER_THREAD) as u64;
    assert_eq!(
        failures.load(Ordering::Relaxed),
        0,
        "{label}: every registration and contending submission must succeed"
    );
    let throughput = registrations as f64 / elapsed.as_secs_f64();
    PhaseReport {
        label,
        live_buffers,
        live_textures,
        median,
        p95,
        registrations,
        throughput,
        residency_ms: delta(&before, &after, "residency").0,
        submit_hold_ms: delta(&before, &after, "submit_hold").0,
        encode_ms: delta(&before, &after, "encode").0,
        backpressure_ms: delta(&before, &after, "backpressure").0,
    }
}

#[test]
fn the_world_load_registration_rate_does_not_collapse_with_live_resources() {
    let dir = TempDir::new("c73b-load-throughput");
    let library = compile_compute_metallib(dir.path());
    let stages = [StageLibrary {
        role: FunctionRole::Kernel,
        metallib: &library,
        entry: "c73b_kernel",
    }];
    let transport = DirectMetalTransport::new().expect("this hardware proof needs a Metal device");
    let page = usize::try_from(transport.device_info().expect("device info").page_size)
        .unwrap_or(16 * 1024);

    // One content key per registration thread, compiled before measurement.
    let mut handle = 0xC73B_0000u64;
    for thread in 0..REG_THREADS {
        let state = [thread as u8, 0x73, 0x5a, 0x01];
        transport
            .register_content_hashed_compute_pipeline_stages(
                handle,
                &stages,
                &state,
                PipelineAbi::default(),
            )
            .expect("each thread's content key compiles once");
        handle += 1;
    }

    // Buffers and textures shared by every phase; pages stay alive to the end.
    let mut pages = Vec::new();
    let mut buffer_ids = Vec::new();
    let mut texture_ids = Vec::new();
    let mut next_texture = 0x1000u64;

    let grow = |buffers: usize,
                textures: usize,
                pages: &mut Vec<Page>,
                buffer_ids: &mut Vec<u64>,
                texture_ids: &mut Vec<u64>,
                next_texture: &mut u64| {
        while buffer_ids.len() < buffers {
            let (page_guard, id) = register_buffer(&transport, page);
            pages.push(page_guard);
            buffer_ids.push(id);
        }
        while texture_ids.len() < textures {
            transport
                .register_registry_texture(*next_texture, texture_desc())
                .expect("a small registry texture registers");
            texture_ids.push(*next_texture);
            *next_texture += 1;
        }
    };

    grow(
        SMALL_BUFFERS,
        SMALL_TEXTURES,
        &mut pages,
        &mut buffer_ids,
        &mut texture_ids,
        &mut next_texture,
    );
    let src = buffer_ids[0];
    let dst = buffer_ids[1];
    let mut allocations = HashMap::new();
    allocations.insert((src, 1), VmBufferId(src));
    allocations.insert((dst, 1), VmBufferId(dst));
    let sequence = AtomicU64::new(0);
    // Warm the residency set so the first sync of the small set is not measured.
    for _ in 0..2 {
        let seq = sequence.fetch_add(1, Ordering::Relaxed) as u32 + 1;
        timed_submit(&transport, seq, src, dst, &allocations);
        transport.wait_for_gpu().expect("warmup copy completes");
    }
    let small = measure_phase(
        "small",
        &transport,
        &allocations,
        src,
        dst,
        &stages,
        &sequence,
        0xC73B_1000,
        buffer_ids.len(),
        texture_ids.len(),
    );

    grow(
        LARGE_BUFFERS,
        LARGE_TEXTURES,
        &mut pages,
        &mut buffer_ids,
        &mut texture_ids,
        &mut next_texture,
    );
    // The one catch-up sync after a mass registration is a startup cost, not
    // the steady-state hold; drain it before measuring.
    for _ in 0..2 {
        let seq = sequence.fetch_add(1, Ordering::Relaxed) as u32 + 1;
        timed_submit(&transport, seq, src, dst, &allocations);
        transport.wait_for_gpu().expect("warmup copy completes");
    }
    let large = measure_phase(
        "large",
        &transport,
        &allocations,
        src,
        dst,
        &stages,
        &sequence,
        0xC73B_2000,
        buffer_ids.len(),
        texture_ids.len(),
    );

    for phase in [&small, &large] {
        eprintln!(
            "c73b phase={} live_buffers={} live_textures={} median_submit_us={} \
             p95_submit_us={} registrations={} reg_per_s={:.1} residency_ms={} \
             submit_hold_ms={} encode_ms={} backpressure_ms={}",
            phase.label,
            phase.live_buffers,
            phase.live_textures,
            phase.median.as_micros(),
            phase.p95.as_micros(),
            phase.registrations,
            phase.throughput,
            phase.residency_ms,
            phase.submit_hold_ms,
            phase.encode_ms,
            phase.backpressure_ms,
        );
    }
    eprintln!(
        "c73b verdict throughput_large_over_small={:.3} median_large_over_small={:.3} \
         residency_share_large_pct={}",
        large.throughput / small.throughput,
        large.median.as_secs_f64() / small.median.as_secs_f64(),
        if large.submit_hold_ms == 0 {
            0
        } else {
            large.residency_ms * 100 / large.submit_hold_ms
        },
    );

    // The steady-state hold must be bounded, not proportional to the live set.
    assert!(
        large.median <= LARGE_MEDIAN_HOLD_CEILING,
        "the large-set median submission held the state lock for {} us, over the {} us gate",
        large.median.as_micros(),
        LARGE_MEDIAN_HOLD_CEILING.as_micros()
    );
    assert!(
        large.throughput > 1.0,
        "registration throughput collapsed to {:.2}/s with the large working set",
        large.throughput
    );
}
