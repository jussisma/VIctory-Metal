//! Cycle 73: the world-load registration burst is measured, not guessed.
//!
//! Boot `c72-armed5` wedged on frame 3413 for 30.2 s while 130 first binds
//! waited 100-584 ms each inside `register_native`. The host's own attribution
//! named `state_lock` as the dominant waiting term (160,966 ms of 191,766 ms
//! across the boot). This harness measures the same host registration path on
//! real Metal, in two bursts that mirror that load:
//!
//! 1. **reuse burst** — one compute pipeline is registered, then the identical
//!    content is registered `REUSE_BURST` more times. Every repetition takes
//!    the device state lock and resolves the content key in the registry
//!    (the `state_lock`/`reuse_by_key` path), with no Metal compile in the
//!    measurement. This is the path the Cycle 73 registry change narrows.
//! 2. **distinct burst** — `DISTINCT_BURST` pipelines with distinct content are
//!    registered from four guest-shaped threads, so a real world-load fan-out
//!    is exercised end to end (translation misses, compiles and inserts).
//!
//! What this does **not** measure: the title's own command-list recording, the
//! IPC round trip, or a render submission competing for the same state lock.
//! The numbers here are the host registry cost alone, in the same process and
//! the same harness, before and after the Cycle 73 change.
//!
//! Run under the repository GPU lock:
//! ```text
//! .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c73_load_budget_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{FunctionRole, StageLibrary};

/// Re-registrations of one already-compiled content key.
const REUSE_BURST: usize = 512;
/// Distinct compute pipelines registered from `DISTINCT_THREADS` threads.
const DISTINCT_BURST: usize = 128;
const DISTINCT_THREADS: usize = 4;

/// Generous ceilings: this test fails only on a pathological regression, and
/// the measured numbers are printed for the report. It is not a latency SLO.
const REUSE_CEILING_MS: u128 = 20_000;
const DISTINCT_CEILING_MS: u128 = 30_000;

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
    let source = dir.join("c73.metal");
    let air = dir.join("c73.air");
    let library = dir.join("c73.metallib");
    fs::write(
        &source,
        r#"
#include <metal_stdlib>
using namespace metal;

kernel void c73_kernel(device uint* out [[buffer(0)]],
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

fn median_p95(mut samples: Vec<u128>) -> (u128, u128) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95).div_ceil(100).saturating_sub(1)];
    (median, p95)
}

/// The process-wide `registry` timing bucket as `(total_ms, max_ms, count)`.
fn registry_bucket() -> (u128, u128, u64) {
    let line = victory_metal::pipeline_timing::report();
    let field = line
        .split(';')
        .find_map(|part| part.trim().strip_prefix("registry="))
        .expect("the report carries the Cycle 73 registry bucket");
    let mut pieces = field.trim_end_matches(']').split('/');
    let total = pieces.next().and_then(|value| value.parse().ok()).unwrap_or(0);
    let max = pieces.next().and_then(|value| value.parse().ok()).unwrap_or(0);
    let count = pieces.next().and_then(|value| value.parse().ok()).unwrap_or(0);
    (total, max, count)
}

#[test]
fn a_world_load_registration_burst_stays_inside_its_budget() {
    let dir = TempDir::new("c73-load-budget");
    let library = compile_compute_metallib(dir.path());
    let stages = [StageLibrary {
        role: FunctionRole::Kernel,
        metallib: &library,
        entry: "c73_kernel",
    }];
    let transport = DirectMetalTransport::new().expect("Metal device should open");

    // --- 1. Reuse burst: the state-lock/registry path only. -----------------
    let registry_before = registry_bucket();
    let state = vec![0x73u8, 0x01, 0x02, 0x03];
    transport
        .register_content_hashed_compute_pipeline_stages(
            0xC73_0000,
            &stages,
            &state,
            PipelineAbi::default(),
        )
        .expect("the first registration compiles");
    let mut reuse_samples = Vec::with_capacity(REUSE_BURST);
    let reuse_started = Instant::now();
    for index in 0..REUSE_BURST {
        let handle = 0xC73_1000 + index as u64;
        let one = Instant::now();
        transport
            .register_content_hashed_compute_pipeline_stages(
                handle,
                &stages,
                &state,
                PipelineAbi::default(),
            )
            .expect("the identical content reuses the compiled pipeline");
        reuse_samples.push(one.elapsed().as_micros());
    }
    let reuse_total = reuse_started.elapsed();
    let (reuse_median, reuse_p95) = median_p95(reuse_samples);
    let reuse_us_per = reuse_total.as_micros() / REUSE_BURST as u128;
    let registry_after = registry_bucket();
    eprintln!(
        "c73 reuse_burst n={REUSE_BURST} total_ms={} us_per={reuse_us_per} \
         median_us={reuse_median} p95_us={reuse_p95} \
         registry_total_ms={} registry_max_ms={} registry_calls={}",
        reuse_total.as_millis(),
        registry_after.0.saturating_sub(registry_before.0),
        registry_after.1,
        registry_after.2.saturating_sub(registry_before.2),
    );
    assert!(
        reuse_total < Duration::from_millis(REUSE_CEILING_MS as u64),
        "the reuse burst took {} ms, over the {REUSE_CEILING_MS} ms ceiling",
        reuse_total.as_millis()
    );

    // --- 2. Distinct burst: a four-thread registration fan-out. -------------
    let next = AtomicU64::new(1);
    let failures = AtomicU64::new(0);
    let created = AtomicU64::new(0);
    let distinct_started = Instant::now();
    std::thread::scope(|scope| {
        for thread in 0..DISTINCT_THREADS {
            let transport = &transport;
            let stages = &stages;
            let next = &next;
            let failures = &failures;
            let created = &created;
            scope.spawn(move || {
                let per_thread = DISTINCT_BURST / DISTINCT_THREADS;
                for slot in 0..per_thread {
                    // A short distinct state makes every pipeline a separate
                    // content key, exactly as the load's per-pipeline state does.
                    let state = vec![thread as u8, slot as u8, 0x73, 0x5a];
                    let handle = 0xC73_2000 + next.fetch_add(1, Ordering::Relaxed);
                    match transport.register_content_hashed_compute_pipeline_stages(
                        handle,
                        stages,
                        &state,
                        PipelineAbi::default(),
                    ) {
                        Ok(()) => {
                            created.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(error) => {
                            if failures.fetch_add(1, Ordering::Relaxed) < 4 {
                                eprintln!("c73 distinct registration refused: {error}");
                            }
                        }
                    }
                }
            });
        }
    });
    let distinct_total = distinct_started.elapsed();
    eprintln!(
        "c73 distinct_burst n={DISTINCT_BURST} threads={DISTINCT_THREADS} \
         created={} failed={} total_ms={}",
        created.load(Ordering::Relaxed),
        failures.load(Ordering::Relaxed),
        distinct_total.as_millis()
    );
    assert_eq!(
        failures.load(Ordering::Relaxed),
        0,
        "every distinct compute pipeline must register"
    );
    assert!(
        distinct_total < Duration::from_millis(DISTINCT_CEILING_MS as u64),
        "the distinct burst took {} ms, over the {DISTINCT_CEILING_MS} ms ceiling",
        distinct_total.as_millis()
    );
}
