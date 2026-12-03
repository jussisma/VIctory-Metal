//! C78: a submission never waits for another thread's pipeline compile.
//!
//! A colour-format variant used to be compiled inside `prepare_v3`, i.e. while
//! `DirectMetalTransport::state` was held, so a submit that merely bound an
//! already-compiled pipeline queued behind every unrelated variant compile.
//!
//! This test makes the compile deterministically slow through the env-gated
//! `VICTORY_METAL_TEST_COMPILE_DELAY_MS` hook (never armed in production) and
//! checks both the wall time and the device-state lock wait of a submit+present
//! that needs no compile while eight other threads compile their own variants:
//!
//! * fixed code: the eight compiles run with the state lock released, so the
//!   probe submission acquires the lock in well under 5 ms;
//! * base revision: each compile holds the state lock for the hook delay, so
//!   the probe submission waits hundreds of milliseconds.
//!
//! Clean room: synthetic MSL and fixed numbers only.
//!
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c78_pso_decouple_gpu \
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
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureFormat, compile_test_hook_stats,
};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, Present,
    PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

const EDGE: u32 = 32;
const PAGE_BYTES: usize = 16 * 1024;
const TARGET: u64 = 0xC780_4001;
const SURFACE: u64 = 0xC780_4002;
const VERTICES: u64 = 0xC780_4010;
const PIPELINE_PROBE: u64 = 0xC780_4100;
const PIPELINE_WORKER_BASE: u64 = 0xC780_4200;
const WORKERS: usize = 8;
const ATTEMPTS: usize = 5;
/// The env-gated compile delay; must exceed the 5 ms assertion by a wide margin.
const COMPILE_DELAY_MS: u64 = 200;
const MAX_LOCK_WAIT: Duration = Duration::from_millis(5);
const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(120);

/// One vertex function and one fragment per pipeline entry: distinct entries
/// produce distinct content keys, so each worker compiles its own variant.
const MSL: &str = r#"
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

fragment float4 c78_frag0() { return float4(0.1, 0.0, 0.0, 1.0); }
fragment float4 c78_frag1() { return float4(0.2, 0.0, 0.0, 1.0); }
fragment float4 c78_frag2() { return float4(0.3, 0.0, 0.0, 1.0); }
fragment float4 c78_frag3() { return float4(0.4, 0.0, 0.0, 1.0); }
fragment float4 c78_frag4() { return float4(0.5, 0.0, 0.0, 1.0); }
fragment float4 c78_frag5() { return float4(0.6, 0.0, 0.0, 1.0); }
fragment float4 c78_frag6() { return float4(0.7, 0.0, 0.0, 1.0); }
fragment float4 c78_frag7() { return float4(0.8, 0.0, 0.0, 1.0); }
fragment float4 c78_frag_probe() { return float4(0.5, 0.25, 1.0, 1.0); }
"#;

const TRIANGLE: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
];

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

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.len);
        // SAFETY: the range was checked in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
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
            "victory-c78-pso-{label}-{}-{stamp}",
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

fn position_bytes(positions: &[[f32; 4]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(positions.len() * 16);
    for position in positions {
        for value in position {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

fn color(clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id: TARGET,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: clear,
    }
}

/// One single-attachment draw; `present` adds the frame-boundary command.
fn draw(sequence: u32, pipeline: u64, present: bool) -> SubmissionV3 {
    let mut commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![color([0.0, 0.0, 0.0, 1.0])],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(EDGE),
            height: f64::from(EDGE),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: EDGE,
            height: EDGE,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: VERTICES,
                generation: 1,
                offset: 0,
                stride: 16,
                length: 3 * 16,
            }],
        }),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    if present {
        commands.push(CommandV3::Present(Present {
            surface_id: SURFACE,
            sync_interval: 0,
        }));
    }
    SubmissionV3 {
        sequence,
        list: None,
        commands,
    }
}

fn register_pipeline(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    fragment: &str,
    format: TextureFormat,
) {
    let state = PipelineState {
        color_formats: vec![format],
        depth_format: None,
        fragment_entry: Some(fragment.to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "c78_vertex",
            &state,
            victory_metal::macos::device::PipelineAbi::default(),
        )
        .expect("the test pipeline registers");
}

#[test]
fn a_submit_of_an_already_compiled_pipeline_does_not_wait_for_a_compile() {
    // SAFETY: single-threaded test setup; no other thread reads the environment
    // concurrently.
    unsafe {
        std::env::set_var("VICTORY_METAL_STATE_LOCK_PROBE", "1");
        std::env::set_var(
            "VICTORY_METAL_TEST_COMPILE_DELAY_MS",
            COMPILE_DELAY_MS.to_string(),
        );
    }
    let _watchdog = Watchdog::arm("c78_pso_decouple");
    let dir = TempDir::new("decouple");
    let Some(library) = compile_metallib(dir.path(), "c78_decouple", MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the proof did not run");
        return;
    };

    let transport = Arc::new(DirectMetalTransport::new().expect("this proof needs a Metal device"));
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Bgra8Unorm)
        .expect("render target");
    let registered = transport
        .register_render_target(&target)
        .expect("target registers");
    transport
        .register_present_surface(SURFACE, &target)
        .expect("present surface registers");
    let mut allocations = HashMap::from([((TARGET, 1), VmBufferId(registered.0))]);
    let mut vertices = HostPage::zeroed(PAGE_BYTES);
    vertices.write(0, &position_bytes(&TRIANGLE));
    // SAFETY: the page is 16 KiB aligned and outlives every submission and the
    // transport, which is the documented zero-copy contract.
    let vertex_id = unsafe { transport.register_zerocopy(vertices.ptr.cast::<u8>(), vertices.len) }
        .expect("vertex page registers");
    allocations.insert((VERTICES, 1), VmBufferId(vertex_id.0));

    // All pipelines register before the measured phase; each registration takes
    // the hook delay once. The probe declares the pass's own format, so binding
    // it needs no variant compile at all.
    register_pipeline(
        &transport,
        &library,
        PIPELINE_PROBE,
        "c78_frag_probe",
        TextureFormat::Bgra8Unorm,
    );
    for worker in 0..WORKERS {
        register_pipeline(
            &transport,
            &library,
            PIPELINE_WORKER_BASE + worker as u64,
            &format!("c78_frag{worker}"),
            TextureFormat::Rgba8Unorm,
        );
    }
    transport
        .submit_v3(&draw(1, PIPELINE_PROBE, true), &allocations)
        .expect("the probe pipeline encodes");
    transport.wait_for_gpu().expect("GPU drains");

    // Eight threads each need a colour-format variant (declared Rgba8Unorm, pass
    // Bgra8Unorm), so each pays the hook delay inside `binary_archive::compile`.
    let mut workers = Vec::new();
    for worker in 0..WORKERS {
        let transport = Arc::clone(&transport);
        let allocations = allocations.clone();
        let pipeline = PIPELINE_WORKER_BASE + worker as u64;
        workers.push(std::thread::spawn(move || {
            transport.submit_v3(&draw(100 + worker as u32, pipeline, false), &allocations)
        }));
    }
    let hook_deadline = Instant::now() + Duration::from_secs(5);
    while compile_test_hook_stats().1 == 0 {
        assert!(
            Instant::now() < hook_deadline,
            "no worker reached the compile hook; the delay was not armed"
        );
        std::thread::sleep(Duration::from_millis(1));
    }

    // Measure a submit+present of the already-compiled pipeline. The first
    // attempt is decisive: it starts while a worker is still inside the compile
    // hook, so on the base revision it blocks behind that worker's state lock
    // for the whole hook delay. Later attempts are reported only.
    let mut first_wall = Duration::MAX;
    let mut first_lock = Duration::MAX;
    let mut attempts = Vec::new();
    for attempt in 0..ATTEMPTS {
        let before = state_lock_wait_stats().total_us;
        let started = Instant::now();
        let reply = transport
            .submit_v3(
                &draw(200 + attempt as u32, PIPELINE_PROBE, true),
                &allocations,
            )
            .expect("the probe submission encodes");
        let wall = started.elapsed();
        let lock = Duration::from_micros(state_lock_wait_stats().total_us.saturating_sub(before));
        if attempt == 0 {
            first_wall = wall;
            first_lock = lock;
        }
        attempts.push((wall, lock));
        assert_eq!(reply.status, ReplyStatus::Ok);
    }

    for worker in workers {
        worker
            .join()
            .expect("a worker joins")
            .expect("a worker submission encodes");
    }
    transport.wait_for_gpu().expect("GPU drains");
    drop(vertices);

    assert!(
        first_lock < MAX_LOCK_WAIT,
        "probe waited {first_lock:?} for the device state lock while {WORKERS} variants compiled"
    );
    assert!(
        first_wall < MAX_LOCK_WAIT,
        "probe submit+present took {first_wall:?} while {WORKERS} variants compiled"
    );
    eprintln!(
        "c78pso verdict: compile_delay_ms={COMPILE_DELAY_MS} workers={WORKERS} \
         probe_wall_us={} probe_lock_wait_us={} attempts={:?} hook={:?}",
        first_wall.as_micros(),
        first_lock.as_micros(),
        attempts
            .iter()
            .map(|(wall, lock)| (wall.as_micros(), lock.as_micros()))
            .collect::<Vec<_>>(),
        compile_test_hook_stats(),
    );
}
