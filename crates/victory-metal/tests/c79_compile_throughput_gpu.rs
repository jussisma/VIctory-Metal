//! C79: concurrent pipeline registrations use the machine's compile capacity.
//!
//! `c78-armed1` waited 215.5 s in the compile gate at `cap = 4` (max single
//! wait 1.75 s) and 123.2 s in a 32-way shard mutex that was held across the
//! gate wait. Cycle 79 derives the cap from `available_parallelism` (four to
//! twelve) and replaces the shard mutex with a per-key in-flight set.
//!
//! Both properties are made falsifiable with the env-gated
//! `VICTORY_METAL_TEST_COMPILE_DELAY_MS` hook (never armed in production):
//!
//! * twelve registrations of twelve *distinct* keys, each compile held for the
//!   hook delay, finish in about one delay when the cap admits twelve; at the
//!   old cap of four they need at least three rounds;
//! * six registrations of the *same* key compile exactly once: the per-key
//!   set makes the others wait and reuse the finished entry.
//!
//! Clean room: synthetic MSL and fixed numbers only.
//!
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c79_compile_throughput_gpu \
//!   -- --test-threads=1 --include-ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage, PipelineState, StageLibrary, TextureFormat, compile_gate_report,
    compile_test_hook_stats,
};

const COMPILE_DELAY_MS: u64 = 200;
const DISTINCT: usize = 12;
const SAME_KEY: usize = 6;

fn msl() -> String {
    let mut source = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct VOut { float4 position [[position]]; };\n\
         vertex VOut c79_vertex(uint vid [[vertex_id]]) {\n\
           VOut out; out.position = float4(float(vid & 1), float(vid >> 1), 0.0, 1.0);\n\
           return out;\n}\n",
    );
    for index in 0..DISTINCT {
        source.push_str(&format!(
            "fragment float4 c79_fragment_{index}() {{ return float4({}.0 / 16.0, 0.0, 0.0, 1.0); }}\n",
            index + 1
        ));
    }
    source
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
            "victory-c79-compile-{label}-{}-{stamp}",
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

fn compile_metallib(dir: &Path, source_text: &str) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join("c79.metal");
    let air = dir.join("c79.air");
    let library = dir.join("c79.metallib");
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

fn register(transport: &DirectMetalTransport, library: &[u8], handle: u64, fragment: &str) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some(fragment.to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    let stages = [
        StageLibrary {
            role: FunctionRole::Vertex,
            metallib: library,
            entry: "c79_vertex",
        },
        StageLibrary {
            role: FunctionRole::Fragment,
            metallib: library,
            entry: fragment,
        },
    ];
    transport
        .register_content_hashed_graphics_pipeline_stages(
            handle,
            &stages,
            &state,
            PipelineAbi::default(),
        )
        .expect("the test pipeline registers");
}

/// Runs `count` registrations at once (released by one barrier) and returns
/// the wall time from release to the last completion.
fn register_concurrently(
    transport: &Arc<DirectMetalTransport>,
    library: &Arc<Vec<u8>>,
    handles: Vec<(u64, String)>,
) -> Duration {
    let barrier = Arc::new(Barrier::new(handles.len() + 1));
    let threads: Vec<_> = handles
        .into_iter()
        .map(|(handle, fragment)| {
            let (transport, library, barrier) = (
                Arc::clone(transport),
                Arc::clone(library),
                Arc::clone(&barrier),
            );
            std::thread::spawn(move || {
                barrier.wait();
                register(&transport, &library, handle, &fragment);
            })
        })
        .collect();
    barrier.wait();
    let started = Instant::now();
    for thread in threads {
        thread.join().expect("a registration thread panicked");
    }
    started.elapsed()
}

#[test]
fn distinct_keys_compile_side_by_side_and_one_key_compiles_once() {
    // SAFETY: single-threaded test setup before any compile reads the hook.
    unsafe {
        std::env::set_var(
            "VICTORY_METAL_TEST_COMPILE_DELAY_MS",
            COMPILE_DELAY_MS.to_string(),
        );
    }
    let dir = TempDir::new("lib");
    let Some(library) = compile_metallib(dir.path(), &msl()) else {
        println!("c79compile verdict: skipped (no metal toolchain)");
        return;
    };
    let library = Arc::new(library);
    let transport = Arc::new(DirectMetalTransport::new().expect("Metal device should open"));

    // Distinct keys: one compile each, side by side up to the cap.
    let before = compile_gate_report();
    let (entered_before, _) = compile_test_hook_stats();
    let handles = (0..DISTINCT)
        .map(|index| (0xC790_0100 + index as u64, format!("c79_fragment_{index}")))
        .collect();
    let wall = register_concurrently(&transport, &library, handles);
    let after = compile_gate_report();
    let (entered_after, _) = compile_test_hook_stats();
    let cap = after.cap;
    let rounds = DISTINCT.div_ceil(cap.min(DISTINCT)) as u32;
    let parallelism = std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get);
    println!(
        "c79compile distinct: parallelism={parallelism} cap={cap} peak_active={} \
         compiles={} wall_ms={} rounds_expected={rounds} delay_ms={COMPILE_DELAY_MS}",
        after.peak_active,
        entered_after - entered_before,
        wall.as_millis(),
    );
    assert!(
        entered_after - entered_before >= DISTINCT,
        "every distinct key compiled: {}",
        entered_after - entered_before
    );
    assert!(after.peak_active <= cap, "the gate never exceeded its cap");
    assert_eq!(
        after.violations, before.violations,
        "no admission past the cap"
    );
    assert_eq!(
        after.libraries_outside_session, before.libraries_outside_session,
        "no stage library was loaded outside a compile session"
    );
    if parallelism >= 16 {
        assert!(
            cap >= 12,
            "a 16-thread machine derives a cap of twelve, not {cap}"
        );
        assert!(
            after.peak_active >= DISTINCT.min(cap),
            "twelve distinct keys were inside the compiler at once: peak_active={}",
            after.peak_active
        );
        // The old cap of four needs three 200 ms rounds for twelve compiles.
        assert!(
            wall < Duration::from_millis(COMPILE_DELAY_MS * 3),
            "twelve distinct registrations took {} ms; at cap 4 they need >= 600 ms",
            wall.as_millis()
        );
    }

    // One key from six threads: compiled exactly once, the rest reuse it.
    let (entered_before, _) = compile_test_hook_stats();
    let fragment = "c79_fragment_0".to_string();
    let same: Vec<_> = (0..SAME_KEY)
        .map(|index| (0xC790_0200 + index as u64, fragment.clone()))
        .collect();
    // The distinct pass above registered this key already; a fresh transport
    // gives it a fresh registry so the first of the six really compiles.
    let fresh = Arc::new(DirectMetalTransport::new().expect("Metal device should open"));
    let wall = register_concurrently(&fresh, &library, same);
    let (entered_after, _) = compile_test_hook_stats();
    println!(
        "c79compile same_key: registrations={SAME_KEY} compiles={} wall_ms={}",
        entered_after - entered_before,
        wall.as_millis()
    );
    assert_eq!(
        entered_after - entered_before,
        1,
        "six registrations of one key share one compile"
    );
    println!("c79compile verdict: pass");
}
