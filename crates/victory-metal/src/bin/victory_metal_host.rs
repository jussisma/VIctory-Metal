//! Standalone ARM64 `victory-metal-host` daemon (ADR-016).
//!
//! The daemon owns one shared [`victory_metal::DirectMetalTransport`] and one
//! [`victory_metal::ipc_host::IpcHost`] session per accepted loopback
//! connection (ADR-041). A guest started with `VICTORY_BACKEND=metal`
//! auto-connects to the loopback listener, authenticates with the shared
//! secret, registers its file-backed allocations and submits Wire v3 work
//! directly to the native Metal device. No Wine, D3D12 or D3DMetal component is
//! loaded or required: the only native libraries touched are Metal and the C
//! runtime, and startup refuses to continue if a D3DMetal image is already
//! mapped into the process.
//!
//! # Startup contract
//!
//! On success the daemon prints exactly one machine-readable banner line,
//! flushed before it accepts:
//!
//! ```text
//! victory-metal-host: ready port=<n> pid=<pid> compute_pipeline=<id> graphics_pipeline=<id>[ window=WxH] headless=<0|1>
//! ```
//!
//! The pipeline ids are `0` unless the built-in pipelines were registered
//! (`--frame-gate` or `--aaa-frame`). `window=` is present only when a native
//! window was opened; `headless=1` then means no window was opened. Both are
//! appended after the original fields, so existing `key=value` parsers keep
//! working.
//!
//! A failure prints exactly one `victory-metal-host: error <reason>` line and
//! exits non-zero. Usage errors exit `2`; runtime failures exit `1`.
//!
//! # CLI
//!
//! ```text
//! victory-metal-host --secret-hex <64 hex> [--port <0|n>] [--once]
//!                    [--frame-gate] [--aaa-frame] [--window|--headless]
//!                    [--telemetry-json <path>] [--share-dir <path>] [--help]
//! ```
//!
//! `--port 0` selects an ephemeral loopback port. `--once` serves one session
//! and exits, which is what the launcher and the tests use. Without `--once`
//! the daemon keeps accepting sessions, each on its own thread with a fresh
//! sequence space and allocation registry, up to
//! [`MAX_CONCURRENT_SESSIONS`] at once. The guest's render connection and its
//! dedicated pipeline-translation connection are therefore both served; every
//! session shares the one native device and the content-pipeline handle space.
//!
//! The share directory is launcher-owned and holds the allocation `.bin` files,
//! the optional `gpu-fence.v1.page`, and the `--frame-gate` pipeline ids. It is
//! taken from `--share-dir` or `VICTORY_METAL_SHARE_DIR`; with neither the
//! daemon creates a private `0700` directory under the system temporary
//! directory and removes it on exit.
//!
//! # `--frame-gate` and `--aaa-frame`
//!
//! Both modes compile the synthetic compute kernel and the MRT+depth graphics
//! pair before the banner is printed, register them on the native transport and
//! publish their ids in the banner. They are also written to
//! `<share>/victory-metal-host.compute.id` and
//! `<share>/victory-metal-host.graphics.id` (`id=<n>\n`) for launchers that
//! poll files. The shaders are validation scaffolding, not the production
//! shader design.
//!
//! `--aaa-frame` additionally lets the daemon report the AAA frame outcome in
//! telemetry: the reply status of the last submission containing a render pass
//! (`graphics_status`), of the last submission containing a `Present`
//! (`present_status`), and the FNV-1a 64 checksum of the registered present
//! texture read back as RGBA8 (`present_checksum`). The texture and surface are
//! registered by the authenticated guest through IPC kinds 8 and 9; the daemon
//! never guesses a texture handle.
//!
//! # Telemetry
//!
//! With `--telemetry-json <path>` the daemon writes one JSON object on
//! shutdown: submission and frame counts, frame-time `p50_ms`/`p95_ms`/
//! `p99_ms`, sustained `fps`, the unsupported-opcode histogram,
//! `graphics_status`, `present_status`, `present_checksum`,
//! `last_error` (the last bounded GPU/protocol refusal reason, or `null`),
//! `d3dmetal_fallback_count` (always `0` on this path), the observed D3DMetal
//! image list, and `frame_probe`. `frame_probe` is `null` unless
//! `VICTORY_METAL_FRAME_PROBE` opts into the presented-frame probe
//! (`=1`); it then reports the probe's whole last-sample record:
//! `sampled_frames`, `probe_pixels`, `last_sampled_frame`, `non_black_pixels`,
//! `unique_luma_buckets`, `uniform_color` (a name, or `null` before any
//! sample), `nonzero_bytes`, `frame_crc`, `sample_cost_us`, `dropped_samples`,
//! `fallback_clear`, `probe_every` and a named `failure` — so a later cycle
//! reads the probe from telemetry.json alone instead of parsing host.log. The
//! object has that same key set when the probe was opted into but never
//! sampled (`failure: "probe_not_sampled"`). A write failure is reported,
//! never silently ignored.
//!
//! Session counters are copied from `IpcHost::session_stats()` after
//! `serve_once` returns, so an abnormal disconnect still reports how many
//! submissions the host answered. A GPU `ExecutionFailed` is an ordinary reply
//! and keeps the daemon serving. With concurrent sessions a transport/protocol
//! failure ends only that connection; it is logged and kept in `last_error`,
//! while `--once` still exits non-zero for its single session.

#![cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

const USAGE: &str = "\
usage: victory-metal-host (--secret-hex <hex> | --secret-file <path>) [options]

  --port <port>              loopback port, 0 selects an ephemeral port (default 0)
  --secret-hex <hex>         exactly 32 secret bytes as 64 hex characters
  --secret-file <path>       raw 32 bytes, or 64 hex characters with whitespace
  --share-dir <path>         launcher-owned private directory
                             (otherwise VICTORY_METAL_SHARE_DIR, otherwise a
                             private temporary directory)
  --once                     serve exactly one session, then exit
  --frame-gate               compile and publish the built-in compute and
                             MRT+depth graphics pipeline ids before the banner
  --aaa-frame                like --frame-gate, and report graphics/present
                             status plus the present texture checksum
  --window                   open an NSWindow and present the registered
                             surface with a CAMetalLayer (also enabled by
                             VICTORY_METAL_WINDOW=1 or <width>x<height>)
  --headless                 force headless presentation (the default), even if
                             VICTORY_METAL_WINDOW is set; conflicts with --window
  --telemetry-json <path>    write session telemetry JSON on shutdown
  -h, --help

The daemon binds 127.0.0.1 only and never requires Wine, D3D12 or D3DMetal.
";

/// Synthetic compute kernel shared with `metal-worker --frame-gate`.
const BOOTSTRAP_ENTRY: &str = "vm_ipc_bootstrap_mul_add";
const BOOTSTRAP_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void vm_ipc_bootstrap_mul_add(device uint *data [[buffer(0)]],
                                     uint tid [[thread_position_in_grid]]) {
    data[tid] = data[tid] * 3u + 7u;
}
"#;

/// Synthetic MRT+depth graphics pair used by the AAA frame gate.
///
/// Two RGBA8 colour attachments and one D32F depth attachment. The vertex
/// stage reads two RGBA tints from the root-constants slot bound by
/// `SetRootConstants(slot 0)` and forwards them as varyings, because the
/// non-ABI graphics path binds root constants to the vertex stage only.
const FRAME_GFX_VERTEX: &str = "vm_frame_vertex";
const FRAME_GFX_FRAGMENT: &str = "vm_frame_fragment";
const FRAME_GFX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
    float4 color0;
    float4 color1;
};

struct MrtOut {
    float4 a [[color(0)]];
    float4 b [[color(1)]];
};

vertex VOut vm_frame_vertex(uint vid [[vertex_id]],
                            constant float4 *colors [[buffer(0)]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    out.color0 = colors[0];
    out.color1 = colors[1];
    return out;
}

fragment MrtOut vm_frame_fragment(VOut in [[stage_in]]) {
    MrtOut out;
    out.a = in.color0;
    out.b = in.color1;
    return out;
}
"#;

/// Exact colour formats of the built-in AAA graphics pipeline.
///
/// Only the macOS daemon compiles Metal pipelines; the Windows target links the
/// binary but cannot construct these formats.
#[cfg(target_os = "macos")]
const FRAME_COLOR_FORMATS: [PixelFormat; 2] = [PixelFormat::Rgba8Unorm, PixelFormat::Rgba8Unorm];
/// Exact depth format of the built-in AAA graphics pipeline.
#[cfg(target_os = "macos")]
const FRAME_DEPTH_FORMAT: PixelFormat = PixelFormat::Depth32Float;

/// File names the `--frame-gate` pipeline ids are published under.
const COMPUTE_PIPELINE_FILE: &str = "victory-metal-host.compute.id";
const GRAPHICS_PIPELINE_FILE: &str = "victory-metal-host.graphics.id";

/// Per-read/per-write timeout of one authenticated session. A guest that stops
/// talking cannot pin the daemon forever.
const SESSION_IO_TIMEOUT: Duration = Duration::from_secs(30);
/// Bounded concurrent sessions (ADR-041, Cycle 61).
///
/// One render peer, five first-bind sockets and six prewarm workers (Cycle 52),
/// then eight shader-translation connections (Cycle 61), then eight async
/// graphics first-bind workers (Cycle 79). The guest's socket counts are
/// `victory_gpu::native_metal::client::{PIPELINE_SOCKETS,
/// SHADER_TRANSLATE_SOCKETS}`; the host cannot name those constants, so the
/// numbers are asserted here and must be raised with them. The accept loop
/// admits an extra session only while `extras + 1 < MAX`, so the bound is one
/// above the extra-session count.
const MAX_CONCURRENT_SESSIONS: usize = 32;
/// The guest's 19 pipeline sockets, its 8 translation connections and the
/// render session.
const _: () = assert!(MAX_CONCURRENT_SESSIONS > 1 + 5 + 6 + 8 + 8);

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    eprintln!("victory-metal-host: error the native host is only available on ARM64 macOS");
    ExitCode::from(2)
}

/// Default filter for the host's own subscriber.
///
/// Errors only. This layer logs a GPU command-buffer failure, a refusal or an
/// invariant break at `error!`; anything chattier is opt-in through
/// `VICTORY_LOG`, exactly like [`victory_core::logging`] does for the other
/// binaries. A boot runs ~114,000 submissions, so a per-submission `info!`
/// default would cost more than it reports.
#[cfg(target_os = "macos")]
const TELEMETRY_DEFAULT_FILTER: &str = "error";

/// The filter this process installs, from `VICTORY_LOG` then `RUST_LOG`.
///
/// An unset, empty or unparsable value falls back to
/// [`TELEMETRY_DEFAULT_FILTER`]: a typo in the environment must not be able to
/// silence the diagnostics that explain a failed boot.
#[cfg(target_os = "macos")]
fn telemetry_filter_from(
    victory_log: Option<&str>,
    rust_log: Option<&str>,
) -> tracing_subscriber::EnvFilter {
    let configured = victory_log
        .filter(|value| !value.trim().is_empty())
        .or(rust_log.filter(|value| !value.trim().is_empty()));
    match configured {
        Some(value) => tracing_subscriber::EnvFilter::try_new(value)
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(TELEMETRY_DEFAULT_FILTER)),
        None => tracing_subscriber::EnvFilter::new(TELEMETRY_DEFAULT_FILTER),
    }
}

/// Installs the process-wide tracing subscriber.
///
/// Cycle 70: this crate is the only one that never installed one, so every
/// `tracing::error!` it emits — the asynchronous command-buffer failure record
/// included — was written into nothing and a real boot could not name the
/// command buffer that failed. `try_init` is used so a caller that already
/// installed a subscriber (a test harness, an embedding app) keeps its own; the
/// result is deliberately ignored.
#[cfg(target_os = "macos")]
fn init_telemetry() {
    use tracing_subscriber::layer::SubscriberExt as _;
    use tracing_subscriber::util::SubscriberInitExt as _;

    let filter = telemetry_filter_from(
        env::var("VICTORY_LOG").ok().as_deref(),
        env::var("RUST_LOG").ok().as_deref(),
    );
    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(io::stderr),
        )
        .try_init();
}

#[cfg(target_os = "macos")]
fn main() -> ExitCode {
    init_telemetry();
    match parse_args() {
        Ok(None) => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(reason) => {
                // One line only: the launcher parses this as the failure.
                eprintln!("victory-metal-host: error {}", one_line(&reason));
                ExitCode::from(1)
            }
        },
        Err(reason) => {
            eprintln!("victory-metal-host: error {}", one_line(&reason));
            print!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(target_os = "macos")]
fn parse_args() -> Result<Option<Args>, String> {
    let mut port = 0u16;
    let mut secret = None;
    let mut secret_source: Option<&'static str> = None;
    let mut share_dir = None;
    let mut once = false;
    let mut frame_gate = false;
    let mut aaa_frame = false;
    let mut window = false;
    let mut headless = false;
    let mut telemetry_json = None;

    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "-h" | "--help" => return Ok(None),
            "--port" => {
                let value = next_value(&mut args, "--port")?;
                port = value
                    .parse()
                    .map_err(|_| format!("invalid --port value `{value}`"))?;
            }
            "--secret-hex" => {
                if secret_source.is_some() {
                    return Err("give exactly one of --secret-hex or --secret-file".to_string());
                }
                let value = next_value(&mut args, "--secret-hex")?;
                secret = Some(HostSecret::from_hex(&value).map_err(|error| error.to_string())?);
                secret_source = Some("--secret-hex");
            }
            "--secret-file" => {
                if secret_source.is_some() {
                    return Err("give exactly one of --secret-hex or --secret-file".to_string());
                }
                let value = next_value(&mut args, "--secret-file")?;
                secret = Some(read_secret_file(&value)?);
                secret_source = Some("--secret-file");
            }
            "--share-dir" => {
                share_dir = Some(PathBuf::from(next_value(&mut args, "--share-dir")?));
            }
            "--once" => once = true,
            "--frame-gate" => frame_gate = true,
            "--aaa-frame" => {
                aaa_frame = true;
                frame_gate = true;
            }
            "--window" => window = true,
            "--headless" => headless = true,
            "--telemetry-json" => {
                telemetry_json = Some(PathBuf::from(next_value(&mut args, "--telemetry-json")?));
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let secret = secret.ok_or("missing --secret-hex or --secret-file")?;
    let share_dir = share_dir.or_else(|| {
        env::var_os("VICTORY_METAL_SHARE_DIR")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    });

    if window && headless {
        return Err("--window conflicts with --headless".to_string());
    }

    // `--headless` is explicit and wins over `VICTORY_METAL_WINDOW`; otherwise
    // `--window` opens the default geometry, and `VICTORY_METAL_WINDOW` may
    // still select a size. Without either flag, a window is opened only when
    // the environment asks for one, so the headless default is unchanged.
    let window = if headless {
        None
    } else {
        match (window, WindowConfig::from_env()) {
            (_, Some(Err(()))) => {
                return Err(format!(
                    "invalid {} value",
                    victory_metal::macos::window::WINDOW_ENV
                ));
            }
            (true, Some(Ok(config))) => Some(config),
            (true, None) => Some(WindowConfig::default()),
            (false, Some(Ok(config))) => Some(config),
            (false, None) => None,
        }
    };

    Ok(Some(Args {
        port,
        secret,
        share_dir,
        once,
        frame_gate,
        aaa_frame,
        window,
        telemetry_json,
    }))
}

#[cfg(target_os = "macos")]
fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

#[cfg(target_os = "macos")]
fn read_secret_file(path: &str) -> Result<HostSecret, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("cannot read secret file: {error}"))?;
    if bytes.len() == 32 {
        let mut secret = [0u8; 32];
        secret.copy_from_slice(&bytes);
        return Ok(HostSecret::new(secret));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| "secret file is neither 32 raw bytes nor hex text".to_string())?;
    HostSecret::from_hex(text).map_err(|error| error.to_string())
}

/// Collapses any embedded newline so a failure stays one line.
fn one_line(reason: &str) -> String {
    reason
        .replace(['\n', '\r'], " ")
        .trim()
        .trim_end_matches('.')
        .to_string()
}

#[cfg(target_os = "macos")]
use std::collections::{BTreeMap, HashMap};
#[cfg(target_os = "macos")]
use std::ffi::{CStr, c_char};
#[cfg(target_os = "macos")]
use std::fs::{self, OpenOptions};
#[cfg(target_os = "macos")]
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
#[cfg(target_os = "macos")]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
#[cfg(target_os = "macos")]
use std::process;
#[cfg(target_os = "macos")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(target_os = "macos")]
use std::sync::{Arc, Mutex};
#[cfg(target_os = "macos")]
use std::thread;
#[cfg(target_os = "macos")]
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[cfg(target_os = "macos")]
use victory_metal::fence_page::FencePageMapping;
#[cfg(target_os = "macos")]
use victory_metal::ipc_host::{
    BatchExecutor, HostSecret, IpcHost, PipelineStageLibrary, SessionStats,
};
#[cfg(target_os = "macos")]
use victory_metal::macos::device::PipelineAbi;
#[cfg(target_os = "macos")]
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat};
#[cfg(target_os = "macos")]
use victory_metal::macos::window::{NativeWindow, WindowConfig};
#[cfg(target_os = "macos")]
use victory_metal::wire::{Reply, ReplyStatus};
use victory_metal::wire_v3::{CommandV3, SubmissionV3};
#[cfg(target_os = "macos")]
use victory_metal::{DirectMetalTransport, MetalError, MetalTransport, VmBufferId, VmPipelineId};

#[cfg(target_os = "macos")]
struct Args {
    port: u16,
    secret: HostSecret,
    share_dir: Option<PathBuf>,
    once: bool,
    frame_gate: bool,
    aaa_frame: bool,
    window: Option<WindowConfig>,
    telemetry_json: Option<PathBuf>,
}

/// A launcher-owned or daemon-created share directory.
#[cfg(target_os = "macos")]
struct ShareDir {
    path: PathBuf,
    owned: bool,
}

#[cfg(target_os = "macos")]
impl Drop for ShareDir {
    fn drop(&mut self) {
        if self.owned {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(target_os = "macos")]
fn prepare_share(explicit: Option<PathBuf>) -> Result<ShareDir, String> {
    if let Some(path) = explicit {
        fs::create_dir_all(&path)
            .map_err(|error| format!("cannot create share dir {}: {error}", path.display()))?;
        let path = fs::canonicalize(&path)
            .map_err(|error| format!("cannot canonicalize share dir: {error}"))?;
        if !fs::metadata(&path)
            .map(|meta| meta.is_dir())
            .unwrap_or(false)
        {
            return Err(format!("share dir {} is not a directory", path.display()));
        }
        return Ok(ShareDir { path, owned: false });
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    let path = env::temp_dir().join(format!("victory-metal-host-{}-{nanos}", process::id()));
    fs::DirBuilder::new()
        .recursive(false)
        .mode(0o700)
        .create(&path)
        .map_err(|error| format!("cannot create a private share dir: {error}"))?;
    let path = fs::canonicalize(&path)
        .map_err(|error| format!("cannot canonicalize the share dir: {error}"))?;
    Ok(ShareDir { path, owned: true })
}

// Images mapped into this process whose name mentions D3DMetal.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> *const c_char;
}

#[cfg(target_os = "macos")]
fn d3dmetal_images() -> Vec<String> {
    let mut found = Vec::new();
    // SAFETY: `_dyld_image_count` and `_dyld_get_image_name` are documented
    // dyld introspection calls; the returned name pointer is NUL-terminated and
    // owned by dyld for the life of the process.
    unsafe {
        let count = _dyld_image_count();
        for index in 0..count {
            let name = _dyld_get_image_name(index);
            if name.is_null() {
                continue;
            }
            let name = CStr::from_ptr(name).to_string_lossy();
            let lower = name.to_ascii_lowercase();
            if lower.contains("d3dmetal") || lower.contains("metalirconverter") {
                found.push(name.into_owned());
            }
        }
    }
    found
}

#[cfg(target_os = "macos")]
struct Stats {
    sessions: u64,
    submissions: u64,
    frames: u64,
    refused: u64,
    frame_ms: Vec<f64>,
    unsupported: BTreeMap<String, u64>,
    allocations: usize,
    bytes_mapped: u64,
    pipelines: Vec<(String, u64)>,
    /// Reply status of the last submission that contained a render pass; -1
    /// until one is observed.
    graphics_status: i32,
    /// Reply status of the last submission that contained a `Present`; -1
    /// until one is observed.
    present_status: i32,
    /// Texture handle of the last registered present surface.
    present_texture_id: Option<u64>,
    /// FNV-1a 64 of the present texture read back as RGBA8.
    present_checksum: Option<u64>,
    /// Drawables presented by the opt-in native window.
    window_presented: u64,
    window_last_present: Option<Instant>,
    window_intervals_ms: Vec<f64>,
    /// Drawables acquired by the opt-in native window.
    window_drawables: u64,
    /// First native-window error, if any.
    window_error: Option<String>,
    /// Last bounded GPU/protocol refusal reason observed in this process.
    last_error: Option<String>,
    /// Host-translated stages per wire stage kind (vertex, pixel, mesh, object,
    /// compute).
    host_translated_stages: [u64; 5],
    /// Host-translated pipelines registered on the native device.
    host_pipeline_translations_ok: u64,
    /// Host-side translation or registration refusals.
    host_pipeline_translations_refused: u64,
    /// Stages answered from the host pool's disk cache.
    host_pipeline_cache_hits: u64,
    /// ADR-067 diag: compute translation/registration/dispatch counters,
    /// accumulated across sessions (Boot #38).
    compute: victory_metal::ipc_host::ComputeTelemetry,
    /// Cycle 22: every refused submission by fixed class and command family,
    /// accumulated across sessions.
    refusals: victory_metal::ipc_host::SubmissionRefusalTelemetry,
    /// Cycle 22: named classes of host pipeline-step refusals.
    pipeline_refusal_classes: BTreeMap<&'static str, u64>,
    /// Graphics pipelines whose descriptor came from the guest's `VMVD` v2
    /// layout (ADR-061).
    vertex_layout_guest: u64,
    /// Graphics pipelines that fell back to the vertex stage's `ISG1`
    /// signature because no guest layout was carried.
    vertex_layout_signature: u64,
    /// Guest slots whose stride was unknown when the layout was encoded; the
    /// host derived the packed stride for those slots only.
    vertex_layout_ia_stride_unknown: u64,
    /// Last bounded host-translation refusal reason.
    host_translation_reason: Option<String>,
    /// Kind 8 texture registrations refused by the host.
    texture_registration_refusals: u64,
    /// Cycle 84: title-memory map (wire kind 11) delivery, summed over
    /// sessions; gauges carry the latest session's value.
    title_map: TitleMapDelivery,
    /// Last bounded texture-registration refusal reason.
    texture_registration_reason: Option<String>,
    /// Shared translator-pool status: `ready`, `cache-only` or `skipped`.
    pool_status: &'static str,
    /// Shared translator-pool counters.
    pool: victory_metal::compiler_pool::PoolStats,
    /// ADR-053: exact encoded-work counters (process-wide, monotonic).
    draws_encoded: u64,
    draws_indexed_encoded: u64,
    dispatches_encoded: u64,
    mesh_dispatches_encoded: u64,
    indirect_encoded: u64,
    render_passes_encoded: u64,
    clear_ops_folded: u64,
    clear_ops_pass_load: u64,
    /// ADR-052: handle class of the last `UnknownHandle` refusal.
    unknown_handle_site: Option<String>,
    /// ADR-052: wire allocation id the last texture refusal named.
    unknown_handle_id: u64,
    /// Cycle 53: bounded per-bucket census of every refused buffer range. The
    /// key is `(site, why, allocation id, generation, offset, length)`; the
    /// value is the JSON object [`victory_metal::macos::device::buffer_range_miss_census_json`]
    /// renders, so a boot can never hide a second site behind the first.
    buffer_range_miss_census: String,
    /// ADR-051: MEMORY_SPACE parameters bound and bytes allocated.
    memory_space_bound: u64,
    memory_space_bytes: u64,
    /// ADR-051: root arguments refused by the (space, register, kind) resolver.
    abi_refusals: u64,
    /// Cycle 23B: plan entries whose declared identity the bound signature did
    /// not declare, rerouted through the deterministic root ladder.
    plan_fallbacks: u64,
    /// ADR-084: root-constants writes accepted inertly because the bound
    /// pipeline declares no constants parameter at all.
    inert_undeclared_constants: u64,
    /// Cycle 31B: every root-constants write, split into applied and dropped.
    root_constants_writes: u64,
    root_constants_applied: u64,
    root_constants_dropped_undeclared: u64,
    /// ADR-085: descriptor-table sets accepted inertly because the bound
    /// pipeline declares no table parameter of the wire kind at all.
    inert_undeclared_table_kind: u64,
    /// ADR-057: plan-less descriptor-table sets accepted inertly (heap-lowered).
    descriptor_table_inert: u64,
    /// ADR-057: descriptor-table sets naming a table the bound pipeline lacks.
    descriptor_table_stale: u64,
    /// Cycle 25: the bounded root-argument refusal/acceptance census (the peer
    /// of `descriptor_table_refusal_census`).
    root_argument_census: victory_metal::macos::trace::RootArgumentCensus,
    /// ADR-060: parameters title root writes bound (vs. zero defaults).
    abi_bound_parameters: u64,
    /// ADR-060: declared parameters filled with the zero default.
    abi_unbound_parameters: u64,
    /// ADR-060: bytes the title-written root arguments occupy.
    abi_bound_bytes: u64,
    /// ADR-060: persisted root arguments dropped on a pipeline change.
    abi_stale_parameters_dropped: u64,
}

#[cfg(target_os = "macos")]
impl Default for Stats {
    fn default() -> Self {
        Self {
            sessions: 0,
            submissions: 0,
            frames: 0,
            refused: 0,
            frame_ms: Vec::new(),
            unsupported: BTreeMap::new(),
            allocations: 0,
            bytes_mapped: 0,
            pipelines: Vec::new(),
            graphics_status: -1,
            present_status: -1,
            present_texture_id: None,
            present_checksum: None,
            window_presented: 0,
            window_last_present: None,
            window_intervals_ms: Vec::new(),
            window_drawables: 0,
            window_error: None,
            last_error: None,
            host_translated_stages: [0; 5],
            host_pipeline_translations_ok: 0,
            host_pipeline_translations_refused: 0,
            host_pipeline_cache_hits: 0,
            compute: victory_metal::ipc_host::ComputeTelemetry::default(),
            refusals: victory_metal::ipc_host::SubmissionRefusalTelemetry::default(),
            pipeline_refusal_classes: BTreeMap::new(),
            vertex_layout_guest: 0,
            vertex_layout_signature: 0,
            vertex_layout_ia_stride_unknown: 0,
            host_translation_reason: None,
            texture_registration_refusals: 0,
            texture_registration_reason: None,
            title_map: TitleMapDelivery::default(),
            pool_status: "skipped",
            pool: victory_metal::compiler_pool::PoolStats::default(),
            draws_encoded: 0,
            draws_indexed_encoded: 0,
            dispatches_encoded: 0,
            mesh_dispatches_encoded: 0,
            indirect_encoded: 0,
            render_passes_encoded: 0,
            clear_ops_folded: 0,
            clear_ops_pass_load: 0,
            unknown_handle_site: None,
            unknown_handle_id: 0,
            buffer_range_miss_census: "{\"total\": 0, \"distinct\": 0, \"overflow\": 0, \"buckets\": []}".to_string(),
            memory_space_bound: 0,
            memory_space_bytes: 0,
            abi_refusals: 0,
            plan_fallbacks: 0,
            inert_undeclared_constants: 0,
            root_constants_writes: 0,
            root_constants_applied: 0,
            root_constants_dropped_undeclared: 0,
            inert_undeclared_table_kind: 0,
            descriptor_table_inert: 0,
            descriptor_table_stale: 0,
            root_argument_census: victory_metal::macos::trace::RootArgumentCensus::default(),
            abi_bound_parameters: 0,
            abi_unbound_parameters: 0,
            abi_bound_bytes: 0,
            abi_stale_parameters_dropped: 0,
        }
    }
}

#[cfg(target_os = "macos")]
struct DaemonExecutor {
    transport: Arc<DirectMetalTransport>,
    stats: Arc<Mutex<Stats>>,
    window: Option<Arc<Mutex<NativeWindow>>>,
    /// Frames whose submissions carry the bounded audit (and therefore the
    /// scene probe's pass-target identities). A comma-separated list, so one
    /// boot can audit more than one frame; a single value is the historical
    /// form and still parses.
    audit_frames: Vec<u64>,
}

#[cfg(target_os = "macos")]
impl DaemonExecutor {
    fn new(
        transport: Arc<DirectMetalTransport>,
        stats: Arc<Mutex<Stats>>,
        window: Option<Arc<Mutex<NativeWindow>>>,
    ) -> Self {
        Self {
            transport,
            stats,
            window,
            audit_frames: std::env::var("VICTORY_METAL_FRAME_AUDIT")
                .ok()
                .map(|frames| {
                    frames
                        .split(',')
                        .filter_map(|frame| frame.trim().parse().ok())
                        .collect()
                })
                .unwrap_or_default(),
        }
    }

    /// Presents one frame on the opt-in native window.
    ///
    /// Only a successful submission whose command stream contains a `Present`
    /// reaches the window, and the drawable is acquired after the transport's
    /// submission has completed, so the registered surface is final. All
    /// AppKit/Metal calls stay on the main thread the daemon runs on.
    fn present_window_frame(&self, submission: &SubmissionV3, result: &Result<Reply, MetalError>) {
        let Some(window) = &self.window else {
            return;
        };
        let Some(surface_id) = submission
            .commands
            .iter()
            .find_map(|command| match command {
                CommandV3::Present(present) => Some(present.surface_id),
                _ => None,
            })
        else {
            return;
        };

        let mut window = window.lock().unwrap_or_else(|poison| poison.into_inner());
        window.pump_events();
        if !matches!(result, Ok(reply) if reply.status == ReplyStatus::Ok) {
            return;
        }

        let outcome = window
            .set_present_surface(&self.transport, surface_id)
            .and_then(|()| match window.next_drawable() {
                Some(_) => Ok(()),
                None => Err(victory_metal::macos::window::WindowError::Metal(
                    "CAMetalLayer.nextDrawable returned nil".to_string(),
                )),
            })
            .and_then(|()| window.present());
        let presented = window.presented();
        let drawables = window.drawable_serial();
        drop(window);

        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if presented > stats.window_presented {
            let now = Instant::now();
            if let Some(previous) = stats.window_last_present.replace(now) {
                stats.window_intervals_ms.push((now - previous).as_secs_f64() * 1_000.0);
            }
        }
        stats.window_presented = presented;
        stats.window_drawables = drawables;
        if stats.window_error.is_none() {
            if let Err(error) = outcome {
                stats.window_error = Some(error.to_string());
            }
        }
    }

    fn record(&self, started: Instant, result: &Result<Reply, MetalError>) {
        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // Submission/refusal counters are session-level (IpcHost::session_stats)
        // so they also reach telemetry when `serve_once` returns an error.
        match result {
            Ok(reply) if reply.status == ReplyStatus::Ok => {
                stats.frames += 1;
                stats
                    .frame_ms
                    .push(started.elapsed().as_secs_f64() * 1_000.0);
            }
            Ok(_) => {}
            Err(MetalError::NotSupported(message)) => {
                let key: String = message.chars().take(120).collect();
                *stats.unsupported.entry(key).or_default() += 1;
            }
            Err(_) => {}
        }
    }

    /// One version 3 execution, with the guest's root-argument plan when the
    /// submission carried one.
    fn run_v3(
        &self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        plan: Option<&victory_metal::root_arguments::RootParameterPlan>,
    ) -> Result<Reply, MetalError> {
        let started = Instant::now();
        let submit = || {
            DirectMetalTransport::submit_v3_with_root_plan(
                self.transport.as_ref(),
                submission,
                allocations,
                plan,
            )
        };
        // The frame number is the historical one the bounded audit uses: the
        // number of frames the native window has already presented. The C69
        // framegraph probe reuses it so `VICTORY_PROBE_FRAMEGRAPH_FRAME` names
        // the same frames `VICTORY_METAL_FRAME_AUDIT` does.
        let frame = self.stats.lock().map_or(0, |stats| stats.window_presented);
        let result = if self.audit_frames.contains(&frame) {
            victory_metal::macos::trace::with_frame_audit(frame, submission.sequence, submit)
        } else if victory_metal::macos::framegraph::enabled() {
            victory_metal::macos::trace::with_framegraph_frame(frame, submission.sequence, submit)
        } else {
            submit()
        };
        self.record_v3(started, submission, &result);
        self.present_window_frame(submission, &result);
        // ADR-053: publish the process-wide exact encode counters.
        let counters = self.transport.encode_counters();
        if let Ok(mut stats) = self.stats.lock() {
            stats.draws_encoded = counters.draws;
            stats.draws_indexed_encoded = counters.draws_indexed;
            stats.dispatches_encoded = counters.dispatches;
            stats.mesh_dispatches_encoded = counters.mesh_dispatches;
            stats.indirect_encoded = counters.indirect;
            stats.render_passes_encoded = counters.render_passes;
            stats.clear_ops_folded = counters.clear_ops;
            let (memory_bound, memory_bytes) = self.transport.memory_space_counters();
            stats.memory_space_bound = memory_bound;
            stats.memory_space_bytes = memory_bytes;
            stats.abi_refusals = self.transport.abi_refusal_count();
            stats.plan_fallbacks = self.transport.plan_fallback_count();
            stats.inert_undeclared_constants = self.transport.inert_undeclared_constants_count();
            stats.root_constants_writes = self.transport.root_constants_writes_count();
            stats.root_constants_applied = self.transport.root_constants_applied_count();
            stats.root_constants_dropped_undeclared =
                self.transport.root_constants_dropped_undeclared_count();
            stats.inert_undeclared_table_kind = self.transport.inert_undeclared_table_kind_count();
            stats.descriptor_table_inert = self.transport.descriptor_table_inert_acceptance_count();
            stats.descriptor_table_stale = self.transport.descriptor_table_stale_refusal_count();
            // Cycle 25: the bounded root-argument census, read through the
            // transport accessor the device resolver writes.
            stats.root_argument_census = self.transport.root_argument_census();
            // Cycle 26: the snapshot path's cumulative counters, published for
            // the telemetry serialiser (which has no transport handle).
            publish_pass_target_totals(self.transport.as_ref());
            // ADR-060: title-written vs zero-default root-argument accounting.
            let abi_bindings = victory_metal::macos::trace::abi_binding_telemetry();
            stats.abi_bound_parameters = abi_bindings.bound_parameters;
            stats.abi_unbound_parameters = abi_bindings.unbound_parameters;
            stats.abi_bound_bytes = abi_bindings.bound_bytes;
            stats.abi_stale_parameters_dropped = self.transport.abi_stale_parameter_count();
            if matches!(&result, Ok(reply) if reply.status == ReplyStatus::UnknownHandle) {
                let site = victory_metal::macos::device::last_unknown_site().to_string();
                stats.unknown_handle_id = victory_metal::macos::device::last_unknown_id();
                stats.last_error = Some(format!("the executor answered UnknownHandle at {site}"));
                stats.unknown_handle_site = Some(site);
            }
        }
        result
    }

    /// Records the AAA stage outcome of one v3 submission.
    ///
    /// `graphics_status` follows the reply of a submission containing a render
    /// pass and `present_status` of one containing a `Present`. The worst
    /// observed status is retained so a later success cannot hide an earlier
    /// failure.
    fn record_v3(
        &self,
        started: Instant,
        submission: &SubmissionV3,
        result: &Result<Reply, MetalError>,
    ) {
        let code = reply_status_code(result);
        let has_pass = submission
            .commands
            .iter()
            .any(|command| matches!(command, CommandV3::BeginRenderPass(_)));
        let has_present = submission
            .commands
            .iter()
            .any(|command| matches!(command, CommandV3::Present(_)));
        self.record(started, result);
        if has_pass || has_present {
            let mut stats = self
                .stats
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if has_pass {
                stats.graphics_status = stats.graphics_status.max(code);
            }
            if has_present {
                stats.present_status = stats.present_status.max(code);
            }
        }
    }
}

/// Maps an executor reply to the wire status code the guest sees.
#[cfg(target_os = "macos")]
fn reply_status_code(result: &Result<Reply, MetalError>) -> i32 {
    match result {
        Ok(reply) => match reply.status {
            ReplyStatus::Ok => 0,
            ReplyStatus::UnknownHandle => 1,
            ReplyStatus::ExecutionFailed => 2,
            ReplyStatus::AlreadyExecuted => 3,
        },
        Err(_) => 2,
    }
}

/// FNV-1a 64 over RGBA8 pixels, byte order row-major.
#[cfg(target_os = "macos")]
fn checksum_rgba8(pixels: &[[u8; 4]]) -> u64 {
    let mut hash = 1_469_598_103_934_665_603u64;
    for pixel in pixels {
        for &byte in pixel {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
    }
    hash
}

#[cfg(target_os = "macos")]
impl BatchExecutor for DaemonExecutor {
    fn page_size(&self) -> Result<u64, MetalError> {
        <DirectMetalTransport as BatchExecutor>::page_size(self.transport.as_ref())
    }

    fn register_window(&self, ptr: *mut u8, len: usize) -> Result<VmBufferId, MetalError> {
        BatchExecutor::register_window(self.transport.as_ref(), ptr, len)
    }

    fn unregister_window(&self, id: VmBufferId) -> Result<(), MetalError> {
        BatchExecutor::unregister_window(self.transport.as_ref(), id)
    }
    fn attach_fence_page(&self, page: Arc<FencePageMapping>) -> Result<bool, MetalError> {
        // Delegate to the transport so the daemon's sessions publish completion
        // from the GPU completion handler instead of the synchronous fallback.
        BatchExecutor::attach_fence_page(self.transport.as_ref(), page)
    }

    fn register_graphics_pipeline(
        &self,
        handle: u64,
        metallib: &[u8],
        vertex_entry: &str,
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        BatchExecutor::register_graphics_pipeline(
            self.transport.as_ref(),
            handle,
            metallib,
            vertex_entry,
            state,
            abi,
        )
    }

    fn register_mesh_pipeline(
        &self,
        handle: u64,
        metallib: &[u8],
        mesh_entry: &str,
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        BatchExecutor::register_mesh_pipeline(
            self.transport.as_ref(),
            handle,
            metallib,
            mesh_entry,
            state,
            abi,
        )
    }

    fn register_graphics_pipeline_stages(
        &self,
        handle: u64,
        stages: &[PipelineStageLibrary<'_>],
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        BatchExecutor::register_graphics_pipeline_stages(
            self.transport.as_ref(),
            handle,
            stages,
            state,
            abi,
        )
    }

    fn register_mesh_pipeline_stages(
        &self,
        handle: u64,
        stages: &[PipelineStageLibrary<'_>],
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        BatchExecutor::register_mesh_pipeline_stages(
            self.transport.as_ref(),
            handle,
            stages,
            state,
            abi,
        )
    }

    fn register_compute_pipeline_stages(
        &self,
        handle: u64,
        stages: &[PipelineStageLibrary<'_>],
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        BatchExecutor::register_compute_pipeline_stages(
            self.transport.as_ref(),
            handle,
            stages,
            state,
            abi,
        )
    }

    fn detach_fence_page(&self) {
        BatchExecutor::detach_fence_page(self.transport.as_ref());
    }

    fn submit_batch(
        &self,
        submission: &victory_metal::wire::Submission,
        allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        let started = Instant::now();
        let result = BatchExecutor::submit_batch(self.transport.as_ref(), submission, allocations);
        self.record(started, &result);
        result
    }

    fn submit_v3(
        &self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        self.run_v3(submission, allocations, None)
    }

    /// Executes one submission with the guest's root-argument plan.
    ///
    /// The trait's default forwards to [`Self::submit_v3`] and therefore drops
    /// the plan, which is how Cycle 22/23 boots executed every submission with
    /// `plan_present=false` even though the guest sent one. The daemon is the
    /// live host, so it must carry the plan to the transport exactly like the
    /// plan-less `submit_v3` does: same accounting, same window present, same
    /// counters.
    fn submit_v3_with_root_plan(
        &self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        plan: Option<&victory_metal::root_arguments::RootParameterPlan>,
    ) -> Result<Reply, MetalError> {
        self.run_v3(submission, allocations, plan)
    }

    fn load_pipeline(&self, metallib: &[u8], entry: &str) -> Result<VmPipelineId, MetalError> {
        BatchExecutor::load_pipeline(self.transport.as_ref(), metallib, entry)
    }

    /// Forwards the guest's title-memory map (wire kind 11) to the transport.
    ///
    /// Cycle 84 (ADR-084): the trait default keeps no map, and the daemon is
    /// the live host, so without this delegation every accepted map chunk was
    /// dropped here. The transport's `TitleMemory` then never received a range
    /// (`memory_space_updates == 0`, `ranges == 0`), every `MEMORY_SPACE`
    /// request was a `no_map` request, and translated stages that dereference
    /// a title VA through space 2 read the zero fallback. Same defect class as
    /// the Cycle 05/07 missing delegations.
    fn set_title_memory_map(
        &self,
        generation: u32,
        ranges: &[victory_metal::macos::title_memory::TitleRange],
    ) -> Result<(), MetalError> {
        BatchExecutor::set_title_memory_map(self.transport.as_ref(), generation, ranges)
    }

    /// Forwards descriptor-heap deltas that must land even when the GPU work
    /// of the same submission is refused later (Cycle 84 delegation audit).
    fn apply_descriptor_heap_updates(
        &self,
        commands: &[victory_metal::wire_v3::CommandV3],
    ) -> Result<(), MetalError> {
        BatchExecutor::apply_descriptor_heap_updates(self.transport.as_ref(), commands)
    }

    fn register_texture(
        &self,
        id: u64,
        desc: victory_metal::macos::registry::TextureDesc,
    ) -> Result<(), MetalError> {
        self.transport.register_registry_texture(id, desc)
    }

    /// Forwards a guest sampler registration to the shared transport.
    ///
    /// Cycle 07: the trait default refuses every sampler, so without this
    /// delegation a guest SRV texture/sampler descriptor table (wire kind 10)
    /// failed at the daemon even though `ipc_host` decodes it and the bare
    /// transport implements it. Same defect class as the five missing
    /// delegations found in Cycle 05.
    fn register_sampler(
        &self,
        id: u64,
        desc: victory_metal::macos::device::SamplerDesc,
    ) -> Result<(), MetalError> {
        BatchExecutor::register_sampler(self.transport.as_ref(), id, desc)
    }

    fn register_surface(&self, surface_id: u64, texture_id: u64) -> Result<(), MetalError> {
        BatchExecutor::register_surface(self.transport.as_ref(), surface_id, texture_id)?;
        let mut stats = self
            .stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        stats.present_texture_id = Some(texture_id);
        Ok(())
    }
}

#[cfg(target_os = "macos")]
fn write_pipeline_id(share: &Path, name: &str, id: u64) -> Result<(), String> {
    let path = share.join(name);
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&path)
        .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    writeln!(file, "id={id}")
        .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    file.sync_all()
        .map_err(|error| format!("cannot sync {}: {error}", path.display()))
}

/// Opens the one native device the daemon shares across sessions, and
/// registers the optional frame-gate pipelines once.
///
/// Every connection gets its own [`IpcHost`] session, but all of them submit
/// through this transport: a pipeline translated on the dedicated pipeline
/// connection must be resolvable by the render connection, so the device
/// registry cannot be per connection.
#[cfg(target_os = "macos")]
fn open_transport(
    share: &Path,
    frame_gate: bool,
    stats: &Arc<Mutex<Stats>>,
) -> Result<Arc<DirectMetalTransport>, String> {
    let transport = Arc::new(
        DirectMetalTransport::new()
            .map_err(|error| format!("cannot open the Metal device: {error}"))?,
    );
    if frame_gate {
        let compute =
            MetalTransport::compile_msl(transport.as_ref(), BOOTSTRAP_MSL, BOOTSTRAP_ENTRY)
                .map_err(|error| {
                    format!("cannot compile the frame-gate compute pipeline: {error}")
                })?;
        write_pipeline_id(share, COMPUTE_PIPELINE_FILE, compute.0)?;
        let graphics_state = GraphicsPipeline::compile_mrt(
            transport.as_ref(),
            FRAME_GFX_MSL,
            FRAME_GFX_VERTEX,
            FRAME_GFX_FRAGMENT,
            &FRAME_COLOR_FORMATS,
            Some(FRAME_DEPTH_FORMAT),
        )
        .map_err(|error| format!("cannot compile the frame-gate graphics pipeline: {error}"))?;
        let graphics = transport
            .register_graphics_pipeline_state(graphics_state)
            .map_err(|error| {
                format!("cannot register the frame-gate graphics pipeline: {error}")
            })?;
        write_pipeline_id(share, GRAPHICS_PIPELINE_FILE, graphics.0)?;
        let mut stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
        stats.pipelines = vec![
            ("compute".to_string(), compute.0),
            ("graphics".to_string(), graphics.0),
        ];
    }
    Ok(transport)
}

/// Cycle 84: title-memory map delivery as the live daemon saw it.
///
/// Before this, a boot could only say `memory_space_ranges == 0`; it could not
/// say whether the guest sent nothing, the host refused the map, or the map
/// was accepted and then dropped before the transport (the Cycle 84 root
/// cause: `DaemonExecutor` did not forward `set_title_memory_map`).
#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TitleMapDelivery {
    received: u64,
    applied: u64,
    updates: u64,
    refusals: u64,
    published: u64,
    /// Gauge: ranges in the latest handed-over map.
    published_ranges: u64,
    /// Gauge: allocations the latest map still waits for.
    missing: u64,
    /// Gauge: ranges the latest installed map names.
    ranges: u64,
}

#[cfg(target_os = "macos")]
impl TitleMapDelivery {
    fn merge(&mut self, session: &SessionStats) {
        self.received = self.received.saturating_add(session.title_map_received);
        self.applied = self.applied.saturating_add(session.title_map_applied);
        self.updates = self.updates.saturating_add(session.title_map_updates);
        self.refusals = self.refusals.saturating_add(session.title_map_refusals);
        self.published = self.published.saturating_add(session.title_map_published);
        if session.title_map_received > 0 {
            self.published_ranges = session.title_map_published_ranges;
            self.missing = session.title_map_missing as u64;
            self.ranges = session.title_map_ranges as u64;
        }
    }
}

/// One per-connection executor over the daemon's shared device.
#[cfg(target_os = "macos")]
fn build_executor(
    transport: &Arc<DirectMetalTransport>,
    stats: &Arc<Mutex<Stats>>,
    window: Option<Arc<Mutex<NativeWindow>>>,
) -> DaemonExecutor {
    DaemonExecutor::new(Arc::clone(transport), Arc::clone(stats), window)
}

#[cfg(target_os = "macos")]
fn pipeline_id(stats: &Stats, name: &str) -> u64 {
    stats
        .pipelines
        .iter()
        .find(|(label, _)| label == name)
        .map_or(0, |(_, id)| *id)
}

/// Publishes one finished session's counters into the shared daemon stats.
///
/// Called exactly once per accepted connection, under the one `stats` mutex,
/// whether `serve_once` returned a summary or an error. The accumulation is the
/// pre-ADR-041 block, unchanged: sessions and submission/refusal totals add,
/// the allocation snapshot and pool status are the newest session's.
#[cfg(target_os = "macos")]
fn publish_session_stats(stats: &Arc<Mutex<Stats>>, session: &SessionStats) {
    let mut stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
    stats.sessions = stats.sessions.saturating_add(1);
    stats.submissions = stats.submissions.saturating_add(session.submissions);
    stats.refused = stats.refused.saturating_add(session.refused_submissions);
    stats.allocations = session.allocations;
    stats.bytes_mapped = session.bytes_mapped;
    if let Some(error) = &session.last_error {
        stats.last_error = Some(error.clone());
    }
    stats.host_pipeline_translations_ok = stats
        .host_pipeline_translations_ok
        .saturating_add(session.host_pipeline_translations_ok);
    stats.host_pipeline_translations_refused = stats
        .host_pipeline_translations_refused
        .saturating_add(session.host_pipeline_translations_refused);
    stats.host_pipeline_cache_hits = stats
        .host_pipeline_cache_hits
        .saturating_add(session.host_pipeline_cache_hits);
    {
        let compute = &mut stats.compute;
        let incoming = &session.compute;
        compute.stages_translated = compute
            .stages_translated
            .saturating_add(incoming.stages_translated);
        compute.pipelines_registered = compute
            .pipelines_registered
            .saturating_add(incoming.pipelines_registered);
        compute.threadgroup_parsed = compute
            .threadgroup_parsed
            .saturating_add(incoming.threadgroup_parsed);
        compute.threadgroup_missing = compute
            .threadgroup_missing
            .saturating_add(incoming.threadgroup_missing);
        compute.threadgroup_invalid = compute
            .threadgroup_invalid
            .saturating_add(incoming.threadgroup_invalid);
        compute.dispatch_attempted = compute
            .dispatch_attempted
            .saturating_add(incoming.dispatch_attempted);
        compute.dispatch_encoded = compute
            .dispatch_encoded
            .saturating_add(incoming.dispatch_encoded);
        compute.dispatch_refused = compute
            .dispatch_refused
            .saturating_add(incoming.dispatch_refused);
        for (class, count) in &incoming.refusal_classes {
            let slot = compute.refusal_classes.entry(class).or_insert(0);
            *slot = slot.saturating_add(*count);
        }
        if let Some(reason) = &incoming.last_refusal_reason {
            compute.last_refusal_reason = Some(reason.clone());
        }
    }
    stats.vertex_layout_guest = stats
        .vertex_layout_guest
        .saturating_add(session.vertex_layout_guest);
    stats.vertex_layout_signature = stats
        .vertex_layout_signature
        .saturating_add(session.vertex_layout_signature);
    stats.vertex_layout_ia_stride_unknown = stats
        .vertex_layout_ia_stride_unknown
        .saturating_add(session.vertex_layout_ia_stride_unknown);
    for (index, count) in session.host_translated_stages.iter().enumerate() {
        stats.host_translated_stages[index] =
            stats.host_translated_stages[index].saturating_add(*count);
    }
    if let Some(reason) = &session.host_translation_reason {
        stats.host_translation_reason = Some(reason.clone());
    }
    stats.texture_registration_refusals = stats
        .texture_registration_refusals
        .saturating_add(session.texture_registration_refusals);
    if let Some(reason) = &session.texture_registration_reason {
        stats.texture_registration_reason = Some(reason.clone());
    }
    stats.title_map.merge(session);
    stats.pool_status = session.pool_status;
    stats.pool = session.pool;
    stats.refusals.merge(&session.refusals);
    stats.clear_ops_pass_load = stats
        .clear_ops_pass_load
        .saturating_add(session.clear_ops_pass_load);
    for (class, count) in &session.pipeline_refusal_classes {
        let slot = stats.pipeline_refusal_classes.entry(class).or_insert(0);
        *slot = slot.saturating_add(*count);
    }
}

/// Serves one accepted connection to completion on the calling thread.
///
/// This is the whole per-connection transaction: one executor, one [`IpcHost`]
/// and one stream. The daemon gives each connection its own thread, so two
/// peers' frames never interleave and a slow pipeline translation is confined
/// to its own session.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn serve_session(
    stream: TcpStream,
    peer: SocketAddr,
    share: &Path,
    secret: HostSecret,
    stats: &Arc<Mutex<Stats>>,
    transport: &Arc<DirectMetalTransport>,
    window: Option<Arc<Mutex<NativeWindow>>>,
    pipeline_handles: &Arc<AtomicU64>,
    aaa_frame: bool,
    stop: &AtomicBool,
) -> Result<(), String> {
    // On macOS an accepted socket inherits the listener's non-blocking flag, so
    // a `--once` daemon whose listener is non-blocking would hand every session
    // an EAGAIN stream. A session is always a blocking stream with the host's
    // bounded I/O timeout.
    stream
        .set_nonblocking(false)
        .map_err(|error| format!("cannot make the session from {peer} blocking: {error}"))?;
    let executor = build_executor(transport, stats, window.clone());
    let mut host = IpcHost::new(secret, share, executor)
        .map_err(|error| format!("cannot start the session for {peer}: {error}"))?
        .with_io_timeout(SESSION_IO_TIMEOUT)
        .with_content_pipeline_handles(Arc::clone(pipeline_handles));

    let idle_poll = Duration::from_millis(if window.is_some() { 16 } else { 250 });
    let mut last_pump = std::time::Instant::now();
    let session = host.serve_once_with_idle(stream, idle_poll, || {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        if let Some(window) = &window {
            if last_pump.elapsed() >= idle_poll {
                let mut window = window.lock().unwrap_or_else(|poison| poison.into_inner());
                window.pump_events();
                last_pump = std::time::Instant::now();
                return window.is_open();
            }
        }
        true
    });
    // Publish session counters even when `serve_once` returned a protocol or
    // transport error: Boot #1 reached sequence 586 and telemetry still
    // reported `sessions=0, submissions=0` because this copy only ran on `Ok`.
    // A GPU `ExecutionFailed` is an answered reply (`Ok(summary)`), not this
    // error path.
    let session_stats = host.session_stats();
    publish_session_stats(stats, &session_stats);
    if aaa_frame {
        read_back_present(transport.as_ref(), stats);
    }
    host.release_all();
    drop(host);

    // An asynchronous v3 fault is observed by the completion handler after the
    // reply; prefer the newest diagnostic when present.
    if let Some(failure) = transport.last_gpu_failure() {
        let mut stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
        stats.last_error = Some(failure);
    }

    session
        .map(|_| ())
        .map_err(|error| format!("session from {peer} failed: {error}"))
}

/// Reads the last registered present texture back as RGBA8 and records its
/// FNV-1a 64 checksum. A readback failure leaves the checksum unset, so the
/// launcher reports an honest gap instead of a fabricated value.
#[cfg(target_os = "macos")]
fn read_back_present(transport: &DirectMetalTransport, stats: &Arc<Mutex<Stats>>) {
    let texture_id = {
        let stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
        stats.present_texture_id
    };
    let Some(texture_id) = texture_id else {
        return;
    };
    let checksum = transport
        .read_registered_texture_rgba8(texture_id)
        .map(|pixels| checksum_rgba8(&pixels))
        .ok();
    let mut stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
    stats.present_checksum = checksum;
}

#[cfg(target_os = "macos")]
fn percentile(sorted: &[f64], percent: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((percent / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

#[cfg(target_os = "macos")]
fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if control < ' ' => out.push_str(&format!("\\u{:04x}", control as u32)),
            other => out.push(other),
        }
    }
    out
}

/// Serialises the opt-in presented-frame probe for telemetry.
///
/// `null` means the probe was never requested (the default). When the
/// environment requests it but no window presented a frame, an explicit
/// zero-sample object with `failure: "probe_not_sampled"` is reported instead
/// of pretending the probe ran or hiding the opt-in.
#[cfg(target_os = "macos")]
fn frame_probe_json() -> String {
    let report = victory_metal::macos::present::frame_probe_report();
    let opted_in = victory_metal::macos::present::FrameProbeConfig::from_env();
    frame_probe_json_for(report.as_ref(), opted_in.map(|config| config.every))
}

/// Serialises one probe report, or the not-sampled object, with the same key
/// set in both cases (ADR-049).
///
/// This is the pure half of [`frame_probe_json`]: it takes the report and the
/// opted-in interval explicitly so a unit test can pin every key for the
/// sampled and the never-sampled case without touching the environment or the
/// process-wide probe cell.
///
/// The object always carries all thirteen fields of
/// [`victory_metal::macos::present::FrameProbeReport`] that telemetry needs:
/// `sampled_frames`, `probe_pixels`, `last_sampled_frame`, `non_black_pixels`,
/// `unique_luma_buckets`, `uniform_color`, `nonzero_bytes`, `frame_crc`,
/// `sample_cost_us`, `dropped_samples`, `fallback_clear`, `probe_every` and
/// `failure`. `uniform_color` is a string once a sample named a colour and
/// `null` before that (`FrameProbeReport`'s pre-sample default).
#[cfg(target_os = "macos")]
fn frame_probe_json_for(
    report: Option<&victory_metal::macos::present::FrameProbeReport>,
    opted_in_every: Option<u64>,
) -> String {
    match report {
        Some(report) => {
            let failure = report.failure.as_deref().map_or_else(
                || "null".to_string(),
                |message| format!("\"{}\"", json_escape(message)),
            );
            let last_frame = report
                .last_sampled_frame
                .map_or_else(|| "null".to_string(), |frame| frame.to_string());
            // The pre-sample value means no colour was named yet: JSON says
            // null rather than inventing one. No sampled colour can be "none".
            let uniform_color = if report.uniform_color
                == victory_metal::macos::present::FRAME_PROBE_NO_UNIFORM_COLOR
            {
                "null".to_string()
            } else {
                format!("\"{}\"", json_escape(&report.uniform_color))
            };
            let full_surface = report
                .full_surface
                .iter()
                .map(victory_metal::macos::present::FullSurfaceSample::json)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                concat!(
                    "{{",
                    "\"sampled_frames\": {}, ",
                    "\"probe_pixels\": {}, ",
                    "\"last_sampled_frame\": {}, ",
                    "\"non_black_pixels\": {}, ",
                    "\"unique_luma_buckets\": {}, ",
                    "\"uniform_color\": {}, ",
                    "\"nonzero_bytes\": {}, ",
                    "\"frame_crc\": {}, ",
                    "\"sample_cost_us\": {}, ",
                    "\"dropped_samples\": {}, ",
                    "\"fallback_clear\": {}, ",
                    "\"probe_every\": {}, ",
                    "\"failure\": {}, \"full_surface\": [{}]",
                    "}}"
                ),
                report.sampled_frames,
                report.probe_pixels,
                last_frame,
                report.non_black_pixels,
                report.unique_luma_buckets,
                uniform_color,
                report.nonzero_bytes,
                report.frame_crc,
                report.sample_cost_us,
                report.dropped_samples,
                report.fallback_clear,
                report.probe_every,
                failure,
                full_surface,
            )
        }
        None => match opted_in_every {
            Some(every) => format!(
                concat!(
                    "{{",
                    "\"sampled_frames\": 0, ",
                    "\"probe_pixels\": 0, ",
                    "\"last_sampled_frame\": null, ",
                    "\"non_black_pixels\": 0, ",
                    "\"unique_luma_buckets\": 0, ",
                    "\"uniform_color\": null, ",
                    "\"nonzero_bytes\": 0, ",
                    "\"frame_crc\": 0, ",
                    "\"sample_cost_us\": 0, ",
                    "\"dropped_samples\": 0, ",
                    "\"fallback_clear\": false, ",
                    "\"probe_every\": {}, ",
                    "\"failure\": \"probe_not_sampled\", \"full_surface\": []",
                    "}}"
                ),
                every
            ),
            None => "null".to_string(),
        },
    }
}

/// Cycle 26: process-wide transport totals read after every submission.
///
/// `telemetry.json` is written by a function that has no handle on the
/// transport, so the submit path publishes the device counters here and the
/// serialiser reads them. `PASS_TARGET_TOTALS_PUBLISHED` distinguishes "no
/// producer wired" from a measured zero.
#[cfg(target_os = "macos")]
static PASS_TARGET_SNAPSHOTS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "macos")]
static PASS_TARGET_SNAPSHOT_BYTES: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "macos")]
static PASS_TARGET_SNAPSHOT_SKIPS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "macos")]
static PASS_TARGET_SCRATCH_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "macos")]
static PASS_TARGET_SCRATCH_REUSES: AtomicU64 = AtomicU64::new(0);
#[cfg(target_os = "macos")]
static PASS_TARGET_TOTALS_PUBLISHED: AtomicBool = AtomicBool::new(false);
/// Cycle 26 wave 26B: the alias identity class that made a snapshot fire, in
/// `PASS_TARGET_SNAPSHOT_REASON_NAMES` order.
#[cfg(target_os = "macos")]
static PASS_TARGET_SNAPSHOT_REASONS: [AtomicU64; 4] =
    [const { AtomicU64::new(0) }; 4];

/// Publishes the device's cumulative snapshot counters for the serialiser.
#[cfg(target_os = "macos")]
fn publish_pass_target_totals(transport: &DirectMetalTransport) {
    let (snapshots, bytes) = transport.pass_target_snapshot_counters();
    let (allocations, reuses) = transport.pass_target_scratch_counters();
    PASS_TARGET_SNAPSHOTS.store(snapshots, Ordering::Relaxed);
    PASS_TARGET_SNAPSHOT_BYTES.store(bytes, Ordering::Relaxed);
    PASS_TARGET_SNAPSHOT_SKIPS.store(
        transport.pass_target_snapshot_skip_count(),
        Ordering::Relaxed,
    );
    PASS_TARGET_SCRATCH_ALLOCATIONS.store(allocations, Ordering::Relaxed);
    PASS_TARGET_SCRATCH_REUSES.store(reuses, Ordering::Relaxed);
    let reasons = transport.pass_target_snapshot_reason_counters();
    for (slot, count) in PASS_TARGET_SNAPSHOT_REASONS.iter().zip(reasons) {
        slot.store(count, Ordering::Relaxed);
    }
    PASS_TARGET_TOTALS_PUBLISHED.store(true, Ordering::Relaxed);
}

/// Serialises the opt-in draw / offscreen-RT tracer report for telemetry.
///
/// The object is always present, even with the trace off, so a reader can tell
/// "not armed" (`enabled: false`) from "armed and saw nothing" (all counters
/// zero, `enabled: true`). Keys are fixed; `failure` is `null` until the
/// tracer names one.
#[cfg(target_os = "macos")]
fn draw_trace_json() -> String {
    draw_trace_json_for_with_transport(
        &victory_metal::macos::trace::report(),
        &transport_snapshot_totals(),
    )
}

/// Cycle 26: the cumulative transport totals `draw_trace` republishes.
///
/// `composition_copies` comes from the present trace's own accessor. The
/// snapshot counters have a producer in `device.rs` (`pass_target_snapshots`,
/// `pass_target_snapshot_bytes`, `pass_target_snapshot_skips`) and are read back
/// through the `BatchExecutor` accessors after every submission, so a boot can
/// tell "measured zero" from "no producer".
#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TransportSnapshotTotals {
    pass_target_snapshots: u64,
    pass_target_snapshots_present: bool,
    composition_copies: u64,
    composition_copies_present: bool,
}

/// The process's live transport totals for [`draw_trace_json_for_with_transport`].
#[cfg(target_os = "macos")]
fn transport_snapshot_totals() -> TransportSnapshotTotals {
    let present = victory_metal::macos::present::present_trace_report();
    TransportSnapshotTotals {
        pass_target_snapshots: PASS_TARGET_SNAPSHOTS.load(Ordering::Relaxed),
        pass_target_snapshots_present: PASS_TARGET_TOTALS_PUBLISHED.load(Ordering::Relaxed),
        composition_copies: present.composition_copies,
        composition_copies_present: true,
    }
}

/// The pure half of [`draw_trace_json`] with default transport totals, so a unit
/// test can pin every key without arming the process-wide tracer.
#[cfg(all(test, target_os = "macos"))]
fn draw_trace_json_for(report: &victory_metal::macos::trace::TraceReport) -> String {
    draw_trace_json_for_with_transport(report, &TransportSnapshotTotals::default())
}

/// [`draw_trace_json_for`] with the transport totals supplied explicitly.
#[cfg(target_os = "macos")]
fn draw_trace_json_for_with_transport(
    report: &victory_metal::macos::trace::TraceReport,
    totals: &TransportSnapshotTotals,
) -> String {
    let failure = report.failure.as_deref().map_or_else(
        || "null".to_string(),
        |message| format!("\"{}\"", json_escape(message)),
    );
    // Cycle 22: the same bounded report, plus the three words Boot #41 read
    // out of separate objects, plus the indexed/dispatch/clear detail the
    // tracer now retains. The pre-existing keys keep their names and order.
    // Cycle 26 adds the cumulative sampled/composition totals beside them.
    let work_details = victory_metal::macos::trace::work_trace_evidence();
    let sampled_textures = report.sampled_textures();
    format!(
        concat!(
            "{{",
            "\"enabled\": {}, ",
            "\"traced_work\": {}, ",
            "\"traced_passes\": {}, ",
            "\"last_offscreen_nonzero_bytes\": {}, ",
            "\"last_offscreen_distinct_values\": {}, ",
            "\"last_offscreen_distinct_pixels\": {}, ",
            "\"rt_nonzero_bytes\": {}, ",
            "\"rt_distinct_pixels\": {}, ",
            "\"sampled_textures_zero\": {}, ",
            "\"pass_target_snapshots\": {}, ",
            "\"pass_target_snapshots_present\": {}, ",
            "\"composition_copies\": {}, ",
            "\"composition_copies_present\": {}, ",
            "\"failure\": {}, ",
            "\"work_details\": {}, ",
            "\"rt_evidence\": {}, ",
            "\"sampled_textures\": {}",
            "}}"
        ),
        report.enabled,
        report.traced_work,
        report.traced_passes,
        report.last_offscreen_nonzero_bytes,
        report.last_offscreen_distinct_values,
        report.last_offscreen_distinct_pixels,
        report.last_offscreen_nonzero_bytes,
        report.last_offscreen_distinct_pixels,
        sampled_textures.class_zero,
        totals.pass_target_snapshots,
        totals.pass_target_snapshots_present,
        totals.composition_copies,
        totals.composition_copies_present,
        failure,
        work_details.json_value(),
        report.rt_evidence().json_value(),
        sampled_textures.json_value()
    )
}

/// The flat, bounded `render_output` object.
///
/// Boot #46 reads one object instead of chasing `frame_probe` and `draw_trace`:
/// the exact draw counts plus the six output values that decide whether a
/// uniform frame executed, was sampled, and hashed the same as a previous boot.
/// `rt_nonzero_bytes` and `sampled_textures_zero` repeat `draw_trace` (the
/// offscreen attachment and its fragment textures); `unique_luma_buckets` and
/// `frame_crc` repeat `frame_probe` (the presented frame). Existing keys keep
/// their names and places; this object only repeats them. A missing probe or a
/// tracer that was off publishes zeros with the matching flag false rather than
/// inventing a sample.
///
/// Cycle 28 appends the numbers the vertex-stage verdict reads: the presented
/// `non_black_pixels` (previously only inside `frame_probe`), and the bounded
/// aggregate [`victory_metal::macos::trace::PipelineVerdict`] members `drawing_pipelines`,
/// `drawing_pipelines_armed`, `visibility_armed_draws`,
/// `visibility_samples_passed` and `rt_nonzero_bytes_max`. The producer's
/// `effective_wire_stride`, `dynamic_stride_active` and `attribute_extents` are
/// not repeated here: they are published verbatim inside the `draw_probe`
/// member, per pipeline, and duplicating them would create a second source.
///
/// Cycle 32 appends `root_constants_applied` / `root_constants_dropped` beside
/// the RT verdict, with `root_constants_scope: "global"`: one line then answers
/// "were the transform constants applied AND did the target get pixels". The
/// pair is the transport's process-wide count (the wire scan does not attribute
/// a constants write to a pipeline), so it is labelled global rather than
/// presented as a per-pipeline number. The verdict's own pixel fields
/// (`rt_sample_pixels`, `rt_nonzero_pixels`, `rt_unique_luma_buckets`,
/// `rt_min_rgba`, `rt_max_rgba`, `rt_mean_rgba`) come from the sampled RT grid
/// through [`victory_metal::macos::trace::RtColorVerdict`].
#[cfg(target_os = "macos")]
fn render_output_json_for(
    stats: &Stats,
    probe: Option<&victory_metal::macos::present::FrameProbeReport>,
    rt_nonzero_bytes: u64,
    sampled_textures_zero: u64,
    verdict: &victory_metal::macos::trace::PipelineVerdict,
    state_sample: &victory_metal::macos::trace::StateSampleVerdict,
    trace_enabled: bool,
) -> String {
    let (non_black_pixels, unique_luma_buckets, frame_crc) = probe.map_or((0, 0, 0), |probe| {
        (
            probe.non_black_pixels,
            probe.unique_luma_buckets,
            probe.frame_crc,
        )
    });
    format!(
        concat!(
            "{{",
            "\"draws_encoded\": {}, ",
            "\"draw_indexed_encoded\": {}, ",
            "\"rt_nonzero_bytes\": {}, ",
            "\"sampled_textures_zero\": {}, ",
            "\"unique_luma_buckets\": {}, ",
            "\"frame_crc\": {}, ",
            "\"non_black_pixels\": {}, ",
            "\"frame_probe_sampled\": {}, ",
            "\"draw_trace_enabled\": {}, ",
            "\"root_constants_applied\": {}, ",
            "\"root_constants_dropped\": {}, ",
            "\"root_constants_scope\": \"global\", ",
            "{}, ",
            "{}",
            "}}"
        ),
        stats.draws_encoded,
        stats.draws_indexed_encoded,
        rt_nonzero_bytes,
        sampled_textures_zero,
        unique_luma_buckets,
        frame_crc,
        non_black_pixels,
        probe.is_some(),
        trace_enabled,
        stats.root_constants_applied,
        stats.root_constants_dropped_undeclared,
        verdict.json_members(),
        state_sample.json_members(),
    )
}

/// [`render_output_json_for`] with the process's live probe and tracer state.
#[cfg(target_os = "macos")]
fn render_output_json(stats: &Stats) -> String {
    let probe = victory_metal::macos::present::frame_probe_report();
    let trace = victory_metal::macos::trace::work_trace_evidence();
    let verdict = victory_metal::macos::trace::pipeline_census().verdict();
    let state_trace = victory_metal::macos::render::state_trace::report();
    let state_sample = victory_metal::macos::trace::StateSampleVerdict {
        sampled_passes: state_trace.pass_sampled_passes,
        sample_failures: state_trace.pass_sample_failures,
        sample_skips: state_trace.pass_sample_skips,
        skip_reason: state_trace.pass_sample_skip_reason,
    };
    render_output_json_for(
        stats,
        probe.as_ref(),
        trace.rt_nonzero_bytes,
        trace.sampled_textures_zero,
        &verdict,
        &state_sample,
        victory_metal::macos::trace::enabled(),
    )
}

#[cfg(target_os = "macos")]
fn write_telemetry(
    path: &Path,
    port: u16,
    stats: &Stats,
    d3dmetal: &[String],
) -> Result<(), String> {
    let mut frame_ms = stats.frame_ms.clone();
    frame_ms.sort_by(|left, right| left.total_cmp(right));
    let mut window_intervals = stats.window_intervals_ms.clone();
    window_intervals.sort_by(f64::total_cmp);
    let window_p50 = percentile(&window_intervals, 50.0);
    let window_p95 = percentile(&window_intervals, 95.0);
    let window_p99 = percentile(&window_intervals, 99.0);
    let p50 = percentile(&frame_ms, 50.0);
    let p95 = percentile(&frame_ms, 95.0);
    let p99 = percentile(&frame_ms, 99.0);
    let total_ms: f64 = frame_ms.iter().sum();
    let fps = if total_ms > 0.0 {
        stats.frames as f64 / (total_ms / 1_000.0)
    } else {
        0.0
    };

    let unsupported = stats
        .unsupported
        .iter()
        .map(|(message, count)| format!("\"{}\": {count}", json_escape(message)))
        .collect::<Vec<_>>()
        .join(", ");
    let pipelines = stats
        .pipelines
        .iter()
        .map(|(name, id)| format!("\"{}\": {id}", json_escape(name)))
        .collect::<Vec<_>>()
        .join(", ");
    let images = d3dmetal
        .iter()
        .map(|name| format!("\"{}\"", json_escape(name)))
        .collect::<Vec<_>>()
        .join(", ");
    let window_error = stats.window_error.as_deref().map_or_else(
        || "null".to_string(),
        |message| format!("\"{}\"", json_escape(message)),
    );
    let last_error = stats.last_error.as_deref().map_or_else(
        || "null".to_string(),
        |message| format!("\"{}\"", json_escape(message)),
    );
    let host_translation_reason = stats.host_translation_reason.as_deref().map_or_else(
        || "null".to_string(),
        |message| format!("\"{}\"", json_escape(message)),
    );
    let texture_registration_reason = stats.texture_registration_reason.as_deref().map_or_else(
        || "null".to_string(),
        |message| format!("\"{}\"", json_escape(message)),
    );
    let compute_fields = stats.compute.json_fields();
    // Cycle 22: the refusal census. The invariant is asserted in a test build
    // so a new unnamed refusal path fails the suite instead of reaching a boot.
    debug_assert!(
        stats.refusals.refusals_are_classified(),
        "refused submissions were published without a named class"
    );
    let refusal_fields = stats.refusals.json_fields();
    let pipeline_refusal_classes = stats
        .pipeline_refusal_classes
        .iter()
        .map(|(class, count)| format!("\"{class}\": {count}"))
        .collect::<Vec<_>>()
        .join(", ");
    let host_translated_total: u64 = stats.host_translated_stages.iter().sum();
    // A clear reaches the boot table either as a pass-load action (executes with
    // the pass) or as an explicit clear folded into a continuation pass. The two
    // are published separately so Boot #43 can say which happened.
    let clear_ops_folded = stats.clear_ops_folded;
    let clear_ops_pass_load = stats.clear_ops_pass_load;
    let clear_ops_encoded = clear_ops_folded.saturating_add(clear_ops_pass_load);
    let frame_probe = frame_probe_json();
    let draw_trace = draw_trace_json();
    let state_trace = victory_metal::macos::render::state_trace::report().json_value();
    let descriptor_table_census =
        victory_metal::macos::trace::descriptor_table_refusal_census().json_value();
    let root_argument_census = stats.root_argument_census.json_value();
    let pipeline_census = victory_metal::macos::trace::pipeline_census().json_value();
    // Cycle 27: the shared numeric draw-probe member. It is the single
    // hardware-visibility answer (rasterized vs rasterized-and-wrote-zero), and
    // it is bounded by `MAX_DRAW_PROBE_JSON_BYTES`.
    let draw_probe = victory_metal::macos::trace::draw_probe_member();
    // Cycle 31: the bounded per-pipeline fragment-side state. One row per
    // drawing pipeline: the blend/write/format state its draws were encoded
    // with, the guest's declared blend factors, the decoded numeric colour of
    // the bound vertex stream, and the fragment stage's own inputs. An
    // unmeasured field is `null` with a reason word, never a zero.
    let fragment_probe = victory_metal::macos::trace::fragment_probe_member();
    // Cycle 31B: the per-pipeline encoder state of *every* draw kind (indexed
    // and non-indexed, including rect-list expansion): compiled blend, the
    // wire's declaration, the mismatch count, depth compare/write/load/store,
    // depth-clip, viewport and scissor. One bounded row per pipeline, so `p2`
    // and `p3` are a direct comparison.
    let draw_state_probe = victory_metal::macos::trace::draw_state_probe_member();
    // Cycle 31: every drawing pipeline's last encoded draw as telemetry
    // members. The P3 worker's per-draw row already existed in the device but
    // no emitter published it; this is the one that does.
    let dynamic_slot_bindings = victory_metal::macos::device::dynamic_slot_bindings_json();
    // Cycle 29: the bounded numeric summary of each pipeline's bound vertex
    // root view. Numbers and one shape word only; no payload.
    let root_view_probe = victory_metal::macos::trace::root_view_words_member();
    // Cycle 29: whether each drawing pipeline's own state can serve the pass it
    // draws into. A pipeline made for another sample count or attachment format
    // is the class of mismatch that produces no fragments and no refusal.
    let pipeline_pass_compatibility =
        victory_metal::macos::device::pipeline_pass_compatibility_json();
    // Cycle 26 wave 26B: which pipeline rendered into which attachment class.
    let pass_classes = victory_metal::macos::render::state_trace::pass_classes_json();
    let snapshot_reasons = {
        const NAMES: [&str; 4] = ["object", "allocation", "descriptor+alloc", "descriptor"];
        let body = NAMES
            .iter()
            .zip(PASS_TARGET_SNAPSHOT_REASONS.iter())
            .map(|(name, count)| format!("\"{name}\": {}", count.load(Ordering::Relaxed)))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{{{body}}}")
    };
    let present_trace = victory_metal::macos::present::present_trace_report().json_value();
    let memory_space = victory_metal::macos::memory_space_bind::telemetry();
    let render_output = render_output_json(stats);

    let json = format!(
        concat!(
            "{{\n",
            "  \"host\": \"victory-metal-host\",\n",
            "  \"pid\": {pid},\n",
            "  \"port\": {port},\n",
            "  \"sessions\": {sessions},\n",
            "  \"submissions\": {submissions},\n",
            "  \"frames\": {frames},\n",
            "  \"refused_submissions\": {refused},\n",
            "  {refusal_fields},\n",
            "  \"p50_ms\": {p50:.3},\n",
            "  \"p95_ms\": {p95:.3},\n",
            "  \"p99_ms\": {p99:.3},\n",
            "  \"fps\": {fps:.3},\n",
            "  \"allocations\": {allocations},\n",
            "  \"bytes_mapped\": {bytes_mapped},\n",
            "  \"unsupported_opcodes\": {{{unsupported}}},\n",
            "  \"pipelines\": {{{pipelines}}},\n",
            "  \"graphics_status\": {graphics_status},\n",
            "  \"present_status\": {present_status},\n",
            "  \"present_checksum\": {present_checksum},\n",
            "  \"window_presented\": {window_presented},\n",
            "  \"window_interval_samples\": {window_interval_samples},\n",
            "  \"window_p50_ms\": {window_p50:.3},\n",
            "  \"window_p95_ms\": {window_p95:.3},\n",
            "  \"window_p99_ms\": {window_p99:.3},\n",
            "  \"window_drawables\": {window_drawables},\n",
            "  \"window_error\": {window_error},\n",
            "  \"last_error\": {last_error},\n",
            "  \"pool_status\": \"{pool_status}\",\n",
            "  \"pool_jobs\": {pool_jobs},\n",
            "  \"pool_cache_hits\": {pool_cache_hits},\n",
            "  \"disk_cache_hits\": {pool_cache_hits},\n",
            "  \"pool_cache_misses\": {pool_cache_misses},\n",
            "  \"disk_cache_misses\": {pool_cache_misses},\n",
            "  \"pool_worker_jobs\": {pool_worker_jobs},\n",
            "  \"pool_worker_starts\": {pool_worker_starts},\n",
            "  \"pool_worker_restarts\": {pool_worker_restarts},\n",
            "  \"host_translated_stages\": {host_translated_total},\n",
            "  \"host_translated_stage_vertex\": {host_vertex},\n",
            "  \"host_translated_stage_pixel\": {host_pixel},\n",
            "  \"host_translated_stage_mesh\": {host_mesh},\n",
            "  \"host_translated_stage_object\": {host_object},\n",
            "  \"host_translated_stage_compute\": {host_compute},\n",
            "  \"host_pipeline_translations_ok\": {host_ok},\n",
            "  \"host_pipeline_translations_refused\": {host_refused},\n",
            "  \"pipeline_refusal_classes\": {{{pipeline_refusal_classes}}},\n",
            "  \"host_pipeline_cache_hits\": {host_cache_hits},\n",
            "  {compute_fields},\n",
            "  \"vertex_layout_guest\": {vertex_layout_guest},\n",
            "  \"vertex_layout_signature\": {vertex_layout_signature},\n",
            "  \"vertex_layout_ia_stride_unknown\": {vertex_layout_ia_stride_unknown},\n",
            "  \"host_translation_reason\": {host_translation_reason},\n",
            "  \"texture_registration_refusals\": {texture_refusals},\n",
            "  \"texture_registration_reason\": {texture_registration_reason},\n",
            "  \"draws_encoded\": {draws_encoded},\n",
            "  \"draw_indexed_encoded\": {draw_indexed_encoded},\n",
            "  \"dispatches_encoded\": {dispatches_encoded},\n",
            "  \"mesh_dispatches_encoded\": {mesh_dispatches_encoded},\n",
            "  \"indirect_encoded\": {indirect_encoded},\n",
            "  \"render_passes_encoded\": {render_passes_encoded},\n",
            "  \"clear_ops_encoded\": {clear_ops_encoded},\n",
            "  \"clear_ops_folded\": {clear_ops_folded},\n",
            "  \"clear_ops_pass_load\": {clear_ops_pass_load},\n",
            "  \"unknown_handle_site\": {unknown_handle_site},\n",
            "  \"unknown_handle_id\": {unknown_handle_id},\n",
            "  \"buffer_range_miss_census\": {buffer_range_miss_census},\n",
            "  \"memory_space_bound\": {memory_space_bound},\n",
            "  \"memory_space_bytes\": {memory_space_bytes},\n",
            "  \"memory_space_updates\": {memory_space_updates},\n",
            "  \"memory_space_pages\": {memory_space_pages},\n",
            "  \"memory_space_invalidations\": {memory_space_invalidations},\n",
            "  \"memory_space_bindings\": {memory_space_bindings},\n",
            "  \"memory_space_misses\": {memory_space_misses},\n",
            "  \"memory_space_declared_stages\": {memory_space_declared_stages},\n",
            "  \"memory_space_ranges\": {memory_space_ranges},\n",
            "  \"memory_space_heap_pairs\": {memory_space_heap_pairs},\n",
            "  \"memory_space_gate_checks\": {memory_space_gate_checks},\n",
            "  \"memory_space_requests\": {memory_space_requests},\n",
            "  \"memory_space_no_map\": {memory_space_no_map},\n",
            "  \"title_map_received\": {title_map_received},\n",
            "  \"title_map_applied\": {title_map_applied},\n",
            "  \"title_map_updates\": {title_map_updates},\n",
            "  \"title_map_refusals\": {title_map_refusals},\n",
            "  \"title_map_published\": {title_map_published},\n",
            "  \"title_map_published_ranges\": {title_map_published_ranges},\n",
            "  \"title_map_missing\": {title_map_missing},\n",
            "  \"title_map_ranges\": {title_map_ranges},\n",
            "  \"descriptor_table_inert_acceptances\": {descriptor_table_inert},\n",
            "  \"descriptor_table_stale_refusals\": {descriptor_table_stale},\n",
            "  \"pass_target_snapshots\": {pass_target_snapshots},\n",
            "  \"pass_target_snapshot_bytes\": {pass_target_snapshot_bytes},\n",
            "  \"pass_target_snapshot_skips\": {pass_target_snapshot_skips},\n",
            "  \"pass_target_snapshot_scratch\": [{scratch_allocations}, {scratch_reuses}],\n",
            "  \"pass_target_snapshots_present\": {snapshots_present},\n",
            "  \"pass_target_snapshot_reasons\": {snapshot_reasons},\n",
            "  \"pass_classes\": {pass_classes},\n",
            "  \"abi_bound_parameters\": {abi_bound_parameters},\n",
            "  \"abi_unbound_parameters\": {abi_unbound_parameters},\n",
            "  \"abi_bound_bytes\": {abi_bound_bytes},\n",
            "  \"abi_stale_parameters_dropped\": {abi_stale_parameters_dropped},\n",
            "  \"abi_refusals\": {abi_refusals},\n",
            "  \"plan_fallbacks\": {plan_fallbacks},\n",
            "  \"inert_undeclared_constants\": {inert_undeclared_constants},\n",
            "  \"root_constants_writes\": {root_constants_writes},\n",
            "  \"root_constants_applied\": {root_constants_applied},\n",
            "  \"root_constants_dropped_undeclared\": {root_constants_dropped_undeclared},\n",
            "  \"inert_undeclared_table_kind\": {inert_undeclared_table_kind},\n",
            "  \"render_output\": {render_output},\n",
            "  \"descriptor_table_refusal_census\": {descriptor_table_census},\n",
            "  \"root_argument_census\": {root_argument_census},\n",
            "  \"pipeline_census\": {pipeline_census},\n",
            "  {draw_probe},\n",
            "  {fragment_probe},\n",
            "  {draw_state_probe},\n",
            "  {dynamic_slot_bindings},\n",
            "  \"root_view_probe\": {root_view_probe},\n  {pipeline_pass_compatibility},\n",
            "  \"present_trace\": {present_trace},\n",
            "  \"draw_trace\": {draw_trace},\n",
            "  \"state_trace\": {state_trace},\n",
            "  \"d3dmetal_loaded\": {loaded},\n",
            "  \"d3dmetal_images\": [{images}],\n",
            "  \"d3dmetal_fallback_count\": 0,\n",
            "  \"frame_probe\": {frame_probe}\n",
            "}}\n"
        ),
        pid = process::id(),
        port = port,
        sessions = stats.sessions,
        submissions = stats.submissions,
        frames = stats.frames,
        refused = stats.refused,
        p50 = p50,
        p95 = p95,
        p99 = p99,
        fps = fps,
        allocations = stats.allocations,
        bytes_mapped = stats.bytes_mapped,
        unsupported = unsupported,
        pipelines = pipelines,
        graphics_status = stats.graphics_status,
        present_status = stats.present_status,
        present_checksum = stats
            .present_checksum
            .map_or_else(|| "-1".to_string(), |value| value.to_string()),
        window_presented = stats.window_presented,
        window_interval_samples = window_intervals.len(),
        window_p50 = window_p50,
        window_p95 = window_p95,
        window_p99 = window_p99,
        window_drawables = stats.window_drawables,
        window_error = window_error,
        last_error = last_error,
        pool_status = stats.pool_status,
        pool_jobs = stats.pool.jobs,
        pool_cache_hits = stats.pool.cache_hits,
        pool_cache_misses = stats.pool.cache_misses,
        pool_worker_jobs = stats.pool.worker_jobs,
        pool_worker_starts = stats.pool.worker_starts,
        pool_worker_restarts = stats.pool.worker_restarts,
        host_translated_total = host_translated_total,
        host_vertex = stats.host_translated_stages[0],
        host_pixel = stats.host_translated_stages[1],
        host_mesh = stats.host_translated_stages[2],
        host_object = stats.host_translated_stages[3],
        host_compute = stats.host_translated_stages[4],
        host_ok = stats.host_pipeline_translations_ok,
        host_refused = stats.host_pipeline_translations_refused,
        pipeline_refusal_classes = pipeline_refusal_classes,
        host_cache_hits = stats.host_pipeline_cache_hits,
        compute_fields = compute_fields,
        refusal_fields = refusal_fields,
        vertex_layout_guest = stats.vertex_layout_guest,
        vertex_layout_signature = stats.vertex_layout_signature,
        vertex_layout_ia_stride_unknown = stats.vertex_layout_ia_stride_unknown,
        host_translation_reason = host_translation_reason,
        texture_refusals = stats.texture_registration_refusals,
        texture_registration_reason = texture_registration_reason,
        draws_encoded = stats.draws_encoded,
        draw_indexed_encoded = stats.draws_indexed_encoded,
        dispatches_encoded = stats.dispatches_encoded,
        mesh_dispatches_encoded = stats.mesh_dispatches_encoded,
        indirect_encoded = stats.indirect_encoded,
        render_passes_encoded = stats.render_passes_encoded,
        clear_ops_encoded = clear_ops_encoded,
        clear_ops_folded = clear_ops_folded,
        clear_ops_pass_load = clear_ops_pass_load,
        unknown_handle_site = stats
            .unknown_handle_site
            .as_deref()
            .map_or_else(|| "null".to_string(), |site| format!("\"{site}\"")),
        unknown_handle_id = stats.unknown_handle_id,
        buffer_range_miss_census = &stats.buffer_range_miss_census,
        memory_space_bound = stats.memory_space_bound,
        memory_space_bytes = stats.memory_space_bytes,
        memory_space_updates = memory_space.updates,
        memory_space_pages = memory_space.pages,
        memory_space_invalidations = memory_space.invalidations,
        memory_space_bindings = memory_space.bindings,
        memory_space_misses = memory_space.misses,
        memory_space_declared_stages = memory_space.declared_stages,
        memory_space_ranges = memory_space.ranges,
        memory_space_heap_pairs = memory_space.heap_pairs,
        memory_space_gate_checks = memory_space.gate_checks,
        memory_space_requests = memory_space.requests,
        memory_space_no_map = memory_space.no_map,
        title_map_received = stats.title_map.received,
        title_map_applied = stats.title_map.applied,
        title_map_updates = stats.title_map.updates,
        title_map_refusals = stats.title_map.refusals,
        title_map_published = stats.title_map.published,
        title_map_published_ranges = stats.title_map.published_ranges,
        title_map_missing = stats.title_map.missing,
        title_map_ranges = stats.title_map.ranges,
        descriptor_table_inert = stats.descriptor_table_inert,
        descriptor_table_stale = stats.descriptor_table_stale,
        abi_bound_parameters = stats.abi_bound_parameters,
        abi_unbound_parameters = stats.abi_unbound_parameters,
        abi_bound_bytes = stats.abi_bound_bytes,
        abi_stale_parameters_dropped = stats.abi_stale_parameters_dropped,
        abi_refusals = stats.abi_refusals,
        plan_fallbacks = stats.plan_fallbacks,
        inert_undeclared_constants = stats.inert_undeclared_constants,
        root_constants_writes = stats.root_constants_writes,
        root_constants_applied = stats.root_constants_applied,
        root_constants_dropped_undeclared = stats.root_constants_dropped_undeclared,
        inert_undeclared_table_kind = stats.inert_undeclared_table_kind,
        pass_target_snapshots = PASS_TARGET_SNAPSHOTS.load(Ordering::Relaxed),
        pass_target_snapshot_bytes = PASS_TARGET_SNAPSHOT_BYTES.load(Ordering::Relaxed),
        pass_target_snapshot_skips = PASS_TARGET_SNAPSHOT_SKIPS.load(Ordering::Relaxed),
        scratch_allocations = PASS_TARGET_SCRATCH_ALLOCATIONS.load(Ordering::Relaxed),
        scratch_reuses = PASS_TARGET_SCRATCH_REUSES.load(Ordering::Relaxed),
        snapshots_present = PASS_TARGET_TOTALS_PUBLISHED.load(Ordering::Relaxed),
        snapshot_reasons = snapshot_reasons,
        pass_classes = pass_classes,
        render_output = render_output,
        draw_state_probe = draw_state_probe,
        descriptor_table_census = descriptor_table_census,
        root_argument_census = root_argument_census,
        pipeline_census = pipeline_census,
        draw_probe = draw_probe,
        fragment_probe = fragment_probe,
        dynamic_slot_bindings = dynamic_slot_bindings,
        root_view_probe = root_view_probe,
        pipeline_pass_compatibility = pipeline_pass_compatibility,
        present_trace = present_trace,
        images = images,
        loaded = !d3dmetal.is_empty(),
        frame_probe = frame_probe,
        draw_trace = draw_trace,
        state_trace = state_trace,
    );

    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|error| {
            format!("cannot create telemetry dir {}: {error}", parent.display())
        })?;
    }
    let temporary = path.with_extension(format!("tmp-{}", process::id()));
    fs::write(&temporary, json)
        .map_err(|error| format!("cannot write telemetry {}: {error}", temporary.display()))?;
    fs::rename(&temporary, path)
        .map_err(|error| format!("cannot publish telemetry {}: {error}", path.display()))
}

#[cfg(target_os = "macos")]
fn run(args: Args) -> Result<(), String> {
    // ADR-016: the daemon must never require D3DMetal. Refuse to start if the
    // launcher's environment already mapped it into this process.
    let loaded = d3dmetal_images();
    if !loaded.is_empty() {
        return Err(format!(
            "a D3DMetal image is already loaded: {}",
            loaded.join(", ")
        ));
    }

    let share = prepare_share(args.share_dir.clone())?;
    let stats = Arc::new(Mutex::new(Stats::default()));

    // ADR-020: on-screen presentation is opt-in. Opening the window before the
    // banner means a requested window that cannot open is a startup failure,
    // never a silent fallback to headless.
    let window = match args.window.clone() {
        Some(config) => {
            let mut open = NativeWindow::open(config)
                .map_err(|error| format!("cannot open the native window: {error}"))?;
            open.enable_input(&share.path)
                .map_err(|error| format!("cannot open the native input page: {error}"))?;
            Some(Arc::new(Mutex::new(open)))
        }
        None => None,
    };

    // Open the one device every connection will share and register the
    // frame-gate pipelines before the banner, so a launcher that waits for
    // `ready` can read their ids.
    let transport = open_transport(&share.path, args.frame_gate, &stats)?;
    victory_metal::macos::registry::initialize_binary_archive(&transport);
    // One content-pipeline handle space for every session: a pipeline
    // translated on the dedicated pipeline connection must not collide with a
    // handle the render session minted in the shared device registry.
    let pipeline_handles = Arc::new(AtomicU64::new(1));

    let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, args.port)))
        .map_err(|error| format!("cannot bind 127.0.0.1:{}: {error}", args.port))?;
    let local = listener
        .local_addr()
        .map_err(|error| format!("cannot read the listener address: {error}"))?;
    if !local.ip().is_loopback() {
        return Err("the listener did not bind to loopback".to_string());
    }
    let port = local.port();

    let (compute_pipeline, graphics_pipeline) = {
        let stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
        (
            pipeline_id(&stats, "compute"),
            pipeline_id(&stats, "graphics"),
        )
    };
    let window_field = args.window.as_ref().map_or_else(String::new, |config| {
        format!(" window={}x{}", config.width, config.height)
    });
    let headless_field = if args.window.is_none() {
        " headless=1"
    } else {
        " headless=0"
    };
    println!(
        "victory-metal-host: ready port={port} pid={} compute_pipeline={compute_pipeline} graphics_pipeline={graphics_pipeline}{window_field}{headless_field}",
        process::id()
    );
    io::stdout()
        .flush()
        .map_err(|error| format!("cannot flush the ready banner: {error}"))?;

    // Every exit of the accept loop assigns the outcome; `--once` returns its
    // render session's result and an accept failure returns the error. The
    // teardown below may replace a success with a D3DMetal/telemetry failure.
    let mut outcome: Result<(), String>;
    // The RENDER session is served on this, the main thread. AppKit window
    // presentation is main-thread-only, and moving it to a session thread
    // aborted the host inside an Objective-C call (ADR-041, Boot #15). Extra
    // connections (the guest's dedicated pipeline channel) are served by the
    // supervisor below, without a window.
    let primary_active = Arc::new(AtomicBool::new(false));
    let stop_extras = Arc::new(AtomicBool::new(false));
    let supervisor = {
        let listener = listener
            .try_clone()
            .map_err(|error| format!("cannot clone the listener: {error}"))?;
        let primary_active = Arc::clone(&primary_active);
        let stop_extras = Arc::clone(&stop_extras);
        let stats = Arc::clone(&stats);
        let transport = Arc::clone(&transport);
        let pipeline_handles = Arc::clone(&pipeline_handles);
        let share_path = share.path.clone();
        let secret = args.secret;
        let aaa_frame = args.aaa_frame;
        thread::spawn(move || {
            if listener.set_nonblocking(true).is_err() {
                return;
            }
            let mut extras: Vec<thread::JoinHandle<()>> = Vec::new();
            while !stop_extras.load(Ordering::Acquire) {
                extras.retain(|extra| !extra.is_finished());
                let active = extras.len();
                // Only while a render session is running: a render connection
                // itself must never be mistaken for an extra session.
                if !primary_active.load(Ordering::Acquire) || active + 1 >= MAX_CONCURRENT_SESSIONS
                {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                let accepted = match listener.accept() {
                    Ok(accepted) => accepted,
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        eprintln!("victory-metal-host: extra-session accept failed: {error}");
                        break;
                    }
                };
                let (stream, peer) = accepted;
                if !peer.ip().is_loopback() {
                    eprintln!("victory-metal-host: refused a non-loopback peer {peer}");
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }
                let stats = Arc::clone(&stats);
                let transport = Arc::clone(&transport);
                let pipeline_handles = Arc::clone(&pipeline_handles);
                let share_path = share_path.clone();
                let stop = Arc::clone(&stop_extras);
                extras.push(thread::spawn(move || {
                    if let Err(error) = serve_session(
                        stream,
                        peer,
                        &share_path,
                        secret,
                        &stats,
                        &transport,
                        None,
                        &pipeline_handles,
                        aaa_frame,
                        &stop,
                    ) {
                        {
                            let mut stats =
                                stats.lock().unwrap_or_else(|poison| poison.into_inner());
                            stats.last_error = Some(one_line(&error));
                        }
                        eprintln!("victory-metal-host: {error}");
                    }
                }));
            }
            for extra in extras {
                let _ = extra.join();
            }
        })
    };

    loop {
        let (stream, peer) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                outcome = Err(format!("accept failed: {error}"));
                break;
            }
        };
        if !peer.ip().is_loopback() {
            // Binding is loopback-only, so this cannot normally happen; refuse
            // the one peer instead of taking the daemon down for every session.
            eprintln!("victory-metal-host: refused a non-loopback peer {peer}");
            let _ = stream.shutdown(Shutdown::Both);
            continue;
        }

        // The render session runs here, on the main thread, so the window and
        // the Metal device keep the thread affinity the host has always had.
        primary_active.store(true, Ordering::Release);
        outcome = serve_session(
            stream,
            peer,
            &share.path,
            args.secret,
            &stats,
            &transport,
            window.clone(),
            &pipeline_handles,
            args.aaa_frame,
            &stop_extras,
        );
        primary_active.store(false, Ordering::Release);
        // `--once` serves this guest: its render session here and its pipeline
        // session on the supervisor. Only the render result is the exit status.
        if args.once {
            break;
        }
        if let Err(error) = &outcome {
            eprintln!("victory-metal-host: {error}");
        }
    }
    stop_extras.store(true, Ordering::Release);
    let _ = supervisor.join();
    victory_metal::macos::registry::flush_binary_archive();

    // `--once` teardown must not hang: closing the window is a synchronous
    // orderOut/close with no nested run loop.
    if let Some(window) = &window {
        window
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .close();
    }

    let loaded = d3dmetal_images();
    if !loaded.is_empty() && outcome.is_ok() {
        outcome = Err(format!(
            "a D3DMetal image was loaded during the session: {}",
            loaded.join(", ")
        ));
    }

    // One final `frame_probe=...` line in host.log, even when the last sample
    // happened many frames before teardown. Off (no report) prints nothing.
    if let Some(report) = victory_metal::macos::present::frame_probe_report() {
        eprintln!("{}", report.log_line());
    }

    // C69: drain and close any probed framegraph frames first, so their pass
    // and present lines precede the summary. Off (variable unset) prints
    // nothing and reads no sample. The GPU is idle at teardown, so the orderly
    // wait only lets the last probe's deferred reads finish; it never blocks a
    // render submission.
    if victory_metal::macos::framegraph::enabled() {
        let _ = transport.wait_for_gpu();
        victory_metal::macos::framegraph::flush();
        if let Some(summary) = victory_metal::macos::framegraph::summary_line() {
            eprintln!("{summary}");
        }
    }

    // Cycle 31B: one bounded colour verdict line. It exists so nobody reads a
    // zero `rt_nonzero_bytes_max` as a colour measurement when no attachment
    // was actually sampled: `rt_sampled` and `rt_verdict` say which case a boot
    // is in, `rt_max_pipeline` names the pipeline whose sampled target held the
    // most non-zero bytes, and the pass-sample counters say whether a skip or a
    // failure stood in for a measurement.
    //
    // Cycle 32 adds the colour verdict (pixels, non-zero pixels, luma buckets,
    // min/max/mean RGBA) and the process-wide root-constants pair, labelled
    // `global`: the same line now answers "were the transform constants applied
    // AND did the target get pixels". A pixel field that was not classified is
    // printed as `-` with `rt_pixels_known=false`, never as a zero.
    {
        let verdict = victory_metal::macos::trace::pipeline_census().verdict();
        let state_trace = victory_metal::macos::render::state_trace::report();
        let sample = victory_metal::macos::trace::StateSampleVerdict {
            sampled_passes: state_trace.pass_sampled_passes,
            sample_failures: state_trace.pass_sample_failures,
            sample_skips: state_trace.pass_sample_skips,
            skip_reason: state_trace.pass_sample_skip_reason,
        };
        let report = victory_metal::macos::present::frame_probe_report();
        let (non_black, frame_crc) = report
            .as_ref()
            .map_or((0, 0), |probe| (probe.non_black_pixels, probe.frame_crc));
        let color = verdict.rt_color;
        let pixels = color.map_or_else(|| "-".to_string(), |color| color.pixels.to_string());
        let nonzero_pixels =
            color.map_or_else(|| "-".to_string(), |color| color.nonzero_pixels.to_string());
        let buckets = color.map_or_else(
            || "-".to_string(),
            |color| color.unique_luma_buckets.to_string(),
        );
        let rgba = |rgba: Option<[u8; 4]>| {
            rgba.map_or_else(
                || "-".to_string(),
                |[red, green, blue, alpha]| format!("{red:02x}{green:02x}{blue:02x}{alpha:02x}"),
            )
        };
        eprintln!(
            "victory-metal-host: frame_verdict rt_sampled={} rt_verdict={} \
             rt_sampled_rows={} rt_max_pipeline={} rt_nonzero_bytes_max={} \
             rt_pixels_known={} rt_sample_pixels={} rt_nonzero_pixels={} \
             rt_unique_luma_buckets={} rt_min_rgba={} rt_max_rgba={} rt_mean_rgba={} \
             root_constants_applied={} root_constants_dropped={} root_constants_scope=global \
             pass_sampled_passes={} pass_sample_failures={} pass_sample_skips={} \
             pass_sample_skip_reason={} pass_sample_pixels={} pass_nonzero_pixels={} \
             pass_sample_luma_buckets={} non_black_pixels={} frame_crc={:016x}",
            verdict.rt_sampled(),
            verdict.rt_verdict(),
            verdict.rt_sampled_rows,
            verdict
                .rt_max_pipeline
                .map_or_else(|| "-1".to_string(), |id| id.to_string()),
            verdict.rt_nonzero_bytes_max,
            color.is_some(),
            pixels,
            nonzero_pixels,
            buckets,
            rgba(color.map(|color| color.min_rgba)),
            rgba(color.map(|color| color.max_rgba)),
            rgba(color.map(|color| color.mean_rgba)),
            transport.root_constants_applied_count(),
            transport.root_constants_dropped_undeclared_count(),
            sample.sampled_passes,
            sample.sample_failures,
            sample.sample_skips,
            sample.skip_reason,
            state_trace.pass_sample_pixels,
            state_trace.pass_nonzero_pixels,
            state_trace.pass_sample_luma_buckets,
            non_black,
            frame_crc,
        );
    }

    // Cycle 53: the per-bucket buffer-range census, printed once with each
    // bucket's total so no site can hide behind an earlier one.
    victory_metal::macos::device::report_buffer_range_misses();

    // Cycle 22: one bounded refusal summary in host.log, so a boot digest can
    // read the count, the per-class map, the command family and the last named
    // reason without opening telemetry.json. The reason is already sanitized,
    // bounded and single-line.
    {
        let stats = stats.lock().unwrap_or_else(|poison| poison.into_inner());
        let refusals = &stats.refusals;
        let classes = refusals
            .classes
            .iter()
            .map(|(class, count)| format!("{class}:{count}"))
            .collect::<Vec<_>>()
            .join(",");
        let families = refusals
            .families
            .iter()
            .map(|(family, count)| format!("{family}:{count}"))
            .collect::<Vec<_>>()
            .join(",");
        eprintln!(
            "victory-metal-host: refusals answered={} classified={} unnamed={} \
             classes={{{classes}}} families={{{families}}} last_class={} \
             last_family={} last_reason={}",
            stats.refused,
            refusals.refusals,
            refusals.unnamed,
            refusals.last_class.unwrap_or("none"),
            refusals.last_family.unwrap_or("none"),
            refusals.last_reason.as_deref().unwrap_or("none"),
        );
    }

    if let Some(path) = args.telemetry_json.as_deref() {
        let mut snapshot = stats
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        if let Some(pool) = victory_metal::ipc_host::shared_pool_stats() {
            snapshot.pool_status = victory_metal::ipc_host::shared_pool_status();
            snapshot.pool = pool;
        }
        // Cycle 53: the census is read once, at the boot boundary, after every
        // submission has been counted.
        snapshot.buffer_range_miss_census =
            victory_metal::macos::device::buffer_range_miss_census_json();
        if let Err(error) = write_telemetry(path, port, &snapshot, &loaded) {
            if outcome.is_ok() {
                outcome = Err(error);
            }
        }
    }

    outcome
}

#[cfg(target_os = "macos")]
impl Clone for Stats {
    fn clone(&self) -> Self {
        Self {
            sessions: self.sessions,
            submissions: self.submissions,
            frames: self.frames,
            refused: self.refused,
            frame_ms: self.frame_ms.clone(),
            unsupported: self.unsupported.clone(),
            allocations: self.allocations,
            bytes_mapped: self.bytes_mapped,
            pipelines: self.pipelines.clone(),
            graphics_status: self.graphics_status,
            present_status: self.present_status,
            present_texture_id: self.present_texture_id,
            present_checksum: self.present_checksum,
            compute: self.compute.clone(),
            refusals: self.refusals.clone(),
            pipeline_refusal_classes: self.pipeline_refusal_classes.clone(),
            window_presented: self.window_presented,
            window_last_present: self.window_last_present,
            window_intervals_ms: self.window_intervals_ms.clone(),
            window_drawables: self.window_drawables,
            window_error: self.window_error.clone(),
            last_error: self.last_error.clone(),
            host_translated_stages: self.host_translated_stages,
            host_pipeline_translations_ok: self.host_pipeline_translations_ok,
            host_pipeline_translations_refused: self.host_pipeline_translations_refused,
            host_pipeline_cache_hits: self.host_pipeline_cache_hits,
            vertex_layout_guest: self.vertex_layout_guest,
            vertex_layout_signature: self.vertex_layout_signature,
            vertex_layout_ia_stride_unknown: self.vertex_layout_ia_stride_unknown,
            host_translation_reason: self.host_translation_reason.clone(),
            texture_registration_refusals: self.texture_registration_refusals,
            title_map: self.title_map,
            texture_registration_reason: self.texture_registration_reason.clone(),
            pool_status: self.pool_status,
            pool: self.pool,
            draws_encoded: self.draws_encoded,
            draws_indexed_encoded: self.draws_indexed_encoded,
            dispatches_encoded: self.dispatches_encoded,
            mesh_dispatches_encoded: self.mesh_dispatches_encoded,
            indirect_encoded: self.indirect_encoded,
            render_passes_encoded: self.render_passes_encoded,
            clear_ops_folded: self.clear_ops_folded,
            clear_ops_pass_load: self.clear_ops_pass_load,
            unknown_handle_site: self.unknown_handle_site.clone(),
            unknown_handle_id: self.unknown_handle_id,
            buffer_range_miss_census: self.buffer_range_miss_census.clone(),
            memory_space_bound: self.memory_space_bound,
            memory_space_bytes: self.memory_space_bytes,
            descriptor_table_inert: self.descriptor_table_inert,
            descriptor_table_stale: self.descriptor_table_stale,
            root_argument_census: self.root_argument_census.clone(),
            abi_bound_parameters: self.abi_bound_parameters,
            abi_unbound_parameters: self.abi_unbound_parameters,
            abi_bound_bytes: self.abi_bound_bytes,
            abi_stale_parameters_dropped: self.abi_stale_parameters_dropped,
            abi_refusals: self.abi_refusals,
            plan_fallbacks: self.plan_fallbacks,
            inert_undeclared_constants: self.inert_undeclared_constants,
            root_constants_writes: self.root_constants_writes,
            root_constants_applied: self.root_constants_applied,
            root_constants_dropped_undeclared: self.root_constants_dropped_undeclared,
            inert_undeclared_table_kind: self.inert_undeclared_table_kind,
        }
    }
}

/// Hermetic proofs for the folded `frame_probe` telemetry object (ADR-049).
///
/// The test builds reports directly instead of running a window or a Metal
/// device, so it is a pure key-set and serialisation contract.
#[cfg(all(test, target_os = "macos"))]
mod frame_probe_json_tests {
    use super::*;
    use victory_metal::macos::present::{FRAME_PROBE_DEFAULT_EVERY, FrameProbeReport};

    /// Every key `frame_probe` must carry, in the emitted order.
    const PROBE_KEYS: [&str; 14] = [
        "sampled_frames",
        "probe_pixels",
        "last_sampled_frame",
        "non_black_pixels",
        "unique_luma_buckets",
        "uniform_color",
        "nonzero_bytes",
        "frame_crc",
        "sample_cost_us",
        "dropped_samples",
        "fallback_clear",
        "probe_every",
        "failure",
        "full_surface",
    ];

    /// The object's keys in order: every quoted token followed by a colon.
    ///
    /// Values here are numbers, `null`, booleans or short plain strings, so a
    /// value can never look like a key (no embedded `":`), and scanning for
    /// `"name":` is enough for a key-set assertion.
    fn object_keys(json: &str) -> Vec<String> {
        let bytes = json.as_bytes();
        let mut keys = Vec::new();
        let mut index = 0;
        // ADR-068: `rt_evidence` is a nested object. Only the outer key set is
        // asserted here; the nested members are covered by the trace unit tests.
        let mut depth = 0usize;
        while index < bytes.len() {
            match bytes[index] {
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                b'"' => {
                    let start = index + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b'"' {
                        end += 1;
                    }
                    if end < bytes.len() {
                        if depth <= 1 && json[end + 1..].trim_start().starts_with(':') {
                            keys.push(json[start..end].to_string());
                        }
                        index = end + 1;
                        continue;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        keys
    }

    /// A one-line, balanced JSON object with exactly `PROBE_KEYS`.
    fn assert_complete_probe_object(json: &str) {
        assert!(!json.contains('\n'), "one line: {json}");
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
        assert_eq!(object_keys(json), PROBE_KEYS, "{json}");
    }

    /// A sampled report folds every new field into the object. The values are
    /// the marker numbers, so a field wired to the wrong report member fails.
    #[test]
    fn the_sampled_probe_json_carries_every_report_field() {
        let report = FrameProbeReport {
            sampled_frames: 7,
            probe_pixels: 4096,
            last_sampled_frame: Some(180),
            non_black_pixels: 12,
            unique_luma_buckets: 3,
            frame_crc: 0x0123_4567_89AB_CDEF,
            dropped_samples: 2,
            fallback_clear: false,
            probe_every: 60,
            failure: None,
            uniform_color: "transparent_black".to_string(),
            sample_cost_us: 42,
            nonzero_bytes: 0,
            ..Default::default()
        };

        let json = frame_probe_json_for(Some(&report), None);
        assert_complete_probe_object(&json);
        for expected in [
            "\"sampled_frames\": 7",
            "\"probe_pixels\": 4096",
            "\"last_sampled_frame\": 180",
            "\"non_black_pixels\": 12",
            "\"unique_luma_buckets\": 3",
            "\"uniform_color\": \"transparent_black\"",
            "\"nonzero_bytes\": 0",
            "\"frame_crc\": 81985529216486895",
            "\"sample_cost_us\": 42",
            "\"dropped_samples\": 2",
            "\"fallback_clear\": false",
            "\"probe_every\": 60",
            "\"failure\": null",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// A report that never named a colour emits `uniform_color: null` (not the
    /// internal `none` placeholder) without dropping the key.
    #[test]
    fn an_unnamed_uniform_color_is_json_null_not_a_placeholder() {
        let report = FrameProbeReport::default();
        let json = frame_probe_json_for(Some(&report), None);
        assert_complete_probe_object(&json);
        assert!(json.contains("\"uniform_color\": null"), "{json}");
        assert!(!json.contains("\"none\""), "{json}");
    }

    /// The opted-in-but-never-sampled object has the identical key set, so a
    /// reader never needs a second parser for a boot that presented no frame.
    #[test]
    fn the_not_sampled_probe_json_has_the_same_key_set() {
        let json = frame_probe_json_for(None, Some(FRAME_PROBE_DEFAULT_EVERY));
        assert_complete_probe_object(&json);
        assert!(
            json.contains("\"failure\": \"probe_not_sampled\""),
            "{json}"
        );
        assert!(json.contains("\"uniform_color\": null"), "{json}");
        assert!(json.contains("\"last_sampled_frame\": null"), "{json}");
        assert!(json.contains("\"probe_every\": 60"), "{json}");
        assert!(json.contains("\"nonzero_bytes\": 0"), "{json}");
        assert!(json.contains("\"sample_cost_us\": 0"), "{json}");
        assert!(json.contains("\"fallback_clear\": false"), "{json}");
    }

    /// No opt-in at all stays JSON `null`: the probe never ran and telemetry
    /// says so instead of reporting a fabricated zero-sample object.
    #[test]
    fn no_probe_opt_in_serialises_as_json_null() {
        assert_eq!(frame_probe_json_for(None, None), "null");
    }

    /// ADR-049 default: the probe samples every 60th presented frame.
    #[test]
    fn the_default_probe_interval_is_sixty_frames() {
        assert_eq!(FRAME_PROBE_DEFAULT_EVERY, 60);
    }
}

/// Hermetic proofs for the folded `draw_trace` telemetry object (ADR-053).
///
/// The test builds reports directly, so it never arms the process-wide tracer
/// and never touches a Metal device.
#[cfg(all(test, target_os = "macos"))]
mod draw_trace_json_tests {
    use super::*;
    use victory_metal::macos::trace::TraceReport;

    /// Every key `draw_trace` must carry, in the emitted order.
    const DRAW_TRACE_KEYS: [&str; 17] = [
        "enabled",
        "traced_work",
        "traced_passes",
        "last_offscreen_nonzero_bytes",
        "last_offscreen_distinct_values",
        "last_offscreen_distinct_pixels",
        "rt_nonzero_bytes",
        "rt_distinct_pixels",
        "sampled_textures_zero",
        "pass_target_snapshots",
        "pass_target_snapshots_present",
        "composition_copies",
        "composition_copies_present",
        "failure",
        "work_details",
        "rt_evidence",
        "sampled_textures",
    ];

    fn object_keys(json: &str) -> Vec<String> {
        let bytes = json.as_bytes();
        let mut keys = Vec::new();
        let mut index = 0;
        // ADR-068: `rt_evidence` is a nested object. Only the outer key set is
        // asserted here; the nested members are covered by the trace unit tests.
        let mut depth = 0usize;
        while index < bytes.len() {
            match bytes[index] {
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                b'"' => {
                    let start = index + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b'"' {
                        end += 1;
                    }
                    if end < bytes.len() {
                        if depth <= 1 && json[end + 1..].trim_start().starts_with(':') {
                            keys.push(json[start..end].to_string());
                        }
                        index = end + 1;
                        continue;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        keys
    }

    fn assert_complete_object(json: &str) {
        assert!(!json.contains('\n'), "one line: {json}");
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
        assert_eq!(object_keys(json), DRAW_TRACE_KEYS, "{json}");
    }

    /// The off object still carries every key, with `enabled: false` and zero
    /// counters, so Boot #23 can tell "not armed" from "armed, saw nothing".
    #[test]
    fn a_disabled_report_carries_the_full_key_set() {
        let json = draw_trace_json_for(&TraceReport::default());
        assert_complete_object(&json);
        for expected in [
            "\"enabled\": false",
            "\"traced_work\": 0",
            "\"traced_passes\": 0",
            "\"last_offscreen_nonzero_bytes\": 0",
            "\"last_offscreen_distinct_values\": 0",
            "\"last_offscreen_distinct_pixels\": 0",
            "\"rt_nonzero_bytes\": 0",
            "\"rt_distinct_pixels\": 0",
            "\"sampled_textures_zero\": 0",
            "\"pass_target_snapshots\": 0",
            "\"pass_target_snapshots_present\": false",
            "\"composition_copies\": 0",
            "\"composition_copies_present\": false",
            "\"failure\": null",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Marker values prove each field is wired to the right report member.
    #[test]
    fn a_traced_report_folds_every_field() {
        let report = TraceReport {
            enabled: true,
            traced_work: 10,
            traced_passes: 4,
            last_offscreen_nonzero_bytes: 28_671,
            last_offscreen_distinct_values: 7,
            last_offscreen_distinct_pixels: 3,
            failure: Some("short-readback".to_string()),
        };
        let json = draw_trace_json_for(&report);
        assert_complete_object(&json);
        for expected in [
            "\"enabled\": true",
            "\"traced_work\": 10",
            "\"traced_passes\": 4",
            "\"last_offscreen_nonzero_bytes\": 28671",
            "\"last_offscreen_distinct_values\": 7",
            "\"last_offscreen_distinct_pixels\": 3",
            "\"rt_nonzero_bytes\": 28671",
            "\"rt_distinct_pixels\": 3",
            "\"failure\": \"short-readback\"",
            "\"work_details\": {",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Cycle 26: the transport totals are wired to their own members, and a
    /// missing `pass_target_snapshots` accessor publishes `0` with
    /// `present: false` instead of a fabricated value.
    #[test]
    fn the_transport_totals_are_wired_to_their_members() {
        let totals = TransportSnapshotTotals {
            pass_target_snapshots: 17,
            pass_target_snapshots_present: true,
            composition_copies: 23,
            composition_copies_present: true,
        };
        let json = draw_trace_json_for_with_transport(&TraceReport::default(), &totals);
        assert_complete_object(&json);
        for expected in [
            "\"pass_target_snapshots\": 17",
            "\"pass_target_snapshots_present\": true",
            "\"composition_copies\": 23",
            "\"composition_copies_present\": true",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        // The live accessor path keeps the explicit unknown flag.
        let unknown = TransportSnapshotTotals::default();
        let json = draw_trace_json_for_with_transport(&TraceReport::default(), &unknown);
        assert!(json.contains("\"pass_target_snapshots\": 0"), "{json}");
        assert!(
            json.contains("\"pass_target_snapshots_present\": false"),
            "{json}"
        );
    }

    /// Every top-level key telemetry carried before ADR-053 is still emitted,
    /// and `draw_trace` is the one addition. `write_telemetry` is exercised
    /// with default stats, so this is a pure serialisation contract.
    #[test]
    fn telemetry_keeps_every_legacy_key_and_adds_draw_trace() {
        let path = std::env::temp_dir().join(format!(
            "victory-telemetry-keys-{}.json",
            std::process::id()
        ));
        write_telemetry(&path, 1, &Stats::default(), &[]).expect("telemetry writes");
        let json = std::fs::read_to_string(&path).expect("telemetry reads");
        let _ = std::fs::remove_file(&path);

        const KEYS: &[&str] = &[
            "host",
            "pid",
            "port",
            "sessions",
            "submissions",
            "frames",
            "refused_submissions",
            "refusals_classified",
            "unnamed_refusals",
            "refused_indexed_draws",
            "refusal_classes",
            "host_refusal_classes",
            "refusal_families",
            "last_refusal_class",
            "last_refusal_family",
            "last_refusal_reason",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "fps",
            "allocations",
            "bytes_mapped",
            "unsupported_opcodes",
            "pipelines",
            "graphics_status",
            "present_status",
            "present_checksum",
            "window_presented",
            "window_interval_samples",
            "window_p50_ms",
            "window_p95_ms",
            "window_p99_ms",
            "window_drawables",
            "window_error",
            "last_error",
            "pool_status",
            "pool_jobs",
            "pool_cache_hits",
            "disk_cache_hits",
            "pool_cache_misses",
            "disk_cache_misses",
            "pool_worker_jobs",
            "pool_worker_starts",
            "pool_worker_restarts",
            "host_translated_stages",
            "host_translated_stage_vertex",
            "host_translated_stage_pixel",
            "host_translated_stage_mesh",
            "host_translated_stage_object",
            "host_translated_stage_compute",
            "host_pipeline_translations_ok",
            "host_pipeline_translations_refused",
            "pipeline_refusal_classes",
            "host_pipeline_cache_hits",
            "compute_stages_translated",
            "compute_pipelines_registered",
            "compute_threadgroup_parsed",
            "compute_threadgroup_missing",
            "compute_threadgroup_invalid",
            "compute_dispatches_attempted",
            "compute_dispatches_encoded",
            "compute_dispatches_refused",
            "compute_refusal_classes",
            "compute_last_refusal_reason",
            "vertex_layout_guest",
            "vertex_layout_signature",
            "vertex_layout_ia_stride_unknown",
            "host_translation_reason",
            "texture_registration_refusals",
            "texture_registration_reason",
            "draws_encoded",
            "draw_indexed_encoded",
            "dispatches_encoded",
            "mesh_dispatches_encoded",
            "indirect_encoded",
            "render_passes_encoded",
            "clear_ops_encoded",
            "clear_ops_folded",
            "clear_ops_pass_load",
            "unknown_handle_site",
            "unknown_handle_id",
            "buffer_range_miss_census",
            "memory_space_bound",
            "memory_space_bytes",
            "memory_space_updates",
            "memory_space_pages",
            "memory_space_invalidations",
            "memory_space_bindings",
            "memory_space_misses",
            "memory_space_declared_stages",
            "memory_space_ranges",
            "memory_space_heap_pairs",
            "memory_space_gate_checks",
            "memory_space_requests",
            "memory_space_no_map",
            "title_map_received",
            "title_map_applied",
            "title_map_updates",
            "title_map_refusals",
            "title_map_published",
            "title_map_published_ranges",
            "title_map_missing",
            "title_map_ranges",
            "descriptor_table_inert_acceptances",
            "descriptor_table_stale_refusals",
            "pass_target_snapshots",
            "pass_target_snapshot_bytes",
            "pass_target_snapshot_skips",
            "pass_target_snapshot_scratch",
            "pass_target_snapshots_present",
            "pass_target_snapshot_reasons",
            "pass_classes",
            "abi_bound_parameters",
            "abi_unbound_parameters",
            "abi_bound_bytes",
            "abi_stale_parameters_dropped",
            "abi_refusals",
            "plan_fallbacks",
            "inert_undeclared_constants",
            "root_constants_writes",
            "root_constants_applied",
            "root_constants_dropped_undeclared",
            "inert_undeclared_table_kind",
            "render_output",
            "descriptor_table_refusal_census",
            "root_argument_census",
            "pipeline_census",
            "draw_probe",
            "fragment_probe",
            "draw_state_probe",
            "dynamic_slot_bindings",
            "root_view_probe",
            "pipeline_pass_compatibility",
            "present_trace",
            "draw_trace",
            "state_trace",
            "d3dmetal_loaded",
            "d3dmetal_images",
            "d3dmetal_fallback_count",
            "frame_probe",
        ];
        let keys: Vec<String> = json
            .lines()
            .filter_map(|line| {
                let rest = line.trim_start().strip_prefix('"')?;
                let end = rest.find('"')?;
                rest[end + 1..]
                    .trim_start()
                    .starts_with(':')
                    .then(|| rest[..end].to_string())
            })
            .collect();
        assert_eq!(keys, KEYS, "{json}");
        assert!(
            json.contains("  \"draw_trace\": {"),
            "draw_trace is a nested object, not a scalar: {json}"
        );
        assert!(
            json.contains("  \"state_trace\": {"),
            "state_trace is a nested object, not a scalar: {json}"
        );
    }

    /// ADR-061: the three vertex-layout counters are published under stable
    /// names, so Boot #32 can read the guest/signature split and the number of
    /// slots that needed a packed stride.
    #[test]
    fn telemetry_publishes_the_vertex_layout_counters() {
        let path = std::env::temp_dir().join(format!(
            "victory-telemetry-vertex-layout-{}.json",
            std::process::id()
        ));
        let stats = Stats {
            vertex_layout_guest: 12,
            vertex_layout_signature: 3,
            vertex_layout_ia_stride_unknown: 2,
            ..Stats::default()
        };
        write_telemetry(&path, 1, &stats, &[]).expect("telemetry writes");
        let json = std::fs::read_to_string(&path).expect("telemetry reads");
        let _ = std::fs::remove_file(&path);
        for expected in [
            "\"vertex_layout_guest\": 12",
            "\"vertex_layout_signature\": 3",
            "\"vertex_layout_ia_stride_unknown\": 2",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Cycle 18B: `state_trace` is a nested object with its own key contract,
    /// and it is emitted even with the trace off so Boot #33 can tell "not
    /// armed" from "armed and saw nothing".
    #[test]
    fn telemetry_publishes_the_state_trace_object() {
        let path = std::env::temp_dir().join(format!(
            "victory-telemetry-state-trace-{}.json",
            std::process::id()
        ));
        write_telemetry(&path, 1, &Stats::default(), &[]).expect("telemetry writes");
        let json = std::fs::read_to_string(&path).expect("telemetry reads");
        let _ = std::fs::remove_file(&path);
        assert!(
            json.contains("  \"state_trace\": {"),
            "state_trace is a nested object: {json}"
        );
        for expected in [
            "\"pass_nonzero_after_draw\":",
            "\"depth_state_invented_suppressed\":",
            "\"blend_write_mask_zero\":",
            "\"topology_triangle\":",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }
}

/// Hermetic proofs for the Cycle 24 telemetry additions.
///
/// Boot #46 reads `telemetry.json` alone, so these tests pin the two inert
/// acceptance counters and the flat `render_output` object. They build stats and
/// a probe report directly and never touch a Metal device, the environment or
/// the process-wide probe cell.
#[cfg(all(test, target_os = "macos"))]
mod cycle_24_telemetry_tests {
    use super::*;
    use victory_metal::macos::present::FrameProbeReport;

    fn read_telemetry(label: &str, stats: &Stats) -> String {
        let path = std::env::temp_dir().join(format!(
            "victory-telemetry-cycle24-{}-{label}.json",
            std::process::id(),
        ));
        write_telemetry(&path, 1, stats, &[]).expect("telemetry writes");
        let json = std::fs::read_to_string(&path).expect("telemetry reads");
        let _ = std::fs::remove_file(&path);
        json
    }

    /// The two inert-acceptance counters reach `telemetry.json` beside
    /// `plan_fallbacks`, with the values the transport counted.
    #[test]
    fn telemetry_publishes_the_inert_acceptance_counters() {
        let stats = Stats {
            inert_undeclared_constants: 587,
            inert_undeclared_table_kind: 3,
            root_constants_writes: 990,
            root_constants_applied: 0,
            root_constants_dropped_undeclared: 990,
            ..Stats::default()
        };
        let json = read_telemetry("inert", &stats);
        for line in json.lines().filter(|line| {
            line.contains("inert_undeclared") || line.trim_start().starts_with("\"render_output\"")
        }) {
            println!("{line}");
        }
        for expected in [
            "\"inert_undeclared_constants\": 587",
            "\"inert_undeclared_table_kind\": 3",
            "\"root_constants_writes\": 990",
            "\"root_constants_applied\": 0",
            "\"root_constants_dropped_undeclared\": 990",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// The flat `render_output` object repeats the six values with the marker
    /// numbers, so a reader never has to join `draw_trace` and `frame_probe`.
    ///
    /// Cycle 28 appends `non_black_pixels` and the five verdict aggregates with
    /// their own marker numbers: a field wired to the wrong report or census
    /// member fails here.
    #[test]
    fn render_output_repeats_the_six_values() {
        let stats = Stats {
            draws_encoded: 11,
            draws_indexed_encoded: 9624,
            ..Stats::default()
        };
        let report = FrameProbeReport {
            sampled_frames: 1,
            nonzero_bytes: 123,
            non_black_pixels: 12,
            unique_luma_buckets: 1,
            frame_crc: 0x0123_4567_89AB_CDEF,
            ..Default::default()
        };
        let verdict = victory_metal::macos::trace::PipelineVerdict {
            drawing_pipelines: 5,
            drawing_pipelines_armed: 2,
            visibility_armed_draws: 8_940,
            visibility_samples_passed: 0,
            rt_nonzero_bytes_max: 4_096,
            rt_sampled_rows: 2,
            rt_max_pipeline: Some(2),
            rt_color: Some(victory_metal::macos::trace::RtColorVerdict {
                pixels: 4_096,
                nonzero_pixels: 1_024,
                unique_luma_buckets: 3,
                min_rgba: [0, 0, 0, 255],
                max_rgba: [255, 32, 0, 255],
                mean_rgba: [12, 1, 0, 255],
            }),
        };
        let state_sample = victory_metal::macos::trace::StateSampleVerdict {
            sampled_passes: 6,
            sample_failures: 0,
            sample_skips: 1,
            skip_reason: "msaa_dont_care_store",
        };
        let json = render_output_json_for(
            &stats,
            Some(&report),
            28671,
            5,
            &verdict,
            &state_sample,
            true,
        );
        println!("render_output={json}");
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
        for expected in [
            "\"draws_encoded\": 11",
            "\"draw_indexed_encoded\": 9624",
            "\"rt_nonzero_bytes\": 28671",
            "\"sampled_textures_zero\": 5",
            "\"non_black_pixels\": 12",
            "\"unique_luma_buckets\": 1",
            "\"frame_crc\": 81985529216486895",
            "\"frame_probe_sampled\": true",
            "\"draw_trace_enabled\": true",
            "\"drawing_pipelines\": 5",
            "\"drawing_pipelines_armed\": 2",
            "\"visibility_armed_draws\": 8940",
            "\"visibility_samples_passed\": 0",
            "\"rt_nonzero_bytes_max\": 4096",
            "\"rt_sampled\": true",
            "\"rt_sampled_rows\": 2",
            "\"rt_max_pipeline\": 2",
            "\"rt_verdict\": \"measured_nonzero\"",
            "\"rt_pixels_known\": true",
            "\"rt_sample_pixels\": 4096",
            "\"rt_nonzero_pixels\": 1024",
            "\"rt_unique_luma_buckets\": 3",
            "\"rt_min_rgba\": [0, 0, 0, 255]",
            "\"rt_max_rgba\": [255, 32, 0, 255]",
            "\"rt_mean_rgba\": [12, 1, 0, 255]",
            "\"root_constants_applied\": 0",
            "\"root_constants_dropped\": 0",
            "\"root_constants_scope\": \"global\"",
            "\"pass_sampled_passes\": 6",
            "\"pass_sample_failures\": 0",
            "\"pass_sample_skips\": 1",
            "\"pass_sample_skip_reason\": \"msaa_dont_care_store\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Without a sampled probe the six values are explicit zeros and the object
    /// says so; no sample is invented.
    ///
    /// Cycle 31B pins the combination this boot could not tell apart: a zero
    /// `rt_nonzero_bytes_max` with no sampled row is `rt_verdict: "unmeasured"`,
    /// never a measured zero.
    #[test]
    fn render_output_without_a_probe_publishes_flagged_zeros() {
        let json = render_output_json_for(
            &Stats::default(),
            None,
            0,
            0,
            &victory_metal::macos::trace::PipelineVerdict::default(),
            &victory_metal::macos::trace::StateSampleVerdict::default(),
            false,
        );
        for expected in [
            "\"draws_encoded\": 0",
            "\"draw_indexed_encoded\": 0",
            "\"rt_nonzero_bytes\": 0",
            "\"sampled_textures_zero\": 0",
            "\"non_black_pixels\": 0",
            "\"unique_luma_buckets\": 0",
            "\"frame_crc\": 0",
            "\"frame_probe_sampled\": false",
            "\"draw_trace_enabled\": false",
            "\"drawing_pipelines\": 0",
            "\"visibility_armed_draws\": 0",
            "\"visibility_samples_passed\": 0",
            "\"rt_nonzero_bytes_max\": 0",
            "\"rt_sampled\": false",
            "\"rt_sampled_rows\": 0",
            "\"rt_max_pipeline\": null",
            "\"rt_verdict\": \"unmeasured\"",
            "\"rt_pixels_known\": false",
            "\"rt_sample_pixels\": null",
            "\"rt_unique_luma_buckets\": null",
            "\"root_constants_scope\": \"global\"",
            "\"pass_sampled_passes\": 0",
            "\"pass_sample_failures\": 0",
            "\"pass_sample_skips\": 0",
            "\"pass_sample_skip_reason\": \"none\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        // A measured zero is a different verdict from an unmeasured one.
        let measured = victory_metal::macos::trace::PipelineVerdict {
            rt_sampled_rows: 1,
            rt_max_pipeline: Some(3),
            ..victory_metal::macos::trace::PipelineVerdict::default()
        };
        let json = render_output_json_for(
            &Stats::default(),
            None,
            0,
            0,
            &measured,
            &victory_metal::macos::trace::StateSampleVerdict::default(),
            false,
        );
        assert!(json.contains("\"rt_verdict\": \"measured_zero\""), "{json}");
        assert!(json.contains("\"rt_sampled\": true"), "{json}");
    }

    /// `write_telemetry` emits `render_output` as a nested object at top level.
    #[test]
    fn telemetry_publishes_the_flat_render_output_object() {
        let json = read_telemetry("render-output", &Stats::default());
        assert!(
            json.contains("  \"render_output\": {"),
            "render_output is a nested object: {json}"
        );
        for expected in [
            "\"draws_encoded\": 0",
            "\"draw_indexed_encoded\": 0",
            "\"rt_nonzero_bytes\": 0",
            "\"sampled_textures_zero\": 0",
            "\"unique_luma_buckets\": 0",
            "\"frame_crc\": 0",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Cycle 25: the root-argument census is published as a bounded object
    /// beside `descriptor_table_refusal_census`, with every keyed field, and it
    /// is present even when nothing was recorded.
    #[test]
    fn telemetry_publishes_the_root_argument_census_object() {
        use victory_metal::macos::trace::{
            OUTCOME_REFUSED, PLAN_KIND_ROOT_VIEW, ROOT_DOMAIN_GRAPHICS,
            ROOT_REASON_NO_DECLARED_PARAMETER, RootArgumentCensus, RootArgumentCount,
            RootArgumentKey,
        };

        let empty = read_telemetry("root-census-empty", &Stats::default());
        assert!(
            empty.contains("  \"root_argument_census\": {"),
            "root_argument_census is a nested object: {empty}"
        );
        assert!(
            empty.contains(
                "\"root_argument_census\": {\"distinct_keys\": 0, \"omitted\": 0, \"keys\": []}"
            ),
            "{empty}"
        );

        let stats = Stats {
            root_argument_census: RootArgumentCensus {
                distinct_keys: 1,
                omitted: 0,
                entries: vec![RootArgumentCount {
                    key: RootArgumentKey {
                        pipeline_id: 5,
                        domain: ROOT_DOMAIN_GRAPHICS,
                        wire_slot: 1,
                        plan_kind: PLAN_KIND_ROOT_VIEW,
                        outcome: OUTCOME_REFUSED,
                        reason: ROOT_REASON_NO_DECLARED_PARAMETER,
                        declared_constants: 1,
                        declared_views: 0,
                        declared_tables: 2,
                    },
                    count: 532,
                }],
            },
            ..Stats::default()
        };
        let json = read_telemetry("root-census", &stats);
        for expected in [
            "\"root_argument_census\": {",
            "\"distinct_keys\": 1",
            "\"omitted\": 0",
            "\"pipeline_id\": 5",
            "\"domain\": \"graphics\"",
            "\"wire_slot\": 1",
            "\"plan_kind\": \"root-view\"",
            "\"outcome\": \"refused\"",
            "\"reason\": \"no-declared-parameter\"",
            "\"declared_constants\": 1",
            "\"declared_views\": 0",
            "\"declared_tables\": 2",
            "\"count\": 532",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert!(
            json.contains("\"root_argument_census\": {"),
            "the census sits beside the descriptor-table census: {json}"
        );
    }

    /// Cycle 31: the P3 per-draw row existed in the device but no emitter
    /// published it. `dynamic_slot_bindings` is now a top-level member beside
    /// `draw_probe`, bounded, with the counter that must stay `0`.
    #[test]
    fn telemetry_publishes_the_dynamic_slot_bindings_object() {
        victory_metal::macos::device::reset_dynamic_slot_rows();
        let json = read_telemetry("dynamic-slots", &Stats::default());
        assert!(
            json.contains("  \"dynamic_slot_bindings\": {"),
            "the member is a nested object: {json}"
        );
        for expected in [
            "\"dynamic_slots_bound_without_stride\": 0",
            "\"dynamic_slot_rows_omitted\": 0",
            "\"bounded\": true",
            "\"max_rows\": ",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        victory_metal::macos::device::reset_dynamic_slot_rows();
    }

    /// Cycle 31: `fragment_probe` reaches `telemetry.json` as a bounded nested
    /// object beside `draw_probe`, carries one row per drawing pipeline, and is
    /// present (with zero rows) on a boot that measured nothing.
    #[test]
    fn telemetry_publishes_the_fragment_probe_object() {
        use victory_metal::macos::trace::{
            FragmentBlendFactors, note_declared_blend, reset_fragment_probe,
        };

        reset_fragment_probe();
        let empty = read_telemetry("fragment-probe-empty", &Stats::default());
        assert!(
            empty
                .contains("  \"fragment_probe\": {\"rows\": 0, \"omitted\": 0, \"pipelines\": []}"),
            "an unmeasured fragment probe still publishes the object: {empty}"
        );

        for pipeline_id in [1u64, 2, 3, 5, 6] {
            note_declared_blend(
                pipeline_id,
                FragmentBlendFactors {
                    enabled: pipeline_id == 2,
                    src_rgb: "src_alpha",
                    dst_rgb: "inv_src_alpha",
                    ..FragmentBlendFactors::default()
                },
                u64::from(pipeline_id == 2),
            );
        }
        let json = read_telemetry("fragment-probe", &Stats::default());
        assert!(
            json.contains("  \"fragment_probe\": {\"rows\": 5, \"omitted\": 0"),
            "one row per drawing pipeline: {json}"
        );
        for expected in [
            "\"pipeline_id\": 2",
            "\"blend\": {",
            "\"declared_blend\": {",
            "\"src_rgb\": \"src_alpha\"",
            "\"dst_rgb\": \"inv_src_alpha\"",
            "\"rgb_op\": \"add\"",
            "\"write_mask\": 15",
            "\"format\": null",
            "\"vertex\": {",
            "\"color_min\": null",
            "\"color_max\": null",
            "\"fragment\": {",
            "\"argbuf_nonzero_words\": null",
            "\"textures\": null",
            "\"samplers\": null",
            "\"written_mask\": null",
            "\"reads_stage_in\": null",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        reset_fragment_probe();
    }
}

/// Hermetic proofs for the folded `state_trace` telemetry object (Cycle 18B).
///
/// The tests build a report directly, so they never arm the process-wide trace
/// and never touch a Metal device.
#[cfg(all(test, target_os = "macos"))]
mod state_trace_json_tests {
    use victory_metal::macos::render::state_trace::{
        PassLine, STATE_TRACE_ENV, StateTraceReport, enabled_from,
    };

    /// Every key `state_trace` carries, in the emitted order.
    const STATE_TRACE_KEYS: [&str; 72] = [
        "enabled",
        "passes",
        "draws",
        "topology_point",
        "topology_line",
        "topology_line_strip",
        "topology_triangle",
        "topology_triangle_strip",
        "color_attachments",
        "color_load_dont_care",
        "color_load_load",
        "color_load_clear",
        "color_store_dont_care",
        "color_store_store",
        "depth_attachment_passes",
        "depth_load_dont_care",
        "depth_load_load",
        "depth_load_clear",
        "depth_load_promoted_to_clear",
        "depth_state_none",
        "depth_state_wire",
        "depth_state_explicit",
        "depth_state_invented_suppressed",
        "blend_baked_attachments",
        "blend_enabled",
        "blend_disabled",
        "blend_write_mask_zero",
        "blend_write_mask_full",
        "blend_write_mask_partial",
        "rasterizer_applied",
        "cull_none",
        "cull_front",
        "cull_back",
        "winding_clockwise",
        "winding_counter_clockwise",
        "pass_sampled_passes",
        "pass_nonzero_after_draw",
        "pass_sample_bytes",
        "pass_sample_distinct_values",
        "pass_corner_nonzero",
        "pass_centre_nonzero",
        "pass_sample_pixels",
        "pass_nonzero_pixels",
        "pass_sample_luma_buckets",
        "pass_min_rgba",
        "pass_max_rgba",
        "pass_mean_rgba",
        "pass_pixel_verdict_known",
        "pass_pixel_skip_reason",
        "pass_samples_pending",
        "pass_sample_failures",
        "pass_sample_skips",
        "pass_sample_skip_reason",
        "pass_msaa_resolves",
        "color_store_dont_care_sampled",
        "surface_store_promoted",
        "landing_passes",
        "landing_draws",
        "landing_reachable_draws",
        "landing_unreachable_draws",
        "landing_indexed_draws",
        "landing_nonindexed_draws",
        "landing_no_attachment_draws",
        "landing_export_missing_draws",
        "landing_write_mask_zero_draws",
        "landing_blend_zero_draws",
        "landing_format_mismatch_draws",
        "landing_store_discarded_draws",
        "landing_rows",
        "landing_dropped_rows",
        "last_pass",
        "failure",
    ];

    fn object_keys(json: &str) -> Vec<String> {
        let bytes = json.as_bytes();
        let mut keys = Vec::new();
        let mut index = 0;
        // ADR-068: `rt_evidence` is a nested object. Only the outer key set is
        // asserted here; the nested members are covered by the trace unit tests.
        let mut depth = 0usize;
        while index < bytes.len() {
            match bytes[index] {
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                b'"' => {
                    let start = index + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b'"' {
                        end += 1;
                    }
                    if end < bytes.len() {
                        if depth <= 1 && json[end + 1..].trim_start().starts_with(':') {
                            keys.push(json[start..end].to_string());
                        }
                        index = end + 1;
                        continue;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        keys
    }

    /// The off object still carries every key, with `enabled: false` and zero
    /// counters, so Boot #33 can tell "not armed" from "armed, saw nothing".
    #[test]
    fn a_disabled_state_trace_carries_the_full_key_set() {
        let json = StateTraceReport::default().json_value();
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        assert!(!json.contains('\n'), "one line: {json}");
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
        assert_eq!(object_keys(&json), STATE_TRACE_KEYS.to_vec(), "{json}");
        for expected in [
            "\"enabled\": false",
            "\"passes\": 0",
            "\"draws\": 0",
            "\"depth_state_none\": 0",
            "\"blend_write_mask_zero\": 0",
            "\"pass_nonzero_after_draw\": 0",
            "\"last_pass\": null",
            "\"failure\": null",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Marker values prove each field is wired to the right report member.
    #[test]
    fn a_populated_state_trace_folds_every_field() {
        let report = StateTraceReport {
            enabled: true,
            passes: 87,
            draws: 85,
            topology: [0, 0, 0, 85, 0],
            color_attachments: 87,
            color_load: [0, 87, 0],
            color_store: [0, 87],
            depth_attachment_passes: 85,
            depth_load: [5, 80, 0],
            depth_load_promoted_to_clear: 0,
            depth_bind: [0, 0, 0, 85],
            blend_baked_attachments: 2,
            blend_enabled: 0,
            blend_disabled: 2,
            blend_write_mask_zero: 0,
            blend_write_mask_full: 2,
            blend_write_mask_partial: 0,
            rasterizer_applied: 3,
            cull: [3, 0, 0],
            winding: [2, 1],
            pass_sampled_passes: 1,
            pass_nonzero_after_draw: 8_192,
            pass_sample_bytes: 16_384,
            pass_sample_distinct_values: 2,
            pass_corner_nonzero: 64,
            pass_centre_nonzero: 64,
            pass_sample_pixels: 4_096,
            pass_nonzero_pixels: 1_024,
            pass_sample_luma_buckets: 2,
            pass_min_rgba: [0, 0, 0, 255],
            pass_max_rgba: [255, 0, 0, 255],
            pass_mean_rgba: [16, 0, 0, 255],
            pass_pixel_verdict_known: true,
            pass_pixel_skip_reason: "none",
            pass_samples_pending: 0,
            pass_sample_failures: 0,
            pass_sample_skips: 1,
            pass_sample_skip_reason: "color_store_dont_care",
            pass_msaa_resolves: 1,
            color_store_dont_care_sampled: 1,
            surface_store_promoted: 0,
            landing_passes: 85,
            landing_draws: 85,
            landing_reachable_draws: 85,
            landing_unreachable_draws: 0,
            landing_indexed_draws: 0,
            landing_nonindexed_draws: 85,
            landing_no_attachment_draws: 0,
            landing_export_missing_draws: 0,
            landing_write_mask_zero_draws: 0,
            landing_blend_zero_draws: 0,
            landing_format_mismatch_draws: 0,
            landing_store_discarded_draws: 0,
            landing_rows: Vec::new(),
            landing_dropped_rows: 0,
            last_pass: Some(PassLine {
                draws: 85,
                color_attachments: 1,
                color_format: "rgba8unorm",
                color_load: "clear",
                color_store: "store",
                depth_attachment: true,
                depth_format: "depth32float",
                depth_load: "load",
                depth_bind: "invented_suppressed",
                cull: "none",
                winding: "clockwise",
                topology: "triangle",
                landing: "landed",
                landing_export: 0,
                landing_mask: 0x0f,
                landing_indexed: 0,
                landing_nonindexed: 85,
                landing_reachable: 85,
                landing_unreachable: 0,
            }),
            failure: Some("blit encoder unavailable".to_string()),
        };
        let json = report.json_value();
        assert_eq!(object_keys(&json), STATE_TRACE_KEYS.to_vec(), "{json}");
        for expected in [
            "\"enabled\": true",
            "\"passes\": 87",
            "\"draws\": 85",
            "\"topology_triangle\": 85",
            "\"color_load_load\": 87",
            "\"depth_attachment_passes\": 85",
            "\"depth_state_invented_suppressed\": 85",
            "\"blend_write_mask_zero\": 0",
            "\"blend_write_mask_full\": 2",
            "\"pass_nonzero_after_draw\": 8192",
            "\"pass_sample_distinct_values\": 2",
            "\"pass_sample_bytes\": 16384",
            "\"pass_sample_pixels\": 4096",
            "\"pass_nonzero_pixels\": 1024",
            "\"pass_sample_luma_buckets\": 2",
            "\"pass_min_rgba\": [0, 0, 0, 255]",
            "\"pass_max_rgba\": [255, 0, 0, 255]",
            "\"pass_mean_rgba\": [16, 0, 0, 255]",
            "\"pass_pixel_verdict_known\": true",
            "\"pass_pixel_skip_reason\": \"none\"",
            "\"last_pass\": \"state_trace_pass draws=85",
            "\"failure\": \"blit encoder unavailable\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// `1`, `true`, `on` and `yes` arm the trace; everything else leaves it off.
    #[test]
    fn the_environment_flag_only_arms_on_an_explicit_spelling() {
        for armed in ["1", "true", "TRUE", "on", "ON", "yes", "YES", " 1 "] {
            assert!(enabled_from(Some(armed)), "{armed} arms the trace");
        }
        for off in ["", "0", "false", "no", "off", "2"] {
            assert!(!enabled_from(Some(off)), "{off} leaves the trace off");
        }
        assert!(!enabled_from(None));
        assert_eq!(STATE_TRACE_ENV, "VICTORY_METAL_STATE_TRACE");
    }
}

#[cfg(all(test, target_os = "macos"))]
mod telemetry_tests {
    use super::{TELEMETRY_DEFAULT_FILTER, telemetry_filter_from};

    /// The default is `error` and nothing can silently widen or silence it.
    #[test]
    fn an_absent_or_broken_filter_falls_back_to_errors() {
        assert_eq!(TELEMETRY_DEFAULT_FILTER, "error");
        for absent in [telemetry_filter_from(None, None), telemetry_filter_from(Some("  "), None)] {
            assert_eq!(absent.to_string(), TELEMETRY_DEFAULT_FILTER);
        }
        // An unparsable directive must not silence the diagnostics that explain
        // a failed boot, so it falls back to the same default.
        let broken = telemetry_filter_from(Some("victory_metal==%%%"), None);
        assert_eq!(broken.to_string(), TELEMETRY_DEFAULT_FILTER);
    }

    /// `VICTORY_LOG` wins over `RUST_LOG`, and a valid directive is kept.
    #[test]
    fn victory_log_overrides_rust_log_and_is_preserved() {
        let chosen = telemetry_filter_from(Some("victory_metal=debug"), Some("warn"));
        assert_eq!(chosen.to_string(), "victory_metal=debug");
        let fallback = telemetry_filter_from(None, Some("victory_metal=warn"));
        assert_eq!(fallback.to_string(), "victory_metal=warn");
        // An empty `VICTORY_LOG` is not a directive: `RUST_LOG` is used instead.
        let empty = telemetry_filter_from(Some(""), Some("debug"));
        assert_eq!(empty.to_string(), "debug");
    }
}

/// Cycle 84 (ADR-084): the live daemon forwards every executor mutation the
/// IPC host routes to it. The Cycle 84 `MEMORY_SPACE` gap was a missing
/// `set_title_memory_map` delegation: the trait default kept no map, so
/// `memory_space_updates` stayed 0 over a whole boot while the guest sent maps.
#[cfg(all(test, target_os = "macos"))]
mod daemon_delegation_tests {
    use super::{
        BatchExecutor, DaemonExecutor, DirectMetalTransport, Stats, TitleMapDelivery,
    };
    use std::sync::{Arc, Mutex};
    use victory_metal::abi::VmBufferId;
    use victory_metal::ipc_host::SessionStats;
    use victory_metal::macos::memory_space_bind::telemetry;
    use victory_metal::macos::title_memory::TitleRange;

    /// A map handed to the daemon reaches the transport's `TitleMemory`: the
    /// process-wide `updates` and `ranges` gauges move exactly as the bare
    /// transport's do. On the pre-fix daemon `updates` did not move at all.
    #[test]
    fn the_daemon_forwards_the_title_memory_map_to_the_transport() {
        let Ok(transport) = DirectMetalTransport::new() else {
            eprintln!("SKIPPED: no Metal device");
            return;
        };
        let daemon = DaemonExecutor::new(
            Arc::new(transport),
            Arc::new(Mutex::new(Stats::default())),
            None,
        );
        let before = telemetry();
        let ranges = [
            TitleRange {
                guest_address: 0x1_0000_0000,
                buffer: VmBufferId(7),
                byte_offset: 0,
                length: 0x2_0000,
            },
            TitleRange {
                guest_address: 0x1_0004_0000,
                buffer: VmBufferId(9),
                byte_offset: 0x1_0000,
                length: 0x1_0000,
            },
        ];
        BatchExecutor::set_title_memory_map(&daemon, 3, &ranges).expect("forwarded");
        let after = telemetry();
        assert_eq!(after.updates, before.updates + 1, "the map reached TitleMemory");
        assert_eq!(after.ranges, 2, "both ranges are installed");
        // An identical re-send is idempotent, exactly like the transport's.
        BatchExecutor::set_title_memory_map(&daemon, 3, &ranges).expect("forwarded");
        assert_eq!(telemetry().updates, after.updates);
    }

    /// Session title-map counters sum; gauges follow the newest session that
    /// received a map, and a session with no map does not zero them.
    #[test]
    fn title_map_delivery_merges_sessions() {
        let mut delivery = TitleMapDelivery::default();
        let mut session = SessionStats::default();
        session.title_map_received = 4;
        session.title_map_applied = 4;
        session.title_map_updates = 2;
        session.title_map_published = 2;
        session.title_map_published_ranges = 11;
        session.title_map_ranges = 12;
        session.title_map_missing = 1;
        delivery.merge(&session);
        delivery.merge(&SessionStats::default());
        assert_eq!(delivery.received, 4);
        assert_eq!(delivery.updates, 2);
        assert_eq!(delivery.published_ranges, 11);
        assert_eq!(delivery.ranges, 12);
        assert_eq!(delivery.missing, 1);
        delivery.merge(&session);
        assert_eq!(delivery.received, 8);
        assert_eq!(delivery.published, 4);
    }
}
