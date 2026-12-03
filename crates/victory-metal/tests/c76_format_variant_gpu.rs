//! C76: a colour pipeline drawn into a pass whose attachment formats differ
//! only within a shader output class renders through a format variant.
//!
//! Boot `c76-armed1` refused one world G-buffer pass every frame, and the
//! refusal failed the whole submission:
//!
//! ```text
//! pipeline_colors=[55, 70, 13] pass_colors=[55, 42, 13]
//! 55 = R32_FLOAT   70 = RGBA8_UNORM   42 = ABGR4_UNORM   13 = R8_UINT
//! ```
//!
//! On D3D12 hardware the render target's own format decides how the exported
//! float is stored. Metal needs the pipeline to name the attachment formats, so
//! the host compiles a variant of the same program for the pass's formats. This
//! file proves:
//!
//! 1. The exact live pair renders: slot 0 and slot 2 carry their exact values
//!    and slot 1 carries the 4-bit quantisation of the same float4.
//! 2. A slot whose output class changes (float to unsigned integer) is still
//!    the named `pipeline/pass color-format-mismatch` refusal.
//!
//! Clean room: synthetic MSL, fixed numbers only. No title name, path or asset.
//!
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c76_format_variant_gpu \
//!   -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureFormat, format_variant_counts,
};
use victory_metal::macos::render::{PixelFormat, RenderTarget};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

/// Side of every attachment fixture.
const EDGE: u32 = 32;
const PAGE_BYTES: usize = 16 * 1024;

/// One handle per fixture attachment (allocations and registry ids share one
/// handle space).
const TARGET_0: u64 = 0xC760_0001;
const TARGET_1: u64 = 0xC760_0002;
const TARGET_2: u64 = 0xC760_0003;
const TARGET_PACKED: u64 = 0xC760_0011;
const VERTICES: u64 = 0xC760_0020;

const PIPELINE_GBUFFER: u64 = 0xC760_1001;
const PIPELINE_GBUFFER_PACKED: u64 = 0xC760_1002;

/// The exact three-attachment fragment, typed per attachment: `R32_FLOAT`
/// takes a scalar float, `RGBA8_UNORM` a `float4`, `R8_UINT` a `uint`.
const GBUFFER_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

struct MrtOut {
    float color0 [[color(0)]];
    float4 color1 [[color(1)]];
    uint color2 [[color(2)]];
};

vertex VOut c76_vertex(uint vid [[vertex_id]],
                       constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment MrtOut c76_fragment() {
    MrtOut out;
    out.color0 = 0.5;
    out.color1 = float4(128.0 / 255.0, 64.0 / 255.0, 1.0, 1.0);
    out.color2 = 13u;
    return out;
}
"#;

const TRIANGLE: [[f32; 4]; 3] = [
    [-1.0, -1.0, 0.0, 1.0],
    [3.0, -1.0, 0.0, 1.0],
    [-1.0, 3.0, 0.0, 1.0],
];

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

/// Compiles `source` into a real `.metallib`, or `None` without Xcode tools.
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

/// A 16 KiB-aligned zero-copy host page.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn new(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.len, "host page write out of bounds");
        // SAFETY: the range was checked in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`.
        unsafe { free(self.ptr) };
    }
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

/// Registers `format` as a render-target texture and returns its handle.
fn target(
    transport: &DirectMetalTransport,
    handle: u64,
    format: PixelFormat,
    allocations: &mut HashMap<(u64, u32), VmBufferId>,
) -> RenderTarget {
    let target = transport
        .create_render_target_2d(EDGE, EDGE, format)
        .expect("render target");
    let registered = transport
        .register_render_target(&target)
        .expect("render target registers");
    allocations.insert((handle, 1), VmBufferId(registered.0));
    target
}

fn color(handle: u64, clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id: handle,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: clear,
    }
}

fn register_gbuffer(
    transport: &DirectMetalTransport,
    library: &[u8],
    handle: u64,
    formats: Vec<TextureFormat>,
) {
    let state = PipelineState {
        color_formats: formats,
        depth_format: None,
        fragment_entry: Some("c76_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "c76_vertex",
            &state,
            victory_metal::macos::device::PipelineAbi::default(),
        )
        .expect("the G-buffer pipeline registers");
}

/// The three-attachment draw every case shares.
fn draw(
    pipeline: u64,
    colors: Vec<ColorAttachment>,
    vertices: u64,
) -> SubmissionV3 {
    SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors,
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: pipeline }),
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
                    allocation_id: vertices,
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
        ],
    }
}

fn open_transport() -> DirectMetalTransport {
    DirectMetalTransport::new().expect("this hardware proof needs a Metal device")
}

fn submit_pair(
    transport: &DirectMetalTransport,
    library: &[u8],
    pipeline: u64,
    slot1: (u64, PixelFormat),
) -> (Result<victory_metal::wire::Reply, String>, Vec<RenderTarget>) {
    let mut allocations = HashMap::new();
    let target0 = target(transport, TARGET_0, PixelFormat::R32Float, &mut allocations);
    let target1 = target(transport, slot1.0, slot1.1, &mut allocations);
    let target2 = target(transport, TARGET_2, PixelFormat::R8Uint, &mut allocations);
    let mut vertices = HostPage::new(PAGE_BYTES);
    vertices.write(0, &position_bytes(&TRIANGLE));
    // SAFETY: the page is 16 KiB aligned and outlives the submission, which
    // is waited on before the page drops.
    let vertex_handle = unsafe { transport.register_zerocopy(vertices.raw(), PAGE_BYTES) }
        .expect("vertex page registers");
    allocations.insert((VERTICES, 1), VmBufferId(vertex_handle.0));
    register_gbuffer(
        transport,
        library,
        pipeline,
        vec![
            TextureFormat::R32Float,
            TextureFormat::Rgba8Unorm,
            TextureFormat::R8Uint,
        ],
    );
    let result = transport
        .submit_v3(
            &draw(
                pipeline,
                vec![
                    color(TARGET_0, [0.0, 0.0, 0.0, 1.0]),
                    color(slot1.0, [0.0, 0.0, 0.0, 1.0]),
                    color(TARGET_2, [0.0, 0.0, 0.0, 1.0]),
                ],
                VERTICES,
            ),
            &allocations,
        )
        .map_err(|error| error.to_string());
    if result.is_ok() {
        transport.wait_for_gpu().expect("GPU completes");
    }
    drop(vertices);
    (result, vec![target0, target1, target2])
}

#[test]
fn the_live_pair_renders_through_a_format_variant() {
    let dir = TempDir::new("c76-variant");
    let Some(library) = compile_metallib(dir.path(), "c76_variant", GBUFFER_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the variant proof did not run");
        return;
    };
    let transport = open_transport();
    let (built_before, _) = format_variant_counts();
    let (result, targets) = submit_pair(
        &transport,
        &library,
        PIPELINE_GBUFFER,
        (TARGET_PACKED, PixelFormat::Abgr4Unorm),
    );
    let reply = result.expect("the live pair renders through its format variant");
    assert_eq!(reply.status, victory_metal::wire::ReplyStatus::Ok);
    let (built_after, _) = format_variant_counts();
    assert_eq!(built_after, built_before + 1, "exactly one variant was compiled");

    let at = |x: usize, y: usize| y * EDGE as usize + x;
    let centre = at(EDGE as usize / 2, EDGE as usize / 2);
    let a = transport.read_render_target_bytes(&targets[0]).expect("slot 0");
    let b = transport.read_render_target_bytes(&targets[1]).expect("slot 1");
    let c = transport.read_render_target_bytes(&targets[2]).expect("slot 2");
    assert_eq!(&a[centre * 4..centre * 4 + 4], &0.5f32.to_le_bytes());
    assert_eq!(c[centre], 13);
    // float4(128/255, 64/255, 1, 1) quantised to 4 bits: R 8, G 4, B 15, A 15.
    let packed = u16::from_le_bytes([b[centre * 2], b[centre * 2 + 1]]);
    let mut nibbles: Vec<u16> = (0..4).map(|shift| (packed >> (shift * 4)) & 0xF).collect();
    nibbles.sort_unstable();
    assert_eq!(nibbles, vec![4, 8, 15, 15], "slot 1 packed={packed:#06x}");
    let corner = at(0, EDGE as usize - 1);
    let packed_corner = u16::from_le_bytes([b[corner * 2], b[corner * 2 + 1]]);
    eprintln!(
        "c76variant verdict: case=live-pair outcome=rendered pipeline_colors=[55,70,13] \
         pass_colors=[55,42,13] slot0=0.5 slot1={packed:#06x} slot2=13 corner={packed_corner:#06x}"
    );
}

#[test]
fn a_slot_that_changes_output_class_is_still_refused_by_name() {
    let dir = TempDir::new("c76-class");
    let Some(library) = compile_metallib(dir.path(), "c76_class", GBUFFER_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the control did not run");
        return;
    };
    let transport = open_transport();
    let (built_before, _) = format_variant_counts();
    let (result, _targets) = submit_pair(
        &transport,
        &library,
        PIPELINE_GBUFFER_PACKED,
        (TARGET_PACKED, PixelFormat::R8Uint),
    );
    let text = result.expect_err("a float slot cannot be served by an unsigned target");
    assert!(
        text.contains("pipeline/pass color-format-mismatch"),
        "the class change keeps its named reason, got: {text}"
    );
    assert_eq!(format_variant_counts().0, built_before, "no variant was compiled");
    eprintln!("c76variant verdict: case=class-change outcome=refused-by-name reason={text}");
}
