//! C74: the live world pass's three-attachment shape on real Metal.
//!
//! Boot `c73-armed3` answered 13 submissions with
//! `pipeline/pass color-format-mismatch` for one reproducible pair:
//!
//! ```text
//! pipeline_colors=[55, 70, 13] pass_colors=[55, 42, 13]
//! 55 = R32_FLOAT   70 = RGBA8_UNORM   42 = B4G4R4A4_UNORM   13 = R8_UINT
//! ```
//!
//! A G-buffer does not bind a packed 4-4-4-4 colour target, so the pass
//! attachment at slot 1 resolved to the wrong storage format/handle. This file
//! proves the two halves the gate needs:
//!
//! 1. The exact three-attachment shape with the declared formats renders each
//!    attachment with its exact expected bytes.
//! 2. The same pipeline against a slot 1 whose output class differs (an
//!    unsigned-integer target for a float output) stays a **named** refusal
//!    (`pipeline/pass color-format-mismatch`). Cycle 76 serves the packed
//!    `B4G4R4A4_UNORM` slot through a colour-format variant instead
//!    (`c76_format_variant_gpu`).
//! 3. A block-compressed (BC1 sRGB, raw `MTLPixelFormat` 131) attachment stays
//!    the named `render pass attachment texture format is not renderable`
//!    refusal, with the deciding handle printed.
//!
//! Clean room: synthetic MSL, fixed numbers only. No title name, path or asset.
//!
//! Run under the exclusive GPU lock:
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c74_pass_attachments_gpu \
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
use victory_metal::macos::device::{DirectMetalTransport, attachment_format_refusal_count, reset_attachment_format_refusal_count};
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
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
const TARGET_0: u64 = 0xC740_0001;
const TARGET_1: u64 = 0xC740_0002;
const TARGET_2: u64 = 0xC740_0003;
const TARGET_PACKED: u64 = 0xC740_0011;
const TARGET_BC1: u64 = 0xC740_0012;
const VERTICES: u64 = 0xC740_0020;

const PIPELINE_GBUFFER: u64 = 0xC740_1001;
const PIPELINE_GBUFFER_PACKED: u64 = 0xC740_1002;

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

vertex VOut c74_vertex(uint vid [[vertex_id]],
                       constant float4 *positions [[buffer(0)]]) {
    VOut out;
    out.position = positions[vid];
    return out;
}

fragment MrtOut c74_fragment() {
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

fn texture_desc(format: TextureFormat) -> TextureDesc {
    TextureDesc {
        width: EDGE,
        height: EDGE,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsage::sampled(),
        label: None,
    }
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
        fragment_entry: Some("c74_fragment".to_string()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            library,
            "c74_vertex",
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

#[test]
fn the_three_attachment_gbuffer_renders_exact_bytes() {
    let dir = TempDir::new("c74-gbuffer");
    let Some(library) = compile_metallib(dir.path(), "c74_gbuffer", GBUFFER_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the G-buffer proof did not run");
        return;
    };
    let transport = open_transport();
    let mut allocations = HashMap::new();
    let target0 = target(&transport, TARGET_0, PixelFormat::R32Float, &mut allocations);
    let target1 = target(&transport, TARGET_1, PixelFormat::Rgba8Unorm, &mut allocations);
    let target2 = target(&transport, TARGET_2, PixelFormat::R8Uint, &mut allocations);

    let mut vertices = HostPage::new(PAGE_BYTES);
    vertices.write(0, &position_bytes(&TRIANGLE));
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let vertex_handle = unsafe { transport.register_zerocopy(vertices.raw(), PAGE_BYTES) }
        .expect("vertex page registers");
    allocations.insert((VERTICES, 1), VmBufferId(vertex_handle.0));

    register_gbuffer(
        &transport,
        &library,
        PIPELINE_GBUFFER,
        vec![
            TextureFormat::R32Float,
            TextureFormat::Rgba8Unorm,
            TextureFormat::R8Uint,
        ],
    );

    let vertices_handle = VERTICES;
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &draw(
                PIPELINE_GBUFFER,
                vec![
                    color(TARGET_0, [0.0, 0.0, 0.0, 1.0]),
                    color(TARGET_1, [0.0, 0.0, 0.0, 1.0]),
                    color(TARGET_2, [0.0, 0.0, 0.0, 1.0]),
                ],
                vertices_handle,
            ),
            &allocations,
        )
        .expect("the declared three-attachment G-buffer pass is valid");
    assert_eq!(reply.status, victory_metal::wire::ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "one render encoder");
    transport.wait_for_gpu().expect("GPU completes");

    let a = transport
        .read_render_target_bytes(&target0)
        .expect("R32_FLOAT readback");
    let b = transport
        .read_render_target_bytes(&target1)
        .expect("RGBA8_UNORM readback");
    let c = transport
        .read_render_target_bytes(&target2)
        .expect("R8_UINT readback");

    let at = |x: usize, y: usize| y * EDGE as usize + x;
    let centre = at(EDGE as usize / 2, EDGE as usize / 2);
    assert_eq!(
        &a[centre * 4..centre * 4 + 4],
        &0.5f32.to_le_bytes(),
        "attachment 0 (R32_FLOAT) carries the exact float"
    );
    assert_eq!(
        &b[centre * 4..centre * 4 + 4],
        &[128, 64, 255, 255],
        "attachment 1 (RGBA8_UNORM) carries the exact bytes"
    );
    assert_eq!(
        c[centre], 13,
        "attachment 2 (R8_UINT) carries the exact integer"
    );

    eprintln!(
        "c74pass verdict: case=gbuffer-three-attachments outcome=accepted \
         formats=[55,70,13] encoders={}",
        stats.render_encoders
    );
}

#[test]
fn a_class_changing_slot_is_refused_by_name() {
    let dir = TempDir::new("c74-packed");
    let Some(library) = compile_metallib(dir.path(), "c74_packed", GBUFFER_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the control did not run");
        return;
    };
    let transport = open_transport();
    let mut allocations = HashMap::new();
    let _target0 = target(&transport, TARGET_0, PixelFormat::R32Float, &mut allocations);
    // Cycle 76 serves the live pair (slot 1 = raw MTL 42, ABGR4) through a
    // colour-format variant (`c76_format_variant_gpu`). A slot whose shader
    // output class changes (float to unsigned) must still refuse by name.
    let _target1 = target(&transport, TARGET_PACKED, PixelFormat::R8Uint, &mut allocations);
    let _target2 = target(&transport, TARGET_2, PixelFormat::R8Uint, &mut allocations);

    let mut vertices = HostPage::new(PAGE_BYTES);
    vertices.write(0, &position_bytes(&TRIANGLE));
    // SAFETY: the page is 16 KiB aligned and outlives the submission.
    let vertex_handle = unsafe { transport.register_zerocopy(vertices.raw(), PAGE_BYTES) }
        .expect("vertex page registers");
    allocations.insert((VERTICES, 1), VmBufferId(vertex_handle.0));

    register_gbuffer(
        &transport,
        &library,
        PIPELINE_GBUFFER_PACKED,
        vec![
            TextureFormat::R32Float,
            TextureFormat::Rgba8Unorm,
            TextureFormat::R8Uint,
        ],
    );

    let error = transport
        .submit_v3(
            &draw(
                PIPELINE_GBUFFER_PACKED,
                vec![
                    color(TARGET_0, [0.0, 0.0, 0.0, 1.0]),
                    color(TARGET_PACKED, [0.0, 0.0, 0.0, 1.0]),
                    color(TARGET_2, [0.0, 0.0, 0.0, 1.0]),
                ],
                VERTICES,
            ),
            &allocations,
        )
        .expect_err("an unsigned slot 1 cannot serve a float RGBA8 output and must refuse");
    let text = error.to_string();
    assert!(
        text.contains("pipeline/pass color-format-mismatch"),
        "the live pair keeps its named reason, got: {text}"
    );
    eprintln!(
        "c74pass verdict: case=class-change outcome=refused-by-name reason={text} \
         pipeline_colors=[55,70,13] pass_colors=[55,13,13]"
    );
}

#[test]
fn a_block_compressed_attachment_is_refused_with_its_handle() {
    let transport = open_transport();
    // BC1 sRGB is raw MTLPixelFormat 131, the format the live log named.
    transport
        .register_registry_texture(TARGET_BC1, texture_desc(TextureFormat::Bc1RgbaSrgb))
        .expect("the BC1 texture registers");
    reset_attachment_format_refusal_count();
    let allocations = HashMap::from([((TARGET_BC1, 1), VmBufferId(TARGET_BC1))]);

    let error = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(BeginRenderPass {
                        colors: vec![color(TARGET_BC1, [0.0, 0.0, 0.0, 1.0])],
                        depth_stencil: None,
                    }),
                    CommandV3::EndRenderPass,
                ],
            },
            &allocations,
        )
        .expect_err("a block-compressed attachment cannot be rendered into");
    assert_eq!(
        error.to_string(),
        "invalid argument: render pass attachment texture format is not renderable"
    );
    assert_eq!(attachment_format_refusal_count(), 1);
    eprintln!(
        "c74pass verdict: case=bc1-attachment outcome=refused-by-name id={TARGET_BC1:#x} \
         mtl_format=131 reason={error}"
    );
}
