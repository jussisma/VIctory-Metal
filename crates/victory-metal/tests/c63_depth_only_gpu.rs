//! Cycle 63 hardware proof for the vertex-only depth-only graphics pipeline.
//!
//! Two live PSOs were refused at `the depth-only graphics pipeline state does
//! not match the vertex stage`. The guest state of a pixel-less PSO may still
//! carry the colour formats it would use in a colour variant; D3D12 cannot
//! write colour without a pixel shader, so those formats are inert. This file
//! proves on a real Metal device that:
//!
//! * `case=stale-colour-depth-only` — a state with two colour formats, one
//!   depth format and no fragment entry registers with `fragmentFunction = nil`
//!   and no colour attachment, and a draw writes the exact depth values.
//! * `case=colour-pass-refused` — the same pipeline cannot be bound to a pass
//!   with a colour attachment: the pipeline/pass gate refuses by name, so no
//!   colour is ever written through it.
//! * `case=no-colour-depth-only` — the historical shape (no colour format at
//!   all) keeps writing depth exactly.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 .swarm/bin/timeout-guard 900 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c63_depth_only_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: one synthetic MSL library, synthetic depth/colour targets, no
//! guest binary, asset, path or dump.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CompareFunction, DepthStencilAttachment,
    DepthStencilState, DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect,
    StencilFaceState, StencilOperation, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 64;
const GENERATION: u32 = 1;

/// A lone vertex stage that covers the left half at z=0.25 and the right half
/// at z=0.75 with two triangles.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c63_depth_vertex(uint vid [[vertex_id]]) {
    float2 corners[12] = {
        float2(-1.0, -1.0), float2(0.0, -1.0), float2(-1.0, 1.0),
        float2(0.0, -1.0), float2(0.0, 1.0), float2(-1.0, 1.0),
        float2(0.0, -1.0), float2(1.0, -1.0), float2(0.0, 1.0),
        float2(1.0, -1.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float z[12] = {
        0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
        0.75, 0.75, 0.75, 0.75, 0.75, 0.75
    };
    VOut out;
    out.position = float4(corners[vid], z[vid], 1.0);
    return out;
}
"#;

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

fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Vec<u8> {
    let metal = tool_path("metal").expect("the Metal toolchain (metal) must be installed");
    let metallib = tool_path("metallib").expect("the Metal toolchain (metallib) must be installed");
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
    fs::read(&library).expect("read compiled metallib")
}

fn open_transport() -> DirectMetalTransport {
    // SAFETY: this binary owns its environment and the suite runs with
    // `--test-threads=1`, so no other thread reads it before this point.
    unsafe { std::env::set_var("MTL_DEBUG_LAYER", "1") };
    assert_eq!(
        std::env::var("MTL_DEBUG_LAYER").as_deref(),
        Ok("1"),
        "Metal API Validation must be in force for the proof"
    );
    DirectMetalTransport::new().expect("this hardware proof needs a Metal device")
}

fn stencil_keep() -> StencilFaceState {
    StencilFaceState {
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
        func: CompareFunction::Always,
        read_mask: 0xff,
        write_mask: 0xff,
    }
}

fn depth_state(func: CompareFunction, write: bool) -> DepthStencilState {
    DepthStencilState {
        depth_enable: true,
        depth_write: write,
        depth_func: func,
        stencil_enable: false,
        front: stencil_keep(),
        back: stencil_keep(),
    }
}

/// The live shape: a vertex-only state with stale RTV formats and one depth
/// attachment. The colour formats are inert because no pixel stage exists.
fn stale_colour_depth_only_state() -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: None,
        depth_stencil: Some(depth_state(CompareFunction::Less, true)),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

fn plain_depth_only_state() -> Vec<u8> {
    let state = PipelineState {
        color_formats: Vec::new(),
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: None,
        depth_stencil: Some(depth_state(CompareFunction::Less, true)),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

fn depth_pass(depth: u64) -> BeginRenderPass {
    BeginRenderPass {
        colors: Vec::new(),
        depth_stencil: Some(DepthStencilAttachment {
            allocation_id: depth,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            depth_load: LoadOp::Clear,
            depth_store: StoreOp::Store,
            clear_depth: 1.0,
            stencil_load: LoadOp::DontCare,
            stencil_store: StoreOp::DontCare,
            clear_stencil: 0,
        }),
    }
}

fn colour_and_depth_pass(colour: u64, depth: u64) -> BeginRenderPass {
    BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: colour,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        }],
        depth_stencil: Some(DepthStencilAttachment {
            allocation_id: depth,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            depth_load: LoadOp::Clear,
            depth_store: StoreOp::Store,
            clear_depth: 1.0,
            stencil_load: LoadOp::DontCare,
            stencil_store: StoreOp::DontCare,
            clear_stencil: 0,
        }),
    }
}

fn draw_commands(pass: BeginRenderPass, pipeline: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(pass),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetDepthStencilState(depth_state(CompareFunction::Less, true)),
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
        CommandV3::Draw(DrawState {
            vertex_count: 12,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn depth_at_f32(bytes: &[u8], x: u32, y: u32) -> f32 {
    let at = ((y * EDGE + x) as usize) * 4;
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

#[test]
fn c63_depth_only_graphics_pipeline_ignores_stale_colour_formats_and_writes_depth() {
    let dir = TempDir::new("c63-depth-only");
    let metallib = compile_metallib(dir.path(), "c63_depth_only", MSL);
    let transport = open_transport();

    // ------------------------------------------------------------ case A
    // The live shape: stale RTV formats, no fragment entry, one depth format.
    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the Depth32Float target is created");
    let depth_id = transport
        .register_render_target(&depth_target)
        .expect("the Depth32Float target registers");
    let state = stale_colour_depth_only_state();
    transport
        .register_content_hashed_graphics_pipeline(
            0xC63_0101,
            &metallib,
            "c63_depth_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("stale colour formats with no pixel stage must not refuse the depth-only pipeline");
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: draw_commands(depth_pass(depth_id.0), 0xC63_0101),
            },
            &HashMap::from([((depth_id.0, GENERATION), VmBufferId(depth_id.0))]),
        )
        .expect("the depth-only pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport
        .wait_for_gpu()
        .expect("the depth-only pass completes");
    let bytes = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back");
    let left = depth_at_f32(&bytes, EDGE / 4, EDGE / 2);
    let right = depth_at_f32(&bytes, EDGE * 3 / 4, EDGE / 2);
    assert_eq!(left, 0.25, "the left triangle wrote its exact 0.25");
    assert_eq!(right, 0.75, "the right triangle wrote its exact 0.75");
    eprintln!(
        "c63depth verdict: case=stale-colour-depth-only colors=2 depth=Depth32Float \
         fragment=none left={left} right={right} encoders={}",
        stats.render_encoders,
    );

    // ------------------------------------------------------------ case B
    // The same pipeline cannot write colour: a pass with a colour attachment is
    // refused by the pipeline/pass gate before any encoder exists.
    let colour_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the colour target is created");
    let colour_id = transport
        .register_render_target(&colour_target)
        .expect("the colour target registers");
    let error = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands: draw_commands(colour_and_depth_pass(colour_id.0, depth_id.0), 0xC63_0101),
            },
            &HashMap::from([
                ((colour_id.0, GENERATION), VmBufferId(colour_id.0)),
                ((depth_id.0, GENERATION), VmBufferId(depth_id.0)),
            ]),
        )
        .expect_err("a depth-only pipeline cannot render into a colour pass");
    assert!(
        error.to_string().contains("color-format-mismatch"),
        "the refusal must be the pipeline/pass colour class: {error}"
    );
    eprintln!("c63depth verdict: case=colour-pass-refused refused=true reason={error}");

    // ------------------------------------------------------------ case C
    // The historical shape keeps its exact depth writes.
    let plain_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the second Depth32Float target is created");
    let plain_id = transport
        .register_render_target(&plain_target)
        .expect("the second Depth32Float target registers");
    let plain_state = plain_depth_only_state();
    transport
        .register_content_hashed_graphics_pipeline(
            0xC63_0102,
            &metallib,
            "c63_depth_vertex",
            &plain_state,
            PipelineAbi::default(),
        )
        .expect("the no-colour depth-only pipeline registers");
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands: draw_commands(depth_pass(plain_id.0), 0xC63_0102),
            },
            &HashMap::from([((plain_id.0, GENERATION), VmBufferId(plain_id.0))]),
        )
        .expect("the no-colour depth-only pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the pass completes");
    let bytes = transport
        .read_render_target_bytes(&plain_target)
        .expect("the second depth plane reads back");
    assert_eq!(depth_at_f32(&bytes, EDGE / 4, EDGE / 2), 0.25);
    assert_eq!(depth_at_f32(&bytes, EDGE * 3 / 4, EDGE / 2), 0.75);
    eprintln!(
        "c63depth verdict: case=no-colour-depth-only colors=0 depth=Depth32Float \
         fragment=none encoders={}",
        stats.render_encoders,
    );
}
