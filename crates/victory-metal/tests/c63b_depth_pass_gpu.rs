//! Cycle 63B hardware proof for a vertex-only depth-only PSO inside the title's
//! six-colour render pass.
//!
//! The guest's pass binds six colour formats — the exact list observed in the
//! cold boot (`[71, 70, 70, 70, 65, 70]`) — and the depth-only PSO carries the
//! same six formats plus one depth format but has no pixel stage. D3D12 lets a
//! PSO with no pixel shader draw into a pass with RTVs; it simply writes no
//! colour. This file proves the host's exact Metal expression of that rule:
//!
//! * the pipeline descriptor declares the same six colour formats as the pass,
//!   plus a fragment function that declares no colour output, with every
//!   attachment's `writeMask` set to `0`;
//! * one triangle writes depth (`0.5` at its centre, clear `1.0` elsewhere);
//! * every one of the six colour attachments still holds its clear pattern,
//!   compared byte for byte against a clear-only pass on the same targets.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 .swarm/bin/timeout-guard 900 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c63b_depth_pass_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: one synthetic MSL library, synthetic colour/depth targets, no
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

/// The six colour formats the live pass bound, in slot order. Slot 0 is the
/// sRGB view of an RGBA8 target and slot 4 is a 16-bit float target, so the
/// proof covers the formats a depth-only pipeline must accept even though it
/// writes none of them.
const COLOUR_FORMATS: [PixelFormat; 6] = [
    PixelFormat::Rgba8Srgb,
    PixelFormat::Rgba8Unorm,
    PixelFormat::Rgba8Unorm,
    PixelFormat::Rgba8Unorm,
    PixelFormat::Rg16Float,
    PixelFormat::Rgba8Unorm,
];

/// One distinct known clear pattern per attachment.
const CLEAR_COLOURS: [[f64; 4]; 6] = [
    [0.10, 0.20, 0.30, 0.40],
    [0.15, 0.25, 0.35, 0.45],
    [0.50, 0.60, 0.70, 0.80],
    [0.05, 0.45, 0.55, 0.65],
    [0.21, 0.31, 0.41, 0.51],
    [0.71, 0.61, 0.51, 0.41],
];

/// A lone vertex stage: one triangle covering the middle of the viewport at
/// `z = 0.5`. Corners stay at the depth clear (`1.0`).
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c63b_depth_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = {
        float2(-0.5, -0.5), float2(0.5, -0.5), float2(0.0, 0.5)
    };
    VOut out;
    out.position = float4(corners[vid], 0.5, 1.0);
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

fn depth_state() -> DepthStencilState {
    DepthStencilState {
        depth_enable: true,
        depth_write: true,
        depth_func: CompareFunction::Less,
        stencil_enable: false,
        front: stencil_keep(),
        back: stencil_keep(),
    }
}

/// A vertex-only state carrying the pass's six stale RTV formats and one depth
/// format. D3D12 cannot write colour without a pixel stage, so the formats are
/// inert here; the host must still declare them to serve the pass.
fn depth_only_state() -> Vec<u8> {
    PipelineState {
        color_formats: COLOUR_FORMATS
            .iter()
            .map(|format| format.texture_format())
            .collect(),
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: None,
        depth_stencil: Some(depth_state()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics)
}

fn six_colour_pass(colours: &[u64; 6], depth: u64) -> BeginRenderPass {
    BeginRenderPass {
        colors: colours
            .iter()
            .enumerate()
            .map(|(slot, allocation)| ColorAttachment {
                view_format: 0,
                allocation_id: *allocation,
                generation: GENERATION,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: CLEAR_COLOURS[slot],
            })
            .collect(),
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

fn mask_commands(pass: BeginRenderPass, pipeline: u64) -> Vec<CommandV3> {
    mask_commands_with(pass, pipeline, false)
}

/// `set_pipeline` selects the generic `SetPipeline` wire command instead of
/// `SetGraphicsPipeline`; both may name a graphics pipeline and must apply the
/// same exact depth-only rule.
fn mask_commands_with(pass: BeginRenderPass, pipeline: u64, set_pipeline: bool) -> Vec<CommandV3> {
    let select = PipelineRef {
        pipeline_id: pipeline,
    };
    vec![
        CommandV3::BeginRenderPass(pass),
        if set_pipeline {
            CommandV3::SetPipeline(victory_metal::wire::SetPipeline {
                pipeline_id: pipeline,
            })
        } else {
            CommandV3::SetGraphicsPipeline(select)
        },
        CommandV3::SetDepthStencilState(depth_state()),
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
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn clear_only_commands(pass: BeginRenderPass) -> Vec<CommandV3> {
    vec![CommandV3::BeginRenderPass(pass), CommandV3::EndRenderPass]
}

fn depth_at(bytes: &[u8], x: u32, y: u32) -> f32 {
    let at = ((y * EDGE + x) as usize) * 4;
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// The first texel's leading bytes as hex, for the readback report.
fn first_texel_hex(bytes: &[u8]) -> String {
    bytes.iter().take(8).map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn c63b_depth_only_pso_draws_in_six_colour_pass_without_touching_colour() {
    let dir = TempDir::new("c63b-depth-pass");
    let metallib = compile_metallib(dir.path(), "c63b_depth_pass", MSL);
    let transport = open_transport();

    // Six colour targets in the live format list plus one depth target.
    let mut colour_targets = Vec::with_capacity(COLOUR_FORMATS.len());
    let mut colour_ids = [0u64; 6];
    let mut allocations = HashMap::new();
    for (slot, format) in COLOUR_FORMATS.iter().copied().enumerate() {
        let target = transport
            .create_render_target_2d(EDGE, EDGE, format)
            .unwrap_or_else(|error| panic!("colour target {slot} ({format:?}): {error}"));
        let id = transport
            .register_render_target(&target)
            .expect("the colour target registers");
        colour_ids[slot] = id.0;
        allocations.insert((id.0, GENERATION), VmBufferId(id.0));
        colour_targets.push(target);
    }
    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the Depth32Float target is created");
    let depth_id = transport
        .register_render_target(&depth_target)
        .expect("the Depth32Float target registers");
    allocations.insert((depth_id.0, GENERATION), VmBufferId(depth_id.0));

    let state = depth_only_state();
    transport
        .register_content_hashed_graphics_pipeline(
            0xC63B_0201,
            &metallib,
            "c63b_depth_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("a depth-only PSO with the pass's colour formats must register");

    // Baseline: the same six clears with no draw. This is the exact clear
    // pattern each colour target holds before the triangle is encoded.
    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: clear_only_commands(six_colour_pass(&colour_ids, depth_id.0)),
            },
            &allocations,
        )
        .expect("the clear-only pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the clear-only pass completes");

    let mut baseline_colour = Vec::with_capacity(colour_targets.len());
    for (slot, target) in colour_targets.iter().enumerate() {
        baseline_colour.push(
            transport
                .read_render_target_bytes(target)
                .unwrap_or_else(|error| panic!("colour target {slot} readback: {error}")),
        );
    }
    let baseline_depth = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back");
    assert_eq!(
        depth_at(&baseline_depth, EDGE / 2, EDGE / 2),
        1.0,
        "the depth clear is 1.0 before the draw"
    );

    // The draw: one triangle through the depth-only pipeline inside the pass
    // with the same six colour attachments.
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands: mask_commands(
                    six_colour_pass(&colour_ids, depth_id.0),
                    0xC63B_0201,
                ),
            },
            &allocations,
        )
        .expect("the depth-only draw inside a six-colour pass must encode");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "one render encoder ran");
    transport.wait_for_gpu().expect("the six-colour pass completes");

    let depth = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back");
    let centre = depth_at(&depth, EDGE / 2, EDGE / 2);
    let corner = depth_at(&depth, 1, 1);
    assert_eq!(centre, 0.5, "the triangle wrote its exact depth");
    assert_eq!(corner, 1.0, "outside the triangle the depth clear stays");

    let mut after_colour = Vec::with_capacity(colour_targets.len());
    for (slot, target) in colour_targets.iter().enumerate() {
        let after = transport
            .read_render_target_bytes(target)
            .unwrap_or_else(|error| panic!("colour target {slot} readback: {error}"));
        assert_eq!(
            after, baseline_colour[slot],
            "colour attachment {slot} ({:?}) must hold its clear pattern byte for byte",
            COLOUR_FORMATS[slot]
        );
        after_colour.push(after);
    }

    // The generic `SetPipeline` selection applies the same exact rule: the
    // pass clears again, the pipeline selects through the other wire command,
    // and colour must still be untouched.
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands: mask_commands_with(
                    six_colour_pass(&colour_ids, depth_id.0),
                    0xC63B_0201,
                    true,
                ),
            },
            &allocations,
        )
        .expect("the depth-only draw through SetPipeline must encode");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "one render encoder ran");
    transport.wait_for_gpu().expect("the SetPipeline pass completes");

    let depth = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back");
    let set_pipeline_centre = depth_at(&depth, EDGE / 2, EDGE / 2);
    assert_eq!(
        set_pipeline_centre, 0.5,
        "SetPipeline wrote the same exact depth"
    );
    let mut set_pipeline_colour = Vec::with_capacity(colour_targets.len());
    for (slot, target) in colour_targets.iter().enumerate() {
        let after = transport
            .read_render_target_bytes(target)
            .unwrap_or_else(|error| panic!("colour target {slot} readback: {error}"));
        assert_eq!(
            after, baseline_colour[slot],
            "SetPipeline left colour attachment {slot} ({:?}) byte for byte",
            COLOUR_FORMATS[slot]
        );
        set_pipeline_colour.push(after);
    }

    let colours: Vec<String> = (0..COLOUR_FORMATS.len())
        .map(|slot| {
            format!(
                "c{slot}[{}]->{}|{}",
                first_texel_hex(&baseline_colour[slot]),
                first_texel_hex(&after_colour[slot]),
                first_texel_hex(&set_pipeline_colour[slot]),
            )
        })
        .collect();
    eprintln!(
        "c63b verdict: case=six-colour-depth-only colors={} depth_before={} depth_center={} \
         depth_corner={} depth_set_pipeline={} colour_before->after|set_pipeline=[{}]",
        COLOUR_FORMATS.len(),
        depth_at(&baseline_depth, EDGE / 2, EDGE / 2),
        centre,
        corner,
        set_pipeline_centre,
        colours.join(", "),
    );
}

/// The pipeline/pass gate still refuses a pair whose colour shapes differ, by
/// its stable name, before any draw is encoded.
#[test]
fn c63b_depth_pass_refuses_a_different_colour_shape_by_name() {
    let dir = TempDir::new("c63b-depth-pass-refusal");
    let metallib = compile_metallib(dir.path(), "c63b_depth_pass_refusal", MSL);
    let transport = open_transport();

    let colour_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the colour target is created");
    let colour_id = transport
        .register_render_target(&colour_target)
        .expect("the colour target registers");
    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the depth target is created");
    let depth_id = transport
        .register_render_target(&depth_target)
        .expect("the depth target registers");

    let state = depth_only_state();
    transport
        .register_content_hashed_graphics_pipeline(
            0xC63B_0202,
            &metallib,
            "c63b_depth_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("the depth-only PSO registers");

    let one_colour_pass = BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: colour_id.0,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        }],
        depth_stencil: Some(DepthStencilAttachment {
            allocation_id: depth_id.0,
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
    };

    let error = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: mask_commands(one_colour_pass, 0xC63B_0202),
            },
            &HashMap::from([
                ((colour_id.0, GENERATION), VmBufferId(colour_id.0)),
                ((depth_id.0, GENERATION), VmBufferId(depth_id.0)),
            ]),
        )
        .expect_err("six declared colour formats cannot serve a one-colour pass");
    assert!(
        error.to_string().contains("color-format-mismatch"),
        "the refusal must be the pipeline/pass colour class: {error}"
    );
    eprintln!("c63b verdict: case=different-colour-shape refused=true reason={error}");
}
