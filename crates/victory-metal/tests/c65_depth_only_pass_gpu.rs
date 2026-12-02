//! Cycle 65 hardware proof: a colour-declaring PSO drawn into a pass that
//! binds no colour attachment.
//!
//! D3D12 legalises the pair: an `OMSetRenderTargets` with no RTV discards the
//! colour write while depth and stencil are still written and tested. The live
//! boot refused 807 submissions because the host's pipeline/pass gate treated
//! the pair as impossible (`color-format-mismatch`). This file proves on a real
//! Metal device that:
//!
//! * `case=depth-only-pass-admitted` — a PSO that declares `rgba8unorm` colour
//!   and a depth format draws into a pass with a depth attachment and zero
//!   colour attachments. Depth is written exactly, the pipeline is named in the
//!   `depth_only_pass_discarded` telemetry rows, and a registered colour target
//!   the pass does not bind keeps every byte it held before the draw.
//! * `case=sample-count-mismatch` — the same pipeline into a 4-sample pass is
//!   still refused with the exact word `pipeline/pass sample-count-mismatch`.
//! * `case=depth-format-mismatch` — the pipeline into a pass whose depth format
//!   differs is still refused with the exact word
//!   `pipeline/pass depth-format-mismatch`.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c65_depth_only_pass_gpu -- --test-threads=1 --nocapture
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
use victory_metal::macos::device::{
    DirectMetalTransport, PipelineAbi, pipeline_pass_compatibility_json,
    reset_pipeline_pass_compatibility,
};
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
/// Wire handle of the colour-declaring pipeline the depth-only pass selects.
const COLOUR_PSO: u64 = 65_001;
/// The colour the untouched target is filled with before the depth pass.
const KEPT_COLOUR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// Covers the left half at z=0.25 and the right half at z=0.75 with two
/// triangles. The fragment function declares a colour output: this is a
/// colour-declaring PSO, not a pixel-less one.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c65_vertex(uint vid [[vertex_id]]) {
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

vertex VOut c65_vertex_half(uint vid [[vertex_id]]) {
    float2 corners[6] = {
        float2(-1.0, -1.0), float2(1.0, -1.0), float2(-1.0, 1.0),
        float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)
    };
    VOut out;
    out.position = float4(corners[vid], 0.5, 1.0);
    return out;
}

fragment float4 c65_fragment(VOut in [[stage_in]]) {
    return float4(0.9, 0.1, 0.2, 1.0);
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

/// Depth writes plus a stencil operation that cannot be confused with the
/// cleared value: `Invert` turns the cleared `0` into `0xff` wherever the draw
/// runs. No stencil reference is needed.
fn stencil_invert_state() -> DepthStencilState {
    let invert = StencilFaceState {
        fail: StencilOperation::Invert,
        depth_fail: StencilOperation::Invert,
        pass: StencilOperation::Invert,
        func: CompareFunction::Always,
        read_mask: 0xff,
        write_mask: 0xff,
    };
    DepthStencilState {
        depth_enable: true,
        depth_write: true,
        depth_func: CompareFunction::Always,
        stencil_enable: true,
        front: invert,
        back: invert,
    }
}

/// A colour-declaring graphics state: one colour format plus a depth format.
fn colour_pso_state() -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: Some("c65_fragment".to_string()),
        depth_stencil: Some(depth_state(CompareFunction::Less, true)),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

/// The same colour format on a stencil-capable depth format, with the stencil
/// operation that proves stencil still runs in a colourless pass.
fn stencil_pso_state() -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32FloatStencil8),
        fragment_entry: Some("c65_fragment".to_string()),
        depth_stencil: Some(stencil_invert_state()),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

fn stencil_equal_zero() -> DepthStencilState {
    let equal = StencilFaceState {
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
        func: CompareFunction::Equal,
        read_mask: 0xff,
        write_mask: 0xff,
    };
    DepthStencilState {
        depth_enable: true,
        depth_write: true,
        depth_func: CompareFunction::Always,
        stencil_enable: true,
        front: equal,
        back: equal,
    }
}

/// A second state that only survives the stencil test where the cleared `0`
/// is still in force: reference `0`, compare `Equal`, keep, no stencil write.
/// Its vertex stage writes z=0.5 everywhere, so a depth of 0.5 at a pixel means
/// the stencil test passed and 0.25 means it failed.
fn stencil_equal_zero_state() -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32FloatStencil8),
        fragment_entry: Some("c65_fragment".to_string()),
        depth_stencil: Some(stencil_equal_zero()),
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

fn depth_stencil_pass(depth: u64) -> BeginRenderPass {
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
            stencil_load: LoadOp::Clear,
            stencil_store: StoreOp::Store,
            clear_stencil: 0,
        }),
    }
}

fn colour_pass(colour: u64) -> BeginRenderPass {
    BeginRenderPass {
        colors: vec![ColorAttachment {
            view_format: 0,
            allocation_id: colour,
            generation: GENERATION,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: KEPT_COLOUR,
        }],
        depth_stencil: None,
    }
}

/// A colour pass that loads (rather than clears) the depth/stencil plane, so a
/// draw can be tested against the stencil values a previous pass wrote.
fn colour_and_load_depth_pass(colour: u64, depth: u64) -> BeginRenderPass {
    colour_and_depth_pass_with(colour, depth, LoadOp::Load)
}

/// The control shape: the same colour pass over a plane it clears itself, so
/// every stencil value is a known `0`.
fn colour_and_clear_depth_pass(colour: u64, depth: u64) -> BeginRenderPass {
    colour_and_depth_pass_with(colour, depth, LoadOp::Clear)
}

fn colour_and_depth_pass_with(colour: u64, depth: u64, load: LoadOp) -> BeginRenderPass {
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
            depth_load: load,
            depth_store: StoreOp::Store,
            clear_depth: 1.0,
            stencil_load: load,
            stencil_store: StoreOp::Store,
            clear_stencil: 0,
        }),
    }
}

fn colour_and_other_depth_pass(colour: u64, depth: u64) -> BeginRenderPass {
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
    draw_commands_with(pass, pipeline, depth_state(CompareFunction::Less, true), 12)
}

fn draw_commands_with(
    pass: BeginRenderPass,
    pipeline: u64,
    depth: DepthStencilState,
    vertex_count: u32,
) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(pass),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetDepthStencilState(depth),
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
            vertex_count,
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

fn rgba_at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = ((y * EDGE + x) as usize) * 4;
    [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
}

/// The exact eight-bit pattern [`KEPT_COLOUR`] clears to.
fn kept_colour_bytes() -> [u8; 4] {
    [
        (KEPT_COLOUR[0] * 255.0).round() as u8,
        (KEPT_COLOUR[1] * 255.0).round() as u8,
        (KEPT_COLOUR[2] * 255.0).round() as u8,
        (KEPT_COLOUR[3] * 255.0).round() as u8,
    ]
}

#[test]
fn c65_colour_pso_draws_into_a_depth_only_pass_and_writes_exact_depth() {
    let dir = TempDir::new("c65-depth-only-pass");
    let metallib = compile_metallib(dir.path(), "c65_depth_only_pass", MSL);
    let transport = open_transport();
    reset_pipeline_pass_compatibility();

    // ------------------------------------------------------------ case A
    // The live pair: a colour-declaring PSO into a pass that binds no colour.
    let depth_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32Float)
        .expect("the Depth32Float target is created");
    let depth_id = transport
        .register_render_target(&depth_target)
        .expect("the Depth32Float target registers");
    let colour_target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the colour target is created");
    let colour_id = transport
        .register_render_target(&colour_target)
        .expect("the colour target registers");
    transport
        .register_content_hashed_graphics_pipeline(
            COLOUR_PSO,
            &metallib,
            "c65_vertex",
            &colour_pso_state(),
            PipelineAbi::default(),
        )
        .expect("the colour-declaring pipeline registers");

    // Fill the colour target with a known pattern, in a pass of its own. The
    // depth pass below never binds it.
    let allocations = HashMap::from([
        ((depth_id.0, GENERATION), VmBufferId(depth_id.0)),
        ((colour_id.0, GENERATION), VmBufferId(colour_id.0)),
    ]);
    let (reply, _) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(colour_pass(colour_id.0)),
                    CommandV3::EndRenderPass,
                ],
            },
            &allocations,
        )
        .expect("the colour fill pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the colour fill completes");
    let before = transport
        .read_render_target_bytes(&colour_target)
        .expect("the colour target reads back");
    assert_eq!(rgba_at(&before, 0, 0), kept_colour_bytes());
    assert_eq!(rgba_at(&before, EDGE - 1, EDGE - 1), kept_colour_bytes());

    // The depth-only pass: zero colour attachments, one depth attachment.
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands: draw_commands(depth_pass(depth_id.0), COLOUR_PSO),
            },
            &allocations,
        )
        .expect("a colour-declaring pipeline is admitted into a colourless pass");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "the pass is encoded, not dropped");
    transport.wait_for_gpu().expect("the depth-only pass completes");

    let bytes = transport
        .read_render_target_bytes(&depth_target)
        .expect("the depth plane reads back");
    for (x, y, expected) in [
        (EDGE / 4, EDGE / 2, 0.25f32),
        (EDGE / 4, 1, 0.25),
        (EDGE * 3 / 4, EDGE / 2, 0.75),
        (EDGE * 3 / 4, EDGE - 2, 0.75),
    ] {
        assert_eq!(
            depth_at_f32(&bytes, x, y),
            expected,
            "pixel ({x},{y}) must hold the exact depth the vertex shader wrote"
        );
    }

    // The colour output went nowhere: the registered, unbound target is byte
    // for byte what the earlier clear left.
    let after = transport
        .read_render_target_bytes(&colour_target)
        .expect("the colour target reads back again");
    assert_eq!(
        after, before,
        "the depth pass must not touch a colour target it does not bind"
    );
    assert_eq!(rgba_at(&after, EDGE / 4, EDGE / 2), kept_colour_bytes());
    assert_eq!(rgba_at(&after, EDGE * 3 / 4, EDGE / 2), kept_colour_bytes());
    eprintln!(
        "c65depth verdict: case=depth-only-pass-admitted pipeline={COLOUR_PSO} \
         pipeline_colors=[70] pipeline_depth=260 pass_colors=[] pass_depth=260 \
         left={} right={} colour_untouched=true encoders={}",
        depth_at_f32(&bytes, EDGE / 4, EDGE / 2),
        depth_at_f32(&bytes, EDGE * 3 / 4, EDGE / 2),
        stats.render_encoders,
    );

    // The admission is named in telemetry, per pipeline id.
    let census = pipeline_pass_compatibility_json();
    let row = format!("{{\"pipeline_id\": {COLOUR_PSO}, \"admissions\": 1}}");
    assert!(
        census.contains("\"depth_only_pass_discarded\": ["),
        "the telemetry names the admissions: {census}"
    );
    assert!(
        census.contains(&row),
        "pipeline {COLOUR_PSO} must be named with one admission: {census}"
    );
    assert!(
        census.contains("\"depth_only_pass_omitted\": 0"),
        "the admission list did not overflow: {census}"
    );
    assert!(
        !census.contains(&format!("\"pipeline_id\": {COLOUR_PSO}, \"refusals\"")),
        "the admitted pair is not a refusal: {census}"
    );

    // ------------------------------------------------------------ case B
    // A 4-sample pass cannot use a 1-sample pipeline: exact refusal word.
    let msaa_depth = transport
        .create_render_target_2d_samples(EDGE, EDGE, PixelFormat::Depth32Float, 4)
        .expect("a 4-sample Depth32Float target is created");
    let msaa_id = transport
        .register_render_target(&msaa_depth)
        .expect("the 4-sample target registers");
    let error = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands: draw_commands(depth_pass(msaa_id.0), COLOUR_PSO),
            },
            &HashMap::from([((msaa_id.0, GENERATION), VmBufferId(msaa_id.0))]),
        )
        .expect_err("a 1-sample pipeline cannot rasterize a 4-sample pass");
    assert!(
        error.to_string().contains("pipeline/pass sample-count-mismatch"),
        "the refusal must keep its exact word: {error}"
    );
    assert!(
        !error.to_string().contains("color-format-mismatch"),
        "sample count is decided before colour: {error}"
    );
    eprintln!("c65depth verdict: case=sample-count-mismatch refused=true reason={error}");
    let census = pipeline_pass_compatibility_json();
    assert!(
        census.contains(&format!(
            "{{\"pipeline_id\": {COLOUR_PSO}, \"pipeline_raster_sample_count\": 1, \
             \"pipeline_color_formats\": [70], \"pipeline_depth_format\": 252, \
             \"pass_raster_sample_count\": 4, \"pass_color_formats\": [], \
             \"pass_depth_format\": 252, \"compatibility\": \"sample-count-mismatch\", \
             \"refusals\": 1}}"
        )),
        "the refusing pair is named in telemetry even past the row cap: {census}"
    );

    // ------------------------------------------------------------ case C
    // The same colour formats and a different depth format: exact refusal word.
    let stencil_depth = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32FloatStencil8)
        .expect("the Depth32FloatStencil8 target is created");
    let stencil_id = transport
        .register_render_target(&stencil_depth)
        .expect("the Depth32FloatStencil8 target registers");
    let error = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 4,
                list: None,
                commands: draw_commands(
                    colour_and_other_depth_pass(colour_id.0, stencil_id.0),
                    COLOUR_PSO,
                ),
            },
            &HashMap::from([
                ((colour_id.0, GENERATION), VmBufferId(colour_id.0)),
                ((stencil_id.0, GENERATION), VmBufferId(stencil_id.0)),
            ]),
        )
        .expect_err("a Depth32Float pipeline cannot rasterize a Depth32FloatStencil8 pass");
    assert!(
        error.to_string().contains("pipeline/pass depth-format-mismatch"),
        "the refusal must keep its exact word: {error}"
    );
    eprintln!("c65depth verdict: case=depth-format-mismatch refused=true reason={error}");

    // The colour target the refused passes named is still untouched.
    let after_refusals = transport
        .read_render_target_bytes(&colour_target)
        .expect("the colour target reads back after the refusals");
    assert_eq!(
        after_refusals, before,
        "a refused pass encodes nothing and leaves every attachment alone"
    );

    // ------------------------------------------------------------ case D
    // Stencil still runs in a colourless pass. A colourless pass writes the
    // stencil plane with `Invert` (cleared 0 -> 0xff); a later colour+DS pass
    // whose stencil state compares `Equal` against the default reference 0 can
    // only paint where that write did not happen. Colour readback is the
    // evidence: the stencil plane itself needs a depth-stencil blit option the
    // host readback helper does not use.
    const STENCIL_PSO: u64 = 65_002;
    const EQUAL_ZERO_PSO: u64 = 65_003;
    transport
        .register_content_hashed_graphics_pipeline(
            STENCIL_PSO,
            &metallib,
            "c65_vertex",
            &stencil_pso_state(),
            PipelineAbi::default(),
        )
        .expect("the stencil colour-declaring pipeline registers");
    transport
        .register_content_hashed_graphics_pipeline(
            EQUAL_ZERO_PSO,
            &metallib,
            "c65_vertex_half",
            &stencil_equal_zero_state(),
            PipelineAbi::default(),
        )
        .expect("the Equal-zero probe pipeline registers");

    let inverted_ds = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32FloatStencil8)
        .expect("the first Depth32FloatStencil8 target is created");
    let inverted_ds_id = transport
        .register_render_target(&inverted_ds)
        .expect("the first Depth32FloatStencil8 target registers");
    let fresh_ds = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Depth32FloatStencil8)
        .expect("the second Depth32FloatStencil8 target is created");
    let fresh_ds_id = transport
        .register_render_target(&fresh_ds)
        .expect("the second Depth32FloatStencil8 target registers");
    let probe_colour = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the stencil probe colour target is created");
    let probe_colour_id = transport
        .register_render_target(&probe_colour)
        .expect("the stencil probe colour target registers");
    let control_colour = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the control colour target is created");
    let control_colour_id = transport
        .register_render_target(&control_colour)
        .expect("the control colour target registers");

    // One colourless pass that writes 0xff into the stencil plane.
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 5,
                list: None,
                commands: draw_commands_with(
                    depth_stencil_pass(inverted_ds_id.0),
                    STENCIL_PSO,
                    stencil_invert_state(),
                    12,
                ),
            },
            &HashMap::from([(
                (inverted_ds_id.0, GENERATION),
                VmBufferId(inverted_ds_id.0),
            )]),
        )
        .expect("the stencil colourless pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("the stencil pass completes");

    // The probe binds colour and loads the stencil plane that pass left behind.
    let probe = |sequence: u32, colour: u64, depth: u64, load: fn(u64, u64) -> BeginRenderPass| {
        SubmissionV3 {
            sequence,
            list: None,
            commands: draw_commands_with(
                load(colour, depth),
                EQUAL_ZERO_PSO,
                stencil_equal_zero(),
                6,
            ),
        }
    };
    let bounds = |colour: u64, depth: u64| {
        HashMap::from([
            ((colour, GENERATION), VmBufferId(colour)),
            ((depth, GENERATION), VmBufferId(depth)),
        ])
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &probe(6, probe_colour_id.0, inverted_ds_id.0, colour_and_load_depth_pass),
            &bounds(probe_colour_id.0, inverted_ds_id.0),
        )
        .expect("the Equal-zero probe pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("the probe completes");
    let probed = transport
        .read_render_target_bytes(&probe_colour)
        .expect("the probe colour target reads back");
    // The colourless pass wrote 0xff, so `Equal 0` fails at every pixel and the
    // probe's fragment writes nothing: the clear stays black.
    assert_eq!(
        rgba_at(&probed, EDGE / 4, EDGE / 4),
        [0, 0, 0, 255],
        "the stencil plane written by the colourless pass must fail Equal 0"
    );
    assert_eq!(rgba_at(&probed, EDGE * 3 / 4, EDGE * 3 / 4), [0, 0, 0, 255]);

    // Control: the identical probe over a freshly cleared (stencil 0) plane
    // does paint, so the failure above is the stencil value, not the draw.
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &probe(7, control_colour_id.0, fresh_ds_id.0, colour_and_clear_depth_pass),
            &bounds(control_colour_id.0, fresh_ds_id.0),
        )
        .expect("the control probe pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("the control completes");
    let control = transport
        .read_render_target_bytes(&control_colour)
        .expect("the control colour target reads back");
    let painted = rgba_at(&control, EDGE * 3 / 4, EDGE * 3 / 4);
    assert_ne!(
        painted,
        [0, 0, 0, 255],
        "the probe must paint where stencil is 0, or the case proves nothing"
    );
    eprintln!(
        "c65depth verdict: case=stencil-in-colourless-pass pipeline={STENCIL_PSO} \
         inverted_probe={:?} fresh_probe={painted:?}",
        rgba_at(&probed, EDGE * 3 / 4, EDGE * 3 / 4),
    );

    reset_pipeline_pass_compatibility();
}
