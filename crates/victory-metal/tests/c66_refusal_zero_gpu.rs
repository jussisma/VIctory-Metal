//! Cycle 66 hardware proof: the two remaining refused-submission classes are
//! admitted or refused by name, with no fabricated handle and no suppression.
//!
//! The Cycle 65 final boot refused 30 submissions: 24 `invalid-argument` from
//! a pass whose depth attachment was a different size from its colour
//! attachments, and 6 `unknown-handle` rows for a texture whose raw
//! `MTLPixelFormat` was 13. The evidence names the raw value, and Metal's own
//! enum makes 13 `R8Uint` (31 is `RG8Unorm_sRGB`); that format is a legal
//! colour attachment and was simply unmodelled by the attachment-facing
//! `PixelFormat`.
//!
//! This file proves on a real Metal device, with `MTL_DEBUG_LAYER=1`:
//!
//! * `case=mismatched-extent-admitted` — a 64x64 colour target and a 32x32
//!   depth target (and the reverse) render with exact colour and exact depth
//!   pixels at the minimum extent, and the admission counter increments.
//! * `case=unrepresentable-refused` — a pass with no attachment at all is still
//!   refused by name, not silently encoded.
//! * `case=r8uint-attachment-admitted` — a registered texture created for the
//!   observed raw format binds, draws and reads back, and the submission is
//!   `Ok` instead of `UnknownHandle`.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c66_refusal_zero_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: synthetic MSL, synthetic colour/depth targets, no guest binary,
//! asset, path or dump.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::device::{
    DirectMetalTransport, PipelineAbi, pipeline_pass_compatibility_json,
    reset_pipeline_pass_compatibility, reset_viewport_clamp_count, viewport_clamp_count,
};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::{PixelFormat, pass_extent_mismatch_count};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CompareFunction, DepthStencilAttachment,
    DepthStencilState, DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect,
    StencilFaceState, StencilOperation, StoreOp, SubmissionV3, Viewport,
};

/// The larger attachment's edge.
const BIG: u32 = 64;
/// The smaller attachment's edge and the pass area.
const SMALL: u32 = 32;
const GENERATION: u32 = 1;
/// Wire handle of the colour+depth pipeline.
const COLOUR_PSO: u64 = 66_001;
/// Wire handle of the unsigned-integer colour pipeline.
const U8_PSO: u64 = 66_002;
/// The colour a separate pass fills the colour target with before the draw, so
/// "painted" and "kept" pixels are distinguishable.
const KEPT: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

/// Covers the left half of the pass area at z=0.25 and the right half at
/// z=0.75, exactly as the depth proof needs. The fragment writes the same
/// exact eight-bit colour everywhere.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c66_vertex(uint vid [[vertex_id]]) {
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

fragment float4 c66_fragment(VOut in [[stage_in]]) {
    return float4(0.25, 0.5, 0.75, 1.0);
}

vertex VOut c66_u8_vertex(uint vid [[vertex_id]]) {
    float2 corners[6] = {
        float2(-1.0, -1.0), float2(1.0, -1.0), float2(-1.0, 1.0),
        float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)
    };
    VOut out;
    out.position = float4(corners[vid], 0.5, 1.0);
    return out;
}

fragment uint c66_u8_fragment(VOut in [[stage_in]]) {
    return 1u;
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

fn colour_psos() -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: Some(TextureFormat::Depth32Float),
        fragment_entry: Some("c66_fragment".to_string()),
        depth_stencil: Some(depth_state()),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

fn u8_pso() -> Vec<u8> {
    let state = PipelineState {
        color_formats: vec![TextureFormat::R8Uint],
        depth_format: None,
        fragment_entry: Some("c66_u8_fragment".to_string()),
        ..PipelineState::default()
    };
    state.encode(PipelineStage::Graphics)
}

fn colour_attachment(colour: u64, load: LoadOp, clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id: colour,
        generation: GENERATION,
        mip_level: 0,
        slice: 0,
        load,
        store: StoreOp::Store,
        clear_color: clear,
    }
}

fn depth_attachment(depth: u64) -> DepthStencilAttachment {
    DepthStencilAttachment {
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
    }
}

/// The viewport/scissor the title would set: the minimum extent of the pass.
fn pass_commands(
    pass: BeginRenderPass,
    pipeline: u64,
    vertex_count: u32,
    with_depth: bool,
) -> Vec<CommandV3> {
    let mut commands = vec![
        CommandV3::BeginRenderPass(pass),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
    ];
    if with_depth {
        commands.push(CommandV3::SetDepthStencilState(depth_state()));
    }
    commands.extend([
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(SMALL),
            height: f64::from(SMALL),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: SMALL,
            height: SMALL,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::Draw(DrawState {
            vertex_count,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]);
    commands
}

fn depth_at_f32(bytes: &[u8], edge: u32, x: u32, y: u32) -> f32 {
    let at = ((y * edge + x) as usize) * 4;
    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn rgba_at(bytes: &[u8], edge: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * edge + x) as usize) * 4;
    [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
}

fn byte_at(bytes: &[u8], edge: u32, x: u32, y: u32) -> u8 {
    bytes[(y * edge + x) as usize]
}

/// The exact eight-bit pattern the drawn fragment writes.
const PAINTED: [u8; 4] = [64, 128, 191, 255];
/// The exact eight-bit pattern [`KEPT`] clears to.
const KEPT_BYTES: [u8; 4] = [255, 0, 0, 255];

#[test]
fn c66_mismatched_extent_passes_render_and_unknown_format_binds() {
    let dir = TempDir::new("c66-refusal-zero");
    let metallib = compile_metallib(dir.path(), "c66_refusal_zero", MSL);
    let transport = open_transport();
    reset_pipeline_pass_compatibility();
    assert_eq!(
        pass_extent_mismatch_count(),
        0,
        "a fresh ledger starts at zero"
    );

    transport
        .register_content_hashed_graphics_pipeline(
            COLOUR_PSO,
            &metallib,
            "c66_vertex",
            &colour_psos(),
            PipelineAbi::default(),
        )
        .expect("the colour+depth pipeline registers");
    transport
        .register_content_hashed_graphics_pipeline(
            U8_PSO,
            &metallib,
            "c66_u8_vertex",
            &u8_pso(),
            PipelineAbi::default(),
        )
        .expect("the R8Uint pipeline registers");

    // ---------------------------------------------------------- case A
    // 64x64 colour + 32x32 depth: the depth plane is smaller. D3D12 legalises
    // the pair and clips the pass to the viewport; Metal needs the minimum
    // render-target extent the host now publishes.
    let colour_big = transport
        .create_render_target_2d(BIG, BIG, PixelFormat::Rgba8Unorm)
        .expect("the 64x64 colour target is created");
    let colour_big_id = transport
        .register_render_target(&colour_big)
        .expect("the 64x64 colour target registers");
    let depth_small = transport
        .create_render_target_2d(SMALL, SMALL, PixelFormat::Depth32Float)
        .expect("the 32x32 depth target is created");
    let depth_small_id = transport
        .register_render_target(&depth_small)
        .expect("the 32x32 depth target registers");
    let allocations = HashMap::from([
        ((colour_big_id.0, GENERATION), VmBufferId(colour_big_id.0)),
        ((depth_small_id.0, GENERATION), VmBufferId(depth_small_id.0)),
    ]);

    // Fill the whole colour target with the kept colour in a pass of its own.
    let kept_pass = BeginRenderPass {
        colors: vec![colour_attachment(
            colour_big_id.0,
            LoadOp::Clear,
            KEPT,
        )],
        depth_stencil: None,
    };
    let (reply, _) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(kept_pass),
                    CommandV3::EndRenderPass,
                ],
            },
            &allocations,
        )
        .expect("the colour fill pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the colour fill completes");
    let before = transport
        .read_render_target_bytes(&colour_big)
        .expect("the 64x64 colour target reads back");
    assert_eq!(rgba_at(&before, BIG, 0, 0), KEPT_BYTES);
    assert_eq!(rgba_at(&before, BIG, 48, 48), KEPT_BYTES);

    let mismatched = BeginRenderPass {
        colors: vec![colour_attachment(
            colour_big_id.0,
            LoadOp::Load,
            [0.0, 0.0, 0.0, 0.0],
        )],
        depth_stencil: Some(depth_attachment(depth_small_id.0)),
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 2,
                list: None,
                commands: pass_commands(mismatched, COLOUR_PSO, 12, true),
            },
            &allocations,
        )
        .expect("a 64x64 colour + 32x32 depth pass is admitted");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "the pass is encoded, not dropped");
    transport.wait_for_gpu().expect("the mismatched pass completes");
    assert_eq!(
        pass_extent_mismatch_count(),
        1,
        "the admitted mismatched pass is counted"
    );

    let after = transport
        .read_render_target_bytes(&colour_big)
        .expect("the 64x64 colour target reads back");
    assert_eq!(rgba_at(&after, BIG, 8, 8), PAINTED);
    assert_eq!(rgba_at(&after, BIG, 24, 24), PAINTED);
    assert_eq!(
        rgba_at(&after, BIG, 48, 48),
        KEPT_BYTES,
        "the pass area is the minimum extent, so the 64x64 pixel outside it is kept"
    );
    let depth = transport
        .read_render_target_bytes(&depth_small)
        .expect("the 32x32 depth plane reads back");
    assert_eq!(depth_at_f32(&depth, SMALL, 8, 8), 0.25);
    assert_eq!(depth_at_f32(&depth, SMALL, 24, 24), 0.75);
    eprintln!(
        "c66 verdict: case=mismatched-extent-admitted colour=64x64 depth=32x32 \
         left={} right={} outside={:?}",
        depth_at_f32(&depth, SMALL, 8, 8),
        depth_at_f32(&depth, SMALL, 24, 24),
        rgba_at(&after, BIG, 48, 48),
    );

    // ---------------------------------------------------------- case B
    // 32x32 colour + 64x64 depth: the reverse mismatch. The pass area is the
    // colour extent and the depth plane is only written through it.
    let colour_small = transport
        .create_render_target_2d(SMALL, SMALL, PixelFormat::Rgba8Unorm)
        .expect("the 32x32 colour target is created");
    let colour_small_id = transport
        .register_render_target(&colour_small)
        .expect("the 32x32 colour target registers");
    let depth_big = transport
        .create_render_target_2d(BIG, BIG, PixelFormat::Depth32Float)
        .expect("the 64x64 depth target is created");
    let depth_big_id = transport
        .register_render_target(&depth_big)
        .expect("the 64x64 depth target registers");
    let reverse_allocations = HashMap::from([
        ((colour_small_id.0, GENERATION), VmBufferId(colour_small_id.0)),
        ((depth_big_id.0, GENERATION), VmBufferId(depth_big_id.0)),
    ]);

    // Define the whole 64x64 depth plane first. The mismatched pass below clears
    // only its 32x32 pass area, so a pixel outside that area keeps the 1.0 this
    // depth-only pass writes and proves the render-target extent is the minimum.
    let depth_clear = BeginRenderPass {
        colors: Vec::new(),
        depth_stencil: Some(depth_attachment(depth_big_id.0)),
    };
    let (reply, _) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 3,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(depth_clear),
                    CommandV3::EndRenderPass,
                ],
            },
            &reverse_allocations,
        )
        .expect("the 64x64 depth clear pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the depth clear completes");

    let kept_pass = BeginRenderPass {
        colors: vec![colour_attachment(
            colour_small_id.0,
            LoadOp::Clear,
            KEPT,
        )],
        depth_stencil: None,
    };
    let (reply, _) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 4,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(kept_pass),
                    CommandV3::EndRenderPass,
                ],
            },
            &reverse_allocations,
        )
        .expect("the reverse colour fill pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the reverse fill completes");

    let mismatched = BeginRenderPass {
        colors: vec![colour_attachment(
            colour_small_id.0,
            LoadOp::Load,
            [0.0, 0.0, 0.0, 0.0],
        )],
        depth_stencil: Some(depth_attachment(depth_big_id.0)),
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 5,
                list: None,
                commands: pass_commands(mismatched, COLOUR_PSO, 12, true),
            },
            &reverse_allocations,
        )
        .expect("a 32x32 colour + 64x64 depth pass is admitted");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("the reverse pass completes");
    assert_eq!(
        pass_extent_mismatch_count(),
        2,
        "both admitted mismatched passes are counted"
    );

    let painted = transport
        .read_render_target_bytes(&colour_small)
        .expect("the 32x32 colour target reads back");
    assert_eq!(rgba_at(&painted, SMALL, 8, 8), PAINTED);
    assert_eq!(rgba_at(&painted, SMALL, 24, 24), PAINTED);
    let depth = transport
        .read_render_target_bytes(&depth_big)
        .expect("the 64x64 depth plane reads back");
    assert_eq!(depth_at_f32(&depth, BIG, 8, 8), 0.25);
    assert_eq!(depth_at_f32(&depth, BIG, 24, 24), 0.75);
    assert_eq!(
        depth_at_f32(&depth, BIG, 48, 48),
        1.0,
        "the 64x64 depth plane is only written through the 32x32 pass area"
    );
    eprintln!(
        "c66 verdict: case=mismatched-extent-admitted colour=32x32 depth=64x64 \
         left={} right={} outside={}",
        depth_at_f32(&depth, BIG, 8, 8),
        depth_at_f32(&depth, BIG, 24, 24),
        depth_at_f32(&depth, BIG, 48, 48),
    );

    let census = pipeline_pass_compatibility_json();
    assert!(
        census.contains("\"extent_mismatch_admitted\": 2"),
        "the live census publishes the admitted count: {census}"
    );

    // ---------------------------------------------------------- case C
    // Negative control: a pass with no attachment has no representable extent
    // and must still be refused by name, not collapsed into a silent draw or an
    // unknown handle.
    let empty = BeginRenderPass {
        colors: Vec::new(),
        depth_stencil: None,
    };
    let error = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 6,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(empty),
                    CommandV3::EndRenderPass,
                ],
            },
            &allocations,
        )
        .expect_err("a pass with no attachment is refused");
    assert!(
        error
            .to_string()
            .contains("render pass needs 0..=8 colour attachments"),
        "the refusal keeps its exact name: {error}"
    );
    assert_eq!(
        pass_extent_mismatch_count(),
        2,
        "a refused pass is not counted as an admission"
    );
    eprintln!("c66 verdict: case=unrepresentable-refused refused=true reason={error}");

    // ---------------------------------------------------------- case D
    // The observed 6 unknown-handle rows: a registered texture created for raw
    // `MTLPixelFormat` 13 (`R8Uint`) binds as a colour attachment and renders.
    let u8_target = transport
        .create_render_target_2d(SMALL, SMALL, PixelFormat::R8Uint)
        .expect("an R8Uint render target is created");
    assert_eq!(
        u8_target.pixel_format(),
        PixelFormat::R8Uint,
        "the fixture is the observed attachment format"
    );
    let u8_id = transport
        .register_render_target(&u8_target)
        .expect("the R8Uint target registers");
    let u8_pass = BeginRenderPass {
        colors: vec![colour_attachment(u8_id.0, LoadOp::Clear, [0.0; 4])],
        depth_stencil: None,
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 7,
                list: None,
                commands: pass_commands(u8_pass, U8_PSO, 6, false),
            },
            &HashMap::from([((u8_id.0, GENERATION), VmBufferId(u8_id.0))]),
        )
        .expect("the previously unknown handle now admits");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "the R8Uint pass is encoded");
    transport.wait_for_gpu().expect("the R8Uint pass completes");
    assert_eq!(
        pass_extent_mismatch_count(),
        2,
        "a same-extent pass is not a mismatch admission"
    );
    let bytes = transport
        .read_render_target_bytes(&u8_target)
        .expect("the R8Uint target reads back");
    assert_eq!(bytes.len(), (SMALL * SMALL) as usize);
    assert_eq!(byte_at(&bytes, SMALL, 8, 8), 1);
    assert_eq!(byte_at(&bytes, SMALL, 24, 24), 1);
    eprintln!(
        "c66 verdict: case=r8uint-attachment-admitted format={:?} pixel={} encoders={}",
        u8_target.pixel_format(),
        byte_at(&bytes, SMALL, 8, 8),
        stats.render_encoders,
    );

    reset_pipeline_pass_compatibility();
}

/// Cycle 67: a title's full-surface viewport over a pass the host sized to its
/// *smallest* attachment is clipped the way D3D12 clips it, not refused by
/// Metal with `viewport exceeds the render pass attachment extent`.
///
/// The Cycle 66 proof above set the viewport to the minimum extent itself, so
/// it never exercised the live shape: the title keeps its 64x64 viewport while
/// the host shrinks the pass to a 32x32 depth plane, and Metal refuses the pass
/// at commit (the C67 540 s boot answered 839 of those). The clamp makes the
/// pass legal without changing which fragments D3D12 would have written.
#[test]
fn c67_a_viewport_larger_than_the_pass_extent_is_clipped_not_refused() {
    let dir = TempDir::new("c67-viewport-clamp");
    let metallib = compile_metallib(dir.path(), "c67_viewport_clamp", MSL);
    let transport = open_transport();
    reset_pipeline_pass_compatibility();
    reset_viewport_clamp_count();
    transport
        .register_content_hashed_graphics_pipeline(
            COLOUR_PSO,
            &metallib,
            "c66_vertex",
            &colour_psos(),
            PipelineAbi::default(),
        )
        .expect("the colour+depth pipeline registers");

    let colour_big = transport
        .create_render_target_2d(BIG, BIG, PixelFormat::Rgba8Unorm)
        .expect("the 64x64 colour target is created");
    let colour_big_id = transport
        .register_render_target(&colour_big)
        .expect("the 64x64 colour target registers");
    let depth_small = transport
        .create_render_target_2d(SMALL, SMALL, PixelFormat::Depth32Float)
        .expect("the 32x32 depth target is created");
    let depth_small_id = transport
        .register_render_target(&depth_small)
        .expect("the 32x32 depth target registers");
    let allocations = HashMap::from([
        ((colour_big_id.0, GENERATION), VmBufferId(colour_big_id.0)),
        ((depth_small_id.0, GENERATION), VmBufferId(depth_small_id.0)),
    ]);

    // Fill the colour target with the kept colour first, so a fragment the draw
    // never writes is distinguishable from one it paints.
    let kept = BeginRenderPass {
        colors: vec![colour_attachment(colour_big_id.0, LoadOp::Clear, KEPT)],
        depth_stencil: None,
    };
    let (reply, _) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![CommandV3::BeginRenderPass(kept), CommandV3::EndRenderPass],
            },
            &allocations,
        )
        .expect("the fill pass encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the fill completes");

    // The live shape: the pass's smallest attachment is 32x32, the title's
    // viewport and scissor are the 64x64 surface.
    let pass = BeginRenderPass {
        colors: vec![colour_attachment(
            colour_big_id.0,
            LoadOp::Load,
            [0.0, 0.0, 0.0, 0.0],
        )],
        depth_stencil: Some(depth_attachment(depth_small_id.0)),
    };
    let commands = vec![
        CommandV3::BeginRenderPass(pass),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: COLOUR_PSO,
        }),
        CommandV3::SetDepthStencilState(depth_state()),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(BIG),
            height: f64::from(BIG),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: BIG,
            height: BIG,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::Draw(DrawState {
            vertex_count: 12,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    let (reply, stats) = transport
        .submit_v3_with_stats(&SubmissionV3 { sequence: 2, list: None, commands }, &allocations)
        .expect("a 64x64 viewport over a 32x32 pass extent is admitted");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "Metal must not refuse the clipped pass"
    );
    assert_eq!(stats.render_encoders, 1, "the pass is encoded, not dropped");
    transport.wait_for_gpu().expect("the clipped pass completes");
    assert!(
        viewport_clamp_count() >= 2,
        "the clipped viewport and scissor are counted, not silently shrunk: {}",
        viewport_clamp_count()
    );

    let colour = transport
        .read_render_target_bytes(&colour_big)
        .expect("the 64x64 colour target reads back");
    assert_eq!(
        rgba_at(&colour, BIG, 8, 8),
        PAINTED,
        "inside the pass extent the draw paints"
    );
    assert_eq!(rgba_at(&colour, BIG, 24, 24), PAINTED);
    assert_eq!(
        rgba_at(&colour, BIG, 48, 48),
        KEPT_BYTES,
        "outside the pass extent the clamp leaves the pixel untouched"
    );
    let depth = transport
        .read_render_target_bytes(&depth_small)
        .expect("the 32x32 depth plane reads back");
    assert_eq!(
        depth_at_f32(&depth, SMALL, 8, 8),
        0.25,
        "the clamped viewport keeps the left-half depth"
    );
    assert_eq!(depth_at_f32(&depth, SMALL, 24, 24), 0.75);
    eprintln!(
        "c67 verdict: case=viewport-clipped viewport={BIG}x{BIG} pass={SMALL}x{SMALL} \
         painted={:?} outside={:?} depth={}/{}",
        rgba_at(&colour, BIG, 8, 8),
        rgba_at(&colour, BIG, 48, 48),
        depth_at_f32(&depth, SMALL, 8, 8),
        depth_at_f32(&depth, SMALL, 24, 24),
    );
    reset_pipeline_pass_compatibility();
}


#[test]
fn matching_attachment_mip_extents_clear_and_read_back() {
    use victory_metal::macos::registry::{
        TextureDesc, TextureDimension, TextureSubresource, TextureUsage,
    };

    let transport = DirectMetalTransport::new().expect("Metal device");
    reset_pipeline_pass_compatibility();
    let color = 0xc680;
    let depth = 0xc681;
    for (id, edge, mip_levels, format, usage) in [
        (
            color,
            64,
            2,
            TextureFormat::Rgba8Unorm,
            TextureUsage::color_attachment(),
        ),
        (
            depth,
            128,
            3,
            TextureFormat::Depth32Float,
            TextureUsage::depth_attachment(),
        ),
    ] {
        transport
            .register_registry_texture(
                id,
                TextureDesc {
                    width: edge,
                    height: edge,
                    depth: 1,
                    mip_levels,
                    sample_count: 1,
                    array_layers: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage,
                    label: None,
                },
            )
            .expect("register attachment");
    }
    let mut color_attachment = colour_attachment(color, LoadOp::Clear, [1.0, 0.0, 0.0, 1.0]);
    color_attachment.mip_level = 1;
    let mut depth_attachment = depth_attachment(depth);
    depth_attachment.mip_level = 2;
    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment],
                depth_stencil: Some(depth_attachment),
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let allocations = HashMap::from([
        ((color, GENERATION), VmBufferId(color)),
        ((depth, GENERATION), VmBufferId(depth)),
    ]);
    transport
        .submit_v3(&submission, &allocations)
        .expect("clear mip attachments");
    transport.wait_for_gpu().expect("mip clear completes");
    assert_eq!(pass_extent_mismatch_count(), 0);
    let read = transport
        .read_registry_texture_region(
            color,
            TextureSubresource {
                base_mip_level: 1,
                mip_level_count: 1,
                base_array_layer: 0,
                array_layer_count: 1,
            },
            [0, 0, 0],
            [32, 32, 1],
        )
        .expect("read color mip");
    assert_eq!(&read.bytes[..4], &[255, 0, 0, 255]);
    let last = 31 * read.bytes_per_row + 31 * 4;
    assert_eq!(&read.bytes[last..last + 4], &[255, 0, 0, 255]);
}
