//! C70 hardware proof: a texture allocated from a UAV-first registration is a
//! real Metal attachment.
//!
//! A live boot under `MTL_DEBUG_LAYER=1` (abort mode) died in its **first**
//! render pass, before a frame was presented:
//!
//! ```text
//! _MTLDebugValidateRenderPassDescriptorAndTrackAttachments:370: failed assertion
//! RenderPass Descriptor Validation — Texture at colorAttachment[0] has usage
//! (0x13) which doesn't specify MTLTextureUsageRenderTarget (0x04)
//! ```
//!
//! `0x13` is `PixelFormatView | ShaderRead | ShaderWrite`: a texture the guest
//! registered UAV-first and then bound as a colour target. This file proves the
//! allocation rule with the Metal validation layer in abort mode:
//!
//! * `case=colour`: one compute dispatch writes a known pattern into a
//!   UAV-first RGBA8 texture through a UAV texture table; the same submission
//!   then binds that texture as colour attachment `[0]` with `LoadOp::Load` and
//!   draws over the left half only. The right half must still hold the compute
//!   pattern, and the frame completes.
//! * `case=depth`: a sampled-first `Depth32Float` texture is bound as the depth
//!   attachment of a vertex-only pass and written. The same assertion would
//!   fire on the old allocation (`0x11`), so completion under abort-mode
//!   validation is the proof.
//! * `case=uav-only`: the same compute-written texture, never bound as an
//!   attachment, reads back bit-identical, so the extra allocation bit changed
//!   no format or contents.
//!
//! Run serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c70b_attach_usage_gpu -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! Clean room: synthetic MSL, synthetic textures, no guest binary or asset.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage, PipelineState, StageLibrary, TextureDesc, TextureDimension,
    TextureFormat, TextureRegistry, TextureSubresource, TextureUsage,
    encode_compute_threadgroup_state, reset_texture_usage_telemetry, texture_usage_telemetry,
};
use victory_metal::wire::{Dispatch3d, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CompareFunction, DepthStencilAttachment,
    DepthStencilState, DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, DrawState,
    LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StencilFaceState, StencilOperation,
    StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 4;
const GENERATION: u32 = 1;
/// Texture handle the compute pass writes and the render pass binds.
const TEX: u64 = 0xC70B_0101;
/// Depth texture handle.
const DEPTH_TEX: u64 = 0xC70B_0102;
const COMPUTE_PIPELINE: u64 = 0xC70B_0201;
const GRAPHICS_PIPELINE: u64 = 0xC70B_0202;
const DEPTH_PIPELINE: u64 = 0xC70B_0203;

/// `MTLTextureUsageRenderTarget`, as Metal declares it.
const MTL_TEXTURE_USAGE_RENDER_TARGET: u64 = 4;

/// Compute kernel: writes one exact texel through a UAV texture table.
const COMPUTE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float, access::write> primary;
    texture2d<float, access::write> duplicate;
    long reserved;
};

struct KernelAbi {
    device TextureDescriptor *uavs [[id(0)]];
};

kernel void c70b_write_tex(constant KernelAbi &abi [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    abi.uavs[0].primary.write(float4(64.0, 128.0, 192.0, 255.0) / 255.0,
                              uint2(tid % 4u, tid / 4u));
}
"#;

/// Graphics shaders: a full-screen triangle and an exact constant fragment.
const GRAPHICS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c70b_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = {
        float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)
    };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 c70b_fragment() {
    return float4(0.9, 0.1, 0.2, 1.0);
}

vertex VOut c70b_depth_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = {
        float2(-0.5, -0.5), float2(0.5, -0.5), float2(0.0, 0.5)
    };
    VOut out;
    out.position = float4(corners[vid], 0.5, 1.0);
    return out;
}
"#;

/// Exact compute texel: `(64, 128, 192, 255) / 255`.
const EXACT_TEXEL: [u8; 4] = [64, 128, 192, 255];
/// Exact fragment bytes for `(0.9, 0.1, 0.2, 1.0)`.
const EXACT_FRAGMENT: [u8; 4] = [229, 26, 51, 255];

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
    // SAFETY: this test binary owns its environment and the suite runs with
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

fn uav_desc(format: TextureFormat, width: u32, height: u32) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        },
        label: None,
    }
}

fn sampled_desc(format: TextureFormat, width: u32, height: u32) -> TextureDesc {
    TextureDesc {
        width,
        height,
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

fn register_compute_pipeline(transport: &DirectMetalTransport, metallib: &[u8]) {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("one compute texture table must build");
    let stages = [StageLibrary {
        role: FunctionRole::Kernel,
        metallib,
        entry: "c70b_write_tex",
    }];
    transport
        .register_content_hashed_compute_pipeline_stages(
            COMPUTE_PIPELINE,
            &stages,
            &encode_compute_threadgroup_state([EDGE * EDGE, 1, 1]),
            PipelineAbi::compute(layout),
        )
        .expect("the UAV compute pipeline registers");
}

fn register_colour_pipeline(transport: &DirectMetalTransport, metallib: &[u8]) {
    transport
        .register_content_hashed_graphics_pipeline(
            GRAPHICS_PIPELINE,
            metallib,
            "c70b_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("c70b_fragment".to_string()),
                ..PipelineState::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::default(),
        )
        .expect("the colour pipeline registers");
}

fn register_depth_pipeline(transport: &DirectMetalTransport, metallib: &[u8]) {
    transport
        .register_content_hashed_graphics_pipeline(
            DEPTH_PIPELINE,
            metallib,
            "c70b_depth_vertex",
            &PipelineState {
                color_formats: Vec::new(),
                depth_format: Some(TextureFormat::Depth32Float),
                fragment_entry: None,
                depth_stencil: Some(depth_state()),
                ..PipelineState::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::default(),
        )
        .expect("the depth-only pipeline registers");
}

fn write_uav_then_read_back(transport: &DirectMetalTransport) {
    let allocations = HashMap::from([((TEX, GENERATION), VmBufferId(TEX))]);
    let commands = vec![
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: COMPUTE_PIPELINE,
        }),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Uav,
            bindings: vec![DescriptorTableEntryV3::Texture(TEX)],
        }),
        CommandV3::Dispatch3d(Dispatch3d {
            pipeline_id: COMPUTE_PIPELINE,
            group_counts: [1, 1, 1],
            threads_per_group: [EDGE * EDGE, 1, 1],
            bindings: Vec::new(),
        }),
    ];
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the compute dispatch encodes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.compute_encoders, 1, "one compute encoder ran");
    transport.wait_for_gpu().expect("the compute dispatch completes");

    let read = transport
        .read_registry_texture_region(
            TEX,
            TextureSubresource::single(0, 0),
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("the UAV texture reads back");
    for row in 0..EDGE as usize {
        for column in 0..EDGE as usize {
            let at = row * read.bytes_per_row + column * 4;
            assert_eq!(
                &read.bytes[at..at + 4],
                &EXACT_TEXEL,
                "the compute pattern is exact at ({column},{row})"
            );
        }
    }
}

#[test]
#[ignore = "hardware proof: run under the GPU lock with MTL_DEBUG_LAYER=1"]
fn c70b_uav_first_colour_attachment_keeps_compute_contents_and_completes() {
    let dir = TempDir::new("c70b-attach-colour");
    let compute_library = compile_metallib(dir.path(), "c70b_compute", COMPUTE_MSL);
    let graphics_library = compile_metallib(dir.path(), "c70b_graphics", GRAPHICS_MSL);
    let transport = open_transport();
    register_compute_pipeline(&transport, &compute_library);
    register_colour_pipeline(&transport, &graphics_library);

    transport
        .register_registry_texture(TEX, uav_desc(TextureFormat::Rgba8Unorm, EDGE, EDGE))
        .expect("the UAV-first texture registers");

    // One submission: compute writes every texel, then the render pass loads the
    // texture and draws over the left half only.
    let allocations = HashMap::from([((TEX, GENERATION), VmBufferId(TEX))]);
    let commands = vec![
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: COMPUTE_PIPELINE,
        }),
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Uav,
            bindings: vec![DescriptorTableEntryV3::Texture(TEX)],
        }),
        CommandV3::Dispatch3d(Dispatch3d {
            pipeline_id: COMPUTE_PIPELINE,
            group_counts: [1, 1, 1],
            threads_per_group: [EDGE * EDGE, 1, 1],
            bindings: Vec::new(),
        }),
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: TEX,
                generation: GENERATION,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Load,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 0.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: GRAPHICS_PIPELINE,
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
            width: EDGE / 2,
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
    ];
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the render pass binds the UAV-first texture without an assertion");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.compute_encoders, 1, "the compute dispatch ran");
    assert_eq!(stats.render_encoders, 1, "the render pass encoded");
    transport.wait_for_gpu().expect("the frame completes");

    let read = transport
        .read_registry_texture_region(
            TEX,
            TextureSubresource::single(0, 0),
            [0, 0, 0],
            [EDGE, EDGE, 1],
        )
        .expect("the attachment reads back");
    for row in 0..EDGE as usize {
        for column in 0..EDGE as usize {
            let at = row * read.bytes_per_row + column * 4;
            let expected = if (column as u32) < EDGE / 2 {
                EXACT_FRAGMENT
            } else {
                EXACT_TEXEL
            };
            assert_eq!(
                &read.bytes[at..at + 4],
                &expected,
                "({column},{row}) must hold the drawn fragment on the left and the \
                 compute pattern on the right"
            );
        }
    }
    eprintln!(
        "c70b verdict: case=colour compute_texel={EXACT_TEXEL:?} fragment={EXACT_FRAGMENT:?} \
         encoders={}/{} completes=true",
        stats.compute_encoders, stats.render_encoders
    );
}

#[test]
#[ignore = "hardware proof: run under the GPU lock with MTL_DEBUG_LAYER=1"]
fn c70b_sampled_first_depth_is_a_real_dsv_and_the_pass_completes() {
    let dir = TempDir::new("c70b-attach-depth");
    let graphics_library = compile_metallib(dir.path(), "c70b_depth_graphics", GRAPHICS_MSL);
    let transport = open_transport();
    register_depth_pipeline(&transport, &graphics_library);

    transport
        .register_registry_texture(
            DEPTH_TEX,
            sampled_desc(TextureFormat::Depth32Float, EDGE * 4, EDGE * 4),
        )
        .expect("the sampled-first depth texture registers");

    let allocations = HashMap::from([((DEPTH_TEX, GENERATION), VmBufferId(DEPTH_TEX))]);
    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: Vec::new(),
            depth_stencil: Some(DepthStencilAttachment {
                allocation_id: DEPTH_TEX,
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
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: DEPTH_PIPELINE,
        }),
        CommandV3::SetDepthStencilState(depth_state()),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(EDGE * 4),
            height: f64::from(EDGE * 4),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: EDGE * 4,
            height: EDGE * 4,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the depth attachment binds without an assertion");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1, "the depth pass encoded");
    transport.wait_for_gpu().expect("the depth pass completes");
    eprintln!(
        "c70b verdict: case=depth dsv_usage_has_render_target=true encoders={} completes=true",
        stats.render_encoders
    );
}

#[test]
#[ignore = "hardware proof: run under the GPU lock with MTL_DEBUG_LAYER=1"]
fn c70b_live_usage_comes_from_the_object_and_a_widen_preserves_contents() {
    const LIVE: u64 = 0xC70B_0103;
    const LIVE_DEPTH: u64 = 0xC70B_0104;
    const LIVE_UAV: u64 = 0xC70B_0105;
    let transport = open_transport();
    let mut registry = TextureRegistry::new(&transport).expect("registry");
    reset_texture_usage_telemetry();

    // A UAV-first RGBA8 texture: the object, not the entry, carries RT.
    registry
        .register(LIVE_UAV, uav_desc(TextureFormat::Rgba8Unorm, 8, 8))
        .expect("UAV-first texture");
    let entry = registry.get(LIVE_UAV).expect("registered");
    assert!(
        !entry.desc().usage.render_target,
        "the guest did not ask for an attachment"
    );
    assert_eq!(
        entry.live_mtl_usage() & MTL_TEXTURE_USAGE_RENDER_TARGET as usize,
        MTL_TEXTURE_USAGE_RENDER_TARGET as usize,
        "MTLTexture.usage exposes MTLTextureUsageRenderTarget"
    );

    // A sampled-first depth texture is a real DSV allocation too.
    registry
        .register(
            LIVE_DEPTH,
            sampled_desc(TextureFormat::Depth32Float, 8, 8),
        )
        .expect("sampled depth texture");
    let depth = registry.get(LIVE_DEPTH).expect("registered");
    assert!(!depth.desc().usage.render_target);
    assert_eq!(
        depth.live_mtl_usage() & MTL_TEXTURE_USAGE_RENDER_TARGET as usize,
        MTL_TEXTURE_USAGE_RENDER_TARGET as usize,
        "the live depth texture carries the render-target bit"
    );

    // Force a re-creation: sampled -> shader-write. The known contents must
    // survive every copied byte.
    registry
        .register(LIVE, sampled_desc(TextureFormat::Rgba8Unorm, 8, 8))
        .expect("sampled texture");
    let pattern = [7u8, 11, 13, 17];
    let mut rows = vec![0u8; 256 * 8];
    for row in 0..8usize {
        for column in 0..8usize {
            let at = row * 256 + column * 4;
            rows[at..at + 4].copy_from_slice(&pattern);
        }
    }
    registry
        .upload_texture_region(
            LIVE,
            TextureSubresource::single(0, 0),
            &rows,
            256,
            [0, 0, 0],
            [8, 8, 1],
        )
        .expect("upload the known pattern");
    let before = registry
        .get(LIVE)
        .expect("live texture")
        .object_identity();
    let widened = TextureDesc {
        usage: TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        },
        ..sampled_desc(TextureFormat::Rgba8Unorm, 8, 8)
    };
    registry
        .register(LIVE, widened)
        .expect("the shader-write widen is supported");
    assert_ne!(
        before,
        registry
            .get(LIVE)
            .expect("new live texture")
            .object_identity(),
        "the object was re-created"
    );
    let read = registry
        .read_texture_region(
            LIVE,
            TextureSubresource::single(0, 0),
            [0, 0, 0],
            [8, 8, 1],
        )
        .expect("read the re-created texture");
    for row in 0..8usize {
        for column in 0..8usize {
            let at = row * read.bytes_per_row + column * 4;
            assert_eq!(&read.bytes[at..at + 4], &pattern);
        }
    }
    let telemetry = texture_usage_telemetry();
    assert_eq!(telemetry.recreated, 1);
    assert!(telemetry.recreate_bytes > 0);
    eprintln!(
        "c70b verdict: case=live-usage rt_from_object=true recreate_bytes={} recreated={}",
        telemetry.recreate_bytes, telemetry.recreated
    );
}

#[test]
#[ignore = "hardware proof: run under the GPU lock with MTL_DEBUG_LAYER=1"]
fn c70b_uav_only_texture_is_bit_identical_and_never_an_attachment() {
    let dir = TempDir::new("c70b-uav-only");
    let compute_library = compile_metallib(dir.path(), "c70b_uav_only", COMPUTE_MSL);
    let transport = open_transport();
    register_compute_pipeline(&transport, &compute_library);
    transport
        .register_registry_texture(TEX, uav_desc(TextureFormat::Rgba8Unorm, EDGE, EDGE))
        .expect("the UAV-first texture registers");
    // Never bound as an attachment.
    write_uav_then_read_back(&transport);
    eprintln!("c70b verdict: case=uav-only texel={EXACT_TEXEL:?} bit_identical=true");
}
