//! Cycle 67 hardware proof: the byte-exact staged copy bridge, the heavy-draw
//! sampled-texture evidence, and the pass attachment that used to answer
//! `UnknownHandle`.
//!
//! The live boot refused two copy pairs. `R32G32B32A32_UINT` into `BC7_UNORM`
//! is one texel per block but the addressed 512x512 source box is four times
//! the destination level; `R32G32B32A32_UINT` into `R16_UNORM` has equal texel
//! counts but a 16-byte and a 2-byte texel. This file proves that:
//!
//! * `case=staged-rgba32uint-bc7` — a source box whose bytes *do* fit the
//!   destination level is moved exactly through
//!   `copyFromTexture:...toBuffer:` then `copyFromBuffer:...toTexture:`, with
//!   non-zero destination bytes equal to the source in order.
//! * `case=staged-rgba32uint-r16` — the live 128x128 RGBA32_UINT source into
//!   the live 512x512 R16_UNORM destination copies exactly into whole
//!   destination rows, and the untouched rows keep their prior bytes.
//! * `case=non-corresponding-refused` — the live 512x512 source into the live
//!   1024x1024 BC7 level still refuses by name and commits no command buffer.
//! * `case=heavy-pipeline-sampled` — the sampled-texture evidence names the
//!   heavy draw pipeline's id and class, not the first ten draws' bindings.
//! * `case=unrenderable-attachment` — a resolved block-compressed pass
//!   attachment is refused by a named reason with its own counter.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c67_copy_recast_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: synthetic textures, patterns and shaders only; no guest binary,
//! asset, path or dump.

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
use victory_metal::macos::blit::{copy_path_totals, reset_copy_trace_for_test};
use victory_metal::macos::device::{
    DirectMetalTransport, PipelineAbi, attachment_format_refusal_count, last_unknown_id,
    reset_attachment_format_refusal_count,
};
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureRegionBytes,
    TextureSubresource, TextureUsage,
};
use victory_metal::macos::trace;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CopyTextureRegion, DescriptorKind,
    DescriptorTableEntryV3, DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology,
    ScissorRect, StoreOp, SubmissionV3, TextureSubresource as WireSubresource, Viewport,
};

/// The live BC7 destination edge.
const BC7_LEVEL: u32 = 1024;
/// The live BC7/raw source edge.
const RAW_EDGE: u32 = 512;
/// The live R16 destination edge.
const R16_LEVEL: u32 = 512;
/// The live raw source edge for the R16 pair.
const R16_SOURCE_EDGE: u32 = 128;
/// A synthetic RGBA8 target for the sampled-texture case.
const SAMPLE_EDGE: u32 = 4;

const SOURCE: u64 = 0xC670;
const DESTINATION: u64 = 0xC671;

const SAMPLE_TEXTURE: u64 = 0xC680;
const SAMPLE_NONZERO: u64 = 0xC681;
const SAMPLE_TARGET: u64 = 0xC682;
const SAMPLE_ALLOC_TARGET: u64 = 0xC690;
const SAMPLE_PIPELINE: u64 = 0xC6A0;

const BC3_ATTACHMENT: u64 = 0xC6B0;

/// Every byte of every texel is non-zero.
const SAMPLE_COLOR: [u8; 4] = [10, 20, 30, 255];

/// Samples a reflected fragment texture table with one inline sampler. The
/// only wire table is the texture table the trace must describe.
const SAMPLED_TEXTURE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct texture_holder {
    texture2d<float> primary;
};

struct table_abi {
    device texture_holder *textures [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut sampled_texture_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 sampled_texture_fragment(constant table_abi &abi [[buffer(2)]]) {
    constexpr sampler smp(filter::nearest, address::clamp_to_edge, coord::normalized);
    float4 texel = abi.textures[0].primary.sample(smp, float2(0.5, 0.5));
    return float4(texel.r, texel.g, texel.b, 1.0);
}
"#;

/// Opens the native device with Metal API Validation in force.
fn open_transport() -> DirectMetalTransport {
    // SAFETY: this binary owns its environment and the suite runs with
    // `--test-threads=1`, so no other thread reads it before this point.
    unsafe { std::env::set_var("MTL_DEBUG_LAYER", "1") };
    assert_eq!(
        std::env::var("MTL_DEBUG_LAYER").as_deref(),
        Ok("1"),
        "Metal API Validation must be in force for the proof"
    );
    DirectMetalTransport::new().expect(
        "this hardware proof needs a Metal device; a missing device is a failure, not a skip",
    )
}

fn texture_desc(format: TextureFormat, edge: u32, usage: TextureUsage) -> TextureDesc {
    TextureDesc {
        width: edge,
        height: edge,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        label: None,
    }
}

fn registry_subresource() -> TextureSubresource {
    TextureSubresource {
        base_mip_level: 0,
        mip_level_count: 1,
        base_array_layer: 0,
        array_layer_count: 1,
    }
}

fn wire_subresource(allocation_id: u64) -> WireSubresource {
    WireSubresource {
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| ((index * 37 + 11) % 251) as u8)
        .collect()
}

fn exact_row_bytes(format: TextureFormat, width: u32) -> usize {
    if let Some(bytes_per_pixel) = format.bytes_per_pixel() {
        return width as usize * bytes_per_pixel as usize;
    }
    let block = format
        .block_bytes()
        .expect("a block-compressed format names its block size") as usize;
    (width as usize / 4) * block
}

fn rows_for(format: TextureFormat, height: u32) -> usize {
    if format.is_block_compressed() {
        (height / 4) as usize
    } else {
        height as usize
    }
}

fn exact_rows(region: &TextureRegionBytes, row_bytes: usize, rows: usize) -> Vec<u8> {
    region
        .bytes
        .chunks(region.bytes_per_row)
        .take(rows)
        .flat_map(|row| row[..row_bytes.min(row.len())].iter().copied())
        .collect()
}

fn copy_region(source: u64, destination: u64, size: [u32; 3]) -> SubmissionV3 {
    SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
            src: wire_subresource(source),
            dst: wire_subresource(destination),
            src_origin: [0, 0, 0],
            dst_origin: [0, 0, 0],
            size,
        })],
    }
}

fn allocations(ids: &[u64]) -> HashMap<(u64, u32), VmBufferId> {
    ids.iter().map(|id| ((*id, 1), VmBufferId(*id))).collect()
}

#[test]
fn a_recast_preserves_nonzero_texel_origins_in_both_directions() {
    let transport = open_transport();
    let atlas = DESTINATION;
    let output = DESTINATION + 1;
    for (id, format, edge) in [
        (SOURCE, TextureFormat::Rg32Uint, 8),
        (atlas, TextureFormat::Bc1Rgba, 64),
        (output, TextureFormat::Rg32Uint, 8),
    ] {
        transport
            .register_registry_texture(id, texture_desc(format, edge, TextureUsage::sampled()))
            .unwrap();
    }
    let input = pattern(8 * 8 * 8);
    transport
        .upload_registry_texture_region(
            SOURCE, registry_subresource(), &input, 64, [0; 3], [8, 8, 1],
        )
        .unwrap();

    let ids = allocations(&[SOURCE, atlas, output]);
    let raw_origin = [2, 1, 0];
    let atlas_origin = [48, 52, 0];
    let atlas_size = [16, 12, 1];
    let mut forward = copy_region(SOURCE, atlas, [4, 3, 1]);
    let CommandV3::CopyTextureRegion(copy) = &mut forward.commands[0] else {
        unreachable!();
    };
    copy.src_origin = raw_origin;
    copy.dst_origin = atlas_origin;
    let (reply, _) = transport.submit_v3_with_stats(&forward, &ids).unwrap();
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().unwrap();
    let expected: Vec<_> = (1..4)
        .flat_map(|row| input[row * 64 + 16..row * 64 + 48].iter().copied())
        .collect();
    let atlas_bytes = transport
        .read_registry_texture_region(atlas, registry_subresource(), atlas_origin, atlas_size)
        .unwrap();
    assert_eq!(exact_rows(&atlas_bytes, 32, 3), expected);

    let output_origin = [3, 2, 0];
    let mut reverse = copy_region(atlas, output, atlas_size);
    reverse.sequence = 2;
    let CommandV3::CopyTextureRegion(copy) = &mut reverse.commands[0] else {
        unreachable!();
    };
    copy.src_origin = atlas_origin;
    copy.dst_origin = output_origin;
    let (reply, _) = transport.submit_v3_with_stats(&reverse, &ids).unwrap();
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().unwrap();
    let output_bytes = transport
        .read_registry_texture_region(output, registry_subresource(), output_origin, [4, 3, 1])
        .unwrap();
    assert_eq!(exact_rows(&output_bytes, 32, 3), expected);
}

/// Pair 1 with a source box that fits the live BC7 level: 512x128 raw texels
/// are exactly the whole 1024x1024 BC7 level, and the one-texel-per-block map
/// would need a 2048-wide destination.
#[test]
fn staged_rgba32uint_to_bc7_copies_exact_bytes() {
    let transport = open_transport();
    transport
        .register_registry_texture(
            SOURCE,
            texture_desc(TextureFormat::Rgba32Uint, RAW_EDGE, TextureUsage::sampled()),
        )
        .expect("the raw source creates");
    transport
        .register_registry_texture(
            DESTINATION,
            texture_desc(TextureFormat::Bc7Rgba, BC7_LEVEL, TextureUsage::sampled()),
        )
        .expect("the BC7 destination creates");

    let source_row = exact_row_bytes(TextureFormat::Rgba32Uint, RAW_EDGE);
    let source_size = [RAW_EDGE, 128, 1];
    let input = pattern(source_row * source_size[1] as usize);
    assert_eq!(
        input.len(),
        exact_row_bytes(TextureFormat::Bc7Rgba, BC7_LEVEL)
            * rows_for(TextureFormat::Bc7Rgba, BC7_LEVEL),
        "the addressed source bytes must be the whole BC7 level"
    );
    transport
        .upload_registry_texture_region(
            SOURCE,
            registry_subresource(),
            &input,
            source_row,
            [0, 0, 0],
            source_size,
        )
        .expect("the raw source upload completes");

    reset_copy_trace_for_test();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_region(SOURCE, DESTINATION, source_size),
            &allocations(&[SOURCE, DESTINATION]),
        )
        .expect("the staged byte copy is answered");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(last_unknown_id(), 0);
    assert_eq!(stats.blit_encoders, 1, "both hops run on one blit encoder");
    let paths = copy_path_totals();
    assert_eq!(paths.staged_bytes, 1, "the staged class is counted once");
    assert_eq!(paths.texel_recast, 0, "the recast relation is untouched");
    assert_eq!(paths.refused, 0);

    transport.wait_for_gpu().expect("the staged copy completes");
    let read = transport
        .read_registry_texture_region(
            DESTINATION,
            registry_subresource(),
            [0, 0, 0],
            [BC7_LEVEL, BC7_LEVEL, 1],
        )
        .expect("the BC7 destination reads back");
    let destination_row = exact_row_bytes(TextureFormat::Bc7Rgba, BC7_LEVEL);
    let destination_rows = rows_for(TextureFormat::Bc7Rgba, BC7_LEVEL);
    let copied = exact_rows(&read, destination_row, destination_rows);
    assert_eq!(copied.len(), input.len(), "the copy must move every byte");
    assert_eq!(copied, input, "the destination bytes must equal the source");
    assert!(
        copied.iter().any(|byte| *byte != 0),
        "the proof must land non-zero pixels"
    );

    eprintln!(
        "c67copy verdict: case=staged-rgba32uint-bc7 src_box={}x{} dst_box={}x{} \
         copied_bytes={} blit_encoders={} paths={}",
        source_size[0],
        source_size[1],
        BC7_LEVEL,
        BC7_LEVEL,
        copied.len(),
        stats.blit_encoders,
        paths.summary()
    );
}

/// Pair 2's live shape: 128x128 RGBA32_UINT (256 KiB) into a 512x512 R16_UNORM
/// level. The source bytes fill 256 whole R16 rows; the remaining 256 rows
/// keep their prior bytes.
#[test]
fn staged_rgba32uint_to_r16unorm_copies_exact_bytes() {
    let transport = open_transport();
    transport
        .register_registry_texture(
            SOURCE,
            texture_desc(
                TextureFormat::Rgba32Uint,
                R16_SOURCE_EDGE,
                TextureUsage::sampled(),
            ),
        )
        .expect("the raw source creates");
    transport
        .register_registry_texture(
            DESTINATION,
            texture_desc(TextureFormat::R16Unorm, R16_LEVEL, TextureUsage::sampled()),
        )
        .expect("the R16 destination creates");

    let source_row = exact_row_bytes(TextureFormat::Rgba32Uint, R16_SOURCE_EDGE);
    let source_size = [R16_SOURCE_EDGE, R16_SOURCE_EDGE, 1];
    let input = pattern(source_row * source_size[1] as usize);

    // Paint the whole destination with a value the copy does not write, so the
    // untouched rows are distinguishable from the copied bytes.
    let destination_row = exact_row_bytes(TextureFormat::R16Unorm, R16_LEVEL);
    let destination_rows = rows_for(TextureFormat::R16Unorm, R16_LEVEL);
    let fill = vec![0xAB_u8; destination_row * destination_rows];
    transport
        .upload_registry_texture_region(
            DESTINATION,
            registry_subresource(),
            &fill,
            destination_row,
            [0, 0, 0],
            [R16_LEVEL, R16_LEVEL, 1],
        )
        .expect("the destination prefill completes");
    transport
        .upload_registry_texture_region(
            SOURCE,
            registry_subresource(),
            &input,
            source_row,
            [0, 0, 0],
            source_size,
        )
        .expect("the raw source upload completes");

    reset_copy_trace_for_test();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_region(SOURCE, DESTINATION, source_size),
            &allocations(&[SOURCE, DESTINATION]),
        )
        .expect("the staged byte copy is answered");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(last_unknown_id(), 0);
    assert_eq!(stats.blit_encoders, 1);
    let paths = copy_path_totals();
    assert_eq!(paths.staged_bytes, 1);
    assert_eq!(paths.refused, 0);

    transport.wait_for_gpu().expect("the staged copy completes");
    let read = transport
        .read_registry_texture_region(
            DESTINATION,
            registry_subresource(),
            [0, 0, 0],
            [R16_LEVEL, R16_LEVEL, 1],
        )
        .expect("the R16 destination reads back");
    let copied = exact_rows(&read, destination_row, destination_rows);
    assert_eq!(copied.len(), fill.len());
    let copied_rows = input.len() / destination_row;
    assert_eq!(
        &copied[..input.len()],
        input.as_slice(),
        "the addressed bytes must land in order"
    );
    assert!(
        copied[input.len()..].iter().all(|byte| *byte == 0xAB),
        "rows past the staged box keep their prior bytes"
    );
    assert_eq!(
        copied_rows,
        input.len() / destination_row,
        "the staged box is whole destination rows"
    );
    assert!(
        input.iter().any(|byte| *byte != 0),
        "the proof must land non-zero pixels"
    );

    eprintln!(
        "c67copy verdict: case=staged-rgba32uint-r16 src_box={}x{} dst_rows={} \
         copied_bytes={} untouched_rows={} blit_encoders={} paths={}",
        source_size[0],
        source_size[1],
        copied_rows,
        input.len(),
        destination_rows - copied_rows,
        stats.blit_encoders,
        paths.summary()
    );
}

/// The live pair 1 cannot correspond: 512x512 16-byte texels is 4 MiB and the
/// whole 1024x1024 BC7 level is 1 MiB. It refuses by name before any command
/// buffer is committed.
#[test]
fn a_non_corresponding_copy_refuses_before_any_command_buffer() {
    let transport = open_transport();
    transport
        .register_registry_texture(
            SOURCE,
            texture_desc(TextureFormat::Rgba32Uint, RAW_EDGE, TextureUsage::sampled()),
        )
        .expect("the raw source creates");
    transport
        .register_registry_texture(
            DESTINATION,
            texture_desc(TextureFormat::Bc7Rgba, BC7_LEVEL, TextureUsage::sampled()),
        )
        .expect("the BC7 destination creates");

    reset_copy_trace_for_test();
    let before = transport.async_submit_stats();
    let error = transport
        .submit_v3_with_stats(
            &copy_region(SOURCE, DESTINATION, [RAW_EDGE, RAW_EDGE, 1]),
            &allocations(&[SOURCE, DESTINATION]),
        )
        .expect_err("4 MiB cannot fit a 1 MiB destination level");
    assert!(
        error
            .to_string()
            .contains("does not cover one texel per block"),
        "the refusal keeps its named reason: {error}"
    );
    let after = transport.async_submit_stats();
    assert_eq!(
        after.submitted, before.submitted,
        "a refused copy commits no command buffer"
    );
    assert_eq!(
        after.rejected,
        before.rejected + 1,
        "the refusal is counted once"
    );
    let paths = copy_path_totals();
    assert_eq!(paths.staged_bytes, 0, "no staged copy ran");
    assert_eq!(paths.refused, 1);
    assert!(
        paths
            .refusal_classes
            .iter()
            .any(|(class, count)| *class == "recast-extent" && *count == 1),
        "{paths:?}"
    );

    eprintln!(
        "c67copy verdict: case=non-corresponding-refused reason={error} \
         submitted={} rejected={} paths={}",
        after.submitted,
        after.rejected,
        paths.summary()
    );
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

fn sampled_texture_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("fragment root signature must build");
    PipelineAbi::graphics(None, Some(layout))
}

/// The first ten draws bind an all-zero texture. The same pipeline's eleventh
/// draw (and the eleven after it) bind a non-zero texture. Only the heavy
/// pipeline is published, so the evidence names that texture and pipeline.
#[test]
fn the_sampled_texture_evidence_names_the_heavy_pipeline() {
    // SAFETY: this binary owns its environment and the suite runs with
    // `--test-threads=1`.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();

    let dir = TempDir::new("c67-sampled-texture");
    let metallib = compile_metallib(dir.path(), "c67_sampled", SAMPLED_TEXTURE_MSL);
    let transport = open_transport();

    for (handle, format, label) in [
        (SAMPLE_TEXTURE, TextureFormat::Rgba8Unorm, "zero texture"),
        (
            SAMPLE_NONZERO,
            TextureFormat::Rgba8Unorm,
            "non-zero texture",
        ),
        (SAMPLE_TARGET, TextureFormat::Rgba8Unorm, "sample target"),
    ] {
        transport
            .register_registry_texture(
                handle,
                texture_desc(format, SAMPLE_EDGE, TextureUsage::color_attachment()),
            )
            .unwrap_or_else(|error| panic!("{label} creates: {error}"));
    }
    let zero = vec![0u8; SAMPLE_EDGE as usize * SAMPLE_EDGE as usize * 4];
    transport
        .upload_registry_texture_region(
            SAMPLE_TEXTURE,
            registry_subresource(),
            &zero,
            SAMPLE_EDGE as usize * 4,
            [0, 0, 0],
            [SAMPLE_EDGE, SAMPLE_EDGE, 1],
        )
        .expect("the zero texture upload completes");
    let mut lit = zero.clone();
    for texel in lit.chunks_exact_mut(4) {
        texel.copy_from_slice(&SAMPLE_COLOR);
    }
    transport
        .upload_registry_texture_region(
            SAMPLE_NONZERO,
            registry_subresource(),
            &lit,
            SAMPLE_EDGE as usize * 4,
            [0, 0, 0],
            [SAMPLE_EDGE, SAMPLE_EDGE, 1],
        )
        .expect("the non-zero texture upload completes");

    transport
        .register_content_hashed_graphics_pipeline(
            SAMPLE_PIPELINE,
            &metallib,
            "sampled_texture_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("sampled_texture_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            sampled_texture_abi(),
        )
        .expect("the sampled-texture pipeline registers");

    let mut commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: SAMPLE_ALLOC_TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: SAMPLE_PIPELINE,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(SAMPLE_EDGE),
            height: f64::from(SAMPLE_EDGE),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: SAMPLE_EDGE,
            height: SAMPLE_EDGE,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
    ];
    for draw in 0..22 {
        let texture = if draw < 10 {
            SAMPLE_TEXTURE
        } else {
            SAMPLE_NONZERO
        };
        commands.push(CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Texture(texture)],
        }));
        commands.push(CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }));
    }
    commands.push(CommandV3::EndRenderPass);

    let mut ids = allocations(&[SAMPLE_TEXTURE, SAMPLE_NONZERO, SAMPLE_TARGET]);
    ids.insert((SAMPLE_ALLOC_TARGET, 1), VmBufferId(SAMPLE_TARGET));

    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 901,
                list: None,
                commands,
            },
            &ids,
        )
        .expect("the sampled draw submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the GPU completes");

    let evidence = trace::sampled_texture_evidence();
    assert!(
        evidence.class_zero >= 1,
        "the first-ten zero binds remain named: {evidence:?}"
    );
    assert_eq!(evidence.class_non_zero, 1, "the heavy bind is non-zero");
    let entry = evidence
        .bindings
        .iter()
        .find(|entry| entry.pipeline_draws >= trace::HEAVY_PIPELINE_DRAWS)
        .expect("the heavy pipeline is published past the first-ten trace");
    assert_eq!(
        entry.pipeline_id, SAMPLE_PIPELINE,
        "the evidence names the drawing pipeline"
    );
    assert_eq!(entry.class, trace::TEXTURE_CLASS_NONZERO);
    assert_eq!((entry.width, entry.height), (SAMPLE_EDGE, SAMPLE_EDGE));
    assert_eq!(
        entry.nonzero_bytes,
        u64::from(SAMPLE_EDGE) * u64::from(SAMPLE_EDGE) * 4
    );
    assert!(
        evidence.bindings_traced > 1,
        "the traced rows and the heavy row are distinct: {evidence:?}"
    );

    let json = evidence.json_value();
    assert!(
        json.contains(&format!("\"pipeline_id\": {SAMPLE_PIPELINE}")),
        "{json}"
    );
    assert!(json.contains("\"class\": \"non-zero\""), "{json}");
    eprintln!(
        "c67copy verdict: case=heavy-pipeline-sampled pipeline={} draws={} class={} \
         traced_bindings={} zero_rows={} non_zero_rows={} pipeline_id_in_json=true",
        entry.pipeline_id,
        entry.pipeline_draws,
        entry.class,
        evidence.bindings_traced,
        evidence.class_zero,
        evidence.class_non_zero
    );
}

/// A resolved block-compressed texture cannot be a colour attachment. The pass
/// path now refuses it by name and counts it, instead of answering
/// `UnknownHandle`.
#[test]
fn an_unrenderable_pass_attachment_is_refused_by_name() {
    let transport = open_transport();
    transport
        .register_registry_texture(
            BC3_ATTACHMENT,
            texture_desc(TextureFormat::Bc3RgbaSrgb, 64, TextureUsage::sampled()),
        )
        .expect("the block-compressed attachment creates");

    reset_attachment_format_refusal_count();
    let before = transport.async_submit_stats();
    let error = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(BeginRenderPass {
                        colors: vec![ColorAttachment {
                            view_format: 0,
                            allocation_id: BC3_ATTACHMENT,
                            generation: 1,
                            mip_level: 0,
                            slice: 0,
                            load: LoadOp::Clear,
                            store: StoreOp::Store,
                            clear_color: [0.0, 0.0, 0.0, 1.0],
                        }],
                        depth_stencil: None,
                    }),
                    CommandV3::EndRenderPass,
                ],
            },
            &allocations(&[BC3_ATTACHMENT]),
        )
        .expect_err("a block-compressed attachment cannot be rendered into");
    assert_eq!(
        error.to_string(),
        "invalid argument: render pass attachment texture format is not renderable"
    );
    assert_eq!(attachment_format_refusal_count(), 1);
    let after = transport.async_submit_stats();
    assert_eq!(after.submitted, before.submitted);
    assert_eq!(after.rejected, before.rejected + 1);

    eprintln!(
        "c67copy verdict: case=unrenderable-attachment reason={error} refusals={} \
         submitted={} rejected={}",
        attachment_format_refusal_count(),
        after.submitted,
        after.rejected
    );
}
