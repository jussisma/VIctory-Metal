//! Cycle 63 hardware proof for the texture-copy format classifier.
//!
//! The live title submitted one copy between a 128x128 `R32G32_UINT` source
//! (8-byte texels) and a 512x512 `BC3_UNORM` destination (16-byte 4x4 blocks).
//! A Metal blit requires byte-identical one-texel-per-block geometry; 8 bytes
//! cannot become 16 one-for-one, so no single blit (or buffer recast) moves the
//! pair. This file proves the host classifies it before encoding and never lets
//! the blit reach Metal:
//!
//! * `case=rg32uint-to-bc1unorm` — the neighbouring legal pair (8-byte texel
//!   into an 8-byte block) still recasts byte-exactly through the transient
//!   buffer.
//! * `case=rgba32uint-to-bc3unorm` — the other legal pair (16-byte texel into a
//!   16-byte block) also recasts byte-exactly.
//! * `case=rg32uint-to-bc3unorm-dropped` — the live pair is dropped before any
//!   blit exists, counted once under the named `recast-texel-size` class, the
//!   submission answers `Ok` (Cycle 69: the D3D12 block-rule mismatch no longer
//!   fails the command list), and the destination bytes are byte-identical to
//!   the pattern uploaded before the drop.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 .swarm/bin/timeout-guard 900 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c63_copy_fmt_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: every texture, pattern and shader is constructed here; no guest
//! byte, name or path is used.

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use victory_metal::VmBufferId;
use victory_metal::macos::blit::{copy_path_totals, reset_copy_trace_for_test};
use victory_metal::macos::device::{DirectMetalTransport, last_unknown_id};
use victory_metal::macos::registry::{
    TextureDesc, TextureDimension, TextureFormat, TextureRegionBytes, TextureSubresource,
    TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    CommandV3, CopyTextureRegion, SubmissionV3, TextureSubresource as WireSubresource,
};

/// The uncompressed (type-punned) edge of every case: a whole number of 4x4
/// blocks.
const SOURCE_EDGE: u32 = 128;
/// The destination edge: four texels per source texel in each axis.
const DESTINATION_EDGE: u32 = SOURCE_EDGE * 4;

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

fn texture_desc(format: TextureFormat, edge: u32) -> TextureDesc {
    TextureDesc {
        width: edge,
        height: edge,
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

fn copy_submission(sequence: u32, source: u64, destination: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
            src: wire_subresource(source),
            dst: wire_subresource(destination),
            src_origin: [0, 0, 0],
            dst_origin: [0, 0, 0],
            size: [SOURCE_EDGE, SOURCE_EDGE, 1],
        })],
    }
}

fn allocations(ids: &[u64]) -> HashMap<(u64, u32), VmBufferId> {
    ids.iter().map(|id| ((*id, 1), VmBufferId(*id))).collect()
}

/// Registers and uploads the source, submits the copy, and returns the exact
/// destination bytes plus the blit-encoder count.
fn accepted_recast(
    transport: &DirectMetalTransport,
    source: u64,
    destination: u64,
    source_format: TextureFormat,
    destination_format: TextureFormat,
    sequence: u32,
) -> (Vec<u8>, usize) {
    transport
        .register_registry_texture(source, texture_desc(source_format, SOURCE_EDGE))
        .expect("the source texture is created");
    transport
        .register_registry_texture(
            destination,
            texture_desc(destination_format, DESTINATION_EDGE),
        )
        .expect("the destination texture is created");

    let source_row = exact_row_bytes(source_format, SOURCE_EDGE);
    let source_rows = rows_for(source_format, SOURCE_EDGE);
    let input = pattern(source_row * source_rows);
    assert_eq!(
        input.len(),
        exact_row_bytes(destination_format, DESTINATION_EDGE)
            * rows_for(destination_format, DESTINATION_EDGE),
        "one source texel must be one destination block for an accepted recast"
    );
    transport
        .upload_registry_texture_region(
            source,
            registry_subresource(),
            &input,
            source_row,
            [0, 0, 0],
            [SOURCE_EDGE, SOURCE_EDGE, 1],
        )
        .expect("the source upload completes");

    reset_copy_trace_for_test();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_submission(sequence, source, destination),
            &allocations(&[source, destination]),
        )
        .expect("the legal recast is answered");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(last_unknown_id(), 0);
    assert_eq!(stats.blit_encoders, 1, "both hops run on one blit encoder");
    let paths = copy_path_totals();
    assert_eq!(paths.texel_recast, 1);
    assert_eq!(paths.refused, 0);

    let read = transport
        .read_registry_texture_region(
            destination,
            registry_subresource(),
            [0, 0, 0],
            [DESTINATION_EDGE, DESTINATION_EDGE, 1],
        )
        .expect("the destination reads back");
    let destination_row = exact_row_bytes(destination_format, DESTINATION_EDGE);
    let destination_rows = rows_for(destination_format, DESTINATION_EDGE);
    let copied = exact_rows(&read, destination_row, destination_rows);
    assert_eq!(copied, input, "the recast must move every byte in order");
    (copied, stats.blit_encoders as usize)
}

#[test]
fn c63_a_texel_into_an_equal_block_recasts_exactly_and_a_double_block_drops_before_gpu() {
    let transport = open_transport();

    // 8-byte texel -> 8-byte block: legal one-texel-per-block recast.
    let (copied, encoders) = accepted_recast(
        &transport,
        0xC63_0201,
        0xC63_0202,
        TextureFormat::Rg32Uint,
        TextureFormat::Bc1Rgba,
        1,
    );
    eprintln!(
        "c63copy verdict: case=rg32uint-to-bc1unorm relation=texel-recast copied_bytes={} \
         blit_encoders={encoders}",
        copied.len()
    );

    // 16-byte texel -> 16-byte block: legal one-texel-per-block recast.
    let (copied, encoders) = accepted_recast(
        &transport,
        0xC63_0211,
        0xC63_0212,
        TextureFormat::Rgba32Uint,
        TextureFormat::Bc3Rgba,
        2,
    );
    eprintln!(
        "c63copy verdict: case=rgba32uint-to-bc3unorm relation=texel-recast copied_bytes={} \
         blit_encoders={encoders}",
        copied.len()
    );

    // The live pair: 8-byte texel -> 16-byte block. Upload a known pattern into
    // the destination, refuse the copy before any encoder exists, and prove the
    // destination is byte-identical afterwards.
    let source = 0xC63_0221;
    let destination = 0xC63_0222;
    transport
        .register_registry_texture(source, texture_desc(TextureFormat::Rg32Uint, SOURCE_EDGE))
        .expect("the live source is created");
    transport
        .register_registry_texture(
            destination,
            texture_desc(TextureFormat::Bc3Rgba, DESTINATION_EDGE),
        )
        .expect("the live destination is created");
    let destination_row = exact_row_bytes(TextureFormat::Bc3Rgba, DESTINATION_EDGE);
    let destination_rows = rows_for(TextureFormat::Bc3Rgba, DESTINATION_EDGE);
    let untouched = pattern(destination_row * destination_rows);
    transport
        .upload_registry_texture_region(
            destination,
            registry_subresource(),
            &untouched,
            destination_row,
            [0, 0, 0],
            [DESTINATION_EDGE, DESTINATION_EDGE, 1],
        )
        .expect("the destination pattern uploads");

    reset_copy_trace_for_test();
    let ids = allocations(&[source, destination]);
    let (reply, stats) = transport
        .submit_v3_with_stats(&copy_submission(3, source, destination), &ids)
        .expect(
            "an 8-byte texel cannot be one 16-byte block, but the pre-encode drop is not a \
             failed submission",
        );
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "the D3D12 block-rule drop answers Ok"
    );
    assert_eq!(
        stats.blit_encoders, 0,
        "a drop decided before encoding creates no blit encoder"
    );
    assert_eq!(
        last_unknown_id(),
        0,
        "the drop is a format/shape class, not an unknown handle"
    );
    let paths = copy_path_totals();
    assert_eq!(paths.refused, 1, "the refusal must be counted exactly once");
    assert_eq!(
        paths.texel_recast_refused, 1,
        "the block-rule drop has its own counter"
    );
    assert_eq!(paths.texel_recast, 0);
    assert_eq!(paths.view_relabel, 0);
    assert!(
        paths
            .refusal_classes
            .iter()
            .any(|(class, count)| *class == "recast-texel-size" && *count == 1),
        "the refusal class must be recast-texel-size: {paths:?}"
    );
    let read = transport
        .read_registry_texture_region(
            destination,
            registry_subresource(),
            [0, 0, 0],
            [DESTINATION_EDGE, DESTINATION_EDGE, 1],
        )
        .expect("the untouched destination reads back");
    assert_eq!(
        exact_rows(&read, destination_row, destination_rows),
        untouched,
        "a dropped copy must not change one destination byte"
    );
    eprintln!(
        "c63copy verdict: case=rg32uint-to-bc3unorm-dropped status=ok \
         blit_encoders={} paths={} destination_untouched=true",
        stats.blit_encoders,
        paths.summary()
    );
}
