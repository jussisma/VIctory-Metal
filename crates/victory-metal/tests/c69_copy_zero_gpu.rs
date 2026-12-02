//! Cycle 69 hardware proof: the last two copy refusals cannot reach the encoder
//! and the measured format-recast pair is decided by the D3D12 block rule.
//!
//! The 540 s Cycle 68 boot answered two refusals. One was a copy the host
//! encoded whose destination mip did not exist on the live texture; Metal
//! rejected it at execution (`destination mip level is out of range`). The
//! other was the live `R32G32_UINT` -> `BC7_UNORM_SRGB` pair, which the host
//! already classified as `recast-texel-size` before encoding.
//!
//! This file proves, on a real Metal device with `MTL_DEBUG_LAYER=1`:
//!
//! * `case=destination-mip-dropped` — a `CopyTextureRegion` whose destination
//!   mip is one past the live `mipmapLevelCount` is dropped by the planner with
//!   the named `copy-subresource-range` class. No blit encoder is created, no
//!   command buffer is committed, and the submission answers `Ok` instead of a
//!   Metal execution error or a refused submission.
//! * `case=recast-texel-size-dropped-before-encode` — the measured live pair
//!   (64x64 8-byte texels into a 256x256 16-byte-block level) is decided by the
//!   D3D12 block rule before any blit exists. The submission answers `Ok`, no
//!   command buffer is committed, the drop is counted, and the destination
//!   keeps every byte it had.
//! * `case=legal-recast-byte-exact` — the neighbouring legal recast (64x64
//!   8-byte texels into a 256x256 8-byte-block level) moves every byte exactly;
//!   the readback equals a CPU reference of the source bytes.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c69_copy_zero_gpu -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! Clean room: every texture, pattern and dimension is constructed here; no
//! guest byte, name or path is used.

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

/// The measured live source edge for the recast pair.
const SOURCE_EDGE: u32 = 64;
/// The measured live destination edge: four texels per source texel per axis.
const DESTINATION_EDGE: u32 = SOURCE_EDGE * 4;
/// A synthetic edge for the destination-mip case.
const MIP_EDGE: u32 = 32;
const GENERATION: u32 = 1;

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

fn texture_desc(format: TextureFormat, edge: u32, mip_levels: u32) -> TextureDesc {
    TextureDesc {
        width: edge,
        height: edge,
        depth: 1,
        mip_levels,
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

fn wire_subresource(allocation_id: u64, mip: u16, slice: u16) -> WireSubresource {
    WireSubresource {
        allocation_id,
        generation: GENERATION,
        mip_level: mip,
        slice,
    }
}

fn allocations(ids: &[u64]) -> HashMap<(u64, u32), VmBufferId> {
    ids.iter()
        .map(|id| ((*id, GENERATION), VmBufferId(*id)))
        .collect()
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

fn copy_region(
    sequence: u32,
    source: WireSubresource,
    destination: WireSubresource,
    size: [u32; 3],
) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![CommandV3::CopyTextureRegion(CopyTextureRegion {
            src: source,
            dst: destination,
            src_origin: [0, 0, 0],
            dst_origin: [0, 0, 0],
            size,
        })],
    }
}

fn no_refusal_class(paths: &victory_metal::macos::blit::CopyPathTotals, class: &str) -> u64 {
    paths
        .refusal_classes
        .iter()
        .find(|(name, _)| *name == class)
        .map_or(0, |(_, count)| *count)
}

/// A destination mip one past the live `mipmapLevelCount` must be dropped with
/// the named class before any blit encoder or command buffer exists. The second
/// submission is the control: a legal mip-0 copy on the same device still runs,
/// proving the drop left the device healthy rather than hiding a Metal error.
#[test]
#[ignore = "hardware proof; run with --include-ignored under the GPU lock"]
fn c69_an_out_of_range_destination_mip_never_reaches_the_encoder() {
    let transport = open_transport();

    let source = 0xC69_0001;
    let destination = 0xC69_0002;
    let control_source = 0xC69_0011;
    let control_destination = 0xC69_0012;
    for id in [source, destination, control_source, control_destination] {
        transport
            .register_registry_texture(id, texture_desc(TextureFormat::Rgba8Unorm, MIP_EDGE, 1))
            .expect("the 32x32 single-mip texture is created");
    }

    // Paint the destination so the dropped copy is distinguishable from any
    // write: a skip must change no byte.
    let dest_row = exact_row_bytes(TextureFormat::Rgba8Unorm, MIP_EDGE);
    let kept = pattern(dest_row * MIP_EDGE as usize);
    for (id, bytes) in [(destination, &kept), (control_destination, &kept)] {
        transport
            .upload_registry_texture_region(
                id,
                registry_subresource(),
                bytes,
                dest_row,
                [0, 0, 0],
                [MIP_EDGE, MIP_EDGE, 1],
            )
            .expect("the destination pattern uploads");
    }
    let source_bytes = pattern(dest_row * MIP_EDGE as usize);
    for (id, bytes) in [(source, &source_bytes), (control_source, &source_bytes)] {
        transport
            .upload_registry_texture_region(
                id,
                registry_subresource(),
                bytes,
                dest_row,
                [0, 0, 0],
                [MIP_EDGE, MIP_EDGE, 1],
            )
            .expect("the source pattern uploads");
    }

    reset_copy_trace_for_test();
    let before = transport.async_submit_stats();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_region(
                1,
                wire_subresource(source, 0, 0),
                // The live texture has exactly one mip, so level 1 does not
                // exist. Before this fix the box check invented a 16x16 extent
                // for it and Metal rejected the encoded blit at execution.
                wire_subresource(destination, 1, 0),
                [16, 16, 1],
            ),
            &allocations(&[source, destination]),
        )
        .expect("an out-of-range destination mip is dropped, not a Metal failure");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "the drop must answer Ok, not a refused submission"
    );
    assert_eq!(
        stats.blit_encoders, 0,
        "no blit encoder may be created for a bound that does not exist"
    );
    let dropped_encoders = stats.blit_encoders;
    assert_eq!(last_unknown_id(), 0);
    let after = transport.async_submit_stats();
    assert_eq!(
        after.submitted, before.submitted,
        "a dropped copy commits no command buffer"
    );
    let paths = copy_path_totals();
    assert_eq!(paths.refused, 1, "the drop is counted once");
    assert_eq!(
        no_refusal_class(&paths, "copy-subresource-range"),
        1,
        "the named class must name the subresource bound: {paths:?}"
    );
    assert_eq!(
        no_refusal_class(&paths, "recast-texel-size"),
        0,
        "this is a subresource bound, not a format recast"
    );

    // The destination is byte-identical: the dropped copy wrote nothing.
    let read = transport
        .read_registry_texture_region(
            destination,
            registry_subresource(),
            [0, 0, 0],
            [MIP_EDGE, MIP_EDGE, 1],
        )
        .expect("the untouched destination reads back");
    assert_eq!(
        exact_rows(&read, dest_row, MIP_EDGE as usize),
        kept,
        "a dropped copy must not change one destination byte"
    );

    // Control: a legal copy on the same device still encodes and moves bytes.
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_region(
                2,
                wire_subresource(control_source, 0, 0),
                wire_subresource(control_destination, 0, 0),
                [MIP_EDGE, MIP_EDGE, 1],
            ),
            &allocations(&[control_source, control_destination]),
        )
        .expect("a legal mip-0 copy is answered");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.blit_encoders, 1, "the control copy is encoded");
    transport
        .wait_for_gpu()
        .expect("the control copy completes");
    let read = transport
        .read_registry_texture_region(
            control_destination,
            registry_subresource(),
            [0, 0, 0],
            [MIP_EDGE, MIP_EDGE, 1],
        )
        .expect("the control destination reads back");
    assert_eq!(
        exact_rows(&read, dest_row, MIP_EDGE as usize),
        source_bytes,
        "the control copy proves the device still executes after the drop"
    );

    eprintln!(
        "c69copy verdict: case=destination-mip-dropped status=ok blit_encoders={} \
         submitted_delta={} class_count={} destination_untouched=true control_bytes={} paths={}",
        dropped_encoders,
        after.submitted - before.submitted,
        no_refusal_class(&paths, "copy-subresource-range"),
        source_bytes.len(),
        paths.summary()
    );
}

/// The measured live recast pair: a 64x64 `R32G32_UINT` source into a 256x256
/// `BC7_UNORM_SRGB` level. One 8-byte source texel is 32,768 bytes of box data;
/// the 64x64 destination box is 16x16 blocks of 16 bytes, i.e. 4,096 bytes.
/// The D3D12 rule requires identical block size and shape, so no byte-exact
/// one-texel-per-block copy exists. Cycle 69 decides it before encoding, counts
/// it in the copy census, commits no command buffer, and answers `Ok` instead
/// of failing the submission.
#[test]
#[ignore = "hardware proof; run with --include-ignored under the GPU lock"]
fn c69_the_live_recast_pair_is_dropped_before_encoding_and_counted() {
    let transport = open_transport();
    let source = 0xC69_0101;
    let destination = 0xC69_0102;
    transport
        .register_registry_texture(
            source,
            texture_desc(TextureFormat::Rg32Uint, SOURCE_EDGE, 1),
        )
        .expect("the 8-byte-texel source is created");
    transport
        .register_registry_texture(
            destination,
            texture_desc(TextureFormat::Bc7RgbaSrgb, DESTINATION_EDGE, 1),
        )
        .expect("the BC7 sRGB destination is created");

    let dest_row = exact_row_bytes(TextureFormat::Bc7RgbaSrgb, DESTINATION_EDGE);
    let dest_rows = rows_for(TextureFormat::Bc7RgbaSrgb, DESTINATION_EDGE);
    let untouched = pattern(dest_row * dest_rows);
    transport
        .upload_registry_texture_region(
            destination,
            registry_subresource(),
            &untouched,
            dest_row,
            [0, 0, 0],
            [DESTINATION_EDGE, DESTINATION_EDGE, 1],
        )
        .expect("the BC7 destination pattern uploads");

    reset_copy_trace_for_test();
    let before = transport.async_submit_stats();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &copy_region(
                3,
                wire_subresource(source, 0, 0),
                wire_subresource(destination, 0, 0),
                [SOURCE_EDGE, SOURCE_EDGE, 1],
            ),
            &allocations(&[source, destination]),
        )
        .expect("8 bytes cannot be one 16-byte block, but the submission is not failed");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "the pre-encode drop answers Ok, not a refused submission"
    );
    assert_eq!(
        stats.blit_encoders, 0,
        "the block-rule mismatch must not create a blit encoder"
    );
    assert_eq!(last_unknown_id(), 0);
    let after = transport.async_submit_stats();
    assert_eq!(
        after.submitted, before.submitted,
        "a pre-encode drop commits no command buffer"
    );
    let paths = copy_path_totals();
    assert_eq!(paths.texel_recast, 0, "no recast ran");
    assert_eq!(
        paths.texel_recast_refused, 1,
        "the D3D12 block-rule drop has its own counter: {paths:?}"
    );
    assert_eq!(
        no_refusal_class(&paths, "recast-texel-size"),
        1,
        "{paths:?}"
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
        exact_rows(&read, dest_row, dest_rows),
        untouched,
        "a dropped copy must not change one destination byte"
    );

    eprintln!(
        "c69copy verdict: case=recast-texel-size-dropped-before-encode \
         status=ok submitted_delta={} blit_encoders={} texel_recast_refused={} \
         destination_untouched=true paths={}",
        after.submitted - before.submitted,
        stats.blit_encoders,
        paths.texel_recast_refused,
        paths.summary()
    );
}

/// The neighbouring legal recast: the same 8-byte source texel into an 8-byte
/// destination block (BC1). Now one texel is one block, and the whole 64x64
/// source box is the whole 256x256 destination level. The readback is compared
/// with the exact source byte stream.
#[test]
#[ignore = "hardware proof; run with --include-ignored under the GPU lock"]
fn c69_the_legal_recast_moves_every_byte_exactly() {
    let transport = open_transport();
    let source = 0xC69_0201;
    let destination = 0xC69_0202;
    transport
        .register_registry_texture(
            source,
            texture_desc(TextureFormat::Rg32Uint, SOURCE_EDGE, 1),
        )
        .expect("the 8-byte-texel source is created");
    transport
        .register_registry_texture(
            destination,
            texture_desc(TextureFormat::Bc1Rgba, DESTINATION_EDGE, 1),
        )
        .expect("the BC1 destination is created");

    let source_row = exact_row_bytes(TextureFormat::Rg32Uint, SOURCE_EDGE);
    let source_rows = rows_for(TextureFormat::Rg32Uint, SOURCE_EDGE);
    let input = pattern(source_row * source_rows);
    let dest_row = exact_row_bytes(TextureFormat::Bc1Rgba, DESTINATION_EDGE);
    let dest_rows = rows_for(TextureFormat::Bc1Rgba, DESTINATION_EDGE);
    assert_eq!(
        input.len(),
        dest_row * dest_rows,
        "one 8-byte source texel must be one 8-byte destination block"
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
            &copy_region(
                4,
                wire_subresource(source, 0, 0),
                wire_subresource(destination, 0, 0),
                [SOURCE_EDGE, SOURCE_EDGE, 1],
            ),
            &allocations(&[source, destination]),
        )
        .expect("the legal recast is answered");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(last_unknown_id(), 0);
    assert_eq!(stats.blit_encoders, 1, "both hops run on one blit encoder");
    let paths = copy_path_totals();
    assert_eq!(paths.texel_recast, 1, "the recast class is counted once");
    assert_eq!(paths.refused, 0);
    assert_eq!(paths.texel_recast_refused, 0);
    transport.wait_for_gpu().expect("the recast completes");

    let read = transport
        .read_registry_texture_region(
            destination,
            registry_subresource(),
            [0, 0, 0],
            [DESTINATION_EDGE, DESTINATION_EDGE, 1],
        )
        .expect("the destination reads back");
    let copied = exact_rows(&read, dest_row, dest_rows);
    assert_eq!(copied.len(), input.len(), "the copy must move every byte");
    assert_eq!(copied, input, "the readback must equal the source stream");
    eprintln!(
        "c69copy verdict: case=legal-recast-byte-exact src_box={SOURCE_EDGE}x{SOURCE_EDGE} \
         dst_box={DESTINATION_EDGE}x{DESTINATION_EDGE} copied_bytes={} blit_encoders={} \
         paths={}",
        copied.len(),
        stats.blit_encoders,
        paths.summary()
    );
}
