//! Hardware proof: the two legal cross-`MTLPixelFormat` copy families.
//!
//! Metal's blit refuses a copy between two textures that report different
//! pixel formats, yet two D3D12 families are legal and byte-exact:
//!
//! * A **linear/sRGB pair** keeps identical storage bytes and only changes the
//!   sampling interpretation, so the copy runs through a pixel-format view of
//!   the source ([`COPY_VIEW`] cases). Metal must accept the blit and the
//!   destination must hold the source's exact bytes.
//! * A guest may **type-pun a compressed surface as an uncompressed UINT one**,
//!   which makes one source texel byte-identical to one destination 4x4 block.
//!   Those copies run texture -> transient buffer -> texture on one blit
//!   encoder ([`COPY_RECAST`] cases), with no CPU staging and no wait.
//!
//! The live pairs this file reproduces are the three the deep path refused:
//! `R32G32_UINT -> BC1_UNORM`, `R32G32B32A32_UINT -> BC3_UNORM_SRGB` and
//! `R32G32B32A32_UINT -> BC7_UNORM_SRGB`.
//!
//! Negative controls keep the door closed: `BC1 -> BC7` (two different block
//! sizes) and a recast whose source box is not one texel per destination block
//! both refuse by name and are counted.
//!
//! Every case prints exactly one `c41copy verdict:` line. A missing Metal device
//! fails the test instead of skipping: this file is a hardware gate.
//!
//! Run serialised, with Metal API Validation in force:
//! ```text
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!     --target aarch64-apple-darwin --test c41_bcn_recast_copy_gpu \
//!     -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;

use victory_metal::VmBufferId;
use victory_metal::macos::blit::{CopyPathTotals, copy_path_totals, reset_copy_trace_for_test};
use victory_metal::macos::device::{DirectMetalTransport, last_unknown_id};
use victory_metal::macos::registry::{
    TextureDesc, TextureDimension, TextureFormat, TextureRegionBytes, TextureSubresource,
    TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    CommandV3, CopyTextureRegion, SubmissionV3, TextureSubresource as WireSubresource,
};

/// Texture edge of a view-relabel case: a whole number of 4x4 blocks.
const VIEW_EDGE: u32 = 64;
/// Uncompressed (type-punned) edge of a UINT -> BCn recast case.
const RECAST_SOURCE_EDGE: u32 = 16;
/// Destination edge of a UINT -> BCn recast case: four texels per source one.
const RECAST_DESTINATION_EDGE: u32 = 64;

/// Above this ordinal a fresh handle is used, so cases never collide.
const SOURCE: u64 = 0x81;
/// The copy destination of the first case in a test.
const DESTINATION: u64 = 0x82;

/// Opens the native device with Metal API Validation in force.
///
/// The validation layer reads `MTL_DEBUG_LAYER` when the device is created, so
/// it is asserted before the device exists rather than trusted from the shell.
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

/// One deterministic byte pattern, distinct from any clear value.
fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|index| ((index * 37 + 11) % 251) as u8)
        .collect()
}

/// The exact (unpadded) texel rows of a readback, concatenated.
fn exact_rows(region: &TextureRegionBytes, row_bytes: usize, rows: usize) -> Vec<u8> {
    region
        .bytes
        .chunks(region.bytes_per_row)
        .take(rows)
        .flat_map(|row| row[..row_bytes.min(row.len())].iter().copied())
        .collect()
}

/// Exact bytes in one row of `width` texels of `format`.
fn exact_row_bytes(format: TextureFormat, width: u32) -> usize {
    if let Some(bytes_per_pixel) = format.bytes_per_pixel() {
        return width as usize * bytes_per_pixel as usize;
    }
    let block = format
        .block_bytes()
        .expect("a block-compressed format names its block size") as usize;
    (width as usize / 4) * block
}

/// Texel rows one buffer row covers: four texels per block row when compressed.
fn rows_for(format: TextureFormat, height: u32) -> usize {
    if format.is_block_compressed() {
        (height / 4) as usize
    } else {
        height as usize
    }
}

/// One copy submission of an explicit box.
fn copy_submission(sequence: u32, source: u64, destination: u64, size: [u32; 3]) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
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

/// Registers `format` under `id`, uploads `bytes` and copies into a second
/// texture of `destination_format`, then reads the destination back.
///
/// Returns the destination's exact bytes and the copy-shape census the
/// submission produced.
fn cross_format_copy(
    transport: &DirectMetalTransport,
    source: u64,
    destination: u64,
    source_format: TextureFormat,
    destination_format: TextureFormat,
    source_edge: u32,
    destination_edge: u32,
    size: [u32; 3],
    sequence: u32,
) -> (Vec<u8>, usize, usize, CopyPathTotals) {
    transport
        .register_registry_texture(source, texture_desc(source_format, source_edge))
        .expect("the source texture is created");
    transport
        .register_registry_texture(
            destination,
            texture_desc(destination_format, destination_edge),
        )
        .expect("the destination texture is created");

    let source_row = exact_row_bytes(source_format, source_edge);
    let source_rows = rows_for(source_format, source_edge);
    let input = pattern(source_row * source_rows);
    transport
        .upload_registry_texture_region(
            source,
            registry_subresource(),
            &input,
            source_row,
            [0, 0, 0],
            [source_edge, source_edge, 1],
        )
        .expect("the source upload completes");

    reset_copy_trace_for_test();
    let ids = allocations(&[source, destination]);
    let (reply, stats) = transport
        .submit_v3_with_stats(&copy_submission(sequence, source, destination, size), &ids)
        .expect("the copy submission is answered");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(
        last_unknown_id(),
        0,
        "the copy must not refuse a texture handle"
    );

    let read = transport
        .read_registry_texture_region(
            destination,
            registry_subresource(),
            [0, 0, 0],
            [destination_edge, destination_edge, 1],
        )
        .expect("the destination reads back");
    let destination_row = exact_row_bytes(destination_format, destination_edge);
    let destination_rows = rows_for(destination_format, destination_edge);
    assert_eq!(
        source_row, destination_row,
        "one source texel row must be one destination row"
    );
    assert_eq!(
        source_rows, destination_rows,
        "both ends must have the same row count"
    );
    (
        exact_rows(&read, destination_row, destination_rows),
        stats.blit_encoders as usize,
        input.len(),
        copy_path_totals(),
    )
}

/// One case from the request: a UINT source and a block-compressed destination.
struct RecastCase {
    /// Verdict word.
    label: &'static str,
    /// The type-punned uncompressed source format.
    source: TextureFormat,
    /// The block-compressed destination format.
    destination: TextureFormat,
}

/// The three live pairs Boots #98/#99 refused, plus the reverse direction.
const COPY_RECAST: [RecastCase; 4] = [
    RecastCase {
        label: "rg32uint-to-bc1unorm",
        source: TextureFormat::Rg32Uint,
        destination: TextureFormat::Bc1Rgba,
    },
    RecastCase {
        label: "rgba32uint-to-bc3unorm-srgb",
        source: TextureFormat::Rgba32Uint,
        destination: TextureFormat::Bc3RgbaSrgb,
    },
    RecastCase {
        label: "rgba32uint-to-bc7unorm-srgb",
        source: TextureFormat::Rgba32Uint,
        destination: TextureFormat::Bc7RgbaSrgb,
    },
    RecastCase {
        label: "bc1unorm-to-rg32uint-reverse",
        source: TextureFormat::Bc1Rgba,
        destination: TextureFormat::Rg32Uint,
    },
];

/// One linear/sRGB pair, both directions.
const COPY_VIEW: [(TextureFormat, TextureFormat); 3] = [
    (TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Srgb),
    (TextureFormat::Bgra8Unorm, TextureFormat::Bgra8Srgb),
    (TextureFormat::Bc1Rgba, TextureFormat::Bc1RgbaSrgb),
];

#[test]
fn uint_texels_recast_into_bcn_blocks_with_exact_bytes() {
    let transport = open_transport();
    for (index, case) in COPY_RECAST.iter().enumerate() {
        let source = SOURCE + (index as u64) * 2;
        let destination = DESTINATION + (index as u64) * 2;
        // The wire box uses source texels in both directions.
        let (source_edge, destination_edge) = if case.source.is_block_compressed() {
            (RECAST_DESTINATION_EDGE, RECAST_SOURCE_EDGE)
        } else {
            (RECAST_SOURCE_EDGE, RECAST_DESTINATION_EDGE)
        };
        let (copied, blit_encoders, input_len, paths) = cross_format_copy(
            &transport,
            source,
            destination,
            case.source,
            case.destination,
            source_edge,
            destination_edge,
            [source_edge, source_edge, 1],
            (index + 1) as u32,
        );
        assert_eq!(
            copied.len(),
            input_len,
            "{}: the copy must move every byte",
            case.label
        );
        assert_eq!(
            copied,
            pattern(input_len),
            "{}: the destination bytes must equal the source bytes in order",
            case.label
        );
        assert_eq!(
            blit_encoders, 1,
            "{}: both hops run on one blit encoder",
            case.label
        );
        assert_eq!(
            paths.texel_recast, 1,
            "{}: the recast class must be counted exactly once",
            case.label
        );
        assert_eq!(paths.view_relabel, 0, "{}", case.label);
        assert_eq!(paths.refused, 0, "{}", case.label);
        let (source_box, destination_box) = if case.source.is_block_compressed() {
            (RECAST_DESTINATION_EDGE, RECAST_SOURCE_EDGE)
        } else {
            (RECAST_SOURCE_EDGE, RECAST_DESTINATION_EDGE)
        };
        eprintln!(
            "c41copy verdict: case={} relation=texel-recast src={} mtl={} dst={} mtl={} \
             src_box={}x{} dst_box={}x{} copied_bytes={} blit_encoders={} paths={}",
            case.label,
            case.source.name(),
            case.source.mtl_pixel_format(),
            case.destination.name(),
            case.destination.mtl_pixel_format(),
            source_box,
            source_box,
            destination_box,
            destination_box,
            copied.len(),
            blit_encoders,
            paths.summary()
        );
    }
}

#[test]
fn linear_and_srgb_pairs_copy_through_a_texture_view() {
    let transport = open_transport();
    let mut sequence = 1u32;
    for (index, (linear, srgb)) in COPY_VIEW.iter().enumerate() {
        for (direction, (from, to)) in [(*linear, *srgb), (*srgb, *linear)].into_iter().enumerate()
        {
            let source = 0x101 + (index as u64) * 4 + (direction as u64) * 2;
            let destination = source + 1;
            let (copied, blit_encoders, input_len, paths) = cross_format_copy(
                &transport,
                source,
                destination,
                from,
                to,
                VIEW_EDGE,
                VIEW_EDGE,
                [VIEW_EDGE, VIEW_EDGE, 1],
                sequence,
            );
            sequence += 1;
            assert_eq!(
                copied.len(),
                input_len,
                "{} -> {}: the copy must move every byte",
                from.name(),
                to.name()
            );
            assert_eq!(
                copied,
                pattern(input_len),
                "{} -> {}: the interpretation changes, not one stored byte",
                from.name(),
                to.name()
            );
            assert_eq!(
                blit_encoders,
                1,
                "{} -> {}: one blit encoder",
                from.name(),
                to.name()
            );
            assert_eq!(
                paths.view_relabel,
                1,
                "{} -> {}: the relabel class must be counted exactly once",
                from.name(),
                to.name()
            );
            assert_eq!(paths.refused, 0, "{} -> {}", from.name(), to.name());
            eprintln!(
                "c41copy verdict: case=view-relabel src={} mtl={} dst={} mtl={} \
             edge={} copied_bytes={} blit_encoders={} paths={}",
                from.name(),
                from.mtl_pixel_format(),
                to.name(),
                to.mtl_pixel_format(),
                VIEW_EDGE,
                copied.len(),
                blit_encoders,
                paths.summary()
            );
        }
    }
}

#[test]
fn a_mismatched_block_pair_still_refuses_by_name() {
    let transport = open_transport();
    transport
        .register_registry_texture(SOURCE, texture_desc(TextureFormat::Bc1Rgba, VIEW_EDGE))
        .expect("the BC1 source is created");
    transport
        .register_registry_texture(DESTINATION, texture_desc(TextureFormat::Bc7Rgba, VIEW_EDGE))
        .expect("the BC7 destination is created");

    reset_copy_trace_for_test();
    let ids = allocations(&[SOURCE, DESTINATION]);
    let error = transport
        .submit_v3(
            &copy_submission(1, SOURCE, DESTINATION, [VIEW_EDGE, VIEW_EDGE, 1]),
            &ids,
        )
        .expect_err("BC1 into BC7 must refuse");
    assert!(
        error
            .to_string()
            .contains("texture copy source and destination formats must match"),
        "{error}"
    );
    let paths = copy_path_totals();
    assert_eq!(paths.refused, 1, "the refusal must be counted");
    assert_eq!(paths.texel_recast, 0);
    assert_eq!(paths.view_relabel, 0);
    assert!(
        paths
            .refusal_classes
            .iter()
            .any(|(class, count)| *class == "copy-format-family" && *count == 1),
        "{paths:?}"
    );
    eprintln!(
        "c41copy verdict: case=bc1-to-bc7 refused=true reason={error} paths={}",
        paths.summary()
    );
}

#[test]
fn a_mis_shaped_recast_still_refuses_by_name() {
    let transport = open_transport();
    // A 32-texel UINT edge cannot be one texel per block of a 64-texel BC1
    // destination: the block box would be 128 texels wide.
    transport
        .register_registry_texture(
            SOURCE,
            texture_desc(TextureFormat::Rg32Uint, RECAST_SOURCE_EDGE * 2),
        )
        .expect("the UINT source is created");
    transport
        .register_registry_texture(
            DESTINATION,
            texture_desc(TextureFormat::Bc1Rgba, RECAST_DESTINATION_EDGE),
        )
        .expect("the BC1 destination is created");

    reset_copy_trace_for_test();
    let ids = allocations(&[SOURCE, DESTINATION]);
    let error = transport
        .submit_v3(
            &copy_submission(
                1,
                SOURCE,
                DESTINATION,
                [RECAST_SOURCE_EDGE * 2, RECAST_SOURCE_EDGE * 2, 1],
            ),
            &ids,
        )
        .expect_err("a mis-shaped recast must refuse");
    assert!(
        error
            .to_string()
            .contains("does not cover one texel per block"),
        "{error}"
    );
    let paths = copy_path_totals();
    assert_eq!(paths.refused, 1, "the refusal must be counted");
    assert_eq!(paths.texel_recast, 0);
    assert!(
        paths
            .refusal_classes
            .iter()
            .any(|(class, count)| *class == "recast-extent" && *count == 1),
        "{paths:?}"
    );
    eprintln!(
        "c41copy verdict: case=mis-shaped-recast refused=true reason={error} paths={}",
        paths.summary()
    );
}

#[test]
fn bcn_recast_mip_tails_round_trip_exact_bytes() {
    let transport = open_transport();
    let compressed = DESTINATION;
    let output = DESTINATION + 1;
    for id in [SOURCE, output] {
        transport
            .register_registry_texture(id, texture_desc(TextureFormat::Rgba32Uint, 1))
            .unwrap();
    }
    let mut desc = texture_desc(TextureFormat::Bc7RgbaSrgb, 4);
    desc.mip_levels = 3;
    transport.register_registry_texture(compressed, desc).unwrap();

    let ids = allocations(&[SOURCE, compressed, output]);
    for mip in [1, 2] {
        let mut input = pattern(16);
        input[0] = mip as u8;
        transport
            .upload_registry_texture_region(
                SOURCE, registry_subresource(), &input, 16, [0; 3], [1; 3],
            )
            .unwrap();

        reset_copy_trace_for_test();
        let mut round_trip = copy_submission(u32::from(mip), SOURCE, compressed, [1; 3]);
        let CommandV3::CopyTextureRegion(forward) = &mut round_trip.commands[0] else {
            unreachable!();
        };
        forward.dst.mip_level = mip;
        let mut reverse = *forward;
        reverse.src = forward.dst;
        reverse.dst = wire_subresource(output);
        let edge = (4u32 >> mip).max(1);
        reverse.size = [edge, edge, 1];
        round_trip.commands.push(CommandV3::CopyTextureRegion(reverse));
        let (reply, _) = transport.submit_v3_with_stats(&round_trip, &ids).unwrap();
        assert_eq!(reply.status, ReplyStatus::Ok);
        let read = transport
            .read_registry_texture_region(output, registry_subresource(), [0; 3], [1; 3])
            .unwrap();
        assert_eq!(exact_rows(&read, 16, 1), input, "mip {mip}");
        let paths = copy_path_totals();
        assert_eq!(paths.texel_recast, 2);
        assert_eq!(paths.refused, 0);
        eprintln!("c43copy verdict: mip={mip} round_trip=exact");
    }
}
