//! Cycle 74: the guest half of the world-load upload and readback traffic.
//!
//! The Cycle 73 armed boot still dropped world-load copies for three measured
//! reasons: committed staging bytes with no host-visible share backing, a
//! texture-to-buffer readback with no Wire v3 command, and a source box the
//! guest checked against the wrong extent. This file proves the guest-side
//! planning that replaces them:
//!
//! * opcode 56 (texture -> buffer readback) round-trips through the wire
//!   encoder/decoder and the producer names exactly its fields;
//! * a readback whose destination range is too short, or whose pitch is
//!   misaligned for its format, is refused before any command exists;
//! * a boxed texture copy reads the box's own left/top/front, so a valid box
//!   copied to a nonzero destination is not reported as a source overflow;
//! * the upload fallback copies exactly `needed` footprint bytes, never a byte
//!   more and never a zero-filled row.
//!
//! Nothing here runs a title or a GPU. The companion hardware proof is
//! `crates/victory-metal/tests/c74_copy_roundtrip_gpu.rs`.

#![cfg(any(target_os = "macos", windows))]

use victory_gpu::native_metal::copy::{
    plan_texture_readback, plan_texture_region_box, stage_upload_ring, upload_ring_len_fields,
};
use victory_gpu::native_metal::producer::MetalProducer;
use victory_metal::wire_v3::{
    decode_submission_v3, encode_submission_v3, CommandV3, CopyTextureToBuffer, SubmissionV3,
    OP_COPY_TEXTURE_TO_BUFFER,
};

const LIST_ID: u64 = 0xC74;
const LIST_GENERATION: u32 = 1;
/// DXGI_FORMAT_R16_UINT: a two-byte element.
const R16_UINT: u32 = 57;
/// DXGI_FORMAT_B8G8R8A8_UNORM: a four-byte element.
const BGRA8_UNORM: u32 = 87;

fn producer() -> MetalProducer {
    MetalProducer::new(LIST_ID, LIST_GENERATION).expect("a nonzero list identity is a producer")
}

fn readback() -> CopyTextureToBuffer {
    CopyTextureToBuffer {
        source_allocation_id: 0xC74_0001,
        source_generation: 1,
        destination_allocation_id: 0xC74_0002,
        destination_generation: 1,
        offset: 0x40,
        bytes_per_row: 16,
        bytes_per_image: 0,
        extent: [4, 2, 1],
        mip_level: 1,
        slice: 2,
        origin: [1, 0, 0],
    }
}

#[test]
fn opcode_56_round_trips_byte_for_byte() {
    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![CommandV3::CopyTextureToBuffer(readback())],
    };
    let frame = encode_submission_v3(&submission).expect("a legal readback encodes");
    let decoded = decode_submission_v3(&frame).expect("the readback frame decodes");
    assert_eq!(decoded, submission);
    assert_eq!(decoded.commands[0].opcode(), OP_COPY_TEXTURE_TO_BUFFER);
    assert_eq!(OP_COPY_TEXTURE_TO_BUFFER, 56);
}

#[test]
fn a_frame_without_opcode_56_decodes_as_before() {
    // The additive promise: an empty frame decodes to no commands and never
    // admits an unknown opcode.
    let submission = SubmissionV3 {
        sequence: 2,
        list: None,
        commands: Vec::new(),
    };
    let frame = encode_submission_v3(&submission).expect("an empty frame encodes");
    assert_eq!(
        decode_submission_v3(&frame).expect("an empty frame decodes"),
        submission
    );
}

#[test]
fn the_producer_records_one_readback_with_the_planned_fields() {
    let mut producer = producer();
    producer
        .copy_texture_to_buffer(
            victory_metal::wire_v3::TextureSubresource {
                allocation_id: 0xC74_0001,
                generation: 1,
                mip_level: 1,
                slice: 2,
            },
            victory_gpu::native_metal::producer::ResourceId::new(0xC74_0002, 1)
                .expect("a nonzero destination"),
            0x40,
            16,
            0,
            [4, 2, 1],
            [1, 0, 0],
        )
        .expect("a legal readback records");
    let submission = producer.flush().expect("the readback flushes");
    assert_eq!(submission.commands.len(), 1);
    match &submission.commands[0] {
        CommandV3::CopyTextureToBuffer(copy) => {
            assert_eq!(copy.source_allocation_id, 0xC74_0001);
            assert_eq!(copy.destination_allocation_id, 0xC74_0002);
            assert_eq!(copy.offset, 0x40);
            assert_eq!(copy.bytes_per_row, 16);
            assert_eq!(copy.extent, [4, 2, 1]);
            assert_eq!(copy.mip_level, 1);
            assert_eq!(copy.slice, 2);
            assert_eq!(copy.origin, [1, 0, 0]);
        }
        other => panic!("expected one CopyTextureToBuffer, got {other:?}"),
    }
}

#[test]
fn a_readback_into_a_short_destination_is_refused() {
    // One 8-byte row at pitch 16 plus the last row's 8 bytes is 24 bytes of
    // footprint; a 23-byte destination cannot hold it.
    assert_eq!(
        plan_texture_readback([4, 2, 1], R16_UINT, R16_UINT, 4, 2, 16, 0, 23, [0, 0, 0], None)
            .expect_err("a short destination is not a readback"),
        "CopyTextureRegion: the readback footprint is outside its buffer"
    );
    let plan =
        plan_texture_readback([4, 2, 1], R16_UINT, R16_UINT, 4, 2, 16, 0, 24, [0, 0, 0], None)
            .expect("exactly enough bytes is a legal readback");
    assert_eq!(plan.needed, 24);
    assert_eq!(plan.bytes_per_row, 16);
}

#[test]
fn a_readback_with_a_misaligned_pitch_is_refused() {
    // An R16 row pitch must be a multiple of the two-byte texel.
    assert_eq!(
        plan_texture_readback([4, 2, 1], R16_UINT, R16_UINT, 4, 2, 17, 0, 64, [0, 0, 0], None)
            .expect_err("an odd R16 pitch splits a texel"),
        "CopyTextureRegion: the readback row pitch is misaligned for its format"
    );
}

#[test]
fn a_boxed_copy_reads_the_box_origin_and_checks_its_own_right_edge() {
    // The pre-Cycle-74 guest used the destination offset as the source origin
    // and compared `dest.x + size` with the source extent. A valid box copied
    // to a nonzero destination must be accepted, with the box's own origin.
    let plan = plan_texture_region_box(
        [8, 4, 1],
        [8, 4, 1],
        [4, 0, 0],
        Some([1, 1, 0, 5, 4, 1]),
        false,
    )
    .expect("a valid box copied to X=4");
    assert_eq!(plan.source_origin, [1, 1, 0]);
    assert_eq!(plan.destination_origin, [4, 0, 0]);
    assert_eq!(plan.size, [4, 3, 1]);

    assert_eq!(
        plan_texture_region_box(
            [8, 4, 1],
            [8, 4, 1],
            [0, 0, 0],
            Some([0, 0, 0, 9, 4, 1]),
            false
        )
        .expect_err("the box's right edge leaves the source"),
        "CopyTextureRegion: source box outside its subresource"
    );
}

#[test]
fn the_upload_fallback_copies_exactly_needed_bytes() {
    let needed = upload_ring_len_fields(R16_UINT, 4, 2, 1, 16)
        .expect("the footprint's exact bytes");
    // One 16-byte pitched row plus the final row's 8 bytes, not 32.
    assert_eq!(needed, 24);
    let source: Vec<u8> = (0..96).map(|byte| (byte as u8) ^ 0xA5).collect();
    let mut ring = [0u8; 24];
    stage_upload_ring(&mut ring, &source).expect("a source longer than the ring");
    assert_eq!(ring.as_slice(), &source[..needed]);
    assert!(
        stage_upload_ring(&mut ring, &source[..needed - 1]).is_err(),
        "a short source must not leave a partly-filled ring"
    );

    // A foreign format with a four-byte element still measures its own rows.
    let wide = upload_ring_len_fields(BGRA8_UNORM, 4, 2, 1, 32).expect("BGRA8 footprint bytes");
    assert_eq!(wide, 32 + 16);
}
