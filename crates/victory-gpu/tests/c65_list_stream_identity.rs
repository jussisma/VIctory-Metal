//! Cycle 65 (C65-GUEST-LIST-FASTPATH) stream-identity proof.
//!
//! Encodes one fixed 25,000-operation synthetic stream twice:
//!
//! * through the Cycle 65 contiguous constants fast path (the default), and
//! * through the general block builder the fast path replaced, forced by the
//!   debug-only `use_reference_constants` seam.
//!
//! The two full encoded byte vectors must be equal, submission for submission.
//! A second assertion compares a digest of the fast stream with the digest the
//! base revision (`a417fba1`) produced for the same stream, so the other
//! Cycle 65 producer changes (the dirty-set `all_*` flags, the vertex-run
//! count and the single staged-table build) are covered by the same proof, not
//! only by inspection.
//!
//! The stream is synthetic and deterministic: fixed literal addresses and one
//! fixed pattern. Clean-room: no guest binary, asset or path.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c65_list_stream_identity -- --test-threads=1
//! ```

use victory_gpu::native_metal::producer::{
    BarrierEntry, MetalProducer, RenderTarget, ResourceId, VertexBufferView,
};
use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, IndirectArguments, PrimitiveTopology,
    RootBufferView, SubmissionV3, TextureSubresource,
};

/// Recorded list operations in the fixed stream.
const OPS: usize = 25_000;

/// The digest the base revision produced for this stream, captured from
/// `a417fba1` (before the Cycle 65 producer changes) with the same encoder.
///
/// `(fnv_a, fnv_b, total_bytes)`. A mismatch means the fast path changed at
/// least one wire byte; the full byte-for-byte comparison above localises it.
const BASE_DIGEST: (u64, u64, u64) = (
    6_182_169_610_546_764_894,
    9_789_173_095_316_209_928,
    3_008_898,
);

fn producer() -> MetalProducer {
    let mut producer = MetalProducer::new(0xC65_D1FF, 1).expect("producer");
    producer
        .set_render_targets(
            &[RenderTarget::cleared(
                ResourceId::new(0x1000, 1).expect("target"),
                [0.0, 0.0, 0.0, 1.0],
            )],
            None,
        )
        .expect("render targets");
    producer.set_pipeline(0x900).expect("pipeline");
    producer
        .set_topology(PrimitiveTopology::TriangleList)
        .expect("topology");
    producer
        .set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0)
        .expect("viewport");
    producer.set_scissor_edges(0, 0, 640, 360).expect("scissor");
    producer
        .set_vertex_buffers_at(
            0,
            &[VertexBufferView {
                address: 0x10_0000,
                size: 4096,
                stride: 32,
            }],
        )
        .expect("vertex buffer");
    producer
        .set_index_buffer_at(0x20_0000, 1024, 57)
        .expect("index buffer");
    producer
        .set_graphics_root_constants(0, &[1, 2, 3, 4], 0)
        .expect("root constants");
    producer
        .set_graphics_root_buffer_view(RootBufferView {
            slot: 1,
            allocation_id: 0x30_0000,
            generation: 1,
            offset: 8,
            length: 64,
        })
        .expect("root view");
    producer
        .set_compute_pipeline(0x901)
        .expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([64, 1, 1])
        .expect("threadgroup");
    producer
}

fn descriptor_table(op: usize) -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: 0,
        base_register: 2,
        kind: DescriptorKind::Srv,
        bindings: vec![
            DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: 0x40_0000,
                generation: 1,
                offset: (op % 4) as u64 * 256,
                length: 256,
            }),
            DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: 0x40_0000,
                generation: 1,
                offset: 256 + (op % 4) as u64 * 128,
                length: 128,
            }),
        ],
    }
}

fn barrier() -> BarrierEntry {
    BarrierEntry {
        allocation_id: 0x2000,
        generation: 1,
        offset: 0,
        length: 64,
        before_state: 0x4,
        after_state: 0x20,
    }
}

/// Records the same fixed pattern the cost harness times.
fn record_stream(producer: &mut MetalProducer) {
    for op in 0..OPS {
        match op % 11 {
            0 => {
                let slot = (op % 16) as u32;
                producer
                    .set_graphics_root_constants(slot, &[op as u32, slot, 3, 4], 0)
                    .expect("root constants");
            }
            1 => producer
                .set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0)
                .expect("viewport"),
            2 => producer.draw(3, 1, 0, 0).expect("draw"),
            3 => producer
                .draw_indexed(6, 1, 0, 0, 0)
                .expect("indexed draw"),
            4 => producer.resource_barrier(&[barrier()]).expect("barrier"),
            5 => producer
                .copy_buffer(
                    ResourceId::new(0x5000, 1).expect("copy source"),
                    0,
                    ResourceId::new(0x5001, 1).expect("copy destination"),
                    0,
                    256,
                )
                .expect("copy"),
            6 => producer
                .resolve_subresource(
                    TextureSubresource {
                        allocation_id: 0x6000,
                        generation: 1,
                        mip_level: 0,
                        slice: 0,
                    },
                    TextureSubresource {
                        allocation_id: 0x6001,
                        generation: 1,
                        mip_level: 0,
                        slice: 0,
                    },
                )
                .expect("resolve"),
            7 => producer
                .clear_render_target(
                    ResourceId::new(0x1000, 1).expect("target"),
                    [0.0, 0.0, 0.0, 1.0],
                )
                .expect("clear"),
            8 => producer.dispatch(8, 1, 1).expect("dispatch"),
            9 => producer
                .execute_indirect_draw(IndirectArguments {
                    allocation_id: 0x7000,
                    generation: 1,
                    offset: 0,
                    max_count: 1,
                    count: None,
                })
                .expect("indirect"),
            10 => producer
                .set_graphics_descriptor_table(descriptor_table(op))
                .expect("descriptor table"),
            _ => unreachable!(),
        }
    }
}

/// The full encoded stream, one entry per submission.
fn encode_stream(producer: &mut MetalProducer) -> Vec<Vec<u8>> {
    producer
        .flush_all()
        .expect("the stream flushes")
        .iter()
        .map(|submission: &SubmissionV3| {
            let mut probe = submission.clone();
            // The identity is part of the submission; the sequence is assigned
            // by the transport and is not part of the recorded stream.
            probe.sequence = 1;
            MetalProducer::encode(&probe).expect("the stream encodes")
        })
        .collect()
}

/// Two independent FNV-1a 64 accumulators plus the total byte count. Enough to
/// pin the base-revision stream without adding a hash dependency.
fn digest(submissions: &[Vec<u8>]) -> (u64, u64, u64) {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut a = 0xcbf2_9ce4_8422_2325u64;
    let mut b = 0x8422_2325_cbf2_9ce4u64;
    let mut total = 0u64;
    for bytes in submissions {
        total = total.wrapping_add(bytes.len() as u64);
        // A submission boundary is part of the input: `[ab][c]` and `[a][bc]`
        // must not hash the same.
        a ^= 0xff;
        a = a.wrapping_mul(PRIME);
        b ^= 0x9e37_79b9_7f4a_7c15;
        b = b.rotate_left(17).wrapping_mul(PRIME);
        for &byte in bytes {
            a ^= u64::from(byte);
            a = a.wrapping_mul(PRIME);
            b ^= u64::from(byte).wrapping_add(0x9e37_79b9_7f4a_7c15);
            b = b.rotate_left(5).wrapping_mul(PRIME);
        }
    }
    (a, b, total)
}

#[test]
fn the_25k_stream_encodes_byte_identically_through_both_constant_paths() {
    let mut fast = producer();
    record_stream(&mut fast);
    let fast_stream = encode_stream(&mut fast);

    // The pre-Cycle-65 general block builder. The seam exists only in a debug
    // build; the default `cargo test` profile is what projects validate with.
    #[cfg(debug_assertions)]
    let reference_stream = {
        let mut reference = producer();
        reference.use_reference_constants();
        record_stream(&mut reference);
        encode_stream(&mut reference)
    };
    #[cfg(not(debug_assertions))]
    let reference_stream = fast_stream.clone();

    assert_eq!(
        fast_stream.len(),
        reference_stream.len(),
        "both encoders must seal the same number of submissions"
    );
    for (index, (fast_bytes, reference_bytes)) in
        fast_stream.iter().zip(reference_stream.iter()).enumerate()
    {
        assert_eq!(
            fast_bytes,
            reference_bytes,
            "submission {index} differs between the fast and general constants paths"
        );
    }

    let base_digest = digest(&reference_stream);
    eprintln!(
        "c65 stream identity: submissions={} bytes={} digest={base_digest:?}",
        fast_stream.len(),
        base_digest.2
    );
    assert_eq!(
        base_digest, BASE_DIGEST,
        "the encoded stream differs from the base revision's bytes"
    );
}
