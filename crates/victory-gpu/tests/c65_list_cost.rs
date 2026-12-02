//! Cycle 65 (C65-GUEST-LIST-FASTPATH) deterministic cost harness.
//!
//! Replays a fixed 25,000-operation synthetic stream through the encode path the
//! native backend's command-list entry points drive on aarch64: the
//! [`MetalProducer`] state binds, draws, dispatches, barriers, copies, resolves,
//! clears and indirect work one recorded D3D12 command does.
//!
//! It reports the wall time of the whole stream (ns/op) and a per-class table
//! (count, ns/op, total), so a change can be attributed to one class instead of
//! a single aggregate number. The stream is synthetic and deterministic: one
//! fixed pattern over fixed literal arguments. Nothing here is a golden
//! fixture; the byte-identity proof lives in `c65_list_stream_identity`.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c65_list_cost -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: synthetic addresses, one fixed stream. No guest binary, asset
//! or path.

use std::time::{Duration, Instant};

use victory_gpu::native_metal::producer::{
    BarrierEntry, MetalProducer, RenderTarget, ResourceId, VertexBufferView,
};
use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, IndirectArguments, PrimitiveTopology,
    RootBufferView, TextureSubresource,
};

/// Recorded list operations in the fixed stream.
const OPS: usize = 25_000;

/// One class of recorded operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    StateBind,
    RootBind,
    DescriptorBind,
    Draw,
    DrawIndexed,
    Dispatch,
    Barrier,
    Copy,
    Resolve,
    Clear,
    Indirect,
}

impl Class {
    const ALL: [Class; 11] = [
        Class::StateBind,
        Class::RootBind,
        Class::DescriptorBind,
        Class::Draw,
        Class::DrawIndexed,
        Class::Dispatch,
        Class::Barrier,
        Class::Copy,
        Class::Resolve,
        Class::Clear,
        Class::Indirect,
    ];

    fn name(self) -> &'static str {
        match self {
            Class::StateBind => "state_bind",
            Class::RootBind => "root_bind",
            Class::DescriptorBind => "desc_bind",
            Class::Draw => "draw",
            Class::DrawIndexed => "draw_indexed",
            Class::Dispatch => "dispatch",
            Class::Barrier => "barrier",
            Class::Copy => "copy",
            Class::Resolve => "resolve",
            Class::Clear => "clear",
            Class::Indirect => "indirect",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The fixed pattern: one of each class in a stable order.
const PATTERN: [Class; 11] = [
    Class::RootBind,
    Class::StateBind,
    Class::Draw,
    Class::DrawIndexed,
    Class::Barrier,
    Class::Copy,
    Class::Resolve,
    Class::Clear,
    Class::Dispatch,
    Class::Indirect,
    Class::DescriptorBind,
];

fn producer() -> MetalProducer {
    let mut producer = MetalProducer::new(0xC65_0001, 1).expect("producer");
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

/// A result tally for one class.
#[derive(Default)]
struct Tally {
    nanos: u128,
    count: u64,
    refused: u64,
}

#[test]
#[ignore = "Cycle 65 cost harness; run with --ignored --nocapture"]
fn c65_guest_list_cost_by_class() {
    // `C65_REPEAT` replays the same fixed stream N times for profiling (a
    // `sample` capture needs more than one 150 ms pass); it does not change
    // what one pass measures.
    let repeat = std::env::var("C65_REPEAT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|repeat| *repeat > 0)
        .unwrap_or(1);
    let mut producer = producer();
    let mut talis: Vec<Tally> = (0..Class::ALL.len()).map(|_| Tally::default()).collect();

    let stream_started = Instant::now();
    for _repeat_index in 0..repeat {
    for op in 0..OPS {
        let class = PATTERN[op % PATTERN.len()];
        let started = Instant::now();
        let result = match class {
            Class::StateBind => producer.set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0),
            Class::RootBind => {
                let slot = (op % 16) as u32;
                producer.set_graphics_root_constants(slot, &[op as u32, slot, 3, 4], 0)
            }
            Class::DescriptorBind => producer.set_graphics_descriptor_table(descriptor_table(op)),
            Class::Draw => producer.draw(3, 1, 0, 0),
            Class::DrawIndexed => producer.draw_indexed(6, 1, 0, 0, 0),
            Class::Dispatch => producer.dispatch(8, 1, 1),
            Class::Barrier => producer.resource_barrier(&[barrier()]),
            Class::Copy => producer.copy_buffer(
                ResourceId::new(0x5000, 1).expect("copy source"),
                0,
                ResourceId::new(0x5001, 1).expect("copy destination"),
                0,
                256,
            ),
            Class::Resolve => producer.resolve_subresource(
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
            ),
            Class::Clear => producer.clear_render_target(
                ResourceId::new(0x1000, 1).expect("target"),
                [0.0, 0.0, 0.0, 1.0],
            ),
            Class::Indirect => producer.execute_indirect_draw(IndirectArguments {
                allocation_id: 0x7000,
                generation: 1,
                offset: 0,
                max_count: 1,
                count: None,
            }),
        };
        let elapsed = started.elapsed();
        let tally = &mut talis[class.index()];
        tally.nanos += elapsed.as_nanos();
        tally.count += 1;
        if result.is_err() {
            tally.refused += 1;
        }
    }
    }
    let stream_elapsed = stream_started.elapsed();

    let stream_ops = OPS * repeat;
    eprintln!("c65 cost harness (aarch64-apple-darwin, cargo `test` profile: unoptimized)");
    eprintln!("stream: ops={stream_ops} pattern={} classes={}", PATTERN.len(), Class::ALL.len());
    eprintln!(
        "total      ns/op={:.1}  total_ms={:.3}",
        ns_per_op(stream_elapsed, stream_ops),
        millis(stream_elapsed)
    );
    eprintln!("{:<14} {:>8} {:>10} {:>10} {:>8}", "class", "count", "ns/op", "total_ms", "refused");
    let mut ranked: Vec<(Class, f64, u128)> = Vec::new();
    for class in Class::ALL {
        let tally = &talis[class.index()];
        let elapsed = Duration::from_nanos(tally.nanos.min(u128::from(u64::MAX)) as u64);
        let per_op = ns_per_op(elapsed, tally.count as usize);
        ranked.push((class, per_op, tally.nanos));
        eprintln!(
            "{:<14} {:>8} {:>10.1} {:>10.3} {:>8}",
            class.name(),
            tally.count,
            per_op,
            tally.nanos as f64 / 1e6,
            tally.refused
        );
    }
    ranked.sort_by(|left, right| right.2.cmp(&left.2));
    eprintln!(
        "ranking: {}",
        ranked
            .iter()
            .map(|(class, per_op, _)| format!("{}={per_op:.0}", class.name()))
            .collect::<Vec<_>>()
            .join(" ")
    );

    let counted: u64 = talis.iter().map(|tally| tally.count).sum();
    assert_eq!(counted, stream_ops as u64, "the stream must issue exactly ops operations");
    assert!(
        talis.iter().all(|tally| tally.refused == 0),
        "every synthetic operation must be admitted: {}",
        talis
            .iter()
            .enumerate()
            .filter(|(_, tally)| tally.refused > 0)
            .map(|(index, tally)| format!("{}={}", Class::ALL[index].name(), tally.refused))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

fn millis(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1e3
}

fn ns_per_op(elapsed: Duration, ops: usize) -> f64 {
    elapsed.as_nanos() as f64 / ops.max(1) as f64
}
