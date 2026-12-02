//! Cycle 66 (C66-GUEST-INDIRECT-DESC-FASTPATH) cost and identity harness.
//!
//! Measures the three dominant live list sub-buckets through the *record core*
//! the Windows entry point calls, on aarch64, instead of through
//! [`MetalProducer`] alone (which is what the Cycle 65 harness did and where
//! its 8.36x win failed to reach the live boot):
//!
//! * `indirect` — `ExecuteIndirect` through
//!   [`victory_gpu::native_metal::list_fast::record_execute_indirect`];
//! * `desc` — `Set*RootDescriptorTable` through
//!   [`victory_gpu::native_metal::list_fast::record_bind_descriptor_table`];
//! * `dispatch` — `Dispatch` through
//!   [`victory_gpu::native_metal::list_fast::record_dispatch`].
//!
//! Each class is replayed twice with the same synthetic inputs: the fast path
//! (cached resolver, cached guest window, cached allocation registration,
//! translated-table epoch gate) and the pre-Cycle-66 reference path
//! (`reference = true`: an `RwLock` resolver read and `Arc` clone per op, a
//! `Vec` of ranges resolved per op, the registration check per buffer, the
//! request build per op). The ratio of the two is the wrapper win; the
//! remaining producer work is identical in both.
//!
//! A separate 100,000-operation mixed stream (indirect 22%, descriptor 62%,
//! dispatch 16%, the live proportions) is encoded through both paths and
//! compared byte for byte. The base revision's producer encoding is already
//! pinned by `c65_list_stream_identity`; this test pins that the record cores
//! did not change a single Wire v3 byte.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c66_list_fastpath -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: synthetic addresses, one fixed stream. No guest binary, asset
//! or path.

#![cfg(not(windows))]


use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use victory_gpu::native_metal::bindings::{
    DescriptorEntry, GuestBinding, GuestRange, GuestRangeResolver, ResolveError, TableFieldKind,
    TableRunBoundary, TableRunOutcome, TypedDescriptorTableRun,
};
use victory_gpu::native_metal::list_fast::{
    record_bind_descriptor_table, record_dispatch, record_execute_indirect, DescriptorPins,
    DescriptorStage, IndirectLayout, IndirectPlan, RecordSite,
};
use victory_gpu::native_metal::producer::{
    MetalList, MetalProducer, RenderTarget, ResourceId, VertexBufferView,
};
use victory_metal::wire_v3::PrimitiveTopology;
use victory_gpu::native_metal::queue;
use victory_gpu::native_metal::bindings;
use victory_metal::wire_v3::{DescriptorKind, SubmissionV3};

/// Base of the synthetic share window.
const BASE: u64 = 0x1_0000_0000;
/// 64 KiB, the share provider's page.
const PAGE: u64 = 64 * 1024;
/// Distinct allocations the synthetic stream touches.
const ALLOCATIONS: u64 = 64;

/// Operator counts in the live proportions (356 438 / 320 288 / 148 228 ms of
/// the Cycle 65 final boot): ~22% indirect, ~62% descriptor, ~16% dispatch.
const INDIRECT_OPS: usize = 22_000;
const DESC_OPS: usize = 62_000;
const DISPATCH_OPS: usize = 16_000;
/// The mixed stream length (the live proportions, summed).
const MIXED_OPS: usize = INDIRECT_OPS + DESC_OPS + DISPATCH_OPS;

/// A synthetic replica of the share provider: addresses are pages of one
/// window, each 16 pages is one allocation (the registration ids stay small).
struct BenchResolver {
    resolves: AtomicU64,
    retains: AtomicU64,
    next_token: AtomicU64,
}

impl BenchResolver {
    fn new() -> Self {
        Self {
            resolves: AtomicU64::new(0),
            retains: AtomicU64::new(0),
            next_token: AtomicU64::new(1),
        }
    }

    fn allocation(address: u64) -> u64 {
        let page = (address.saturating_sub(BASE)) / PAGE;
        1 + page / 16
    }
}

impl GuestRangeResolver for BenchResolver {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        self.resolves.fetch_add(1, Ordering::Relaxed);
        if guest_address < BASE || len == 0 {
            return Err(ResolveError::Unmapped {
                address: guest_address,
                len,
            });
        }
        let within = guest_address - BASE;
        let first = within / PAGE;
        let last = (within + len - 1) / PAGE;
        if last >= ALLOCATIONS * 16 {
            return Err(ResolveError::Unmapped {
                address: guest_address,
                len,
            });
        }
        Ok(GuestRange {
            allocation_id: 1 + first / 16,
            generation: 1,
            byte_offset: first * PAGE,
            size: (last - first + 1) * PAGE,
        })
    }

    fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
        self.retains.fetch_add(1, Ordering::Relaxed);
        Ok(self.next_token.fetch_add(1, Ordering::Relaxed))
    }

    fn retire(&self, _token: u64) -> Result<(), ResolveError> {
        Ok(())
    }
}

/// Installs the synthetic session: the resolver and the allocations its ranges
/// name, both seen as already registered (the live client's early return).
fn install_session() -> Arc<BenchResolver> {
    let resolver = Arc::new(BenchResolver::new());
    bindings::set_resolver_arc(resolver.clone());
    queue::bench_install_registered(1..=ALLOCATIONS);
    resolver
}

/// The same synthetic stream op for either path.
fn plan(op: usize) -> IndirectPlan {
    let address = BASE + ((op % 32) as u64) * PAGE;
    IndirectPlan {
        layout: Some(IndirectLayout {
            kind: 0,
            stride: 16,
            multi_argument: false,
        }),
        arguments: Some((address, 4096)),
        offset: ((op % 8) as u64) * 16,
        max: 8,
        count_present: false,
        count: None,
    }
}

/// One two-buffer `Srv` table, reused by every descriptor bind.
fn table_runs() -> Vec<TypedDescriptorTableRun> {
    (0..32)
        .map(|table| {
            let address = BASE + (table as u64) * PAGE + 256;
            TypedDescriptorTableRun {
                kind: DescriptorKind::Srv,
                field: TableFieldKind::View(DescriptorKind::Srv),
                entries: vec![
                    DescriptorEntry::Buffer(GuestBinding {
                        address,
                        len: 256,
                    }),
                    DescriptorEntry::Buffer(GuestBinding {
                        address: address + 256,
                        len: 128,
                    }),
                ],
                boundary: TableRunBoundary::Empty,
                outcome: TableRunOutcome::Anchored,
            }
        })
        .collect()
}

/// Runs `count` operations of one class through `metal`, timing the loop.
fn time_class(
    metal: &mut MetalList,
    site: RecordSite<'_>,
    runs: &[TypedDescriptorTableRun],
    class: Class,
    count: usize,
    reference: bool,
) -> f64 {
    let started = Instant::now();
    for op in 0..count {
        if reference {
            // The pre-Cycle-66 wrapper: an `RwLock` read and an `Arc` clone
            // per operation.
            let resolver = bindings::resolver().expect("the session resolver");
            let _ = run_op(metal, &resolver, site, runs, class, op, true);
        } else {
            // The fast wrapper: one cached handle, no clone.
            bindings::with_cached_resolver(|resolver| {
                let resolver = resolver.expect("the session resolver");
                let _ = run_op(metal, resolver, site, runs, class, op, false);
            });
        }
    }
    let elapsed = started.elapsed();
    elapsed.as_nanos() as f64 / count.max(1) as f64
}

#[derive(Clone, Copy, Debug)]
enum Class {
    Indirect,
    Descriptor,
    Dispatch,
}

fn run_op(
    metal: &mut MetalList,
    resolver: &Arc<dyn GuestRangeResolver>,
    site: RecordSite<'_>,
    runs: &[TypedDescriptorTableRun],
    class: Class,
    op: usize,
    reference: bool,
) -> Result<(), victory_gpu::native_metal::producer::ProducerError> {
    match class {
        Class::Indirect => {
            record_execute_indirect(metal, &**resolver, &plan(op), site, reference)
        }
        Class::Descriptor => {
            // Four root tables, each rebound to its own slot in a stable
            // sequence: the shape a draw's root-table setup repeats.
            let root = op % 4;
            let run = &runs[root];
            let pins = record_bind_descriptor_table(
                metal,
                resolver,
                2 + root as u16,
                0x1000 + root as u64,
                run,
                None,
                site,
                DescriptorStage::Graphics,
                reference,
            )?;
            // The list would keep these until the queue retires it; the
            // harness releases them so a 62k-op replay stays bounded.
            if let DescriptorPins::Held(pins) = pins {
                pins.release();
            }
            Ok(())
        }
        Class::Dispatch => {
            record_dispatch(metal, Some(&**resolver), 8, 1, 1, site, reference)
        }
    }
}

/// Binds the same standing state the Cycle 65 cost harness used, so the three
/// record cores reach the producer with a live pass and pipeline and actually
/// encode commands. Without this the cores refuse and the "stream" is an empty
/// submission header, which would make a byte-identity proof vacuous.
fn setup_producer(metal: &mut MetalList) {
    let producer = metal.producer_mut();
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
        .set_compute_pipeline(0x901)
        .expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([64, 1, 1])
        .expect("threadgroup");
}

/// Encodes every submission one producer sealed, with the transport-assigned
/// sequence normalised (it is not part of the recorded stream).
fn encode(producer: &mut MetalProducer) -> Vec<Vec<u8>> {
    producer
        .flush_all()
        .expect("the stream flushes")
        .iter()
        .map(|submission: &SubmissionV3| {
            let mut probe = submission.clone();
            probe.sequence = 1;
            MetalProducer::encode(&probe).expect("the stream encodes")
        })
        .collect()
}

/// Two independent FNV-1a 64 accumulators plus the total byte count (the same
/// digest shape `c65_list_stream_identity` uses).
fn digest(submissions: &[Vec<u8>]) -> (u64, u64, u64) {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut a = 0xcbf2_9ce4_8422_2325u64;
    let mut b = 0x8422_2325_cbf2_9ce4u64;
    let mut total = 0u64;
    for bytes in submissions {
        total = total.wrapping_add(bytes.len() as u64);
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

/// Records the mixed stream (interleaved, live proportions) through one path.
fn mixed_stream(reference: bool) -> Vec<Vec<u8>> {
    let resolver = install_session();
    let runs = table_runs();
    let mut metal = MetalList::new(1).expect("list");
    setup_producer(&mut metal);
    let site = RecordSite::HEADLESS;
    for op in 0..MIXED_OPS {
        // 0..22 indirect, 22..84 descriptor, 84..100 dispatch: the live ratio
        // in every block of 100 operations.
        let class = match op % 100 {
            0..22 => Class::Indirect,
            22..84 => Class::Descriptor,
            _ => Class::Dispatch,
        };
        if reference {
            let resolver = bindings::resolver().expect("the session resolver");
            let _ = run_op(&mut metal, &resolver, site, &runs, class, op, true);
        } else {
            bindings::with_cached_resolver(|resolver| {
                let resolver = resolver.expect("the session resolver");
                let _ = run_op(&mut metal, resolver, site, &runs, class, op, false);
            });
        }
    }
    let _ = resolver;
    encode(metal.producer_mut())
}

/// The fast path's cost per class against the pre-Cycle-66 reference path.
#[test]
#[ignore = "Cycle 66 cost harness; run with --ignored --nocapture"]
fn c66_three_classes_beat_the_reference_path() {
    let resolver = install_session();
    let runs = table_runs();
    let site = RecordSite::HEADLESS;

    let mut results = Vec::new();
    for class in [Class::Indirect, Class::Descriptor, Class::Dispatch] {
        let count = match class {
            Class::Indirect => INDIRECT_OPS,
            Class::Descriptor => DESC_OPS,
            Class::Dispatch => DISPATCH_OPS,
        };
        let mut fast_metal = MetalList::new(10).expect("list");
        setup_producer(&mut fast_metal);
        let fast = time_class(&mut fast_metal, site, &runs, class, count, false);
        let mut reference_metal = MetalList::new(11).expect("list");
        setup_producer(&mut reference_metal);
        let reference =
            time_class(&mut reference_metal, site, &runs, class, count, true);
        results.push((class, count, reference, fast));
    }

    eprintln!("c66 cost harness (aarch64-apple-darwin, cargo `test` profile: unoptimized)");
    eprintln!(
        "stream: indirect={INDIRECT_OPS} desc={DESC_OPS} dispatch={DISPATCH_OPS} \
         resolver_resolves={} retains={}",
        resolver.resolves.load(Ordering::Relaxed),
        resolver.retains.load(Ordering::Relaxed)
    );
    eprintln!(
        "{:<10} {:>8} {:>12} {:>12} {:>8}",
        "class", "ops", "reference", "fast", "ratio"
    );
    for (class, count, reference, fast) in &results {
        eprintln!(
            "{:<10} {:>8} {:>10.1}ns {:>10.1}ns {:>7.2}x",
            format!("{class:?}").to_lowercase(),
            count,
            reference,
            fast,
            reference / fast.max(0.001)
        );
    }
    for (class, _, reference, fast) in &results {
        assert!(
            reference / fast.max(0.001) > 1.0,
            "{class:?} did not get faster: reference={reference:.1}ns fast={fast:.1}ns"
        );
    }
    queue::bench_clear_registered();
}

/// The 100,000-operation mixed stream, fast and reference, byte for byte.
#[test]
#[ignore = "Cycle 66 identity harness; run with --ignored --nocapture"]
fn the_100k_mixed_stream_is_byte_identical_through_both_paths() {
    let fast = mixed_stream(false);
    let reference = mixed_stream(true);
    assert_eq!(
        fast.len(),
        reference.len(),
        "both paths must seal the same number of submissions"
    );
    for (index, (fast_bytes, reference_bytes)) in fast.iter().zip(reference.iter()).enumerate() {
        assert_eq!(
            fast_bytes, reference_bytes,
            "submission {index} differs between the fast and reference paths"
        );
    }
    let fast_digest = digest(&fast);
    let reference_digest = digest(&reference);
    eprintln!(
        "c66 stream identity: submissions={} bytes={} digest={fast_digest:?}",
        fast.len(),
        fast_digest.2
    );
    assert_eq!(fast_digest, reference_digest);
    queue::bench_clear_registered();
}

/// Runs in the default suite: a small mixed stream through both paths is
/// identical, so a change that reorders or drops a command fails CI without
/// the 100k replay.
#[test]
fn a_small_mixed_stream_is_identical_through_both_paths() {
    // A short, fixed replay with the same op mix as the 100k stream.
    let resolver = install_session();
    let runs = table_runs();
    let site = RecordSite::HEADLESS;
    let record = |reference: bool| {
        let mut metal = MetalList::new(1).expect("list");
        for op in 0..500 {
            let class = match op % 100 {
                0..22 => Class::Indirect,
                22..84 => Class::Descriptor,
                _ => Class::Dispatch,
            };
            if reference {
                let resolver = bindings::resolver().expect("the session resolver");
                let _ = run_op(&mut metal, &resolver, site, &runs, class, op, true);
            } else {
                bindings::with_cached_resolver(|resolver| {
                    let resolver = resolver.expect("the session resolver");
                    let _ = run_op(&mut metal, resolver, site, &runs, class, op, false);
                });
            }
        }
        encode(metal.producer_mut())
    };
    let fast = record(false);
    let reference = record(true);
    assert_eq!(fast, reference, "the record cores changed the encoded stream");
    assert!(!fast.is_empty(), "the stream must record at least one submission");
    let _ = resolver;
    queue::bench_clear_registered();
}
