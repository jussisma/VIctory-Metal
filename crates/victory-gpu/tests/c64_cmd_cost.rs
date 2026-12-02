//! Cycle 64 (C64-GUEST-CMD-COST) deterministic cost harness.
//!
//! Replays a fixed synthetic command stream through the cross-platform guest
//! path the native backend actually executes on aarch64:
//!
//! * list operations — [`MetalProducer`] state binds and draws, the encode
//!   work one recorded D3D12 command does;
//! * descriptor binds — [`table_cache::TableCache::bind`], the Cycle 47 cache
//!   every `Set*RootDescriptorTable` goes through;
//! * descriptor resolves — [`bindings::descriptor_table_typed`] through a
//!   synthetic seam that models the share provider's resolve/retain pair.
//!
//! It reports ns/op per bucket for two regimes of the *same* stream:
//!
//! * `before` — the live path never drains a list's retained words, so every
//!   admitted cache entry keeps its lease for the session, the cache fills to
//!   [`table_cache::MAX_CACHE_ENTRIES`] and every later bind re-resolves
//!   through the seam (the phase-1 boot's `hits=6516 misses=118784
//!   not_admitted=116732`);
//! * `after` — a list's retained words are drained once its work has run
//!   (`split_retained` + `retire`), exactly what `list::retire_list_pins` now
//!   does at `Reset`, so leases release and hot tables stay cached.
//!
//! The harness measures; it does not decide the fix. Nothing here is a golden
//! fixture: the differential and pixel proofs live in `c64_cmd_cost`'s sibling
//! `c64_cmd_cost_gpu` and in the producer differential test.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!   --test c64_cmd_cost -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: synthetic addresses, one fixed stream. No guest binary, asset
//! or path.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use victory_gpu::native_metal::bindings::{
    DescriptorEntry, GuestBinding, GuestRange, GuestRangeResolver, ResolveError, PAGE,
};
use victory_gpu::native_metal::producer::{
    BarrierEntry, DepthTarget, MetalProducer, RenderTarget, ResourceId, VertexBufferView,
};
use victory_gpu::native_metal::table_cache::{self, TableCache};
use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, PrimitiveTopology, RootBufferView,
    SubmissionV3,
};

/// Base of the synthetic share window every synthetic buffer lives in.
const BASE: u64 = 0x1_0000_0000;
/// Pages the synthetic window spans.
const PAGES: u64 = 1 << 20;
/// Descriptors in one synthetic table.
///
/// Two entries keep one fully-filled cache (2,048 tables) inside the cache's
/// `MAX_PINNED_RANGES` (4,096) bound, which is the condition the phase-1 boot
/// reported (`entries=2048 pinned=1847`): the entry bound is what fills, not
/// the pin bound.
const ENTRY_COUNT: usize = 2;
/// Distinct one-shot tables that fill a cache to its bound.
const FILL_TABLES: usize = table_cache::MAX_CACHE_ENTRIES;
/// Hot tables re-bound every frame. Their handles sit above the fill's, so a
/// fill never pre-admits one.
const HOT_TABLES: usize = 96;
/// First hot-table handle; above every fill-table handle.
const HOT_HANDLE_BASE: u64 = 10_000;
/// Frames replayed after the fill.
const FRAMES: usize = 60;
/// Recorded list operations the producer bucket times.
const LIST_OPS: usize = 20_000;

fn entries_for(handle: u64) -> Vec<DescriptorEntry> {
    (0..ENTRY_COUNT)
        .map(|index| {
            let address = BASE + ((handle * ENTRY_COUNT as u64 + index as u64) * PAGE);
            DescriptorEntry::Buffer(GuestBinding {
                address,
                len: 256,
            })
        })
        .collect()
}

/// A synthetic replica of the share provider's seam: `resolve` parks a lease
/// in `pending`, `retain` pops it and issues a token into a registry, and
/// `retire` removes the token.
struct SyntheticSeam {
    pending: Mutex<HashMap<GuestRange, u64>>,
    registry: Mutex<Vec<u64>>,
    next_token: AtomicU64,
    resolves: AtomicU64,
    retains: AtomicU64,
    retires: AtomicU64,
}

impl SyntheticSeam {
    fn new() -> Self {
        Self {
            pending: Mutex::new(HashMap::new()),
            registry: Mutex::new(Vec::new()),
            next_token: AtomicU64::new(1),
            resolves: AtomicU64::new(0),
            retains: AtomicU64::new(0),
            retires: AtomicU64::new(0),
        }
    }

    fn counts(&self) -> (u64, u64, u64) {
        (
            self.resolves.load(Ordering::Relaxed),
            self.retains.load(Ordering::Relaxed),
            self.retires.load(Ordering::Relaxed),
        )
    }

    fn retire_all(&self, tokens: Vec<u64>) {
        for token in tokens {
            let _ = self.retire(token);
        }
    }
}

impl GuestRangeResolver for SyntheticSeam {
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
        if last >= PAGES {
            return Err(ResolveError::Unmapped {
                address: guest_address,
                len,
            });
        }
        let range = GuestRange {
            allocation_id: 1,
            generation: 1,
            byte_offset: first * PAGE,
            size: (last - first + 1) * PAGE,
        };
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(range, token);
        Ok(range)
    }

    fn retain(&self, range: &GuestRange) -> Result<u64, ResolveError> {
        self.retains.fetch_add(1, Ordering::Relaxed);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let token = pending.remove(range).ok_or(ResolveError::Retain(
            "the range was not resolved by this process",
        ))?;
        self.registry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(token);
        Ok(token)
    }

    fn retire(&self, token: u64) -> Result<(), ResolveError> {
        self.retires.fetch_add(1, Ordering::Relaxed);
        let mut registry = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        match registry.iter().position(|known| *known == token) {
            Some(index) => {
                registry.swap_remove(index);
                Ok(())
            }
            None => Err(ResolveError::Retire("the token is not live")),
        }
    }
}

/// One regime's result for the steady replay.
#[derive(Default)]
struct Replay {
    frame: Vec<Duration>,
    hits: u64,
    misses: u64,
    not_admitted: u64,
    evictions: u64,
    seam_resolves: u64,
    seam_retains: u64,
}

fn stats_before_after(cache: &TableCache) -> (u64, u64, u64, u64) {
    let stats = cache.stats();
    (
        stats.hits,
        stats.misses,
        stats.not_admitted,
        stats.evictions,
    )
}

/// Replays the stream with one retention regime.
///
/// `release` is the fix under test: drain each list's retained words at its
/// end (the `Reset` boundary) instead of keeping them for the session.
fn replay(release: bool) -> Replay {
    let cache = TableCache::new();
    let seam = Arc::new(SyntheticSeam::new());
    let resolver: Arc<dyn GuestRangeResolver> = seam.clone();
    let mut out = Replay::default();

    // Fill the cache with one-shot tables, as a loading phase does. In the
    // leak regime their leases stay live for the whole replay.
    let mut retained: Vec<u64> = Vec::new();
    for table in 0..FILL_TABLES {
        let entries = entries_for(table as u64);
        let binding = cache
            .bind(&resolver, table as u64 + 1, 1, 1, DescriptorKind::Srv, &entries, None)
            .expect("a synthetic table resolves");
        let (_, pins) = binding.into_parts();
        retained.extend(pins.into_retained());
    }
    if release {
        seam.retire_all(cache.split_retained(std::mem::take(&mut retained)));
    }

    for _ in 0..FRAMES {
        let started = Instant::now();
        for table in 0..HOT_TABLES {
            let handle = HOT_HANDLE_BASE + table as u64;
            let entries = entries_for(handle);
            let binding = cache
                .bind(&resolver, handle, 1, 1, DescriptorKind::Srv, &entries, None)
                .expect("a hot table binds");
            let (_, pins) = binding.into_parts();
            retained.extend(pins.into_retained());
        }
        if release {
            seam.retire_all(cache.split_retained(std::mem::take(&mut retained)));
        }
        out.frame.push(started.elapsed());
    }

    let (hits, misses, not_admitted, evictions) = stats_before_after(&cache);
    let (resolves, retains, _) = seam.counts();
    out.hits = hits;
    out.misses = misses;
    out.not_admitted = not_admitted;
    out.evictions = evictions;
    out.seam_resolves = resolves;
    out.seam_retains = retains;
    out
}

fn total(durations: &[Duration]) -> Duration {
    durations.iter().copied().sum()
}

fn ns_per_op(elapsed: Duration, ops: usize) -> f64 {
    elapsed.as_nanos() as f64 / ops.max(1) as f64
}

/// A producer ready to record one full graphics command, so the list-op
/// bucket measures the real encode path rather than a no-op state write.
fn producer() -> MetalProducer {
    let mut producer = MetalProducer::new(0xC64_0001, 1).expect("producer");
    producer
        .set_render_targets(
            &[RenderTarget::cleared(
                ResourceId::new(0x1000, 1).unwrap(),
                [0.0, 0.0, 0.0, 1.0],
            )],
            None,
        )
        .expect("render targets");
    producer.set_pipeline(0x900).expect("pipeline");
    producer
        .set_topology(PrimitiveTopology::TriangleList)
        .expect("topology");
    producer.set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0).expect("viewport");
    producer.set_scissor_edges(0, 0, 640, 360).expect("scissor");
    producer
}

/// The same stream the differential test pins: every op the title issues per
/// draw, encoded by the consumer crate's own producer.
fn replay_producer(producer: &mut MetalProducer, ops: usize) {
    for op in 0..ops {
        let slot = (op % 16) as u16;
        producer
            .set_graphics_root_constants(slot as u32, &[op as u32, slot as u32, 3, 4], 0)
            .expect("root constants");
        producer
            .set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0)
            .expect("viewport");
        producer.draw(3, 1, 0, 0).expect("draw");
    }
}

#[test]
#[ignore = "Cycle 64 cost harness; run with --ignored --nocapture"]
fn c64_guest_command_cost_before_after() {
    // Bucket 1: the producer's recorded list operations.
    let mut producer = producer();
    let list_started = Instant::now();
    replay_producer(&mut producer, LIST_OPS);
    let list_elapsed = list_started.elapsed();
    let list_ops = LIST_OPS * 3;
    let list_ns = ns_per_op(list_elapsed, list_ops);

    // Bucket 2/3: descriptor binds through the real cache + seam.
    let before = replay(false);
    let after = replay(true);

    let before_ops = (FILL_TABLES + FRAMES * HOT_TABLES) * ENTRY_COUNT;
    let after_ops = (FILL_TABLES + FRAMES * HOT_TABLES) * ENTRY_COUNT;
    let before_ms = total(&before.frame).as_secs_f64() * 1e3 / FRAMES as f64;
    let after_ms = total(&after.frame).as_secs_f64() * 1e3 / FRAMES as f64;

    eprintln!("c64 cost harness (aarch64-apple-darwin, cargo `test` profile: unoptimized)");
    eprintln!(
        "stream: list_ops={list_ops} fill_tables={FILL_TABLES} hot_tables={HOT_TABLES} \
         entries_per_table={ENTRY_COUNT} frames={FRAMES}"
    );
    eprintln!(
        "list       ns/op={list_ns:.1}  total_ms={:.3}",
        list_elapsed.as_secs_f64() * 1e3
    );
    eprintln!(
        "table      before: hits={} misses={} not_admitted={} evictions={} seam_resolve={} \
         seam_retain={} steady_frame_ms={before_ms:.3}",
        before.hits,
        before.misses,
        before.not_admitted,
        before.evictions,
        before.seam_resolves,
        before.seam_retains,
    );
    eprintln!(
        "table      after:  hits={} misses={} not_admitted={} evictions={} seam_resolve={} \
         seam_retain={} steady_frame_ms={after_ms:.3}",
        after.hits,
        after.misses,
        after.not_admitted,
        after.evictions,
        after.seam_resolves,
        after.seam_retains,
    );
    eprintln!(
        "descriptor ns/op (resolve+retain per entry): before={:.1} after={:.1}",
        total(&before.frame).as_nanos() as f64 / before_ops as f64,
        total(&after.frame).as_nanos() as f64 / after_ops as f64,
    );

    // The harness is a measurement, not an assertion of a threshold: report
    // the observed result. A regression would show as `after.seam_retains`
    // growing with `FRAMES`.
    assert!(
        after.seam_retains < before.seam_retains,
        "draining a list's retained words must remove seam retains: before={} after={}",
        before.seam_retains,
        after.seam_retains
    );
    assert!(
        after.hits > before.hits,
        "released leases must let the cache keep hot tables: before={} after={}",
        before.hits,
        after.hits
    );
}

// ------------------------------------------------------- differential proof

/// The fixed stream the golden pins: one graphics pass with every kind of
/// state the native path records, an indexed and a plain draw, a barrier, and
/// one compute dispatch.
///
/// The stream is synthetic and deterministic; every value is a literal.
fn fixed_stream() -> Vec<SubmissionV3> {
    let mut producer = MetalProducer::new(0xC64_D1FF, 1).expect("producer");
    producer
        .set_render_targets(
            &[RenderTarget::cleared(
                ResourceId::new(0x1000, 1).expect("target"),
                [0.25, 0.5, 0.75, 1.0],
            )],
            Some(DepthTarget::new(ResourceId::new(0x3000, 1).expect("depth"))),
        )
        .expect("render targets");
    producer
        .set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0)
        .expect("viewport");
    producer.set_scissor_edges(0, 0, 640, 360).expect("scissor");
    producer
        .set_topology(PrimitiveTopology::TriangleList)
        .expect("topology");
    producer.set_pipeline(0x900).expect("pipeline");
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
        .set_graphics_descriptor_table(DescriptorTableV3 {
            set: 0,
            base_register: 2,
            kind: DescriptorKind::Srv,
            bindings: vec![
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: 0x40_0000,
                    generation: 1,
                    offset: 0,
                    length: 256,
                }),
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: 0x40_0000,
                    generation: 1,
                    offset: 256,
                    length: 128,
                }),
            ],
        })
        .expect("descriptor table");
    producer.draw_indexed(6, 1, 0, 0, 0).expect("indexed draw");
    producer.draw(3, 2, 0, 0).expect("draw");
    producer
        .resource_barrier(&[BarrierEntry {
            allocation_id: 0x2000,
            generation: 1,
            offset: 0,
            length: 64,
            before_state: 0x4,
            after_state: 0x20,
        }])
        .expect("barrier");
    producer.set_compute_pipeline(0x901).expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([64, 1, 1])
        .expect("threadgroup");
    producer.dispatch(8, 1, 1).expect("dispatch");
    producer.flush_all().expect("flush_all")
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The encoded stream, one line per submission.
fn encoded_fixed_stream() -> Vec<String> {
    fixed_stream()
        .iter()
        .map(|submission| {
            let mut probe = submission.clone();
            probe.sequence = 1;
            let bytes = MetalProducer::encode(&probe).expect("the fixed stream encodes");
            hex(&bytes)
        })
        .collect()
}

#[test]
#[ignore = "Cycle 64 golden fixture; run with the harness (--ignored)"]
fn the_fixed_stream_encodes_to_the_golden_bytes() {
    let encoded = encoded_fixed_stream();
    let golden = vec![
        "564d574603000100010000001000000042020000ffd1640c0000000001000000100000000100010000000000001000000000000001000000000000000100000000000000000000000000d03f000000000000e03f000000000000e83f000000000000f03f00300000000000000100000000000000000000000000803f0000000000000000000000001200000000000000000000000000000000000000000000000000844000000000008076400000000000000000000000000000f03f1300000000000000000000008002000068010000170000000300000014000000000900000000000018000000000001000000000000001000000000000100000000000000000000002000000000100000000000001900000000002000000000000100000000000000000000000004000000000000000000000800000000001000010000000200000003000000040000001a0000000100000000003000000000000100000000000000080000000000000040000000000000000900000000000200010002000000000040000000000001000000000000000000000000000000000100000000000000004000000000000100000000000000000100000000000080000000000000001c00000006000000010000000000000000000000000000001b000000030000000200000000000000000000001100000006000000010000000020000000000000010000000000000000000000000000004000000000000000040000002000000016000000010900000000000002000000010900000000000008000000010000000100000040000000010000000100000000000000",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    eprintln!(
        "c64 golden: submissions={} bytes={}",
        encoded.len(),
        encoded.iter().map(String::len).sum::<usize>() / 2
    );
    assert_eq!(encoded, golden, "the fixed stream's encoding changed");
}
