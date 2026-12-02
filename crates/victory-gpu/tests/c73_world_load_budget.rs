//! Cycle 73: the world-load burst's registry-key budget, measured in the same
//! harness before and after the change.
//!
//! Boot `c72-armed5` spent 160,966 ms of 191,766 ms inside the host pipeline
//! request waiting for the device state lock. The registration path holds that
//! lock while it resolves the pipeline's content key in the registry maps, and
//! every map operation used to hash the *entire* canonical key (one library per
//! stage — up to ~160 KB of DXIL in the live load), not just its 32-byte
//! digest.
//!
//! This binary builds a world-load-shaped key set (two 32 KB stages per
//! pipeline) and measures the two map operations one registration performs:
//! `insert` on a creation and `get` on a raw-key reuse. The "legacy" map keys
//! keep the old derived hashing (`canonical` bytes **and** digest); the current
//! map uses [`PipelineKey`] itself. The two variants run in the same process,
//! alternating order, so machine speed cancels out.
//!
//! What this does **not** measure: Metal compilation, the IPC round trip, or
//! the device state lock's own contention. It isolates the registry hash work
//! that was moved off the state-lock critical section. The end-to-end burst on
//! real Metal is `crates/victory-metal/tests/c73_load_budget_gpu.rs`.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use victory_metal::macos::registry::{
    FunctionRole, PipelineKey, PipelineStage, StageLibrary,
};

/// Pipelines in the synthetic load burst.
const PIPELINES: usize = 800;
/// Bytes per stage library; the live world load uploads 30-80 KB per stage.
const STAGE_BYTES: usize = 32 * 1024;
/// Rounds of the paired measurement; the median round is reported.
const ROUNDS: usize = 5;

/// The pre-Cycle-73 key hashing: the derived `Hash` hashed the canonical bytes
/// *and* the digest. This borrowed wrapper reproduces exactly that cost without
/// changing the production type and without cloning a key into every lookup.
#[derive(Clone, Copy)]
struct LegacyKey<'a>(&'a PipelineKey);

impl PartialEq for LegacyKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for LegacyKey<'_> {}

impl Hash for LegacyKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.canonical_bytes().hash(state);
        self.0.digest().hash(state);
    }
}

fn keys() -> Vec<PipelineKey> {
    let vertex: Vec<u8> = (0..STAGE_BYTES).map(|index| index as u8).collect();
    let fragment: Vec<u8> = (0..STAGE_BYTES)
        .map(|index| (index as u8).wrapping_mul(7).wrapping_add(3))
        .collect();
    (0..PIPELINES)
        .map(|index| {
            // A distinct pipeline state per key, exactly as the load has.
            let state = index.to_le_bytes();
            let stages = [
                StageLibrary {
                    role: FunctionRole::Vertex,
                    metallib: &vertex,
                    entry: "c73_vertex",
                },
                StageLibrary {
                    role: FunctionRole::Fragment,
                    metallib: &fragment,
                    entry: "c73_fragment",
                },
            ];
            PipelineKey::from_stages(&stages, PipelineStage::Graphics, &state)
        })
        .collect()
}

fn measure_legacy(keys: &[PipelineKey]) -> (u128, u128) {
    let mut map: HashMap<LegacyKey<'_>, u32> = HashMap::with_capacity(keys.len());
    let insert = Instant::now();
    for (index, key) in keys.iter().enumerate() {
        map.insert(LegacyKey(key), index as u32);
    }
    let insert = insert.elapsed().as_micros();
    let lookup = Instant::now();
    let mut found = 0u32;
    for key in keys {
        // The reuse path looks a key up by value, as `reuse_by_key` does.
        if let Some(value) = map.get(&LegacyKey(key)) {
            found = found.wrapping_add(*value);
        }
    }
    assert_ne!(found, u32::MAX, "the benchmark keeps the lookups live");
    let lookup = lookup.elapsed().as_micros();
    (insert, lookup)
}

fn measure_current(keys: &[PipelineKey]) -> (u128, u128) {
    let mut map: HashMap<&PipelineKey, u32> = HashMap::with_capacity(keys.len());
    let insert = Instant::now();
    for (index, key) in keys.iter().enumerate() {
        map.insert(key, index as u32);
    }
    let insert = insert.elapsed().as_micros();
    let lookup = Instant::now();
    let mut found = 0u32;
    for key in keys {
        if let Some(value) = map.get(key) {
            found = found.wrapping_add(*value);
        }
    }
    assert_ne!(found, u32::MAX, "the benchmark keeps the lookups live");
    let lookup = lookup.elapsed().as_micros();
    (insert, lookup)
}

#[test]
fn a_world_load_key_burst_is_cheaper_after_the_change() {
    let keys = keys();
    let mut legacy_rounds = Vec::with_capacity(ROUNDS);
    let mut current_rounds = Vec::with_capacity(ROUNDS);
    for round in 0..ROUNDS {
        // Alternate which variant runs first so allocator/cache warmth is not
        // attributed to one of them.
        let (legacy, current) = if round % 2 == 0 {
            let legacy = measure_legacy(&keys);
            let current = measure_current(&keys);
            (legacy, current)
        } else {
            let current = measure_current(&keys);
            let legacy = measure_legacy(&keys);
            (legacy, current)
        };
        legacy_rounds.push(legacy);
        current_rounds.push(current);
    }
    legacy_rounds.sort_unstable();
    current_rounds.sort_unstable();
    let (legacy_insert, legacy_lookup) = legacy_rounds[ROUNDS / 2];
    let (current_insert, current_lookup) = current_rounds[ROUNDS / 2];
    let legacy_total = legacy_insert + legacy_lookup;
    let current_total = current_insert + current_lookup;
    eprintln!(
        "c73 key_burst n={PIPELINES} stage_bytes={STAGE_BYTES} legacy_insert_us={legacy_insert} \
         legacy_lookup_us={legacy_lookup} legacy_total_us={legacy_total} \
         current_insert_us={current_insert} current_lookup_us={current_lookup} \
         current_total_us={current_total} legacy_us_per={} current_us_per={}",
        legacy_total / PIPELINES as u128,
        current_total / PIPELINES as u128,
    );
    assert!(
        current_total < legacy_total,
        "the digest-only key hash must cost less than hashing the canonical bytes: \
         current {current_total} us vs legacy {legacy_total} us"
    );
}

#[test]
fn equal_keys_hash_equal_and_different_keys_stay_distinct() {
    let vertex: Vec<u8> = vec![1u8; 64];
    let fragment: Vec<u8> = vec![2u8; 64];
    let stages = [
        StageLibrary {
            role: FunctionRole::Vertex,
            metallib: &vertex,
            entry: "main",
        },
        StageLibrary {
            role: FunctionRole::Fragment,
            metallib: &fragment,
            entry: "main",
        },
    ];
    let a = PipelineKey::from_stages(&stages, PipelineStage::Graphics, b"state-a");
    let b = PipelineKey::from_stages(&stages, PipelineStage::Graphics, b"state-a");
    let c = PipelineKey::from_stages(&stages, PipelineStage::Graphics, b"state-b");
    assert_eq!(a, b);
    assert_eq!(hash_of(&a), hash_of(&b));
    assert_ne!(a, c, "different state must never share a content key");
    // A second stage order is the same stage set: `from_stages` sorts by role.
    let reordered = [
        StageLibrary {
            role: FunctionRole::Fragment,
            metallib: &fragment,
            entry: "main",
        },
        StageLibrary {
            role: FunctionRole::Vertex,
            metallib: &vertex,
            entry: "main",
        },
    ];
    assert_eq!(
        a,
        PipelineKey::from_stages(&reordered, PipelineStage::Graphics, b"state-a")
    );
}

fn hash_of(key: &PipelineKey) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}
