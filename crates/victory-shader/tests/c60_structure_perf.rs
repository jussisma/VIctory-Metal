//! Cycle 60: structurisation of a heavy control-flow graph with reach
//! conditions kept as conjunction chains.
//!
//! A reach condition is mostly a long conjunction of branch conditions, each
//! born after (so tested below) all the ones before it. Kept as one diagram,
//! appending one rebuilt every node above it: a block cost the size of its
//! whole condition, a join walked both of its sides, and a refuted join
//! restarted all of it. `structure` now keeps each condition as an interned
//! chain of factors and builds a diagram only where a question needs one;
//! `structure_eager` is the same pass with every condition one diagram (the
//! pass as it was), kept as the reference.
//!
//! The synthetic program is a nest of divergent `if`s, each level holding a
//! row of divergent `if`s that rejoin: every block's reach condition is the
//! chain of the levels around it. Both passes must give the same structured
//! result (`same_structure`: the same atoms in the same order, and every
//! exit, guard, reach condition and mask the same function), with the chains
//! at least 3x faster and with far fewer diagram `and`/`mk` calls.
//!
//! ```text
//! cargo test --locked -p victory-shader --target aarch64-apple-darwin \
//!   --test c60_structure_perf -- --nocapture
//! ```
//!
//! Clean-room: the program is generated here from documented encodings.

use std::time::{Duration, Instant};

use victory_shader::ir::{self, Program};
use victory_shader::structure::{self, Structured};

const S_ENDPGM: u32 = 0xBF81_0000;
/// The SGPR each row `if` saves EXEC in (the nest uses `s0..`).
const ROW_SAVE: u32 = 96;

/// `v_cmp_eq_u32 vcc, 0, v<reg>`.
fn v_cmp_eq_zero(reg: u32) -> u32 {
    0x7D84_0080 | (reg & 0xFF) << 9
}

/// `s_and_saveexec_b32 s<save>, vcc_lo`.
fn s_and_saveexec(save: u32) -> u32 {
    0xBE80_3C6A | save << 16
}

/// `s_or_b32 exec_lo, exec_lo, s<save>`.
fn s_or_exec(save: u32) -> u32 {
    0x887E_007E | save << 8
}

/// `s_cbranch_execz` by `dwords` past the next instruction.
fn s_cbranch_execz(dwords: i32) -> u32 {
    0xBF88_0000 | (dwords as u32 & 0xFFFF)
}

/// `v_mov_b32 v1, 0`.
const V_MOV: u32 = 0x7E02_0280;
/// The SGPR a loop collects its finished lanes in.
const LOOP_DONE: u32 = 97;

/// A divergent loop: each lane runs until its `v0` wraps to zero, then
/// leaves; EXEC narrows every trip and is restored after it.
fn divergent_loop(words: &mut Vec<u32>) {
    words.push(0xBE80_0380 | LOOP_DONE << 16); // s_mov_b32 s97, 0
    let top = words.len();
    words.push(0x4A00_0081); // v_add_nc_u32 v0, 1, v0
    words.push(v_cmp_eq_zero(0));
    words.push(0x8800_006A | LOOP_DONE << 16 | LOOP_DONE << 8); // s_or_b32 s97, vcc_lo, s97
    words.push(0x8A7E_007E | LOOP_DONE << 8); // s_andn2_b32 exec_lo, exec_lo, s97
    let back = top as i32 - words.len() as i32 - 1;
    words.push(0xBF89_0000 | (back as u32 & 0xFFFF)); // s_cbranch_execnz top
    words.push(s_or_exec(LOOP_DONE));
}

/// A nest `depth` divergent `if`s deep, with `row` rejoining divergent `if`s
/// and, with `loops`, one divergent loop at every level.
fn heavy_nest(depth: u32, row: u32, loops: bool) -> Vec<u32> {
    assert!(depth < ROW_SAVE, "one save register per level");
    let mut words = Vec::new();
    let mut opens = Vec::new();
    for level in 0..depth {
        for k in 0..row {
            words.push(v_cmp_eq_zero((level + k) % 8));
            words.push(s_and_saveexec(ROW_SAVE));
            words.push(s_cbranch_execz(1));
            words.push(V_MOV);
            words.push(s_or_exec(ROW_SAVE));
        }
        if loops {
            divergent_loop(&mut words);
        }
        words.push(v_cmp_eq_zero(level % 8));
        words.push(s_and_saveexec(level));
        opens.push(words.len());
        words.push(0); // patched: s_cbranch_execz to this level's close
        words.push(V_MOV);
    }
    for level in (0..depth).rev() {
        let at = opens[level as usize];
        words[at] = s_cbranch_execz((words.len() - at - 1) as i32);
        words.push(s_or_exec(level));
        words.push(V_MOV);
    }
    words.push(S_ENDPGM);
    words
}

fn program(words: &[u32]) -> Program {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    ir::build(&code, false, 256).expect("the synthetic program builds")
}

/// The best of `runs` timings and the last result.
fn best(runs: usize, f: impl Fn() -> Structured) -> (Duration, Structured) {
    let mut fastest = Duration::MAX;
    let mut last = None;
    for _ in 0..runs {
        let start = Instant::now();
        let s = f();
        fastest = fastest.min(start.elapsed());
        last = Some(s);
    }
    (fastest, last.expect("at least one run"))
}

#[test]
fn chains_structure_a_heavy_nest_at_least_3x_faster_with_the_same_result() {
    let p = program(&heavy_nest(90, 6, true));
    let blocks = p.blocks.len();
    assert!(blocks > 800, "a heavy graph: {blocks} blocks");

    let (eager_time, eager) = best(3, || structure::structure_eager(&p).expect("eager"));
    let (chain_time, chained) = best(3, || structure::structure(&p).expect("chains"));
    structure::same_structure(&eager, &chained).expect("the same structured result");
    // Every row `if` is a lane branch; every block is reachable.
    assert!(eager.reach.iter().all(|&r| r != structure::Bool::FALSE));

    let (eager_and, eager_mk) = eager.bools.calls();
    let (chain_and, chain_mk) = chained.bools.calls();
    let speedup = eager_time.as_secs_f64() / chain_time.as_secs_f64();
    println!(
        "c60structure verdict: blocks={blocks} eager={:.2}ms chains={:.2}ms speedup={speedup:.1}x \
         and={eager_and}->{chain_and} mk={eager_mk}->{chain_mk} \
         nodes={}->{} same=1",
        eager_time.as_secs_f64() * 1e3,
        chain_time.as_secs_f64() * 1e3,
        eager.bools.node_count(),
        chained.bools.node_count(),
    );
    assert!(chain_and * 5 <= eager_and, "and calls: {eager_and} -> {chain_and}");
    assert!(chain_mk * 3 <= eager_mk, "mk calls: {eager_mk} -> {chain_mk}");
    assert!(speedup >= 3.0, "speedup {speedup:.2}x");
}

/// The small shapes the unit tests cover, structured both ways: the same
/// result whatever the depth, including a nest with no row and a row with no
/// nest.
#[test]
fn chains_match_the_eager_pass_on_small_nests() {
    let shapes = [(0, 1), (1, 0), (1, 1), (2, 3), (5, 0), (7, 2), (12, 1)];
    for (depth, row, loops) in shapes.into_iter().flat_map(|(d, r)| [(d, r, false), (d, r, true)]) {
        let p = program(&heavy_nest(depth, row, loops));
        let eager = structure::structure_eager(&p).expect("eager");
        let chained = structure::structure(&p).expect("chains");
        structure::same_structure(&eager, &chained)
            .unwrap_or_else(|e| panic!("depth {depth} row {row} loops {loops}: {e}"));
    }
}
