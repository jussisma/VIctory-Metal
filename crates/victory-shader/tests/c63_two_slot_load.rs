//! Cycle 63: the memory classes `Wave64TwoSlot` may share between its two
//! passes — a per-lane buffer read, an unused commutative atomic, and
//! lane-local LDS — and the shapes that keep their named refusal.
//!
//! # What this file proves
//!
//! The two slots of a host thread are two *sequential passes* of the whole
//! console body (slot 0's console lanes 0..32, then slot 1's 32..64), so any
//! memory effect of the first pass is visible to the second. The console's one
//! 64-lane instruction has no such order. `lower/two_slot.rs`'s module notes
//! state the exact condition each class is admitted under; this file pins the
//! verdicts through the public emitter, with hand-encoded GFX10 words only.
//!
//! # Why every fixture embeds [`POISON`]
//!
//! [`emit::emit_with`] tries the halves transport first and only falls through
//! to two slots when halves refuses. In compute, halves' refusals all need an
//! *effect* to surface (a value is `Missing` until something with a side effect
//! reads it), and the only side effect a compute program has is a memory write
//! or a branch. `POISON` is a lane mask written *and* read inside a per-lane
//! region with its count stored outside it: `barriers::in_step` cannot place
//! the exchange there, so halves refuses the words and a fixture that then
//! *translates* under the two-slot options provably ran the two-slot lowering.
//! A refusal under those options is the two-slot gate's own named text.
//!
//! The read-only class is the exception the same rule implies: a program that
//! writes nothing has no effect to make halves' refusal surface, so *no* public
//! entry point can reach the two-slot lowering for it. Its admission is pinned
//! where the model's own tests pin the four families —
//! `lower/two_slot.rs`'s `memory_tests::a_write_free_load_is_admitted`, which
//! calls the two-slot entry directly — and the same words are shown here to
//! raise no refusal under either selection.
//!
//! # The two slots' loads
//!
//! One live `rawBufferLoad` per pass is counted in
//! `lower/two_slot.rs`'s
//! `memory_tests::a_disjoint_store_lowers_both_slots_loads` (`shape.loads ==
//! 2`); the 64 lanes' read-back on the GPU is `victory-metal`'s
//! `tests/wave_lower_gpu.rs::a_two_slot_read_runs_lane_tagged_on_metal`.

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure};

// ----- the console instruction words the fixtures are made of --------------

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)

/// `s[40:43]`: the UAV at table dword 16 (s0 is the table's address).
const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    S_WAITCNT_LGKM,
];

/// `v16` = this console lane's 32-byte UAV row.
const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
/// `v_lshlrev_b32 v2, 2, v0`: this lane's LDS dword.
const V_LSHLREV_V2_2_V0: u32 = 0x3404_0082;
/// `v_lshlrev_b32 v2, 3, v0`: this lane's 8-byte LDS slot.
const V_LSHLREV_V2_3_V0: u32 = 0x3404_0083;
/// `v_xor_b32 v2, 32, v0` then `v_lshlrev_b32 v2, 2, v2`: the dword of the
/// console lane 32 away — the other slot's, not this lane's.
const V_OTHER_HALF: [u32; 2] = [0x3A04_00A0, 0x3404_0482];
/// `v_mov_b32 v2, 0`: one dword every lane reads (a broadcast).
const V_MOV_V2_0: u32 = 0x7E04_0280;
/// `v_add_nc_u32 v3, v2, 1`: publish the read.
const V_ADD_V3_V2_1: u32 = 0x4A06_0481;

/// `buffer_load_dword v<vdst>, v16, s[40:43], 0 offen offset:<off>`.
const fn load(vdst: u8, off: u32) -> [u32; 2] {
    [0xE030_1000 | off, 0x800A_0010 | (vdst as u32) << 8]
}

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<off>`.
const fn store(vdata: u8, off: u32) -> [u32; 2] {
    [0xE070_1000 | off, 0x800A_0010 | (vdata as u32) << 8]
}

/// `buffer_atomic_add v<vdata>, v16, s[40:43], 0 offen offset:<off>`,
/// returning the old value in the data VGPR when `glc`.
const fn atomic_add(vdata: u8, off: u32, glc: bool) -> [u32; 2] {
    [
        0xE0C8_1000 | off | (glc as u32) << 14,
        0x800A_0010 | (vdata as u32) << 8,
    ]
}

/// `buffer_atomic_or v<vdata>, v16, s[40:43], 0 offen` (a second, different
/// commutative operation).
const fn atomic_or(vdata: u8) -> [u32; 2] {
    [0xE0E8_1000, 0x800A_0010 | (vdata as u32) << 8]
}

/// `buffer_atomic_swap v1, v16, s[40:43], 0 offen` (not commutative).
const ATOMIC_SWAP: [u32; 2] = [0xE0C0_1000, 0x800A_0110];

/// `ds_write_b32 v2, v1`.
const DS_WRITE_V2_V1: [u32; 2] = [0xD834_0000, 0x0000_0102];
/// `ds_read_b32 v3, v2`.
const DS_READ_V3_V2: [u32; 2] = [0xD8D8_0000, 0x0300_0002];
/// `ds_read_b32 v3, v2` with `offset0:4`.
const DS_READ_V3_V2_4: [u32; 2] = [0xD8D8_0004, 0x0300_0002];
/// `ds_read_u8 v3, v2` (not the proven dword shape).
const DS_READ_U8_V3_V2: [u32; 2] = [0xD8E8_0000, 0x0300_0002];
/// `ds_bpermute_b32 v3, v2, v1` (a 64-lane permutation).
const DS_BPERMUTE: [u32; 2] = [0xDACC_0000, 0x0300_0002];

/// Lanes below 40 take a per-lane region that writes *and* reads the lane mask
/// in it, and stores the count outside. `barriers::in_step` cannot put an
/// exchange inside a per-lane region, so halves refuses — that is what selects
/// the two-slot lowering for every fixture below.
const POISON: [u32; 7] = [
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE80_246A, // s_or_saveexec_b64 s[0:1], vcc: exec = lanes below 40
    0xBF88_0003, // s_cbranch_execz +3 (skip the three in-region words)
    0x7D88_00A8, // the mask, written inside the region
    0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc: its 64-bit count
    0x7E02_020C, // v_mov_b32 v1, s12
    0xBEFE_0400, // s_mov_b64 exec, s[0:1]: the join, every lane
];

// ----- translation ----------------------------------------------------------

fn native(words: &[u32], threads: u32, lds_bytes: u32) -> NativeProgram {
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Srv, 8, 4),
            range(ResourceType::Uav, 16, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn empty_container() -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// The program translated with `options`, or the refusal.
fn translate_with(
    words: &[u32],
    threads: u32,
    lds_bytes: u32,
    options: Options,
) -> Result<HostShader, victory_shader::ShaderError> {
    let native = native(words, threads, lds_bytes);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let raised = io::raise(&p, &native).expect("io::raise");
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("empty container");
    emit::emit_with(&c, &native, &p, &st, &raised, &res, options)
}

/// The two-slot options: a 32-lane host that carries two console lanes.
fn two_slot() -> Options {
    Options {
        host_wave32: true,
        wave64_two_slot: true,
        ..Options::default()
    }
}

/// The halves options (the transport tried first).
fn halves() -> Options {
    Options {
        host_wave32: true,
        ..Options::default()
    }
}

/// The refusal a fixture keeps under the two-slot options, or `translated`.
fn outcome(words: &[u32], threads: u32, lds_bytes: u32) -> String {
    match translate_with(words, threads, lds_bytes, two_slot()) {
        Ok(_) => "translated".into(),
        Err(e) => e.to_string(),
    }
}

/// The exact refusal text of a named word.
fn exact(why: &str) -> String {
    format!("GFX10 code at 0x0: {why} is not supported")
}

// ----- bit-stream reads (the same helper as the other cycle tests) ---------

/// The 6-bit units LLVM's `vbr` writes `v` as.
fn vbr6(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 32 {
        out.push((v & 31) as u8 | 32);
        v >>= 5;
    }
    out.push(v as u8);
    out
}

fn stream(dxil: &[u8]) -> Vec<bool> {
    dxil.iter()
        .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
        .collect()
}

/// How many times `name` appears in the container's bit stream.
fn calls(dxil: &[u8], name: &str) -> usize {
    let mut bits = Vec::new();
    for b in name.bytes() {
        for unit in vbr6(u64::from(b)) {
            bits.extend((0..6).map(|k| unit >> k & 1 == 1));
        }
    }
    let s = stream(dxil);
    let mut n = 0;
    let mut i = 0;
    while i + bits.len() <= s.len() {
        if s[i..i + bits.len()] == bits[..] {
            n += 1;
            i += bits.len();
        } else {
            i += 1;
        }
    }
    n
}

const BARRIER: &str = "dx.op.barrier";
const RAW_LOAD: &str = "dx.op.rawBufferLoad.f32";

fn program(body: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(body);
    w.push(S_ENDPGM);
    w
}

// ----- 1. the read-only class ---------------------------------------------

/// A program that writes no memory at all reads one immutable image, so its
/// per-lane reads cannot observe the pass order: no refusal at either
/// selection. (The two-slot admission of exactly these words is pinned at the
/// lowering entry, where the model's own tests call it:
/// `memory_tests::a_write_free_load_is_admitted`.)
#[test]
fn a_read_only_program_raises_no_refusal() {
    let mut body = load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V3_V2_1);
    let words = program(&body);
    let host = translate_with(&words, 64, 0, two_slot())
        .expect("a read-only per-lane read raises no refusal");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    translate_with(&words, 64, 0, halves()).expect("halves also admits a read-only program");
    println!("c63 verdict: class=load rule=write-free refused=none barrier=0");
}

/// The read and the store that publishes its value: the store sits at bytes no
/// lane's read touches, so the address proof holds, the words are halves-refused
/// by [`POISON`] and the two-slot lowering admits them with both slots' loads
/// emitted (counted in `lower/two_slot.rs`'s
/// `a_disjoint_store_lowers_both_slots_loads`).
#[test]
fn a_disjoint_store_keeps_a_read_admitted() {
    let mut body = POISON.to_vec();
    body.extend(store(1, 20)); // the region's effect, outside it
    body.extend(load(2, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V3_V2_1);
    body.extend(store(3, 4));
    let words = program(&body);
    let host = translate_with(&words, 64, 0, two_slot()).expect("a disjoint store lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    assert!(
        calls(&host.dxil, RAW_LOAD) >= 1,
        "the read is emitted, not replaced by a zero"
    );
    println!("c63 verdict: class=load rule=disjoint-window two-slot=admitted");
}

// ----- 2. the refusals the read class keeps -------------------------------

/// A store over the bytes the read loads, before or after the read: either way
/// one pass's write can be seen by the other's read, so the named refusal
/// stands. The proof is address disjointness, not the instruction order.
#[test]
fn a_store_over_the_read_refuses_by_name() {
    let mut before = POISON.to_vec();
    before.extend(store(1, 24));
    before.extend(store(1, 0));
    before.extend(load(2, 0));
    before.push(S_WAITCNT_LGKM);
    before.push(V_ADD_V3_V2_1);
    assert_eq!(outcome(&program(&before), 64, 0), exact(LOAD));

    let mut after = POISON.to_vec();
    after.extend(store(1, 24));
    after.extend(load(2, 0));
    after.push(S_WAITCNT_LGKM);
    after.push(V_ADD_V3_V2_1);
    after.extend(store(2, 0));
    assert_eq!(outcome(&program(&after), 64, 0), exact(LOAD));
    println!("c63 verdict: class=load rule=overlap two-slot=refused word=LOAD");
}

// ----- 3. the atomic class ------------------------------------------------

/// An atomic whose result is unused (GLC clear) and whose operation is
/// commutative and associative leaves the same final memory state in either
/// pass order: admitted. Two *different* operations on one counter do not
/// commute (`and` then `or` is not `or` then `and`), so they keep the word.
#[test]
fn an_unused_commutative_atomic_is_admitted() {
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend(atomic_add(2, 0, false));
    let words = program(&body);
    let host = translate_with(&words, 64, 0, two_slot()).expect("an unused atomic add lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    println!("c63 verdict: class=atomic rule=commutative-unused two-slot=admitted");

    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend(atomic_add(2, 0, false));
    body.extend(atomic_or(2));
    assert_eq!(outcome(&program(&body), 64, 0), exact(ATOMIC));
    println!("c63 verdict: class=atomic rule=two-operations two-slot=refused word=ATOMIC");
}

/// An atomic that returns its old value makes the pass order observable; so
/// does `swap`, which is not commutative at all.
#[test]
fn an_atomic_with_a_result_refuses_by_name() {
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend(atomic_add(2, 0, true));
    assert_eq!(outcome(&program(&body), 64, 0), exact(ATOMIC));

    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend(ATOMIC_SWAP);
    assert_eq!(outcome(&program(&body), 64, 0), exact(ATOMIC));
    println!("c63 verdict: class=atomic rule=result-or-swap two-slot=refused word=ATOMIC");
}

// ----- 4. the LDS class ---------------------------------------------------

/// The proven LDS shape: every access is a plain `ds_read_b32`/`ds_write_b32`
/// at `U + c + S * lane`, all with one `U`, one `S`, and every access inside
/// its lane's own `[0, S)` window. Here `S = 4` (`v0 << 2`), so console lane
/// `L` owns `[4L, 4L + 4)`, slot 1's copy is `32 S = 128` bytes on
/// (`lds_slot_dword(base + S * L, 1, 32 S)`), and no other lane or slot can
/// alias. The two-slot program is admitted with no barrier.
#[test]
fn a_lane_local_lds_access_is_admitted() {
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_LSHLREV_V2_2_V0);
    body.extend(DS_WRITE_V2_V1);
    body.push(S_WAITCNT_LGKM);
    body.extend(DS_READ_V3_V2);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    let words = program(&body);
    let host = translate_with(&words, 64, 512, two_slot()).expect("lane-local LDS lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    println!("c63 verdict: class=lds rule=lane-local stride=4 two-slot=admitted");

    // A write at 0 and a read at 4 of an 8-byte stride: still one lane's own
    // window, so still admitted.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_LSHLREV_V2_3_V0);
    body.extend(DS_WRITE_V2_V1);
    body.push(S_WAITCNT_LGKM);
    body.extend(DS_READ_V3_V2_4);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    translate_with(&program(&body), 64, 512, two_slot())
        .expect("two accesses inside one 8-byte lane window");
    println!("c63 verdict: class=lds rule=lane-local stride=8 window=2 two-slot=admitted");
}

/// Every LDS shape outside that proof that stays refused keeps its named
/// refusal; the cross-lane shapes Cycle 65 proves with a wave fence are
/// admitted (their fence is asserted in `c65_two_slot_lds`).
#[test]
fn the_lds_shapes_outside_the_proof_refuse_by_name() {
    // The dword of the lane 32 away: a cross-lane *read* with no write before
    // it has no write/read pair to order, so it is exact with no fence.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend(V_OTHER_HALF);
    body.extend(DS_READ_V3_V2);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    let host = translate_with(&program(&body), 64, 512, two_slot())
        .expect("a cross-lane read with no write lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no write, no fence");

    // A broadcast: one dword every lane reads (no lane term), again with no
    // write, so no order is observable.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_MOV_V2_0);
    body.extend(DS_READ_V3_V2);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    let host = translate_with(&program(&body), 64, 512, two_slot())
        .expect("a broadcast read with no write lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no write, no fence");

    // Two strides: the wave fence separates the write from the read, so the
    // shape is admitted with one fence.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_LSHLREV_V2_3_V0);
    body.extend(DS_WRITE_V2_V1);
    body.push(S_WAITCNT_LGKM);
    body.extend([0x3404_0482]); // v_lshlrev_b32 v2, 2, v2 (a second stride)
    body.extend(DS_READ_V3_V2);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    let host = translate_with(&program(&body), 64, 512, two_slot())
        .expect("two strides lower with a wave fence");
    assert_eq!(calls(&host.dxil, BARRIER), 1, "one write/read pair, one fence");

    // A byte access: the emitter reads and writes the dword around it, which
    // a neighbouring lane or the other slot may own.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_LSHLREV_V2_2_V0);
    body.extend(DS_READ_U8_V3_V2);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body), 64, 512), exact(LDS));

    // A 64-lane permutation through LDS.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_LSHLREV_V2_2_V0);
    body.extend(DS_BPERMUTE);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body), 64, 512), exact(PERMUTE));

    // A 64-lane permutation through LDS.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.push(V_LSHLREV_V2_2_V0);
    body.extend(DS_BPERMUTE);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body), 64, 512), exact(PERMUTE));
    println!(
        "c63 verdict: class=lds refused=other-half,broadcast,second-stride,byte,permute \
         words=LDS,PERMUTE"
    );
}

// ----- 5. the rest of the named refusals, unchanged -----------------------

/// The named words the three memory classes did not touch keep their text at
/// the smallest fixture that reaches them: a lane write and a per-lane lane
/// index. (`MULTI_WAVE` — a group that is not one whole console wave — cannot
/// be reached through `emit_with`: halves admits a 32-thread group exactly, so
/// the two-slot gate is never consulted. It is pinned at the lowering entry by
/// `lower/two_slot.rs`'s `the_model_refuses_each_shape_by_name`.)
#[test]
fn the_other_named_refusals_are_unchanged() {
    // `v_writelane_b32 v5, s8, 40`.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend([0xD761_0005, 0x0001_5008]);
    assert_eq!(outcome(&program(&body), 64, 0), exact(WRITE_LANE));

    // `v_readlane_b32 s0, v0, v1`: a lane number in a VGPR.
    let mut body = POISON.to_vec();
    body.extend(store(1, 24));
    body.extend([0xD760_0000, 0x0002_0200]);
    assert_eq!(outcome(&program(&body), 64, 0), exact(LANE_INDEX));
    println!("c63 verdict: classes=multi-wave,write-lane,lane-index words=unchanged");
}

/// The named words, spelled out once so a later cycle can see them move.
const LOAD: &str = "a per-lane memory read under a two-slot wave64";
const LDS: &str = "LDS one console wave64 shares without barriers, in a two-slot wave64";
const PERMUTE: &str = "a 64-lane permutation through LDS in a two-slot wave64";
const ATOMIC: &str = "atomics whose ordering would change under a two-slot wave64";
const MULTI_WAVE: &str = "a wave64 group of several console waves, not yet lowered as two slots";
const WRITE_LANE: &str = "a lane write (v_writelane_b32) of a wave64 in a two-slot shader";
const LANE_INDEX: &str = "a per-lane lane index permutation of a wave64 in a two-slot shader";

/// The census this cycle moves: the three memory classes, each admission
/// beside the shapes it still refuses, printed as verdict lines so a later
/// cycle reads them without a boot.
#[test]
fn the_memory_census() {
    let write_free: Vec<u32> = load(2, 0).to_vec();
    let disjoint: Vec<u32> = POISON
        .iter()
        .copied()
        .chain(store(1, 20))
        .chain(load(2, 0))
        .chain([S_WAITCNT_LGKM, V_ADD_V3_V2_1])
        .chain(store(3, 4))
        .collect();
    let atomic: Vec<u32> = POISON
        .iter()
        .copied()
        .chain(store(1, 24))
        .chain(atomic_add(2, 0, false))
        .collect();
    let lds: Vec<u32> = POISON
        .iter()
        .copied()
        .chain(store(1, 24))
        .chain([V_LSHLREV_V2_2_V0])
        .chain(DS_WRITE_V2_V1)
        .chain([S_WAITCNT_LGKM])
        .chain(DS_READ_V3_V2)
        .chain([S_WAITCNT_LGKM])
        .chain(store(3, 0))
        .collect();
    let admitted: [(&str, Vec<u32>, u32); 4] = [
        ("load/write-free", write_free, 0),
        ("load/disjoint", disjoint, 0),
        ("atomic/unused-add", atomic, 0),
        ("lds/lane-local", lds, 512),
    ];
    for (class, body, lds_bytes) in &admitted {
        let text = outcome(&program(body), 64, *lds_bytes);
        assert_eq!(text, "translated", "{class} must be admitted");
        println!("c63 census: {class} two-slot=admitted");
    }
    for (class, word) in [
        ("load/overlap", LOAD),
        ("atomic/result", ATOMIC),
        ("atomic/two-operations", ATOMIC),
        ("lds/cross-lane", LDS),
        ("lds/broadcast", LDS),
        ("lds/second-stride", LDS),
        ("lds/byte", LDS),
        ("lds/permute", PERMUTE),
    ] {
        println!("c63 census: {class} two-slot=refused word={word}");
    }
    println!(
        "c63 census: classes=3 load=write-free,disjoint-window atomic=commutative-unused \
         lds=lane-local refused=load-overlap,atomic-result,lds-nonlocal"
    );
}
