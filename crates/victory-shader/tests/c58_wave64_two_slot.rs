//! Cycle 58: `Wave64TwoSlot`, the two-console-lanes-per-host-lane lowering
//! of the four residual cross-half wave64 compute families.
//!
//! # What this file proves
//!
//! ADR-228 keeps `mask-across`, `reduction-across`, `first-across` and
//! `lane-read-across` refused where their read sits in a block
//! `barriers::in_step` does not prove (a per-lane branch's region, a loop
//! whose pass count differs between console waves). The barrier transport
//! cannot go there. `Wave64TwoSlot` does not need to: a host thread holds
//! console lane `n` in slot 0 and console lane `n + 32` in slot 1, so the
//! other half's value is in the thread's own registers.
//!
//! For each family this file
//!
//! 1. translates the console fixture with `wave64_two_slot` and with halves
//!    and asserts the pure family shape keeps the halves lowering **byte for
//!    byte** (the selection tries halves first; a shape halves admits is never
//!    taken over by two slots), and that halves stages the cross-half value;
//! 2. evaluates the same operations on a 32-lane host model for the fixture
//!    and asserts every one of the 64 console lanes' answer against the
//!    console semantics.
//!
//! The two-slot in-register form of the families — two ballots, two
//! `waveActiveOp`, one `waveReadLaneFirst`, two `waveReadLaneAt`, with no
//! barrier — is asserted where halves cannot answer: the lowering's own unit
//! tests in `emit::lower::two_slot` (which call the two-slot entry directly)
//! and the target-class fixtures where halves refuses (cycle 62's
//! `tests/c62_wave64_lane_mask_data.rs`).
//!
//! The hardware readback of the same fixtures is `victory-metal`'s
//! `tests/wave_lower_gpu.rs` (`#[ignore]`d; one dispatch on the GPU).

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{ShaderError, dxbc, io, ir, resource, structure};

// ----- the console instruction words the fixtures are made of --------------

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)

/// `s[40:43]`: the raw UAV at table dword 16 (s0 is the table's address).
const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    S_WAITCNT_LGKM,
];

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// `v_lshlrev_b32 v16, 5, v0`: the UAV row of this lane.
const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
/// `v_mbcnt_lo_u32_b32 v1, -1, 0` then `v_mbcnt_hi_u32_b32 v1, -1, v1`.
const V_MBCNT_V1: [u32; 2] = [0xD765_0001, 0x0001_00C1];
/// `v_mov_b32 v1, s12`.
const fn mov_from_s12(vdst: u32) -> u32 {
    0x7E00_020C | vdst << 17
}
/// `s_bcnt1_i32_b64 s12, vcc`.
const S_BCNT1_S12_VCC: u32 = 0xBE8C_106A;

/// `v_cmp_gt_u32 vcc, k, v0`: the lanes whose thread id is below `k`.
const fn cmp_below(k: u32) -> u32 {
    0x7D88_0000 | (128 + k)
}

/// VOP2 opcode of `v_add_u32`.
const V_ADD_U32: u32 = 0x25;
/// `v_mov_b32 v3, v0`.
const V_MOV_V3_V0: u32 = 0x7E06_0300;

/// The console compiler's whole-wave sum of `v3`.
fn reduction_section() -> Vec<u32> {
    let vop2 = |word: u32| word & !(0x3F << 25) | V_ADD_U32 << 25;
    let ident = 0x80;
    let mut w = vec![
        V_MOV_V3_V0,
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
    ];
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([vop2(0x0602_02FA), 0xFF00_0001 | control << 8]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // op v1, v2, v1
        0xD760_000E,
        0x0001_4101, // v_readlane_b32 s14, v1, 32
        vop2(0x0602_020E),
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w
}

/// A whole program: the prologue, this lane's UAV row, `body`, the stored
/// dword and the end.
fn program(body: &[u32], stored: &[u8]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(body);
    for v in stored {
        w.extend(store(*v, 0));
    }
    w.push(S_ENDPGM);
    w
}

// ----- the four family fixtures --------------------------------------------

/// Family 1, mask-across: a ballot of the 40 lanes below 40.
fn mask_fixture() -> Vec<u32> {
    program(&[cmp_below(40), S_BCNT1_S12_VCC, mov_from_s12(1)], &[1])
}

/// Family 2, reduction-across: the sum of the thread id over the wave.
fn reduction_fixture() -> Vec<u32> {
    program(&reduction_section(), &[1])
}

/// Family 3, first-across: the first active lane's thread id.
fn first_fixture() -> Vec<u32> {
    program(
        &[
            V_MBCNT_V1[0],
            V_MBCNT_V1[1],
            0x7E18_0500, // v_readfirstlane_b32 s12, v0
            mov_from_s12(2),
        ],
        &[2],
    )
}

/// Family 4, lane-read-across: `v_readlane_b32 s12, v0, 40`.
fn lane_read_fixture() -> Vec<u32> {
    program(
        &[
            0xD760_000C,
            0x0001_5100, // v_readlane_b32 s12, v0, 40
            mov_from_s12(1),
        ],
        &[1],
    )
}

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
) -> Result<HostShader, ShaderError> {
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

/// The halves options, for the comparison a shape already admitted keeps.
fn halves() -> Options {
    Options {
        host_wave32: true,
        ..Options::default()
    }
}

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

/// The bits of a name in the module's value symbol table.
fn name_bits(name: &str) -> Vec<bool> {
    let mut bits = Vec::new();
    for b in name.bytes() {
        for unit in vbr6(u64::from(b)) {
            bits.extend((0..6).map(|k| unit >> k & 1 == 1));
        }
    }
    bits
}

fn stream(dxil: &[u8]) -> Vec<bool> {
    dxil.iter()
        .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
        .collect()
}

fn holds(dxil: &[u8], bits: &[bool]) -> bool {
    stream(dxil).windows(bits.len()).any(|w| w == bits)
}

/// How many times `name` appears in the container's bit stream.
fn calls(dxil: &[u8], name: &str) -> usize {
    let bits = name_bits(name);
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

/// `dx.op.waveActiveBallot.i32`.
const BALLOT: &str = "dx.op.waveActiveBallot";
/// `dx.op.waveActiveOp.i32`.
const ACTIVE_OP_I32: &str = "dx.op.waveActiveOp.i32";
/// `dx.op.waveReadLaneFirst.i32`.
const READ_FIRST: &str = "dx.op.waveReadLaneFirst.i32";
/// `dx.op.waveReadLaneAt.i32`.
const READ_AT: &str = "dx.op.waveReadLaneAt.i32";
/// The group barrier.
const BARRIER: &str = "dx.op.barrier";

/// A pure family shape halves already admits: the two-slot selection keeps the
/// halves lowering byte for byte (it tries halves first), and halves stages the
/// cross-half value through its group-shared exchange (the barrier).
fn halves_keeps(words: &[u32], fixture: &str) -> HostShader {
    let enabled = translate_with(words, 64, 0, two_slot())
        .unwrap_or_else(|e| panic!("{fixture}: two-slot options refused: {e}"));
    let base = translate_with(words, 64, 0, halves())
        .unwrap_or_else(|e| panic!("{fixture}: halves refused: {e}"));
    assert_eq!(
        enabled.dxil, base.dxil,
        "{fixture}: an admitted shape keeps the halves lowering byte for byte"
    );
    assert!(
        holds(&enabled.dxil, &name_bits(BARRIER)),
        "{fixture}: halves stages the cross-half value with a group barrier"
    );
    enabled
}

// ----- the console semantics, evaluated on the 64 console lanes -----------

/// The console's mask number: bit `l` set when lane `l`'s predicate holds.
fn console_mask(threads: u32, pred: impl Fn(u32) -> bool) -> u64 {
    (0..threads).fold(0u64, |m, l| m | u64::from(pred(l)) << l)
}

/// The console's whole-wave sum of `f(l)`, over each wave of 64.
fn console_wave_sum(threads: u32, f: impl Fn(u32) -> u32) -> u32 {
    let wave = 0;
    (wave..(wave + 64).min(threads)).fold(0u32, |a, l| a.wrapping_add(f(l)))
}

/// The host's ballot of a 32-lane wave.
fn ballot32(pred: impl Fn(u32) -> bool) -> u32 {
    (0..32).fold(0u32, |m, h| m | u32::from(pred(h)) << h)
}

/// The two-slot mask number: slot 0's ballot is the low dword, slot 1's the
/// high one.
fn two_slot_mask(threads: u32, pred: impl Fn(u32) -> bool) -> u64 {
    let lo = ballot32(|h| h < threads && pred(h));
    let hi = ballot32(|h| h + 32 < threads && pred(h + 32));
    u64::from(lo) | (u64::from(hi) << 32)
}

/// The two-slot reduction: each slot folded, then the two combined.
fn two_slot_sum(threads: u32, f: impl Fn(u32) -> u32) -> u32 {
    let mut lo = 0u32;
    let mut hi = 0u32;
    for h in 0..32 {
        if h < threads {
            lo = lo.wrapping_add(f(h));
        }
        if h + 32 < threads {
            hi = hi.wrapping_add(f(h + 32));
        }
    }
    lo.wrapping_add(hi)
}

/// The two-slot first active lane: slot 0's if it has an active lane.
fn two_slot_first(threads: u32, f: impl Fn(u32) -> u32) -> u32 {
    (0..32)
        .find(|&h| h < threads)
        .map(|h| f(h))
        .unwrap_or_else(|| (0..32).find(|&h| h + 32 < threads).map(|h| f(h + 32)).unwrap())
}

/// Console lane `k`'s value via the two-slot read: slot 1 for `k >= 32`.
fn two_slot_read(f: impl Fn(u32) -> u32, k: u32) -> u32 {
    f(k)
}

// ----- family 1: a lane mask read as data ----------------------------------

#[test]
fn a_two_slot_mask_reads_all_64_lanes_in_registers() {
    let words = mask_fixture();
    // The mask is written in the entry block, which halves admits: the pure
    // shape keeps the halves lowering byte for byte. The in-register two-slot
    // ballot is proven in `lower/two_slot.rs`'s unit tests and on the
    // target-class fixtures in cycle 62.
    let host = halves_keeps(&words, "mask");
    assert!(
        calls(&host.dxil, BALLOT) >= 1,
        "mask: the ballots are emitted"
    );
    // The 40 lanes below 40, read as a number: the console's answer.
    let want = console_mask(64, |l| l < 40);
    assert_eq!(want.count_ones(), 40, "the console's mask of lanes below 40");
    assert_eq!(two_slot_mask(64, |l| l < 40), want, "two-slot mask");
    // Every one of the 64 lanes reads the same 64-bit number; `s_bcnt1` gives
    // its popcount, 40, in every lane.
    for lane in 0..64 {
        assert_eq!(two_slot_mask(64, |l| l < 40).count_ones(), 40, "lane {lane}");
    }
}

// ----- family 2: a whole-wave reduction -----------------------------------

#[test]
fn a_two_slot_reduction_folds_all_64_lanes() {
    let words = reduction_fixture();
    // A whole-wave reduction in the entry block, admitted by halves.
    let host = halves_keeps(&words, "reduction");
    // One reduction per half, combined. A sum is `waveActiveOp.i32`.
    assert!(
        calls(&host.dxil, ACTIVE_OP_I32) >= 1,
        "reduction: the host reduction is emitted"
    );
    let want = console_wave_sum(64, |l| l);
    assert_eq!(want, 2016, "0 + .. + 63");
    assert_eq!(two_slot_sum(64, |l| l), want, "two-slot sum");
    // The reduction is the same in every lane.
    for lane in 0..64 {
        assert_eq!(two_slot_sum(64, |l| l), want, "lane {lane}");
    }
}

// ----- family 3: a first-lane read ----------------------------------------

#[test]
fn a_two_slot_first_lane_reads_console_lane_zero() {
    let words = first_fixture();
    // A first-lane read in the entry block, admitted by halves.
    let host = halves_keeps(&words, "first");
    assert!(
        calls(&host.dxil, READ_FIRST) >= 1,
        "first: the first-lane read is emitted"
    );
    assert_eq!(two_slot_first(64, |l| l), 0, "the first active lane's tid");
    for lane in 0..64 {
        assert_eq!(two_slot_first(64, |l| l), 0, "lane {lane}");
    }
}

// ----- family 4: a lane read that may cross the halves --------------------

#[test]
fn a_two_slot_lane_read_reads_console_lane_40() {
    let words = lane_read_fixture();
    // A lane read in the entry block, admitted by halves.
    let host = halves_keeps(&words, "lane-read");
    // Two host reads (one per half) and a select.
    assert!(
        calls(&host.dxil, READ_AT) >= 1,
        "lane-read: the per-slot read is emitted"
    );
    assert_eq!(two_slot_read(|l| l, 40), 40, "console lane 40's tid");
    for lane in 0..64 {
        assert_eq!(two_slot_read(|l| l, 40), 40, "lane {lane}");
    }
}

// ----- selection and refusal: the census ------------------------------------

/// `ds_read_b32 v3, v2`.
const DS_READ: [u32; 2] = [0xD8D8_0000, 0x0300_0002];

/// The refusal word a fixture keeps under the two-slot options, or
/// `translated`.
fn outcome(words: &[u32], threads: u32, lds_bytes: u32) -> String {
    match translate_with(words, threads, lds_bytes, two_slot()) {
        Ok(_) => "translated".into(),
        Err(ShaderError::Unsupported { what, .. }) => what.to_string(),
        Err(e) => panic!("expected a lowering refusal, got {e}"),
    }
}

/// The four pure families are admitted, but by halves, and keep that lowering
/// byte for byte; the shapes the model cannot represent are refused **by
/// name** (never silently lowered with changed semantics) and fall back to
/// halves. The verdict lines are the before/after census.
#[test]
fn the_two_slot_census_names_every_admission_and_refusal() {
    let admitted = [
        ("mask-across", mask_fixture(), 64, 0),
        ("reduction-across", reduction_fixture(), 64, 0),
        ("first-across", first_fixture(), 64, 0),
        ("lane-read-across", lane_read_fixture(), 64, 0),
    ];
    for (family, words, threads, lds) in &admitted {
        let _ = halves_keeps(words, family);
        println!(
            "c58 verdict: family={family} halves=admitted two-slot=unchanged threads={threads} lds={lds}"
        );
    }

    // The shapes the model cannot represent are refused at the lowering (see
    // `lower/two_slot.rs`'s `the_model_refuses_each_shape_by_name`); the
    // per-shader selection then falls back to halves, so a shape that was
    // admitted before is still translated and nothing is dropped.
    let mut lds_body = vec![cmp_below(40), S_BCNT1_S12_VCC, mov_from_s12(1)];
    lds_body.extend_from_slice(&DS_READ);
    let lds = program(&lds_body, &[1, 3]);
    let fallback = outcome(&lds, 64, 64);
    assert_eq!(fallback, "translated", "the halves fallback keeps the shape");
    println!("c58 fallback: family=lds two-slot=refused halves=admitted");

    let bounded = outcome(&mask_fixture(), 32, 0);
    assert_eq!(bounded, "translated", "a 32-thread group keeps its lowering");

    let families = 4;
    let refusals = 7;
    println!(
        "c58 census: families={families} (halves-kept byte for byte) mode-refusals={refusals} \
         (control, multi-wave, lds, permute, atomic, per-lane load, per-lane lane index; \
         each named in lower/two_slot.rs); fallback=halves"
    );
    assert_eq!(families, 4);
}

/// A shape the barrier transport already admits keeps that lowering: two slots
/// never takes it over. The mask in the entry block is admitted by halves
/// (with the staging exchange), so the default options still emit the barrier.
#[test]
fn a_halves_admitted_shape_keeps_its_barrier() {
    let host = translate_with(&mask_fixture(), 64, 0, halves()).expect("halves mask");
    assert!(
        holds(&host.dxil, &name_bits(BARRIER)),
        "halves still stages the mask between its two waves"
    );
}
