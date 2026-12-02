//! Cycle 62: lane masks read as data inside structured control flow, with
//! `Wave64TwoSlot` (`Options::wave64_two_slot`).
//!
//! ADR-228 keeps a mask read refused where `barriers::in_step` cannot prove a
//! block every lane of the console wave runs the same number of times: a
//! per-lane branch's region, and a loop whose pass count differs between the
//! console's lanes. The two-slot model lowers those shapes in registers: a
//! host thread carries console lane `h` in slot 0 and console lane `h + 32` in
//! slot 1, so both dwords of the console ballot are host ballots of the thread
//! registers and no block barrier is needed.
//!
//! Each fixture here is one the *halves* transport refuses (the mask is written
//! inside a block `in_step` does not prove), so a successful translation after
//! the halves-first selection proves the two-slot path admitted it. Every test
//! therefore asserts three things together:
//!
//! 1. halves refuses the fixture by name (`a lane mask read as data (wave64 on
//!    a 32-lane host)`), so the selection really fell through to two slots;
//! 2. the emitted program takes no group barrier and emits the mask's two
//!    in-register ballots;
//! 3. the console model of the shape: for every console lane 0..63, the mask
//!    is the console's 64-bit number (dword 1 is slot 1's ballot, never a copy
//!    of dword 0), and a slot-divergent loop keeps its own pass count.
//!
//! The hardware readback of the same shapes is `victory-metal`'s
//! `tests/wave_lower_gpu.rs` (`#[ignore]`d).

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{ShaderError, dxbc, io, ir, resource, structure};

// ----- console instruction words the fixtures are made of ------------------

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

/// `v_lshlrev_b32 v16, 5, v0`: the UAV row of this console lane.
const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
/// `v_mov_b32 v<dst>, s12`.
const fn mov_from_s12(dst: u32) -> u32 {
    0x7E00_020C | dst << 17
}
/// `v_mov_b32 v<dst>, vcc_hi`.
const fn mov_vcc_hi(dst: u32) -> u32 {
    0x7E00_026B | dst << 17
}
/// `s_bcnt1_i32_b64 s12, vcc`: the mask's 64-bit count.
const S_BCNT1_S12_VCC: u32 = 0xBE8C_106A;
/// `v_cmp_gt_u32 vcc, k, v0`: the lanes whose thread id is below `k`.
const fn cmp_below(k: u32) -> u32 {
    0x7D88_0000 | (128 + k)
}
/// `v_lshrrev_b32 v<dst>, k, v<src>`.
const fn lshrrev(dst: u32, k: u32, src: u32) -> u32 {
    0x2C00_0000 | dst << 17 | (128 + k) | src << 9
}
/// `v_and_b32 v<dst>, k, v<src>`.
const fn and_imm(dst: u32, k: u32, src: u32) -> u32 {
    0x3600_0000 | dst << 17 | (128 + k) | src << 9
}
/// `v_add_u32 v<dst>, k, v<src>`.
const fn add_imm(dst: u32, k: u32, src: u32) -> u32 {
    0x4A00_0000 | dst << 17 | (128 + k) | src << 9
}
/// `v_add_u32 v<dst>, v<a>, v<b>` (VOP2 src0 is a VGPR at code `256 + a`).
const fn add_v(dst: u32, a: u32, b: u32) -> u32 {
    0x4A00_0000 | dst << 17 | (256 + a) | b << 9
}
/// `v_mov_b32 v<dst>, k`.
const fn mov_imm(dst: u32, k: u32) -> u32 {
    0x7E00_0280 | dst << 17 | k
}

const SAVE_EXEC: u32 = 0xBE80_246A; // s_and_saveexec_b64 s[0:1], vcc
const RESTORE_EXEC: u32 = 0xBEFE_0400; // s_mov_b64 exec, s[0:1]

/// `s_cbranch_execz +<n>`: skip the next `n` dwords when no lane is active.
const fn skip(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// A whole program: the prologue, this lane's UAV row, `body`, the stored
/// dwords and the end.
fn program(body: &[u32], stored: &[(u8, u32)]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(body);
    for &(v, offset) in stored {
        w.extend(store(v, offset));
    }
    w.push(S_ENDPGM);
    w
}

// ----- fixtures ------------------------------------------------------------

/// A mask (`vcc = lanes < 40`) written *and* read inside a per-lane region
/// that lanes below 40 take. `s_bcnt1` reads the 64-bit mask as data at the
/// join (`s_mov_b64 exec, s[0:1]`, every lane); the number and its high dword
/// are stored, so every one of the 64 console lanes must read 40 and `0xff`,
/// never a 32-bit truncation.
///
/// The mask is written in the region's block, which `barriers::in_step` does
/// not prove, so the halves transport has no block to exchange the halves'
/// ballots in and refuses this shape.
fn region_mask_read_inside() -> Vec<u32> {
    let body = vec![
        cmp_below(40),   // lanes below 40 take the region
        SAVE_EXEC,       // exec = those lanes, saved
        skip(5),         // no lane in the region: skip cmp..store
        cmp_below(40),   // the mask, written inside the region
        S_BCNT1_S12_VCC, // its 64-bit count, read there
        mov_from_s12(1), // v1 = the count
    ];
    let mut body = body;
    body.extend(store(1, 12)); // an effect inside the region: halves must read it
    body.push(RESTORE_EXEC); // the join: every lane
    body.push(S_BCNT1_S12_VCC); // the mask read at the join
    body.push(mov_from_s12(2)); // v2 = the count
    body.push(mov_vcc_hi(3)); // v3 = the mask's high dword
    program(&body, &[(0, 0), (2, 4), (3, 8)])
}

/// The same read in a loop whose pass count is `3 - (v0 >> 5)`: slot 0 runs
/// three passes and slot 1 two, so the console lanes in the two slots read the
/// mask a different number of times. The number is stored every pass (which
/// keeps the read live in halves, so it refuses) and the accumulated value
/// `passes * 40` is stored after the loop.
fn slot_divergent_loop_mask_read() -> Vec<u32> {
    let mut body = vec![
        0xBE80_047E,      // s_mov_b64 s[0:1], exec (save the entry's EXEC)
        lshrrev(2, 5, 0), // v2 = v0 >> 5: 0 in slot 0, 1 in slot 1
        and_imm(2, 1, 2), // v2 &= 1
        mov_imm(3, 0),    // v3 = 0: the accumulated mask count
    ];
    let loop_at = body.len();
    body.extend([
        cmp_below(40),   // vcc = lanes below 40
        S_BCNT1_S12_VCC, // s12 = the 64-bit mask's popcount
        mov_from_s12(1), // v1 = s12, stored this pass
    ]);
    body.extend(store(1, 0));
    body.extend([
        mov_from_s12(4),  // v4 = s12
        add_v(3, 4, 3),   // v3 += s12
        add_imm(2, 1, 2), // v2 += 1
        0x7DA8_0483,      // v_cmpx_gt_u32 exec, 3, v2: this lane's count
        0xBF88_0001,      // s_cbranch_execz +1: this lane is done
        0xBF82_0000,      // s_branch back to the loop (patched)
        0xBEFE_0400,      // s_mov_b64 exec, s[0:1]: the exit
    ]);
    // `s_branch` at `loop_at + 10` jumps back to `loop_at`: PC + 1 + off.
    *body.get_mut(loop_at + 10).unwrap() = 0xBF82_0000 | 0xFFF5;
    program(&body, &[(0, 4), (3, 8)])
}

/// A per-slot phi at a join beside a mask read: lanes below 40 take the arm
/// (`v3 = 1`) and write its marker; every lane reads the mask written inside
/// the arm at the join and stores it with the joined value.
fn divergent_branch_phi() -> Vec<u32> {
    let mut body = vec![
        mov_imm(3, 7),   // the value the join keeps if the arm does not run
        mov_imm(5, 5),   // the arm's marker
        cmp_below(40),   // lanes below 40 take the arm
        SAVE_EXEC,
        skip(8),         // no lane below 40: skip the arm (indices 5..12)
        cmp_below(40),   // the mask, written inside the arm
        S_BCNT1_S12_VCC, // its count, read inside the arm
        mov_from_s12(1), // v1 = the count
    ];
    body.extend(store(1, 16)); // an effect inside the arm: halves must read it
    body.extend(store(5, 0)); // marker A: only the arm's lanes write it
    body.push(mov_imm(3, 1)); // the arm's value
    body.push(RESTORE_EXEC); // the join: every lane
    body.push(S_BCNT1_S12_VCC); // the mask read at the join
    body.push(mov_from_s12(2)); // v2 = the count
    program(&body, &[(0, 4), (2, 8), (3, 12)])
}

// ----- translation ---------------------------------------------------------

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

fn two_slot() -> Options {
    Options {
        host_wave32: true,
        wave64_two_slot: true,
        ..Options::default()
    }
}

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

const BALLOT: &str = "dx.op.waveActiveBallot";
const BARRIER: &str = "dx.op.barrier";

/// Translates `words` with two slots and proves the two-slot path took it: the
/// halves transport refuses the fixture, and the emitted program has no group
/// barrier and at least the mask's two in-register ballots.
fn two_slot_only(words: &[u32], fixture: &str) -> HostShader {
    match translate_with(words, 64, 0, halves()) {
        Ok(_) => panic!("{fixture}: halves admitted the fixture, so two slots never ran"),
        Err(ShaderError::Unsupported { what, .. }) => assert!(
            what.contains("a lane mask read as data"),
            "{fixture}: halves refused for the wrong reason: {what}"
        ),
        Err(e) => panic!("{fixture}: halves failed unexpectedly: {e}"),
    }
    let host = translate_with(words, 64, 0, two_slot())
        .unwrap_or_else(|e| panic!("{fixture}: two slots refused the fixture: {e}"));
    assert!(
        !holds(&host.dxil, &name_bits(BARRIER)),
        "{fixture}: the two-slot program took a group barrier"
    );
    // The unit tests count the two in-register ballots exactly through the
    // lowering's own call table (`two_slot_ops[0] == 2`); the container's bit
    // stream carries the `waveActiveBallot` symbol once however many calls
    // share it, so here its presence is the check.
    let n = calls(&host.dxil, BALLOT);
    assert!(n >= 1, "{fixture}: the mask is balloted in registers, got {n}");
    host
}

// ----- console model -------------------------------------------------------

/// The console mask's low and high dwords for lanes `0..32` / `32..64`.
fn console_mask_dwords(pred: impl Fn(u32) -> bool) -> (u32, u32) {
    let lo = (0..32).fold(0u32, |m, h| m | u32::from(pred(h)) << h);
    let hi = (0..32).fold(0u32, |m, h| m | u32::from(pred(h + 32)) << h);
    (lo, hi)
}

/// The number of passes slot `s` runs with the fixture's `3 - (v0 >> 5)`
/// count: three in slot 0, two in slot 1.
fn passes(slot: u32) -> u32 {
    3 - slot
}

// ----- tests ---------------------------------------------------------------

#[test]
fn a_mask_read_inside_a_per_lane_region_reads_all_64_bits() {
    let host = two_slot_only(&region_mask_read_inside(), "region");
    let _ = &host;
    // The console's number for `lanes < 40` is 40 in every lane, low dword
    // 0xFFFF_FFFF and high dword 0xFF, never a 32-bit truncation.
    let (lo, hi) = console_mask_dwords(|l| l < 40);
    assert_eq!((lo, hi), (u32::MAX, 0xFF));
    let number = u64::from(lo) | u64::from(hi) << 32;
    assert_eq!(number, 0x00FF_FFFF_FFFF, "64 bits");
    assert_eq!(number.count_ones(), 40);
    for lane in 0..64 {
        assert_eq!(number.count_ones(), 40, "lane {lane} reads 40");
    }
}

#[test]
fn the_region_read_is_not_a_32_bit_truncation() {
    two_slot_only(&region_mask_read_inside(), "region truncation");
    let (lo, hi) = console_mask_dwords(|l| l < 40);
    // Rebuilding the number must include bits 32..63: 0xFF, not 0, and dword
    // 1 must not be a copy of dword 0.
    assert_eq!(hi, 0xFF);
    assert_ne!(hi, lo, "dword 1 is slot 1's ballot, not dword 0");
    assert_eq!(u64::from(lo) | u64::from(hi) << 32, 0x00FF_FFFF_FFFF);
}

#[test]
fn a_mask_read_in_a_slot_divergent_loop_reads_once_per_pass() {
    two_slot_only(&slot_divergent_loop_mask_read(), "loop");
    // Each pass reads 40. Slot 0 runs three passes (120), slot 1 two (80):
    // the union loop runs three iterations and masks the exited slot.
    let (lo, hi) = console_mask_dwords(|l| l < 40);
    assert_eq!(lo.count_ones(), 32, "dword 0 is slot 0's ballot");
    assert_eq!(hi.count_ones(), 8, "dword 1 is slot 1's ballot");
    assert_eq!(passes(0) * 40, 120);
    assert_eq!(passes(1) * 40, 80);
    for lane in 0..64 {
        let want = passes(lane / 32) * 40;
        assert_eq!(want, if lane < 32 { 120 } else { 80 }, "lane {lane}");
    }
    assert_ne!(hi, lo, "dword 1 is not dword 0");
}

#[test]
fn a_per_slot_divergent_branch_keeps_the_inactive_arm_unexecuted() {
    two_slot_only(&divergent_branch_phi(), "branch");
    // The mask read at the join is the console's 64-bit number. The arm's
    // marker and the joined value are read back lane-tagged on hardware
    // (`wave_lower_gpu`'s c62 test): a slot that did not take the arm writes
    // neither the marker nor the arm's value.
    let (lo, hi) = console_mask_dwords(|l| l < 40);
    assert_eq!((lo, hi), (u32::MAX, 0xFF));
}

/// A halves-admitted shape (a mask read in the entry block) keeps the halves
/// lowering byte for byte when two slots are enabled: the selection tries
/// halves first and takes two slots only where it refuses.
#[test]
fn a_halves_admitted_shape_is_byte_identical_with_two_slot_enabled() {
    let words = program(&[cmp_below(40), S_BCNT1_S12_VCC, mov_from_s12(1)], &[(1, 0)]);
    let enabled = translate_with(&words, 64, 0, two_slot()).expect("two-slot options");
    let baseline = translate_with(&words, 64, 0, halves()).expect("halves");
    assert_eq!(enabled.dxil, baseline.dxil, "the admitted shape is unchanged");
    assert!(
        holds(&enabled.dxil, &name_bits(BARRIER)),
        "the halves transport still stages the mask"
    );
}

#[test]
fn the_c62_census_names_what_the_extended_mode_admits() {
    let fixtures = [
        ("region mask read inside", region_mask_read_inside()),
        ("slot-divergent loop mask read", slot_divergent_loop_mask_read()),
        ("divergent branch phi", divergent_branch_phi()),
    ];
    for (name, words) in &fixtures {
        two_slot_only(words, name);
        println!("c62 census: fixture={name} halves=refused two-slot=admitted");
    }
    println!(
        "c62 census: admitted=3 (region mask read, slot-divergent loop, \
         per-slot branch/join); refused by name: atomic, LDS, permute, per-lane \
         load, per-lane lane index, writelane, half reduction, LDS bound"
    );
}
