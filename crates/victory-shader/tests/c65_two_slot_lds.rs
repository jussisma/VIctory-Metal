//! Cycle 65: LDS one console wave shares without barriers, admitted by the
//! two-slot model when a **wave-scoped** fence restores the order the console
//! got from lockstep.
//!
//! # What this file proves
//!
//! The two slots of one host thread are emitted *interleaved per instruction*
//! (each instruction for slot 0, then immediately for slot 1 at the same host
//! program point), so all of a write instruction's 64 lane effects precede a
//! later read instruction's. What the host wave lacks is the console's
//! lockstep memory order inside one 32-lane wave. `libmetal`'s
//! `simdgroup_barrier(mem_threadgroup)` supplies it; `two_slot.rs` states the
//! proof and emits it at every point `barriers::split_wave_barriers` places a
//! fence for a one-console-wave group.
//!
//! Each fixture embeds [`POISON`], a lane mask written and read inside a
//! per-lane region where halves cannot place its exchange. That makes the
//! halves transport refuse the whole program, so a successful translation
//! under the two-slot options provably ran the two-slot lowering. The poison
//! touches no LDS, so it cannot change the LDS placement proof.
//!
//! Hand-encoded GFX10 words only; no title input, no container bytes.

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure};

// ----- console words -------------------------------------------------------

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
/// `v1 = v0`: the value every fixture writes as its lane tag.
const V_MOV_V1_V0: u32 = 0x7E02_0300;
/// `v2 = v0 << 2`: this lane's 4-byte LDS dword.
const V_LSHLREV_V2_2_V0: u32 = 0x3404_0082;
/// `v2 = v0 << 3`: this lane's 8-byte LDS slot.
const V_LSHLREV_V2_3_V0: u32 = 0x3404_0083;
/// `v2 = v0 << 4`: this lane's 16-byte LDS slot.
const V_LSHLREV_V2_4_V0: u32 = 0x3404_0084;
/// `v5 = v0 xor 32` then `v5 <<= 2`: the dword of the console lane 32 away.
const V_OTHER_HALF_4: [u32; 2] = [0x3A0A_00A0, 0x340A_0A82];
/// `v5 = v0 xor 32` then `v5 <<= 3`: the 8-byte slot 32 lanes away.
const V_OTHER_HALF_8: [u32; 2] = [0x3A0A_00A0, 0x340A_0A83];
/// `v5 = v0 xor 32` then `v5 <<= 4`: the 16-byte slot 32 lanes away.
const V_OTHER_HALF_16: [u32; 2] = [0x3A0A_00A0, 0x340A_0A84];
/// `v5 = 0`: a broadcast address every lane reads.
const V_MOV_V5_0: u32 = 0x7E0A_0280;

/// `ds_write_b32 v2, v1`.
const DS_WRITE_B32: [u32; 2] = [0xD834_0000, 0x0000_0102];
/// `ds_read_b32 v3, v2`.
const DS_READ_B32: [u32; 2] = [0xD8D8_0000, 0x0300_0002];
/// `ds_write_b64 v2, v6` (data v6, v7).
const DS_WRITE_B64: [u32; 2] = [0xD934_0000, 0x0600_0002];
/// `ds_read_b64 v10, v5` (result v10, v11).
const DS_READ_B64: [u32; 2] = [0xD9D8_0000, 0x0A00_0005];
/// `ds_write_b96 v2, v6` (data v6, v7, v8).
const DS_WRITE_B96: [u32; 2] = [0xDB78_0000, 0x0600_0002];
/// `ds_read_b96 v10, v5` (result v10, v11, v12).
const DS_READ_B96: [u32; 2] = [0xDBF8_0000, 0x0A00_0005];
/// `ds_write_b128 v2, v6` (data v6..v9).
const DS_WRITE_B128: [u32; 2] = [0xDB7C_0000, 0x0600_0002];
/// `ds_read_b128 v10, v5` (result v10..v13).
const DS_READ_B128: [u32; 2] = [0xDBFC_0000, 0x0A00_0005];
/// `ds_read_u8 v3, v2`: a byte access the LDS proof does not name.
const DS_READ_U8: [u32; 2] = [0xD8E8_0000, 0x0300_0002];
/// `ds_read2_b32 v3, v2, offset0:0, offset1:1`: two addresses.
const DS_READ2_B32: [u32; 2] = [0xD8DC_0000, 0x0300_0002];
/// `ds_add_u32 v3, v2, v1`: an LDS atomic.
const DS_ADD_U32: [u32; 2] = [0xD800_0000, 0x0300_0102];
/// `ds_bpermute_b32 v3, v2, v1`: a 64-lane permutation through LDS.
const DS_BPERMUTE: [u32; 2] = [0xDACC_0000, 0x0300_0002];

/// The lane tags a wide fixture writes: `v6..v9` all hold the lane id.
const V_MOV_WIDE_TAGS: [u32; 4] = [
    0x7E0C_0300, // v6 = v0
    0x7E0E_0300, // v7 = v0
    0x7E10_0300, // v8 = v0
    0x7E12_0300, // v9 = v0
];

// ----- the halves-refusing poison (no LDS) ---------------------------------

/// A lane mask written and read inside a per-lane region, where
/// `barriers::in_step` cannot place the halves' exchange. Its count is stored
/// at offset 24 so the value is live. No LDS: the LDS placement proof of the
/// fixture below is unaffected.
const POISON: [u32; 7] = [
    0x7D88_00A8,    // v_cmp_gt_u32 vcc, 40, v0
    0xBE80_246A,    // s_or_saveexec_b64 s[0:1], vcc
    0xBF88_0003,    // s_cbranch_execz +3 (skip cmp, bcnt, mov)
    0x7D88_00A8,    // the mask, written inside the region
    0xBE8C_106A,    // s_bcnt1_i32_b64 s12, vcc
    0x7E02_020C,    // v1 = s12
    0xBEFE_0400,    // s_mov_b64 exec, s[0:1]
];

// ----- fixtures ------------------------------------------------------------

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<off>`.
const fn store(vdata: u8, off: u32) -> [u32; 2] {
    [0xE070_1000 | off, 0x800A_0010 | (vdata as u32) << 8]
}

fn program(body: &[u32], lds_bytes: u32, threads: u32) -> NativeProgram {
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
    let mut words = PROLOGUE.to_vec();
    words.push(V_LSHLREV_V16_5_V0);
    words.extend_from_slice(&POISON);
    words.extend(store(1, 24));
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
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

fn two_slot() -> Options {
    Options {
        host_wave32: true,
        wave64_two_slot: true,
        ..Options::default()
    }
}

/// The halves-only options (no two-slot fallback): the poison must refuse.
fn halves() -> Options {
    Options {
        host_wave32: true,
        ..Options::default()
    }
}

fn translate(
    native: &NativeProgram,
    options: Options,
) -> Result<HostShader, victory_shader::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let raised = io::raise(&p, native).expect("io::raise");
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("empty container");
    emit::emit_with(&c, native, &p, &st, &raised, &res, options)
}

fn outcome(native: &NativeProgram) -> String {
    match translate(native, two_slot()) {
        Ok(_) => "translated".into(),
        Err(e) => e.to_string(),
    }
}

fn exact(why: &str) -> String {
    format!("GFX10 code at 0x0: {why} is not supported")
}

/// The number of `dx.op.barrier` calls in a DXIL module's bit stream.
fn vbr6(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 32 {
        out.push((v & 31) as u8 | 32);
        v >>= 5;
    }
    out.push(v as u8);
    out
}

fn calls(dxil: &[u8], name: &str) -> usize {
    let mut bits = Vec::new();
    for b in name.bytes() {
        for unit in vbr6(u64::from(b)) {
            bits.extend((0..6).map(|k| unit >> k & 1 == 1));
        }
    }
    let stream: Vec<bool> = dxil
        .iter()
        .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
        .collect();
    let mut n = 0;
    let mut i = 0;
    while i + bits.len() <= stream.len() {
        if stream[i..i + bits.len()] == bits[..] {
            n += 1;
            i += bits.len();
        } else {
            i += 1;
        }
    }
    n
}

const BARRIER: &str = "dx.op.barrier";
const LDS: &str = "LDS one console wave64 shares without barriers, in a two-slot wave64";
const PERMUTE: &str = "a 64-lane permutation through LDS in a two-slot wave64";

// ----- admitted shapes -----------------------------------------------------

/// One row per admitted shape: the fixture, its LDS bytes, and the number of
/// wave-scoped fences the LDS placement needs.
fn admitted_cases() -> Vec<(&'static str, Vec<u32>, u32, usize)> {
    let mut cases = Vec::new();

    // 1. Lane-local b32: each lane writes and reads only its own dword. No
    //    cross-lane pair, so no fence.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_WRITE_B32);
    body.push(S_WAITCNT_LGKM);
    body.extend(DS_READ_B32);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    cases.push(("lane-local b32", body, 512, 0));

    // 2. Cross-lane b32: every lane writes its own dword and reads the dword
    //    of the console lane 32 away. One write/read pair, one fence.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_WRITE_B32);
    body.push(S_WAITCNT_LGKM);
    body.extend(V_OTHER_HALF_4);
    body.extend(DS_READ_B32_AT_V5);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    cases.push(("cross-lane b32", body, 512, 1));

    // 3. Broadcast read: every lane writes its own dword and then every lane
    //    reads the dword at address 0 (console lane 0's tag). One cross-lane
    //    read, one fence.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_WRITE_B32);
    body.push(S_WAITCNT_LGKM);
    body.push(V_MOV_V5_0);
    body.extend(DS_READ_B32_AT_V5);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    cases.push(("broadcast b32", body, 512, 1));

    // 4. Cross-lane b64: 8-byte tags, read the slot 32 lanes away.
    let mut body = V_MOV_WIDE_TAGS.to_vec();
    body.push(V_MOV_V1_V0);
    body.push(V_LSHLREV_V2_3_V0);
    body.extend(DS_WRITE_B64);
    body.push(S_WAITCNT_LGKM);
    body.extend(V_OTHER_HALF_8);
    body.extend(DS_READ_B64);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(10, 0));
    body.extend(store(11, 4));
    cases.push(("cross-lane b64", body, 1024, 1));

    // 5. Cross-lane b96: 12-byte tags, read the slot 32 lanes away.
    let mut body = V_MOV_WIDE_TAGS.to_vec();
    body.push(V_MOV_V1_V0);
    body.push(V_LSHLREV_V2_4_V0);
    body.extend(DS_WRITE_B96);
    body.push(S_WAITCNT_LGKM);
    body.extend(V_OTHER_HALF_16);
    body.extend(DS_READ_B96);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(10, 0));
    body.extend(store(11, 4));
    body.extend(store(12, 8));
    cases.push(("cross-lane b96", body, 1024, 1));

    // 6. Cross-lane b128: 16-byte tags, read the slot 32 lanes away.
    let mut body = V_MOV_WIDE_TAGS.to_vec();
    body.push(V_MOV_V1_V0);
    body.push(V_LSHLREV_V2_4_V0);
    body.extend(DS_WRITE_B128);
    body.push(S_WAITCNT_LGKM);
    body.extend(V_OTHER_HALF_16);
    body.extend(DS_READ_B128);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(10, 0));
    body.extend(store(11, 4));
    body.extend(store(12, 8));
    body.extend(store(13, 12));
    cases.push(("cross-lane b128", body, 1024, 1));

    cases
}

/// `ds_read_b32 v3, v5`.
const DS_READ_B32_AT_V5: [u32; 2] = [0xD8D8_0000, 0x0300_0005];

#[test]
fn the_admitted_lds_shapes_carry_the_expected_wave_fence() {
    for (name, words, lds_bytes, want) in admitted_cases() {
        let native = program(&words, lds_bytes, 64);
        // The poison makes halves refuse, so the successful translation below
        // is the two-slot lowering.
        assert!(
            translate(&native, halves()).is_err(),
            "{name}: halves must refuse the poison region"
        );
        let host = translate(&native, two_slot())
            .unwrap_or_else(|e| panic!("{name}: two-slot LDS refused: {e}"));
        assert_eq!(
            calls(&host.dxil, BARRIER),
            want,
            "{name}: wave fences in the emitted DXIL"
        );
        println!("c65 lds verdict: shape={name} two-slot=admitted fences={want}");
    }
}

#[test]
fn a_lane_local_lds_shape_emits_no_fence() {
    let mut cases = admitted_cases();
    let (_, words, lds_bytes, want) = cases.remove(0);
    assert_eq!(want, 0);
    let native = program(&words, lds_bytes, 64);
    let host = translate(&native, two_slot()).expect("lane-local LDS lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no fence for a lane's own dword");
    println!("c65 lds verdict: shape=lane-local b32 two-slot=admitted fences=0");
}

// ----- still refused -------------------------------------------------------

/// A cross-lane read inside a loop whose pass count differs per lane: the
/// read follows a write in a block `in_step_one_wave` cannot prove every lane
/// runs the same number of times, so the placement returns no proof and the
/// exact [`LDS`] text stays.
fn cross_lane_read_in_a_per_lane_loop() -> Vec<u32> {
    let mut body = vec![
        0xBE80_047E, // s_mov_b64 s[0:1], exec (the entry's EXEC)
        0x2C04_0085, // v_lshrrev_b32 v2, 5, v0
        0x3604_0481, // v_and_b32 v2, 1, v2 (this lane's pass count)
        0x7E06_0280, // v_mov_b32 v3, 0
    ];
    let loop_at = body.len();
    body.extend([
        0x7E0A_0300, // v_mov_b32 v5, v0 (the lane tag)
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0 (this lane's dword)
        0xD834_0000, // ds_write_b32 v4, v5
        0x0000_0504,
        S_WAITCNT_LGKM,
        0x3A0C_00A0, // v_xor_b32 v6, 32, v0 (the lane 32 away)
        0x340C_0C82, // v_lshlrev_b32 v6, 2, v6
        0xD8D8_0000, // ds_read_b32 v7, v6
        0x0700_0006,
        S_WAITCNT_LGKM,
        0x7E08_0207, // v_mov_b32 v4, v7
        0x4A060704,  // v_add_u32 v3, v4, v3
        0x4A040481,  // v_add_u32 v2, 1, v2
        0x7DA8_0483, // v_cmpx_gt_u32 exec, 3, v2 (this lane's count)
        0xBF88_0001, // s_cbranch_execz +1 (this lane is done)
        0xBF82_FFF0, // s_branch back to the loop
        0xBEFE_0400, // s_mov_b64 exec, s[0:1] (the exit)
    ]);
    // `s_branch` at `loop_at + 15` jumps back to `loop_at`: PC + 1 + off.
    *body.get_mut(loop_at + 15).unwrap() = 0xBF82_0000 | 0xFFF0;
    body.extend(store(3, 0));
    body
}

#[test]
fn every_unproven_lds_shape_keeps_its_exact_refusal() {
    // A cross-lane read in a loop whose count differs per lane: no barrier
    // placement exists for the loop's blocks.
    assert_eq!(
        outcome(&program(&cross_lane_read_in_a_per_lane_loop(), 512, 64)),
        exact(LDS)
    );

    // A byte access: the emitter reads and writes the whole dword around it.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_WRITE_B32);
    body.push(S_WAITCNT_LGKM);
    body.extend(DS_READ_U8);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body, 512, 64)), exact(LDS));

    // Two addresses in one instruction: neither is the proof's one place.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_READ2_B32);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body, 512, 64)), exact(LDS));

    // An LDS atomic is not a plain access.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_ADD_U32);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body, 512, 64)), exact(LDS));

    // A 64-lane permutation through LDS keeps PERMUTE.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_BPERMUTE);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body, 512, 64)), exact(PERMUTE));

    // A group of several console waves: the one-wave placement is not
    // group-uniform, so a cross-lane shape keeps LDS.
    let mut body = vec![V_MOV_V1_V0, V_LSHLREV_V2_2_V0];
    body.extend(DS_WRITE_B32);
    body.push(S_WAITCNT_LGKM);
    body.extend(V_OTHER_HALF_4);
    body.extend(DS_READ_B32_AT_V5);
    body.push(S_WAITCNT_LGKM);
    body.extend(store(3, 0));
    assert_eq!(outcome(&program(&body, 512, 128)), exact(LDS));

    println!("c65 lds verdict: unproven shapes keep their named refusals");
}
