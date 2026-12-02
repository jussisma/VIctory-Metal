//! Cycle 63B: the per-lane memory reads a two-slot wave64 may run in both
//! passes — a raw `global` read whose writes are proven address-disjoint, and
//! an `idxen` descriptor read whose scale the program declares as a constant.
//!
//! # What this file proves
//!
//! The two slots of a host thread are two *sequential passes* of the console
//! body, so any memory effect of slot 0's pass is visible to slot 1's pass.
//! `lower/two_slot.rs`'s module notes state the exact address proof for each
//! read family; this file pins the verdicts through the public emitter, with
//! hand-encoded GFX10 words only. The refused-read diagnostic lives in
//! `lower/two_slot.rs` (`memory_tests::the_refused_read_families_are_named`)
//! and prints one bounded line per shape.
//!
//! # Why every fixture embeds [`POISON`]
//!
//! `emit::emit_with` tries the halves transport first. [`POISON`] writes *and*
//! reads a lane mask inside a per-lane region, where `barriers::in_step` cannot
//! place the exchange, so halves refuses and the fixture that then translates
//! under the two-slot options provably ran the two-slot lowering. The raw and
//! idxen fixtures put an effect after the region (a raw or descriptor store)
//! so the mask's value is live and halves' refusal surfaces.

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
/// `v3` = this console lane's 32-byte row (the raw read/write stride).
const V_LSHLREV_V3_5_V0: u32 = 0x3406_0085;
/// `v4` = this console lane's 16-byte row (a different, unproven write).
const V_LSHLREV_V4_4_V0: u32 = 0x3408_0084;
/// `v17` = this console lane's 16-byte row (the idxen store's scale).
const V_LSHLREV_V17_4_V0: u32 = 0x3422_0084;
/// `v2 = v1 + v2`: the value derived from the read, with the region's count.
const V_ADD_V2_V1_V2: u32 = 0x4A04_0481;

/// Lanes below 40 take a per-lane region that writes *and* reads the lane mask
/// in it, where `barriers::in_step` cannot place the exchange: halves refuses,
/// selecting the two-slot lowering for every fixture below. Its count is in
/// `v1` for the fixture body to use.
const POISON: [u32; 7] = [
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE80_246A, // s_or_saveexec_b64 s[0:1], vcc
    0xBF88_0003, // s_cbranch_execz +3
    0x7D88_00A8, // the mask, written inside the region
    0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
    0x7E02_020C, // v_mov_b32 v1, s12
    0xBEFE_0400, // s_mov_b64 exec, s[0:1]
];

/// [`POISON`] with a lane-local LDS write and read inside the region:
/// `split_wave_barriers` cannot place a group barrier in a per-lane region, so
/// halves refuses with `LDS_ACROSS` before it lowers any buffer access. Two
/// slots admits the LDS (one stride, every access in its own window).
const POISON_LDS: [u32; 13] = [
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE80_246A, // s_or_saveexec_b64 s[0:1], vcc
    0xBF88_0009, // s_cbranch_execz +9 (skip the nine region words)
    0x7D88_00A8, // the mask, written inside the region
    0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
    0x7E02_020C, // v_mov_b32 v1, s12
    0x340A_0082, // v_lshlrev_b32 v5, 2, v0 (this lane's LDS dword)
    0xD834_0000, // ds_write_b32 v5, v1
    0x0000_0105,
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD8D8_0000, // ds_read_b32 v6, v5
    0x0600_0005,
    0xBEFE_0400, // s_mov_b64 exec, s[0:1]
];

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr + offset`.
const fn global(op: u32, vdst: u8, vaddr: u8, data: u8, saddr: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        vaddr as u32 | (data as u32) << 8 | (saddr as u32) << 16 | (vdst as u32) << 24,
    ]
}

/// `buffer_store_dword v<vdata>, v<vaddr>, s[40:43], 0 offen offset:<off>`.
const fn offen_store(vdata: u8, vaddr: u8, off: u32) -> [u32; 2] {
    [
        0xE070_1000 | off,
        0x800A_0000 | (vdata as u32) << 8 | (vaddr as u32),
    ]
}

/// `buffer_load_dword v<vdst>, v<vaddr>, s[40:43], 0 idxen offset:<off>`.
const fn idxen_load(vdst: u8, vaddr: u8, off: u32) -> [u32; 2] {
    [
        0xE030_2000 | off,
        0x800A_0000 | (vdst as u32) << 8 | (vaddr as u32),
    ]
}

/// `buffer_store_dword v<vdata>, v<vaddr>, s[40:43], 0 idxen offset:<off>`.
const fn idxen_store(vdata: u8, vaddr: u8, off: u32) -> [u32; 2] {
    [
        0xE070_2000 | off,
        0x800A_0000 | (vdata as u32) << 8 | (vaddr as u32),
    ]
}

// ----- translation ----------------------------------------------------------

fn range(kind: ResourceType, table_offset_dwords: u32, dwords: u8, stride: u32) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    }
}

/// The table-based layout the `idxen` fixtures use: `s0` is the table, the UAV
/// at table dword 16 has `stride` bytes per record (0: unknown).
fn native_table(words: &[u32], threads: u32, stride: u32, lds_bytes: u32) -> NativeProgram {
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
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Srv, 8, 4, 0),
            range(ResourceType::Uav, 16, 4, stride),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The raw layout: `s[2:3]` is a root UAV descriptor (a raw address the
/// program computes byte offsets into). No table. (Dwords 0/1 are left to the
/// poison region's `s_or_saveexec`.)
fn native_raw(words: &[u32], threads: u32) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 2,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 0,
            user_data: 2,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1,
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

fn translate(native: NativeProgram, options: Options) -> Result<HostShader, victory_shader::ShaderError> {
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

/// The exact refusal text of a named word.
fn exact(why: &str) -> String {
    format!("GFX10 code at 0x0: {why} is not supported")
}

// ----- bit-stream reads (the same helper as the other cycle tests) ---------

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

fn raw_program(body: &[u32]) -> Vec<u32> {
    let mut w = POISON.to_vec();
    w.extend_from_slice(body);
    w.push(S_ENDPGM);
    w
}

fn table_program(body: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(&POISON_LDS);
    w.extend_from_slice(body);
    w.push(S_ENDPGM);
    w
}

// ----- 1. a raw global read with an address-disjoint write -----------------

/// A raw `global_load_dword` at `s[0:1] + 32 * lane` and raw stores at the
/// same base and stride, at offsets 4 and 8 bytes: every byte window is inside
/// the lane's own 32-byte stride and none overlaps the read's `[0, 4)`.
/// The read is admitted, both slots' loads are emitted, and there is no group
/// barrier.
#[test]
fn a_disjoint_raw_global_read_is_admitted() {
    let mut body = vec![V_LSHLREV_V3_5_V0]; // v3 = this lane's 32-byte row
    body.extend(global(0x0C, 2, 3, 0, 2, 0)); // global_load_dword v2, v3, s[2:3]
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V1_V2); // v2 = the region's count + the read
    body.extend(global(0x1C, 0, 3, 1, 2, 8)); // global_store_dword v1, v3, +8
    body.extend(global(0x1C, 0, 3, 2, 2, 4)); // global_store_dword v2, v3, +4
    let host = translate(native_raw(&raw_program(&body), 64), two_slot())
        .expect("a raw read with disjoint raw writes lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    // The DXIL's function name appears once; the two slots' calls (counted in
    // `lower/two_slot.rs`) share it, and the lane-tagged hardware test proves
    // both passes run.
    assert!(
        calls(&host.dxil, RAW_LOAD) >= 1,
        "the raw read is emitted, not replaced by a zero"
    );
    println!("c63b verdict: class=raw-global rule=same-form-disjoint-window two-slot=admitted");
}

/// The same raw read with a write whose form is not the read's (a 16-byte
/// stride instead of 32): disjointness from every lane is not proven, so the
/// exact [`LOAD`] text stands.
#[test]
fn a_raw_global_read_with_an_unproven_write_refuses_by_name() {
    let mut body = vec![V_LSHLREV_V3_5_V0];
    body.extend(global(0x0C, 2, 3, 0, 2, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(V_LSHLREV_V4_4_V0); // v4 = a different stride
    body.extend(global(0x1C, 0, 4, 1, 2, 0)); // global_store_dword v1, v4, s[2:3]
    let text = match translate(native_raw(&raw_program(&body), 64), two_slot()) {
        Ok(_) => "translated".to_string(),
        Err(e) => e.to_string(),
    };
    assert_eq!(text, exact(LOAD));
    println!("c63b verdict: class=raw-global rule=unproven-write two-slot=refused word=LOAD");
}

// ----- 2. an idxen descriptor read with a declared constant scale ----------

/// An `idxen` load at `index * 16` and an `idxen` store at `index * 16 + 4`,
/// both through the table UAV whose used-resource entry declares stride 16:
/// the scale is a constant the program itself declares, so the windows are
/// disjoint and the read is admitted.
#[test]
fn an_idxen_read_with_a_constant_scale_is_admitted() {
    let mut body = vec![V_LSHLREV_V17_4_V0]; // v17 = this lane's 16-byte row
    body.extend(offen_store(1, 17, 8)); // publish the region's count at +8
    body.extend(idxen_load(2, 0, 0)); // buffer_load_dword v2, v0, ... idxen
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V1_V2); // v2 = the region's count + the read
    body.extend(idxen_store(2, 0, 4)); // buffer_store_dword v2, v0, ... idxen +4
    let host = translate(native_table(&table_program(&body), 64, 16, 512), two_slot())
        .expect("an idxen read with a declared stride lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    assert!(
        calls(&host.dxil, RAW_LOAD) >= 1,
        "the idxen read is emitted"
    );
    println!("c63b verdict: class=idxen rule=constant-scale-16 two-slot=admitted");
}

/// The same `idxen` read through a used-resource entry with no stride: the
/// scale is unknown, so the proof cannot place the lane's window and the exact
/// [`LOAD`] text stands.
#[test]
fn an_idxen_read_with_an_unknown_scale_refuses_by_name() {
    let mut body = vec![V_LSHLREV_V17_4_V0];
    body.extend(offen_store(1, 17, 8));
    body.extend(idxen_load(2, 0, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V1_V2);
    body.extend(idxen_store(2, 0, 4));
    let text = match translate(native_table(&table_program(&body), 64, 0, 512), two_slot()) {
        Ok(_) => "translated".to_string(),
        Err(e) => e.to_string(),
    };
    assert_eq!(text, exact(LOAD));
    println!("c63b verdict: class=idxen rule=unknown-scale two-slot=refused word=LOAD");
}

// ----- 3. a write-free raw read still admits ------------------------------

/// A program that writes no memory at all reads one immutable image, so the
/// raw read cannot observe the pass order: no refusal at either selection.
#[test]
fn a_write_free_raw_read_is_admitted() {
    let mut body = vec![V_LSHLREV_V3_5_V0];
    body.extend(global(0x0C, 2, 3, 0, 2, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(0x4A06_0481); // v3 = v2 + 1 (publish the read)
    // A write-free program has no effect with which halves would refuse, so
    // either selection may lower it; both must admit it.
    translate(native_raw(&raw_program(&body), 64), two_slot())
        .expect("a write-free raw read raises no two-slot refusal");
    translate(native_raw(&raw_program(&body), 64), halves())
        .expect("a write-free raw read raises no halves refusal");
    println!("c63b verdict: class=raw-global rule=write-free two-slot=admitted");
}

/// The named word, spelled out once so a later cycle can see it move.
const LOAD: &str = "a per-lane memory read under a two-slot wave64";
