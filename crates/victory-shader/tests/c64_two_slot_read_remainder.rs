//! Cycle 64: the remaining per-lane reads a two-slot wave64 can share — a read
//! beside an admitted atomic whose update window is provably disjoint, and a
//! read whose write shares its base and form but sits at a different constant
//! offset — beside every shape that keeps the exact [`LOAD`] text.
//!
//! # What this file proves
//!
//! The two slots of a host thread are two *sequential passes* of the console
//! body, so a memory effect of slot 0's pass is visible to slot 1's pass. The
//! console's one 64-lane instruction has no such order. Cycle 63 admitted a
//! read whose writes are proven address-disjoint; Cycle 64 extends that same
//! address proof to an atomic (a commutative, result-free update at bytes the
//! read does not touch) and to two accesses whose base and form agree but
//! whose constant byte offset differs. `lower/two_slot.rs`'s module notes
//! state each condition; the live refused-read diagnostic there names the
//! family a remaining shape falls in.
//!
//! # Why every fixture embeds [`POISON`]
//!
//! `emit::emit_with` tries the halves transport first and only falls through
//! to two slots when halves refuses. [`POISON`] writes *and* reads a lane mask
//! inside a per-lane region, where `barriers::in_step` cannot place the
//! exchange, and its count is stored outside the region so the value is live.
//! A fixture that then translates under the two-slot options provably ran the
//! two-slot lowering; a refusal under those options is the two-slot gate's own
//! named text. Hand-encoded GFX10 words only, no title input.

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
/// `v4` = this console lane's 16-byte row (a second, unproven stride).
const V_LSHLREV_V4_4_V0: u32 = 0x3408_0084;
/// `v4 = v16 + 8`: the same row at constant byte offset 8.
const V_ADD_V4_V16_8: u32 = 0x4A08_2088; // v_add_nc_u32 v4, 8, v16
/// `v1 = 1`: the atomic's addend.
const V_MOV_V1_1: u32 = 0x7E02_0281;
/// `v2 = v2 + 1`: a value derived from the read, with the region's count.
const V_ADD_V2_V2_1: u32 = 0x4A04_0481;

/// Lanes below 40 take a per-lane region that writes *and* reads the lane mask
/// in it, where `barriers::in_step` cannot place the exchange: halves refuses,
/// selecting the two-slot lowering for every fixture below. A lane-local LDS
/// write and read sit inside the region too, so halves refuses at the LDS
/// before it lowers any buffer access — the same guarantee c63b's table
/// fixtures rely on.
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

/// `buffer_load_dword v<vdst>, v16, s[40:43], 0 offen offset:<off>`.
const fn load(vdst: u8, off: u32) -> [u32; 2] {
    [0xE030_1000 | off, 0x800A_0010 | (vdst as u32) << 8]
}

/// `buffer_store_dword v<vdata>, v<vaddr>, s[40:43], 0 offen offset:<off>`.
const fn offen_store(vdata: u8, vaddr: u8, off: u32) -> [u32; 2] {
    [
        0xE070_1000 | off,
        0x800A_0000 | (vdata as u32) << 8 | (vaddr as u32),
    ]
}

/// `buffer_store_dword v<vdata>, v16, s[40:43], s12 offset:<off>`: a scalar
/// soffset from the region's count, a different per-wave base.
const fn soffset_store(vdata: u8, off: u32) -> [u32; 2] {
    [
        0xE070_1000 | off,
        0x0C0A_0010 | (vdata as u32) << 8, // soffset s12, vaddr v16
    ]
}

/// `buffer_store_dword v<vdata>, v0, s[40:43], 0 idxen offset:<off>`.
const fn idxen_store(vdata: u8, off: u32) -> [u32; 2] {
    [0xE070_2000 | off, 0x800A_0000 | (vdata as u32) << 8]
}

/// `buffer_load_dword v<vdst>, v0, s[40:43], 0 idxen offset:<off>`.
const fn idxen_load(vdst: u8, off: u32) -> [u32; 2] {
    [0xE030_2000 | off, 0x800A_0000 | (vdst as u32) << 8]
}

/// `buffer_atomic_add v<vdata>, v16, s[40:43], 0 offen offset:<off>`.
const fn atomic_add(vdata: u8, off: u32) -> [u32; 2] {
    [0xE0C8_1000 | off, 0x800A_0010 | (vdata as u32) << 8]
}

/// `buffer_atomic_add v<vdata>, v16, s[40:43], 0` (no offen: no per-lane
/// window the proof can place).
const fn atomic_plain(vdata: u8) -> [u32; 2] {
    [0xE0C8_0000, 0x800A_0010 | (vdata as u32) << 8]
}

/// `global_load_dword v2, v3, s[2:3]` (the raw global read).
const RAW_GLOBAL_LOAD: [u32; 2] = [
    0xDC00_0000 | 0x00C << 18 | 2 << 14,
    0x0202_0003, // vdst v2, saddr s2, vaddr v3
];

/// `global_store_dword v1, v3, s[2:3] offset:16`: the poison count published
/// in the same space, disjoint from the read's `[0, 4)`.
const RAW_GLOBAL_STORE_V1_16: [u32; 2] = [
    0xDC00_0000 | 0x01C << 18 | 2 << 14 | 16,
    0x0002_0103, // saddr s2, data v1, vaddr v3
];

/// `scratch_store_dword v2, v3` (a raw write in another space).
const RAW_SCRATCH_STORE: [u32; 2] = [
    0xDC00_0000 | 0x01C << 18 | 1 << 14,
    125 << 16 | 2 << 8 | 3, // saddr NULL, data v2, addr v3
];

// ----- translation ----------------------------------------------------------

fn range(kind: ResourceType, table_offset_dwords: u32, dwords: u8) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    }
}

/// The table-based layout: `s0` is the table, the UAV at table dword 16. The
/// UAV's used entry declares `stride` bytes per record (0: unknown).
fn native_table(words: &[u32], stride: u32, used: Option<Vec<UsedResource>>) -> NativeProgram {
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
        used: used.unwrap_or_else(|| {
            vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Srv, 8, 4),
                UsedResource {
                    stride,
                    ..range(ResourceType::Uav, 16, 4)
                },
            ]
        }),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | 512u32.div_ceil(512) << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The raw layout: `s[2:3]` is a root UAV descriptor (a raw address the
/// program computes byte offsets into). No table.
fn native_raw(words: &[u32]) -> NativeProgram {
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
            rsrc2: 1 << 1 | 512u32.div_ceil(512) << 15,
            threads: [64, 1, 1],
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

fn translate(
    native: NativeProgram,
    options: Options,
) -> Result<HostShader, victory_shader::ShaderError> {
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

/// The exact refusal text of a named word.
fn exact(why: &str) -> String {
    format!("GFX10 code at 0x0: {why} is not supported")
}

/// The refusal a fixture keeps under the two-slot options, or `translated`.
fn outcome(native: NativeProgram) -> String {
    match translate(native, two_slot()) {
        Ok(_) => "translated".into(),
        Err(e) => e.to_string(),
    }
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
const RAW_ATOMIC: &str = "dx.op.atomicBinOp.i32";

/// The prologue, this lane's row, the halves-refusing region, `body`.
fn table_program(body: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(&POISON_LDS);
    w.extend(offen_store(1, 16, 24)); // make the region's count live
    w.extend_from_slice(body);
    w.push(S_ENDPGM);
    w
}

/// The raw layout's program: the mask+LDS poison region (so two slots is
/// selected), `body`, end.
fn raw_program(body: &[u32]) -> Vec<u32> {
    let mut w = POISON_LDS.to_vec();
    w.extend_from_slice(body);
    w.push(S_ENDPGM);
    w
}

// ----- 1. a read beside a disjoint admitted atomic ------------------------

/// A `buffer_atomic_add` at this lane's row `+8` and a `buffer_load_dword` at
/// `+0`: the atomic's four-byte update window is inside the same 32-byte lane
/// stride and disjoint from the read's `[0, 4)`. The atomic is commutative,
/// result-free and the only operation in the program, so the read is admitted
/// (both slot passes emit their own load and atomic) and there is no group
/// barrier.
#[test]
fn a_read_beside_a_disjoint_atomic_is_admitted() {
    let mut body = vec![V_MOV_V1_1]; // the atomic's addend
    body.extend(atomic_add(1, 8));
    body.extend(load(2, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1); // publish the read
    body.extend(offen_store(2, 16, 4)); // row +4, disjoint from read and atomic
    let host = translate(native_table(&table_program(&body), 0, None), two_slot())
        .expect("a read beside a disjoint atomic lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    assert!(
        calls(&host.dxil, RAW_LOAD) >= 1,
        "the read is emitted, not replaced by a zero"
    );
    assert!(calls(&host.dxil, RAW_ATOMIC) >= 1, "the atomic is emitted");
    println!("c64 verdict: class=atomic-read rule=disjoint-window two-slot=admitted");
}

// ----- 2. a read with a same-base constant-offset write --------------------

/// The read at `v16 + 0` and a write at `v16 + 8` (computed into `v4`): both
/// name the same descriptor, the same per-wave addend, the same lane symbol
/// and stride, so the only difference is the constant part of the address and
/// the two byte windows `[0, 4)` and `[8, 12)` are disjoint. The read is
/// admitted; Cycle 63's stricter form equality refused this shape.
#[test]
fn a_read_with_a_disjoint_constant_offset_write_is_admitted() {
    let mut body = load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1); // publish the read
    body.push(V_ADD_V4_V16_8); // v4 = v16 + 8: same base, different constant
    body.extend(offen_store(2, 4, 0)); // row +8
    let host = translate(native_table(&table_program(&body), 0, None), two_slot())
        .expect("a read beside a same-base disjoint write lowers");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    assert!(calls(&host.dxil, RAW_LOAD) >= 1, "the read is emitted");
    println!("c64 verdict: class=load rule=same-base-constant-offset two-slot=admitted");
}

// ----- 3. the refusals the remaining shapes keep ---------------------------

/// An atomic whose update window overlaps the read's: one pass's update is
/// visible to the other's read, so the exact [`LOAD`] text stands.
#[test]
fn a_read_beside_an_overlapping_atomic_refuses_by_name() {
    let mut body = vec![V_MOV_V1_1];
    body.extend(atomic_add(1, 0)); // the same dword the read loads
    body.extend(load(2, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(offen_store(2, 16, 4));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=atomic-read rule=window-overlap two-slot=refused word=LOAD");
}

/// An atomic whose own address form the proof cannot place (no `offen`/
/// `idxen`, so no per-lane window): the read stays refused even though the
/// atomic operation itself is admitted.
#[test]
fn a_read_beside_an_unproven_atomic_refuses_by_name() {
    let mut body = vec![V_MOV_V1_1];
    body.extend(atomic_plain(1));
    body.extend(load(2, 0));
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(offen_store(2, 16, 4));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=atomic-read rule=unproven-atomic two-slot=refused word=LOAD");
}

/// A write on a different per-wave base (a scalar soffset the read does not
/// use): the two byte windows are not comparable, so [`LOAD`] stands.
#[test]
fn a_read_with_a_write_on_another_base_refuses_by_name() {
    let mut body = load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(soffset_store(2, 8));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=load rule=another-base two-slot=refused word=LOAD");
}

/// An `idxen` write whose record stride the used-resource entry does not
/// declare: the write's window cannot be placed, so [`LOAD`] stands.
#[test]
fn a_read_with_an_unproven_write_form_refuses_by_name() {
    let mut body = load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(idxen_store(2, 0));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=load rule=write-form-unproven two-slot=refused word=LOAD");
}

/// A write at the read's own bytes: the two windows overlap, so [`LOAD`]
/// stands whether the write appears before or after the read.
#[test]
fn a_read_with_a_write_over_its_bytes_refuses_by_name() {
    let mut body = load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(offen_store(1, 16, 0)); // the read's own dword
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=load rule=window-overlap two-slot=refused word=LOAD");
}

/// A write with a different lane stride (`v0 << 4` instead of `v0 << 5`): the
/// same descriptor and lane symbol but different strides, so the windows are
/// not comparable and [`LOAD`] stands.
#[test]
fn a_read_with_a_different_lane_stride_refuses_by_name() {
    let mut body = load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.push(V_LSHLREV_V4_4_V0);
    body.extend(offen_store(2, 4, 0));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=load rule=two-reads-differ two-slot=refused word=LOAD");
}

/// An `idxen` read through a used-resource entry with no declared stride: the
/// scale is unknown, so the exact [`LOAD`] text stands.
#[test]
fn an_idxen_read_with_an_unknown_scale_refuses_by_name() {
    let mut body = idxen_load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(offen_store(2, 16, 4));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, None)),
        exact(LOAD)
    );
    println!("c64 verdict: class=load rule=idxen-scale-unknown two-slot=refused word=LOAD");
}

/// An `idxen` read whose descriptor has no used-resource entry at all: the
/// proof cannot tie it to a root/table entry, so [`LOAD`] stands.
#[test]
fn an_idxen_read_without_a_used_resource_refuses_by_name() {
    let mut body = idxen_load(2, 0).to_vec();
    body.push(S_WAITCNT_LGKM);
    body.push(V_ADD_V2_V2_1);
    body.extend(offen_store(2, 16, 4));
    assert_eq!(
        outcome(native_table(&table_program(&body), 0, Some(Vec::new()))),
        exact(LOAD)
    );
    println!("c64 verdict: class=load rule=descriptor-not-root two-slot=refused word=LOAD");
}

/// A raw `global` read beside a raw `scratch` write: another memory space
/// cannot alias what the global read sees, but the proof also cannot *place*
/// the two addresses, so it keeps [`LOAD`] (the address proof, not a claim
/// that the spaces are one).
#[test]
fn a_raw_read_with_a_write_in_another_space_refuses_by_name() {
    let mut body = vec![0x3406_0085]; // v_lshlrev_b32 v3, 5, v0
    body.extend(RAW_GLOBAL_LOAD);
    body.push(S_WAITCNT_LGKM);
    body.extend(RAW_GLOBAL_STORE_V1_16); // publish the region's count
    body.extend(RAW_SCRATCH_STORE);
    assert_eq!(outcome(native_raw(&raw_program(&body))), exact(LOAD));
    println!("c64 verdict: class=raw-load rule=space-mismatch two-slot=refused word=LOAD");
}

/// The named word, spelled out once so a later cycle can see it move.
const LOAD: &str = "a per-lane memory read under a two-slot wave64";
