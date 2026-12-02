//! Cycle 66: the per-lane read family the two-slot address proof cannot place,
//! admitted when every pass issues it at its own console lane through a
//! slot-invariant descriptor.
//!
//! # The shape
//!
//! `buffer_load_dword` with `idxen` through a table UAV whose declared stride is
//! a compile-time constant, indexed by a **per-lane VGPR** the affine proof
//! does not name (`v_mul_lo_u32 v3, v0, 3`). Both slots evaluate the index with
//! their own console lane (`v0 = n` and `n + 32`), so they read different
//! records: slot 0 lane `n` reads record `3n`, slot 1 lane `n` reads record
//! `3(n + 32)`. The two reads are the console's own 64-lane read and each pass
//! writes its own result VGPR.
//!
//! Before Cycle 66 `Memory::read_refusal` returned `read-form-unproven` for this
//! shape whenever the program wrote memory, so the whole compute program was
//! refused. [`slot_local_read`] now admits it: the descriptor is slot-invariant,
//! the `idxen` scale is declared, and the address contains a VGPR the console
//! wave does not share.
//!
//! # What still refuses
//!
//! A typed format read (the emitter decodes the format's field, not the
//! instruction's width), an `idxen` read with an unknown scale (both slots
//! could collapse onto one record), and a uniform address (both slots read the
//! same bytes, so a write could move between the passes) keep [`LOAD`].
//!
//! # Why every fixture embeds [`POISON_LDS`]
//!
//! `emit_with` tries the halves transport first. [`POISON_LDS`] writes and reads
//! a lane mask inside a per-lane region, which `barriers::in_step` cannot place,
//! so halves refuses the words and a fixture that then translates under the
//! two-slot options provably ran the two-slot lowering. Its LDS write also
//! makes the program non-write-free without adding a buffer write that could
//! alias the read.
//!
//! Hand-encoded GFX10 words only; no title input, no container bytes.

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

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
/// `v_mul_lo_u32 v3, v0, 3`: a per-lane index whose affine form the proof does
/// not name (the emitter multiplies the declared 4-byte stride itself).
const V_MUL_LO_U32_V3_V0_3: [u32; 2] = [
    0x35 << 26 | 0x169 << 16 | 3,       // VOP3 v_mul_lo_u32, vdst = v3
    256 | 131 << 9,                      // v0 * 3 (inline constant 3)
];
/// `v_mov_b32 v1, 0`: a uniform index for the shape that must stay refused.
const V_MOV_V1_0: u32 = 0x7E02_0280;

/// `buffer_load_dword v<vdst>, v<vaddr>, s[40:43], 0 idxen`.
const fn idxen_load(vdst: u8, vaddr: u8) -> [u32; 2] {
    [0xE030_2000, 0x800A_0000 | (vdst as u32) << 8 | vaddr as u32]
}

/// `buffer_load_format_x v2, v16, s[40:43], 0`: the typed field the proof does
/// not name, which stays refused.
const TYPED_LOAD_V2: [u32; 2] = [0xE000_0000, 0x800A_0210];

/// `buffer_store_dword v<vdata>, v<vaddr>, s[40:43], 0 offen offset:<off>`.
const fn offen_store(vdata: u8, vaddr: u8, off: u32) -> [u32; 2] {
    [
        0xE070_1000 | off,
        0x800A_0000 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// The mask + LDS poison region: a lane mask written and read inside a per-lane
/// block (halves cannot place the exchange), with the mask count written to and
/// read back from this lane's LDS dword so it stays live. No buffer write, so
/// the read's only prior effect besides the final store is the LDS access.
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
    S_WAITCNT_LGKM,
    0xD8D8_0000, // ds_read_b32 v6, v5
    0x0600_0005,
    0xBEFE_0400, // s_mov_b64 exec, s[0:1]
];

fn range(
    kind: ResourceType,
    table_offset_dwords: u32,
    dwords: u8,
    stride: u32,
) -> UsedResource {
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

/// A 64-lane compute program whose UAV at table dword 16 declares `stride`
/// bytes per `idxen` element.
fn native(words: &[u32], stride: u32, lds_bytes: u32) -> NativeProgram {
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

fn translate_with(
    words: &[u32],
    stride: u32,
    lds_bytes: u32,
    options: Options,
) -> Result<HostShader, victory_shader::ShaderError> {
    let native = native(words, stride, lds_bytes);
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

fn outcome(words: &[u32], stride: u32, lds_bytes: u32) -> String {
    match translate_with(words, stride, lds_bytes, two_slot()) {
        Ok(_) => "translated".into(),
        Err(e) => e.to_string(),
    }
}

fn exact(why: &str) -> String {
    format!("GFX10 code at 0x0: {why} is not supported")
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
const RAW_LOAD: &str = "dx.op.rawBufferLoad.f32";
const LOAD: &str = "a per-lane memory read under a two-slot wave64";

/// The program body: the poison region, the per-lane `idxen` index, the read,
/// and the store that publishes its value in the lane's UAV row dword 0.
fn admitted_body() -> Vec<u32> {
    let mut body = POISON_LDS.to_vec();
    body.extend(V_MUL_LO_U32_V3_V0_3);
    body.extend(idxen_load(2, 3));
    body.push(S_WAITCNT_LGKM);
    body.extend(offen_store(2, 16, 0));
    body
}

/// The prologue, this lane's row, `body`, end.
fn program(body: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V_LSHLREV_V16_5_V0);
    w.extend_from_slice(body);
    w.push(S_ENDPGM);
    w
}

/// The #1 admitted shape: a per-lane VGPR index the affine proof cannot name.
/// Both slots emit their own `rawBufferLoad` at their own console lane's index;
/// no barrier is needed because no threadgroup values cross.
#[test]
fn a_per_lane_idxen_read_is_admitted_beside_a_write() {
    let words = program(&admitted_body());
    // Halves must refuse the poison region, so the successful translation
    // below is the two-slot lowering.
    assert!(
        translate_with(&words, 4, 512, halves()).is_err(),
        "halves must refuse the poison region"
    );
    let host = translate_with(&words, 4, 512, two_slot())
        .expect("a per-lane idxen read beside a write is admitted");
    assert_eq!(calls(&host.dxil, BARRIER), 0, "no group barrier");
    let loads = calls(&host.dxil, RAW_LOAD);
    assert!(
        loads >= 1,
        "the read is emitted, not replaced by a zero: {loads}"
    );
    // The two slots' own reads are proven lane-tagged on the GPU
    // (`wave_lower_gpu::a_two_slot_per_lane_idxen_read_is_lane_tagged`);
    // the DXIL name table counts the declaration once, so `loads` is not the
    // call count here.
    println!("c66 verdict: class=load rule=slot-local-index two-slot=admitted");
}

/// The read is genuinely the family the old proof refused: without the Cycle 66
/// admission the same words return the exact [`LOAD`] text. (At base 70c32d16
/// this test's first assertion fails, which is the regression it pins.)
#[test]
fn the_admitted_read_is_the_family_that_used_to_refuse() {
    let words = program(&admitted_body());
    assert!(
        calls(
            &translate_with(&words, 4, 512, two_slot())
                .expect("admitted after Cycle 66")
                .dxil,
            RAW_LOAD
        ) >= 1,
        "the admitted read is emitted"
    );
    println!("c66 verdict: class=load before=read-form-unproven after=admitted");
}

/// The shapes that must keep their named refusal.
#[test]
fn the_unproven_read_shapes_still_refuse_by_name() {
    // A typed format read: the byte window is the format's, not the
    // instruction's declared width.
    let mut typed = POISON_LDS.to_vec();
    typed.extend(TYPED_LOAD_V2);
    typed.push(S_WAITCNT_LGKM);
    typed.extend(offen_store(2, 16, 0));
    assert_eq!(outcome(&program(&typed), 4, 512), exact(LOAD));

    // An idxen read with no declared scale: both slots could collapse onto one
    // record, so the address proof stays.
    let mut unknown = POISON_LDS.to_vec();
    unknown.extend(V_MUL_LO_U32_V3_V0_3);
    unknown.extend(idxen_load(2, 3));
    unknown.push(S_WAITCNT_LGKM);
    unknown.extend(offen_store(2, 16, 0));
    assert_eq!(outcome(&program(&unknown), 0, 512), exact(LOAD));

    // A uniform index: both slots read the same record, so a write could move
    // between the passes. This is the window-unproven shape.
    let mut uniform = POISON_LDS.to_vec();
    uniform.push(V_MOV_V1_0);
    uniform.extend(idxen_load(2, 1));
    uniform.push(S_WAITCNT_LGKM);
    uniform.extend(offen_store(2, 16, 0));
    assert_eq!(outcome(&program(&uniform), 4, 512), exact(LOAD));

    println!("c66 verdict: refused=typed,unknown-scale,uniform word=LOAD");
}
