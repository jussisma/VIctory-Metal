//! Cycle 74: the indexed vector-glyph vertex program's table/constant reads.
//!
//! # What this file decides
//!
//! The program shape (hand-encoded GFX10 words, no title bytes):
//!
//! ```text
//! s_mov_b32 s5, 0
//! s_load_dwordx4 s[8:11],  s[4:5], 0x00             ; entry 0
//! s_load_dwordx4 s[12:15], s[4:5], 0x20             ; entry 1
//! s_buffer_load_dwordx16 s[0:15], s[12:15], 0x160   ; the 4x4 projection
//! ```
//!
//! The deciding question (task step 2) is whether the `+0x20` scalar load's
//! tracked address is a root CBV / user-data constant slot — so `0x20` is a
//! byte offset into constant data — or a descriptor-table record, so `0x20`
//! is the next 32-byte record.
//!
//! This file measures the tracker on exactly that shape. It is a
//! characterisation test, not a fix: it pins the evidence the C74 report rests
//! on. The read is a **descriptor-table record**: the tracked `Address` names
//! the table root parameter at offset `0x20`, the load's dwords are the
//! `Source::Loaded` leaf of the following `s_buffer_load`'s descriptor, and
//! `table_reads` therefore carries `(slot 0, dword 8)`. The `+0x20` load is
//! *not* constant data, so lowering it as one would be wrong.
//!
//! The live defect is on the binding side: the guest's enumerated table run
//! holds one descriptor (`run=1`), and the bytes at `handle + 0x20` are that
//! entry's constant-buffer *data* block, not a registered descriptor (measured
//! in `.swarm/logs/c53-text-extrusion-part4.log`: `handle=0x101b79e0`,
//! `handle+0x20=0x101b7a00`, entry 0 is a CBV at `0x101b7a00`, `len=0x600`).
//! Resolving the record the program names needs the guest's descriptor reach
//! (`victory-gpu/src/list.rs`), which this task does not own.

use victory_shader::emit::{self, HostShader, Options};
use victory_shader::native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, Usage, UsedResource,
    VsInput, VsOutput,
};
use victory_shader::{dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F;

/// `s_load_dwordx4 s[dst:dst+3], s[base:base+1], offset`.
const fn s_load_dwordx4(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0xF408_0000 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// `s_buffer_load_dwordx16 s[dst:dst+15], s[base:base+3], offset`.
const fn s_buffer_load_dwordx16(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0xF430_0000 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// `buffer_load_dword vdst, vaddr, s[srsrc:srsrc+3], 0 offen` (no offen: a
/// draw-constant offset, as the glyph record reads are).
const fn buffer_load_dword(vdst: u8, vaddr: u8, srsrc: u8, offset: u32) -> [u32; 2] {
    [
        0xE030_0000 | (offset & 0xFFF),
        0x8000_0000 | ((srsrc as u32) >> 2) << 16 | (vdst as u32) << 8 | vaddr as u32,
    ]
}

fn root(root_type: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root: root_type,
        table_offset_dwords: 0,
        sgprs: if root_type == RootType::Descriptor {
            2
        } else {
            1
        },
        base_register: 0,
        user_data,
        slot,
    }
}

fn cbv_at(table_offset_dwords: u32, user_data: u8, slot: u8) -> UsedResource {
    UsedResource {
        kind: ResourceType::Cbv,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 32,
        dwords: 4,
        user_data,
        slot,
    }
}

/// The glyph's shape: entry 0 (the per-draw record) and entry 1 (the
/// projection CBV), both read through the table in `s[4:5]`.
fn glyph_words() -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    w.extend(s_load_dwordx4(8, 4, 0x00)); // entry 0: the record
    w.extend(s_load_dwordx4(12, 4, 0x20)); // entry 1: the projection
    w.push(S_WAITCNT_LGKM);
    // A, B, C, D: four draw-constant record rows.
    w.extend(buffer_load_dword(16, 4, 8, 0x00));
    w.extend(buffer_load_dword(17, 4, 8, 0x04));
    w.extend(buffer_load_dword(18, 4, 8, 0x08));
    w.extend(buffer_load_dword(19, 4, 8, 0x0C));
    // The projection at `+0x160`, through entry 1.
    w.extend(s_buffer_load_dwordx16(0, 12, 0x160));
    w.push(S_WAITCNT_LGKM);
    w.push(0x7E04_020F); // v_mov_b32 v2, s15 (keep the read live)
    w.push(S_ENDPGM);
    w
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

/// One table root at user data 4 (`s[4:5]`), root slot 0. The metadata names
/// one CBV at dword 0; the code also reads dword 8.
fn glyph_native(words: &[u32], used: Vec<UsedResource>) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 32,
        layout: vec![
            root(RootType::Constants, 0, 1),
            root(RootType::Table, 4, 0),
        ],
        used,
        io: StageIo::Vs {
            inputs: [4u8, 5, 6]
                .into_iter()
                .enumerate()
                .map(|(k, vgpr)| VsInput {
                    usage: Usage::Generic,
                    row: (k + 1) as u8,
                    mask: 0x7,
                    vgpr,
                })
                .collect(),
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 0,
                param: 0,
                fp16: false,
                pack2: false,
            }],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

struct Tracked {
    reads: Vec<(u8, u32)>,
    scalars: Vec<(resource::Site, resource::Address)>,
    descriptors: Vec<resource::Descriptor>,
    host: Result<HostShader, victory_shader::ShaderError>,
}

fn translate(words: &[u32], used: Vec<UsedResource>) -> Tracked {
    let native = glyph_native(words, used);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("empty container");
    let reads = resource::table_reads(&res, &native.layout);
    let host = emit::emit_with(&c, &native, &p, &st, &io, &res, Options::default());
    Tracked {
        reads,
        scalars: res.scalar.clone(),
        descriptors: res.descriptors.clone(),
        host,
    }
}

/// Step 2 of the task: the `+0x20` load is a **descriptor-table record**.
///
/// The tracker records its address as the table root parameter (`param` 1 in
/// this layout, root `Table`) at byte offset `0x20`, with no computed term.
/// A result naming a `Constants`/`Descriptor` parameter would make `0x20` a
/// constant-data byte offset; this one does not.
#[test]
fn the_0x20_read_is_a_table_record_not_constant_data() {
    let t = translate(&glyph_words(), vec![cbv_at(0, 4, 0)]);

    let second = t
        .scalars
        .iter()
        .map(|(_, a)| *a)
        .find(|a| a.offset == 0x20)
        .expect("the +0x20 load is tracked");
    assert_eq!(second.param, 1, "the table root parameter");
    assert_eq!(second.offset, 0x20, "the next 32-byte record");
    assert!(second.dynamic.is_none(), "a fixed table offset");
    assert_ne!(second.param, resource::MEMORY);
    assert_ne!(second.param, resource::USER_DATA);

    // It is consumed as a descriptor: the following s_buffer_load's descriptor
    // is a Source::Loaded leaf of this load, so this is a descriptor read.
    let used_as_descriptor = t.descriptors.iter().any(|d| {
        d.role == resource::Role::Resource
            && d.source
                .leaves()
                .iter()
                .any(|leaf| matches!(leaf, resource::Source::Loaded { first: 0, .. }))
    });
    assert!(used_as_descriptor, "the entry-1 dwords are a descriptor");

    // Therefore the entry the code reads is declared for the host to bind.
    assert_eq!(
        t.reads,
        [(0, 0), (0, 8)],
        "entry 0 at dword 0 and entry 1 at dword 8 of root slot 0"
    );

    // And the translation succeeds, reading the table root from user data.
    let host = t.host.expect("the glyph shape translates");
    assert!(
        host.user_data
            .iter()
            .any(|u| u.root == RootType::Table && u.slot == 0),
        "the table root is a user-data read: {:?}",
        host.user_data
    );
}

/// A metadata variant that also declares the projection range (a second CBV at
/// table dword 8) must not change the read classification: the same table
/// record, the same declared entries.
#[test]
fn a_declared_projection_range_keeps_the_same_classification() {
    let t = translate(
        &glyph_words(),
        vec![cbv_at(0, 4, 0), cbv_at(8, 4, 0)],
    );
    assert_eq!(t.reads, [(0, 0), (0, 8)]);
    let seconds = t.scalars.iter().filter(|(_, a)| a.offset == 0x20).count();
    assert_eq!(seconds, 1, "one +0x20 table load");
    assert!(t.host.is_ok(), "the glyph shape translates");
}
