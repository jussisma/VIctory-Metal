//! Cycle 63: the live 22-row mesh/pixel signature inside Metal's 32 KiB
//! mesh-output budget.
//!
//! The live world-load pair declares 128 vertices of a 308-byte vertex in
//! Metal's aligned layout (`39,424` bytes): the position, one clip distance,
//! four full `COLOR` rows and sixteen `TEXCOORD` rows, five of them sharing a
//! register with a scalar. Its paired pixel stage reads every row but not every
//! channel: `TEXCOORD3` is read only on its channel 3. The declared-order
//! packing lands on 36,352 bytes, still over the 32,768-byte limit, because the
//! row order and the order inside a register row were chosen separately. The
//! joint packing in `mesh_pack` reaches 31,744 bytes without dropping a row, a
//! semantic or a channel the pixel stage reads.
//!
//! These are CPU-only fixtures built from public signature rows and ISA words;
//! no title bytes are used. The hardware readback is
//! `crates/victory-metal/tests/c63_mesh_budget_gpu.rs`.

use victory_shader::emit::{
    METAL_MESH_OUTPUT_BYTES, MeshPackProof, MeshPruneReason, Options, fits_mesh_output_budget,
    mesh_output_layout, mesh_outputs, mesh_pack_proof, translate, translate_linked,
};
use victory_shader::native::{MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::{Container, FourCC, HwStage, ShaderError};

const VERTICES: u32 = 128;
const PRIMITIVES: u32 = 128;
const THREADS: u32 = 128;
/// Mesh `exp prim` literal packing indices `(0, 1, 2)`.
const INDICES_0_1_2: u32 = 0x0020_0400;

/// One signature row: the semantic, the register it lives in, the declared
/// channel mask and the channels the paired pixel stage reads (0: none).
#[derive(Clone, Copy, Debug)]
struct Elem {
    name: &'static str,
    index: u32,
    /// D3D system value (`0` arbitrary, `1` position, `2` clip distance).
    sv: u32,
    row: u32,
    mask: u8,
    read: u8,
}

impl Elem {
    fn arbitrary(&self) -> bool {
        self.sv == 0
    }

    fn declared_columns(&self) -> u8 {
        self.mask.count_ones() as u8
    }

    /// The column span after the pixel's read mask trims unread edges.
    fn kept_span(&self) -> Option<(u8, u8)> {
        if !self.arbitrary() {
            return None;
        }
        let col = self.mask.trailing_zeros() as u8;
        let cols = self.declared_columns();
        let relative = (self.read >> col) & ((1u16 << cols) - 1) as u8;
        if relative == 0 {
            return None;
        }
        let first = relative.trailing_zeros() as u8;
        let last = 7 - relative.leading_zeros() as u8;
        Some((col + first, last - first + 1))
    }

}

/// The live 22-row mesh declaration and the positive consumer's read masks.
fn live_rows() -> Vec<Elem> {
    let mut rows = vec![
        Elem { name: "SV_Position", index: 0, sv: 1, row: 0, mask: 0xF, read: 0 },
        Elem { name: "TEXCOORD", index: 0, sv: 0, row: 1, mask: 0xF, read: 0xF },
        Elem { name: "TEXCOORD", index: 1, sv: 0, row: 2, mask: 0xF, read: 0xF },
        Elem { name: "TEXCOORD", index: 2, sv: 0, row: 3, mask: 0xF, read: 0xF },
        Elem { name: "TEXCOORD", index: 3, sv: 0, row: 4, mask: 0xF, read: 0x8 },
        Elem { name: "TEXCOORD", index: 4, sv: 0, row: 5, mask: 0x7, read: 0x7 },
        Elem { name: "TEXCOORD", index: 7, sv: 0, row: 5, mask: 0x8, read: 0x8 },
        Elem { name: "TEXCOORD", index: 5, sv: 0, row: 6, mask: 0x7, read: 0x7 },
        Elem { name: "TEXCOORD", index: 8, sv: 0, row: 6, mask: 0x8, read: 0x8 },
        Elem { name: "TEXCOORD", index: 6, sv: 0, row: 7, mask: 0x7, read: 0x7 },
        Elem { name: "TEXCOORD", index: 14, sv: 0, row: 7, mask: 0x8, read: 0x8 },
        Elem { name: "TEXCOORD", index: 11, sv: 0, row: 8, mask: 0xF, read: 0xF },
        Elem { name: "TEXCOORD", index: 12, sv: 0, row: 9, mask: 0x7, read: 0x7 },
        Elem { name: "TEXCOORD", index: 15, sv: 0, row: 9, mask: 0x8, read: 0x8 },
        Elem { name: "TEXCOORD", index: 13, sv: 0, row: 10, mask: 0x7, read: 0x7 },
        Elem { name: "TEXCOORD", index: 16, sv: 0, row: 10, mask: 0x8, read: 0x8 },
        Elem { name: "TEXCOORD", index: 17, sv: 0, row: 11, mask: 0xF, read: 0xF },
        Elem { name: "TEXCOORD", index: 18, sv: 0, row: 12, mask: 0xF, read: 0xF },
        Elem { name: "TEXCOORD", index: 19, sv: 0, row: 13, mask: 0x7, read: 0x7 },
        Elem { name: "COLOR", index: 0, sv: 0, row: 14, mask: 0x1, read: 0x1 },
        Elem { name: "TEXCOORD", index: 21, sv: 0, row: 15, mask: 0xF, read: 0xF },
        Elem { name: "SV_ClipDistance", index: 0, sv: 2, row: 16, mask: 0x1, read: 0 },
    ];
    rows.shrink_to_fit();
    rows
}

/// The same declaration with every declared channel read: nothing can be
/// narrowed and the pair is genuinely over the budget.
fn fully_read_rows() -> Vec<Elem> {
    live_rows()
        .into_iter()
        .map(|mut row| {
            if row.arbitrary() {
                row.read = row.mask;
            }
            row
        })
        .collect()
}

// ----- DXBC / console container builders ------------------------------------

fn build_container(parts: &[(FourCC, Vec<u8>)]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, data) in parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + data.len();
    }
    for (fourcc, data) in parts {
        out.extend_from_slice(&fourcc.0);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn signature_part(rows: &[Elem]) -> Vec<u8> {
    let mut names = Vec::new();
    let mut offsets = Vec::with_capacity(rows.len());
    for row in rows {
        offsets.push((8 + 32 * rows.len() + names.len()) as u32);
        names.extend_from_slice(row.name.as_bytes());
        names.push(0);
    }
    let mut out = Vec::new();
    out.extend((rows.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    for (row, &offset) in rows.iter().zip(&offsets) {
        out.extend(0u32.to_le_bytes());
        out.extend(offset.to_le_bytes());
        out.extend(row.index.to_le_bytes());
        out.extend(row.sv.to_le_bytes());
        out.extend(3u32.to_le_bytes()); // float32
        out.extend(row.row.to_le_bytes());
        out.extend([row.mask, 0, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    out.extend(names);
    out
}

/// One `OSG1`/`PSG1`/`ISG1` part with the live rows.
fn live_mesh_part() -> Vec<u8> {
    signature_part(&live_rows())
}

fn pixel_rows(rows: &[Elem]) -> Vec<Elem> {
    rows.iter()
        .filter(|row| row.arbitrary())
        .copied()
        .collect()
}

fn live_pixel_part(rows: &[Elem]) -> Vec<u8> {
    signature_part(&pixel_rows(rows))
}

fn put_u16(out: &mut [u8], at: usize, value: u16) {
    out[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn usage_raw(usage: Usage) -> u8 {
    match usage {
        Usage::Generic => 6,
        Usage::ClipDistance => 7,
        Usage::Other(value) => value,
    }
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    if data.is_empty() {
        out.extend([0x01, 0x00, 0x00, 0xFF, 0xFF]);
    }
    let mut chunks = data.chunks(65_535).peekable();
    while let Some(chunk) = chunks.next() {
        let final_block = chunks.peek().is_none();
        out.push(u8::from(final_block));
        let len = chunk.len() as u16;
        out.extend(len.to_le_bytes());
        out.extend((!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend(adler32(data).to_be_bytes());
    out
}

const FSSM_PAYLOAD_HEADER: usize = 0x68;
const RECORD_SIZE: usize = 0x54;
const STAGE_DATA: usize = 0xFAC;
const PATCH_BYTES: usize = 4 + 10 * 10 * 4;

fn fssm_blob(native: &NativeProgram) -> Vec<u8> {
    let slot = match native.stage {
        HwStage::Ps => 0x30usize,
        HwStage::Ms => 0x48usize,
        other => panic!("unsupported fixture stage {other:?}"),
    };
    let record_at = FSSM_PAYLOAD_HEADER;
    let stage_at = record_at + RECORD_SIZE;
    let code_at = stage_at + STAGE_DATA;
    let mut payload = vec![0u8; FSSM_PAYLOAD_HEADER];
    put_u64(&mut payload, 0, 6);
    for at in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        put_u64(&mut payload, at, 0xDEAD_BEEF_DEAD_BEEF);
    }
    put_u64(&mut payload, slot, record_at as u64);
    payload.resize(code_at, 0);
    put_u64(&mut payload, record_at, code_at as u64);
    put_u64(&mut payload, record_at + 8, native.code.len() as u64);
    put_u32(&mut payload, record_at + 0x14, 1 << 5);
    put_u32(&mut payload, record_at + 0x4c, 0);
    put_u32(&mut payload, record_at + 0x50, u32::from(native.vgprs));
    match &native.io {
        StageIo::Ms(ms) => {
            assert!(ms.outputs.len() <= 32);
            for (i, output) in ms.outputs.iter().enumerate() {
                let at = stage_at + 0xc8 + 6 * i;
                payload[at] = usage_raw(output.usage);
                payload[at + 1] = output.row;
                payload[at + 2] = output.param;
                payload[at + 3] = output.row;
                payload[at + 4] = 0;
                payload[at + 5] = u8::from(output.fp16) | (u8::from(output.pack2) << 1);
            }
            put_u32(&mut payload, stage_at + 0x188, ms.outputs.len() as u32);
            put_u32(&mut payload, stage_at + 0x194, ms.clip_cntl);
            let info = stage_at + 0x448;
            put_u16(&mut payload, info, ms.threads as u16);
            put_u16(&mut payload, info + 2, ms.max_vertices as u16);
            put_u16(&mut payload, info + 4, ms.max_primitives as u16);
            payload[info + 6] = 0;
            payload[info + 7] = ms.topology;
        }
        StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control,
            ..
        } => {
            assert!(inputs.len() <= 32);
            for (i, input) in inputs.iter().enumerate() {
                let at = stage_at + 0x24 + 8 * i;
                payload[at] = usage_raw(input.usage);
                payload[at + 1] = input.row;
                payload[at + 2] = input.mask;
                payload[at + 3] = input.attr;
                payload[at + 4] = 0;
                payload[at + 5] = input.row2;
                payload[at + 6] = 0;
                payload[at + 7] = u8::from(input.flat)
                    | (u8::from(input.fp16) << 3)
                    | (u8::from(input.pack2) << 4);
            }
            put_u32(&mut payload, stage_at + 0x124, inputs.len() as u32);
            put_u32(&mut payload, stage_at + 0x134, *input_addr);
            put_u32(&mut payload, stage_at + 0x138, *db_shader_control);
            put_u32(&mut payload, stage_at + 0x148, 0);
            for mrt in 0..8 {
                put_u32(&mut payload, stage_at + 0x14c + mrt * PATCH_BYTES, u32::MAX);
            }
        }
        other => panic!("unsupported fixture I/O {other:?}"),
    }
    payload.truncate(code_at);
    payload.extend_from_slice(&native.code);

    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    fssm
}

fn xdat_part(native: &NativeProgram) -> Vec<u8> {
    let fssm = fssm_blob(native);
    let packed = zlib_stored(&fssm);
    let mut blob = b"XBCH".to_vec();
    blob.extend(3u32.to_le_bytes());
    blob.extend((packed.len() as u64).to_le_bytes());
    blob.extend((fssm.len() as u64).to_le_bytes());
    blob.extend(packed);

    let mut out = vec![0u8; 0x18];
    out.extend_from_slice(b"XDAT");
    out.extend(1u32.to_le_bytes());
    out.extend(0x24u32.to_le_bytes());
    let offset = (out.len() + 12) as u32;
    out.extend(0x0Du32.to_le_bytes());
    out.extend(offset.to_le_bytes());
    out.extend((blob.len() as u32).to_le_bytes());
    out.extend(blob);
    out
}

// ----- console programs -----------------------------------------------------

fn mesh_words(rows: &[Elem], distinct: u32) -> Vec<u32> {
    let mut words: Vec<u32> = vec![
        0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04F6, // v_mul_f32 v4, 4.0, v2
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06F4, // v_mul_f32 v5, 2.0, v3
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
        INDICES_0_1_2,
        0x7E10_02FF, // v_mov_b32 v8, 0.25
        0.25f32.to_bits(),
        0x7E14_02FF, // v_mov_b32 v10, 0.5
        0.5f32.to_bits(),
        0x7E16_02FF, // v_mov_b32 v11, 0.75
        0.75f32.to_bits(),
        0x7E18_02FF, // v_mov_b32 v12, 1.0
        1.0f32.to_bits(),
    ];
    let mut param = 0u32;
    for row in rows.iter().filter(|row| row.arbitrary()) {
        let mask = u32::from(row.mask);
        let src = if row.index == distinct {
            0x0C0B_0A08 // v8, v10, v11, v12
        } else {
            0x0706_0504 // v4, v5, v6, v7
        };
        words.extend([0xF800_0000 | mask | ((32 + param) << 4), src]);
        param += 1;
    }
    words.extend([
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_00D1, // exp pos1 v6, off, off, off (the clip distance)
        0x0000_0006,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xBF81_0000, // s_endpgm
    ]);
    words
}

fn pixel_words(reads: &[u8]) -> Vec<u32> {
    let p1 = |vdst: u32, attr: u32, ch: u32| {
        0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8)
    };
    let p2 = |vdst: u32, attr: u32, ch: u32| {
        0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8)
    };
    let mut words = Vec::new();
    for (attr, &mask) in reads.iter().enumerate() {
        for ch in 0..4u32 {
            if mask & (1 << ch) == 0 {
                continue;
            }
            let vdst = 2 + ch;
            words.extend([p1(vdst, attr as u32, ch), p2(vdst, attr as u32, ch)]);
        }
        words.extend([0xF800_180F, 0x0504_0302]); // exp mrt0 v2..v5 done vm
    }
    words.push(0xBF81_0000);
    words
}

struct Pair {
    mesh: Vec<u8>,
    pixel: Vec<u8>,
}

/// The live mesh container and a pixel consumer with `rows`' read masks.
fn pair(rows: &[Elem]) -> Pair {
    let outputs: Vec<VsOutput> = rows
        .iter()
        .filter(|row| row.arbitrary())
        .enumerate()
        .map(|(param, row)| VsOutput {
            usage: Usage::Generic,
            row: row.row as u8,
            param: param as u8,
            fp16: false,
            pack2: false,
        })
        .collect();
    let mesh_native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 13,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs,
            clip_cntl: 0,
            threads: THREADS,
            max_vertices: VERTICES,
            max_primitives: PRIMITIVES,
            topology: 2,
            lds_bytes: 0,
        }),
        code: mesh_words(rows, 21).iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mesh = build_container(&[
        (FourCC::DXIL, xdat_part(&mesh_native)),
        (FourCC::OSG1, live_mesh_part()),
    ]);

    let read_rows: Vec<Elem> = rows
        .iter()
        .filter(|row| row.arbitrary() && row.read != 0)
        .copied()
        .collect();
    let reads: Vec<u8> = read_rows.iter().map(|row| row.read).collect();
    let inputs: Vec<PsInput> = read_rows
        .iter()
        .enumerate()
        .map(|(attr, row)| PsInput {
            usage: Usage::Generic,
            row: row.row as u8,
            mask: row.mask,
            attr: attr as u8,
            flat: false,
            fp16: false,
            pack2: false,
            row2: 0,
        })
        .collect();
    let pixel_native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs,
            input_addr: 1 << 1,
            db_shader_control: 0,
            patches: vec![],
        },
        code: pixel_words(&reads).iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let psg = signature_part(&[Elem {
        name: "SV_Target",
        index: 0,
        sv: 64,
        row: 0,
        mask: 0xF,
        read: 0,
    }]);
    let pixel = build_container(&[
        (FourCC::DXIL, xdat_part(&pixel_native)),
        (FourCC::ISG1, live_pixel_part(rows)),
        (FourCC::OSG1, psg),
    ]);
    Pair { mesh, pixel }
}

// ----- emitted-container inspection ----------------------------------------

/// One parsed `OSG1`/`ISG1` row: name, index, kind, register, mask, read mask.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedRow {
    name: String,
    index: u32,
    kind: u32,
    register: u32,
    mask: u8,
    read: u8,
}

fn parse_rows(dxil: &[u8], fourcc: FourCC) -> Vec<ParsedRow> {
    let c = Container::parse(dxil).expect("a DXBC container");
    let Some(part) = c.part(fourcc) else {
        return Vec::new();
    };
    let count = u32::from_le_bytes(part.data[0..4].try_into().unwrap()) as usize;
    let base = u32::from_le_bytes(part.data[4..8].try_into().unwrap()) as usize;
    let mut rows = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32::from_le_bytes(part.data[at + 4..at + 8].try_into().unwrap()) as usize;
        let name = part.data[name_at..]
            .split(|&byte| byte == 0)
            .next()
            .unwrap();
        rows.push(ParsedRow {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32::from_le_bytes(part.data[at + 8..at + 12].try_into().unwrap()),
            kind: u32::from_le_bytes(part.data[at + 12..at + 16].try_into().unwrap()),
            register: u32::from_le_bytes(part.data[at + 20..at + 24].try_into().unwrap()),
            mask: part.data[at + 24],
            read: part.data[at + 25],
        });
    }
    rows
}

fn psv0_shape(dxil: &[u8]) -> Option<(u8, u32, u32)> {
    let c = Container::parse(dxil).expect("a DXBC container");
    let psv = c.part(FourCC::PSV0)?.data;
    let size = u32::from_le_bytes(psv[0..4].try_into().unwrap()) as usize;
    let info = psv.get(4..4 + size)?;
    if info.len() < 33 {
        return None;
    }
    Some((
        info[24],
        u32::from(u16::from_le_bytes([info[12], info[13]])),
        u32::from(u16::from_le_bytes([info[14], info[15]])),
    ))
}

fn proof_footprint(proof: &MeshPackProof) {
    eprintln!(
        "mesh budget: declared {} aligned / {} packed; after {} aligned / {} packed; \
         retained {} pruned {} vertices {} primitives {}",
        proof.declared_aligned,
        proof.declared_packed,
        proof.aligned_after,
        proof.packed_after,
        proof.retained.len(),
        proof.pruned.len(),
        proof.vertices,
        proof.primitives
    );
}

// ----- tests ----------------------------------------------------------------

/// The live-shaped pair fits after the joint packing, and every retained
/// output is still the element the pixel stage reads.
#[test]
fn the_live_pair_fits_after_joint_packing() {
    let rows = live_rows();
    // The declared and pruned footprints recorded from the live refusal
    // (`.swarm/logs/c62-idle2-warm.stdout`), reproduced exactly.
    let declared = pair(&rows);
    let standalone = translate(&declared.mesh).expect("the standalone mesh translates");
    let layout = mesh_output_layout(&standalone.dxil)
        .expect("the emitted container parses")
        .expect("a mesh output declaration");
    assert_eq!(layout.vertices, VERTICES);
    assert_eq!(layout.primitives, PRIMITIVES);
    assert_eq!(layout.aligned_before, 39_424);
    assert_eq!(layout.packed_before, 31_232);
    assert!(!fits_mesh_output_budget(&standalone.dxil).expect("measurable"));

    let emitted_pixel = translate(&declared.pixel).expect("the standalone pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    proof_footprint(&proof);
    assert!(proof.linkage_proven, "{proof:?}");
    assert_eq!(proof.declared_aligned, 39_424);
    assert_eq!(proof.declared_packed, 31_232);
    assert_eq!(proof.packed_after, 29_696);
    assert_eq!(proof.aligned_after, 31_744);
    assert_eq!(proof.retained.len(), 22, "no row is dropped");
    assert!(proof.pruned.is_empty(), "the pixel reads every row");
    assert!(proof.fits, "{proof:?}");
    assert!(proof.aligned_after <= METAL_MESH_OUTPUT_BYTES);
    assert!(proof.packed_after <= METAL_MESH_OUTPUT_BYTES);

    // The live linked translation succeeds and carries the same footprint.
    let (linked_mesh, linked_pixel) =
        translate_linked(&declared.mesh, Some(&declared.pixel), Options::default())
            .expect("the live pair links inside the budget");
    let linked_pixel = linked_pixel.expect("a paired pixel stage");
    let outputs = mesh_outputs(&linked_mesh.dxil).expect("a mesh declaration");
    assert_eq!(outputs.bytes(), 29_696);
    let linked_layout = mesh_output_layout(&linked_mesh.dxil)
        .expect("the linked container parses")
        .expect("a mesh output declaration");
    assert_eq!(linked_layout.aligned_after, 31_744);
    assert!(fits_mesh_output_budget(&linked_mesh.dxil).expect("measurable"));

    // PSV0 of both stages still says mesh 128/128 and pixel.
    assert_eq!(psv0_shape(&linked_mesh.dxil), Some((13, VERTICES, PRIMITIVES)));
    assert_eq!(psv0_shape(&linked_pixel.dxil).map(|shape| shape.0), Some(0));

    // Every retained output keeps its semantic, index and kind, and the
    // pixel stage's input of the same name/index reads only channels the
    // mesh still declares.
    let mesh_rows = parse_rows(&linked_mesh.dxil, FourCC::OSG1);
    let pixel_rows = parse_rows(&linked_pixel.dxil, FourCC::ISG1);
    assert_eq!(mesh_rows.len(), 22);
    for declared in &rows {
        let Some((col, cols)) = declared.kept_span() else {
            continue;
        };
        let kept_mask = ((1u16 << cols) - 1) as u8;
        let kept_mask = kept_mask << col;
        let mesh = mesh_rows
            .iter()
            .find(|row| row.name.eq_ignore_ascii_case(declared.name) && row.index == declared.index)
            .unwrap_or_else(|| panic!("retained output {declared:?} is missing"));
        assert_eq!(mesh.mask & kept_mask, kept_mask, "{declared:?}");
        assert_eq!(mesh.kind, 0, "{declared:?}");
        let pixel = pixel_rows
            .iter()
            .find(|row| row.name.eq_ignore_ascii_case(declared.name) && row.index == declared.index)
            .unwrap_or_else(|| panic!("pixel input {declared:?} is missing"));
        assert_eq!(pixel.kind, 0, "{declared:?}");
        assert_eq!(
            pixel.mask & !mesh.mask,
            0,
            "pixel {declared:?} reads a channel the mesh no longer declares"
        );
        assert_ne!(pixel.read, 0, "pixel {declared:?} still reads the row");
        assert_eq!(
            pixel.mask & pixel.read,
            pixel.read & mesh.mask,
            "the read channels are the mesh's channels"
        );
    }
    // The position and the clip distance survive as system values.
    assert!(mesh_rows.iter().any(|row| row.kind == 1 && row.index == 0));
    assert!(mesh_rows.iter().any(|row| row.kind == 2 && row.index == 0));
    // No duplicate element identity.
    let mut identities: Vec<(String, u32, u32)> = mesh_rows
        .iter()
        .map(|row| (row.name.to_ascii_uppercase(), row.index, row.kind))
        .collect();
    let before = identities.len();
    identities.sort();
    identities.dedup();
    assert_eq!(identities.len(), before);
}

/// When the pixel stage really reads every declared channel, the outputs are
/// genuinely required: the pair stays over the limit and is refused by name
/// with its exact measured numbers.
#[test]
fn a_fully_read_live_pair_is_refused_with_its_numbers() {
    let rows = fully_read_rows();
    let refused = pair(&rows);
    let standalone = translate(&refused.mesh).expect("the standalone mesh translates");
    let emitted_pixel = translate(&refused.pixel).expect("the standalone pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    proof_footprint(&proof);
    assert!(proof.linkage_proven, "{proof:?}");
    assert!(proof.pruned.is_empty(), "every declared row is read");
    assert!(!proof.fits);
    assert_eq!(proof.aligned_after, 33_280);
    assert_eq!(proof.packed_after, 31_232);
    assert!(proof.aligned_after > METAL_MESH_OUTPUT_BYTES);

    let error = translate_linked(&refused.mesh, Some(&refused.pixel), Options::default())
        .expect_err("a fully read pair cannot fit");
    let ShaderError::Unsupported { what, .. } = &error else {
        panic!("expected the named refusal, saw {error}");
    };
    assert!(what.contains("exceed 32 KiB"), "the exact limit: {what}");
    assert!(what.contains("aligned=33280"), "the aligned count: {what}");
    assert!(what.contains("packed=31232"), "the packed count: {what}");
    assert!(what.contains("required=33280"), "the required count: {what}");
    assert!(what.contains("rows=22"), "the row count: {what}");
    eprintln!("refused live pair: {what}");
}

/// The old declared-order packing is measured beside the joint one so the
/// movement is visible without a boot: the same rows reach 36,352 B before the
/// joint pass, 31,744 B after.
#[test]
fn the_joint_packing_moves_the_live_class_inside_the_limit() {
    let rows = live_rows();
    let declared = pair(&rows);
    let standalone = translate(&declared.mesh).expect("the standalone mesh translates");
    let emitted_pixel = translate(&declared.pixel).expect("the standalone pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    proof_footprint(&proof);
    // The declared-order compaction the live boot measured before the joint
    // pass (36,352 B) and the joint result (31,744 B).
    assert_eq!(proof.declared_aligned, 39_424);
    assert_eq!(proof.aligned_after, 31_744);
    assert_eq!(METAL_MESH_OUTPUT_BYTES - proof.aligned_after, 1_024);
    assert_eq!(proof.pruned.len(), 0);
    assert!(proof
        .retained
        .iter()
        .all(|row| row.reason.is_none()));
    assert!(proof
        .pruned
        .iter()
        .all(|row| row.reason != Some(MeshPruneReason::UnreadByPixel)));
}
