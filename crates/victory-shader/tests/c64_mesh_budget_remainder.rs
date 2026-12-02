//! Cycle 64: the last two live mesh/pixel signature classes inside Metal's
//! 32 KiB mesh-output budget.
//!
//! The live world-load mesh declares 128 vertices of a 300-byte vertex in
//! Metal's aligned layout (`38,400` bytes) with 62 packed components. The
//! paired pixel stages leave 20 or 21 OSG1 rows after pruning, and the
//! declared-order packing lands on `128 * 264 = 33,792` bytes, 1,024 over the
//! limit. The 21-row consumer reads every row; the 20-row consumer leaves the
//! first scalar unread. The packer now orders every non-position element in a
//! register row (not only the all-arbitrary rows) and jointly with the row
//! order, so the same 62 components lay out in `128 * 248 = 31,744` bytes
//! without dropping a semantic, a semantic index, a DXIL element ID, an
//! OSG1/PSG1/PSV0 field or a pixel-read channel.
//!
//! These are CPU-only fixtures built from public signature rows and ISA words;
//! no title bytes are used. The hardware readback is
//! `crates/victory-metal/tests/c64_mesh_budget_gpu.rs`.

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
    mesh_output_layout, mesh_pack_proof, translate, translate_linked,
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

/// The live 21-record declaration: the position and 20 arbitrary elements in
/// their own register rows, 62 packed components and 300 aligned bytes.
fn remaining_rows() -> Vec<Elem> {
    const COLUMNS: [u8; 20] = [
        1, 1, 1, 4, 4, 1, 4, 4, 4, 4, 1, 4, 1, 4, 4, 1, 4, 4, 4, 3,
    ];
    let mut rows = vec![Elem {
        name: "SV_Position",
        index: 0,
        sv: 1,
        row: 0,
        mask: 0xF,
        read: 0,
    }];
    for (index, &cols) in COLUMNS.iter().enumerate() {
        let mask = (1u8 << cols) - 1;
        rows.push(Elem {
            name: "TEXCOORD",
            index: index as u32,
            sv: 0,
            row: (index + 1) as u32,
            mask,
            read: mask,
        });
    }
    rows
}

/// The 20-record variant: the first scalar is not read by the pixel stage, so
/// the proof prunes it and keeps the other 20 rows.
fn one_scalar_unread() -> Vec<Elem> {
    let mut rows = remaining_rows();
    rows[1].read = 0;
    rows
}

/// A shape the search genuinely cannot fit: 31 full rows and one three-channel
/// row at 64 vertices, every row read (`64 * 540 = 34,560` aligned bytes).
fn over_budget_rows() -> Vec<Elem> {
    let mut rows = vec![Elem {
        name: "SV_Position",
        index: 0,
        sv: 1,
        row: 0,
        mask: 0xF,
        read: 0,
    }];
    for register in 1..=31u32 {
        rows.push(Elem {
            name: "TEXCOORD",
            index: register - 1,
            sv: 0,
            row: register,
            mask: 0xF,
            read: 0xF,
        });
    }
    rows.push(Elem {
        name: "TEXCOORD",
        index: 31,
        sv: 0,
        row: 32,
        mask: 0x7,
        read: 0x7,
    });
    rows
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

/// One `OSG1` part with the declared rows.
fn live_mesh_part(rows: &[Elem]) -> Vec<u8> {
    signature_part(rows)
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
    pair_at(rows, VERTICES)
}

/// The same pair with a chosen declared vertex maximum.
fn pair_at(rows: &[Elem], vertices: u32) -> Pair {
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
            max_vertices: vertices,
            max_primitives: PRIMITIVES,
            topology: 2,
            lds_bytes: 0,
        }),
        code: mesh_words(rows, 21).iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mesh = build_container(&[
        (FourCC::DXIL, xdat_part(&mesh_native)),
        (FourCC::OSG1, live_mesh_part(rows)),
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

/// Prints Metal's aligned layout row by row: each emitted element's byte
/// count, the offset it starts at, and the padding the fold inserts before it.
fn print_layout(dxil: &[u8], label: &str) {
    let rows = parse_rows(dxil, FourCC::OSG1);
    let mut end = 16u32;
    let mut packed = 16u32;
    eprintln!("{label}: {} rows, position head 16 B", rows.len());
    for row in &rows {
        if row.kind == 1 {
            continue;
        }
        let size = 4 * u32::from(row.mask.count_ones().max(1));
        let aligned = end.next_multiple_of(size) + size;
        let padding = aligned - end - size;
        eprintln!(
            "  {:<28} idx {:<2} kind {:<2} reg {:<2} mask {:#04x} {size:>2} B \
             at {end:>3} padding {padding:>2} -> {aligned:>3}",
            row.name, row.index, row.kind, row.register, row.mask
        );
        end = aligned;
        packed += size;
    }
    eprintln!("  aligned total {end} B, packed {packed} B, padding {} B", end - packed);
}

// ----- tests ----------------------------------------------------------------

/// Every declared row appears exactly once as retained or pruned.
fn assert_partition(rows: &[Elem], proof: &MeshPackProof) {
    let mut got: Vec<(String, u32)> = proof
        .retained
        .iter()
        .chain(&proof.pruned)
        .map(|r| (r.name.clone(), r.index))
        .collect();
    got.sort();
    let mut want: Vec<(String, u32)> =
        rows.iter().map(|r| (r.name.to_string(), r.index)).collect();
    want.sort();
    assert_eq!(got, want, "every declared row is accounted for once");
}

/// The linkage invariant: every retained mesh output keeps its semantic, index
/// and kind, and the pixel input of the same name/index reads only channels
/// the mesh still declares.
fn assert_linkage(rows: &[Elem], linked_mesh: &[u8], linked_pixel: &[u8]) {
    let mesh_rows = parse_rows(linked_mesh, FourCC::OSG1);
    let pixel_rows = parse_rows(linked_pixel, FourCC::ISG1);
    for declared in rows {
        let Some((col, cols)) = declared.kept_span() else {
            continue;
        };
        let kept_mask = (((1u16 << cols) - 1) as u8) << col;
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
    }
    // The position survives as a system value.
    assert!(mesh_rows.iter().any(|row| row.kind == 1 && row.index == 0));
}

/// The 21-row live class packs inside the budget with every row kept.
#[test]
fn the_twenty_one_row_class_fits() {
    let rows = remaining_rows();
    let declared = pair(&rows);
    let standalone = translate(&declared.mesh).expect("the standalone mesh translates");
    let layout = mesh_output_layout(&standalone.dxil)
        .expect("the emitted container parses")
        .expect("a mesh output declaration");
    assert_eq!(layout.vertices, VERTICES);
    assert_eq!(layout.primitives, PRIMITIVES);
    assert_eq!(layout.aligned_before, 38_400);
    assert_eq!(layout.packed_before, 31_744);
    assert!(!fits_mesh_output_budget(&standalone.dxil).expect("measurable"));

    let emitted_pixel = translate(&declared.pixel).expect("the standalone pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    proof_footprint(&proof);
    print_layout(&standalone.dxil, "21-row declared");
    assert!(proof.linkage_proven, "{proof:?}");
    assert_eq!(proof.declared_aligned, 38_400);
    assert_eq!(proof.declared_packed, 31_744);
    assert_eq!(proof.retained.len(), 21, "every declared row is read");
    assert!(proof.pruned.is_empty());
    assert!(proof.fits, "{proof:?}");
    assert!(proof.aligned_after <= METAL_MESH_OUTPUT_BYTES);
    assert!(proof.packed_after <= METAL_MESH_OUTPUT_BYTES);
    assert_partition(&rows, &proof);

    let (linked_mesh, linked_pixel) =
        translate_linked(&declared.mesh, Some(&declared.pixel), Options::default())
            .expect("the 21-row pair links inside the budget");
    let linked_pixel = linked_pixel.expect("a paired pixel stage");
    let linked_layout = mesh_output_layout(&linked_mesh.dxil)
        .expect("the linked container parses")
        .expect("a mesh output declaration");
    assert!(fits_mesh_output_budget(&linked_mesh.dxil).expect("measurable"));
    eprintln!(
        "21-row linked: aligned {} packed {}",
        linked_layout.aligned_after, linked_layout.packed_after
    );
    assert_eq!(psv0_shape(&linked_mesh.dxil), Some((13, VERTICES, PRIMITIVES)));
    assert_eq!(psv0_shape(&linked_pixel.dxil).map(|shape| shape.0), Some(0));
    assert_linkage(&rows, &linked_mesh.dxil, &linked_pixel.dxil);
}

/// The 20-row live class prunes the one unread scalar and still fits every
/// row the pixel stage reads.
#[test]
fn the_twenty_row_class_fits_after_pruning_one_scalar() {
    let rows = one_scalar_unread();
    let declared = pair(&rows);
    let standalone = translate(&declared.mesh).expect("the standalone mesh translates");
    let emitted_pixel = translate(&declared.pixel).expect("the standalone pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    proof_footprint(&proof);
    print_layout(&standalone.dxil, "20-row declared");
    assert!(proof.linkage_proven, "{proof:?}");
    assert_eq!(proof.declared_aligned, 38_400);
    assert_eq!(proof.declared_packed, 31_744);
    assert_eq!(proof.retained.len(), 20);
    assert_eq!(proof.pruned.len(), 1);
    assert_eq!(proof.pruned[0].index, 0);
    assert_eq!(proof.pruned[0].reason, Some(MeshPruneReason::UnreadByPixel));
    assert_eq!(proof.packed_after, 31_232);
    assert!(proof.aligned_after <= METAL_MESH_OUTPUT_BYTES);
    assert!(proof.fits, "{proof:?}");
    assert_partition(&rows, &proof);

    let (linked_mesh, linked_pixel) =
        translate_linked(&declared.mesh, Some(&declared.pixel), Options::default())
            .expect("the 20-row pair links inside the budget");
    let linked_pixel = linked_pixel.expect("a paired pixel stage");
    assert!(fits_mesh_output_budget(&linked_mesh.dxil).expect("measurable"));
    assert_eq!(psv0_shape(&linked_mesh.dxil), Some((13, VERTICES, PRIMITIVES)));
    assert_eq!(psv0_shape(&linked_pixel.dxil).map(|shape| shape.0), Some(0));
    assert_linkage(&rows, &linked_mesh.dxil, &linked_pixel.dxil);
}

/// A pair that the search cannot fit keeps the named refusal with its exact
/// measured numbers: nothing is truncated.
#[test]
fn a_pair_the_search_cannot_fit_keeps_the_named_refusal() {
    let rows = over_budget_rows();
    let declared = pair_at(&rows, 64);
    let standalone = translate(&declared.mesh).expect("the standalone mesh translates");
    let emitted_pixel = translate(&declared.pixel).expect("the standalone pixel translates");
    let proof = mesh_pack_proof(&standalone.dxil, Some(&emitted_pixel.dxil))
        .expect("the proof parses the container")
        .expect("a mesh output declaration");
    proof_footprint(&proof);
    assert!(proof.linkage_proven, "{proof:?}");
    assert_eq!(proof.declared_aligned, 33_792);
    assert_eq!(proof.declared_packed, 33_536);
    assert!(proof.pruned.is_empty());
    assert_eq!(proof.retained.len(), 33);
    assert!(!proof.fits);
    assert!(proof.aligned_after > METAL_MESH_OUTPUT_BYTES);
    assert_partition(&rows, &proof);

    let error = translate_linked(&declared.mesh, Some(&declared.pixel), Options::default())
        .expect_err("an all-read over-budget pair cannot fit");
    let ShaderError::Unsupported { what, .. } = &error else {
        panic!("expected the named refusal, saw {error}");
    };
    assert!(what.contains("exceed 32 KiB"), "the exact limit: {what}");
    assert!(what.contains("declared_aligned=33792"), "{what}");
    assert!(what.contains("declared_packed=33536"), "{what}");
    assert!(what.contains("aligned=33792"), "{what}");
    assert!(what.contains("packed=33536"), "{what}");
    assert!(what.contains("required=33792"), "{what}");
    assert!(what.contains("rows=33"), "{what}");
    assert!(what.contains("limit=32768"), "{what}");
    eprintln!("refused 32-row pair: {what}");
}
