//! Cycle 63 hardware proof for the live 22-row mesh/pixel pair.
//!
//! The CPU proof (`crates/victory-shader/tests/c63_mesh_budget.rs`) shows the
//! live declaration's 39,424 B packs to 128 * 248 = 31,744 B after the pixel's
//! channel trim. This test converts the linked pair with the real IRConverter,
//! creates the Metal mesh
//! pipeline, dispatches one 128-thread group and reads the rendered pixels
//! back. Every texel must be the interpolated `TEXCOORD21` the mesh stage
//! wrote (0.25/0.5/0.75/1.0), proving the attribute the pixel stage
//! interpolates is the exact value the mesh stage wrote.
//!
//! Run with:
//! ```text
//! VICTORY_IRCONVERTER_WORKER=<x86_64 victory-irconverter> \
//! VICTORY_METAL_IRCONVERTER=<libmetalirconverter.dylib> \
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//! cargo test -p victory-metal --target aarch64-apple-darwin \
//!     --test c63_mesh_budget_gpu -- --ignored --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::irconverter::{ProcessWorker, translate_dxil_with};
use victory_metal::macos::mesh::{MeshPipeline, MeshPipelineSpec};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::{self, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, LoadOp, PipelineRef, StoreOp, SubmissionV3,
};
use victory_shader::emit::{
    METAL_MESH_OUTPUT_BYTES, Options, mesh_output_layout, mesh_outputs, translate, translate_linked,
};
use victory_shader::native::{MeshIo, NativeProgram, PsInput, StageIo, Usage, VsOutput};
use victory_shader::{FourCC, HwStage};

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


// ----- IRConverter worker ---------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn resolve_var(name: &str) -> Option<PathBuf> {
    let raw = PathBuf::from(std::env::var_os(name)?);
    if raw.is_absolute() {
        return raw.is_file().then_some(raw);
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(&raw));
    }
    candidates.push(workspace_root().join(&raw));
    candidates.into_iter().find(|path| path.is_file())
}

fn converter_paths() -> Result<(PathBuf, PathBuf), String> {
    let worker = resolve_var("VICTORY_IRCONVERTER_WORKER")
        .or_else(|| {
            let path = workspace_root().join("target/x86_64-apple-darwin/debug/victory-irconverter");
            path.is_file().then_some(path)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker: build it with \
             `cargo build -p victory-metal --bin victory-irconverter \
             --target x86_64-apple-darwin` or set VICTORY_IRCONVERTER_WORKER"
                .to_string()
        })?;
    let library = resolve_var("VICTORY_METAL_IRCONVERTER")
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|path| path.is_file())
        })
        .or_else(|| {
            std::env::var("HOME").ok().and_then(|home| {
                let path = PathBuf::from(home).join(
                    "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                     D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
                );
                path.is_file().then_some(path)
            })
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, library))
}

fn convert(worker: &Path, library: &Path, dxil: &[u8], label: &str) -> Result<Vec<u8>, String> {
    let worker = ProcessWorker::new(worker.to_path_buf(), library.to_path_buf());
    match translate_dxil_with(
        None,
        &worker,
        dxil,
        "main",
        0,
        None,
        &TranslationOptions::default(),
        &[],
    ) {
        Ok(outcome) if !outcome.metallib.is_empty() => Ok(outcome.metallib),
        Ok(_) => Err(format!("{label}: IRConverter returned an empty metallib")),
        Err(error) => Err(format!("{label}: {error}")),
    }
}

// ----- test -----------------------------------------------------------------

const EDGE: u32 = 16;

/// Converts the live pair, creates the mesh pipeline, draws one threadgroup
/// into a 16x16 target and returns the texels.
fn draw_live_pair(
    transport: &DirectMetalTransport,
    worker: &Path,
    library: &Path,
    fixture: &Pair,
    label: &str,
) -> (Vec<[u8; 4]>, usize, usize) {
    let standalone = translate(&fixture.mesh).expect("the standalone mesh translates");
    let declared = mesh_output_layout(&standalone.dxil)
        .expect("the emitted mesh container parses")
        .expect("a mesh output declaration");
    assert_eq!(declared.aligned_before, 39_424, "{label}: the live class");

    let (linked_mesh, linked_pixel) =
        translate_linked(&fixture.mesh, Some(&fixture.pixel), Options::default())
            .unwrap_or_else(|e| panic!("{label}: the pair must link: {e}"));
    let linked_pixel = linked_pixel.expect("a paired pixel stage");
    let layout = mesh_output_layout(&linked_mesh.dxil)
        .expect("the linked container parses")
        .expect("a mesh output declaration");
    assert_eq!(layout.aligned_after, 31_744, "{label}: the joint footprint");
    assert!(
        layout.aligned_after <= METAL_MESH_OUTPUT_BYTES,
        "{label}: carried {} B fits",
        layout.aligned_after
    );
    let packed = mesh_outputs(&linked_mesh.dxil)
        .expect("the linked mesh declares outputs")
        .bytes();
    let carried = packed.max(layout.aligned_after);
    assert_eq!(carried, 31_744, "{label}: Metal counts the aligned layout");

    let mesh_lib = convert(worker, library, &linked_mesh.dxil, "mesh").expect("mesh conversion");
    let pixel_lib =
        convert(worker, library, &linked_pixel.dxil, "pixel").expect("pixel conversion");
    eprintln!(
        "{label}: declared {} B -> carried {} B ({} aligned / {} packed, {} vertices)",
        declared.aligned_before, carried, layout.aligned_after, packed, layout.vertices
    );

    let spec = MeshPipelineSpec {
        max_total_threads_per_mesh_threadgroup: THREADS as usize,
        mesh_output_bytes: carried as usize,
        ..MeshPipelineSpec::new(vec![PixelFormat::Rgba8Unorm], None, [THREADS, 1, 1])
    };
    assert_eq!(spec.threads_per_mesh_threadgroup, [THREADS, 1, 1]);
    assert!(spec.mesh_output_bytes <= METAL_MESH_OUTPUT_BYTES as usize);
    let pipeline = MeshPipeline::from_metallibs(
        transport, &mesh_lib, "main", None, &pixel_lib, "main", &spec,
    )
    .unwrap_or_else(|e| panic!("{label}: the packed pipeline should be created: {e}"));
    let pipeline_id = transport
        .register_mesh_pipeline(pipeline)
        .expect("mesh pipeline should register");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("mesh render target should be created");
    let target_id = transport
        .register_render_target(&target)
        .expect("mesh render target should register");
    let mut allocations = HashMap::new();
    allocations.insert((1u64, 1u32), VmBufferId(target_id.0));
    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                }],
                depth_stencil: None,
            }),
            CommandV3::SetMeshPipeline(PipelineRef {
                pipeline_id: pipeline_id.0,
            }),
            CommandV3::DispatchMesh(wire::DispatchMesh {
                pipeline_id: pipeline_id.0,
                group_counts: [1, 1, 1],
                bindings: Vec::new(),
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("mesh submission should execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "{label}: submission status");
    assert_eq!(stats.command_buffers, 1, "{label}: one command buffer");
    assert_eq!(stats.render_encoders, 1, "{label}: one render encoder");
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("mesh target should read back");
    assert_eq!(pixels.len(), (EDGE * EDGE) as usize);
    (pixels, carried as usize, layout.aligned_after as usize)
}

/// Hardware proof of the live 22-row pair: the linked pipeline creates inside
/// the output budget, the 128-thread mesh group dispatches, and every texel is
/// the exact `TEXCOORD21` the mesh stage wrote.
#[test]
#[ignore]
fn the_live_22_row_pair_draws_the_exact_attribute() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("skipped: {reason}");
            return;
        }
    };
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("skipped: no Metal device ({error})");
            return;
        }
    };
    let device = transport.device_info().expect("device info");
    let fixture = pair(&live_rows());
    let (pixels, carried, aligned) =
        draw_live_pair(&transport, &worker, &library, &fixture, "live-22-row");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel,
            [64, 128, 191, 255],
            "texel {index} must be TEXCOORD21's interpolated 0.25/0.5/0.75/1.0"
        );
    }
    eprintln!(
        "GPU: live pair carried {carried} B ({aligned} aligned, limit {METAL_MESH_OUTPUT_BYTES}) \
         and drew {} exact texels on {}",
        EDGE * EDGE,
        device.name_str()
    );
}
