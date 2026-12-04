//! Cycle 84 (ADR-084): a translated **mesh** stage reads a title virtual
//! address through the live `MEMORY_SPACE` (space 2) page table on the Apple
//! GPU, fetches the exact bytes, renders, and records no GPU fault.
//!
//! Live boots `c83-late1`/`c84-probe1` showed every `MEMORY_SPACE` request as
//! `no_map` (`ranges == 0`, `bindings == 0`): the live daemon dropped the
//! guest's title-memory map, so a mesh library dereferencing a title VA through
//! space 2 read the zero fallback. This proof drives the mesh path end to end
//! with this repository's own `victory_shader::emit` lowering and Apple's
//! Metal Shader Converter.
//!
//! # The console program
//!
//! A one-wave triangle mesh program: lane `n` exports vertex
//! `(n & 1 ? 3 : -1, n & 2 ? 3 : -1, 0.5, w)` and every lane primitive
//! `(0, 1, 2)`. `w` is a `global_load_dword` at the 64-bit title address held
//! in `USER_DATA_SPACE` `b0` (`s[8:9]`: mesh user data follows the eight
//! system SGPRs). With the guest page holding `1.0f`
//! the triangle covers the target; with `w == 0` (the zero fallback a missing
//! table returns) every vertex is clipped and nothing is drawn. The pixel
//! stage writes constant white.
//!
//! # What is asserted
//!
//! * mapped VA: every pixel is exactly `[255, 255, 255, 255]`;
//! * a VA outside the map (same pipeline, same submission shape) draws
//!   nothing: the result depends on the mapped bytes, not on the program;
//! * `memory_space` telemetry: one map application, no misses, the table was
//!   bound for the mesh flush, and no flush was a `no_map` request;
//! * no command buffer failed (`async_submit_stats().failed` unchanged).
//!
//! Run serialised, with the debug layer:
//!
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked --profile diag -p victory-metal --target aarch64-apple-darwin \
//!   --test c84_memory_space_mesh_gpu -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! The caller holds the GPU lock (this file does not take it itself). When the
//! IRConverter worker or library is absent the test prints `SKIPPED` and
//! returns, never inventing a result. Clean-room: synthetic console words and a
//! synthetic page; no title binary, asset, name or shader byte.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::time::Duration;

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::ipc_host::BatchExecutor;
use victory_metal::compiler_pool::{CompileJob, CompilerPool, PoolConfig};
use victory_metal::macos::bindings::{RootParameterMap, RootSignatureLayout};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::memory_space_bind;
use victory_metal::macos::registry::{
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary,
    TextureFormat,
};
use victory_metal::macos::title_memory::TitleRange;
use victory_metal::wire;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, LoadOp, PipelineRef, RootConstantsV3,
    ScissorRect, StoreOp, SubmissionV3, Viewport,
};
use victory_shader::emit::{HostShader, SignatureFlags, emit, translated_pipeline_root_signature};
use victory_shader::native::{HwStage, MeshIo, NativeProgram, RootParam, RootType, StageIo};
use victory_shader::{Container, FourCC, ShaderError, io, ir, resource, structure};

const EDGE: u32 = 8;
/// A 64 KiB-aligned title address above 4 GiB, so both address halves matter.
const GUEST_ADDRESS: u64 = 0x1_2340_0000;
/// Outside the map: the table's miss path returns the zero block.
const UNMAPPED_ADDRESS: u64 = 0x1_5670_0000;
const PAGE_BYTES: usize = 64 * 1024;
const ALLOC_TARGET: u64 = 0xC84_01;
const MESH_HANDLE: u64 = 0xC84_0A;

// ----- console fixtures -----------------------------------------------------

/// `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}


const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
/// Inline constant 0.
const ZERO: u16 = 128;
/// Triangle (0, 1, 2), each corner's index in its 10-bit field.
const TRIANGLE: u32 = 1 << 10 | 2 << 20;

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr + offset`.
const fn global(op: u32, vdst: u8, vaddr: u8, data: u8, saddr: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        vaddr as u32 | (data as u32) << 8 | (saddr as u32) << 16 | (vdst as u32) << 24,
    ]
}

/// A `DXBC` container from parts (the shader crate's builder is test-only).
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

/// One console signature row.
struct Row<'a> {
    name: &'a str,
    index: u32,
    /// D3D system value (`0` arbitrary, `1` position, `64` target).
    sv: u32,
    register: u32,
    mask: u8,
    /// Raw component type (`3` is float32).
    raw: u32,
}

fn signature_part(rows: &[Row<'_>]) -> Vec<u8> {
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
        out.extend(row.raw.to_le_bytes());
        out.extend(row.register.to_le_bytes());
        out.extend([row.mask, 0, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    out.extend(names);
    out
}

/// Adds the translated pipeline's `RTS0` part to an emitted container.
///
/// `victory_shader::emit` writes `SFI0`/`ISG1`/`OSG1`/`PSV0`/`HASH`/`DXIL`
/// but no root signature (it is not a D3D12-bound shader). The converter
/// consumes the root signature embedded in the DXIL container, so the test
/// embeds the same serialized signature `translated_pipeline_root_signature`
/// describes, byte for byte.
fn embed_root_signature(container: &[u8], blob: &[u8]) -> Vec<u8> {
    let parsed = Container::parse(container).expect("emitted container parses");
    let mut parts: Vec<(FourCC, Vec<u8>)> = parsed
        .parts
        .iter()
        .map(|part| (part.fourcc, part.data.to_vec()))
        .collect();
    parts.push((FourCC(*b"RTS0"), blob.to_vec()));
    build_container(&parts)
}

/// Runs the repository's own emission pipeline for one console program.
fn translate(container: &[u8], native: &NativeProgram) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let raised = io::raise(&p, native)?;
    emit(&c, native, &p, &st, &raised, &res)
}

/// The triangle mesh program whose clip `w` is the dword at the title address
/// in `s[8:9]` (root constants `b0`).
fn title_w_mesh() -> Result<HostShader, ShaderError> {
    // Mesh (merged-stage) user data starts at s8, after the system SGPRs.
    let load = global(12, 7, 8, 0, 8, 0); // global_load_dword v7, v8, s[8:9]
    let words: Vec<u32> = vec![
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
        v_mov_b32(8, ZERO),
        load[0],
        load[1],
        S_WAITCNT_ALL,
        v_mov_b32(9, 0xFF), // v_mov_b32 v9, <literal>
        TRIANGLE,
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 10,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let osg = signature_part(&[Row {
        name: "SV_Position",
        index: 0,
        sv: 1,
        register: 0,
        mask: 0xF,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::OSG1, osg)]);
    translate(&container, &native)
}

/// A pixel program that writes `(1, 1, 1, 1)` with no root arguments.
fn constant_pixel() -> Result<HostShader, ShaderError> {
    let words: [u32; 5] = [
        v_mov_b32(2, 0xFF), // v_mov_b32 v2, <literal>
        0x3F80_0000,        // literal 1.0f
        0xF800_180F,        // exp mrt0 v2, v2, v2, v2 done vm
        0x0202_0202,
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    };
    let isg = signature_part(&[]);
    let osg = signature_part(&[Row {
        name: "SV_Target",
        index: 0,
        sv: 64,
        register: 0,
        mask: 0xF,
        raw: 3,
    }]);
    let container = build_container(&[(FourCC::ISG1, isg), (FourCC::OSG1, osg)]);
    translate(&container, &native)
}

// ----- converter ------------------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn resolve_var(name: &str) -> Option<PathBuf> {
    let raw = PathBuf::from(std::env::var_os(name)?);
    let candidates: Vec<PathBuf> = std::iter::once(raw.clone())
        .chain(std::env::current_dir().ok().map(|cwd| cwd.join(&raw)))
        .chain(std::iter::once(workspace_root().join(&raw)))
        .collect();
    candidates.into_iter().find(|path| path.is_file())
}

fn converter_paths() -> Result<(PathBuf, PathBuf), String> {
    let worker = resolve_var("VICTORY_IRCONVERTER_WORKER")
        .or_else(|| {
            let path =
                workspace_root().join("target/x86_64-apple-darwin/debug/victory-irconverter");
            path.is_file().then_some(path)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker (set VICTORY_IRCONVERTER_WORKER or build \
             target/x86_64-apple-darwin/debug/victory-irconverter)"
                .to_string()
        })?;
    let library = resolve_var("VICTORY_METAL_IRCONVERTER")
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|root| PathBuf::from(root).join("libmetalirconverter.dylib"))
                .filter(|path| path.is_file())
        })
        .or_else(|| {
            let path = PathBuf::from(std::env::var_os("HOME")?).join(
                "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                 D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
            );
            path.is_file().then_some(path)
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, library))
}

/// Sets the converter library variable for the life of one test, so the worker
/// subprocess resolves the same library this test checked.
struct ConverterEnv {
    old: Option<std::ffi::OsString>,
}

impl ConverterEnv {
    fn set(library: &Path) -> Self {
        let old = std::env::var_os("VICTORY_METAL_IRCONVERTER");
        // SAFETY: this binary runs with --test-threads=1 and no other test
        // reads this variable at the same time.
        unsafe { std::env::set_var("VICTORY_METAL_IRCONVERTER", library) };
        Self { old }
    }
}

impl Drop for ConverterEnv {
    fn drop(&mut self) {
        // SAFETY: see `ConverterEnv::set`.
        unsafe {
            match &self.old {
                Some(value) => std::env::set_var("VICTORY_METAL_IRCONVERTER", value),
                None => std::env::remove_var("VICTORY_METAL_IRCONVERTER"),
            }
        }
    }
}

fn translated_layout(reflection: &[u8]) -> RootSignatureLayout {
    let text = std::str::from_utf8(reflection).expect("reflection is UTF-8 JSON");
    RootSignatureLayout::from_converter_reflection_json(text).expect("reflection layout")
}

// ----- host pages -----------------------------------------------------------

struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn new(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes one aligned, writable allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset + bytes.len() <= self.len,
            "host page write out of bounds"
        );
        // SAFETY: the range is in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`.
        unsafe { free(self.ptr) };
    }
}

fn full_viewport() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: f64::from(EDGE),
        near: 0.0,
        far: 1.0,
    }
}

fn full_scissor() -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width: EDGE,
        height: EDGE,
    }
}

fn address_constants(address: u64) -> Vec<u8> {
    let mut constants = Vec::with_capacity(16);
    constants.extend_from_slice(&(address as u32).to_le_bytes());
    constants.extend_from_slice(&((address >> 32) as u32).to_le_bytes());
    constants.extend_from_slice(&0u32.to_le_bytes());
    constants.extend_from_slice(&0u32.to_le_bytes());
    constants
}

/// One render pass: clear to opaque black, select the mesh pipeline, give the
/// mesh stage `address` in `b0`, dispatch one group.
fn mesh_pass(sequence: u32, address: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: ALLOC_TARGET,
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
                pipeline_id: MESH_HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 0,
                bytes: address_constants(address),
            }),
            CommandV3::DispatchMesh(wire::DispatchMesh {
                pipeline_id: MESH_HANDLE,
                group_counts: [1, 1, 1],
                bindings: Vec::new(),
            }),
            CommandV3::EndRenderPass,
        ],
    }
}

#[test]
fn translated_mesh_stage_reads_a_title_va_through_the_live_memory_space_table() {
    let (worker, library) = match converter_paths() {
        Ok(paths) => paths,
        Err(reason) => {
            eprintln!("SKIPPED: {reason}; translated mesh MEMORY_SPACE proof not run");
            return;
        }
    };
    let _env = ConverterEnv::set(&library);

    let mesh = title_w_mesh().expect("mesh fixture translates");
    let pixel = constant_pixel().expect("pixel fixture translates");
    assert!(mesh.memory, "the mesh fixture reads title memory");
    assert!(!pixel.memory);

    let signature = translated_pipeline_root_signature(&[&mesh, &pixel], SignatureFlags::default())
        .expect("mesh root signature");
    let blob = signature.to_versioned_blob().expect("serialize root signature");
    let map = RootParameterMap::from_versioned_blob(&blob).expect("parse slot map");
    assert_eq!(map.len(), 3, "constants b0, page table t0, bitmap u0");

    let mesh_container = embed_root_signature(&mesh.dxil, &blob);
    let pixel_container = embed_root_signature(&pixel.dxil, &blob);
    let pool = CompilerPool::new(
        PoolConfig {
            workers: 1,
            queue_depth: 4,
            job_timeout: Duration::from_secs(120),
            cache_dir: None,
            converter_version: "victory-metal-test/c84-memory-space-mesh/1".to_string(),
        },
        Some(worker),
    );
    let ms = pool
        .compile_with_reflection(&CompileJob {
            id: 1,
            stage: 5,
            entry: "main",
            dxil: &mesh_container,
        })
        .expect("translated mesh stage");
    let ps = pool
        .compile_with_reflection(&CompileJob {
            id: 2,
            stage: 2,
            entry: "main",
            dxil: &pixel_container,
        })
        .expect("translated pixel stage");
    assert!(ms.metallib.starts_with(b"MTLB"));
    assert!(ps.metallib.starts_with(b"MTLB"));

    let ms_layout = translated_layout(&ms.reflection);
    let ps_layout = translated_layout(&ps.reflection);
    let memory_parameters = ms_layout
        .parameters()
        .iter()
        .filter(|parameter| parameter.space() == victory_shader::emit::MEMORY_SPACE)
        .count();
    assert_eq!(
        memory_parameters, 2,
        "the mesh stage declares t0 and u0 in MEMORY_SPACE (space 2)"
    );

    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let target = transport
        .create_render_target_2d(
            EDGE,
            EDGE,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("main".to_string()),
        object_entry: None,
        mesh_threadgroup: [32, 1, 1],
        object_threadgroup: [1, 1, 1],
        ..PipelineState::default()
    }
    .encode(RegistryPipelineStage::Mesh);
    transport
        .register_content_hashed_mesh_pipeline_stages(
            MESH_HANDLE,
            &[
                StageLibrary {
                    role: FunctionRole::Mesh,
                    metallib: &ms.metallib,
                    entry: "main",
                },
                StageLibrary {
                    role: FunctionRole::Fragment,
                    metallib: &ps.metallib,
                    entry: "main",
                },
            ],
            &state,
            PipelineAbi::mesh(Some(ms_layout), None, Some(ps_layout)).with_root_parameters(map),
        )
        .expect("mesh pipeline registers");

    // The guest page: 1.0f at offset 0, mapped at GUEST_ADDRESS.
    let mut guest_page = HostPage::new(PAGE_BYTES);
    guest_page.write(0, &1.0f32.to_le_bytes());
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let guest_id = unsafe { transport.register_zerocopy(guest_page.raw(), PAGE_BYTES) }
        .expect("guest allocation registers");

    let before = memory_space_bind::telemetry();
    let failed_before = transport.async_submit_stats().failed;
    BatchExecutor::set_title_memory_map(
        &transport,
        1,
        &[TitleRange {
            guest_address: GUEST_ADDRESS,
            buffer: guest_id,
            byte_offset: 0,
            length: PAGE_BYTES as u64,
        }],
    )
    .expect("map installs");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(target_id.0));

    // 1. The mapped address: the mesh stage fetches 1.0f, the triangle covers
    //    the target and every pixel is white.
    let (reply, stats) = transport
        .submit_v3_with_stats(&mesh_pass(1, GUEST_ADDRESS), &allocations)
        .expect("the mapped mesh pass executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("GPU completion");
    let mapped = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    assert_eq!(mapped.len(), (EDGE * EDGE) as usize);
    for (index, pixel) in mapped.iter().enumerate() {
        assert_eq!(
            *pixel,
            [255, 255, 255, 255],
            "pixel {index}: the mesh stage read w = 1.0f from the mapped title page"
        );
    }
    let after_mapped = memory_space_bind::telemetry();

    // 2. The same pass at an address the map does not name: the table's miss
    //    path yields w = 0, every vertex is clipped, the target stays black.
    let (reply, _) = transport
        .submit_v3_with_stats(&mesh_pass(2, UNMAPPED_ADDRESS), &allocations)
        .expect("the unmapped mesh pass executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("GPU completion");
    let unmapped = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    for (index, pixel) in unmapped.iter().enumerate() {
        assert_eq!(
            *pixel,
            [0, 0, 0, 255],
            "pixel {index}: an unmapped title VA reads zero, so nothing is drawn"
        );
    }

    let after = memory_space_bind::telemetry();
    assert_eq!(after.updates, before.updates + 1, "one map application");
    assert_eq!(after.ranges, 1, "one range installed");
    assert_eq!(after.pages, 1, "one 64 KiB page mapped");
    assert_eq!(after.misses, before.misses, "no flush missed the table");
    assert_eq!(after.no_map, before.no_map, "no MEMORY_SPACE request lacked a map");
    assert!(
        after_mapped.bindings > before.bindings,
        "the mesh flush bound the live table"
    );
    assert!(after.bindings >= before.bindings + 2, "both passes bound it");
    assert_eq!(
        transport.async_submit_stats().failed,
        failed_before,
        "no command buffer failed (no GPU page fault)"
    );

    transport
        .unregister_buffer(guest_id)
        .expect("unregister guest page");
    eprintln!(
        "C84 mesh MEMORY_SPACE proof: {} white pixels mapped, 0 unmapped; updates={} \
         bindings={} misses={} no_map={}",
        mapped.len(),
        after.updates - before.updates,
        after.bindings - before.bindings,
        after.misses - before.misses,
        after.no_map - before.no_map,
    );
}
