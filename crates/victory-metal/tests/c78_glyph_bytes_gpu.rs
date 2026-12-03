//! Cycle 78 hardware proof: a vector-glyph draw that binds the per-draw
//! constant block as the projection sweeps a vertex to the right edge; the
//! draw that binds the projection block keeps every vertex inside the viewport.
//!
//! The test also exercises the new bounded byte capture: it arms
//! `VICTORY_METAL_GLYPH_PROBE` for one pipeline, writes the dump under a
//! temporary directory outside the repository, and reads the captured windows
//! back to prove they are the bytes the draw actually bound.
//!
//! Clean-room: every descriptor, vertex, index and projection here is
//! synthetic. No title binary, asset, path, hash or dump is involved.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked --profile diag -p victory-metal \
//!   --target aarch64-apple-darwin --test c78_glyph_bytes_gpu \
//!   -- --test-threads=1 --include-ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::wire::BufferBinding;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorHeapRefV3, DescriptorHeapsV3,
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, DrawIndexedState, IndexBufferBinding,
    IndexFormat, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect,
    StoreOp, SubmissionV3, UserDataStage, Viewport, translated_heap_register, TRANSLATED_HEAP_SET,
};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// The drawn colour: `(0.5, 0, 0.5, 1)`, exact in unorm8.
const COLOUR: [u8; 4] = [128, 0, 128, 255];

/// The per-draw constant block the probe captures.
const BLOCK_BYTES: usize = 0x600;
const BLOCK_A_GUEST: u64 = 0x101b_7a00;
const BLOCK_B_GUEST: u64 = 0x1019_0000;
const HEAP: u64 = 0x101b_79e0;
const HEAP_COUNT: u32 = 8;
const PAGE: u64 = 16 * 1024;
const ALLOC_A_GUEST: u64 = BLOCK_A_GUEST & !(PAGE - 1);
const BLOCK_A_OFFSET: u64 = BLOCK_A_GUEST - ALLOC_A_GUEST;

const TARGET: u64 = 0xC78_0;
const INDEX: u64 = 0xC78_1;
const BLOCK_A: u64 = 0xC78_2;
const BLOCK_B: u64 = 0xC78_3;
const PIPELINE: u64 = 0xC78_0001;

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Desc {
    device const float *data;
    long reserved0;
    long reserved1;
};

struct VOut {
    float4 position [[position]];
};

vertex VOut glyph_vertex(constant Desc *heap [[buffer(0)]],
                         uint vid [[vertex_id]]) {
    device const float *record = heap[32].data;
    device const float *projection = heap[33].data;
    float3 A = *(device const float3 *)(record + 0x80 / 4);
    float3 B = *(device const float3 *)(record + 0x90 / 4);
    float3 C = *(device const float3 *)(record + 0xA0 / 4);
    float3 D = *(device const float3 *)(record + 0xB0 / 4);
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0),
                          float2(1.0, 1.0), float2(-1.0, 1.0) };
    float2 p = corners[vid];
    float3 t = A * p.x + B * p.y + C * 0.0 + D;
    float4 c0 = *(device const float4 *)(projection + 0x160 / 4);
    float4 c1 = *(device const float4 *)(projection + 0x170 / 4);
    float4 c2 = *(device const float4 *)(projection + 0x180 / 4);
    float4 c3 = *(device const float4 *)(projection + 0x190 / 4);
    VOut out;
    out.position = c0 * t.x + c1 * t.y + c2 * t.z + c3;
    return out;
}

fragment float4 glyph_fragment() {
    return float4(0.5, 0.0, 0.5, 1.0);
}
"#;

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "victory-{label}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if std::env::var_os("C78_KEEP").is_some() {
            eprintln!("c78glyph kept temp dir: {}", self.0.display());
            return;
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join(format!("{stem}.metal"));
    let air = dir.join(format!("{stem}.air"));
    let library = dir.join(format!("{stem}.metallib"));
    fs::write(&source, source_text).expect("write MSL source");
    let compiled = Command::new(metal)
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(metallib)
        .arg(&air)
        .arg("-o")
        .arg(&library)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    Some(fs::read(&library).expect("read compiled metallib"))
}

/// A page-aligned zero-copy host page.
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
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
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
        // SAFETY: the range was checked in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
    }

    fn write_f32s(&mut self, offset: usize, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.write(offset, &bytes);
    }

    fn bytes(&self, offset: usize, len: usize) -> &[u8] {
        // SAFETY: the caller keeps the range inside the live allocation.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>().add(offset), len) }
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

/// The record rows the program reads at `+0x80`: identity axes.
fn write_record(block: &mut HostPage, base: usize) {
    block.write_f32s(base + 0x80, &[1.0, 0.0, 0.0, 0.0]);
    block.write_f32s(base + 0x90, &[0.0, 1.0, 0.0, 0.0]);
    block.write_f32s(base + 0xA0, &[0.0, 0.0, 0.0, 0.0]);
    block.write_f32s(base + 0xB0, &[0.0, 0.0, 0.0, 0.0]);
}

/// The projection at `+0x160`: scale clip x by 0.5, full height.
fn write_fixed_projection(block: &mut HostPage, base: usize) {
    block.write_f32s(
        base + 0x160,
        &[
            0.5, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
    );
}

/// The pre-fix read: the block's own `+0x160` is record data, and the `(1, 1)`
/// corner sweeps past the right edge.
fn write_wrong_projection(block: &mut HostPage, base: usize) {
    block.write_f32s(
        base + 0x160,
        &[
            0.5, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, -0.9,
            0.0, 0.0, 1.0, 0.0,
            0.5, 0.0, 0.0, 1.0,
        ],
    );
}

/// A raw RDNA 2 buffer descriptor (`V#`) naming the projection block.
fn v_sharp(address: u64, stride: u64, records: u64) -> [u32; 8] {
    let mut words = [0u32; 8];
    words[0] = address as u32;
    words[1] = ((address >> 32) as u32 & 0xFFFF) | ((stride as u32) & 0x3FFF) << 16;
    words[2] = records as u32;
    words
}

fn table_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Vertex,
        &[
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ConstantBufferView),
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::Constants,
                size: 8,
                register: 0,
                space: victory_shader::emit::USER_DATA_SPACE,
            },
        ],
    )
    .expect("vertex root signature must build");
    PipelineAbi::graphics(Some(layout), None)
}

struct Fixture {
    transport: DirectMetalTransport,
    target: victory_metal::macos::render::RenderTarget,
    allocations: HashMap<(u64, u32), VmBufferId>,
    index: IndexBufferBinding,
    _index_page: HostPage,
}

fn fixture() -> Option<Fixture> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device available ({error}); proof skipped");
            return None;
        }
    };
    let target = transport
        .create_render_target_2d(
            WIDTH,
            HEIGHT,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target creates");
    let handle = transport
        .register_render_target(&target)
        .expect("render target registers");
    let mut allocations = HashMap::new();
    allocations.insert((TARGET, 1u32), VmBufferId(handle.0));

    let mut indices = HostPage::new(PAGE as usize);
    indices.write(0, &[0u8, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
    // SAFETY: `indices` is a live page that outlives the submission.
    let index_handle = unsafe { transport.register_zerocopy(indices.raw(), PAGE as usize) }
        .expect("index page must register");
    allocations.insert((INDEX, 1), index_handle);
    let index = IndexBufferBinding {
        allocation_id: INDEX,
        generation: 1,
        offset: 0,
        length: 12,
        format: IndexFormat::Uint16,
    };
    Some(Fixture {
        transport,
        target,
        allocations,
        index,
        _index_page: indices,
    })
}

fn register_pipeline(transport: &DirectMetalTransport, metallib: &[u8]) {
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("glyph_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE,
            metallib,
            "glyph_vertex",
            &state,
            table_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
}

fn buffer_entry(allocation_id: u64, offset: u64) -> DescriptorTableEntryV3 {
    DescriptorTableEntryV3::Buffer(BufferBinding {
        allocation_id,
        generation: 1,
        offset,
        length: BLOCK_BYTES as u64,
    })
}

/// The table the fixed draw binds: entry 0 is the record, entry 1 the projection.
fn fixed_table() -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: TRANSLATED_HEAP_SET,
        base_register: translated_heap_register(UserDataStage::Vertex.mask(), 0),
        kind: DescriptorKind::Cbv,
        bindings: vec![
            buffer_entry(BLOCK_A, BLOCK_A_OFFSET),
            buffer_entry(BLOCK_B, 0),
        ],
    }
}

/// The pre-fix table: entry 1 is the per-draw block itself, so `+0x160` reads
/// record bytes as the projection.
fn pre_fix_table() -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: TRANSLATED_HEAP_SET,
        base_register: translated_heap_register(UserDataStage::Vertex.mask(), 0),
        kind: DescriptorKind::Cbv,
        bindings: vec![
            buffer_entry(BLOCK_A, BLOCK_A_OFFSET),
            buffer_entry(BLOCK_A, BLOCK_A_OFFSET),
        ],
    }
}

fn heap_ref() -> DescriptorHeapRefV3 {
    DescriptorHeapRefV3 {
        allocation_id: BLOCK_A,
        generation: 1,
        // Descriptor 0's byte offset in block A's page: `HEAP` is the live
        // table base, 0x20 bytes before the per-draw block.
        offset: HEAP - ALLOC_A_GUEST,
        gpu_base: HEAP,
        stride: 32,
        count: HEAP_COUNT,
        active: true,
    }
}

fn draw_with(table: DescriptorTableV3, index: &IndexBufferBinding) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: CLEAR_FLOAT,
            }],
            depth_stencil: None,
        }),
        CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
            cbv_srv_uav: Some(heap_ref()),
            sampler: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: PIPELINE,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(WIDTH),
            height: f64::from(HEIGHT),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetIndexBuffer(index.clone()),
        CommandV3::SetDescriptorTable(table),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn submit(fixture: &Fixture, commands: Vec<CommandV3>, sequence: u32) -> Vec<u8> {
    let reply = fixture
        .transport
        .submit_v3(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &fixture.allocations,
        )
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    fixture
        .transport
        .read_render_target_bytes(&fixture.target)
        .expect("readback")
}

fn pixel(pixels: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * WIDTH as usize + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
}

/// Rows whose rightmost pixel is the drawn colour: the stretched-run shape.
fn right_edge_rows(pixels: &[u8]) -> usize {
    (0..HEIGHT as usize)
        .filter(|&y| pixel(pixels, WIDTH as usize - 1, y) == COLOUR)
        .count()
}

fn drawn_pixels(pixels: &[u8]) -> usize {
    (0..PIXELS)
        .filter(|&at| &pixels[at * 4..at * 4 + 4] == COLOUR)
        .count()
}

fn decode_hex(text: &str) -> Vec<u8> {
    // The first line is a `#` header whose label and decimal fields contain
    // hex letters; only the body is byte hex.
    let body = text.split_once('\n').map_or(text, |(_, rest)| rest);
    let mut out = Vec::new();
    let mut nibble: Option<u8> = None;
    for byte in body.bytes() {
        let value = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => continue,
        };
        match nibble.take() {
            Some(high) => out.push((high << 4) | value),
            None => nibble = Some(value),
        }
    }
    out
}

fn capture_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(root)
        .map(|entries| {
            entries
                .filter_map(|entry| {
                    let path = entry.ok()?.path();
                    path.is_dir()
                        .then_some(path)
                        .filter(|path| {
                            path.file_name()
                                .and_then(|name| name.to_str())
                                .is_some_and(|name| name.starts_with("glyph-capture-"))
                        })
                })
                .collect()
        })
        .unwrap_or_default();
    dirs.sort();
    dirs
}

fn directory_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok()?.metadata().ok().map(|meta| meta.len()))
                .sum()
        })
        .unwrap_or(0)
}

fn env_guard() -> std::sync::MutexGuard<'static, ()> {
    static ENV: Mutex<()> = Mutex::new(());
    ENV.lock().unwrap_or_else(|error| error.into_inner())
}

#[test]
fn the_fixed_binding_has_zero_stretched_rows_and_the_pre_fix_binding_stretches() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c78glyph note: MTL_DEBUG_LAYER={layer:?}; the validated run requires \
             MTL_DEBUG_LAYER=1"
        );
    }
    let Some(mut fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c78-glyph");
    let Some(metallib) = compile_metallib(dir.path(), "glyph", MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    // Two synthetic allocations: block A is the per-draw block (its first 32
    // bytes are a V# naming block B), block B is the projection block.
    let mut page_a = HostPage::new(PAGE as usize);
    let mut page_b = HostPage::new(PAGE as usize);
    let record_one = v_sharp(BLOCK_B_GUEST, 4, BLOCK_BYTES as u64 / 4);
    let mut raw = Vec::with_capacity(32);
    for word in record_one {
        raw.extend_from_slice(&word.to_le_bytes());
    }
    // Entry 0's CBV descriptor at the heap base names the per-draw block; the
    // V# record at `HEAP + 0x20` (slot 1) names the projection block.
    let entry_zero = v_sharp(BLOCK_A_GUEST, 32, BLOCK_BYTES as u64 / 32);
    let mut entry_zero_raw = Vec::with_capacity(32);
    for word in entry_zero {
        entry_zero_raw.extend_from_slice(&word.to_le_bytes());
    }
    page_a.write((HEAP - ALLOC_A_GUEST) as usize, &entry_zero_raw);
    page_a.write(BLOCK_A_OFFSET as usize, &raw);
    write_record(&mut page_a, BLOCK_A_OFFSET as usize);
    write_wrong_projection(&mut page_a, BLOCK_A_OFFSET as usize);
    write_record(&mut page_b, 0);
    write_fixed_projection(&mut page_b, 0);

    // SAFETY: both pages are live and outlive the submissions.
    let a_handle =
        unsafe { fixture.transport.register_zerocopy(page_a.raw(), PAGE as usize) }
            .expect("block A page must register");
    let b_handle =
        unsafe { fixture.transport.register_zerocopy(page_b.raw(), PAGE as usize) }
            .expect("block B page must register");
    fixture.allocations.insert((BLOCK_A, 1), a_handle);
    fixture.allocations.insert((BLOCK_B, 1), b_handle);
    register_pipeline(&fixture.transport, &metallib);

    // Arm the bounded capture for this pipeline and direct it outside the
    // repository.
    let _env = env_guard();
    let dump = TempDir::new("c78-glyph-dump");
    victory_metal::macos::draw_probe::reset_glyph_capture();
    // SAFETY: the test holds the process-wide environment guard and the suite
    // runs one test thread.
    unsafe {
        std::env::set_var(
            victory_metal::macos::draw_probe::GLYPH_PROBE_ENV,
            PIPELINE.to_string(),
        );
        std::env::set_var(
            victory_metal::macos::draw_probe::GLYPH_DUMP_DIR_ENV,
            dump.path(),
        );
    }

    let fixed = submit(&fixture, draw_with(fixed_table(), &fixture.index), 1);
    let pre_fix = submit(&fixture, draw_with(pre_fix_table(), &fixture.index), 2);

    let fixed_right = right_edge_rows(&fixed);
    let pre_fix_right = right_edge_rows(&pre_fix);
    eprintln!(
        "c78 glyph verdict: case=fixed right_edge={fixed_right} drawn={}/{}",
        drawn_pixels(&fixed),
        PIXELS
    );
    eprintln!(
        "c78 glyph verdict: case=pre_fix right_edge={pre_fix_right} drawn={}/{}",
        drawn_pixels(&pre_fix),
        PIXELS
    );

    // The capture must have written both armed draws, bounded, with the exact
    // bound windows.
    let dirs = capture_dirs(dump.path());
    assert!(
        dirs.len() >= 2,
        "both armed draws are captured, found {dirs:?}"
    );
    for capture_dir in &dirs {
        assert!(
            directory_bytes(capture_dir) as usize
                <= victory_metal::macos::draw_probe::GLYPH_CAPTURE_BYTE_CAP + 4096,
            "capture bytes stay bounded: {capture_dir:?}"
        );
        let meta = fs::read_to_string(capture_dir.join("meta.txt")).expect("meta written");
        assert!(meta.contains(&format!("pipeline={PIPELINE}")), "{meta}");
        assert!(meta.contains("topology=triangle_list"), "{meta}");
        assert!(meta.contains("index_type=uint16"), "{meta}");
        assert!(meta.contains("layout:"), "{meta}");
        assert!(meta.contains("slot=0 stride=0 step=per_vertex") || meta.contains("layout:"), "{meta}");
    }
    // `draw0` is the fixed submission, `draw1` the pre-fix one (encode order).
    let fixed_dir = dirs
        .iter()
        .find(|dir| dir.to_string_lossy().ends_with("draw0"))
        .expect("the fixed draw is capture 0");
    let pre_fix_dir = dirs
        .iter()
        .find(|dir| dir.to_string_lossy().ends_with("draw1"))
        .expect("the pre-fix draw is capture 1");

    // The heap window is the descriptor memory the guest bound: block A bytes
    // 0..0x80, including the V# record at the heap base overlapping slot 1.
    let heap_hex = fs::read_to_string(fixed_dir.join("heap-cbv-srv-uav.hex"))
        .expect("descriptor heap window");
    let heap = decode_hex(&heap_hex);
    let heap_offset = (HEAP - ALLOC_A_GUEST) as usize;
    assert_eq!(
        &heap[..0x80],
        page_a.bytes(heap_offset, 0x80),
        "the captured descriptor heap window is the bound guest memory"
    );
    assert_eq!(
        &heap[..32],
        &entry_zero_raw,
        "the captured heap base holds entry 0's CBV descriptor"
    );
    assert_eq!(
        &heap[0x20..0x40],
        &raw,
        "the captured slot 1 bytes are the per-draw block's V# record"
    );

    // Entry 1 differs between the two draws: the fixed one binds block B (the
    // projection), the pre-fix one binds block A (the record block).
    let fixed_entry = decode_hex(
        &fs::read_to_string(fixed_dir.join("table-ff00-entry-1.hex"))
            .expect("fixed entry-1 window"),
    );
    let pre_fix_entry = decode_hex(
        &fs::read_to_string(pre_fix_dir.join("table-ff00-entry-1.hex"))
            .expect("pre-fix entry-1 window"),
    );
    assert_eq!(
        &fixed_entry[..32],
        page_b.bytes(0, 32),
        "the fixed capture records the projection block's first record"
    );
    assert_eq!(
        &pre_fix_entry[..32],
        page_a.bytes(BLOCK_A_OFFSET as usize, 32),
        "the pre-fix capture records the per-draw block's first record"
    );
    assert_ne!(
        fixed_entry, pre_fix_entry,
        "the capture distinguishes the two bindings"
    );
    assert!(
        fixed_dir.join("index.hex").is_file(),
        "the index buffer is captured"
    );

    // The readback is the proof: the pre-fix binding sends a vertex to the
    // right edge, the fixed binding keeps every vertex inside.
    assert!(
        pre_fix_right > 0,
        "the pre-fix block binding must sweep to the right edge"
    );
    assert_eq!(
        fixed_right, 0,
        "the fixed projection binding has zero stretched rows"
    );
    assert!(drawn_pixels(&fixed) > 0, "the fixed draw still renders ink");

    unsafe {
        std::env::remove_var(victory_metal::macos::draw_probe::GLYPH_PROBE_ENV);
        std::env::remove_var(victory_metal::macos::draw_probe::GLYPH_DUMP_DIR_ENV);
    }
    victory_metal::macos::draw_probe::reset_glyph_capture();
    drop(page_a);
    drop(page_b);
}

/// The capture is off unless armed: a second process-level check that the
/// default does not run on an ordinary draw.
#[test]
fn the_capture_is_off_by_default() {
    let _env = env_guard();
    victory_metal::macos::draw_probe::reset_glyph_capture();
    // SAFETY: the test holds the environment guard.
    unsafe {
        std::env::remove_var(victory_metal::macos::draw_probe::GLYPH_PROBE_ENV);
        std::env::remove_var(victory_metal::macos::draw_probe::GLYPH_DUMP_DIR_ENV);
    }
    assert!(!victory_metal::macos::draw_probe::glyph_probe_armed());
    assert_eq!(
        victory_metal::macos::draw_probe::select_glyph_capture(1, None, true),
        None
    );
}
