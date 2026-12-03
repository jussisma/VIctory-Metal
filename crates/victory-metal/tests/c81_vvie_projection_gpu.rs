//! Cycle 81 hardware proof: the indexed vector-text run keeps every row inside
//! the element when the projection entry names the real projection block, and
//! sweeps rows to the right edge when it names the view-registry record block.
//!
//! The live defect: the CBV table slot the vertex program names holds one of
//! this backend's own `vVIE` view records. The producer bound the record's
//! storage instead of the constant block the record references, so the shader
//! read `[tag, index, generation]` words at `+0x160` as its projection. The
//! guest-side resolution is proven by `victory-gpu`'s
//! `c81_vvie_projection`; this test proves the host renders the corrected wire
//! and that the pre-fix wire produces the captured row-run shape.
//!
//! Two cases, one indexed `float2` text run each, identical state and draw:
//!
//! * `fixed`: entry 1 is the projection block, whose `+0x160` is a real 4x4.
//!   Every row stays inside the element: `stretched_rows=0 bands=0`.
//! * `negative-control`: entry 1 is the record block, whose `+0x160` is not a
//!   projection and whose `+0x1a0` carries the `vVIE` records the live capture
//!   showed. Rows sweep to the right edge: non-zero stretched rows.
//!
//! The census mirrors `c73-streak-census.py`: a near-white run that starts
//! inside the element and ends within 8 px of the right edge is a stretched
//! row; consecutive stretched rows form one band.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! .swarm/bin/gpu-lock --wait 3600 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c81_vvie_projection_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: one synthetic text quad, one index page, two synthetic
//! constant blocks. No title binary, asset, path, hash or dump.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalError;
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::vertex_layout::{
    VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3,
    VertexFormat, VertexLayout, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawIndexedState, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef,
    PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, UserDataStage, VertexBuffer,
    VertexBufferSet, Viewport, translated_heap_register, TRANSLATED_HEAP_SET,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
const PAGE_BYTES: usize = 16 * 1024;

const TARGET: u64 = 0xC81_0;
const GEOMETRY: u64 = 0xC81_1;
const FIXED_BLOCK: u64 = 0xC81_2;
const RECORD_BLOCK: u64 = 0xC81_3;
const PIPELINE: u64 = 0xC81_0001;

/// The per-draw constant block length the live glyph program sees.
const BLOCK_BYTES: usize = 0x600;
/// The vertex attribute index the converter assigns the position row.
const ATTRIBUTE_POSITION: u8 = 11;
/// One `float2` position.
const STRIDE: u32 = 8;
/// A vertex buffer index that does not collide with the converted top-level
/// argument buffer (slot 2) or any root binding.
const VERTEX_SLOT: u8 = 3;
/// The triangle-list index count and vertex count of the text quad.
const VERTEX_COUNT: u32 = 4;
const INDEX_COUNT: u32 = 6;
/// Byte offset of the index data inside the geometry page.
const INDEX_OFFSET: u64 = 0x100;

/// Near-white: the fragment writes `0.9` in every colour channel.
const WHITE: u8 = 220;

/// Twenty bytes a 32-byte `vVIE` record leaves untouched, and the tag word the
/// live view registry writes (`"vVIE"` little-endian). They are our own wire
/// constants, not title data.
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// The vertex program: a `float2` position from the installed layout, and the
/// translated CBV heap. Entry 1 (`heap[33]`) is the projection; `+0x160` is a
/// column-major 4x4.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Desc {
    device const float *data;
    long reserved0;
    long reserved1;
};

struct VIn {
    float2 position [[attribute(11)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut glyph_vertex(VIn in [[stage_in]],
                         constant Desc *heap [[buffer(0)]]) {
    // Root slot 0 owns the translated heap slice at index 32; its entries are
    // 32 (entry 0) and 33 (entry 1).
    device const float *projection = heap[33].data;
    float3 t = float3(in.position, 0.0);
    float4 c0 = *(device const float4 *)(projection + 0x160 / 4);
    float4 c1 = *(device const float4 *)(projection + 0x170 / 4);
    float4 c2 = *(device const float4 *)(projection + 0x180 / 4);
    float4 c3 = *(device const float4 *)(projection + 0x190 / 4);
    VOut out;
    out.position = c0 * t.x + c1 * t.y + c2 * t.z + c3;
    return out;
}

fragment float4 glyph_fragment() {
    return float4(0.9, 0.9, 0.9, 1.0);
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
        assert!(offset + bytes.len() <= self.len, "host page write out of bounds");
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

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`; no submission
        // references it after the fixture drops.
        unsafe { free(self.ptr) };
    }
}

fn vertex_layout_chunk() -> Vec<u8> {
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("float2");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION_3);
    out.push(1);
    out.push(ATTRIBUTE_POSITION);
    out.push(float2.code());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VERTEX_SLOT);
    out.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(out.len(), VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN);
    out.push(1);
    out.push(VERTEX_SLOT);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

/// A 4x4 projection that scales clip x by 0.5 and leaves y full height.
fn write_fixed_projection(block: &mut HostPage) {
    block.write_f32s(
        0x160,
        &[
            0.5, 0.0, 0.0, 0.0, // c0: x = 0.5*px
            0.0, 1.0, 0.0, 0.0, // c1: y = 1.0*py
            0.0, 0.0, 1.0, 0.0, // c2
            0.0, 0.0, 0.0, 1.0, // c3
        ],
    );
}

/// The pre-fix read: the record block's `+0x160` is not a projection. This
/// drives the `(0.4, 1)` corner past the right edge, so upper rows sweep.
fn write_wrong_projection(block: &mut HostPage) {
    block.write_f32s(
        0x160,
        &[
            0.5, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, -0.9,
            0.0, 0.0, 1.0, 0.0,
            0.5, 0.0, 0.0, 1.0,
        ],
    );
}

/// The `vVIE` records the live capture showed past the projection window: three
/// 32-byte records at `+0x1a0`, `+0x1c0`, `+0x1e0`.
fn write_view_records(block: &mut HostPage) {
    for (offset, index) in [(0x1a0, 0x37f62u32), (0x1c0, 0x38143), (0x1e0, 0x37ced)] {
        let mut record = [0u8; 12];
        record[..4].copy_from_slice(&VIEW_TAG.to_le_bytes());
        record[4..8].copy_from_slice(&index.to_le_bytes());
        record[8..12].copy_from_slice(&1u32.to_le_bytes());
        block.write(offset, &record);
    }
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
    _geometry: HostPage,
}

fn fixture() -> Option<Fixture> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the text proof did not run");
            return None;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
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

    // Four float2 corners, then the uint16 index list at `INDEX_OFFSET`.
    let mut geometry = HostPage::new(PAGE_BYTES);
    let corners = [
        (-0.8f32, -1.0f32),
        (0.4, -1.0),
        (0.4, 1.0),
        (-0.8, 1.0),
    ];
    let mut vertex_bytes = Vec::with_capacity(STRIDE as usize * VERTEX_COUNT as usize);
    for (x, y) in corners {
        vertex_bytes.extend_from_slice(&x.to_le_bytes());
        vertex_bytes.extend_from_slice(&y.to_le_bytes());
    }
    geometry.write(0, &vertex_bytes);
    let indices: [u16; INDEX_COUNT as usize] = [0, 1, 2, 0, 2, 3];
    let mut index_bytes = Vec::with_capacity(indices.len() * 2);
    for index in indices {
        index_bytes.extend_from_slice(&index.to_le_bytes());
    }
    geometry.write(INDEX_OFFSET as usize, &index_bytes);
    // SAFETY: the page outlives every submission in this test.
    let geometry_id = unsafe { transport.register_zerocopy(geometry.raw(), PAGE_BYTES) }
        .expect("geometry page must register");
    allocations.insert((GEOMETRY, 1), geometry_id);
    let index = IndexBufferBinding {
        allocation_id: GEOMETRY,
        generation: 1,
        offset: INDEX_OFFSET,
        length: u64::from(INDEX_COUNT) * 2,
        format: IndexFormat::Uint16,
    };

    Some(Fixture {
        transport,
        target,
        allocations,
        index,
        _geometry: geometry,
    })
}

fn register_pipeline(transport: &DirectMetalTransport, metallib: &[u8]) {
    let layout = VertexLayout::decode(&vertex_layout_chunk()).expect("the text layout decodes");
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("glyph_fragment".to_string()),
        vertex_layout: Some(layout),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE,
            metallib,
            "glyph_vertex",
            &pipeline_state,
            table_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
}

/// One pass, one indexed text run. `entry1` is the allocation entry 1 binds:
/// `FIXED_BLOCK` for the corrected wire, `RECORD_BLOCK` for the pre-fix wire.
fn draw_over(entry1: u64, index: &IndexBufferBinding) -> Vec<CommandV3> {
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
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            depth_stencil: None,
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
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: TRANSLATED_HEAP_SET,
            base_register: translated_heap_register(UserDataStage::Vertex.mask(), 0),
            kind: DescriptorKind::Cbv,
            bindings: vec![
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: FIXED_BLOCK,
                    generation: 1,
                    offset: 0,
                    length: BLOCK_BYTES as u64,
                }),
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: entry1,
                    generation: 1,
                    offset: 0,
                    length: BLOCK_BYTES as u64,
                }),
            ],
        }),
        CommandV3::SetIndexBuffer(index.clone()),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: u16::from(VERTEX_SLOT),
            buffers: vec![VertexBuffer {
                allocation_id: GEOMETRY,
                generation: 1,
                offset: 0,
                stride: STRIDE,
                length: u64::from(VERTEX_COUNT) * u64::from(STRIDE),
            }],
        }),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: INDEX_COUNT,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn submit(fixture: &Fixture, commands: Vec<CommandV3>, sequence: u32) -> Vec<u8> {
    let (reply, _stats) = fixture
        .transport
        .submit_v3_with_stats(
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

fn is_white(pixel: [u8; 4]) -> bool {
    pixel[3] == 255 && pixel[0] >= WHITE && pixel[1] >= WHITE && pixel[2] >= WHITE
}

/// A near-white run that starts inside the element and ends within 8 px of the
/// right edge is a stretched row; consecutive stretched rows form one band.
fn census(pixels: &[u8]) -> (usize, usize, usize) {
    const EDGE: usize = 8;
    let mut stretched = 0usize;
    let mut bands = 0usize;
    let mut previous = false;
    let mut drawn = 0usize;
    for y in 0..HEIGHT as usize {
        let mut row_stretched = false;
        let mut in_run = false;
        let mut start = 0usize;
        for x in 0..WIDTH as usize {
            let white = is_white(pixel(pixels, x, y));
            if white {
                drawn += 1;
            }
            if white && !in_run {
                in_run = true;
                start = x;
            } else if !white && in_run {
                in_run = false;
                if start >= EDGE && x >= WIDTH as usize - EDGE {
                    row_stretched = true;
                }
            }
        }
        if in_run && start >= EDGE {
            // The run reaches the last column.
            row_stretched = true;
        }
        if row_stretched {
            stretched += 1;
            if !previous {
                bands += 1;
            }
        }
        previous = row_stretched;
    }
    (stretched, bands, drawn)
}

#[test]
fn the_text_run_stays_inside_the_element_with_the_real_projection() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c81glyph note: MTL_DEBUG_LAYER={layer:?}; the validated run requires \
             MTL_DEBUG_LAYER=1"
        );
    }
    let Some(mut fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c81-vvie");
    let Some(metallib) = compile_metallib(dir.path(), "glyph", MSL) else {
        eprintln!("SKIP: Apple Metal toolchain (metal/metallib) not found; the proof did not run");
        return;
    };

    // Entry 0 (unused by the program) and the fixed projection block.
    let mut fixed = HostPage::new(PAGE_BYTES);
    write_fixed_projection(&mut fixed);
    // The pre-fix block: wrong data at +0x160 and the captured vVIE records.
    let mut record = HostPage::new(PAGE_BYTES);
    write_wrong_projection(&mut record);
    write_view_records(&mut record);

    // SAFETY: both pages are live and outlive the submissions.
    let fixed_handle = unsafe { fixture.transport.register_zerocopy(fixed.raw(), PAGE_BYTES) }
        .expect("fixed block must register");
    let record_handle = unsafe { fixture.transport.register_zerocopy(record.raw(), PAGE_BYTES) }
        .expect("record block must register");
    fixture.allocations.insert((FIXED_BLOCK, 1), fixed_handle);
    fixture.allocations.insert((RECORD_BLOCK, 1), record_handle);

    register_pipeline(&fixture.transport, &metallib);

    let fixed_pixels = submit(
        &fixture,
        draw_over(FIXED_BLOCK, &fixture.index),
        1,
    );
    let control_pixels = submit(
        &fixture,
        draw_over(RECORD_BLOCK, &fixture.index),
        2,
    );

    let (fixed_rows, fixed_bands, fixed_drawn) = census(&fixed_pixels);
    let (control_rows, control_bands, control_drawn) = census(&control_pixels);

    let device = fixture
        .transport
        .device_info()
        .ok()
        .map(|info| {
            let end = info
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(info.name.len());
            String::from_utf8_lossy(&info.name[..end]).into_owned()
        })
        .unwrap_or_else(|| "unknown".to_string());

    eprintln!(
        "c81 verdict: case=fixed entry1=projection stretched_rows={fixed_rows} \
         bands={fixed_bands} drawn={fixed_drawn}/{PIXELS}"
    );
    eprintln!(
        "c81 verdict: case=negative-control entry1=record-block stretched_rows={control_rows} \
         bands={control_bands} drawn={control_drawn}/{PIXELS}"
    );
    eprintln!(
        "c81 detail: device={device} pixels={WIDTH}x{HEIGHT} block_bytes={BLOCK_BYTES} \
         projection_offset=0x160 view_records=0x1a0,0x1c0,0x1e0"
    );

    assert_eq!(
        fixed_rows, 0,
        "the corrected entry 1 reads the real projection: no row reaches the right edge"
    );
    assert_eq!(fixed_bands, 0, "the corrected draw has no stretched band");
    assert!(
        fixed_drawn > (WIDTH as usize / 4) * HEIGHT as usize / 2,
        "the corrected draw must cover a non-vacuous text run: {fixed_drawn} pixels"
    );
    assert!(
        control_rows > 0,
        "the pre-fix entry 1 is the record block and must sweep rows to the right edge"
    );
    assert!(
        control_bands > 0,
        "the pre-fix sweep forms at least one full-width band"
    );
    let _ = (control_drawn, PIXELS);
}
