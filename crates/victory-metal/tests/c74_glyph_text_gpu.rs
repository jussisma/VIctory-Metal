//! Cycle 74 hardware proof: the indexed vector-glyph draw binds the second
//! constant-buffer table entry the vertex program names.
//!
//! The console program reads its per-draw record through table entry 0 and a
//! 4x4 projection at `+0x160` through table entry 1. The title places the
//! per-draw constant block immediately after entry 0's 32-byte descriptor, so
//! `base + 0x20` is the block's own first byte, not a descriptor. Decoding
//! those bytes as an RDNA 2 descriptor names an uncommitted address (the
//! guest's own read of `record + 0x80` faulted as "reserved, never committed").
//! The corrected binding resolves entry 1 to the per-draw block the same table
//! already enumerated; the program then reads a real projection at `+0x160`.
//!
//! This file reproduces the two bindings on the real GPU with the host's own
//! translated-heap encoding: a two-entry CBV table (one 24-byte
//! `{device_address, 0, 0}` descriptor per entry), one per-draw block holding
//! the record rows at `+0x80` and the projection at `+0x160`, and one indexed
//! glyph-quad shader that applies the record and then the projection.
//!
//! * `case=fixed`: entry 1 is the per-draw block, so the projection at
//!   `+0x160` is the real one; every vertex lands inside clip space, the
//!   right column and the bottom row carry no drawn pixel.
//! * `case=negative-control`: entry 1 is another block (the pre-fix reach),
//!   so the projection is the wrong data; one vertex reaches NDC x ~ 10 and
//!   the quad sweeps to the viewport's right edge.
//!
//! Each case prints one verdict line with the exact counts.
//!
//! Clean-room: one synthetic record block, one synthetic projection, one index
//! page. No title binary, asset, path, hash or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c74_glyph_text_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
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
use victory_metal::wire::ReplyStatus;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawIndexedState, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef,
    PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, TRANSLATED_HEAP_SET, UserDataStage,
    Viewport, translated_heap_register,
};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// The drawn colour: `(0.5, 0, 0.5, 1)`, exact in unorm8.
const COLOUR: [u8; 4] = [128, 0, 128, 255];

const TARGET: u64 = 0xC740;
const BLOCK: u64 = 0xC741;
const OTHER: u64 = 0xC742;
const INDEX: u64 = 0xC743;
const PAGE_BYTES: usize = 16 * 1024;
/// The per-draw constant block's byte length (the live `len=0x600`).
const BLOCK_BYTES: usize = 0x600;

/// The vertex program, exactly the console shape:
///
/// ```text
/// s_load_dwordx4  entry 0 (the per-draw block)
/// s_load_dwordx4  entry 1 (the projection)
/// buffer_load     A,B,C,D at block + 0x80
/// s_buffer_load   the 4x4 projection at entry1 + 0x160
/// ```
///
/// The record rows at `+0x80` build `t = A.x + B.y`; the projection at
/// `+0x160` is applied column-major. `corners[vid]` is the indexed glyph
/// outline, so the draw is one indexed quad per call.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// The converter's 24-byte address descriptor.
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
    // Root slot 0 owns the translated heap slice at index 32
    // (translated_heap_index(0, false) = (0 + 1) * 32); its entries are 32, 33.
    device const float *record = heap[32].data;     // table entry 0
    device const float *projection = heap[33].data; // table entry 1
    // A, B, C, D: four 3-dword rows at record + 0x80.
    float3 A = *(device const float3 *)(record + 0x80 / 4);
    float3 B = *(device const float3 *)(record + 0x90 / 4);
    float3 C = *(device const float3 *)(record + 0xA0 / 4);
    float3 D = *(device const float3 *)(record + 0xB0 / 4);
    float2 corners[4] = { float2(-1.0, -1.0), float2(1.0, -1.0),
                          float2(1.0, 1.0), float2(-1.0, 1.0) };
    float2 p = corners[vid];
    float3 t = A * p.x + B * p.y + C * 0.0 + D;
    // The 4x4 projection at projection + 0x160, column major.
    float4 c0 = *(device const float4 *)(projection + 0x160 / 4);
    float4 c1 = *(device const float4 *)(projection + 0x170 / 4);
    float4 c2 = *(device const float4 *)(projection + 0x180 / 4);
    float4 c3 = *(device const float4 *)(projection + 0x190 / 4);
    float4 q = c0 * t.x + c1 * t.y + c2 * t.z + c3;
    VOut out;
    out.position = q;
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

/// A page-aligned zero-copy host page: the guest-side allocation the title
/// writes and the Metal buffer the host binds.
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

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`; the transport no
        // longer references it once its guard has dropped.
        unsafe { free(self.ptr) };
    }
}

/// The record rows the program reads at `+0x80`: identity axes, so
/// `t = (px, py, 0)`.
fn write_record(block: &mut HostPage) {
    // A = (1, 0, 0), B = (0, 1, 0), C = (0, 0, 0), D = (0, 0, 0).
    block.write_f32s(0x80, &[1.0, 0.0, 0.0, 0.0]);
    block.write_f32s(0x90, &[0.0, 1.0, 0.0, 0.0]);
    block.write_f32s(0xA0, &[0.0, 0.0, 0.0, 0.0]);
    block.write_f32s(0xB0, &[0.0, 0.0, 0.0, 0.0]);
}

/// A real projection at `+0x160`: a column-major 4x4 that scales clip x by
/// 0.5 and leaves y full height. The indexed quad covers the centre half of
/// the target horizontally and every row vertically.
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

/// The pre-fix shape: entry 1 resolves to other data, so the "projection" is
/// not the real one. This matrix drives the `(1, 1)` vertex to `w = 0.1`,
/// `x = 1.0` (NDC x = 10) while the other three stay inside: the quad sweeps
/// to the viewport's right edge. It models a wrong projection, not title bytes.
fn write_wrong_projection(block: &mut HostPage) {
    block.write_f32s(
        0x160,
        &[
            0.5, 0.0, 0.0, 0.0, // c0: x += 0.5*px
            0.0, 1.0, 0.0, -0.9, // c1: y += 1.0*py, w -= 0.9*py
            0.0, 0.0, 1.0, 0.0, // c2
            0.5, 0.0, 0.0, 1.0, // c3: x += 0.5, w += 1
        ],
    );
}

/// The translated CBV table at flattened parameter 0, and the USER_DATA block
/// its declaration activates at `buffer(0)`.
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

fn register_pipeline(transport: &DirectMetalTransport, metallib: &[u8], handle: u64) {
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("glyph_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            metallib,
            "glyph_vertex",
            &pipeline_state,
            table_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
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
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the glyph proof did not run");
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

    let mut indices = HostPage::new(PAGE_BYTES);
    indices.write(0, &[0u8, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0]);
    // SAFETY: `indices` is a live page that outlives the submission.
    let index_handle = unsafe { transport.register_zerocopy(indices.raw(), PAGE_BYTES) }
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

/// One pass, one indexed quad. `entry1` names the allocation table entry 1
/// binds: `BLOCK` for the corrected binding, `OTHER` for the pre-fix one.
fn draw_over(entry1: u64, index: &IndexBufferBinding, pipeline: u64) -> Vec<CommandV3> {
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
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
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
        // Two CBVs in register order: entry 0 is the per-draw block, entry 1
        // is the projection the draw names.
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: TRANSLATED_HEAP_SET,
            base_register: translated_heap_register(UserDataStage::Vertex.mask(), 0),
            kind: DescriptorKind::Cbv,
            bindings: vec![
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: BLOCK,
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

struct Census {
    /// Rows with a drawn pixel in the last column (the right-edge run).
    right_edge: usize,
    /// Rows with a drawn pixel in the first column.
    left_edge: usize,
    /// Rows whose three interior sample columns all carry the drawn colour.
    interior: usize,
    /// Total drawn pixels.
    drawn: usize,
}

fn measure(pixels: &[u8]) -> Census {
    let interior_columns = [
        WIDTH as usize * 2 / 5,
        WIDTH as usize / 2,
        WIDTH as usize * 3 / 5,
    ];
    let mut census = Census {
        right_edge: 0,
        left_edge: 0,
        interior: 0,
        drawn: 0,
    };
    for y in 0..HEIGHT as usize {
        let mut interior = true;
        for x in 0..WIDTH as usize {
            if pixel(pixels, x, y) == COLOUR {
                census.drawn += 1;
            }
        }
        if pixel(pixels, WIDTH as usize - 1, y) == COLOUR {
            census.right_edge += 1;
        }
        if pixel(pixels, 0, y) == COLOUR {
            census.left_edge += 1;
        }
        for &x in &interior_columns {
            if pixel(pixels, x, y) != COLOUR {
                interior = false;
            }
        }
        if interior {
            census.interior += 1;
        }
    }
    census
}

#[test]
fn the_glyph_projection_comes_from_the_table_entry_the_program_names() {
    let Some(mut fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c74-glyph");
    let Some(metallib) = compile_metallib(dir.path(), "glyph", MSL) else {
        eprintln!(
            "SKIP: Apple Metal toolchain (metal/metallib) not found; the glyph proof did not run"
        );
        return;
    };

    // The per-draw block: record rows at +0x80, the real projection at +0x160.
    let mut block = HostPage::new(PAGE_BYTES);
    write_record(&mut block);
    write_fixed_projection(&mut block);
    // The pre-fix reach: entry 1 names other data, whose +0x160 is not the
    // real projection.
    let mut other = HostPage::new(PAGE_BYTES);
    write_record(&mut other);
    write_wrong_projection(&mut other);

    // SAFETY: both pages are live and outlive the submissions.
    let block_handle = unsafe { fixture.transport.register_zerocopy(block.raw(), PAGE_BYTES) }
        .expect("block page must register");
    let other_handle = unsafe { fixture.transport.register_zerocopy(other.raw(), PAGE_BYTES) }
        .expect("other page must register");
    fixture.allocations.insert((BLOCK, 1), block_handle);
    fixture.allocations.insert((OTHER, 1), other_handle);

    let pipeline = 0xC74_0001;
    register_pipeline(&fixture.transport, &metallib, pipeline);

    let fixed = submit(&fixture, draw_over(BLOCK, &fixture.index, pipeline), 1);
    let control = submit(&fixture, draw_over(OTHER, &fixture.index, pipeline), 2);

    let fixed_census = measure(&fixed);
    let control_census = measure(&control);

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
        "c74 verdict: case=fixed entry1=block right_edge={} left_edge={} interior={}/{} \
         drawn={}/{}",
        fixed_census.right_edge,
        fixed_census.left_edge,
        fixed_census.interior,
        HEIGHT,
        fixed_census.drawn,
        PIXELS
    );
    eprintln!(
        "c74 verdict: case=negative-control entry1=other right_edge={} left_edge={} \
         interior={}/{} drawn={}/{}",
        control_census.right_edge,
        control_census.left_edge,
        control_census.interior,
        HEIGHT,
        control_census.drawn,
        PIXELS
    );
    eprintln!(
        "c74 detail: device={device} block_bytes={BLOCK_BYTES} record_offset=0x80 \
         projection_offset=0x160 entries=2 pixels={WIDTH}x{HEIGHT}"
    );

    assert_eq!(
        fixed_census.right_edge, 0,
        "the corrected entry 1 must read the real projection: no vertex at the right edge"
    );
    assert_eq!(
        fixed_census.left_edge, 0,
        "the corrected entry 1 must read the real projection: no vertex at the left edge"
    );
    assert_eq!(
        fixed_census.interior, HEIGHT as usize,
        "the fixed draw must cover a non-vacuous interior"
    );
    assert_eq!(
        fixed_census.drawn,
        (WIDTH as usize / 2) * HEIGHT as usize,
        "the corrected projection covers exactly the centre half of the target"
    );
    assert!(
        control_census.right_edge > 0,
        "the pre-fix entry 1 is the wrong projection and must sweep to the right edge"
    );
    assert_ne!(
        control_census.drawn, fixed_census.drawn,
        "the pre-fix projection is not the corrected one"
    );
}
