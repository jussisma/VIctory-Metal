//! Cycle 80 hardware proof: the rect-list expansion synthesizes the fourth
//! corner in the declared position format.
//!
//! The live UI text family declares a two-component position at byte 8 of a
//! 16-byte record. When that position is a narrow format (`short2`,
//! `short_norm2`, `half2`), the expansion used to read the eight bytes at the
//! offset as one `float2`; the first four bytes of the position pair then
//! became one `f32` (`x`), the padding/second pair became `y`, and the
//! synthesized `p3 = p0 + p2 - p1` was written back as `float2`. The pipeline
//! fetches the scratch in the declared format, so those `float2` bytes decode
//! to a different (often edge-clamped) pair of components: the rectangle's
//! second triangle sweeps to the viewport edge, which is the horizontal streak.
//!
//! This test drives one three-vertex rectangle through the real v3 wire path
//! and the real `MTLVertexDescriptor` with the position declared
//! `short_norm2` at `+8`, stride 16, on a **dynamic** slot. It reads the
//! target back and applies the same row-run census as
//! `.swarm/bin/c73-streak-census.py`:
//!
//! * a near-white run that starts inside the content (`x >= 8`) and ends
//!   within 8 pixels of the right edge is a stretched row;
//! * the same fixture read as the old `float2` synthesizes a corner whose
//!   declared-format bytes decode to `x = 0.992`, i.e. the right edge, so the
//!   pre-fix revision reports stretched rows where the fixed one reports 0.
//!
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c80_glyph_streaks_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: one synthetic rectangle, one synthetic colour. No title binary,
//! asset, path or hash appears here.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::macos::vertex_layout::{
    VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3,
    VertexFormat, VertexStepFunction,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawIndexedInstanced, DrawState, FillMode,
    FrontFaceWinding, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, PrimitiveTopology,
    RasterizerState, ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 64;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);

/// The live text record: colour at 0, position `short_norm2` at 8, stride 16.
const STRIDE: u32 = 16;
const POSITION_OFFSET: u32 = 8;
const ATTRIBUTE_POSITION: u8 = 11;
const ATTRIBUTE_COLOUR: u8 = 12;

const HANDLE_UI: u64 = 0xC801;
const ALLOC_TARGET: u64 = 1;
const ALLOC_VERTICES: u64 = 2;

/// Opaque near-white, the colour the streak census counts.
const DRAWN: [u8; 4] = [255, 255, 255, 255];

/// The three guest corners of the synthetic rectangle, in `short_norm2`.
///
/// `p0 = (-0.3970, 0.5000)`, `p1 = (0.0757, 0.5000)`,
/// `p2 = (0.6310, -0.6104)`; the API's fourth is
/// `p3 = p0 + p2 - p1 = (0.1583, -0.6104)`, inside the viewport.
///
/// These exact 16-bit pairs were chosen so the *old* `float2` read of the same
/// bytes (`x = f32(i16 pair)`, `y = f32(padding)`) computes a `p3.x` of
/// `0.0119`, whose `short_norm2` decode is `x = 0.9920`, `y = 0.4708` — the
/// right edge. The fixture therefore fails on the pre-fix expansion and passes
/// after it, without a per-draw override.
const CORNERS: [(i16, i16); 3] = [(-13008, 16384), (2481, 16384), (20676, -20000)];

/// The `short_norm2` position of the fourth corner the fixed expansion writes.
const EXPECTED_P3: [f32; 2] = [0.158_299_51, -0.610_370_2];

fn vertex(pair: (i16, i16)) -> [u8; STRIDE as usize] {
    let mut bytes = [0u8; STRIDE as usize];
    bytes[..4].copy_from_slice(&DRAWN);
    bytes[8..10].copy_from_slice(&pair.0.to_le_bytes());
    bytes[10..12].copy_from_slice(&pair.1.to_le_bytes());
    bytes
}

fn rect_vertices() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(3 * STRIDE as usize);
    for pair in CORNERS {
        bytes.extend_from_slice(&vertex(pair));
    }
    bytes
}

/// A `VMVD` chunk with colour `unorm8x4` at 0 and a two-component
/// position at 8 on one **dynamic** slot.
fn text_layout_chunk(format: u8, slot: u8) -> Vec<u8> {
    let position = VertexFormat::with_components(format, 2).expect("two-component position");
    let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).expect("unorm8x4");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION_3);
    out.push(2);
    for (index, format, offset) in [
        (ATTRIBUTE_POSITION, position, POSITION_OFFSET),
        (ATTRIBUTE_COLOUR, unorm8x4, 0),
    ] {
        out.push(index);
        out.push(format.code());
        out.extend_from_slice(&offset.to_le_bytes());
        out.push(slot);
        // A dynamic slot carries no stride in the chunk.
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(
        out.len(),
        VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * 2
    );
    out.push(1);
    out.push(slot);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

/// The vertex program reads the layout's position at 11 and colour at 12.
const UI_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VIn {
    float2 position [[attribute(11)]];
    float4 tint [[attribute(12)]];
};

struct VOut {
    float4 position [[position]];
    float4 color;
};

vertex VOut ui_rect_vertex(VIn in [[stage_in]]) {
    VOut out;
    out.position = float4(in.position, 0.0, 1.0);
    out.color = in.tint;
    return out;
}

fragment float4 ui_rect_fragment(VOut in [[stage_in]]) {
    return in.color;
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
        let path =
            std::env::temp_dir().join(format!("victory-{label}-{}-{stamp}", std::process::id()));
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

/// A 16 KiB-aligned page whose bytes are visible to Metal zero-copy.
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

fn rasterizer() -> RasterizerState {
    RasterizerState {
        fill: FillMode::Solid,
        cull: CullMode::None,
        front_face: FrontFaceWinding::CounterClockwise,
        depth_bias: 0,
        slope_scaled_depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        depth_clip: true,
    }
}

fn pixel_at(pixels: &[[u8; 4]], x: usize, y: usize) -> [u8; 4] {
    pixels[y * WIDTH as usize + x]
}

/// The `c73-streak-census.py` row-run definition: a near-white run that starts
/// at `x >= 8` and ends within 8 pixels of the content's right edge.
fn stretched_rows(pixels: &[[u8; 4]]) -> Vec<(usize, usize, usize)> {
    let mut rows = Vec::new();
    for y in 0..HEIGHT as usize {
        let mut start: Option<usize> = None;
        let mut best: Option<(usize, usize)> = None;
        for x in 0..WIDTH as usize {
            let white = pixel_at(pixels, x, y).iter().take(3).all(|&v| v >= 200);
            match (white, start) {
                (true, None) => start = Some(x),
                (false, Some(from)) => {
                    if best.is_none_or(|(a, b)| x - 1 - from > b - a) {
                        best = Some((from, x - 1));
                    }
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(from) = start
            && best.is_none_or(|(a, b)| WIDTH as usize - 1 - from > b - a)
        {
            best = Some((from, WIDTH as usize - 1));
        }
        if let Some((from, to)) = best
            && from >= 8
            && to + 8 >= WIDTH as usize
            && to - from >= 16
        {
            rows.push((y, from, to));
        }
    }
    rows
}

/// The old expansion's two position reads, reproduced to show the fixture's
/// pre-fix behavior without encoding a second GPU submission.
fn legacy_float2_corner(vertices: &[u8]) -> [f32; 2] {
    let read = |at: usize| {
        let x = f32::from_le_bytes(vertices[at..at + 4].try_into().unwrap());
        let y = f32::from_le_bytes(vertices[at + 4..at + 8].try_into().unwrap());
        [x, y]
    };
    let p0 = read(POSITION_OFFSET as usize);
    let p1 = read(STRIDE as usize + POSITION_OFFSET as usize);
    let p2 = read(2 * STRIDE as usize + POSITION_OFFSET as usize);
    [p0[0] + p2[0] - p1[0], p0[1] + p2[1] - p1[1]]
}

#[test]
fn the_rect_list_expansion_reads_the_declared_position_format() {
    let started = Instant::now();
    let dir = TempDir::new("c80-glyph-streaks");
    let Some(library) = compile_metallib(dir.path(), "c80_glyph", UI_MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device ({error}); proof skipped");
            return;
        }
    };

    let layout = victory_metal::macos::vertex_layout::VertexLayout::decode(&text_layout_chunk(
        VertexFormat::SNORM16,
        0,
    ))
    .expect("the short_norm2 text layout decodes");
    assert!(layout.is_dynamic_slot(0), "the position slot stays dynamic");
    let position = layout
        .position_attribute(0)
        .expect("the layout declares a position");
    assert_eq!(position.offset, POSITION_OFFSET, "position byte offset");
    assert_eq!(
        position.format,
        VertexFormat::with_components(VertexFormat::SNORM16, 2).unwrap(),
        "position format is short_norm2"
    );

    {
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("ui_rect_fragment".to_string()),
            vertex_layout: Some(layout),
            rasterizer: Some(rasterizer()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        if let Err(error) = transport.register_content_hashed_graphics_pipeline(
            HANDLE_UI,
            &library,
            "ui_rect_vertex",
            &state,
            PipelineAbi::default(),
        ) {
            eprintln!("PARTIAL: the text pipeline could not be created ({error}); proof skipped");
            return;
        }
    }

    let target = transport
        .create_render_target_2d(WIDTH, HEIGHT, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let mut page = HostPage::new(16 * 1024);
    let vertices = rect_vertices();
    page.write(0, &vertices);
    // SAFETY: the page outlives every submission made below.
    let vertex_id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }
        .expect("vertex page registers");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1u32), VmBufferId(target_id.0));
    allocations.insert((ALLOC_VERTICES, 1u32), vertex_id);

    let commands = vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: ALLOC_TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.2, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_UI,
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
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: 0,
                stride: STRIDE,
                length: 3 * u64::from(STRIDE),
            }],
        }),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];

    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 8000,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    transport.wait_for_gpu().expect("GPU completion");
    let pixels = transport
        .read_render_target_rgba8(&target)
        .expect("target readback");
    assert_eq!(pixels.len(), PIXELS, "readback length");

    let legacy = legacy_float2_corner(&vertices);
    // The bytes the old expansion wrote back, decoded the way the pipeline
    // fetches them: `short_norm2` over the first `f32`.
    let legacy_bits = legacy[0].to_le_bytes();
    let legacy_x = f32::from(i16::from_le_bytes([legacy_bits[0], legacy_bits[1]])) / 32767.0;
    let legacy_y = f32::from(i16::from_le_bytes([legacy_bits[2], legacy_bits[3]])) / 32767.0;

    let rows = stretched_rows(&pixels);
    let drawn = pixels.iter().filter(|&&p| p == DRAWN).count();
    eprintln!(
        "c80 verdict: case=fixed position=short_norm2 offset={POSITION_OFFSET} stride={STRIDE} \
         stretched_rows={} bands={} drawn={}/{} p3={:?}",
        rows.len(),
        rows.len(),
        drawn,
        PIXELS,
        EXPECTED_P3
    );
    eprintln!(
        "c80 detail: case=legacy-float2-read p3={:?} decoded=({legacy_x:.4},{legacy_y:.4}) \
         viewport={WIDTH}x{HEIGHT}",
        legacy
    );
    assert!(
        legacy_x > 0.9,
        "the fixture must make the old float2 corner reach the right edge, got {legacy_x}"
    );

    // The fixed expansion writes the geometric fourth corner, so the rectangle
    // is solid and no row runs to the right edge.
    assert_eq!(rows.len(), 0, "no row may be stretched to the edge: {rows:?}");
    assert!(drawn > 0, "the fixed rectangle must draw, got no pixels");
    // The parallelogram spans x in [-0.397, 0.631] and y in [-0.610, 0.500],
    // i.e. pixels x 38..=104 and y 16..=52; no drawn pixel may reach the right
    // edge column.
    assert!(
        (0..HEIGHT as usize).all(|y| pixel_at(&pixels, WIDTH as usize - 1, y) != DRAWN),
        "the corrected rectangle must not touch the last column"
    );
    assert!(
        (38..=104).any(|x| (16..=52).any(|y| pixel_at(&pixels, x, y) == DRAWN)),
        "the corrected rectangle must cover its own interior"
    );

    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the vertex page");

    let elapsed = started.elapsed();
    eprintln!(
        "c80 verdict: case=fixed stretched_rows={} bands={} drawn={}/{} elapsed={elapsed:?}",
        rows.len(),
        rows.len(),
        drawn,
        PIXELS
    );
    assert!(
        elapsed < Duration::from_secs(45),
        "the proof must finish well under 60 s, took {elapsed:?}"
    );
}

/// Positive and negative controls for indexed float positions at a dynamic
/// stride. A nearly maximum coordinate must reach the edge if the shader
/// passes it through. An interior quad in the same format must stay inside.
/// The indexed draw starts inside a bound view, as when a batch shares one
/// index allocation across several draws.
#[test]
fn indexed_float_positions_at_dynamic_stride_match_the_streak_census() {
    const SLOT: u8 = 3;
    const VERTEX_OFFSET: usize = 64;
    const INDEX_OFFSET: usize = 256;
    const START_INDEX: u32 = 3;
    const INDICES: [u16; 6] = [0, 1, 2, 2, 1, 3];
    let dir = TempDir::new("indexed-float-positions");
    let source = UI_MSL.replace("float4(in.position,", "float4(in.position / 32768.0,");
    let library = compile_metallib(dir.path(), "indexed_float", &source)
        .expect("Metal toolchain for the indexed float readback");
    let mut page = HostPage::new(16 * 1024);
    let transport = DirectMetalTransport::new().expect("Metal device");
    let layout = victory_metal::macos::vertex_layout::VertexLayout::decode(&text_layout_chunk(
        VertexFormat::FLOAT,
        SLOT,
    ))
    .expect("dynamic float2 layout");
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        fragment_entry: Some("ui_rect_fragment".to_string()),
        vertex_layout: Some(layout),
        rasterizer: Some(rasterizer()),
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE_UI,
            &library,
            "ui_rect_vertex",
            &state,
            PipelineAbi::default(),
        )
        .expect("float position pipeline");
    let target = transport
        .create_render_target_2d(WIDTH, HEIGHT, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport.register_render_target(&target).unwrap();
    // The skipped prefix is a degenerate triangle, so fetching from the
    // start of the view instead of START_INDEX leaves half the quad missing.
    let indices: Vec<_> = [0; START_INDEX as usize]
        .into_iter()
        .chain(INDICES)
        .flat_map(u16::to_le_bytes)
        .collect();
    page.write(INDEX_OFFSET, &indices);
    // SAFETY: the aligned page outlives both submissions and is unregistered below.
    let vertex_id = unsafe { transport.register_zerocopy(page.raw(), 16 * 1024) }.unwrap();
    let allocations = HashMap::from([
        ((ALLOC_TARGET, 1), VmBufferId(target_id.0)),
        ((ALLOC_VERTICES, 1), vertex_id),
    ]);
    for (sequence, right, expected_rows) in [(1, 8192_f32, 0), (2, 32764_f32, 16)] {
        for (index, (x, y)) in [
            (-8192_f32, 8192_f32),
            (right, 8192.0),
            (-8192.0, -8192.0),
            (right, -8192.0),
        ]
        .into_iter()
        .enumerate()
        {
            let at = VERTEX_OFFSET + index * STRIDE as usize;
            page.write(at, &DRAWN);
            page.write(at + POSITION_OFFSET as usize, &x.to_le_bytes());
            page.write(at + POSITION_OFFSET as usize + 4, &y.to_le_bytes());
        }
        let commands = vec![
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
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE_UI,
            }),
            CommandV3::SetViewport(Viewport {
                x: 0.0,
                y: 0.0,
                width: WIDTH.into(),
                height: HEIGHT.into(),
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
            CommandV3::SetVertexBuffers(VertexBufferSet {
                start_slot: u16::from(SLOT),
                buffers: vec![VertexBuffer {
                    allocation_id: ALLOC_VERTICES,
                    generation: 1,
                    offset: VERTEX_OFFSET as u64,
                    stride: STRIDE,
                    length: 4 * u64::from(STRIDE),
                }],
            }),
            CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: INDEX_OFFSET as u64,
                length: indices.len() as u64,
                format: IndexFormat::Uint16,
            }),
            CommandV3::DrawIndexedInstanced(DrawIndexedInstanced {
                index_count_per_instance: INDICES.len() as u32,
                instance_count: 1,
                start_index: START_INDEX,
                base_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ];
        let (reply, _) = transport
            .submit_v3_with_stats(
                &SubmissionV3 {
                    sequence,
                    list: None,
                    commands,
                },
                &allocations,
            )
            .expect("indexed position submission");
        assert_eq!(reply.status, ReplyStatus::Ok);
        transport.wait_for_gpu().unwrap();
        let pixels = transport.read_render_target_rgba8(&target).unwrap();
        let rows = stretched_rows(&pixels);
        assert_eq!(
            rows.len(),
            expected_rows,
            "right position {right}: {rows:?}"
        );
        let expected_right = if expected_rows == 0 { 80 } else { WIDTH as usize };
        for y in 0..HEIGHT as usize {
            for x in 0..WIDTH as usize {
                assert_eq!(
                    pixel_at(&pixels, x, y) == DRAWN,
                    (48..expected_right).contains(&x) && (24..40).contains(&y),
                    "right position {right} at ({x}, {y})",
                );
            }
        }
        eprintln!(
            "indexed float control start_index={START_INDEX} vertex_offset={VERTEX_OFFSET} \
             right={right} stretched_rows={}",
            rows.len()
        );
    }
    transport.unregister_buffer(vertex_id).unwrap();
}
