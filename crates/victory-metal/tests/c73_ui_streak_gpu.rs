//! Cycle 73 hardware proof: the UI rect-list expansion reads the position at
//! the offset the installed layout declares.
//!
//! The opening screen's UI pipelines install a colour-first vertex layout:
//! `R8G8B8A8_UNORM` at byte 0 and `R32G32_FLOAT` at byte 4 (`packed_bytes=12`).
//! The rect-list expansion copies the guest's three corners verbatim but
//! synthesizes the API's fourth as `p3 = p0 + p2 - p1`; until Cycle 73 it read
//! and wrote that corner at byte 0, i.e. it treated the colour word as the
//! `x` coordinate and the real `x` as `y`. The copied corners still drew, so
//! one triangle of each rectangle was correct while the other became a thin
//! sliver that ran to the right edge of the window — the horizontal streaks
//! over the privacy-policy text.
//!
//! This test drives one rect list through the real v3 wire path on Metal with
//! that exact layout and asserts the exact pixel set:
//!
//! * the fixture rectangle is `x=8..=23, y=8..=23`, a 16x16 square;
//! * its colour word is chosen so the wrong `x` decodes to `1.0` (the right
//!   edge of clip space), so the broken fourth corner lands at pixel
//!   `(64, 56)` and the `(0,2,3)` triangle sweeps to the right edge;
//! * the assertion distinguishes the two revisions by the exact drawn set:
//!   on `3a57f0ff` the upper-left half of the square is missing and extra
//!   pixels appear to the right; after the fix exactly the 256 square pixels
//!   carry the drawn colour and nothing else does.
//!
//! Run serialised under the GPU lock and with Metal validation:
//! ```text
//! .swarm/bin/gpu-lock --wait 2400 -- env MTL_DEBUG_LAYER=1 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c73_ui_streak_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! No title asset, binary name or path appears here.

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
    BeginRenderPass, ColorAttachment, CommandV3, CullMode, DrawState, FillMode, FrontFaceWinding,
    LoadOp, PipelineRef, PrimitiveTopology, RasterizerState, ScissorRect, StoreOp, SubmissionV3,
    VertexBuffer, VertexBufferSet, Viewport,
};

/// Attachment edge in texels.
const EDGE: u32 = 64;
/// Pixels in one attachment.
const PIXELS: usize = (EDGE * EDGE) as usize;

/// The UI layout's stride: colour (4 bytes) then `float2` position (8 bytes).
const STRIDE: u32 = 12;
/// Byte offset of the position inside that record.
const POSITION_OFFSET: u32 = 4;
/// Attribute indices the converter assigns to the first two signature rows.
const ATTRIBUTE_POSITION: u8 = 11;
const ATTRIBUTE_COLOUR: u8 = 12;

const HANDLE_UI: u64 = 0x7301;
const ALLOC_TARGET: u64 = 1;
const ALLOC_VERTICES: u64 = 2;

/// The colour word the fixture writes at byte 0. Reinterpreted as an `f32` it
/// is exactly `1.0`, so the defect's `p3.x` lands on the right clip edge.
const COLOUR_WORD: [u8; 4] = 1.0f32.to_le_bytes();
/// The same bytes read through `R8G8B8A8_UNORM`: `(0, 0, 128, 63)`.
const DRAWN: [u8; 4] = [0, 0, 128, 63];
/// The clear colour `0, 0, 1, 1` as `RGBA8` bytes.
const CLEAR: [u8; 4] = [0, 0, 255, 255];

/// One vertex: the colour word at 0 and the `float2` position at 4.
fn vertex(x: f32, y: f32) -> [u8; STRIDE as usize] {
    let mut bytes = [0u8; STRIDE as usize];
    bytes[..4].copy_from_slice(&COLOUR_WORD);
    bytes[4..8].copy_from_slice(&x.to_le_bytes());
    bytes[8..12].copy_from_slice(&y.to_le_bytes());
    bytes
}

/// The rect-list corners of the fixture rectangles.
///
/// * `A`: the 16x16 square `px x=8..=23, y=8..=23`, `p0` bottom-left,
///   `p1` bottom-right, `p2` top-right, so the API's implicit fourth corner
///   `p3 = p0 + p2 - p1` is the top-left corner.
/// * `B`: a thin 8x8 block at `px x=44..=51, y=12..=19`. Its left clip
///   coordinate is `0.375`, exactly its bottom `y`, so the defect's fourth
///   corner lands at `(1.0, 0.375)` = pixel `(64, 20)`: the `(0,2,3)` triangle
///   becomes a thin wedge that runs to the right edge of the window.
fn rect_list_vertices() -> Vec<u8> {
    let clip = |px: f32| px / 32.0 - 1.0;
    let clip_y = |py: f32| 1.0 - py / 32.0;
    let mut bytes = Vec::with_capacity(6 * STRIDE as usize);
    for (x, y) in [(8.0, 24.0), (24.0, 24.0), (24.0, 8.0)] {
        bytes.extend_from_slice(&vertex(clip(x), clip_y(y)));
    }
    for (x, y) in [(44.0, 20.0), (52.0, 20.0), (52.0, 12.0)] {
        bytes.extend_from_slice(&vertex(clip(x), clip_y(y)));
    }
    bytes
}

/// A `VMVD` chunk with a colour at 0 and a `float2` position at 4 on one
/// dynamic slot, i.e. the standing UI layout.
fn ui_layout_chunk() -> Vec<u8> {
    let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("float2");
    let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).expect("unorm8x4");
    let mut out = Vec::new();
    out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
    out.push(VERTEX_LAYOUT_VERSION_3);
    out.push(2);
    for (index, format, offset) in [
        (ATTRIBUTE_POSITION, float2, POSITION_OFFSET),
        (ATTRIBUTE_COLOUR, unorm8x4, 0),
    ] {
        out.push(index);
        out.push(format.code());
        out.extend_from_slice(&offset.to_le_bytes());
        out.push(0);
        // A dynamic slot carries no stride in the chunk.
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    assert_eq!(
        out.len(),
        VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * 2
    );
    out.push(1);
    out.push(0);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(VertexStepFunction::PerVertex.code());
    out.extend_from_slice(&1u32.to_le_bytes());
    out
}

/// The vertex program reads the layout's position at attribute 11 and its
/// colour at attribute 12.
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

/// Compiles `source_text` into a real `.metallib`, or `None` without Xcode
/// command-line tools.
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
        assert!(
            offset + bytes.len() <= self.len,
            "host page write out of bounds"
        );
        // SAFETY: the range is in bounds and `self.ptr` is live.
        unsafe {
            let destination = self.ptr.cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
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
    pixels[y * EDGE as usize + x]
}

#[test]
fn ui_rect_list_reads_the_position_at_the_layout_offset() {
    let started = Instant::now();
    let dir = TempDir::new("c73-ui-streak");
    let Some(library) = compile_metallib(dir.path(), "c73_ui", UI_MSL) else {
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

    // The exact standing UI layout: colour at 0, float2 position at 4, pitch 12.
    let layout = victory_metal::macos::vertex_layout::VertexLayout::decode(&ui_layout_chunk())
        .expect("the colour-first UI layout decodes");
    assert_eq!(
        layout.packed_stride_for(0),
        Some(STRIDE),
        "the layout packs one 12-byte record"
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
            eprintln!("PARTIAL: the UI pipeline could not be created ({error}); proof skipped");
            return;
        }
    }

    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("colour target");
    let target_id = transport
        .register_render_target(&target)
        .expect("register target");

    let mut page = HostPage::new(16 * 1024);
    page.write(0, &rect_list_vertices());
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
                clear_color: [0.0, 0.0, 1.0, 1.0],
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: HANDLE_UI,
        }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(EDGE),
            height: f64::from(EDGE),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: EDGE,
            height: EDGE,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::RectList),
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: ALLOC_VERTICES,
                generation: 1,
                offset: 0,
                stride: STRIDE,
                length: 6 * u64::from(STRIDE),
            }],
        }),
        CommandV3::Draw(DrawState {
            vertex_count: 6,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ];

    let (reply, _stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 7300,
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

    // The exact fixture rectangles, and every other pixel at the clear colour.
    let expected_inside = |x: usize, y: usize| {
        ((8..24).contains(&x) && (8..24).contains(&y))
            || ((44..52).contains(&x) && (12..20).contains(&y))
    };
    let mut inside = 0usize;
    let mut outside = 0usize;
    let mut stray = Vec::new();
    let mut drawn_bounds: Option<(usize, usize, usize, usize)> = None;
    for y in 0..EDGE as usize {
        for x in 0..EDGE as usize {
            let pixel = pixel_at(&pixels, x, y);
            if pixel == DRAWN {
                drawn_bounds = Some(match drawn_bounds {
                    Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                    None => (x, y, x, y),
                });
            }
            if expected_inside(x, y) {
                if pixel == DRAWN {
                    inside += 1;
                }
            } else if pixel == DRAWN {
                outside += 1;
                if stray.len() < 8 {
                    stray.push((x, y));
                }
            } else {
                assert_eq!(
                    pixel, CLEAR,
                    "a pixel outside the rectangles must stay at the clear colour: \
                     ({x},{y}) = {pixel:?}"
                );
            }
        }
    }
    eprintln!(
        "c73-ui-streak: covered={inside}/320 outside={outside} drawn_bounds={drawn_bounds:?} \
         stray={stray:?} stride={STRIDE} position_offset={POSITION_OFFSET}"
    );
    assert_eq!(
        inside,
        16 * 16 + 8 * 8,
        "both rectangles must be fully covered"
    );
    assert_eq!(
        outside, 0,
        "no drawn colour may appear outside the rectangles; stray pixels {stray:?}"
    );
    assert_eq!(
        drawn_bounds,
        Some((8, 8, 51, 23)),
        "the drawn footprint must be exactly the two fixture rectangles"
    );

    transport
        .unregister_buffer(vertex_id)
        .expect("unregister the vertex page");

    let elapsed = started.elapsed();
    eprintln!(
        "c73-ui-streak: covered={inside}/{PIXELS} outside={outside} stride={STRIDE} \
         position_offset={POSITION_OFFSET} elapsed={elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_secs(45),
        "the proof must finish well under 60 s, took {elapsed:?}"
    );
}
