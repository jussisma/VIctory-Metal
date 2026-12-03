//! Cycle 82 hardware proof: two distinct translated tables at the same root
//! slot and entry index must keep their own heap cells.
//!
//! Before Cycle 82 the translated heap was keyed only by `(root slot, first
//! entry)`: the vertex and fragment stage tables at slot 0 both wrote heap cell
//! 32, so the last slice won and one stage read the other's descriptors. The
//! host now decodes a plane from the stage mask (one plane per D3D stage bit)
//! and places each single-stage table in its own plane. A shared multi-stage
//! group stays in plane 0, byte-identical to the pre-Cycle-82 slice.
//!
//! The test binds two different constant blocks to the same root slot 0, entry
//! 0, one per stage:
//!
//! * the vertex table lives in plane 0 (`heap[32]`) and offsets a left-half
//!   quad by `(0, 0)`;
//! * the fragment table lives in plane 1 (`heap[64]`) and paints `(1, 0.5, 0)`.
//!
//! On the pre-Cycle-82 host the second slice overwrites the first at cell 32
//! (and the plane-1 absolute cell is outside the single-table reservation, so
//! the submission is refused). After the fix both stages read their own bytes:
//! the left quarter is painted `(255, 128, 0)` and the right quarter stays
//! clear.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! .swarm/bin/gpu-lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c82_stage_heap_planes_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: two synthetic constant blocks and one synthetic quad. No title
//! binary, asset, path, hash or dump.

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
use victory_metal::wire::BufferBinding;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp,
    SubmissionV3, UserDataStage, Viewport, MAX_DESCRIPTOR_BINDINGS_V3, TRANSLATED_HEAP_SET,
    translated_heap_register,
};

const WIDTH: u32 = 96;
const HEIGHT: u32 = 96;
const PAGE_BYTES: usize = 16 * 1024;
const BLOCK_BYTES: usize = 0x100;

const TARGET: u64 = 0xC82_0;
const VERTEX_BLOCK: u64 = 0xC82_1;
const FRAGMENT_BLOCK: u64 = 0xC82_2;
const PIPELINE: u64 = 0xC82_0001;

/// Plane 0 cell the vertex table starts at (`translated_heap_index(0, false)`).
const VERTEX_CELL: usize = MAX_DESCRIPTOR_BINDINGS_V3;
/// Plane 1 cell the fragment table starts at: one full plane after plane 0.
const FRAGMENT_CELL: usize = VERTEX_CELL + MAX_DESCRIPTOR_BINDINGS_V3;

/// The left-half quad offsets by the vertex block's first two floats and the
/// fragment paints the fragment block's first three floats. Each stage reads
/// the plane the host assigns its own stage mask.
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

vertex VOut plane_vertex(constant Desc *heap [[buffer(0)]],
                         uint vid [[vertex_id]]) {
    // Root slot 0 plane 0 (vertex): translated heap index 32.
    device const float *offset_block = heap[32].data;
    float2 offset = float2(offset_block[0], offset_block[1]);
    float2 corners[6] = { float2(-1.0, -1.0), float2( 0.0, -1.0), float2(-1.0, 1.0),
                          float2( 0.0, -1.0), float2( 0.0,  1.0), float2(-1.0, 1.0) };
    VOut out;
    out.position = float4(corners[vid] + offset, 0.0, 1.0);
    return out;
}

fragment float4 plane_fragment(constant Desc *heap [[buffer(0)]]) {
    // Root slot 0 plane 1 (fragment): translated heap index 64.
    device const float *color = heap[64].data;
    return float4(color[0], color[1], color[2], 1.0);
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

    fn write_f32s(&mut self, offset: usize, values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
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

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: the page came from `posix_memalign` and is freed once.
        unsafe {
            unsafe extern "C" {
                fn free(ptr: *mut c_void);
            }
            free(self.ptr);
        }
    }
}

/// Both stages declare the translated table at register 0 and a user-data
/// block, so [`PipelineAbi::heap_stage_mask`] carries vertex and fragment.
fn stage_layout(stage: ReflectedStage) -> RootSignatureLayout {
    RootSignatureLayout::from_parameters(
        stage,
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
    .expect("stage root signature must build")
}

fn table_abi() -> PipelineAbi {
    PipelineAbi::graphics(
        Some(stage_layout(ReflectedStage::Vertex)),
        Some(stage_layout(ReflectedStage::Fragment)),
    )
}

struct Fixture {
    transport: DirectMetalTransport,
    target: victory_metal::macos::render::RenderTarget,
    allocations: HashMap<(u64, u32), VmBufferId>,
    _vertex_block: HostPage,
    _fragment_block: HostPage,
}

fn fixture() -> Option<Fixture> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the plane proof did not run");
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

    let mut vertex_block = HostPage::new(PAGE_BYTES);
    // The correct vertex table offsets the quad by (0, 0); the fragment block
    // below starts with (1, 0.5, 0), so reading the wrong plane visibly moves
    // the quad off the left half.
    vertex_block.write_f32s(0, &[0.0, 0.0]);
    let mut fragment_block = HostPage::new(PAGE_BYTES);
    fragment_block.write_f32s(0, &[1.0, 0.5, 0.0]);

    // SAFETY: both pages are live and outlive the submissions.
    let vertex_handle =
        unsafe { transport.register_zerocopy(vertex_block.raw(), PAGE_BYTES) }
            .expect("vertex block must register");
    let fragment_handle =
        unsafe { transport.register_zerocopy(fragment_block.raw(), PAGE_BYTES) }
            .expect("fragment block must register");
    allocations.insert((VERTEX_BLOCK, 1), vertex_handle);
    allocations.insert((FRAGMENT_BLOCK, 1), fragment_handle);

    Some(Fixture {
        transport,
        target,
        allocations,
        _vertex_block: vertex_block,
        _fragment_block: fragment_block,
    })
}

fn register_pipeline(transport: &DirectMetalTransport, metallib: &[u8]) {
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("plane_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE,
            metallib,
            "plane_vertex",
            &pipeline_state,
            table_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
}

/// One pass, one quad. Both tables name root slot 0 entry 0; only the stage
/// mask (and therefore the host plane) differs.
fn draw() -> Vec<CommandV3> {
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
        // Vertex stage: root slot 0, entry 0, plane 0.
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: TRANSLATED_HEAP_SET,
            base_register: translated_heap_register(UserDataStage::Vertex.mask(), 0),
            kind: DescriptorKind::Cbv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: VERTEX_BLOCK,
                generation: 1,
                offset: 0,
                length: BLOCK_BYTES as u64,
            })],
        }),
        // Fragment stage: same root slot and entry, plane 1. The absolute cell
        // is `plane * MAX_DESCRIPTOR_BINDINGS_V3 + entry`.
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: TRANSLATED_HEAP_SET,
            base_register: translated_heap_register(
                UserDataStage::Fragment.mask(),
                MAX_DESCRIPTOR_BINDINGS_V3 as u16,
            ),
            kind: DescriptorKind::Cbv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: FRAGMENT_BLOCK,
                generation: 1,
                offset: 0,
                length: BLOCK_BYTES as u64,
            })],
        }),
        CommandV3::Draw(DrawState {
            vertex_count: 6,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn submit(fixture: &Fixture) -> Vec<u8> {
    let (reply, _stats) = fixture
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: draw(),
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

#[test]
fn two_stage_tables_at_the_same_root_entry_keep_their_own_planes() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c82plane note: MTL_DEBUG_LAYER={layer:?}; the validated run requires \
             MTL_DEBUG_LAYER=1"
        );
    }
    let Some(fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c82-plane");
    let Some(metallib) = compile_metallib(dir.path(), "plane", MSL) else {
        eprintln!("SKIP: Apple Metal toolchain (metal/metallib) not found; the proof did not run");
        return;
    };

    register_pipeline(&fixture.transport, &metallib);
    let pixels = submit(&fixture);

    // The left half is covered only when the vertex stage reads its own block
    // (offset 0,0). The fragment stage paints exactly its own block's colour.
    let left = pixel(&pixels, WIDTH as usize / 4, HEIGHT as usize / 2);
    let right = pixel(&pixels, 3 * WIDTH as usize / 4, HEIGHT as usize / 2);
    assert_eq!(
        left,
        [255, 128, 0, 255],
        "the fragment stage reads plane 1's colour, not the vertex table"
    );
    assert_eq!(
        right,
        [0, 0, 0, 255],
        "the vertex stage reads plane 0's offset (0,0), so the quad stays left"
    );

    eprintln!(
        "c82 verdict: vertex_cell={VERTEX_CELL} fragment_cell={FRAGMENT_CELL} \
         left={left:?} right={right:?} planes=2"
    );
}
