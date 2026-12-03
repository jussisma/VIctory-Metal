//! Cycle 77 hardware proof: the indexed vector-glyph draw binds the descriptor
//! entry its vertex program names, and only the entries a requirement names.
//!
//! The live shape (`.swarm/logs/c53-text-extrusion-part4.log`): the guest
//! enumerated exactly one 32-byte CBV descriptor at the table base, and the
//! 0x600-byte per-draw constant block starts at `base + 0x20` — the address of
//! entry 1. The program reads entry 1 at byte `0x20` and the 4x4 projection at
//! `entry1 + 0x160`. Before Cycle 77 the extra-entry path bound that address to
//! entry 0's own CBV data block (the Cycle 74 fallback), so the projection was
//! the block's record bytes. Cycle 77 binds the descriptor record the title
//! committed at the named slot when that record's target is guest memory.
//!
//! This file reproduces the live shape with a synthetic descriptor heap and two
//! synthetic allocations:
//!
//! * slot 0 (the handle) is entry 0, a CBV naming the per-draw block at
//!   `base + 0x20` (the block's first byte, exactly as live);
//! * slot 1 (byte `0x20`) holds a real RDNA 2 buffer descriptor naming the
//!   projection block;
//! * the program reads entry 1 at `0x20` and the projection at `+0x160`.
//!
//! Tests:
//!
//! 1. `a_named_entry_binds_the_committed_descriptor_record` — the enumeration
//!    is one entry; the requirement names entry 1; the pre-cycle binding is the
//!    per-draw block, the new binding is the committed record, and the record's
//!    16 floats at `+0x160` are finite.
//! 2. `an_unnamed_entry_stays_unbound` — only the named index is read; a live
//!    slot the requirement does not name, and a named index outside the
//!    committed heap, stay unbound.
//! 3. `the_named_entry_keeps_the_glyph_inside_the_viewport` — the resolved
//!    record renders the indexed quad inside the viewport (no right-edge run);
//!    the pre-cycle block binding sweeps to the right edge.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked --profile diag -p victory-gpu \
//!   --target aarch64-apple-darwin --test c77_glyph_reach \
//!   -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! Clean-room: one synthetic record block, one synthetic projection, one index
//! page. No title binary, asset, path, hash or dump.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_gpu::list::reach_named_table_entries;
use victory_gpu::native_metal::bindings::{
    self, DescriptorEntry, DescriptorSlot, GuestRange, GuestRangeResolver, PAGE, ResolveError,
};
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorHeapRefV3, DescriptorKind,
    DescriptorTableEntryV3, DescriptorTableV3, DrawIndexedState, IndexBufferBinding, IndexFormat,
    LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, UserDataStage,
    Viewport, translated_heap_register,
};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 64;
const PIXELS: usize = (WIDTH as usize) * (HEIGHT as usize);
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// The drawn colour: `(0.5, 0, 0.5, 1)`, exact in unorm8.
const COLOUR: [u8; 4] = [128, 0, 128, 255];

/// The per-draw constant block's byte length (the live `len=0x600`).
const BLOCK_BYTES: usize = 0x600;
/// The heap window the live table was cut from (eight 32-byte descriptors).
const HEAP_COUNT: u32 = 8;

const TARGET: u64 = 0xC77_0;
const INDEX: u64 = 0xC77_1;
const BLOCK_A: u64 = 0xC77_2;
const BLOCK_B: u64 = 0xC77_3;
const PIPELINE: u64 = 0xC77_0001;

/// The table base and the named entry-1 handle: live offsets only.
const HEAP: u64 = 0x101b_79e0;
const SLOT_ONE: u64 = HEAP + 0x20;
/// Entry 0's CBV data block starts at `HEAP + 0x20`, exactly as live.
const BLOCK_A_GUEST: u64 = SLOT_ONE;
/// The projection block the committed entry-1 record names.
const BLOCK_B_GUEST: u64 = 0x1019_0000;
/// Page holds `[BLOCK_A_GUEST, BLOCK_A_GUEST + 0x600)` exactly.
const ALLOC_A_GUEST: u64 = BLOCK_A_GUEST & !(PAGE - 1);
const BLOCK_A_OFFSET: u64 = BLOCK_A_GUEST - ALLOC_A_GUEST;

/// The vertex program: entry 0 is the per-draw block (record rows at `+0x80`),
/// entry 1 is the projection (4x4 at `+0x160`), exactly the console shape.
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
    // Root slot 0 owns the translated heap slice at index 32; its entries are
    // 32 (entry 0) and 33 (entry 1).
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

    fn read_f32s(&self, offset: usize, count: usize) -> Vec<f32> {
        // SAFETY: the range is checked against the live allocation.
        unsafe {
            std::slice::from_raw_parts(self.ptr.cast::<u8>().add(offset).cast::<f32>(), count)
        }
        .to_vec()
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

/// A resolver over the two synthetic allocations, each one share page.
struct TwoBlocks {
    pins: Mutex<Vec<u64>>,
}

impl GuestRangeResolver for TwoBlocks {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        let end = guest_address.checked_add(len);
        for (start, allocation_id) in [
            (ALLOC_A_GUEST, BLOCK_A),
            (BLOCK_B_GUEST, BLOCK_B),
        ] {
            let inside = guest_address >= start
                && end.is_some_and(|end| end <= start + PAGE);
            if len == 0 || !inside {
                continue;
            }
            let first = (guest_address - start) / PAGE;
            let last = (guest_address - start + len - 1) / PAGE;
            return Ok(GuestRange {
                allocation_id,
                generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
                byte_offset: first * PAGE,
                size: (last - first + 1) * PAGE,
            });
        }
        Err(ResolveError::Unmapped {
            address: guest_address,
            len,
        })
    }

    fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
        let mut pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        let token = pins.len() as u64 + 1;
        pins.push(token);
        Ok(token)
    }

    fn retire(&self, token: u64) -> Result<(), ResolveError> {
        let mut pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        let index = pins
            .iter()
            .position(|&held| held == token)
            .ok_or(ResolveError::Retire("unknown token"))?;
        pins.swap_remove(index);
        Ok(())
    }
}

/// A raw RDNA 2 buffer descriptor (`V#`) as eight dwords.
fn v_sharp(address: u64, stride: u64, records: u64) -> [u32; 8] {
    let mut words = [0u32; 8];
    words[0] = address as u32;
    words[1] = ((address >> 32) as u32 & 0xFFFF) | ((stride as u32) & 0x3FFF) << 16;
    words[2] = records as u32;
    words
}

fn words(block: &HostPage, offset: usize) -> [u32; 8] {
    // SAFETY: the caller writes all eight dwords at `offset`.
    unsafe { *(block.ptr.cast::<u8>().add(offset).cast::<[u32; 8]>()) }
}

/// The record rows the program reads at `+0x80`: identity axes.
fn write_record(block: &mut HostPage, base: usize) {
    block.write_f32s(base + 0x80, &[1.0, 0.0, 0.0, 0.0]);
    block.write_f32s(base + 0x90, &[0.0, 1.0, 0.0, 0.0]);
    block.write_f32s(base + 0xA0, &[0.0, 0.0, 0.0, 0.0]);
    block.write_f32s(base + 0xB0, &[0.0, 0.0, 0.0, 0.0]);
}

/// The real projection at `+0x160`: scale clip x by 0.5, full height.
fn write_fixed_projection(block: &mut HostPage, base: usize) {
    block.write_f32s(
        base + 0x160,
        &[
            0.5, 0.0, 0.0, 0.0, // c0
            0.0, 1.0, 0.0, 0.0, // c1
            0.0, 0.0, 1.0, 0.0, // c2
            0.0, 0.0, 0.0, 1.0, // c3
        ],
    );
}

/// The pre-cycle reach: the per-draw block's own `+0x160` is record data, and
/// the `(1, 1)` corner sweeps past the right edge.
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

fn right_edge_rows(pixels: &[u8]) -> usize {
    (0..HEIGHT as usize)
        .filter(|&y| pixel(pixels, WIDTH as usize - 1, y) == COLOUR)
        .count()
}

fn drawn_pixels(pixels: &[u8]) -> usize {
    (0..PIXELS)
        .filter(|&at| {
            let p = &pixels[at * 4..at * 4 + 4];
            p == COLOUR
        })
        .count()
}

/// The live enumeration: slot 0 is the registry's CBV at the handle; slot 1
/// is the raw descriptor bytes at `+0x20`, which classify as a different kind
/// and stop the run at one entry.
fn enumerate_live(block_a: &HostPage) -> bindings::TypedDescriptorTableRun {
    let heap = DescriptorHeapRefV3 {
        allocation_id: BLOCK_A,
        generation: 1,
        offset: 0,
        gpu_base: HEAP,
        stride: 32,
        count: HEAP_COUNT,
        active: true,
    };
    let record_one = words(block_a, 0);
    bindings::enumerate_descriptor_table_in_heap(
        HEAP,
        &heap,
        false,
        None,
        |slot| {
            if slot == HEAP {
                DescriptorSlot::Live(
                    DescriptorKind::Cbv,
                    bindings::GuestBinding {
                        address: BLOCK_A_GUEST,
                        len: BLOCK_BYTES as u64,
                    },
                )
            } else if slot == SLOT_ONE {
                bindings::rdna2_view_descriptor_slot(&record_one)
            } else {
                DescriptorSlot::Empty
            }
        },
    )
    .expect("the live one-entry run enumerates")
}

/// The two-block fixture the reach rule reads.
struct Blocks {
    page_a: HostPage,
    page_b: HostPage,
    heap: DescriptorHeapRefV3,
    record_one: [u32; 8],
}

fn blocks() -> Blocks {
    let mut page_a = HostPage::new(PAGE as usize);
    let mut page_b = HostPage::new(PAGE as usize);
    // Entry 1's committed descriptor lives at `HEAP + 0x20`, the same byte
    // that starts entry 0's CBV data block. It names the projection block.
    let record_one = v_sharp(BLOCK_B_GUEST, 4, BLOCK_BYTES as u64 / 4);
    let mut raw = Vec::with_capacity(32);
    for word in record_one {
        raw.extend_from_slice(&word.to_le_bytes());
    }
    page_a.write(BLOCK_A_OFFSET as usize, &raw);
    write_record(&mut page_a, BLOCK_A_OFFSET as usize);
    write_wrong_projection(&mut page_a, BLOCK_A_OFFSET as usize);
    write_record(&mut page_b, 0);
    write_fixed_projection(&mut page_b, 0);
    let heap = DescriptorHeapRefV3 {
        allocation_id: BLOCK_A,
        generation: 1,
        offset: 0,
        gpu_base: HEAP,
        stride: 32,
        count: HEAP_COUNT,
        active: true,
    };
    Blocks {
        page_a,
        page_b,
        heap,
        record_one,
    }
}

#[test]
fn a_named_entry_binds_the_committed_descriptor_record() {
    let blocks = blocks();
    let run = enumerate_live(&blocks.page_a);
    assert_eq!(
        run.entries.len(),
        1,
        "the live run has exactly one committed descriptor"
    );
    assert_eq!(run.kind, DescriptorKind::Cbv);

    let before = bindings::GuestBinding {
        address: BLOCK_A_GUEST,
        len: BLOCK_BYTES as u64,
    };
    assert_eq!(
        before.address, SLOT_ONE,
        "the pre-cycle binding is entry 0's CBV data block at handle + 0x20"
    );

    let resolved = reach_named_table_entries(
        Some(&blocks.heap),
        run.entries.len(),
        &[(1, SLOT_ONE)],
        |slot| {
            if slot == SLOT_ONE {
                bindings::rdna2_view_descriptor_slot(&blocks.record_one)
            } else {
                DescriptorSlot::Empty
            }
        },
        |slot| match slot {
            DescriptorSlot::Live(_, binding) => {
                binding.address == BLOCK_B_GUEST && binding.len != 0
            }
            _ => false,
        },
        |_| Some((DescriptorKind::Cbv, before)),
    );
    let (_, slot) = resolved
        .first()
        .copied()
        .expect("the named entry resolves");
    let DescriptorSlot::Live(kind, after) = slot else {
        panic!("the named entry binds a descriptor record: {slot:?}");
    };
    assert_eq!(kind, DescriptorKind::Srv);
    assert_eq!(
        after.address, BLOCK_B_GUEST,
        "the named entry binds the committed record, not the per-draw block"
    );
    assert_eq!(after.len, BLOCK_BYTES as u64);
    assert_ne!(
        after.address, before.address,
        "the new binding differs from the CBV data block"
    );

    // The record's own projection floats are finite, and the pre-cycle block's
    // window is the record data the program must not read as a projection.
    let projection = blocks.page_b.read_f32s(0x160, 16);
    assert!(
        projection.iter().all(|value| value.is_finite()),
        "the projection at +0x160 is finite: {projection:?}"
    );
    let finite = projection.iter().all(|value| value.is_finite());
    assert!(finite, "the projection at +0x160 is finite: {projection:?}");
    eprintln!(
        "c77 reach verdict: case=named before=0x{before_address:x} after=0x{after_address:x} \
         kind={kind:?} finite={finite}",
        before_address = before.address,
        after_address = after.address,
    );
}

#[test]
fn an_unnamed_entry_stays_unbound() {
    let blocks = blocks();
    // Slot 2 is live and resolvable, but no requirement names it; only the
    // named slot 1 is read and bound.
    let resolved = reach_named_table_entries(
        Some(&blocks.heap),
        1,
        &[(1, SLOT_ONE)],
        |slot| {
            if slot == SLOT_ONE || slot == HEAP + 0x40 {
                DescriptorSlot::Live(
                    DescriptorKind::Srv,
                    bindings::GuestBinding {
                        address: BLOCK_B_GUEST,
                        len: 0x40,
                    },
                )
            } else {
                DescriptorSlot::Empty
            }
        },
        |_| true,
        |_| None,
    );
    assert_eq!(
        resolved.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
        vec![1],
        "no unnamed entry is bound"
    );

    // A named index outside the committed heap is the existing named gap.
    let outside = reach_named_table_entries(
        Some(&blocks.heap),
        1,
        &[(HEAP_COUNT as u16, HEAP + u64::from(HEAP_COUNT) * 32)],
        |_| panic!("an out-of-heap slot is never read"),
        |_| true,
        |_| None,
    );
    assert!(
        outside.is_empty(),
        "a requirement outside the committed table stays unbound"
    );
    eprintln!("c77 reach verdict: case=unnamed bound={} outside=0", resolved.len());
}

#[test]
fn the_named_entry_keeps_the_glyph_inside_the_viewport() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c77glyph note: MTL_DEBUG_LAYER={layer:?}; the validated run requires \
             MTL_DEBUG_LAYER=1"
        );
    }
    let Some(mut fixture) = fixture() else {
        return;
    };
    let dir = TempDir::new("c77-glyph");
    let Some(metallib) = compile_metallib(dir.path(), "glyph", MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };

    let blocks = blocks();
    let resolver = TwoBlocks {
        pins: Mutex::new(Vec::new()),
    };
    // The reach resolves the named entry from the live one-entry shape.
    let resolved = reach_named_table_entries(
        Some(&blocks.heap),
        1,
        &[(1, SLOT_ONE)],
        |slot| {
            if slot == SLOT_ONE {
                bindings::rdna2_view_descriptor_slot(&blocks.record_one)
            } else {
                DescriptorSlot::Empty
            }
        },
        |slot| match slot {
            DescriptorSlot::Live(_, binding) => resolver.resolve(binding.address, 1).is_ok(),
            _ => false,
        },
        |_| {
            Some((
                DescriptorKind::Cbv,
                bindings::GuestBinding {
                    address: BLOCK_A_GUEST,
                    len: BLOCK_BYTES as u64,
                },
            ))
        },
    );
    let (_, DescriptorSlot::Live(_, record)) = resolved
        .first()
        .copied()
        .expect("the named entry resolves")
    else {
        panic!("the named entry is a live descriptor record");
    };

    // Both entries resolve through the synthetic resolver to wire bindings.
    let (table, tokens) = bindings::descriptor_table_typed(
        &resolver,
        HEAP,
        victory_metal::wire_v3::TRANSLATED_HEAP_SET,
        translated_heap_register(UserDataStage::Vertex.mask(), 0),
        DescriptorKind::Cbv,
        &[
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: BLOCK_A_GUEST,
                len: BLOCK_BYTES as u64,
            }),
            DescriptorEntry::Buffer(record),
        ],
    )
    .expect("the named table resolves")
    .into_parts();
    let (control, control_tokens) = bindings::descriptor_table_typed(
        &resolver,
        HEAP,
        victory_metal::wire_v3::TRANSLATED_HEAP_SET,
        translated_heap_register(UserDataStage::Vertex.mask(), 0),
        DescriptorKind::Cbv,
        &[
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: BLOCK_A_GUEST,
                len: BLOCK_BYTES as u64,
            }),
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: BLOCK_A_GUEST,
                len: BLOCK_BYTES as u64,
            }),
        ],
    )
    .expect("the pre-cycle table resolves")
    .into_parts();
    let DescriptorTableEntryV3::Buffer(bound) = &table.bindings[1] else {
        panic!("entry 1 is a buffer");
    };
    assert_eq!(bound.offset, 0, "the record binding starts at its allocation");
    let DescriptorTableEntryV3::Buffer(control_bound) = &control.bindings[1] else {
        panic!("control entry 1 is a buffer");
    };
    assert_eq!(
        control_bound.offset, BLOCK_A_OFFSET,
        "the control binds the per-draw block, as the pre-cycle reach did"
    );

    let page_a = blocks.page_a;
    let page_b = blocks.page_b;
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

    let fixed = submit(&fixture, draw_with(table, &fixture.index), 1);
    let control_pixels = submit(&fixture, draw_with(control, &fixture.index), 2);

    let fixed_right = right_edge_rows(&fixed);
    let control_right = right_edge_rows(&control_pixels);
    eprintln!(
        "c77 glyph verdict: case=named right_edge={fixed_right} drawn={}/{}",
        drawn_pixels(&fixed),
        PIXELS
    );
    eprintln!(
        "c77 glyph verdict: case=pre-cycle right_edge={control_right} drawn={}/{}",
        drawn_pixels(&control_pixels),
        PIXELS
    );
    // Keep the pages alive until the GPU has read them.
    drop(page_a);
    assert_eq!(
        fixed_right, 0,
        "the named descriptor's projection keeps every vertex inside the viewport"
    );
    assert!(
        control_right > 0,
        "the pre-cycle block binding sweeps to the right edge"
    );
    bindings::retire_all(&resolver, &tokens);
    bindings::retire_all(&resolver, &control_tokens);
}
