//! Cycle 64 hardware proof: the descriptor-table fast path renders exactly.
//!
//! Phase 1 measured the guest command path bound by per-bind descriptor and
//! seam work: the Cycle 47 table cache had admitted its 2,048 entries and then
//! answered `hits=6516 misses=118784 not_admitted=116732` — every later bind
//! re-resolved the same table because no admitted entry's lease was ever
//! released. Cycle 64 drains a list's retained words once its work has run, so
//! a hot table is served from the cache instead of the seam.
//!
//! This test runs the whole producer-to-GPU path on the fast path:
//!
//! 1. a synthetic page holds one sentinel dword at a descriptor's range;
//! 2. the same descriptor table is bound twice through
//!    [`victory_gpu::native_metal::table_cache::TableCache`]; the first bind is
//!    a miss that resolves through the seam, the second is a **hit** that makes
//!    no seam call and returns the cached table;
//! 3. the hit's table is submitted to the real `DirectMetalTransport` with a
//!    draw whose fragment shader reads the sentinel;
//! 4. the readback must equal the sentinel exactly, so the cache cannot change
//!    which bytes the GPU reads.
//!
//! ```text
//! c64cmd verdict: case=cache-hit first=0x600dcafe retains_before=1 retains_after=1 matches=1
//! ```
//!
//! Clean-room: one synthetic page with one sentinel, one synthetic shader, one
//! 8x8 target. No guest binary, asset, path or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 900 cargo test --locked -p victory-gpu \
//!   --target aarch64-apple-darwin --test c64_cmd_cost_gpu \
//!   -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! Without a Metal device or Apple's `metal`/`metallib` toolchain it prints
//! `PARTIAL` and returns instead of failing.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use victory_gpu::native_metal::bindings::{
    DescriptorEntry, GuestBinding, GuestRange, GuestRangeResolver, ResolveError, PAGE,
};
use victory_gpu::native_metal::table_cache::TableCache;
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableV3, DrawState,
    LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 8;
const ALLOCATION_BYTES: usize = PAGE as usize;
const TARGET: u64 = 0xC640;
const SOURCE: u64 = 0xC641;
const PIPELINE: u64 = 0xC64_0001;
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
const GUEST_BASE: u64 = 0x4c64_0000;
const VIEW_OFFSET: u64 = 0x40;
const SENTINEL: u32 = 0x600D_CAFE;
const TABLE_HANDLE: u64 = 0xC64_0000;

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Desc {
    device const uint *data;
    long reserved0;
    long valid_bytes;
};

struct TableAbi {
    device Desc *descriptors [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut c64_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0),
                          float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 c64_fragment(constant TableAbi &abi [[buffer(2)]],
                             float4 position [[position]]) {
    Desc d = abi.descriptors[0];
    uint word = d.data[0];
    return float4(float(word & 0xFFu) / 255.0,
                  float((word >> 8) & 0xFFu) / 255.0,
                  float((word >> 16) & 0xFFu) / 255.0,
                  float((word >> 24) & 0xFFu) / 255.0);
}
"#;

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

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

fn compile_metallib(dir: &Path) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join("c64cmd.metal");
    let air = dir.join("c64cmd.air");
    let library = dir.join("c64cmd.metallib");
    fs::write(&source, MSL).expect("write MSL source");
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

/// A resolver over one registered share allocation mapped at [`GUEST_BASE`],
/// counting the seam calls the cache must remove on a hit.
struct OneAllocation {
    pins: Mutex<Vec<u64>>,
    resolves: AtomicUsize,
    retains: AtomicUsize,
}

impl OneAllocation {
    fn new() -> Self {
        Self {
            pins: Mutex::new(Vec::new()),
            resolves: AtomicUsize::new(0),
            retains: AtomicUsize::new(0),
        }
    }
}

impl GuestRangeResolver for OneAllocation {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        self.resolves.fetch_add(1, Ordering::Relaxed);
        let end = guest_address.checked_add(len);
        let inside = guest_address >= GUEST_BASE
            && end.is_some_and(|end| end <= GUEST_BASE + ALLOCATION_BYTES as u64);
        if len == 0 || !inside {
            return Err(ResolveError::Unmapped {
                address: guest_address,
                len,
            });
        }
        let first = (guest_address - GUEST_BASE) / PAGE;
        let last = (guest_address - GUEST_BASE + len - 1) / PAGE;
        Ok(GuestRange {
            allocation_id: SOURCE,
            generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
            byte_offset: first * PAGE,
            size: (last - first + 1) * PAGE,
        })
    }

    fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
        self.retains.fetch_add(1, Ordering::Relaxed);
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

fn table_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("one-table fragment root signature must build");
    PipelineAbi::graphics(None, Some(layout))
}

fn pass(table: DescriptorTableV3, sequence: u32) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list: None,
        commands: vec![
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
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(table),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    }
}

fn first_pixel(pixels: &[u8]) -> u32 {
    u32::from_le_bytes([pixels[0], pixels[1], pixels[2], pixels[3]])
}

#[test]
#[ignore = "Cycle 64 GPU proof; run under gpu-lock with --ignored --nocapture"]
fn a_cached_descriptor_table_renders_exact_pixels() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c64cmd note: MTL_DEBUG_LAYER={layer:?}; the validated run requires MTL_DEBUG_LAYER=1"
        );
    }

    // 1. One registered page, one sentinel at the descriptor's range.
    let seam = Arc::new(OneAllocation::new());
    let resolver: Arc<dyn GuestRangeResolver> = seam.clone();
    let address = GUEST_BASE + VIEW_OFFSET;
    let entries = [DescriptorEntry::Buffer(GuestBinding { address, len: 4 })];

    // 2. First bind: a miss that resolves through the seam; second bind: the
    //    same key, served from the cache with no seam call.
    let cache = TableCache::new();
    let first = cache
        .bind(&resolver, TABLE_HANDLE, 0, 0, DescriptorKind::Srv, &entries, None)
        .expect("the first bind resolves");
    let (first_table, first_pins) = first.into_parts();
    assert_eq!(seam.retains.load(Ordering::Relaxed), 1, "the miss pins once");
    let second = cache
        .bind(&resolver, TABLE_HANDLE, 0, 0, DescriptorKind::Srv, &entries, None)
        .expect("the identical table is a cache hit");
    let (table, second_pins) = second.into_parts();
    assert_eq!(
        seam.resolves.load(Ordering::Relaxed),
        1,
        "the hit performs no resolve"
    );
    assert_eq!(
        seam.retains.load(Ordering::Relaxed),
        1,
        "the hit performs no retain"
    );
    assert_eq!(table, first_table, "the hit returns the same wire table");
    // The unused binds' pins are released; the list's own retention is what
    // the harness measures.
    first_pins.release();
    second_pins.release();

    // 3. Execute the cache-hit table on the GPU.
    let dir = TempDir::new("c64-cmd-cost");
    let Some(library) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        return;
    };
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device available ({error}); proof skipped");
            return;
        }
    };
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("c64_fragment".to_string()),
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(PIPELINE, &library, "c64_vertex", &state, table_abi())
        .expect("the descriptor pipeline registers");

    let mut page = HostPage::new(ALLOCATION_BYTES);
    page.write(VIEW_OFFSET as usize, &SENTINEL.to_le_bytes());
    // SAFETY: the page is a live 16 KiB-aligned allocation that outlives the
    // transport's submissions.
    let source = unsafe { transport.register_zerocopy(page.ptr.cast::<u8>(), ALLOCATION_BYTES) }
        .expect("source page registers");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, victory_metal::macos::render::PixelFormat::Rgba8Unorm)
        .expect("colour target creates");
    let target_handle = transport
        .register_render_target(&target)
        .expect("target registers");
    let allocations = HashMap::from([
        ((SOURCE, 1u32), source),
        ((TARGET, 1u32), VmBufferId(target_handle.0)),
    ]);

    device::reset_buffer_range_miss_census();
    let reply = transport
        .submit_v3(&pass(table.clone(), 1), &allocations)
        .expect("the cached table executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "the host accepts the cached table");
    transport.wait_for_gpu().expect("the draw completes");
    let pixels = transport
        .read_render_target_bytes(&target)
        .expect("readback");
    let first = first_pixel(&pixels);
    assert!(
        device::buffer_range_miss_census().is_empty(),
        "the cached range enters no refusal census"
    );
    eprintln!(
        "c64cmd verdict: case=cache-hit first=0x{first:08x} retains_before=1 retains_after=1 \
         matches={}",
        u8::from(first == SENTINEL)
    );
    assert_eq!(first, SENTINEL, "the cached table reads the sentinel exactly");
    // Every other row repeats row 0: the whole target is the draw's.
    let row = EDGE as usize * 4;
    for y in 1..EDGE as usize {
        assert_eq!(&pixels[y * row..y * row + 4], &pixels[..4], "row {y}");
    }
}
