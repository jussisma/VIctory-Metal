//! Cycle 60 hardware proof: an unbounded console buffer descriptor binds its
//! registered allocation's remaining bytes and the draw reads them exactly.
//!
//! Post-transition frames dropped every draw of a command list with
//! `a descriptor table could not be resolved` /
//! `no shared xmem range for <addr>+4294967296`: the raw `V#`'s
//! `NUM_RECORDS × STRIDE` saturates at the 4 GiB wire cap, the base lies inside
//! a registered share allocation, and the full claimed length does not. The
//! fix resolves a table entry's bounds claim to the allocation's remaining
//! bytes (`GuestRangeResolver::resolve_clamped`).
//!
//! This test runs the whole producer-to-GPU path with one synthetic page:
//!
//! 1. a raw RDNA 2 `V#` with `NUM_RECORDS = 0xFFFF_FFFF`, `STRIDE = 4` decodes
//!    through `rdna2_view_descriptor_slot` to the 4 GiB cap;
//! 2. `descriptor_table_typed` resolves it through a resolver over the one
//!    registered allocation and binds `PAGE - 0x40` bytes at offset `0x40`;
//! 3. the real `DirectMetalTransport` executes a draw whose fragment shader
//!    reads the first dword, the *last* dword of the bound range and the
//!    descriptor's own valid-byte length, and writes them as RGBA8 pixels;
//! 4. the readback must equal both sentinels and the clamped length exactly;
//! 5. the unclamped 4 GiB entry, submitted directly, is still refused by the
//!    host (`UnknownHandle`, `past-the-end`): nothing reads past the backing.
//!
//! ```text
//! c60unbounded verdict: case=clamped first=0x600dcafe last=0x1a57d00d valid=65472 matches=1
//! c60unbounded verdict: case=unclamped-refused status=UnknownHandle why=past-the-end refused=1
//! ```
//!
//! Clean-room: one synthetic page with two sentinels, one synthetic shader,
//! one 8x8 target. No guest binary, asset, path or dump.
//!
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   .swarm/bin/timeout-guard 120 cargo test --locked -p victory-gpu \
//!   --target aarch64-apple-darwin --test c60_unbounded_descriptor_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! `victory-metal` cannot depend on `victory-gpu` (the dependency runs the
//! other way), so the proof lives with the resolution code it exercises.
//! Without a Metal device or Apple's `metal`/`metallib` toolchain it prints
//! `PARTIAL` and returns instead of failing.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_gpu::native_metal::bindings::{
    self, DescriptorEntry, DescriptorSlot, GuestRange, GuestRangeResolver, PAGE, ResolveError,
};
use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{self, DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::wire::{BufferBinding, MAX_RESOURCE_LEN, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DescriptorKind, DescriptorTableEntryV3,
    DescriptorTableV3, DrawState, LoadOp, PipelineRef, PrimitiveTopology, ScissorRect, StoreOp,
    SubmissionV3, Viewport,
};

const EDGE: u32 = 8;
/// The registered allocation: exactly one share page.
const ALLOCATION_BYTES: usize = PAGE as usize;
const TARGET: u64 = 0xC600;
const SOURCE: u64 = 0xC601;
const PIPELINE: u64 = 0xC60_0001;
const CLEAR_FLOAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// The guest VA the synthetic allocation is mapped at (the boot's address).
const GUEST_BASE: u64 = 0x44a0_0000;
/// The descriptor's base inside the allocation.
const VIEW_OFFSET: u64 = 0x40;
/// The view's first dword.
const SENTINEL_FIRST: u32 = 0x600D_CAFE;
/// The allocation's last dword: only a binding that reaches the allocation's
/// end can read it.
const SENTINEL_LAST: u32 = 0x1A57_D00D;

/// Reads the converter's 24-byte address descriptor from the top-level
/// argument buffer and writes three dwords as RGBA8 pixels:
///
/// * column 0: the view's first dword,
/// * column 1: the last dword the descriptor's valid length covers,
/// * column 2: the descriptor's own valid byte length.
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

vertex VOut c60_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0),
                          float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 c60_fragment(constant TableAbi &abi [[buffer(2)]],
                             float4 position [[position]]) {
    Desc d = abi.descriptors[0];
    uint column = uint(position.x);
    uint word = 0u;
    if (column == 0u) {
        word = d.data[0];
    } else if (column == 1u) {
        long last = d.valid_bytes / 4 - 1;
        word = last >= 0 ? d.data[last] : 0u;
    } else if (column == 2u) {
        word = uint(d.valid_bytes);
    }
    return float4(float(word & 0xFFu) / 255.0,
                  float((word >> 8) & 0xFFu) / 255.0,
                  float((word >> 16) & 0xFFu) / 255.0,
                  float((word >> 24) & 0xFFu) / 255.0);
}
"#;

/// A page-aligned zero-copy host page: the guest-side allocation.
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
    let source = dir.join("c60unbounded.metal");
    let air = dir.join("c60unbounded.air");
    let library = dir.join("c60unbounded.metallib");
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

/// A resolver over one registered share allocation of [`ALLOCATION_BYTES`]
/// mapped at [`GUEST_BASE`]. Resolution is the share provider's contract: a
/// page-window over the allocation, `Unmapped` past its end. It does not
/// override `resolve_clamped`, so the seam's own default is what runs.
struct OneAllocation {
    pins: Mutex<Vec<u64>>,
}

impl GuestRangeResolver for OneAllocation {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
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

fn column_dword(pixels: &[u8], column: usize) -> u32 {
    let at = column * 4;
    u32::from_le_bytes([pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]])
}

#[test]
fn an_unbounded_descriptor_binds_its_allocation_and_reads_exact_pixels() {
    let layer = std::env::var("MTL_DEBUG_LAYER").unwrap_or_default();
    if layer != "1" {
        eprintln!(
            "c60unbounded note: MTL_DEBUG_LAYER={layer:?}; the validated run requires \
             MTL_DEBUG_LAYER=1"
        );
    }

    // 1. The descriptor the title wrote: unbounded, saturating at the cap.
    let resolver = OneAllocation {
        pins: Mutex::new(Vec::new()),
    };
    let address = GUEST_BASE + VIEW_OFFSET;
    let DescriptorSlot::Live(kind, unbounded) =
        bindings::rdna2_view_descriptor_slot(&v_sharp(address, 4, u64::from(u32::MAX)))
    else {
        panic!("an unbounded V# decodes to a live buffer range");
    };
    assert_eq!(unbounded.len, MAX_RESOURCE_LEN, "the decode saturates at 4 GiB");
    assert_eq!(
        resolver.resolve(address, unbounded.len).unwrap_err().to_string(),
        "no shared xmem range for 0x44a00040+4294967296",
        "the full claim is the boot's refusal pair"
    );

    // 2. The table entry resolves to the allocation's remaining bytes.
    let (table, tokens) = bindings::descriptor_table_typed(
        &resolver,
        0xC60_0000,
        0,
        0,
        kind,
        &[DescriptorEntry::Buffer(unbounded)],
    )
    .expect("an unbounded descriptor inside a registered allocation resolves")
    .into_parts();
    let expected_len = ALLOCATION_BYTES as u64 - VIEW_OFFSET;
    let DescriptorTableEntryV3::Buffer(binding) = table.bindings[0] else {
        panic!("a buffer entry");
    };
    assert_eq!(binding.allocation_id, SOURCE);
    assert_eq!(binding.offset, VIEW_OFFSET);
    assert_eq!(binding.length, expected_len);
    assert_eq!(table.kind, DescriptorKind::Srv);

    // 3. Execute it on the GPU.
    let dir = TempDir::new("c60-unbounded");
    let Some(library) = compile_metallib(dir.path()) else {
        eprintln!("PARTIAL: Apple Metal toolchain (metal/metallib) not found; proof skipped");
        bindings::retire_all(&resolver, &tokens);
        return;
    };
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("PARTIAL: no Metal device available ({error}); proof skipped");
            bindings::retire_all(&resolver, &tokens);
            return;
        }
    };
    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("c60_fragment".to_string()),
        vertex_layout: None,
        ..PipelineState::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(PIPELINE, &library, "c60_vertex", &state, table_abi())
        .expect("the descriptor pipeline registers");

    let mut page = HostPage::new(ALLOCATION_BYTES);
    page.write(VIEW_OFFSET as usize, &SENTINEL_FIRST.to_le_bytes());
    page.write(ALLOCATION_BYTES - 4, &SENTINEL_LAST.to_le_bytes());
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
        .submit_v3(&pass(table, 1), &allocations)
        .expect("the clamped table executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "the host accepts the clamped range");
    transport.wait_for_gpu().expect("the draw completes");
    let pixels = transport
        .read_render_target_bytes(&target)
        .expect("readback");
    let first = column_dword(&pixels, 0);
    let last = column_dword(&pixels, 1);
    let valid = column_dword(&pixels, 2);
    assert!(
        device::buffer_range_miss_census().is_empty(),
        "the clamped range enters no refusal census"
    );
    eprintln!(
        "c60unbounded verdict: case=clamped first=0x{first:08x} last=0x{last:08x} valid={valid} \
         matches={}",
        u8::from(first == SENTINEL_FIRST && last == SENTINEL_LAST && u64::from(valid) == expected_len)
    );
    assert_eq!(first, SENTINEL_FIRST, "the view's first dword");
    assert_eq!(last, SENTINEL_LAST, "the allocation's last dword is inside the binding");
    assert_eq!(u64::from(valid), expected_len, "the descriptor carries the clamped length");
    // Every other row repeats row 0: the whole target is the draw's.
    let row = EDGE as usize * 4;
    for y in 1..EDGE as usize {
        assert_eq!(&pixels[y * row..y * row + 12], &pixels[..12], "row {y}");
    }
    bindings::retire_all(&resolver, &tokens);

    // 5. The unclamped claim never reaches the GPU as a 4 GiB binding.
    device::reset_buffer_range_miss_census();
    let unclamped = DescriptorTableV3 {
        set: 0,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
            allocation_id: SOURCE,
            generation: 1,
            offset: VIEW_OFFSET,
            length: MAX_RESOURCE_LEN,
        })],
    };
    let reply = transport
        .submit_v3(&pass(unclamped, 2), &allocations)
        .expect("an over-long range answers a reply");
    assert_eq!(reply.status, ReplyStatus::UnknownHandle, "refused, not read past");
    let census = device::buffer_range_miss_census();
    let bucket = census
        .iter()
        .find(|row| row.site == "descriptor-table")
        .unwrap_or_else(|| panic!("the refused table names its site: {census:?}"));
    eprintln!(
        "c60unbounded verdict: case=unclamped-refused status=UnknownHandle why={} refused=1",
        bucket.why
    );
}
