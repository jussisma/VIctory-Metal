//! Cycle 71 hardware proof: both descriptor heaps bind through the live wire
//! shape with no refusal and no empty placeholder.
//!
//! The world boot reports `heap_unresolved kind=sampler class=no_allocation`,
//! `heap_empty_bound kind=sampler` and `heap_unresolved kind=resource
//! class=over_cap`. The host's whole-heap conversion needs three things from
//! the wire: a host-registered allocation, the exact in-allocation byte offset
//! and a descriptor count inside the byte budget. This test builds that shape
//! directly — a resource heap larger than the old `2^16` per-bind cap and an
//! active sampler heap, both backed by registered zero-copy pages — and drives
//! the same `SetDescriptorHeaps` command the guest emits.
//!
//! It asserts:
//!
//! * the submission is accepted and a kernel reading through `heap[0]` gets
//!   the exact word the test wrote (a zero placeholder cannot pass);
//! * `heap_unresolved` is empty and `heap_empty_bound` is zero for both kinds;
//! * the resolved descriptor count is non-zero and the resource heap carries
//!   more than `2^16` descriptors.
//!
//! Run serialized under the GPU lock, with the debug layer on:
//!
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c71_sampler_heap_gpu -- --test-threads=1 --include-ignored
//! ```
//!
//! Clean-room: synthetic heap pages, one synthetic kernel, one output page.
//! No guest binary, asset, path or proprietary name.
#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;

use victory_metal::MetalTransport;
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::wire::{Dispatch3d, ReplyStatus};
use victory_metal::wire_v3::{
    CommandV3, DescriptorHeapRefV3, DescriptorHeapsV3, PipelineRef, RootBufferView, SubmissionV3,
};

const HEAP_HANDLE: u64 = 0xC71A;
const PAGE_BYTES: usize = 16 * 1024;

const RESOURCE_GPU_BASE: u64 = 0x0100_0000;
/// More than the old `2^16` whole-heap cap; still inside the documented
/// 24 MiB converted-argument-buffer budget.
const RESOURCE_COUNT: usize = (1 << 16) + 1;
const RESOURCE_STRIDE: usize = 32;
/// Where inside the resource-heap page the descriptor's buffer contents live:
/// one byte past the descriptor array, so no heap slot aliases the data.
const DATA_OFFSET: usize = RESOURCE_COUNT * RESOURCE_STRIDE;
const WRITTEN: u32 = 0xC71A_BEEF;

const SAMPLER_GPU_BASE: u64 = 0x0200_0000;
const SAMPLER_COUNT: usize = 4;
const SAMPLER_STRIDE: usize = 16;

const ALLOC_RESOURCE_HEAP: u64 = 0x71A0;
const ALLOC_SAMPLER_HEAP: u64 = 0x71A1;
const ALLOC_OUT: u64 = 0x71A2;
const GENERATION: u32 = 1;

/// `heap[0].data[0]` is read through the implicit heap argument buffer and
/// stored to the root UAV's buffer, so only a real descriptor address can
/// produce `WRITTEN`.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct HeapEntry {
    device const uint *data;
    long reserved0;
    long reserved1;
};

struct Abi {
    device uint *out;
};

kernel void heap_read(device const HeapEntry *heap [[buffer(0)]],
                      constant Abi &abi [[buffer(2)]]) {
    abi.out[0] = heap[0].data[0];
}
"#;

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut std::ffi::c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut std::ffi::c_void);
}

/// One page-aligned host allocation wrapped zero-copy as a Metal buffer.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn new(len: usize) -> Self {
        let len = len.div_ceil(PAGE_BYTES) * PAGE_BYTES;
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid PAGE_BYTES-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, PAGE_BYTES, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: the allocation is `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is one live `len`-byte range.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.len) }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }

    fn word(&self) -> u32 {
        // SAFETY: the allocation holds at least four bytes.
        unsafe { std::ptr::read(self.ptr.cast::<u8>().cast::<u32>()) }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `posix_memalign` and was unregistered.
        unsafe { free(self.ptr) };
    }
}

fn write_words(bytes: &mut [u8], offset: usize, words: &[u32]) {
    for (index, word) in words.iter().enumerate() {
        let at = offset + index * 4;
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
}

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Vec<u8> {
    let metal = tool_path("metal").expect("the Metal toolchain (metal) must be installed");
    let metallib = tool_path("metallib").expect("the Metal toolchain (metallib) must be installed");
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
    fs::read(&library).expect("read compiled metallib")
}

fn scratch_dir(stem: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("victory-{stem}-{nanos}"));
    fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Writes slot 0 of a resource heap: a raw RDNA 2 buffer descriptor naming the
/// word this test wrote inside the same registered page.
fn write_resource_heap(page: &mut HostPage) {
    let address = RESOURCE_GPU_BASE + DATA_OFFSET as u64;
    let words = [
        address as u32,
        ((address >> 32) as u32) & 0xFFFF,
        4, // NUM_RECORDS: the descriptor's byte length when STRIDE is 0
        0,
        0,
        0,
        0,
        0,
    ];
    let bytes = page.bytes();
    write_words(bytes, 0, &words);
    bytes[DATA_OFFSET..DATA_OFFSET + 4].copy_from_slice(&WRITTEN.to_le_bytes());
}

/// Writes slot 0 of a sampler heap: a linear, clamp-to-edge sampler. Remaining
/// slots stay zero, which is a legal null descriptor.
fn write_sampler_heap(page: &mut HostPage) {
    write_words(
        page.bytes(),
        0,
        &[0b0000_0010, 0, 0b0000_0100_0100_0000, 0],
    );
}

#[test]
#[ignore = "hardware: needs a Metal device, the Metal toolchain and the GPU lock"]
fn both_heaps_convert_with_no_refusal_and_no_empty_bind() {
    let dir = scratch_dir("c71-sampler-heap");
    let metallib = compile_metallib(&dir, "c71_heap", MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");

    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[RootParameterSpec {
            kind: RootParameterKind::UnorderedAccessView,
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("one root UAV layout");
    transport
        .register_content_hashed_compute_pipeline(
            HEAP_HANDLE,
            &metallib,
            "heap_read",
            b"",
            PipelineAbi::compute(layout),
        )
        .expect("compute pipeline must register");

    let mut resource_page = HostPage::new(DATA_OFFSET + 16);
    write_resource_heap(&mut resource_page);
    let mut sampler_page = HostPage::new(SAMPLER_COUNT * SAMPLER_STRIDE);
    write_sampler_heap(&mut sampler_page);
    let mut out_page = HostPage::new(4);
    // A sentinel the shader must overwrite.
    out_page.bytes()[..4].copy_from_slice(&0u32.to_le_bytes());

    // SAFETY: the pages are PAGE_BYTES aligned, zeroed and outlive the
    // submission; each `len` is a whole number of registration pages.
    let resource_id = unsafe {
        transport.register_zerocopy(resource_page.raw(), resource_page.len)
    }
    .expect("resource heap page must register");
    // SAFETY: as above.
    let sampler_id = unsafe {
        transport.register_zerocopy(sampler_page.raw(), sampler_page.len)
    }
    .expect("sampler heap page must register");
    // SAFETY: as above.
    let out_id =
        unsafe { transport.register_zerocopy(out_page.raw(), out_page.len) }.expect("out page");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_RESOURCE_HEAP, GENERATION), resource_id);
    allocations.insert((ALLOC_SAMPLER_HEAP, GENERATION), sampler_id);
    allocations.insert((ALLOC_OUT, GENERATION), out_id);

    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::SetComputePipeline(PipelineRef {
                pipeline_id: HEAP_HANDLE,
            }),
            // Both list-wide heaps exactly as `record_active_heaps` emits them
            // after a successful share resolution.
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(DescriptorHeapRefV3 {
                    allocation_id: ALLOC_RESOURCE_HEAP,
                    generation: GENERATION,
                    offset: 0,
                    gpu_base: RESOURCE_GPU_BASE,
                    stride: RESOURCE_STRIDE as u32,
                    count: RESOURCE_COUNT as u32,
                    active: true,
                }),
                sampler: Some(DescriptorHeapRefV3 {
                    allocation_id: ALLOC_SAMPLER_HEAP,
                    generation: GENERATION,
                    offset: 0,
                    gpu_base: SAMPLER_GPU_BASE,
                    stride: SAMPLER_STRIDE as u32,
                    count: SAMPLER_COUNT as u32,
                    active: true,
                }),
            }),
            CommandV3::SetRootBufferView(RootBufferView {
                slot: 0,
                allocation_id: ALLOC_OUT,
                generation: GENERATION,
                offset: 0,
                length: 16,
            }),
            CommandV3::Dispatch3d(Dispatch3d {
                pipeline_id: HEAP_HANDLE,
                group_counts: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                bindings: Vec::new(),
            }),
        ],
    };
    let reply = transport
        .submit_v3(&submission, &allocations)
        .expect("both whole heaps execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "dispatch status");
    transport.wait_for_gpu().expect("the GPU drains");

    let observed = out_page.word();
    eprintln!("c71 heap verdict: observed=0x{observed:08X} expected=0x{WRITTEN:08X}");
    assert_eq!(
        observed, WRITTEN,
        "the shader read through the converted resource heap, not zeros"
    );

    let census = victory_metal::macos::bindings::heap_bind_census();
    eprintln!("c71 heap census: {census}");
    assert!(
        census.contains("heap_unresolved=[]"),
        "no heap conversion refusal: {census}"
    );
    assert!(
        census.contains("heap_empty_bound=[resource:0,sampler:0]"),
        "no empty placeholder was bound: {census}"
    );
    assert!(
        census.contains("heap_whole_bound=[resource:1,sampler:1]"),
        "both heaps converted whole: {census}"
    );
    assert!(
        census.contains(&format!(
            "heap_whole_descriptors=[resource:{RESOURCE_COUNT},sampler:{SAMPLER_COUNT}]"
        )),
        "the converted descriptor counts are the wire counts: {census}"
    );
    assert!(
        census.contains("heap_bound_descriptors=2"),
        "the resource buffer and the sampler both resolved: {census}"
    );

    transport.unregister_buffer(out_id).expect("unregister out");
    transport
        .unregister_buffer(sampler_id)
        .expect("unregister sampler heap");
    transport
        .unregister_buffer(resource_id)
        .expect("unregister resource heap");
    let _ = fs::remove_dir_all(&dir);
}
