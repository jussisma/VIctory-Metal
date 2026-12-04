//! C70D hardware proof: a compute shader indexes the *whole* recorded heap.
//!
//! The translated MSL of a bindless shader loads a descriptor out of the implicit
//! resource-heap argument buffer at Metal `buffer(0)`:
//!
//! ```text
//! %entry = getelementptr i8, i8* <buffer(0)>, i64 index * 24
//! %address = load <T> addrspace(1)*, <T> addrspace(1)** %entry, align 8
//! ```
//!
//! The earlier C70B path bound the eight-byte zero placeholder when no per-table
//! slice filled the role, so such a load produced a zero `gpuAddress` and faulted.
//! This test records one active heap whose slot 0 is a raw RDNA 2 buffer
//! descriptor naming a word the test wrote, dispatches a kernel that reads that
//! word through the heap, and asserts the exact value reached the output buffer.
//! A zero placeholder, a wrong heap index or a wrong device address cannot pass.
//!
//! Run serialized under the GPU lock, with the debug layer on:
//!
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c70d_whole_heap_gpu -- --test-threads=1 --include-ignored
//! ```
//!
//! Clean-room: one synthetic heap page, one synthetic shader, one output page.
//! No guest binary, asset, path or dump.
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

const HEAP_HANDLE: u64 = 0xC70D;
const PAGE_BYTES: usize = 16 * 1024;
const GPU_BASE: u64 = 0x0100_0000;
const HEAP_COUNT: u32 = 64;
const HEAP_STRIDE: u32 = 32;
/// Where inside the heap page the descriptor's buffer contents live.
const DATA_OFFSET: usize = 0x800;
const WRITTEN: u32 = 0xDEAD_BEEF;

const ALLOC_HEAP: u64 = 0x70D0;
const ALLOC_OUT: u64 = 0x70D1;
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

/// One 16 KiB, page-aligned host page wrapped zero-copy as a Metal buffer.
struct HostPage(*mut c_void);

impl HostPage {
    fn new() -> Self {
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, PAGE_BYTES, PAGE_BYTES) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: the allocation is `PAGE_BYTES` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, PAGE_BYTES) };
        Self(raw)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the page is one live `PAGE_BYTES`-byte allocation.
        unsafe { std::slice::from_raw_parts_mut(self.0.cast::<u8>(), PAGE_BYTES) }
    }

    fn raw(&self) -> *mut u8 {
        self.0.cast()
    }

    fn word(&self, offset: usize) -> u32 {
        // SAFETY: `offset` is inside the live page.
        unsafe { std::ptr::read((self.0.cast::<u8>().add(offset)).cast::<u32>()) }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `posix_memalign` and was unregistered.
        unsafe { free(self.0) };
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

/// One active resource heap of raw descriptors. Slot 0 names a word this test
/// wrote; every other slot is a legal null.
fn write_heap_page(page: &mut HostPage) {
    let address = GPU_BASE + DATA_OFFSET as u64;
    page.bytes()[..4].copy_from_slice(&(address as u32).to_le_bytes());
    page.bytes()[4..8].copy_from_slice(&(((address >> 32) as u32) & 0xFFFF).to_le_bytes());
    // STRIDE = 0, NUM_RECORDS = 4 (the descriptor's byte length when strided 0).
    page.bytes()[8..12].copy_from_slice(&4u32.to_le_bytes());
    page.bytes()[DATA_OFFSET..DATA_OFFSET + 4].copy_from_slice(&WRITTEN.to_le_bytes());
}

#[test]
#[ignore = "hardware: needs a Metal device, the Metal toolchain and the GPU lock"]
fn a_compute_shader_reads_through_the_whole_recorded_heap() {
    let dir = scratch_dir("c70d-whole-heap");
    let metallib = compile_metallib(&dir, "c70d_heap", MSL);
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

    let mut heap_page = HostPage::new();
    write_heap_page(&mut heap_page);
    let mut out_page = HostPage::new();
    // A sentinel the shader must overwrite.
    out_page.bytes()[..4].copy_from_slice(&0u32.to_le_bytes());

    // SAFETY: both pages are 16 KiB aligned, zeroed and outlive the submission.
    let heap_id = unsafe { transport.register_zerocopy(heap_page.raw(), PAGE_BYTES) }
        .expect("heap page must register");
    // SAFETY: as above.
    let out_id = unsafe { transport.register_zerocopy(out_page.raw(), PAGE_BYTES) }
        .expect("output page must register");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_HEAP, GENERATION), heap_id);
    allocations.insert((ALLOC_OUT, GENERATION), out_id);

    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::SetComputePipeline(PipelineRef {
                pipeline_id: HEAP_HANDLE,
            }),
            // The list-wide heap the bindless shader indexes.
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(DescriptorHeapRefV3 {
                    allocation_id: ALLOC_HEAP,
                    generation: GENERATION,
                    offset: 0,
                    gpu_base: GPU_BASE,
                    stride: HEAP_STRIDE,
                    count: HEAP_COUNT,
                    active: true,
                }),
                sampler: None,
            }),
            // The root UAV the shader writes the read word into.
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
        .expect("the whole-heap dispatch executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "dispatch status");
    transport.wait_for_gpu().expect("the GPU drains");

    let observed = out_page.word(0);
    eprintln!("c70d verdict: heap_index=0 observed=0x{observed:08X} expected=0x{WRITTEN:08X}");
    assert_eq!(
        observed, WRITTEN,
        "the shader read the word through the heap's real descriptor, not zeros"
    );

    transport.unregister_buffer(out_id).expect("unregister out");
    transport
        .unregister_buffer(heap_id)
        .expect("unregister heap");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "hardware: needs the Metal toolchain and the GPU lock"]
fn c89_cached_full_size_heap_keeps_indirect_targets_resident_across_dispatches() {
    use victory_metal::wire::BufferBinding;
    use victory_metal::wire_v3::{
        DescriptorHeapSlotV3, DescriptorHeapUpdateV3, DescriptorTableEntryV3,
    };

    const COUNT: u32 = 1_245_184;
    const INDEX: u32 = COUNT - 1;
    const CHANGED: u32 = 0x1234_ABCD;

    let dir = scratch_dir("whole-heap-high-index");
    let source = MSL
        .replace(
            "device uint *out;",
            "device uint *out; device const uint *strides;",
        )
        .replace(
            "abi.out[0] = heap[0].data[0];",
            &format!("abi.out[1] = abi.strides[{INDEX}] == 4 ? heap[{INDEX}].data[0] : 0;"),
        );
    let original = compile_metallib(&dir, "high_heap_first", &source);
    let subsequent = compile_metallib(
        &dir,
        "high_heap_second",
        &source.replace("abi.out[1]", "abi.out[2]"),
    );
    let cached = compile_metallib(
        &dir,
        "high_heap_cached",
        &source.replace("abi.out[1]", "abi.out[3]"),
    );
    let transport = DirectMetalTransport::new().expect("Metal device");
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[
            RootParameterSpec {
                kind: RootParameterKind::UnorderedAccessView,
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::ShaderResourceView,
                size: 8,
                register: u32::from(victory_shader::emit::VIEW_STRIDES),
                space: victory_shader::emit::ROOT_CBV_SPACE,
            },
        ],
    )
    .expect("root UAV layout");
    for (id, library) in [
        (HEAP_HANDLE, &original),
        (HEAP_HANDLE + 1, &subsequent),
        (HEAP_HANDLE + 2, &cached),
    ] {
        transport
            .register_content_hashed_compute_pipeline(
                id,
                library,
                "heap_read",
                b"",
                PipelineAbi::compute(layout.clone()),
            )
            .expect("pipeline registration");
    }

    let page = HostPage::new();
    // Keep the indirect source out of all direct bindings. Reusing the
    // output allocation would make the source incidentally resident.
    let mut source_page = HostPage::new();
    source_page.bytes()[16..20].copy_from_slice(&WRITTEN.to_le_bytes());
    source_page.bytes()[20..24].copy_from_slice(&CHANGED.to_le_bytes());
    // SAFETY: this page is aligned and retained until GPU completion.
    let page_id = unsafe { transport.register_zerocopy(page.raw(), PAGE_BYTES) }.expect("page");
    let source_id = unsafe { transport.register_zerocopy(source_page.raw(), PAGE_BYTES) }
        .expect("indirect source page");
    let allocations = HashMap::from([
        ((ALLOC_OUT, GENERATION), page_id),
        ((ALLOC_HEAP, GENERATION), source_id),
    ]);
    let reference = DescriptorHeapRefV3 {
        allocation_id: ALLOC_HEAP,
        generation: GENERATION,
        offset: 0,
        gpu_base: GPU_BASE,
        stride: HEAP_STRIDE,
        count: COUNT,
        active: true,
    };
    for (sequence, pipeline_id, offset) in [
        (1, HEAP_HANDLE, Some(16)),
        (2, HEAP_HANDLE + 1, Some(20)),
        (3, HEAP_HANDLE + 2, None),
    ] {
        let version = u64::from(sequence);
        let mut commands = Vec::new();
        if let Some(offset) = offset {
            commands.push(CommandV3::UpdateDescriptorHeap(DescriptorHeapUpdateV3 {
                heap: Some(reference),
                previous_version: version - 1,
                version,
                slots: vec![DescriptorHeapSlotV3 {
                    index: INDEX,
                    view_stride: 4,
                    descriptor: Some(DescriptorTableEntryV3::Buffer(BufferBinding {
                        allocation_id: ALLOC_HEAP,
                        generation: GENERATION,
                        offset,
                        length: 4,
                    })),
                }],
            }));
        }
        commands.extend([
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(reference),
                sampler: None,
            }),
            CommandV3::SetComputePipeline(PipelineRef { pipeline_id }),
            CommandV3::SetRootBufferView(RootBufferView {
                slot: 0,
                allocation_id: ALLOC_OUT,
                generation: GENERATION,
                offset: 0,
                length: 16,
            }),
            CommandV3::Dispatch3d(Dispatch3d {
                pipeline_id,
                group_counts: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                bindings: Vec::new(),
            }),
        ]);
        let submission = SubmissionV3 {
            sequence,
            list: None,
            commands,
        };
        let bytes =
            victory_metal::wire_v3::encode_submission_v3(&submission).expect("encode heap delta");
        let decoded =
            victory_metal::wire_v3::decode_submission_v3(&bytes).expect("decode heap delta");
        assert_eq!(submission, decoded);
        assert_eq!(
            transport
                .submit_v3(&decoded, &allocations)
                .expect("dispatch")
                .status,
            ReplyStatus::Ok
        );
        assert!(transport.residency_is_native().unwrap());
        // Output, indirect input and the cache's shared null target. A
        // new replica or another bind does not add their allocations again.
        assert_eq!(transport.residency_allocation_count().unwrap(), 3);
    }
    transport.wait_for_gpu().expect("all dispatches finish");
    assert_eq!(page.word(4), WRITTEN);
    assert_eq!(page.word(8), CHANGED);
    assert_eq!(page.word(12), CHANGED);
    assert_eq!(transport.async_submit_stats().failed, 0);
    eprintln!("whole heap GPU readback index={INDEX} first={WRITTEN:#x} dirty={CHANGED:#x}");
    transport.unregister_buffer(page_id).expect("unregister output");
    transport.unregister_buffer(source_id).expect("unregister source");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "hardware: needs the Metal toolchain and the GPU lock"]
fn c88_unbound_view_metadata_is_zero_at_the_highest_heap_index() {
    let dir = scratch_dir("unbound-view-metadata");
    let source = format!(
        r#"
#include <metal_stdlib>
using namespace metal;
struct Abi {{
    device uint *out;
    device const uint4 *addresses;
    device const uint *strides;
}};
kernel void metadata(constant Abi &abi [[buffer(2)]]) {{
    abi.out[0] = abi.addresses[{index}].w;
    abi.out[1] = abi.strides[{index}];
}}
"#,
        index = victory_shader::emit::HEAP_VIEWS - 1,
    );
    let library = compile_metallib(&dir, "metadata", &source);
    let transport = DirectMetalTransport::new().expect("Metal device");
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[
            RootParameterSpec {
                kind: RootParameterKind::UnorderedAccessView,
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::ShaderResourceView,
                size: 8,
                register: 1,
                space: victory_shader::emit::MEMORY_SPACE,
            },
            RootParameterSpec {
                kind: RootParameterKind::ShaderResourceView,
                size: 8,
                register: u32::from(victory_shader::emit::VIEW_STRIDES),
                space: victory_shader::emit::ROOT_CBV_SPACE,
            },
        ],
    )
    .expect("metadata layout");
    transport
        .register_content_hashed_compute_pipeline(
            HEAP_HANDLE, &library, "metadata", b"", PipelineAbi::compute(layout),
        )
        .expect("pipeline registration");
    let mut output = HostPage::new();
    output.bytes()[..8].fill(0xff);
    // SAFETY: the aligned output page outlives the GPU work.
    let output_id = unsafe { transport.register_zerocopy(output.raw(), PAGE_BYTES) }
        .expect("output page");
    let allocations = HashMap::from([((ALLOC_OUT, GENERATION), output_id)]);
    let (bindings_before, bytes_before) = transport.memory_space_counters();
    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: vec![
            CommandV3::SetComputePipeline(PipelineRef { pipeline_id: HEAP_HANDLE }),
            CommandV3::SetRootBufferView(RootBufferView {
                slot: 0,
                allocation_id: ALLOC_OUT,
                generation: GENERATION,
                offset: 0,
                length: 8,
            }),
            CommandV3::Dispatch3d(Dispatch3d {
                pipeline_id: HEAP_HANDLE,
                group_counts: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                bindings: Vec::new(),
            }),
        ],
    };
    assert_eq!(
        transport.submit_v3(&submission, &allocations).expect("dispatch").status,
        ReplyStatus::Ok,
    );
    transport.wait_for_gpu().expect("metadata read completes");
    assert_eq!([output.word(0), output.word(4)], [0, 0]);
    let (bindings_after, bytes_after) = transport.memory_space_counters();
    let bindings = bindings_after - bindings_before;
    assert!(bindings > 0);
    assert_eq!(
        bytes_after - bytes_before,
        bindings * u64::from(victory_shader::emit::HEAP_VIEWS) * 16,
    );
    assert_eq!(transport.async_submit_stats().failed, 0);
    transport.unregister_buffer(output_id).expect("unregister output");
    let _ = fs::remove_dir_all(&dir);
}
