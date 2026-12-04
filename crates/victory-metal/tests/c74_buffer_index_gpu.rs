//! C74: a translated stage `USER_DATA` slot is not a Metal buffer index.
//!
//! Boot `c73-armed3` answered 25 submissions with
//! `Metal buffer argument index must be below 31`. The host log named the exact
//! value: `bind_index_invalid index=65284` — `0xFF04`, the Wire v3
//! `UserDataStage::Compute` address. D3D12 lets a title record root arguments
//! before the pipeline that declares them, so the write reached the encoder
//! while no ABI was bound and the raw stage address was handed to
//! `setBytes:atIndex:`.
//!
//! This file proves both halves of the contract:
//!
//! 1. A `USER_DATA` constants write recorded **before** its compute pipeline is
//!    deferred until the pipeline ABI and then bound through the reflected
//!    argument buffer; the kernel reads the exact bytes. Metal's index stays
//!    legal (`buffer(2)`, the converter's top-level argument buffer).
//! 2. A literal index at or above 31 stays a **named** refusal that carries its
//!    operands (`site=… index=…`), never a silent drop.
//!
//! Clean room: synthetic MSL, fixed words only. No title name, path or asset.
//!
//! Run under the exclusive GPU lock:
//! ```text
//! MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c74_buffer_index_gpu \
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

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::registry::{PipelineStage, PipelineState};
use victory_metal::wire::{BufferBinding, Dispatch1d, Dispatch3d, ReplyStatus};
use victory_metal::wire_v3::{
    CommandV3, PipelineRef, RootConstantsV3, SubmissionV3, UserDataStage,
};

const PIPELINE: u64 = 0xC741_1001;
const OUTPUT: u64 = 0xC741_0001;
const PAGE_BYTES: usize = 16 * 1024;
const MAGIC: u32 = 0xC74B_EEF0;

/// `args` is the converter's top-level argument buffer at `buffer(2)`; the
/// kernel writes the user-data word to the output buffer at `buffer(0)`.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c74_userdata(constant uint4 &args [[buffer(2)]],
                         device uint *out [[buffer(0)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        out[0] = args.x;
    }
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

    fn read_u32(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.len, "host page read out of bounds");
        // SAFETY: the range was checked in bounds and `self.ptr` is live.
        unsafe {
            let raw = self.ptr.cast::<u8>().add(offset).cast::<u32>();
            u32::from_le(std::ptr::read_unaligned(raw))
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

fn compute_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[RootParameterSpec {
            kind: RootParameterKind::Constants,
            size: 16,
            register: 0,
            space: victory_shader::emit::USER_DATA_SPACE,
        }],
    )
    .expect("compute USER_DATA root signature must build");
    PipelineAbi::compute(layout)
}

#[test]
fn a_stage_user_data_write_before_its_pipeline_lands_in_the_argument_buffer() {
    let dir = TempDir::new("c74-buffer-index");
    let Some(library) = compile_metallib(dir.path(), "c74_buffer_index", MSL) else {
        eprintln!("PARTIAL: Apple Metal toolchain not found; the buffer-index proof did not run");
        return;
    };
    let transport = DirectMetalTransport::new().expect("this hardware proof needs a Metal device");
    let output = HostPage::new(PAGE_BYTES);
    // SAFETY: the page is 16 KiB aligned and outlives the submission.
    let output_id = unsafe { transport.register_zerocopy(output.raw(), PAGE_BYTES) }
        .expect("output page registers");
    let allocations = HashMap::from([((OUTPUT, 1), VmBufferId(output_id.0))]);

    let state = PipelineState::default().encode(PipelineStage::Compute);
    transport
        .register_content_hashed_compute_pipeline(
            PIPELINE,
            &library,
            "c74_userdata",
            &state,
            compute_abi(),
        )
        .expect("the USER_DATA compute pipeline registers");

    let mut bytes = Vec::with_capacity(16);
    bytes.extend_from_slice(&MAGIC.to_le_bytes());
    bytes.extend_from_slice(&[0u8; 12]);

    let applied_before = transport.root_constants_applied_count();
    let inert_before = transport.inert_undeclared_constants_count();
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    // D3D12 records root state before the PSO; the wire carries
                    // the translated Compute USER_DATA address, not a Metal
                    // buffer index.
                    CommandV3::SetRootConstants(RootConstantsV3 {
                        slot: UserDataStage::Compute as u16,
                        bytes,
                    }),
                    CommandV3::SetComputePipeline(PipelineRef { pipeline_id: PIPELINE }),
                    CommandV3::Dispatch1d(Dispatch1d {
                        pipeline_id: PIPELINE,
                        threads: 1,
                        threads_per_group: 1,
                        bindings: vec![BufferBinding {
                            allocation_id: OUTPUT,
                            generation: 1,
                            offset: 0,
                            length: 4,
                        }],
                    }),
                ],
            },
            &allocations,
        )
        .expect("a deferred USER_DATA write is a valid submission");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.compute_encoders, 1, "one compute encoder");
    transport.wait_for_gpu().expect("GPU completes");

    assert_eq!(
        output.read_u32(0),
        MAGIC,
        "the kernel reads the exact deferred user-data word"
    );
    assert_eq!(
        transport.root_constants_applied_count(),
        applied_before + 1,
        "the write is applied, not dropped"
    );
    assert_eq!(
        transport.inert_undeclared_constants_count(),
        inert_before,
        "the write is not an inert acceptance"
    );
    eprintln!(
        "c74index verdict: case=deferred-user-data outcome=accepted wire_slot={} \
         metal_index=2 readback={:#x}",
        UserDataStage::Compute as u16, MAGIC
    );
}

#[test]
fn a_literal_index_at_or_above_31_is_refused_with_its_operands() {
    use victory_metal::macos::bindings::{
        last_invalid_bind_index, validate_metal_buffer_index, validate_metal_buffer_index_at,
    };

    for index in 0..=30 {
        assert_eq!(validate_metal_buffer_index(index).ok(), Some(index));
    }
    // The plain wrapper is the manifest/unit entry point; it still refuses.
    assert!(validate_metal_buffer_index(31).is_err());
    assert!(validate_metal_buffer_index(0xFF04).is_err());

    // A named site records the exact operands behind the fixed-class error.
    let error = validate_metal_buffer_index_at("compute-root-constants", 0xFF04)
        .expect_err("the stage address is not a Metal buffer index");
    assert!(error.to_string().contains("below 31"));
    assert_eq!(
        last_invalid_bind_index(),
        Some(("compute-root-constants", 0xFF04)),
        "the refusal names its site and index"
    );

    let error = validate_metal_buffer_index_at("vertex-stream", 31)
        .expect_err("vertex stream 31 is not a Metal buffer index");
    assert!(error.to_string().contains("below 31"));
    assert_eq!(
        last_invalid_bind_index(),
        Some(("vertex-stream", 31)),
        "the refusal names a different site unchanged"
    );
}

#[test]
fn root_and_table_uavs_keep_their_validated_share_range_through_retirement() {
    use victory_metal::macos::bindings::DescriptorTableKind;
    use victory_metal::wire_v3::{
        DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, RootBufferView,
    };

    let dir = TempDir::new("uav-share-range");
    let library = compile_metallib(
        dir.path(),
        "uav_share_range",
        r#"
#include <metal_stdlib>
using namespace metal;
struct View { device uint *data; ulong reserved; ulong length; };
struct RootArgs { device uint *data; };
struct TableArgs { device const View *table; };
kernel void root_store(constant RootArgs &args [[buffer(2)]]) {
    args.data[1] = 123;
}
kernel void table_store(constant TableArgs &args [[buffer(2)]]) {
    if (args.table[0].length == 4) {
        args.table[0].data[0] = 123;
    }
}
"#,
    )
    .expect("Metal toolchain for the UAV share readback");
    let pages = [HostPage::new(PAGE_BYTES), HostPage::new(PAGE_BYTES)];
    let transport = DirectMetalTransport::new().expect("Metal device");
    let state = PipelineState::default().encode(PipelineStage::Compute);
    for (index, (entry, kind)) in [
        ("root_store", RootParameterKind::UnorderedAccessView),
        (
            "table_store",
            RootParameterKind::DescriptorTable(DescriptorTableKind::UnorderedAccessView),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let pipeline = PIPELINE + 1 + index as u64;
        let layout = RootSignatureLayout::from_parameters(
            ReflectedStage::Compute,
            &[RootParameterSpec {
                kind,
                size: 8,
                register: 0,
                space: 0,
            }],
        )
        .unwrap();
        transport
            .register_content_hashed_compute_pipeline(
                pipeline,
                &library,
                entry,
                &state,
                PipelineAbi::compute(layout),
            )
            .expect("UAV pipeline");

        let output = &pages[index];
        // SAFETY: this page stays mapped until the explicit unregister below.
        let id = unsafe { transport.register_zerocopy(output.raw(), PAGE_BYTES) }.unwrap();
        let allocations = HashMap::from([((OUTPUT, 1), id)]);
        // Root addresses follow the argument-buffer ABI's 8-byte alignment.
        // Table descriptors can bind the final four-byte word directly.
        let valid_length = if kind == RootParameterKind::UnorderedAccessView {
            8
        } else {
            4
        };
        let offset = PAGE_BYTES as u64 - valid_length;
        for (case, length, expected) in [
            (0, valid_length + 4, ReplyStatus::UnknownHandle),
            (1, valid_length, ReplyStatus::Ok),
        ] {
            let bind = if kind == RootParameterKind::UnorderedAccessView {
                CommandV3::SetRootBufferView(RootBufferView {
                    slot: 0,
                    allocation_id: OUTPUT,
                    generation: 1,
                    offset,
                    length,
                })
            } else {
                CommandV3::SetDescriptorTable(DescriptorTableV3 {
                    set: 0,
                    base_register: 0,
                    kind: DescriptorKind::Uav,
                    bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                        allocation_id: OUTPUT,
                        generation: 1,
                        offset,
                        length,
                    })],
                })
            };
            let (reply, stats) = transport
                .submit_v3_with_stats(
                    &SubmissionV3 {
                        sequence: 10 + 2 * index as u32 + case,
                        list: None,
                        commands: vec![
                            CommandV3::SetComputePipeline(PipelineRef {
                                pipeline_id: pipeline,
                            }),
                            bind,
                            CommandV3::Dispatch3d(Dispatch3d {
                                pipeline_id: pipeline,
                                group_counts: [1, 1, 1],
                                threads_per_group: [1, 1, 1],
                                bindings: Vec::new(),
                            }),
                        ],
                    },
                    &allocations,
                )
                .expect("an answered UAV submission");
            assert_eq!(reply.status, expected, "{entry} length={length}");
            assert_eq!(stats.compute_encoders, case);
        }

        // Unregister is the lifetime boundary for no-copy host memory.
        transport
            .unregister_buffer(id)
            .expect("GPU retired before unregister");
        assert_eq!(output.read_u32(PAGE_BYTES - 4), 123, "{entry} store");
        assert_eq!(output.read_u32(PAGE_BYTES - 8), 0, "{entry} adjacent dword");
        assert_eq!(output.read_u32(0), 0, "{entry} allocation base");
        eprintln!("c86 UAV control entry={entry} overrun=refused last_dword=123 adjacent=0");
    }
}

#[test]
fn c91_compute_reads_and_writes_sparse_table_entries_across_wire_record_boundary() {
    use victory_metal::wire_v3::{
        DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, TRANSLATED_HEAP_RESET,
        TRANSLATED_HEAP_SET, TRANSLATED_HEAP_WIDE, translated_heap_register,
        translated_wide_heap_index,
    };

    let dir = TempDir::new("c91-wide-table");
    let library = compile_metallib(
        dir.path(),
        "wide_table",
        r#"
#include <metal_stdlib>
using namespace metal;
struct View { device uint *data; ulong reserved; ulong length; };
kernel void wide_table(constant View *heap [[buffer(0)]],
                       constant uint4 &args [[buffer(2)]],
                       uint lane [[thread_position_in_grid]]) {
    uint base = args.x >> 5;
    heap[base + 36].data[lane] = heap[base + 21].data[0] + lane;
}
"#,
    )
    .expect("Metal toolchain for the wide translated table");
    let input = HostPage::new(PAGE_BYTES);
    let output = HostPage::new(PAGE_BYTES);
    // SAFETY: this aligned page is writable and registration has not started.
    unsafe { input.raw().cast::<u32>().write(MAGIC.to_le()) };
    let transport = DirectMetalTransport::new().expect("Metal device");
    // SAFETY: both aligned pages stay live until the buffers are unregistered.
    let input_id = unsafe { transport.register_zerocopy(input.raw(), PAGE_BYTES) }.unwrap();
    let output_id = unsafe { transport.register_zerocopy(output.raw(), PAGE_BYTES) }.unwrap();
    let allocations = HashMap::from([((OUTPUT + 1, 1), input_id), ((OUTPUT, 1), output_id)]);
    let state = PipelineState::default().encode(PipelineStage::Compute);
    transport
        .register_content_hashed_compute_pipeline(
            PIPELINE,
            &library,
            "wide_table",
            &state,
            compute_abi(),
        )
        .expect("wide table pipeline");

    let descriptor = |index, flags, kind, allocation_id, length| {
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set: TRANSLATED_HEAP_SET,
            base_register: translated_heap_register(UserDataStage::Compute.mask(), index) | flags,
            kind,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id,
                generation: 1,
                offset: 0,
                length,
            })],
        })
    };
    let group_count = 9;
    let local_count = 64;
    let words = group_count * local_count;
    let mut constants = vec![0; 16];
    constants[..4].copy_from_slice(&(translated_wide_heap_index(0, false) * 32).to_le_bytes());
    let (reply, stats) = transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::SetComputePipeline(PipelineRef {
                        pipeline_id: PIPELINE,
                    }),
                    CommandV3::SetRootConstants(RootConstantsV3 {
                        slot: UserDataStage::Compute as u16,
                        bytes: constants,
                    }),
                    descriptor(
                        21,
                        TRANSLATED_HEAP_RESET | TRANSLATED_HEAP_WIDE,
                        DescriptorKind::Srv,
                        OUTPUT + 1,
                        4,
                    ),
                    descriptor(
                        36,
                        TRANSLATED_HEAP_WIDE,
                        DescriptorKind::Uav,
                        OUTPUT,
                        u64::from(words) * 4,
                    ),
                    CommandV3::Dispatch3d(Dispatch3d {
                        pipeline_id: PIPELINE,
                        group_counts: [group_count, 1, 1],
                        threads_per_group: [local_count, 1, 1],
                        bindings: Vec::new(),
                    }),
                ],
            },
            &allocations,
        )
        .expect("wide table submission");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.compute_encoders, 1);
    transport
        .wait_for_gpu()
        .expect("wide table dispatch completes");
    for lane in 0..words {
        assert_eq!(output.read_u32(lane as usize * 4), MAGIC + lane);
    }
    assert_eq!(output.read_u32(words as usize * 4), 0);
    transport.unregister_buffer(input_id).unwrap();
    transport.unregister_buffer(output_id).unwrap();
}
