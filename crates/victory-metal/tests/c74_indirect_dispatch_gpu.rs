//! Cycle 74 hardware proof: a compute PSO bound before a capacity split still
//! runs an indirect dispatch recorded in the continuation.
//!
//! `MetalProducer` streams a recording longer than the wire's command bound
//! into several submissions. Each submission is its own command buffer, so the
//! continuation must re-state the encoder-scoped compute state — the
//! `SetComputePipeline` bind and the root buffer view — before its dispatch.
//! The wire therefore carries the bind in the continuation, and this test
//! submits that continuation shape to the real Metal device:
//!
//! 1. submission 0 is the sealed part: it binds the compute pipeline and its
//!    root view and runs one direct dispatch, exactly what the producer seals
//!    before a split;
//! 2. submission 1 is the continuation: it re-states `SetComputePipeline` and
//!    `SetRootBufferView` and records `ExecuteIndirectDispatch` reading a
//!    two-group argument record from a share-backed page;
//! 3. the destination page must hold exactly `WORD_BASE + tid` for the two
//!    groups the record names, with the third word still zero. The direct
//!    dispatch writes only word 0, so words 1 and 2 prove the *indirect*
//!    dispatch ran in its continuation, not the earlier sealed work.
//!
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock --wait 2400 -- \
//!   env MTL_DEBUG_LAYER=1 cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c74_indirect_dispatch_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Clean-room: synthetic guest addresses, one synthetic kernel, four sentinel
//! words. No guest binary, asset, path or proprietary name.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;

use victory_metal::MetalTransport;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::wire::Dispatch3d;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    CommandV3, ExecuteIndirectDispatch, IndirectArguments, PipelineRef, RootBufferView,
    SubmissionV3,
};

/// The allocation ids the wire names; the guest addresses are only page bases.
const ARGUMENTS_ALLOCATION: u64 = 0xC740_0001;
const DESTINATION_ALLOCATION: u64 = 0xC740_0002;
const GENERATION: u32 = 1;

/// The argument record: two thread groups on a `[1, 1, 1]` group.
const GROUPS: [u32; 3] = [2, 1, 1];
/// The first word the kernel writes; `tid` is added.
const WORD_BASE: u32 = 0xC740_0000;
/// Respectively the sealed part and its continuation.
const SEALED_SEQUENCE: u32 = 0x7401;
const CONTINUATION_SEQUENCE: u32 = 0x7402;

/// Writes `WORD_BASE + tid` into the destination at `[[buffer(0)]]`.
const KERNEL_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c74_write_continuation(device uint *out [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    out[tid] = 0xC7400000u + tid;
}
"#;

/// Page-aligned host memory backing one `register_zerocopy` allocation.
struct PageBuffer {
    ptr: *mut u8,
    len: usize,
}

impl PageBuffer {
    fn new(page_size: usize, len: usize) -> Self {
        assert!(len != 0 && len.is_multiple_of(page_size));
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: the output pointer is a valid slot and the alignment/size are
        // the device page size and a multiple of it.
        let status = unsafe { posix_memalign(&mut ptr, page_size, len) };
        assert_eq!(status, 0, "posix_memalign failed with {status}");
        // SAFETY: `ptr` covers `len` writable bytes.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self {
            ptr: ptr.cast::<u8>(),
            len,
        }
    }

    fn write_words(&self, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            // SAFETY: the caller writes only the leading words of the page.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    word.to_le_bytes().as_ptr(),
                    self.ptr.add(index * 4),
                    4,
                );
            }
        }
    }

    fn words(&self, count: usize) -> Vec<u32> {
        let mut words = Vec::with_capacity(count);
        for index in 0..count {
            // SAFETY: `index` is bounded by the caller and the page is live.
            let bytes = unsafe { std::slice::from_raw_parts(self.ptr.add(index * 4), 4) };
            words.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        words
    }
}

impl Drop for PageBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `posix_memalign` above and is freed once.
        unsafe { free(self.ptr.cast::<c_void>()) };
    }
}

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

/// The commands a continuation re-states before its indirect dispatch.
fn continuation_commands(pipeline: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetRootBufferView(RootBufferView {
            slot: 0,
            allocation_id: DESTINATION_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: 4096,
        }),
        CommandV3::ExecuteIndirectDispatch(ExecuteIndirectDispatch {
            pipeline_id: pipeline,
            arguments: IndirectArguments {
                allocation_id: ARGUMENTS_ALLOCATION,
                generation: GENERATION,
                offset: 0,
                max_count: 1,
                count: None,
            },
            threads_per_group: [1, 1, 1],
        }),
    ]
}

/// The sealed part: the same bind and root view, one direct dispatch.
fn sealed_commands(pipeline: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
        CommandV3::SetRootBufferView(RootBufferView {
            slot: 0,
            allocation_id: DESTINATION_ALLOCATION,
            generation: GENERATION,
            offset: 0,
            length: 4096,
        }),
        CommandV3::Dispatch3d(Dispatch3d {
            pipeline_id: pipeline,
            group_counts: [1, 1, 1],
            threads_per_group: [1, 1, 1],
            bindings: Vec::new(),
        }),
    ]
}

/// The bind must precede the dispatch in the continuation, in exact order.
fn assert_continuation_order(commands: &[CommandV3]) {
    assert_eq!(
        commands.len(),
        3,
        "the continuation is exactly bind, root view, indirect dispatch"
    );
    assert!(
        matches!(
            commands[0],
            CommandV3::SetComputePipeline(PipelineRef { pipeline_id }) if pipeline_id != 0
        ),
        "the continuation starts by re-stating the compute bind"
    );
    assert!(
        matches!(commands[1], CommandV3::SetRootBufferView(_)),
        "the continuation re-states the compute root view"
    );
    assert!(
        matches!(
            commands[2],
            CommandV3::ExecuteIndirectDispatch(ExecuteIndirectDispatch { pipeline_id, .. })
                if pipeline_id != 0
        ),
        "the continuation ends with the indirect dispatch"
    );
}

#[test]
fn a_bind_before_a_split_reaches_the_indirect_dispatch() {
    // SAFETY: the test binary owns its environment and the suite runs with
    // `--test-threads=1`; nothing else reads it before the device is created.
    unsafe { std::env::set_var("MTL_DEBUG_LAYER", "1") };
    assert_eq!(
        std::env::var("MTL_DEBUG_LAYER").as_deref(),
        Ok("1"),
        "Metal API Validation must be in force for the proof"
    );

    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c74ind skip: no Metal device ({error}); proof skipped");
            return;
        }
    };
    let page_size = usize::try_from(
        transport
            .device_info()
            .expect("device info")
            .page_size,
    )
    .expect("page size fits usize");

    let arguments = PageBuffer::new(page_size, page_size);
    arguments.write_words(&GROUPS);
    let destination = PageBuffer::new(page_size, page_size);

    // SAFETY: both pages are page-aligned, a page multiple, and outlive every
    // submission below.
    let arguments_id = unsafe { transport.register_zerocopy(arguments.ptr, arguments.len) }
        .expect("argument page registers");
    let destination_id = unsafe { transport.register_zerocopy(destination.ptr, destination.len) }
        .expect("destination page registers");

    let pipeline = transport
        .compile_msl(KERNEL_MSL, "c74_write_continuation")
        .expect("synthetic kernel compiles");

    let allocations = HashMap::from([
        ((ARGUMENTS_ALLOCATION, GENERATION), arguments_id),
        ((DESTINATION_ALLOCATION, GENERATION), destination_id),
    ]);

    let sealed = sealed_commands(pipeline.0);
    let continuation = continuation_commands(pipeline.0);
    assert_continuation_order(&continuation);
    assert!(
        matches!(sealed.last(), Some(CommandV3::Dispatch3d(_))),
        "the sealed part ends with its own dispatch"
    );

    for (sequence, commands) in [
        (SEALED_SEQUENCE, sealed),
        (CONTINUATION_SEQUENCE, continuation),
    ] {
        let submission = SubmissionV3 {
            sequence,
            list: None,
            commands,
        };
        let reply = transport
            .submit_v3(&submission, &allocations)
            .expect("the v3 submission executes");
        assert_eq!(
            reply.status,
            ReplyStatus::Ok,
            "submission {sequence:#x} failed: {:?}",
            reply.status
        );
    }
    transport.wait_for_gpu().expect("the GPU completes");

    let expected: Vec<u32> = (0..GROUPS[0]).map(|tid| WORD_BASE + tid).collect();
    let observed = destination.words(GROUPS[0] as usize + 1);
    assert_eq!(
        observed[..GROUPS[0] as usize],
        expected,
        "the continuation's indirect dispatch wrote the argument record's group counts"
    );
    assert_eq!(
        observed[GROUPS[0] as usize], 0,
        "no thread past the record's group count runs"
    );
    eprintln!(
        "c74ind verdict: case=continuation-dispatch record={GROUPS:?} \
         expected={expected:?} observed={:?} sealed_sequence={SEALED_SEQUENCE:#x} \
         continuation_sequence={CONTINUATION_SEQUENCE:#x}",
        &observed[..GROUPS[0] as usize]
    );
}
