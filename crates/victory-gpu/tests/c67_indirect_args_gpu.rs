//! Cycle 67 hardware proof: an `ExecuteIndirect` argument type 10 whose record
//! is the 12-byte thread-group dispatch record runs as a GPU-driven dispatch,
//! through the same admission the guest path uses, and writes exact words.
//!
//! The guest logs one dropped class (`argument type has no native command`,
//! 4,411-4,496 calls per boot) and one signature shape: `kind=10 stride=12
//! max=1`. Twelve bytes is three `u32` — `{X, Y, Z}` — the record
//! `MTLDispatchThreadgroupsIndirectArguments` reads, and the record types 2 and
//! 105 already execute. A 100-byte `D3D12_DISPATCH_RAYS_DESC` cannot fit in 12
//! bytes, so the type value alone is not the shape: the admission is
//! `(kind = 10, stride = 12)`.
//!
//! This test drives the production guest recording and the real M4 Max Metal
//! device:
//!
//! 1. a page holds the guest's argument record `{4, 1, 1}` and is registered
//!    zero-copy; the CPU never reads it back;
//! 2. [`record_execute_indirect`] admits the `(10, 12)` plan and records
//!    `ExecuteIndirectDispatch` with the compute pipeline and `[[buffer(0)]]`
//!    destination the test binds;
//! 3. the host executes it; the destination page must hold exactly
//!    `0xC6700000 + tid` for the four dispatched threads and zero past them;
//! 4. a direct `Dispatch(4, 1, 1)` through the same kernel writes the same
//!    words into a second destination, so the indirect result is the direct
//!    result, not merely "some" bytes;
//! 5. the count-buffer form records the same indirect dispatch carrying the
//!    count reference, and the host refuses it by name (Metal's legacy
//!    indirect selectors have no count operand) without writing anything.
//!
//! ```text
//! /Users/ismadev/developer/compatibility/.swarm/bin/gpu-lock \
//!   --lock /tmp/victory-gpu.lock --wait 2400 -- sh -c \
//!   'export PATH="/opt/homebrew/opt/rustup/bin:$PATH"; \
//!    cargo test --locked -p victory-gpu --target aarch64-apple-darwin \
//!    --test c67_indirect_args_gpu -- --ignored --test-threads=1 --nocapture'
//! ```
//!
//! Clean-room: synthetic guest addresses, one synthetic kernel, four sentinel
//! words. No guest binary, asset, path or proprietary name.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use victory_gpu::native_metal::bindings::{self, GuestRange, GuestRangeResolver, ResolveError};
use victory_gpu::native_metal::list_fast::{
    record_execute_indirect, IndirectLayout, IndirectPlan, RecordSite, DISPATCH_RECORD_STRIDE,
};
use victory_gpu::native_metal::producer::{ensure_sequence, MetalList};
use victory_gpu::native_metal::queue;
use victory_metal::MetalTransport;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{CommandV3, RootBufferView};

/// Synthetic guest addresses: one page each.
const ARGUMENTS: u64 = 0x6_7000_0000;
const DESTINATION_INDIRECT: u64 = 0x6_7001_0000;
const DESTINATION_DIRECT: u64 = 0x6_7002_0000;
const COUNT: u64 = 0x6_7003_0000;

/// Allocation ids the resolver names and the host map keys.
const ARGUMENTS_ALLOCATION: u64 = 0xC670_0001;
const DESTINATION_INDIRECT_ALLOCATION: u64 = 0xC670_0002;
const DESTINATION_DIRECT_ALLOCATION: u64 = 0xC670_0003;
const COUNT_ALLOCATION: u64 = 0xC670_0004;

/// The guest's thread-group counts: four threads on a `[1, 1, 1]` group.
const GROUPS: [u32; 3] = [4, 1, 1];
/// The first word the kernel writes; `tid` is added.
const WORD_BASE: u32 = 0xC670_0000;

/// Writes `WORD_BASE + tid` into the destination at `[[buffer(0)]]`.
const KERNEL_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c67_write_words(device uint *out [[buffer(0)]],
                            uint tid [[thread_position_in_grid]]) {
    out[tid] = 0xC6700000u + tid;
}
"#;

/// A resolver over the four synthetic pages. The producer only resolves the
/// argument (and count) subranges; the destinations are named by id.
struct SyntheticPages;

fn page_of(address: u64) -> Option<(u64, u64)> {
    for (base, allocation) in [
        (ARGUMENTS, ARGUMENTS_ALLOCATION),
        (DESTINATION_INDIRECT, DESTINATION_INDIRECT_ALLOCATION),
        (DESTINATION_DIRECT, DESTINATION_DIRECT_ALLOCATION),
        (COUNT, COUNT_ALLOCATION),
    ] {
        if address >= base && address < base + binding_page() {
            return Some((allocation, base));
        }
    }
    None
}

fn binding_page() -> u64 {
    victory_gpu::native_metal::bindings::PAGE
}

impl GuestRangeResolver for SyntheticPages {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        let Some((allocation_id, base)) = page_of(guest_address) else {
            return Err(ResolveError::Unmapped {
                address: guest_address,
                len,
            });
        };
        let end = guest_address.checked_add(len);
        if len == 0 || !end.is_some_and(|end| end <= base + binding_page()) {
            return Err(ResolveError::Unmapped {
                address: guest_address,
                len,
            });
        }
        Ok(GuestRange {
            allocation_id,
            generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
            byte_offset: 0,
            size: binding_page(),
        })
    }

    fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
        Ok(1)
    }

    fn retire(&self, _token: u64) -> Result<(), ResolveError> {
        Ok(())
    }
}

fn install_session() -> Arc<SyntheticPages> {
    let resolver = Arc::new(SyntheticPages);
    bindings::set_resolver_arc(resolver.clone());
    queue::bench_install_registered([
        ARGUMENTS_ALLOCATION,
        DESTINATION_INDIRECT_ALLOCATION,
        DESTINATION_DIRECT_ALLOCATION,
        COUNT_ALLOCATION,
    ]);
    resolver
}

fn clear_session() {
    queue::bench_clear_registered();
    bindings::clear_resolver();
}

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

/// A list with the compute pipeline, threadgroup size and destination view the
/// admitted dispatch needs.
fn compute_list(list_id: u64, pipeline: u64, destination: u64) -> MetalList {
    let mut list = MetalList::new(list_id).expect("list");
    let producer = list.producer_mut();
    producer
        .set_compute_pipeline(pipeline)
        .expect("compute pipeline");
    producer
        .set_compute_threadgroup_size([1, 1, 1])
        .expect("threadgroup size");
    producer
        .set_compute_root_buffer_view(RootBufferView {
            slot: 0,
            allocation_id: destination,
            generation: 1,
            offset: 0,
            length: 4096,
        })
        .expect("destination view");
    list
}

fn plan(max: u32, counted: bool) -> IndirectPlan {
    IndirectPlan {
        layout: Some(IndirectLayout {
            kind: 10,
            stride: DISPATCH_RECORD_STRIDE,
            multi_argument: false,
        }),
        arguments: Some((ARGUMENTS, 4096)),
        offset: 0,
        max,
        count_present: counted,
        count: counted.then_some((COUNT, 4096, 0)),
    }
}

#[test]
#[ignore = "M4 Max Metal proof; run under .swarm/bin/gpu-lock with --ignored"]
fn a_type10_dispatch_record_writes_the_same_words_as_a_direct_dispatch() {
    let resolver = install_session();
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(error) => {
            eprintln!("c67ind skip: no Metal device ({error}); proof skipped");
            clear_session();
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

    // The guest's inputs: the argument record and the count word. The
    // argument page is the only producer of the dispatch shape.
    let arguments = PageBuffer::new(page_size, page_size);
    arguments.write_words(&GROUPS);
    let count = PageBuffer::new(page_size, page_size);
    count.write_words(&[1]);
    let indirect_destination = PageBuffer::new(page_size, page_size);
    let direct_destination = PageBuffer::new(page_size, page_size);

    // SAFETY: every page is page-aligned, a page multiple, and outlives every
    // submission below.
    let arguments_id = unsafe { transport.register_zerocopy(arguments.ptr, arguments.len) }
        .expect("argument page registers");
    let count_id = unsafe { transport.register_zerocopy(count.ptr, count.len) }
        .expect("count page registers");
    let indirect_id =
        unsafe { transport.register_zerocopy(indirect_destination.ptr, indirect_destination.len) }
            .expect("indirect destination registers");
    let direct_id =
        unsafe { transport.register_zerocopy(direct_destination.ptr, direct_destination.len) }
            .expect("direct destination registers");

    let pipeline = transport
        .compile_msl(KERNEL_MSL, "c67_write_words")
        .expect("synthetic kernel compiles");

    let allocations = HashMap::from([
        ((ARGUMENTS_ALLOCATION, 1u32), arguments_id),
        ((COUNT_ALLOCATION, 1u32), count_id),
        ((DESTINATION_INDIRECT_ALLOCATION, 1u32), indirect_id),
        ((DESTINATION_DIRECT_ALLOCATION, 1u32), direct_id),
    ]);

    // 1. The admitted `(10, 12)` plan through the production record core.
    let mut indirect_list = compute_list(0xC6701, pipeline.0, DESTINATION_INDIRECT_ALLOCATION);
    record_execute_indirect(
        &mut indirect_list,
        &*resolver,
        &plan(1, false),
        RecordSite::HEADLESS,
        false,
    )
    .expect("a 12-byte type-10 record is a dispatch record");
    let mut indirect = indirect_list.producer_mut().flush().expect("flush");
    ensure_sequence(&mut indirect).expect("sequence");
    let dispatch = indirect
        .commands
        .iter()
        .find_map(|command| match command {
            CommandV3::ExecuteIndirectDispatch(dispatch) => Some(dispatch),
            _ => None,
        })
        .expect("the admitted plan recorded an indirect dispatch");
    assert_eq!(dispatch.arguments.allocation_id, ARGUMENTS_ALLOCATION);
    assert_eq!(dispatch.arguments.max_count, 1);
    assert_eq!(dispatch.threads_per_group, [1, 1, 1]);
    let reply = transport
        .submit_v3(&indirect, &allocations)
        .expect("the admitted indirect dispatch executes");
    assert_eq!(reply.status, ReplyStatus::Ok);

    // 2. The equivalent direct dispatch, through the same kernel and view.
    let mut direct_list = compute_list(0xC6702, pipeline.0, DESTINATION_DIRECT_ALLOCATION);
    direct_list
        .producer_mut()
        .dispatch(GROUPS[0], GROUPS[1], GROUPS[2])
        .expect("direct dispatch");
    let mut direct = direct_list.producer_mut().flush().expect("flush");
    ensure_sequence(&mut direct).expect("sequence");
    let reply = transport
        .submit_v3(&direct, &allocations)
        .expect("the direct dispatch executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("the GPU completes");

    // 3. Exact words: the four group-counted threads and the zero tail.
    let expected: Vec<u32> = (0..GROUPS[0]).map(|tid| WORD_BASE + tid).collect();
    let indirect_words = indirect_destination.words(GROUPS[0] as usize + 1);
    let direct_words = direct_destination.words(GROUPS[0] as usize + 1);
    assert_eq!(
        indirect_words[..GROUPS[0] as usize],
        expected,
        "the indirect dispatch wrote the argument record's group counts"
    );
    assert_eq!(
        indirect_words[GROUPS[0] as usize], 0,
        "no thread past the record's group count runs"
    );
    assert_eq!(
        indirect_words, direct_words,
        "the indirect result is the direct result, word for word"
    );
    eprintln!(
        "c67ind verdict: case=type10-dispatch record={GROUPS:?} stride=12 \
         expected={expected:?} observed={:?} direct={direct_words:?} matches=1",
        &indirect_words[..GROUPS[0] as usize]
    );

    // 4. The count-buffer form records the same dispatch; the host refuses it
    //    by name (no Metal legacy selector has a count operand) and writes
    //    nothing, so a stored count is never mis-run as a guessed grid.
    indirect_destination.write_words(&[0, 0, 0, 0, 0]);
    let mut counted_list = compute_list(0xC6703, pipeline.0, DESTINATION_INDIRECT_ALLOCATION);
    record_execute_indirect(
        &mut counted_list,
        &*resolver,
        &plan(1, true),
        RecordSite::HEADLESS,
        false,
    )
    .expect("a counted 12-byte type-10 record is a dispatch record");
    let mut counted = counted_list.producer_mut().flush().expect("flush");
    ensure_sequence(&mut counted).expect("sequence");
    let error = transport
        .submit_v3(&counted, &allocations)
        .expect_err("the host names the unsupported count-buffer form");
    let message = error.to_string();
    assert!(
        message.contains("count-buffer") || message.contains("count buffer"),
        "the refusal names the count-buffer form: {message}"
    );
    transport.wait_for_gpu().expect("the queue drains");
    assert_eq!(
        indirect_destination.words(5),
        [0, 0, 0, 0, 0],
        "a refused counted dispatch writes nothing"
    );
    eprintln!("c67ind verdict: case=count-buffer refused=1 wrote=0 reason={message}");

    clear_session();
}
