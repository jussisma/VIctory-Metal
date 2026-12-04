//! Cycle 84 (ADR-084): a translated **mesh** stage reads a title virtual
//! address through the live `MEMORY_SPACE` (space 2) page table on the Apple
//! GPU, fetches the exact bytes, renders, and records no GPU fault.
//!
//! Live boots `c83-late1`/`c84-probe1` showed every `MEMORY_SPACE` request as
//! `no_map` (`ranges == 0`, `bindings == 0`): the live daemon dropped the
//! guest's title-memory map, so a mesh library dereferencing a title VA through
//! space 2 read the zero fallback. This proof drives the mesh path end to end
//! with this repository's own `victory_shader::emit` lowering and Apple's
//! Metal Shader Converter.
//!
//! # The console program
//!
//! A one-wave triangle mesh program: lane `n` exports vertex
//! `(n & 1 ? 3 : -1, n & 2 ? 3 : -1, 0.5, w)` and every lane primitive
//! `(0, 1, 2)`. `w` is a `global_load_dword` at the 64-bit title address held
//! in `USER_DATA_SPACE` `b0` (`s[8:9]`: mesh user data follows the eight
//! system SGPRs). With the guest page holding `1.0f`
//! the triangle covers the target; with `w == 0` (the zero fallback a missing
//! table returns) every vertex is clipped and nothing is drawn. The pixel
//! stage writes constant white.
//!
//! # What is asserted
//!
//! * mapped VA: every pixel is exactly `[255, 255, 255, 255]`;
//! * a VA outside the map (same pipeline, same submission shape) draws
//!   nothing: the result depends on the mapped bytes, not on the program;
//! * `memory_space` telemetry: one map application, no misses, the table was
//!   bound for the mesh flush, and no flush was a `no_map` request;
//! * no command buffer failed (`async_submit_stats().failed` unchanged).
//!
//! Run serialised, with the debug layer:
//!
//! ```text
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked --profile diag -p victory-metal --target aarch64-apple-darwin \
//!   --test c84_memory_space_mesh_gpu -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! The caller holds the GPU lock (this file does not take it itself). When the
//! IRConverter worker or library is absent the test prints `SKIPPED` and
//! returns, never inventing a result. Clean-room: synthetic console words and a
//! synthetic page; no title binary, asset, name or shader byte.

#![cfg(target_os = "macos")]

#[path = "support/title_memory_mesh.rs"]
mod title_memory_mesh;

use title_memory_mesh::{EDGE, GUEST_ADDRESS, PAGE_BYTES, mesh_fixture, mesh_pass, mesh_target};
use victory_metal::MetalTransport;
use victory_metal::ipc_host::BatchExecutor;
use victory_metal::macos::memory_space_bind;
use victory_metal::macos::title_memory::TitleRange;
use victory_metal::wire::ReplyStatus;

#[test]
fn translated_mesh_stage_reads_a_title_va_through_the_live_memory_space_table() {
    let transport = match mesh_fixture() {
        Ok(transport) => transport,
        Err(reason) => {
            eprintln!("SKIPPED: {reason}; translated mesh MEMORY_SPACE proof not run");
            return;
        }
    };
    let (target, allocations) = mesh_target(&transport);
    // The guest page: 1.0f at offset 0, mapped at GUEST_ADDRESS.
    let mut guest_page = HostPage::new(PAGE_BYTES);
    guest_page.write(0, &1.0f32.to_le_bytes());
    // SAFETY: the page is 16 KiB aligned and outlives every submission.
    let guest_id = unsafe { transport.register_zerocopy(guest_page.raw(), PAGE_BYTES) }
        .expect("guest allocation registers");

    let before = memory_space_bind::telemetry();
    let failed_before = transport.async_submit_stats().failed;
    BatchExecutor::set_title_memory_map(
        &transport,
        1,
        &[TitleRange {
            guest_address: GUEST_ADDRESS,
            buffer: guest_id,
            byte_offset: 0,
            length: PAGE_BYTES as u64,
        }],
    )
    .expect("map installs");

    // 1. The mapped address: the mesh stage fetches 1.0f, the triangle covers
    //    the target and every pixel is white.
    let (reply, stats) = transport
        .submit_v3_with_stats(&mesh_pass(1, GUEST_ADDRESS), &allocations)
        .expect("the mapped mesh pass executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    assert_eq!(stats.render_encoders, 1);
    transport.wait_for_gpu().expect("GPU completion");
    let mapped = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    assert_eq!(mapped.len(), (EDGE * EDGE) as usize);
    for (index, pixel) in mapped.iter().enumerate() {
        assert_eq!(
            *pixel,
            [255, 255, 255, 255],
            "pixel {index}: the mesh stage read w = 1.0f from the mapped title page"
        );
    }
    let after_mapped = memory_space_bind::telemetry();

    // 2. The same pass at an address the map does not name: the table's miss
    //    path yields w = 0, every vertex is clipped, the target stays black.
    let (reply, _) = transport
        .submit_v3_with_stats(&mesh_pass(2, UNMAPPED_ADDRESS), &allocations)
        .expect("the unmapped mesh pass executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    transport.wait_for_gpu().expect("GPU completion");
    let unmapped = transport
        .read_render_target_rgba8(&target)
        .expect("colour readback");
    for (index, pixel) in unmapped.iter().enumerate() {
        assert_eq!(
            *pixel,
            [0, 0, 0, 255],
            "pixel {index}: an unmapped title VA reads zero, so nothing is drawn"
        );
    }

    let after = memory_space_bind::telemetry();
    assert_eq!(after.updates, before.updates + 1, "one map application");
    assert_eq!(after.ranges, 1, "one range installed");
    assert_eq!(after.pages, 1, "one 64 KiB page mapped");
    assert_eq!(after.misses, before.misses, "no flush missed the table");
    assert_eq!(
        after.no_map, before.no_map,
        "no MEMORY_SPACE request lacked a map"
    );
    assert!(
        after_mapped.bindings > before.bindings,
        "the mesh flush bound the live table"
    );
    assert!(
        after.bindings >= before.bindings + 2,
        "both passes bound it"
    );
    assert_eq!(
        transport.async_submit_stats().failed,
        failed_before,
        "no command buffer failed (no GPU page fault)"
    );

    transport
        .unregister_buffer(guest_id)
        .expect("unregister guest page");
    eprintln!(
        "C84 mesh MEMORY_SPACE proof: {} white pixels mapped, 0 unmapped; updates={} \
         bindings={} misses={} no_map={}",
        mapped.len(),
        after.updates - before.updates,
        after.bindings - before.bindings,
        after.misses - before.misses,
        after.no_map - before.no_map,
    );
}

const UNMAPPED_ADDRESS: u64 = 0x1_5670_0000;

use std::ffi::c_void;
use std::ptr::null_mut;

// ----- host pages -----------------------------------------------------------

pub struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    pub fn new(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes one aligned, writable allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    pub fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset + bytes.len() <= self.len,
            "host page write out of bounds"
        );
        // SAFETY: the range is in bounds and `self.ptr` is live.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.ptr.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
    }

    pub fn raw(&self) -> *mut u8 {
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
