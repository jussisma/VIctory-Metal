//! Cycle 73C hardware proof: a `CopyTextureRegion` upload footprint lands its
//! exact pixels, including the unaligned first row and the sub-box the guest
//! planner now names.
//!
//! The live boot dropped seven uploads because their staging buffers named
//! committed title memory, and eight texture-to-buffer readbacks because Wire
//! v3 has no such command. This file is the positive half of that record: when
//! the staging bytes *are* resolvable, the pitched copy must write the exact
//! texels of the guest's `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` — no row swap,
//! no origin shift, no pitch truncation. It runs on the real Apple GPU under
//! `MTL_DEBUG_LAYER=1`:
//!
//! * `case=r16-padded-pitch-sub-box` — a 4x2 `R16_UINT` box at destination
//!   `(1,1)` comes from a 256-byte-pitch footprint whose first row starts two
//!   bytes into a word (`0x402`). Every texel is compared byte for byte.
//! * `case=r16-in-allocation-offset` — the same bytes at an in-allocation
//!   offset the guest planner computes (a page window plus `0x40`), proving the
//!   wire offset is honoured exactly rather than treated as a resource offset.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --wait 2400 -- env MTL_DEBUG_LAYER=1 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c73c_copy_footprint_gpu -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: every texture, pattern and dimension is constructed here; no
//! guest byte, name or path is used.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::registry::{
    TextureDesc, TextureDimension, TextureFormat, TextureSubresource, TextureUsage,
};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{CommandV3, CopyBufferToTexture, SubmissionV3};

/// The staging page the zero-copy source lives in.
const PAGE: usize = 16 * 1024;
const SOURCE_ALLOCATION: u64 = 1;
const BACKGROUND_ALLOCATION: u64 = 3;
const DESTINATION_HANDLE: u64 = 2;
const GENERATION: u32 = 1;

/// A page-aligned zero-copy host page.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn zeroed(len: usize) -> Self {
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
        // SAFETY: `offset + bytes.len() <= self.len` and `self.ptr` is live.
        unsafe {
            let destination = self.ptr.cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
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

fn open_transport(case: &str) -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(error) => {
            eprintln!("PARTIAL {case}: no Metal device available ({error}); proof skipped");
            None
        }
    }
}

fn r16(width: u32, height: u32) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::R16Uint,
        usage: TextureUsage::sampled(),
        label: Some("c73c-footprint".to_string()),
    }
}

/// One `R16_UINT` texel as little-endian bytes.
fn texel(value: u16) -> [u8; 2] {
    value.to_le_bytes()
}

fn wait(transport: &DirectMetalTransport) {
    transport
        .wait_for_gpu()
        .unwrap_or_else(|error| panic!("the upload submission completes: {error}"));
}

fn submit(
    transport: &DirectMetalTransport,
    sequence: u32,
    copy: CopyBufferToTexture,
    source: VmBufferId,
) -> ReplyStatus {
    let allocations = HashMap::from([
        ((SOURCE_ALLOCATION, GENERATION), source),
        ((DESTINATION_HANDLE, GENERATION), VmBufferId(DESTINATION_HANDLE)),
    ]);
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence,
                list: None,
                commands: vec![CommandV3::CopyBufferToTexture(copy)],
            },
            &allocations,
        )
        .expect("a legal pitched upload executes");
    reply.status
}

fn read(
    transport: &DirectMetalTransport,
    width: u32,
    height: u32,
) -> victory_metal::macos::registry::TextureRegionBytes {
    transport
        .read_registry_texture_region(
            DESTINATION_HANDLE,
            TextureSubresource::single(0, 0),
            [0; 3],
            [width, height, 1],
        )
        .expect("exact destination readback")
}

#[test]
fn r16_padded_pitch_sub_box_lands_every_texel() {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 4;
    const BOX_W: u32 = 4;
    const BOX_H: u32 = 2;
    const PITCH: usize = 256;
    /// Two bytes into a word, the measured placed-footprint row address.
    const OFFSET: usize = 0x402;
    const BACKGROUND: u16 = 0x1111;

    let Some(transport) = open_transport("r16-sub-box") else {
        return;
    };
    let mut page = HostPage::zeroed(PAGE);
    let mut expected = vec![[0u8; 2]; (BOX_W * BOX_H) as usize];
    for row in 0..BOX_H as usize {
        for column in 0..BOX_W as usize {
            let value = 0x9000u16
                .wrapping_add((row * BOX_W as usize + column) as u16)
                .wrapping_add(0x0100);
            expected[row * BOX_W as usize + column] = texel(value);
            page.write(OFFSET + row * PITCH + column * 2, &texel(value));
        }
    }
    // SAFETY: the page outlives every submission below.
    let source = unsafe { transport.register_zerocopy(page.raw(), PAGE) }.expect("source page");
    transport
        .register_registry_texture(DESTINATION_HANDLE, r16(WIDTH, HEIGHT))
        .expect("destination texture");

    // Background: a full-level copy so every texel outside the box has a
    // known value.
    let mut background_page = HostPage::zeroed(PAGE);
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            background_page.write(row * PITCH + column * 2, &texel(BACKGROUND));
        }
    }
    // SAFETY: the page outlives every submission below.
    let background = unsafe { transport.register_zerocopy(background_page.raw(), PAGE) }
        .expect("background page");
    let background_copy = CopyBufferToTexture {
        allocation_id: BACKGROUND_ALLOCATION,
        generation: GENERATION,
        destination_allocation_id: DESTINATION_HANDLE,
        destination_generation: GENERATION,
        offset: 0,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    let allocations = HashMap::from([
        ((BACKGROUND_ALLOCATION, GENERATION), background),
        ((DESTINATION_HANDLE, GENERATION), VmBufferId(DESTINATION_HANDLE)),
    ]);
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![CommandV3::CopyBufferToTexture(background_copy)],
            },
            &allocations,
        )
        .expect("background upload executes");
    assert_eq!(reply.status, ReplyStatus::Ok);
    wait(&transport);

    let copy = CopyBufferToTexture {
        allocation_id: SOURCE_ALLOCATION,
        generation: GENERATION,
        destination_allocation_id: DESTINATION_HANDLE,
        destination_generation: GENERATION,
        offset: OFFSET as u64,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [BOX_W, BOX_H, 1],
        mip_level: 0,
        slice: 0,
        origin: [1, 1, 0],
    };
    assert_eq!(submit(&transport, 2, copy, source), ReplyStatus::Ok);
    wait(&transport);

    let read = read(&transport, WIDTH, HEIGHT);
    assert_eq!(read.bytes.len(), read.bytes_per_row * HEIGHT as usize);
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let at = y * read.bytes_per_row + x * 2;
            let actual = [read.bytes[at], read.bytes[at + 1]];
            let inside = (1..1 + BOX_W as usize).contains(&x)
                && (1..1 + BOX_H as usize).contains(&y);
            let expected = if inside {
                expected[(y - 1) * BOX_W as usize + (x - 1)]
            } else {
                texel(BACKGROUND)
            };
            assert_eq!(
                actual, expected,
                "texel ({x},{y}) from a {PITCH}-byte pitch at offset {OFFSET}"
            );
        }
    }
    eprintln!(
        "put r16 sub-box ({BOX_W}x{BOX_H} at 1,1) from pitch {PITCH} offset {OFFSET}: exit 0"
    );
}

#[test]
fn r16_in_allocation_offset_is_honoured_exactly() {
    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 2;
    const PITCH: usize = 64;
    /// The planner's first row: the share page's 0x40 plus the footprint row.
    const OFFSET: usize = 0x40;

    let Some(transport) = open_transport("r16-in-allocation") else {
        return;
    };
    let mut page = HostPage::zeroed(PAGE);
    let mut expected = vec![[0u8; 2]; (WIDTH * HEIGHT) as usize];
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let value = 0x5100u16.wrapping_add((row * WIDTH as usize + column) as u16);
            expected[row * WIDTH as usize + column] = texel(value);
            page.write(OFFSET + row * PITCH + column * 2, &texel(value));
        }
    }
    // SAFETY: the page outlives every submission below.
    let source = unsafe { transport.register_zerocopy(page.raw(), PAGE) }.expect("source page");
    transport
        .register_registry_texture(DESTINATION_HANDLE, r16(WIDTH, HEIGHT))
        .expect("destination texture");

    let copy = CopyBufferToTexture {
        allocation_id: SOURCE_ALLOCATION,
        generation: GENERATION,
        destination_allocation_id: DESTINATION_HANDLE,
        destination_generation: GENERATION,
        offset: OFFSET as u64,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    assert_eq!(submit(&transport, 1, copy, source), ReplyStatus::Ok);
    wait(&transport);

    let read = read(&transport, WIDTH, HEIGHT);
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let at = row * read.bytes_per_row + column * 2;
            assert_eq!(
                [read.bytes[at], read.bytes[at + 1]],
                expected[row * WIDTH as usize + column],
                "in-allocation texel ({column},{row}) at {OFFSET}"
            );
        }
    }
    eprintln!("put r16 in-allocation offset {OFFSET}: exit 0");
}
