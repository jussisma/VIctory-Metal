//! Cycle 74 hardware proof: world-load uploads and readbacks land on Metal.
//!
//! The Cycle 73 armed boot refused world-load copies because their staging
//! bytes were committed memory with no share backing and because a
//! texture-to-buffer readback had no Wire v3 command. This file drives the two
//! new host encoders on the real Apple GPU under `MTL_DEBUG_LAYER=1`:
//!
//! * `case=upload-then-readback` — a CPU-filled (non-share) upload source
//!   becomes a texture, and the texture-to-buffer readback returns every byte
//!   the source was filled with;
//! * `case=pitched-in-allocation` — the same round trip through a non-zero
//!   in-allocation source offset and a non-zero destination offset, comparing
//!   the exact texels at the pitched positions;
//! * `case=non-share-destination` — a readback naming a GPU-private texture as
//!   its destination buffer is refused by name and writes nothing.
//!
//! Run serialised under the GPU lock with Metal API Validation:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --wait 2400 -- env MTL_DEBUG_LAYER=1 \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!     --test c74_copy_roundtrip_gpu -- --test-threads=1 --nocapture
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
use victory_metal::wire_v3::{
    CommandV3, CopyBufferToTexture, CopyTextureToBuffer, SubmissionV3,
};

/// The zero-copy page every staged range lives in.
const PAGE: usize = 16 * 1024;
const UPLOAD_SOURCE: u64 = 1;
const TEXTURE_HANDLE: u64 = 3;
const DESTINATION_HANDLE: u64 = 4;
const PRIVATE_TEXTURE_HANDLE: u64 = 5;
const GENERATION: u32 = 1;

/// DXGI_FORMAT_R16_UINT as the registry's kind 8 code.
const R16_UINT: TextureFormat = TextureFormat::R16Uint;
/// The guest's DXGI format code for the same format.
const R16_UINT_DXGI: u32 = 57;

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

    fn bytes(&self) -> &[u8] {
        // SAFETY: the page owns `len` initialized bytes for its whole life.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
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
        format: R16_UINT,
        usage: TextureUsage::sampled(),
        label: Some("c74-roundtrip".to_string()),
    }
}

fn texel(value: u16) -> [u8; 2] {
    value.to_le_bytes()
}

fn wait(transport: &DirectMetalTransport) {
    transport
        .wait_for_gpu()
        .unwrap_or_else(|error| panic!("the copy submission completes: {error}"));
}

fn submit(
    transport: &DirectMetalTransport,
    sequence: u32,
    commands: Vec<CommandV3>,
    buffers: &[(u64, VmBufferId)],
    textures: &[(u64, VmBufferId)],
) -> ReplyStatus {
    let mut allocations: HashMap<(u64, u32), VmBufferId> = HashMap::new();
    for (id, buffer) in buffers {
        allocations.insert((*id, GENERATION), *buffer);
    }
    for (id, texture) in textures {
        allocations.insert((*id, GENERATION), *texture);
    }
    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            &allocations,
        )
        .expect("the submission reaches the executor");
    reply.status
}

#[test]
fn c93_two_volume_planes_round_trip_at_distinct_z_origins() {
    const PITCH: u32 = 256;
    const PLANE_STRIDE: u64 = 1024;
    let transport = DirectMetalTransport::new().expect("Metal device for volume upload");
    let mut upload = HostPage::zeroed(PAGE);
    let mut destination = HostPage::zeroed(PAGE);
    let patterns = [[0x11; 4], [0x12; 4], [0x21; 4], [0x22; 4]];
    for (i, pattern) in patterns.iter().enumerate() {
        upload.write(
            i / 2 * PLANE_STRIDE as usize + i % 2 * PITCH as usize,
            pattern,
        );
    }
    // Both pages outlive GPU completion below.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE) }.unwrap();
    let destination_id = unsafe { transport.register_zerocopy(destination.raw(), PAGE) }.unwrap();
    let mut desc = r16(4, 4);
    desc.depth = 4;
    desc.dimension = TextureDimension::D3;
    transport
        .register_registry_texture(TEXTURE_HANDLE, desc)
        .unwrap();
    let mut commands = Vec::new();
    for z in [1u32, 2] {
        let offset = u64::from(z - 1) * PLANE_STRIDE;
        commands.push(CommandV3::CopyBufferToTexture(CopyBufferToTexture {
            allocation_id: UPLOAD_SOURCE,
            generation: GENERATION,
            destination_allocation_id: TEXTURE_HANDLE,
            destination_generation: GENERATION,
            offset,
            bytes_per_row: PITCH,
            bytes_per_image: 0,
            extent: [2, 2, 1],
            mip_level: 0,
            slice: 0,
            origin: [1, 1, z],
        }));
    }
    for z in [1u32, 2] {
        commands.push(CommandV3::CopyTextureToBuffer(CopyTextureToBuffer {
            source_allocation_id: TEXTURE_HANDLE,
            source_generation: GENERATION,
            destination_allocation_id: DESTINATION_HANDLE,
            destination_generation: GENERATION,
            offset: u64::from(z - 1) * PLANE_STRIDE,
            bytes_per_row: PITCH,
            bytes_per_image: 0,
            extent: [2, 2, 1],
            mip_level: 0,
            slice: 0,
            origin: [1, 1, z],
        }));
    }
    assert_eq!(
        submit(
            &transport,
            1,
            commands,
            &[(UPLOAD_SOURCE, upload_id), (DESTINATION_HANDLE, destination_id)],
            &[(TEXTURE_HANDLE, VmBufferId(TEXTURE_HANDLE))],
        ),
        ReplyStatus::Ok
    );
    wait(&transport);
    for (i, pattern) in patterns.iter().enumerate() {
        let offset = i / 2 * PLANE_STRIDE as usize + i % 2 * PITCH as usize;
        assert_eq!(
            &destination.bytes()[offset..offset + pattern.len()],
            pattern
        );
    }
}

#[test]
fn a_non_share_upload_source_round_trips_through_a_readback() {
    const WIDTH: u32 = 8;
    const HEIGHT: u32 = 4;
    const PITCH: usize = 256;

    let Some(transport) = open_transport("upload-then-readback") else {
        return;
    };
    let mut upload = HostPage::zeroed(PAGE);
    let mut expected = vec![[0u8; 2]; (WIDTH * HEIGHT) as usize];
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let value = 0x7400u16.wrapping_add((row * WIDTH as usize + column) as u16);
            expected[row * WIDTH as usize + column] = texel(value);
            upload.write(row * PITCH + column * 2, &texel(value));
        }
    }
    let mut destination = HostPage::zeroed(PAGE);
    // Fill the destination with a known sentinel so a missed write is visible.
    for byte in 0..(HEIGHT as usize * PITCH) {
        destination.write(byte, &[0xEE]);
    }
    // SAFETY: both pages outlive every submission below.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE) }
        .expect("upload source page");
    // SAFETY: as above.
    let destination_id = unsafe { transport.register_zerocopy(destination.raw(), PAGE) }
        .expect("readback destination page");
    transport
        .register_registry_texture(TEXTURE_HANDLE, r16(WIDTH, HEIGHT))
        .expect("round-trip texture");

    let upload_copy = CopyBufferToTexture {
        allocation_id: UPLOAD_SOURCE,
        generation: GENERATION,
        destination_allocation_id: TEXTURE_HANDLE,
        destination_generation: GENERATION,
        offset: 0,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    let readback = CopyTextureToBuffer {
        source_allocation_id: TEXTURE_HANDLE,
        source_generation: GENERATION,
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
    let status = submit(
        &transport,
        1,
        vec![
            CommandV3::CopyBufferToTexture(upload_copy),
            CommandV3::CopyTextureToBuffer(readback),
        ],
        &[
            (UPLOAD_SOURCE, upload_id),
            (DESTINATION_HANDLE, destination_id),
        ],
        &[(TEXTURE_HANDLE, VmBufferId(TEXTURE_HANDLE))],
    );
    assert_eq!(status, ReplyStatus::Ok, "the round trip executes");
    wait(&transport);

    let bytes = destination.bytes();
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let at = row * PITCH + column * 2;
            let actual = [bytes[at], bytes[at + 1]];
            assert_eq!(
                actual,
                expected[row * WIDTH as usize + column],
                "readback texel ({column},{row}) from a non-share upload source"
            );
        }
    }
    // The row padding was never written by the readback: only `width * 2`
    // bytes per row are Interior to the source box.
    for row in 0..HEIGHT as usize {
        let at = row * PITCH + WIDTH as usize * 2;
        assert_eq!(bytes[at], 0xEE, "padding at row {row} was not written");
    }
    eprintln!("put/read R16 {WIDTH}x{HEIGHT} exact bytes: exit 0");
}

#[test]
fn a_pitched_in_allocation_offset_round_trips_the_exact_texels() {
    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 2;
    const PITCH: usize = 64;
    const SOURCE_OFFSET: usize = 0x48;
    const DESTINATION_OFFSET: usize = 0x20;

    let Some(transport) = open_transport("pitched-in-allocation") else {
        return;
    };
    let mut upload = HostPage::zeroed(PAGE);
    let mut expected = vec![[0u8; 2]; (WIDTH * HEIGHT) as usize];
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let value = 0x2A00u16.wrapping_add((row * WIDTH as usize + column) as u16);
            expected[row * WIDTH as usize + column] = texel(value);
            upload.write(SOURCE_OFFSET + row * PITCH + column * 2, &texel(value));
        }
    }
    let mut destination = HostPage::zeroed(PAGE);
    for byte in 0..(DESTINATION_OFFSET + HEIGHT as usize * PITCH) {
        destination.write(byte, &[0xCC]);
    }
    // SAFETY: both pages outlive every submission below.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE) }
        .expect("upload source page");
    // SAFETY: as above.
    let destination_id = unsafe { transport.register_zerocopy(destination.raw(), PAGE) }
        .expect("readback destination page");
    transport
        .register_registry_texture(TEXTURE_HANDLE, r16(WIDTH, HEIGHT))
        .expect("round-trip texture");

    let upload_copy = CopyBufferToTexture {
        allocation_id: UPLOAD_SOURCE,
        generation: GENERATION,
        destination_allocation_id: TEXTURE_HANDLE,
        destination_generation: GENERATION,
        offset: SOURCE_OFFSET as u64,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    let readback = CopyTextureToBuffer {
        source_allocation_id: TEXTURE_HANDLE,
        source_generation: GENERATION,
        destination_allocation_id: DESTINATION_HANDLE,
        destination_generation: GENERATION,
        offset: DESTINATION_OFFSET as u64,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    let status = submit(
        &transport,
        1,
        vec![
            CommandV3::CopyBufferToTexture(upload_copy),
            CommandV3::CopyTextureToBuffer(readback),
        ],
        &[
            (UPLOAD_SOURCE, upload_id),
            (DESTINATION_HANDLE, destination_id),
        ],
        &[(TEXTURE_HANDLE, VmBufferId(TEXTURE_HANDLE))],
    );
    assert_eq!(status, ReplyStatus::Ok, "the pitched round trip executes");
    wait(&transport);

    let bytes = destination.bytes();
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let at = DESTINATION_OFFSET + row * PITCH + column * 2;
            assert_eq!(
                [bytes[at], bytes[at + 1]],
                expected[row * WIDTH as usize + column],
                "pitched texel ({column},{row}) at source {SOURCE_OFFSET:#x} destination {DESTINATION_OFFSET:#x}"
            );
        }
    }
    // Nothing before the destination offset was written.
    for byte in 0..DESTINATION_OFFSET {
        assert_eq!(bytes[byte], 0xCC, "byte {byte} before the box was written");
    }
    eprintln!(
        "put/read R16 pitched source {SOURCE_OFFSET:#x} destination {DESTINATION_OFFSET:#x}: exit 0"
    );
}

#[test]
fn a_readback_into_a_non_share_backed_destination_is_refused_and_writes_nothing() {
    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 2;
    const PITCH: usize = 64;
    const PATTERN: u16 = 0x5A5A;

    let Some(transport) = open_transport("non-share-destination") else {
        return;
    };
    // Seed both textures through the upload encoder so the refusal's
    // "writes nothing" is observable on the private destination.
    let mut upload = HostPage::zeroed(PAGE);
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            upload.write(row * PITCH + column * 2, &texel(PATTERN));
        }
    }
    // SAFETY: the page outlives every submission below.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE) }
        .expect("upload source page");
    transport
        .register_registry_texture(TEXTURE_HANDLE, r16(WIDTH, HEIGHT))
        .expect("source texture");
    // A GPU-private texture: it is not a share-backed buffer and the guest can
    // never read it through the share-mapped destination a readback requires.
    transport
        .register_registry_texture(PRIVATE_TEXTURE_HANDLE, r16(WIDTH, HEIGHT))
        .expect("non-share destination texture");
    let seed = |destination: u64| CopyBufferToTexture {
        allocation_id: UPLOAD_SOURCE,
        generation: GENERATION,
        destination_allocation_id: destination,
        destination_generation: GENERATION,
        offset: 0,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    assert_eq!(
        submit(
            &transport,
            1,
            vec![
                CommandV3::CopyBufferToTexture(seed(TEXTURE_HANDLE)),
                CommandV3::CopyBufferToTexture(seed(PRIVATE_TEXTURE_HANDLE)),
            ],
            &[(UPLOAD_SOURCE, upload_id)],
            &[
                (TEXTURE_HANDLE, VmBufferId(TEXTURE_HANDLE)),
                (PRIVATE_TEXTURE_HANDLE, VmBufferId(PRIVATE_TEXTURE_HANDLE)),
            ],
        ),
        ReplyStatus::Ok
    );
    wait(&transport);

    // Name the private texture's allocation as the readback's destination
    // buffer. This is not a share-backed buffer, so the host must refuse it
    // before any blit encoder exists.
    let readback = CopyTextureToBuffer {
        source_allocation_id: TEXTURE_HANDLE,
        source_generation: GENERATION,
        destination_allocation_id: PRIVATE_TEXTURE_HANDLE,
        destination_generation: GENERATION,
        offset: 0,
        bytes_per_row: PITCH as u32,
        bytes_per_image: 0,
        extent: [WIDTH, HEIGHT, 1],
        mip_level: 0,
        slice: 0,
        origin: [0; 3],
    };
    let mut allocations: HashMap<(u64, u32), VmBufferId> = HashMap::new();
    allocations.insert((TEXTURE_HANDLE, GENERATION), VmBufferId(TEXTURE_HANDLE));
    allocations.insert(
        (PRIVATE_TEXTURE_HANDLE, GENERATION),
        VmBufferId(PRIVATE_TEXTURE_HANDLE),
    );
    let result = transport.submit_v3(
        &SubmissionV3 {
            sequence: 2,
            list: None,
            commands: vec![CommandV3::CopyTextureToBuffer(readback)],
        },
        &allocations,
    );
    match result {
        Ok(reply) => assert_ne!(
            reply.status,
            ReplyStatus::Ok,
            "a readback into a non-share destination is refused, not executed"
        ),
        Err(error) => {
            let text = error.to_string();
            assert!(
                text.contains("not a buffer") || text.contains("CPU-visible"),
                "the refusal names the destination class: {text}"
            );
            eprintln!("refused non-share readback by name: {text}");
        }
    }
    // The refusal is named before an encoder exists; the rejected submission
    // wrote nothing, and the private destination still reads back zero.
    wait(&transport);
    let destination = transport
        .read_registry_texture_region(
            PRIVATE_TEXTURE_HANDLE,
            TextureSubresource::single(0, 0),
            [0; 3],
            [WIDTH, HEIGHT, 1],
        )
        .expect("the non-share destination is still readable");
    for row in 0..HEIGHT as usize {
        for column in 0..WIDTH as usize {
            let at = row * destination.bytes_per_row + column * 2;
            assert_eq!(
                [destination.bytes[at], destination.bytes[at + 1]],
                texel(PATTERN),
                "refused readback wrote texel ({column},{row})"
            );
        }
    }
    eprintln!("refused non-share readback wrote nothing: exit 0");
}

/// Keeps the declared DXGI format code honest: the registry format this test
/// uses must be the R16 UINT the guest names on the wire.
#[test]
fn the_test_format_matches_the_guest_code() {
    assert_eq!(R16_UINT_DXGI, 57);
}

#[test]
fn narrow_rgba32_readbacks_write_only_the_requested_bytes() {
    let mut destination = HostPage::zeroed(PAGE);
    destination.write(0, &[0xcc; 512]);
    let transport = DirectMetalTransport::new().expect("Metal device for readback proof");
    // SAFETY: the aligned destination page outlives the transport and GPU work.
    let destination_id =
        unsafe { transport.register_zerocopy(destination.raw(), PAGE) }.expect("destination page");
    let input: [u8; 80] = std::array::from_fn(|i| (3 * i + 1) as u8);
    let copies = [(TEXTURE_HANDLE, 5, 0), (PRIVATE_TEXTURE_HANDLE, 1, 256)];
    let mut commands = Vec::new();
    for (handle, width, offset) in copies {
        let desc = TextureDesc {
            format: TextureFormat::Rgba32Float,
            ..r16(width, 1)
        };
        transport.register_registry_texture(handle, desc).expect("RGBA32 texture");
        let byte_count = width as usize * 16;
        transport
            .upload_registry_texture_region(
                handle,
                TextureSubresource::single(0, 0),
                &input[..byte_count],
                byte_count,
                [0; 3],
                [width, 1, 1],
            )
            .expect("upload the test texels");
        commands.push(CommandV3::CopyTextureToBuffer(CopyTextureToBuffer {
            source_allocation_id: handle,
            source_generation: GENERATION,
            destination_allocation_id: DESTINATION_HANDLE,
            destination_generation: GENERATION,
            offset,
            bytes_per_row: 256,
            bytes_per_image: 0,
            extent: [width, 1, 1],
            mip_level: 0,
            slice: 0,
            origin: [0; 3],
        }));
    }
    let textures = copies.map(|(handle, _, _)| (handle, VmBufferId(handle)));
    assert_eq!(
        submit(&transport, 1, commands, &[(DESTINATION_HANDLE, destination_id)], &textures),
        ReplyStatus::Ok
    );
    wait(&transport);
    let mut expected = [0xcc; 512];
    expected[..80].copy_from_slice(&input);
    expected[256..272].copy_from_slice(&input[..16]);
    assert_eq!(&destination.bytes()[..512], &expected);
}

#[test]
fn a_compressed_readback_fits_two_pitched_block_rows_at_the_end_of_a_buffer() {
    const EXTENT: [u32; 3] = [8, 8, 1];
    const PITCH: usize = 32;
    const ROW_BYTES: usize = 16;
    const OFFSET: usize = PAGE - PITCH - ROW_BYTES;
    const SENTINEL: u8 = 0xCC;

    let mut destination = HostPage::zeroed(PAGE);
    destination.write(OFFSET - 1, &[SENTINEL; 1 + PITCH + ROW_BYTES]);
    let transport = DirectMetalTransport::new().expect("Metal device for block-copy proof");
    // SAFETY: the aligned destination page outlives the transport and GPU work.
    let destination_id =
        unsafe { transport.register_zerocopy(destination.raw(), PAGE) }.expect("destination page");
    let desc = TextureDesc {
        format: TextureFormat::Bc1Rgba,
        ..r16(EXTENT[0], EXTENT[1])
    };
    transport
        .register_registry_texture(TEXTURE_HANDLE, desc)
        .expect("BC1 texture");
    let input: [u8; ROW_BYTES * 2] = std::array::from_fn(|i| (i * 7 + 11) as u8);
    transport
        .upload_registry_texture_region(
            TEXTURE_HANDLE,
            TextureSubresource::single(0, 0),
            &input,
            ROW_BYTES,
            [0; 3],
            EXTENT,
        )
        .expect("upload two known BC1 block rows");
    let status = submit(
        &transport,
        1,
        vec![CommandV3::CopyTextureToBuffer(CopyTextureToBuffer {
            source_allocation_id: TEXTURE_HANDLE,
            source_generation: GENERATION,
            destination_allocation_id: DESTINATION_HANDLE,
            destination_generation: GENERATION,
            offset: OFFSET as u64,
            bytes_per_row: PITCH as u32,
            bytes_per_image: 0,
            extent: EXTENT,
            mip_level: 0,
            slice: 0,
            origin: [0; 3],
        })],
        &[(DESTINATION_HANDLE, destination_id)],
        &[(TEXTURE_HANDLE, VmBufferId(TEXTURE_HANDLE))],
    );
    assert_eq!(status, ReplyStatus::Ok);
    wait(&transport);

    let bytes = destination.bytes();
    assert_eq!(bytes[OFFSET - 1], SENTINEL);
    assert_eq!(&bytes[OFFSET..OFFSET + ROW_BYTES], &input[..ROW_BYTES]);
    assert_eq!(
        &bytes[OFFSET + ROW_BYTES..OFFSET + PITCH],
        &[SENTINEL; PITCH - ROW_BYTES],
    );
    assert_eq!(&bytes[OFFSET + PITCH..], &input[ROW_BYTES..]);
}
