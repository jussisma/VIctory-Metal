//! Cycle 73: the whole-heap snapshot's raw image descriptors.
//!
//! The snapshot's `unresolved` counter used to be one opaque number. These
//! tests pin the decision behind it for the class this cycle can prove: a raw
//! RDNA 2 image descriptor whose guest object exists but was never registered
//! resolves by registering that object's own description, while an address
//! with no object, zero memory or several disagreeing objects stays unresolved
//! with its own reason. Nothing is fabricated and no placeholder is created.
//!
//! Clean-room: synthetic addresses and descriptor words only. No guest binary,
//! asset, path or proprietary name.

use victory_gpu::native_metal::bindings::{
    DescriptorSlot, RawTextureObject, RawTextureResolution, raw_texture_resolution,
    rdna2_image_descriptor, rdna2_view_descriptor_slot,
};

/// The GFX10 image descriptor encoding the guest's own tests write: base in
/// 256-byte units, format in `word 1 [28:20]`, width/height split across words
/// 1 and 2, image type 9 in `word 3 [31:28]` and the mip count below it.
fn image_words(address: u64, format: u32, width: u32, height: u32, mips: u32) -> [u32; 8] {
    let (w, h) = (width.max(1) - 1, height.max(1) - 1);
    [
        (address >> 8) as u32,
        (((address >> 40) as u32) & 0xFF) | (format & 0x1FF) << 20 | (w & 3) << 30,
        (w >> 2) & 0xFFF | (h & 0x3FFF) << 14,
        (mips.saturating_sub(1) & 0xF) << 16 | 9 << 28,
        0,
        0,
        0,
        0,
    ]
}

fn object(address: u64) -> RawTextureObject {
    RawTextureObject {
        address,
        host_handle: address,
        dimension: 1,
        format: 28,
        usage: 0,
        sample_count: 1,
        width: 256,
        height: 128,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
    }
}

const TEXTURE: u64 = 0x2_1234_5600;

#[test]
fn a_raw_image_descriptor_decodes_its_identity_fields() {
    let words = image_words(TEXTURE, 28, 256, 128, 4);
    let image = rdna2_image_descriptor(&words).expect("an image descriptor decodes");
    assert_eq!(image.address, TEXTURE, "BASE_ADDRESS is in 256-byte units");
    assert_eq!(image.image_type, 9);
    assert_eq!(image.format, 28, "the console GFX10 format code");
    assert_eq!((image.width, image.height), (256, 128));
    assert_eq!(image.mip_levels, 4);
    // The existing classifier names the same address as a texture.
    match rdna2_view_descriptor_slot(&words) {
        DescriptorSlot::Texture(_, address) => assert_eq!(address, TEXTURE),
        other => panic!("expected a texture slot, got {other:?}"),
    }
}

#[test]
fn a_texture_created_and_later_bound_raw_is_already_registered() {
    let words = image_words(TEXTURE, 28, 256, 128, 1);
    let resolution = raw_texture_resolution(
        &words,
        |address| {
            assert_eq!(address, TEXTURE);
            true
        },
        |_| panic!("a registered address must not consult the object registry"),
    );
    assert_eq!(resolution, RawTextureResolution::Registered(TEXTURE));
}

#[test]
fn a_texture_created_in_a_placed_heap_resolves_by_its_own_registration() {
    let words = image_words(TEXTURE, 28, 256, 128, 1);
    let live = object(TEXTURE);
    let resolution = raw_texture_resolution(
        &words,
        |_| false,
        |address| {
            assert_eq!(address, TEXTURE);
            Ok(vec![live])
        },
    );
    assert_eq!(
        resolution,
        RawTextureResolution::NeedsRegistration(live),
        "an unregistered object is registered from its own description"
    );
    // The request is the object's description, never a guessed one.
    let RawTextureResolution::NeedsRegistration(request) = resolution else {
        unreachable!();
    };
    assert_eq!(request.usage, 0, "a sampled object keeps sampled usage");
    assert_eq!((request.width, request.height), (256, 128));
    assert_eq!((request.mip_levels, request.array_layers), (1, 1));
}

#[test]
fn identical_aliases_at_one_address_resolve_once() {
    let words = image_words(TEXTURE, 28, 256, 128, 1);
    let live = object(TEXTURE);
    let resolution = raw_texture_resolution(&words, |_| false, |_| Ok(vec![live, live, live]));
    assert_eq!(resolution, RawTextureResolution::NeedsRegistration(live));
}

#[test]
fn disagreeing_objects_at_one_address_are_refused_not_guessed() {
    let words = image_words(TEXTURE, 28, 256, 128, 1);
    let mut other = object(TEXTURE);
    other.format = 10; // a different kind-8 format code
    let resolution =
        raw_texture_resolution(&words, |_| false, |_| Ok(vec![object(TEXTURE), other]));
    assert_eq!(
        resolution,
        RawTextureResolution::Ambiguous {
            address: TEXTURE,
            candidates: 2,
        }
    );
    assert!(resolution.reason().contains("disagree"));
    assert!(!matches!(
        resolution,
        RawTextureResolution::Registered(_) | RawTextureResolution::NeedsRegistration(_)
    ));
}

#[test]
fn a_raw_image_without_a_live_object_stays_unresolved_with_its_reason() {
    let words = image_words(TEXTURE, 28, 256, 128, 1);
    let resolution = raw_texture_resolution(&words, |_| false, |_| Ok(Vec::new()));
    assert_eq!(
        resolution,
        RawTextureResolution::NoObject { address: TEXTURE }
    );
    assert!(resolution.reason().contains("no live guest texture object"));
    // A missing object must never look resolved.
    assert!(!matches!(
        resolution,
        RawTextureResolution::Registered(_) | RawTextureResolution::NeedsRegistration(_)
    ));
}

#[test]
fn an_unrepresentable_object_keeps_its_own_reason() {
    let words = image_words(TEXTURE, 28, 256, 128, 1);
    let resolution = raw_texture_resolution(
        &words,
        |_| false,
        |_| Err("texture registration: format has no host code"),
    );
    assert_eq!(
        resolution,
        RawTextureResolution::ObjectRefused("texture registration: format has no host code")
    );
    assert_eq!(
        resolution.reason(),
        "texture registration: format has no host code",
        "the object's own refusal is not replaced by a generic one"
    );
}

#[test]
fn a_raw_image_with_no_memory_is_refused() {
    let words = image_words(0, 28, 256, 128, 1);
    let resolution = raw_texture_resolution(
        &words,
        |_| panic!("zero address must not reach the registry"),
        |_| panic!("zero address must not consult objects"),
    );
    assert_eq!(resolution, RawTextureResolution::NoMemory);
}

#[test]
fn a_null_but_tagged_slot_is_not_an_image() {
    let tag = u32::from_le_bytes(*b"vVIE");
    // A null view record keeps its tag, index and generation; later words are
    // not descriptor bytes even when stale ones look like an image type.
    let words = [tag, 7, 1, 9 << 28, 0, 0, 0, 0];
    assert!(rdna2_image_descriptor(&words).is_none());
    assert_eq!(
        raw_texture_resolution(&words, |_| true, |_| Ok(Vec::new())),
        RawTextureResolution::NotAnImage
    );
}

#[test]
fn a_buffer_descriptor_with_zero_length_is_unresolvable() {
    let address: u64 = 0x2000_0000;
    let words = [
        address as u32,
        ((address >> 32) as u32 & 0xFFFF) | (16 << 16),
        0, // zero records: length zero
        0,
        0,
        0,
        0,
        0,
    ];
    assert_eq!(
        rdna2_view_descriptor_slot(&words),
        DescriptorSlot::Unresolvable("a raw RDNA 2 buffer descriptor is empty")
    );
    assert!(rdna2_image_descriptor(&words).is_none());
}
