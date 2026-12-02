//! Cycle 71: the identity words one bound descriptor heap puts on the wire.
//!
//! The host builds the whole-heap argument buffer by reading the descriptor
//! bytes out of a kind-2 share allocation. That only works when the guest
//! sends the allocation id and the exact in-allocation byte offset; when the
//! share resolver cannot prove the descriptor memory the guest keeps a
//! *provisional* identity (`allocation_id = gpu_base`, generation 1, offset 0).
//!
//! The provisional id is a guest virtual address, not a kind-2 allocation id,
//! so it can never appear in the host's allocation map. The host names that
//! case `provisional_identity` instead of a lookup miss. These tests pin the
//! word-level contract so a later change cannot quietly turn one into the
//! other.
//!
//! Clean-room: synthetic addresses only. No guest binary, asset, path or
//! proprietary name.

use victory_gpu::native_metal::bindings::{GuestRange, PAGE, descriptor_heap_reference};

/// A guest address that is deliberately not page aligned: the resolver's
/// window starts at the containing page and the wire offset must add the
/// in-page byte back.
const GPU_BASE: u64 = 0x1_2345_6789;

/// A resolved share range: a small kind-2 id, generation 1, page offset 0x4000.
fn resolved_range() -> GuestRange {
    GuestRange {
        allocation_id: 17,
        generation: 1,
        byte_offset: 0x4000,
        size: PAGE,
    }
}

#[test]
fn a_resolved_range_uses_its_own_allocation_id_and_exact_offset() {
    let reference = descriptor_heap_reference(GPU_BASE, 16, 128, Some(resolved_range()));
    assert_eq!(reference.allocation_id, 17, "the kind-2 allocation id");
    assert_eq!(reference.generation, 1);
    assert_eq!(
        reference.offset,
        0x4000 + (GPU_BASE & (PAGE - 1)),
        "the page offset plus the guest address's in-page byte"
    );
    assert_eq!(reference.gpu_base, GPU_BASE, "the title's own handle base");
    assert_eq!(reference.stride, 16);
    assert_eq!(reference.count, 128);
    assert!(reference.active);
    // The two namespaces are distinct: a guest virtual address is not a share
    // allocation id, so the resolved form must never be the provisional one.
    assert_ne!(
        reference.allocation_id, reference.gpu_base,
        "a resolved heap names a share id, not its guest address"
    );
}

#[test]
fn an_unresolved_heap_keeps_the_provisional_identity() {
    let reference = descriptor_heap_reference(GPU_BASE, 32, 4096, None);
    assert_eq!(
        reference.allocation_id, GPU_BASE,
        "the provisional id is the guest address of descriptor 0"
    );
    assert_eq!(reference.generation, 1);
    assert_eq!(reference.offset, 0);
    assert_eq!(reference.gpu_base, GPU_BASE);
    assert_eq!(reference.stride, 32);
    assert_eq!(reference.count, 4096);
    assert!(reference.active);
}

#[test]
fn a_zero_identity_range_is_not_accepted_as_resolved() {
    for range in [
        GuestRange {
            allocation_id: 0,
            generation: 1,
            byte_offset: 0,
            size: PAGE,
        },
        GuestRange {
            allocation_id: 23,
            generation: 0,
            byte_offset: 0,
            size: PAGE,
        },
    ] {
        let reference = descriptor_heap_reference(GPU_BASE, 16, 2, Some(range));
        assert_eq!(
            reference.allocation_id, GPU_BASE,
            "a zero id or generation is a refusal, never a lookup key"
        );
        assert_eq!(reference.generation, 1);
        assert_eq!(reference.offset, 0);
    }
}
