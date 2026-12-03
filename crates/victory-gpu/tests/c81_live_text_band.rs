//! Cycle 81 guest-side proof: a translated table entry that lies inside the
//! per-draw constant block binds that block, not the view-registry page its
//! bytes decode to.
//!
//! The live privacy/legal text draw reads its projection through a translated
//! table entry (`root = 1`, dword `24`, index `3`). The title places the
//! per-draw constant block at `table_base + 0x20`; the entry read at
//! `table_base + 0x60` therefore lies *inside* that block. On the console the
//! entry's bytes are the block's own constants, not a descriptor. A live
//! `vVIE` record at the slot can name a registry page in the slot's own 4 KiB
//! window; binding that page makes the vertex program read record words at
//! `+0x160` as its projection.
//!
//! The test drives the producer's own reach (`reach_named_table_entries` and
//! `bound_buffer_at`) with the captured shape:
//!
//! * the base run is one CBV naming the per-draw block at `table_base + 0x20`;
//! * the named entry (index 3) is at `table_base + 0x60`, inside that block;
//! * the slot's live `vVIE` constant record names `table_base + 0xA0`, which is
//!   in the slot's own page (the registry page).
//!
//! Before this cycle the reach kept the record's page, so the vertex program
//! read registry words at `+0x160`. The fixed reach binds the per-draw block
//! the same table already enumerated. A raw RDNA 2 descriptor naming another
//! page keeps its current handling.
//!
//! Clean-room: a synthetic record page and two synthetic guest addresses. No
//! title binary, asset, path, hash or dump.

#![cfg(target_os = "macos")]

use victory_gpu::descriptor::{constant_view, write_constant_view};
use victory_gpu::list::{bound_buffer_at, reach_named_table_entries};
use victory_gpu::native_metal::bindings::{DescriptorEntry, DescriptorSlot, GuestBinding};
use victory_metal::wire_v3::DescriptorKind;

/// The per-draw constant block's byte length (the live shape).
const BLOCK_BYTES: u64 = 0x600;
/// The base table's first descriptor slot holds the per-draw block immediately
/// after it, exactly as the live root table does.
const BLOCK_OFFSET: u64 = 0x20;
/// The named projection entry's slot, inside the per-draw block.
const ENTRY_OFFSET: u64 = 0x60;
/// The page the live `vVIE` record names, inside the slot's own page.
const PAGE_OFFSET: u64 = 0xA0;
/// Bytes a `vVIE` record occupies (three words; the rest stays untouched).
const RECORD_BYTES: usize = 32;

/// Page-aligned storage for the synthetic descriptor slots, laid out like the
/// title's descriptor page.
struct Slots {
    backing: Vec<u8>,
    base: u64,
}

impl Slots {
    fn new() -> Self {
        let mut backing = vec![0u8; 0x3000];
        let raw = backing.as_mut_ptr() as u64;
        let base = (raw + 0xFFF) & !0xFFF;
        assert!(base + 0x1000 <= raw + backing.len() as u64);
        Self { backing, base }
    }

    fn base(&self) -> u64 {
        self.base
    }
}

#[test]
fn a_projection_entry_inside_the_constant_block_binds_that_block() {
    let mut slots = Slots::new();
    let table_base = slots.base();
    let block = GuestBinding {
        address: table_base + BLOCK_OFFSET,
        len: BLOCK_BYTES,
    };
    let entry = table_base + ENTRY_OFFSET;
    let registry_page = table_base + PAGE_OFFSET;

    // The live record: a constant view at the named slot whose target is the
    // registry page in the slot's own 4 KiB window.
    write_constant_view(entry, registry_page, 0xa90);
    assert_eq!(
        constant_view(entry),
        Some((registry_page, 0xa90)),
        "the slot holds a live constant record naming its own page"
    );
    let committed = match constant_view(entry) {
        Some((address, size)) => DescriptorSlot::Live(
            DescriptorKind::Cbv,
            GuestBinding {
                address,
                len: u64::from(size),
            },
        ),
        None => DescriptorSlot::Empty,
    };

    let entries = [DescriptorEntry::Buffer(block)];
    assert_eq!(
        bound_buffer_at(&entries, DescriptorKind::Cbv, entry),
        Some((DescriptorKind::Cbv, block)),
        "the named slot lies inside the block the table already bound"
    );

    let resolved = reach_named_table_entries(
        None,
        1,
        &[(3, entry)],
        |slot| {
            if slot == entry {
                committed
            } else {
                DescriptorSlot::Empty
            }
        },
        |slot| matches!(slot, DescriptorSlot::Live(..)),
        |slot| bound_buffer_at(&entries, DescriptorKind::Cbv, slot),
    );
    let (index, slot) = resolved.first().copied().expect("the named entry resolves");
    assert_eq!(index, 3, "the requirement names entry 3");
    let DescriptorSlot::Live(kind, bound) = slot else {
        panic!("the named entry binds a live buffer: {slot:?}");
    };
    assert_eq!(kind, DescriptorKind::Cbv);
    assert_eq!(
        bound.address,
        block.address,
        "the projection entry binds the per-draw constant block, not the registry page"
    );
    assert_eq!(bound.len, BLOCK_BYTES);
    assert_ne!(
        bound.address, registry_page,
        "the registry page's +0x160 record words are never the projection"
    );

    eprintln!(
        "c81 live-band verdict: case=inside-block entry=3 block=0x{block:x}+0x{block_len:x} \
         page=0x{page:x} bound=0x{bound:x}",
        block = block.address,
        block_len = bound.len,
        page = registry_page,
        bound = bound.address,
    );
}

#[test]
fn a_raw_descriptor_naming_another_page_keeps_its_handling() {
    let mut slots = Slots::new();
    let table_base = slots.base();
    let block = GuestBinding {
        address: table_base + BLOCK_OFFSET,
        len: BLOCK_BYTES,
    };
    let entry = table_base + ENTRY_OFFSET;
    // A genuine raw RDNA 2 descriptor whose target is a *different* page: the
    // real projection block. It must keep the c74/c77 priority.
    let projection: u64 = 0x1_0190_0000;
    let raw = DescriptorSlot::Live(
        DescriptorKind::Srv,
        GuestBinding {
            address: projection,
            len: BLOCK_BYTES,
        },
    );
    let entries = [DescriptorEntry::Buffer(block)];
    let resolved = reach_named_table_entries(
        None,
        1,
        &[(1, entry)],
        |slot| if slot == entry { raw } else { DescriptorSlot::Empty },
        |slot| matches!(slot, DescriptorSlot::Live(..)),
        |slot| bound_buffer_at(&entries, DescriptorKind::Cbv, slot),
    );
    let (_, DescriptorSlot::Live(_, bound)) =
        resolved.first().copied().expect("the raw entry resolves")
    else {
        panic!("the raw descriptor is a live buffer");
    };
    assert_eq!(
        bound.address, projection,
        "a raw descriptor naming another page keeps its committed target"
    );
    assert_ne!(bound.address, block.address);
    eprintln!(
        "c81 live-band verdict: case=raw-other-page entry=1 target=0x{projection:x}"
    );
}

#[test]
fn the_input_records_are_the_size_the_test_assumes() {
    // Guard the synthetic layout: the record must fit before the block end.
    assert!(RECORD_BYTES as u64 <= BLOCK_OFFSET + BLOCK_BYTES - ENTRY_OFFSET);
}
