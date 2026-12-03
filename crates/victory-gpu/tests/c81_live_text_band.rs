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

use std::sync::Arc;

use victory_gpu::descriptor::{constant_view, write_constant_view};
use victory_gpu::list::{bound_buffer_at, reach_named_table_entries};
use victory_gpu::native_metal::bindings::{DescriptorEntry, DescriptorSlot, GuestBinding};
use victory_gpu::native_metal::producer::{
    MetalProducer, RootSignatureStage, StageUserData,
};
use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, UserDataStage,
    translated_heap_register, TRANSLATED_HEAP_SET,
};
use victory_shader::emit::UserData;
use victory_shader::native::RootType;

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

/// One translated stage that reads `slot 1` at each of `reads`.
fn table_stage(stage: UserDataStage, reads: &[(u8, u32)]) -> StageUserData {
    StageUserData {
        stage,
        dwords: 4,
        entries: reads
            .iter()
            .enumerate()
            .map(|(index, &(slot, dword))| UserData {
                index: index as u32,
                slot,
                root: RootType::Table,
                dword,
            })
            .collect(),
        title_memory: false,
        tables: reads.to_vec(),
    }
}

fn bound_table(
    kind: DescriptorKind,
    bindings: Vec<DescriptorTableEntryV3>,
) -> DescriptorTableV3 {
    DescriptorTableV3 {
        set: 1,
        base_register: 1,
        kind,
        bindings,
    }
}

/// The vertex stage's constant table at root slot 1 must survive the fragment
/// stage's later texture-table bind to the same slot.
///
/// The live shape: the banded text vertex program reads root slot 1 at entries
/// 0, 3 and 4, and entry 3 is the 4x4 projection. A fragment-stage pipeline
/// rebinds root slot 1 to its texture table. Before per-stage ownership the
/// producer kept one table per `(slot, slot)` key, so the fragment table
/// replaced the vertex table and entry 3 resolved to texture/registry data.
///
/// This test binds the two tables while their own stage is the slot's only
/// reader, then binds the draw's two-stage layout. The staged graphics heap
/// slices must carry a vertex-masked table with entry 3 still the projection
/// block, and a separate fragment-masked texture table.
///
/// Forced-seam control: routing every bind through one global table (the
/// base-revision behaviour) leaves only the last table, so the vertex-masked
/// slice is absent and this test fails at the `expect`.
#[test]
fn a_fragment_table_cannot_replace_the_vertex_table_at_one_root_slot() {
    use victory_shader::emit::ROOT_CBV_SPACE;

    const VERTEX_BLOCK_ALLOC: u64 = 0xC81A;
    const PROJECTION_ALLOC: u64 = 0xC81B;
    const FRAGMENT_TEXTURE: u64 = 0xE232_0000;
    const PROJECTION_OFFSET: u64 = 0x160;

    let block = DescriptorTableEntryV3::Buffer(BufferBinding {
        allocation_id: VERTEX_BLOCK_ALLOC,
        generation: 1,
        offset: BLOCK_OFFSET,
        length: BLOCK_BYTES,
    });
    let projection = DescriptorTableEntryV3::Buffer(BufferBinding {
        allocation_id: PROJECTION_ALLOC,
        generation: 1,
        offset: PROJECTION_OFFSET,
        length: 0x40,
    });
    // Entries 0..3 cover the vertex's fixed reads; entry 3 is the projection.
    let vertex_table = bound_table(
        DescriptorKind::Cbv,
        vec![block, block, block, projection],
    );
    let fragment_table = bound_table(
        DescriptorKind::Srv,
        vec![DescriptorTableEntryV3::Texture(FRAGMENT_TEXTURE)],
    );

    let vertex_stage = table_stage(UserDataStage::Vertex, &[(1, 0), (1, 24), (1, 32)]);
    let fragment_stage = table_stage(UserDataStage::Fragment, &[(1, 0)]);

    let mut producer = MetalProducer::new(0xC81, 1).expect("producer");

    // The vertex stage is the slot's reader when its constant table binds.
    producer.bind_stage_user_data(
        RootSignatureStage::Graphics,
        Arc::from(vec![vertex_stage.clone()]),
    );
    producer
        .set_graphics_descriptor_table_at(vertex_table, ROOT_CBV_SPACE as u16)
        .expect("the vertex table is a legal binding");
    let _vertex_mask = producer.record_user_data_table(
        RootSignatureStage::Graphics,
        1,
        0xF43F_340,
        0,
    );

    // A fragment-stage pipeline later binds its texture table to the same root
    // slot. It must not replace the vertex table.
    producer.bind_stage_user_data(
        RootSignatureStage::Graphics,
        Arc::from(vec![fragment_stage.clone()]),
    );
    producer
        .set_graphics_descriptor_table_at(fragment_table, ROOT_CBV_SPACE as u16)
        .expect("the fragment table is a legal binding");
    let _fragment_mask = producer.record_user_data_table(
        RootSignatureStage::Graphics,
        1,
        0xF43F_360,
        0,
    );

    // The draw's pipeline reads root slot 1 from both stages.
    producer.bind_stage_user_data(
        RootSignatureStage::Graphics,
        Arc::from(vec![vertex_stage, fragment_stage]),
    );

    let slices = producer
        .staged_graphics_tables()
        .expect("the staged heap slices build");
    let heap_set = TRANSLATED_HEAP_SET + 1;
    let vertex = slices
        .iter()
        .find(|slice| {
            slice.set == heap_set
                && slice.base_register & 0x1f == UserDataStage::Vertex.mask()
        })
        .expect("the vertex stage keeps its own table at root slot 1");
    assert_eq!(vertex.kind, DescriptorKind::Cbv);
    assert_eq!(
        vertex.base_register & !(0x1f | 0x8000),
        translated_heap_register(0, 0),
        "the vertex slice keeps the bind's first entry"
    );
    assert_eq!(vertex.bindings.len(), 4);
    let DescriptorTableEntryV3::Buffer(entry3) = vertex.bindings[3] else {
        panic!("the vertex entry 3 is a buffer binding: {vertex:?}");
    };
    assert_eq!(
        entry3.offset, PROJECTION_OFFSET,
        "the vertex CBV entry 3 survives the fragment table bind"
    );
    assert_eq!(entry3.allocation_id, PROJECTION_ALLOC);

    let fragment = slices
        .iter()
        .find(|slice| {
            slice.set == heap_set
                && slice.base_register & 0x1f == UserDataStage::Fragment.mask()
        })
        .expect("the fragment stage keeps its own table at root slot 1");
    assert_eq!(fragment.kind, DescriptorKind::Srv);
    assert_eq!(
        fragment.bindings,
        vec![DescriptorTableEntryV3::Texture(FRAGMENT_TEXTURE)],
        "the fragment slice carries its texture table, not the vertex table"
    );

    eprintln!(
        "c81 per-stage verdict: case=two-stage slot=1 vertex_kind={:?} \
         vertex_entry3={:#x}+{:#x} fragment_kind={:?} slices={}",
        vertex.kind,
        entry3.offset,
        entry3.length,
        fragment.kind,
        slices.len(),
    );
}

/// A single-stage title keeps the pre-Cycle-81 byte shape: one heap slice, the
/// bound table's own entries, no per-stage split.
#[test]
fn a_single_stage_table_keeps_one_heap_slice() {
    use victory_shader::emit::ROOT_CBV_SPACE;

    let block = DescriptorTableEntryV3::Buffer(BufferBinding {
        allocation_id: 0xC81A,
        generation: 1,
        offset: BLOCK_OFFSET,
        length: BLOCK_BYTES,
    });
    let table = bound_table(DescriptorKind::Cbv, vec![block]);

    let mut producer = MetalProducer::new(0xC82, 1).expect("producer");
    producer.bind_stage_user_data(
        RootSignatureStage::Graphics,
        Arc::from(vec![table_stage(UserDataStage::Vertex, &[(1, 0)])]),
    );
    producer
        .set_graphics_descriptor_table_at(table, ROOT_CBV_SPACE as u16)
        .expect("table binds");
    producer.record_user_data_table(RootSignatureStage::Graphics, 1, 0xF43F_340, 0);

    let slices = producer
        .staged_graphics_tables()
        .expect("the staged heap slices build");
    assert_eq!(slices.len(), 1, "one stage binds one heap slice");
    assert_eq!(slices[0].set, TRANSLATED_HEAP_SET + 1);
    assert_eq!(
        slices[0].base_register & 0x1f,
        UserDataStage::Vertex.mask(),
        "the single stage owns the slice"
    );
    assert_eq!(slices[0].bindings.len(), 1);
}
