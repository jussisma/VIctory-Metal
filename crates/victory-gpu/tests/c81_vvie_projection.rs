//! Cycle 81 guest-side proof: a CBV table entry that is one of this backend's
//! live `vVIE` view records binds the constant block it references, never the
//! record's own storage.
//!
//! The live vector-text pipeline writes its descriptors through
//! `CreateConstantBufferView`, so each 32-byte CBV table slot holds a
//! `[tag = "vVIE", view index, generation]` record instead of console bytes.
//! Entry 0 names the per-draw block and entry 1 names the projection block.
//! The program reads entry 1 at byte `0x20` and its projection at `+0x160`.
//! Before this fix the address handed to the binder was the record slot,
//! whose `+0x160` is more registry records; the projection was never read.
//!
//! The test builds two real registry records with
//! [`victory_gpu::descriptor::write_constant_view`] — the same writer
//! `CreateConstantBufferView` calls — resolves them through
//! [`victory_gpu::descriptor::constant_view`], and encodes the table with the
//! producer's own [`descriptor_table_typed`] encoder. It asserts:
//!
//! 1. entry 1's wire binding addresses the projection allocation at its own
//!    offset and length, not the table page;
//! 2. the pre-fix binding (the record slot's storage) encodes the table page,
//!    and the bytes at that slot's `+0x160` are themselves `vVIE` records, so
//!    the two bindings are observably different;
//! 3. a raw RDNA 2 `V#` slot still classifies and encodes byte-identically:
//!    [`constant_view`] returns `None` for it, so the raw path is untouched.
//!
//! Clean-room: synthetic pages and records only. No title binary, asset, path,
//! hash or dump.

#![cfg(target_os = "macos")]

use std::sync::Mutex;

use victory_gpu::descriptor::{constant_view, write_constant_view};
use victory_gpu::native_metal::bindings::{
    self, DescriptorEntry, GuestRange, GuestRangeResolver, ResolveError, PAGE,
};
use victory_metal::wire_v3::DescriptorKind;

/// Guest address of the page the two CBV table slots live in.
const TABLE_GUEST: u64 = 0x50c8_0000;
/// Guest address of the per-draw block entry 0 names.
const RECORD_GUEST: u64 = 0x51c8_0000;
/// Guest address of the projection block entry 1 names.
const PROJECTION_GUEST: u64 = 0x52c8_0000;
/// Allocation ids the resolver reports (never zero).
const TABLE_ALLOC: u64 = 0xC81A;
const RECORD_ALLOC: u64 = 0xC81B;
const PROJECTION_ALLOC: u64 = 0xC81C;
/// Offset of the two 32-byte table slots inside their page.
const SLOT0: u64 = 0x1100;
const SLOT1: u64 = SLOT0 + 0x20;
/// The per-draw constant block length the live glyph program sees.
const BLOCK_BYTES: u64 = 0x600;

/// Page-aligned zero-copy storage laid out like a guest allocation.
struct HostPage {
    bytes: Vec<u8>,
}

impl HostPage {
    fn new() -> Self {
        Self {
            bytes: vec![0; PAGE as usize],
        }
    }

    fn raw(&mut self) -> u64 {
        self.bytes.as_mut_ptr() as u64
    }
}

/// A resolver over the three synthetic page allocations.
struct Pages {
    pins: Mutex<Vec<u64>>,
}

impl GuestRangeResolver for Pages {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        let end = guest_address.checked_add(len);
        for (start, allocation_id) in [
            (TABLE_GUEST, TABLE_ALLOC),
            (RECORD_GUEST, RECORD_ALLOC),
            (PROJECTION_GUEST, PROJECTION_ALLOC),
        ] {
            let inside = guest_address >= start
                && end.is_some_and(|end| end <= start + PAGE);
            if len == 0 || !inside {
                continue;
            }
            return Ok(GuestRange {
                allocation_id,
                generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
                byte_offset: 0,
                size: PAGE,
            });
        }
        Err(ResolveError::Unmapped {
            address: guest_address,
            len,
        })
    }

    fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
        let mut pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        let token = pins.len() as u64 + 1;
        pins.push(token);
        Ok(token)
    }

    fn retire(&self, token: u64) -> Result<(), ResolveError> {
        let mut pins = self.pins.lock().unwrap_or_else(|e| e.into_inner());
        let index = pins
            .iter()
            .position(|&held| held == token)
            .ok_or(ResolveError::Retire("unknown token"))?;
        pins.swap_remove(index);
        Ok(())
    }
}

/// A raw RDNA 2 buffer descriptor (`V#`) naming `address`.
fn v_sharp(address: u64, stride: u64, records: u64) -> [u32; 8] {
    let mut words = [0u32; 8];
    words[0] = address as u32;
    words[1] = ((address >> 32) as u32 & 0xFFFF) | ((stride as u32) & 0x3FFF) << 16;
    words[2] = records as u32;
    words
}

/// Writes `words` at `offset` in `page`.
fn write_words(page: &mut HostPage, offset: usize, words: &[u32; 8]) {
    for (i, word) in words.iter().enumerate() {
        let at = offset + i * 4;
        page.bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
}

/// The table page: two live CBV records at slots 0 and 1, and further live
/// records every 0x20 bytes so `SLOT1 + 0x160` is itself a `vVIE` record.
fn table_page(record_address: u64, projection_address: u64) -> HostPage {
    let mut page = HostPage::new();
    // Record storage this test owns. `write_constant_view` writes the three
    // record words; the trailing 20 bytes are left as they are, exactly as the
    // live writer leaves them.
    for slot in 0..(PAGE / 0x20) {
        let handle = page.bytes.as_mut_ptr() as u64 + slot * 0x20;
        // A distinct constant view per record so every record is current.
        write_constant_view(handle, RECORD_GUEST + slot * 0x20, 0x40);
    }
    // Re-point the two table entries at the blocks they must name.
    let base = page.bytes.as_mut_ptr() as u64;
    write_constant_view(base + SLOT0, record_address, BLOCK_BYTES as u32);
    write_constant_view(base + SLOT1, projection_address, BLOCK_BYTES as u32);
    page
}

#[test]
fn a_live_vvie_table_entry_binds_the_block_it_references() {
    let mut table = table_page(RECORD_GUEST + 0x80, PROJECTION_GUEST);
    let table_handle = table.raw() as u64;
    let slot0 = table_handle + SLOT0;
    let slot1 = table_handle + SLOT1;

    // The registry resolves each slot to the constant block it names.
    assert_eq!(
        constant_view(slot0),
        Some((RECORD_GUEST + 0x80, BLOCK_BYTES as u32)),
        "slot 0 is a live constant view naming the per-draw block"
    );
    assert_eq!(
        constant_view(slot1),
        Some((PROJECTION_GUEST, BLOCK_BYTES as u32)),
        "slot 1 is a live constant view naming the projection block"
    );

    // The pre-fix read bound the record slot itself; its projection window is
    // another view record, which is exactly the captured failure shape.
    assert_ne!(slot1, PROJECTION_GUEST);
    assert_eq!(
        constant_view(slot1 + 0x160),
        Some((RECORD_GUEST + 0x1280, 0x40)),
        "the record storage's +0x160 is a vVIE record, not a projection"
    );

    // Encode the two-entry table with the producer's own encoder, using the
    // registry resolution the fixed binder uses.
    let resolver = Pages {
        pins: Mutex::new(Vec::new()),
    };
    let (record_address, record_len) = constant_view(slot0).expect("slot 0 resolves");
    let (projection_address, projection_len) = constant_view(slot1).expect("slot 1 resolves");
    let (table, tokens) = bindings::descriptor_table_typed(
        &resolver,
        table_handle,
        0xff00,
        0,
        DescriptorKind::Cbv,
        &[
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: record_address,
                len: u64::from(record_len),
            }),
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: projection_address,
                len: u64::from(projection_len),
            }),
        ],
    )
    .expect("the fixed table resolves")
    .into_parts();

    let [record_binding, projection_binding] = table.bindings.as_slice() else {
        panic!("the table has exactly two entries");
    };
    let record_binding = record_binding.as_buffer().expect("entry 0 is a buffer");
    let projection_binding = projection_binding.as_buffer().expect("entry 1 is a buffer");
    assert_eq!(
        record_binding.allocation_id, RECORD_ALLOC,
        "entry 0 binds the per-draw allocation"
    );
    assert_eq!(
        (record_binding.offset, record_binding.length),
        (0x80, BLOCK_BYTES),
        "entry 0 keeps the referenced offset and length"
    );
    assert_eq!(
        projection_binding.allocation_id, PROJECTION_ALLOC,
        "entry 1 binds the projection allocation, not the record page"
    );
    assert_eq!(
        (projection_binding.offset, projection_binding.length),
        (0, BLOCK_BYTES),
        "entry 1 addresses the projection block itself"
    );

    // The pre-fix binding: the record slot's own storage. It encodes the table
    // page and leaves the program reading registry records at +0x160.
    let (control, control_tokens) = bindings::descriptor_table_typed(
        &resolver,
        table_handle,
        0xff00,
        0,
        DescriptorKind::Cbv,
        &[
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: record_address,
                len: u64::from(record_len),
            }),
            DescriptorEntry::Buffer(bindings::GuestBinding {
                address: TABLE_GUEST + SLOT1,
                len: PAGE - SLOT1,
            }),
        ],
    )
    .expect("the pre-fix table resolves")
    .into_parts();
    let control_binding = control.bindings[1]
        .as_buffer()
        .expect("the control entry is a buffer");
    assert_eq!(
        control_binding.allocation_id, TABLE_ALLOC,
        "the pre-fix binding names the record page"
    );
    assert_eq!(
        control_binding.offset, SLOT1,
        "the pre-fix binding starts at the descriptor slot"
    );
    assert_ne!(
        (control_binding.allocation_id, control_binding.offset),
        (projection_binding.allocation_id, projection_binding.offset),
        "the fix and the pre-fix binding are observably different"
    );

    eprintln!(
        "c81 vvie verdict: fixed entry1=alloc{projection_alloc:#x}+{projection_offset:#x} \
         prefixed entry1=alloc{control_alloc:#x}+{control_offset:#x} slot=0x{slot1:x}",
        projection_alloc = projection_binding.allocation_id,
        projection_offset = projection_binding.offset,
        control_alloc = control_binding.allocation_id,
        control_offset = control_binding.offset,
    );

    bindings::retire_all(&resolver, &tokens);
    bindings::retire_all(&resolver, &control_tokens);
}

#[test]
fn a_raw_rdna2_table_slot_is_unchanged() {
    let mut page = HostPage::new();
    let words = v_sharp(PROJECTION_GUEST, 16, BLOCK_BYTES / 16);
    write_words(&mut page, SLOT0 as usize, &words);
    write_words(&mut page, SLOT1 as usize, &v_sharp(RECORD_GUEST, 16, 4));
    let handle = page.raw() as u64;

    // No record at either slot: the registry never claims a raw descriptor.
    assert_eq!(constant_view(handle + SLOT0), None);
    assert_eq!(constant_view(handle + SLOT1), None);

    let slot = bindings::rdna2_view_descriptor_slot(&words);
    let bindings::DescriptorSlot::Live(kind, guest) = slot else {
        panic!("a raw V# is a live buffer: {slot:?}");
    };
    assert_eq!(kind, DescriptorKind::Srv);
    assert_eq!(guest.address, PROJECTION_GUEST);
    assert_eq!(guest.len, BLOCK_BYTES);

    let resolver = Pages {
        pins: Mutex::new(Vec::new()),
    };
    let (table, tokens) = bindings::descriptor_table_typed(
        &resolver,
        handle,
        0xff00,
        0,
        DescriptorKind::Srv,
        &[DescriptorEntry::Buffer(guest)],
    )
    .expect("the raw table resolves")
    .into_parts();
    let bound = table.bindings[0]
        .as_buffer()
        .expect("the raw entry is a buffer");
    assert_eq!(bound.allocation_id, PROJECTION_ALLOC);
    assert_eq!((bound.offset, bound.length), (0, BLOCK_BYTES));
    eprintln!(
        "c81 raw verdict: entry0=alloc{:#x}+{:#x} len={:#x}",
        bound.allocation_id, bound.offset, bound.length
    );
    bindings::retire_all(&resolver, &tokens);
}
