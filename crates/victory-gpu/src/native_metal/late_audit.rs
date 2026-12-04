//! Cycle 83: record-time versus execute-time descriptor bytes.
//!
//! D3D12 descriptor tables are volatile until the list executes: a title may
//! write the descriptors a bound table names after `Set*RootDescriptorTable`
//! and before `ExecuteCommandLists`. The native producer resolves the raw slot
//! bytes when the table is bound or a draw publishes it, so a slot written
//! later is resolved from whatever the memory held at record time.
//!
//! `VICTORY_LATE_DESCRIPTOR_AUDIT=1` snapshots the 32-byte slots a bind or a
//! translated-table request resolved, keyed by list, and on execution re-reads
//! them and prints every slot whose bytes changed in between. Off by default:
//! the disarmed path is one cached boolean.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Slot bytes compared per record.
const SLOT: usize = 32;
/// Records kept per list before the oldest are dropped.
const MAX_PER_LIST: usize = 4096;
/// Lists tracked at once.
const MAX_LISTS: usize = 256;
/// Mismatch lines printed per boot.
const MAX_LINES: u64 = 600;

struct Record {
    what: &'static str,
    root: u16,
    index: u16,
    mask: u16,
    address: u64,
    bytes: [u8; SLOT],
}

static RECORDS: Mutex<Option<HashMap<usize, Vec<Record>>>> = Mutex::new(None);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicU64 = AtomicU64::new(0);

/// Whether the audit is armed (`VICTORY_LATE_DESCRIPTOR_AUDIT`), cached.
pub fn armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| std::env::var_os("VICTORY_LATE_DESCRIPTOR_AUDIT").is_some())
}

fn read_slot(address: u64) -> Option<[u8; SLOT]> {
    if address == 0 || address % 4 != 0 {
        return None;
    }
    let mut bytes = [0u8; SLOT];
    // SAFETY: `address` is a descriptor slot the producer has just read (or
    // is about to read) on the same thread; the audit only runs on the
    // diagnostics build and copies 32 bytes of the guest's own memory.
    unsafe {
        std::ptr::copy_nonoverlapping(address as *const u8, bytes.as_mut_ptr(), SLOT);
    }
    Some(bytes)
}

/// Remembers the `count` slots from `address` (stride 32) as list `list`
/// resolved them now.
pub fn note(
    list: usize,
    what: &'static str,
    root: u16,
    index: u16,
    mask: u16,
    address: u64,
    count: u16,
) {
    if !armed() {
        return;
    }
    let mut guard = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if !map.contains_key(&list) && map.len() >= MAX_LISTS {
        return;
    }
    let records = map.entry(list).or_default();
    for k in 0..count {
        let at = address + u64::from(k) * SLOT as u64;
        let Some(bytes) = read_slot(at) else { return };
        if records.len() >= MAX_PER_LIST {
            records.remove(0);
        }
        records.push(Record {
            what,
            root,
            index: index + k,
            mask,
            address: at,
            bytes,
        });
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compares every slot `list` resolved during recording with its bytes now.
pub fn check(list: usize) {
    if !armed() {
        return;
    }
    let records = {
        let mut guard = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_mut().and_then(|map| map.remove(&list))
    };
    let Some(records) = records else { return };
    let checked = CHECKED.fetch_add(records.len() as u64, Ordering::Relaxed) + records.len() as u64;
    let mut changed_here = 0u64;
    for record in &records {
        let Some(now) = read_slot(record.address) else {
            continue;
        };
        if now == record.bytes {
            continue;
        }
        changed_here += 1;
        if LINES.fetch_add(1, Ordering::Relaxed) < MAX_LINES {
            eprintln!(
                "c83_late_descriptor what={} root={} index={} mask={:#x} address={:#x} frame={} \
                 recorded={} executed={}",
                record.what,
                record.root,
                record.index,
                record.mask,
                record.address,
                crate::frame::current(),
                hex(&record.bytes),
                hex(&now),
            );
        }
    }
    let changed = CHANGED.fetch_add(changed_here, Ordering::Relaxed) + changed_here;
    // A bounded running summary: every 64th execution that saw a change.
    static SUMMARIES: AtomicU64 = AtomicU64::new(0);
    if changed_here > 0 && SUMMARIES.fetch_add(1, Ordering::Relaxed) % 64 == 0 {
        eprintln!("c83_late_descriptor_summary checked={checked} changed={changed}");
    }
}
