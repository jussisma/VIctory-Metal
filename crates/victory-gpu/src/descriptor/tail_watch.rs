//! C81: a bounded, opt-in watch of the last [`TAIL`] bytes of every 64 KiB
//! block in a placed guest range.
//!
//! The `+0x4e9b54a` container walk reads a garbage `next` pointer out of a
//! title record that lives exactly at the tail of a 64 KiB block inside a
//! placed heap (`base=0xe300000 len=0x2600000`, node offset `0x...ffe8`).
//! A host copy, a descriptor store or the title itself can overwrite those
//! 24 bytes after the record was linked; the fault only shows the result.
//!
//! This module remembers the 24 bytes at each such tail when the range is
//! created/placed, then names the first writer that changes them:
//!
//! * every host write path calls [`note_write`] after its store; a write that
//!   overlaps a remembered tail records the site, the range, the before/after
//!   bytes and the submission sequence;
//! * [`poll`] re-reads every remembered tail at each completion poll, so a
//!   change with no host site is reported as the title's own write;
//! * [`fault_dump`] answers at a fatal guest fault from the same state.
//!
//! Everything is allocated only while the watch is armed
//! (`VICTORY_METAL_TAIL_WATCH` set and not `0`/empty). The disarmed path is a
//! cached boolean read and allocates, locks and formats nothing. The watch is
//! bounded by [`MAX_TAILS`] remembered tails and [`MAX_REPORTS`] printed
//! reports; placed heaps are admitted before resource ranges and never evicted
//! by them.
//!
//! A "plausible" 24-byte value is used only to tell the title's ordinary
//! record birth/update (a guest pointer below 4 TiB) from the corruption the
//! fault shows (two packed 32-bit halves, whose high dword is huge). A host
//! write is reported on a byte change regardless of plausibility.
//!
//! Line shape (one per first corruption, never more than [`MAX_REPORTS`]):
//!
//! ```text
//! tail_watch at=0x108dffe8 site=descriptor.record before=<48 hex> after=<48 hex> seq=1234 frame=99 range=0x108dffe8+0xc
//! tail_watch_summary at=0x0 tails=608 reports=1 births=37 registered=608 refused=0
//! ```

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI8, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Bytes of one 64 KiB block that the title's allocator keeps for its record.
pub const TAIL: u64 = 0x18;
/// The block granularity the title's allocator and the placed heap share.
pub const BLOCK: u64 = 64 * 1024;
/// Tails remembered before new secondary ranges are refused.
pub const MAX_TAILS: usize = 4096;
/// Corruption reports printed per boot.
pub const MAX_REPORTS: usize = 96;
/// Whether the watch is on (`VICTORY_METAL_TAIL_WATCH` set and not `0`).
pub const ARM_ENV: &str = "VICTORY_METAL_TAIL_WATCH";

/// A guest address is treated as a pointer while its high dword is this small
/// (every address this process maps is below 4 TiB).
const ADDRESS_HIGH_LIMIT: u64 = 0x100;

/// One remembered tail.
struct Tail {
    /// Whether the tail came from a placed heap (never evicted).
    primary: bool,
    /// The bytes the last accepted snapshot saw.
    snapshot: [u8; TAIL as usize],
    /// The first host site seen overlapping this tail, if any.
    pending: Option<(&'static str, u64, u64)>,
    /// The frame of the last poll that observed this tail.
    frame: u64,
    /// Whether the title's record birth was accepted.
    born: bool,
    /// Whether a corruption was already printed for this tail.
    reported: bool,
}

impl Tail {
    fn new(primary: bool, snapshot: [u8; TAIL as usize]) -> Self {
        Self {
            primary,
            snapshot,
            pending: None,
            frame: 0,
            born: false,
            reported: false,
        }
    }
}

#[derive(Default)]
struct State {
    tails: BTreeMap<u64, Tail>,
    reports: u64,
    births: u64,
    registered: u64,
    refused: u64,
    last_seq: u64,
    /// The most recent report line (diagnostics and tests).
    last: Option<String>,
}

/// The armed switch, parsed once unless a test forces it.
static ARMED: OnceLock<bool> = OnceLock::new();
/// Test override: -1 follows the environment, 0 off, 1 on.
static FORCED: AtomicI8 = AtomicI8::new(-1);
/// The watch's state; allocated on the first armed registration/poll.
static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Whether the watch is armed for this process.
pub fn enabled() -> bool {
    match FORCED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => *ARMED.get_or_init(|| {
            std::env::var_os(ARM_ENV).is_some_and(|value| {
                let value = value.to_string_lossy();
                !value.is_empty() && value != "0"
            })
        }),
    }
}

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|error| error.into_inner())
}

/// Reads a tail's 24 bytes. The tail belongs to a mapped placed range (or to
/// a test's own buffer), which the caller holds alive.
fn read_tail(start: u64) -> [u8; TAIL as usize] {
    let mut bytes = [0u8; TAIL as usize];
    // SAFETY: the tail is inside a range registered while its backing lived.
    unsafe {
        std::ptr::copy_nonoverlapping(start as *const u8, bytes.as_mut_ptr(), TAIL as usize)
    };
    bytes
}

/// Whether a tail holds a record the title may link: a plausible guest
/// pointer shape with at least one nonzero field. A descriptor slot at a
/// block end only writes the tail's first four bytes; a title metadata write
/// with two packed halves is not a linked record.
fn linked(bytes: &[u8; TAIL as usize]) -> bool {
    if !plausible(bytes) {
        return false;
    }
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight"));
    word(0) != 0 || word(8) != 0
}

/// Whether a 24-byte record looks like a live linked node rather than the
/// two-packed-halves corruption the fault shows.
fn plausible(bytes: &[u8; TAIL as usize]) -> bool {
    let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight"));
    let (next, object, key) = (word(0), word(8), word(16));
    let address = |value: u64| value >> 32 <= ADDRESS_HIGH_LIMIT;
    if !address(next) || !address(object) || !address(key) {
        return false;
    }
    // A record the walker follows has an object; a zero object under a live
    // `next` is the null-object signature.
    !(object == 0 && next != 0)
}

fn hex(bytes: &[u8; TAIL as usize]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(TAIL as usize * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn emit(line: String) {
    tracing::error!(target: "victory_tail_watch", "{line}");
}

/// Remembers the last 24 bytes of every 64 KiB block of a placed guest range.
///
/// Called where a block is created or placed: a placed descriptor heap
/// (`gpu.heap.placed`), a resource at a title address, or a committed/placed
/// resource's guest memory. `primary` ranges (placed heaps and title-address
/// resources) are admitted first and never evicted by secondary ones.
pub fn register_range(base: u64, len: u64, primary: bool) {
    if !enabled() || len < TAIL {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    let mut guard = state();
    let state = guard.get_or_insert_with(State::default);
    let mut tails = Vec::new();
    // Every full 64 KiB block's last 24 bytes.
    let full = len / BLOCK;
    for block in 0..full {
        let Some(block_end) = block
            .checked_add(1)
            .and_then(|index| index.checked_mul(BLOCK))
            .and_then(|offset| base.checked_add(offset))
        else {
            break;
        };
        tails.push(block_end - TAIL);
    }
    // A final partial block keeps its own last 24 bytes when it is long
    // enough for a record.
    let remainder = len % BLOCK;
    if remainder >= TAIL
        && let Some(tail) = end.checked_sub(TAIL)
        && tails.last().copied() != Some(tail)
    {
        tails.push(tail);
    }
    for start in tails {
        if state.tails.contains_key(&start) {
            if primary
                && let Some(tail) = state.tails.get_mut(&start)
            {
                tail.primary = true;
            }
            continue;
        }
        if state.tails.len() >= MAX_TAILS {
            if !primary {
                state.refused = state.refused.saturating_add(1);
                continue;
            }
            // Make room for a placed heap by dropping the oldest secondary.
            let victim = state
                .tails
                .iter()
                .find(|(_, tail)| !tail.primary && !tail.reported)
                .map(|(&start, _)| start);
            match victim {
                Some(victim) => {
                    state.tails.remove(&victim);
                }
                None => {
                    state.refused = state.refused.saturating_add(1);
                    continue;
                }
            }
        }
        let snapshot = read_tail(start);
        state.tails.insert(start, Tail::new(primary, snapshot));
        state.registered = state.registered.saturating_add(1);
    }
}

/// Remembers a placed heap's guest range (never evicted by resource ranges).
pub fn register_placed(base: u64, len: u64) {
    register_range(base, len, true);
}

/// Remembers a resource's guest range (evictable when the cap is reached).
pub fn register_resource(base: u64, len: u64) {
    register_range(base, len, false);
}

/// Forgets every tail inside `[base, base + len)` when its backing goes away,
/// so a completion poll never reads a released range.
pub fn unregister(base: u64, len: u64) {
    if !enabled() || len == 0 {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return;
    };
    let starts: Vec<u64> = state.tails.range(base..end).map(|(&start, _)| start).collect();
    for start in starts {
        state.tails.remove(&start);
    }
}

/// Reports the first host write that overlaps a remembered tail.
///
/// Call **after** the store has landed, with the range the store covered.
/// When the bytes did not change (the site wrote them back), the site is only
/// remembered so a later GPU completion that does change them names it.
pub fn note_write(site: &'static str, address: u64, len: u64) {
    if !enabled() || len == 0 {
        return;
    }
    let Some(end) = address.checked_add(len) else {
        return;
    };
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return;
    };
    let first = address.saturating_sub(TAIL - 1);
    let overlaps: Vec<u64> = state
        .tails
        .range(first..end)
        .filter(|(start, _)| {
            let stop = start.saturating_add(TAIL);
            **start < end && address < stop
        })
        .map(|(&start, _)| start)
        .collect();
    let mut lines = Vec::new();
    for start in overlaps {
        let Some(tail) = state.tails.get_mut(&start) else {
            continue;
        };
        if tail.reported {
            continue;
        }
        if tail.pending.is_none() {
            tail.pending = Some((site, address, len));
        }
        let now = read_tail(start);
        if now == tail.snapshot {
            continue;
        }
        if !linked(&tail.snapshot) {
            // A host store into a tail the title has not linked a record in
            // (or only a descriptor slot's first dword) is not corruption.
            tail.snapshot = now;
            continue;
        }
        if state.reports < MAX_REPORTS as u64 {
            state.reports = state.reports.saturating_add(1);
            let text = line(
                "tail_watch",
                start,
                site,
                &tail.snapshot,
                &now,
                state.last_seq,
                tail.frame,
                address,
                len,
            );
            state.last = Some(text.clone());
            lines.push(text);
        }
        tail.reported = true;
    }
    drop(guard);
    for line in lines {
        emit(line);
    }
}

/// Re-reads every remembered tail at a completion poll.
///
/// A change with no host site is the title's own write: an ordinary record
/// birth/update when it stays a plausible linked node, a corruption when it
/// does not. `sequence` is the completion value that proves what ran.
pub fn poll(sequence: u64) {
    if !enabled() {
        return;
    }
    let frame = crate::frame::current();
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return;
    };
    state.last_seq = sequence;
    let mut lines = Vec::new();
    let starts: Vec<u64> = state.tails.keys().copied().collect();
    for start in starts {
        let Some(tail) = state.tails.get_mut(&start) else {
            continue;
        };
        if tail.reported {
            continue;
        }
        tail.frame = frame;
        let now = read_tail(start);
        if now == tail.snapshot {
            continue;
        }
        // A tail that did not hold a record (still zero, or only a descriptor
        // slot's first dword) is being used for the first time: accept the
        // birth; there is no linked record to corrupt yet.
        if tail.pending.is_none() && !linked(&tail.snapshot) {
            if !tail.born {
                state.births = state.births.saturating_add(1);
                tail.born = true;
            }
            tail.snapshot = now;
            tail.pending = None;
            continue;
        }
        // A secondary (title-placed resource) tail's ordinary GPU/texture
        // writes are not corruption; only a recorded host overlap names it.
        if tail.pending.is_none() && !tail.primary {
            tail.snapshot = now;
            continue;
        }
        if tail.pending.is_none() && plausible(&now) {
            if !tail.born {
                state.births = state.births.saturating_add(1);
                tail.born = true;
            }
            tail.snapshot = now;
            tail.pending = None;
            continue;
        }
        if state.reports < MAX_REPORTS as u64 {
            state.reports = state.reports.saturating_add(1);
            let (site, address, len) = tail.pending.unwrap_or(("title", start, TAIL));
            let text = line(
                "tail_watch",
                start,
                site,
                &tail.snapshot,
                &now,
                sequence,
                frame,
                address,
                len,
            );
            state.last = Some(text.clone());
            lines.push(text);
        }
        tail.reported = true;
    }
    drop(guard);
    for line in lines {
        emit(line);
    }
}

/// Answers a fatal guest fault from the remembered tails.
///
/// Prints every unreported change (bounded by [`MAX_REPORTS`]) and the summary,
/// so a watch armed but never reached by [`poll`] still says what it saw.
pub fn fault_dump(at: u64) {
    if !enabled() {
        return;
    }
    let frame = crate::frame::current();
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return;
    };
    let mut lines = Vec::new();
    let starts: Vec<u64> = state.tails.keys().copied().collect();
    for start in starts {
        let Some(tail) = state.tails.get_mut(&start) else {
            continue;
        };
        if tail.reported {
            continue;
        }
        let now = read_tail(start);
        if now == tail.snapshot {
            continue;
        }
        let corrupt = !plausible(&now);
        let inside = at >= start && at < start + TAIL;
        if tail.pending.is_none() && !linked(&tail.snapshot) && !inside {
            tail.snapshot = now;
            tail.born = true;
            continue;
        }
        if !tail.primary && tail.pending.is_none() && !inside {
            tail.snapshot = now;
            continue;
        }
        if state.reports < MAX_REPORTS as u64 {
            state.reports = state.reports.saturating_add(1);
            let (site, address, len) = tail.pending.unwrap_or((
                if corrupt { "title" } else { "title.update" },
                start,
                TAIL,
            ));
            let mut text = line(
                "tail_watch",
                start,
                site,
                &tail.snapshot,
                &now,
                state.last_seq,
                frame,
                address,
                len,
            );
            if at >= start && at < start + TAIL {
                text.push_str(" fault=1");
            }
            state.last = Some(text.clone());
            lines.push(text);
        }
        if corrupt {
            tail.reported = true;
        } else {
            tail.snapshot = now;
            tail.born = true;
        }
    }
    let summary = format!(
        "tail_watch_summary at={at:#x} tails={} reports={} births={} registered={} refused={}",
        state.tails.len(),
        state.reports,
        state.births,
        state.registered,
        state.refused
    );
    drop(guard);
    for line in lines {
        emit(line);
    }
    emit(summary);
}

#[allow(clippy::too_many_arguments)]
fn line(
    name: &str,
    start: u64,
    site: &str,
    before: &[u8; TAIL as usize],
    after: &[u8; TAIL as usize],
    seq: u64,
    frame: u64,
    range_start: u64,
    range_len: u64,
) -> String {
    format!(
        "{name} at={start:#x} site={site} before={} after={} seq={seq} frame={frame} range={range_start:#x}+{range_len:#x}",
        hex(before),
        hex(after)
    )
}

/// The most recent report line, if any (diagnostics and tests).
pub fn last_report() -> Option<String> {
    state().as_ref().and_then(|state| state.last.clone())
}

/// The remembered tails, reports, births and registrations (diagnostics/tests).
pub fn summary() -> (usize, u64, u64, u64) {
    let mut guard = state();
    match guard.as_mut() {
        Some(state) => (
            state.tails.len(),
            state.reports,
            state.births,
            state.registered,
        ),
        None => (0, 0, 0, 0),
    }
}

/// Forgets every tail and report (a new session or a test).
pub fn reset() {
    *state() = None;
}

/// Forces the watch on or off and forgets every tail (tests in this crate).
#[cfg(test)]
pub(crate) fn reset_for_tests(on: bool) {
    FORCED.store(if on { 1 } else { 0 }, Ordering::Relaxed);
    reset();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The watch is process-global; the crate's tests run in parallel.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// A host write overlapping a live tail names its site and the bytes.
    #[test]
    fn a_host_write_over_a_tail_is_named() {
        let _serial = serial();
        reset_for_tests(true);
        let mut storage = vec![0u8; (2 * BLOCK + TAIL) as usize];
        let base = storage.as_mut_ptr() as u64;
        register_placed(base, 2 * BLOCK);
        let tail = base + 2 * BLOCK - TAIL;
        let at = (2 * BLOCK - TAIL) as usize;
        // The title's record, accepted as a birth, then the host store over
        // its first word.
        storage[at..at + 8].copy_from_slice(&base.to_le_bytes());
        storage[at + 8..at + 16].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        poll(1);
        storage[at..at + 8].copy_from_slice(&0x8e77_0000_662bu64.to_le_bytes());
        note_write("test.copy", tail, 8);
        let (tails, reports, _, _) = summary();
        assert!(tails >= 2);
        assert_eq!(reports, 1, "the overlapping store is reported once");
        note_write("test.copy", tail, 8);
        assert_eq!(summary().1, 1, "a tail is reported only on its first write");
        reset_for_tests(false);
    }

    /// A change with no host site is the title's own write; the corruption
    /// (two packed 32-bit halves) is named `title`, the birth is accepted.
    #[test]
    fn a_title_corruption_with_no_host_site_is_named() {
        let _serial = serial();
        reset_for_tests(true);
        let mut storage = vec![0u8; (BLOCK + TAIL) as usize];
        let base = storage.as_mut_ptr() as u64;
        register_placed(base, BLOCK);
        let at = (BLOCK - TAIL) as usize;
        // A plausible birth: a guest pointer next and a nonzero object.
        storage[at..at + 8].copy_from_slice(&base.to_le_bytes());
        storage[at + 8..at + 16].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        poll(1);
        assert_eq!(summary().2, 1, "the birth was accepted");
        // The corruption the fault shows: two packed 32-bit halves.
        storage[at..at + 8].copy_from_slice(&0x8e77_0000_662bu64.to_le_bytes());
        poll(2);
        assert_eq!(summary().1, 1, "the implausible change is reported");
        reset_for_tests(false);
    }

    /// The watch is off unless the env var is set: nothing is registered.
    #[test]
    fn a_disarmed_watch_remembers_nothing() {
        let _serial = serial();
        reset_for_tests(false);
        let mut storage = vec![0u8; (BLOCK + TAIL) as usize];
        let base = storage.as_mut_ptr() as u64;
        register_placed(base, BLOCK);
        assert_eq!(summary(), (0, 0, 0, 0));
    }
}
