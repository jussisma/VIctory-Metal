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
//!
//! # C82: the write trap
//!
//! `tail_watch` says *that* a tail changed and that no host site did it; it
//! cannot say which title instruction wrote it. The C82 trap
//! (`VICTORY_TAIL_WRITE_TRAP=1`, independent of [`ARM_ENV`]) arms a small
//! bounded set ([`MAX_ARMED`]) of tails whose snapshot is a live linked node,
//! FIFO, one per 4 KiB page, and makes each armed page `PAGE_READONLY`. A
//! title write to an armed page faults into a vectored handler added here:
//!
//! * the handler reads the accessed address from `ExceptionInformation[1]`
//!   and, before the store runs, remembers the tail's `before` bytes, the
//!   faulting `RIP`, the first stack word and the thread;
//! * it gives the page write access and returns `CONTINUE_EXECUTION`, so the
//!   store runs and the process continues. The completion poll then reads the
//!   tail's `after` bytes, completes the ring entry (bounded [`TRAP_RING`])
//!   and re-arms every guarded page — one bounded pass, never a spin.
//!
//! The poll-side re-arm is the mechanism that works under Rosetta. Measured
//! in an armed boot, `VirtualProtect` and the vectored handler do fire
//! (`hits`/`false` grow), but a trap-flag resume never delivers
//! `EXCEPTION_SINGLE_STEP`: `re_arms=0` and the ring stayed empty. Re-arming
//! from the completion poll needs no trap flag and no second exception.
//!
//! A write to a guarded page outside `[tail, tail + TAIL)` only counts a
//! false hit and is never reported as a tail write.
//!
//! A tail address may also be named explicitly from a live dump
//! (`VICTORY_TAIL_WRITE_TRAP_AT=0x...`, comma separated): that input is
//! diagnostic only. The page-guard mechanism, its Rosetta behaviour and the
//! re-arm are described at [`trap_enabled`] and [`trap_finalize`]. The disarmed
//! path is one cached boolean: no handler, no lock, no allocation and no
//! protection call.
//!
//! ```text
//! tail_write_trap at=0x00000000108dffe8 rip=0x0000000000401234 ret=0x0000000000401200 thread=42 seq=21546 before=<48 hex> after=<48 hex>
//! tail_write_trap_fault at=0x00000000108d0000 armed=16 hits=3 false=812 re_arms=815 dropped=0 refused=0 ring=3
//! ```
//!
//! # C84: the GPU-write overlap watch
//!
//! A `PAGE_READONLY` trap cannot see a GPU store. `VICTORY_GPU_WRITE_WATCH=1`
//! (independent of [`ARM_ENV`] and of the C82 trap) checks every GPU write
//! destination the title records against the same remembered tails:
//! `CopyBufferRegion`, `CopyMemoryToMemoryX`, `CopyTextureRegion` upload and
//! readback (a texture destination is its whole allocation, marked
//! `conservative=1`), `ResolveSubresource`, both clears, render-target
//! attachments at `OMSetRenderTargets`, and `Uav` descriptor-table buffers.
//! One line per distinct `(operation, destination page)`, bounded by
//! [`MAX_GPU_REPORTS`]; the `before` bytes come from the registry snapshot and
//! the `after` bytes are read at the next completion poll. Textures are checked
//! by their whole allocation, so their lines are candidates, not byte proof.
//!
//! [`gpu_write_guard`] applies the fix: a destination covering a **placed**
//! heap tail is refused by name (descriptor-heap backing is CPU-written, and
//! the frame-arena page trailer is not a GPU write target). Secondary
//! title-address resource tails are reported but not refused.
//!
//! ```text
//! gpu_write_watch_armed base=0xe300000 len=0x2600000
//! gpu_write_overlap op=CopyBufferRegion at=0x... len=0x... tail=0x... page=13 block=0x... conservative=0 primary=1 before=<48 hex> after=<48 hex> seq=4351 frame=99
//! ```

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU64, Ordering};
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
/// Whether the GPU-write overlap watch is on (`VICTORY_GPU_WRITE_WATCH` set
/// and not `0`). Independent of [`ARM_ENV`] and of the CPU write trap.
pub const GPU_ENV: &str = "VICTORY_GPU_WRITE_WATCH";
/// GPU overlap lines printed per boot.
pub const MAX_GPU_REPORTS: usize = 96;

/// Separate report budget for overlaps of **primary** (placed-heap) tails.
///
/// Cycle 84: `c84-armed1` spent the whole shared [`MAX_GPU_REPORTS`] budget on
/// 96 conservative render-target hits of secondary resource tails by frame
/// 914, so a later placed-heap hit (the only kind that can explain the frame
/// arena fault) would have been silenced. Primary hits now never compete with
/// secondary ones.
pub const MAX_PRIMARY_GPU_REPORTS: usize = 96;
/// GPU overlaps waiting for the completion poll that reads their `after` bytes.
const GPU_PENDING_LIMIT: usize = 256;

/// A guest address is treated as a pointer while its high dword is this small
/// (every address this process maps is below 4 TiB).
const ADDRESS_HIGH_LIMIT: u64 = 0x100;

/// One remembered tail.
struct Tail {
    /// Whether the tail came from a placed heap (never evicted).
    primary: bool,
    /// The base of the placed range this tail belongs to, for its page index.
    range_base: u64,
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
    fn new(primary: bool, range_base: u64, snapshot: [u8; TAIL as usize]) -> Self {
        Self {
            primary,
            range_base,
            snapshot,
            pending: None,
            frame: 0,
            born: false,
            reported: false,
        }
    }
}

/// One GPU write destination that overlapped a remembered tail at record time.
struct GpuHit {
    /// The D3D12 call that recorded the write.
    op: &'static str,
    /// The destination guest address.
    address: u64,
    /// The destination byte length.
    len: u64,
    /// The overlapped tail's start.
    tail: u64,
    /// The tail's block index inside its placed range.
    page: u64,
    /// The destination extent was shaped conservatively, not derived exactly.
    conservative: bool,
    /// The overlapped tail belongs to a placed descriptor heap.
    primary: bool,
    /// The tail's bytes when the write was recorded.
    before: [u8; TAIL as usize],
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
    /// GPU overlaps waiting for the completion poll that reads their `after`.
    gpu_pending: VecDeque<GpuHit>,
    /// `(operation, destination page)` pairs already reported.
    gpu_seen: BTreeSet<(&'static str, u64)>,
    /// GPU overlap lines printed.
    gpu_reports: u64,
    /// Of those, lines for primary (placed-heap) tails.
    gpu_primary_reports: u64,
    /// GPU overlaps dropped at the pending/report caps.
    gpu_refused: u64,
    /// The most recent GPU overlap line (diagnostics and tests).
    gpu_last: Option<String>,
}

/// The armed switch, parsed once unless a test forces it.
static ARMED: OnceLock<bool> = OnceLock::new();
/// Test override: -1 follows the environment, 0 off, 1 on.
static FORCED: AtomicI8 = AtomicI8::new(-1);
/// The GPU-write watch switch, parsed once unless a test forces it.
static GPU_ARMED: OnceLock<bool> = OnceLock::new();
/// GPU test override: -1 follows the environment, 0 off, 1 on.
static GPU_FORCED: AtomicI8 = AtomicI8::new(-1);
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

/// Whether the GPU-write overlap watch is armed for this process.
///
/// Independent of [`enabled`] and of the CPU write trap: it only needs the
/// remembered tails, which [`register_range`] adds while either watch is on.
/// The disarmed answer is one cached `bool`.
pub fn gpu_watch_enabled() -> bool {
    match GPU_FORCED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => *GPU_ARMED.get_or_init(|| {
            std::env::var_os(GPU_ENV).is_some_and(|value| {
                let value = value.to_string_lossy();
                !value.is_empty() && value != "0"
            })
        }),
    }
}

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|error| error.into_inner())
}

/// Whether either watch needs the remembered tails.
fn any_enabled() -> bool {
    enabled() || gpu_watch_enabled()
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
    // The trap is independent of the watch: a live-dump address can be armed
    // even when only `VICTORY_TAIL_WRITE_TRAP` is set.
    trap_apply_explicit();
    if !any_enabled() || len < TAIL {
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
        if primary && linked(&snapshot) {
            // A record that is already linked when its range appears.
            trap_arm(start);
        }
        state.tails.insert(start, Tail::new(primary, base, snapshot));
        state.registered = state.registered.saturating_add(1);
    }
}

/// Remembers a placed heap's guest range (never evicted by resource ranges).
pub fn register_placed(base: u64, len: u64) {
    // One line per boot: it proves the opt-in reached the guest and whether
    // the C82 write trap is on, before any tail change is seen.
    if enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                target: "victory_tail_watch",
                base = format_args!("{base:#x}"),
                len,
                trap = trap_enabled(),
                "tail_watch_armed"
            );
        });
    }
    // The GPU-write watch has its own one-line proof so an armed boot grep
    // finds it without the CPU watch being on.
    if gpu_watch_enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                target: "victory_tail_watch",
                base = format_args!("{base:#x}"),
                len,
                "gpu_write_watch_armed"
            );
        });
    }
    register_range(base, len, true);
}

/// Remembers a resource's guest range (evictable when the cap is reached).
pub fn register_resource(base: u64, len: u64) {
    register_range(base, len, false);
}

/// Forgets every tail inside `[base, base + len)` when its backing goes away,
/// so a completion poll never reads a released range.
pub fn unregister(base: u64, len: u64) {
    if !any_enabled() || len == 0 {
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
        trap_disarm(start);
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

/// Reports a GPU write destination that overlaps a remembered tail.
///
/// Called **before** the write is submitted (the GPU has not run it yet), so
/// the report is completed at the next completion poll, where the `after`
/// bytes are readable. The destination is the guest-address range the operation
/// will write; `op` names the D3D12 call.
///
/// Once per distinct `(op, destination page)`, bounded by
/// [`MAX_GPU_REPORTS`]; nothing is allocated or locked when the watch is off.
/// Returns the number of distinct page overlaps newly recorded.
pub fn note_gpu_write(op: &'static str, address: u64, len: u64) -> u64 {
    note_gpu_write_shaped(op, address, len, false)
}

/// [`note_gpu_write`] with an explicit `conservative` flag: the destination
/// extent was shaped from the resource's format and pitch rather than derived
/// exactly (a texture box), so the overlap is a *candidate*, not proof of a
/// byte-level touch.
pub fn note_gpu_write_shaped(
    op: &'static str,
    address: u64,
    len: u64,
    conservative: bool,
) -> u64 {
    if !gpu_watch_enabled() || len == 0 {
        return 0;
    }
    let Some(end) = address.checked_add(len) else {
        return 0;
    };
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return 0;
    };
    let first = address.saturating_sub(TAIL - 1);
    let overlaps: Vec<(u64, u64, [u8; TAIL as usize], bool)> = state
        .tails
        .range(first..end)
        .filter(|(start, _)| **start < end && address < start.saturating_add(TAIL))
        .map(|(&start, tail)| (start, tail.range_base, tail.snapshot, tail.primary))
        .collect();
    let mut recorded = 0;
    for (start, range_base, before, primary) in overlaps {
        let page = start & !(BLOCK - 1);
        if !state.gpu_seen.insert((op, page)) {
            continue;
        }
        // A primary hit may exceed the pending limit by its own report budget;
        // a flood of secondary hits never crowds it out.
        let limit = if primary {
            GPU_PENDING_LIMIT + MAX_PRIMARY_GPU_REPORTS
        } else {
            GPU_PENDING_LIMIT
        };
        if state.gpu_pending.len() >= limit {
            state.gpu_refused = state.gpu_refused.saturating_add(1);
            continue;
        }
        let index = (start - range_base) / BLOCK;
        state.gpu_pending.push_back(GpuHit {
            op,
            address,
            len,
            tail: start,
            page: index,
            conservative,
            primary,
            before,
        });
        recorded += 1;
    }
    recorded
}

/// Whether a GPU write must be refused because it would touch a placed
/// descriptor-heap page trailer.
///
/// Descriptor-heap backing is CPU-written descriptor storage and the title's
/// frame-arena pages; no GPU operation is supposed to write it. A destination
/// that overlaps a **primary** (placed-heap) tail is the aliasing shape the
/// live frame-arena corruption shows, so the caller refuses it by name instead of
/// submitting the write. Secondary (title-address resource) tails are reported
/// by [`note_gpu_write`] but not refused: a resource may legitimately span its
/// own 64 KiB blocks.
///
/// Returns the overlapped tail address, or `None` when clear or disarmed. The
/// disarmed path is one cached `bool` and no allocation.
pub fn gpu_write_guard(_op: &'static str, address: u64, len: u64) -> Option<u64> {
    if !gpu_watch_enabled() || len == 0 {
        return None;
    }
    let end = address.checked_add(len)?;
    let guard = state();
    let state = guard.as_ref()?;
    let first = address.saturating_sub(TAIL - 1);
    state
        .tails
        .range(first..end)
        .find(|(start, tail)| {
            tail.primary && **start < end && address < start.saturating_add(TAIL)
        })
        .map(|(&start, _)| start)
}

/// Completes the GPU overlaps recorded since the last poll and prints them.
///
/// Runs inside the same completion poll the CPU watch uses; independent of
/// [`enabled`], so `VICTORY_GPU_WRITE_WATCH=1` alone reports. `sequence` is the
/// completion value that proves the submissions recorded so far retired.
fn gpu_flush(sequence: u64) {
    if !gpu_watch_enabled() {
        return;
    }
    let frame = crate::frame::current();
    let mut guard = state();
    let Some(state) = guard.as_mut() else {
        return;
    };
    state.last_seq = sequence;
    let pending: Vec<GpuHit> = state.gpu_pending.drain(..).collect();
    let mut lines = Vec::new();
    for hit in pending {
        let full = if hit.primary {
            state.gpu_primary_reports >= MAX_PRIMARY_GPU_REPORTS as u64
        } else {
            state.gpu_reports - state.gpu_primary_reports >= MAX_GPU_REPORTS as u64
        };
        if full {
            state.gpu_refused = state.gpu_refused.saturating_add(1);
            continue;
        }
        let after = if state.tails.contains_key(&hit.tail) {
            read_tail(hit.tail)
        } else {
            hit.before
        };
        state.gpu_reports = state.gpu_reports.saturating_add(1);
        if hit.primary {
            state.gpu_primary_reports = state.gpu_primary_reports.saturating_add(1);
        }
        let block = hit.tail & !(BLOCK - 1);
        let text = format!(
            "gpu_write_overlap op={} at={:#x} len={:#x} tail={:#x} page={} block={block:#x} conservative={} primary={} before={} after={} seq={sequence} frame={frame}",
            hit.op,
            hit.address,
            hit.len,
            hit.tail,
            hit.page,
            u8::from(hit.conservative),
            u8::from(hit.primary),
            hex(&hit.before),
            hex(&after),
        );
        state.gpu_last = Some(text.clone());
        lines.push(text);
    }
    drop(guard);
    for line in lines {
        emit(line);
    }
}

/// The most recent GPU overlap line, if any (diagnostics and tests).
pub fn last_gpu_report() -> Option<String> {
    state().as_ref().and_then(|state| state.gpu_last.clone())
}

/// `(reports, pending, refused)` for the GPU-write watch (tests/diagnostics).
pub fn gpu_summary() -> (u64, u64, u64) {
    let mut guard = state();
    match guard.as_mut() {
        Some(state) => (
            state.gpu_reports,
            state.gpu_pending.len() as u64,
            state.gpu_refused,
        ),
        None => (0, 0, 0),
    }
}

/// Re-reads every remembered tail at a completion poll.
///
/// A change with no host site is the title's own write: an ordinary record
/// birth/update when it stays a plausible linked node, a corruption when it
/// does not. `sequence` is the completion value that proves what ran.
pub fn poll(sequence: u64) {
    trap_apply_explicit();
    gpu_flush(sequence);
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
            if tail.primary && linked(&now) {
                // A new live linked node: a candidate for the write trap.
                trap_arm(start);
            }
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
            // An ordinary record update: keep the live node at the fresh end
            // of the trap's FIFO so its next write is the one caught.
            trap_arm(start);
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
    // The trap's hits and a periodic guard summary are printed here, on a
    // normal thread, so they reach the log even when no fault dump runs.
    // The same poll completes the faults committed since the last one and
    // re-arms their pages.
    trap_finalize();
    trap_log_new();
    trap_periodic_summary();
}

/// Answers a fatal guest fault from the remembered tails.
///
/// Prints every unreported change (bounded by [`MAX_REPORTS`]) and the summary,
/// so a watch armed but never reached by [`poll`] still says what it saw.
pub fn fault_dump(at: u64) {
    // The trap's ring answers first, even when the watch alone is off.
    trap_fault_dump(at);
    // The GPU watch's pending overlaps are completed even when the CPU watch
    // is off, so an armed GPU-only boot still names its writer at the fault.
    if gpu_watch_enabled() {
        let sequence = state().as_ref().map_or(0, |state| state.last_seq);
        gpu_flush(sequence);
    }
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
    // C82: a freed range must not stay read-only.
    trap_disarm_all();
}

/// Forces the watch on or off and forgets every tail (tests in this crate).
#[cfg(test)]
pub(crate) fn reset_for_tests(on: bool) {
    FORCED.store(if on { 1 } else { 0 }, Ordering::Relaxed);
    reset();
}

/// Forces the GPU-write watch on or off (tests and diagnostics; the
/// environment form is [`GPU_ENV`]). Call [`reset`] to forget the tails.
#[doc(hidden)]
pub fn gpu_force(on: bool) {
    GPU_FORCED.store(if on { 1 } else { 0 }, Ordering::Relaxed);
}

// --- C82: the opt-in write trap -------------------------------------------

/// Whether the tail write trap is on (`VICTORY_TAIL_WRITE_TRAP` set and not
/// `0`). Independent of [`ARM_ENV`].
pub const TRAP_ENV: &str = "VICTORY_TAIL_WRITE_TRAP";
/// Diagnostic input: tail addresses (hex, comma separated) to arm explicitly,
/// from a live dump. Never a tracked title address.
pub const TRAP_AT_ENV: &str = "VICTORY_TAIL_WRITE_TRAP_AT";
/// Tails protected at once. The crash node is a live list head the title
/// revisits every second or so; births churn the FIFO at ~13/s, so a
/// 16-entry set evicts it before the corrupting write. 256 keeps a node
/// touched in the last ~20 s guarded; the measured fault rate is low enough
/// that this costs one protection pass only on polls that faulted.
pub const MAX_ARMED: usize = 256;
/// Completed trap hits kept for the fault dump.
pub const TRAP_RING: usize = 256;
/// Faults a handler may commit between two polls.
const TRAP_PENDING_LIMIT: usize = 64;
/// The protection granularity the handler guards.
const TRAP_PAGE: u64 = 0x1000;
/// The widest store the handler assumes when judging an overlap: tails are
/// written with scalar or 16-byte stores, and a wider assumption would call
/// a nearby write a tail hit.
const TRAP_STORE: u64 = 16;

/// One completed trap hit: the instruction, the bytes before and after, and
/// who wrote them.
#[derive(Clone)]
pub struct TrapHit {
    /// The armed tail the write overlapped (0: the page, not the tail).
    pub tail: u64,
    /// The faulting instruction.
    pub rip: u64,
    /// The first stack word at the fault (a return address in practice).
    pub caller: u64,
    /// The accessed address from the exception record.
    pub address: u64,
    /// The tail before the store.
    pub before: [u8; TAIL as usize],
    /// The tail after the store.
    pub after: [u8; TAIL as usize],
    /// The writing thread.
    pub thread: u32,
    /// Trap sequence number (one per fault).
    pub sequence: u64,
}

/// What a trapped write was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapKind {
    /// The trap is off.
    Disabled,
    /// A write inside an armed tail.
    Tail,
    /// A write on an armed page but outside every tail there.
    Outside,
    /// A write on a page the trap does not guard.
    NotWatched,
}

/// Armed tails in an order the handler can read without a lock (0: empty).
static ARMED_AT: [AtomicU64; MAX_ARMED] = [const { AtomicU64::new(0) }; MAX_ARMED];
/// Tail-write faults seen inside an armed tail.
static TRAP_HITS: AtomicU64 = AtomicU64::new(0);
/// Page faults dropped as writes outside every tail on the page.
static TRAP_FALSE: AtomicU64 = AtomicU64::new(0);
/// Single-step exceptions that re-armed a page.
static TRAP_REARMS: AtomicU64 = AtomicU64::new(0);
/// Hits lost because the ring or the recording lock was unavailable.
static TRAP_DROPS: AtomicU64 = AtomicU64::new(0);
/// Page-protection calls that failed.
static TRAP_GUARD_FAILS: AtomicU64 = AtomicU64::new(0);
/// One `tail_trap_armed` line per boot.
static TRAP_ARM_LOGGED: AtomicBool = AtomicBool::new(false);
/// A hit waits in the ring for the next poll to print it.
static TRAP_NEW: AtomicBool = AtomicBool::new(false);
/// The highest hit sequence already printed.
static TRAP_LOGGED_SEQ: AtomicU64 = AtomicU64::new(0);
/// Polls seen, for a bounded periodic summary.
static TRAP_POLLS: AtomicU64 = AtomicU64::new(0);
/// Tails currently armed (mirrors `TrapState::tails`).
static TRAP_ARMED_N: AtomicU64 = AtomicU64::new(0);
/// Trap sequence numbers.
static TRAP_SEQ: AtomicU64 = AtomicU64::new(0);
/// Faults committed by the handler and waiting for the next poll to read
/// their `after` bytes. Bounded; the handler only `try_lock`s it.
#[derive(Clone)]
struct PendingHit {
    tail: u64,
    rip: u64,
    caller: u64,
    address: u64,
    before: [u8; TAIL as usize],
    thread: u32,
    sequence: u64,
}
/// Faults recorded since the last poll.
static TRAP_PENDING: Mutex<Vec<PendingHit>> = Mutex::new(Vec::new());
/// Pending faults dropped because the list was full or busy.
static TRAP_PENDING_DROPS: AtomicU64 = AtomicU64::new(0);
/// Completed poll/write cycles that re-armed the armed set.
static TRAP_CYCLES: AtomicU64 = AtomicU64::new(0);
/// Every watched write fault, and the count at the last re-arm pass.
static TRAP_FAULT_SEQ: AtomicU64 = AtomicU64::new(0);
static TRAP_REARMED_FAULTS: AtomicU64 = AtomicU64::new(0);

/// The armed set and its FIFO order (`Mutex` only on normal threads; the
/// handler never takes it).
#[derive(Default)]
struct TrapState {
    /// Tail start -> its page.
    tails: BTreeMap<u64, u64>,
    /// Page -> tails armed on it.
    pages: BTreeMap<u64, u32>,
    /// Arm order, oldest first.
    order: VecDeque<u64>,
    /// Tails refused because their page already holds one.
    refused: u64,
    /// Tails evicted at the cap.
    evicted: u64,
}

static TRAP_STATE: Mutex<Option<TrapState>> = Mutex::new(None);
static TRAP_RING_LOCK: Mutex<VecDeque<TrapHit>> = Mutex::new(VecDeque::new());
static TRAP_ARMED: OnceLock<bool> = OnceLock::new();
static TRAP_FORCED: AtomicI8 = AtomicI8::new(-1);

fn trap_state() -> MutexGuard<'static, Option<TrapState>> {
    TRAP_STATE.lock().unwrap_or_else(|error| error.into_inner())
}

fn trap_ring() -> MutexGuard<'static, VecDeque<TrapHit>> {
    TRAP_RING_LOCK.lock().unwrap_or_else(|error| error.into_inner())
}

/// Whether the tail write trap is armed for this process.
///
/// The first `true` also installs the vectored handler (Windows) and applies
/// the live-dump addresses. The disarmed answer is a cached `bool`.
pub fn trap_enabled() -> bool {
    let on = match TRAP_FORCED.load(Ordering::Relaxed) {
        0 => false,
        1 => true,
        _ => *TRAP_ARMED.get_or_init(|| {
            std::env::var_os(TRAP_ENV).is_some_and(|value| {
                let value = value.to_string_lossy();
                !value.is_empty() && value != "0"
            })
        }),
    };
    if on {
        #[cfg(all(windows, target_arch = "x86_64"))]
        install_trap_handler();
    }
    on
}

/// A page number's base.
fn page_of(at: u64) -> u64 {
    at & !(TRAP_PAGE - 1)
}

/// Whether a page is committed (and readable): a tail whose page is gone is
/// not armed.
fn page_committed(page: u64) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let read = unsafe {
            VirtualQuery(page as *const _, &mut info, std::mem::size_of_val(&info))
        };
        return read != 0 && info.State == MEM_COMMIT;
    }
    #[cfg(not(windows))]
    {
        let _ = page;
        true
    }
}

/// Whether `page` is currently guarded by an armed tail.
#[cfg(all(windows, target_arch = "x86_64"))]
fn page_armed(page: u64) -> bool {
    ARMED_AT
        .iter()
        .any(|slot| {
            let at = slot.load(Ordering::Relaxed);
            at != 0 && page_of(at) == page
        })
}

/// Makes a page read-only (the guard). Returns whether it is guarded now.
fn protect_page(page: u64) -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        let mut old = 0;
        // SAFETY: a page of this process; only its protection changes.
        let ok = unsafe {
            VirtualProtect(
                page as *const _,
                TRAP_PAGE as usize,
                PAGE_READONLY,
                &mut old,
            )
        };
        return ok != 0;
    }
    #[cfg(not(windows))]
    {
        let _ = page;
        true
    }
}

/// Gives a page back its write access.
fn unprotect_page(page: u64) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
        let mut old = 0;
        // SAFETY: a page of this process; only its protection changes.
        unsafe {
            VirtualProtect(
                page as *const _,
                TRAP_PAGE as usize,
                PAGE_READWRITE,
                &mut old,
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = page;
    }
}

/// Reads the first stack word, a return address in practice. Faulting on it
/// would be worse than an unknown answer, so the page is checked first.
fn read_caller(rsp: u64) -> u64 {
    if rsp == 0 || !page_committed(page_of(rsp)) {
        return 0;
    }
    // SAFETY: the page was committed; the stack stays mapped while the fault
    // is dispatched on this thread.
    unsafe { (rsp as *const u64).read_unaligned() }
}

fn next_trap_sequence() -> u64 {
    TRAP_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

fn trap_thread_id() -> u32 {
    #[cfg(windows)]
    {
        // SAFETY: a plain query.
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
    }
    #[cfg(not(windows))]
    {
        use std::cell::Cell;
        thread_local! {
            static ID: Cell<u32> = const { Cell::new(0) };
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        ID.with(|id| {
            if id.get() == 0 {
                id.set(NEXT.fetch_add(1, Ordering::Relaxed) as u32);
            }
            id.get()
        })
    }
}

/// Takes a free handler slot for `at`. Called under [`TRAP_STATE`].
fn set_armed_slot(at: u64) {
    for slot in ARMED_AT.iter() {
        if slot
            .compare_exchange(0, at, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
    }
}

/// Clears `at`'s handler slot. Called under [`TRAP_STATE`].
fn clear_armed_slot(at: u64) {
    for slot in ARMED_AT.iter() {
        if slot
            .compare_exchange(at, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
    }
}

/// Arms one tail: a small bounded set of live linked nodes, one per 4 KiB
/// page, oldest evicted first. Returns whether the tail is armed now.
///
/// Called with the watch's state lock held (registration and completion
/// polls); the trap's own lock is taken inside. When disarmed this is one
/// cached boolean.
pub fn trap_arm(at: u64) -> bool {
    if at == 0 || !trap_enabled() {
        return false;
    }
    let page = page_of(at);
    if !page_committed(page) {
        return false;
    }
    let mut guard = trap_state();
    let state = guard.get_or_insert_with(TrapState::default);
    if state.tails.contains_key(&at) {
        // Still live: keep it at the fresh end of the FIFO.
        state.order.retain(|&tail| tail != at);
        state.order.push_back(at);
        return true;
    }
    if state.pages.contains_key(&page) {
        // The page already holds a guarded tail: the page guard is shared.
        state.refused = state.refused.saturating_add(1);
        return false;
    }
    while state.tails.len() >= MAX_ARMED {
        let Some(victim) = state.order.pop_front() else {
            break;
        };
        let Some(vpage) = state.tails.remove(&victim) else {
            continue;
        };
        // Write access first: a stale fault handler that still finds the
        // slot set retries a writable page instead of dying on a page
        // nobody guards.
        let left = state.pages.get_mut(&vpage).map(|count| {
            *count = count.saturating_sub(1);
            *count
        });
        if left == Some(0) {
            state.pages.remove(&vpage);
            unprotect_page(vpage);
        }
        clear_armed_slot(victim);
        state.evicted = state.evicted.saturating_add(1);
    }
    // Publish the slot before the protection: a fault taken as soon as the
    // page is read-only must find its tail.
    state.tails.insert(at, page);
    *state.pages.entry(page).or_insert(0) += 1;
    state.order.push_back(at);
    set_armed_slot(at);
    if !protect_page(page) {
        clear_armed_slot(at);
        state.tails.remove(&at);
        if let Some(count) = state.pages.get_mut(&page) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.pages.remove(&page);
            }
        }
        state.refused = state.refused.saturating_add(1);
        let failed = TRAP_GUARD_FAILS.fetch_add(1, Ordering::Relaxed) + 1;
        if failed <= 4 {
            emit(format!(
                "tail_trap_guard_failed at={at:#x} page={page:#x} attempt={failed}"
            ));
        }
        return false;
    }
    let armed = state.tails.len();
    if !TRAP_ARM_LOGGED.swap(true, Ordering::AcqRel) {
        emit(format!(
            "tail_trap_armed at={at:#x} page={page:#x} armed={armed}"
        ));
    }
    TRAP_ARMED_N.store(state.tails.len() as u64, Ordering::Relaxed);
    true
}

/// Disarms one tail, giving its page write access when it holds no other.
fn trap_disarm(at: u64) {
    if !trap_enabled() {
        return;
    }
    let mut guard = trap_state();
    let Some(state) = guard.as_mut() else {
        return;
    };
    let Some(page) = state.tails.remove(&at) else {
        return;
    };
    state.order.retain(|&tail| tail != at);
    let left = state.pages.get_mut(&page).map(|count| {
        *count = count.saturating_sub(1);
        *count
    });
    if left == Some(0) {
        state.pages.remove(&page);
        unprotect_page(page);
    }
    clear_armed_slot(at);
    TRAP_ARMED_N.store(state.tails.len() as u64, Ordering::Relaxed);
}

/// Disarms every tail (a watch reset or a test).
pub fn trap_disarm_all() {
    let mut guard = trap_state();
    let Some(state) = guard.take() else {
        return;
    };
    for page in state.pages.keys() {
        unprotect_page(*page);
    }
    for slot in ARMED_AT.iter() {
        slot.store(0, Ordering::Release);
    }
    TRAP_ARMED_N.store(0, Ordering::Relaxed);
}

/// Applies `VICTORY_TAIL_WRITE_TRAP_AT` (live-dump tail addresses): parsed
/// once, armed again whenever an eviction drops one.
///
/// The input is diagnostic only; nothing about a title address is in the
/// binary.
fn trap_apply_explicit() {
    if !trap_enabled() {
        return;
    }
    static LIST: OnceLock<Vec<u64>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let Some(value) = std::env::var_os(TRAP_AT_ENV) else {
            return Vec::new();
        };
        let value = value.to_string_lossy();
        value
            .split(',')
            .filter_map(|part| {
                u64::from_str_radix(part.trim().trim_start_matches("0x"), 16).ok()
            })
            .collect()
    });
    for &at in list {
        if at == 0 {
            continue;
        }
        if !ARMED_AT
            .iter()
            .any(|slot| slot.load(Ordering::Relaxed) == at)
        {
            let _ = trap_arm(at);
        }
    }
}

/// Records a write fault on an armed page, before the store runs.
///
/// `len` is the width the caller assumes for the instruction (the handler
/// uses [`TRAP_STORE`]). Returns [`TrapKind::Tail`] for a write inside an
/// armed tail, [`TrapKind::Outside`] for one elsewhere on the page and
/// [`TrapKind::NotWatched`] for a page no tail guards.
///
/// The record is committed to the bounded pending list; the next completion
/// poll reads the `after` bytes and re-arms the page. The caller gives the
/// page write access and lets the instruction retry exactly once.
pub fn trap_write(rip: u64, address: u64, len: u64) -> TrapKind {
    trap_write_frame(rip, address, len, 0)
}

/// [`trap_write`], also capturing the first stack word at `rsp` (the handler
/// passes the faulting context's `Rsp`).
pub fn trap_write_frame(rip: u64, address: u64, len: u64, rsp: u64) -> TrapKind {
    if !trap_enabled() {
        return TrapKind::Disabled;
    }
    let page = page_of(address);
    let mut watched = false;
    let mut tail = 0u64;
    for slot in ARMED_AT.iter() {
        let at = slot.load(Ordering::Relaxed);
        if at == 0 || page_of(at) != page {
            continue;
        }
        watched = true;
        let tail_end = at.saturating_add(TAIL);
        let write_end = address.saturating_add(len.max(1));
        if address < tail_end && at < write_end {
            tail = at;
            break;
        }
    }
    if !watched {
        return TrapKind::NotWatched;
    }
    TRAP_FAULT_SEQ.fetch_add(1, Ordering::Relaxed);
    let pending = PendingHit {
        tail,
        rip,
        caller: read_caller(rsp),
        address,
        before: if tail != 0 {
            read_tail(tail)
        } else {
            [0u8; TAIL as usize]
        },
        thread: trap_thread_id(),
        sequence: next_trap_sequence(),
    };
    let mut stored = false;
    if let Ok(mut list) = TRAP_PENDING.try_lock() {
        if list.len() < TRAP_PENDING_LIMIT {
            list.push(pending);
            stored = true;
        }
    }
    if !stored {
        TRAP_PENDING_DROPS.fetch_add(1, Ordering::Relaxed);
    }
    if tail != 0 {
        TRAP_HITS.fetch_add(1, Ordering::Relaxed);
        TrapKind::Tail
    } else {
        TRAP_FALSE.fetch_add(1, Ordering::Relaxed);
        TrapKind::Outside
    }
}

/// Completes the faults committed since the last poll and re-arms every
/// guarded page.
///
/// Under Rosetta the trap flag does not deliver `EXCEPTION_SINGLE_STEP`
/// (measured: `re_arms=0` with the trap-flag resume), so the guard cannot
/// re-arm from the handler. This runs on the completion poll's normal
/// thread: it reads each trapped tail's current `after` bytes, pushes a ring
/// entry, and protects every armed page again — one bounded pass, no spin.
pub fn trap_finalize() {
    if !trap_enabled() {
        return;
    }
    let pending: Vec<PendingHit> = match TRAP_PENDING.try_lock() {
        Ok(mut list) => std::mem::take(&mut *list),
        Err(_) => return,
    };
    if !pending.is_empty() {
        let hits: Vec<TrapHit> = pending
            .into_iter()
            .filter(|pending| pending.tail != 0)
            .map(|pending| {
                let after = if page_committed(page_of(pending.tail)) {
                    read_tail(pending.tail)
                } else {
                    pending.before
                };
                TrapHit {
                    tail: pending.tail,
                    rip: pending.rip,
                    caller: pending.caller,
                    address: pending.address,
                    before: pending.before,
                    after,
                    thread: pending.thread,
                    sequence: pending.sequence,
                }
            })
            .collect();
        match TRAP_RING_LOCK.try_lock() {
            Ok(mut ring) => {
                for hit in hits {
                    if ring.len() == TRAP_RING {
                        ring.pop_front();
                    }
                    ring.push_back(hit);
                }
                TRAP_NEW.store(true, Ordering::Release);
            }
            Err(_) => {
                TRAP_DROPS.fetch_add(hits.len() as u64, Ordering::Relaxed);
            }
        }
    }
    let faults = TRAP_FAULT_SEQ.load(Ordering::Acquire);
    if faults != TRAP_REARMED_FAULTS.load(Ordering::Acquire)
        && let Ok(guard) = TRAP_STATE.try_lock()
        && let Some(state) = guard.as_ref()
        && !state.pages.is_empty()
    {
        for page in state.pages.keys() {
            if protect_page(*page) {
                TRAP_REARMS.fetch_add(1, Ordering::Relaxed);
            }
        }
        TRAP_CYCLES.fetch_add(1, Ordering::Relaxed);
        TRAP_REARMED_FAULTS.store(faults, Ordering::Release);
    }
}

/// Prints the trap's ring entries for the fault page `at` and the summary.
///
/// A ring entry is relevant when its armed tail shares `at`'s 4 KiB page or
/// its `[accessed, +TAIL)` range overlaps `at`. Bounded to eight entries and
/// two lines plus the summary; takes only `try_lock`.
fn trap_fault_dump(at: u64) {
    if !trap_enabled() {
        return;
    }
    trap_finalize();
    let page = page_of(at);
    let hits: Vec<TrapHit> = match TRAP_RING_LOCK.try_lock() {
        Ok(ring) => ring
            .iter()
            .filter(|hit| {
                let tail_end = hit.tail.saturating_add(TAIL);
                let at_end = at.saturating_add(TAIL);
                page_of(hit.tail) == page
                    || (hit.address < at_end && at < tail_end)
                    || hit.address.saturating_add(TRAP_STORE) > at && hit.address < at_end
            })
            .rev()
            .take(8)
            .cloned()
            .collect(),
        Err(_) => Vec::new(),
    };
    let ring_len = match TRAP_RING_LOCK.try_lock() {
        Ok(ring) => ring.len(),
        Err(_) => 0,
    };
    let armed = TRAP_ARMED_N.load(Ordering::Relaxed);
    let refused = match TRAP_STATE.try_lock() {
        Ok(guard) => guard.as_ref().map_or(0, |state| state.refused),
        Err(_) => 0,
    };
    let summary = format!(
        "tail_write_trap_fault at={at:#x} armed={armed} hits={} false={} re_arms={} cycles={} dropped={} pending_drops={} refused={refused} guard_fails={} ring={ring_len}",
        TRAP_HITS.load(Ordering::Relaxed),
        TRAP_FALSE.load(Ordering::Relaxed),
        TRAP_REARMS.load(Ordering::Relaxed),
        TRAP_CYCLES.load(Ordering::Relaxed),
        TRAP_DROPS.load(Ordering::Relaxed),
        TRAP_PENDING_DROPS.load(Ordering::Relaxed),
        TRAP_GUARD_FAILS.load(Ordering::Relaxed),
    );
    let mut lines = Vec::new();
    for hit in hits.iter().rev() {
        lines.push(format!(
            "tail_write_trap at={:#x} rip={:#x} ret={:#x} thread={} seq={} before={} after={}",
            hit.tail,
            hit.rip,
            hit.caller,
            hit.thread,
            hit.sequence,
            hex(&hit.before),
            hex(&hit.after),
        ));
    }
    drop(hits);
    for line in lines {
        emit(line);
    }
    emit(summary);
}

/// Prints the hits recorded since the last poll (normal thread: safe to
/// take the ring lock). Bounded to the ring's size, so one poll cannot flood
/// the log.
fn trap_log_new() {
    if !trap_enabled() || !TRAP_NEW.swap(false, Ordering::AcqRel) {
        return;
    }
    let last = TRAP_LOGGED_SEQ.load(Ordering::Acquire);
    let mut lines = Vec::new();
    let mut highest = last;
    if let Ok(ring) = TRAP_RING_LOCK.lock() {
        for hit in ring.iter().filter(|hit| hit.sequence > last) {
            highest = highest.max(hit.sequence);
            lines.push(format!(
                "tail_write_trap at={:#x} rip={:#x} ret={:#x} thread={} seq={} before={} after={}",
                hit.tail,
                hit.rip,
                hit.caller,
                hit.thread,
                hit.sequence,
                hex(&hit.before),
                hex(&hit.after),
            ));
        }
    }
    TRAP_LOGGED_SEQ.store(highest, Ordering::Release);
    for line in lines {
        emit(line);
    }
}

/// Prints the trap summary every [`TRAP_SUMMARY_EVERY`] polls, so a boot
/// that never reaches the fault dump still says whether the guard engaged.
fn trap_periodic_summary() {
    const TRAP_SUMMARY_EVERY: u64 = 2048;
    if !trap_enabled() {
        return;
    }
    let polls = TRAP_POLLS.fetch_add(1, Ordering::Relaxed) + 1;
    if !polls.is_multiple_of(TRAP_SUMMARY_EVERY) {
        return;
    }
    let armed = TRAP_ARMED_N.load(Ordering::Relaxed);
    let refused = match TRAP_STATE.try_lock() {
        Ok(guard) => guard.as_ref().map_or(0, |state| state.refused),
        Err(_) => 0,
    };
    let ring = TRAP_RING_LOCK.try_lock().map_or(0, |ring| ring.len());
    emit(format!(
        "tail_write_trap_summary polls={polls} armed={armed} hits={} false={} re_arms={} cycles={} dropped={} pending_drops={} refused={refused} guard_fails={} ring={ring}",
        TRAP_HITS.load(Ordering::Relaxed),
        TRAP_FALSE.load(Ordering::Relaxed),
        TRAP_REARMS.load(Ordering::Relaxed),
        TRAP_CYCLES.load(Ordering::Relaxed),
        TRAP_DROPS.load(Ordering::Relaxed),
        TRAP_PENDING_DROPS.load(Ordering::Relaxed),
        TRAP_GUARD_FAILS.load(Ordering::Relaxed),
    ));
}

/// The trap hits whose tail shares `at`'s page (tests and diagnostics).
pub fn trap_hits(at: u64) -> Vec<TrapHit> {
    if !trap_enabled() {
        return Vec::new();
    }
    let page = page_of(at);
    trap_ring()
        .iter()
        .filter(|hit| hit.tail != 0 && page_of(hit.tail) == page)
        .cloned()
        .collect()
}

/// The ring's current length (tests and diagnostics).
pub fn trap_ring_len() -> usize {
    trap_ring().len()
}

/// The trap counters: hits, false hits, re-arms, drops, armed tails.
pub fn trap_summary() -> (u64, u64, u64, u64, u64) {
    (
        TRAP_HITS.load(Ordering::Relaxed),
        TRAP_FALSE.load(Ordering::Relaxed),
        TRAP_REARMS.load(Ordering::Relaxed),
        TRAP_DROPS.load(Ordering::Relaxed),
        TRAP_ARMED_N.load(Ordering::Relaxed),
    )
}

/// Forces the trap on or off and forgets every armed tail (tests and
/// diagnostics; the environment form is [`TRAP_ENV`]).
#[doc(hidden)]
pub fn trap_force(on: bool) {
    TRAP_FORCED.store(if on { 1 } else { 0 }, Ordering::Relaxed);
}

/// Disarms every tail and clears the ring and counters (tests).
#[doc(hidden)]
pub fn trap_reset() {
    trap_disarm_all();
    trap_ring().clear();
    if let Ok(mut pending) = TRAP_PENDING.lock() {
        pending.clear();
    }
    TRAP_HITS.store(0, Ordering::Relaxed);
    TRAP_FALSE.store(0, Ordering::Relaxed);
    TRAP_REARMS.store(0, Ordering::Relaxed);
    TRAP_DROPS.store(0, Ordering::Relaxed);
    TRAP_PENDING_DROPS.store(0, Ordering::Relaxed);
    TRAP_CYCLES.store(0, Ordering::Relaxed);
    TRAP_FAULT_SEQ.store(0, Ordering::Relaxed);
    TRAP_REARMED_FAULTS.store(0, Ordering::Relaxed);
    TRAP_SEQ.store(0, Ordering::Relaxed);
    TRAP_GUARD_FAILS.store(0, Ordering::Relaxed);
    TRAP_ARM_LOGGED.store(false, Ordering::Relaxed);
    TRAP_NEW.store(false, Ordering::Relaxed);
    TRAP_LOGGED_SEQ.store(0, Ordering::Relaxed);
    TRAP_POLLS.store(0, Ordering::Relaxed);
}

/// Installs the vectored handler that records guarded writes and resumes
/// them; the completion poll re-arms the pages and completes the entries.
#[cfg(all(windows, target_arch = "x86_64"))]
fn install_trap_handler() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_trap(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
        const WRITE: usize = 1;
        if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || record.NumberParameters < 2
            || record.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let address = record.ExceptionInformation[1] as u64;
        if !page_armed(page_of(address)) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let rip = context.Rip;
        let rsp = context.Rsp;
        let kind = trap_write_frame(rip, address, TRAP_STORE, rsp);
        if kind == TrapKind::NotWatched {
            // The tail was disarmed between the check above and here: the
            // page is (or is about to be) writable, so retry the store
            // instead of letting an unguarded exception end the process.
            unprotect_page(page_of(address));
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Give the page write access and retry the store exactly once. The
        // next completion poll re-arms it and completes the `after` bytes:
        // Rosetta does not deliver EXCEPTION_SINGLE_STEP for a trap-flag
        // resume, so the re-arm cannot ride the fault.
        unprotect_page(page_of(address));
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only reads the exception and our atomics and
    // changes one page's protection.
    ONCE.call_once(|| unsafe {
        let installed = AddVectoredExceptionHandler(1, Some(on_trap));
        if installed.is_null() {
            emit("tail_trap_handler_failed".to_string());
        }
    });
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
