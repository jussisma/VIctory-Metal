//! C70: a bounded ledger of the guest virtual-address events this runtime
//! makes, so a fatal guest fault can name the mapping that was missing
//! instead of leaving only the fault address.
//!
//! The guest is the Win64 process itself (console memory is unified): every
//! range the title can hand to a buffer, a heap, a descriptor table or a
//! mapped resource is a region of that one address space, created and
//! released by this runtime. `VICTORY_GUEST_VA_TRACE=1` records one line per
//! map/reserve/commit and one per unmap/release/free, in a ring of
//! [`MAX_RECORDS`] records (the oldest dropped and counted), and a
//! `guest_va_ledger` summary line with the totals.
//!
//! Queries are answered from the ring alone, newest first, so a later map at
//! the same address overrides an earlier free and the ring never has to be
//! walked backwards in time:
//!
//! - [`Ledger::query`] answers whether one address is mapped now (and by
//!   which owner and protection), was mapped and released (with the index of
//!   the map and of the release), or was never seen in the retained window.
//! - [`Ledger::history`] returns the last events that touched the address's
//!   page, bounded to [`MAX_HISTORY`] entries.
//! - [`dump_lines`] formats the answer and that history, bounded to
//!   [`MAX_DUMP_LINES`] lines of at most [`MAX_LINE`] characters, for a fatal
//!   guest fault (see [`fault_dump`], reached through the runtime's
//!   unhandled-exception filter) or for `VICTORY_GUEST_VA_PROBE=<hex>`.
//!
//! # Surviving the ring (C80)
//!
//! A boot drops order 200k records while [`MAX_RECORDS`] is 4096, so the ring
//! alone almost never retains the history of the page a late fault lands on.
//! Behind the same switch, [`Ledger`] therefore also keeps a per-page
//! ownership index: every 4 KiB page a record covers gets the last
//! [`PAGE_HISTORY`] transitions that touched it (op, owner, base, length,
//! protection, sequence number and an optional physical-mapping identity).
//! Ranges too large to expand page by page are kept whole in a bounded coarse
//! list, and the index itself is bounded to [`MAX_PAGE_ENTRIES`] pages with
//! oldest-first eviction. [`dump_lines`] answers from the index first, so the
//! faulting page's last writer is named even after the ring has turned over.
//! The whole structure is allocated only when the switch is on.
//!
//! Nothing here carries a title name, an asset path or a title string: only
//! the static owner names this runtime passes and the integer ranges.
//!
//! Off by default. The disarmed path is one cached boolean read per event
//! and allocates and logs nothing; [`Ledger::record_if`] makes that testable
//! without touching the environment.
//!
//! # Line shapes
//!
//! ```text
//! guest_va event=map index=12 base=0x1_0000_0000 len=0x400_0000 prot=0x4 owner=xmem.alloc
//! guest_va_ledger maps=3 reserves=1 commits=2 unmaps=1 releases=0 frees=1 drops=0 cap=4096 retained=8 bytes_mapped=0x4000000 bytes_released=0x0
//! guest_va_probe at=0x1_0004_3c1d8 os=free state=released owner=xmem.alloc protect=0x4 event=91 map_event=88 oldest=0
//! guest_va_dump at=0x1_0004_3c1d8 os=free state=released owner=xmem.alloc protect=0x4 event=91 map_event=88 oldest=0
//! guest_va_dump_history n=1 index=91 op=free base=0x1_0000_0000 len=0x400_0000 prot=0x4 owner=xmem.free
//! ```

use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, LazyLock, Mutex, Once, OnceLock};

/// The ledger's record cap (the oldest record is dropped past it).
pub const MAX_RECORDS: usize = 4096;
/// Events printed for one address's page in a dump or probe answer.
pub const MAX_HISTORY: usize = 32;
/// The granularity of the per-page ownership index (the host's page).
pub const INDEX_PAGE: usize = 4096;
/// Transitions remembered per indexed page, newest replacing the oldest.
pub const PAGE_HISTORY: usize = 4;
/// Indexed pages before the oldest entry is evicted (bounded memory).
pub const MAX_PAGE_ENTRIES: usize = 1 << 15;
/// The largest record expanded into the per-page index; longer ones are kept
/// whole in the coarse list (a multi-GiB reservation would otherwise fill the
/// entire index with its own pages).
pub const MAX_INDEX_PAGES: usize = 4096;
/// Coarse ranges retained for pages the index does not hold.
pub const MAX_COARSE: usize = 1024;
/// Refuse to print a line longer than this; longer ones are shortened.
pub const MAX_LINE: usize = 512;
/// One answer line plus [`MAX_HISTORY`] event lines.
pub const MAX_DUMP_LINES: usize = MAX_HISTORY + 1;
/// Whether the ledger is on (`VICTORY_GUEST_VA_TRACE` set and not `0`/empty).
pub const TRACE_ENV: &str = "VICTORY_GUEST_VA_TRACE";
/// One guest address to answer on demand, in hex with or without `0x`.
pub const PROBE_ENV: &str = "VICTORY_GUEST_VA_PROBE";
/// A page, for the history's containing range.
const PAGE: usize = 4096;

/// Win32 `PAGE_READWRITE`, for records made where the Win32 constants are
/// not in scope.
pub const PAGE_READWRITE: u32 = 0x04;
/// Win32 `PAGE_NOACCESS`.
pub const PAGE_NOACCESS: u32 = 0x01;

/// One ledger event: a mapping appears, or it goes away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// A reservation, mapped nowhere yet.
    Reserve,
    /// A commit inside a reservation (or a fresh reserve+commit).
    Commit,
    /// A range mapped over the address space (a view, an alias, a heap).
    Map,
    /// A reservation or commit returned, without necessarily unmapping.
    Release,
    /// A mapped range returned to no access (a placeholder again).
    Unmap,
    /// A range genuinely freed (an allocation the title owned).
    Free,
}

impl Op {
    /// The line name, stable for grep.
    pub const fn name(self) -> &'static str {
        match self {
            Op::Reserve => "reserve",
            Op::Commit => "commit",
            Op::Map => "map",
            Op::Release => "release",
            Op::Unmap => "unmap",
            Op::Free => "free",
        }
    }

    /// Whether this event makes the range mapped.
    pub const fn is_map(self) -> bool {
        matches!(self, Op::Reserve | Op::Commit | Op::Map)
    }
}

/// One retained ledger record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    /// Monotonic event index (never reused, even after a drop).
    pub index: u64,
    pub op: Op,
    pub base: usize,
    pub len: usize,
    pub protect: u32,
    /// The component that made the call (a static name; never a title
    /// string).
    pub owner: &'static str,
}

impl Record {
    /// Whether `at` lies in `[base, base + len)`. A zero-length record
    /// contains nothing.
    pub const fn contains(&self, at: usize) -> bool {
        self.len != 0 && at >= self.base && at - self.base < self.len
    }

    /// Whether this record overlaps `[base, base + len)`. A zero-length
    /// record is treated as one byte at its base, so a free at an address
    /// with no length still names the address.
    pub const fn overlaps(&self, base: usize, len: usize) -> bool {
        let other = if len == 0 { 1 } else { len };
        let one = if self.len == 0 { 1 } else { self.len };
        self.base < base.saturating_add(other) && base < self.base.saturating_add(one)
    }

    /// The event line, one per record.
    pub fn line(&self) -> String {
        shorten(&format!(
            "guest_va event={} index={} base={:#x} len={:#x} prot={:#x} owner={}",
            self.op.name(),
            self.index,
            self.base,
            self.len,
            self.protect,
            self.owner
        ))
    }
}

/// One event as the per-page index retains it. It is [`Record`] plus an
/// opaque identity for the physical allocation a mapping shows (0 for an
/// ordinary virtual-address event), so two guest addresses backed by one
/// section can be recognised as aliases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    /// Monotonic event index, the same number [`Record::index`] carries.
    pub index: u64,
    pub op: Op,
    pub base: usize,
    pub len: usize,
    pub protect: u32,
    pub owner: &'static str,
    /// Identity of the section a mapping shows; 0 when the event names no
    /// physical backing. Equal values are the same physical bytes.
    pub detail: u64,
}

impl Transition {
    /// Whether `at` lies in this event's range. A zero-length event is
    /// treated as one byte at its base, so a release still names its address.
    pub const fn contains(&self, at: usize) -> bool {
        let len = if self.len == 0 { 1 } else { self.len };
        at >= self.base && at - self.base < len
    }

    /// The history line, one per transition.
    pub fn line(&self) -> String {
        shorten(&format!(
            "guest_va_page_history index={} op={} base={:#x} len={:#x} prot={:#x} owner={} detail={:#x}",
            self.index,
            self.op.name(),
            self.base,
            self.len,
            self.protect,
            self.owner,
            self.detail
        ))
    }
}

impl From<Record> for Transition {
    fn from(record: Record) -> Self {
        Transition {
            index: record.index,
            op: record.op,
            base: record.base,
            len: record.len,
            protect: record.protect,
            owner: record.owner,
            detail: 0,
        }
    }
}

/// The last [`PAGE_HISTORY`] transitions of one 4 KiB page, oldest overwritten
/// first.
#[derive(Clone, Copy, Debug)]
struct PageSlot {
    transitions: [Option<Transition>; PAGE_HISTORY],
    next: usize,
}

impl PageSlot {
    fn new(transition: Transition) -> Self {
        let mut slot = PageSlot {
            transitions: [None; PAGE_HISTORY],
            next: 0,
        };
        slot.push(transition);
        slot
    }

    fn push(&mut self, transition: Transition) {
        self.transitions[self.next] = Some(transition);
        self.next = (self.next + 1) % PAGE_HISTORY;
    }

    /// Newest first, following the write cursor rather than array order (the
    /// fourth write wraps to the front).
    fn newest(&self) -> impl Iterator<Item = Transition> + '_ {
        let next = self.next;
        (0..PAGE_HISTORY).filter_map(move |back| {
            let at = (next + PAGE_HISTORY - 1 - back) % PAGE_HISTORY;
            self.transitions[at]
        })
    }
}

/// What the ring says about one address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaState {
    /// A mapping event is the newest one covering the address.
    Mapped,
    /// A release event is the newest one covering the address, and no map
    /// was retained after it.
    Released,
    /// No retained event touched the address (it may have been mapped and
    /// released before the ring's oldest record).
    Unknown,
}

impl VaState {
    pub const fn name(self) -> &'static str {
        match self {
            VaState::Mapped => "mapped",
            VaState::Released => "released",
            VaState::Unknown => "unknown",
        }
    }
}

/// The ring's answer for one address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaAnswer {
    pub state: VaState,
    /// The newest event covering the address.
    pub event: Option<u64>,
    /// The map that put the address there, when one is still retained.
    pub map_event: Option<u64>,
    /// The map's owner, or the release's when no map is retained.
    pub owner: Option<&'static str>,
    /// The map's protection, or the release's when no map is retained.
    pub protect: Option<u32>,
    /// The oldest retained event index (so an `Unknown` can say how far back
    /// the ring reaches).
    pub oldest: u64,
}

impl VaAnswer {
    /// The answer line, shared by the probe and the dump. `os=` is what the
    /// host's own query says about the address right now, so the ledger can
    /// be read against the address space: `mapped` with `os=free` means
    /// something outside this ledger unmapped the range.
    pub fn line(&self, at: usize) -> String {
        shorten(&format!(
            "guest_va_dump at={at:#x} os={} state={} owner={} protect={} event={} map_event={} oldest={}",
            os_state(at),
            self.state.name(),
            self.owner.unwrap_or("none"),
            self.protect.map_or_else(|| "none".to_string(), |p| format!("{p:#x}")),
            self.event.map_or_else(|| "none".to_string(), |i| i.to_string()),
            self.map_event
                .map_or_else(|| "none".to_string(), |i| i.to_string()),
            self.oldest,
        ))
    }
}

/// What the operating system says about `at` right now, for the dump's
/// `os=` field. `n/a` where there is no Windows address space to query.
fn os_state(at: usize) -> &'static str {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, VirtualQuery,
        };
        // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid; the query reads
        // the address space's bookkeeping, never `at` itself.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        let written = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if written == 0 {
            return "outside";
        }
        match info.State {
            MEM_FREE => "free",
            MEM_RESERVE => "reserve",
            MEM_COMMIT if info.Protect & PAGE_GUARD != 0 => "guard",
            MEM_COMMIT if info.Protect & 0xff == PAGE_NOACCESS => "noaccess",
            MEM_COMMIT => "commit",
            _ => "unknown",
        }
    }
    #[cfg(not(windows))]
    {
        let _ = at;
        "n/a"
    }
}

/// The bounded ring and its totals.
#[derive(Debug)]
pub struct Ledger {
    records: VecDeque<Record>,
    capacity: usize,
    next_index: u64,
    maps: u64,
    reserves: u64,
    commits: u64,
    unmaps: u64,
    releases: u64,
    frees: u64,
    bytes_mapped: u64,
    bytes_released: u64,
    drops: u64,
    /// The per-page ownership index: 4 KiB page number -> last transitions.
    pages: HashMap<usize, PageSlot>,
    /// Page keys in creation order, for oldest-first eviction.
    page_order: VecDeque<usize>,
    /// Indexed pages evicted to keep [`MAX_PAGE_ENTRIES`].
    page_evictions: u64,
    /// Ranges too long to expand page by page, newest last.
    coarse: VecDeque<Transition>,
    /// Coarse ranges evicted at [`MAX_COARSE`].
    coarse_drops: u64,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger::with_capacity(MAX_RECORDS)
    }
}

impl Ledger {
    /// A ledger holding at most `capacity` records.
    pub fn with_capacity(capacity: usize) -> Self {
        Ledger {
            records: VecDeque::with_capacity(capacity.min(MAX_RECORDS)),
            capacity: capacity.min(MAX_RECORDS),
            next_index: 0,
            maps: 0,
            reserves: 0,
            commits: 0,
            unmaps: 0,
            releases: 0,
            frees: 0,
            bytes_mapped: 0,
            bytes_released: 0,
            drops: 0,
            pages: HashMap::new(),
            page_order: VecDeque::new(),
            page_evictions: 0,
            coarse: VecDeque::new(),
            coarse_drops: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Records evicted to keep the cap (every eviction counted).
    pub fn drops(&self) -> u64 {
        self.drops
    }

    /// The index of the oldest retained event, or the next index when empty.
    pub fn oldest_index(&self) -> u64 {
        self.records.front().map_or(self.next_index, |r| r.index)
    }

    /// Records one event when `armed`, and nothing at all otherwise. The
    /// disarmed path touches no counter and allocates nothing.
    pub fn record_if(
        &mut self,
        armed: bool,
        op: Op,
        base: usize,
        len: usize,
        protect: u32,
        owner: &'static str,
    ) -> Option<Record> {
        self.record_detail_if(armed, op, base, len, protect, owner, 0)
    }

    /// [`Ledger::record_if`] with a physical-mapping identity: transitions of
    /// the same `detail` name the same physical bytes, whatever guest address
    /// they appear at.
    pub fn record_detail_if(
        &mut self,
        armed: bool,
        op: Op,
        base: usize,
        len: usize,
        protect: u32,
        owner: &'static str,
        detail: u64,
    ) -> Option<Record> {
        if !armed {
            return None;
        }
        let index = self.next_index;
        self.next_index = index.saturating_add(1);
        match op {
            Op::Reserve => self.reserves = self.reserves.saturating_add(1),
            Op::Commit => self.commits = self.commits.saturating_add(1),
            Op::Map => self.maps = self.maps.saturating_add(1),
            Op::Release => self.releases = self.releases.saturating_add(1),
            Op::Unmap => self.unmaps = self.unmaps.saturating_add(1),
            Op::Free => self.frees = self.frees.saturating_add(1),
        }
        if op.is_map() {
            self.bytes_mapped = self.bytes_mapped.saturating_add(len as u64);
        } else {
            self.bytes_released = self.bytes_released.saturating_add(len as u64);
        }
        let record = Record {
            index,
            op,
            base,
            len,
            protect,
            owner,
        };
        // The per-page index is independent of the ring's cap: it is what
        // answers after the ring has forgotten the page.
        self.index_transition(Transition {
            index,
            op,
            base,
            len,
            protect,
            owner,
            detail,
        });
        if self.capacity == 0 {
            self.drops = self.drops.saturating_add(1);
            return Some(record);
        }
        if self.records.len() == self.capacity {
            self.records.pop_front();
            self.drops = self.drops.saturating_add(1);
        }
        self.records.push_back(record);
        Some(record)
    }

    /// Records one event unconditionally (tests and callers that checked
    /// [`enabled`] already).
    pub fn record(
        &mut self,
        op: Op,
        base: usize,
        len: usize,
        protect: u32,
        owner: &'static str,
    ) -> Record {
        self.record_if(true, op, base, len, protect, owner)
            .expect("an armed ledger records")
    }

    /// [`Ledger::record`] with a physical-mapping identity.
    pub fn record_detail(
        &mut self,
        op: Op,
        base: usize,
        len: usize,
        protect: u32,
        owner: &'static str,
        detail: u64,
    ) -> Record {
        self.record_detail_if(true, op, base, len, protect, owner, detail)
            .expect("an armed ledger records")
    }

    /// The newest event covering `at`, with the map that put it there when
    /// that map is still retained.
    pub fn query(&self, at: usize) -> VaAnswer {
        let oldest = self.oldest_index();
        let Some(newest) = self.records.iter().rev().find(|record| record.contains(at)) else {
            return VaAnswer {
                state: VaState::Unknown,
                event: None,
                map_event: None,
                owner: None,
                protect: None,
                oldest,
            };
        };
        if newest.op.is_map() {
            return VaAnswer {
                state: VaState::Mapped,
                event: Some(newest.index),
                map_event: Some(newest.index),
                owner: Some(newest.owner),
                protect: Some(newest.protect),
                oldest,
            };
        }
        // The newest event is a release: the range is gone. A map below it
        // names the range the title had, when the ring still holds it.
        let released = self
            .records
            .iter()
            .rev()
            .filter(|record| record.index < newest.index)
            .find(|record| record.op.is_map() && record.contains(at));
        let (map_event, owner, protect) = match released {
            Some(map) => (Some(map.index), Some(map.owner), Some(map.protect)),
            None => (None, Some(newest.owner), Some(newest.protect)),
        };
        VaAnswer {
            state: VaState::Released,
            event: Some(newest.index),
            map_event,
            owner,
            protect,
            oldest,
        }
    }

    /// The newest mapping covering `at`: its base and length, so a release
    /// that does not know the length (a 32-bit free) can name the range.
    pub fn extent_at(&self, at: usize) -> Option<(usize, usize)> {
        self.records
            .iter()
            .rev()
            .find(|record| record.op.is_map() && record.contains(at))
            .map(|record| (record.base, record.len))
    }

    /// The newest events overlapping the page of `at` (`span` bytes, at
    /// least one), newest first, at most `limit`.
    pub fn history(&self, at: usize, span: usize, limit: usize) -> Vec<Record> {
        let span = span.max(1);
        let base = at & !(PAGE - 1);
        self.records
            .iter()
            .rev()
            .filter(|record| record.overlaps(base, span))
            .take(limit.min(MAX_HISTORY))
            .copied()
            .collect()
    }

    /// Adds `transition` to the per-page index. Ranges longer than
    /// [`MAX_INDEX_PAGES`] are kept whole in the bounded coarse list instead,
    /// so a multi-GiB reservation can never evict every interesting page.
    fn index_transition(&mut self, transition: Transition) {
        let len = transition.len.max(1);
        let first = transition.base / INDEX_PAGE;
        let after = match transition.base.checked_add(len - 1) {
            Some(last) => last / INDEX_PAGE,
            None => usize::MAX / INDEX_PAGE,
        };
        let count = after.saturating_sub(first).saturating_add(1);
        if count > MAX_INDEX_PAGES {
            if self.coarse.len() == MAX_COARSE {
                self.coarse.pop_front();
                self.coarse_drops = self.coarse_drops.saturating_add(1);
            }
            self.coarse.push_back(transition);
            return;
        }
        for page in first..=after {
            if let Some(slot) = self.pages.get_mut(&page) {
                slot.push(transition);
                continue;
            }
            while self.pages.len() >= MAX_PAGE_ENTRIES {
                let Some(evicted) = self.page_order.pop_front() else {
                    break;
                };
                self.pages.remove(&evicted);
                self.page_evictions = self.page_evictions.saturating_add(1);
            }
            self.pages.insert(page, PageSlot::new(transition));
            self.page_order.push_back(page);
        }
    }

    /// The newest transition of the page containing `at`, from the page index
    /// first, then a retained coarse range, then the ring. `None` means no
    /// retained event touched the page.
    pub fn page_last(&self, at: usize) -> Option<Transition> {
        let page = at / INDEX_PAGE;
        let mut newest = self
            .pages
            .get(&page)
            .and_then(|slot| slot.newest().next());
        for coarse in self.coarse.iter().rev().filter(|t| t.contains(at)) {
            if newest.is_none_or(|current| coarse.index > current.index) {
                newest = Some(*coarse);
            }
            break;
        }
        if let Some(record) = self.records.iter().rev().find(|r| r.contains(at))
            && newest.is_none_or(|current| record.index > current.index)
        {
            newest = Some((*record).into());
        }
        newest
    }

    /// The last transitions of the page containing `at`, newest first,
    /// gathered from the page index, the coarse list and the ring and
    /// deduplicated by sequence number.
    pub fn page_history(&self, at: usize, limit: usize) -> Vec<Transition> {
        let page = at / INDEX_PAGE;
        let mut found: Vec<Transition> = Vec::new();
        if let Some(slot) = self.pages.get(&page) {
            found.extend(slot.newest());
        }
        found.extend(self.coarse.iter().rev().filter(|t| t.contains(at)).copied());
        found.extend(
            self.records
                .iter()
                .rev()
                .filter(|r| r.contains(at))
                .map(|r| Transition::from(*r)),
        );
        found.sort_by(|a, b| b.index.cmp(&a.index));
        found.dedup_by_key(|transition| transition.index);
        found.truncate(limit.min(MAX_HISTORY));
        found
    }

    /// Every retained transition that names the same physical backing as
    /// `detail` at an address other than the page containing `at`, newest
    /// first and deduplicated by (base, length). This is the double-mapping
    /// answer: the same section shown at two guest addresses.
    pub fn aliases_of(&self, detail: u64, at: usize, limit: usize) -> Vec<Transition> {
        if detail == 0 {
            return Vec::new();
        }
        let mut found: Vec<Transition> = Vec::new();
        for slot in self.pages.values() {
            // Only the page's newest transition can still be the live owner of
            // an address; older ones were replaced on the same page.
            for transition in slot.newest().take(1) {
                if transition.detail == detail && !transition.contains(at) {
                    found.push(transition);
                }
            }
        }
        found.extend(
            self.coarse
                .iter()
                .filter(|t| t.detail == detail && !t.contains(at))
                .copied(),
        );
        found.sort_by(|a, b| b.index.cmp(&a.index));
        let mut seen: Vec<(usize, usize)> = Vec::new();
        found.retain(|transition| {
            let key = (transition.base, transition.len);
            if seen.contains(&key) {
                return false;
            }
            seen.push(key);
            true
        });
        found.truncate(limit.min(MAX_HISTORY));
        found
    }

    /// How much of the per-page index is occupied: `(pages, evictions,
    /// coarse ranges, coarse drops)`.
    pub fn page_index_stats(&self) -> (usize, u64, usize, u64) {
        (
            self.pages.len(),
            self.page_evictions,
            self.coarse.len(),
            self.coarse_drops,
        )
    }

    /// The summary line: totals stay exact past the cap, `retained` says how
    /// much of the history the ring still holds.
    pub fn summary_line(&self) -> String {
        format!(
            "guest_va_ledger maps={} reserves={} commits={} unmaps={} releases={} \
             frees={} drops={} cap={} retained={} bytes_mapped={:#x} bytes_released={:#x}",
            self.maps,
            self.reserves,
            self.commits,
            self.unmaps,
            self.releases,
            self.frees,
            self.drops,
            self.capacity,
            self.records.len(),
            self.bytes_mapped,
            self.bytes_released,
        )
    }
}

/// Keeps one line printable and greppable.
fn shorten(line: &str) -> String {
    if line.len() <= MAX_LINE {
        return line.to_string();
    }
    // Cut on a character boundary: the lines are ASCII, but never assume it.
    let mut end = MAX_LINE.saturating_sub(3);
    while end > 0 && !line.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &line[..end])
}

/// The answer line for `at`, then one line per retained event that touched
/// its page, newest first: at most [`MAX_DUMP_LINES`] lines of at most
/// [`MAX_LINE`] characters.
pub fn dump_lines(ledger: &Ledger, at: usize) -> Vec<String> {
    let answer = ledger.query(at);
    let mut lines = Vec::with_capacity(1 + MAX_HISTORY);
    lines.push(answer.line(at));
    for record in ledger.history(at, PAGE, MAX_HISTORY) {
        lines.push(shorten(&format!(
            "guest_va_dump_history n={} index={} op={} base={:#x} len={:#x} prot={:#x} owner={}",
            lines.len(),
            record.index,
            record.op.name(),
            record.base,
            record.len,
            record.protect,
            record.owner
        )));
    }
    lines
}

/// Alias lines printed for one faulting page.
pub const MAX_ALIAS_LINES: usize = 8;

/// The per-page ownership block: the page's newest transition (index, op,
/// owner, range, protection and physical identity), up to [`MAX_HISTORY`]
/// retained transitions on that page, and every retained address showing the
/// same physical backing. Answering from the index rather than the ring makes
/// it survive the ring's turnover.
pub fn page_dump_lines(ledger: &Ledger, at: usize) -> Vec<String> {
    let page = at / INDEX_PAGE;
    let last = ledger.page_last(at);
    let (pages, evictions, coarse, coarse_drops) = ledger.page_index_stats();
    let mut lines = Vec::with_capacity(2 + MAX_HISTORY + MAX_ALIAS_LINES);
    lines.push(shorten(&format!(
        "guest_va_page at={at:#x} page={:#x} entries={pages} evicted={evictions} \
         coarse={coarse} coarse_dropped={coarse_drops} last={}",
        page,
        last.map_or_else(
            || "none".to_string(),
            |t| format!(
                "#{} {} {} base={:#x} len={:#x} prot={:#x} detail={:#x}",
                t.index,
                t.op.name(),
                t.owner,
                t.base,
                t.len,
                t.protect,
                t.detail
            )
        )
    )));
    for transition in ledger.page_history(at, MAX_HISTORY) {
        lines.push(transition.line());
    }
    if let Some(last) = last {
        for (n, transition) in ledger
            .aliases_of(last.detail, at, MAX_ALIAS_LINES)
            .into_iter()
            .enumerate()
        {
            lines.push(shorten(&format!(
                "guest_va_alias n={} index={} base={:#x} len={:#x} prot={:#x} owner={} detail={:#x}",
                n + 1,
                transition.index,
                transition.base,
                transition.len,
                transition.protect,
                transition.owner,
                transition.detail
            )));
        }
    }
    lines
}

/// Whether the ledger is on. Read once; changing the variable after the
/// first query has no effect.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch(TRACE_ENV))
}

/// The address `VICTORY_GUEST_VA_PROBE` asks about, if any.
pub fn probe_target() -> Option<usize> {
    static TARGET: OnceLock<Option<usize>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let text = std::env::var(PROBE_ENV).ok()?;
        parse_hex(text.trim())
    })
}

/// A hex address with or without `0x`, or `None`.
pub fn parse_hex(text: &str) -> Option<usize> {
    let text = text.trim();
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    if digits.is_empty() {
        return None;
    }
    usize::from_str_radix(digits, 16).ok()
}

/// An environment switch: set and neither empty nor `0`.
fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| !value.is_empty() && value != "0")
}

static LEDGER: LazyLock<Mutex<Ledger>> = LazyLock::new(|| Mutex::new(Ledger::default()));

fn ledger() -> std::sync::MutexGuard<'static, Ledger> {
    LEDGER.lock().unwrap_or_else(|e| e.into_inner())
}

/// How many records may wait for the writer thread. Bounded so a title that
/// maps every frame cannot grow memory while the writer is slow. Past the cap
/// the oldest waiting record is dropped and counted; the ledger's own ring and
/// totals stay exact.
pub const MAX_PENDING: usize = 8192;

/// The probe address, its state and the deciding event, as last emitted.
type ProbeMark = (usize, VaState, Option<u64>);

/// One record waiting for the writer, with the probe state at the moment it
/// was recorded (the answer the old synchronous emitter would have used).
#[derive(Clone, Copy)]
struct Pending {
    record: Record,
    probe: Option<ProbeMark>,
}

/// The bounded queue between [`record`] (any thread, possibly under a state
/// lock) and the single writer thread.
struct PendingQueue {
    items: VecDeque<Pending>,
    capacity: usize,
    drops: u64,
}

impl PendingQueue {
    fn with_capacity(capacity: usize) -> Self {
        PendingQueue {
            items: VecDeque::with_capacity(capacity),
            capacity,
            drops: 0,
        }
    }

    /// Enqueues one record, dropping the oldest at the cap (and counting it).
    fn push(&mut self, pending: Pending) {
        if self.capacity == 0 {
            self.drops = self.drops.saturating_add(1);
            return;
        }
        if self.items.len() == self.capacity {
            self.items.pop_front();
            self.drops = self.drops.saturating_add(1);
        }
        self.items.push_back(pending);
    }
}

static PENDING: LazyLock<(Mutex<PendingQueue>, Condvar)> = LazyLock::new(|| {
    (
        Mutex::new(PendingQueue::with_capacity(MAX_PENDING)),
        Condvar::new(),
    )
});

/// Serializes a drain-and-emit window, so the writer thread and a fault-path
/// [`flush`] cannot interleave each other's batches out of record order.
static EMIT: Mutex<()> = Mutex::new(());

/// Starts the single writer thread once, when the first record is made.
static WRITER: Once = Once::new();

fn emit_lock() -> std::sync::MutexGuard<'static, ()> {
    EMIT.lock().unwrap_or_else(|e| e.into_inner())
}

fn pending_queue() -> std::sync::MutexGuard<'static, PendingQueue> {
    PENDING.0.lock().unwrap_or_else(|e| e.into_inner())
}

fn ensure_writer() {
    WRITER.call_once(|| {
        // A failed spawn is harmless: records stay bounded in `PENDING` and a
        // fault-path `flush` still emits them.
        let _ = std::thread::Builder::new()
            .name("victory-guest-va".into())
            .spawn(writer_loop);
    });
}

/// The single emitter. It is the only place a normal record reaches
/// `tracing`, and it holds no state lock: callers may record under the xmem
/// physical-page lock without waiting on the log writer.
fn writer_loop() {
    loop {
        {
            let (lock, wake) = &*PENDING;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            while queue.items.is_empty() {
                queue = wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        }
        let _emit = emit_lock();
        emit_batch(drain_pending());
    }
}

/// Removes every waiting record, oldest first.
fn drain_pending() -> Vec<Pending> {
    pending_queue().items.drain(..).collect()
}

/// Emits a batch in order. Called with [`EMIT`] held.
fn emit_batch(batch: Vec<Pending>) {
    for pending in batch {
        tracing::info!(target: "victory_guest_va", "{}", pending.record.line());
        emit_probe(pending.probe);
    }
}

/// Records one guest-address event when the trace is on, and nothing when it
/// is off.
///
/// # Lock order (C78)
///
/// `record` is called from under the xmem physical-page lock by the mapper:
/// `xmem.rs` `map()` (`Op::Map`/`Op::Unmap`) and `unmap()` (`Op::Unmap`) hold
/// the `PHYSICAL` mutex when they call here. `alias.rs` `alias_region` calls
/// under its own `LOCK`. The remaining call sites (`xmem.rs` reserve/commit
/// and `xmem.free`, `share.rs` `xmem.share*`, `resource.rs`, `descriptor.rs`,
/// `shadow.rs`) hold no state lock at the call.
///
/// This function takes only `LEDGER` (briefly), releases it, then takes
/// `PENDING` (briefly). It never nests them and never calls `tracing`, so no
/// state lock can wait on the log writer. Order:
///
/// ```text
/// caller's lock (PHYSICAL/alias LOCK) -> LEDGER -> release -> PENDING
/// ```
///
/// The writer and [`flush`] take `EMIT`, then `PENDING` (drain, release),
/// then `LEDGER` (probe formatting), and call `tracing` while holding only
/// `EMIT`. No thread takes `PENDING` while holding `LEDGER`, or `LEDGER` while
/// holding `PENDING`, so there is no cycle.
pub fn record(op: Op, base: usize, len: usize, protect: u32, owner: &'static str) {
    record_when(enabled(), op, base, len, protect, owner, 0);
}

/// [`record`] for a mapping of physical bytes: `detail` is an identity that
/// is equal exactly when two mappings show the same backing, so the dump can
/// name a second guest address backed by the same section.
pub fn record_detail(
    op: Op,
    base: usize,
    len: usize,
    protect: u32,
    owner: &'static str,
    detail: u64,
) {
    record_when(enabled(), op, base, len, protect, owner, detail);
}

/// [`record`] with an explicit arm switch (tests, and the disarmed fast path
/// without reading the environment).
fn record_when(
    armed: bool,
    op: Op,
    base: usize,
    len: usize,
    protect: u32,
    owner: &'static str,
    detail: u64,
) {
    if !armed {
        return;
    }
    let pending = {
        let mut ledger = ledger();
        let Some(record) = ledger.record_detail_if(true, op, base, len, protect, owner, detail) else {
            return;
        };
        // The probe answer the synchronous emitter would have computed: taken
        // now, under the same ledger lock, so a later drain cannot lose a
        // state change.
        Pending {
            record,
            probe: probe_mark(&ledger),
        }
    };
    ensure_writer();
    {
        let (lock, wake) = &*PENDING;
        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
        queue.push(pending);
        wake.notify_one();
    }
}

/// Emits every waiting record now, oldest first, without spawning the writer.
///
/// Safe on the fatal path: it takes no state lock, and it blocks only on the
/// log writer there (the process is already dying). Normal records never call
/// it.
pub fn flush() {
    let _emit = emit_lock();
    emit_batch(drain_pending());
}

/// The record's summary line, for a boot's end.
pub fn summary_line() -> String {
    ledger().summary_line()
}

/// The length of the newest mapping covering `at`, when one is retained:
/// lets a release that does not carry a length still name the range.
pub fn extent_at(at: usize) -> Option<usize> {
    if !enabled() {
        return None;
    }
    ledger().extent_at(at).map(|(_, len)| len)
}

/// The newest tracked transition covering an address, when the opt-in
/// ledger is armed. An absent transition does not establish provenance.
#[cfg(windows)]
pub fn allocation_event(at: usize) -> Option<Transition> {
    if at == 0 || !enabled() {
        return None;
    }
    ledger().page_last(at).filter(|event| event.contains(at))
}

/// The startup line: whether the trace is on and which address it will
/// answer for. `None` when the trace is off, so a disarmed boot prints
/// nothing.
pub fn startup_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    Some(format!(
        "guest_va_trace on cap={} probe={}",
        MAX_RECORDS,
        probe_target().map_or_else(|| "none".to_string(), |at| format!("{at:#x}"))
    ))
}

/// The probe answer plus its bounded history, or `None` when no probe
/// address is set.
pub fn probe_lines() -> Option<Vec<String>> {
    let at = probe_target()?;
    let ledger = ledger();
    let mut lines = dump_lines(&ledger, at);
    lines.extend(page_dump_lines(&ledger, at));
    // The dump's first line says `guest_va_dump`; rename it to make the
    // on-demand answer greppable on its own.
    if let Some(first) = lines.first_mut() {
        *first = first.replacen("guest_va_dump ", "guest_va_probe ", 1);
    }
    Some(lines)
}

/// The probe address and the state change it shows, for the emitter.
fn probe_mark(ledger: &Ledger) -> Option<ProbeMark> {
    let at = probe_target()?;
    let answer = ledger.query(at);
    Some((at, answer.state, answer.event))
}

static LAST_PROBE: LazyLock<Mutex<Option<ProbeMark>>> = LazyLock::new(|| Mutex::new(None));

/// Emits the probe answer when the address's state changed since the last
/// line, so a release is reported at the release rather than at the next
/// crash.
fn emit_probe(mark: Option<ProbeMark>) {
    let Some((at, state, event)) = mark else {
        return;
    };
    {
        let mut last = LAST_PROBE.lock().unwrap_or_else(|e| e.into_inner());
        let now = (at, state, event);
        if *last == Some(now) {
            return;
        }
        *last = Some(now);
    }
    if let Some(lines) = probe_lines() {
        for line in lines {
            tracing::info!(target: "victory_guest_va", "{}", line);
        }
    }
}

/// Win32 `EXCEPTION_ACCESS_VIOLATION`, for choosing the fault address without
/// a Windows exception record.
pub const ACCESS_VIOLATION: u32 = 0xC000_0005;

/// The address a fault is about: the read/write target of an access
/// violation's second parameter, else the faulting instruction. Pure so the
/// choice is testable where there is no Windows exception record.
pub fn fault_address(
    code: u32,
    number_parameters: u32,
    parameters: &[usize],
    instruction: usize,
) -> usize {
    if code == ACCESS_VIOLATION && number_parameters >= 2 {
        parameters.get(1).copied().unwrap_or(instruction)
    } else {
        instruction
    }
}

/// An auxiliary per-page dump installed by a component that keeps its own
/// page table (the physical-page mapper). It is called with the faulting
/// address after the VA ledger's block, so the same page's physical backing
/// and aliases are named in the same report.
pub type PageDump = fn(usize);

static PAGE_DUMP: OnceLock<PageDump> = OnceLock::new();

/// Installs [`PageDump`] once. Later calls are ignored.
pub fn install_page_dump(dump: PageDump) {
    let _ = PAGE_DUMP.set(dump);
}

/// The general-purpose registers a faulting x86-64 instruction may hold a
/// mapped guest pointer in. Read from the exception's context record; nothing
/// is dereferenced.
#[cfg(all(windows, target_arch = "x86_64"))]
fn register_values(
    pointers: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> Vec<(&'static str, usize)> {
    // SAFETY: the system's context record for the exception being dispatched;
    // every field is a plain integer.
    let context = unsafe { pointers.ContextRecord.as_ref() };
    let Some(c) = context else {
        return Vec::new();
    };
    vec![
        ("rax", c.Rax as usize),
        ("rbx", c.Rbx as usize),
        ("rcx", c.Rcx as usize),
        ("rdx", c.Rdx as usize),
        ("rsi", c.Rsi as usize),
        ("rdi", c.Rdi as usize),
        ("rbp", c.Rbp as usize),
        ("rsp", c.Rsp as usize),
        ("r8", c.R8 as usize),
        ("r9", c.R9 as usize),
        ("r10", c.R10 as usize),
        ("r11", c.R11 as usize),
        ("r12", c.R12 as usize),
        ("r13", c.R13 as usize),
        ("r14", c.R14 as usize),
        ("r15", c.R15 as usize),
        ("rip", c.Rip as usize),
    ]
}

/// At most this many register-held pages get their own block, so a fault dump
/// stays bounded even with every register mapped.
pub const MAX_REGISTER_PAGES: usize = 6;

/// The crash-time dump of the ledger filtered to the faulting address, for
/// the runtime's unhandled-exception filter: the fault address is taken from
/// the exception record (the read/write target of an access violation, else
/// the faulting instruction), then the probe address if one is set.
///
/// The faulting *pointer* is usually a field read from an object or list node
/// whose address is in a register, so the pages the registers point into are
/// dumped too when the index still knows them. That is what names the owner
/// of the record a bad pointer came out of, not just the unmapped target.
///
/// Does nothing when the trace is off.
#[cfg(windows)]
pub fn fault_dump(info: *const std::ffi::c_void) {
    if !enabled() || info.is_null() {
        return;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS;
    // Emit every record still queued before the dump, so the history the
    // dump is read against is complete. This is the fatal path: waiting on
    // the writer is acceptable here and happens while holding no state lock.
    flush();
    // SAFETY: the filter is handed the system's exception pointers for the
    // exception being dispatched.
    let (code, address, at, registers) = unsafe {
        let pointers = &*info.cast::<EXCEPTION_POINTERS>();
        let Some(record) = pointers.ExceptionRecord.as_ref() else {
            return;
        };
        let code = record.ExceptionCode;
        let address = record.ExceptionAddress as usize;
        let at = fault_address(
            code as u32,
            record.NumberParameters,
            &record.ExceptionInformation,
            address,
        );
        #[cfg(target_arch = "x86_64")]
        let registers = register_values(pointers);
        #[cfg(not(target_arch = "x86_64"))]
        let registers: Vec<(&'static str, usize)> = Vec::new();
        (code, address, at, registers)
    };
    let lines = {
        let ledger = ledger();
        let mut lines = vec![ledger.summary_line()];
        lines.extend(dump_lines(&ledger, at));
        lines.extend(page_dump_lines(&ledger, at));
        lines
    };
    tracing::error!(
        target: "victory_guest_va",
        code = format_args!("{code:#x}"),
        at = format_args!("{at:#x}"),
        instruction = format_args!("{address:#x}"),
        "guest_va_fault"
    );
    for line in lines {
        tracing::error!(target: "victory_guest_va", "{}", line);
    }
    // The register-held pages: the object/list node the bad pointer was read
    // from is usually one of these. Only a page the index still knows is
    // dumped, and only a bounded number of them.
    let mut register_pages: Vec<usize> = Vec::new();
    let register_blocks: Vec<Vec<String>> = {
        let ledger = ledger();
        let mut seen: Vec<usize> = Vec::new();
        let mut blocks = Vec::new();
        for (name, value) in &registers {
            if *value == 0 {
                continue;
            }
            let page = value / INDEX_PAGE;
            if page == at / INDEX_PAGE || seen.contains(&page) {
                continue;
            }
            if ledger.page_last(*value).is_none() {
                continue;
            }
            seen.push(page);
            register_pages.push(page * INDEX_PAGE);
            let mut block = vec![shorten(&format!(
                "guest_va_register name={name} at={value:#x}"
            ))];
            block.extend(page_dump_lines(&ledger, *value));
            blocks.push(block);
            if blocks.len() == MAX_REGISTER_PAGES {
                break;
            }
        }
        blocks
    };
    for block in register_blocks {
        for line in block {
            tracing::error!(target: "victory_guest_va", "{}", line);
        }
    }
    if let Some(page_dump) = PAGE_DUMP.get() {
        page_dump(at);
        for page in register_pages {
            page_dump(page);
        }
    }
    if probe_target().is_some_and(|probe| probe != at)
        && let Some(lines) = probe_lines()
    {
        for line in lines {
            tracing::error!(target: "victory_guest_va", "{}", line);
        }
    }
}

/// See [`fault_dump`]; the portable build has no exception record to read.
#[cfg(not(windows))]
pub fn fault_dump(_: *const std::ffi::c_void) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_ledger() -> Ledger {
        Ledger::with_capacity(8)
    }

    #[test]
    fn a_disarmed_ledger_records_nothing_and_allocates_nothing() {
        let mut ledger = Ledger::default();
        assert!(
            ledger
                .record_if(false, Op::Map, 0x1000, 0x1000, 4, "test")
                .is_none()
        );
        assert!(ledger.is_empty());
        assert_eq!(ledger.drops(), 0);
        assert_eq!(ledger.oldest_index(), 0);
        assert_eq!(
            ledger.summary_line(),
            "guest_va_ledger maps=0 reserves=0 commits=0 unmaps=0 releases=0 frees=0 \
             drops=0 cap=4096 retained=0 bytes_mapped=0x0 bytes_released=0x0"
        );
    }

    #[test]
    fn insert_evicts_the_oldest_and_counts_every_drop() {
        let mut ledger = Ledger::with_capacity(3);
        for i in 0..5u64 {
            ledger.record(Op::Map, 0x1000 * i as usize, 0x1000, 4, "test");
        }
        assert_eq!(ledger.len(), 3);
        assert_eq!(ledger.drops(), 2);
        assert_eq!(ledger.oldest_index(), 2);
        // The summary keeps the totals past the cap.
        assert!(ledger.summary_line().contains("maps=5"));
        assert!(ledger.summary_line().contains("drops=2"));
        assert!(ledger.summary_line().contains("retained=3"));
    }

    #[test]
    fn the_cap_is_never_exceeded_and_every_drop_is_counted() {
        let mut ledger = Ledger::with_capacity(2);
        for i in 0..1000usize {
            ledger.record(Op::Commit, i * 0x1000, 0x1000, 4, "test");
            assert!(ledger.len() <= 2, "len {} past the cap", ledger.len());
        }
        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger.drops(), 998);
        assert!(
            Ledger::default().capacity() == MAX_RECORDS,
            "the runtime's cap is {MAX_RECORDS}"
        );
    }

    #[test]
    fn a_query_answers_inside_adjacent_and_outside_a_map() {
        let mut ledger = small_ledger();
        ledger.record(Op::Map, 0x10_0000, 0x4000, 4, "xmem.alloc");
        let inside = ledger.query(0x10_0000);
        assert_eq!(inside.state, VaState::Mapped);
        assert_eq!(inside.owner, Some("xmem.alloc"));
        assert_eq!(inside.protect, Some(4));
        assert_eq!(inside.event, Some(0));
        assert_eq!(inside.map_event, Some(0));
        assert_eq!(ledger.query(0x10_3fff).state, VaState::Mapped);
        // Adjacent: the end is exclusive and the byte before the base is
        // outside.
        assert_eq!(ledger.query(0x10_4000).state, VaState::Unknown);
        assert_eq!(ledger.query(0x0f_ffff).state, VaState::Unknown);
        assert_eq!(ledger.query(0).state, VaState::Unknown);
        // A zero-length record contains nothing.
        ledger.record(Op::Map, 0x20_0000, 0, 4, "zero");
        assert_eq!(ledger.query(0x20_0000).state, VaState::Unknown);
    }

    #[test]
    fn an_unmap_marks_the_range_released_and_a_later_query_names_the_map() {
        let mut ledger = small_ledger();
        ledger.record(Op::Map, 0x40_0000, 0x8000, 4, "gpu.heap");
        ledger.record(Op::Unmap, 0x40_0000, 0x8000, 0, "gpu.heap");
        let answer = ledger.query(0x40_1000);
        assert_eq!(answer.state, VaState::Released);
        assert_eq!(answer.event, Some(1), "the release's index");
        assert_eq!(answer.map_event, Some(0), "the map that put it there");
        assert_eq!(answer.owner, Some("gpu.heap"));
        assert!(!answer.line(0x40_1000).contains("map_event=none"));
    }

    #[test]
    fn a_release_with_no_retained_map_still_reports_the_release() {
        let mut ledger = Ledger::with_capacity(2);
        ledger.record(Op::Map, 0x80_0000, 0x1000, 4, "xmem.alloc");
        ledger.record(Op::Free, 0x80_0000, 0x1000, 0, "xmem.free");
        ledger.record(Op::Map, 0x90_0000, 0x1000, 4, "other");
        // The map was evicted; the free is still retained.
        let answer = ledger.query(0x80_0000);
        assert_eq!(answer.state, VaState::Released);
        assert_eq!(answer.map_event, None);
        assert_eq!(answer.owner, Some("xmem.free"));
    }

    #[test]
    fn a_map_after_a_release_is_mapped_again() {
        let mut ledger = small_ledger();
        ledger.record(Op::Map, 0x1000, 0x1000, 4, "first");
        ledger.record(Op::Free, 0x1000, 0x1000, 0, "xmem.free");
        ledger.record(Op::Map, 0x1000, 0x1000, 4, "second");
        let answer = ledger.query(0x1000);
        assert_eq!(answer.state, VaState::Mapped);
        assert_eq!(answer.owner, Some("second"));
        assert_eq!(answer.event, Some(2));
    }

    #[test]
    fn history_is_newest_first_and_bounded_to_the_page_and_the_limit() {
        let mut ledger = Ledger::with_capacity(MAX_RECORDS);
        for i in 0..100u64 {
            ledger.record(Op::Map, 0x2000_0000, 0x1000, 4, "page");
            ledger.record(Op::Free, 0x2000_0000, 0x1000, 0, "page");
            let _ = i;
        }
        ledger.record(Op::Map, 0x3000_0000, 0x1000, 4, "elsewhere");
        let history = ledger.history(0x2000_0100, PAGE, MAX_HISTORY);
        assert_eq!(history.len(), MAX_HISTORY);
        assert!(history.iter().all(|r| r.base == 0x2000_0000));
        assert!(
            history[0].index > history[1].index,
            "newest first: {:?}",
            history.iter().map(|r| r.index).collect::<Vec<_>>()
        );
        assert!(ledger.history(0x3000_0000, PAGE, MAX_HISTORY).iter().all(|r| r.base == 0x3000_0000));
    }

    #[test]
    fn a_dump_is_one_answer_and_at_most_thirty_two_events_each_bounded() {
        let mut ledger = Ledger::with_capacity(MAX_RECORDS);
        for _ in 0..100 {
            ledger.record(Op::Map, 0x4000_0000, 0x10_00000, 4, "xmem.alloc");
            ledger.record(Op::Free, 0x4000_0000, 0x10_00000, 0, "xmem.free");
        }
        let lines = dump_lines(&ledger, 0x4043_c1d8);
        assert_eq!(lines.len(), MAX_DUMP_LINES);
        assert!(lines[0].starts_with("guest_va_dump at=0x4043c1d8 os=") && lines[0].contains("state=released"));
        assert_eq!(
            lines[1..]
                .iter()
                .filter(|line| line.starts_with("guest_va_dump_history"))
                .count(),
            MAX_HISTORY
        );
        assert!(
            lines.iter().all(|line| line.len() <= MAX_LINE),
            "a line past {MAX_LINE} characters"
        );
        assert!(lines.iter().any(|line| line.contains("op=free")));
        // An address with nothing retained still answers, in one line.
        assert_eq!(dump_lines(&ledger, 0xdead_0000).len(), 1);
    }

    #[test]
    fn the_summary_and_lines_have_a_fixed_greppable_shape() {
        let mut ledger = small_ledger();
        ledger.record(Op::Reserve, 0x1_0000_0000, 0x1000_0000, 0, "xmem.alloc");
        let line = ledger
            .query(0x1_0000_1000)
            .line(0x1_0000_1000);
        assert!(line.starts_with("guest_va_dump at=0x100001000 os="));
        assert!(line.contains("state=mapped"));
        assert!(line.contains("owner=xmem.alloc"));
        assert!(line.contains("protect=0x0"));
        let summary = ledger.summary_line();
        for field in ["maps=0", "reserves=1", "cap=8", "retained=1"] {
            assert!(summary.contains(field), "{field} in {summary}");
        }
    }

    #[test]
    fn a_probe_address_is_parsed_with_or_without_the_prefix() {
        assert_eq!(parse_hex("0x14ade3c1d8"), Some(0x14ade3c1d8));
        assert_eq!(parse_hex("14ADE3C1D8"), Some(0x14ade3c1d8));
        assert_eq!(parse_hex(" 0x10 "), Some(0x10));
        assert_eq!(parse_hex(""), None);
        assert_eq!(parse_hex("0x"), None);
        assert_eq!(parse_hex("not-hex"), None);
        assert_eq!(parse_hex("0x71_0000_0000"), None, "out of range");
    }

    #[test]
    fn the_switch_is_off_for_absent_empty_and_zero() {
        // The test environment has neither variable by construction; the
        // helpers are exercised directly so the assertion cannot depend on
        // the runner's environment.
        assert!(!super::switch("VICTORY_C70_UNSET_SWITCH"));
        assert!(!parse_hex("").is_some());
        assert!(!enabled() || std::env::var_os(TRACE_ENV).is_some());
    }

    #[test]
    fn a_disarmed_global_record_keeps_the_ledger_empty() {
        // With the variable absent, the global recorder must not create a
        // ledger entry.
        if std::env::var_os(TRACE_ENV).is_some() {
            return;
        }
        record(Op::Map, 0x50_0000, 0x1000, 4, "test");
        assert_eq!(super::ledger().len(), 0);
        assert!(summary_line().contains("retained=0"));
    }

    fn pending(index: u64) -> Pending {
        Pending {
            record: Record {
                index,
                op: Op::Map,
                base: index as usize * 0x1000,
                len: 0x1000,
                protect: 4,
                owner: "test",
            },
            probe: None,
        }
    }

    #[test]
    fn the_pending_queue_is_bounded_and_drops_the_oldest_at_the_cap() {
        let mut queue = PendingQueue::with_capacity(4);
        for index in 0..10u64 {
            queue.push(pending(index));
        }
        assert_eq!(queue.items.len(), 4);
        assert_eq!(queue.drops, 6);
        assert_eq!(queue.items.front().unwrap().record.index, 6);
        assert_eq!(queue.items.back().unwrap().record.index, 9);
    }

    #[test]
    fn a_zero_capacity_pending_queue_drops_everything() {
        let mut queue = PendingQueue::with_capacity(0);
        queue.push(pending(0));
        assert!(queue.items.is_empty());
        assert_eq!(queue.drops, 1);
    }

    #[test]
    fn the_page_index_still_names_the_writer_after_the_ring_has_turned_over() {
        let mut ledger = Ledger::with_capacity(2);
        ledger.record(Op::Map, 0x4_0000, 0x2000, 4, "xmem.share");
        ledger.record(Op::Unmap, 0x4_0000, 0x2000, 0, "xmem.pages");
        // Enough unrelated traffic to evict both records from the ring.
        for i in 0..64usize {
            ledger.record(Op::Map, 0x1000_0000 + i * 0x1000, 0x1000, 4, "other");
        }
        assert!(ledger.history(0x4_0100, PAGE, MAX_HISTORY).is_empty());
        let last = ledger.page_last(0x4_0100).expect("the page index kept it");
        assert_eq!(last.op, Op::Unmap);
        assert_eq!(last.owner, "xmem.pages");
        assert_eq!(last.base, 0x4_0000);
        assert_eq!(last.len, 0x2000);
        let history = ledger.page_history(0x4_0100, MAX_HISTORY);
        assert_eq!(history.len(), 2, "map then unmap, newest first: {history:?}");
        assert_eq!(history[0].op, Op::Unmap);
        assert_eq!(history[1].op, Op::Map);
        assert_eq!(history[1].owner, "xmem.share");
        assert!(history[0].index > history[1].index);
    }

    #[test]
    fn a_page_keeps_only_its_last_transitions_newest_first() {
        // A one-record ring cannot supply the older events, so only the page
        // index's PAGE_HISTORY answers.
        let mut ledger = Ledger::with_capacity(1);
        for i in 0..6u64 {
            ledger.record(Op::Map, 0x80_0000, 0x1000, 4, "cycle");
            let _ = i;
        }
        let history = ledger.page_history(0x80_0000, MAX_HISTORY);
        assert_eq!(history.len(), PAGE_HISTORY);
        let indices: Vec<u64> = history.iter().map(|t| t.index).collect();
        let mut descending = indices.clone();
        descending.sort_by(|a, b| b.cmp(a));
        assert_eq!(indices, descending, "newest first");
        assert_eq!(indices, vec![5, 4, 3, 2]);
    }

    #[test]
    fn a_range_too_large_to_expand_is_kept_coarse_and_answers_pages_inside_it() {
        let mut ledger = Ledger::with_capacity(4);
        let base = 0xed8_0000;
        let len = 0xae00_0000;
        ledger.record(Op::Reserve, base, len, 0, "xmem.alloc");
        let (pages, evictions, coarse, _) = ledger.page_index_stats();
        assert_eq!(pages, 0, "a multi-GiB range must not fill the page index");
        assert_eq!(evictions, 0);
        assert_eq!(coarse, 1);
        let last = ledger.page_last(0x0f51_ffe8).expect("inside the coarse range");
        assert_eq!(last.op, Op::Reserve);
        assert_eq!(last.base, base);
        assert_eq!(last.len, len);
    }

    #[test]
    fn an_alias_detail_names_the_second_guest_address_showing_one_backing() {
        let mut ledger = small_ledger();
        ledger.record_detail(Op::Map, 0x10_0000, 0x1_0000, 4, "xmem.pages", 0xabc);
        ledger.record_detail(Op::Map, 0x50_0000, 0x1_0000, 4, "xmem.alias", 0xabc);
        ledger.record_detail(Op::Map, 0x90_0000, 0x1_0000, 4, "unrelated", 0xdef);
        let aliases = ledger.aliases_of(0xabc, 0x10_0100, MAX_ALIAS_LINES);
        assert_eq!(aliases.len(), 1, "{aliases:?}");
        assert_eq!(aliases[0].base, 0x50_0000);
        assert_eq!(aliases[0].owner, "xmem.alias");
        assert!(ledger.aliases_of(0, 0x10_0100, MAX_ALIAS_LINES).is_empty());
    }

    #[test]
    fn the_page_index_is_bound_and_evicts_oldest_first() {
        let mut ledger = Ledger::with_capacity(4);
        for i in 0..MAX_PAGE_ENTRIES + 8 {
            ledger.record(Op::Map, i * INDEX_PAGE, INDEX_PAGE, 4, "many");
        }
        let (pages, evictions, _, _) = ledger.page_index_stats();
        assert_eq!(pages, MAX_PAGE_ENTRIES);
        assert_eq!(evictions, 8);
        // The newest pages are still answered; the first eight are gone from
        // the index (and from the tiny ring).
        assert!(ledger.page_last(7 * INDEX_PAGE).is_none());
        assert!(ledger.page_last((MAX_PAGE_ENTRIES + 7) * INDEX_PAGE).is_some());
    }

    #[test]
    fn a_disarmed_record_allocates_no_page_index() {
        let mut ledger = Ledger::default();
        assert!(
            ledger
                .record_detail_if(false, Op::Map, 0x4000, 0x1000, 4, "test", 0x1)
                .is_none()
        );
        assert_eq!(ledger.page_index_stats(), (0, 0, 0, 0));
        assert!(ledger.page_last(0x4000).is_none());
    }

    #[test]
    fn the_page_block_has_a_fixed_greppable_shape() {
        let mut ledger = small_ledger();
        ledger.record_detail(Op::Map, 0x4000, 0x2000, 4, "xmem.pages", 0x77);
        let lines = page_dump_lines(&ledger, 0x4100);
        assert!(lines[0].starts_with("guest_va_page at=0x4100 page=0x4 "));
        assert!(lines[0].contains("last=#0 map xmem.pages"));
        assert!(lines[0].contains("detail=0x77"));
        assert!(lines[1].starts_with("guest_va_page_history index=0 op=map"));
        assert!(lines.iter().all(|line| line.len() <= MAX_LINE));
    }

    #[test]
    fn the_fault_address_prefers_the_access_violation_target() {
        let instruction = 0x4e9b54a;
        let target = 0xfd9fff0;
        assert_eq!(
            fault_address(ACCESS_VIOLATION, 2, &[0, target], instruction),
            target
        );
        assert_eq!(
            fault_address(ACCESS_VIOLATION, 3, &[1, target, 0], instruction),
            target
        );
        // Not enough parameters: the instruction is the only address known.
        assert_eq!(
            fault_address(ACCESS_VIOLATION, 1, &[0], instruction),
            instruction
        );
        // Any other exception: the instruction.
        assert_eq!(
            fault_address(0x8000_0003, 2, &[0, target], instruction),
            instruction
        );
    }
}
