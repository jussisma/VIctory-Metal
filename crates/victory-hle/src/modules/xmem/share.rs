//! Opt-in host-visible backing for XMem physical pages.
//!
//! By default XMem physical pages live in the pagefile, which another process
//! cannot name. A native host process (the Metal renderer) needs a file it can
//! map: set `VICTORY_METAL_SHARE_DIR` to a session-private, Win-visible
//! directory and every physical-page allocation is backed by a file there
//! instead. This holds in every build, the diagnostics guest the launcher runs
//! included. The guest still maps those pages through the existing
//! placeholder views; only the backing changes.
//!
//! The directory is the whole contract: it must belong to this session and
//! be cleaned up by the harness. Files are named `{id:016x}.bin`, where the
//! id is monotonic and never reused. [`Backing::generation`] is fixed at 1
//! for this first protocol, so a stale id can never name a new allocation.
//! The directory is resolved once per process, at the first section creation
//! or the first committed region, so a session that sets it before D3D12
//! device creation needs no later lookup. Tests (and only tests) re-read it so
//! one can set or clear the variable between sections.
//!
//! Unset (or empty), the provider is off and the pagefile path is unchanged.
//! A configured provider that cannot create or map its file falls back to the
//! pagefile too, but never pretends otherwise: [`resolve_guest_range`] only
//! succeeds for a tracked view of a section with a [`Backing`], and reports
//! [`ResolveError::Pagefile`] otherwise.
//!
//! The resolver itself is installed once, at console device creation (and
//! again, idempotently, from the first shared section or range resolution), so
//! a Metal session that never creates a shared section still has one. The
//! install never depends on the directory: an unconfigured session resolves
//! from the page registry and refuses what it cannot prove.
//!
//! Sparse files matter here: the console allocates multi-GiB heaps, so the
//! file is sized with `set_len` and its pages are never written ahead of the
//! guest. An allocation whose size is not a whole number of 64 KiB pages is
//! rounded up for the file only; its section keeps the real size, so the
//! padding tail is never guest-visible. Only small synthetic sizes are
//! exercised by the tests below.
//!
//! A resolved [`Lease`] may be retained for a submission with
//! [`Lease::retain`]. The registry keeps the section, and with it the share
//! file's handle and mapping, alive until that submission's fence retires
//! ([`retire`]), even if the guest has already freed the page numbers or
//! unmapped every view showing them. Each range is registered by allocation
//! id, generation, byte offset and length; a lookup for a missing or stale
//! range is an explicit error, never an empty or zero-filled range.
//!
//! A guest range may be shown by several adjacent views of one section: the
//! views are walked page by page and produce one covering window. Two views of
//! the same share file (same id and generation) merge into that window even
//! when each was created over its own section object, because one id names
//! exactly one file for the life of the process: the range's bytes are
//! contiguous in that file. A range whose pages come from two share files is
//! refused by name ([`ResolveError::CrossBacking`]) and counted once per
//! request in the bounded [`cross_backing_refusals`] census: one wire
//! allocation id names exactly one file, so no partial or invented binding is
//! ever produced.
//!
//! A range that cannot be one window is refused as
//! [`ResolveError::NotContiguous`], whose [`NotContiguous`] cause is counted
//! ([`not_contiguous_refusals`]): a page whose share-file index does not
//! follow the previous page (the guest mapped one allocation's pages out of
//! order, or reused a freed page), or a page of a section with no share file
//! next to a shared page. The counter is bounded (two atomics), so a title that
//! asks for the same fragmented range every draw cannot grow the resolver, and
//! the verdict for an exact range is remembered while the view table is
//! unchanged: a refused table retried every bind costs one walk, not one per
//! bind. A boot logged 256 page-gap refusals, and the host reported one 174 MiB
//! range (2,784 pages of one section) 64 times, each a full walk.
//!
//! Retirement is deliberately not idempotent: a duplicate fence callback or
//! a second release is reported ([`RegistryError::Retired`] or
//! [`RegistryError::NotRetained`]), because it means the submission
//! bookkeeping has gone wrong.

// The resolution and registry APIs' consumer is the host-IPC wave; until
// then the tests below are their only callers.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
#[cfg(not(test))]
use std::sync::OnceLock;

use windows_sys::Win32::System::Memory::{
    MapViewOfFile3, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2,
    VirtualFree, VirtualQueryEx, MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, MemExtendedParameterAddressRequirements,
    UnmapViewOfFile2,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{PAGE, Section};

use victory_gpu::backend::GpuBackend;
use victory_gpu::native_metal::bindings::{
    self as bindings, GuestMapping, GuestRange, GuestRangeResolver, ResolveError as SeamError,
};

/// Names the session's directory for host-visible XMem backing.
pub(crate) const DIRECTORY: &str = "VICTORY_METAL_SHARE_DIR";

/// The only backing generation understood by this first protocol.
pub(crate) const GENERATION: u64 = 1;

/// Attempts at a fresh file name before giving up (a reused directory can
/// already hold names from an earlier process).
const ATTEMPTS: usize = 8;

/// Default cap on the registry's submission rows.
///
/// Retired rows are evicted, lowest id first, once the map would exceed this,
/// so sustained streaming cannot grow it without limit. Open submissions are
/// live and are never evicted; their count is bounded by the host's
/// frames-in-flight cap, which makes the map O(in-flight) rather than
/// O(allocations over the session).
pub(crate) const SUBMISSIONS_CAPACITY: usize = 4096;

/// Overrides [`SUBMISSIONS_CAPACITY`] for the process with a positive integer.
/// Read once, when the registry is first created.
pub(crate) const SUBMISSIONS_CAPACITY_ENV: &str = "VICTORY_XMEM_RETIRED_CAPACITY";

/// First pin-token id. Every token the seam issues is at or above it, so a
/// token can never collide with the small submission numbers a queue uses for
/// its own fences, and the two spaces keep separate retirement watermarks.
pub(crate) const TOKEN_BASE: u64 = 1 << 32;

/// The next share id; ids are monotonic and never reused.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Share backings alive in this process. Every one owns a file in the share
/// directory, so the count makes a leaked section observable in the
/// diagnostics trace.
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// The number of share files currently backing a live section.
pub(crate) fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

/// A host-visible file behind one physical-page section.
///
/// Dropping it closes the file handle but never unlinks the file: a host
/// process may still hold a lease on it, and this first session leaves
/// cleanup to the harness. The directory owner creates it; nothing here
/// deletes it.
pub(crate) struct Backing {
    pub(super) id: u64,
    pub(super) generation: u64,
    path: PathBuf,
    /// Kept open while the section lives, so the mapping has a file handle.
    _file: File,
}

impl Backing {
    /// Takes ownership of a fresh share file and counts it as live until the
    /// last lease and section drop it.
    fn new(id: u64, generation: u64, path: PathBuf, file: File) -> Arc<Self> {
        LIVE.fetch_add(1, Ordering::Relaxed);
        Arc::new(Backing {
            id,
            generation,
            path,
            _file: file,
        })
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Why a configured share provider could not back an allocation.
#[derive(Debug)]
pub(crate) enum Failure {
    /// `VICTORY_METAL_SHARE_DIR` is unset or empty.
    Unconfigured,
    /// Size is zero or rounding it up to whole 64 KiB pages overflows.
    Size(usize),
    /// The directory could not be created.
    Directory { path: PathBuf, error: io::Error },
    /// A file name could not be claimed.
    Create { path: PathBuf, error: io::Error },
    /// The file could not be sized.
    Length { path: PathBuf, error: io::Error },
    /// The file could not be mapped as a section.
    Mapping(io::Error),
    /// No fresh id or file name was available.
    Exhausted,
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Failure::Unconfigured => write!(f, "{DIRECTORY} is not set"),
            Failure::Size(size) => {
                write!(
                    f,
                    "{size} is zero or cannot be rounded up to whole {PAGE}-byte pages"
                )
            }
            Failure::Directory { path, error } => {
                write!(f, "creating {} failed: {error}", path.display())
            }
            Failure::Create { path, error } => {
                write!(f, "creating {} failed: {error}", path.display())
            }
            Failure::Length { path, error } => {
                write!(f, "sizing {} failed: {error}", path.display())
            }
            Failure::Mapping(error) => write!(f, "mapping the share file failed: {error}"),
            Failure::Exhausted => write!(f, "no fresh share id or file name is available"),
        }
    }
}

/// A guest range resolved to a share file, section offset and length.
///
/// The caller's range is a byte range and need not be page aligned; the
/// share mapping is: `offset` is the page containing the range's start and
/// `[offset, offset + length)` covers every page the range touches. The
/// caller still knows the bytes it asked for, so the exact subrange is
/// `[at - offset, at - offset + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub(crate) id: u64,
    pub(crate) generation: u64,
    /// Byte offset in the share file of the first covered page; always
    /// 64 KiB aligned.
    pub(crate) offset: u64,
    /// Length in bytes covering the requested range; always a non-zero
    /// multiple of 64 KiB.
    pub(crate) length: u64,
    /// The share file's total length, for guest registration.
    pub(crate) file_size: u64,
}

/// A resolved range that keeps the section, and with it the backing file,
/// alive. It deliberately says nothing about the guest address: the caller
/// must not treat the original pointer as a host-shareable claim.
#[derive(Clone)]
pub(crate) struct Lease {
    pub(crate) range: Range,
    path: PathBuf,
    /// Keeps the section handle and file open until the host lease ends.
    section: Arc<Section>,
}

impl Lease {
    /// The Win-visible share file the range lives in.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The share file's total length, for guest registration.
    pub(crate) fn file_size(&self) -> u64 {
        self.range.file_size
    }

    /// Registers this range and retains it for `submission` until that
    /// submission's fence retires.
    ///
    /// The registry keeps its own [`Arc`] to the section, so the share file
    /// stays open and mapped past every guest page free and unmapped view.
    /// Retaining the same range for one submission again adds a reference;
    /// [`release`] drops one and [`retire`] drops all of them. The same
    /// range may be retained by any number of submissions, and it is
    /// released only when the last reference retires.
    ///
    /// The returned key names the registered range: allocation id,
    /// generation, byte offset and length.
    pub(crate) fn retain(&self, submission: u64) -> Result<RangeKey, RegistryError> {
        registry().retain(self, submission)
    }

    /// Drops one reference `submission` holds on this lease's range.
    ///
    /// See the free [`release`] function.
    pub(crate) fn release(&self, submission: u64) -> Result<(), RegistryError> {
        release(RangeKey::of(&self.range), submission)
    }
}

impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lease")
            .field("range", &self.range)
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

/// The identity of a retained range: allocation id, generation, byte offset
/// and length in its share file. The file size is not part of the identity;
/// it is fixed by the allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct RangeKey {
    pub(crate) id: u64,
    pub(crate) generation: u64,
    pub(crate) offset: u64,
    pub(crate) length: u64,
}

impl RangeKey {
    fn of(range: &Range) -> Self {
        RangeKey {
            id: range.id,
            generation: range.generation,
            offset: range.offset,
            length: range.length,
        }
    }
}

/// Why a range could not be retained, released or looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegistryError {
    /// The range names no share allocation (id zero).
    ZeroId,
    /// The generation is not [`GENERATION`], or the caller named a backing
    /// the registry no longer retains.
    StaleGeneration { id: u64, generation: u64 },
    /// The window is empty, unaligned, or leaves its share file.
    InvalidRange { offset: u64, length: u64 },
    /// The submission never retained a range.
    UnknownSubmission(u64),
    /// The submission's fence already retired.
    Retired(u64),
    /// The process issued its last pin token: no live token can ever be named
    /// again, so the registry refuses rather than wrapping into a retired id.
    TokenSpaceExhausted,
    /// The submission does not hold this range.
    NotRetained { submission: u64, key: RangeKey },
    /// No retained range names this allocation.
    Missing { id: u64 },
    /// The allocation is live at that generation, but not this window.
    MissingRange { id: u64, offset: u64, length: u64 },
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RegistryError::ZeroId => f.write_str("the range names no share allocation"),
            RegistryError::StaleGeneration { id, generation } => write!(
                f,
                "allocation {id} is not retained at generation {generation}"
            ),
            RegistryError::InvalidRange { offset, length } => write!(
                f,
                "the range at {offset} for {length} bytes leaves its share file"
            ),
            RegistryError::UnknownSubmission(submission) => {
                write!(f, "submission {submission} never retained a range")
            }
            RegistryError::Retired(submission) => {
                write!(f, "submission {submission} already retired")
            }
            RegistryError::TokenSpaceExhausted => {
                f.write_str("the pin token space is exhausted")
            }
            RegistryError::NotRetained { submission, key } => write!(
                f,
                "submission {submission} does not retain allocation {} at {} for {} bytes",
                key.id, key.offset, key.length
            ),
            RegistryError::Missing { id } => {
                write!(f, "no retained range names allocation {id}")
            }
            RegistryError::MissingRange { id, offset, length } => write!(
                f,
                "allocation {id} is not retained at {offset} for {length} bytes"
            ),
        }
    }
}

/// A range the registry keeps alive, and the submissions that reference it.
struct Retained {
    /// A clone of the lease keeps the section, and with it the share file's
    /// handle and mapping, alive past every guest view and page free.
    lease: Lease,
    /// How many references each live submission holds.
    submissions: BTreeMap<u64, usize>,
}

/// A submission's references, or its retirement.
enum Submission {
    Open(BTreeMap<RangeKey, usize>),
    Retired,
}

struct Registry {
    /// Retained ranges, by identity.
    retained: HashMap<RangeKey, Retained>,
    /// Every submission that retained something, open or retired. Retired
    /// rows are evicted once the map would exceed [`Registry::capacity`];
    /// the two watermarks below remember the highest evicted id of each space,
    /// so a reused number still cannot resurrect a stale range and a duplicate
    /// retirement is visible.
    submissions: HashMap<u64, Submission>,
    /// Every retired row's id, ascending.
    ///
    /// Retirement is the only way a row becomes evictable and ids are issued
    /// monotonically, so this set is exactly the eviction order: the oldest
    /// retired row is its first element. Keeping it means a retirement that
    /// pushes the map past capacity costs one bounded removal instead of a
    /// full scan and sort of `submissions` (Cycle 47 measured 577 us per pin
    /// token issued while every retirement paid that scan while the registry
    /// lock was held).
    retired: std::collections::BTreeSet<u64>,
    /// Highest retired *explicit* submission id (below [`TOKEN_BASE`]) ever
    /// evicted, or `None` before the first eviction. Monotonic: eviction is
    /// lowest-id-first and never lowers it.
    retired_watermark: Option<u64>,
    /// Highest retired *pin token* id (at or above [`TOKEN_BASE`]) ever
    /// evicted, or `None` before the first eviction.
    ///
    /// The two spaces are kept apart on purpose: a boot that retires enough
    /// pins to evict token rows must not make every small queue fence look
    /// retired, and a small fence watermark must never swallow a pin token.
    token_watermark: Option<u64>,
    /// The next pin token [`Registry::issue_token`] hands out. It is a
    /// registry field, not a process static, because issuing a token and
    /// recording it live have to happen in one critical section (see
    /// [`Registry::issue_token`]).
    next_token: u64,
    /// Soft cap on `submissions`; open rows are never evicted, so a pathological
    /// caller with more in-flight submissions than this can exceed it.
    capacity: usize,
}

impl Registry {
    fn new(capacity: usize) -> Self {
        Self {
            retained: HashMap::new(),
            submissions: HashMap::new(),
            retired: std::collections::BTreeSet::new(),
            retired_watermark: None,
            token_watermark: None,
            next_token: TOKEN_BASE,
            capacity,
        }
    }

    /// The watermark that governs `submission`, if any.
    ///
    /// Pin tokens own the space at and above [`TOKEN_BASE`]; every other id is
    /// an explicit submission (a queue fence) and keeps the historical one.
    fn watermark_for(&self, submission: u64) -> Option<u64> {
        if submission >= TOKEN_BASE {
            self.token_watermark
        } else {
            self.retired_watermark
        }
    }

    /// Advances the watermark of `submission`'s own space to at least it.
    fn advance_watermark(&mut self, submission: u64) {
        if submission >= TOKEN_BASE {
            self.token_watermark = Some(match self.token_watermark {
                Some(watermark) => watermark.max(submission),
                None => submission,
            });
        } else {
            self.retired_watermark = Some(match self.retired_watermark {
                Some(watermark) => watermark.max(submission),
                None => submission,
            });
        }
    }

    /// Issues the next pin token and records it **live** in one critical
    /// section.
    ///
    /// This is the fix for the retired-pin refusal a boot measured on its
    /// descriptor tables and root views ("the pin's submission already
    /// retired"): the seam used to allocate a token from a process static,
    /// then take this registry's lock to retain it. A retirement (and the
    /// eviction it triggers) that ran in that window could push the watermark
    /// past the not-yet-committed token, and the registry then reported it as
    /// retired even though it had never been retired by anyone. Issuing the
    /// token here, while the map is locked, means a live token is always
    /// present as `Open` and an absent token is one this registry really
    /// retired and evicted.
    ///
    /// The token stays live until [`Registry::retire`] drops its references
    /// and marks the row retired; a caller that cannot commit it retires it
    /// ([`ShareResolver::retain`]) so the row stays evictable.
    fn issue_token(&mut self) -> Result<u64, RegistryError> {
        let token = self.next_token;
        let next = token
            .checked_add(1)
            .ok_or(RegistryError::TokenSpaceExhausted)?;
        debug_assert!(
            !self.submissions.contains_key(&token),
            "a pin token must be fresh: {token} is already recorded"
        );
        self.next_token = next;
        self.submissions.insert(token, Submission::Open(BTreeMap::new()));
        Ok(token)
    }

    /// The next pin token that will be issued (tests and the census).
    #[cfg(test)]
    fn next_token(&self) -> u64 {
        self.next_token
    }

    /// The exact "is this submission retired?" predicate used by every
    /// lookup.
    ///
    /// * A present `Submission::Retired` row is retired.
    /// * A present `Submission::Open` row is live, even when its id is at or
    ///   below the watermark (an older submission can still be in flight).
    /// * An **absent** number at or below the watermark of its own space (see
    ///   [`Self::watermark_for`]) was retired and then evicted: eviction only
    ///   drops `Submission::Retired` rows, so "absent and <= watermark" can
    ///   only mean that. It must be refused exactly as if its retired row were
    ///   still here.
    /// * An absent number above the watermark was never seen: unknown.
    fn is_retired(&self, submission: u64) -> bool {
        match self.submissions.get(&submission) {
            Some(Submission::Retired) => true,
            Some(Submission::Open(_)) => false,
            None => self
                .watermark_for(submission)
                .is_some_and(|watermark| submission <= watermark),
        }
    }

    /// Drops retired rows, lowest id first, until at most `target` rows remain.
    ///
    /// Only `Submission::Retired` rows are evictable. `retire` drops every
    /// reference a submission held before it marks the row retired, so a
    /// retired row can never be named by a retained range or a live pin; the
    /// debug assertion catches a future change that breaks that.
    ///
    /// The watermark of each space advances to the highest id evicted from it
    /// and never moves backwards, so numbers evicted by an earlier call stay
    /// retired forever. The two spaces are independent (see
    /// [`Self::watermark_for`]).
    fn evict_to(&mut self, target: usize) {
        let mut excess = self.submissions.len().saturating_sub(target);
        while excess > 0 {
            let Some(submission) = self.retired.first().copied() else {
                break;
            };
            debug_assert!(
                matches!(self.submissions.get(&submission), Some(Submission::Retired)),
                "the retired set names a row that is not retired"
            );
            self.retired.remove(&submission);
            self.submissions.remove(&submission);
            self.advance_watermark(submission);
            excess -= 1;
        }
    }

    fn retain(&mut self, lease: &Lease, submission: u64) -> Result<RangeKey, RegistryError> {
        let key = RangeKey::of(&lease.range);
        if key.id == 0 {
            return Err(RegistryError::ZeroId);
        }
        if key.generation != GENERATION {
            return Err(RegistryError::StaleGeneration {
                id: key.id,
                generation: key.generation,
            });
        }
        let end = key
            .offset
            .checked_add(key.length)
            .ok_or(RegistryError::InvalidRange {
                offset: key.offset,
                length: key.length,
            })?;
        if key.length == 0
            || !key.offset.is_multiple_of(PAGE as u64)
            || !key.length.is_multiple_of(PAGE as u64)
            || end > lease.range.file_size
        {
            return Err(RegistryError::InvalidRange {
                offset: key.offset,
                length: key.length,
            });
        }
        if self.is_retired(submission) {
            return Err(RegistryError::Retired(submission));
        }
        if matches!(self.submissions.get(&submission), Some(Submission::Open(_))) {
            let Some(Submission::Open(references)) = self.submissions.get_mut(&submission) else {
                unreachable!("an open submission was checked just above");
            };
            *references.entry(key).or_insert(0) += 1;
        } else {
            // Make room before adding a row, so a new submission cannot push
            // the map past capacity while retired rows are evictable.
            self.evict_to(self.capacity.saturating_sub(1));
            let mut references = BTreeMap::new();
            references.insert(key, 1);
            self.submissions
                .insert(submission, Submission::Open(references));
        }
        self.retained
            .entry(key)
            .or_insert_with(|| Retained {
                lease: lease.clone(),
                submissions: BTreeMap::new(),
            })
            .submissions
            .entry(submission)
            .and_modify(|count| *count += 1)
            .or_insert(1);
        Ok(key)
    }

    fn release(&mut self, key: RangeKey, submission: u64) -> Result<(), RegistryError> {
        if self.is_retired(submission) {
            return Err(RegistryError::Retired(submission));
        }
        let Some(Submission::Open(references)) = self.submissions.get_mut(&submission) else {
            return Err(RegistryError::UnknownSubmission(submission));
        };
        let Some(count) = references.get_mut(&key) else {
            return Err(RegistryError::NotRetained { submission, key });
        };
        if *count > 1 {
            *count -= 1;
            if let Some(entry) = self.retained.get_mut(&key)
                && let Some(count) = entry.submissions.get_mut(&submission)
            {
                *count -= 1;
            }
            return Ok(());
        }
        references.remove(&key);
        drop_one(self, &key, submission);
        Ok(())
    }

    fn retire(&mut self, submission: u64) -> Result<usize, RegistryError> {
        if self.is_retired(submission) {
            return Err(RegistryError::Retired(submission));
        }
        let Some(Submission::Open(references)) = self.submissions.remove(&submission) else {
            return Err(RegistryError::UnknownSubmission(submission));
        };
        let mut released = 0;
        for (key, count) in &references {
            released += count;
            drop_one(self, key, submission);
        }
        self.submissions.insert(submission, Submission::Retired);
        self.retired.insert(submission);
        // Deterministic eviction point: the fence callback that retires this
        // submission is where a retired row becomes evictable. No timers and
        // no best-effort heuristics: only rows at or below `capacity` survive,
        // lowest id first.
        self.evict_to(self.capacity);
        Ok(released)
    }

    fn retained(
        &self,
        submission: u64,
        id: u64,
        generation: u64,
        offset: u64,
        length: u64,
    ) -> Result<Lease, RegistryError> {
        if self.is_retired(submission) {
            return Err(RegistryError::Retired(submission));
        }
        if !self.submissions.contains_key(&submission) {
            return Err(RegistryError::UnknownSubmission(submission));
        }
        let (mut named, mut live_generation) = (false, false);
        for (key, entry) in &self.retained {
            if key.id != id {
                continue;
            }
            named = true;
            if key.generation != generation {
                continue;
            }
            live_generation = true;
            if key.offset == offset && key.length == length {
                if entry.submissions.contains_key(&submission) {
                    return Ok(entry.lease.clone());
                }
                return Err(RegistryError::NotRetained {
                    submission,
                    key: *key,
                });
            }
        }
        if !named {
            return Err(RegistryError::Missing { id });
        }
        if !live_generation {
            return Err(RegistryError::StaleGeneration { id, generation });
        }
        Err(RegistryError::MissingRange { id, offset, length })
    }

    fn is_retained(&self, key: &RangeKey) -> bool {
        self.retained.contains_key(key)
    }
}

/// The configured capacity: [`SUBMISSIONS_CAPACITY`] unless
/// [`SUBMISSIONS_CAPACITY_ENV`] names a positive integer.
fn configured_capacity() -> usize {
    parse_capacity(std::env::var(SUBMISSIONS_CAPACITY_ENV).ok().as_deref())
}

fn parse_capacity(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(SUBMISSIONS_CAPACITY)
}

static REGISTRY: LazyLock<Mutex<Registry>> =
    LazyLock::new(|| Mutex::new(Registry::new(configured_capacity())));

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    crate::modules::lock(&REGISTRY)
}

/// Drops one reference `submission` holds on `key`.
///
/// A second release, a release after retirement, and a release by a
/// submission that never retained the range are explicit errors, not silent
/// no-ops: they mean the fence bookkeeping is wrong. The range (and its
/// backing) is dropped only when its last reference goes.
pub(crate) fn release(key: RangeKey, submission: u64) -> Result<(), RegistryError> {
    registry().release(key, submission)
}

/// Retires `submission`'s fence: drops every reference it holds and releases
/// the ranges no other submission references any more.
///
/// Returns the number of references released (a submission that retained one
/// range twice releases two). A duplicate retirement is
/// [`RegistryError::Retired`], not a silent success, and a retired
/// submission may not retain again.
///
/// Retirement is also the deterministic eviction point: once this fence is
/// retired, [`Registry::evict_to`] may drop retired rows, lowest id first, so
/// the map stays O(in-flight) over a long session.
pub(crate) fn retire(submission: u64) -> Result<usize, RegistryError> {
    registry().retire(submission)
}

/// The lease of a range that `submission` retains, checked against the
/// caller's `generation` as well.
///
/// This succeeds after the guest frees the page numbers or unmaps every view
/// showing the range: the registry, not the guest page table, keeps the
/// backing alive until retirement. A missing allocation, a stale generation,
/// a window nobody retained, and a reference from another (or a retired or
/// evicted) submission are all explicit errors.
pub(crate) fn retained(
    submission: u64,
    id: u64,
    generation: u64,
    offset: u64,
    length: u64,
) -> Result<Lease, RegistryError> {
    registry().retained(submission, id, generation, offset, length)
}

/// Whether the registry still keeps `key`'s backing alive (tests and the
/// host's audit path).
pub(crate) fn is_retained(key: RangeKey) -> bool {
    registry().is_retained(&key)
}

/// A snapshot of the registry's bounds, for tests: how many submission rows
/// and retained ranges it holds, its capacity, and both eviction watermarks.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegistryBounds {
    pub(crate) submissions: usize,
    pub(crate) retained: usize,
    pub(crate) capacity: usize,
    /// Highest evicted explicit (queue-fence) submission id.
    pub(crate) watermark: Option<u64>,
    /// Highest evicted pin token id.
    pub(crate) token_watermark: Option<u64>,
}

/// The registry's current bounds. Test-only: production code must not depend
/// on a particular eviction moment.
#[cfg(test)]
pub(crate) fn bounds() -> RegistryBounds {
    let registry = registry();
    RegistryBounds {
        submissions: registry.submissions.len(),
        retained: registry.retained.len(),
        capacity: registry.capacity,
        watermark: registry.retired_watermark,
        token_watermark: registry.token_watermark,
    }
}

/// Removes `submission`'s reference to `key`, dropping the retained range
/// (and the backing with it) when no submission references it any more.
fn drop_one(registry: &mut Registry, key: &RangeKey, submission: u64) {
    let empty = match registry.retained.get_mut(key) {
        Some(entry) => {
            entry.submissions.remove(&submission);
            entry.submissions.is_empty()
        }
        None => return,
    };
    if empty {
        registry.retained.remove(key);
    }
}

/// Why a range is [`ResolveError::NotContiguous`].
///
/// The two shapes need different fixes, so the refusal names which one it is
/// and each moves its own bounded counter ([`not_contiguous_refusals`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotContiguous {
    /// A page's share-file index is not the one after the previous page: the
    /// guest's own page mapping is not monotonic inside one allocation (a free
    /// list, a mirrored ring, or pages reused out of order). The range's bytes
    /// are not contiguous in the file, so no single window names them.
    PageGap,
    /// A page belongs to a section with no share file (the pagefile fallback,
    /// or a file this provider did not create), next to a shared page. There is
    /// no share id for it, so no one prefix can cover the range.
    UnsharedSection,
}

impl NotContiguous {
    /// The fixed census word for this cause.
    fn name(self) -> &'static str {
        match self {
            Self::PageGap => "page-index-gap",
            Self::UnsharedSection => "unshared-section",
        }
    }
}

/// Why an existing guest range could not be resolved to a share file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolveError {
    /// Zero length.
    Empty,
    /// `at + len` or the rounded page boundary does not fit.
    OutOfBounds,
    /// Not every page of the range is shown by a tracked view.
    NotMapped,
    /// Every page of the range is committed readable guest memory, but no
    /// share backing covers it: it lives in the title's own allocation.
    TitleCommitted,
    /// The views do not show one contiguous run of one section. The cause says
    /// which of the two shapes it is, so a boot's census can separate them.
    NotContiguous(NotContiguous),
    /// The range spans two share files. One wire allocation id names exactly
    /// one file, so the range cannot be expressed as one binding. The two
    /// ids and lengths are named; a path and the bytes themselves never are.
    CrossBacking {
        first_id: u64,
        first_length: u64,
        second_id: u64,
        second_length: u64,
    },
    /// The backing is not this session's: a foreign id or generation.
    Stale,
    /// The section is pagefile-backed (provider unset or unavailable).
    Pagefile,
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResolveError::Empty => f.write_str("the range is empty"),
            ResolveError::OutOfBounds => f.write_str("the range leaves its section"),
            ResolveError::NotMapped => f.write_str("the range is not mapped by tracked views"),
            ResolveError::TitleCommitted => f.write_str(
                "the range is committed title memory with no host-visible share backing",
            ),
            ResolveError::NotContiguous(NotContiguous::PageGap) => f.write_str(
                "the range is not one contiguous shared allocation: its pages are not \
                 consecutive in the section",
            ),
            ResolveError::NotContiguous(NotContiguous::UnsharedSection) => f.write_str(
                "the range is not one contiguous shared allocation: a page belongs to a \
                 section with no share file",
            ),
            ResolveError::CrossBacking {
                first_id,
                first_length,
                second_id,
                second_length,
            } => write!(
                f,
                "the range spans share allocations {first_id} ({first_length} bytes) \
                 and {second_id} ({second_length} bytes)"
            ),
            ResolveError::Stale => {
                f.write_str("the range's backing is stale or not this session's")
            }
            ResolveError::Pagefile => {
                f.write_str("the range's section has no host-visible backing")
            }
        }
    }
}

// A test's per-thread share directory override: `Some(Some(path))` configures
// the provider and `Some(None)` forces it unconfigured, whatever the process
// environment says. Absent, the tests fall back to the variable itself.
#[cfg(test)]
thread_local! {
    static DIRECTORY_OVERRIDE: std::cell::RefCell<Option<Option<PathBuf>>> =
        const { std::cell::RefCell::new(None) };
}

/// The directory variable as this process currently sees it.
fn read_directory() -> Option<PathBuf> {
    std::env::var_os(DIRECTORY)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// The configured directory, if any.
///
/// A non-test build resolves it once, at the first section creation, so every
/// later section sees the same session directory even if something changes
/// the environment (the launcher sets it before the process starts). Tests
/// re-read it so a test can set or clear the variable between sections, and
/// they may install a thread-local override instead.
fn directory() -> Option<PathBuf> {
    #[cfg(test)]
    {
        if let Some(directory) = DIRECTORY_OVERRIDE.with(|slot| slot.borrow().clone()) {
            return directory;
        }
        return read_directory();
    }
    #[cfg(not(test))]
    {
        static RESOLVED: OnceLock<Option<PathBuf>> = OnceLock::new();
        RESOLVED.get_or_init(read_directory).clone()
    }
}

/// A fresh, monotonic, non-zero id. `None` only if the counter would wrap.
fn next_id() -> Option<u64> {
    NEXT_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .ok()
}

/// Whether a share directory is configured for this session.
///
/// The Metal launcher sets [`DIRECTORY`] before the title runs; a reference
/// session leaves it unset. A non-test build resolves it once, at the first
/// section creation (or the first committed region), so every later call sees
/// the same answer.
pub(crate) fn configured() -> bool {
    directory().is_some()
}

/// Allocates a fresh view for a committed D3D12 readback buffer. The buffer
/// owns the view and Metal writes directly to the same file-backed bytes.
pub(super) fn allocate_readback(size: usize, alignment: usize) -> Option<(NonNull<u8>, u64)> {
    let Ok(section) = section(size) else {
        return None;
    };
    let (low, high) = super::address_range(super::GRAPHICS);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: low as *mut c_void,
        HighestEndingAddress: high as *mut c_void,
        Alignment: alignment.max(PAGE),
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: this reserves fresh address space, owned only by this call.
    let placeholder = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            section.map_size,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            &mut parameter,
            1,
        )
    };
    let Some(address) = NonNull::new(placeholder.cast::<u8>()) else {
        discard(section);
        return None;
    };
    let at = address.as_ptr() as usize;
    if !map_section_placeholder(at, &section) {
        // SAFETY: an unsuccessful map leaves the reservation owned here.
        unsafe { VirtualFree(placeholder, 0, MEM_RELEASE) };
        discard(section);
        return None;
    }

    let id = section.share.as_ref().expect("a file-backed section").id;
    let len = section.map_size;
    victory_gpu::title_memory_remapped(at, len);
    victory_gpu::guest_va::record_detail(
        victory_gpu::guest_va::Op::Map,
        at,
        len,
        PAGE_READWRITE,
        "xmem.readback",
        Arc::as_ptr(&section) as u64,
    );
    let mut physical = super::physical();
    physical.views.insert(at, (len, super::Slice { section, index: 0 }));
    physical.views_changed();
    tracing::info!(
        address = format_args!("{at:#x}"),
        bytes = size,
        allocation = id,
        "allocated share-backed committed readback buffer"
    );
    Some((address, id))
}

/// Retires only the view originally allocated for this buffer. Its file ID
/// stays unique for the session, including any outstanding host reference.
pub(super) fn free_readback(address: NonNull<u8>, id: u64) {
    let at = address.as_ptr() as usize;
    let mut physical = super::physical();
    let Some((len, slice)) = physical.views.get(&at) else {
        return;
    };
    if slice.index != 0
        || *len != slice.section.map_size
        || slice.section.share.as_ref().is_none_or(|share| share.id != id)
    {
        return;
    }
    // SAFETY: this is the provider's original mapped view and the view table
    // is locked until the reservation is released.
    let unmapped = unsafe {
        UnmapViewOfFile2(
            GetCurrentProcess(),
            MEMORY_MAPPED_VIEW_ADDRESS { Value: address.as_ptr().cast() },
            MEM_PRESERVE_PLACEHOLDER,
        )
    };
    if unmapped == 0 {
        tracing::warn!(id, error = %io::Error::last_os_error(), "readback unmap failed");
        return;
    }
    let len = *len;
    physical.views.remove(&at);
    physical.views_changed();
    victory_gpu::title_memory_remapped(at, len);
    // SAFETY: the unmap restored the reservation, which this buffer owns.
    if unsafe { VirtualFree(address.as_ptr().cast(), 0, MEM_RELEASE) } == 0 {
        tracing::warn!(id, error = %io::Error::last_os_error(), "readback reservation release failed");
    }
}

/// Replaces a reservation owned by the caller with the section's full view.
fn map_section_placeholder(at: usize, section: &Section) -> bool {
    // SAFETY: the caller holds a fresh placeholder of this section's size.
    let view = unsafe {
        MapViewOfFile3(
            section.handle,
            GetCurrentProcess(),
            at as *const c_void,
            0,
            section.map_size,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    view.Value as usize == at
}

/// Backs a new physical-page section of `size` bytes with a file in the
/// configured directory and maps it.
///
/// `size` is the allocation's real size. The file and its section are sized to
/// the next whole 64 KiB page instead, but the returned [`Section`] keeps
/// `size`, so the padding tail is never guest-visible. The caller falls back
/// to the pagefile on any error; the error stays precise so the fallback is
/// never mistaken for a shared section. A file created before a later failure
/// is removed again, so a failed allocation leaves no file for a section that
/// never existed.
pub(crate) fn section(size: usize) -> Result<Arc<Section>, Failure> {
    install_if_metal();
    let Some(directory) = directory() else {
        return Err(Failure::Unconfigured);
    };
    if size == 0 {
        return Err(Failure::Size(size));
    }
    let map_size = size
        .checked_next_multiple_of(PAGE)
        .ok_or(Failure::Size(size))?;
    std::fs::create_dir_all(&directory).map_err(|error| Failure::Directory {
        path: directory.clone(),
        error,
    })?;
    let (id, file, path) = create_file(&directory, map_size)?;
    let backing = Backing::new(id, GENERATION, path, file);
    match super::file_section_sized(&backing._file, size, map_size, Some(backing.clone())) {
        Some(section) => Ok(section),
        None => {
            let error = io::Error::last_os_error();
            let path = backing.path.clone();
            drop(backing);
            // Nothing can have leased a section that was never returned.
            let _ = std::fs::remove_file(&path);
            Err(Failure::Mapping(error))
        }
    }
}

/// Creates and sizes the share file, never writing its contents. A name that
/// already exists is skipped (and therefore never reused) rather than
/// truncated.
fn create_file(directory: &Path, size: usize) -> Result<(u64, File, PathBuf), Failure> {
    for _ in 0..ATTEMPTS {
        let Some(id) = next_id() else {
            return Err(Failure::Exhausted);
        };
        let path = directory.join(format!("{id:016x}.bin"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => {
                // Sizing is not writing: a multi-GiB heap must stay sparse.
                if let Err(error) = file.set_len(size as u64) {
                    drop(file);
                    // No section exists yet, so the file must not outlive the
                    // failed allocation.
                    let _ = std::fs::remove_file(&path);
                    return Err(Failure::Length { path, error });
                }
                return Ok((id, file, path));
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(Failure::Create { path, error }),
        }
    }
    Err(Failure::Exhausted)
}

/// How a freshly committed host region was left by
/// [`back_committed_region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommittedBacking {
    /// A share view covers the region now; the resolver finds it.
    Shared,
    /// The provider is off, the region is already tracked, or the share path
    /// could not serve it: the caller's host allocation is untouched.
    Unchanged,
    /// The share path released the host region and could not restore it: the
    /// caller must not return `at`.
    Lost,
}

/// Why [`back_committed_region`] left a committed region `Unchanged` (or, for
/// [`CommittedBacking::Shared`], that it was backed).
///
/// A refused "committed title memory with no host-visible share backing" is
/// decided here, at commit time, so the boot has to be able to say whether the
/// region was never ours to back or whether this path declined it. The counts
/// are five bounded atomics, never a per-region list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommitOutcome {
    /// The region is now a view of a share file.
    Shared,
    /// The commit is not a whole readable allocation at its own base (for
    /// instance a commit inside a larger reservation): releasing it would
    /// release memory the title still owns, so it is left alone.
    NotOwnCommit,
    /// A tracked view already covers the address: the title reused it.
    Overlap,
    /// The provider is off or could not create/map the file.
    Provider,
    /// The region was released and could not be restored. Not a silent state:
    /// the caller must not return the address.
    Lost,
}

impl CommitOutcome {
    /// The fixed census name, in [`commit_outcome_counts`] order.
    const NAMES: [&'static str; 5] = [
        "shared",
        "not-own-commit",
        "overlap",
        "provider",
        "lost",
    ];
}

static COMMIT_OUTCOMES: [AtomicU64; CommitOutcome::NAMES.len()] =
    [const { AtomicU64::new(0) }; CommitOutcome::NAMES.len()];

/// Counts one [`CommitOutcome`], logging the first commit of each
/// power-of-two count.
///
/// The log is what names Boot #49's 13-event class: a refusal logged later as
/// committed title memory says here whether the commit was never ours to back,
/// was already tracked, or found no provider. Bounded by the counters' bit
/// width, never one line per allocation.
fn note_commit_outcome(outcome: CommitOutcome) {
    let index = match outcome {
        CommitOutcome::Shared => 0,
        CommitOutcome::NotOwnCommit => 1,
        CommitOutcome::Overlap => 2,
        CommitOutcome::Provider => 3,
        CommitOutcome::Lost => 4,
    };
    let Some(count) = COMMIT_OUTCOMES.get(index) else {
        return;
    };
    let count = count
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
            count.checked_add(1)
        })
        .map(|previous| previous + 1)
        .unwrap_or(u64::MAX);
    if count.is_power_of_two() {
        tracing::warn!(
            counter = "xmem_commit_backing",
            count,
            outcome = CommitOutcome::NAMES[index],
            "xmem share resolver: a committed region's backing"
        );
    }
}

/// The committed-region outcomes in [`CommitOutcome::NAMES`] order.
pub(crate) fn commit_outcome_counts() -> [u64; CommitOutcome::NAMES.len()] {
    std::array::from_fn(|index| {
        COMMIT_OUTCOMES
            .get(index)
            .map_or(0, |count| count.load(Ordering::Relaxed))
    })
}

/// Backs a freshly committed host region with a share file, in place, without
/// changing its address, size, state or protection.
///
/// The caller has just obtained `[at, at + size)` from the host as committed
/// readable/writable memory and has not returned it to the guest yet: that is
/// the one moment the region can be swapped for a view of a share file without
/// moving the address or losing bytes. Only a whole allocation (its own base,
/// exactly `size` rounded up to pages) is backed: a commit inside a larger
/// reservation would have to release the reservation to become a placeholder,
/// so it is left untouched. A reservation is not a commit and never reaches
/// this function, so a large reservation creates no file; only the bytes
/// actually committed get one. The file and view are page-rounded; a size
/// that is not a page multiple (the title's 19680-byte blocks) keeps its real
/// size in the section, so its padding tail never resolves.
///
/// On the share path the region is released, a placeholder is reserved at the
/// same address, a view of a new section file is mapped over it and the view
/// is registered in the page table so [`resolve_guest_range`] can answer a
/// buffer sub-range. If any step fails the anonymous commit is restored at the
/// same address and [`CommittedBacking::Unchanged`] is returned; only a failed
/// restore is [`CommittedBacking::Lost`].
///
/// This is additive: it never reinterprets `MEM_RESERVE`/`MEM_COMMIT` or the
/// placeholder flags, and it runs only after the caller's own host allocation
/// has already succeeded.
pub(crate) fn back_committed_region(
    at: usize,
    size: usize,
    created_reservation: bool,
) -> CommittedBacking {
    install_if_metal();
    if at == 0 || size == 0 || !at.is_multiple_of(PAGE) || directory().is_none() {
        note_commit_outcome(CommitOutcome::Provider);
        return CommittedBacking::Unchanged;
    }
    // The file and the placeholder are whole pages: a title allocation whose
    // size is not a page multiple is rounded up for the backing only, exactly
    // as `share::section` rounds a section. The guest keeps its real size.
    let Some(map_size) = size.checked_next_multiple_of(PAGE) else {
        note_commit_outcome(CommitOutcome::Provider);
        return CommittedBacking::Unchanged;
    };
    let Some(end) = at.checked_add(map_size) else {
        note_commit_outcome(CommitOutcome::Provider);
        return CommittedBacking::Unchanged;
    };
    // At the base of an existing reservation VirtualQuery can describe just
    // the newly committed prefix. Releasing it would also free the reserved
    // suffix. Only this call's own fresh reservation can be exchanged.
    if !created_reservation || !own_commit(at, size, map_size) {
        note_commit_outcome(CommitOutcome::NotOwnCommit);
        return CommittedBacking::Unchanged;
    }
    // A title may reuse an address it already maps: never disturb a tracked
    // view there.
    if overlaps(&super::physical(), at, end) {
        note_commit_outcome(CommitOutcome::Overlap);
        return CommittedBacking::Unchanged;
    }
    let Ok(section) = section(size) else {
        // The provider could not create the file or mapping: the host
        // allocation stands exactly as it was.
        note_commit_outcome(CommitOutcome::Provider);
        return CommittedBacking::Unchanged;
    };
    // SAFETY: `at` is the base of the fresh host allocation this call made and
    // has not returned to the guest; nothing else references it.
    if unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) } == 0 {
        discard(section);
        note_commit_outcome(CommitOutcome::Provider);
        return CommittedBacking::Unchanged;
    }
    // C70: the commit the caller just made is released here and replaced.
    // The next two events (a map, or a lost restore) say what the title's
    // range became.
    victory_gpu::guest_va::record(
        victory_gpu::guest_va::Op::Release,
        at,
        map_size,
        PAGE_NOACCESS,
        "xmem.share",
    );
    // SAFETY: `[at, at + map_size)` is free address space just released: the
    // original allocation was this page-rounded size (`own_commit` proved it).
    let placeholder = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            at as *const c_void,
            map_size,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    };
    if placeholder as usize != at {
        discard(section);
        return restore_or_lost(at, map_size);
    }
    if !map_section_placeholder(at, &section) {
        // SAFETY: the placeholder above; release it before restoring.
        unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
        discard(section);
        return restore_or_lost(at, map_size);
    }
    // C70: the title's committed range is a view of the share file again.
    // C80: `detail` is the section identity, so a fault dump can name another
    // guest address backed by the same physical bytes.
    victory_gpu::guest_va::record_detail(
        victory_gpu::guest_va::Op::Map,
        at,
        map_size,
        PAGE_READWRITE,
        "xmem.share",
        Arc::as_ptr(&section) as u64,
    );
    // The bytes at these addresses are new (a zeroed commit): pages the GPU
    // side guarded for the old contents are stale.
    victory_gpu::title_memory_remapped(at, map_size);
    let mut physical = super::physical();
    physical
        .views
        .insert(at, (map_size, super::Slice { section, index: 0 }));
    physical.views_changed();
    note_commit_outcome(CommitOutcome::Shared);
    CommittedBacking::Shared
}

/// The protections that let the host read committed bytes. `PAGE_NOACCESS`
/// and `PAGE_GUARD` are committed but not readable (a guard page faults on
/// read), so they never count as host-visible.
fn readable(protect: u32) -> bool {
    protect & 0xff != PAGE_NOACCESS && protect & PAGE_GUARD == 0
}

/// One virtual-memory region as the host's query reports it.
fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a live process handle and a writable structure of the right size.
    let written = unsafe {
        VirtualQueryEx(
            GetCurrentProcess(),
            at as *const c_void,
            &mut info,
            std::mem::size_of_val(&info),
        )
    };
    (written == std::mem::size_of_val(&info)).then_some(info)
}

/// Whether `[at, stop)` is committed, readable guest memory as one or more
/// host regions. Used only to name an unbacked range precisely: it never
/// grants bytes and never creates a backing.
fn committed_readable(at: usize, stop: usize) -> bool {
    let mut cursor = at;
    while cursor < stop {
        let Some(info) = query(cursor) else {
            return false;
        };
        if info.State != MEM_COMMIT || !readable(info.Protect) {
            return false;
        }
        // A Windows protection or commit boundary can occur within one
        // 64 KiB XMem page. Only the queried host region was validated.
        let end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if end <= cursor {
            return false;
        }
        cursor = end.min(stop);
    }
    true
}

/// Whether `at` is the base of one committed, readable host allocation of
/// exactly `map_size` page-rounded bytes. Only such a region can be released
/// with `MEM_RELEASE` and replaced without touching a larger reservation, so
/// only it is backed; a commit inside a reservation is left untouched.
fn own_commit(at: usize, size: usize, map_size: usize) -> bool {
    query(at).is_some_and(|info| {
        info.BaseAddress as usize == at
            && info.AllocationBase as usize == at
            && info.State == MEM_COMMIT
            && info.RegionSize >= size
            && info.RegionSize <= map_size
            && readable(info.Protect)
    })
}

/// Whether a tracked view overlaps `[at, at + size)`.
fn overlaps(physical: &super::Physical, at: usize, end: usize) -> bool {
    physical
        .views
        .range(..end)
        .next_back()
        .is_some_and(|(base, (size, _))| base.saturating_add(*size) > at)
}

/// Restores the anonymous commit the caller's allocation had, in place.
fn restore_or_lost(at: usize, size: usize) -> CommittedBacking {
    // SAFETY: `[at, at + size)` was just released; restoring the same commit
    // the caller's call already returned.
    let restored = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            at as *const c_void,
            size,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    if restored as usize == at {
        note_commit_outcome(CommitOutcome::Provider);
        // C70: the anonymous commit is back at the same address.
        victory_gpu::guest_va::record(
            victory_gpu::guest_va::Op::Map,
            at,
            size,
            PAGE_READWRITE,
            "xmem.share.restore",
        );
        CommittedBacking::Unchanged
    } else {
        note_commit_outcome(CommitOutcome::Lost);
        // C70: the caller's commit was released and the restore landed
        // elsewhere; `at` stays unmapped and `XMemVirtualAlloc` returns null.
        victory_gpu::guest_va::record(
            victory_gpu::guest_va::Op::Release,
            at,
            size,
            0,
            "xmem.share.lost",
        );
        CommittedBacking::Lost
    }
}

/// Drops a section that was never mapped and removes its share file: nothing
/// can have leased it.
fn discard(section: Arc<Section>) {
    let path = section.share.as_ref().map(|backing| backing.path.clone());
    drop(section);
    if let Some(path) = path {
        let _ = std::fs::remove_file(path);
    }
}

/// Cross-backing refusals seen in this process, as a bounded census: the
/// count is the whole state, never a list of ranges, and a log line is
/// emitted only when the count is a power of two.
static CROSS_BACKING_REFUSALS: AtomicU64 = AtomicU64::new(0);

/// The census counter's name, for the one log line per power of two.
const CROSS_BACKING_COUNTER: &str = "xmem_cross_backing_refusals";

/// How many guest ranges have been refused because they span two share files.
///
/// Bounded and monotonic for the process: one atomic, no per-range map, so a
/// title that asks for the same cross-file span every frame cannot grow the
/// resolver's memory.
pub(crate) fn cross_backing_refusals() -> u64 {
    CROSS_BACKING_REFUSALS.load(Ordering::Relaxed)
}

/// Whether two backings name one share file.
///
/// Ids are monotonic and never reused and the file is never truncated or
/// unlinked by this process, so one nonzero id plus one generation is one file
/// for the life of the session. The comparison is on the *file identity*, not
/// the section object: a range may be shown by two sections over that file (the
/// page table clones one section per view, but nothing forbids a second section
/// for a sub-range), and the wire still names it with one allocation id.
fn same_share_file(first: &Backing, second: &Backing) -> bool {
    first.id != 0 && first.id == second.id && first.generation == second.generation
}

/// Counts one cross-backing refusal and returns the exact error for it.
///
/// The message names only the two allocation ids and their file lengths, both
/// of which the caller's requested range already touches. It never names a
/// path and never records the guest's bytes.
fn cross_backing(
    first: &Backing,
    first_length: u64,
    second: &Backing,
    second_length: u64,
) -> ResolveError {
    let count = CROSS_BACKING_REFUSALS
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
            count.checked_add(1)
        })
        .map(|previous| previous + 1)
        .unwrap_or(u64::MAX);
    if count.is_power_of_two() {
        tracing::warn!(
            counter = CROSS_BACKING_COUNTER,
            count,
            first_id = first.id,
            first_length,
            second_id = second.id,
            second_length,
            "xmem share resolver: a guest range spans two share files"
        );
    }
    ResolveError::CrossBacking {
        first_id: first.id,
        first_length,
        second_id: second.id,
        second_length,
    }
}

/// Page-index gaps refused in this process: one bounded atomic, no per-range
/// state.
static PAGE_GAP_REFUSALS: AtomicU64 = AtomicU64::new(0);

/// Ranges refused because a shared page sat next to a section with no share
/// file: one bounded atomic, no per-range state.
static UNSHARED_SECTION_REFUSALS: AtomicU64 = AtomicU64::new(0);

/// The two not-contiguous refusal counts, `(page-index gaps, unshared
/// sections)`.
///
/// Bounded and monotonic for the process, so a title that asks for the same
/// fragmented range every draw costs two counters, never a map. Boot #49
/// carried 17 such refusals with one shared reason; this splits them, and the
/// test asserts a multi-slice range moves neither.
///
/// Each count is of *distinct* refusals of an unchanged view table: a repeated
/// request for a range already refused reads the memo instead of walking, so a
/// retried bind does not inflate the number. A boot that reports 256 here is
/// 256 ranges whose pages really do not form one window.
pub(crate) fn not_contiguous_refusals() -> (u64, u64) {
    (
        PAGE_GAP_REFUSALS.load(Ordering::Relaxed),
        UNSHARED_SECTION_REFUSALS.load(Ordering::Relaxed),
    )
}

/// Counts one not-contiguous refusal and returns the exact error for it.
///
/// The page-gap spelling keeps the fixed reason word Boot #49 measured; the
/// unshared-section spelling extends it with the page that has no share file,
/// and both still contain "contiguous", so the created-range census keeps
/// counting them as the fragmented class unless it matches the longer word
/// first.
fn not_contiguous(cause: NotContiguous) -> ResolveError {
    let counter = match cause {
        NotContiguous::PageGap => &PAGE_GAP_REFUSALS,
        NotContiguous::UnsharedSection => &UNSHARED_SECTION_REFUSALS,
    };
    let count = counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
            count.checked_add(1)
        })
        .map(|previous| previous + 1)
        .unwrap_or(u64::MAX);
    if count.is_power_of_two() {
        tracing::warn!(
            counter = "xmem_not_contiguous_refusals",
            count,
            cause = cause.name(),
            "xmem share resolver: a guest range is not one contiguous share window"
        );
    }
    ResolveError::NotContiguous(cause)
}

/// The most distinct not-contiguous refusals the memo below keeps.
///
/// Boot #123l logged 256 page-gap refusals; the one range the host named was a
/// 174 MiB placed resource (2,784 pages of one section) refused 64 times, and
/// every retry walked all 2,784 pages to reach the same verdict. The memo
/// answers a repeat with one lookup. A title that touches more distinct
/// fragmented ranges than this keeps walking the ones beyond it, never growing
/// the resolver.
const REFUSAL_MEMO_LIMIT: usize = 256;

/// The not-contiguous refusals already decided for the current view table.
///
/// A verdict depends on the mapped views alone (a page's section, its index in
/// it, and whether that section has a share file), never on the guest's bytes,
/// the host's commit state or time. [`super::Physical::views_epoch`] is bumped
/// by every view change, so a row recorded under an older epoch is dropped
/// rather than trusted: a range refused while it was fragmented still resolves
/// once the guest repairs the mapping.
#[derive(Default)]
struct RefusalMemo {
    /// The `views_epoch` every row was recorded under.
    epoch: u64,
    rows: HashMap<(usize, usize), NotContiguous>,
}

static REFUSAL_MEMO: LazyLock<Mutex<RefusalMemo>> =
    LazyLock::new(|| Mutex::new(RefusalMemo::default()));

/// The cause already decided for the exact request `[at, at + len)` under
/// `epoch`, if the view table is the one it was decided from.
fn memo_refusal(epoch: u64, at: usize, len: usize) -> Option<NotContiguous> {
    let mut memo = crate::modules::lock(&REFUSAL_MEMO);
    if memo.epoch != epoch {
        memo.epoch = epoch;
        memo.rows.clear();
        return None;
    }
    memo.rows.get(&(at, len)).copied()
}

/// Records one refusal for the exact request `[at, at + len)`.
///
/// Keyed by the request, not by the page-rounded span: two requests that round
/// to one window can still differ in the bytes they ask for, and only the
/// exact repeat is the same question.
fn memoize_refusal(epoch: u64, at: usize, len: usize, cause: NotContiguous) {
    let mut memo = crate::modules::lock(&REFUSAL_MEMO);
    if memo.epoch != epoch {
        memo.epoch = epoch;
        memo.rows.clear();
    }
    if memo.rows.len() >= REFUSAL_MEMO_LIMIT && !memo.rows.contains_key(&(at, len)) {
        // More distinct fragmented ranges than the memo holds: the next
        // request walks again instead of the memo growing without bound.
        memo.rows.clear();
    }
    memo.rows.insert((at, len), cause);
}

/// Counts and remembers one not-contiguous refusal, then returns it.
///
/// The counter therefore counts *distinct* refusals of an unchanged view table,
/// not one per bind: a refused table that is retried every frame moves it once
/// and costs one walk, which is what makes the boot's census read as ranges
/// rather than as retries.
fn not_contiguous_at(epoch: u64, at: usize, len: usize, cause: NotContiguous) -> ResolveError {
    memoize_refusal(epoch, at, len, cause);
    not_contiguous(cause)
}

/// Why a range resolved into committed guest memory with no share file.
///
/// [`ResolveError::TitleCommitted`] is genuinely fatal for a compute root view
/// only when the host would have to read bytes the guest owns and may write at
/// any time. The cause says whether the provider could ever have backed the
/// page; the four shapes are counted by [`title_committed_refusals`] so a boot
/// can name the class instead of counting one undifferentiated refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TitleCommittedCause {
    /// No share directory was configured: no file could have been created.
    ProviderOff,
    /// The queried committed region begins inside a host reservation.
    /// This describes its layout and does not imply an XMem caller.
    SubCommit,
    /// The queried region begins at the reservation base. It can be an
    /// external allocation, an existing reservation's committed prefix, or
    /// an XMem allocation that the backing provider declined.
    OutsideXmem,
    /// The host query did not describe the page.
    Unclassified,
}

impl TitleCommittedCause {
    /// The fixed census name, in [`title_committed_refusals`] order.
    const NAMES: [&'static str; 4] = [
        "provider-off",
        "sub-commit",
        "outside-xmem",
        "unclassified",
    ];
}

/// Counts of [`TitleCommittedCause`], in [`TitleCommittedCause::NAMES`] order.
static TITLE_COMMITTED: [AtomicU64; TitleCommittedCause::NAMES.len()] =
    [const { AtomicU64::new(0) }; TitleCommittedCause::NAMES.len()];

/// The committed-title-memory refusal counts, by cause.
///
/// Bounded and monotonic for the process: four atomics, no per-range state, so
/// a title that binds the same unbacked page every frame costs four counters.
pub(crate) fn title_committed_refusals() -> [u64; TitleCommittedCause::NAMES.len()] {
    std::array::from_fn(|index| {
        TITLE_COMMITTED
            .get(index)
            .map_or(0, |count| count.load(Ordering::Relaxed))
    })
}

/// Classifies a committed-title-memory refusal from the provider state and
/// the host's query for its first unshown page.
///
/// Kept separate from the counter so every cause is decidable and testable on
/// its own, without the live process's memory. The four conditions are
/// exclusive: no provider at all, the base of its own committed allocation,
/// a page inside a larger committed allocation, and a page the host would not
/// describe.
fn classify_title_committed(
    provider_configured: bool,
    info: Option<MEMORY_BASIC_INFORMATION>,
) -> TitleCommittedCause {
    if !provider_configured {
        return TitleCommittedCause::ProviderOff;
    }
    match info {
        Some(info) if info.BaseAddress == info.AllocationBase => {
            TitleCommittedCause::OutsideXmem
        }
        Some(_) => TitleCommittedCause::SubCommit,
        None => TitleCommittedCause::Unclassified,
    }
}

/// Classifies and counts one `TitleCommitted` refusal at the first unshown
/// page, then returns it unchanged.
///
/// This classifies the queried layout. A backing decision requires the
/// allocation's actual provenance and cannot be inferred at bind time.
fn title_committed(at: usize) -> ResolveError {
    let region = query(at);
    let cause = classify_title_committed(directory().is_some(), region);
    let index = match cause {
        TitleCommittedCause::ProviderOff => 0,
        TitleCommittedCause::SubCommit => 1,
        TitleCommittedCause::OutsideXmem => 2,
        TitleCommittedCause::Unclassified => 3,
    };
    let Some(counter) = TITLE_COMMITTED.get(index) else {
        return ResolveError::TitleCommitted;
    };
    let count = counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
            count.checked_add(1)
        })
        .map(|previous| previous + 1)
        .unwrap_or(u64::MAX);
    if count.is_power_of_two() {
        tracing::warn!(
            counter = "xmem_title_committed_refusals",
            count,
            cause = TitleCommittedCause::NAMES[index],
            address = format_args!("{at:#x}"),
            allocation_base = format_args!("{:#x}", region.map_or(0, |info| info.AllocationBase as usize)),
            region_base = format_args!("{:#x}", region.map_or(0, |info| info.BaseAddress as usize)),
            allocation_event = ?victory_gpu::guest_va::allocation_event(at),
            "xmem share resolver: committed title memory has no share file"
        );
    }
    ResolveError::TitleCommitted
}

/// Resolves the guest byte range `[at, at + len)` to a share file, offset and
/// length.
///
/// `at` and `len` need not be 64 KiB aligned: the result starts at the page
/// containing `at` and covers every page the range touches, so the host can
/// map it. The whole rounded span must be shown by the existing tracked
/// views and be one contiguous run of pages of one section, all within the
/// section. The views may be split at any page boundary, several sections may
/// show one share file (same id and generation), and the same section may be
/// shown by several adjacent views: they all still produce one window. In
/// particular, a range whose last byte is mapped is still refused if rounding
/// it would reach an unmapped or foreign page: never grant a page the guest did
/// not map.
///
/// A range whose pages come from two different share files is
/// [`ResolveError::CrossBacking`]: one wire allocation id names one file, so
/// there is no honest single window for it. That refusal is counted in the
/// bounded [`cross_backing_refusals`] census and logs the two allocation ids
/// and lengths on the first bind of each power-of-two count. A range that leaves
/// one file's consecutive pages for any other reason is
/// [`ResolveError::NotContiguous`], counted by cause in
/// [`not_contiguous_refusals`] and remembered per exact range: no window is
/// invented, no page is trimmed, and a refused table retried every bind reads
/// the same verdict instead of walking the range again.
///
/// This takes the physical-page lock once for the whole walk (each page is a
/// range query on the views, not a second acquisition); the returned lease
/// keeps the section (and its file) alive with an `Arc`.
pub(crate) fn resolve_guest_range(at: usize, len: usize) -> Result<Lease, ResolveError> {
    let _lookup = victory_gpu::guest_timing::guard(victory_gpu::guest_timing::Bucket::XmemLookup);
    install_if_metal();
    if len == 0 {
        return Err(ResolveError::Empty);
    }
    let end = at.checked_add(len).ok_or(ResolveError::OutOfBounds)?;
    // The page containing the first byte and the page boundary after the
    // last: a byte range may share pages with bytes the caller does not own,
    // so rounding must not wrap either.
    let start = at & !(PAGE - 1);
    let stop = end.checked_add(PAGE - 1).ok_or(ResolveError::OutOfBounds)? & !(PAGE - 1);
    let physical = super::physical();
    // A not-contiguous verdict is a function of the views alone. While the
    // view table is unchanged, the exact same request has the exact same
    // answer, and walking 2,784 pages to reach it again is pure cost.
    let epoch = physical.views_epoch;
    if let Some(cause) = memo_refusal(epoch, at, len) {
        return Err(ResolveError::NotContiguous(cause));
    }
    let mut section: Option<Arc<Section>> = None;
    let mut first_index = None;
    let mut next_index = None;
    // Walk the tracked views one 64 KiB page at a time. A view may show many
    // pages, and one section may be shown by several adjacent views; only the
    // section-level order matters, not where the views happen to be split.
    let mut page = start;
    while page < stop {
        #[cfg(test)]
        WALKED.with(|walked| walked.set(walked.get() + 1));
        let Some((base, _size, slice)) = view_at(&physical, page) else {
            // A page no view shows may still be committed guest memory (the
            // title's own allocator): name that precisely instead of reading
            // like an `xmem` miss. Still a refusal, never a fabricated range.
            let first_unbacked_byte = page.max(at);
            return Err(if committed_readable(first_unbacked_byte, end) {
                title_committed(first_unbacked_byte)
            } else {
                ResolveError::NotMapped
            });
        };
        let index = slice
            .index
            .checked_add((page - base) / PAGE)
            .ok_or(ResolveError::OutOfBounds)?;
        match &section {
            None => {
                section = Some(slice.section.clone());
                first_index = Some(index);
            }
            Some(first) if !Arc::ptr_eq(first, &slice.section) => {
                // A second section is one of three things. Two valid share ids
                // name two files: one wire allocation id names one file, so the
                // span is refused by name and counted. One id and generation
                // name one file, whatever section object maps it, so the bytes
                // are contiguous in that file and the walk continues: this is
                // the multi-slice case, and it costs one identity comparison
                // rather than a second resolution mechanism. Anything else is a
                // page with no share id, which no window can name.
                match (first.share.as_ref(), slice.section.share.as_ref()) {
                    (Some(first_backing), Some(second_backing))
                        if same_share_file(first_backing, second_backing) => {}
                    (Some(first_backing), Some(second_backing))
                        if first_backing.generation == GENERATION
                            && second_backing.generation == GENERATION
                            && first_backing.id != 0
                            && second_backing.id != 0
                            && first_backing.id != second_backing.id =>
                    {
                        return Err(cross_backing(
                            first_backing,
                            first.map_size as u64,
                            second_backing,
                            slice.section.map_size as u64,
                        ));
                    }
                    _ => {
                        return Err(not_contiguous_at(
                            epoch,
                            at,
                            len,
                            NotContiguous::UnsharedSection,
                        ));
                    }
                }
            }
            Some(_) => {}
        }
        // Pages must be one strictly increasing run of the section's page
        // indices: a jump would name bytes the guest did not map contiguously.
        if next_index.is_some_and(|next| next != index) {
            return Err(not_contiguous_at(epoch, at, len, NotContiguous::PageGap));
        }
        next_index = index.checked_add(1);
        // Advance exactly one page: the walk is page-granular by definition.
        page = page.checked_add(PAGE).ok_or(ResolveError::OutOfBounds)?;
    }
    let section = section.ok_or(ResolveError::NotMapped)?;
    let offset = first_index
        .ok_or(ResolveError::NotMapped)?
        .checked_mul(PAGE)
        .ok_or(ResolveError::OutOfBounds)?;
    let length = stop.checked_sub(start).ok_or(ResolveError::OutOfBounds)?;
    // The guest asked for bytes up to `end`: those must lie in the section's
    // real (possibly round-up-trimmed) size. The page-rounded window may
    // include the padding tail of the last page, but never a page outside the
    // file: the host maps whole pages, and the binding still names exactly
    // the requested bytes.
    let requested_end = offset
        .checked_add(end.checked_sub(start).ok_or(ResolveError::OutOfBounds)?)
        .ok_or(ResolveError::OutOfBounds)?;
    if requested_end > section.size {
        return Err(ResolveError::OutOfBounds);
    }
    let window_end = offset
        .checked_add(length)
        .ok_or(ResolveError::OutOfBounds)?;
    if window_end > section.map_size {
        return Err(ResolveError::OutOfBounds);
    }
    let backing = section.share.as_ref().ok_or(ResolveError::Pagefile)?;
    // Ids are never reused and this first protocol understands one
    // generation, so any other id or generation names a backing this process
    // did not create now. Refuse it rather than hand a host a file it must
    // not map.
    if backing.generation != GENERATION || backing.id == 0 {
        return Err(ResolveError::Stale);
    }
    Ok(Lease {
        range: Range {
            id: backing.id,
            generation: backing.generation,
            offset: offset as u64,
            length: length as u64,
            file_size: section.map_size as u64,
        },
        path: backing.path.clone(),
        section,
    })
}

/// The bytes from `at` (at most `len`) that one share file backs
/// contiguously: the length [`resolve_guest_range`] can accept for a bounds
/// claim that may run past its allocation (Cycle 60).
///
/// Walks the tracked views page by page exactly as [`resolve_guest_range`]
/// does, but stops at the first page that would refuse instead of failing:
/// an untracked page, a second share file, a page with no share file, a gap
/// in the file's page order, or the end of the section's real size. Zero
/// means the first byte itself is not share-backed. The answer is only an
/// upper bound; the caller still resolves it through the full validator.
pub(crate) fn shared_extent(at: usize, len: usize) -> usize {
    let end = at.saturating_add(len);
    if len == 0 || at == 0 {
        return 0;
    }
    let physical = super::physical();
    let mut page = at & !(PAGE - 1);
    let mut first: Option<Arc<Section>> = None;
    let mut next_index: Option<usize> = None;
    // The guest address one past the last byte the walk accepted.
    let mut reach = at;
    while page < end {
        let Some((base, _size, slice)) = view_at(&physical, page) else {
            break;
        };
        let Some(index) = slice.index.checked_add((page - base) / PAGE) else {
            break;
        };
        match &first {
            None => first = Some(slice.section.clone()),
            Some(section) if !Arc::ptr_eq(section, &slice.section) => {
                match (section.share.as_ref(), slice.section.share.as_ref()) {
                    (Some(a), Some(b)) if same_share_file(a, b) => {}
                    _ => break,
                }
            }
            Some(_) => {}
        }
        if next_index.is_some_and(|next| next != index) {
            break;
        }
        if slice.section.share.is_none() {
            break;
        }
        let Some(page_offset) = index.checked_mul(PAGE) else {
            break;
        };
        // Only the section's real size is guest-visible: the padding tail of
        // a round-up-trimmed last page never resolves.
        let valid = slice.section.size.saturating_sub(page_offset).min(PAGE);
        if valid == 0 || page_offset.saturating_add(PAGE) > slice.section.map_size {
            break;
        }
        reach = reach.max(page.saturating_add(valid));
        if valid < PAGE {
            break;
        }
        next_index = index.checked_add(1);
        let Some(next) = page.checked_add(PAGE) else {
            break;
        };
        page = next;
    }
    reach.min(end).saturating_sub(at)
}

// Pages the walk visited on this thread: what a refusal cost. Tests read it
// to show a memo hit costs no walk at all.
#[cfg(test)]
thread_local! {
    static WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The pages this thread's walks have visited so far.
#[cfg(test)]
fn walked() -> usize {
    WALKED.with(std::cell::Cell::get)
}

/// The tracked view holding `at`, as `(base, length, first slice)`.
fn view_at(
    physical: &super::Physical,
    at: usize,
) -> Option<(usize, usize, &super::Slice)> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < base.wrapping_add(*size))
        .map(|(base, (size, slice))| (*base, *size, slice))
}

// ---------------------------------------------------------------- the seam

/// The lease behind a range this resolver returned, kept until the retain
/// that pins it (a [`Lease`] keeps the section, and with it the share file's
/// handle and mapping, alive on its own).
///
/// Keyed by the range exactly as [`ShareResolver::resolve`] returned it: the
/// wire binding needs the page window, the registry needs its identity, and
/// the caller passes back what it was given.
static PENDING: LazyLock<Mutex<HashMap<GuestRange, Vec<Lease>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Resolved-but-not-yet-retained ranges are transient; this bounds a caller
/// that resolves and never pins (a rejected descriptor, a refused table).
const PENDING_LIMIT: usize = 4096;

/// Pins taken through the seam; a token is a registry submission id at or
/// above [`TOKEN_BASE`].
///
/// The token is issued by [`Registry::issue_token`], which records it live in
/// the same critical section, so no retirement that races this call can make
/// it look retired.
fn next_token() -> Result<u64, SeamError> {
    registry().issue_token().map_err(seam_retain_error)
}

fn remember(range: GuestRange, lease: Lease) {
    let mut pending = crate::modules::lock(&PENDING);
    if pending.len() >= PENDING_LIMIT && !pending.contains_key(&range) {
        // A caller that resolved without retaining cannot pin anything with
        // these; dropping the leases only closes already-unused sections.
        pending.clear();
    }
    pending.entry(range).or_default().push(lease);
}

/// The share provider as the native backend's [`GuestRangeResolver`].
///
/// A range that is not shown by tracked views, leaves its section, spans two
/// share files, or lives in a pagefile-backed section is an explicit error.
/// The pagefile path itself is untouched: nothing here runs unless the native
/// backend asks, and the provider stays off when
/// `VICTORY_METAL_SHARE_DIR` is unset.
pub(crate) struct ShareResolver;

impl GuestRangeResolver for ShareResolver {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, SeamError> {
        if guest_address == 0 {
            return Err(SeamError::Invalid("the guest address is zero"));
        }
        let at = usize::try_from(guest_address).map_err(|_| SeamError::Unmapped {
            address: guest_address,
            len,
        })?;
        let size = usize::try_from(len).map_err(|_| SeamError::Unmapped {
            address: guest_address,
            len,
        })?;
        let lease = resolve_guest_range(at, size)
            .map_err(|error| seam_resolve_error(error, guest_address, len))?;
        let generation = u32::try_from(lease.range.generation).map_err(|_| {
            SeamError::Invalid("the allocation generation does not fit the wire field")
        })?;
        let range = GuestRange {
            allocation_id: lease.range.id,
            generation,
            byte_offset: lease.range.offset,
            size: lease.range.length,
        };
        remember(range, lease);
        Ok(range)
    }

    /// One page walk ([`shared_extent`]) finds how far the share file backs
    /// the claim, then the full validator resolves exactly that prefix. A
    /// first byte with no share backing keeps the full request's own refusal.
    fn resolve_clamped(
        &self,
        guest_address: u64,
        len: u64,
    ) -> Result<(GuestRange, u64), SeamError> {
        let full = len;
        let extent = match (usize::try_from(guest_address), usize::try_from(len)) {
            (Ok(at), Ok(len)) => shared_extent(at, len) as u64,
            _ => 0,
        };
        if extent == 0 || extent >= full {
            return self.resolve(guest_address, full).map(|range| (range, full));
        }
        match self.resolve(guest_address, extent) {
            Ok(range) => Ok((range, extent)),
            // The walk's bound did not validate (it never should): keep the
            // full request's refusal rather than a second, unrelated one.
            Err(_) => self.resolve(guest_address, full).map(|range| (range, full)),
        }
    }

    fn retain(&self, range: &GuestRange) -> Result<u64, SeamError> {
        let _all = victory_gpu::guest_timing::guard(victory_gpu::guest_timing::Bucket::SeamRetain);
        let lease = {
            let _pending =
                victory_gpu::guest_timing::guard(victory_gpu::guest_timing::Bucket::SeamPending);
            let mut pending = crate::modules::lock(&PENDING);
            let leases = pending.get_mut(range).ok_or(SeamError::Retain(
                "the range was not resolved by this process, or was already pinned",
            ))?;
            let lease = leases.pop().ok_or(SeamError::Retain(
                "the range was not resolved by this process, or was already pinned",
            ))?;
            if leases.is_empty() {
                pending.remove(range);
            }
            lease
        };
        // Issue the token and record the pin in one critical section: the two
        // took the registry lock separately, and Boot #126 measured the token
        // half waiting 5.3 s over 9,175 pins behind retirements that held the
        // same lock.
        let (token, recorded) = {
            let _token =
                victory_gpu::guest_timing::guard(victory_gpu::guest_timing::Bucket::SeamToken);
            let mut registry = registry();
            let token = registry.issue_token().map_err(seam_retain_error)?;
            let recorded = {
                let _registry = victory_gpu::guest_timing::guard(
                    victory_gpu::guest_timing::Bucket::SeamRegistry,
                );
                registry.retain(&lease, token)
            };
            (token, recorded)
        };
        if let Err(error) = recorded {
            // The token was issued live; a pin that cannot commit it retires
            // it, so an abandoned token is a retired (evictable) row and not a
            // permanently open one.
            let _ = retire(token);
            return Err(seam_retain_error(error));
        }
        Ok(token)
    }

    fn retire(&self, token: u64) -> Result<(), SeamError> {
        retire(token).map(|_| ()).map_err(seam_retire_error)
    }

    /// Every tracked title view backed by a share file, as VA ranges.
    ///
    /// The relation comes from the views the guest actually mapped: a page no
    /// view shows is not named, so the host's page table cannot invent one.
    /// Views of a pagefile-backed section have no host-visible file and are
    /// skipped; ids and generations are the share provider's own.
    fn mappings(&self) -> Vec<GuestMapping> {
        let physical = super::physical();
        let mut out = Vec::new();
        for (base, (size, slice)) in &physical.views {
            let Some(backing) = slice.section.share.as_ref() else {
                continue;
            };
            if backing.generation != GENERATION || backing.id == 0 {
                continue;
            }
            let Ok(generation) = u32::try_from(backing.generation) else {
                continue;
            };
            let Some(offset) = slice.index.checked_mul(PAGE) else {
                continue;
            };
            let (Ok(guest_address), Ok(offset), Ok(length)) = (
                u64::try_from(*base),
                u64::try_from(offset),
                u64::try_from(*size),
            ) else {
                continue;
            };
            out.push(GuestMapping {
                guest_address,
                allocation_id: backing.id,
                generation,
                byte_offset: offset,
                length,
            });
        }
        out.sort_unstable_by_key(|mapping| mapping.guest_address);
        out.dedup_by_key(|mapping| mapping.guest_address);
        // Cycle 84: coalesce before capping. `c84-armed1` sent exactly
        // MAPPINGS_CAP ranges, i.e. the per-64 KiB views ran past the cap and
        // the highest title addresses were silently left unmapped.
        let mut out = victory_gpu::native_metal::bindings::coalesce_mappings(out);
        out.truncate(MAPPINGS_CAP);
        out
    }
}

/// Bound on the VA ranges one enumeration returns (ADR-055).
const MAPPINGS_CAP: usize = 1 << 16;


fn seam_resolve_error(error: ResolveError, address: u64, len: u64) -> SeamError {
    match error {
        ResolveError::Empty => SeamError::Invalid("the guest range is empty"),
        ResolveError::OutOfBounds | ResolveError::NotMapped => SeamError::Unmapped { address, len },
        ResolveError::TitleCommitted => SeamError::Unsupported(
            "the range is committed title memory with no host-visible share backing",
        ),
        // The fixed reason word Boot #49 measured stays for the page-index
        // gap; the unshared-section cause adds which page has no share file,
        // and both keep "contiguous" so the census still sees the same class.
        // The gap's spelling now carries its own condition too, so the two
        // causes stay distinguishable past the seam: the fixed prefix is what
        // the census greps, and the suffix is what says which fix applies.
        ResolveError::NotContiguous(NotContiguous::PageGap) => SeamError::Invalid(
            "the range is not one contiguous shared allocation: its pages are not \
             consecutive in the section",
        ),
        ResolveError::NotContiguous(NotContiguous::UnsharedSection) => SeamError::Unsupported(
            "the range is not one contiguous shared allocation: a page belongs to a section \
             with no share file",
        ),
        // One wire allocation id names one file; a span of two files cannot be
        // expressed, so it is refused as unsupported rather than malformed.
        // The detailed ids and lengths stay in the resolver's bounded log.
        ResolveError::CrossBacking { .. } => SeamError::Unsupported(
            "the range spans two share files; one allocation id names one file",
        ),
        ResolveError::Stale => {
            SeamError::Invalid("the range's backing is stale or not this session's")
        }
        ResolveError::Pagefile => {
            SeamError::Unsupported("the range's section has no host-visible backing")
        }
    }
}

fn seam_retain_error(error: RegistryError) -> SeamError {
    match error {
        RegistryError::StaleGeneration { .. } => {
            SeamError::Invalid("the range's backing generation is stale")
        }
        RegistryError::ZeroId => SeamError::Invalid("the range names no share allocation"),
        RegistryError::InvalidRange { .. } => {
            SeamError::Invalid("the range is unaligned or leaves its share file")
        }
        RegistryError::Retired(_) => SeamError::Retain("the pin's submission already retired"),
        RegistryError::TokenSpaceExhausted => {
            SeamError::Retain("the pin token space is exhausted")
        }
        _ => SeamError::Retain("the share registry refused the range"),
    }
}

fn seam_retire_error(error: RegistryError) -> SeamError {
    match error {
        RegistryError::Retired(_) => SeamError::Retire("the pin was already retired"),
        RegistryError::UnknownSubmission(_) => SeamError::Retire("the pin was never retained"),
        _ => SeamError::Retire("the share registry refused the retirement"),
    }
}

/// Whether [`ShareResolver`] has been installed. Every section allocation and
/// every bind-time resolution checks this, so it stays an atomic fast path.
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Serializes the one installation. The caller re-checks [`INSTALLED`] under
/// this lock, so two racing installs cannot both name the resolver.
static INSTALL_LOCK: Mutex<()> = Mutex::new(());

/// Installs [`ShareResolver`] as the process-wide guest range resolver when
/// `VICTORY_BACKEND=metal`.
///
/// Idempotent: the console device creation installs it before the device can
/// create a resource, and the first shared section or range resolution may
/// call this again. With the default backend nothing is installed and the
/// pagefile path is exactly as before.
pub(crate) fn install_if_metal() {
    install_for_backend(GpuBackend::from_env());
}

/// Installs the resolver for `backend`, at most once.
///
/// Only the native Metal backend resolves guest ranges through this seam; the
/// D3D12 reference backend must never install it. Whether the share directory
/// is configured does not matter: the resolver reads the page registry and
/// refuses a range it cannot prove, rather than fabricating an allocation id.
fn install_for_backend(backend: GpuBackend) {
    if backend != GpuBackend::Metal || INSTALLED.load(Ordering::Acquire) {
        return;
    }
    let _guard = crate::modules::lock(&INSTALL_LOCK);
    if INSTALLED.load(Ordering::Acquire) {
        return;
    }
    bindings::set_resolver(ShareResolver);
    INSTALLED.store(true, Ordering::Release);
}

/// Drops the one install and its resolver, so an install test can start from
/// a known state. Callers hold `test_support::serial`, which orders every
/// test that reads or changes the process-wide resolver.
#[cfg(test)]
pub(crate) fn uninstall_for_test() {
    let _guard = crate::modules::lock(&INSTALL_LOCK);
    INSTALLED.store(false, Ordering::Release);
    let _ = bindings::clear_resolver();
}

/// Installs the resolver for the Metal backend from a test.
#[cfg(test)]
pub(crate) fn install_for_test() {
    install_for_backend(GpuBackend::Metal);
}

/// Makes this thread's provider use `directory` until the guard drops,
/// restoring the previous override. Only tests can move the provider between
/// sessions; a non-test build resolves the directory once, before the title
/// runs.
#[cfg(test)]
pub(crate) fn test_directory(directory: &Path) -> TestDirectory {
    let previous = DIRECTORY_OVERRIDE.with(|slot| slot.replace(Some(Some(directory.to_path_buf()))));
    TestDirectory(previous)
}

#[cfg(test)]
pub(crate) struct TestDirectory(Option<Option<PathBuf>>);

#[cfg(test)]
impl Drop for TestDirectory {
    fn drop(&mut self) {
        DIRECTORY_OVERRIDE.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::serial;

    /// Boot #179's warning named this exact pair:
    /// `no shared xmem range for 0x44a00000+4294967296`.
    ///
    /// `4294967296` is `1 << 32`, the wire's largest binding length
    /// (`MAX_RESOURCE_LEN`): the seam carries the address and the length as two
    /// independent `u64`s and never folds the length into the address. A
    /// 32-bit-truncation bug would report `0x44a00000` for both forms below.
    #[test]
    fn the_logged_four_gib_length_stays_a_length_not_an_address_carry() {
        let _serial = serial();
        uninstall_for_test();
        const ADDRESS: u64 = 0x44a0_0000;
        const WIRE_CAP: u64 = 1 << 32;
        let resolver = ShareResolver;

        let error = resolver
            .resolve(ADDRESS, WIRE_CAP)
            .expect_err("no view maps this range");
        assert_eq!(
            error,
            SeamError::Unmapped {
                address: ADDRESS,
                len: WIRE_CAP,
            },
            "the refused pair is the logged one"
        );
        assert_eq!(
            error.to_string(),
            "no shared xmem range for 0x44a00000+4294967296",
            "the boot's warning is exactly this pair"
        );
        // The address is untouched: a truncation-then-re-expansion would have
        // produced `0` (the high dword) or `0x1_44a0_0000` for the two 32-bit
        // halves, never the original 48-bit-capable address.
        assert_eq!(error.to_string().matches("0x44a00000").count(), 1);
        assert_ne!(error.to_string(), "no shared xmem range for 0x0+4294967296");
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };

    use crate::modules::xmem::{
        PAGES_64K, XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages,
        XMemVirtualAlloc,
    };

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// A 64 KiB-page placeholder the title would map physical pages into.
    fn reserve(len: usize) -> *mut std::ffi::c_void {
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            len,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null());
        at
    }

    /// Sets this thread's share directory for section-creating calls, restoring
    /// the previous override on drop. `unconfigured` forces the provider off
    /// even when the harness set the variable.
    struct ShareDirectory(Option<Option<PathBuf>>);

    impl ShareDirectory {
        fn configured(path: &Path) -> Self {
            Self::install(Some(Some(path.to_path_buf())))
        }

        fn unconfigured() -> Self {
            Self::install(Some(None))
        }

        fn install(directory: Option<Option<PathBuf>>) -> Self {
            let previous = DIRECTORY_OVERRIDE.with(|slot| slot.replace(directory));
            ShareDirectory(previous)
        }
    }

    impl Drop for ShareDirectory {
        fn drop(&mut self) {
            DIRECTORY_OVERRIDE.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }

    #[test]
    fn readback_buffers_share_exact_bytes_and_release_only_their_own_view() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let (guest, id) = allocate_readback(PAGE + 80, 2 * PAGE).expect("a readback view");
        let at = guest.as_ptr() as usize;
        assert_eq!(at % (2 * PAGE), 0);
        assert!(((1usize << 32)..(1usize << 40)).contains(&at));
        let lease = resolve_guest_range(at + PAGE, 80).expect("the last 80 bytes resolve");
        assert_eq!(lease.range.id, id);
        assert_eq!(lease.range.offset, PAGE as u64);
        assert!(matches!(
            resolve_guest_range(at + PAGE, 81),
            Err(ResolveError::OutOfBounds)
        ));
        let alias = lease.section.whole().expect("a second mapping of the backing");
        // SAFETY: both owned mappings cover this range and no other thread
        // reads or writes their bytes during this test.
        unsafe {
            ((alias + PAGE) as *mut u8).write_bytes(0xb7, 80);
            assert_eq!(std::slice::from_raw_parts(guest.as_ptr().add(PAGE - 1), 81), {
                let mut expected = [0xb7; 81];
                expected[0] = 0;
                expected
            });
        }
        free_readback(guest, id + 1);
        assert_eq!(resolve_guest_range(at, 1).unwrap().range.id, id);
        free_readback(guest, id);
        assert!(matches!(resolve_guest_range(at, 1), Err(ResolveError::NotMapped)));
        assert!(lease.path().is_file(), "the host can still open the unique file");
    }

    /// Every build, the diagnostics guest included, takes the share path when
    /// the directory is configured: the section owns a backing and a tracked
    /// view resolves to it.
    #[test]
    fn configured_directory_backs_sections_in_every_build() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let before = live();
        let pages = allocate(2);
        assert_eq!(live(), before + 1, "the new section counts as live");
        let at = reserve(2 * PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 2, pages.as_ptr()), at);

        {
            let physical = super::super::physical();
            let section = &physical
                .pages
                .get(&pages[0])
                .expect("a tracked page")
                .section;
            assert!(
                section.share.is_some(),
                "the section must have a share backing"
            );
            assert_eq!(section.size, 2 * PAGE);
            assert_eq!(section.map_size, 2 * PAGE);
        }

        let lease = resolve_guest_range(at as usize, PAGE).expect("a tracked view resolves");
        assert_eq!(lease.range.offset, 0);
        assert_eq!(lease.range.length, PAGE as u64);
        assert_eq!(lease.file_size(), (2 * PAGE) as u64);
        assert_eq!(lease.path().parent(), Some(directory.path()));
        drop(lease);

        assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        assert_eq!(live(), before, "freeing the pages releases the share backing");
    }

    /// A non-page-multiple allocation must still take the provider: the file
    /// is rounded up to whole pages, while `Section::size` keeps the guest's
    /// real size so the padding tail never resolves.
    #[test]
    fn non_page_multiple_sizes_round_up_instead_of_falling_back() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let size = PAGE + 0x321;
        let section = super::super::new_section(size).expect("a share-backed section");
        assert!(
            section.share.is_some(),
            "a rounded size must not silently downgrade to the pagefile"
        );
        assert_eq!(section.size, size, "the guest size is unchanged");
        assert_eq!(section.map_size, 2 * PAGE, "the backing is whole pages");
        let path = section.share.as_ref().expect("a backing").path.clone();
        assert_eq!(
            std::fs::metadata(&path).expect("the share file").len(),
            (2 * PAGE) as u64
        );

        let view = FakeView::install(
            FAKE,
            2 * PAGE,
            super::super::Slice {
                section: section.clone(),
                index: 0,
            },
        );
        let lease = resolve_guest_range(FAKE, PAGE).expect("the real page resolves");
        assert_eq!((lease.range.offset, lease.range.length), (0, PAGE as u64));
        assert_eq!(lease.file_size(), (2 * PAGE) as u64);
        assert_eq!(
            resolve_guest_range(FAKE + PAGE, PAGE).unwrap_err(),
            ResolveError::OutOfBounds,
            "the padded page must not be guest-visible"
        );
        drop((lease, view));
    }

    /// A committed region whose size is not a whole page (the Boot #23
    /// 19680-byte buffers) takes the share path: the file and view are
    /// page-rounded, the section keeps the real size, and the region's own
    /// bytes resolve while the padding tail does not.
    #[test]
    fn a_sub_page_commit_resolves_its_own_bytes_and_refuses_the_padding_tail() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let before = live();
        let size = 19_680usize;
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null(), "the committed region failed");
        let at = at as usize;
        assert_eq!(live(), before + 1, "the sub-page commit gets one section");

        let payload: Vec<u8> = (0..size).map(|index| (index * 31 + 5) as u8).collect();
        // SAFETY: `[at, at + size)` is the committed region this call returned.
        unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), at as *mut u8, payload.len()) };

        let lease = resolve_guest_range(at, size).expect("the commit's own bytes resolve");
        assert_eq!(
            (lease.range.offset, lease.range.length),
            (0, PAGE as u64),
            "the window is the one page holding the real bytes"
        );
        assert_eq!(lease.file_size(), PAGE as u64);
        let tail = resolve_guest_range(at + size - 0x10, 0x10)
            .expect("the last real bytes resolve");
        assert_eq!((tail.range.offset, tail.range.length), (0, PAGE as u64));
        drop(tail);

        let path = lease.path().to_path_buf();
        assert_eq!(
            std::fs::metadata(&path).expect("the share file").len(),
            PAGE as u64,
            "the file is one whole page"
        );
        let bytes = std::fs::read(&path).expect("the share file's bytes");
        assert_eq!(
            &bytes[..payload.len()],
            &payload[..],
            "guest writes reach the share file"
        );

        // The padding tail past `size` is not guest-visible, even though the
        // host maps the whole page.
        assert_eq!(
            resolve_guest_range(at + size - 0x10, 0x20).unwrap_err(),
            ResolveError::OutOfBounds,
            "a request past the real size must not resolve"
        );

        // Retain/release stay balanced over the sub-page backing.
        let submission = fresh_submission();
        let key = lease.retain(submission).expect("the range retains");
        assert!(is_retained(key));
        assert_eq!(retire(submission).expect("the submission retires"), 1);
        assert!(!is_retained(key), "retirement drops the retained range");
        drop(lease);
    }

    /// Every `TitleCommitted` cause is decided by its own condition, so a
    /// boot's four counters always name why a page had no share file.
    #[test]
    fn every_title_committed_cause_names_its_own_condition() {
        fn description(base: usize, allocation: usize) -> MEMORY_BASIC_INFORMATION {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            info.BaseAddress = base as *mut std::ffi::c_void;
            info.AllocationBase = allocation as *mut std::ffi::c_void;
            info.State = MEM_COMMIT;
            info.Protect = PAGE_READWRITE;
            info.RegionSize = PAGE;
            info
        }
        let at = 0x10_0000usize;
        assert_eq!(
            classify_title_committed(false, Some(description(at, at))),
            TitleCommittedCause::ProviderOff,
            "no share directory: no file could exist"
        );
        assert_eq!(
            classify_title_committed(true, Some(description(at, at))),
            TitleCommittedCause::OutsideXmem,
            "its own committed allocation, not a share commit"
        );
        assert_eq!(
            classify_title_committed(true, Some(description(at, at - PAGE))),
            TitleCommittedCause::SubCommit,
            "inside a larger committed allocation"
        );
        assert_eq!(
            classify_title_committed(true, None),
            TitleCommittedCause::Unclassified,
            "the host did not describe the page"
        );
    }

    #[test]
    fn c89_committed_range_stops_at_host_page_boundary() {
        let _serial = serial();
        let _share = ShareDirectory::unconfigured();
        // SAFETY: this test owns the reservation and commits only its prefix.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base.is_null());
        let committed = PAGE / 4;
        let prefix = unsafe { VirtualAlloc(base, committed, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(prefix, base);
        let at = base as usize + committed - 4;
        let contained = resolve_guest_range(at, 4).unwrap_err();
        let crossing = resolve_guest_range(at, 8).unwrap_err();
        // SAFETY: releases the complete reservation created above.
        assert_ne!(unsafe { super::VirtualFree(base, 0, MEM_RELEASE) }, 0);
        assert_eq!(contained, ResolveError::TitleCommitted);
        assert_eq!(crossing, ResolveError::NotMapped);
    }

    /// A provider-off session still refuses committed title memory, names the
    /// provider cause, creates no file, and never rewrites the guest's bytes.
    #[test]
    fn a_provider_off_refusal_is_counted_as_its_own_cause() {
        let _serial = serial();
        let _share = ShareDirectory::unconfigured();
        let size = 19_680usize;
        // SAFETY: a plain committed allocation owned by this test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!at.is_null(), "the allocation failed");
        let at = at as usize;
        let payload = 0x5au8;
        // SAFETY: the committed allocation above.
        unsafe { (at as *mut u8).write(payload) };

        let before = title_committed_refusals();
        assert_eq!(
            resolve_guest_range(at, size).unwrap_err(),
            ResolveError::TitleCommitted
        );
        let after = title_committed_refusals();
        assert_eq!(after[0], before[0] + 1, "provider-off: {after:?}");
        assert_eq!(
            (after[1], after[2], after[3]),
            (before[1], before[2], before[3]),
            "no other cause moved"
        );
        // SAFETY: the byte written above.
        assert_eq!(
            unsafe { (at as *const u8).read() },
            payload,
            "a refusal never touches the guest's bytes"
        );
        // SAFETY: the committed allocation above.
        unsafe { super::VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    }

    /// Committed title memory the resolver cannot share is refused by name,
    /// creates no file and leaves every byte exactly as the guest wrote it:
    /// the host never fabricates or zero-fills an unshown range.
    #[test]
    fn committed_title_bytes_are_refused_without_a_file_or_a_write() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let size = 19_680usize;
        // SAFETY: a plain committed allocation owned by this test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!at.is_null(), "the allocation failed");
        let at = at as usize;
        let payload: Vec<u8> = (0..size).map(|index| (index * 13 + 7) as u8).collect();
        // SAFETY: `[at, at + size)` is the committed allocation above.
        unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), at as *mut u8, size) };

        let before = title_committed_refusals();
        for _ in 0..4 {
            assert_eq!(
                resolve_guest_range(at, size).unwrap_err(),
                ResolveError::TitleCommitted
            );
        }
        let after = title_committed_refusals();
        assert_eq!(
            after[2],
            before[2] + 4,
            "the base of its own allocation is the outside-xmem class: {after:?}"
        );
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("the share directory")
                .count(),
            0,
            "a refusal creates no share file"
        );
        // SAFETY: the bytes written above.
        let got = unsafe { std::slice::from_raw_parts(at as *const u8, size) };
        assert_eq!(
            got,
            &payload[..],
            "a refusal never rewrites the guest's bytes"
        );
        // SAFETY: the committed allocation above.
        unsafe { super::VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    }

    /// A page inside a larger committed allocation (a title allocator's
    /// sub-block) is the sub-commit class: releasing it would free memory the
    /// title still owns, so it is refused and its bytes are left alone.
    #[test]
    fn a_sub_allocation_is_named_a_sub_commit_and_keeps_its_bytes() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let size = 19_680usize;
        // SAFETY: a plain committed allocation owned by this test.
        let region = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!region.is_null(), "the reservation failed");
        let region = region as usize;
        let sub = region + PAGE;
        let payload = 0x33u8;
        // SAFETY: `sub` is inside the committed allocation above.
        unsafe { (sub as *mut u8).write(payload) };

        let before = title_committed_refusals();
        assert_eq!(
            resolve_guest_range(sub, size).unwrap_err(),
            ResolveError::TitleCommitted
        );
        let after = title_committed_refusals();
        assert_eq!(after[1], before[1] + 1, "sub-commit: {after:?}");
        assert_eq!(after[2], before[2], "not its own allocation base");
        // SAFETY: the byte written above.
        assert_eq!(unsafe { (sub as *const u8).read() }, payload);
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("the share directory")
                .count(),
            0,
            "a refusal creates no share file"
        );
        // SAFETY: the committed allocation above.
        unsafe { super::VirtualFree(region as *mut c_void, 0, MEM_RELEASE) };
    }

    /// Memory the title maps with its own `VirtualAlloc`, outside every
    /// `XMem*` entry point, has no share file. The resolver names that
    /// precisely, creates nothing, and never fabricates a window.
    #[test]
    fn title_virtual_alloc_memory_is_refused_by_name_and_never_mapped() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let size = 19_680usize;
        // SAFETY: a plain committed allocation owned by this test.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!at.is_null(), "the title allocation failed");
        let at = at as usize;
        let files = std::fs::read_dir(directory.path())
            .expect("the share directory")
            .count();

        let before = title_committed_refusals();
        for _ in 0..8 {
            let error = resolve_guest_range(at, size).unwrap_err();
            assert_eq!(error, ResolveError::TitleCommitted);
            assert!(
                error.to_string().contains("committed title memory"),
                "the refusal names its owner: {error}"
            );
        }
        let after = title_committed_refusals();
        // The provider is on and the page is the base of its own allocation,
        // so this is the class the title's own `VirtualAlloc` creates: the
        // region never passed through an XMem entry point and has no file.
        assert_eq!(
            after[2],
            before[2] + 8,
            "the outside-xmem class is counted: {after:?}"
        );
        assert_eq!(after[1], before[1], "not a sub-commit");
        assert_eq!(after[0], before[0], "the provider is configured");
        assert_eq!(
            std::fs::read_dir(directory.path())
                .expect("the share directory")
                .count(),
            files,
            "a refusal must not create a share file"
        );

        // SAFETY: the committed allocation above.
        unsafe { super::VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    }

    /// Adjacent chunks of one shared mapping resolve as one guest range: two
    /// views of consecutive slices, mapped by separate calls, give one exact
    /// window. A gap between chunks still refuses, never a partial mapping.
    #[test]
    fn adjacent_chunks_of_one_mapping_resolve_and_a_gap_refuses() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let pages = allocate(4);
        let at = reserve(4 * PAGE);

        // Chunk 1 (page 0) and chunk 2 (page 1), mapped separately.
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        let second = at
            .cast::<u8>()
            .wrapping_add(PAGE)
            .cast::<std::ffi::c_void>();
        assert_eq!(
            XMemMapPhysicalPages(second, 1, pages[1..].as_ptr()),
            second
        );

        let both = resolve_guest_range(at as usize, 2 * PAGE).expect("two chunks resolve");
        assert_eq!(
            (both.range.offset, both.range.length),
            (0, (2 * PAGE) as u64),
            "the chunks are one contiguous window"
        );
        assert_eq!(both.file_size(), (4 * PAGE) as u64);
        let inner = resolve_guest_range(at as usize + PAGE + 0x20, 0x40)
            .expect("a subrange of the second chunk resolves");
        assert_eq!(
            (inner.range.offset, inner.range.length),
            (PAGE as u64, PAGE as u64)
        );
        drop((both, inner));

        // Page 2 is at at + 3 pages: the page between the chunks is a gap.
        let third = at
            .cast::<u8>()
            .wrapping_add(3 * PAGE)
            .cast::<std::ffi::c_void>();
        assert_eq!(
            XMemMapPhysicalPages(third, 1, pages[2..].as_ptr()),
            third
        );
        assert_eq!(
            resolve_guest_range(at as usize, 4 * PAGE).unwrap_err(),
            ResolveError::NotMapped,
            "a range over the unmapped page must not resolve"
        );

        assert_eq!(XMemMapPhysicalPages(at, 4, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// With no directory, sections stay pagefile-backed and the resolver says
    /// so explicitly.
    #[test]
    fn an_unconfigured_directory_leaves_sections_on_the_pagefile() {
        let _serial = serial();
        let _share = ShareDirectory::unconfigured();
        let pages = allocate(1);
        let at = reserve(PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        {
            let physical = super::super::physical();
            let section = &physical
                .pages
                .get(&pages[0])
                .expect("a tracked page")
                .section;
            assert!(section.share.is_none(), "no provider, no share backing");
        }
        assert_eq!(
            resolve_guest_range(at as usize, PAGE).unwrap_err(),
            ResolveError::Pagefile
        );
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// A provider that fails leaves an explicit pagefile section, never a
    /// fabricated share range.
    #[test]
    fn a_failed_provider_is_a_pagefile_error_not_a_fabricated_range() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let not_a_directory = directory.path().join("regular-file");
        std::fs::write(&not_a_directory, b"x").expect("a regular file");
        let _share = ShareDirectory::configured(&not_a_directory);

        let pages = allocate(1);
        let at = reserve(PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        {
            let physical = super::super::physical();
            let section = &physical
                .pages
                .get(&pages[0])
                .expect("a tracked page")
                .section;
            assert!(section.share.is_none(), "a failed provider has no backing");
        }
        assert_eq!(
            resolve_guest_range(at as usize, PAGE).unwrap_err(),
            ResolveError::Pagefile
        );
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    /// A provider-backed section keeps a lease alive through page-free and
    /// unmap, and retirement still drops it.
    #[test]
    fn provider_backed_sections_keep_leases_until_retirement() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let pages = allocate(1);
        let at = reserve(PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);

        let lease = resolve_guest_range(at as usize, PAGE).expect("the view resolves");
        let id = lease.range.id;
        let submission = fresh_submission();
        let key = lease.retain(submission).expect("the lease retains");
        drop(lease);

        // No page numbers and no view remain: only the registry's reference
        // keeps the section and its share file alive.
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
        assert!(is_retained(key), "the retained range keeps the backing");
        assert!(retained(submission, id, GENERATION, 0, PAGE as u64).is_ok());
        assert_eq!(retire(submission).expect("retire the submission"), 1);
        assert!(!is_retained(key), "retirement drops the retained range");
    }

    /// The production wiring: a configured share directory backs physical
    /// pages with a named file, and a tracked guest range resolves to that
    /// file's id, offset and length. No GPU work.
    #[test]
    fn configured_directory_backs_pages_and_resolves_guest_ranges() {
        let _serial = serial();
        let Ok(directory) = std::env::var(DIRECTORY) else {
            eprintln!("skipped: {DIRECTORY} is not set");
            return;
        };
        if directory.is_empty() {
            eprintln!("skipped: {DIRECTORY} is empty");
            return;
        }
        let directory = PathBuf::from(directory);
        let pages = allocate(2);
        let at = reserve(2 * PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 2, pages.as_ptr()), at);

        // Page 0 at section offset 0, in the named file, still untouched:
        // sizing a sparse file must not write it.
        let first = resolve_guest_range(at as usize, PAGE).expect("page 0 resolves");
        assert_ne!(first.range.id, 0, "share ids are non-zero");
        assert_eq!(first.range.generation, GENERATION);
        assert_eq!(first.range.offset, 0);
        assert_eq!(first.range.length, PAGE as u64);
        assert_eq!(first.file_size(), (2 * PAGE) as u64);
        let name = format!("{:016x}.bin", first.range.id);
        assert_eq!(first.path().parent(), Some(directory.as_path()));
        assert_eq!(
            first.path().file_name().and_then(|name| name.to_str()),
            Some(name.as_str())
        );
        let first_path = first.path().to_path_buf();
        let first_id = first.range.id;
        assert_eq!(
            std::fs::metadata(first.path())
                .expect("the share file")
                .len(),
            (2 * PAGE) as u64
        );
        let bytes = std::fs::read(first.path()).expect("the share file's bytes");
        assert_eq!(bytes.len(), 2 * PAGE);
        assert!(
            bytes.iter().all(|byte| *byte == 0),
            "the file was pre-written"
        );

        // A guest write through the existing view reaches the file, which is
        // what a native host process would map.
        let payload: Vec<u8> = (0..256).map(|i| (i * 13 + 7) as u8).collect();
        // SAFETY: the placeholder view is mapped read-write for two pages.
        unsafe {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), at.cast::<u8>(), payload.len());
        }
        let bytes = std::fs::read(first.path()).expect("the written share file");
        assert_eq!(&bytes[..payload.len()], &payload[..]);

        // Page 1 has a nonzero section offset but the same file id.
        let second = resolve_guest_range(at as usize + PAGE, PAGE).expect("page 1 resolves");
        assert_eq!(second.range.id, first.range.id);
        assert_eq!(second.range.offset, PAGE as u64);
        assert_eq!(second.range.length, PAGE as u64);
        // Adjacent tracked pages resolve as one contiguous section range.
        let both = resolve_guest_range(at as usize, 2 * PAGE).expect("both pages resolve");
        assert_eq!(
            (both.range.id, both.range.offset, both.range.length),
            (first.range.id, 0, (2 * PAGE) as u64)
        );
        assert_eq!(both.path(), first_path.as_path());
        let second_path = second.path().to_path_buf();
        drop((first, second, both));

        // Precise failures, never a fabricated id.
        assert_eq!(
            resolve_guest_range(at as usize, 0).unwrap_err(),
            ResolveError::Empty
        );
        // Byte ranges are accepted: this one stays inside page 0 and this
        // one reaches the start of page 1, which is mapped.
        let inside = resolve_guest_range(at as usize + 1, PAGE - 2).expect("a byte subrange");
        assert_eq!((inside.range.offset, inside.range.length), (0, PAGE as u64));
        let reached = resolve_guest_range(at as usize, PAGE + 1).expect("a range ending in page 1");
        assert_eq!(
            (reached.range.offset, reached.range.length),
            (0, (2 * PAGE) as u64)
        );
        assert_eq!(
            resolve_guest_range(at as usize + 2 * PAGE, PAGE).unwrap_err(),
            ResolveError::NotMapped
        );
        assert_eq!(second_path, first_path);
        assert!(first_path.exists(), "the registered file is still there");

        // A later allocation gets a larger id; the earlier file is never
        // reused and remains for harness cleanup.
        assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        let later = allocate(1);
        let elsewhere = reserve(PAGE);
        assert_eq!(
            XMemMapPhysicalPages(elsewhere, 1, later.as_ptr()),
            elsewhere
        );
        let next = resolve_guest_range(elsewhere as usize, PAGE).expect("a new backing");
        assert!(
            next.range.id > first_id,
            "{} must be after {first_id}",
            next.range.id
        );
        assert_eq!(next.range.generation, GENERATION);
        assert_ne!(next.path(), first_path.as_path());
        let next_path = next.path().to_path_buf();
        drop(next);
        assert_eq!(
            XMemMapPhysicalPages(elsewhere, 1, std::ptr::null()),
            elsewhere
        );
        assert_eq!(XMemFreePhysicalPages(1, later.as_ptr()), 1);

        // Dropping the leases and sections leaves every registered file.
        assert!(first_path.exists(), "a backing file must not be unlinked");
        assert!(next_path.exists(), "a backing file must not be unlinked");
    }

    /// A compute view hands the resolver a byte range, not pages. A range
    /// may cross adjacent tracked views of one section, but rounding it to
    /// pages must never grant an unmapped page, a page gap or another
    /// section.
    #[test]
    fn byte_ranges_cross_adjacent_views_and_refuse_rounding_grants() {
        let _serial = serial();
        let Ok(directory) = std::env::var(DIRECTORY) else {
            eprintln!("skipped: {DIRECTORY} is not set");
            return;
        };
        if directory.is_empty() {
            eprintln!("skipped: {DIRECTORY} is empty");
            return;
        }
        let directory = PathBuf::from(directory);

        // Four pages of one section, shown as two adjacent two-page views.
        let pages = allocate(4);
        let at = reserve(4 * PAGE);
        let second_view = at
            .cast::<u8>()
            .wrapping_add(2 * PAGE)
            .cast::<std::ffi::c_void>();
        assert_eq!(XMemMapPhysicalPages(at, 2, pages.as_ptr()), at);
        assert_eq!(
            XMemMapPhysicalPages(second_view, 2, pages[2..].as_ptr()),
            second_view
        );

        // A byte range starting in the first view and ending in the second:
        // both pages the rounded span touches are mapped, adjacent and of
        // one section.
        let crossing = resolve_guest_range(at as usize + 2 * PAGE - 0x80, 0x200)
            .expect("a range across adjacent views");
        assert_eq!(
            (crossing.range.offset, crossing.range.length),
            (PAGE as u64, (2 * PAGE) as u64)
        );
        assert_eq!(crossing.file_size(), (4 * PAGE) as u64);
        assert_eq!(crossing.path().parent(), Some(directory.as_path()));

        // Unaligned one-page subranges: the requested bytes fit in one
        // mapped page, so the mapping is that whole page.
        let subrange = resolve_guest_range(at as usize + 0x123, 0x456)
            .expect("an unaligned one-page subrange");
        assert_eq!(
            (subrange.range.offset, subrange.range.length),
            (0, PAGE as u64)
        );
        let tail = resolve_guest_range(at as usize + 3 * PAGE + 0x10, 0x20)
            .expect("an unaligned subrange of the last page");
        assert_eq!(
            (tail.range.offset, tail.range.length),
            ((3 * PAGE) as u64, PAGE as u64)
        );

        // Page index 0 then 2 is a gap in the section, even though both
        // pages are mapped at adjacent addresses.
        let gap = reserve(2 * PAGE);
        let gap_next = gap
            .cast::<u8>()
            .wrapping_add(PAGE)
            .cast::<std::ffi::c_void>();
        assert_eq!(XMemMapPhysicalPages(gap, 1, pages.as_ptr()), gap);
        assert_eq!(
            XMemMapPhysicalPages(gap_next, 1, pages[2..].as_ptr()),
            gap_next
        );
        assert_eq!(
            resolve_guest_range(gap as usize, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap),
            "a page gap must not resolve"
        );

        // Adjacent pages of two share files cannot be one wire allocation.
        let other = allocate(1);
        let mixed = reserve(2 * PAGE);
        let mixed_next = mixed
            .cast::<u8>()
            .wrapping_add(PAGE)
            .cast::<std::ffi::c_void>();
        assert_eq!(XMemMapPhysicalPages(mixed, 1, pages.as_ptr()), mixed);
        assert_eq!(
            XMemMapPhysicalPages(mixed_next, 1, other.as_ptr()),
            mixed_next
        );
        match resolve_guest_range(mixed as usize, 2 * PAGE).unwrap_err() {
            ResolveError::CrossBacking {
                first_id,
                first_length,
                second_id,
                second_length,
            } => {
                assert_ne!(first_id, second_id, "two files, two ids");
                assert_eq!(first_length, PAGE as u64);
                assert_eq!(second_length, PAGE as u64);
            }
            other => panic!("two share files must be named as CrossBacking, got {other}"),
        }

        // Arithmetic and rounding are checked, never wrapped.
        assert_eq!(
            resolve_guest_range(usize::MAX - 0x10, 0x20).unwrap_err(),
            ResolveError::OutOfBounds
        );
        assert_eq!(
            resolve_guest_range(usize::MAX, 1).unwrap_err(),
            ResolveError::OutOfBounds,
            "rounding the last byte up would overflow"
        );
        // The byte past the last mapped page is not granted by rounding. An
        // adjacent view of another share file may make the refusal
        // `CrossBacking` rather than `NotMapped`; either way it must refuse.
        assert!(
            resolve_guest_range(at as usize + 4 * PAGE - 1, 2).is_err(),
            "the byte past the last mapped page must not be granted by rounding"
        );

        drop((crossing, subrange, tail));
        assert_eq!(XMemMapPhysicalPages(at, 4, std::ptr::null()), at);
        assert_eq!(XMemMapPhysicalPages(gap, 2, std::ptr::null()), gap);
        assert_eq!(XMemMapPhysicalPages(mixed, 2, std::ptr::null()), mixed);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, other.as_ptr()), 1);
    }

    /// One section shown by several adjacent views resolves as one exact
    /// window: a request may cross a page boundary inside a view and a view
    /// boundary, and starts mid-page. The lease pins exactly one range, and
    /// retirement releases it (no pin is leaked by the walk).
    #[test]
    fn multi_view_ranges_of_one_section_resolve_exactly_and_balance_pins() {
        let _serial = serial();
        let share = SyntheticShare::new(4);
        let id = share.section.share.as_ref().expect("a share backing").id;
        // Page 0-1 in one view, then one view per page: the boundaries are
        // where a request would previously have had to stop.
        let _first = FakeView::install(
            FAKE,
            2 * PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _second = FakeView::install(
            FAKE + 2 * PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 2,
            },
        );
        let _third = FakeView::install(
            FAKE + 3 * PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 3,
            },
        );

        // Starts near the end of page 0, ends inside page 2: crosses a page
        // boundary inside the first view and the boundary into the second.
        let across = resolve_guest_range(FAKE + PAGE - 0x40, PAGE + 0x80)
            .expect("a range straddling a view boundary resolves");
        assert_eq!((across.range.id, across.range.generation), (id, GENERATION));
        assert_eq!(
            (across.range.offset, across.range.length),
            (0, (3 * PAGE) as u64)
        );
        assert_eq!(across.file_size(), (4 * PAGE) as u64);

        // Starts mid-page in the first view and ends mid-page in the last:
        // every view boundary is crossed and neither end is page aligned.
        let all = resolve_guest_range(FAKE + PAGE + 0x40, 2 * PAGE)
            .expect("a range across all three views resolves");
        assert_eq!((all.range.id, all.range.generation), (id, GENERATION));
        assert_eq!(
            (all.range.offset, all.range.length),
            (PAGE as u64, (3 * PAGE) as u64)
        );
        assert_eq!(all.file_size(), (4 * PAGE) as u64);

        // The same bytes shown by a single view resolve to the same window.
        let one_view = resolve_guest_range(FAKE + 2 * PAGE + 0x30, 0x20)
            .expect("a subrange of one view resolves");
        assert_eq!(
            (
                one_view.range.id,
                one_view.range.offset,
                one_view.range.length
            ),
            (id, (2 * PAGE) as u64, PAGE as u64)
        );
        drop((across, one_view));

        // The multi-view lease is one range: retain pins it once, retire
        // drops it, and the registry is left without it.
        let submission = fresh_submission();
        let key = all
            .retain(submission)
            .expect("the multi-view range retains");
        assert!(is_retained(key), "the multi-view range is registered");
        assert_eq!(retire(submission).expect("the submission retires"), 1);
        assert!(
            !is_retained(key),
            "retirement drops the multi-view range; no pin is leaked"
        );
        drop(all);
    }

    /// A range whose pages come from two share files is refused by name,
    /// counted exactly once per request, and never resolved as a partial
    /// bind. The same request through the seam keeps a bounded static reason
    /// and creates no pin.
    #[test]
    fn cross_backing_is_named_and_counted_once_per_request() {
        let _serial = serial();
        let first = SyntheticShare::new(1);
        let second = SyntheticShare::new(1);
        let first_id = first.section.share.as_ref().expect("a backing").id;
        let second_id = second.section.share.as_ref().expect("a backing").id;
        let _first = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: first.section.clone(),
                index: 0,
            },
        );
        let _second = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice {
                section: second.section.clone(),
                index: 0,
            },
        );

        let before = cross_backing_refusals();
        let error = resolve_guest_range(FAKE, 2 * PAGE).unwrap_err();
        match &error {
            ResolveError::CrossBacking {
                first_id: a,
                first_length,
                second_id: b,
                second_length,
            } => {
                assert_eq!((*a, *b), (first_id, second_id));
                assert_eq!((*first_length, *second_length), (PAGE as u64, PAGE as u64));
            }
            other => panic!("two share files must be named as CrossBacking, got {other}"),
        }
        assert_eq!(
            cross_backing_refusals(),
            before + 1,
            "one request must move the census exactly once"
        );
        let text = error.to_string();
        assert!(
            text.contains(&first_id.to_string()),
            "the first id is named"
        );
        assert!(
            text.contains(&second_id.to_string()),
            "the second id is named"
        );
        assert!(!text.contains('/'), "no path is named: {text}");
        assert!(!text.contains(".bin"), "no file name is named: {text}");

        // A range inside either file alone is not a cross-backing refusal.
        let alone = resolve_guest_range(FAKE, PAGE).expect("one file's page resolves");
        assert_eq!(
            cross_backing_refusals(),
            before + 1,
            "a single-file range must not move the census"
        );
        drop(alone);

        // The seam keeps the refusal bounded and pins nothing.
        let resolver = ShareResolver;
        let before_seam = cross_backing_refusals();
        let seam = resolver
            .resolve(FAKE as u64, (2 * PAGE) as u64)
            .expect_err("two share files cannot be one wire allocation");
        assert!(
            matches!(&seam, SeamError::Unsupported(message) if message.contains("two share files")),
            "the seam names the protocol limit: {seam}"
        );
        assert_eq!(
            cross_backing_refusals(),
            before_seam + 1,
            "the seam refusal counts once"
        );
    }

    /// The page walk keeps every real refusal: a page-index gap inside one
    /// section, a page beyond `map_size`, and a pagefile page mixed with a
    /// share-backed one.
    #[test]
    fn multi_view_walk_preserves_gap_bounds_and_pagefile_refusals() {
        let _serial = serial();
        let share = SyntheticShare::new(2);
        // Page index 0 then 2: both pages are mapped at adjacent addresses but
        // the section run has a hole, so no window may name it.
        let _hole_first = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _hole_second = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 2,
            },
        );
        assert_eq!(
            resolve_guest_range(FAKE, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap),
            "a page-index jump must not resolve"
        );

        // A view that claims a second page of a one-page section: the window
        // would leave the file, so it is refused rather than granted.
        let one = SyntheticShare::new(1);
        let beyond = FAKE + 16 * PAGE;
        let _beyond = FakeView::install(
            beyond,
            2 * PAGE,
            super::super::Slice {
                section: one.section.clone(),
                index: 0,
            },
        );
        assert_eq!(
            resolve_guest_range(beyond, 2 * PAGE).unwrap_err(),
            ResolveError::OutOfBounds,
            "a page beyond map_size must not be granted"
        );

        // A pagefile page next to a share-backed page is still a mixed
        // refusal, not a fabricated allocation id.
        let file = tempfile::tempfile().expect("a temporary file");
        file.set_len(PAGE as u64).expect("one page");
        let pagefile = super::super::file_section(&file, PAGE, None).expect("a pagefile section");
        let mixed = FAKE + 32 * PAGE;
        let _mixed_share = FakeView::install(
            mixed,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _mixed_pagefile = FakeView::install(
            mixed + PAGE,
            PAGE,
            super::super::Slice {
                section: pagefile,
                index: 0,
            },
        );
        assert_eq!(
            resolve_guest_range(mixed, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::UnsharedSection),
            "a pagefile page has no share id to merge"
        );
    }

    /// A section without host-visible backing (the pagefile fallback, or a
    /// test file) must never resolve as if it had an id.
    #[test]
    fn pagefile_backed_sections_are_reported_not_shared() {
        let _serial = serial();
        let file = tempfile::tempfile().expect("a temporary file");
        file.set_len(PAGE as u64).expect("one page");
        crate::modules::xmem::tests::SECTION_FILE
            .with(|slot| *slot.borrow_mut() = Some(file.try_clone().expect("a copy")));
        let pages = allocate(1);
        crate::modules::xmem::tests::SECTION_FILE.with(|slot| *slot.borrow_mut() = None);
        let at = reserve(PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 1, pages.as_ptr()), at);
        assert_eq!(
            resolve_guest_range(at as usize, PAGE).unwrap_err(),
            ResolveError::Pagefile
        );
        assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    // The registry tests below need a section with real host-visible
    // backing, but not the session's shared directory: they build one over
    // their own temporary file, so they run without a game or a Wine
    // launcher.

    /// A submission number no other test has used.
    ///
    /// The registry deliberately remembers a retirement for the life of the
    /// process (a reused number must not resurrect a stale range), and the
    /// test harness runs these tests in one process in *name* order, which is
    /// not source order. A number shared between two tests is therefore
    /// retired by the first and refused by the second, wherever they run:
    /// the sharing was the defect, not the registry's permanent retirement.
    fn fresh_submission() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }

    /// An address no real view occupies; the resolver reads only the page
    /// table, so a range here is never dereferenced.
    const FAKE: usize = 1 << 47;

    /// A share file of `pages` pages and the section over it, with the
    /// backing identity the test wants. The file must outlive the section.
    fn share_section(
        directory: &tempfile::TempDir,
        name: &str,
        pages: usize,
        id: u64,
        generation: u64,
    ) -> (Arc<Section>, PathBuf) {
        let path = directory.path().join(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("a share file");
        let size = pages * PAGE;
        file.set_len(size as u64).expect("the share file's length");
        let backing = Backing::new(
            id,
            generation,
            path.clone(),
            file.try_clone().expect("a copy"),
        );
        let section =
            super::super::file_section(&file, size, Some(backing)).expect("a share section");
        (section, path)
    }

    /// A share file, its section and the directory owning both.
    struct SyntheticShare {
        section: Arc<Section>,
        path: PathBuf,
        size: usize,
        _directory: tempfile::TempDir,
    }

    impl SyntheticShare {
        fn new(pages: usize) -> Self {
            let directory = tempfile::tempdir().expect("a temporary directory");
            let id = next_id().expect("a share id");
            let (section, path) = share_section(&directory, "share.bin", pages, id, GENERATION);
            SyntheticShare {
                section,
                path,
                size: pages * PAGE,
                _directory: directory,
            }
        }

        /// A lease on `[offset, offset + length)` of the share file, as
        /// [`resolve_guest_range`] would return it.
        fn lease(&self, offset: usize, length: usize) -> Lease {
            let backing = self.section.share.as_ref().expect("a share backing");
            Lease {
                range: Range {
                    id: backing.id,
                    generation: backing.generation,
                    offset: offset as u64,
                    length: length as u64,
                    file_size: self.size as u64,
                },
                path: self.path.clone(),
                section: self.section.clone(),
            }
        }

        /// Moves the section out, so the caller owns every reference and can
        /// prove the registry keeps the backing alive on its own.
        fn into_section(self) -> (Arc<Section>, PathBuf, tempfile::TempDir, usize) {
            (self.section, self.path, self._directory, self.size)
        }
    }

    /// A page-table view entry installed directly and removed when dropped.
    /// The resolver reads only this bookkeeping, so tests can forge bounds a
    /// title could never map.
    struct FakeView(usize);

    impl FakeView {
        fn install(at: usize, size: usize, slice: super::super::Slice) -> Self {
            let mut physical = super::super::physical();
            physical.views.insert(at, (size, slice));
            // A forged view is a view change like any other: the resolver's
            // refusal memo must not outlive it.
            physical.views_changed();
            FakeView(at)
        }
    }

    impl Drop for FakeView {
        fn drop(&mut self) {
            let mut physical = super::super::physical();
            physical.views.remove(&self.0);
            physical.views_changed();
        }
    }

    /// A range stays retained, and its backing mapped, after the guest frees
    /// the page numbers and unmaps the view. Missing windows and allocations
    /// are explicit errors, never a zero-filled range.
    #[test]
    fn retained_ranges_outlive_freed_pages_and_unmapped_views() {
        let _serial = serial();
        let (section, path, _directory, size) = SyntheticShare::new(2).into_section();
        let id = section.share.as_ref().expect("a share backing").id;
        let pages = allocate(2);
        {
            let mut physical = super::super::physical();
            for (index, page) in pages.iter().enumerate() {
                physical.pages.insert(
                    *page,
                    super::super::Slice {
                        section: section.clone(),
                        index,
                    },
                );
            }
        }
        // From here on the page table, then the mapped view, are the only
        // owners of the section; later the registry must be.
        drop(section);
        let at = reserve(2 * PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 2, pages.as_ptr()), at);

        let lease = resolve_guest_range(at as usize, PAGE).expect("page 0 resolves");
        assert_eq!(lease.range.id, id);
        let submission = fresh_submission();
        let key = lease
            .retain(submission)
            .expect("the submission retains the range");
        drop(lease);

        // The guest frees the page numbers while its view is still mapped:
        // the view keeps resolving and the range stays retained.
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        let through_view =
            resolve_guest_range(at as usize, PAGE).expect("a live view still resolves");
        assert_eq!(through_view.range.id, id);
        drop(through_view);
        assert!(retained(submission, id, GENERATION, 0, PAGE as u64).is_ok());

        // Unmap the view: neither page numbers nor views remain, so only the
        // retained range can keep the backing alive now.
        assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        assert_eq!(
            resolve_guest_range(at as usize, PAGE).unwrap_err(),
            ResolveError::NotMapped,
            "a range with no page numbers or views must not resolve"
        );
        let held = retained(submission, id, GENERATION, 0, PAGE as u64)
            .expect("the retained range keeps the backing alive");
        assert_eq!(held.path(), path.as_path());
        assert_eq!(held.file_size(), size as u64);
        assert_eq!(held.range.length, PAGE as u64);
        assert!(path.exists(), "the share file must not be unlinked");

        // A window and an allocation nobody retained are explicit errors.
        assert_eq!(
            retained(submission, id, GENERATION, PAGE as u64, PAGE as u64).unwrap_err(),
            RegistryError::MissingRange {
                id,
                offset: PAGE as u64,
                length: PAGE as u64,
            }
        );
        assert_eq!(
            retained(submission, id + 1, GENERATION, 0, PAGE as u64).unwrap_err(),
            RegistryError::Missing { id: id + 1 }
        );

        drop(held);
        assert_eq!(retire(submission).expect("retire the submission"), 1);
        assert!(
            !is_retained(key),
            "the last reference must drop the retained range"
        );
    }

    /// Two submissions retain one range: it lives until both fences retire,
    /// in either order.
    #[test]
    fn two_submissions_share_a_range_until_the_last_retires() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let first = fresh_submission();
        let second = fresh_submission();
        let key = lease.retain(first).expect("the first submission retains");
        assert_eq!(
            lease.retain(second).expect("the second submission retains"),
            key
        );
        assert!(is_retained(key), "the range is registered");

        // The first fence retires: the second submission still holds it.
        assert_eq!(retire(first).expect("retire the first"), 1);
        assert!(
            is_retained(key),
            "a second submission still references the range"
        );
        assert!(retained(second, key.id, GENERATION, key.offset, key.length).is_ok());

        // The last fence retires: the registry drops the range and backing.
        assert_eq!(retire(second).expect("retire the second"), 1);
        assert!(!is_retained(key), "the last reference must drop the range");
        assert_eq!(
            retained(second, key.id, GENERATION, key.offset, key.length).unwrap_err(),
            RegistryError::Retired(second),
        );
    }

    /// Retiring the later submission first must leave the earlier one's
    /// range intact.
    #[test]
    fn release_order_does_not_matter() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let earlier = fresh_submission();
        let later = fresh_submission();
        let key = lease.retain(earlier).expect("retain for the earlier fence");
        lease.retain(later).expect("retain for the later fence");

        assert_eq!(retire(later).expect("retire the later fence"), 1);
        assert!(is_retained(key), "the earlier fence still references it");
        assert!(retained(earlier, key.id, GENERATION, key.offset, key.length).is_ok());

        assert_eq!(retire(earlier).expect("retire the earlier fence"), 1);
        assert!(!is_retained(key), "the last reference is gone");
    }

    /// A generation the caller still believes in, or a backing the page
    /// table forged, is an explicit error.
    #[test]
    fn stale_generations_are_explicit_errors() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let submission = fresh_submission();
        let key = lease.retain(submission).expect("retain");
        assert_eq!(
            retained(submission, key.id, GENERATION + 1, 0, PAGE as u64).unwrap_err(),
            RegistryError::StaleGeneration {
                id: key.id,
                generation: GENERATION + 1,
            }
        );
        assert_eq!(retire(submission).expect("retire"), 1);

        // A backing with a foreign generation or a zero id can only come
        // from a corrupted page table; the resolver refuses it rather than
        // naming a file the host must not map.
        let directory = tempfile::tempdir().expect("a temporary directory");
        for (index, (id, generation)) in [(7, GENERATION + 1), (0, GENERATION)]
            .into_iter()
            .enumerate()
        {
            let at = FAKE + index * PAGE;
            let name = format!("stale-{index}.bin");
            let (section, _path) = share_section(&directory, &name, 1, id, generation);
            let view = FakeView::install(at, PAGE, super::super::Slice { section, index: 0 });
            assert_eq!(
                resolve_guest_range(at, PAGE).unwrap_err(),
                ResolveError::Stale,
                "id {id} generation {generation} must be refused"
            );
            drop(view);
        }
    }

    /// A rounded span that leaves its section is refused, even when a view
    /// claims to show it; a span that fits still resolves.
    #[test]
    fn ranges_crossing_a_section_end_are_refused() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let view = FakeView::install(
            FAKE,
            2 * PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        assert_eq!(
            resolve_guest_range(FAKE, 2 * PAGE).unwrap_err(),
            ResolveError::OutOfBounds,
            "the second page is outside the one-page section"
        );
        let inside = resolve_guest_range(FAKE, PAGE).expect("the first page is inside");
        assert_eq!((inside.range.offset, inside.range.length), (0, PAGE as u64));
        drop(view);
    }

    /// Releasing twice, retiring twice, and retaining after retirement are
    /// explicit errors (the documented policy), not silent no-ops.
    #[test]
    fn double_release_is_an_explicit_error() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let submission = fresh_submission();
        let key = lease.retain(submission).expect("retain");
        assert_eq!(release(key, submission), Ok(()));
        assert_eq!(
            release(key, submission).unwrap_err(),
            RegistryError::NotRetained {
                submission,
                key,
            }
        );
        assert!(!is_retained(key), "the released range is gone");

        // A submission with no references left may retire, but only once.
        assert_eq!(retire(submission).expect("retire after release"), 0);
        assert_eq!(
            retire(submission).unwrap_err(),
            RegistryError::Retired(submission)
        );
        assert_eq!(
            lease.retain(submission).unwrap_err(),
            RegistryError::Retired(submission)
        );
        assert_eq!(
            release(key, submission).unwrap_err(),
            RegistryError::Retired(submission)
        );
    }

    /// A retirement is remembered for the life of the process: the retired
    /// number is refused from then on, and only a fresh one may retain. The
    /// lease tests once shared fixed numbers and depended on their execution
    /// order because of this; the numbers are now per test.
    #[test]
    fn a_retired_submission_number_never_names_a_new_lease() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let retired = fresh_submission();
        let fresh = fresh_submission();
        assert_ne!(retired, fresh, "the allocator must not repeat a number");

        let key = lease.retain(retired).expect("retain");
        assert_eq!(retire(retired).expect("retire"), 1);
        assert!(!is_retained(key), "the retirement drops the range");
        assert_eq!(
            lease.retain(retired).unwrap_err(),
            RegistryError::Retired(retired),
            "a retired number must not retain again"
        );

        // A fresh number for the very same range is independent of it.
        let key = lease.retain(fresh).expect("a fresh submission retains");
        assert!(is_retained(key), "the fresh reference keeps the range");
        assert!(retained(fresh, key.id, GENERATION, 0, PAGE as u64).is_ok());
        assert_eq!(retire(fresh).expect("retire the fresh submission"), 1);
        assert!(!is_retained(key), "the last reference is gone");
    }

    /// The retired-pin refusal a boot measured on descriptor tables, compute
    /// root views, graphics root views and translated table entries:
    /// `guest backing not pinned: the pin's submission already retired`.
    ///
    /// That message had one source, [`seam_retain_error`]'s
    /// [`RegistryError::Retired`], and the seam could reach it with a token it
    /// had only just allocated. Tokens used to come from a process static
    /// *before* the registry lock was taken; a retirement (and the eviction it
    /// triggers) that ran in that window advanced the retired-row watermark
    /// past the not-yet-committed token, and the registry then reported a live
    /// token as retired. This test reproduces that interleaving exactly:
    ///
    /// 1. a list issues its pin token;
    /// 2. newer pins retire, and their eviction advances the watermark past
    ///    the first token (a boot does this thousands of times per frame);
    /// 3. the first list commits its token.
    ///
    /// Step 3 must succeed. Step 2's eviction must not leak into the explicit
    /// (queue-fence) id space either, so a fresh small submission still
    /// retains afterwards.
    #[test]
    fn a_pin_token_is_never_swallowed_by_a_newer_retirement() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let explicit_before = bounds().watermark;

        // 1. A list issues its token and is descheduled before it commits.
        let delayed = next_token().expect("a pin token");

        // 2. Newer pins retire until eviction passes the delayed token. The
        //    retired-row cap is what bounds the map; one full cap of newer
        //    retirements is what a streaming frame does many times over.
        for _ in 0..(SUBMISSIONS_CAPACITY + 8) {
            let newer = next_token().expect("a newer pin token");
            assert!(newer > delayed, "pin tokens are monotonic");
            lease.retain(newer).expect("the newer pin commits");
            retire(newer).expect("the newer retirement is recorded");
        }
        let advanced = bounds();
        assert!(
            advanced
                .token_watermark
                .is_some_and(|watermark| watermark > delayed),
            "eviction must have passed the delayed token for this to reproduce \
             the capture: {advanced:?}"
        );

        // 3. The delayed token is still live: it was issued-and-recorded in
        //    one step, so no newer retirement could swallow it.
        let key = lease
            .retain(delayed)
            .expect("a live pin token is never reported retired");
        assert!(is_retained(key), "the delayed pin keeps its range");
        assert!(
            retained(delayed, key.id, GENERATION, key.offset, key.length).is_ok(),
            "the delayed token names the range it pinned"
        );
        assert_eq!(retire(delayed).expect("the delayed pin retires once"), 1);
        assert_eq!(
            retire(delayed).unwrap_err(),
            RegistryError::Retired(delayed),
            "a second retirement is still refused"
        );

        // The token space's eviction never marks an explicit queue fence
        // retired: the two spaces keep separate watermarks.
        assert_eq!(
            bounds().watermark,
            explicit_before,
            "token eviction must not touch the explicit-submission watermark"
        );
        let explicit = fresh_submission();
        let key = lease.retain(explicit).expect("an explicit fence still pins");
        assert_eq!(retire(explicit).expect("the explicit fence retires"), 1);
        assert!(!is_retained(key));
    }

    /// A live pin retires exactly once, and a list that re-binds the same
    /// range after that retirement (a reused command list) pins it cleanly
    /// with a new token instead of being refused by the first pin's
    /// retirement.
    #[test]
    fn a_live_pin_retires_once_and_a_reused_list_pins_again() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let view = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let resolver = ShareResolver;

        // First list: resolve, pin, retire.
        let range = resolver.resolve(FAKE as u64, 0x40).expect("resolve");
        let first = resolver.retain(&range).expect("the first pin");
        let key = RangeKey {
            id: range.allocation_id,
            generation: GENERATION,
            offset: range.byte_offset,
            length: range.size,
        };
        assert!(is_retained(key), "the live pin keeps the backing");
        assert!(retained(first, key.id, GENERATION, key.offset, key.length).is_ok());
        resolver.retire(first).expect("the first retirement");
        assert!(!is_retained(key), "retirement drops the only reference");
        assert!(
            matches!(resolver.retire(first), Err(SeamError::Retire(_))),
            "a live pin retires exactly once"
        );

        // Second list: the same guest range, resolved and pinned again while
        // the first pin's retirement is already recorded.
        let again = resolver
            .resolve(FAKE as u64, 0x40)
            .expect("the reused list resolves the same range");
        assert_eq!(again, range, "the same guest range is one share window");
        let second = resolver.retain(&again).expect("the reused pin commits");
        assert_ne!(second, first, "a pin token is never reused");
        assert!(is_retained(key), "the reused pin keeps the backing again");
        assert!(retained(second, key.id, GENERATION, key.offset, key.length).is_ok());
        assert_eq!(retire(second).expect("the reused pin retires"), 1);
        assert!(!is_retained(key));

        drop(view);
    }

    /// The seam over the real share provider: an unaligned guest address
    /// resolves to the page window that holds it, retaining pins the range in
    /// the registry until the token retires, and a second retirement is
    /// refused. No GPU work.
    #[test]
    fn share_resolver_pins_unaligned_ranges_until_retire() {
        let _serial = serial();
        let share = SyntheticShare::new(2);
        let view = FakeView::install(
            FAKE,
            2 * PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let resolver = ShareResolver;

        let range = resolver
            .resolve(FAKE as u64 + 0x123, 0x456)
            .expect("an unaligned guest address");
        assert_eq!(range.allocation_id, share.section.share.as_ref().unwrap().id);
        assert_eq!(range.generation, 1);
        assert_eq!(range.byte_offset, 0, "the containing page is the window");
        assert_eq!(range.size, PAGE as u64);
        let key = RangeKey {
            id: range.allocation_id,
            generation: GENERATION,
            offset: range.byte_offset,
            length: range.size,
        };

        let token = resolver.retain(&range).expect("retain the range");
        assert!(is_retained(key), "the pin must register the range");
        // Retaining a range that was not resolved here is refused, not
        // silently accepted.
        assert!(matches!(
            resolver.retain(&range),
            Err(SeamError::Retain(_)),
        ));

        resolver.retire(token).expect("retire the pin");
        assert!(!is_retained(key), "the pin must release the range");
        assert!(
            matches!(resolver.retire(token), Err(SeamError::Retire(_))),
            "a second retirement is refused"
        );

        // A range reaching into the second page resolves to both pages.
        let spanning = resolver
            .resolve(FAKE as u64 + PAGE as u64 - 0x10, 0x20)
            .expect("a page-spanning range");
        assert_eq!((spanning.byte_offset, spanning.size), (0, 2 * PAGE as u64));
        let token = resolver.retain(&spanning).expect("retain the span");
        resolver.retire(token).expect("retire the span");

        // The byte past the mapped view is not granted.
        assert!(matches!(
            resolver.resolve(FAKE as u64 + 2 * PAGE as u64, 1),
            Err(SeamError::Unmapped { .. }),
        ));
        assert!(matches!(
            resolver.resolve(0, 1),
            Err(SeamError::Invalid(_)),
        ));
        drop(view);
    }

    /// A pagefile-backed section has no host-visible backing: the seam
    /// reports it instead of naming a file that does not exist.
    #[test]
    fn share_resolver_reports_pagefile_and_stale_backing() {
        let _serial = serial();
        let file = tempfile::tempfile().expect("a temporary file");
        file.set_len(PAGE as u64).expect("one page");
        let section = super::super::file_section(&file, PAGE, None).expect("a pagefile section");
        let view = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: section.clone(),
                index: 0,
            },
        );
        assert!(
            matches!(
                ShareResolver.resolve(FAKE as u64, 0x10),
                Err(SeamError::Unsupported(_))
            ),
            "a pagefile-backed range must not resolve"
        );
        drop(view);

        // A backing with another generation is stale, not reused.
        let directory = tempfile::tempdir().expect("a temporary directory");
        let (section, _path) = share_section(&directory, "stale.bin", 1, 7, GENERATION + 1);
        let view = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice { section, index: 0 },
        );
        assert!(
            matches!(
                ShareResolver.resolve((FAKE + PAGE) as u64, 0x10),
                Err(SeamError::Invalid(_))
            ),
            "a stale generation must be refused"
        );
        drop(view);
    }

    /// Console device creation installs the share resolver for a Metal
    /// session, so every later bind has one, and never installs it for the
    /// D3D12 reference backend. A second install is a no-op: the same
    /// resolver stays installed, exactly once.
    ///
    /// This is the device-creation path's install entry (the HLE calls
    /// `install_share_resolver` from `d3d12x::create_device`); the share
    /// directory is deliberately not consulted, so an unconfigured session
    /// still resolves ranges from the page registry.
    #[test]
    fn device_creation_installs_the_resolver_only_for_metal_and_once() {
        let _serial = serial();
        uninstall_for_test();
        install_for_backend(GpuBackend::D3d12);
        assert!(
            bindings::resolver().is_none(),
            "the D3D12 reference backend must not install the share resolver"
        );

        install_for_backend(GpuBackend::Metal);
        let first = bindings::resolver().expect("the Metal backend installs the resolver");
        install_for_backend(GpuBackend::Metal);
        let second = bindings::resolver().expect("the resolver stays installed");
        assert!(
            Arc::ptr_eq(&first, &second),
            "a second install must not replace the resolver"
        );

        uninstall_for_test();
        assert!(bindings::resolver().is_none());
    }

    /// The literal device-creation entry (`d3d12x::create_device` calls
    /// `xmem::install_share_resolver`) installs the resolver in a Metal
    /// session. Run with `VICTORY_BACKEND=metal`; skipped otherwise, because
    /// the backend switch is read once per process.
    #[test]
    fn device_creation_entry_installs_under_a_metal_session() {
        let _serial = serial();
        let metal = std::env::var("VICTORY_BACKEND")
            .map(|value| value.trim().eq_ignore_ascii_case("metal"))
            .unwrap_or(false);
        if !metal {
            eprintln!("skipped: VICTORY_BACKEND is not metal");
            return;
        }
        uninstall_for_test();
        super::super::install_share_resolver();
        assert!(
            bindings::resolver().is_some(),
            "device creation must leave the resolver installed"
        );
        uninstall_for_test();
    }

    /// The resolver installed at device creation is the real share provider:
    /// it names the page registry's allocation id and refuses an unprovable
    /// range by name instead of fabricating one.
    #[test]
    fn the_installed_resolver_uses_the_real_id_and_refuses_unknown_ranges() {
        let _serial = serial();
        let share = SyntheticShare::new(1);
        let at = FAKE + 16 * PAGE;
        let view = FakeView::install(
            at,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        uninstall_for_test();
        install_for_backend(GpuBackend::Metal);
        let resolver = bindings::resolver().expect("installed at device creation");

        let range = resolver
            .resolve(at as u64 + 0x40, 0x80)
            .expect("a tracked range resolves");
        let id = share.section.share.as_ref().expect("a share backing").id;
        assert_eq!(range.allocation_id, id, "the registry's real allocation id");
        assert_eq!(range.generation, 1);
        assert_eq!((range.byte_offset, range.size), (0, PAGE as u64));

        let token = resolver.retain(&range).expect("pin the resolved range");
        resolver.retire(token).expect("retire the pin");

        // A page no tracked view shows is refused by name: no allocation id
        // is invented for it.
        let missing = at + PAGE;
        assert_eq!(
            resolver.resolve(missing as u64, 0x10).unwrap_err(),
            SeamError::Unmapped {
                address: missing as u64,
                len: 0x10,
            }
        );

        drop(view);
        uninstall_for_test();
    }

    /// The retired-row cap is a positive default and the env knob only accepts
    /// a positive integer; the registry seeds itself with the result.
    #[test]
    fn retired_capacity_defaults_and_parses() {
        let _serial = serial();
        assert_eq!(parse_capacity(None), SUBMISSIONS_CAPACITY);
        assert_eq!(parse_capacity(Some("")), SUBMISSIONS_CAPACITY);
        assert_eq!(parse_capacity(Some("0")), SUBMISSIONS_CAPACITY);
        assert_eq!(parse_capacity(Some("-4")), SUBMISSIONS_CAPACITY);
        assert_eq!(parse_capacity(Some("many")), SUBMISSIONS_CAPACITY);
        assert_eq!(parse_capacity(Some("17")), 17);
        assert_eq!(parse_capacity(Some(" 17 ")), 17);

        let registry = Registry::new(SUBMISSIONS_CAPACITY);
        assert_eq!(registry.capacity, SUBMISSIONS_CAPACITY);
        assert_eq!(registry.retired_watermark, None);
        assert!(registry.submissions.is_empty());
        // The process registry has a real, positive bound.
        assert!(bounds().capacity >= 1);
    }

    /// A sustained streaming loop must keep the submission map O(in-flight)
    /// rather than growing one row per retired submission forever.
    ///
    /// 10,000 cycles of retain/use/retire (two pins each) over one retained
    /// range, with fences retiring out of order and one live pin spanning the
    /// whole run. A local registry with a small capacity keeps the test
    /// deterministic and independent of the process registry's contents.
    #[test]
    fn sustained_streaming_bounds_the_retired_submission_map() {
        let _serial = serial();
        const CYCLES: u64 = 10_000;
        const CAPACITY: usize = 64;

        let share = SyntheticShare::new(1);
        let lease = share.lease(0, PAGE);
        let mut registry = Registry::new(CAPACITY);

        // The live pin spans the whole run: the retained range and its backing
        // must survive every eviction until this fence retires.
        let live = 1;
        let victim = 2;
        let key = registry.retain(&lease, live).expect("the live pin retains");
        registry
            .retain(&lease, victim)
            .expect("the reuse victim retains");
        assert_eq!(registry.retire(victim).expect("retire the victim"), 1);

        let mut watermark = registry.retired_watermark;
        let mut peak = registry.submissions.len();
        for cycle in 0..CYCLES {
            let older = 1000 + cycle * 2;
            let newer = older + 1;
            assert_eq!(
                registry
                    .retain(&lease, older)
                    .expect("retain the older fence"),
                key
            );
            assert_eq!(
                registry
                    .retain(&lease, newer)
                    .expect("retain the newer fence"),
                key
            );

            // A completion handler may run for the newer fence first: the
            // registry must not let that release the older fence's reference.
            assert_eq!(registry.retire(newer).expect("retire the newer fence"), 1);
            assert_eq!(registry.retire(older).expect("retire the older fence"), 1);

            // The live pin's range is never dropped, at any point in the loop.
            assert!(
                registry.is_retained(&key),
                "cycle {cycle} dropped a live pin's retained range"
            );
            assert!(
                registry
                    .retained(live, key.id, GENERATION, key.offset, key.length)
                    .is_ok(),
                "cycle {cycle} lost the live pin's lease"
            );

            let len = registry.submissions.len();
            assert!(
                len <= registry.capacity,
                "cycle {cycle}: {len} submission rows exceed capacity {}",
                registry.capacity
            );
            assert!(
                registry.retained.len() == 1,
                "cycle {cycle}: one range must stay retained"
            );
            peak = peak.max(len);

            // The watermark only exists once the map first exceeds capacity,
            // then advances monotonically as more retired rows are evicted.
            if let Some(advanced) = registry.retired_watermark {
                assert!(
                    watermark.is_none_or(|watermark| advanced >= watermark),
                    "cycle {cycle}: the watermark went backwards"
                );
                watermark = Some(advanced);
            }
        }

        let watermark = watermark.expect("the map was bounded by eviction");
        assert!(
            victim <= watermark,
            "the victim {victim} must be at or below the watermark {watermark}"
        );
        assert!(!registry.submissions.contains_key(&victim));

        // Reusing the evicted number must not resurrect a stale range: the
        // absent row is retired by the watermark, exactly like a present
        // `Submission::Retired` row.
        assert_eq!(
            registry.retain(&lease, victim).unwrap_err(),
            RegistryError::Retired(victim),
            "an evicted number must not retain again"
        );
        assert_eq!(
            registry.release(key, victim).unwrap_err(),
            RegistryError::Retired(victim)
        );
        assert_eq!(
            registry
                .retained(victim, key.id, GENERATION, key.offset, key.length)
                .unwrap_err(),
            RegistryError::Retired(victim)
        );
        assert_eq!(
            registry.retire(victim).unwrap_err(),
            RegistryError::Retired(victim)
        );
        // Above the watermark an absent row is unknown, not retired.
        let never = 1 << 40;
        assert_eq!(
            registry.release(key, never).unwrap_err(),
            RegistryError::UnknownSubmission(never)
        );

        // The live pin still owns the range; only its own fence drops it.
        assert!(registry.is_retained(&key));
        assert_eq!(registry.retire(live).expect("retire the live pin"), 1);
        assert!(!registry.is_retained(&key));

        eprintln!(
            "bounded share registry: cycles={CYCLES} peak={peak} capacity={} watermark={watermark}",
            registry.capacity
        );
    }

    /// The 17-event shape: a multi-hundred-MB range shown by one 64 KiB slice
    /// at a time, with the view boundaries falling at every page and inside a
    /// run. Every slice is contiguous in one share file, so the range must be
    /// one window and neither not-contiguous cause may move.
    ///
    /// This is the direct regression for the class Boot #49 reported as "not one
    /// contiguous shared allocation": if the cause were only that the range
    /// spans several slices, this range would be refused, and it is not.
    #[test]
    fn a_multi_hundred_megabyte_range_across_many_slices_resolves_with_no_refusals() {
        let _serial = serial();
        let pages = 3000; // 187.5 MiB
        let share = SyntheticShare::new(pages);
        let before = not_contiguous_refusals();
        let mut views = Vec::with_capacity(pages / 3 + 1);
        let mut page = 0;
        // One view per 1, 2 or 3 slices, so the walk crosses a view boundary
        // at a page that is not a multiple of any fixed run length.
        let mut run = 1;
        while page < pages {
            let n = run.min(pages - page);
            views.push(FakeView::install(
                FAKE + page * PAGE,
                n * PAGE,
                super::super::Slice {
                    section: share.section.clone(),
                    index: page,
                },
            ));
            page += n;
            run = match run {
                1 => 2,
                2 => 3,
                _ => 1,
            };
        }

        let lease = resolve_guest_range(FAKE, pages * PAGE)
            .expect("several hundred MiB of contiguous slices must be one window");
        assert_eq!(lease.range.offset, 0);
        assert_eq!(lease.range.length, (pages * PAGE) as u64);
        assert_eq!(lease.file_size(), (pages * PAGE) as u64);
        assert_eq!(
            not_contiguous_refusals(),
            before,
            "a multi-slice range must not be counted as a refusal"
        );
        drop((lease, views));
    }

    /// Two sections over one share file (same id, same generation) are one
    /// file: the range's bytes are contiguous in it, so the walk merges them
    /// into one window instead of refusing the first section change. Boot #49's
    /// 17 refusals were one file's pages, not two files' (`cross_backing`
    /// stayed at zero).
    #[test]
    fn two_sections_over_one_share_file_resolve_as_one_window() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let id = next_id().expect("a share id");
        let (first, path) =
            share_section(&directory, "share.bin", 8, id, GENERATION);
        // A second section over the same file, with its own `Backing`, as a
        // second mapper of one allocation would create.
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .expect("the same share file");
        let backing = Backing::new(id, GENERATION, path.clone(), file);
        let second = super::super::file_section_sized(
            &backing._file,
            8 * PAGE,
            8 * PAGE,
            Some(backing.clone()),
        )
        .expect("a second section over the same file");

        let before = not_contiguous_refusals();
        let cross = cross_backing_refusals();
        let _first_view = FakeView::install(
            FAKE,
            2 * PAGE,
            super::super::Slice {
                section: first.clone(),
                index: 4,
            },
        );
        let _second_view = FakeView::install(
            FAKE + 2 * PAGE,
            2 * PAGE,
            super::super::Slice {
                section: second,
                index: 6,
            },
        );
        let lease = resolve_guest_range(FAKE, 4 * PAGE)
            .expect("one file shown by two sections is still one window");
        assert_eq!(
            (lease.range.offset, lease.range.length),
            ((4 * PAGE) as u64, (4 * PAGE) as u64)
        );
        assert_eq!(
            (not_contiguous_refusals(), cross_backing_refusals()),
            (before, cross),
            "merging one file must not be counted as a refusal"
        );
        drop(lease);
    }

    /// The two not-contiguous causes cross the seam with distinguishable
    /// spellings while both keep the fixed "not one contiguous shared
    /// allocation" word the census greps, and each moves only its own counter.
    #[test]
    fn page_gap_and_unshared_section_cross_the_seam_distinguishably() {
        let _serial = serial();
        const WORD: &str = "not one contiguous shared allocation";
        let gap = seam_resolve_error(
            ResolveError::NotContiguous(NotContiguous::PageGap),
            0,
            1,
        )
        .to_string();
        let unshared = seam_resolve_error(
            ResolveError::NotContiguous(NotContiguous::UnsharedSection),
            0,
            1,
        )
        .to_string();
        assert!(gap.contains(WORD), "the census word survives: {gap}");
        assert!(unshared.contains(WORD), "the census word survives: {unshared}");
        assert_ne!(gap, unshared, "the two causes are distinguishable past the seam");
        assert!(
            gap.contains("not consecutive in the section"),
            "a same-file page-index gap names its condition: {gap}"
        );
        assert!(
            unshared.contains("no share file"),
            "an unshared page names its condition: {unshared}"
        );
        assert!(
            !gap.contains("no share file"),
            "a page-index gap is not an unshared page: {gap}"
        );

        // A same-file gap inside one section still resolves a subrange that
        // does not cross it, and only the whole span moves the page-gap
        // counter.
        let share = SyntheticShare::new(2);
        let _first = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _second = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 2,
            },
        );
        let before = not_contiguous_refusals();
        assert_eq!(
            resolve_guest_range(FAKE, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap)
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "the page-gap counter moves, not the unshared one"
        );
        drop((_first, _second));

        // A pagefile page next to a shared one is the other cause and moves
        // the other counter.
        let file = tempfile::tempfile().expect("a temporary file");
        file.set_len(PAGE as u64).expect("one page");
        let pagefile = super::super::file_section(&file, PAGE, None).expect("a pagefile section");
        let mixed = FAKE + 32 * PAGE;
        let _mixed_share = FakeView::install(
            mixed,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _mixed_pagefile = FakeView::install(
            mixed + PAGE,
            PAGE,
            super::super::Slice {
                section: pagefile,
                index: 0,
            },
        );
        let before = not_contiguous_refusals();
        assert_eq!(
            resolve_guest_range(mixed, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::UnsharedSection)
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0, before.1 + 1),
            "the unshared-section counter moves, not the page-gap one"
        );
    }

    /// A registration probe resolves only the page that contains the
    /// buffer's first byte. A real page-index gap elsewhere in the allocation
    /// is not in the bytes a kind 2 registration names, so the buffer can
    /// register while the whole span still (correctly) refuses.
    #[test]
    fn a_registration_probe_resolves_the_first_page_across_a_real_gap() {
        let _serial = serial();
        let share = SyntheticShare::new(4);
        let _first = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _second = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 2,
            },
        );
        let before = not_contiguous_refusals();
        assert_eq!(
            resolve_guest_range(FAKE, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap),
            "the gap is in the views: pages 0 then 2 of one section"
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "the whole span is a real page-index gap"
        );

        let probe = ShareResolver
            .resolve_prefix(FAKE as u64)
            .expect("the page holding the first byte resolves");
        assert_eq!((probe.byte_offset, probe.size), (0, PAGE as u64));
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "a registration probe is not a binding refusal"
        );
    }

    /// The real page table, not a synthetic view: ascending physical pages
    /// mapped at ascending addresses are one window, and the same pages in a
    /// permuted order are a real page-index gap. Each page is still shareable
    /// on its own, so the refusal is the order, never a missing backing.
    #[test]
    fn a_permuted_physical_mapping_is_a_real_gap_not_a_build_artifact() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let pages = allocate(4);
        let at = reserve(4 * PAGE);
        assert_eq!(XMemMapPhysicalPages(at, 4, pages.as_ptr()), at);

        let lease = resolve_guest_range(at as usize, 4 * PAGE)
            .expect("ascending pages of one section are one window");
        assert_eq!(
            (lease.range.offset, lease.range.length),
            (0, (4 * PAGE) as u64)
        );
        drop(lease);

        // The same four pages shown in the order 2, 0, 1, 3: the section's
        // page indices do not increase by one at each guest page, so no one
        // file window names the range.
        let permuted = [pages[2], pages[0], pages[1], pages[3]];
        assert_eq!(XMemMapPhysicalPages(at, 4, permuted.as_ptr()), at);
        let before = not_contiguous_refusals();
        assert_eq!(
            resolve_guest_range(at as usize, 4 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap)
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "the permuted span is a real page-index gap"
        );
        for page in 0..4 {
            resolve_guest_range(at as usize + page * PAGE, PAGE).unwrap_or_else(|error| {
                panic!("page {page} of the permuted mapping is share-backed: {error}")
            });
        }

        assert_eq!(XMemMapPhysicalPages(at, 4, std::ptr::null()), at);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A range the title maps contiguously but in several bind calls is still
    /// one window: each call leaves its own adjacent view of one section, and
    /// the walk joins them by the section's own page order, not by where the
    /// views happen to end.
    #[test]
    fn a_mapping_split_across_bind_calls_resolves_as_one_window() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let pages = allocate(8);
        let at = reserve(8 * PAGE) as usize;
        // Three calls: [0, 3), [3, 6), [6, 8) of one section, adjacent in the
        // guest's address space. A title splits a heap this way whenever it
        // grows it.
        assert_eq!(
            XMemMapPhysicalPages(at as *mut std::ffi::c_void, 3, pages.as_ptr()) as usize,
            at
        );
        assert_eq!(
            XMemMapPhysicalPages(
                (at + 3 * PAGE) as *mut std::ffi::c_void,
                3,
                pages[3..].as_ptr()
            ) as usize,
            at + 3 * PAGE
        );
        assert_eq!(
            XMemMapPhysicalPages(
                (at + 6 * PAGE) as *mut std::ffi::c_void,
                2,
                pages[6..].as_ptr()
            ) as usize,
            at + 6 * PAGE
        );

        let before = (not_contiguous_refusals(), cross_backing_refusals());
        let lease = resolve_guest_range(at, 8 * PAGE)
            .expect("three adjacent views of one section are one window");
        assert_eq!(
            (lease.range.offset, lease.range.length),
            (0, (8 * PAGE) as u64),
            "the window is the section's own first eight pages"
        );
        drop(lease);

        // A subrange crossing a view boundary keeps its exact in-file offset.
        let crossing = resolve_guest_range(at + 2 * PAGE + 0x40, PAGE + 0x80)
            .expect("a range crossing a view boundary resolves");
        assert_eq!(
            (crossing.range.offset, crossing.range.length),
            ((2 * PAGE) as u64, (2 * PAGE) as u64)
        );
        drop(crossing);
        assert_eq!(
            (not_contiguous_refusals(), cross_backing_refusals()),
            before,
            "joining adjacent views of one section is not a refusal"
        );

        assert_eq!(
            XMemMapPhysicalPages(at as *mut std::ffi::c_void, 8, std::ptr::null()) as usize,
            at
        );
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    /// The same pages mapped into a second window restart at the section's
    /// first page, so a range spanning both windows is honestly not one file
    /// window: the bytes at the second window are pages 0..n again, not n..2n.
    /// Neither window is weakened to bridge them, each still resolves, and
    /// repairing the second window makes the whole span one window again.
    #[test]
    fn a_second_window_over_one_section_is_a_real_gap() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let pages = allocate(8);
        let at = reserve(8 * PAGE) as usize;
        assert_eq!(
            XMemMapPhysicalPages(at as *mut std::ffi::c_void, 4, pages.as_ptr()) as usize,
            at
        );
        assert_eq!(
            XMemMapPhysicalPages(
                (at + 4 * PAGE) as *mut std::ffi::c_void,
                4,
                pages.as_ptr()
            ) as usize,
            at + 4 * PAGE,
            "the same four pages shown again in a second window"
        );

        let before = not_contiguous_refusals();
        assert_eq!(
            resolve_guest_range(at, 8 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap),
            "pages 0..4 then 0..4 again: the span is not one run"
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "the second window's restart is a page-index gap"
        );

        // Each window is still exactly the section's first four pages. A
        // refusal never becomes a two-window binding and never a longer one.
        for window in [at, at + 4 * PAGE] {
            let lease = resolve_guest_range(window, 4 * PAGE)
                .expect("a window over the section resolves");
            assert_eq!(
                (lease.range.offset, lease.range.length),
                (0, (4 * PAGE) as u64),
                "the window names the section's own pages, not eight of them"
            );
        }

        // Repairing the second window into the section's next four pages is a
        // view change: the same request now resolves, so a remembered refusal
        // never outlives the bookkeeping it was decided from.
        assert_eq!(
            XMemMapPhysicalPages(
                (at + 4 * PAGE) as *mut std::ffi::c_void,
                4,
                pages[4..].as_ptr()
            ) as usize,
            at + 4 * PAGE
        );
        let repaired = resolve_guest_range(at, 8 * PAGE)
            .expect("the repaired span is one run of one section");
        assert_eq!(
            (repaired.range.offset, repaired.range.length),
            (0, (8 * PAGE) as u64)
        );

        assert_eq!(
            XMemMapPhysicalPages(at as *mut std::ffi::c_void, 8, std::ptr::null()) as usize,
            at
        );
        assert_eq!(XMemFreePhysicalPages(8, pages.as_ptr()), 1);
    }

    /// The shape the boot measured: a 2,784-page span of one section refused
    /// once, then asked again by every retried bind. The first call walks every
    /// page and counts one refusal; the repeat reads the memo and walks
    /// nothing. `PAGES` is the boot's own span (174 MiB / 64 KiB).
    #[test]
    fn a_refused_range_is_walked_once_per_view_table() {
        let _serial = serial();
        const PAGES: usize = 2784;
        let share = SyntheticShare::new(PAGES + 1);
        let mut span = Some(FakeView::install(
            FAKE,
            (PAGES - 1) * PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        ));
        // The last page of the span shows the section's first page again: the
        // span is covered by one share file and still is not one run.
        let mut restart = Some(FakeView::install(
            FAKE + (PAGES - 1) * PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        ));
        let before = not_contiguous_refusals();
        let walked_before = walked();

        let first = std::time::Instant::now();
        assert_eq!(
            resolve_guest_range(FAKE, PAGES * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap)
        );
        let first_elapsed = first.elapsed();
        assert_eq!(
            walked() - walked_before,
            PAGES,
            "the first refusal walks the whole span"
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "one distinct refusal"
        );

        // Every retried bind asks the same question: the answer is remembered.
        let repeat = std::time::Instant::now();
        for _ in 0..64 {
            assert_eq!(
                resolve_guest_range(FAKE, PAGES * PAGE).unwrap_err(),
                ResolveError::NotContiguous(NotContiguous::PageGap)
            );
        }
        let repeat_elapsed = repeat.elapsed();
        assert_eq!(
            walked() - walked_before,
            PAGES,
            "a repeated refusal costs no second walk"
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "a repeated refusal is not counted again"
        );
        eprintln!(
            "page-index gap, {PAGES} pages: first walk {first_elapsed:?}, 64 repeats {repeat_elapsed:?}"
        );

        // A different request is a different question even when it rounds to
        // the same pages: it walks its own span and counts its own refusal.
        let walked_since = walked();
        assert_eq!(
            resolve_guest_range(FAKE, PAGES * PAGE - 1).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap)
        );
        assert_eq!(
            walked() - walked_since,
            PAGES,
            "a more specific request walks the span again"
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 2, before.1),
            "it is a second distinct refusal"
        );

        // Repairing the last page into the section's next page makes the span
        // one run: the memo is stale by one view change, not by policy.
        restart.take();
        span.take();
        let _whole = FakeView::install(
            FAKE,
            (PAGES + 1) * PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let lease = resolve_guest_range(FAKE, (PAGES + 1) * PAGE)
            .expect("one run of one section resolves after the repair");
        assert_eq!(
            (lease.range.offset, lease.range.length),
            (0, ((PAGES + 1) * PAGE) as u64)
        );
    }

    /// A page-index gap elsewhere in a mapping does not refuse the subrange an
    /// operation touches: it resolves with its exact offset and pins and
    /// retires cleanly, while the whole span still refuses.
    #[test]
    fn a_touched_subrange_of_a_gapped_mapping_pins_and_retires() {
        let _serial = serial();
        let share = SyntheticShare::new(4);
        let _first = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _second = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 2,
            },
        );
        let before = not_contiguous_refusals();
        assert_eq!(
            resolve_guest_range(FAKE, 2 * PAGE).unwrap_err(),
            ResolveError::NotContiguous(NotContiguous::PageGap),
            "the whole span has a gap"
        );

        // The operation touches only the second chunk: resolve exactly it, not
        // the spanning resource.
        let lease = resolve_guest_range(FAKE + PAGE + 0x20, 0x40)
            .expect("the touched subrange of the gapped mapping resolves");
        let (id, generation) = (lease.range.id, lease.range.generation);
        assert_eq!(
            (lease.range.offset, lease.range.length),
            ((2 * PAGE) as u64, PAGE as u64),
            "the exact in-file window and page-rounded length"
        );
        let submission = fresh_submission();
        let key = lease.retain(submission).expect("the touched subrange pins");
        assert!(is_retained(key));
        assert!(
            retained(submission, id, generation, (2 * PAGE) as u64, PAGE as u64).is_ok(),
            "the retained subrange names the exact offset and length"
        );
        assert_eq!(retire(submission).expect("the submission retires"), 1);
        assert!(!is_retained(key), "retirement drops the pin; none is leaked");
        assert_eq!(
            not_contiguous_refusals(),
            (before.0 + 1, before.1),
            "only the whole span was refused"
        );
    }

    /// A commit inside a larger reservation is not ours to release, so it keeps
    /// no share record and still refuses as committed title memory. The outcome
    /// counter now names *why* the commit-time backing declined it (Boot #49's
    /// 13-event class), and the fixed reason word is unchanged.
    #[test]
    fn a_commit_inside_a_larger_reservation_keeps_the_fixed_reason_and_is_named() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let size = 19_680usize;
        let before = commit_outcome_counts();
        // A plain reservation (not an XMem 64 KiB placeholder): committing
        // inside it must keep the title's own allocation, never be released
        // for a share view.
        let reservation = unsafe {
            super::VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(!reservation.is_null(), "the reservation failed");
        let inside = reservation
            .cast::<u8>()
            .wrapping_add(PAGE)
            .cast::<std::ffi::c_void>();
        let commit = crate::modules::xmem::XMemVirtualAlloc(
            inside,
            size,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
        );
        assert_eq!(commit, inside, "the commit inside the reservation failed");
        let after = commit_outcome_counts();
        assert_eq!(
            after[1],
            before[1] + 1,
            "the outcome is named not-own-commit: {after:?}"
        );
        assert_eq!(after[0], before[0], "nothing was shared");

        let at = inside as usize;
        let before = title_committed_refusals();
        let error = resolve_guest_range(at, size).unwrap_err();
        assert_eq!(error, ResolveError::TitleCommitted);
        let after = title_committed_refusals();
        assert_eq!(
            after[1],
            before[1] + 1,
            "the sub-commit class is counted: {after:?}"
        );
        assert_eq!(after[2], before[2], "this page is not its own allocation");
        assert_eq!(
            ShareResolver.resolve(at as u64, size as u64).unwrap_err().to_string(),
            "unsupported guest binding: the range is committed title memory with no host-visible share backing",
            "the fixed reason word is unchanged"
        );
        assert_eq!(
            not_contiguous_refusals(),
            (0, 0),
            "this class is not a not-contiguous refusal"
        );
        // SAFETY: the reservation this test made, and the commit inside it.
        unsafe { super::VirtualFree(reservation, 0, MEM_RELEASE) };
    }

    #[test]
    fn c88_commit_at_reservation_base_preserves_the_reserved_suffix() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let reservation = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(!reservation.is_null());
        let committed = crate::modules::xmem::XMemVirtualAlloc(
            reservation,
            19_680,
            MEM_COMMIT,
            0,
            PAGE_READWRITE,
        );
        assert_eq!(committed, reservation);
        let suffix = query(reservation as usize + 3 * PAGE).expect("reserved suffix");
        assert_eq!(suffix.State, MEM_RESERVE);
        assert_eq!(suffix.AllocationBase, reservation);
        unsafe { VirtualFree(reservation, 0, MEM_RELEASE) };
    }

    /// A whole commit the provider can serve records the `shared` outcome and
    /// resolves: the shareable half of the 13-event shape, at commit time.
    #[test]
    fn a_whole_shareable_commit_records_a_share_and_resolves() {
        let _serial = serial();
        let directory = tempfile::tempdir().expect("a temporary directory");
        let _share = ShareDirectory::configured(directory.path());
        let before = commit_outcome_counts();
        let size = 19_680usize;
        let at = crate::modules::xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null(), "the commit failed");
        let after = commit_outcome_counts();
        assert_eq!(
            after[0],
            before[0] + 1,
            "the commit is shared at commit time: {after:?}"
        );
        let lease = resolve_guest_range(at as usize, size).expect("the shareable commit resolves");
        assert_eq!((lease.range.offset, lease.range.length), (0, PAGE as u64));
        drop(lease);
        // SAFETY: the commit this test made.
        unsafe { super::VirtualFree(at, 0, MEM_RELEASE) };
    }

    /// The unshared-section cause is counted on its own and keeps its own
    /// spelling: a page with no share file is a different fix from a page gap.
    #[test]
    fn an_unshared_section_beside_a_shared_one_is_counted_apart() {
        let _serial = serial();
        let file = tempfile::tempfile().expect("a temporary file");
        file.set_len(PAGE as u64).expect("one page");
        let pagefile = super::super::file_section(&file, PAGE, None).expect("a pagefile section");
        let share = SyntheticShare::new(2);
        let before = not_contiguous_refusals();
        let _shared = FakeView::install(
            FAKE,
            PAGE,
            super::super::Slice {
                section: share.section.clone(),
                index: 0,
            },
        );
        let _foreign = FakeView::install(
            FAKE + PAGE,
            PAGE,
            super::super::Slice {
                section: pagefile,
                index: 0,
            },
        );
        let error = resolve_guest_range(FAKE, 2 * PAGE).unwrap_err();
        assert_eq!(
            error,
            ResolveError::NotContiguous(NotContiguous::UnsharedSection)
        );
        assert_eq!(
            not_contiguous_refusals(),
            (before.0, before.1 + 1),
            "the unshared-section counter moves, not the page-gap one"
        );
        let seam = ShareResolver
            .resolve(FAKE as u64, (2 * PAGE) as u64)
            .unwrap_err();
        assert!(
            matches!(&seam, SeamError::Unsupported(why)
                if why.contains("contiguous") && why.contains("no share file")),
            "the seam names the page with no share file: {seam}"
        );
    }
}
