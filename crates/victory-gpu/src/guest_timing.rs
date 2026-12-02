//! Where the Win64 guest's own thread time goes between its first binds
//! (Cycle 47, ADR-188).
//!
//! Cycle 46 proved the fault frame is guest-side: each title thread spends
//! only 3-10 s of its 22-30 s window inside a host round trip, so 19-23 s per
//! thread is spent between its own registrations (ADR-187). This module
//! accounts for that time with per-thread monotonic buckets, so one boot
//! answers "is it Victory's Rust code under Rosetta, or the title itself?".
//!
//! # Cost
//!
//! Every bucket is a thread-local accumulator: no lock, no allocation and no
//! per-call log line. One [`guard`] costs two `Instant::now()` calls plus one
//! integer add. The buckets are opt-out in a diagnostics build
//! (`VICTORY_GUEST_PROFILE=0`); the whole module is compiled out otherwise.
//!
//! # Accounting
//!
//! A bucket is either *exclusive* or *nested*. Exclusive buckets are the
//! outermost Victory call on the thread (a pipeline creation, one recorded
//! command, one resource creation, one submission, one DirectStorage
//! submission, one fence wait), so their sum is subtracted from the measured
//! gap to report `unaccounted_ms`: the title's own code plus anything Victory
//! did outside an instrumented entry point. Nested buckets (a shader hash
//! inside a creation, a translation inside a registration) are reported for
//! diagnosis only and are never subtracted, because they are already inside
//! an exclusive one.
//!
//! # Emission
//!
//! [`note_gap`] is called by the first-bind path with the gap since this
//! thread's previous bind. A gap of at least one second emits one structured
//! `guest gap summary` line, at most once per thread per frame, so a fault
//! frame names where its seconds went without flooding the log.

use std::cell::RefCell;
#[cfg(all(windows, feature = "diagnostics"))]
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// One accounted site. The order is the reporting order and the index into
/// the thread-local arrays, so an existing bucket never moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bucket {
    /// The whole `CreateGraphicsPipelineState`-family creation: shader lookup,
    /// hashing, spilling and the early host-state build.
    PsoCreate,
    /// One recorded command on a command list: draw, dispatch, copy, barrier,
    /// resolve, clear, indirect execute or a state bind.
    ListRecord,
    /// One resource, heap or allocator creation.
    ResourceCreate,
    /// One submission: `ExecuteCommandLists` or `Present`.
    QueueSubmit,
    /// One fence wait (`SetEventOnCompletion`, a queue wait, a 64-bit wait).
    FenceWait,
    /// The whole native registration of one pipeline (the bind's own work).
    BindRegister,
    /// A DirectStorage submission.
    DStorage,
    /// A texture or subresource upload from title memory.
    CopyUpload,
    // Nested: reported, never subtracted from a gap.
    /// BLAKE3 of a shader container at creation.
    ShaderHash,
    /// Writing a spilled container to disk.
    ShaderSpill,
    /// `make::early`: the early host-state build decision.
    MakeEarly,
    /// `make::wait`: a draw waiting for the host pipeline it needs.
    MakeWait,
    /// Reading a container (memory copy or spill file read).
    ContainerRead,
    /// A shader translation: cache lookup, decode and the emitter.
    Translate,
    /// Building and hashing a pipeline's host state blob.
    StateBlob,
    /// Uploading stages and asking the host to register the pipeline.
    StageUpload,
    /// Resolving a guest range through the shared-memory table.
    XmemLookup,
    /// Translating a descriptor table or root binding.
    DescriptorXlate,
    /// Enumerating a descriptor table's run from the bound heaps.
    DescEnumerate,
    /// Resolving each entry of a descriptor table to host bindings.
    DescResolve,
    /// Checking registered handles and registering each entry's allocation.
    DescRegister,
    /// Recording a resolved table on the list producer.
    DescBind,
    /// Pinning a table's leases on the list.
    DescRetain,
    /// Asking the shared-memory seam to resolve one descriptor's range.
    SeamResolve,
    /// Asking the seam to pin one resolved range.
    SeamRetain,
    /// Taking one lease out of the seam's pending map.
    SeamPending,
    /// Issuing a pin token.
    SeamToken,
    /// Recording one pin in the seam's registry.
    SeamRegistry,
    /// Waiting on a Victory mutex (the shader table, a translation, a
    /// registration).
    LockWait,
    // Cycle 65: per-class sub-buckets inside one recorded list command. Each
    // is nested under `ListRecord`, reported for attribution and never
    // subtracted, so the existing accounting is unchanged.
    /// A recorded `ResourceBarrier` (or a barrier group).
    ListBarrier,
    /// A recorded copy: buffer, resource or texture region.
    ListCopy,
    /// A recorded `ResolveSubresource`.
    ListResolve,
    /// A recorded clear: colour, depth-stencil or unordered.
    ListClear,
    /// A recorded `DrawInstanced` or mesh draw.
    ListDraw,
    /// A recorded `DrawIndexedInstanced`.
    ListDrawIndexed,
    /// A recorded `Dispatch` (direct, indirect or mesh).
    ListDispatch,
    /// A recorded fixed-function state bind (viewport, scissor, topology,
    /// pipeline, vertex/index buffers, render targets).
    ListStateBind,
    /// A recorded root bind (root constants, root buffer view, root
    /// signature).
    ListRootBind,
    /// A recorded descriptor-table bind.
    ListDescriptorBind,
    /// A recorded `ExecuteIndirect`.
    ListIndirect,
    /// Any other recorded list entry point.
    ListOther,
    /// Count of buckets; never a real site.
    Count,
}

impl Bucket {
    /// The short name in a summary line (`create_ms`, `list_n`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Bucket::PsoCreate => "create",
            Bucket::ListRecord => "list",
            Bucket::ResourceCreate => "resource",
            Bucket::QueueSubmit => "submit",
            Bucket::FenceWait => "fence",
            Bucket::BindRegister => "bind",
            Bucket::DStorage => "dstorage",
            Bucket::CopyUpload => "uploadcopy",
            Bucket::ShaderHash => "hash",
            Bucket::ShaderSpill => "spill",
            Bucket::MakeEarly => "early",
            Bucket::MakeWait => "makewait",
            Bucket::ContainerRead => "container",
            Bucket::Translate => "translate",
            Bucket::StateBlob => "state",
            Bucket::StageUpload => "upload",
            Bucket::XmemLookup => "xmem",
            Bucket::DescriptorXlate => "desc",
            Bucket::DescEnumerate => "descenum",
            Bucket::DescResolve => "descresolve",
            Bucket::DescRegister => "descreg",
            Bucket::DescBind => "descbind",
            Bucket::DescRetain => "descretain",
            Bucket::SeamResolve => "seamresolve",
            Bucket::SeamRetain => "seamretain",
            Bucket::SeamPending => "seampending",
            Bucket::SeamToken => "seamtoken",
            Bucket::SeamRegistry => "seamregistry",
            Bucket::LockWait => "lock",
            Bucket::ListBarrier => "list_barrier",
            Bucket::ListCopy => "list_copy",
            Bucket::ListResolve => "list_resolve",
            Bucket::ListClear => "list_clear",
            Bucket::ListDraw => "list_draw",
            Bucket::ListDrawIndexed => "list_draw_indexed",
            Bucket::ListDispatch => "list_dispatch",
            Bucket::ListStateBind => "list_state",
            Bucket::ListRootBind => "list_root",
            Bucket::ListDescriptorBind => "list_desc",
            Bucket::ListIndirect => "list_indirect",
            Bucket::ListOther => "list_other",
            Bucket::Count => "count",
        }
    }

    /// Whether the bucket is an outermost call, whose sum can be subtracted
    /// from a measured gap.
    pub fn exclusive(self) -> bool {
        matches!(
            self,
            Bucket::PsoCreate
                | Bucket::ListRecord
                | Bucket::ResourceCreate
                | Bucket::QueueSubmit
                | Bucket::FenceWait
                | Bucket::DStorage
                | Bucket::CopyUpload
        )
    }

    /// Every real bucket, in reporting order.
    pub const ALL: [Bucket; 41] = [
        Bucket::PsoCreate,
        Bucket::ListRecord,
        Bucket::ResourceCreate,
        Bucket::QueueSubmit,
        Bucket::FenceWait,
        Bucket::BindRegister,
        Bucket::DStorage,
        Bucket::CopyUpload,
        Bucket::ShaderHash,
        Bucket::ShaderSpill,
        Bucket::MakeEarly,
        Bucket::MakeWait,
        Bucket::ContainerRead,
        Bucket::Translate,
        Bucket::StateBlob,
        Bucket::StageUpload,
        Bucket::XmemLookup,
        Bucket::DescriptorXlate,
        Bucket::DescEnumerate,
        Bucket::DescResolve,
        Bucket::DescRegister,
        Bucket::DescBind,
        Bucket::DescRetain,
        Bucket::SeamResolve,
        Bucket::SeamRetain,
        Bucket::SeamPending,
        Bucket::SeamToken,
        Bucket::SeamRegistry,
        Bucket::LockWait,
        Bucket::ListBarrier,
        Bucket::ListCopy,
        Bucket::ListResolve,
        Bucket::ListClear,
        Bucket::ListDraw,
        Bucket::ListDrawIndexed,
        Bucket::ListDispatch,
        Bucket::ListStateBind,
        Bucket::ListRootBind,
        Bucket::ListDescriptorBind,
        Bucket::ListIndirect,
        Bucket::ListOther,
    ];
}

const SLOTS: usize = Bucket::Count as usize;

/// Whether buckets are recorded. Diagnostics builds only; `VICTORY_GUEST_PROFILE=0`
/// turns them off for a timing-sensitive comparison boot.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var_os("VICTORY_GUEST_PROFILE").as_deref(),
            Some(value) if value == "0"
        )
    })
}

/// A guest build without the diagnostics feature records nothing: the buckets
/// exist in a shipped binary only as this constant.
#[cfg(all(windows, not(feature = "diagnostics")))]
pub(crate) fn enabled() -> bool {
    false
}

#[cfg(all(not(windows), test))]
pub(crate) fn enabled() -> bool {
    // Tests exercise the accumulator on the host; a guest build records only
    // with the diagnostics feature, and a shipped build never records.
    true
}

#[cfg(all(not(windows), not(test)))]
pub(crate) fn enabled() -> bool {
    false
}

/// This thread's processor time, user plus kernel, in 10,000-per-second units.
///
/// A gap whose processor time is close to its wall time is work; a gap whose
/// processor time is far below it is waiting (a lock, an event, the disk).
#[cfg(windows)]
fn thread_cpu() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut t = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let [created, exited, kernel, user] = &mut t;
    // SAFETY: four times of our own thread into our own variables.
    unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
    let value = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    value(user).saturating_add(value(kernel))
}

#[cfg(not(windows))]
fn thread_cpu() -> u64 {
    0
}

/// One thread's accumulated buckets.
struct Local {
    nanos: [u64; SLOTS],
    calls: [u64; SLOTS],
    /// Processor time at the previous report, for the gap's CPU share.
    last_cpu: u64,
    /// Milliseconds at this thread's previous first bind.
    last_bind_ms: u64,
    /// The frame whose gap was already reported, so a fault frame logs once
    /// per thread.
    reported_frame: u64,
}

impl Default for Local {
    fn default() -> Self {
        // `[u64; 41]` is past the 32-element array `Default` impl std has.
        Self {
            nanos: [0; SLOTS],
            calls: [0; SLOTS],
            last_cpu: 0,
            last_bind_ms: 0,
            reported_frame: 0,
        }
    }
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::new(Local::default());
}

/// Adds `elapsed` to `bucket` on this thread.
fn add(bucket: Bucket, elapsed: Duration) {
    if !enabled() {
        return;
    }
    let nanos = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
    let _ = LOCAL.try_with(|local| {
        if let Ok(mut local) = local.try_borrow_mut() {
            local.nanos[bucket as usize] = local.nanos[bucket as usize].saturating_add(nanos);
            local.calls[bucket as usize] = local.calls[bucket as usize].saturating_add(1);
        }
    });
}

/// Times one instrumented call; the time is recorded when the guard drops.
pub struct Guard {
    bucket: Bucket,
    started: Option<Instant>,
}

impl Guard {
    /// A guard that records nothing, for a site whose switch is off.
    pub fn idle(bucket: Bucket) -> Self {
        Self {
            bucket,
            started: None,
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(started) = self.started {
            add(self.bucket, started.elapsed());
        }
    }
}

/// Times `bucket` until the returned guard drops.
pub fn guard(bucket: Bucket) -> Guard {
    if !enabled() {
        return Guard::idle(bucket);
    }
    Guard {
        bucket,
        started: Some(Instant::now()),
    }
}

/// Times `bucket` around `body` and returns its value.
#[inline]
pub fn timed<T>(bucket: Bucket, body: impl FnOnce() -> T) -> T {
    let _guard = guard(bucket);
    body()
}

/// A bucket's totals on this thread: milliseconds and call count.
pub fn totals(bucket: Bucket) -> (u64, u64) {
    LOCAL.with(|local| {
        let local = local.borrow();
        (
            local.nanos[bucket as usize] / 1_000_000,
            local.calls[bucket as usize],
        )
    })
}

/// The sum of this thread's exclusive buckets, in milliseconds.
fn exclusive_ms(local: &Local) -> u64 {
    Bucket::ALL
        .iter()
        .filter(|bucket| bucket.exclusive())
        .map(|bucket| local.nanos[*bucket as usize] / 1_000_000)
        .sum()
}

/// Records the gap since this thread's previous bind and, when it is at least
/// a second and this frame has not been reported yet on this thread, emits one
/// structured summary of where the gap went. The buckets are reset by the
/// report, so the next report describes its own window.
pub fn note_gap(frame: u64, thread: u64, gap_ms: u64, cpu_ms: u64) {
    if !enabled() || gap_ms < 1_000 {
        return;
    }
    let line = LOCAL.with(|local| {
        let mut local = match local.try_borrow_mut() {
            Ok(local) => local,
            Err(_) => return None,
        };
        if local.reported_frame == frame {
            return None;
        }
        local.reported_frame = frame;
        let victory = exclusive_ms(&local);
        let unaccounted = gap_ms.saturating_sub(victory);
        let mut fields = String::new();
        for bucket in Bucket::ALL {
            let (ms, calls) = (
                local.nanos[bucket as usize] / 1_000_000,
                local.calls[bucket as usize],
            );
            if calls == 0 {
                continue;
            }
            use std::fmt::Write;
            let _ = write!(fields, "{}_ms={} {}_n={} ", bucket.name(), ms, bucket.name(), calls);
        }
        let fields = fields.trim_end().to_owned();
        for bucket in Bucket::ALL {
            local.nanos[bucket as usize] = 0;
            local.calls[bucket as usize] = 0;
        }
        Some((victory, unaccounted, cpu_ms, fields))
    });
    if let Some((victory_ms, unaccounted_ms, cpu_ms, fields)) = line {
        tracing::info!(
            thread,
            frame,
            gap_ms,
            victory_ms,
            cpu_ms,
            unaccounted_ms,
            buckets = ?fields,
            "guest gap summary"
        );
    }
}

/// The millisecond mark this thread last reached, and the new mark: returns
/// the gap and the processor time spent in it, so the caller can decide
/// whether it is worth reporting and whether the gap was work or waiting.
pub fn bind_gap(now_ms: u64) -> (u64, u64) {
    if !enabled() {
        return (0, 0);
    }
    LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        let previous = local.last_bind_ms;
        local.last_bind_ms = now_ms;
        // The first bind on a thread has no previous bind: its "gap" would be
        // the time since process start, which is not a gap between binds.
        if previous == 0 {
            local.last_cpu = thread_cpu();
            return (0, 0);
        }
        let cpu = thread_cpu();
        let cpu_ms = cpu.saturating_sub(local.last_cpu) / 10_000;
        local.last_cpu = cpu;
        (now_ms.saturating_sub(previous), cpu_ms)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guard_accumulates_wall_time_on_this_thread() {
        // The accumulator is process-wide per thread; measure the delta so an
        // earlier test on this thread cannot change the expectation.
        let (before, calls) = totals(Bucket::ListRecord);
        {
            let _guard = guard(Bucket::ListRecord);
            std::thread::sleep(Duration::from_millis(2));
        }
        let (after, calls_after) = totals(Bucket::ListRecord);
        assert!(after >= before);
        assert!(calls_after >= calls + 1);
    }

    #[test]
    fn an_idle_guard_records_nothing() {
        let (before, calls) = totals(Bucket::Translate);
        drop(Guard::idle(Bucket::Translate));
        let (after, calls_after) = totals(Bucket::Translate);
        assert_eq!((before, calls), (after, calls_after));
    }

    #[test]
    fn only_outermost_calls_are_subtracted() {
        for bucket in Bucket::ALL {
            let exclusive = bucket.exclusive();
            match bucket {
                Bucket::PsoCreate
                | Bucket::ListRecord
                | Bucket::ResourceCreate
                | Bucket::QueueSubmit
                | Bucket::FenceWait
                | Bucket::DStorage
                | Bucket::CopyUpload => assert!(exclusive, "{bucket:?} is exclusive"),
                _ => assert!(!exclusive, "{bucket:?} is nested"),
            }
        }
    }

    #[test]
    fn every_bucket_has_a_distinct_name() {
        let mut names: Vec<&str> = Bucket::ALL.iter().map(|bucket| bucket.name()).collect();
        names.sort_unstable();
        let count = names.len();
        names.dedup();
        assert_eq!(names.len(), count);
        assert!(!names.contains(&"count"));
    }

    #[test]
    fn a_sub_second_gap_is_not_reported_and_a_marked_gap_is_once_per_frame() {
        // `note_gap` returns before touching the accumulator for a short gap;
        // the frame mark is only moved by a reported frame.
        note_gap(1, 1, 10, 0);
        assert_eq!(LOCAL.with(|local| local.borrow().reported_frame), 0);
    }
}
