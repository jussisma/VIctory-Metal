//! Monotonic host-side buckets for one pipeline-registration request (Cycle 48).
//!
//! Boot #127 measured 9,614 pipeline requests taking 144.9 s on the host while
//! `MTLCreatePipelineState` accounted for only 11.5 s. The remainder was
//! unattributed, so this module adds one accumulator per step of the request
//! path and prints a single summary when the daemon flushes its archive:
//!
//! ```text
//! victory-metal-host: pipeline_timing count=9614 buckets=[request=144867/356/9614; ...]
//! ```
//!
//! Each bucket reports total milliseconds, the slowest single call and the call
//! count. Nothing is logged per call: the atomics are relaxed and the summary is
//! emitted once, so a boot log keeps its shape. This is measurement only; it
//! never changes what the host does with a pipeline.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// One step of the registration path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bucket {
    /// The whole kind 4 request, from payload receipt to the reply bytes.
    Request,
    /// Reading the stage/root-signature/metallib files from the share dir.
    Read,
    /// Host-side DXIL translation through the persistent converter pool.
    Translate,
    /// Building the content key for a translation job (DXIL + stage + entry).
    TranslateKey,
    /// Reading a translation from the in-process disk cache (metallib + sidecar).
    TranslateCache,
    /// Sending one job to a converter worker and reading its reply.
    TranslateWorker,
    /// `-[MTLDevice newLibraryWithData:error:]` for one stage.
    Library,
    /// `-[MTLLibrary newFunctionWithName:]` plus its type check.
    Function,
    /// Archive lookup probe attachment (`setBinaryArchives:` + miss probe).
    ArchiveCheck,
    /// Archive snapshot copy and add at shutdown.
    ArchiveRecord,
    /// Waiting for the per-key compile shard mutex.
    ShardWait,
    /// Waiting for the device state mutex.
    StateLock,
    /// `MTLCreatePipelineState...` inside the persistent binary archive.
    Pso,
    /// Waiting for the serialized Metal compiler mutex.
    CompileWait,
    /// Writing the kind 129 reply.
    Reply,
    /// Cycle 59: the executor registration of one translated pipeline (shard
    /// wait, state lock, library, function and PSO creation together), so the
    /// tail of a request is measured instead of folded into `translate`.
    Register,
    /// Cycle 73: the registry work performed while the device state lock is
    /// held (content-key lookup, canonical reuse and entry insert). Before this
    /// bucket existed the state-lock wait was measured but the work that
    /// extends the hold was not, so a slow bind could not say whether it waited
    /// or held. Counts nested calls too; it is attribution, not a total.
    Registry,
    /// Cycle 73B: how long one pipeline registration actually held the device
    /// state lock (lookup plus inserts). The `state_lock` bucket only measures
    /// a *waiter*, so without this term a boot cannot say whether the bind or
    /// the frame that ran while it waited was the holder.
    RegisterHold,
    /// Cycle 73B: how long one v3 submission held the device state lock, from
    /// acquisition to release. This is the term a registration waits behind.
    SubmitHold,
    /// Cycle 73B: the nested part of a submission hold spent adding live
    /// buffers/textures to the persistent residency set. Before this bucket the
    /// residency walk was invisible inside `submit_hold`.
    Residency,
    /// Cycle 73B: the nested part of a submission hold spent encoding Metal
    /// command buffers.
    Encode,
    /// Cycle 73B: the nested part of a submission hold spent waiting for an
    /// in-flight slot to free (GPU backpressure) before commit.
    Backpressure,
    /// Cycle 78: the post-lock commit/backpressure wait of one v3 submission,
    /// from the released state lock through `commit` (and, for a traced
    /// submission, its own `waitUntilCompleted`). Before C78 this time was
    /// folded into `submit_hold` because the commit ran under the state lock.
    CommitWait,
}

const BUCKETS: usize = 23;

/// Number of buckets in a per-request breakdown (`[u64; BUCKET_COUNT]`).
pub const BUCKET_COUNT: usize = BUCKETS;

/// Stable bucket name for a breakdown index.
pub fn bucket_name(index: usize) -> &'static str {
    NAMES.get(index).copied().unwrap_or("unknown")
}

const NAMES: [&str; BUCKETS] = [
    "request",
    "read",
    "translate",
    "translate_key",
    "translate_cache",
    "translate_worker",
    "library",
    "function",
    "archive_check",
    "archive_record",
    "shard_wait",
    "state_lock",
    "pso",
    "compile_wait",
    "reply",
    "register",
    "registry",
    "register_hold",
    "submit_hold",
    "residency",
    "encode",
    "backpressure",
    "commit_wait",
];

static TOTAL_US: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static MAX_US: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];
static COUNT: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];

fn index(bucket: Bucket) -> usize {
    bucket as usize
}

thread_local! {
    /// Per-request bucket totals while one pipeline request is being served on
    /// this thread. `None` outside a request, so ordinary scopes only feed the
    /// process-wide counters.
    static TRACE: RefCell<Option<[u64; BUCKETS]>> = const { RefCell::new(None) };
}

/// Adds one observation to `bucket`.
pub fn record(bucket: Bucket, elapsed: Duration) {
    let index = index(bucket);
    let us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
    TOTAL_US[index].fetch_add(us, Ordering::Relaxed);
    MAX_US[index].fetch_max(us, Ordering::Relaxed);
    COUNT[index].fetch_add(1, Ordering::Relaxed);
    TRACE.with(|trace| {
        if let Some(totals) = trace.borrow_mut().as_mut() {
            totals[index] = totals[index].saturating_add(us);
        }
    });
}

/// Starts a per-request breakdown on this thread.
pub struct RequestTrace;

/// Begins collecting bucket totals for one pipeline request.
pub fn begin_request() -> RequestTrace {
    TRACE.with(|trace| *trace.borrow_mut() = Some([0; BUCKETS]));
    RequestTrace
}

impl RequestTrace {
    /// Ends the collection and returns the per-bucket totals in microseconds.
    pub fn finish(self) -> [u64; BUCKETS] {
        TRACE.with(|trace| trace.borrow_mut().take().unwrap_or([0; BUCKETS]))
    }
}

#[derive(Clone, Copy)]
struct SlowestRequest {
    elapsed_us: u64,
    sequence: u64,
    inflight: u64,
    buckets: [u64; BUCKETS],
}

static SLOWEST: Mutex<Option<SlowestRequest>> = Mutex::new(None);

/// Records one completed pipeline request for the slowest-bind attribution.
///
/// `sequence` is the request's arrival ordinal on this host and `inflight` is
/// how many other requests were already being served when it entered, so the
/// line carries the host-side queue position, not only the handler time.
pub fn note_request(elapsed: Duration, sequence: u64, inflight: u64, buckets: [u64; BUCKETS]) {
    let elapsed_us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
    let mut guard = SLOWEST.lock().unwrap_or_else(|poison| poison.into_inner());
    if guard
        .as_ref()
        .is_none_or(|slowest| elapsed_us > slowest.elapsed_us)
    {
        *guard = Some(SlowestRequest {
            elapsed_us,
            sequence,
            inflight,
            buckets,
        });
    }
}

/// Attributes the slowest host pipeline request of the boot.
///
/// The line names every bucket the requirement asks for and the single largest
/// waiting term. `pso` is only dominant when it actually is; otherwise the
/// line says which term beat it and by how many milliseconds.
pub fn slowest_report() -> Option<String> {
    let slowest = (*SLOWEST.lock().unwrap_or_else(|poison| poison.into_inner()))?;
    let ms = |index: usize| slowest.buckets[index] / 1_000;
    // `request` is the enclosing total and always dominates, so the dominant
    // *waiting* term excludes it and the nested bookkeeping buckets.
    let waiting = [
        Bucket::ShardWait,
        Bucket::StateLock,
        Bucket::Registry,
        Bucket::Translate,
        Bucket::CompileWait,
        Bucket::Pso,
        Bucket::Reply,
    ];
    let (dominant, dominant_us) = waiting
        .iter()
        .map(|bucket| (bucket_name(index(*bucket)), slowest.buckets[index(*bucket)]))
        .max_by_key(|(_, us)| *us)
        .unwrap_or(("none", 0));
    Some(format!(
        "pipeline_slowest_bind sequence={} inflight_at_enter={} total_ms={} \
         request_ms={} shard_wait_ms={} state_lock_ms={} registry_ms={} translate_ms={} \
         compile_wait_ms={} pso_ms={} reply_ms={} dominant={dominant} dominant_ms={}",
        slowest.sequence,
        slowest.inflight,
        slowest.elapsed_us / 1_000,
        slowest.elapsed_us / 1_000,
        ms(index(Bucket::ShardWait)),
        ms(index(Bucket::StateLock)),
        ms(index(Bucket::Registry)),
        ms(index(Bucket::Translate)),
        ms(index(Bucket::CompileWait)),
        ms(index(Bucket::Pso)),
        ms(index(Bucket::Reply)),
        dominant_us / 1_000,
    ))
}

/// Times a scope and records it against `bucket` when dropped.
pub struct Scope {
    bucket: Bucket,
    start: Instant,
}

impl Scope {
    /// Starts timing `bucket`.
    pub fn new(bucket: Bucket) -> Self {
        Self {
            bucket,
            start: Instant::now(),
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        record(self.bucket, self.start.elapsed());
    }
}

/// At most this many per-boot `pipeline_hold_slow` lines are emitted.
const MAX_SLOW_HOLD_LINES: u64 = 6;

static SLOW_HOLD_LINES: AtomicU64 = AtomicU64::new(0);
static HOLD_ATTRIBUTED: AtomicBool = AtomicBool::new(false);

/// Emits a bounded one-shot attribution of the accumulated lock hold.
///
/// A boot that never reaches the archive flush never prints `pipeline_timing`,
/// so a stalled load had no in-boot answer to "who holds the state lock". This
/// line is printed once, after two seconds of accumulated submission hold, and
/// names the totals and the residency share. It carries numbers only.
fn maybe_attribute_hold() {
    if HOLD_ATTRIBUTED.load(Ordering::Relaxed) {
        return;
    }
    let slot = |bucket: Bucket| index(bucket);
    let total = |bucket: Bucket| TOTAL_US[slot(bucket)].load(Ordering::Relaxed) / 1_000;
    let submit = total(Bucket::SubmitHold);
    if submit < 2_000 {
        return;
    }
    if HOLD_ATTRIBUTED
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let residency = total(Bucket::Residency);
    let share = if submit == 0 {
        0
    } else {
        residency.saturating_mul(100) / submit
    };
    eprintln!(
        "victory-metal-host: pipeline_hold_attribution submit_hold_ms={submit} \
         submit_hold_max_ms={} register_hold_ms={} register_hold_max_ms={} \
         residency_ms={residency} residency_max_ms={} encode_ms={} \
         backpressure_ms={} residency_share_pct={share}",
        MAX_US[slot(Bucket::SubmitHold)].load(Ordering::Relaxed) / 1_000,
        total(Bucket::RegisterHold),
        MAX_US[slot(Bucket::RegisterHold)].load(Ordering::Relaxed) / 1_000,
        MAX_US[slot(Bucket::Residency)].load(Ordering::Relaxed) / 1_000,
        total(Bucket::Encode),
        total(Bucket::Backpressure),
    );
}

/// Records one observed state-lock hold and names it once when it is long.
fn note_hold(bucket: Bucket, elapsed: Duration) {
    record(bucket, elapsed);
    if elapsed < Duration::from_millis(75) {
        return;
    }
    if SLOW_HOLD_LINES.fetch_add(1, Ordering::Relaxed) >= MAX_SLOW_HOLD_LINES {
        return;
    }
    eprintln!(
        "victory-metal-host: pipeline_hold_slow kind={} ms={}",
        bucket_name(index(bucket)),
        elapsed.as_millis(),
    );
}

/// Times how long the caller holds the device state lock.
///
/// Declare it *before* the guard so the guard is released first; the
/// measurement then ends after the lock is free and the line cannot report a
/// hold that has already been dropped.
pub struct LockHold {
    bucket: Bucket,
    start: Instant,
}

impl LockHold {
    /// Starts timing a state-lock hold for `bucket` (`SubmitHold` or
    /// `RegisterHold`).
    pub fn new(bucket: Bucket) -> Self {
        Self {
            bucket,
            start: Instant::now(),
        }
    }
}

impl Drop for LockHold {
    fn drop(&mut self) {
        note_hold(self.bucket, self.start.elapsed());
        maybe_attribute_hold();
    }
}

/// Records one residency sync performed while the state lock is held.
///
/// `buffers`, `textures` and `allocations` are counts, never handles or names.
pub fn note_residency_hold(elapsed: Duration, buffers: usize, textures: usize, allocations: usize) {
    record(Bucket::Residency, elapsed);
    if elapsed < Duration::from_millis(75) {
        return;
    }
    if SLOW_HOLD_LINES.fetch_add(1, Ordering::Relaxed) >= MAX_SLOW_HOLD_LINES {
        return;
    }
    eprintln!(
        "victory-metal-host: pipeline_hold_slow kind=residency ms={} buffers={buffers} \
         textures={textures} allocations={allocations}",
        elapsed.as_millis(),
    );
}

/// The one-line summary the daemon prints at shutdown.
pub fn report() -> String {
    let mut out = String::from("pipeline_timing");
    out.push_str(&format!(
        " count={}",
        COUNT[index(Bucket::Request)].load(Ordering::Relaxed)
    ));
    out.push_str(" buckets=[");
    for (slot, name) in NAMES.iter().enumerate() {
        if slot > 0 {
            out.push_str("; ");
        }
        out.push_str(&format!(
            "{name}={}/{}/{}",
            TOTAL_US[slot].load(Ordering::Relaxed) / 1_000,
            MAX_US[slot].load(Ordering::Relaxed) / 1_000,
            COUNT[slot].load(Ordering::Relaxed),
        ));
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Clears the process-wide slowest-request slot, which the whole crate
    /// shares, so one test's request cannot hide another's.
    fn clear_slowest() {
        *SLOWEST.lock().unwrap_or_else(|poison| poison.into_inner()) = None;
    }

    #[test]
    fn records_total_max_and_count() {
        record(Bucket::Library, Duration::from_micros(1_500));
        record(Bucket::Library, Duration::from_micros(500));
        let slot = index(Bucket::Library);
        assert_eq!(NAMES[slot], "library");
        assert!(TOTAL_US[slot].load(Ordering::Relaxed) >= 2_000);
        assert!(MAX_US[slot].load(Ordering::Relaxed) >= 1_500);
        assert!(COUNT[slot].load(Ordering::Relaxed) >= 2);
        assert!(report().contains("pipeline_timing"));
        assert!(report().contains("library="));
    }

    #[test]
    fn the_slowest_request_names_its_dominant_waiting_bucket() {
        clear_slowest();
        let trace = begin_request();
        record(Bucket::ShardWait, Duration::from_millis(900));
        record(Bucket::Pso, Duration::from_millis(40));
        record(Bucket::Reply, Duration::from_millis(1));
        let buckets = trace.finish();
        note_request(Duration::from_millis(1_000), 7, 3, buckets);
        let line = slowest_report().expect("one slowest request");
        assert!(line.contains("inflight_at_enter=3"), "{line}");
        assert!(line.contains("shard_wait_ms=900"), "{line}");
        assert!(line.contains("pso_ms=40"), "{line}");
        assert!(
            line.contains("dominant=shard_wait"),
            "the dominant term must be named, not assumed to be pso: {line}"
        );
    }

    #[test]
    fn registration_has_its_own_bucket_after_reply() {
        // Cycle 59: `register` is appended after `reply`, so every earlier
        // index (and the log line's field order) is unchanged. Cycle 73
        // appends `registry` after it for the state-lock hold attribution.
        // Cycle 73B appends the state-lock hold terms after `registry`, again
        // leaving every earlier index unchanged. Cycle 78 appends `commit_wait`.
        assert_eq!(BUCKET_COUNT, 23);
        assert_eq!(bucket_name(index(Bucket::Reply)), "reply");
        assert_eq!(bucket_name(index(Bucket::Register)), "register");
        assert_eq!(bucket_name(index(Bucket::Registry)), "registry");
        assert_eq!(index(Bucket::Register), BUCKET_COUNT - 8);
        assert_eq!(index(Bucket::Registry), BUCKET_COUNT - 7);
        assert_eq!(bucket_name(index(Bucket::CommitWait)), "commit_wait");
        assert_eq!(bucket_name(index(Bucket::RegisterHold)), "register_hold");
        assert_eq!(bucket_name(index(Bucket::SubmitHold)), "submit_hold");
        assert_eq!(bucket_name(index(Bucket::Residency)), "residency");
        assert_eq!(bucket_name(index(Bucket::Encode)), "encode");
        assert_eq!(bucket_name(index(Bucket::Backpressure)), "backpressure");
        record(Bucket::Register, Duration::from_micros(250));
        record(Bucket::Registry, Duration::from_micros(120));
        assert!(report().contains("; register="), "{}", report());
        assert!(report().contains("; registry="), "{}", report());
    }

    #[test]
    fn the_state_lock_hold_terms_are_separately_reported() {
        // Cycle 73B: a submission hold and the residency work nested inside it
        // must be distinguishable in the one-line summary.
        record(Bucket::SubmitHold, Duration::from_millis(400));
        record(Bucket::Residency, Duration::from_millis(350));
        record(Bucket::Encode, Duration::from_millis(40));
        record(Bucket::Backpressure, Duration::from_millis(10));
        record(Bucket::RegisterHold, Duration::from_millis(2));
        let line = report();
        assert!(line.contains("; submit_hold="), "{line}");
        assert!(line.contains("; residency="), "{line}");
        assert!(line.contains("; encode="), "{line}");
        assert!(line.contains("; backpressure="), "{line}");
        assert!(line.contains("; register_hold="), "{line}");
    }

    #[test]
    fn the_slowest_request_can_name_the_registry_hold() {
        // Cycle 73: the registry work that extends the state-lock hold is a
        // named term, so a bind that held the lock says so instead of only
        // reporting the wait.
        clear_slowest();
        let trace = begin_request();
        record(Bucket::StateLock, Duration::from_millis(4));
        record(Bucket::Registry, Duration::from_millis(180));
        let buckets = trace.finish();
        note_request(Duration::from_millis(200), 9, 1, buckets);
        let line = slowest_report().expect("one slowest request");
        assert!(line.contains("registry_ms=180"), "{line}");
        assert!(
            line.contains("dominant=registry"),
            "the registry hold must be named when it is the largest term: {line}"
        );
    }
}
