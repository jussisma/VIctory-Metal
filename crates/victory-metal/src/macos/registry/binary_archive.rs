//! Selective persistent Metal pipeline binaries for the native host.
//!
//! The sidecar binds the index to the archive's content and excludes legacy
//! unindexed files. Only indexed descriptors get a strict lookup. Recording
//! is opt-in via `VICTORY_METAL_BINARY_ARCHIVE_RECORD=1`; setting the archive
//! path to `none` disables reads and writes.
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::objc::{self, AutoreleasePool, Id, ObjcObject, Sel};

static ARCHIVE: OnceLock<Option<BinaryArchive>> = OnceLock::new();

pub(super) fn initialize(device: Id) {
    ARCHIVE.get_or_init(|| {
        let path = match std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE") {
            Some(value) if value == "none" => return None,
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => PathBuf::from(std::env::var_os("HOME")?)
                .join("Library/Caches/victory-macos/cache/metal-pso-archive-v2.metallib"),
        };
        BinaryArchive::open(device, path)
    });
}

pub(super) fn flush() {
    if let Some(Some(archive)) = ARCHIVE.get() {
        let _pool = AutoreleasePool::new();
        archive.flush();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Compute,
    Render,
    Mesh,
}

impl Kind {
    fn create(self) -> &'static CStr {
        match self {
            Self::Compute => c"newComputePipelineStateWithDescriptor:options:reflection:error:",
            Self::Render => c"newRenderPipelineStateWithDescriptor:options:reflection:error:",
            Self::Mesh => c"newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
        }
    }

    fn add(self) -> &'static CStr {
        match self {
            Self::Compute => c"addComputePipelineFunctionsWithDescriptor:error:",
            Self::Render => c"addRenderPipelineFunctionsWithDescriptor:error:",
            Self::Mesh => c"addMeshRenderPipelineFunctionsWithDescriptor:error:",
        }
    }
}

/// Whether Metal's archiver can take this descriptor.
///
/// A render pipeline without a fragment stage compiles and runs, but the
/// archiver refuses to write an archive that contains one: "expecting
/// 'fragment' stage in pipeline no. N", and one such entry fails the whole
/// save (Boot #117). Those pipelines stay out of the archive and are compiled
/// normally; the depth-only passes are few and cheap.
fn archivable(kind: Kind, descriptor: Id) -> bool {
    if kind == Kind::Compute {
        return true;
    }
    let fragment = objc::sel(c"fragmentFunction");
    if !unsafe { objc::msg_send_responds_to(descriptor, fragment) } {
        return false;
    }
    !unsafe { objc::msg_send_id_0(descriptor, fragment) }.is_null()
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Key([u8; 33]);

impl Key {
    pub(super) fn new(digest: [u8; 32], variant: u8) -> Self {
        let mut bytes = [variant; 33];
        bytes[..32].copy_from_slice(&digest);
        Self(bytes)
    }
}

/// Why a creation never reached Metal.
///
/// A refusal here is a named host outcome, not a silent success: the caller
/// turns it into a per-pipeline refusal naming the stage and the wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompileRefusal {
    /// The bounded wait for the one compile slot expired.
    NotAdmitted {
        /// How long the admission point was prepared to wait.
        waited_ms: u64,
    },
}

pub(super) fn compile(
    device: Id,
    descriptor: Id,
    kind: Kind,
    key: Key,
    error: &mut Id,
) -> Result<Id, CompileRefusal> {
    if let Some(delay) = test_compile_delay() {
        run_test_compile_delay(delay);
    }
    if let Some(Some(archive)) = ARCHIVE.get() {
        return archive.compile(device, descriptor, kind, key, error);
    }
    create_pipeline(device, descriptor, kind, 0, error, None)
}

/// Test-only compile delay, armed only when the environment names it.
///
/// C78 uses it to make a pipeline creation deterministically long so a GPU test
/// can prove a submission or registration never waits on the device state lock
/// for a compile. Production never sets the variable, so the hook is inert.
fn test_compile_delay() -> Option<std::time::Duration> {
    std::env::var("VICTORY_METAL_TEST_COMPILE_DELAY_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
        .map(std::time::Duration::from_millis)
}

static TEST_COMPILE_ENTERED: AtomicUsize = AtomicUsize::new(0);
static TEST_COMPILE_ACTIVE: AtomicUsize = AtomicUsize::new(0);

fn run_test_compile_delay(delay: std::time::Duration) {
    TEST_COMPILE_ENTERED.fetch_add(1, Ordering::Relaxed);
    TEST_COMPILE_ACTIVE.fetch_add(1, Ordering::Relaxed);
    std::thread::sleep(delay);
    TEST_COMPILE_ACTIVE.fetch_sub(1, Ordering::Relaxed);
}

/// `(entered, active)` observations of the C78 test-only compile delay.
///
/// `entered` counts every creation that took the delay, `active` how many are
/// inside it right now. Both are zero unless `VICTORY_METAL_TEST_COMPILE_DELAY_MS`
/// was set before the first compile.
pub fn compile_test_hook_stats() -> (usize, usize) {
    (
        TEST_COMPILE_ENTERED.load(Ordering::Relaxed),
        TEST_COMPILE_ACTIVE.load(Ordering::Relaxed),
    )
}

// The SDK's MTLPipelineOptionFailOnBinaryArchiveMiss lets a successful
// archive lookup avoid updating and reserializing the writer on every boot.
const FAIL_ON_ARCHIVE_MISS: usize = 1 << 2;

/// The Metal compiler entry point, one creation at a time, first binds first.
///
/// Boot #116 measured the same pipeline set with five independent guest
/// sockets: per-call pipeline creation went from a 2.0 s boot total to 86 calls
/// over 50 ms and an 86.0 s total, which is no better than the serialized
/// boot, so creations stay serialized here.
///
/// Cycle 52: with six prewarm workers a plain mutex made first binds queue
/// behind speculative compilations. Boot #158 spent 39.1 s inside Metal and
/// 124.7 s waiting for this entry point (2.09 s at worst), in the frames where
/// one guest thread binds pipelines serially. A speculative creation (a
/// prewarm registration, `CompilePriority`) now waits while any first bind is
/// waiting, so a bind waits for at most the one creation already running.
///
/// Cycle 54b: the gate is the **whole** compile, not only
/// `newRenderPipelineState…`. The daemon's mesh registration died inside
/// Apple's compiler (`MTLCompilerFSCache::getElementImpl`) while nine request
/// threads were creating pipelines; loading a stage's `MTLLibrary`, resolving
/// its function and building the descriptor are compiler work too, so a caller
/// takes one [`CompileSession`] before any of it and holds it until the state
/// exists. Entry is reentrant for the holding thread, so the inner
/// `create_pipeline` call cannot deadlock on its own outer session.
///
/// The wait is bounded: a thread that cannot be admitted inside
/// [`gate_timeout_ms`] gets [`CompileRefusal::NotAdmitted`], which the registry
/// turns into a named refusal for that pipeline instead of blocking a guest
/// socket forever. Concurrent holders, peak holders and violations are counted
/// so a stress test can prove the invariant instead of asserting it by reading.
///
/// Cycle 56: boot #179 spent one 30.26 s frame inside the world-load
/// registration burst — 2,645 pipelines at 11.4 ms each, all serialized here —
/// and the title's own fatal-error path ran at the end of that stall. The gate
/// now admits [`DEFAULT_CONCURRENT_COMPILE_SESSIONS`] sessions at once (a named,
/// bounded cap, `VICTORY_METAL_COMPILE_SESSIONS`, 1..=4), so the admission wall
/// time halves while every stage load and function lookup stays inside a
/// session. `peak_active` is the measured concurrency, `cap` the bound it must
/// not exceed, and `violations` counts every observation of a breach; the
/// zero-outside-session invariant is unchanged and still reported.
struct CompileGate {
    state: std::sync::Mutex<GateState>,
    ready: std::sync::Condvar,
}

struct GateState {
    /// Sessions inside the gate right now (outermost entries only).
    active: usize,
    /// The named bound on `active`; `0` until the first admission reads the
    /// configured cap (the static gate cannot read the environment in a const).
    cap: usize,
    urgent_waiting: usize,
}

impl Default for GateState {
    fn default() -> Self {
        // A test-made gate uses the same configured cap as the process gate.
        Self {
            active: 0,
            cap: compile_session_cap(),
            urgent_waiting: 0,
        }
    }
}

static COMPILE_GATE: CompileGate = CompileGate {
    state: std::sync::Mutex::new(GateState {
        active: 0,
        cap: 0,
        urgent_waiting: 0,
    }),
    ready: std::sync::Condvar::new(),
};

static GATE_URGENT: AtomicUsize = AtomicUsize::new(0);
static GATE_SPECULATIVE: AtomicUsize = AtomicUsize::new(0);
static GATE_YIELDS: AtomicUsize = AtomicUsize::new(0);
static GATE_WAITS: AtomicUsize = AtomicUsize::new(0);
static GATE_WAIT_MAX_US: AtomicUsize = AtomicUsize::new(0);
static GATE_WAIT_TOTAL_US: AtomicUsize = AtomicUsize::new(0);
static GATE_TIMEOUTS: AtomicUsize = AtomicUsize::new(0);
static GATE_NESTED: AtomicUsize = AtomicUsize::new(0);
static GATE_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static GATE_PEAK_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static GATE_VIOLATIONS: AtomicUsize = AtomicUsize::new(0);
static GATE_LIBRARIES_OUTSIDE: AtomicUsize = AtomicUsize::new(0);
static GATE_FUNCTIONS_OUTSIDE: AtomicUsize = AtomicUsize::new(0);

/// How long one thread may wait for a compile slot before it is refused.
///
/// A single mesh creation was measured at 207-788 ms, so the default leaves
/// room for a queue of a few hundred creations and still bounds a wedged
/// compiler to two minutes rather than forever.
const DEFAULT_GATE_TIMEOUT_MS: u64 = 120_000;

/// The bounded admission wait, in milliseconds.
///
/// `VICTORY_METAL_COMPILE_GATE_TIMEOUT_MS` overrides it for a measurement; a
/// value of `0` is treated as the default rather than an instant refusal.
pub fn gate_timeout_ms() -> u64 {
    std::env::var("VICTORY_METAL_COMPILE_GATE_TIMEOUT_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_GATE_TIMEOUT_MS)
}

/// The named default for how many compile sessions may be inside the gate at
/// once, before the machine's own parallelism is consulted.
///
/// One was ADR-217's answer to a nine-thread compiler crash. Cycle 56 measured
/// what the remaining serialization costs the title: with one session the
/// world-load burst spent 30.26 s of wall time inside the admission (boot
/// #179); with two the longest single pipeline first bind was still 3,923 ms
/// (boot #180) and the title's own fatal path ran; with four the gate's total
/// wait fell to 223-248 ms, `peak_active` was 4 with `violations=0`, and one of
/// two identical-binary boots showed no slow first bind at all and presented
/// 6,411 frames (boots #181/#182). Four is the floor of the derived default.
///
/// Cycle 79 (ADR-C79-2) supplied the contention evidence ADR-225's amendment
/// asked for: `c78-armed1` waited 215.5 s in this gate at `cap=4` (max single
/// wait 1.75 s), and a cold-compile probe on the Apple M4 Max (16 CPU cores,
/// unique kernels, no shader-cache hit) measured 5.5 pipelines/s serially,
/// 17.5/s at four sessions, 30.7/s at eight, 38.1/s at twelve and 38.6/s at
/// sixteen — the curve is flat past twelve while per-compile latency keeps
/// rising (226 → 297 → 379 ms). ADR-217's crash was ungated *library loads*
/// from nine threads; every load and lookup is still inside a session here
/// (`libraries_outside_session = 0` is reported and asserted).
pub const DEFAULT_CONCURRENT_COMPILE_SESSIONS: usize = 4;

/// The derived default never exceeds this: twelve is where the measured M4 Max
/// compile throughput stops growing.
pub const DERIVED_COMPILE_SESSIONS_CEILING: usize = 12;

/// The hard ceiling [`compile_session_cap`] clamps any configuration to.
pub const MAX_CONCURRENT_COMPILE_SESSIONS: usize = 16;

/// The environment variable that overrides the compile-session cap.
pub const COMPILE_SESSIONS_ENV: &str = "VICTORY_METAL_COMPILE_SESSIONS";

/// The default cap for a machine with `parallelism` hardware threads: four
/// threads stay free for the render, submit and present threads, inside
/// `DEFAULT_CONCURRENT_COMPILE_SESSIONS ..= DERIVED_COMPILE_SESSIONS_CEILING`.
pub const fn derived_compile_session_cap(parallelism: usize) -> usize {
    let free = parallelism.saturating_sub(4);
    if free < DEFAULT_CONCURRENT_COMPILE_SESSIONS {
        DEFAULT_CONCURRENT_COMPILE_SESSIONS
    } else if free > DERIVED_COMPILE_SESSIONS_CEILING {
        DERIVED_COMPILE_SESSIONS_CEILING
    } else {
        free
    }
}

/// The bounded number of compile sessions admitted at once.
///
/// Read once per process. A value outside `1..=MAX_CONCURRENT_COMPILE_SESSIONS`
/// is clamped rather than refused, so a typo can neither disable the gate nor
/// remove its bound. With no override the cap is derived from
/// `available_parallelism` ([`derived_compile_session_cap`]).
pub(crate) fn compile_session_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var(COMPILE_SESSIONS_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map(|value| value.clamp(1, MAX_CONCURRENT_COMPILE_SESSIONS))
            .unwrap_or_else(|| {
                derived_compile_session_cap(
                    std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
                )
            })
    })
}

thread_local! {
    static SPECULATIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Nonzero while this thread holds a compile session. Makes entry
    /// reentrant so a nested creation does not deadlock on its own session.
    static GATE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Marks the current thread's pipeline creations as speculative (a guest
/// prewarm registration) until dropped.
pub struct CompilePriority(bool);

impl CompilePriority {
    /// Enters the priority `speculative` names for this thread.
    pub fn enter(speculative: bool) -> Self {
        Self(SPECULATIVE.with(|cell| cell.replace(speculative)))
    }
}

impl Drop for CompilePriority {
    fn drop(&mut self) {
        SPECULATIVE.with(|cell| cell.set(self.0));
    }
}

/// `(urgent, speculative, yields)`: creations admitted on each path and the
/// times a speculative creation waited for a first bind.
pub fn compile_gate_stats() -> (usize, usize, usize) {
    (
        GATE_URGENT.load(Ordering::Relaxed),
        GATE_SPECULATIVE.load(Ordering::Relaxed),
        GATE_YIELDS.load(Ordering::Relaxed),
    )
}

/// The compile gate's counters, the evidence a concurrency proof reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileGateReport {
    /// Creations admitted on the first-bind path.
    pub urgent: usize,
    /// Creations admitted on the speculative (prewarm) path.
    pub speculative: usize,
    /// Speculative creations that yielded to a waiting first bind.
    pub yields: usize,
    /// Outermost admissions, i.e. whole compile sessions, not nested entries.
    pub sessions: usize,
    /// Reentrant entries that reused the thread's own session.
    pub nested: usize,
    /// Longest single wait for admission, in microseconds.
    pub max_wait_us: usize,
    /// Total time every admission spent waiting, in microseconds.
    pub waited_us: usize,
    /// Bounded waits that expired and were refused by name.
    pub timeouts: usize,
    /// Most sessions that were inside the gate at once. Must be `<= cap`.
    pub peak_active: usize,
    /// The named bound on `peak_active` (`1..=MAX_CONCURRENT_COMPILE_SESSIONS`).
    pub cap: usize,
    /// Times the invariant "no more than `cap` sessions at a time" was
    /// observed broken.
    pub violations: usize,
    /// `MTLLibrary` loads performed with no compile session held. Must be `0`:
    /// loading a stage library is compiler work and belongs inside the gate.
    pub libraries_outside_session: usize,
    /// `newFunctionWithName:` lookups performed with no compile session held.
    pub functions_outside_session: usize,
}

/// Notes a stage library load, counting the ones made outside a session.
pub(crate) fn note_library_load() {
    if GATE_DEPTH.with(std::cell::Cell::get) == 0 {
        GATE_LIBRARIES_OUTSIDE.fetch_add(1, Ordering::Relaxed);
    }
}

/// Notes a function lookup, counting the ones made outside a session.
pub(crate) fn note_function_lookup() {
    if GATE_DEPTH.with(std::cell::Cell::get) == 0 {
        GATE_FUNCTIONS_OUTSIDE.fetch_add(1, Ordering::Relaxed);
    }
}

/// Reads [`CompileGateReport`] without taking the gate.
pub fn compile_gate_report() -> CompileGateReport {
    CompileGateReport {
        urgent: GATE_URGENT.load(Ordering::Relaxed),
        speculative: GATE_SPECULATIVE.load(Ordering::Relaxed),
        yields: GATE_YIELDS.load(Ordering::Relaxed),
        sessions: GATE_WAITS.load(Ordering::Relaxed),
        nested: GATE_NESTED.load(Ordering::Relaxed),
        max_wait_us: GATE_WAIT_MAX_US.load(Ordering::Relaxed),
        waited_us: GATE_WAIT_TOTAL_US.load(Ordering::Relaxed),
        timeouts: GATE_TIMEOUTS.load(Ordering::Relaxed),
        peak_active: GATE_PEAK_ACTIVE.load(Ordering::Relaxed),
        cap: compile_session_cap(),
        violations: GATE_VIOLATIONS.load(Ordering::Relaxed),
        libraries_outside_session: GATE_LIBRARIES_OUTSIDE.load(Ordering::Relaxed),
        functions_outside_session: GATE_FUNCTIONS_OUTSIDE.load(Ordering::Relaxed),
    }
}

struct GatePass<'a> {
    gate: &'a CompileGate,
    nested: bool,
}

impl CompileGate {
    fn enter(&self, speculative: bool) -> Option<GatePass<'_>> {
        self.enter_within(
            speculative,
            std::time::Duration::from_millis(gate_timeout_ms()),
        )
    }

    fn enter_within(
        &self,
        speculative: bool,
        timeout: std::time::Duration,
    ) -> Option<GatePass<'_>> {
        if GATE_DEPTH.with(std::cell::Cell::get) > 0 {
            GATE_DEPTH.with(|depth| depth.set(depth.get() + 1));
            GATE_NESTED.fetch_add(1, Ordering::Relaxed);
            return Some(GatePass {
                gate: self,
                nested: true,
            });
        }
        let deadline = std::time::Instant::now() + timeout;
        let started = std::time::Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        // The static gate's state cannot read the environment in a const; the
        // first admission binds the configured cap (`0` means "not read yet").
        if state.cap == 0 {
            state.cap = compile_session_cap();
        }
        let cap = state.cap.max(1);
        // Register a first bind *before* the wait so a speculative waiter
        // already queued cannot take the next slot ahead of it (Cycle 52).
        if !speculative {
            state.urgent_waiting += 1;
        }
        let mut yielded = false;
        loop {
            // Both kinds wait for a free slot; only a speculative entry also
            // yields to a first bind that is already waiting (Cycle 52).
            let blocked = state.active >= cap || (speculative && state.urgent_waiting > 0);
            if !blocked {
                break;
            }
            yielded |= speculative && state.urgent_waiting > 0;
            let now = std::time::Instant::now();
            let Some(left) = deadline.checked_duration_since(now) else {
                if !speculative {
                    state.urgent_waiting = state.urgent_waiting.saturating_sub(1);
                }
                drop(state);
                GATE_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let waited = self
                .ready
                .wait_timeout(state, left)
                .unwrap_or_else(|p| p.into_inner());
            state = waited.0;
        }
        if speculative {
            if yielded {
                GATE_YIELDS.fetch_add(1, Ordering::Relaxed);
            }
            GATE_SPECULATIVE.fetch_add(1, Ordering::Relaxed);
        } else {
            state.urgent_waiting = state.urgent_waiting.saturating_sub(1);
            GATE_URGENT.fetch_add(1, Ordering::Relaxed);
        }
        state.active += 1;
        let wait_us: usize = started
            .elapsed()
            .as_micros()
            .try_into()
            .unwrap_or(usize::MAX);
        GATE_WAITS.fetch_add(1, Ordering::Relaxed);
        GATE_WAIT_MAX_US.fetch_max(wait_us, Ordering::Relaxed);
        GATE_WAIT_TOTAL_US.fetch_add(wait_us, Ordering::Relaxed);
        let active = GATE_ACTIVE.fetch_add(1, Ordering::Relaxed) + 1;
        GATE_PEAK_ACTIVE.fetch_max(active, Ordering::Relaxed);
        if active > cap {
            GATE_VIOLATIONS.fetch_add(1, Ordering::Relaxed);
        }
        GATE_DEPTH.with(|depth| depth.set(1));
        Some(GatePass {
            gate: self,
            nested: false,
        })
    }
}

impl Drop for GatePass<'_> {
    fn drop(&mut self) {
        if self.nested {
            GATE_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
            return;
        }
        GATE_DEPTH.with(|depth| depth.set(0));
        let mut state = self.gate.state.lock().unwrap_or_else(|p| p.into_inner());
        state.active = state.active.saturating_sub(1);
        GATE_ACTIVE.fetch_sub(1, Ordering::Relaxed);
        drop(state);
        self.gate.ready.notify_all();
    }
}

/// One admission to Metal's compiler: every library load, function lookup and
/// pipeline creation this thread performs until the session drops.
///
/// The registry takes exactly one of these per pipeline registration, before
/// it touches the metallib bytes, and `binary_archive::create_pipeline` joins
/// it instead of taking a second one. Up to
/// [`DEFAULT_CONCURRENT_COMPILE_SESSIONS`] sessions may be held at once (the
/// named cap); `peak_active` and `violations` in [`CompileGateReport`] measure
/// it.
pub struct CompileSession(#[allow(dead_code)] GatePass<'static>);

/// Takes a compile slot (one of up to [`compile_session_cap`]), or reports the
/// bounded wait expired.
///
/// `None` is a refusal for the caller to name; it is never a silent skip.
pub fn compile_session() -> Option<CompileSession> {
    COMPILE_GATE
        .enter(SPECULATIVE.with(std::cell::Cell::get))
        .map(CompileSession)
}

fn create_pipeline(
    device: Id,
    descriptor: Id,
    kind: Kind,
    options: usize,
    error: &mut Id,
    elapsed: Option<&mut std::time::Duration>,
) -> Result<Id, CompileRefusal> {
    let _serialized = {
        let _wait = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::CompileWait);
        match COMPILE_GATE.enter(SPECULATIVE.with(std::cell::Cell::get)) {
            Some(pass) => pass,
            // The outer session (when there is one) already holds the slot, so
            // this only fires for a caller that enters creation directly.
            None => {
                return Err(CompileRefusal::NotAdmitted {
                    waited_ms: gate_timeout_ms(),
                });
            }
        }
    };
    let _pso = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Pso);
    let started = elapsed.as_ref().map(|_| std::time::Instant::now());
    let result = unsafe {
        let send: unsafe extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
            std::mem::transmute(objc::msg_send_entry());
        send(
            device,
            objc::sel(kind.create()),
            descriptor,
            options,
            std::ptr::null_mut(),
            error,
        )
    };
    if let Some((elapsed, started)) = elapsed.zip(started) {
        *elapsed = started.elapsed();
    }
    Ok(result)
}

/// Host pipeline-creation time, so the shutdown line answers how much of a
/// stalled frame the Metal compiler owned (Cycle 46 timeline).
static COMPILE_COUNT: AtomicUsize = AtomicUsize::new(0);
static COMPILE_TOTAL_US: AtomicUsize = AtomicUsize::new(0);
static COMPILE_MAX_US: AtomicUsize = AtomicUsize::new(0);

fn note_compile_ms(elapsed: std::time::Duration, kind: Kind, archive: bool) {
    let us: usize = elapsed.as_micros().try_into().unwrap_or(usize::MAX);
    COMPILE_COUNT.fetch_add(1, Ordering::Relaxed);
    COMPILE_TOTAL_US.fetch_add(us, Ordering::Relaxed);
    COMPILE_MAX_US.fetch_max(us, Ordering::Relaxed);
    if us >= 50_000 {
        eprintln!(
            "victory-metal-host: binary_archive_compile kind={kind:?} ms={} archive={archive}",
            us / 1_000
        );
    }
}

fn file_url(path: &Path) -> Option<Id> {
    let path = objc::nsstring(path.to_str()?)?;
    let url = unsafe {
        objc::msg_send_id_1(
            objc::class(c"NSURL"),
            objc::sel(c"fileURLWithPath:"),
            path.as_raw(),
        )
    };
    (!url.is_null()).then_some(url)
}

fn open_archive(device: Id, path: Option<&Path>) -> Option<ObjcObject> {
    let selector = objc::sel(c"newBinaryArchiveWithDescriptor:error:");
    if !unsafe { objc::msg_send_responds_to(device, selector) } {
        return None;
    }
    let descriptor = ObjcObject::from_retained(unsafe {
        objc::msg_send_id_0(
            objc::class(c"MTLBinaryArchiveDescriptor"),
            objc::sel(c"new"),
        )
    })?;
    if let Some(path) = path {
        unsafe {
            objc::msg_send_void_1(descriptor.as_raw(), objc::sel(c"setUrl:"), file_url(path)?)
        };
    }
    let mut error = objc::empty_id();
    let archive = ObjcObject::from_retained(unsafe {
        objc::msg_send_id_err(device, selector, descriptor.as_raw(), &mut error)
    });
    if archive.is_none() {
        log_error("open", None, error);
    }
    archive
}

fn log_error(operation: &str, kind: Option<Kind>, error: Id) {
    if error.is_null() {
        eprintln!("victory-metal-host: binary_archive_{operation} kind={kind:?} NSError=nil");
        return;
    }
    unsafe {
        let domain = objc::msg_send_id_0(error, objc::sel(c"domain"));
        let domain = objc::msg_send_cstr_0(domain, objc::sel(c"UTF8String"));
        let domain = if domain.is_null() {
            std::borrow::Cow::Borrowed("unknown")
        } else {
            CStr::from_ptr(domain).to_string_lossy()
        };
        let code: unsafe extern "C" fn(Id, Sel) -> isize =
            std::mem::transmute(objc::msg_send_entry());
        let code = code(error, objc::sel(c"code"));
        let message = objc::nserror_message(error);
        eprintln!(
            "victory-metal-host: binary_archive_{operation} kind={kind:?} domain={domain} code={code} localizedDescription={message:?}"
        );
    }
}

#[link(name = "objc")]
unsafe extern "C" {
    /// `const char *object_getClassName(id obj)` from the Objective-C runtime.
    fn object_getClassName(object: Id) -> *const c_char;
}

/// Names the descriptor class Metal refused and keeps the rest of the save.
///
/// `add*PipelineFunctionsWithDescriptor:error:` is per-descriptor, so a refused
/// class (a descriptor shape Metal cannot pack) costs that one pipeline, not the
/// whole archive. The refusal is always logged with its class and `NSError`;
/// a serialization failure is reported separately by [`Recorder::save`] and is
/// never turned into a silent success.
fn log_add_failure(kind: Kind, descriptor: Id, error: Id) {
    let class = unsafe { object_getClassName(descriptor) };
    let class = if class.is_null() {
        std::borrow::Cow::Borrowed("unknown")
    } else {
        unsafe { CStr::from_ptr(class) }.to_string_lossy()
    };
    eprintln!(
        "victory-metal-host: binary_archive_add_refused kind={kind:?} descriptor_class={class} (skipping this descriptor)"
    );
    log_error("add_failure", Some(kind), error);
}

fn archive_call(archive: Id, selector: Sel, argument: Id, error: &mut Id) -> bool {
    unsafe {
        let send: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> bool =
            std::mem::transmute(objc::msg_send_entry());
        send(archive, selector, argument, error)
    }
}

const MAX_ENTRIES: usize = 1024;
const MAX_ARCHIVE_BYTES: u64 = 32 * 1024 * 1024 - 1;
const SLOW_COMPILE: std::time::Duration = std::time::Duration::from_millis(15);

/// The recording threshold: creations at least this slow are archived.
///
/// Defaults to [`SLOW_COMPILE`]. `VICTORY_METAL_BINARY_ARCHIVE_THRESHOLD_MS`
/// lowers it for a measurement that needs a populated archive (a stress run
/// that reopens the archive then exercises the strict-lookup path): `0`
/// records every creation, an unparsable value keeps the default.
fn slow_compile_threshold() -> std::time::Duration {
    std::env::var("VICTORY_METAL_BINARY_ARCHIVE_THRESHOLD_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(std::time::Duration::from_millis)
        .unwrap_or(SLOW_COMPILE)
}
const INDEX_MAGIC: &[u8] = b"VPSOIDX2";

fn index_path(path: &Path) -> PathBuf {
    path.with_extension("metallib.index")
}

fn archive_digest(path: &Path) -> std::io::Result<[u8; 32]> {
    let file = std::fs::File::open(path)?;
    if file.metadata()?.len() > MAX_ARCHIVE_BYTES {
        return Err(std::io::Error::other("archive exceeds the byte limit"));
    }
    let mut hasher = blake3::Hasher::new();
    let bytes = std::io::copy(&mut file.take(MAX_ARCHIVE_BYTES + 1), &mut hasher)?;
    if bytes == 0 || bytes > MAX_ARCHIVE_BYTES {
        return Err(std::io::Error::other("archive size outside limits"));
    }
    Ok(*hasher.finalize().as_bytes())
}

fn load_index(path: &Path) -> Option<HashSet<Key>> {
    let max_len = INDEX_MAGIC.len() + 32 + 33 * MAX_ENTRIES;
    let mut bytes = Vec::new();
    std::fs::File::open(index_path(path))
        .ok()?
        .take((max_len + 1) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > max_len {
        return None;
    }
    let (digest, keys) = bytes.strip_prefix(INDEX_MAGIC)?.split_at_checked(32)?;
    if keys.is_empty() || keys.len() % 33 != 0 || digest != archive_digest(path).ok()? {
        return None;
    }
    Some(
        keys.chunks_exact(33)
            .map(|key| Key(key.try_into().unwrap()))
            .collect(),
    )
}

struct BinaryArchive {
    device: ObjcObject,
    loaded: Option<ObjcObject>,
    index: HashSet<Key>,
    recorder: Option<Recorder>,
    /// Recording threshold in milliseconds (`u64::MAX` when recording is off).
    threshold_ms: u64,
    hits: [AtomicUsize; 3],
    misses: [AtomicUsize; 3],
    bypassed: AtomicUsize,
}

/// Whether the recorder is enabled. Recording stays opt-in.
///
/// Cycle 58 re-examined the default boot (`#190`): `binary_archive_loaded=false
/// record=false indexed=0`. The cause is this switch, not a missing feature:
/// there is no archive index at the default path and `record` defaults false.
/// It stays off by default for the two measured reasons recorded in
/// ADR-186/ADR-196: a loaded archive crashed the host during serialization
/// (Boot #120, exit 139), and consecutive indexed warm runs did not establish
/// an archive speedup. When the switch *is* set, only the bounded heavy class
/// is recorded — creations at or above `slow_compile_threshold()` (default
/// 15 ms), deduplicated by canonical key, capped at 1,024 entries and 32 MiB.
fn record_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

/// Whether an environment switch is set to anything other than `0`/empty.
fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| !value.is_empty() && value != "0")
}

impl BinaryArchive {
    fn open(device: Id, path: PathBuf) -> Option<Self> {
        Self::open_with(
            device,
            path,
            record_enabled(std::env::var_os("VICTORY_METAL_BINARY_ARCHIVE_RECORD").as_deref()),
            slow_compile_threshold(),
        )
    }

    fn open_with(
        device: Id,
        path: PathBuf,
        record: bool,
        threshold: std::time::Duration,
    ) -> Option<Self> {
        let _pool = AutoreleasePool::new();
        let mut index = load_index(&path).unwrap_or_default();
        let loaded = (!index.is_empty())
            .then(|| open_archive(device, Some(&path)))
            .flatten();
        if loaded.is_none() {
            index.clear();
        }
        let recorder = record.then(|| Recorder {
            path,
            threshold,
            jobs: Default::default(),
            skipped: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
            added: AtomicUsize::new(0),
            add_failures: AtomicUsize::new(0),
            saved: AtomicUsize::new(0),
            once: OnceLock::new(),
        });
        eprintln!(
            "victory-metal-host: binary_archive_loaded={} record={record} indexed={}",
            loaded.is_some(),
            index.len(),
        );
        // Cycle 54b measurement: Metal's own function cache is the frame that
        // crashed. Whether the process was started with a cache opt-out is a
        // fact worth printing before any pipeline exists; it is never forced
        // here, because disabling the cache is a measurement, not the fix.
        eprintln!(
            "victory-metal-host: metal_compiler_cache fscache_disabled={} shader_cache_disabled={} pso_cache_disabled={}",
            env_flag("MTL_DISABLE_FSCACHE"),
            env_flag("MTL_SHADER_CACHE_DISABLE"),
            env_flag("MTL_DISABLE_PSO_CACHE"),
        );
        let threshold_ms = if record {
            u64::try_from(threshold.as_millis()).unwrap_or(u64::MAX)
        } else {
            u64::MAX
        };
        Some(Self {
            device: ObjcObject::from_retained(unsafe {
                objc::msg_send_id_0(device, objc::sel(c"retain"))
            })?,
            loaded,
            index,
            recorder,
            threshold_ms,
            hits: Default::default(),
            misses: Default::default(),
            bypassed: Default::default(),
        })
    }

    fn compile(
        &self,
        device: Id,
        descriptor: Id,
        kind: Kind,
        key: Key,
        error: &mut Id,
    ) -> Result<Id, CompileRefusal> {
        let mut elapsed = std::time::Duration::ZERO;
        if let Some(loaded) = &self.loaded
            && self.index.contains(&key)
        {
            let _check =
                crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::ArchiveCheck);
            let setter = objc::sel(c"setBinaryArchives:");
            if unsafe { objc::msg_send_responds_to(descriptor, setter) } {
                unsafe {
                    let array = objc::msg_send_id_1(
                        objc::class(c"NSArray"),
                        objc::sel(c"arrayWithObject:"),
                        loaded.as_raw(),
                    );
                    objc::msg_send_void_1(descriptor, setter, array);
                }
                let mut lookup_error = objc::empty_id();
                let hit = create_pipeline(
                    device,
                    descriptor,
                    kind,
                    FAIL_ON_ARCHIVE_MISS,
                    &mut lookup_error,
                    Some(&mut elapsed),
                );
                unsafe { objc::msg_send_void_1(descriptor, setter, objc::empty_id()) };
                let hit = hit?;
                if !hit.is_null() {
                    self.hits[kind as usize].fetch_add(1, Ordering::Relaxed);
                    note_compile_ms(elapsed, kind, true);
                    return Ok(hit);
                }
                if self.misses[kind as usize].fetch_add(1, Ordering::Relaxed) < 3 {
                    log_error("lookup_miss", Some(kind), lookup_error);
                }
            }
        } else {
            self.bypassed.fetch_add(1, Ordering::Relaxed);
        }

        let result = create_pipeline(device, descriptor, kind, 0, error, Some(&mut elapsed))?;
        note_compile_ms(elapsed, kind, false);
        if !result.is_null()
            && let Some(recorder) = &self.recorder
            && elapsed >= recorder.threshold
            && (self.index.len() < MAX_ENTRIES || self.index.contains(&key))
        {
            recorder.enqueue(
                self.index.len(),
                self.index.contains(&key),
                key,
                kind,
                descriptor,
            );
        }
        Ok(result)
    }

    fn flush(&self) {
        if let Some(recorder) = &self.recorder {
            recorder.once.get_or_init(|| {
                recorder.save(self.device.as_raw(), self.loaded.as_ref(), &self.index)
            });
        }
        let hits = self.hits.each_ref().map(|n| n.load(Ordering::Relaxed));
        let misses = self.misses.each_ref().map(|n| n.load(Ordering::Relaxed));
        eprintln!(
            "victory-metal-host: binary_archive_hits={} binary_archive_misses={} bypassed={} hits_by_kind={hits:?} misses_by_kind={misses:?} kind_order=Compute,Render,Mesh",
            hits.iter().sum::<usize>(),
            misses.iter().sum::<usize>(),
            self.bypassed.load(Ordering::Relaxed),
        );
        report_compile();
    }

    /// One-line archive census appended to the `pipeline_census` line.
    fn census_fragment(&self) -> String {
        let hits = self.hits.iter().map(|n| n.load(Ordering::Relaxed)).sum::<usize>();
        let misses = self
            .misses
            .iter()
            .map(|n| n.load(Ordering::Relaxed))
            .sum::<usize>();
        let threshold = if self.recorder.is_some() {
            self.threshold_ms.to_string()
        } else {
            "off".to_string()
        };
        format!(
            "archive_loaded={} archive_record={} archive_indexed={} archive_hits={} \
             archive_misses={} archive_bypassed={} archive_threshold_ms={threshold}",
            self.loaded.is_some(),
            self.recorder.is_some(),
            self.index.len(),
            hits,
            misses,
            self.bypassed.load(Ordering::Relaxed),
        )
    }
}

/// Archive state as it appears in the shutdown census.
///
/// An uninitialised archive reports `false`/`0` rather than pretending a
/// default boot recorded anything.
pub(super) fn census_summary() -> String {
    match ARCHIVE.get() {
        Some(Some(archive)) => archive.census_fragment(),
        _ => "archive_loaded=false archive_record=false archive_indexed=0 archive_hits=0 \
              archive_misses=0 archive_bypassed=0 archive_threshold_ms=off"
            .to_string(),
    }
}

struct Recorder {
    path: PathBuf,
    threshold: std::time::Duration,
    jobs: std::sync::Mutex<HashMap<Key, (Kind, ObjcObject)>>,
    skipped: AtomicUsize,
    dropped: AtomicUsize,
    added: AtomicUsize,
    add_failures: AtomicUsize,
    saved: AtomicUsize,
    once: OnceLock<()>,
}

impl Recorder {
    fn enqueue(&self, indexed: usize, already_indexed: bool, key: Key, kind: Kind, descriptor: Id) {
        let _record =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::ArchiveRecord);
        if !archivable(kind, descriptor) {
            self.skipped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let mut jobs = self
            .jobs
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if jobs.contains_key(&key) {
            return;
        }
        if jobs.len() >= MAX_ENTRIES || (!already_indexed && indexed + jobs.len() >= MAX_ENTRIES) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let copy = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"copy")) };
        if let Some(copy) = ObjcObject::from_retained(copy) {
            jobs.insert(key, (kind, copy));
        }
    }

    fn save(&self, device: Id, loaded: Option<&ObjcObject>, index: &HashSet<Key>) {
        let _record =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::ArchiveRecord);
        // `add*PipelineFunctionsWithDescriptor:error:` runs the Metal compiler
        // too, so the save joins the same one-at-a-time admission point. A save
        // that cannot be admitted is reported, never silently dropped.
        let Some(_session) = compile_session() else {
            eprintln!(
                "victory-metal-host: binary_archive_save_skipped reason=compile-gate-timeout waited_ms={}",
                gate_timeout_ms()
            );
            self.report(false, index.len(), 0);
            return;
        };
        let mut jobs = self
            .jobs
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if jobs.is_empty() {
            self.report(false, index.len(), 0);
            return;
        }
        // All compiling peers have joined. Reuse the loaded object when
        // appending to avoid opening two archives over the same file.
        let fresh = if loaded.is_none() {
            open_archive(device, None)
        } else {
            None
        };
        let Some(archive) = loaded.or(fresh.as_ref()).map(ObjcObject::as_raw) else {
            self.report(false, index.len(), 0);
            return;
        };
        let mut keys = index.clone();
        let mut added = 0;
        let mut failures = 0;
        for (key, (kind, descriptor)) in jobs.drain() {
            let selector = objc::sel(kind.add());
            let mut error = objc::empty_id();
            if unsafe { objc::msg_send_responds_to(archive, selector) }
                && archive_call(archive, selector, descriptor.as_raw(), &mut error)
            {
                added += 1;
                keys.insert(key);
            } else {
                if failures < 3 {
                    log_add_failure(kind, descriptor.as_raw(), error);
                }
                failures += 1;
            }
        }
        self.added.store(added, Ordering::Relaxed);
        self.add_failures.store(failures, Ordering::Relaxed);
        let key_count = keys.len();
        let size = if added > 0 {
            self.publish(archive, keys).unwrap_or_else(|error| {
                eprintln!("victory-metal-host: binary_archive_save_io_failure error={error}");
                0
            })
        } else {
            0
        };
        self.saved.store(usize::from(size > 0), Ordering::Relaxed);
        self.report(
            size > 0,
            if size > 0 { key_count } else { index.len() },
            size,
        );
    }

    fn publish(&self, archive: Id, keys: HashSet<Key>) -> std::io::Result<u64> {
        let parent = self
            .path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let temp = parent.join(format!(".victory-pso-{}.metallib", std::process::id()));
        let temp_index = index_path(&temp);
        let result = (|| {
            let mut error = objc::empty_id();
            if !file_url(&temp).is_some_and(|url| {
                archive_call(
                    archive,
                    objc::sel(c"serializeToURL:error:"),
                    url,
                    &mut error,
                )
            }) {
                log_error("save_failure", None, error);
                return Ok(0);
            }
            let digest = archive_digest(&temp)?;
            let size = std::fs::metadata(&temp)?.len();
            let mut keys: Vec<_> = keys.into_iter().collect();
            keys.sort_unstable();
            let mut bytes = Vec::with_capacity(INDEX_MAGIC.len() + 32 + keys.len() * 33);
            bytes.extend_from_slice(INDEX_MAGIC);
            bytes.extend_from_slice(&digest);
            for key in keys {
                bytes.extend_from_slice(&key.0);
            }
            std::fs::write(&temp_index, bytes)?;
            // Each file is replaced atomically. During publication or after
            // an interrupted rename, a mismatched pair is rejected on load.
            std::fs::rename(&temp, &self.path)?;
            std::fs::rename(&temp_index, index_path(&self.path))?;
            Ok(size)
        })();
        let _ = std::fs::remove_file(temp);
        let _ = std::fs::remove_file(temp_index);
        result
    }

    fn report(&self, saved: bool, indexed: usize, bytes: u64) {
        eprintln!(
            "victory-metal-host: binary_archive_added={} binary_archive_saved={saved} add_failures={} dropped={} skipped_no_fragment={} indexed={indexed} bytes={bytes}",
            self.added.load(Ordering::Relaxed),
            self.add_failures.load(Ordering::Relaxed),
            self.dropped.load(Ordering::Relaxed),
            self.skipped.load(Ordering::Relaxed),
        );
    }
}

fn report_compile() {
    let (urgent, speculative, yields) = compile_gate_stats();
    eprintln!(
        "victory-metal-host: compile_gate urgent={urgent} speculative={speculative} yields={yields}"
    );
    let gate = compile_gate_report();
    eprintln!(
        "victory-metal-host: compile_gate_sessions sessions={} nested={} peak_active={} \
         cap={} violations={} timeouts={} max_wait_us={} waited_ms={} urgent={} \
         speculative={} yields={} libraries_outside_session={} functions_outside_session={}",
        gate.sessions,
        gate.nested,
        gate.peak_active,
        gate.cap,
        gate.violations,
        gate.timeouts,
        gate.max_wait_us,
        gate.waited_us / 1_000,
        gate.urgent,
        gate.speculative,
        gate.yields,
        gate.libraries_outside_session,
        gate.functions_outside_session,
    );
    eprintln!(
        "victory-metal-host: binary_archive_compile_ms total={} max={} count={}",
        COMPILE_TOTAL_US.load(Ordering::Relaxed) / 1_000,
        COMPILE_MAX_US.load(Ordering::Relaxed) / 1_000,
        COMPILE_COUNT.load(Ordering::Relaxed),
    );
    eprintln!("{}", crate::macos::device::gpu_time_summary());
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::time::{Duration, Instant};

    use super::*;

    /// Cycle 52: a first bind waiting for the Metal compiler goes before every
    /// speculative creation that was already waiting.
    #[test]
    fn compile_gate_admits_a_waiting_first_bind_before_speculative_work() {
        let gate = CompileGate {
            state: std::sync::Mutex::new(GateState::default()),
            ready: std::sync::Condvar::new(),
        };
        // The priority rule is only observable with one slot: the first bind
        // must go before a speculative *waiter* that was already queued.
        gate.state.lock().unwrap().cap = 1;
        let order = std::sync::Mutex::new(Vec::new());
        let held = gate
            .enter_within(true, Duration::from_secs(5))
            .expect("idle gate");
        std::thread::scope(|scope| {
            for name in ["speculative-a", "speculative-b"] {
                let (gate, order) = (&gate, &order);
                scope.spawn(move || {
                    let _pass = gate
                        .enter_within(true, Duration::from_secs(5))
                        .expect("speculative admission");
                    order.lock().unwrap().push(name);
                });
            }
            std::thread::sleep(Duration::from_millis(50));
            {
                let (gate, order) = (&gate, &order);
                scope.spawn(move || {
                    let _pass = gate
                        .enter_within(false, Duration::from_secs(5))
                        .expect("bind admission");
                    order.lock().unwrap().push("bind");
                });
            }
            // The bind is registered as waiting before the holder releases.
            let deadline = Instant::now() + Duration::from_secs(5);
            while gate.state.lock().unwrap().urgent_waiting == 0 {
                assert!(Instant::now() < deadline, "the bind never queued");
                std::thread::sleep(Duration::from_millis(1));
            }
            drop(held);
        });
        let order = order.into_inner().unwrap();
        assert_eq!(order.len(), 3);
        assert_eq!(order[0], "bind", "order {order:?}");
    }

    /// Cycle 54b: in the serial configuration the gate is one creation at a
    /// time, the entry is reentrant for the holding thread, and a bounded wait
    /// that expires is a refusal.
    ///
    /// The `peak` counter is incremented *inside* the guarded region by every
    /// worker, so `peak == 1` is a measurement of the invariant, not a reading
    /// of the gate's own bookkeeping.
    #[test]
    fn compile_gate_is_one_at_a_time_reentrant_and_bounded() {
        let gate = CompileGate {
            state: std::sync::Mutex::new(GateState::default()),
            ready: std::sync::Condvar::new(),
        };
        // The serial reading is pinned here; the configured cap is measured by
        // `compile_gate_admits_every_session_under_its_cap` instead.
        gate.state.lock().unwrap().cap = 1;
        // Reentrant: a second entry on the same thread joins the first session
        // instead of blocking on it.
        let outer = gate
            .enter_within(false, Duration::from_secs(1))
            .expect("idle gate");
        let inner = gate
            .enter_within(false, Duration::from_secs(1))
            .expect("reentrant entry cannot deadlock");
        assert!(inner.nested, "the nested pass reports itself as nested");
        drop(inner);
        drop(outer);

        // One at a time across threads.
        let active = std::sync::atomic::AtomicUsize::new(0);
        let peak = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let (gate, active, peak) = (&gate, &active, &peak);
                scope.spawn(move || {
                    for _ in 0..20 {
                        let _pass = gate
                            .enter_within(false, Duration::from_secs(5))
                            .expect("idle gate");
                        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(now, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                        active.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(
            peak.load(Ordering::SeqCst),
            1,
            "the gate admits exactly one creation at a time"
        );

        // A holder that outlives the bound makes the waiter refuse, not hang.
        let held = gate
            .enter_within(false, Duration::from_secs(1))
            .expect("idle gate");
        let refusal = std::thread::scope(|scope| {
            let gate = &gate;
            scope
                .spawn(move || gate.enter_within(false, Duration::from_millis(40)))
                .join()
                .expect("waiter thread")
        });
        assert!(refusal.is_none(), "the bounded wait expired and refused");
        drop(held);
    }

    /// Cycle 56: the gate admits exactly the named cap, never more, and the
    /// peak it reports is the measured concurrency.
    ///
    /// A gate with the serial cap would leave `peak` at one and fail; the
    /// configured cap (default four) lets the second session in immediately.
    /// Cycle 79: the derived default follows the measured throughput curve:
    /// never below the Cycle 56 four, never past the twelve where an M4 Max
    /// stops gaining, and a 16-thread machine gets twelve.
    #[test]
    fn the_derived_compile_cap_follows_the_measured_curve() {
        assert_eq!(derived_compile_session_cap(0), 4);
        assert_eq!(derived_compile_session_cap(8), 4);
        assert_eq!(derived_compile_session_cap(10), 6);
        assert_eq!(derived_compile_session_cap(16), 12);
        assert_eq!(derived_compile_session_cap(64), 12);
        assert!(DERIVED_COMPILE_SESSIONS_CEILING <= MAX_CONCURRENT_COMPILE_SESSIONS);
    }

    #[test]
    fn compile_gate_admits_every_session_under_its_cap() {
        let gate = CompileGate {
            state: std::sync::Mutex::new(GateState::default()),
            ready: std::sync::Condvar::new(),
        };
        let cap = {
            let mut state = gate.state.lock().unwrap();
            state.cap = state.cap.clamp(2, 4);
            state.cap
        };
        let release = std::sync::atomic::AtomicBool::new(false);
        let active = std::sync::atomic::AtomicUsize::new(0);
        let peak = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..(cap * 2) {
                let (gate, release, active, peak) = (&gate, &release, &active, &peak);
                scope.spawn(move || {
                    let _pass = gate
                        .enter_within(false, Duration::from_secs(10))
                        .expect("idle gate");
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    while !release.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
            // The first `cap` sessions hold the gate; the rest wait. A gate
            // that still admits one at a time never reaches the cap.
            let deadline = Instant::now() + Duration::from_secs(5);
            while peak.load(Ordering::SeqCst) < cap {
                assert!(
                    Instant::now() < deadline,
                    "the gate admitted only {} of its cap of {cap} sessions",
                    peak.load(Ordering::SeqCst)
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            release.store(true, Ordering::SeqCst);
        });
        assert_eq!(
            peak.load(Ordering::SeqCst),
            cap,
            "the gate admitted exactly its cap at once"
        );
        assert_eq!(
            gate.state.lock().unwrap().active, 0,
            "every session left the gate"
        );
        println!(
            "c56gate verdict: cap={cap} peak={} sessions_returned_to_zero=true",
            peak.load(Ordering::SeqCst)
        );
    }

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void test_kernel(device uint* out [[buffer(0)]]) { *out = 7; }
kernel void uncached_kernel(device uint* out [[buffer(0)]]) { *out = 9; }
vertex float4 test_vertex() { return float4(0, 0, 0, 1); }
fragment uint test_fragment() { return 1; }
struct VertexOut { float4 position [[position]]; };
[[mesh]] void test_mesh(mesh<VertexOut, void, 3, 1, topology::triangle> out) {
    out.set_primitive_count(0);
}
"#;

    /// `/tmp/victory-gpu.lock`, the repository's cross-session GPU lock.
    ///
    /// The tests take it themselves so a direct `cargo test --lib binary_archive`
    /// serialises against every other GPU run. A lock held by a live process for
    /// 60 s makes the proof print `PARTIAL` and skip instead of hanging the lib
    /// test binary.
    struct GpuLock {
        path: PathBuf,
    }

    impl GpuLock {
        fn acquire(case: &str) -> Option<Self> {
            let path = PathBuf::from("/tmp/victory-gpu.lock");
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                match std::fs::create_dir(&path) {
                    Ok(()) => {
                        let _ = std::fs::write(
                            path.join("owner"),
                            format!("{} 0\n", std::process::id()),
                        );
                        return Some(Self { path });
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                        if lock_is_stale(&path) {
                            let _ = std::fs::remove_dir_all(&path);
                            continue;
                        }
                        if Instant::now() >= deadline {
                            eprintln!(
                                "PARTIAL {case}: another GPU run holds /tmp/victory-gpu.lock; proof skipped"
                            );
                            return None;
                        }
                        std::thread::sleep(Duration::from_millis(250));
                    }
                    Err(error) => {
                        eprintln!("PARTIAL {case}: cannot take /tmp/victory-gpu.lock: {error}");
                        return None;
                    }
                }
            }
        }
    }

    impl Drop for GpuLock {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn lock_is_stale(path: &Path) -> bool {
        let owner = std::fs::read_to_string(path.join("owner")).unwrap_or_default();
        let pid = owner
            .split_whitespace()
            .next()
            .and_then(|pid| pid.parse::<u32>().ok());
        let Some(pid) = pid else {
            // No parseable owner: reclaim only an old directory.
            return std::fs::metadata(path)
                .and_then(|metadata| metadata.modified())
                .ok()
                .and_then(|modified| modified.elapsed().ok())
                .is_some_and(|age| age > Duration::from_secs(900));
        };
        !Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("victory-archive-{label}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create archive test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn open_device(case: &str) -> Option<ObjcObject> {
        match objc::create_system_default_device() {
            Some(device) => Some(device),
            None => {
                eprintln!("PARTIAL {case}: no Metal device is available; proof skipped");
                None
            }
        }
    }

    fn compile_library(device: Id) -> ObjcObject {
        let source = objc::nsstring(SOURCE).unwrap();
        let mut error = objc::empty_id();
        ObjcObject::from_retained(unsafe {
            objc::msg_send_id_3_err(
                device,
                objc::sel(c"newLibraryWithSource:options:error:"),
                source.as_raw(),
                objc::empty_id(),
                &mut error,
            )
        })
        .unwrap_or_else(|| panic!("{}", unsafe { objc::nserror_message(error) }))
    }

    fn function(library: &ObjcObject, entry: &str) -> ObjcObject {
        let name = objc::nsstring(entry).unwrap();
        ObjcObject::from_retained(unsafe {
            objc::msg_send_id_1(
                library.as_raw(),
                objc::sel(c"newFunctionWithName:"),
                name.as_raw(),
            )
        })
        .unwrap_or_else(|| panic!("function {entry} not found"))
    }

    fn compute_descriptor(library: &ObjcObject, entry: &str) -> ObjcObject {
        let descriptor = ObjcObject::from_retained(unsafe {
            objc::msg_send_id_0(
                objc::class(c"MTLComputePipelineDescriptor"),
                objc::sel(c"new"),
            )
        })
        .unwrap();
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setComputeFunction:"),
                function(library, entry).as_raw(),
            );
        }
        descriptor
    }

    /// `fragment: None` is a depth-only render descriptor: it compiles, but the
    /// archiver refuses to pack it (ADR-186).
    fn render_descriptor(library: &ObjcObject, fragment: Option<&str>) -> ObjcObject {
        let descriptor = ObjcObject::from_retained(unsafe {
            objc::msg_send_id_0(
                objc::class(c"MTLRenderPipelineDescriptor"),
                objc::sel(c"new"),
            )
        })
        .unwrap();
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setVertexFunction:"),
                function(library, "test_vertex").as_raw(),
            );
            if let Some(entry) = fragment {
                objc::msg_send_void_1(
                    descriptor.as_raw(),
                    objc::sel(c"setFragmentFunction:"),
                    function(library, entry).as_raw(),
                );
            }
            // A depth-only pipeline still requires an attachment format.
            objc::msg_send_void_usize(
                descriptor.as_raw(),
                objc::sel(c"setDepthAttachmentPixelFormat:"),
                252,
            );
        }
        descriptor
    }

    fn configure_integer_attachment(descriptor: Id) {
        use super::super::{PipelineState, TextureFormat, set_attachment_formats};
        use crate::wire_v3::{BlendAttachment, BlendFactor, BlendOperation, BlendState};

        let state = PipelineState {
            color_formats: vec![TextureFormat::R8Uint],
            blend: Some(BlendState {
                independent_blend: false,
                alpha_to_coverage: false,
                attachments: vec![BlendAttachment {
                    enable: true,
                    src_color: BlendFactor::SrcAlpha,
                    dst_color: BlendFactor::InvSrcAlpha,
                    color_op: BlendOperation::Add,
                    src_alpha: BlendFactor::One,
                    dst_alpha: BlendFactor::Zero,
                    alpha_op: BlendOperation::Add,
                    write_mask: 1,
                }],
            }),
            ..PipelineState::default()
        };
        set_attachment_formats(descriptor, &state).expect("integer attachment");
        unsafe {
            let attachments = objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments"));
            let attachment =
                objc::msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), 0);
            assert_eq!(
                objc::msg_send_usize_0(attachment, objc::sel(c"writeMask")),
                8
            );
        }
    }

    fn mesh_descriptor(library: &ObjcObject) -> ObjcObject {
        let descriptor = ObjcObject::from_retained(unsafe {
            objc::msg_send_id_0(
                objc::class(c"MTLMeshRenderPipelineDescriptor"),
                objc::sel(c"new"),
            )
        })
        .expect("mesh descriptor");
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setMeshFunction:"),
                function(library, "test_mesh").as_raw(),
            );
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setFragmentFunction:"),
                function(library, "test_fragment").as_raw(),
            );
        }
        descriptor
    }

    /// (a) A populated archive is saved, reopened and proves real hits; (b) a
    /// fragment-less render descriptor is skipped without failing the save.
    #[test]
    fn binary_archive_compute_and_render_roundtrip() {
        let case = "binary_archive_compute_and_render_roundtrip";
        let Some(_gpu) = GpuLock::acquire(case) else {
            return;
        };
        let Some(retained_device) = open_device(case) else {
            return;
        };
        let _pool = AutoreleasePool::new();
        let device = retained_device.as_raw();
        let library = compile_library(device);
        let dir = TempDir::new("roundtrip");
        let path = dir.path().join("roundtrip.metallib");
        // An unreadable archive must recover to a fresh one.
        std::fs::write(&path, b"corrupt").unwrap();
        let cold = BinaryArchive::open_with(device, path.clone(), true, Duration::ZERO).unwrap();
        assert!(cold.loaded.is_none());

        let mut error = objc::empty_id();
        let compute = compute_descriptor(&library, "test_kernel");
        let render = render_descriptor(&library, Some("test_fragment"));
        let mesh = mesh_descriptor(&library);
        configure_integer_attachment(render.as_raw());
        configure_integer_attachment(mesh.as_raw());
        let descriptors = [
            (Kind::Compute, compute),
            (Kind::Render, render),
            (Kind::Mesh, mesh),
        ];
        let key = |kind: Kind| Key::new([kind as u8; 32], 0);
        for (kind, descriptor) in &descriptors {
            let raw = cold.compile(device, descriptor.as_raw(), *kind, key(*kind), &mut error);
            let _state = ObjcObject::from_retained(raw.expect("compile admitted"))
                .unwrap_or_else(|| panic!("{}", unsafe { objc::nserror_message(error) }));
        }

        // (b) The depth-only descriptor compiles but is not enqueued: the save
        // must still succeed for the archivable pipelines.
        let depth_only = render_descriptor(&library, None);
        let raw = cold.compile(
            device,
            depth_only.as_raw(),
            Kind::Render,
            Key::new([4; 32], 0),
            &mut error,
        );
        let _depth_state = ObjcObject::from_retained(raw.expect("compile admitted"))
            .unwrap_or_else(|| {
                panic!("depth-only pipeline: {}", unsafe {
                    objc::nserror_message(error)
                })
            });
        assert!(
            !archivable(Kind::Render, depth_only.as_raw()),
            "no fragment stage"
        );
        assert!(
            archivable(Kind::Compute, descriptors[0].1.as_raw()),
            "compute"
        );
        let recorder = cold.recorder.as_ref().expect("recording");
        assert_eq!(
            recorder.skipped.load(Ordering::Relaxed),
            1,
            "the fragment-less descriptor must be skipped, not added"
        );

        // Three indexed candidates and one skipped depth-only descriptor.
        assert_eq!(cold.bypassed.load(Ordering::Relaxed), 4);
        assert_eq!(std::fs::read(&path).unwrap(), b"corrupt");
        cold.flush();
        assert_eq!(
            recorder.added.load(Ordering::Relaxed),
            3,
            "all three pipeline kinds reach the archive"
        );
        assert_eq!(recorder.add_failures.load(Ordering::Relaxed), 0);
        assert_eq!(
            recorder.saved.load(Ordering::Relaxed),
            1,
            "a populated archive must serialize"
        );
        drop(cold);

        let warm = BinaryArchive::open_with(device, path.clone(), false, SLOW_COMPILE).unwrap();
        assert!(warm.loaded.is_some());
        for (kind, descriptor) in &descriptors {
            let raw = warm.compile(device, descriptor.as_raw(), *kind, key(*kind), &mut error);
            let _state =
                ObjcObject::from_retained(raw.expect("compile admitted")).expect("warm pipeline");
        }
        assert_eq!(
            warm.hits.each_ref().map(|n| n.load(Ordering::Relaxed)),
            [1, 1, 1]
        );
        warm.flush();
        assert_eq!(
            warm.misses
                .iter()
                .map(|n| n.load(Ordering::Relaxed))
                .sum::<usize>(),
            0
        );

        let (kind, descriptor) = &descriptors[0];
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setComputeFunction:"),
                function(&library, "uncached_kernel").as_raw(),
            );
        }
        let uncached = warm.compile(
            device,
            descriptor.as_raw(),
            *kind,
            Key::new([9; 32], 0),
            &mut error,
        );
        let _uncached = ObjcObject::from_retained(uncached.expect("compile admitted"))
            .expect("unindexed pipeline");
        assert_eq!(warm.bypassed.load(Ordering::Relaxed), 1);

        // A stale index entry triggers a strict miss, then an ordinary compile.
        let fallback = warm.compile(device, descriptor.as_raw(), *kind, key(*kind), &mut error);
        let _fallback = ObjcObject::from_retained(fallback.expect("compile admitted"))
            .expect("strict miss fallback");
        assert_eq!(warm.misses[*kind as usize].load(Ordering::Relaxed), 1);

        drop(warm);
        std::fs::write(&path, b"mismatched archive").unwrap();
        assert!(load_index(&path).is_none());
    }

    /// A failed serialization keeps the previous archive byte-for-byte.
    #[test]
    fn binary_archive_failed_save_keeps_previous_archive() {
        let case = "binary_archive_failed_save_keeps_previous_archive";
        let Some(_gpu) = GpuLock::acquire(case) else {
            return;
        };
        let Some(retained_device) = open_device(case) else {
            return;
        };
        let _pool = AutoreleasePool::new();
        let device = retained_device.as_raw();
        let library = compile_library(device);
        let dir = TempDir::new("keep-previous");
        let path = dir.path().join("keep.metallib");
        let mut error = objc::empty_id();

        // Publish one real archive.
        let cold = BinaryArchive::open_with(device, path.clone(), true, Duration::ZERO).unwrap();
        let compute = compute_descriptor(&library, "test_kernel");
        let raw = cold.compile(
            device,
            compute.as_raw(),
            Kind::Compute,
            Key::new([1; 32], 0),
            &mut error,
        );
        let _state =
            ObjcObject::from_retained(raw.expect("compile admitted")).expect("cold pipeline");
        cold.flush();
        let recorder = cold.recorder.as_ref().unwrap();
        assert_eq!(recorder.saved.load(Ordering::Relaxed), 1);
        drop(cold);
        let previous = std::fs::read(&path).unwrap();
        let previous_index = std::fs::read(index_path(&path)).unwrap();
        assert!(!previous.is_empty(), "a saved archive must be non-empty");

        // Record a new pipeline, then obstruct the temporary index path.
        let failing = BinaryArchive::open_with(device, path.clone(), true, Duration::ZERO).unwrap();
        assert!(failing.loaded.is_some(), "the saved archive must reopen");
        let uncached = compute_descriptor(&library, "uncached_kernel");
        let raw = failing.compile(
            device,
            uncached.as_raw(),
            Kind::Compute,
            Key::new([2; 32], 0),
            &mut error,
        );
        let _state =
            ObjcObject::from_retained(raw.expect("compile admitted")).expect("second pipeline");
        let obstruction = dir
            .path()
            .join(format!(".victory-pso-{}.metallib", std::process::id()));
        let obstruction = index_path(&obstruction);
        std::fs::create_dir(&obstruction).unwrap();
        failing.flush();
        let recorder = failing.recorder.as_ref().unwrap();
        assert_eq!(recorder.added.load(Ordering::Relaxed), 1);
        assert_eq!(
            recorder.saved.load(Ordering::Relaxed),
            0,
            "serializeToURL: must report the refusal"
        );
        drop(failing);
        std::fs::remove_dir(obstruction).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            previous,
            "a failed save must leave the previous archive intact"
        );
        assert_eq!(std::fs::read(index_path(&path)).unwrap(), previous_index);
        let leftover = dir
            .path()
            .join(format!(".victory-pso-{}.metallib", std::process::id()));
        assert!(
            !leftover.exists(),
            "a failed save must remove its temp file"
        );
    }

    #[test]
    fn binary_archive_refuses_oversized_files() {
        let dir = TempDir::new("size-limit");
        let archive = dir.path().join("oversized.metallib");
        std::fs::File::create(&archive)
            .unwrap()
            .set_len(MAX_ARCHIVE_BYTES + 1)
            .unwrap();
        assert!(archive_digest(&archive).is_err());
    }

    #[test]
    fn binary_archive_recording_is_opt_in() {
        // Cycle 48 measured a loaded archive regressing the next identical boot
        // (14,984 requests, a 38 s bind frame) and aborting the host in Metal's
        // own descriptor validation, so only an explicit switch records.
        assert!(!record_enabled(None));
        assert!(!record_enabled(Some(std::ffi::OsStr::new("0"))));
        assert!(!record_enabled(Some(std::ffi::OsStr::new("false"))));
        assert!(!record_enabled(Some(std::ffi::OsStr::new("true"))));
        assert!(record_enabled(Some(std::ffi::OsStr::new("1"))));
    }
}
