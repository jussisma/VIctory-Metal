//! Guest-side shader translation offload to the native ARM64 host (Cycle 61).
//!
//! `victory-shader` is pure Rust: the console-container → DXIL translation it
//! makes does not have to run in the Win64 guest under Wine and Rosetta, where
//! a cold translation pays a 10–15× heap and instruction-translation penalty
//! (Cycles 59/60: 5,059 cold translations in 381.2 s of a boot). When the guest
//! is connected to the native Metal host, a cold translation is sent over the
//! IPC channel and made there, on Apple Silicon cores, by
//! `victory_metal::shader_translate` — which calls the *same*
//! [`victory_shader::translate::with_used`] this module's fallback calls, so the
//! artifact, the used-resource list and therefore the guest's cache entry
//! (`VSH3`) are byte-identical either way.
//!
//! # Concurrency
//!
//! Translation is not serialized behind one connection (or one mutex). A pool of
//! [`workers`] dedicated threads owns one transport connection each
//! (`victory_gpu::native_metal::client::SHADER_TRANSLATE_SOCKETS`), pulls
//! complete jobs from a queue and answers them without ever holding the queue
//! lock: `n` workers mean `n` translations in flight in the host's `n` session
//! threads, while the render session keeps its own connection, thread and
//! present path untouched.
//!
//! # Reversibility
//!
//! `VICTORY_HOST_SHADER_TRANSLATE=0` forces the in-guest translation with no
//! host attempt at all, which is the A/B differential control and the rollback.
//! Without a live session (an ordinary Wine/D3DMetal run, or a host that never
//! connected) the fallback is the only path, so the switch is not needed to keep
//! the old behaviour. `VICTORY_SHADER_TRANSLATE_WORKERS` bounds the pool
//! (default [`DEFAULT_WORKERS`], at most
//! `SHADER_TRANSLATE_SOCKETS`).
//!
//! A *transport* failure is never mistaken for a translation refusal: it falls
//! back to the in-guest translation, because a broken connection says nothing
//! about whether the container translates. Three failures in a row (an older
//! host that does not speak the frame kind, a stranger on the port) stop the
//! offload for the run, so a cold boot pays the doomed round trip at most three
//! times and then behaves exactly as it did before Cycle 61.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use victory_shader::emit::{HostShader, Options, TranslatedShader};
use victory_shader::native::UsedResource;

use super::client::{self, SHADER_TRANSLATE_SOCKETS, ShaderTranslateSession};

/// Translation workers when `VICTORY_SHADER_TRANSLATE_WORKERS` is unset.
pub const DEFAULT_WORKERS: usize = 6;

/// How long a caller waits for one host translation before treating the host
/// as unavailable (and translating locally). A translation is milliseconds; the
/// bound only covers a wedged connection.
///
/// It is also the kind 12 socket's own read/write bound
/// (`client::ShaderChannel`), so the pool's bound and the transport's bound are
/// one number: a host that is slow but alive is waited for, never converted
/// into a duplicate in-guest translation. [`DEFAULT_IO_TIMEOUT`] stays the
/// *control-plane* bound (one submission, one present, one pipeline exchange)
/// and is not used for a translation frame.
///
/// [`DEFAULT_IO_TIMEOUT`]: crate::native_metal::client::DEFAULT_IO_TIMEOUT
pub(crate) const REPLY_TIMEOUT: Duration = Duration::from_secs(120);

/// One cold translation, as it came out: made on the host, refused by the host,
/// or not attempted because no host is reachable.
#[derive(Debug, Clone, PartialEq)]
pub enum HostTranslation {
    /// The host translated it: the artifact and the resources its program
    /// declares, exactly as the in-guest translator would have produced them.
    Done {
        shader: TranslatedShader,
        used: Vec<UsedResource>,
    },
    /// The translator refused the container, with its own bounded reason. This
    /// is a *translation* answer: it is cached like a local refusal.
    Refused(String),
    /// No host translation happened; the caller translates in the guest. The
    /// word says why, for the one log line that states the fallback.
    Unavailable(&'static str),
}

/// States one in-guest fallback, so the boot log's `offload=local` counts are
/// the same number this module reports.
fn local(reason: &'static str) -> HostTranslation {
    LOCAL_TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
    HostTranslation::Unavailable(reason)
}

/// Host translations and in-guest fallbacks since the start of the process,
/// for the boot log and the differential harness.
pub fn counts() -> (u64, u64) {
    (
        HOST_TRANSLATIONS.load(Ordering::Relaxed),
        LOCAL_TRANSLATIONS.load(Ordering::Relaxed),
    )
}

static HOST_TRANSLATIONS: AtomicU64 = AtomicU64::new(0);
static LOCAL_TRANSLATIONS: AtomicU64 = AtomicU64::new(0);

/// Consecutive transport failures with no successful translation between them.
///
/// A host that does not speak this frame kind (an older host, a stranger on the
/// port) answers once per connection and then closes it; without this bound
/// every cold translation would pay one doomed round trip. Three in a row stops
/// the offload for the process, and the guest translates locally exactly as it
/// did before Cycle 61.
static CONSECUTIVE_FAILURES: AtomicU64 = AtomicU64::new(0);
static OFFLOAD_DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many consecutive transport failures stop the offload.
const FAILURE_LIMIT: u64 = 3;

fn note_failure() {
    let failures = CONSECUTIVE_FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
    if failures >= FAILURE_LIMIT && !OFFLOAD_DISABLED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            failures,
            "the host did not answer shader translations; translating in the guest for this run"
        );
    }
}

fn note_success() {
    CONSECUTIVE_FAILURES.store(0, Ordering::Relaxed);
}

/// Whether host offload is wanted at all (`VICTORY_HOST_SHADER_TRANSLATE`,
/// on by default). This is the A/B switch: `0` forces the in-guest translation.
fn offload_wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| match std::env::var_os("VICTORY_HOST_SHADER_TRANSLATE") {
        Some(value) => crate::switch::value_is_on(Some(&value)),
        None => true,
    })
}

/// The number of translation workers: one connection each.
fn workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        let wanted = std::env::var("VICTORY_SHADER_TRANSLATE_WORKERS")
            .ok()
            .and_then(|text| text.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_WORKERS);
        wanted.clamp(1, SHADER_TRANSLATE_SOCKETS)
    })
}

/// Translates one console container on the native ARM64 host when the guest is
/// connected to it, and says `Unavailable` when the caller must translate
/// locally.
pub fn translate_standalone(container: &[u8], options: Options) -> HostTranslation {
    if !offload_wanted() {
        return local("disabled by VICTORY_HOST_SHADER_TRANSLATE");
    }
    if OFFLOAD_DISABLED.load(Ordering::Relaxed) {
        return local("the host did not answer earlier translations");
    }
    let Some(session) = session() else {
        return local("no native host session");
    };
    let request =
        match victory_metal::shader_translate::encode_standalone_request(container, &options) {
            Ok(request) => request,
            Err(_) => return local("the container does not fit one request"),
        };
    drop(session);
    match run(request, REPLY_TIMEOUT) {
        Ok(victory_metal::shader_translate::Reply::Standalone(stage)) => {
            note_success();
            HOST_TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
            HostTranslation::Done {
                shader: stage.shader,
                used: stage.used,
            }
        }
        Ok(victory_metal::shader_translate::Reply::Refused(reason)) => {
            note_success();
            HOST_TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
            HostTranslation::Refused(reason)
        }
        // A linked reply to a standalone request is a protocol fault on the
        // host's side: translate locally rather than trust the bytes.
        Ok(victory_metal::shader_translate::Reply::Linked { .. }) => {
            note_fallback("the host answered a standalone request with a linked reply");
            local("mismatched host reply")
        }
        Err(reason) => {
            note_failure();
            note_fallback(&reason);
            local("the host translation did not answer")
        }
    }
}

/// Re-translates a mesh shader together with its pixel shader on the host, so
/// the pair is pruned under Metal's 32 KiB mesh output budget there.
///
/// `Ok(None)` means "no host translation happened; use the in-guest path",
/// `Err(reason)` is the translator's own refusal (which the caller logs and
/// falls back to the standalone translations, as it does locally).
pub fn translate_linked(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    options: Options,
) -> Result<Option<(HostShader, Option<HostShader>)>, String> {
    if !offload_wanted() || OFFLOAD_DISABLED.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let Some(session) = session() else {
        return Ok(None);
    };
    let request =
        match victory_metal::shader_translate::encode_linked_request(mesh, pixel, &options) {
            Ok(request) => request,
            Err(_) => return Ok(None),
        };
    drop(session);
    match run(request, REPLY_TIMEOUT) {
        Ok(victory_metal::shader_translate::Reply::Linked { mesh, pixel }) => {
            note_success();
            HOST_TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
            Ok(Some((mesh, pixel)))
        }
        Ok(victory_metal::shader_translate::Reply::Refused(reason)) => {
            note_success();
            HOST_TRANSLATIONS.fetch_add(1, Ordering::Relaxed);
            Err(reason)
        }
        Ok(victory_metal::shader_translate::Reply::Standalone(_)) => {
            note_fallback("the host answered a linked request with a standalone reply");
            Ok(None)
        }
        Err(reason) => {
            note_failure();
            note_fallback(&reason);
            Ok(None)
        }
    }
}

/// A test-provided session, so the pool can be exercised without a live client.
#[cfg(test)]
static SESSION_OVERRIDE: Mutex<Option<ShaderTranslateSession>> = Mutex::new(None);

/// The session this guest may translate with, if any.
fn session() -> Option<ShaderTranslateSession> {
    #[cfg(test)]
    if let Some(session) = SESSION_OVERRIDE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone()
    {
        return Some(session);
    }
    client::live_shader_session()
}

/// States the fallback once per process reason, so a broken host does not write
/// one warning per shader.
fn note_fallback(reason: &str) {
    static NOTED: Mutex<Option<&'static str>> = Mutex::new(None);
    let mut noted = NOTED.lock().unwrap_or_else(|poison| poison.into_inner());
    if noted.is_none() {
        tracing::warn!(
            reason,
            "host shader translation failed; translating in the guest until it answers"
        );
        *noted = Some("noted");
    }
}

/// The pool: complete jobs in, complete replies out. The lock is held only to
/// move a job in or out, never across a translation.
struct Pool {
    queue: Mutex<VecDeque<Arc<Job>>>,
    ready: Condvar,
    /// Workers that actually started. When none did, a submission fails
    /// immediately instead of waiting for an answer nobody will give.
    started: std::sync::atomic::AtomicUsize,
}

/// One submitted translation.
struct Job {
    request: Vec<u8>,
    /// The worker's answer: the decoded reply, or why there is none.
    done: Mutex<Option<Result<victory_metal::shader_translate::Reply, String>>>,
    signal: Condvar,
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            queue: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            started: std::sync::atomic::AtomicUsize::new(0),
        }));
        for index in 0..workers() {
            let started = std::thread::Builder::new()
                .name(format!("shader-translate-{index}"))
                .spawn(move || worker(pool, index));
            match started {
                Ok(_) => {
                    pool.started.fetch_add(1, Ordering::Relaxed);
                }
                Err(error) => {
                    tracing::warn!(%error, index, "shader translation worker did not start");
                    break;
                }
            }
        }
        tracing::info!(
            workers = workers(),
            "host shader translation pool started (offload=host)"
        );
        pool
    })
}

/// One worker: it owns connection `index` and answers jobs from the queue.
fn worker(pool: &'static Pool, index: usize) {
    loop {
        let job = {
            let mut queue = pool
                .queue
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            while queue.is_empty() {
                queue = pool
                    .ready
                    .wait(queue)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
            match queue.pop_front() {
                Some(job) => job,
                None => continue,
            }
        };
        let reply = match session() {
            None => Err("no native host session".to_string()),
            Some(session) => session
                .translate(index, &job.request)
                .map_err(|error| error.to_string())
                .and_then(|bytes| {
                    victory_metal::shader_translate::decode_reply(&bytes)
                        .map_err(|reason| reason.to_string())
                }),
        };
        *job.done.lock().unwrap_or_else(|poison| poison.into_inner()) = Some(reply);
        job.signal.notify_all();
    }
}

/// Submits one request and waits for its reply on a worker's connection.
fn run(
    request: Vec<u8>,
    timeout: Duration,
) -> Result<victory_metal::shader_translate::Reply, String> {
    let job = Arc::new(Job {
        request,
        done: Mutex::new(None),
        signal: Condvar::new(),
    });
    let pool = pool();
    if pool.started.load(Ordering::Relaxed) == 0 {
        return Err("no shader translation worker started".to_string());
    }
    {
        let mut queue = pool
            .queue
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        queue.push_back(Arc::clone(&job));
    }
    pool.ready.notify_one();
    let done = job.done.lock().unwrap_or_else(|poison| poison.into_inner());
    let (mut done, timed_out) = job
        .signal
        .wait_timeout_while(done, timeout, |state| state.is_none())
        .unwrap_or_else(|poison| poison.into_inner());
    if timed_out.timed_out() && done.is_none() {
        // The worker keeps the slot (a wedged connection is dropped on its next
        // exchange); this caller does not wait for it.
        return Err(format!(
            "no host translation reply within {} s",
            timeout.as_secs()
        ));
    }
    done.take()
        .unwrap_or_else(|| Err("the host translation worker answered nothing".to_string()))
}

/// A session handle for tests: the host pool under test, or the in-guest
/// fallback. `None` restores the live client lookup.
#[cfg(test)]
pub(crate) fn set_test_session(session: Option<ShaderTranslateSession>) {
    *SESSION_OVERRIDE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner()) = session;
    CONSECUTIVE_FAILURES.store(0, Ordering::Relaxed);
    OFFLOAD_DISABLED.store(false, Ordering::Relaxed);
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::thread;

    const SECRET: [u8; 32] = [0x61; 32];

    use victory_metal::ipc_host::HostSecret;

    /// A private loopback host: `connections` translation sessions, each on its
    /// own connection and thread, with the secret `SECRET`.
    fn start_host(connections: usize) -> String {
        let secret = HostSecret::new(SECRET);
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind the test host");
        let address = listener.local_addr().expect("the test host address");
        thread::spawn(move || {
            let mut served = Vec::new();
            for _ in 0..connections {
                let (stream, _) = listener.accept().expect("accept a translation peer");
                served.push(thread::spawn(move || {
                    victory_metal::ipc_host::serve_shader_session(stream, &secret)
                }));
            }
            for thread in served {
                let _ = thread.join();
            }
        });
        address.to_string()
    }

    /// A host whose answer waits for `expected` requests to be in flight at
    /// once: a serialized pool can never pass it.
    fn start_in_flight_host(expected: usize) -> (String, mpsc::Receiver<usize>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind the counting host");
        let address = listener.local_addr().expect("the counting host address");
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new((Mutex::new(()), Condvar::new()));
        let (report, report_rx) = mpsc::channel();
        thread::spawn(move || {
            let mut served = Vec::new();
            for _ in 0..expected {
                let (stream, _) = listener.accept().expect("accept a counted peer");
                let in_flight = Arc::clone(&in_flight);
                let peak = Arc::clone(&peak);
                let gate = Arc::clone(&gate);
                served.push(thread::spawn(move || {
                    serve_counted(stream, &in_flight, &peak, &gate, expected)
                }));
            }
            for thread in served {
                let _ = thread.join();
            }
            // The peak travels to the test: an assertion in this thread would
            // be swallowed by the spawn.
            let _ = report.send(peak.load(Ordering::SeqCst));
        });
        (address.to_string(), report_rx)
    }

    /// One counted translation connection: it authenticates, records the
    /// request as in flight, waits until every request is, then answers.
    fn serve_counted(
        mut stream: TcpStream,
        in_flight: &AtomicUsize,
        peak: &AtomicUsize,
        gate: &(Mutex<()>, Condvar),
        expected: usize,
    ) {
        let (kind, payload) = read_test_frame(&mut stream);
        assert_eq!(kind, 1, "authenticate first");
        assert_eq!(payload, SECRET);
        write_test_frame(&mut stream, 128, &[0]);

        let (kind, request) = read_test_frame(&mut stream);
        assert_eq!(kind, victory_metal::shader_translate::KIND_SHADER_TRANSLATE);
        let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(now, Ordering::SeqCst);
        {
            let (lock, signal) = gate;
            let mut guard = lock.lock().unwrap_or_else(|poison| poison.into_inner());
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while in_flight.load(Ordering::SeqCst) < expected {
                let left = deadline.saturating_duration_since(std::time::Instant::now());
                if left.is_zero() {
                    break;
                }
                guard = signal
                    .wait_timeout(guard, left)
                    .unwrap_or_else(|poison| poison.into_inner())
                    .0;
            }
            signal.notify_all();
        }
        let reply = victory_metal::shader_translate::handle_request(&request);
        write_test_frame(
            &mut stream,
            victory_metal::shader_translate::KIND_SHADER_TRANSLATE_REPLY,
            &reply,
        );
        in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    fn read_test_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
        let mut header = [0u8; 5];
        stream.read_exact(&mut header).expect("an envelope");
        let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;
        let mut payload = vec![0u8; len];
        stream.read_exact(&mut payload).expect("a payload");
        (header[0], payload)
    }

    fn write_test_frame(stream: &mut TcpStream, kind: u8, payload: &[u8]) {
        let mut frame = vec![kind];
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        stream.write_all(&frame).expect("a complete frame");
        stream.flush().expect("flushed");
    }

    fn session_to(endpoint: &str) -> ShaderTranslateSession {
        crate::native_metal::client::test_shader_session(endpoint, &SECRET)
            .expect("a test translation handle")
    }

    /// Without a host the pull is unavailable, and the caller translates in the
    /// guest: the fallback is never a refusal.
    #[test]
    fn without_a_host_the_translation_falls_back() {
        set_test_session(None);
        let container = b"DXBC a container".to_vec();
        assert!(matches!(
            translate_standalone(&container, Options::default()),
            HostTranslation::Unavailable(_)
        ));
        assert!(
            translate_linked(&container, None, Options::default())
                .expect("no host is not a refusal")
                .is_none()
        );
    }

    /// A container the translator refuses crosses the channel as the same
    /// refusal text the guest would have cached locally: a refusal is a
    /// translation answer, not a fallback.
    #[test]
    fn a_host_refusal_is_the_translators_own_text() {
        let host = start_host(workers());
        set_test_session(Some(session_to(&host)));
        let container = b"DXBC but not a console container".to_vec();
        let HostTranslation::Refused(reason) = translate_standalone(&container, Options::default())
        else {
            panic!("expected the host's refusal");
        };
        let local = victory_shader::translate::with_used(&container, Options::default())
            .expect_err("the same container refuses locally");
        assert_eq!(reason, local.to_string());
        set_test_session(None);
    }

    /// Translation is concurrent: `workers()` shaders are in flight in the
    /// host's threads at once. A pool that serialized them (or one connection
    /// shared behind one lock) could never satisfy the gate, and the floor is
    /// four so the ARM64 cores are actually used.
    #[test]
    fn translations_run_concurrently_on_the_host() {
        let expected = workers();
        assert!(
            expected >= 4,
            "the pool must use several cores (got {expected})"
        );
        let (host, peak) = start_in_flight_host(expected);
        set_test_session(Some(session_to(&host)));
        let (sender, receiver) = mpsc::channel();
        let mut callers = Vec::new();
        for _ in 0..expected {
            let sender = sender.clone();
            callers.push(thread::spawn(move || {
                let outcome = translate_standalone(b"DXBC a container", Options::default());
                let _ = sender.send(matches!(outcome, HostTranslation::Refused(_)));
            }));
        }
        drop(sender);
        for _ in 0..expected {
            receiver
                .recv_timeout(Duration::from_secs(60))
                .expect("every caller answered");
        }
        for caller in callers {
            caller.join().expect("the caller thread");
        }
        assert_eq!(
            peak.recv_timeout(Duration::from_secs(30))
                .expect("the host's peak"),
            expected,
            "the translations were in flight at once"
        );
        set_test_session(None);
    }

    /// A connection that dies is a fallback, never a refusal: the caller
    /// translates in the guest, and no cache entry records a reason the
    /// translator never stated.
    #[test]
    fn a_broken_connection_falls_back_instead_of_refusing() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        thread::spawn(move || {
            for _ in 0..workers() {
                // Accept and close: the pool must treat it as no answer.
                if let Ok((stream, _)) = listener.accept() {
                    drop(stream);
                }
            }
        });
        set_test_session(Some(session_to(&address.to_string())));
        let outcome = translate_standalone(b"DXBC a container", Options::default());
        assert!(
            matches!(outcome, HostTranslation::Unavailable(_)),
            "a dead connection is not a refusal: {outcome:?}"
        );
        set_test_session(None);
    }

    /// The switch is the A/B control: with `VICTORY_HOST_SHADER_TRANSLATE=0`
    /// the guest translates locally even with a live host, in a child process
    /// because the decision is read once.
    #[test]
    fn the_switch_forces_the_in_guest_translation() {
        const PHASE: &str = "VICTORY_TEST_SHADER_OFFLOAD_PHASE";
        if std::env::var_os(PHASE).is_some() {
            assert!(!offload_wanted(), "the switch must be off in this process");
            assert!(matches!(
                translate_standalone(b"DXBC a container", Options::default()),
                HostTranslation::Unavailable(_)
            ));
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "native_metal::shader_translate::tests::the_switch_forces_the_in_guest_translation",
            ])
            .env(PHASE, "off")
            .env("VICTORY_HOST_SHADER_TRANSLATE", "0")
            .output()
            .expect("the child process runs");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}
