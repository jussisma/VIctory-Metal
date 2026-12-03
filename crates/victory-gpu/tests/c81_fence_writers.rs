//! Cycle 81: a guest-visible fence may not advance before the host's completion
//! page proves the submission it covers retired, and a host page rewrite may
//! not run ahead of the GPU work that still reads those pages.
//!
//! The fake host below is a real Wire v3 session: it authenticates, maps the
//! shared completion page, replies `Ok` to each submission at `commit` time
//! (the reply says nothing about GPU completion, ADR-017) and leaves the page
//! behind until the test publishes it. Three regressions are pinned:
//!
//! 1. a signal recorded while the queue still holds unsent frames is
//!    *deferred*: its sequence is unknown until those frames are carried, so
//!    `GetCompletedValue` must not advance at connect time or on the first
//!    poll;
//! 2. Direct, Compute and Copy queue signals all wait for the page to reach
//!    the submission before them, and an out-of-order poll never lowers a
//!    value the page already proved;
//! 3. a page-mapping copy is ordered behind the submissions the queue already
//!    handed the host, using the same completion page a fence waits on.
//!
//! Run one process at a time: the session queue is process-global.

#![cfg(target_os = "macos")]

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use victory_gpu::native_metal::client::{
    KIND_ACK, KIND_AUTH, KIND_FENCE_PAGE, KIND_SUBMISSION_V3, WireV3Client,
};
use victory_gpu::native_metal::fence_page_guest::GuestFencePage;
use victory_gpu::native_metal::queue::{
    native_queue_install_client, native_queue_reset, poll_native_fence, submit_recorded_batch,
    test_support,
};
use victory_metal::fence_page::FencePageMapping;
use victory_metal::wire::ListIdentity;
use victory_metal::wire_v3::{CommandV3, Present, SubmissionV3};

const SECRET: [u8; 32] = [0x81; 32];
const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const ENVELOPE_LEN: usize = 5;

/// Serialises the tests that install a client in the process-global queue.
fn serialized() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|failure| failure.into_inner())
}

/// A page file this test maps, removed on drop.
struct TempPage(PathBuf);

impl TempPage {
    fn new(label: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "victory-c81-fence-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        // Exactly one mapped page, as the host's registration requires.
        drop(FencePageMapping::open_or_create(&path).expect("a session completion page"));
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn read_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut envelope = [0u8; ENVELOPE_LEN];
    stream.read_exact(&mut envelope).expect("frame header");
    let length = u32::from_le_bytes(envelope[1..].try_into().expect("four bytes")) as usize;
    let mut payload = vec![0u8; length];
    stream.read_exact(&mut payload).expect("frame payload");
    (envelope[0], payload)
}

fn write_frame(stream: &mut TcpStream, kind: u8, payload: &[u8]) {
    let length = u32::try_from(payload.len()).expect("payload fits u32");
    stream.write_all(&[kind]).expect("kind byte");
    stream.write_all(&length.to_le_bytes()).expect("length");
    stream.write_all(payload).expect("payload");
    stream.flush().expect("flush");
}

fn reply_ok(stream: &mut TcpStream, sequence: u32) {
    let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
        sequence,
        status: victory_metal::wire::ReplyStatus::Ok,
    })
    .expect("reply encodes");
    write_frame(stream, KIND_SUBMISSION_V3, &reply);
}

/// One loopback Wire v3 host: authenticate, register the completion page, then
/// answer every submission `Ok` without touching the page.
struct FakeHost {
    endpoint: String,
    handle: Option<JoinHandle<()>>,
}

impl FakeHost {
    fn spawn(ready: mpsc::Sender<()>) -> Self {
        let listener =
            TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("bind loopback");
        let port = listener.local_addr().expect("listener address").port();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept the guest");
            stream
                .set_read_timeout(Some(TEST_TIMEOUT))
                .expect("read timeout");
            let (kind, payload) = read_frame(&mut stream);
            assert_eq!(kind, KIND_AUTH, "the first frame authenticates");
            assert_eq!(payload, SECRET);
            write_frame(&mut stream, KIND_ACK, &[0]);
            let (kind, payload) = read_frame(&mut stream);
            assert_eq!(kind, KIND_FENCE_PAGE, "the guest registers its page");
            assert_eq!(payload.len(), 8);
            write_frame(&mut stream, KIND_ACK, &[0]);
            ready.send(()).expect("the host reports ready");
            loop {
                let mut envelope = [0u8; ENVELOPE_LEN];
                if stream.read_exact(&mut envelope).is_err() {
                    break;
                }
                let length =
                    u32::from_le_bytes(envelope[1..].try_into().expect("four bytes")) as usize;
                let mut payload = vec![0u8; length];
                if stream.read_exact(&mut payload).is_err() {
                    break;
                }
                if envelope[0] != KIND_SUBMISSION_V3 || payload.len() < 10 {
                    break;
                }
                // The envelope's sequence is the session number the reply must
                // echo.
                let sequence = u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]);
                reply_ok(&mut stream, sequence);
            }
        });
        Self {
            endpoint: format!("127.0.0.1:{port}"),
            handle: Some(handle),
        }
    }

    fn connect(&self, page: &Path) -> WireV3Client {
        WireV3Client::connect_with_fence_page(
            &self.endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(page.to_path_buf()),
        )
        .expect("the fake host accepts the session")
    }
}

impl Drop for FakeHost {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn submission() -> SubmissionV3 {
    SubmissionV3 {
        sequence: 0,
        list: None,
        commands: vec![CommandV3::Present(Present {
            surface_id: 7,
            sync_interval: 0,
        })],
    }
}

/// A submission that names `list_id`, so the queue can attach that list's
/// staged bottom-of-pipe writes to its wire sequence.
fn list_submission(list_id: u64) -> SubmissionV3 {
    SubmissionV3 {
        sequence: 0,
        list: Some(ListIdentity {
            list_id,
            list_generation: 1,
        }),
        commands: vec![CommandV3::Present(Present {
            surface_id: 7,
            sync_interval: 0,
        })],
    }
}

#[test]
fn direct_compute_copy_signals_wait_for_the_page() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("kinds");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    let client = host.connect(page.path());
    native_queue_install_client(client);
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    // Direct (0), Compute (2) and Copy (3) queues all reach the guest through
    // the same session queue and the same completion page.
    for (index, (kind, value)) in [(0u32, 10u64), (2, 12), (3, 13)].into_iter().enumerate() {
        // One submission before the signal: its reply returns at `commit` and
        // the page is still behind.
        let dispatch = submit_recorded_batch(&[submission()], 0).expect("the host accepts a frame");
        assert!(matches!(
            dispatch,
            victory_gpu::native_metal::queue::NativeDispatch::Native { .. }
        ));
        let expected_sequence = u64::try_from(index + 1).expect("sequence");
        assert_eq!(
            test_support::last_sequence(),
            expected_sequence,
            "kind {kind}: the submission before the signal is the sequence the fence waits on"
        );

        let fence = test_support::fence_new(0);
        test_support::signal(fence, value);
        assert_eq!(
            test_support::fence_value(fence),
            0,
            "kind {kind}: the signal reached the fence before the page proved its submission"
        );
        assert!(
            test_support::publish_page(page.path(), expected_sequence),
            "the test publishes the completed sequence"
        );
        poll_native_fence();
        assert_eq!(
            test_support::fence_value(fence),
            value,
            "kind {kind}: the signal completes once the page reaches it"
        );
        test_support::fence_release(fence);
    }

    native_queue_reset();
}

#[test]
fn an_out_of_order_poll_cannot_lower_a_proved_value() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("rewind");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    // Sequence 1 is complete; sequence 2 is not.
    submit_recorded_batch(&[submission()], 0).expect("the first frame is accepted");
    assert!(test_support::publish_page(page.path(), 1));
    poll_native_fence();
    submit_recorded_batch(&[submission()], 0).expect("the second frame is accepted");
    assert_eq!(test_support::last_sequence(), 2);

    let fence = test_support::fence_new(0);
    // Two signals behind the same (still running) submission. A poll that
    // retires them out of value order must not lower the first value.
    test_support::signal(fence, 20);
    test_support::signal(fence, 10);
    assert_eq!(test_support::fence_value(fence), 0);

    assert!(test_support::publish_page(page.path(), 2));
    poll_native_fence();
    assert_eq!(
        test_support::fence_value(fence),
        20,
        "a later poll retired a lower signal and rewound a value the page proved"
    );
    test_support::fence_release(fence);
    native_queue_reset();
}

#[test]
fn a_deferred_signal_waits_for_its_unsent_frames() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("deferred");

    // No client yet: the frame is deferred, not refused. A signal recorded now
    // follows work that has not reached the host, so its value must not move.
    let refused = submit_recorded_batch(&[submission()], 0);
    assert!(refused.is_err(), "a disconnected queue defers its frame");
    let fence = test_support::fence_new(0);
    test_support::signal(fence, 5);
    assert_eq!(
        test_support::fence_value(fence),
        0,
        "a signal behind an unsent frame completed before the frame was carried"
    );

    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");
    // Installing the session carries the deferred signal into it; connecting
    // must not publish it.
    assert_eq!(
        test_support::fence_value(fence),
        0,
        "connecting the session completed a signal whose frame was still queued"
    );

    // The next batch flushes the deferred frame and the new one: sequences 1
    // and 2. The signal follows both, so it waits for 2.
    submit_recorded_batch(&[submission()], 0).expect("the queued and new frames are carried");
    assert_eq!(test_support::last_sequence(), 2);
    assert_eq!(test_support::fence_value(fence), 0);

    assert!(test_support::publish_page(page.path(), 1));
    poll_native_fence();
    assert_eq!(
        test_support::fence_value(fence),
        0,
        "the first deferred frame completing is not the signal's sequence"
    );
    assert!(test_support::publish_page(page.path(), 2));
    poll_native_fence();
    assert_eq!(
        test_support::fence_value(fence),
        5,
        "the signal completes once every frame it follows was carried and retired"
    );
    test_support::fence_release(fence);
    native_queue_reset();
}

#[test]
fn a_signal_before_any_submission_completes_at_once() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("idle");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    assert_eq!(
        test_support::last_sequence(),
        0,
        "a new session starts at 0"
    );
    let fence = test_support::fence_new(0);
    test_support::signal(fence, 7);
    assert_eq!(
        test_support::fence_value(fence),
        7,
        "an idle queue's signal covers no work and completes immediately"
    );
    test_support::fence_release(fence);
    native_queue_reset();
}

#[test]
fn a_page_mapping_copy_waits_for_prior_submissions() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("mapping");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    submit_recorded_batch(&[submission()], 0).expect("one frame is accepted");
    assert_eq!(test_support::last_sequence(), 1);

    // The host completes the submission only after the ordering check has
    // started: a check that returned immediately would prove nothing.
    let path = page.path().to_path_buf();
    let publisher = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        GuestFencePage::open(&path)
            .expect("the host's page")
            .publish(1);
    });
    let started = Instant::now();
    assert!(
        test_support::wait_for_last_submission(),
        "the page proves the prior submission retired"
    );
    assert!(
        started.elapsed() >= Duration::from_millis(15),
        "the page-mapping copy ran ahead of the submission it follows"
    );
    publisher.join().expect("publisher");
    native_queue_reset();
}

#[test]
fn the_watcher_retires_a_signal_with_no_further_fence_call() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("watcher");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");
    submit_recorded_batch(&[submission()], 0).expect("one frame is accepted");

    let fence = test_support::fence_new(0);
    test_support::signal(fence, 9);
    assert_eq!(test_support::fence_value(fence), 0);
    victory_gpu::native_metal::queue::ensure_completion_watcher();

    assert!(test_support::publish_page(page.path(), 1));
    let deadline = Instant::now() + Duration::from_secs(3);
    while test_support::fence_value(fence) < 9 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        test_support::fence_value(fence),
        9,
        "the completion watcher must retire a parked signal without another fence call"
    );
    test_support::fence_release(fence);
    native_queue_reset();
}

/// A `Write32BitValueBottomOfPipe` recorded by a native list must not store at
/// record time. It lands once, and only after the shared page proves the wire
/// sequence of the submission the list was executed as.
#[test]
fn a_bottom_of_pipe_write_waits_for_the_page_and_lands_exactly_once() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("writer");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    let list_id = 0xC81_5701;
    let mut word = 0u32;
    let target = std::ptr::from_mut(&mut word) as u64;
    assert!(test_support::defer_write(list_id, target, 0x1234_5678, 4));
    assert_eq!(
        word, 0,
        "recording the write must not store into guest memory"
    );

    let submitted = submit_recorded_batch(&[list_submission(list_id)], 0)
        .expect("the host accepts the list");
    assert!(matches!(
        submitted,
        victory_gpu::native_metal::queue::NativeDispatch::Native { .. }
    ));
    assert_eq!(test_support::last_sequence(), 1);
    assert_eq!(
        word, 0,
        "the host accepted the list at commit; the page has not proved it retired"
    );

    assert!(test_support::publish_page(page.path(), 1));
    poll_native_fence();
    assert_eq!(
        word, 0x1234_5678,
        "the write lands when the page reaches the list's wire sequence"
    );

    // A second poll proves the same completion but must not replay the write.
    word = 0;
    poll_native_fence();
    assert_eq!(word, 0, "a proved sequence's write must not be applied twice");
    native_queue_reset();
}

/// A list reset or released before `ExecuteCommandLists` never ran, so its
/// bottom-of-pipe write must not touch the word even after a later submission
/// completes.
#[test]
fn a_bottom_of_pipe_write_discarded_before_submission_never_lands() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("writer-reset");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    let list_id = 0xC81_5702;
    let mut word = 0u32;
    let target = std::ptr::from_mut(&mut word) as u64;
    assert!(test_support::defer_write(list_id, target, 0xDEAD_BEEF, 4));
    test_support::discard_write(list_id);
    assert!(!test_support::armed_writes());

    submit_recorded_batch(&[list_submission(list_id)], 0).expect("the host accepts the list");
    assert!(test_support::publish_page(page.path(), 1));
    poll_native_fence();
    assert_eq!(
        word, 0,
        "a recording dropped before execution has no write to apply"
    );
    native_queue_reset();
}

/// Writes of separate lists follow their own submission sequences: a page
/// that reached only the first list leaves the second's word untouched.
#[test]
fn bottom_of_pipe_writes_follow_submission_order() {
    let _serial = serialized();
    native_queue_reset();
    let page = TempPage::new("writer-order");
    let (ready_tx, ready_rx) = mpsc::channel();
    let host = FakeHost::spawn(ready_tx);
    native_queue_install_client(host.connect(page.path()));
    ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

    let first_id = 0xC81_5703;
    let second_id = 0xC81_5704;
    let mut first = 0u32;
    let mut second = 0u32;
    let first_target = std::ptr::from_mut(&mut first) as u64;
    let second_target = std::ptr::from_mut(&mut second) as u64;

    assert!(test_support::defer_write(first_id, first_target, 0x1111, 4));
    submit_recorded_batch(&[list_submission(first_id)], 0).expect("the first list is accepted");
    assert_eq!(test_support::last_sequence(), 1);

    assert!(test_support::defer_write(second_id, second_target, 0x2222, 4));
    submit_recorded_batch(&[list_submission(second_id)], 0).expect("the second list is accepted");
    assert_eq!(test_support::last_sequence(), 2);

    assert!(test_support::publish_page(page.path(), 1));
    poll_native_fence();
    assert_eq!(first, 0x1111, "the first list's write follows sequence 1");
    assert_eq!(
        second, 0,
        "the second list's write must not land on the first list's completion"
    );

    assert!(test_support::publish_page(page.path(), 2));
    poll_native_fence();
    assert_eq!(second, 0x2222, "the second write follows sequence 2");
    native_queue_reset();
}
