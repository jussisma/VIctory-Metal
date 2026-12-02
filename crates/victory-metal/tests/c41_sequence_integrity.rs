//! Cycle 41 wave C41B: submission-sequence integrity across a local refusal.
//!
//! The guest used to spend a wire sequence on a submission it then refused
//! locally before sending, so the next submission arrived one ahead of the
//! host's ledger and the host closed the whole session with
//! `submission sequence is not the next expected value`.
//!
//! The guest fix commits a sequence only after the frame encodes (see
//! `NativeQueue::enqueue_with_root_arguments`), so it does not need to send
//! anything. This test pins the host half of the protocol: a *framed* local
//! skip — a zero-command version 3 submission at the expected sequence — is
//! answered with the defined `Ok` reply and counted in `local_refusals`, the
//! session stays open, and the next real submission is accepted. The executor
//! is CPU-only, so no Metal device is touched.
//!
//! It exercises the real loopback session, envelope, reply framing and sequence
//! ledger.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use victory_metal::abi::VmBufferId;
use victory_metal::ipc_host::{
    BatchExecutor, HostError, HostSecret, IpcHost, KIND_ACK, KIND_AUTH, KIND_REGISTER,
    KIND_SUBMISSION_V3, REGISTER_PAYLOAD_LEN, SessionSummary, V3_REQUEST_HEADER_LEN,
    V3_REQUEST_MAGIC,
};
use victory_metal::transport::MetalError;
use victory_metal::wire::{
    self, BufferBinding, Dispatch1d, ListIdentity, Reply, ReplyStatus, Submission,
};
use victory_metal::wire_v3::{self, CommandV3, PROTOCOL_VERSION_V3, SubmissionV3};

const SECRET: [u8; 32] = [0x5a; 32];
const ALLOCATION_ID: u64 = 1;
const BYTES: usize = 4096;
const PIPELINE_ID: u64 = 7;

#[derive(Default)]
struct FakeState {
    next_buffer: u64,
    v2_submissions: Vec<Submission>,
    v3_submissions: Vec<SubmissionV3>,
    v3_executions: u64,
}

struct FakeExecutor {
    state: Arc<Mutex<FakeState>>,
}

impl FakeExecutor {
    fn state(&self) -> MutexGuard<'_, FakeState> {
        self.state.lock().expect("fake state mutex")
    }
}

impl BatchExecutor for FakeExecutor {
    fn page_size(&self) -> Result<u64, MetalError> {
        Ok(4096)
    }

    fn register_window(&self, _ptr: *mut u8, _len: usize) -> Result<VmBufferId, MetalError> {
        let mut state = self.state();
        state.next_buffer += 1;
        Ok(VmBufferId(state.next_buffer))
    }

    fn unregister_window(&self, _id: VmBufferId) -> Result<(), MetalError> {
        Ok(())
    }

    fn submit_batch(
        &self,
        submission: &Submission,
        _allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        self.state().v2_submissions.push(submission.clone());
        Ok(Reply {
            sequence: submission.sequence,
            status: ReplyStatus::Ok,
        })
    }

    fn submit_v3(
        &self,
        submission: &SubmissionV3,
        _allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        let mut state = self.state();
        state.v3_submissions.push(submission.clone());
        state.v3_executions += 1;
        Ok(Reply {
            sequence: submission.sequence,
            status: ReplyStatus::Ok,
        })
    }
}

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "victory-c41-sequence-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).expect("create test dir");
        Self(path)
    }

    fn write_allocation(&self, id: u64, bytes: &[u8]) {
        std::fs::write(self.0.join(format!("{id:016x}.bin")), bytes)
            .expect("write allocation file");
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Server {
    addr: SocketAddr,
    handle: thread::JoinHandle<(Result<SessionSummary, HostError>, IpcHost<FakeExecutor>)>,
}

fn host(dir: &Path, state: Arc<Mutex<FakeState>>) -> IpcHost<FakeExecutor> {
    IpcHost::new(HostSecret::new(SECRET), dir, FakeExecutor { state }).expect("create host")
}

fn start(mut host: IpcHost<FakeExecutor>) -> Server {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind test listener");
    let addr = listener.local_addr().expect("test listener address");
    let handle = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept test peer");
        let result = host.serve_once(stream);
        (result, host)
    });
    Server { addr, handle }
}

fn connect(server: &Server) -> TcpStream {
    let stream = TcpStream::connect(server.addr).expect("connect test peer");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("client read timeout");
    stream
}

fn read_frame(stream: &mut TcpStream) -> Result<Option<(u8, Vec<u8>)>, HostError> {
    let mut header = [0u8; 5];
    let mut filled = 0usize;
    while filled < header.len() {
        match stream.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => return Err(HostError::Protocol("closed inside envelope")),
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;
    let mut payload = vec![0u8; len];
    stream.read_exact(&mut payload)?;
    Ok(Some((header[0], payload)))
}

fn write_frame(stream: &mut TcpStream, kind: u8, payload: &[u8]) -> Result<(), HostError> {
    let mut header = [0u8; 5];
    header[0] = kind;
    header[1..].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(payload)?;
    stream.flush()?;
    Ok(())
}

fn authenticate(client: &mut TcpStream) {
    write_frame(client, KIND_AUTH, &SECRET).expect("send auth");
    assert_eq!(
        read_frame(client).expect("read auth ack"),
        Some((KIND_ACK, vec![0]))
    );
}

fn register(client: &mut TcpStream, id: u64, len: u64) {
    let mut payload = [0u8; REGISTER_PAYLOAD_LEN];
    payload[..8].copy_from_slice(&id.to_le_bytes());
    payload[8..].copy_from_slice(&len.to_le_bytes());
    write_frame(client, KIND_REGISTER, &payload).expect("send register");
    assert_eq!(
        read_frame(client).expect("read register ack"),
        Some((KIND_ACK, vec![0]))
    );
}

fn v3_envelope(submission: &SubmissionV3) -> Vec<u8> {
    let frame = wire_v3::encode_submission_v3(submission).expect("encode v3 submission");
    let mut payload = Vec::with_capacity(V3_REQUEST_HEADER_LEN + frame.len());
    payload.extend_from_slice(&V3_REQUEST_MAGIC);
    payload.extend_from_slice(&PROTOCOL_VERSION_V3.to_le_bytes());
    payload.extend_from_slice(&submission.sequence.to_le_bytes());
    payload.extend_from_slice(&0u16.to_le_bytes());
    payload.extend_from_slice(&(frame.len() as u32).to_le_bytes());
    payload.extend_from_slice(&frame);
    payload
}

fn v3_submission(
    sequence: u32,
    list: Option<ListIdentity>,
    binding: BufferBinding,
) -> SubmissionV3 {
    SubmissionV3 {
        sequence,
        list,
        commands: vec![CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: PIPELINE_ID,
            threads: (BYTES / 4) as u32,
            threads_per_group: 64,
            bindings: vec![binding],
        })],
    }
}

fn full_binding() -> BufferBinding {
    BufferBinding {
        allocation_id: ALLOCATION_ID,
        generation: 1,
        offset: 0,
        length: BYTES as u64,
    }
}

fn read_v3_reply(client: &mut TcpStream) -> Reply {
    let (kind, payload) = read_frame(client)
        .expect("read v3 reply")
        .expect("v3 reply frame");
    assert_eq!(kind, KIND_SUBMISSION_V3);
    wire::decode_reply(&payload).expect("decode v3 reply")
}

fn roundtrip_v3(client: &mut TcpStream, submission: &SubmissionV3) -> Reply {
    write_frame(client, KIND_SUBMISSION_V3, &v3_envelope(submission)).expect("send v3 submission");
    read_v3_reply(client)
}

/// A framed local skip at the expected sequence is answered `Ok`, counted in
/// `local_refusals` and does not close the session; the next real submission is
/// accepted on the same connection.
#[test]
fn a_framed_local_skip_keeps_the_session_open_and_is_counted() {
    let dir = TestDir::new();
    dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
    let state = Arc::new(Mutex::new(FakeState::default()));
    let server = start(host(&dir.0, Arc::clone(&state)));
    let mut client = connect(&server);
    authenticate(&mut client);
    register(&mut client, ALLOCATION_ID, BYTES as u64);

    // The guest refused a frame locally after committing sequence 1: it sends
    // the no-op frame so the host's dense-sequence ledger stays in step.
    let skip = SubmissionV3 {
        sequence: 1,
        list: None,
        commands: Vec::new(),
    };
    assert_eq!(
        roundtrip_v3(&mut client, &skip),
        Reply {
            sequence: 1,
            status: ReplyStatus::Ok,
        },
        "the defined skip reply is Ok for the skipped sequence"
    );
    println!("C41B-SEQUENCE-INTEGRITY host verdict: skip sequence=1 answered Ok");

    // The same connection accepts the next real submission, which carries the
    // sequence immediately after the skip.
    let identity = ListIdentity {
        list_id: 41,
        list_generation: 1,
    };
    let real = v3_submission(2, Some(identity), full_binding());
    assert_eq!(
        roundtrip_v3(&mut client, &real),
        Reply {
            sequence: 2,
            status: ReplyStatus::Ok,
        },
        "the submission after a skip is accepted and the session stays open"
    );
    println!("C41B-SEQUENCE-INTEGRITY host verdict: submission sequence=2 accepted after skip");

    drop(client);
    let (result, host) = server.handle.join().expect("server thread");
    assert_eq!(
        result.expect("the session survives the skip"),
        SessionSummary {
            submissions: 2,
            allocations: 1,
            bytes_mapped: BYTES as u64,
            shader_translations: 0,
        }
    );
    let stats = host.session_stats();
    assert_eq!(stats.local_refusals, 1, "the skip is counted once");
    assert_eq!(
        stats.refused_submissions, 0,
        "a local skip is not a host refusal"
    );
    println!(
        "C41B-SEQUENCE-INTEGRITY host verdict: local_refusals=1 refused_submissions=0"
    );

    let state = state.lock().expect("fake state mutex");
    assert_eq!(
        state.v3_submissions,
        vec![real],
        "only the real submission reached the executor"
    );
    assert_eq!(state.v3_executions, 1, "the skip executed no GPU work");
}
