//! Native queue submission and present under `VICTORY_BACKEND=metal`.
//!
//! Reserved by the orchestrator so the queue/present task owns this file
//! without touching `native_metal/mod.rs`. The contract (ADR-010):
//!
//! * `ExecuteCommandLists` under `VICTORY_BACKEND=metal` takes the Wire v3
//!   submissions a closed title list produced and carries them over IPC in
//!   recorded order;
//! * `Present` hands the produced surface to the host `NativeSwapchain`
//!   (IOSurface) instead of the D3D12 swapchain;
//! * neither path falls back to D3D12/D3DMetal after native submission starts:
//!   an unsupported opcode is an explicit error.
//!
//! # Shape
//!
//! [`NativeQueue`] owns an ordered outbound queue of encoded v3 submissions.
//! It never merges submissions ([`enqueue`](NativeQueue::enqueue) encodes each
//! one with the canonical [`encode_submission_v3`] codec and appends it), and
//! it refuses an empty batch with [`NativeQueueError::Empty`]. It is also the
//! single place a submission sequence is assigned: a frame that carries
//! commands gets the next session-wide sequence exactly once, here, so an
//! empty or dropped stream never leaves a hole in the host's ledger.
//! [`NativeQueue::submit`] sends every queued frame exactly once, in order,
//! and returns the host's reply status; a replayed list's
//! [`ReplyStatus::AlreadyExecuted`] is surfaced, never re-sent. A host refusal
//! (`ExecutionFailed`/`UnknownHandle`) is a spent sequence too: the host
//! answered it and moved on, so the frame is consumed and the refusal is
//! returned as an ordinary reply — a refused pipeline never re-sends its
//! sequence and never desynchronises the next real submission.
//!
//! [`V3Sink`] is the transport seam. [`NativeSink`] starts
//! [`DisconnectedSink`] and becomes [`Live`](NativeSink::Live) on the first
//! submission once `VICTORY_METAL_ENDPOINT` and `VICTORY_METAL_SECRET` are
//! configured ([`WireV3Client`]). With no endpoint the missing transport stays
//! an explicit `E_FAIL` instead of a silent D3D12/D3DMetal fallback.
//!
//! The present half is [`NativePresenter`], which wraps a [`NativeSwapchain`]
//! and the host [`SurfacePresenter`]. The queue entry points look it up with
//! [`present_registered`]; nothing here opens a window or a device (the live
//! sink is the one socket, and only when it is configured).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use victory_metal::wire::{ListIdentity, MAGIC, ReplyStatus, WireError};
use victory_metal::wire_v3::{CommandV3, SubmissionV3, encode_submission_v3};

use crate::backend::GpuBackend;
#[cfg(any(windows, test, target_os = "macos"))]
use crate::native_metal::bindings::{
    self, GuestMapping, GuestRange, GuestRangeResolver, ResolveError,
};
use crate::native_metal::client::{LiveConfig, WireV3Client};
#[cfg(feature = "diagnostics")]
use crate::native_metal::present::guard_native_only;
use crate::native_metal::present::{
    InFlightFrame, NativeSwapchain, PresentError, PresentedSurface, SurfaceFormat, SurfacePresenter,
    present_surface,
};
use crate::native_metal::producer::{self, ProducerError};
use crate::native_metal::telemetry::submit_refusals;
use crate::native_metal::telemetry::StreamedListShare;

/// `E_FAIL`: the refusal code for everything that is not an unsupported
/// operation or an invalid argument.
pub const E_FAIL: i32 = 0x8000_4005_u32 as i32;

/// Why a native queue submission or present was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeQueueError {
    /// No submission carried the list identity the queue was asked to run.
    Empty(&'static str),
    /// The IPC channel is not connected or refused the batch.
    Transport(String),
    /// The host rejected the batch; the message is the host's own.
    Refused(String),
    /// A present was asked for a surface the native swapchain does not own.
    NoSurface(u64),
    /// No native swapchain is installed for the present path.
    NoSwapchain,
    /// The canonical v3 codec refused a submission before it was carried.
    Encode(WireError),
    /// The versioned root-argument plan could not be encoded or framed before
    /// anything was sent. Nothing reached the host, so the frame stays queued.
    Plan(String),
    /// The producer refused a call; the queue surfaces its failure HRESULT.
    Producer(ProducerError),
    /// The native swapchain or its host presenter refused a frame.
    Present(PresentError),
}

impl std::fmt::Display for NativeQueueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty(why) => write!(f, "native queue submission empty: {why}"),
            Self::Transport(why) => write!(f, "native queue transport: {why}"),
            Self::Refused(why) => write!(f, "native queue refused: {why}"),
            Self::NoSurface(id) => write!(f, "native swapchain does not own surface {id}"),
            Self::NoSwapchain => write!(f, "no native swapchain is installed for present"),
            Self::Encode(why) => write!(f, "native queue encode: {why}"),
            Self::Plan(why) => write!(f, "native queue root-argument plan: {why}"),
            Self::Producer(why) => write!(f, "native producer refused: {why}"),
            Self::Present(why) => write!(f, "native present refused: {why}"),
        }
    }
}

impl std::error::Error for NativeQueueError {}

impl From<ProducerError> for NativeQueueError {
    fn from(error: ProducerError) -> Self {
        Self::Producer(error)
    }
}

impl From<PresentError> for NativeQueueError {
    fn from(error: PresentError) -> Self {
        Self::Present(error)
    }
}

impl NativeQueueError {
    /// The HRESULT the guest entry point returns to the title.
    ///
    /// An unsupported producer operation keeps its `E_NOTIMPL`; an empty or
    /// malformed submission is `E_INVALIDARG`; everything else (transport,
    /// host refusal, present) is `E_FAIL`. There is no success fallback: the
    /// title sees the failure instead of a D3D12/D3DMetal path.
    pub const fn hresult(&self) -> crate::object::HRESULT {
        match self {
            Self::Empty(_) => crate::object::E_INVALIDARG,
            Self::Producer(error) => error.hresult(),
            Self::Encode(WireError::ZeroSequence | WireError::UnsupportedVersion(_))
            | Self::Plan(_) => crate::object::E_INVALIDARG,
            _ => E_FAIL,
        }
    }
}

/// Sequence a frame is encoded with before its session sequence is committed.
///
/// The v3 codec only requires a sequence to be nonzero, so a frame encoded with
/// this placeholder proves the whole submission is wire-valid without spending a
/// session sequence on a frame that is refused locally before it is sent.
const PLACEHOLDER_SEQUENCE: u32 = 1;

/// Offset of the sequence field inside an encoded v3 submission frame:
/// magic (4 bytes), protocol version (`u16`) and frame kind (`u16`).
///
/// Only the four sequence bytes differ between the placeholder encode and the
/// committed frame, so the queue rewrites them in place instead of re-encoding.
const V3_FRAME_SEQUENCE_OFFSET: usize = MAGIC.len() + 2 + 2;

/// One encoded submission waiting for the transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboundFrame {
    /// Session sequence assigned when the frame was enqueued.
    pub sequence: u32,
    /// The list that produced it, when the submission names one.
    pub list: Option<ListIdentity>,
    /// Canonical v3 encoded bytes, handed to the sink unchanged.
    pub bytes: Vec<u8>,
    /// Encoded `VRAB` root-argument plan of the recorded arguments.
    ///
    /// Every frame this queue enqueues carries a plan section: an empty plan is
    /// the versioned header alone, never `None`. `None` remains only for a
    /// frame built by an older path that predates the section.
    pub plan: Option<Vec<u8>>,
    /// The first work/handle-bearing command, for a refusal diagnostic.
    pub(crate) probe: Option<RefusalProbe>,
    /// The registration epoch this frame must not overtake, when it selects a
    /// pipeline (see [`crate::native_metal::pso::wait_for_registration_epoch`]).
    pub(crate) required_epoch: Option<u64>,
    /// Bottom-of-pipe writes the recording that produced this frame staged.
    ///
    /// Attached at enqueue, armed with the frame's wire sequence only after
    /// the host answers `Ok`, and applied once the shared completion page
    /// reaches that sequence. A frame that never reaches the host keeps them
    /// (a transport failure requeues the frame unchanged).
    pub(crate) writes: Vec<BottomOfPipeWrite>,
}

/// The first command of a submission that names what the list was doing.
///
/// This is guest-side attribution only: the Wire v3 `UnknownHandle` reply
/// carries no per-handle site, so the queue records the first draw, dispatch,
/// pipeline selection, binding, copy or present command and its exact index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RefusalProbe {
    /// Zero-based index of the command in the submission.
    pub index: u32,
    /// Its wire opcode.
    pub opcode: u16,
    /// Its command class, one of `telemetry::refusal_sites`.
    pub class: &'static str,
}

/// The command class of one command, if it is a work/handle-bearing command.
fn command_class(command: &CommandV3) -> Option<&'static str> {
    use crate::native_metal::telemetry::refusal_sites as sites;
    match command {
        CommandV3::Draw(_)
        | CommandV3::DrawIndexed(_)
        | CommandV3::DrawInstanced(_)
        | CommandV3::DrawIndexedInstanced(_) => Some(sites::DRAW),
        CommandV3::Dispatch1d(_) | CommandV3::Dispatch3d(_) => Some(sites::DISPATCH),
        CommandV3::ExecuteIndirectDraw(_)
        | CommandV3::ExecuteIndirectDrawIndexed(_)
        | CommandV3::ExecuteIndirectDispatch(_)
        | CommandV3::ExecuteIndirectDispatchMesh(_) => Some(sites::INDIRECT),
        CommandV3::SetGraphicsPipeline(_) | CommandV3::SetPipeline(_) => {
            Some(sites::PIPELINE_GRAPHICS)
        }
        CommandV3::SetMeshPipeline(_) => Some(sites::PIPELINE_MESH),
        CommandV3::SetComputePipeline(_) => Some(sites::PIPELINE_COMPUTE),
        CommandV3::SetVertexBuffers(_)
        | CommandV3::SetIndexBuffer(_)
        | CommandV3::SetRootBufferView(_)
        | CommandV3::SetRootConstants(_)
        | CommandV3::SetDescriptorTable(_)
        | CommandV3::BeginRenderPass(_) => Some(sites::BINDING),
        CommandV3::CopyBuffer(_)
        | CommandV3::CopyTexture(_)
        | CommandV3::CopyTextureRegion(_)
        | CommandV3::CopyBufferToTexture(_)
        | CommandV3::CopyTextureToBuffer(_)
        | CommandV3::ResolveSubresource(_) => Some(sites::COPY),
        CommandV3::Present(_) => Some(sites::PRESENT),
        _ => None,
    }
}

/// The first work/handle-bearing command of `commands`, in stream order.
fn first_refusal_probe(commands: &[CommandV3]) -> Option<RefusalProbe> {
    commands
        .iter()
        .enumerate()
        .find_map(|(index, command)| {
            command_class(command).map(|class| RefusalProbe {
                index: u32::try_from(index).unwrap_or(u32::MAX),
                opcode: command.opcode(),
                class,
            })
        })
}

/// Whether any command selects a host pipeline.
fn selects_a_pipeline(commands: &[CommandV3]) -> bool {
    commands.iter().any(|command| {
        matches!(
            command,
            CommandV3::SetGraphicsPipeline(_)
                | CommandV3::SetMeshPipeline(_)
                | CommandV3::SetComputePipeline(_)
                | CommandV3::SetPipeline(_)
        )
    })
}

/// Where the outbound submissions go.
///
/// This crate opens no socket (the `WIRE-V3-HOST-BRIDGE` task owns the host
/// side and its transport): a sink carries one already-encoded v3 frame and
/// answers with the host reply status.
pub trait V3Sink {
    /// Carries one encoded version 3 submission.
    fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError>;

    /// Carries one encoded version 3 submission and its optional encoded
    /// root-argument plan (`VRAB` bytes).
    ///
    /// The plan is a versioned trailing section of the same request; the
    /// submission frame itself is carried unchanged. The default forwards to
    /// [`Self::send`], which is exactly what a transport that predates the plan
    /// does: the frame goes out as before and the host keeps its legacy wire-slot
    /// lookup. The live [`NativeSink`] and [`WireV3Client`] carry the section.
    fn send_with_plan(
        &mut self,
        bytes: &[u8],
        _plan: Option<&[u8]>,
    ) -> Result<ReplyStatus, NativeQueueError> {
        self.send(bytes)
    }

    /// The sequence the current host session stamped on its last answer.
    ///
    /// The host (and its shared completion page) numbers submissions per
    /// session, starting at `1`, so this — not the guest's process-wide
    /// sequence — is what a fence signal waits on. A sink that has no host
    /// session numbers nothing and answers `None`.
    fn last_wire_sequence(&self) -> Option<u32> {
        None
    }

    /// The named reason this sink can no longer carry a submission, if any.
    ///
    /// A terminal sink is refused explicitly on every call; the queue counts
    /// the refusal once instead of once per frame.
    fn terminal_reason(&self) -> Option<&'static str> {
        None
    }
}

/// The sink in place until the IPC bridge lands: every send is an explicit
/// transport error, never a silent fallback.
#[derive(Debug, Default, Clone, Copy)]
pub struct DisconnectedSink;

impl V3Sink for DisconnectedSink {
    fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                bytes = bytes.len(),
                "VICTORY_BACKEND=metal: no Wire v3 host bridge is connected; submissions fail \
                 explicitly (no D3D12/D3DMetal fallback)"
            );
        });
        Err(NativeQueueError::Transport(
            "the Wire v3 host bridge is not connected".to_string(),
        ))
    }
}

/// The session's transport: the explicit stub, or a live Wire v3 client.
///
/// The queue starts [`Disconnected`](Self::Disconnected) so a process without
/// a configured host never opens a socket; [`native_queue_install_client`]
/// (and the lazy connect on the first submission) replaces it with a live
/// [`WireV3Client`]. There is no third state and no other backend.
#[derive(Debug)]
pub enum NativeSink {
    /// No host bridge is connected: every send is an explicit `E_FAIL`.
    Disconnected(DisconnectedSink),
    /// One authenticated Wire v3 session with the ARM64 host.
    Live(WireV3Client),
}

impl NativeSink {
    /// Whether a live host session is installed.
    pub fn is_live(&self) -> bool {
        matches!(self, Self::Live(_))
    }

    /// The live client, when one is installed.
    pub fn client_mut(&mut self) -> Option<&mut WireV3Client> {
        match self {
            Self::Live(client) => Some(client),
            Self::Disconnected(_) => None,
        }
    }

    /// The live client, when one is installed.
    pub fn client(&self) -> Option<&WireV3Client> {
        match self {
            Self::Live(client) => Some(client),
            Self::Disconnected(_) => None,
        }
    }

    /// The host's completed fence, one atomic load when a page is mapped.
    pub fn client_completed_fence(&self) -> Option<u64> {
        self.client().and_then(WireV3Client::completed_fence)
    }
}

impl V3Sink for NativeSink {
    fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
        match self {
            Self::Disconnected(sink) => sink.send(bytes),
            Self::Live(client) => client.send(bytes),
        }
    }

    fn send_with_plan(
        &mut self,
        bytes: &[u8],
        plan: Option<&[u8]>,
    ) -> Result<ReplyStatus, NativeQueueError> {
        match self {
            Self::Disconnected(sink) => sink.send_with_plan(bytes, plan),
            Self::Live(client) => client.send_with_plan(bytes, plan),
        }
    }

    fn last_wire_sequence(&self) -> Option<u32> {
        match self {
            Self::Disconnected(_) => None,
            Self::Live(client) => client.last_wire_sequence(),
        }
    }

    fn terminal_reason(&self) -> Option<&'static str> {
        match self {
            Self::Disconnected(_) => None,
            Self::Live(client) => client.terminal_reason(),
        }
    }
}

/// The ordered outbound queue for one guest session.
///
/// Submissions keep the order a closed list produced them in; nothing is
/// merged, reordered or dropped on success. A transport failure leaves the
/// unsent frames at the front of the queue (the failure is reported, not
/// hidden), while a host reply (a status, including a refusal) is always
/// consumed exactly once and never re-sent.
#[derive(Debug)]
pub struct NativeQueue<S: V3Sink> {
    sink: S,
    outbound: VecDeque<OutboundFrame>,
    sent: u64,
    highest_sequence: u32,
}

impl<S: V3Sink> NativeQueue<S> {
    /// A queue with an empty outbound batch, usable in a `static`.
    pub const fn new(sink: S) -> Self {
        Self {
            sink,
            outbound: VecDeque::new(),
            sent: 0,
            highest_sequence: 0,
        }
    }

    /// The transport.
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// The transport, mutably.
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    /// Encoded submissions waiting for the transport.
    pub fn pending(&self) -> usize {
        self.outbound.len()
    }

    /// Whether nothing is waiting for the transport.
    pub fn is_empty(&self) -> bool {
        self.outbound.is_empty()
    }

    /// Frames handed to the sink and answered so far.
    pub fn sent(&self) -> u64 {
        self.sent
    }

    /// The highest sequence assigned to a frame of this session.
    ///
    /// Sequences are handed out in enqueue order and never reused, so after a
    /// successful [`flush`](Self::flush) this is the sequence of the last
    /// frame handed to the host; the fence path records it.
    pub fn highest_sequence(&self) -> u32 {
        self.highest_sequence
    }

    /// Assigns a sequence and encodes `submissions`, in recorded order.
    ///
    /// This is the transport choke point and the only place a frame takes a
    /// session sequence: a submission that carries no commands is skipped (it
    /// is never handed to the host and consumes nothing), and every other one
    /// gets the next sequence exactly once, through
    /// [`producer::ensure_sequence`]. A submission that already carries a
    /// sequence keeps it (a frame a caller built, or one the queue kept after
    /// a transport failure), so a resend after a transport error never
    /// renumbers. Nothing is coalesced: one [`SubmissionV3`]
    /// becomes one outbound frame, encoded with the canonical v3 codec. An
    /// empty batch is refused with [`NativeQueueError::Empty`].
    ///
    /// Sequences are committed only after the **whole batch** is proven
    /// encodable. Each frame is first encoded against
    /// [`PLACEHOLDER_SEQUENCE`], which spends nothing; once every frame has
    /// encoded, each unassigned frame is given the next session sequence and
    /// only its four sequence bytes are rewritten. A frame that a local encode
    /// or plan refusal rejects therefore consumes no sequence, and since the
    /// batch is all-or-nothing, a refused batch never leaves a partial prefix
    /// or a hole the host's `expected == got` ledger would see.
    pub fn enqueue(&mut self, submissions: &[SubmissionV3]) -> Result<usize, NativeQueueError> {
        self.enqueue_with_root_arguments(submissions, &[])
    }

    /// [`Self::enqueue`] with the root-argument plan each submission recorded.
    ///
    /// `plans` is index-aligned with `submissions`: the plan at index `i`
    /// belongs to the submission at index `i`. Every frame carries a plan
    /// section: a missing or empty plan is encoded as the empty `VRAB` header,
    /// which the host decodes as "no entries", so a batch that binds no root
    /// constant still carries the pipeline's declared plan. A plan the encoder
    /// refuses fails the whole batch with [`NativeQueueError::Plan`] before
    /// anything is queued, so a refused batch never leaves a partial prefix
    /// behind.
    pub fn enqueue_with_root_arguments(
        &mut self,
        submissions: &[SubmissionV3],
        plans: &[&[bindings::RootArgument]],
    ) -> Result<usize, NativeQueueError> {
        self.enqueue_with_root_arguments_and_writes(submissions, plans, Vec::new())
    }

    pub(crate) fn enqueue_with_root_arguments_and_writes(
        &mut self,
        submissions: &[SubmissionV3],
        plans: &[&[bindings::RootArgument]],
        writes: Vec<BottomOfPipeWrite>,
    ) -> Result<usize, NativeQueueError> {
        if submissions.is_empty() {
            return Err(NativeQueueError::Empty(
                "ExecuteCommandLists carried no submission",
            ));
        }
        let mut encoded = Vec::with_capacity(submissions.len());
        // Frames that still need their session sequence, with the index of the
        // frame they belong to. They are committed only after the batch is
        // proven encodable, so a local refusal spends nothing.
        let mut unsequenced: Vec<(usize, SubmissionV3)> = Vec::new();
        // Cycle 54e: one logical list, N submissions. Continuations of a split
        // recording name distinct wire identities, so the batch's frames are
        // grouped back by the recorded identity they were split from and the
        // census is fed only once the batch is fully committed below.
        let mut shares: Vec<StreamedListShare> = Vec::new();
        for (index, submission) in submissions.iter().enumerate() {
            if submission.commands.is_empty() {
                // An empty stream is not a frame: it is never handed to the
                // host and must not consume a sequence the host will never
                // see, or every later frame is a protocol violation.
                continue;
            }
            // Every frame carries a plan section, even when the list recorded no
            // root argument: an empty plan is the seven-byte `VRAB` header, which
            // the host decodes as "plan present, no entries". A frame without the
            // section remains legal for older guests, but this guest never sends
            // one, so a batch that binds no root constant still describes its
            // pipeline's declared root arguments.
            let plan = Some(
                bindings::encode_root_arguments(plans.get(index).copied().unwrap_or(&[]))
                    .map_err(|error| NativeQueueError::Plan(error.to_string()))?,
            );
            // Encode against a placeholder sequence first. This proves the
            // whole submission is wire-valid without spending a session
            // sequence: a local encode refusal below returns before any
            // sequence is committed, so the host's ledger never sees a hole.
            let needs_sequence = submission.sequence == producer::UNASSIGNED_SEQUENCE;
            let mut candidate = submission.clone();
            if needs_sequence {
                candidate.sequence = PLACEHOLDER_SEQUENCE;
            }
            let bytes = encode_submission_v3(&candidate).map_err(NativeQueueError::Encode)?;
            // A frame that selects a pipeline may not overtake a registration
            // that was already in flight when it was enqueued. The requirement
            // is the epoch every such registration settles at.
            // Cycle 76: no frame waits on a registration. A list can only name
            // a host pipeline id the host already answered (the bind path
            // installs the id after the kind 129 reply, and the host replies
            // after the pipeline is in its registry), so a frame can never
            // depend on a registration still in flight on another thread.
            // `c76-armed1` measured the guard: the submit thread spent a 26.9 s
            // world-load gap inside 443 submissions (about 84 ms each, no CPU)
            // waiting on other recording threads' first-bind registrations,
            // and the title came within 5 s of its no-present watchdog.
            let required_epoch: Option<u64> = None;
            let frame_index = encoded.len();
            if let Some(list) = candidate.list {
                let (logical, _part) = producer::logical_list_identity(list);
                let commands = u64::try_from(candidate.commands.len()).unwrap_or(u64::MAX);
                match shares.iter_mut().find(|share| share.logical == logical) {
                    Some(share) => {
                        share.submissions = share.submissions.saturating_add(1);
                        share.commands = share.commands.saturating_add(commands);
                    }
                    None => shares.push(StreamedListShare {
                        logical,
                        submissions: 1,
                        commands,
                    }),
                }
            }
            encoded.push(OutboundFrame {
                sequence: candidate.sequence,
                list: candidate.list,
                bytes,
                plan,
                probe: first_refusal_probe(&candidate.commands),
                required_epoch,
                writes: Vec::new(),
            });
            if needs_sequence {
                unsequenced.push((frame_index, candidate));
            }
        }
        // Every frame encoded: commit exactly one session sequence per frame
        // that still needs one, in recorded order. The frame was encoded with
        // the placeholder, so only its sequence bytes change; re-encoding is
        // unnecessary and the canonical codec accepts any nonzero sequence.
        for (frame_index, mut frame) in unsequenced {
            frame.sequence = producer::UNASSIGNED_SEQUENCE;
            let sequence = producer::ensure_sequence(&mut frame)?;
            let bytes = &mut encoded[frame_index].bytes;
            bytes[V3_FRAME_SEQUENCE_OFFSET..V3_FRAME_SEQUENCE_OFFSET + 4]
                .copy_from_slice(&sequence.to_le_bytes());
            encoded[frame_index].sequence = sequence;
        }
        for frame in &encoded {
            self.highest_sequence = self.highest_sequence.max(frame.sequence);
        }
        crate::native_metal::telemetry::note_streamed_batch(&shares);
        // The whole batch is proven encodable; the writes its last frames
        // carry now travel with them. A frame kept by a transport failure
        // keeps them for the retry.
        attach_staged_writes_to_frames(&mut encoded);
        if !writes.is_empty()
            && let Some(last) = encoded.last_mut()
        {
            last.writes.extend(writes);
        }
        let count = encoded.len();
        self.outbound.extend(encoded);
        Ok(count)
    }

    /// Sends every queued frame in order, exactly once.
    ///
    /// Returns one host status per frame, in send order. A **transport error**
    /// stops the pump and leaves the failed frame (and everything behind it)
    /// queued, because the host never saw it: the next flush carries the same
    /// sequences again, once. A **host refusal**
    /// ([`NativeQueueError::Refused`]: `ExecutionFailed` or `UnknownHandle`)
    /// is not a transport failure: the host answered the frame and advanced
    /// its ledger past that sequence, so the frame is consumed here and is
    /// never re-sent. The remaining frames are still in sequence and keep
    /// going out; the first refusal is returned to the caller after the pump
    /// drains, so a refused frame can never leave the host expecting a
    /// sequence the guest will not send.
    pub fn flush(&mut self) -> Result<Vec<ReplyStatus>, NativeQueueError> {
        let mut statuses = Vec::with_capacity(self.outbound.len());
        let mut refusal = None;
        while let Some(mut frame) = self.outbound.pop_front() {
            // A frame that selects a pipeline waits on the registration epoch
            // it observed at enqueue: it never reaches the render socket ahead
            // of a registration that was already in flight. The guest is
            // synchronous today (no list can name an id before the kind 129
            // reply), so this is the invariant guard, not a reordering.
            if let Some(required) = frame.required_epoch {
                #[cfg(test)]
                flush_reached_pipeline_wait();
                crate::native_metal::pso::wait_for_registration_epoch(required);
            }
            match self.sink.send_with_plan(&frame.bytes, frame.plan.as_deref()) {
                Ok(ReplyStatus::UnknownHandle) => {
                    self.sent += 1;
                    note_refused_site(&frame, None);
                    statuses.push(ReplyStatus::UnknownHandle);
                }
                Ok(status) => {
                    self.sent += 1;
                    // Only `Ok` proves the host executed this frame. The wire
                    // sequence it answered with is what the completion page
                    // will publish, so the frame's bottom-of-pipe writes are
                    // armed against exactly that value.
                    if status == ReplyStatus::Ok {
                        arm_frame_writes(&mut frame, self.sink.last_wire_sequence());
                    }
                    statuses.push(status);
                }
                Err(error) => match &error {
                    NativeQueueError::Refused(reason) => {
                        // The host consumed the sequence and wrote a reply. The
                        // frame is spent: keeping it would re-send an already
                        // consumed sequence and poison the session.
                        self.sent += 1;
                        if is_unknown_handle_refusal(reason) {
                            note_refused_site(&frame, Some(reason.as_str()));
                        }
                        refusal.get_or_insert(error);
                    }
                    _ => {
                        self.outbound.push_front(frame);
                        return Err(error);
                    }
                },
            }
        }
        match refusal {
            // The statuses of the frames behind a refusal are still consumed;
            // the refusal is what the caller must see.
            Some(error) => Err(error),
            None => Ok(statuses),
        }
    }

    /// Queues one closed list's submissions and sends them in recorded order.
    ///
    /// Returns the batch's host reply: the first status that is not
    /// [`ReplyStatus::Ok`] when the host answered with a status, or the host's
    /// [`NativeQueueError::Refused`] when it answered `ExecutionFailed` /
    /// `UnknownHandle`. A replayed list's `AlreadyExecuted` is therefore
    /// surfaced; the frame is not sent a second time. A refused frame is
    /// consumed the same way: its refusal is returned to the caller and its
    /// sequence is spent, so the next frame takes the next sequence with no
    /// hole.
    pub fn submit(
        &mut self,
        submissions: &[SubmissionV3],
    ) -> Result<ReplyStatus, NativeQueueError> {
        self.submit_measured(submissions)
            .map(|(status, _timing)| status)
    }

    /// [`Self::submit`] with each submission's root-argument plan.
    ///
    /// The reply rule is identical; the plan is encoded at enqueue and carried
    /// beside the unchanged frame.
    pub fn submit_with_root_arguments(
        &mut self,
        submissions: &[SubmissionV3],
        plans: &[&[bindings::RootArgument]],
    ) -> Result<ReplyStatus, NativeQueueError> {
        self.submit_measured_with_root_arguments(submissions, plans)
            .map(|(status, _timing)| status)
    }

    /// [`Self::submit`], also reporting where the batch spent its time.
    ///
    /// The reply rule is identical (the first status that is not `Ok`, else
    /// `Ok`): encoding and the transport pump are timed separately so the
    /// frame telemetry can attribute them, and nothing about ordering,
    /// coalescing or the retry rule changes.
    pub fn submit_measured(
        &mut self,
        submissions: &[SubmissionV3],
    ) -> Result<(ReplyStatus, SubmitTiming), NativeQueueError> {
        self.submit_measured_with_root_arguments(submissions, &[])
    }

    /// [`Self::submit_measured`] with each submission's root-argument plan.
    pub fn submit_measured_with_root_arguments(
        &mut self,
        submissions: &[SubmissionV3],
        plans: &[&[bindings::RootArgument]],
    ) -> Result<(ReplyStatus, SubmitTiming), NativeQueueError> {
        self.submit_measured_with_root_arguments_and_writes(submissions, plans, Vec::new())
    }

    pub(crate) fn submit_measured_with_root_arguments_and_writes(
        &mut self,
        submissions: &[SubmissionV3],
        plans: &[&[bindings::RootArgument]],
        writes: Vec<BottomOfPipeWrite>,
    ) -> Result<(ReplyStatus, SubmitTiming), NativeQueueError> {
        let started = Instant::now();
        self.enqueue_with_root_arguments_and_writes(submissions, plans, writes)?;
        let encode_us = micros(started.elapsed());

        let started = Instant::now();
        let statuses = self.flush()?;
        let submit_us = micros(started.elapsed());

        let status = statuses
            .into_iter()
            .find(|status| *status != ReplyStatus::Ok)
            .unwrap_or(ReplyStatus::Ok);
        Ok((
            status,
            SubmitTiming {
                encode_us,
                submit_us,
            },
        ))
    }

    /// Installs `sink`, dropping every unsent frame and the sent counter.
    ///
    /// This is session teardown and test isolation, never the submission path:
    /// the live path reports a refused batch and leaves its frames queued
    /// ([`Self::flush`]).
    pub fn reset(&mut self, sink: S) {
        self.sink = sink;
        self.outbound.clear();
        self.sent = 0;
    }
}

/// A test hook: a sender notified when a flush reaches a pipeline-epoch wait.
///
/// The barrier is observed, not guessed at: a test registers a channel and
/// waits for the notification before completing the in-flight registration, so
/// the ordering proof does not depend on thread scheduling.
#[cfg(test)]
static PIPELINE_WAIT_NOTIFY: std::sync::Mutex<Option<std::sync::mpsc::Sender<()>>> =
    std::sync::Mutex::new(None);

/// Installs (or clears) the pipeline-wait notification channel.
#[cfg(test)]
pub(crate) fn notify_on_pipeline_wait(sender: Option<std::sync::mpsc::Sender<()>>) {
    *PIPELINE_WAIT_NOTIFY
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = sender;
}

#[cfg(test)]
fn flush_reached_pipeline_wait() {
    if let Some(sender) = PIPELINE_WAIT_NOTIFY
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .as_ref()
    {
        let _ = sender.send(());
    }
}

/// Whether a host refusal text names `UnknownHandle`.
///
/// The Wire v3 reply status is not carried on [`NativeQueueError::Refused`]
/// (only the formatted reason is), so the client's stable `Debug` spelling is
/// the signal. `ExecutionFailed` refusals are not recorded as site details.
fn is_unknown_handle_refusal(reason: &str) -> bool {
    reason.contains("answered UnknownHandle")
}

/// Records one refused frame's guest-side site and logs its stable line.
///
/// `reason` is the host text when the transport carried it; an `UnknownHandle`
/// reply has no trailer, so the record says that by keeping the reason empty.
///
/// A frame that is a continuation of a split list names a virtual list id on
/// the wire (see [`crate::native_metal::producer`]); the record reports the
/// *logical* list it was split from so a refusal still reads "list 92", and the
/// part index keeps the continuation distinguishable.
fn note_refused_site(frame: &OutboundFrame, reason: Option<&str>) {
    use crate::native_metal::telemetry::{self, SubmitRefusalSite, refusal_sites};

    let probe = frame.probe;
    let list = frame
        .list
        .map(crate::native_metal::producer::logical_list_identity);
    let site = SubmitRefusalSite {
        sequence: frame.sequence,
        list_id: list.map_or(0, |(logical, _)| logical.list_id),
        list_generation: list.map_or(0, |(logical, _)| logical.list_generation),
        list_part: list.map_or(0, |(_, part)| part),
        command_index: probe.map(|probe| probe.index),
        opcode: probe.map(|probe| probe.opcode),
        class: probe.map_or(refusal_sites::UNCLASSIFIED, |probe| probe.class),
        reason: reason.unwrap_or_default().to_string(),
        registration_epoch: crate::native_metal::pso::registration_epoch(),
    };
    let record = telemetry::note_submit_refusal_site(site);
    tracing::warn!("{}", telemetry::refusal_site_line(&record));
}

/// Where one submission batch spent its guest-side time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubmitTiming {
    /// Canonical v3 encoding of the batch, in microseconds.
    pub encode_us: u64,
    /// Handing every frame to the sink, in microseconds.
    pub submit_us: u64,
}

fn micros(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX)
}

/// The host-supplied refusal detail, when the transport carried one.
///
/// The live Wire v3 client puts the host's own text into
/// [`NativeQueueError::Refused`]. The reply frame itself is a fixed status-only
/// payload, so this is where a host reason enters the guest; a transport error
/// has its own text but no host reason.
pub(crate) fn refusal_detail(error: &NativeQueueError) -> Option<&str> {
    match error {
        NativeQueueError::Refused(reason) if !reason.is_empty() => Some(reason.as_str()),
        _ => None,
    }
}

/// The single line the guest logs when a native submission is refused.
///
/// This is deliberately built from [`refusal_detail`] so a host reason is never
/// dropped on the floor between the client and the `native queue refused:`
/// warning.
pub(crate) fn refusal_warning(error: &NativeQueueError) -> String {
    match refusal_detail(error) {
        Some(reason) => format!("native queue refused: {reason}"),
        None => error.to_string(),
    }
}

/// Whether a failed send is a host/GPU refusal, which the refusal counter
/// records. Every failed submission is counted; this predicate is the explicit
/// classification the warning uses to distinguish a host reason from a
/// transport failure.
pub(crate) fn counts_as_refused_submission(error: &NativeQueueError) -> bool {
    matches!(error, NativeQueueError::Refused(_))
}

/// What one `ExecuteCommandLists` batch did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeDispatch {
    /// The backend is D3D12: the host path runs and this queue is untouched.
    Host,
    /// The batch went over the native queue in recorded order.
    Native {
        /// Host reply status for the batch.
        status: ReplyStatus,
        /// Submissions carried by the batch.
        submissions: usize,
    },
}

/// Routes one `ExecuteCommandLists` batch by backend.
///
/// D3D12 leaves the native queue completely untouched (not even a sink call);
/// Metal encodes and carries the batch in recorded order. This is the only
/// place the batch decides between the two paths, and it never falls back.
pub fn dispatch<S: V3Sink>(
    backend: GpuBackend,
    queue: &mut NativeQueue<S>,
    submissions: &[SubmissionV3],
) -> Result<NativeDispatch, NativeQueueError> {
    dispatch_measured(backend, queue, submissions).map(|(dispatch, _timing)| dispatch)
}

/// [`dispatch`] with each submission's root-argument plan.
pub fn dispatch_with_root_arguments<S: V3Sink>(
    backend: GpuBackend,
    queue: &mut NativeQueue<S>,
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
) -> Result<NativeDispatch, NativeQueueError> {
    dispatch_measured_with_root_arguments(backend, queue, submissions, plans)
        .map(|(dispatch, _timing)| dispatch)
}

/// [`dispatch`], also reporting the batch's timing when it went native.
///
/// The D3D12 branch returns `None` and touches neither the queue nor the
/// telemetry; only the Metal branch reports a [`SubmitTiming`], which is what
/// the frame telemetry records.
pub fn dispatch_measured<S: V3Sink>(
    backend: GpuBackend,
    queue: &mut NativeQueue<S>,
    submissions: &[SubmissionV3],
) -> Result<(NativeDispatch, Option<SubmitTiming>), NativeQueueError> {
    dispatch_measured_with_root_arguments(backend, queue, submissions, &[])
}

/// [`dispatch_measured`] with each submission's root-argument plan.
pub fn dispatch_measured_with_root_arguments<S: V3Sink>(
    backend: GpuBackend,
    queue: &mut NativeQueue<S>,
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
) -> Result<(NativeDispatch, Option<SubmitTiming>), NativeQueueError> {
    dispatch_measured_with_root_arguments_and_writes(backend, queue, submissions, plans, Vec::new())
}

#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn dispatch_measured_with_root_arguments_and_writes<S: V3Sink>(
    backend: GpuBackend,
    queue: &mut NativeQueue<S>,
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
    writes: Vec<BottomOfPipeWrite>,
) -> Result<(NativeDispatch, Option<SubmitTiming>), NativeQueueError> {
    match backend {
        GpuBackend::D3d12 => Ok((NativeDispatch::Host, None)),
        GpuBackend::Metal => {
            let (status, timing) =
                queue.submit_measured_with_root_arguments_and_writes(submissions, plans, writes)?;
            Ok((
                NativeDispatch::Native {
                    status,
                    submissions: submissions.len(),
                },
                Some(timing),
            ))
        }
    }
}

/// The last submission sequence handed to the host in this session.
static LAST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Guest backing tokens (descriptor-table leases and resolved pins) held until
/// the host's completion page reaches the submission that recorded them.
///
/// The version-3 reply is written after `commit`, not after GPU completion
/// (ADR-017), so a list that resets or is released as soon as
/// `ExecuteCommandLists` returns must not retire its backing yet: the page is
/// the only proof the GPU finished reading it.
#[cfg(any(windows, test, target_os = "macos"))]
static RETAINED: std::sync::Mutex<crate::hold::RetainedPins> =
    std::sync::Mutex::new(crate::hold::RetainedPins::new());

#[cfg(any(windows, test, target_os = "macos"))]
fn retained() -> std::sync::MutexGuard<'static, crate::hold::RetainedPins> {
    RETAINED.lock().unwrap_or_else(|error| error.into_inner())
}

/// Retires guest backing tokens the completion page proved safe.
///
/// Leases in the list's retained words are released here, after the completion
/// that ran the list, so an evicted table's pins go exactly when the last list
/// naming them is done.
#[cfg(any(windows, test, target_os = "macos"))]
fn retire_backing(words: Vec<u64>) {
    if words.is_empty() {
        return;
    }
    let tokens = crate::native_metal::table_cache::split_retained(words);
    if let Some(resolver) = crate::native_metal::bindings::resolver() {
        crate::native_metal::bindings::retire_all(&*resolver, &tokens);
    }
}

/// Holds a finished list's retained words until `sequence` completes.
///
/// A word batch the page already covers is retired immediately, so a late
/// reset can never pin backing behind a future completion.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn hold_retained(sequence: u64, words: &[u64]) {
    if words.is_empty() {
        return;
    }
    let covered = retained().push(sequence, words);
    retire_backing(covered);
}

/// [`hold_retained`] behind the newest submission the guest handed the host.
///
/// Conservative by construction: the list was recorded and submitted before it
/// was reset or released, so waiting on the newest global sequence waits at
/// least as long as waiting on the list's own submission.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn hold_retained_after_last(words: &[u64]) {
    hold_retained(LAST_SEQUENCE.load(Ordering::Acquire), words);
}

/// Releases every held batch the completion watermark covers.
#[cfg(any(windows, test, target_os = "macos"))]
fn drain_retained(completed: u64) {
    let words = retained().drain_upto(completed);
    retire_backing(words);
}

/// Releases everything held for a session that ended: no live command buffer of
/// that session can still read the backing.
#[cfg(any(windows, test, target_os = "macos"))]
fn release_retained_on_restart() {
    let words = retained().clear();
    retire_backing(words);
}

/// Bounded wait a guest `ID3D12CommandQueue::Wait` may spend holding its
/// submission until the shared page proves the waited value.
///
/// A queue wait is a real dependency: submitting the work that follows it
/// while the waited GPU work is unfinished is exactly how a guest buffer is
/// read after it was overwritten. The wait only blocks when the fence has not
/// been reached, and it is bounded so a lost completion channel surfaces as a
/// counted diagnostic instead of an unbounded stall on the submit thread.
const NATIVE_QUEUE_WAIT_TIMEOUT: Duration = Duration::from_secs(10);
/// Poll interval of a queue wait: a sleep, never a busy spin.
const NATIVE_QUEUE_WAIT_POLL: Duration = Duration::from_micros(250);

/// Queue waits that had to block until the shared page caught up.
static NATIVE_QUEUE_WAITS: AtomicU64 = AtomicU64::new(0);
/// Queue waits that reached [`NATIVE_QUEUE_WAIT_TIMEOUT`] without the value.
static NATIVE_QUEUE_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
/// Longest observed queue wait, microseconds.
static NATIVE_QUEUE_WAIT_MICROS_MAX: AtomicU64 = AtomicU64::new(0);
/// Polls that had to hold a signal because a live session has no shared page.
static COMPLETION_CHANNEL_ABSENT_POLLS: AtomicU64 = AtomicU64::new(0);
/// Signals held (across those polls) rather than retired at CPU reply time.
static COMPLETION_CHANNEL_ABSENT_SIGNALS: AtomicU64 = AtomicU64::new(0);
/// Set after the first named warning for an absent completion channel.
static COMPLETION_CHANNEL_ABSENT_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Successful submissions that polled the shared page before returning, so a
/// completion observed during the submission retires without waiting for the
/// title's next fence call.
static POST_SUBMIT_POLLS: AtomicU64 = AtomicU64::new(0);

/// A signal recorded while the queue still held unsent frames.
///
/// Its session sequence is not known yet: the frames it follows have not been
/// numbered by the host. It is resolved to the session's newest sequence once
/// every frame queued at or before it has actually been carried.
const DEFERRED_SEQUENCE: u64 = u64::MAX;

/// A fence signal waiting for the host to complete `sequence`.
#[derive(Debug)]
struct PendingSignal {
    fence: usize,
    value: u64,
    sequence: u64,
    /// Frames the queue had admitted (sent + still outbound) when the signal
    /// was recorded. A deferred signal resolves once `sent` reaches it, so a
    /// transport failure that leaves some of its frames queued can never
    /// resolve it too early.
    after_frame: u64,
}

impl Drop for PendingSignal {
    fn drop(&mut self) {
        crate::fence::let_go(self.fence as crate::object::This);
    }
}

/// Fence signals whose host submission has not completed yet.
#[cfg(any(windows, test, target_os = "macos"))]
fn pending_signals() -> std::sync::MutexGuard<'static, Vec<PendingSignal>> {
    static PENDING: std::sync::Mutex<Vec<PendingSignal>> = std::sync::Mutex::new(Vec::new());
    PENDING.lock().unwrap_or_else(|error| error.into_inner())
}

/// One bottom-of-pipe write a native list recorded.
///
/// D3D12's `Write32/64BitValueBottomOfPipeX` runs when the command list has
/// run, not when it is recorded. The host D3D12 path keeps the write on its
/// list and performs it after execution; the native path stages it here until
/// the shared completion page proves the submission it follows retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BottomOfPipeWrite {
    /// Guest address (unified memory with the host).
    pub(crate) address: u64,
    /// What to store, resolved when the write executes.
    pub(crate) what: crate::queue::Written,
    /// 4 or 8 bytes.
    pub(crate) bytes: usize,
}

/// Writes recorded by a list generation and not yet attached to a submission
/// sequence, keyed by the list's producer identity (never zero).
///
/// Keying by list identity makes `Reset`/`Release` before submission a plain
/// discard: a recording that never reached `ExecuteCommandLists` leaves the
/// guest word untouched, exactly as a command list that never ran would.
#[cfg(any(windows, test, target_os = "macos"))]
fn staged_writes() -> std::sync::MutexGuard<'static, BTreeMap<u64, Vec<BottomOfPipeWrite>>> {
    static STAGED: std::sync::Mutex<BTreeMap<u64, Vec<BottomOfPipeWrite>>> =
        std::sync::Mutex::new(BTreeMap::new());
    STAGED.lock().unwrap_or_else(|error| error.into_inner())
}

/// Writes attached to the wire sequence of the submission they follow,
/// applied once the shared completion page reaches that sequence.
#[cfg(any(windows, test, target_os = "macos"))]
fn armed_writes() -> std::sync::MutexGuard<'static, BTreeMap<u64, Vec<BottomOfPipeWrite>>> {
    static ARMED: std::sync::Mutex<BTreeMap<u64, Vec<BottomOfPipeWrite>>> =
        std::sync::Mutex::new(BTreeMap::new());
    ARMED.lock().unwrap_or_else(|error| error.into_inner())
}

/// Stages one bottom-of-pipe write for `list_id`, in record order.
///
/// Returns `false` when the caller must not defer (no list identity or a null
/// address), so the existing immediate-write fallback stays in charge.
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) fn defer_native_write(
    list_id: u64,
    address: u64,
    what: crate::queue::Written,
    bytes: usize,
) -> bool {
    if list_id == 0 || address == 0 || (bytes != 4 && bytes != 8) {
        return false;
    }
    staged_writes()
        .entry(list_id)
        .or_default()
        .push(BottomOfPipeWrite {
            address,
            what,
            bytes,
        });
    true
}

/// Drops the writes a list generation recorded but never submitted.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn discard_native_writes(list_id: u64) {
    let _ = staged_writes().remove(&list_id);
}

/// The distinct logical list identities a batch names.
#[cfg(any(windows, test, target_os = "macos"))]
fn batch_list_ids(submissions: &[SubmissionV3]) -> Vec<u64> {
    let mut ids = Vec::new();
    for submission in submissions {
        let Some(identity) = submission.list else {
            continue;
        };
        let id = producer::logical_list_identity(identity).0.list_id;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// Attaches each staged write to the last frame of the list that recorded it.
///
/// A streamed recording becomes several frames with distinct continuation
/// identities; the bottom-of-pipe write belongs after the last of them, so it
/// is carried by that frame and armed with *its* wire sequence when the host
/// answers. A frame kept by a transport failure keeps its writes and arms them
/// on the retry, which is what a deferred list needs.
#[cfg(any(windows, test, target_os = "macos"))]
fn attach_staged_writes_to_frames(frames: &mut [OutboundFrame]) {
    let mut staged = staged_writes();
    if staged.is_empty() || frames.is_empty() {
        return;
    }
    let mut last: BTreeMap<u64, usize> = BTreeMap::new();
    for (index, frame) in frames.iter().enumerate() {
        if let Some(list) = frame.list {
            let id = producer::logical_list_identity(list).0.list_id;
            last.insert(id, index);
        }
    }
    for (id, index) in last {
        if let Some(writes) = staged.remove(&id) {
            frames[index].writes.extend(writes);
        }
    }
}

/// Drops staged writes for a batch the host did not execute.
///
/// A refusal or transport failure means the list never ran, so its
/// bottom-of-pipe write must not be invented later.
#[cfg(any(windows, test, target_os = "macos"))]
fn discard_batch_native_writes(submissions: &[SubmissionV3]) {
    let ids = batch_list_ids(submissions);
    if ids.is_empty() {
        return;
    }
    let mut staged = staged_writes();
    for id in ids {
        staged.remove(&id);
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
fn apply_bottom_of_pipe_writes(writes: Vec<BottomOfPipeWrite>) {
    for write in writes {
        if write.address != 0 {
            write.what.write(write.address as *mut u8, write.bytes);
            // C81: a bottom-of-pipe store into a watched block tail is
            // named by the sequence that proved the list retired.
            crate::descriptor::tail_watch::note_write(
                "write_buffer_immediate",
                write.address,
                write.bytes as u64,
            );
        }
    }
}

/// Applies the writes whose submission the completion page proved.
///
/// `completed` is the same contiguous value [`poll_native_fence`] retires
/// signals with. Sequence order (then record order within a sequence) is
/// application order, and each entry is removed before it runs, so a write
/// lands exactly once even when several polls observe the same completion.
#[cfg(any(windows, test, target_os = "macos"))]
fn apply_native_writes(completed: u64) {
    let mut armed = armed_writes();
    if armed.is_empty() {
        return;
    }
    let ready: Vec<u64> = armed.range(..=completed).map(|(&sequence, _)| sequence).collect();
    for sequence in ready {
        if let Some(writes) = armed.remove(&sequence) {
            apply_bottom_of_pipe_writes(writes);
        }
    }
}

/// Arms the frame's writes at the wire sequence the host executed it as.
fn arm_frame_writes(frame: &mut OutboundFrame, wire_sequence: Option<u32>) {
    if frame.writes.is_empty() {
        return;
    }
    let Some(wire) = wire_sequence else {
        return;
    };
    if wire == 0 {
        return;
    }
    let writes = std::mem::take(&mut frame.writes);
    armed_writes()
        .entry(u64::from(wire))
        .or_default()
        .extend(writes);
}

/// Drops writes attached to a session that no longer exists.
#[cfg(any(windows, test, target_os = "macos"))]
fn discard_armed_native_writes() -> usize {
    let mut armed = armed_writes();
    let discarded: usize = armed.values().map(Vec::len).sum();
    armed.clear();
    discarded
}

/// Whether a submitted list's bottom-of-pipe write still needs the page.
#[cfg(any(windows, test, target_os = "macos"))]
fn has_armed_native_writes() -> bool {
    !armed_writes().is_empty()
}

/// Records a queue `Signal` and completes it as soon as the host has run the
/// submission it follows.
///
/// With a shared page the value moves only once `completed_fence` has reached
/// the sequence submitted before the signal: this is the zero-IPC path ADR-019
/// asks for, and `GetCompletedValue` never waits.
///
/// With **no** page and a live host the signal stays pending instead: the
/// kind 5 reply is written after `commit`, not after completion (ADR-017), so
/// it cannot retire a fence. Only a disconnected session (no host work at all)
/// completes immediately. See [`poll_native_fence`].
/// Records a pending signal without polling (tests only): proves the watcher,
/// not the caller, retires it.
#[cfg(test)]
fn signal_native_for_test_without_poll(fence: crate::object::This, value: u64) {
    let sequence = LAST_SEQUENCE.load(Ordering::Acquire);
    pending_signals().push(PendingSignal {
        fence: fence as usize,
        value,
        sequence,
        after_frame: 0,
    });
}

/// Records a queue `Signal`.
///
/// The signal covers every submission the queue has admitted at this point.
/// When those frames are already with the host, the newest submitted sequence
/// is the value to wait on. When the queue still holds unsent frames (a
/// session that is not connected yet, or a transport failure that requeued
/// them), the signal is *deferred*: its sequence is not known until those
/// frames are carried, so publishing the newest sequence now would tell the
/// title the work retired before it even reached the host.
#[cfg(any(windows, test, target_os = "macos"))]
struct NativeHeldState {
    held: crate::hold::Held<producer::NativeSegment>,
    in_flight: Vec<usize>,
}

#[cfg(any(windows, test, target_os = "macos"))]
impl NativeHeldState {
    const fn new() -> Self {
        Self {
            held: crate::hold::Held::new(),
            in_flight: Vec::new(),
        }
    }

    fn is_busy(&self, queue_id: usize) -> bool {
        self.held.holds_work(queue_id) || self.in_flight.contains(&queue_id)
    }

    fn is_empty(&self) -> bool {
        self.held.is_empty() && self.in_flight.is_empty()
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
static NATIVE_HELD: std::sync::Mutex<NativeHeldState> =
    std::sync::Mutex::new(NativeHeldState::new());

#[cfg(any(windows, test, target_os = "macos"))]
fn native_held() -> std::sync::MutexGuard<'static, NativeHeldState> {
    NATIVE_HELD.lock().unwrap_or_else(|error| error.into_inner())
}

#[cfg(any(windows, test, target_os = "macos"))]
fn try_native_held() -> Option<std::sync::MutexGuard<'static, NativeHeldState>> {
    NATIVE_HELD.try_lock().ok()
}

#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_held_is_empty() -> bool {
    match try_native_held() {
        Some(state) => state.is_empty(),
        None => false,
    }
}

static NATIVE_HELD_SEGMENTS: AtomicU64 = AtomicU64::new(0);
static NATIVE_HELD_WAITED: AtomicU64 = AtomicU64::new(0);
static NATIVE_HELD_FORCED: AtomicU64 = AtomicU64::new(0);
static NATIVE_WRITE_ONLY_SEGMENTS: AtomicU64 = AtomicU64::new(0);

#[cfg(any(windows, test, target_os = "macos"))]
const NATIVE_HELD_VALVE: Duration = Duration::from_secs(10);

#[cfg(any(windows, test, target_os = "macos"))]
fn read_native_value(address: u64, bytes: u8) -> Option<u64> {
    if address == 0 {
        return None;
    }
    let len = usize::from(bytes.min(8));
    let mut value = [0u8; 8];
    #[cfg(windows)]
    {
        crate::host::read_into(address as *const u8, &mut value[..len])
            .then(|| u64::from_le_bytes(value))
    }
    #[cfg(not(windows))]
    {
        // SAFETY: host/macOS tests pass valid pointers into test buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(address as *const u8, value.as_mut_ptr(), len);
        }
        Some(u64::from_le_bytes(value))
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
fn submit_write_only_writes(writes: Vec<BottomOfPipeWrite>) {
    if writes.is_empty() {
        return;
    }
    NATIVE_WRITE_ONLY_SEGMENTS.fetch_add(1, Ordering::Relaxed);
    let (target, completed, live_sequence) = {
        let queue = native_queue();
        let target = LAST_SEQUENCE.load(Ordering::Acquire);
        let completed = queue.sink().client_completed_fence();
        let live_sequence = queue.sink().last_wire_sequence();
        (target, completed, live_sequence)
    };
    if target == 0 || (completed.is_none() && live_sequence.is_none()) {
        apply_bottom_of_pipe_writes(writes);
        return;
    }
    armed_writes()
        .entry(target)
        .or_default()
        .extend(writes);
    poll_native_fence_inner();
    if has_armed_native_writes() {
        #[cfg(windows)]
        ensure_completion_watcher();
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
fn submit_native_segment(segment: producer::NativeSegment) {
    let producer::NativeSegment {
        submissions: recorded,
        waits: _,
        writes,
    } = segment;
    #[cfg_attr(not(windows), allow(unused_mut))]
    let (mut submissions, mut plans): (Vec<_>, Vec<_>) = recorded
        .into_iter()
        .map(|entry| (entry.submission, entry.root_arguments))
        .unzip();
    if !carries_a_frame(&submissions) {
        submit_write_only_writes(writes);
        return;
    }
    #[cfg(windows)]
    let (_heap_order, heap_changes) = {
        use crate::descriptor::native_heap;
        let started = Instant::now();
        let mut execution = native_heap::ExecuteCapture::default();
        let guard = native_heap::SUBMIT
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let updates = native_heap::updates(&submissions, &mut execution);
        EXEC_HEAP_US.fetch_add(micros(started.elapsed()), Ordering::Relaxed);
        let heap_changes = !updates.is_empty();
        if heap_changes {
            let small = updates.iter().all(|command| {
                matches!(command, CommandV3::UpdateDescriptorHeap(update) if update.slots.len() <= 2048)
            });
            if small
                && submissions[0].commands.len() + updates.len()
                    <= victory_metal::wire_v3::MAX_COMMANDS_V3
            {
                submissions[0].commands.splice(0..0, updates);
            } else {
                let count = updates.len();
                submissions.splice(
                    0..0,
                    updates.into_iter().map(|command| SubmissionV3 {
                        sequence: producer::UNASSIGNED_SEQUENCE,
                        list: None,
                        commands: vec![command],
                    }),
                );
                plans.splice(0..0, std::iter::repeat_with(Vec::new).take(count));
            }
        }
        (guard, heap_changes)
    };
    #[cfg(not(windows))]
    let heap_changes = false;

    let plan_slices: Vec<&[bindings::RootArgument]> = plans.iter().map(Vec::as_slice).collect();
    let submit_started = Instant::now();
    let submitted =
        submit_list_batch_with_root_arguments_and_writes(&submissions, &plan_slices, writes, 0);
    EXEC_SUBMIT_US.fetch_add(micros(submit_started.elapsed()), Ordering::Relaxed);
    match submitted {
        Ok(None) => {}
        Ok(Some(NativeDispatch::Native {
            status,
            submissions: carried,
        })) => {
            let list = submissions.first().and_then(|submission| submission.list);
            if status == ReplyStatus::Ok {
                tracing::trace!(carried, ?list, "native queue carried a list segment");
            } else {
                tracing::warn!(
                    carried,
                    ?list,
                    ?status,
                    "VICTORY_BACKEND=metal: the host did not execute a submitted list"
                );
            }
        }
        Ok(Some(NativeDispatch::Host)) => {}
        Err(NativeQueueError::Empty(_)) => {
            tracing::debug!(
                "VICTORY_BACKEND=metal: a submitted list carried no native submission"
            );
        }
        Err(error) => {
            #[cfg(windows)]
            if heap_changes
                && matches!(
                    error,
                    NativeQueueError::Encode(_)
                        | NativeQueueError::Plan(_)
                        | NativeQueueError::Transport(_)
                )
            {
                crate::descriptor::native_heap::reset_after_send_failure();
            }
            let _ = heap_changes;
            let warning = refusal_warning(&error);
            let host_refused = counts_as_refused_submission(&error);
            tracing::warn!(
                reason = %warning,
                host_refused,
                "VICTORY_BACKEND=metal: the native queue refused a submission"
            );
        }
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
struct InFlightQueueGuard(usize);

#[cfg(any(windows, test, target_os = "macos"))]
impl Drop for InFlightQueueGuard {
    fn drop(&mut self) {
        let mut state = native_held();
        if let Some(pos) = state.in_flight.iter().position(|&q| q == self.0) {
            state.in_flight.remove(pos);
        }
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
pub fn pump_native_held() {
    let read = |address: u64, bytes: u8| read_native_value(address, bytes);
    let fence = |f: usize| crate::fence::value(f as crate::object::This);
    loop {
        let next = {
            let mut state = native_held();
            for (queue, waits) in state.held.force_older_than(NATIVE_HELD_VALVE) {
                NATIVE_HELD_FORCED.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    queue,
                    ?waits,
                    "native held work runs without its waits after {:?} (safety valve)",
                    NATIVE_HELD_VALVE
                );
            }
            for (queue, fence_ptr, wanted, observed) in state
                .held
                .force_fence_waits_older_than(NATIVE_HELD_VALVE, &fence)
            {
                NATIVE_HELD_FORCED.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    queue,
                    fence_ptr,
                    wanted,
                    observed,
                    "native held FenceWait timed out after {:?} (safety valve)",
                    NATIVE_HELD_VALVE
                );
            }
            let work = {
                let state_ref = &mut *state;
                state_ref
                    .held
                    .pop_next_ready(&read, &fence, &state_ref.in_flight)
            };
            if let Some(ref work) = work {
                let queue_id = match work {
                    crate::hold::ReadyWork::Segments(q, _)
                    | crate::hold::ReadyWork::Signal(q, _, _) => *q,
                };
                state.in_flight.push(queue_id);
            }
            work
        };
        let Some(work) = next else {
            break;
        };
        match work {
            crate::hold::ReadyWork::Segments(queue_id, segments) => {
                let _guard = InFlightQueueGuard(queue_id);
                for segment in segments {
                    submit_native_segment(segment);
                }
            }
            crate::hold::ReadyWork::Signal(queue_id, f, value) => {
                let _guard = InFlightQueueGuard(queue_id);
                let fence_ptr = f as crate::object::This;
                signal_native_inner(fence_ptr, value, poll_native_fence_inner);
                crate::fence::let_go(fence_ptr);
            }
        }
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
pub fn pump_native_held_if_free() {
    if !native_held_is_empty() {
        pump_native_held();
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn enqueue_native_segments(
    queue_id: usize,
    segments: Vec<producer::NativeSegment>,
) {
    let mut pushed_any = false;
    for segment in segments {
        let mut state = native_held();
        if segment.waits.is_empty() && !state.is_busy(queue_id) {
            drop(state);
            submit_native_segment(segment);
            // Its completion can unblock another queue. The segment has
            // released the descriptor heap guard before we submit that work.
            pump_native_held_if_free();
            continue;
        }
        NATIVE_HELD_SEGMENTS.fetch_add(1, Ordering::Relaxed);
        if !segment.waits.is_empty() {
            NATIVE_HELD_WAITED.fetch_add(1, Ordering::Relaxed);
        }
        let waits = segment.waits.clone();
        state
            .held
            .push(queue_id, crate::hold::Item::Segment(segment, waits));
        pushed_any = true;
    }
    if pushed_any {
        #[cfg(windows)]
        ensure_completion_watcher();
        pump_native_held();
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
fn signal_native_inner(
    fence: crate::object::This,
    value: u64,
    poll: fn(),
) {
    {
        // Snapshot admission and enqueue the signal under the same queue lock.
        // Another thread may be sending a dependency whose reply has not arrived.
        let queue = native_queue();
        let (sequence, after_frame) = if queue.pending() == 0 {
            (LAST_SEQUENCE.load(Ordering::Acquire), 0)
        } else {
            (
                DEFERRED_SEQUENCE,
                queue.sent().saturating_add(queue.pending() as u64),
            )
        };
        crate::fence::keep(fence);
        pending_signals().push(PendingSignal {
            fence: fence as usize,
            value,
            sequence,
            after_frame,
        });
    }
    poll();
    #[cfg(windows)]
    ensure_completion_watcher();
}

#[cfg(any(windows, test, target_os = "macos"))]
pub fn signal_native(fence: crate::object::This, value: u64) {
    signal_native_inner(fence, value, poll_native_fence);
}

#[cfg(any(windows, test, target_os = "macos"))]
pub fn signal_native_on_queue(queue_id: usize, fence: crate::object::This, value: u64) {
    let mut state = native_held();
    if state.is_busy(queue_id) {
        crate::fence::keep(fence);
        state
            .held
            .push(queue_id, crate::hold::Item::Signal(fence as usize, value));
        drop(state);
        #[cfg(windows)]
        ensure_completion_watcher();
        pump_native_held();
        return;
    }
    drop(state);
    signal_native(fence, value);
}

/// Resolves every deferred signal whose frames have all been carried.
///
/// `sent` is the session queue's answered-frame count after the latest flush.
/// A frame left queued by a transport failure, or by a batch that has not run
/// yet, keeps its signal unresolved instead of letting it complete on an older
/// sequence.
#[cfg(any(windows, test, target_os = "macos"))]
fn resolve_deferred_signals(sent: u64) {
    let sequence = LAST_SEQUENCE.load(Ordering::Acquire);
    if sequence == 0 {
        return;
    }
    let mut pending = pending_signals();
    for signal in pending.iter_mut() {
        if signal.sequence == DEFERRED_SEQUENCE && signal.after_frame <= sent {
            signal.sequence = sequence;
        }
    }
}

/// Advances every fence whose host submission has completed.
///
/// One atomic load of the shared page per call; no blocking wait and no IPC.
/// A session with no host at all (the queue is disconnected) completes every
/// pending signal immediately: no GPU work can still be reading anything.
///
/// A **live** session with no shared page is different: since ADR-017 the host
/// commits without waiting, so its kind 5 reply proves the batch was accepted,
/// not that the GPU finished it. Retiring a fence on that reply is the early
/// completion that lets the title overwrite a buffer the GPU still reads, so
/// every such signal stays pending and the degradation is counted and named
/// once instead of being silently reported as completion.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn poll_native_fence() {
    poll_native_fence_inner();
    pump_native_held_if_free();
}

#[cfg(any(windows, test, target_os = "macos"))]
fn poll_native_fence_inner() {
    POLLS.fetch_add(1, Ordering::Relaxed);
    // Cycle 76: the session queue is held across a whole submission round
    // trip, so a fence poll that locked it waited behind every in-flight
    // submission. When the queue is busy the poll reads the cached shared
    // page instead: one Acquire load, and the session that published it is
    // the one whose sequences the pending signals carry.
    // Lock in queue -> completion order, then keep the completion guard
    // through retirement. A reset cannot rebase the sequence while a poll
    // still holds an observation from the previous session.
    let queue = try_native_queue();
    let mut page = completion_page();
    let (completion, live_sequence) = if let Some(queue) = queue {
        *page = queue.sink().client().and_then(WireV3Client::fence_page_shared);
        (
            queue.sink().client_completed_fence(),
            queue.sink().last_wire_sequence(),
        )
    } else {
        BUSY_POLLS.fetch_add(1, Ordering::Relaxed);
        match page.as_ref() {
            Some(page) => (Some(page.completed()), None),
            None => return,
        }
    };
    if let Some(completed) = completion {
        // Publishing the guest fence can wake a CPU reader immediately.
        // Apply its completed writes before any fence value becomes visible.
        apply_native_writes(completed);
    }
    {
        let mut pending = pending_signals();
        match completion {
            Some(completed) => {
                pending.retain(|signal| {
                    if signal.sequence <= completed {
                        // A queue completion may only raise a fence: an
                        // out-of-order poll (the title's poll racing the
                        // watcher) must not lower a value already published.
                        crate::fence::publish_completed(
                            signal.fence as crate::object::This,
                            signal.value,
                        );
                        false
                    } else {
                        true
                    }
                });
            }
            None if live_sequence.is_some() => {
                let held = pending.len();
                if held != 0 {
                    COMPLETION_CHANNEL_ABSENT_POLLS.fetch_add(1, Ordering::Relaxed);
                    COMPLETION_CHANNEL_ABSENT_SIGNALS
                        .fetch_add(u64::try_from(held).unwrap_or(u64::MAX), Ordering::Relaxed);
                    if !COMPLETION_CHANNEL_ABSENT_WARNED.swap(true, Ordering::Relaxed) {
                        tracing::error!(
                            held,
                            "the live native session has no shared completion page; fence signals \
                             stay pending because a kind 5 reply is written after commit, not after \
                             GPU completion"
                        );
                    }
                }
            }
            None => {
                // No host can still read anything, so a signal whose frames
                // were all carried completes now. A signal recorded while the
                // queue still held unsent frames has no sequence yet: it must
                // stay pending until those frames are carried, or the value
                // would advance before the work the fence covers reached the
                // host at all.
                let mut kept = Vec::with_capacity(pending.len());
                for signal in pending.drain(..) {
                    if signal.sequence == DEFERRED_SEQUENCE {
                        kept.push(signal);
                    } else {
                        crate::fence::set(signal.fence as crate::object::This, signal.value);
                    }
                }
                *pending = kept;
            }
        }
    }
    // The retained-pin lock is taken after the signal lock (and the signalling
    // above releases nothing here), so no completion callback can wait on a
    // list's backing bookkeeping while a signal is being retired.
    match completion {
        Some(completed) => {
            // C81: re-read every watched 64 KiB tail now that the submissions
            // this value proves retired; a change with no host site is the
            // title's own write.
            crate::descriptor::tail_watch::poll(completed);
            drain_retained(completed)
        }
        // A live session with no page proved nothing: keep the backing held.
        None if live_sequence.is_some() => {}
        // No host at all (or a session that ended): nothing can still read it.
        // A write the host never ran is discarded, never invented.
        None => {
            discard_armed_native_writes();
            release_retained_on_restart()
        }
    }
}

/// The completion page of the session the last uncontended poll observed.
#[cfg(any(windows, test, target_os = "macos"))]
fn completion_page(
) -> std::sync::MutexGuard<'static, Option<std::sync::Arc<crate::native_metal::fence_page_guest::GuestFencePage>>>
{
    static PAGE: std::sync::Mutex<
        Option<std::sync::Arc<crate::native_metal::fence_page_guest::GuestFencePage>>,
    > = std::sync::Mutex::new(None);
    PAGE.lock().unwrap_or_else(|error| error.into_inner())
}

/// Fence polls, and the ones that found the session queue busy.
static POLLS: AtomicU64 = AtomicU64::new(0);
static BUSY_POLLS: AtomicU64 = AtomicU64::new(0);
/// Fence events the completion watcher released (the title was parked on
/// them and made no further fence call of its own).
static WATCHER_RETIRED: AtomicU64 = AtomicU64::new(0);
static WATCHER_STARTED: std::sync::Once = std::sync::Once::new();
/// Whether the watcher polls. Always on in a build; the unit tests switch it on
/// only for the case that proves it, so the process-wide thread never polls
/// behind another test's exact counters.
static WATCHER_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(!cfg!(test));

/// Fence polls so far and how many of them found the queue busy.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn fence_poll_counts() -> (u64, u64, u64) {
    (
        POLLS.load(Ordering::Relaxed),
        BUSY_POLLS.load(Ordering::Relaxed),
        WATCHER_RETIRED.load(Ordering::Relaxed),
    )
}

/// Starts the native completion watcher once.
///
/// D3D12 fires a fence's `SetEventOnCompletion` event when the GPU reaches the
/// value, with no further call from the title. The native path retires signals
/// only inside a guest call (`GetCompletedValue`, `SetEventOnCompletion`, a
/// queue `Signal` or a submission), so a title thread that parks in
/// `WaitForSingleObject` on the fence of a frame that was still running when it
/// asked is woken only if some *other* thread happens to call in. Cycle 75's
/// first world frame was exactly that frame: nothing called in, no present
/// followed, and the title's 32 s no-present watchdog ended the boot.
///
/// The watcher polls the shared page while any signal is pending, sleeping
/// between polls (never a busy spin), and idles with a longer sleep otherwise.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn ensure_completion_watcher() {
    WATCHER_STARTED.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-fence-watch".into())
            .spawn(|| loop {
                no_present_sentinel();
                execute_profile();
                let waiting = WATCHER_ACTIVE.load(Ordering::Relaxed)
                    && (!pending_signals().is_empty()
                        || has_armed_native_writes()
                        || !native_held_is_empty());
                if waiting {
                    let before = crate::fence::events_set();
                    poll_native_fence();
                    let released = crate::fence::events_set().saturating_sub(before);
                    if released != 0 {
                        WATCHER_RETIRED.fetch_add(released, Ordering::Relaxed);
                    }
                    std::thread::sleep(WATCH_INTERVAL);
                } else {
                    std::thread::sleep(WATCH_IDLE);
                }
            });
        if let Err(error) = spawned {
            tracing::error!(%error, "could not start the native fence completion watcher");
        }
    });
}

/// One bounded line per five seconds without a present, naming what the
/// guest is holding: pending signals and the oldest sequence they wait on,
/// the completed page value, parked title events, whether the session queue is
/// held, and the registration barrier. Silent before the first present.
#[cfg(any(windows, test, target_os = "macos"))]
fn no_present_sentinel() {
    use std::sync::atomic::AtomicU64 as A;
    static LAST_FRAMES: A = A::new(0);
    static SINCE_MS: A = A::new(0);
    static REPORTED_MS: A = A::new(0);
    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now_ms = u64::try_from(ORIGIN.get_or_init(Instant::now).elapsed().as_millis())
        .unwrap_or(u64::MAX);
    let frames = crate::queue::presented();
    if frames != LAST_FRAMES.swap(frames, Ordering::Relaxed) || frames == 0 {
        SINCE_MS.store(now_ms, Ordering::Relaxed);
        REPORTED_MS.store(now_ms, Ordering::Relaxed);
        return;
    }
    let stalled_ms = now_ms.saturating_sub(SINCE_MS.load(Ordering::Relaxed));
    if stalled_ms < 5_000 || now_ms.saturating_sub(REPORTED_MS.load(Ordering::Relaxed)) < 5_000 {
        return;
    }
    REPORTED_MS.store(now_ms, Ordering::Relaxed);
    let (pending, oldest) = {
        let pending = pending_signals();
        (pending.len(), pending.iter().map(|signal| signal.sequence).min())
    };
    let queue_busy = try_native_queue().is_none();
    let completed = completion_page().as_ref().map(|page| page.completed());
    let registration = crate::native_metal::pso::registration_snapshot();
    let (polls, busy_polls, retired) = fence_poll_counts();
    let armed_writes = has_armed_native_writes();
    let (native_held_summary, in_flight_queues) = match try_native_held() {
        Some(state) => {
            let items = state.held.front_diagnostics(
                &|addr, bytes| read_native_value(addr, bytes),
                &|f| crate::fence::value(f as crate::object::This),
            );
            let summary = if items.is_empty() {
                "empty".to_string()
            } else {
                items.join("; ")
            };
            let in_flight = state
                .in_flight
                .iter()
                .map(|q| format!("{q:#x}"))
                .collect::<Vec<_>>();
            (summary, in_flight)
        }
        None => ("locked".to_string(), Vec::new()),
    };
    tracing::warn!(
        frame = frames,
        stalled_ms,
        pending_signals = pending,
        oldest_pending_sequence = oldest.unwrap_or(0),
        completed_sequence = completed.unwrap_or(0),
        last_sequence = LAST_SEQUENCE.load(Ordering::Acquire),
        parked_events = crate::fence::parked_events(),
        queue_busy,
        armed_writes,
        native_held = %native_held_summary,
        in_flight = ?in_flight_queues,
        registration_epoch = registration.epoch,
        registrations_in_flight = registration.in_flight,
        speculative_in_flight = crate::native_metal::pso::speculative_registrations_in_flight(),
        polls,
        busy_polls,
        watcher_retired = retired,
        "no-present sentinel"
    );
}

/// Executed lists and the guest time of their three phases (Cycle 76).
static EXEC_LISTS: AtomicU64 = AtomicU64::new(0);
static EXEC_TAKE_US: AtomicU64 = AtomicU64::new(0);
static EXEC_HEAP_US: AtomicU64 = AtomicU64::new(0);
static EXEC_SUBMIT_US: AtomicU64 = AtomicU64::new(0);

/// One bounded line every ten seconds with the cumulative execute profile:
/// where `ExecuteCommandLists` spends its time on the guest (draining the list,
/// the whole-heap change scan, the submission round trip) and what the heap
/// scans read.
#[cfg(any(windows, test, target_os = "macos"))]
fn execute_profile() {
    use std::sync::atomic::AtomicU64 as A;
    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    static NEXT_MS: A = A::new(10_000);
    let now_ms = u64::try_from(ORIGIN.get_or_init(Instant::now).elapsed().as_millis())
        .unwrap_or(u64::MAX);
    if now_ms < NEXT_MS.load(Ordering::Relaxed) {
        return;
    }
    NEXT_MS.store(now_ms + 10_000, Ordering::Relaxed);
    #[cfg(windows)]
    let (captures, bytes, scan_us, in_place) = crate::descriptor::native_heap::capture_counts();
    #[cfg(not(windows))]
    let (captures, bytes, scan_us, in_place) = (0u64, 0u64, 0u64, 0u64);
    tracing::warn!(
        frame = crate::queue::presented(),
        lists = EXEC_LISTS.load(Ordering::Relaxed),
        take_ms = EXEC_TAKE_US.load(Ordering::Relaxed) / 1000,
        heap_ms = EXEC_HEAP_US.load(Ordering::Relaxed) / 1000,
        submit_ms = EXEC_SUBMIT_US.load(Ordering::Relaxed) / 1000,
        heap_captures = captures,
        heap_scan_mib = bytes >> 20,
        heap_scan_ms = scan_us / 1000,
        heap_in_place = in_place,
        held_segments = NATIVE_HELD_SEGMENTS.load(Ordering::Relaxed),
        held_waited = NATIVE_HELD_WAITED.load(Ordering::Relaxed),
        held_forced = NATIVE_HELD_FORCED.load(Ordering::Relaxed),
        write_only_segments = NATIVE_WRITE_ONLY_SEGMENTS.load(Ordering::Relaxed),
        "execute profile"
    );
}

/// Poll interval of the completion watcher while a signal is pending.
const WATCH_INTERVAL: Duration = Duration::from_micros(500);
/// Idle interval of the completion watcher when no signal is pending.
const WATCH_IDLE: Duration = Duration::from_millis(4);

/// Blocks a guest `ID3D12CommandQueue::Wait` until its value is completed.
///
/// `D3D12` requires the work submitted after `Wait(fence, value)` to observe
/// the waited GPU work. On the native path there is no held-work queue: the
/// later submission goes straight to the host, and the host executes it in
/// wire order, which is only correct if the waited work was already submitted
/// *and completed* before it. This helper is the seam
/// `crate::queue::wait` uses to preserve that dependency: it polls the shared
/// completion page (the same one-atomic-load path as `GetCompletedValue`) and
/// returns as soon as the fence reaches `value`.
///
/// Returns `true` when the value was reached. A wait that exceeds
/// [`NATIVE_QUEUE_WAIT_TIMEOUT`] is counted and logged once and returns
/// `false`, so a lost completion channel is a named diagnostic rather than an
/// unbounded stall. The caller is expected to warn (never silently continue)
/// on `false`.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn wait_native_on_queue(queue_id: usize, fence: crate::object::This, value: u64) -> bool {
    let mut state = native_held();
    if state.is_busy(queue_id) {
        state
            .held
            .push(queue_id, crate::hold::Item::FenceWait(fence as usize, value));
        drop(state);
        #[cfg(windows)]
        ensure_completion_watcher();
        pump_native_held();
        return true;
    }
    drop(state);
    wait_native(fence, value)
}

#[cfg(any(windows, test, target_os = "macos"))]
pub fn wait_native(fence: crate::object::This, value: u64) -> bool {
    if value == 0 || crate::fence::value(fence) >= value {
        return true;
    }
    let started = Instant::now();
    loop {
        poll_native_fence();
        if crate::fence::value(fence) >= value {
            let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            NATIVE_QUEUE_WAITS.fetch_add(1, Ordering::Relaxed);
            NATIVE_QUEUE_WAIT_MICROS_MAX.fetch_max(micros, Ordering::Relaxed);
            return true;
        }
        if started.elapsed() >= NATIVE_QUEUE_WAIT_TIMEOUT {
            NATIVE_QUEUE_WAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                value,
                observed = crate::fence::value(fence),
                timeout_ms = NATIVE_QUEUE_WAIT_TIMEOUT.as_millis(),
                "a queue wait was not reached by the shared completion page; the guest is \
                 continuing after a named timeout instead of blocking forever"
            );
            return false;
        }
        std::thread::sleep(NATIVE_QUEUE_WAIT_POLL);
    }
}

/// Queue waits that blocked until the shared page caught up.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_wait_count() -> u64 {
    NATIVE_QUEUE_WAITS.load(Ordering::Relaxed)
}

/// Blocks until the shared completion page proves every submission the guest
/// has handed the host so far has retired.
///
/// A host operation that rewrites guest pages (`CopyPageMappingsBatchX`) is a
/// write into memory a committed command buffer may still read. On the native
/// path there is no held-work FIFO, so the operation is applied at the call
/// site; this is the seam that orders it after the queue's in-flight work,
/// using the same completion page a fence waits on. `true` when the page
/// proves it (or nothing was submitted); a bounded timeout is counted and
/// named with the queue-wait counters.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn wait_for_last_submission() -> bool {
    let target = LAST_SEQUENCE.load(Ordering::Acquire);
    if target == 0 {
        return true;
    }
    // A live session with no shared page proves nothing, so waiting can only
    // stall the caller for the whole timeout. The degraded channel is already
    // named by the fence path; apply the mapping and let that count stand.
    let live_without_page = try_native_queue().is_some_and(|queue| {
        queue.sink().client_completed_fence().is_none()
            && queue.sink().last_wire_sequence().is_some()
    });
    if live_without_page {
        return false;
    }
    let started = Instant::now();
    loop {
        poll_native_fence();
        let completed = match try_native_queue() {
            Some(queue) => queue.sink().client_completed_fence(),
            None => completion_page().as_ref().map(|page| page.completed()),
        };
        if completed.is_some_and(|completed| completed >= target) {
            let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            NATIVE_QUEUE_WAITS.fetch_add(1, Ordering::Relaxed);
            NATIVE_QUEUE_WAIT_MICROS_MAX.fetch_max(micros, Ordering::Relaxed);
            return true;
        }
        if started.elapsed() >= NATIVE_QUEUE_WAIT_TIMEOUT {
            NATIVE_QUEUE_WAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                target,
                observed = completed.unwrap_or(0),
                timeout_ms = NATIVE_QUEUE_WAIT_TIMEOUT.as_millis(),
                "a page-mapping copy was not ordered behind the submissions it follows; the \
                 guest is continuing after a named timeout instead of blocking forever"
            );
            return false;
        }
        std::thread::sleep(NATIVE_QUEUE_WAIT_POLL);
    }
}

/// Queue waits that timed out without the waited value.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_wait_timeout_count() -> u64 {
    NATIVE_QUEUE_WAIT_TIMEOUTS.load(Ordering::Relaxed)
}

/// Longest observed queue wait, microseconds.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_wait_max_micros() -> u64 {
    NATIVE_QUEUE_WAIT_MICROS_MAX.load(Ordering::Relaxed)
}

/// Polls that refused to retire a signal on a kind 5 reply alone.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn completion_channel_absent_count() -> u64 {
    COMPLETION_CHANNEL_ABSENT_POLLS.load(Ordering::Relaxed)
}

/// Signals held (cumulative) because the live session has no shared page.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn completion_channel_held_signal_count() -> u64 {
    COMPLETION_CHANNEL_ABSENT_SIGNALS.load(Ordering::Relaxed)
}

/// Successful submissions that polled the shared page before returning.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn post_submit_poll_count() -> u64 {
    POST_SUBMIT_POLLS.load(Ordering::Relaxed)
}

/// The session's native queue. It starts disconnected and connects lazily.
#[cfg(any(windows, test, target_os = "macos"))]
static NATIVE_QUEUE: std::sync::Mutex<NativeQueue<NativeSink>> =
    std::sync::Mutex::new(NativeQueue::new(NativeSink::Disconnected(DisconnectedSink)));

#[cfg(any(windows, test, target_os = "macos"))]
fn native_queue() -> std::sync::MutexGuard<'static, NativeQueue<NativeSink>> {
    NATIVE_QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The session queue if no other thread holds it right now.
///
/// A submission holds the queue across its whole round trip (encode, the
/// registration-epoch guard, the socket write and the host's reply). A fence
/// poll must never wait behind that: it reads the completion page instead.
#[cfg(any(windows, test, target_os = "macos"))]
fn try_native_queue() -> Option<std::sync::MutexGuard<'static, NativeQueue<NativeSink>>> {
    match NATIVE_QUEUE.try_lock() {
        Ok(queue) => Some(queue),
        Err(std::sync::TryLockError::Poisoned(error)) => Some(error.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Whether the session queue holds an installed Wire v3 client.
///
/// An installed client is not necessarily a *usable* session: a terminal one
/// answers [`native_session_terminal_reason`]. This stays true for it on
/// purpose, so `ensure_live` never redials the host per submission.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_is_live() -> bool {
    native_queue().sink().is_live()
}

/// Installs an authenticated client as the session queue's transport.
///
/// Replaces whatever the queue held (the lazy connect and the daemon task both
/// use it); frames already queued keep their order and go out over `client`.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_install_client(client: WireV3Client) {
    let mut queue = native_queue();
    *queue.sink_mut() = NativeSink::Live(client);
    // An installed session starts with no guest-visible fence progress: the
    // host's page is cleared on registration and its numbering starts at 1, so
    // any sequence a previous sink left behind must not gate a new signal.
    note_session_restarted(0);
}

/// Drops the session queue's sink and every unsent frame (teardown, tests).
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_reset() {
    let mut queue = native_queue();
    let mut page = completion_page();
    queue.reset(NativeSink::Disconnected(DisconnectedSink));
    LAST_SEQUENCE.store(0, Ordering::Release);
    *page = None;
    let abandoned = std::mem::take(&mut *pending_signals());
    drop(abandoned);
    staged_writes().clear();
    discard_armed_native_writes();
    *native_held() = NativeHeldState::new();
    NATIVE_HELD_SEGMENTS.store(0, Ordering::Relaxed);
    NATIVE_HELD_WAITED.store(0, Ordering::Relaxed);
    NATIVE_HELD_FORCED.store(0, Ordering::Relaxed);
    NATIVE_WRITE_ONLY_SEGMENTS.store(0, Ordering::Relaxed);
    release_retained_on_restart();
    deferred_batches_reset();
    reset_terminal_counting();
    NATIVE_QUEUE_WAITS.store(0, Ordering::Relaxed);
    NATIVE_QUEUE_WAIT_TIMEOUTS.store(0, Ordering::Relaxed);
    NATIVE_QUEUE_WAIT_MICROS_MAX.store(0, Ordering::Relaxed);
    COMPLETION_CHANNEL_ABSENT_POLLS.store(0, Ordering::Relaxed);
    COMPLETION_CHANNEL_ABSENT_SIGNALS.store(0, Ordering::Relaxed);
    COMPLETION_CHANNEL_ABSENT_WARNED.store(false, Ordering::Relaxed);
    POST_SUBMIT_POLLS.store(0, Ordering::Relaxed);
    TEXTURE_FORMATS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Re-bases the guest's fence bookkeeping onto a new host session.
///
/// A new connection is a new host session: its completion page was cleared by
/// the registration and its submissions are numbered from `1` again, so the
/// sequence a guest fence waits on must be rebased too. Drop old-session
/// signals whose completion was never observed. Deferred signals still track
/// the unsent frames that the replacement session will carry.
///
/// Called by [`crate::native_metal::client::WireV3Client::reconnect`] while the
/// queue's own sink is borrowed, so this touches no queue lock.
pub(crate) fn note_session_restarted(epoch: u64) {
    #[cfg(windows)]
    crate::descriptor::native_heap::reset_after_send_failure();
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        let mut page = completion_page();
        LAST_SEQUENCE.store(0, Ordering::Release);
        // A new session has a new page and its own numbering (from 1). Drop
        // the page handle cached for the old session, so a poll that finds
        // the queue busy can never retire a new signal from the old page's
        // value.
        *page = None;
        let abandoned = {
            let mut pending = pending_signals();
            let before = pending.len();
            pending.retain(|signal| signal.sequence == DEFERRED_SEQUENCE);
            before - pending.len()
        };
        // A bottom-of-pipe write attached to the old session's numbering can
        // never be proved by the new page (which counts from 1 again), so it
        // is dropped rather than fired by an unrelated future completion. A
        // write still staged on a recording follows its submission into the
        // new session and stays.
        let discarded = discard_armed_native_writes();
        // The old session's command buffers can never complete the new page;
        // releasing its backing here is the only leak-free choice, and nothing
        // of the old session can still read it.
        release_retained_on_restart();
        deferred_batches_reset();
        reset_terminal_counting();
        if discarded != 0 {
            tracing::warn!(
                epoch,
                discarded,
                "wire v3 session restarted: unproved bottom-of-pipe writes were dropped"
            );
        }
        if abandoned != 0 {
            crate::native_metal::telemetry::note_fences_released_on_restart(
                u64::try_from(abandoned).unwrap_or(u64::MAX),
            );
            tracing::warn!(
                epoch,
                abandoned,
                "wire v3 session restarted: unproved fence signals of the old session were dropped"
            );
        } else if epoch > 1 {
            tracing::info!(epoch, "wire v3 session restarted on a new host session");
        } else {
            tracing::debug!(epoch, "wire v3 session installed: fence sequence rebased");
        }
    }
    #[cfg(not(any(windows, test, target_os = "macos")))]
    let _ = epoch;
}

/// Connects the session queue on first use, if the environment names a host.
///
/// Returns whether the queue is live. A configuration that does not parse is
/// logged without the secret and leaves the queue disconnected, so submissions
/// keep failing explicitly instead of silently succeeding.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_queue_connect_from_env() -> bool {
    match ensure_live(LiveConfig::from_env) {
        Ok(live) => live,
        Err(error) => {
            tracing::warn!(
                %error,
                "VICTORY_BACKEND=metal: the Wire v3 host endpoint is configured but unusable"
            );
            false
        }
    }
}

/// Registers one host texture for a title resource identity.
///
/// The codes are the stable kinds documented in `ipc_host::register_texture`
/// (dimension, format, usage). A configured endpoint connects on first use; a
/// refusal is an explicit error, never a fallback.
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn register_texture(
    id: u64,
    generation: u32,
    dimension: u8,
    format: u8,
    usage: u8,
    sample_count: u8,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u16,
    array_layers: u16,
) -> Result<bool, NativeQueueError> {
    register_texture_with_reason(
        id,
        generation,
        dimension,
        format,
        usage,
        sample_count,
        width,
        height,
        depth,
        mip_levels,
        array_layers,
    )
    .map(|(accepted, _)| accepted)
}

/// [`register_texture`] with the host's bounded refusal reason.
///
/// `Ok((true, None))` registered; `Ok((false, Some(reason)))` is the host's
/// named refusal; `Ok((false, None))` is an older host that answers with only
/// the classic status byte.
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn register_texture_with_reason(
    id: u64,
    generation: u32,
    dimension: u8,
    format: u8,
    usage: u8,
    sample_count: u8,
    width: u32,
    height: u32,
    depth: u32,
    mip_levels: u16,
    array_layers: u16,
) -> Result<(bool, Option<String>), NativeQueueError> {
    ensure_live(LiveConfig::from_env)
        .map_err(|error| NativeQueueError::Transport(format!("{error}")))?;
    let mut queue = native_queue();
    if queue
        .sink()
        .client()
        .is_some_and(|client| client.texture_registered(id))
    {
        // Several title resources share one memory (placed views and
        // aliases); the host registers the handle once.
        note_texture_format(id, format);
        return Ok((true, None));
    }
    let client = queue
        .sink_mut()
        .client_mut()
        .ok_or_else(|| NativeQueueError::Transport("no live Wire v3 host session".to_string()))?;
    let accepted = client.register_texture(
        id,
        generation,
        dimension,
        format,
        usage,
        sample_count,
        width,
        height,
        depth,
        mip_levels,
        array_layers,
    )?;
    let reason = if accepted {
        // Remember the host format so a headless surface installed from the
        // presented target keeps its own format (FP16 stays FP16).
        note_texture_format(id, format);
        None
    } else {
        client.last_texture_refusal_reason().map(str::to_string)
    };
    Ok((accepted, reason))
}

/// Host format codes of registered textures, keyed by handle.
///
/// A title that names no surface in the environment presents a target texture
/// instead (see the guest `Present` entry point); the surface installed for it
/// must carry that texture's format, never a BGRA8 replacement.
#[cfg(any(windows, test, target_os = "macos"))]
static TEXTURE_FORMATS: std::sync::Mutex<std::collections::BTreeMap<u64, u8>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Kind 8 registrations the copy path sent on behalf of a copied texture.
static COPY_REGISTRATIONS_SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of [`COPY_REGISTRATIONS_SENT`], how many the host refused, or how many
/// could not be sent.
static COPY_REGISTRATIONS_REFUSED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Copied handles no live title texture starts at, or whose shape kind 8
/// cannot express. They are skipped, not fatal: the copy still proceeds and
/// the host answers for a handle it does not know.
static COPY_REGISTRATIONS_UNRESOLVED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Copy-time texture registration counters.
///
/// A texture that is only ever copied has no creation-time registration, so
/// the copy path registers it before pushing its command. These counters are
/// that path's own census: every refusal is named at the call site and counted
/// here, so a registration that never reached the host cannot hide behind a
/// copy that was pushed anyway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CopyTextureRegistrationStats {
    /// Registrations the copy path attempted.
    pub sent: u64,
    /// Registrations the host refused, or that could not be sent.
    pub refused: u64,
    /// Copied handles the guest could not describe at all. The copy proceeds;
    /// the host's own `UnknownHandle` is the refusal for a handle it does not
    /// know, exactly as before the copy path registered anything.
    pub unresolved: u64,
}

/// Counts one copy-time texture registration outcome.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn note_copy_texture_registration(accepted: bool) {
    COPY_REGISTRATIONS_SENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !accepted {
        COPY_REGISTRATIONS_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Counts one copied handle the guest cannot describe (skipped, never fatal).
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn note_copy_texture_registration_unresolved() {
    COPY_REGISTRATIONS_UNRESOLVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Snapshot of the copy-time texture registration counters.
pub fn copy_texture_registration_stats() -> CopyTextureRegistrationStats {
    CopyTextureRegistrationStats {
        sent: COPY_REGISTRATIONS_SENT.load(std::sync::atomic::Ordering::Relaxed),
        refused: COPY_REGISTRATIONS_REFUSED.load(std::sync::atomic::Ordering::Relaxed),
        unresolved: COPY_REGISTRATIONS_UNRESOLVED.load(std::sync::atomic::Ordering::Relaxed),
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
fn note_texture_format(id: u64, format: u8) {
    TEXTURE_FORMATS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, format);
}

#[cfg(any(windows, test, target_os = "macos"))]
fn texture_format_code(id: u64) -> Option<u8> {
    TEXTURE_FORMATS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .copied()
}

/// Registers a texture handle as a present surface with the host.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_surface(surface_id: u64, texture_id: u64) -> Result<bool, NativeQueueError> {
    ensure_live(LiveConfig::from_env)
        .map_err(|error| NativeQueueError::Transport(format!("{error}")))?;
    let mut queue = native_queue();
    let client = queue
        .sink_mut()
        .client_mut()
        .ok_or_else(|| NativeQueueError::Transport("no live Wire v3 host session".to_string()))?;
    client.register_surface(surface_id, texture_id)
}

/// Registers one sampler content with the host and returns its stable handle.
///
/// The handle is derived from the descriptor content
/// ([`crate::native_metal::sampler::sampler_handle`]), so the same descriptor
/// returns the same handle on every frame and after a reconnect; only the first
/// registration sends a frame. A content map that is full is an explicit error,
/// never an eviction. Registration failures are explicit: there is no default
/// sampler fallback.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_sampler_state(
    desc: &crate::native_metal::sampler::SamplerStateDesc,
) -> Result<u64, NativeQueueError> {
    let handle = crate::native_metal::sampler::sampler_handle(desc)
        .map_err(|error| NativeQueueError::Refused(error.to_string()))?;
    ensure_live(LiveConfig::from_env)
        .map_err(|error| NativeQueueError::Transport(format!("{error}")))?;
    let mut queue = native_queue();
    let client = queue
        .sink_mut()
        .client_mut()
        .ok_or_else(|| NativeQueueError::Transport("no live Wire v3 host session".to_string()))?;
    if client.sampler_registered(handle) {
        return Ok(handle);
    }
    if client.register_sampler(handle, desc)? {
        Ok(handle)
    } else {
        Err(NativeQueueError::Refused(format!(
            "the host refused sampler handle 0x{handle:016x}"
        )))
    }
}

/// Whether a live session registered this sampler handle.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn sampler_registered(handle: u64) -> bool {
    // The installed client *is* the session; the endpoint environment only
    // configures how it was dialled. A terminal session registers nothing and
    // answers `false`, so its caller re-asks the host and gets the explicit
    // failure instead of a stale "already registered".
    native_queue()
            .sink()
            .client()
        .is_some_and(|client| client.sampler_registered(handle))
}

/// Whether a live session registered this texture handle.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn texture_registered(handle: u64) -> bool {
    native_queue()
            .sink()
            .client()
        .is_some_and(|client| client.texture_registered(handle))
}

/// Registers one guest host-visible allocation with the host (kind 2).
///
/// `byte_len` is the whole share file the allocation id names (the guest reads
/// it from `<share dir>/{id:016x}.bin`), never a page window or a resource
/// length. A configured endpoint connects on first use; an id the session
/// already registered is `Ok(true)` without a frame (aliases and placed
/// resources share the first descriptor), and a refused registration is an
/// explicit error the caller turns into a structured HRESULT.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_buffer(allocation_id: u64, byte_len: u64) -> Result<bool, NativeQueueError> {
    ensure_live(LiveConfig::from_env)
        .map_err(|error| NativeQueueError::Transport(format!("{error}")))?;
    let mut queue = native_queue();
    let client = queue
        .sink_mut()
        .client_mut()
        .ok_or_else(|| NativeQueueError::Transport("no live Wire v3 host session".to_string()))?;
    client.register_allocation(allocation_id, byte_len)
}

/// Whether a live session registered `allocation_id` with the host.
///
/// `false` means the range may not be named in a submission yet: the host
/// validates every binding against its kind 2 registry. No session is `false`.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn allocation_registered(allocation_id: u64) -> bool {
    match LiveConfig::from_env() {
        Some(Ok(_)) => native_queue()
            .sink()
            .client()
            .is_some_and(|client| client.allocation_registered(allocation_id)),
        _ => false,
    }
}

/// Why a guest buffer's share allocation could not be registered on first
/// bind.
///
/// Every variant is a named refusal: a missing resolver, an unresolvable guest
/// range, a missing or empty share file, or a kind 2 id the host's strictly
/// increasing ledger cannot accept. No variant stands for a silent skip, and
/// none is turned into a D3DMetal fallback.
#[cfg(any(windows, test, target_os = "macos"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferRegistrationError {
    /// No [`GuestRangeResolver`] is installed in this process.
    NoResolver,
    /// The guest address or length cannot name a share range at all.
    InvalidBinding {
        /// Guest GPU virtual address the binding named.
        address: u64,
        /// Byte length the binding named.
        len: u64,
        /// Why the pair cannot be resolved.
        reason: &'static str,
    },
    /// The resolver could not map the guest range to a share allocation.
    Unresolved {
        /// Guest GPU virtual address the binding named.
        address: u64,
        /// Byte length the binding named.
        len: u64,
        /// The resolver's own reason.
        reason: ResolveError,
    },
    /// The resolved range is not a share allocation a kind 2 frame can carry.
    InvalidRange {
        /// Allocation id the range named.
        allocation_id: u64,
        /// Why the range cannot be registered.
        reason: &'static str,
    },
    /// The session's share directory could not be scanned.
    ShareDirectory(String),
    /// The allocation has no `<share dir>/{id:016x}.bin` file.
    MissingShareBacking {
        /// Allocation id the resolver named.
        allocation_id: u64,
        /// The file the host would open.
        path: String,
    },
    /// The allocation's share file is empty, so no length can be named.
    EmptyShareBacking {
        /// Allocation id the resolver named.
        allocation_id: u64,
        /// The file the host would open.
        path: String,
    },
    /// The host's kind 2 ledger has already accepted a higher id.
    ///
    /// The host refuses (and closes the session on) an id that does not
    /// increase, so the guest refuses locally instead of sending it.
    Decreasing {
        /// Allocation id the registration named.
        allocation_id: u64,
        /// The highest id the host accepted so far.
        last_registered: u64,
    },
    /// The registration frame was refused by the host or the transport.
    Queue(NativeQueueError),
}

#[cfg(any(windows, test, target_os = "macos"))]
impl std::fmt::Display for BufferRegistrationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoResolver => write!(
                f,
                "no guest range resolver: the buffer's share allocation cannot be named"
            ),
            Self::InvalidBinding {
                address,
                len,
                reason,
            } => write!(
                f,
                "guest binding 0x{address:x}+{len} cannot name a share allocation: {reason}"
            ),
            Self::Unresolved {
                address,
                len,
                reason,
            } => write!(
                f,
                "guest binding 0x{address:x}+{len} does not resolve to a share allocation: {reason}"
            ),
            Self::InvalidRange {
                allocation_id,
                reason,
            } => write!(
                f,
                "allocation {allocation_id} cannot be registered: {reason}"
            ),
            Self::ShareDirectory(why) => {
                write!(f, "the session's share directory is unusable: {why}")
            }
            Self::MissingShareBacking {
                allocation_id,
                path,
            } => write!(
                f,
                "allocation {allocation_id} has no share file ({path}); the guest never creates \
                 the host's backing"
            ),
            Self::EmptyShareBacking {
                allocation_id,
                path,
            } => write!(
                f,
                "allocation {allocation_id}'s share file ({path}) is empty"
            ),
            Self::Decreasing {
                allocation_id,
                last_registered,
            } => write!(
                f,
                "allocation {allocation_id} is below the last host registration \
                 {last_registered}; the host accepts only increasing kind 2 ids"
            ),
            Self::Queue(error) => write!(f, "{error}"),
        }
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
impl std::error::Error for BufferRegistrationError {}

#[cfg(any(windows, test, target_os = "macos"))]
impl From<BufferRegistrationError> for NativeQueueError {
    fn from(error: BufferRegistrationError) -> Self {
        match error {
            // A host or transport refusal keeps its own shape (`Refused` vs
            // `Transport`) so the queue's refusal classification still holds.
            BufferRegistrationError::Queue(error) => error,
            other => NativeQueueError::Refused(other.to_string()),
        }
    }
}

/// Makes sure the host has `allocation_id` registered, registering it and
/// every lower id the share directory holds, ascending (idempotent).
///
/// This is the entry form of the lazy first-bind path: a descriptor table, root
/// view, vertex/index buffer or indirect binding that already resolved its
/// guest range names the share allocation id here. The length always comes from
/// the share file that id names; nothing is fabricated and there is no size
/// cap, so a 182 MB heap allocation registers exactly like a 352 B one.
///
/// The share directory is scanned on every call, so an allocation whose
/// `<share dir>/{id:016x}.bin` only appears after an earlier bind is discovered
/// on the next one; the guest never assumes or creates the host's backing. A
/// missing file, an empty file, a missing resolver or a non-increasing id is a
/// named [`BufferRegistrationError`].
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_allocation_entry(allocation_id: u64) -> Result<(), BufferRegistrationError> {
    if allocation_id == 0 {
        return Err(BufferRegistrationError::InvalidRange {
            allocation_id,
            reason: "a buffer registration needs a nonzero allocation id",
        });
    }
    if session_allocation_registered(allocation_id) {
        // Idempotent: a second bind of the same allocation issues no frame.
        return Ok(());
    }
    let last_registered = last_registered_allocation();
    if allocation_id < last_registered {
        return Err(BufferRegistrationError::Decreasing {
            allocation_id,
            last_registered,
        });
    }
    // Discover the session's share files now: an allocation created after an
    // earlier bind (its file appears later) is registered on this call, and no
    // cached listing can hide one.
    let pending = crate::native_metal::pso::shares_up_to(allocation_id)
        .map_err(BufferRegistrationError::ShareDirectory)?;
    if !pending.iter().any(|(id, _)| *id == allocation_id) {
        return Err(share_backing_error(allocation_id));
    }
    for (id, byte_len) in pending {
        if session_allocation_registered(id) {
            continue;
        }
        if id < last_registered {
            // A file for an older id appeared after the host's ledger passed
            // it. The kind 2 form cannot carry it and sending a lower id would
            // close the session, so this is refused by name instead.
            return Err(BufferRegistrationError::Decreasing {
                allocation_id: id,
                last_registered,
            });
        }
        register_buffer(id, byte_len).map_err(BufferRegistrationError::Queue)?;
    }
    // A new allocation may complete a title-memory map whose chunks arrived
    // before its kind 2 frame; send it now that every id exists.
    let _ = sync_title_memory_map();
    Ok(())
}

/// Makes sure the host has `allocation_id` registered (idempotent).
///
/// The id comes from the `GuestRangeResolver` seam and the length from the
/// share file that id names; nothing is fabricated. Allocations that already
/// exist at or below the requested id are registered first, ascending, because
/// the host refuses (and closes the session on) a kind 2 id that does not
/// increase. This is [`register_allocation_entry`] with the refusal flattened
/// into the queue's error type, kept for the create-time registration path.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn ensure_allocation(allocation_id: u64) -> Result<bool, NativeQueueError> {
    register_allocation_entry(allocation_id)
        .map(|()| true)
        .map_err(NativeQueueError::from)
}

/// The highest allocation id this session's host has accepted (0: none).
#[cfg(any(windows, test, target_os = "macos"))]
fn last_registered_allocation() -> u64 {
    let queue = native_queue();
    queue
        .sink()
        .client()
        .map(WireV3Client::last_allocation)
        .unwrap_or(0)
}

/// Whether the live session registered `allocation_id` with the host.
///
/// Unlike [`allocation_registered`] this asks the installed client directly,
/// so it does not need the endpoint environment once the session is live.
#[cfg(any(windows, test, target_os = "macos"))]
fn session_allocation_registered(allocation_id: u64) -> bool {
    #[cfg(target_os = "macos")]
    if let Some(registered) = bench_registered(allocation_id) {
        // Benchmark seam: an aarch64 test has no transport, so this stands in
        // for the live client's per-session registration set (a lock plus a
        // hash lookup on Windows). Production builds do not compile this.
        return registered;
    }
    let queue = native_queue();
    queue
        .sink()
        .client()
        .is_some_and(|client| client.allocation_registered(allocation_id))
}

/// Bench seam (aarch64 macOS builds only): ids a synthetic session has
/// registered.
#[cfg(target_os = "macos")]
thread_local! {
    static BENCH_REGISTERED: std::cell::RefCell<Option<std::collections::HashSet<u64>>> =
        const { std::cell::RefCell::new(None) };
}

/// The benchmark's answer for `allocation_id`, or `None` when no synthetic
/// session is installed (the live client then answers).
#[cfg(target_os = "macos")]
fn bench_registered(allocation_id: u64) -> Option<bool> {
    BENCH_REGISTERED.with(|ids| {
        ids.borrow()
            .as_ref()
            .map(|ids| ids.contains(&allocation_id))
    })
}

/// Install the benchmark's synthetic session registrations (macOS tests).
///
/// This exists so the aarch64 cost harness can measure the guest wrapper
/// without a live transport: `register_allocation_entry` then takes its
/// already-registered early return, exactly as it does for a live session.
#[cfg(target_os = "macos")]
pub fn bench_install_registered(ids: impl IntoIterator<Item = u64>) {
    BENCH_REGISTERED.with(|registered| {
        *registered.borrow_mut() = Some(ids.into_iter().collect());
    });
}

/// Remove the benchmark's synthetic session registrations (macOS tests).
#[cfg(target_os = "macos")]
pub fn bench_clear_registered() {
    BENCH_REGISTERED.with(|registered| *registered.borrow_mut() = None);
}

/// The named error for an id whose share file the scan did not find.
#[cfg(any(windows, test, target_os = "macos"))]
fn share_backing_error(allocation_id: u64) -> BufferRegistrationError {
    let Some(path) = crate::native_metal::pso::allocation_path(allocation_id) else {
        return BufferRegistrationError::ShareDirectory(
            "no VICTORY_METAL_SHARE_DIR: the guest cannot name the allocation's share file"
                .to_string(),
        );
    };
    let shown = path.display().to_string();
    match std::fs::metadata(&path) {
        Ok(metadata) if metadata.is_file() && metadata.len() > 0 => {
            // A present, nonempty file the scan skipped is not a case the 16
            // hex digit name allows; keep the refusal named either way.
            BufferRegistrationError::MissingShareBacking {
                allocation_id,
                path: shown,
            }
        }
        Ok(_) => BufferRegistrationError::EmptyShareBacking {
            allocation_id,
            path: shown,
        },
        Err(_) => BufferRegistrationError::MissingShareBacking {
            allocation_id,
            path: shown,
        },
    }
}

/// Registers the share allocation one guest buffer address and length name.
///
/// A convenience form of [`register_guest_buffers`] for the single-buffer
/// paths.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_guest_buffer(
    address: u64,
    len: u64,
) -> Result<GuestRange, BufferRegistrationError> {
    let mut ranges = register_guest_buffers(&[(address, len)])?;
    Ok(ranges.remove(0))
}

/// Registers both buffers one buffer copy names, ascending by allocation id.
///
/// The returned ranges keep the caller's `(source, destination)` order, so a
/// copy can build both wire identities from the ranges that were actually
/// registered.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_copy_buffers(
    source: (u64, u64),
    destination: (u64, u64),
) -> Result<(GuestRange, GuestRange), BufferRegistrationError> {
    let mut ranges = register_guest_buffers(&[source, destination])?;
    let destination = ranges.pop().expect("two ranges were resolved");
    let source = ranges.pop().expect("two ranges were resolved");
    Ok((source, destination))
}

/// One guest buffer window an operation reads or writes: the share range the
/// resolver returned, the exact in-allocation byte offset of the operation's
/// first byte, and the operation's own byte length.
///
/// A command names the `(allocation_id, generation, offset, length)` a
/// subrange operation touches, never the whole resource it sits in: a
/// multi-chunk allocation whose page table has a gap outside the touched bytes
/// still resolves, while the touched window keeps its exact offset.
#[cfg(any(windows, test, target_os = "macos"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestWindow {
    /// The resolved share range (the page-rounded window the resolver named).
    pub range: GuestRange,
    /// In-allocation byte offset of the first touched byte: the window's page
    /// offset plus the guest address's in-page byte.
    pub offset: u64,
    /// The operation's exact byte length.
    pub length: u64,
}

#[cfg(any(windows, test, target_os = "macos"))]
impl GuestWindow {
    /// A zero window, for a caller's fixed-size output array.
    pub const EMPTY: Self = Self {
        range: GuestRange {
            allocation_id: 0,
            generation: 0,
            byte_offset: 0,
            size: 0,
        },
        offset: 0,
        length: 0,
    };
}

/// The exact in-allocation byte offset of `address` inside `range`.
///
/// The resolver returns a page-aligned window, so the guest address's in-page
/// byte is added back. `None` only if the sum overflows `u64`, which a range
/// the resolver returned from a `usize` address cannot: never a clamped value.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn window_offset(range: &GuestRange, address: u64) -> Option<u64> {
    range
        .byte_offset
        .checked_add(address & (crate::native_metal::bindings::PAGE - 1))
}

/// The exact guest subrange one `ExecuteIndirect` argument read touches:
/// `max * stride` bytes at `offset` inside the argument buffer.
///
/// `None` when the records leave the buffer or any step overflows. It is the
/// records the command reads, never the whole multi-chunk resource the guest
/// bound, so a gap outside them cannot refuse the command.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn indirect_argument_region(
    address: u64,
    size: u64,
    offset: u64,
    max: u32,
    stride: u32,
) -> Option<(u64, u64)> {
    let len = u64::from(max).checked_mul(u64::from(stride))?;
    let end = offset.checked_add(len)?;
    if end > size {
        return None;
    }
    Some((address.checked_add(offset)?, len))
}

/// The exact 4-byte guest subrange one `ExecuteIndirect` count read touches.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn indirect_count_region(counter: u64, size: u64, offset: u64) -> Option<(u64, u64)> {
    let end = offset.checked_add(4)?;
    if end > size {
        return None;
    }
    Some((counter.checked_add(offset)?, 4))
}

/// The exact guest subrange one `CopyBufferRegion` side touches: `len` bytes at
/// `offset` inside a buffer of `size`.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn buffer_region(address: u64, size: u64, offset: u64, len: u64) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let end = offset.checked_add(len)?;
    if end > size {
        return None;
    }
    Some((address.checked_add(offset)?, len))
}

/// Resolves the exact subrange `[address, address + len)` an operation touches
/// and computes its in-allocation offset.
///
/// Nothing is registered and nothing is pinned: this is the shape a call site
/// needs before it can build its wire binding. The whole range is resolved, not
/// a prefix: `len` is the operation's own length.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn resolve_guest_window(
    resolver: &dyn GuestRangeResolver,
    address: u64,
    len: u64,
) -> Result<GuestWindow, BufferRegistrationError> {
    let range = resolve_guest_buffer(resolver, address, len)?;
    let offset = window_offset(&range, address).ok_or(BufferRegistrationError::InvalidBinding {
        address,
        len,
        reason: "the guest window offset overflows",
    })?;
    Ok(GuestWindow {
        range,
        offset,
        length: len,
    })
}

/// Registers every share allocation the guest windows in `ranges` name.
///
/// Each `(address, len)` is resolved exactly once through the installed
/// [`GuestRangeResolver`] (`NoResolver` when none is installed), then the
/// distinct allocations are registered ascending by id because the host accepts
/// only increasing kind 2 ids. The returned windows keep the caller's order and
/// carry the exact in-allocation offset of the first touched byte. A second
/// call for an already registered set issues no frame.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_guest_windows(
    ranges: &[(u64, u64)],
) -> Result<Vec<GuestWindow>, BufferRegistrationError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let resolver = bindings::resolver().ok_or(BufferRegistrationError::NoResolver)?;
    let mut windows = Vec::with_capacity(ranges.len());
    for &(address, len) in ranges {
        windows.push(resolve_guest_window(&*resolver, address, len)?);
    }
    // Register in ascending allocation order even when the caller named the
    // source and destination the other way round.
    let mut order: Vec<usize> = (0..windows.len()).collect();
    order.sort_by_key(|&index| windows[index].range.allocation_id);
    for index in order {
        register_resolved_range(&windows[index].range)?;
    }
    Ok(windows)
}

/// Registers every share allocation the guest buffers in `ranges` name.
///
/// This is [`register_guest_windows`] without the in-allocation offset; the
/// returned ranges keep the caller's order.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_guest_buffers(
    ranges: &[(u64, u64)],
) -> Result<Vec<GuestRange>, BufferRegistrationError> {
    Ok(register_guest_windows(ranges)?
        .into_iter()
        .map(|window| window.range)
        .collect())
}

/// Registers the share allocation a range another helper already resolved
/// names, without resolving (and therefore without pinning) it a second time.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_resolved_range(range: &GuestRange) -> Result<(), BufferRegistrationError> {
    checked_guest_range(range)?;
    register_allocation_entry(range.allocation_id)
}

/// Generation of the last title-memory map the guest sent (ADR-055).
static TITLE_MAP_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Guest-side title-map send counters (ADR-058).
///
/// Host counters say whether a map *arrived*; these say why the guest sent
/// nothing: no resolver, no host-visible mapping, no live session, an unchanged
/// content digest, or a refusal the submission path swallowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TitleMapSendStats {
    /// Calls to [`sync_title_memory_map`].
    pub syncs: u64,
    /// Calls disabled by `VICTORY_METAL_TITLE_MEMORY_MAP=0`.
    pub disabled: u64,
    /// Calls with no installed [`GuestRangeResolver`].
    pub no_resolver: u64,
    /// Calls whose resolver enumerated no host-visible mapping.
    pub no_mappings: u64,
    /// Calls with no live native session.
    pub no_session: u64,
    /// Calls whose map was byte-identical to the last sent one.
    pub unchanged: u64,
    /// Calls that sent at least one chunk.
    pub sent: u64,
    /// Calls the transport refused or failed (the submission still proceeds).
    pub failed: u64,
    /// Ranges the resolver enumerated on the most recent call.
    pub ranges: u64,
}

static TITLE_MAP_SYNCS: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_DISABLED: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_NO_RESOLVER: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_NO_MAPPINGS: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_NO_SESSION: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_UNCHANGED: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_SENT: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_FAILED: AtomicU64 = AtomicU64::new(0);
static TITLE_MAP_RANGES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of the guest-side title-map send counters (ADR-058).
///
/// Process-wide, like the host counters: one guest process serves one session.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn title_map_send_stats() -> TitleMapSendStats {
    TitleMapSendStats {
        syncs: TITLE_MAP_SYNCS.load(Ordering::Relaxed),
        disabled: TITLE_MAP_DISABLED.load(Ordering::Relaxed),
        no_resolver: TITLE_MAP_NO_RESOLVER.load(Ordering::Relaxed),
        no_mappings: TITLE_MAP_NO_MAPPINGS.load(Ordering::Relaxed),
        no_session: TITLE_MAP_NO_SESSION.load(Ordering::Relaxed),
        unchanged: TITLE_MAP_UNCHANGED.load(Ordering::Relaxed),
        sent: TITLE_MAP_SENT.load(Ordering::Relaxed),
        failed: TITLE_MAP_FAILED.load(Ordering::Relaxed),
        ranges: TITLE_MAP_RANGES.load(Ordering::Relaxed),
    }
}

/// Sends the guest's VA → share-allocation map when it changed (ADR-055).
///
/// The ranges come from the installed [`GuestRangeResolver::mappings`]: the
/// views the guest actually mapped, never a guess. A process without a
/// resolver, or with no host-visible mapping, sends nothing. The send is
/// opt-out with `VICTORY_METAL_TITLE_MEMORY_MAP=0`, which keeps a new guest
/// on an older host (that host refuses the kind explicitly, it does not
/// misread it).
///
/// Returns whether a frame was sent. A transport problem is returned, but
/// callers on the submission path may treat it as non-fatal: the page table is
/// an optimization for shaders that use title memory, and dropping the frame
/// never changes an existing submission's bytes. Every outcome is counted
/// ([`title_map_send_stats`]) and a refusal is logged, so a boot that reads no
/// live table can say whether the guest had nothing to send or the host said
/// no.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn sync_title_memory_map() -> Result<bool, NativeQueueError> {
    TITLE_MAP_SYNCS.fetch_add(1, Ordering::Relaxed);
    if std::env::var_os("VICTORY_METAL_TITLE_MEMORY_MAP").is_some_and(|value| value == "0") {
        TITLE_MAP_DISABLED.fetch_add(1, Ordering::Relaxed);
        return Ok(false);
    }
    let Some(resolver) = bindings::resolver() else {
        TITLE_MAP_NO_RESOLVER.fetch_add(1, Ordering::Relaxed);
        return Ok(false);
    };
    let mappings = resolver.mappings();
    TITLE_MAP_RANGES.store(mappings.len() as u64, Ordering::Relaxed);
    if mappings.is_empty() {
        TITLE_MAP_NO_MAPPINGS.fetch_add(1, Ordering::Relaxed);
        return Ok(false);
    }
    let ranges: Vec<victory_metal::title_map::Range> = mappings
        .into_iter()
        .map(|mapping| victory_metal::title_map::Range {
            guest_address: mapping.guest_address,
            allocation_id: mapping.allocation_id,
            byte_offset: mapping.byte_offset,
            length: mapping.length,
        })
        .collect();
    let mut queue = native_queue();
    let Some(client) = queue.sink_mut().client_mut() else {
        TITLE_MAP_NO_SESSION.fetch_add(1, Ordering::Relaxed);
        return Ok(false);
    };
    let generation = u32::try_from(
        TITLE_MAP_GENERATION.fetch_add(1, Ordering::Relaxed) % u64::from(u32::MAX - 1) + 1,
    )
        .unwrap_or(1);
    match client.send_title_memory_map(generation, &ranges) {
        Ok(sent) => {
            if sent {
                TITLE_MAP_SENT.fetch_add(1, Ordering::Relaxed);
            } else {
                TITLE_MAP_UNCHANGED.fetch_add(1, Ordering::Relaxed);
            }
            Ok(sent)
        }
        Err(error) => {
            TITLE_MAP_FAILED.fetch_add(1, Ordering::Relaxed);
            // The submission path calls this with `let _ =`; a refused map is
            // metadata, never a changed submission, but it must not vanish.
            tracing::warn!(
                reason = %error,
                "VICTORY_BACKEND=metal: the host did not take the title-memory map"
            );
            Err(error)
        }
    }
}

/// Resolves one guest buffer range through `resolver` without pinning it.
#[cfg(any(windows, test, target_os = "macos"))]
fn resolve_guest_buffer(
    resolver: &dyn GuestRangeResolver,
    address: u64,
    len: u64,
) -> Result<GuestRange, BufferRegistrationError> {
    if address == 0 {
        return Err(BufferRegistrationError::InvalidBinding {
            address,
            len,
            reason: "the guest address is zero",
        });
    }
    if len == 0 {
        return Err(BufferRegistrationError::InvalidBinding {
            address,
            len,
            reason: "the guest range is empty",
        });
    }
    let range =
        resolver
        .resolve(address, len)
        .map_err(|reason| BufferRegistrationError::Unresolved {
            address,
            len,
            reason,
        })?;
    checked_guest_range(&range)?;
    Ok(range)
}

/// Slots in the per-thread guest-window cache.
///
/// The live stream rebinds a small working set of argument, count and
/// descriptor buffers; a direct-mapped table this size removes the resolver
/// call from every repeat while staying bounded (no per-op allocation).
#[cfg(any(windows, test, target_os = "macos"))]
const WINDOW_CACHE_SLOTS: usize = 512;

/// One cached resolution: the page-aligned window key (`page`, `pages`) and the
/// share range it resolved to.
#[cfg(any(windows, test, target_os = "macos"))]
#[derive(Clone, Copy)]
struct WindowCacheEntry {
    page: u64,
    pages: u64,
    range: GuestRange,
}

#[cfg(any(windows, test, target_os = "macos"))]
thread_local! {
    /// The per-thread window cache and the resolver generation it was built
    /// under. A changed resolver (or a remapped title page, which bumps the
    /// same generation) clears it.
    static WINDOW_CACHE: std::cell::RefCell<Option<(u64, Box<[Option<WindowCacheEntry>]>)>> =
        const { std::cell::RefCell::new(None) };
}

/// The window key of `[address, address + len)`: its first page and how many
/// pages it spans. Two calls with the same key name the same backing window,
/// whatever the in-page byte or the exact length.
#[cfg(any(windows, test, target_os = "macos"))]
#[inline]
fn window_key(address: u64, len: u64) -> (u64, u64) {
    let page = address / crate::native_metal::bindings::PAGE;
    let within = address % crate::native_metal::bindings::PAGE;
    let pages = within
        .saturating_add(len)
        .div_ceil(crate::native_metal::bindings::PAGE)
        .max(1);
    (page, pages)
}

/// Resolves one window, reusing a cached resolution for the same page span.
///
/// A refusal is never cached: a range that names no backing stays a named
/// error on every call. A hit costs one hash of the key and a compare.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn resolve_guest_window_cached(
    resolver: &dyn GuestRangeResolver,
    address: u64,
    len: u64,
) -> Result<GuestWindow, BufferRegistrationError> {
    if address == 0 || len == 0 {
        // Keep the same named refusals as the uncached path.
        return resolve_guest_window(resolver, address, len);
    }
    let (page, pages) = window_key(address, len);
    let generation = crate::native_metal::bindings::resolver_generation();
    let index = (page.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ pages.rotate_left(29))
        as usize
        % WINDOW_CACHE_SLOTS;
    let hit = WINDOW_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let (cached_generation, entries) = slot
            .get_or_insert_with(|| {
                (
                    generation,
                    vec![None; WINDOW_CACHE_SLOTS].into_boxed_slice(),
                )
            });
        if *cached_generation != generation {
            *cached_generation = generation;
            entries.fill(None);
        }
        entries[index]
            .filter(|entry| entry.page == page && entry.pages == pages)
            .map(|entry| entry.range)
    });
    let range = match hit {
        Some(range) => range,
        None => {
            let range = resolve_guest_buffer(resolver, address, len)?;
            WINDOW_CACHE.with(|cell| {
                if let Some((_, entries)) = cell.borrow_mut().as_mut() {
                    entries[index] = Some(WindowCacheEntry {
                        page,
                        pages,
                        range,
                    });
                }
            });
            range
        }
    };
    let offset = window_offset(&range, address).ok_or(BufferRegistrationError::InvalidBinding {
        address,
        len,
        reason: "the guest window offset overflows",
    })?;
    Ok(GuestWindow {
        range,
        offset,
        length: len,
    })
}

/// Slots in the per-thread allocation-registration cache (a power of two).
#[cfg(any(windows, test, target_os = "macos"))]
const REGISTERED_CACHE_SLOTS: usize = 1024;

#[cfg(any(windows, test, target_os = "macos"))]
thread_local! {
    /// Allocation ids [`register_allocation_cached`] already registered,
    /// direct-mapped: slot `id & (SLOTS - 1)` holds the last accepted id that
    /// hashed there (0 means empty; ids are never zero).
    ///
    /// A hit is equivalent to [`register_allocation_entry`]'s own
    /// `session_allocation_registered` early return: the host's registry only
    /// grows, so an id once accepted stays accepted. A different id that maps
    /// to the same slot is a miss and re-registers (idempotent); a refusal is
    /// never cached.
    static REGISTERED_CACHE: std::cell::RefCell<[u64; REGISTERED_CACHE_SLOTS]> =
        const { std::cell::RefCell::new([0; REGISTERED_CACHE_SLOTS]) };
}

/// Makes sure the host has `allocation_id`, without the client round trip on a
/// repeat.
///
/// The first registration of an id goes through
/// [`register_allocation_entry`] unchanged (ordering, share-directory discovery
/// and named refusals are all its own). Later calls are one thread-local array
/// read and compare, with no hash and no allocation.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_allocation_cached(
    allocation_id: u64,
) -> Result<(), BufferRegistrationError> {
    if allocation_id == 0 {
        return register_allocation_entry(allocation_id);
    }
    let slot = (allocation_id as usize) & (REGISTERED_CACHE_SLOTS - 1);
    let known = REGISTERED_CACHE.with(|cache| cache.borrow()[slot] == allocation_id);
    if known {
        return Ok(());
    }
    register_allocation_entry(allocation_id)?;
    REGISTERED_CACHE.with(|cache| cache.borrow_mut()[slot] = allocation_id);
    Ok(())
}

/// Resolves and registers up to `out.len()` guest windows, without allocating.
///
/// [`register_guest_windows`]'s contract, but the caller supplies the output
/// buffer and the pass runs through [`resolve_guest_window_cached`] and
/// [`register_allocation_cached`]. Registration still happens ascending by
/// allocation id: a new allocation must reach the host before a command names
/// it. Returns how many windows were written.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_guest_windows_into(
    resolver: &dyn GuestRangeResolver,
    ranges: &[(u64, u64)],
    out: &mut [GuestWindow],
) -> Result<usize, BufferRegistrationError> {
    if ranges.is_empty() {
        return Ok(0);
    }
    if ranges.len() > out.len() {
        return Err(BufferRegistrationError::InvalidBinding {
            address: 0,
            len: 0,
            reason: "the caller's window buffer is too small",
        });
    }
    for (index, &(address, len)) in ranges.iter().enumerate() {
        out[index] = resolve_guest_window_cached(resolver, address, len)?;
    }
    // Ascending by allocation id, in a fixed small order array: the caller
    // never passes more windows than the wire binds (two for indirect).
    let mut order = [0usize; 4];
    let count = ranges.len();
    debug_assert!(count <= order.len(), "callers pass at most four windows");
    for (index, slot) in order.iter_mut().enumerate().take(count) {
        *slot = index;
    }
    for i in 1..count {
        let mut j = i;
        while j > 0 && out[order[j - 1]].range.allocation_id > out[order[j]].range.allocation_id {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    for &index in order.iter().take(count) {
        register_allocation_cached(out[index].range.allocation_id)?;
    }
    Ok(count)
}

/// Rejects a range no kind 2 registration can name.
#[cfg(any(windows, test, target_os = "macos"))]
fn checked_guest_range(range: &GuestRange) -> Result<(), BufferRegistrationError> {
    if range.allocation_id == 0 {
        return Err(BufferRegistrationError::InvalidRange {
            allocation_id: 0,
            reason: "the resolved range names no share allocation",
        });
    }
    if range.generation != victory_metal::guest_ipc::REGISTRATION_GENERATION {
        return Err(BufferRegistrationError::InvalidRange {
            allocation_id: range.allocation_id,
            reason: "the range's generation is not the host's kind 2 generation",
        });
    }
    if range.size == 0 {
        return Err(BufferRegistrationError::InvalidRange {
            allocation_id: range.allocation_id,
            reason: "the resolved range has no backing bytes",
        });
    }
    Ok(())
}

// ------------------------------------------------- named range refusals

/// The most distinct guest ranges a boot names. A title that binds the same
/// backing for every draw names it once and then counts; a boot that touches
/// more distinct unbacked ranges than this folds the rest into one aggregate
/// so the log cannot grow with the frame count.
pub(crate) const MAX_NAMED_RANGE_REFUSALS: usize = 64;

/// One refused guest range, as the census counts it.
#[derive(Default)]
struct RangeRefusal {
    count: u64,
    branch: &'static str,
}

/// The bounded census over refused guest ranges.
#[derive(Default)]
struct RangeRefusalCensus {
    /// Keyed by the exact `(address, len)` the resolver was asked for.
    named: std::collections::HashMap<(u64, u64), RangeRefusal>,
    /// Distinct ranges seen after the naming cap; only their total is kept.
    overflow: u64,
    total: u64,
}

impl RangeRefusalCensus {
    /// Counts one refusal and logs the first occurrence of a named range.
    ///
    /// The log line carries the branch (`heap_table`, `title_address_table`
    /// or `xmem_share_table`), the count of refusals for that exact range,
    /// the table's range when the branch owns one, and the resolver's own
    /// reason. Repeats only move the count: one line per distinct range, at
    /// most [`MAX_NAMED_RANGE_REFUSALS`] of them, plus one aggregate line.
    fn note(
        &mut self,
        address: u64,
        len: u64,
        branch: crate::resource::RangeRefusalBranch,
        reason: &str,
    ) {
        self.total = self.total.saturating_add(1);
        let key = (address, len);
        if let Some(entry) = self.named.get_mut(&key) {
            entry.count = entry.count.saturating_add(1);
            // Logarithmic reminders: bounded by the count's bit width, never
            // one line per draw.
            if entry.count.is_power_of_two() {
                tracing::warn!(
                    address = format_args!("{address:#x}"),
                    bytes = len,
                    branch = entry.branch,
                    count = entry.count,
                    reason,
                    "VICTORY_BACKEND=metal: a guest range is still refused"
                );
            }
            return;
        }
        if self.named.len() >= MAX_NAMED_RANGE_REFUSALS {
            let first = self.overflow == 0;
            self.overflow = self.overflow.saturating_add(1);
            if first {
                tracing::warn!(
                    named = MAX_NAMED_RANGE_REFUSALS,
                    "VICTORY_BACKEND=metal: further disturbed guest ranges are counted, not named"
                );
            }
            return;
        }
        self.named.insert(
            key,
            RangeRefusal {
                count: 1,
                branch: branch.name(),
            },
        );
        let range = branch.range();
        tracing::warn!(
            address = format_args!("{address:#x}"),
            bytes = len,
            branch = branch.name(),
            heap = ?range,
            reason,
            "VICTORY_BACKEND=metal: a guest range is refused"
        );
    }

    /// The aggregate numbers: `(named, distinct refusals, overflow, total)`.
    #[cfg(test)]
    fn counts(&self) -> (usize, u64, u64, u64) {
        (
            self.named.len(),
            self.named.values().map(|entry| entry.count).sum(),
            self.overflow,
            self.total,
        )
    }
}

static RANGE_REFUSALS: std::sync::LazyLock<std::sync::Mutex<RangeRefusalCensus>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(RangeRefusalCensus::default()));

/// Counts one refused guest range against the bounded census, naming the
/// branch that rejected it on the first occurrence.
///
/// This is the single place a refusal is counted, so a range refused for
/// every draw costs one line and a running count, never a line per draw.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn note_refused_guest_range(
    address: u64,
    len: u64,
    branch: crate::resource::RangeRefusalBranch,
    reason: impl std::fmt::Display,
) {
    let reason = reason.to_string();
    RANGE_REFUSALS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .note(address, len, branch, &reason);
    note_refused_range_for_overlap(address, len);
}

// ------------------------------------------------- live bindings over refusals

/// The most distinct ranges each side of the overlap census keeps. The same cap
/// as the named refusals: a boot's refused set fits, and beyond it the counters
/// simply stop growing instead of the table growing with the title.
pub(crate) const MAX_OVERLAP_RANGES: usize = MAX_NAMED_RANGE_REFUSALS;

/// One refused guest range, as the overlap census keeps it.
struct OverlapRange {
    address: u64,
    len: u64,
    /// Whether a live binding has been seen over this range (counted once).
    referenced: bool,
}

/// The bounded VA ranges on both sides of one refused range.
#[derive(Default)]
struct RefusalOverlapCensus {
    refused: Vec<OverlapRange>,
    /// Ranges a binding resolved to successfully. A refused range is only a
    /// problem for the draws when a *different*, live binding covers bytes in
    /// it: the range that was itself refused never counts.
    live: Vec<(u64, u64)>,
    /// Distinct refused ranges a live binding covers, and their total bytes.
    referenced: u64,
    referenced_bytes: u64,
}

impl RefusalOverlapCensus {
    fn holds(&self, address: u64, len: u64) -> bool {
        self.refused
            .iter()
            .any(|held| held.address == address && held.len == len)
    }

    fn live_holds(&self, address: u64, len: u64) -> bool {
        self.live.iter().any(|held| *held == (address, len))
    }

    /// Marks every unreferenced refused range a live range overlaps.
    fn reference_live(&mut self, address: u64, len: u64) {
        let mut referenced = 0u64;
        let mut bytes = 0u64;
        for held in &mut self.refused {
            if held.referenced || !overlaps(address, len, held.address, held.len) {
                continue;
            }
            held.referenced = true;
            referenced = referenced.saturating_add(1);
            bytes = bytes.saturating_add(held.len);
        }
        self.referenced = self.referenced.saturating_add(referenced);
        self.referenced_bytes = self.referenced_bytes.saturating_add(bytes);
    }

    /// Marks the refused range when any live range already overlaps it.
    fn reference_refusal(&mut self, address: u64, len: u64) {
        if self
            .live
            .iter()
            .any(|&(live_address, live_len)| overlaps(live_address, live_len, address, len))
            && let Some(held) = self
                .refused
                .iter_mut()
                .find(|held| held.address == address && held.len == len)
            && !held.referenced
        {
            held.referenced = true;
            self.referenced = self.referenced.saturating_add(1);
            self.referenced_bytes = self.referenced_bytes.saturating_add(held.len);
        }
    }
}

/// Whether two VA ranges share a byte; a zero length covers nothing.
fn overlaps(address: u64, len: u64, other: u64, other_len: u64) -> bool {
    if len == 0 || other_len == 0 {
        return false;
    }
    address < other.saturating_add(other_len) && other < address.saturating_add(len)
}

static REFUSAL_OVERLAP: std::sync::LazyLock<std::sync::Mutex<RefusalOverlapCensus>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(RefusalOverlapCensus::default()));

/// Records a refused range on the overlap census's side.
fn note_refused_range_for_overlap(address: u64, len: u64) {
    let mut census = REFUSAL_OVERLAP
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if len == 0 || census.holds(address, len) || census.refused.len() >= MAX_OVERLAP_RANGES {
        return;
    }
    census.refused.push(OverlapRange {
        address,
        len,
        referenced: false,
    });
    census.reference_refusal(address, len);
}

/// Records a guest range a live binding resolved to.
///
/// Called for every successful resolution through the installed resolver, which
/// is the one path every vertex, index, root CBV/root-view, descriptor-range and
/// upload binding goes through. When it covers bytes of a range the share table
/// refused, that refused range is referenced: the host has been told to draw
/// from a block it could not map as a whole, and Boot #50 can say so without a
/// rerun of the audit. Bounded on both sides, so this cannot grow with the
/// frame count.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn note_live_binding_range(address: u64, len: u64) {
    if len == 0 {
        return;
    }
    let mut census = REFUSAL_OVERLAP
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if !census.live_holds(address, len) && census.live.len() < MAX_OVERLAP_RANGES {
        census.live.push((address, len));
    }
    census.reference_live(address, len);
}

/// `(refused ranges referenced by a live binding, their total bytes)`.
///
/// Both are bounded by [`MAX_OVERLAP_RANGES`]; the bytes are the refused
/// ranges' own lengths, so the number is comparable with the refused total.
pub(crate) fn live_binding_refusal_counts() -> (u64, u64) {
    let census = REFUSAL_OVERLAP
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    (census.referenced, census.referenced_bytes)
}

/// Empties the overlap census: tests start each case from a known state.
#[cfg(test)]
pub(crate) fn reset_live_binding_refusals() {
    *REFUSAL_OVERLAP
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = RefusalOverlapCensus::default();
}

/// The census numbers, for the tests: `(named, refusals they count, overflow,
/// total)`.
#[cfg(test)]
pub(crate) fn guest_range_refusal_counts() -> (usize, u64, u64, u64) {
    RANGE_REFUSALS
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .counts()
}

/// Empties the range refusal census: tests start each case from a known
/// state.
#[cfg(test)]
pub(crate) fn reset_guest_range_refusals() {
    *RANGE_REFUSALS
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = RangeRefusalCensus::default();
}

/// Why the created-range resolver refused a guest range, under fixed names.
///
/// The per-range census above names the address once and counts repeats; this
/// is its class, which the cumulative command census publishes. Boot #48
/// refused 30 distinct ranges (336.5 MB) with no class total, so the largest
/// block of unnameable guest memory could not be compared between boots.
pub(crate) mod created_range_refusals {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// The share table knows the range but it is not one contiguous shared
    /// allocation (the fragmented startup allocation).
    pub(crate) const FRAGMENTED_XMEM: usize = 0;
    /// Committed title memory with no host-visible share backing: the share
    /// table's own name for memory this backend did not create.
    pub(crate) const BACKEND_COMMITTED: usize = 1;
    /// A range inside a heap this backend created.
    pub(crate) const HEAP_TABLE: usize = 2;
    /// A range at an address the title mapped itself.
    pub(crate) const TITLE_ADDRESS_TABLE: usize = 3;
    /// The share table has no range at the address (`no shared xmem range`).
    pub(crate) const XMEM_UNBACKED: usize = 4;
    /// The share table refused the range for a reason other than its backing.
    pub(crate) const SHARE_TABLE_MISS: usize = 5;
    /// The provider could not pin or retire the backing range.
    pub(crate) const PIN_FAILED: usize = 6;
    /// The guest address or descriptor handle was malformed.
    pub(crate) const MALFORMED: usize = 7;
    /// The share table knows the range, but a page of it belongs to a section
    /// with no share file (the pagefile fallback): no share id may name it.
    /// Split from [`FRAGMENTED_XMEM`] because the fix differs: this one needs a
    /// share record for that memory, not a multi-slice window.
    pub(crate) const FRAGMENTED_FOREIGN_PAGE: usize = 8;

    /// The static counter names, in the order of the constants above.
    pub(crate) const NAMES: [&str; 9] = [
        "fragmented-xmem",
        "backend-committed",
        "heap-table",
        "title-address-table",
        "xmem-unbacked",
        "share-table-miss",
        "pin-failed",
        "malformed",
        "fragmented-foreign-page",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// Counts one refusal class.
    pub(crate) fn note(reason: usize) {
        if let Some(count) = COUNTS.get(reason) {
            count.fetch_add(1, Relaxed);
        }
    }

    /// The counters, in [`NAMES`] order.
    pub(crate) fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|index| COUNTS[index].load(Relaxed))
    }

    /// Zeroes every counter: tests start from a known state.
    #[cfg(test)]
    pub(crate) fn reset() {
        for count in &COUNTS {
            count.store(0, Relaxed);
        }
    }
}

/// Why a bound heap's resolved share allocation could not be registered.
///
/// Distinct from [`created_range_refusals`]: the resolver proved the heap's
/// backing here, so the refusal happened at the kind-2 registration seam. The
/// kind-2 ledger accepts only increasing ids, so an older id (below the
/// watermark) is refused by name and counted; the watermark is not worked
/// around.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) mod heap_registration_refusals {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::BufferRegistrationError;

    /// The ledger's last accepted id is above this allocation's id.
    pub(crate) const BELOW_KIND2_WATERMARK: usize = 0;
    /// The id names no share file (or an empty one), so no length exists.
    pub(crate) const NO_SHARE_BACKING: usize = 1;
    /// Another named refusal (missing resolver, invalid range, transport).
    pub(crate) const OTHER: usize = 2;

    /// The static counter names, in the order of the constants above.
    pub(crate) const NAMES: [&str; 3] = [
        "below-kind2-watermark",
        "no-share-backing",
        "other",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// The class of one heap registration refusal.
    pub(crate) fn class(error: &BufferRegistrationError) -> usize {
        match error {
            BufferRegistrationError::Decreasing { .. } => BELOW_KIND2_WATERMARK,
            BufferRegistrationError::MissingShareBacking { .. }
            | BufferRegistrationError::EmptyShareBacking { .. } => NO_SHARE_BACKING,
            _ => OTHER,
        }
    }

    /// Counts one refusal class.
    pub(crate) fn note(class: usize) {
        if let Some(count) = COUNTS.get(class) {
            count.fetch_add(1, Relaxed);
        }
    }

    /// The counters, in [`NAMES`] order.
    pub(crate) fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|index| COUNTS[index].load(Relaxed))
    }

    /// Zeroes every counter: tests start from a known state.
    #[cfg(test)]
    pub(crate) fn reset() {
        for count in &COUNTS {
            count.store(0, Relaxed);
        }
    }
}

/// The created-range refusals by class, with zeroes omitted, for the
/// cumulative command census line.
///
/// The overlap census rides along under its own names, so the one published
/// line answers "does a draw bind bytes in a refused range?" without a second
/// log field: `refused_ranges_referenced_by_live_binding` is the count of
/// distinct refused ranges a live binding covers and the `_bytes` entry their
/// total length (zero omitted). The null-handle census rides along the same
/// way, so a call that used to answer success with a null pointer is named in
/// the same line instead of only in a one-shot warning.
pub(crate) fn created_range_refusal_pairs() -> Vec<(&'static str, u64)> {
    let mut pairs: Vec<(&'static str, u64)> = created_range_refusals::NAMES
        .iter()
        .copied()
        .zip(created_range_refusals::counts())
        .filter(|(_, count)| *count != 0)
        .collect();
    let (count, bytes) = live_binding_refusal_counts();
    if count != 0 {
        pairs.push(("refused_ranges_referenced_by_live_binding", count));
        pairs.push(("refused_ranges_referenced_by_live_binding_bytes", bytes));
    }
    pairs.extend(null_handle_refusals::pairs());
    pairs
}

/// Handles a call handed the title that named nothing, under fixed classes.
///
/// Every class here used to read as success: `Map` wrote a null data pointer
/// and answered `S_OK`, a buffer or target texture whose creation-time host
/// registration was refused still reported success, and a zero GPU address was
/// counted only as a telemetry call failure with no class. A boot that then
/// stores through the null pointer dies at address zero with no named cause
/// (the `+0x23cf683` fault of Boots 176–178), so each refusal has its own
/// class, is counted, and is named once per session. Bounded by construction:
/// one line per class, no address, no payload, and the counters are read by
/// [`created_range_refusal_pairs`] for the cumulative census.
pub(crate) mod null_handle_refusals {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

    /// `Map` on a resource whose host memory is null. The call now answers
    /// `E_OUTOFMEMORY` instead of writing a null data pointer with `S_OK`.
    pub(crate) const MAP_WITHOUT_BACKING: usize = 0;
    /// `Map` on a null resource pointer, which used to be dereferenced here.
    pub(crate) const MAP_WITHOUT_RESOURCE: usize = 1;
    /// A buffer whose creation-time host registration the host refused. The
    /// resource still exists (creation is `S_OK` on a valid object) and the
    /// refusal is `S_FALSE`, never success.
    #[cfg(windows)]
    pub(crate) const BUFFER_REGISTRATION_REFUSED: usize = 2;
    /// A target texture whose creation-time host registration was refused; the
    /// same `S_FALSE` degradation as a buffer's.
    #[cfg(any(windows, test))]
    pub(crate) const TEXTURE_REGISTRATION_REFUSED: usize = 3;
    /// `GetGpuVirtualAddress` answered zero for a resource that exists. The
    /// call has no error channel, so the zero is named here instead.
    pub(crate) const ZERO_GPU_ADDRESS: usize = 4;
    /// `GetGpuVirtualAddress` on a null resource pointer.
    pub(crate) const ADDRESS_WITHOUT_RESOURCE: usize = 5;

    /// The static class names, in the order of the constants above.
    pub(crate) const NAMES: [&str; 6] = [
        "map-without-backing",
        "map-without-resource",
        "buffer-registration-refused",
        "texture-registration-refused",
        "zero-gpu-address",
        "address-without-resource",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
    static NAMED: [AtomicBool; NAMES.len()] = [const { AtomicBool::new(false) }; NAMES.len()];

    /// Counts one refusal and names its class the first time this session.
    ///
    /// An unknown class is ignored rather than panicking: this is called from
    /// `extern "system"` paths that must not unwind.
    pub(crate) fn note(class: usize) {
        let Some(count) = COUNTS.get(class) else {
            return;
        };
        let total = count.fetch_add(1, Relaxed).saturating_add(1);
        if let Some(named) = NAMED.get(class)
            && !named.swap(true, Relaxed)
        {
            tracing::warn!(
                class = NAMES[class],
                total,
                "a native call that used to report success refused a null handle"
            );
        }
    }

    /// The counters, in [`NAMES`] order.
    pub(crate) fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|index| COUNTS[index].load(Relaxed))
    }

    /// Zeroes every counter and its one-shot name flag: a test starts from a
    /// known state.
    #[cfg(test)]
    pub(crate) fn reset() {
        for count in &COUNTS {
            count.store(0, Relaxed);
        }
        for named in &NAMED {
            named.store(false, Relaxed);
        }
    }

    /// The classes with a non-zero count, for the cumulative census line.
    pub(crate) fn pairs() -> Vec<(&'static str, u64)> {
        NAMES
            .iter()
            .copied()
            .zip(counts())
            .filter(|(_, count)| *count != 0)
            .collect()
    }
}

/// The installed resolver, wrapped so a range inside memory this backend
/// created is refused by name.
///
/// The share resolver only knows the `xmem` tables: a D3D12 heap allocated
/// from host memory, or a resource at a title-mapped address, has no share
/// file and would otherwise be refused as `no shared xmem range`, which reads
/// like an `xmem` mapping bug. The wrapper leaves every range the share
/// table resolves untouched and only renames the refusal of a range this
/// backend's tables cover (see [`crate::resource::guest_range_branch`]).
#[cfg(any(windows, test, target_os = "macos"))]
pub struct CreatedRangeResolver {
    inner: std::sync::Arc<dyn GuestRangeResolver>,
}

#[cfg(any(windows, test, target_os = "macos"))]
impl CreatedRangeResolver {
    /// Wraps `inner`, the provider the process resolver was installed with.
    pub fn new(inner: std::sync::Arc<dyn GuestRangeResolver>) -> Self {
        Self { inner }
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
impl GuestRangeResolver for CreatedRangeResolver {
    fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        match self.inner.resolve(guest_address, len) {
            Ok(range) => {
                // Every binding the draws can use resolves through here
                // (vertex, index, root view, descriptor range, upload), so the
                // overlap census sees the live side without a second hook.
                note_live_binding_range(guest_address, len);
                Ok(range)
            }
            Err(error) => Err(created_range_refusal(guest_address, len, error)),
        }
    }

    /// A descriptor's bounds claim, clamped by the inner provider (the share
    /// provider's one page walk, not this wrapper's binary-search default).
    ///
    /// The refusal is renamed only when the clamp itself failed, i.e. when
    /// the descriptor's *first byte* has no share backing. Before Cycle 60 an
    /// unbounded (4 GiB) descriptor whose base lies in a share-backed resource
    /// at a title-mapped address failed its full-length resolve and was
    /// renamed `title-mapped address has no host-visible backing`, though the
    /// backing existed and only the claimed length passed it.
    fn resolve_clamped(
        &self,
        guest_address: u64,
        len: u64,
    ) -> Result<(GuestRange, u64), ResolveError> {
        match self.inner.resolve_clamped(guest_address, len) {
            Ok((range, clamped)) => {
                note_live_binding_range(guest_address, clamped);
                Ok((range, clamped))
            }
            Err(error) => Err(created_range_refusal(guest_address, len, error)),
        }
    }

    /// A registration probe: the allocation containing `guest_address`, with
    /// no refusal counted here. The caller (buffer creation) counts a genuine
    /// failure once with the buffer's own length, and a probe that succeeds
    /// after a gap elsewhere in the resource is not a refusal at all.
    fn resolve_prefix(&self, guest_address: u64) -> Result<GuestRange, ResolveError> {
        // Delegate the probe itself: the inner provider overrides this when
        // its one-byte resolution would cross a gap the allocation identity
        // does not (the share provider's page walk). Calling `inner.resolve`
        // here was the C71B seam that turned a resolvable allocation probe
        // into a refusal.
        self.inner.resolve_prefix(guest_address)
    }

    fn retain(&self, range: &GuestRange) -> Result<u64, ResolveError> {
        self.inner.retain(range)
    }

    fn retire(&self, token: u64) -> Result<(), ResolveError> {
        self.inner.retire(token)
    }

    /// Every host-visible mapping the inner provider enumerates.
    ///
    /// The trait default is empty, so leaving this out made
    /// [`sync_title_memory_map`] see zero mappings and send
    /// `TITLE_MAP_NO_MAPPINGS` on every call even when the share provider had
    /// ranges to send. The wrapper has no mappings of its own; it must not
    /// hide the inner ones.
    fn mappings(&self) -> Vec<GuestMapping> {
        self.inner.mappings()
    }
}

/// Counts one refused range and names it by the table that created it.
///
/// A range inside a heap or title-mapped resource this backend created is
/// renamed to that table's refusal; a range neither table covers keeps the
/// share resolver's own error.
#[cfg(any(windows, test, target_os = "macos"))]
fn created_range_refusal(guest_address: u64, len: u64, error: ResolveError) -> ResolveError {
    let branch = crate::resource::guest_range_branch(guest_address, len);
    let reason = created_range_refusal_reason(branch, &error);
    created_range_refusals::note(reason);
    // Count it once per distinct range and by class either way.
    note_refused_guest_range(guest_address, len, branch, &error);
    match branch.refusal() {
        Some(refusal) => ResolveError::Unsupported(refusal),
        None => error,
    }
}

/// Counts one creation-time allocation probe that failed, once and by name.
///
/// [`CreatedRangeResolver::resolve_prefix`] deliberately does not count its
/// own failure (a probe is not a binding), so the creation path reports it
/// here with the buffer's real length. That keeps the created-range classes
/// and the distinct-range census exact whether or not the wrapper is
/// installed, without counting the same failed probe twice.
#[cfg(windows)]
pub(crate) fn note_creation_refusal(address: u64, len: u64, error: &ResolveError) {
    let branch = crate::resource::guest_range_branch(address, len);
    let reason = created_range_refusal_reason(branch, error);
    created_range_refusals::note(reason);
    note_refused_guest_range(address, len, branch, error);
}

/// The fixed census class of one created-range refusal.
///
/// The branch says whether this backend created the memory; inside the share
/// table the resolver's own reason separates a fragmented allocation from
/// committed title memory with no share file, which are different fixes.
#[cfg(any(windows, test, target_os = "macos"))]
fn created_range_refusal_reason(
    branch: crate::resource::RangeRefusalBranch,
    error: &ResolveError,
) -> usize {
    use crate::resource::RangeRefusalBranch;
    match branch {
        RangeRefusalBranch::Heap(_) => created_range_refusals::HEAP_TABLE,
        RangeRefusalBranch::AtAddress(_) => created_range_refusals::TITLE_ADDRESS_TABLE,
        RangeRefusalBranch::ShareTable => match error {
            ResolveError::Unmapped { .. } => created_range_refusals::XMEM_UNBACKED,
            // The share provider reports a fragmented allocation as
            // `Invalid("... not one contiguous shared allocation")` and
            // committed title memory as `Unsupported("... host-visible ...")`;
            // match the name, not only the variant, so both spellings land in
            // their own class. The shorter word comes second: the
            // unshared-section spelling also contains "contiguous", and it is a
            // different fix.
            ResolveError::Unsupported(why) | ResolveError::Invalid(why)
                if why.contains("no share file") =>
            {
                created_range_refusals::FRAGMENTED_FOREIGN_PAGE
            }
            ResolveError::Unsupported(why) | ResolveError::Invalid(why)
                if why.contains("contiguous") =>
            {
                created_range_refusals::FRAGMENTED_XMEM
            }
            ResolveError::Unsupported(why) | ResolveError::Invalid(why)
                if why.contains("host-visible") =>
            {
                created_range_refusals::BACKEND_COMMITTED
            }
            ResolveError::Retain(_) | ResolveError::Retire(_) => created_range_refusals::PIN_FAILED,
            ResolveError::Invalid(_) => created_range_refusals::MALFORMED,
            ResolveError::Unsupported(_) => created_range_refusals::SHARE_TABLE_MISS,
        },
    }
}

/// Installs [`CreatedRangeResolver`] over the process-wide resolver, once.
///
/// Called when this backend creates its first heap or title-mapped range,
/// which the console device creation has already followed by installing the
/// share resolver. With no resolver installed (the D3D12 reference backend)
/// this is a no-op and a later call can still wrap the resolver that appears.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn install_created_range_resolver() {
    if CREATED_RANGE_RESOLVER_INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    match bindings::resolver() {
        Some(inner) => {
            bindings::set_resolver_arc(std::sync::Arc::new(CreatedRangeResolver { inner }));
        }
        None => CREATED_RANGE_RESOLVER_INSTALLED.store(false, Ordering::Release),
    }
}

#[cfg(any(windows, test, target_os = "macos"))]
static CREATED_RANGE_RESOLVER_INSTALLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Registers a translated metallib as a native pipeline (kind 4/129).
///
/// The bytes are written to `<share dir>/{ticket:016x}.metallib` (temporary
/// name, then rename, so the host never reads a half-written library) and the
/// ticket plus entry name go over the wire; the host answers with its native
/// pipeline id. A configured endpoint connects on first use. Nothing here
/// reads a resource directory or guesses a ticket: the ticket is the live
/// session's own next one, and the write path is the launcher's share
/// directory.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_pipeline(metallib: &[u8], entry: &str) -> Result<u64, NativeQueueError> {
    if metallib.is_empty() {
        return Err(NativeQueueError::Refused(
            "pipeline registration needs a nonempty metallib".to_string(),
        ));
    }
    ensure_live(LiveConfig::from_env)
        .map_err(|error| NativeQueueError::Transport(format!("{error}")))?;
    let mut queue = native_queue();
    let client = queue
        .sink_mut()
        .client_mut()
        .ok_or_else(|| NativeQueueError::Transport("no live Wire v3 host session".to_string()))?;
    let ticket = client.next_pipeline_ticket();
    let path = crate::native_metal::pso::metallib_path(ticket).ok_or_else(|| {
        NativeQueueError::Refused(
            "pipeline registration needs VICTORY_METAL_SHARE_DIR for the host's metallib file"
                .to_string(),
        )
    })?;
    crate::native_metal::pso::write_metallib(&path, metallib)
        .map_err(NativeQueueError::Transport)?;
    let registration = crate::native_metal::pso::begin_pipeline_registration();
    let result = client.register_pipeline(ticket, entry);
    if result.is_ok() {
        registration.succeeded();
    }
    result
}

/// One pre-translated stage of a version 2 pipeline registration.
#[cfg(any(windows, test, target_os = "macos"))]
#[derive(Debug, Clone, Copy)]
pub struct PipelineStageLibrary<'a> {
    /// Wire stage code (`client::PIPELINE_STAGE_*`).
    pub stage: u8,
    /// Serialized metallib for this stage, written to the next ticket's file.
    pub metallib: &'a [u8],
    /// Entry point the host resolves inside that library.
    pub entry: &'a str,
}

/// Registers a multi-stage graphics, mesh or compute pipeline (kind 4 v2).
///
/// Each stage gets its own consecutive ticket and `{ticket:016x}.metallib`
/// file, then one v2 frame carries the stage list, the encoded `PipelineState`,
/// the encoded ABI and the raw root-signature bytes. Nothing is written until
/// the whole request is validated by the caller, and a host rejection leaves
/// the session open.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn register_pipeline_v2(
    kind: u8,
    stages: &[PipelineStageLibrary<'_>],
    state: &[u8],
    abi: &[u8],
    root_signature: &[u8],
) -> Result<u64, NativeQueueError> {
    if stages.is_empty() {
        return Err(NativeQueueError::Refused(
            "pipeline registration needs at least one stage".to_string(),
        ));
    }
    for stage in stages {
        if stage.metallib.is_empty() {
            return Err(NativeQueueError::Refused(format!(
                "pipeline stage {} has no metallib",
                stage.stage
            )));
        }
    }
    ensure_live(LiveConfig::from_env)
        .map_err(|error| NativeQueueError::Transport(format!("{error}")))?;
    let mut queue = native_queue();
    let client = queue
        .sink_mut()
        .client_mut()
        .ok_or_else(|| NativeQueueError::Transport("no live Wire v3 host session".to_string()))?;
    let first = client.next_pipeline_ticket();
    let mut wire: Vec<(u8, u64, &str)> = Vec::with_capacity(stages.len());
    for (index, stage) in stages.iter().enumerate() {
        let ticket = first
            .checked_add(u64::try_from(index).expect("stage index fits u64"))
            .ok_or_else(|| {
                NativeQueueError::Refused("pipeline ticket space exhausted".to_string())
            })?;
        let path = crate::native_metal::pso::metallib_path(ticket).ok_or_else(|| {
            NativeQueueError::Refused(
                "pipeline registration needs VICTORY_METAL_SHARE_DIR for the host's metallib \
                 file"
                    .to_string(),
            )
        })?;
        crate::native_metal::pso::write_metallib(&path, stage.metallib)
            .map_err(NativeQueueError::Transport)?;
        wire.push((stage.stage, ticket, stage.entry));
    }
    let registration = crate::native_metal::pso::begin_pipeline_registration();
    let result = client.register_pipeline_v2(kind, &wire, state, abi, root_signature);
    if result.is_ok() {
        registration.succeeded();
    }
    result
}

/// Connects the session queue from the environment exactly once per process.
///
/// Device creation calls this under `VICTORY_BACKEND=metal`. The result is
/// remembered (including a failure), so a title cannot get a second attempt
/// later in the run: a configured endpoint that refused the session is an
/// explicit error the device creation surfaces, and no endpoint leaves the
/// queue disconnected with an explicit transport failure on first submission.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn connect_once_from_env() -> Result<bool, NativeQueueError> {
    static ONCE: std::sync::Mutex<Option<Result<bool, NativeQueueError>>> =
        std::sync::Mutex::new(None);
    let mut slot = ONCE.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(result) = slot.as_ref() {
        return result.clone();
    }
    let result = native_queue_connect_from_env_try();
    *slot = Some(result.clone());
    result
}

/// [`native_queue_connect_from_env`] without collapsing a configuration
/// failure to `false`.
#[cfg(any(windows, test, target_os = "macos"))]
fn native_queue_connect_from_env_try() -> Result<bool, NativeQueueError> {
    ensure_live(LiveConfig::from_env)
}

/// Connects the session queue through `config`, once.
///
/// `Ok(true)` means a live sink is installed, `Ok(false)` that no endpoint is
/// configured (the queue stays disconnected and fails explicitly), and `Err`
/// that a configured endpoint refused the session.
#[cfg(any(windows, test, target_os = "macos"))]
fn ensure_live<F>(config: F) -> Result<bool, NativeQueueError>
where
    F: FnOnce() -> Option<Result<LiveConfig, crate::native_metal::client::TransportError>>,
{
    if native_queue_is_live() {
        return Ok(true);
    }
    let Some(config) = config() else {
        return Ok(false);
    };
    let config = config.map_err(|error| {
        NativeQueueError::Transport(format!("the Wire v3 configuration is invalid: {error}"))
    })?;
    // The connect happens outside the queue lock: it may block for the whole
    // connect timeout, and no submission may wait behind it.
    let client = config.connect().map_err(|error| {
        NativeQueueError::Transport(format!("the Wire v3 host bridge did not connect: {error}"))
    })?;
    native_queue_install_client(client);
    Ok(true)
}

/// Carries one `ExecuteCommandLists` batch over the native queue.
///
/// `record_us` is the guest time spent draining the finished lists' recorded
/// submissions; it is reported with the batch's own encode and transport time.
/// The Metal path records one frame sample, including a frame the producer
/// refused for an unsupported opcode (that is what the histogram counts). A
/// transport failure records nothing: no frame reached the host.
///
/// A batch that carries no frame at all is not a submission: it is refused with
/// [`NativeQueueError::Empty`] before anything is encoded, sent or counted, so
/// an empty list executed after a `Close` that carried no command buffer can
/// never inflate the refusal total. Every counted refusal passes a static
/// reason from [`crate::native_metal::telemetry::SUBMIT_REFUSAL_NAMES`].
#[cfg(any(windows, test, target_os = "macos"))]
pub fn submit_recorded_batch(
    submissions: &[SubmissionV3],
    record_us: u64,
) -> Result<NativeDispatch, NativeQueueError> {
    submit_recorded_batch_with_root_arguments(submissions, &[], record_us)
}

/// [`submit_recorded_batch`] with the root-argument plan each submission
/// recorded.
///
/// The plan is encoded at enqueue and carried beside the unchanged frame, so a
/// title root-parameter index reaches the host together with the register space,
/// kind and register the translated root signature actually declares. Every
/// counter, refusal name and empty-batch rule is the same.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn submit_recorded_batch_with_root_arguments(
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
    record_us: u64,
) -> Result<NativeDispatch, NativeQueueError> {
    let result = submit_recorded_batch_with_root_arguments_and_writes(
        submissions,
        plans,
        Vec::new(),
        record_us,
    );
    if result.is_ok() {
        pump_native_held_if_free();
    }
    result
}

#[cfg(any(windows, test, target_os = "macos"))]
fn submit_recorded_batch_with_root_arguments_and_writes(
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
    writes: Vec<BottomOfPipeWrite>,
    record_us: u64,
) -> Result<NativeDispatch, NativeQueueError> {
    // An empty stream is not a frame: nothing reaches the host, nothing is
    // counted and nothing consumes a sequence. Counting it as a refused
    // submission is exactly the unnamed per-boot refusal this guards against.
    if !carries_a_frame(submissions) {
        tracing::debug!(
            submissions = submissions.len(),
            "VICTORY_BACKEND=metal: the batch carried no command buffer; it is not a submission"
        );
        return Err(NativeQueueError::Empty(
            "the batch carried no command buffer",
        ));
    }

    // The backend decision was made by `crate::queue::execute` before it
    // called the native path, so the environment is the only gate left.
    let attached = match ensure_live(LiveConfig::from_env) {
        Ok(attached) => attached,
        Err(error) => {
            tracing::warn!(%error, "VICTORY_BACKEND=metal: the native queue has no live sink");
            false
        }
    };

    // ADR-055: keep the host's title-memory page table current before the
    // batch names it. The map is metadata; a failure here never changes the
    // submission's bytes and is reported only in the host's own counters.
    let _ = sync_title_memory_map();

    // Cycle 79: a graphics first bind may have recorded a pending token while
    // its host registration runs on a worker. Every token this batch names is
    // settled and replaced by its host id here, before the queue lock is
    // taken, so the wait never holds a present or another submitter. A batch
    // with no token is passed through untouched (no copy).
    let resolved: Vec<SubmissionV3>;
    let submissions = if submissions
        .iter()
        .any(|submission| super::async_bind::names_token(&submission.commands))
    {
        let mut owned = submissions.to_vec();
        for submission in &mut owned {
            super::async_bind::resolve_submission(
                &mut submission.commands,
                super::async_bind::RESOLVE_TIMEOUT,
            );
        }
        resolved = owned;
        resolved.as_slice()
    } else {
        submissions
    };

    let mut queue = native_queue();
    let outcome = dispatch_measured_with_root_arguments_and_writes(
        GpuBackend::Metal,
        &mut queue,
        submissions,
        plans,
        writes,
    );
    // The sequences were assigned at enqueue, so the callers' submissions may
    // still be unassigned here; the queue knows the last one it handed out.
    let highest_sequence = queue.highest_sequence();
    // A live host numbers its own submissions per session (starting at 1) and
    // publishes those numbers on the completion page, so a fence waits on the
    // wire sequence, never on the guest's process-wide one.
    let wire_sequence = queue.sink().last_wire_sequence();
    // Frames answered so far: a deferred signal whose frames this flush
    // carried now has a sequence to wait on.
    let sent = queue.sent();
    let fence_sequence = wire_sequence.unwrap_or(highest_sequence);
    if wire_sequence.is_some() || (outcome.is_ok() && fence_sequence != 0) {
        LAST_SEQUENCE.fetch_max(u64::from(fence_sequence), Ordering::AcqRel);
        resolve_deferred_signals(sent);
    }
    drop(queue);
    // A partial flush can arm writes before a later frame fails.
    if has_armed_native_writes() {
        ensure_completion_watcher();
    }

    match outcome {
        Ok((dispatch, timing)) => {
            // A carried batch ends any no-client deferral streak.
            deferred_batches_reset();
            // Publish completed writes and fences here. A list submitter can
            // still hold the descriptor heap guard. Pumping a newly ready
            // segment here would acquire that guard again on this thread.
            POST_SUBMIT_POLLS.fetch_add(1, Ordering::Relaxed);
            poll_native_fence_inner();
            if let Some(timing) = timing {
                // `gpu_us` is 0: the kind 5 reply carries a status only. The
                // host's completion still advances the shared fence page
                // (`WireV3Client::completed_fence`), which the guest reads with
                // one atomic load.
                crate::native_metal::telemetry::record_frame(
                    record_us,
                    timing.submit_us,
                    timing.encode_us,
                    0,
                    None,
                );
            }
            // A host status other than `Ok` is a refusal, including the
            // replayed `AlreadyExecuted` this queue surfaces rather than
            // retries. The opcode of a producer refusal was already counted
            // where the call was refused (`list::with_metal`), so the frame
            // sample here never counts it twice.
            if matches!(
                dispatch,
                NativeDispatch::Native {
                    status: ReplyStatus::Ok,
                    ..
                }
            ) {
                crate::native_metal::telemetry::note_submit_ok();
            } else if matches!(dispatch, NativeDispatch::Native { .. }) {
                crate::native_metal::telemetry::note_submit_refused(submit_refusals::HOST_REFUSED);
                crate::native_metal::telemetry::record_frame(record_us, 0, 0, 0, None);
            }
            Ok(dispatch)
        }
        Err(error) => {
            // The host never executed this list (or the bytes did not reach
            // it): its bottom-of-pipe write is dropped, never invented.
            discard_batch_native_writes(submissions);
            // A terminal session refuses every later batch the same way. It is
            // named and counted once (`session_lost`), not once per frame; the
            // caller still gets the explicit failure HRESULT every time.
            let terminal = match &error {
                NativeQueueError::Transport(_) => native_session_terminal_reason(),
                _ => None,
            };
            let suppressed = match terminal {
                Some(reason) => {
                    let first = note_session_terminal(reason).is_some();
                    if !first {
                        tracing::debug!(
                            reason,
                            "VICTORY_BACKEND=metal: the lost session refused another batch; its \
                             terminal state was already counted"
                        );
                    }
                    !first
                }
                None => {
            let reason = submit_refusal_reason(&error, attached);
                    // A submission that arrives before the client is attached
                    // is deferred, not refused: `flush` keeps its frame
                    // queued, so the first batch after the client attaches
                    // carries it. The deferral is bounded, and at the bound the
                    // refusal is counted exactly once under `no_client` (never
                    // once per attempt).
                    reason == submit_refusals::NO_CLIENT && defer_no_client_refusal()
                }
            };
            let reason = match terminal {
                Some(_) => submit_refusals::SESSION_LOST,
                None => submit_refusal_reason(&error, attached),
            };
            if !suppressed {
                crate::native_metal::telemetry::note_submit_refused(reason);
            }
            if let NativeQueueError::Producer(producer) = &error
                && producer.opcode().is_some()
            {
                crate::native_metal::telemetry::record_frame(record_us, 0, 0, 0, None);
            }
            Err(error)
        }
    }
}

/// Whether `submissions` carries at least one command buffer.
///
/// A batch with no commands (or no submission at all) is an empty stream: the
/// queue would carry nothing, so it is never a submission and never a refusal.
#[cfg(any(windows, test, target_os = "macos"))]
fn carries_a_frame(submissions: &[SubmissionV3]) -> bool {
    submissions
        .iter()
        .any(|submission| !submission.commands.is_empty())
}

/// The static reason a refused submission batch is counted under.
///
/// `attached` is whether a live Wire v3 client was installed when the batch was
/// offered, so a transport error before the client existed is named `no_client`
/// instead of a generic transport fault. The `Empty` arm is defensive: an empty
/// batch is refused before it can reach the counter, and if a future caller
/// bypasses that check the refusal is still named.
fn submit_refusal_reason(error: &NativeQueueError, attached: bool) -> &'static str {
    use crate::native_metal::telemetry::submit_refusals as names;
    match error {
        NativeQueueError::Empty(_) => names::NO_COMMAND_BUFFER,
        NativeQueueError::Encode(_) | NativeQueueError::Plan(_) => names::ENCODE,
        NativeQueueError::Refused(_) => names::HOST_REFUSED,
        NativeQueueError::Transport(_) if !attached => names::NO_CLIENT,
        NativeQueueError::Transport(_) => names::TRANSPORT,
        NativeQueueError::Producer(producer) => producer.submit_refusal_name(),
        NativeQueueError::NoSurface(_) | NativeQueueError::NoSwapchain => names::PRESENT_REFUSED,
        NativeQueueError::Present(_) => names::PRESENT_REFUSED,
    }
}

/// How many batches of one streak may be deferred while no client is attached.
///
/// A guest that submits before the transport is attached defers its frame (the
/// queue keeps it and the next submission carries it). Past this bound the
/// deferral is abandoned and the refusal is counted once under `no_client`; the
/// count is not repeated for the rest of the streak, and any carried batch
/// starts a new one.
pub const NO_CLIENT_DEFER_BOUND: u32 = 8;

/// Batches deferred in the current no-client streak.
#[cfg(any(windows, test, target_os = "macos"))]
static DEFERRED_WITHOUT_CLIENT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Counts one deferred batch; true while the refusal must stay uncounted.
///
/// The first [`NO_CLIENT_DEFER_BOUND`] batches are silent, the next one is
/// counted (this returns false) and every later batch of the same streak is
/// silent again, so the refusal is counted exactly once.
#[cfg(any(windows, test, target_os = "macos"))]
fn defer_no_client_refusal() -> bool {
    let deferred = DEFERRED_WITHOUT_CLIENT.fetch_add(1, Ordering::AcqRel);
    let suppressed = deferred != NO_CLIENT_DEFER_BOUND;
    if suppressed {
        tracing::debug!(
            deferred = deferred.saturating_add(1),
            budget = NO_CLIENT_DEFER_BOUND,
            "VICTORY_BACKEND=metal: the batch is deferred until the Wire v3 client attaches"
        );
    }
    suppressed
}

/// Ends the no-client deferral streak (a batch was carried, or a new session).
#[cfg(any(windows, test, target_os = "macos"))]
fn deferred_batches_reset() {
    DEFERRED_WITHOUT_CLIENT.store(0, Ordering::Release);
}

/// Whether the terminal-session refusal was already counted for this session.
#[cfg(any(windows, test, target_os = "macos"))]
static TERMINAL_REFUSAL_COUNTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Restarts the once-per-session terminal refusal count (a new session).
#[cfg(any(windows, test, target_os = "macos"))]
fn reset_terminal_counting() {
    TERMINAL_REFUSAL_COUNTED.store(0, Ordering::Release);
}

/// Whether this is the first terminal-session refusal of the current session.
///
/// A lost session refuses every later frame the same way; the boot log must show
/// one counted terminal state, not one per frame. Reached through
/// [`note_session_terminal`], which keeps the count and the latch in step.
#[cfg(any(windows, test, target_os = "macos"))]
fn count_terminal_refusal_once() -> bool {
    TERMINAL_REFUSAL_COUNTED
        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

/// Publishes the one named terminal state of the installed session.
///
/// Returns the reason exactly once per terminal session; later frames get
/// `None`, so their refusal is neither recounted nor logged as a new failure.
#[cfg(any(windows, test, target_os = "macos"))]
fn note_session_terminal(reason: &'static str) -> Option<&'static str> {
    count_terminal_refusal_once().then_some(reason)
}

/// The named reason the installed session can no longer carry a submission.
///
/// A terminal session answers `Some(reason)`; the queue refuses every later
/// batch explicitly (never a silent success) and counts the state once.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn native_session_terminal_reason() -> Option<&'static str> {
    native_queue().sink().terminal_reason()
}

/// How many batches of the current streak were deferred without a client.
#[cfg(all(test, any(windows, target_os = "macos")))]
fn deferred_batches() -> u32 {
    DEFERRED_WITHOUT_CLIENT.load(Ordering::Acquire)
}

/// Carries one list's recorded batch over the native queue.
///
/// A list that recorded nothing is not a submission: it returns `Ok(None)`, the
/// sink is never touched and no counter moves. This is the per-list decision
/// the live entry point and the tests share, so an empty stream is skipped in
/// exactly one place instead of becoming a refused frame.
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(dead_code)] // the live entry point is Windows-only; the tests use it everywhere
pub(crate) fn submit_list_batch(
    submissions: &[SubmissionV3],
    record_us: u64,
) -> Result<Option<NativeDispatch>, NativeQueueError> {
    submit_list_batch_with_root_arguments(submissions, &[], record_us)
}

/// [`submit_list_batch`] with each submission's root-argument plan.
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(dead_code)] // the live entry point is Windows-only; the tests use it everywhere
pub(crate) fn submit_list_batch_with_root_arguments(
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
    record_us: u64,
) -> Result<Option<NativeDispatch>, NativeQueueError> {
    let result =
        submit_list_batch_with_root_arguments_and_writes(submissions, plans, Vec::new(), record_us);
    if matches!(result, Ok(Some(_))) {
        pump_native_held_if_free();
    }
    result
}

#[cfg(any(windows, test, target_os = "macos"))]
#[allow(dead_code)]
pub(crate) fn submit_list_batch_with_root_arguments_and_writes(
    submissions: &[SubmissionV3],
    plans: &[&[bindings::RootArgument]],
    writes: Vec<BottomOfPipeWrite>,
    record_us: u64,
) -> Result<Option<NativeDispatch>, NativeQueueError> {
    if !carries_a_frame(submissions) {
        tracing::debug!(
            submissions = submissions.len(),
            "VICTORY_BACKEND=metal: a list carried no native submission; nothing is submitted"
        );
        return Ok(None);
    }
    submit_recorded_batch_with_root_arguments_and_writes(submissions, plans, writes, record_us)
        .map(Some)
}

/// Only shader work consumes heap memory. Keep the other list state on the
/// wire, since a continuation still carries its ordinary bindings.
#[cfg(windows)]
pub(crate) fn reads_shader_descriptors(commands: &[CommandV3]) -> bool {
    commands.iter().any(|command| {
        matches!(
            command,
            CommandV3::Dispatch1d(_)
                | CommandV3::Dispatch3d(_)
                | CommandV3::DispatchMesh(_)
                | CommandV3::Draw(_)
                | CommandV3::DrawIndexed(_)
                | CommandV3::DrawInstanced(_)
                | CommandV3::DrawIndexedInstanced(_)
                | CommandV3::ExecuteIndirectDraw(_)
                | CommandV3::ExecuteIndirectDrawIndexed(_)
                | CommandV3::ExecuteIndirectDispatchMesh(_)
                | CommandV3::ExecuteIndirectDispatch(_)
        )
    })
}

/// `ExecuteCommandLists` under `VICTORY_BACKEND=metal`.
///
/// Drains each title list's finished Wire v3 submissions (in list order, and
/// in each list's recorded order) into the native queue. Host D3D12 work is
/// never enqueued on this path: an empty list or a refused batch is logged and
/// surfaced through the queue, with no fallback. A list that recorded nothing
/// is skipped: it carries no frame, so it is neither submitted nor counted (the
/// one refusal per boot this path used to report). The first batch also
/// connects the session when `VICTORY_METAL_ENDPOINT`/`VICTORY_METAL_SECRET`
/// are set.
#[cfg(windows)]
pub fn execute_native(queue_id: usize, count: u32, lists: *const crate::object::This) {
    if count == 0 || lists.is_null() {
        return;
    }
    // SAFETY: the title passes `count` lists, as `queue::execute` documents.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    let mut all_segments = Vec::new();
    for &list in lists {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::native_metal::late_audit::check(list as usize);
        let started = Instant::now();
        let segments = crate::list::take_native_segments(list);
        let record_us = micros(started.elapsed());
        EXEC_TAKE_US.fetch_add(record_us, Ordering::Relaxed);
        EXEC_LISTS.fetch_add(1, Ordering::Relaxed);
        if segments.is_empty() {
            let failures = crate::list::metal_failures(list);
            if failures > 0 {
                tracing::debug!(
                    failures,
                    "native list refused calls and carried no submission; the queue reports the \
                     refusal the title will see at Close"
                );
            }
            continue;
        }
        all_segments.extend(segments);
    }
    if !all_segments.is_empty() {
        enqueue_native_segments(queue_id, all_segments);
    }
}

/// A registered native swapchain and the host presenter that consumes it.
pub struct NativePresenter {
    swapchain: NativeSwapchain,
    presenter: Box<dyn SurfacePresenter + Send>,
}

impl NativePresenter {
    /// Registers `swapchain` with `presenter`.
    pub fn new(swapchain: NativeSwapchain, presenter: Box<dyn SurfacePresenter + Send>) -> Self {
        Self {
            swapchain,
            presenter,
        }
    }

    /// The swapchain state this presenter owns.
    pub fn swapchain(&self) -> &NativeSwapchain {
        &self.swapchain
    }

    /// Presents the swapchain's own surface at its current pacing.
    ///
    /// shortcut: the host completion channel is not connected yet, so the
    /// accepted frame is finished at once; otherwise the second present would
    /// be refused as [`PresentError::FrameInFlight`].
    ///
    /// With the `diagnostics` feature the end of every present runs the strict
    /// zero-D3DMetal guard ([`guard_native_only`]) and writes the frame
    /// telemetry window as one line. A tripped guard refuses the frame
    /// explicitly; it is never logged and shown.
    pub fn present(&mut self) -> Result<PresentedSurface, NativeQueueError> {
        let step = self
            .swapchain
            .present_step(self.swapchain.sync_interval().as_wire())?;
        let frame = present_surface(&mut self.swapchain, step, &mut *self.presenter)?;
        self.swapchain.finish_present()?;
        #[cfg(feature = "diagnostics")]
        {
            guard_native_only(crate::native_metal::telemetry::global())?;
            crate::native_metal::telemetry::log_frame();
        }
        Ok(frame)
    }

    /// Marks the in-flight frame as finished.
    pub fn finish(&mut self) -> Result<InFlightFrame, NativeQueueError> {
        Ok(self.swapchain.finish_present()?)
    }
}

impl std::fmt::Debug for NativePresenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativePresenter")
            .field("surface_id", &self.swapchain.surface_id())
            .field("frame_index", &self.swapchain.next_frame_index())
            .finish_non_exhaustive()
    }
}

/// The session's installed native swapchain.
static PRESENT: std::sync::Mutex<Option<NativePresenter>> = std::sync::Mutex::new(None);

/// Installs the native swapchain the present entry point hands frames to.
///
/// Only one may be installed: a second registration is refused with
/// [`NativeQueueError::Refused`] rather than replacing a live presenter.
pub fn install_present(presenter: NativePresenter) -> Result<(), NativeQueueError> {
    let mut slot = PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return Err(NativeQueueError::Refused(
            "a native swapchain is already installed".to_string(),
        ));
    }
    *slot = Some(presenter);
    Ok(())
}

/// Takes the installed presenter, if any (swapchain teardown and tests).
pub fn take_present() -> Option<NativePresenter> {
    PRESENT.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// Whether a native presenter is installed.
pub fn native_queue_has_presenter() -> bool {
    PRESENT
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .is_some()
}

/// Presents one frame into the installed native swapchain.
///
/// With no swapchain installed this is [`NativeQueueError::NoSwapchain`]; the
/// queue entry point turns that into a failure HRESULT and never reaches the
/// D3D12 swapchain.
pub fn present_registered() -> Result<PresentedSurface, NativeQueueError> {
    pump_native_held_if_free();
    let mut slot = PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    let result = match slot.as_mut() {
        Some(presenter) => {
            let format = presenter.swapchain().format();
            let result = presenter.present();
            if result.is_ok() {
                tracing::debug!(
                    surface = presenter.swapchain().surface_id(),
                    format = format.as_str(),
                    "native frame presented in its target format"
                );
            }
            result
        }
        None => {
            tracing::warn!(
                surface_installed = "none",
                "VICTORY_BACKEND=metal: present refused: no native surface is installed"
            );
            Err(NativeQueueError::NoSwapchain)
        }
    };
    match &result {
        Ok(_) => crate::native_metal::telemetry::note_present_ok(),
        Err(_) => crate::native_metal::telemetry::note_present_refused(),
    }
    result
}

/// Next list id handed to a wire present producer.
///
/// Process-wide, like the presenter: two presenters never share a list id even
/// when a test installs one after another.
static PRESENT_LIST_NEXT: AtomicU64 = AtomicU64::new(1);

/// Restarts the wire present list ids (tests that assert the first id).
#[cfg(test)]
fn reset_present_list_sequence() {
    PRESENT_LIST_NEXT.store(1, Ordering::Relaxed);
}

/// The native presenter used by the real title path: it carries one
/// `CommandV3::Present` to the host through the session queue.
///
/// No pixels cross the boundary: the host owns the surface (registered with
/// kind 9) and presents it. A refused *first* registration is returned
/// unchanged, so the guest `Present` entry point returns a real failure
/// HRESULT instead of falling back.
///
/// The title composes by drawing into a rotating set of frame-sized colour
/// allocations and presenting the last one, with no copy. Once the frozen
/// surface is registered, every frame consults
/// [`crate::resource::latest_composition_target`] and registers the drawn
/// allocation as a kind-9 surface, then presents that surface id. The host
/// accepts one kind-9 registration per surface id, so the rebind uses the
/// allocation's own guest handle as the surface id rather than replacing the
/// frozen surface's id. A refusal keeps the last accepted surface (never the
/// frame) and is counted.
pub struct WirePresenter {
    /// The surface the installed swapchain froze; the fallback.
    surface_id: u64,
    /// The frozen surface's backing texture.
    texture_id: u64,
    /// Whether the frozen surface was accepted by the host.
    registered: bool,
    /// Surface id the frame is presented through.
    present_surface_id: u64,
    /// Composition target currently presented, if a rebind landed.
    following: Option<u64>,
    /// Last target whose registration was refused, so it is not retried every
    /// frame; a different target clears the hold.
    held_target: Option<u64>,
    /// Drawn targets already registered as kind-9 surfaces (bounded rotation).
    rebound: Vec<u64>,
}

impl WirePresenter {
    /// Distinct drawn allocations one presenter follows.
    ///
    /// A title composes into a small rotation of same-descriptor allocations;
    /// a larger set is not a rotation this shortcut can follow, so the rebind
    /// stops and the last accepted surface is kept (counted, never guessed).
    const REBOUND_SURFACE_MAX: usize = 8;

    /// A presenter for `surface_id`, backed by the already-registered
    /// `texture_id`.
    pub fn new(surface_id: u64, texture_id: u64) -> Self {
        Self {
            surface_id,
            texture_id,
            registered: false,
            present_surface_id: surface_id,
            following: None,
            held_target: None,
            rebound: Vec::new(),
        }
    }

    /// Follows the allocation the last colour pass targeted, when it changed.
    ///
    /// The host accepts kind 9 only for a texture it already registered. A
    /// refused or over-bound target keeps the last accepted surface, is
    /// counted, and is not retried until the target changes again.
    fn follow_composition_target(&mut self, target: Option<u64>) {
        let Some(target) = target else {
            let first = crate::resource::composition_rebind_counts().absent == 0;
            crate::resource::note_composition_target_absent();
            if first {
                tracing::info!("{}", crate::resource::composition_rebind_line());
            }
            return;
        };
        if self.following == Some(target) {
            return;
        }
        if target == self.texture_id {
            // The frozen surface's own allocation is the frame again.
            self.following = None;
            self.present_surface_id = self.surface_id;
            self.held_target = None;
            return;
        }
        if self.held_target == Some(target) {
            // The latest target is the one already refused; keep the last
            // accepted surface without asking the host again this frame.
            crate::resource::note_composition_rebind_frozen();
            return;
        }
        self.held_target = None;
        if self.rebound.iter().any(|registered| *registered == target) {
            self.following = Some(target);
            self.present_surface_id = target;
            return;
        }
        crate::resource::note_composition_rebind_attempt();
        if self.rebound.len() >= Self::REBOUND_SURFACE_MAX {
            self.hold_frozen(target);
            return;
        }
        match crate::native_metal::queue::register_surface(target, target) {
            Ok(true) => {
                self.rebound.push(target);
                self.following = Some(target);
                self.present_surface_id = target;
                crate::resource::note_composition_rebind_accepted();
                tracing::info!(
                    target = format_args!("{target:#x}"),
                    "{}",
                    crate::resource::composition_rebind_line()
                );
            }
            Ok(false) => {
                self.hold_frozen(target);
            }
            Err(error) => {
                tracing::warn!(
                    target = format_args!("{target:#x}"),
                    %error,
                    "the composition rebind could not reach the host"
                );
                self.hold_frozen(target);
            }
        }
    }

    /// Keeps the last accepted surface after one refused rebind.
    fn hold_frozen(&mut self, target: u64) {
        self.held_target = Some(target);
        crate::resource::note_composition_rebind_refused();
        crate::resource::note_composition_rebind_frozen();
        // A rotation of refused targets changes every frame; the counters stay
        // exact while the log line is bounded.
        if crate::resource::composition_rebind_counts().refused <= 8 {
            tracing::info!(
                target = format_args!("{target:#x}"),
                "{}",
                crate::resource::composition_rebind_line()
            );
        }
    }
}

impl SurfacePresenter for WirePresenter {
    fn present(&mut self, frame: PresentedSurface) -> Result<(), PresentError> {
        // Read the drawn composition target before this frame's first
        // registration; the presenter follows it once the frozen surface is
        // registered.
        let composition_target = crate::resource::latest_composition_target();
        if !self.registered {
            match crate::native_metal::queue::register_surface(self.surface_id, self.texture_id) {
                Ok(true) => self.registered = true,
                Ok(false) => {
                    return Err(PresentError::SinkRefused {
                        frame_index: frame.frame_index,
                        reason: format!(
                            "the host refused surface {} backed by texture {}",
                            self.surface_id, self.texture_id
                        ),
                    });
                }
                Err(error) => {
                    return Err(PresentError::SinkRefused {
                        frame_index: frame.frame_index,
                        reason: error.to_string(),
                    });
                }
            }
        }
        self.follow_composition_target(composition_target);
        let list_id = PRESENT_LIST_NEXT.fetch_add(1, Ordering::Relaxed).max(1);
        let mut producer =
            crate::native_metal::producer::MetalProducer::new(list_id, 1).map_err(|error| {
                PresentError::SinkRefused {
                    frame_index: frame.frame_index,
                    reason: error.to_string(),
                }
            })?;
        producer
            .present(self.present_surface_id, frame.sync_interval.as_wire())
            .map_err(|error| PresentError::SinkRefused {
                frame_index: frame.frame_index,
                reason: error.to_string(),
            })?;
        let submission = producer
            .flush()
            .map_err(|error| PresentError::SinkRefused {
            frame_index: frame.frame_index,
            reason: error.to_string(),
        })?;
        let submissions = [submission];
        match submit_recorded_batch(&submissions, 0) {
            Ok(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                ..
            }) => Ok(()),
            Ok(NativeDispatch::Native { status, .. }) => Err(PresentError::SinkRefused {
                frame_index: frame.frame_index,
                reason: format!("the host answered {status:?} for the present"),
            }),
            Ok(NativeDispatch::Host) => Err(PresentError::SinkRefused {
                frame_index: frame.frame_index,
                reason: "the present reached the D3D12 path".to_string(),
            }),
            Err(error) => Err(PresentError::SinkRefused {
                frame_index: frame.frame_index,
                reason: error.to_string(),
            }),
        }
    }
}

/// Installs the wire presenter the launcher's environment names.
///
/// `VICTORY_METAL_SURFACE` (a nonzero u64) selects the surface;
/// `VICTORY_METAL_PRESENT_TEXTURE` names the registered texture backing it
/// (default: the surface id). Width and height come from
/// `VICTORY_METAL_SURFACE_WIDTH`/`_HEIGHT` (default 3840x2160). With no
/// surface named nothing is installed, and `Present` fails explicitly with
/// `NoSwapchain` instead of using the D3D12 swapchain.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn install_present_from_env() -> Result<bool, NativeQueueError> {
    fn number(name: &str) -> Option<u64> {
        std::env::var(name)
            .ok()
            .and_then(|text| text.trim().parse().ok())
    }
    let Some(surface_id) = number("VICTORY_METAL_SURFACE").filter(|&id| id != 0) else {
        return Ok(false);
    };
    let texture_id = number("VICTORY_METAL_PRESENT_TEXTURE")
        .filter(|&id| id != 0)
        .unwrap_or(surface_id);
    let width = number("VICTORY_METAL_SURFACE_WIDTH").unwrap_or(3840) as u32;
    let height = number("VICTORY_METAL_SURFACE_HEIGHT").unwrap_or(2160) as u32;
    install_wire_present_as(surface_id, texture_id, width, height, SurfaceOrigin::Env)?;
    Ok(true)
}

/// Where an installed surface's identity and extent came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceOrigin {
    /// The launcher's environment (`VICTORY_METAL_SURFACE*`).
    Env,
    /// The target texture the title presented (the environment named none).
    Target,
}

impl SurfaceOrigin {
    /// The label reported in present telemetry.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Env => "env",
            Self::Target => "target",
        }
    }
}

/// Installs a [`WirePresenter`] over a headless swapchain (tests and the
/// launcher path).
///
/// The surface format follows the target texture's registered host format when
/// it is known (code 9 = RGBA16Float); otherwise the BGRA8 default is kept.
#[cfg(any(windows, test, target_os = "macos"))]
pub fn install_wire_present(
    surface_id: u64,
    texture_id: u64,
    width: u32,
    height: u32,
) -> Result<(), NativeQueueError> {
    install_wire_present_as(surface_id, texture_id, width, height, SurfaceOrigin::Target)
}

#[cfg(any(windows, test, target_os = "macos"))]
fn install_wire_present_as(
    surface_id: u64,
    texture_id: u64,
    width: u32,
    height: u32,
    origin: SurfaceOrigin,
) -> Result<(), NativeQueueError> {
    let format = texture_format_code(texture_id)
        .and_then(SurfaceFormat::from_host_format_code)
        .unwrap_or(SurfaceFormat::Bgra8Unorm);
    let swapchain = NativeSwapchain::new(surface_id, width, height, format, GpuBackend::Metal)?;
    tracing::info!(
        surface = surface_id,
        texture = texture_id,
        width,
        height,
        format = format.as_str(),
        surface_installed = origin.as_str(),
        "native present surface installed"
    );
    install_present(NativePresenter::new(
        swapchain,
        Box::new(WirePresenter::new(surface_id, texture_id)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;

    use victory_metal::wire::{BufferBinding, Dispatch1d, MAX_RESOURCE_LEN};
    use victory_metal::wire_v3::{CommandV3, PipelineRef, Present, decode_submission_v3};

    use crate::native_metal::bindings::{self, GuestRange, GuestRangeResolver, ResolveError};
    use crate::native_metal::client::{
        ENVELOPE_LEN, KIND_ACK, KIND_AUTH, KIND_REGISTER, KIND_SUBMISSION_V3,
    };
    use crate::native_metal::producer::{MetalList, UNASSIGNED_SEQUENCE, reset_sequences};
    use crate::native_metal::telemetry;
    use crate::object::S_OK;

    const SECRET: [u8; 32] = [0x5a; 32];
    const TEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    /// Serialises the tests that drive the process-global queue, presenter,
    /// fence sequence and telemetry. Those are one instance per process by
    /// design (`native_queue`, `PRESENT`, `LAST_SEQUENCE`, `pending_signals`),
    /// and the tests exercise the real entry points rather than injected
    /// instances, so a scoped lock is the only way to stop one test's reset or
    /// installed client from changing another's expectations. Tests that use a
    /// private `NativeQueue` or `RecordingSink` do not take it.
    fn serialized() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// A sink that keeps every frame and answers from a script.
    #[derive(Debug, Default)]
    struct RecordingSink {
        frames: Vec<Vec<u8>>,
        statuses: VecDeque<ReplyStatus>,
    }

    impl V3Sink for RecordingSink {
        fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
            self.frames.push(bytes.to_vec());
            Ok(self.statuses.pop_front().unwrap_or(ReplyStatus::Ok))
        }
    }

    fn submission(sequence: u32, list_id: u64, surface_id: u64) -> SubmissionV3 {
        SubmissionV3 {
            sequence,
            list: Some(ListIdentity {
                list_id,
                list_generation: 1,
            }),
            commands: vec![CommandV3::Present(Present {
                surface_id,
                sync_interval: 0,
            })],
        }
    }

    /// One compute pipeline selection followed by its dispatch.
    fn compute_pipeline_submission(sequence: u32, list_id: u64, pipeline_id: u64) -> SubmissionV3 {
        SubmissionV3 {
            sequence,
            list: Some(ListIdentity {
                list_id,
                list_generation: 1,
            }),
            commands: vec![
                CommandV3::SetComputePipeline(PipelineRef { pipeline_id }),
                CommandV3::Dispatch1d(Dispatch1d {
                    pipeline_id,
                    threads: 1,
                    threads_per_group: 1,
                    bindings: Vec::new(),
                }),
            ],
        }
    }

    /// Cycle 76: a pipeline frame is never held behind a registration that is
    /// still in flight, speculative or bind-path.
    ///
    /// The ordering the old guard protected is carried by the protocol itself:
    /// a list learns a host pipeline id only from the kind 129 reply, which the
    /// host writes after the pipeline is in its registry. A registration still
    /// in flight therefore has no id any closed list could name.
    #[test]
    fn a_pipeline_frame_is_not_held_behind_an_inflight_registration() {
        use crate::native_metal::pso;

        let _serial = pso::registration_test_lock();
        pso::reset_registration_barrier();
        let (ready, reached) = mpsc::channel();
        notify_on_pipeline_wait(Some(ready));
        let registration = pso::begin_pipeline_registration();
        assert_eq!(pso::registrations_in_flight(), 1);

        let mut queue = NativeQueue::new(RecordingSink::default());
        let started = Instant::now();
        assert_eq!(
            queue.submit(&[compute_pipeline_submission(1, 10, 7)]),
            Ok(ReplyStatus::Ok)
        );
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "an in-flight registration held a pipeline frame"
        );
        assert!(
            reached.try_recv().is_err(),
            "no frame enters a registration wait"
        );
        drop(registration);
        notify_on_pipeline_wait(None);
    }

    /// A submission that names no pipeline does not wait on a registration:
    /// the barrier is scoped to the frames that can actually name a pipeline.
    #[test]
    fn a_submission_without_a_pipeline_does_not_wait_for_registration() {
        use crate::native_metal::pso;

        let _serial = pso::registration_test_lock();
        pso::reset_registration_barrier();
        let (ready, reached) = mpsc::channel();
        notify_on_pipeline_wait(Some(ready));
        let registration = pso::begin_pipeline_registration();
        let mut queue = NativeQueue::new(RecordingSink::default());

        assert_eq!(
            queue.submit(&[submission(1, 10, 1)]),
            Ok(ReplyStatus::Ok),
            "a present-only frame is carried while a registration is in flight"
        );
        assert!(
            reached.try_recv().is_err(),
            "the present path never waits on a pipeline epoch"
        );
        drop(registration);
        notify_on_pipeline_wait(None);
    }

    /// Cycle 76: a speculative prewarm registration never holds a frame back.
    ///
    /// No list can name a prewarm registration's id before its own reply, so a
    /// pipeline-selecting frame is carried at once while one is in flight. The
    /// live world load had four to six such registrations in flight at every
    /// submission, each 100-700 ms, and every frame waited up to 250 ms on them.
    #[test]
    fn a_speculative_registration_does_not_hold_back_a_pipeline_frame() {
        use crate::native_metal::pso;

        let _serial = pso::registration_test_lock();
        pso::reset_registration_barrier();
        let (ready, reached) = mpsc::channel();
        notify_on_pipeline_wait(Some(ready));
        let speculative = std::thread::spawn(|| {
            pso::mark_thread_speculative();
            pso::begin_pipeline_registration()
        })
        .join()
        .expect("prewarm thread");
        assert_eq!(pso::speculative_registrations_in_flight(), 1);
        assert_eq!(pso::awaited_registration_requirement(), 0);

        let mut queue = NativeQueue::new(RecordingSink::default());
        let started = Instant::now();
        assert_eq!(
            queue.submit(&[compute_pipeline_submission(1, 10, 7)]),
            Ok(ReplyStatus::Ok)
        );
        let elapsed = started.elapsed();
        assert!(reached.try_recv().is_err(), "no frame enters a registration wait");
        assert!(
            elapsed < Duration::from_millis(100),
            "a speculative registration held a pipeline frame for {elapsed:?}"
        );
        drop(speculative);
        assert_eq!(pso::speculative_registrations_in_flight(), 0);
        notify_on_pipeline_wait(None);
    }

    /// A pipeline-class `UnknownHandle` names the first work command, the list
    /// and the sequence, and the histogram counts the class exactly.
    #[test]
    fn an_unknown_handle_refusal_names_the_first_work_command() {
        let _serial = serialized();
        reset_sequences(1);
        telemetry::global().reset_submit_refusal_sites_for_test();
        let mut queue = NativeQueue::new(HostStatusSink::default());

        let error = queue
            .submit(&[compute_pipeline_submission(0, 21, 5)])
            .expect_err("an odd list id is refused UnknownHandle");
        assert!(matches!(error, NativeQueueError::Refused(_)), "{error:?}");

        assert_eq!(
            telemetry::global().refusal_site_histogram(),
            std::collections::BTreeMap::from([(telemetry::refusal_sites::PIPELINE_COMPUTE, 1)])
        );
        assert_eq!(telemetry::global().unknown_handle_sites(), 1);
        let sites = telemetry::global().submit_refusal_sites();
        assert_eq!(sites.len(), 1, "the detail is retained and bounded");
        let site = &sites[0];
        assert_eq!(site.sequence, 1);
        assert_eq!((site.list_id, site.list_generation), (21, 1));
        assert_eq!(site.command_index, Some(0));
        assert_eq!(
            site.opcode,
            Some(victory_metal::wire_v3::OP_SET_COMPUTE_PIPELINE)
        );
        assert_eq!(site.class, telemetry::refusal_sites::PIPELINE_COMPUTE);
        assert!(
            site.reason.contains("UnknownHandle"),
            "the host reason is retained: {site:?}"
        );
        let line = telemetry::global().snapshot().to_string();
        assert!(
            line.contains("refusal_sites=[pipeline:compute=1]"),
            "{line}"
        );
        assert!(
            line.contains("sequence=1 list=21 generation=1 part=0 index=0"),
            "{line}"
        );
    }

    /// Two closed title lists submitted one after the other reach the sink in
    /// recorded order, one send each, with their identities intact.
    #[test]
    fn lists_are_sent_in_recorded_order_without_coalescing() {
        let mut queue = NativeQueue::new(RecordingSink::default());
        let first = submission(1, 100, 1);
        let second = submission(2, 200, 2);

        assert_eq!(
            dispatch(GpuBackend::Metal, &mut queue, std::slice::from_ref(&first)),
            Ok(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                submissions: 1,
            })
        );
        assert_eq!(
            dispatch(GpuBackend::Metal, &mut queue, std::slice::from_ref(&second)),
            Ok(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                submissions: 1,
            })
        );

        assert_eq!(queue.sent(), 2);
        assert!(queue.is_empty());
        let frames = &queue.sink().frames;
        assert_eq!(frames.len(), 2, "one send per submission");
        let decoded: Vec<SubmissionV3> = frames
            .iter()
            .map(|bytes| decode_submission_v3(bytes).expect("canonical v3 encoding"))
            .collect();
        assert_eq!(decoded, vec![first, second]);
        assert_eq!(
            decoded[0].list.map(|list| list.list_id),
            Some(100),
            "the first list's identity is preserved"
        );
        assert_eq!(decoded[1].sequence, 2, "the second list keeps its sequence");
    }

    /// A replayed list's `AlreadyExecuted` is returned to the caller and the
    /// frame is not re-sent: the queue holds nothing to retry.
    #[test]
    fn a_replay_status_is_surfaced_and_not_retried() {
        let mut sink = RecordingSink::default();
        sink.statuses.push_back(ReplyStatus::AlreadyExecuted);
        let mut queue = NativeQueue::new(sink);
        let replayed = submission(7, 70, 1);

        assert_eq!(
            queue.submit(std::slice::from_ref(&replayed)),
            Ok(ReplyStatus::AlreadyExecuted)
        );
        assert_eq!(queue.sent(), 1);
        assert_eq!(queue.sink().frames.len(), 1);

        assert_eq!(queue.flush(), Ok(Vec::new()), "nothing is retried");
        assert_eq!(queue.sink().frames.len(), 1, "the replayed frame is gone");
    }

    /// A batch with no submission is refused before anything reaches the
    /// transport.
    #[test]
    fn an_empty_batch_is_refused() {
        let mut queue = NativeQueue::new(RecordingSink::default());
        assert!(matches!(queue.submit(&[]), Err(NativeQueueError::Empty(_))));
        assert_eq!(queue.sink().frames.len(), 0);
        assert_eq!(queue.sent(), 0);
        assert!(queue.is_empty());
    }

    /// The D3D12 backend leaves the native queue untouched: no encode, no
    /// sink call, no pending frame.
    #[test]
    fn the_d3d12_backend_does_not_touch_the_native_queue() {
        let mut queue = NativeQueue::new(RecordingSink::default());
        let batch = [submission(1, 1, 1)];

        assert_eq!(
            dispatch(GpuBackend::D3d12, &mut queue, &batch),
            Ok(NativeDispatch::Host)
        );
        assert_eq!(queue.sink().frames.len(), 0);
        assert_eq!(queue.sent(), 0);
        assert!(queue.is_empty());
    }

    /// An unsupported producer operation keeps `E_NOTIMPL`; the other
    /// refusals are explicit failure HRESULTs.
    #[test]
    fn an_unsupported_producer_error_becomes_a_failure_hresult() {
        assert_eq!(
            NativeQueueError::from(ProducerError::unsupported_opcode(
                "ExecuteIndirect",
                victory_metal::wire_v3::OP_DISPATCH_3D
            ))
            .hresult(),
            0x8000_4001_u32 as i32
        );
        assert_eq!(
            NativeQueueError::from(ProducerError::InvalidListIdentity).hresult(),
            E_FAIL
        );
        assert_eq!(
            NativeQueueError::Empty("test").hresult(),
            0x8007_0057_u32 as i32
        );
        assert_eq!(
            NativeQueueError::Transport("test".to_string()).hresult(),
            E_FAIL
        );
        assert_eq!(NativeQueueError::NoSwapchain.hresult(), E_FAIL);
    }

    /// A presenter that records what the swapchain handed it.
    #[derive(Debug, Default, Clone)]
    struct SharedPresenter {
        frames: Arc<Mutex<Vec<PresentedSurface>>>,
    }

    impl SurfacePresenter for SharedPresenter {
        fn present(&mut self, frame: PresentedSurface) -> Result<(), PresentError> {
            self.frames
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(frame);
            Ok(())
        }
    }

    /// The queue presents into the installed `NativeSwapchain`, advancing its
    /// frame index and finishing each frame; with none installed it is an
    /// explicit error.
    #[test]
    fn the_queue_presents_into_the_installed_native_swapchain() {
        let _serial = serialized();
        let _ = take_present();
        assert_eq!(present_registered(), Err(NativeQueueError::NoSwapchain));

        let presenter = SharedPresenter::default();
        let frames = Arc::clone(&presenter.frames);
        let swapchain = NativeSwapchain::new_headless(9, 64, 64).expect("headless swapchain");
        install_present(NativePresenter::new(swapchain, Box::new(presenter)))
            .expect("first install");

        let first = present_registered().expect("first frame");
        assert_eq!((first.surface_id, first.frame_index), (9, 0));
        let second = present_registered().expect("second frame");
        assert_eq!((second.surface_id, second.frame_index), (9, 1));

        let recorded = frames.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(recorded, vec![first, second]);

        let swapchain = NativeSwapchain::new_headless(10, 32, 32).expect("headless swapchain");
        assert_eq!(
            install_present(NativePresenter::new(
                swapchain,
                Box::new(SharedPresenter::default())
            )),
            Err(NativeQueueError::Refused(
                "a native swapchain is already installed".to_string()
            ))
        );
        let _ = take_present();
        assert_eq!(present_registered(), Err(NativeQueueError::NoSwapchain));
    }

    /// A registered 16F target installs a headless RGBA16Float surface of the
    /// target's extent: the present path does not coerce it to BGRA8.
    #[test]
    fn a_registered_fp16_target_installs_an_rgba16_float_surface() {
        let _serial = serialized();
        let _ = take_present();
        note_texture_format(0x16f, 9);
        install_wire_present(0x16f, 0x16f, 2560, 1440).expect("install the wire presenter");
        let installed = take_present().expect("the presenter is installed");
        assert_eq!(installed.swapchain().format(), SurfaceFormat::Rgba16Float);
        assert_eq!(
            (
                installed.swapchain().width(),
                installed.swapchain().height()
            ),
            (2560, 1440)
        );
        native_queue_reset();
    }

    // ------------------------------------------------------------ live sink

    /// A loopback host that authenticates one peer, answers `statuses` in
    /// order and reports every carried submission.
    struct TestHost {
        port: u16,
        handle: Option<JoinHandle<()>>,
    }

    impl TestHost {
        fn spawn(statuses: Vec<ReplyStatus>) -> (Self, Receiver<SubmissionV3>) {
            let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
                .expect("bind loopback");
            let port = listener.local_addr().expect("listener address").port();
            let (sender, receiver) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().expect("accept the guest");
                stream
                    .set_read_timeout(Some(TEST_TIMEOUT))
                    .expect("server read timeout");
                let (kind, payload) = read_frame(&mut stream);
                assert_eq!(kind, KIND_AUTH, "the first frame must authenticate");
                assert_eq!(payload, SECRET, "the hello must carry the exact secret");
                write_frame(&mut stream, KIND_ACK, &[0]);

                for status in statuses {
                    let (kind, payload) = read_frame(&mut stream);
                    assert_eq!(kind, KIND_SUBMISSION_V3);
                    let inner = carried_submission(&payload);
                    sender.send(inner).expect("report the submission");
                    let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                        sequence: u32::from_le_bytes([
                            payload[6], payload[7], payload[8], payload[9],
                        ]),
                        status,
                    })
                    .expect("reply encodes");
                    write_frame(&mut stream, KIND_SUBMISSION_V3, &reply);
                }
            });
            (
                Self {
                    port,
                    handle: Some(handle),
                },
                receiver,
            )
        }

        fn endpoint(&self) -> String {
            format!("127.0.0.1:{}", self.port)
        }

        fn config(&self) -> LiveConfig {
            LiveConfig::parse(Some(&self.endpoint()), Some(&"5a".repeat(32)))
                .expect("both variables present")
                .expect("well-formed configuration")
        }
    }

    impl Drop for TestHost {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn read_frame(stream: &mut std::net::TcpStream) -> (u8, Vec<u8>) {
        let mut envelope = [0u8; ENVELOPE_LEN];
        stream
            .read_exact(&mut envelope)
            .expect("server frame header");
        let kind = envelope[0];
        let length = u32::from_le_bytes(envelope[1..].try_into().expect("four bytes")) as usize;
        let mut payload = vec![0u8; length];
        stream
            .read_exact(&mut payload)
            .expect("server frame payload");
        (kind, payload)
    }

    fn write_frame(stream: &mut std::net::TcpStream, kind: u8, payload: &[u8]) {
        let length = u32::try_from(payload.len()).expect("payload fits u32");
        stream.write_all(&[kind]).expect("server kind");
        stream
            .write_all(&length.to_le_bytes())
            .expect("server length");
        stream.write_all(payload).expect("server payload");
        stream.flush().expect("server flush");
    }

    /// The submission inside a version 3 request envelope.
    ///
    /// The envelope declares the submission length at bytes 12..16; everything
    /// after it is the optional root-argument plan section, which is not part of
    /// the submission frame.
    fn carried_submission(payload: &[u8]) -> SubmissionV3 {
        let declared = u32::from_le_bytes(payload[12..16].try_into().expect("four bytes")) as usize;
        decode_submission_v3(&payload[16..16 + declared]).expect("carried v3 frame")
    }

    /// A sink that refuses the first `failures` sends and then records frames.
    #[derive(Debug, Default)]
    struct FlakySink {
        failures: usize,
        frames: Vec<Vec<u8>>,
    }

    impl V3Sink for FlakySink {
        fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
            if self.failures > 0 {
                self.failures -= 1;
                return Err(NativeQueueError::Transport("test refusal".to_string()));
            }
            self.frames.push(bytes.to_vec());
            Ok(ReplyStatus::Ok)
        }
    }

    /// A sink that answers like a live host: it records every sequence it was
    /// handed and refuses a frame bound to an odd list id with the same
    /// `UnknownHandle` a refused pipeline registration produces. The refusal is
    /// a reply, not a transport fault, so it exercises the spent-sequence rule.
    #[derive(Debug, Default)]
    struct HostStatusSink {
        sequences: Vec<u32>,
        frames: Vec<Vec<u8>>,
    }

    impl V3Sink for HostStatusSink {
        fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
            let decoded = decode_submission_v3(bytes).expect("canonical v3");
            self.sequences.push(decoded.sequence);
            self.frames.push(bytes.to_vec());
            if decoded.list.is_some_and(|list| list.list_id % 2 == 1) {
                return Err(NativeQueueError::Refused(format!(
                    "the host answered UnknownHandle for sequence {}",
                    decoded.sequence
                )));
            }
            Ok(ReplyStatus::Ok)
        }
    }

    /// A configured endpoint connects on the first submission, carries the
    /// batch over one authenticated socket, and records one native frame with
    /// no D3DMetal fallback.
    #[test]
    fn a_configured_endpoint_connects_lazily_and_carries_the_batch() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let (host, carried) = TestHost::spawn(vec![ReplyStatus::Ok]);
        assert!(!native_queue_is_live(), "a reset queue starts disconnected");

        let config = host.config();
        assert_eq!(ensure_live(|| Some(Ok(config))), Ok(true));
        assert!(native_queue_is_live(), "the first submission connected");

        let batch = submission(31, 300, 4);
        assert_eq!(
            submit_recorded_batch(std::slice::from_ref(&batch), 9),
            Ok(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                submissions: 1,
            })
        );
        // The guest numbers the frame 31; the session stamps its own sequence,
        // which starts at 1, into the frame it sends. Everything else is the
        // encoded submission unchanged.
        let mut wire = batch.clone();
        wire.sequence = 1;
        assert_eq!(
            carried
                .recv_timeout(TEST_TIMEOUT)
                .expect("host saw the frame"),
            wire,
            "the submission reached the real socket with the session's own sequence"
        );

        assert_eq!(telemetry::global().recorded_frames(), 1);
        assert_eq!(
            telemetry::global().d3dmetal_fallback_count(),
            0,
            "the native path never records a D3DMetal fallback"
        );
        assert_eq!(telemetry::global().assert_no_fallback(), Ok(()));

        native_queue_reset();
        assert!(!native_queue_is_live());
    }

    /// With no endpoint configured the queue keeps today's explicit transport
    /// failure: nothing connects, nothing is recorded, the frame stays queued.
    #[test]
    fn without_an_endpoint_the_queue_fails_explicitly() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        assert_eq!(ensure_live(|| None), Ok(false));
        assert!(!native_queue_is_live());

        let error = submit_recorded_batch(&[submission(32, 301, 5)], 7)
            .expect_err("no host means no success");
        assert!(
            matches!(&error, NativeQueueError::Transport(why) if why.contains("not connected")),
            "unexpected error {error:?}"
        );
        assert_eq!(
            telemetry::global().recorded_frames(),
            0,
            "a frame that never reached the host is not a native frame"
        );
        assert_eq!(
            native_queue().pending(),
            1,
            "the refused frame is still queued, not dropped"
        );
        native_queue_reset();
        assert_eq!(native_queue().pending(), 0);
    }

    // ------------------------------------------- named submission refusals

    /// The per-boot refusal this task fixes: a list that recorded nothing
    /// reaches the queue as an empty batch. It is not a submission, so the sink
    /// is never touched and no refusal is counted. Before the fix it moved
    /// `submits_refused` by one, unnamed.
    #[test]
    fn an_empty_list_batch_is_not_a_refused_submission() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        assert_eq!(ensure_live(|| None), Ok(false));
        // The submit counters are session totals, so the test compares the
        // delta: another test in this process may already have counted one.
        let before = telemetry::global().submit_counts();
        let before_named = telemetry::global().named_submit_refusal_histogram();

        let error = submit_recorded_batch(&[], 0).expect_err("an empty batch carries no frame");
        assert!(
            matches!(&error, NativeQueueError::Empty(why) if why.contains("no command buffer")),
            "unexpected error {error:?}"
        );
        assert_eq!(
            telemetry::global().submit_counts(),
            before,
            "an empty stream is not a refused submission"
        );
        assert_eq!(
            telemetry::global().named_submit_refusal_histogram(),
            before_named,
            "nothing was refused, so nothing is named"
        );
        assert_eq!(native_queue().pending(), 0, "nothing was queued either");
        native_queue_reset();
    }

    /// The other empty-stream shape: submissions present, none carrying a
    /// command. Still not a submission, still not a refusal.
    #[test]
    fn a_batch_with_no_command_buffer_is_not_a_submission() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        assert_eq!(ensure_live(|| None), Ok(false));
        let before = telemetry::global().submit_counts();
        let before_named = telemetry::global().named_submit_refusal_histogram();

        let mut empty = submission(41, 411, 1);
        empty.commands.clear();
        assert!(matches!(
            submit_recorded_batch(std::slice::from_ref(&empty), 0),
            Err(NativeQueueError::Empty(_))
        ));
        assert_eq!(telemetry::global().submit_counts(), before);
        assert_eq!(
            telemetry::global().named_submit_refusal_histogram(),
            before_named
        );
        assert_eq!(native_queue().pending(), 0);
        native_queue_reset();
    }

    /// The per-list seam skips a list that recorded nothing and returns
    /// `Ok(None)`; a list that did record is carried exactly as before.
    #[test]
    fn a_list_that_recorded_nothing_is_skipped_not_refused() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        assert_eq!(ensure_live(|| None), Ok(false));
        let before = telemetry::global().submit_counts();
        let before_named = telemetry::global().named_submit_refusal_histogram();

        assert_eq!(
            submit_list_batch(&[], 0),
            Ok(None),
            "no frame: nothing to submit"
        );
        assert_eq!(telemetry::global().submit_counts(), before);
        assert_eq!(
            telemetry::global().named_submit_refusal_histogram(),
            before_named
        );
        assert_eq!(native_queue().pending(), 0);
        native_queue_reset();
    }

    /// The no-client deferral is bounded: the first
    /// [`NO_CLIENT_DEFER_BOUND`] batches are deferred (their frames stay
    /// queued), the next one counts the refusal exactly once under
    /// `no_client`, and the rest of the streak stays silent.
    #[test]
    fn a_no_client_streak_refuses_exactly_once_at_the_bound() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        assert_eq!(ensure_live(|| None), Ok(false));
        let (ok_before, refused_before) = telemetry::global().submit_counts();
        let named_before = telemetry::global()
            .named_submit_refusal_histogram()
            .get(submit_refusals::NO_CLIENT)
            .copied()
            .unwrap_or(0);

        let batch = submission(0, 512, 1);
        for deferred in 0..NO_CLIENT_DEFER_BOUND {
            assert_eq!(deferred_batches(), deferred);
            let error = submit_recorded_batch(std::slice::from_ref(&batch), 0)
                .expect_err("no client means no success");
            assert!(
                matches!(error, NativeQueueError::Transport(_)),
                "unexpected error {error:?}"
            );
            assert_eq!(
                telemetry::global().submit_counts().1,
                refused_before,
                "batch {deferred} is deferred, not refused"
            );
        }
        assert_eq!(deferred_batches(), NO_CLIENT_DEFER_BOUND);

        // The bound is hit: one refusal, named.
        let _ = submit_recorded_batch(std::slice::from_ref(&batch), 0).expect_err("still no host");
        assert_eq!(telemetry::global().submit_counts().1, refused_before + 1);
        assert_eq!(telemetry::global().submit_counts().0, ok_before);
        assert_eq!(
            telemetry::global()
                .named_submit_refusal_histogram()
                .get(submit_refusals::NO_CLIENT)
                .copied(),
            Some(named_before + 1),
            "the one refusal carries the no_client name"
        );

        // Later attempts of the same streak do not inflate the count.
        for _ in 0..3 {
            let _ = submit_recorded_batch(std::slice::from_ref(&batch), 0);
            assert_eq!(telemetry::global().submit_counts().1, refused_before + 1);
        }

        // Teardown starts a new streak; a carried batch does the same (the
        // reconstructed boot below carries one and leaves the streak at zero).
        native_queue_reset();
        assert_eq!(deferred_batches(), 0);
        assert_eq!(native_queue().pending(), 0);
    }

    /// Every refusal the queue counts passes a static reason from the fixed
    /// table, and each class maps to its own name.
    #[test]
    fn every_refused_batch_is_counted_under_a_static_reason() {
        use crate::native_metal::telemetry::{SUBMIT_REFUSAL_NAMES, submit_refusals};

        let producer = ProducerError::unsupported_opcode("test", 7);
        let cases = [
            (
                NativeQueueError::Empty("test"),
                submit_refusals::NO_COMMAND_BUFFER,
            ),
            (
                NativeQueueError::Encode(WireError::ZeroSequence),
                submit_refusals::ENCODE,
            ),
            (
                NativeQueueError::Refused("host".to_string()),
                submit_refusals::HOST_REFUSED,
            ),
            (
                NativeQueueError::Transport("reset".to_string()),
                submit_refusals::NO_CLIENT,
            ),
            (
                NativeQueueError::Producer(producer),
                submit_refusals::PRODUCER_UNSUPPORTED,
            ),
            (
                NativeQueueError::NoSwapchain,
                submit_refusals::PRESENT_REFUSED,
            ),
        ];
        for (error, expected) in cases {
            for attached in [false, true] {
                let reason = submit_refusal_reason(&error, attached);
                assert!(
                    SUBMIT_REFUSAL_NAMES.contains(&reason),
                    "{reason} is not in the fixed table"
                );
                if !(attached && matches!(&error, NativeQueueError::Transport(_))) {
                    assert_eq!(reason, expected, "{error:?} attached={attached}");
                }
            }
        }
        // A transport fault on a live session is a transport refusal, not a
        // missing client.
        assert_eq!(
            submit_refusal_reason(&NativeQueueError::Transport("reset".to_string()), true),
            submit_refusals::TRANSPORT
        );
    }

    /// The boot sequence reconstructed: two lists with commands are carried,
    /// the empty one is skipped, and the session reports two successes and no
    /// refused submission.
    #[test]
    fn a_reconstructed_boot_sequence_reports_no_refused_submission() {
        let _serial = serialized();
        native_queue_reset();
        reset_sequences(1);
        telemetry::global().reset();
        let (ok_before, refused_before) = telemetry::global().submit_counts();
        let named_before = telemetry::global().named_submit_refusal_histogram();
        let (host, carried) = TestHost::spawn(vec![ReplyStatus::Ok, ReplyStatus::Ok]);
        let config = host.config();
        assert_eq!(ensure_live(|| Some(Ok(config))), Ok(true));

        let first = submission(0, 601, 1);
        let second = submission(0, 602, 1);
        assert!(matches!(
            submit_list_batch(std::slice::from_ref(&first), 3),
            Ok(Some(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                ..
            }))
        ));
        // The title executes a list that recorded nothing: skipped, not refused.
        assert_eq!(submit_list_batch(&[], 1), Ok(None));
        assert!(matches!(
            submit_list_batch(std::slice::from_ref(&second), 2),
            Ok(Some(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                ..
            }))
        ));

        assert_eq!(
            telemetry::global().submit_counts(),
            (ok_before + 2, refused_before),
            "the reconstructed boot reports two submissions and no refusal"
        );
        assert_eq!(
            telemetry::global().named_submit_refusal_histogram(),
            named_before,
            "no submission-refusal reason was recorded"
        );
        assert_eq!(telemetry::global().recorded_frames(), 2);
        assert_eq!(deferred_batches(), 0, "a carried batch ends the streak");
        assert_eq!(
            telemetry::global().d3dmetal_fallback_count(),
            0,
            "no host D3D12 and no D3DMetal involvement"
        );
        let mut expected_first = first.clone();
        expected_first.sequence = 1;
        let mut expected_second = second.clone();
        expected_second.sequence = 2;
        assert_eq!(
            carried.recv_timeout(TEST_TIMEOUT).expect("first"),
            expected_first,
            "the first list's identity and sequence are preserved"
        );
        assert_eq!(
            carried.recv_timeout(TEST_TIMEOUT).expect("second"),
            expected_second,
            "the skipped empty list consumed no sequence"
        );
        native_queue_reset();
    }

    /// A refused send leaves the batch at the front of the queue, intact and
    /// unsent; the next flush carries exactly those bytes once.
    #[test]
    fn a_refused_send_leaves_the_outbound_frame_intact() {
        let mut queue = NativeQueue::new(FlakySink {
            failures: 1,
            frames: Vec::new(),
        });
        let batch = submission(33, 302, 6);
        assert!(matches!(
            queue.submit(std::slice::from_ref(&batch)),
            Err(NativeQueueError::Transport(_))
        ));
        assert_eq!(queue.pending(), 1, "the failed frame stays queued");
        assert_eq!(queue.sent(), 0, "nothing was counted as sent");
        assert!(queue.sink().frames.is_empty());

        assert_eq!(queue.flush(), Ok(vec![ReplyStatus::Ok]));
        assert_eq!(queue.pending(), 0);
        assert_eq!(queue.sent(), 1);
        assert_eq!(
            decode_submission_v3(&queue.sink().frames[0]).expect("canonical v3"),
            batch,
            "the bytes that finally went out are the bytes that were refused"
        );
    }

    /// A live sink's `AlreadyExecuted` still reaches the caller and is not
    /// retried: the queue holds nothing to send again.
    #[test]
    fn a_live_already_executed_reply_is_surfaced_once() {
        let _serial = serialized();
        native_queue_reset();
        let (host, carried) = TestHost::spawn(vec![ReplyStatus::AlreadyExecuted]);
        let config = host.config();
        assert_eq!(ensure_live(|| Some(Ok(config))), Ok(true));

        assert_eq!(
            submit_recorded_batch(&[submission(34, 303, 7)], 1),
            Ok(NativeDispatch::Native {
                status: ReplyStatus::AlreadyExecuted,
                submissions: 1,
            })
        );
        let _ = carried.recv_timeout(TEST_TIMEOUT).expect("one frame");
        assert_eq!(native_queue().pending(), 0, "nothing is retried");
        native_queue_reset();
    }

    /// End-to-end over a loopback host: a submission the host refuses with
    /// `ExecutionFailed` is answered, consumed and surfaced, and the next
    /// submission keeps the same session alive at the next sequence. This is
    /// Boot #21's shape without a GPU: no resend, no protocol violation.
    #[test]
    fn a_live_host_refusal_does_not_desynchronise_the_next_submission() {
        let _serial = serialized();
        native_queue_reset();
        reset_sequences(1);
        let (host, carried) = TestHost::spawn(vec![ReplyStatus::ExecutionFailed, ReplyStatus::Ok]);
        let config = host.config();
        assert_eq!(ensure_live(|| Some(Ok(config))), Ok(true));

        let error = submit_recorded_batch(&[submission(0, 41, 1)], 1)
            .expect_err("the host refused the first submission");
        assert!(
            counts_as_refused_submission(&error),
            "the refusal reaches the caller: {error}"
        );

        assert_eq!(
            submit_recorded_batch(&[submission(0, 42, 1)], 1),
            Ok(NativeDispatch::Native {
                status: ReplyStatus::Ok,
                submissions: 1,
            }),
            "the session keeps running after an ordinary refusal"
        );

        let first = carried.recv_timeout(TEST_TIMEOUT).expect("first frame");
        let second = carried.recv_timeout(TEST_TIMEOUT).expect("second frame");
        assert_eq!(first.sequence, 1);
        assert_eq!(second.sequence, 2, "the refused sequence is not re-sent");
        assert!(
            native_queue_is_live(),
            "the refusal did not end the session"
        );
        assert_eq!(native_queue().pending(), 0, "nothing is left to resend");
        native_queue_reset();
    }

    /// The D3D12 backend touches neither the native queue nor the telemetry
    /// counters: no encode, no sink call, no frame sample.
    #[test]
    fn the_d3d12_backend_leaves_the_queue_and_telemetry_untouched() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let mut queue = NativeQueue::new(RecordingSink::default());
        let before = telemetry::global().snapshot();

        let (dispatch, timing) =
            dispatch_measured(GpuBackend::D3d12, &mut queue, &[submission(35, 304, 8)])
                .expect("the host path never fails on the native queue");
        assert_eq!(dispatch, NativeDispatch::Host);
        assert_eq!(timing, None, "the host path reports no native timing");

        assert_eq!(queue.sink().frames.len(), 0);
        assert_eq!(queue.sent(), 0);
        assert!(queue.is_empty());
        assert_eq!(telemetry::global().snapshot(), before);
        assert!(!native_queue_is_live());
    }

    /// A unique path for a test's shared fence page.
    fn test_page(label: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "victory-gpu-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// A loopback host that accepts one session, acknowledges the fence page
    /// (kind 6) and then hands the stream to `serve`.
    fn page_host<F>(ready: mpsc::Sender<()>, serve: F) -> (String, JoinHandle<()>)
    where
        F: FnOnce(&mut std::net::TcpStream) + Send + 'static,
    {
        let listener =
            TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("bind loopback");
        let port = listener.local_addr().expect("listener address").port();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept the guest");
            stream
                .set_read_timeout(Some(TEST_TIMEOUT))
                .expect("server read timeout");
            let (kind, payload) = read_frame(&mut stream);
            assert_eq!(kind, KIND_AUTH, "the first frame authenticates");
            assert_eq!(payload, SECRET);
            write_frame(&mut stream, KIND_ACK, &[0]);
            let (kind, payload) = read_frame(&mut stream);
            assert_eq!(kind, crate::native_metal::client::KIND_FENCE_PAGE);
            assert_eq!(payload.len(), 8);
            write_frame(&mut stream, KIND_ACK, &[0]);
            ready.send(()).expect("report ready");
            serve(&mut stream);
        });
        (format!("127.0.0.1:{port}"), handle)
    }

    /// A loopback host that accepts one session and acknowledges the
    /// authentication **without** a fence page (registration was configured
    /// but could not map a usable page). It then hands the stream to `serve`.
    fn no_page_host<F>(ready: mpsc::Sender<()>, serve: F) -> (String, JoinHandle<()>)
    where
        F: FnOnce(&mut std::net::TcpStream) + Send + 'static,
    {
        let listener =
            TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).expect("bind loopback");
        let port = listener.local_addr().expect("listener address").port();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept the guest");
            stream
                .set_read_timeout(Some(TEST_TIMEOUT))
                .expect("server read timeout");
            let (kind, payload) = read_frame(&mut stream);
            assert_eq!(kind, KIND_AUTH, "the first frame authenticates");
            assert_eq!(payload, SECRET);
            write_frame(&mut stream, KIND_ACK, &[0]);
            ready.send(()).expect("report ready");
            serve(&mut stream);
        });
        (format!("127.0.0.1:{port}"), handle)
    }

    /// A live host session with no shared page must not retire a fence on its
    /// kind 5 reply: since ADR-017 the reply follows `commit`, not GPU
    /// completion, so retiring there would let the title overwrite a buffer
    /// the GPU still reads. The degraded channel is counted and named instead.
    #[test]
    fn a_live_session_without_a_page_keeps_signals_pending() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let refused_page = test_page("absent-completion-page");
        // A page file of the wrong length is unusable: registration is
        // attempted and fails, leaving the live client with no page.
        std::fs::write(&refused_page, [0u8; 32]).expect("write a refused page");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = no_page_host(ready, |stream| {
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence: u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]),
                status: ReplyStatus::Ok,
            })
            .expect("reply encodes");
            write_frame(stream, KIND_SUBMISSION_V3, &reply);
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(refused_page.clone()),
        )
        .expect("an authenticated client");
        assert_eq!(
            client.completed_fence(),
            None,
            "an unusable page is genuinely absent"
        );
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("host ready");

        // One accepted batch numbers the session, so the live sink reports a
        // wire sequence a fence would wait on.
        let status = submit_recorded_batch(&[submission(1, 303, 7)], 0)
            .expect("the host accepts the batch");
        assert!(matches!(status, NativeDispatch::Native { .. }));
        assert!(
            super::LAST_SEQUENCE.load(Ordering::Acquire) >= 1,
            "the accepted batch must be the sequence the fence waits on"
        );

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        signal_native(fence, 9);
        assert_eq!(
            crate::fence::value(fence),
            0,
            "a live session without a page cannot prove GPU completion at reply time"
        );
        assert!(
            completion_channel_absent_count() >= 1,
            "the absent completion channel must be counted"
        );
        assert!(
            completion_channel_held_signal_count() >= 1,
            "the pending signal must be counted, not silently skipped"
        );

        // Teardown drops the pending signal and releases the reference it keeps
        // (a real session restart completes it explicitly instead).
        native_queue_reset();
        assert_eq!(crate::object::refs(fence), 1);
        drop(handle);
        let _ = std::fs::remove_file(&refused_page);
        // SAFETY: the fence is one of ours; drop the test reference.
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(fence, 0x10)(
                fence
            ),
            0
        );
    }

    /// A queue `Wait` blocks until the shared page proves the value, so the
    /// work submitted after it cannot read a buffer the waited work still owns.
    #[test]
    fn a_native_queue_wait_blocks_until_the_page_completes_the_value() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let path = test_page("wait");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client with a page");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");
        super::LAST_SEQUENCE.store(1, Ordering::Release);

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        signal_native(fence, 9);

        // The host completes sequence 1 only after the waiter has started, so
        // a wait that returned immediately would complete the fence at 0.
        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("the host's own mapping");
        let publisher = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            host_page.publish(1);
        });
        let started = Instant::now();
        assert!(
            wait_native(fence, 9),
            "the wait must reach the completed value"
        );
        assert!(
            started.elapsed() >= Duration::from_millis(10),
            "the wait returned before the host completed the value"
        );
        assert_eq!(crate::fence::value(fence), 9);
        assert_eq!(native_queue_wait_count(), 1);
        assert_eq!(native_queue_wait_timeout_count(), 0);
        publisher.join().expect("publisher");

        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
        // SAFETY: the fence is one of ours; drop the test reference.
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(fence, 0x10)(
                fence
            ),
            0
        );
    }

    /// Cycle 76: a pending signal retires with no further guest call, even
    /// while another thread holds the session queue across a submission.
    ///
    /// The title parks in `WaitForSingleObject` on a `SetEventOnCompletion`
    /// event and makes no fence call of its own; before the watcher, nothing
    /// retired the signal unless some other thread happened to call in, and a
    /// poll that did call in blocked behind the submission holding the queue.
    #[test]
    fn the_completion_watcher_retires_a_signal_while_the_queue_is_busy() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let path = test_page("watcher");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client with a page");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");
        super::LAST_SEQUENCE.store(5, Ordering::Release);

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        signal_native(fence, 3);
        assert_eq!(crate::fence::value(fence), 0);
        let (_, _, retired_before) = fence_poll_counts();
        super::WATCHER_ACTIVE.store(true, Ordering::Relaxed);
        ensure_completion_watcher();

        // A submission holds the queue; the host then completes sequence 5.
        let busy = native_queue();
        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("the host's own mapping");
        host_page.publish(5);
        // The poll that finds the queue busy reads the cached page and does not
        // wait for the lock.
        let started = Instant::now();
        poll_native_fence();
        assert!(started.elapsed() < Duration::from_millis(50));
        let (_, busy_polls, _) = fence_poll_counts();
        assert!(busy_polls >= 1, "the poll found the queue busy");
        // Undo that explicit retirement to prove the watcher alone retires it.
        assert_eq!(crate::fence::value(fence), 3);
        super::LAST_SEQUENCE.store(6, Ordering::Release);
        crate::fence::keep(fence);
        signal_native_for_test_without_poll(fence, 4);
        host_page.publish(6);
        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::fence::value(fence) < 4 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            crate::fence::value(fence),
            4,
            "the watcher retired the signal with the queue still busy"
        );
        drop(busy);
        super::WATCHER_ACTIVE.store(false, Ordering::Relaxed);
        let _ = retired_before;

        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
        // SAFETY: the fence is one of ours; drop the test reference.
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(fence, 0x10)(
                fence
            ),
            0
        );
    }

    /// `GetCompletedValue` reads the shared page once: a signal stays pending
    /// until the host publishes the submission's sequence, then moves with no
    /// IPC round trip.
    #[test]
    fn the_shared_page_gates_signals_with_one_atomic_read() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        super::LAST_SEQUENCE.store(7, Ordering::Release);
        let path = test_page("fence");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            // Hold the session open until the client is dropped.
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client with a page");
        assert_eq!(client.completed_fence(), Some(0), "one atomic load");
        native_queue_install_client(client);
        ready_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("page registered");
        // Installing the session rebases the fence bookkeeping: a new host
        // page is cleared and numbers from 1, so the sequence a signal waits on
        // belongs to this session.
        assert_eq!(
            super::LAST_SEQUENCE.load(Ordering::Acquire),
            0,
            "a new session starts with no guest-visible fence progress"
        );
        // The submission before the signal reached sequence 7 in this session.
        super::LAST_SEQUENCE.store(7, Ordering::Release);

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        signal_native(fence, 9);
        // The queue owns a reference even if the caller releases its own
        // before the shared completion page advances.
        assert_eq!(crate::object::refs(fence), 2);
        crate::fence::let_go(fence);
        assert_eq!(crate::object::refs(fence), 1);
        crate::fence::keep(fence);
        assert_eq!(
            crate::fence::value(fence),
            0,
            "the signal waits for the host's completed sequence"
        );

        // The host publishes sequence 7 (the submission before the signal).
        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("the host's own mapping");
        host_page.publish(7);
        poll_native_fence();
        assert_eq!(crate::fence::value(fence), 9, "completed with one load");
        assert_eq!(crate::object::refs(fence), 1);

        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
        // SAFETY: the fence is one of ours; drop the test reference.
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(fence, 0x10)(
                fence
            ),
            0
        );
    }

    /// A resolver that records every retired token, for the held-backing test.
    struct RecordingResolver {
        retired: Mutex<Vec<u64>>,
    }

    impl RecordingResolver {
        fn new() -> Self {
            Self {
                retired: Mutex::new(Vec::new()),
            }
        }

        fn retired(&self) -> Vec<u64> {
            self.retired
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .clone()
        }
    }

    impl GuestRangeResolver for RecordingResolver {
        fn resolve(&self, address: u64, len: u64) -> Result<GuestRange, ResolveError> {
            Err(ResolveError::Unmapped { address, len })
        }

        fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
            Ok(1)
        }

        fn retire(&self, token: u64) -> Result<(), ResolveError> {
            self.retired
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(token);
            Ok(())
        }
    }

    #[test]
    fn c88_bottom_of_pipe_write_precedes_guest_fence() {
        let _serial = serialized();
        native_queue_reset();
        let path = test_page("write-before-signal");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client with a page");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence,
            ),
            S_OK,
        );
        super::LAST_SEQUENCE.store(1, Ordering::Release);
        signal_native(fence, 9);
        let mut word = 0u32;
        let mut armed = super::armed_writes();
        armed.entry(1).or_default().push(super::BottomOfPipeWrite {
            address: (&mut word as *mut u32) as u64,
            what: crate::queue::Written::Value(42),
            bytes: 4,
        });
        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("the host's own mapping");
        host_page.publish(1);

        // Hold the pending write so the poll cannot store it yet. The fence
        // must remain unchanged while the writeback is blocked.
        let (started, running) = mpsc::channel();
        let poller = std::thread::spawn(move || {
            started.send(()).unwrap();
            poll_native_fence();
        });
        running.recv_timeout(TEST_TIMEOUT).unwrap();
        let deadline = Instant::now() + Duration::from_millis(100);
        while crate::fence::value(fence) == 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let premature = crate::fence::value(fence);
        drop(armed);
        poller.join().unwrap();
        assert_eq!(word, 42);
        assert_eq!(crate::fence::value(fence), 9);
        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
        crate::fence::let_go(fence);
        assert_eq!(premature, 0, "guest observed the fence before the writeback");
    }

    #[test]
    fn c88_session_restart_does_not_publish_an_unproved_fence() {
        let _serial = serialized();
        native_queue_reset();
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence,
            ),
            S_OK,
        );
        super::LAST_SEQUENCE.store(1, Ordering::Release);
        crate::fence::keep(fence);
        signal_native_for_test_without_poll(fence, 9);
        note_session_restarted(2);

        let observed = crate::fence::value(fence);
        assert!(super::pending_signals().is_empty());
        crate::fence::let_go(fence);
        native_queue_reset();
        assert_eq!(observed, 0, "restart invented completion for lost work");
    }

    /// The guest-backed pins a finished list holds are not retired when the
    /// list is reset: since ADR-017 the kind 5 reply follows commit, so only
    /// the shared page proves the submission retired.
    /// Before the hold queue existed this test's token was retired immediately
    /// at the reply, freeing backing a committed command buffer still reads.
    #[test]
    fn guest_backing_is_held_until_the_page_completes_the_submission() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let path = test_page("retained");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client with a page");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");

        let recorder = Arc::new(RecordingResolver::new());
        bindings::set_resolver_arc(recorder.clone());

        // The list was recorded for submission 4; the host has already replied
        // `Ok`, but its completion has not been observed.
        hold_retained(4, &[0x1000]);
        poll_native_fence();
        assert!(
            recorder.retired().is_empty(),
            "the backing was released before the completion page proved the submission"
        );

        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("the host's own mapping");
        host_page.publish(3);
        poll_native_fence();
        assert!(
            recorder.retired().is_empty(),
            "a page value below the recorded sequence must keep the backing held"
        );

        host_page.publish(4);
        poll_native_fence();
        assert_eq!(
            recorder.retired(),
            vec![0x1000],
            "the recorded sequence completing retires the backing exactly once"
        );
        assert_eq!(retained().len(), 0, "the hold queue drained");

        let _ = bindings::clear_resolver();
        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    /// A signal waits for the sequence recorded at signal time, not for a
    /// submission another queue sends later. `LAST_SEQUENCE` is global, so a
    /// later queue only raises the value a signal waits on; it can never retire
    /// the signal early, and a page value below the recorded sequence keeps it
    /// pending even when a different queue has submitted since.
    #[test]
    fn a_signal_waits_for_its_own_recorded_sequence_not_a_later_queue() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        super::LAST_SEQUENCE.store(4, Ordering::Release);
        let path = test_page("sequence");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client with a page");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");
        // Installation rebases the fence bookkeeping; this session's queue A
        // had submitted sequence 4 when the signal was recorded.
        super::LAST_SEQUENCE.store(4, Ordering::Release);

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        signal_native(fence, 11);
        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("the host's own mapping");

        // Queue A's own work (sequence 4) is not complete yet.
        host_page.publish(3);
        poll_native_fence();
        assert_eq!(crate::fence::value(fence), 0);

        // A later submission on another queue raises the process-wide value;
        // the pending signal must still wait for what it recorded, not complete
        // because that other queue's submission was accepted.
        super::LAST_SEQUENCE.store(9, Ordering::Release);
        poll_native_fence();
        assert_eq!(
            crate::fence::value(fence),
            0,
            "a later queue submission retired a signal that recorded sequence 4"
        );

        host_page.publish(4);
        poll_native_fence();
        assert_eq!(
            crate::fence::value(fence),
            11,
            "the recorded sequence completing must retire the signal"
        );

        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
        // SAFETY: the fence is one of ours; drop the test reference.
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(fence, 0x10)(
                fence
            ),
            0
        );
    }

    /// With a disconnected queue no host work exists, so every pending signal
    /// completes immediately.
    #[test]
    fn without_a_page_a_signal_completes_after_the_synchronous_reply() {
        let _serial = serialized();
        native_queue_reset();
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        signal_native(fence, 3);
        assert_eq!(crate::fence::value(fence), 3);
        // SAFETY: the fence is one of ours.
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(fence, 0x10)(
                fence
            ),
            0
        );
    }

    /// The native presenter registers its surface and carries one `Present`
    /// command over the live queue; a refused registration is an explicit
    /// presenter error.
    #[test]
    fn the_wire_presenter_registers_the_surface_and_carries_a_present() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let _ = take_present();
        let path = test_page("present");
        let (ready, ready_rx) = mpsc::channel();
        let (carried, carried_rx) = mpsc::channel();
        crate::resource::reset_composition_census();
        let (endpoint, handle) = page_host(ready, move |stream| {
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            assert_eq!(payload.len(), 16);
            write_frame(stream, KIND_ACK, &[0]);
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let inner = carried_submission(&payload);
            carried.send(inner).expect("report the present");
            let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence: u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]),
                status: ReplyStatus::Ok,
            })
            .expect("reply encodes");
            write_frame(stream, KIND_SUBMISSION_V3, &reply);
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("registered");
        install_wire_present(42, 42, 64, 64).expect("install the wire presenter");
        reset_present_list_sequence();
        let before = telemetry::global().present_counts();

        let frame = present_registered().expect("the host accepted the frame");
        assert_eq!((frame.surface_id, frame.frame_index), (42, 0));
        let delivered = carried_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw it");
        assert_eq!(delivered.list.map(|list| list.list_id), Some(1));
        assert!(
            matches!(
                delivered.commands.as_slice(),
                [victory_metal::wire_v3::CommandV3::Present(present)]
                    if present.surface_id == 42 && present.sync_interval == 0
            ),
            "unexpected commands {:?}",
            delivered.commands
        );
        assert_eq!(
            telemetry::global().present_counts(),
            (before.0 + 1, before.1)
        );
        assert_eq!(telemetry::global().d3dmetal_fallback_count(), 0);

        let _ = take_present();
        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    /// A surface the host refuses makes `Present` fail explicitly and is
    /// counted as a refused present.
    #[test]
    fn a_refused_surface_registration_refuses_the_present() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        let _ = take_present();
        let path = test_page("present-refused");
        let (ready, ready_rx) = mpsc::channel();
        crate::resource::reset_composition_census();
        let (endpoint, handle) = page_host(ready, move |stream| {
            let (kind, _payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            write_frame(stream, KIND_ACK, &[1]);
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("registered");
        install_wire_present(43, 43, 64, 64).expect("install");
        let before = telemetry::global().present_counts();

        let error = present_registered().expect_err("a refused surface cannot present");
        assert!(
            matches!(error, NativeQueueError::Present(_)),
            "unexpected error {error:?}"
        );
        assert_eq!(
            telemetry::global().present_counts(),
            (before.0, before.1 + 1)
        );
        assert_eq!(telemetry::global().d3dmetal_fallback_count(), 0);
        let _ = take_present();
        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    /// The drawn allocation a present follows; its guest handle is also the
    /// surface id the kind-9 rebind registers.
    const REBIND_TARGET: u64 = 0x500;

    /// A changed composition target is registered once as a kind-9 surface and
    /// presented through that surface id; the next frame naming the same target
    /// registers nothing.
    #[test]
    fn a_changed_composition_target_rebinds_the_present_surface_once() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        crate::resource::reset_composition_census();
        crate::resource::reset_composition_rebind_for_test();
        let _ = take_present();
        let path = test_page("present-rebind");
        let (ready, ready_rx) = mpsc::channel();
        let (carried, carried_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, move |stream| {
            // The drawn allocation is a texture the host already knows.
            let (kind, _payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_TEXTURE_REG);
            write_frame(stream, KIND_ACK, &[0]);
            // The frozen surface, then the drawn allocation's own surface id.
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            assert_eq!(payload.len(), 16);
            write_frame(stream, KIND_ACK, &[0]);
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            assert_eq!(
                u64::from_le_bytes(payload[0..8].try_into().expect("surface id")),
                REBIND_TARGET,
                "the rebind registers the drawn allocation's own surface id"
            );
            assert_eq!(
                u64::from_le_bytes(payload[8..16].try_into().expect("texture id")),
                REBIND_TARGET,
                "the rebind registers the drawn allocation"
            );
            write_frame(stream, KIND_ACK, &[0]);
            for _ in 0..2 {
                let (kind, payload) = read_frame(stream);
                assert_eq!(kind, KIND_SUBMISSION_V3);
                let inner = carried_submission(&payload);
                carried.send(inner.clone()).expect("report the present");
                let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                    sequence: inner.sequence,
                    status: ReplyStatus::Ok,
                })
                .expect("reply encodes");
                write_frame(stream, KIND_SUBMISSION_V3, &reply);
            }
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("registered");
        assert!(
            register_texture(REBIND_TARGET, 1, 3, 28, 1, 1, 64, 64, 1, 1, 1)
                .expect("the drawn allocation registers as a texture")
        );
        install_wire_present(42, 42, 64, 64).expect("install the wire presenter");
        let desc = crate::resource::test_texture_desc(64, 64, 28, 0x1);
        crate::resource::note_present_surface(42, &desc);
        crate::resource::note_colour_target(REBIND_TARGET, &desc);

        let first = present_registered().expect("the rebind frame presents");
        assert_eq!((first.surface_id, first.frame_index), (42, 0));
        let delivered = carried_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw the first present");
        assert!(
            matches!(
                delivered.commands.as_slice(),
                [victory_metal::wire_v3::CommandV3::Present(present)]
                    if present.surface_id == REBIND_TARGET
            ),
            "the present must name the drawn allocation: {:?}",
            delivered.commands
        );
        let counts = crate::resource::composition_rebind_counts();
        assert_eq!(
            (
                counts.attempts,
                counts.accepted,
                counts.refused,
                counts.frozen
            ),
            (1, 1, 0, 0),
            "one accepted rebind: {counts:?}"
        );

        let second = present_registered().expect("the unchanged target presents");
        assert_eq!((second.surface_id, second.frame_index), (42, 1));
        let delivered = carried_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw the second present");
        assert!(
            matches!(
                delivered.commands.as_slice(),
                [victory_metal::wire_v3::CommandV3::Present(present)]
                    if present.surface_id == REBIND_TARGET
            ),
            "an unchanged target still presents through the rebind: {:?}",
            delivered.commands
        );
        let counts = crate::resource::composition_rebind_counts();
        assert_eq!(
            (
                counts.attempts,
                counts.accepted,
                counts.refused,
                counts.frozen
            ),
            (1, 1, 0, 0),
            "an unchanged target must not register again: {counts:?}"
        );

        let _ = take_present();
        native_queue_reset();
        crate::resource::reset_composition_census();
        crate::resource::reset_composition_rebind_for_test();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    /// A refused rebind keeps the frozen surface, does not fail `present`, and
    /// does not ask the host again for the same target on the next frame.
    #[test]
    fn a_refused_composition_rebind_keeps_the_frozen_surface() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        crate::resource::reset_composition_census();
        crate::resource::reset_composition_rebind_for_test();
        let _ = take_present();
        let path = test_page("present-rebind-refused");
        let (ready, ready_rx) = mpsc::channel();
        let (carried, carried_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, move |stream| {
            let (kind, _payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_TEXTURE_REG);
            write_frame(stream, KIND_ACK, &[0]);
            let (kind, _payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            write_frame(stream, KIND_ACK, &[0]);
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            assert_eq!(
                u64::from_le_bytes(payload[0..8].try_into().expect("surface id")),
                REBIND_TARGET,
                "the rebind names the drawn allocation's own surface id"
            );
            assert_eq!(
                u64::from_le_bytes(payload[8..16].try_into().expect("texture id")),
                REBIND_TARGET,
                "the rebind names the drawn allocation"
            );
            // The host refuses the new backing texture.
            write_frame(stream, KIND_ACK, &[1]);
            // Both frames present the frozen surface; only one rebind was asked.
            for _ in 0..2 {
                let (kind, payload) = read_frame(stream);
                assert_eq!(kind, KIND_SUBMISSION_V3);
                let inner = carried_submission(&payload);
                carried.send(inner.clone()).expect("report the present");
                let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                    sequence: inner.sequence,
                    status: ReplyStatus::Ok,
                })
                .expect("reply encodes");
                write_frame(stream, KIND_SUBMISSION_V3, &reply);
            }
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("registered");
        assert!(
            register_texture(REBIND_TARGET, 1, 3, 28, 1, 1, 64, 64, 1, 1, 1).expect("register")
        );
        install_wire_present(42, 42, 64, 64).expect("install the wire presenter");
        let desc = crate::resource::test_texture_desc(64, 64, 28, 0x1);
        crate::resource::note_present_surface(42, &desc);
        crate::resource::note_colour_target(REBIND_TARGET, &desc);

        let first = present_registered().expect("a refused rebind never fails the frame");
        assert_eq!((first.surface_id, first.frame_index), (42, 0));
        let delivered = carried_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw the frozen present");
        assert!(
            matches!(
                delivered.commands.as_slice(),
                [victory_metal::wire_v3::CommandV3::Present(present)]
                    if present.surface_id == 42
            ),
            "a refusal keeps the frozen surface: {:?}",
            delivered.commands
        );
        let counts = crate::resource::composition_rebind_counts();
        assert_eq!(
            (
                counts.attempts,
                counts.accepted,
                counts.refused,
                counts.frozen
            ),
            (1, 0, 1, 1),
            "one refused rebind: {counts:?}"
        );

        let second = present_registered().expect("the held frame still presents");
        assert_eq!((second.surface_id, second.frame_index), (42, 1));
        let delivered = carried_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw the held present");
        assert!(
            matches!(
                delivered.commands.as_slice(),
                [victory_metal::wire_v3::CommandV3::Present(present)]
                    if present.surface_id == 42
            ),
            "the held target keeps the frozen surface: {:?}",
            delivered.commands
        );
        let counts = crate::resource::composition_rebind_counts();
        assert_eq!(
            (
                counts.attempts,
                counts.accepted,
                counts.refused,
                counts.frozen
            ),
            (1, 0, 1, 2),
            "the refused target is not retried every frame: {counts:?}"
        );

        let _ = take_present();
        native_queue_reset();
        crate::resource::reset_composition_census();
        crate::resource::reset_composition_rebind_for_test();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    /// With no selected composition target the frozen surface is presented and
    /// the absence is counted; no registration is attempted.
    #[test]
    fn without_a_composition_target_the_frozen_surface_presents() {
        let _serial = serialized();
        native_queue_reset();
        telemetry::global().reset();
        crate::resource::reset_composition_census();
        crate::resource::reset_composition_rebind_for_test();
        let _ = take_present();
        let path = test_page("present-no-target");
        let (ready, ready_rx) = mpsc::channel();
        let (carried, carried_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, move |stream| {
            let (kind, _payload) = read_frame(stream);
            assert_eq!(kind, crate::native_metal::client::KIND_SURFACE_REG);
            write_frame(stream, KIND_ACK, &[0]);
            let (kind, payload) = read_frame(stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let inner = carried_submission(&payload);
            carried.send(inner.clone()).expect("report the present");
            let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                sequence: inner.sequence,
                status: ReplyStatus::Ok,
            })
            .expect("reply encodes");
            write_frame(stream, KIND_SUBMISSION_V3, &reply);
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("an authenticated client");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("registered");
        install_wire_present(42, 42, 64, 64).expect("install the wire presenter");

        let frame = present_registered().expect("the frozen surface presents");
        assert_eq!((frame.surface_id, frame.frame_index), (42, 0));
        let delivered = carried_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw it");
        assert!(
            matches!(
                delivered.commands.as_slice(),
                [victory_metal::wire_v3::CommandV3::Present(present)]
                    if present.surface_id == 42
            ),
            "without a target the frozen surface is presented: {:?}",
            delivered.commands
        );
        let counts = crate::resource::composition_rebind_counts();
        assert_eq!(
            (counts.attempts, counts.accepted, counts.absent),
            (0, 0, 1),
            "absence is counted and nothing is registered: {counts:?}"
        );

        let _ = take_present();
        native_queue_reset();
        crate::resource::reset_composition_rebind_for_test();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    // --------------------------------------------------- dense sequences

    /// The Boot #2 failure, reproduced: a hundred `Close` calls on an empty
    /// list must consume no sequence, so the first real frame is sequence 1
    /// instead of 586 and the host's ledger stays dense.
    #[test]
    fn a_hundred_empty_closes_do_not_consume_a_sequence() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(RecordingSink::default());
        let mut list = MetalList::new(101).expect("list");

        for _ in 0..100 {
            list.close().expect("an empty close is not a submission");
            assert!(list.take().is_empty(), "an empty stream is never queued");
        }
        assert!(queue.is_empty(), "nothing reached the transport");

        list.producer_mut().present(1, 0).expect("present");
        list.close().expect("the first real frame closes");
        let batch = list.take();
        assert_eq!(batch.len(), 1);
        assert_eq!(
            batch[0].sequence, UNASSIGNED_SEQUENCE,
            "the list closes before the transport assigns the sequence"
        );

        assert_eq!(queue.submit(&batch), Ok(ReplyStatus::Ok));
        assert_eq!(queue.sink().frames.len(), 1, "one frame, not 101");
        let carried = decode_submission_v3(&queue.sink().frames[0]).expect("canonical v3");
        assert_eq!(carried.sequence, 1, "the first real frame is sequence 1");
        assert_eq!(carried.list.map(|list| list.list_id), Some(101));
    }

    /// One streamed list enqueued as N submissions is counted as one list with
    /// N submissions, although each frame names its own wire identity.
    #[test]
    fn a_streamed_list_is_one_census_row_after_enqueue() {
        let _serial = serialized();
        reset_sequences(1);
        const LIST_ID: u64 = 0x54_E7;
        let mut list = MetalList::new(LIST_ID).expect("list");
        {
            let producer = list.producer_mut();
            producer.set_compute_pipeline(0x700).expect("pipeline");
            producer
                .set_compute_threadgroup_size([8, 1, 1])
                .expect("threadgroup");
            for _ in 0..(victory_metal::wire_v3::MAX_COMMANDS_V3 + 10) {
                producer.dispatch(1, 1, 1).expect("dispatch");
            }
        }
        list.close().expect("close");
        let batch = list.take();
        assert!(batch.len() > 1, "the list must stream into several frames");

        let mut queue = NativeQueue::new(RecordingSink::default());
        assert_eq!(queue.enqueue(&batch), Ok(batch.len()));

        let rows: Vec<_> = telemetry::streamed_list_rows()
            .into_iter()
            .filter(|row| row.list_id == LIST_ID)
            .collect();
        assert_eq!(rows.len(), 1, "one logical list keeps one row");
        assert_eq!(rows[0].list_generation, 1);
        assert_eq!(
            rows[0].submissions as usize,
            batch.len(),
            "every continuation of the recording is counted as one list's submission"
        );
        let expected_commands: u64 = batch
            .iter()
            .map(|submission| u64::try_from(submission.commands.len()).unwrap_or(u64::MAX))
            .sum();
        assert_eq!(rows[0].commands, expected_commands);
        assert!(
            telemetry::streamed_list_totals().continuations >= (batch.len() - 1) as u64,
            "the continuations are counted session-wide"
        );
    }

    /// Two lists closed, one empty and one with a frame: the empty one yields
    /// nothing, so exactly one outbound frame goes out, at sequence 1.
    #[test]
    fn an_empty_list_beside_a_real_list_yields_one_frame() {
        let _serial = serialized();
        reset_sequences(1);
        let mut empty = MetalList::new(201).expect("empty list");
        empty.close().expect("close");
        let mut real = MetalList::new(202).expect("real list");
        real.producer_mut().present(1, 0).expect("present");
        real.close().expect("close");

        let mut batch = empty.take();
        assert!(batch.is_empty(), "the empty close carried no submission");
        batch.extend(real.take());
        assert_eq!(batch.len(), 1);

        let mut queue = NativeQueue::new(RecordingSink::default());
        assert_eq!(queue.submit(&batch), Ok(ReplyStatus::Ok));
        assert_eq!(queue.sink().frames.len(), 1);
        let carried = decode_submission_v3(&queue.sink().frames[0]).expect("canonical v3");
        assert_eq!(carried.sequence, 1);
        assert_eq!(carried.list.map(|list| list.list_id), Some(202));
    }

    /// A list reset before execution drops an unassigned submission, so the
    /// frames it would have preceded still take sequences 1, 2, ... in order.
    #[test]
    fn a_list_reset_before_execution_keeps_the_ledger_dense() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(RecordingSink::default());
        let mut list = MetalList::new(301).expect("list");

        list.producer_mut().present(1, 0).expect("present");
        list.close().expect("close");
        // The title resets the list before `ExecuteCommandLists` takes it:
        // `reset` drops the pending submission, which never held a sequence
        // (its debug assertion checks that ordering).
        list.reset().expect("reset drops the pending frame");
        assert!(list.take().is_empty());

        for _ in 0..2 {
            list.producer_mut().present(1, 0).expect("present");
            list.close().expect("close");
            assert_eq!(queue.submit(&list.take()), Ok(ReplyStatus::Ok));
        }

        assert_eq!(queue.sink().frames.len(), 2);
        let sequences: Vec<u32> = queue
            .sink()
            .frames
            .iter()
            .map(|bytes| decode_submission_v3(bytes).expect("canonical v3").sequence)
            .collect();
        assert_eq!(
            sequences,
            vec![1, 2],
            "the dropped frame took no sequence from the ledger"
        );
    }

    /// A refused send leaves the frames queued with the sequences they were
    /// assigned at enqueue; the retry sends those same sequences once, in
    /// order, and never renumbers them.
    #[test]
    fn a_refused_send_retries_the_same_sequences_without_renumbering() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(FlakySink {
            failures: 1,
            frames: Vec::new(),
        });
        let batch = [submission(0, 401, 1), submission(0, 402, 2)];

        assert!(matches!(
            queue.submit(&batch),
            Err(NativeQueueError::Transport(_))
        ));
        assert_eq!(queue.pending(), 2, "the refused frames stay queued");
        assert_eq!(queue.sent(), 0);
        assert!(queue.sink().frames.is_empty());

        assert_eq!(queue.flush(), Ok(vec![ReplyStatus::Ok, ReplyStatus::Ok]));
        assert_eq!(queue.sent(), 2);
        let decoded: Vec<SubmissionV3> = queue
            .sink()
            .frames
            .iter()
            .map(|bytes| decode_submission_v3(bytes).expect("canonical v3"))
            .collect();
        assert_eq!(
            decoded
                .iter()
                .map(|frame| frame.sequence)
                .collect::<Vec<_>>(),
            vec![1, 2],
            "the retry keeps the sequences assigned at enqueue"
        );
        assert_eq!(
            decoded
                .iter()
                .map(|frame| frame.list.map(|list| list.list_id))
                .collect::<Vec<_>>(),
            vec![Some(401), Some(402)],
            "the retry keeps the recorded order"
        );

        assert_eq!(queue.flush(), Ok(Vec::new()), "nothing is sent twice");
        assert_eq!(queue.sink().frames.len(), 2);
    }

    /// A host-supplied refusal reason reaches the exact `native queue refused:`
    /// warning and is classified as a refused submission. The live client puts
    /// the host text in `Refused`; this test exercises that seam without a
    /// socket.
    #[test]
    fn a_host_refusal_reason_is_forwarded_to_the_warning() {
        let host_reason = "draw #12 (MTLCommandBuffer.status=4): out-of-bounds write";
        let error = NativeQueueError::Refused(format!(
            "the host answered ExecutionFailed for sequence 586: {host_reason}"
        ));

        let warning = refusal_warning(&error);
        assert!(warning.starts_with("native queue refused: "), "{warning}");
        assert!(warning.contains(host_reason), "{warning}");
        assert!(counts_as_refused_submission(&error));

        // A transport fault is not a host reason: it keeps its own text.
        let transport = NativeQueueError::Transport("connection reset".to_string());
        assert!(refusal_detail(&transport).is_none());
        assert!(!counts_as_refused_submission(&transport));
        assert_eq!(
            refusal_warning(&transport),
            "native queue transport: connection reset"
        );
    }

    /// A host refusal is a reply, not a transport failure: the host consumed
    /// the sequence and wrote an answer, so the frame is spent and is never
    /// re-sent. This is Boot #21: a refused pipeline answered `UnknownHandle`
    /// for sequence 3, the frame stayed queued, and the next present re-sent
    /// sequence 3 into a host that already expected 4, which ended the session.
    #[test]
    fn a_host_refused_send_is_consumed_and_never_resent() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(HostStatusSink::default());

        let error = queue
            .submit(&[submission(0, 1, 1)])
            .expect_err("a host refusal is returned to the caller");
        assert!(
            counts_as_refused_submission(&error),
            "the ledger still reports the refusal: {error}"
        );
        assert_eq!(
            error,
            NativeQueueError::Refused("the host answered UnknownHandle for sequence 1".to_string()),
            "the host's reply reaches the caller unchanged"
        );
        assert!(
            refusal_warning(&error).starts_with("native queue refused: "),
            "the live log still names the host reason"
        );
        assert_eq!(queue.sent(), 1, "the host answered the refused frame");
        assert_eq!(queue.pending(), 0, "a refused frame is never retried");
        assert_eq!(queue.highest_sequence(), 1);

        // The render channel keeps running: the next real submission takes the
        // next sequence, with no hole and no resend of the refused one.
        assert_eq!(queue.submit(&[submission(0, 2, 1)]), Ok(ReplyStatus::Ok));
        assert_eq!(
            queue.sink().sequences,
            vec![1, 2],
            "the refused sequence is consumed exactly once"
        );
    }

    /// A hundred refused submissions interleaved with a hundred real ones keep
    /// the ledger dense: every frame is sent exactly once, in order, and the
    /// sequences are 1..=200 with no reuse and no hole.
    #[test]
    fn a_hundred_refusals_interleaved_with_real_submissions_keep_the_ledger_dense() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(HostStatusSink::default());
        let sites_before = telemetry::global().unknown_handle_sites();
        let present_before = telemetry::global()
            .refusal_site_histogram()
            .get(telemetry::refusal_sites::PRESENT)
            .copied()
            .unwrap_or(0);

        for index in 0..100u64 {
            let refused = queue.submit(&[submission(0, index * 2 + 1, 1)]);
            assert!(
                matches!(refused, Err(NativeQueueError::Refused(_))),
                "submission {index} must be refused: {refused:?}"
            );
            assert_eq!(
                queue.submit(&[submission(0, index * 2 + 2, 1)]),
                Ok(ReplyStatus::Ok),
                "the real submission after refusal {index} must be carried"
            );
        }

        assert_eq!(queue.sent(), 200);
        assert_eq!(queue.pending(), 0);
        assert!(queue.is_empty());
        assert_eq!(queue.highest_sequence(), 200);
        assert_eq!(
            queue.sink().sequences,
            (1..=200).collect::<Vec<u32>>(),
            "each frame is sent once, in order, with no reused or skipped sequence"
        );
        let mut distinct = queue.sink().sequences.clone();
        distinct.dedup();
        assert_eq!(distinct.len(), 200, "no sequence is sent twice");

        // Every refusal is named exactly, and the retained detail stays at the
        // fixed cap: a hundred interleaved refusals never grow the snapshot.
        assert_eq!(
            telemetry::global().unknown_handle_sites() - sites_before,
            100,
            "one site per refused submission, no more and no less"
        );
        assert_eq!(
            telemetry::global()
                .refusal_site_histogram()
                .get(telemetry::refusal_sites::PRESENT)
                .copied()
                .unwrap_or(0)
                - present_before,
            100
        );
        assert!(
            telemetry::global().submit_refusal_sites().len() <= telemetry::MAX_SUBMIT_REFUSAL_SITES,
            "the retained detail is bounded"
        );
    }

    /// A retry after a refusal is a new submission with a new sequence: it
    /// reuses nothing and skips nothing.
    #[test]
    fn a_retry_after_a_refusal_takes_the_next_sequence() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(HostStatusSink::default());
        let refused_batch = [submission(0, 21, 1)];

        assert!(matches!(
            queue.submit(&refused_batch),
            Err(NativeQueueError::Refused(_))
        ));
        // The same batch is offered again: it is a new frame with a new
        // sequence, never a resend of the consumed one.
        assert!(matches!(
            queue.submit(&refused_batch),
            Err(NativeQueueError::Refused(_))
        ));
        assert_eq!(queue.sink().sequences, vec![1, 2]);
        assert_eq!(queue.highest_sequence(), 2);
        // Nothing was skipped either: the next accepted frame is 3.
        assert_eq!(queue.submit(&[submission(0, 22, 1)]), Ok(ReplyStatus::Ok));
        assert_eq!(queue.sink().sequences, vec![1, 2, 3]);
    }

    /// A submission whose commands were all refused client-side carries no
    /// frame: it is dropped before the wire and consumes no sequence, so the
    /// next real submission is still sequence 1.
    #[test]
    fn an_all_refused_submission_consumes_no_sequence() {
        let _serial = serialized();
        reset_sequences(1);
        let mut queue = NativeQueue::new(RecordingSink::default());

        for list_id in 0..100u64 {
            let mut dropped = submission(0, 31 + list_id, 1);
            // Every command was refused by the producer before enqueue.
            dropped.commands.clear();
            assert_eq!(
                queue.submit(std::slice::from_ref(&dropped)),
                Ok(ReplyStatus::Ok)
            );
        }
        assert_eq!(queue.sink().frames.len(), 0, "nothing reached the host");
        assert_eq!(queue.highest_sequence(), 0, "no sequence was spent");
        assert_eq!(queue.sent(), 0);

        assert_eq!(queue.submit(&[submission(0, 77, 1)]), Ok(ReplyStatus::Ok));
        assert_eq!(
            decode_submission_v3(&queue.sink().frames[0])
                .expect("canonical v3")
                .sequence,
            1,
            "the first real frame is sequence 1"
        );
    }

    /// A submission the canonical codec refuses locally consumes no sequence,
    /// because the queue commits a sequence only after the whole batch encodes.
    ///
    /// At base the frame below is handed a sequence before `encode_submission_v3`
    /// rejects it, so the next real frame carries the next number and the host's
    /// `expected == got` ledger sees a hole (the C41B Boot #100 sequence
    /// mismatch).
    #[test]
    fn a_submission_refused_at_encode_consumes_no_sequence() {
        let _serial = serialized();
        reset_sequences(41);
        let mut queue = NativeQueue::new(RecordingSink::default());

        // A bound range over the wire's per-resource limit cannot encode.
        let refused = SubmissionV3 {
            sequence: UNASSIGNED_SEQUENCE,
            list: Some(ListIdentity {
                list_id: 501,
                list_generation: 1,
            }),
            commands: vec![CommandV3::Dispatch1d(Dispatch1d {
                pipeline_id: 7,
                threads: 1,
                threads_per_group: 1,
                bindings: vec![BufferBinding {
                    allocation_id: 1,
                    generation: 1,
                    offset: 0,
                    length: MAX_RESOURCE_LEN + 1,
                }],
            })],
        };
        let error = queue
            .submit(std::slice::from_ref(&refused))
            .expect_err("the frame cannot encode");
        assert!(
            matches!(error, NativeQueueError::Encode(_)),
            "expected an encode refusal, got {error:?}"
        );
        assert_eq!(
            queue.highest_sequence(),
            0,
            "the locally refused frame spent no sequence"
        );
        assert_eq!(queue.pending(), 0, "the refused frame is not queued");
        assert!(queue.sink().frames.is_empty(), "nothing reached the host");
        println!(
            "C41B-SEQUENCE-INTEGRITY guest verdict: encode refusal spent no sequence, \
             highest_sequence=0"
        );

        // The next real submission carries the sequence the host still expects,
        // and the placeholder encoded above was rewritten to that real value.
        assert_eq!(queue.submit(&[submission(0, 503, 1)]), Ok(ReplyStatus::Ok));
        assert_eq!(queue.sink().frames.len(), 1, "exactly one frame was sent");
        assert_eq!(
            decode_submission_v3(&queue.sink().frames[0])
                .expect("canonical v3")
                .sequence,
            41,
            "the first real frame carries the sequence the host expects"
        );
        assert_eq!(queue.highest_sequence(), 41);
        println!("C41B-SEQUENCE-INTEGRITY guest verdict: next submission carried sequence=41");

        // A batch with one valid frame and one refused frame is all-or-nothing:
        // neither frame is queued and neither spends a sequence.
        let valid = submission(UNASSIGNED_SEQUENCE, 502, 1);
        let error = queue
            .submit(&[valid, refused])
            .expect_err("the second frame cannot encode");
        assert!(matches!(error, NativeQueueError::Encode(_)));
        assert_eq!(
            queue.highest_sequence(),
            41,
            "the refused batch spent no sequence"
        );
        assert_eq!(queue.pending(), 0, "the refused batch is not queued");
    }

    // ------------------------------------------- lazy first-bind registration

    /// A loopback host that answers authentication and records every kind 2
    /// allocation registration, acknowledging each one like the real host.
    struct RegistrationHost {
        port: u16,
        handle: Option<JoinHandle<()>>,
        seen: Receiver<(u64, u64)>,
    }

    impl RegistrationHost {
        fn spawn() -> Self {
            let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
                .expect("bind loopback");
            let port = listener.local_addr().expect("listener address").port();
            let (sender, seen) = mpsc::channel();
            let handle = std::thread::spawn(move || {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                stream
                    .set_read_timeout(Some(TEST_TIMEOUT))
                    .expect("server read timeout");
                let Some((kind, payload)) = frame_or_eof(&mut stream) else {
                    return;
                };
                assert_eq!(kind, KIND_AUTH, "the first frame must authenticate");
                assert_eq!(payload, SECRET, "the hello must carry the exact secret");
                write_frame(&mut stream, KIND_ACK, &[0]);
                while let Some((kind, payload)) = frame_or_eof(&mut stream) {
                    match kind {
                        // The session registered the share directory's fence
                        // page while connecting.
                        crate::native_metal::client::KIND_FENCE_PAGE => {
                            assert_eq!(payload.len(), 8);
                            write_frame(&mut stream, KIND_ACK, &[0]);
                        }
                        KIND_REGISTER => {
                            assert_eq!(payload.len(), 16, "a kind 2 payload");
                            let id =
                                u64::from_le_bytes(payload[0..8].try_into().expect("eight bytes"));
                            let len =
                                u64::from_le_bytes(payload[8..16].try_into().expect("eight bytes"));
                            sender.send((id, len)).expect("report the registration");
                            write_frame(&mut stream, KIND_ACK, &[0]);
                        }
                        other => panic!("unexpected frame kind {other}"),
                    }
                }
            });
            Self {
                port,
                handle: Some(handle),
                seen,
            }
        }

        fn config(&self) -> LiveConfig {
            LiveConfig::parse(
                Some(&format!("127.0.0.1:{}", self.port)),
                Some(&"5a".repeat(32)),
            )
            .expect("both variables present")
            .expect("well-formed configuration")
        }

        /// One recorded registration, in arrival order.
        fn next(&self) -> (u64, u64) {
            self.seen
                .recv_timeout(TEST_TIMEOUT)
                .expect("the host saw the registration")
        }

        /// Asserts no further registration reaches this session.
        fn assert_quiet(&self) {
            assert!(
                self.seen
                    .recv_timeout(std::time::Duration::from_millis(100))
                    .is_err(),
                "an idempotent bind must issue no registration frame"
            );
        }
    }

    impl Drop for RegistrationHost {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// [`read_frame`] that answers `None` at the end of the session instead of
    /// panicking, so the fixture thread can end when the client is dropped.
    fn frame_or_eof(stream: &mut std::net::TcpStream) -> Option<(u8, Vec<u8>)> {
        let mut envelope = [0u8; ENVELOPE_LEN];
        stream.read_exact(&mut envelope).ok()?;
        let kind = envelope[0];
        let length = usize::try_from(u32::from_le_bytes(envelope[1..].try_into().ok()?)).ok()?;
        let mut payload = vec![0u8; length];
        stream.read_exact(&mut payload).ok()?;
        Some((kind, payload))
    }

    /// A resolver over synthetic guest ranges, `(base, size, allocation id)`.
    struct RangeMapResolver {
        ranges: Mutex<Vec<(u64, u64, u64)>>,
    }

    impl RangeMapResolver {
        fn new(ranges: &[(u64, u64, u64)]) -> Self {
            Self {
                ranges: Mutex::new(ranges.to_vec()),
            }
        }
    }

    impl GuestRangeResolver for RangeMapResolver {
        fn resolve(&self, address: u64, len: u64) -> Result<GuestRange, ResolveError> {
            let ranges = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
            for &(base, size, allocation_id) in ranges.iter() {
                let end = base.saturating_add(size);
                if address >= base && address.saturating_add(len) <= end {
                    let pages = size.div_ceil(crate::native_metal::bindings::PAGE)
                        * crate::native_metal::bindings::PAGE;
                    return Ok(GuestRange {
                        allocation_id,
                        generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
                        byte_offset: 0,
                        size: pages,
                    });
                }
            }
            Err(ResolveError::Unmapped { address, len })
        }

        fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
            Ok(1)
        }

        fn retire(&self, _token: u64) -> Result<(), ResolveError> {
            Ok(())
        }
    }

    // -------------------------------------- touched subranges of a resource

    /// One chunk of a synthetic multi-chunk allocation:
    /// `(guest base, byte length, allocation id, file offset)`.
    #[derive(Clone, Copy)]
    struct Chunk {
        base: u64,
        len: u64,
        allocation_id: u64,
        file_offset: u64,
    }

    /// A resolver over a synthetic multi-chunk allocation.
    ///
    /// A range resolves only when every one of its pages lies in one chunk;
    /// the window is that chunk's page-rounded slice with its exact file
    /// offset. A range that spans two chunks is refused as the two-file span a
    /// real multi-chunk allocation produces, so asking for the whole resource
    /// and asking for the touched subrange see different outcomes, exactly as
    /// on the live page table.
    struct ChunkedResolver {
        chunks: Vec<Chunk>,
        requests: Mutex<Vec<(u64, u64)>>,
    }

    impl ChunkedResolver {
        fn new(chunks: &[Chunk]) -> Self {
            Self {
                chunks: chunks.to_vec(),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<(u64, u64)> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    impl GuestRangeResolver for ChunkedResolver {
        fn resolve(&self, address: u64, len: u64) -> Result<GuestRange, ResolveError> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((address, len));
            let page = crate::native_metal::bindings::PAGE;
            if len == 0 {
                return Err(ResolveError::Invalid("the guest range is empty"));
            }
            let end = address
                .checked_add(len)
                .ok_or(ResolveError::Unmapped { address, len })?;
            for chunk in &self.chunks {
                let chunk_end = chunk.base + chunk.len;
                if address >= chunk.base && end <= chunk_end {
                    let start = (address - chunk.base) & !(page - 1);
                    let stop = (end - chunk.base)
                        .checked_add(page - 1)
                        .ok_or(ResolveError::Unmapped { address, len })?
                        & !(page - 1);
                    return Ok(GuestRange {
                        allocation_id: chunk.allocation_id,
                        generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
                        byte_offset: chunk.file_offset + start,
                        size: stop - start,
                    });
                }
            }
            Err(ResolveError::Unsupported(
                "the range spans two share files; one allocation id names one file",
            ))
        }

        fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
            Ok(1)
        }

        fn retire(&self, _token: u64) -> Result<(), ResolveError> {
            Ok(())
        }
    }

    /// The live startup shape: a 174 MiB allocation whose page table is split
    /// into chunks with gaps between them. The whole resource still refuses,
    /// but every small subrange an operation actually touches resolves with
    /// its exact in-allocation offset — a chunk boundary inside the touched
    /// bytes is still refused, and a subrange that ends exactly on a boundary
    /// resolves.
    #[test]
    fn a_multi_chunk_allocation_resolves_only_its_touched_subrange() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let base = 0x6_0000_0000;
        let page = crate::native_metal::bindings::PAGE;
        let chunk = BIG_ALLOCATION / 4;
        assert!(chunk.is_multiple_of(page), "each chunk is whole pages");
        let chunks: Vec<Chunk> = (0..4)
            .map(|index| Chunk {
                base: base + index * chunk,
                len: chunk,
                allocation_id: index + 1,
                file_offset: 0,
            })
            .collect();
        let files: Vec<(u64, u64)> = (1..=4).map(|id| (id, chunk)).collect();
        let _share = ShareDir::install(&files);
        let host = live_registration_host();
        let resolver: Arc<ChunkedResolver> = Arc::new(ChunkedResolver::new(&chunks));
        bindings::set_resolver_arc(resolver.clone());

        // The whole resource spans four share files: still refused, precisely.
        let whole = resolve_guest_window(&*resolver, base, BIG_ALLOCATION)
            .expect_err("the whole multi-chunk resource cannot be one window");
        assert!(
            matches!(
                &whole,
                BufferRegistrationError::Unresolved {
                    reason: ResolveError::Unsupported(why),
                    ..
                } if why.contains("spans two share files")
            ),
            "unexpected whole-resource refusal: {whole:?}"
        );

        // (i) A small subrange inside chunk 1, exactly the indirect argument
        // records: the wire offset is the in-allocation offset of the first
        // record, and the length is max * stride.
        let (argument_address, argument_len) =
            indirect_argument_region(base + 0x40, BIG_ALLOCATION, 0x1000, 16, 16)
                .expect("the argument records are inside the buffer");
        let windows = register_guest_windows(&[(argument_address, argument_len)])
            .expect("the touched argument subrange resolves");
        assert_eq!(windows[0].range.allocation_id, 1);
        assert_eq!(
            (windows[0].offset, windows[0].length),
            (0x1040, 256),
            "exact in-allocation offset and operation length"
        );
        assert_eq!(host.next(), (1, chunk), "the allocation registers once");

        // (ii) A subrange inside chunk 2 resolves to its own allocation, with
        // the exact offset of the first copied byte.
        let second = base + chunk;
        let (copy_address, copy_len) =
            buffer_region(second + 0x20000, chunk, 0x300, 0x40).expect("inside chunk 2");
        let windows = register_guest_windows(&[(copy_address, copy_len)])
            .expect("the touched copy subrange resolves");
        assert_eq!(windows[0].range.allocation_id, 2);
        assert_eq!(
            (windows[0].offset, windows[0].length),
            (0x20300, 0x40),
            "the second chunk's exact offset"
        );
        assert_eq!(host.next(), (2, chunk), "the next allocation registers");

        // (iii) A subrange that genuinely crosses two chunks is still refused,
        // by the precise two-file reason, and registers nothing.
        let cross_address = second - 0x100;
        let cross_len = 0x200;
        let error = register_guest_windows(&[(cross_address, cross_len)])
            .expect_err("a two-chunk span cannot be one window");
        assert!(
            matches!(
                &error,
                BufferRegistrationError::Unresolved {
                    reason: ResolveError::Unsupported(why),
                    ..
                } if why.contains("spans two share files")
            ),
            "unexpected cross-chunk refusal: {error:?}"
        );
        host.assert_quiet();

        // (iv) A subrange that ends exactly on the chunk boundary resolves.
        let edge_address = second - 0x100;
        let edge_len = 0x100;
        let windows =
            register_guest_windows(&[(edge_address, edge_len)]).expect("a boundary end resolves");
        assert_eq!(windows[0].range.allocation_id, 1);
        assert_eq!(
            (windows[0].offset, windows[0].length),
            (chunk - 0x100, 0x100)
        );
        host.assert_quiet();

        // The resolver was asked for each subrange, never for the whole
        // resource a second time.
        assert_eq!(
            resolver.requests(),
            vec![
                (base, BIG_ALLOCATION),
                (argument_address, argument_len),
                (copy_address, copy_len),
                (cross_address, cross_len),
                (edge_address, edge_len),
            ]
        );

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// Both call sites resolve the subrange they touch, not the resource: the
    /// indirect argument records (and the optional 4-byte count) and both
    /// sides of a buffer copy. Registration stays ascending by allocation id,
    /// the windows stay in call order, and the wire offsets are exact.
    #[test]
    fn indirect_and_copy_resolve_their_touched_subranges() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let base = 0x7_0000_0000;
        let chunk = BIG_ALLOCATION / 4;
        let chunks: Vec<Chunk> = (0..4)
            .map(|index| Chunk {
                base: base + index * chunk,
                len: chunk,
                allocation_id: index + 1,
                file_offset: 0,
            })
            .collect();
        let files: Vec<(u64, u64)> = (1..=4).map(|id| (id, chunk)).collect();
        let _share = ShareDir::install(&files);
        let host = live_registration_host();
        let resolver: Arc<ChunkedResolver> = Arc::new(ChunkedResolver::new(&chunks));
        bindings::set_resolver_arc(resolver.clone());

        // ExecuteIndirect: arguments in chunk 2, count in chunk 3, as a
        // multi-chunk resource with a gap elsewhere would place them.
        let (argument_region, count_region) = (
            indirect_argument_region(base + chunk + 0x40, BIG_ALLOCATION, 0x80, 4, 20)
            .expect("the argument records are inside the buffer"),
            indirect_count_region(base + 2 * chunk, chunk, 0x10)
                .expect("the count is inside its buffer"),
        );
        let windows = register_guest_windows(&[argument_region, count_region])
            .expect("both indirect subranges resolve");
        assert_eq!(
            windows
                .iter()
                .map(|window| (window.range.allocation_id, window.offset, window.length))
                .collect::<Vec<_>>(),
            vec![(2, 0xc0, 80), (3, 0x10, 4)],
            "call order is preserved and each offset is in-allocation"
        );
        // The kind 2 ledger registers every pending id up to the highest one,
        // ascending: chunk 1 is named even though this call touched 2 and 3.
        assert_eq!(host.next(), (1, chunk), "ascending: the pending lower id");
        assert_eq!(host.next(), (2, chunk), "ascending: argument allocation");
        assert_eq!(host.next(), (3, chunk), "ascending: count allocation");
        host.assert_quiet();

        // CopyBufferRegion: source in chunk 4, destination in chunk 1. The
        // windows keep the caller's (source, destination) order, while the
        // registration still ascends.
        let source = base + 3 * chunk + 0x400;
        let destination = base;
        let regions = (
            buffer_region(source, chunk, 0x20, 0x100).expect("the source subrange"),
            buffer_region(destination, chunk, 0x40, 0x100).expect("the destination subrange"),
        );
        let windows =
            register_guest_windows(&[regions.0, regions.1]).expect("both copy subranges resolve");
        assert_eq!(
            windows
                .iter()
                .map(|window| (window.range.allocation_id, window.offset, window.length))
                .collect::<Vec<_>>(),
            vec![(4, 0x420, 0x100), (1, 0x40, 0x100)],
            "source/destination order is preserved"
        );
        assert_eq!(
            host.next(),
            (4, chunk),
            "only the higher id is still pending"
        );
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    // -------------------------------------- named range refusals (heap table)

    /// The Boot #15b range shape: a ~1 MiB vertex buffer at a non-zero offset
    /// in a heap whose share table has nothing is refused by name, never as
    /// an `xmem` miss.
    #[test]
    fn a_heap_range_with_no_share_backing_is_refused_by_name() {
        let _serial = serialized();
        reset_guest_range_refusals();
        crate::resource::clear_created_ranges_for_test();
        crate::resource::note_created_range_for_test(
            0x147a0_0000,
            0x20_0000,
            crate::resource::CreatedRangeOrigin::Heap,
        );
        let resolver = CreatedRangeResolver {
            inner: Arc::new(RangeMapResolver::new(&[])),
        };
        let error = resolver
            .resolve(0x147a2_b0f0, 1_010_960)
            .expect_err("the heap has no share backing");
        assert_eq!(
            error,
            ResolveError::Unsupported("heap has no host-visible backing")
        );
        let shown = error.to_string();
        assert!(
            shown.contains("heap has no host-visible backing"),
            "{shown}"
        );
        assert!(
            !shown.contains("no shared xmem range"),
            "the heap refusal is distinguishable: {shown}"
        );
        let (named, counted, overflow, total) = guest_range_refusal_counts();
        assert_eq!((named, counted, overflow, total), (1, 1, 0, 1));
        crate::resource::clear_created_ranges_for_test();
        reset_guest_range_refusals();
    }

    /// The same shape inside a heap the share table resolves is a normal
    /// binding: the wrapper only renames refusals.
    #[test]
    fn a_one_mib_buffer_inside_a_resolvable_heap_resolves() {
        let _serial = serialized();
        reset_guest_range_refusals();
        crate::resource::clear_created_ranges_for_test();
        let base = 0x147a0_0000;
        let len = 0x20_0000;
        crate::resource::note_created_range_for_test(
            base,
            len,
            crate::resource::CreatedRangeOrigin::Heap,
        );
        let resolver = CreatedRangeResolver {
            inner: Arc::new(RangeMapResolver::new(&[(base, len, 41)])),
        };
        let range = resolver
            .resolve(base + 0x2b0f0, 1_010_960)
            .expect("the heap resolves to its share allocation");
        assert_eq!(range.allocation_id, 41);
        assert_eq!(
            range.generation,
            victory_metal::guest_ipc::REGISTRATION_GENERATION
        );
        assert_eq!(guest_range_refusal_counts().3, 0, "nothing was refused");
        crate::resource::clear_created_ranges_for_test();
    }

    /// Cycle 60: the `unsupported guest binding: title-mapped address has no
    /// host-visible backing` drop. A resource the title created at an address
    /// it mapped through `xmem` *is* share-backed; only the unbounded (4 GiB)
    /// descriptor's claimed end passes it. The full-length resolve fails, and
    /// before the fix the wrapper renamed that failure as if the memory had no
    /// backing at all, dropping the table. The bounds claim now clamps to the
    /// allocation and binds; a title-mapped address with genuinely no share
    /// backing still refuses by its own name.
    #[test]
    fn an_unbounded_descriptor_in_a_shared_title_mapped_resource_binds() {
        use crate::native_metal::bindings::{self, DescriptorEntry, GuestBinding};
        use victory_metal::wire::MAX_RESOURCE_LEN;
        use victory_metal::wire_v3::{DescriptorKind, DescriptorTableEntryV3};

        let _serial = serialized();
        reset_guest_range_refusals();
        crate::resource::clear_created_ranges_for_test();
        let base = 0x44a0_0000;
        let len = 0x4_0000;
        crate::resource::note_created_range_for_test(
            base,
            len,
            crate::resource::CreatedRangeOrigin::AtAddress,
        );
        let resolver = CreatedRangeResolver {
            inner: Arc::new(RangeMapResolver::new(&[(base, len, 53)])),
        };
        // The pre-fix path: the full claim is renamed as unbacked.
        assert_eq!(
            resolver.resolve(base, MAX_RESOURCE_LEN).unwrap_err(),
            ResolveError::Unsupported("title-mapped address has no host-visible backing")
        );
        reset_guest_range_refusals();

        let unbounded = GuestBinding {
            address: base + 0x100,
            len: MAX_RESOURCE_LEN,
        };
        let (table, tokens) = bindings::descriptor_table_typed(
            &resolver,
            0xd00d_0000,
            8,
            8,
            DescriptorKind::Srv,
            &[DescriptorEntry::Buffer(unbounded)],
        )
        .expect("a share-backed title-mapped resource binds its remaining bytes")
        .into_parts();
        let DescriptorTableEntryV3::Buffer(binding) = table.bindings[0] else {
            panic!("a buffer entry");
        };
        assert_eq!(binding.allocation_id, 53);
        assert_eq!(binding.offset, 0x100);
        assert_eq!(binding.length, len - 0x100, "the allocation's remaining bytes");
        bindings::retire_all(&resolver, &tokens);
        assert_eq!(guest_range_refusal_counts().3, 0, "nothing was refused");

        // Genuinely unbacked title-mapped memory keeps its named refusal.
        let unbacked = CreatedRangeResolver {
            inner: Arc::new(RangeMapResolver::new(&[])),
        };
        assert_eq!(
            bindings::descriptor_table_typed(
                &unbacked,
                0xd00d_0000,
                8,
                8,
                DescriptorKind::Srv,
                &[DescriptorEntry::Buffer(unbounded)],
            )
            .unwrap_err(),
            ResolveError::Unsupported("title-mapped address has no host-visible backing")
        );
        crate::resource::clear_created_ranges_for_test();
        reset_guest_range_refusals();
    }

    /// A range no table here covers keeps the share resolver's own name.
    #[test]
    fn a_range_outside_every_created_table_keeps_the_share_table_name() {
        let _serial = serialized();
        reset_guest_range_refusals();
        crate::resource::clear_created_ranges_for_test();
        let resolver = CreatedRangeResolver {
            inner: Arc::new(RangeMapResolver::new(&[])),
        };
        let error = resolver
            .resolve(0x10_0000, 4096)
            .expect_err("no range covers it");
        assert!(matches!(error, ResolveError::Unmapped { .. }));
        assert!(error.to_string().contains("no shared xmem range"));
        assert_eq!(
            crate::resource::guest_range_branch(0x10_0000, 4096),
            crate::resource::RangeRefusalBranch::ShareTable
        );
        let (named, counted, overflow, total) = guest_range_refusal_counts();
        assert_eq!((named, counted, overflow, total), (1, 1, 0, 1));
        reset_guest_range_refusals();
    }

    /// A resolved heap whose kind-2 registration lands below the ledger's
    /// watermark is its own counted class, never worked around.
    #[test]
    fn a_heap_registration_below_the_watermark_is_counted_by_class() {
        heap_registration_refusals::reset();
        let cases = [
            (
                BufferRegistrationError::Decreasing {
                    allocation_id: 3,
                    last_registered: 9,
                },
                heap_registration_refusals::BELOW_KIND2_WATERMARK,
                "below-kind2-watermark",
            ),
            (
                BufferRegistrationError::MissingShareBacking {
                    allocation_id: 4,
                    path: "/nonexistent/0000000000000004.bin".to_owned(),
                },
                heap_registration_refusals::NO_SHARE_BACKING,
                "no-share-backing",
            ),
            (
                BufferRegistrationError::EmptyShareBacking {
                    allocation_id: 5,
                    path: "/nonexistent/0000000000000005.bin".to_owned(),
                },
                heap_registration_refusals::NO_SHARE_BACKING,
                "no-share-backing",
            ),
            (
                BufferRegistrationError::NoResolver,
                heap_registration_refusals::OTHER,
                "other",
            ),
        ];
        for (error, expected, name) in cases {
            let class = heap_registration_refusals::class(&error);
            assert_eq!(class, expected, "{error:?}");
            assert_eq!(heap_registration_refusals::NAMES[class], name);
            heap_registration_refusals::note(class);
        }
        let counts = heap_registration_refusals::counts();
        assert_eq!(
            counts[heap_registration_refusals::BELOW_KIND2_WATERMARK], 1,
            "one below-watermark refusal"
        );
        assert_eq!(
            counts[heap_registration_refusals::NO_SHARE_BACKING], 2,
            "two missing/empty backing refusals"
        );
        assert_eq!(counts[heap_registration_refusals::OTHER], 1);
        heap_registration_refusals::reset();
        assert_eq!(
            heap_registration_refusals::counts(),
            [0; heap_registration_refusals::NAMES.len()]
        );
    }

    /// The created-range resolver's refusals are counted by class: a
    /// fragmented share allocation, committed title memory, a heap this
    /// backend created and a plain xmem miss are different fixes.
    #[test]
    fn created_range_refusals_are_counted_by_class() {
        /// A resolver that refuses every range with one fixed error.
        struct Refusing(ResolveError);

        impl GuestRangeResolver for Refusing {
            fn resolve(&self, _: u64, _: u64) -> Result<GuestRange, ResolveError> {
                Err(self.0.clone())
            }

            fn retain(&self, _: &GuestRange) -> Result<u64, ResolveError> {
                Ok(1)
            }

            fn retire(&self, _: u64) -> Result<(), ResolveError> {
                Ok(())
            }
        }

        let _serial = serialized();
        reset_guest_range_refusals();
        created_range_refusals::reset();
        crate::resource::clear_created_ranges_for_test();

        // The share provider's own spellings: a page-index gap inside one
        // file is `Invalid`, committed title memory is `Unsupported`, and a
        // page with no share file is the longer fragmented spelling.
        let fragmented = CreatedRangeResolver {
            inner: Arc::new(Refusing(ResolveError::Invalid(
                "the range is not one contiguous shared allocation: its pages are not \
                 consecutive in the section",
            ))),
        };
        for _ in 0..2 {
            fragmented
                .resolve(0x10_0000, 4096)
                .expect_err("the fragmented range is refused");
        }
        let foreign_page = CreatedRangeResolver {
            inner: Arc::new(Refusing(ResolveError::Unsupported(
                "the range is not one contiguous shared allocation: a page belongs to a \
                 section with no share file",
            ))),
        };
        foreign_page
            .resolve(0x18_0000, 4096)
            .expect_err("the unshared page is refused");
        let committed = CreatedRangeResolver {
            inner: Arc::new(Refusing(ResolveError::Unsupported(
                "the range is committed title memory with no host-visible share backing",
            ))),
        };
        committed
            .resolve(0x20_0000, 4096)
            .expect_err("the committed range is refused");

        // A range inside a heap this backend created keeps its own name.
        crate::resource::note_created_range_for_test(
            0x30_0000,
            0x1_0000,
            crate::resource::CreatedRangeOrigin::Heap,
        );
        let heap = CreatedRangeResolver {
            inner: Arc::new(Refusing(ResolveError::Unmapped {
                address: 0x30_1000,
                len: 16,
            })),
        };
        heap.resolve(0x30_1000, 16)
            .expect_err("the heap range is refused");

        // A range no table knows is the share table's own miss.
        let unbacked = CreatedRangeResolver {
            inner: Arc::new(RangeMapResolver::new(&[])),
        };
        unbacked
            .resolve(0x40_0000, 4096)
            .expect_err("the unbacked range is refused");

        let pairs = created_range_refusal_pairs();
        assert!(
            pairs.contains(&("fragmented-xmem", 2)),
            "fragmented: {pairs:?}"
        );
        assert!(
            pairs.contains(&("fragmented-foreign-page", 1)),
            "unshared page: {pairs:?}"
        );
        assert!(
            pairs.contains(&("backend-committed", 1)),
            "committed: {pairs:?}"
        );
        assert!(pairs.contains(&("heap-table", 1)), "heap: {pairs:?}");
        assert!(pairs.contains(&("xmem-unbacked", 1)), "unbacked: {pairs:?}");

        crate::resource::clear_created_ranges_for_test();
        created_range_refusals::reset();
        reset_guest_range_refusals();
    }

    /// A registration probe resolves only the page that contains the buffer's
    /// first byte and never counts a refusal: a whole-resource gap elsewhere
    /// is not a refusal of the allocation a kind 2 registration names. A real
    /// binding that crosses the gap is still counted, once, when it resolves.
    #[test]
    fn a_registration_probe_counts_no_refusal() {
        /// A resolver whose one-byte probe succeeds but whose multi-page
        /// range has a page-index gap.
        struct Probed;

        impl GuestRangeResolver for Probed {
            fn resolve(&self, _: u64, len: u64) -> Result<GuestRange, ResolveError> {
                if len == 1 {
                    Ok(GuestRange {
                        allocation_id: 1,
                        generation: 1,
                        byte_offset: 0,
                        size: crate::native_metal::bindings::PAGE,
                    })
                } else {
                    Err(ResolveError::Invalid(
                        "the range is not one contiguous shared allocation: its pages are not \
                         consecutive in the section",
                    ))
                }
            }

            fn retain(&self, _: &GuestRange) -> Result<u64, ResolveError> {
                Ok(1)
            }

            fn retire(&self, _: u64) -> Result<(), ResolveError> {
                Ok(())
            }
        }

        let _serial = serialized();
        reset_guest_range_refusals();
        created_range_refusals::reset();
        crate::resource::clear_created_ranges_for_test();
        let wrapped = CreatedRangeResolver {
            inner: Arc::new(Probed),
        };

        let range = wrapped
            .resolve_prefix(0x10_0000)
            .expect("the first page resolves");
        assert_eq!(range.allocation_id, 1);
        assert_eq!(
            created_range_refusals::counts(),
            [0; created_range_refusals::NAMES.len()],
            "a registration probe is not a binding refusal"
        );

        // The whole range is a real binding and is counted when it refuses.
        wrapped
            .resolve(0x10_0000, 2 * crate::native_metal::bindings::PAGE)
            .expect_err("the whole range crosses the gap");
        assert_eq!(
            created_range_refusals::counts()[created_range_refusals::FRAGMENTED_XMEM],
            1,
            "a real binding that crosses a gap is counted once"
        );

        created_range_refusals::reset();
        reset_guest_range_refusals();
    }

    /// The census names each distinct range once and counts repeats: a range
    /// refused for every draw cannot produce a line per draw, and the number
    /// of named ranges is bounded.
    #[test]
    fn range_refusals_name_each_distinct_range_once_and_are_bounded() {
        let _serial = serialized();
        reset_guest_range_refusals();
        let branch = crate::resource::RangeRefusalBranch::ShareTable;
        for index in 0..100u64 {
            note_refused_guest_range(
                0x2000_0000 + index * 0x1000,
                0x1000,
                branch,
                "no shared xmem range",
            );
        }
        for _ in 0..50 {
            note_refused_guest_range(0x2000_0000, 0x1000, branch, "no shared xmem range");
        }
        let (named, counted, overflow, total) = guest_range_refusal_counts();
        assert_eq!(
            named, MAX_NAMED_RANGE_REFUSALS,
            "the distinct names are capped"
        );
        assert_eq!(overflow, 36, "the rest are counted, not named");
        assert_eq!(counted, 64 + 50, "repeats only move the count");
        assert_eq!(total, 150);
        reset_guest_range_refusals();
    }

    /// The overlap census counts a refused range a live binding covers, once,
    /// and stays zero for a live binding outside every refused range. Boot #50
    /// reads `refused_ranges_referenced_by_live_binding` from the same line as
    /// the refusal classes.
    #[test]
    fn a_live_binding_over_a_refused_range_is_counted_once_and_only_then() {
        let _serial = serialized();
        reset_guest_range_refusals();
        reset_live_binding_refusals();
        let branch = crate::resource::RangeRefusalBranch::ShareTable;

        note_refused_guest_range(
            0x5000_0000,
            0x20_0000,
            branch,
            "the range is not one contiguous shared allocation",
        );
        assert_eq!(
            live_binding_refusal_counts(),
            (0, 0),
            "a refused range alone is not referenced by a binding"
        );

        // A live binding inside the refused range counts it, once.
        note_live_binding_range(0x5000_0100, 0x100);
        assert_eq!(live_binding_refusal_counts(), (1, 0x20_0000));
        note_live_binding_range(0x5000_0100, 0x100);
        assert_eq!(
            live_binding_refusal_counts(),
            (1, 0x20_0000),
            "the same live binding must not count a second time"
        );

        // A live binding outside every refused range moves nothing.
        note_live_binding_range(0x6000_0000, 0x100);
        assert_eq!(live_binding_refusal_counts(), (1, 0x20_0000));

        // The other order: a live binding first, then a refused range it
        // covers, also counts once.
        note_live_binding_range(0x7000_0000, 0x1000);
        note_refused_guest_range(0x7000_0100, 0x400, branch, "no shared xmem range");
        assert_eq!(
            live_binding_refusal_counts(),
            (2, 0x20_0000 + 0x400),
            "the refused bytes are the refused range's own length"
        );

        // A second refused range no live binding covers is not counted.
        note_refused_guest_range(0x8000_0000, 0x800, branch, "no shared xmem range");
        assert_eq!(live_binding_refusal_counts(), (2, 0x20_0000 + 0x400));

        // The published census line carries the counter under its fixed name.
        let pairs = created_range_refusal_pairs();
        assert!(
            pairs.contains(&("refused_ranges_referenced_by_live_binding", 2)),
            "published: {pairs:?}"
        );
        assert!(
            pairs.contains(&(
                "refused_ranges_referenced_by_live_binding_bytes",
                0x20_0000 + 0x400
            )),
            "published bytes: {pairs:?}"
        );

        reset_live_binding_refusals();
        reset_guest_range_refusals();
    }

    /// The unshared-section spelling of the share resolver's refusal is its own
    /// class, not the multi-slice one: the two need different fixes.
    #[test]
    fn an_unshared_page_refusal_is_its_own_class() {
        struct Refusing(ResolveError);
        impl GuestRangeResolver for Refusing {
            fn resolve(&self, _: u64, _: u64) -> Result<GuestRange, ResolveError> {
                Err(self.0.clone())
            }
            fn retain(&self, _: &GuestRange) -> Result<u64, ResolveError> {
                Ok(1)
            }
            fn retire(&self, _: u64) -> Result<(), ResolveError> {
                Ok(())
            }
        }
        let _serial = serialized();
        reset_guest_range_refusals();
        reset_live_binding_refusals();
        created_range_refusals::reset();
        crate::resource::clear_created_ranges_for_test();

        let foreign = CreatedRangeResolver {
            inner: Arc::new(Refusing(ResolveError::Unsupported(
                "the range is not one contiguous shared allocation: a page belongs to a \
                 section with no share file",
            ))),
        };
        foreign
            .resolve(0x10_0000, 4096)
            .expect_err("the foreign page is refused");
        let pairs = created_range_refusal_pairs();
        assert!(
            pairs.contains(&("fragmented-foreign-page", 1)),
            "the foreign page has its own class: {pairs:?}"
        );
        assert!(
            !pairs.iter().any(|(name, _)| *name == "fragmented-xmem"),
            "it must not be counted as the multi-slice class: {pairs:?}"
        );

        crate::resource::clear_created_ranges_for_test();
        created_range_refusals::reset();
        reset_live_binding_refusals();
        reset_guest_range_refusals();
    }

    /// A session-private share directory with one sparse file per allocation.
    struct ShareDir {
        directory: tempfile::TempDir,
        previous: Option<std::ffi::OsString>,
    }

    impl ShareDir {
        fn install(files: &[(u64, u64)]) -> Self {
            let directory = tempfile::tempdir().expect("a share directory");
            for &(id, len) in files {
                create_share_file(directory.path(), id, len);
            }
            let previous = std::env::var_os(crate::native_metal::fence_page_guest::SHARE_DIR_ENV);
            // SAFETY: the serialized lock keeps every other test in this
            // module out of the process environment.
            unsafe {
                std::env::set_var(
                    crate::native_metal::fence_page_guest::SHARE_DIR_ENV,
                    directory.path(),
                );
            }
            Self {
                directory,
                previous,
            }
        }

        fn path(&self) -> &std::path::Path {
            self.directory.path()
        }
    }

    impl Drop for ShareDir {
        fn drop(&mut self) {
            // SAFETY: as in `install`.
            unsafe {
                match self.previous.take() {
                    Some(value) => std::env::set_var(
                        crate::native_metal::fence_page_guest::SHARE_DIR_ENV,
                        value,
                    ),
                    None => {
                        std::env::remove_var(crate::native_metal::fence_page_guest::SHARE_DIR_ENV)
                    }
                }
            }
        }
    }

    fn create_share_file(directory: &std::path::Path, id: u64, len: u64) {
        let path = directory.join(format!("{id:016x}.bin"));
        std::fs::File::create(&path)
            .and_then(|file| file.set_len(len))
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    }

    const BIG_ALLOCATION: u64 = 182_452_224;

    /// Connects the process-global queue to a fresh registration host.
    fn live_registration_host() -> RegistrationHost {
        native_queue_reset();
        let host = RegistrationHost::spawn();
        let config = host.config();
        assert_eq!(ensure_live(|| Some(Ok(config))), Ok(true));
        assert!(native_queue_is_live());
        host
    }

    /// A buffer created before the resolver existed registers on its first
    /// bind: creation-time failure is not final, and the bind registers the
    /// allocation once, from the file the resolver names.
    #[test]
    fn a_buffer_created_before_the_resolver_registers_on_its_first_bind() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let address = 0x1_0000_0000;
        let _share = ShareDir::install(&[(1, 352)]);
        let host = live_registration_host();

        // Creation ran before the HLE installed the resolver: the buffer's
        // allocation could not be named, so nothing was registered.
        assert_eq!(
            register_guest_buffer(address, 352),
            Err(BufferRegistrationError::NoResolver)
        );
        host.assert_quiet();

        // The resolver appears; the first bind is the safety net.
        bindings::set_resolver(RangeMapResolver::new(&[(address, 352, 1)]));
        let range = register_guest_buffer(address, 352).expect("the first bind registers");
        assert_eq!(range.allocation_id, 1);
        assert_eq!(range.generation, 1);
        assert_eq!(host.next(), (1, 352), "the whole share file length");

        // Idempotent: a second bind of the same buffer sends no frame.
        assert_eq!(
            register_guest_buffer(address, 352)
                .expect("the second bind is a no-op")
                .allocation_id,
            1
        );
        host.assert_quiet();
        assert!(session_allocation_registered(1));

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// The 182 MB startup heap allocation registers exactly like a small one:
    /// one kind 2 frame with the whole file length, then none, with no size cap.
    #[test]
    fn a_182_mib_allocation_registers_in_one_frame_and_idempotently() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let address = 0x2_0000_0000;
        let _share = ShareDir::install(&[(1, BIG_ALLOCATION)]);
        let host = live_registration_host();
        bindings::set_resolver(RangeMapResolver::new(&[(address, BIG_ALLOCATION, 1)]));

        let range = register_guest_buffer(address, BIG_ALLOCATION).expect("a large allocation");
        assert_eq!(range.allocation_id, 1);
        assert_eq!(range.size, BIG_ALLOCATION, "no small-buffer cap");
        assert_eq!(host.next(), (1, BIG_ALLOCATION));

        assert_eq!(
            register_guest_buffer(address, BIG_ALLOCATION)
                .expect("the repeat is a no-op")
                .allocation_id,
            1
        );
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// The six startup buffers created before the resolver register on their
    /// first bind, ascending by allocation id with their real share lengths;
    /// the second bind of the whole set issues no frame.
    #[test]
    fn six_pre_resolver_buffers_register_ascending_on_one_bind() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let base = 0x3_0000_0000;
        let stride = 0x1000_0000;
        let sizes = [BIG_ALLOCATION, 19_680, 19_680, 19_680, 19_680, 352];
        let files: Vec<(u64, u64)> = sizes
            .iter()
            .enumerate()
            .map(|(index, size)| (index as u64 + 1, *size))
            .collect();
        let _share = ShareDir::install(&files);
        let host = live_registration_host();
        let ranges: Vec<(u64, u64, u64)> = sizes
            .iter()
            .enumerate()
            .map(|(index, size)| (base + index as u64 * stride, *size, index as u64 + 1))
            .collect();
        bindings::set_resolver(RangeMapResolver::new(&ranges));
        let bindings_named: Vec<(u64, u64)> = ranges
            .iter()
            .map(|(address, size, _)| (*address, *size))
            .collect();

        // The title's first bind names all six, in its own order.
        let resolved = register_guest_buffers(&bindings_named).expect("six buffers register");
        assert_eq!(
            resolved
                .iter()
                .map(|range| range.allocation_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5, 6],
            "the caller's order is preserved"
        );
        for &(id, len) in &files {
            assert_eq!(host.next(), (id, len), "ascending, exact file length");
        }
        host.assert_quiet();
        for (id, _) in &files {
            assert!(session_allocation_registered(*id));
        }

        // The same set again: every id is known, so nothing goes on the wire.
        register_guest_buffers(&bindings_named).expect("the repeat is a no-op");
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// A share file that appears after an earlier bind is discovered on the
    /// next bind and registered ascending, once, without re-registering the
    /// ids the host already accepted.
    #[test]
    fn an_allocation_appearing_after_bind_time_registers_once_ascending() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let first = 0x4_0000_0000;
        let third = 0x4_1000_0000;
        let fifth = 0x4_2000_0000;
        let share = ShareDir::install(&[(1, 4096)]);
        let host = live_registration_host();
        bindings::set_resolver(RangeMapResolver::new(&[
            (first, 4096, 1),
            (third, 4096, 3),
            (fifth, 4096, 5),
        ]));

        register_guest_buffer(first, 4096).expect("the first bind registers id 1");
        assert_eq!(host.next(), (1, 4096));

        // The launcher materialises two later allocations after that bind.
        create_share_file(share.path(), 3, 8192);
        create_share_file(share.path(), 5, 8192);

        register_guest_buffer(fifth, 4096).expect("the later bind sweeps up");
        assert_eq!(host.next(), (3, 8192), "the lower pending id goes first");
        assert_eq!(host.next(), (5, 8192), "then the requested id");
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// A missing share backing, a missing resolver and an unresolvable range
    /// are named refusals; none registers an id or sends a frame.
    #[test]
    fn missing_backing_and_unresolved_ranges_are_named_refusals() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let address = 0x5_0000_0000;
        // A share directory with a different allocation only.
        let share = ShareDir::install(&[(1, 4096)]);
        let host = live_registration_host();

        assert_eq!(
            register_guest_buffer(address, 4096),
            Err(BufferRegistrationError::NoResolver)
        );

        bindings::set_resolver(RangeMapResolver::new(&[(address, 4096, 9)]));
        let error = register_guest_buffer(address, 4096).expect_err("no share file for id 9");
        assert!(
            matches!(
                &error,
                BufferRegistrationError::MissingShareBacking {
                    allocation_id: 9,
                    ..
                }
            ),
            "unexpected error {error:?}"
        );
        host.assert_quiet();
        assert!(!session_allocation_registered(9));

        // An address the resolver does not map.
        let error =
            register_guest_buffer(address + 0x10_0000, 4096).expect_err("an unmapped guest range");
        assert!(
            matches!(&error, BufferRegistrationError::Unresolved { .. }),
            "unexpected error {error:?}"
        );
        host.assert_quiet();

        // An empty file cannot name a length either.
        create_share_file(share.path(), 9, 0);
        let error = register_guest_buffer(address, 4096).expect_err("an empty share file");
        assert!(
            matches!(
                &error,
                BufferRegistrationError::EmptyShareBacking {
                    allocation_id: 9,
                    ..
                }
            ),
            "unexpected error {error:?}"
        );
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// A copy registers both its source and destination, ascending even when
    /// the source allocation id is the higher one, and the second copy of the
    /// same buffers sends nothing.
    #[test]
    fn a_copy_path_registers_its_source_and_destination() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let source = 0x6_0000_0000;
        let destination = 0x6_1000_0000;
        let _share = ShareDir::install(&[(2, 4096), (3, 8192)]);
        let host = live_registration_host();
        // The source names the higher id: registration must still ascend.
        bindings::set_resolver(RangeMapResolver::new(&[
            (source, 4096, 3),
            (destination, 4096, 2),
        ]));

        let (from, to) = register_copy_buffers((source, 4096), (destination, 4096))
            .expect("both copy buffers register");
        assert_eq!(from.allocation_id, 3, "the source keeps its own identity");
        assert_eq!(
            to.allocation_id, 2,
            "the destination keeps its own identity"
        );
        assert_eq!(host.next(), (2, 4096), "the lower id is registered first");
        assert_eq!(host.next(), (3, 8192), "then the source's id");
        host.assert_quiet();

        register_copy_buffers((source, 4096), (destination, 4096))
            .expect("the second copy is a no-op");
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// A copy that names an id below the host's ledger is refused locally with
    /// a named error: the host never sees a decreasing kind 2 id (it closes the
    /// session on one).
    #[test]
    fn a_decreasing_registration_is_refused_before_the_wire() {
        let _serial = serialized();
        let _ = bindings::clear_resolver();
        let high = 0x7_0000_0000;
        let low = 0x7_1000_0000;
        // Only the higher id exists at first: the initial bind cannot see a
        // lower file at all.
        let share = ShareDir::install(&[(7, 8192)]);
        let host = live_registration_host();
        bindings::set_resolver(RangeMapResolver::new(&[(high, 4096, 7), (low, 4096, 5)]));

        register_guest_buffer(high, 4096).expect("the higher id registers");
        assert_eq!(host.next(), (7, 8192));

        // An older allocation's file appears after the ledger passed its id.
        create_share_file(share.path(), 5, 4096);
        let error = register_guest_buffer(low, 4096).expect_err("a lower id cannot register");
        assert!(
            matches!(
                &error,
                BufferRegistrationError::Decreasing {
                    allocation_id: 5,
                    last_registered: 7
                }
            ),
            "unexpected error {error:?}"
        );
        host.assert_quiet();

        let _ = bindings::clear_resolver();
        native_queue_reset();
    }

    /// A sink that keeps the frame *and* the plan section that rode with it.
    #[derive(Debug, Default)]
    struct PlanRecordingSink {
        frames: Vec<(Vec<u8>, Option<Vec<u8>>)>,
    }

    impl V3Sink for PlanRecordingSink {
        fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
            self.frames.push((bytes.to_vec(), None));
            Ok(ReplyStatus::Ok)
        }

        fn send_with_plan(
            &mut self,
            bytes: &[u8],
            plan: Option<&[u8]>,
        ) -> Result<ReplyStatus, NativeQueueError> {
            self.frames.push((bytes.to_vec(), plan.map(<[u8]>::to_vec)));
            Ok(ReplyStatus::Ok)
        }
    }

    /// A producer with one compute dispatch and the root arguments it recorded.
    fn compute_producer(
        list_id: u64,
        record: impl FnOnce(&mut producer::MetalProducer),
    ) -> (SubmissionV3, Vec<bindings::RootArgument>) {
        let mut producer = producer::MetalProducer::new(list_id, 1).expect("a list generation");
        record(&mut producer);
        producer
            .set_compute_pipeline(0x700)
            .expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([64, 1, 1])
            .expect("threadgroup size");
        producer.dispatch(1, 1, 1).expect("dispatch");
        let submission = producer.flush().expect("flush");
        let plan = producer.root_arguments().to_vec();
        (submission, plan)
    }

    /// The list's recorded plan reaches the sink beside the unchanged frame, and
    /// the frame still decodes as the canonical v3 submission it always was.
    #[test]
    fn a_submission_carries_its_root_argument_plan_to_the_sink() {
        let (submission, plan) = compute_producer(401, |producer| {
            producer
                .set_compute_root_constants_at(0, 0, &[7], 0)
                .expect("root constants");
            producer
                .set_compute_root_buffer_view_at(
                    victory_metal::wire_v3::RootBufferView {
                        slot: 0,
                        allocation_id: 0x9000,
                        generation: 1,
                        offset: 0,
                        length: 16,
                    },
                    victory_shader::emit::ROOT_CBV_SPACE as u16,
                )
                .expect("root view");
        });
        assert_eq!(plan.len(), 2);

        let mut queue = NativeQueue::new(PlanRecordingSink::default());
        let mut frame = submission;
        producer::ensure_sequence(&mut frame).expect("sequence");
        queue
            .submit_with_root_arguments(std::slice::from_ref(&frame), &[plan.as_slice()])
            .expect("the batch carries");

        let sink = queue.sink();
        assert_eq!(sink.frames.len(), 1);
        let (bytes, carried) = &sink.frames[0];
        assert_eq!(
            decode_submission_v3(bytes).expect("the frame is still a v3 submission"),
            frame,
            "the plan never enters the frame"
        );
        let carried = carried.as_ref().expect("the plan rode with the frame");
        assert_eq!(
            bindings::decode_root_arguments(carried).expect("the plan decodes"),
            plan,
            "the sink sees the plan the list recorded"
        );
    }

    /// A plan at the entry cap is carried unchanged, and an empty plan is
    /// carried as the versioned header alone (the host decodes it as present
    /// with no entries) instead of being dropped.
    #[test]
    fn a_capped_plan_and_an_empty_plan_are_both_carried() {
        let (recorded, plan) = compute_producer(402, |producer| {
            for slot in 0..bindings::MAX_ROOT_ARGUMENTS as u16 {
                producer
                    .set_compute_root_constants_at(u32::from(slot), 0, &[1], 0)
                    .expect("root constants at the cap");
            }
        });
        assert_eq!(plan.len(), bindings::MAX_ROOT_ARGUMENTS);

        let mut queue = NativeQueue::new(PlanRecordingSink::default());
        let mut frame = recorded;
        producer::ensure_sequence(&mut frame).expect("sequence");
        queue
            .submit_with_root_arguments(std::slice::from_ref(&frame), &[plan.as_slice()])
            .expect("a plan at the cap carries");
        let carried = queue.sink().frames[0]
            .1
            .as_ref()
            .expect("the capped plan rode with the frame");
        // The documented version 2 shape: a 7-byte header and 15-byte records.
        assert_eq!(
            carried.len(),
            7 + 15 * bindings::MAX_ROOT_ARGUMENTS,
            "the capped plan is the documented record layout"
        );
        assert_eq!(
            bindings::decode_root_arguments(carried)
                .expect("the capped plan decodes")
                .len(),
            bindings::MAX_ROOT_ARGUMENTS
        );

        // Every submission carries a plan section. An empty plan is the
        // versioned header alone, which the host decodes as "present, no
        // entries"; the submission frame itself is unchanged.
        let unplanned = submission(7, 402, 1);
        queue
            .submit_with_root_arguments(std::slice::from_ref(&unplanned), &[&[]])
            .expect("an empty plan is still a plan section");
        let (bytes, carried) = &queue.sink().frames[1];
        let carried = carried.as_ref().expect("the empty plan section is carried");
        assert_eq!(
            carried.len(),
            7,
            "an empty plan is the seven-byte versioned header"
        );
        assert!(
            bindings::decode_root_arguments(carried)
                .expect("an empty plan decodes")
                .is_empty()
        );
        assert_eq!(
            decode_submission_v3(bytes).expect("the frame decodes"),
            unplanned
        );
    }

    /// A sink that predates the plan (the trait's default) still receives the
    /// frame: the plan is dropped, never the submission, and the host's legacy
    /// lookup stays in charge.
    #[test]
    fn a_sink_without_plan_support_still_carries_the_frame() {
        let mut queue = NativeQueue::new(RecordingSink::default());
        let submission = submission(8, 403, 1);
        let plan = vec![bindings::RootArgument::root_view(
            0,
            victory_shader::emit::ROOT_CBV_SPACE as u16,
            16,
        )];
        queue
            .submit_with_root_arguments(std::slice::from_ref(&submission), &[plan.as_slice()])
            .expect("the frame carries");
        assert_eq!(queue.sink().frames.len(), 1);
        assert_eq!(
            decode_submission_v3(&queue.sink().frames[0]).expect("canonical v3"),
            submission
        );
    }

    /// A plan the encoder refuses fails the whole batch before anything is
    /// queued: no partial prefix, no consumed sequence.
    #[test]
    fn a_refused_plan_queues_nothing() {
        let mut queue = NativeQueue::new(RecordingSink::default());
        let submission = submission(9, 404, 1);
        // A sampler table outside the sampler space is not a plan this backend
        // can have translated.
        let plan = vec![bindings::RootArgument::descriptor_table(
            0,
            1,
            0,
            bindings::RootArgumentKind::SamplerTable,
            4,
        )];
        let error = queue
            .submit_with_root_arguments(std::slice::from_ref(&submission), &[plan.as_slice()])
            .expect_err("the plan is refused");
        assert!(
            matches!(&error, NativeQueueError::Plan(why) if why.contains("sampler")),
            "unexpected error {error:?}"
        );
        assert_eq!(queue.pending(), 0, "a refused plan leaves no frame queued");
        assert!(queue.sink().frames.is_empty(), "nothing reached the sink");
    }

    #[test]
    fn c92_wait32_holds_native_segment_until_bottom_of_pipe_write_completes() {
        let _serial = serialized();
        native_queue_reset();
        reset_sequences(1);

        let path = test_page("c92-wait32");
        let (ready, ready_rx) = mpsc::channel();
        let (sent_tx, sent_rx) = mpsc::channel::<u32>();
        let (endpoint, handle) = page_host(ready, move |stream| {
            // Serve up to 2 Wire v3 submissions cleanly with ReplyStatus::Ok.
            for _ in 0..2 {
                let (kind, payload) = read_frame(stream);
                assert_eq!(kind, KIND_SUBMISSION_V3);
                let seq = u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]);
                sent_tx.send(seq).expect("report sequence");
                let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                    sequence: seq,
                    status: ReplyStatus::Ok,
                })
                .expect("encode reply");
                write_frame(stream, KIND_SUBMISSION_V3, &reply);
            }
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("connected client with fence page");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");

        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("host mapping");

        let mut gate_word = 0u32;
        let gate_addr = (&mut gate_word as *mut u32) as u64;

        // Queue A executes segment 1 (present + bottom-of-pipe write gate_word = 42).
        let mut list_a = MetalList::new(0xC92_A1).expect("list A");
        list_a.producer_mut().present(1, 0).expect("present A");
        assert!(list_a.defer_write(gate_addr, crate::queue::Written::Value(42), 4));
        list_a.close().expect("close A");
        enqueue_native_segments(0x100, list_a.take_segments());

        let seq_a = sent_rx.recv_timeout(TEST_TIMEOUT).expect("queue A submitted");
        assert_eq!(seq_a, 1);
        assert_eq!(gate_word, 0, "bottom-of-pipe write waits for host completion");

        // Queue B waits on gate_word == 42 before running segment 2, and signals fence = 9 afterwards.
        let mut list_b = MetalList::new(0xC92_B1).expect("list B");
        assert!(!list_b
            .defer_wait(crate::hold::ValueWait {
                address: gate_addr,
                bytes: 4,
                comparison: 3, // EQUAL
                reference: 42,
                mask: u64::MAX,
            })
            .expect("wait at head of list B"));
        list_b.producer_mut().present(2, 0).expect("present B");
        list_b.close().expect("close B");

        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence,
            ),
            S_OK,
        );

        enqueue_native_segments(0x200, list_b.take_segments());
        signal_native_on_queue(0x200, fence, 9);

        // Queue B's segment must still be held in NATIVE_HELD and NOT sent to host yet.
        assert!(!native_held_is_empty(), "queue B is held behind Wait32");
        assert!(
            sent_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "queue B submitted before Wait32 was written"
        );
        assert_eq!(crate::fence::value(fence), 0);

        // Retire sequence 1 on host: applies gate_word=42 BEFORE pumping queue B!
        host_page.publish(1);
        poll_native_fence();

        let seq_b = sent_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("queue B submits once Wait32 is satisfied");
        assert_eq!(seq_b, 2);
        assert_eq!(gate_word, 42);
        assert!(native_held_is_empty(), "queue B drained cleanly");
        assert_eq!(
            crate::fence::value(fence),
            0,
            "fence behind held segment waits for sequence 2 completion"
        );

        // Retire sequence 2 on host: now guest fence advances to 9.
        host_page.publish(2);
        poll_native_fence();
        assert_eq!(crate::fence::value(fence), 9);

        native_queue_reset();
        handle.join().expect("server thread finished");
        let _ = std::fs::remove_file(&path);
        crate::fence::let_go(fence);
    }

    #[test]
    #[cfg(target_os = "macos")]
    #[ignore = "requires an exclusive Metal device"]
    fn c95_unused_compute_view_preserves_wait64_writer_on_gpu() {
        use victory_metal::MetalTransport;
        use victory_metal::fence_page::FencePageMapping;
        use victory_metal::macos::device::DirectMetalTransport;
        use victory_metal::wire_v3::RootBufferView;

        struct MetalSink {
            transport: DirectMetalTransport,
            buffer: victory_metal::VmBufferId,
            sequence: Option<u32>,
        }

        impl V3Sink for MetalSink {
            fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
                let frame = decode_submission_v3(bytes).expect("encoded frame");
                let allocations = std::collections::HashMap::from([((1, 1), self.buffer)]);
                let reply = self.transport.submit_v3(&frame, &allocations).expect("Metal submit");
                self.sequence = Some(frame.sequence);
                Ok(reply.status)
            }

            fn last_wire_sequence(&self) -> Option<u32> {
                self.sequence
            }
        }

        #[repr(align(16384))]
        struct Output([u32; 4096]);

        let _serial = serialized();
        native_queue_reset();
        reset_sequences(1);
        let path = test_page("c95-wait64-metal");
        let page = Arc::new(FencePageMapping::open_or_create(&path).expect("completion page"));
        let mut output = Box::new(Output([0; 4096]));
        let transport = DirectMetalTransport::new().expect("Metal device");
        transport.attach_shared_fence_page(Arc::clone(&page)).expect("attach page");
        // SAFETY: output is page-aligned and outlives the transport and GPU work.
        let buffer = unsafe { transport.register_zerocopy(output.0.as_mut_ptr().cast(), 16384) }
            .expect("register output");
        let pipeline = transport.compile_msl(
            "kernel void store_value(device uint *out [[buffer(0)]]) { out[0] = 95; }",
            "store_value",
        ).expect("compile kernel");
        let mut queue = NativeQueue::new(MetalSink { transport, buffer, sequence: None });

        let mut cell = 0u64;
        let address = (&mut cell as *mut u64) as u64;
        let wait = crate::hold::ValueWait {
            address, bytes: 8, comparison: 7, reference: 1 << 32, mask: u64::MAX,
        };
        let mut writer = MetalList::new(0xC95_01).expect("writer list");
        let producer = writer.producer_mut();
        producer.set_compute_pipeline(pipeline.0).expect("pipeline");
        producer.set_compute_threadgroup_size([1, 1, 1]).expect("threadgroup");
        producer.bind_stage_user_data(producer::RootSignatureStage::Compute, Arc::from([]));
        producer.set_unavailable_compute_view(5, ProducerError::unresolved("unused root view"));
        producer.set_compute_root_buffer_view(RootBufferView {
            slot: 0, allocation_id: 1, generation: 1, offset: 0, length: 4,
        }).expect("bind output");
        producer.dispatch(1, 1, 1).expect("record dispatch");
        assert!(writer.defer_write(address, crate::queue::Written::Value(wait.reference), 8));
        writer.close().expect("the unused setter cannot reject the writer");
        let mut segment = writer.take_segments().pop().expect("writer segment");
        let recorded = segment.submissions.pop().expect("writer commands");
        queue.enqueue_with_root_arguments_and_writes(
            &[recorded.submission], &[&recorded.root_arguments], segment.writes,
        ).expect("enqueue");
        assert_eq!(queue.flush().expect("submit writer"), [ReplyStatus::Ok]);
        let read = |address, bytes| read_native_value(address, bytes);
        assert_eq!(wait.holds(&read), Some(false), "store still needs retirement");

        let deadline = Instant::now() + TEST_TIMEOUT;
        while page.page().completed() < 1 {
            assert!(Instant::now() < deadline, "Metal did not complete");
            std::thread::sleep(Duration::from_millis(1));
        }
        apply_native_writes(page.page().completed());
        assert_eq!(wait.holds(&read), Some(true));
        drop(queue);
        assert_eq!(output.0[0], 95, "the writer's GPU work ran");
        std::fs::remove_file(path).expect("remove completion page");
    }

    #[test]
    fn c94_post_submit_retires_writes_without_pumping_another_queue() {
        let _serial = serialized();
        native_queue_reset();
        reset_sequences(1);

        let path = test_page("c94-post-submit");
        let (ready, ready_rx) = mpsc::channel();
        let (sent, sent_rx) = mpsc::channel();
        let host_path = path.clone();
        let (endpoint, host) = page_host(ready, move |stream| {
            let page = crate::native_metal::fence_page_guest::GuestFencePage::open(&host_path)
                .expect("host completion page");
            for expected in [1, 2] {
                let (kind, payload) = read_frame(stream);
                assert_eq!(kind, KIND_SUBMISSION_V3);
                let sequence = u32::from_le_bytes(payload[6..10].try_into().unwrap());
                assert_eq!(sequence, expected);
                page.publish(u64::from(sequence));
                let reply = victory_metal::wire::encode_reply(&victory_metal::wire::Reply {
                    sequence,
                    status: ReplyStatus::Ok,
                })
                .expect("encode reply");
                sent.send(sequence).expect("record sequence");
                write_frame(stream, KIND_SUBMISSION_V3, &reply);
            }
        });
        native_queue_install_client(
            WireV3Client::connect_with_fence_page(&endpoint, &SECRET, TEST_TIMEOUT, Some(path.clone()))
                .expect("connect client"),
        );
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");

        let mut gate = 0u32;
        let address = (&mut gate as *mut u32) as u64;
        let mut waiting = MetalList::new(0xC94_B1).expect("waiting list");
        waiting
            .defer_wait(crate::hold::ValueWait {
                address,
                bytes: 4,
                comparison: 3,
                reference: 42,
                mask: u64::MAX,
            })
            .expect("record Wait32");
        waiting.producer_mut().present(2, 0).expect("waiting present");
        waiting.close().expect("close waiting list");
        enqueue_native_segments(0x200, waiting.take_segments());
        assert!(sent_rx.try_recv().is_err(), "Wait32 starts unsatisfied");

        let writes = vec![BottomOfPipeWrite {
            address,
            what: crate::queue::Written::Value(42),
            bytes: 4,
        }];
        // This is the submit path used while the Windows descriptor heap
        // guard is held. Completing A may satisfy B without submitting B here.
        submit_list_batch_with_root_arguments_and_writes(
            &[submission(producer::UNASSIGNED_SEQUENCE, 0xC94_A1, 1)],
            &[],
            writes,
            0,
        )
        .expect("signal submission")
        .expect("a frame was submitted");
        assert_eq!(sent_rx.recv_timeout(TEST_TIMEOUT).unwrap(), 1);
        assert_eq!(gate, 42, "post-submit polling still retires writes");
        assert!(sent_rx.try_recv().is_err(), "queue B waits for the outer pump");

        pump_native_held_if_free();
        assert_eq!(sent_rx.recv_timeout(TEST_TIMEOUT).unwrap(), 2);
        assert!(native_held_is_empty());
        native_queue_reset();
        host.join().expect("host completed both submissions");
        std::fs::remove_file(path).expect("remove test completion page");
    }

    #[test]
    fn c92_mid_list_wait_cuts_native_list_and_preserves_writes() {
        let mut cell1 = 0u32;
        let mut cell2 = 0u32;
        let mut gate = 0u32;
        let addr1 = (&mut cell1 as *mut u32) as u64;
        let addr2 = (&mut cell2 as *mut u32) as u64;
        let gate_addr = (&mut gate as *mut u32) as u64;

        let mut list = MetalList::new(0xC92_C1).expect("list");
        list.producer_mut().present(1, 0).expect("present 1");
        assert!(list.defer_write(addr1, crate::queue::Written::Value(11), 4));
        assert!(
            list.defer_wait(crate::hold::ValueWait {
                address: gate_addr,
                bytes: 4,
                comparison: 3, // EQUAL
                reference: 99,
                mask: u64::MAX,
            })
            .expect("mid-list wait cuts first segment")
        );
        list.producer_mut().present(2, 0).expect("present 2");
        assert!(list.defer_write(addr2, crate::queue::Written::Value(22), 4));
        list.close().expect("close cut list");

        let segments = list.take_segments();
        assert_eq!(segments.len(), 2, "mid-list wait produces two segments");
        assert!(segments[0].waits.is_empty());
        assert_eq!(segments[0].writes.len(), 1);
        assert_eq!(segments[0].writes[0].address, addr1);
        assert_eq!(segments[1].waits.len(), 1);
        assert_eq!(segments[1].waits[0].address, gate_addr);
        assert_eq!(segments[1].writes.len(), 1);
        assert_eq!(segments[1].writes[0].address, addr2);
        let id0 = segments[0].submissions[0].submission.list.expect("id 0");
        let id1 = segments[1].submissions[0].submission.list.expect("id 1");
        assert_ne!(id0, id1, "segments carry distinct part continuation identities");
    }

    #[test]
    fn c92_write_only_native_list_applies_bottom_of_pipe_write() {
        let _serial = serialized();
        native_queue_reset();

        // Case 1: write-only list before any host submission applies immediately.
        let mut cell = 0u32;
        let addr = (&mut cell as *mut u32) as u64;
        let mut list = MetalList::new(0xC92_D1).expect("write-only list");
        assert!(list.defer_write(addr, crate::queue::Written::Value(0x1234_5678), 4));
        list.close().expect("close write-only list");
        let segments = list.take_segments();
        assert_eq!(segments.len(), 1);
        assert!(segments[0].submissions.is_empty());
        assert_eq!(segments[0].writes.len(), 1);

        enqueue_native_segments(0x300, segments);
        assert_eq!(cell, 0x1234_5678);
        assert_eq!(super::NATIVE_WRITE_ONLY_SEGMENTS.load(Ordering::Relaxed), 1);

        // Case 2: write-only list after a prior host submission arms on LAST_SEQUENCE.
        let path = test_page("c92-write-only");
        let (ready, ready_rx) = mpsc::channel();
        let (endpoint, handle) = page_host(ready, |stream| {
            let mut byte = [0u8; 1];
            let _ = stream.read(&mut byte);
        });
        let client = WireV3Client::connect_with_fence_page(
            &endpoint,
            &SECRET,
            TEST_TIMEOUT,
            Some(path.clone()),
        )
        .expect("client");
        native_queue_install_client(client);
        ready_rx.recv_timeout(TEST_TIMEOUT).expect("page registered");
        super::LAST_SEQUENCE.store(5, Ordering::Release);

        let mut list2 = MetalList::new(0xC92_D2).expect("write-only list 2");
        assert!(list2.defer_write(addr, crate::queue::Written::Value(0xDEAD_BEEF), 4));
        list2.close().expect("close write-only list 2");
        enqueue_native_segments(0x300, list2.take_segments());

        assert_eq!(
            cell, 0x1234_5678,
            "write-only list waits for sequence 5 completion"
        );
        let host_page = crate::native_metal::fence_page_guest::GuestFencePage::open(&path)
            .expect("host mapping");
        host_page.publish(5);
        poll_native_fence();
        assert_eq!(cell, 0xDEAD_BEEF);

        native_queue_reset();
        drop(handle);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn c92_fence_wait_in_native_held_is_diagnosed_and_valved() {
        let _serial = serialized();
        native_queue_reset();

        let mut fence_unmet = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence_unmet,
            ),
            S_OK,
        );
        let mut fence_done = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence_done,
            ),
            S_OK,
        );

        let mut state = super::native_held();
        state.held.push(
            0x400,
            crate::hold::Item::FenceWait(fence_unmet as usize, 7),
        );
        crate::fence::keep(fence_done);
        state
            .held
            .push(0x400, crate::hold::Item::Signal(fence_done as usize, 3));

        let diag = state.held.front_diagnostics(
            &|addr, bytes| super::read_native_value(addr, bytes),
            &|f| crate::fence::value(f as crate::object::This),
        );
        assert_eq!(diag.len(), 1);
        assert!(
            diag[0].contains("FenceWait") && diag[0].contains("want=7,obs=0"),
            "unexpected diag: {diag:?}"
        );

        let forced = state.held.force_fence_waits_older_than(Duration::ZERO, &|f| {
            crate::fence::value(f as crate::object::This)
        });
        assert_eq!(forced, vec![(0x400, fence_unmet as usize, 7, 0)]);
        drop(state);

        super::pump_native_held();
        assert!(super::native_held_is_empty());
        assert_eq!(crate::fence::value(fence_done), 3);

        native_queue_reset();
        crate::fence::let_go(fence_unmet);
        crate::fence::let_go(fence_done);
    }
}

/// Test seams for the fence/writer ordering regressions (Cycle 81).
///
/// They wrap the same functions the guest entry points call, so an integration
/// test can create a fence without a D3D12 device and drive the real
/// signal/poll/wait bodies. No production entry point uses them.
#[cfg(any(test, target_os = "macos"))]
#[doc(hidden)]
pub mod test_support {
    use super::*;

    /// Creates a fence and returns it as an opaque handle.
    pub fn fence_new(initial: u64) -> usize {
        let mut out: crate::object::This = std::ptr::null();
        let hr = crate::fence::create(
            std::ptr::null(),
            initial,
            0,
            &crate::fence::FENCE_IIDS[0],
            &mut out,
        );
        assert_eq!(hr, crate::object::S_OK, "a test fence is created");
        out as usize
    }

    /// The fence's current value.
    pub fn fence_value(fence: usize) -> u64 {
        crate::fence::value(fence as crate::object::This)
    }

    /// Drops the test's reference to the fence.
    pub fn fence_release(fence: usize) {
        crate::fence::let_go(fence as crate::object::This);
    }

    /// Records a queue Signal exactly as `queue::signal` does on this path.
    pub fn signal(fence: usize, value: u64) {
        signal_native(fence as crate::object::This, value);
    }

    /// Blocks exactly as `queue::wait` does on this path.
    pub fn wait(fence: usize, value: u64) -> bool {
        wait_native(fence as crate::object::This, value)
    }

    /// The newest submission sequence handed to the host.
    pub fn last_sequence() -> u64 {
        LAST_SEQUENCE.load(Ordering::Acquire)
    }

    /// Orders a page-mapping copy behind the queue's in-flight work.
    pub fn wait_for_last_submission() -> bool {
        super::wait_for_last_submission()
    }

    /// Publishes a completed sequence into a shared page file.
    pub fn publish_page(path: &std::path::Path, value: u64) -> bool {
        crate::native_metal::fence_page_guest::GuestFencePage::open(path)
            .map(|page| {
                page.publish(value);
            })
            .is_some()
    }

    /// Stages a bottom-of-pipe write exactly as `list::defer_write` does on
    /// the native path.
    pub fn defer_write(list_id: u64, address: u64, value: u64, bytes: usize) -> bool {
        super::defer_native_write(list_id, address, crate::queue::Written::Value(value), bytes)
    }

    /// Drops the writes a list generation recorded but never submitted.
    pub fn discard_write(list_id: u64) {
        super::discard_native_writes(list_id);
    }

    /// Whether any submitted list's write is still waiting for the page.
    pub fn armed_writes() -> bool {
        super::has_armed_native_writes()
    }
}
