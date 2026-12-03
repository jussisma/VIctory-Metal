//! Live Wire v3 client transport for the guest (ADR-012).
//!
//! This module owns the guest-side implementation of
//! [`crate::native_metal::queue::V3Sink`]: an authenticated connect, the ring
//! submission of already-encoded v3 frames, and a zero-IPC completion-fence
//! read. It never falls back to D3D12/D3DMetal: every failure is an explicit
//! error, and the transport never silently succeeds.
//!
//! # Wire v3 framing (verified against `victory_metal::ipc_host`)
//!
//! The host's transport envelope is **kind first, then a little-endian `u32`
//! payload length** — five bytes in total — followed by exactly `len` payload
//! bytes (`write_frame`/`read_frame` in `ipc_host.rs`; the same order the Win64
//! `GuestIpcClient` writes). A version 3 request is one `KIND_SUBMISSION_V3`
//! (`5`) frame whose payload is a 16-byte `V3RQ` envelope around one
//! [`encode_submission_v3`](victory_metal::wire_v3::encode_submission_v3)
//! frame:
//!
//! | offset | size | field |
//! | ---: | ---: | --- |
//! | 0 | 4 | magic `V3RQ` |
//! | 4 | 2 | protocol version, must be 3 |
//! | 6 | 4 | submission sequence, nonzero, equal to the inner frame's |
//! | 10 | 2 | reserved, must be zero |
//! | 12 | 4 | encoded submission length |
//! | 16 | N | the encoded version 3 submission |
//!
//! The host answers **exactly one** `KIND_SUBMISSION_V3` frame holding a
//! `victory_metal::wire::Reply` frame (`sequence u32`, `status u16`, zero
//! reserved `u16`). The status codes are the wire's own: `0` = `Ok`,
//! `1` = `UnknownHandle`, `2` = `ExecutionFailed`, `3` = `AlreadyExecuted`.
//! A replayed list therefore surfaces as `AlreadyExecuted`, not as an error;
//! `UnknownHandle`/`ExecutionFailed` are explicit refusals and are never
//! retried. An error reply may append an optional `VMR3` reason trailer
//! (bounded to 256 UTF-8 bytes) carrying the host's own diagnostic; it is
//! decoded into the refusal, counted in telemetry, and logged once as
//! `METAL_HOST_ERROR sequence=<n> reason=<text>`. A reply without the trailer
//! keeps the pre-ADR-035 text exactly. (An older note described a one-byte
//! status and a length-first envelope; neither matches `ipc_host.rs`, so this
//! module follows the code.)
//!
//! # Registration frames
//!
//! | kind | direction | payload | reply |
//! | ---: | --- | --- | --- |
//! | 2 | guest to host | `id: u64 LE`, `byte_len: u64 LE` | kind 128, `[0]` |
//! | 4 | guest to host | `ticket: u64 LE`, `entry_len: u16 LE`, entry | kind 129 |
//! | 6 | guest to host | `byte_len: u64 LE` (fence page) | kind 128, `[0]` |
//! | 8 | guest to host | 32-byte texture descriptor | kind 128, `[0]`/`[1]` |
//! | 9 | guest to host | `surface: u64 LE`, `texture: u64 LE` | kind 128 |
//!
//! A kind 2 `byte_len` is the whole share file the id names (the host refuses a
//! mapping whose length differs, which also closes the session), and ids must
//! increase: the guest pre-checks that locally so a title can never brick its
//! session with an id the host cannot accept. Kind 129 is one status byte
//! (`0` ok, `1` rejected), then the host's `u64` native pipeline id.
//!
//! # Configuration
//!
//! [`LiveConfig::from_env`] reads `VICTORY_METAL_ENDPOINT` (`host:port`),
//! `VICTORY_METAL_SECRET` (32 bytes as 64 hex characters or as raw bytes), and
//! `VICTORY_BACKEND`/`VICTORY_METAL_PORT` for the ADR-016 guest auto-connect:
//!
//! 1. `VICTORY_METAL_ENDPOINT`, when set and non-empty, always wins.
//! 2. Otherwise, with `VICTORY_BACKEND=metal`, the client dials
//!    `127.0.0.1:${VICTORY_METAL_PORT:-47654}` with the short
//!    [`AUTO_CONNECT_TIMEOUT`] instead of the ordinary I/O timeout.
//! 3. A failed auto-connect is an explicit [`TransportError::Connect`] naming
//!    that endpoint; there is no silent fallback and no second endpoint.
//!
//! The secret is required in every case: an endpoint alone has nothing to
//! authenticate with. The endpoint must be loopback, because the host binds
//! `127.0.0.1` and the secret is only a local link property. The secret is
//! never logged, never named in an error, and is zeroed on drop.
//!
//! # Completion
//!
//! [`WireV3Client::completed_fence`] is the zero-IPC completion seam. No shared
//! fence page is published yet (`victory_metal::fence_page` is still a
//! reserved module), so it returns `None` and the synchronous kind 5 reply is
//! the only completion signal available to this wave.
//!
//! # Session contract
//!
//! A TCP connection *is* a host session. The host numbers its submissions from
//! `1` and starts a fresh `ListLedger`, so a new connection is a new session,
//! never a continuation of the old one. The guest therefore owns this side of
//! the same contract:
//!
//! * the client numbers the frames of a session itself, from `1`, and stamps
//!   the sequence into both sequence fields of a kind 5 request
//!   ([`WireV3Client::assign_wire_sequence`]). A frame the session already
//!   carried keeps its number, so a genuine duplicate is still refused by the
//!   host instead of being laundered into a new submission; a frame from an
//!   earlier session is renumbered instead of poisoning the new one (the
//!   `sequence mismatch: expected 1, got N` failure of boot `c55-boot175long`);
//! * the registrations a session needs (allocations, textures, samplers,
//!   present surfaces) are replayed on the new connection before its first
//!   submission, so a bind the title already made does not become
//!   `render target is not registered` after a reconnect. The payloads are
//!   kept per handle, so a replay sends exactly the frames the first session
//!   sent and the wire format does not change. Pipeline registrations are
//!   driven by the pipeline channel and `pso.rs` (read-only here): its content
//!   map re-asks the host for a pipeline the new session has not seen.
//!
//! [`WireV3Client::session_state`] is the observable result: `Live`, or a
//! named `Lost` state with the one reason that ended the session.
//!
//! # Retry policy
//!
//! One transport failure is followed by exactly one reconnect attempt
//! ([`WireV3Client::reconnect`]). If that reconnect fails, or the one re-send
//! after it fails, the session enters its named terminal state and nothing
//! dials the host again for a submission: a dead session costs one attempt, not
//! one per frame. Only a submission that names a list identity is re-sent after
//! the reconnect, because the host's `ListLedger` makes that replay harmless
//! (`AlreadyExecuted`). A submission without a list identity cannot be
//! deduplicated, so it is never re-sent.

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use std::collections::{BTreeSet, VecDeque};

use victory_metal::wire::{MAGIC, ReplyStatus, decode_reply_with_reason};
use victory_metal::wire_v3::PROTOCOL_VERSION_V3;

use crate::native_metal::fence_page_guest::GuestFencePage;
use crate::native_metal::queue::{NativeQueueError, V3Sink};
use crate::native_metal::sampler::SamplerStateDesc;
// One number bounds a host translation on both sides of the channel: the pool's
// own wait (`REPLY_TIMEOUT`) and the kind 12 socket. Re-exported as a name so a
// reader here sees *why* a translation frame gets its own bound; it is an alias,
// not a second value that can drift.
use crate::native_metal::shader_translate::REPLY_TIMEOUT as SHADER_TRANSLATE_TIMEOUT;

/// Frame kind of the first, authentication frame (`ipc_host::KIND_AUTH`).
pub const KIND_AUTH: u8 = 1;
/// Frame kind of a version 3 submission request and of its reply.
pub const KIND_SUBMISSION_V3: u8 = 5;
/// Frame kind of a host allocation registration (`ipc_host::KIND_REGISTER`).
pub const KIND_REGISTER: u8 = 2;
/// Frame kind of one title-memory map chunk (`ipc_host::KIND_TITLE_MAP`).
pub const KIND_TITLE_MAP: u8 = victory_metal::title_map::KIND_TITLE_MAP;
/// Frame kind of an opt-in precompiled pipeline registration
/// (`ipc_host::KIND_PIPELINE`).
pub const KIND_PIPELINE: u8 = 4;
/// Frame kind of the host's pipeline registration reply
/// (`ipc_host::KIND_PIPELINE_REPLY`).
pub const KIND_PIPELINE_REPLY: u8 = 129;
/// Frame kind of an authentication or registration acknowledgement.
pub const KIND_ACK: u8 = 128;
/// Exact length of a kind 2 registration payload: `id: u64 LE`, `byte_len: u64 LE`.
pub const REGISTER_PAYLOAD_LEN: usize = 16;
/// Fixed ticket and entry-length prefix of a kind 4 payload.
pub const PIPELINE_HEADER_LEN: usize = 10;
/// Largest pipeline entry name the host accepts.
pub const MAX_PIPELINE_ENTRY_LEN: usize = 256;
/// Status byte of a successful kind 129 pipeline reply.
pub const PIPELINE_REPLY_OK: u8 = 0;
/// Status byte of an explicitly rejected pipeline registration.
pub const PIPELINE_REPLY_REJECTED: u8 = 1;
/// Exact length of a successful kind 129 reply: status plus `u64` id.
pub const PIPELINE_REPLY_OK_LEN: usize = 1 + 8;
/// First four bytes of a version 2 kind 4 request (`ipc_host`).
pub const PIPELINE_FRAME_MAGIC: [u8; 4] = *b"VP2\0";
/// Version byte of the version 2 pipeline frame.
pub const PIPELINE_FRAME_VERSION_V2: u8 = 1;
/// Fixed header length of a version 2 pipeline frame.
pub const PIPELINE_V2_HEADER_LEN: usize = 24;
/// Largest number of stage entries one version 2 frame may carry.
pub const PIPELINE_V2_MAX_STAGES: usize = 4;
/// Version 2 pipeline kinds.
pub const PIPELINE_KIND_COMPUTE: u8 = 0;
/// A vertex/fragment render pipeline.
pub const PIPELINE_KIND_GRAPHICS: u8 = 1;
/// A mesh/object/fragment render pipeline.
pub const PIPELINE_KIND_MESH: u8 = 2;
/// Version 2 per-stage codes.
pub const PIPELINE_STAGE_VERTEX: u8 = 0;
/// Pixel/fragment stage.
pub const PIPELINE_STAGE_PIXEL: u8 = 1;
/// Mesh stage.
pub const PIPELINE_STAGE_MESH: u8 = 2;
/// Object stage.
pub const PIPELINE_STAGE_OBJECT: u8 = 3;
/// Compute stage.
pub const PIPELINE_STAGE_COMPUTE: u8 = 4;
/// Largest encoded state/ABI/root-signature blob the guest will send.
pub const MAX_PIPELINE_STATE_BYTES: usize = 4 * 1024;
/// Largest encoded pipeline ABI bytes.
pub const MAX_PIPELINE_ABI_BYTES: usize = 16 * 1024;
/// Largest raw root-signature bytes.
pub const MAX_ROOT_SIGNATURE_BYTES: usize = 16 * 1024;
/// First four bytes of the version 3 kind 4 request (`ipc_host`).
///
/// The version 3 frame names content-hashed DXIL stage files inside the share
/// directory instead of carrying metallibs or DXIL bytes on the wire, so a
/// 16 MiB stage never has to fit the 64 KiB transport frame.
pub const PIPELINE_FRAME_MAGIC_V3: [u8; 4] = *b"VP3\0";

/// Byte 7 of a version 3 kind 4 header: the registration is a prewarm worker's,
/// so no guest thread is waiting on it (Cycle 52). The host lets first binds
/// take the Metal compiler ahead of it. Every other bit stays zero.
pub const PIPELINE_FLAG_SPECULATIVE: u8 = 1;

/// The header flags for a registration made on the current thread.
fn pipeline_frame_flags() -> u8 {
    let slot = PIPELINE_WORKER_SLOT.with(std::cell::Cell::get);
    // Only the prewarm range is speculative; the Cycle 79 async-bind sockets
    // above it carry a first bind a frame will wait for.
    if slot != usize::MAX && (FIRST_BIND_SOCKETS..ASYNC_BIND_SOCKET_BASE).contains(&slot) {
        PIPELINE_FLAG_SPECULATIVE
    } else {
        0
    }
}
/// Version byte of the version 3 pipeline frame.
pub const PIPELINE_FRAME_VERSION_V3: u8 = 1;
/// Fixed header length of a version 3 pipeline frame.
pub const PIPELINE_V3_HEADER_LEN: usize = 24;
/// Exact length of a share-directory stage name: `stages/<64 hex>.bin`.
pub const MAX_STAGE_FILE_NAME_LEN: usize = "stages/".len() + 64 + ".bin".len();
/// Largest converter rejection reason the host may put in a kind 129 reply.
pub const MAX_PIPELINE_REJECTION_REASON: usize = 256;

/// One `(stage, file, entry)` of a version 3 pipeline request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vp3Stage<'a> {
    /// Wire stage code ([`PIPELINE_STAGE_VERTEX`] to [`PIPELINE_STAGE_COMPUTE`]).
    pub stage: u8,
    /// Share-relative DXIL file name (`stages/<blake3 hex>.bin`).
    pub file: &'a str,
    /// Entry point the host's converter and Metal library both name.
    pub entry: &'a str,
}

/// Whether `name` is the one shape a version 3 stage reference may take.
///
/// Only `stages/<64 lowercase hex digits>.bin` is accepted: no absolute path,
/// `..`, backslash, separator beyond the fixed one or symlink name can be
/// expressed, and the host revalidates the same grammar before opening.
pub fn valid_stage_file_name(name: &str) -> bool {
    let Some(hash) = name
        .strip_prefix("stages/")
        .and_then(|rest| rest.strip_suffix(".bin"))
    else {
        return false;
    };
    hash.len() == 64
        && hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Builds one version 3 kind 4 payload.
///
/// | offset | size | field |
/// | ---: | ---: | --- |
/// | 0 | 4 | magic `VP3\0` |
/// | 4 | 1 | frame version, `1` |
/// | 5 | 1 | pipeline kind: 0 compute, 1 graphics, 2 mesh |
/// | 6 | 1 | stage count, 1..=4 |
/// | 7 | 1 | reserved, zero |
/// | 8 | 4 | encoded `PipelineState` length |
/// | 12 | 2 | root-signature file-name length, 0 or 75 |
/// | 14 | 2 | reserved, zero |
/// | 16 | 4 | reserved, zero |
/// | 20 | 4 | reserved, zero |
/// | 24 | N | stage entries: `stage u8, name_len u16, name, entry_len u16, entry` |
/// | ... | S | encoded `PipelineState` |
/// | ... | R | root-signature file name |
pub fn encode_pipeline_v3_request(
    kind: u8,
    stages: &[Vp3Stage<'_>],
    state: &[u8],
    root_signature_file: Option<&str>,
) -> Result<Vec<u8>, NativeQueueError> {
    if !matches!(
        kind,
        PIPELINE_KIND_COMPUTE | PIPELINE_KIND_GRAPHICS | PIPELINE_KIND_MESH
    ) {
        return Err(NativeQueueError::Refused(format!(
            "pipeline kind {kind} is not compute, graphics or mesh"
        )));
    }
    if stages.is_empty() || stages.len() > PIPELINE_V2_MAX_STAGES {
        return Err(NativeQueueError::Refused(format!(
            "pipeline registration needs 1..={PIPELINE_V2_MAX_STAGES} stages, got {}",
            stages.len()
        )));
    }
    if state.len() > MAX_PIPELINE_STATE_BYTES {
        return Err(NativeQueueError::Refused(
            "pipeline state exceeds its limit".to_string(),
        ));
    }
    let root_len = root_signature_file.map_or(0, str::len);
    if root_len != 0
        && (root_len > MAX_STAGE_FILE_NAME_LEN
            || !root_signature_file.is_some_and(valid_stage_file_name))
    {
        return Err(NativeQueueError::Refused(
            "the root-signature file name is not a share-relative stage name".to_string(),
        ));
    }
    let mut seen = Vec::with_capacity(stages.len());
    let mut payload = Vec::with_capacity(
        PIPELINE_V3_HEADER_LEN
            + stages
                .iter()
                .map(|stage| 1 + 2 + stage.file.len() + 2 + stage.entry.len())
                .sum::<usize>()
            + state.len()
            + root_len,
    );
    payload.extend_from_slice(&PIPELINE_FRAME_MAGIC_V3);
    payload.push(PIPELINE_FRAME_VERSION_V3);
    payload.push(kind);
    payload.push(u8::try_from(stages.len()).expect("stage count is bounded"));
    payload.push(pipeline_frame_flags());
    payload.extend_from_slice(
        &u32::try_from(state.len())
            .expect("state length is bounded")
            .to_le_bytes(),
    );
    payload.extend_from_slice(
        &u16::try_from(root_len)
            .expect("root file name is bounded")
            .to_le_bytes(),
    );
    payload.extend_from_slice(&0u16.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    for stage in stages {
        if !matches!(
            stage.stage,
            PIPELINE_STAGE_VERTEX
                | PIPELINE_STAGE_PIXEL
                | PIPELINE_STAGE_MESH
                | PIPELINE_STAGE_OBJECT
                | PIPELINE_STAGE_COMPUTE
        ) || seen.contains(&stage.stage)
        {
            return Err(NativeQueueError::Refused(format!(
                "pipeline stage {} is unknown or repeated",
                stage.stage
            )));
        }
        if !valid_stage_file_name(stage.file) {
            return Err(NativeQueueError::Refused(format!(
                "pipeline stage {} does not name a share-relative stage file",
                stage.stage
            )));
        }
        if !valid_pipeline_entry(stage.entry) {
            return Err(NativeQueueError::Refused(format!(
                "pipeline entry `{}` is not a bounded ASCII Metal identifier",
                stage.entry
            )));
        }
        payload.push(stage.stage);
        payload.extend_from_slice(
            &u16::try_from(stage.file.len())
                .expect("stage name length is bounded")
                .to_le_bytes(),
        );
        payload.extend_from_slice(stage.file.as_bytes());
        payload.extend_from_slice(
            &u16::try_from(stage.entry.len())
                .expect("entry length is bounded")
                .to_le_bytes(),
        );
        payload.extend_from_slice(stage.entry.as_bytes());
        seen.push(stage.stage);
    }
    payload.extend_from_slice(state);
    if let Some(name) = root_signature_file {
        payload.extend_from_slice(name.as_bytes());
    }
    if payload.len() > MAX_PAYLOAD_LEN as usize {
        return Err(NativeQueueError::Refused(format!(
            "pipeline registration is {} bytes, over the {MAX_PAYLOAD_LEN}-byte transport limit",
            payload.len()
        )));
    }
    Ok(payload)
}

/// A decoded version 3 kind 4 payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPipelineV3 {
    /// Pipeline kind (0 compute, 1 graphics, 2 mesh).
    pub kind: u8,
    /// Stage entries in frame order.
    pub stages: Vec<(u8, String, String)>,
    /// Encoded `PipelineState`.
    pub state: Vec<u8>,
    /// Root-signature file name, empty when the frame carried none.
    pub root_signature_file: String,
}

/// Decodes a version 3 kind 4 payload, rejecting every malformed field.
pub fn decode_pipeline_v3_request(payload: &[u8]) -> Option<DecodedPipelineV3> {
    if payload.len() < PIPELINE_V3_HEADER_LEN || payload[..4] != PIPELINE_FRAME_MAGIC_V3 {
        return None;
    }
    let version = payload[4];
    let kind = payload[5];
    let stage_count = payload[6];
    if version != PIPELINE_FRAME_VERSION_V3
        || kind > PIPELINE_KIND_MESH
        || stage_count == 0
        || usize::from(stage_count) > PIPELINE_V2_MAX_STAGES
        || payload[7] & !PIPELINE_FLAG_SPECULATIVE != 0
        || payload[14] != 0
        || payload[15] != 0
        || payload[16..20] != [0u8; 4]
        || payload[20..24] != [0u8; 4]
    {
        return None;
    }
    let state_len = usize::try_from(u32::from_le_bytes(payload[8..12].try_into().ok()?)).ok()?;
    let root_len = usize::from(u16::from_le_bytes(payload[12..14].try_into().ok()?));
    if state_len > MAX_PIPELINE_STATE_BYTES || root_len > MAX_STAGE_FILE_NAME_LEN {
        return None;
    }
    let mut offset = PIPELINE_V3_HEADER_LEN;
    let mut stages = Vec::with_capacity(usize::from(stage_count));
    for _ in 0..stage_count {
        let stage = *payload.get(offset)?;
        offset = offset.checked_add(1)?;
        let name_len = usize::from(u16::from_le_bytes(
            payload.get(offset..offset + 2)?.try_into().ok()?,
        ));
        offset = offset.checked_add(2)?;
        let name = std::str::from_utf8(payload.get(offset..offset.checked_add(name_len)?)?).ok()?;
        offset = offset.checked_add(name_len)?;
        let entry_len = usize::from(u16::from_le_bytes(
            payload.get(offset..offset + 2)?.try_into().ok()?,
        ));
        offset = offset.checked_add(2)?;
        let entry =
            std::str::from_utf8(payload.get(offset..offset.checked_add(entry_len)?)?).ok()?;
        offset = offset.checked_add(entry_len)?;
        if !matches!(
            stage,
            PIPELINE_STAGE_VERTEX
                | PIPELINE_STAGE_PIXEL
                | PIPELINE_STAGE_MESH
                | PIPELINE_STAGE_OBJECT
                | PIPELINE_STAGE_COMPUTE
        ) || !valid_stage_file_name(name)
            || !valid_pipeline_entry(entry)
        {
            return None;
        }
        stages.push((stage, name.to_string(), entry.to_string()));
    }
    let state_end = offset.checked_add(state_len)?;
    let state = payload.get(offset..state_end)?.to_vec();
    let root_end = state_end.checked_add(root_len)?;
    let root = std::str::from_utf8(payload.get(state_end..root_end)?).ok()?;
    if root_end != payload.len() || (root_len != 0 && !valid_stage_file_name(root)) {
        return None;
    }
    Some(DecodedPipelineV3 {
        kind,
        stages,
        state,
        root_signature_file: root.to_string(),
    })
}

/// Frame kind registering the shared completion fence page (`ipc_host`).
pub const KIND_FENCE_PAGE: u8 = 6;
/// Frame kind registering a host texture (`ipc_host`).
pub const KIND_TEXTURE_REG: u8 = 8;
/// Frame kind registering a texture as a present surface (`ipc_host`).
pub const KIND_SURFACE_REG: u8 = 9;
/// Frame kind registering a reduced `MTLSamplerState` (`ipc_host`).
pub const KIND_SAMPLER_REG: u8 = 10;
/// Frame kind of one host-side shader translation (`ipc_host::
/// KIND_SHADER_TRANSLATE`, Cycle 61).
pub const KIND_SHADER_TRANSLATE: u8 = victory_metal::shader_translate::KIND_SHADER_TRANSLATE;
/// Frame kind of its reply (`ipc_host::KIND_SHADER_TRANSLATE_REPLY`).
pub const KIND_SHADER_TRANSLATE_REPLY: u8 = victory_metal::shader_translate::KIND_SHADER_TRANSLATE_REPLY;
/// Largest payload of a shader-translation frame (`ipc_host::
/// MAX_SHADER_TRANSLATE_LEN`).
pub const MAX_SHADER_TRANSLATE_LEN: usize = victory_metal::shader_translate::MAX_SHADER_TRANSLATE_LEN;
/// Exact length of a fence page registration payload (`byte_len: u64 LE`).
pub const FENCE_PAGE_REGISTER_PAYLOAD_LEN: usize = 8;
/// Exact length of a texture registration payload.
pub const TEXTURE_REG_PAYLOAD_LEN: usize = 32;
/// Extended texture registration payload: the classic 32 bytes plus one flags
/// byte. The host accepts both shapes, so an older guest keeps working.
pub const TEXTURE_REG_PAYLOAD_LEN_V2: usize = TEXTURE_REG_PAYLOAD_LEN + 1;
/// Extended-payload flag asking the host to append a bounded refusal reason.
pub const TEXTURE_REG_WANT_REASON: u8 = 0x01;
/// Upper bound the host puts on a refusal reason.
pub const TEXTURE_REG_REASON_MAX: usize = 512;
/// Exact length of a present-surface registration payload.
pub const SURFACE_REG_PAYLOAD_LEN: usize = 16;
/// Exact length of a sampler registration payload: handle then five `u32`s.
pub const SAMPLER_REG_PAYLOAD_LEN: usize = 8 + 5 * 4;
/// Status byte of an accepted texture or surface registration.
pub const REGISTRATION_ACCEPTED: u8 = 0;
/// Magic tag of the version 3 request envelope.
pub const V3_REQUEST_MAGIC: [u8; 4] = *b"V3RQ";
/// Fixed header of the version 3 request envelope.
pub const V3_REQUEST_HEADER_LEN: usize = 16;
/// Exact length of the shared session secret.
pub const SECRET_LEN: usize = 32;
/// Transport envelope length: one kind byte, then a `u32` payload length.
pub const ENVELOPE_LEN: usize = 5;
/// Largest non-v3 payload the host accepts (its `MAX_PAYLOAD_LEN`).
pub const MAX_PAYLOAD_LEN: u32 = 65_536;
/// Largest encoded v3 submission the host accepts (its `MAX_SUBMISSION_V3_LEN`).
pub const MAX_SUBMISSION_V3_LEN: usize = 4 * 1024 * 1024;
/// Largest optional root-argument plan section: `plan_len: u32 LE` plus the
/// encoded `VRAB` plan.
///
/// The plan rides *after* the declared submission, so this section never
/// affects [`MAX_SUBMISSION_V3_LEN`] or the codec: a frame without it is the
/// envelope the host decoded before the section existed.
pub const MAX_ROOT_PLAN_SECTION_LEN: usize = 4 + victory_metal::root_arguments::MAX_ROOT_PLAN_LEN;
/// Largest v3 frame payload the host accepts.
pub const MAX_PAYLOAD_LEN_V3: usize =
    V3_REQUEST_HEADER_LEN + MAX_SUBMISSION_V3_LEN + MAX_ROOT_PLAN_SECTION_LEN;
/// Default port the native host listens on.
pub const DEFAULT_PORT: u16 = 47_654;
/// Default endpoint when only a port is given.
pub const DEFAULT_ENDPOINT: &str = "127.0.0.1:47654";
/// Environment variable naming the host endpoint (`host:port`).
pub const ENDPOINT_ENV: &str = "VICTORY_METAL_ENDPOINT";
/// Environment variable carrying the 32-byte session secret.
pub const SECRET_ENV: &str = "VICTORY_METAL_SECRET";
/// Environment variable selecting the backend (`metal` enables auto-connect).
pub const BACKEND_ENV: &str = "VICTORY_BACKEND";
/// Environment variable naming the loopback port for guest auto-connect.
pub const PORT_ENV: &str = "VICTORY_METAL_PORT";
/// Backend value that opts into the native Metal host auto-connect.
pub const METAL_BACKEND: &str = "metal";
/// Default connect/read/write timeout.
pub const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(10);
/// Short connect timeout used only by the implicit (`VICTORY_BACKEND=metal`)
/// endpoint, so a missing host fails fast instead of stalling the first frame.
pub const AUTO_CONNECT_TIMEOUT: Duration = Duration::from_millis(500);

/// Header of one encoded version 3 submission frame.
const V3_FRAME_HEADER_LEN: usize = 20;
/// List block at the start of a v3 submission payload (`list_id`, generation).
const V3_LIST_BLOCK_LEN: usize = 12;
/// Frame kind inside an encoded v3 submission (`wire_v3::KIND_SUBMISSION`).
const V3_KIND_SUBMISSION: u16 = 1;

/// Offset of the sequence field inside the `V3RQ` request envelope: magic
/// (`4` bytes), then the protocol version (`u16`).
const V3_REQUEST_SEQUENCE_OFFSET: usize = V3_REQUEST_MAGIC.len() + 2;
/// Offset of the sequence field inside the encoded frame carried by a `V3RQ`
/// envelope: the envelope header, then the frame magic, version and kind.
const V3_INNER_SEQUENCE_OFFSET: usize = V3_REQUEST_HEADER_LEN + MAGIC.len() + 2 + 2;

/// How many frames of one session the client remembers for duplicate
/// detection.
///
/// The guest keeps its own monotone numbering, so a session's in-flight window
/// is small (one flush batch); this bound only stops a pathological caller from
/// growing the table. A duplicate older than the window is treated as a new
/// frame, and the host's list ledger still refuses it with
/// `AlreadyExecuted`, so exactly-once execution is preserved.
pub const MAX_TRACKED_SUBMISSIONS: usize = 256;

/// Terminal session reason: the one reconnect attempt was refused.
pub const SESSION_LOST_RECONNECT: &str =
    crate::native_metal::telemetry::session_loss_reasons::RECONNECT_REFUSED;
/// Terminal session reason: the frame could not be carried after the reconnect.
pub const SESSION_LOST_RETRY: &str =
    crate::native_metal::telemetry::session_loss_reasons::RETRY_FAILED;

/// Why the guest could not connect to, authenticate with or talk to the host.
///
/// Every message is a description of the endpoint or the socket state. The
/// session secret is never part of an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    /// The endpoint text is empty or not `host:port`.
    Endpoint(String),
    /// The endpoint is not a loopback address; the local transport is local.
    NotLoopback(String),
    /// The TCP connect itself failed.
    Connect {
        /// Endpoint that was dialled.
        endpoint: String,
        /// Operating-system reason.
        reason: String,
    },
    /// A socket read or write failed (the stream is now closed).
    Io {
        /// Operation that failed (`authenticate`, `submit`, ...).
        operation: &'static str,
        /// Operating-system reason.
        reason: String,
    },
    /// A socket operation exceeded the configured timeout.
    Timeout {
        /// Operation that timed out.
        operation: &'static str,
        /// Timeout that was exceeded.
        timeout: Duration,
    },
    /// The host closed the connection where a frame was required.
    Closed {
        /// Operation that expected a frame.
        operation: &'static str,
    },
    /// The host refused the secret: no session exists.
    Unauthenticated,
    /// A frame carried a kind the transport does not accept here.
    UnexpectedKind {
        /// Kind the transport expected.
        expected: u8,
        /// Kind that arrived.
        actual: u8,
    },
    /// A frame or reply did not follow the frozen transport or wire encoding.
    Protocol(String),
    /// A payload exceeded the host's declared limit before anything was sent.
    FrameTooLarge {
        /// Payload length that was refused.
        length: usize,
        /// Host limit for that frame kind.
        limit: usize,
    },
    /// The bytes handed to [`V3Sink::send`] are not an encoded v3 submission.
    MalformedSubmission(String),
    /// The client has no open stream (a previous failure closed it).
    NotConnected,
    /// The session ended and nothing will dial the host again for a submission.
    ///
    /// The reason is one of
    /// [`session_loss_reasons`](crate::native_metal::telemetry::session_loss_reasons);
    /// only an explicit [`WireV3Client::reconnect`] can start a new session.
    SessionLost {
        /// Why the session is terminal.
        reason: &'static str,
    },
    /// The secret is not 32 bytes (or not 64 hex characters of text).
    Secret(String),
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Endpoint(why) => write!(f, "wire v3 endpoint: {why}"),
            Self::NotLoopback(host) => write!(
                f,
                "wire v3 endpoint {host} is not loopback; the host transport is local"
            ),
            Self::Connect { endpoint, reason } => {
                write!(f, "wire v3 connect to {endpoint} failed: {reason}")
            }
            Self::Io { operation, reason } => {
                write!(f, "wire v3 {operation}: {reason}")
            }
            Self::Timeout { operation, timeout } => {
                write!(f, "wire v3 {operation} exceeded the {timeout:?} timeout")
            }
            Self::Closed { operation } => {
                write!(f, "wire v3 {operation}: the host closed the connection")
            }
            Self::Unauthenticated => {
                write!(f, "wire v3 authentication was refused by the host")
            }
            Self::UnexpectedKind { expected, actual } => write!(
                f,
                "wire v3 frame kind {actual} arrived where {expected} was required"
            ),
            Self::Protocol(why) => write!(f, "wire v3 protocol: {why}"),
            Self::FrameTooLarge { length, limit } => write!(
                f,
                "wire v3 frame of {length} bytes exceeds the {limit}-byte host limit"
            ),
            Self::MalformedSubmission(why) => {
                write!(f, "wire v3 submission is not an encoded frame: {why}")
            }
            Self::NotConnected => write!(f, "wire v3 client is not connected"),
            Self::SessionLost { reason } => write!(
                f,
                "wire v3 session is lost ({reason}); no further submission is attempted"
            ),
            Self::Secret(why) => write!(f, "wire v3 secret: {why}"),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<TransportError> for NativeQueueError {
    fn from(error: TransportError) -> Self {
        Self::Transport(error.to_string())
    }
}

/// A 32-byte session secret that cannot be printed.
///
/// The bytes are zeroed on drop. `Debug` names only the type, so no log line,
/// error message or panic can carry the secret.
pub struct Secret([u8; SECRET_LEN]);

impl Secret {
    /// Takes `bytes` as the secret; exactly [`SECRET_LEN`] bytes are required.
    pub fn new(bytes: &[u8]) -> Result<Self, TransportError> {
        if bytes.len() != SECRET_LEN {
            return Err(TransportError::Secret(format!(
                "expected {SECRET_LEN} bytes, got {}",
                bytes.len()
            )));
        }
        let mut secret = [0u8; SECRET_LEN];
        secret.copy_from_slice(bytes);
        Ok(Self(secret))
    }

    /// Parses a configured value: 64 hex characters, or raw 32 bytes of text.
    ///
    /// Exactly 32 characters are taken as the raw secret, so an ASCII secret
    /// that happens to look hexadecimal is not misread.
    pub fn parse(text: &str) -> Result<Self, TransportError> {
        let text = text.trim();
        if text.len() == SECRET_LEN * 2 {
            let mut secret = [0u8; SECRET_LEN];
            for (index, slot) in secret.iter_mut().enumerate() {
                let pair = &text[index * 2..index * 2 + 2];
                *slot = u8::from_str_radix(pair, 16).map_err(|_| {
                    TransportError::Secret("the value contains a non-hex digit".to_string())
                })?;
            }
            return Ok(Self(secret));
        }
        Self::new(text.as_bytes())
    }

    /// The secret bytes, for one frame.
    fn bytes(&self) -> &[u8; SECRET_LEN] {
        &self.0
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        self.0.fill(0);
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(<redacted>)")
    }
}

/// A parsed `host:port` endpoint of the native host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    host: String,
    port: u16,
}

impl Endpoint {
    /// Parses `host:port`, `host` (default port) or `[v6]:port`.
    ///
    /// The host must resolve to a loopback address, because the native host
    /// binds `127.0.0.1` and the secret only authenticates a local link.
    pub fn parse(text: &str) -> Result<Self, TransportError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(TransportError::Endpoint("empty endpoint".to_string()));
        }
        let (host, port) = if let Some(rest) = text.strip_prefix('[') {
            let (host, tail) = rest.split_once(']').ok_or_else(|| {
                TransportError::Endpoint(format!("{text}: unclosed `[` in the host"))
            })?;
            let port = match tail {
                "" => DEFAULT_PORT,
                _ => {
                    let port = tail.strip_prefix(':').ok_or_else(|| {
                        TransportError::Endpoint(format!("{text}: expected `:` after `]`"))
                    })?;
                    parse_port(text, port)?
                }
            };
            (host.to_string(), port)
        } else {
            match text.rsplit_once(':') {
                Some((host, port)) if !host.contains(':') => {
                    (host.to_string(), parse_port(text, port)?)
                }
                Some(_) => {
                    return Err(TransportError::Endpoint(format!(
                        "{text}: a bare IPv6 endpoint needs brackets"
                    )));
                }
                None => (text.to_string(), DEFAULT_PORT),
            }
        };
        if host.is_empty() {
            return Err(TransportError::Endpoint(format!("{text}: empty host")));
        }
        if !is_loopback_host(&host) {
            return Err(TransportError::NotLoopback(host));
        }
        Ok(Self { host, port })
    }

    /// The host part of the endpoint.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The port part of the endpoint.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// The first resolved address, which must still be loopback.
    fn address(&self) -> Result<SocketAddr, TransportError> {
        let mut resolved = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|reason| TransportError::Connect {
                endpoint: self.to_string(),
                reason: reason.to_string(),
            })?;
        let address = resolved.next().ok_or_else(|| TransportError::Connect {
            endpoint: self.to_string(),
            reason: "the host resolved to no address".to_string(),
        })?;
        if !address.ip().is_loopback() {
            return Err(TransportError::NotLoopback(address.ip().to_string()));
        }
        Ok(address)
    }
}

impl std::fmt::Display for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.host.contains(':') {
            write!(f, "[{}]:{}", self.host, self.port)
        } else {
            write!(f, "{}:{}", self.host, self.port)
        }
    }
}

fn parse_port(endpoint: &str, port: &str) -> Result<u16, TransportError> {
    let port: u16 = port
        .parse()
        .map_err(|_| TransportError::Endpoint(format!("{endpoint}: `{port}` is not a port")))?;
    if port == 0 {
        return Err(TransportError::Endpoint(format!(
            "{endpoint}: port 0 is not usable"
        )));
    }
    Ok(port)
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(address) => address.is_loopback(),
        Err(_) => false,
    }
}

/// Whether `entry` is a bounded, path-free Metal function identifier.
///
/// The grammar is the host's (`ipc_host` uses `guest_ipc::valid_pipeline_entry`
/// for the same frame): an ASCII letter or underscore followed by ASCII
/// letters, digits or underscores, at most [`MAX_PIPELINE_ENTRY_LEN`] bytes.
pub fn valid_pipeline_entry(entry: &str) -> bool {
    if entry.is_empty() || entry.len() > MAX_PIPELINE_ENTRY_LEN {
        return false;
    }
    let mut bytes = entry.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// The environment configuration of a live session.
///
/// The secret must be present and non-empty; an endpoint alone has nothing to
/// authenticate with. The endpoint is either configured explicitly or resolved
/// from `VICTORY_BACKEND=metal`/`VICTORY_METAL_PORT` by [`Self::from_env`].
#[derive(Debug)]
pub struct LiveConfig {
    endpoint: Endpoint,
    secret: Secret,
    /// Timeout used by [`Self::connect`]. It is the ordinary I/O timeout for an
    /// explicit endpoint and the short auto-connect timeout for an implicit
    /// one.
    connect_timeout: Duration,
}

impl LiveConfig {
    /// Reads the transport variables from the process environment.
    ///
    /// Returns `None` when no secret is configured (nothing can authenticate),
    /// even if an endpoint is present. A malformed endpoint, secret or port is
    /// an explicit error, never a silent fallback.
    pub fn from_env() -> Option<Result<Self, TransportError>> {
        Self::resolve(
            std::env::var(ENDPOINT_ENV).ok().as_deref(),
            std::env::var(SECRET_ENV).ok().as_deref(),
            std::env::var(BACKEND_ENV).ok().as_deref(),
            std::env::var(PORT_ENV).ok().as_deref(),
        )
    }

    /// Parses an explicit endpoint/secret pair.
    ///
    /// This is the strict form: with no endpoint there is no configuration, so
    /// it keeps [`Self::from_env`]'s explicit-endpoint behaviour.
    pub fn parse(
        endpoint: Option<&str>,
        secret: Option<&str>,
    ) -> Option<Result<Self, TransportError>> {
        let endpoint = endpoint.map(str::trim).filter(|text| !text.is_empty())?;
        let secret = secret.map(str::trim).filter(|text| !text.is_empty())?;
        Some(Endpoint::parse(endpoint).and_then(|endpoint| {
            Secret::parse(secret).map(|secret| Self {
                endpoint,
                secret,
                connect_timeout: DEFAULT_IO_TIMEOUT,
            })
        }))
    }

    /// Resolves the endpoint/secret pair, backend and port without touching
    /// the process environment.
    ///
    /// `endpoint` (when non-empty) takes precedence. Otherwise
    /// `backend == "metal"` selects the ADR-016 implicit endpoint
    /// `127.0.0.1:${port:-47654}` with [`AUTO_CONNECT_TIMEOUT`]. Any other
    /// backend with no endpoint yields `None`.
    pub fn resolve(
        endpoint: Option<&str>,
        secret: Option<&str>,
        backend: Option<&str>,
        port: Option<&str>,
    ) -> Option<Result<Self, TransportError>> {
        let secret = secret.map(str::trim).filter(|text| !text.is_empty())?;
        let secret = || Secret::parse(secret);

        if let Some(endpoint) = endpoint.map(str::trim).filter(|text| !text.is_empty()) {
            return Some(Endpoint::parse(endpoint).and_then(|endpoint| {
                Ok(Self {
                    endpoint,
                    secret: secret()?,
                    connect_timeout: DEFAULT_IO_TIMEOUT,
                })
            }));
        }

        let metal = backend
            .map(str::trim)
            .is_some_and(|value| value.eq_ignore_ascii_case(METAL_BACKEND));
        if !metal {
            return None;
        }

        let port = match port.map(str::trim).filter(|text| !text.is_empty()) {
            Some(text) => match text.parse::<u16>() {
                Ok(0) => {
                    return Some(Err(TransportError::Endpoint(
                        "VICTORY_METAL_PORT: port 0 is not usable".to_string(),
                    )));
                }
                Ok(port) => port,
                Err(_) => {
                    return Some(Err(TransportError::Endpoint(format!(
                        "VICTORY_METAL_PORT: `{text}` is not a port"
                    ))));
                }
            },
            None => DEFAULT_PORT,
        };
        let auto_endpoint = format!("127.0.0.1:{port}");
        Some(Endpoint::parse(&auto_endpoint).and_then(|endpoint| {
            Ok(Self {
                endpoint,
                secret: secret()?,
                connect_timeout: AUTO_CONNECT_TIMEOUT,
            })
        }))
    }

    /// The configured endpoint.
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// The timeout [`Self::connect`] uses.
    pub fn connect_timeout(&self) -> Duration {
        self.connect_timeout
    }

    /// Opens an authenticated session with the configured timeout.
    pub fn connect(&self) -> Result<WireV3Client, TransportError> {
        self.connect_with_timeout(self.connect_timeout)
    }

    /// Opens an authenticated session with an explicit bounded timeout.
    pub fn connect_with_timeout(&self, timeout: Duration) -> Result<WireV3Client, TransportError> {
        let client = WireV3Client::open(
            self.endpoint.clone(),
            Secret::new(self.secret.bytes())?,
            timeout,
        )?;
        // The queue owns the client; a pipeline worker borrows this weak view so
        // host-side DXIL translation uses the dedicated pipeline connection
        // rather than the render socket.
        publish_live_pipeline_session(client.pipeline_session());
        publish_live_shader_session(client.shader_translate_session());
        Ok(client)
    }
}

/// The observable state of one Wire v3 render session.
///
/// A client starts `Live`; it becomes `Lost` after the one bounded retry of a
/// transport failure fails. A `Lost` client never dials the host for a
/// submission again, so a dead session is one named terminal state instead of a
/// reconnect per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    /// The session has an authenticated connection.
    Live,
    /// The session ended; no submission is attempted until an explicit
    /// [`WireV3Client::reconnect`].
    Lost {
        /// One of the
        /// [`session_loss_reasons`](crate::native_metal::telemetry::session_loss_reasons).
        reason: &'static str,
    },
}

impl SessionState {
    /// Whether the session still carries submissions.
    pub const fn is_live(&self) -> bool {
        matches!(self, Self::Live)
    }

    /// Whether the session is terminal.
    pub const fn is_lost(&self) -> bool {
        matches!(self, Self::Lost { .. })
    }

    /// The named terminal reason, when the session is lost.
    pub const fn loss_reason(&self) -> Option<&'static str> {
        match self {
            Self::Live => None,
            Self::Lost { reason } => Some(reason),
        }
    }
}

/// One frame of the current session: the guest sequence it arrived with and the
/// sequence the session stamped on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedSubmission {
    guest: u32,
    wire: u32,
}

/// One authenticated Wire v3 render session with the native host.
///
/// Construction performs the hello exchange, so a client that exists has
/// already been accepted by the host. The client owns its render socket and,
/// lazily, a second authenticated socket for pipeline registration; it
/// reconnects the render socket at most once per send, and never falls back to
/// another backend.
pub struct WireV3Client {
    endpoint: Endpoint,
    secret: Secret,
    timeout: Duration,
    /// Whether the session still carries submissions, or why it ended.
    state: SessionState,
    /// Monotone count of live sessions this client opened (1 after connect).
    session_epoch: u64,
    /// The next sequence this session stamps on a submission (host numbering).
    next_wire_sequence: u32,
    /// Frames of the current session the client carried, for duplicate
    /// detection: a frame whose guest sequence is already here keeps its wire
    /// number instead of being numbered as a new submission.
    tracked: VecDeque<TrackedSubmission>,
    /// The wire sequence of the last frame the host answered in this session.
    last_wire_sequence: Option<u32>,
    /// The exact kind 8 payloads this client registered, by texture handle.
    ///
    /// They are the replay record: a reconnect sends them again on the new
    /// session before its first submission, so a bind the title already made
    /// still names a registered texture.
    texture_requests: std::collections::BTreeMap<u64, [u8; TEXTURE_REG_PAYLOAD_LEN_V2]>,
    /// The exact kind 10 payloads this client registered, by sampler handle.
    sampler_requests: std::collections::BTreeMap<u64, [u8; SAMPLER_REG_PAYLOAD_LEN]>,
    /// Present surfaces this client registered, as `surface -> texture`, for the
    /// kind 9 replay.
    surface_requests: std::collections::BTreeMap<u64, u64>,
    /// Allocations this client registered, as `id -> byte_len`, for the kind 2
    /// replay (ascending, which is the only order the host accepts).
    allocation_requests: std::collections::BTreeMap<u64, u64>,
    /// Registrations replayed on the current session (session total).
    replayed_registrations: u64,
    /// Registrations the host refused during a replay and were dropped from the
    /// replay record, so they are not retried forever.
    refused_replays: u64,
    /// The single render/submission socket, owned by the queue.
    ///
    /// The render thread submits on this connection only. Pipeline requests use
    /// the dedicated [`PipelineChannel`] instead, so a slow DXIL translation
    /// never holds this mutex and never delays a submission.
    stream: Arc<Mutex<Option<TcpStream>>>,
    /// The dedicated shader-translation connections (Cycle 61): opened on the
    /// first translation, one per translation worker.
    shader: Arc<ShaderChannel>,
    /// The dedicated pipeline-registration connection (ADR-041).
    ///
    /// Opened lazily on the first kind 4 exchange and cached for the session.
    /// It has its own mutex and its own TCP connection, so it is a second host
    /// session: a translation can stall here without blocking the render
    /// thread. Both sockets authenticate with the same secret.
    pipeline: Arc<PipelineChannel>,
    reconnects: u32,
    transport_errors: u64,
    /// The shared completion page, when the guest mapped one and the host
    /// accepted its registration (transport kind 6).
    fence_page: Option<std::sync::Arc<GuestFencePage>>,
    /// The page path the session was configured with, re-registered after a
    /// reconnect (a new host session starts from a cleared page).
    fence_page_path: Option<std::path::PathBuf>,
    /// Texture handles registered with the host in this session.
    textures: BTreeSet<u64>,
    /// Sampler-state handles registered with the host in this session.
    samplers: BTreeSet<u64>,
    /// Present surfaces registered with the host in this session.
    surfaces: BTreeSet<u64>,
    /// Guest allocations registered with the host through kind 2.
    ///
    /// The host requires strictly increasing, never reused allocation ids, so
    /// the set is also the guest's record of what may still be named in a
    /// submission. Aliased and placed resources inside one allocation resolve
    /// to the same id and share the first registration.
    allocations: BTreeSet<u64>,
    /// The highest allocation id this session registered (0: none).
    last_allocation: u64,
    /// The highest pipeline ticket this session registered (0: none).
    last_pipeline_ticket: u64,
    /// Native pipeline ids returned by kind 129, by ticket.
    pipelines: std::collections::BTreeMap<u64, u64>,
    /// The host's bounded reason for the last refused kind 8 registration.
    ///
    /// Cleared by a later accepted registration. `None` for an older host that
    /// answers with the classic one-byte status.
    last_texture_refusal: Option<String>,
    /// Digest and generation of the title-memory map this session sent.
    ///
    /// `None` until the first map; reset by a reconnect (a new host session
    /// starts with no map, even though the transport's generation persists).
    title_map_sent: Option<(u64, u32)>,
}

impl WireV3Client {
    /// Connects to `endpoint` and authenticates with `secret` (32 bytes).
    pub fn connect(endpoint: &str, secret: &[u8]) -> Result<Self, TransportError> {
        Self::connect_with_timeout(endpoint, secret, DEFAULT_IO_TIMEOUT)
    }

    /// Connects and authenticates with an explicit bounded timeout.
    pub fn connect_with_timeout(
        endpoint: &str,
        secret: &[u8],
        timeout: Duration,
    ) -> Result<Self, TransportError> {
        Self::open(Endpoint::parse(endpoint)?, Secret::new(secret)?, timeout)
    }

    /// Connects from a [`LiveConfig`], if the environment provides one.
    pub fn from_env() -> Result<Option<Self>, TransportError> {
        match LiveConfig::from_env() {
            Some(config) => Ok(Some(config?.connect()?)),
            None => Ok(None),
        }
    }

    /// Connects with an explicit completion page path (tests and the
    /// launcher-free host), instead of the one the environment names.
    pub fn connect_with_fence_page(
        endpoint: &str,
        secret: &[u8],
        timeout: Duration,
        page: Option<std::path::PathBuf>,
    ) -> Result<Self, TransportError> {
        Self::open_with(
            Endpoint::parse(endpoint)?,
            Secret::new(secret)?,
            timeout,
            page,
        )
    }

    fn open(endpoint: Endpoint, secret: Secret, timeout: Duration) -> Result<Self, TransportError> {
        let page = crate::native_metal::fence_page_guest::page_path_from_env();
        Self::open_with(endpoint, secret, timeout, page)
    }

    fn open_with(
        endpoint: Endpoint,
        secret: Secret,
        timeout: Duration,
        page: Option<std::path::PathBuf>,
    ) -> Result<Self, TransportError> {
        if timeout.is_zero() {
            return Err(TransportError::Timeout {
                operation: "configure the transport",
                timeout,
            });
        }
        // The pipeline channel owns a second copy of the secret; each copy
        // zeroes itself on drop. It is not dialled here: the first kind 4
        // exchange opens it, so a host that refuses a second connection never
        // breaks rendering.
        let pipeline = Arc::new(PipelineChannel::new(
            endpoint.clone(),
            Secret::new(secret.bytes())?,
            timeout,
        ));
        // The translation connections are not dialled here either: a host that
        // refuses one never breaks rendering, and a run that never translates
        // a cold shader opens none.
        let shader = Arc::new(ShaderChannel::new(
            endpoint.clone(),
            Secret::new(secret.bytes())?,
            timeout,
        ));
        let mut client = Self {
            endpoint,
            secret,
            timeout,
            state: SessionState::Live,
            session_epoch: 1,
            next_wire_sequence: 1,
            tracked: VecDeque::new(),
            last_wire_sequence: None,
            texture_requests: std::collections::BTreeMap::new(),
            sampler_requests: std::collections::BTreeMap::new(),
            surface_requests: std::collections::BTreeMap::new(),
            allocation_requests: std::collections::BTreeMap::new(),
            replayed_registrations: 0,
            refused_replays: 0,
            stream: Arc::new(Mutex::new(None)),
            shader,
            pipeline,
            reconnects: 0,
            transport_errors: 0,
            fence_page: None,
            fence_page_path: page,
            textures: BTreeSet::new(),
            samplers: BTreeSet::new(),
            surfaces: BTreeSet::new(),
            allocations: BTreeSet::new(),
            last_allocation: 0,
            last_pipeline_ticket: 0,
            pipelines: std::collections::BTreeMap::new(),
            last_texture_refusal: None,
            title_map_sent: None,
        };
        let mut stream = client.handshake()?;
        client.register_fence_page(&mut stream, client.fence_page_path.clone());
        *client
            .stream
            .lock()
            .unwrap_or_else(|failure| failure.into_inner()) = Some(stream);
        Ok(client)
    }

    /// The socket lock, with a poisoned mutex recovered.
    fn stream_slot(&self) -> std::sync::MutexGuard<'_, Option<TcpStream>> {
        self.stream
            .lock()
            .unwrap_or_else(|failure| failure.into_inner())
    }

    /// Runs one frame exchange on the render socket while holding its lock.
    ///
    /// Holding the lock across the write and the read keeps the submission
    /// stream in step. Pipeline registration never takes this lock; it uses
    /// [`PipelineChannel`], so a slow translation cannot stall a submission.
    fn with_stream<T>(
        &self,
        exchange: impl FnOnce(&mut TcpStream) -> Result<T, TransportError>,
    ) -> Result<T, NativeQueueError> {
        let mut slot = self.stream_slot();
        let Some(stream) = slot.as_mut() else {
            return Err(NativeQueueError::Transport(
                TransportError::NotConnected.to_string(),
            ));
        };
        exchange(stream).map_err(|error| NativeQueueError::Transport(error.to_string()))
    }

    /// A handle that can send a version 3 pipeline request on the dedicated
    /// pipeline connection.
    ///
    /// The handle shares only the pipeline channel; it holds no registration
    /// state of the render session, so it is safe to keep on a pipeline worker
    /// thread while the render thread submits.
    pub fn pipeline_session(&self) -> PipelineTranslateSession {
        PipelineTranslateSession {
            channel: Arc::downgrade(&self.pipeline),
        }
    }

    /// A handle that can translate console shaders on the native ARM64 host
    /// (Cycle 61) over the dedicated translation connections.
    pub fn shader_translate_session(&self) -> ShaderTranslateSession {
        ShaderTranslateSession {
            channel: Arc::downgrade(&self.shader),
        }
    }

    /// Maps the given shared fence page and registers it (kind 6).
    ///
    /// A page that is absent, cannot be mapped, or is refused by the host
    /// stays `None`: the synchronous kind 5 reply remains the only completion
    /// signal, and `GetCompletedValue` never fabricates a value from an
    /// unregistered page.
    fn register_fence_page(&mut self, stream: &mut TcpStream, path: Option<std::path::PathBuf>) {
        let page = match path {
            Some(path) => GuestFencePage::open(path),
            None => GuestFencePage::from_env(),
        };
        let Some(page) = page else {
            return;
        };
        let mut payload = [0u8; FENCE_PAGE_REGISTER_PAYLOAD_LEN];
        payload
            .copy_from_slice(&crate::native_metal::fence_page_guest::FENCE_PAGE_LEN.to_le_bytes());
        let status = write_frame(
            stream,
            KIND_FENCE_PAGE,
            &payload,
            "register fence page",
            self.timeout,
        )
        .and_then(|()| {
            read_frame(
                stream,
                "register fence page",
                MAX_PAYLOAD_LEN as usize,
                self.timeout,
            )
        })
            .map(|(kind, payload)| (kind, payload));
        match status {
            Ok((KIND_ACK, payload)) if payload == [0] => {
                tracing::info!(path = %page.path().display(), "shared GPU completion page registered");
                self.fence_page = Some(std::sync::Arc::new(page));
            }
            other => {
                tracing::warn!(
                    ?other,
                    path = %page.path().display(),
                    "the shared GPU completion page was not registered; the kind 5 reply is the \
                     only completion signal"
                );
            }
        }
    }

    /// The endpoint this client dials.
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Whether a stream is open (a client is live until a failure closes it).
    pub fn is_connected(&self) -> bool {
        self.stream_slot().is_some()
    }

    /// Successful reconnects so far.
    pub fn reconnects(&self) -> u32 {
        self.reconnects
    }

    /// Transport failures observed so far (each one closed the stream).
    pub fn transport_errors(&self) -> u64 {
        self.transport_errors
    }

    /// Whether the session still carries submissions, or why it ended.
    pub fn session_state(&self) -> SessionState {
        self.state
    }

    /// The number of sessions this client has opened (1 after the connect).
    pub fn session_epoch(&self) -> u64 {
        self.session_epoch
    }

    /// The sequence the current session stamped on its last answered frame.
    ///
    /// This is the host's own numbering (it restarts at `1` with a new
    /// connection), which is what the shared completion page publishes; the
    /// fence path must use it, never the guest's process-wide sequence.
    pub fn last_wire_sequence(&self) -> Option<u32> {
        self.last_wire_sequence
    }

    /// The next sequence this session will stamp on a submission.
    pub fn next_wire_sequence(&self) -> u32 {
        self.next_wire_sequence
    }

    /// Registrations replayed on the current session so far.
    pub fn replayed_registrations(&self) -> u64 {
        self.replayed_registrations
    }

    /// Replayed registrations the host refused (dropped from the record).
    pub fn refused_replays(&self) -> u64 {
        self.refused_replays
    }

    /// Dials the host and performs the authenticated hello.
    ///
    /// The returned client is only constructed after the host acknowledged the
    /// secret with `KIND_ACK` and a zero status byte.
    fn handshake(&self) -> Result<TcpStream, TransportError> {
        authenticate(&self.endpoint, &self.secret, self.timeout)
    }

    /// Closes the current stream, if any, and opens a *new* session.
    ///
    /// Called by [`V3Sink::send`] after a transport failure, and exposed for
    /// the session owner. A new connection is a new host session, so the
    /// submission numbering restarts at `1`, the fence page is registered again
    /// (the host clears it), and every registration the session needs is
    /// replayed before its first submission. A failed reconnect leaves the
    /// client in its named terminal state and returns the explicit reason; it
    /// never claims a session it does not have.
    pub fn reconnect(&mut self) -> Result<(), TransportError> {
        match self.open_new_session() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.enter_session_lost(SESSION_LOST_RECONNECT);
                Err(error)
            }
        }
    }

    /// Opens one authenticated session and replays what it needs.
    fn open_new_session(&mut self) -> Result<(), TransportError> {
        self.close();
        let mut stream = self.handshake()?;
        // A new socket is a new host session: everything the host carried is
        // gone. The replay records stay; only the "registered in this session"
        // sets and the submission numbering start again.
        self.fence_page = None;
        self.textures.clear();
        self.samplers.clear();
        self.surfaces.clear();
        self.last_texture_refusal = None;
        self.title_map_sent = None;
        self.allocations.clear();
        self.last_allocation = 0;
        self.last_pipeline_ticket = 0;
        self.pipelines.clear();
        self.tracked.clear();
        self.next_wire_sequence = 1;
        self.last_wire_sequence = None;
        let page = self.fence_page_path.clone();
        self.register_fence_page(&mut stream, page);
        *self.stream_slot() = Some(stream);
        // Registrations first: the new session must know every handle the
        // frames it is about to accept name.
        self.replay_registrations()?;
        self.session_epoch = self.session_epoch.saturating_add(1);
        self.reconnects = self.reconnects.saturating_add(1);
        self.state = SessionState::Live;
        // The fence page starts at zero on the host, so the guest's fence
        // bookkeeping is rebased onto the new session's numbering.
        crate::native_metal::queue::note_session_restarted(self.session_epoch);
        Ok(())
    }

    /// Sends every registration a previous session accepted on this one.
    ///
    /// The payloads are the exact frames the first session sent, so the wire
    /// format does not change and the host accepts exactly what it accepted
    /// before. Allocations go first and ascending, because the host requires
    /// strictly increasing kind 2 ids. A registration the new host refuses is
    /// dropped from the replay record and counted, so it is neither retried on
    /// every reconnect nor reported as registered.
    fn replay_registrations(&mut self) -> Result<(), TransportError> {
        let to_transport = |error: NativeQueueError| TransportError::Protocol(error.to_string());
        let allocations: Vec<(u64, u64)> = self
            .allocation_requests
            .iter()
            .map(|(id, len)| (*id, *len))
            .collect();
        for (id, byte_len) in allocations {
            let mut payload = [0u8; REGISTER_PAYLOAD_LEN];
            payload[0..8].copy_from_slice(&id.to_le_bytes());
            payload[8..16].copy_from_slice(&byte_len.to_le_bytes());
            let status = self
                .registration(KIND_REGISTER, &payload, "replay allocation")
                .map_err(to_transport)?;
            if status == REGISTRATION_ACCEPTED {
                self.allocations.insert(id);
                self.last_allocation = id;
                self.replayed_registrations = self.replayed_registrations.saturating_add(1);
            } else {
                self.allocation_requests.remove(&id);
                self.note_refused_replay(id, "allocation");
            }
        }
        let textures: Vec<(u64, [u8; TEXTURE_REG_PAYLOAD_LEN_V2])> = self
            .texture_requests
            .iter()
            .map(|(id, payload)| (*id, *payload))
            .collect();
        for (id, payload) in textures {
            let (status, reason) = self
                .registration_reply(KIND_TEXTURE_REG, &payload, "replay texture")
                .map_err(to_transport)?;
            if status == REGISTRATION_ACCEPTED {
                self.textures.insert(id);
                self.replayed_registrations = self.replayed_registrations.saturating_add(1);
            } else {
                self.last_texture_refusal = reason;
                self.texture_requests.remove(&id);
                self.note_refused_replay(id, "texture");
            }
        }
        let samplers: Vec<(u64, [u8; SAMPLER_REG_PAYLOAD_LEN])> = self
            .sampler_requests
            .iter()
            .map(|(handle, payload)| (*handle, *payload))
            .collect();
        for (handle, payload) in samplers {
            let status = self
                .registration(KIND_SAMPLER_REG, &payload, "replay sampler")
                .map_err(to_transport)?;
            if status == REGISTRATION_ACCEPTED {
                self.samplers.insert(handle);
                self.replayed_registrations = self.replayed_registrations.saturating_add(1);
            } else {
                self.sampler_requests.remove(&handle);
                self.note_refused_replay(handle, "sampler");
            }
        }
        let surfaces: Vec<(u64, u64)> = self
            .surface_requests
            .iter()
            .map(|(surface, texture)| (*surface, *texture))
            .collect();
        for (surface, texture) in surfaces {
            let mut payload = [0u8; SURFACE_REG_PAYLOAD_LEN];
            payload[0..8].copy_from_slice(&surface.to_le_bytes());
            payload[8..16].copy_from_slice(&texture.to_le_bytes());
            let status = self
                .registration(KIND_SURFACE_REG, &payload, "replay surface")
                .map_err(to_transport)?;
            if status == REGISTRATION_ACCEPTED {
                self.surfaces.insert(surface);
                self.replayed_registrations = self.replayed_registrations.saturating_add(1);
            } else {
                self.surface_requests.remove(&surface);
                self.note_refused_replay(surface, "surface");
            }
        }
        if self.replayed_registrations != 0 || self.refused_replays != 0 {
            tracing::info!(
                epoch = self.session_epoch + 1,
                replayed = self.replayed_registrations,
                refused = self.refused_replays,
                "wire v3 session restarted: registrations replayed on the new session"
            );
        }
        Ok(())
    }

    /// Counts a registration the new session refused during the replay.
    fn note_refused_replay(&mut self, id: u64, class: &'static str) {
        self.refused_replays = self.refused_replays.saturating_add(1);
        crate::native_metal::telemetry::note_registration_failure();
        tracing::warn!(
            id = format_args!("{id:#x}"),
            class,
            "wire v3: the new session refused a replayed registration; it is dropped from the \
             replay record and its first use will be refused by name"
        );
    }

    /// Enters the named terminal state exactly once.
    ///
    /// The socket is closed so a later submission cannot touch it, and the
    /// process-wide session-loss counter moves once (never once per frame).
    fn enter_session_lost(&mut self, reason: &'static str) {
        if self.state.is_lost() {
            return;
        }
        self.state = SessionState::Lost { reason };
        self.close();
        crate::native_metal::telemetry::note_session_lost(reason);
    }

    /// The explicit error of a terminal session.
    fn session_lost_error(&self, reason: &'static str) -> NativeQueueError {
        NativeQueueError::Transport(TransportError::SessionLost { reason }.to_string())
    }

    /// Assigns the wire sequence of `guest` in the current session.
    ///
    /// A frame the session already carried keeps the sequence it was sent with,
    /// so a genuine duplicate is refused by the host instead of becoming a new
    /// submission. A frame from an earlier session (or one the guest numbered
    /// with a gap) takes the session's next number, which is exactly what makes
    /// the first frame after a reconnect sequence `1` again.
    fn assign_wire_sequence(&mut self, guest: u32) -> Result<u32, NativeQueueError> {
        if let Some(tracked) = self.tracked.iter().find(|tracked| tracked.guest == guest) {
            return Ok(tracked.wire);
        }
        let wire = self.next_wire_sequence;
        self.next_wire_sequence = wire.checked_add(1).ok_or_else(|| {
            NativeQueueError::Transport(
                "the session's submission sequence is exhausted".to_string(),
            )
        })?;
        if self.tracked.len() == MAX_TRACKED_SUBMISSIONS {
            self.tracked.pop_front();
        }
        self.tracked.push_back(TrackedSubmission { guest, wire });
        Ok(wire)
    }

    /// Closes the render socket and the pipeline socket. Later sends fail
    /// explicitly until `reconnect`.
    pub fn close(&mut self) {
        if let Some(stream) = self.stream_slot().take() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        self.pipeline.close();
        self.shader.close();
    }

    /// The host's published completion fence, when a shared page is mapped
    /// and registered.
    ///
    /// This is one `Ordering::Acquire` load of shared memory: no syscall, no
    /// IPC round trip and no blocking wait. `None` means the page is genuinely
    /// absent (no `VICTORY_METAL_FENCE_PAGE`/share directory, an unusable
    /// file, or a registration the host refused), not that completion is
    /// unknown.
    pub fn completed_fence(&self) -> Option<u64> {
        self.fence_page.as_deref().map(GuestFencePage::completed)
    }

    /// The shared completion page's submitted word, one atomic load.
    pub fn submitted_fence(&self) -> Option<u64> {
        self.fence_page.as_deref().map(GuestFencePage::submitted)
    }

    /// The mapped page, when one is registered.
    pub fn fence_page(&self) -> Option<&GuestFencePage> {
        self.fence_page.as_deref()
    }

    /// A shared handle to the mapped page, when one is registered.
    ///
    /// The fence poller keeps this handle so a `GetCompletedValue` or the
    /// completion watcher can read the completed word while another thread
    /// holds the session queue across a submission round trip (Cycle 76).
    pub fn fence_page_shared(&self) -> Option<std::sync::Arc<GuestFencePage>> {
        self.fence_page.clone()
    }

    /// Registers one host texture (transport kind 8) and returns whether the
    /// host accepted it.
    ///
    /// The codes are the stable kind 8 codes documented in `ipc_host`: a
    /// dimension (0 D1, 1 D2, 2 D2Array, 3 cube, 4 cube array, 5 D3), a
    /// format (0 Rgba8Unorm .. 8 Depth32FloatStencil8) and a usage (0
    /// sampled, 1 color attachment, 2 depth attachment, 3 UAV). A value
    /// outside them is refused by the host, which is surfaced here as
    /// `false`, never retried and never replaced by a fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn register_texture(
        &mut self,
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
        if id == 0 || generation == 0 {
            return Err(NativeQueueError::Refused(
                "texture registration needs a nonzero id and generation".to_string(),
            ));
        }
        if let Some(reason) = self.state.loss_reason() {
            // Never report an accepted registration for a session that cannot
            // carry it: the wrapper turns this into a concrete failure HRESULT.
            crate::native_metal::telemetry::note_registration_failure();
            return Err(self.session_lost_error(reason));
        }
        let mut payload = [0u8; TEXTURE_REG_PAYLOAD_LEN_V2];
        payload[0..8].copy_from_slice(&id.to_le_bytes());
        payload[8..12].copy_from_slice(&generation.to_le_bytes());
        payload[12] = dimension;
        payload[13] = format;
        payload[14] = usage;
        payload[15] = sample_count;
        payload[16..20].copy_from_slice(&width.to_le_bytes());
        payload[20..24].copy_from_slice(&height.to_le_bytes());
        payload[24..28].copy_from_slice(&depth.to_le_bytes());
        payload[28..30].copy_from_slice(&mip_levels.to_le_bytes());
        payload[30..32].copy_from_slice(&array_layers.to_le_bytes());
        payload[32] = TEXTURE_REG_WANT_REASON;
        let (status, reason) =
            self.registration_reply(KIND_TEXTURE_REG, &payload, "register texture")?;
        let accepted = status == REGISTRATION_ACCEPTED;
        if accepted {
            self.textures.insert(id);
            // The exact frame, kept for the next session's replay.
            self.texture_requests.insert(id, payload);
            self.last_texture_refusal = None;
        } else {
            self.last_texture_refusal = reason;
        }
        Ok(accepted)
    }

    /// Registers a texture handle as a present surface (transport kind 9).
    pub fn register_surface(
        &mut self,
        surface_id: u64,
        texture_id: u64,
    ) -> Result<bool, NativeQueueError> {
        if let Some(reason) = self.state.loss_reason() {
            crate::native_metal::telemetry::note_registration_failure();
            return Err(self.session_lost_error(reason));
        }
        let mut payload = [0u8; SURFACE_REG_PAYLOAD_LEN];
        payload[0..8].copy_from_slice(&surface_id.to_le_bytes());
        payload[8..16].copy_from_slice(&texture_id.to_le_bytes());
        let status = self.registration(KIND_SURFACE_REG, &payload, "register surface")?;
        let accepted = status == REGISTRATION_ACCEPTED;
        if accepted {
            self.surfaces.insert(surface_id);
            self.surface_requests.insert(surface_id, texture_id);
        }
        Ok(accepted)
    }

    /// Whether a texture handle was accepted by this session.
    ///
    /// A terminal session registers nothing, so it answers `false`: a caller
    /// that would otherwise reuse a stale "already registered" answer to skip a
    /// bind must ask the host again (and get the explicit failure) instead.
    pub fn texture_registered(&self, id: u64) -> bool {
        self.state.is_live() && self.textures.contains(&id)
    }

    /// Registers one reduced `MTLSamplerState` content (transport kind 10).
    ///
    /// The payload is `handle: u64 LE` followed by the five `u32` Metal codes
    /// of [`SamplerStateDesc`]. The caller derives the handle from the content
    /// (`native_metal::sampler::sampler_handle`), so the same descriptor is
    /// registered once and a second frame reuses the handle without a frame.
    /// A rejection is `Ok(false)`; the session stays open.
    pub fn register_sampler(
        &mut self,
        handle: u64,
        desc: &SamplerStateDesc,
    ) -> Result<bool, NativeQueueError> {
        if handle == 0 {
            return Err(NativeQueueError::Refused(
                "sampler registration needs a nonzero handle".to_string(),
            ));
        }
        if let Some(reason) = self.state.loss_reason() {
            crate::native_metal::telemetry::note_registration_failure();
            return Err(self.session_lost_error(reason));
        }
        if self.samplers.contains(&handle) {
            return Ok(true);
        }
        let mut payload = [0u8; SAMPLER_REG_PAYLOAD_LEN];
        payload[0..8].copy_from_slice(&handle.to_le_bytes());
        for (index, value) in [
            desc.min_filter,
            desc.mag_filter,
            desc.s_address_mode,
            desc.t_address_mode,
            desc.r_address_mode,
        ]
        .into_iter()
        .enumerate()
        {
            let at = 8 + index * 4;
            payload[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let status = self.registration(KIND_SAMPLER_REG, &payload, "register sampler")?;
        let accepted = status == REGISTRATION_ACCEPTED;
        if accepted {
            self.samplers.insert(handle);
            self.sampler_requests.insert(handle, payload);
        }
        Ok(accepted)
    }

    /// Whether a sampler handle was accepted by this session.
    pub fn sampler_registered(&self, handle: u64) -> bool {
        self.state.is_live() && self.samplers.contains(&handle)
    }

    /// Sampler registrations this session made.
    pub fn sampler_registrations(&self) -> usize {
        self.samplers.len()
    }

    /// Whether a present surface was accepted by this session.
    pub fn surface_registered(&self, id: u64) -> bool {
        self.state.is_live() && self.surfaces.contains(&id)
    }

    /// Registers one guest host-visible allocation (transport kind 2).
    ///
    /// The payload is exactly `allocation_id: u64 LE, byte_len: u64 LE`, the
    /// layout of `ipc_host::REGISTER_PAYLOAD_LEN`. `byte_len` must be the
    /// *whole* share file the id names: the host reopens
    /// `<share dir>/{id:016x}.bin` and refuses a mapping whose length differs,
    /// which also closes the session, so the caller derives it from the file
    /// and never guesses (see `native_metal::pso::share_allocation_len`).
    ///
    /// Registration is idempotent: an id this session already registered
    /// returns `Ok(true)` without touching the wire, which is what aliased and
    /// placed resources inside one allocation rely on.
    ///
    /// The host accepts only ids greater than every id it has seen, and a
    /// registration it refuses closes the session. An id at or below the last
    /// accepted one is therefore refused *locally* as an explicit error (the
    /// host has no kind 2 form that carries an arbitrary id), never sent.
    pub fn register_allocation(
        &mut self,
        allocation_id: u64,
        byte_len: u64,
    ) -> Result<bool, NativeQueueError> {
        if allocation_id == 0 {
            return Err(NativeQueueError::Refused(
                "buffer registration needs a nonzero allocation id".to_string(),
            ));
        }
        if byte_len == 0 {
            return Err(NativeQueueError::Refused(format!(
                "buffer registration for allocation {allocation_id} names no bytes"
            )));
        }
        if let Some(reason) = self.state.loss_reason() {
            crate::native_metal::telemetry::note_registration_failure();
            return Err(self.session_lost_error(reason));
        }
        if self.allocations.contains(&allocation_id) {
            return Ok(true);
        }
        if allocation_id <= self.last_allocation {
            return Err(NativeQueueError::Refused(format!(
                "allocation {allocation_id} is below the last host registration {}; the kind 2 \
                 form carries no arbitrary id, so the host cannot accept it",
                self.last_allocation
            )));
        }
        let mut payload = [0u8; REGISTER_PAYLOAD_LEN];
        payload[0..8].copy_from_slice(&allocation_id.to_le_bytes());
        payload[8..16].copy_from_slice(&byte_len.to_le_bytes());
        let status = self.registration(KIND_REGISTER, &payload, "register allocation")?;
        if status != REGISTRATION_ACCEPTED {
            return Err(NativeQueueError::Refused(format!(
                "the host refused allocation {allocation_id} with status {status}"
            )));
        }
        self.allocations.insert(allocation_id);
        self.allocation_requests.insert(allocation_id, byte_len);
        self.last_allocation = allocation_id;
        Ok(true)
    }

    /// Whether this session registered `allocation_id` with the host.
    pub fn allocation_registered(&self, allocation_id: u64) -> bool {
        self.state.is_live() && self.allocations.contains(&allocation_id)
    }

    /// The highest allocation id registered in this session (0: none).
    pub fn last_allocation(&self) -> u64 {
        self.last_allocation
    }

    /// Sends the guest's VA → share-allocation map (transport kind 11).
    ///
    /// The map is chunked to the transport's payload bound and sent only when
    /// its content changed since the last send in this session (or after a
    /// reconnect). Entries are the exact ranges the guest mapped; nothing is
    /// invented. A host refusal (status 1) leaves the session open and is
    /// returned as [`NativeQueueError::Refused`]; an older host that does not
    /// know the kind closes the session with an explicit unexpected-kind
    /// error, never a misread frame.
    pub fn send_title_memory_map(
        &mut self,
        generation: u32,
        ranges: &[victory_metal::title_map::Range],
    ) -> Result<bool, NativeQueueError> {
        let digest = title_map_digest(ranges);
        if self.title_map_sent.is_some_and(|(sent, _)| sent == digest) {
            return Ok(false);
        }
        let chunks = victory_metal::title_map::chunks(generation, ranges)
            .map_err(|error| NativeQueueError::Refused(error.to_string()))?;
        for chunk in chunks {
            let status = self.registration(KIND_TITLE_MAP, &chunk, "title map")?;
            if status != REGISTRATION_ACCEPTED {
                return Err(NativeQueueError::Refused(format!(
                    "the host refused a title-memory map chunk with status {status}"
                )));
            }
        }
        self.title_map_sent = Some((digest, generation));
        Ok(true)
    }

    /// Registers one precompiled library as a pipeline (transport kind 4).
    ///
    /// The payload is `ticket: u64 LE, entry_len: u16 LE, entry bytes`; the
    /// host maps the ticket to `<share dir>/{ticket:016x}.metallib` itself, so
    /// no path or library bytes cross the wire. The reply is kind 129: one
    /// status byte, then the native pipeline id.
    ///
    /// An explicit host rejection is [`NativeQueueError::Refused`] and leaves
    /// the session open. A malformed reply is a protocol error and closes it.
    /// Tickets must be nonzero and strictly increasing, exactly like the
    /// host's own ledger.
    pub fn register_pipeline(&mut self, ticket: u64, entry: &str) -> Result<u64, NativeQueueError> {
        if ticket == 0 {
            return Err(NativeQueueError::Refused(
                "pipeline registration needs a nonzero ticket".to_string(),
            ));
        }
        if ticket <= self.last_pipeline_ticket {
            return Err(NativeQueueError::Refused(format!(
                "pipeline ticket {ticket} is not greater than the last accepted ticket {}",
                self.last_pipeline_ticket
            )));
        }
        if !valid_pipeline_entry(entry) {
            return Err(NativeQueueError::Refused(format!(
                "pipeline entry `{entry}` is not a bounded ASCII Metal identifier"
            )));
        }
        let entry_len = u16::try_from(entry.len()).expect("entry length is bounded");
        let mut payload = Vec::with_capacity(PIPELINE_HEADER_LEN + entry.len());
        payload.extend_from_slice(&ticket.to_le_bytes());
        payload.extend_from_slice(&entry_len.to_le_bytes());
        payload.extend_from_slice(entry.as_bytes());

        let result = self.pipeline.exchange(&payload, "register pipeline");
        match result {
            Ok((KIND_PIPELINE_REPLY, reply)) => match (reply.first().copied(), reply.len()) {
                    (Some(PIPELINE_REPLY_OK), PIPELINE_REPLY_OK_LEN) => {
                    let id = u64::from_le_bytes(reply[1..].try_into().expect("eight bytes"));
                        if id == 0 {
                            return Err(NativeQueueError::Transport(
                                "the host answered pipeline registration with id zero".to_string(),
                            ));
                        }
                        self.last_pipeline_ticket = ticket;
                        self.pipelines.insert(ticket, id);
                        Ok(id)
                    }
                (Some(PIPELINE_REPLY_REJECTED), 1) => Err(NativeQueueError::Refused(format!(
                            "the host rejected pipeline ticket {ticket}; the reply was `{}`",
                            bounded_reply_preview(&reply)
                ))),
                    _ => Err(NativeQueueError::Transport(format!(
                        "malformed kind 129 reply of {} byte(s): `{}`",
                        reply.len(),
                        bounded_reply_preview(&reply)
                    ))),
            },
            Ok((actual, payload)) => {
                self.transport_errors = self.transport_errors.saturating_add(1);
                Err(NativeQueueError::Transport(format!(
                    "expected a kind {KIND_PIPELINE_REPLY} pipeline reply, got kind {actual} \
                     with `{}`",
                    bounded_reply_preview(&payload)
                )))
            }
            Err(error) => {
                self.transport_errors = self.transport_errors.saturating_add(1);
                Err(error)
            }
        }
    }

    /// Registers a multi-stage graphics, mesh or compute pipeline (kind 4 v2).
    ///
    /// `stages` is one `(wire stage, ticket, entry)` per shader; each ticket
    /// names the `{ticket:016x}.metallib` the caller already wrote. `state`,
    /// `abi` and `root_signature` are the encoded `PipelineState`, the `VAB1`
    /// per-stage ABI container and the raw root-signature bytes. Compute also
    /// accepts the v1 form; this method is the only way to express graphics and
    /// mesh.
    ///
    /// Tickets must be nonzero and strictly increasing, exactly like the host's
    /// ledger. The host validates every field and either registers the whole
    /// pipeline or answers one rejection byte; there is no partial pipeline.
    pub fn register_pipeline_v2(
        &mut self,
        kind: u8,
        stages: &[(u8, u64, &str)],
        state: &[u8],
        abi: &[u8],
        root_signature: &[u8],
    ) -> Result<u64, NativeQueueError> {
        if !matches!(
            kind,
            PIPELINE_KIND_COMPUTE | PIPELINE_KIND_GRAPHICS | PIPELINE_KIND_MESH
        ) {
            return Err(NativeQueueError::Refused(format!(
                "pipeline kind {kind} is not compute, graphics or mesh"
            )));
        }
        if stages.is_empty() || stages.len() > PIPELINE_V2_MAX_STAGES {
            return Err(NativeQueueError::Refused(format!(
                "pipeline registration needs 1..={PIPELINE_V2_MAX_STAGES} stages, got {}",
                stages.len()
            )));
        }
        if state.len() > MAX_PIPELINE_STATE_BYTES
            || abi.len() > MAX_PIPELINE_ABI_BYTES
            || root_signature.len() > MAX_ROOT_SIGNATURE_BYTES
        {
            return Err(NativeQueueError::Refused(
                "pipeline state, ABI or root signature exceeds its limit".to_string(),
            ));
        }
        let mut previous_ticket = self.last_pipeline_ticket;
        let mut seen = Vec::with_capacity(stages.len());
        for (stage, ticket, entry) in stages {
            if *ticket == 0 || *ticket <= previous_ticket {
                return Err(NativeQueueError::Refused(format!(
                    "pipeline ticket {ticket} is not greater than the last accepted ticket \
                     {previous_ticket}"
                )));
            }
            if !matches!(
                *stage,
                PIPELINE_STAGE_VERTEX
                    | PIPELINE_STAGE_PIXEL
                    | PIPELINE_STAGE_MESH
                    | PIPELINE_STAGE_OBJECT
                    | PIPELINE_STAGE_COMPUTE
            ) || seen.contains(stage)
            {
                return Err(NativeQueueError::Refused(format!(
                    "pipeline stage {stage} is unknown or repeated"
                )));
            }
            if !valid_pipeline_entry(entry) {
                return Err(NativeQueueError::Refused(format!(
                    "pipeline entry `{entry}` is not a bounded ASCII Metal identifier"
                )));
            }
            previous_ticket = *ticket;
            seen.push(*stage);
        }

        let mut payload = Vec::with_capacity(
            PIPELINE_V2_HEADER_LEN
                + stages
                    .iter()
                    .map(|(_, _, entry)| 11 + entry.len())
                    .sum::<usize>()
                + state.len()
                + abi.len()
                + root_signature.len(),
        );
        payload.extend_from_slice(&PIPELINE_FRAME_MAGIC);
        payload.push(PIPELINE_FRAME_VERSION_V2);
        payload.push(kind);
        payload.push(u8::try_from(stages.len()).expect("stage count is bounded"));
        payload.push(0);
        payload.extend_from_slice(
            &u32::try_from(state.len())
                .expect("state length is bounded")
                .to_le_bytes(),
        );
        payload.extend_from_slice(
            &u32::try_from(abi.len())
                .expect("ABI length is bounded")
                .to_le_bytes(),
        );
        payload.extend_from_slice(
            &u32::try_from(root_signature.len())
                .expect("root signature length is bounded")
                .to_le_bytes(),
        );
        payload.extend_from_slice(&0u32.to_le_bytes());
        for (stage, ticket, entry) in stages {
            payload.push(*stage);
            payload.extend_from_slice(&ticket.to_le_bytes());
            payload.extend_from_slice(
                &u16::try_from(entry.len())
                    .expect("entry length is bounded")
                    .to_le_bytes(),
            );
            payload.extend_from_slice(entry.as_bytes());
        }
        payload.extend_from_slice(state);
        payload.extend_from_slice(abi);
        payload.extend_from_slice(root_signature);
        if payload.len() > MAX_PAYLOAD_LEN as usize {
            return Err(NativeQueueError::Refused(format!(
                "pipeline registration is {} bytes, over the {MAX_PAYLOAD_LEN}-byte transport limit",
                payload.len()
            )));
        }

        let result = self.pipeline.exchange(&payload, "register pipeline v2");
        match result {
            Ok((KIND_PIPELINE_REPLY, reply)) => match (reply.first().copied(), reply.len()) {
                    (Some(PIPELINE_REPLY_OK), PIPELINE_REPLY_OK_LEN) => {
                    let id = u64::from_le_bytes(reply[1..].try_into().expect("eight bytes"));
                        if id == 0 {
                            return Err(NativeQueueError::Transport(
                                "the host answered pipeline registration with id zero".to_string(),
                            ));
                        }
                        self.last_pipeline_ticket = previous_ticket;
                        for (_, ticket, _) in stages {
                            self.pipelines.insert(*ticket, id);
                        }
                        Ok(id)
                    }
                    (Some(PIPELINE_REPLY_REJECTED), 1) => Err(NativeQueueError::Refused(format!(
                        "the host rejected the version 2 pipeline registration; the reply was `{}`",
                        bounded_reply_preview(&reply)
                    ))),
                    _ => Err(NativeQueueError::Transport(format!(
                        "malformed kind 129 reply of {} byte(s): `{}`",
                        reply.len(),
                        bounded_reply_preview(&reply)
                    ))),
            },
            Ok((actual, payload)) => {
                self.transport_errors = self.transport_errors.saturating_add(1);
                Err(NativeQueueError::Transport(format!(
                    "expected a kind {KIND_PIPELINE_REPLY} pipeline reply, got kind {actual} \
                     with `{}`",
                    bounded_reply_preview(&payload)
                )))
            }
            Err(error) => {
                self.transport_errors = self.transport_errors.saturating_add(1);
                Err(error)
            }
        }
    }

    /// Registers a pipeline whose DXIL stages the host translates itself
    /// (kind 4 version 3).
    ///
    /// The frame carries only share-relative `stages/<blake3>.bin` names, the
    /// wire stage codes, the entry points, the encoded `PipelineState` and an
    /// optional root-signature file name. The host owns the Rosetta
    /// `victory-irconverter --stdio` pool, derives the per-stage ABI from the
    /// converter reflection it receives and answers with the native id. A
    /// rejected frame answers status 1 and, unlike the older frames, an
    /// optional bounded UTF-8 reason.
    pub fn register_pipeline_v3(
        &self,
        kind: u8,
        stages: &[Vp3Stage<'_>],
        state: &[u8],
        root_signature_file: Option<&str>,
    ) -> Result<u64, NativeQueueError> {
        let payload = encode_pipeline_v3_request(kind, stages, state, root_signature_file)?;
        self.round_trip_pipeline_v3(&payload)
    }

    fn round_trip_pipeline_v3(&self, payload: &[u8]) -> Result<u64, NativeQueueError> {
        let result = self.pipeline.exchange(payload, "register pipeline v3");
        decode_pipeline_v3_reply(result)
    }

    /// The native pipeline id a ticket registered, if any.
    pub fn pipeline_registered(&self, ticket: u64) -> Option<u64> {
        self.pipelines.get(&ticket).copied()
    }

    /// The next ticket this session may use, so tickets never repeat.
    pub fn next_pipeline_ticket(&self) -> u64 {
        self.last_pipeline_ticket.saturating_add(1).max(1)
    }

    /// Native pipeline registrations this session made.
    pub fn pipeline_registrations(&self) -> usize {
        self.pipelines.len()
    }

    /// One registration request/acknowledgement pair on the open stream.
    fn registration(
        &mut self,
        kind: u8,
        payload: &[u8],
        operation: &'static str,
    ) -> Result<u8, NativeQueueError> {
        self.registration_reply(kind, payload, operation)
            .map(|(status, _)| status)
    }

    /// One registration request plus a reply that may append a bounded,
    /// length-prefixed refusal reason.
    ///
    /// A one-byte reply is the classic shape and decodes with no reason, so an
    /// older host keeps working. A malformed trailing reason decodes as empty
    /// rather than failing the registration.
    fn registration_reply(
        &mut self,
        kind: u8,
        payload: &[u8],
        operation: &'static str,
    ) -> Result<(u8, Option<String>), NativeQueueError> {
        let result = self.with_stream(|stream| {
            write_frame(stream, kind, payload, operation, self.timeout).and_then(|()| {
                read_frame(stream, operation, MAX_PAYLOAD_LEN as usize, self.timeout)
            })
        });
        match result {
            Ok((KIND_ACK, status)) if !status.is_empty() => {
                Ok((status[0], decode_registration_reason(&status[1..])))
            }
            Ok((actual, _)) => {
                self.close();
                Err(NativeQueueError::Transport(
                    TransportError::UnexpectedKind {
                        expected: KIND_ACK,
                        actual,
                    }
                    .to_string(),
                ))
            }
            Err(error) => {
                self.close();
                self.transport_errors = self.transport_errors.saturating_add(1);
                Err(error)
            }
        }
    }

    /// The host's bounded reason for the last refused texture registration.
    pub fn last_texture_refusal_reason(&self) -> Option<&str> {
        self.last_texture_refusal.as_deref()
    }

    /// Builds one kind 5 request from an encoded v3 submission.
    ///
    /// Everything the envelope needs is read from the frozen encoded layout,
    /// which [`encode_submission_v3`](victory_metal::wire_v3::encode_submission_v3)
    /// produced in this crate, so no submission is decoded again on the
    /// per-frame path. A frame that is not a well-formed submission is refused
    /// before the socket is touched.
    fn request(&self, bytes: &[u8]) -> Result<Request, NativeQueueError> {
        self.request_with_plan(bytes, None)
    }

    /// Frames one encoded submission and its optional encoded root-argument
    /// plan.
    ///
    /// The envelope's declared length stays exactly `bytes.len()`, so the host
    /// decodes the submission it always decoded; the plan is appended after it
    /// as `plan_len: u32 LE` followed by the plan bytes. A plan over the
    /// section's bound or a payload over the transport's bound is refused before
    /// anything is written.
    fn request_with_plan(
        &self,
        bytes: &[u8],
        plan: Option<&[u8]>,
    ) -> Result<Request, NativeQueueError> {
        let malformed = |why: &str| {
            NativeQueueError::Transport(
                TransportError::MalformedSubmission(why.to_string()).to_string(),
            )
        };
        if bytes.len() < V3_FRAME_HEADER_LEN + V3_LIST_BLOCK_LEN {
            return Err(malformed(
                "the frame is shorter than its header and list block",
            ));
        }
        if bytes[..MAGIC.len()] != MAGIC {
            return Err(malformed("the frame magic is not the wire magic"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != PROTOCOL_VERSION_V3 {
            return Err(malformed("the frame is not protocol version 3"));
        }
        let kind = u16::from_le_bytes([bytes[6], bytes[7]]);
        if kind != V3_KIND_SUBMISSION {
            return Err(malformed("the frame is not a submission"));
        }
        let sequence = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if sequence == 0 {
            return Err(malformed("the frame sequence is zero"));
        }
        let declared = usize::try_from(u32::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19],
        ]))
        .unwrap_or(usize::MAX);
        if declared != bytes.len() - V3_FRAME_HEADER_LEN {
            return Err(malformed(
                "the declared payload length does not match the frame",
            ));
        }
        if bytes.len() > MAX_SUBMISSION_V3_LEN {
            return Err(NativeQueueError::Transport(
                TransportError::FrameTooLarge {
                    length: bytes.len(),
                    limit: MAX_SUBMISSION_V3_LEN,
                }
                .to_string(),
            ));
        }
        let list_id = u64::from_le_bytes(
            bytes[V3_FRAME_HEADER_LEN..V3_FRAME_HEADER_LEN + 8]
                .try_into()
                .expect("eight bytes"),
        );

        if let Some(plan) = plan
            && (plan.is_empty() || plan.len() > victory_metal::root_arguments::MAX_ROOT_PLAN_LEN)
        {
            return Err(NativeQueueError::Plan(format!(
                "the root-argument plan carries {} bytes, over the {}-byte bound",
                plan.len(),
                victory_metal::root_arguments::MAX_ROOT_PLAN_LEN
            )));
        }
        let mut envelope = Vec::with_capacity(
            V3_REQUEST_HEADER_LEN + bytes.len() + plan.map_or(0, |plan| 4 + plan.len()),
        );
        envelope.extend_from_slice(&V3_REQUEST_MAGIC);
        envelope.extend_from_slice(&PROTOCOL_VERSION_V3.to_le_bytes());
        envelope.extend_from_slice(&sequence.to_le_bytes());
        envelope.extend_from_slice(&0u16.to_le_bytes());
        envelope.extend_from_slice(&u32::try_from(bytes.len()).unwrap_or(u32::MAX).to_le_bytes());
        envelope.extend_from_slice(bytes);
        if let Some(plan) = plan {
            envelope
                .extend_from_slice(&u32::try_from(plan.len()).unwrap_or(u32::MAX).to_le_bytes());
            envelope.extend_from_slice(plan);
        }
        if envelope.len() > MAX_PAYLOAD_LEN_V3 {
            return Err(NativeQueueError::Transport(
                TransportError::FrameTooLarge {
                    length: envelope.len(),
                    limit: MAX_PAYLOAD_LEN_V3,
                }
                .to_string(),
            ));
        }
        Ok(Request {
            envelope,
            sequence,
            guest_sequence: sequence,
            list_bound: list_id != 0,
        })
    }

    /// One request/reply round trip on the open stream.
    fn exchange(&mut self, request: &Request) -> Result<ReplyStatus, NativeQueueError> {
        let outcome = self.with_stream(|stream| Ok(self.round_trip(stream, request)))?;
        match outcome {
            Outcome::Status(status) => Ok(status),
            // The host answered a complete frame: the session is still in step,
            // so the stream stays open.
            Outcome::Refused(why) => Err(NativeQueueError::Refused(why)),
            Outcome::Broken(error) => {
                // The stream may be desynchronised: close it so the next send
                // must reconnect instead of reading a stale reply.
                self.close();
                self.transport_errors = self.transport_errors.saturating_add(1);
                Err(error)
            }
        }
    }

    fn round_trip(&self, stream: &mut TcpStream, request: &Request) -> Outcome {
        let broken =
            |error: TransportError| Outcome::Broken(NativeQueueError::Transport(error.to_string()));
        if let Err(source) = write_frame(
            stream,
            KIND_SUBMISSION_V3,
            &request.envelope,
            "submit",
            self.timeout,
        ) {
            return broken(source);
        }
        let (kind, payload) =
            match read_frame(stream, "submit", MAX_PAYLOAD_LEN as usize, self.timeout) {
                Ok(frame) => frame,
                Err(error) => return broken(error),
            };
        if kind != KIND_SUBMISSION_V3 {
            return broken(TransportError::UnexpectedKind {
                expected: KIND_SUBMISSION_V3,
                actual: kind,
            });
        }
        let reply = match decode_reply_with_reason(&payload) {
            Ok(reply) => reply,
            Err(error) => {
                return broken(TransportError::Protocol(format!(
                    "the reply is not a wire reply frame: {error}"
                )));
            }
        };
        if reply.sequence != request.sequence {
            return broken(TransportError::Protocol(format!(
                "the reply names sequence {} but {} was sent (guest sequence {})",
                reply.sequence, request.sequence, request.guest_sequence
            )));
        }
        match reply.status {
            ReplyStatus::Ok | ReplyStatus::AlreadyExecuted => Outcome::Status(reply.status),
            other => {
                let mut message = format!(
                    "the host answered {other:?} for sequence {}",
                    reply.sequence
                );
                if let Some(reason) = reply.reason {
                    // The reason is the host's own diagnostic. It is bounded and
                    // sanitised once here, recorded in telemetry, and logged as
                    // the one stable line a boot log can be grepped for.
                    let record =
                        crate::native_metal::telemetry::note_host_error(reply.sequence, &reason);
                    tracing::error!(
                        "{}",
                        crate::native_metal::telemetry::host_error_line(
                            record.sequence,
                            &record.reason
                        )
                    );
                    message.push_str(": ");
                    message.push_str(&record.reason);
                }
                Outcome::Refused(message)
            }
        }
    }
}

/// Dials `endpoint` and performs the authenticated hello.
///
/// Used by both the render session and the dedicated pipeline channel; each
/// call opens one TCP connection and returns only after the host acknowledged
/// the secret. The secret is never logged.
fn authenticate(
    endpoint: &Endpoint,
    secret: &Secret,
    timeout: Duration,
) -> Result<TcpStream, TransportError> {
    let address = endpoint.address()?;
    let mut stream = TcpStream::connect_timeout(&address, timeout).map_err(|reason| {
        TransportError::Connect {
            endpoint: endpoint.to_string(),
            reason: reason.to_string(),
        }
    })?;
    stream
        .set_nodelay(true)
        .map_err(|source| io_error("configure the socket", timeout, source))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|source| io_error("configure the socket", timeout, source))?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|source| io_error("configure the socket", timeout, source))?;

    write_frame(
        &mut stream,
        KIND_AUTH,
        secret.bytes(),
        "authenticate",
        timeout,
    )?;
    let (kind, payload) = read_frame(
        &mut stream,
        "authenticate",
        MAX_PAYLOAD_LEN as usize,
        timeout,
    )?;
    if kind != KIND_ACK {
        return Err(TransportError::UnexpectedKind {
            expected: KIND_ACK,
            actual: kind,
        });
    }
    match payload.as_slice() {
        [0] => Ok(stream),
        [1] => Err(TransportError::Unauthenticated),
        other => Err(TransportError::Protocol(format!(
            "authentication acknowledgement carried {} bytes, expected one",
            other.len()
        ))),
    }
}

/// The dedicated pipeline-registration connections (ADR-041, ADR-182).
///
/// A bounded pool of lazily opened, cached, authenticated TCP connections, one
/// per guest thread that registers pipelines. A first bind reserves a slot from
/// the first [`FIRST_BIND_SOCKETS`] entries, so the several guest threads that
/// record command lists during one frame no longer serialize every host
/// translation on a single socket mutex; the speculative prewarm workers keep
/// their own slots above that range. A transport failure closes only that
/// socket; the render session stays connected.
///
/// Cycle 52: six workers. Boot #157 queued 8,305 pipelines in one loading
/// burst; two workers had registered 1,679 of them when a frame bound 152 of
/// the rest on one thread, serially, for 24.4 s of a 30.5 s watchdog frame.
pub(crate) const PREWARM_WORKERS: usize = 6;

/// Sockets owned by guest threads that bind a pipeline for the first time.
///
/// The Cycle 46 timeline measured five guest threads registering 337 pipelines
/// in one frame, with 66% of their registration time spent waiting for the one
/// slot-zero socket mutex. Five sockets match that fan-out; the host serves at
/// most eleven extra sessions beside the render session.
pub(crate) const FIRST_BIND_SOCKETS: usize = 5;

/// Async graphics first-bind workers (Cycle 79).
///
/// A graphics first bind hands its host round trip to one of these and
/// records a pending token. `c78-final` bound 121 cold pipelines serially in
/// one frame; an M4 Max compiles about 38 cold pipelines per second at
/// twelve-way concurrency against 5.5 serially, so eight urgent sockets beside
/// the first-bind range cover the host's compile cap without a guest-side
/// queue in front of it.
pub(crate) const ASYNC_BIND_WORKERS: usize = 8;

/// The first async-bind slot: after the first-bind and prewarm ranges.
pub(crate) const ASYNC_BIND_SOCKET_BASE: usize = FIRST_BIND_SOCKETS + PREWARM_WORKERS;

/// The socket count: first-bind slots first, then the prewarm workers, then
/// the async-bind workers.
pub(crate) const PIPELINE_SOCKETS: usize =
    FIRST_BIND_SOCKETS + PREWARM_WORKERS + ASYNC_BIND_WORKERS;

/// Dedicated host shader-translation connections (Cycle 61).
///
/// Each is one authenticated host session on its own TCP connection, served by
/// its own host thread, so up to this many console shaders translate at once on
/// the ARM64 cores. A translation never shares a socket (or a lock) with a
/// submission or a present: the render session keeps its own connection. The
/// host's `MAX_CONCURRENT_SESSIONS` must cover these beside its render and
/// pipeline sessions.
pub(crate) const SHADER_TRANSLATE_SOCKETS: usize = 8;

static NEXT_FIRST_BIND_SOCKET: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    // `usize::MAX` assigns a first-bind slot on first use. Prewarm workers set
    // their own slot, above the first-bind range, when the thread starts.
    pub(crate) static PIPELINE_WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// The pipeline socket this guest thread owns.
///
/// A thread keeps its slot for its lifetime, so consecutive registrations from
/// one thread reuse one authenticated connection while different threads stop
/// waiting on each other.
fn pipeline_socket() -> usize {
    PIPELINE_WORKER_SLOT.with(|slot| {
        let current = slot.get();
        if current != usize::MAX {
            return current;
        }
        let assigned = NEXT_FIRST_BIND_SOCKET.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                % FIRST_BIND_SOCKETS;
        slot.set(assigned);
        assigned
    })
}

#[cfg(all(windows, feature = "diagnostics"))]
thread_local! {
    // Cumulative time this guest thread spent waiting for its pipeline socket
    // mutex and inside one authenticated kind 4 round trip (Cycle 46 timeline).
    static PIPE_SLOT_WAIT_US: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PIPE_ROUND_TRIP_US: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Cumulative per-thread pipeline transport time as `(slot mutex wait, round
/// trip)`, both in microseconds. Diagnostics builds only.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn pipeline_timing() -> (u64, u64) {
    (
        PIPE_SLOT_WAIT_US.with(std::cell::Cell::get),
        PIPE_ROUND_TRIP_US.with(std::cell::Cell::get),
    )
}

struct PipelineChannel {
    endpoint: Endpoint,
    secret: Secret,
    timeout: Duration,
    streams: [Mutex<Option<TcpStream>>; PIPELINE_SOCKETS],
}

impl PipelineChannel {
    fn new(endpoint: Endpoint, secret: Secret, timeout: Duration) -> Self {
        Self {
            endpoint,
            secret,
            timeout,
            streams: std::array::from_fn(|_| Mutex::new(None)),
        }
    }

    /// One atomic kind 4 request/reply transaction on a pipeline socket.
    fn exchange(
        &self,
        payload: &[u8],
        operation: &'static str,
    ) -> Result<(u8, Vec<u8>), NativeQueueError> {
        let index = pipeline_socket();
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let mut slot = self.streams[index]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        #[cfg(all(windows, feature = "diagnostics"))]
        let slot_wait = started.elapsed();
        if slot.is_none() {
            let stream = authenticate(&self.endpoint, &self.secret, self.timeout)
                .map_err(|error| NativeQueueError::Transport(error.to_string()))?;
            *slot = Some(stream);
        }
        let stream = slot.as_mut().expect("the pipeline socket was just opened");
        let result = write_frame(stream, KIND_PIPELINE, payload, operation, self.timeout)
            .and_then(|()| read_frame(stream, operation, MAX_PAYLOAD_LEN as usize, self.timeout));
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            let waited_us: u64 = slot_wait.as_micros().try_into().unwrap_or(u64::MAX);
            let round_trip_us: u64 = started
                .elapsed()
                .saturating_sub(slot_wait)
                .as_micros()
                .try_into()
                .unwrap_or(u64::MAX);
            PIPE_SLOT_WAIT_US.with(|cell| cell.set(cell.get().saturating_add(waited_us)));
            PIPE_ROUND_TRIP_US.with(|cell| cell.set(cell.get().saturating_add(round_trip_us)));
        }
        match result {
            Ok(frame) => Ok(frame),
            Err(error) => {
                // This socket may be desynchronised; drop it and let the next
                // pipeline exchange authenticate a fresh one. The render
                // session is untouched.
                if let Some(stream) = slot.take() {
                    let _ = stream.shutdown(Shutdown::Both);
                }
                Err(NativeQueueError::Transport(error.to_string()))
            }
        }
    }

    /// Closes all open pipeline sockets.
    fn close(&self) {
        for slot in &self.streams {
            if let Some(stream) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
    }
}

/// The dedicated host shader-translation connections (Cycle 61).
///
/// One authenticated connection per guest translation worker, opened lazily and
/// kept for the session. The guest's translation pool owns one worker per slot,
/// so a job never waits for another job's socket: `n` workers mean `n`
/// translations in flight, the queue never holds the translation itself.
struct ShaderChannel {
    endpoint: Endpoint,
    secret: Secret,
    /// Bound of the control plane: connect and the authenticated hello.
    timeout: Duration,
    /// Bound of one kind 12 translation exchange, which is bulk compute rather
    /// than a control round trip. It is the pool's own
    /// [`SHADER_TRANSLATE_TIMEOUT`], so the pool's wait never outlives (nor is
    /// outlived by) the socket it sends on.
    translation_timeout: Duration,
    streams: [Mutex<Option<TcpStream>>; SHADER_TRANSLATE_SOCKETS],
}

impl ShaderChannel {
    /// The live channel: the control plane uses `timeout`, a translation its
    /// own [`SHADER_TRANSLATE_TIMEOUT`].
    fn new(endpoint: Endpoint, secret: Secret, timeout: Duration) -> Self {
        Self::with_translation_timeout(endpoint, secret, timeout, SHADER_TRANSLATE_TIMEOUT)
    }

    /// The same channel with an explicit translation bound, so a test observes
    /// a wedged host in test time instead of after the production 120 s.
    fn with_translation_timeout(
        endpoint: Endpoint,
        secret: Secret,
        timeout: Duration,
        translation_timeout: Duration,
    ) -> Self {
        Self {
            endpoint,
            secret,
            timeout,
            translation_timeout,
            streams: std::array::from_fn(|_| Mutex::new(None)),
        }
    }

    /// One kind 12 request/reply transaction on `slot`'s connection: the
    /// request bytes, then exactly one kind 130 reply payload.
    fn exchange(&self, slot: usize, payload: &[u8]) -> Result<Vec<u8>, NativeQueueError> {
        let Some(stream) = self.streams.get(slot) else {
            return Err(NativeQueueError::Transport(format!(
                "shader translation slot {slot} is outside the {SHADER_TRANSLATE_SOCKETS} \
                 connections"
            )));
        };
        let mut slot = stream.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            let opened = authenticate(&self.endpoint, &self.secret, self.timeout)
                .map_err(|error| NativeQueueError::Transport(error.to_string()))?;
            *slot = Some(opened);
        }
        let stream = slot.as_mut().expect("the connection was just opened");
        // `authenticate` bounded this socket by the control-plane timeout. A
        // translation is bulk compute, not a control round trip, so raise the
        // socket's own bound: a host that is busy for longer than one control
        // deadline still answers on this connection, and its translation is
        // counted as `offload=host` instead of being repeated in the guest.
        let result = stream
            .set_read_timeout(Some(self.translation_timeout))
            .and_then(|()| stream.set_write_timeout(Some(self.translation_timeout)))
            .map_err(|source| io_error("configure the socket", self.translation_timeout, source))
            .and_then(|()| {
                write_frame(
                    stream,
                    KIND_SHADER_TRANSLATE,
                    payload,
                    "translate shader",
                    self.translation_timeout,
                )
            })
            .and_then(|()| {
                read_frame(
                    stream,
                    "translate shader",
                    MAX_SHADER_TRANSLATE_LEN,
                    self.translation_timeout,
                )
            });
        match result {
            Ok((KIND_SHADER_TRANSLATE_REPLY, reply)) => Ok(reply),
            Ok((kind, _)) => Err(NativeQueueError::Transport(format!(
                "expected a kind {KIND_SHADER_TRANSLATE_REPLY} shader-translation reply, got kind \
                 {kind}"
            ))),
            Err(error) => {
                // This connection may be desynchronised: drop it and let the
                // next translation on this slot authenticate a fresh one. No
                // other slot and no render submission is affected.
                if let Some(stream) = slot.take() {
                    let _ = stream.shutdown(Shutdown::Both);
                }
                Err(NativeQueueError::Transport(error.to_string()))
            }
        }
    }

    /// Closes every open translation connection.
    fn close(&self) {
        for slot in &self.streams {
            if let Some(stream) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
    }
}

/// A borrowed view of the host's shader-translation connections (Cycle 61).
///
/// It holds a weak reference, like [`PipelineTranslateSession`]: when the
/// session client is dropped the handle upgrades only while the channel lives,
/// so a translation fails explicitly into the guest's local fallback instead of
/// keeping a dead connection alive.
#[derive(Clone)]
pub struct ShaderTranslateSession {
    channel: Weak<ShaderChannel>,
}

impl ShaderTranslateSession {
    /// One translation request on `slot`'s connection: the encoded request in,
    /// the host's encoded reply out.
    ///
    /// A transport failure is an error, never a refusal: the caller falls back
    /// to an in-guest translation, because a connection that broke says nothing
    /// about whether the container translates.
    pub fn translate(&self, slot: usize, request: &[u8]) -> Result<Vec<u8>, NativeQueueError> {
        let Some(channel) = self.channel.upgrade() else {
            return Err(NativeQueueError::Transport(
                TransportError::NotConnected.to_string(),
            ));
        };
        channel.exchange(slot, request)
    }
}

/// A translation handle to `endpoint` for tests: its own connections, opened
/// lazily and authenticated with `secret` exactly like a live session's.
#[cfg(test)]
pub(crate) fn test_shader_session(
    endpoint: &str,
    secret: &[u8],
) -> Result<ShaderTranslateSession, TransportError> {
    test_shader_session_with(endpoint, secret, Duration::from_secs(30), None)
}

/// [`test_shader_session`] with an explicit control-plane bound and, when
/// `translation_timeout` is given, an explicit kind 12 bound.
///
/// `None` builds the channel with [`ShaderChannel::new`], the constructor the
/// live guest session uses, so a test observes the production translation
/// bound. `Some` shortens it, so a test observes a wedged host in test time
/// rather than after the production 120 s.
#[cfg(test)]
pub(crate) fn test_shader_session_with(
    endpoint: &str,
    secret: &[u8],
    timeout: Duration,
    translation_timeout: Option<Duration>,
) -> Result<ShaderTranslateSession, TransportError> {
    let endpoint = Endpoint::parse(endpoint)?;
    let secret = Secret::new(secret)?;
    let secret = Secret::new(secret.bytes())?;
    let channel = Arc::new(match translation_timeout {
        None => ShaderChannel::new(endpoint, secret, timeout),
        Some(translation_timeout) => {
            ShaderChannel::with_translation_timeout(endpoint, secret, timeout, translation_timeout)
        }
    });
    // The handle is weak, like a live session's; the test keeps the channel
    // alive for the process so its connections outlive this call.
    let session = ShaderTranslateSession {
        channel: Arc::downgrade(&channel),
    };
    std::mem::forget(channel);
    Ok(session)
}

/// A bounded, printable preview of a reply payload.
///
/// The first [`MAX_PIPELINE_REJECTION_REASON`] bytes are shown, with line breaks
/// escaped and non-printable bytes written as `\xNN`, so a boot log says what
/// actually arrived instead of only its length. This is how a 1-byte rejection
/// becomes `\x01` and a wrong-magic reply shows its own text.
fn bounded_reply_preview(payload: &[u8]) -> String {
    let mut preview = String::with_capacity(payload.len().min(MAX_PIPELINE_REJECTION_REASON));
    for byte in payload.iter().take(MAX_PIPELINE_REJECTION_REASON) {
        match byte {
            b'\n' => preview.push_str("\\n"),
            b'\r' => preview.push_str("\\r"),
            b'\t' => preview.push_str("\\t"),
            b'\\' => preview.push_str("\\\\"),
            0x20..=0x7e => preview.push(char::from(*byte)),
            other => preview.push_str(&format!("\\x{other:02x}")),
        }
    }
    if payload.len() > MAX_PIPELINE_REJECTION_REASON {
        preview.push_str("...");
    }
    preview
}

/// Decodes one kind 129 reply to a version 3 pipeline request.
///
/// Status 0 carries the `u64` native id. Status 1 carries either the legacy
/// bare rejection byte or `reason_len u16` + at most
/// [`MAX_PIPELINE_REJECTION_REASON`] UTF-8 bytes, so a failed host translation
/// names its category without ever carrying a title path or shader bytes.
/// Every error carries a bounded preview of the reply payload (ADR-041), so a
/// future boot shows what the host actually sent rather than "1-byte".
fn decode_pipeline_v3_reply(
    result: Result<(u8, Vec<u8>), NativeQueueError>,
) -> Result<u64, NativeQueueError> {
    match result {
        Ok((KIND_PIPELINE_REPLY, reply)) => match (reply.first().copied(), reply.len()) {
            (Some(PIPELINE_REPLY_OK), PIPELINE_REPLY_OK_LEN) => {
                let id = u64::from_le_bytes(reply[1..].try_into().expect("eight bytes"));
                if id == 0 {
                    return Err(NativeQueueError::Transport(
                        "the host answered pipeline registration with id zero".to_string(),
                    ));
                }
                Ok(id)
            }
            (Some(PIPELINE_REPLY_REJECTED), 1) => Err(NativeQueueError::Refused(format!(
                "the host rejected the version 3 pipeline registration; the reply was `{}` \
                 (1 byte, not a VP3\\0 reason frame)",
                bounded_reply_preview(&reply)
            ))),
            (Some(PIPELINE_REPLY_REJECTED), len) if len >= 3 => {
                let reason_len = usize::from(u16::from_le_bytes(
                    reply[1..3].try_into().expect("two bytes"),
                ));
                if reason_len == 0
                    || reason_len > MAX_PIPELINE_REJECTION_REASON
                    || reply.len() != 3 + reason_len
                {
                    return Err(NativeQueueError::Transport(format!(
                        "malformed version 3 pipeline rejection of {} byte(s): `{}`",
                        reply.len(),
                        bounded_reply_preview(&reply)
                    )));
                }
                let reason = std::str::from_utf8(&reply[3..]).map_err(|_| {
                    NativeQueueError::Transport(format!(
                        "the version 3 pipeline rejection reason is not UTF-8: `{}`",
                        bounded_reply_preview(&reply)
                    ))
                })?;
                Err(NativeQueueError::Refused(reason.to_string()))
            }
            _ => Err(NativeQueueError::Transport(format!(
                "malformed kind 129 reply of {} byte(s): `{}`",
                reply.len(),
                bounded_reply_preview(&reply)
            ))),
        },
        Ok((actual, payload)) => Err(NativeQueueError::Transport(format!(
            "expected a kind {KIND_PIPELINE_REPLY} pipeline reply, got kind {actual} with `{}`",
            bounded_reply_preview(&payload)
        ))),
        Err(error) => Err(error),
    }
}

/// A borrowed view of the dedicated pipeline connection for host-side
/// translation.
///
/// It holds a weak reference: when the session client is dropped the handle
/// still upgrades only while the channel lives, so a registration fails
/// explicitly instead of keeping a dead connection alive.
#[derive(Clone)]
pub struct PipelineTranslateSession {
    channel: Weak<PipelineChannel>,
}

impl PipelineTranslateSession {
    /// Registers a pipeline whose stages the host translates (kind 4 version 3).
    pub fn register_pipeline_v3(
        &self,
        kind: u8,
        stages: &[Vp3Stage<'_>],
        state: &[u8],
        root_signature_file: Option<&str>,
    ) -> Result<u64, NativeQueueError> {
        let payload = encode_pipeline_v3_request(kind, stages, state, root_signature_file)?;
        let Some(channel) = self.channel.upgrade() else {
            return Err(NativeQueueError::Transport(
                TransportError::NotConnected.to_string(),
            ));
        };
        let result = channel.exchange(&payload, "register pipeline v3");
        decode_pipeline_v3_reply(result)
    }
}

/// The most recent session opened through [`LiveConfig`].
///
/// The queue owns the `WireV3Client`; a pipeline worker borrows this weak view
/// so host-side DXIL translation runs on the session's dedicated pipeline
/// connection (ADR-041). The render socket is never held by a translation.
static LIVE_PIPELINE_SESSION: Mutex<Option<PipelineTranslateSession>> = Mutex::new(None);

/// The most recent session's shader-translation connections (Cycle 61).
///
/// The guest's shader cache borrows this so a cold translation runs on the
/// ARM64 host instead of in the Win64 guest; `None` before a client connected,
/// which is the in-guest fallback (a run without the native host).
static LIVE_SHADER_SESSION: Mutex<Option<ShaderTranslateSession>> = Mutex::new(None);

/// The live session's shader-translation handle, when a client has connected.
pub fn live_shader_session() -> Option<ShaderTranslateSession> {
    LIVE_SHADER_SESSION
        .lock()
        .unwrap_or_else(|failure| failure.into_inner())
        .clone()
}

fn publish_live_shader_session(session: ShaderTranslateSession) {
    *LIVE_SHADER_SESSION
        .lock()
        .unwrap_or_else(|failure| failure.into_inner()) = Some(session);
}

/// The live session a pipeline worker may use, when a client has connected.
pub fn live_pipeline_session() -> Option<PipelineTranslateSession> {
    LIVE_PIPELINE_SESSION
        .lock()
        .unwrap_or_else(|failure| failure.into_inner())
        .clone()
}

fn publish_live_pipeline_session(session: PipelineTranslateSession) {
    *LIVE_PIPELINE_SESSION
        .lock()
        .unwrap_or_else(|failure| failure.into_inner()) = Some(session);
}

impl V3Sink for WireV3Client {
    /// Carries one encoded submission and reads exactly one reply frame.
    ///
    /// The frame is stamped with the session's own sequence first (a new
    /// session numbers from `1`). One transport failure is followed by one
    /// reconnect and, for a list-bound submission, one re-send; any failure
    /// after that enters the named terminal state (see the module docs). A host
    /// refusal is surfaced as [`NativeQueueError::Refused`] and never retried.
    fn send(&mut self, bytes: &[u8]) -> Result<ReplyStatus, NativeQueueError> {
        self.send_with_plan(bytes, None)
    }

    /// Carries one encoded submission with its encoded root-argument plan.
    ///
    /// The plan is the optional trailing section of the same kind 5 request; the
    /// retry, refusal and reply rules are exactly those of [`Self::send`].
    fn send_with_plan(
        &mut self,
        bytes: &[u8],
        plan: Option<&[u8]>,
    ) -> Result<ReplyStatus, NativeQueueError> {
        // A terminal session never dials the host again: the caller sees the
        // same named state every frame instead of a reconnect per frame.
        if let Some(reason) = self.state.loss_reason() {
            return Err(self.session_lost_error(reason));
        }
        let mut request = self.request_with_plan(bytes, plan)?;
        let guest = request.sequence;
        let wire = self.assign_wire_sequence(guest)?;
        request.stamp_sequence(wire);
        match self.exchange(&request) {
            Ok(status) => {
                self.last_wire_sequence = Some(wire);
                Ok(status)
            }
            Err(NativeQueueError::Transport(first)) => {
                // One bounded reconnect, whatever the frame is: a session that
                // cannot be re-established is terminal, so the next frame does
                // not try again.
                if let Err(error) = self.reconnect() {
                    return Err(NativeQueueError::Transport(format!(
                        "{first}; frame {guest} could not be carried after the one reconnect \
                         attempt failed: {error}; the session is lost \
                         ({SESSION_LOST_RECONNECT}) and no further submission is attempted"
                    )));
                }
                if !request.list_bound {
                    return Err(NativeQueueError::Transport(format!(
                        "{first}; frame {guest} names no list identity, so the host cannot \
                         deduplicate a replay and it is not re-sent; the session was \
                         re-established as epoch {}",
                        self.session_epoch
                    )));
                }
                // The re-sent frame belongs to the new session: it takes that
                // session's first sequence, exactly as the host expects.
                let wire = self.assign_wire_sequence(guest)?;
                request.stamp_sequence(wire);
                match self.exchange(&request) {
                    Ok(status) => {
                        self.last_wire_sequence = Some(wire);
                        Ok(status)
                    }
                    // The host answered the frame: the session is in step and a
                    // refusal is an ordinary reply, not a transport failure.
                    Err(NativeQueueError::Refused(reason)) => {
                        Err(NativeQueueError::Refused(reason))
                    }
                    Err(second) => {
                        self.enter_session_lost(SESSION_LOST_RETRY);
                        Err(NativeQueueError::Transport(format!(
                            "{first}; one reconnect did not restore the session for frame \
                             {guest}: {second}; the session is lost ({SESSION_LOST_RETRY}) and no \
                             further submission is attempted"
                        )))
                    }
                }
            }
            Err(other) => Err(other),
        }
    }

    /// The wire sequence the current session stamped on its last answer.
    fn last_wire_sequence(&self) -> Option<u32> {
        self.last_wire_sequence
    }

    /// The named reason the session can no longer carry a submission.
    fn terminal_reason(&self) -> Option<&'static str> {
        self.state.loss_reason()
    }
}

impl std::fmt::Debug for WireV3Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WireV3Client")
            .field("endpoint", &self.endpoint.to_string())
            .field("connected", &self.is_connected())
            .field("state", &self.state)
            .field("session_epoch", &self.session_epoch)
            .field("reconnects", &self.reconnects)
            .field("transport_errors", &self.transport_errors)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// One framed request, with the facts the retry policy needs.
struct Request {
    envelope: Vec<u8>,
    /// The session sequence the envelope currently carries.
    sequence: u32,
    /// The sequence the guest numbered the frame with before the session
    /// stamped its own (kept for the log line a refusal produces).
    guest_sequence: u32,
    /// Whether the submission names a list identity (only those are retried).
    list_bound: bool,
}

impl Request {
    /// Stamps the session's sequence into both sequence fields of the request.
    ///
    /// The `V3RQ` envelope carries the sequence twice (its own field and the
    /// inner frame's), and the host requires both to be the submission's own;
    /// only these four bytes change, so no frame is re-encoded.
    fn stamp_sequence(&mut self, sequence: u32) {
        self.envelope[V3_REQUEST_SEQUENCE_OFFSET..V3_REQUEST_SEQUENCE_OFFSET + 4]
            .copy_from_slice(&sequence.to_le_bytes());
        self.envelope[V3_INNER_SEQUENCE_OFFSET..V3_INNER_SEQUENCE_OFFSET + 4]
            .copy_from_slice(&sequence.to_le_bytes());
        self.sequence = sequence;
    }
}

/// How one round trip ended.
enum Outcome {
    /// The host answered with a completion status.
    Status(ReplyStatus),
    /// The host explicitly refused the submission (not a transport failure).
    Refused(String),
    /// The stream is unusable; the error is explicit.
    Broken(NativeQueueError),
}

/// Writes one transport envelope: one kind byte, a `u32` length, then payload.
fn write_frame(
    stream: &mut TcpStream,
    kind: u8,
    payload: &[u8],
    operation: &'static str,
    timeout: Duration,
) -> Result<(), TransportError> {
    let limit = match kind {
        KIND_SUBMISSION_V3 => MAX_PAYLOAD_LEN_V3,
        // A console container and its translated module do not fit the
        // render-frame bound.
        KIND_SHADER_TRANSLATE => MAX_SHADER_TRANSLATE_LEN,
        _ => MAX_PAYLOAD_LEN as usize,
    };
    if payload.len() > limit {
        return Err(TransportError::FrameTooLarge {
            length: payload.len(),
            limit,
        });
    }
    let length = u32::try_from(payload.len()).map_err(|_| TransportError::FrameTooLarge {
        length: payload.len(),
        limit,
    })?;
    let mut envelope = [0u8; ENVELOPE_LEN];
    envelope[0] = kind;
    envelope[1..].copy_from_slice(&length.to_le_bytes());
    stream
        .write_all(&envelope)
        .and_then(|()| stream.write_all(payload))
        .and_then(|()| stream.flush())
        .map_err(|source| io_error(operation, timeout, source))
}

/// Reads one transport envelope and its payload.
fn read_frame(
    stream: &mut TcpStream,
    operation: &'static str,
    limit: usize,
    timeout: Duration,
) -> Result<(u8, Vec<u8>), TransportError> {
    let mut envelope = [0u8; ENVELOPE_LEN];
    let mut filled = 0usize;
    while filled < ENVELOPE_LEN {
        match stream.read(&mut envelope[filled..]) {
            Ok(0) if filled == 0 => return Err(TransportError::Closed { operation }),
            Ok(0) => {
                return Err(TransportError::Protocol(
                    "the host closed inside a transport envelope".to_string(),
                ));
            }
            Ok(read) => filled += read,
            Err(source) if source.kind() == io::ErrorKind::Interrupted => {}
            Err(source) => return Err(io_error(operation, timeout, source)),
        }
    }
    let declared = usize::try_from(u32::from_le_bytes([
        envelope[1],
        envelope[2],
        envelope[3],
        envelope[4],
    ]))
    .unwrap_or(usize::MAX);
    if declared > limit {
        return Err(TransportError::FrameTooLarge {
            length: declared,
            limit,
        });
    }
    let mut payload = vec![0u8; declared];
    stream
        .read_exact(&mut payload)
        .map_err(|source| io_error(operation, timeout, source))?;
    Ok((envelope[0], payload))
}

fn io_error(operation: &'static str, timeout: Duration, source: io::Error) -> TransportError {
    match source.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
            TransportError::Timeout { operation, timeout }
        }
        _ => TransportError::Io {
            operation,
            reason: source.to_string(),
        },
    }
}

/// Decodes the optional refusal reason appended to a kind 8 acknowledgement.
///
/// The bytes are `u16 LE length` followed by UTF-8. A missing or truncated
/// reason decodes as `None`, so a one-byte classic reply and a malformed
/// extension both leave the status meaningful.
fn decode_registration_reason(bytes: &[u8]) -> Option<String> {
    let len = usize::from(u16::from_le_bytes([*bytes.first()?, *bytes.get(1)?]));
    let reason = bytes.get(2..2usize.checked_add(len)?)?;
    if reason.is_empty() {
        return None;
    }
    Some(String::from_utf8_lossy(reason).into_owned())
}

/// FNV-1a digest of a title-memory map's content, so a re-send only happens
/// when the map changed. Not a security hash.
fn title_map_digest(ranges: &[victory_metal::title_map::Range]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(&(ranges.len() as u64).to_le_bytes());
    for range in ranges {
        feed(&range.guest_address.to_le_bytes());
        feed(&range.allocation_id.to_le_bytes());
        feed(&range.byte_offset.to_le_bytes());
        feed(&range.length.to_le_bytes());
    }
    hash
}

#[cfg(test)]
mod tests {
    use std::io::{self, Read, Write};
    use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
    use std::sync::mpsc;
    use std::thread::{self, JoinHandle};

    use victory_metal::wire::{BufferBinding, Dispatch1d, ListIdentity, Reply};
    use victory_metal::wire_v3::{CommandV3, SubmissionV3, encode_submission_v3};

    use super::*;

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);
    const SECRET: [u8; SECRET_LEN] = [0x5a; SECRET_LEN];
    /// The guest's own sequence for a test frame. It is deliberately not `1`:
    /// a session numbers its frames itself from `1`, so this proves the frame
    /// is renumbered rather than carried verbatim.
    const SEQUENCE: u32 = 17;
    /// The first sequence of any host session (the host's own numbering).
    const WIRE_SEQUENCE: u32 = 1;

    /// An unmappable fence-page path. Passing it explicitly keeps a pipeline
    /// test from reading a `VICTORY_METAL_SHARE_DIR` a parallel test leaked into
    /// the process environment.
    fn no_fence_page() -> Option<std::path::PathBuf> {
        Some(std::path::PathBuf::from(
            "/nonexistent/victory-test/gpu-fence.v1.page",
        ))
    }

    /// A loopback listener for one test, bound to port 0.
    struct TestHost {
        port: u16,
        handle: Option<JoinHandle<()>>,
    }

    impl TestHost {
        fn spawn<F>(handler: F) -> Self
        where
            F: FnOnce(TcpListener) + Send + 'static,
        {
            let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
                .expect("bind loopback");
            let port = listener.local_addr().expect("listener address").port();
            let handle = thread::spawn(move || {
                listener.set_nonblocking(false).expect("blocking listener");
                handler(listener);
            });
            Self {
                port,
                handle: Some(handle),
            }
        }

        fn read_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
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

        /// Reads one frame, or `None` when the guest closed or timed out.
        fn try_read_frame(stream: &mut TcpStream) -> Option<(u8, Vec<u8>)> {
            let mut header = [0u8; ENVELOPE_LEN];
            let mut filled = 0usize;
            while filled < ENVELOPE_LEN {
                match stream.read(&mut header[filled..]) {
                    Ok(0) if filled == 0 => return None,
                    Ok(0) => panic!("the guest closed inside an envelope"),
                    Ok(read) => filled += read,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => return None,
                }
            }
            let length = u32::from_le_bytes(header[1..].try_into().expect("four bytes")) as usize;
            let mut payload = vec![0u8; length];
            stream.read_exact(&mut payload).ok()?;
            Some((header[0], payload))
        }

        fn write_frame(stream: &mut TcpStream, kind: u8, payload: &[u8]) {
            let length = u32::try_from(payload.len()).expect("payload fits u32");
            stream.write_all(&[kind]).expect("server kind");
            stream
                .write_all(&length.to_le_bytes())
                .expect("server length");
            stream.write_all(payload).expect("server payload");
            stream.flush().expect("server flush");
        }

        fn write_reply(stream: &mut TcpStream, sequence: u32, status: ReplyStatus) {
            let reply = victory_metal::wire::encode_reply(&Reply { sequence, status })
                .expect("reply encodes");
            Self::write_frame(stream, KIND_SUBMISSION_V3, &reply);
        }

        fn write_reply_with_reason(
            stream: &mut TcpStream,
            sequence: u32,
            status: ReplyStatus,
            reason: &str,
        ) {
            let reply = victory_metal::wire::encode_reply_with_reason(
                &Reply { sequence, status },
                Some(reason),
            )
            .expect("reply encodes");
            Self::write_frame(stream, KIND_SUBMISSION_V3, &reply);
        }

        fn endpoint(&self) -> String {
            format!("127.0.0.1:{}", self.port)
        }
    }

    impl Drop for TestHost {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn submission(sequence: u32, list_id: u64) -> SubmissionV3 {
        SubmissionV3 {
            sequence,
            list: (list_id != 0).then_some(ListIdentity {
                list_id,
                list_generation: 1,
            }),
            commands: vec![CommandV3::Dispatch1d(Dispatch1d {
                pipeline_id: 3,
                threads: 64,
                threads_per_group: 32,
                bindings: vec![BufferBinding {
                    allocation_id: 7,
                    generation: 1,
                    offset: 0,
                    length: 256,
                }],
            })],
        }
    }

    fn encoded(sequence: u32, list_id: u64) -> Vec<u8> {
        encode_submission_v3(&submission(sequence, list_id)).expect("canonical v3 encoding")
    }

    /// Configures one accepted peer and performs the authenticated hello.
    fn authenticate_accepted(mut stream: TcpStream) -> TcpStream {
        stream.set_nonblocking(false).expect("blocking stream");
        stream
            .set_read_timeout(Some(TEST_TIMEOUT))
            .expect("server read timeout");
        stream
            .set_write_timeout(Some(TEST_TIMEOUT))
            .expect("server write timeout");
        let (kind, payload) = TestHost::read_frame(&mut stream);
        assert_eq!(kind, KIND_AUTH, "the first frame must authenticate");
        assert_eq!(payload, &SECRET, "the hello must carry the exact secret");
        TestHost::write_frame(&mut stream, KIND_ACK, &[0]);
        stream
    }

    /// Accepts one peer, verifies the secret, acknowledges it and hands the
    /// stream to `serve`.
    fn accept_authenticated(listener: &TcpListener, _secret: &[u8; SECRET_LEN]) -> TcpStream {
        let (stream, _) = listener.accept().expect("accept the guest");
        authenticate_accepted(stream)
    }

    /// [`accept_authenticated`] on a nonblocking listener, so a missing second
    /// connection fails the test instead of blocking forever.
    fn accept_authenticated_bounded(listener: &TcpListener) -> TcpStream {
        let deadline = std::time::Instant::now() + TEST_TIMEOUT;
        loop {
            match listener.accept() {
                Ok((stream, _)) => return authenticate_accepted(stream),
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "the client did not open the expected connection within {TEST_TIMEOUT:?}"
                    );
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("accept failed: {error}"),
            }
        }
    }

    #[test]
    fn an_authenticated_client_carries_one_v3_frame_and_reads_its_reply() {
        let (sender, receiver) = mpsc::channel::<(u8, SubmissionV3)>();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SUBMISSION_V3, "one kind 5 request");
            assert_eq!(
                &payload[..4],
                &V3_REQUEST_MAGIC,
                "the request starts with the V3RQ magic"
            );
            assert_eq!(
                u16::from_le_bytes([payload[4], payload[5]]),
                PROTOCOL_VERSION_V3
            );
            assert_eq!(
                u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]),
                WIRE_SEQUENCE,
                "the session numbers its own frames from 1, not with the guest's {SEQUENCE}"
            );
            assert_eq!(u16::from_le_bytes([payload[10], payload[11]]), 0);
            let declared =
                u32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]) as usize;
            assert_eq!(declared, payload.len() - V3_REQUEST_HEADER_LEN);
            let inner =
                victory_metal::wire_v3::decode_submission_v3(&payload[V3_REQUEST_HEADER_LEN..])
                    .expect("the host decodes the carried frame");
            assert_eq!(
                inner.sequence, WIRE_SEQUENCE,
                "both sequence fields of the envelope carry the session's number"
            );
            sender.send((kind, inner)).expect("report the request");
            TestHost::write_reply(&mut stream, WIRE_SEQUENCE, ReplyStatus::Ok);
            // The client keeps the connection open for the next frame.
            let mut byte = [0u8; 1];
            assert!(matches!(stream.read(&mut byte), Ok(0) | Err(_)));
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        assert!(client.is_connected());
        assert_eq!(client.reconnects(), 0);
        assert_eq!(client.transport_errors(), 0);
        assert_eq!(
            client.completed_fence(),
            None,
            "no shared fence page exists yet"
        );

        assert_eq!(
            client.send(&encoded(SEQUENCE, 100)),
            Ok(ReplyStatus::Ok),
            "the host's Ok reply is surfaced"
        );
        let (kind, carried) = receiver.recv().expect("the host saw the frame");
        assert_eq!(kind, KIND_SUBMISSION_V3);
        assert_eq!(
            carried,
            submission(WIRE_SEQUENCE, 100),
            "the guest sequence {SEQUENCE} was renumbered to the session's first"
        );
        assert_eq!(client.session_state(), SessionState::Live);
        assert_eq!(client.session_epoch(), 1);
        assert_eq!(client.last_wire_sequence(), Some(WIRE_SEQUENCE));
        assert_eq!(client.next_wire_sequence(), WIRE_SEQUENCE + 1);
        assert!(client.is_connected(), "a success keeps the one stream");
    }

    #[test]
    fn already_executed_is_surfaced_and_the_frame_is_not_resent() {
        let (sender, receiver) = mpsc::channel::<usize>();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            stream
                .set_read_timeout(Some(Duration::from_millis(500)))
                .expect("short server read timeout");
            let mut frames = 0usize;
            while let Some((kind, _payload)) = TestHost::try_read_frame(&mut stream) {
                assert_eq!(kind, KIND_SUBMISSION_V3);
                frames += 1;
                TestHost::write_reply(&mut stream, WIRE_SEQUENCE, ReplyStatus::AlreadyExecuted);
            }
            sender.send(frames).expect("report the frame count");
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        assert_eq!(
            client.send(&encoded(SEQUENCE, 100)),
            Ok(ReplyStatus::AlreadyExecuted)
        );
        assert_eq!(client.transport_errors(), 0, "a replay is not a failure");
        drop(client);
        assert_eq!(
            receiver.recv_timeout(TEST_TIMEOUT).expect("frame count"),
            1,
            "the replayed frame was sent exactly once"
        );
    }

    /// A Wire v3 error reply that carries a host reason is surfaced verbatim in
    /// the refusal error, recorded once in telemetry and formatted as the stable
    /// `METAL_HOST_ERROR` line.
    #[test]
    fn a_host_error_reason_reaches_the_guest_refusal_and_telemetry() {
        let reason = "Metal execution failed: target texture 640x360 was refused";
        let before = crate::native_metal::telemetry::host_error_count();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            TestHost::write_reply_with_reason(
                &mut stream,
                WIRE_SEQUENCE,
                ReplyStatus::ExecutionFailed,
                reason,
            );
            let mut byte = [0u8; 1];
            assert!(matches!(stream.read(&mut byte), Ok(0) | Err(_)));
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        let error = client
            .send(&encoded(SEQUENCE, 100))
            .expect_err("an ExecutionFailed reply is a refusal");
        let NativeQueueError::Refused(message) = &error else {
            panic!("expected a host refusal, got {error:?}");
        };
        assert!(message.contains(reason), "{message}");
        assert_eq!(
            crate::native_metal::telemetry::host_error_count(),
            before + 1,
            "the reason is counted once"
        );
        let record = crate::native_metal::telemetry::last_host_error().expect("last host error");
        assert_eq!(record.sequence, WIRE_SEQUENCE);
        assert_eq!(record.reason, reason);
        assert_eq!(
            crate::native_metal::telemetry::host_error_line(record.sequence, &record.reason),
            format!("METAL_HOST_ERROR sequence={WIRE_SEQUENCE} reason={reason}")
        );
        assert!(client.is_connected(), "a refusal keeps the one stream open");
    }

    /// A legacy reply with no trailer keeps the exact pre-ADR-035 refusal text
    /// and does not move the host-error telemetry.
    #[test]
    fn an_absent_reason_trailer_keeps_the_legacy_refusal_text() {
        let before = crate::native_metal::telemetry::host_error_count();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            TestHost::write_reply(&mut stream, WIRE_SEQUENCE, ReplyStatus::ExecutionFailed);
            let mut byte = [0u8; 1];
            assert!(matches!(stream.read(&mut byte), Ok(0) | Err(_)));
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        let error = client
            .send(&encoded(SEQUENCE, 100))
            .expect_err("an ExecutionFailed reply is a refusal");
        assert_eq!(
            error,
            NativeQueueError::Refused(format!(
                "the host answered ExecutionFailed for sequence {WIRE_SEQUENCE}"
            ))
        );
        assert_eq!(
            crate::native_metal::telemetry::host_error_count(),
            before,
            "an absent trailer must not be counted"
        );
    }

    /// The guest decoder accepts present and absent trailers and refuses an
    /// overlong one instead of guessing at it.
    #[test]
    fn a_v3_reply_reason_trailer_decodes_present_absent_and_oversized() {
        use victory_metal::wire::{
            MAX_REPLY_REASON_BYTES, REPLY_REASON_MAGIC, decode_reply_with_reason, encode_reply,
            encode_reply_with_reason,
        };

        let reply = Reply {
            sequence: SEQUENCE,
            status: ReplyStatus::ExecutionFailed,
        };

        let present = encode_reply_with_reason(&reply, Some("exact host text"))
            .expect("encode present trailer");
        let detail = decode_reply_with_reason(&present).expect("decode present trailer");
        assert_eq!(detail.reason.as_deref(), Some("exact host text"));

        let absent = encode_reply(&reply).expect("encode legacy reply");
        let detail = decode_reply_with_reason(&absent).expect("decode legacy reply");
        assert_eq!(detail.reason, None);

        let mut payload = Vec::new();
        payload.extend_from_slice(&2u16.to_le_bytes()); // ExecutionFailed
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(&REPLY_REASON_MAGIC);
        payload.extend_from_slice(&((MAX_REPLY_REASON_BYTES as u16) + 1).to_le_bytes());
        payload.extend(std::iter::repeat(b'x').take(MAX_REPLY_REASON_BYTES + 1));
        let mut oversized = Vec::new();
        oversized.extend_from_slice(&MAGIC);
        oversized.extend_from_slice(&2u16.to_le_bytes()); // protocol version
        oversized.extend_from_slice(&2u16.to_le_bytes()); // reply kind
        oversized.extend_from_slice(&SEQUENCE.to_le_bytes());
        oversized.extend_from_slice(&0u16.to_le_bytes());
        oversized.extend_from_slice(&0u16.to_le_bytes());
        oversized.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        oversized.extend_from_slice(&payload);
        assert!(
            decode_reply_with_reason(&oversized).is_err(),
            "an overlong trailer must be refused"
        );
    }

    #[test]
    fn a_texture_refusal_carries_the_host_reason_and_requests_it() {
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_TEXTURE_REG);
            assert_eq!(
                payload.len(),
                TEXTURE_REG_PAYLOAD_LEN_V2,
                "the guest advertises the reason extension"
            );
            assert_eq!(payload[TEXTURE_REG_PAYLOAD_LEN], TEXTURE_REG_WANT_REASON);

            let reason = b"invalid texture descriptor: multisampled textures cannot have mipmaps";
            let mut body = vec![1u8];
            body.extend_from_slice(&(reason.len() as u16).to_le_bytes());
            body.extend_from_slice(reason);
            TestHost::write_frame(&mut stream, KIND_ACK, &body);
            let _ = stream.shutdown(Shutdown::Both);
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("connect");
        let accepted = client
            .register_texture(0x1234, 1, 1, 0, 1, 1, 64, 64, 1, 1, 1)
            .expect("the extended reply decodes");
        assert!(!accepted);
        assert_eq!(
            client.last_texture_refusal_reason(),
            Some("invalid texture descriptor: multisampled textures cannot have mipmaps")
        );
    }

    #[test]
    fn a_classic_one_byte_texture_reply_still_decodes() {
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_TEXTURE_REG);
            TestHost::write_frame(&mut stream, KIND_ACK, &[0]);
            let _ = stream.shutdown(Shutdown::Both);
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("connect");
        let accepted = client
            .register_texture(0x1234, 1, 1, 0, 1, 1, 64, 64, 1, 1, 1)
            .expect("an older one-byte reply decodes");
        assert!(accepted);
        assert_eq!(client.last_texture_refusal_reason(), None);
    }

    #[test]
    fn a_missing_or_truncated_registration_reason_decodes_as_empty() {
        assert_eq!(decode_registration_reason(&[]), None);
        assert_eq!(decode_registration_reason(&[0]), None);
        assert_eq!(decode_registration_reason(&[0, 0]), None);
        assert_eq!(decode_registration_reason(&[4, 0, b'a']), None);
        assert_eq!(
            decode_registration_reason(&[2, 0, b'o', b'k']),
            Some("ok".to_string())
        );
    }

    #[test]
    fn a_wrong_secret_is_refused_without_an_open_session() {
        let host = TestHost::spawn(move |listener| {
            let (mut stream, _) = listener.accept().expect("accept the guest");
            stream
                .set_read_timeout(Some(TEST_TIMEOUT))
                .expect("server read timeout");
            let (kind, payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_AUTH);
            assert_ne!(payload, SECRET, "the test must send a different secret");
            TestHost::write_frame(&mut stream, KIND_ACK, &[1]);
            let _ = stream.shutdown(Shutdown::Both);
        });

        let wrong = [0x11u8; SECRET_LEN];
        let error = WireV3Client::connect_with_timeout(&host.endpoint(), &wrong, TEST_TIMEOUT)
            .expect_err("a wrong secret must not yield a client");
        assert_eq!(error, TransportError::Unauthenticated);
        let text = error.to_string();
        assert!(
            !text.contains("1111111111111111111111111111111111111111111111111111111111111111"),
            "the error must not carry the secret"
        );
    }

    #[test]
    fn a_dropped_connection_is_an_explicit_transport_error() {
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            // Drop the connection without a reply: the guest's read fails.
            let _ = stream.shutdown(Shutdown::Both);
            // The one reconnect is authenticated and then dropped too, so the
            // re-sent frame fails and the session becomes terminal.
            if let Ok((mut second, _)) = listener.accept() {
                let _ = second.set_read_timeout(Some(TEST_TIMEOUT));
                let (kind, _payload) = TestHost::read_frame(&mut second);
                assert_eq!(kind, KIND_AUTH, "the one reconnect authenticates");
                TestHost::write_frame(&mut second, KIND_ACK, &[0]);
                let _ = TestHost::read_frame(&mut second);
                let _ = second.shutdown(Shutdown::Both);
            }
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        let error = client
            .send(&encoded(SEQUENCE, 100))
            .expect_err("a lost reply is an explicit failure");
        let NativeQueueError::Transport(message) = &error else {
            panic!("expected a transport error, got {error:?}");
        };
        assert!(
            message.contains("session is lost (retry_failed)"),
            "the error names the terminal state: {message}"
        );
        assert_eq!(
            client.session_state().loss_reason(),
            Some(SESSION_LOST_RETRY),
            "one reconnect that does not restore the session ends it"
        );
        assert_eq!(client.reconnects(), 1, "exactly one reconnect per failure");
        assert!(!client.is_connected(), "a terminal session holds no stream");
        let again = client
            .send(&encoded(SEQUENCE + 1, 100))
            .expect_err("a lost session never succeeds silently");
        let NativeQueueError::Transport(again) = &again else {
            panic!("expected the terminal error, got {again:?}");
        };
        assert!(
            again.contains("session is lost (retry_failed)"),
            "every later frame reports the same named state: {again}"
        );
        assert_eq!(
            client.reconnects(),
            1,
            "no reconnect is attempted per frame"
        );
        assert!(!client.is_connected());
    }

    #[test]
    fn one_reconnect_restores_the_session_after_a_drop() {
        let host = TestHost::spawn(move |listener| {
            // First session: authenticate, then vanish without a reply.
            let mut first = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut first);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let _ = first.shutdown(Shutdown::Both);
            // Second session: the retry is answered, numbered from 1 again.
            let mut second = accept_authenticated(&listener, &SECRET);
            let (kind, payload) = TestHost::read_frame(&mut second);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let sequence = u32::from_le_bytes([payload[6], payload[7], payload[8], payload[9]]);
            assert_eq!(
                sequence, WIRE_SEQUENCE,
                "the new session's first submission is sequence 1, not the guest's {SEQUENCE}"
            );
            let inner =
                victory_metal::wire_v3::decode_submission_v3(&payload[V3_REQUEST_HEADER_LEN..])
                    .expect("the host decodes the re-sent frame");
            assert_eq!(inner.sequence, WIRE_SEQUENCE);
            TestHost::write_reply(&mut second, WIRE_SEQUENCE, ReplyStatus::Ok);
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        assert_eq!(client.send(&encoded(SEQUENCE, 100)), Ok(ReplyStatus::Ok));
        assert_eq!(client.reconnects(), 1);
        assert_eq!(client.session_epoch(), 2, "a reconnect opens a new session");
        assert_eq!(client.transport_errors(), 1);
        assert_eq!(client.last_wire_sequence(), Some(WIRE_SEQUENCE));
        assert!(client.is_connected());
    }

    /// The boot `c55-boot175long` failure: the one reconnect succeeded, the
    /// re-sent frame still carried the old session's sequence, the host closed
    /// the session on the mismatch, and every later frame reconnected again.
    /// A lost session is now one named terminal state, counted once.
    #[test]
    fn a_lost_session_is_terminal_and_is_counted_once() {
        let (count_sender, count_receiver) = mpsc::channel::<usize>();
        let host = TestHost::spawn(move |listener| {
            let mut first = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut first);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let _ = first.shutdown(Shutdown::Both);
            // The one reconnect is deterministically refused at authentication,
            // so the terminal state is reached without a timing race.
            let (mut second, _) = listener.accept().expect("the one reconnect");
            let _ = second.set_read_timeout(Some(Duration::from_millis(500)));
            let (kind, _payload) = TestHost::read_frame(&mut second);
            assert_eq!(kind, KIND_AUTH);
            TestHost::write_frame(&mut second, KIND_ACK, &[1]);
            // Any further connection would be the per-frame reconnect this
            // change removes.
            let _ = listener.set_nonblocking(true);
            thread::sleep(Duration::from_millis(200));
            let mut extra = 0usize;
            while let Ok((stream, _)) = listener.accept() {
                extra += 1;
                drop(stream);
            }
            count_sender.send(extra).expect("report extra connections");
        });

        let before = crate::native_metal::telemetry::session_losses();
        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        let error = client
            .send(&encoded(SEQUENCE, 100))
            .expect_err("a refused reconnect ends the session");
        let NativeQueueError::Transport(message) = &error else {
            panic!("expected a transport error, got {error:?}");
        };
        assert!(
            message.contains("session is lost (reconnect_refused)"),
            "the terminal reason is named: {message}"
        );
        assert_eq!(
            client.session_state().loss_reason(),
            Some(SESSION_LOST_RECONNECT)
        );
        assert_eq!(
            client.reconnects(),
            0,
            "the refused reconnect does not count"
        );
        assert_eq!(
            crate::native_metal::telemetry::session_losses(),
            before + 1,
            "the terminal state is published once"
        );
        for _ in 0..3 {
            let again = client
                .send(&encoded(SEQUENCE + 1, 100))
                .expect_err("a terminal session refuses every later frame");
            let NativeQueueError::Transport(again) = &again else {
                panic!("expected the terminal error, got {again:?}");
            };
            assert!(
                again.contains("session is lost (reconnect_refused)"),
                "{again}"
            );
        }
        assert_eq!(
            crate::native_metal::telemetry::session_losses(),
            before + 1,
            "a lost session is counted once, not once per frame"
        );
        assert_eq!(
            crate::native_metal::telemetry::last_session_loss(),
            Some(SESSION_LOST_RECONNECT)
        );
        drop(client);
        assert_eq!(
            count_receiver
                .recv_timeout(TEST_TIMEOUT)
                .expect("extra connection count"),
            0,
            "a terminal session never dials the host for a submission"
        );
    }

    #[test]
    fn a_list_less_submission_is_never_re_sent_after_a_drop() {
        let (sender, receiver) = mpsc::channel::<usize>();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SUBMISSION_V3);
            let _ = stream.shutdown(Shutdown::Both);
            // The one reconnect carries no frame: a list-less frame cannot be
            // deduplicated, so it is not re-sent.
            let frames = match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
                    match TestHost::try_read_frame(&mut stream) {
                        Some((kind, _)) if kind == KIND_AUTH => {
                            TestHost::write_frame(&mut stream, KIND_ACK, &[0]);
                            matches!(
                                TestHost::try_read_frame(&mut stream),
                                Some((KIND_SUBMISSION_V3, _))
                            )
                        }
                        _ => false,
                }
                }
                Err(_) => false,
            };
            sender
                .send(usize::from(frames))
                .expect("report the frame count");
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        let error = client
            .send(&encoded(SEQUENCE, 0))
            .expect_err("a list-less submission is not retried");
        let NativeQueueError::Transport(message) = &error else {
            panic!("expected a transport error, got {error:?}");
        };
        assert!(
            message.contains("no list identity"),
            "the error explains why no replay happened: {message}"
        );
        drop(client);
        assert_eq!(
            receiver.recv_timeout(TEST_TIMEOUT).expect("frame count"),
            0,
            "the host never saw a second session"
        );
    }

    #[test]
    fn bytes_that_are_not_an_encoded_submission_never_reach_the_socket() {
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            // Anything after the hello is a failure of this test.
            let mut byte = [0u8; 1];
            assert!(
                matches!(stream.read(&mut byte), Ok(0)),
                "no request must arrive"
            );
        });

        let mut client =
            WireV3Client::connect_with_timeout(&host.endpoint(), &SECRET, TEST_TIMEOUT)
                .expect("authenticated connect");
        for bad in [
            Vec::new(),
            b"VMWF".to_vec(),
            vec![0u8; V3_FRAME_HEADER_LEN + V3_LIST_BLOCK_LEN],
        ] {
            let error = client
                .send(&bad)
                .expect_err("a malformed frame is refused locally");
            assert!(
                matches!(error, NativeQueueError::Transport(_)),
                "unexpected error {error:?}"
            );
        }
        // A well-formed frame still goes through afterwards: nothing was
        // poisoned by the local refusals.
        assert!(client.is_connected());
        drop(client);
    }

    #[test]
    fn endpoints_are_parsed_and_restricted_to_loopback() {
        assert_eq!(
            Endpoint::parse("127.0.0.1:47654").expect("explicit port"),
            Endpoint {
                host: "127.0.0.1".to_string(),
                port: 47_654
            }
        );
        assert_eq!(
            Endpoint::parse("127.0.0.1").expect("default port"),
            Endpoint {
                host: "127.0.0.1".to_string(),
                port: DEFAULT_PORT
            }
        );
        assert_eq!(
            Endpoint::parse("[::1]:5000").expect("bracketed v6"),
            Endpoint {
                host: "::1".to_string(),
                port: 5000
            }
        );
        assert!(Endpoint::parse("localhost").is_ok());
        assert_eq!(
            Endpoint::parse("10.0.0.1:47654"),
            Err(TransportError::NotLoopback("10.0.0.1".to_string()))
        );
        assert!(matches!(
            Endpoint::parse(""),
            Err(TransportError::Endpoint(_))
        ));
        assert!(matches!(
            Endpoint::parse("127.0.0.1:0"),
            Err(TransportError::Endpoint(_))
        ));
        assert!(matches!(
            Endpoint::parse("127.0.0.1:99999"),
            Err(TransportError::Endpoint(_))
        ));
        assert_eq!(
            Endpoint::parse("127.0.0.1:1")
                .expect("explicit port 1")
                .to_string(),
            "127.0.0.1:1"
        );
    }

    #[test]
    fn the_secret_accepts_hex_or_raw_and_is_never_printed() {
        let hex = "5a".repeat(SECRET_LEN);
        assert_eq!(
            Secret::parse(&hex).expect("hex secret").bytes(),
            &SECRET,
            "64 hex characters are 32 bytes"
        );
        assert_eq!(
            Secret::parse(&"z".repeat(SECRET_LEN))
                .expect("raw secret")
                .bytes(),
            &[b'z'; SECRET_LEN],
            "32 characters are the raw secret"
        );
        assert!(Secret::parse("abc").is_err());
        assert_eq!(
            format!("{:?}", Secret::parse(&hex).expect("hex secret")),
            "Secret(<redacted>)"
        );
    }

    #[test]
    fn live_configuration_requires_both_variables() {
        assert!(LiveConfig::parse(None, Some("00")).is_none());
        assert!(LiveConfig::parse(Some("127.0.0.1:1"), None).is_none());
        assert!(LiveConfig::parse(Some("  "), Some("00")).is_none());
        let config = LiveConfig::parse(Some("127.0.0.1:47654"), Some(&"ab".repeat(SECRET_LEN)))
            .expect("both variables present")
            .expect("well-formed configuration");
        assert_eq!(config.endpoint().to_string(), "127.0.0.1:47654");
        assert!(matches!(
            LiveConfig::parse(Some("192.168.1.2:1"), Some(&"ab".repeat(SECRET_LEN)))
                .expect("both variables present"),
            Err(TransportError::NotLoopback(_))
        ));
    }

    fn secret_text() -> String {
        "ab".repeat(SECRET_LEN)
    }

    #[test]
    fn metal_backend_auto_connects_to_the_default_loopback_endpoint() {
        let secret = secret_text();
        let config = LiveConfig::resolve(None, Some(&secret), Some("metal"), None)
            .expect("a secret is configured")
            .expect("auto-connect resolves");
        assert_eq!(config.endpoint().to_string(), "127.0.0.1:47654");
        assert_eq!(config.connect_timeout(), AUTO_CONNECT_TIMEOUT);

        let config = LiveConfig::resolve(None, Some(&secret), Some("METAL"), Some("50123"))
            .expect("a secret is configured")
            .expect("auto-connect resolves");
        assert_eq!(config.endpoint().to_string(), "127.0.0.1:50123");
        assert_eq!(config.endpoint().port(), 50123);
    }

    #[test]
    fn an_explicit_endpoint_beats_backend_auto_connect() {
        let secret = secret_text();
        let config = LiveConfig::resolve(
            Some("127.0.0.1:1234"),
            Some(&secret),
            Some("metal"),
            Some("50123"),
        )
        .expect("a secret is configured")
        .expect("explicit endpoint resolves");
        assert_eq!(config.endpoint().to_string(), "127.0.0.1:1234");
        assert_eq!(config.connect_timeout(), DEFAULT_IO_TIMEOUT);
    }

    #[test]
    fn auto_connect_requires_the_metal_backend_and_a_secret() {
        let secret = secret_text();
        assert!(LiveConfig::resolve(None, Some(&secret), Some("d3d12"), None).is_none());
        assert!(LiveConfig::resolve(None, Some(&secret), None, None).is_none());
        assert!(LiveConfig::resolve(None, None, Some("metal"), None).is_none());
        assert!(LiveConfig::resolve(None, Some("  "), Some("metal"), None).is_none());
    }

    #[test]
    fn an_invalid_auto_connect_port_is_an_explicit_endpoint_error() {
        let secret = secret_text();
        for port in ["0", "65536", "abc"] {
            let error = LiveConfig::resolve(None, Some(&secret), Some("metal"), Some(port))
                .expect("a secret is configured")
                .expect_err("a bad port is not silently defaulted");
            let text = error.to_string();
            assert!(
                text.contains("VICTORY_METAL_PORT") || text.contains("not a port"),
                "the error names the port setting: {text}"
            );
            assert!(!text.contains("abab"), "the secret is not named: {text}");
        }
    }

    #[test]
    fn a_failed_auto_connect_names_the_implicit_endpoint() {
        // Bind and drop so the port is almost certainly free.
        let port = {
            let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
                .expect("bind loopback");
            listener.local_addr().expect("address").port()
        };
        let secret = secret_text();
        let config =
            LiveConfig::resolve(None, Some(&secret), Some("metal"), Some(&port.to_string()))
                .expect("a secret is configured")
                .expect("auto-connect resolves");
        assert_eq!(config.connect_timeout(), AUTO_CONNECT_TIMEOUT);
        let error = config
            .connect()
            .expect_err("nothing listens on the closed port");
        let text = error.to_string();
        assert!(
            text.contains(&format!("127.0.0.1:{port}")),
            "the implicit endpoint is named: {text}"
        );
        assert!(!text.contains("abab"), "the secret is not named: {text}");
    }

    #[test]
    fn a_failed_connect_names_the_endpoint_and_not_the_secret() {
        // Bind and drop, so the port is almost certainly free.
        let port = {
            let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
                .expect("bind loopback");
            listener.local_addr().expect("address").port()
        };
        let endpoint = format!("127.0.0.1:{port}");
        let error =
            WireV3Client::connect_with_timeout(&endpoint, &SECRET, Duration::from_millis(250))
                .expect_err("nothing listens on the closed port");
        let text = error.to_string();
        assert!(text.contains(&endpoint), "the endpoint is named: {text}");
        assert!(!text.contains("5a"), "the secret is not named: {text}");
    }

    /// A kind 2 registration is `id: u64 LE, byte_len: u64 LE`; a repeat of an
    /// id already accepted sends nothing, and an id that would not increase is
    /// refused locally instead of closing the host's session.
    #[test]
    fn buffer_registration_is_idempotent_and_ascending() {
        let (sender, receiver) = mpsc::channel::<Vec<(u64, u64)>>();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let mut seen = Vec::new();
            while let Some((kind, payload)) = TestHost::try_read_frame(&mut stream) {
                assert_eq!(kind, KIND_REGISTER, "only kind 2 frames are expected");
                assert_eq!(payload.len(), REGISTER_PAYLOAD_LEN);
                let id = u64::from_le_bytes(payload[0..8].try_into().expect("eight bytes"));
                let len = u64::from_le_bytes(payload[8..16].try_into().expect("eight bytes"));
                seen.push((id, len));
                TestHost::write_frame(&mut stream, KIND_ACK, &[0]);
            }
            sender.send(seen).expect("report the frames");
        });

        let mut client =
            WireV3Client::connect_with_fence_page(&host.endpoint(), &SECRET, TEST_TIMEOUT, None)
                .expect("authenticated connect");
        assert_eq!(client.register_allocation(3, 4096), Ok(true));
        assert_eq!(
            client.register_allocation(3, 4096),
            Ok(true),
            "a repeated range is idempotent"
        );
        assert_eq!(client.register_allocation(5, 8192), Ok(true));
        assert_eq!(client.register_allocation(5, 8192), Ok(true));
        let refused = client
            .register_allocation(4, 1024)
            .expect_err("an id below the last accepted one cannot be sent");
        assert!(matches!(refused, NativeQueueError::Refused(_)));
        assert!(client.allocation_registered(5));
        assert!(!client.allocation_registered(4));
        assert_eq!(client.last_allocation(), 5);
        drop(client);
        assert_eq!(
            receiver.recv_timeout(TEST_TIMEOUT).expect("frame list"),
            vec![(3, 4096), (5, 8192)],
            "two frames, ascending, and nothing for the repeats"
        );
    }

    /// A kind 4 frame is `ticket: u64 LE, entry_len: u16 LE, entry`; the host
    /// answers kind 129 with one status byte and the native pipeline id. Since
    /// ADR-041 every kind 4 exchange runs on the dedicated pipeline connection,
    /// so the fake host authenticates the render peer and then the pipeline peer.
    #[test]
    fn pipeline_registration_round_trips_kind_4_and_129() {
        let (sender, receiver) = mpsc::channel::<Vec<(u64, String)>>();
        let host = TestHost::spawn(move |listener| {
            let _render = accept_authenticated(&listener, &SECRET);
            let mut stream = accept_authenticated(&listener, &SECRET);
            let mut seen = Vec::new();
            for id in [0x51u64, 0x52] {
                let (kind, payload) = TestHost::read_frame(&mut stream);
                assert_eq!(kind, KIND_PIPELINE, "one kind 4 request per PSO");
                assert_eq!(payload.len(), PIPELINE_HEADER_LEN + 4);
                let ticket = u64::from_le_bytes(payload[0..8].try_into().expect("eight bytes"));
                let entry_len = u16::from_le_bytes(payload[8..10].try_into().expect("two bytes"));
                assert_eq!(usize::from(entry_len), payload.len() - PIPELINE_HEADER_LEN);
                let entry = String::from_utf8(payload[PIPELINE_HEADER_LEN..].to_vec())
                    .expect("an ASCII entry");
                seen.push((ticket, entry));
                let mut reply = vec![PIPELINE_REPLY_OK];
                reply.extend_from_slice(&id.to_le_bytes());
                TestHost::write_frame(&mut stream, KIND_PIPELINE_REPLY, &reply);
            }
            sender.send(seen).expect("report the frames");
        });

        let mut client = WireV3Client::connect_with_fence_page(
            &host.endpoint(),
            &SECRET,
            TEST_TIMEOUT,
            no_fence_page(),
        )
                .expect("authenticated connect");
        assert_eq!(client.next_pipeline_ticket(), 1);
        assert_eq!(client.register_pipeline(1, "main"), Ok(0x51));
        assert_eq!(client.pipeline_registered(1), Some(0x51));
        assert_eq!(client.next_pipeline_ticket(), 2);
        assert_eq!(client.register_pipeline(2, "main"), Ok(0x52));
        assert_eq!(client.pipeline_registrations(), 2);
        assert!(matches!(
            client.register_pipeline(1, "main"),
            Err(NativeQueueError::Refused(_))
        ));
        assert!(
            matches!(
                client.register_pipeline(3, "../escape"),
                Err(NativeQueueError::Refused(_))
            ),
            "an entry that is not a Metal identifier never reaches the wire"
        );
        drop(client);
        assert_eq!(
            receiver.recv_timeout(TEST_TIMEOUT).expect("frame list"),
            vec![(1, "main".to_string()), (2, "main".to_string())]
        );
    }

    /// A version 2 frame carries the kind, per-stage tickets/entries and the
    /// state/ABI/root-signature blobs; the reply is the same kind 129 id on the
    /// dedicated pipeline connection.
    #[test]
    fn pipeline_registration_v2_carries_stages_state_and_abi() {
        let (sender, receiver) = mpsc::channel::<Vec<u8>>();
        let host = TestHost::spawn(move |listener| {
            let _render = accept_authenticated(&listener, &SECRET);
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, payload) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_PIPELINE);
            sender.send(payload).expect("report the frame");
            let mut reply = vec![PIPELINE_REPLY_OK];
            reply.extend_from_slice(&0x77u64.to_le_bytes());
            TestHost::write_frame(&mut stream, KIND_PIPELINE_REPLY, &reply);
        });

        let mut client = WireV3Client::connect_with_fence_page(
            &host.endpoint(),
            &SECRET,
            TEST_TIMEOUT,
            no_fence_page(),
        )
                .expect("authenticated connect");
        assert_eq!(
            client.register_pipeline_v2(
                PIPELINE_KIND_GRAPHICS,
                &[
                    (PIPELINE_STAGE_VERTEX, 1, "main"),
                    (PIPELINE_STAGE_PIXEL, 2, "main"),
                ],
                b"VPS1state",
                b"VAB1abi",
                b"root-signature",
            ),
            Ok(0x77)
        );
        assert_eq!(client.pipeline_registered(1), Some(0x77));
        assert_eq!(client.pipeline_registered(2), Some(0x77));
        assert_eq!(client.next_pipeline_ticket(), 3);
        drop(client);

        let payload = receiver.recv_timeout(TEST_TIMEOUT).expect("one frame");
        assert_eq!(&payload[..4], &PIPELINE_FRAME_MAGIC);
        assert_eq!(payload[4], PIPELINE_FRAME_VERSION_V2);
        assert_eq!(payload[5], PIPELINE_KIND_GRAPHICS);
        assert_eq!(payload[6], 2, "two stage entries");
        assert_eq!(payload[7], 0);
        let state_len = u32::from_le_bytes(payload[8..12].try_into().expect("four bytes")) as usize;
        let abi_len = u32::from_le_bytes(payload[12..16].try_into().expect("four bytes")) as usize;
        let root_len = u32::from_le_bytes(payload[16..20].try_into().expect("four bytes")) as usize;
        assert_eq!((state_len, abi_len, root_len), (9, 7, 14));
        let entries_len = 2 * (1 + 8 + 2 + "main".len());
        assert_eq!(
            &payload[PIPELINE_V2_HEADER_LEN + entries_len..][..state_len],
            b"VPS1state"
        );
    }

    /// The version 3 control frame names share-relative DXIL files only, so it
    /// stays far under the 64 KiB transport frame and round-trips exactly.
    #[test]
    fn a_version_3_pipeline_frame_round_trips_and_rejects_paths() {
        let vertex = "stages/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin";
        let pixel = "stages/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.bin";
        let root = "stages/cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc.bin";
        let stages = [
            Vp3Stage {
                stage: PIPELINE_STAGE_VERTEX,
                file: vertex,
                entry: "vs_main",
            },
            Vp3Stage {
                stage: PIPELINE_STAGE_PIXEL,
                file: pixel,
                entry: "ps_main",
            },
        ];
        let payload =
            encode_pipeline_v3_request(PIPELINE_KIND_GRAPHICS, &stages, b"VPS1state", Some(root))
        .expect("encode version 3 frame");
        assert!(payload.len() < MAX_PAYLOAD_LEN as usize);
        let decoded = decode_pipeline_v3_request(&payload).expect("decode version 3 frame");
        assert_eq!(decoded.kind, PIPELINE_KIND_GRAPHICS);
        assert_eq!(decoded.state, b"VPS1state");
        assert_eq!(decoded.root_signature_file, root);
        assert_eq!(
            decoded.stages,
            vec![
                (
                    PIPELINE_STAGE_VERTEX,
                    vertex.to_string(),
                    "vs_main".to_string()
                ),
                (
                    PIPELINE_STAGE_PIXEL,
                    pixel.to_string(),
                    "ps_main".to_string()
                ),
            ]
        );

        for bad in [
            "/stages/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
            "stages/../aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
            "stages\\aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
            "stages/AAAA.bin",
        ] {
            let error = encode_pipeline_v3_request(
                PIPELINE_KIND_COMPUTE,
                &[Vp3Stage {
                    stage: PIPELINE_STAGE_COMPUTE,
                    file: bad,
                    entry: "main",
                }],
                &[],
                None,
            )
            .expect_err("a path is not a stage reference");
            assert!(matches!(error, NativeQueueError::Refused(_)), "{bad}");
        }
    }

    #[test]
    fn first_bind_threads_take_distinct_pipeline_sockets() {
        // Cycle 46: five guest threads registered 337 pipelines in one frame
        // and spent 66% of that time waiting for one slot-zero socket mutex.
        PIPELINE_WORKER_SLOT.with(|slot| slot.set(usize::MAX));
        let mut assigned = Vec::new();
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..FIRST_BIND_SOCKETS)
                .map(|_| {
                    scope.spawn(|| {
                        let first = pipeline_socket();
                        assert_eq!(first, pipeline_socket(), "a thread keeps its socket");
                        assert!(first < FIRST_BIND_SOCKETS, "first bind stays in its range");
                        first
                    })
                })
                .collect();
            for handle in handles {
                assigned.push(handle.join().unwrap());
            }
        });
        assigned.sort_unstable();
        assigned.dedup();
        assert_eq!(
            assigned.len(),
            FIRST_BIND_SOCKETS,
            "every concurrent first-bind thread owns a socket"
        );
    }

    #[test]
    fn a_prewarm_worker_keeps_its_slot_above_the_first_bind_range() {
        let slot = PIPELINE_SOCKETS - 1;
        PIPELINE_WORKER_SLOT.with(|cell| cell.set(slot));
        assert_eq!(pipeline_socket(), slot);
        PIPELINE_WORKER_SLOT.with(|cell| cell.set(usize::MAX));
    }

    /// Cycle 52: byte 7 bit 0 marks a prewarm worker's registration, so the
    /// host can let a first bind take the Metal compiler ahead of it. A first
    /// bind slot (and a thread with no slot) leaves the byte zero, and every
    /// other bit stays reserved: the host refuses them.
    #[test]
    fn only_a_prewarm_slot_marks_a_registration_speculative() {
        let stage = [Vp3Stage {
            stage: PIPELINE_STAGE_COMPUTE,
            file: "stages/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
            entry: "main",
        }];
        let flags = |slot: usize| {
            PIPELINE_WORKER_SLOT.with(|cell| cell.set(slot));
            let payload = encode_pipeline_v3_request(PIPELINE_KIND_COMPUTE, &stage, &[0u8], None)
                .expect("a legal compute registration encodes");
            payload[7]
        };
        assert_eq!(flags(usize::MAX), 0, "no slot is a first bind");
        assert_eq!(flags(0), 0, "slot zero is a first bind");
        assert_eq!(
            flags(FIRST_BIND_SOCKETS - 1),
            0,
            "every first-bind slot is urgent"
        );
        assert_eq!(
            flags(FIRST_BIND_SOCKETS),
            PIPELINE_FLAG_SPECULATIVE,
            "the first prewarm slot is speculative"
        );
        assert_eq!(
            flags(ASYNC_BIND_SOCKET_BASE - 1),
            PIPELINE_FLAG_SPECULATIVE,
            "the last prewarm slot is speculative"
        );
        assert_eq!(flags(ASYNC_BIND_SOCKET_BASE), 0, "an async bind is urgent");
        assert_eq!(flags(PIPELINE_SOCKETS - 1), 0, "every async bind is urgent");
        PIPELINE_WORKER_SLOT.with(|cell| cell.set(usize::MAX));
        assert_eq!(
            PIPELINE_SOCKETS,
            FIRST_BIND_SOCKETS + PREWARM_WORKERS + ASYNC_BIND_WORKERS,
            "the socket count is the three ranges"
        );
        assert_eq!(PIPELINE_SOCKETS, 19, "five binds, six prewarm and eight async binds");
    }

    #[test]
    fn prewarm_workers_register_concurrently_on_distinct_authenticated_sockets() {
        let host = TestHost::spawn(|listener| {
            listener.set_nonblocking(true).unwrap();
            let _render = accept_authenticated_bounded(&listener);
            let mut pending = Vec::new();
            for _ in 0..=PREWARM_WORKERS {
                let mut peer = accept_authenticated_bounded(&listener);
                let (kind, payload) = TestHost::read_frame(&mut peer);
                assert_eq!(kind, KIND_PIPELINE);
                let request = decode_pipeline_v3_request(&payload).unwrap();
                let id = u64::from(request.state[0]) + 1;
                pending.push((peer, id));
            }
            // Release no reply until every independent socket has sent.
            for (mut peer, id) in pending {
                let mut reply = vec![PIPELINE_REPLY_OK];
                reply.extend_from_slice(&id.to_le_bytes());
                TestHost::write_frame(&mut peer, KIND_PIPELINE_REPLY, &reply);
            }
        });
        let client = WireV3Client::connect_with_fence_page(
            &host.endpoint(),
            &SECRET,
            TEST_TIMEOUT,
            no_fence_page(),
        )
        .unwrap();
        let session = client.pipeline_session();
        thread::scope(|scope| {
            let mut threads = Vec::new();
            for index in 0..=PREWARM_WORKERS {
                let session = &session;
                threads.push(scope.spawn(move || {
                    PIPELINE_WORKER_SLOT.with(|slot| slot.set(index));
                    let stage = [Vp3Stage {
                        stage: PIPELINE_STAGE_COMPUTE,
                        file: "stages/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
                        entry: "main",
                    }];
                    session.register_pipeline_v3(
                        PIPELINE_KIND_COMPUTE, &stage, &[index as u8], None,
                    )
                }));
            }
            for (index, thread) in threads.into_iter().enumerate() {
                assert_eq!(thread.join().unwrap(), Ok(index as u64 + 1));
            }
        });
    }

    /// ADR-041: a withheld pipeline translation must not stall the render
    /// submission path. The pipeline exchange holds only the pipeline mutex, so
    /// a submission on the render socket completes while the host withholds the
    /// kind 129 reply for over half a second.
    #[test]
    fn a_blocked_pipeline_translation_never_stalls_a_submission() {
        let (release_sender, release_receiver) = mpsc::channel::<()>();
        let (held_sender, held_receiver) = mpsc::channel::<()>();
        let host = TestHost::spawn(move |listener| {
            let mut render = accept_authenticated(&listener, &SECRET);
            let mut pipeline = accept_authenticated(&listener, &SECRET);

            // First exchange opens and proves the dedicated channel.
            let (kind, _) = TestHost::read_frame(&mut pipeline);
            assert_eq!(kind, KIND_PIPELINE);
            let mut reply = vec![PIPELINE_REPLY_OK];
            reply.extend_from_slice(&0x11u64.to_le_bytes());
            TestHost::write_frame(&mut pipeline, KIND_PIPELINE_REPLY, &reply);

            // Second exchange is read and then withheld until the test has
            // proved a submission completed on the render socket.
            let (kind, _) = TestHost::read_frame(&mut pipeline);
            assert_eq!(kind, KIND_PIPELINE);
            held_sender.send(()).expect("report the withheld request");

            // Answer the render submission from another thread: this one stays
            // blocked in the withheld pipeline exchange.
            let render_thread = thread::spawn(move || {
                let (kind, payload) = TestHost::read_frame(&mut render);
                assert_eq!(kind, KIND_SUBMISSION_V3);
                assert_eq!(&payload[..4], &V3_REQUEST_MAGIC);
                TestHost::write_reply(&mut render, SEQUENCE, ReplyStatus::Ok);
            });
            release_receiver
                .recv_timeout(TEST_TIMEOUT)
                .expect("release the pipeline reply");
            render_thread.join().expect("render reply thread");
            let mut reply = vec![PIPELINE_REPLY_OK];
            reply.extend_from_slice(&0x22u64.to_le_bytes());
            TestHost::write_frame(&mut pipeline, KIND_PIPELINE_REPLY, &reply);
        });

        let client = Arc::new(
            WireV3Client::connect_with_fence_page(
                &host.endpoint(),
                &SECRET,
                TEST_TIMEOUT,
                no_fence_page(),
            )
            .expect("authenticated connect"),
        );
        let stage = [Vp3Stage {
            stage: PIPELINE_STAGE_VERTEX,
            file: "stages/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
            entry: "vs_main",
        }];
        assert_eq!(
            client.register_pipeline_v3(PIPELINE_KIND_GRAPHICS, &stage, b"VPS1state", None),
            Ok(0x11),
            "the first exchange opens the dedicated pipeline connection"
        );
        // The withheld exchange must use the socket this thread already has, so
        // this proves the property it always proved: a translation blocked on a
        // pipeline socket never holds the render socket (ADR-041).
        let slot = pipeline_socket();

        let blocked = {
            let client = Arc::clone(&client);
            thread::spawn(move || {
                PIPELINE_WORKER_SLOT.with(|cell| cell.set(slot));
                client.register_pipeline_v3(PIPELINE_KIND_GRAPHICS, &stage, b"VPS1state", None)
            })
        };
        held_receiver
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host reads the withheld pipeline request");

        let started = std::time::Instant::now();
        let request = client
            .request(&encoded(SEQUENCE, 100))
            .expect("the submission encodes into a v3 request");
        let reply = client
            .with_stream(|stream| {
                write_frame(
                    stream,
                    KIND_SUBMISSION_V3,
                    &request.envelope,
                    "submit",
                    TEST_TIMEOUT,
                )
                .and_then(|()| read_frame(stream, "submit", MAX_PAYLOAD_LEN as usize, TEST_TIMEOUT))
            })
            .expect("the render submission completes while the pipeline reply is withheld");
        let elapsed = started.elapsed();
        assert_eq!(
            reply.0, KIND_SUBMISSION_V3,
            "the render reply is its own frame"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "a withheld pipeline translation stalled the submission for {elapsed:?}"
        );
        assert!(
            !blocked.is_finished(),
            "the pipeline exchange must still be blocked"
        );

        release_sender.send(()).expect("release the withheld reply");
        assert_eq!(
            blocked.join().expect("pipeline thread"),
            Ok(0x22),
            "the withheld registration then completes normally"
        );
        drop(client);
    }

    /// ADR-041: every pipeline error carries a bounded preview of what the host
    /// actually sent, so a future boot shows the text instead of "1 byte".
    #[test]
    fn a_wrong_pipeline_reply_is_reported_with_its_bounded_text() {
        let host = TestHost::spawn(move |listener| {
            let _render = accept_authenticated(&listener, &SECRET);
            let mut pipeline = accept_authenticated(&listener, &SECRET);
            let (kind, _) = TestHost::read_frame(&mut pipeline);
            assert_eq!(kind, KIND_PIPELINE);
            // Not `VP3\0`, not a valid status: the reply a racing reader used to
            // mistake for a real answer.
            TestHost::write_frame(&mut pipeline, KIND_PIPELINE_REPLY, b"no-vp3\nmagic");
        });

        let client = WireV3Client::connect_with_fence_page(
            &host.endpoint(),
            &SECRET,
            TEST_TIMEOUT,
            no_fence_page(),
        )
        .expect("authenticated connect");
        let stage = [Vp3Stage {
            stage: PIPELINE_STAGE_VERTEX,
            file: "stages/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin",
            entry: "vs_main",
        }];
        let error = client
            .register_pipeline_v3(PIPELINE_KIND_GRAPHICS, &stage, b"VPS1state", None)
            .expect_err("a reply that is not a VP3 frame is an error");
        let text = error.to_string();
        assert!(
            text.contains("no-vp3"),
            "the reply text is surfaced: {text}"
        );
        assert!(
            text.contains("\\n"),
            "line breaks are escaped in the bounded preview: {text}"
        );
        drop(client);
    }

    /// A host that is slow but alive answers on the dedicated translation
    /// connection.
    ///
    /// A kind 12 exchange is bulk compute, not a control round trip: the host
    /// may be busy for longer than one submission's deadline (a boot that
    /// compiles 17,005 pipelines at once delayed a real translation reply by
    /// more than `DEFAULT_IO_TIMEOUT`). The socket must therefore be bounded by
    /// the translation pool's own reply bound, so that reply is still counted
    /// as a host translation instead of becoming a duplicate in-guest one.
    #[test]
    fn a_slow_but_alive_host_answers_a_translation() {
        const IO_TIMEOUT: Duration = Duration::from_millis(100);
        const HOST_DELAY: Duration = Duration::from_millis(500);
        let reply = b"the host translated the container".to_vec();
        let expected = reply.clone();
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _request) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SHADER_TRANSLATE, "one kind 12 request");
            // Longer than the control-plane bound, far shorter than the
            // translation bound: exactly the shape of a busy host.
            thread::sleep(HOST_DELAY);
            TestHost::write_frame(&mut stream, KIND_SHADER_TRANSLATE_REPLY, &reply);
        });

        // The live constructor (`ShaderChannel::new`), with only the
        // control-plane bound shortened so the test does not wait 10 s.
        let session = test_shader_session_with(&host.endpoint(), &SECRET, IO_TIMEOUT, None)
            .expect("a test translation handle");

        let started = std::time::Instant::now();
        let answer = session
            .translate(0, b"a console container")
            .expect("a slow host still answers a translation");
        let elapsed = started.elapsed();
        assert_eq!(answer, expected, "the host's own reply is surfaced");
        assert!(
            elapsed > IO_TIMEOUT,
            "the reply outlived the control-plane bound by construction, so the kind 12 socket \
             must not be bounded by it (elapsed {elapsed:?})"
        );
    }

    /// The translation bound is a liveness bound, not an infinity: a host that
    /// accepts a request and never answers still surfaces a transport error,
    /// which is what lets the guest fall back instead of wedging a worker.
    #[test]
    fn a_silent_host_still_times_out_a_translation() {
        const IO_TIMEOUT: Duration = Duration::from_millis(100);
        const TRANSLATION_TIMEOUT: Duration = Duration::from_millis(150);
        let host = TestHost::spawn(move |listener| {
            let mut stream = accept_authenticated(&listener, &SECRET);
            let (kind, _request) = TestHost::read_frame(&mut stream);
            assert_eq!(kind, KIND_SHADER_TRANSLATE, "one kind 12 request");
            // Longer than the test's translation bound, shorter than the test's
            // own deadline: the client must give up on its own.
            thread::sleep(Duration::from_millis(500));
        });

        let session = test_shader_session_with(
            &host.endpoint(),
            &SECRET,
            IO_TIMEOUT,
            Some(TRANSLATION_TIMEOUT),
        )
        .expect("a test translation handle");
        let started = std::time::Instant::now();
        let error = session
            .translate(0, b"a console container")
            .expect_err("a host that never answers is a transport error");
        let elapsed = started.elapsed();
        let text = error.to_string();
        assert!(
            text.contains("translate shader") && text.contains("150ms"),
            "the bound that fired is the translation one: {text}"
        );
        assert!(
            elapsed >= TRANSLATION_TIMEOUT,
            "the client waited for the host before giving up (elapsed {elapsed:?})"
        );
    }
}
