//! Headless local IPC host for native ARM64 Metal submissions.
//!
//! This module is the host half of the local transport v1 used by the native
//! renderer boundary. It is deliberately small: authentication, allocation
//! registration and ordered batch submission over loopback TCP. The wire
//! encoding of submissions and replies is [`crate::wire`]; this module only
//! adds the fixed transport envelope, file registration and session state.
//!
//! # Transport v1
//!
//! The listener is bound by the caller to `127.0.0.1` and serves exactly one
//! peer, synchronously. Every frame is a five-byte envelope followed by exactly
//! `payload_len` bytes:
//!
//! | offset | size | field |
//! | ---: | ---: | --- |
//! | 0 | 1 | frame kind |
//! | 1 | 4 | payload length, little-endian `u32`, at most [`MAX_PAYLOAD_LEN`] |
//!
//! Frame kinds:
//!
//! | kind | direction | payload |
//! | ---: | --- | --- |
//! | 1 | guest to host | exactly 32 secret bytes, first frame only |
//! | 2 | guest to host | `allocation_id: u64 LE`, `byte_len: u64 LE` |
//! | 3 | guest to host | one complete encoded [`crate::wire::Submission`] |
//! | 3 | host to guest | one complete encoded [`crate::wire::Reply`] |
//! | 4 | guest to host | v1 `ticket, entry_len, entry`, or the v2 pipeline frame |
//! | 5 | guest to host | one version 3 request envelope (below) |
//! | 5 | host to guest | one complete encoded [`crate::wire::Reply`] |
//! | 6 | guest to host | `byte_len: u64 LE`, must be 4096; shared fence page |
//! | 7 | guest to host | one version 3 request envelope, no reply frame |
//! | 8 | guest to host | `texture registration` (below) |
//! | 9 | guest to host | `surface registration` (below) |
//! | 10 | guest to host | `sampler registration` (below) |
//! | 12 | guest to host | one shader-translation request ([`crate::shader_translate`]) |
//! | 128 | host to guest | one byte: 0 = accepted, 1 = rejected |
//! | 129 | host to guest | one byte status, then `pipeline_id: u64 LE` on success |
//! | 130 | host to guest | one shader-translation reply ([`crate::shader_translate`]) |
//!
//! A kind 12 frame turns the connection into a translation session: the frame
//! that carried it and every later kind 12 frame on the same connection are
//! answered from [`crate::shader_translate`]'s own loop, on that connection's
//! thread, with no device work and no shared lock. The guest opens several such
//! connections so shaders translate concurrently on the ARM64 cores, while the
//! render session keeps its own connection and its own thread.
//!
//! # Sampler registration
//!
//! Kind 10 carries a fixed 28-byte reduced sampler registration: `handle: u64
//! LE`, then five `u32 LE` Metal codes (`min_filter`, `mag_filter`,
//! `s_address_mode`, `t_address_mode`, `r_address_mode`). The host creates the
//! `MTLSamplerState` through
//! [`DirectMetalTransport::register_sampler`] and remembers its content, so a
//! repeated handle with the same content is idempotent and a conflicting
//! content is rejected. A v3 sampler descriptor-table entry must name a handle
//! registered by kind 10 in this session; an unknown handle is `UnknownHandle`
//! before any encoder exists.
//!
//! # Texture and present-surface registration
//!
//! Kind 8 carries a fixed 32-byte texture registration:
//!
//! | offset | size | field |
//! | ---: | ---: | --- |
//! | 0 | 8 | texture id, nonzero |
//! | 8 | 4 | generation, nonzero |
//! | 12 | 1 | dimension: 0=1D, 1=2D, 2=2D array, 3=cube, 4=cube array, 5=3D |
//! | 13 | 1 | format: see [`texture_format_from_code`] |
//! | 14 | 1 | usage: 0=sampled, 1=colour attachment, 2=depth attachment, 3=storage |
//! | 15 | 1 | sample count: 1, 2, 4 or 8 |
//! | 16 | 4 | width |
//! | 20 | 4 | height |
//! | 24 | 4 | depth |
//! | 28 | 2 | mip levels, at least 1 |
//! | 30 | 2 | array layers, at least 1 |
//!
//! The host creates the texture through
//! [`DirectMetalTransport::register_registry_texture`] and remembers its
//! generation. A later v3 `BeginRenderPass` colour or depth attachment names
//! `(id, generation)`, exactly like a registered buffer allocation; the session
//! allocation snapshot resolves that pair to the texture handle. Duplicate ids
//! (including an id already used by a buffer allocation), zero extents, zero
//! mip/layer counts, an unsupported dimension/format/usage and an out-of-range
//! sample count are refused with status 1 and create no GPU work.
//!
//! Kind 9 carries `surface_id: u64 LE` and `texture_id: u64 LE`. The texture
//! must already have been registered by kind 8; the host registers it as a
//! present surface through
//! [`DirectMetalTransport::register_present_surface`]. A duplicate surface id or
//! an unregistered texture is refused with status 1.
//!
//! Unlike kinds 2 and 6, kinds 8, 9 and 10 answer every request with kind 128
//! and leave the session open on a rejection, so a guest can correct a
//! descriptor and retry. No path crosses the wire: the texture or sampler is
//! device-created from the validated descriptor.
//!
//! # Shared completion fence page (ADR-012)
//!
//! Kind 6 is opt-in and registers the launcher-created fence page file
//! `<canonical share dir>/gpu-fence.v1.page` with the session. The payload is a
//! single `byte_len: u64 LE` that must equal 4096; the path itself never
//! crosses the wire, exactly like allocation registration. The host maps the
//! file `MAP_SHARED` and answers kind 128. A rejection closes the session.
//!
//! Once registered, every version 3 submission (kind 5 and kind 7) publishes
//! its sequence as `submitted_fence` before execution. `completed_fence` is
//! published only for work that is actually finished: an asynchronous
//! transport (ADR-017) publishes the contiguous completion watermark from its
//! `addCompletedHandler:` block straight into the guest-visible page, while a
//! synchronous executor — one that reports `false` from
//! [`BatchExecutor::attach_fence_page`] — keeps the older behaviour and the host
//! publishes on `ReplyStatus::Ok`. A failed, refused or replayed submission
//! never advances `completed_fence`, and publishing uses `fetch_max`, so a stale
//! replay can never lower it. Registration starts the page with
//! [`crate::fence_page::FencePage::begin_session`], which clears both fences and
//! advances the epoch; the page file must therefore be created for the session
//! and must not be shared with a different host.
//!
//! Kind 7 is the fire-and-forget path: the same version 3 envelope as kind 5,
//! executed with the same validation, ledger and fence publication, but with no
//! reply frame at all. The guest learns success from `completed_fence` and
//! failure from the fence not advancing. A malformed kind 7 frame closes the
//! session because there is no reply in which to report the error.
//!
//! The host submit path no longer waits: an accepted submission is committed and
//! returns, and the guest observes completion through the shared page. Detaching
//! the page at session end drains the GPU pipeline first, so a completion
//! handler can never publish into an unmapped page.
//!
//! # Version 3 request envelope
//!
//! Kind 5 carries a 16-byte envelope followed by exactly `submission_len`
//! bytes, which are an encoded [`crate::wire_v3::SubmissionV3`] decoded by
//! [`crate::wire_v3::decode_submission_v3`]:
//!
//! | offset | size | field |
//! | ---: | ---: | --- |
//! | 0 | 4 | magic `V3RQ` |
//! | 4 | 2 | protocol version, must be 3 |
//! | 6 | 4 | submission sequence, nonzero |
//! | 10 | 2 | reserved, must be zero |
//! | 12 | 4 | encoded submission length, at most [`MAX_SUBMISSION_V3_LEN`] |
//! | 16 | N | encoded version 3 submission |
//! | 16+N | 4 | optional root-argument plan length, `0` never appears |
//! | 20+N | M | optional encoded root-argument plan ([`crate::root_arguments`]) |
//!
//! The envelope sequence must equal the encoded submission's sequence. A bad
//! version, reserved word, declared length, inner frame or trailing byte is
//! answered with [`crate::wire::ReplyStatus::ExecutionFailed`] and leaves the
//! session open, so the guest can retry the same sequence. Only a frame with no
//! recoverable sequence (short envelope or wrong magic) is answered and then
//! closes the connection.
//!
//! The root-argument plan section is optional and framed *after* the declared
//! submission, so a frame with no section is byte-for-byte the envelope this
//! host decoded before the section existed: `declared` still names exactly the
//! submission and the plan never hides inside it. A section that is present
//! must carry a complete [`crate::root_arguments::RootParameterPlan`]: a
//! truncated, oversized, mistyped or trailing-byte section is refused by name
//! with [`crate::wire::ReplyStatus::ExecutionFailed`], never decoded as a
//! shifted plan.
//!
//! Kind 128 acknowledges authentication and registration only. A rejected
//! authentication or registration frame is followed by connection close. GPU
//! execution outcomes stay in the kind 3 [`crate::wire::Reply`] and do not close
//! the session. Submission sequences start at 1 and increase by exactly one.
//! A zero-command submission is the framed *local skip*: the guest refused the
//! frame locally but had already committed its sequence, so it sends the no-op
//! frame instead of leaving a hole. The skip consumes its expected sequence,
//! executes nothing, publishes no fence transition and is answered
//! [`crate::wire::ReplyStatus::Ok`]; it advances `local_refusals` and never
//! `refused_submissions`. Any other kind, malformed envelope, wire decode
//! failure or out-of-order sequence is a protocol failure and closes the
//! connection, so strict ordering is preserved for every frame actually sent.
//!
//! # Pipeline files
//!
//! Kind 4 is opt-in: it loads the launcher-provided file
//! `<canonical share dir>/<ticket:016x>.metallib` and asks the executor to
//! register `entry` as a compute pipeline. Pipeline files deliberately share
//! the canonical launcher directory with allocation `.bin` files; the fixed
//! suffix keeps the two namespaces disjoint. The ticket must be nonzero and
//! strictly greater than every previously accepted ticket, and the entry name
//! must be a bounded ASCII Metal identifier. Neither a path nor arbitrary bytes
//! cross the wire, so the guest cannot select another file. The file must be a
//! regular file opened without following a final symlink, nonzero and at most
//! [`MAX_METALLIB_BYTES`].
//!
//! The host answers kind 4 with kind 129. Status 0 carries the native pipeline
//! id; status 1 is an explicit rejection (bad ticket or entry, missing or
//! invalid file, or a failed Metal load) and leaves the session open. The
//! loaded pipeline is registered in the same native table used by kind 3
//! submissions.
//!
//! A request whose first four bytes are [`PIPELINE_FRAME_MAGIC`] is the
//! version 2 form. It names the pipeline kind, one `(stage, ticket, entry)` per
//! stage, the encoded [`crate::macos::registry::PipelineState`], a `VAB1`
//! per-stage ABI container and the raw root-signature bytes. Every family is
//! created from the stage libraries the frame names: the vertex function comes
//! from the vertex stage's own metallib and the fragment function from the pixel
//! stage's own metallib (and likewise for mesh/object/pixel, while the staged
//! compute form resolves the kernel in the compute stage's own library), so the
//! persistent `--stdio` pool's one-library-per-stage output registers directly.
//! Every field is validated before the executor runs, so a malformed frame
//! creates no GPU work and consumes no ticket.
//!
//! # Allocation files
//!
//! Registration carries no path. For a registration of `id`, the host opens
//! `<canonical share dir>/<id:016x>.bin`, requires a regular file opened without
//! following a final symlink, and requires its size to equal `byte_len`. The
//! share directory is canonicalized once by [`IpcHost::new`]; the guest can
//! never name a path. The launcher owns the directory's privacy and must keep
//! the file stable for the whole session.
//!
//! Every registered file is mapped `MAP_SHARED` read/write and wrapped with
//! `newBufferWithBytesNoCopy`. The mapping length is rounded up to the Metal
//! device page size because Metal requires page-aligned length; the logical
//! `byte_len` remains the exact size from registration and every wire binding
//! is checked against it before GPU submission. Buffers are retained for the
//! whole session: this milestone has no per-allocation release frame.
//!
//! # Ownership and drop order
//!
//! [`FileMapping`] owns the address range and the file descriptor. Its `Drop`
//! calls `munmap` before the descriptor field is closed. [`IpcHost::release_all`]
//! first unregisters every Metal wrapper, and only then drops the mappings, so
//! Metal can never retain a pointer into an unmapped range. If unregistering a
//! wrapper fails, the corresponding mapping is intentionally leaked rather than
//! unmapped: a leaked mapping is safe until process exit, whereas unmapping
//! memory that Metal might still reference is not. `IpcHost` also calls
//! `release_all` from `Drop` as a last-resort teardown.
//!
//! The secret is compared in constant time, is never written to a log or an
//! error message, and is redacted from `Debug`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use thiserror::Error;

use crate::abi::{VmBufferId, VmPipelineId};
use crate::cmdlist::{ListLedger, RingError};
use crate::compiler_pool::{CompileJob, CompilerPool, PoolError, PoolStats};
use crate::fence_page::{FencePage, FencePageMapping, Wake};
use crate::guest_ipc::{MAX_PIPELINE_ENTRY_LEN, valid_pipeline_entry};
use crate::macos::bindings::{RootParameterMap, RootSignatureLayout};
use crate::macos::device::{DirectMetalTransport, PipelineAbi, SamplerDesc, bounded_gpu_reason};
use crate::macos::objc::{self, ObjcObject};
use crate::macos::registry::{
    FunctionRole, PipelineStage as RegistryPipelineStage, PipelineState, StageLibrary, TextureDesc,
    TextureDimension, TextureFormat, TextureUsage, compute_threadgroup_from_state,
};
use crate::macos::vertex_layout::{
    StageInComparison, VertexLayout, count_stage_in_refusal, signature_elements,
};
use crate::root_arguments::{RootParameterPlan, decode_root_plan};
use crate::transport::{GuestTransport, MetalError};
use crate::wire::{
    self, BufferBinding, Command, ListIdentity, Reply, ReplyStatus, Submission, WireError,
};
use crate::wire_v3::{
    CommandV3, DescriptorTableEntryV3, PROTOCOL_VERSION_V3, SubmissionV3, decode_submission_v3,
};

/// Maximum payload length accepted by the transport envelope.
pub const MAX_PAYLOAD_LEN: u32 = 65_536;
/// Transport frame kind for a version 3 submission request and its reply.
pub const KIND_SUBMISSION_V3: u8 = 5;
/// Magic tag of the version 3 request envelope.
pub const V3_REQUEST_MAGIC: [u8; 4] = *b"V3RQ";
/// Fixed header of a version 3 request envelope.
pub const V3_REQUEST_HEADER_LEN: usize = 16;
/// Largest encoded [`SubmissionV3`] accepted in one request.
///
/// A 1024-command frame whose commands are all maximum-size descriptor tables
/// is slightly over 1 MiB, so 4 MiB leaves bounded headroom while still
/// refusing a hostile declared length before any allocation.
pub const MAX_SUBMISSION_V3_LEN: usize = 4 * 1024 * 1024;
/// Largest root-argument plan section a version 3 request may carry: the
/// `plan_len: u32 LE` prefix followed by [`crate::root_arguments::MAX_ROOT_PLAN_LEN`].
pub const MAX_ROOT_PLAN_SECTION_LEN: usize = 4 + crate::root_arguments::MAX_ROOT_PLAN_LEN;
/// Maximum transport payload length accepted for a version 3 frame.
pub const MAX_PAYLOAD_LEN_V3: u32 =
    V3_REQUEST_HEADER_LEN as u32 + MAX_SUBMISSION_V3_LEN as u32 + MAX_ROOT_PLAN_SECTION_LEN as u32;
/// Frame kind of the first, authentication frame.
pub const KIND_AUTH: u8 = 1;
/// Frame kind for allocation registration.
pub const KIND_REGISTER: u8 = 2;
/// Frame kind for a submission request and its reply.
pub const KIND_SUBMISSION: u8 = 3;
/// Frame kind for an opt-in precompiled pipeline registration.
pub const KIND_PIPELINE: u8 = 4;
/// Frame kind for an authentication or registration acknowledgement.
pub const KIND_ACK: u8 = 128;
/// Frame kind for a pipeline registration reply.
pub const KIND_PIPELINE_REPLY: u8 = 129;
/// Frame kind for an opt-in shared fence page registration.
pub const KIND_FENCE_PAGE: u8 = 6;
/// Frame kind for a fire-and-forget version 3 submission with no reply frame.
pub const KIND_SUBMISSION_ASYNC: u8 = 7;
/// Frame kind for host texture registration.
pub const KIND_TEXTURE_REG: u8 = 8;
/// Frame kind for present-surface registration.
pub const KIND_SURFACE_REG: u8 = 9;
/// Frame kind for reduced `MTLSamplerState` registration.
pub const KIND_SAMPLER_REG: u8 = 10;
/// Frame kind for one host-side shader translation (Cycle 61).
///
/// The payload is [`crate::shader_translate`]'s request frame: a console
/// container and the translation options. The answer is a
/// [`KIND_SHADER_TRANSLATE_REPLY`] frame, and a refusal leaves the session open
/// (a container that does not translate is a cacheable answer, not a protocol
/// failure).
pub use crate::shader_translate::{
    KIND_SHADER_TRANSLATE, KIND_SHADER_TRANSLATE_REPLY, MAX_SHADER_TRANSLATE_LEN,
};
/// Frame kind carrying one chunk of the guest's title-memory VA map (ADR-055).
pub const KIND_TITLE_MAP: u8 = crate::title_map::KIND_TITLE_MAP;
/// Exact length of a texture registration payload.
pub const TEXTURE_REG_PAYLOAD_LEN: usize = 32;
/// Length of the extended texture registration payload: the classic 32 bytes
/// plus one flags byte that advertises the guest can decode a refusal reason.
pub const TEXTURE_REG_PAYLOAD_LEN_V2: usize = TEXTURE_REG_PAYLOAD_LEN + 1;
/// Extended-payload flag requesting a length-prefixed refusal reason in the
/// kind 8 acknowledgement. An older guest omits the byte and still gets the
/// classic one-byte status.
pub const TEXTURE_REG_WANT_REASON: u8 = 0x01;
/// Upper bound on the refusal reason the host puts on the wire.
pub const TEXTURE_REG_REASON_MAX: usize = 512;
/// Exact length of a present-surface registration payload.
pub const SURFACE_REG_PAYLOAD_LEN: usize = 16;
/// Exact length of a sampler registration payload (`handle` plus five `u32`s).
pub const SAMPLER_REG_PAYLOAD_LEN: usize = 8 + 5 * 4;
/// Status byte of an accepted texture or surface registration.
pub const REGISTRATION_ACCEPTED: u8 = 0;
/// Status byte of a rejected texture or surface registration.
pub const REGISTRATION_REJECTED: u8 = 1;
/// Fixed file name of the shared fence page inside the canonical share dir.
pub const FENCE_PAGE_FILE_NAME: &str = "gpu-fence.v1.page";
/// Exact length of a fence page registration payload (`byte_len: u64 LE`).
pub const FENCE_PAGE_REGISTER_PAYLOAD_LEN: usize = 8;
/// Exact length of the shared session secret.
pub const SECRET_LEN: usize = 32;
/// Exact length of a registration payload.
pub const REGISTER_PAYLOAD_LEN: usize = 16;
/// Generation assigned to every registered allocation in transport v1.
pub const BASE_GENERATION: u32 = 1;
/// Fixed ticket and entry-length prefix of a pipeline registration payload.
pub const PIPELINE_HEADER_LEN: usize = 10;
/// Largest `.metallib` accepted from the launcher-owned directory.
pub const MAX_METALLIB_BYTES: u64 = 16 * 1024 * 1024;
/// Status byte of a successful pipeline registration reply.
pub const PIPELINE_REPLY_OK: u8 = 0;
/// Status byte of an explicitly rejected pipeline registration.
pub const PIPELINE_REPLY_REJECTED: u8 = 1;
/// Exact length of a successful pipeline reply: status plus `u64` id.
pub const PIPELINE_REPLY_OK_LEN: usize = 1 + 8;
/// First four bytes of a version 2 kind 4 request. A version 1 request starts
/// with its nonzero `u64` ticket, so the two forms are selected by this magic
/// word; a v1 ticket whose low four bytes happen to equal it is refused rather
/// than guessed at.
pub const PIPELINE_FRAME_MAGIC: [u8; 4] = *b"VP2\0";
/// Version byte of the version 2 pipeline frame.
pub const PIPELINE_FRAME_VERSION_V2: u8 = 1;
/// Fixed header length of a version 2 pipeline frame.
pub const PIPELINE_V2_HEADER_LEN: usize = 24;
/// Largest number of stage entries in one version 2 frame (vertex, pixel,
/// mesh, object).
pub const PIPELINE_V2_MAX_STAGES: usize = 4;
/// Version 2 pipeline kinds.
pub const PIPELINE_KIND_COMPUTE: u8 = 0;
/// A vertex/fragment render pipeline.
pub const PIPELINE_KIND_GRAPHICS: u8 = 1;
/// A mesh/object/fragment render pipeline.
pub const PIPELINE_KIND_MESH: u8 = 2;
/// Version 2 per-stage codes (independent of the registry's stage enum).
pub const PIPELINE_STAGE_VERTEX: u8 = 0;
/// Pixel/fragment stage.
pub const PIPELINE_STAGE_PIXEL: u8 = 1;
/// Mesh stage.
pub const PIPELINE_STAGE_MESH: u8 = 2;
/// Object stage.
pub const PIPELINE_STAGE_OBJECT: u8 = 3;
/// Compute stage.
pub const PIPELINE_STAGE_COMPUTE: u8 = 4;
/// Largest encoded `PipelineState` blob accepted in a version 2 frame.
pub const MAX_PIPELINE_STATE_BYTES: usize = 4 * 1024;
/// Largest encoded pipeline ABI accepted in a version 2 frame.
pub const MAX_PIPELINE_ABI_BYTES: usize = 16 * 1024;
/// Largest raw root-signature blob accepted in a version 2 frame.
pub const MAX_ROOT_SIGNATURE_BYTES: usize = 16 * 1024;
/// Magic of the per-stage ABI container carried in a version 2 frame.
pub const PIPELINE_ABI_MAGIC: [u8; 4] = *b"VAB1";
/// First four bytes of a version 3 kind 4 request. The frame names
/// content-hashed DXIL stage files instead of carrying libraries or shader
/// bytes, so a 16 MiB stage travels through the share directory, never the
/// 64 KiB transport frame.
pub const PIPELINE_FRAME_MAGIC_V3: [u8; 4] = *b"VP3\0";

/// Byte 7 of a version 3 kind 4 header: a speculative (prewarm) registration
/// that no guest thread is waiting on. It yields the Metal compiler to first
/// binds (Cycle 52, `binary_archive::CompileGate`).
pub const PIPELINE_FLAG_SPECULATIVE: u8 = 1;
/// Version byte of the version 3 pipeline frame.
pub const PIPELINE_FRAME_VERSION_V3: u8 = 1;
/// Fixed header length of a version 3 pipeline frame.
pub const PIPELINE_V3_HEADER_LEN: usize = 24;
/// Exact length of a share-relative stage name: `stages/<64 lowercase hex>.bin`.
pub const STAGE_FILE_NAME_LEN: usize = "stages/".len() + 64 + ".bin".len();
/// Largest converter rejection reason a version 3 reply may carry.
pub const MAX_PIPELINE_REJECTION_REASON: usize = 256;

/// One stage of a version 2 registration: the stage's own library and the entry
/// point resolved inside it.
///
/// A version 2 frame names one ticket per stage, so a graphics or mesh pipeline
/// can be built from distinct metallibs (the persistent `--stdio` pool emits one
/// per stage). The slice is per stage on purpose: nothing downstream may assume
/// a single library holds every function.
#[derive(Debug, Clone, Copy)]
pub struct PipelineStageLibrary<'a> {
    /// Wire stage code, one of [`PIPELINE_STAGE_VERTEX`] to
    /// [`PIPELINE_STAGE_COMPUTE`].
    pub stage: u8,
    /// The stage's own metallib bytes.
    pub metallib: &'a [u8],
    /// Entry point the executor resolves inside that library.
    pub entry: &'a str,
}

const ENVELOPE_LEN: usize = 5;
const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(30);
/// Darwin `O_NOFOLLOW`: reject a final path component that is a symlink.
const O_NOFOLLOW: i32 = 0x0100;
/// Darwin `O_NONBLOCK`: a path swapped to a FIFO after the metadata check
/// cannot block the open before the descriptor is revalidated.
const O_NONBLOCK: i32 = 0x0004;
const PROT_READ: i32 = 0x1;
const PROT_WRITE: i32 = 0x2;
/// Darwin `MAP_SHARED`. GPU writes must reach the guest-visible file, so this
/// must not be `MAP_PRIVATE`.
const MAP_SHARED: i32 = 0x0001;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

/// Errors that end a host session.
///
/// No variant contains the session secret. Authentication failure is reported
/// without the rejected bytes.
#[derive(Debug, Error)]
pub enum HostError {
    /// Socket read, write or timeout failure.
    #[error("socket I/O failed: {0}")]
    Io(#[from] io::Error),
    /// The peer violated the transport protocol; the connection is closed.
    #[error("protocol violation: {0}")]
    Protocol(&'static str),
    /// The first frame did not carry the session secret.
    #[error("authentication failed")]
    Unauthenticated,
    /// A submission frame was not a valid version 1 wire frame.
    #[error("submission wire error: {0}")]
    Wire(#[from] WireError),
    /// A Metal or native file-mapping operation failed.
    #[error("Metal operation failed: {0}")]
    Metal(#[from] MetalError),
    /// The host was configured with an unusable value.
    #[error("invalid host configuration: {0}")]
    Config(&'static str),
}

/// A 32-byte session secret with constant-time comparison and redacted `Debug`.
#[derive(Clone, Copy)]
pub struct HostSecret([u8; SECRET_LEN]);

impl HostSecret {
    /// Wraps exactly 32 secret bytes.
    pub const fn new(bytes: [u8; SECRET_LEN]) -> Self {
        Self(bytes)
    }

    /// Parses exactly 64 hexadecimal characters into a secret.
    pub fn from_hex(text: &str) -> Result<Self, HostError> {
        let text = text.trim();
        if text.len() != SECRET_LEN * 2 {
            return Err(HostError::Config(
                "secret must be exactly 64 hexadecimal characters",
            ));
        }
        let mut bytes = [0u8; SECRET_LEN];
        for (index, slot) in bytes.iter_mut().enumerate() {
            let pair = text
                .as_bytes()
                .get(index * 2..index * 2 + 2)
                .ok_or(HostError::Config("secret hex is truncated"))?;
            let pair = std::str::from_utf8(pair)
                .map_err(|_| HostError::Config("secret hex is not ASCII"))?;
            *slot = u8::from_str_radix(pair, 16)
                .map_err(|_| HostError::Config("secret hex contains a non-hex digit"))?;
        }
        Ok(Self(bytes))
    }

    /// Compares without an early exit so a timing side channel cannot walk the
    /// secret one byte at a time.
    pub(crate) fn matches(&self, candidate: &[u8]) -> bool {
        if candidate.len() != SECRET_LEN {
            return false;
        }
        let mut difference = 0u8;
        for (expected, actual) in self.0.iter().zip(candidate) {
            difference |= expected ^ actual;
        }
        difference == 0
    }
}

impl std::fmt::Debug for HostSecret {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("HostSecret(<redacted>)")
    }
}

/// Native operations the host needs from its batch executor.
///
/// [`DirectMetalTransport`] implements this over the existing
/// [`crate::transport::MetalTransport`] methods and
/// [`DirectMetalTransport::submit_batch`]. Tests substitute a CPU-only
/// implementation.
pub trait BatchExecutor {
    /// Required page alignment for zero-copy buffer registration.
    fn page_size(&self) -> Result<u64, MetalError>;
    /// Root-argument plan entries whose translated identity the bound pipeline
    /// did not declare and the deterministic ladder rerouted.
    ///
    /// Published with the transport counters (`plan_fallbacks`): a boot can
    /// tell "every planned entry resolved by its translated identity" from
    /// "the bound signature lowered that argument and the ladder placed it".
    /// A reroute is never a refusal; the default is zero for an executor that
    /// carries no root-argument plan at all.
    fn plan_fallback_count(&self) -> u64 {
        0
    }
    /// ADR-084: root-constants writes accepted inertly because the bound
    /// pipeline declares no constants parameter at all.
    ///
    /// Published as `inert_undeclared_constants` beside `plan_fallbacks`; a
    /// named acceptance, never an `abi_refusal`. The default is zero for an
    /// executor that never classifies a write.
    fn inert_undeclared_constants_count(&self) -> u64 {
        0
    }
    /// Cycle 31B: every root-constants write the encoder was handed.
    ///
    /// Published as `root_constants_writes` beside the inert-acceptance
    /// counter; the default is zero for an executor that never classifies a
    /// write.
    fn root_constants_writes_count(&self) -> u64 {
        0
    }
    /// Cycle 31B: root-constants writes that reached a declared slot.
    fn root_constants_applied_count(&self) -> u64 {
        0
    }
    /// Cycle 31B: root-constants writes accepted inertly because the bound
    /// signature declares no constants parameter.
    fn root_constants_dropped_undeclared_count(&self) -> u64 {
        0
    }
    /// ADR-085: descriptor-table sets accepted inertly because the bound
    /// pipeline declares no table parameter of the wire kind at all.
    ///
    /// Published as `inert_undeclared_table_kind`; the default is zero.
    fn inert_undeclared_table_kind_count(&self) -> u64 {
        0
    }
    /// Cycle 25: the bounded root-argument refusal/acceptance census.
    ///
    /// Published as `root_argument_census`, the peer of
    /// `descriptor_table_refusal_census`. The ledger is process-wide and
    /// cumulative over the boot, so the default forwards to the trace census the
    /// device resolver writes; an executor that records no root argument still
    /// publishes the bounded (empty) object. Reading it never arms the tracer.
    fn root_argument_census(&self) -> crate::macos::trace::RootArgumentCensus {
        crate::macos::trace::root_argument_census()
    }
    /// Cycle 26: `(passes snapshotted, bytes copied)` for passes that sampled an
    /// attachment they also wrote.
    ///
    /// Published as `pass_target_snapshots` / `pass_target_snapshot_bytes`; the
    /// default reports no producer, so a reader can tell "not measured" from
    /// "measured zero" through `pass_target_snapshots_present`.
    fn pass_target_snapshot_counters(&self) -> (u64, u64) {
        (0, 0)
    }
    /// Cycle 26: self-sampled passes a snapshot could not replace.
    fn pass_target_snapshot_skip_count(&self) -> u64 {
        0
    }
    /// Cycle 26: `(new scratch textures, cache reuses)` of the snapshot path.
    fn pass_target_scratch_counters(&self) -> (u64, u64) {
        (0, 0)
    }
    /// Cycle 26 wave 26B: which identity class proved a sampled attachment
    /// aliased the pass's own target, in the fixed order of
    /// [`crate::macos::device::DirectMetalTransport::PASS_TARGET_SNAPSHOT_REASON_NAMES`]
    /// (`object`, `allocation`, `descriptor+alloc`, `descriptor`).
    ///
    /// Boot #48 measured two texture objects for one descriptor, so a boot must
    /// be able to name which class fired. The default reports no producer.
    fn pass_target_snapshot_reason_counters(&self) -> [u64; 4] {
        [0; 4]
    }
    /// Cycle 26: descriptor tables adopted into a reflected descriptor-array
    /// field (ADR-066), which `device.rs` counts but Boot #47 did not publish.
    fn descriptor_table_array_adoption_count(&self) -> u64 {
        0
    }
    /// Cycle 26: mixed-kind tables Metal could not represent at all (ADR-066).
    fn descriptor_table_mixed_unrepresentable_count(&self) -> u64 {
        0
    }
    /// Registers a live mapping as a zero-copy Metal buffer.
    fn register_window(&self, ptr: *mut u8, len: usize) -> Result<VmBufferId, MetalError>;
    /// Releases the Metal wrapper, not the backing mapping.
    fn unregister_window(&self, id: VmBufferId) -> Result<(), MetalError>;
    /// Executes one decoded submission over the registered allocation snapshot.
    fn submit_batch(
        &self,
        submission: &Submission,
        allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError>;
    /// Executes one decoded version 3 submission over the registered allocation
    /// snapshot.
    ///
    /// The default deliberately refuses the request, so an executor that cannot
    /// replay a stateful stream fails loudly with [`MetalError::NotSupported`]
    /// instead of silently dropping opcodes.
    fn submit_v3(
        &self,
        _submission: &SubmissionV3,
        _allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        Err(MetalError::NotSupported(
            "version 3 submission is not enabled by this executor",
        ))
    }
    /// Executes one decoded version 3 submission with the guest's
    /// root-argument plan, when the submission carried one.
    ///
    /// The plan names the translated `(space, register, kind)` each title
    /// root-parameter index feeds, which the wire's root commands cannot
    /// express. The default forwards to [`Self::submit_v3`], so an executor
    /// that predates the plan keeps its legacy slot lookup and an old-style
    /// submission (no plan) executes exactly as before.
    fn submit_v3_with_root_plan(
        &self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        _plan: Option<&RootParameterPlan>,
    ) -> Result<Reply, MetalError> {
        self.submit_v3(submission, allocations)
    }
    /// Applies descriptor-memory deltas even if GPU work is refused later.
    fn apply_descriptor_heap_updates(&self, _commands: &[CommandV3]) -> Result<(), MetalError> {
        Ok(())
    }

    /// Installs the guest's VA → share-allocation map (ADR-055).
    ///
    /// `ranges` name live [`VmBufferId`]s the host already registered; the
    /// executor builds or invalidates its title-memory page table from them.
    /// The default keeps no map, so an executor without native title memory
    /// still serves every submission (translated shaders then read the
    /// zero-filled fallback, exactly as before this frame existed).
    fn set_title_memory_map(
        &self,
        _generation: u32,
        _ranges: &[crate::macos::title_memory::TitleRange],
    ) -> Result<(), MetalError> {
        Ok(())
    }
    /// Loads a precompiled `.metallib` and registers `entry` as a compute
    /// pipeline, returning the native id used by later submissions.
    ///
    /// The default deliberately refuses the request, so pipeline registration
    /// is opt-in for an executor that can validate and load off-line libraries.
    fn load_pipeline(&self, _metallib: &[u8], _entry: &str) -> Result<VmPipelineId, MetalError> {
        Err(MetalError::NotSupported(
            "pipeline registration is not enabled by this executor",
        ))
    }

    /// Registers a content-hashed graphics pipeline under `handle`.
    ///
    /// The default refuses the request; an executor that owns an ADR-013
    /// registry implements it through
    /// [`DirectMetalTransport::register_content_hashed_graphics_pipeline`].
    /// `state` is the encoded [`PipelineState`] the registry decodes, and `abi`
    /// is the per-stage root layout stored with the handle.
    fn register_graphics_pipeline(
        &self,
        _handle: u64,
        _metallib: &[u8],
        _vertex_entry: &str,
        _state: &[u8],
        _abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "graphics pipeline registration is not enabled by this executor",
        ))
    }

    /// Registers a content-hashed mesh pipeline under `handle`.
    ///
    /// The default refuses the request; see [`Self::register_graphics_pipeline`].
    fn register_mesh_pipeline(
        &self,
        _handle: u64,
        _metallib: &[u8],
        _mesh_entry: &str,
        _state: &[u8],
        _abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "mesh pipeline registration is not enabled by this executor",
        ))
    }

    /// Registers a content-hashed graphics pipeline from one library per stage.
    ///
    /// `stages` carries the vertex and pixel functions with the library each one
    /// lives in; the executor must resolve every function in its own library and
    /// create one `MTLRenderPipelineState`. A missing function is an explicit
    /// error naming the stage, never a fallback to another library.
    ///
    /// The default refuses the request: an executor that only implements the
    /// single-library entry point must not silently build both functions from
    /// the vertex library.
    fn register_graphics_pipeline_stages(
        &self,
        _handle: u64,
        _stages: &[PipelineStageLibrary<'_>],
        _state: &[u8],
        _abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "per-stage graphics pipeline registration is not enabled by this executor",
        ))
    }

    /// Registers a content-hashed mesh pipeline from one library per stage.
    ///
    /// The default refuses the request; see
    /// [`Self::register_graphics_pipeline_stages`].
    fn register_mesh_pipeline_stages(
        &self,
        _handle: u64,
        _stages: &[PipelineStageLibrary<'_>],
        _state: &[u8],
        _abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "per-stage mesh pipeline registration is not enabled by this executor",
        ))
    }

    /// Registers a content-hashed compute pipeline from one library per stage.
    ///
    /// A compute pipeline has one kernel function, but the staged form keeps the
    /// kernel in the library its own stage names rather than an assumed first
    /// library.
    fn register_compute_pipeline_stages(
        &self,
        _handle: u64,
        _stages: &[PipelineStageLibrary<'_>],
        _state: &[u8],
        _abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "per-stage compute pipeline registration is not enabled by this executor",
        ))
    }

    /// Creates a registry texture under `id`.
    ///
    /// The default deliberately refuses the request, so texture registration is
    /// opt-in for an executor that owns an ADR-013 registry. A rejection must
    /// leave the existing handle space untouched.
    fn register_texture(&self, _id: u64, _desc: TextureDesc) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "texture registration is not enabled by this executor",
        ))
    }

    /// Registers an already-created registry texture as a present surface.
    ///
    /// The default deliberately refuses the request. The surface maps a wire
    /// `surface_id` to a live texture handle so a v3 `Present` can validate it.
    fn register_surface(&self, _surface_id: u64, _texture_id: u64) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "surface registration is not enabled by this executor",
        ))
    }

    /// Creates (or reuses) a reduced `MTLSamplerState` under `id`.
    ///
    /// The default deliberately refuses the request. An executor that owns a
    /// sampler registry implements it through
    /// [`DirectMetalTransport::register_sampler`]; a second registration for the
    /// same id and content is idempotent, so a reconverted table cannot churn
    /// sampler objects.
    fn register_sampler(&self, _id: u64, _desc: SamplerDesc) -> Result<(), MetalError> {
        Err(MetalError::NotSupported(
            "sampler registration is not enabled by this executor",
        ))
    }

    /// Attaches the host-mapped completion page this executor must publish into.
    ///
    /// Returns `true` when the executor took ownership of the page and publishes
    /// `completed_fence` itself from its GPU completion handler. `false` (the
    /// default) means the executor finishes a submission synchronously, so the
    /// host publishes the completion when the executor returns `Ok` — the
    /// pre-ADR-017 contract for an executor without a GPU completion handler.
    ///
    /// The returned page is reference-counted, so an executor that keeps it
    /// cannot be left with an unmapped page; one that cannot publish
    /// asynchronously must not retain it.
    fn attach_fence_page(&self, _page: Arc<FencePageMapping>) -> Result<bool, MetalError> {
        Ok(false)
    }

    /// Releases a page attached by [`Self::attach_fence_page`].
    ///
    /// Called when the session ends. An executor that publishes asynchronously
    /// must drain its GPU pipeline here, so no completion handler can publish
    /// into a page the caller is about to unmap.
    fn detach_fence_page(&self) {}
}

impl BatchExecutor for DirectMetalTransport {
    fn page_size(&self) -> Result<u64, MetalError> {
        Ok(crate::transport::MetalTransport::device_info(self)?.page_size)
    }

    fn plan_fallback_count(&self) -> u64 {
        DirectMetalTransport::plan_fallback_count(self)
    }

    fn inert_undeclared_constants_count(&self) -> u64 {
        DirectMetalTransport::inert_undeclared_constants_count(self)
    }

    fn root_constants_writes_count(&self) -> u64 {
        DirectMetalTransport::root_constants_writes_count(self)
    }

    fn root_constants_applied_count(&self) -> u64 {
        DirectMetalTransport::root_constants_applied_count(self)
    }

    fn root_constants_dropped_undeclared_count(&self) -> u64 {
        DirectMetalTransport::root_constants_dropped_undeclared_count(self)
    }

    fn inert_undeclared_table_kind_count(&self) -> u64 {
        DirectMetalTransport::inert_undeclared_table_kind_count(self)
    }

    fn pass_target_snapshot_counters(&self) -> (u64, u64) {
        DirectMetalTransport::pass_target_snapshot_counters(self)
    }

    fn pass_target_snapshot_skip_count(&self) -> u64 {
        DirectMetalTransport::pass_target_snapshot_skip_count(self)
    }

    fn pass_target_scratch_counters(&self) -> (u64, u64) {
        DirectMetalTransport::pass_target_scratch_counters(self)
    }

    fn pass_target_snapshot_reason_counters(&self) -> [u64; 4] {
        DirectMetalTransport::pass_target_snapshot_reason_counters(self)
    }

    fn descriptor_table_array_adoption_count(&self) -> u64 {
        DirectMetalTransport::descriptor_table_array_adoption_count(self)
    }

    fn descriptor_table_mixed_unrepresentable_count(&self) -> u64 {
        DirectMetalTransport::descriptor_table_mixed_unrepresentable_count(self)
    }

    // The pointer is produced only from `FileMapping`, which owns the mapping
    // until the corresponding unregister. The safe wrapper is therefore safe.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn register_window(&self, ptr: *mut u8, len: usize) -> Result<VmBufferId, MetalError> {
        // SAFETY: the caller (`IpcHost`) owns the mapping and retains it until
        // `unregister_window` returns for this handle.
        unsafe { crate::transport::MetalTransport::register_zerocopy(self, ptr, len) }
    }

    fn unregister_window(&self, id: VmBufferId) -> Result<(), MetalError> {
        crate::transport::MetalTransport::unregister_buffer(self, id)
    }

    fn submit_batch(
        &self,
        submission: &Submission,
        allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        DirectMetalTransport::submit_batch(self, submission, allocations)
    }

    fn submit_v3(
        &self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
    ) -> Result<Reply, MetalError> {
        DirectMetalTransport::submit_v3(self, submission, allocations)
    }

    fn apply_descriptor_heap_updates(&self, commands: &[CommandV3]) -> Result<(), MetalError> {
        DirectMetalTransport::apply_descriptor_heap_updates(self, commands)
    }

    fn submit_v3_with_root_plan(
        &self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        plan: Option<&RootParameterPlan>,
    ) -> Result<Reply, MetalError> {
        DirectMetalTransport::submit_v3_with_root_plan(self, submission, allocations, plan)
    }

    fn load_pipeline(&self, metallib: &[u8], entry: &str) -> Result<VmPipelineId, MetalError> {
        DirectMetalTransport::load_metallib(self, metallib, entry)
    }

    fn set_title_memory_map(
        &self,
        generation: u32,
        ranges: &[crate::macos::title_memory::TitleRange],
    ) -> Result<(), MetalError> {
        let mut state = self.lock_state()?;
        state.title.set_map(generation, ranges.to_vec());
        Ok(())
    }

    fn register_graphics_pipeline(
        &self,
        handle: u64,
        metallib: &[u8],
        vertex_entry: &str,
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        DirectMetalTransport::register_content_hashed_graphics_pipeline(
            self,
            handle,
            metallib,
            vertex_entry,
            state,
            abi,
        )
    }

    fn register_mesh_pipeline(
        &self,
        handle: u64,
        metallib: &[u8],
        mesh_entry: &str,
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        DirectMetalTransport::register_content_hashed_mesh_pipeline(
            self, handle, metallib, mesh_entry, state, abi,
        )
    }

    fn register_graphics_pipeline_stages(
        &self,
        handle: u64,
        stages: &[PipelineStageLibrary<'_>],
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        let stages = registry_stages(stages)?;
        DirectMetalTransport::register_content_hashed_graphics_pipeline_stages(
            self, handle, &stages, state, abi,
        )
    }

    fn register_mesh_pipeline_stages(
        &self,
        handle: u64,
        stages: &[PipelineStageLibrary<'_>],
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        let stages = registry_stages(stages)?;
        DirectMetalTransport::register_content_hashed_mesh_pipeline_stages(
            self, handle, &stages, state, abi,
        )
    }

    fn register_compute_pipeline_stages(
        &self,
        handle: u64,
        stages: &[PipelineStageLibrary<'_>],
        state: &[u8],
        abi: PipelineAbi,
    ) -> Result<(), MetalError> {
        let stages = registry_stages(stages)?;
        DirectMetalTransport::register_content_hashed_compute_pipeline_stages(
            self, handle, &stages, state, abi,
        )
    }

    fn register_texture(&self, id: u64, desc: TextureDesc) -> Result<(), MetalError> {
        DirectMetalTransport::register_registry_texture(self, id, desc)
    }

    fn register_sampler(&self, id: u64, desc: SamplerDesc) -> Result<(), MetalError> {
        DirectMetalTransport::register_sampler(self, id, desc)
    }

    fn register_surface(&self, surface_id: u64, texture_id: u64) -> Result<(), MetalError> {
        // The registry texture already lives in `state.textures` (see
        // `register_registry_texture`); retain that exact object and wrap it in
        // a `RenderTarget` so the existing `register_present_surface` path can
        // insert it into the surface table. No device or render module change is
        // needed, and the surface always aliases the already-registered texture.
        let retained = {
            let state = self.lock_state()?;
            let texture = state.textures.get(&texture_id).ok_or_else(|| {
                MetalError::NotFound(format!("texture handle {texture_id} is not registered"))
            })?;
            // SAFETY: `texture` is a live retained MTLTexture owned by the
            // locked device state; `retain` returns it with one extra +1.
            unsafe { objc::msg_send_id_0(texture.as_raw(), objc::sel(c"retain")) }
        };
        let retained = ObjcObject::from_retained(retained).ok_or_else(|| {
            MetalError::InternalError("registered texture retain returned null".to_string())
        })?;
        let target = crate::macos::render::RenderTarget::from_objc(retained)?;
        DirectMetalTransport::register_present_surface(self, surface_id, &target)
    }

    fn attach_fence_page(&self, page: Arc<FencePageMapping>) -> Result<bool, MetalError> {
        DirectMetalTransport::attach_shared_fence_page(self, page)?;
        Ok(true)
    }

    fn detach_fence_page(&self) {
        // Drains the GPU pipeline before the host unmaps the page, so no
        // completion handler can publish into released memory.
        let _ = DirectMetalTransport::detach_shared_fence_page(self);
    }
}

/// A shared, read/write file mapping owned until the session ends.
struct FileMapping {
    /// The mapping must be unmapped before this handle is closed; `Drop`
    /// performs that ordering explicitly. The descriptor is intentionally not
    /// read after `open`, but it keeps the mapping's file alive.
    _file: File,
    ptr: usize,
    map_len: usize,
}

impl FileMapping {
    fn open(share_dir: &Path, id: u64, byte_len: u64, page_size: usize) -> Result<Self, HostError> {
        let byte_len = usize::try_from(byte_len)
            .map_err(|_| HostError::Protocol("allocation length does not fit the host"))?;
        if byte_len == 0 {
            return Err(HostError::Protocol("allocation length must be nonzero"));
        }

        let path = share_dir.join(format!("{id:016x}.bin"));
        // Reject a symlink, directory or special file before opening. The
        // single fixed file name cannot escape the canonical share directory.
        let before = std::fs::symlink_metadata(&path)?;
        if !before.file_type().is_file() {
            return Err(HostError::Protocol(
                "allocation backing must be a regular file",
            ));
        }
        if before.len() != byte_len as u64 {
            return Err(HostError::Protocol(
                "allocation backing size does not match registration",
            ));
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_NOFOLLOW)
            .open(&path)?;
        // `File::metadata` is an fstat on the opened object, so this closes the
        // check/open race for the final path component.
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(HostError::Protocol(
                "allocation backing is not a regular file",
            ));
        }
        if metadata.len() != byte_len as u64 {
            return Err(HostError::Protocol(
                "allocation backing size does not match registration",
            ));
        }

        let map_len = byte_len
            .checked_add(page_size - 1)
            .ok_or(HostError::Config("allocation mapping length overflows"))?
            / page_size
            * page_size;
        // SAFETY: `file` is open read/write, `map_len` is nonzero and rounded to
        // the page size, and the returned mapping is owned by `FileMapping`
        // until `Drop` unmaps it.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                map_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error().into());
        }
        if !(ptr as usize).is_multiple_of(page_size) {
            // SAFETY: `ptr` is the live mapping returned by `mmap` above.
            unsafe { munmap(ptr, map_len) };
            return Err(HostError::Config("file mapping is not device-page aligned"));
        }

        Ok(Self {
            _file: file,
            ptr: ptr as usize,
            map_len,
        })
    }

    fn ptr(&self) -> *mut u8 {
        self.ptr as *mut u8
    }

    fn map_len(&self) -> usize {
        self.map_len
    }

    /// Counts nonzero bytes in a bounded window of the mapped allocation.
    ///
    /// The window starts at `offset` and is at most
    /// [`crate::macos::trace::MAX_BUFFER_PROBE_BYTES`] long, clamped to the
    /// mapping. Only the count is returned: no byte, pointer or content reaches
    /// the caller or telemetry. `None` means the range was not readable
    /// (out of bounds, empty or zero length), never a zero count.
    fn probe_nonzero_bytes(
        &self,
        offset: u64,
        length: u64,
    ) -> Option<crate::macos::trace::BufferByteProbe> {
        let cap = crate::macos::trace::MAX_BUFFER_PROBE_BYTES;
        let map_len = self.map_len as u64;
        if length == 0 || offset >= map_len {
            return None;
        }
        let window = length.min(cap).min(map_len - offset);
        let window = u32::try_from(window).ok().filter(|window| *window > 0)?;
        // SAFETY: `self.ptr` maps `self.map_len` bytes for the lifetime of
        // `self`, and `offset + window <= map_len` by the clamp above. The slice
        // is read exactly once and only a nonzero count is derived from it.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (self.ptr as *const u8).add(offset as usize),
                window as usize,
            )
        };
        let nonzero_bytes = bytes.iter().filter(|byte| **byte != 0).count() as u32;
        Some(crate::macos::trace::BufferByteProbe {
            probed_bytes: window,
            nonzero_bytes,
        })
    }
}

impl Drop for FileMapping {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`map_len` describe the mapping created in `open`; Drop
        // runs once and the file descriptor is still open until after this.
        unsafe { munmap(self.ptr as *mut c_void, self.map_len) };
    }
}

/// Reads `{ticket:016x}.metallib` from the canonical share directory.
///
/// The path is derived only from the validated numeric ticket. The final
/// component must be a regular file and is opened `O_NOFOLLOW`; size and type
/// are rechecked on the open descriptor before reading, so replacing the path
/// with a symlink or growing the file cannot smuggle other bytes in.
fn read_pipeline_file(share_dir: &Path, ticket: u64) -> Result<Vec<u8>, HostError> {
    let _read = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Read);
    let path = share_dir.join(format!("{ticket:016x}.metallib"));
    let before = std::fs::symlink_metadata(&path)?;
    if !before.file_type().is_file() {
        return Err(HostError::Protocol(
            "pipeline backing must be a regular file",
        ));
    }
    let announced = before.len();
    if announced == 0 || announced > MAX_METALLIB_BYTES {
        return Err(HostError::Protocol(
            "pipeline backing is empty or exceeds the 16 MiB limit",
        ));
    }

    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(&path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HostError::Protocol(
            "pipeline backing is not a regular file",
        ));
    }
    if metadata.len() != announced || metadata.len() > MAX_METALLIB_BYTES {
        return Err(HostError::Protocol(
            "pipeline backing changed size while opening",
        ));
    }

    let mut bytes = Vec::with_capacity(announced as usize);
    let read = (&mut file)
        .take(MAX_METALLIB_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if read as u64 != announced || bytes.is_empty() || bytes.len() as u64 > MAX_METALLIB_BYTES {
        return Err(HostError::Protocol(
            "pipeline backing changed size while reading",
        ));
    }
    Ok(bytes)
}

/// Whether `name` is the only shape a version 3 stage reference may take:
/// `stages/<64 lowercase hex digits>.bin`.
///
/// An absolute path, `..`, backslash, extra separator or symlink target cannot
/// be expressed, and the host re-joins it under the canonical share directory.
fn valid_stage_file_name(name: &str) -> bool {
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

/// Reads one `stages/<blake3>.bin` DXIL stage from the canonical share dir.
///
/// The name is validated before the join and the final component is opened
/// `O_NOFOLLOW`; the descriptor's own metadata is rechecked so a path swapped
/// to a symlink or FIFO after the first stat cannot smuggle bytes in. A stage
/// may be up to 16 MiB, which is exactly why it never travels in the control
/// frame.
fn read_stage_file(share_dir: &Path, name: &str) -> Result<Vec<u8>, HostError> {
    let _read = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Read);
    if !valid_stage_file_name(name) {
        return Err(HostError::Protocol(
            "stage file name is not a share-relative content hash",
        ));
    }
    let path = share_dir.join(name);
    let before = std::fs::symlink_metadata(&path)?;
    if !before.file_type().is_file() {
        return Err(HostError::Protocol("stage backing must be a regular file"));
    }
    let announced = before.len();
    if announced == 0 || announced > MAX_METALLIB_BYTES {
        return Err(HostError::Protocol(
            "stage backing is empty or exceeds the 16 MiB limit",
        ));
    }
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(&path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() != announced || metadata.len() > MAX_METALLIB_BYTES {
        return Err(HostError::Protocol("stage backing changed while opening"));
    }
    let mut bytes = Vec::with_capacity(announced as usize);
    let read = (&mut file)
        .take(MAX_METALLIB_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if read as u64 != announced || bytes.is_empty() || bytes.len() as u64 > MAX_METALLIB_BYTES {
        return Err(HostError::Protocol("stage backing changed while reading"));
    }
    Ok(bytes)
}

/// One process-wide translator pool, created on the first host-translated
/// pipeline (ADR-038).
///
/// The Win64 guest cannot run the x86_64 macOS converter, so the ARM64 daemon
/// owns the bounded Rosetta `--stdio` pool. Creating it lazily keeps a boot
/// that never needs a host translation from starting any worker.
static SHARED_COMPILER_POOL: OnceLock<Arc<CompilerPool>> = OnceLock::new();

fn shared_compiler_pool() -> Arc<CompilerPool> {
    Arc::clone(SHARED_COMPILER_POOL.get_or_init(|| Arc::new(CompilerPool::from_env())))
}

/// The shared pool's statistics, without creating it.
pub fn shared_pool_stats() -> Option<PoolStats> {
    SHARED_COMPILER_POOL.get().map(|pool| pool.stats())
}

/// Stable `pool_status` string for host telemetry.
pub fn shared_pool_status() -> &'static str {
    match SHARED_COMPILER_POOL.get() {
        Some(pool) if pool.worker_program().is_some() => "ready",
        Some(_) => "cache-only",
        None => "skipped",
    }
}

struct RegisteredAllocation {
    /// Logical length from the registration frame; bindings are checked
    /// against this, not the page-rounded mapping length.
    byte_len: u64,
    buffer_id: VmBufferId,
    /// Kept alive until the Metal wrapper has been unregistered.
    mapping: FileMapping,
}

/// Metadata of a texture registered through kind 8.
#[derive(Debug, Clone, Copy)]
struct RegisteredTexture {
    /// Generation the guest named in the registration; v3 attachments must
    /// repeat it so a stale handle can never resolve.
    generation: u32,
}

/// Summary of one completed session, for launcher diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionSummary {
    /// Submission frames answered with a wire reply.
    pub submissions: u64,
    /// Allocations registered during the session.
    pub allocations: usize,
    /// Sum of logical allocation lengths in bytes.
    pub bytes_mapped: u64,
    /// Host-side shader translations answered on this session's connection
    /// (Cycle 61). A translation connection answers only these.
    pub shader_translations: u64,
}

/// Live counters of one session, readable after `serve_once` returns in either
/// direction.
///
/// [`SessionSummary`] is only returned on a clean disconnect. A session that
/// fails on a transport or protocol error still answered frames, and this
/// snapshot lets the daemon publish them instead of reporting zeros.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionStats {
    /// Submission frames answered with a wire reply.
    pub submissions: u64,
    /// Answered frames whose status was not `Ok`.
    pub refused_submissions: u64,
    /// Framed local skips answered without executing anything.
    ///
    /// A skip is a version 3 submission that names no work because the guest
    /// refused the frame locally after it had already committed the sequence.
    /// It consumes exactly one sequence and is answered `Ok`, so the session
    /// stays open; it is not a host refusal and never moves
    /// [`Self::refused_submissions`].
    pub local_refusals: u64,
    /// Allocations registered during the session.
    pub allocations: usize,
    /// Sum of logical allocation lengths in bytes.
    pub bytes_mapped: u64,
    /// Bounded reason for the last refusal or GPU failure.
    pub last_error: Option<String>,
    /// Successfully host-translated stages per wire stage kind, in the order
    /// vertex, pixel, mesh, object, compute.
    pub host_translated_stages: [u64; 5],
    /// Host-translated pipelines registered on the native device.
    pub host_pipeline_translations_ok: u64,
    /// Host-side translation or registration refusals.
    pub host_pipeline_translations_refused: u64,
    /// Stages answered from the host pool's content-hashed disk cache.
    pub host_pipeline_cache_hits: u64,
    /// Compute-pipeline counters (ADR-067 diag): translated stages,
    /// registered PSOs, threadgroup parsed/missing and dispatch counts.
    pub compute: ComputeTelemetry,
    /// Every refused submission by fixed class and command family.
    pub refusals: SubmissionRefusalTelemetry,
    /// Root-argument plan entries the bound signature did not declare and the
    /// deterministic ladder rerouted instead of refusing the submission.
    ///
    /// The transport publishes the same number as `plan_fallbacks`; it is
    /// neither a refusal nor a plan-less binding.
    pub plan_fallbacks: u64,
    /// ADR-084: root-constants writes accepted inertly because the bound
    /// signature declares no constants parameter at all.
    ///
    /// The transport publishes the same number as
    /// `inert_undeclared_constants`; it is a named acceptance, never a refusal.
    pub inert_undeclared_constants: u64,
    /// Cycle 31B: every root-constants write, and how many of them reached a
    /// declared slot (`root_constants_applied`) versus an undeclared one
    /// (`root_constants_dropped_undeclared`).
    ///
    /// The three counters make the title's 32-bit constants countable instead
    /// of silently dropped; `writes - applied - dropped` is the number of
    /// writes a refused submission aborted. Declaring the slot is a later wave.
    pub root_constants_writes: u64,
    /// Cycle 31B: root-constants writes that reached a declared constants slot.
    pub root_constants_applied: u64,
    /// Cycle 31B: root-constants writes accepted inertly because the bound
    /// signature declares no constants parameter. The named reason beside the
    /// count is `no_declared_parameter` in `root_argument_census`.
    pub root_constants_dropped_undeclared: u64,
    /// ADR-085: descriptor-table sets accepted inertly because the bound
    /// signature declares no table parameter of the wire kind at all.
    pub inert_undeclared_table_kind: u64,
    /// Clear ops the host encoded into accepted v3 submissions (folded
    /// explicit clears plus pass-load clears).
    pub clear_ops_encoded: u64,
    /// Explicit clear commands folded into a continuation pass.
    pub clear_ops_folded: u64,
    /// Pass-load clears encoded in a render pass descriptor.
    pub clear_ops_pass_load: u64,
    /// Named classes of host pipeline-step refusals (translation, registration,
    /// stage file, reflection, vertex layout, protocol).
    pub pipeline_refusal_classes: BTreeMap<&'static str, u64>,
    /// Graphics pipelines whose descriptor came from the guest's `VMVD` v2
    /// layout.
    pub vertex_layout_guest: u64,
    /// Graphics pipelines that fell back to the vertex stage's `ISG1`
    /// signature because no guest layout was carried.
    pub vertex_layout_signature: u64,
    /// Guest slots whose runtime stride was unknown at PSO time; the host
    /// derived the packed stride for those slots only.
    pub vertex_layout_ia_stride_unknown: u64,
    /// `guest`, `signature` or `none`: the source of the last descriptor.
    pub vertex_layout_source: &'static str,
    /// Last bounded host-translation refusal reason.
    pub host_translation_reason: Option<String>,
    /// Kind 8 texture registrations refused during the session.
    pub texture_registration_refusals: u64,
    /// Last bounded texture-registration refusal reason, or `None`.
    pub texture_registration_reason: Option<String>,
    /// Usage widens that only updated the entry because the live `MTLTexture`
    /// already carried every requested bit (C70).
    pub usage_widened: u64,
    /// Usage widens that re-created the `MTLTexture` and copied its contents.
    pub usage_recreated: u64,
    /// Texel bytes copied by those re-creations, over every level and slice.
    pub usage_recreate_bytes: u64,
    /// Usage widens refused before encoding because contents could not be
    /// preserved, or creation/copy failed.
    pub usage_recreate_refused: u64,
    /// Refusals by stable class (`volume_3d`, `multisample`, ...).
    pub usage_recreate_refusal_classes: BTreeMap<&'static str, u64>,
    /// Pool status: `ready`, `cache-only` or `skipped`.
    pub pool_status: &'static str,
    /// Shared pool counters (all zero when the pool was never created).
    pub pool: PoolStats,
    /// Accepted title-memory map applications (ADR-058).
    pub title_map_applied: u64,
    /// Accepted map applications that changed the range set.
    pub title_map_updates: u64,
    /// Maps handed to the executor.
    pub title_map_published: u64,
    /// Ranges the last handed-over map named (the resolvable part).
    pub title_map_published_ranges: u64,
    /// Title-map chunks received, whatever their outcome.
    pub title_map_received: u64,
    /// Title-map chunks refused (malformed, overlapping or over a cap).
    pub title_map_refusals: u64,
    /// Allocations the installed map still waits for.
    pub title_map_missing: usize,
    /// Ranges the installed map names.
    pub title_map_ranges: usize,
    /// Newest mapping generation applied.
    pub title_generation: u32,
}

/// Host-side title-map delivery counters (ADR-055/ADR-058).
///
/// These split a boot that reads no live `MEMORY_SPACE` table: `received == 0`
/// means the guest never handed the host a VA map (no mapping existed, the
/// frame was never sent or the session was not the one that received it);
/// `received > applied + refused` means a chunk was stale; `applied > 0` with
/// `published == 0` means the map arrived but no range of it could be resolved
/// to a registered allocation; `published > 0` puts the fault in the shader's
/// `MEMORY_SPACE` declaration, not in the map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TitleMapTelemetry {
    /// Chunks received.
    pub received: u64,
    /// Chunks accepted (merged into the installed map).
    pub applied: u64,
    /// Accepted chunks that changed the range set.
    pub updates: u64,
    /// Chunks refused.
    pub refused: u64,
    /// Maps handed to the executor.
    pub published: u64,
    /// Ranges the last handed-over map named.
    pub published_ranges: u64,
    /// Ranges the installed map names.
    pub map_ranges: u64,
    /// Allocations the installed map still waits for.
    pub missing_allocations: u64,
    /// Newest mapping generation applied.
    pub generation: u32,
}

/// Compute-pipeline counters for one host session (ADR-067 diag, Boot #38).
///
/// These separate the three decisions that Boot #37 conflated into one empty
/// `compute/host-translation` refusal:
///
/// * `stages_translated` / `pipelines_registered` say a compute stage was
///   translated and its PSO registered;
/// * `threadgroup_parsed` / `threadgroup_missing` say whether the registration
///   found a `[numthreads]` (a missing size is a counted class, never a
///   refusal);
/// * `dispatch_attempted` / `dispatch_encoded` / `dispatch_refused` say whether
///   a `Dispatch` reached the host and encoded.
///
/// `refusal_classes` keeps the named class of every compute refusal, so a boot
/// can never report `refusals=1` with no reason: the class is a static word and
/// `last_refusal_reason` is the bounded text that travelled in the reply.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ComputeTelemetry {
    /// Compute stages the host translated (DXIL -> metallib) successfully.
    pub stages_translated: u64,
    /// Compute pipelines whose PSO registered on the native device.
    pub pipelines_registered: u64,
    /// Compute registrations whose container/state declared a `[numthreads]`.
    pub threadgroup_parsed: u64,
    /// Compute registrations that registered without a discoverable size.
    pub threadgroup_missing: u64,
    /// Compute registrations refused because the state carried a malformed
    /// `VCTG` record (truncated, wrong version or a zero dimension).
    pub threadgroup_invalid: u64,
    /// `Dispatch1d`/`Dispatch3d` commands the host considered; every one is
    /// either encoded or refused.
    pub dispatch_attempted: u64,
    /// Compute dispatch commands the executor encoded successfully.
    pub dispatch_encoded: u64,
    /// Compute dispatch commands the host refused (ledger, validation or
    /// executor). A nonzero value always has at least one named class.
    pub dispatch_refused: u64,
    /// Refusals by named compute cause family
    /// ([`COMPUTE_REFUSAL_CLASSES`]).
    pub refusal_classes: BTreeMap<&'static str, u64>,
    /// The bounded text of the last compute refusal, when there was one.
    pub last_refusal_reason: Option<String>,
}

impl ComputeTelemetry {
    /// True when every counted dispatch refusal also has a named class.
    ///
    /// ADR-008 requires a refusal to be named, never silent. A boot must not
    /// report `compute_dispatches_refused > 0` with an empty
    /// `compute_refusal_classes` map.
    pub fn refusals_are_classified(&self) -> bool {
        self.dispatch_refused == 0 || !self.refusal_classes.is_empty()
    }

    /// The counters as `telemetry.json` members (no trailing comma).
    ///
    /// A telemetry writer interpolates this verbatim, so the additive keys
    /// reach the boot file without another hand-written field list.
    pub fn json_fields(&self) -> String {
        let classes = self
            .refusal_classes
            .iter()
            .map(|(class, count)| format!("\"{class}\": {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        let reason = self.last_refusal_reason.as_deref().map_or_else(
            || "null".to_string(),
            |reason| format!("\"{}\"", reason.replace('"', "'")),
        );
        format!(
            "\"compute_stages_translated\": {},\n  \"compute_pipelines_registered\": {},\n  \
             \"compute_threadgroup_parsed\": {},\n  \"compute_threadgroup_missing\": {},\n  \
             \"compute_threadgroup_invalid\": {},\n  \"compute_dispatches_attempted\": {},\n  \
             \"compute_dispatches_encoded\": {},\n  \"compute_dispatches_refused\": {},\n  \
             \"compute_refusal_classes\": {{{classes}}},\n  \"compute_last_refusal_reason\": {reason}",
            self.stages_translated,
            self.pipelines_registered,
            self.threadgroup_parsed,
            self.threadgroup_missing,
            self.threadgroup_invalid,
            self.dispatch_attempted,
            self.dispatch_encoded,
            self.dispatch_refused,
        )
    }
}

/// Fixed refusal class: a command was prepared for the wrong encoder domain.
pub const REFUSAL_CLASS_SEGMENT: &str = "segment-domain";

/// Fixed compute-cause class: the translated root signature does not declare
/// the parameter a dispatch addressed (for example a root constant written for
/// an index the signature never declares).
pub const REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE: &str = "compute-root-signature";

/// Fixed compute-cause class: a declared root parameter was addressed with an
/// argument the host cannot bind (range, size, register or kind mismatch).
pub const REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT: &str = "compute-root-argument";

/// Fixed compute-cause class: a descriptor table, heap, SRV/UAV/CBV, sampler or
/// allocation binding did not resolve.
pub const REFUSAL_CLASS_COMPUTE_BINDING: &str = "compute-binding";

/// Fixed compute-cause class: no usable compute pipeline/PSO, or the encoder
/// state needed to dispatch it was missing.
pub const REFUSAL_CLASS_COMPUTE_PIPELINE: &str = "compute-pipeline";

/// Fixed compute-cause class: stage translation, reflection, stage file,
/// container/threadgroup metadata or entry-point lookup failed.
pub const REFUSAL_CLASS_COMPUTE_SHADER: &str = "compute-shader";

/// Fixed graphics-cause class: the translated *render* root signature does not
/// declare the parameter a render command addressed.
///
/// Boot #43 published 4,071 refusals as `compute-root-signature` even though
/// every one carried `domain=graphics slot=1` and the reason
/// `graphics root constants name no declared parameter in the render root
/// signature`: the classifier routed any root reason into the compute family,
/// so a render-pass failure was counted as a compute defect. A graphics reason
/// keeps its own word.
pub const REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE: &str = "graphics-root-signature";

/// Fixed graphics-cause class: a declared render root parameter was addressed
/// with an argument the host cannot bind (kind, size or offset mismatch).
pub const REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT: &str = "graphics-root-argument";

/// Fixed refusal class: the cause could not be placed in a named family.
///
/// This is the one bounded fallback for the compute cause families. The
/// pre-existing `execution` word remains the submission-path fallback for
/// diagnostics that name no compute, root, binding, pipeline or shader cause.
pub const REFUSAL_CLASS_UNKNOWN: &str = "unknown";

/// Every fixed compute/dispatch cause family, in publication order.
///
/// These are the words a boot reads in `compute_refusal_classes` and in the
/// submission path's `host_refusal_classes` rollup. The set is fixed and small
/// on purpose: Boot #42 published 4,065 refusals as `{"pipeline": 4065}` with
/// the reason `root constants name no declared root parameter`, which named the
/// dispatch path instead of the cause.
pub const COMPUTE_REFUSAL_CLASSES: [&str; 7] = [
    REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE,
    REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT,
    REFUSAL_CLASS_COMPUTE_BINDING,
    REFUSAL_CLASS_COMPUTE_PIPELINE,
    REFUSAL_CLASS_COMPUTE_SHADER,
    REFUSAL_CLASS_SEGMENT,
    REFUSAL_CLASS_UNKNOWN,
];

/// Fixed refusal class: the submission names no usable pipeline.
pub const REFUSAL_CLASS_PIPELINE: &str = "missing-pipeline";

/// Fixed refusal class: a count, range, format or ordering check failed.
pub const REFUSAL_CLASS_INVALID_ARGUMENT: &str = "invalid-argument";

/// Fixed refusal class: the backend does not support the requested feature.
pub const REFUSAL_CLASS_UNSUPPORTED: &str = "unsupported";

/// Fixed refusal class: an allocation, texture, sampler or surface handle did
/// not resolve.
pub const REFUSAL_CLASS_UNKNOWN_HANDLE: &str = "unknown-handle";

/// Fixed refusal class: a translation, registration, stage-file, reflection or
/// vertex-layout step failed.
pub const REFUSAL_CLASS_REGISTRATION: &str = "registration";

/// Fixed refusal class: the list ledger refused the claim (replay or capacity).
pub const REFUSAL_CLASS_LEDGER: &str = "ledger";

/// Fixed refusal class: the frame sequence is not the next expected one.
pub const REFUSAL_CLASS_SEQUENCE: &str = "sequence";

/// Fixed refusal class: the frame envelope could not be decoded.
pub const REFUSAL_CLASS_PROTOCOL: &str = "protocol";

/// Fixed refusal class: any other executor failure.
///
/// This is the one named fallback. A refusal is never published with no class,
/// so an unrecognised diagnostic is attributed to this word - a defect the boot
/// can see and count, never an empty map.
pub const REFUSAL_CLASS_EXECUTION: &str = "execution";

/// Every fixed refusal class, in publication order.
pub const REFUSAL_CLASSES: [&str; 18] = [
    REFUSAL_CLASS_SEGMENT,
    REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE,
    REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT,
    REFUSAL_CLASS_COMPUTE_BINDING,
    REFUSAL_CLASS_COMPUTE_PIPELINE,
    REFUSAL_CLASS_COMPUTE_SHADER,
    REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE,
    REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT,
    REFUSAL_CLASS_UNKNOWN,
    REFUSAL_CLASS_PIPELINE,
    REFUSAL_CLASS_INVALID_ARGUMENT,
    REFUSAL_CLASS_UNSUPPORTED,
    REFUSAL_CLASS_UNKNOWN_HANDLE,
    REFUSAL_CLASS_REGISTRATION,
    REFUSAL_CLASS_LEDGER,
    REFUSAL_CLASS_SEQUENCE,
    REFUSAL_CLASS_PROTOCOL,
    REFUSAL_CLASS_EXECUTION,
];

/// Fixed command-family word: a non-indexed draw.
pub const REFUSAL_FAMILY_DRAW: &str = "draw";

/// Fixed command-family word: an indexed draw.
pub const REFUSAL_FAMILY_DRAW_INDEXED: &str = "draw_indexed";

/// Fixed command-family word: a compute or mesh dispatch.
pub const REFUSAL_FAMILY_DISPATCH: &str = "dispatch";

/// Fixed command-family word: a colour or depth/stencil clear.
pub const REFUSAL_FAMILY_CLEAR: &str = "clear";

/// Fixed command-family word: a copy or resolve.
pub const REFUSAL_FAMILY_COPY: &str = "copy";

/// Fixed command-family word: a render pass.
pub const REFUSAL_FAMILY_PASS: &str = "pass";

/// Fixed command-family word: a present.
pub const REFUSAL_FAMILY_PRESENT: &str = "present";

/// Fixed command-family word: the refusal carried no work command.
pub const REFUSAL_FAMILY_NONE: &str = "none";

/// Every fixed command-family word, in publication order.
pub const REFUSAL_FAMILIES: [&str; 8] = [
    REFUSAL_FAMILY_DRAW,
    REFUSAL_FAMILY_DRAW_INDEXED,
    REFUSAL_FAMILY_DISPATCH,
    REFUSAL_FAMILY_CLEAR,
    REFUSAL_FAMILY_COPY,
    REFUSAL_FAMILY_PASS,
    REFUSAL_FAMILY_PRESENT,
    REFUSAL_FAMILY_NONE,
];

/// The command families one refused frame carried.
///
/// A mixed D3D12 list can carry draws and dispatches together, so attribution
/// counts every family present. `primary` names the single family a boot should
/// read first when it needs one word; the map keeps the exact set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct WorkFamilies {
    draw: u64,
    draw_indexed: u64,
    dispatch: u64,
    clear: u64,
    copy: u64,
    pass: u64,
    present: u64,
}

impl WorkFamilies {
    /// Counts the work commands of one version 3 submission.
    fn from_v3(commands: &[CommandV3]) -> Self {
        let mut families = Self::default();
        for command in commands {
            match command {
                CommandV3::Draw(_) | CommandV3::DrawInstanced(_) => families.draw += 1,
                CommandV3::DrawIndexed(_)
                | CommandV3::DrawIndexedInstanced(_)
                | CommandV3::ExecuteIndirectDrawIndexed(_) => families.draw_indexed += 1,
                CommandV3::Dispatch1d(_)
                | CommandV3::Dispatch3d(_)
                | CommandV3::DispatchMesh(_)
                | CommandV3::ExecuteIndirectDispatch(_)
                | CommandV3::ExecuteIndirectDispatchMesh(_) => families.dispatch += 1,
                CommandV3::ClearRenderTargetView(_) | CommandV3::ClearDepthStencilView(_) => {
                    families.clear += 1
                }
                CommandV3::CopyBuffer(_)
                | CommandV3::CopyTexture(_)
                | CommandV3::CopyTextureRegion(_)
                | CommandV3::CopyBufferToTexture(_)
                | CommandV3::CopyTextureToBuffer(_)
                | CommandV3::ResolveSubresource(_) => families.copy += 1,
                CommandV3::BeginRenderPass(_) => families.pass += 1,
                CommandV3::Present(_) => families.present += 1,
                CommandV3::ExecuteIndirectDraw(_) => families.draw += 1,
                _ => {}
            }
        }
        families
    }

    /// Counts the work commands of one legacy submission.
    fn from_v1(commands: &[crate::wire::Command]) -> Self {
        let mut families = Self::default();
        for command in commands {
            match command {
                crate::wire::Command::Draw(_) => families.draw += 1,
                crate::wire::Command::DrawIndexed(_) => families.draw_indexed += 1,
                crate::wire::Command::Dispatch1d(_)
                | crate::wire::Command::Dispatch3d(_)
                | crate::wire::Command::DispatchMesh(_) => families.dispatch += 1,
                _ => {}
            }
        }
        families
    }

    /// Whether the frame carried no work command at all.
    fn is_empty(&self) -> bool {
        self.counts().iter().all(|(_, count)| *count == 0)
    }

    /// The seven counted families in fixed publication order.
    fn counts(&self) -> [(&'static str, u64); 7] {
        [
            (REFUSAL_FAMILY_DRAW, self.draw),
            (REFUSAL_FAMILY_DRAW_INDEXED, self.draw_indexed),
            (REFUSAL_FAMILY_DISPATCH, self.dispatch),
            (REFUSAL_FAMILY_CLEAR, self.clear),
            (REFUSAL_FAMILY_COPY, self.copy),
            (REFUSAL_FAMILY_PASS, self.pass),
            (REFUSAL_FAMILY_PRESENT, self.present),
        ]
    }

    /// The one family a single-word reading should name.
    ///
    /// Indexed draws outrank plain draws because Boot #41's black attachment
    /// came from indexed geometry; a frame with no work command is `none`.
    fn primary(&self) -> &'static str {
        for (family, count) in [
            (REFUSAL_FAMILY_DRAW_INDEXED, self.draw_indexed),
            (REFUSAL_FAMILY_DRAW, self.draw),
            (REFUSAL_FAMILY_DISPATCH, self.dispatch),
            (REFUSAL_FAMILY_CLEAR, self.clear),
            (REFUSAL_FAMILY_COPY, self.copy),
            (REFUSAL_FAMILY_PASS, self.pass),
            (REFUSAL_FAMILY_PRESENT, self.present),
        ] {
            if count > 0 {
                return family;
            }
        }
        REFUSAL_FAMILY_NONE
    }
}

/// Whether a refusal diagnostic names the graphics (render) root domain.
///
/// The executor prefixes its diagnostics with transport context
/// (`Metal execution failed: invalid argument: ...`), so the domain is read
/// from any `": "`-separated segment as well as from the start of the reason.
/// A render-signature or render-encoder phrase names the domain even when no
/// leading `graphics ` word survived the prefix.
fn names_graphics_root_domain(reason: &str) -> bool {
    reason.starts_with("graphics ")
        || reason
            .split(": ")
            .any(|segment| segment.starts_with("graphics "))
        || reason.contains("render root signature")
        || reason.contains("render signature")
        || reason.contains("render encoder")
}

/// Classifies one root-signature/root-argument reason that names the render
/// domain into the graphics cause families.
///
/// Only the two families whose word carries the domain are returned; every
/// other graphics-domain cause keeps the domain-neutral word the generic
/// classifier already names (`unsupported`, `registration`, `invalid-argument`,
/// ...). `None` means the reason is not a render root-parameter defect.
pub fn classify_graphics_root_refusal(reason: &str) -> Option<&'static str> {
    let reason = reason.to_ascii_lowercase();
    let contains = |needle: &str| reason.contains(needle);
    // A render parameter the translated signature does not declare at all.
    // Boot #43's 4,071 refusals carried exactly this reason.
    if contains("no declared root parameter")
        || contains("does not declare")
        || contains("declares no ")
        || contains("root signature")
        || contains("root-signature")
        || contains("root signature map")
    {
        return Some(REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE);
    }
    // A declared render root parameter addressed with a rejected argument.
    if contains("root constant")
        || contains("root argument")
        || contains("root buffer")
        || contains("root descriptor")
        || contains("root view")
        || contains("root parameter")
    {
        return Some(REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT);
    }
    None
}

/// Classifies one compute/dispatch refusal into a fixed cause family.
///
/// The words are [`COMPUTE_REFUSAL_CLASSES`], never title text and never an
/// unbounded key. Ordering matters: a reason that names the wrong encoder
/// domain is attributed to `segment-domain` even when it also names a pipeline;
/// a root parameter the signature never declares is a signature defect, not an
/// argument defect; a binding that did not resolve is a binding defect before
/// it is a generic pipeline defect. The final arm is the named `unknown`
/// fallback, so a compute refusal is never published without a class.
pub fn classify_compute_refusal(reason: &str) -> &'static str {
    let reason = reason.to_ascii_lowercase();
    let contains = |needle: &str| reason.contains(needle);
    if contains("not valid in a compute segment")
        || contains("not valid in a render segment")
        || contains("not valid in a blit segment")
        || contains("inside an open render pass")
        || contains("requires an open render pass")
        || contains("command is not valid")
    {
        return REFUSAL_CLASS_SEGMENT;
    }
    // A root parameter the translated signature does not declare at all.
    // Boot #42's 4,065 refusals carried exactly this reason.
    if contains("no declared root parameter")
        || contains("does not declare")
        || contains("declares no ")
        || contains("root signature")
        || contains("root-signature")
        || contains("root signature map")
    {
        return REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE;
    }
    // A declared root parameter addressed with an argument the host rejected.
    if contains("root constant")
        || contains("root argument")
        || contains("root buffer")
        || contains("root descriptor")
        || contains("root view")
        || contains("root parameter")
    {
        return REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT;
    }
    // A descriptor table, heap, view or allocation binding did not resolve.
    if contains("descriptor table")
        || contains("descriptor heap")
        || contains("binding")
        || contains("unregistered allocation")
        || contains("unregistered texture")
        || contains("unregistered sampler")
        || contains("unknown handle")
        || contains("srv")
        || contains("uav")
        || contains("cbv")
        || contains("sampler")
    {
        return REFUSAL_CLASS_COMPUTE_BINDING;
    }
    // Stage translation, reflection, container or entry-point failure.
    if contains("shader")
        || contains("translat")
        || contains("reflection")
        || contains("stage-file")
        || contains("stage file")
        || contains("metallib")
        || contains("compil")
        || contains("dxil")
        || contains("entry point")
        || contains("threadgroup")
        || contains("numthreads")
    {
        return REFUSAL_CLASS_COMPUTE_SHADER;
    }
    // No usable compute pipeline/PSO or dispatch state.
    if contains("pipeline") || contains("pso") || contains("compute state") {
        return REFUSAL_CLASS_COMPUTE_PIPELINE;
    }
    REFUSAL_CLASS_UNKNOWN
}

/// Maps one fixed class word into the compute cause families.
///
/// The submission path keeps its full class census in `refusal_classes`; this
/// rollup gives a boot the same bounded seven-word view the compute path uses,
/// with a class outside the set attributed to `unknown`.
pub fn host_refusal_family(class: &str) -> &'static str {
    match class {
        REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE => REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE,
        REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT => REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT,
        REFUSAL_CLASS_COMPUTE_BINDING => REFUSAL_CLASS_COMPUTE_BINDING,
        REFUSAL_CLASS_COMPUTE_PIPELINE => REFUSAL_CLASS_COMPUTE_PIPELINE,
        REFUSAL_CLASS_COMPUTE_SHADER => REFUSAL_CLASS_COMPUTE_SHADER,
        REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE => REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE,
        REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT => REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT,
        REFUSAL_CLASS_SEGMENT => REFUSAL_CLASS_SEGMENT,
        _ => REFUSAL_CLASS_UNKNOWN,
    }
}

/// Classifies one refusal diagnostic into a fixed, non-empty class word.
///
/// The words are a fixed vocabulary, never title-supplied text: a boot can
/// count them without an unbounded key space. Ordering matters - a reason that
/// names the wrong encoder domain is classified by that cause even when it also
/// mentions a pipeline. A reason that names the *render* root domain is
/// classified by [`classify_graphics_root_refusal`] first, so Boot #43's
/// `graphics root constants name no declared parameter in the render root
/// signature` becomes `graphics-root-signature`, never the compute family. A
/// reason that names a compute/root/dispatch cause is then classified by
/// [`classify_compute_refusal`], so Boot #42's `root constants name no declared
/// root parameter` becomes `compute-root-signature` rather than the coarse
/// `invalid-argument`. The last arm is the named `execution` fallback, so no
/// refusal is ever published without a class.
pub fn classify_refusal(reason: &str) -> &'static str {
    let reason = reason.to_ascii_lowercase();
    let contains = |needle: &str| reason.contains(needle);
    if contains("not valid in a compute segment")
        || contains("not valid in a render segment")
        || contains("not valid in a blit segment")
        || contains("inside an open render pass")
        || contains("requires an open render pass")
        || contains("command is not valid")
    {
        return REFUSAL_CLASS_SEGMENT;
    }
    // The domain decides the family: a render-domain root reason is never
    // published as a compute defect.
    if names_graphics_root_domain(&reason)
        && let Some(class) = classify_graphics_root_refusal(&reason)
    {
        return class;
    }
    // Only reasons that name compute work are delegated; a graphics reason
    // mentioning a pipeline stays `missing-pipeline`.
    let names_compute = contains("compute")
        || contains("dispatch")
        || contains("root constant")
        || contains("root argument")
        || contains("root signature")
        || contains("root-signature")
        || contains("root parameter")
        || contains("threadgroup")
        || contains("numthreads");
    if names_compute {
        let class = classify_compute_refusal(&reason);
        if class != REFUSAL_CLASS_UNKNOWN {
            return class;
        }
    }
    if contains("not supported") || contains("unsupported") {
        return REFUSAL_CLASS_UNSUPPORTED;
    }
    if contains("unknownhandle")
        || contains("unregistered allocation")
        || contains("unregistered texture")
        || contains("unregistered sampler")
        || contains("unknown handle")
        || contains("unknown pipeline")
    {
        return REFUSAL_CLASS_UNKNOWN_HANDLE;
    }
    if contains("envelope")
        || contains("malformed")
        || contains("trailing byte")
        || contains("protocol")
        || contains("decod")
    {
        return REFUSAL_CLASS_PROTOCOL;
    }
    if contains("sequence") {
        return REFUSAL_CLASS_SEQUENCE;
    }
    if contains("ledger") || contains("already executed") {
        return REFUSAL_CLASS_LEDGER;
    }
    if contains("translat")
        || contains("registration")
        || contains("reflection")
        || contains("stage-file")
        || contains("stage file")
        || contains("entry point")
        || contains("vertex layout")
    {
        return REFUSAL_CLASS_REGISTRATION;
    }
    if contains("pipeline") {
        return REFUSAL_CLASS_PIPELINE;
    }
    if contains("requires a preceding")
        || contains("must be")
        || contains("must not")
        || contains("exceeds")
        || contains("overflow")
        || contains("nonzero")
        || contains("out of range")
        || contains("aligned")
        || contains("range")
        || contains("invalid")
        || contains("clear")
        || contains("dispatch")
        || contains("draw")
        || contains("copy")
    {
        return REFUSAL_CLASS_INVALID_ARGUMENT;
    }
    REFUSAL_CLASS_EXECUTION
}

/// Classifies one host pipeline-step refusal.
///
/// Translation, registration, stage-file, reflection and vertex-layout failures
/// all share the `registration` class; the two classes that change what an
/// operator should read first are `unsupported` (the backend cannot do it) and
/// `protocol` (the frame itself was malformed). Never empty.
pub fn classify_pipeline_refusal(reason: &str) -> &'static str {
    let reason = reason.to_ascii_lowercase();
    if reason.contains("not supported") || reason.contains("unsupported") {
        REFUSAL_CLASS_UNSUPPORTED
    } else if reason.contains("envelope")
        || reason.contains("malformed")
        || reason.contains("validation")
        || reason.contains("decod")
        || reason.contains("truncated")
        || reason.contains("unknown pipeline kind")
    {
        REFUSAL_CLASS_PROTOCOL
    } else {
        REFUSAL_CLASS_REGISTRATION
    }
}

/// Per-class refusal accounting for one host session.
///
/// Unlike [`ComputeTelemetry`], this covers *every* refused submission and
/// pipeline step, not only frames that carry a compute dispatch. Boot #41
/// reported 4,166 refusals as `{"pipeline": 4166}` even though the reason was
/// `command is not valid in a compute segment`; that class came from the
/// dispatch path alone, and a graphics-only refusal had no class at all. Every
/// refusal now advances `refusals` and names exactly one class, and `unnamed`
/// must stay zero (`refusals_are_classified`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubmissionRefusalTelemetry {
    /// Refusals recorded by a named class.
    pub refusals: u64,
    /// Refusals that could not be named. Always zero; a nonzero value is a bug.
    pub unnamed: u64,
    /// Refusals per fixed class word.
    pub classes: BTreeMap<&'static str, u64>,
    /// Indexed draws the refused submissions carried, summed.
    ///
    /// A refused frame that carried `n` indexed draws adds `n`, so a boot can
    /// say whether the black swapchain had indexed geometry behind a refusal
    /// rather than only that the frame was refused. A single bounded counter,
    /// never a per-frame list.
    pub refused_indexed_draws: u64,
    /// Refused frames per command family the frame carried.
    ///
    /// A mixed frame counts in every family it carried, so these counts can sum
    /// to more than `refusals`. [`Self::last_family`] names the single family to
    /// read first.
    pub families: BTreeMap<&'static str, u64>,
    /// Class of the last refusal.
    pub last_class: Option<&'static str>,
    /// Primary family of the last refusal.
    pub last_family: Option<&'static str>,
    /// The bounded text of the last refusal.
    pub last_reason: Option<String>,
}

impl SubmissionRefusalTelemetry {
    /// True when every counted refusal also has a named class.
    pub fn refusals_are_classified(&self) -> bool {
        self.refusals == 0 || (self.unnamed == 0 && !self.classes.is_empty())
    }

    /// Adds another session's counts into this one.
    pub fn merge(&mut self, other: &Self) {
        self.refusals = self.refusals.saturating_add(other.refusals);
        self.unnamed = self.unnamed.saturating_add(other.unnamed);
        self.refused_indexed_draws = self
            .refused_indexed_draws
            .saturating_add(other.refused_indexed_draws);
        for (class, count) in &other.classes {
            let slot = self.classes.entry(class).or_insert(0);
            *slot = slot.saturating_add(*count);
        }
        for (family, count) in &other.families {
            let slot = self.families.entry(family).or_insert(0);
            *slot = slot.saturating_add(*count);
        }
        if let Some(class) = other.last_class {
            self.last_class = Some(class);
        }
        if let Some(family) = other.last_family {
            self.last_family = Some(family);
        }
        if let Some(reason) = &other.last_reason {
            self.last_reason = Some(reason.clone());
        }
    }

    /// The counters as `telemetry.json` members (no trailing comma).
    pub fn json_fields(&self) -> String {
        let classes = self
            .classes
            .iter()
            .map(|(class, count)| format!("\"{class}\": {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        // The bounded seven-word view of the same refusals. A class outside the
        // compute cause families is attributed to `unknown`; the full census is
        // still published as `refusal_classes`.
        let mut families: BTreeMap<&'static str, u64> = BTreeMap::new();
        for (class, count) in &self.classes {
            let slot = families.entry(host_refusal_family(class)).or_insert(0);
            *slot = slot.saturating_add(*count);
        }
        let host_classes = families
            .iter()
            .map(|(class, count)| format!("\"{class}\": {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        let refusal_families = self
            .families
            .iter()
            .map(|(family, count)| format!("\"{family}\": {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        let class = self
            .last_class
            .map_or_else(|| "null".to_string(), |class| format!("\"{class}\""));
        let family = self
            .last_family
            .map_or_else(|| "null".to_string(), |family| format!("\"{family}\""));
        let reason = self.last_reason.as_deref().map_or_else(
            || "null".to_string(),
            |reason| format!("\"{}\"", reason.replace('"', "'")),
        );
        format!(
            "\"refusals_classified\": {},\n  \"unnamed_refusals\": {},\n  \
             \"refused_indexed_draws\": {},\n  \
             \"refusal_classes\": {{{classes}}},\n  \
             \"host_refusal_classes\": {{{host_classes}}},\n  \
             \"refusal_families\": {{{refusal_families}}},\n  \
             \"last_refusal_class\": {class},\n  \
             \"last_refusal_family\": {family},\n  \
             \"last_refusal_reason\": {reason}",
            self.refusals, self.unnamed, self.refused_indexed_draws
        )
    }
}

/// Synchronous single-peer host session.
///
/// The caller accepts one loopback stream and passes it to
/// [`IpcHost::serve_once`]. The host holds all mappings and Metal wrappers until
/// [`IpcHost::release_all`] or drop. A daemon serving several connections keeps
/// one `IpcHost` per connection and may share the executor's device and the
/// content-pipeline handle space across them.
pub struct IpcHost<E: BatchExecutor> {
    secret: HostSecret,
    share_dir: PathBuf,
    io_timeout: Duration,
    page_size: usize,
    executor: E,
    allocations: BTreeMap<u64, RegisteredAllocation>,
    /// Textures registered by kind 8, keyed by the handle a v3 attachment names.
    textures: BTreeMap<u64, RegisteredTexture>,
    /// Sampler states registered by kind 10, keyed by their handle.
    ///
    /// The descriptor is kept so a re-registration of the same handle is
    /// idempotent only when the content matches; a conflicting content is an
    /// explicit rejection rather than a silent replacement.
    samplers: BTreeMap<u64, SamplerDesc>,
    /// Present surfaces registered by kind 9, mapped to their texture handle.
    surfaces: BTreeMap<u64, u64>,
    last_allocation_id: u64,
    last_pipeline_ticket: u64,
    /// Host-side shader translations answered on this session (Cycle 61).
    shader_translations: u64,
    /// Next wire handle for a content-hashed version 2 or version 3 pipeline
    /// (graphics, mesh and compute). The v1 compute request keeps using the
    /// executor's own `load_pipeline` id space.
    ///
    /// A daemon that serves several connections shares one device registry, so
    /// two sessions must never name the same handle;
    /// [`Self::with_content_pipeline_handles`] injects one process-wide
    /// counter. A standalone host (tests) gets a private counter starting at 1.
    next_content_pipeline: Arc<AtomicU64>,
    /// Why the last kind 4 request was refused, with the executor's stage-named
    /// diagnostic when there is one. The wire answer stays one status byte.
    last_pipeline_rejection: Option<String>,
    /// Opt-in shared completion page registered by kind 6.
    ///
    /// The mapping is reference-counted because the executor keeps a clone while
    /// it publishes completions from its GPU completion handler.
    fence_page: Option<Arc<FencePageMapping>>,
    /// True when the executor publishes `completed_fence` itself.
    ///
    /// An asynchronous transport (ADR-017) publishes from the GPU completion
    /// handler, so the host must not publish after the executor merely accepted
    /// the submission. A synchronous executor keeps the old contract and the
    /// host publishes on `ReplyStatus::Ok`.
    fence_page_attached: bool,
    next_sequence: u32,
    submissions: u64,
    /// Answered frames whose status was not `Ok`.
    refused_submissions: u64,
    /// Framed local skips (zero-command version 3 submissions) answered `Ok`.
    ///
    /// A skip keeps the sequence stream dense after a guest-side refusal but
    /// performs no GPU work, so it is counted on its own instead of as a host
    /// refusal: `host_refused=false` stays meaningful.
    local_refusals: u64,
    /// Bounded reason for the last refusal or GPU failure; sticky across a
    /// later success so telemetry keeps the first diagnosable fault.
    last_error: Option<String>,
    /// The host-owned Rosetta translator pool (ADR-038).
    ///
    /// `None` until the first version 3 pipeline request; `with_compiler_pool`
    /// lets a test inject a pool with a fake worker.
    compiler_pool: Option<Arc<CompilerPool>>,
    /// Host-translated stages per wire stage kind (vertex, pixel, mesh, object,
    /// compute).
    host_translated_stages: [u64; 5],
    /// Host-translated pipelines that registered on the native device.
    host_pipeline_translations_ok: u64,
    /// Host-side translation or registration refusals.
    host_pipeline_translations_refused: u64,
    /// Stages answered by the host pool's content-hashed disk cache.
    host_pipeline_cache_hits: u64,
    /// Compute stages translated (DXIL -> metallib) in this session.
    host_compute_stages_translated: u64,
    /// Compute PSOs that registered on the native device in this session.
    host_compute_pipelines_registered: u64,
    /// Compute pipelines whose translated container declared a threadgroup
    /// size the host parsed and stored.
    host_compute_threadgroup_parsed: u64,
    /// Compute pipelines registered without a discoverable threadgroup size;
    /// their `Dispatch` commands are refused with a named reason.
    host_compute_threadgroup_missing: u64,
    /// Compute registrations refused because their `VCTG` record was malformed.
    host_compute_threadgroup_invalid: u64,
    /// `Dispatch1d`/`Dispatch3d` commands seen in a submitted list.
    host_compute_dispatch_attempted: u64,
    /// Those commands the executor encoded successfully.
    host_compute_dispatch_encoded: u64,
    /// Those commands in a submission the executor refused.
    host_compute_dispatch_refused: u64,
    /// Named compute refusal classes ([`COMPUTE_REFUSAL_CLASSES`]).
    host_compute_refusal_classes: BTreeMap<&'static str, u64>,
    /// The bounded text of the last compute refusal.
    host_compute_refusal_reason: Option<String>,
    /// Every refused submission by fixed class word.
    host_refusal_classes: BTreeMap<&'static str, u64>,
    /// Refused submissions per command family they carried.
    host_refusal_families: BTreeMap<&'static str, u64>,
    /// Refusals that had no class. Always zero.
    host_refusal_unnamed: u64,
    /// Indexed draws carried by refused submissions, summed.
    host_refusal_indexed_draws: u64,
    /// Clear ops on accepted v3 submissions: explicit clears folded into a
    /// continuation pass plus pass-load clears encoded in the pass descriptor.
    host_clear_ops_encoded: u64,
    /// Explicit `Clear*View` commands on accepted submissions (folded into a
    /// continuation pass by the planner).
    host_clear_ops_folded: u64,
    /// `BeginRenderPass` load actions equal to `Clear` on accepted submissions
    /// (executed by the pass itself, not folded into a separate clear).
    host_clear_ops_pass_load: u64,
    /// Class of the last refusal.
    host_refusal_last_class: Option<&'static str>,
    /// Primary family of the last refusal.
    host_refusal_last_family: Option<&'static str>,
    /// The bounded text of the last refusal.
    host_refusal_reason: Option<String>,
    /// Named classes of host pipeline-step refusals.
    host_pipeline_refusal_classes: BTreeMap<&'static str, u64>,
    /// Graphics pipelines whose descriptor came from the guest's layout.
    vertex_layout_guest: u64,
    /// Graphics pipelines whose descriptor came from the `ISG1` signature.
    vertex_layout_signature: u64,
    /// Guest slots whose runtime stride was unknown, per registration.
    vertex_layout_ia_stride_unknown: u64,
    /// The source of the last registered descriptor.
    vertex_layout_source: &'static str,
    /// Last bounded host-translation refusal reason.
    host_translation_reason: Option<String>,
    /// Kind 8 texture registrations refused during this session.
    texture_registration_refusals: u64,
    /// Last bounded texture-registration refusal reason, or `None`.
    last_texture_refusal_reason: Option<String>,
    /// ADR-055: the guest's title-memory map, one row per guest address.
    title_map: BTreeMap<u64, crate::title_map::Range>,
    /// Newest mapping generation applied.
    title_generation: u32,
    /// Map chunks refused (malformed, overlapping or over a cap).
    title_map_refusals: u64,
    /// Last bounded title-map refusal reason.
    last_title_refusal: Option<String>,
    /// Allocation ids the installed map still names before they register.
    ///
    /// The resolvable ranges of the map are published; a range whose
    /// allocation is in this set stays unnamed and reads the null block. A
    /// registration that is not in the set does no work (ADR-058, bounded
    /// liveness).
    title_missing: BTreeSet<u64>,
    /// Accepted map applications.
    title_map_applied: u64,
    /// Accepted map applications that changed the range set.
    title_map_updates: u64,
    /// Maps handed to the executor.
    title_map_published: u64,
    /// Ranges the last handed-over map named.
    title_map_published_ranges: u64,
    /// Title-map chunks received, whatever their outcome.
    title_map_received: u64,
    ledger: ListLedger,
}

impl<E: BatchExecutor> IpcHost<E> {
    /// Canonicalizes the launcher-controlled share directory and opens the
    /// executor's device page-size requirement.
    pub fn new(
        secret: HostSecret,
        share_dir: impl AsRef<Path>,
        executor: E,
    ) -> Result<Self, HostError> {
        let share_dir = std::fs::canonicalize(share_dir.as_ref())?;
        if !std::fs::metadata(&share_dir)?.is_dir() {
            return Err(HostError::Config("share dir is not a directory"));
        }
        let page_size = usize::try_from(executor.page_size()?)
            .map_err(|_| HostError::Config("device page size does not fit the host"))?;
        if page_size == 0 || !page_size.is_power_of_two() {
            return Err(HostError::Config(
                "device page size is zero or not a power of two",
            ));
        }

        Ok(Self {
            secret,
            share_dir,
            io_timeout: DEFAULT_IO_TIMEOUT,
            page_size,
            executor,
            allocations: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            surfaces: BTreeMap::new(),
            last_allocation_id: 0,
            last_pipeline_ticket: 0,
            shader_translations: 0,
            next_content_pipeline: Arc::new(AtomicU64::new(1)),
            last_pipeline_rejection: None,
            fence_page: None,
            fence_page_attached: false,
            next_sequence: 1,
            submissions: 0,
            refused_submissions: 0,
            local_refusals: 0,
            last_error: None,
            compiler_pool: None,
            host_translated_stages: [0; 5],
            host_pipeline_translations_ok: 0,
            host_pipeline_translations_refused: 0,
            host_pipeline_cache_hits: 0,
            host_compute_stages_translated: 0,
            host_compute_pipelines_registered: 0,
            host_compute_threadgroup_parsed: 0,
            host_compute_threadgroup_missing: 0,
            host_compute_threadgroup_invalid: 0,
            host_compute_dispatch_attempted: 0,
            host_compute_dispatch_encoded: 0,
            host_compute_dispatch_refused: 0,
            host_compute_refusal_classes: BTreeMap::new(),
            host_compute_refusal_reason: None,
            host_refusal_classes: BTreeMap::new(),
            host_refusal_families: BTreeMap::new(),
            host_refusal_unnamed: 0,
            host_refusal_indexed_draws: 0,
            host_clear_ops_encoded: 0,
            host_clear_ops_folded: 0,
            host_clear_ops_pass_load: 0,
            host_refusal_last_class: None,
            host_refusal_last_family: None,
            host_refusal_reason: None,
            host_pipeline_refusal_classes: BTreeMap::new(),
            vertex_layout_guest: 0,
            vertex_layout_signature: 0,
            vertex_layout_ia_stride_unknown: 0,
            vertex_layout_source: "none",
            host_translation_reason: None,
            texture_registration_refusals: 0,
            last_texture_refusal_reason: None,
            title_map: BTreeMap::new(),
            title_generation: 0,
            title_map_refusals: 0,
            last_title_refusal: None,
            title_missing: BTreeSet::new(),
            title_map_applied: 0,
            title_map_updates: 0,
            title_map_published: 0,
            title_map_published_ranges: 0,
            title_map_received: 0,
            ledger: ListLedger::new(),
        })
    }

    /// Injects the translator pool a host-translated pipeline uses.
    ///
    /// Production leaves this unset and takes the process-wide lazy pool; tests
    /// inject a pool with a fake worker so translation needs no hardware.
    pub fn with_compiler_pool(mut self, pool: Arc<CompilerPool>) -> Self {
        self.compiler_pool = Some(pool);
        self
    }

    /// The pool this host is using, if a host translation asked for one.
    pub fn compiler_pool(&self) -> Option<&Arc<CompilerPool>> {
        self.compiler_pool.as_ref()
    }

    /// Overrides the per-read/per-write socket timeout.
    pub fn with_io_timeout(mut self, timeout: Duration) -> Self {
        self.io_timeout = timeout;
        self
    }

    /// Shares one content-pipeline handle space across host sessions.
    ///
    /// The daemon serves each connection with its own [`IpcHost`] but one
    /// native device and registry, so a handle minted by a translation session
    /// must be unique with respect to the render session's handles. Passing the
    /// same `Arc<AtomicU64>` to every session gives that guarantee; without it
    /// the host keeps a private counter (the historical single-session
    /// behaviour).
    pub fn with_content_pipeline_handles(mut self, handles: Arc<AtomicU64>) -> Self {
        self.next_content_pipeline = handles;
        self
    }

    /// Mints the next content-pipeline handle in the shared id space.
    ///
    /// Zero is never a valid wire handle, so a wrapped counter skips it.
    fn allocate_content_pipeline_handle(&self) -> u64 {
        loop {
            let handle = self.next_content_pipeline.fetch_add(1, Ordering::Relaxed);
            if handle != 0 {
                return handle;
            }
        }
    }

    /// Returns a handle whose registration failed, when no later allocation
    /// raced past it.
    ///
    /// A refused frame must consume no pipeline id (the historical single
    /// session contract). The compare-exchange gives the handle back only while
    /// it is still the newest one; under concurrency a lost race leaves a gap,
    /// which is harmless because handles only have to be unique and nonzero.
    fn release_content_pipeline_handle(&self, handle: u64) {
        let _ = self.next_content_pipeline.compare_exchange(
            handle.wrapping_add(1),
            handle,
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    /// Why the last kind 4 request was refused, if it was.
    ///
    /// The wire reply is one status byte, so this host-side record carries the
    /// executor's stage-named diagnostic (a pixel library that does not contain
    /// the pixel entry point, for example) without changing the protocol.
    /// A successful registration clears it.
    pub fn last_pipeline_rejection(&self) -> Option<&str> {
        self.last_pipeline_rejection.as_deref()
    }

    /// Session counters and the last bounded refusal reason.
    ///
    /// Safe to call after [`Self::serve_once`] returned an error: the counters
    /// are updated as each frame is answered, not only on a clean summary.
    pub fn session_stats(&self) -> SessionStats {
        let usage = crate::macos::registry::texture_usage_telemetry();
        SessionStats {
            submissions: self.submissions,
            refused_submissions: self.refused_submissions,
            local_refusals: self.local_refusals,
            allocations: self.allocations.len(),
            bytes_mapped: self
                .allocations
                .values()
                .map(|allocation| allocation.byte_len)
                .sum(),
            last_error: self.last_error.clone(),
            host_translated_stages: self.host_translated_stages,
            host_pipeline_translations_ok: self.host_pipeline_translations_ok,
            host_pipeline_translations_refused: self.host_pipeline_translations_refused,
            host_pipeline_cache_hits: self.host_pipeline_cache_hits,
            compute: self.compute_telemetry(),
            refusals: self.refusal_telemetry(),
            plan_fallbacks: self.executor.plan_fallback_count(),
            inert_undeclared_constants: self.executor.inert_undeclared_constants_count(),
            root_constants_writes: self.executor.root_constants_writes_count(),
            root_constants_applied: self.executor.root_constants_applied_count(),
            root_constants_dropped_undeclared: self
                .executor
                .root_constants_dropped_undeclared_count(),
            inert_undeclared_table_kind: self.executor.inert_undeclared_table_kind_count(),
            clear_ops_encoded: self.host_clear_ops_encoded,
            clear_ops_folded: self.host_clear_ops_folded,
            clear_ops_pass_load: self.host_clear_ops_pass_load,
            pipeline_refusal_classes: self.host_pipeline_refusal_classes.clone(),
            vertex_layout_guest: self.vertex_layout_guest,
            vertex_layout_signature: self.vertex_layout_signature,
            vertex_layout_ia_stride_unknown: self.vertex_layout_ia_stride_unknown,
            vertex_layout_source: self.vertex_layout_source,
            host_translation_reason: self.host_translation_reason.clone(),
            texture_registration_refusals: self.texture_registration_refusals,
            texture_registration_reason: self.last_texture_refusal_reason.clone(),
            usage_widened: usage.widened,
            usage_recreated: usage.recreated,
            usage_recreate_bytes: usage.recreate_bytes,
            usage_recreate_refused: usage.recreate_refused,
            usage_recreate_refusal_classes: usage.recreate_refusal_classes,
            // A host that never used its own pool reports the process-wide
            // state: a later session in the same daemon sees the live pool.
            pool_status: match self.compiler_pool.as_ref() {
                Some(pool) if pool.worker_program().is_some() => "ready",
                Some(_) => "cache-only",
                None => shared_pool_status(),
            },
            pool: self
                .compiler_pool
                .as_ref()
                .map(|pool| pool.stats())
                .or_else(shared_pool_stats)
                .unwrap_or_default(),
            title_map_applied: self.title_map_applied,
            title_map_updates: self.title_map_updates,
            title_map_published: self.title_map_published,
            title_map_published_ranges: self.title_map_published_ranges,
            title_map_received: self.title_map_received,
            title_map_refusals: self.title_map_refusals,
            title_map_missing: self.title_missing.len(),
            title_map_ranges: self.title_map.len(),
            title_generation: self.title_generation,
        }
    }

    /// Compute-pipeline threadgroup counts: `(parsed, missing)`.
    ///
    /// `parsed` counts compute pipelines whose translated container declared a
    /// `[numthreads]` the host read and stored; `missing` counts compute
    /// pipelines registered without one. A missing size is never guessed: the
    /// guest's `Dispatch` is refused with its named reason.
    pub fn compute_threadgroup_counts(&self) -> (u64, u64) {
        (
            self.host_compute_threadgroup_parsed,
            self.host_compute_threadgroup_missing,
        )
    }

    /// Every compute-pipeline counter of this session as one snapshot.
    ///
    /// The telemetry writer publishes [`ComputeTelemetry::json_fields`] (or
    /// individual members) after [`Self::serve_once`] returns, including after
    /// an error, so Boot #38 can separate translated stages, registered PSOs,
    /// threadgroup parsed/missing and dispatch attempted/encoded/refused.
    pub fn compute_telemetry(&self) -> ComputeTelemetry {
        let telemetry = ComputeTelemetry {
            stages_translated: self.host_compute_stages_translated,
            pipelines_registered: self.host_compute_pipelines_registered,
            threadgroup_parsed: self.host_compute_threadgroup_parsed,
            threadgroup_missing: self.host_compute_threadgroup_missing,
            threadgroup_invalid: self.host_compute_threadgroup_invalid,
            dispatch_attempted: self.host_compute_dispatch_attempted,
            dispatch_encoded: self.host_compute_dispatch_encoded,
            dispatch_refused: self.host_compute_dispatch_refused,
            refusal_classes: self.host_compute_refusal_classes.clone(),
            last_refusal_reason: self.host_compute_refusal_reason.clone(),
        };
        debug_assert!(
            telemetry.refusals_are_classified(),
            "compute dispatches were refused without a named refusal class"
        );
        telemetry
    }

    /// Counts one named compute refusal class (a static word, never title text).
    fn note_compute_refusal(&mut self, class: &'static str, reason: &str) {
        self.host_compute_refusal_classes
            .entry(class)
            .and_modify(|count| *count = count.saturating_add(1))
            .or_insert(1);
        self.host_compute_refusal_reason = Some(bounded_gpu_reason(reason));
    }

    /// Counts a compute dispatch the host examined but did not encode.
    ///
    /// `attempted` and `refused` advance together, and the refusal is named in
    /// [`Self::note_compute_refusal`], so a nonzero `dispatch_refused` can
    /// never be published with an empty class map (ADR-008).
    fn note_compute_dispatch_refusal(
        &mut self,
        class: &'static str,
        dispatches: u64,
        reason: &str,
    ) {
        if dispatches == 0 {
            return;
        }
        self.host_compute_dispatch_attempted = self
            .host_compute_dispatch_attempted
            .saturating_add(dispatches);
        self.host_compute_dispatch_refused = self
            .host_compute_dispatch_refused
            .saturating_add(dispatches);
        self.note_compute_refusal(class, reason);
    }

    /// Number of `Dispatch1d`/`Dispatch3d` commands in a version 3 submission.
    fn v3_dispatch_count(submission: &SubmissionV3) -> u64 {
        submission
            .commands
            .iter()
            .filter(|command| {
                matches!(command, CommandV3::Dispatch1d(_) | CommandV3::Dispatch3d(_))
            })
            .count() as u64
    }

    /// Title-map delivery counters as one snapshot (ADR-058).
    ///
    /// The same numbers [`Self::session_stats`] carries, in the shape a
    /// telemetry writer can publish without reaching into the session. Read
    /// after [`Self::serve_once`] returns, including after an error.
    pub fn title_map_telemetry(&self) -> TitleMapTelemetry {
        TitleMapTelemetry {
            received: self.title_map_received,
            applied: self.title_map_applied,
            updates: self.title_map_updates,
            refused: self.title_map_refusals,
            published: self.title_map_published,
            published_ranges: self.title_map_published_ranges,
            map_ranges: self.title_map.len() as u64,
            missing_allocations: self.title_missing.len() as u64,
            generation: self.title_generation,
        }
    }

    /// Last bounded title-map refusal reason, if any (ADR-058).
    pub fn last_title_map_refusal(&self) -> Option<&str> {
        self.last_title_refusal.as_deref()
    }

    /// The last bounded refusal or GPU failure reason, if any.
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Cycle 25: the bounded root-argument refusal/acceptance census.
    ///
    /// The peer object of `descriptor_table_refusal_census`: one keyed, capped
    /// answer to which root argument the bound pipeline refused, accepted
    /// inertly or rerouted. It is process-wide and cumulative over the boot
    /// (every session of the daemon sees the same ledger), and reading it never
    /// arms the draw tracer.
    pub fn root_argument_census(&self) -> crate::macos::trace::RootArgumentCensus {
        self.executor.root_argument_census()
    }

    /// Cycle 27: the shared numeric draw-probe member for the telemetry writer.
    ///
    /// [`crate::macos::draw_probe`] is the single registry: the producer notes
    /// hardware visibility counts and (Cycle 28) the vertex-input contract there
    /// and this only reads them back, so a boot can separate "no fragment was
    /// rasterized" from "fragments were rasterized and wrote zero". The member
    /// is embedded verbatim and bounded
    /// ([`crate::macos::trace::MAX_DRAW_PROBE_JSON_BYTES`]): producer fields
    /// such as `effective_wire_stride`, `dynamic_stride_active` and
    /// `attribute_extents` reach the evidence object without an edit here.
    /// Reading it never arms the tracer, allocates on the encode path or waits
    /// on a submission.
    pub fn draw_probe_fields(&self) -> String {
        crate::macos::trace::draw_probe_member()
    }

    /// Cycle 31: the bounded per-pipeline fragment-probe member.
    ///
    /// The peer of [`Self::draw_probe_fields`] for the colour link: one row per
    /// drawing pipeline naming the blend/write/format state its draws were
    /// encoded with, the guest's declared blend factors, the decoded numeric
    /// colour of the bound vertex stream and the fragment stage's own inputs.
    /// Every value that no producer measured is `null` with a reason word, so a
    /// boot can never read an unmeasured field as a zero. Reading it never arms
    /// the tracer, never reads a guest buffer and never waits on a submission.
    pub fn fragment_probe_fields(&self) -> String {
        crate::macos::trace::fragment_probe_member()
    }

    /// Cycle 28: the bounded per-pipeline verdict aggregate.
    ///
    /// The counterpart of [`Self::draw_probe_fields`] for the one-number
    /// questions: how many drawing pipelines were retained, how many armed a
    /// visibility counter, the armed-draw and passed-sample totals, and the
    /// maximum post-draw non-zero RT bytes. It is derived from the retained
    /// [`crate::macos::trace::PipelineCensus`] rows, bounded by
    /// [`crate::macos::trace::MAX_PIPELINE_CENSUS`], and read only when the
    /// writer serialises telemetry.
    pub fn pipeline_verdict_fields(&self) -> String {
        crate::macos::trace::pipeline_verdict_fields()
    }

    /// The executor this host serves.
    ///
    /// A test reads its own device-side state after the session ends (the
    /// encode counters an accepted v3 submission bumped, for example), which
    /// the host otherwise owns. Never used to drive GPU work outside the
    /// session.
    pub fn executor(&self) -> &E {
        &self.executor
    }

    /// Every refused submission by fixed class and command family.
    ///
    /// Satisfies the Cycle 22 invariant: a boot that reports refusals always
    /// reports at least one named class and a non-empty last reason. The
    /// `debug_assert` fires in a test build if a future path refuses without
    /// naming why; `unnamed_refusals` stays published in release builds.
    pub fn refusal_telemetry(&self) -> SubmissionRefusalTelemetry {
        let telemetry = SubmissionRefusalTelemetry {
            refusals: self.host_refusal_classes.values().copied().sum(),
            unnamed: self.host_refusal_unnamed,
            classes: self.host_refusal_classes.clone(),
            refused_indexed_draws: self.host_refusal_indexed_draws,
            families: self.host_refusal_families.clone(),
            last_class: self.host_refusal_last_class,
            last_family: self.host_refusal_last_family,
            last_reason: self.host_refusal_reason.clone(),
        };
        debug_assert!(
            telemetry.refusals_are_classified(),
            "a refused submission was published without a named class"
        );
        telemetry
    }

    /// Records one refused frame under a fixed class and its command families.
    ///
    /// The reason is sanitized and bounded here, exactly like `last_error`; if
    /// it sanitizes to nothing the named fallback keeps the refusal diagnosable
    /// instead of publishing an empty string. `class` must be one of the
    /// `REFUSAL_CLASS_*` constants (a `&'static str`, never title text).
    fn note_refusal(
        &mut self,
        status: ReplyStatus,
        class: &'static str,
        families: WorkFamilies,
        reason: impl AsRef<str>,
    ) {
        debug_assert_ne!(status, ReplyStatus::Ok, "a refusal cannot be Ok");
        debug_assert!(!class.is_empty(), "a refusal class is never empty");
        let reason = bounded_gpu_reason(reason.as_ref());
        let reason = if reason.is_empty() {
            "the host refused the submission without a diagnostic".to_string()
        } else {
            reason
        };
        self.refused_submissions = self.refused_submissions.saturating_add(1);
        self.host_refusal_indexed_draws = self
            .host_refusal_indexed_draws
            .saturating_add(families.draw_indexed);
        self.last_error = Some(reason.clone());
        let class = if class.is_empty() {
            // Unreachable through the debug assertion, but a release build must
            // still publish a named class rather than an empty one.
            self.host_refusal_unnamed = self.host_refusal_unnamed.saturating_add(1);
            REFUSAL_CLASS_EXECUTION
        } else {
            class
        };
        let slot = self.host_refusal_classes.entry(class).or_insert(0);
        *slot = slot.saturating_add(1);
        if families.is_empty() {
            let slot = self
                .host_refusal_families
                .entry(REFUSAL_FAMILY_NONE)
                .or_insert(0);
            *slot = slot.saturating_add(1);
        } else {
            for (family, count) in families.counts() {
                if count == 0 {
                    continue;
                }
                let slot = self.host_refusal_families.entry(family).or_insert(0);
                *slot = slot.saturating_add(1);
            }
        }
        self.host_refusal_last_class = Some(class);
        self.host_refusal_last_family = Some(families.primary());
        self.host_refusal_reason = Some(reason);
    }

    /// Counts the clear work one accepted v3 submission encoded.
    ///
    /// `folded` counts explicit `Clear*View` commands the planner folded into a
    /// continuation pass; `pass_load` counts `BeginRenderPass` attachments whose
    /// load action is `Clear`. `encoded` is their sum, so a boot can tell
    /// "clears execute as load actions" (`encoded > folded`) from "clears are
    /// explicit and folded" (`encoded == folded`) or "no clear reached the
    /// host" (`encoded == 0`). Only accepted submissions are counted: a refused
    /// frame encoded nothing.
    fn note_executed_clears(&mut self, commands: &[CommandV3]) {
        let mut folded = 0u64;
        let mut pass_load = 0u64;
        for command in commands {
            match command {
                CommandV3::ClearRenderTargetView(_) | CommandV3::ClearDepthStencilView(_) => {
                    folded = folded.saturating_add(1);
                }
                CommandV3::BeginRenderPass(pass) => {
                    pass_load = pass_load.saturating_add(
                        pass.colors
                            .iter()
                            .filter(|color| color.load == crate::wire_v3::LoadOp::Clear)
                            .count() as u64,
                    );
                    if let Some(depth) = &pass.depth_stencil {
                        if depth.depth_load == crate::wire_v3::LoadOp::Clear {
                            pass_load = pass_load.saturating_add(1);
                        }
                        if depth.stencil_load == crate::wire_v3::LoadOp::Clear {
                            pass_load = pass_load.saturating_add(1);
                        }
                    }
                }
                _ => {}
            }
        }
        self.host_clear_ops_folded = self.host_clear_ops_folded.saturating_add(folded);
        self.host_clear_ops_pass_load = self.host_clear_ops_pass_load.saturating_add(pass_load);
        self.host_clear_ops_encoded = self
            .host_clear_ops_encoded
            .saturating_add(folded.saturating_add(pass_load));
    }

    /// Counts one named host pipeline-step refusal class.
    ///
    /// Pipeline translation/registration is not a submission, so it keeps its
    /// own count (`host_pipeline_translations_refused`); this map names why.
    fn note_pipeline_refusal(&mut self, class: &'static str) {
        let slot = self.host_pipeline_refusal_classes.entry(class).or_insert(0);
        *slot = slot.saturating_add(1);
    }

    /// Serves exactly one authenticated peer until clean disconnect or a
    /// protocol/execution failure.
    ///
    /// A clean disconnect at an envelope boundary returns
    /// [`SessionSummary`]. Authentication failure sends a rejection
    /// acknowledgement and returns [`HostError::Unauthenticated`]; any other
    /// error closes the stream when it is dropped.
    ///
    /// # Atomic transactions
    ///
    /// One call owns exactly one stream and one session state, and it reads a
    /// request and writes its reply before reading the next frame. A daemon
    /// that serves concurrent peers therefore gives every connection its own
    /// thread and its own host; two peers' frames can never interleave on one
    /// stream and a slow pipeline translation cannot delay a submission.
    pub fn serve_once(&mut self, stream: TcpStream) -> Result<SessionSummary, HostError> {
        self.serve_once_with_idle(stream, self.io_timeout, || true)
    }

    /// Serves an authenticated stream, calling `keep_running` between frames.
    /// An idle timeout polls the callback. A timeout after any byte is fatal.
    pub fn serve_once_with_idle(
        &mut self,
        mut stream: TcpStream,
        idle_poll: Duration,
        mut keep_running: impl FnMut() -> bool,
    ) -> Result<SessionSummary, HostError> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(self.io_timeout))?;
        stream.set_write_timeout(Some(self.io_timeout))?;

        let Some((kind, payload)) = read_frame(&mut stream)? else {
            return Err(HostError::Protocol(
                "connection closed before authentication",
            ));
        };
        if kind != KIND_AUTH || payload.len() != SECRET_LEN {
            reject_ack(&mut stream);
            return Err(HostError::Protocol(
                "first frame must authenticate with exactly 32 secret bytes",
            ));
        }
        if !self.secret.matches(&payload) {
            reject_ack(&mut stream);
            return Err(HostError::Unauthenticated);
        }
        write_frame(&mut stream, KIND_ACK, &[0])?;

        let switched_timeout = idle_poll != self.io_timeout;
        if switched_timeout {
            stream.set_read_timeout(Some(idle_poll))?;
        }
        while keep_running() {
            let mut header = [0u8; ENVELOPE_LEN];
            let read = match stream.read(&mut header) {
                Ok(0) => break,
                Ok(read) => read,
                Err(error) if matches!(error.kind(), io::ErrorKind::Interrupted
                    | io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => continue,
                Err(error) => return Err(error.into()),
            };
            if switched_timeout {
                stream.set_read_timeout(Some(self.io_timeout))?;
            }
            stream.read_exact(&mut header[read..])?;
            let (kind, payload) = read_payload(&mut stream, header)?;
            if switched_timeout {
                stream.set_read_timeout(Some(idle_poll))?;
            }
            match kind {
                KIND_REGISTER => {
                    if let Err(error) = self.register(&payload) {
                        reject_ack(&mut stream);
                        return Err(error);
                    }
                    write_frame(&mut stream, KIND_ACK, &[0])?;
                }
                KIND_SUBMISSION => self.submit(&mut stream, &payload)?,
                KIND_SUBMISSION_V3 => self.serve_v3_submission(&mut stream, &payload)?,
                KIND_FENCE_PAGE => {
                    if let Err(error) = self.register_fence_page(&payload) {
                        reject_ack(&mut stream);
                        return Err(error);
                    }
                    write_frame(&mut stream, KIND_ACK, &[0])?;
                }
                KIND_SUBMISSION_ASYNC => self.serve_async_submission(&payload)?,
                KIND_TEXTURE_REG => {
                    let reply = self.register_texture(&payload);
                    let status = reply.status;
                    if reply.wants_reason {
                        let reason = reply.reason.as_deref().unwrap_or("").as_bytes();
                        let len = reason
                            .len()
                            .min(TEXTURE_REG_REASON_MAX)
                            .min(u16::MAX as usize);
                        let mut body = Vec::with_capacity(1 + 2 + len);
                        body.push(status);
                        body.extend_from_slice(&(len as u16).to_le_bytes());
                        body.extend_from_slice(&reason[..len]);
                        write_frame(&mut stream, KIND_ACK, &body)?;
                    } else {
                        write_frame(&mut stream, KIND_ACK, &[status])?;
                    }
                }
                KIND_SAMPLER_REG => {
                    let status = self.register_sampler(&payload);
                    write_frame(&mut stream, KIND_ACK, &[status])?;
                }
                KIND_TITLE_MAP => {
                    // A malformed chunk is refused by name and leaves the
                    // session open: the map is optional metadata, never a
                    // reason to execute a guessed page. The receive counter
                    // distinguishes "the guest sent nothing" from every
                    // refusal or staleness below.
                    self.title_map_received = self.title_map_received.saturating_add(1);
                    match self.apply_title_map(&payload) {
                        Ok(()) => write_frame(&mut stream, KIND_ACK, &[0])?,
                        Err(reason) => {
                            self.title_map_refusals = self.title_map_refusals.saturating_add(1);
                            self.last_title_refusal = Some(reason.to_string());
                            write_frame(&mut stream, KIND_ACK, &[1])?;
                        }
                    }
                }
                KIND_SURFACE_REG => {
                    let status = self.register_surface(&payload);
                    write_frame(&mut stream, KIND_ACK, &[status])?;
                }
                KIND_PIPELINE => {
                    let reply = self.register_pipeline(&payload);
                    let _reply =
                        crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Reply);
                    write_frame(&mut stream, KIND_PIPELINE_REPLY, &reply)?;
                }
                KIND_SHADER_TRANSLATE => {
                    // A dedicated translation connection (Cycle 61): the frame
                    // that opened it and every later one are answered by the
                    // shader service's own loop, on this connection's thread.
                    // Nothing here touches the device, so a translation never
                    // queues behind a submission or a present.
                    let answered = serve_translate_frames(
                        &mut stream,
                        Some(&payload),
                        self.io_timeout,
                        &mut keep_running,
                    )?;
                    self.shader_translations = self.shader_translations.saturating_add(answered);
                    break;
                }
                _ => {
                    return Err(HostError::Protocol(
                        "unexpected frame kind after authentication",
                    ));
                }
            }
        }

        Ok(SessionSummary {
            submissions: self.submissions,
            allocations: self.allocations.len(),
            bytes_mapped: self
                .allocations
                .values()
                .map(|allocation| allocation.byte_len)
                .sum(),
            shader_translations: self.shader_translations,
        })
    }

    /// Unregisters every Metal wrapper, then drops every mapping.
    ///
    /// Called automatically by `Drop`; exposed so the launcher can release at a
    /// deterministic point before process teardown.
    pub fn release_all(&mut self) {
        for (_, allocation) in std::mem::take(&mut self.allocations) {
            if self
                .executor
                .unregister_window(allocation.buffer_id)
                .is_ok()
            {
                drop(allocation);
            } else {
                // Never unmap a range whose Metal wrapper may still exist. The
                // intentionally leaked mapping is reclaimed by process exit.
                std::mem::forget(allocation);
            }
        }
    }

    /// Applies one title-memory chunk (ADR-055).
    ///
    /// A newer generation replaces the map before the chunk is applied; an
    /// older generation is stale and ignored. Every entry is validated by the
    /// codec (alignment, 2^40, length), then merged idempotently. Overlapping
    /// or over-cap maps are refused whole: a VA either keeps the mapping it had
    /// or stays null, never a guessed page.
    fn apply_title_map(&mut self, payload: &[u8]) -> Result<(), String> {
        let chunk = crate::title_map::decode(payload).map_err(|error| error.to_string())?;
        if chunk.generation < self.title_generation {
            return Ok(());
        }
        // A newer generation starts from an empty map, but the old map stays
        // installed until this chunk validates: a refused chunk never erases
        // an address relation the title was drawing with.
        let newer = chunk.generation > self.title_generation;
        let mut next = if newer {
            BTreeMap::new()
        } else {
            self.title_map.clone()
        };
        let mut pages = 0u64;
        for range in &chunk.ranges {
            if let Some(existing) = next.get(&range.guest_address) {
                if existing != range {
                    return Err(format!(
                        "guest range 0x{:x} names two different mappings",
                        range.guest_address
                    ));
                }
                continue;
            }
            if let Some((_, before)) = next.range(..range.guest_address).next_back()
                && before.guest_address + before.length > range.guest_address
            {
                return Err(format!(
                    "guest range 0x{:x} overlaps 0x{:x}",
                    range.guest_address, before.guest_address
                ));
            }
            if let Some((_, after)) = next.range(range.guest_address..).next()
                && range.guest_address + range.length > after.guest_address
            {
                return Err(format!(
                    "guest range 0x{:x} overlaps 0x{:x}",
                    range.guest_address, after.guest_address
                ));
            }
            if next.len() >= crate::title_map::MAX_RANGES {
                return Err("title-memory map names too many ranges".to_string());
            }
            next.insert(range.guest_address, *range);
        }
        for range in next.values() {
            pages = pages
                .checked_add(range.pages())
                .filter(|pages| *pages <= crate::title_map::MAX_MAPPED_PAGES)
                .ok_or_else(|| "title-memory map names too many pages".to_string())?;
        }
        self.title_map_applied = self.title_map_applied.saturating_add(1);
        if !newer && next == self.title_map {
            // A resent identical chunk changes nothing and rebuilds nothing.
            return Ok(());
        }
        self.title_map_updates = self.title_map_updates.saturating_add(1);
        self.title_generation = chunk.generation;
        self.title_map = next;
        self.publish_title_map();
        Ok(())
    }

    /// Hands the resolvable part of the current map to the executor.
    ///
    /// A range whose allocation is registered becomes a `TitleRange`; a range
    /// whose allocation is not registered yet stays unnamed, so its pages keep
    /// reading the null block. The map itself is never discarded (ADR-058): a
    /// later registration of a named allocation republishes the then-larger
    /// resolvable set under the same generation, which replaces the previous
    /// application exactly. Nothing here invents an address relation.
    ///
    /// A map none of whose ranges resolves is not published at all: an empty
    /// application would drop a table that the pending registration is about
    /// to complete. An empty map (a generation with no ranges) *is* published,
    /// because that is how "nothing is mapped" replaces an older table.
    ///
    /// The missing set is recorded so a registration of an unrelated
    /// allocation does no work; the map is republished exactly when one of the
    /// allocations it names registers, not once per registration.
    fn publish_title_map(&mut self) {
        self.title_missing.clear();
        let mut ranges = Vec::with_capacity(self.title_map.len());
        for range in self.title_map.values() {
            match self.allocations.get(&range.allocation_id) {
                Some(allocation) => ranges.push(crate::macos::title_memory::TitleRange {
                    guest_address: range.guest_address,
                    buffer: allocation.buffer_id,
                    byte_offset: range.byte_offset,
                    length: range.length,
                }),
                None => {
                    self.title_missing.insert(range.allocation_id);
                }
            }
        }
        if ranges.is_empty() && !self.title_map.is_empty() {
            // Nothing the map names is registered yet; the map is kept whole
            // and the next named registration publishes it.
            return;
        }
        match self
            .executor
            .set_title_memory_map(self.title_generation, &ranges)
        {
            Ok(()) => {
                self.title_map_published = self.title_map_published.saturating_add(1);
                self.title_map_published_ranges = ranges.len() as u64;
            }
            Err(error) => self.last_title_refusal = Some(error.to_string()),
        }
    }

    /// Applies one allocation registration and acknowledges it.
    fn register(&mut self, payload: &[u8]) -> Result<(), HostError> {
        if payload.len() != REGISTER_PAYLOAD_LEN {
            return Err(HostError::Protocol(
                "registration payload must be exactly 16 bytes",
            ));
        }
        let id = read_u64(payload, 0);
        let byte_len = read_u64(payload, 8);
        if id == 0 {
            return Err(HostError::Protocol("allocation id must be nonzero"));
        }
        if byte_len == 0 {
            return Err(HostError::Protocol("allocation length must be nonzero"));
        }
        if id <= self.last_allocation_id || self.allocations.contains_key(&id) {
            return Err(HostError::Protocol(
                "allocation ids must increase and are never reused",
            ));
        }

        let mapping = FileMapping::open(&self.share_dir, id, byte_len, self.page_size)?;
        let buffer_id = self
            .executor
            .register_window(mapping.ptr(), mapping.map_len())?;
        self.allocations.insert(
            id,
            RegisteredAllocation {
                byte_len,
                buffer_id,
                mapping,
            },
        );
        self.last_allocation_id = id;
        // A map that arrived before this allocation is republished when this
        // registration resolves one of the ranges it names; an unrelated
        // registration does no work (ADR-058).
        if self.title_missing.remove(&id) {
            self.publish_title_map();
        }
        Ok(())
    }

    /// Registers the launcher-created fence page file for this session.
    ///
    /// The payload carries only `byte_len: u64 LE`; the path is the fixed
    /// [`FENCE_PAGE_FILE_NAME`] inside the canonical share directory, so a
    /// hostile peer cannot select another file. The mapping is revalidated as a
    /// regular, non-symlink, exactly-one-page file by
    /// [`FencePageMapping::open`]. The page is cleared and its epoch advanced
    /// before the acknowledgement, so the guest starts from a session-local
    /// fence state.
    ///
    /// The mapping is then handed to the executor (ADR-017): an asynchronous
    /// transport publishes the completion watermark from its GPU completion
    /// handler straight into the guest-visible page, so the host never reports a
    /// sequence complete before the GPU finished it. An executor that cannot
    /// publish asynchronously reports `false` and keeps the synchronous
    /// publish-on-`Ok` behaviour.
    fn register_fence_page(&mut self, payload: &[u8]) -> Result<(), HostError> {
        if payload.len() != FENCE_PAGE_REGISTER_PAYLOAD_LEN {
            return Err(HostError::Protocol(
                "fence page registration payload must be exactly 8 bytes",
            ));
        }
        if read_u64(payload, 0) != crate::fence_page::FENCE_PAGE_LEN as u64 {
            return Err(HostError::Protocol(
                "fence page registration length must be exactly 4096",
            ));
        }
        if self.fence_page.is_some() {
            return Err(HostError::Protocol(
                "fence page is already registered for this session",
            ));
        }

        let mapping = Arc::new(FencePageMapping::open(
            self.share_dir.join(FENCE_PAGE_FILE_NAME),
        )?);
        mapping.page().begin_session();
        self.fence_page_attached = self.executor.attach_fence_page(Arc::clone(&mapping))?;
        self.fence_page = Some(mapping);
        Ok(())
    }

    /// Registers a texture through the executor's ADR-013 registry.
    ///
    /// Returns the kind-128 status byte plus a bounded named reason. Every
    /// validation failure is an explicit rejection rather than a session close,
    /// and no executor call is made unless the descriptor is fully validated,
    /// so a refused registration can never create GPU work or replace an
    /// existing handle.
    fn register_texture(&mut self, payload: &[u8]) -> TextureRegistrationReply {
        let Some(request) = decode_texture_request(payload) else {
            return self.refuse_texture_registration(
                None,
                "malformed kind 8 texture registration payload",
                false,
            );
        };
        let wants_reason = request.wants_reason;
        let shape = TextureRefusalShape::from_desc(request.id, request.generation, &request.desc);
        if request.id == 0 || request.generation == 0 {
            return self.refuse_texture_registration(
                Some(shape),
                "texture handle and generation must be nonzero",
                wants_reason,
            );
        }
        // One handle space: a texture may not shadow a buffer allocation or an
        // earlier texture, and the snapshot key `(id, generation)` must be
        // unambiguous.
        if self.allocations.contains_key(&request.id) {
            return self.refuse_texture_registration(
                Some(shape),
                "texture handle collides with a buffer allocation in this session",
                wants_reason,
            );
        }
        if self.textures.contains_key(&request.id) {
            return self.refuse_texture_registration(
                Some(shape),
                "texture handle is already registered in this session",
                wants_reason,
            );
        }
        if let Err(error) = self.executor.register_texture(request.id, request.desc) {
            return self.refuse_texture_registration(Some(shape), &error.to_string(), wants_reason);
        }
        self.textures.insert(
            request.id,
            RegisteredTexture {
                generation: request.generation,
            },
        );
        TextureRegistrationReply {
            status: REGISTRATION_ACCEPTED,
            wants_reason,
            reason: None,
        }
    }

    /// Records one kind 8 refusal: a bounded counter, the last bounded reason,
    /// and one warning carrying the received descriptor shape and the exact
    /// reason. Never contains resource contents.
    fn refuse_texture_registration(
        &mut self,
        shape: Option<TextureRefusalShape>,
        reason: &str,
        wants_reason: bool,
    ) -> TextureRegistrationReply {
        let reason = bounded_gpu_reason(reason);
        let reason = if reason.len() > TEXTURE_REG_REASON_MAX {
            let mut cut = TEXTURE_REG_REASON_MAX;
            while cut > 0 && !reason.is_char_boundary(cut) {
                cut -= 1;
            }
            reason[..cut].to_string()
        } else {
            reason
        };
        self.texture_registration_refusals = self.texture_registration_refusals.saturating_add(1);
        self.last_texture_refusal_reason = Some(reason.clone());
        match shape {
            Some(shape) => tracing::warn!(
                id = format_args!("{:#x}", shape.id),
                generation = shape.generation,
                dimension = shape.dimension,
                format = shape.format,
                usage = shape.usage,
                sample_count = shape.sample_count,
                width = shape.width,
                height = shape.height,
                depth = shape.depth,
                mip_levels = shape.mip_levels,
                array_layers = shape.array_layers,
                reason,
                texture_registration_refusals = self.texture_registration_refusals,
                "VICTORY_BACKEND=metal: host refused a texture registration"
            ),
            None => tracing::warn!(
                reason,
                texture_registration_refusals = self.texture_registration_refusals,
                "VICTORY_BACKEND=metal: host refused a texture registration"
            ),
        }
        TextureRegistrationReply {
            status: REGISTRATION_REJECTED,
            wants_reason,
            reason: Some(reason),
        }
    }

    /// Registers a reduced `MTLSamplerState` (kind 10).
    ///
    /// Returns the kind-128 status byte. A malformed payload or an out-of-range
    /// filter/address mode is an explicit rejection and leaves the session
    /// open. Re-registering a handle with the same content is accepted without
    /// touching the device; a conflicting content is rejected, so a handle can
    /// never silently change meaning inside one session.
    fn register_sampler(&mut self, payload: &[u8]) -> u8 {
        let Some(request) = decode_sampler_request(payload) else {
            return REGISTRATION_REJECTED;
        };
        if let Some(existing) = self.samplers.get(&request.id) {
            return if *existing == request.desc {
                REGISTRATION_ACCEPTED
            } else {
                REGISTRATION_REJECTED
            };
        }
        if self
            .executor
            .register_sampler(request.id, request.desc)
            .is_err()
        {
            return REGISTRATION_REJECTED;
        }
        self.samplers.insert(request.id, request.desc);
        REGISTRATION_ACCEPTED
    }

    /// Registers an already-registered texture as a present surface.
    ///
    /// Returns the kind-128 status byte. The texture id must have been accepted
    /// by [`Self::register_texture`]; a surface id may only be used once.
    fn register_surface(&mut self, payload: &[u8]) -> u8 {
        if payload.len() != SURFACE_REG_PAYLOAD_LEN {
            return REGISTRATION_REJECTED;
        }
        let surface_id = read_u64(payload, 0);
        let texture_id = read_u64(payload, 8);
        if surface_id == 0 || texture_id == 0 {
            return REGISTRATION_REJECTED;
        }
        if self.surfaces.contains_key(&surface_id) || !self.textures.contains_key(&texture_id) {
            return REGISTRATION_REJECTED;
        }
        if self
            .executor
            .register_surface(surface_id, texture_id)
            .is_err()
        {
            return REGISTRATION_REJECTED;
        }
        self.surfaces.insert(surface_id, texture_id);
        REGISTRATION_ACCEPTED
    }

    /// Publishes a version 3 submission's sequence before device execution.
    fn publish_submitted(&self, sequence: u32) {
        if let Some(fence) = &self.fence_page {
            fence.page().publish_submitted(u64::from(sequence));
        }
    }

    /// Publishes a version 3 submission's sequence as completed.
    ///
    /// Called only after the executor reported success. The page accumulates
    /// with `fetch_max`, so a stale or replayed sequence can never lower the
    /// value a guest already observed.
    fn publish_completed(&self, sequence: u32) {
        if let Some(fence) = &self.fence_page {
            fence.page().publish(u64::from(sequence));
        }
    }

    fn submit(&mut self, stream: &mut TcpStream, payload: &[u8]) -> Result<(), HostError> {
        let (submission, list) = wire::decode_submission_with_list(payload)?;
        if submission.sequence != self.next_sequence {
            return Err(HostError::Protocol(
                "submission sequence is not the next expected value",
            ));
        }

        let status = self.execute_or_refuse(&submission, list);

        let encoded = wire::encode_reply(&status)?;
        write_frame(stream, KIND_SUBMISSION, &encoded)?;
        self.next_sequence = submission
            .sequence
            .checked_add(1)
            .ok_or(HostError::Protocol("submission sequence exhausted"))?;
        self.submissions += 1;
        Ok(())
    }

    /// Handles one kind 5 request: a versioned v3 envelope around one encoded
    /// [`SubmissionV3`].
    ///
    /// A framing failure is answered with [`ReplyStatus::ExecutionFailed`]
    /// instead of panicking. When the envelope carries a usable sequence the
    /// reply echoes it and the session stays open, so the guest can retry the
    /// same sequence. A frame that is too short or starts with the wrong magic
    /// has no trustworthy sequence; the host echoes the next expected sequence
    /// and then closes the session because the stream may be desynchronized.
    fn serve_v3_submission(
        &mut self,
        stream: &mut TcpStream,
        payload: &[u8],
    ) -> Result<(), HostError> {
        let request = match decode_v3_request(payload) {
            Ok(request) => request,
            Err(V3RequestError::Rejected { sequence, reason }) => {
                self.note_refusal(
                    ReplyStatus::ExecutionFailed,
                    REFUSAL_CLASS_PROTOCOL,
                    WorkFamilies::default(),
                    &reason,
                );
                write_v3_reply(
                    stream,
                    Reply {
                        sequence,
                        status: ReplyStatus::ExecutionFailed,
                    },
                    Some(&reason),
                )?;
                self.submissions += 1;
                return Ok(());
            }
            Err(V3RequestError::Unsequenced) => {
                let reason = "version 3 request has no recoverable envelope sequence";
                self.note_refusal(
                    ReplyStatus::ExecutionFailed,
                    REFUSAL_CLASS_PROTOCOL,
                    WorkFamilies::default(),
                    reason,
                );
                write_v3_reply(
                    stream,
                    Reply {
                        sequence: self.next_sequence,
                        status: ReplyStatus::ExecutionFailed,
                    },
                    Some(reason),
                )?;
                self.submissions += 1;
                return Err(HostError::Protocol(reason));
            }
        };

        let submission = &request.submission;
        if submission.sequence != self.next_sequence {
            let reason = format!(
                "submission sequence mismatch: expected {}, got {}",
                self.next_sequence, submission.sequence
            );
            self.note_refusal(
                ReplyStatus::ExecutionFailed,
                REFUSAL_CLASS_SEQUENCE,
                WorkFamilies::from_v3(&submission.commands),
                &reason,
            );
            write_v3_reply(
                stream,
                Reply {
                    sequence: submission.sequence,
                    status: ReplyStatus::ExecutionFailed,
                },
                Some(&reason),
            )?;
            self.submissions += 1;
            return Err(HostError::Protocol(
                "submission sequence is not the next expected value",
            ));
        }

        // A zero-command version 3 submission is the wire's framed local skip:
        // the guest refused the frame locally after it had committed a
        // sequence, so it puts this no-op frame on the wire to keep the stream
        // gap-free. It consumes its sequence, executes nothing and is answered
        // with the defined `Ok` reply, so the session survives. It is counted
        // as a local refusal and never as a host refusal (`host_refused=false`
        // stays meaningful), and it publishes no fence transition because no
        // work ran.
        if submission.commands.is_empty() {
            self.local_refusals = self.local_refusals.saturating_add(1);
            write_v3_reply(
                stream,
                Reply {
                    sequence: submission.sequence,
                    status: ReplyStatus::Ok,
                },
                None,
            )?;
            self.next_sequence = submission
                .sequence
                .checked_add(1)
                .ok_or(HostError::Protocol("submission sequence exhausted"))?;
            self.submissions += 1;
            return Ok(());
        }

        let reply = self.execute_or_refuse_v3(submission, request.plan.as_ref());
        // A non-Ok reply without a recorded detail would publish an unnamed
        // refusal: name it here so the class map can never be empty.
        if reply.status != ReplyStatus::Ok && self.last_error.is_none() {
            self.note_refusal(
                reply.status,
                REFUSAL_CLASS_EXECUTION,
                WorkFamilies::from_v3(&submission.commands),
                "the host refused the submission with no recorded detail",
            );
        }
        let reason = (reply.status != ReplyStatus::Ok).then(|| {
            self.last_error.clone().unwrap_or_else(|| {
                format!(
                    "the host refused the submission with {:?} but recorded no detail",
                    reply.status
                )
            })
        });
        write_v3_reply(stream, reply, reason.as_deref())?;
        self.next_sequence = submission
            .sequence
            .checked_add(1)
            .ok_or(HostError::Protocol("submission sequence exhausted"))?;
        self.submissions += 1;
        Ok(())
    }

    /// Handles one kind 7 request: a version 3 envelope with no reply frame.
    ///
    /// The frame is decoded, sequenced and executed exactly like kind 5, so the
    /// ledger and fence semantics are identical. There is no reply to carry a
    /// decode error, so any framing or sequencing failure closes the session;
    /// execution outcomes are reported only through the shared fence. Accepted
    /// work advances `completed_fence` when it actually finishes (see
    /// [`Self::execute_v3_with_fence`]); a refusal or executor failure leaves it
    /// behind `submitted_fence`, which the guest observes as pending.
    fn serve_async_submission(&mut self, payload: &[u8]) -> Result<(), HostError> {
        let request = decode_v3_request(payload).map_err(|_| {
            self.note_refusal(
                ReplyStatus::ExecutionFailed,
                REFUSAL_CLASS_PROTOCOL,
                WorkFamilies::default(),
                "asynchronous version 3 request has no decodable envelope",
            );
            HostError::Protocol("asynchronous version 3 request has no decodable envelope")
        })?;
        let submission = &request.submission;
        if submission.sequence != self.next_sequence {
            self.note_refusal(
                ReplyStatus::ExecutionFailed,
                REFUSAL_CLASS_SEQUENCE,
                WorkFamilies::from_v3(&submission.commands),
                format!(
                    "submission sequence mismatch: expected {}, got {}",
                    self.next_sequence, submission.sequence
                ),
            );
            return Err(HostError::Protocol(
                "submission sequence is not the next expected value",
            ));
        }

        // The reply carries only a status; there is no frame to send it in.
        let _reply = self.execute_or_refuse_v3(submission, request.plan.as_ref());
        self.next_sequence = submission
            .sequence
            .checked_add(1)
            .ok_or(HostError::Protocol("submission sequence exhausted"))?;
        self.submissions += 1;
        Ok(())
    }

    /// Executes one version 3 submission, enforcing exactly-once for list-bound
    /// batches with the same [`ListLedger`] used by version 2.
    ///
    /// Unknown allocation or generation pairs are rejected before the ledger
    /// claim is taken, so a validation refusal leaves the identity retryable
    /// and performs no GPU work. A replay of an executed list returns
    /// [`ReplyStatus::AlreadyExecuted`] with zero executions. An executor
    /// failure (including [`MetalError::NotSupported`]) is reported as
    /// [`ReplyStatus::ExecutionFailed`]; a refused claim is released with
    /// [`ListLedger::release`] so a run of refusals cannot exhaust the live
    /// bound, while a completed claim is retired with [`ListLedger::complete`].
    ///
    /// When a fence page is registered, a submission that actually reaches the
    /// executor publishes its sequence as `submitted_fence`; only work that is
    /// actually finished advances `completed_fence` (from the GPU completion
    /// handler for an asynchronous transport, from this call for a synchronous
    /// executor). Refused and replayed submissions publish nothing.
    fn execute_or_refuse_v3(
        &mut self,
        submission: &SubmissionV3,
        plan: Option<&RootParameterPlan>,
    ) -> Reply {
        let response = |status| Reply {
            sequence: submission.sequence,
            status,
        };
        let dispatches = Self::v3_dispatch_count(submission);
        let families = WorkFamilies::from_v3(&submission.commands);
        // Cycle 22: record the exact indexed-draw/dispatch/clear parameters of
        // this frame before the executor sees it. The trace is off unless armed
        // and bounded per family, so a refused frame still names the work it
        // carried without any unbounded cost. Cycle 24 adds the bounded
        // nonzero-byte probe over the session mappings, so a uniform frame can
        // name `zero_vertices`/`zero_indices` without a device readback.
        // Cycle 26 adds the always-on per-pipeline census and lets the probe
        // name the pass RT as a swapchain surface from the registered surface
        // table.
        crate::macos::trace::note_pipeline_work(&submission.commands);
        crate::macos::trace::note_submission_work_with_probe_plan_and_surfaces(
            &submission.commands,
            plan,
            &mut |allocation_id, generation, offset, length| {
                self.probe_bound_buffer(allocation_id, generation, offset, length)
            },
            &|texture_id| self.is_surface_texture(texture_id),
        );

        if let Err(error) = self
            .executor
            .apply_descriptor_heap_updates(&submission.commands)
        {
            self.note_refusal(
                ReplyStatus::ExecutionFailed,
                REFUSAL_CLASS_EXECUTION,
                families,
                error.to_string(),
            );
            return response(ReplyStatus::ExecutionFailed);
        }

        if !self.v3_references_valid(submission) {
            if let Some((class, allocation_id, generation)) = submission
                .commands
                .iter()
                .find_map(|command| self.v3_first_invalid_reference(command))
            {
                // The host binary installs no tracing subscriber: a bounded
                // stderr line is what `host.log` keeps (ADR-054 diagnosis).
                use std::sync::atomic::{AtomicU64, Ordering};
                static NOTES: AtomicU64 = AtomicU64::new(0);
                if NOTES.fetch_add(1, Ordering::Relaxed) < 16 {
                    eprintln!(
                        "victory-metal-host: submission {} references an unknown {class} id={allocation_id:#x} generation={generation} in_allocations={} in_textures={}",
                        submission.sequence,
                        self.allocations.contains_key(&allocation_id),
                        self.textures.contains_key(&allocation_id),
                    );
                }
            }
            let reason =
                "version 3 submission references an unregistered allocation, texture or sampler";
            crate::macos::trace::note_refused_work(&submission.commands);
            self.note_compute_dispatch_refusal(REFUSAL_CLASS_COMPUTE_BINDING, dispatches, reason);
            self.note_refusal(
                ReplyStatus::UnknownHandle,
                REFUSAL_CLASS_UNKNOWN_HANDLE,
                families,
                reason,
            );
            return response(ReplyStatus::UnknownHandle);
        }

        let allocations = self.allocation_snapshot();

        let Some(identity) = submission.list else {
            return self.execute_v3_with_fence(submission, &allocations, plan);
        };

        match self.ledger.begin(identity, submission.sequence) {
            Ok(()) => {
                let reply = self.execute_v3_with_fence(submission, &allocations, plan);
                if reply.status == ReplyStatus::Ok {
                    self.ledger.complete(identity, submission.sequence);
                } else {
                    // A named refusal is a resolved outcome: no accepted list
                    // executed, so the claim must not stay live until the
                    // ledger refuses every later frame. `release` forgets the
                    // claim without recording an execution, keeping the list
                    // retryable.
                    self.ledger.release(identity, submission.sequence);
                }
                reply
            }
            Err(RingError::AlreadyExecuted) => {
                let reason = format!(
                    "list {} generation {} was already executed",
                    identity.list_id, identity.list_generation
                );
                crate::macos::trace::note_refused_work(&submission.commands);
                self.note_compute_dispatch_refusal(REFUSAL_CLASS_UNKNOWN, dispatches, &reason);
                self.note_refusal(
                    ReplyStatus::AlreadyExecuted,
                    REFUSAL_CLASS_LEDGER,
                    families,
                    reason,
                );
                response(ReplyStatus::AlreadyExecuted)
            }
            Err(_) => {
                let reason = "the list ledger refused a claim (capacity)";
                crate::macos::trace::note_refused_work(&submission.commands);
                self.note_compute_dispatch_refusal(REFUSAL_CLASS_UNKNOWN, dispatches, reason);
                self.note_refusal(
                    ReplyStatus::ExecutionFailed,
                    REFUSAL_CLASS_LEDGER,
                    families,
                    reason,
                );
                response(ReplyStatus::ExecutionFailed)
            }
        }
    }

    /// Runs one executor submission and publishes its fence transitions.
    ///
    /// `submitted_fence` is published before the executor runs. `completed_fence`
    /// is only published here for a **synchronous** executor, which has already
    /// finished the GPU work when it returns: an asynchronous transport (ADR-017)
    /// publishes the real completion from its GPU completion handler, so an
    /// early publish here would tell the guest that work the GPU has not started
    /// is done.
    fn execute_v3_with_fence(
        &mut self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        plan: Option<&RootParameterPlan>,
    ) -> Reply {
        self.publish_submitted(submission.sequence);
        let reply = self.execute_v3(submission, allocations, plan);
        if reply.status == ReplyStatus::Ok && !self.fence_page_attached {
            self.publish_completed(submission.sequence);
        }
        reply
    }

    fn allocation_snapshot(&self) -> HashMap<(u64, u32), VmBufferId> {
        let mut snapshot: HashMap<(u64, u32), VmBufferId> = self
            .allocations
            .iter()
            .map(|(&id, allocation)| ((id, BASE_GENERATION), allocation.buffer_id))
            .collect();
        // Textures join the same snapshot with their own generation; the v3
        // attachment resolver then finds the registry texture by handle.
        for (&id, texture) in &self.textures {
            snapshot.insert((id, texture.generation), VmBufferId(id));
        }
        snapshot
    }

    fn execute_v3(
        &mut self,
        submission: &SubmissionV3,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        plan: Option<&RootParameterPlan>,
    ) -> Reply {
        // Count the compute dispatch commands this list carries. `attempted`
        // is every `Dispatch1d`/`Dispatch3d` the host considered; `encoded` is
        // those the executor accepted and `refused` is the rest. A boot with
        // `attempted > 0` and `encoded == 0` therefore names the executor, not
        // the guest registration path.
        let dispatches = Self::v3_dispatch_count(submission);
        let families = WorkFamilies::from_v3(&submission.commands);
        let (reply, refusal_reason) = match self.executor.submit_v3_with_root_plan(
            submission,
            allocations,
            plan,
        ) {
            Ok(reply) => {
                let reason = (reply.status != ReplyStatus::Ok)
                    .then(|| format!("the executor answered {:?}", reply.status));
                if let Some(reason) = &reason {
                    crate::macos::trace::note_refused_work(&submission.commands);
                    self.note_refusal(reply.status, classify_refusal(reason), families, reason);
                } else {
                    self.note_executed_clears(&submission.commands);
                }
                (reply, reason)
            }
            Err(error) => {
                // The Metal diagnostic (for example `not supported: ...`, a
                // command-buffer fault, or a pipeline error) is bounded and
                // kept for telemetry; the guest status stays ExecutionFailed.
                let reason = format!("Metal execution failed: {error}");
                tracing::error!(sequence = submission.sequence, reason = %reason, "Metal submission failed");
                crate::macos::trace::note_refused_work(&submission.commands);
                self.note_refusal(
                    ReplyStatus::ExecutionFailed,
                    classify_refusal(&reason),
                    families,
                    &reason,
                );
                (
                    Reply {
                        sequence: submission.sequence,
                        status: ReplyStatus::ExecutionFailed,
                    },
                    Some(reason),
                )
            }
        };
        if dispatches != 0 {
            if reply.status == ReplyStatus::Ok {
                self.host_compute_dispatch_attempted = self
                    .host_compute_dispatch_attempted
                    .saturating_add(dispatches);
                self.host_compute_dispatch_encoded = self
                    .host_compute_dispatch_encoded
                    .saturating_add(dispatches);
            } else {
                // ADR-008: a refusal is named, never silent. Any dispatch the
                // executor refuses is classified, so `refusal_classes` cannot
                // be empty while `dispatch_refused` is nonzero.
                let reason = refusal_reason
                    .as_deref()
                    .unwrap_or("the executor refused the compute dispatch");
                // A render-pass failure is a graphics-domain refusal. Boot #43
                // carried a dispatch on every refused list, so counting those
                // lists as refused compute dispatches published 4,071 compute
                // refusals for a render root-signature defect. The graphics
                // class belongs to the submission census only: no compute
                // dispatch received a verdict, so neither the attempted nor
                // the refused dispatch counter advances.
                let submission_class = classify_refusal(reason);
                if submission_class != REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE
                    && submission_class != REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT
                {
                    let class = classify_compute_refusal(reason);
                    self.note_compute_dispatch_refusal(class, dispatches, reason);
                }
            }
        }
        reply
    }

    fn v3_references_valid(&self, submission: &SubmissionV3) -> bool {
        submission
            .commands
            .iter()
            .all(|command| self.v3_command_references_valid(command))
    }

    fn v3_command_references_valid(&self, command: &CommandV3) -> bool {
        match command {
            CommandV3::Dispatch1d(dispatch) => self.bindings_valid(&dispatch.bindings),
            CommandV3::Dispatch3d(dispatch) => self.bindings_valid(&dispatch.bindings),
            CommandV3::DispatchMesh(dispatch) => self.bindings_valid(&dispatch.bindings),
            CommandV3::SetDescriptorTable(table) => self.table_bindings_valid(&table.bindings),
            CommandV3::BeginRenderPass(pass) => {
                pass.colors
                    .iter()
                    .all(|color| self.reference_valid(color.allocation_id, color.generation))
                    && pass.depth_stencil.as_ref().is_none_or(|depth| {
                        self.reference_valid(depth.allocation_id, depth.generation)
                    })
            }
            CommandV3::SetVertexBuffers(set) => set.buffers.iter().all(|buffer| {
                self.range_valid(
                    buffer.allocation_id,
                    buffer.generation,
                    buffer.offset,
                    buffer.length,
                )
            }),
            CommandV3::SetIndexBuffer(binding) => self.range_valid(
                binding.allocation_id,
                binding.generation,
                binding.offset,
                binding.length,
            ),
            CommandV3::SetRootBufferView(view) => self.range_valid(
                view.allocation_id,
                view.generation,
                view.offset,
                view.length,
            ),
            CommandV3::ResourceBarrier(barrier) => barrier.entries.iter().all(|entry| {
                *entry == crate::wire_v3::GLOBAL_UAV_BARRIER
                    || self.range_valid(
                        entry.allocation_id,
                        entry.generation,
                        entry.offset,
                        entry.length,
                    )
            }),
            CommandV3::CopyBuffer(copy) => {
                self.range_valid(
                    copy.src_allocation_id,
                    copy.src_generation,
                    copy.src_offset,
                    copy.length,
                ) && self.range_valid(
                    copy.dst_allocation_id,
                    copy.dst_generation,
                    copy.dst_offset,
                    copy.length,
                )
            }
            CommandV3::CopyTexture(copy) => {
                self.reference_valid(copy.src_allocation_id, copy.src_generation)
                    && self.reference_valid(copy.dst_allocation_id, copy.dst_generation)
            }
            // A region copy, a buffer upload and a resolve name textures the
            // same way a full `CopyTexture` does. They used to fall through the
            // catch-all below, so an unregistered destination reached the
            // executor and was answered `UnknownHandle` there (Boot #101's one
            // `unknown-handle` refusal was an opcode-53 upload). The session
            // snapshot holds every kind 8 texture, so the same handle check
            // applies here and fails before any GPU work.
            CommandV3::CopyTextureRegion(copy) => {
                self.reference_valid(copy.src.allocation_id, copy.src.generation)
                    && self.reference_valid(copy.dst.allocation_id, copy.dst.generation)
            }
            CommandV3::CopyBufferToTexture(copy) => {
                self.reference_valid(copy.allocation_id, copy.generation)
                    && self.reference_valid(
                        copy.destination_allocation_id,
                        copy.destination_generation,
                    )
            }
            CommandV3::CopyTextureToBuffer(copy) => {
                self.reference_valid(copy.source_allocation_id, copy.source_generation)
                    && self.reference_valid(
                        copy.destination_allocation_id,
                        copy.destination_generation,
                    )
            }
            CommandV3::ResolveSubresource(copy) => {
                self.reference_valid(copy.src.allocation_id, copy.src.generation)
                    && self.reference_valid(copy.dst.allocation_id, copy.dst.generation)
            }
            // Draw, state, constant, topology, pipeline and present commands
            // name no allocation from the registered window map. The device
            // validates pipelines, surfaces and pass ordering before it creates
            // a command buffer.
            _ => true,
        }
    }

    fn bindings_valid(&self, bindings: &[BufferBinding]) -> bool {
        bindings.iter().all(|binding| {
            self.range_valid(
                binding.allocation_id,
                binding.generation,
                binding.offset,
                binding.length,
            )
        })
    }

    /// A v3 table entry is either a registered allocation range or a resource
    /// handle the host registered out of band.
    ///
    /// Texture handles are the kind 8 registrations and sampler handles are the
    /// kind 10 registrations, so an unknown handle is `UnknownHandle` before any
    /// encoder exists.
    fn table_bindings_valid(&self, entries: &[DescriptorTableEntryV3]) -> bool {
        entries.iter().all(|entry| match entry {
            DescriptorTableEntryV3::Buffer(binding) => self.range_valid(
                binding.allocation_id,
                binding.generation,
                binding.offset,
                binding.length,
            ),
            DescriptorTableEntryV3::Texture(handle) => self.textures.contains_key(handle),
            DescriptorTableEntryV3::Sampler(handle) => self.samplers.contains_key(handle),
        })
    }

    /// The first reference in `command` that fails validation, for the bounded
    /// ADR-054 diagnostic. `None` when the command is valid.
    fn v3_first_invalid_reference(&self, command: &CommandV3) -> Option<(&'static str, u64, u32)> {
        match command {
            CommandV3::Dispatch1d(dispatch) => self.first_invalid_binding(&dispatch.bindings),
            CommandV3::Dispatch3d(dispatch) => self.first_invalid_binding(&dispatch.bindings),
            CommandV3::DispatchMesh(dispatch) => self.first_invalid_binding(&dispatch.bindings),
            CommandV3::SetDescriptorTable(table) => {
                table.bindings.iter().find_map(|entry| match entry {
                    DescriptorTableEntryV3::Buffer(binding) => (!self.range_valid(
                        binding.allocation_id,
                        binding.generation,
                        binding.offset,
                        binding.length,
                    ))
                    .then_some((
                        "table-buffer",
                        binding.allocation_id,
                        binding.generation,
                    )),
                    DescriptorTableEntryV3::Texture(handle) => (!self
                        .textures
                        .contains_key(handle))
                    .then_some(("table-texture", *handle, BASE_GENERATION)),
                    DescriptorTableEntryV3::Sampler(handle) => (!self
                        .samplers
                        .contains_key(handle))
                    .then_some(("table-sampler", *handle, BASE_GENERATION)),
                })
            }
            CommandV3::BeginRenderPass(pass) => pass
                .colors
                .iter()
                .find(|color| !self.reference_valid(color.allocation_id, color.generation))
                .map(|color| ("colour-attachment", color.allocation_id, color.generation))
                .or_else(|| {
                    pass.depth_stencil
                        .as_ref()
                        .filter(|depth| {
                            !self.reference_valid(depth.allocation_id, depth.generation)
                        })
                        .map(|depth| ("depth-attachment", depth.allocation_id, depth.generation))
                }),
            CommandV3::SetVertexBuffers(set) => set.buffers.iter().find_map(|buffer| {
                (!self.range_valid(
                    buffer.allocation_id,
                    buffer.generation,
                    buffer.offset,
                    buffer.length,
                ))
                .then_some((
                    "vertex-buffer",
                    buffer.allocation_id,
                    buffer.generation,
                ))
            }),
            CommandV3::SetIndexBuffer(binding) => (!self.range_valid(
                binding.allocation_id,
                binding.generation,
                binding.offset,
                binding.length,
            ))
            .then_some(("index-buffer", binding.allocation_id, binding.generation)),
            CommandV3::SetRootBufferView(view) => (!self.range_valid(
                view.allocation_id,
                view.generation,
                view.offset,
                view.length,
            ))
            .then_some(("root-view", view.allocation_id, view.generation)),
            CommandV3::CopyTextureRegion(copy) => {
                (!self.reference_valid(copy.src.allocation_id, copy.src.generation))
                    .then_some(("copy-source", copy.src.allocation_id, copy.src.generation))
                    .or_else(|| {
                        (!self.reference_valid(copy.dst.allocation_id, copy.dst.generation))
                            .then_some(("copy-destination", copy.dst.allocation_id, copy.dst.generation))
                    })
            }
            CommandV3::CopyBufferToTexture(copy) => {
                (!self.reference_valid(copy.allocation_id, copy.generation))
                    .then_some(("upload-source", copy.allocation_id, copy.generation))
                    .or_else(|| {
                        (!self.reference_valid(
                            copy.destination_allocation_id,
                            copy.destination_generation,
                        ))
                        .then_some((
                            "upload-destination",
                            copy.destination_allocation_id,
                            copy.destination_generation,
                        ))
                    })
            }
            CommandV3::CopyTextureToBuffer(copy) => {
                (!self.reference_valid(copy.source_allocation_id, copy.source_generation))
                    .then_some((
                        "readback-source",
                        copy.source_allocation_id,
                        copy.source_generation,
                    ))
                    .or_else(|| {
                        (!self.reference_valid(
                            copy.destination_allocation_id,
                            copy.destination_generation,
                        ))
                        .then_some((
                            "readback-destination",
                            copy.destination_allocation_id,
                            copy.destination_generation,
                        ))
                    })
            }
            CommandV3::ResolveSubresource(copy) => {
                (!self.reference_valid(copy.src.allocation_id, copy.src.generation))
                    .then_some(("resolve-source", copy.src.allocation_id, copy.src.generation))
                    .or_else(|| {
                        (!self.reference_valid(copy.dst.allocation_id, copy.dst.generation))
                            .then_some(("resolve-destination", copy.dst.allocation_id, copy.dst.generation))
                    })
            }
            _ => None,
        }
    }

    fn first_invalid_binding(
        &self,
        bindings: &[BufferBinding],
    ) -> Option<(&'static str, u64, u32)> {
        bindings.iter().find_map(|binding| {
            (!self.range_valid(
                binding.allocation_id,
                binding.generation,
                binding.offset,
                binding.length,
            ))
            .then_some((
                "dispatch-binding",
                binding.allocation_id,
                binding.generation,
            ))
        })
    }

    fn reference_valid(&self, allocation_id: u64, generation: u32) -> bool {
        if self.allocations.contains_key(&allocation_id) {
            return generation == BASE_GENERATION;
        }
        self.textures
            .get(&allocation_id)
            .is_some_and(|texture| generation == texture.generation)
    }

    fn range_valid(&self, allocation_id: u64, generation: u32, offset: u64, length: u64) -> bool {
        if generation != BASE_GENERATION {
            return false;
        }
        let Some(allocation) = self.allocations.get(&allocation_id) else {
            return false;
        };
        offset
            .checked_add(length)
            .is_some_and(|end| end <= allocation.byte_len)
    }

    /// Bounded nonzero-byte probe of one bound buffer range for the draw trace.
    ///
    /// `None` when the allocation is not in this session's map, the generation
    /// is stale, or the range is not readable. Only a count is returned; the
    /// caller never sees resource bytes, so the trace stays asset-free.
    fn probe_bound_buffer(
        &self,
        allocation_id: u64,
        generation: u32,
        offset: u64,
        length: u64,
    ) -> Option<crate::macos::trace::BufferByteProbe> {
        if generation != BASE_GENERATION {
            return None;
        }
        let allocation = self.allocations.get(&allocation_id)?;
        allocation.mapping.probe_nonzero_bytes(offset, length)
    }

    /// Whether `texture_id` is a registered present surface's texture.
    ///
    /// The indexed probe publishes `rt_is_swapchain` from this so the flag comes
    /// from the kind 9 surface table the guest registered, never from a guess.
    fn is_surface_texture(&self, texture_id: u64) -> bool {
        self.surfaces.values().any(|texture| *texture == texture_id)
    }

    /// Executes one submission, enforcing exactly-once for list-bound batches.
    ///
    /// Host-side binding validation (`UnknownHandle`) runs before the ledger
    /// claim is taken, so a refused batch never consumes a claim. A claim that
    /// did reach the executor is retired with `complete` on success and
    /// released with [`ListLedger::release`] on a named refusal, so refusals do
    /// not accumulate live entries; a completed list is never re-executed.
    ///
    /// A replay of an executed list is refused with
    /// [`ReplyStatus::AlreadyExecuted`] and performs no GPU work. A submission
    /// without a list identity keeps the legacy execute-every-time behaviour.
    fn execute_or_refuse(&mut self, submission: &Submission, list: Option<ListIdentity>) -> Reply {
        let response = |status| Reply {
            sequence: submission.sequence,
            status,
        };
        let families = WorkFamilies::from_v1(&submission.commands);

        if !self.submission_bindings_valid(submission) {
            self.note_refusal(
                ReplyStatus::UnknownHandle,
                REFUSAL_CLASS_UNKNOWN_HANDLE,
                families,
                "submission references an unregistered allocation or range",
            );
            return response(ReplyStatus::UnknownHandle);
        }

        let Some(identity) = list else {
            return self.execute_submission(submission);
        };

        match self.ledger.begin(identity, submission.sequence) {
            Ok(()) => {
                let reply = self.execute_submission(submission);
                if reply.status == ReplyStatus::Ok {
                    self.ledger.complete(identity, submission.sequence);
                } else {
                    // A refused submission is resolved: release the claim so a
                    // run of refusals cannot exhaust the live-claim bound and
                    // poison every later frame.
                    self.ledger.release(identity, submission.sequence);
                }
                reply
            }
            Err(RingError::AlreadyExecuted) => {
                self.note_refusal(
                    ReplyStatus::AlreadyExecuted,
                    REFUSAL_CLASS_LEDGER,
                    families,
                    format!(
                        "list {} generation {} was already executed",
                        identity.list_id, identity.list_generation
                    ),
                );
                response(ReplyStatus::AlreadyExecuted)
            }
            // The ledger refused a claim for another reason (for example its
            // in-flight cap). No work ran and no claim is held.
            Err(_) => {
                self.note_refusal(
                    ReplyStatus::ExecutionFailed,
                    REFUSAL_CLASS_LEDGER,
                    families,
                    "the list ledger refused a claim (capacity)",
                );
                response(ReplyStatus::ExecutionFailed)
            }
        }
    }

    fn submission_bindings_valid(&self, submission: &Submission) -> bool {
        submission
            .commands
            .iter()
            .all(|command| self.bindings_within_logical_lengths(command))
    }

    fn execute_submission(&mut self, submission: &Submission) -> Reply {
        let allocations: HashMap<(u64, u32), VmBufferId> = self
            .allocations
            .iter()
            .map(|(&id, allocation)| ((id, BASE_GENERATION), allocation.buffer_id))
            .collect();
        let families = WorkFamilies::from_v1(&submission.commands);

        match self.executor.submit_batch(submission, &allocations) {
            Ok(reply) => {
                if reply.status != ReplyStatus::Ok {
                    let reason = format!("the executor answered {:?}", reply.status);
                    self.note_refusal(reply.status, classify_refusal(&reason), families, reason);
                }
                reply
            }
            Err(error) => {
                let reason = format!("Metal execution failed: {error}");
                // The wire carries a status only; this tracing error and
                // telemetry `last_error` carry the bounded Metal text.
                tracing::error!(sequence = submission.sequence, reason = %reason, "Metal batch failed");
                self.note_refusal(
                    ReplyStatus::ExecutionFailed,
                    classify_refusal(&reason),
                    families,
                    reason,
                );
                Reply {
                    sequence: submission.sequence,
                    status: ReplyStatus::ExecutionFailed,
                }
            }
        }
    }

    fn bindings_within_logical_lengths(&self, command: &Command) -> bool {
        // Every command that names buffers is checked here so the executor
        // never resolves a range past its allocation's logical length. State
        // and barrier commands carry no draw bindings; the device validates
        // their own fields (handles, generations, entry counts) before it
        // creates a command buffer.
        let bindings = match command {
            Command::Dispatch1d(dispatch) => &dispatch.bindings,
            Command::Dispatch3d(dispatch) => &dispatch.bindings,
            Command::DrawIndexed(draw) => &draw.bindings,
            Command::Draw(draw) => &draw.bindings,
            Command::DispatchMesh(dispatch) => &dispatch.bindings,
            Command::DescriptorTable(table) => &table.bindings,
            Command::SetPipeline(_) | Command::RootConstants(_) | Command::ResourceBarrier(_) => {
                return true;
            }
        };
        bindings
            .iter()
            .all(|binding| binding_within_allocation(binding, &self.allocations))
    }

    /// Handles one kind 4 request and returns the kind 129 reply payload.
    ///
    /// Every request-level failure is an explicit status-1 reply, not a
    /// connection close: the file contents never reach the error path and the
    /// peer may retry the failed ticket or a later one.
    fn register_pipeline(&mut self, payload: &[u8]) -> Vec<u8> {
        // Cycle 58: collect this request's own bucket totals so the slowest
        // bind of the boot can be attributed end to end instead of inferred
        // from the process-wide maxima.
        let trace = crate::pipeline_timing::begin_request();
        // Cycle 48: one scope for the whole request, so the other buckets are
        // read against a measured total instead of a guess.
        let _whole = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Request);
        // Cycle 46: the guest reaches the host on several independent sockets,
        // so the number handled at once says whether the host serializes the
        // pipeline path instead of the guest.
        let slot = pipeline_concurrency::enter();
        let started = std::time::Instant::now();
        let reply = match decode_pipeline_request(payload) {
            Some(PipelineRequest::V1 { ticket, entry }) => {
                self.register_compute_pipeline_v1(ticket, entry)
            }
            Some(PipelineRequest::V2(request)) => self.register_pipeline_v2(&request),
            Some(PipelineRequest::V3(request)) => self.register_pipeline_v3(&request),
            None => {
                if payload.len() >= PIPELINE_FRAME_MAGIC_V3.len()
                    && payload[..PIPELINE_FRAME_MAGIC_V3.len()] == PIPELINE_FRAME_MAGIC_V3
                {
                    self.reject_host_translation("version 3 pipeline frame failed validation")
                } else {
                    self.reject_pipeline_frame(
                        REFUSAL_CLASS_PROTOCOL,
                        "the pipeline frame is malformed or has no recognisable version",
                    )
                }
            }
        };
        let elapsed = started.elapsed();
        let breakdown = trace.finish();
        pipeline_concurrency::leave(slot, elapsed, breakdown);
        reply
    }

    /// Records and answers one pipeline-step refusal whose wire reply is the
    /// legacy single status byte.
    ///
    /// Version 1 and version 2 replies cannot carry a reason, so before Cycle 22
    /// a rejected frame left no host-side class at all. The class and the
    /// bounded reason are recorded here; the wire stays exactly one byte, so no
    /// existing guest decodes a different shape.
    fn reject_pipeline_frame(&mut self, class: &'static str, reason: impl Into<String>) -> Vec<u8> {
        let reason = bounded_gpu_reason(&reason.into());
        let reason = if reason.is_empty() {
            "the host refused the pipeline frame without a diagnostic".to_string()
        } else {
            reason
        };
        self.host_pipeline_translations_refused =
            self.host_pipeline_translations_refused.saturating_add(1);
        self.note_pipeline_refusal(class);
        self.host_translation_reason = Some(reason.clone());
        self.last_pipeline_rejection = Some(reason);
        vec![PIPELINE_REPLY_REJECTED]
    }

    /// The original kind 4 form: one ticket, one entry, a compute pipeline.
    ///
    /// The bytes on the wire are unchanged, so an old guest keeps working.
    fn register_compute_pipeline_v1(&mut self, ticket: u64, entry: &str) -> Vec<u8> {
        if ticket <= self.last_pipeline_ticket {
            return self.reject_pipeline_frame(
                REFUSAL_CLASS_REGISTRATION,
                "a version 1 pipeline ticket is not greater than the last accepted ticket",
            );
        }
        let metallib = match read_pipeline_file(&self.share_dir, ticket) {
            Ok(metallib) => metallib,
            Err(_) => {
                return self.reject_pipeline_frame(
                    REFUSAL_CLASS_REGISTRATION,
                    "the version 1 pipeline file is missing or unreadable",
                );
            }
        };
        let pipeline = match self.executor.load_pipeline(&metallib, entry) {
            Ok(pipeline) if pipeline.0 != 0 => pipeline,
            _ => {
                return self.reject_pipeline_frame(
                    REFUSAL_CLASS_REGISTRATION,
                    "the version 1 pipeline could not be loaded",
                );
            }
        };

        self.last_pipeline_ticket = ticket;
        pipeline_reply_ok(pipeline.0)
    }

    /// Version 2: one frame carries the pipeline kind, one library per stage,
    /// the encoded [`PipelineState`], the encoded [`PipelineAbi`] and the raw
    /// root-signature bytes.
    ///
    /// Every field is validated before the executor is called, so a malformed
    /// frame creates no GPU work and consumes no ticket. All three families use
    /// the registry's content-hashed per-stage entry points and the host's own
    /// handle space: each stage's function is resolved in the library its own
    /// ticket names, so a `--stdio` pool that emits one metallib per stage is
    /// registrable. A rejection is one status byte and leaves a diagnostic that
    /// names the failing family (and, from the executor, the failing stage).
    fn register_pipeline_v2(&mut self, request: &PipelineRequestV2) -> Vec<u8> {
        self.last_pipeline_rejection = None;
        let abi = match validate_pipeline_v2(request) {
            Ok(abi) => abi,
            Err(()) => {
                return self.reject_pipeline_frame(
                    REFUSAL_CLASS_PROTOCOL,
                    "version 2 pipeline frame failed validation",
                );
            }
        };
        if request
            .stages
            .iter()
            .any(|stage| stage.ticket <= self.last_pipeline_ticket)
        {
            return self.reject_pipeline_frame(
                REFUSAL_CLASS_REGISTRATION,
                format!(
                    "a stage ticket is not greater than the last accepted ticket {}",
                    self.last_pipeline_ticket
                ),
            );
        }

        // Read every per-stage library before creating anything: a missing
        // file rejects the whole frame, never a partially registered pipeline.
        let mut metallibs = Vec::with_capacity(request.stages.len());
        for stage in &request.stages {
            match read_pipeline_file(&self.share_dir, stage.ticket) {
                Ok(metallib) => metallibs.push(metallib),
                Err(_) => {
                    return self.reject_pipeline_frame(
                        REFUSAL_CLASS_REGISTRATION,
                        format!(
                            "the {} stage file is missing or unreadable",
                            pipeline_stage_label(stage.stage)
                        ),
                    );
                }
            }
        }

        let stages: Vec<PipelineStageLibrary<'_>> = request
            .stages
            .iter()
            .zip(&metallibs)
            .map(|(stage, metallib)| PipelineStageLibrary {
                stage: stage.stage,
                metallib,
                entry: &stage.entry,
            })
            .collect();
        let handle = self.allocate_content_pipeline_handle();
        if request.kind == PIPELINE_KIND_COMPUTE {
            // A version 2 frame carries pre-translated metallibs, not DXIL, so
            // the only threadgroup witness is the state chunk the guest encoded
            // from its own container. Count which of the two paths it is.
            match crate::macos::registry::compute_threadgroup_from_state(&request.state) {
                Ok(Some(_)) => {
                    self.host_compute_threadgroup_parsed =
                        self.host_compute_threadgroup_parsed.saturating_add(1);
                }
                _ => {
                    self.host_compute_threadgroup_missing =
                        self.host_compute_threadgroup_missing.saturating_add(1);
                }
            }
        }
        let outcome = match request.kind {
            PIPELINE_KIND_COMPUTE => {
                self.executor
                    .register_compute_pipeline_stages(handle, &stages, &request.state, abi)
            }
            PIPELINE_KIND_GRAPHICS => self.executor.register_graphics_pipeline_stages(
                handle,
                &stages,
                &request.state,
                abi,
            ),
            PIPELINE_KIND_MESH => {
                self.executor
                    .register_mesh_pipeline_stages(handle, &stages, &request.state, abi)
            }
            _ => {
                self.release_content_pipeline_handle(handle);
                return self.reject_pipeline_frame(REFUSAL_CLASS_PROTOCOL, "unknown pipeline kind");
            }
        };
        let id = match outcome {
            Ok(()) => handle,
            Err(error) => {
                self.release_content_pipeline_handle(handle);
                return self.reject_pipeline_frame(
                    REFUSAL_CLASS_REGISTRATION,
                    format!(
                        "{} pipeline registration failed: {error}",
                        pipeline_kind_label(request.kind)
                    ),
                );
            }
        };

        self.last_pipeline_ticket = request
            .stages
            .iter()
            .map(|stage| stage.ticket)
            .max()
            .unwrap_or(self.last_pipeline_ticket);
        pipeline_reply_ok(id)
    }

    /// Version 3: the guest uploaded real DXIL stages to the share directory and
    /// the host translates them with its own Rosetta pool (ADR-038).
    ///
    /// Every field and file is validated before any GPU work. Translation runs
    /// concurrently across the stage set through the owned [`CompilerPool`]; a
    /// failed stage is a bounded refusal naming only its stage kind and the
    /// converter failure category. The per-stage ABI is derived from the
    /// `VMRES2` reflection, never from a guest claim, and the resulting in-memory
    /// metallibs reuse the existing per-stage registry path.
    fn register_pipeline_v3(&mut self, request: &PipelineRequestV3) -> Vec<u8> {
        // Cycle 52: a prewarm registration yields the Metal compiler to first
        // binds for as long as this request runs on this session thread.
        #[cfg(target_os = "macos")]
        let _priority = crate::macos::registry::CompilePriority::enter(request.speculative);
        self.last_pipeline_rejection = None;
        let compute = request.kind == PIPELINE_KIND_COMPUTE;
        let mut state = request.state.clone();
        let guest_semantics = if request.kind == PIPELINE_KIND_GRAPHICS {
            match take_input_semantics(&mut state) {
                Ok(semantics) => semantics,
                Err(reason) => return self.reject_host_translation(reason),
            }
        } else {
            None
        };
        if let Err(reason) = validate_pipeline_v3(request, &state) {
            if compute {
                if reason.contains("threadgroup") {
                    self.host_compute_threadgroup_invalid =
                        self.host_compute_threadgroup_invalid.saturating_add(1);
                }
                self.note_compute_refusal(REFUSAL_CLASS_COMPUTE_SHADER, reason);
            }
            return self.reject_host_translation(reason);
        }
        // The translated root signature is the authoritative slot ->
        // `(space, register, kind)` map. Read it now so a missing or unreadable
        // file is a named refusal before any translation work.
        let translated_root_signature = match request.root_signature_file.as_deref() {
            Some(name) => match read_stage_file(&self.share_dir, name) {
                Ok(bytes) => Some(bytes),
                Err(_) => {
                    if compute {
                        self.note_compute_refusal(
                            REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE,
                            "the root-signature file is missing or unreadable",
                        );
                    }
                    return self.reject_host_translation(
                        "the root-signature file is missing or unreadable",
                    );
                }
            },
            None => None,
        };
        let mut dxil = Vec::with_capacity(request.stages.len());
        for stage in &request.stages {
            match read_stage_file(&self.share_dir, &stage.file) {
                Ok(bytes) => dxil.push(bytes),
                Err(_) => {
                    let reason = format!(
                        "the {} stage file is missing or unreadable",
                        pipeline_stage_label(stage.stage)
                    );
                    if compute {
                        self.note_compute_refusal(REFUSAL_CLASS_COMPUTE_SHADER, &reason);
                    }
                    return self.reject_host_translation(reason);
                }
            }
        }

        let pool = self
            .compiler_pool
            .get_or_insert_with(shared_compiler_pool)
            .clone();
        // Cycle 59: the scope covers the per-stage translations only. Before,
        // the guard lived to the end of this function, so `translate` also
        // counted the ABI build, shard wait, state lock, library, function and
        // PSO creation; the boot reported 33.8 s of `translate` with 5.2 s of
        // translation inside it.
        let translate_scope =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Translate);
        let results: Vec<Result<crate::compiler_pool::CompiledShader, PoolError>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(request.stages.len());
                for (stage, bytes) in request.stages.iter().zip(&dxil) {
                    let pool = pool.as_ref();
                    handles.push(scope.spawn(move || {
                        let job = CompileJob {
                            id: stage_job_id(stage.stage, &stage.entry, bytes),
                            stage: converter_stage_code(stage.stage),
                            entry: &stage.entry,
                            dxil: bytes,
                        };
                        pool.compile_with_reflection(&job)
                    }));
                }
                handles
                    .into_iter()
                    .map(|handle| handle.join().unwrap_or(Err(PoolError::Closed)))
                    .collect()
            });
        drop(translate_scope);
        let cache_hits = results.iter().filter(|result| {
            result.as_ref().is_ok_and(|shader| matches!(
                shader.translation, crate::compiler_pool::TranslationPath::Cache
            ))
        }).count() as u64;
        note_translation_misses(&request.stages, &dxil, &results);
        for ((stage, module), result) in request.stages.iter().zip(&dxil).zip(&results) {
            if let Ok(shader) = result {
                dump_selected_shader(stage, module, shader);
            }
        }

        if let Some((index, stage, error)) = request
            .stages
            .iter()
            .zip(&results)
            .enumerate()
            .find_map(|(index, (stage, result))| {
                result.as_ref().err().map(|error| (index, stage, error))
            })
        {
            // The worker's own bounded reason, when it is short enough for
            // telemetry, is the only way a boot can say WHY a converter died.
            let detail = pool
                .worker_stderr_for_telemetry()
                .map(|stderr| format!(": {stderr}"))
                .unwrap_or_default();
            // Live diagnosis: the 200-character telemetry line keeps the
            // converter's class but cuts the symbol list that makes a refusal
            // actionable. With the opt-in flag the whole path-scrubbed stderr
            // (already bounded by the pool's own 4 KiB retain) goes to the host
            // log; unset leaves the log byte-for-byte unchanged.
            if crate::compiler_pool::full_reason_requested() {
                let full = crate::compiler_pool::full_failure_reason(error);
                eprintln!(
                    "victory-metal-host: converter stderr stage={} detail={full}",
                    pipeline_stage_label(stage.stage)
                );
            }
            // A refusal is only actionable if its bytes can be replayed. The
            // opt-in dump writes the exact DXIL module the converter refused to
            // a caller-provided directory outside the repository; it is bounded
            // and deduplicated by job id, never enabled by default, and those
            // bytes must never be committed.
            if let Some(dir) = std::env::var_os(DUMP_REFUSED_DXIL_ENV)
                && let Some(module) = dxil.get(index)
            {
                let job = stage_job_id(stage.stage, &stage.entry, module);
                dump_refused_module(std::path::Path::new(&dir), stage.stage, job, module);
            }
            let reason = format!(
                "{} stage translation failed: {}{detail}",
                pipeline_stage_label(stage.stage),
                pool_error_category(error)
            );
            if compute {
                self.note_compute_refusal(REFUSAL_CLASS_COMPUTE_SHADER, &reason);
            }
            return self.reject_host_translation(reason);
        }
        // Translation is its own decision: every compute stage that reached a
        // metallib is counted here, before registration, so a later registration
        // refusal cannot hide a successful translation.
        if compute {
            let translated = request
                .stages
                .iter()
                .filter(|stage| stage.stage == PIPELINE_STAGE_COMPUTE)
                .count() as u64;
            self.host_compute_stages_translated = self
                .host_compute_stages_translated
                .saturating_add(translated);
        }
        let reflections: Vec<&[u8]> = results
            .iter()
            .map(|result| {
                result
                    .as_ref()
                    .expect("every stage translation succeeded")
                    .reflection
                    .as_slice()
            })
            .collect();
        let abi = match abi_from_converter_reflections(request, &reflections) {
            Ok(abi) => abi,
            Err(reason) => {
                if compute {
                    self.note_compute_refusal(REFUSAL_CLASS_COMPUTE_SHADER, &reason);
                }
                return self.reject_host_translation(reason);
            }
        };
        let abi = match translated_root_signature {
            Some(bytes) => match RootParameterMap::from_versioned_blob(&bytes) {
                Ok(map) => abi.with_root_parameters(map),
                Err(_) => {
                    // A root signature this host cannot parse is not a reason to
                    // lose an otherwise valid PSO: keep the title-index binding
                    // path, which is what Cycle 14 shipped, and record the gap.
                    eprintln!("victory-metal-host: root_signature_map_fallback reason=unparsable");
                    self.host_translation_reason =
                        Some("root-signature map fallback: unparsable".to_string());
                    abi
                }
            },
            None => abi,
        };

        // A graphics vertex function with `[[attribute(n)]]` inputs needs a
        // Metal vertex descriptor. ADR-061 prefers the layout the guest built
        // from its own `D3D12_INPUT_LAYOUT_DESC` (slots, offsets, strides and
        // step rates); only a frame without one falls back to the vertex
        // stage's DXIL `ISG1` signature, and both paths are counted.
        // Cycle 28B: the stage-in verdict of this registration, noted in the
        // per-pipeline telemetry once the pipeline exists.
        let mut stage_in_comparison: Option<StageInComparison> = None;
        if request.kind == PIPELINE_KIND_COMPUTE {
            // The translated compute container's `PSV0` is the authoritative
            // `[numthreads]` source: the guest cannot be trusted to declare it,
            // and the ABI reflection carries no threadgroup field. A missing
            // size is a named, counted class, never a `[1, 1, 1]` default and
            // never a registration refusal.
            let from_container = request
                .stages
                .iter()
                .position(|stage| stage.stage == PIPELINE_STAGE_COMPUTE)
                .and_then(|index| {
                    crate::macos::registry::compute_threadgroup_from_dxil_container(&dxil[index])
                });
            // A guest-encoded `VCTG` chunk is still a real witness when the
            // host's own container parse finds no `PSV0` (a pre-translated or
            // opaque container): keep it rather than counting a size it holds
            // as missing.
            let from_state = compute_threadgroup_from_state(&state).ok().flatten();
            match from_container.or(from_state) {
                Some(size) => {
                    self.host_compute_threadgroup_parsed =
                        self.host_compute_threadgroup_parsed.saturating_add(1);
                    if from_container.is_some() {
                        state = crate::macos::registry::encode_compute_threadgroup_state(size);
                    }
                }
                None => {
                    // No witness anywhere: register with empty state so the
                    // registry records `missing`; the guest's `Dispatch` keeps
                    // its named refusal.
                    state.clear();
                    self.host_compute_threadgroup_missing =
                        self.host_compute_threadgroup_missing.saturating_add(1);
                    tracing::warn!(
                        "compute pipeline registered without a discoverable threadgroup size; \
                         its Dispatch commands will be refused"
                    );
                }
            }
        }
        if request.kind == PIPELINE_KIND_GRAPHICS {
            let Some(vertex_index) = request
                .stages
                .iter()
                .position(|stage| stage.stage == PIPELINE_STAGE_VERTEX)
            else {
                return self.reject_host_translation("a graphics pipeline needs a vertex stage");
            };
            // Cycle 28B: the guest's declaration order and the program's
            // signature order are both legal and may differ. D3D12 matches an
            // input element to a shader input by semantic, but the converter
            // numbers Metal attributes by `ISG1` row, so an order disagreement
            // would feed the wrong stream into every stage-in slot while every
            // stride and offset check still passed. The comparison decides the
            // pipeline here, before a handle exists.
            match trailing_vertex_layout_offset(&state) {
                Some((at, end)) => {
                    // Decode here as well as in the executor: a malformed
                    // guest layout must be a named refusal, and the decode
                    // stats are the only place a per-slot stride fallback is
                    // visible to telemetry.
                    match VertexLayout::decode_with_stats(&state[at..end]) {
                        Ok((mut layout, stats)) => {
                            self.vertex_layout_guest = self.vertex_layout_guest.saturating_add(1);
                            self.vertex_layout_ia_stride_unknown = self
                                .vertex_layout_ia_stride_unknown
                                .saturating_add(u64::from(stats.unknown_stride_slots));
                            self.vertex_layout_source = "guest";
                            let mut reordered = false;
                            if let Some(guest) = &guest_semantics {
                                let result = crate::macos::vertex_layout::signature_semantics(
                                    &dxil[vertex_index],
                                )
                                .and_then(|signature| layout.reorder_to_signature(guest, &signature));
                                match result {
                                    Ok(ordered) => {
                                        reordered = layout != ordered;
                                        if reordered {
                                            state.splice(at..end, ordered.encode());
                                        }
                                        layout = ordered;
                                    }
                                    Err(error) => {
                                        count_stage_in_refusal("stage-in-semantic-mismatch");
                                        return self.reject_host_translation(format!(
                                            "stage-in semantic remap failed: {error}"
                                        ));
                                    }
                                }
                            }
                            match signature_elements(&dxil[vertex_index]) {
                                Ok(Some(signature)) => {
                                    let mut comparison = StageInComparison::compare(&layout, &signature);
                                    if let Some(word) = comparison.refusal_word() {
                                        let word = count_stage_in_refusal(word);
                                        return self.reject_host_translation(format!(
                                            "the guest vertex layout order is not the vertex \
                                             signature order: {} guest attributes, {} signature \
                                             attributes ({word})",
                                            comparison.guest_attributes(),
                                            comparison.signature_attributes(),
                                        ));
                                    }
                                    if reordered {
                                        comparison.note_reordered();
                                    }
                                    stage_in_comparison = Some(comparison);
                                }
                                // No signature to compare: published as
                                // `stage-in-unavailable`, never as a match.
                                Ok(None) => {
                                    stage_in_comparison =
                                        Some(StageInComparison::unavailable(&layout));
                                }
                                Err(error) => {
                                    return self.reject_host_translation(format!(
                                        "the vertex input signature cannot be read for the \
                                         stage-in comparison: {error}"
                                    ));
                                }
                            }
                        }
                        Err(error) => {
                            return self.reject_host_translation(format!(
                                "the guest vertex layout cannot become a Metal vertex layout: {error}"
                            ));
                        }
                    }
                }
                None => match VertexLayout::from_dxil_container(&dxil[vertex_index]) {
                    Ok(layout) if !layout.is_empty() => {
                        layout.append_to(&mut state);
                        self.vertex_layout_signature =
                            self.vertex_layout_signature.saturating_add(1);
                        self.vertex_layout_source = "signature";
                    }
                    Ok(_) => self.vertex_layout_source = "none",
                    Err(error) => {
                        return self.reject_host_translation(format!(
                            "the vertex input signature cannot become a Metal vertex layout: {error}"
                        ));
                    }
                },
            }
        }

        let position_provenance = if compute {
            None
        } else {
            PipelineState::decode(&state).ok().and_then(|state| state.position_provenance)
        };

        let stages: Vec<PipelineStageLibrary<'_>> = request
            .stages
            .iter()
            .zip(&results)
            .map(|(stage, result)| PipelineStageLibrary {
                stage: stage.stage,
                metallib: result
                    .as_ref()
                    .expect("every stage translation succeeded")
                    .metallib
                    .as_slice(),
                entry: &stage.entry,
            })
            .collect();
        let handle = self.allocate_content_pipeline_handle();
        // Cycle 25: read the translated signature's declared root shape before
        // the ABI moves into registration, so the census and the indexed-draw
        // probe can name what the pipeline declared without a second parse.
        let declared = declared_root_counts(&abi);
        let register_scope =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Register);
        let outcome = match request.kind {
            PIPELINE_KIND_COMPUTE => self
                .executor
                .register_compute_pipeline_stages(handle, &stages, &state, abi),
            PIPELINE_KIND_GRAPHICS => self
                .executor
                .register_graphics_pipeline_stages(handle, &stages, &state, abi),
            PIPELINE_KIND_MESH => self
                .executor
                .register_mesh_pipeline_stages(handle, &stages, &state, abi),
            _ => {
                self.release_content_pipeline_handle(handle);
                return self.reject_host_translation("unknown pipeline kind");
            }
        };
        drop(register_scope);
        if let Err(error) = outcome {
            self.release_content_pipeline_handle(handle);
            let reason = format!(
                "{} pipeline registration failed: {error}",
                pipeline_kind_label(request.kind)
            );
            if compute {
                self.note_compute_refusal(REFUSAL_CLASS_COMPUTE_PIPELINE, &reason);
            }
            return self.reject_host_translation(reason);
        }

        self.host_pipeline_translations_ok = self.host_pipeline_translations_ok.saturating_add(1);
        self.host_pipeline_cache_hits = self.host_pipeline_cache_hits.saturating_add(cache_hits);
        // Cycle 25: register the translated signature's declared root shape once,
        // so the root-argument census and the indexed-draw probe can name what
        // the bound pipeline declared without a second parse or a device read.
        let domain = if compute {
            crate::macos::trace::ROOT_DOMAIN_COMPUTE
        } else {
            crate::macos::trace::ROOT_DOMAIN_GRAPHICS
        };
        crate::macos::trace::note_pipeline_root_shape(crate::macos::trace::PipelineRootShape {
            pipeline_id: handle,
            domain,
            declared_constants: declared[0],
            declared_views: declared[1],
            declared_tables: declared[2],
        });
        // Cycle 28B: publish what the stage-in guard decided for this pipeline,
        // so a boot reads the fixed verdict word and the two attribute counts
        // beside the pipeline that drew.
        if let Some(comparison) = &stage_in_comparison {
            if comparison.verdict() == crate::macos::vertex_layout::StageInVerdict::Reordered {
                eprintln!(
                    "stage-in-reordered pipeline={handle} attributes={}",
                    comparison.guest_attributes()
                );
            }
            crate::macos::trace::note_stage_in(
                handle,
                comparison.verdict(),
                comparison.guest_attributes(),
                comparison.signature_attributes(),
            );
        }
        // Cycle 29: publish the guest's clip-position provenance for the
        // pipeline that may draw. A blob with no tail publishes no row rather
        // than an invented one.
        if let Some(provenance) = position_provenance.as_ref() {
            crate::macos::trace::note_position_provenance(handle, provenance);
        }
        for stage in &request.stages {
            if let Some(index) = stage_kind_index(stage.stage) {
                self.host_translated_stages[index] =
                    self.host_translated_stages[index].saturating_add(1);
            }
        }
        if compute {
            self.host_compute_pipelines_registered =
                self.host_compute_pipelines_registered.saturating_add(1);
        }
        pipeline_reply_ok(handle)
    }

    /// Records and answers one version 3 refusal with a bounded category.
    fn reject_host_translation(&mut self, reason: impl AsRef<str>) -> Vec<u8> {
        let reason = bounded_gpu_reason(reason.as_ref());
        // A reply reason is never empty: the legacy 1-byte status and the
        // `VCTG`-shaped rejection both need a bounded, non-empty word. Boot #37
        // reported `compute/host-translation` with an empty reason, which is
        // itself the defect: a refusal the boot cannot name.
        let reason = if reason.is_empty() {
            "host translation refused without a named reason".to_string()
        } else {
            reason
        };
        self.host_pipeline_translations_refused =
            self.host_pipeline_translations_refused.saturating_add(1);
        self.note_pipeline_refusal(classify_pipeline_refusal(&reason));
        self.host_translation_reason = Some(reason.clone());
        self.last_pipeline_rejection = Some(reason.clone());
        pipeline_reply_rejected(&reason)
    }
}

/// Declared root-parameter counts of one translated pipeline signature.
///
/// The three words are the constants, view (CBV/SRV/UAV) and descriptor-table
/// parameters converter reflection recorded for every stage, summed over the
/// signature. The root-argument census and the indexed-draw probe publish them
/// beside the argument whose kind the wire addressed, so one boot can say
/// whether the bound signature declared that kind at all. Counts only: no
/// register values, sizes or shader bytes.
fn declared_root_counts(abi: &PipelineAbi) -> [u16; 3] {
    use crate::macos::bindings::RootParameterKind;

    let mut counts = [0u16; 3];
    for layout in [
        abi.vertex.as_ref(),
        abi.fragment.as_ref(),
        abi.mesh.as_ref(),
        abi.object.as_ref(),
        abi.compute.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        for parameter in layout.parameters() {
            let count = match parameter.kind() {
                RootParameterKind::Constants => &mut counts[0],
                RootParameterKind::ConstantBufferView
                | RootParameterKind::ShaderResourceView
                | RootParameterKind::UnorderedAccessView => &mut counts[1],
                RootParameterKind::DescriptorTable(_) => &mut counts[2],
            };
            *count = count.saturating_add(1);
        }
    }
    counts
}

fn pipeline_reply_ok(id: u64) -> Vec<u8> {
    let mut reply = Vec::with_capacity(PIPELINE_REPLY_OK_LEN);
    reply.push(PIPELINE_REPLY_OK);
    reply.extend_from_slice(&id.to_le_bytes());
    reply
}

/// One version 3 rejection: status byte, bounded reason length and reason.
///
/// The older v1/v2 frames keep their one-byte rejection; only the new frame
/// carries a reason, so no existing guest decodes a different shape.
fn pipeline_reply_rejected(reason: &str) -> Vec<u8> {
    let mut reason = bounded_gpu_reason(reason);
    if reason.is_empty() {
        // A zero-length reason frame is decoded as a malformed reply by the
        // guest, which is indistinguishable from an empty refusal. Never send
        // one: the named fallback keeps the class diagnosable.
        reason = "host translation refused without a named reason".to_string();
    }
    let bytes = reason.as_bytes();
    let len = bytes.len().min(MAX_PIPELINE_REJECTION_REASON);
    let mut reply = Vec::with_capacity(1 + 2 + len);
    reply.push(PIPELINE_REPLY_REJECTED);
    reply.extend_from_slice(&u16::try_from(len).expect("reason is bounded").to_le_bytes());
    reply.extend_from_slice(&bytes[..len]);
    reply
}

/// Removes the optional guest identity list before normal VPS validation.
fn take_input_semantics(
    state: &mut Vec<u8>,
) -> Result<Option<Vec<[u8; crate::input_semantics::ID_LEN]>>, &'static str> {
    use crate::input_semantics::{ID_LEN, MAGIC};
    let Some((layout, _)) = trailing_vertex_layout_offset(state) else {
        return Ok(None);
    };
    let Some(footer) = layout.checked_sub(MAGIC.len())
        .filter(|&start| state[start..layout] == MAGIC)
    else {
        return Ok(None);
    };
    let count = usize::from(state[layout + 5]);
    let start = footer.checked_sub(count * ID_LEN)
        .ok_or("truncated stage-in semantic metadata")?;
    let ids = state[start..footer].chunks_exact(ID_LEN)
        .map(|id| id.try_into().expect("fixed semantic ID width"))
        .collect();
    state.drain(start..layout);
    Ok(Some(ids))
}

/// Offset of the trailing `VMVD` chunk a guest appended to a pipeline state
/// blob, if one is there.
///
/// The chunk is the last section and its length follows from its header, so a
/// stray `VMVD` inside an entry-point name never matches. A malformed chunk
/// with a plausible header still matches and is refused by the caller's
/// decode rather than silently replaced.
/// The guest's input-layout chunk inside `state`: where it starts and where it
/// ends.
///
/// The end is the start of the `VMPP` clip-position provenance chunk when the
/// guest appended one (ADR-111), because that chunk is not part of the layout.
/// A caller that slices to the end of the blob hands the layout decoder a tail
/// it correctly rejects as trailing bytes, which fails a pipeline the guest
/// registered perfectly well.
fn trailing_vertex_layout_offset(state: &[u8]) -> Option<(usize, usize)> {
    use crate::macos::registry::{
        POSITION_PROVENANCE_LEN, POSITION_PROVENANCE_MAGIC, POSITION_PROVENANCE_VERSION,
    };
    use crate::macos::vertex_layout::{
        MAX_VERTEX_ATTRIBUTES, VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC,
        VERTEX_LAYOUT_V2_TRAILER_LEN, VERTEX_LAYOUT_VERSION, VERTEX_LAYOUT_VERSION_1,
        VERTEX_LAYOUT_VERSION_3, VERTEX_SLOT_LEN,
    };
    if state.len() < VERTEX_LAYOUT_HEADER_LEN {
        return None;
    }
    // The guest may append the `VMPP` clip-position provenance chunk after its
    // descriptor. That chunk is not part of the layout, so the layout must end
    // where the chunk starts.
    let end = if state.len() >= POSITION_PROVENANCE_LEN {
        let tail_at = state.len() - POSITION_PROVENANCE_LEN;
        let tail = &state[tail_at..];
        let is_provenance_tail = tail.starts_with(&POSITION_PROVENANCE_MAGIC)
            && tail[4] == POSITION_PROVENANCE_VERSION
            && crate::macos::registry::PositionProvenance::decode(tail).is_ok();
        if is_provenance_tail {
            tail_at
        } else {
            state.len()
        }
    } else {
        state.len()
    };
    if end < VERTEX_LAYOUT_HEADER_LEN {
        return None;
    }
    let max_chunk = VERTEX_LAYOUT_HEADER_LEN
        + VERTEX_ATTRIBUTE_LEN * MAX_VERTEX_ATTRIBUTES
        + VERTEX_LAYOUT_V2_TRAILER_LEN
        + VERTEX_SLOT_LEN * MAX_VERTEX_ATTRIBUTES;
    let start = end.saturating_sub(max_chunk);
    for at in (start..=end - VERTEX_LAYOUT_HEADER_LEN).rev() {
        if state.get(at..at + 4) != Some(&VERTEX_LAYOUT_MAGIC[..]) {
            continue;
        }
        let count = usize::from(state[at + 5]);
        if count == 0 || count > MAX_VERTEX_ATTRIBUTES {
            continue;
        }
        let attributes_end = at + VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * count;
        let expected = match state[at + 4] {
            VERTEX_LAYOUT_VERSION_1 => attributes_end,
            // Version 3 shares version 2's slot table; it only reinterprets a
            // zero slot stride as dynamic. Reading it here is what keeps a v3
            // guest layout from being replaced by the signature-derived fixed
            // layout, which would reinstate the guessed stride this cycle
            // removes.
            VERTEX_LAYOUT_VERSION | VERTEX_LAYOUT_VERSION_3 => {
                let Some(&slot_count) = state.get(attributes_end) else {
                    continue;
                };
                let slot_count = usize::from(slot_count);
                if slot_count == 0 || slot_count > MAX_VERTEX_ATTRIBUTES {
                    continue;
                }
                attributes_end + VERTEX_LAYOUT_V2_TRAILER_LEN + VERTEX_SLOT_LEN * slot_count
            }
            _ => continue,
        };
        if expected == end {
            return Some((at, end));
        }
    }
    None
}

/// The converter's own stage code for a wire stage code.
fn converter_stage_code(stage: u8) -> u32 {
    match stage {
        PIPELINE_STAGE_VERTEX => 1,
        PIPELINE_STAGE_PIXEL => 2,
        PIPELINE_STAGE_MESH => 5,
        PIPELINE_STAGE_OBJECT => 6,
        _ => 8,
    }
}

/// The telemetry bucket of a wire stage code.
fn stage_kind_index(stage: u8) -> Option<usize> {
    Some(match stage {
        PIPELINE_STAGE_VERTEX => 0,
        PIPELINE_STAGE_PIXEL => 1,
        PIPELINE_STAGE_MESH => 2,
        PIPELINE_STAGE_OBJECT => 3,
        PIPELINE_STAGE_COMPUTE => 4,
        _ => return None,
    })
}

/// Environment variable naming a directory for refused DXIL modules.
///
/// Opt-in live diagnosis only: a refused module cannot be replayed unless its
/// bytes were kept, and the converter's reason alone (a class) does not say
/// which construct failed. Bounded by [`REFUSED_DXIL_DUMP_MAX`] files and
/// deduplicated by job id. The bytes are a shader dump: they belong outside the
/// repository and are never committed.
pub const DUMP_REFUSED_DXIL_ENV: &str = "VICTORY_DUMP_REFUSED_DXIL";

/// Refused modules one process writes, regardless of the directory's contents.
const REFUSED_DXIL_DUMP_MAX: u64 = 64;

/// Writes one refused module as `<stage>-<job id>.dxil` when bounds allow.
///
/// Failures are ignored: a diagnostic must never change the refusal it is
/// describing.
fn dump_refused_module(dir: &std::path::Path, stage: u8, job: u64, module: &[u8]) {
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    if WRITTEN.load(Ordering::Relaxed) >= REFUSED_DXIL_DUMP_MAX {
        return;
    }
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let path = dir.join(format!("stage{stage}-{job:016x}.dxil"));
    if path.exists() {
        return;
    }
    if std::fs::write(&path, module).is_ok() {
        WRITTEN.fetch_add(1, Ordering::Relaxed);
        eprintln!(
            "victory-metal-host: refused dxil stage={stage} job={job:016x} bytes={}",
            module.len()
        );
    }
}

/// A stable, non-proprietary category for a pool failure.
///
/// It never contains a worker path, a file name, reflection text or shader
/// bytes: the boot telemetry only needs to say which converter stage failed.
fn pool_error_category(error: &PoolError) -> &'static str {
    match error {
        PoolError::NoWorkerProgram => "no converter worker",
        PoolError::InvalidJob(_) => "invalid conversion job",
        PoolError::Spawn { .. } => "converter worker unavailable",
        PoolError::WorkerWrite { .. } | PoolError::WorkerRead { .. } => {
            "converter worker I/O failed"
        }
        PoolError::WorkerExited { .. } => "converter worker exited",
        PoolError::SequenceMismatch { .. } | PoolError::IdMismatch { .. } => {
            "converter protocol mismatch"
        }
        PoolError::WorkerFailed { .. } => "converter rejected the shader",
        PoolError::Protocol { .. } => "converter protocol error",
        PoolError::Timeout { .. } => "converter timed out",
        PoolError::Closed => "converter pool closed",
    }
}

/// A stable job id for one stage, matching the guest's own derivation.
fn stage_job_id(stage: u8, entry: &str, dxil: &[u8]) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&converter_stage_code(stage).to_le_bytes());
    hasher.update(entry.as_bytes());
    hasher.update(dxil);
    let digest = hasher.finalize();
    u64::from_le_bytes(digest.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// Builds the per-stage [`PipelineAbi`] from the converter reflection JSON.
///
/// This is the host-side equivalent of the guest's `VAB1` decoder: the host
/// just received the reflection itself, so it derives the layout directly
/// instead of trusting a guest blob. An empty or unparsable reflection, or one
/// whose entry point disagrees with the frame, is an explicit bounded refusal.
fn abi_from_converter_reflections(
    request: &PipelineRequestV3,
    reflections: &[&[u8]],
) -> Result<PipelineAbi, String> {
    let mut abi = PipelineAbi::default();
    for (stage, reflection) in request.stages.iter().zip(reflections) {
        let label = pipeline_stage_label(stage.stage);
        let text = std::str::from_utf8(reflection)
            .map_err(|_| format!("the {label} stage reflection is not UTF-8"))?;
        if text.trim().is_empty() {
            return Err(format!("the {label} stage reflection is empty"));
        }
        let layout = RootSignatureLayout::from_converter_reflection_json_detailed(text).map_err(
            |error| format!("the {label} stage reflection is not a usable root layout: {error}"),
        )?;
        if !layout.entry_point().is_empty() && layout.entry_point() != stage.entry {
            return Err(format!(
                "the {label} stage reflection names a different entry point"
            ));
        }
        match stage.stage {
            PIPELINE_STAGE_VERTEX if request.kind == PIPELINE_KIND_GRAPHICS => {
                abi.vertex = Some(layout)
            }
            PIPELINE_STAGE_PIXEL if request.kind != PIPELINE_KIND_COMPUTE => {
                abi.fragment = Some(layout)
            }
            PIPELINE_STAGE_MESH if request.kind == PIPELINE_KIND_MESH => abi.mesh = Some(layout),
            PIPELINE_STAGE_OBJECT if request.kind == PIPELINE_KIND_MESH => {
                abi.object = Some(layout)
            }
            PIPELINE_STAGE_COMPUTE if request.kind == PIPELINE_KIND_COMPUTE => {
                abi.compute = Some(layout)
            }
            _ => {
                return Err(format!(
                    "the {label} stage cannot appear in a {} pipeline",
                    pipeline_kind_label(request.kind)
                ));
            }
        }
    }
    Ok(abi)
}

/// Human-readable name of a version 2 pipeline kind.
fn pipeline_kind_label(kind: u8) -> &'static str {
    match kind {
        PIPELINE_KIND_COMPUTE => "compute",
        PIPELINE_KIND_GRAPHICS => "graphics",
        PIPELINE_KIND_MESH => "mesh",
        _ => "unknown",
    }
}

/// Human-readable name of a version 2 stage code.
fn pipeline_stage_label(stage: u8) -> &'static str {
    match stage {
        PIPELINE_STAGE_VERTEX => "vertex",
        PIPELINE_STAGE_PIXEL => "pixel",
        PIPELINE_STAGE_MESH => "mesh",
        PIPELINE_STAGE_OBJECT => "object",
        PIPELINE_STAGE_COMPUTE => "compute",
        _ => "unknown",
    }
}

/// Maps one wire stage code to the registry role of the function it names.
fn registry_stage_role(stage: u8) -> Result<FunctionRole, MetalError> {
    Ok(match stage {
        PIPELINE_STAGE_VERTEX => FunctionRole::Vertex,
        PIPELINE_STAGE_PIXEL => FunctionRole::Fragment,
        PIPELINE_STAGE_MESH => FunctionRole::Mesh,
        PIPELINE_STAGE_OBJECT => FunctionRole::Object,
        PIPELINE_STAGE_COMPUTE => FunctionRole::Kernel,
        _ => {
            return Err(MetalError::InvalidArg(
                "pipeline stage code is not one an executor registers",
            ));
        }
    })
}

/// Rewrites the frame's per-stage libraries as registry stage libraries.
fn registry_stages<'a>(
    stages: &'a [PipelineStageLibrary<'a>],
) -> Result<Vec<StageLibrary<'a>>, MetalError> {
    stages
        .iter()
        .map(|stage| {
            Ok(StageLibrary {
                role: registry_stage_role(stage.stage)?,
                metallib: stage.metallib,
                entry: stage.entry,
            })
        })
        .collect()
}

impl<E: BatchExecutor> Drop for IpcHost<E> {
    fn drop(&mut self) {
        // The guest-visible page is unmapped when this struct drops its mapping.
        // Detach it first: an asynchronous executor drains its GPU pipeline there,
        // so no completion handler can publish into released memory.
        if self.fence_page.take().is_some() {
            self.executor.detach_fence_page();
        }
        // `release_all` only needs the executor and the allocation map.
        self.release_all();
    }
}

fn binding_within_allocation(
    binding: &BufferBinding,
    allocations: &BTreeMap<u64, RegisteredAllocation>,
) -> bool {
    if binding.generation != BASE_GENERATION {
        return false;
    }
    let Some(allocation) = allocations.get(&binding.allocation_id) else {
        return false;
    };
    binding
        .checked_end()
        .is_some_and(|end| end <= allocation.byte_len)
}

/// Reason a version 3 request envelope could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
enum V3RequestError {
    /// The envelope carried no usable sequence, so no reply can be correlated.
    Unsequenced,
    /// The envelope sequence is known, but the request was refused.
    Rejected {
        /// Sequence the reply must echo.
        sequence: u32,
        /// Bounded host reason carried by the error reply.
        reason: String,
    },
}

/// One decoded version 3 request envelope.
#[derive(Debug, Clone, PartialEq)]
struct V3Request {
    /// The encoded [`SubmissionV3`] the envelope declared.
    submission: SubmissionV3,
    /// The guest's root-argument plan, when the request carried one.
    plan: Option<RootParameterPlan>,
}

/// Decodes one version 3 request envelope.
///
/// Layout: `magic[4]`, `version u16`, `sequence u32`, reserved `u16`,
/// `submission_len u32`, then exactly `submission_len` bytes decoded by
/// [`decode_submission_v3`] and an optional trailing root-argument section
/// (`plan_len u32`, exactly `plan_len` plan bytes). The envelope sequence must
/// match the encoded submission. Every length and version check happens before
/// the codec sees the frame, and the codec itself rejects truncation, trailing
/// bytes and oversized payloads, so hostile input never panics.
fn decode_v3_request(payload: &[u8]) -> Result<V3Request, V3RequestError> {
    if payload.len() < V3_REQUEST_HEADER_LEN {
        return Err(V3RequestError::Unsequenced);
    }
    if payload[..V3_REQUEST_MAGIC.len()] != V3_REQUEST_MAGIC {
        return Err(V3RequestError::Unsequenced);
    }

    let version = read_u16(payload, 4);
    let sequence = read_u32(payload, 6);
    if sequence == 0 {
        // A zero sequence is not a reply-correlatable request.
        return Err(V3RequestError::Unsequenced);
    }
    if version != PROTOCOL_VERSION_V3 {
        return Err(V3RequestError::Rejected {
            sequence,
            reason: format!(
                "version 3 request envelope has version {version}, expected {PROTOCOL_VERSION_V3}"
            ),
        });
    }
    if read_u16(payload, 10) != 0 {
        return Err(V3RequestError::Rejected {
            sequence,
            reason: "version 3 request reserved word is nonzero".to_string(),
        });
    }

    let declared =
        usize::try_from(read_u32(payload, 12)).map_err(|_| V3RequestError::Rejected {
            sequence,
            reason: "version 3 request length does not fit the host address space".to_string(),
        })?;
    if declared > MAX_SUBMISSION_V3_LEN {
        return Err(V3RequestError::Rejected {
            sequence,
            reason: format!(
                "version 3 request declares {declared} bytes, over the {MAX_SUBMISSION_V3_LEN}-byte limit"
            ),
        });
    }
    let frame = &payload[V3_REQUEST_HEADER_LEN..];
    if frame.len() < declared {
        return Err(V3RequestError::Rejected {
            sequence,
            reason: format!(
                "version 3 request declares {declared} bytes but carries {}",
                frame.len()
            ),
        });
    }
    let (submission_frame, section) = frame.split_at(declared);
    let plan = decode_root_plan_section(section, declared)
        .map_err(|reason| V3RequestError::Rejected { sequence, reason })?;

    let submission =
        decode_submission_v3(submission_frame).map_err(|error| V3RequestError::Rejected {
            sequence,
            reason: format!("version 3 submission frame was refused: {error}"),
        })?;
    if submission.sequence != sequence {
        return Err(V3RequestError::Rejected {
            sequence,
            reason: format!(
                "version 3 request sequence {sequence} does not match submission sequence {}",
                submission.sequence
            ),
        });
    }
    Ok(V3Request { submission, plan })
}

/// Decodes the optional root-argument section that follows a version 3 frame.
///
/// An empty section is a request without a plan, which decodes exactly as this
/// host decoded before the section existed. A present section must be
/// `plan_len: u32 LE` followed by exactly `plan_len` plan bytes; anything else
/// is refused by name so a malformed plan never becomes a shifted read.
fn decode_root_plan_section(
    section: &[u8],
    submission_len: usize,
) -> Result<Option<RootParameterPlan>, String> {
    if section.is_empty() {
        return Ok(None);
    }
    if section.len() < 4 {
        return Err(format!(
            "version 3 request carries {} trailing byte(s) after the {submission_len}-byte submission, fewer than a root-argument plan length",
            section.len()
        ));
    }
    let plan_len = usize::try_from(read_u32(section, 0)).unwrap_or(usize::MAX);
    if plan_len == 0 {
        return Err("version 3 request carries an empty root-argument plan section".to_string());
    }
    if plan_len > crate::root_arguments::MAX_ROOT_PLAN_LEN {
        return Err(format!(
            "version 3 root-argument plan declares {plan_len} bytes, over the {}-byte limit",
            crate::root_arguments::MAX_ROOT_PLAN_LEN
        ));
    }
    let plan_bytes = section.get(4..4 + plan_len).ok_or_else(|| {
        format!(
            "version 3 request carries {} trailing byte(s) after its {submission_len}-byte submission, fewer than the {plan_len}-byte root-argument plan it declares",
            section.len()
        )
    })?;
    if section.len() != 4 + plan_len {
        return Err(format!(
            "version 3 request carries {} byte(s) after the {plan_len}-byte root-argument plan it declares",
            section.len() - 4 - plan_len
        ));
    }
    decode_root_plan(plan_bytes)
        .map(Some)
        .map_err(|error| format!("version 3 root-argument plan was refused: {error}"))
}

fn write_v3_reply(
    stream: &mut TcpStream,
    reply: Reply,
    reason: Option<&str>,
) -> Result<(), HostError> {
    let encoded = wire::encode_reply_with_reason(&reply, reason)?;
    write_frame(stream, KIND_SUBMISSION_V3, &encoded)
}

fn read_u16(payload: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([payload[offset], payload[offset + 1]])
}

fn read_u32(payload: &[u8], offset: usize) -> u32 {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&payload[offset..offset + 4]);
    u32::from_le_bytes(bytes)
}

fn read_u64(payload: &[u8], offset: usize) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&payload[offset..offset + 8]);
    u64::from_le_bytes(bytes)
}

/// One kind 4 request decoded from the wire.
enum PipelineRequest<'a> {
    /// The original `ticket + entry` compute request.
    V1 { ticket: u64, entry: &'a str },
    /// The versioned multi-stage request.
    V2(PipelineRequestV2),
    /// The versioned share-dir DXIL request the host translates itself.
    V3(PipelineRequestV3),
}

/// One `(stage, ticket, entry)` of a version 2 request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PipelineStageEntry {
    stage: u8,
    ticket: u64,
    entry: String,
}

/// A fully decoded version 2 kind 4 request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PipelineRequestV2 {
    kind: u8,
    stages: Vec<PipelineStageEntry>,
    state: Vec<u8>,
    abi: Vec<u8>,
    root_signature: Vec<u8>,
}

/// Environment variable naming a directory that receives one line per host
/// translation the pool did not serve from its cache (Cycle 52 diagnosis).
///
/// Each line is `stage entry dxil_len dxil_blake3`; the first 64 distinct
/// modules are also written as `<blake3>.dxil` so two boots can be diffed.
/// Opt-in, bounded, outside the repository; the bytes are derived from title
/// shaders and must never be committed.
const MISS_LOG_ENV: &str = "VICTORY_METAL_TRANSLATION_MISS_LOG";

/// Saves the first translation of each selected GPU fault shader to an
/// existing local directory, including translations served from cache.
/// These artifacts are diagnostic only and must be kept outside the repo.
fn dump_selected_shader(
    stage: &PipelineStageFile,
    dxil: &[u8],
    shader: &crate::compiler_pool::CompiledShader,
) {
    use std::io::Write as _;
    use std::sync::OnceLock;

    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| {
        std::env::var_os("VICTORY_METAL_GPU_FAULT_SHADER_DUMP_DIR")
            .map(std::path::PathBuf::from)
            .filter(|dir| dir.is_dir())
    }) else {
        return;
    };
    let compute_entry = (stage.stage == PIPELINE_STAGE_COMPUTE).then_some(stage.entry.as_str());
    let Some(id) = crate::macos::gpu_fault::selected_shader_id(&shader.metallib, compute_entry) else {
        return;
    };
    // At most eight IDs are selected. Reserve the DXIL name first so repeated
    // registrations never replace the first capture for that library.
    let artifacts = [
        ("dxil", dxil),
        ("metallib", shader.metallib.as_slice()),
        ("json", shader.reflection.as_slice()),
    ];
    for (extension, bytes) in artifacts {
        let path = dir.join(format!("{id:016x}.{extension}"));
        let written = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|mut file| file.write_all(bytes));
        if let Err(error) = written {
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                tracing::warn!(shader = format_args!("{id:016x}"), %error, "shader capture failed");
            }
            return;
        }
    }
    tracing::info!(shader = format_args!("{id:016x}"), "captured selected shader translation");
}

fn note_translation_misses(
    stages: &[PipelineStageFile],
    dxil: &[Vec<u8>],
    results: &[Result<crate::compiler_pool::CompiledShader, PoolError>],
) {
    use std::io::Write as _;
    static DUMPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(dir) = std::env::var_os(MISS_LOG_ENV) else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    for ((stage, bytes), result) in stages.iter().zip(dxil).zip(results) {
        let Ok(shader) = result else { continue };
        if matches!(shader.translation, crate::compiler_pool::TranslationPath::Cache) {
            continue;
        }
        let hash = blake3::hash(bytes).to_hex().to_string();
        let line = format!("{} {} {} {}\n", stage.stage, stage.entry, bytes.len(), hash);
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("misses.txt"))
        {
            let _ = file.write_all(line.as_bytes());
        }
        if DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            let _ = std::fs::write(dir.join(format!("{hash}.dxil")), bytes);
        }
    }
}

/// One `(stage, share-relative DXIL file, entry)` of a version 3 request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PipelineStageFile {
    stage: u8,
    file: String,
    entry: String,
}

/// A fully decoded version 3 kind 4 request.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PipelineRequestV3 {
    kind: u8,
    /// Byte 7 bit 0: a guest prewarm worker's registration (Cycle 52).
    speculative: bool,
    stages: Vec<PipelineStageFile>,
    state: Vec<u8>,
    root_signature_file: Option<String>,
}

/// Decodes a kind 4 payload into a ticket and a validated entry name.
fn decode_pipeline_request(payload: &[u8]) -> Option<PipelineRequest<'_>> {
    if payload.len() >= PIPELINE_FRAME_MAGIC_V3.len()
        && payload[..PIPELINE_FRAME_MAGIC_V3.len()] == PIPELINE_FRAME_MAGIC_V3
    {
        return decode_pipeline_request_v3(payload).map(PipelineRequest::V3);
    }
    if payload.len() >= PIPELINE_FRAME_MAGIC.len()
        && payload[..PIPELINE_FRAME_MAGIC.len()] == PIPELINE_FRAME_MAGIC
    {
        return decode_pipeline_request_v2(payload).map(PipelineRequest::V2);
    }
    decode_pipeline_request_v1(payload).map(|(ticket, entry)| PipelineRequest::V1 { ticket, entry })
}

/// Decodes the original kind 4 payload: `ticket: u64, entry_len: u16, entry`.
fn decode_pipeline_request_v1(payload: &[u8]) -> Option<(u64, &str)> {
    if payload.len() < PIPELINE_HEADER_LEN {
        return None;
    }
    let ticket = read_u64(payload, 0);
    if ticket == 0 {
        return None;
    }
    let entry_len = u16::from_le_bytes([payload[8], payload[9]]) as usize;
    if entry_len == 0
        || entry_len > MAX_PIPELINE_ENTRY_LEN
        || payload.len() != PIPELINE_HEADER_LEN + entry_len
    {
        return None;
    }
    let entry = std::str::from_utf8(&payload[PIPELINE_HEADER_LEN..]).ok()?;
    valid_pipeline_entry(entry).then_some((ticket, entry))
}

/// Decodes the version 2 frame.
///
/// | offset | size | field |
/// | ---: | ---: | --- |
/// | 0 | 4 | magic `VP2\0` |
/// | 4 | 1 | frame version, `1` |
/// | 5 | 1 | pipeline kind: 0 compute, 1 graphics, 2 mesh |
/// | 6 | 1 | stage count, 1..=4 |
/// | 7 | 1 | reserved, zero |
/// | 8 | 4 | encoded `PipelineState` length |
/// | 12 | 4 | encoded pipeline ABI length |
/// | 16 | 4 | raw root-signature length |
/// | 20 | 4 | reserved, zero |
/// | 24 | N | stage entries: `stage u8, ticket u64, entry_len u16, entry` |
/// | ... | S | encoded `PipelineState` |
/// | ... | A | encoded pipeline ABI (`VAB1` container) |
/// | ... | R | raw root-signature bytes |
fn decode_pipeline_request_v2(payload: &[u8]) -> Option<PipelineRequestV2> {
    if payload.len() < PIPELINE_V2_HEADER_LEN {
        return None;
    }
    if payload[..4] != PIPELINE_FRAME_MAGIC {
        return None;
    }
    let version = payload[4];
    let kind = payload[5];
    let stage_count = payload[6];
    if version != PIPELINE_FRAME_VERSION_V2
        || kind > PIPELINE_KIND_MESH
        || stage_count == 0
        || usize::from(stage_count) > PIPELINE_V2_MAX_STAGES
        || payload[7] != 0
    {
        return None;
    }
    let state_len = usize::try_from(read_u32_checked(payload, 8)?).ok()?;
    let abi_len = usize::try_from(read_u32_checked(payload, 12)?).ok()?;
    let root_len = usize::try_from(read_u32_checked(payload, 16)?).ok()?;
    if read_u32_checked(payload, 20)? != 0
        || state_len > MAX_PIPELINE_STATE_BYTES
        || abi_len > MAX_PIPELINE_ABI_BYTES
        || root_len > MAX_ROOT_SIGNATURE_BYTES
    {
        return None;
    }

    let mut offset = PIPELINE_V2_HEADER_LEN;
    let mut stages = Vec::with_capacity(usize::from(stage_count));
    for _ in 0..stage_count {
        let stage = *payload.get(offset)?;
        offset = offset.checked_add(1)?;
        let ticket = read_u64_checked(payload, offset)?;
        offset = offset.checked_add(8)?;
        let entry_len = usize::from(read_u16_checked(payload, offset)?);
        offset = offset.checked_add(2)?;
        if entry_len == 0 || entry_len > MAX_PIPELINE_ENTRY_LEN {
            return None;
        }
        let end = offset.checked_add(entry_len)?;
        let entry = std::str::from_utf8(payload.get(offset..end)?).ok()?;
        if !valid_pipeline_entry(entry) {
            return None;
        }
        stages.push(PipelineStageEntry {
            stage,
            ticket,
            entry: entry.to_string(),
        });
        offset = end;
    }

    let state_end = offset.checked_add(state_len)?;
    let state = payload.get(offset..state_end)?.to_vec();
    let abi_end = state_end.checked_add(abi_len)?;
    let abi = payload.get(state_end..abi_end)?.to_vec();
    let root_end = abi_end.checked_add(root_len)?;
    let root_signature = payload.get(abi_end..root_end)?.to_vec();
    if root_end != payload.len() {
        return None;
    }

    Some(PipelineRequestV2 {
        kind,
        stages,
        state,
        abi,
        root_signature,
    })
}

/// Decodes the version 3 frame.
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
/// | ... | R | root-signature file name (optional) |
fn decode_pipeline_request_v3(payload: &[u8]) -> Option<PipelineRequestV3> {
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
        || read_u16_checked(payload, 14)? != 0
        || read_u32_checked(payload, 16)? != 0
        || read_u32_checked(payload, 20)? != 0
    {
        return None;
    }
    let state_len = usize::try_from(read_u32_checked(payload, 8)?).ok()?;
    let root_len = usize::from(read_u16_checked(payload, 12)?);
    if state_len > MAX_PIPELINE_STATE_BYTES || root_len > STAGE_FILE_NAME_LEN {
        return None;
    }

    let mut offset = PIPELINE_V3_HEADER_LEN;
    let mut stages = Vec::with_capacity(usize::from(stage_count));
    for _ in 0..stage_count {
        let stage = *payload.get(offset)?;
        offset = offset.checked_add(1)?;
        let name_len = usize::from(read_u16_checked(payload, offset)?);
        offset = offset.checked_add(2)?;
        if name_len != STAGE_FILE_NAME_LEN {
            return None;
        }
        let name_end = offset.checked_add(name_len)?;
        let file = std::str::from_utf8(payload.get(offset..name_end)?).ok()?;
        if !valid_stage_file_name(file) {
            return None;
        }
        offset = name_end;
        let entry_len = usize::from(read_u16_checked(payload, offset)?);
        offset = offset.checked_add(2)?;
        if entry_len == 0 || entry_len > MAX_PIPELINE_ENTRY_LEN {
            return None;
        }
        let entry_end = offset.checked_add(entry_len)?;
        let entry = std::str::from_utf8(payload.get(offset..entry_end)?).ok()?;
        if !valid_pipeline_entry(entry) {
            return None;
        }
        offset = entry_end;
        stages.push(PipelineStageFile {
            stage,
            file: file.to_string(),
            entry: entry.to_string(),
        });
    }

    let state_end = offset.checked_add(state_len)?;
    let state = payload.get(offset..state_end)?.to_vec();
    let root_end = state_end.checked_add(root_len)?;
    let root = std::str::from_utf8(payload.get(state_end..root_end)?).ok()?;
    if root_end != payload.len() || (root_len != 0 && !valid_stage_file_name(root)) {
        return None;
    }

    Some(PipelineRequestV3 {
        kind,
        speculative: payload[7] & PIPELINE_FLAG_SPECULATIVE != 0,
        stages,
        state,
        root_signature_file: (root_len != 0).then(|| root.to_string()),
    })
}

/// Validates a compute pipeline's opaque `state` blob.
///
/// Compute state has always been opaque: an empty blob and a historical
/// non-`VCTG` blob both register, and the registry records the threadgroup size
/// as `missing` rather than rejecting the pipeline. ADR-067 added a `VCTG`
/// chunk, and Boot #37 proved the old "must decode as `VPS1`" check turned that
/// valid chunk into `compute/host-translation: the compute pipeline state is
/// not a valid VPS1 blob`, refusing an otherwise translatable compute stage.
///
/// Only a `VCTG`-prefixed record that contradicts itself (truncated, another
/// version, or a zero dimension) is refused, with its own named reason; a
/// container without the metadata is never a refusal.
fn validate_compute_state(state: &[u8]) -> Result<(), &'static str> {
    if state.is_empty() {
        return Ok(());
    }
    match compute_threadgroup_from_state(state) {
        Ok(_) => Ok(()),
        Err(_) => Err("the compute pipeline threadgroup record is malformed"),
    }
}

/// The exact reason a vertex-only graphics state is not a depth-only pipeline.
///
/// A D3D12 graphics PSO with no pixel shader cannot write colour: its RTV
/// formats are inert, so `colour_formats` alone never makes the state
/// malformed. The state must still name no fragment function the absent pixel
/// stage cannot provide, no object entry a graphics set cannot carry, and one
/// depth attachment Metal can compile `fragmentFunction = nil` against.
///
/// Returned as `&'static str` so the rejection reason stays a named class; the
/// numeric shape is published separately by [`note_depth_only_graphics_shape`].
fn depth_only_graphics_mismatch(state: &PipelineState) -> Option<&'static str> {
    if state
        .fragment_entry
        .as_deref()
        .is_some_and(|entry| !entry.is_empty())
    {
        return Some(
            "the depth-only graphics pipeline state names a fragment entry but the frame carries \
             no pixel stage",
        );
    }
    if state.object_entry.is_some() {
        return Some(
            "the depth-only graphics pipeline state names an object entry but the frame carries \
             no object stage",
        );
    }
    if state.depth_format.is_none() {
        return Some(
            "the depth-only graphics pipeline state needs one depth attachment format and declares \
             none",
        );
    }
    // Without the depth/stencil state a real depth pass declares, a colour
    // format in a pixel-less state is not provably inert. Keep the historical
    // named refusal rather than silently dropping a possibly meaningful shape.
    if !state.color_formats.is_empty() && state.depth_stencil.is_none() {
        return Some(
            "the depth-only graphics pipeline state declares colour formats but no depth/stencil \
             state, so the colour shape cannot be proved inert",
        );
    }
    None
}

/// Publishes the numeric shape of a vertex-only graphics state once per shape.
///
/// The title sends two distinct depth-only PSOs; a live boot must say what the
/// blob actually carries instead of only that it was refused. The line is
/// bounded to one per distinct `(colour count, depth, fragment, object,
/// accepted)` shape and at most eight lines per process, so it can never grow
/// with the frame count. Only host-side enum numbers reach it.
fn note_depth_only_graphics_shape(
    state: &PipelineState,
    stage_count: usize,
    mismatch: Option<&'static str>,
) {
    use std::sync::Mutex;
    use std::sync::OnceLock;
    static SEEN: OnceLock<Mutex<Vec<(u8, bool, bool, bool, bool)>>> = OnceLock::new();
    let key = (
        u8::try_from(state.color_formats.len()).unwrap_or(u8::MAX),
        state.depth_format.is_some(),
        state.fragment_entry.as_deref().is_some_and(|entry| !entry.is_empty()),
        state.object_entry.is_some(),
        mismatch.is_none(),
    );
    let Ok(mut seen) = SEEN.get_or_init(|| Mutex::new(Vec::new())).lock() else {
        return;
    };
    if seen.contains(&key) || seen.len() >= 8 {
        return;
    }
    seen.push(key);
    let depth = state
        .depth_format
        .map_or("none".to_string(), |format| {
            format!("{}#{}", format.name(), format.mtl_pixel_format())
        });
    eprintln!(
        "victory-metal-host: depth-only graphics state stages={stage_count} \
         colors={} depth={depth} fragment={} object={} accepted={} reason={}",
        state.color_formats.len(),
        key.2,
        key.3,
        mismatch.is_none(),
        mismatch.unwrap_or("accepted"),
    );
}

/// Validates a version 3 request before any file is opened or GPU work exists.
fn validate_pipeline_v3(request: &PipelineRequestV3, state: &[u8]) -> Result<(), &'static str> {
    let mut seen = Vec::with_capacity(request.stages.len());
    for stage in &request.stages {
        if !matches!(
            stage.stage,
            PIPELINE_STAGE_VERTEX
                | PIPELINE_STAGE_PIXEL
                | PIPELINE_STAGE_MESH
                | PIPELINE_STAGE_OBJECT
                | PIPELINE_STAGE_COMPUTE
        ) || seen.contains(&stage.stage)
            || !valid_stage_file_name(&stage.file)
        {
            return Err("version 3 pipeline frame failed validation");
        }
        seen.push(stage.stage);
    }

    let index_of = |stage_code: u8| {
        request
            .stages
            .iter()
            .position(|stage| stage.stage == stage_code)
    };
    let stage_count = request.stages.len();
    match request.kind {
        PIPELINE_KIND_COMPUTE => {
            if stage_count != 1 {
                return Err("a compute pipeline needs exactly one stage");
            }
            index_of(PIPELINE_STAGE_COMPUTE).ok_or("a compute pipeline needs a compute stage")?;
            validate_compute_state(state)?;
        }
        PIPELINE_KIND_GRAPHICS => {
            index_of(PIPELINE_STAGE_VERTEX).ok_or("a graphics pipeline needs a vertex stage")?;
            let pixel = index_of(PIPELINE_STAGE_PIXEL);
            if stage_count == 1 && pixel.is_none() {
                // A lone vertex stage is the depth-only graphics pipeline: no
                // pixel stage, no colour attachment, no fragment entry and one
                // depth attachment. Any other shape stays a named refusal.
                if !request
                    .stages
                    .iter()
                    .all(|stage| stage.stage == PIPELINE_STAGE_VERTEX)
                {
                    return Err("a depth-only graphics pipeline carries only a vertex stage");
                }
                let state = PipelineState::decode_for(state, RegistryPipelineStage::Graphics)
                    .map_err(|_| "the graphics pipeline state is not a valid VPS1 blob")?;
                let mismatch = depth_only_graphics_mismatch(&state);
                note_depth_only_graphics_shape(&state, stage_count, mismatch);
                if let Some(reason) = mismatch {
                    return Err(reason);
                }
            } else {
                if stage_count != 2
                    || !request.stages.iter().all(|stage| {
                        matches!(stage.stage, PIPELINE_STAGE_VERTEX | PIPELINE_STAGE_PIXEL)
                    })
                {
                    return Err("a graphics pipeline needs vertex and pixel stages");
                }
                let pixel = pixel.ok_or("a graphics pipeline needs a pixel stage")?;
                let state = PipelineState::decode_for(state, RegistryPipelineStage::Graphics)
                    .map_err(|_| "the graphics pipeline state is not a valid VPS1 blob")?;
                if state.fragment_entry.as_deref() != Some(request.stages[pixel].entry.as_str())
                    || state.object_entry.is_some()
                    || state.color_formats.is_empty()
                    || state.color_formats.len() > 8
                {
                    return Err("the graphics pipeline state does not match the pixel stage");
                }
            }
        }
        PIPELINE_KIND_MESH => {
            if !(1..=3).contains(&stage_count)
                || !request.stages.iter().all(|stage| {
                    matches!(
                        stage.stage,
                        PIPELINE_STAGE_MESH | PIPELINE_STAGE_PIXEL | PIPELINE_STAGE_OBJECT
                    )
                })
            {
                return Err("a mesh pipeline needs a mesh stage, optionally pixel and object");
            }
            index_of(PIPELINE_STAGE_MESH).ok_or("a mesh pipeline needs a mesh stage")?;
            let pixel = index_of(PIPELINE_STAGE_PIXEL);
            let object = index_of(PIPELINE_STAGE_OBJECT);
            let state = PipelineState::decode_for(state, RegistryPipelineStage::Mesh)
                .map_err(|_| "the mesh pipeline state is not a valid VPS1 blob")?;
            if state.fragment_entry.as_deref() != pixel.map(|i| request.stages[i].entry.as_str())
                || (pixel.is_none() && (!state.color_formats.is_empty() || state.depth_format.is_none()))
            {
                return Err("the mesh pipeline state does not match the pixel stage");
            }
            match (object, state.object_entry.as_deref()) {
                (None, None) | (Some(_), Some(_)) => {}
                _ => return Err("the mesh pipeline state and object stage disagree"),
            }
            if state
                .mesh_threadgroup
                .iter()
                .chain(state.object_threadgroup.iter())
                .any(|dimension| *dimension == 0)
            {
                return Err("the mesh pipeline threadgroup has a zero dimension");
            }
        }
        _ => return Err("unknown pipeline kind"),
    }
    Ok(())
}

/// Validates a version 2 request against its kind, stage set, [`PipelineState`]
/// and [`PipelineAbi`], returning the decoded ABI.
///
/// Every failure is an explicit rejection before the executor is called; no
/// partial pipeline is ever created.
fn validate_pipeline_v2(request: &PipelineRequestV2) -> Result<PipelineAbi, ()> {
    let mut previous_ticket = 0u64;
    let mut seen = Vec::with_capacity(request.stages.len());
    for stage in &request.stages {
        if stage.ticket == 0 || stage.ticket <= previous_ticket {
            return Err(());
        }
        if !matches!(
            stage.stage,
            PIPELINE_STAGE_VERTEX
                | PIPELINE_STAGE_PIXEL
                | PIPELINE_STAGE_MESH
                | PIPELINE_STAGE_OBJECT
                | PIPELINE_STAGE_COMPUTE
        ) || seen.contains(&stage.stage)
        {
            return Err(());
        }
        previous_ticket = stage.ticket;
        seen.push(stage.stage);
    }

    let index_of = |stage_code: u8| {
        request
            .stages
            .iter()
            .position(|stage| stage.stage == stage_code)
    };

    let stage_count = request.stages.len();
    match request.kind {
        PIPELINE_KIND_COMPUTE => {
            if stage_count != 1 {
                return Err(());
            }
            index_of(PIPELINE_STAGE_COMPUTE).ok_or(())?;
            // The version 2 frame has no reason field, so a malformed record is
            // still a named class on the host side, but a compute state with
            // no `VCTG` metadata is accepted exactly like the v3 frame.
            validate_compute_state(&request.state).map_err(|_| ())?;
        }
        PIPELINE_KIND_GRAPHICS => {
            index_of(PIPELINE_STAGE_VERTEX).ok_or(())?;
            let pixel = index_of(PIPELINE_STAGE_PIXEL);
            if stage_count == 1 && pixel.is_none() {
                if !request
                    .stages
                    .iter()
                    .all(|stage| stage.stage == PIPELINE_STAGE_VERTEX)
                {
                    return Err(());
                }
                let state =
                    PipelineState::decode_for(&request.state, RegistryPipelineStage::Graphics)
                        .map_err(|_| ())?;
                let mismatch = depth_only_graphics_mismatch(&state);
                note_depth_only_graphics_shape(&state, stage_count, mismatch);
                if mismatch.is_some() {
                    return Err(());
                }
            } else {
                if stage_count != 2
                    || !request.stages.iter().all(|stage| {
                        matches!(stage.stage, PIPELINE_STAGE_VERTEX | PIPELINE_STAGE_PIXEL)
                    })
                {
                    return Err(());
                }
                let pixel = pixel.ok_or(())?;
                let state =
                    PipelineState::decode_for(&request.state, RegistryPipelineStage::Graphics)
                        .map_err(|_| ())?;
                if state.fragment_entry.as_deref() != Some(request.stages[pixel].entry.as_str())
                    || state.object_entry.is_some()
                    || state.color_formats.is_empty()
                    || state.color_formats.len() > 8
                {
                    return Err(());
                }
            }
        }
        PIPELINE_KIND_MESH => {
            if !(1..=3).contains(&stage_count)
                || !request.stages.iter().all(|stage| {
                    matches!(
                        stage.stage,
                        PIPELINE_STAGE_MESH | PIPELINE_STAGE_PIXEL | PIPELINE_STAGE_OBJECT
                    )
                })
            {
                return Err(());
            }
            index_of(PIPELINE_STAGE_MESH).ok_or(())?;
            let pixel = index_of(PIPELINE_STAGE_PIXEL);
            let object = index_of(PIPELINE_STAGE_OBJECT);
            let state = PipelineState::decode_for(&request.state, RegistryPipelineStage::Mesh)
                .map_err(|_| ())?;
            if state.fragment_entry.as_deref() != pixel.map(|i| request.stages[i].entry.as_str())
                || (pixel.is_none() && (!state.color_formats.is_empty() || state.depth_format.is_none()))
            {
                return Err(());
            }
            match (object, state.object_entry.as_deref()) {
                (None, None) | (Some(_), Some(_)) => {}
                _ => return Err(()),
            }
            if state
                .mesh_threadgroup
                .iter()
                .chain(state.object_threadgroup.iter())
                .any(|dimension| *dimension == 0)
            {
                return Err(());
            }
        }
        _ => return Err(()),
    }

    let abi = decode_pipeline_abi(&request.abi, request).ok_or(())?;
    if !abi.is_empty() && request.root_signature.is_empty() {
        return Err(());
    }
    Ok(abi)
}

/// Decodes the `VAB1` per-stage ABI container into a [`PipelineAbi`].
///
/// Layout: `magic[4]`, `version u8 = 1`, `count u8`, then per entry
/// `stage u8`, `json_len u32`, converter reflection JSON. An empty blob means
/// "no automatic root binding" and decodes to the default ABI. Every stage
/// must be one the frame already carries; a layout for a stage the frame does
/// not name is a mismatch, not a partial ABI.
fn decode_pipeline_abi(bytes: &[u8], request: &PipelineRequestV2) -> Option<PipelineAbi> {
    if bytes.is_empty() {
        return Some(PipelineAbi::default());
    }
    if bytes.len() < 6 || bytes[..4] != PIPELINE_ABI_MAGIC || bytes[4] != 1 {
        return None;
    }
    let count = usize::from(bytes[5]);
    if count == 0 || count > PIPELINE_V2_MAX_STAGES {
        return None;
    }
    let mut offset = 6usize;
    let mut abi = PipelineAbi::default();
    let mut seen = Vec::with_capacity(count);
    for _ in 0..count {
        let stage = *bytes.get(offset)?;
        offset = offset.checked_add(1)?;
        let len = usize::try_from(read_u32_checked(bytes, offset)?).ok()?;
        offset = offset.checked_add(4)?;
        let end = offset.checked_add(len)?;
        let json = std::str::from_utf8(bytes.get(offset..end)?).ok()?;
        offset = end;
        if !request.stages.iter().any(|entry| entry.stage == stage) || seen.contains(&stage) {
            return None;
        }
        let layout = RootSignatureLayout::from_converter_reflection_json(json).ok()?;
        let frame_entry = request
            .stages
            .iter()
            .find(|entry| entry.stage == stage)?
            .entry
            .as_str();
        if !layout.entry_point().is_empty() && layout.entry_point() != frame_entry {
            return None;
        }
        match stage {
            PIPELINE_STAGE_VERTEX if request.kind == PIPELINE_KIND_GRAPHICS => {
                abi.vertex = Some(layout)
            }
            PIPELINE_STAGE_PIXEL if request.kind != PIPELINE_KIND_COMPUTE => {
                abi.fragment = Some(layout)
            }
            PIPELINE_STAGE_MESH if request.kind == PIPELINE_KIND_MESH => abi.mesh = Some(layout),
            PIPELINE_STAGE_OBJECT if request.kind == PIPELINE_KIND_MESH => {
                abi.object = Some(layout)
            }
            PIPELINE_STAGE_COMPUTE if request.kind == PIPELINE_KIND_COMPUTE => {
                abi.compute = Some(layout)
            }
            _ => return None,
        }
        seen.push(stage);
    }
    if offset != bytes.len() {
        return None;
    }
    Some(abi)
}

fn read_u16_checked(payload: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let bytes = payload.get(offset..end)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32_checked(payload: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let bytes = payload.get(offset..end)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_u64_checked(payload: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let bytes = payload.get(offset..end)?;
    let mut value = [0u8; 8];
    value.copy_from_slice(bytes);
    Some(u64::from_le_bytes(value))
}

/// One validated kind 8 texture registration.
struct TextureRequest {
    id: u64,
    generation: u32,
    desc: TextureDesc,
    /// The guest sent the extended payload and can decode a refusal reason.
    wants_reason: bool,
}

/// Decodes a kind 8 payload into a validated [`TextureDesc`].
///
/// The length is exact, every enum code is range-checked and zero extents,
/// zero mip/layer counts and unsupported sample counts are refused before the
/// executor is called.
fn decode_texture_request(payload: &[u8]) -> Option<TextureRequest> {
    let wants_reason = match payload.len() {
        TEXTURE_REG_PAYLOAD_LEN => false,
        TEXTURE_REG_PAYLOAD_LEN_V2 => {
            payload[TEXTURE_REG_PAYLOAD_LEN] & TEXTURE_REG_WANT_REASON != 0
        }
        _ => return None,
    };
    let id = read_u64(payload, 0);
    let generation = read_u32(payload, 8);
    let dimension = texture_dimension_from_code(payload[12])?;
    let format = texture_format_from_code(payload[13])?;
    let usage = texture_usage_for_format(payload[14], format, payload[12])?;
    let sample_count = u32::from(payload[15]);
    let width = read_u32(payload, 16);
    let height = read_u32(payload, 20);
    let depth = read_u32(payload, 24);
    let mip_levels = u32::from(read_u16(payload, 28));
    let array_layers = u32::from(read_u16(payload, 30));
    if width == 0 || height == 0 || depth == 0 {
        return None;
    }
    if mip_levels == 0 || array_layers == 0 {
        return None;
    }
    if !matches!(sample_count, 1 | 2 | 4 | 8) {
        return None;
    }
    Some(TextureRequest {
        id,
        generation,
        desc: TextureDesc {
            width,
            height,
            depth,
            mip_levels,
            sample_count,
            array_layers,
            dimension,
            format,
            usage,
            label: None,
        },
        wants_reason,
    })
}

/// What a kind 8 refusal tells the guest.
struct TextureRegistrationReply {
    status: u8,
    wants_reason: bool,
    reason: Option<String>,
}

/// The received descriptor shape a kind 8 refusal logs. Codes are the wire
/// codes on the request, so a refusal names exactly what arrived.
struct TextureRefusalShape {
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
}

impl TextureRefusalShape {
    fn from_desc(id: u64, generation: u32, desc: &TextureDesc) -> Self {
        Self {
            id,
            generation,
            // Reverse the decoded registry enums just for the log line.
            dimension: texture_dimension_code(desc.dimension),
            format: desc.format.wire_code(),
            usage: texture_usage_code(desc.usage),
            sample_count: u8::try_from(desc.sample_count).unwrap_or(u8::MAX),
            width: desc.width,
            height: desc.height,
            depth: desc.depth,
            mip_levels: u16::try_from(desc.mip_levels).unwrap_or(u16::MAX),
            array_layers: u16::try_from(desc.array_layers).unwrap_or(u16::MAX),
        }
    }
}

fn texture_dimension_code(dimension: TextureDimension) -> u8 {
    match dimension {
        TextureDimension::D1 => 0,
        TextureDimension::D2 => 1,
        TextureDimension::D2Array => 2,
        TextureDimension::Cube => 3,
        TextureDimension::CubeArray => 4,
        TextureDimension::D3 => 5,
    }
}

fn texture_usage_code(usage: TextureUsage) -> u8 {
    if usage.depth_stencil {
        2
    } else if usage.shader_write && !usage.render_target {
        3
    } else if usage.render_target {
        1
    } else {
        0
    }
}

/// One decoded kind 10 sampler registration.
struct SamplerRequest {
    id: u64,
    desc: SamplerDesc,
}

fn decode_sampler_request(payload: &[u8]) -> Option<SamplerRequest> {
    if payload.len() != SAMPLER_REG_PAYLOAD_LEN {
        return None;
    }
    let id = read_u64(payload, 0);
    if id == 0 {
        return None;
    }
    let min_filter = read_u32(payload, 8);
    let mag_filter = read_u32(payload, 12);
    let s_address_mode = read_u32(payload, 16);
    let t_address_mode = read_u32(payload, 20);
    let r_address_mode = read_u32(payload, 24);
    // The host sampler shape is `MTLSamplerMinMagFilter` (0/1) and
    // `MTLSamplerAddressMode` (0..=4). Anything else is refused before the
    // device sees a descriptor.
    if min_filter > 1 || mag_filter > 1 {
        return None;
    }
    if [s_address_mode, t_address_mode, r_address_mode]
        .into_iter()
        .any(|mode| mode > 4)
    {
        return None;
    }
    Some(SamplerRequest {
        id,
        desc: SamplerDesc {
            min_filter: min_filter as usize,
            mag_filter: mag_filter as usize,
            s_address_mode: s_address_mode as usize,
            t_address_mode: t_address_mode as usize,
            r_address_mode: r_address_mode as usize,
        },
    })
}

/// Maps a kind 8 dimension code to a registry dimension.
fn texture_dimension_from_code(code: u8) -> Option<TextureDimension> {
    Some(match code {
        0 => TextureDimension::D1,
        1 => TextureDimension::D2,
        2 => TextureDimension::D2Array,
        3 => TextureDimension::Cube,
        4 => TextureDimension::CubeArray,
        5 => TextureDimension::D3,
        _ => return None,
    })
}

/// Maps a kind 8 format code to a registry format.
///
/// The codes are a stable, documented subset of the registry formats; a code
/// outside this table is an explicit "unsupported format" rejection. This
/// kind-8 numbering is separate from [`TextureFormat::code`] (the `VPS1`/`VPS2`
/// pipeline-state numbering), where `R32Uint`/`R32Sint` are codes 18 and 19;
/// the two spaces never decode each other's bytes.
fn texture_format_from_code(code: u8) -> Option<TextureFormat> {
    // ADR-033: the canonical table owns the kind 8 code space. Codes 0-11 keep
    // their historical meaning (RGBA8, BGRA8, RGBA8 sRGB, R32F, R16F,
    // R11G11B10F, RGB10A2, D32F, D32S8, RGBA16F, R32Uint, R32Sint); every
    // later code is the canonical table's `wire` value, so a guest format the
    // table maps is accepted here without a second partial match.
    TextureFormat::from_wire_code(code)
}

/// Maps a kind 8 usage code to a registry usage set.
fn texture_usage_from_code(code: u8) -> Option<TextureUsage> {
    Some(match code {
        0 => TextureUsage::sampled(),
        1 => TextureUsage::color_attachment(),
        2 => TextureUsage::depth_attachment(),
        3 => TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        },
        _ => return None,
    })
}

/// The usage a kind 8 usage code names, widened for the integer R32 formats.
///
/// R32_UINT and R32_SINT are storage (UAV) targets as well as colour
/// attachments. The guest names a UAV target (resource flag 0x4) with usage 1
/// (colour attachment), so the host adds the shader-write bit those formats
/// need for a compute write and keeps the render-target bit for an RTV. A
/// sampled or depth use is left exactly as sent.
fn texture_usage_for_format(
    code: u8,
    format: TextureFormat,
    dimension: u8,
) -> Option<TextureUsage> {
    let usage = texture_usage_from_code(code)?;
    if (!usage.render_target && !usage.shader_write) || format.is_depth_stencil() {
        return Some(usage);
    }
    // A 3D texture is never a colour or depth attachment here (Metal cannot
    // bound one), so an integer storage volume keeps its shader-write bits
    // without falsely claiming render-target use.
    if dimension == 5 {
        return Some(TextureUsage {
            shader_read: true,
            shader_write: usage.shader_write,
            render_target: false,
            depth_stencil: false,
        });
    }
    // ADR-033: an integer storage target (R8/R16/R32 UINT or SINT, including the
    // title's 640x360 R8_UINT pass) is readable, writable and attachable. The
    // historical R32-only widening could not express any other integer format.
    let name = format.name();
    if !name.contains("UINT") && !name.contains("SINT") {
        return Some(usage);
    }
    Some(TextureUsage {
        shader_read: true,
        shader_write: true,
        render_target: true,
        depth_stencil: false,
    })
}

fn reject_ack(stream: &mut TcpStream) {
    let _ = write_frame(stream, KIND_ACK, &[1]);
}

/// Reads one envelope plus payload. A clean EOF before the header returns
/// `None`; a partial header or payload is an I/O error.
fn read_frame(stream: &mut TcpStream) -> Result<Option<(u8, Vec<u8>)>, HostError> {
    let Some(header) = read_header(stream)? else {
        return Ok(None);
    };
    read_payload(stream, header).map(Some)
}

/// The largest payload the transport accepts for one frame kind.
fn payload_limit(kind: u8) -> u32 {
    match kind {
        KIND_SUBMISSION_V3 | KIND_SUBMISSION_ASYNC => MAX_PAYLOAD_LEN_V3,
        // A translation carries a whole console container in and its translated
        // module out, which the 64 KiB render-frame bound cannot hold.
        KIND_SHADER_TRANSLATE | KIND_SHADER_TRANSLATE_REPLY => {
            MAX_SHADER_TRANSLATE_LEN as u32
        }
        _ => MAX_PAYLOAD_LEN,
    }
}

pub(crate) fn read_payload(stream: &mut TcpStream, header: [u8; ENVELOPE_LEN]) -> Result<(u8, Vec<u8>), HostError> {
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]);
    let limit = payload_limit(header[0]);
    if len > limit {
        return Err(HostError::Protocol(
            "frame payload exceeds the maximum for its kind",
        ));
    }
    let mut payload = vec![0u8; len as usize];
    stream.read_exact(&mut payload)?;
    Ok((header[0], payload))
}

pub(crate) fn read_header(stream: &mut TcpStream) -> Result<Option<[u8; ENVELOPE_LEN]>, HostError> {
    let mut header = [0u8; ENVELOPE_LEN];
    let mut filled = 0usize;
    while filled < ENVELOPE_LEN {
        match stream.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => {
                return Err(HostError::Protocol(
                    "connection closed in the middle of an envelope",
                ));
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(Some(header))
}

/// Writes one exact envelope and payload, then flushes.
pub(crate) fn write_frame(stream: &mut impl Write, kind: u8, payload: &[u8]) -> Result<(), HostError> {
    let len = u32::try_from(payload.len())
        .map_err(|_| HostError::Protocol("frame payload does not fit u32"))?;
    if len > payload_limit(kind) {
        return Err(HostError::Protocol(
            "frame payload exceeds the maximum for its kind",
        ));
    }
    let mut header = [0u8; ENVELOPE_LEN];
    header[0] = kind;
    header[1..].copy_from_slice(&len.to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(payload)?;
    stream.flush()?;
    Ok(())
}

/// Serves kind 12 frames on an authenticated stream: `first` (the frame that
/// opened the connection, if the caller already read one), then every frame
/// until the peer closes or `keep_running` answers false.
///
/// Each request is translated on this thread by
/// [`crate::shader_translate::handle_request`], so the concurrency of the
/// service is the number of connections the guest opens — the render session
/// and its submissions are on their own connection, and a translation never
/// queues behind them. Returns how many translations were answered.
pub fn serve_translate_frames(
    stream: &mut TcpStream,
    first: Option<&[u8]>,
    io_timeout: Duration,
    mut keep_running: impl FnMut() -> bool,
) -> Result<u64, HostError> {
    let mut answered = 0u64;
    stream.set_read_timeout(Some(io_timeout))?;
    if let Some(payload) = first {
        answered += answer_translation(stream, payload)?;
    }
    while keep_running() {
        // A translation connection is idle whenever the guest has nothing to
        // translate: a loading screen, a long PSO compile, a marshal between
        // worlds. The read timeout bounds one blocked read, it does not say
        // the session is over, so an idle gap must not close the connection.
        // Before this, a gap longer than `io_timeout` ended every session and
        // the guest's next translation saw a reset connection; three in a row
        // tripped its breaker and the offload stopped for the whole run
        // (Cycle 61: 3,249 of 5,292 translations of one cold boot).
        let header = match read_header(stream) {
            Ok(Some(header)) => header,
            Ok(None) => break,
            Err(HostError::Io(error)) if is_idle_read(&error) => {
                if !keep_running() {
                    break;
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        let (kind, payload) = read_payload(stream, header)?;
        if kind != KIND_SHADER_TRANSLATE {
            return Err(HostError::Protocol(
                "a shader-translation session carries only its own frame kind",
            ));
        }
        answered += answer_translation(stream, &payload)?;
    }
    Ok(answered)
}

/// Whether a read error only means "nothing arrived in this window".
///
/// A socket with a read timeout reports these for a read that timed out or
/// would block. `read_header` reads the envelope from its first byte, so an
/// idle window there has consumed nothing and the session can simply wait
/// again. Inside a payload the frame is already partially consumed, so a
/// timeout stays fatal: the connection cannot be resynchronised.
fn is_idle_read(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

fn answer_translation(stream: &mut TcpStream, payload: &[u8]) -> Result<u64, HostError> {
    let started = std::time::Instant::now();
    let reply = crate::shader_translate::handle_request(payload);
    write_frame(stream, KIND_SHADER_TRANSLATE_REPLY, &reply)?;
    tracing::debug!(
        ms = started.elapsed().as_millis() as u64,
        reply = reply.len(),
        "shader translated offload=host"
    );
    Ok(1)
}

/// Serves one whole shader-translation session on `stream`: the authentication
/// frame, then kind 12 frames (see [`serve_translate_frames`]).
///
/// The frame envelope and the loop are this module's, so a dedicated
/// translation connection speaks exactly what a render session speaks and the
/// guest needs no second transport. No device, window or session allocation is
/// touched: a translation connection costs one thread.
pub fn serve_shader_session(stream: TcpStream, secret: &HostSecret) -> Result<u64, HostError> {
    let mut stream = stream;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(DEFAULT_IO_TIMEOUT))?;
    stream.set_write_timeout(Some(DEFAULT_IO_TIMEOUT))?;
    let Some(header) = read_header(&mut stream)? else {
        return Err(HostError::Protocol(
            "connection closed before authentication",
        ));
    };
    let (kind, payload) = read_payload(&mut stream, header)?;
    if kind != KIND_AUTH || payload.len() != SECRET_LEN || !secret.matches(&payload) {
        let _ = write_frame(&mut stream, KIND_ACK, &[1]);
        return Err(HostError::Unauthenticated);
    }
    write_frame(&mut stream, KIND_ACK, &[0])?;
    serve_translate_frames(&mut stream, None, DEFAULT_IO_TIMEOUT, || true)
}

/// Guest-side fire-and-forget transport for the loopback host session.
///
/// This is the concrete [`GuestTransport`] implementation for the native
/// renderer boundary: it speaks the documented local wire protocol, publishes
/// the submitted fence locally, and reads GPU completion from the shared page
/// with a single atomic load. It references no Wine or D3D12 symbol.
///
/// The host still performs the GPU work synchronously inside its session
/// thread; only this caller is non-blocking. See the module note on the
/// remaining limitation.
///
/// One transport owns the session's sequence space: every frame it sends is a
/// kind 7 submission whose sequence becomes the fence value, and mixing kind 5
/// frames on the same session is not supported.
pub struct LoopbackAsyncTransport {
    stream: TcpStream,
    page: FencePageMapping,
    waker: Box<dyn Wake>,
}

impl LoopbackAsyncTransport {
    /// Connects, authenticates, and registers `page` as the session fence page.
    ///
    /// `page` must be a mapping of `<share dir>/gpu-fence.v1.page`. The
    /// handshake consumes exactly the authentication and registration
    /// acknowledgements; after it returns, the host sends no frame this
    /// transport has to read.
    pub fn connect(
        addr: SocketAddr,
        secret: [u8; SECRET_LEN],
        page: FencePageMapping,
        waker: Box<dyn Wake>,
    ) -> Result<Self, HostError> {
        let mut stream = TcpStream::connect(addr)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(DEFAULT_IO_TIMEOUT))?;
        stream.set_write_timeout(Some(DEFAULT_IO_TIMEOUT))?;

        write_frame(&mut stream, KIND_AUTH, &secret)?;
        match read_frame(&mut stream)? {
            Some((KIND_ACK, payload)) if payload == [0] => {}
            Some(_) => return Err(HostError::Unauthenticated),
            None => return Err(HostError::Protocol("host closed before authenticating")),
        }

        let mut registration = [0u8; FENCE_PAGE_REGISTER_PAYLOAD_LEN];
        registration.copy_from_slice(&(crate::fence_page::FENCE_PAGE_LEN as u64).to_le_bytes());
        write_frame(&mut stream, KIND_FENCE_PAGE, &registration)?;
        match read_frame(&mut stream)? {
            Some((KIND_ACK, payload)) if payload == [0] => {}
            Some(_) => {
                return Err(HostError::Protocol(
                    "host rejected the shared fence page registration",
                ));
            }
            None => {
                return Err(HostError::Protocol(
                    "host closed before registering the fence page",
                ));
            }
        }

        Ok(Self {
            stream,
            page,
            waker,
        })
    }

    /// The TCP stream this transport owns, for diagnostics and tests.
    ///
    /// No reply frame corresponds to an asynchronous submission, so reading
    /// from this stream must not be used to learn about completion.
    pub fn stream(&self) -> &TcpStream {
        &self.stream
    }
}

impl GuestTransport for LoopbackAsyncTransport {
    fn submit_async(&self, frame: &[u8]) -> Result<u64, MetalError> {
        let submission = decode_submission_v3(frame).map_err(|_| {
            MetalError::InvalidArg("asynchronous submission is not a valid version 3 frame")
        })?;
        let sequence = submission.sequence;
        if sequence == 0 {
            return Err(MetalError::InvalidArg(
                "asynchronous submission sequence must be nonzero",
            ));
        }
        if frame.len() > MAX_SUBMISSION_V3_LEN {
            return Err(MetalError::InvalidArg(
                "asynchronous submission exceeds the version 3 frame limit",
            ));
        }
        if u64::from(sequence) <= self.page.page().submitted() {
            // Reject locally: the host would treat this as a sequencing
            // violation and close the session.
            return Err(MetalError::InvalidArg(
                "asynchronous submission sequence must increase",
            ));
        }
        let declared = u32::try_from(frame.len()).map_err(|_| {
            MetalError::InvalidArg("asynchronous submission length does not fit u32")
        })?;

        let mut envelope = Vec::with_capacity(V3_REQUEST_HEADER_LEN + frame.len());
        envelope.extend_from_slice(&V3_REQUEST_MAGIC);
        envelope.extend_from_slice(&PROTOCOL_VERSION_V3.to_le_bytes());
        envelope.extend_from_slice(&sequence.to_le_bytes());
        envelope.extend_from_slice(&0u16.to_le_bytes());
        envelope.extend_from_slice(&declared.to_le_bytes());
        envelope.extend_from_slice(frame);

        let mut writer = &self.stream;
        write_frame(&mut writer, KIND_SUBMISSION_ASYNC, &envelope).map_err(|error| {
            MetalError::InternalError(format!("asynchronous submission write failed: {error}"))
        })?;

        let submitted = self.page.page().publish_submitted(u64::from(sequence));
        self.waker.wake_best_effort();
        Ok(submitted)
    }

    fn completed_fence(&self) -> u64 {
        // One `Ordering::Acquire` load; no syscall and no IPC round-trip.
        self.page.page().completed()
    }

    fn fence_page(&self) -> &FencePage {
        self.page.page()
    }

    fn wake(&self) {
        self.waker.wake_best_effort();
    }
}

#[cfg(test)]
mod tests {
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, MutexGuard};
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::wire::{BufferBinding, Command, Dispatch1d, Submission};

    const SECRET: [u8; SECRET_LEN] = [0x5a; SECRET_LEN];
    const ALLOCATION_ID: u64 = 1;
    const BYTES: usize = 65_536;
    const PIPELINE_ID: u64 = 7;

    /// A complete depth/stencil state, the evidence a live depth-only PSO
    /// always carries.
    fn depth_stencil_state() -> crate::wire_v3::DepthStencilState {
        use crate::wire_v3::{
            CompareFunction, DepthStencilState, StencilFaceState, StencilOperation,
        };
        let face = StencilFaceState {
            fail: StencilOperation::Keep,
            depth_fail: StencilOperation::Keep,
            pass: StencilOperation::Keep,
            func: CompareFunction::Always,
            read_mask: 0xff,
            write_mask: 0xff,
        };
        DepthStencilState {
            depth_enable: true,
            depth_write: true,
            depth_func: CompareFunction::Less,
            stencil_enable: false,
            front: face,
            back: face,
        }
    }

    /// One transport envelope on a test peer.
    fn send(stream: &mut TcpStream, kind: u8, payload: &[u8]) {
        use std::io::Write as _;
        let mut frame = vec![kind];
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        stream.write_all(&frame).expect("a complete frame");
        stream.flush().expect("flushed");
    }

    /// One transport envelope from a test peer, through the host's own reader.
    fn receive(stream: &mut TcpStream) -> (u8, Vec<u8>) {
        let header = read_header(stream).expect("an envelope").expect("a frame");
        read_payload(stream, header).expect("a payload")
    }

    /// Cycle 61: a translation session answers kind 12 frames on one
    /// authenticated connection and stays open across refusals, so a container
    /// that does not translate does not cost the guest its connection.
    #[test]
    fn a_translation_session_answers_its_own_kind_and_keeps_the_session() {
        let secret = HostSecret::new([7u8; SECRET_LEN]);
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept");
            serve_shader_session(stream, &secret)
        });
        let mut stream = TcpStream::connect(address).expect("connect");
        send(&mut stream, KIND_AUTH, &[7u8; SECRET_LEN]);
        assert_eq!(receive(&mut stream), (KIND_ACK, vec![0]));

        let options = victory_shader::emit::Options::default();
        let request = crate::shader_translate::encode_standalone_request(
            b"not a console container",
            &options,
        )
        .expect("encodes");
        for _ in 0..2 {
            send(&mut stream, KIND_SHADER_TRANSLATE, &request);
            let (kind, reply) = receive(&mut stream);
            assert_eq!(kind, KIND_SHADER_TRANSLATE_REPLY);
            assert!(matches!(
                crate::shader_translate::decode_reply(&reply),
                Ok(crate::shader_translate::Reply::Refused(_))
            ));
        }
        drop(stream);
        assert_eq!(server.join().expect("the session thread").expect("served"), 2);
    }

    /// An idle translation connection is not a closed one: a gap longer than
    /// the read timeout leaves the session alive and the next request answered
    /// on the same connection.
    ///
    /// This is the Cycle 61 cold boot's failure mode: 3,249 of 5,292
    /// translations ran in the guest after three reset connections, because
    /// the host ended a session whose guest had simply stopped asking while it
    /// compiled pipelines.
    #[test]
    fn a_translation_session_survives_an_idle_gap_longer_than_its_timeout() {
        let options = victory_shader::emit::Options::default();
        let request = crate::shader_translate::encode_standalone_request(
            b"not a console container",
            &options,
        )
        .expect("encodes");
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        let idle = Duration::from_millis(40);
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut keep_running = || true;
            serve_translate_frames(&mut stream, None, idle, &mut keep_running)
        });
        let mut stream = TcpStream::connect(address).expect("connect");
        for round in 0..3 {
            // Three idle windows of four timeouts each before every request.
            thread::sleep(idle * 4);
            send(&mut stream, KIND_SHADER_TRANSLATE, &request);
            let (kind, reply) = receive(&mut stream);
            assert_eq!(kind, KIND_SHADER_TRANSLATE_REPLY, "round {round}");
            assert!(matches!(
                crate::shader_translate::decode_reply(&reply),
                Ok(crate::shader_translate::Reply::Refused(_))
            ));
        }
        drop(stream);
        assert_eq!(
            server.join().expect("the session thread").expect("served"),
            3,
            "every request after an idle gap was answered on one connection"
        );
    }

    /// The secret is still the only way in: a translation connection with the
    /// wrong secret is refused before any frame is translated.
    #[test]
    fn a_translation_session_without_the_secret_is_refused() {
        let secret = HostSecret::new([7u8; SECRET_LEN]);
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept");
            serve_shader_session(stream, &secret)
        });
        let mut stream = TcpStream::connect(address).expect("connect");
        send(&mut stream, KIND_AUTH, &[9u8; SECRET_LEN]);
        assert_eq!(receive(&mut stream), (KIND_ACK, vec![1]));
        assert!(server.join().expect("the session thread").is_err());
    }

    /// The production wiring: a kind 12 frame on an ordinary authenticated
    /// session is served by the same loop and counted in the session summary,
    /// and the connection then carries only translations.
    #[test]
    fn a_session_serves_a_kind_12_translation_and_reports_it() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        let request = crate::shader_translate::encode_standalone_request(
            b"not a console container",
            &victory_shader::emit::Options::default(),
        )
        .expect("encodes");
        write_frame(&mut client, KIND_SHADER_TRANSLATE, &request).expect("send translation");
        let (kind, reply) = read_frame(&mut client)
            .expect("read translation reply")
            .expect("translation reply frame");
        assert_eq!(kind, KIND_SHADER_TRANSLATE_REPLY);
        assert!(matches!(
            crate::shader_translate::decode_reply(&reply),
            Ok(crate::shader_translate::Reply::Refused(_))
        ));
        drop(client);
        let (result, _host) = server.handle.join().expect("the session thread");
        assert_eq!(result.expect("a clean session").shader_translations, 1);
    }

    /// A translation session is not a submission channel: any other kind closes
    /// it rather than being decoded out of place.
    #[test]
    fn a_foreign_kind_closes_a_translation_session() {
        let secret = HostSecret::new([7u8; SECRET_LEN]);
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept");
            serve_shader_session(stream, &secret)
        });
        let mut stream = TcpStream::connect(address).expect("connect");
        send(&mut stream, KIND_AUTH, &[7u8; SECRET_LEN]);
        assert_eq!(receive(&mut stream), (KIND_ACK, vec![0]));
        send(&mut stream, KIND_REGISTER, &[0u8; REGISTER_PAYLOAD_LEN]);
        drop(stream);
        assert!(matches!(
            server.join().expect("the session thread"),
            Err(HostError::Protocol(_))
        ));
    }

    #[test]
    fn a_guest_vertex_layout_is_found_only_at_the_trailing_section() {
        use crate::macos::vertex_layout::{
            VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC,
            VERTEX_LAYOUT_VERSION_1, VertexAttribute, VertexFormat,
        };
        let float3 = VertexFormat::with_components(VertexFormat::FLOAT, 3).unwrap();
        let layout = VertexLayout::from_attributes(vec![VertexAttribute {
            index: 11,
            format: float3,
            offset: 0,
            buffer_index: 0,
            stride: 12,
        }])
        .unwrap();
        let prefix = b"VPS1\x00\x01\x07\x00\x00\x00\x00\x00\x00".to_vec();

        let mut state = prefix.clone();
        layout.append_to(&mut state);
        let layout_end = state.len();
        assert_eq!(
            trailing_vertex_layout_offset(&state),
            Some((prefix.len(), layout_end))
        );
        // No chunk at all.
        assert_eq!(trailing_vertex_layout_offset(&prefix), None);

        // A version 1 chunk is still recognised at the same position.
        let mut v1 = prefix.clone();
        v1.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
        v1.push(VERTEX_LAYOUT_VERSION_1);
        v1.push(1);
        v1.push(11);
        v1.push(float3.code());
        v1.extend_from_slice(&0u32.to_le_bytes());
        v1.push(0);
        v1.extend_from_slice(&12u32.to_le_bytes());
        assert_eq!(
            v1.len(),
            prefix.len() + VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN
        );
        assert_eq!(trailing_vertex_layout_offset(&v1), Some((prefix.len(), v1.len())));

        // A version 3 chunk (dynamic slot strides) is recognised at the same
        // position: the slot table has version 2's shape and a zero stride
        // means "the draw's binding decides".
        use crate::macos::vertex_layout::{
            VERTEX_LAYOUT_V2_TRAILER_LEN, VERTEX_LAYOUT_VERSION_3, VERTEX_SLOT_LEN,
        };
        let mut v3 = prefix.clone();
        v3.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
        v3.push(VERTEX_LAYOUT_VERSION_3);
        v3.push(1);
        v3.push(11);
        v3.push(float3.code());
        v3.extend_from_slice(&0u32.to_le_bytes());
        v3.push(0);
        v3.extend_from_slice(&0u32.to_le_bytes());
        v3.push(1);
        v3.push(0);
        v3.extend_from_slice(&0u32.to_le_bytes());
        v3.push(0);
        v3.extend_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            v3.len(),
            prefix.len()
                + VERTEX_LAYOUT_HEADER_LEN
                + VERTEX_ATTRIBUTE_LEN
                + VERTEX_LAYOUT_V2_TRAILER_LEN
                + VERTEX_SLOT_LEN
        );
        assert_eq!(trailing_vertex_layout_offset(&v3), Some((prefix.len(), v3.len())));

        // A stray magic whose header does not span to the end is not a chunk.
        let mut stray = prefix;
        stray.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
        stray.extend_from_slice(&[2, 3, 0, 0]);
        assert_eq!(trailing_vertex_layout_offset(&stray), None);
    }

    /// Cycle 29: a trailing `VMPP` provenance chunk does not hide the vertex
    /// descriptor that precedes it, so the host never replaces the guest's
    /// layout with the signature-derived one.
    #[test]
    fn a_provenance_tail_does_not_hide_the_vertex_layout() {
        use crate::macos::registry::{PositionChannelSource, PositionProvenance};
        use crate::macos::vertex_layout::{
            VERTEX_LAYOUT_HEADER_LEN, VertexAttribute, VertexFormat,
        };

        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        let layout = VertexLayout::from_attributes(vec![VertexAttribute {
            index: 11,
            format: float2,
            offset: 0,
            buffer_index: 0,
            stride: 8,
        }])
        .unwrap();
        let prefix = b"VPS2\x00\x01\x07\x00\x00\x00\x00\x00\x00".to_vec();
        let provenance = PositionProvenance {
            pos0_exported: true,
            reads_root_cbv: true,
            reads_memory_space: false,
            reads_stage_in: false,
            reads_vertex_id: true,
            channels: [PositionChannelSource::Program; 4],
            written_mask: 0x0F,
        };

        let mut state = prefix.clone();
        layout.append_to(&mut state);
        let layout_at = prefix.len();
        let layout_end = state.len();
        state.extend_from_slice(&provenance.encode());
        assert_eq!(
            trailing_vertex_layout_offset(&state),
            Some((layout_at, layout_end)),
            "the descriptor still ends where the provenance chunk starts"
        );
        // The slice a caller decodes must stop at the provenance chunk: a
        // slice that runs to the end of the blob is a trailing-bytes refusal,
        // which is exactly how a registration that appends the chunk failed.
        let (at, end) = trailing_vertex_layout_offset(&state).expect("the layout is found");
        assert_eq!(
            VertexLayout::decode(&state[at..end]).ok(),
            Some(layout.clone()),
            "the caller's slice carries the layout and nothing else"
        );

        // The host's own decode accepts the same shape from a real body and
        // publishes the row.
        use crate::macos::registry::PipelineState;
        use crate::macos::registry::TextureFormat;
        let mut real = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(crate::macos::registry::PipelineStage::Graphics);
        let body_len = real.len();
        real.extend_from_slice(&state[prefix.len()..]);
        let real_layout_end = body_len + (layout_end - prefix.len());
        assert_eq!(
            trailing_vertex_layout_offset(&real),
            Some((body_len, real_layout_end))
        );
        let decoded = PipelineState::decode(&real)
            .expect("a VPS2 body with a descriptor and a provenance tail decodes");
        assert_eq!(decoded.vertex_layout, Some(layout));
        assert_eq!(decoded.position_provenance(), Some(&provenance));

        // A provenance-only tail (no descriptor) is not a layout chunk.
        let mut only_tail = prefix;
        only_tail.extend_from_slice(&provenance.encode());
        assert_eq!(trailing_vertex_layout_offset(&only_tail), None);
        assert!(only_tail.len() >= VERTEX_LAYOUT_HEADER_LEN);
    }

    /// A synthetic `ISG1` part: `(float2 position, float4 colour)` in signature
    /// order, the shape the fixture vertex function declares.
    fn stage_in_signature_container() -> Vec<u8> {
        fn isg1(rows: &[(u32, u8)]) -> Vec<u8> {
            let base = 8u32;
            let mut out = Vec::new();
            out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            out.extend_from_slice(&base.to_le_bytes());
            for (index, (component_type, mask)) in rows.iter().enumerate() {
                // stream, name offset, semantic index, system value, component
                // type, register, mask, read/write mask, reserved.
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&(index as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&component_type.to_le_bytes());
                out.extend_from_slice(&(index as u32).to_le_bytes());
                out.push(*mask);
                out.push(*mask);
                out.extend_from_slice(&[0, 0]);
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            out
        }
        let data = isg1(&[(3, 0x03), (3, 0x0f)]);
        let header = 0x20usize;
        let table = header + 4;
        let total = table + 8 + data.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0; 16]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(table as u32).to_le_bytes());
        out.extend_from_slice(b"ISG1");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn semantic_metadata_is_detached_before_render_state_validation() {
        use crate::input_semantics::{MAGIC, identity};
        use crate::macos::vertex_layout::VertexFormat;
        let mut plain = graphics_state();
        let layout = stage_in_chunk(&[(11, VertexFormat::from_code(2).unwrap(), 0)]);
        plain.extend_from_slice(&layout);
        let mut extended = graphics_state();
        let id = identity(b"POSITION", 0);
        extended.extend_from_slice(&id);
        extended.extend_from_slice(&MAGIC);
        extended.extend_from_slice(&layout);
        assert_eq!(take_input_semantics(&mut extended).unwrap(), Some(vec![id]));
        assert_eq!(extended, plain);
        assert!(PipelineState::decode(&extended).is_ok());
        assert_eq!(take_input_semantics(&mut extended).unwrap(), None);
    }

    /// A version 3 guest chunk in `entries` order: `(attribute index, format,
    /// offset)`, every slot dynamic.
    fn stage_in_chunk(entries: &[(u8, crate::macos::vertex_layout::VertexFormat, u32)]) -> Vec<u8> {
        use crate::macos::vertex_layout::{
            VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC,
            VERTEX_LAYOUT_VERSION_3, VertexStepFunction,
        };
        let mut out = Vec::new();
        out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
        out.push(VERTEX_LAYOUT_VERSION_3);
        out.push(u8::try_from(entries.len()).expect("a bounded fixture"));
        for (index, format, offset) in entries {
            out.push(*index);
            out.push(format.code());
            out.extend_from_slice(&offset.to_le_bytes());
            out.push(0);
            // A version 3 stride is dynamic: the draw supplies it.
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        assert_eq!(
            out.len(),
            VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * entries.len()
        );
        out.push(1);
        out.push(0);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(VertexStepFunction::PerVertex.code());
        out.extend_from_slice(&1u32.to_le_bytes());
        out
    }

    /// One version 3 graphics registration whose vertex stage is the fixture
    /// container and whose state carries the fixture chunk. Returns the reply
    /// status, handle, reason and the server so the caller can read the host's
    /// own counters after the session.
    #[allow(clippy::type_complexity)]
    fn register_with_stage_in_fixture(
        dir: &TestDir,
        chunk: &[u8],
    ) -> (
        u8,
        Option<u64>,
        Option<String>,
        thread::JoinHandle<(Result<SessionSummary, HostError>, IpcHost<StubExecutor>)>,
    ) {
        let vertex_name = write_stage(dir, &stage_in_signature_container());
        let pixel_name = write_stage(dir, b"pixel-dxil-for-stage-in");
        let pool = host_translation_pool(dir);
        let server = start(host(dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let mut state = graphics_state();
        state.extend_from_slice(chunk);
        let request = pipeline_request_v3(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, vertex_name.as_str(), "vs_main"),
                (PIPELINE_STAGE_PIXEL, pixel_name.as_str(), "ps_main"),
            ],
            &state,
            None,
        );
        let (status, handle, reason) = send_v3_pipeline(&mut client, &request);
        drop(client);
        (status, handle, reason, server.handle)
    }

    /// The guest's declaration order is not the signature order: the pipeline is
    /// refused by name and counted, and nothing is installed.
    #[test]
    fn a_guest_layout_order_that_is_not_the_signature_order_is_refused_by_name() {
        use crate::macos::vertex_layout::{
            STAGE_IN_ORDER_MISMATCH, VertexFormat, stage_in_refusals,
        };
        let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).unwrap();
        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        // Declaration order: colour first, position second.
        let chunk = stage_in_chunk(&[(11, unorm8x4, 0), (12, float2, 8)]);
        let dir = TestDir::new();
        let before = stage_in_refusals();
        let (status, handle, reason, server) = register_with_stage_in_fixture(&dir, &chunk);
        assert_eq!(
            status, PIPELINE_REPLY_REJECTED,
            "the order swap must refuse the pipeline"
        );
        assert_eq!(handle, None, "a refused pipeline has no handle");
        let reason = reason.expect("a version 3 refusal names its reason");
        assert!(
            reason.contains(STAGE_IN_ORDER_MISMATCH),
            "the refusal names the fixed word: {reason}"
        );
        let (result, host) = server.join().expect("server thread");
        result.expect("session succeeds");
        assert!(
            host.executor.state().graphics_pipelines.is_empty(),
            "a refused pipeline must not be installed"
        );
        assert_eq!(stage_in_refusals(), before + 1, "the refusal is counted");
        assert!(
            host.session_stats().host_pipeline_translations_ok == 0,
            "the refusal happens before any pipeline is counted as registered"
        );
    }

    /// The same fixture in signature order registers, and the trace ledger
    /// publishes `stage-in-match` for its handle.
    #[test]
    fn a_signature_ordered_guest_layout_registers_and_publishes_the_verdict() {
        use crate::macos::vertex_layout::{STAGE_IN_MATCH, VertexFormat, stage_in_refusals};
        let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).unwrap();
        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        // Signature order: position first, colour second.
        let chunk = stage_in_chunk(&[(11, float2, 8), (12, unorm8x4, 0)]);
        let dir = TestDir::new();
        let before = stage_in_refusals();
        let (status, handle, reason, server) = register_with_stage_in_fixture(&dir, &chunk);
        assert_eq!(
            status, PIPELINE_REPLY_OK,
            "the signature order must install: {reason:?}"
        );
        let pipeline_id = handle.expect("an accepted pipeline has a handle");
        let (result, host) = server.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(
            host.executor.state().graphics_pipelines.len(),
            1,
            "the pipeline is installed"
        );
        assert_eq!(stage_in_refusals(), before, "nothing was refused");
        assert_eq!(
            host.session_stats().vertex_layout_source,
            "guest",
            "the descriptor still comes from the guest's own layout"
        );

        // The registration itself published the verdict for that handle; the
        // row appears as soon as the pipeline draws.
        crate::macos::trace::note_pipeline_work(&[
            crate::wire_v3::CommandV3::SetGraphicsPipeline(crate::wire_v3::PipelineRef {
                pipeline_id,
            }),
            crate::wire_v3::CommandV3::Draw(crate::wire_v3::DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
        ]);
        let json = crate::macos::trace::pipeline_census().json_value();
        assert!(json.contains("\"stage_in\": {"), "{json}");
        assert!(
            json.contains(&format!("\"verdict\": \"{STAGE_IN_MATCH}\"")),
            "the registration's verdict is published for the handle: {json}"
        );
        assert!(
            json.contains("\"attributes\": 2, \"signature_attributes\": 2"),
            "{json}"
        );
        crate::macos::trace::reset_pipeline_census();
        crate::macos::trace::reset_stage_in();
    }

    #[derive(Default)]
    struct StubState {
        next_buffer: u64,
        next_pipeline: u64,
        live: HashMap<u64, (usize, usize)>,
        unregistered: Vec<u64>,
        submissions: Vec<Submission>,
        pipelines: Vec<(Vec<u8>, String)>,
        write_marker: Option<u8>,
        /// When set, `submit_batch` writes the execution ordinal into the first
        /// byte of every bound allocation, making re-execution observable in
        /// the shared mapping.
        exec_writes: bool,
        executions: u64,
        v3_submissions: Vec<SubmissionV3>,
        v3_executions: u64,
        /// Root-argument plans the host handed the executor, in arrival order.
        /// `Entry(..)` is a plan that arrived; the vector stays empty for a
        /// submission that carried no plan section.
        v3_plans: Vec<Vec<crate::root_arguments::RootPlanEntry>>,
        v3_not_supported: bool,
        /// When set, the next `submit_v3` fails with a synthetic Metal error
        /// and clears the flag, so a later submission in the same session can
        /// succeed and prove the loop stayed open.
        v3_fail_once: bool,
        /// Synthetic v3 executor failures, consumed one per `submit_v3`, used
        /// to exercise the reason trailer with short, maximal and overlong
        /// host diagnostics.
        v3_failure_reasons: Vec<String>,
        /// Content-hashed per-stage graphics registrations: `(handle, stages,
        /// state, abi)` where each stage is `(wire code, metallib, entry)`.
        graphics_pipelines: Vec<(u64, Vec<(u8, Vec<u8>, String)>, Vec<u8>, PipelineAbi)>,
        /// Content-hashed per-stage mesh registrations, same shape.
        mesh_pipelines: Vec<(u64, Vec<(u8, Vec<u8>, String)>, Vec<u8>, PipelineAbi)>,
        /// Content-hashed per-stage compute registrations, same shape.
        compute_pipelines: Vec<(u64, Vec<(u8, Vec<u8>, String)>, Vec<u8>, PipelineAbi)>,
        /// Refusals the executor returned to the host, in arrival order.
        refusals: Vec<String>,
        /// Title-memory maps the host handed the executor, in arrival order
        /// (ADR-058 liveness proof).
        title_maps: Vec<(u32, Vec<crate::macos::title_memory::TitleRange>)>,
    }

    struct StubExecutor {
        page_size: u64,
        state: Mutex<StubState>,
    }

    impl StubExecutor {
        fn new(page_size: u64) -> Self {
            Self {
                page_size,
                state: Mutex::new(StubState {
                    next_buffer: 1,
                    next_pipeline: 100,
                    ..StubState::default()
                }),
            }
        }

        fn state(&self) -> MutexGuard<'_, StubState> {
            self.state.lock().expect("stub state mutex")
        }

        /// Records one per-stage registration, refusing an entry point the stub
        /// pretends is absent from its own library.
        ///
        /// The real executor resolves every function in the library the stage
        /// names; `ps_missing` (and `vm_fail` for any stage) stands in for a
        /// library that does not contain the requested function, so its error
        /// message names the failing stage exactly like a real Metal failure.
        fn record_stages(
            &self,
            family: &'static str,
            handle: u64,
            stages: &[PipelineStageLibrary<'_>],
            state: &[u8],
            abi: PipelineAbi,
        ) -> Result<(), MetalError> {
            let recorded: Vec<(u8, Vec<u8>, String)> = stages
                .iter()
                .map(|stage| {
                    (
                        stage.stage,
                        stage.metallib.to_vec(),
                        stage.entry.to_string(),
                    )
                })
                .collect();
            if let Some(stage) = recorded
                .iter()
                .find(|stage| stage.2 == "ps_missing" || stage.2 == "vm_fail")
            {
                let message = format!(
                    "the {} stage entry point `{}` was not found in its library",
                    pipeline_stage_label(stage.0),
                    stage.2
                );
                self.state().refusals.push(message.clone());
                return Err(MetalError::InternalError(message));
            }
            let mut stub = self.state();
            let record = (handle, recorded, state.to_vec(), abi);
            match family {
                "graphics" => stub.graphics_pipelines.push(record),
                "mesh" => stub.mesh_pipelines.push(record),
                _ => stub.compute_pipelines.push(record),
            }
            Ok(())
        }
    }

    impl BatchExecutor for StubExecutor {
        fn page_size(&self) -> Result<u64, MetalError> {
            Ok(self.page_size)
        }

        fn set_title_memory_map(
            &self,
            generation: u32,
            ranges: &[crate::macos::title_memory::TitleRange],
        ) -> Result<(), MetalError> {
            self.state().title_maps.push((generation, ranges.to_vec()));
            Ok(())
        }

        fn register_window(&self, ptr: *mut u8, len: usize) -> Result<VmBufferId, MetalError> {
            let mut state = self.state();
            let id = state.next_buffer;
            state.next_buffer += 1;
            state.live.insert(id, (ptr as usize, len));
            if let Some(marker) = state.write_marker {
                // SAFETY: the host owns a mapping of `len >= 1` bytes at `ptr`.
                unsafe { ptr.write(marker) };
            }
            Ok(VmBufferId(id))
        }

        fn unregister_window(&self, id: VmBufferId) -> Result<(), MetalError> {
            let mut state = self.state();
            let Some((ptr, _len)) = state.live.remove(&id.0) else {
                return Err(MetalError::NotFound(format!("buffer {}", id.0)));
            };
            // If the host had already unmapped this range, this read would fault.
            // SAFETY: the host retains the mapping until unregister returns.
            unsafe {
                std::ptr::read_volatile(ptr as *const u8);
            }
            state.unregistered.push(id.0);
            Ok(())
        }

        fn submit_batch(
            &self,
            submission: &Submission,
            allocations: &HashMap<(u64, u32), VmBufferId>,
        ) -> Result<Reply, MetalError> {
            let mut state = self.state();
            state.submissions.push(submission.clone());
            if state.exec_writes {
                state.executions += 1;
                let ordinal = u8::try_from(state.executions).unwrap_or(u8::MAX);
                for command in &submission.commands {
                    let bindings = match command {
                        Command::Dispatch1d(dispatch) => &dispatch.bindings,
                        Command::Dispatch3d(dispatch) => &dispatch.bindings,
                        _ => continue,
                    };
                    for binding in bindings {
                        let Some(buffer) =
                            allocations.get(&(binding.allocation_id, binding.generation))
                        else {
                            continue;
                        };
                        let Some((ptr, len)) = state.live.get(&buffer.0) else {
                            continue;
                        };
                        let Ok(offset) = usize::try_from(binding.offset) else {
                            continue;
                        };
                        if offset < *len {
                            // SAFETY: the host owns a live mapping of `len`
                            // bytes at `ptr` and retains it until unregister.
                            unsafe { (*ptr as *mut u8).add(offset).write(ordinal) };
                        }
                    }
                }
            }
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
            if state.v3_not_supported {
                return Err(MetalError::NotSupported("synthetic v3 refusal"));
            }
            if !state.v3_failure_reasons.is_empty() {
                return Err(MetalError::InternalError(
                    state.v3_failure_reasons.remove(0),
                ));
            }
            if state.v3_fail_once {
                state.v3_fail_once = false;
                return Err(MetalError::InternalError(
                    "draw #12 (MTLCommandBuffer.status=4): synthetic out-of-bounds write"
                        .to_string(),
                ));
            }
            state.v3_submissions.push(submission.clone());
            state.v3_executions += 1;
            Ok(Reply {
                sequence: submission.sequence,
                status: ReplyStatus::Ok,
            })
        }

        /// Records the plan beside the submission, so a session test proves the
        /// section reached the executor and not only the decoder.
        fn submit_v3_with_root_plan(
            &self,
            submission: &SubmissionV3,
            allocations: &HashMap<(u64, u32), VmBufferId>,
            plan: Option<&RootParameterPlan>,
        ) -> Result<Reply, MetalError> {
            let reply = self.submit_v3(submission, allocations)?;
            self.state()
                .v3_plans
                .push(plan.map(|plan| plan.entries().to_vec()).unwrap_or_default());
            Ok(reply)
        }

        /// Accepts kind 8 registrations so a session test can submit a
        /// descriptor table that names a registered texture handle.
        fn register_texture(&self, _id: u64, _desc: TextureDesc) -> Result<(), MetalError> {
            Ok(())
        }

        fn load_pipeline(&self, metallib: &[u8], entry: &str) -> Result<VmPipelineId, MetalError> {
            let mut state = self.state();
            if entry == "vm_fail" {
                return Err(MetalError::CompileFailed(
                    "synthetic pipeline failure".into(),
                ));
            }
            let id = state.next_pipeline;
            state.next_pipeline += 1;
            state.pipelines.push((metallib.to_vec(), entry.to_string()));
            Ok(VmPipelineId(id))
        }

        fn register_graphics_pipeline_stages(
            &self,
            handle: u64,
            stages: &[PipelineStageLibrary<'_>],
            state: &[u8],
            abi: PipelineAbi,
        ) -> Result<(), MetalError> {
            self.record_stages("graphics", handle, stages, state, abi)
        }

        fn register_mesh_pipeline_stages(
            &self,
            handle: u64,
            stages: &[PipelineStageLibrary<'_>],
            state: &[u8],
            abi: PipelineAbi,
        ) -> Result<(), MetalError> {
            self.record_stages("mesh", handle, stages, state, abi)
        }

        fn register_compute_pipeline_stages(
            &self,
            handle: u64,
            stages: &[PipelineStageLibrary<'_>],
            state: &[u8],
            abi: PipelineAbi,
        ) -> Result<(), MetalError> {
            self.record_stages("compute", handle, stages, state, abi)
        }
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "victory-ipc-host-{}-{}",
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

        fn read_allocation(&self, id: u64) -> Vec<u8> {
            std::fs::read(self.0.join(format!("{id:016x}.bin"))).expect("read allocation file")
        }

        fn write_pipeline(&self, ticket: u64, bytes: &[u8]) {
            std::fs::write(self.0.join(format!("{ticket:016x}.metallib")), bytes)
                .expect("write pipeline file");
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Server {
        addr: std::net::SocketAddr,
        handle: thread::JoinHandle<(Result<SessionSummary, HostError>, IpcHost<StubExecutor>)>,
    }

    fn start(mut host: IpcHost<StubExecutor>) -> Server {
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

    fn authenticate(client: &mut TcpStream) {
        write_frame(client, KIND_AUTH, &SECRET).expect("send auth");
        assert_eq!(
            read_frame(client).expect("read auth ack"),
            Some((KIND_ACK, vec![0]))
        );
    }

    fn expect_ack(client: &mut TcpStream, accepted: bool) {
        let expected = if accepted { 0 } else { 1 };
        assert_eq!(
            read_frame(client).expect("read ack"),
            Some((KIND_ACK, vec![expected]))
        );
    }

    fn registration(id: u64, len: u64) -> [u8; REGISTER_PAYLOAD_LEN] {
        let mut payload = [0u8; REGISTER_PAYLOAD_LEN];
        payload[..8].copy_from_slice(&id.to_le_bytes());
        payload[8..].copy_from_slice(&len.to_le_bytes());
        payload
    }

    fn pipeline_request(ticket: u64, entry: &str) -> Vec<u8> {
        let mut payload = Vec::with_capacity(PIPELINE_HEADER_LEN + entry.len());
        payload.extend_from_slice(&ticket.to_le_bytes());
        payload.extend_from_slice(&(entry.len() as u16).to_le_bytes());
        payload.extend_from_slice(entry.as_bytes());
        payload
    }

    /// The exact version 2 frame the guest builds.
    fn pipeline_request_v2(
        kind: u8,
        stages: &[(u8, u64, &str)],
        state: &[u8],
        abi: &[u8],
        root_signature: &[u8],
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&PIPELINE_FRAME_MAGIC);
        payload.push(PIPELINE_FRAME_VERSION_V2);
        payload.push(kind);
        payload.push(stages.len() as u8);
        payload.push(0);
        payload.extend_from_slice(&(state.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(abi.len() as u32).to_le_bytes());
        payload.extend_from_slice(&(root_signature.len() as u32).to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        for (stage, ticket, entry) in stages {
            payload.push(*stage);
            payload.extend_from_slice(&ticket.to_le_bytes());
            payload.extend_from_slice(&(entry.len() as u16).to_le_bytes());
            payload.extend_from_slice(entry.as_bytes());
        }
        payload.extend_from_slice(state);
        payload.extend_from_slice(abi);
        payload.extend_from_slice(root_signature);
        payload
    }

    fn abi_container(stages: &[(u8, &str)]) -> Vec<u8> {
        let mut abi = Vec::new();
        abi.extend_from_slice(&PIPELINE_ABI_MAGIC);
        abi.push(1);
        abi.push(stages.len() as u8);
        for (stage, json) in stages {
            abi.push(*stage);
            abi.extend_from_slice(&(json.len() as u32).to_le_bytes());
            abi.extend_from_slice(json.as_bytes());
        }
        abi
    }

    const VERTEX_REFLECTION: &str =
        r#"{"EntryPoint":"vs_main","ShaderType":"Vertex","TopLevelArgumentBuffer":[]}"#;
    const PIXEL_REFLECTION: &str =
        r#"{"EntryPoint":"ps_main","ShaderType":"Fragment","TopLevelArgumentBuffer":[]}"#;
    const PIXEL_MISSING_REFLECTION: &str =
        r#"{"EntryPoint":"ps_missing","ShaderType":"Fragment","TopLevelArgumentBuffer":[]}"#;
    const MESH_REFLECTION: &str =
        r#"{"EntryPoint":"ms_main","ShaderType":"Mesh","TopLevelArgumentBuffer":[]}"#;

    fn graphics_state() -> Vec<u8> {
        PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: Some("ps_main".to_string()),
            ..PipelineState::default()
        }
        .encode(RegistryPipelineStage::Graphics)
    }

    fn mesh_state() -> Vec<u8> {
        PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: None,
            fragment_entry: Some("ps_main".to_string()),
            mesh_threadgroup: [32, 1, 1],
            object_threadgroup: [1, 1, 1],
            ..PipelineState::default()
        }
        .encode(RegistryPipelineStage::Mesh)
    }

    fn read_pipeline_reply(client: &mut TcpStream) -> (u8, Option<u64>) {
        let (kind, payload) = read_frame(client)
            .expect("read pipeline reply")
            .expect("pipeline reply frame");
        assert_eq!(kind, KIND_PIPELINE_REPLY);
        match payload.first().copied() {
            Some(PIPELINE_REPLY_OK) => {
                assert_eq!(payload.len(), PIPELINE_REPLY_OK_LEN);
                let mut id = [0u8; 8];
                id.copy_from_slice(&payload[1..]);
                (PIPELINE_REPLY_OK, Some(u64::from_le_bytes(id)))
            }
            Some(PIPELINE_REPLY_REJECTED) => {
                assert_eq!(payload.len(), 1);
                (PIPELINE_REPLY_REJECTED, None)
            }
            other => panic!("unexpected pipeline reply: {other:?} / {payload:?}"),
        }
    }

    fn submission(sequence: u32, binding: BufferBinding) -> Submission {
        Submission {
            sequence,
            commands: vec![Command::Dispatch1d(Dispatch1d {
                pipeline_id: PIPELINE_ID,
                threads: (BYTES / 4) as u32,
                threads_per_group: 64,
                bindings: vec![binding],
            })],
        }
    }

    fn full_binding(length: u64) -> BufferBinding {
        BufferBinding {
            allocation_id: ALLOCATION_ID,
            generation: BASE_GENERATION,
            offset: 0,
            length,
        }
    }

    fn list_identity(list_id: u64, list_generation: u32) -> ListIdentity {
        ListIdentity {
            list_id,
            list_generation,
        }
    }

    /// Sends one submission frame and returns the decoded kind-3 reply.
    fn roundtrip_submission(
        client: &mut TcpStream,
        submission: &Submission,
        list: Option<ListIdentity>,
    ) -> Reply {
        let encoded =
            wire::encode_submission_with_list(submission, list).expect("encode list submission");
        write_frame(client, KIND_SUBMISSION, &encoded).expect("send submission");
        let (kind, payload) = read_frame(client)
            .expect("read submission reply")
            .expect("submission reply frame");
        assert_eq!(kind, KIND_SUBMISSION);
        wire::decode_reply(&payload).expect("decode submission reply")
    }

    fn host(dir: &TestDir, executor: StubExecutor) -> IpcHost<StubExecutor> {
        IpcHost::new(HostSecret::new(SECRET), &dir.0, executor).expect("create host")
    }

    fn v3_envelope(submission: &SubmissionV3) -> Vec<u8> {
        let frame = crate::wire_v3::encode_submission_v3(submission).expect("encode v3 submission");
        v3_envelope_from_frame(submission.sequence, &frame)
    }

    /// Wraps one already-encoded v3 frame in the `V3RQ` request envelope.
    fn v3_envelope_from_frame(sequence: u32, frame: &[u8]) -> Vec<u8> {
        v3_envelope_with_plan(sequence, frame, None)
    }

    /// Wraps one v3 frame and an optional encoded root-argument plan.
    fn v3_envelope_with_plan(sequence: u32, frame: &[u8], plan: Option<&[u8]>) -> Vec<u8> {
        let section = plan.map_or(0, |plan| 4 + plan.len());
        let mut payload = Vec::with_capacity(V3_REQUEST_HEADER_LEN + frame.len() + section);
        payload.extend_from_slice(&V3_REQUEST_MAGIC);
        payload.extend_from_slice(&PROTOCOL_VERSION_V3.to_le_bytes());
        payload.extend_from_slice(&sequence.to_le_bytes());
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        payload.extend_from_slice(frame);
        if let Some(plan) = plan {
            payload.extend_from_slice(&(plan.len() as u32).to_le_bytes());
            payload.extend_from_slice(plan);
        }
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

    fn roundtrip_v3(client: &mut TcpStream, submission: &SubmissionV3) -> Reply {
        roundtrip_v3_detail(client, submission).without_reason()
    }

    /// Sends one v3 submission and decodes the reply together with its optional
    /// reason trailer.
    fn roundtrip_v3_detail(
        client: &mut TcpStream,
        submission: &SubmissionV3,
    ) -> wire::ReplyWithReason {
        roundtrip_v3_payload(client, &v3_envelope(submission))
    }

    /// Sends one already-framed v3 request payload and decodes its reply.
    fn roundtrip_v3_payload(client: &mut TcpStream, payload: &[u8]) -> wire::ReplyWithReason {
        write_frame(client, KIND_SUBMISSION_V3, payload).expect("send v3 submission");
        let (kind, payload) = read_frame(client)
            .expect("read v3 reply")
            .expect("v3 reply frame");
        assert_eq!(kind, KIND_SUBMISSION_V3);
        wire::decode_reply_with_reason(&payload).expect("decode v3 reply")
    }

    /// Asserts one v3 envelope was refused for `sequence` with a non-empty
    /// reason containing `needle`.
    fn assert_rejected_with_reason(
        result: &Result<V3Request, V3RequestError>,
        sequence: u32,
        needle: &str,
    ) {
        match result {
            Err(V3RequestError::Rejected {
                sequence: actual,
                reason,
            }) => {
                assert_eq!(*actual, sequence);
                assert!(
                    reason.contains(needle),
                    "reason `{reason}` does not name `{needle}`"
                );
                assert!(!reason.is_empty(), "the refusal must carry a reason");
            }
            other => panic!("expected a rejected envelope, got {other:?}"),
        }
    }

    #[test]
    fn secret_hex_parsing_is_exact_and_redacted() {
        let text = "00".repeat(SECRET_LEN);
        assert!(HostSecret::from_hex(&text).is_ok());
        assert!(HostSecret::from_hex(&text[..text.len() - 2]).is_err());
        assert!(HostSecret::from_hex(&format!("{text}00")).is_err());
        assert!(HostSecret::from_hex(&"zz".repeat(SECRET_LEN)).is_err());
        assert_eq!(
            format!("{:?}", HostSecret::new(SECRET)),
            "HostSecret(<redacted>)"
        );
    }

    #[test]
    fn secret_comparison_requires_all_32_bytes() {
        let secret = HostSecret::new(SECRET);
        assert!(secret.matches(&SECRET));
        for index in 0..SECRET_LEN {
            let mut wrong = SECRET;
            wrong[index] ^= 1;
            assert!(!secret.matches(&wrong), "byte {index} ignored");
        }
        assert!(!secret.matches(&SECRET[..SECRET_LEN - 1]));
        assert!(!secret.matches(&[0u8; SECRET_LEN]));
    }

    #[test]
    fn oversized_envelope_is_rejected_before_payload_read() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);

        let mut header = [0u8; ENVELOPE_LEN];
        header[0] = KIND_REGISTER;
        header[1..].copy_from_slice(&(MAX_PAYLOAD_LEN + 1).to_le_bytes());
        client.write_all(&header).expect("send oversized header");
        // No payload follows: the host must reject from the header alone.

        let (result, _host) = server.handle.join().expect("server thread");
        assert!(matches!(result, Err(HostError::Protocol(_))));
    }

    #[test]
    fn wrong_secret_gets_failure_ack_then_close() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);

        let mut wrong = SECRET;
        wrong[0] ^= 1;
        write_frame(&mut client, KIND_AUTH, &wrong).expect("send wrong auth");
        expect_ack(&mut client, false);
        assert_eq!(read_frame(&mut client).expect("read close"), None);

        let (result, _host) = server.handle.join().expect("server thread");
        assert!(matches!(result, Err(HostError::Unauthenticated)));
    }

    #[test]
    fn auth_register_and_submission_roundtrip_writes_shared_mapping() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().write_marker = Some(0xa5);
        let server = start(host(&dir, executor));
        let mut client = connect(&server);

        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let request = submission(1, full_binding(BYTES as u64));
        let wire_request = wire::encode_submission(&request).expect("encode submission");
        write_frame(&mut client, KIND_SUBMISSION, &wire_request).expect("send submission");

        let (kind, payload) = read_frame(&mut client)
            .expect("read reply")
            .expect("reply frame");
        assert_eq!(kind, KIND_SUBMISSION);
        let reply = wire::decode_reply(&payload).expect("decode reply");
        assert_eq!(
            reply,
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, mut host) = server.handle.join().expect("server thread");
        let summary = result.expect("session succeeds");
        assert_eq!(
            summary,
            SessionSummary {
                submissions: 1,
                allocations: 1,
                bytes_mapped: BYTES as u64,
                shader_translations: 0,
            }
        );
        assert_eq!(host.executor.state().submissions, vec![request]);
        host.release_all();
        let state = host.executor.state();
        assert_eq!(state.unregistered, vec![1]);
        assert!(state.live.is_empty());
        drop(state);

        // MAP_SHARED writes made through the Metal-facing pointer reach the file.
        let backed = dir.read_allocation(ALLOCATION_ID);
        assert_eq!(backed[0], 0xa5);
        assert!(backed[1..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn register_rejects_zero_duplicate_and_non_monotonic_ids() {
        // Zero id.
        {
            let dir = TestDir::new();
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(0, 4096)).expect("send register");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Protocol(_))));
        }

        // Duplicate and decreasing ids in one session.
        {
            let dir = TestDir::new();
            dir.write_allocation(2, &[0u8; 4096]);
            dir.write_allocation(1, &[0u8; 4096]);
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(2, 4096)).expect("register 2");
            expect_ack(&mut client, true);
            write_frame(&mut client, KIND_REGISTER, &registration(2, 4096)).expect("duplicate 2");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Protocol(_))));
        }

        {
            let dir = TestDir::new();
            dir.write_allocation(2, &[0u8; 4096]);
            dir.write_allocation(1, &[0u8; 4096]);
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(2, 4096)).expect("register 2");
            expect_ack(&mut client, true);
            write_frame(&mut client, KIND_REGISTER, &registration(1, 4096)).expect("register 1");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Protocol(_))));
        }
    }

    #[test]
    fn register_requires_exact_regular_file_size() {
        // Missing file.
        {
            let dir = TestDir::new();
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(1, 4096)).expect("register");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Io(_))));
        }

        // Wrong size.
        {
            let dir = TestDir::new();
            dir.write_allocation(1, &[0u8; 4095]);
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(1, 4096)).expect("register");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Protocol(_))));
        }

        // Directory with the expected name.
        {
            let dir = TestDir::new();
            std::fs::create_dir(dir.0.join("0000000000000001.bin")).expect("create dir");
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(1, 4096)).expect("register");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Protocol(_))));
        }

        // Zero length payload field.
        {
            let dir = TestDir::new();
            let server = start(host(&dir, StubExecutor::new(4096)));
            let mut client = connect(&server);
            authenticate(&mut client);
            write_frame(&mut client, KIND_REGISTER, &registration(1, 0)).expect("register");
            expect_ack(&mut client, false);
            let (result, _host) = server.handle.join().expect("server thread");
            assert!(matches!(result, Err(HostError::Protocol(_))));
        }
    }

    #[test]
    fn sequence_and_logical_binding_length_are_enforced() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("register");
        expect_ack(&mut client, true);

        // One byte past the exact file length is rejected without GPU work even
        // though the page-rounded Metal registration is larger.
        let too_long = submission(1, full_binding(BYTES as u64 + 1));
        write_frame(
            &mut client,
            KIND_SUBMISSION,
            &wire::encode_submission(&too_long).expect("encode too-long submission"),
        )
        .expect("send too-long submission");
        let (kind, payload) = read_frame(&mut client)
            .expect("read too-long reply")
            .expect("too-long reply frame");
        assert_eq!(kind, KIND_SUBMISSION);
        assert_eq!(
            wire::decode_reply(&payload).expect("decode too-long reply"),
            Reply {
                sequence: 1,
                status: ReplyStatus::UnknownHandle,
            }
        );

        let valid = submission(2, full_binding(BYTES as u64));
        write_frame(
            &mut client,
            KIND_SUBMISSION,
            &wire::encode_submission(&valid).expect("encode valid submission"),
        )
        .expect("send valid submission");
        let (kind, payload) = read_frame(&mut client)
            .expect("read valid reply")
            .expect("valid reply frame");
        assert_eq!(kind, KIND_SUBMISSION);
        assert_eq!(
            wire::decode_reply(&payload).expect("decode valid reply"),
            Reply {
                sequence: 2,
                status: ReplyStatus::Ok,
            }
        );

        // Skipping sequence 3 is a protocol failure: close, no reply.
        let skipped = submission(4, full_binding(BYTES as u64));
        write_frame(
            &mut client,
            KIND_SUBMISSION,
            &wire::encode_submission(&skipped).expect("encode skipped submission"),
        )
        .expect("send skipped submission");
        assert_eq!(read_frame(&mut client).expect("read after skip"), None);

        let (result, host) = server.handle.join().expect("server thread");
        assert!(matches!(result, Err(HostError::Protocol(_))));
        let state = host.executor.state();
        assert_eq!(state.submissions.len(), 1, "rejected batch reached GPU");
        assert_eq!(state.submissions[0].sequence, 2);
    }

    #[test]
    fn replayed_list_is_refused_and_leaves_buffer_bytes_unchanged() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().exec_writes = true;
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let identity = list_identity(10, 1);
        let first = submission(1, full_binding(BYTES as u64));
        let reply = roundtrip_submission(&mut client, &first, Some(identity));
        assert_eq!(
            reply,
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );
        let after_first = dir.read_allocation(ALLOCATION_ID);
        assert_eq!(after_first[0], 1, "first execution wrote ordinal 1");
        assert!(after_first[1..].iter().all(|&byte| byte == 0));

        // Same list identity, later sequence: the host must refuse the replay
        // and perform no GPU work at all.
        let replay = submission(2, full_binding(BYTES as u64));
        let reply = roundtrip_submission(&mut client, &replay, Some(identity));
        assert_eq!(
            reply,
            Reply {
                sequence: 2,
                status: ReplyStatus::AlreadyExecuted,
            }
        );
        let after_replay = dir.read_allocation(ALLOCATION_ID);
        assert_eq!(
            after_replay, after_first,
            "replay rewrote the GPU-visible buffer"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        let summary = result.expect("session succeeds");
        assert_eq!(
            summary,
            SessionSummary {
                submissions: 2,
                allocations: 1,
                bytes_mapped: BYTES as u64,
                shader_translations: 0,
            }
        );
        assert_eq!(host.next_sequence, 3, "one sequence per submission");
        let state = host.executor.state();
        assert_eq!(
            state.submissions,
            vec![first],
            "replay reached the executor"
        );
        assert_eq!(state.executions, 1, "replay executed GPU work");
    }

    #[test]
    fn validation_refusal_leaves_the_list_retryable() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().exec_writes = true;
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let identity = list_identity(11, 1);
        // A stale allocation generation is refused before any claim is taken.
        let stale = submission(
            1,
            BufferBinding {
                allocation_id: ALLOCATION_ID,
                generation: BASE_GENERATION + 1,
                offset: 0,
                length: BYTES as u64,
            },
        );
        let reply = roundtrip_submission(&mut client, &stale, Some(identity));
        assert_eq!(
            reply,
            Reply {
                sequence: 1,
                status: ReplyStatus::UnknownHandle,
            }
        );

        // The same list identity with the corrected generation is not blocked
        // by a leftover in-flight claim.
        let corrected = submission(2, full_binding(BYTES as u64));
        let reply = roundtrip_submission(&mut client, &corrected, Some(identity));
        assert_eq!(
            reply,
            Reply {
                sequence: 2,
                status: ReplyStatus::Ok,
            }
        );
        let backed = dir.read_allocation(ALLOCATION_ID);
        assert_eq!(backed[0], 1, "corrected retry never executed");

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(host.next_sequence, 3, "one sequence per submission");
        let state = host.executor.state();
        assert_eq!(
            state.submissions.len(),
            1,
            "refused list reached the executor"
        );
        assert_eq!(state.submissions[0].sequence, 2);
        assert_eq!(state.executions, 1);
    }

    #[test]
    fn identity_free_submissions_keep_legacy_execute_every_time() {
        // Documented legacy behaviour: a submission without a list identity is
        // executed on every frame. Exactly-once applies only to lists.
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().exec_writes = true;
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        for sequence in 1..=2 {
            let request = submission(sequence, full_binding(BYTES as u64));
            let reply = roundtrip_submission(&mut client, &request, None);
            assert_eq!(
                reply,
                Reply {
                    sequence,
                    status: ReplyStatus::Ok,
                }
            );
        }
        let backed = dir.read_allocation(ALLOCATION_ID);
        assert_eq!(backed[0], 2, "legacy submission must execute twice");

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(host.next_sequence, 3, "one sequence per submission");
        assert_eq!(host.executor.state().submissions.len(), 2);
        assert_eq!(host.executor.state().executions, 2);
    }

    #[test]
    fn session_sequence_advances_once_per_submission_in_every_case() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let list_a = list_identity(21, 1);
        let list_b = list_identity(22, 1);
        let cases = [
            (1, Some(list_a), full_binding(BYTES as u64), ReplyStatus::Ok),
            (
                2,
                Some(list_a),
                full_binding(BYTES as u64),
                ReplyStatus::AlreadyExecuted,
            ),
            (
                3,
                Some(list_b),
                BufferBinding {
                    allocation_id: ALLOCATION_ID,
                    generation: BASE_GENERATION + 1,
                    offset: 0,
                    length: BYTES as u64,
                },
                ReplyStatus::UnknownHandle,
            ),
            (4, Some(list_b), full_binding(BYTES as u64), ReplyStatus::Ok),
            (5, None, full_binding(BYTES as u64), ReplyStatus::Ok),
        ];
        for (sequence, identity, binding, status) in cases {
            let reply = roundtrip_submission(&mut client, &submission(sequence, binding), identity);
            assert_eq!(reply, Reply { sequence, status }, "sequence {sequence}");
        }

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(host.next_sequence, 6, "exactly one sequence per submission");
    }

    #[test]
    fn pipeline_registration_returns_native_id_and_preserves_old_frames() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        dir.write_pipeline(5, b"synthetic metallib bytes");
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        write_frame(
            &mut client,
            KIND_PIPELINE,
            &pipeline_request(5, "vm_test_affine"),
        )
        .expect("send pipeline request");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(100))
        );

        // Existing registration and submission frames still work in the same
        // session after the new opcode.
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);
        let request = submission(1, full_binding(BYTES as u64));
        write_frame(
            &mut client,
            KIND_SUBMISSION,
            &wire::encode_submission(&request).expect("encode submission"),
        )
        .expect("send submission");
        let (kind, payload) = read_frame(&mut client)
            .expect("read submission reply")
            .expect("submission reply frame");
        assert_eq!(kind, KIND_SUBMISSION);
        assert_eq!(
            wire::decode_reply(&payload).expect("decode reply"),
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert_eq!(
            result.expect("session succeeds"),
            SessionSummary {
                submissions: 1,
                allocations: 1,
                bytes_mapped: BYTES as u64,
                shader_translations: 0,
            }
        );
        assert_eq!(
            host.executor.state().pipelines,
            vec![(
                b"synthetic metallib bytes".to_vec(),
                "vm_test_affine".to_string()
            )]
        );
    }

    #[test]
    fn pipeline_registration_rejects_bad_inputs_without_silent_loads() {
        let dir = TestDir::new();
        dir.write_pipeline(7, b"valid synthetic metallib");
        dir.write_pipeline(8, b"valid synthetic metallib");
        dir.write_pipeline(99, b"symlink target");
        std::os::unix::fs::symlink(
            dir.0.join("0000000000000063.metallib"),
            dir.0.join("0000000000000006.metallib"),
        )
        .expect("create pipeline symlink");
        let oversized = std::fs::File::create(dir.0.join("0000000000000004.metallib"))
            .expect("create oversized pipeline file");
        oversized
            .set_len(MAX_METALLIB_BYTES + 1)
            .expect("extend oversized pipeline file");

        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        for (label, request) in [
            ("zero ticket", pipeline_request(0, "vm_entry")),
            ("invalid entry", pipeline_request(3, "../vm_entry")),
            ("missing file", pipeline_request(5, "vm_entry")),
            ("oversized file", pipeline_request(4, "vm_entry")),
            ("symlinked file", pipeline_request(6, "vm_entry")),
            ("native load failure", pipeline_request(7, "vm_fail")),
        ] {
            write_frame(&mut client, KIND_PIPELINE, &request).expect("send rejected request");
            assert_eq!(
                read_pipeline_reply(&mut client),
                (PIPELINE_REPLY_REJECTED, None),
                "{label}"
            );
        }

        // A rejected load does not consume the ticket, and the session stays
        // usable when the same file is asked for a valid entry.
        write_frame(&mut client, KIND_PIPELINE, &pipeline_request(7, "vm_entry"))
            .expect("retry pipeline request");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(100))
        );

        for request in [
            pipeline_request(7, "vm_entry"),
            pipeline_request(6, "vm_entry"),
        ] {
            write_frame(&mut client, KIND_PIPELINE, &request).expect("send nonmonotonic request");
            assert_eq!(
                read_pipeline_reply(&mut client),
                (PIPELINE_REPLY_REJECTED, None),
                "ticket must be strictly increasing"
            );
        }

        write_frame(
            &mut client,
            KIND_PIPELINE,
            &pipeline_request(8, "vm_entry_b"),
        )
        .expect("send later pipeline request");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(101))
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(
            host.executor.state().pipelines,
            vec![
                (b"valid synthetic metallib".to_vec(), "vm_entry".to_string()),
                (
                    b"valid synthetic metallib".to_vec(),
                    "vm_entry_b".to_string()
                ),
            ],
            "only tickets 7 and 8 reached the executor"
        );
    }

    /// A version 2 graphics frame builds each function from the library its own
    /// stage names: a distinct vertex and pixel metallib both reach the
    /// executor, in stage order, with the exact state and ABI the guest sent.
    #[test]
    fn pipeline_registration_v2_graphics_uses_each_stage_library() {
        let dir = TestDir::new();
        dir.write_pipeline(1, b"vertex metallib");
        dir.write_pipeline(2, b"pixel metallib");
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let state = graphics_state();
        let abi = abi_container(&[
            (PIPELINE_STAGE_VERTEX, VERTEX_REFLECTION),
            (PIPELINE_STAGE_PIXEL, PIXEL_REFLECTION),
        ]);
        let request = pipeline_request_v2(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, 1, "vs_main"),
                (PIPELINE_STAGE_PIXEL, 2, "ps_main"),
            ],
            &state,
            &abi,
            b"raw root signature",
        );
        write_frame(&mut client, KIND_PIPELINE, &request).expect("send v2 graphics");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(1))
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert!(host.last_pipeline_rejection().is_none());
        let state = host.executor.state();
        assert!(
            state.pipelines.is_empty(),
            "no compute load for a graphics PSO"
        );
        assert_eq!(state.graphics_pipelines.len(), 1);
        let (handle, stages, captured_state, abi) = &state.graphics_pipelines[0];
        assert_eq!(*handle, 1);
        assert_eq!(
            stages,
            &vec![
                (
                    PIPELINE_STAGE_VERTEX,
                    b"vertex metallib".to_vec(),
                    "vs_main".to_string()
                ),
                (
                    PIPELINE_STAGE_PIXEL,
                    b"pixel metallib".to_vec(),
                    "ps_main".to_string()
                ),
            ],
            "the vertex and pixel functions come from their own libraries"
        );
        assert_eq!(captured_state, &graphics_state());
        assert!(abi.vertex.is_some(), "vertex ABI captured");
        assert!(abi.fragment.is_some(), "fragment ABI captured");
        assert!(abi.mesh.is_none() && abi.object.is_none() && abi.compute.is_none());
    }

    /// A graphics frame whose pixel library exists but does not contain the
    /// pixel entry point is refused: status 1, a diagnostic naming the pixel
    /// stage, and no content pipeline handle consumed.
    #[test]
    fn pipeline_registration_v2_refuses_a_missing_pixel_stage_function() {
        let dir = TestDir::new();
        dir.write_pipeline(1, b"vertex metallib");
        dir.write_pipeline(2, b"pixel metallib");
        dir.write_pipeline(3, b"vertex metallib");
        dir.write_pipeline(4, b"pixel metallib");
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let missing_state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("ps_missing".to_string()),
            ..PipelineState::default()
        }
        .encode(RegistryPipelineStage::Graphics);
        let missing_abi = abi_container(&[
            (PIPELINE_STAGE_VERTEX, VERTEX_REFLECTION),
            (PIPELINE_STAGE_PIXEL, PIXEL_MISSING_REFLECTION),
        ]);
        let refused = pipeline_request_v2(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, 1, "vs_main"),
                (PIPELINE_STAGE_PIXEL, 2, "ps_missing"),
            ],
            &missing_state,
            &missing_abi,
            b"raw root signature",
        );
        write_frame(&mut client, KIND_PIPELINE, &refused).expect("send refused v2 graphics");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_REJECTED, None),
            "a missing pixel function is an explicit rejection"
        );

        // The refused frame consumed no handle: the next valid registration is
        // the first content pipeline.
        let abi = abi_container(&[
            (PIPELINE_STAGE_VERTEX, VERTEX_REFLECTION),
            (PIPELINE_STAGE_PIXEL, PIXEL_REFLECTION),
        ]);
        let accepted = pipeline_request_v2(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, 3, "vs_main"),
                (PIPELINE_STAGE_PIXEL, 4, "ps_main"),
            ],
            &graphics_state(),
            &abi,
            b"raw root signature",
        );
        write_frame(&mut client, KIND_PIPELINE, &accepted).expect("send valid v2 graphics");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(1)),
            "the refusal allocated no pipeline id"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert_eq!(state.graphics_pipelines.len(), 1);
        assert_eq!(state.graphics_pipelines[0].0, 1);
        assert_eq!(state.refusals.len(), 1);
        let refusal = &state.refusals[0];
        assert!(refusal.contains("pixel"), "{refusal}");
        assert!(refusal.contains("ps_missing"), "{refusal}");
        assert_eq!(
            host.last_pipeline_rejection(),
            None,
            "the later successful registration cleared the record"
        );
    }

    /// A version 2 mesh frame registers the mesh and pixel functions from their
    /// own libraries.
    #[test]
    fn pipeline_registration_v2_round_trips_mesh() {
        let dir = TestDir::new();
        dir.write_pipeline(1, b"mesh metallib");
        dir.write_pipeline(2, b"pixel metallib");
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let state = mesh_state();
        let abi = abi_container(&[
            (PIPELINE_STAGE_MESH, MESH_REFLECTION),
            (PIPELINE_STAGE_PIXEL, PIXEL_REFLECTION),
        ]);
        let request = pipeline_request_v2(
            PIPELINE_KIND_MESH,
            &[
                (PIPELINE_STAGE_MESH, 1, "ms_main"),
                (PIPELINE_STAGE_PIXEL, 2, "ps_main"),
            ],
            &state,
            &abi,
            b"mesh root signature",
        );
        write_frame(&mut client, KIND_PIPELINE, &request).expect("send v2 mesh");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(1))
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert_eq!(state.mesh_pipelines.len(), 1);
        let (_, stages, captured_state, abi) = &state.mesh_pipelines[0];
        assert_eq!(
            stages,
            &vec![
                (
                    PIPELINE_STAGE_MESH,
                    b"mesh metallib".to_vec(),
                    "ms_main".to_string()
                ),
                (
                    PIPELINE_STAGE_PIXEL,
                    b"pixel metallib".to_vec(),
                    "ps_main".to_string()
                ),
            ]
        );
        assert_eq!(captured_state, &mesh_state());
        assert!(abi.mesh.is_some(), "mesh ABI captured");
        assert!(abi.fragment.is_some(), "fragment ABI captured");
    }

    /// A version 2 compute frame resolves its kernel in the compute stage's own
    /// library through the content-hashed family, not an assumed first library.
    #[test]
    fn pipeline_registration_v2_compute_uses_its_stage_library() {
        let dir = TestDir::new();
        dir.write_pipeline(1, b"compute metallib");
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let request = pipeline_request_v2(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, 1, "cs_main")],
            b"",
            b"",
            b"",
        );
        write_frame(&mut client, KIND_PIPELINE, &request).expect("send v2 compute");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(1))
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert!(
            state.pipelines.is_empty(),
            "v2 compute keeps a content handle"
        );
        assert_eq!(state.compute_pipelines.len(), 1);
        let (_, stages, _, _) = &state.compute_pipelines[0];
        assert_eq!(
            stages,
            &vec![(
                PIPELINE_STAGE_COMPUTE,
                b"compute metallib".to_vec(),
                "cs_main".to_string()
            )]
        );
    }

    /// Malformed version 2 frames are one rejection byte before any executor
    /// call: a bad stage count, a mismatched ABI and a missing root signature.
    #[test]
    fn pipeline_registration_v2_rejects_malformed_frames() {
        let dir = TestDir::new();
        dir.write_pipeline(1, b"vertex metallib");
        dir.write_pipeline(2, b"pixel metallib");
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let state = graphics_state();
        let good_abi = abi_container(&[
            (PIPELINE_STAGE_VERTEX, VERTEX_REFLECTION),
            (PIPELINE_STAGE_PIXEL, PIXEL_REFLECTION),
        ]);
        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "one stage is not a graphics pipeline",
                pipeline_request_v2(
                    PIPELINE_KIND_GRAPHICS,
                    &[(PIPELINE_STAGE_VERTEX, 1, "vs_main")],
                    &state,
                    &good_abi,
                    b"root",
                ),
            ),
            (
                "graphics ABI with a mesh layout",
                pipeline_request_v2(
                    PIPELINE_KIND_GRAPHICS,
                    &[
                        (PIPELINE_STAGE_VERTEX, 1, "vs_main"),
                        (PIPELINE_STAGE_PIXEL, 2, "ps_main"),
                    ],
                    &state,
                    &abi_container(&[(PIPELINE_STAGE_MESH, MESH_REFLECTION)]),
                    b"root",
                ),
            ),
            (
                "ABI with no root signature",
                pipeline_request_v2(
                    PIPELINE_KIND_GRAPHICS,
                    &[
                        (PIPELINE_STAGE_VERTEX, 1, "vs_main"),
                        (PIPELINE_STAGE_PIXEL, 2, "ps_main"),
                    ],
                    &state,
                    &good_abi,
                    b"",
                ),
            ),
            (
                "mesh state on a graphics frame",
                pipeline_request_v2(
                    PIPELINE_KIND_GRAPHICS,
                    &[
                        (PIPELINE_STAGE_VERTEX, 1, "vs_main"),
                        (PIPELINE_STAGE_PIXEL, 2, "ps_main"),
                    ],
                    &mesh_state(),
                    &good_abi,
                    b"root",
                ),
            ),
        ];
        for (label, request) in cases {
            write_frame(&mut client, KIND_PIPELINE, &request).expect("send malformed v2");
            assert_eq!(
                read_pipeline_reply(&mut client),
                (PIPELINE_REPLY_REJECTED, None),
                "{label}"
            );
        }

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert!(state.graphics_pipelines.is_empty());
        assert!(state.mesh_pipelines.is_empty());
        assert!(state.compute_pipelines.is_empty());
        assert!(state.pipelines.is_empty());
    }

    /// The monotonic ticket ledger covers every stage ticket and is only
    /// advanced by a successful version 2 registration.
    #[test]
    fn pipeline_registration_v2_keeps_the_monotonic_ticket_ledger() {
        let dir = TestDir::new();
        for ticket in 1..=4 {
            dir.write_pipeline(ticket, b"a stage metallib");
        }
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let state = graphics_state();
        let abi = abi_container(&[
            (PIPELINE_STAGE_VERTEX, VERTEX_REFLECTION),
            (PIPELINE_STAGE_PIXEL, PIXEL_REFLECTION),
        ]);
        let request = |first: u64, second: u64| {
            pipeline_request_v2(
                PIPELINE_KIND_GRAPHICS,
                &[
                    (PIPELINE_STAGE_VERTEX, first, "vs_main"),
                    (PIPELINE_STAGE_PIXEL, second, "ps_main"),
                ],
                &state,
                &abi,
                b"root",
            )
        };

        write_frame(&mut client, KIND_PIPELINE, &request(1, 2)).expect("first v2");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(1))
        );
        // The last ledger entry is 2, so a frame reusing ticket 2 is rejected
        // without consuming 3 or 4.
        write_frame(&mut client, KIND_PIPELINE, &request(2, 3)).expect("nonmonotonic v2");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_REJECTED, None)
        );
        write_frame(&mut client, KIND_PIPELINE, &request(3, 4)).expect("later v2");
        assert_eq!(
            read_pipeline_reply(&mut client),
            (PIPELINE_REPLY_OK, Some(2)),
            "the next content handle is used"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(host.executor.state().graphics_pipelines.len(), 2);
        assert_eq!(host.last_pipeline_ticket, 4);
    }

    #[test]
    fn clean_disconnect_after_auth_is_success() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        drop(client);
        let (result, _host) = server.handle.join().expect("server thread");
        assert_eq!(
            result.expect("clean session"),
            SessionSummary {
                submissions: 0,
                allocations: 0,
                bytes_mapped: 0,
                shader_translations: 0,
            }
        );
    }

    /// Two peers accepted by one listener are served as two independent
    /// sessions. Peer A's `VP3\0` pipeline registration and peer B's v3
    /// submission each read their own reply frame, exactly the ADR-041 layout
    /// where a translation connection runs beside the render connection.
    #[test]
    fn concurrent_peers_keep_their_own_reply_frames() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind the concurrent listener");
        let addr = listener.local_addr().expect("concurrent listener address");
        let server = thread::spawn(move || {
            let (pipeline_stream, _) = listener.accept().expect("accept the pipeline peer");
            let (submit_stream, _) = listener.accept().expect("accept the submission peer");
            let mut pipeline_host = host(&dir, StubExecutor::new(4096));
            let mut submission_host = host(&dir, StubExecutor::new(4096));
            let pipeline = thread::spawn(move || pipeline_host.serve_once(pipeline_stream));
            let submission = submission_host.serve_once(submit_stream);
            (
                pipeline.join().expect("pipeline session thread"),
                submission,
            )
        });

        let mut pipeline_peer = TcpStream::connect(addr).expect("connect the pipeline peer");
        let mut submit_peer = TcpStream::connect(addr).expect("connect the submission peer");
        for peer in [&mut pipeline_peer, &mut submit_peer] {
            peer.set_read_timeout(Some(Duration::from_secs(5)))
                .expect("peer read timeout");
            authenticate(peer);
        }

        // The pipeline frame names stage files that do not exist, so the host
        // answers a bounded kind 129 refusal without needing a converter or GPU;
        // the important part is that the frame is routed as a pipeline request.
        let vertex_name = stage_name(b"missing-vertex-dxil");
        let pixel_name = stage_name(b"missing-pixel-dxil");
        let pipeline = pipeline_request_v3(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, vertex_name.as_str(), "vs_main"),
                (PIPELINE_STAGE_PIXEL, pixel_name.as_str(), "ps_main"),
            ],
            &graphics_state(),
            None,
        );
        write_frame(&mut pipeline_peer, KIND_PIPELINE, &pipeline).expect("send the pipeline frame");
        // The submission session resolves its own allocation snapshot; register
        // the file on that connection, not the pipeline one.
        write_frame(
            &mut submit_peer,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("register the submission allocation");
        expect_ack(&mut submit_peer, true);
        write_frame(
            &mut submit_peer,
            KIND_SUBMISSION_V3,
            &v3_envelope(&v3_submission(1, None, full_binding(BYTES as u64))),
        )
        .expect("send the v3 submission");

        let (kind, reply) = read_frame(&mut pipeline_peer)
            .expect("read the pipeline reply")
            .expect("pipeline reply frame");
        assert_eq!(
            kind, KIND_PIPELINE_REPLY,
            "the pipeline peer reads its own kind 129 reply"
        );
        assert_eq!(reply.first().copied(), Some(PIPELINE_REPLY_REJECTED));
        assert!(
            reply.len() > 1,
            "a version 3 rejection carries a bounded reason, not one byte"
        );

        let (kind, reply) = read_frame(&mut submit_peer)
            .expect("read the submission reply")
            .expect("submission reply frame");
        assert_eq!(
            kind, KIND_SUBMISSION_V3,
            "the render peer reads its own kind 5 reply"
        );
        let reply = wire::decode_reply(&reply).expect("decode the submission reply");
        assert_eq!(reply.sequence, 1);
        assert_eq!(reply.status, ReplyStatus::Ok);

        drop(pipeline_peer);
        drop(submit_peer);
        let (pipeline, submission) = server.join().expect("concurrent server thread");
        pipeline.expect("the pipeline session ends cleanly");
        submission.expect("the submission session ends cleanly");
    }

    #[test]
    fn authenticated_peer_can_idle_before_submission() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096))
            .with_io_timeout(Duration::from_millis(50)));
        let mut client = connect(&server);
        authenticate(&mut client);
        thread::sleep(Duration::from_millis(150));
        write_frame(&mut client, KIND_REGISTER, &registration(ALLOCATION_ID, BYTES as u64)).unwrap();
        expect_ack(&mut client, true);
        write_frame(&mut client, KIND_SUBMISSION_V3,
            &v3_envelope(&v3_submission(1, None, full_binding(BYTES as u64)))).unwrap();
        let (kind, reply) = read_frame(&mut client).unwrap().unwrap();
        assert_eq!(kind, KIND_SUBMISSION_V3);
        assert_eq!(wire::decode_reply(&reply).unwrap().status, ReplyStatus::Ok);
        drop(client);
        assert_eq!(server.handle.join().unwrap().0.unwrap().submissions, 1);
    }

    #[test]
    fn authenticated_partial_frame_still_times_out() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096))
            .with_io_timeout(Duration::from_millis(50)));
        let mut client = connect(&server);
        authenticate(&mut client);
        client.write_all(&[KIND_SUBMISSION]).unwrap();
        assert!(matches!(server.handle.join().unwrap().0, Err(HostError::Io(error))
            if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)));
    }

    #[test]
    fn idle_peer_hits_bounded_read_timeout() {
        let dir = TestDir::new();
        let host = host(&dir, StubExecutor::new(4096)).with_io_timeout(Duration::from_millis(50));
        let server = start(host);
        let client = connect(&server);
        let (result, _host) = server.handle.join().expect("server thread");
        drop(client);
        match result {
            Err(HostError::Io(error)) => assert!(
                matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ),
                "unexpected timeout error: {error:?}"
            ),
            other => panic!("expected a bounded timeout, got {other:?}"),
        }
    }

    #[test]
    fn v3_envelope_rejects_hostile_frames_without_panicking() {
        let valid = v3_submission(1, None, full_binding(BYTES as u64));
        let payload = v3_envelope(&valid);
        assert!(decode_v3_request(&payload).is_ok());

        // Unknown envelope version.
        let mut wrong_version = payload.clone();
        wrong_version[4..6].copy_from_slice(&(PROTOCOL_VERSION_V3 + 1).to_le_bytes());
        assert_rejected_with_reason(&decode_v3_request(&wrong_version), 1, "version");

        // Nonzero reserved word.
        let mut reserved = payload.clone();
        reserved[10..12].copy_from_slice(&1u16.to_le_bytes());
        assert_rejected_with_reason(&decode_v3_request(&reserved), 1, "reserved");

        // Truncated body, declared length unchanged.
        let truncated = &payload[..payload.len() - 1];
        assert_rejected_with_reason(&decode_v3_request(truncated), 1, "carries");

        // Trailing byte after the declared submission.
        let mut trailing = payload.clone();
        trailing.push(0);
        assert_rejected_with_reason(&decode_v3_request(&trailing), 1, "carries");

        // Oversized declared submission length.
        let mut oversized = payload.clone();
        oversized[12..16].copy_from_slice(&((MAX_SUBMISSION_V3_LEN as u32) + 1).to_le_bytes());
        assert_rejected_with_reason(&decode_v3_request(&oversized), 1, "limit");

        // Unknown inner codec version.
        let mut inner_version = payload.clone();
        inner_version[V3_REQUEST_HEADER_LEN + 4..V3_REQUEST_HEADER_LEN + 6]
            .copy_from_slice(&(PROTOCOL_VERSION_V3 + 1).to_le_bytes());
        assert_rejected_with_reason(&decode_v3_request(&inner_version), 1, "unsupported");

        // Short envelope: no recoverable sequence.
        assert_eq!(
            decode_v3_request(&payload[..V3_REQUEST_HEADER_LEN - 1]),
            Err(V3RequestError::Unsequenced)
        );
        // Wrong magic: no recoverable sequence.
        let mut wrong_magic = payload.clone();
        wrong_magic[0] ^= 0xff;
        assert_eq!(
            decode_v3_request(&wrong_magic),
            Err(V3RequestError::Unsequenced)
        );
        // Zero sequence: not reply-correlatable.
        let mut zero_sequence = payload.clone();
        zero_sequence[6..10].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            decode_v3_request(&zero_sequence),
            Err(V3RequestError::Unsequenced)
        );
    }

    /// One plan entry a guest records for a title root CBV at slot 0.
    fn root_view_plan() -> Vec<crate::root_arguments::RootPlanEntry> {
        vec![crate::root_arguments::RootPlanEntry {
            root_parameter: 0,
            space: victory_shader::emit::ROOT_CBV_SPACE as u16,
            kind: crate::root_arguments::PlanArgumentKind::RootView,
            register: 0,
            offset: 0,
            size: 16,
        }]
    }

    /// A request with a plan section decodes the same submission and keeps the
    /// plan; the plan never enters the declared submission length.
    #[test]
    fn a_version_three_request_decodes_its_root_argument_plan() {
        let submission = v3_submission(7, None, full_binding(BYTES as u64));
        let frame =
            crate::wire_v3::encode_submission_v3(&submission).expect("encode v3 submission");
        let plan =
            crate::root_arguments::encode_root_plan(&root_view_plan()).expect("the plan encodes");
        let payload = v3_envelope_with_plan(7, &frame, Some(&plan));

        // The declared length still names exactly the submission.
        assert_eq!(
            read_u32(&payload, 12) as usize,
            frame.len(),
            "the plan section must not be counted inside the submission"
        );
        let decoded = decode_v3_request(&payload).expect("the request decodes");
        assert_eq!(decoded.submission, submission);
        let plan = decoded.plan.expect("the plan survived the envelope");
        assert_eq!(plan.len(), 1);
        assert_eq!(plan.entry(0).expect("title slot 0").register, 0);
    }

    /// The envelope this host decoded before the plan section existed decodes
    /// exactly as it did: same submission, no plan.
    #[test]
    fn a_request_without_a_plan_section_decodes_exactly_as_before() {
        let submission = v3_submission(8, None, full_binding(BYTES as u64));
        let payload = v3_envelope(&submission);
        let decoded = decode_v3_request(&payload).expect("the request decodes");
        assert_eq!(decoded.submission, submission);
        assert!(decoded.plan.is_none());
    }

    /// A malformed plan section is refused by name, never read as a shorter
    /// plan or folded into the submission.
    #[test]
    fn malformed_root_argument_sections_are_refused_by_name() {
        let submission = v3_submission(9, None, full_binding(BYTES as u64));
        let frame =
            crate::wire_v3::encode_submission_v3(&submission).expect("encode v3 submission");
        let plan =
            crate::root_arguments::encode_root_plan(&root_view_plan()).expect("the plan encodes");

        // A plan length prefix split across fewer than four bytes.
        let mut short_prefix = v3_envelope_with_plan(9, &frame, Some(&plan));
        short_prefix.truncate(V3_REQUEST_HEADER_LEN + frame.len() + 3);
        assert_rejected_with_reason(&decode_v3_request(&short_prefix), 9, "carries");

        // A present section that declares no plan at all.
        let mut empty_section = v3_envelope_with_plan(9, &frame, Some(&plan));
        let prefix_at = V3_REQUEST_HEADER_LEN + frame.len();
        empty_section[prefix_at..prefix_at + 4].copy_from_slice(&0u32.to_le_bytes());
        empty_section.truncate(prefix_at + 4);
        assert_rejected_with_reason(&decode_v3_request(&empty_section), 9, "empty");

        // A declared plan length longer than the bytes carried.
        let mut truncated_plan = v3_envelope_with_plan(9, &frame, Some(&plan));
        truncated_plan[prefix_at..prefix_at + 4]
            .copy_from_slice(&((plan.len() as u32) + 4).to_le_bytes());
        assert_rejected_with_reason(&decode_v3_request(&truncated_plan), 9, "fewer");

        // Bytes after the declared plan.
        let mut trailing = v3_envelope_with_plan(9, &frame, Some(&plan));
        trailing.push(0);
        assert_rejected_with_reason(&decode_v3_request(&trailing), 9, "after the");

        // A plan over the host's bound.
        let mut oversized_plan = v3_envelope_with_plan(9, &frame, Some(&plan));
        oversized_plan[prefix_at..prefix_at + 4].copy_from_slice(
            &((crate::root_arguments::MAX_ROOT_PLAN_LEN as u32) + 1).to_le_bytes(),
        );
        assert_rejected_with_reason(&decode_v3_request(&oversized_plan), 9, "limit");

        // A plan whose own magic is wrong.
        let mut bad_magic_plan = plan.clone();
        bad_magic_plan[0] = b'X';
        let payload = v3_envelope_with_plan(9, &frame, Some(&bad_magic_plan));
        assert_rejected_with_reason(&decode_v3_request(&payload), 9, "VRAB");

        // A plan version this host does not know.
        let mut bad_version_plan = plan;
        bad_version_plan[4] = 9;
        let payload = v3_envelope_with_plan(9, &frame, Some(&bad_version_plan));
        assert_rejected_with_reason(&decode_v3_request(&payload), 9, "version 9");
    }

    /// The plan reaches the executor beside the submission it belongs to, and a
    /// submission without a section reaches it with no plan.
    #[test]
    fn a_root_argument_plan_reaches_the_executor() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let planned = v3_submission(1, None, full_binding(BYTES as u64));
        let frame = crate::wire_v3::encode_submission_v3(&planned).expect("encode");
        let plan =
            crate::root_arguments::encode_root_plan(&root_view_plan()).expect("plan encodes");
        let reply =
            roundtrip_v3_payload(&mut client, &v3_envelope_with_plan(1, &frame, Some(&plan)))
                .without_reason();
        assert_eq!(
            reply,
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );

        let unplanned = v3_submission(2, None, full_binding(BYTES as u64));
        let reply = roundtrip_v3(&mut client, &unplanned);
        assert_eq!(
            reply,
            Reply {
                sequence: 2,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert_eq!(state.v3_executions, 2);
        assert_eq!(state.v3_plans.len(), 2);
        assert_eq!(state.v3_plans[0], root_view_plan());
        assert!(
            state.v3_plans[1].is_empty(),
            "a submission without a section hands the executor no plan"
        );
    }

    #[test]
    fn v3_roundtrip_executes_and_refuses_replay() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let identity = list_identity(31, 1);
        let first = v3_submission(1, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &first),
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );
        let replay = v3_submission(2, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &replay),
            Reply {
                sequence: 2,
                status: ReplyStatus::AlreadyExecuted,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert_eq!(
            result.expect("session succeeds"),
            SessionSummary {
                submissions: 2,
                allocations: 1,
                bytes_mapped: BYTES as u64,
                shader_translations: 0,
            }
        );
        let state = host.executor.state();
        assert_eq!(
            state.v3_submissions,
            vec![first],
            "replay reached the executor"
        );
        assert_eq!(state.v3_executions, 1, "replay executed GPU work");
    }

    #[test]
    fn v3_mixed_descriptor_table_round_trips_through_the_host() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);
        // id 0x21, generation 1, RGBA16Float 2560x1440: the fixture's texture.
        write_frame(
            &mut client,
            KIND_TEXTURE_REG,
            &texture_registration_payload(9),
        )
        .expect("send texture register");
        expect_ack(&mut client, true);

        let table = crate::wire_v3::DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: crate::wire_v3::DescriptorKind::Srv,
            bindings: vec![
                DescriptorTableEntryV3::Buffer(full_binding(BYTES as u64)),
                DescriptorTableEntryV3::Texture(0x21),
            ],
        };
        let submission = SubmissionV3 {
            sequence: 1,
            list: None,
            commands: vec![CommandV3::SetDescriptorTable(table.clone())],
        };
        // The guest encodes the mixed table; the host decodes the same bytes
        // and validates every entry against its live registries.
        assert_eq!(
            roundtrip_v3(&mut client, &submission),
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert_eq!(
            state.v3_submissions,
            vec![submission],
            "the mixed table reached the executor with both entries intact"
        );
        match &state.v3_submissions[0].commands[0] {
            CommandV3::SetDescriptorTable(recorded) => {
                assert_eq!(recorded.bindings, table.bindings);
                assert_eq!(recorded.kind, table.kind);
            }
            other => panic!("expected the descriptor table, got {other:?}"),
        }
    }

    #[test]
    fn v3_submission_publishes_shared_completion_fence() {
        use crate::fence_page::FENCE_PAGE_LEN;

        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let fence_path = dir.0.join(FENCE_PAGE_FILE_NAME);
        // The launcher owns the page file; the host maps it on registration.
        let launcher_page = FencePageMapping::create(&fence_path).expect("create fence page");
        assert_eq!(launcher_page.page().completed(), 0);

        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);
        write_frame(
            &mut client,
            KIND_FENCE_PAGE,
            &(FENCE_PAGE_LEN as u64).to_le_bytes(),
        )
        .expect("send fence page registration");
        expect_ack(&mut client, true);

        // A second, independent mapping of the same file is the guest's view.
        let guest_page = FencePageMapping::open(&fence_path).expect("open shared fence page");
        assert_eq!(
            guest_page.page().epoch(),
            1,
            "registration must start a new session epoch"
        );

        let identity = list_identity(41, 1);
        let first = v3_submission(1, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &first),
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );
        assert_eq!(guest_page.page().completed(), 1);
        assert_eq!(guest_page.page().submitted(), 1);
        assert!(!guest_page.page().now_pending());

        // A replay is refused and must not advance or lower the fence.
        let replay = v3_submission(2, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &replay),
            Reply {
                sequence: 2,
                status: ReplyStatus::AlreadyExecuted,
            }
        );
        assert_eq!(
            guest_page.page().completed(),
            1,
            "replay advanced the completion fence"
        );
        assert_eq!(guest_page.page().submitted(), 1);

        // A validation refusal never reaches the executor and is not published.
        let unknown = v3_submission(
            3,
            None,
            BufferBinding {
                allocation_id: ALLOCATION_ID + 1,
                generation: BASE_GENERATION,
                offset: 0,
                length: BYTES as u64,
            },
        );
        assert_eq!(
            roundtrip_v3(&mut client, &unknown),
            Reply {
                sequence: 3,
                status: ReplyStatus::UnknownHandle,
            }
        );
        assert_eq!(guest_page.page().completed(), 1);
        assert_eq!(guest_page.page().submitted(), 1);

        // A later success publishes its own sequence.
        let later = v3_submission(4, None, full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &later),
            Reply {
                sequence: 4,
                status: ReplyStatus::Ok,
            }
        );
        assert_eq!(guest_page.page().completed(), 4);

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        assert_eq!(host.executor.state().v3_executions, 2);
    }

    #[test]
    fn v3_unknown_allocation_is_refused_and_leaves_identity_retryable() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let identity = list_identity(32, 1);
        let unknown = v3_submission(
            1,
            Some(identity),
            BufferBinding {
                allocation_id: ALLOCATION_ID + 1,
                generation: BASE_GENERATION,
                offset: 0,
                length: BYTES as u64,
            },
        );
        assert_eq!(
            roundtrip_v3(&mut client, &unknown),
            Reply {
                sequence: 1,
                status: ReplyStatus::UnknownHandle,
            }
        );

        // The refused identity was never claimed, so the corrected retry runs.
        let corrected = v3_submission(2, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &corrected),
            Reply {
                sequence: 2,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert_eq!(state.v3_submissions, vec![corrected]);
        assert_eq!(state.v3_executions, 1);
    }

    #[test]
    fn v3_stream_error_keeps_session_open_for_an_exact_retry() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let submission = v3_submission(1, None, full_binding(BYTES as u64));
        let mut frame = v3_envelope(&submission);
        frame[4..6].copy_from_slice(&(PROTOCOL_VERSION_V3 + 1).to_le_bytes());
        write_frame(&mut client, KIND_SUBMISSION_V3, &frame).expect("send bad version");
        let (kind, payload) = read_frame(&mut client)
            .expect("read rejection")
            .expect("rejection frame");
        assert_eq!(kind, KIND_SUBMISSION_V3);
        assert_eq!(
            wire::decode_reply(&payload).expect("decode rejection"),
            Reply {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            }
        );

        // The rejected frame did not advance the session sequence.
        assert_eq!(
            roundtrip_v3(&mut client, &submission),
            Reply {
                sequence: 1,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, _host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
    }

    #[test]
    fn v3_executor_refusal_is_an_explicit_reply_status() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().v3_not_supported = true;
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let submission = v3_submission(1, None, full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &submission),
            Reply {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            },
            "an unsupported v3 command must be a status, never a silent success"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let state = host.executor.state();
        assert!(state.v3_submissions.is_empty());
        assert_eq!(state.v3_executions, 0);
    }

    /// Every v3 error reply carries the executor's bounded text, including the
    /// 256-byte ceiling and a UTF-8-truncated multi-byte reason.
    #[test]
    fn v3_error_reply_reason_roundtrips_bounded_text() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        let exact = "a".repeat(256);
        let long = "b".repeat(300);
        let unicode = "é".repeat(200);
        executor.state().v3_failure_reasons = vec![
            "target texture 640x360 was refused".to_string(),
            exact,
            long,
            unicode,
        ];
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        for (sequence, expected_prefix) in [
            (
                1u32,
                "Metal execution failed: internal Metal error: target texture",
            ),
            (2, "Metal execution failed: internal Metal error: aaa"),
            (3, "Metal execution failed: internal Metal error: bbb"),
            (4, "Metal execution failed: internal Metal error: ééé"),
        ] {
            let detail = roundtrip_v3_detail(
                &mut client,
                &v3_submission(sequence, None, full_binding(BYTES as u64)),
            );
            assert_eq!(detail.sequence, sequence, "the reply echoes the sequence");
            assert_eq!(detail.status, ReplyStatus::ExecutionFailed);
            let reason = detail.reason.expect("every error reply carries a reason");
            assert!(
                reason.starts_with(expected_prefix),
                "unexpected reason: {reason}"
            );
            assert!(
                reason.len() <= crate::wire::MAX_REPLY_REASON_BYTES,
                "reason is {} bytes",
                reason.len()
            );
            assert!(reason.is_char_boundary(reason.len()));
            assert!(!reason.contains('\n'), "the reason must stay one line");
        }

        drop(client);
        let (result, _host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
    }

    /// A reason-carrying validation refusal leaves the sequence and ledger
    /// exactly as the status-only reply did: no claim is taken and the same
    /// list identity executes once under the next sequence.
    #[test]
    fn v3_reason_reply_leaves_session_state_unchanged() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let identity = list_identity(77, 1);
        let failed = v3_submission(
            1,
            Some(identity),
            BufferBinding {
                allocation_id: ALLOCATION_ID + 1,
                generation: BASE_GENERATION,
                offset: 0,
                length: BYTES as u64,
            },
        );
        let detail = roundtrip_v3_detail(&mut client, &failed);
        assert_eq!(detail.sequence, 1, "sequence echo is unchanged");
        assert_eq!(detail.status, ReplyStatus::UnknownHandle);
        assert!(
            detail.reason.as_deref().is_some_and(
                |reason| reason.contains("unregistered allocation, texture or sampler")
            ),
            "the host's validation text is carried"
        );

        // The refused submission took no ledger claim; the same list identity
        // executes once under sequence 2.
        let retried = v3_submission(2, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &retried),
            Reply {
                sequence: 2,
                status: ReplyStatus::Ok,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let stats = host.session_stats();
        assert_eq!(stats.submissions, 2);
        assert_eq!(stats.refused_submissions, 1);
        assert_eq!(host.executor.state().v3_executions, 1);
        assert_eq!(host.executor.state().v3_submissions, vec![retried]);
    }

    /// A framing rejection names the offending envelope/frame field, and a
    /// sequence mismatch names both the expected and the received sequence.
    #[test]
    fn v3_framing_rejection_reason_names_the_failure() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let submission = v3_submission(1, None, full_binding(BYTES as u64));
        let mut frame =
            crate::wire_v3::encode_submission_v3(&submission).expect("encode the frame to corrupt");
        // Frame header (20) + list block (12) is the first command's opcode.
        assert!(frame.len() >= 34, "encoded frame is too short");
        frame[32..34].copy_from_slice(&0x00FFu16.to_le_bytes());
        write_frame(
            &mut client,
            KIND_SUBMISSION_V3,
            &v3_envelope_from_frame(1, &frame),
        )
        .expect("send corrupt frame");

        let (kind, payload) = read_frame(&mut client)
            .expect("read rejection")
            .expect("rejection frame");
        assert_eq!(kind, KIND_SUBMISSION_V3);
        let detail = wire::decode_reply_with_reason(&payload).expect("decode rejection");
        assert_eq!(detail.sequence, 1);
        assert_eq!(detail.status, ReplyStatus::ExecutionFailed);
        assert!(
            detail
                .reason
                .as_deref()
                .is_some_and(|reason| reason.contains("unknown command opcode 255")),
            "unexpected framing reason: {:?}",
            detail.reason
        );

        drop(client);
        let (result, _host) = server.handle.join().expect("server thread");
        result.expect("the rejected frame leaves the session usable");
    }

    #[test]
    fn v3_sequence_mismatch_reply_carries_a_reason() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let out_of_order = v3_submission(2, None, full_binding(BYTES as u64));
        let detail = roundtrip_v3_detail(&mut client, &out_of_order);
        assert_eq!(detail.sequence, 2, "the reply echoes the received sequence");
        assert_eq!(detail.status, ReplyStatus::ExecutionFailed);
        assert!(
            detail
                .reason
                .as_deref()
                .is_some_and(|reason| reason.contains("expected 1, got 2")),
            "unexpected mismatch reason: {:?}",
            detail.reason
        );

        drop(client);
        let (result, _host) = server.handle.join().expect("server thread");
        assert!(matches!(result, Err(HostError::Protocol(_))));
    }

    /// Builds one kind 8 payload for the format-code tests.
    fn texture_registration_payload(format: u8) -> [u8; TEXTURE_REG_PAYLOAD_LEN] {
        let mut payload = [0u8; TEXTURE_REG_PAYLOAD_LEN];
        payload[0..8].copy_from_slice(&0x21u64.to_le_bytes()); // id
        payload[8..12].copy_from_slice(&1u32.to_le_bytes()); // generation
        payload[12] = 1; // 2D
        payload[13] = format;
        payload[14] = 1; // colour attachment
        payload[15] = 1; // sample count
        payload[16..20].copy_from_slice(&2560u32.to_le_bytes());
        payload[20..24].copy_from_slice(&1440u32.to_le_bytes());
        payload[24..28].copy_from_slice(&1u32.to_le_bytes()); // depth
        payload[28..30].copy_from_slice(&1u16.to_le_bytes()); // mip levels
        payload[30..32].copy_from_slice(&1u16.to_le_bytes()); // array layers
        payload
    }

    /// The extended payload advertises the reason extension and decodes with
    /// the same descriptor as the classic shape.
    #[test]
    fn the_extended_texture_payload_requests_a_reason() {
        let classic = texture_registration_payload(9);
        let mut extended = [0u8; TEXTURE_REG_PAYLOAD_LEN_V2];
        extended[..TEXTURE_REG_PAYLOAD_LEN].copy_from_slice(&classic);
        extended[TEXTURE_REG_PAYLOAD_LEN] = TEXTURE_REG_WANT_REASON;

        let request = decode_texture_request(&extended).expect("extended payload decodes");
        assert!(request.wants_reason);
        assert_eq!(request.id, 0x21);
        assert_eq!(request.desc, decode_texture_request(&classic).unwrap().desc);

        extended[TEXTURE_REG_PAYLOAD_LEN] = 0;
        assert!(!decode_texture_request(&extended).unwrap().wants_reason);
    }

    /// A host refusal puts the executor's exact reason on the wire, after the
    /// status byte, only for a guest that advertised the extension.
    #[test]
    fn a_texture_refusal_returns_the_executor_reason_on_the_wire() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        let classic = texture_registration_payload(9);
        let mut payload = vec![0u8; TEXTURE_REG_PAYLOAD_LEN_V2];
        payload[..TEXTURE_REG_PAYLOAD_LEN].copy_from_slice(&classic);
        payload[TEXTURE_REG_PAYLOAD_LEN] = TEXTURE_REG_WANT_REASON;
        write_frame(&mut client, KIND_TEXTURE_REG, &classic).expect("send classic register");
        expect_ack(&mut client, true);
        write_frame(&mut client, KIND_TEXTURE_REG, &payload).expect("send extended register");

        let (kind, body) = read_frame(&mut client)
            .expect("read ack")
            .expect("an ack frame");
        assert_eq!(kind, KIND_ACK);
        assert_eq!(body[0], REGISTRATION_REJECTED);
        let len = usize::from(u16::from_le_bytes([body[1], body[2]]));
        let reason = std::str::from_utf8(&body[3..3 + len]).expect("utf8 reason");
        assert!(
            reason.contains("already registered in this session"),
            "the host's reason reaches the guest: {reason}"
        );
    }

    /// The classic one-byte request keeps the one-byte reply, so an older guest
    /// never sees an extension it cannot parse.
    #[test]
    fn a_classic_texture_request_keeps_the_one_byte_reply() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_TEXTURE_REG,
            &texture_registration_payload(9),
        )
        .expect("send classic register");
        expect_ack(&mut client, true);
        write_frame(
            &mut client,
            KIND_TEXTURE_REG,
            &texture_registration_payload(9),
        )
        .expect("send the duplicate classic register");
        expect_ack(&mut client, false);
    }

    /// Guest kind 8 code 9 is the title's FP16 present target: the host
    /// decodes it to `TextureFormat::Rgba16Float`, whose Metal pixel format is
    /// `MTLPixelFormatRGBA16Float` (115), and accepts the 2560x1440 descriptor.
    #[test]
    fn host_code_9_is_an_rgba16_float_present_target() {
        assert_eq!(
            texture_format_from_code(9),
            Some(TextureFormat::Rgba16Float)
        );
        assert_eq!(TextureFormat::Rgba16Float.mtl_pixel_format(), 115);
        assert!(!TextureFormat::Rgba16Float.is_depth_stencil());
        assert!(!TextureFormat::Rgba16Float.is_block_compressed());
        assert!(TextureFormat::Rgba16Float.is_color_render_target());

        let request = decode_texture_request(&texture_registration_payload(9))
            .expect("a 2560x1440 RGBA16Float colour target is a valid registration");
        assert_eq!(request.desc.format, TextureFormat::Rgba16Float);
        assert_eq!((request.desc.width, request.desc.height), (2560, 1440));
    }

    /// Guest kind 8 codes 10 and 11 are the integer storage/colour targets:
    /// R32_UINT -> `TextureFormat::R32Uint` (`MTLPixelFormatR32Uint`, 53) and
    /// R32_SINT -> `TextureFormat::R32Sint` (`MTLPixelFormatR32Sint`, 54).
    /// A 1280x720 registration (the Boot #2b target) decodes to a descriptor
    /// the registry accepts, with the storage/colour usage widened so a UAV
    /// write and an RTV are both legal.
    #[test]
    fn host_codes_10_and_11_are_r32_storage_colour_targets() {
        for (host_code, format, mtl) in [
            (10u8, TextureFormat::R32Uint, 53usize),
            (11u8, TextureFormat::R32Sint, 54usize),
        ] {
            assert_eq!(texture_format_from_code(host_code), Some(format));
            assert_eq!(format.mtl_pixel_format(), mtl);
            assert!(!format.is_depth_stencil());
            assert!(!format.is_block_compressed());
            assert!(format.is_color_render_target());

            // Usage 1 is what the guest computes for a UAV target (flags 0x4).
            let mut payload = texture_registration_payload(host_code);
            payload[14] = 1; // colour attachment
            payload[16..20].copy_from_slice(&1280u32.to_le_bytes());
            payload[20..24].copy_from_slice(&720u32.to_le_bytes());
            let request = decode_texture_request(&payload)
                .expect("a 1280x720 R32 target is a valid registration");
            assert_eq!(request.desc.format, format);
            assert_eq!((request.desc.width, request.desc.height), (1280, 720));
            assert!(request.desc.usage.shader_read);
            assert!(request.desc.usage.shader_write);
            assert!(request.desc.usage.render_target);
            assert!(
                request.desc.validate().is_ok(),
                "the descriptor is accepted"
            );
        }
    }

    /// A storage-usage registration for R32_UINT is accepted too and also
    /// carries the colour-attachment bit, so the same host texture can back a
    /// UAV and an RTV.
    #[test]
    fn an_r32_uint_storage_usage_is_accepted() {
        let mut payload = texture_registration_payload(10);
        payload[14] = 3; // storage
        payload[16..20].copy_from_slice(&1280u32.to_le_bytes());
        payload[20..24].copy_from_slice(&720u32.to_le_bytes());
        let request =
            decode_texture_request(&payload).expect("a 1280x720 R32_UINT storage target decodes");
        assert_eq!(request.desc.format, TextureFormat::R32Uint);
        assert!(request.desc.usage.shader_write);
        assert!(request.desc.usage.render_target);
        assert!(request.desc.validate().is_ok());
    }

    /// A 3D integer storage target keeps its shader-write bit but must not
    /// claim render-target use: Metal cannot bind a 3D colour/depth
    /// attachment, and the host's descriptor validation refuses that claim
    /// (Boot #24's 8x8x40 UAV volumes).
    #[test]
    fn a_3d_storage_usage_does_not_claim_a_render_target() {
        let mut payload = texture_registration_payload(10);
        payload[12] = 5; // D3
        payload[14] = 3; // storage
        payload[16..20].copy_from_slice(&8u32.to_le_bytes());
        payload[20..24].copy_from_slice(&8u32.to_le_bytes());
        payload[24..28].copy_from_slice(&40u32.to_le_bytes());
        let request =
            decode_texture_request(&payload).expect("an 8x8x40 R32_UINT storage volume decodes");
        assert!(request.desc.usage.shader_write);
        assert!(!request.desc.usage.render_target);
        assert!(
            request.desc.validate().is_ok(),
            "the volume descriptor is accepted"
        );
    }

    /// ADR-033: every canonical table row is decodable by its kind 8 wire code,
    /// so the host no longer keeps a second partial format map. Codes the table
    /// does not own stay refused with no default substitution.
    #[test]
    fn host_wire_codes_follow_the_canonical_table() {
        for format in TextureFormat::ALL {
            let code = format.wire_code();
            assert_eq!(
                texture_format_from_code(code),
                Some(format),
                "wire code {code} ({})",
                format.name()
            );
        }
        for code in 0..=u8::MAX {
            let mapped = texture_format_from_code(code);
            assert_eq!(
                mapped.is_some(),
                TextureFormat::from_wire_code(code).is_some(),
                "code {code}"
            );
            if mapped.is_none() {
                assert!(decode_texture_request(&texture_registration_payload(code)).is_none());
            }
        }
    }

    /// Boot #3: the 640x360 UAV+RT target the title stopped on is DXGI 62
    /// (`R8_UINT`, Metal `R8Uint` 13). Its kind 8 wire code decodes, and the
    /// integer widening makes one host texture legal as a UAV write and an RTV.
    #[test]
    fn the_640x360_r8_uint_target_registers() {
        let format = TextureFormat::from_dxgi(62).expect("DXGI 62 is mapped");
        assert_eq!(format, TextureFormat::R8Uint);
        assert_eq!(format.mtl_pixel_format(), 13);
        let code = format.wire_code();
        assert_eq!(texture_format_from_code(code), Some(format));

        let mut payload = texture_registration_payload(code);
        payload[14] = 1; // colour attachment
        payload[16..20].copy_from_slice(&640u32.to_le_bytes());
        payload[20..24].copy_from_slice(&360u32.to_le_bytes());
        let request = decode_texture_request(&payload)
            .expect("a 640x360 R8_UINT UAV+RT target is a valid registration");
        assert_eq!(request.desc.format, format);
        assert_eq!((request.desc.width, request.desc.height), (640, 360));
        assert!(request.desc.usage.shader_read);
        assert!(request.desc.usage.shader_write);
        assert!(request.desc.usage.render_target);
        assert!(
            request.desc.validate().is_ok(),
            "the descriptor is accepted"
        );
    }

    /// A GPU `ExecutionFailed` is a per-submission refusal, not a protocol
    /// error: the reason is recorded, the refusal counter advances, and the
    /// same session accepts the next submission.
    #[test]
    fn v3_execution_failure_is_recorded_and_the_session_continues() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().v3_fail_once = true;
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let first = v3_submission(1, None, full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &first),
            Reply {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            },
            "a GPU fault is still an ExecutionFailed reply"
        );

        // The session loop must still be open: submission 2 is accepted.
        let second = v3_submission(2, None, full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &second),
            Reply {
                sequence: 2,
                status: ReplyStatus::Ok,
            },
            "a GPU refusal must not end the session"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("the session ends cleanly, not fatally");
        let stats = host.session_stats();
        assert_eq!(stats.submissions, 2);
        assert_eq!(stats.refused_submissions, 1);
        let last_error = stats.last_error.expect("the GPU reason is recorded");
        assert!(
            last_error.contains("synthetic out-of-bounds write"),
            "unexpected reason: {last_error}"
        );
        assert!(last_error.len() <= crate::macos::device::MAX_GPU_REASON_BYTES);
    }

    /// A sequence mismatch is a protocol error: the guest gets a status, the
    /// refusal is recorded, and the session closes non-zero.
    #[test]
    fn v3_sequence_mismatch_ends_the_session_as_a_protocol_error() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        // The host expects sequence 1.
        let out_of_order = v3_submission(2, None, full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &out_of_order),
            Reply {
                sequence: 2,
                status: ReplyStatus::ExecutionFailed,
            }
        );
        assert_eq!(read_frame(&mut client).expect("read close"), None);

        let (result, host) = server.handle.join().expect("server thread");
        assert!(
            matches!(result, Err(HostError::Protocol(_))),
            "a protocol error must end the session"
        );
        let stats = host.session_stats();
        assert_eq!(stats.submissions, 1);
        assert_eq!(stats.refused_submissions, 1);
        let last_error = stats.last_error.expect("the protocol reason is recorded");
        assert!(
            last_error.contains("sequence mismatch"),
            "unexpected reason: {last_error}"
        );
    }

    // ---- ADR-038: host-owned DXIL translation (version 3 frame) ----

    use crate::compiler_pool::PoolConfig;

    /// One fake `victory-irconverter --stdio` worker: it answers `VMRES2` with a
    /// deterministic metallib and a reflection naming the request's entry point.
    fn write_host_worker(dir: &TestDir) -> PathBuf {
        let path = dir.0.join("host-worker.sh");
        let script = r#"#!/bin/sh
set -u
while IFS=' ' read -r magic seq id stage entry_len dxil_len; do
    [ "$magic" = "VMJOB" ] || exit 3
    scratch="${TMPDIR:-/tmp}/victory-host-stage-$$"
    dd bs=1 count="$entry_len" of="$scratch.entry" 2>/dev/null
    dd bs=1 count="$dxil_len" of="$scratch.dxil" 2>/dev/null
    entry=$(cat "$scratch.entry")
    metallib="MTLB:$entry"
    if [ "$entry" = "empty_reflection" ]; then
        reflection=""
    else
        reflection="{\"EntryPoint\":\"$entry\",\"ShaderType\":\"Unknown\",\"TopLevelArgumentBuffer\":[]}"
    fi
    printf 'VMRES2 %s %s 0 %s %s\n' "$seq" "$id" "${#metallib}" "${#reflection}"
    printf '%s' "$metallib"
    printf '%s' "$reflection"
    rm -f "$scratch.entry" "$scratch.dxil"
done
exit 0
"#;
        std::fs::write(&path, script).expect("write host worker");
        let mut permissions = std::fs::metadata(&path).expect("stat worker").permissions();
        use std::os::unix::fs::PermissionsExt;
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).expect("chmod worker");
        path
    }

    fn host_translation_pool(dir: &TestDir) -> Arc<CompilerPool> {
        let program = write_host_worker(dir);
        Arc::new(CompilerPool::new(
            PoolConfig {
                workers: 2,
                queue_depth: 8,
                job_timeout: Duration::from_secs(10),
                cache_dir: None,
                converter_version: "victory-metal-test/host-translate/1".to_string(),
            },
            Some(program),
        ))
    }

    /// The exact share-relative name a stage's blake3 hash produces.
    fn stage_name(dxil: &[u8]) -> String {
        format!("stages/{}.bin", blake3::hash(dxil).to_hex())
    }

    fn write_stage(dir: &TestDir, dxil: &[u8]) -> String {
        let name = stage_name(dxil);
        let path = dir.0.join(&name);
        std::fs::create_dir_all(path.parent().expect("stage parent")).expect("create stages dir");
        std::fs::write(&path, dxil).expect("write stage");
        name
    }

    /// The exact version 3 frame the guest builds.
    fn pipeline_request_v3(
        kind: u8,
        stages: &[(u8, &str, &str)],
        state: &[u8],
        root: Option<&str>,
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&PIPELINE_FRAME_MAGIC_V3);
        payload.push(PIPELINE_FRAME_VERSION_V3);
        payload.push(kind);
        payload.push(stages.len() as u8);
        payload.push(0);
        payload.extend_from_slice(&(state.len() as u32).to_le_bytes());
        let root = root.unwrap_or_default();
        payload.extend_from_slice(&(root.len() as u16).to_le_bytes());
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        for (stage, file, entry) in stages {
            payload.push(*stage);
            payload.extend_from_slice(&(file.len() as u16).to_le_bytes());
            payload.extend_from_slice(file.as_bytes());
            payload.extend_from_slice(&(entry.len() as u16).to_le_bytes());
            payload.extend_from_slice(entry.as_bytes());
        }
        payload.extend_from_slice(state);
        payload.extend_from_slice(root.as_bytes());
        payload
    }

    /// Sends one kind 4 frame and decodes a version 3 reply (status, id, reason).
    fn send_v3_pipeline(
        client: &mut TcpStream,
        payload: &[u8],
    ) -> (u8, Option<u64>, Option<String>) {
        write_frame(client, KIND_PIPELINE, payload).expect("send v3 pipeline");
        let (kind, reply) = read_frame(client)
            .expect("read v3 pipeline reply")
            .expect("v3 pipeline reply frame");
        assert_eq!(kind, KIND_PIPELINE_REPLY);
        match reply.first().copied() {
            Some(PIPELINE_REPLY_OK) => {
                assert_eq!(reply.len(), PIPELINE_REPLY_OK_LEN);
                let id = u64::from_le_bytes(reply[1..].try_into().expect("eight bytes"));
                (PIPELINE_REPLY_OK, Some(id), None)
            }
            Some(PIPELINE_REPLY_REJECTED) => {
                if reply.len() == 1 {
                    return (PIPELINE_REPLY_REJECTED, None, None);
                }
                let reason_len = usize::from(u16::from_le_bytes([reply[1], reply[2]]));
                assert_eq!(reply.len(), 3 + reason_len);
                let reason = String::from_utf8(reply[3..].to_vec()).expect("utf8 reason");
                assert!(reason.len() <= MAX_PIPELINE_REJECTION_REASON);
                (PIPELINE_REPLY_REJECTED, None, Some(reason))
            }
            other => panic!("unexpected v3 pipeline reply: {other:?} / {reply:?}"),
        }
    }

    #[test]
    fn version_1_and_version_2_pipeline_frames_still_decode() {
        let v1 = pipeline_request(7, "vm_entry");
        assert!(matches!(
            decode_pipeline_request(&v1),
            Some(PipelineRequest::V1 { ticket: 7, .. })
        ));
        let v2 = pipeline_request_v2(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, 1, "vs_main"),
                (PIPELINE_STAGE_PIXEL, 2, "ps_main"),
            ],
            &graphics_state(),
            &abi_container(&[(PIPELINE_STAGE_VERTEX, VERTEX_REFLECTION)]),
            b"{}",
        );
        assert!(matches!(
            decode_pipeline_request(&v2),
            Some(PipelineRequest::V2(_))
        ));
    }

    #[test]
    fn a_version_3_frame_host_translates_and_registers_a_pipeline() {
        let dir = TestDir::new();
        let vertex = b"vertex-dxil-for-host-translation";
        let pixel = b"pixel-dxil-for-host-translation";
        let vertex_name = write_stage(&dir, vertex);
        let pixel_name = write_stage(&dir, pixel);
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let request = pipeline_request_v3(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, vertex_name.as_str(), "vs_main"),
                (PIPELINE_STAGE_PIXEL, pixel_name.as_str(), "ps_main"),
            ],
            &graphics_state(),
            None,
        );
        let (status, id, reason) = send_v3_pipeline(&mut client, &request);
        assert_eq!(status, PIPELINE_REPLY_OK, "reason: {reason:?}");
        let id = id.expect("registered pipeline id");
        assert_ne!(
            id, 0,
            "a successful version 3 registration returns a real id"
        );
        assert!(reason.is_none());

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert!(result.is_ok(), "the session must stay healthy: {result:?}");
        let state = host.executor.state();
        assert_eq!(state.graphics_pipelines.len(), 1);
        let (_, stages, _, abi) = &state.graphics_pipelines[0];
        assert_eq!(stages[0].0, PIPELINE_STAGE_VERTEX);
        assert_eq!(stages[0].1, b"MTLB:vs_main");
        assert_eq!(stages[1].0, PIPELINE_STAGE_PIXEL);
        assert_eq!(stages[1].1, b"MTLB:ps_main");
        assert!(abi.vertex.is_some() && abi.fragment.is_some());
        drop(state);

        let stats = host.session_stats();
        assert_eq!(stats.host_pipeline_translations_ok, 1);
        assert_eq!(stats.host_pipeline_translations_refused, 0);
        assert_eq!(stats.host_translated_stages[0], 1, "vertex stage counted");
        assert_eq!(stats.host_translated_stages[1], 1, "pixel stage counted");
        assert_eq!(stats.pool_status, "ready");
    }

    #[test]
    fn a_malformed_version_3_frame_is_rejected_with_no_gpu_work() {
        let dir = TestDir::new();
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        // Stage name is not the 75-byte share-relative grammar.
        let mut request = pipeline_request_v3(
            PIPELINE_KIND_GRAPHICS,
            &[
                (PIPELINE_STAGE_VERTEX, "stages/not-a-hash.bin", "vs_main"),
                (
                    PIPELINE_STAGE_PIXEL,
                    "stages/also-not-a-hash.bin",
                    "ps_main",
                ),
            ],
            &graphics_state(),
            None,
        );
        // A trailing byte makes even a decodable header malformed.
        request.push(0x7f);
        let (status, id, reason) = send_v3_pipeline(&mut client, &request);
        assert_eq!(status, PIPELINE_REPLY_REJECTED);
        assert!(id.is_none());
        assert!(reason.is_some());

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert!(result.is_ok());
        assert!(host.executor.state().graphics_pipelines.is_empty());
        assert_eq!(host.session_stats().host_pipeline_translations_ok, 0);
        assert_eq!(host.session_stats().host_pipeline_translations_refused, 1);
    }

    #[test]
    fn version_3_stage_names_that_escape_the_share_dir_are_rejected() {
        let dir = TestDir::new();
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let hash = "a".repeat(64);
        // Absolute path, parent traversal and backslash all fail the grammar
        // before any file is opened.
        for bad in [
            format!("/stages/{hash}.bin"),
            format!("stages/../{hash}.bin"),
            format!("stages\\{hash}.bin"),
        ] {
            let request = pipeline_request_v3(
                PIPELINE_KIND_COMPUTE,
                &[(PIPELINE_STAGE_COMPUTE, bad.as_str(), "main")],
                &[],
                None,
            );
            let (status, _, _) = send_v3_pipeline(&mut client, &request);
            assert_eq!(status, PIPELINE_REPLY_REJECTED, "accepted {bad}");
        }

        // A syntactically valid name whose final component is a symlink is
        // rejected by the O_NOFOLLOW open even though the target is a file.
        let outside = dir.0.join("outside.dxil");
        std::fs::write(&outside, b"dxil-outside").expect("write outside");
        let name = format!("stages/{hash}.bin");
        std::fs::create_dir_all(dir.0.join("stages")).expect("stages dir");
        let symlink = dir.0.join(&name);
        std::os::unix::fs::symlink(&outside, &symlink).expect("create symlink");
        let request = pipeline_request_v3(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, name.as_str(), "main")],
            &[],
            None,
        );
        let (status, _, reason) = send_v3_pipeline(&mut client, &request);
        assert_eq!(status, PIPELINE_REPLY_REJECTED);
        assert!(reason.is_some());

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert!(result.is_ok());
        assert!(host.executor.state().compute_pipelines.is_empty());
        assert_eq!(host.session_stats().host_pipeline_translations_ok, 0);
    }

    #[test]
    fn an_empty_converter_reflection_is_a_bounded_host_refusal() {
        let dir = TestDir::new();
        // The fake worker answers with an empty reflection for this entry, which
        // `compile_with_reflection` refuses as a protocol error.
        let name = write_stage(&dir, b"compute-dxil-empty-reflection");
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let request = pipeline_request_v3(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, name.as_str(), "empty_reflection")],
            &[],
            None,
        );
        let (status, id, reason) = send_v3_pipeline(&mut client, &request);
        // The pool refuses an empty reflection before the host can derive an
        // ABI; the host answers a bounded non-proprietary reason either way.
        assert_eq!(status, PIPELINE_REPLY_REJECTED);
        assert!(id.is_none());
        let reason = reason.expect("bounded refusal reason");
        assert!(reason.len() <= MAX_PIPELINE_REJECTION_REASON);
        assert!(
            !reason.contains('/'),
            "reason must not carry a path: {reason}"
        );
        assert!(
            !reason.contains("stages"),
            "reason must not name a file: {reason}"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert!(result.is_ok());
        assert!(host.executor.state().compute_pipelines.is_empty());
    }

    #[test]
    fn vp3_accepts_depth_only_mesh_with_optional_object() {
        let mesh = stage_name(b"mesh-fixture");
        let object = stage_name(b"object-fixture");
        for has_object in [false, true] {
            let mut stages = vec![(PIPELINE_STAGE_MESH, mesh.as_str(), "mesh")];
            if has_object {
                stages.push((PIPELINE_STAGE_OBJECT, object.as_str(), "object"));
            }
            let mut state = PipelineState {
                depth_format: Some(TextureFormat::Depth32Float),
                color_formats: vec![],
                fragment_entry: None,
                mesh_threadgroup: [32, 1, 1],
                object_threadgroup: [1, 1, 1],
                object_entry: has_object.then(|| "object".to_string()),
                ..PipelineState::default()
            };
            let encoded = state.encode(RegistryPipelineStage::Mesh);
            let payload = pipeline_request_v3(PIPELINE_KIND_MESH, &stages, &encoded, None);
            let Some(PipelineRequest::V3(request)) = decode_pipeline_request(&payload) else {
                panic!("mesh request must decode");
            };
            assert_eq!(validate_pipeline_v3(&request, &encoded), Ok(()));
            state.color_formats.push(TextureFormat::Rgba8Unorm);
            assert!(validate_pipeline_v3(&request, &state.encode(RegistryPipelineStage::Mesh)).is_err());
        }
    }

    /// Cycle 52: byte 7 bit 0 marks a prewarm registration; every other bit
    /// of the byte is still refused.
    #[test]
    fn v3_header_byte_seven_carries_only_the_speculative_flag() {
        let file = stage_name(b"speculative-flag");
        let mut payload = pipeline_request_v3(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, file.as_str(), "main")],
            &[],
            None,
        );
        let Some(PipelineRequest::V3(plain)) = decode_pipeline_request(&payload) else {
            panic!("an unflagged frame decodes");
        };
        assert!(!plain.speculative);
        payload[7] = PIPELINE_FLAG_SPECULATIVE;
        let Some(PipelineRequest::V3(flagged)) = decode_pipeline_request(&payload) else {
            panic!("a speculative frame decodes");
        };
        assert!(flagged.speculative);
        payload[7] = 2;
        assert!(decode_pipeline_request(&payload).is_none(), "unknown bits refuse");
    }

    /// Cycle 52: the opt-in translation-miss log names each non-cache
    /// translation and dumps its module once, so two boots can be diffed. A
    /// cache hit and a failed stage write nothing.
    #[test]
    fn the_translation_miss_log_names_only_non_cache_translations() {
        let dir = std::env::temp_dir().join(format!("victory-miss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch miss-log directory");
        // SAFETY: the suite runs with --test-threads=1 and no other test reads
        // or writes this variable.
        unsafe { std::env::set_var(MISS_LOG_ENV, &dir) };
        let stage = |stage: u8, entry: &str| PipelineStageFile {
            stage,
            file: "stages/x.bin".to_string(),
            entry: entry.to_string(),
        };
        let stages = vec![stage(1, "main"), stage(2, "ps"), stage(8, "cs")];
        let dxil = vec![b"aaaaaaaa".to_vec(), b"bbbb".to_vec(), b"cccc".to_vec()];
        let translated = |path| {
            Ok(crate::compiler_pool::CompiledShader {
                metallib: vec![1],
                reflection: vec![2],
                translation: path,
            })
        };
        let results = vec![
            translated(crate::compiler_pool::TranslationPath::Legacy),
            translated(crate::compiler_pool::TranslationPath::Cache),
            Err(PoolError::InvalidJob("the converter refused this stage")),
        ];
        note_translation_misses(&stages, &dxil, &results);
        unsafe { std::env::remove_var(MISS_LOG_ENV) };

        let log = std::fs::read_to_string(dir.join("misses.txt")).expect("the miss log exists");
        let lines: Vec<&str> = log.lines().collect();
        assert_eq!(lines.len(), 1, "one line per non-cache translation: {log:?}");
        let fields: Vec<&str> = lines[0].split(' ').collect();
        assert_eq!(&fields[..3], ["1", "main", "8"], "{}", lines[0]);
        assert_eq!(fields[3].len(), 64, "the line carries a blake3: {}", lines[0]);
        let dumped = dir.join(format!(
            "{}.dxil",
            blake3::hash(b"aaaaaaaa").to_hex()
        ));
        assert!(dumped.is_file(), "the module is dumped for a diff");
        assert_eq!(std::fs::read(&dumped).unwrap(), b"aaaaaaaa");
        assert!(
            !dir.join(format!("{}.dxil", blake3::hash(b"bbbb").to_hex())).exists(),
            "a cache hit is not a miss"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- ADR-067 regression: compute state is never validated as VPS1 ----

    /// The exact Boot #37 shape: a valid ADR-067 `VCTG` compute state is not a
    /// `VPS1` blob, and the old check refused the whole stage. Every compute
    /// state with no `VPS1` shape must validate; only a self-contradicting
    /// `VCTG` record is a named refusal.
    #[test]
    fn validate_pipeline_v3_accepts_compute_states_that_are_not_vps1() {
        let file = stage_name(b"compute-validate-state");
        let request = |state: &[u8]| {
            let payload = pipeline_request_v3(
                PIPELINE_KIND_COMPUTE,
                &[(PIPELINE_STAGE_COMPUTE, file.as_str(), "main")],
                state,
                None,
            );
            match decode_pipeline_request(&payload) {
                Some(PipelineRequest::V3(request)) => request,
                _ => panic!("the frame does not decode as a version 3 request"),
            }
        };

        assert!(validate_pipeline_v3(&request(&[]), &[]).is_ok(), "empty state");
        let threadgroup = crate::macos::registry::encode_compute_threadgroup_state([64, 1, 1]);
        assert!(
            validate_pipeline_v3(&request(&threadgroup), &threadgroup).is_ok(),
            "the ADR-067 VCTG state is not a VPS1 blob and must validate"
        );
        assert!(
            validate_pipeline_v3(&request(b"VPS1 opaque compute state"), b"VPS1 opaque compute state").is_ok(),
            "historical opaque compute state stays accepted"
        );

        let mut malformed = threadgroup;
        malformed.pop();
        let error = validate_pipeline_v3(&request(&malformed), &malformed)
            .expect_err("a truncated VCTG record is a named refusal");
        assert!(error.contains("threadgroup record is malformed"), "{error}");
    }

    /// The vertex-only depth-only graphics rule: a depth attachment is
    /// required, stale colour formats and blend are inert without a pixel
    /// stage, and a fragment/object entry the stage set cannot supply stays a
    /// named refusal.
    #[test]
    fn validate_pipeline_v3_accepts_a_depth_only_graphics_state() {
        let file = stage_name(b"vertex-depth-only");
        let request = |state: &[u8]| {
            let payload = pipeline_request_v3(
                PIPELINE_KIND_GRAPHICS,
                &[(PIPELINE_STAGE_VERTEX, file.as_str(), "vs_main")],
                state,
                None,
            );
            match decode_pipeline_request(&payload) {
                Some(PipelineRequest::V3(request)) => request,
                _ => panic!("the frame does not decode as a version 3 request"),
            }
        };
        let mut state = PipelineState::default();
        state.depth_format = Some(TextureFormat::Depth32Float);
        state.depth_stencil = Some(depth_stencil_state());
        let encoded = state.encode(RegistryPipelineStage::Graphics);
        assert!(
            validate_pipeline_v3(&request(&encoded), &encoded).is_ok(),
            "a lone vertex stage with a depth format is a depth-only graphics pipeline"
        );

        // The live shape: RTV formats the guest left in a PSO that has no pixel
        // stage, beside the depth/stencil state a real depth pass declares.
        // They are inert (D3D12 cannot write colour without a fragment shader)
        // and must not refuse the pipeline.
        let mut stale_colour = state.clone();
        stale_colour.color_formats = vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm];
        let stale_state = stale_colour.encode(RegistryPipelineStage::Graphics);
        assert!(
            validate_pipeline_v3(&request(&stale_state), &stale_state).is_ok(),
            "stale colour formats with no pixel stage are inert"
        );

        // Without the depth/stencil evidence, a colour format in a pixel-less
        // state is not provably inert and keeps the named refusal.
        let mut unproved_colour = state.clone();
        unproved_colour.color_formats = vec![TextureFormat::Rgba8Unorm];
        unproved_colour.depth_stencil = None;
        let unproved_state = unproved_colour.encode(RegistryPipelineStage::Graphics);
        let error = validate_pipeline_v3(&request(&unproved_state), &unproved_state)
            .expect_err("a colour shape without depth/stencil evidence stays refused");
        assert!(
            error.contains("colour shape cannot be proved inert"),
            "{error}"
        );

        // Blend is equally inert without a colour attachment.
        let mut blended = stale_colour.clone();
        blended.blend = Some(crate::wire_v3::BlendState {
            independent_blend: false,
            alpha_to_coverage: false,
            attachments: vec![crate::wire_v3::BlendAttachment {
                enable: true,
                src_color: crate::wire_v3::BlendFactor::One,
                dst_color: crate::wire_v3::BlendFactor::Zero,
                color_op: crate::wire_v3::BlendOperation::Add,
                src_alpha: crate::wire_v3::BlendFactor::One,
                dst_alpha: crate::wire_v3::BlendFactor::Zero,
                alpha_op: crate::wire_v3::BlendOperation::Add,
                write_mask: 0xf,
            }],
        });
        let blend_state = blended.encode(RegistryPipelineStage::Graphics);
        assert!(
            validate_pipeline_v3(&request(&blend_state), &blend_state).is_ok(),
            "blend state is inert without a fragment stage"
        );

        // A fragment entry the vertex-only frame cannot supply is malformed.
        let mut fragment = state.clone();
        fragment.fragment_entry = Some("ps_main".to_string());
        let fragment_state = fragment.encode(RegistryPipelineStage::Graphics);
        let error = validate_pipeline_v3(&request(&fragment_state), &fragment_state)
            .expect_err("a fragment entry with no pixel stage stays refused");
        assert!(error.contains("names a fragment entry"), "{error}");

        // A graphics state cannot name an object entry either.
        let mut object = state.clone();
        object.object_entry = Some("as_main".to_string());
        let object_state = object.encode(RegistryPipelineStage::Graphics);
        let error = validate_pipeline_v3(&request(&object_state), &object_state)
            .expect_err("an object entry in a graphics state stays refused");
        assert!(error.contains("names an object entry"), "{error}");

        // A lone vertex with no depth format has no attachment at all.
        let no_depth = PipelineState::default().encode(RegistryPipelineStage::Graphics);
        let error = validate_pipeline_v3(&request(&no_depth), &no_depth)
            .expect_err("a vertex-only state with no depth attachment is refused");
        assert!(error.contains("needs one depth attachment"), "{error}");
    }

    /// A rejected reply always carries a non-empty bounded reason, even when the
    /// caller supplies none.
    #[test]
    fn a_rejected_pipeline_reply_never_carries_an_empty_reason() {
        let dir = TestDir::new();
        let mut host = host(&dir, StubExecutor::new(4096));
        let reply = host.reject_host_translation("");
        assert_eq!(reply.first().copied(), Some(PIPELINE_REPLY_REJECTED));
        let len = usize::from(u16::from_le_bytes([reply[1], reply[2]]));
        assert!(
            len > 0,
            "a rejection carries a named reason, not zero bytes"
        );
        let reason = std::str::from_utf8(&reply[3..]).expect("the reason is UTF-8");
        assert!(!reason.trim().is_empty(), "the reason is not whitespace");
        assert_eq!(host.session_stats().host_pipeline_translations_refused, 1);
        assert_eq!(
            host.session_stats().host_translation_reason.as_deref(),
            Some(reason)
        );
    }

    /// A version 3 compute registration with a `VCTG` state registers, counts a
    /// parsed threadgroup and never reports a translation refusal.
    #[test]
    fn a_version_3_compute_registration_accepts_the_vctg_state() {
        let dir = TestDir::new();
        let name = write_stage(&dir, b"compute-dxil-for-host-translation");
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let state = crate::macos::registry::encode_compute_threadgroup_state([64, 1, 1]);
        let request = pipeline_request_v3(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, name.as_str(), "main")],
            &state,
            None,
        );
        let (status, id, reason) = send_v3_pipeline(&mut client, &request);
        assert_eq!(status, PIPELINE_REPLY_OK, "reason: {reason:?}");
        assert!(id.is_some_and(|id| id != 0));

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("the session ends cleanly");
        let stats = host.session_stats();
        assert_eq!(stats.host_pipeline_translations_ok, 1);
        assert_eq!(stats.host_pipeline_translations_refused, 0);
        assert_eq!(stats.host_translated_stages[4], 1, "compute stage counted");
        assert_eq!(stats.compute.stages_translated, 1);
        assert_eq!(stats.compute.pipelines_registered, 1);
        assert_eq!(stats.compute.threadgroup_parsed, 1);
        assert_eq!(stats.compute.threadgroup_missing, 0);
        assert!(stats.compute.refusal_classes.is_empty());
        let recorded = host.executor.state().compute_pipelines[0].2.clone();
        assert_eq!(
            crate::macos::registry::compute_threadgroup_from_state(&recorded)
                .ok()
                .flatten(),
            Some([64, 1, 1]),
            "the registered state carries the threadgroup"
        );
    }

    /// A version 3 compute registration with no threadgroup metadata still
    /// registers: the host counts `missing` and never refuses the stage.
    #[test]
    fn a_version_3_compute_without_threadgroup_metadata_registers_as_missing() {
        let dir = TestDir::new();
        let name = write_stage(&dir, b"compute-dxil-without-threadgroup");
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let request = pipeline_request_v3(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, name.as_str(), "main")],
            &[],
            None,
        );
        let (status, id, reason) = send_v3_pipeline(&mut client, &request);
        assert_eq!(status, PIPELINE_REPLY_OK, "reason: {reason:?}");
        assert!(id.is_some());

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("the session ends cleanly");
        let stats = host.session_stats();
        assert_eq!(stats.host_pipeline_translations_ok, 1);
        assert_eq!(stats.host_pipeline_translations_refused, 0);
        assert_eq!(stats.compute.stages_translated, 1);
        assert_eq!(stats.compute.pipelines_registered, 1);
        assert_eq!(stats.compute.threadgroup_parsed, 0);
        assert_eq!(stats.compute.threadgroup_missing, 1);
        assert!(stats.compute.refusal_classes.is_empty());
        let recorded = host.executor.state().compute_pipelines[0].2.clone();
        assert!(recorded.is_empty(), "no size is recorded: {recorded:?}");
    }

    /// A malformed `VCTG` record is the one compute-state refusal, and it is
    /// named in both the reply and the counters.
    #[test]
    fn a_malformed_compute_threadgroup_record_is_a_named_refusal() {
        let dir = TestDir::new();
        let name = write_stage(&dir, b"compute-dxil-malformed-threadgroup");
        let pool = host_translation_pool(&dir);
        let server = start(host(&dir, StubExecutor::new(4096)).with_compiler_pool(pool));
        let mut client = connect(&server);
        authenticate(&mut client);

        let mut state = crate::macos::registry::encode_compute_threadgroup_state([64, 1, 1]);
        state.pop();
        let request = pipeline_request_v3(
            PIPELINE_KIND_COMPUTE,
            &[(PIPELINE_STAGE_COMPUTE, name.as_str(), "main")],
            &state,
            None,
        );
        let (status, id, reason) = send_v3_pipeline(&mut client, &request);
        assert_eq!(status, PIPELINE_REPLY_REJECTED);
        assert!(id.is_none());
        let reason = reason.expect("a named reason");
        assert!(
            reason.contains("threadgroup record is malformed"),
            "{reason}"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("the session ends cleanly");
        assert!(host.executor.state().compute_pipelines.is_empty());
        let stats = host.session_stats();
        assert_eq!(stats.host_pipeline_translations_refused, 1);
        assert_eq!(stats.compute.pipelines_registered, 0);
        assert_eq!(stats.compute.threadgroup_invalid, 1);
        assert_eq!(
            stats
                .compute
                .refusal_classes
                .get(REFUSAL_CLASS_COMPUTE_SHADER),
            Some(&1)
        );
        assert_eq!(
            stats.compute.last_refusal_reason.as_deref(),
            Some(reason.as_str())
        );
    }

    /// The class invariant: a bare refused count is not diagnosable, and every
    /// counted dispatch refusal must arrive with at least one named class.
    #[test]
    fn a_nonzero_dispatch_refusal_always_has_a_class() {
        let mut telemetry = ComputeTelemetry::default();
        assert!(
            telemetry.refusals_are_classified(),
            "zero refusals need no class"
        );
        telemetry.dispatch_refused = 3;
        assert!(
            !telemetry.refusals_are_classified(),
            "a bare refusal count must fail the invariant"
        );
        telemetry.refusal_classes.insert("ledger", 3);
        assert!(telemetry.refusals_are_classified());
    }

    /// Cycle 22: every refusal diagnostic maps to one fixed, non-empty class.
    /// Boot #41's 4,166 refusals all carried `command is not valid in a compute
    /// segment` and were published as `{"pipeline": 4166}`, which named the
    /// compute-dispatch path instead of the actual cause.
    #[test]
    fn the_refusal_classifier_names_the_boot_41_reason_by_cause() {
        for reason in [
            "Metal execution failed: draw_indexed #3: command is not valid in a compute segment",
            "command is not valid in a compute segment",
            "command is not valid in a render segment",
            "compute dispatch inside an open render pass",
            "clear requires an open render pass; use the pass load action outside one",
        ] {
            assert_eq!(
                classify_refusal(reason),
                REFUSAL_CLASS_SEGMENT,
                "{reason:?}"
            );
        }
        assert_eq!(
            classify_refusal("Metal execution failed: not supported: partial-rect clears"),
            REFUSAL_CLASS_UNSUPPORTED
        );
        assert_eq!(
            classify_refusal("version 3 submission references an unregistered allocation"),
            REFUSAL_CLASS_UNKNOWN_HANDLE
        );
        assert_eq!(
            classify_refusal("list 3 generation 1 was already executed"),
            REFUSAL_CLASS_LEDGER
        );
        assert_eq!(
            classify_refusal("submission sequence mismatch: expected 7, got 9"),
            REFUSAL_CLASS_SEQUENCE
        );
        assert_eq!(
            classify_refusal("version 3 request has no recoverable envelope sequence"),
            REFUSAL_CLASS_PROTOCOL
        );
        assert_eq!(
            classify_refusal("draw requires a selected graphics pipeline in its render pass"),
            REFUSAL_CLASS_PIPELINE
        );
        // The named fallback: no diagnostic is ever left without a class.
        let unknown = classify_refusal("a diagnostic nobody has seen before");
        assert_eq!(unknown, REFUSAL_CLASS_EXECUTION);
        for reason in ["", "   ", "a diagnostic nobody has seen before"] {
            assert!(
                !classify_refusal(reason).is_empty(),
                "{reason:?} must still name a class"
            );
        }
        // Every fixed class word is in the published vocabulary.
        for class in [
            REFUSAL_CLASS_SEGMENT,
            REFUSAL_CLASS_PIPELINE,
            REFUSAL_CLASS_INVALID_ARGUMENT,
            REFUSAL_CLASS_UNSUPPORTED,
            REFUSAL_CLASS_UNKNOWN_HANDLE,
            REFUSAL_CLASS_REGISTRATION,
            REFUSAL_CLASS_LEDGER,
            REFUSAL_CLASS_SEQUENCE,
            REFUSAL_CLASS_PROTOCOL,
            REFUSAL_CLASS_EXECUTION,
        ] {
            assert!(REFUSAL_CLASSES.contains(&class), "{class} is published");
        }
    }

    /// The Boot #42 reason is a signature defect, not a generic invalid
    /// argument: the coarse class could not separate a missing declaration from
    /// a binding or PSO failure.
    #[test]
    fn the_refusal_classifier_names_boot_42_by_compute_cause() {
        let reason = "root constants name no declared root parameter";
        assert_eq!(
            classify_compute_refusal(reason),
            REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE
        );
        assert_eq!(
            classify_refusal(&format!("Metal execution failed: {reason}")),
            REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE
        );
        assert_eq!(
            classify_compute_refusal("root constants slot 3 range 4..8 is outside the signature"),
            REFUSAL_CLASS_COMPUTE_ROOT_ARGUMENT
        );
        assert_eq!(
            classify_compute_refusal("compute descriptor table set 0 did not resolve"),
            REFUSAL_CLASS_COMPUTE_BINDING
        );
        assert_eq!(
            classify_compute_refusal("compute pipeline 9 is not registered"),
            REFUSAL_CLASS_COMPUTE_PIPELINE
        );
        assert_eq!(
            classify_compute_refusal("compute stage translation failed: irconverter"),
            REFUSAL_CLASS_COMPUTE_SHADER
        );
        assert_eq!(
            classify_compute_refusal("command is not valid in a compute segment"),
            REFUSAL_CLASS_SEGMENT
        );
        assert_eq!(
            classify_compute_refusal("a diagnostic nobody has seen before"),
            REFUSAL_CLASS_UNKNOWN
        );
        // Every compute class is published in the fixed vocabulary.
        for class in COMPUTE_REFUSAL_CLASSES {
            assert!(REFUSAL_CLASSES.contains(&class), "{class} is published");
        }
        // The submission-path rollup keeps the cause and maps anything else to
        // the bounded `unknown` word.
        assert_eq!(
            host_refusal_family(REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE),
            REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE
        );
        assert_eq!(
            host_refusal_family(REFUSAL_CLASS_LEDGER),
            REFUSAL_CLASS_UNKNOWN
        );
    }

    /// Boot #43's 4,071 refusals named `domain=graphics slot=1` with the reason
    /// `graphics root constants name no declared parameter in the render root
    /// signature`, yet were published as `compute-root-signature`: the family is
    /// the domain's, and a render-domain reason never inherits a compute class.
    #[test]
    fn the_refusal_classifier_names_boot_43_by_its_actual_domain() {
        let boot_43 = "Metal execution failed: invalid argument: graphics root \
                       constants name no declared parameter in the render root signature";
        assert_eq!(
            classify_refusal(boot_43),
            REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE
        );
        // The bare reason (no transport prefix) is the same graphics class.
        assert_eq!(
            classify_refusal(
                "graphics root constants name no declared parameter in the render root signature"
            ),
            REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE
        );
        // A graphics root-argument defect of the same domain is the argument
        // class, not the signature class and not a compute class.
        assert_eq!(
            classify_graphics_root_refusal(
                "graphics root constants plan names a non-constant root argument"
            ),
            Some(REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT)
        );
        // A compute reason keeps the compute family.
        assert_eq!(
            classify_refusal(
                "compute root constants name no declared parameter in the compute root signature"
            ),
            REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE
        );
        // A neutral root reason keeps the compute family it had before the
        // domain split (Boot #42's shape), so no published class disappears.
        assert_eq!(
            classify_refusal("root constants name no declared root parameter"),
            REFUSAL_CLASS_COMPUTE_ROOT_SIGNATURE
        );
        assert_ne!(
            classify_refusal("root constants name no declared root parameter"),
            REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE,
            "a reason naming no render domain keeps the compute family"
        );
        // Both graphics words are published and keep their domain in the
        // bounded rollup instead of folding into `unknown`.
        for class in [
            REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE,
            REFUSAL_CLASS_GRAPHICS_ROOT_ARGUMENT,
        ] {
            assert!(REFUSAL_CLASSES.contains(&class), "{class} is published");
            assert_eq!(host_refusal_family(class), class);
        }
    }

    /// A list refused for a render root-signature cause carried a dispatch as
    /// well; that must not become a compute dispatch refusal.
    #[test]
    fn a_render_root_signature_refusal_does_not_inflate_the_compute_census() {
        use crate::wire::Dispatch1d;
        use crate::wire_v3::{
            BeginRenderPass, ColorAttachment, DrawIndexedState, IndexBufferBinding, IndexFormat,
            LoadOp, StoreOp,
        };

        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().v3_failure_reasons.push(
            "invalid argument: graphics root constants name no declared parameter in the render root signature".to_string(),
        );
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let refused = SubmissionV3 {
            sequence: 1,
            list: None,
            commands: vec![
                CommandV3::BeginRenderPass(BeginRenderPass {
                    colors: vec![ColorAttachment {
                        view_format: 0,
                        allocation_id: ALLOCATION_ID,
                        generation: 1,
                        mip_level: 0,
                        slice: 0,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                        clear_color: [0.0; 4],
                    }],
                    depth_stencil: None,
                }),
                CommandV3::SetIndexBuffer(IndexBufferBinding {
                    allocation_id: ALLOCATION_ID,
                    generation: 1,
                    offset: 0,
                    length: 1024,
                    format: IndexFormat::Uint16,
                }),
                CommandV3::DrawIndexed(DrawIndexedState {
                    index_count: 6,
                    instance_count: 1,
                    start_index: 0,
                    base_vertex: 0,
                    start_instance: 0,
                }),
                // The same list carries compute work, as every Boot #43 list did.
                CommandV3::Dispatch1d(Dispatch1d {
                    pipeline_id: PIPELINE_ID,
                    threads: 64,
                    threads_per_group: 64,
                    bindings: vec![full_binding(BYTES as u64)],
                }),
                CommandV3::EndRenderPass,
            ],
        };
        assert_eq!(
            roundtrip_v3(&mut client, &refused),
            Reply {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let stats = host.session_stats();
        assert_eq!(
            stats
                .refusals
                .classes
                .get(REFUSAL_CLASS_GRAPHICS_ROOT_SIGNATURE),
            Some(&1),
            "{:?}",
            stats.refusals
        );
        assert_eq!(
            stats.compute.dispatch_refused, 0,
            "a render-pass failure is not a compute dispatch refusal: {:?}",
            stats.compute
        );
        assert_eq!(
            stats.compute.dispatch_attempted, 0,
            "no compute dispatch received a verdict: {:?}",
            stats.compute
        );
        assert!(stats.compute.refusals_are_classified());
    }

    /// Host pipeline-step refusals are classified too, so a translation failure
    /// is not an unnamed count beside the submission census.
    #[test]
    fn pipeline_step_refusals_are_classified() {
        assert_eq!(
            classify_pipeline_refusal("a graphics pipeline needs a vertex stage"),
            REFUSAL_CLASS_REGISTRATION
        );
        assert_eq!(
            classify_pipeline_refusal("the vertex stage entry point was not found"),
            REFUSAL_CLASS_REGISTRATION
        );
        assert_eq!(
            classify_pipeline_refusal("version 3 pipeline frame failed validation"),
            REFUSAL_CLASS_PROTOCOL
        );
        assert_eq!(
            classify_pipeline_refusal("not supported: unsupported pipeline kind"),
            REFUSAL_CLASS_UNSUPPORTED
        );
    }

    /// Refused frames are attributed to every command family they carried, and
    /// a graphics-only frame is classified instead of being invisible.
    #[test]
    fn a_refused_graphics_only_frame_is_classified_and_attributed() {
        use crate::wire_v3::{
            BeginRenderPass, ClearRenderTargetView, ColorAttachment, DrawIndexedState,
            IndexBufferBinding, IndexFormat, LoadOp, StoreOp,
        };

        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor
            .state()
            .v3_failure_reasons
            .push("draw_indexed #3: command is not valid in a compute segment".to_string());
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let refused = SubmissionV3 {
            sequence: 1,
            list: None,
            commands: vec![
                CommandV3::BeginRenderPass(BeginRenderPass {
                    colors: vec![ColorAttachment {
                        view_format: 0,
                        allocation_id: ALLOCATION_ID,
                        generation: 1,
                        mip_level: 0,
                        slice: 0,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                        clear_color: [0.0; 4],
                    }],
                    depth_stencil: None,
                }),
                CommandV3::SetIndexBuffer(IndexBufferBinding {
                    allocation_id: ALLOCATION_ID,
                    generation: 1,
                    offset: 0,
                    length: 1024,
                    format: IndexFormat::Uint16,
                }),
                CommandV3::DrawIndexed(DrawIndexedState {
                    index_count: 6,
                    instance_count: 1,
                    start_index: 2,
                    base_vertex: 4,
                    start_instance: 0,
                }),
                CommandV3::ClearRenderTargetView(ClearRenderTargetView {
                    slot: 0,
                    rect: None,
                    color: [1.0, 0.0, 0.0, 1.0],
                }),
                CommandV3::EndRenderPass,
            ],
        };
        assert_eq!(
            roundtrip_v3(&mut client, &refused),
            Reply {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let stats = host.session_stats();
        let refusals = &stats.refusals;
        assert_eq!(refusals.refusals, 1, "{refusals:?}");
        assert_eq!(refusals.unnamed, 0, "{refusals:?}");
        assert_eq!(
            refusals.refused_indexed_draws, 1,
            "the refused frame carried exactly one indexed draw: {refusals:?}"
        );
        assert_eq!(
            refusals.classes.get(REFUSAL_CLASS_SEGMENT),
            Some(&1),
            "the cause, not the dispatch path, names the class: {refusals:?}"
        );
        assert_eq!(
            refusals.families.get(REFUSAL_FAMILY_DRAW_INDEXED),
            Some(&1),
            "{refusals:?}"
        );
        assert_eq!(
            refusals.families.get(REFUSAL_FAMILY_CLEAR),
            Some(&1),
            "the frame's clear is attributed too: {refusals:?}"
        );
        assert_eq!(
            refusals.last_class,
            Some(REFUSAL_CLASS_SEGMENT),
            "{refusals:?}"
        );
        assert_eq!(
            refusals.last_family,
            Some(REFUSAL_FAMILY_DRAW_INDEXED),
            "the indexed draw is the primary family: {refusals:?}"
        );
        assert!(
            refusals
                .last_reason
                .as_deref()
                .unwrap_or_default()
                .contains("draw_indexed #3"),
            "{refusals:?}"
        );
        assert!(refusals.refusals_are_classified());

        let json = refusals.json_fields();
        for key in [
            "\"refusals_classified\": 1",
            "\"unnamed_refusals\": 0",
            "\"refused_indexed_draws\": 1",
            "\"refusal_classes\": {\"segment-domain\": 1}",
            "\"host_refusal_classes\": {\"segment-domain\": 1}",
            "\"refusal_families\":",
            "\"last_refusal_class\": \"segment-domain\"",
            "\"last_refusal_family\": \"draw_indexed\"",
            "\"last_refusal_reason\": \"Metal execution failed: internal Metal error: draw_indexed #3",
        ] {
            assert!(json.contains(key), "{key} missing from {json}");
        }
    }

    /// An empty or unrecognised reason still publishes a class and a non-empty
    /// last reason: the historical fallbacks are closed.
    #[test]
    fn a_refusal_with_no_reason_still_publishes_a_class_and_reason() {
        let dir = TestDir::new();
        let host = host(&dir, StubExecutor::new(4096));
        // The test module can reach the private recorder; a boot cannot.
        let mut host = host;
        host.note_refusal(
            ReplyStatus::ExecutionFailed,
            REFUSAL_CLASS_EXECUTION,
            WorkFamilies::default(),
            "",
        );
        let refusals = host.refusal_telemetry();
        assert_eq!(refusals.refusals, 1);
        assert_eq!(refusals.classes.get(REFUSAL_CLASS_EXECUTION), Some(&1));
        assert_eq!(refusals.families.get(REFUSAL_FAMILY_NONE), Some(&1));
        assert_eq!(
            refusals.last_family,
            Some(REFUSAL_FAMILY_NONE),
            "a frame with no work command is `none`, never absent"
        );
        assert!(
            refusals
                .last_reason
                .as_deref()
                .is_some_and(|reason| !reason.is_empty()),
            "{refusals:?}"
        );
        assert!(refusals.refusals_are_classified());
    }

    /// A mixed list is attributed to every family it carries.
    #[test]
    fn a_mixed_frame_is_attributed_to_each_family_it_carries() {
        use crate::wire::Dispatch3d;
        use crate::wire_v3::{ClearRenderTargetView, DrawState};
        let commands = vec![
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::ClearRenderTargetView(ClearRenderTargetView {
                slot: 0,
                rect: None,
                color: [0.0; 4],
            }),
            CommandV3::Dispatch3d(Dispatch3d {
                pipeline_id: 1,
                group_counts: [2, 3, 4],
                threads_per_group: [8, 8, 1],
                bindings: Vec::new(),
            }),
        ];
        let families = WorkFamilies::from_v3(&commands);
        assert_eq!(families.draw, 1);
        assert_eq!(families.clear, 1);
        assert_eq!(families.dispatch, 1);
        assert_eq!(families.primary(), REFUSAL_FAMILY_DRAW);
        assert!(!families.is_empty());
        assert!(WorkFamilies::default().is_empty());
        assert_eq!(WorkFamilies::default().primary(), REFUSAL_FAMILY_NONE);
    }

    /// An executor refusal of a list carrying a compute dispatch is counted and
    /// named (`pipeline`), so a boot can no longer report refusals with an
    /// empty class map. The refused list's ledger claim is released at the same
    /// time, so the identity stays retryable.
    #[test]
    fn a_refused_compute_dispatch_is_classified() {
        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        executor.state().v3_not_supported = true;
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        let identity = list_identity(90, 1);
        let refused = v3_submission(1, Some(identity), full_binding(BYTES as u64));
        assert_eq!(
            roundtrip_v3(&mut client, &refused),
            Reply {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            }
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let stats = host.session_stats();
        assert_eq!(stats.compute.dispatch_attempted, 1);
        assert_eq!(stats.compute.dispatch_encoded, 0);
        assert_eq!(stats.compute.dispatch_refused, 1);
        assert_eq!(
            stats.compute.refusal_classes.get(REFUSAL_CLASS_UNKNOWN),
            Some(&1),
            "a refused dispatch must name its class"
        );
        assert!(stats.compute.refusals_are_classified());
        assert!(
            stats
                .compute
                .last_refusal_reason
                .as_deref()
                .unwrap_or_default()
                .contains("synthetic v3 refusal")
        );
    }

    /// A refused list submission releases its ledger claim. More refusals than
    /// the live-claim bound must not exhaust the ledger: the submission after
    /// them still reaches the executor.
    #[test]
    fn refused_v3_list_submissions_release_their_claim() {
        use crate::cmdlist::LEDGER_INFLIGHT_CAPACITY;

        let dir = TestDir::new();
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        let executor = StubExecutor::new(4096);
        {
            let mut state = executor.state();
            for index in 0..LEDGER_INFLIGHT_CAPACITY {
                state
                    .v3_failure_reasons
                    .push(format!("synthetic refusal {index}"));
            }
        }
        let server = start(host(&dir, executor));
        let mut client = connect(&server);
        authenticate(&mut client);
        write_frame(
            &mut client,
            KIND_REGISTER,
            &registration(ALLOCATION_ID, BYTES as u64),
        )
        .expect("send register");
        expect_ack(&mut client, true);

        for index in 0..LEDGER_INFLIGHT_CAPACITY {
            let sequence = u32::try_from(index).expect("small index") + 1;
            let identity = list_identity(1000 + index as u64, 1);
            let refused = v3_submission(sequence, Some(identity), full_binding(BYTES as u64));
            assert_eq!(
                roundtrip_v3(&mut client, &refused).status,
                ReplyStatus::ExecutionFailed,
                "refusal {index}"
            );
        }

        let sequence = u32::try_from(LEDGER_INFLIGHT_CAPACITY).expect("small bound") + 1;
        let accepted = v3_submission(
            sequence,
            Some(list_identity(9000, 1)),
            full_binding(BYTES as u64),
        );
        assert_eq!(
            roundtrip_v3(&mut client, &accepted),
            Reply {
                sequence,
                status: ReplyStatus::Ok,
            },
            "refused claims must not exhaust the live ledger"
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        result.expect("session succeeds");
        let stats = host.session_stats();
        assert_eq!(stats.refused_submissions, LEDGER_INFLIGHT_CAPACITY as u64);
        assert_eq!(
            stats.compute.dispatch_refused,
            LEDGER_INFLIGHT_CAPACITY as u64
        );
        assert_eq!(stats.compute.dispatch_encoded, 1);
        assert_eq!(
            stats.compute.refusal_classes.get(REFUSAL_CLASS_UNKNOWN),
            Some(&(LEDGER_INFLIGHT_CAPACITY as u64))
        );
        assert_eq!(host.executor.state().v3_executions, 1);
    }

    fn title_range(allocation_id: u64) -> crate::title_map::Range {
        title_range_at(0x1_0000, allocation_id)
    }

    fn title_range_at(guest_address: u64, allocation_id: u64) -> crate::title_map::Range {
        crate::title_map::Range {
            guest_address,
            allocation_id,
            byte_offset: 0,
            length: 65_536,
        }
    }

    /// ADR-058: the guest may send the map before the share allocations are
    /// registered. The host keeps the decoded map and publishes it exactly when
    /// the last named allocation registers.
    #[test]
    fn a_title_map_before_registration_is_published_when_the_allocation_arrives() {
        let dir = TestDir::new();
        let mut host = host(&dir, StubExecutor::new(4096));
        let map = crate::title_map::encode(1, 0, 1, &[title_range(ALLOCATION_ID)]).expect("encode");

        host.apply_title_map(&map).expect("apply the map first");
        assert!(
            host.executor.state().title_maps.is_empty(),
            "a missing allocation keeps the whole map pending"
        );
        let stats = host.session_stats();
        assert_eq!(stats.title_map_applied, 1);
        assert_eq!(stats.title_map_updates, 1);
        assert_eq!(stats.title_map_published, 0);
        assert_eq!(stats.title_map_missing, 1);

        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        host.register(&registration(ALLOCATION_ID, BYTES as u64))
            .expect("register the allocation second");
        let maps = host.executor.state().title_maps.clone();
        assert_eq!(maps.len(), 1, "the stored map is handed over once");
        assert_eq!(maps[0].0, 1);
        assert_eq!(maps[0].1.len(), 1);
        assert_eq!(maps[0].1[0].guest_address, 0x1_0000);
        assert_eq!(maps[0].1[0].byte_offset, 0);
        let stats = host.session_stats();
        assert_eq!(stats.title_map_published, 1);
        assert_eq!(stats.title_map_missing, 0);

        // A resent identical chunk changes nothing and publishes nothing twice.
        host.apply_title_map(&map).expect("resend");
        assert_eq!(host.executor.state().title_maps.len(), 1);
        assert_eq!(host.session_stats().title_map_updates, 1);
    }

    /// ADR-058 bound: registering an allocation the pending map does not name
    /// does no republish work, so registration order cannot rescan the map.
    #[test]
    fn an_unrelated_registration_does_not_republish_a_pending_map() {
        let dir = TestDir::new();
        let mut host = host(&dir, StubExecutor::new(4096));
        let map = crate::title_map::encode(1, 0, 1, &[title_range(2)]).expect("encode");
        host.apply_title_map(&map).expect("apply the map first");
        assert_eq!(host.session_stats().title_map_missing, 1);

        dir.write_allocation(1, &vec![0u8; BYTES]);
        host.register(&registration(1, BYTES as u64))
            .expect("register an unrelated allocation");
        assert!(
            host.executor.state().title_maps.is_empty(),
            "an allocation the map does not name cannot publish it"
        );
        assert_eq!(host.session_stats().title_map_missing, 1);

        dir.write_allocation(2, &vec![0u8; BYTES]);
        host.register(&registration(2, BYTES as u64))
            .expect("register the map's last allocation");
        assert_eq!(host.executor.state().title_maps.len(), 1);
        assert_eq!(host.session_stats().title_map_missing, 0);
    }

    /// ADR-058: a map can name an allocation that is never registered (a share
    /// file the title created for a view that is not a buffer). The ranges that
    /// do resolve must publish: the unnamed pages keep reading the null block,
    /// and a later registration replaces the narrower application with the
    /// wider set under the same generation.
    #[test]
    fn the_resolvable_part_of_a_map_publishes_without_the_unregistered_allocation() {
        let dir = TestDir::new();
        let mut host = host(&dir, StubExecutor::new(4096));
        dir.write_allocation(ALLOCATION_ID, &vec![0u8; BYTES]);
        host.register(&registration(ALLOCATION_ID, BYTES as u64))
            .expect("register the resolvable allocation first");

        let map = crate::title_map::encode(
            1,
            0,
            1,
            &[
                title_range_at(0x1_0000, ALLOCATION_ID),
                title_range_at(0x2_0000, 9),
            ],
        )
        .expect("encode");
        host.apply_title_map(&map).expect("apply the map");

        let stats = host.session_stats();
        assert_eq!(stats.title_map_received, 0, "a direct apply is not a frame");
        assert_eq!(stats.title_map_applied, 1);
        assert_eq!(stats.title_map_missing, 1, "allocation 9 is not registered");
        assert_eq!(
            stats.title_map_published, 1,
            "the registered range publishes"
        );
        assert_eq!(stats.title_map_published_ranges, 1);
        let maps = host.executor.state().title_maps.clone();
        assert_eq!(maps.len(), 1);
        assert_eq!(maps[0].1.len(), 1, "only the registered range is named");
        assert_eq!(maps[0].1[0].guest_address, 0x1_0000);
        assert_eq!(maps[0].1[0].length, 65_536);

        dir.write_allocation(9, &vec![0u8; BYTES]);
        host.register(&registration(9, BYTES as u64))
            .expect("register the second allocation");
        let stats = host.session_stats();
        assert_eq!(
            stats.title_map_published, 2,
            "the later registration republishes"
        );
        assert_eq!(stats.title_map_published_ranges, 2);
        assert_eq!(stats.title_map_missing, 0);
        let maps = host.executor.state().title_maps.clone();
        assert_eq!(
            maps.len(),
            2,
            "the wider application replaces the narrower one"
        );
        assert_eq!(maps[1].0, 1, "the same generation is replaced, not bumped");
        assert_eq!(maps[1].1.len(), 2);
        assert_eq!(host.title_map_telemetry().published_ranges, 2);
    }

    /// ADR-058: a shown chunk and a refused one are counted apart, so a boot
    /// that reads no live table can say whether the guest sent a map at all.
    #[test]
    fn title_map_frames_are_counted_as_received_and_refused() {
        let dir = TestDir::new();
        let server = start(host(&dir, StubExecutor::new(4096)));
        let mut client = connect(&server);
        authenticate(&mut client);

        // A truncated header is refused by the codec; the session stays open.
        write_frame(&mut client, KIND_TITLE_MAP, &[crate::title_map::VERSION])
            .expect("send truncated chunk");
        assert_eq!(
            read_frame(&mut client).expect("refusal ack"),
            Some((KIND_ACK, vec![1]))
        );

        let map = crate::title_map::encode(1, 0, 1, &[title_range(ALLOCATION_ID)]).expect("encode");
        write_frame(&mut client, KIND_TITLE_MAP, &map).expect("send map");
        assert_eq!(
            read_frame(&mut client).expect("acceptance ack"),
            Some((KIND_ACK, vec![0]))
        );

        drop(client);
        let (result, host) = server.handle.join().expect("server thread");
        assert!(result.is_ok());
        let telemetry = host.title_map_telemetry();
        assert_eq!(telemetry.received, 2, "both chunks arrived");
        assert_eq!(telemetry.refused, 1);
        assert_eq!(telemetry.applied, 1);
        assert_eq!(telemetry.published, 0, "the allocation is not registered");
        assert_eq!(telemetry.missing_allocations, 1);
        assert!(host.last_title_map_refusal().is_some());
    }

    /// Cycle 25: the host accessor forwards the process-wide root-argument
    /// census, so the transport path publishes the same bounded ledger the
    /// device resolver writes.
    #[test]
    fn the_root_argument_census_accessor_returns_the_process_census() {
        crate::macos::trace::reset_root_argument_census();
        let dir = TestDir::new();
        let host = host(&dir, StubExecutor::new(4096));
        assert!(host.root_argument_census().is_empty());

        crate::macos::trace::note_root_argument(crate::macos::trace::RootArgumentKey::new(
            3,
            crate::macos::trace::ROOT_DOMAIN_GRAPHICS,
            1,
            crate::macos::trace::PLAN_KIND_ROOT_VIEW,
            crate::macos::trace::OUTCOME_REFUSED,
            crate::macos::trace::ROOT_REASON_NO_DECLARED_PARAMETER,
            [0, 1, 0],
        ));

        let census = host.root_argument_census();
        assert_eq!(census.distinct_keys, 1);
        assert_eq!(census.omitted, 0);
        assert_eq!(census.entries[0].key.pipeline_id, 3);
        assert_eq!(census.entries[0].key.wire_slot, 1);
        assert_eq!(census.entries[0].count, 1);
        assert!(
            census
                .json_value()
                .contains("\"reason\": \"no-declared-parameter\"")
        );
        crate::macos::trace::reset_root_argument_census();
    }
}

/// How many kind 4 pipeline requests the host handles at once (Cycle 46).
///
/// A stalled frame binds hundreds of pipelines through several guest sockets.
/// If the host only ever handles one, the serialization is here and not in the
/// guest.
mod pipeline_concurrency {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    static INFLIGHT: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    static TOTAL_US: AtomicUsize = AtomicUsize::new(0);
    static SEQUENCE: AtomicUsize = AtomicUsize::new(0);

    pub(super) struct Slot {
        /// Arrival ordinal of this request on the host.
        sequence: u64,
        /// Requests already in flight when this one entered.
        inflight_at_enter: u64,
    }

    pub(super) fn enter() -> Slot {
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed) as u64 + 1;
        let now = INFLIGHT.fetch_add(1, Ordering::Relaxed) + 1;
        PEAK.fetch_max(now, Ordering::Relaxed);
        Slot {
            sequence,
            inflight_at_enter: now.saturating_sub(1) as u64,
        }
    }

    pub(super) fn leave(
        slot: Slot,
        elapsed: Duration,
        breakdown: [u64; crate::pipeline_timing::BUCKET_COUNT],
    ) {
        INFLIGHT.fetch_sub(1, Ordering::Relaxed);
        let us: usize = elapsed.as_micros().try_into().unwrap_or(usize::MAX);
        TOTAL_US.fetch_add(us, Ordering::Relaxed);
        crate::pipeline_timing::note_request(
            elapsed,
            slot.sequence,
            slot.inflight_at_enter,
            breakdown,
        );
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        let peak = PEAK.load(Ordering::Relaxed);
        if us >= 200_000 || count % 512 == 0 {
            eprintln!(
                "victory-metal-host: pipeline_request count={count} ms={} inflight={} peak={peak} total_ms={}",
                us / 1_000,
                INFLIGHT.load(Ordering::Relaxed),
                TOTAL_US.load(Ordering::Relaxed) / 1_000,
            );
        }
    }
}
