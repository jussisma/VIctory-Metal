//! Bounded, environment-gated first-GPU-error forensics for the Metal host.
//!
//! A real boot can leave a poisoned command queue with every later submission
//! reported as `Ignored (for causing prior/excessive GPU errors)` and no line
//! naming the buffer that failed first. This module records that first failure
//! where it happens: every command buffer creation site, every render/compute/
//! blit encoder and every compute/render buffer binding is attributed while the
//! gate is armed, and the first `MTLCommandBufferStatusError` completion is
//! reported with the command buffer's own context, Metal's `NSError`, the
//! `MTLCommandBufferEncoderInfo` entries and the recorded encode trail.
//!
//! Gate: `VICTORY_METAL_GPU_FAULT_TRACE` (`1`/`true`/`yes`/`on` arm it; unset,
//! `0`, empty or junk leave it off). The gate is parsed once. Disarmed, the
//! only cost on the command-buffer path is one relaxed atomic load: no
//! descriptor, no label, no completion handler, no allocation and no output.
//!
//! Output: one `gpu_fault first ...` line, up to eight `gpu_fault next ...`
//! lines for later distinct signatures, and one `gpu_fault_summary ...` line.
//! With `VICTORY_METAL_GPU_FAULT_SHADER` set to comma-separated hex shader
//! identities, the first matching fault reports bounded binding metadata
//! from the implicated encoder and completed peers in its command buffer.
//! Each line goes to `stderr` (which reaches `host.log`), `tracing::error!` and
//! an append-only file at `$VICTORY_METAL_SHARE_DIR/c70_gpu_fault.txt` (else
//! `$TMPDIR/c70_gpu_fault.txt`). Lines are prefixed with `gpu_fault `, bounded
//! to [`MAX_FAULT_LINE_BYTES`], and contain no host pointers or title strings.

use std::collections::{HashMap, VecDeque};
use std::ffi::CStr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::device::{sanitize_gpu_reason, truncate_reason};
use super::objc;

/// Environment variable that arms the recorder.
pub const TRACE_ENV: &str = "VICTORY_METAL_GPU_FAULT_TRACE";
/// Optional hex shader identities for resource comparisons on the first fault.
const DETAIL_ENV: &str = "VICTORY_METAL_GPU_FAULT_SHADER";
const MAX_DETAIL_ROWS: usize = 24;
const MAX_DETAIL_ENCODERS: usize = 12;

fn detail_shaders() -> &'static [u64] {
    static SHADERS: OnceLock<Vec<u64>> = OnceLock::new();
    if !armed() {
        return &[];
    }
    SHADERS.get_or_init(|| {
        std::env::var(DETAIL_ENV)
            .unwrap_or_default()
            .split(',')
            .take(8)
            .filter_map(|value| u64::from_str_radix(value.trim().trim_start_matches("0x"), 16).ok())
            .filter(|&shader| shader != 0)
            .collect()
    })
}

pub(crate) fn detail_pipeline(pipeline: u64) -> bool {
    let shaders = detail_shaders();
    !shaders.is_empty()
        && lock_recorder()
            .shader_for_pipeline(pipeline)
            .is_some_and(|shader| shaders.contains(&shader))
}

/// Resolves a library's fault ID only when a specific shader was selected.
pub(crate) fn selected_shader_id(library: &[u8], compute_entry: Option<&str>) -> Option<u64> {
    let shaders = detail_shaders();
    if shaders.is_empty() {
        return None;
    }
    if let Some(entry) = compute_entry {
        let id = super::registry::compute_shader_id(library, entry);
        if shaders.contains(&id) {
            return Some(id);
        }
    }
    let library_id = shader_id_of_bytes(library);
    shaders.contains(&library_id).then_some(library_id)
}

/// Capture only metadata read at encode time; the completion thread does not
/// dereference resources or race the guest for indirect argument contents.
pub(crate) fn note_detail(encoder: objc::Id, make_detail: impl FnOnce() -> String) {
    let shaders = detail_shaders();
    if shaders.is_empty() {
        return;
    }
    let mut recorder = lock_recorder();
    let Some(recent) = recorder.recent_mut(encoder as usize) else {
        return;
    };
    if shaders.contains(&recent.shader) && recent.details.len() < MAX_DETAIL_ROWS {
        let detail = format!("detail_shader={:016x} {}", recent.shader, make_detail());
        recent
            .details
            .push(truncate_reason(&detail, MAX_FAULT_LINE_BYTES - 200));
    }
}
/// File-name/report key of a fault line.
pub const LINE_PREFIX: &str = "gpu_fault";
/// Upper bound on one emitted fault line.
pub const MAX_FAULT_LINE_BYTES: usize = 2048;
/// Hard cap on the global encode trail.
///
/// A pinned boot at ~99k encoded ops overflowed the previous 16k rows, so the
/// ring now holds 32k. At roughly 64 bytes per row that is a ~2 MiB budget,
/// charged only while the recorder is armed. Anything past the cap is counted
/// and summarised by the overflow aggregate row rather than silently lost.
pub const MAX_TRAIL_ENTRIES: usize = 32_768;
/// Hard cap on trail entries for one submission.
pub const MAX_TRAIL_PER_SUB: usize = 512;
/// Hard cap on encoder-info entries reported from one `NSError`.
pub const MAX_ENCODER_INFOS: usize = 64;
/// Hard cap on up to eight later distinct failure signatures.
pub const MAX_SIGNATURES: usize = 8;
/// Hard cap on bound buffers reported for the faulted encoder.
pub const MAX_FAULTED_BUFFERS: usize = 8;
/// Bounded encoder snapshots shared by the in-flight and recently completed
/// submissions. The live v3 path allows three submissions in flight.
pub const MAX_RECENT_ENCODERS: usize = 512;
/// Hard cap on captured non-argument buffer bindings for one encoder.
pub const MAX_CAPTURED_BINDINGS: usize = 8;
/// Hard cap on captured argument-buffer/heap bindings for one encoder.
pub const MAX_CAPTURED_ARGUMENTS: usize = 8;
/// Hard cap on captured draws for one encoder.
pub const MAX_CAPTURED_DRAWS: usize = 4;
/// Hard cap on the command-buffer -> sequence attribution map.
const MAX_SUBMISSIONS: usize = 4096;
/// Hard cap on the encoder -> trail attribution map.
const MAX_ENCODERS: usize = 8192;
/// `MTLCommandBufferStatusError`.
const MTL_COMMAND_BUFFER_STATUS_ERROR: usize = 5;
/// `MTLCommandBufferErrorOptionEncoderExecutionStatus`.
const MTL_COMMAND_BUFFER_ERROR_OPTION_ENCODER_EXECUTION_STATUS: usize = 1;
/// `MTLTextureType2D`.
const MTL_TEXTURE_TYPE_2D: usize = 2;
/// `MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget`.
const MTL_TEXTURE_USAGE_SHADER_READ_RENDER_TARGET: usize = 1 | 4;
/// `MTLTextureStorageModeShared`.
const MTL_TEXTURE_STORAGE_MODE_SHARED: usize = 0;
/// `MTLPixelFormatRGBA8Unorm`.
const MTL_PIXEL_FORMAT_RGBA8_UNORM: usize = 70;

const GATE_UNSET: u8 = 0;
const GATE_OFF: u8 = 1;
const GATE_ON: u8 = 2;

static GATE: AtomicU8 = AtomicU8::new(GATE_UNSET);
static NEXT_SEQUENCE: AtomicU64 = AtomicU64::new(0);
static FIRST_TAKEN: AtomicBool = AtomicBool::new(false);
static DETAIL_TAKEN: AtomicBool = AtomicBool::new(false);
static DESCRIPTOR_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
static SUMMARY_DONE: AtomicBool = AtomicBool::new(false);

/// Rendered command family a command buffer or encoder carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SiteKind {
    /// Render pass / render encoder.
    Render,
    /// Compute dispatch / compute encoder.
    Compute,
    /// Blit / copy encoder.
    Blit,
    /// Drawable presentation work.
    Present,
}

impl SiteKind {
    /// Stable lowercase name used in labels and fault lines.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Render => "render",
            Self::Compute => "compute",
            Self::Blit => "blit",
            Self::Present => "present",
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::Render => 0,
            Self::Compute => 1,
            Self::Blit => 2,
            Self::Present => 3,
        }
    }

    const fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Render,
            1 => Self::Compute,
            2 => Self::Blit,
            _ => Self::Present,
        }
    }
}

/// Parses the gate value once. Only explicit truthy words arm the recorder.
fn parse_gate(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(value)
            if value.eq_ignore_ascii_case("1")
                || value.eq_ignore_ascii_case("true")
                || value.eq_ignore_ascii_case("yes")
                || value.eq_ignore_ascii_case("on")
    )
}

/// Returns whether the recorder is armed.
///
/// The steady-state path is one relaxed atomic load; the environment is read
/// only on the first call in the process.
pub fn armed() -> bool {
    match GATE.load(Ordering::Relaxed) {
        GATE_ON => true,
        GATE_OFF => false,
        _ => init_gate(),
    }
}

fn init_gate() -> bool {
    let raw = std::env::var_os(TRACE_ENV);
    let armed = parse_gate(raw.as_deref().and_then(|value| value.to_str()));
    GATE.store(if armed { GATE_ON } else { GATE_OFF }, Ordering::Relaxed);
    armed
}

/// Forces the gate for hardware tests, without touching the process environment.
///
/// Production never calls this; it exists so an integration test can prove the
/// armed and disarmed paths inside one process, where the environment is parsed
/// only once.
#[doc(hidden)]
pub fn force_gate_for_tests(armed: bool) {
    GATE.store(if armed { GATE_ON } else { GATE_OFF }, Ordering::Relaxed);
}

/// Resets every recorder latch and counter. Hardware tests only.
#[doc(hidden)]
pub fn reset_for_tests() {
    FIRST_TAKEN.store(false, Ordering::SeqCst);
    DETAIL_TAKEN.store(false, Ordering::SeqCst);
    DESCRIPTOR_UNAVAILABLE.store(false, Ordering::SeqCst);
    SUMMARY_DONE.store(false, Ordering::SeqCst);
    let mut recorder = lock_recorder();
    *recorder = Recorder::new();
}

/// `sub=<seq> kind=<kind> #<index> frame=<frame>` command-buffer label.
pub fn format_command_buffer_label(
    sequence: u64,
    kind: SiteKind,
    index: usize,
    frame: u64,
) -> String {
    format!(
        "sub={sequence} kind={} #{index} frame={frame}",
        kind.as_str()
    )
}

/// Returns `MTLCommandEncoderErrorState` as its stable name.
pub const fn error_state_name(state: i64) -> &'static str {
    match state {
        0 => "Unknown",
        1 => "Completed",
        2 => "Affected",
        3 => "Pending",
        4 => "Faulted",
        _ => "Unknown",
    }
}

/// Commits `latch` exactly once across any number of threads.
fn latch_first(latch: &AtomicBool) -> bool {
    latch
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

// ---------------------------------------------------------------------------
// Bounded encode trail
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TrailEntry {
    op: u64,
    sequence: u64,
    frame: u64,
    kind: SiteKind,
    index: usize,
    pipeline_id: u64,
    /// Stable shader identity, or `0` when unknown. Pipeline ids are 1-based,
    /// so zero is the reserved "not recorded" value in both fields.
    shader: u64,
}

#[derive(Debug, Clone, Copy)]
struct BufferBinding {
    gpu_address: u64,
    length: usize,
}

/// One buffer binding captured for a recent encoder (Cycle 82).
///
/// The ring's [`BufferBinding`] only carries the address and length that a
/// fault line has always printed. A fault line also needs the *offset* the
/// encoder actually bound and whether the binding was an argument buffer/heap,
/// because a slice placed at a cell no live binding owns is exactly an
/// `offset + length` question.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CapturedBinding {
    /// Base GPU address of the Metal allocation.
    pub gpu_address: u64,
    /// Declared byte length of that allocation.
    pub length: usize,
    /// Byte offset the encoder passed to `set*Buffer:offset:atIndex:`.
    pub offset: usize,
    /// True for the converted top-level argument buffer and heap bindings.
    pub argument: bool,
    /// True when `offset` is already past the allocation (`offset > length`).
    pub over_range: bool,
}

/// One draw captured for a recent encoder (Cycle 82).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CapturedDraw {
    /// `MTLPrimitiveType` raw value.
    pub primitive: u64,
    /// True for an indexed draw.
    pub indexed: bool,
    /// First vertex for a non-indexed draw.
    pub vertex_start: usize,
    /// Vertex count for a non-indexed draw.
    pub vertex_count: usize,
    /// Index count for an indexed draw.
    pub index_count: usize,
    /// Byte offset of the index window.
    pub index_offset: usize,
    /// Instance count.
    pub instance_count: usize,
    /// Base vertex added to every fetched index.
    pub base_vertex: isize,
    /// Base instance.
    pub base_instance: usize,
}

/// Root and implicit heap state observed at an argument-buffer bind.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapturedAbi {
    pub(crate) stage: crate::macos::device::ShaderStage,
    pub(crate) root_slot: usize,
    pub(crate) root_bound: usize,
    pub(crate) root_declared: usize,
    /// Absent, placeholder, or populated in slot order.
    pub(crate) heaps: [&'static str; 2],
    pub(crate) required_heaps: u8,
    /// Live map, or zero table, plus GPU address and byte size for t0 and u0.
    pub(crate) title: Option<CapturedTitleMemory>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CapturedTitleMemory {
    pub live: bool,
    pub table: (u64, u64),
    pub bitmap: (u64, u64),
    pub pages: u64,
    pub shares: usize,
}

/// Bounded snapshot of one recent encoder, including every resource it bound.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct CapturedEncoder {
    /// Recorder submission sequence (0 when the command buffer was unlabelled).
    pub sequence: u64,
    /// Frame the command buffer was created for.
    pub frame: u64,
    /// `render` / `compute` / `blit` / `present`.
    pub kind: &'static str,
    /// Encoder index within the command buffer.
    pub index: usize,
    /// Wire pipeline id, or 0 when unknown.
    pub pipeline_id: u64,
    /// Stable shader identity, or 0 when unknown.
    pub shader: u64,
    /// Up to [`MAX_CAPTURED_BINDINGS`] non-argument buffer bindings.
    pub bindings: Vec<CapturedBinding>,
    /// Up to [`MAX_CAPTURED_ARGUMENTS`] argument-buffer/heap bindings.
    pub arguments: Vec<CapturedBinding>,
    /// Per-stage root, heap and title-memory bindings.
    pub abi: Vec<CapturedAbi>,
    /// Up to [`MAX_CAPTURED_DRAWS`] draws.
    pub draws: Vec<CapturedDraw>,
    /// Per-stage and mesh dispatch metadata captured for the selected shader.
    pub details: Vec<String>,
}

#[derive(Debug, Clone)]
struct RecentEncoder {
    raw: usize,
    sequence: u64,
    frame: u64,
    kind: SiteKind,
    index: usize,
    pipeline_id: u64,
    shader: u64,
    bindings: Vec<CapturedBinding>,
    arguments: Vec<CapturedBinding>,
    abi: Vec<CapturedAbi>,
    draws: Vec<CapturedDraw>,
    details: Vec<String>,
}

impl RecentEncoder {
    fn snapshot(&self) -> CapturedEncoder {
        CapturedEncoder {
            sequence: self.sequence,
            frame: self.frame,
            kind: self.kind.as_str(),
            index: self.index,
            pipeline_id: self.pipeline_id,
            shader: self.shader,
            bindings: self.bindings.clone(),
            arguments: self.arguments.clone(),
            abi: self.abi.clone(),
            draws: self.draws.clone(),
            details: self.details.clone(),
        }
    }
}

#[derive(Debug, Clone)]
struct EncoderTrail {
    sequence: u64,
    op: u64,
    pipeline_id: u64,
    shader: u64,
}

/// The most recent row the ring could not keep, folded into one bounded row.
///
/// The encode trail can overflow a long boot, but a fault must still be
/// attributable: this names how many rows were omitted and the last op (kind,
/// index, pipeline, shader) the ring attempted to keep.
#[derive(Debug, Clone, Copy)]
struct OverflowFact {
    dropped: u64,
    kind: SiteKind,
    index: usize,
    pipeline_id: u64,
    shader: u64,
}

impl Default for OverflowFact {
    fn default() -> Self {
        Self {
            dropped: 0,
            kind: SiteKind::Blit,
            index: 0,
            pipeline_id: 0,
            shader: 0,
        }
    }
}

/// Pure ring used by the recorder and the unit tests.
#[derive(Debug, Default)]
struct TrailRing {
    entries: VecDeque<TrailEntry>,
    per_submission: HashMap<u64, usize>,
    overflow: u64,
    overflow_last: Option<OverflowFact>,
}

impl TrailRing {
    fn new() -> Self {
        Self::default()
    }

    /// Folds one omitted row into the bounded overflow aggregate.
    fn record_overflow(&mut self, entry: &TrailEntry) {
        self.overflow = self.overflow.saturating_add(1);
        let aggregate = self.overflow_last.get_or_insert_with(OverflowFact::default);
        aggregate.dropped = aggregate.dropped.saturating_add(1);
        aggregate.kind = entry.kind;
        aggregate.index = entry.index;
        aggregate.pipeline_id = entry.pipeline_id;
        aggregate.shader = entry.shader;
    }

    /// Appends one op, enforcing both the per-submission and global caps.
    fn push(&mut self, mut entry: TrailEntry, next_op: &mut u64) -> Option<u64> {
        if self.per_submission.get(&entry.sequence).copied().unwrap_or(0) >= MAX_TRAIL_PER_SUB {
            self.record_overflow(&entry);
            return None;
        }
        if self.entries.len() >= MAX_TRAIL_ENTRIES {
            if let Some(old) = self.entries.pop_front()
                && let Some(old_count) = self.per_submission.get_mut(&old.sequence)
            {
                *old_count = old_count.saturating_sub(1);
            }
            self.record_overflow(&entry);
        }
        let count = self.per_submission.entry(entry.sequence).or_insert(0);
        *count = count.saturating_add(1);
        entry.op = *next_op;
        *next_op = next_op.saturating_add(1);
        self.entries.push_back(entry.clone());
        Some(entry.op)
    }

    /// The row stored for `op`, if it is still inside the ring.
    fn entry(&self, op: u64) -> Option<&TrailEntry> {
        self.entries.iter().rev().find(|entry| entry.op == op)
    }

    /// Replaces the pipeline/shader identity of the row stored for `op`.
    ///
    /// Returns `false` when the row has already been evicted; the caller still
    /// keeps the live encoder record and its Metal label.
    fn set_identity(&mut self, op: u64, pipeline_id: u64, shader: u64) -> bool {
        for entry in self.entries.iter_mut().rev() {
            if entry.op == op {
                entry.pipeline_id = pipeline_id;
                entry.shader = shader;
                return true;
            }
            // Ops increase monotonically, so once a row is older than the
            // target the target is gone.
            if entry.op < op {
                break;
            }
        }
        false
    }

    fn entries_for(&self, sequence: u64) -> Vec<TrailEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.sequence == sequence)
            .cloned()
            .collect()
    }

    fn overflow_fact(&self) -> Option<OverflowFact> {
        self.overflow_last
    }
}

// ---------------------------------------------------------------------------
// Distinct signatures
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct SignatureSet {
    signatures: Vec<String>,
    dropped: u64,
}

impl SignatureSet {
    /// Records a signature if it is new and the cap allows it. Returns `true`
    /// when the caller should emit a `gpu_fault next` line.
    fn insert(&mut self, signature: String) -> bool {
        if self.signatures.iter().any(|known| *known == signature) {
            return false;
        }
        if self.signatures.len() >= MAX_SIGNATURES {
            self.dropped = self.dropped.saturating_add(1);
            return false;
        }
        self.signatures.push(signature);
        true
    }

    fn len(&self) -> usize {
        self.signatures.len()
    }
}

// ---------------------------------------------------------------------------
// Recorder state
// ---------------------------------------------------------------------------

struct Recorder {
    submissions: HashMap<usize, (u64, u64)>,
    submission_order: VecDeque<usize>,
    encoders: HashMap<usize, EncoderTrail>,
    bindings: HashMap<u64, Vec<BufferBinding>>,
    /// Bounded most-recent encoders, independent of the global trail ring.
    ///
    /// The ring can overflow on a long boot; the faulted encoder is the last
    /// one executed, so this list always retains it together with its bindings
    /// and draw ranges.
    recent: VecDeque<RecentEncoder>,
    /// Stable shader identity a mesh pipeline handle was registered with.
    ///
    /// The wire handle is not a shader, so the recorder stores the identity the
    /// registration path already produced (`shader_id` of the mesh entry point).
    /// A lookup here keeps the encoding path allocation-free while still naming
    /// the real stage when the production bind site only knows the handle.
    pipeline_shaders: HashMap<u64, u64>,
    ring: TrailRing,
    next_op: u64,
    signatures: SignatureSet,
    errors: u64,
    first_frame: u64,
    first_sequence: u64,
    suppressed: u64,
}

impl Recorder {
    fn new() -> Self {
        Self {
            submissions: HashMap::new(),
            submission_order: VecDeque::new(),
            encoders: HashMap::new(),
            bindings: HashMap::new(),
            recent: VecDeque::new(),
            pipeline_shaders: HashMap::new(),
            ring: TrailRing::new(),
            next_op: 1,
            signatures: SignatureSet {
                signatures: Vec::new(),
                dropped: 0,
            },
            errors: 0,
            first_frame: 0,
            first_sequence: 0,
            suppressed: 0,
        }
    }

    fn remember_submission(&mut self, raw: usize, sequence: u64, frame: u64) {
        if self.submissions.len() >= MAX_SUBMISSIONS
            && let Some(oldest) = self.submission_order.pop_front()
        {
            self.submissions.remove(&oldest);
        }
        self.submissions.insert(raw, (sequence, frame));
        self.submission_order.push_back(raw);
    }

    fn forget_submission(&mut self, raw: usize) -> Option<(u64, u64)> {
        self.submissions.remove(&raw)
    }

    fn sequence_for(&self, raw: usize) -> (u64, u64) {
        self.submissions
            .get(&raw)
            .copied()
            .unwrap_or((0, 0))
    }

    fn remember_encoder(
        &mut self,
        raw: usize,
        sequence: u64,
        op: u64,
        pipeline_id: u64,
        shader: u64,
    ) {
        let (kind, index, frame) = self
            .ring
            .entry(op)
            .map(|entry| (entry.kind, entry.index, entry.frame))
            .unwrap_or((SiteKind::Blit, 0, 0));
        self.insert_encoder_record(
            raw,
            EncoderTrail {
                sequence,
                op,
                pipeline_id,
                shader,
            },
        );
        self.bindings.entry(op).or_default();
        self.remember_recent(raw, sequence, frame, kind, index, pipeline_id, shader);
    }

    /// Keeps the recent capture of an encoder whose ring push was refused.
    ///
    /// A full encode ring silently refuses new rows; the faulted encoder is
    /// still the newest executed one, so its recent capture must be created
    /// even though no trail row exists. `op == 0` is the reserved "no ring
    /// row" value (no ring op is ever zero).
    fn remember_overflowed_encoder(
        &mut self,
        raw: usize,
        sequence: u64,
        frame: u64,
        kind: SiteKind,
        index: usize,
        pipeline_id: u64,
        shader: u64,
    ) {
        self.insert_encoder_record(
            raw,
            EncoderTrail {
                sequence,
                op: 0,
                pipeline_id,
                shader,
            },
        );
        self.remember_recent(raw, sequence, frame, kind, index, pipeline_id, shader);
    }

    fn insert_encoder_record(&mut self, raw: usize, trail: EncoderTrail) {
        if self.encoders.len() >= MAX_ENCODERS {
            self.encoders.clear();
            self.bindings.clear();
        }
        self.encoders.insert(raw, trail);
    }

    /// Appends a bounded snapshot. Encoding updates always target the newest
    /// occurrence of a raw pointer. Older submissions can still report errors
    /// after Metal has reused that encoder pointer.
    fn remember_recent(
        &mut self,
        raw: usize,
        sequence: u64,
        frame: u64,
        kind: SiteKind,
        index: usize,
        pipeline_id: u64,
        shader: u64,
    ) {
        self.recent.push_back(RecentEncoder {
            raw,
            sequence,
            frame,
            kind,
            index,
            pipeline_id,
            shader,
            bindings: Vec::new(),
            arguments: Vec::new(),
            abi: Vec::new(),
            draws: Vec::new(),
            details: Vec::new(),
        });
        while self.recent.len() > MAX_RECENT_ENCODERS {
            self.recent.pop_front();
        }
    }

    fn recent_mut(&mut self, raw: usize) -> Option<&mut RecentEncoder> {
        self.recent
            .iter_mut()
            .rev()
            .find(|encoder| encoder.raw == raw)
    }

    fn note_recent_binding(&mut self, raw: usize, binding: CapturedBinding) {
        let Some(encoder) = self.recent_mut(raw) else {
            return;
        };
        let list = if binding.argument {
            &mut encoder.arguments
        } else {
            &mut encoder.bindings
        };
        let limit = if binding.argument {
            MAX_CAPTURED_ARGUMENTS
        } else {
            MAX_CAPTURED_BINDINGS
        };
        if list.len() < limit {
            list.push(binding);
        }
    }

    fn note_recent_draw(&mut self, raw: usize, draw: CapturedDraw) {
        let Some(encoder) = self.recent_mut(raw) else {
            return;
        };
        if encoder.draws.len() < MAX_CAPTURED_DRAWS {
            encoder.draws.push(draw);
        }
    }

    fn update_recent_identity(&mut self, raw: usize, pipeline_id: u64, shader: u64) {
        if let Some(encoder) = self.recent_mut(raw) {
            if encoder.pipeline_id != pipeline_id {
                encoder.abi.clear();
            }
            encoder.pipeline_id = pipeline_id;
            encoder.shader = shader;
        }
    }

    fn recent_snapshots(&self) -> Vec<CapturedEncoder> {
        self.recent
            .iter()
            .map(RecentEncoder::snapshot)
            .collect()
    }

    /// Records the stable shader identity of one registered mesh pipeline.
    ///
    /// Called by the registration path, which is the only place that knows the
    /// entry point name. The identity is later resolved by
    /// [`Self::update_encoder_identity`] when a bind site can name the pipeline
    /// handle but not its shader. `0` is the reserved unknown value and is never
    /// stored.
    fn note_pipeline_shader(&mut self, pipeline_id: u64, shader: u64) {
        if pipeline_id == 0 || shader == 0 {
            return;
        }
        self.pipeline_shaders.insert(pipeline_id, shader);
    }

    /// Stable shader identity registered for a pipeline handle, if any.
    fn shader_for_pipeline(&self, pipeline_id: u64) -> Option<u64> {
        (pipeline_id != 0)
            .then(|| self.pipeline_shaders.get(&pipeline_id).copied())
            .flatten()
    }

    /// Records the pipeline and/or shader an already-created encoder now has.
    ///
    /// Returns the new Metal label to install, or `None` when the pointer is
    /// not a recorder-created encoder or the identity did not change. When the
    /// encoder already carried a *different* real pipeline id, the previous row
    /// stays in the trail and the new identity is appended, so the pre-update
    /// evidence is never rewritten.
    fn update_encoder_identity(
        &mut self,
        raw: usize,
        pipeline: Option<u64>,
        shader: Option<u64>,
    ) -> Option<String> {
        let (sequence, old_op, old_pipeline, old_shader) = {
            let record = self.encoders.get(&raw)?;
            (record.sequence, record.op, record.pipeline_id, record.shader)
        };
        let new_pipeline = pipeline.unwrap_or(old_pipeline);
        let new_shader = shader.unwrap_or(old_shader);
        if new_pipeline == old_pipeline && new_shader == old_shader {
            return None;
        }
        let (kind, index, frame) = self
            .ring
            .entry(old_op)
            .map(|entry| (entry.kind, entry.index, entry.frame))
            .or_else(|| {
                self.recent_mut(raw)
                    .map(|entry| (entry.kind, entry.index, entry.frame))
            })
            .unwrap_or((SiteKind::Blit, 0, 0));
        let new_op = if old_pipeline != 0 && new_pipeline != old_pipeline {
            let mut next_op = self.next_op;
            let pushed = self.ring.push(
                TrailEntry {
                    op: 0,
                    sequence,
                    frame,
                    kind,
                    index,
                    pipeline_id: new_pipeline,
                    shader: new_shader,
                },
                &mut next_op,
            );
            self.next_op = next_op;
            match pushed {
                Some(op) => {
                    // Buffers bound after this pipeline change belong to the
                    // new row, so it needs its own binding slot.
                    self.bindings.entry(op).or_default();
                    op
                }
                None => {
                    // The ring is full: keep the most recent identity on the
                    // existing row instead of losing both.
                    self.ring.set_identity(old_op, new_pipeline, new_shader);
                    old_op
                }
            }
        } else {
            self.ring.set_identity(old_op, new_pipeline, new_shader);
            old_op
        };
        if let Some(record) = self.encoders.get_mut(&raw) {
            record.op = new_op;
            record.pipeline_id = new_pipeline;
            record.shader = new_shader;
        }
        self.update_recent_identity(raw, new_pipeline, new_shader);
        Some(encoder_label(index, kind, new_pipeline, new_shader))
    }

    fn note_binding(&mut self, raw: usize, binding: CapturedBinding) {
        self.note_recent_binding(raw, binding);
        // The ring keeps the older, address/length-only shape. Argument
        // buffers are named separately in the recent capture, so the existing
        // `bufs=` field stays the non-argument binding list it always was.
        if binding.argument {
            return;
        }
        let Some(encoder) = self.encoders.get(&raw) else {
            return;
        };
        if encoder.sequence == 0 {
            return;
        }
        // `op == 0` is a recent capture created after the ring refused a row;
        // there is no ring binding slot to fill.
        if encoder.op == 0 {
            return;
        }
        let Some(bindings) = self.bindings.get_mut(&encoder.op) else {
            return;
        };
        if bindings.len() < MAX_FAULTED_BUFFERS {
            bindings.push(BufferBinding {
                gpu_address: binding.gpu_address,
                length: binding.length,
            });
        }
    }

    fn trail_facts(&self, sequence: u64) -> Vec<TrailFact> {
        self.ring
            .entries_for(sequence)
            .into_iter()
            .map(|entry| {
                let buffers = self
                    .bindings
                    .get(&entry.op)
                    .map(|buffers| {
                        buffers
                            .iter()
                            .map(|binding| (binding.gpu_address, binding.length))
                            .collect()
                    })
                    .unwrap_or_default();
                TrailFact {
                    label: encoder_label(
                        entry.index,
                        entry.kind,
                        entry.pipeline_id,
                        entry.shader,
                    ),
                    kind: entry.kind,
                    index: entry.index,
                    pipeline_id: entry.pipeline_id,
                    shader: entry.shader,
                    frame: entry.frame,
                    buffers,
                }
            })
            .collect()
    }
}

impl Default for Recorder {
    fn default() -> Self {
        Self::new()
    }
}

static RECORDER: std::sync::OnceLock<Mutex<Recorder>> = std::sync::OnceLock::new();

fn lock_recorder() -> MutexGuard<'static, Recorder> {
    RECORDER
        .get_or_init(|| Mutex::new(Recorder::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// ---------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------

/// Renders a pipeline id for a label, never fabricating a real-looking zero.
///
/// Registered pipeline ids are 1-based (`next_id` starts at 1), so `0` is the
/// reserved "unknown" value and is printed as `?`.
fn pipeline_field(pipeline_id: u64) -> String {
    if pipeline_id == 0 {
        "?".to_string()
    } else {
        pipeline_id.to_string()
    }
}

/// `pass={index} kind={kind} pipe={id} shader={identity}`.
///
/// Unknown pipeline/shader identities render as `?`, never as `0`, so a fault
/// line cannot mistake an unwired site for pipeline zero.
fn encoder_label(index: usize, kind: SiteKind, pipeline_id: u64, shader: u64) -> String {
    let mut label = format!(
        "pass={index} kind={} pipe={}",
        kind.as_str(),
        pipeline_field(pipeline_id)
    );
    if shader == 0 {
        label.push_str(" shader=?");
    } else {
        label.push_str(&format!(" shader={shader:016x}"));
    }
    label
}

/// Stable FNV-1a identity for one shader entry point.
///
/// The hash depends only on the entry name, so the same lowering yields the
/// same `shader=` value across boots and processes. Allocation-free.
pub fn shader_id(entry: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in entry.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Stable FNV-1a identity of one stage library's bytes (Cycle 79).
///
/// Every title entry point is named `main`, so [`shader_id`] of the entry is
/// one constant (`1f5962a2ce9803c8`) for every pipeline; the library bytes are
/// what tell two shaders apart. Deterministic across boots for the same
/// translation.
pub fn shader_id_of_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Sets `-[NSObject setLabel:]` when armed. Shared by queues and command buffers.
fn set_label(target: objc::Id, label: &str) {
    if target.is_null() {
        return;
    }
    if let Some(text) = objc::nsstring(label) {
        // SAFETY: `target` is a live Metal object that responds to `setLabel:`;
        // `text` is a retained `NSString`.
        unsafe { objc::msg_send_void_1(target, objc::sel(c"setLabel:"), text.as_raw()) };
    }
}

/// Labels one `MTLCommandQueue` at creation so a fault line can name it.
pub fn label_queue(queue: objc::Id, label: &str) {
    if armed() {
        set_label(queue, &format!("queue={label}"));
    }
}

// ---------------------------------------------------------------------------
// Command buffer creation
// ---------------------------------------------------------------------------

/// Creates one `MTLCommandBuffer` and, while armed, attaches the recorder.
///
/// Disarmed this is exactly `-[MTLCommandQueue commandBuffer]`, so existing
/// behaviour and labels are untouched.
pub fn create_command_buffer(
    queue: objc::Id,
    queue_label: &str,
    kind: SiteKind,
    index: usize,
    frame: u64,
) -> objc::Id {
    if !armed() {
        // SAFETY: `queue` is a live `MTLCommandQueue`.
        return unsafe { objc::msg_send_id_0(queue, objc::sel(c"commandBuffer")) };
    }
    create_armed(queue, queue_label, kind, index, frame, true)
}

/// Creates one unretained command buffer for the hardware fault probe.
///
/// `retainedReferences = NO` means the caller owns resource lifetime; the probe
/// releases a bound buffer before commit, the documented cause of
/// `MTLCommandBufferErrorInvalidResource`. Production never calls this, and the
/// recorder never weakens retention for a real submission.
#[doc(hidden)]
pub fn create_unretained_command_buffer(
    queue: objc::Id,
    queue_label: &str,
    kind: SiteKind,
    index: usize,
    frame: u64,
) -> objc::Id {
    if !armed() {
        // SAFETY: `queue` is a live `MTLCommandQueue`; the default path retains
        // its resources, so the probe cannot fault when the gate is off.
        return unsafe { objc::msg_send_id_0(queue, objc::sel(c"commandBuffer")) };
    }
    create_armed(queue, queue_label, kind, index, frame, false)
}

fn create_armed(
    queue: objc::Id,
    queue_label: &str,
    kind: SiteKind,
    index: usize,
    frame: u64,
    retained: bool,
) -> objc::Id {
    let sequence = NEXT_SEQUENCE.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    let label = format_command_buffer_label(sequence, kind, index, frame);
    let descriptor_cb = create_with_descriptor(queue, &label, retained);
    let command_buffer = match descriptor_cb {
        Some(command_buffer) => command_buffer,
        None => {
            DESCRIPTOR_UNAVAILABLE.store(true, Ordering::Relaxed);
            // SAFETY: `queue` is a live `MTLCommandQueue`.
            unsafe { objc::msg_send_id_0(queue, objc::sel(c"commandBuffer")) }
        }
    };
    if command_buffer.is_null() {
        return command_buffer;
    }
    // A direct label keeps the fallback path attributed too; `setLabel:` is a
    // no-op when Metal already copied the descriptor's label.
    set_label(command_buffer, &label);
    lock_recorder().remember_submission(command_buffer as usize, sequence, frame);
    attach_completion_handler(command_buffer, sequence, frame, kind, index, queue_label);
    command_buffer
}

/// Creates a labelled descriptor-backed command buffer, or `None` when the
/// descriptor class or `commandBufferWithDescriptor:` is unavailable.
fn create_with_descriptor(queue: objc::Id, _label: &str, retained: bool) -> Option<objc::Id> {
    let class = objc::class(c"MTLCommandBufferDescriptor");
    if class.is_null() {
        return None;
    }
    // SAFETY: `class` is `MTLCommandBufferDescriptor` and both selectors are
    // documented NSObject/Metal entry points.
    if !unsafe { objc::msg_send_responds_to(queue, objc::sel(c"commandBufferWithDescriptor:")) } {
        return None;
    }
    // SAFETY: `alloc`/`init` return a retained (+1) descriptor.
    let raw = unsafe { objc::msg_send_id_0(class, objc::sel(c"alloc")) };
    if raw.is_null() {
        return None;
    }
    // SAFETY: `raw` is a freshly allocated descriptor.
    let initialized = unsafe { objc::msg_send_id_0(raw, objc::sel(c"init")) };
    if initialized.is_null() {
        return None;
    }
    let descriptor = objc::ObjcObject::from_retained(initialized)?;
    // SAFETY: `descriptor` is a live `MTLCommandBufferDescriptor`.
    unsafe {
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setErrorOptions:"),
            MTL_COMMAND_BUFFER_ERROR_OPTION_ENCODER_EXECUTION_STATUS,
        );
        objc::msg_send_void_u8(
            descriptor.as_raw(),
            objc::sel(c"setRetainedReferences:"),
            u8::from(retained),
        );
    }
    // SAFETY: `queue` is a live `MTLCommandQueue`; the selector is available
    // (checked above) and `descriptor` is a live descriptor.
    let created =
        unsafe { objc::msg_send_id_1(queue, objc::sel(c"commandBufferWithDescriptor:"), descriptor.as_raw()) };
    if created.is_null() { None } else { Some(created) }
}

// ---------------------------------------------------------------------------
// Completion handler
// ---------------------------------------------------------------------------

#[repr(C)]
struct FaultBlock {
    isa: *const std::ffi::c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*mut FaultBlock, objc::Id),
    descriptor: *const FaultBlockDescriptor,
    sequence: u64,
    frame: u64,
    kind: u8,
    index: usize,
    queue_len: usize,
    queue_label: [u8; 32],
}

#[repr(C)]
struct FaultBlockDescriptor {
    reserved: usize,
    size: usize,
}

static FAULT_BLOCK_DESCRIPTOR: FaultBlockDescriptor = FaultBlockDescriptor {
    reserved: 0,
    size: std::mem::size_of::<FaultBlock>(),
};

// `_NSConcreteStackBlock` is the libclosure class object every stack block
// literal carries as `isa`; the address is all we need.
unsafe extern "C" {
    static _NSConcreteStackBlock: *const std::ffi::c_void;
}

fn attach_completion_handler(
    command_buffer: objc::Id,
    sequence: u64,
    frame: u64,
    kind: SiteKind,
    index: usize,
    queue_label: &str,
) {
    let mut bytes = [0u8; 32];
    let source = queue_label.as_bytes();
    let len = source.len().min(bytes.len());
    let len = if source.len() > bytes.len() {
        let mut end = len;
        while end > 0 && !queue_label.is_char_boundary(end) {
            end -= 1;
        }
        end
    } else {
        len
    };
    bytes[..len].copy_from_slice(&source[..len]);
    let block = FaultBlock {
        // SAFETY: `_NSConcreteStackBlock` is the libclosure class object; its
        // address is the `isa` every stack block literal carries.
        isa: std::ptr::addr_of!(_NSConcreteStackBlock).cast(),
        flags: 0,
        reserved: 0,
        invoke: fault_block_invoke,
        descriptor: &FAULT_BLOCK_DESCRIPTOR,
        sequence,
        frame,
        kind: kind.code(),
        index,
        queue_len: len,
        queue_label: bytes,
    };
    // SAFETY: `command_buffer` is live and uncommitted; the stack literal is
    // copied by `addCompletedHandler:` before this frame returns. Metal runs
    // every attached handler, so the transport's own handler is never replaced.
    unsafe {
        objc::msg_send_void_1(
            command_buffer,
            objc::sel(c"addCompletedHandler:"),
            std::ptr::addr_of!(block).cast_mut().cast(),
        );
    }
}

unsafe extern "C" fn fault_block_invoke(block: *mut FaultBlock, command_buffer: objc::Id) {
    // SAFETY: libdispatch invokes a block literal built by
    // `attach_completion_handler`; `block` names those captured fields.
    let captured = unsafe { &*block };
    let queue_label = std::str::from_utf8(&captured.queue_label[..captured.queue_len.min(32)])
        .unwrap_or("?");
    // SAFETY: `command_buffer` is the completed command buffer this handler was
    // attached to; it is live for the duration of the handler.
    unsafe {
        on_completion(
            captured.sequence,
            captured.frame,
            SiteKind::from_code(captured.kind),
            captured.index,
            queue_label,
            command_buffer,
        );
    }
}

unsafe fn on_completion(
    sequence: u64,
    frame: u64,
    kind: SiteKind,
    index: usize,
    queue_label: &str,
    command_buffer: objc::Id,
) {
    // SAFETY: `command_buffer` is live; `status` is an immutable property.
    let status = unsafe { objc::msg_send_usize_0(command_buffer, objc::sel(c"status")) };
    {
        let mut recorder = lock_recorder();
        recorder.forget_submission(command_buffer as usize);
        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            recorder.errors = recorder.errors.saturating_add(1);
        }
    }
    if status != MTL_COMMAND_BUFFER_STATUS_ERROR {
        return;
    }
    // SAFETY: the command buffer completed with an error; `error` is a live
    // `NSError *` and the userInfo encoder info is safe to read until the
    // handler returns.
    let facts = unsafe {
        collect_fault_facts(
            sequence,
            frame,
            kind,
            index,
            queue_label,
            command_buffer,
        )
    };
    if latch_first(&FIRST_TAKEN) {
        {
            let mut recorder = lock_recorder();
            recorder.first_frame = frame;
            recorder.first_sequence = sequence;
        }
        let line = first_line(&facts);
        emit(&line);
    } else {
        let signature = follow_up_signature(&facts);
        let (emit_line, suppressed) = {
            let mut recorder = lock_recorder();
            let is_new = recorder.signatures.insert(signature);
            if !is_new {
                recorder.suppressed = recorder.suppressed.saturating_add(1);
            }
            (is_new, recorder.signatures.dropped)
        };
        if emit_line {
            emit(&next_line(&facts, suppressed));
        }
    }
    emit_details(&facts);
}

#[derive(Debug, Clone)]
struct TrailFact {
    label: String,
    kind: SiteKind,
    index: usize,
    pipeline_id: u64,
    shader: u64,
    frame: u64,
    buffers: Vec<(u64, usize)>,
}

#[derive(Debug, Clone)]
struct EncoderFact {
    label: String,
    state: i64,
    signposts: String,
}

#[derive(Debug, Clone, Default)]
struct FaultFacts {
    sequence: u64,
    frame: u64,
    kind: SiteKind,
    index: usize,
    queue: String,
    domain: String,
    code: i64,
    description: String,
    encoders: Vec<EncoderFact>,
    trail: Vec<TrailFact>,
    /// Most recent bounded encoders and their bound resources. This survives
    /// any encode-ring overflow, so the faulted encoder is still named.
    recent: Vec<CapturedEncoder>,
    ring_overflow: u64,
    overflow: Option<OverflowFact>,
}

impl Default for SiteKind {
    fn default() -> Self {
        Self::Blit
    }
}

unsafe fn collect_fault_facts(
    sequence: u64,
    frame: u64,
    kind: SiteKind,
    index: usize,
    queue_label: &str,
    command_buffer: objc::Id,
) -> FaultFacts {
    // SAFETY: `[command_buffer error]` returns null or an autoreleased `NSError *`.
    let error_raw = unsafe { objc::msg_send_id_0(command_buffer, objc::sel(c"error")) };
    let (domain, code, description) = unsafe { read_error(error_raw) };
    let encoders = unsafe { read_encoder_infos(error_raw) };
    let (trail, recent, ring_overflow, overflow) = {
        let recorder = lock_recorder();
        (
            recorder.trail_facts(sequence),
            recorder
                .recent
                .iter()
                .filter(|capture| capture.sequence == sequence)
                .map(RecentEncoder::snapshot)
                .collect(),
            recorder.ring.overflow,
            recorder.ring.overflow_fact(),
        )
    };
    FaultFacts {
        sequence,
        frame,
        kind,
        index,
        queue: queue_label.to_string(),
        domain,
        code,
        description,
        encoders,
        trail,
        recent,
        ring_overflow,
        overflow,
    }
}

unsafe fn read_error(error: objc::Id) -> (String, i64, String) {
    if error.is_null() {
        return ("?".to_string(), 0, "no NSError".to_string());
    }
    // SAFETY: `error` is a live `NSError`; `domain` returns a live `NSString *`.
    let domain_raw = unsafe { objc::msg_send_id_0(error, objc::sel(c"domain")) };
    let domain = unsafe { nsstring(domain_raw) }.unwrap_or_else(|| "?".to_string());
    // SAFETY: `error` is live; `code` is an `NSInteger`.
    let code = unsafe { objc::msg_send_u64_0(error, objc::sel(c"code")) } as i64;
    // SAFETY: `error` is live; `localizedDescription` is sanitised by the caller.
    let description = unsafe { objc::nserror_message(error) };
    (domain, code, description)
}

unsafe fn read_encoder_infos(error: objc::Id) -> Vec<EncoderFact> {
    if error.is_null() {
        return Vec::new();
    }
    // SAFETY: `error` is live; `userInfo` returns a live `NSDictionary *`.
    let user_info = unsafe { objc::msg_send_id_0(error, objc::sel(c"userInfo")) };
    if user_info.is_null() {
        return Vec::new();
    }
    let mut list: objc::Id = std::ptr::null_mut();
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        static MTLCommandBufferEncoderInfoErrorKey: *const std::ffi::c_void;
    }
    // SAFETY: the constant is exported by the Metal framework; its value is the
    // `NSString *` key. When unavailable the array is found by shape below.
    let key = unsafe { MTLCommandBufferEncoderInfoErrorKey };
    if !key.is_null() {
        // SAFETY: `user_info` is a live dictionary; `objectForKey:` returns the
        // array under the Metal key or nil.
        list = unsafe {
            objc::msg_send_id_1(user_info, objc::sel(c"objectForKey:"), key as *mut std::ffi::c_void)
        };
    }
    if list.is_null() {
        // SAFETY: `allValues` returns a live `NSArray *`; the encoder-info array
        // is the only array of objects exposing `errorState`.
        let values = unsafe { objc::msg_send_id_0(user_info, objc::sel(c"allValues")) };
        if values.is_null() {
            return Vec::new();
        }
        // SAFETY: `values` is a live `NSArray *`.
        let count = unsafe { objc::msg_send_usize_0(values, objc::sel(c"count")) };
        for position in 0..count.min(MAX_ENCODER_INFOS) {
            // SAFETY: `position` is in bounds of the live array.
            let candidate =
                unsafe { objc::msg_send_id_usize(values, objc::sel(c"objectAtIndex:"), position) };
            if candidate.is_null() {
                continue;
            }
            // SAFETY: `candidate` is a live Objective-C object.
            if unsafe { objc::msg_send_responds_to(candidate, objc::sel(c"errorState")) } {
                list = candidate;
                break;
            }
        }
    }
    if list.is_null() {
        return Vec::new();
    }
    // SAFETY: `list` is a live `NSArray *` of `MTLCommandBufferEncoderInfo`.
    let count = unsafe { objc::msg_send_usize_0(list, objc::sel(c"count")) };
    let mut infos = Vec::with_capacity(count.min(MAX_ENCODER_INFOS));
    for position in 0..count.min(MAX_ENCODER_INFOS) {
        // SAFETY: `position` is in bounds of the live array.
        let info = unsafe { objc::msg_send_id_usize(list, objc::sel(c"objectAtIndex:"), position) };
        if info.is_null() {
            continue;
        }
        // SAFETY: `info` is a live `MTLCommandBufferEncoderInfo`.
        let label_raw = unsafe { objc::msg_send_id_0(info, objc::sel(c"label")) };
        let label = unsafe { nsstring(label_raw) }.unwrap_or_else(|| "?".to_string());
        // SAFETY: `info` is live; `errorState` is an `NSInteger`.
        let state = unsafe { objc::msg_send_u64_0(info, objc::sel(c"errorState")) } as i64;
        let signposts = unsafe { read_signposts(info) };
        infos.push(EncoderFact {
            label,
            state,
            signposts,
        });
    }
    infos
}

unsafe fn read_signposts(info: objc::Id) -> String {
    // SAFETY: `info` is a live `MTLCommandBufferEncoderInfo`; `debugSignposts`
    // returns a live `NSArray<NSString *> *`.
    let array = unsafe { objc::msg_send_id_0(info, objc::sel(c"debugSignposts")) };
    if array.is_null() {
        return String::new();
    }
    // SAFETY: `array` is live.
    let count = unsafe { objc::msg_send_usize_0(array, objc::sel(c"count")) };
    let mut parts = Vec::new();
    for position in 0..count.min(8) {
        // SAFETY: `position` is in bounds of the live array.
        let text = unsafe { objc::msg_send_id_usize(array, objc::sel(c"objectAtIndex:"), position) };
        if let Some(text) = unsafe { nsstring(text) } {
            parts.push(text);
        }
    }
    parts.join("|")
}

unsafe fn nsstring(text: objc::Id) -> Option<String> {
    if text.is_null() {
        return None;
    }
    // SAFETY: `text` is a live `NSString *`; `UTF8String` returns a NUL-terminated
    // UTF-8 pointer valid while the autorelease pool lives.
    let cstr = unsafe { objc::msg_send_cstr_0(text, objc::sel(c"UTF8String")) };
    if cstr.is_null() {
        return None;
    }
    // SAFETY: `cstr` is a valid NUL-terminated C string.
    Some(unsafe { CStr::from_ptr(cstr) }.to_string_lossy().into_owned())
}

// ---------------------------------------------------------------------------
// Line formatting
// ---------------------------------------------------------------------------

/// Rebuilds the exact Metal label a [`CapturedEncoder`] was created with.
fn captured_label(capture: &CapturedEncoder) -> String {
    let mut label = format!(
        "pass={} kind={} pipe={}",
        capture.index,
        capture.kind,
        pipeline_field(capture.pipeline_id)
    );
    if capture.shader == 0 {
        label.push_str(" shader=?");
    } else {
        label.push_str(&format!(" shader={:016x}", capture.shader));
    }
    label
}

/// Appends one address/length/offset binding list under `tag`.
fn append_bindings(line: &mut String, tag: &str, bindings: &[CapturedBinding]) {
    if bindings.is_empty() {
        return;
    }
    line.push(' ');
    line.push_str(tag);
    line.push('=');
    for (position, binding) in bindings.iter().enumerate() {
        if position > 0 {
            line.push(',');
        }
        line.push_str(&format!(
            "0x{:x}@{}",
            binding.gpu_address, binding.length
        ));
        if binding.offset != 0 {
            line.push_str(&format!("+{}", binding.offset));
        }
        if binding.over_range {
            line.push('!');
        }
    }
}

/// Appends the bounded bindings and draw ranges captured for one encoder.
fn append_capture(line: &mut String, capture: &CapturedEncoder) {
    line.push_str(&format!(" pipe={}", pipeline_field(capture.pipeline_id)));
    if capture.shader == 0 {
        line.push_str(" shader=?");
    } else {
        line.push_str(&format!(" shader={:016x}", capture.shader));
    }
    for abi in &capture.abi {
        use std::fmt::Write as _;
        let _ = write!(
            line,
            " abi={:?}:root{}:{}/{}:heaps={},{}:required={:#x}",
            abi.stage,
            abi.root_slot,
            abi.root_bound,
            abi.root_declared,
            abi.heaps[0],
            abi.heaps[1],
            abi.required_heaps,
        );
        if let Some(CapturedTitleMemory {
            live,
            table: (table, table_bytes),
            bitmap: (bitmap, bitmap_bytes),
            pages,
            shares,
        }) = abi.title
        {
            let kind = if live { "live" } else { "null" };
            let _ = write!(
                line,
                " memory_space={kind}:t0=0x{table:x}@{table_bytes}:u0=0x{bitmap:x}@{bitmap_bytes}:pages={pages}:shares={shares}",
            );
        }
    }
    append_bindings(line, "bufs", &capture.bindings);
    append_bindings(line, "argbuf", &capture.arguments);
    if !capture.draws.is_empty() {
        line.push_str(" draws=");
        for (position, draw) in capture.draws.iter().enumerate() {
            if position > 0 {
                line.push(',');
            }
            if draw.indexed {
                line.push_str(&format!(
                    "idx:prim={}:i={}@{}+v{}:inst={}:bi={}",
                    draw.primitive,
                    draw.index_count,
                    draw.index_offset,
                    draw.base_vertex,
                    draw.instance_count,
                    draw.base_instance
                ));
            } else {
                line.push_str(&format!(
                    "dr:prim={}:v={}+{}:inst={}:bi={}",
                    draw.primitive,
                    draw.vertex_start,
                    draw.vertex_count,
                    draw.instance_count,
                    draw.base_instance
                ));
            }
        }
    }
}

fn detailed_encoders(facts: &FaultFacts) -> impl Iterator<Item = (&EncoderFact, &CapturedEncoder)> {
    // A hang may report only Affected. Prefer a named Faulted encoder when
    // one exists, then include completed peers for comparison.
    let implicated = if facts.encoders.iter().any(|info| info.state == 4) {
        4
    } else {
        2
    };
    // Match Metal's label since render and compute indices are independent.
    [implicated, 1]
        .into_iter()
        .flat_map(|state| facts.encoders.iter().filter(move |info| info.state == state))
        .filter_map(|info| {
            facts
                .recent
                .iter()
                .rev()
                .find(|capture| !capture.details.is_empty() && captured_label(capture) == info.label)
                .map(|capture| (info, capture))
        })
        .take(MAX_DETAIL_ENCODERS)
}

fn emit_details(facts: &FaultFacts) {
    if detail_shaders().is_empty() || DETAIL_TAKEN.load(Ordering::Acquire) {
        return;
    }
    let mut encoders = detailed_encoders(facts).peekable();
    if !encoders.peek().is_some_and(|(info, _)| matches!(info.state, 2 | 4))
        || !latch_first(&DETAIL_TAKEN)
    {
        return;
    }
    for (info, capture) in encoders {
        for (row, detail) in capture.details.iter().enumerate() {
            emit(&format!(
                "{LINE_PREFIX} detail sub={} {} state={} row={row} {detail}",
                facts.sequence,
                info.label,
                error_state_name(info.state),
            ));
        }
    }
}

fn follow_up_signature(facts: &FaultFacts) -> String {
    let faulted = facts
        .encoders
        .iter()
        .find(|encoder| encoder.state == 4)
        .map(|encoder| sanitize_gpu_reason(&encoder.label))
        .unwrap_or_else(|| "?".to_string());
    format!(
        "{}:{}:{}:{}",
        sanitize_gpu_reason(&facts.queue),
        sanitize_gpu_reason(&facts.domain),
        facts.code,
        faulted
    )
}

fn first_line(facts: &FaultFacts) -> String {
    let faulted = facts
        .encoders
        .iter()
        .find(|encoder| encoder.state == 4)
        .map(|encoder| encoder.label.clone());
    let mut line = format!(
        "{LINE_PREFIX} first sub={} seq={} frame={} site={}#{} queue={} domain={} code={} desc={}",
        facts.sequence,
        facts.sequence,
        facts.frame,
        facts.kind.as_str(),
        facts.index,
        sanitize_gpu_reason(&facts.queue),
        sanitize_gpu_reason(&facts.domain),
        facts.code,
        sanitize_gpu_reason(&facts.description),
    );
    if let Some(faulted) = &faulted {
        line.push_str(" faulted=");
        line.push_str(&sanitize_gpu_reason(faulted));
    }
    // Prefer the recent-encoder capture: it survives a global trail overflow
    // and carries the offset, argument buffer and draw ranges the ring does
    // not. Fall back to the ring row for a submission older than the bounded
    // window.
    let capture = faulted.as_ref().and_then(|label| {
        facts
            .recent
            .iter()
            .rev()
            .find(|capture| captured_label(capture) == *label)
    });
    if let Some(capture) = capture {
        append_capture(&mut line, capture);
    } else if let Some(trail) = facts
        .trail
        .iter()
        .rev()
        .find(|entry| faulted.as_deref() == Some(entry.label.as_str()))
    {
        line.push_str(&format!(" pipe={}", pipeline_field(trail.pipeline_id)));
        if trail.shader == 0 {
            line.push_str(" shader=?");
        } else {
            line.push_str(&format!(" shader={:016x}", trail.shader));
        }
        if !trail.buffers.is_empty() {
            line.push_str(" bufs=");
            for (position, (address, length)) in
                trail.buffers.iter().take(MAX_FAULTED_BUFFERS).enumerate()
            {
                if position > 0 {
                    line.push(',');
                }
                line.push_str(&format!("0x{address:x}@{length}"));
            }
        }
    } else if let Some(capture) = facts.recent.last() {
        // The faulted label was unavailable (for example Metal reported no
        // encoder info); still name the most recent encoder and its resources
        // rather than losing the only bounded evidence the recorder has.
        line.push_str(" recent_encoder=");
        append_capture(&mut line, capture);
    }
    line.push_str(&format!(" ring_overflow={}", facts.ring_overflow));
    line.push_str(" encoders=");
    if facts.encoders.is_empty() {
        line.push_str("none");
    } else {
        for (position, encoder) in facts.encoders.iter().take(MAX_ENCODER_INFOS).enumerate() {
            if position > 0 {
                line.push(';');
            }
            line.push_str(&format!(
                "{}:{}",
                sanitize_gpu_reason(&encoder.label),
                error_state_name(encoder.state)
            ));
            if !encoder.signposts.is_empty() {
                line.push(':');
                line.push_str(&sanitize_gpu_reason(&encoder.signposts));
            }
        }
    }
    line.push_str(" trail=");
    let trail_len = facts.trail.len();
    let mut rendered_trail = false;
    for entry in facts.trail.iter().skip(trail_len.saturating_sub(16)) {
        if rendered_trail {
            line.push(';');
        }
        line.push_str(&format!(
            "{}#{}p{}",
            entry.kind.as_str(),
            entry.index,
            entry.pipeline_id
        ));
        if entry.shader != 0 {
            line.push_str(&format!("s{:016x}", entry.shader));
        }
        if entry.frame != 0 {
            line.push_str(&format!("@{}", entry.frame));
        }
        rendered_trail = true;
    }
    if let Some(overflow) = facts.overflow {
        if rendered_trail {
            line.push(';');
        }
        line.push_str(&format!(
            "overflow=+{}:last={}#{} pipe={}",
            overflow.dropped,
            overflow.kind.as_str(),
            overflow.index,
            pipeline_field(overflow.pipeline_id)
        ));
        if overflow.shader != 0 {
            line.push_str(&format!(" shader={:016x}", overflow.shader));
        }
    }
    truncate_reason(&line, MAX_FAULT_LINE_BYTES)
}

fn next_line(facts: &FaultFacts, suppressed: u64) -> String {
    let faulted = facts
        .encoders
        .iter()
        .find(|encoder| encoder.state == 4)
        .map(|encoder| encoder.label.clone())
        .unwrap_or_else(|| "?".to_string());
    let mut line = format!(
        "{LINE_PREFIX} next sub={} frame={} site={}#{} queue={} domain={} code={} desc={} faulted={}",
        facts.sequence,
        facts.frame,
        facts.kind.as_str(),
        facts.index,
        sanitize_gpu_reason(&facts.queue),
        sanitize_gpu_reason(&facts.domain),
        facts.code,
        sanitize_gpu_reason(&facts.description),
        sanitize_gpu_reason(&faulted),
    );
    if let Some(capture) = facts
        .recent
        .iter()
        .rev()
        .find(|capture| captured_label(capture) == faulted)
    {
        append_capture(&mut line, capture);
    }
    line.push_str(&format!(" suppressed={suppressed}"));
    truncate_reason(&line, MAX_FAULT_LINE_BYTES)
}

/// Writes the process-end summary. Called from the host transport's `Drop`.
pub fn finish() {
    if !armed() {
        return;
    }
    if SUMMARY_DONE.swap(true, Ordering::AcqRel) {
        return;
    }
    let (errors, first_frame, first_sequence, signatures, overflow, dropped, overflow_last_pipe) = {
        let recorder = lock_recorder();
        (
            recorder.errors,
            recorder.first_frame,
            recorder.first_sequence,
            recorder.signatures.len(),
            recorder.ring.overflow,
            recorder.signatures.dropped,
            recorder
                .ring
                .overflow_fact()
                .map_or_else(|| "?".to_string(), |fact| pipeline_field(fact.pipeline_id)),
        )
    };
    let descriptor_unavailable = u8::from(DESCRIPTOR_UNAVAILABLE.load(Ordering::Relaxed));
    let line = format!(
        "{LINE_PREFIX}_summary errors={errors} first_frame={first_frame} first_seq={first_sequence} signatures={signatures} descriptor_unavailable={descriptor_unavailable} ring_overflow={overflow} overflow_last_pipe={overflow_last_pipe} lines_dropped={dropped}"
    );
    emit(&line);
}

fn output_path() -> PathBuf {
    if let Some(directory) = std::env::var_os("VICTORY_METAL_SHARE_DIR") {
        return PathBuf::from(directory).join("c70_gpu_fault.txt");
    }
    let temp = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    temp.join("c70_gpu_fault.txt")
}

fn emit(line: &str) {
    let line = truncate_reason(line, MAX_FAULT_LINE_BYTES);
    eprintln!("{line}");
    tracing::error!(target: "victory_metal::gpu_fault", "{line}");
    let path = output_path();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(mut file) => {
            use std::io::Write as _;
            let _ = writeln!(file, "{line}");
        }
        Err(_) => {
            let mut recorder = lock_recorder();
            recorder.suppressed = recorder.suppressed.saturating_add(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Encoder creation
// ---------------------------------------------------------------------------

fn begin_encoder(
    command_buffer: objc::Id,
    kind: SiteKind,
    index: usize,
    pipeline_id: u64,
    create: impl FnOnce() -> objc::Id,
) -> objc::Id {
    if !armed() {
        return create();
    }
    let encoder = create();
    if encoder.is_null() {
        return encoder;
    }
    let label = encoder_label(index, kind, pipeline_id, 0);
    set_label(encoder, &label);
    let mut recorder = lock_recorder();
    let (sequence, frame) = recorder.sequence_for(command_buffer as usize);
    let mut next_op = recorder.next_op;
    if let Some(op) = recorder.ring.push(
        TrailEntry {
            op: 0,
            sequence,
            frame,
            kind,
            index,
            pipeline_id,
            shader: 0,
        },
        &mut next_op,
    ) {
        recorder.next_op = next_op;
        recorder.remember_encoder(encoder as usize, sequence, op, pipeline_id, 0);
    } else {
        recorder.next_op = next_op;
        // The ring refused the row, but the recent capture must still exist so
        // a fault on this encoder names its pipeline and resources.
        recorder.remember_overflowed_encoder(
            encoder as usize,
            sequence,
            frame,
            kind,
            index,
            pipeline_id,
            0,
        );
    }
    encoder
}

/// Creates a compute encoder, labels it and records the op while armed.
pub fn begin_compute_encoder(
    command_buffer: objc::Id,
    index: usize,
    pipeline_id: u64,
) -> objc::Id {
    begin_encoder(command_buffer, SiteKind::Compute, index, pipeline_id, || {
        // SAFETY: `command_buffer` is live and uncommitted.
        unsafe { objc::msg_send_id_0(command_buffer, objc::sel(c"computeCommandEncoder")) }
    })
}

/// Creates a blit encoder, labels it and records the op while armed.
pub fn begin_blit_encoder(command_buffer: objc::Id, index: usize, pipeline_id: u64) -> objc::Id {
    begin_encoder(command_buffer, SiteKind::Blit, index, pipeline_id, || {
        // SAFETY: `command_buffer` is live and uncommitted.
        unsafe { objc::msg_send_id_0(command_buffer, objc::sel(c"blitCommandEncoder")) }
    })
}

/// Creates a render encoder, labels it and records the op while armed.
pub fn begin_render_encoder(
    command_buffer: objc::Id,
    descriptor: objc::Id,
    index: usize,
    pipeline_id: u64,
) -> objc::Id {
    begin_encoder(command_buffer, SiteKind::Render, index, pipeline_id, || {
        // SAFETY: `command_buffer` is live and uncommitted; `descriptor` is a
        // live `MTLRenderPassDescriptor`.
        unsafe {
            objc::msg_send_id_1(
                command_buffer,
                objc::sel(c"renderCommandEncoderWithDescriptor:"),
                descriptor,
            )
        }
    })
}

/// Records up to [`MAX_FAULTED_BUFFERS`] bound buffers for the active encoder.
///
/// Called from the buffer-binding FFI helpers; a no-op while disarmed. This
/// form keeps the historical address/length-only record; use
/// [`note_buffer_binding_at`] when the bind site knows the offset and whether
/// the binding is an argument buffer.
pub fn note_buffer_binding(encoder: objc::Id, buffer: objc::Id) {
    note_buffer_binding_at(encoder, buffer, 0, false);
}

/// Records one bound buffer with the offset the encoder actually used.
///
/// The offset is what turns a bound allocation into the exact window a shader
/// may read: a translated-heap slice placed at a cell no live binding owns is
/// visible here as `offset` past the allocation's declared `length`. A no-op
/// while disarmed.
pub fn note_buffer_binding_at(
    encoder: objc::Id,
    buffer: objc::Id,
    offset: usize,
    argument: bool,
) {
    if !armed() || encoder.is_null() || buffer.is_null() {
        return;
    }
    // SAFETY: `buffer` is a live `MTLBuffer`; both properties are immutable.
    let gpu_address = unsafe { objc::msg_send_u64_0(buffer, objc::sel(c"gpuAddress")) };
    // SAFETY: `buffer` is live; `length` is an immutable `NSUInteger`.
    let length = unsafe { objc::msg_send_usize_0(buffer, objc::sel(c"length")) };
    if gpu_address == 0 || length == 0 {
        return;
    }
    lock_recorder().note_binding(
        encoder as usize,
        CapturedBinding {
            gpu_address,
            length,
            offset,
            argument,
            over_range: offset > length,
        },
    );
}

/// Records one argument-buffer or descriptor-heap binding for the active
/// encoder.
///
/// Kept separate from [`note_buffer_binding_at`] so a fault line can name the
/// argument buffer independently of the ordinary vertex/fragment/compute
/// buffer list.
pub fn note_argument_buffer_binding(encoder: objc::Id, buffer: objc::Id, offset: usize) {
    note_buffer_binding_at(encoder, buffer, offset, true);
}

/// Records the last root/heap binding per stage for this encoder.
pub(crate) fn note_abi(encoder: objc::Id, abi: Option<CapturedAbi>) {
    if let Some(abi) = abi
        && let Some(capture) = lock_recorder().recent_mut(encoder as usize)
    {
        if let Some(previous) = capture
            .abi
            .iter_mut()
            .find(|previous| previous.stage == abi.stage)
        {
            *previous = abi;
        } else {
            capture.abi.push(abi);
        }
    }
}

/// Records the draw ranges and primitive of the active encoder.
///
/// Called from the draw encode sites; a no-op while disarmed. The recorder
/// keeps at most [`MAX_CAPTURED_DRAWS`] draws per encoder so a fault line names
/// the last draw shape instead of growing without bound.
pub fn note_draw(encoder: objc::Id, draw: CapturedDraw) {
    if !armed() || encoder.is_null() {
        return;
    }
    lock_recorder().note_recent_draw(encoder as usize, draw);
}

/// Records the compute/render pipeline actually bound on a live encoder and
/// relabels that encoder so a later `gpu_fault` line names it.
///
/// Call this immediately after `setComputePipelineState:` /
/// `setRenderPipelineState:` on an encoder created by [`begin_compute_encoder`]
/// or [`begin_render_encoder`]. An unknown pointer (not created by a `begin_*`
/// helper) is ignored silently, never a panic. `shader` is a stable identity
/// such as [`shader_id`]; `None` leaves an unknown shader as `shader=?`.
///
/// Disarmed this is one relaxed atomic load plus one null check: no lock, no
/// label, no Objective-C call and no allocation. Armed it takes the recorder
/// lock and allocates one label string only when the identity actually changes.
pub fn note_encoder_pipeline(encoder: objc::Id, pipeline_id: u64, shader: Option<u64>) {
    if !armed() || encoder.is_null() {
        return;
    }
    let label = {
        let mut recorder = lock_recorder();
        // A mesh bind site knows the registered handle but not the entry point;
        // the registration path stored that identity when it created the
        // pipeline. `shader` still wins when the caller passes it explicitly.
        let shader = shader.or_else(|| recorder.shader_for_pipeline(pipeline_id));
        recorder.update_encoder_identity(encoder as usize, Some(pipeline_id), shader)
    };
    if let Some(label) = label {
        set_label(encoder, &label);
    }
}

/// Records the stable shader identity of one registered mesh pipeline.
///
/// The registration path is the only place that knows the entry point name, so
/// it calls this once per handle with `shader_id(entry)`. Later
/// [`note_encoder_pipeline`] calls that can name the handle but not the shader
/// resolve through this map, so a live mesh fault prints the real identity
/// instead of `shader=?`. Disarmed this is one relaxed atomic load: no lock, no
/// map and no allocation. `0` is the reserved unknown value and is ignored.
pub fn note_pipeline_shader(pipeline_id: u64, shader: u64) {
    if !armed() || pipeline_id == 0 || shader == 0 {
        return;
    }
    lock_recorder().note_pipeline_shader(pipeline_id, shader);
}

/// Committed fences and the recorder submission each one is (Cycle 79).
///
/// The recorder numbers armed command buffers itself; a transport fence is the
/// wire sequence. The GPU-wait watchdog and the slow-buffer line only know the
/// fence, so the commit path records the pair here, bounded to the most recent
/// [`MAX_FENCE_SEQUENCES`].
static FENCE_SEQUENCES: Mutex<std::collections::VecDeque<(u64, u64)>> =
    Mutex::new(std::collections::VecDeque::new());
/// Fence-to-submission pairs kept for [`describe_fence`].
pub const MAX_FENCE_SEQUENCES: usize = 1024;

/// Records that `fence` is committed as `command_buffer` (armed only).
pub fn note_fence(fence: u64, command_buffer: objc::Id) {
    if !armed() || command_buffer.is_null() {
        return;
    }
    let (sequence, _frame) = lock_recorder().sequence_for(command_buffer as usize);
    if sequence == 0 {
        return;
    }
    let mut pairs = FENCE_SEQUENCES.lock().unwrap_or_else(|e| e.into_inner());
    if pairs.len() >= MAX_FENCE_SEQUENCES {
        pairs.pop_front();
    }
    pairs.push_back((fence, sequence));
}

/// [`describe_submission`] for a transport fence, through [`note_fence`].
pub fn describe_fence(fence: u64) -> Option<String> {
    let sequence = FENCE_SEQUENCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .rev()
        .find(|(known, _)| *known == fence)
        .map(|(_, sequence)| *sequence)?;
    describe_submission(sequence).map(|summary| format!("cb_seq={sequence} {summary}"))
}

/// Most distinct `(kind, pipeline, shader)` rows one stall summary names.
pub const MAX_STALL_PIPELINES: usize = 24;

/// A bounded, byte-free summary of one submission's encode trail (Cycle 79).
///
/// The GPU-wait watchdog prints it when a submission's command buffer has not
/// completed after several seconds, so a GPU hang names the encoders and
/// pipelines it was running instead of only a fence number. `None` when the
/// recorder is disarmed or the submission's rows already left the ring.
pub fn describe_submission(sequence: u64) -> Option<String> {
    if !armed() {
        return None;
    }
    let facts = lock_recorder().trail_facts(sequence);
    if facts.is_empty() {
        return None;
    }
    let mut counts = [0usize; 4];
    let mut distinct: Vec<(SiteKind, u64, u64, usize)> = Vec::new();
    for fact in &facts {
        counts[match fact.kind {
            SiteKind::Render => 0,
            SiteKind::Compute => 1,
            SiteKind::Blit => 2,
            SiteKind::Present => 3,
        }] += 1;
        match distinct
            .iter_mut()
            .find(|row| row.0 == fact.kind && row.1 == fact.pipeline_id && row.2 == fact.shader)
        {
            Some(row) => row.3 += 1,
            None => distinct.push((fact.kind, fact.pipeline_id, fact.shader, 1)),
        }
    }
    let shown: Vec<String> = distinct
        .iter()
        .take(MAX_STALL_PIPELINES)
        .map(|(kind, pipeline, shader, uses)| {
            let shader = if *shader == 0 {
                "?".to_string()
            } else {
                format!("{shader:016x}")
            };
            format!("{}:{}:{shader}x{uses}", kind.as_str(), pipeline_field(*pipeline))
        })
        .collect();
    let last = facts.last().map_or_else(String::new, |fact| fact.label.clone());
    Some(format!(
        "ops={} render={} compute={} blit={} present={} distinct={} last=\"{}\" pipelines=[{}]",
        facts.len(),
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        distinct.len(),
        sanitize_gpu_reason(&last),
        shown.join(","),
    ))
}

/// Test-only: every encoder label currently in the bounded encode trail.
///
/// Production never reads the trail back; a hardware test uses this to prove
/// the label a real submission installed without depending on the private ring.
#[doc(hidden)]
pub fn trail_labels_for_tests() -> Vec<String> {
    let recorder = lock_recorder();
    recorder
        .ring
        .entries
        .iter()
        .map(|entry| {
            encoder_label(
                entry.index,
                entry.kind,
                entry.pipeline_id,
                entry.shader,
            )
        })
        .collect()
}

/// Enqueues a GPU wait ahead of subsequent work. Dropping the returned guard
/// signals the event even when a test panics.
#[doc(hidden)]
pub fn hold_queue_for_tests(
    transport: &crate::macos::device::DirectMetalTransport,
) -> Result<impl Drop, crate::transport::MetalError> {
    use crate::transport::MetalError;
    struct SignalOnDrop(objc::ObjcObject);
    impl Drop for SignalOnDrop {
        fn drop(&mut self) {
            unsafe {
                objc::msg_send_void_usize(self.0.as_raw(), objc::sel(c"setSignaledValue:"), 1);
            }
        }
    }

    let _pool = objc::AutoreleasePool::new();
    let raw = unsafe { objc::msg_send_id_0(transport.device_raw(), objc::sel(c"newSharedEvent")) };
    let event = SignalOnDrop(
        objc::ObjcObject::from_retained(raw)
            .ok_or_else(|| MetalError::InternalError("test shared event unavailable".into()))?,
    );
    let command =
        unsafe { objc::msg_send_id_0(transport.queue_raw(), objc::sel(c"commandBuffer")) };
    if command.is_null() {
        return Err(MetalError::InternalError(
            "test gate command buffer unavailable".into(),
        ));
    }
    unsafe {
        type EncodeWait = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, u64);
        let encode_wait: EncodeWait = std::mem::transmute(objc::msg_send_entry());
        encode_wait(
            command,
            objc::sel(c"encodeWaitForEvent:value:"),
            event.0.as_raw(),
            1,
        );
        objc::msg_send_void_0(command, objc::sel(c"commit"));
    }
    Ok(event)
}

/// Test-only: the bounded most-recent encoder captures, oldest first.
///
/// Unlike [`trail_labels_for_tests`], this survives a global trail overflow and
/// carries the bindings, argument buffers and draw ranges. A hardware test uses
/// it to prove the render path recorded what it actually bound.
#[doc(hidden)]
pub fn recent_encoders_for_tests() -> Vec<CapturedEncoder> {
    lock_recorder().recent_snapshots()
}

/// Records the shader identity on a live encoder whose pipeline id is not
/// known (for example a cached indirect kernel), without inventing a pipeline
/// id.
///
/// Same arming, locking and allocation guarantees as
/// [`note_encoder_pipeline`]. The label becomes `pipe=? shader=<hex>`.
pub fn note_encoder_shader(encoder: objc::Id, shader: u64) {
    if !armed() || encoder.is_null() {
        return;
    }
    let label = {
        let mut recorder = lock_recorder();
        recorder.update_encoder_identity(encoder as usize, None, Some(shader))
    };
    if let Some(label) = label {
        set_label(encoder, &label);
    }
}

// ---------------------------------------------------------------------------
// Hardware probe (integration-test seam)
// ---------------------------------------------------------------------------

/// Result of one hardware probe run.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct HardwareProbe {
    /// `MTLCommandBuffer.status` of the deliberately faulting submission.
    pub fault_status: usize,
    /// `MTLCommandBuffer.status` of the control submission on a second queue.
    pub control_status: usize,
    /// Bytes already present in the output file before the probe ran.
    pub output_len_before: u64,
    /// Bytes present after the probe ran.
    pub output_len_after: u64,
}

/// Runs one hardware probe on fresh queues, never the transport queue.
///
/// With the gate armed, a labelled command buffer is created with
/// `retainedReferences = NO`, a compute encoder reads one shared buffer, and the
/// caller's reference to that buffer is dropped before commit. Metal reports
/// `MTLCommandBufferErrorInvalidResource` (code 9), the first real
/// `MTLCommandBufferStatusError` the recorder can capture without wedging the
/// GPU. A second command buffer on a second queue copies a valid 64x64 region
/// afterwards, proving the completion wiring neither swallows completions nor
/// misattributes them. With the gate disarmed the same probe uses the ordinary
/// retaining command buffer and completes, so it is the negative control.
#[doc(hidden)]
pub fn run_hardware_probe() -> Option<HardwareProbe> {
    let _pool = objc::AutoreleasePool::new();
    let device = objc::create_system_default_device()?;
    let fault_queue = new_queue(device.as_raw())?;
    let control_queue = new_queue(device.as_raw())?;
    label_queue(fault_queue.as_raw(), "probe_fault");
    label_queue(control_queue.as_raw(), "probe_control");
    let source = new_texture_2d(device.as_raw(), 64, 64)?;
    let destination = new_texture_2d(device.as_raw(), 64, 64)?;
    let source_buffer = new_shared_buffer(device.as_raw(), 16)?;
    let destination_buffer = new_shared_buffer(device.as_raw(), 16)?;
    let pipeline = new_compute_pipeline(device.as_raw())?;
    let output_len_before = file_len();

    // Deliberate fault: an unretained command buffer whose bound buffer is
    // released before commit.
    let fault = create_unretained_command_buffer(
        fault_queue.as_raw(),
        "probe_fault",
        SiteKind::Compute,
        0,
        4242,
    );
    if fault.is_null() {
        return None;
    }
    let encoder = begin_compute_encoder(fault, 0, 0);
    if encoder.is_null() {
        return None;
    }
    let mut source_owner = Some(source_buffer);
    // SAFETY: `encoder`, `pipeline` and both buffers are live Metal objects.
    unsafe {
        objc::msg_send_void_1(
            encoder,
            objc::sel(c"setComputePipelineState:"),
            pipeline.as_raw(),
        );
        objc::msg_send_set_buffer(
            encoder,
            source_owner
                .as_ref()
                .map_or(std::ptr::null_mut(), |buffer| buffer.as_raw()),
            0,
            0,
        );
        objc::msg_send_set_buffer(encoder, destination_buffer.as_raw(), 0, 1);
        objc::msg_send_dispatch_threads(
            encoder,
            objc::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            objc::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
    }
    // Armed, the command buffer does not hold the resource; dropping the caller
    // reference here leaves the GPU a deallocated binding. Disarmed, the
    // ordinary command buffer retained it, so the probe simply completes.
    drop(source_owner.take());
    // SAFETY: `fault` is live and uncommitted.
    unsafe {
        objc::msg_send_void_0(fault, objc::sel(c"commit"));
        objc::msg_send_void_0(fault, objc::sel(c"waitUntilCompleted"));
    }
    let fault_status = status_of(fault);

    // Control: a valid copy on a second queue, committed after the fault.
    let control = create_command_buffer(
        control_queue.as_raw(),
        "probe_control",
        SiteKind::Blit,
        0,
        4243,
    );
    if control.is_null() {
        return None;
    }
    let control_blit = begin_blit_encoder(control, 0, 0);
    if control_blit.is_null() {
        return None;
    }
    // SAFETY: both textures are live 64x64 RGBA8 and the copied region fits.
    unsafe {
        encode_texture_copy(
            control_blit,
            source.as_raw(),
            0,
            0,
            64,
            64,
            destination.as_raw(),
            0,
            0,
            0,
            0,
        );
        objc::msg_send_void_0(control_blit, objc::sel(c"endEncoding"));
        objc::msg_send_void_0(control, objc::sel(c"commit"));
        objc::msg_send_void_0(control, objc::sel(c"waitUntilCompleted"));
    }
    let control_status = status_of(control);
    Some(HardwareProbe {
        fault_status,
        control_status,
        output_len_before,
        output_len_after: file_len(),
    })
}

/// Result of one successful pipeline-attribution probe.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct PipelineAttributionProbe {
    /// `MTLCommandBuffer.status` of the probe submission.
    pub status: usize,
    /// The live `MTLComputeCommandEncoder.label` after the pipeline was noted.
    pub encoder_label: String,
    /// Encode-trail labels recorded for the probe submission.
    pub trail: Vec<String>,
}

/// Creates a real compute submission, records a known pipeline id on the
/// already-created encoder, commits and returns the resulting trail.
///
/// This is the hardware proof for [`note_encoder_pipeline`]: it names an
/// encoder that was created with `pipeline_id = 0` exactly like production
/// sites do, then updates it to `pipeline_id` before dispatch. No fault is
/// induced, so it is safe with Metal API validation on.
#[doc(hidden)]
pub fn run_pipeline_attribution_probe(
    pipeline_id: u64,
    shader: Option<u64>,
) -> Option<PipelineAttributionProbe> {
    let _pool = objc::AutoreleasePool::new();
    let device = objc::create_system_default_device()?;
    let queue = new_queue(device.as_raw())?;
    label_queue(queue.as_raw(), "c71_probe");
    let pipeline = new_compute_pipeline(device.as_raw())?;
    let source = new_shared_buffer(device.as_raw(), 16)?;
    let destination = new_shared_buffer(device.as_raw(), 16)?;
    let cb = create_command_buffer(
        queue.as_raw(),
        "c71_probe",
        SiteKind::Compute,
        0,
        5151,
    );
    if cb.is_null() {
        return None;
    }
    let sequence = lock_recorder().sequence_for(cb as usize).0;
    let encoder = begin_compute_encoder(cb, 0, 0);
    if encoder.is_null() {
        return None;
    }
    // The encoder was created with pipeline 0 on purpose; this is the update a
    // real call site makes right after `setComputePipelineState:`.
    note_encoder_pipeline(encoder, pipeline_id, shader);
    // SAFETY: `encoder`, `pipeline` and both buffers are live Metal objects.
    unsafe {
        objc::msg_send_void_1(
            encoder,
            objc::sel(c"setComputePipelineState:"),
            pipeline.as_raw(),
        );
        objc::msg_send_set_buffer(encoder, source.as_raw(), 0, 0);
        objc::msg_send_set_buffer(encoder, destination.as_raw(), 0, 1);
        objc::msg_send_dispatch_threads(
            encoder,
            objc::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            objc::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
    }
    // SAFETY: `encoder` is live and not yet ended.
    let encoder_label = unsafe { nsstring(objc::msg_send_id_0(encoder, objc::sel(c"label"))) }
        .unwrap_or_default();
    // SAFETY: `encoder` is live and `cb` is live and uncommitted.
    unsafe {
        objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
        objc::msg_send_void_0(cb, objc::sel(c"commit"));
        objc::msg_send_void_0(cb, objc::sel(c"waitUntilCompleted"));
    }
    let status = status_of(cb);
    let trail = {
        let recorder = lock_recorder();
        recorder
            .trail_facts(sequence)
            .into_iter()
            .map(|fact| fact.label)
            .collect()
    };
    Some(PipelineAttributionProbe {
        status,
        encoder_label,
        trail,
    })
}

fn new_queue(device: objc::Id) -> Option<objc::ObjcObject> {
    // SAFETY: `device` is a live `MTLDevice`; `newCommandQueue` returns +1.
    let raw = unsafe { objc::msg_send_id_0(device, objc::sel(c"newCommandQueue")) };
    objc::ObjcObject::from_retained(raw)
}

fn new_texture_2d(device: objc::Id, width: usize, height: usize) -> Option<objc::ObjcObject> {
    let class = objc::class(c"MTLTextureDescriptor");
    if class.is_null() {
        return None;
    }
    // SAFETY: `class` is `MTLTextureDescriptor`; the class method returns an
    // autoreleased descriptor.
    let descriptor = unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, usize, u8) -> objc::Id;
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            class,
            objc::sel(c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            MTL_PIXEL_FORMAT_RGBA8_UNORM,
            width,
            height,
            0,
        )
    };
    if descriptor.is_null() {
        return None;
    }
    // SAFETY: `descriptor` is a live `MTLTextureDescriptor`.
    unsafe {
        objc::msg_send_void_usize(descriptor, objc::sel(c"setUsage:"), MTL_TEXTURE_USAGE_SHADER_READ_RENDER_TARGET);
        objc::msg_send_void_usize(
            descriptor,
            objc::sel(c"setStorageMode:"),
            MTL_TEXTURE_STORAGE_MODE_SHARED,
        );
        objc::msg_send_void_usize(descriptor, objc::sel(c"setTextureType:"), MTL_TEXTURE_TYPE_2D);
    }
    // SAFETY: `device` is live and `descriptor` is a live texture descriptor.
    let raw =
        unsafe { objc::msg_send_id_1(device, objc::sel(c"newTextureWithDescriptor:"), descriptor) };
    objc::ObjcObject::from_retained(raw)
}

const PROBE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c70_fault_kernel(device uint *source [[buffer(0)]],
                             device uint *destination [[buffer(1)]],
                             uint gid [[thread_position_in_grid]])
{
    destination[gid] = source[gid];
}
"#;

fn new_shared_buffer(device: objc::Id, len: usize) -> Option<objc::ObjcObject> {
    new_storage_buffer(
        device,
        len,
        MTL_TEXTURE_STORAGE_MODE_SHARED,
    )
}

fn new_storage_buffer(device: objc::Id, len: usize, storage: usize) -> Option<objc::ObjcObject> {
    // SAFETY: `device` is a live `MTLDevice`; the result is retained (+1).
    let raw = unsafe { objc::msg_send_new_buffer(device, len, storage) };
    objc::ObjcObject::from_retained(raw)
}

fn new_compute_pipeline(device: objc::Id) -> Option<objc::ObjcObject> {
    let source = objc::nsstring(PROBE_MSL)?;
    let mut error: objc::Id = std::ptr::null_mut();
    // SAFETY: `device` is live; a nil options dictionary is accepted and the
    // error slot receives null or an autoreleased `NSError *`.
    let library = unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, objc::Id, *mut objc::Id) -> objc::Id;
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            device,
            objc::sel(c"newLibraryWithSource:options:error:"),
            source.as_raw(),
            std::ptr::null_mut(),
            &mut error,
        )
    };
    if library.is_null() {
        return None;
    }
    let library = objc::ObjcObject::from_retained(library)?;
    let name = objc::nsstring("c70_fault_kernel")?;
    // SAFETY: `library` is live; `newFunctionWithName:` returns null or a
    // retained `MTLFunction *`.
    let function =
        unsafe { objc::msg_send_id_1(library.as_raw(), objc::sel(c"newFunctionWithName:"), name.as_raw()) };
    let function = objc::ObjcObject::from_retained(function)?;
    // SAFETY: `device` and `function` are live; the error slot receives null or
    // an autoreleased `NSError *`.
    let pipeline = unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, *mut objc::Id) -> objc::Id;
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            device,
            objc::sel(c"newComputePipelineStateWithFunction:error:"),
            function.as_raw(),
            &mut error,
        )
    };
    objc::ObjcObject::from_retained(pipeline)
}

fn status_of(command_buffer: objc::Id) -> usize {
    // SAFETY: `command_buffer` is live and completed.
    unsafe { objc::msg_send_usize_0(command_buffer, objc::sel(c"status")) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn encode_texture_copy(
    encoder: objc::Id,
    source: objc::Id,
    source_slice: usize,
    source_level: usize,
    width: usize,
    height: usize,
    destination: objc::Id,
    destination_slice: usize,
    destination_level: usize,
    destination_x: usize,
    destination_y: usize,
) {
    #[repr(C)]
    struct Origin {
        x: usize,
        y: usize,
        z: usize,
    }
    #[repr(C)]
    struct Size {
        width: usize,
        height: usize,
        depth: usize,
    }
    type Fn = unsafe extern "C" fn(
        objc::Id,
        objc::Sel,
        objc::Id,
        usize,
        usize,
        Origin,
        Size,
        objc::Id,
        usize,
        usize,
        Origin,
    );
    // SAFETY: `send` matches the selector's documented argument layout.
    let send: Fn = unsafe { std::mem::transmute(objc::msg_send_entry()) };
    // SAFETY: caller supplies a live blit encoder and live textures.
    unsafe {
        send(
            encoder,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            source,
            source_slice,
            source_level,
            Origin { x: 0, y: 0, z: 0 },
            Size {
                width,
                height,
                depth: 1,
            },
            destination,
            destination_slice,
            destination_level,
            Origin {
                x: destination_x,
                y: destination_y,
                z: 0,
            },
        );
    }
}

fn file_len() -> u64 {
    std::fs::metadata(output_path())
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_parses_every_documented_form() {
        assert!(!parse_gate(None));
        assert!(!parse_gate(Some("")));
        assert!(!parse_gate(Some("0")));
        assert!(!parse_gate(Some("junk")));
        assert!(parse_gate(Some("1")));
        assert!(parse_gate(Some("true")));
        assert!(parse_gate(Some("TRUE")));
        assert!(parse_gate(Some("yes")));
        assert!(parse_gate(Some("on")));
    }

    #[test]
    fn labels_name_the_sequence_and_the_encoder() {
        assert_eq!(
            format_command_buffer_label(7, SiteKind::Render, 3, 2700),
            "sub=7 kind=render #3 frame=2700"
        );
        assert_eq!(
            format_command_buffer_label(0, SiteKind::Blit, 0, 0),
            "sub=0 kind=blit #0 frame=0"
        );
        assert_eq!(
            encoder_label(2, SiteKind::Compute, 11, 0),
            "pass=2 kind=compute pipe=11 shader=?"
        );
        // Unknown identities are explicit, never a real-looking zero.
        assert_eq!(
            encoder_label(0, SiteKind::Present, 0, 0),
            "pass=0 kind=present pipe=? shader=?"
        );
    }

    #[test]
    fn encoder_label_names_a_known_shader_identity() {
        assert_eq!(
            encoder_label(4, SiteKind::Compute, 42, 0xabc),
            "pass=4 kind=compute pipe=42 shader=0000000000000abc"
        );
        // The same entry name always hashes to the same identity.
        assert_eq!(shader_id("c70_fault_kernel"), shader_id("c70_fault_kernel"));
        assert_ne!(shader_id("a"), shader_id("b"));
        assert_ne!(shader_id("c70_fault_kernel"), 0);
    }

    #[test]
    fn label_updated_after_creation_names_the_real_pipeline() {
        let mut recorder = Recorder::new();
        let mut next_op = recorder.next_op;
        let op = recorder
            .ring
            .push(
                TrailEntry {
                    op: 0,
                    sequence: 5,
                    frame: 1,
                    kind: SiteKind::Compute,
                    index: 0,
                    pipeline_id: 0,
                    shader: 0,
                },
                &mut next_op,
            )
            .expect("first row fits");
        recorder.next_op = next_op;
        recorder.remember_encoder(0x1000, 5, op, 0, 0);

        let label = recorder
            .update_encoder_identity(0x1000, Some(42), Some(0xabc))
            .expect("registered encoder updates");
        assert_eq!(label, "pass=0 kind=compute pipe=42 shader=0000000000000abc");
        let facts = recorder.trail_facts(5);
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].label, label);
        assert_eq!(facts[0].pipeline_id, 42);
        assert_eq!(facts[0].shader, 0xabc);

        // A second real pipeline keeps the pre-update identity in the trail.
        let second = recorder
            .update_encoder_identity(0x1000, Some(77), None)
            .expect("pipeline change updates");
        assert_eq!(second, "pass=0 kind=compute pipe=77 shader=0000000000000abc");
        let facts = recorder.trail_facts(5);
        assert_eq!(facts.len(), 2, "old identity must survive: {facts:?}");
        assert!(facts[0].label.contains("pipe=42"), "{facts:?}");
        assert!(facts[1].label.contains("pipe=77"), "{facts:?}");
    }

    #[test]
    fn registered_pipeline_shader_resolves_when_the_bind_names_only_the_handle() {
        let mut recorder = Recorder::new();
        let mut next_op = recorder.next_op;
        let op = recorder
            .ring
            .push(
                TrailEntry {
                    op: 0,
                    sequence: 9,
                    frame: 1,
                    kind: SiteKind::Render,
                    index: 0,
                    pipeline_id: 0,
                    shader: 0,
                },
                &mut next_op,
            )
            .expect("first row fits");
        recorder.next_op = next_op;
        recorder.remember_encoder(0x2000, 9, op, 0, 0);
        recorder.note_pipeline_shader(42, 0xabc);

        let shader = recorder.shader_for_pipeline(42);
        let label = recorder
            .update_encoder_identity(0x2000, Some(42), shader)
            .expect("registered encoder updates");
        assert_eq!(
            label,
            "pass=0 kind=render pipe=42 shader=0000000000000abc"
        );

        // A handle with no registered shader stays explicitly unknown. Use a
        // fresh encoder so the previous identity cannot carry over.
        assert_eq!(recorder.shader_for_pipeline(43), None);
        let mut next_op = recorder.next_op;
        let second_op = recorder
            .ring
            .push(
                TrailEntry {
                    op: 0,
                    sequence: 9,
                    frame: 1,
                    kind: SiteKind::Render,
                    index: 1,
                    pipeline_id: 0,
                    shader: 0,
                },
                &mut next_op,
            )
            .expect("second row fits");
        recorder.next_op = next_op;
        recorder.remember_encoder(0x2001, 9, second_op, 0, 0);
        let unknown = recorder
            .update_encoder_identity(0x2001, Some(43), recorder.shader_for_pipeline(43))
            .expect("pipeline change updates");
        assert!(unknown.contains("shader=?"), "{unknown}");
    }

    #[test]
    fn unknown_encoder_and_unknown_shader_are_explicit() {
        let mut recorder = Recorder::new();
        // A pointer that was never registered by `begin_*_encoder` is ignored.
        assert_eq!(recorder.update_encoder_identity(0xdead, Some(9), None), None);
        assert_eq!(
            encoder_label(0, SiteKind::Compute, 0, 0),
            "pass=0 kind=compute pipe=? shader=?"
        );
        assert_eq!(pipeline_field(0), "?");
        assert_eq!(pipeline_field(9), "9");
    }

    #[test]
    fn affected_encoder_names_its_pipeline_not_zero() {
        let label = encoder_label(3, SiteKind::Compute, 42, shader_id("c70_fault_kernel"));
        let facts = FaultFacts {
            sequence: 4889,
            frame: 2700,
            kind: SiteKind::Compute,
            index: 0,
            queue: "transport".to_string(),
            domain: "MTLCommandBufferErrorDomain".to_string(),
            code: 2,
            description: "Caused GPU Hang Error".to_string(),
            encoders: vec![
                EncoderFact {
                    label: encoder_label(0, SiteKind::Compute, 7, 0),
                    state: 1,
                    signposts: String::new(),
                },
                EncoderFact {
                    label: label.clone(),
                    state: 2,
                    signposts: String::new(),
                },
            ],
            trail: vec![TrailFact {
                label,
                kind: SiteKind::Compute,
                index: 3,
                pipeline_id: 42,
                shader: shader_id("c70_fault_kernel"),
                frame: 2700,
                buffers: Vec::new(),
            }],
            recent: Vec::new(),
            ring_overflow: 0,
            overflow: None,
        };
        let line = first_line(&facts);
        assert!(
            line.contains("pipe=42 shader=") && line.contains(":Affected"),
            "{line}"
        );
        assert!(
            !line.contains("pipe=0"),
            "affected encoder must not read as pipeline zero: {line}"
        );
        // The trail row carries the same identity.
        assert!(line.contains("compute#3p42"), "{line}");
    }

    #[test]
    fn overflow_aggregate_names_omitted_rows_and_keeps_the_first_fault() {
        let mut recorder = Recorder::new();
        let mut next_op = recorder.next_op;
        for index in 0..MAX_TRAIL_PER_SUB {
            recorder.ring.push(
                TrailEntry {
                    op: 0,
                    sequence: 1,
                    frame: 1,
                    kind: SiteKind::Compute,
                    index,
                    pipeline_id: 7,
                    shader: 0,
                },
                &mut next_op,
            );
        }
        for index in 0..10 {
            recorder.ring.push(
                TrailEntry {
                    op: 0,
                    sequence: 1,
                    frame: 1,
                    kind: SiteKind::Compute,
                    index: MAX_TRAIL_PER_SUB + index,
                    pipeline_id: 99,
                    shader: 0,
                },
                &mut next_op,
            );
        }
        recorder.next_op = next_op;
        let overflow = recorder.ring.overflow_fact().expect("overflow aggregate");
        assert_eq!(overflow.dropped, 10);
        assert_eq!(overflow.pipeline_id, 99);
        let line = first_line(&FaultFacts {
            sequence: 1,
            frame: 1,
            kind: SiteKind::Compute,
            index: 0,
            queue: "transport".to_string(),
            domain: "MTLCommandBufferErrorDomain".to_string(),
            code: 2,
            description: "Caused GPU Hang Error".to_string(),
            encoders: vec![EncoderFact {
                label: encoder_label(0, SiteKind::Compute, 42, 0),
                state: 4,
                signposts: String::new(),
            }],
            trail: recorder.trail_facts(1),
            recent: Vec::new(),
            ring_overflow: recorder.ring.overflow,
            overflow: recorder.ring.overflow_fact(),
        });
        assert!(line.starts_with("gpu_fault first "));
        assert!(line.contains("overflow=+10:last=compute#"), "{line}");
        assert!(line.contains("pipe=99"), "last pipeline before overflow: {line}");
        assert!(line.contains("faulted=pass=0 kind=compute pipe=42"), "{line}");
        assert!(line.contains("desc=Caused GPU Hang Error"), "{line}");
    }

    #[test]
    fn ring_enforces_the_per_submission_cap_and_counts_overflow() {
        let mut ring = TrailRing::new();
        let mut next_op = 1;
        for index in 0..(MAX_TRAIL_PER_SUB + 40) {
            ring.push(
                TrailEntry {
                    op: 0,
                    sequence: 9,
                    frame: 1,
                    kind: SiteKind::Compute,
                    index,
                    pipeline_id: 0,
                    shader: 0,
                },
                &mut next_op,
            );
        }
        assert_eq!(ring.entries.len(), MAX_TRAIL_PER_SUB);
        assert_eq!(ring.overflow, 40);
        let aggregate = ring.overflow_fact().expect("aggregate");
        assert_eq!(aggregate.dropped, 40);
        assert_eq!(ring.entries_for(9).len(), MAX_TRAIL_PER_SUB);
        assert_eq!(ring.entries_for(9)[0].index, 0);
    }

    #[test]
    fn ring_enforces_the_global_cap() {
        let mut ring = TrailRing::new();
        let mut next_op = 1;
        for sequence in 0..((MAX_TRAIL_ENTRIES / MAX_TRAIL_PER_SUB) + 2) {
            for index in 0..MAX_TRAIL_PER_SUB {
                ring.push(
                    TrailEntry {
                        op: 0,
                        sequence: sequence as u64,
                        frame: 1,
                        kind: SiteKind::Blit,
                        index,
                        pipeline_id: 0,
                        shader: 0,
                    },
                    &mut next_op,
                );
            }
        }
        assert!(ring.entries.len() <= MAX_TRAIL_ENTRIES);
        assert!(ring.overflow > 0);
        assert!(ring.overflow_fact().is_some());
    }

    #[test]
    fn first_latch_is_exactly_once_under_a_concurrent_burst() {
        let latch = AtomicBool::new(false);
        let winners = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    if latch_first(&latch) {
                        winners.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(winners.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn signatures_dedupe_and_stop_at_the_cap() {
        let mut set = SignatureSet::default();
        assert!(set.insert("a".to_string()));
        assert!(!set.insert("a".to_string()));
        for index in 0..(MAX_SIGNATURES + 4) {
            set.insert(format!("sig-{index}"));
        }
        assert_eq!(set.len(), MAX_SIGNATURES);
        assert_eq!(set.dropped, 5);
    }

    #[test]
    fn encoder_info_states_name_faulted_explicitly() {
        let infos = vec![
            (encoder_label(0, SiteKind::Compute, 4, 0), 1),
            (encoder_label(1, SiteKind::Render, 0, 0), 4),
        ];
        let facts: Vec<EncoderFact> = infos
            .into_iter()
            .map(|(label, state)| EncoderFact {
                label,
                state,
                signposts: String::new(),
            })
            .collect();
        let fault = &facts[1];
        assert_eq!(error_state_name(fault.state), "Faulted");
        assert_eq!(error_state_name(0), "Unknown");
        assert_eq!(error_state_name(1), "Completed");
        assert_eq!(error_state_name(2), "Affected");
        assert_eq!(error_state_name(3), "Pending");
        let line = first_line(&FaultFacts {
            sequence: 5,
            frame: 2700,
            kind: SiteKind::Compute,
            index: 1,
            queue: "transport".to_string(),
            domain: "MTLCommandBufferErrorDomain".to_string(),
            code: 1,
            description: "GPU fault".to_string(),
            encoders: facts,
            trail: Vec::new(),
            recent: Vec::new(),
            ring_overflow: 0,
            overflow: None,
        });
        assert!(line.starts_with("gpu_fault first "));
        assert!(
            line.contains("faulted=pass=1 kind=render pipe=? shader=?"),
            "{line}"
        );
        assert!(line.contains("encoders=pass=0 kind=compute pipe=4"), "{line}");
        assert!(
            line.contains("pass=1 kind=render pipe=? shader=?:Faulted"),
            "{line}"
        );
    }

    #[test]
    fn four_kib_error_text_is_bounded() {
        let text = "x".repeat(4096);
        let bounded = sanitize_gpu_reason(&text);
        assert!(bounded.len() <= crate::macos::device::MAX_GPU_REASON_BYTES);
        let line = truncate_reason(&format!("gpu_fault first desc={bounded}"), MAX_FAULT_LINE_BYTES);
        assert!(line.len() <= MAX_FAULT_LINE_BYTES);
    }

    #[test]
    fn faulted_trail_reports_pipeline_and_buffers() {
        let label = encoder_label(2, SiteKind::Render, 77, 0);
        let facts = FaultFacts {
            sequence: 3,
            frame: 9,
            kind: SiteKind::Render,
            index: 2,
            queue: "transport".to_string(),
            domain: "MTLCommandBufferErrorDomain".to_string(),
            code: 1,
            description: "GPU fault".to_string(),
            encoders: vec![EncoderFact {
                label: label.clone(),
                state: 4,
                signposts: "draw".to_string(),
            }],
            trail: vec![TrailFact {
                label,
                kind: SiteKind::Render,
                index: 2,
                pipeline_id: 77,
                shader: 0,
                frame: 9,
                buffers: vec![(0xdead_0000, 4096)],
            }],
            recent: Vec::new(),
            ring_overflow: 2,
            overflow: None,
        };
        let line = first_line(&facts);
        assert!(line.contains("pipe=77"), "{line}");
        assert!(line.contains("shader=?"), "{line}");
        assert!(line.contains("bufs=0xdead0000@4096"), "{line}");
        assert!(line.contains("ring_overflow=2"), "{line}");
    }

    #[test]
    fn recent_encoder_capture_survives_a_global_ring_overflow() {
        let mut recorder = Recorder::new();
        let mut next_op = recorder.next_op;
        let target_sequence = 77;
        let op = recorder
            .ring
            .push(
                TrailEntry {
                    op: 0,
                    sequence: target_sequence,
                    frame: 12,
                    kind: SiteKind::Render,
                    index: 0,
                    pipeline_id: 0,
                    shader: 0,
                },
                &mut next_op,
            )
            .expect("target row fits");
        recorder.next_op = next_op;
        recorder.remember_encoder(0x5000, target_sequence, op, 0, 0);
        recorder.update_encoder_identity(0x5000, Some(4242), Some(0xabc));
        recorder.note_binding(
            0x5000,
            CapturedBinding {
                gpu_address: 0x1000,
                length: 64,
                offset: 0,
                argument: false,
                over_range: false,
            },
        );
        recorder.note_binding(
            0x5000,
            CapturedBinding {
                gpu_address: 0x2000,
                length: 192,
                offset: 0,
                argument: true,
                over_range: false,
            },
        );
        recorder.note_recent_draw(
            0x5000,
            CapturedDraw {
                primitive: 3,
                indexed: false,
                vertex_start: 0,
                vertex_count: 3,
                index_count: 0,
                index_offset: 0,
                instance_count: 1,
                base_vertex: 0,
                base_instance: 0,
            },
        );

        // Fill the global ring past its cap with distinct sequences; each
        // sequence stays under the per-submission cap. The target row is
        // evicted from the ring but must remain in the recent capture.
        for sequence in 0..((MAX_TRAIL_ENTRIES / MAX_TRAIL_PER_SUB) + 2) {
            for index in 0..MAX_TRAIL_PER_SUB {
                let mut next = recorder.next_op;
                recorder.ring.push(
                    TrailEntry {
                        op: 0,
                        sequence: sequence as u64,
                        frame: 1,
                        kind: SiteKind::Compute,
                        index,
                        pipeline_id: 7,
                        shader: 0,
                    },
                    &mut next,
                );
                recorder.next_op = next;
            }
        }
        assert!(
            recorder.trail_facts(target_sequence).is_empty(),
            "the target ring row must have been evicted for this test"
        );

        let recent = recorder.recent_snapshots();
        assert!(recent.len() <= MAX_RECENT_ENCODERS);
        let capture = recent
            .iter()
            .find(|capture| capture.pipeline_id == 4242)
            .expect("the faulted encoder survives the ring overflow");
        assert_eq!(capture.bindings.len(), 1);
        assert_eq!(capture.bindings[0].gpu_address, 0x1000);
        assert_eq!(capture.arguments.len(), 1);
        assert!(capture.arguments[0].argument);
        assert_eq!(capture.draws.len(), 1);
        assert_eq!(capture.draws[0].vertex_count, 3);
    }

    #[test]
    fn overflowed_encoder_is_still_captured_without_a_ring_row() {
        let mut recorder = Recorder::new();
        recorder.remember_overflowed_encoder(
            0x6000,
            42,
            7,
            SiteKind::Render,
            3,
            4242,
            0xabc,
        );
        recorder.note_binding(
            0x6000,
            CapturedBinding {
                gpu_address: 0x3000,
                length: 96,
                offset: 0,
                argument: false,
                over_range: false,
            },
        );
        recorder.note_recent_draw(
            0x6000,
            CapturedDraw {
                primitive: 3,
                indexed: true,
                vertex_start: 0,
                vertex_count: 0,
                index_count: 6,
                index_offset: 0,
                instance_count: 1,
                base_vertex: 0,
                base_instance: 0,
            },
        );
        let capture = recorder
            .recent_snapshots()
            .into_iter()
            .find(|capture| capture.pipeline_id == 4242)
            .expect("an overflowed encoder is still captured");
        assert_eq!(capture.kind, "render");
        assert_eq!(capture.index, 3);
        assert_eq!(capture.frame, 7);
        assert_eq!(capture.bindings.len(), 1);
        assert_eq!(capture.draws[0].index_count, 6);
    }

    #[test]
    fn detailed_encoders_prioritize_the_matching_fault_over_completed_peers() {
        let captured = |index, details| CapturedEncoder {
            kind: "render",
            index,
            pipeline_id: 7,
            shader: 0xabc,
            details,
            ..CapturedEncoder::default()
        };
        let mut facts = FaultFacts::default();
        for index in 0..15 {
            let capture = captured(index, vec!["root range".to_string()]);
            facts.encoders.push(EncoderFact {
                label: captured_label(&capture),
                state: 1,
                signposts: String::new(),
            });
            facts.recent.push(capture);
        }
        let affected = captured(15, vec!["dispatch groups".to_string()]);
        facts.encoders.push(EncoderFact {
            label: captured_label(&affected),
            state: 2,
            signposts: String::new(),
        });
        facts.recent.push(affected);
        assert_eq!(detailed_encoders(&facts).next().unwrap().0.state, 2);

        let unrelated = captured(16, Vec::new());
        facts.encoders.push(EncoderFact {
            label: captured_label(&unrelated),
            state: 4,
            signposts: String::new(),
        });
        facts.recent.push(unrelated);
        assert_eq!(detailed_encoders(&facts).next().unwrap().0.state, 1);

        let faulted = captured(17, vec!["indirect range".to_string()]);
        facts.encoders.push(EncoderFact {
            label: captured_label(&faulted),
            state: 4,
            signposts: String::new(),
        });
        facts.recent.push(faulted);
        let rows: Vec<_> = detailed_encoders(&facts)
            .map(|(info, capture)| (info.state, capture.index))
            .collect();
        assert_eq!(rows.len(), MAX_DETAIL_ENCODERS);
        assert_eq!(rows[0], (4, 17));
        assert_eq!(rows[1], (1, 0));
    }

    #[test]
    fn first_line_names_recent_capture_bindings_and_draws() {
        let capture = CapturedEncoder {
            sequence: 5,
            frame: 1,
            kind: "render",
            index: 0,
            pipeline_id: 4242,
            shader: 0xabc,
            bindings: vec![CapturedBinding {
                gpu_address: 0x1000,
                length: 64,
                offset: 0,
                argument: false,
                over_range: false,
            }],
            abi: vec![CapturedAbi {
                stage: crate::macos::device::ShaderStage::Fragment,
                root_slot: 2,
                root_bound: 2,
                root_declared: 2,
                heaps: ["bound", "empty"],
                required_heaps: 1,
                title: Some(CapturedTitleMemory {
                    live: true,
                    table: (0x3000, 0x80000),
                    bitmap: (0x90000, 0x2000),
                    pages: 6,
                    shares: 1,
                }),
            }],
            arguments: vec![CapturedBinding {
                gpu_address: 0x2000,
                length: 192,
                offset: 0,
                argument: true,
                over_range: false,
            }],
            details: Vec::new(),
            draws: vec![CapturedDraw {
                primitive: 3,
                indexed: false,
                vertex_start: 0,
                vertex_count: 3,
                index_count: 0,
                index_offset: 0,
                instance_count: 1,
                base_vertex: 0,
                base_instance: 0,
            }],
        };
        let facts = FaultFacts {
            sequence: 5,
            frame: 1,
            kind: SiteKind::Render,
            index: 0,
            queue: "transport".to_string(),
            domain: "MTLCommandBufferErrorDomain".to_string(),
            code: 3,
            description: "Caused GPU Address Fault Error".to_string(),
            encoders: vec![EncoderFact {
                label: captured_label(&capture),
                state: 4,
                signposts: String::new(),
            }],
            trail: Vec::new(),
            recent: vec![capture],
            ring_overflow: 53_465,
            overflow: None,
        };
        let line = first_line(&facts);
        assert!(line.contains("abi=Fragment:root2:2/2:heaps=bound,empty:required=0x1"));
        assert!(
            line.contains("memory_space=live:t0=0x3000@524288:u0=0x90000@8192:pages=6:shares=1")
        );
        assert!(line.contains("pipe=4242 shader=0000000000000abc"), "{line}");
        assert!(line.contains("bufs=0x1000@64"), "{line}");
        assert!(line.contains("argbuf=0x2000@192"), "{line}");
        assert!(
            line.contains("draws=dr:prim=3:v=0+3:inst=1:bi=0"),
            "{line}"
        );
        assert!(line.contains("ring_overflow=53465"), "{line}");
    }
}
