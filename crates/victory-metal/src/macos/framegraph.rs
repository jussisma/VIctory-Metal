//! C69: one bounded, env-gated diagnostic that answers what every render pass
//! of a named frame writes, and whether the colour attachments of a frame that
//! survives its loading screens contain pixels.
//!
//! The ordinary [`crate::macos::render::state_trace`] pass sample is spent on
//! the first four drawn passes plus eight per-pipeline extras of the *process*,
//! so a long boot reports `pass_sampled_passes=0` by the time a title leaves
//! its setup screens. This probe is different: it is armed for whole *frames*
//! (`VICTORY_PROBE_FRAMEGRAPH_FRAME`) and, inside such a frame, samples every
//! render pass that encoded at least one draw with the same
//! [`analyze_sample`](crate::macos::render::state_trace::analyze_sample)
//! classifier the ordinary sample uses.
//!
//! # Contract
//!
//! * Unset, this module does nothing: no arm, no encoder work, no line.
//! * At most [`MAX_PROBED_FRAMES`] frames are probed per process; a frame the
//!   schedule names past the bound is counted in `dropped_frames`.
//! * At most [`MAX_PASSES_PER_FRAME`] passes are retained per frame and
//!   [`MAX_TRACKED_PASSES`] process-wide; each lost pass is a counted
//!   `sample_failure`, never a silent drop.
//! * Attachment ordinals are the per-frame ordinals
//!   [`trace::audit_texture`](crate::macos::trace::audit_texture) already
//!   assigns, so two passes of one frame can be compared without publishing a
//!   handle. No pointer, guest address or title name is printed.
//! * The sample is the whole attachment grid
//!   (`state_trace::sample_grid`, at most 4,096 texels / 16 KiB), never the
//!   4K frame audit's bottom-right UI band. The statistics describe colour
//!   attachment 0; every other bound colour attachment is named by ordinal,
//!   format, extent and subresource.
//!
//! # Lines
//!
//! One `framegraph_pass` line per sampled drawn pass, one `framegraph_present`
//! line per probed frame (once its samples resolve), and one
//! `framegraph_summary` line at process end.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use crate::macos::render::PixelFormat;
use crate::macos::render::state_trace::{
    self, MAX_LANDED_ATTACHMENTS, PassInfo, SampleColorVerdict,
};
use crate::macos::trace;

/// Environment flag that names the frames to probe. Unset means off.
///
/// Accepted forms, comma separated: `5400`, `5400,5500`, `every:600`,
/// `every:600,5400`. Frame numbers are the same ones
/// `VICTORY_METAL_FRAME_AUDIT` uses: the number of frames the host window has
/// already presented before this submission, so `every:600` probes the
/// submissions whose frame counter is a multiple of 600.
pub const FRAMEGRAPH_FRAME_ENV: &str = "VICTORY_PROBE_FRAMEGRAPH_FRAME";

/// Frames this process may probe. A schedule naming more is counted, not
/// silently truncated.
pub const MAX_PROBED_FRAMES: usize = 32;

/// Render passes retained for one probed frame.
pub const MAX_PASSES_PER_FRAME: usize = 1024;

/// Pass records retained process-wide (bounded allocation).
pub const MAX_TRACKED_PASSES: usize = 8192;

/// Framegraph samples kept in flight before the oldest is dropped and counted.
///
/// Each sample is at most `state_trace::MAX_SAMPLE_BYTES` (16 KiB), so this
/// bounds in-flight readback memory at 8 MiB.
pub const MAX_PENDING_SAMPLES: usize = 512;

/// Emitted lines kept for the test seam. Only the most recent are retained.
const MAX_CAPTURED_LINES: usize = 512;

/// Fixed skip word: the pass bound no colour attachment the probe can read.
pub const SKIP_NO_COLOUR_TARGET: &str = "no_colour_target";
/// Fixed skip word: the pass was executed by the indirect segment encoder,
/// which does not build a [`crate::macos::render::RenderEncoder`].
pub const SKIP_INDIRECT_PASS: &str = "indirect_pass";
/// Fixed skip word: the frame ended before the sample completed.
pub const SKIP_SAMPLE_PENDING: &str = "sample_pending";
/// Fixed skip word: the sample was dropped because the in-flight bound was hit.
pub const SKIP_SAMPLE_DROPPED: &str = "sample_dropped";
/// Fixed skip word: the sample's command buffer completed with an error, or its
/// contents were unreadable.
pub const SKIP_SAMPLE_FAILED: &str = "sample_failed";
/// Fixed skip word: the shared readback buffer could not be allocated.
pub const SKIP_SAMPLE_BUFFER: &str = "sample_buffer_failed";
/// Fixed skip word: the blit encoder could not be created.
pub const SKIP_BLIT_ENCODER: &str = "blit_encoder_unavailable";
/// Fixed skip word: the command buffer could not be retained for the read.
pub const SKIP_COMMAND_BUFFER: &str = "command_buffer_retain_failed";

/// One parsed frame schedule.
///
/// The parser is pure so the acceptance table is testable without a device:
/// a numeric token names one frame, `every:<N>` names every `N`-th frame, junk
/// tokens are counted in [`Self::rejected`] and ignored, and numeric tokens
/// past [`MAX_PROBED_FRAMES`] are counted in [`Self::overflow`] and ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameSchedule {
    exact: Vec<u64>,
    every: Option<u64>,
    rejected: u64,
    overflow: u64,
}

impl FrameSchedule {
    /// Parses `value` (the raw environment value). `None`, empty or
    /// whitespace-only is inactive.
    pub fn parse(value: Option<&str>) -> Self {
        let Some(value) = value else {
            return Self::default();
        };
        let mut schedule = Self::default();
        let mut seen: Vec<u64> = Vec::new();
        let mut every = None;
        for token in value.split(',') {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            if let Some(count) = token.strip_prefix("every:") {
                match count.trim().parse::<u64>() {
                    Ok(count) if count > 0 => every = Some(count),
                    // `every:0` would divide by zero; both forms are junk.
                    _ => schedule.rejected += 1,
                }
                continue;
            }
            match token.parse::<u64>() {
                Ok(frame) => {
                    if seen.contains(&frame) {
                        continue;
                    }
                    if schedule.exact.len() >= MAX_PROBED_FRAMES {
                        schedule.overflow += 1;
                        continue;
                    }
                    seen.push(frame);
                    schedule.exact.push(frame);
                }
                Err(_) => schedule.rejected += 1,
            }
        }
        schedule.exact.sort_unstable();
        schedule.every = every;
        schedule
    }

    /// Whether the schedule names anything at all.
    pub fn is_active(&self) -> bool {
        !self.exact.is_empty() || self.every.is_some()
    }

    /// Frame numbers named explicitly, ascending, deduplicated and bounded.
    pub fn exact_frames(&self) -> &[u64] {
        &self.exact
    }

    /// The `every:<N>` period, when one was named.
    pub fn every(&self) -> Option<u64> {
        self.every
    }

    /// Junk tokens the parser ignored.
    pub fn rejected(&self) -> u64 {
        self.rejected
    }

    /// Explicit frames dropped by the [`MAX_PROBED_FRAMES`] bound.
    pub fn overflow(&self) -> u64 {
        self.overflow
    }

    /// Whether `frame` is named by the schedule, budget ignored.
    pub fn names(&self, frame: u64) -> bool {
        if !self.is_active() {
            return false;
        }
        if self.exact.binary_search(&frame).is_ok() {
            return true;
        }
        self.every
            .is_some_and(|count| count > 0 && frame % count == 0)
    }

    /// Whether `frame` is named and `already_probed` is below the bound.
    pub fn wants(&self, frame: u64, already_probed: usize) -> bool {
        self.names(frame) && already_probed < MAX_PROBED_FRAMES
    }
}

/// One bound colour/depth attachment as the pass descriptor declares it.
///
/// `ordinal` is the per-frame token from `trace::audit_texture`; the texture
/// handle is never stored here and never printed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameGraphAttachment {
    pub ordinal: usize,
    pub format: &'static str,
    pub width: u32,
    pub height: u32,
    pub level: usize,
    pub slice: usize,
}

/// What one probed pass wrote and how it was measured.
///
/// Carried on the pending sample so the deferred read can print the pass line
/// once its command buffer completes, without publishing a handle.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameGraphTag {
    pub frame: u64,
    pub submission: u32,
    /// 1-based ordinal of this pass among the probed frame's drawn passes.
    pub pass: u32,
    pub color_attachments: u32,
    pub colors: [Option<FrameGraphAttachment>; MAX_LANDED_ATTACHMENTS],
    pub depth: Option<FrameGraphAttachment>,
    pub draws: u32,
    pub pipelines: [u64; 4],
    pub pipeline_count: u8,
    /// Colour attachment 0's texture, compared against the presented surface.
    /// Never printed.
    pub color0_texture: usize,
}

/// A pass's measured colour verdict, or the fixed word naming the skip.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PassResult {
    Measured(SampleColorVerdict),
    Skip(&'static str),
}

struct FramePass {
    tag: FrameGraphTag,
    result: Option<PassResult>,
    printed: bool,
}

struct FrameRecord {
    frame: u64,
    /// Sequence of the most recent submission that contributed to this frame.
    submission: u32,
    passes: Vec<FramePass>,
    /// Samples encoded for this frame that have not resolved yet.
    outstanding: u32,
    present_texture: Option<usize>,
    present_ordinal: Option<usize>,
    closed: bool,
    present_printed: bool,
}

#[derive(Default)]
struct State {
    frames: Vec<FrameRecord>,
    probed_frames: u64,
    probed_passes: u64,
    dropped_frames: u64,
    sample_failures: u64,
    sample_skips: u64,
    last_skip: Option<&'static str>,
    last_named_frame: Option<u64>,
    measured_samples: u64,
    encode_ns: u64,
    read_ns: u64,
}

/// Arm/parse state: `0` unread, `1` off, `2` on.
static ARMED: AtomicU8 = AtomicU8::new(0);

static SCHEDULE: OnceLock<Mutex<Option<FrameSchedule>>> = OnceLock::new();
static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static LINES: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

fn schedule_slot() -> &'static Mutex<Option<FrameSchedule>> {
    SCHEDULE.get_or_init(|| Mutex::new(None))
}

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn lines() -> &'static Mutex<Vec<String>> {
    LINES.get_or_init(|| Mutex::new(Vec::new()))
}

fn state_lock() -> std::sync::MutexGuard<'static, State> {
    state().lock().unwrap_or_else(|error| error.into_inner())
}

/// Whether `VICTORY_PROBE_FRAMEGRAPH_FRAME` names anything, read once.
pub fn enabled() -> bool {
    match ARMED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let parsed = FrameSchedule::parse(std::env::var(FRAMEGRAPH_FRAME_ENV).ok().as_deref());
            let armed = parsed.is_active();
            if let Ok(mut slot) = schedule_slot().lock() {
                *slot = Some(parsed);
            }
            ARMED.store(if armed { 2 } else { 1 }, Ordering::Relaxed);
            armed
        }
    }
}

/// Drops the parsed schedule, every frame record and every captured line.
///
/// Test seam: the schedule and the process budget are cached, so a harness that
/// arms the variable after a first read must reset them.
pub fn reset() {
    ARMED.store(0, Ordering::Relaxed);
    if let Ok(mut slot) = schedule_slot().lock() {
        *slot = None;
    }
    if let Ok(mut state) = state().lock() {
        *state = State::default();
    }
    if let Ok(mut lines) = lines().lock() {
        lines.clear();
    }
}

/// The parsed schedule, or an inactive one.
fn schedule_names(frame: u64) -> bool {
    schedule_slot()
        .lock()
        .ok()
        .and_then(|slot| slot.as_ref().map(|schedule| schedule.names(frame)))
        .unwrap_or(false)
}

fn schedule_wants(frame: u64, already_probed: usize) -> bool {
    schedule_slot()
        .lock()
        .ok()
        .and_then(|slot| {
            slot.as_ref()
                .map(|schedule| schedule.wants(frame, already_probed))
        })
        .unwrap_or(false)
}

/// Whether a probed frame record is open, so an encoder must keep pass state.
pub(crate) fn frame_open() -> bool {
    if !enabled() {
        return false;
    }
    let Some((frame, _)) = trace::probe_frame() else {
        return false;
    };
    state_lock()
        .frames
        .iter()
        .any(|record| record.frame == frame && !record.closed)
}

/// Opens (or continues) the frame `frame` belongs to and drains completed
/// samples first, so a long boot never grows the in-flight set without bound.
///
/// Called once per host submission from
/// [`crate::macos::trace::with_framegraph_frame`]. Records close when a
/// different frame number starts or when [`flush`] runs, never on a submission
/// boundary: a guest frame can span several submissions.
pub(crate) fn note_frame_begin(frame: u64, submission: u32) {
    if !enabled() {
        return;
    }
    // Drain outside the state lock: `poll` routes sample results back through
    // `note_result`, which takes it.
    state_trace::poll();
    let named = schedule_names(frame);
    let mut state = state_lock();
    for record in state.frames.iter_mut() {
        if record.frame != frame {
            record.closed = true;
        }
    }
    flush_frames(&mut state);
    if !named {
        return;
    }
    if let Some(record) = state.frames.iter_mut().find(|record| record.frame == frame) {
        record.submission = submission;
        return;
    }
    // A frame named past the process bound is counted once, not per submission.
    if !schedule_wants(frame, state.probed_frames as usize) {
        if state.last_named_frame != Some(frame) {
            state.dropped_frames += 1;
            state.last_named_frame = Some(frame);
        }
        return;
    }
    state.probed_frames += 1;
    state.last_named_frame = Some(frame);
    state.frames.push(FrameRecord {
        frame,
        submission,
        passes: Vec::new(),
        outstanding: 0,
        present_texture: None,
        present_ordinal: None,
        closed: false,
        present_printed: false,
    });
}

/// Records the texture the submission's `Present` names, when it has one.
pub(crate) fn note_present(texture: usize) {
    if !enabled() {
        return;
    }
    let Some((frame, _)) = trace::probe_frame() else {
        return;
    };
    let ordinal = trace::audit_texture(texture);
    let mut state = state_lock();
    if let Some(record) = state
        .frames
        .iter_mut()
        .find(|record| record.frame == frame && !record.closed)
    {
        record.present_texture = Some(texture);
        record.present_ordinal = Some(ordinal);
    }
}

/// Builds the tag for one drawn pass, assigning per-frame attachment ordinals.
///
/// Called after the render encoder ended and before the sample is encoded. A
/// `None` return means this pass is outside a probed frame, or that the
/// per-frame/process pass bounds are exhausted (a counted failure).
pub(crate) fn note_pass(
    info: &PassInfo,
    draws: u32,
    pipelines: [u64; 4],
    pipeline_count: u8,
) -> Option<FrameGraphTag> {
    if !enabled() || draws == 0 {
        return None;
    }
    let (frame, submission) = trace::probe_frame()?;
    if !state_lock()
        .frames
        .iter()
        .any(|record| record.frame == frame && !record.closed)
    {
        return None;
    }
    let mut colors = [None; MAX_LANDED_ATTACHMENTS];
    let mut color0_texture = 0usize;
    for index in 0..MAX_LANDED_ATTACHMENTS {
        let Some(target) = info.color_targets[index] else {
            continue;
        };
        let ordinal = trace::audit_texture(target.texture as usize);
        colors[index] = Some(FrameGraphAttachment {
            ordinal,
            format: PixelFormat::from_mtl_pixel_format(target.pixel_format)
                .map_or("other", PixelFormat::name),
            width: target.width,
            height: target.height,
            level: target.level,
            slice: target.slice,
        });
        if index == 0 {
            color0_texture = target.texture as usize;
        }
    }
    let depth = info.depth_target.map(|target| FrameGraphAttachment {
        ordinal: trace::audit_texture(target.texture as usize),
        format: state_trace::depth_format_name(target.pixel_format),
        width: target.width,
        height: target.height,
        level: target.level,
        slice: target.slice,
    });
    let mut state = state_lock();
    if state.probed_passes >= MAX_TRACKED_PASSES as u64 {
        state.sample_failures += 1;
        return None;
    }
    let Some(position) = state
        .frames
        .iter()
        .position(|record| record.frame == frame && !record.closed)
    else {
        return None;
    };
    if state.frames[position].passes.len() >= MAX_PASSES_PER_FRAME {
        state.sample_failures += 1;
        return None;
    }
    let record = &mut state.frames[position];
    let pass = u32::try_from(record.passes.len()).unwrap_or(u32::MAX) + 1;
    let tag = FrameGraphTag {
        frame,
        submission,
        pass,
        color_attachments: info.color_attachments,
        colors,
        depth,
        draws,
        pipelines,
        pipeline_count,
        color0_texture,
    };
    record.passes.push(FramePass {
        tag,
        result: None,
        printed: false,
    });
    state.probed_passes += 1;
    Some(tag)
}

/// Records a pass whose render encoder the probe cannot see (the indirect
/// segment encoder) as a named skip, so a drawn frame never silently lacks a
/// line.
pub(crate) fn note_unobserved_pass(
    descriptor: crate::macos::objc::Id,
    draws: u32,
    pipelines: [u64; 4],
    pipeline_count: u8,
) {
    if !enabled() || draws == 0 {
        return;
    }
    let Some(info) = state_trace::read_pass_info(descriptor) else {
        return;
    };
    if let Some(tag) = note_pass(&info, draws, pipelines, pipeline_count) {
        note_skip(tag, SKIP_INDIRECT_PASS);
    }
}

/// Registered when the sample is actually queued for a deferred read.
pub(crate) fn note_sample_recorded(frame: u64) {
    let mut state = state_lock();
    if let Some(record) = state.frames.iter_mut().find(|record| record.frame == frame) {
        record.outstanding = record.outstanding.saturating_add(1);
    }
}

/// Records a pass result that came from a completed sample read.
pub(crate) fn note_result(tag: FrameGraphTag, result: PassResult) {
    record_result(tag, result, true);
}

/// Records a pass that was deliberately not sampled. Never decrements the
/// outstanding sample count: no sample was queued for it.
pub(crate) fn note_skip(tag: FrameGraphTag, reason: &'static str) {
    record_result(tag, PassResult::Skip(reason), false);
}

/// Counts a sample that could not be encoded or read.
pub(crate) fn note_sample_failure() {
    state_lock().sample_failures += 1;
}

/// A sample the outstanding bound forced out: named, counted and resolved.
pub(crate) fn note_sample_dropped(tag: FrameGraphTag) {
    state_lock().sample_failures += 1;
    record_result(tag, PassResult::Skip(SKIP_SAMPLE_DROPPED), true);
}

/// Adds one sample's CPU encode cost.
pub(crate) fn note_encode_ns(elapsed: Duration) {
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    let mut state = state_lock();
    state.encode_ns = state.encode_ns.saturating_add(nanos);
}

/// Adds one sample's CPU classify cost.
pub(crate) fn note_read_ns(elapsed: Duration) {
    let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
    let mut state = state_lock();
    state.read_ns = state.read_ns.saturating_add(nanos);
}

fn record_result(tag: FrameGraphTag, result: PassResult, from_sample: bool) {
    let mut state = state_lock();
    let State {
        frames,
        sample_failures: _,
        sample_skips,
        last_skip,
        measured_samples,
        ..
    } = &mut *state;
    for record in frames.iter_mut().filter(|record| record.frame == tag.frame) {
        let Some(pass) = record
            .passes
            .iter_mut()
            .find(|pass| pass.tag.pass == tag.pass && pass.result.is_none())
        else {
            continue;
        };
        match result {
            PassResult::Measured(_) => *measured_samples += 1,
            PassResult::Skip(reason) => {
                *sample_skips += 1;
                *last_skip = Some(reason);
            }
        }
        pass.result = Some(result);
        if !pass.printed {
            emit(pass_line(&pass.tag, result));
            pass.printed = true;
        }
        if from_sample {
            record.outstanding = record.outstanding.saturating_sub(1);
        }
        if record.closed && record.outstanding == 0 && !record.present_printed {
            record.present_printed = true;
            emit(present_line(record));
        }
        break;
    }
    frames.retain(|record| !record.present_printed);
}

/// Prints the present line of every closed frame whose samples all resolved.
fn flush_frames(state: &mut State) {
    let State { frames, .. } = state;
    for record in frames.iter_mut() {
        if record.closed && record.outstanding == 0 && !record.present_printed {
            record.present_printed = true;
            emit(present_line(record));
        }
    }
    frames.retain(|record| !record.present_printed);
}

/// Resolves every outstanding frame, prints its remaining lines and the
/// summary. Called at process end by the host, and by the hardware proof.
pub fn flush() {
    if !enabled() {
        return;
    }
    state_trace::poll();
    let mut state = state_lock();
    {
        let State {
            frames,
            sample_skips,
            last_skip,
            ..
        } = &mut *state;
        for record in frames.iter_mut() {
            record.closed = true;
            for pass in record.passes.iter_mut() {
                if pass.result.is_none() {
                    let reason = SKIP_SAMPLE_PENDING;
                    pass.result = Some(PassResult::Skip(reason));
                    *sample_skips = sample_skips.saturating_add(1);
                    *last_skip = Some(reason);
                    if !pass.printed {
                        emit(pass_line(&pass.tag, PassResult::Skip(reason)));
                        pass.printed = true;
                    }
                }
            }
            // A frame forced closed cannot wait for its pending samples; the
            // later read still releases each buffer, but it has no record left
            // to update.
            record.outstanding = 0;
        }
    }
    flush_frames(&mut state);
}

/// One end-of-process summary line, or `None` when the probe is unarmed.
pub fn summary_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let state = state_lock();
    Some(format!(
        "framegraph_summary probed_frames={} probed_passes={} dropped_frames={} \
         sample_failures={} sample_skips={} last_skip_reason={}",
        state.probed_frames,
        state.probed_passes,
        state.dropped_frames,
        state.sample_failures,
        state.sample_skips,
        state.last_skip.unwrap_or("none"),
    ))
}

/// CPU cost of the probe so far, for a report that must separate encode,
/// classify and (unmeasured here) GPU cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProbeTiming {
    /// Samples actually measured.
    pub measured_samples: u64,
    /// CPU nanoseconds spent encoding sample blits.
    pub encode_ns: u64,
    /// CPU nanoseconds spent classifying completed samples.
    pub read_ns: u64,
}

/// The probe's cumulative timing.
pub fn timing() -> ProbeTiming {
    let state = state_lock();
    ProbeTiming {
        measured_samples: state.measured_samples,
        encode_ns: state.encode_ns,
        read_ns: state.read_ns,
    }
}

/// Removes and returns the lines emitted since the last call (test seam).
#[doc(hidden)]
pub fn drain_lines() -> Vec<String> {
    lines()
        .lock()
        .map(|mut lines| std::mem::take(&mut *lines))
        .unwrap_or_default()
}

fn emit(line: String) {
    eprintln!("{line}");
    if let Ok(mut lines) = lines().lock() {
        if lines.len() >= MAX_CAPTURED_LINES {
            lines.remove(0);
        }
        lines.push(line);
    }
}

fn attachment_text(index: usize, attachment: &FrameGraphAttachment) -> String {
    format!(
        "color{index}={}:{}:{}x{}@mip{}slice{}",
        attachment.ordinal,
        attachment.format,
        attachment.width,
        attachment.height,
        attachment.level,
        attachment.slice,
    )
}

fn rgba_text(value: [u8; 4]) -> String {
    format!("{},{},{},{}", value[0], value[1], value[2], value[3])
}

fn pipelines_text(tag: &FrameGraphTag) -> String {
    if tag.pipeline_count == 0 {
        return "none".to_string();
    }
    let count = usize::from(tag.pipeline_count).min(tag.pipelines.len());
    tag.pipelines[..count]
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// One `framegraph_pass` line for a sampled drawn pass.
///
/// Every bound colour attachment is named by ordinal, format, extent, mip and
/// slice (the first four, which is the v3 bound). The measurement fields
/// describe **colour attachment 0** only: one sample per pass, classified with
/// the ordinary pass sample's `analyze_sample` over the whole attachment grid.
fn pass_line(tag: &FrameGraphTag, result: PassResult) -> String {
    let mut line = format!(
        "framegraph_pass frame={} submission={} pass={} color_attachments={}",
        tag.frame, tag.submission, tag.pass, tag.color_attachments,
    );
    for (index, attachment) in tag.colors.iter().enumerate() {
        if let Some(attachment) = attachment {
            line.push(' ');
            line.push_str(&attachment_text(index, attachment));
        }
    }
    match tag.depth {
        Some(depth) => line.push_str(&format!(
            " depth={}:{}:{}x{}",
            depth.ordinal, depth.format, depth.width, depth.height,
        )),
        None => line.push_str(" depth=none"),
    }
    line.push_str(&format!(
        " draws={} pipelines={}",
        tag.draws,
        pipelines_text(tag)
    ));
    match result {
        PassResult::Measured(verdict) => line.push_str(&format!(
            " pixels={} nonzero_pixels={} luma={} min_rgba={} max_rgba={} mean_rgba={} \
             verdict=measured",
            verdict.pixels,
            verdict.nonzero_pixels,
            verdict.unique_luma_buckets,
            rgba_text(verdict.min_rgba),
            rgba_text(verdict.max_rgba),
            rgba_text(verdict.mean_rgba),
        )),
        PassResult::Skip(reason) => line.push_str(&format!(
            " pixels=- nonzero_pixels=- luma=- min_rgba=- max_rgba=- mean_rgba=- \
             verdict=skip:{reason}"
        )),
    }
    line
}

/// One `framegraph_present` line for a probed frame.
///
/// `written_by_pass` is the last pass whose colour attachment 0 is the texture
/// `Present` names; `present_in_pass_color` is `1` when that pass's measured
/// colour attachment 0 held at least one non-zero texel. `swapchain_pass_count`
/// counts passes that wrote the presented texture and `scene_passes` /
/// `scene_draws` / `scene_nonzero_pixels` / `scene_max_rgba` summarise the
/// other (intermediate) drawn passes of the frame.
fn present_line(record: &FrameRecord) -> String {
    let presented = record.present_texture;
    let mut swapchain_pass_count = 0u64;
    let mut scene_passes = 0u64;
    let mut scene_draws = 0u64;
    let mut scene_nonzero_pixels = 0u64;
    let mut scene_max: Option<[u8; 4]> = None;
    let mut written_by_pass: Option<u32> = None;
    let mut present_in_pass_color = false;
    for pass in &record.passes {
        let is_present = presented.is_some_and(|texture| {
            texture != 0 && pass.tag.color0_texture != 0 && pass.tag.color0_texture == texture
        });
        if is_present {
            swapchain_pass_count += 1;
            // The last pass to write the surface is the one a present shows.
            written_by_pass = Some(pass.tag.pass);
            present_in_pass_color = matches!(
                pass.result,
                Some(PassResult::Measured(verdict)) if verdict.nonzero_pixels > 0
            );
        } else {
            scene_passes += 1;
            scene_draws = scene_draws.saturating_add(u64::from(pass.tag.draws));
            if let Some(PassResult::Measured(verdict)) = pass.result {
                scene_nonzero_pixels =
                    scene_nonzero_pixels.saturating_add(u64::from(verdict.nonzero_pixels));
                let max = scene_max.get_or_insert([0; 4]);
                for channel in 0..4 {
                    max[channel] = max[channel].max(verdict.max_rgba[channel]);
                }
            }
        }
    }
    format!(
        "framegraph_present frame={} presented_ordinal={} written_by_pass={} \
         present_in_pass_color={} swapchain_pass_count={} scene_passes={} scene_draws={} \
         scene_nonzero_pixels={} scene_max_rgba={}",
        record.frame,
        record.present_ordinal.unwrap_or(0),
        written_by_pass.map_or_else(|| "none".to_string(), |pass| pass.to_string()),
        u8::from(present_in_pass_color),
        swapchain_pass_count,
        scene_passes,
        scene_draws,
        scene_nonzero_pixels,
        scene_max.map_or_else(|| "none".to_string(), rgba_text),
    )
}
