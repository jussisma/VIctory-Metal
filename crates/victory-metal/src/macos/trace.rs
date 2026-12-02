//! ADR-053: exact host encode counters and the opt-in draw / offscreen-RT
//! X-ray tracer.
//!
//! The counters are always on and are cheap (one relaxed atomic per encoded
//! command); they answer "did a real draw or dispatch reach Metal at all?".
//! The tracer is off unless `VICTORY_METAL_DRAW_TRACE` is a truthy value, and
//! it is bounded: at most [`MAX_TRACED_WORK`] draws/dispatches and
//! [`MAX_TRACED_PASSES`] render passes are described per host process, so a
//! long boot never grows its log without bound.
//!
//! The trace never records shader bytes, resource contents or title paths: it
//! describes the encoder call (kind, pipeline id, counts, viewport, scissor,
//! argument-buffer shape), the attachment geometry and format, whether that
//! attachment is the registered swapchain surface, and a bounded pixel summary
//! of the first traced offscreen render target. A pass is sampled only when its
//! render segment encoded at least one draw/dispatch, so a clear-only pass is
//! never reported as drawn output. [`report`] folds the bounded counts into the
//! `draw_trace` object `telemetry.json` carries.
//!
//! ADR-068 adds the per-render-target "written after last clear" evidence. Each
//! sampled pass already carries its clear state, so the same bounded readback
//! now answers three questions a black boot could not: did the shader draw
//! zeros (`drew-zeros`), did a later clear erase non-zero pixels
//! (`erased-by-later-clear`), or was the RT never sampled at all
//! (`never-sampled`)? The evidence lives in a [`MAX_RT_HISTORY`]-bounded
//! history keyed by texture handle; no readback, allocation or state grows with
//! the pass count.
//!
//! Cycle 26 adds two independent, always-on answers. The indexed probe keeps its
//! own [`MAX_INDEXED_PROBE_DRAWS`] budget (never the general
//! [`MAX_TRACED_WORK`] one, which Boot #47 exhausted on non-indexed draws before
//! any `DrawIndexed` fired) and publishes the viewport, scissor, pass clear,
//! RT shape/readback and declared-shape counters per draw. The
//! [`MAX_PIPELINE_CENSUS`]-bounded per-pipeline census attributes draws,
//! dispatches, bound and inert tables/constants and the inert reasons to each
//! pipeline id, merged with the always-on device censuses that already carry the
//! inert classes.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::macos::draw_probe::PipelineProbe;
use crate::macos::vertex_layout::stage_in_refusals;
use crate::root_arguments::{PlanArgumentKind, RootParameterPlan};
use crate::wire_v3::{
    CommandV3, DescriptorKind, IndexBufferBinding, IndexFormat, LoadOp, VertexBuffer,
};

/// Environment flag that arms the tracer. Off when unset.
pub const DRAW_TRACE_ENV: &str = "VICTORY_METAL_DRAW_TRACE";

/// Draws/dispatches the tracer describes per process.
pub const MAX_TRACED_WORK: usize = 10;

/// Render passes the tracer samples per process.
pub const MAX_TRACED_PASSES: u32 = 10;

/// Edge, in texels, of the bounded offscreen-RT pixel sample.
pub const RT_SAMPLE_EDGE: u32 = 64;

/// Distinct RGBA texels [`pixel_stats`] reports at most.
///
/// The grid holds at most [`RT_SAMPLE_EDGE`]² texels; the counter stops there
/// like `distinct_values` stops at 256 so the summary stays a bounded integer.
pub const MAX_DISTINCT_PIXELS: u32 = 256;

/// Distinct render targets the per-RT written-after-clear history retains.
///
/// A boot encodes thousands of passes but the tracer samples at most
/// [`MAX_TRACED_PASSES`] of them and describes at most [`MAX_TRACED_WORK`]
/// draws, so this bound is never reached by traced work alone; it exists so a
/// hostile or degenerate stream cannot grow host memory. Keys past the cap are
/// counted as dropped.
pub const MAX_RT_HISTORY: usize = 32;

/// ADR-069: fragment texture bindings described per traced draw.
///
/// The list is bounded so a draw that binds a large descriptor heap cannot grow
/// the trace. Bindings past the cap are counted in
/// [`TextureBindingList::dropped`] instead of being published.
pub const MAX_TEXTURE_BINDINGS: usize = 8;

/// ADR-069: fragment textures read back per submission.
pub const MAX_TEXTURE_SAMPLES_PER_SUBMISSION: usize = 2;

/// ADR-069: submissions whose bound fragment textures are read back per process.
pub const MAX_TEXTURE_SAMPLE_SUBMISSIONS: u32 = 4;

/// ADR-069: fragment textures published from the bounded first-ten line trace.
///
/// The line trace still describes the first draws, so their bindings stay
/// visible (and a one-draw proof still produces evidence), but they may not
/// consume the whole process-wide binding list: the heaviest pipelines get the
/// remaining slots.
pub const MAX_TRACE_BINDINGS: usize = 4;

/// ADR-069: distinct draw pipelines whose draw counts the sampler tracks.
///
/// A live boot draws 64 distinct pipelines; the bound keeps the process-wide
/// bookkeeping fixed even on a stream that never repeats a pipeline.
pub const MAX_TRACKED_PIPELINES: usize = 128;

/// ADR-069: heavy pipelines whose fragment textures are published.
///
/// The process-wide binding list is capped at [`MAX_TEXTURE_BINDINGS`], so a
/// small pipeline bound cannot crowd it out.
pub const MAX_SAMPLED_PIPELINES: usize = 4;

/// ADR-069: draw count at which a pipeline counts as "heavy".
///
/// One more than the whole bounded line trace: a pipeline that reaches this
/// count has drawn more times than the first-ten record can ever represent, so
/// its textures are the ones actually drawing the frame. The sampler publishes
/// the first draw at this count; a later heavier pipeline gets its own slot up
/// to [`MAX_SAMPLED_PIPELINES`].
pub const HEAVY_PIPELINE_DRAWS: u64 = MAX_TRACED_WORK as u64 + 1;

/// ADR-069: edge, in texels, of the bounded sampled-texture readback grid.
pub const TEXTURE_SAMPLE_EDGE: u32 = 8;

/// ADR-069: largest texture (in level-0 bytes) the tracer will read back.
///
/// A 3840x2160 RGBA8 target (the composition case) is ~33 MiB and fits. A larger
/// texture is classified `unreadable` with reason [`TEXTURE_UNREADABLE_TOO_LARGE`]
/// instead of allocating an unbounded readback buffer.
pub const MAX_SAMPLED_TEXTURE_BYTES: u64 = 64 * 1024 * 1024;

/// ADR-069 class word: every sampled texel is zero.
pub const TEXTURE_CLASS_ZERO: &str = "zero";

/// ADR-069 class word: every sampled texel has at least one non-zero channel.
pub const TEXTURE_CLASS_NONZERO: &str = "non-zero";

/// ADR-069 class word: some sampled texels are non-zero and some are zero.
pub const TEXTURE_CLASS_PARTIAL: &str = "partial";

/// ADR-069 class word: the texture could not be read back.
pub const TEXTURE_CLASS_UNREADABLE: &str = "unreadable";

/// ADR-069 class word: the texture is not an RGBA8/BGRA8 colour format.
pub const TEXTURE_CLASS_NOT_COLOR: &str = "not-a-color-format";

/// ADR-069 class word: the binding was described but never read back.
pub const TEXTURE_CLASS_UNSAMPLED: &str = "not-sampled";

/// ADR-069 unreadable reason: the texture handle no longer resolves.
pub const TEXTURE_UNREADABLE_GONE: &str = "gone";

/// ADR-069 unreadable reason: a private-storage texture's readback failed.
pub const TEXTURE_UNREADABLE_PRIVATE_STORAGE: &str = "private-storage";

/// ADR-069 unreadable reason: the pixel format is not a colour format.
pub const TEXTURE_UNREADABLE_NON_COLOR_FORMAT: &str = "non-color-format";

/// ADR-069 unreadable reason: the texture exceeds [`MAX_SAMPLED_TEXTURE_BYTES`].
pub const TEXTURE_UNREADABLE_TOO_LARGE: &str = "too-large";

/// Cached arming state: `0` unread, `1` off, `2` on.
static ENABLED: AtomicU8 = AtomicU8::new(0);

/// Work-detail-only mode: record the bounded indexed/dispatch/clear rows from
/// [`note_submission_work`] without arming the device-side tracer.
///
/// The device arms an RT readback and a synchronous `waitUntilCompleted` while
/// [`enabled`] is true; a hardware proof that only needs the wire parameters
/// can record them here and leave the device's traced wait path off. Test-only:
/// never set by the host, so production tracing is unchanged.
static WORK_DETAILS_ONLY: AtomicBool = AtomicBool::new(false);

/// Arms [`note_submission_work`] without the device-side trace/readback.
///
/// A test-only seam. `reset` clears it so each case opts in explicitly.
#[doc(hidden)]
pub fn set_work_details_only(on: bool) {
    WORK_DETAILS_ONLY.store(on, Ordering::Relaxed);
}

/// Whether the bounded work-detail log records at all: the device tracer or the
/// work-detail-only seam.
fn work_details_enabled() -> bool {
    enabled() || WORK_DETAILS_ONLY.load(Ordering::Relaxed)
}

/// Environment flag that arms the tracer. Off when unset.
///
/// Cached after the first read like [`crate::macos::render::state_trace`], but a
/// test-only [`reset`] returns it to the unread state so a hardware proof can
/// arm the trace in a process whose earlier submissions ran unarmed.
pub fn enabled() -> bool {
    match ENABLED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let value = enabled_from(std::env::var(DRAW_TRACE_ENV).ok().as_deref());
            ENABLED.store(if value { 2 } else { 1 }, Ordering::Relaxed);
            value
        }
    }
}

/// Pure form of [`enabled`]: `1`, `true`, `on` or `yes` arm the tracer.
pub fn enabled_from(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

/// A bounded diagnostic audit of one presenting frame. Object addresses stay
/// private and receive temporary ordinal numbers for cross-pass comparisons.
#[derive(Default)]
struct FrameAudit {
    frame: u64,
    submission: Option<u32>,
    work: u32,
    textures: Vec<usize>,
    /// Whether the ordinary `VICTORY_METAL_FRAME_AUDIT` audit is armed for this
    /// frame. The C69 framegraph probe reuses the frame context (and its
    /// ordinals) with this off, so it never arms the ordinary audit's lines,
    /// UI-band sample or snapshot work.
    audit: bool,
}

/// Texture ordinals one frame's audit registry remembers.
///
/// A title frame can bind more render targets than the first C69 probe could
/// name (C69 raised this from 64), so a cross-pass comparison stays possible;
/// past the bound the ordinal is `0`, which a reader treats as unnamed rather
/// than as a handle. The registry is per frame and bounded, so a hostile stream
/// cannot grow it.
const MAX_FRAME_AUDIT_TEXTURES: usize = 512;

thread_local! {
    static FRAME_AUDIT: std::cell::RefCell<FrameAudit> = Default::default();
}

/// Runs one host submission with its frame audit enabled.
pub fn with_frame_audit<T>(frame: u64, submission: u32, run: impl FnOnce() -> T) -> T {
    with_frame_context(frame, submission, true, run)
}

/// Runs one host submission with only the C69 framegraph probe in context.
///
/// This establishes the per-frame attachment ordinals
/// ([`audit_texture`]) and the frame identity the probe names, without arming
/// the ordinary audit's lines, UI-band sample or pass snapshot work.
pub fn with_framegraph_frame<T>(frame: u64, submission: u32, run: impl FnOnce() -> T) -> T {
    with_frame_context(frame, submission, false, run)
}

fn with_frame_context<T>(frame: u64, submission: u32, audit: bool, run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FRAME_AUDIT.with_borrow_mut(|audit| audit.submission = None);
        }
    }
    FRAME_AUDIT.with_borrow_mut(|state| {
        if state.frame != frame || state.audit != audit {
            *state = FrameAudit {
                frame,
                ..FrameAudit::default()
            };
        }
        state.submission = Some(submission);
        state.audit = audit;
        state.work = 0;
    });
    // The C69 probe opens (or continues) this frame *before* any pass encodes,
    // so a `Present` recorded at the head of the command list attaches to it.
    crate::macos::framegraph::note_frame_begin(frame, submission);
    let _reset = Reset;
    run()
}

#[derive(Clone, Copy)]
pub(crate) struct AuditPoint {
    pub frame: u64,
    pub submission: u32,
    pub work: u32,
}

impl std::fmt::Display for AuditPoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "frame={} submission={} work={}",
            self.frame, self.submission, self.work
        )
    }
}

pub(crate) fn audit_point() -> Option<AuditPoint> {
    FRAME_AUDIT.with_borrow(|audit| {
        if !audit.audit {
            return None;
        }
        Some(AuditPoint {
            frame: audit.frame,
            submission: audit.submission?,
            work: audit.work,
        })
    })
}

/// The frame identity in context, whichever mode established it.
///
/// `None` outside a [`with_frame_audit`]/[`with_framegraph_frame`] closure.
pub(crate) fn probe_frame() -> Option<(u64, u32)> {
    FRAME_AUDIT.with_borrow(|audit| Some((audit.frame, audit.submission?)))
}

pub(crate) fn audit_next_work() -> Option<AuditPoint> {
    FRAME_AUDIT.with_borrow_mut(|audit| {
        if !audit.audit {
            return None;
        }
        let submission = audit.submission?;
        audit.work += 1;
        Some(AuditPoint {
            frame: audit.frame,
            submission,
            work: audit.work,
        })
    })
}

pub(crate) fn audit_texture(texture: usize) -> usize {
    FRAME_AUDIT.with_borrow_mut(|audit| {
        if let Some(index) = audit.textures.iter().position(|&known| known == texture) {
            return index + 1;
        }
        if audit.textures.len() == MAX_FRAME_AUDIT_TEXTURES {
            return 0;
        }
        audit.textures.push(texture);
        audit.textures.len()
    })
}

/// The exact encoded-work counters of one host process (ADR-053).
///
/// They are atomics so a read-only planner path can count without taking the
/// device state mutex again; ordering is relaxed because the counters are
/// monotonic diagnostics, never synchronization.
#[derive(Default)]
pub struct EncodeCounters {
    /// Non-indexed draw calls encoded (including instanced ones).
    pub draws: AtomicU64,
    /// Indexed draw calls encoded (including instanced ones).
    pub draws_indexed: AtomicU64,
    /// Direct compute dispatches encoded.
    pub dispatches: AtomicU64,
    /// Mesh dispatches encoded (`dispatchThreadgroups` on the mesh stage).
    pub mesh_dispatches: AtomicU64,
    /// Indirect draw/dispatch calls encoded (one per GPU-driven command).
    pub indirect: AtomicU64,
    /// Render passes opened (a clear inside a pass opens a continuation).
    pub render_passes: AtomicU64,
    /// Explicit clear commands folded into pass load actions.
    pub clear_ops: AtomicU64,
}

impl EncodeCounters {
    /// Records one non-indexed draw.
    pub fn bump_draw(&self) {
        self.draws.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one indexed draw.
    pub fn bump_draw_indexed(&self) {
        self.draws_indexed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one direct compute dispatch.
    pub fn bump_dispatch(&self) {
        self.dispatches.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one mesh dispatch.
    pub fn bump_mesh_dispatch(&self) {
        self.mesh_dispatches.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one indirect draw/dispatch call.
    pub fn bump_indirect(&self) {
        self.indirect.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one opened render pass.
    pub fn bump_render_pass(&self) {
        self.render_passes.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one explicit clear folded into a load action.
    pub fn bump_clear(&self) {
        self.clear_ops.fetch_add(1, Ordering::Relaxed);
    }

    /// A consistent-enough copy of every counter.
    pub fn snapshot(&self) -> CounterSnapshot {
        CounterSnapshot {
            draws: self.draws.load(Ordering::Relaxed),
            draws_indexed: self.draws_indexed.load(Ordering::Relaxed),
            dispatches: self.dispatches.load(Ordering::Relaxed),
            mesh_dispatches: self.mesh_dispatches.load(Ordering::Relaxed),
            indirect: self.indirect.load(Ordering::Relaxed),
            render_passes: self.render_passes.load(Ordering::Relaxed),
            clear_ops: self.clear_ops.load(Ordering::Relaxed),
        }
    }
}

/// Plain copy of [`EncodeCounters`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CounterSnapshot {
    /// Non-indexed draws encoded.
    pub draws: u64,
    /// Indexed draws encoded.
    pub draws_indexed: u64,
    /// Direct compute dispatches encoded.
    pub dispatches: u64,
    /// Mesh dispatches encoded.
    pub mesh_dispatches: u64,
    /// Indirect draw/dispatch calls encoded.
    pub indirect: u64,
    /// Render passes opened.
    pub render_passes: u64,
    /// Clears folded into load actions.
    pub clear_ops: u64,
}

impl CounterSnapshot {
    /// The seven counters as `telemetry.json` members (no trailing comma).
    pub fn json_fields(&self) -> String {
        format!(
            "\"draws_encoded\": {},\n  \"draw_indexed_encoded\": {},\n  \
             \"dispatches_encoded\": {},\n  \"mesh_dispatches_encoded\": {},\n  \
             \"indirect_encoded\": {},\n  \"render_passes_encoded\": {},\n  \
             \"clear_ops_encoded\": {}",
            self.draws,
            self.draws_indexed,
            self.dispatches,
            self.mesh_dispatches,
            self.indirect,
            self.render_passes,
            self.clear_ops
        )
    }

    /// Total draw-ish calls (draws, indexed draws, mesh dispatches).
    pub fn total_draws(&self) -> u64 {
        self.draws
            .saturating_add(self.draws_indexed)
            .saturating_add(self.mesh_dispatches)
    }
}

/// Maximum distinct keys the descriptor-table refusal census retains.
///
/// A boot refuses one class at a time; sixteen distinct `(pipeline, set,
/// declared tables, plan)` shapes are enough to attribute every real class
/// without letting a hostile or pathological title grow host memory. Keys past
/// the cap are counted in [`DescriptorTableRefusalCensus::omitted`].
pub const MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS: usize = 16;

/// One bounded key of the descriptor-table census.
///
/// It names only counts and fixed plan-kind/outcome words: no shader bytes,
/// resource contents, register values or title identifiers appear here. The
/// reflected/stage/map fields are what makes the cause of a miss visible in a
/// single boot: the translated root signature never declares a descriptor
/// table (tables are lowered to directly indexed heaps), so `map_tables` and
/// `reflected_tables` both reading 0 identifies the plan-less heap-lowered
/// class without a second run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorTableRefusalKey {
    /// Host pipeline id the refused table was selected with.
    pub pipeline_id: u64,
    /// Wire `DescriptorTableV3.set` the submission carried.
    pub wire_set: u16,
    /// Descriptor-table parameters the selected pipeline declares (the larger
    /// of its authoritative map and its widest stage; the pre-existing field).
    pub declared_tables: u16,
    /// Descriptor-table parameters converter reflection reports, summed over
    /// every stage layout of the selected pipeline.
    pub reflected_tables: u16,
    /// Bit mask of the selected pipeline's stage layouts: bit 0 vertex,
    /// bit 1 fragment, bit 2 mesh, bit 3 object, bit 4 compute.
    pub stage_mask: u8,
    /// Descriptor tables the authoritative translated root-parameter map
    /// declares (`0` when the pipeline was registered without one).
    pub map_tables: u16,
    /// Whether the submission carried a root-argument plan at all.
    pub had_plan: bool,
    /// The plan's kind for this set (`none` without an entry).
    pub plan_kind: &'static str,
    /// Fixed outcome word: [`OUTCOME_REFUSED`], [`OUTCOME_STALE`] or
    /// [`OUTCOME_INERT`].
    pub outcome: &'static str,
}

/// Outcome word: the table was refused and the batch aborted.
pub const OUTCOME_REFUSED: &str = "refused";

/// Outcome word: a plan named a table the bound pipeline does not declare.
pub const OUTCOME_STALE: &str = "stale";

/// Outcome word: a plan-less set on a zero-table signature was accepted as
/// inert because the bound pipeline cannot address a table at any root
/// parameter.
pub const OUTCOME_INERT: &str = "inert";

/// Outcome word: the table resolved to a declared parameter, but its wire kind
/// cannot fill the descriptor shape that parameter's reflected range kind
/// requires.
pub const OUTCOME_KIND_MISMATCH: &str = "kind-mismatch";

/// Outcome word: a mixed resource table was split by entry shape and bound to
/// its declared consecutive table parameters.
pub const OUTCOME_SPLIT: &str = "split";

/// Outcome word: a mixed resource table was bound to the declared slots whose
/// ranges could carry its entries, and the entries no slot could address were
/// counted as residue ([`DescriptorTablePartitionResidueKey`]).
pub const OUTCOME_PARTIAL: &str = "partial";

/// Outcome word: a mixed resource table was bound whole, in wire order, as one
/// converted descriptor array at a declared `Unspecified` table slot.
///
/// Converter reflection reports every range as `"Table"` without a range kind,
/// so such a slot is the converter's own 24-byte descriptor array and every
/// entry keeps the index the title gave it. No partition is needed, and none is
/// dropped: the wire entries are the authoritative shape of each element.
pub const OUTCOME_MERGED: &str = "merged";

/// Drop reason: the bound pipeline declares no descriptor table at all, so a
/// wire table has no root parameter it could address.
pub const DROP_NO_DECLARED_TABLE: &str = "no-declared-table";

/// Drop reason: the bound pipeline declares table parameters, but none names
/// the resolved slot for a mixed table's partitions.
pub const DROP_NO_DECLARED_SLOT: &str = "no-declared-slot";

/// Drop reason: the declared range kind of the resolved slot cannot carry any
/// partition of the mix (a resource view mix under a `Sampler` range, or every
/// entry shape failing the range kind's descriptor shape).
pub const DROP_DECLARED_KIND_REJECTS_PARTITIONS: &str = "declared-kind-rejects-partitions";

/// Drop reason: a declared fragment texture/sampler source was dropped as the
/// residue of a partially bound table.
pub const DROP_FRAGMENT_SOURCE_RESIDUE: &str = "fragment-source-residue";

/// Drop reason: the fragment declares a texture/sampler source and this draw
/// bound no texture or sampler entry to it — either no wire table was written
/// for the pipeline, or the table that was written carries only address
/// entries. Either way the declared source has no bound entry, and the class is
/// named instead of inferred.
pub const DROP_DECLARED_SOURCE_UNFILLED: &str = "declared-source-unfilled";

/// One bounded key of the descriptor-table *kind mismatch* census.
///
/// It names only fixed kind words and counts: the reflected table kind from the
/// resolved root parameter, the wire `DescriptorTableV3.kind`, the entry
/// variant shape (`buffer`, `texture`, `sampler`, `mixed` or `empty`), and the
/// exact entry combination class (`single`, `buffer+texture`,
/// `buffer+sampler`, `texture+sampler`, `all`, `empty`). No handles, register
/// values, shader bytes or resource contents appear here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorTableKindMismatchKey {
    /// Host pipeline id the refused table was selected with.
    pub pipeline_id: u64,
    /// Wire `DescriptorTableV3.set` the submission carried.
    pub wire_set: u16,
    /// Reflected range kind of the resolved root parameter
    /// (`ConstantBufferView`/`ShaderResourceView`/`UnorderedAccessView`/
    /// `Texture`/`Sampler`/`Unspecified`).
    pub reflected_kind: &'static str,
    /// Wire table kind (`Cbv`/`Srv`/`Uav`/`Sampler`).
    pub wire_kind: &'static str,
    /// Entry variant shape (`buffer`/`texture`/`sampler`/`mixed`/`empty`).
    pub entry_shape: &'static str,
    /// Entry combination class, finer than `entry_shape`: `single`,
    /// `buffer+texture`, `buffer+sampler`, `texture+sampler`, `all` or `empty`.
    pub mix_class: &'static str,
}

/// One bounded key of the descriptor-table *mix* census.
///
/// A D3D12 table may name several ranges in one resource heap, and the
/// converter flattens each range as its own table parameter. `mix_class` names
/// the entry-variant combination and `outcome` says how the host encoded it:
/// [`OUTCOME_SPLIT`] (bound as per-shape sub-tables), [`OUTCOME_INERT`] (the
/// declared layout has no consecutive slots for it; the submission still
/// encodes) or [`OUTCOME_REFUSED`] (an illegal sampler/resource mix). Counts
/// only; no handles or payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorTableMixKey {
    /// Host pipeline id the table was selected with.
    pub pipeline_id: u64,
    /// Wire `DescriptorTableV3.set` the submission carried.
    pub wire_set: u16,
    /// Entry combination class (`single`, `buffer+texture`, `buffer+sampler`,
    /// `texture+sampler`, `all` or `empty`).
    pub mix_class: &'static str,
    /// Outcome word: [`OUTCOME_SPLIT`], [`OUTCOME_PARTIAL`],
    /// [`OUTCOME_INERT`] or [`OUTCOME_REFUSED`].
    pub outcome: &'static str,
}

/// One bounded key of the descriptor-table *partition residue* census.
///
/// A mixed resource table whose declared layout has fewer matching table slots
/// than entry shapes binds the entries the slots can address and drops the
/// rest. Every dropped partition is named here with the declared slot index it
/// could not fill and its entry count, so the drop is observable in telemetry
/// instead of vanishing behind an inert acceptance. Counts and fixed shape
/// words only: no handles, payloads or title identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorTablePartitionResidueKey {
    /// Host pipeline id the table was selected with.
    pub pipeline_id: u64,
    /// Wire `DescriptorTableV3.set` the submission carried.
    pub wire_set: u16,
    /// Flattened parameter index of the declared slot that could not carry the
    /// partition.
    pub slot_index: u16,
    /// Reflected range kind of that declared slot.
    pub declared_kind: &'static str,
    /// Entry variant shape of the dropped partition (`buffer`/`texture`/
    /// `sampler`).
    pub entry_shape: &'static str,
    /// Entries the partition carried and the host dropped.
    pub dropped_entries: u16,
}

/// One counted descriptor-table partition-residue key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorTablePartitionResidueCount {
    /// The bounded key.
    pub key: DescriptorTablePartitionResidueKey,
    /// How many partitions the key describes in this process.
    pub count: u64,
}

/// One bounded key naming *why* a declared table was not bound.
///
/// The `mix`/`inert` keys say a table combination was accepted inertly, but not
/// which early return dropped it. This key answers that in one boot: the
/// resolved declared range kind(s), how many table slots the pipeline declares,
/// the entry combination class, and the fixed reason word of the return that
/// dropped the table. Counts and fixed words only: no handles, register values,
/// shader bytes or title identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorTableBindingDropKey {
    /// Host pipeline id the dropped table was selected with.
    pub pipeline_id: u64,
    /// Wire `DescriptorTableV3.set` the submission carried.
    pub wire_set: u16,
    /// Reflected range kind of the resolved slot
    /// (`ConstantBufferView`/`ShaderResourceView`/`UnorderedAccessView`/
    /// `Texture`/`Sampler`/`Unspecified`, or `none` when no slot resolved).
    pub declared_kind: &'static str,
    /// Descriptor-table parameters the bound pipeline declares.
    pub declared_tables: u16,
    /// Descriptor-table parameters the widest single stage layout declares.
    pub declared_slots: u16,
    /// Entry combination class (`single`, `buffer+texture`, `buffer+sampler`,
    /// `texture+sampler`, `all`, `empty`).
    pub mix_class: &'static str,
    /// Fixed reason word: one of the `DROP_*` constants.
    pub reason: &'static str,
}

/// One counted descriptor-table binding-drop key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorTableBindingDropCount {
    /// The bounded key.
    pub key: DescriptorTableBindingDropKey,
    /// How many dropped tables the key describes in this process.
    pub count: u64,
}

/// One counted descriptor-table mix key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorTableMixCount {
    /// The bounded key.
    pub key: DescriptorTableMixKey,
    /// How many tables the key describes in this process.
    pub count: u64,
}

/// One counted kind-mismatch key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorTableKindMismatchCount {
    /// The bounded key.
    pub key: DescriptorTableKindMismatchKey,
    /// How many refusals the key describes in this process.
    pub count: u64,
}

/// One counted key of the descriptor-table refusal census.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorTableRefusalCount {
    /// The bounded key.
    pub key: DescriptorTableRefusalKey,
    /// How many refusals the key describes in this process.
    pub count: u64,
}

/// Bounded per-process descriptor-table census.
///
/// It is the one host-side answer to "which descriptor-table set did not
/// resolve, did the guest send a plan for it, and what does the selected
/// pipeline's translated/reflected signature declare?". Reading it never arms
/// the draw tracer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DescriptorTableRefusalCensus {
    /// Distinct keys retained across both classes
    /// (`<= MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`).
    pub distinct_keys: u64,
    /// Events whose key did not fit the cap.
    pub omitted: u64,
    /// Retained resolution keys in first-observed order.
    pub entries: Vec<DescriptorTableRefusalCount>,
    /// Retained kind-mismatch keys in first-observed order.
    pub kind_mismatches: Vec<DescriptorTableKindMismatchCount>,
    /// Retained mixed-table keys in first-observed order.
    pub mix_keys: Vec<DescriptorTableMixCount>,
    /// Retained mixed-table partition residues in first-observed order.
    pub partition_residues: Vec<DescriptorTablePartitionResidueCount>,
    /// Retained declared-table binding drops in first-observed order.
    pub binding_drops: Vec<DescriptorTableBindingDropCount>,
    /// Per-stage fragment ABI observability of the last recorded flush.
    ///
    /// `telemetry.json` embeds this census, so these counters reach the boot
    /// log without the draw tracer being armed.
    pub stage_abi: StageAbiTelemetry,
}

impl DescriptorTableRefusalCensus {
    /// Whether no descriptor table was refused or accepted as inert.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
            && self.kind_mismatches.is_empty()
            && self.mix_keys.is_empty()
            && self.partition_residues.is_empty()
            && self.binding_drops.is_empty()
    }

    /// The census as the `descriptor_table_refusal_census` telemetry member.
    ///
    /// The caller appends this after a comma; it is exactly
    /// `"descriptor_table_refusal_census": <json_value>`.
    pub fn json_fields(&self) -> String {
        format!("\"descriptor_table_refusal_census\": {}", self.json_value())
    }

    /// The census as the `descriptor_table_refusal_census` telemetry object.
    ///
    /// Field names, in emitted order: `distinct_keys`, `omitted`, `keys`,
    /// `kind_mismatch_keys`, `mix_keys`, `partition_residues`, `binding_drops`;
    /// each resolution key carries `pipeline_id`, `wire_set`, `declared_tables`,
    /// `reflected_tables`, `stage_mask`, `map_tables`, `had_plan`, `plan_kind`,
    /// `outcome` and `count`. Each kind-mismatch key carries `pipeline_id`,
    /// `wire_set`, `reflected_kind`, `wire_kind`, `entry_shape`, `mix_class`,
    /// `outcome` (`"kind-mismatch"`) and `count`. Each mix key carries
    /// `pipeline_id`, `wire_set`, `mix_class`, `outcome` and `count`. Each
    /// partition-residue key carries `pipeline_id`, `wire_set`, `slot_index`,
    /// `declared_kind`, `entry_shape`, `dropped_entries` and `count`. Each
    /// binding-drop key carries `pipeline_id`, `wire_set`, `declared_kind`,
    /// `declared_tables`, `declared_slots`, `mix_class`, `reason` and `count`.
    pub fn json_value(&self) -> String {
        let keys = self
            .entries
            .iter()
            .map(|entry| {
                format!(
                    "{{\"pipeline_id\": {}, \"wire_set\": {}, \"declared_tables\": {}, \
                     \"reflected_tables\": {}, \"stage_mask\": {}, \"map_tables\": {}, \
                     \"had_plan\": {}, \"plan_kind\": \"{}\", \"outcome\": \"{}\", \
                     \"count\": {}}}",
                    entry.key.pipeline_id,
                    entry.key.wire_set,
                    entry.key.declared_tables,
                    entry.key.reflected_tables,
                    entry.key.stage_mask,
                    entry.key.map_tables,
                    entry.key.had_plan,
                    entry.key.plan_kind,
                    entry.key.outcome,
                    entry.count
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let kind_mismatches = self
            .kind_mismatches
            .iter()
            .map(|entry| {
                format!(
                    "{{\"pipeline_id\": {}, \"wire_set\": {}, \"reflected_kind\": \"{}\", \
                     \"wire_kind\": \"{}\", \"entry_shape\": \"{}\", \"mix_class\": \"{}\", \
                     \"outcome\": \"{}\", \"count\": {}}}",
                    entry.key.pipeline_id,
                    entry.key.wire_set,
                    entry.key.reflected_kind,
                    entry.key.wire_kind,
                    entry.key.entry_shape,
                    entry.key.mix_class,
                    OUTCOME_KIND_MISMATCH,
                    entry.count
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let mix_keys = self
            .mix_keys
            .iter()
            .map(|entry| {
                format!(
                    "{{\"pipeline_id\": {}, \"wire_set\": {}, \"mix_class\": \"{}\", \
                     \"outcome\": \"{}\", \"count\": {}}}",
                    entry.key.pipeline_id,
                    entry.key.wire_set,
                    entry.key.mix_class,
                    entry.key.outcome,
                    entry.count
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let partition_residues = self
            .partition_residues
            .iter()
            .map(|entry| {
                format!(
                    "{{\"pipeline_id\": {}, \"wire_set\": {}, \"slot_index\": {}, \
                     \"declared_kind\": \"{}\", \"entry_shape\": \"{}\", \
                     \"dropped_entries\": {}, \"count\": {}}}",
                    entry.key.pipeline_id,
                    entry.key.wire_set,
                    entry.key.slot_index,
                    entry.key.declared_kind,
                    entry.key.entry_shape,
                    entry.key.dropped_entries,
                    entry.count
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let stage_abi = format!(
            "{{\"stage_mask\": {}, \"ps_abi_parameters\": {}, \
             \"ps_bound_parameters\": {}, \"ps_bound_constants\": {}, \
             \"ps_bound_views\": {}, \"ps_bound_tables\": {}, \
             \"fragment_texture_sources_declared\": {}, \
             \"fragment_texture_sources_bound\": {}, \
             \"fragment_texture_sources_dropped\": {}, \
             \"fragment_source_drop_reason\": \"{}\", \"tables_dropped_inert\": {}, \
             \"ps_tables_dropped_inert\": {}, \"fragment_source_unreachable\": {}, \
             \"fragment_source_unreachable_reason\": \"{}\"}}",
            self.stage_abi.stage_mask,
            self.stage_abi.ps_abi_parameters,
            self.stage_abi.ps_bound_parameters,
            self.stage_abi.ps_bound_constants,
            self.stage_abi.ps_bound_views,
            self.stage_abi.ps_bound_tables,
            self.stage_abi.fragment_texture_sources_declared,
            self.stage_abi.fragment_texture_sources_bound,
            self.stage_abi.fragment_texture_sources_dropped,
            self.stage_abi.fragment_source_drop_reason,
            self.stage_abi.tables_dropped_inert,
            self.stage_abi.ps_tables_dropped_inert,
            self.stage_abi.fragment_source_unreachable,
            self.stage_abi.fragment_source_unreachable_reason
        );
        let binding_drops = self
            .binding_drops
            .iter()
            .map(|entry| {
                format!(
                    "{{\"pipeline_id\": {}, \"wire_set\": {}, \"declared_kind\": \"{}\", \
                     \"declared_tables\": {}, \"declared_slots\": {}, \
                     \"mix_class\": \"{}\", \"reason\": \"{}\", \"count\": {}}}",
                    entry.key.pipeline_id,
                    entry.key.wire_set,
                    entry.key.declared_kind,
                    entry.key.declared_tables,
                    entry.key.declared_slots,
                    entry.key.mix_class,
                    entry.key.reason,
                    entry.count
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{{\"distinct_keys\": {}, \"omitted\": {}, \"keys\": [{}], \
             \"kind_mismatch_keys\": [{}], \"mix_keys\": [{}], \
             \"partition_residues\": [{}], \"binding_drops\": [{}], \
             \"stage_abi\": {}}}",
            self.distinct_keys,
            self.omitted,
            keys,
            kind_mismatches,
            mix_keys,
            partition_residues,
            binding_drops,
            stage_abi
        )
    }
}

#[derive(Default)]
struct DescriptorTableRefusalLog {
    entries: Vec<(DescriptorTableRefusalKey, u64)>,
    kind_mismatches: Vec<(DescriptorTableKindMismatchKey, u64)>,
    mix: Vec<(DescriptorTableMixKey, u64)>,
    residues: Vec<(DescriptorTablePartitionResidueKey, u64)>,
    drops: Vec<(DescriptorTableBindingDropKey, u64)>,
    omitted: u64,
}

impl DescriptorTableRefusalLog {
    fn retained(&self) -> usize {
        self.entries.len()
            + self.kind_mismatches.len()
            + self.mix.len()
            + self.residues.len()
            + self.drops.len()
    }
}

static DESCRIPTOR_TABLE_REFUSALS: OnceLock<Mutex<DescriptorTableRefusalLog>> = OnceLock::new();

fn descriptor_table_refusals() -> &'static Mutex<DescriptorTableRefusalLog> {
    DESCRIPTOR_TABLE_REFUSALS.get_or_init(|| Mutex::new(DescriptorTableRefusalLog::default()))
}

/// Counts one descriptor-table census event under its bounded key.
///
/// Refusals, stale-set refusals and accepted inert sets all land here so a
/// single boot can attribute every class; `key.outcome` says which. The hot
/// encode path allocates nothing on an existing key. The map is capped at
/// [`MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`]; keys past the cap only bump
/// `omitted`.
pub fn note_descriptor_table_refusal(key: DescriptorTableRefusalKey) {
    let mut log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, count)) = log.entries.iter_mut().find(|(known, _)| *known == key) {
        *count = count.saturating_add(1);
        return;
    }
    if log.retained() >= MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.entries.push((key, 1));
}

/// Counts one descriptor-table kind-mismatch event under its bounded key.
///
/// The class is distinct from a resolution refusal: the table already named a
/// declared parameter, so `abi_refusals` must not move. It shares the one
/// [`MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`] cap with the resolution keys; keys past
/// the cap only bump `omitted`.
pub fn note_descriptor_table_kind_mismatch(key: DescriptorTableKindMismatchKey) {
    let mut log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, count)) = log
        .kind_mismatches
        .iter_mut()
        .find(|(known, _)| *known == key)
    {
        *count = count.saturating_add(1);
        return;
    }
    if log.retained() >= MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.kind_mismatches.push((key, 1));
}

/// Counts one mixed descriptor-table event under its bounded key.
///
/// It records every mixed table the host sees, whatever its outcome
/// ([`OUTCOME_SPLIT`], [`OUTCOME_INERT`] or [`OUTCOME_REFUSED`]), so one boot
/// names the exact entry combination without any payload. It shares the one
/// [`MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`] cap; keys past the cap only bump
/// `omitted`.
pub fn note_descriptor_table_mix(key: DescriptorTableMixKey) {
    let mut log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, count)) = log.mix.iter_mut().find(|(known, _)| *known == key) {
        *count = count.saturating_add(1);
        return;
    }
    if log.retained() >= MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.mix.push((key, 1));
}

/// Counts one mixed-table partition the declared slots could not address.
///
/// The table is still bound (the entries a slot *can* carry are uploaded), so
/// this is not an inert acceptance: the residue is its own named class so a
/// boot can see exactly how many entries the composition path dropped, at
/// which declared slot index and of which entry shape. It shares the one
/// [`MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`] cap; keys past the cap only bump
/// `omitted`.
pub fn note_descriptor_table_partition_residue(key: DescriptorTablePartitionResidueKey) {
    let mut log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, count)) = log.residues.iter_mut().find(|(known, _)| *known == key) {
        *count = count.saturating_add(1);
        return;
    }
    if log.retained() >= MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.residues.push((key, 1));
}

/// Counts one dropped declared table under its bounded reason key.
///
/// `key.reason` is the fixed word of the early return that dropped it, so a boot
/// never has to infer the cause from a coarse `inert` outcome. It shares the one
/// [`MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`] cap; keys past the cap only bump
/// `omitted`.
pub fn note_descriptor_table_binding_drop(key: DescriptorTableBindingDropKey) {
    let mut log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, count)) = log.drops.iter_mut().find(|(known, _)| *known == key) {
        *count = count.saturating_add(1);
        return;
    }
    if log.retained() >= MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.drops.push((key, 1));
}

/// A copy of the process-wide descriptor-table refusal census.
pub fn descriptor_table_refusal_census() -> DescriptorTableRefusalCensus {
    let log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    DescriptorTableRefusalCensus {
        distinct_keys: log.retained() as u64,
        omitted: log.omitted,
        entries: log
            .entries
            .iter()
            .map(|(key, count)| DescriptorTableRefusalCount {
                key: *key,
                count: *count,
            })
            .collect(),
        kind_mismatches: log
            .kind_mismatches
            .iter()
            .map(|(key, count)| DescriptorTableKindMismatchCount {
                key: *key,
                count: *count,
            })
            .collect(),
        mix_keys: log
            .mix
            .iter()
            .map(|(key, count)| DescriptorTableMixCount {
                key: *key,
                count: *count,
            })
            .collect(),
        partition_residues: log
            .residues
            .iter()
            .map(|(key, count)| DescriptorTablePartitionResidueCount {
                key: *key,
                count: *count,
            })
            .collect(),
        binding_drops: log
            .drops
            .iter()
            .map(|(key, count)| DescriptorTableBindingDropCount {
                key: *key,
                count: *count,
            })
            .collect(),
        stage_abi: stage_abi_telemetry(),
    }
}

/// Clears the process-wide descriptor-table refusal census.
///
/// Test-only: a proof that runs several refusal shapes in one process starts
/// each case from a clean census. Never called by the host.
#[doc(hidden)]
pub fn reset_descriptor_table_refusal_census() {
    let mut log = descriptor_table_refusals()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = DescriptorTableRefusalLog::default();
    reset_stage_abi_telemetry();
}

/// Maximum distinct keys the root-argument census retains.
///
/// The device resolver names one identity per refused, inert or rerouted root
/// argument; 64 covers every class a boot has shown with room to spare. Keys
/// past the cap are counted in [`RootArgumentCensus::omitted`] instead of
/// growing the ledger, and no title text, bytes or paths can reach a key.
pub const MAX_ROOT_ARGUMENT_CENSUS_KEYS: usize = 64;

/// Hard cap on the serialised `root_argument_census` object.
///
/// The pair to [`MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS`]: a bounded key set still
/// has to serialise under a byte cap, so rows are dropped from the end (and
/// counted as `omitted`) when a maximal key violates it.
pub const MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES: usize = 16 * 1024;

/// Pipeline ids whose declared root shape the indexed-draw probe retains.
///
/// A boot registers a handful of pipelines; the probe and the census key read
/// the shape by id, so the registry is bounded like the key set and a current
/// id past the cap simply publishes `declared_root_known: false` rather than
/// growing host memory.
pub const MAX_ROOT_ARGUMENT_SHAPES: usize = 64;

/// Domain word: the graphics/mesh root state machine.
pub const ROOT_DOMAIN_GRAPHICS: &str = "graphics";

/// Domain word: the compute root state machine.
pub const ROOT_DOMAIN_COMPUTE: &str = "compute";

/// Outcome word: a plan entry or wire argument was rerouted by the
/// deterministic root ladder instead of refusing.
pub const OUTCOME_FALLBACK: &str = "fallback";

/// Plan-kind word: the plan carries no entry for the wire slot.
pub const PLAN_KIND_NONE: &str = "none";

/// Plan-kind word: a 32-bit-constants block.
pub const PLAN_KIND_ROOT_CONSTANTS: &str = "root-constants";

/// Plan-kind word: a root CBV/SRV/UAV view.
pub const PLAN_KIND_ROOT_VIEW: &str = "root-view";

/// Plan-kind word: a descriptor table of views.
pub const PLAN_KIND_DESCRIPTOR_TABLE: &str = "descriptor-table";

/// Plan-kind word: a descriptor table of samplers.
pub const PLAN_KIND_SAMPLER_TABLE: &str = "sampler-table";

/// Plan-kind word: the caller named a kind outside the fixed set.
pub const PLAN_KIND_UNKNOWN: &str = "unknown";

/// Every fixed plan-kind word, in publication order.
pub const PLAN_KINDS: [&str; 6] = [
    PLAN_KIND_NONE,
    PLAN_KIND_ROOT_CONSTANTS,
    PLAN_KIND_ROOT_VIEW,
    PLAN_KIND_DESCRIPTOR_TABLE,
    PLAN_KIND_SAMPLER_TABLE,
    PLAN_KIND_UNKNOWN,
];

/// Command-kind word: the submission bound no wire root argument.
pub const ROOT_COMMAND_NONE: &str = "none";

/// Fixed plan/command decision: there is no plan entry to compare.
pub const PLAN_MATCH_NONE: &str = "none";

/// Fixed plan/command decision: the plan kind is the kind the command consumes.
pub const PLAN_MATCH_MATCH: &str = "match";

/// Fixed plan/command decision: the plan kind is another argument kind.
pub const PLAN_MATCH_MISMATCH: &str = "mismatch";

/// Fixed reason word: no declared parameter carries the wire argument.
pub const ROOT_REASON_NO_DECLARED_PARAMETER: &str = "no-declared-parameter";

/// Fixed reason word: a plan entry's translated identity is not declared.
pub const ROOT_REASON_PLAN_IDENTITY_UNDECLARED: &str = "plan-identity-undeclared";

/// Fixed reason word: the plan kind and the command kind disagree and the
/// signature cannot express the command's kind.
pub const ROOT_REASON_PLAN_KIND_MISMATCH: &str = "plan-kind-mismatch";

/// Fixed reason word: a declared parameter is another kind than the command.
pub const ROOT_REASON_DECLARED_PARAMETER_REJECTED: &str = "declared-parameter-rejected";

/// Fixed reason word: the constants write widens past the declared block.
pub const ROOT_REASON_DECLARED_SIZE_OVERRUN: &str = "declared-size-overrun";

/// Fixed reason word: the diagnostic named no class in the fixed set.
pub const ROOT_REASON_UNCLASSIFIED: &str = "unclassified";

/// Every fixed root-argument reason word, in publication order.
pub const ROOT_REASONS: [&str; 6] = [
    ROOT_REASON_NO_DECLARED_PARAMETER,
    ROOT_REASON_PLAN_IDENTITY_UNDECLARED,
    ROOT_REASON_PLAN_KIND_MISMATCH,
    ROOT_REASON_DECLARED_PARAMETER_REJECTED,
    ROOT_REASON_DECLARED_SIZE_OVERRUN,
    ROOT_REASON_UNCLASSIFIED,
];

/// The fixed word for one plan argument kind.
///
/// The words are hyphenated so they stay one token in a `key=value` log line;
/// the census and the indexed-draw probe publish them under the same names.
pub fn plan_kind_word(kind: PlanArgumentKind) -> &'static str {
    match kind {
        PlanArgumentKind::Constants => PLAN_KIND_ROOT_CONSTANTS,
        PlanArgumentKind::RootView => PLAN_KIND_ROOT_VIEW,
        PlanArgumentKind::DescriptorTable => PLAN_KIND_DESCRIPTOR_TABLE,
        PlanArgumentKind::SamplerTable => PLAN_KIND_SAMPLER_TABLE,
    }
}

/// Normalises one census input to the fixed plan-kind vocabulary.
fn fixed_plan_kind(word: &'static str) -> &'static str {
    if PLAN_KINDS.contains(&word) {
        word
    } else {
        PLAN_KIND_UNKNOWN
    }
}

/// Maps one existing fixed root-argument diagnostic to its fixed reason word.
///
/// The device resolver's refusals are `&'static str` sentences (for example
/// `graphics root constants plan names a non-constant root argument`). This is
/// the one place they become a bounded census word, so a boot can count reasons
/// without an unbounded key space. A sentence outside the set is
/// [`ROOT_REASON_UNCLASSIFIED`], never truncated free text.
pub fn root_reason_word(reason: &str) -> &'static str {
    if let Some(word) = ROOT_REASONS
        .iter()
        .copied()
        .find(|word| word.eq_ignore_ascii_case(reason.trim()))
    {
        return word;
    }
    let reason = reason.to_ascii_lowercase();
    let contains = |needle: &str| reason.contains(needle);
    if contains("plan names a non") {
        return ROOT_REASON_PLAN_KIND_MISMATCH;
    }
    if contains("exceed the declared parameter size") {
        return ROOT_REASON_DECLARED_SIZE_OVERRUN;
    }
    if contains("name a non-constant root parameter")
        || contains("names a non-constant root parameter")
        || contains("name a non-buffer root parameter")
        || contains("names a non-buffer root parameter")
    {
        return ROOT_REASON_DECLARED_PARAMETER_REJECTED;
    }
    if contains("does not declare") {
        return ROOT_REASON_PLAN_IDENTITY_UNDECLARED;
    }
    if contains("no declared parameter") {
        return ROOT_REASON_NO_DECLARED_PARAMETER;
    }
    ROOT_REASON_UNCLASSIFIED
}

/// Normalises one census input to the fixed reason vocabulary.
fn fixed_root_reason(word: &'static str) -> &'static str {
    if ROOT_REASONS.contains(&word) {
        word
    } else {
        ROOT_REASON_UNCLASSIFIED
    }
}

/// One bounded key of the root-argument census.
///
/// It is the same identity the device resolver decides on - the bound pipeline,
/// its domain, the wire slot and the plan's kind - plus the bound pipeline's
/// declared constants/views/tables counts and the fixed outcome/reason words.
/// No shader bytes, register values, resource contents or title identifiers
/// appear here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RootArgumentKey {
    /// Host pipeline id the argument was bound (or refused) with.
    pub pipeline_id: u64,
    /// [`ROOT_DOMAIN_GRAPHICS`] or [`ROOT_DOMAIN_COMPUTE`].
    pub domain: &'static str,
    /// Wire root-parameter slot (a table's wire set) the argument named.
    pub wire_slot: u16,
    /// The plan's kind for this slot (one of [`PLAN_KINDS`]).
    pub plan_kind: &'static str,
    /// Fixed outcome word: [`OUTCOME_REFUSED`], [`OUTCOME_INERT`] or
    /// [`OUTCOME_FALLBACK`].
    pub outcome: &'static str,
    /// Fixed reason word: one of [`ROOT_REASONS`].
    pub reason: &'static str,
    /// Constants parameters the bound pipeline declares, summed over stages.
    pub declared_constants: u16,
    /// CBV/SRV/UAV parameters the bound pipeline declares, summed over stages.
    pub declared_views: u16,
    /// Descriptor-table parameters the bound pipeline declares, summed over
    /// stages.
    pub declared_tables: u16,
}

/// One counted root-argument census key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootArgumentCount {
    /// The bounded key.
    pub key: RootArgumentKey,
    /// How many events the key describes in this process.
    pub count: u64,
}

impl RootArgumentKey {
    /// Builds a key from the fixed words a resolver already holds.
    ///
    /// `declared` is `[constants, views, tables]` of the bound pipeline. The
    /// pattern keeps a device-side census call to one statement: the resolver
    /// passes the words it already decided on, and this crate normalises them.
    pub fn new(
        pipeline_id: u64,
        domain: &'static str,
        wire_slot: u16,
        plan_kind: &'static str,
        outcome: &'static str,
        reason: &'static str,
        declared: [u16; 3],
    ) -> Self {
        Self {
            pipeline_id,
            domain,
            wire_slot,
            plan_kind,
            outcome,
            reason,
            declared_constants: declared[0],
            declared_views: declared[1],
            declared_tables: declared[2],
        }
    }
}

/// Declared root-parameter shape of one registered pipeline.
///
/// Recorded once per successful registration and read by the census and the
/// indexed-draw probe, so both answer "what did the bound pipeline declare?"
/// from one bounded registry instead of a second parse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineRootShape {
    /// Host pipeline id.
    pub pipeline_id: u64,
    /// [`ROOT_DOMAIN_GRAPHICS`] or [`ROOT_DOMAIN_COMPUTE`].
    pub domain: &'static str,
    /// Constants parameters declared, summed over stages.
    pub declared_constants: u16,
    /// CBV/SRV/UAV parameters declared, summed over stages.
    pub declared_views: u16,
    /// Descriptor-table parameters declared, summed over stages.
    pub declared_tables: u16,
}

/// Bounded per-process root-argument refusal/acceptance census.
///
/// It is the peer of [`DescriptorTableRefusalCensus`]: one keyed, capped answer
/// to "which root argument did the bound pipeline refuse, accept inertly or
/// reroute, with what plan kind and what declared shape?". Reading it never
/// arms the draw tracer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RootArgumentCensus {
    /// Distinct keys retained (`<= MAX_ROOT_ARGUMENT_CENSUS_KEYS` and, after
    /// serialisation, `<= MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES`).
    pub distinct_keys: u64,
    /// Events whose key did not fit the cap or the serialised byte bound.
    pub omitted: u64,
    /// Retained keys in first-observed order.
    pub entries: Vec<RootArgumentCount>,
}

impl RootArgumentCensus {
    /// Whether no root argument was refused, accepted inertly or rerouted.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The census as the `root_argument_census` telemetry member.
    ///
    /// The caller appends this after a comma; it is exactly
    /// `"root_argument_census": <json_value>`.
    pub fn json_fields(&self) -> String {
        format!("\"root_argument_census\": {}", self.json_value())
    }

    /// The census as the `root_argument_census` telemetry object.
    ///
    /// Field names, in emitted order: `distinct_keys`, `omitted`, `keys`; each
    /// key carries `pipeline_id`, `domain`, `wire_slot`, `plan_kind`,
    /// `outcome`, `reason`, `declared_constants`, `declared_views`,
    /// `declared_tables` and `count`. Rows are dropped from the end when the
    /// object would exceed [`MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES`], and each
    /// dropped row increments `omitted`, so the bound is never a silent loss.
    pub fn json_value(&self) -> String {
        let mut entries: Vec<&RootArgumentCount> = self.entries.iter().collect();
        let mut omitted = self.omitted;
        loop {
            let keys = entries
                .iter()
                .map(|entry| {
                    format!(
                        "{{\"pipeline_id\": {}, \"domain\": \"{}\", \"wire_slot\": {}, \
                         \"plan_kind\": \"{}\", \"outcome\": \"{}\", \"reason\": \"{}\", \
                         \"declared_constants\": {}, \"declared_views\": {}, \
                         \"declared_tables\": {}, \"count\": {}}}",
                        entry.key.pipeline_id,
                        entry.key.domain,
                        entry.key.wire_slot,
                        entry.key.plan_kind,
                        entry.key.outcome,
                        entry.key.reason,
                        entry.key.declared_constants,
                        entry.key.declared_views,
                        entry.key.declared_tables,
                        entry.count
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let json = format!(
                "{{\"distinct_keys\": {}, \"omitted\": {}, \"keys\": [{}]}}",
                entries.len(),
                omitted,
                keys
            );
            if json.len() <= MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES || entries.is_empty() {
                return json;
            }
            entries.pop();
            omitted = omitted.saturating_add(1);
        }
    }
}

/// Process-wide root-argument ledger: counted keys plus the declared pipeline
/// shapes both the census and the indexed-draw probe read.
#[derive(Default)]
struct RootArgumentLog {
    entries: Vec<(RootArgumentKey, u64)>,
    shapes: Vec<PipelineRootShape>,
    omitted: u64,
}

static ROOT_ARGUMENTS: OnceLock<Mutex<RootArgumentLog>> = OnceLock::new();

fn root_arguments() -> &'static Mutex<RootArgumentLog> {
    ROOT_ARGUMENTS.get_or_init(|| Mutex::new(RootArgumentLog::default()))
}

/// Counts one root-argument census event under its bounded key.
///
/// Every outcome lands here - a refusal, an inert acceptance and a rerouted
/// plan entry - so one boot attributes every class; `key.outcome` says which.
/// The counters are cumulative over the process. An existing key only bumps its
/// count (no allocation); a new key is retained until
/// [`MAX_ROOT_ARGUMENT_CENSUS_KEYS`], past which only `omitted` moves. The
/// input words are normalised to the fixed vocabularies, so no free text can
/// reach telemetry.
pub fn note_root_argument(key: RootArgumentKey) {
    let key = RootArgumentKey {
        plan_kind: fixed_plan_kind(key.plan_kind),
        reason: fixed_root_reason(key.reason),
        ..key
    };
    let mut log = root_arguments()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some((_, count)) = log.entries.iter_mut().find(|(known, _)| *known == key) {
        *count = count.saturating_add(1);
        return;
    }
    if log.entries.len() >= MAX_ROOT_ARGUMENT_CENSUS_KEYS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.entries.push((key, 1));
}

/// Records the declared root shape of one registered pipeline.
///
/// Called once per successful registration; an id already retained is updated
/// in place (a re-registration must not consume a second slot). Ids past
/// [`MAX_ROOT_ARGUMENT_SHAPES`] are not retained, and callers treat a missing
/// id as "shape not recorded" rather than declaring zero parameters.
pub fn note_pipeline_root_shape(shape: PipelineRootShape) {
    let mut log = root_arguments()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(known) = log
        .shapes
        .iter_mut()
        .find(|known| known.pipeline_id == shape.pipeline_id)
    {
        *known = shape;
        return;
    }
    if log.shapes.len() < MAX_ROOT_ARGUMENT_SHAPES {
        log.shapes.push(shape);
    }
}

/// The declared root shape of `pipeline_id`, when registration recorded one.
pub fn pipeline_root_shape(pipeline_id: u64) -> Option<PipelineRootShape> {
    root_arguments()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .shapes
        .iter()
        .find(|shape| shape.pipeline_id == pipeline_id)
        .copied()
}

/// A copy of the process-wide root-argument census.
pub fn root_argument_census() -> RootArgumentCensus {
    let log = root_arguments()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    RootArgumentCensus {
        distinct_keys: log.entries.len() as u64,
        omitted: log.omitted,
        entries: log
            .entries
            .iter()
            .map(|(key, count)| RootArgumentCount {
                key: *key,
                count: *count,
            })
            .collect(),
    }
}

/// Clears the process-wide root-argument census and shape registry.
///
/// Test-only: a proof that runs several refusal shapes in one process starts
/// each case from a clean ledger. Never called by the host.
#[doc(hidden)]
pub fn reset_root_argument_census() {
    let mut log = root_arguments()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = RootArgumentLog::default();
}

/// Maximum bytes kept in the bounded [`TraceReport::failure`] string.
pub const MAX_FAILURE_BYTES: usize = 96;

/// The tracer's answer for `telemetry.json` and the Boot #23 gate.
///
/// It is always present as an object, even when the trace is off: `enabled`
/// distinguishes "never armed" from "armed and saw nothing". Every field is a
/// count or a bounded string; no resource contents or title paths appear here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TraceReport {
    /// Whether `VICTORY_METAL_DRAW_TRACE` armed the tracer in this process.
    pub enabled: bool,
    /// Draws/dispatches described by the tracer (bounded by
    /// [`MAX_TRACED_WORK`]).
    pub traced_work: u64,
    /// Render passes whose pixels were sampled (bounded by
    /// [`MAX_TRACED_PASSES`]).
    pub traced_passes: u64,
    /// `nonzero_bytes` of the last sampled offscreen attachment.
    pub last_offscreen_nonzero_bytes: u64,
    /// `distinct_values` of the last sampled offscreen attachment.
    pub last_offscreen_distinct_values: u32,
    /// `distinct_pixels` of the last sampled offscreen attachment.
    ///
    /// `distinct_values` counts distinct RGBA byte values; this counts the
    /// distinct texels the bounded grid actually saw, which is what separates
    /// "one uniform colour" from "two colours".
    pub last_offscreen_distinct_pixels: u32,
    /// First named tracer failure, truncated to [`MAX_FAILURE_BYTES`].
    pub failure: Option<String>,
}

impl TraceReport {
    /// ADR-068: the bounded per-RT written-after-clear evidence.
    ///
    /// It is read from the same process-wide log as the counters, so the host
    /// can fold it beside the existing keys without a second trace path. It is
    /// empty while the tracer is off.
    pub fn rt_evidence(&self) -> RtWriteEvidence {
        rt_write_evidence()
    }

    /// ADR-069: the bounded fragment texture binding/sample evidence.
    ///
    /// It is read from the same process-wide log and is empty while the tracer
    /// is off, so the host folds it beside `rt_evidence` without a second trace
    /// path.
    pub fn sampled_textures(&self) -> SampledTextureEvidence {
        sampled_texture_evidence()
    }
}

/// Attachment and pass context shared between [`TraceState::next_pass`] and
/// [`sample_grid`], which the host calls through separate device functions.
#[derive(Debug, Clone, Copy)]
struct SampleContext {
    pass: u32,
    draws: u32,
    target: Option<TraceTarget>,
    clear: Option<TraceClear>,
}

/// ADR-068: the clear state of the colour attachment a sampled pass renders to.
///
/// A pass either clears its first colour attachment at pass start or loads the
/// previous contents. A sub-pass that follows an explicit
/// `ClearRenderTargetView` is a clear too, so the sampled bytes can be
/// attributed to "after the clear" or "after the draws".
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TraceClear {
    /// The pass begins with a clear of the traced attachment.
    pub is_clear: bool,
    /// Colour that clear writes.
    pub color: [f64; 4],
}

/// Process-wide tracer state read by the host for telemetry and by the GPU
/// proof. Only touched while [`enabled`] is true.
#[derive(Default)]
struct TraceLog {
    records_described: u64,
    passes_sampled: u64,
    samples_recorded: u64,
    last_offscreen_nonzero_bytes: u64,
    last_offscreen_distinct_values: u32,
    failure: Option<String>,
    last_record: Option<DrawRecord>,
    sample_context: Option<SampleContext>,
    last_sample: Option<PixelStats>,
    /// ADR-068: bounded per-RT written-after-clear history.
    rts: RtHistory,
    /// ADR-069: bounded fragment texture binding/sample evidence.
    sampled_textures: SampledTextureLog,
}

static TRACE_LOG: OnceLock<Mutex<TraceLog>> = OnceLock::new();

fn trace_log() -> &'static Mutex<TraceLog> {
    TRACE_LOG.get_or_init(|| Mutex::new(TraceLog::default()))
}

fn with_log<R>(f: impl FnOnce(&mut TraceLog) -> R) -> R {
    let mut guard = trace_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    f(&mut guard)
}

/// Process-wide ABI binding totals: parameters a title wrote vs. the zero
/// default, summed over every recorded flush. Always on (cheap relaxed
/// atomics), independent of the opt-in draw tracer, so `telemetry.json` can
/// answer G6 on a boot that did not arm the trace.
static ABI_BOUND_PARAMETERS: AtomicU64 = AtomicU64::new(0);
static ABI_UNBOUND_PARAMETERS: AtomicU64 = AtomicU64::new(0);
static ABI_BOUND_BYTES: AtomicU64 = AtomicU64::new(0);
static ABI_UNBOUND_BYTES: AtomicU64 = AtomicU64::new(0);
static ABI_LAST_BOUND_PARAMETERS: AtomicU64 = AtomicU64::new(0);
static ABI_LAST_UNBOUND_PARAMETERS: AtomicU64 = AtomicU64::new(0);
static ABI_LAST_BOUND_BYTES: AtomicU64 = AtomicU64::new(0);
static ABI_LAST_KIND_BITS: AtomicU64 = AtomicU64::new(0);

/// Exact process-wide ABI binding totals and the last draw's shape.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbiBindingTelemetry {
    /// Title-written parameters across every recorded flush.
    pub bound_parameters: u64,
    /// Parameters filled with the zero default across every recorded flush.
    pub unbound_parameters: u64,
    /// Bytes the title-written arguments occupy.
    pub bound_bytes: u64,
    /// Bytes the zero default covers.
    pub unbound_bytes: u64,
    /// Last recorded flush's title-written parameter count.
    pub last_bound_parameters: u64,
    /// Last recorded flush's zero-default parameter count.
    pub last_unbound_parameters: u64,
    /// Last recorded flush's title-written bytes.
    pub last_bound_bytes: u64,
    /// Last recorded flush's `none|constants|view|table` shape.
    pub last_bound_kind: &'static str,
}

/// The exact missing wire concept when a texture/sampler source reaches the
/// fragment stage through no root parameter.
///
/// D3D12 exposes those sources through a descriptor heap. This wire has no
/// `SetDescriptorHeaps` command, so a pipeline whose converter reflection
/// lowers tables to directly indexed heap access (`buffer(0)`/`buffer(1)`)
/// can only be served by a heap command the guest never sends. The counter is
/// [`StageAbiTelemetry::fragment_source_unreachable`].
pub const FRAGMENT_SOURCE_UNREACHABLE_REASON: &str =
    "no wire SetDescriptorHeaps command and the fragment declares no table/texture root parameter";

static LAST_STAGE_MASK: AtomicU64 = AtomicU64::new(0);
static LAST_PS_ABI_PARAMETERS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_BOUND_PARAMETERS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_BOUND_CONSTANTS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_BOUND_VIEWS: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_BOUND_TABLES: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_TEXTURE_SOURCES_DECLARED: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_TEXTURE_SOURCES_BOUND: AtomicU64 = AtomicU64::new(0);
static LAST_TABLES_DROPPED_INERT: AtomicU64 = AtomicU64::new(0);
static LAST_PS_TABLES_DROPPED_INERT: AtomicU64 = AtomicU64::new(0);
static LAST_FRAGMENT_TEXTURE_SOURCES_DROPPED: AtomicU64 = AtomicU64::new(0);
static FRAGMENT_SOURCE_UNREACHABLE: AtomicU64 = AtomicU64::new(0);

/// Fixed reason word of the last fragment texture-source drop.
///
/// A `&'static str` cannot live in an atomic, and a flush already takes the
/// device mutex; this one is written only when the word changes.
static LAST_FRAGMENT_SOURCE_DROP_REASON: Mutex<&'static str> = Mutex::new("none");

/// Per-stage ABI observability of the last recorded draw.
///
/// Always on (relaxed atomics), independent of the opt-in draw tracer, so
/// `telemetry.json` can answer gate G5/G11 on a boot that did not arm the
/// trace. Every field is a count or a fixed reason word.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageAbiTelemetry {
    /// Stage layouts the last flush carried (bit 0 vertex … bit 4 compute).
    pub stage_mask: u8,
    /// Declared fragment parameters.
    pub ps_abi_parameters: u64,
    /// Fragment parameters a title write bound.
    pub ps_bound_parameters: u64,
    /// Bound fragment parameters of kind `Constant`.
    pub ps_bound_constants: u64,
    /// Bound fragment parameters of kind `CBV`/`SRV`/`UAV`.
    pub ps_bound_views: u64,
    /// Bound fragment parameters of kind `Table`/`Sampler`.
    pub ps_bound_tables: u64,
    /// Fragment texture/sampler sources the layout declares.
    pub fragment_texture_sources_declared: u64,
    /// Declared fragment sources a wire table bound.
    pub fragment_texture_sources_bound: u64,
    /// Declared fragment sources this draw could not bind.
    ///
    /// `declared > 0 && bound == 0` always pairs with a non-zero value here, so
    /// no draw leaves a declared source unbound without a counted reason; the
    /// word is [`Self::fragment_source_drop_reason`].
    pub fragment_texture_sources_dropped: u64,
    /// Fixed reason word for the drop: one of the `DROP_*` constants, or
    /// `none` when nothing was dropped.
    pub fragment_source_drop_reason: &'static str,
    /// Inert wire tables in the last flush.
    pub tables_dropped_inert: u64,
    /// Inert wire tables the fragment would have had to consume.
    pub ps_tables_dropped_inert: u64,
    /// Wire tables the fragment stage cannot address because it declares no
    /// table parameter (process-wide; see
    /// [`FRAGMENT_SOURCE_UNREACHABLE_REASON`]).
    pub fragment_source_unreachable: u64,
    /// Fixed reason word: the missing wire concept, or `none` when the count
    /// is zero.
    pub fragment_source_unreachable_reason: &'static str,
}

/// Records one wire table whose fragment texture/sampler source no declared
/// parameter can address.
pub fn note_fragment_source_unreachable() {
    FRAGMENT_SOURCE_UNREACHABLE.fetch_add(1, Ordering::Relaxed);
}

/// The per-stage ABI telemetry of the last recorded flush.
pub fn stage_abi_telemetry() -> StageAbiTelemetry {
    let unreachable = FRAGMENT_SOURCE_UNREACHABLE.load(Ordering::Relaxed);
    StageAbiTelemetry {
        stage_mask: LAST_STAGE_MASK.load(Ordering::Relaxed) as u8,
        ps_abi_parameters: LAST_PS_ABI_PARAMETERS.load(Ordering::Relaxed),
        ps_bound_parameters: LAST_FRAGMENT_BOUND_PARAMETERS.load(Ordering::Relaxed),
        ps_bound_constants: LAST_FRAGMENT_BOUND_CONSTANTS.load(Ordering::Relaxed),
        ps_bound_views: LAST_FRAGMENT_BOUND_VIEWS.load(Ordering::Relaxed),
        ps_bound_tables: LAST_FRAGMENT_BOUND_TABLES.load(Ordering::Relaxed),
        fragment_texture_sources_declared: LAST_FRAGMENT_TEXTURE_SOURCES_DECLARED
            .load(Ordering::Relaxed),
        fragment_texture_sources_bound: LAST_FRAGMENT_TEXTURE_SOURCES_BOUND.load(Ordering::Relaxed),
        fragment_texture_sources_dropped: LAST_FRAGMENT_TEXTURE_SOURCES_DROPPED
            .load(Ordering::Relaxed),
        fragment_source_drop_reason: *LAST_FRAGMENT_SOURCE_DROP_REASON
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()),
        tables_dropped_inert: LAST_TABLES_DROPPED_INERT.load(Ordering::Relaxed),
        ps_tables_dropped_inert: LAST_PS_TABLES_DROPPED_INERT.load(Ordering::Relaxed),
        fragment_source_unreachable: unreachable,
        fragment_source_unreachable_reason: if unreachable == 0 {
            "none"
        } else {
            FRAGMENT_SOURCE_UNREACHABLE_REASON
        },
    }
}

/// Clears the per-stage ABI telemetry.
///
/// Test-only: a proof that runs several ABI shapes in one process starts each
/// case from a clean count. Never called by the host.
#[doc(hidden)]
pub fn reset_stage_abi_telemetry() {
    LAST_STAGE_MASK.store(0, Ordering::Relaxed);
    LAST_PS_ABI_PARAMETERS.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_BOUND_PARAMETERS.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_BOUND_CONSTANTS.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_BOUND_VIEWS.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_BOUND_TABLES.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_TEXTURE_SOURCES_DECLARED.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_TEXTURE_SOURCES_BOUND.store(0, Ordering::Relaxed);
    LAST_FRAGMENT_TEXTURE_SOURCES_DROPPED.store(0, Ordering::Relaxed);
    *LAST_FRAGMENT_SOURCE_DROP_REASON
        .lock()
        .unwrap_or_else(|poison| poison.into_inner()) = "none";
    LAST_TABLES_DROPPED_INERT.store(0, Ordering::Relaxed);
    LAST_PS_TABLES_DROPPED_INERT.store(0, Ordering::Relaxed);
    FRAGMENT_SOURCE_UNREACHABLE.store(0, Ordering::Relaxed);
}

/// Records one ABI flush's binding summary.
pub fn note_abi_binding(summary: AbiBindingSummary) {
    // Fragment counters describe the last *fragment* flush: a following
    // compute dispatch must not overwrite them with zeros.
    if summary.stage_mask & 0b10 != 0 {
        LAST_STAGE_MASK.store(u64::from(summary.stage_mask), Ordering::Relaxed);
        LAST_PS_ABI_PARAMETERS.store(u64::from(summary.ps_abi_parameters), Ordering::Relaxed);
        LAST_FRAGMENT_BOUND_PARAMETERS.store(
            u64::from(summary.fragment_bound_parameters),
            Ordering::Relaxed,
        );
        LAST_FRAGMENT_BOUND_CONSTANTS.store(
            u64::from(summary.fragment_bound_constants),
            Ordering::Relaxed,
        );
        LAST_FRAGMENT_BOUND_VIEWS.store(u64::from(summary.fragment_bound_views), Ordering::Relaxed);
        LAST_FRAGMENT_BOUND_TABLES
            .store(u64::from(summary.fragment_bound_tables), Ordering::Relaxed);
        LAST_FRAGMENT_TEXTURE_SOURCES_DECLARED.store(
            u64::from(summary.fragment_texture_sources_declared),
            Ordering::Relaxed,
        );
        LAST_FRAGMENT_TEXTURE_SOURCES_BOUND.store(
            u64::from(summary.fragment_texture_sources_bound),
            Ordering::Relaxed,
        );
        LAST_FRAGMENT_TEXTURE_SOURCES_DROPPED.store(
            u64::from(summary.fragment_texture_sources_dropped),
            Ordering::Relaxed,
        );
        let reason = if summary.fragment_texture_sources_dropped == 0 {
            "none"
        } else {
            summary.fragment_source_drop_reason
        };
        *LAST_FRAGMENT_SOURCE_DROP_REASON
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = reason;
        LAST_TABLES_DROPPED_INERT.store(u64::from(summary.tables_dropped_inert), Ordering::Relaxed);
        LAST_PS_TABLES_DROPPED_INERT.store(
            u64::from(summary.ps_tables_dropped_inert),
            Ordering::Relaxed,
        );
    }
    ABI_BOUND_PARAMETERS.fetch_add(u64::from(summary.bound_parameters), Ordering::Relaxed);
    ABI_UNBOUND_PARAMETERS.fetch_add(u64::from(summary.unbound_parameters), Ordering::Relaxed);
    ABI_BOUND_BYTES.fetch_add(u64::from(summary.bound_bytes), Ordering::Relaxed);
    ABI_UNBOUND_BYTES.fetch_add(u64::from(summary.unbound_bytes), Ordering::Relaxed);
    ABI_LAST_BOUND_PARAMETERS.store(u64::from(summary.bound_parameters), Ordering::Relaxed);
    ABI_LAST_UNBOUND_PARAMETERS.store(u64::from(summary.unbound_parameters), Ordering::Relaxed);
    ABI_LAST_BOUND_BYTES.store(u64::from(summary.bound_bytes), Ordering::Relaxed);
    ABI_LAST_KIND_BITS.store(u64::from(summary.kind_bits()), Ordering::Relaxed);
}

/// The last recorded ABI binding summary.
///
/// Unlike [`last_record`] this is available without arming the draw tracer, so
/// the GPU proof can assert the per-draw counts directly.
pub fn last_abi_binding() -> AbiBindingSummary {
    let bits = ABI_LAST_KIND_BITS.load(Ordering::Relaxed) as u8;
    AbiBindingSummary {
        bound_parameters: ABI_LAST_BOUND_PARAMETERS.load(Ordering::Relaxed) as u32,
        unbound_parameters: ABI_LAST_UNBOUND_PARAMETERS.load(Ordering::Relaxed) as u32,
        bound_bytes: ABI_LAST_BOUND_BYTES.load(Ordering::Relaxed) as u32,
        unbound_bytes: 0,
        constants: bits & 0b001 != 0,
        view: bits & 0b010 != 0,
        table: bits & 0b100 != 0,
        ..AbiBindingSummary::default()
    }
}

/// A snapshot of the process-wide ABI binding totals.
pub fn abi_binding_telemetry() -> AbiBindingTelemetry {
    AbiBindingTelemetry {
        bound_parameters: ABI_BOUND_PARAMETERS.load(Ordering::Relaxed),
        unbound_parameters: ABI_UNBOUND_PARAMETERS.load(Ordering::Relaxed),
        bound_bytes: ABI_BOUND_BYTES.load(Ordering::Relaxed),
        unbound_bytes: ABI_UNBOUND_BYTES.load(Ordering::Relaxed),
        last_bound_parameters: ABI_LAST_BOUND_PARAMETERS.load(Ordering::Relaxed),
        last_unbound_parameters: ABI_LAST_UNBOUND_PARAMETERS.load(Ordering::Relaxed),
        last_bound_bytes: ABI_LAST_BOUND_BYTES.load(Ordering::Relaxed),
        last_bound_kind: AbiBindingSummary {
            bound_parameters: ABI_LAST_BOUND_PARAMETERS.load(Ordering::Relaxed) as u32,
            unbound_parameters: ABI_LAST_UNBOUND_PARAMETERS.load(Ordering::Relaxed) as u32,
            bound_bytes: ABI_LAST_BOUND_BYTES.load(Ordering::Relaxed) as u32,
            unbound_bytes: 0,
            constants: ABI_LAST_KIND_BITS.load(Ordering::Relaxed) & 0b001 != 0,
            view: ABI_LAST_KIND_BITS.load(Ordering::Relaxed) & 0b010 != 0,
            table: ABI_LAST_KIND_BITS.load(Ordering::Relaxed) & 0b100 != 0,
            ..AbiBindingSummary::default()
        }
        .bound_kind(),
    }
}

/// Clears the process-wide ABI binding totals and last-draw summary.
///
/// Test-only: a proof that runs several ABI shapes in one process starts each
/// case from a clean count. Never called by the host.
#[doc(hidden)]
pub fn reset_abi_binding_telemetry() {
    ABI_BOUND_PARAMETERS.store(0, Ordering::Relaxed);
    ABI_UNBOUND_PARAMETERS.store(0, Ordering::Relaxed);
    ABI_BOUND_BYTES.store(0, Ordering::Relaxed);
    ABI_UNBOUND_BYTES.store(0, Ordering::Relaxed);
    ABI_LAST_BOUND_PARAMETERS.store(0, Ordering::Relaxed);
    ABI_LAST_UNBOUND_PARAMETERS.store(0, Ordering::Relaxed);
    ABI_LAST_BOUND_BYTES.store(0, Ordering::Relaxed);
    ABI_LAST_KIND_BITS.store(0, Ordering::Relaxed);
    reset_stage_abi_telemetry();
}

/// Bounded picture of what the tracer saw, for `telemetry.json`.
///
/// When the trace is off this returns an all-zero report with
/// `enabled: false` without allocating or locking the log.
pub fn report() -> TraceReport {
    let enabled = enabled();
    if !enabled {
        return TraceReport::default();
    }
    let log = trace_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    // A pass that was selected but whose readback never reached `sample_grid`
    // (commit error, dead texture, host shutdown) is visible as a mismatch
    // instead of silently keeping stale zeroes.
    let failure = log.failure.clone().or_else(|| {
        (log.passes_sampled > log.samples_recorded).then(|| "sample-not-read".to_string())
    });
    TraceReport {
        enabled,
        traced_work: log.records_described,
        traced_passes: log.passes_sampled,
        last_offscreen_nonzero_bytes: log.last_offscreen_nonzero_bytes,
        last_offscreen_distinct_values: log.last_offscreen_distinct_values,
        last_offscreen_distinct_pixels: log
            .last_sample
            .map_or(0, |sample| sample.distinct_pixels_after_draws),
        failure,
    }
}

/// The most recent described draw/dispatch, if the trace is on and one was
/// encoded. Diagnostic accessor for the GPU proof; the host reads the counts.
pub fn last_record() -> Option<DrawRecord> {
    if !enabled() {
        return None;
    }
    trace_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .last_record
}

/// The most recent pixel summary, if the trace is on and a pass was sampled.
pub fn last_sample() -> Option<PixelStats> {
    if !enabled() {
        return None;
    }
    trace_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .last_sample
}

/// The attachment of the most recently sampled pass, if the trace is on.
///
/// The indexed-draw probe stamps this pass-level shape (width, height, format)
/// onto its rows: the device samples a pass after its draws execute, so a
/// truly per-draw attachment shape would be invented. `None` means no pass has
/// been sampled yet, which the probe publishes as `rt_known: false`.
pub fn last_target() -> Option<TraceTarget> {
    if !enabled() {
        return None;
    }
    with_log(|log| {
        // The sample context is consumed when its readback is summarized, so
        // fall back to the target the last completed summary names. Without
        // this, a sampled geometry pass reported `rt_known = false` after its
        // readback even though `last_offscreen_nonzero_bytes` was non-zero.
        log.sample_context
            .and_then(|context| context.target)
            .or_else(|| log.last_sample.and_then(|sample| sample.target))
    })
}

/// Records the first bounded tracer failure.
///
/// The device readback path currently prints `draw_trace_rt failure=...`
/// directly; wiring it here as well is a device.rs follow-up.
pub fn note_failure(message: &str) {
    with_log(|log| {
        if log.failure.is_none() {
            let mut bounded = message.to_string();
            bounded.truncate(MAX_FAILURE_BYTES);
            log.failure = Some(bounded);
        }
    });
}

/// Clears the process-wide report.
///
/// Test-only: the GPU proof runs two attachments in one process, so each case
/// starts from a clean report. Never called by the host.
#[doc(hidden)]
pub fn reset() {
    ENABLED.store(0, Ordering::Relaxed);
    WORK_DETAILS_ONLY.store(false, Ordering::Relaxed);
    with_log(|log| *log = TraceLog::default());
    reset_work_trace();
    reset_stage_in();
    reset_position_sources();
    reset_root_view_words();
    reset_fragment_probe();
}

/// One attachment the tracer may sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceTarget {
    /// Level-0 texture of the pass's first colour attachment.
    ///
    /// Stored as a plain address so the tracer state stays `Send`; the host
    /// casts it back while the registry still owns the texture.
    pub texture: usize,
    /// Attachment width in texels.
    pub width: u32,
    /// Attachment height in texels.
    pub height: u32,
    /// Attachment pixel format name.
    pub format: &'static str,
    /// Whether the texture is the registered swapchain surface.
    pub swapchain: bool,
}

/// Converter ABI stage slots a draw trace may describe, in the same bit order
/// as the pipeline's stage-presence mask: vertex, fragment, mesh, object,
/// compute.
pub const ABI_STAGE_SLOTS: usize = 5;

/// Stable stage label for slot `index` of [`StageAbiShape`].
pub fn abi_stage_name(index: usize) -> &'static str {
    match index {
        0 => "vertex",
        1 => "fragment",
        2 => "mesh",
        3 => "object",
        4 => "compute",
        _ => "unknown",
    }
}

/// Bounded ABI shape of one stage layout for one encoded draw.
///
/// Counts and argument-buffer byte offsets only: no register values, handles
/// or payload bytes. `encoded_*` describes what the builder actually wrote, so
/// a declared parameter left at the zero default is visible as a declared /
/// encoded mismatch instead of an inferred one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageAbiShape {
    /// The selected pipeline carries this stage layout.
    pub present: bool,
    /// Declared parameters in the stage's top-level argument buffer.
    pub declared_parameters: u32,
    /// Declared parameters of kind `Constant`.
    pub declared_constants: u32,
    /// Declared parameters of kind `CBV`/`SRV`/`UAV`.
    pub declared_views: u32,
    /// Declared parameters of kind `Table`/`Sampler`.
    pub declared_tables: u32,
    /// Parameters the builder wrote for this draw (title writes and the
    /// host's MEMORY_SPACE zero defaults).
    pub encoded_parameters: u32,
    /// Bytes those writes covered.
    pub encoded_bytes: u32,
    /// First byte offset any write touched.
    pub encoded_start: u32,
    /// One past the last byte offset any write touched.
    pub encoded_end: u32,
    /// Offset of the parameter a bound root view filled (`0` with no bound
    /// view).
    pub bound_root_view_offset: u32,
    /// Reflected size of that parameter (`0` with no bound view).
    pub bound_root_view_size: u32,
}

/// What one ABI flush wrote into the top-level argument buffer(s).
///
/// A parameter is **bound** only when a title `SetRootConstants`,
/// `SetRootBufferView` or `SetDescriptorTable` wrote it. Every declared
/// parameter without such a write is **unbound** and is filled with the zero
/// default the builder starts from (`MEMORY_SPACE` host-owned parameters are
/// also counted here: they are not title writes).
///
/// The `fragment_*` fields answer gate G5/G11 of the Boot #32 audit per stage:
/// what the fragment stage declares, what it actually bound, and how many wire
/// tables that carry a texture/sampler source could not be bound at all.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AbiBindingSummary {
    /// Declared parameters that received a title-written argument.
    pub bound_parameters: u32,
    /// Declared parameters with no title write (zero default).
    pub unbound_parameters: u32,
    /// Bytes a title-written argument occupies (constants bytes, 8-byte
    /// device addresses / table pointers).
    pub bound_bytes: u32,
    /// Bytes the zero default covers for the unbound parameters.
    pub unbound_bytes: u32,
    /// At least one bound parameter is a root-constants block.
    pub constants: bool,
    /// At least one bound parameter is a root CBV/SRV/UAV.
    pub view: bool,
    /// At least one bound parameter is a descriptor table.
    pub table: bool,
    /// Bit mask of the stage layouts the flushed pipeline carries (bit 0
    /// vertex, bit 1 fragment, bit 2 mesh, bit 3 object, bit 4 compute).
    pub stage_mask: u8,
    /// Declared parameters of the fragment stage. `0` when the pipeline has no
    /// fragment layout.
    pub ps_abi_parameters: u32,
    /// Fragment parameters a title root write bound.
    pub fragment_bound_parameters: u32,
    /// Bound fragment parameters of kind `Constant`.
    pub fragment_bound_constants: u32,
    /// Bound fragment parameters of kind `CBV`/`SRV`/`UAV`.
    pub fragment_bound_views: u32,
    /// Bound fragment parameters of kind `Table`/`Sampler`.
    pub fragment_bound_tables: u32,
    /// Fragment table parameters whose range kind can carry a texture or
    /// sampler source (a reflected `Unspecified` table is included: converter
    /// reflection never names the range kind).
    pub fragment_texture_sources_declared: u32,
    /// Those declared fragment sources a wire table with a texture/sampler
    /// entry actually bound.
    pub fragment_texture_sources_bound: u32,
    /// Declared fragment sources this draw could not bind.
    ///
    /// `declared > 0 && bound == 0` always pairs with a non-zero value here so a
    /// declared source is never unbound without a counted reason; the word is
    /// [`Self::fragment_source_drop_reason`].
    pub fragment_texture_sources_dropped: u32,
    /// Fixed reason word of the drop (one of the `DROP_*` constants, or `none`).
    pub fragment_source_drop_reason: &'static str,
    /// Wire tables this draw left inert (the bound pipeline declares no root
    /// parameter that can address them).
    pub tables_dropped_inert: u32,
    /// Inert wire tables the fragment stage would have had to consume.
    pub ps_tables_dropped_inert: u32,
    /// Inert wire tables while the fragment stage declares no table parameter
    /// at all: the fragment has no root-parameter path to them, and the wire
    /// carries no descriptor heap. The missing concept is named by
    /// [`FRAGMENT_SOURCE_UNREACHABLE_REASON`].
    pub fragment_source_unreachable: u32,
    /// Per-stage declared/encoded shape, indexed by [`abi_stage_name`].
    pub stages: [StageAbiShape; ABI_STAGE_SLOTS],
    /// ADR-069: fragment texture bindings this draw bound (first
    /// [`MAX_TEXTURE_BINDINGS`]).
    pub fragment_textures: TextureBindingList,
}

impl AbiBindingSummary {
    /// `none`, `constants`, `view`, `table`, or the `+`-joined combination.
    pub fn bound_kind(&self) -> &'static str {
        let bits = self.kind_bits();
        match bits {
            0 => "none",
            0b001 => "constants",
            0b010 => "view",
            0b100 => "table",
            0b011 => "constants+view",
            0b101 => "constants+table",
            0b110 => "view+table",
            _ => "constants+view+table",
        }
    }

    /// Bit mask: bit 0 constants, bit 1 view, bit 2 table.
    pub fn kind_bits(&self) -> u8 {
        u8::from(self.constants) | (u8::from(self.view) << 1) | (u8::from(self.table) << 2)
    }
}

/// ADR-069: one fragment texture binding a traced draw bound.
///
/// `texture` is the opaque host texture handle, used only as a key for the
/// bounded readback and never published: the telemetry carries the one-based
/// [`TextureBindingList`] ordinal instead. Every other field is a fixed word or a
/// dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureBindingInfo {
    /// Opaque `MTLTexture` handle; never serialized.
    pub texture: usize,
    /// Metal pixel-format name (`rgba8unorm`, `bgra8unorm`, ...) or `unknown`.
    pub format: &'static str,
    /// Level-0 width in texels.
    pub width: u32,
    /// Level-0 height in texels.
    pub height: u32,
    /// Stage that bound it (`fragment` for every current caller).
    pub stage: &'static str,
    /// Whether the texture is a render target of any pass in this submission.
    pub sampled_is_pass_target: bool,
}

impl Default for TextureBindingInfo {
    fn default() -> Self {
        Self {
            texture: 0,
            format: "none",
            width: 0,
            height: 0,
            stage: "none",
            sampled_is_pass_target: false,
        }
    }
}

/// ADR-069: the bounded first [`MAX_TEXTURE_BINDINGS`] fragment texture bindings
/// of one traced draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureBindingList {
    /// Retained bindings, in wire order.
    pub bindings: [TextureBindingInfo; MAX_TEXTURE_BINDINGS],
    /// Number of retained bindings (`<= MAX_TEXTURE_BINDINGS`).
    pub len: u32,
    /// Bindings the draw observed before the per-draw cap.
    pub total: u32,
}

impl Default for TextureBindingList {
    fn default() -> Self {
        Self {
            bindings: [TextureBindingInfo::default(); MAX_TEXTURE_BINDINGS],
            len: 0,
            total: 0,
        }
    }
}

impl TextureBindingList {
    /// Appends one binding, keeping the first [`MAX_TEXTURE_BINDINGS`].
    pub fn push(&mut self, binding: TextureBindingInfo) {
        self.total = self.total.saturating_add(1);
        let index = self.len as usize;
        if index < MAX_TEXTURE_BINDINGS {
            self.bindings[index] = binding;
            self.len = self.len.saturating_add(1);
        }
    }

    /// Bindings observed past the per-draw cap.
    pub fn dropped(&self) -> u32 {
        self.total.saturating_sub(self.len)
    }

    /// Retained bindings as a slice.
    pub fn as_slice(&self) -> &[TextureBindingInfo] {
        &self.bindings[..self.len as usize]
    }
}

/// ADR-069: one texture sample the host reads back after its submission commits.
///
/// It is an internal queue item, not telemetry: `texture` is the opaque handle
/// the device retains, and `ordinal` addresses the published evidence entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingTextureSample {
    /// One-based ordinal of the evidence entry this sample fills.
    pub ordinal: u32,
    /// Opaque `MTLTexture` handle to read back.
    pub texture: usize,
    /// Format name published with the binding.
    pub format: &'static str,
    /// Level-0 width in texels.
    pub width: u32,
    /// Level-0 height in texels.
    pub height: u32,
    /// Whether the texture is a render target of this submission.
    pub sampled_is_pass_target: bool,
}

/// ADR-069: counts and class of one bounded texture grid sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureSampleStats {
    /// Sampled bytes that are not zero.
    pub nonzero_bytes: u64,
    /// Bytes sampled (one grid texel is four bytes).
    pub sampled_bytes: u64,
    /// Distinct RGBA texels, saturated at [`MAX_DISTINCT_PIXELS`].
    pub distinct_pixels: u32,
    /// Texels sampled.
    pub sampled_texels: u32,
    /// Sampled texels with at least one non-zero channel.
    pub nonzero_texels: u32,
}

impl Default for TextureSampleStats {
    fn default() -> Self {
        Self {
            nonzero_bytes: 0,
            sampled_bytes: 0,
            distinct_pixels: 0,
            sampled_texels: 0,
            nonzero_texels: 0,
        }
    }
}

impl TextureSampleStats {
    /// Derives the fixed class word from the sampled texels.
    ///
    /// `zero`: no texel has a non-zero channel. `non-zero`: every sampled texel
    /// has one. `partial`: the grid mixes both, which is what a mostly black
    /// composition target with a small lit region reads as.
    pub fn class(&self) -> &'static str {
        if self.sampled_texels == 0 || self.sampled_bytes == 0 {
            TEXTURE_CLASS_ZERO
        } else if self.nonzero_texels == 0 {
            TEXTURE_CLASS_ZERO
        } else if self.nonzero_texels >= self.sampled_texels {
            TEXTURE_CLASS_NONZERO
        } else {
            TEXTURE_CLASS_PARTIAL
        }
    }
}

/// ADR-069: the outcome of one bounded texture readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSampleOutcome {
    /// The texture was read and classified.
    Sampled(TextureSampleStats),
    /// The texture could not be read; the word is one of the
    /// `TEXTURE_UNREADABLE_*` constants.
    Unreadable(&'static str),
    /// The texture's pixel format is not RGBA8/BGRA8.
    NotColor,
}

impl TextureSampleOutcome {
    /// The fixed class word this outcome publishes.
    pub fn class(&self) -> &'static str {
        match self {
            Self::Sampled(stats) => stats.class(),
            Self::Unreadable(_) => TEXTURE_CLASS_UNREADABLE,
            Self::NotColor => TEXTURE_CLASS_NOT_COLOR,
        }
    }

    /// The fixed unreadable reason, or `none`.
    pub fn unreadable_reason(&self) -> &'static str {
        match self {
            Self::Sampled(_) => "none",
            Self::Unreadable(reason) => reason,
            Self::NotColor => TEXTURE_UNREADABLE_NON_COLOR_FORMAT,
        }
    }
}

/// ADR-069: one published fragment texture binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampledTextureEntry {
    /// One-based ordinal of this binding in the process-wide list.
    pub ordinal: u32,
    /// Selected draw pipeline that bound it (numbers only).
    pub pipeline_id: u64,
    /// That pipeline's observed draw count when this binding was sampled.
    pub pipeline_draws: u64,
    /// Stage that bound it.
    pub stage: &'static str,
    /// Metal pixel-format name.
    pub format: &'static str,
    /// Level-0 width in texels.
    pub width: u32,
    /// Level-0 height in texels.
    pub height: u32,
    /// Whether the texture is a render target of the same submission.
    pub sampled_is_pass_target: bool,
    /// Whether a readback was attempted and classified.
    pub sampled: bool,
    /// Fixed class word (one of the `TEXTURE_CLASS_*` constants).
    pub class: &'static str,
    /// Non-zero bytes of the bounded grid sample.
    pub nonzero_bytes: u64,
    /// Bytes of the bounded grid sample.
    pub sampled_bytes: u64,
    /// Distinct RGBA texels of the bounded grid sample.
    pub distinct_pixels: u32,
    /// Fixed unreadable reason, or `none`.
    pub unreadable_reason: &'static str,
}

impl Default for SampledTextureEntry {
    fn default() -> Self {
        Self {
            ordinal: 0,
            pipeline_id: 0,
            pipeline_draws: 0,
            stage: "none",
            format: "none",
            width: 0,
            height: 0,
            sampled_is_pass_target: false,
            sampled: false,
            class: TEXTURE_CLASS_UNSAMPLED,
            nonzero_bytes: 0,
            sampled_bytes: 0,
            distinct_pixels: 0,
            unreadable_reason: "none",
        }
    }
}

impl SampledTextureEntry {
    /// One log line: counts, class and format/size only.
    pub fn line(&self) -> String {
        format!(
            "draw_trace_texture ordinal={} pipeline={} pipeline_draws={} stage={} format={} \
             size={}x{} sampled_is_pass_target={} class={} nonzero_bytes={} sampled_bytes={} \
             distinct_pixels={} unreadable={}",
            self.ordinal,
            self.pipeline_id,
            self.pipeline_draws,
            self.stage,
            self.format,
            self.width,
            self.height,
            if self.sampled_is_pass_target {
                "yes"
            } else {
                "no"
            },
            self.class,
            self.nonzero_bytes,
            self.sampled_bytes,
            self.distinct_pixels,
            self.unreadable_reason
        )
    }
}

/// ADR-069: the bounded evidence for the fragment textures the traced draws bound.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SampledTextureEvidence {
    /// Bindings published (`<= MAX_TEXTURE_BINDINGS`).
    pub bindings_traced: u64,
    /// Bindings observed past the caps.
    pub bindings_dropped: u64,
    /// Submissions whose first textures were read back.
    pub submissions_sampled: u64,
    /// Bindings a readback classified.
    pub textures_sampled: u64,
    /// Bindings that are also render targets of the same submission.
    pub sampled_is_pass_target: u64,
    /// Bindings classified `zero`.
    pub class_zero: u64,
    /// Bindings classified `non-zero`.
    pub class_non_zero: u64,
    /// Bindings classified `partial`.
    pub class_partial: u64,
    /// Bindings classified `unreadable`.
    pub class_unreadable: u64,
    /// Bindings classified `not-a-color-format`.
    pub class_not_color: u64,
    /// Unreadable bindings whose handle no longer resolved.
    pub unreadable_gone: u64,
    /// Unreadable bindings whose private-storage readback failed.
    pub unreadable_private_storage: u64,
    /// Bindings whose format is not a colour format.
    pub unreadable_non_color_format: u64,
    /// Bindings too large for a bounded readback.
    pub unreadable_too_large: u64,
    /// Per-binding rows in first-seen order.
    pub bindings: Vec<SampledTextureEntry>,
}

impl SampledTextureEvidence {
    /// The evidence as the `sampled_textures` JSON object.
    ///
    /// Field names, in emitted order: `bindings_traced`, `bindings_dropped`,
    /// `submissions_sampled`, `textures_sampled`, `sampled_is_pass_target`,
    /// `class_zero`, `class_non_zero`, `class_partial`, `class_unreadable`,
    /// `class_not_color`, `unreadable_gone`, `unreadable_private_storage`,
    /// `unreadable_non_color_format`, `unreadable_too_large`, `bindings`. Each
    /// row carries `ordinal`, `pipeline_id`, `pipeline_draws`, `stage`,
    /// `format`, `width`, `height`, `sampled_is_pass_target`, `sampled`,
    /// `class`, `nonzero_bytes`, `sampled_bytes`, `distinct_pixels` and
    /// `unreadable`.
    pub fn json_members(&self) -> String {
        let bindings = self
            .bindings
            .iter()
            .map(|entry| {
                format!(
                    "{{\"ordinal\": {}, \"pipeline_id\": {}, \"pipeline_draws\": {}, \
                     \"stage\": \"{}\", \"format\": \"{}\", \
                     \"width\": {}, \"height\": {}, \"sampled_is_pass_target\": {}, \
                     \"sampled\": {}, \"class\": \"{}\", \"nonzero_bytes\": {}, \
                     \"sampled_bytes\": {}, \"distinct_pixels\": {}, \
                     \"unreadable\": \"{}\"}}",
                    entry.ordinal,
                    entry.pipeline_id,
                    entry.pipeline_draws,
                    entry.stage,
                    entry.format,
                    entry.width,
                    entry.height,
                    entry.sampled_is_pass_target,
                    entry.sampled,
                    entry.class,
                    entry.nonzero_bytes,
                    entry.sampled_bytes,
                    entry.distinct_pixels,
                    entry.unreadable_reason
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "\"bindings_traced\": {}, \"bindings_dropped\": {}, \
             \"submissions_sampled\": {}, \"textures_sampled\": {}, \
             \"sampled_is_pass_target\": {}, \"class_zero\": {}, \
             \"class_non_zero\": {}, \"class_partial\": {}, \"class_unreadable\": {}, \
             \"class_not_color\": {}, \"unreadable_gone\": {}, \
             \"unreadable_private_storage\": {}, \"unreadable_non_color_format\": {}, \
             \"unreadable_too_large\": {}, \"bindings\": [{}]",
            self.bindings_traced,
            self.bindings_dropped,
            self.submissions_sampled,
            self.textures_sampled,
            self.sampled_is_pass_target,
            self.class_zero,
            self.class_non_zero,
            self.class_partial,
            self.class_unreadable,
            self.class_not_color,
            self.unreadable_gone,
            self.unreadable_private_storage,
            self.unreadable_non_color_format,
            self.unreadable_too_large,
            bindings
        )
    }

    /// The evidence as one JSON object.
    pub fn json_value(&self) -> String {
        format!("{{{}}}", self.json_members())
    }
}

/// ADR-069: bounded process-wide binding/sample log.
#[derive(Default)]
struct SampledTextureLog {
    bindings: Vec<SampledTextureEntry>,
    dropped: u64,
    submissions: u64,
    /// Every tracked pipeline's draw count, bounded to
    /// [`MAX_TRACKED_PIPELINES`]. Numbers only: a pipeline id and a count.
    pipeline_draws: Vec<(u64, u64)>,
    /// Heavy pipelines whose bindings were published, bounded to
    /// [`MAX_SAMPLED_PIPELINES`], with the pipeline's current draw count.
    sampled_pipelines: Vec<(u64, u64)>,
}

impl SampledTextureLog {
    /// Publishes one draw's bindings and returns their one-based ordinals.
    fn note_draw(
        &mut self,
        pipeline_id: u64,
        pipeline_draws: u64,
        list: &TextureBindingList,
        limit: usize,
    ) -> [u32; MAX_TEXTURE_BINDINGS] {
        let mut ordinals = [0u32; MAX_TEXTURE_BINDINGS];
        self.dropped = self.dropped.saturating_add(u64::from(list.dropped()));
        for (index, binding) in list.as_slice().iter().enumerate() {
            if self.bindings.len() >= limit.min(MAX_TEXTURE_BINDINGS) {
                self.dropped = self.dropped.saturating_add(1);
                continue;
            }
            let ordinal = self.bindings.len() as u32 + 1;
            ordinals[index] = ordinal;
            self.bindings.push(SampledTextureEntry {
                ordinal,
                pipeline_id,
                pipeline_draws,
                stage: binding.stage,
                format: binding.format,
                width: binding.width,
                height: binding.height,
                sampled_is_pass_target: binding.sampled_is_pass_target,
                ..SampledTextureEntry::default()
            });
        }
        ordinals
    }

    /// Tracks one draw and publishes its bindings only when its pipeline is
    /// heavy enough to draw the frame.
    ///
    /// The first-ten line trace samples whatever it happened to see first, so a
    /// UI/rect-list pipeline could stand in for the world. This counts every
    /// draw of every pipeline instead and publishes a pipeline's bindings once
    /// it has drawn more times than that whole trace. At most
    /// [`MAX_SAMPLED_PIPELINES`] pipelines are published; the census is a set
    /// of numbers, never a per-draw payload.
    fn note_weighted_draw(
        &mut self,
        pipeline_id: u64,
        list: &TextureBindingList,
    ) -> [u32; MAX_TEXTURE_BINDINGS] {
        if pipeline_id == 0 {
            return [0u32; MAX_TEXTURE_BINDINGS];
        }
        let weight = match self
            .pipeline_draws
            .iter_mut()
            .find(|(id, _)| *id == pipeline_id)
        {
            Some((_, count)) => {
                *count = count.saturating_add(1);
                *count
            }
            None => {
                if self.pipeline_draws.len() >= MAX_TRACKED_PIPELINES {
                    return [0u32; MAX_TEXTURE_BINDINGS];
                }
                self.pipeline_draws.push((pipeline_id, 1));
                1
            }
        };
        if weight < HEAVY_PIPELINE_DRAWS {
            return [0u32; MAX_TEXTURE_BINDINGS];
        }
        // An already-published pipeline keeps its slot and its current weight,
        // so a later pipeline must actually out-draw the heaviest one.
        if let Some((_, sampled_weight)) = self
            .sampled_pipelines
            .iter_mut()
            .find(|(id, _)| *id == pipeline_id)
        {
            *sampled_weight = weight;
            return [0u32; MAX_TEXTURE_BINDINGS];
        }
        let heaviest = self
            .sampled_pipelines
            .iter()
            .map(|(_, sampled_weight)| *sampled_weight)
            .max()
            .unwrap_or(0);
        if weight <= heaviest || self.sampled_pipelines.len() >= MAX_SAMPLED_PIPELINES {
            return [0u32; MAX_TEXTURE_BINDINGS];
        }
        self.sampled_pipelines.push((pipeline_id, weight));
        self.note_draw(pipeline_id, weight, list, MAX_TEXTURE_BINDINGS)
    }

    /// Silently ignores an ordinal that no published binding carries.
    fn note_sample(&mut self, ordinal: u32, outcome: TextureSampleOutcome) {
        if ordinal == 0 {
            return;
        }
        let Some(entry) = self
            .bindings
            .iter_mut()
            .find(|entry| entry.ordinal == ordinal)
        else {
            return;
        };
        entry.sampled = true;
        entry.class = outcome.class();
        entry.unreadable_reason = outcome.unreadable_reason();
        if let TextureSampleOutcome::Sampled(stats) = outcome {
            entry.nonzero_bytes = stats.nonzero_bytes;
            entry.sampled_bytes = stats.sampled_bytes;
            entry.distinct_pixels = stats.distinct_pixels;
        }
    }

    /// The whole bounded log as the telemetry value.
    fn evidence(&self) -> SampledTextureEvidence {
        let mut evidence = SampledTextureEvidence {
            bindings_traced: self.bindings.len() as u64,
            bindings_dropped: self.dropped,
            submissions_sampled: self.submissions,
            bindings: self.bindings.clone(),
            ..SampledTextureEvidence::default()
        };
        for entry in &self.bindings {
            if entry.sampled_is_pass_target {
                evidence.sampled_is_pass_target = evidence.sampled_is_pass_target.saturating_add(1);
            }
            if !entry.sampled {
                continue;
            }
            evidence.textures_sampled = evidence.textures_sampled.saturating_add(1);
            match entry.class {
                TEXTURE_CLASS_ZERO => evidence.class_zero = evidence.class_zero.saturating_add(1),
                TEXTURE_CLASS_NONZERO => {
                    evidence.class_non_zero = evidence.class_non_zero.saturating_add(1)
                }
                TEXTURE_CLASS_PARTIAL => {
                    evidence.class_partial = evidence.class_partial.saturating_add(1)
                }
                TEXTURE_CLASS_UNREADABLE => {
                    evidence.class_unreadable = evidence.class_unreadable.saturating_add(1)
                }
                TEXTURE_CLASS_NOT_COLOR => {
                    evidence.class_not_color = evidence.class_not_color.saturating_add(1)
                }
                _ => {}
            }
            match entry.unreadable_reason {
                TEXTURE_UNREADABLE_GONE => {
                    evidence.unreadable_gone = evidence.unreadable_gone.saturating_add(1)
                }
                TEXTURE_UNREADABLE_PRIVATE_STORAGE => {
                    evidence.unreadable_private_storage =
                        evidence.unreadable_private_storage.saturating_add(1)
                }
                TEXTURE_UNREADABLE_NON_COLOR_FORMAT => {
                    evidence.unreadable_non_color_format =
                        evidence.unreadable_non_color_format.saturating_add(1)
                }
                TEXTURE_UNREADABLE_TOO_LARGE => {
                    evidence.unreadable_too_large = evidence.unreadable_too_large.saturating_add(1)
                }
                _ => {}
            }
        }
        evidence
    }
}

/// One traced draw's depth test decision.
///
/// Published at encode time, when the render encoder actually holds the bound
/// pipeline/depth state and the pass's depth attachment. Values are copied from
/// the state the host built, never re-derived from the guest at draw time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawDepth {
    /// The state's decoded `depth_enable`.
    pub enabled: bool,
    /// The state's decoded `depth_write`.
    pub write: bool,
    /// Fixed name of the bound compare function.
    pub func: &'static str,
    /// Whether the pass carried a depth attachment.
    pub attachment_bound: bool,
    /// The state's decoded `stencil_enable`. Enabling it on a plane the guest
    /// never cleared is a way for every fragment of every draw to fail one
    /// test while the depth fields still read `always`.
    pub stencil_enabled: bool,
    /// Fixed name of the front face's compare function.
    pub stencil_func: &'static str,
    /// The front face's stencil read mask.
    pub stencil_read_mask: u8,
    /// The front face's stencil write mask.
    pub stencil_write_mask: u8,
}

impl Default for DrawDepth {
    fn default() -> Self {
        Self {
            enabled: false,
            write: false,
            func: "none",
            attachment_bound: false,
            stencil_enabled: false,
            stencil_func: "none",
            stencil_read_mask: 0,
            stencil_write_mask: 0,
        }
    }
}

impl DrawDepth {
    /// One bounded log line for draw ordinal `ordinal` (counts and names only).
    pub fn line(&self, ordinal: usize) -> String {
        format!(
            "draw_trace_depth ordinal={} depth_enable={} depth_write={} depth_func={} \
             depth_attachment={}",
            ordinal,
            u8::from(self.enabled),
            u8::from(self.write),
            self.func,
            u8::from(self.attachment_bound)
        ) + &format!(
            " draw_trace_stencil stencil_enable={} stencil_func={} stencil_read_mask={} \
             stencil_write_mask={}",
            u8::from(self.stencil_enabled),
            self.stencil_func,
            self.stencil_read_mask,
            self.stencil_write_mask
        )
    }

    /// The decision as `draw_trace` JSON members (no surrounding braces).
    pub fn json_members(&self) -> String {
        format!(
            "\"depth_enable\": {}, \"depth_write\": {}, \"depth_func\": \"{}\", \
             \"depth_attachment\": {}, \"stencil_enable\": {}, \"stencil_func\": \"{}\", \
             \"stencil_read_mask\": {}, \"stencil_write_mask\": {}",
            self.enabled,
            self.write,
            self.func,
            self.attachment_bound,
            self.stencil_enabled,
            self.stencil_func,
            self.stencil_read_mask,
            self.stencil_write_mask
        )
    }
}

/// Depth decisions the tracer retains (one per traced draw).
pub const MAX_DEPTH_ROWS: usize = MAX_TRACED_WORK;

/// Bounded per-draw depth evidence published with `draw_trace`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrawDepthEvidence {
    /// Retained decisions, in encode order.
    pub rows: Vec<DrawDepth>,
    /// Decisions past [`MAX_DEPTH_ROWS`], counted but not retained.
    pub dropped: u64,
}

impl DrawDepthEvidence {
    /// The evidence as the `draw_trace` members (no surrounding braces).
    pub fn json_members(&self) -> String {
        let rows = self
            .rows
            .iter()
            .enumerate()
            .map(|(index, depth)| {
                format!("{{\"ordinal\": {}, {}}}", index + 1, depth.json_members())
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "\"depth_rows\": {}, \"depth_dropped\": {}, \"depths\": [{}]",
            self.rows.len(),
            self.dropped,
            rows
        )
    }

    /// The evidence as one JSON object.
    pub fn json_value(&self) -> String {
        format!("{{{}}}", self.json_members())
    }
}

#[derive(Default)]
struct DepthRows {
    rows: Vec<DrawDepth>,
    dropped: u64,
}

static DEPTH_ROWS: OnceLock<Mutex<DepthRows>> = OnceLock::new();

fn depth_rows() -> &'static Mutex<DepthRows> {
    DEPTH_ROWS.get_or_init(|| Mutex::new(DepthRows::default()))
}

/// Records one encoded draw's depth decision when the trace is armed.
///
/// Bounded at [`MAX_DEPTH_ROWS`]: past the cap the decision is counted in
/// [`DrawDepthEvidence::dropped`] and never retained. The log line is counts and
/// fixed names only.
pub fn note_draw_depth(depth: DrawDepth) {
    if !enabled() {
        return;
    }
    let ordinal = {
        let mut rows = depth_rows()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if rows.rows.len() >= MAX_DEPTH_ROWS {
            rows.dropped = rows.dropped.saturating_add(1);
            None
        } else {
            rows.rows.push(depth);
            Some(rows.rows.len())
        }
    };
    if let Some(ordinal) = ordinal {
        eprintln!("{}", depth.line(ordinal));
    }
}

/// The most recent retained depth decision, when the trace is armed.
pub fn last_draw_depth() -> Option<DrawDepth> {
    if !enabled() {
        return None;
    }
    depth_rows()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .rows
        .last()
        .copied()
}

/// Records one encoded draw's depth decision against its colour target.
///
/// The per-RT evidence row is created during prepare by
/// [`RtHistory::note_draw_target`]; a texture the history never retained is
/// ignored, so this can never create an unbounded row.
pub fn note_draw_target_depth(texture: usize, depth: DrawDepth) {
    if !enabled() || texture == 0 {
        return;
    }
    with_log(|log| {
        log.rts.note_depth(texture, depth);
    });
}

/// The bounded per-draw depth evidence; empty while the tracer is off.
pub fn draw_depth_evidence() -> DrawDepthEvidence {
    if !enabled() {
        return DrawDepthEvidence::default();
    }
    let rows = depth_rows()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    DrawDepthEvidence {
        rows: rows.rows.clone(),
        dropped: rows.dropped,
    }
}

/// Clears the bounded depth evidence. Test-only.
#[doc(hidden)]
pub fn reset_draw_depth() {
    let mut rows = depth_rows()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    *rows = DepthRows::default();
}

/// One traced draw or dispatch.
#[derive(Debug, Clone, Copy)]
pub struct DrawRecord {
    /// One-based index among traced work (1..=10).
    pub ordinal: usize,
    /// `draw`, `draw_indexed`, `draw_indirect`, `dispatch`, `dispatch_indirect`
    /// or `mesh_dispatch`.
    pub kind: &'static str,
    /// Selected pipeline id.
    pub pipeline_id: u64,
    /// Vertices, indices or threadgroups the call names.
    pub count: u32,
    /// Instances (draws only; `1` otherwise).
    pub instances: u32,
    /// Viewport rectangle `(x, y, width, height)` in pixels, when set.
    pub viewport: Option<[u32; 4]>,
    /// Scissor rectangle `(x, y, width, height)` in pixels, when set.
    pub scissor: Option<[u32; 4]>,
    /// Reflected argument-buffer parameters of the active pipeline.
    pub abi_parameters: u32,
    /// Bytes of the stage argument buffers the call binds (the declared layout
    /// size; see [`AbiBindingSummary`] for what was title-written).
    pub abi_bytes: u32,
    /// Parameters the title wrote for this draw.
    pub abi_bound_parameters: u32,
    /// Declared parameters this draw left at the zero default.
    pub abi_unbound_parameters: u32,
    /// Bytes the title-written arguments occupy.
    pub abi_bound_bytes: u32,
    /// `none|constants|view|table` (or a `+`-joined combination).
    pub abi_bound: &'static str,
    /// Bit mask of the stage layouts the pipeline carries (bit 0 vertex, bit 1
    /// fragment, bit 2 mesh, bit 3 object, bit 4 compute).
    pub stage_mask: u8,
    /// Declared fragment parameters.
    pub ps_abi_parameters: u32,
    /// Fragment parameters a title root write bound.
    pub ps_bound_parameters: u32,
    /// Bound fragment parameters of kind `Constant`.
    pub ps_bound_constants: u32,
    /// Bound fragment parameters of kind `CBV`/`SRV`/`UAV`.
    pub ps_bound_views: u32,
    /// Bound fragment parameters of kind `Table`/`Sampler`.
    pub ps_bound_tables: u32,
    /// Fragment table parameters that can carry a texture/sampler source.
    pub fragment_texture_sources_declared: u32,
    /// Those sources a wire table actually bound.
    pub fragment_texture_sources_bound: u32,
    /// Declared fragment sources this draw could not bind.
    pub fragment_texture_sources_dropped: u32,
    /// Fixed reason word of the drop, or `none`.
    pub fragment_source_drop_reason: &'static str,
    /// Wire tables this draw left inert.
    pub tables_dropped_inert: u32,
    /// Inert wire tables the fragment would have had to consume.
    pub ps_tables_dropped_inert: u32,
    /// Wire tables carrying a fragment texture/sampler source with no declared
    /// fragment parameter.
    pub fragment_source_unreachable: u32,
    /// Per-stage declared/encoded ABI shape, indexed by [`abi_stage_name`].
    pub stages: [StageAbiShape; ABI_STAGE_SLOTS],
    /// ADR-069: fragment texture bindings the draw bound (first
    /// [`MAX_TEXTURE_BINDINGS`]).
    pub texture_bindings: TextureBindingList,
    /// Attachment the pass renders into, when known.
    pub target: Option<TraceTarget>,
}

impl DrawRecord {
    /// One log line, counts and shapes only.
    pub fn line(&self) -> String {
        let mut out = format!(
            "draw_trace ordinal={} kind={} pipeline={} count={} instances={}",
            self.ordinal, self.kind, self.pipeline_id, self.count, self.instances
        );
        if let Some([x, y, w, h]) = self.viewport {
            out.push_str(&format!(" viewport={x},{y},{w},{h}"));
        } else {
            out.push_str(" viewport=none");
        }
        if let Some([x, y, w, h]) = self.scissor {
            out.push_str(&format!(" scissor={x},{y},{w},{h}"));
        } else {
            out.push_str(" scissor=none");
        }
        out.push_str(&format!(
            " abi_parameters={} abi_bytes={}",
            self.abi_parameters, self.abi_bytes
        ));
        out.push_str(&format!(
            " abi_bound_parameters={} abi_unbound_parameters={} abi_bound_bytes={} bound={}",
            self.abi_bound_parameters,
            self.abi_unbound_parameters,
            self.abi_bound_bytes,
            self.abi_bound
        ));
        // Per-stage ABI observability (gate G5/G11): what each active stage
        // declares, what the argument-buffer builder actually wrote, and the
        // parameter a bound root view filled. Counts and offsets only.
        out.push_str(&format!(
            " stage_mask={} ps_abi_parameters={} ps_bound_parameters={} \
             ps_bound_kinds=constants:{},view:{},table:{} \
             fragment_texture_sources_declared={} fragment_texture_sources_bound={} \
             fragment_texture_sources_dropped={} fragment_source_drop_reason={} \
             tables_dropped_inert={} ps_tables_dropped_inert={} \
             fragment_source_unreachable={}",
            self.stage_mask,
            self.ps_abi_parameters,
            self.ps_bound_parameters,
            self.ps_bound_constants,
            self.ps_bound_views,
            self.ps_bound_tables,
            self.fragment_texture_sources_declared,
            self.fragment_texture_sources_bound,
            self.fragment_texture_sources_dropped,
            self.fragment_source_drop_reason,
            self.tables_dropped_inert,
            self.ps_tables_dropped_inert,
            self.fragment_source_unreachable
        ));
        for (index, shape) in self.stages.iter().enumerate() {
            if !shape.present {
                continue;
            }
            let span = if shape.encoded_parameters == 0 {
                "none".to_string()
            } else {
                format!("{}..{}", shape.encoded_start, shape.encoded_end)
            };
            out.push_str(&format!(
                " abi_stage={} params=constants:{},view:{},table:{} wrote={} bytes={} span={}",
                abi_stage_name(index),
                shape.declared_constants,
                shape.declared_views,
                shape.declared_tables,
                shape.encoded_parameters,
                shape.encoded_bytes,
                span
            ));
            if shape.bound_root_view_size > 0 {
                out.push_str(&format!(
                    " bound_view={}:{}",
                    shape.bound_root_view_offset, shape.bound_root_view_size
                ));
            } else {
                out.push_str(" bound_view=none");
            }
        }
        match self.target {
            Some(target) => out.push_str(&format!(" rt={}", target_name(&target))),
            None => out.push_str(" rt=none"),
        }
        // ADR-069: the fragment textures this draw bound, counts and format/size
        // only. The raw handle is never printed.
        out.push_str(&format!(
            " textures_bound={} textures_dropped={}",
            self.texture_bindings.len,
            self.texture_bindings.dropped()
        ));
        for (index, binding) in self.texture_bindings.as_slice().iter().enumerate() {
            out.push_str(&format!(
                " texture[{}]={}x{}:{}:{}:pass_target={}",
                index + 1,
                binding.width,
                binding.height,
                binding.format,
                binding.stage,
                if binding.sampled_is_pass_target {
                    "yes"
                } else {
                    "no"
                }
            ));
        }
        out
    }
}

/// `offscreen|swapchain WIDTHxHEIGHT format`, the attachment shape both log
/// lines name.
fn target_name(target: &TraceTarget) -> String {
    format!(
        "{} {}x{} {}",
        if target.swapchain {
            "swapchain"
        } else {
            "offscreen"
        },
        target.width,
        target.height,
        target.format
    )
}

// ---------------------------------------------------------------------------
// Cycle 22: indexed-draw, dispatch and clear detail.
//
// `DrawRecord` (device.rs) already names *that* an indexed draw or a dispatch
// was encoded and how many instances it carried. Boot #41 could not tell which
// index range or threadgroup a call used, and it never saw a clear at all, so a
// black attachment stayed unattributable. This bounded detail is published from
// the guest-authoritative wire commands the host prepares: exact index count,
// first index, base vertex, first instance and element width for indexed draws;
// exact group counts and threadgroup size for dispatches; plane, full/rect and
// whether the clear is the pass-load action or an explicit continuation clear.
//
// The detail lines use their own `draw_trace_indexed`, `draw_trace_dispatch`
// and `draw_trace_clear` prefixes. `draw_trace` and `draw_trace_rt` stay
// reserved for the encoder trace and the bounded RT sample, so the boot digest
// keeps classifying them exactly as before. Nothing here is unbounded: each
// family retains at most [`MAX_TRACED_DETAILS`] rows per process and counts the
// rest as dropped, and every line carries counts, fixed words and clear values
// only - no handles, shader bytes, resource contents or title identifiers.
// ---------------------------------------------------------------------------

/// Detail rows retained per work family (indexed draw, dispatch, clear).
pub const MAX_TRACED_DETAILS: usize = MAX_TRACED_WORK;

/// Distinct pipeline ids the draw-encoding evidence retains.
///
/// The title draws through a handful of pipelines; 64 covers the observed
/// classes with room to spare. Ids past the cap are counted in
/// [`WorkTraceEvidence::draws_pipeline_not_retained`] instead of growing the
/// log, so the JSON stays bounded on a pathological submission.
pub const MAX_EVIDENCE_PIPELINES: usize = 64;

/// Fixed index-element-width word when no `SetIndexBuffer` preceded the draw.
pub const INDEX_FORMAT_NONE: &str = "none";

/// Fixed index-element-width word: 16-bit indices.
pub const INDEX_FORMAT_UINT16: &str = "u16";

/// Fixed index-element-width word: 32-bit indices.
pub const INDEX_FORMAT_UINT32: &str = "u32";

/// Indexed draws the "why is this uniform" probe describes at most.
///
/// Cycle 26: the probe has its own budget, completely independent of
/// [`MAX_TRACED_WORK`]/[`MAX_TRACED_DETAILS`]. Boot #47 measured 8,470 encoded
/// indexed draws and `indexed_probe: null` because the first ten draws of the
/// frame were non-indexed and exhausted the general row budget; the first
/// [`MAX_INDEXED_PROBE_DRAWS`] indexed draws of a process are now retained
/// however many non-indexed draws precede or follow them. Rows past the cap are
/// counted in [`IndexedProbeEvidence::omitted`].
pub const MAX_INDEXED_PROBE_DRAWS: usize = 16;

/// Bytes read from one bound vertex/index buffer at most.
///
/// The probe answers "is this range all zero" and nothing else: it derives a
/// nonzero count, never the bytes themselves, so no resource contents can reach
/// telemetry or a log.
pub const MAX_BUFFER_PROBE_BYTES: u64 = 256;

/// Hard cap on the serialised `indexed_probe` object.
///
/// Sixteen maximal rows no longer fit the previous 16 KiB bound, so the cap is
/// raised only as far as the doubled row count needs. It stays hard:
/// [`IndexedProbeEvidence::json_members`] trims rows past it and counts every
/// trimmed row in `omitted`, so a narrower cap is never silently lossy.
pub const MAX_INDEXED_PROBE_JSON_BYTES: usize = 32 * 1024;

/// Pipelines the per-pipeline census retains.
///
/// Boot #47 measured `descriptor_table_inert_acceptances = 10,009` without a
/// per-pipeline attribution; 32 distinct pipelines cover the observed classes
/// with room to spare. Pipelines past the cap are counted in
/// [`PipelineCensus::omitted`] instead of growing host memory.
pub const MAX_PIPELINE_CENSUS: usize = 32;

/// Pipelines whose post-draw RT sample the census ledger retains.
///
/// A fixed array of 32 slots, so one sampled pass never allocates on the encode
/// path; samples for a pipeline past the cap are counted and simply not
/// reported.
pub const MAX_PIPELINE_RT_SAMPLE_PIPELINES: usize = 32;

/// Hard cap on the serialised `pipeline_census` object.
pub const MAX_PIPELINE_CENSUS_JSON_BYTES: usize = 32 * 1024;

/// Hard cap on the `draw_probe` member the evidence object publishes.
///
/// [`crate::macos::draw_probe`] already caps itself to
/// [`crate::macos::draw_probe::MAX_PIPELINES`] rows with at most
/// [`crate::macos::draw_probe::MAX_VMVD_SLOTS`] layouts,
/// [`crate::macos::draw_probe::MAX_VMVD_FORMATS`] formats and
/// [`crate::macos::draw_probe::MAX_ARGBUF_SCAN_WORDS`] scanned words each, so a
/// full probe fits well inside this bound. Cycle 30's per-row argument-buffer
/// census and exact draw arguments took the maximal eight-row probe to 14,683
/// bytes (measured by `a_full_probe_stays_under_its_hard_cap`), so the cap moves
/// to 24 KiB: still a hard bound, still far below any object a boot writes, and
/// still enforced by [`draw_probe_member`], which trims whole rows rather than
/// bytes if a pathological format word ever breaks it.
pub const MAX_DRAW_PROBE_JSON_BYTES: usize = 24 * 1024;

/// Fixed `visibility_scope` word: the count belongs to one traced draw.
pub const VISIBILITY_SCOPE_DRAW: &str = "draw";

/// Fixed `visibility_scope` word: the count is the pipeline aggregate.
pub const VISIBILITY_SCOPE_PIPELINE: &str = "pipeline";

/// Fixed `visibility_scope` word: the producer recorded no visibility count, so
/// no number is published for this row.
pub const VISIBILITY_SCOPE_NONE: &str = "none";

/// `zero_source` word: probes ran and named no zero buffer, and an RT was
/// sampled.
pub const ZERO_SOURCE_NONE: &str = "none";

/// `zero_source` word: the probed vertex window is entirely zero.
pub const ZERO_SOURCE_ZERO_VERTICES: &str = "zero_vertices";

/// `zero_source` word: the probed index window is entirely zero.
pub const ZERO_SOURCE_ZERO_INDICES: &str = "zero_indices";

/// `zero_source` word: the process sampled no render target at all.
pub const ZERO_SOURCE_NO_RT: &str = "no_rt";

/// `zero_source` word: a bound buffer could not be resolved, so no source can
/// be named.
pub const ZERO_SOURCE_UNKNOWN: &str = "unknown";

/// One bounded byte-window probe of a bound buffer.
///
/// `probed_bytes` is the window the host actually read (<=
/// [`MAX_BUFFER_PROBE_BYTES`]); `nonzero_bytes` is how many of those bytes were
/// nonzero. The bytes themselves are never retained or published.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufferByteProbe {
    /// Bytes the probe read.
    pub probed_bytes: u32,
    /// Bytes in that window that were nonzero.
    pub nonzero_bytes: u32,
}

/// One vertex or index buffer binding as the indexed-draw probe publishes it.
///
/// The ids, offset, length and stride are the wire values the executor received;
/// they are not resource contents. `probe` is `None` when the allocation was not
/// in the session map or the range was not readable, which is a named "not
/// probed" value rather than an invented zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexedBufferDetail {
    /// Whether a buffer of this kind was bound before the draw.
    pub present: bool,
    /// Input slot (vertex buffers) or `0` (the index buffer).
    pub slot: u16,
    /// Wire allocation id; `0` when nothing was bound.
    pub allocation_id: u64,
    /// Wire allocation generation; `0` when nothing was bound.
    pub generation: u32,
    /// Byte offset of the first element the draw reads.
    pub offset: u64,
    /// Byte length visible to the shader.
    pub length: u64,
    /// Element stride in bytes.
    pub stride: u32,
    /// Bounded nonzero-byte probe of the range, when it could be read.
    pub probe: Option<BufferByteProbe>,
}

impl IndexedBufferDetail {
    /// Whether the probe read a non-empty window that contained no nonzero byte.
    pub fn bytes_are_zero(&self) -> bool {
        matches!(
            self.probe,
            Some(probe) if probe.probed_bytes > 0 && probe.nonzero_bytes == 0
        )
    }

    /// Whether the probe read a nonzero byte in its window.
    pub fn bytes_nonzero(&self) -> bool {
        matches!(self.probe, Some(probe) if probe.nonzero_bytes > 0)
    }

    /// Whether a nonzero-byte probe ran at all.
    pub fn was_probed(&self) -> bool {
        matches!(self.probe, Some(probe) if probe.probed_bytes > 0)
    }

    /// The binding as JSON members (no surrounding braces).
    pub fn json_members(&self) -> String {
        let probe = self.probe.unwrap_or_default();
        format!(
            "\"present\": {}, \"slot\": {}, \"allocation_id\": {}, \
             \"generation\": {}, \"offset\": {}, \"length\": {}, \
             \"stride\": {}, \"probe_available\": {}, \"probed_bytes\": {}, \
             \"nonzero_bytes\": {}, \"bytes_nonzero\": {}",
            self.present,
            self.slot,
            self.allocation_id,
            self.generation,
            self.offset,
            self.length,
            self.stride,
            self.was_probed(),
            probe.probed_bytes,
            probe.nonzero_bytes,
            self.bytes_nonzero()
        )
    }
}

/// Pass-level render-target evidence stamped beside the indexed-draw rows.
///
/// Width, height, format, nonzero bytes and distinct pixels describe the last
/// sampled attachment of the process, not an incremental value per draw: the
/// device tracer samples a pass after its draws execute, so a per-draw value
/// would be invented. `known` is `false` until a pass was sampled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexedRtEvidence {
    /// Whether a pass was sampled, so the fields below are real.
    pub known: bool,
    /// Attachment width in texels.
    pub width: u32,
    /// Attachment height in texels.
    pub height: u32,
    /// Attachment pixel format name.
    pub format: &'static str,
    /// Whether the sampled attachment is a registered swapchain surface.
    pub is_swapchain: bool,
    /// Non-zero bytes of the sampled attachment.
    pub nonzero_bytes: u64,
    /// Distinct RGBA texels of the sampled attachment.
    pub distinct_pixels_after_draws: u32,
}

impl IndexedRtEvidence {
    /// The evidence as JSON members (no surrounding braces).
    pub fn json_members(&self) -> String {
        if !self.known {
            return "\"rt_known\": false, \"rt_width\": null, \"rt_height\": null, \
                    \"rt_format\": null, \"rt_is_swapchain\": null, \
                    \"rt_nonzero_bytes\": null, \
                    \"distinct_pixels_after_draws\": null"
                .to_string();
        }
        format!(
            "\"rt_known\": true, \"rt_width\": {}, \"rt_height\": {}, \
             \"rt_format\": \"{}\", \"rt_is_swapchain\": {}, \
             \"rt_nonzero_bytes\": {}, \
             \"distinct_pixels_after_draws\": {}",
            self.width,
            self.height,
            self.format,
            self.is_swapchain,
            self.nonzero_bytes,
            self.distinct_pixels_after_draws
        )
    }
}

/// Fixed dispatch word: the call names a total thread count (`Dispatch1d`).
pub const DISPATCH_MODE_THREADS: &str = "threads";

/// Fixed dispatch word: the call names exact threadgroup counts (`Dispatch3d`).
pub const DISPATCH_MODE_GROUPS: &str = "groups";

/// Fixed clear kind: a colour attachment.
pub const CLEAR_KIND_COLOR: &str = "color";

/// Fixed clear kind: a depth/stencil attachment.
pub const CLEAR_KIND_DEPTH_STENCIL: &str = "depth-stencil";

/// Fixed clear plane: colour.
pub const CLEAR_PLANE_COLOR: &str = "color";

/// Fixed clear plane: depth.
pub const CLEAR_PLANE_DEPTH: &str = "depth";

/// Fixed clear plane: stencil.
pub const CLEAR_PLANE_STENCIL: &str = "stencil";

/// Fixed clear fold word: the clear is the pass's own load action.
pub const CLEAR_FOLD_PASS_LOAD: &str = "pass-load";

/// Fixed clear fold word: the clear is an explicit command folded into a
/// continuation render pass.
pub const CLEAR_FOLD_CONTINUATION: &str = "continuation";

/// Cycle 25: one indexed draw's root-argument ABI evidence.
///
/// The probe already answers "did the draw read zero geometry"; this answers
/// "what did the bound pipeline's root signature declare, and did the plan's
/// kind agree with the wire command kind that was bound last". `plan_kind` is
/// [`PLAN_KIND_NONE`] when the plan carries no entry for that slot, and
/// `plan_match` is [`PLAN_MATCH_NONE`] when there is nothing to compare. A
/// pipeline whose shape was never recorded publishes `declared: None`, never a
/// fabricated zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootArgumentEvidence {
    /// Declared shape of the bound pipeline, when registration recorded one.
    pub declared: Option<PipelineRootShape>,
    /// Plan kind at the last wire root command before the draw.
    pub plan_kind: &'static str,
    /// Argument kind the last wire root command consumes.
    pub root_command_kind: &'static str,
    /// Fixed plan/command kind decision.
    pub plan_match: &'static str,
}

impl Default for RootArgumentEvidence {
    fn default() -> Self {
        Self {
            declared: None,
            plan_kind: PLAN_KIND_NONE,
            root_command_kind: ROOT_COMMAND_NONE,
            plan_match: PLAN_MATCH_NONE,
        }
    }
}

/// One traced indexed draw's exact wire parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedDrawDetail {
    /// One-based ordinal among traced indexed draws.
    pub ordinal: u32,
    /// Indices the call names.
    pub index_count: u32,
    /// Instances the call names.
    pub instance_count: u32,
    /// First index element the call reads (the wire `start_index`).
    pub first_index: u32,
    /// Signed value added to every fetched index.
    pub base_vertex: i32,
    /// First instance the call names.
    pub first_instance: u32,
    /// Fixed element-width word (one of the `INDEX_FORMAT_*` constants).
    pub index_format: &'static str,
    /// Element width in bytes (`2`, `4`, or `0` when no buffer was bound).
    pub index_element_bytes: u32,
    /// Selected pipeline id; `0` when the submission named none.
    pub pipeline_id: u64,
    /// Index stride in bytes: the same value as `index_element_bytes`, published
    /// under the name the uniform-frame question uses.
    pub index_stride: u32,
    /// First bound vertex buffer of the draw.
    pub vertex_buffer: IndexedBufferDetail,
    /// Bound index buffer of the draw.
    pub index_buffer: IndexedBufferDetail,
    /// Cycle 26: viewport the draw encoded with, when one was set.
    pub viewport: Option<[f64; 4]>,
    /// Cycle 26: scissor rectangle the draw encoded with, when one was set.
    pub scissor: Option<[u32; 4]>,
    /// Cycle 26: clear colour of the pass's first colour attachment when that
    /// attachment clears at pass start; `None` for a load.
    pub clear_color: Option<[f64; 4]>,
    /// Cycle 26: whether the pass's first colour attachment is a registered
    /// present surface; `None` when no pass was open.
    pub rt_is_swapchain: Option<bool>,
    /// Wire descriptor tables bound under the pipeline before this draw.
    pub bound_tables: u32,
    /// Wire descriptor tables the bound pipeline's declared shape cannot
    /// address (`no-declared-table` class), counted before this draw.
    pub inert_tables: u32,
    /// Wire root-constants writes the bound pipeline's declared shape cannot
    /// fill, counted before this draw.
    pub inert_constants: u32,
    /// Cycle 25: root-argument ABI evidence of the bound pipeline and plan.
    pub root: RootArgumentEvidence,
}

/// One optional array member: `[a, b, c, d]` or `null`.
///
/// A non-finite value would make the object invalid JSON, so it is published as
/// `null` rather than a token no parser accepts.
fn optional_f64_array(values: Option<[f64; 4]>) -> String {
    values.map_or_else(
        || "null".to_string(),
        |[a, b, c, d]| {
            if [a, b, c, d].iter().all(|value| value.is_finite()) {
                format!("[{a}, {b}, {c}, {d}]")
            } else {
                "null".to_string()
            }
        },
    )
}

/// One optional integer array member: `[a, b, c, d]` or `null`.
fn optional_u32_array(values: Option<[u32; 4]>) -> String {
    values.map_or_else(
        || "null".to_string(),
        |[a, b, c, d]| format!("[{a}, {b}, {c}, {d}]"),
    )
}

impl IndexedDrawDetail {
    /// One bounded log line: counts and fixed words only.
    pub fn line(&self) -> String {
        let declared = self.root.declared.unwrap_or_default();
        let viewport = self.viewport.map_or_else(
            || "none".to_string(),
            |[x, y, width, height]| format!("{x},{y},{width},{height}"),
        );
        let scissor = self.scissor.map_or_else(
            || "none".to_string(),
            |[x, y, width, height]| format!("{x},{y},{width},{height}"),
        );
        format!(
            "draw_trace_indexed ordinal={} index_count={} instance_count={} \
             first_index={} base_vertex={} first_instance={} index_format={} \
             index_bytes={} pipeline={} vertex_bytes_nonzero={} \
             index_bytes_nonzero={} vertex_probed={} index_probed={} \
             viewport={} scissor={} bound_tables={} inert_tables={} \
             inert_constants={} \
             plan_kind={} root_command_kind={} plan_match={} \
             declared_root_known={} declared_constants={} declared_views={} \
             declared_tables={}",
            self.ordinal,
            self.index_count,
            self.instance_count,
            self.first_index,
            self.base_vertex,
            self.first_instance,
            self.index_format,
            self.index_element_bytes,
            self.pipeline_id,
            self.vertex_buffer.bytes_nonzero(),
            self.index_buffer.bytes_nonzero(),
            self.vertex_buffer.was_probed(),
            self.index_buffer.was_probed(),
            viewport,
            scissor,
            self.bound_tables,
            self.inert_tables,
            self.inert_constants,
            self.root.plan_kind,
            self.root.root_command_kind,
            self.root.plan_match,
            self.root.declared.is_some(),
            declared.declared_constants,
            declared.declared_views,
            declared.declared_tables
        )
    }

    /// The bounded `zero_source` word for this draw.
    ///
    /// A zero vertex or index window explains a uniform frame before the pass is
    /// sampled, so it wins. A process that sampled no RT names `no_rt`, and a
    /// bound buffer the host could not read names `unknown` instead of claiming
    /// a measurement it does not have.
    pub fn zero_source(&self, rt: &IndexedRtEvidence) -> &'static str {
        if self.vertex_buffer.bytes_are_zero() {
            return ZERO_SOURCE_ZERO_VERTICES;
        }
        if self.index_buffer.bytes_are_zero() {
            return ZERO_SOURCE_ZERO_INDICES;
        }
        if !rt.known {
            return ZERO_SOURCE_NO_RT;
        }
        let unresolved = (self.vertex_buffer.present && !self.vertex_buffer.was_probed())
            || (self.index_buffer.present && !self.index_buffer.was_probed());
        if unresolved {
            return ZERO_SOURCE_UNKNOWN;
        }
        ZERO_SOURCE_NONE
    }

    /// The detail as JSON members (no surrounding braces), without pass
    /// evidence. Kept for callers that only hold a row.
    pub fn json_members(&self) -> String {
        self.json_members_with_rt(&IndexedRtEvidence::default())
    }

    /// The detail as JSON members with the pass-level RT evidence stamped in.
    ///
    /// Cycle 26 adds the per-draw question the boot could not answer before:
    /// which viewport/scissor/pass the draw encoded with, what the RT sampled
    /// after it, and what the bound pipeline could and could not address
    /// (`bound_tables`/`inert_tables`/`inert_constants`). The existing member
    /// names (`pipeline`, `rt_nonzero_bytes`, `distinct_pixels_after_draws`, …)
    /// are unchanged; the new fields sit beside them.
    pub fn json_members_with_rt(&self, rt: &IndexedRtEvidence) -> String {
        let declared = self.root.declared.unwrap_or_default();
        let vb_nonzero = self.vertex_buffer.probe.map_or_else(
            || "null".to_string(),
            |probe| probe.nonzero_bytes.to_string(),
        );
        let ib_nonzero = self.index_buffer.probe.map_or_else(
            || "null".to_string(),
            |probe| probe.nonzero_bytes.to_string(),
        );
        let rt_nonzero_after_draw = if rt.known {
            rt.nonzero_bytes.to_string()
        } else {
            "null".to_string()
        };
        let distinct_after_draw = if rt.known {
            rt.distinct_pixels_after_draws.to_string()
        } else {
            "null".to_string()
        };
        let rt_is_swapchain = match self.rt_is_swapchain {
            // The wire attachment the guest named is authoritative when the scan
            // saw a pass; the sampled-pass target is the fallback.
            Some(explicit) => explicit.to_string(),
            None if rt.known => rt.is_swapchain.to_string(),
            None => "null".to_string(),
        };
        format!(
            "\"ordinal\": {}, \"index_count\": {}, \"instance_count\": {}, \
             \"first_index\": {}, \"base_vertex\": {}, \"first_instance\": {}, \
             \"index_format\": \"{}\", \"index_bytes\": {}, \"index_stride\": {}, \
             \"pipeline\": {}, \"pipeline_id\": {}, \
             \"vertex_bytes_nonzero\": {}, \"index_bytes_nonzero\": {}, \
             \"vb_nonzero_bytes\": {}, \"ib_nonzero_bytes\": {}, \
             \"viewport\": {}, \"scissor\": {}, \"clear_color\": {}, \
             \"rt_width\": {}, \"rt_height\": {}, \"rt_format\": {}, \
             \"rt_is_swapchain\": {}, \
             \"rt_nonzero_bytes_after_draw\": {}, \
             \"distinct_pixels_after_draw\": {}, \"rt_readback_available\": {}, \
             \"bound_tables\": {}, \"inert_tables\": {}, \"inert_constants\": {}, \
             \"vertex_buffer\": {{{}}}, \"index_buffer\": {{{}}}, \
             {}, \"zero_source\": \"{}\", \
             \"declared_root_known\": {}, \"declared_constants\": {}, \
             \"declared_views\": {}, \"declared_tables\": {}, \
             \"plan_kind\": \"{}\", \"root_command_kind\": \"{}\", \
             \"plan_match\": \"{}\", {}",
            self.ordinal,
            self.index_count,
            self.instance_count,
            self.first_index,
            self.base_vertex,
            self.first_instance,
            self.index_format,
            self.index_element_bytes,
            self.index_stride,
            self.pipeline_id,
            self.pipeline_id,
            self.vertex_buffer.bytes_nonzero(),
            self.index_buffer.bytes_nonzero(),
            vb_nonzero,
            ib_nonzero,
            optional_f64_array(self.viewport),
            optional_u32_array(self.scissor),
            optional_f64_array(self.clear_color),
            if rt.known {
                rt.width.to_string()
            } else {
                "null".to_string()
            },
            if rt.known {
                rt.height.to_string()
            } else {
                "null".to_string()
            },
            if rt.known {
                format!("\"{}\"", rt.format)
            } else {
                "null".to_string()
            },
            rt_is_swapchain,
            rt_nonzero_after_draw,
            distinct_after_draw,
            rt.known,
            self.bound_tables,
            self.inert_tables,
            self.inert_constants,
            self.vertex_buffer.json_members(),
            self.index_buffer.json_members(),
            rt.json_members(),
            self.zero_source(rt),
            self.root.declared.is_some(),
            declared.declared_constants,
            declared.declared_views,
            declared.declared_tables,
            self.root.plan_kind,
            self.root.root_command_kind,
            self.root.plan_match,
            indexed_draw_visibility_members(self.pipeline_id)
        )
    }
}

/// JSON has no NaN or infinity; publish an absent value instead of breaking the
/// object. Mirrors [`crate::macos::draw_probe`]'s own number formatting so a
/// census row carries exactly the bytes the probe member carries.
fn probe_num(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "null".to_string()
    }
}

/// One probe row's JSON members, in the same order and with the same number
/// formatting as [`crate::macos::draw_probe::json_fields`].
///
/// The contract module keeps its per-row serialiser private, so the publisher
/// mirrors it here. A unit test pins byte equality against the contract's own
/// output, so the two can never drift silently: the numbers a boot reads in a
/// census row are the numbers it reads in the top-level probe.
fn probe_row_members(probe: &PipelineProbe) -> String {
    let mut out = format!(
        "\"visibility_samples_passed\":{},\"visibility_draws\":{},\"visibility_samples_max\":{}",
        probe.visibility_samples_passed, probe.visibility_draws, probe.visibility_samples_max
    );
    if let Some(vmvd) = &probe.vmvd {
        let slots: Vec<String> = vmvd
            .slots
            .iter()
            .take(crate::macos::draw_probe::MAX_VMVD_SLOTS)
            .map(|slot| {
                format!(
                    "{{\"buffer\":{},\"stride\":{},\"step\":\"{}\",\"attributes\":{}}}",
                    slot.buffer_index,
                    slot.stride,
                    slot.step.word(),
                    slot.attributes
                )
            })
            .collect();
        let formats: Vec<String> = vmvd
            .formats
            .iter()
            .take(crate::macos::draw_probe::MAX_VMVD_FORMATS)
            .map(|format| format!("\"{format}\""))
            .collect();
        out.push_str(&format!(
            ",\"vmvd\":{{\"attributes\":{},\"slots\":[{}],\"formats\":[{}]}}",
            vmvd.attributes,
            slots.join(","),
            formats.join(",")
        ));
    }
    if let Some(bounds) = probe.vertex_bounds {
        out.push_str(&format!(
            ",\"vertex_bounds\":{{\"min\":[{},{},{}],\"max\":[{},{},{}],\"vertices\":{}}}",
            probe_num(bounds.min[0]),
            probe_num(bounds.min[1]),
            probe_num(bounds.min[2]),
            probe_num(bounds.max[0]),
            probe_num(bounds.max[1]),
            probe_num(bounds.max[2]),
            bounds.vertices
        ));
    }
    if let (Some(min), Some(max)) = (probe.index_min, probe.index_max) {
        out.push_str(&format!(",\"index_range\":[{min},{max}]"));
    }
    if let (Some(bound), Some(nonzero)) = (probe.bound_roots, probe.nonzero_roots) {
        out.push_str(&format!(
            ",\"root_views\":{{\"bound\":{bound},\"nonzero\":{nonzero}}}"
        ));
    }
    if let Some(state) = probe.state {
        out.push_str(&format!(
            ",\"state\":{{\"blend_enabled\":{},\"color_write_mask\":{},\
             \"cull_mode\":\"{}\",\"winding\":\"{}\",\
             \"viewport_depth\":[{},{}]}}",
            state.blend_enabled,
            state.color_write_mask,
            state.cull_mode.word(),
            state.winding.word(),
            probe_num(state.viewport_depth_min),
            probe_num(state.viewport_depth_max)
        ));
    }
    out
}

/// The opening bytes of [`crate::macos::draw_probe::json_fields`].
///
/// The fallback in [`bounded_draw_probe`] recognises only this prefix; it never
/// names a per-row field, so a producer field added later is retained inside
/// every row the truncation keeps.
const DRAW_PROBE_PREFIX: &str = "\"draw_probe\":{\"pipelines\":[";

/// The bounded `"draw_probe": { ... }` telemetry member.
///
/// [`crate::macos::draw_probe::json_fields`] is the single source: the producer
/// notes hardware visibility counts and, from Cycle 28, the vertex-input
/// contract there, and no second registry exists. The member is embedded
/// **verbatim** while it fits [`MAX_DRAW_PROBE_JSON_BYTES`], so a field the
/// producer adds later reaches the boot telemetry without an edit here.
///
/// The probe's own row, layout, format and extent caps make the verbatim path
/// the normal one. If a pathological row ever pushed the member past the cap,
/// [`bounded_draw_probe`] keeps the longest prefix of *complete* producer rows,
/// drops whole rows (never bytes inside one), and marks the object
/// `"bounded": true` with the number of dropped rows in `"omitted"`. The result
/// is always one valid JSON object under the cap.
pub fn draw_probe_member() -> String {
    let member = crate::macos::draw_probe::json_fields();
    if member.len() <= MAX_DRAW_PROBE_JSON_BYTES {
        return member;
    }
    bounded_draw_probe(&member)
}

/// Trims [`crate::macos::draw_probe::json_fields`] at a pipeline-row boundary.
///
/// Only whole `{...}` rows are kept, and the array is closed before the fixed
/// `"bounded": true, "omitted": N` marker, so the shortened member is still a
/// valid JSON object and never a fragment. If the producer's top-level shape is
/// not the expected `"draw_probe": {"pipelines": [...]}` prefix, the contract's
/// empty object plus the marker is published instead of guessing.
fn bounded_draw_probe(member: &str) -> String {
    let Some(rest) = member.strip_prefix(DRAW_PROBE_PREFIX) else {
        return format!("{DRAW_PROBE_PREFIX}],\"bounded\":true}}");
    };
    let rows = complete_probe_rows(rest);
    let total = rows.len();
    for keep in (0..=total).rev() {
        let body = rows[..keep].join(",");
        let bounded = format!(
            "{DRAW_PROBE_PREFIX}{body}],\"bounded\":true,\"omitted\":{}}}",
            total - keep
        );
        if bounded.len() <= MAX_DRAW_PROBE_JSON_BYTES {
            return bounded;
        }
    }
    // `keep = 0` is the bare prefix plus the marker and always fits.
    format!("{DRAW_PROBE_PREFIX}],\"bounded\":true,\"omitted\":{total}}}")
}

/// Every complete top-level row of a `"pipelines": [ ... ]` body.
///
/// Rows are JSON objects; nested objects and arrays keep the depth above zero,
/// and a quoted `}` or `,` (a format word, a fixed word) is ignored. Bytes after
/// the closing `]`, or a row cut short by a malformed producer string, are not
/// returned, so a caller can only keep whole rows.
fn complete_probe_rows(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut rows = Vec::new();
    let mut index = 0usize;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut row_start = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b'{' => {
                    if depth == 0 {
                        row_start = Some(index);
                    }
                    depth += 1;
                }
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        if let Some(start) = row_start.take() {
                            rows.push(&body[start..=index]);
                        }
                    }
                }
                b']' if depth == 0 => break,
                _ => {}
            }
        }
        index += 1;
    }
    rows
}

/// The bounded visibility members one traced `DrawIndexed` row publishes.
///
/// The shared contract records visibility samples per pipeline
/// ([`crate::macos::draw_probe::note_visibility`] sums them), so a traced row
/// cannot claim a single draw's count. When a pipeline row exists the row
/// publishes `visibility_samples_passed_pipeline_total` and says
/// `visibility_scope: "pipeline"`; otherwise it publishes `null` with
/// `visibility_scope: "none"` rather than inventing a zero.
fn indexed_draw_visibility_members(pipeline_id: u64) -> String {
    match crate::macos::draw_probe::pipeline(pipeline_id) {
        Some(probe) => format!(
            "\"visibility_samples_passed_pipeline_total\": {}, \
             \"visibility_scope\": \"{VISIBILITY_SCOPE_PIPELINE}\"",
            probe.visibility_samples_passed
        ),
        None => format!(
            "\"visibility_samples_passed\": null, \
             \"visibility_scope\": \"{VISIBILITY_SCOPE_NONE}\""
        ),
    }
}

/// One traced dispatch's exact wire grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchDetail {
    /// One-based ordinal among traced dispatches.
    pub ordinal: u32,
    /// [`DISPATCH_MODE_THREADS`] or [`DISPATCH_MODE_GROUPS`].
    pub mode: &'static str,
    /// Threadgroups per axis (all zero for `mode = threads`).
    pub group_counts: [u32; 3],
    /// Threads per threadgroup, per axis.
    pub threads_per_group: [u32; 3],
    /// Total threads the call covers (`0` when the product overflows).
    pub total_threads: u64,
}

impl DispatchDetail {
    /// One bounded log line: counts and fixed words only.
    pub fn line(&self) -> String {
        format!(
            "draw_trace_dispatch ordinal={} mode={} groups={},{},{} \
             threadgroup={},{},{} threads={}",
            self.ordinal,
            self.mode,
            self.group_counts[0],
            self.group_counts[1],
            self.group_counts[2],
            self.threads_per_group[0],
            self.threads_per_group[1],
            self.threads_per_group[2],
            self.total_threads
        )
    }

    /// The detail as JSON members (no surrounding braces).
    pub fn json_members(&self) -> String {
        format!(
            "\"ordinal\": {}, \"mode\": \"{}\", \"groups\": [{}, {}, {}], \
             \"threadgroup\": [{}, {}, {}], \"threads\": {}",
            self.ordinal,
            self.mode,
            self.group_counts[0],
            self.group_counts[1],
            self.group_counts[2],
            self.threads_per_group[0],
            self.threads_per_group[1],
            self.threads_per_group[2],
            self.total_threads
        )
    }
}

/// One traced clear, whether it is a pass-load action or a folded command.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClearDetail {
    /// One-based ordinal among traced clears.
    pub ordinal: u32,
    /// [`CLEAR_KIND_COLOR`] or [`CLEAR_KIND_DEPTH_STENCIL`].
    pub kind: &'static str,
    /// Colour attachment slot; `u16::MAX` for a depth/stencil clear.
    pub slot: u16,
    /// [`CLEAR_PLANE_COLOR`], [`CLEAR_PLANE_DEPTH`] or
    /// [`CLEAR_PLANE_STENCIL`].
    pub plane: &'static str,
    /// Whether the clear covers the whole attachment.
    pub full: bool,
    /// The wire rectangle when the clear was partial.
    pub rect: Option<[u32; 4]>,
    /// [`CLEAR_FOLD_PASS_LOAD`] or [`CLEAR_FOLD_CONTINUATION`].
    pub folded: &'static str,
    /// Whether this clear is adjacent to the previous clear group and therefore
    /// merges into the same continuation sub-pass.
    pub merged_with_previous: bool,
    /// Depth value when the depth plane is cleared.
    pub depth: Option<f32>,
    /// Stencil value when the stencil plane is cleared.
    pub stencil: Option<u32>,
    /// Colour value for a colour clear, zero otherwise.
    pub color: [f32; 4],
}

impl ClearDetail {
    /// One bounded log line: counts, fixed words and the clear value only.
    pub fn line(&self) -> String {
        let slot = if self.slot == u16::MAX {
            "none".to_string()
        } else {
            self.slot.to_string()
        };
        let rect = self.rect.map_or_else(
            || "none".to_string(),
            |[x, y, width, height]| format!("{x},{y},{width},{height}"),
        );
        let depth = self
            .depth
            .map_or_else(|| "none".to_string(), |value| value.to_string());
        let stencil = self
            .stencil
            .map_or_else(|| "none".to_string(), |value| value.to_string());
        format!(
            "draw_trace_clear ordinal={} kind={} slot={} plane={} full={} \
             rect={} folded={} merged={} color={},{},{},{} depth={} stencil={}",
            self.ordinal,
            self.kind,
            slot,
            self.plane,
            u8::from(self.full),
            rect,
            self.folded,
            u8::from(self.merged_with_previous),
            self.color[0],
            self.color[1],
            self.color[2],
            self.color[3],
            depth,
            stencil
        )
    }

    /// The detail as JSON members (no surrounding braces).
    pub fn json_members(&self) -> String {
        let rect = self.rect.map_or_else(
            || "null".to_string(),
            |[x, y, width, height]| format!("[{x}, {y}, {width}, {height}]"),
        );
        let depth = self
            .depth
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        let stencil = self
            .stencil
            .map_or_else(|| "null".to_string(), |value| value.to_string());
        format!(
            "\"ordinal\": {}, \"kind\": \"{}\", \"slot\": {}, \"plane\": \"{}\", \
             \"full\": {}, \"rect\": {}, \"folded\": \"{}\", \
             \"merged_with_previous\": {}, \"color\": [{}, {}, {}, {}], \
             \"depth\": {}, \"stencil\": {}",
            self.ordinal,
            self.kind,
            if self.slot == u16::MAX {
                "null".to_string()
            } else {
                self.slot.to_string()
            },
            self.plane,
            self.full,
            rect,
            self.folded,
            self.merged_with_previous,
            self.color[0],
            self.color[1],
            self.color[2],
            self.color[3],
            depth,
            stencil
        )
    }
}

/// One draft detail produced while scanning a submission, before an ordinal is
/// assigned under the log lock.
#[derive(Debug, Clone, Copy, PartialEq)]
enum WorkDraft {
    Indexed(IndexedDrawDetail),
    Dispatch(DispatchDetail),
    Clear(ClearDetail),
}

/// The binding and pass state one scan carries from command to command.
///
/// Cycle 26: the indexed probe publishes the viewport, scissor, pass clear
/// colour and swapchain shape the draw actually encoded with, so the scan tracks
/// them beside the pipeline and geometry bindings. The `*_seen` counters answer
/// the per-draw "what could this pipeline address" question from the registered
/// declared shape; they restart when the pipeline changes because a wire table
/// or constants write is only inert relative to the pipeline bound at that
/// moment.
#[derive(Debug, Clone, Copy, Default)]
struct DrawBindings {
    pipeline_id: u64,
    index_format: Option<(&'static str, u32)>,
    index_binding: Option<IndexBufferBinding>,
    vertex_binding: Option<(u16, VertexBuffer)>,
    viewport: Option<[f64; 4]>,
    scissor: Option<[u32; 4]>,
    clear_color: Option<[f64; 4]>,
    rt_is_swapchain: Option<bool>,
    declared_tables: Option<u16>,
    declared_constants: Option<u16>,
    tables_seen: u32,
    inert_tables_seen: u32,
    inert_constants_seen: u32,
}

impl DrawBindings {
    /// Rebinds every per-pipeline counter when the selected pipeline changes.
    fn select_pipeline(&mut self, pipeline_id: u64, shape: Option<PipelineRootShape>) {
        if self.pipeline_id == pipeline_id {
            return;
        }
        self.pipeline_id = pipeline_id;
        self.declared_tables = shape.map(|shape| shape.declared_tables);
        self.declared_constants = shape.map(|shape| shape.declared_constants);
        self.tables_seen = 0;
        self.inert_tables_seen = 0;
        self.inert_constants_seen = 0;
    }
}

/// The bounded indexed-draw "why is this uniform" probe.
///
/// It pairs the last sampled render-target evidence with the first
/// [`MAX_INDEXED_PROBE_DRAWS`] indexed draws and their buffer bindings, so one
/// object answers: did the draw run, what range did it read, and was the source
/// geometry or index data zero.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexedProbeEvidence {
    /// Pass-level RT evidence; `known: false` until a pass was sampled.
    pub rt: IndexedRtEvidence,
    /// Retained rows, at most [`MAX_INDEXED_PROBE_DRAWS`].
    pub draws: Vec<IndexedDrawDetail>,
    /// Indexed draws past the probe cap that were counted but not retained.
    ///
    /// The count is exact for the process (the probe budget is independent of
    /// [`MAX_TRACED_DETAILS`]); it also includes rows trimmed to hold
    /// [`MAX_INDEXED_PROBE_JSON_BYTES`], so the bounded object is never silently
    /// lossy.
    pub omitted: u64,
}

impl IndexedProbeEvidence {
    /// The evidence as JSON members (no surrounding braces).
    ///
    /// Rows are dropped from the end if the object would exceed
    /// [`MAX_INDEXED_PROBE_JSON_BYTES`]; every dropped row is added to
    /// `omitted`, so the cap holds even if a caller builds an oversized vector
    /// and a narrower cap is never a silent loss. In practice
    /// [`MAX_INDEXED_PROBE_DRAWS`] already keeps the bound.
    pub fn json_members(&self) -> String {
        let rt = self.rt.json_members();
        let mut omitted = self.omitted;
        let mut rows = self
            .draws
            .iter()
            .take(MAX_INDEXED_PROBE_DRAWS)
            .map(|detail| format!("{{{}}}", detail.json_members_with_rt(&self.rt)))
            .collect::<Vec<_>>();
        omitted = omitted.saturating_add(self.draws.len().saturating_sub(rows.len()) as u64);
        loop {
            let draws = rows.join(", ");
            let json = format!("{rt}, \"omitted\": {omitted}, \"draws\": [{draws}]");
            if json.len() <= MAX_INDEXED_PROBE_JSON_BYTES || rows.is_empty() {
                return json;
            }
            rows.pop();
            omitted = omitted.saturating_add(1);
        }
    }

    /// The evidence as one JSON object.
    pub fn json_value(&self) -> String {
        format!("{{{}}}", self.json_members())
    }
}

/// The bounded indexed/dispatch/clear detail as one telemetry value.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WorkTraceEvidence {
    /// Indexed-draw rows described (`<= MAX_TRACED_DETAILS`).
    pub indexed_traced: u64,
    /// Indexed draws past the cap, counted but not retained.
    pub indexed_dropped: u64,
    /// Dispatch rows described (`<= MAX_TRACED_DETAILS`).
    pub dispatches_traced: u64,
    /// Dispatches past the cap, counted but not retained.
    pub dispatches_dropped: u64,
    /// Clear rows described (`<= MAX_TRACED_DETAILS`).
    pub clears_traced: u64,
    /// Clears past the cap, counted but not retained.
    pub clears_dropped: u64,
    /// Indexed draws a refused submission carried, counted even when the rows
    /// were already retained (or dropped) by [`note_submission_work`].
    pub refused_indexed: u64,
    /// Traced clears whose fold word is [`CLEAR_FOLD_PASS_LOAD`].
    pub clears_pass_load: u64,
    /// Traced clears whose fold word is [`CLEAR_FOLD_CONTINUATION`].
    pub clears_folded: u64,
    /// Non-indexed draw commands the guest prepared (`Draw`/`DrawInstanced`).
    pub draws_prepared: u64,
    /// Indexed draw commands the guest prepared (`DrawIndexed*`).
    pub draw_indexed_prepared: u64,
    /// Non-indexed draws that reached the executor: prepared minus refused.
    pub draws_encoded: u64,
    /// Indexed draws that reached the executor: prepared minus refused, so a
    /// refused submission is never folded into `draw_indexed_encoded`.
    pub draw_indexed_encoded: u64,
    /// Every draw command a refused submission carried.
    pub refused_draws: u64,
    /// Draw commands that named no selected pipeline in their submission.
    pub draws_without_pipeline: u64,
    /// Distinct pipeline ids with at least one prepared, not-refused draw.
    ///
    /// Bounded by [`MAX_EVIDENCE_PIPELINES`]; see
    /// [`Self::draws_pipeline_not_retained`] for the overflow count.
    pub unique_pipelines_drawn: u64,
    /// Draws whose pipeline id did not fit [`MAX_EVIDENCE_PIPELINES`].
    pub draws_pipeline_not_retained: u64,
    /// `rt_nonzero_bytes`: non-zero bytes of the last sampled offscreen
    /// attachment (zero while the device tracer is off).
    pub rt_nonzero_bytes: u64,
    /// `distinct_pixels_after_draws`: distinct RGBA texels of that sample.
    pub distinct_pixels_after_draws: u32,
    /// `sampled_textures_zero`: sampled fragment textures classified all-zero.
    pub sampled_textures_zero: u64,
    /// Retained indexed draws in wire order.
    pub indexed_draws: Vec<IndexedDrawDetail>,
    /// Bounded "why is this uniform" probe: pass RT evidence plus the first
    /// [`MAX_INDEXED_PROBE_DRAWS`] indexed draws with their buffer bindings.
    pub indexed_probe: IndexedProbeEvidence,
    /// Retained dispatches in wire order.
    pub dispatches: Vec<DispatchDetail>,
    /// Retained clears in wire order.
    pub clears: Vec<ClearDetail>,
}

impl WorkTraceEvidence {
    /// Whether the tracer described no indexed draw, dispatch or clear.
    pub fn is_empty(&self) -> bool {
        self.indexed_draws.is_empty() && self.dispatches.is_empty() && self.clears.is_empty()
    }

    /// The evidence as JSON members (no surrounding braces).
    ///
    /// Counts come first so a reader that truncates the arrays still sees how
    /// much was described and how much was dropped. The six indexed-draw
    /// readiness counters (`draws_encoded`, `draw_indexed_encoded`,
    /// `unique_pipelines_drawn`, `rt_nonzero_bytes`,
    /// `distinct_pixels_after_draws`, `sampled_textures_zero`) are always
    /// present, including on a pass with zero draws. Cycle 24 appends
    /// `indexed_probe`: the bounded pass RT evidence plus the first
    /// [`MAX_INDEXED_PROBE_DRAWS`] indexed draws with their buffer bindings and
    /// a `zero_source` word. Cycle 27 appends `draw_probe`: the shared numeric
    /// hardware-visibility contract
    /// ([`crate::macos::draw_probe::json_fields`]) as one bounded member, so a
    /// boot can separate "no fragment was rasterized" from "fragments were
    /// rasterized and wrote zero" without another code change. The member is
    /// present even when the probe is empty (`{"pipelines":[]}`).
    pub fn json_members(&self) -> String {
        let indexed = self
            .indexed_draws
            .iter()
            .map(|detail| {
                format!(
                    "{{{}}}",
                    detail.json_members_with_rt(&self.indexed_probe.rt)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let dispatches = self
            .dispatches
            .iter()
            .map(|detail| format!("{{{}}}", detail.json_members()))
            .collect::<Vec<_>>()
            .join(", ");
        let clears = self
            .clears
            .iter()
            .map(|detail| format!("{{{}}}", detail.json_members()))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "\"indexed_traced\": {}, \"indexed_dropped\": {}, \
             \"dispatches_traced\": {}, \"dispatches_dropped\": {}, \
             \"clears_traced\": {}, \"clears_dropped\": {}, \
             \"refused_indexed\": {}, \"clears_pass_load\": {}, \
             \"clears_folded\": {}, \"clear_ops_encoded\": {}, \
             \"clear_ops_folded\": {}, \
             \"draws_prepared\": {}, \"draw_indexed_prepared\": {}, \
             \"draws_encoded\": {}, \"draw_indexed_encoded\": {}, \
             \"refused_draws\": {}, \"draws_without_pipeline\": {}, \
             \"unique_pipelines_drawn\": {}, \
             \"draws_pipeline_not_retained\": {}, \
             \"rt_nonzero_bytes\": {}, \"distinct_pixels_after_draws\": {}, \
             \"sampled_textures_zero\": {}, \
             \"indexed_draws\": [{}], \"dispatches\": [{}], \"clears\": [{}], \
             \"indexed_probe\": {{{}}}, {}",
            self.indexed_traced,
            self.indexed_dropped,
            self.dispatches_traced,
            self.dispatches_dropped,
            self.clears_traced,
            self.clears_dropped,
            self.refused_indexed,
            self.clears_pass_load,
            self.clears_folded,
            self.clears_traced,
            self.clears_folded,
            self.draws_prepared,
            self.draw_indexed_prepared,
            self.draws_encoded,
            self.draw_indexed_encoded,
            self.refused_draws,
            self.draws_without_pipeline,
            self.unique_pipelines_drawn,
            self.draws_pipeline_not_retained,
            self.rt_nonzero_bytes,
            self.distinct_pixels_after_draws,
            self.sampled_textures_zero,
            indexed,
            dispatches,
            clears,
            self.indexed_probe.json_members(),
            draw_probe_member()
        )
    }

    /// The evidence as one JSON object.
    pub fn json_value(&self) -> String {
        format!("{{{}}}", self.json_members())
    }
}

/// Pipelines whose stage-in verdict the census publishes.
///
/// It is [`MAX_PIPELINE_CENSUS`]: a stage-in row is only ever published for a
/// pipeline the census already retained, so the two bounds agree and a row can
/// never describe a pipeline that is absent from the object.
pub const MAX_STAGE_IN_PIPELINES: usize = MAX_PIPELINE_CENSUS;

/// Hard cap on the serialised `stage_in` member.
///
/// [`MAX_STAGE_IN_PIPELINES`] rows of four short integers fit well inside it;
/// [`PipelineCensus::stage_in_json`] trims at a row boundary and counts every
/// trimmed row in `omitted` anyway, so the member is always one valid object
/// under the cap.
pub const MAX_STAGE_IN_JSON_BYTES: usize = 8 * 1024;

/// One pipeline's stage-in verdict as telemetry publishes it.
///
/// Counts and a fixed word only: no semantic name, format name, path or shader
/// byte reaches the object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageInRow {
    /// Host pipeline handle the verdict belongs to.
    pub pipeline_id: u64,
    /// The fixed verdict word
    /// ([`crate::macos::vertex_layout::StageInVerdict::word`]).
    pub verdict: &'static str,
    /// Attributes the guest's layout installs.
    pub attributes: u32,
    /// Non-system elements the program's signature declares.
    pub signature_attributes: u32,
}

impl StageInRow {
    fn json_value(&self) -> String {
        format!(
            "{{\"pipeline_id\": {}, \"verdict\": \"{}\", \"attributes\": {}, \
             \"signature_attributes\": {}}}",
            self.pipeline_id, self.verdict, self.attributes, self.signature_attributes
        )
    }
}

/// The bounded per-pipeline stage-in ledger.
#[derive(Default)]
struct StageInLog {
    rows: Vec<StageInRow>,
    /// Verdicts for pipelines past [`MAX_STAGE_IN_PIPELINES`], counted not
    /// retained.
    omitted: u64,
}

static STAGE_IN_LOG: OnceLock<Mutex<StageInLog>> = OnceLock::new();

fn stage_in_log() -> &'static Mutex<StageInLog> {
    STAGE_IN_LOG.get_or_init(|| Mutex::new(StageInLog::default()))
}

/// Records one graphics pipeline's stage-in verdict, replacing an earlier one.
///
/// Always on and bounded to [`MAX_STAGE_IN_PIPELINES`] rows; it never allocates
/// on a draw path (registration only) and never changes a registration
/// decision.
pub fn note_stage_in(
    pipeline_id: u64,
    verdict: crate::macos::vertex_layout::StageInVerdict,
    attributes: u32,
    signature_attributes: u32,
) {
    if pipeline_id == 0 {
        return;
    }
    let row = StageInRow {
        pipeline_id,
        verdict: verdict.word(),
        attributes,
        signature_attributes,
    };
    let mut log = stage_in_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(existing) = log
        .rows
        .iter_mut()
        .find(|existing| existing.pipeline_id == pipeline_id)
    {
        *existing = row;
        return;
    }
    if log.rows.len() >= MAX_STAGE_IN_PIPELINES {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(row);
}

/// One snapshot of the stage-in ledger and its omission count.
fn stage_in_snapshot() -> (Vec<StageInRow>, u64) {
    let log = stage_in_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    (log.rows.clone(), log.omitted)
}

/// Clears the stage-in ledger. Test-only seam, also used by [`reset`].
#[doc(hidden)]
pub fn reset_stage_in() {
    let mut log = stage_in_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = StageInLog::default();
}

/// Pipelines whose clip-position provenance the census publishes.
///
/// Bounded independently of [`MAX_STAGE_IN_PIPELINES`]: four short words per
/// row, so sixteen rows keep the member far under its cap while a boot still
/// reads the position of every pipeline that drew.
pub const MAX_POSITION_SOURCES: usize = 16;

/// Hard cap on the serialised `position_sources` member.
///
/// [`MAX_POSITION_SOURCES`] rows of one id and four short words fit well
/// inside it; [`PipelineCensus::position_sources_json`] trims at a row
/// boundary and counts every trimmed row in `omitted`, so the member is
/// always one valid object under the cap.
pub const MAX_POSITION_SOURCES_JSON_BYTES: usize = 8 * 1024;

/// The fixed word for a channel the program supplies
/// ([`victory_shader::emit::PositionSource::Program`]).
pub const POSITION_SOURCE_PROGRAM: &str = "program";

/// The fixed word for a channel D3D's input assembler fills.
///
/// Kept as the legacy word [`note_position_sources`] publishes for a fill whose
/// zero/one distinction the caller did not carry; [`POSITION_SOURCE_DEFAULT_ZERO`]
/// and [`POSITION_SOURCE_DEFAULT_ONE`] are the exact words the `VMPP` row uses.
pub const POSITION_SOURCE_DEFAULT: &str = "default";

/// The fixed word for a channel the input assembler fills with `0.0`.
pub const POSITION_SOURCE_DEFAULT_ZERO: &str = "default_zero";

/// The fixed word for a channel the input assembler fills with `1.0`.
pub const POSITION_SOURCE_DEFAULT_ONE: &str = "default_one";

/// The fixed word for a channel nothing supplies.
pub const POSITION_SOURCE_UNSOURCED: &str = "unsourced";

/// The fixed word for a channel of a program that exports no position.
pub const POSITION_SOURCE_ABSENT: &str = "absent";

/// One pipeline's clip-position provenance as telemetry publishes it.
///
/// Four fixed words, five booleans and a four-bit mask: no register, shader
/// byte or frame value reaches the object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionSourcesRow {
    /// Host pipeline handle the row belongs to.
    pub pipeline_id: u64,
    /// Per position channel (x, y, z, w), the fixed source word
    /// ([`POSITION_SOURCE_PROGRAM`], the two default fills, [`POSITION_SOURCE_UNSOURCED`]
    /// or [`POSITION_SOURCE_ABSENT`]).
    pub channels: [&'static str; 4],
    /// The vertex program exports a clip position at all.
    pub pos0_exported: bool,
    /// Bit *n* set means the translated program itself writes that channel.
    pub written_mask: u8,
    /// The vertex program reads a root CBV.
    pub reads_root_cbv: bool,
    /// The vertex program reads title memory at a computed address.
    pub reads_memory_space: bool,
    /// The vertex program declares stage-in inputs.
    pub reads_stage_in: bool,
    /// The vertex program reads the vertex id / vertex-buffer index.
    pub reads_vertex_id: bool,
    /// Any channel tag is [`POSITION_SOURCE_UNSOURCED`].
    pub any_unsourced: bool,
}

impl PositionSourcesRow {
    fn json_value(&self) -> String {
        let channels = self
            .channels
            .iter()
            .map(|word| format!("\"{word}\""))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{{\"pipeline_id\": {}, \"channels\": [{channels}], \
             \"pos0_exported\": {}, \"written_mask\": {}, \"reads_root_cbv\": {}, \
             \"reads_memory_space\": {}, \"reads_stage_in\": {}, \
             \"reads_vertex_id\": {}, \"any_unsourced\": {}}}",
            self.pipeline_id,
            self.pos0_exported,
            self.written_mask & 0x0F,
            self.reads_root_cbv,
            self.reads_memory_space,
            self.reads_stage_in,
            self.reads_vertex_id,
            self.any_unsourced,
        )
    }
}

/// The bounded per-pipeline position-provenance ledger.
#[derive(Default)]
struct PositionSourcesLog {
    rows: Vec<PositionSourcesRow>,
    /// Rows past [`MAX_POSITION_SOURCES`], counted not retained.
    omitted: u64,
}

static POSITION_SOURCES_LOG: OnceLock<Mutex<PositionSourcesLog>> = OnceLock::new();

fn position_sources_log() -> &'static Mutex<PositionSourcesLog> {
    POSITION_SOURCES_LOG.get_or_init(|| Mutex::new(PositionSourcesLog::default()))
}

/// Records one graphics pipeline's clip-position provenance, replacing an
/// earlier row for the same pipeline.
///
/// Always on and bounded to [`MAX_POSITION_SOURCES`] rows; it never allocates
/// on a draw path (registration only) and never changes a registration
/// decision. The words come from the translation
/// ([`victory_shader::emit::PositionSource::word`]), so the publication and
/// the lowering cannot drift apart.
///
/// This is the legacy entry point: it carries no `VMPP` flag word, so it
/// publishes a derived written mask and leaves the four read flags clear.
/// [`note_position_provenance`] is the wire-fed form.
pub fn note_position_sources(
    pipeline_id: u64,
    channels: [victory_shader::emit::PositionSource; 4],
) {
    if pipeline_id == 0 {
        return;
    }
    let mut written_mask = 0u8;
    for (index, source) in channels.iter().enumerate() {
        if *source == victory_shader::emit::PositionSource::Program {
            written_mask |= 1 << index;
        }
    }
    let row = PositionSourcesRow {
        pipeline_id,
        channels: channels.map(|source| source.word()),
        pos0_exported: true,
        written_mask,
        reads_root_cbv: false,
        reads_memory_space: false,
        reads_stage_in: false,
        reads_vertex_id: false,
        any_unsourced: channels
            .iter()
            .any(|source| *source == victory_shader::emit::PositionSource::Unsourced),
    };
    insert_position_row(row);
}

/// Records the `VMPP` clipping provenance of one registered graphics pipeline.
///
/// Every field is an enum tag or a boolean the producer stated; nothing is
/// re-derived from the DXIL. A registration that carried no chunk publishes no
/// row, which is how "the guest is older than this contract" stays visible.
pub fn note_position_provenance(
    pipeline_id: u64,
    provenance: &crate::macos::registry::PositionProvenance,
) {
    if pipeline_id == 0 {
        return;
    }
    let row = PositionSourcesRow {
        pipeline_id,
        channels: provenance.channels.map(|channel| channel.word()),
        pos0_exported: provenance.pos0_exported,
        written_mask: provenance.written_mask & 0x0F,
        reads_root_cbv: provenance.reads_root_cbv,
        reads_memory_space: provenance.reads_memory_space,
        reads_stage_in: provenance.reads_stage_in,
        reads_vertex_id: provenance.reads_vertex_id,
        any_unsourced: provenance.any_unsourced(),
    };
    insert_position_row(row);
}

/// Inserts or replaces one row under the ledger's cap.
fn insert_position_row(row: PositionSourcesRow) {
    let mut log = position_sources_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(existing) = log
        .rows
        .iter_mut()
        .find(|existing| existing.pipeline_id == row.pipeline_id)
    {
        *existing = row;
        return;
    }
    if log.rows.len() >= MAX_POSITION_SOURCES {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(row);
}

/// One snapshot of the position-provenance ledger and its omission count.
fn position_sources_snapshot() -> (Vec<PositionSourcesRow>, u64) {
    let log = position_sources_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    (log.rows.clone(), log.omitted)
}

/// Clears the position-provenance ledger. Test-only seam, also used by
/// [`reset`].
#[doc(hidden)]
pub fn reset_position_sources() {
    let mut log = position_sources_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = PositionSourcesLog::default();
}

/// Pipelines whose bound root-view words the telemetry publishes.
///
/// Bounded independently of the census: eight rows of sixteen numbers keep the
/// member under [`MAX_ROOT_VIEW_WORDS_JSON_BYTES`] while a boot still reads the
/// transform of every pipeline that drew.
pub const MAX_ROOT_VIEW_WORDS_ROWS: usize = 8;

/// Words one root-view row publishes (`16` words = the first `64` bytes).
pub const ROOT_VIEW_WORD_COUNT: usize = 16;

/// Draws per pipeline the ledger samples before it keeps the last one.
///
/// A title writes its constant buffer more than once; sampling the first draw
/// only could publish a zero-filled view that a later draw overwrote.
pub const ROOT_VIEW_WORD_SAMPLES: u8 = 3;

/// Hard cap on the serialised root-view words member.
pub const MAX_ROOT_VIEW_WORDS_JSON_BYTES: usize = 16 * 1024;

/// Fixed shape word: every published word is zero.
pub const ROOT_VIEW_SHAPE_ZEROS: &str = "zeros";
/// Fixed shape word: the words are a 4x4 identity.
pub const ROOT_VIEW_SHAPE_IDENTITY: &str = "identity";
/// Fixed shape word: a 2D scale/offset (affine) transform.
pub const ROOT_VIEW_SHAPE_2D_SCALE_OFFSET: &str = "2d-scale-offset";
/// Fixed shape word: an affine 4x4 transform whose z row is not the 2D one.
pub const ROOT_VIEW_SHAPE_4X4: &str = "4x4";
/// Fixed shape word: none of the above, decided from the numbers only.
pub const ROOT_VIEW_SHAPE_OTHER: &str = "other";

/// One pipeline's bound vertex root view, as bounded numbers only.
///
/// The first [`ROOT_VIEW_WORD_COUNT`] words are published twice, as `u32` and as
/// `f32`, because a matrix and a pair of integers have the same bytes. Nothing
/// else about the payload is retained or published.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootViewWordsRow {
    /// Host pipeline handle the row belongs to.
    pub pipeline_id: u64,
    /// Whether the draw had a bound root view at all.
    ///
    /// `false` means the vertex stage reads the converter's zero default: no
    /// title write reached the parameter at the sampled draw. The numbers are
    /// then all zero and the shape word says so, without inventing a value.
    pub bound: bool,
    /// Whether a vertex-stage layout declared this root parameter.
    pub vertex_stage: bool,
    /// Words of the view that were readable (`0..=16`).
    pub words_read: u8,
    /// The words read as `u32`.
    pub words_u32: [u32; ROOT_VIEW_WORD_COUNT],
    /// The same words read as `f32` (`NaN`/infinities are published as `null`).
    pub words_f32: [f32; ROOT_VIEW_WORD_COUNT],
    /// How many of the readable words interpret as a finite `f32`.
    pub finite_words: u8,
    /// How many of the readable words are non-zero.
    pub nonzero_words: u8,
    /// Smallest finite non-zero `|f32|` among the readable words.
    pub min_magnitude: Option<f32>,
    /// Largest finite `|f32|` among the readable words.
    pub max_magnitude: Option<f32>,
    /// One of the `ROOT_VIEW_SHAPE_*` words, decided from these numbers only.
    pub shape: &'static str,
}

impl RootViewWordsRow {
    fn json_value(&self) -> String {
        let u32_words = self
            .words_u32
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let f32_words = self
            .words_f32
            .iter()
            .map(|word| json_f32(*word))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{{\"pipeline_id\": {}, \"bound\": {}, \"vertex_stage\": {}, \"words_read\": {}, \
             \"words_u32\": [{u32_words}], \"words_f32\": [{f32_words}], \
             \"finite_words\": {}, \"nonzero_words\": {}, \
             \"min_magnitude\": {}, \"max_magnitude\": {}, \"shape\": \"{}\"}}",
            self.pipeline_id,
            self.bound,
            self.vertex_stage,
            self.words_read,
            self.finite_words,
            self.nonzero_words,
            self.min_magnitude.map_or_else(|| "null".to_string(), json_f32),
            self.max_magnitude.map_or_else(|| "null".to_string(), json_f32),
            self.shape,
        )
    }
}

/// One ledger slot: the row plus how many draws it has sampled.
#[derive(Debug, Clone, Copy)]
struct RootViewWordsSlot {
    row: RootViewWordsRow,
    samples: u8,
}

/// The bounded per-pipeline root-view ledger.
#[derive(Default)]
struct RootViewWordsLog {
    rows: Vec<RootViewWordsSlot>,
    /// Pipelines past [`MAX_ROOT_VIEW_WORDS_ROWS`], counted not retained.
    omitted: u64,
}

static ROOT_VIEW_WORDS_LOG: OnceLock<Mutex<RootViewWordsLog>> = OnceLock::new();

fn root_view_words_log() -> &'static Mutex<RootViewWordsLog> {
    ROOT_VIEW_WORDS_LOG.get_or_init(|| Mutex::new(RootViewWordsLog::default()))
}

/// Whether the ledger still wants a sample for `pipeline_id`.
///
/// The draw path asks this before touching the buffer, so the (bounded) read
/// happens at most [`ROOT_VIEW_WORD_SAMPLES`] times per pipeline.
pub fn wants_root_view_words(pipeline_id: u64) -> bool {
    if pipeline_id == 0 {
        return false;
    }
    let log = root_view_words_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match log.rows.iter().find(|slot| slot.row.pipeline_id == pipeline_id) {
        Some(slot) => !slot.row.bound || slot.samples < ROOT_VIEW_WORD_SAMPLES,
        // A ledger at its cap takes no more rows, so a never-retained pipeline
        // is never sampled either.
        None => log.rows.len() < MAX_ROOT_VIEW_WORDS_ROWS,
    }
}

/// Records the first [`ROOT_VIEW_WORD_COUNT`] words of one bound root view.
///
/// `bytes` is the window the caller already read for the non-zero-byte probe;
/// only `min(64, len)` bytes are interpreted and nothing is retained beyond the
/// numbers above. `None` means the draw bound no root view at all: the row then
/// says `bound: false` and all-zero numbers, and a later bound sample replaces
/// it. Sampling stops after [`ROOT_VIEW_WORD_SAMPLES`] bound draws, so a long
/// boot writes the ledger a bounded number of times.
pub fn note_root_view_words(pipeline_id: u64, bytes: Option<&[u8]>, vertex_stage: bool) {
    if pipeline_id == 0 {
        return;
    }
    let readable = bytes.map_or(0, |bytes| bytes.len().min(ROOT_VIEW_WORD_COUNT * 4));
    let mut words_u32 = [0u32; ROOT_VIEW_WORD_COUNT];
    if let Some(bytes) = bytes {
        for (index, word) in words_u32.iter_mut().enumerate() {
            let at = index * 4;
            let Some(four) = bytes.get(at..at + 4) else {
                break;
            };
            *word = u32::from_le_bytes([four[0], four[1], four[2], four[3]]);
        }
    }
    let words_f32 = words_u32.map(f32::from_bits);
    let words_read = u8::try_from(readable / 4).unwrap_or(ROOT_VIEW_WORD_COUNT as u8);
    let mut finite_words = 0u8;
    let mut nonzero_words = 0u8;
    let mut min_magnitude: Option<f32> = None;
    let mut max_magnitude: Option<f32> = None;
    for word in words_u32.iter().take(usize::from(words_read)) {
        if *word != 0 {
            nonzero_words = nonzero_words.saturating_add(1);
        }
        let value = f32::from_bits(*word);
        if value.is_finite() {
            finite_words = finite_words.saturating_add(1);
            // A zero is a structural entry, not a magnitude: a matrix's
            // `min_magnitude` stays the smallest non-zero coefficient.
            if *word != 0 {
                let magnitude = value.abs();
                min_magnitude = Some(min_magnitude.map_or(magnitude, |min| min.min(magnitude)));
            }
            let magnitude = value.abs();
            max_magnitude = Some(max_magnitude.map_or(magnitude, |max| max.max(magnitude)));
        }
    }
    let row = RootViewWordsRow {
        pipeline_id,
        bound: bytes.is_some(),
        vertex_stage,
        words_read,
        words_u32,
        words_f32,
        finite_words,
        nonzero_words,
        min_magnitude,
        max_magnitude,
        shape: classify_root_view_shape(&words_f32),
    };
    let mut log = root_view_words_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log.rows.iter_mut().find(|slot| slot.row.pipeline_id == pipeline_id) {
        // An unbound observation never erases a measurement.
        if row.bound {
            slot.row = row;
            // Three bound samples per pipeline, then the ledger stops reading.
            slot.samples = ROOT_VIEW_WORD_SAMPLES;
        } else if !slot.row.bound {
            slot.row = row;
        }
        return;
    }
    if log.rows.len() >= MAX_ROOT_VIEW_WORDS_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(RootViewWordsSlot {
        row,
        samples: u8::from(row.bound),
    });
}

/// Decides one shape word from the numbers only.
///
/// The predicates are structural: `identity` is the exact 4x4 identity,
/// `2d-scale-offset` is an affine transform whose z row is `(0, 0, 1, 0)` and
/// whose fourth row is `(tx, ty, 0, 1)`, `4x4` is any other affine 4x4, and
/// `zeros` is the all-zero row. Nothing about which title supplied the numbers
/// participates.
pub fn classify_root_view_shape(words: &[f32; ROOT_VIEW_WORD_COUNT]) -> &'static str {
    let same = |left: f32, right: f32| left.to_bits() == right.to_bits();
    let zero = |value: f32| value.to_bits() == 0;
    if words.iter().all(|word| zero(*word)) {
        return ROOT_VIEW_SHAPE_ZEROS;
    }
    const IDENTITY: [u32; ROOT_VIEW_WORD_COUNT] = [
        0x3f80_0000,
        0,
        0,
        0,
        0,
        0x3f80_0000,
        0,
        0,
        0,
        0,
        0x3f80_0000,
        0,
        0,
        0,
        0,
        0x3f80_0000,
    ];
    if words
        .iter()
        .zip(IDENTITY.iter())
        .all(|(word, expected)| word.to_bits() == *expected)
    {
        return ROOT_VIEW_SHAPE_IDENTITY;
    }
    // An affine 4x4 has a zero last column and `1` in `m[3][3]`.
    if !(zero(words[3]) && zero(words[7]) && zero(words[11]) && same(words[15], 1.0)) {
        return ROOT_VIEW_SHAPE_OTHER;
    }
    let two_d = zero(words[2])
        && zero(words[6])
        && zero(words[8])
        && zero(words[9])
        && same(words[10], 1.0)
        && zero(words[14]);
    if two_d {
        ROOT_VIEW_SHAPE_2D_SCALE_OFFSET
    } else {
        ROOT_VIEW_SHAPE_4X4
    }
}

/// JSON number for a possibly non-finite `f32`.
///
/// JSON has no `NaN`/`Infinity`, so a non-finite word is published as `null`
/// rather than as an invalid token.
fn json_f32(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "null".to_string()
    }
}

/// The bounded root-view words member the telemetry publishes.
///
/// Rows are sorted by `pipeline_id` and trimmed at a row boundary, so the
/// member is always one valid object under
/// [`MAX_ROOT_VIEW_WORDS_JSON_BYTES`].
pub fn root_view_words_member() -> String {
    let (mut rows, omitted) = {
        let log = root_view_words_log()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        (
            log.rows.iter().map(|slot| slot.row).collect::<Vec<_>>(),
            log.omitted,
        )
    };
    rows.sort_by_key(|row| row.pipeline_id);
    let mut keep = rows.len();
    loop {
        let body = rows[..keep]
            .iter()
            .map(RootViewWordsRow::json_value)
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            "{{\"rows\": {keep}, \"omitted\": {}, \"pipelines\": [{body}]}}",
            omitted.saturating_add((rows.len().saturating_sub(keep)) as u64),
        );
        if json.len() <= MAX_ROOT_VIEW_WORDS_JSON_BYTES || keep == 0 {
            return json;
        }
        keep -= 1;
    }
}

/// Clears the root-view ledger. Test-only seam, also used by [`reset`].
#[doc(hidden)]
pub fn reset_root_view_words() {
    let mut log = root_view_words_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = RootViewWordsLog::default();
}

/// One pipeline's bounded census row.
///
/// It names counts, the registered declared shape and (Cycle 27) the shared
/// numeric draw-probe row only: no shader bytes, resource contents, paths or
/// title identifiers.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineCensusEntry {
    /// Host pipeline handle the work was encoded with.
    pub pipeline_id: u64,
    /// Draw commands this pipeline encoded (refusals subtracted).
    pub draws: u64,
    /// Indexed draw commands this pipeline encoded (refusals subtracted).
    pub draw_indexed: u64,
    /// Direct compute dispatches this pipeline encoded.
    pub dispatches: u64,
    /// Wire descriptor tables bound under this pipeline that its declared shape
    /// could address (`wire_tables - inert_tables`).
    pub bound_tables: u64,
    /// Descriptor tables the host accepted inertly under this pipeline
    /// (the device-fed `descriptor_table_refusal_census` inert class).
    pub inert_tables: u64,
    /// Inert-table counts keyed by the existing fixed drop-reason vocabulary,
    /// sorted by reason word.
    pub inert_table_reasons: Vec<(&'static str, u64)>,
    /// Root-constants writes the host accepted inertly under this pipeline
    /// (the device-fed `root_argument_census` inert class).
    pub inert_constants: u64,
    /// Descriptor tables the registered declared shape carries, when the
    /// pipeline was registered with one.
    pub declared_tables: Option<u16>,
    /// Root-constants parameters the registered declared shape carries.
    pub declared_constants: Option<u16>,
    /// Maximum post-draw non-zero bytes of a sampled RT this pipeline rendered
    /// into; `0` with `rt_sampled: false` until the device feeds a sample.
    pub rt_nonzero_bytes_max: u64,
    /// Maximum distinct post-draw RT texels the same sample reported.
    pub distinct_pixels_max: u32,
    /// Whether `rt_nonzero_bytes_max`/`distinct_pixels_max` are real samples.
    pub rt_sampled: bool,
    /// Cycle 32: the colour verdict of the sampled attachment, when it could be
    /// classified. `None` publishes `rt_pixels_known: false` with `null` pixel
    /// fields: an unmeasured pixel count is never a measured zero.
    pub rt_color: Option<RtColorVerdict>,
    /// Cycle 27: the shared numeric draw-probe row the producer recorded for
    /// this pipeline, read through
    /// [`crate::macos::draw_probe::pipeline`]. `None` when the producer noted no
    /// visibility observation; the JSON then publishes explicit
    /// `visibility_armed: false` with `0/0` and `visibility_scope: "none"`
    /// rather than an invented measurement.
    pub probe: Option<PipelineProbe>,
    /// Cycle 28B: the stage-in verdict this pipeline's registration decided,
    /// or `None` when it was registered before the guard existed or from a
    /// source the guard does not compare.
    pub stage_in: Option<StageInRow>,
}

impl PipelineCensusEntry {
    fn json_value(&self) -> String {
        let reasons = self
            .inert_table_reasons
            .iter()
            .map(|(reason, count)| format!("\"{reason}\": {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        // Cycle 27: the same numbers the top-level `draw_probe` member carries.
        // The producer records visibility counts per pipeline, so the scope word
        // is always `pipeline` on a census row.
        //
        // Cycle 28: every census row publishes `visibility_armed`,
        // `visibility_armed_draws` and `visibility_samples_passed` as explicit
        // numbers. A drawing pipeline with no probe row (for example one that
        // encodes only non-indexed draws, which the probe does not arm) says
        // `0/0` with `visibility_armed: false` and keeps
        // `probe_known: false`/`visibility_scope: "none"`, so an unmeasured zero
        // is never presented as a measured one and the pipeline is never
        // silently absent from the census.
        let probe = match &self.probe {
            Some(probe) => format!(
                "\"probe_known\": true, \"visibility_scope\": \"{}\", \
                 \"visibility_armed\": {}, \"visibility_armed_draws\": {}, {}",
                VISIBILITY_SCOPE_PIPELINE,
                probe.visibility_draws > 0,
                probe.visibility_draws,
                probe_row_members(probe)
            ),
            None => format!(
                "\"probe_known\": false, \"visibility_scope\": \"{}\", \
                 \"visibility_armed\": false, \"visibility_armed_draws\": 0, \
                 \"visibility_samples_passed\": 0, \"visibility_draws\": 0, \
                 \"visibility_samples_max\": 0",
                VISIBILITY_SCOPE_NONE
            ),
        };
        format!(
            "{{\"pipeline_id\": {}, \"draws\": {}, \"draw_indexed\": {}, \
             \"dispatches\": {}, \"bound_tables\": {}, \"inert_tables\": {}, \
             \"inert_table_reasons\": {{{reasons}}}, \"inert_constants\": {}, \
             \"declared_tables\": {}, \"declared_constants\": {}, \
             \"rt_nonzero_bytes_max\": {}, \"distinct_pixels_max\": {}, \
             \"rt_sampled\": {}, {}, {probe}}}",
            self.pipeline_id,
            self.draws,
            self.draw_indexed,
            self.dispatches,
            self.bound_tables,
            self.inert_tables,
            self.inert_constants,
            self.declared_tables
                .map_or_else(|| "null".to_string(), |value| value.to_string()),
            self.declared_constants
                .map_or_else(|| "null".to_string(), |value| value.to_string()),
            self.rt_nonzero_bytes_max,
            self.distinct_pixels_max,
            self.rt_sampled,
            self.rt_color.map_or_else(
                || RtColorVerdict::null_members().to_string(),
                |color| color.json_members()
            )
        )
    }
}

/// Cycle 28: the aggregate numbers the boot verdict reads from one object.
///
/// The verdict needs one total per question, not one row per pipeline:
/// "did any armed draw pass a sample", "which pipeline produced the most
/// non-zero RT bytes", and "how many drawing pipelines were even measured".
/// Every field is derived from the bounded [`PipelineCensus`] entries only, so
/// the aggregate cannot outgrow the census and carries no asset content.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineVerdict {
    /// Retained census rows that encoded a draw or had an RT sample taken, i.e.
    /// the drawing pipelines of this boot.
    pub drawing_pipelines: u64,
    /// Drawing pipelines whose probe row armed at least one draw.
    pub drawing_pipelines_armed: u64,
    /// Sum of `visibility_draws` over the retained probe rows.
    pub visibility_armed_draws: u64,
    /// Sum of `visibility_samples_passed` over the retained probe rows.
    pub visibility_samples_passed: u64,
    /// Maximum `rt_nonzero_bytes_max` over the retained census rows.
    pub rt_nonzero_bytes_max: u64,
    /// Cycle 31B: how many retained census rows carry a real attachment sample.
    ///
    /// A zero `rt_nonzero_bytes_max` beside `rt_sampled_rows == 0` is an
    /// unmeasured value, never a measured zero: the two must never be read the
    /// same way.
    pub rt_sampled_rows: u64,
    /// Cycle 31B: the pipeline whose sampled target held the most non-zero
    /// bytes (ties broken by distinct pixels, then by the lower pipeline id).
    /// `None` when no pipeline was sampled.
    pub rt_max_pipeline: Option<u64>,
    /// Cycle 32: the colour verdict of [`Self::rt_max_pipeline`]'s sample.
    ///
    /// `None` means that row carries no pixel verdict; the JSON then publishes
    /// `rt_pixels_known: false` with `null` pixel members beside
    /// `rt_verdict`, so "sampled but not classified" is never a measured zero.
    pub rt_color: Option<RtColorVerdict>,
}

impl PipelineVerdict {
    /// Whether at least one attachment sample was actually read.
    pub fn rt_sampled(&self) -> bool {
        self.rt_sampled_rows > 0
    }

    /// The fixed word the frame verdict publishes for the colour question.
    ///
    /// `unmeasured` is the only correct reading of a zero when no row carries a
    /// sample; `measured_zero` says the attachment was read and held no
    /// non-zero byte; `measured_nonzero` says colour reached at least one
    /// sampled byte.
    pub fn rt_verdict(&self) -> &'static str {
        if !self.rt_sampled() {
            RT_VERDICT_UNMEASURED
        } else if self.rt_nonzero_bytes_max == 0 {
            RT_VERDICT_MEASURED_ZERO
        } else {
            RT_VERDICT_MEASURED_NONZERO
        }
    }

    /// The aggregate as telemetry members (no surrounding braces).
    pub fn json_members(&self) -> String {
        format!(
            "\"drawing_pipelines\": {}, \"drawing_pipelines_armed\": {}, \
             \"visibility_armed_draws\": {}, \"visibility_samples_passed\": {}, \
             \"rt_nonzero_bytes_max\": {}, \"rt_sampled\": {}, \
             \"rt_sampled_rows\": {}, \"rt_max_pipeline\": {}, \
             \"rt_verdict\": \"{}\", {}",
            self.drawing_pipelines,
            self.drawing_pipelines_armed,
            self.visibility_armed_draws,
            self.visibility_samples_passed,
            self.rt_nonzero_bytes_max,
            self.rt_sampled(),
            self.rt_sampled_rows,
            self.rt_max_pipeline
                .map_or_else(|| "null".to_string(), |id| id.to_string()),
            self.rt_verdict(),
            self.rt_color.map_or_else(
                || RtColorVerdict::null_members().to_string(),
                |color| color.json_members()
            )
        )
    }
}

/// Fixed verdict word: no attachment sample was read, so a zero is not a
/// measurement.
pub const RT_VERDICT_UNMEASURED: &str = "unmeasured";
/// Fixed verdict word: the attachment was read and held no non-zero byte.
pub const RT_VERDICT_MEASURED_ZERO: &str = "measured_zero";
/// Fixed verdict word: the attachment was read and held non-zero bytes.
pub const RT_VERDICT_MEASURED_NONZERO: &str = "measured_nonzero";

/// The pass-sample counters the frame verdict publishes beside the pipeline
/// aggregate.
///
/// They come from the encoder-state trace, not from the census, so a boot can
/// say *why* a colour verdict is missing (no sample, a failure, or a named
/// skip) instead of collapsing every case into zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateSampleVerdict {
    /// Pass attachments the trace encoded and read.
    pub sampled_passes: u64,
    /// Samples that could not be encoded or read.
    pub sample_failures: u64,
    /// Samples deliberately not attempted, with the last fixed reason word.
    pub sample_skips: u64,
    /// Last skip's fixed reason word, or `none`.
    pub skip_reason: &'static str,
}

impl Default for StateSampleVerdict {
    fn default() -> Self {
        Self {
            sampled_passes: 0,
            sample_failures: 0,
            sample_skips: 0,
            skip_reason: "none",
        }
    }
}

impl StateSampleVerdict {
    /// The counters as telemetry members (no surrounding braces).
    pub fn json_members(&self) -> String {
        format!(
            "\"pass_sampled_passes\": {}, \"pass_sample_failures\": {}, \
             \"pass_sample_skips\": {}, \"pass_sample_skip_reason\": \"{}\"",
            self.sampled_passes, self.sample_failures, self.sample_skips, self.skip_reason
        )
    }
}

/// Bounded per-pipeline census: the attribution Boot #47 could not make.
///
/// `descriptor_table_inert_acceptances = 10,009` across 10,163 draws could not
/// be split per pipeline, so "unused" and "silently dropped live binding" were
/// indistinguishable. This object carries exact per-pipeline counts of draws,
/// dispatches, bound and inert tables/constants, the inert reasons and the
/// registered declared shape. Entries are sorted by `pipeline_id`, capped at
/// [`MAX_PIPELINE_CENSUS`], and overflow is counted in `omitted`. Cycle 27 adds
/// each pipeline's shared draw-probe row beside the census counts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PipelineCensus {
    /// Distinct pipelines observed at least once.
    pub observed: u64,
    /// Work events whose pipeline did not fit [`MAX_PIPELINE_CENSUS`], plus rows
    /// trimmed by [`MAX_PIPELINE_CENSUS_JSON_BYTES`].
    pub omitted: u64,
    /// Stage-in verdicts for pipelines past [`MAX_STAGE_IN_PIPELINES`], counted
    /// not retained. Published inside the `stage_in` member as `stage_in_omitted`.
    pub stage_in_omitted: u64,
    /// Stage-in verdicts the ledger retained, whatever the pipeline later did.
    /// Published inside the `stage_in` member as `registered`.
    pub stage_in_registered: u64,
    /// Cycle 28C: the clip-position provenance rows the ledger retained for
    /// the pipelines this object publishes, and those it could not (past
    /// [`MAX_POSITION_SOURCES`] or trimmed to fit). Published inside the
    /// `position_sources` member.
    pub position_sources: Vec<PositionSourcesRow>,
    pub position_sources_omitted: u64,
    pub position_sources_registered: u64,
    /// Retained rows, sorted by `pipeline_id`.
    pub entries: Vec<PipelineCensusEntry>,
}

impl PipelineCensus {
    /// Whether no pipeline was observed.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The census as the `pipeline_census` telemetry member.
    pub fn json_fields(&self) -> String {
        format!("\"pipeline_census\": {}", self.json_value())
    }

    /// Cycle 28: the bounded aggregate the boot verdict reads.
    ///
    /// It is derived from the retained entries only (never from the raw wire
    /// scan), so it can never exceed what [`Self::json_value`] publishes. A
    /// row whose probe is absent contributes `0` to the visibility sums, which
    /// is why the census row itself also publishes `visibility_armed: false`:
    /// the aggregate says "nothing measured", the row says why.
    pub fn verdict(&self) -> PipelineVerdict {
        let mut verdict = PipelineVerdict::default();
        // Cycle 31B: the sampled pipeline with the most non-zero bytes. The
        // tie-breaks (distinct pixels, then the lower id) make the choice
        // deterministic, and an all-zero boot still names the pipeline whose
        // target the probe actually read.
        let mut best: Option<(u64, u32, u64)> = None;
        let mut best_color: Option<RtColorVerdict> = None;
        for entry in self.entries.iter().take(MAX_PIPELINE_CENSUS) {
            let (armed_draws, samples) = entry.probe.as_ref().map_or((0, 0), |probe| {
                (probe.visibility_draws, probe.visibility_samples_passed)
            });
            verdict.visibility_armed_draws =
                verdict.visibility_armed_draws.saturating_add(armed_draws);
            verdict.visibility_samples_passed =
                verdict.visibility_samples_passed.saturating_add(samples);
            verdict.rt_nonzero_bytes_max =
                verdict.rt_nonzero_bytes_max.max(entry.rt_nonzero_bytes_max);
            if entry.rt_sampled {
                verdict.rt_sampled_rows = verdict.rt_sampled_rows.saturating_add(1);
                let candidate = (
                    entry.rt_nonzero_bytes_max,
                    entry.distinct_pixels_max,
                    entry.pipeline_id,
                );
                let replace = match best {
                    None => true,
                    Some(seen) => {
                        candidate.0 > seen.0
                            || (candidate.0 == seen.0 && candidate.1 > seen.1)
                            || (candidate.0 == seen.0
                                && candidate.1 == seen.1
                                && candidate.2 < seen.2)
                    }
                };
                if replace {
                    best = Some(candidate);
                    best_color = entry.rt_color;
                }
            }
            if entry.draws.saturating_add(entry.draw_indexed) > 0 || entry.rt_sampled {
                verdict.drawing_pipelines = verdict.drawing_pipelines.saturating_add(1);
                if armed_draws > 0 {
                    verdict.drawing_pipelines_armed =
                        verdict.drawing_pipelines_armed.saturating_add(1);
                }
            }
        }
        verdict.rt_max_pipeline = best.map(|(_, _, id)| id);
        verdict.rt_color = best_color;
        verdict
    }

    /// The census as one bounded JSON object, sorted by `pipeline_id`.
    ///
    /// Rows past [`MAX_PIPELINE_CENSUS_JSON_BYTES`] are trimmed from the end
    /// (the largest ids) and every trimmed row is added to `omitted`, so the
    /// hard cap is never a silent loss. The `stage_in` member is rebuilt from
    /// the rows the same cut kept, so it can never describe a pipeline that the
    /// object omits.
    pub fn json_value(&self) -> String {
        let retained: Vec<&PipelineCensusEntry> = self
            .entries
            .iter()
            .take(MAX_PIPELINE_CENSUS)
            .collect();
        let mut keep = retained.len();
        let mut omitted = self
            .omitted
            .saturating_add(self.entries.len().saturating_sub(retained.len()) as u64);
        loop {
            let body = retained[..keep]
                .iter()
                .map(|entry| entry.json_value())
                .collect::<Vec<_>>()
                .join(", ");
            let stage_in = self.stage_in_json(&retained[..keep]);
            let position_sources = self.position_sources_json(&retained[..keep]);
            let json = format!(
                "{{\"observed\": {}, \"omitted\": {omitted}, \"pipelines\": [{body}], \
                 \"stage_in\": {stage_in}, \"position_sources\": {position_sources}}}",
                self.observed
            );
            if json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES || keep == 0 {
                return json;
            }
            keep -= 1;
            omitted = omitted.saturating_add(1);
        }
    }

    /// The bounded `stage_in` member: totals plus one row per *drawing*
    /// pipeline that carries a stage-in verdict.
    ///
    /// `entries` is exactly the rows [`Self::json_value`] kept, so the member's
    /// rows are a subset of the census rows. `registered` and `refused` come
    /// from the process counters, because a refused pipeline never gets a handle
    /// and therefore no row: the boot still reads how many registrations the
    /// guard decided and how many it refused.
    fn stage_in_json(&self, entries: &[&PipelineCensusEntry]) -> String {
        let rows: Vec<&StageInRow> = entries
            .iter()
            .filter(|entry| entry.draws.saturating_add(entry.draw_indexed) > 0 || entry.rt_sampled)
            .filter_map(|entry| entry.stage_in.as_ref())
            .collect();
        let registered = self.stage_in_registered;
        let mut keep = rows.len();
        loop {
            let mut matched = 0u64;
            let mut wide = 0u64;
            let mut reordered = 0u64;
            let mut order = 0u64;
            let mut format = 0u64;
            let mut component = 0u64;
            let mut count = 0u64;
            let mut unavailable = 0u64;
            for row in &rows[..keep] {
                use crate::macos::vertex_layout::{
                    STAGE_IN_COMPONENT_MISMATCH, STAGE_IN_COUNT_MISMATCH,
                    STAGE_IN_FORMAT_MISMATCH, STAGE_IN_MATCH, STAGE_IN_ORDER_MISMATCH,
                    STAGE_IN_REORDERED, STAGE_IN_UNAVAILABLE, STAGE_IN_WIDE_MATCH,
                };
                match row.verdict {
                    STAGE_IN_MATCH => matched = matched.saturating_add(1),
                    // Cycle 54: an element fetching more components than the
                    // signature reads is legal and installs. It keeps its own
                    // word and its own tally, so `match` still means an exact
                    // agreement and no acceptance is silently merged away.
                    STAGE_IN_WIDE_MATCH => wide = wide.saturating_add(1),
                    STAGE_IN_REORDERED => reordered = reordered.saturating_add(1),
                    STAGE_IN_ORDER_MISMATCH => order = order.saturating_add(1),
                    STAGE_IN_FORMAT_MISMATCH => format = format.saturating_add(1),
                    STAGE_IN_COMPONENT_MISMATCH => component = component.saturating_add(1),
                    STAGE_IN_COUNT_MISMATCH => count = count.saturating_add(1),
                    STAGE_IN_UNAVAILABLE => unavailable = unavailable.saturating_add(1),
                    _ => {}
                }
            }
            let body = rows[..keep]
                .iter()
                .map(|row| row.json_value())
                .collect::<Vec<_>>()
                .join(", ");
            let json = format!(
                "{{\"registered\": {registered}, \"refused\": {}, \"rows\": {keep}, \
                 \"omitted\": {}, \"match\": {matched}, \"wide_match\": {wide}, \"reordered\": {reordered}, \"order_mismatch\": {order}, \
                 \"format_mismatch\": {format}, \"component_mismatch\": {component}, \
                 \"count_mismatch\": {count}, \"unavailable\": {unavailable}, \
                 \"pipelines\": [{body}]}}",
                stage_in_refusals(),
                self.stage_in_omitted
                    .saturating_add((rows.len().saturating_sub(keep)) as u64),
            );
            if json.len() <= MAX_STAGE_IN_JSON_BYTES || keep == 0 {
                return json;
            }
            keep -= 1;
        }
    }

    /// The bounded `position_sources` member: one row per *drawing* pipeline
    /// this object publishes whose translated vertex entry has a clip
    /// position.
    ///
    /// `entries` is exactly the rows [`Self::json_value`] kept, so the member
    /// never names a pipeline the object omits. Each channel carries one fixed
    /// word; `default_by_channel` counts the fills per channel, so a boot reads
    /// "w is a fill" off `default_by_channel[3]` without walking the rows.
    fn position_sources_json(&self, entries: &[&PipelineCensusEntry]) -> String {
        let published = |entry: &PipelineCensusEntry| {
            entry.draws.saturating_add(entry.draw_indexed) > 0 || entry.rt_sampled
        };
        let rows: Vec<&PositionSourcesRow> = entries
            .iter()
            .filter(|entry| published(entry))
            .filter_map(|entry| {
                self.position_sources
                    .iter()
                    .find(|row| row.pipeline_id == entry.pipeline_id)
            })
            .collect();
        let mut keep = rows.len();
        loop {
            let mut program = 0u64;
            let mut default = 0u64;
            let mut default_zero = 0u64;
            let mut default_one = 0u64;
            let mut unsourced = 0u64;
            let mut absent = 0u64;
            let mut pos0_exported = 0u64;
            let mut any_unsourced = 0u64;
            let mut by_channel = [0u64; 4];
            for row in &rows[..keep] {
                if row.pos0_exported {
                    pos0_exported = pos0_exported.saturating_add(1);
                }
                if row.any_unsourced {
                    any_unsourced = any_unsourced.saturating_add(1);
                }
                for (channel, word) in row.channels.iter().enumerate() {
                    match *word {
                        POSITION_SOURCE_PROGRAM => program = program.saturating_add(1),
                        POSITION_SOURCE_DEFAULT => {
                            default = default.saturating_add(1);
                            by_channel[channel] = by_channel[channel].saturating_add(1);
                        }
                        POSITION_SOURCE_DEFAULT_ZERO => {
                            default = default.saturating_add(1);
                            default_zero = default_zero.saturating_add(1);
                            by_channel[channel] = by_channel[channel].saturating_add(1);
                        }
                        POSITION_SOURCE_DEFAULT_ONE => {
                            default = default.saturating_add(1);
                            default_one = default_one.saturating_add(1);
                            by_channel[channel] = by_channel[channel].saturating_add(1);
                        }
                        POSITION_SOURCE_ABSENT => absent = absent.saturating_add(1),
                        _ => unsourced = unsourced.saturating_add(1),
                    }
                }
            }
            let body = rows[..keep]
                .iter()
                .map(|row| row.json_value())
                .collect::<Vec<_>>()
                .join(", ");
            let json = format!(
                "{{\"registered\": {}, \"rows\": {keep}, \"omitted\": {}, \
                 \"program\": {program}, \"default\": {default}, \"unsourced\": {unsourced}, \
                 \"default_zero\": {default_zero}, \"default_one\": {default_one}, \
                 \"absent\": {absent}, \"pos0_exported\": {pos0_exported}, \
                 \"any_unsourced\": {any_unsourced}, \
                 \"default_by_channel\": [{}, {}, {}, {}], \"pipelines\": [{body}]}}",
                self.position_sources_registered,
                self.position_sources_omitted
                    .saturating_add((rows.len().saturating_sub(keep)) as u64),
                by_channel[0],
                by_channel[1],
                by_channel[2],
                by_channel[3],
            );
            if json.len() <= MAX_POSITION_SOURCES_JSON_BYTES || keep == 0 {
                return json;
            }
            keep -= 1;
        }
    }
}

/// What one submission contributes to the per-pipeline census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct PipelineDelta {
    draws: u64,
    draw_indexed: u64,
    dispatches: u64,
    wire_tables: u64,
}

impl PipelineDelta {
    fn for_command(command: &CommandV3) -> Option<Self> {
        match command {
            CommandV3::Draw(_) | CommandV3::DrawInstanced(_) => Some(Self {
                draws: 1,
                ..Self::default()
            }),
            CommandV3::DrawIndexed(_) | CommandV3::DrawIndexedInstanced(_) => Some(Self {
                draw_indexed: 1,
                ..Self::default()
            }),
            CommandV3::Dispatch1d(_) | CommandV3::Dispatch3d(_) | CommandV3::DispatchMesh(_) => {
                Some(Self {
                    dispatches: 1,
                    ..Self::default()
                })
            }
            CommandV3::SetDescriptorTable(_) => Some(Self {
                wire_tables: 1,
                ..Self::default()
            }),
            _ => None,
        }
    }

    fn add(&mut self, other: Self) {
        self.draws = self.draws.saturating_add(other.draws);
        self.draw_indexed = self.draw_indexed.saturating_add(other.draw_indexed);
        self.dispatches = self.dispatches.saturating_add(other.dispatches);
        self.wire_tables = self.wire_tables.saturating_add(other.wire_tables);
    }

    fn subtract(&mut self, other: Self) {
        self.draws = self.draws.saturating_sub(other.draws);
        self.draw_indexed = self.draw_indexed.saturating_sub(other.draw_indexed);
        self.dispatches = self.dispatches.saturating_sub(other.dispatches);
        self.wire_tables = self.wire_tables.saturating_sub(other.wire_tables);
    }
}

/// Live per-pipeline scan counters, always on and bounded.
#[derive(Default)]
struct PipelineCensusLog {
    entries: Vec<(u64, PipelineDelta)>,
    /// Distinct pipeline ids observed (including omitted ones).
    observed: u64,
    /// Work events whose pipeline id did not fit the cap.
    omitted: u64,
    /// Absorbs deltas of pipelines past the cap so the arithmetic never
    /// reaches a retained row.
    overflow: PipelineDelta,
    /// Cumulative RT samples per pipeline, bounded to
    /// [`MAX_PIPELINE_RT_SAMPLE_PIPELINES`]. A fixed array so a per-pass sample
    /// never allocates.
    rt_samples: [Option<PipelineRtSample>; MAX_PIPELINE_RT_SAMPLE_PIPELINES],
    /// Occupied `rt_samples` slots.
    rt_sample_count: usize,
    /// Samples for pipelines past the RT ledger cap, counted not retained.
    rt_omitted: u64,
}

/// Bounded post-draw outcome of one pipeline's first sampled pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PipelineRtSample {
    pipeline_id: u64,
    nonzero_bytes_max: u64,
    distinct_pixels_max: u32,
    /// Cycle 32: the colour verdict of the sampled attachment, when the sample
    /// could be classified. `None` when only the byte counts were recorded (the
    /// older ledger entry point, or a non-RGBA8 format), so a row never
    /// publishes an unmeasured pixel count as a measured zero.
    color: Option<RtColorVerdict>,
}

/// Cycle 32: the colour verdict of one sampled render target.
///
/// Every field is measured from the sampled grid with the swapchain probe's
/// classifier ([`crate::macos::present::analyze_pixels`]), so "luma bucket" has
/// one definition in the crate. Colours are canonical RGBA whichever byte order
/// the attachment stores, and no shader bytes, path or asset name is carried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtColorVerdict {
    /// Sampled texels.
    pub pixels: u32,
    /// Sampled texels with at least one non-zero byte.
    pub nonzero_pixels: u32,
    /// Distinct colour classes (black plus one per content luma bucket).
    pub unique_luma_buckets: u32,
    /// Per-channel minimum, canonical RGBA.
    pub min_rgba: [u8; 4],
    /// Per-channel maximum, canonical RGBA.
    pub max_rgba: [u8; 4],
    /// Per-channel integer mean, canonical RGBA.
    pub mean_rgba: [u8; 4],
}

impl RtColorVerdict {
    /// The verdict as JSON members (no surrounding braces).
    pub fn json_members(&self) -> String {
        format!(
            "\"rt_pixels_known\": true, \"rt_sample_pixels\": {}, \
             \"rt_nonzero_pixels\": {}, \"rt_unique_luma_buckets\": {}, \
             \"rt_min_rgba\": [{}, {}, {}, {}], \"rt_max_rgba\": [{}, {}, {}, {}], \
             \"rt_mean_rgba\": [{}, {}, {}, {}]",
            self.pixels,
            self.nonzero_pixels,
            self.unique_luma_buckets,
            self.min_rgba[0],
            self.min_rgba[1],
            self.min_rgba[2],
            self.min_rgba[3],
            self.max_rgba[0],
            self.max_rgba[1],
            self.max_rgba[2],
            self.max_rgba[3],
            self.mean_rgba[0],
            self.mean_rgba[1],
            self.mean_rgba[2],
            self.mean_rgba[3]
        )
    }

    /// The absent-verdict members: every pixel field is `null`, never `0`.
    pub fn null_members() -> &'static str {
        "\"rt_pixels_known\": false, \"rt_sample_pixels\": null, \
         \"rt_nonzero_pixels\": null, \"rt_unique_luma_buckets\": null, \
         \"rt_min_rgba\": null, \"rt_max_rgba\": null, \"rt_mean_rgba\": null"
    }
}

impl PipelineCensusLog {
    fn entry(&mut self, pipeline_id: u64) -> &mut PipelineDelta {
        if let Some(index) = self
            .entries
            .iter()
            .position(|(candidate, _)| *candidate == pipeline_id)
        {
            return &mut self.entries[index].1;
        }
        self.observed = self.observed.saturating_add(1);
        if self.entries.len() >= MAX_PIPELINE_CENSUS {
            self.omitted = self.omitted.saturating_add(1);
            // Never drop a retained row to make room: the overflow is counted
            // and the bounded set stays stable.
            return &mut self.overflow;
        }
        self.entries.push((pipeline_id, PipelineDelta::default()));
        &mut self.entries.last_mut().expect("just pushed").1
    }

    fn apply(&mut self, pipeline_id: u64, delta: PipelineDelta, subtract: bool) {
        if pipeline_id == 0 {
            return;
        }
        let entry = self.entry(pipeline_id);
        if subtract {
            entry.subtract(delta);
        } else {
            entry.add(delta);
        }
    }

    /// Folds one post-draw RT sample into the bounded per-pipeline ledger.
    ///
    /// The ledger keeps a cumulative maximum, so several samples of one
    /// pipeline can never lower the reported maximum. The colour verdict is
    /// the newest one that could be classified (a later byte-only sample does
    /// not erase an earlier measured colour verdict). No heap allocation: the
    /// row store is a fixed array.
    fn note_rt_sample(
        &mut self,
        pipeline_id: u64,
        nonzero_bytes: u64,
        distinct_pixels: u32,
        color: Option<RtColorVerdict>,
    ) {
        if pipeline_id == 0 {
            return;
        }
        for slot in self.rt_samples[..self.rt_sample_count].iter_mut() {
            let Some(sample) = slot.as_mut() else {
                continue;
            };
            if sample.pipeline_id == pipeline_id {
                sample.nonzero_bytes_max = sample.nonzero_bytes_max.max(nonzero_bytes);
                sample.distinct_pixels_max = sample.distinct_pixels_max.max(distinct_pixels);
                if color.is_some() {
                    sample.color = color;
                }
                return;
            }
        }
        if self.rt_sample_count >= MAX_PIPELINE_RT_SAMPLE_PIPELINES {
            self.rt_omitted = self.rt_omitted.saturating_add(1);
            return;
        }
        self.rt_samples[self.rt_sample_count] = Some(PipelineRtSample {
            pipeline_id,
            nonzero_bytes_max: nonzero_bytes,
            distinct_pixels_max: distinct_pixels,
            color,
        });
        self.rt_sample_count += 1;
    }
}

static PIPELINE_CENSUS: OnceLock<Mutex<PipelineCensusLog>> = OnceLock::new();

fn pipeline_census_log() -> &'static Mutex<PipelineCensusLog> {
    PIPELINE_CENSUS.get_or_init(|| Mutex::new(PipelineCensusLog::default()))
}

/// Counts one prepared submission's work per pipeline (always on).
///
/// This is telemetry only: it never changes a draw, refusal or acceptance
/// decision. The scan is O(commands) with a bounded (32-row) ledger; a refused
/// submission is moved back out by [`note_refused_pipeline_work`]. The declared
/// shape is read at [`pipeline_census`] time, so no second registry is locked
/// here.
pub fn note_pipeline_work(commands: &[CommandV3]) {
    if commands.is_empty() {
        return;
    }
    apply_pipeline_work(commands, false);
}

/// Moves a refused submission's work back out of the per-pipeline census.
pub fn note_refused_pipeline_work(commands: &[CommandV3]) {
    if commands.is_empty() {
        return;
    }
    apply_pipeline_work(commands, true);
}

/// Records one post-draw RT sample for `pipeline_id`.
///
/// The bounded ledger keeps the cumulative maximum `nonzero_bytes` and
/// `distinct_pixels` per pipeline (at most
/// [`MAX_PIPELINE_RT_SAMPLE_PIPELINES`] pipelines) so Boot #49 can name the
/// pipeline whose draws produce pixels, including the geometry pipeline the
/// composition-only trace never sampled. It never changes a draw and never
/// allocates on the encode path: the row store is a fixed array.
pub fn note_pipeline_rt_sample(pipeline_id: u64, nonzero_bytes: u64, distinct_pixels: u32) {
    note_pipeline_rt_sample_color(pipeline_id, nonzero_bytes, distinct_pixels, None);
}

/// Records one post-draw RT sample together with its colour verdict.
///
/// Cycle 32: the bytes-only entry point above answers "is the attachment
/// non-zero"; this one also answers "what colour, how many pixels and how many
/// luma classes". A caller that has no pixel verdict passes `None`, and the
/// census row then publishes `rt_pixels_known: false` with `null` pixel fields
/// instead of an unmeasured zero.
pub fn note_pipeline_rt_sample_color(
    pipeline_id: u64,
    nonzero_bytes: u64,
    distinct_pixels: u32,
    color: Option<RtColorVerdict>,
) {
    if pipeline_id == 0 {
        return;
    }
    let mut log = pipeline_census_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    log.note_rt_sample(pipeline_id, nonzero_bytes, distinct_pixels, color);
}

fn apply_pipeline_work(commands: &[CommandV3], subtract: bool) {
    let mut log = pipeline_census_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut current = 0u64;
    // Cycle 31: the guest's declared blend state, tracked beside the census so
    // the fragment probe can publish the declaration the host compared the
    // encoded state against. `SetBlendState` is encoder state: it applies to
    // every later draw whatever pipeline is selected, so the run of draws one
    // declaration covers is flushed when the pair changes. A refused submission
    // subtracts work, not declarations, so the subtract pass records nothing.
    let mut blend: Option<FragmentBlendFactors> = None;
    let mut segment: Option<(u64, FragmentBlendFactors, u64)> = None;
    for command in commands {
        match command {
            CommandV3::SetGraphicsPipeline(selected) => {
                current = selected.pipeline_id;
                continue;
            }
            CommandV3::SetPipeline(selected) => {
                current = selected.pipeline_id;
                continue;
            }
            CommandV3::SetComputePipeline(selected) | CommandV3::SetMeshPipeline(selected) => {
                current = selected.pipeline_id;
                continue;
            }
            CommandV3::SetBlendState(state) => {
                if !subtract {
                    blend = FragmentBlendFactors::from_wire(state);
                }
                continue;
            }
            CommandV3::Draw(_)
            | CommandV3::DrawInstanced(_)
            | CommandV3::DrawIndexed(_)
            | CommandV3::DrawIndexedInstanced(_) => {
                if !subtract && let Some(factors) = blend {
                    match &mut segment {
                        Some((pipeline, seen, draws))
                            if *pipeline == current && *seen == factors =>
                        {
                            *draws = draws.saturating_add(1);
                        }
                        _ => {
                            flush_declared_blend(&mut segment);
                            segment = Some((current, factors, 1));
                        }
                    }
                }
            }
            _ => {}
        }
        let Some(delta) = PipelineDelta::for_command(command) else {
            continue;
        };
        log.apply(current, delta, subtract);
    }
    flush_declared_blend(&mut segment);
}

/// Records one declared-blend segment, if it names a pipeline.
fn flush_declared_blend(segment: &mut Option<(u64, FragmentBlendFactors, u64)>) {
    if let Some((pipeline_id, factors, draws)) = segment.take() {
        note_declared_blend(pipeline_id, factors, draws);
    }
}

/// The bounded per-pipeline census, merged with the always-on device censuses.
///
/// Draws, indexed draws and dispatches come from the wire scan; bound tables are
/// the wire tables minus the inert class; inert tables/constants and their
/// reasons come from the device-fed `descriptor_table_refusal_census` and
/// `root_argument_census`, which are keyed by pipeline id and independent of
/// the opt-in draw tracer. Entries are sorted by `pipeline_id`. Cycle 27 also
/// stamps each row with the shared numeric draw-probe row of that pipeline, read
/// from the one registry ([`crate::macos::draw_probe`]) and never re-derived.
pub fn pipeline_census() -> PipelineCensus {
    let (observed, omitted, scanned, rt_samples) = {
        let log = pipeline_census_log()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        (
            log.observed,
            log.omitted,
            log.entries.clone(),
            log.rt_samples[..log.rt_sample_count].to_vec(),
        )
    };
    let tables = descriptor_table_refusal_census();
    let roots = root_argument_census();
    // One snapshot of the shared probe, looked up per row: the census never
    // locks the probe once per pipeline and never builds a second registry.
    let probes = crate::macos::draw_probe::snapshot();
    let (stage_in_rows, stage_in_omitted) = stage_in_snapshot();
    let stage_in_registered = stage_in_rows.len() as u64;
    let (position_rows, position_omitted) = position_sources_snapshot();
    let position_registered = position_rows.len() as u64;
    let mut entries: Vec<PipelineCensusEntry> = scanned
        .into_iter()
        .map(|(pipeline_id, delta)| {
            let shape = pipeline_root_shape(pipeline_id);
            let reasons = inert_table_reasons(&tables, pipeline_id);
            let inert_tables = reasons
                .iter()
                .fold(0u64, |total, (_, count)| total.saturating_add(*count));
            let rt = rt_samples
                .iter()
                .flatten()
                .copied()
                .find(|sample| sample.pipeline_id == pipeline_id);
            PipelineCensusEntry {
                pipeline_id,
                draws: delta.draws,
                draw_indexed: delta.draw_indexed,
                dispatches: delta.dispatches,
                bound_tables: delta.wire_tables.saturating_sub(inert_tables),
                inert_tables,
                inert_table_reasons: reasons,
                inert_constants: inert_constants(&roots, pipeline_id),
                declared_tables: shape.map(|shape| shape.declared_tables),
                declared_constants: shape.map(|shape| shape.declared_constants),
                rt_nonzero_bytes_max: rt.map_or(0, |sample| sample.nonzero_bytes_max),
                distinct_pixels_max: rt.map_or(0, |sample| sample.distinct_pixels_max),
                rt_sampled: rt.is_some(),
                rt_color: rt.and_then(|sample| sample.color),
                probe: probes
                    .iter()
                    .find(|(id, _)| *id == pipeline_id)
                    .map(|(_, probe)| probe.clone()),
                stage_in: stage_in_rows
                    .iter()
                    .find(|row| row.pipeline_id == pipeline_id)
                    .copied(),
            }
        })
        .collect();
    entries.sort_by_key(|entry| entry.pipeline_id);
    PipelineCensus {
        observed,
        omitted,
        stage_in_omitted,
        stage_in_registered,
        position_sources: position_rows,
        position_sources_omitted: position_omitted,
        position_sources_registered: position_registered,
        entries,
    }
}

/// Inert-table counts of one pipeline, keyed by the fixed drop-reason words.
fn inert_table_reasons(
    census: &DescriptorTableRefusalCensus,
    pipeline_id: u64,
) -> Vec<(&'static str, u64)> {
    // The zero-table class: the bound signature declares no table at all.
    let no_declared_table = census
        .entries
        .iter()
        .filter(|entry| entry.key.pipeline_id == pipeline_id && entry.key.outcome == OUTCOME_INERT)
        .fold(0u64, |total, entry| total.saturating_add(entry.count));
    // The mixed-table classes name their early return through the binding-drop
    // census, which carries the fixed reason word.
    let mut counts: Vec<(&'static str, u64)> = Vec::new();
    let mut add = |reason: &'static str, count: u64| {
        if count == 0 {
            return;
        }
        if let Some(entry) = counts.iter_mut().find(|(known, _)| *known == reason) {
            entry.1 = entry.1.saturating_add(count);
        } else {
            counts.push((reason, count));
        }
    };
    add(DROP_NO_DECLARED_TABLE, no_declared_table);
    for reason in [DROP_NO_DECLARED_SLOT, DROP_DECLARED_KIND_REJECTS_PARTITIONS] {
        let count = census
            .binding_drops
            .iter()
            .filter(|entry| entry.key.pipeline_id == pipeline_id && entry.key.reason == reason)
            .fold(0u64, |total, entry| total.saturating_add(entry.count));
        add(reason, count);
    }
    counts.sort_by(|left, right| left.0.cmp(right.0));
    counts
}

/// Inert root-constants writes of one pipeline from the device-fed census.
fn inert_constants(census: &RootArgumentCensus, pipeline_id: u64) -> u64 {
    census
        .entries
        .iter()
        .filter(|entry| entry.key.pipeline_id == pipeline_id && entry.key.outcome == OUTCOME_INERT)
        .fold(0u64, |total, entry| total.saturating_add(entry.count))
}

/// Clears the per-pipeline census. Test-only seam, also used by [`reset`].
#[doc(hidden)]
pub fn reset_pipeline_census() {
    let mut log = pipeline_census_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = PipelineCensusLog::default();
}

/// Cycle 28: the bounded verdict aggregate as `telemetry.json` members.
///
/// The host binary interpolates these next to the flat `render_output` object,
/// so a boot reads `rt_nonzero_bytes_max`, the armed-draw count and the passed
/// sample total without walking `pipeline_census` itself. It is read once, when
/// telemetry is written (never on an encode path), and it arms nothing.
pub fn pipeline_verdict_fields() -> String {
    pipeline_census().verdict().json_members()
}

/// Process-wide bounded detail log. Only written while [`enabled`] is true.
#[derive(Default)]
struct WorkTraceLog {
    indexed: Vec<IndexedDrawDetail>,
    dispatches: Vec<DispatchDetail>,
    clears: Vec<ClearDetail>,
    /// Cycle 26: the dedicated indexed-probe budget, independent of
    /// [`MAX_TRACED_DETAILS`]. This is what Boot #47 emptied: the general row
    /// cap was consumed by non-indexed draws before any `DrawIndexed` fired.
    probe: Vec<IndexedDrawDetail>,
    /// Indexed draws past [`MAX_INDEXED_PROBE_DRAWS`], counted exactly.
    probe_omitted: u64,
    indexed_dropped: u64,
    dispatches_dropped: u64,
    clears_dropped: u64,
    /// Indexed draws a refused submission carried. This is a single counter,
    /// not another bounded row list: the boot only needs the count.
    refused_indexed: u64,
    /// Non-indexed draw commands prepared (`Draw`/`DrawInstanced`).
    draws_prepared: u64,
    /// Indexed draw commands prepared (`DrawIndexed*`).
    draws_indexed_prepared: u64,
    /// Every draw command a refused submission carried.
    refused_draws: u64,
    /// Draw commands that named no pipeline selection in their submission.
    draws_without_pipeline: u64,
    /// Live prepared-draw count per pipeline id, first-seen order, bounded by
    /// [`MAX_EVIDENCE_PIPELINES`]. A refused submission decrements the ids it
    /// prepared, so `unique_pipelines_drawn` counts draws that survived.
    pipelines: Vec<(u64, u64)>,
    /// Draws whose pipeline id did not fit [`MAX_EVIDENCE_PIPELINES`].
    draws_pipeline_not_retained: u64,
}

impl WorkTraceLog {
    /// Records the draw commands of one prepared submission and the pipeline
    /// each one names.
    fn note_prepared_draws(&mut self, commands: &[CommandV3]) {
        visit_draws(commands, |pipeline, indexed| {
            if indexed {
                self.draws_indexed_prepared = self.draws_indexed_prepared.saturating_add(1);
            } else {
                self.draws_prepared = self.draws_prepared.saturating_add(1);
            }
            match pipeline {
                Some(pipeline_id) => self.add_pipeline(pipeline_id),
                None => {
                    self.draws_without_pipeline = self.draws_without_pipeline.saturating_add(1);
                }
            }
        });
    }

    /// Drops the draw commands of a refused submission back out of the
    /// prepared counts, so they never read as encoded.
    fn note_refused_draws(&mut self, commands: &[CommandV3]) {
        visit_draws(commands, |pipeline, indexed| {
            self.refused_draws = self.refused_draws.saturating_add(1);
            if indexed {
                self.refused_indexed = self.refused_indexed.saturating_add(1);
            }
            if let Some(pipeline_id) = pipeline {
                self.remove_pipeline(pipeline_id);
            }
        });
    }

    fn add_pipeline(&mut self, pipeline_id: u64) {
        if let Some(entry) = self
            .pipelines
            .iter_mut()
            .find(|(candidate, _)| *candidate == pipeline_id)
        {
            entry.1 = entry.1.saturating_add(1);
        } else if self.pipelines.len() < MAX_EVIDENCE_PIPELINES {
            self.pipelines.push((pipeline_id, 1));
        } else {
            self.draws_pipeline_not_retained = self.draws_pipeline_not_retained.saturating_add(1);
        }
    }

    fn remove_pipeline(&mut self, pipeline_id: u64) {
        if let Some(entry) = self
            .pipelines
            .iter_mut()
            .find(|(candidate, _)| *candidate == pipeline_id)
        {
            entry.1 = entry.1.saturating_sub(1);
        }
    }

    /// Retains one draft under its family cap and returns its log line.
    fn push(&mut self, draft: WorkDraft) -> Option<String> {
        match draft {
            WorkDraft::Indexed(mut detail) => {
                // Cycle 26: the probe owns a separate budget, so an indexed
                // draw is captured even when the general row list is already
                // full. The general list keeps its old [`MAX_TRACED_DETAILS`]
                // meaning and counts the overflow as before.
                let mut line = None;
                if self.probe.len() < MAX_INDEXED_PROBE_DRAWS {
                    detail.ordinal = self.probe.len() as u32 + 1;
                    line = Some(detail.line());
                    self.probe.push(detail);
                } else {
                    self.probe_omitted = self.probe_omitted.saturating_add(1);
                }
                if self.indexed.len() < MAX_TRACED_DETAILS {
                    detail.ordinal = self.indexed.len() as u32 + 1;
                    line.get_or_insert_with(|| detail.line());
                    self.indexed.push(detail);
                } else {
                    self.indexed_dropped = self.indexed_dropped.saturating_add(1);
                }
                line
            }
            WorkDraft::Dispatch(mut detail) => {
                if self.dispatches.len() >= MAX_TRACED_DETAILS {
                    self.dispatches_dropped = self.dispatches_dropped.saturating_add(1);
                    return None;
                }
                detail.ordinal = self.dispatches.len() as u32 + 1;
                let line = detail.line();
                self.dispatches.push(detail);
                Some(line)
            }
            WorkDraft::Clear(mut detail) => {
                if self.clears.len() >= MAX_TRACED_DETAILS {
                    self.clears_dropped = self.clears_dropped.saturating_add(1);
                    return None;
                }
                detail.ordinal = self.clears.len() as u32 + 1;
                let line = detail.line();
                self.clears.push(detail);
                Some(line)
            }
        }
    }

    fn evidence(&self) -> WorkTraceEvidence {
        let clears_pass_load = self
            .clears
            .iter()
            .filter(|clear| clear.folded == CLEAR_FOLD_PASS_LOAD)
            .count() as u64;
        WorkTraceEvidence {
            indexed_traced: self.indexed.len() as u64,
            indexed_dropped: self.indexed_dropped,
            dispatches_traced: self.dispatches.len() as u64,
            dispatches_dropped: self.dispatches_dropped,
            clears_traced: self.clears.len() as u64,
            clears_dropped: self.clears_dropped,
            refused_indexed: self.refused_indexed,
            clears_pass_load,
            clears_folded: self.clears.len() as u64 - clears_pass_load,
            draws_prepared: self.draws_prepared,
            draw_indexed_prepared: self.draws_indexed_prepared,
            draws_encoded: self.draws_prepared.saturating_sub(self.refused_draws),
            draw_indexed_encoded: self
                .draws_indexed_prepared
                .saturating_sub(self.refused_indexed),
            refused_draws: self.refused_draws,
            draws_without_pipeline: self.draws_without_pipeline,
            unique_pipelines_drawn: self.pipelines.iter().filter(|(_, live)| *live > 0).count()
                as u64,
            draws_pipeline_not_retained: self.draws_pipeline_not_retained,
            rt_nonzero_bytes: 0,
            distinct_pixels_after_draws: 0,
            sampled_textures_zero: 0,
            indexed_draws: self.indexed.clone(),
            indexed_probe: IndexedProbeEvidence {
                rt: IndexedRtEvidence::default(),
                draws: self.probe.clone(),
                omitted: self.probe_omitted,
            },
            dispatches: self.dispatches.clone(),
            clears: self.clears.clone(),
        }
    }
}

static WORK_TRACE: OnceLock<Mutex<WorkTraceLog>> = OnceLock::new();

fn work_trace() -> &'static Mutex<WorkTraceLog> {
    WORK_TRACE.get_or_init(|| Mutex::new(WorkTraceLog::default()))
}

/// Visits every draw command of one submission with the pipeline it names.
///
/// The selected pipeline is whatever `SetGraphicsPipeline`/`SetPipeline` most
/// recently named; `SetMeshPipeline` clears it because a mesh dispatch is not a
/// draw. `None` means the submission carried no selection before the draw (the
/// planner requires one, so this names a malformed list rather than guessing).
fn visit_draws(commands: &[CommandV3], mut visit: impl FnMut(Option<u64>, bool)) {
    let mut pipeline: Option<u64> = None;
    for command in commands {
        match command {
            CommandV3::SetGraphicsPipeline(selected) => {
                pipeline = Some(selected.pipeline_id);
            }
            CommandV3::SetPipeline(selected) => {
                pipeline = Some(selected.pipeline_id);
            }
            CommandV3::SetMeshPipeline(_) => pipeline = None,
            CommandV3::Draw(_) | CommandV3::DrawInstanced(_) => visit(pipeline, false),
            CommandV3::DrawIndexed(_) | CommandV3::DrawIndexedInstanced(_) => {
                visit(pipeline, true);
            }
            _ => {}
        }
    }
}

/// Builds one indexed-draw row from the scan's current bindings.
///
/// The probe reads at most [`MAX_BUFFER_PROBE_BYTES`] of the vertex window at
/// the binding offset, and of the index window at `offset + first_index *
/// stride` so an all-zero index range is named at the location the draw reads.
fn indexed_draw_detail(
    bindings: &DrawBindings,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    root: RootArgumentEvidence,
    probe: &mut dyn FnMut(u64, u32, u64, u64) -> Option<BufferByteProbe>,
) -> IndexedDrawDetail {
    let element_bytes = bindings.index_format.map_or(0, |format| format.1);
    let vertex_buffer = match bindings.vertex_binding {
        Some((slot, binding)) => {
            let probed = probe(
                binding.allocation_id,
                binding.generation,
                binding.offset,
                binding.length.min(MAX_BUFFER_PROBE_BYTES),
            );
            IndexedBufferDetail {
                present: true,
                slot,
                allocation_id: binding.allocation_id,
                generation: binding.generation,
                offset: binding.offset,
                length: binding.length,
                stride: binding.stride,
                probe: probed,
            }
        }
        None => IndexedBufferDetail::default(),
    };
    let index_buffer = match bindings.index_binding {
        Some(binding) => {
            let delta = u64::from(first_index).saturating_mul(u64::from(element_bytes));
            let probe_offset = binding.offset.saturating_add(delta);
            let remaining = binding.length.saturating_sub(delta);
            let probed = if remaining == 0 {
                None
            } else {
                probe(
                    binding.allocation_id,
                    binding.generation,
                    probe_offset,
                    remaining.min(MAX_BUFFER_PROBE_BYTES),
                )
            };
            IndexedBufferDetail {
                present: true,
                slot: 0,
                allocation_id: binding.allocation_id,
                generation: binding.generation,
                offset: binding.offset,
                length: binding.length,
                stride: element_bytes,
                probe: probed,
            }
        }
        None => IndexedBufferDetail::default(),
    };
    IndexedDrawDetail {
        ordinal: 0,
        index_count,
        instance_count,
        first_index,
        base_vertex,
        first_instance,
        index_format: bindings
            .index_format
            .map_or(INDEX_FORMAT_NONE, |format| format.0),
        index_element_bytes: element_bytes,
        pipeline_id: bindings.pipeline_id,
        index_stride: element_bytes,
        vertex_buffer,
        index_buffer,
        viewport: bindings.viewport,
        scissor: bindings.scissor,
        clear_color: bindings.clear_color,
        rt_is_swapchain: bindings.rt_is_swapchain,
        bound_tables: bindings
            .tables_seen
            .saturating_sub(bindings.inert_tables_seen),
        inert_tables: bindings.inert_tables_seen,
        inert_constants: bindings.inert_constants_seen,
        root,
    }
}

/// The plan/command ABI evidence one indexed draw publishes.
///
/// `root_command` is the last wire root command before the draw in the same
/// submission (`(wire slot, argument kind the command consumes)`) and `plan` is
/// the submission's root-argument plan, when it carried one. `shape_of` reads
/// the declared shape registration recorded for the bound pipeline id.
fn root_argument_evidence(
    pipeline_id: u64,
    root_command: Option<(u16, PlanArgumentKind)>,
    plan: Option<&RootParameterPlan>,
    shape_of: &dyn Fn(u64) -> Option<PipelineRootShape>,
) -> RootArgumentEvidence {
    let declared = shape_of(pipeline_id);
    let Some((slot, command_kind)) = root_command else {
        return RootArgumentEvidence {
            declared,
            ..RootArgumentEvidence::default()
        };
    };
    let plan_entry_kind = plan
        .and_then(|plan| plan.entry(slot))
        .map(|entry| entry.kind);
    let (plan_kind, plan_match) = match plan_entry_kind {
        None => (PLAN_KIND_NONE, PLAN_MATCH_NONE),
        Some(kind) if kind == command_kind => (plan_kind_word(kind), PLAN_MATCH_MATCH),
        Some(kind) => (plan_kind_word(kind), PLAN_MATCH_MISMATCH),
    };
    RootArgumentEvidence {
        declared,
        plan_kind,
        root_command_kind: plan_kind_word(command_kind),
        plan_match,
    }
}

/// The pure scan of one submission's wire commands into detail drafts.
///
/// It mirrors the planner's documented clear contract: a `BeginRenderPass`
/// load action of `Clear` is the pass-load clear, while an explicit
/// `ClearRenderTargetView`/`ClearDepthStencilView` inside the pass is folded
/// into a continuation sub-pass. Adjacent clears merge into one continuation,
/// so only the first one of a group starts it. The scan allocates one draft per
/// recognised work command; the published log is what is bounded.
///
/// `probe` is the bounded nonzero-byte probe for a bound buffer range. It may be
/// called only for an indexed draw's first bound vertex buffer and its index
/// buffer, and only with a window of at most [`MAX_BUFFER_PROBE_BYTES`]. The
/// host passes a probe over its session mappings; a pure caller passes a
/// closure returning `None`, and the rows then publish `probe_available: false`.
fn submission_work_drafts(commands: &[CommandV3]) -> Vec<WorkDraft> {
    submission_work_drafts_probed(commands, None, &mut |_, _, _, _| None, &|_| None, &|_| {
        false
    })
}

/// [`submission_work_drafts`] with a per-buffer nonzero-byte probe, the
/// submission's root-argument plan and a declared-shape lookup.
fn submission_work_drafts_probed(
    commands: &[CommandV3],
    plan: Option<&RootParameterPlan>,
    probe: &mut dyn FnMut(u64, u32, u64, u64) -> Option<BufferByteProbe>,
    shape_of: &dyn Fn(u64) -> Option<PipelineRootShape>,
    is_surface: &dyn Fn(u64) -> bool,
) -> Vec<WorkDraft> {
    let mut drafts = Vec::new();
    let mut bindings = DrawBindings::default();
    // Cycle 25: the last wire root argument before the current draw, as
    // `(wire slot, argument kind the command consumes)`. Root arguments persist
    // until overwritten, so a draw publishes the identity the guest bound last.
    let mut root_command: Option<(u16, PlanArgumentKind)> = None;
    let mut clear_group_open = false;
    for command in commands {
        match command {
            CommandV3::SetRootConstants(constants) => {
                root_command = Some((constants.slot, PlanArgumentKind::Constants));
                if bindings.declared_constants == Some(0) {
                    bindings.inert_constants_seen = bindings.inert_constants_seen.saturating_add(1);
                }
                clear_group_open = false;
            }
            CommandV3::SetRootBufferView(view) => {
                root_command = Some((view.slot, PlanArgumentKind::RootView));
                clear_group_open = false;
            }
            CommandV3::SetDescriptorTable(table) => {
                let kind = match table.kind {
                    DescriptorKind::Sampler => PlanArgumentKind::SamplerTable,
                    _ => PlanArgumentKind::DescriptorTable,
                };
                root_command = Some((table.set, kind));
                bindings.tables_seen = bindings.tables_seen.saturating_add(1);
                if bindings.declared_tables == Some(0) {
                    bindings.inert_tables_seen = bindings.inert_tables_seen.saturating_add(1);
                }
                clear_group_open = false;
            }
            CommandV3::SetGraphicsPipeline(selected) => {
                bindings.select_pipeline(selected.pipeline_id, shape_of(selected.pipeline_id));
                clear_group_open = false;
            }
            CommandV3::SetPipeline(selected) => {
                bindings.select_pipeline(selected.pipeline_id, shape_of(selected.pipeline_id));
                clear_group_open = false;
            }
            CommandV3::SetComputePipeline(_) | CommandV3::SetMeshPipeline(_) => {
                // Neither selects a graphics pipeline, so a later indexed draw
                // belongs to no pipeline of its own.
                bindings.select_pipeline(0, None);
                clear_group_open = false;
            }
            CommandV3::SetVertexBuffers(set) => {
                bindings.vertex_binding =
                    set.buffers.first().map(|buffer| (set.start_slot, *buffer));
                clear_group_open = false;
            }
            CommandV3::SetIndexBuffer(binding) => {
                bindings.index_format = Some(match binding.format {
                    IndexFormat::Uint16 => (INDEX_FORMAT_UINT16, 2),
                    IndexFormat::Uint32 => (INDEX_FORMAT_UINT32, 4),
                });
                bindings.index_binding = Some(*binding);
                clear_group_open = false;
            }
            CommandV3::SetViewport(viewport) => {
                bindings.viewport = Some([viewport.x, viewport.y, viewport.width, viewport.height]);
                clear_group_open = false;
            }
            CommandV3::SetScissor(scissor) => {
                bindings.scissor = Some([scissor.x, scissor.y, scissor.width, scissor.height]);
                clear_group_open = false;
            }
            CommandV3::DrawIndexed(draw) => {
                let root =
                    root_argument_evidence(bindings.pipeline_id, root_command, plan, shape_of);
                drafts.push(WorkDraft::Indexed(indexed_draw_detail(
                    &bindings,
                    draw.index_count,
                    draw.instance_count,
                    draw.start_index,
                    draw.base_vertex,
                    draw.start_instance,
                    root,
                    probe,
                )))
            }
            CommandV3::DrawIndexedInstanced(draw) => {
                let root =
                    root_argument_evidence(bindings.pipeline_id, root_command, plan, shape_of);
                drafts.push(WorkDraft::Indexed(indexed_draw_detail(
                    &bindings,
                    draw.index_count_per_instance,
                    draw.instance_count,
                    draw.start_index,
                    draw.base_vertex,
                    draw.start_instance,
                    root,
                    probe,
                )))
            }
            CommandV3::Dispatch1d(dispatch) => drafts.push(WorkDraft::Dispatch(DispatchDetail {
                ordinal: 0,
                mode: DISPATCH_MODE_THREADS,
                group_counts: [0, 0, 0],
                threads_per_group: [dispatch.threads_per_group, 1, 1],
                total_threads: u64::from(dispatch.threads),
            })),
            CommandV3::Dispatch3d(dispatch) => drafts.push(WorkDraft::Dispatch(DispatchDetail {
                ordinal: 0,
                mode: DISPATCH_MODE_GROUPS,
                group_counts: dispatch.group_counts,
                threads_per_group: dispatch.threads_per_group,
                total_threads: dispatch.checked_total_threads().unwrap_or(0),
            })),
            CommandV3::BeginRenderPass(pass) => {
                // Cycle 26: the pass the following draws encode into. The first
                // colour attachment names the RT; its load action names whether
                // the draws started from a clear or from previous contents.
                bindings.clear_color = pass
                    .colors
                    .first()
                    .filter(|color| color.load == LoadOp::Clear)
                    .map(|color| color.clear_color);
                bindings.rt_is_swapchain = pass
                    .colors
                    .first()
                    .map(|color| is_surface(color.allocation_id));
                for (slot, color) in pass.colors.iter().enumerate() {
                    if color.load == LoadOp::Clear {
                        drafts.push(WorkDraft::Clear(ClearDetail {
                            ordinal: 0,
                            kind: CLEAR_KIND_COLOR,
                            slot: u16::try_from(slot).unwrap_or(u16::MAX),
                            plane: CLEAR_PLANE_COLOR,
                            full: true,
                            rect: None,
                            folded: CLEAR_FOLD_PASS_LOAD,
                            merged_with_previous: false,
                            depth: None,
                            stencil: None,
                            color: [
                                color.clear_color[0] as f32,
                                color.clear_color[1] as f32,
                                color.clear_color[2] as f32,
                                color.clear_color[3] as f32,
                            ],
                        }));
                    }
                }
                if let Some(depth) = &pass.depth_stencil {
                    if depth.depth_load == LoadOp::Clear {
                        drafts.push(WorkDraft::Clear(ClearDetail {
                            ordinal: 0,
                            kind: CLEAR_KIND_DEPTH_STENCIL,
                            slot: u16::MAX,
                            plane: CLEAR_PLANE_DEPTH,
                            full: true,
                            rect: None,
                            folded: CLEAR_FOLD_PASS_LOAD,
                            merged_with_previous: false,
                            depth: Some(depth.clear_depth),
                            stencil: None,
                            color: [0.0; 4],
                        }));
                    }
                    if depth.stencil_load == LoadOp::Clear {
                        drafts.push(WorkDraft::Clear(ClearDetail {
                            ordinal: 0,
                            kind: CLEAR_KIND_DEPTH_STENCIL,
                            slot: u16::MAX,
                            plane: CLEAR_PLANE_STENCIL,
                            full: true,
                            rect: None,
                            folded: CLEAR_FOLD_PASS_LOAD,
                            merged_with_previous: false,
                            depth: None,
                            stencil: Some(depth.clear_stencil),
                            color: [0.0; 4],
                        }));
                    }
                }
                clear_group_open = false;
            }
            CommandV3::ClearRenderTargetView(clear) => {
                drafts.push(WorkDraft::Clear(ClearDetail {
                    ordinal: 0,
                    kind: CLEAR_KIND_COLOR,
                    slot: clear.slot,
                    plane: CLEAR_PLANE_COLOR,
                    full: clear.rect.is_none(),
                    rect: clear
                        .rect
                        .map(|rect| [rect.x, rect.y, rect.width, rect.height]),
                    folded: CLEAR_FOLD_CONTINUATION,
                    merged_with_previous: clear_group_open,
                    depth: None,
                    stencil: None,
                    color: clear.color,
                }));
                clear_group_open = true;
            }
            CommandV3::ClearDepthStencilView(clear) => {
                let merged = clear_group_open;
                if let Some(depth) = clear.depth {
                    drafts.push(WorkDraft::Clear(ClearDetail {
                        ordinal: 0,
                        kind: CLEAR_KIND_DEPTH_STENCIL,
                        slot: u16::MAX,
                        plane: CLEAR_PLANE_DEPTH,
                        full: clear.rect.is_none(),
                        rect: clear
                            .rect
                            .map(|rect| [rect.x, rect.y, rect.width, rect.height]),
                        folded: CLEAR_FOLD_CONTINUATION,
                        merged_with_previous: merged,
                        depth: Some(depth),
                        stencil: None,
                        color: [0.0; 4],
                    }));
                }
                if let Some(stencil) = clear.stencil {
                    drafts.push(WorkDraft::Clear(ClearDetail {
                        ordinal: 0,
                        kind: CLEAR_KIND_DEPTH_STENCIL,
                        slot: u16::MAX,
                        plane: CLEAR_PLANE_STENCIL,
                        full: clear.rect.is_none(),
                        rect: clear
                            .rect
                            .map(|rect| [rect.x, rect.y, rect.width, rect.height]),
                        folded: CLEAR_FOLD_CONTINUATION,
                        merged_with_previous: merged,
                        depth: None,
                        stencil: Some(stencil),
                        color: [0.0; 4],
                    }));
                }
                clear_group_open = true;
            }
            CommandV3::EndRenderPass => {
                bindings.clear_color = None;
                bindings.rt_is_swapchain = None;
                clear_group_open = false;
            }
            _ => clear_group_open = false,
        }
    }
    drafts
}

/// Records the indexed draws, dispatches and clears of one prepared submission.
///
/// A no-op unless `VICTORY_METAL_DRAW_TRACE` armed the tracer. Every line is
/// written to stderr the host log already carries; the retained detail is
/// bounded per family by [`MAX_TRACED_DETAILS`]. The parameters are the wire
/// values the executor is about to receive, so a boot can name the exact index
/// range, threadgroup or clear value that a refusal or a black frame involved.
///
/// The same scan also counts every draw and the pipeline it names, which is
/// what publishes `draws_encoded`, `draw_indexed_encoded` and
/// `unique_pipelines_drawn`; [`note_refused_work`] moves a refused
/// submission's draws back out of the encoded counts.
pub fn note_submission_work(commands: &[CommandV3]) {
    if commands.is_empty() || !work_details_enabled() {
        return;
    }
    let drafts = submission_work_drafts(commands);
    record_work_drafts(commands, drafts);
}

/// [`note_submission_work`] with a bounded nonzero-byte probe for the first
/// vertex buffer and the index buffer of each indexed draw.
///
/// The host passes its session-mapping probe so a uniform frame can name
/// `zero_vertices`/`zero_indices`; a caller without mappings passes a closure
/// returning `None` and the rows publish `probe_available: false`. The probe is
/// called at most twice per indexed draw and never receives a window larger than
/// [`MAX_BUFFER_PROBE_BYTES`]. Only a nonzero count is derived, never contents.
pub fn note_submission_work_with_probe(
    commands: &[CommandV3],
    probe: &mut dyn FnMut(u64, u32, u64, u64) -> Option<BufferByteProbe>,
) {
    if commands.is_empty() || !work_details_enabled() {
        return;
    }
    let drafts = submission_work_drafts_probed(commands, None, probe, &|_| None, &|_| false);
    record_work_drafts(commands, drafts);
}

/// [`note_submission_work_with_probe`] with the submission's root-argument plan.
///
/// The plan is the guest's record of what each wire root slot feeds, so an
/// indexed draw can publish its own slot's plan kind and whether that kind
/// matches the wire command kind bound last - the pair that decides whether the
/// bound signature can express the draw's root argument. Declared counts are
/// read from the bounded shape registry registration recorded
/// ([`note_pipeline_root_shape`]); a pipeline whose shape was never recorded
/// publishes `declared_root_known: false` rather than a fabricated zero.
pub fn note_submission_work_with_probe_and_plan(
    commands: &[CommandV3],
    plan: Option<&RootParameterPlan>,
    probe: &mut dyn FnMut(u64, u32, u64, u64) -> Option<BufferByteProbe>,
) {
    note_submission_work_with_probe_plan_and_surfaces(commands, plan, probe, &|_| false);
}

/// [`note_submission_work_with_probe_and_plan`] with the surface predicate.
///
/// `is_surface` answers whether a wire texture id is a registered present
/// surface, so an indexed draw's pass can publish `rt_is_swapchain` from the
/// attachment the guest actually named instead of guessing from a handle.
/// The host passes its surface table; a pure caller passes `false` and the row
/// publishes `null`.
pub fn note_submission_work_with_probe_plan_and_surfaces(
    commands: &[CommandV3],
    plan: Option<&RootParameterPlan>,
    probe: &mut dyn FnMut(u64, u32, u64, u64) -> Option<BufferByteProbe>,
    is_surface: &dyn Fn(u64) -> bool,
) {
    if commands.is_empty() || !work_details_enabled() {
        return;
    }
    let drafts =
        submission_work_drafts_probed(commands, plan, probe, &pipeline_root_shape, is_surface);
    record_work_drafts(commands, drafts);
}

/// Retains and prints one submission's drafts under the bounded log.
fn record_work_drafts(commands: &[CommandV3], drafts: Vec<WorkDraft>) {
    let lines = {
        let mut log = work_trace()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // Count the draws and their pipelines even when no detail row was
        // retained, so `draws_encoded`/`draw_indexed_encoded` stay exact past
        // the row cap.
        log.note_prepared_draws(commands);
        drafts
            .into_iter()
            .filter_map(|draft| log.push(draft))
            .collect::<Vec<_>>()
    };
    for line in lines {
        eprintln!("{line}");
    }
}

/// Records the draws a *refused* submission carried.
///
/// The bounded detail log keeps rows in the order work was prepared; this adds
/// only counts so the boot can say whether a refused frame contained draw or
/// indexed geometry even after the [`MAX_TRACED_DETAILS`] row cap, and so a
/// refused draw is never folded into `draws_encoded`/`draw_indexed_encoded`. The
/// per-pipeline census is always on, so its decrement runs whether or not the
/// tracer is armed; the detail log itself stays a no-op while it is off and is
/// never part of the row budget, so it cannot grow memory.
pub fn note_refused_work(commands: &[CommandV3]) {
    if commands.is_empty() {
        return;
    }
    note_refused_pipeline_work(commands);
    if !work_details_enabled() {
        return;
    }
    let mut log = work_trace()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    log.note_refused_draws(commands);
}

/// The bounded indexed/dispatch/clear detail; empty while the tracer is off.
///
/// The RT/texture members are read from the device tracer's own log, so the
/// six indexed-draw readiness counters are all published from one value even
/// on a submission with zero draws (all zero, still parseable).
pub fn work_trace_evidence() -> WorkTraceEvidence {
    if !work_details_enabled() {
        return WorkTraceEvidence::default();
    }
    let mut evidence = work_trace()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .evidence();
    let report = report();
    evidence.rt_nonzero_bytes = report.last_offscreen_nonzero_bytes;
    evidence.distinct_pixels_after_draws = report.last_offscreen_distinct_pixels;
    evidence.sampled_textures_zero = sampled_texture_evidence().class_zero;
    evidence.indexed_probe.rt = match last_target() {
        Some(target) => IndexedRtEvidence {
            known: true,
            width: target.width,
            height: target.height,
            format: target.format,
            is_swapchain: target.swapchain,
            nonzero_bytes: evidence.rt_nonzero_bytes,
            distinct_pixels_after_draws: evidence.distinct_pixels_after_draws,
        },
        None => IndexedRtEvidence::default(),
    };
    evidence
}

/// Clears the bounded work-detail log. Test-only seam, also used by [`reset`].
#[doc(hidden)]
pub fn reset_work_trace() {
    let mut log = work_trace()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = WorkTraceLog::default();
}

/// Bounded per-process tracer state.
#[derive(Default)]
pub struct TraceState {
    /// Traced calls, in encode order.
    pub records: Vec<DrawRecord>,
    /// Passes offered to the sampler so far.
    pub passes: u32,
    /// Passes whose pixels were sampled.
    pub sampled_passes: u32,
    /// Draws/dispatches recorded since the last sampling decision. A pass with
    /// zero pending draws is never sampled.
    pub pending_draws: u32,
    /// Pending draws the last sampled pass carried.
    pub last_pass_draws: u32,
    /// Attachment of the most recent record, published with the pass line.
    pub last_target: Option<TraceTarget>,
    /// ADR-069: texture handles used as attachments by any pass of the current
    /// submission, so a bound sample can report `sampled-is-pass-target`.
    submission_targets: Vec<usize>,
    /// ADR-069: first fragment textures of the current submission queued for a
    /// bounded readback after commit (`<= MAX_TEXTURE_SAMPLES_PER_SUBMISSION`).
    pending_texture_samples: Vec<PendingTextureSample>,
    /// ADR-069: submissions whose fragment textures were read back.
    texture_submissions: u32,
}

impl TraceState {
    /// Whether [`MAX_TRACED_WORK`] calls were already described.
    pub fn saturated(&self) -> bool {
        self.records.len() >= MAX_TRACED_WORK
    }

    /// ADR-069: starts a submission with the attachment handles it renders into.
    ///
    /// Called once per prepared submission before any draw is described, so a
    /// bound fragment texture can be flagged as a render target of the same
    /// submission. The pending readback queue is cleared here; a submission
    /// whose encode fails never publishes a stale sample.
    pub fn begin_submission(&mut self, targets: Vec<usize>) {
        self.submission_targets = targets;
        self.pending_texture_samples.clear();
    }

    /// Whether `texture` is a render target of the current submission.
    pub fn is_pass_target(&self, texture: usize) -> bool {
        self.submission_targets.contains(&texture)
    }

    /// ADR-069: takes the queued texture readbacks, respecting the process cap.
    ///
    /// A submission is counted only once its textures are actually about to be
    /// read. Past [`MAX_TEXTURE_SAMPLE_SUBMISSIONS`] the queue is dropped so a
    /// long boot never pays an unbounded number of readbacks.
    pub fn take_texture_samples_for_readback(&mut self) -> Vec<PendingTextureSample> {
        let mut pending = std::mem::take(&mut self.pending_texture_samples);
        // Defensive: the queue is filled two-at-a-time, but the cap is enforced
        // here too so no caller can widen the readback cost.
        pending.truncate(MAX_TEXTURE_SAMPLES_PER_SUBMISSION);
        if pending.is_empty() || self.texture_submissions >= MAX_TEXTURE_SAMPLE_SUBMISSIONS {
            return Vec::new();
        }
        self.texture_submissions = self.texture_submissions.saturating_add(1);
        pending
    }

    /// Appends and formats one record when the process still traces.
    pub fn record(&mut self, record: DrawRecord) -> Option<String> {
        if self.saturated() {
            return None;
        }
        let line = record.line();
        let bindings = record.texture_bindings;
        let pipeline_id = record.pipeline_id;
        self.records.push(record);
        self.pending_draws = self.pending_draws.saturating_add(1);
        self.last_target = record.target;
        if enabled() {
            let mut ordinals = [0u32; MAX_TEXTURE_BINDINGS];
            with_log(|log| {
                log.records_described = log.records_described.saturating_add(1);
                log.last_record = Some(record);
                // ADR-068: a described draw is a draw target even when its pass
                // is never sampled (the record bound saturated first).
                if let Some(target) = record.target {
                    log.rts.note_draw_target(target);
                }
                // ADR-069: the first-ten line trace still names its own
                // bindings, but only up to a reserved slice of the list so the
                // heavy-pipeline sampler keeps room for the world.
                ordinals = log.sampled_textures.note_draw(
                    pipeline_id,
                    0,
                    &bindings,
                    MAX_TRACE_BINDINGS,
                );
            });
            // Queue the first distinct textures of this submission for a bounded
            // readback. The ordinal addresses the entry published above.
            for (index, binding) in bindings.as_slice().iter().enumerate() {
                if self.pending_texture_samples.len() >= MAX_TEXTURE_SAMPLES_PER_SUBMISSION {
                    break;
                }
                if self
                    .pending_texture_samples
                    .iter()
                    .any(|sample| sample.texture == binding.texture)
                {
                    continue;
                }
                let ordinal = ordinals[index];
                if ordinal == 0 {
                    continue;
                }
                self.pending_texture_samples.push(PendingTextureSample {
                    ordinal,
                    texture: binding.texture,
                    format: binding.format,
                    width: binding.width,
                    height: binding.height,
                    sampled_is_pass_target: binding.sampled_is_pass_target,
                });
            }
        }
        Some(line)
    }

    /// ADR-069: publishes a draw's fragment textures only when its pipeline is
    /// one of the heavy ones, and queues them for the bounded readback.
    ///
    /// This runs for every encoded draw, including the ones past the
    /// first-ten line record, so the evidence names the pipelines that draw the
    /// frame rather than whichever ten draws arrived first.
    pub fn note_sampled_textures(
        &mut self,
        pipeline_id: u64,
        bindings: &TextureBindingList,
    ) {
        if !enabled() {
            return;
        }
        let ordinals =
            with_log(|log| log.sampled_textures.note_weighted_draw(pipeline_id, bindings));
        for (index, binding) in bindings.as_slice().iter().enumerate() {
            if self.pending_texture_samples.len() >= MAX_TEXTURE_SAMPLES_PER_SUBMISSION {
                break;
            }
            if self
                .pending_texture_samples
                .iter()
                .any(|sample| sample.texture == binding.texture)
            {
                continue;
            }
            let ordinal = ordinals[index];
            if ordinal == 0 {
                continue;
            }
            self.pending_texture_samples.push(PendingTextureSample {
                ordinal,
                texture: binding.texture,
                format: binding.format,
                width: binding.width,
                height: binding.height,
                sampled_is_pass_target: binding.sampled_is_pass_target,
            });
        }
    }

    /// Counts one sampling opportunity and reports whether it should be
    /// sampled.
    ///
    /// A pass whose render segment encoded no draw/dispatch returns `false`:
    /// a clear-only pass must never be mistaken for drawn, non-zero output.
    /// At most [`MAX_TRACED_PASSES`] passes are sampled.
    pub fn next_pass(&mut self) -> bool {
        self.next_pass_with_clear(None)
    }

    /// [`Self::next_pass`] carrying the sampled attachment's clear state.
    ///
    /// ADR-068: the clear state is what separates "the shader drew zeros" from
    /// "the shader drew non-zero pixels that the pass load/clear never
    /// preserved".
    pub fn next_pass_with_clear(&mut self, clear: Option<TraceClear>) -> bool {
        self.passes = self.passes.saturating_add(1);
        if self.pending_draws == 0 {
            return false;
        }
        if self.sampled_passes >= MAX_TRACED_PASSES {
            return false;
        }
        self.sampled_passes = self.sampled_passes.saturating_add(1);
        self.last_pass_draws = self.pending_draws;
        self.pending_draws = 0;
        if enabled() {
            let context = SampleContext {
                pass: self.passes,
                draws: self.last_pass_draws,
                target: self.last_target,
                clear,
            };
            with_log(|log| {
                log.passes_sampled = log.passes_sampled.saturating_add(1);
                log.sample_context = Some(context);
                // ADR-068: the pass is a per-RT event even before its pixels
                // are read; a cleared pass of an already-written target is the
                // "erased by a later clear" class.
                if let Some(target) = context.target {
                    log.rts.note_pass(target, clear);
                }
            });
        }
        true
    }
}

/// Bounded summary of a sampled `RGBA8`/`BGRA8` attachment.
///
/// ADR-068: the last five fields are the "written after last clear" evidence.
/// They separate (a) a shader that drew zeros from (b) a shader that drew
/// non-zero pixels the window's clear never preserved, without a second boot.
/// `Eq` is not derived because a clear colour is `f64`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PixelStats {
    /// Bytes that are not zero (the real readback count).
    pub nonzero_bytes: u64,
    /// Bytes sampled.
    pub sampled_bytes: u64,
    /// Distinct byte values, saturated at 256.
    pub distinct_values: u32,
    /// Distinct RGBA texels in the sampled grid, saturated at
    /// [`MAX_DISTINCT_PIXELS`].
    ///
    /// The pixel-level companion of [`Self::distinct_values`]: a uniform red
    /// grid is one distinct pixel but two distinct byte values, so the two
    /// counters are never conflated.
    pub distinct_pixels_after_draws: u32,
    /// Draws/dispatches of the sampling window that follow the window's clear;
    /// `0` when the pass loads instead of clearing.
    pub draws_since_clear: u32,
    /// Colour the window's clear wrote; `None` when the pass loaded.
    pub clear_color: Option<[f64; 4]>,
    /// Non-zero bytes the clear alone accounts for: four bytes per sampled
    /// texel when any clear channel is non-zero, zero when every channel is
    /// zero, `None` on a load (the previous contents are unknown).
    pub nonzero_bytes_after_clear: Option<u64>,
    /// Sampling-opportunity counter of the pass this summary belongs to; `0`
    /// for a summary produced outside the device trace path.
    pub pass: u32,
    /// Draws/dispatches the sampled pass encoded; `0` when uncounted.
    pub pass_draws: u32,
    /// Attachment that was sampled, when the trace named one.
    pub target: Option<TraceTarget>,
}

impl PixelStats {
    /// Non-zero bytes the draws left: the real readback count.
    ///
    /// This is [`Self::nonzero_bytes`] under the ADR-068 name, so a reader of
    /// `telemetry.json` never has to infer which count is the drawn one.
    pub fn nonzero_bytes_after_draws(&self) -> u64 {
        self.nonzero_bytes
    }

    /// The pass line (when known) followed by the pixel summary line.
    ///
    /// The pass line always precedes its own summary so a reader can attribute
    /// `nonzero_bytes` to a pass without correlating unrelated log lines. Every
    /// pre-ADR-068 `key=value` token keeps its spelling and position; the new
    /// evidence is appended.
    pub fn line(&self) -> String {
        let clear_color = self.clear_color.map_or_else(
            || "none".to_string(),
            |[r, g, b, a]| format!("{r:.3},{g:.3},{b:.3},{a:.3}"),
        );
        let nonzero_after_clear = self
            .nonzero_bytes_after_clear
            .map_or_else(|| "unknown".to_string(), |bytes| bytes.to_string());
        let summary = format!(
            "draw_trace_rt nonzero_bytes={} sampled_bytes={} distinct_values={} \
             draws_since_clear={} clear_color={} nonzero_bytes_after_clear={} \
             nonzero_bytes_after_draws={} distinct_pixels_after_draws={}",
            self.nonzero_bytes,
            self.sampled_bytes,
            self.distinct_values,
            self.draws_since_clear,
            clear_color,
            nonzero_after_clear,
            self.nonzero_bytes_after_draws(),
            self.distinct_pixels_after_draws,
        );
        if self.pass == 0 {
            return summary;
        }
        format!(
            "draw_trace_pass pass={} draws={} rt={} draws_since_clear={} clear={}\n{}",
            self.pass,
            self.pass_draws,
            self.target
                .as_ref()
                .map_or_else(|| "none".to_string(), target_name),
            self.draws_since_clear,
            if self.clear_color.is_some() {
                "clear"
            } else {
                "load"
            },
            summary
        )
    }
}

/// ADR-068: derives the clear evidence of one sample window from its context.
///
/// A window that clears attributes every sampled non-zero texel byte to the
/// clear colour: four bytes per texel when any channel is non-zero, zero when
/// the clear is fully zero. A window that loads cannot be attributed, so the
/// analytic count is `None` and `draws_since_clear` is `0` (no clear in the
/// window to count draws after).
fn apply_clear(stats: &mut PixelStats, clear: Option<TraceClear>) {
    let Some(clear) = clear.filter(|clear| clear.is_clear) else {
        stats.draws_since_clear = 0;
        stats.clear_color = None;
        stats.nonzero_bytes_after_clear = None;
        return;
    };
    stats.draws_since_clear = stats.pass_draws;
    stats.clear_color = Some(clear.color);
    stats.nonzero_bytes_after_clear = Some(if clear.color.iter().any(|channel| *channel != 0.0) {
        stats.sampled_bytes
    } else {
        0
    });
}

/// Summarizes a `RT_SAMPLE_EDGE`-square grid of evenly spaced texels from a
/// whole `RGBA8`/`BGRA8` attachment.
///
/// The input is the level-0 image (`width * height * 4` bytes, tightly packed).
/// At most [`RT_SAMPLE_EDGE`]² texels are read, so a 4K attachment costs the
/// same bounded summary as a 64×64 one.
pub fn sample_grid(bytes: &[u8], width: u32, height: u32) -> PixelStats {
    let enabled = enabled();
    if width == 0 || height == 0 {
        if enabled {
            note_failure("empty-attachment");
        }
        return PixelStats::default();
    }
    let row_bytes = width as usize * 4;
    if bytes.len() < row_bytes * height as usize {
        if enabled {
            note_failure("short-readback");
        }
        return PixelStats::default();
    }
    let edge = RT_SAMPLE_EDGE.min(width).min(height);
    let step_x = (width / edge).max(1) as usize;
    let step_y = (height / edge).max(1) as usize;
    let mut sample = Vec::with_capacity((edge * edge * 4) as usize);
    for row in 0..edge as usize {
        let y = (row * step_y).min(height as usize - 1);
        for column in 0..edge as usize {
            let x = (column * step_x).min(width as usize - 1);
            let at = y * row_bytes + x * 4;
            sample.extend_from_slice(&bytes[at..at + 4]);
        }
    }
    let mut stats = pixel_stats(&sample);
    if enabled {
        with_log(|log| {
            if let Some(context) = log.sample_context.take() {
                stats.pass = context.pass;
                stats.pass_draws = context.draws;
                stats.target = context.target;
                // ADR-068: attribute the sampled bytes to the window's clear.
                apply_clear(&mut stats, context.clear);
            }
            if let Some(target) = stats.target {
                log.rts.note_sample(target, &stats);
            }
            if let Some(target) = stats.target
                && !target.swapchain
            {
                log.last_offscreen_nonzero_bytes = stats.nonzero_bytes;
                log.last_offscreen_distinct_values = stats.distinct_values;
            }
            log.samples_recorded = log.samples_recorded.saturating_add(1);
            log.last_sample = Some(stats);
        });
    }
    stats
}

/// Summarizes a sampled attachment without copying it.
pub fn pixel_stats(bytes: &[u8]) -> PixelStats {
    let mut nonzero = 0u64;
    let mut seen = [false; 256];
    let mut distinct = 0u32;
    for &byte in bytes {
        if byte != 0 {
            nonzero += 1;
        }
        let slot = usize::from(byte);
        if !seen[slot] {
            seen[slot] = true;
            distinct += 1;
        }
    }
    // Distinct RGBA texels, saturated at MAX_DISTINCT_PIXELS. A uniform grid is
    // one distinct pixel even when its bytes are several distinct values.
    let mut pixels: Vec<[u8; 4]> = Vec::new();
    for texel in bytes.chunks_exact(4) {
        let pixel = [texel[0], texel[1], texel[2], texel[3]];
        if pixels.contains(&pixel) {
            continue;
        }
        pixels.push(pixel);
        if pixels.len() as u32 >= MAX_DISTINCT_PIXELS {
            break;
        }
    }
    PixelStats {
        nonzero_bytes: nonzero,
        sampled_bytes: bytes.len() as u64,
        distinct_values: distinct,
        distinct_pixels_after_draws: pixels.len() as u32,
        ..PixelStats::default()
    }
}

// ---------------------------------------------------------------------------
// ADR-069: bounded fragment texture binding samples.
//
// Boot #37 made the fragment table bind (`declared=1 bound=1 dropped=0`) yet
// every sampled render target read back uniform zero. The remaining question is
// the CONTENT of the textures the fragment binds, not just whether a table
// bound. The functions below describe the first eight bindings of the traced
// draws and read back the first two textures of a submission through the same
// bounded grid sample the render-target trace uses (8x8 texels, at most).
// ---------------------------------------------------------------------------

/// Counts one bounded texture grid sample without copying it.
///
/// `bytes` is a tightly packed grid of RGBA8/BGRA8 texels. A texel is non-zero
/// when any of its four channels is non-zero; `distinct_pixels` saturates at
/// [`MAX_DISTINCT_PIXELS`] like [`pixel_stats`].
pub fn texture_sample_stats(bytes: &[u8]) -> TextureSampleStats {
    let mut nonzero_bytes = 0u64;
    let mut nonzero_texels = 0u32;
    let mut sampled_texels = 0u32;
    let mut pixels: Vec<[u8; 4]> = Vec::new();
    for texel in bytes.chunks_exact(4) {
        sampled_texels = sampled_texels.saturating_add(1);
        let pixel = [texel[0], texel[1], texel[2], texel[3]];
        if pixel.iter().any(|channel| *channel != 0) {
            nonzero_texels = nonzero_texels.saturating_add(1);
        }
        for &byte in &pixel {
            if byte != 0 {
                nonzero_bytes += 1;
            }
        }
        if pixels.len() as u32 >= MAX_DISTINCT_PIXELS {
            continue;
        }
        if !pixels.contains(&pixel) {
            pixels.push(pixel);
        }
    }
    TextureSampleStats {
        nonzero_bytes,
        sampled_bytes: bytes.len() as u64,
        distinct_pixels: pixels.len() as u32,
        sampled_texels,
        nonzero_texels,
    }
}

/// Samples a bounded [`TEXTURE_SAMPLE_EDGE`]-square grid from a whole
/// `RGBA8`/`BGRA8` texture image.
///
/// Unlike [`sample_grid`] this never touches the render-target sample context:
/// it is the fragment-texture readback path. It returns an all-zero summary when
/// the buffer is shorter than the declared extent, which the caller classifies
/// as `zero` rather than inferring content that was never read.
pub fn sample_texture_grid(bytes: &[u8], width: u32, height: u32) -> TextureSampleStats {
    if width == 0 || height == 0 {
        return TextureSampleStats::default();
    }
    let row_bytes = width as usize * 4;
    if bytes.len() < row_bytes * height as usize {
        return TextureSampleStats::default();
    }
    let edge = TEXTURE_SAMPLE_EDGE.min(width).min(height);
    let step_x = (width / edge).max(1) as usize;
    let step_y = (height / edge).max(1) as usize;
    let mut sample = Vec::with_capacity((edge * edge * 4) as usize);
    for row in 0..edge as usize {
        let y = (row * step_y).min(height as usize - 1);
        for column in 0..edge as usize {
            let x = (column * step_x).min(width as usize - 1);
            let at = y * row_bytes + x * 4;
            sample.extend_from_slice(&bytes[at..at + 4]);
        }
    }
    texture_sample_stats(&sample)
}

/// Records one bounded texture readback against its published binding.
///
/// The ordinal was assigned when the binding was published; an unknown ordinal
/// is ignored so a late sample can never create a row.
pub fn note_texture_sample(ordinal: u32, outcome: TextureSampleOutcome) {
    with_log(|log| {
        log.sampled_textures.note_sample(ordinal, outcome);
        if let Some(entry) = log
            .sampled_textures
            .bindings
            .iter()
            .find(|entry| entry.ordinal == ordinal)
        {
            eprintln!("{}", entry.line());
        }
    });
}

/// Records that one submission's bound fragment textures are being read back.
pub fn note_texture_submission() {
    with_log(|log| {
        log.sampled_textures.submissions = log.sampled_textures.submissions.saturating_add(1);
    });
}

/// The process-wide bounded fragment texture evidence.
///
/// It is empty while the tracer is off: reading it never arms the tracer.
pub fn sampled_texture_evidence() -> SampledTextureEvidence {
    if !enabled() {
        return SampledTextureEvidence::default();
    }
    with_log(|log| log.sampled_textures.evidence())
}

// ---------------------------------------------------------------------------
// ADR-068: bounded per-RT "written after last clear" history.
//
// Boot #36 sampled 4 of 156 passes and reported `non_black_pixels = 0` without
// distinguishing "the shader drew zeros" from "the shader drew non-zero pixels
// a later clear erased" from "the shader drew into an RT nothing ever showed".
// The history below answers that per render-target, from the passes the tracer
// already samples, with no extra readback and no unbounded state.
// ---------------------------------------------------------------------------

/// Fixed class word: the RT's sample showed non-zero drawn pixels after a clear.
pub const RT_CLASS_WRITTEN: &str = "written-after-clear";

/// Fixed class word: a later pass cleared an RT that had already been written.
pub const RT_CLASS_ERASED: &str = "erased-by-later-clear";

/// Fixed class word: the RT was named as a draw target but never sampled.
pub const RT_CLASS_NEVER_SAMPLED: &str = "never-sampled";

/// Fixed class word: sampled after a clear and read back all zero.
pub const RT_CLASS_ZERO: &str = "drew-zeros";

/// Fixed class word: only ever sampled on a load, so attribution is unknown.
pub const RT_CLASS_LOADED: &str = "loaded-unknown";

/// Fixed class word: no draw-trace evidence exists for this texture.
pub const RT_CLASS_UNTRACED: &str = "not-traced";

/// One render target's bounded written-after-clear record.
///
/// Every field is a count, a fixed word or a clear colour: no texture address,
/// title path or pixel payload is ever published.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct RtWriteRecord {
    /// One-based first-seen ordinal published instead of the raw handle.
    rt: u32,
    /// Attachment geometry the first time this target was seen.
    target: Option<TraceTarget>,
    /// Traced draw/dispatch records that named this target.
    draw_notes: u32,
    /// Sampling opportunities (passes) this target was offered with.
    passes: u32,
    /// Passes of this target whose pixels were read back.
    sampled_passes: u32,
    /// Offered passes that began with a clear of this target.
    clears: u32,
    /// The most recent clear colour this target was written with.
    last_clear: Option<TraceClear>,
    /// Draws the last sample counted after its clear.
    last_draws_since_clear: u32,
    /// Analytic clear-only non-zero bytes of the last sample.
    last_nonzero_bytes_after_clear: Option<u64>,
    /// Real readback non-zero bytes of the last sample.
    last_nonzero_bytes_after_draws: u64,
    /// Distinct RGBA texels of the last sample.
    last_distinct_pixels_after_draws: u32,
    /// Depth decision of the last traced draw into this target.
    last_depth: Option<DrawDepth>,
    /// A sample read back non-zero bytes drawn after a clear.
    written_after_clear: bool,
    /// Samples that read back all zero after a clear.
    zero_after_clear: u32,
    /// A later cleared pass of this target followed a written sample.
    erased_by_later_clear: bool,
}

impl RtWriteRecord {
    /// The one-word class the record currently supports.
    fn class(&self) -> &'static str {
        if self.erased_by_later_clear {
            RT_CLASS_ERASED
        } else if self.sampled_passes == 0 && (self.passes > 0 || self.draw_notes > 0) {
            RT_CLASS_NEVER_SAMPLED
        } else if self.written_after_clear {
            RT_CLASS_WRITTEN
        } else if self.zero_after_clear > 0 {
            RT_CLASS_ZERO
        } else if self.sampled_passes > 0 {
            RT_CLASS_LOADED
        } else {
            RT_CLASS_UNTRACED
        }
    }
}

/// The bounded per-RT history, keyed by texture handle.
///
/// It is a plain value so the pure classification can be proven without a GPU
/// or the process-wide tracer. [`MAX_RT_HISTORY`] caps distinct targets; an
/// existing key is always updated, so a cap hit never hides later evidence for
/// a target already retained.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RtHistory {
    entries: Vec<RtWriteRecord>,
    dropped: u64,
}

impl RtHistory {
    /// Retained distinct targets (`<= MAX_RT_HISTORY`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no target was retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Distinct targets that did not fit [`MAX_RT_HISTORY`].
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Retained record for `texture`, if any.
    fn record(&self, texture: usize) -> Option<&RtWriteRecord> {
        self.entries
            .iter()
            .find(|entry| entry.target.is_some_and(|target| target.texture == texture))
    }

    /// Finds or creates the record for `target`.
    ///
    /// Returns `None` when the history is full and the target is new; the
    /// caller's event is then only counted as dropped.
    fn upsert(&mut self, target: TraceTarget) -> Option<usize> {
        if let Some(index) = self.entries.iter().position(|entry| {
            entry
                .target
                .is_some_and(|seen| seen.texture == target.texture)
        }) {
            return Some(index);
        }
        if self.entries.len() >= MAX_RT_HISTORY {
            self.dropped = self.dropped.saturating_add(1);
            return None;
        }
        let rt = self.entries.len() as u32 + 1;
        self.entries.push(RtWriteRecord {
            rt,
            target: Some(target),
            ..RtWriteRecord::default()
        });
        Some(self.entries.len() - 1)
    }

    /// Records that one traced draw/dispatch named `target`.
    pub fn note_draw_target(&mut self, target: TraceTarget) -> Option<u32> {
        let index = self.upsert(target)?;
        let entry = &mut self.entries[index];
        entry.draw_notes = entry.draw_notes.saturating_add(1);
        Some(entry.rt)
    }

    /// Records the depth decision of one draw encoded into `texture`.
    ///
    /// The target row is created by [`Self::note_draw_target`] during prepare,
    /// before the encoder runs; a texture the history never retained is
    /// ignored, so this can never create an unbounded row.
    pub fn note_depth(&mut self, texture: usize, depth: DrawDepth) -> Option<u32> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.target.is_some_and(|target| target.texture == texture))?;
        entry.last_depth = Some(depth);
        Some(entry.rt)
    }

    /// Records one sampling opportunity of `target` with its clear state.
    ///
    /// A cleared pass of a target that was already written is exactly the
    /// "erased by a later clear" class, and it is recorded here even when the
    /// later pass's own pixels are zero.
    pub fn note_pass(&mut self, target: TraceTarget, clear: Option<TraceClear>) -> Option<u32> {
        let index = self.upsert(target)?;
        let entry = &mut self.entries[index];
        entry.passes = entry.passes.saturating_add(1);
        if let Some(clear) = clear.filter(|clear| clear.is_clear) {
            entry.clears = entry.clears.saturating_add(1);
            entry.last_clear = Some(clear);
            if entry.written_after_clear {
                entry.erased_by_later_clear = true;
            }
        }
        Some(entry.rt)
    }

    /// Records the readback summary of one sampled pass of `target`.
    pub fn note_sample(&mut self, target: TraceTarget, stats: &PixelStats) -> Option<u32> {
        let index = self.upsert(target)?;
        let entry = &mut self.entries[index];
        entry.sampled_passes = entry.sampled_passes.saturating_add(1);
        entry.last_draws_since_clear = stats.draws_since_clear;
        if let Some(color) = stats.clear_color {
            entry.last_clear = Some(TraceClear {
                is_clear: true,
                color,
            });
        }
        entry.last_nonzero_bytes_after_clear = stats.nonzero_bytes_after_clear;
        entry.last_nonzero_bytes_after_draws = stats.nonzero_bytes;
        entry.last_distinct_pixels_after_draws = stats.distinct_pixels_after_draws;
        if stats.draws_since_clear > 0 {
            if stats.nonzero_bytes > 0 {
                entry.written_after_clear = true;
            } else {
                entry.zero_after_clear = entry.zero_after_clear.saturating_add(1);
            }
        }
        Some(entry.rt)
    }

    /// One target's published evidence, by texture handle.
    pub fn entry(&self, texture: usize) -> Option<RtWriteEntry> {
        self.record(texture).map(RtWriteEntry::from_record)
    }

    /// One target's class word, by texture handle.
    pub fn class_of(&self, texture: usize) -> Option<&'static str> {
        self.record(texture).map(RtWriteRecord::class)
    }

    /// The whole bounded history as the telemetry value.
    pub fn evidence(&self) -> RtWriteEvidence {
        let rts: Vec<RtWriteEntry> = self.entries.iter().map(RtWriteEntry::from_record).collect();
        RtWriteEvidence {
            rt_traced: rts.len() as u64,
            rt_sampled: rts.iter().filter(|entry| entry.sampled_passes > 0).count() as u64,
            rt_written_after_clear: rts.iter().filter(|entry| entry.written_after_clear).count()
                as u64,
            rt_erased_by_later_clear: rts
                .iter()
                .filter(|entry| entry.erased_by_later_clear)
                .count() as u64,
            rt_never_sampled: rts
                .iter()
                .filter(|entry| entry.class == RT_CLASS_NEVER_SAMPLED)
                .count() as u64,
            rt_dropped: self.dropped,
            rts,
        }
    }
}

/// One render target's published written-after-clear evidence.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RtWriteEntry {
    /// One-based first-seen ordinal (never the raw texture address).
    pub rt: u32,
    /// Attachment width in texels.
    pub width: u32,
    /// Attachment height in texels.
    pub height: u32,
    /// Attachment pixel-format name.
    pub format: &'static str,
    /// The target is a registered swapchain surface.
    pub swapchain: bool,
    /// Traced draw/dispatch records that named this target.
    pub draw_notes: u32,
    /// Sampling opportunities this target was offered with.
    pub passes: u32,
    /// Passes of this target whose pixels were read back.
    pub sampled_passes: u32,
    /// Offered passes that began with a clear of this target.
    pub clears: u32,
    /// Last clear colour, `None` when every pass loaded.
    pub clear_color: Option<[f64; 4]>,
    /// Draws the last sample counted after its clear.
    pub draws_since_clear: u32,
    /// Analytic clear-only non-zero bytes of the last sample.
    pub nonzero_bytes_after_clear: Option<u64>,
    /// Real readback non-zero bytes of the last sample.
    pub nonzero_bytes_after_draws: u64,
    /// Distinct RGBA texels of the last sample.
    pub distinct_pixels_after_draws: u32,
    /// Whether a traced draw into this target published a depth decision.
    pub depth_seen: bool,
    /// Depth test enable of that decision.
    pub depth_enable: bool,
    /// Depth write of that decision.
    pub depth_write: bool,
    /// Fixed bound compare-function name of that decision.
    pub depth_func: &'static str,
    /// Whether the pass carried a depth attachment.
    pub depth_attachment: bool,
    /// A sample read back non-zero bytes drawn after a clear.
    pub written_after_clear: bool,
    /// A later cleared pass followed a written sample.
    pub erased_by_later_clear: bool,
    /// Fixed class word derived from the flags above.
    pub class: &'static str,
}

impl RtWriteEntry {
    fn from_record(record: &RtWriteRecord) -> Self {
        let target = record.target.unwrap_or_else(default_target);
        Self {
            rt: record.rt,
            width: target.width,
            height: target.height,
            format: target.format,
            swapchain: target.swapchain,
            draw_notes: record.draw_notes,
            passes: record.passes,
            sampled_passes: record.sampled_passes,
            clears: record.clears,
            clear_color: record.last_clear.map(|clear| clear.color),
            draws_since_clear: record.last_draws_since_clear,
            nonzero_bytes_after_clear: record.last_nonzero_bytes_after_clear,
            nonzero_bytes_after_draws: record.last_nonzero_bytes_after_draws,
            distinct_pixels_after_draws: record.last_distinct_pixels_after_draws,
            depth_seen: record.last_depth.is_some(),
            depth_enable: record.last_depth.is_some_and(|depth| depth.enabled),
            depth_write: record.last_depth.is_some_and(|depth| depth.write),
            depth_func: record.last_depth.map_or("none", |depth| depth.func),
            depth_attachment: record
                .last_depth
                .is_some_and(|depth| depth.attachment_bound),
            written_after_clear: record.written_after_clear,
            erased_by_later_clear: record.erased_by_later_clear,
            class: record.class(),
        }
    }
}

/// A zeroed target placeholder: a record always has one, this only satisfies
/// the type without inventing geometry.
fn default_target() -> TraceTarget {
    TraceTarget {
        texture: 0,
        width: 0,
        height: 0,
        format: "none",
        swapchain: false,
    }
}

/// Bounded written-after-clear evidence for every retained render target.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RtWriteEvidence {
    /// Distinct targets retained (`<= MAX_RT_HISTORY`).
    pub rt_traced: u64,
    /// Retained targets that produced at least one pixel sample.
    pub rt_sampled: u64,
    /// Targets whose sample showed non-zero drawn bytes after a clear.
    pub rt_written_after_clear: u64,
    /// Targets a later cleared pass followed after they had been written.
    pub rt_erased_by_later_clear: u64,
    /// Targets named as draw targets but never sampled.
    pub rt_never_sampled: u64,
    /// Targets that did not fit [`MAX_RT_HISTORY`].
    pub rt_dropped: u64,
    /// Per-target rows in first-seen order.
    pub rts: Vec<RtWriteEntry>,
}

impl RtWriteEvidence {
    /// The evidence as the `draw_trace` members (no surrounding braces).
    ///
    /// Field names, in emitted order: `rt_traced`, `rt_sampled`,
    /// `rt_written_after_clear`, `rt_erased_by_later_clear`,
    /// `rt_never_sampled`, `rt_dropped`, `rts`. Each row carries `rt`, `width`,
    /// `height`, `format`, `swapchain`, `draw_notes`, `passes`, `sampled`,
    /// `clears`, `clear_color`, `draws_since_clear`,
    /// `nonzero_bytes_after_clear`, `nonzero_bytes_after_draws`,
    /// `distinct_pixels_after_draws` and `class`.
    pub fn json_members(&self) -> String {
        let rts = self
            .rts
            .iter()
            .map(|entry| {
                let clear_color = entry.clear_color.map_or_else(
                    || "null".to_string(),
                    |[r, g, b, a]| format!("[{r:.3}, {g:.3}, {b:.3}, {a:.3}]"),
                );
                let nonzero_after_clear = entry
                    .nonzero_bytes_after_clear
                    .map_or_else(|| "null".to_string(), |bytes| bytes.to_string());
                format!(
                    "{{\"rt\": {}, \"width\": {}, \"height\": {}, \"format\": \"{}\", \
                     \"swapchain\": {}, \"draw_notes\": {}, \"passes\": {}, \
                     \"sampled\": {}, \"clears\": {}, \"clear_color\": {}, \
                     \"draws_since_clear\": {}, \"nonzero_bytes_after_clear\": {}, \
                     \"nonzero_bytes_after_draws\": {}, \
                     \"distinct_pixels_after_draws\": {}, \
                     \"depth_seen\": {}, \"depth_enable\": {}, \"depth_write\": {}, \
                     \"depth_func\": \"{}\", \"depth_attachment\": {}, \
                     \"class\": \"{}\"}}",
                    entry.rt,
                    entry.width,
                    entry.height,
                    entry.format,
                    entry.swapchain,
                    entry.draw_notes,
                    entry.passes,
                    entry.sampled_passes,
                    entry.clears,
                    clear_color,
                    entry.draws_since_clear,
                    nonzero_after_clear,
                    entry.nonzero_bytes_after_draws,
                    entry.distinct_pixels_after_draws,
                    entry.depth_seen,
                    entry.depth_enable,
                    entry.depth_write,
                    entry.depth_func,
                    entry.depth_attachment,
                    entry.class,
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "\"rt_traced\": {}, \"rt_sampled\": {}, \"rt_written_after_clear\": {}, \
             \"rt_erased_by_later_clear\": {}, \"rt_never_sampled\": {}, \
             \"rt_dropped\": {}, \"rts\": [{}]",
            self.rt_traced,
            self.rt_sampled,
            self.rt_written_after_clear,
            self.rt_erased_by_later_clear,
            self.rt_never_sampled,
            self.rt_dropped,
            rts
        )
    }

    /// The evidence as one JSON object.
    pub fn json_value(&self) -> String {
        format!("{{{}}}", self.json_members())
    }
}

/// The process-wide per-RT written-after-clear evidence.
///
/// It is empty while the tracer is off: reading it never arms the tracer.
pub fn rt_write_evidence() -> RtWriteEvidence {
    if !enabled() {
        return RtWriteEvidence::default();
    }
    with_log(|log| log.rts.evidence())
}

/// One render target's evidence, looked up by texture handle.
///
/// The handle is used only as a key here; the returned value carries the
/// one-based ordinal, never the address.
pub fn rt_evidence_for(texture: usize) -> Option<RtWriteEntry> {
    if !enabled() || texture == 0 {
        return None;
    }
    with_log(|log| log.rts.entry(texture))
}

/// One render target's class word, looked up by texture handle.
pub fn rt_class_for(texture: usize) -> Option<&'static str> {
    if !enabled() || texture == 0 {
        return None;
    }
    with_log(|log| log.rts.class_of(texture))
}

// ---------------------------------------------------------------------------
// Cycle 31: the fragment-side probe (`fragment_probe` in `telemetry.json`).
//
// Coverage and colour are separate links (ADR-121): a boot that passes 4.8e9
// visibility samples and still reads a zero attachment cannot say from the
// frame probe alone which link is broken. This probe publishes the *state* of
// the fragment side, one bounded row per drawing pipeline: the blend/write/
// format state a draw was encoded with, the guest's declared blend factors, the
// decoded numeric values of the vertex stream the colour attribute reads, and
// the fragment stage's own inputs.
//
// Every value names the link that produced it (`source`) and, when it is
// absent, the reason word that says why. An absent value is `null` with a
// reason, never a zero that looks like a measurement.
// ---------------------------------------------------------------------------

/// Pipelines the fragment probe publishes.
pub const MAX_FRAGMENT_PROBE_ROWS: usize = 8;

/// Hard cap on the serialised `fragment_probe` member.
///
/// Five drawing-pipeline rows measure about 6 KiB with no producer-decode
/// field set and about 7 KiB when one row carries a decoded vertex window, so
/// the cap is not the normal path; it exists so a pathological boot still
/// publishes one valid object instead of an unbounded member. Rows are trimmed
/// whole, never cut.
pub const MAX_FRAGMENT_PROBE_JSON_BYTES: usize = 8 * 1024;

/// Vertices per pipeline whose per-attribute values the probe publishes.
pub const FRAGMENT_PROBE_VERTEX_SAMPLES: usize = 4;

/// Fixed source word: the host read the value from the state the draw was
/// encoded with (on the content-hashed path that is the pipeline's own baked
/// state, which is what `MTLRenderPipelineState` compiled in).
pub const FRAGMENT_SOURCE_ENCODED: &str = "encoded";
/// Fixed source word: the value is the guest's wire declaration.
pub const FRAGMENT_SOURCE_WIRE: &str = "wire_declared";
/// Fixed source word: the value was read back from the pipeline's attachment
/// formats (`MTLRenderPipelineDescriptor` colour formats).
pub const FRAGMENT_SOURCE_DESCRIPTOR: &str = "pipeline_descriptor";
/// Fixed source word: the value is the decoded attribute extent of the bound
/// vertex stream.
pub const FRAGMENT_SOURCE_EXTENTS: &str = "attribute_extents";
/// Fixed source word: the value is this probe's own decode of a bounded window
/// of the bound vertex stream.
pub const FRAGMENT_SOURCE_VERTEX_WINDOW: &str = "decoded_window";
/// Fixed source word: the value is the scan of the fragment stage's own
/// `buffer(2)` window.
pub const FRAGMENT_SOURCE_ARGBUF: &str = "fragment_argument_buffer";
/// Fixed source word: no producer measured the value yet.
pub const FRAGMENT_SOURCE_NOT_WIRED: &str = "not_wired";

/// Fixed word: the encoder state the declared-blend producer checked.
///
/// `SetBlendState` is the only wire command that declares blend factors; a row
/// without a declaration names this state so "the guest never set it" is never
/// read as "the producer looked somewhere else".
pub const FRAGMENT_DECLARED_CHECKED: &str = "SetBlendState";

/// Fixed reason word: the value is a measurement.
pub const FRAGMENT_REASON_NONE: &str = "none";
/// Fixed reason word: no draw of this pipeline was encoded with a blend state.
pub const FRAGMENT_REASON_NO_ENCODED_STATE: &str = "no_encoded_state";
/// Fixed reason word: the guest sent no `SetBlendState` under this pipeline.
pub const FRAGMENT_REASON_NO_WIRE_BLEND: &str = "no_wire_blend_state";
/// Fixed reason word: no producer noted the blend factors the pipeline
/// descriptor was built with (the encode-time probe publishes only its
/// enable flag and write mask).
pub const FRAGMENT_REASON_NO_COMPILED_BLEND: &str = "no_compiled_blend_producer";
/// Fixed reason word: the pipeline's own state was read and carries no
/// per-attachment blend state at all, so it was compiled with blending off.
pub const FRAGMENT_REASON_NO_PIPELINE_BLEND: &str = "no_blend_state_in_pipeline";
/// Fixed reason word: no host ledger retained a row for this pipeline.
pub const FRAGMENT_REASON_NO_PIPELINE_ROW: &str = "no_pipeline_row";
/// Fixed reason word: the pipeline's descriptor rows name no colour format.
pub const FRAGMENT_REASON_NO_COLOUR_FORMAT: &str = "no_colour_format";
/// Fixed reason word: the pipeline installs no `uchar_norm4` colour attribute.
pub const FRAGMENT_REASON_NO_COLOUR_ATTRIBUTE: &str = "no_colour_attribute";
/// Fixed reason word: the descriptor declares the colour attribute but the
/// producer decoded no extent for it (no vertex reached it, or its slot is
/// bound with a draw-time stride the extent decode did not have).
pub const FRAGMENT_REASON_NO_DECODED_EXTENT: &str = "no_decoded_extent";
/// Fixed reason word: the decode was not given all three attribute offsets.
pub const FRAGMENT_REASON_NO_LAYOUT: &str = "no_attribute_layout";
/// Fixed reason word: no producer handed the probe a vertex window.
pub const FRAGMENT_REASON_NO_VERTEX_WINDOW: &str = "no_vertex_window";
/// Fixed reason word: the window was shorter than the sampled vertices.
pub const FRAGMENT_REASON_SHORT_WINDOW: &str = "short_window";
/// Fixed reason word: the fragment stage's own inputs have no producer yet.
pub const FRAGMENT_REASON_NO_STAGE_PRODUCER: &str = "no_fragment_stage_producer";
/// Fixed reason word: the stage declares no root parameter at all, so the host
/// binds no `buffer(2)` for it (an explicit zero, not an unmeasured value).
pub const FRAGMENT_REASON_NO_DECLARED_PARAMETER: &str = "no_declared_parameter";
/// Fixed reason word: the pixel program's translation summary is produced by
/// the native-Metal PSO path (`victory-gpu`), which this host does not read; no
/// pixel-program fact (write mask, stage-in/texture/constant reads) is stated
/// here rather than invented from the argument buffer.
pub const FRAGMENT_REASON_NO_PIXEL_SUMMARY: &str = "no_pixel_summary_producer";
/// Fixed reason word: the colour/position/UV attributes do not share one
/// vertex slot, so one element stride cannot decode them together.
pub const FRAGMENT_REASON_CROSS_SLOT: &str = "cross_slot_attributes";
/// Fixed reason word: no vertex buffer is bound to the colour attribute's slot.
pub const FRAGMENT_REASON_NO_BUFFER: &str = "no_buffer";
/// Fixed reason word: the colour slot's draw-time stride is zero.
pub const FRAGMENT_REASON_NO_STRIDE: &str = "no_stride";
/// Fixed reason word: the bound vertex window could not be read.
pub const FRAGMENT_REASON_UNREADABLE: &str = "unreadable";

/// The colour blend/output state one draw was encoded with.
///
/// The factors are D3D12 wire words, in the order the host bakes them into
/// `MTLRenderPipelineColorAttachmentDescriptor`; `write_mask` keeps the wire's
/// `R=1,G=2,B=4,A=8` order and is republished in `MTLColorWriteMask` order by
/// the encoded row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentBlendFactors {
    /// `BlendEnable` of the first attachment.
    pub enabled: bool,
    /// Source colour factor word.
    pub src_rgb: &'static str,
    /// Destination colour factor word.
    pub dst_rgb: &'static str,
    /// Colour blend operation word.
    pub rgb_op: &'static str,
    /// Source alpha factor word.
    pub src_alpha: &'static str,
    /// Destination alpha factor word.
    pub dst_alpha: &'static str,
    /// Alpha blend operation word.
    pub alpha_op: &'static str,
    /// Colour write mask bits in D3D12 order (`R=1,G=2,B=4,A=8`).
    pub write_mask: u8,
}

impl Default for FragmentBlendFactors {
    fn default() -> Self {
        Self {
            enabled: false,
            src_rgb: "one",
            dst_rgb: "zero",
            rgb_op: "add",
            src_alpha: "one",
            dst_alpha: "zero",
            alpha_op: "add",
            write_mask: 0x0F,
        }
    }
}

/// The fixed telemetry word of a wire blend factor.
fn blend_factor_word(factor: crate::wire_v3::BlendFactor) -> &'static str {
    use crate::wire_v3::BlendFactor;
    match factor {
        BlendFactor::Zero => "zero",
        BlendFactor::One => "one",
        BlendFactor::SrcColor => "src_color",
        BlendFactor::InvSrcColor => "inv_src_color",
        BlendFactor::SrcAlpha => "src_alpha",
        BlendFactor::InvSrcAlpha => "inv_src_alpha",
        BlendFactor::DestAlpha => "dest_alpha",
        BlendFactor::InvDestAlpha => "inv_dest_alpha",
        BlendFactor::DestColor => "dest_color",
        BlendFactor::InvDestColor => "inv_dest_color",
        BlendFactor::SrcAlphaSat => "src_alpha_sat",
        BlendFactor::BlendFactor => "blend_factor",
        BlendFactor::InvBlendFactor => "inv_blend_factor",
        BlendFactor::Src1Color => "src1_color",
        BlendFactor::InvSrc1Color => "inv_src1_color",
        BlendFactor::Src1Alpha => "src1_alpha",
        BlendFactor::InvSrc1Alpha => "inv_src1_alpha",
    }
}

/// The fixed telemetry word of a wire blend operation.
fn blend_op_word(op: crate::wire_v3::BlendOperation) -> &'static str {
    use crate::wire_v3::BlendOperation;
    match op {
        BlendOperation::Add => "add",
        BlendOperation::Subtract => "subtract",
        BlendOperation::RevSubtract => "rev_subtract",
        BlendOperation::Min => "min",
        BlendOperation::Max => "max",
    }
}

impl FragmentBlendFactors {
    /// Reads the first attachment of one wire blend state.
    ///
    /// `None` when the state names no attachment: a blend state with nothing to
    /// apply is published as unknown with a reason, never as a zero.
    pub fn from_wire(state: &crate::wire_v3::BlendState) -> Option<Self> {
        let attachment = state.attachments.first()?;
        Some(Self {
            enabled: attachment.enable,
            src_rgb: blend_factor_word(attachment.src_color),
            dst_rgb: blend_factor_word(attachment.dst_color),
            rgb_op: blend_op_word(attachment.color_op),
            src_alpha: blend_factor_word(attachment.src_alpha),
            dst_alpha: blend_factor_word(attachment.dst_alpha),
            alpha_op: blend_op_word(attachment.alpha_op),
            write_mask: attachment.write_mask,
        })
    }

    /// The wire bits as `MTLColorWriteMask` bits (`R=8,G=4,B=2,A=1`).
    pub fn mask_mtl(&self) -> u32 {
        let wire = u32::from(self.write_mask & 0x0F);
        ((wire & 0b0001) << 3)
            | ((wire & 0b0010) << 1)
            | ((wire & 0b0100) >> 1)
            | ((wire & 0b1000) >> 3)
    }
}

/// The attribute byte offsets one vertex stream carries, for the probe's decode.
///
/// `stride` is the draw-time element stride; every offset is inside one
/// element, measured from the element's first byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VertexAttributeOffsets {
    /// Bytes from one vertex's first byte to the next.
    pub stride: u32,
    /// Byte offset of the `uchar_norm4` colour attribute, when declared.
    pub color: Option<u32>,
    /// Byte offset of the `float3` position attribute, when declared.
    pub position: Option<u32>,
    /// Byte offset of the `float2` texture-coordinate attribute, when declared.
    pub uv: Option<u32>,
}

/// The first [`FRAGMENT_PROBE_VERTEX_SAMPLES`] vertices of one bound stream,
/// decoded through [`VertexAttributeOffsets`].
///
/// Every published number is a decode of bytes the draw's own vertex binding
/// names. `vertices` says how many elements the window actually held, so a
/// short window is a named value and never a fabricated zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FragmentVertexWindow {
    /// The offsets the decode used.
    pub offsets: VertexAttributeOffsets,
    /// `uchar_norm4` colour of each sampled vertex, normalised to `0..=1`.
    pub color: [[f32; 4]; FRAGMENT_PROBE_VERTEX_SAMPLES],
    /// Per-channel minimum over the decoded colour values.
    pub color_min: [f32; 4],
    /// Per-channel maximum over the decoded colour values.
    pub color_max: [f32; 4],
    /// `float3` position of each sampled vertex.
    pub position: [[f32; 3]; FRAGMENT_PROBE_VERTEX_SAMPLES],
    /// `float2` texture coordinate of each sampled vertex.
    pub uv: [[f32; 2]; FRAGMENT_PROBE_VERTEX_SAMPLES],
    /// Vertices decoded (`0..=4`).
    pub vertices: u32,
    /// Whether at least one vertex decoded and every value was finite.
    pub finite: bool,
    /// What measured these numbers.
    pub source: &'static str,
    /// Fixed reason word: [`FRAGMENT_REASON_NONE`] when the decode succeeded.
    pub reason: &'static str,
}

impl Default for FragmentVertexWindow {
    fn default() -> Self {
        Self {
            offsets: VertexAttributeOffsets::default(),
            color: [[0.0; 4]; FRAGMENT_PROBE_VERTEX_SAMPLES],
            color_min: [0.0; 4],
            color_max: [0.0; 4],
            position: [[0.0; 3]; FRAGMENT_PROBE_VERTEX_SAMPLES],
            uv: [[0.0; 2]; FRAGMENT_PROBE_VERTEX_SAMPLES],
            vertices: 0,
            finite: false,
            source: FRAGMENT_SOURCE_NOT_WIRED,
            reason: FRAGMENT_REASON_NO_VERTEX_WINDOW,
        }
    }
}

/// Reads one `uchar_norm4` colour from `bytes` at `at`.
///
/// Each component is `byte / 255`, so `(0,0,0,0)` decodes to an exact zero and
/// `0xFF` to an exact `1.0`.
pub fn decode_uchar_norm4(bytes: &[u8], at: usize) -> Option<[f32; 4]> {
    let four = bytes.get(at..at.checked_add(4)?)?;
    Some([
        f32::from(four[0]) / 255.0,
        f32::from(four[1]) / 255.0,
        f32::from(four[2]) / 255.0,
        f32::from(four[3]) / 255.0,
    ])
}

/// Reads one `float3` from `bytes` at `at`, little-endian.
pub fn decode_float3(bytes: &[u8], at: usize) -> Option<[f32; 3]> {
    let twelve = bytes.get(at..at.checked_add(12)?)?;
    let word = |four: &[u8]| f32::from_le_bytes([four[0], four[1], four[2], four[3]]);
    Some([
        word(&twelve[0..4]),
        word(&twelve[4..8]),
        word(&twelve[8..12]),
    ])
}

/// Reads one `float2` from `bytes` at `at`, little-endian.
pub fn decode_float2(bytes: &[u8], at: usize) -> Option<[f32; 2]> {
    let eight = bytes.get(at..at.checked_add(8)?)?;
    let word = |four: &[u8]| f32::from_le_bytes([four[0], four[1], four[2], four[3]]);
    Some([word(&eight[0..4]), word(&eight[4..8])])
}

/// Decodes the first [`FRAGMENT_PROBE_VERTEX_SAMPLES`] vertices of `bytes`.
///
/// `bytes` starts at the element the draw reads; elements advance by
/// `offsets.stride`. A window without all three attribute offsets decodes
/// nothing and says `no_attribute_layout`, so "the stream has no colour
/// attribute" can never be read as "the colour is black". An all-zero window
/// decodes to an exact zero extent and `reason = "none"`: that *is* the
/// measurement that says the vertices literally carry black.
pub fn decode_vertex_window(
    bytes: &[u8],
    offsets: &VertexAttributeOffsets,
) -> FragmentVertexWindow {
    let mut window = FragmentVertexWindow {
        offsets: *offsets,
        source: FRAGMENT_SOURCE_VERTEX_WINDOW,
        reason: FRAGMENT_REASON_NONE,
        ..FragmentVertexWindow::default()
    };
    if offsets.stride == 0 {
        window.reason = FRAGMENT_REASON_SHORT_WINDOW;
        return window;
    }
    if offsets.color.is_none() || offsets.position.is_none() || offsets.uv.is_none() {
        window.reason = FRAGMENT_REASON_NO_LAYOUT;
        return window;
    }
    let stride = offsets.stride as usize;
    let mut decoded = 0u32;
    let mut finite = true;
    let mut min = [f32::INFINITY; 4];
    let mut max = [f32::NEG_INFINITY; 4];
    for vertex in 0..FRAGMENT_PROBE_VERTEX_SAMPLES {
        let base = vertex * stride;
        let Some(limit) = base.checked_add(stride) else {
            break;
        };
        if limit > bytes.len() {
            break;
        }
        let (Some(color), Some(position), Some(uv)) = (
            offsets
                .color
                .and_then(|at| decode_uchar_norm4(bytes, base + at as usize)),
            offsets
                .position
                .and_then(|at| decode_float3(bytes, base + at as usize)),
            offsets
                .uv
                .and_then(|at| decode_float2(bytes, base + at as usize)),
        ) else {
            break;
        };
        finite &= color
            .iter()
            .chain(position.iter())
            .chain(uv.iter())
            .all(|value| value.is_finite());
        window.color[vertex] = color;
        window.position[vertex] = position;
        window.uv[vertex] = uv;
        for (channel, value) in color.iter().enumerate() {
            min[channel] = min[channel].min(*value);
            max[channel] = max[channel].max(*value);
        }
        decoded = decoded.saturating_add(1);
    }
    window.vertices = decoded;
    window.finite = finite && decoded > 0;
    if decoded == 0 {
        window.reason = FRAGMENT_REASON_SHORT_WINDOW;
        return window;
    }
    window.color_min = min;
    window.color_max = max;
    window
}

/// The fragment stage's own `buffer(2)` window as one scan measures it.
///
/// Every field is a count read from the bytes the host is about to upload; no
/// word value is retained. `source` names the seam and `reason` is
/// [`FRAGMENT_REASON_NONE`] exactly when the scan ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentArgBufInputs {
    /// Non-zero 4-byte words in the stage's `buffer(2)` window.
    pub nonzero_words: u32,
    /// Words that window scan covered.
    pub scan_words: u32,
    /// Bytes the argument buffer occupied.
    pub total_bytes: u32,
    /// Texture/`SRV` descriptor tables the stage's layout declares.
    pub textures: u32,
    /// Sampler descriptor tables the stage's layout declares.
    pub samplers: u32,
    /// What measured these values.
    pub source: &'static str,
    /// Fixed reason word: [`FRAGMENT_REASON_NONE`] when the scan ran.
    pub reason: &'static str,
}

impl Default for FragmentArgBufInputs {
    fn default() -> Self {
        Self {
            nonzero_words: 0,
            scan_words: 0,
            total_bytes: 0,
            textures: 0,
            samplers: 0,
            source: FRAGMENT_SOURCE_NOT_WIRED,
            reason: FRAGMENT_REASON_NO_STAGE_PRODUCER,
        }
    }
}

/// The fragment stage's own inputs, as a producer measures them.
///
/// The argument buffer and the pixel program are separate links, so they are
/// separate fields: a boot whose stage scan ran but whose pixel summary is
/// unreachable publishes the scan's numbers and the summary's named reason
/// together, never one number standing in for the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentStageInputs {
    /// The stage's own `buffer(2)` scan, when a producer measured it.
    pub argbuf: Option<FragmentArgBufInputs>,
    /// `SV_Target0` write mask of the pixel program, when a producer stated it.
    pub written_mask: Option<u8>,
    /// Whether the pixel program writes `SV_Target0` (`written_mask != 0`).
    pub writes_target0: Option<bool>,
    /// Whether the program reads an interpolated `stage_in` value.
    pub reads_stage_in: Option<bool>,
    /// Whether the program samples a texture.
    pub reads_texture: Option<bool>,
    /// Whether the program reads a constant buffer.
    pub reads_constant_buffer: Option<bool>,
    /// Fixed reason word for the absent argument buffer.
    pub argbuf_reason: &'static str,
    /// Fixed reason word for the absent pixel-program facts.
    pub program_reason: &'static str,
}

impl Default for FragmentStageInputs {
    fn default() -> Self {
        Self {
            argbuf: None,
            written_mask: None,
            writes_target0: None,
            reads_stage_in: None,
            reads_texture: None,
            reads_constant_buffer: None,
            // A default row measured nothing, and its reasons say so; an empty
            // word would look like an unset field rather than a named seam.
            argbuf_reason: FRAGMENT_REASON_NO_STAGE_PRODUCER,
            program_reason: FRAGMENT_REASON_NO_PIXEL_SUMMARY,
        }
    }
}

impl FragmentStageInputs {
    /// A stage whose `buffer(2)` scan ran and whose pixel program is unstated.
    ///
    /// The one constructor the device-side producer uses: the scan is a
    /// measurement of the bytes the host uploads, the pixel program's own facts
    /// live in a producer this host cannot reach, and the reason names it.
    pub fn from_argbuf(argbuf: FragmentArgBufInputs) -> Self {
        Self {
            argbuf: Some(argbuf),
            argbuf_reason: argbuf.reason,
            program_reason: FRAGMENT_REASON_NO_PIXEL_SUMMARY,
            ..Self::default()
        }
    }
}

/// One row of the fragment probe: one drawing pipeline.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FragmentProbeRow {
    /// Host pipeline handle the row belongs to.
    pub pipeline_id: u64,
    /// The blend/output state one pipeline's `MTLRenderPipelineState` was
    /// built with, when a producer noted it. This is the compiled side of the
    /// comparison and the only place its factors are published.
    pub compiled_blend: Option<FragmentBlendFactors>,
    /// Fixed reason word when a producer read the pipeline's own state and it
    /// carries no attachment blend state at all (blending compiled off). A
    /// measurement of absence, never a substitute for one.
    pub compiled_blend_absent: Option<&'static str>,
    /// The two facts the encode-time draw probe republishes when no compiled
    /// state was noted: `(blend_enabled, MTLColorWriteMask)` of the state the
    /// draw encoded with. Its factors are never published from here, because
    /// that probe does not record them.
    pub encoded_state: Option<(bool, u32)>,
    /// The guest's declared blend factors, when the wire carried them.
    pub declared_blend: Option<FragmentBlendFactors>,
    /// Draws the declared state applied to.
    pub declared_draws: u64,
    /// Whether two declarations under this pipeline disagreed.
    pub declared_conflict: bool,
    /// Colour attachment formats the pipeline descriptor declares.
    pub color_formats: Vec<u32>,
    /// The decoded vertex window a producer handed the probe.
    pub vertex: Option<FragmentVertexWindow>,
    /// The fragment stage's inputs a producer handed the probe.
    pub stage: Option<FragmentStageInputs>,
}

/// One bounded ledger slot.
#[derive(Default)]
struct FragmentProbeSlot {
    pipeline_id: u64,
    encoded_blend: Option<FragmentBlendFactors>,
    encoded_blend_absent: Option<&'static str>,
    declared_blend: Option<FragmentBlendFactors>,
    declared_draws: u64,
    declared_conflict: bool,
    vertex: Option<FragmentVertexWindow>,
    stage: Option<FragmentStageInputs>,
}

/// The bounded fragment-probe ledger.
#[derive(Default)]
struct FragmentProbeLog {
    rows: Vec<FragmentProbeSlot>,
    omitted: u64,
}

static FRAGMENT_PROBE_LOG: OnceLock<Mutex<FragmentProbeLog>> = OnceLock::new();

fn fragment_probe_log() -> &'static Mutex<FragmentProbeLog> {
    FRAGMENT_PROBE_LOG.get_or_init(|| Mutex::new(FragmentProbeLog::default()))
}

/// Lines [`fragment_probe_member`] has already written to stderr.
static FRAGMENT_PROBE_LINES: AtomicU64 = AtomicU64::new(0);

/// Records the guest's declared blend state for one drawing pipeline.
///
/// Called from the always-on wire scan with the run of draws one declaration
/// applied to: the encoder's blend state applies to every later draw regardless
/// of the selected pipeline, so the caller passes the pipeline selected when
/// each draw was seen. A later declaration under the same pipeline replaces the
/// stored factors and marks `conflict`, so a title that changes blend mid-frame
/// is visible instead of averaged.
pub fn note_declared_blend(pipeline_id: u64, factors: FragmentBlendFactors, draws: u64) {
    if pipeline_id == 0 {
        return;
    }
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        if let Some(seen) = slot.declared_blend
            && seen != factors
        {
            slot.declared_conflict = true;
        }
        slot.declared_blend = Some(factors);
        slot.declared_draws = slot.declared_draws.saturating_add(draws);
        return;
    }
    if log.rows.len() >= MAX_FRAGMENT_PROBE_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(FragmentProbeSlot {
        pipeline_id,
        declared_blend: Some(factors),
        declared_draws: draws,
        ..FragmentProbeSlot::default()
    });
}

/// Records the decoded vertex window of one draw of `pipeline_id`.
///
/// `bytes` starts at the element the draw reads and holds at most one bounded
/// window; only the numbers [`decode_vertex_window`] derives are retained.
/// Nothing of `bytes` is stored or published.
pub fn note_fragment_vertex_window(
    pipeline_id: u64,
    bytes: &[u8],
    offsets: &VertexAttributeOffsets,
) {
    if pipeline_id == 0 {
        return;
    }
    let window = decode_vertex_window(bytes, offsets);
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        slot.vertex = Some(window);
        return;
    }
    if log.rows.len() >= MAX_FRAGMENT_PROBE_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(FragmentProbeSlot {
        pipeline_id,
        vertex: Some(window),
        ..FragmentProbeSlot::default()
    });
}

/// Records that one draw could not hand the probe a vertex window, and why.
///
/// The stride the decode would have used is published when it is known (`0` is
/// `null`), so a row can distinguish "the slot has no draw-time stride" from
/// "the producer never reached the stream". `reason` is one of the fixed
/// `FRAGMENT_REASON_*` words and names the seam that stopped the decode.
pub fn note_fragment_vertex_window_absent(pipeline_id: u64, stride: u32, reason: &'static str) {
    if pipeline_id == 0 {
        return;
    }
    let window = FragmentVertexWindow {
        offsets: VertexAttributeOffsets {
            stride,
            ..VertexAttributeOffsets::default()
        },
        source: FRAGMENT_SOURCE_NOT_WIRED,
        reason,
        ..FragmentVertexWindow::default()
    };
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        slot.vertex = Some(window);
        return;
    }
    if log.rows.len() >= MAX_FRAGMENT_PROBE_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(FragmentProbeSlot {
        pipeline_id,
        vertex: Some(window),
        ..FragmentProbeSlot::default()
    });
}

/// Records the blend/output state one pipeline's descriptor was actually built
/// with.
///
/// The producer is the descriptor build path: `MTLRenderPipelineState` bakes the
/// per-attachment blend factors and the colour write mask, so a call here is the
/// only way the *compiled* factors (as opposed to the guest's declaration the
/// always-on wire scan records) reach telemetry. `None` means the state names no
/// attachment and the row keeps publishing the declaration alone.
pub fn note_pipeline_blend(pipeline_id: u64, state: &crate::wire_v3::BlendState) {
    if pipeline_id == 0 {
        return;
    }
    let Some(factors) = FragmentBlendFactors::from_wire(state) else {
        return;
    };
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        slot.encoded_blend = Some(factors);
        return;
    }
    if log.rows.len() >= MAX_FRAGMENT_PROBE_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(FragmentProbeSlot {
        pipeline_id,
        encoded_blend: Some(factors),
        ..FragmentProbeSlot::default()
    });
}

/// Records that a pipeline was read and carries no attachment blend state.
///
/// A graphics pipeline keyed on an encode state that names no blend attachment
/// was compiled with blending off; that is a measurement, and the row publishes
/// the reason word instead of `no_encoded_state` so "the state was read and
/// says none" is never confused with "no producer looked".
pub fn note_pipeline_blend_absent(pipeline_id: u64, reason: &'static str) {
    if pipeline_id == 0 {
        return;
    }
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        slot.encoded_blend_absent = Some(reason);
        return;
    }
    if log.rows.len() >= MAX_FRAGMENT_PROBE_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(FragmentProbeSlot {
        pipeline_id,
        encoded_blend_absent: Some(reason),
        ..FragmentProbeSlot::default()
    });
}

/// Records the fragment stage's own inputs for `pipeline_id`.
pub fn note_fragment_stage_inputs(pipeline_id: u64, inputs: FragmentStageInputs) {
    if pipeline_id == 0 {
        return;
    }
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        slot.stage = Some(inputs);
        return;
    }
    if log.rows.len() >= MAX_FRAGMENT_PROBE_ROWS {
        log.omitted = log.omitted.saturating_add(1);
        return;
    }
    log.rows.push(FragmentProbeSlot {
        pipeline_id,
        stage: Some(inputs),
        ..FragmentProbeSlot::default()
    });
}

// ---------------------------------------------------------------------------
// Cycle 31B: the draw-state probe (`draw_state_probe` in `telemetry.json`).
//
// The encode-time probe published blend/write/cull/viewport for *indexed* draws
// only, so a title whose geometry arrives through `Draw` (including the rect
// list expansion) had no state row at all: `p2` (4.4e9 samples) and `p3` (zero)
// could not be compared state-for-state. This probe records the same row for
// every draw kind: the compiled blend the pipeline was built with, the wire's
// own declaration, whether they disagree, the depth compare/write/load/store in
// force, the depth-clip flag, the viewport and the scissor.
//
// One bounded row per pipeline. Every field is a fixed word, a count or a
// number the encoder was actually given; an absent value is `null` with the
// reason word that says why.
// ---------------------------------------------------------------------------

/// Pipelines the draw-state probe publishes.
pub const MAX_DRAW_STATE_ROWS: usize = 8;

/// Hard cap on the serialised `draw_state_probe` member.
pub const MAX_DRAW_STATE_JSON_BYTES: usize = 8 * 1024;

/// Fixed source word: the value is the state the draw was encoded with.
pub const DRAW_STATE_SOURCE_ENCODED: &str = "encoded";
/// Fixed reason word: no draw of this pipeline was encoded with that state.
pub const DRAW_STATE_REASON_NONE: &str = "none";
/// Fixed reason word: no pipeline blend state was available for this draw.
pub const DRAW_STATE_REASON_NO_ENCODED_BLEND: &str = "no_encoded_blend";
/// Fixed reason word: the guest sent no `SetBlendState` under this pipeline.
pub const DRAW_STATE_REASON_NO_WIRE_BLEND: &str = "no_wire_blend_state";
/// Fixed reason word: no depth-stencil state was bound for this draw.
pub const DRAW_STATE_REASON_NO_DEPTH: &str = "no_depth_state";
/// Fixed reason word: no viewport command preceded this draw in its pass.
pub const DRAW_STATE_REASON_NO_VIEWPORT: &str = "no_viewport";
/// Fixed reason word: no scissor command preceded this draw in its pass.
pub const DRAW_STATE_REASON_NO_SCISSOR: &str = "no_scissor";

/// The depth decision one encoded draw ran with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawDepthFacts {
    /// Whether the depth test was enabled.
    pub enabled: bool,
    /// Whether depth writes were enabled.
    pub write: bool,
    /// Fixed name of the compare function (`less`, `always`, …).
    pub compare: &'static str,
}

/// The encoder state one draw was encoded with.
///
/// The producer fills this from the state it is about to hand Metal, so the row
/// is a record of the encode and never a re-derivation from the guest's wire.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawStateRecord {
    /// Command kind word: `draw`, `draw_instanced`, `draw_indexed` or
    /// `draw_indexed_instanced`.
    pub kind: &'static str,
    /// Whether the draw named an index buffer.
    pub indexed: bool,
    /// Whether the pass expanded the draw from a rect list.
    pub rect_list: bool,
    /// The blend state the pipeline was built with.
    pub compiled_blend: Option<FragmentBlendFactors>,
    /// The blend state the wire declared with `SetBlendState`.
    pub declared_blend: Option<FragmentBlendFactors>,
    /// The depth decision in force.
    pub depth: Option<DrawDepthFacts>,
    /// Depth load action word of the pass.
    pub depth_load: &'static str,
    /// Depth store action word of the pass.
    pub depth_store: &'static str,
    /// `DepthClipEnable` of the rasterizer state in force.
    pub depth_clip_enabled: bool,
    /// `MTLViewport` in force, when one was set.
    pub viewport: Option<[f64; 6]>,
    /// `MTLScissorRect` in force, when one was set.
    pub scissor: Option<[u32; 4]>,
}

/// One bounded draw-state row.
#[derive(Debug, Clone, PartialEq)]
struct DrawStateSlot {
    pipeline_id: u64,
    draws: u64,
    indexed_draws: u64,
    rect_list_draws: u64,
    last_kind: &'static str,
    compiled_blend: Option<FragmentBlendFactors>,
    declared_blend: Option<FragmentBlendFactors>,
    blend_mismatch_draws: u64,
    depth: Option<DrawDepthFacts>,
    depth_load: &'static str,
    depth_store: &'static str,
    depth_clip_enabled: bool,
    viewport: Option<[f64; 6]>,
    scissor: Option<[u32; 4]>,
}

impl Default for DrawStateSlot {
    fn default() -> Self {
        Self {
            pipeline_id: 0,
            draws: 0,
            indexed_draws: 0,
            rect_list_draws: 0,
            last_kind: "none",
            compiled_blend: None,
            declared_blend: None,
            blend_mismatch_draws: 0,
            depth: None,
            depth_load: "none",
            depth_store: "none",
            depth_clip_enabled: false,
            viewport: None,
            scissor: None,
        }
    }
}

/// The bounded draw-state ledger.
#[derive(Default)]
struct DrawStateLog {
    rows: Vec<DrawStateSlot>,
    omitted: u64,
}

static DRAW_STATE_LOG: OnceLock<Mutex<DrawStateLog>> = OnceLock::new();

fn draw_state_log() -> &'static Mutex<DrawStateLog> {
    DRAW_STATE_LOG.get_or_init(|| Mutex::new(DrawStateLog::default()))
}

/// Records the encoder state of one draw of `pipeline_id`.
///
/// One row per pipeline: counts accumulate, the state fields describe the most
/// recent draw, and `blend_mismatch_draws` counts the draws whose compiled and
/// declared blend both existed and disagreed. A pipeline past
/// [`MAX_DRAW_STATE_ROWS`] is counted in `omitted`, never silently dropped.
pub fn note_draw_state(pipeline_id: u64, record: &DrawStateRecord) {
    if pipeline_id == 0 {
        return;
    }
    let mut log = draw_state_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let slot = if let Some(slot) = log
        .rows
        .iter_mut()
        .find(|slot| slot.pipeline_id == pipeline_id)
    {
        slot
    } else {
        if log.rows.len() >= MAX_DRAW_STATE_ROWS {
            log.omitted = log.omitted.saturating_add(1);
            return;
        }
        log.rows.push(DrawStateSlot {
            pipeline_id,
            ..DrawStateSlot::default()
        });
        log.rows.last_mut().expect("the row was just pushed")
    };
    slot.draws = slot.draws.saturating_add(1);
    if record.indexed {
        slot.indexed_draws = slot.indexed_draws.saturating_add(1);
    }
    if record.rect_list {
        slot.rect_list_draws = slot.rect_list_draws.saturating_add(1);
    }
    slot.last_kind = record.kind;
    if let Some(compiled) = record.compiled_blend {
        // A later compile under the same pipeline replaces the stored factors;
        // `blend_mismatch_draws` keeps the count of disagreeing draws.
        if let Some(declared) = record.declared_blend
            && compiled != declared
        {
            slot.blend_mismatch_draws = slot.blend_mismatch_draws.saturating_add(1);
        }
        slot.compiled_blend = Some(compiled);
    }
    slot.declared_blend = record.declared_blend.or(slot.declared_blend);
    slot.depth = record.depth.or(slot.depth);
    slot.depth_load = record.depth_load;
    slot.depth_store = record.depth_store;
    slot.depth_clip_enabled = record.depth_clip_enabled;
    slot.viewport = record.viewport;
    slot.scissor = record.scissor;
}

/// Drops every draw-state row. Test-only.
#[cfg(test)]
fn reset_draw_state() {
    let mut log = draw_state_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = DrawStateLog::default();
}

/// One blend-state side of the comparison as JSON.
fn draw_state_blend_json(
    state: Option<FragmentBlendFactors>,
    source: &'static str,
    absent_reason: &'static str,
) -> String {
    match state {
        Some(state) => format!(
            "{{\"known\": true, \"enabled\": {}, \"src_rgb\": \"{}\", \
             \"dst_rgb\": \"{}\", \"rgb_op\": \"{}\", \"src_alpha\": \"{}\", \
             \"dst_alpha\": \"{}\", \"alpha_op\": \"{}\", \
             \"write_mask_wire\": {}, \"write_mask_mtl\": {}, \
             \"source\": \"{}\", \"reason\": \"{}\"}}",
            state.enabled,
            state.src_rgb,
            state.dst_rgb,
            state.rgb_op,
            state.src_alpha,
            state.dst_alpha,
            state.alpha_op,
            state.write_mask,
            state.mask_mtl(),
            source,
            DRAW_STATE_REASON_NONE,
        ),
        None => format!(
            "{{\"known\": false, \"enabled\": null, \"src_rgb\": null, \
             \"dst_rgb\": null, \"rgb_op\": null, \"src_alpha\": null, \
             \"dst_alpha\": null, \"alpha_op\": null, \
             \"write_mask_wire\": null, \"write_mask_mtl\": null, \
             \"source\": \"{}\", \"reason\": \"{}\"}}",
            source, absent_reason,
        ),
    }
}

/// One draw-state row as JSON.
fn draw_state_row_json(row: &DrawStateSlot) -> String {
    let depth = match row.depth {
        Some(depth) => format!(
            "{{\"known\": true, \"enabled\": {}, \"write\": {}, \"compare\": \"{}\", \
             \"load\": \"{}\", \"store\": \"{}\"}}",
            depth.enabled, depth.write, depth.compare, row.depth_load, row.depth_store,
        ),
        None => format!(
            "{{\"known\": false, \"enabled\": null, \"write\": null, \
             \"compare\": null, \"load\": \"{}\", \"store\": \"{}\", \
             \"reason\": \"{}\"}}",
            row.depth_load, row.depth_store, DRAW_STATE_REASON_NO_DEPTH,
        ),
    };
    let viewport = match row.viewport {
        Some(viewport) => {
            let words = viewport
                .iter()
                .map(|value| json_f64(*value))
                .collect::<Vec<_>>()
                .join(",");
            format!("[{words}]")
        }
        None => "null".to_string(),
    };
    let scissor = match row.scissor {
        Some(scissor) => format!(
            "{{\"x\": {}, \"y\": {}, \"width\": {}, \"height\": {}}}",
            scissor[0], scissor[1], scissor[2], scissor[3]
        ),
        None => "null".to_string(),
    };
    format!(
        "{{\"pipeline_id\": {}, \"draws\": {}, \"indexed_draws\": {}, \
         \"rect_list_draws\": {}, \"last_kind\": \"{}\", \
         \"compiled_blend\": {}, \"declared_blend\": {}, \
         \"blend_mismatch_draws\": {}, \"depth\": {}, \
         \"depth_clip_enabled\": {}, \"viewport\": {}, \"scissor\": {}, \
         \"source\": \"{}\"}}",
        row.pipeline_id,
        row.draws,
        row.indexed_draws,
        row.rect_list_draws,
        row.last_kind,
        draw_state_blend_json(
            row.compiled_blend,
            DRAW_STATE_SOURCE_ENCODED,
            DRAW_STATE_REASON_NO_ENCODED_BLEND
        ),
        draw_state_blend_json(
            row.declared_blend,
            FRAGMENT_SOURCE_WIRE,
            DRAW_STATE_REASON_NO_WIRE_BLEND
        ),
        row.blend_mismatch_draws,
        depth,
        row.depth_clip_enabled,
        viewport,
        scissor,
        DRAW_STATE_SOURCE_ENCODED,
    )
}

/// The `draw_state_probe` telemetry member: totals plus one row per pipeline.
///
/// Rows are sorted by pipeline id and trimmed whole from the end when the byte
/// cap is reached, so the member is always one valid object and every trimmed
/// row is counted in `omitted`.
pub fn draw_state_probe_member() -> String {
    let (mut rows, mut omitted) = {
        let log = draw_state_log()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        (log.rows.clone(), log.omitted)
    };
    rows.sort_by_key(|row| row.pipeline_id);
    let mut keep = rows.len();
    loop {
        let body = rows[..keep]
            .iter()
            .map(draw_state_row_json)
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            "\"draw_state_probe\": {{\"rows\": {}, \"omitted\": {}, \"pipelines\": [{body}]}}",
            rows.len(),
            omitted
        );
        if json.len() <= MAX_DRAW_STATE_JSON_BYTES || keep == 0 {
            return json;
        }
        keep -= 1;
        omitted = omitted.saturating_add(1);
    }
}

/// JSON for one viewport number: `null` when it is not finite.
fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        "null".to_string()
    }
}

/// The fixed word of one `MTLPixelFormat` code, or `unknown`.
///
/// The word is the same name the rest of the telemetry uses for a format
/// (`rgba8unorm`, `bgra8unorm`, `depth32float`, …). An unsupported code keeps
/// its numeric `format` in the row and says `unknown` here.
fn pixel_format_word(code: u32) -> &'static str {
    match code {
        70 => "rgba8unorm",
        80 => "bgra8unorm",
        250 => "depth16unorm",
        260 => "depth32float",
        261 => "depth32float_stencil8",
        _ => "unknown",
    }
}

/// JSON array of numbers, or `null` when the value is absent.
fn optional_f32_array(values: Option<&[f32]>) -> String {
    match values {
        Some(values) => {
            let body = values
                .iter()
                .map(|value| json_f32(*value))
                .collect::<Vec<_>>()
                .join(",");
            format!("[{body}]")
        }
        None => "null".to_string(),
    }
}

/// One row's blend/output object.
///
/// `blend` is the compiled side and `declared_blend` the guest's, so a boot can
/// compare them directly. `blend.factors` is non-null only when a producer
/// noted the state the pipeline descriptor was built with; the encode-time
/// draw probe republishes just the enable flag and the mask, and
/// `factors_reason` says so instead of inventing factors.
fn fragment_blend_members(row: &FragmentProbeRow) -> String {
    let (enabled, mask_mtl, factors, factors_reason) = match (row.compiled_blend, row.encoded_state)
    {
        (Some(state), _) => (
            state.enabled.to_string(),
            state.mask_mtl().to_string(),
            fragment_factors_json(state),
            FRAGMENT_REASON_NONE,
        ),
        (None, Some((enabled, mask))) => (
            enabled.to_string(),
            mask.to_string(),
            "null".to_string(),
            FRAGMENT_REASON_NO_COMPILED_BLEND,
        ),
        (None, None) => (
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
            row.compiled_blend_absent
                .unwrap_or(FRAGMENT_REASON_NO_COMPILED_BLEND),
        ),
    };
    let known = enabled != "null";
    let encoded_reason = if known {
        FRAGMENT_REASON_NONE
    } else {
        // A pipeline whose own state was read and carries no blend state says
        // so; only a row nobody reached keeps `no_encoded_state`.
        row.compiled_blend_absent
            .unwrap_or(FRAGMENT_REASON_NO_ENCODED_STATE)
    };
    // Both sides of the comparison are measurements: the state the pipeline was
    // compiled with and the guest's declaration. A row can only mark a mismatch
    // when both exist; `null` says one side is unmeasured.
    let mismatch = match (row.compiled_blend, row.declared_blend) {
        (Some(compiled), Some(declared)) => Some(compiled != declared),
        _ => None,
    };
    let declared_enabled = match row.declared_blend {
        Some(state) => state.enabled.to_string(),
        None => "null".to_string(),
    };
    format!(
        "\"blend\": {{\"known\": {}, \"enabled\": {}, \"mask_mtl\": {}, \
         \"factors\": {}, \"factors_reason\": \"{}\", \
         \"source\": \"{}\", \"reason\": \"{}\", \"mismatch\": {}}}, \
         \"declared_blend\": {}",
        known,
        enabled,
        mask_mtl,
        factors,
        factors_reason,
        FRAGMENT_SOURCE_ENCODED,
        encoded_reason,
        mismatch.map_or_else(|| "null".to_string(), |mismatch| mismatch.to_string()),
        match row.declared_blend {
            Some(state) => format!(
                "{{\"known\": true, \"enabled\": {declared_enabled}, \
                 \"src_rgb\": \"{}\", \"dst_rgb\": \"{}\", \"rgb_op\": \"{}\", \
                 \"src_alpha\": \"{}\", \"dst_alpha\": \"{}\", \"alpha_op\": \"{}\", \
                 \"write_mask\": {}, \"draws\": {}, \"conflict\": {}, \
                 \"source\": \"{}\", \"checked\": \"{}\", \"reason\": \"{}\"}}",
                state.src_rgb,
                state.dst_rgb,
                state.rgb_op,
                state.src_alpha,
                state.dst_alpha,
                state.alpha_op,
                state.write_mask,
                row.declared_draws,
                row.declared_conflict,
                FRAGMENT_SOURCE_WIRE,
                FRAGMENT_DECLARED_CHECKED,
                FRAGMENT_REASON_NONE,
            ),
            None => format!(
                "{{\"known\": false, \"enabled\": null, \"src_rgb\": null, \
                 \"dst_rgb\": null, \"rgb_op\": null, \"src_alpha\": null, \
                 \"dst_alpha\": null, \"alpha_op\": null, \"write_mask\": null, \
                 \"draws\": {}, \"conflict\": false, \"source\": \"{}\", \
                 \"checked\": \"{}\", \"reason\": \"{}\"}}",
                row.declared_draws,
                FRAGMENT_SOURCE_WIRE,
                FRAGMENT_DECLARED_CHECKED,
                FRAGMENT_REASON_NO_WIRE_BLEND,
            ),
        }
    )
}

/// One blend state's factors as a JSON object (no enable flag, no mask).
fn fragment_factors_json(state: FragmentBlendFactors) -> String {
    format!(
        "{{\"src_rgb\": \"{}\", \"dst_rgb\": \"{}\", \"rgb_op\": \"{}\", \
         \"src_alpha\": \"{}\", \"dst_alpha\": \"{}\", \"alpha_op\": \"{}\"}}",
        state.src_rgb,
        state.dst_rgb,
        state.rgb_op,
        state.src_alpha,
        state.dst_alpha,
        state.alpha_op,
    )
}

/// One row's vertex object.
///
/// The colour extent has two producers, and the row names which one it read:
/// a decoded window (the probe's own `uchar_norm4` decode of the bound stream)
/// when a producer handed one over, otherwise the shared draw probe's decoded
/// attribute extent. Both are decodes of the same bytes; neither is a guess.
fn fragment_vertex_members(
    probe: Option<&PipelineProbe>,
    window: Option<FragmentVertexWindow>,
) -> String {
    // The colour attribute's extent already exists in the shared probe: the
    // producer decodes every descriptor attribute through the installed
    // `MTLVertexDescriptor` and publishes its min/max. Lift the `uchar_norm4`
    // one instead of decoding a second time.
    let mut color_attribute: Option<(u32, &'static str, [f32; 4], [f32; 4], u32)> = None;
    // The descriptor can declare the colour attribute while the extent decode
    // produced nothing (a slot bound with a draw-time stride has no declared
    // stride to decode with). The two facts are published separately so
    // "declared" is never mistaken for "measured".
    let mut declared_format: Option<&'static str> = None;
    let mut layout_known = false;
    if let Some(probe) = probe
        && let Some(vmvd) = probe.vmvd.as_ref()
    {
        layout_known = true;
        for (index, format) in vmvd.formats.iter().enumerate() {
            if *format != "uchar_norm4" {
                continue;
            }
            declared_format = Some(format);
            if let Some(extent) = probe.attribute_extents.get(index) {
                color_attribute = Some((
                    extent.attribute,
                    format,
                    extent.min,
                    extent.max,
                    extent.vertices,
                ));
            }
            break;
        }
    }
    // The extent is known exactly when `color_min` is non-null; the row says
    // which producer measured it rather than repeating the flag.
    let decoded = window.filter(|window| window.vertices > 0);
    let (min, max, vertices, color_source, color_reason) = match (decoded, color_attribute) {
        (Some(window), _) => (
            optional_f32_array(Some(&window.color_min)),
            optional_f32_array(Some(&window.color_max)),
            window.vertices.to_string(),
            FRAGMENT_SOURCE_VERTEX_WINDOW,
            FRAGMENT_REASON_NONE,
        ),
        (None, Some((_, _, min, max, vertices))) => (
            optional_f32_array(Some(&min)),
            optional_f32_array(Some(&max)),
            vertices.to_string(),
            FRAGMENT_SOURCE_EXTENTS,
            FRAGMENT_REASON_NONE,
        ),
        // A producer reached the stream and the decode produced nothing: the
        // exact reason it recorded is republished, so an absent window is never
        // read as a zero extent.
        (None, None) if window.is_some() => {
            let window = window.expect("guarded by is_some");
            (
                "null".to_string(),
                "null".to_string(),
                "0".to_string(),
                window.source,
                window.reason,
            )
        }
        (None, None) => (
            "null".to_string(),
            "null".to_string(),
            "0".to_string(),
            FRAGMENT_SOURCE_NOT_WIRED,
            if !layout_known {
                FRAGMENT_REASON_NO_PIPELINE_ROW
            } else if declared_format.is_some() {
                FRAGMENT_REASON_NO_DECODED_EXTENT
            } else {
                FRAGMENT_REASON_NO_COLOUR_ATTRIBUTE
            },
        ),
    };
    let attribute = color_attribute.map_or_else(
        || "null".to_string(),
        |(attribute, _, _, _, _)| attribute.to_string(),
    );
    // A decoded window was read through this probe's own `uchar_norm4` colour
    // contract and a descriptor summary names it directly, so the format is
    // published whenever either is known.
    let format = color_attribute
        .map(|(_, format, _, _, _)| format)
        .or(declared_format)
        .unwrap_or(if decoded.is_some() {
            "uchar_norm4"
        } else {
            "none"
        });
    let stride = window
        .map(|window| window.offsets.stride)
        .filter(|stride| *stride > 0)
        .map(|stride| stride.to_string())
        .or_else(|| {
            probe
                .and_then(|probe| probe.effective_wire_stride)
                .map(|stride| stride.to_string())
        });
    let samples = match (decoded, window) {
        (Some(window), _) => format!(
            "{{\"vertices\": {}, \"finite\": {}, \
             \"color\": {}, \"position\": {}, \"uv\": {}, \
             \"source\": \"{}\", \"reason\": \"{}\"}}",
            window.vertices,
            window.finite,
            json_matrix_4(&window.color),
            json_matrix_3(&window.position),
            json_matrix_2(&window.uv),
            window.source,
            window.reason,
        ),
        // A producer reached the stream but decoded no vertex: the matrices stay
        // `null` so four zeros can never be read as a measured black, and the
        // recorded reason is republished.
        (None, Some(window)) => format!(
            "{{\"vertices\": 0, \"finite\": false, \
             \"color\": null, \"position\": null, \"uv\": null, \
             \"source\": \"{}\", \"reason\": \"{}\"}}",
            window.source, window.reason,
        ),
        (None, None) => format!(
            "{{\"vertices\": 0, \"finite\": false, \
             \"color\": null, \"position\": null, \"uv\": null, \
             \"source\": \"{}\", \"reason\": \"{}\"}}",
            FRAGMENT_SOURCE_NOT_WIRED, FRAGMENT_REASON_NO_VERTEX_WINDOW,
        ),
    };
    format!(
        "\"vertex\": {{\"color_attribute\": {}, \"color_format\": \"{}\", \
         \"color_min\": {}, \"color_max\": {}, \"color_vertices\": {}, \
         \"color_source\": \"{}\", \"color_reason\": \"{}\", \
         \"stride\": {}, \"samples\": {}}}",
        attribute,
        format,
        min,
        max,
        vertices,
        color_source,
        color_reason,
        stride.map_or_else(|| "null".to_string(), |stride| stride),
        samples,
    )
}

/// One row's fragment-stage object.
///
/// The argument buffer and the pixel program are published separately: the
/// scan of the bytes the host uploads is a measurement, while the program's own
/// write/read facts come from a producer this host may not reach. An absent
/// pair of numbers keeps its named reason instead of a zero.
fn fragment_stage_members(stage: Option<FragmentStageInputs>) -> String {
    let flag =
        |value: Option<bool>| value.map_or_else(|| "null".to_string(), |value| value.to_string());
    match stage {
        Some(stage) => {
            let (nonzero, scan, total, textures, samplers, source, argbuf_reason) =
                match stage.argbuf {
                    Some(argbuf) => (
                        argbuf.nonzero_words.to_string(),
                        argbuf.scan_words.to_string(),
                        argbuf.total_bytes.to_string(),
                        argbuf.textures.to_string(),
                        argbuf.samplers.to_string(),
                        argbuf.source,
                        argbuf.reason,
                    ),
                    None => (
                        "null".to_string(),
                        "null".to_string(),
                        "null".to_string(),
                        "null".to_string(),
                        "null".to_string(),
                        FRAGMENT_SOURCE_NOT_WIRED,
                        stage.argbuf_reason,
                    ),
                };
            format!(
                "\"fragment\": {{\"argbuf_nonzero_words\": {}, \
                 \"argbuf_scan_words\": {}, \"argbuf_total_bytes\": {}, \
                 \"textures\": {}, \"samplers\": {}, \
                 \"written_mask\": {}, \"writes_target0\": {}, \
                 \"reads_stage_in\": {}, \"reads_texture\": {}, \
                 \"reads_constant_buffer\": {}, \"source\": \"{}\", \"reason\": \"{}\", \
                 \"argbuf_reason\": \"{}\", \"program_reason\": \"{}\"}}",
                nonzero,
                scan,
                total,
                textures,
                samplers,
                stage
                    .written_mask
                    .map_or_else(|| "null".to_string(), |mask| mask.to_string()),
                flag(stage.writes_target0),
                flag(stage.reads_stage_in),
                flag(stage.reads_texture),
                flag(stage.reads_constant_buffer),
                source,
                argbuf_reason,
                argbuf_reason,
                stage.program_reason,
            )
        }
        None => format!(
            "\"fragment\": {{\"argbuf_nonzero_words\": null, \
             \"argbuf_scan_words\": null, \"argbuf_total_bytes\": null, \
             \"textures\": null, \"samplers\": null, \"written_mask\": null, \
             \"writes_target0\": null, \"reads_stage_in\": null, \
             \"reads_texture\": null, \"reads_constant_buffer\": null, \
             \"source\": \"{}\", \"reason\": \"{}\", \
             \"argbuf_reason\": \"{}\", \"program_reason\": \"{}\"}}",
            FRAGMENT_SOURCE_NOT_WIRED,
            FRAGMENT_REASON_NO_STAGE_PRODUCER,
            FRAGMENT_REASON_NO_STAGE_PRODUCER,
            FRAGMENT_REASON_NO_STAGE_PRODUCER,
        ),
    }
}

/// `[[a,b,c,d], ...]` with JSON-safe numbers.
fn json_matrix_4(values: &[[f32; 4]; FRAGMENT_PROBE_VERTEX_SAMPLES]) -> String {
    let rows = values
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(|v| json_f32(*v))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{rows}]")
}

/// `[[a,b,c], ...]` with JSON-safe numbers.
fn json_matrix_3(values: &[[f32; 3]; FRAGMENT_PROBE_VERTEX_SAMPLES]) -> String {
    let rows = values
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(|v| json_f32(*v))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{rows}]")
}

/// `[[a,b], ...]` with JSON-safe numbers.
fn json_matrix_2(values: &[[f32; 2]; FRAGMENT_PROBE_VERTEX_SAMPLES]) -> String {
    let rows = values
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(|v| json_f32(*v))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("[{rows}]")
}

/// One row of the published member.
fn fragment_row_json(row: &FragmentProbeRow, probe: Option<&PipelineProbe>) -> String {
    let format = row.color_formats.first().copied();
    let format_reason = if format.is_some() {
        FRAGMENT_REASON_NONE
    } else {
        // A retained row with no colour format is a different fact from a
        // pipeline no ledger saw, and the row says which.
        FRAGMENT_REASON_NO_COLOUR_FORMAT
    };
    let formats = row
        .color_formats
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"pipeline_id\": {}, {}, \
         \"format\": {}, \"format_word\": \"{}\", \
         \"format_source\": \"{}\", \"format_reason\": \"{}\", \
         \"color_formats\": [{}], {}}}",
        row.pipeline_id,
        fragment_blend_members(row),
        format.map_or_else(|| "null".to_string(), |code| code.to_string()),
        format.map_or("none", |code| pixel_format_word(code)),
        FRAGMENT_SOURCE_DESCRIPTOR,
        format_reason,
        formats,
        {
            let vertex = fragment_vertex_members(probe, row.vertex);
            let stage = fragment_stage_members(row.stage);
            format!("{vertex}, {stage}")
        }
    )
}

/// The bounded log line of one fragment-probe row.
fn fragment_row_line(row: &FragmentProbeRow) -> String {
    let blend = match (row.compiled_blend, row.encoded_state) {
        (Some(state), _) => Some((state.enabled, format!("0x{:X}", state.mask_mtl()))),
        (None, Some((enabled, mask))) => Some((enabled, format!("0x{mask:X}"))),
        (None, None) => row
            .declared_blend
            .map(|state| (state.enabled, format!("0x{:X}", state.mask_mtl()))),
    };
    let format = row
        .color_formats
        .first()
        .copied()
        .map_or("none", pixel_format_word);
    let color_max = row
        .vertex
        .filter(|window| window.vertices > 0)
        .map(|window| {
            window
                .color_max
                .iter()
                .map(|value| format!("{value:.1}"))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_else(|| "null".to_string());
    let (argbuf_words, textures, writes_target) = match row.stage {
        Some(stage) => (
            stage.argbuf.map_or_else(
                || "null".to_string(),
                |argbuf| argbuf.nonzero_words.to_string(),
            ),
            stage
                .argbuf
                .map_or_else(|| "null".to_string(), |argbuf| argbuf.textures.to_string()),
            stage
                .writes_target0
                .map_or_else(|| "null".to_string(), |writes| u8::from(writes).to_string()),
        ),
        None => ("null".to_string(), "null".to_string(), "null".to_string()),
    };
    let (blend_word, mask_word) = match blend {
        Some((enabled, mask)) => (if enabled { "on" } else { "off" }, mask),
        None => ("unknown", "none".to_string()),
    };
    format!(
        "fragment_probe pipeline={} blend={} write_mask={} fmt={} \
         vertex_color_max={} argbuf_words={} textures={} writes_target={}",
        row.pipeline_id,
        blend_word,
        mask_word,
        format,
        color_max,
        argbuf_words,
        textures,
        writes_target,
    )
}

/// The fragment probe as the `fragment_probe` telemetry member.
///
/// The rows are the union of every pipeline the shared draw probe, the
/// pipeline/pass census and this ledger retained, sorted by id and bounded by
/// [`MAX_FRAGMENT_PROBE_ROWS`]. Reading it never arms the tracer, never reads a
/// guest buffer and never waits on a submission; it is called once when the
/// host serialises `telemetry.json`.
pub fn fragment_probe_member() -> String {
    let probes = crate::macos::draw_probe::snapshot();
    let pass_rows = crate::macos::device::pipeline_pass_census::snapshot().0;
    let (slots, omitted) = {
        let log = fragment_probe_log()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        (
            log.rows
                .iter()
                .map(|slot| FragmentProbeSlot {
                    pipeline_id: slot.pipeline_id,
                    encoded_blend: slot.encoded_blend,
                    encoded_blend_absent: slot.encoded_blend_absent,
                    declared_blend: slot.declared_blend,
                    declared_draws: slot.declared_draws,
                    declared_conflict: slot.declared_conflict,
                    vertex: slot.vertex,
                    stage: slot.stage,
                })
                .collect::<Vec<_>>(),
            log.omitted,
        )
    };
    let mut ids: Vec<u64> = slots.iter().map(|slot| slot.pipeline_id).collect();
    ids.extend(probes.iter().map(|(id, _)| *id));
    ids.extend(pass_rows.iter().map(|row| row.pipeline_id));
    ids.sort_unstable();
    ids.dedup();
    ids.retain(|id| *id != 0);
    let total = ids.len();
    ids.truncate(MAX_FRAGMENT_PROBE_ROWS);
    let rows: Vec<FragmentProbeRow> = ids
        .iter()
        .map(|id| {
            let slot = slots.iter().find(|slot| slot.pipeline_id == *id);
            FragmentProbeRow {
                pipeline_id: *id,
                compiled_blend: None,
                compiled_blend_absent: None,
                encoded_state: None,
                declared_blend: slot.and_then(|slot| slot.declared_blend),
                declared_draws: slot.map_or(0, |slot| slot.declared_draws),
                declared_conflict: slot.is_some_and(|slot| slot.declared_conflict),
                color_formats: pass_rows
                    .iter()
                    .find(|row| row.pipeline_id == *id)
                    .map(|row| row.pipeline_color_formats.clone())
                    .unwrap_or_default(),
                vertex: slot.and_then(|slot| slot.vertex),
                stage: slot.and_then(|slot| slot.stage),
            }
        })
        .map(|mut row| {
            // A producer may have noted the state the descriptor was built
            // with; otherwise the shared probe contributes the two facts a
            // draw encodes with (on the content-hashed path that is the
            // pipeline's own baked blend state). `blend` and `declared_blend`
            // then sit side by side for comparison.
            row.compiled_blend = slots
                .iter()
                .find(|slot| slot.pipeline_id == row.pipeline_id)
                .and_then(|slot| slot.encoded_blend);
            if row.compiled_blend.is_none() {
                row.compiled_blend_absent = slots
                    .iter()
                    .find(|slot| slot.pipeline_id == row.pipeline_id)
                    .and_then(|slot| slot.encoded_blend_absent);
                let probe = probes.iter().find(|(id, _)| *id == row.pipeline_id);
                row.encoded_state = probe
                    .and_then(|(_, probe)| probe.state)
                    .map(|state| (state.blend_enabled, state.color_write_mask));
            }
            row
        })
        .collect();
    let mut keep = rows.len();
    loop {
        let body = rows[..keep]
            .iter()
            .map(|row| {
                let probe = probes.iter().find(|(id, _)| *id == row.pipeline_id);
                fragment_row_json(row, probe.map(|(_, probe)| probe))
            })
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            "\"fragment_probe\": {{\"rows\": {keep}, \"omitted\": {}, \"pipelines\": [{body}]}}",
            omitted.saturating_add((total.saturating_sub(keep)) as u64),
        );
        if json.len() <= MAX_FRAGMENT_PROBE_JSON_BYTES || keep == 0 {
            log_fragment_rows(&rows[..keep]);
            return json;
        }
        keep -= 1;
    }
}

/// Writes one bounded log line per pipeline, once per process.
///
/// The host writes `telemetry.json` once, so a boot carries one line per
/// drawing pipeline; the atomic keeps a second write (a test, a resumed
/// daemon) from appending a second set.
fn log_fragment_rows(rows: &[FragmentProbeRow]) {
    for row in rows {
        if FRAGMENT_PROBE_LINES.fetch_add(1, Ordering::Relaxed) >= MAX_FRAGMENT_PROBE_ROWS as u64 {
            return;
        }
        eprintln!("{}", fragment_row_line(row));
    }
}

/// Clears the fragment-probe ledger. Test-only seam, also used by [`reset`].
#[doc(hidden)]
pub fn reset_fragment_probe() {
    let mut log = fragment_probe_log()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    *log = FragmentProbeLog::default();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tracer_is_off_without_a_truthy_flag() {
        assert!(!enabled_from(None));
        assert!(!enabled_from(Some("")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("false")));
        for value in ["1", "true", " on ", "yes", "ON"] {
            assert!(enabled_from(Some(value)), "{value:?} arms the tracer");
        }
    }

    /// The work-detail-only seam records wire detail without arming the device
    /// tracer (whose traced `commit_async` wait stalled the multi-case GPU
    /// proof), and counts indexed draws of refused submissions.
    #[test]
    fn work_details_only_records_without_arming_the_device_tracer() {
        use crate::wire_v3::{BeginRenderPass, ColorAttachment, DrawIndexedState, LoadOp, StoreOp};
        reset();
        assert!(!enabled(), "the device tracer stays off");
        set_work_details_only(true);
        assert!(!enabled(), "the seam never arms the device tracer");
        let commands = vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                }],
                depth_stencil: None,
            }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }),
        ];
        note_submission_work(&commands);
        let evidence = work_trace_evidence();
        assert_eq!(evidence.indexed_traced, 1, "{evidence:?}");
        assert_eq!(evidence.clears_pass_load, 1, "{evidence:?}");
        assert_eq!(evidence.clears_folded, 0, "{evidence:?}");
        assert_eq!(evidence.clears_traced, 1, "{evidence:?}");
        assert_eq!(evidence.refused_indexed, 0);
        note_refused_work(&commands);
        assert_eq!(work_trace_evidence().refused_indexed, 1);
        reset();
        assert!(!work_details_enabled());
        assert!(work_trace_evidence().is_empty());
    }

    /// One prepared submission: select `pipeline_id`, bind a 16-bit index
    /// buffer, then encode `draws` indexed draws.
    fn prepared_indexed_submission(pipeline_id: u64, draws: u32) -> Vec<CommandV3> {
        use crate::wire_v3::{
            BeginRenderPass, ColorAttachment, DrawIndexedState, IndexBufferBinding, IndexFormat,
            LoadOp, PipelineRef, StoreOp,
        };
        let mut commands = vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                }],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
            CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: 3,
                generation: 1,
                offset: 0,
                length: 64,
                format: IndexFormat::Uint16,
            }),
        ];
        for start_index in 0..draws {
            commands.push(CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index,
                base_vertex: 0,
                start_instance: 0,
            }));
        }
        commands
    }

    /// A pass whose only draws are indexed increments `draw_indexed_encoded`,
    /// leaves `draws_encoded` at zero and counts one distinct pipeline.
    #[test]
    fn indexed_only_pass_counts_draw_indexed_and_not_draws() {
        reset();
        set_work_details_only(true);
        note_submission_work(&prepared_indexed_submission(7, 3));
        let evidence = work_trace_evidence();
        assert_eq!(evidence.draws_prepared, 0, "{evidence:?}");
        assert_eq!(evidence.draw_indexed_prepared, 3, "{evidence:?}");
        assert_eq!(evidence.draws_encoded, 0, "{evidence:?}");
        assert_eq!(evidence.draw_indexed_encoded, 3, "{evidence:?}");
        assert_eq!(evidence.refused_draws, 0, "{evidence:?}");
        assert_eq!(evidence.refused_indexed, 0, "{evidence:?}");
        assert_eq!(evidence.unique_pipelines_drawn, 1, "{evidence:?}");
        assert_eq!(evidence.draws_without_pipeline, 0, "{evidence:?}");
        assert_eq!(evidence.indexed_traced, 3, "all three rows fit the cap");
        assert_eq!(evidence.indexed_dropped, 0, "nothing was dropped");
        reset();
    }

    /// A refused submission's indexed draws are counted as refused and never
    /// folded into `draw_indexed_encoded`; its pipeline no longer counts as
    /// drawn.
    #[test]
    fn refused_submission_moves_its_draws_out_of_the_encoded_counts() {
        reset();
        set_work_details_only(true);
        let commands = prepared_indexed_submission(11, 4);
        note_submission_work(&commands);
        assert_eq!(work_trace_evidence().draw_indexed_encoded, 4);
        assert_eq!(work_trace_evidence().unique_pipelines_drawn, 1);
        note_refused_work(&commands);
        let evidence = work_trace_evidence();
        assert_eq!(evidence.draw_indexed_encoded, 0, "{evidence:?}");
        assert_eq!(evidence.draws_encoded, 0, "{evidence:?}");
        assert_eq!(evidence.refused_indexed, 4, "{evidence:?}");
        assert_eq!(evidence.refused_draws, 4, "{evidence:?}");
        assert_eq!(evidence.draw_indexed_prepared, 4, "{evidence:?}");
        assert_eq!(evidence.unique_pipelines_drawn, 0, "{evidence:?}");

        // The retry is a second prepared submission and encodes again.
        note_submission_work(&commands);
        let retried = work_trace_evidence();
        assert_eq!(retried.draw_indexed_encoded, 4, "{retried:?}");
        assert_eq!(retried.unique_pipelines_drawn, 1, "{retried:?}");
        reset();
    }

    /// Distinct pipeline selections are counted once each, in first-seen
    /// order, and stay bounded.
    #[test]
    fn unique_pipelines_drawn_counts_distinct_selections() {
        reset();
        set_work_details_only(true);
        note_submission_work(&prepared_indexed_submission(21, 1));
        note_submission_work(&prepared_indexed_submission(21, 2));
        note_submission_work(&prepared_indexed_submission(22, 1));
        let evidence = work_trace_evidence();
        assert_eq!(evidence.unique_pipelines_drawn, 2, "{evidence:?}");
        assert_eq!(evidence.draw_indexed_encoded, 4, "{evidence:?}");
        assert_eq!(evidence.draws_pipeline_not_retained, 0, "{evidence:?}");
        reset();
    }

    /// The six indexed-draw readiness members are present with zero values on
    /// a process that saw no draw, and the object is balanced.
    #[test]
    fn zero_draw_encoding_json_is_parseable_and_bounded() {
        reset();
        set_work_details_only(true);
        let evidence = work_trace_evidence();
        assert_eq!(evidence.draws_encoded, 0);
        assert_eq!(evidence.draw_indexed_encoded, 0);
        assert_eq!(evidence.unique_pipelines_drawn, 0);
        assert_eq!(evidence.rt_nonzero_bytes, 0);
        assert_eq!(evidence.distinct_pixels_after_draws, 0);
        assert_eq!(evidence.sampled_textures_zero, 0);

        let json = evidence.json_value();
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        for member in [
            "\"draws_encoded\": 0",
            "\"draw_indexed_encoded\": 0",
            "\"unique_pipelines_drawn\": 0",
            "\"rt_nonzero_bytes\": 0",
            "\"distinct_pixels_after_draws\": 0",
            "\"sampled_textures_zero\": 0",
            "\"refused_indexed\": 0",
        ] {
            assert!(json.contains(member), "{member} missing from {json}");
        }
        let mut depth = 0i32;
        for character in json.chars() {
            match character {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    assert!(depth >= 0, "unbalanced object: {json}");
                }
                _ => {}
            }
        }
        assert_eq!(depth, 0, "balanced object: {json}");
        // Reading the evidence twice never grows it.
        assert_eq!(evidence.json_value(), work_trace_evidence().json_value());
        reset();
    }

    /// Many indexed draws keep the retained rows and the pipeline list at
    /// their caps while every counter stays exact.
    #[test]
    fn many_indexed_draws_keep_the_evidence_bounded() {
        reset();
        set_work_details_only(true);
        let draws = (MAX_TRACED_DETAILS as u32) + 15;
        note_submission_work(&prepared_indexed_submission(31, draws));
        let evidence = work_trace_evidence();
        assert_eq!(evidence.indexed_traced, MAX_TRACED_DETAILS as u64);
        assert_eq!(
            evidence.indexed_dropped,
            u64::from(draws) - MAX_TRACED_DETAILS as u64
        );
        assert_eq!(evidence.draw_indexed_prepared, u64::from(draws));
        assert_eq!(evidence.draw_indexed_encoded, u64::from(draws));
        assert_eq!(evidence.indexed_draws.len(), MAX_TRACED_DETAILS);
        assert_eq!(evidence.unique_pipelines_drawn, 1);
        assert!(evidence.json_value().len() < 64 * 1024, "bounded JSON");
        reset();
    }

    /// Cycle 22: the pure scan names the exact parameters of an indexed draw,
    /// a 3D dispatch and both clear kinds; the published lines keep their own
    /// prefixes so the boot digest's `draw_trace` vocabulary is unchanged.
    #[test]
    fn submission_work_drafts_name_indexed_dispatch_and_clear() {
        use crate::wire::Dispatch3d;
        use crate::wire_v3::{
            BeginRenderPass, ClearDepthStencilView, ClearRenderTargetView, ColorAttachment,
            DepthStencilAttachment, DrawIndexedState, IndexBufferBinding, IndexFormat, LoadOp,
            StoreOp,
        };
        let commands = vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.25, 0.5, 0.75, 1.0],
                }],
                depth_stencil: Some(DepthStencilAttachment {
                    allocation_id: 2,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    depth_load: LoadOp::Clear,
                    depth_store: StoreOp::Store,
                    clear_depth: 0.25,
                    stencil_load: LoadOp::DontCare,
                    stencil_store: StoreOp::DontCare,
                    clear_stencil: 0,
                }),
            }),
            CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: 3,
                generation: 1,
                offset: 0,
                length: 64,
                format: IndexFormat::Uint16,
            }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 2,
                base_vertex: 4,
                start_instance: 3,
            }),
            CommandV3::Dispatch3d(Dispatch3d {
                pipeline_id: 9,
                group_counts: [2, 3, 4],
                threads_per_group: [8, 8, 1],
                bindings: Vec::new(),
            }),
            CommandV3::ClearRenderTargetView(ClearRenderTargetView {
                slot: 1,
                rect: None,
                color: [0.0, 1.0, 0.0, 1.0],
            }),
            CommandV3::ClearDepthStencilView(ClearDepthStencilView {
                depth: Some(0.75),
                stencil: None,
                rect: None,
            }),
            CommandV3::EndRenderPass,
        ];
        let drafts = submission_work_drafts(&commands);
        assert_eq!(drafts.len(), 6, "{drafts:?}");

        let WorkDraft::Clear(pass_color) = drafts[0] else {
            panic!("the pass-load colour clear is first: {drafts:?}");
        };
        assert_eq!(pass_color.kind, CLEAR_KIND_COLOR);
        assert_eq!(pass_color.plane, CLEAR_PLANE_COLOR);
        assert_eq!(pass_color.slot, 0);
        assert_eq!(pass_color.folded, CLEAR_FOLD_PASS_LOAD);
        assert!(pass_color.full);
        assert_eq!(pass_color.color, [0.25, 0.5, 0.75, 1.0]);

        let WorkDraft::Clear(pass_depth) = drafts[1] else {
            panic!("the pass-load depth clear is second: {drafts:?}");
        };
        assert_eq!(pass_depth.kind, CLEAR_KIND_DEPTH_STENCIL);
        assert_eq!(pass_depth.plane, CLEAR_PLANE_DEPTH);
        assert_eq!(pass_depth.slot, u16::MAX);
        assert_eq!(pass_depth.depth, Some(0.25));

        let WorkDraft::Indexed(indexed) = drafts[2] else {
            panic!("the indexed draw is third: {drafts:?}");
        };
        assert_eq!(indexed.index_count, 6);
        assert_eq!(indexed.instance_count, 1);
        assert_eq!(indexed.first_index, 2);
        assert_eq!(indexed.base_vertex, 4);
        assert_eq!(indexed.first_instance, 3);
        assert_eq!(indexed.index_format, INDEX_FORMAT_UINT16);
        assert_eq!(indexed.index_element_bytes, 2);
        for expected in [
            "draw_trace_indexed ordinal=",
            "index_count=6",
            "instance_count=1",
            "first_index=2",
            "base_vertex=4",
            "first_instance=3",
            "index_format=u16",
            "index_bytes=2",
        ] {
            assert!(
                indexed.line().contains(expected),
                "{expected} missing from {}",
                indexed.line()
            );
        }

        let WorkDraft::Dispatch(dispatch) = drafts[3] else {
            panic!("the dispatch is fourth: {drafts:?}");
        };
        assert_eq!(dispatch.mode, DISPATCH_MODE_GROUPS);
        assert_eq!(dispatch.group_counts, [2, 3, 4]);
        assert_eq!(dispatch.threads_per_group, [8, 8, 1]);
        assert_eq!(dispatch.total_threads, 2 * 3 * 4 * 8 * 8);
        for expected in [
            "draw_trace_dispatch ordinal=",
            "mode=groups",
            "groups=2,3,4",
            "threadgroup=8,8,1",
            "threads=1536",
        ] {
            assert!(
                dispatch.line().contains(expected),
                "{expected} missing from {}",
                dispatch.line()
            );
        }

        let WorkDraft::Clear(continuation) = drafts[4] else {
            panic!("the explicit colour clear is fifth: {drafts:?}");
        };
        assert_eq!(continuation.kind, CLEAR_KIND_COLOR);
        assert_eq!(continuation.slot, 1);
        assert_eq!(continuation.folded, CLEAR_FOLD_CONTINUATION);
        assert!(!continuation.merged_with_previous);

        let WorkDraft::Clear(depth_continuation) = drafts[5] else {
            panic!("the explicit depth clear is sixth: {drafts:?}");
        };
        assert_eq!(depth_continuation.plane, CLEAR_PLANE_DEPTH);
        assert_eq!(depth_continuation.folded, CLEAR_FOLD_CONTINUATION);
        assert!(
            depth_continuation.merged_with_previous,
            "adjacent clears merge into one continuation: {depth_continuation:?}"
        );
        for expected in [
            "draw_trace_clear ordinal=",
            "kind=color",
            "slot=1",
            "plane=color",
            "full=1",
            "rect=none",
            "folded=continuation",
            "color=0,1,0,1",
        ] {
            assert!(
                continuation.line().contains(expected),
                "{expected} missing from {}",
                continuation.line()
            );
        }
    }

    /// Detail retention is bounded per family and counts what it drops.
    #[test]
    fn a_work_trace_log_is_bounded_per_family() {
        let mut log = WorkTraceLog::default();
        for index in 0..MAX_TRACED_DETAILS + 2 {
            let line = log.push(WorkDraft::Clear(ClearDetail {
                ordinal: 0,
                kind: CLEAR_KIND_COLOR,
                slot: 0,
                plane: CLEAR_PLANE_COLOR,
                full: true,
                rect: None,
                folded: CLEAR_FOLD_PASS_LOAD,
                merged_with_previous: false,
                depth: None,
                stencil: None,
                color: [index as f32, 0.0, 0.0, 1.0],
            }));
            assert_eq!(line.is_some(), index < MAX_TRACED_DETAILS);
        }
        let evidence = log.evidence();
        assert_eq!(evidence.clears_traced, MAX_TRACED_DETAILS as u64);
        assert_eq!(evidence.clears_dropped, 2);
        assert_eq!(evidence.clears.len(), MAX_TRACED_DETAILS);
        assert_eq!(evidence.clears[0].ordinal, 1);
        assert_eq!(
            evidence.clears[MAX_TRACED_DETAILS - 1].ordinal,
            MAX_TRACED_DETAILS as u32
        );
        assert_eq!(evidence.indexed_traced, 0);
        assert_eq!(evidence.dispatches_traced, 0);
        // The JSON is one bounded object with its counts first.
        let json = evidence.json_value();
        assert!(json.starts_with("{\"indexed_traced\": 0"), "{json}");
        assert!(json.contains("\"clears_dropped\": 2"), "{json}");
        assert!(json.contains("\"folded\": \"pass-load\""), "{json}");
        // Every retained clear is a pass-load clear here: encoded counts all of
        // them, folded counts none.
        assert_eq!(evidence.clears_pass_load, MAX_TRACED_DETAILS as u64);
        assert_eq!(evidence.clears_folded, 0);
        assert!(json.contains("\"clear_ops_folded\": 0"), "{json}");
        assert!(
            json.contains(&format!("\"clear_ops_encoded\": {}", MAX_TRACED_DETAILS)),
            "{json}"
        );
    }

    /// The detail lines never impersonate the encoder `draw_trace` line, so the
    /// boot digest's by-kind vocabulary and malformed-line count keep their
    /// meaning.
    #[test]
    fn work_detail_lines_use_their_own_prefixes() {
        let indexed = IndexedDrawDetail {
            ordinal: 1,
            index_count: 2,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
            index_format: INDEX_FORMAT_UINT32,
            index_element_bytes: 4,
            pipeline_id: 0,
            index_stride: 4,
            vertex_buffer: IndexedBufferDetail::default(),
            index_buffer: IndexedBufferDetail::default(),
            viewport: None,
            scissor: None,
            clear_color: None,
            rt_is_swapchain: None,
            bound_tables: 0,
            inert_tables: 0,
            inert_constants: 0,
            root: RootArgumentEvidence::default(),
        };
        let dispatch = DispatchDetail {
            ordinal: 1,
            mode: DISPATCH_MODE_THREADS,
            group_counts: [0, 0, 0],
            threads_per_group: [64, 1, 1],
            total_threads: 1024,
        };
        let clear = ClearDetail {
            ordinal: 1,
            kind: CLEAR_KIND_COLOR,
            slot: 0,
            plane: CLEAR_PLANE_COLOR,
            full: true,
            rect: None,
            folded: CLEAR_FOLD_PASS_LOAD,
            merged_with_previous: false,
            depth: None,
            stencil: None,
            color: [0.0; 4],
        };
        assert!(indexed.line().starts_with("draw_trace_indexed "));
        assert!(dispatch.line().starts_with("draw_trace_dispatch "));
        assert!(clear.line().starts_with("draw_trace_clear "));
        // A whitespace-delimited `draw_trace` token would be counted by the
        // digest as a draw record and inflate `malformed_lines`.
        for line in [indexed.line(), dispatch.line(), clear.line()] {
            assert!(
                !line.split_whitespace().any(|token| token == "draw_trace"),
                "{line}"
            );
            assert!(!line.contains('\n'), "{line}");
        }
    }

    #[test]
    fn counters_bump_independently_and_snapshot() {
        let counters = EncodeCounters::default();
        counters.bump_draw();
        counters.bump_draw_indexed();
        counters.bump_dispatch();
        counters.bump_mesh_dispatch();
        counters.bump_indirect();
        counters.bump_render_pass();
        counters.bump_clear();
        let snapshot = counters.snapshot();
        assert_eq!(snapshot.draws, 1);
        assert_eq!(snapshot.draws_indexed, 1);
        assert_eq!(snapshot.total_draws(), 3);
        assert_eq!(snapshot.dispatches, 1);
        assert_eq!(snapshot.mesh_dispatches, 1);
        assert_eq!(snapshot.indirect, 1);
        assert_eq!(snapshot.render_passes, 1);
        assert_eq!(snapshot.clear_ops, 1);
        assert!(snapshot.json_fields().contains("\"draws_encoded\": 1"));
    }

    #[test]
    fn trace_state_bounds_records_and_passes() {
        let mut state = TraceState::default();
        for ordinal in 1..=MAX_TRACED_WORK {
            let record = DrawRecord {
                ordinal,
                kind: "draw",
                pipeline_id: u64::from(ordinal as u32),
                count: 3,
                instances: 1,
                viewport: None,
                scissor: None,
                abi_parameters: 0,
                abi_bytes: 0,
                abi_bound_parameters: 0,
                abi_unbound_parameters: 0,
                abi_bound_bytes: 0,
                abi_bound: "none",
                stage_mask: 0,
                ps_abi_parameters: 0,
                ps_bound_parameters: 0,
                ps_bound_constants: 0,
                ps_bound_views: 0,
                ps_bound_tables: 0,
                fragment_texture_sources_declared: 0,
                fragment_texture_sources_bound: 0,
                fragment_texture_sources_dropped: 0,
                fragment_source_drop_reason: "none",
                tables_dropped_inert: 0,
                ps_tables_dropped_inert: 0,
                fragment_source_unreachable: 0,
                stages: [StageAbiShape::default(); ABI_STAGE_SLOTS],
                texture_bindings: TextureBindingList::default(),
                target: None,
            };
            assert!(state.record(record).is_some());
        }
        assert!(state.saturated());
        assert!(
            state
                .record(DrawRecord {
                    ordinal: 11,
                    kind: "draw",
                    pipeline_id: 0,
                    count: 1,
                    instances: 1,
                    viewport: None,
                    scissor: None,
                    abi_parameters: 0,
                    abi_bytes: 0,
                    abi_bound_parameters: 0,
                    abi_unbound_parameters: 0,
                    abi_bound_bytes: 0,
                    abi_bound: "none",
                    stage_mask: 0,
                    ps_abi_parameters: 0,
                    ps_bound_parameters: 0,
                    ps_bound_constants: 0,
                    ps_bound_views: 0,
                    ps_bound_tables: 0,
                    fragment_texture_sources_declared: 0,
                    fragment_texture_sources_bound: 0,
                    fragment_texture_sources_dropped: 0,
                    fragment_source_drop_reason: "none",
                    tables_dropped_inert: 0,
                    ps_tables_dropped_inert: 0,
                    fragment_source_unreachable: 0,
                    stages: [StageAbiShape::default(); ABI_STAGE_SLOTS],
                    texture_bindings: TextureBindingList::default(),
                    target: None,
                })
                .is_none()
        );
        for _ in 0..MAX_TRACED_PASSES {
            state.pending_draws = 1;
            assert!(state.next_pass());
        }
        state.pending_draws = 1;
        assert!(!state.next_pass());
    }

    #[test]
    fn a_pass_without_draws_is_never_sampled() {
        let mut state = TraceState::default();
        assert!(!state.next_pass());
        assert_eq!(state.sampled_passes, 0);
        state.pending_draws = 2;
        assert!(state.next_pass());
        assert_eq!(state.last_pass_draws, 2);
        assert_eq!(state.pending_draws, 0);
    }

    #[test]
    fn the_pass_line_precedes_its_pixel_summary() {
        let stats = PixelStats {
            nonzero_bytes: 12,
            sampled_bytes: 16384,
            distinct_values: 3,
            distinct_pixels_after_draws: 2,
            draws_since_clear: 2,
            clear_color: Some([0.0, 0.0, 0.0, 0.0]),
            nonzero_bytes_after_clear: Some(0),
            pass: 4,
            pass_draws: 2,
            target: Some(TraceTarget {
                texture: 0,
                width: 64,
                height: 64,
                format: "rgba8unorm",
                swapchain: false,
            }),
        };
        let line = stats.line();
        let mut lines = line.lines();
        assert_eq!(
            lines.next(),
            Some(
                "draw_trace_pass pass=4 draws=2 rt=offscreen 64x64 rgba8unorm \
                 draws_since_clear=2 clear=clear"
            )
        );
        assert_eq!(
            lines.next(),
            Some(
                "draw_trace_rt nonzero_bytes=12 sampled_bytes=16384 distinct_values=3 \
                 draws_since_clear=2 clear_color=0.000,0.000,0.000,0.000 \
                 nonzero_bytes_after_clear=0 nonzero_bytes_after_draws=12 \
                 distinct_pixels_after_draws=2"
            )
        );
    }

    #[test]
    fn an_uncounted_summary_stays_a_single_line() {
        let stats = PixelStats {
            nonzero_bytes: 0,
            sampled_bytes: 4096,
            distinct_values: 1,
            ..PixelStats::default()
        };
        assert_eq!(
            stats.line(),
            "draw_trace_rt nonzero_bytes=0 sampled_bytes=4096 distinct_values=1 \
             draws_since_clear=0 clear_color=none nonzero_bytes_after_clear=unknown \
             nonzero_bytes_after_draws=0 distinct_pixels_after_draws=0"
        );
    }

    #[test]
    fn a_record_names_counts_shapes_and_attachment() {
        let record = DrawRecord {
            ordinal: 2,
            kind: "draw_indexed",
            pipeline_id: 9,
            count: 36,
            instances: 4,
            viewport: Some([0, 0, 1280, 720]),
            scissor: Some([0, 0, 640, 360]),
            abi_parameters: 3,
            abi_bytes: 40,
            abi_bound_parameters: 2,
            abi_unbound_parameters: 1,
            abi_bound_bytes: 24,
            abi_bound: "constants+view",
            stage_mask: 0b11,
            ps_abi_parameters: 2,
            ps_bound_parameters: 1,
            ps_bound_constants: 0,
            ps_bound_views: 0,
            ps_bound_tables: 1,
            fragment_texture_sources_declared: 1,
            fragment_texture_sources_bound: 1,
            fragment_texture_sources_dropped: 0,
            fragment_source_drop_reason: "none",
            tables_dropped_inert: 0,
            ps_tables_dropped_inert: 0,
            fragment_source_unreachable: 0,
            stages: {
                let mut stages = [StageAbiShape::default(); ABI_STAGE_SLOTS];
                stages[0] = StageAbiShape {
                    present: true,
                    declared_parameters: 1,
                    declared_constants: 1,
                    encoded_parameters: 1,
                    encoded_bytes: 16,
                    encoded_start: 0,
                    encoded_end: 16,
                    ..StageAbiShape::default()
                };
                stages[1] = StageAbiShape {
                    present: true,
                    declared_parameters: 2,
                    declared_views: 1,
                    declared_tables: 1,
                    encoded_parameters: 2,
                    encoded_bytes: 32,
                    encoded_start: 0,
                    encoded_end: 32,
                    bound_root_view_offset: 8,
                    bound_root_view_size: 24,
                    ..StageAbiShape::default()
                };
                stages
            },
            texture_bindings: TextureBindingList::default(),
            target: Some(TraceTarget {
                texture: 0,
                width: 1920,
                height: 1080,
                format: "rgba8unorm",
                swapchain: false,
            }),
        };
        let line = record.line();
        assert!(line.contains("kind=draw_indexed"));
        assert!(line.contains("count=36"));
        assert!(line.contains("viewport=0,0,1280,720"));
        assert!(line.contains("abi_bound_parameters=2"));
        assert!(line.contains("abi_unbound_parameters=1"));
        assert!(line.contains("abi_bound_bytes=24"));
        assert!(line.contains("bound=constants+view"));
        assert!(line.contains("stage_mask=3"));
        assert!(line.contains("ps_abi_parameters=2"));
        assert!(line.contains("ps_bound_kinds=constants:0,view:0,table:1"));
        assert!(line.contains("fragment_texture_sources_declared=1"));
        assert!(line.contains("fragment_texture_sources_bound=1"));
        assert!(line.contains("abi_stage=vertex params=constants:1,view:0,table:0"));
        assert!(line.contains("abi_stage=fragment params=constants:0,view:1,table:1"));
        assert!(line.contains("bound_view=8:24"));
        assert!(line.contains("rt=offscreen 1920x1080 rgba8unorm"));
    }

    #[test]
    fn the_stage_abi_telemetry_names_the_unreachable_fragment_source() {
        reset_stage_abi_telemetry();
        note_abi_binding(AbiBindingSummary {
            stage_mask: 0b10,
            ps_abi_parameters: 0,
            fragment_texture_sources_declared: 0,
            tables_dropped_inert: 2,
            ps_tables_dropped_inert: 2,
            fragment_source_unreachable: 2,
            ..AbiBindingSummary::default()
        });
        note_fragment_source_unreachable();
        let telemetry = stage_abi_telemetry();
        assert_eq!(telemetry.stage_mask, 0b10);
        assert_eq!(telemetry.ps_abi_parameters, 0);
        assert_eq!(telemetry.tables_dropped_inert, 2);
        assert_eq!(telemetry.fragment_source_unreachable, 1);
        assert_eq!(
            telemetry.fragment_source_unreachable_reason,
            FRAGMENT_SOURCE_UNREACHABLE_REASON
        );
        let json = descriptor_table_refusal_census().json_value();
        assert!(json.contains("\"stage_abi\""));
        assert!(json.contains("\"ps_abi_parameters\": 0"));
        assert!(json.contains("\"fragment_texture_sources_bound\": 0"));
        assert!(json.contains("\"fragment_source_unreachable\": 1"));
        reset_stage_abi_telemetry();
    }

    fn key(set: u16) -> DescriptorTableRefusalKey {
        DescriptorTableRefusalKey {
            pipeline_id: 7,
            wire_set: set,
            declared_tables: 2,
            reflected_tables: 2,
            stage_mask: 0b10,
            map_tables: 2,
            had_plan: false,
            plan_kind: "none",
            outcome: OUTCOME_REFUSED,
        }
    }

    #[test]
    fn the_descriptor_table_census_counts_repeated_keys_once() {
        reset_descriptor_table_refusal_census();
        note_descriptor_table_refusal(key(1));
        note_descriptor_table_refusal(key(1));
        note_descriptor_table_refusal(key(0));
        let census = descriptor_table_refusal_census();
        assert_eq!(census.distinct_keys, 2);
        assert_eq!(census.omitted, 0);
        assert_eq!(census.entries[0].key.wire_set, 1);
        assert_eq!(census.entries[0].count, 2);
        assert_eq!(census.entries[1].key.wire_set, 0);
        assert_eq!(census.entries[1].count, 1);
        let json = census.json_value();
        assert!(json.contains("\"distinct_keys\": 2"));
        assert!(json.contains("\"plan_kind\": \"none\""));
        assert!(json.contains("\"outcome\": \"refused\""));
        assert!(json.contains("\"reflected_tables\": 2"));
        assert!(json.contains("\"map_tables\": 2"));
        assert!(json.contains("\"stage_mask\": 2"));
        reset_descriptor_table_refusal_census();
    }

    #[test]
    fn the_descriptor_table_census_is_capped() {
        reset_descriptor_table_refusal_census();
        for set in 0..MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS as u16 {
            note_descriptor_table_refusal(key(set));
        }
        note_descriptor_table_refusal(key(99));
        let census = descriptor_table_refusal_census();
        assert_eq!(
            census.distinct_keys,
            MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS as u64
        );
        assert_eq!(census.entries.len(), MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS);
        assert_eq!(census.omitted, 1);
        reset_descriptor_table_refusal_census();
        assert!(descriptor_table_refusal_census().is_empty());
    }

    fn kind_key(wire_set: u16) -> DescriptorTableKindMismatchKey {
        DescriptorTableKindMismatchKey {
            pipeline_id: 2,
            wire_set,
            reflected_kind: "ShaderResourceView",
            wire_kind: "Cbv",
            entry_shape: "buffer",
            mix_class: "single",
        }
    }

    fn mix_key(
        wire_set: u16,
        mix_class: &'static str,
        outcome: &'static str,
    ) -> DescriptorTableMixKey {
        DescriptorTableMixKey {
            pipeline_id: 3,
            wire_set,
            mix_class,
            outcome,
        }
    }

    /// The mix census names the exact entry combination and how the host
    /// encoded it, counting repeats once per key.
    #[test]
    fn the_binding_drop_census_names_the_declared_shape_and_reason() {
        reset_descriptor_table_refusal_census();
        let key = DescriptorTableBindingDropKey {
            pipeline_id: 3,
            wire_set: 0,
            declared_kind: "Unspecified",
            declared_tables: 1,
            declared_slots: 1,
            mix_class: "buffer+texture",
            reason: DROP_DECLARED_KIND_REJECTS_PARTITIONS,
        };
        note_descriptor_table_binding_drop(key);
        note_descriptor_table_binding_drop(key);
        let census = descriptor_table_refusal_census();
        assert_eq!(census.distinct_keys, 1);
        assert!(census.mix_keys.is_empty(), "a drop key is its own class");
        assert_eq!(census.binding_drops.len(), 1);
        assert_eq!(census.binding_drops[0].count, 2);
        assert_eq!(
            census.binding_drops[0].key,
            DescriptorTableBindingDropKey { ..key }
        );
        let json = census.json_value();
        assert!(json.contains("\"binding_drops\""));
        assert!(json.contains("\"declared_kind\": \"Unspecified\""));
        assert!(json.contains("\"declared_slots\": 1"));
        assert!(json.contains("\"reason\": \"declared-kind-rejects-partitions\""));
        reset_descriptor_table_refusal_census();
        assert!(descriptor_table_refusal_census().is_empty());
    }

    #[test]
    fn the_stage_abi_telemetry_names_a_declared_source_drop() {
        reset_stage_abi_telemetry();
        note_abi_binding(AbiBindingSummary {
            stage_mask: 0b10,
            ps_abi_parameters: 1,
            fragment_texture_sources_declared: 1,
            fragment_texture_sources_bound: 0,
            fragment_texture_sources_dropped: 1,
            fragment_source_drop_reason: DROP_FRAGMENT_SOURCE_RESIDUE,
            ..AbiBindingSummary::default()
        });
        let telemetry = stage_abi_telemetry();
        assert_eq!(telemetry.fragment_texture_sources_declared, 1);
        assert_eq!(telemetry.fragment_texture_sources_bound, 0);
        assert_eq!(telemetry.fragment_texture_sources_dropped, 1);
        assert_eq!(
            telemetry.fragment_source_drop_reason,
            DROP_FRAGMENT_SOURCE_RESIDUE
        );
        let json = descriptor_table_refusal_census().json_value();
        assert!(json.contains("\"fragment_texture_sources_dropped\": 1"));
        assert!(json.contains("\"fragment_source_drop_reason\": \"fragment-source-residue\""));
        reset_stage_abi_telemetry();
    }

    #[test]
    fn the_mix_census_counts_by_class_and_outcome() {
        reset_descriptor_table_refusal_census();
        note_descriptor_table_mix(mix_key(0, "buffer+texture", OUTCOME_SPLIT));
        note_descriptor_table_mix(mix_key(0, "buffer+texture", OUTCOME_SPLIT));
        note_descriptor_table_mix(mix_key(0, "buffer+texture", OUTCOME_INERT));
        note_descriptor_table_mix(mix_key(0, "texture+sampler", OUTCOME_REFUSED));
        let census = descriptor_table_refusal_census();
        assert_eq!(census.distinct_keys, 3);
        assert!(census.entries.is_empty());
        assert!(census.kind_mismatches.is_empty());
        assert_eq!(census.mix_keys.len(), 3);
        assert_eq!(census.mix_keys[0].count, 2);
        assert_eq!(census.mix_keys[0].key.mix_class, "buffer+texture");
        assert_eq!(census.mix_keys[0].key.outcome, OUTCOME_SPLIT);
        assert_eq!(census.mix_keys[1].key.outcome, OUTCOME_INERT);
        assert_eq!(census.mix_keys[2].key.mix_class, "texture+sampler");
        assert_eq!(census.mix_keys[2].key.outcome, OUTCOME_REFUSED);
        let json = census.json_value();
        assert!(json.contains("\"mix_keys\""));
        assert!(json.contains("\"mix_class\": \"buffer+texture\""));
        assert!(json.contains("\"outcome\": \"split\""));
        assert!(json.contains("\"outcome\": \"inert\""));
        reset_descriptor_table_refusal_census();
        assert!(descriptor_table_refusal_census().is_empty());
    }

    #[test]
    fn mix_keys_share_the_resolution_cap() {
        reset_descriptor_table_refusal_census();
        for set in 0..MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS as u16 {
            note_descriptor_table_refusal(key(set));
        }
        note_descriptor_table_mix(mix_key(0, "buffer+texture", OUTCOME_SPLIT));
        let census = descriptor_table_refusal_census();
        assert_eq!(
            census.distinct_keys,
            MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS as u64
        );
        assert!(census.mix_keys.is_empty(), "the cap is shared");
        assert_eq!(census.omitted, 1);
        reset_descriptor_table_refusal_census();
    }

    #[test]
    fn the_kind_mismatch_census_counts_and_names_the_class() {
        reset_descriptor_table_refusal_census();
        note_descriptor_table_kind_mismatch(kind_key(1));
        note_descriptor_table_kind_mismatch(kind_key(1));
        let census = descriptor_table_refusal_census();
        assert_eq!(census.distinct_keys, 1);
        assert_eq!(census.omitted, 0);
        assert!(
            census.entries.is_empty(),
            "a kind mismatch is not a refusal key"
        );
        assert_eq!(census.kind_mismatches.len(), 1);
        let entry = &census.kind_mismatches[0];
        assert_eq!(entry.count, 2);
        assert_eq!(entry.key.pipeline_id, 2);
        assert_eq!(entry.key.wire_set, 1);
        assert_eq!(entry.key.reflected_kind, "ShaderResourceView");
        assert_eq!(entry.key.wire_kind, "Cbv");
        assert_eq!(entry.key.entry_shape, "buffer");
        let json = census.json_value();
        assert!(json.contains("\"kind_mismatch_keys\""));
        assert!(json.contains("\"reflected_kind\": \"ShaderResourceView\""));
        assert!(json.contains("\"wire_kind\": \"Cbv\""));
        assert!(json.contains("\"entry_shape\": \"buffer\""));
        assert!(json.contains("\"outcome\": \"kind-mismatch\""));
        assert!(json.contains("\"count\": 2"));
        reset_descriptor_table_refusal_census();
        assert!(descriptor_table_refusal_census().is_empty());
    }

    #[test]
    fn kind_mismatch_keys_share_the_resolution_cap() {
        reset_descriptor_table_refusal_census();
        for set in 0..MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS as u16 {
            note_descriptor_table_refusal(key(set));
        }
        note_descriptor_table_kind_mismatch(kind_key(1));
        let census = descriptor_table_refusal_census();
        assert_eq!(
            census.distinct_keys,
            MAX_DESCRIPTOR_TABLE_REFUSAL_KEYS as u64
        );
        assert!(census.kind_mismatches.is_empty(), "the cap is shared");
        assert_eq!(census.omitted, 1);
        reset_descriptor_table_refusal_census();
    }

    #[test]
    fn pixel_stats_are_exact_and_bounded() {
        let clear = vec![0u8; 4096];
        assert_eq!(pixel_stats(&clear).nonzero_bytes, 0);
        assert_eq!(pixel_stats(&clear).distinct_values, 1);
        let mut drawn = vec![0u8; 4096];
        drawn[100] = 0xff;
        drawn[101] = 0x7f;
        let stats = pixel_stats(&drawn);
        assert_eq!(stats.nonzero_bytes, 2);
        assert_eq!(stats.distinct_values, 3);
        assert_eq!(stats.sampled_bytes, 4096);
    }

    // -----------------------------------------------------------------------
    // ADR-068: per-RT written-after-last-clear evidence. Every case is pure:
    // no GPU, no environment flag, no process-wide state.
    // -----------------------------------------------------------------------

    fn target(texture: usize) -> TraceTarget {
        TraceTarget {
            texture,
            width: 64,
            height: 64,
            format: "rgba8unorm",
            swapchain: false,
        }
    }

    fn window(draws: u32, clear: Option<TraceClear>, nonzero: u64) -> PixelStats {
        let sampled_bytes = 64 * 64 * 4;
        let mut stats = PixelStats {
            nonzero_bytes: nonzero,
            sampled_bytes,
            distinct_values: 2,
            distinct_pixels_after_draws: 2,
            pass: 1,
            pass_draws: draws,
            target: Some(target(7)),
            ..PixelStats::default()
        };
        apply_clear(&mut stats, clear);
        stats
    }

    /// A zero clear attributes zero bytes; a non-zero clear attributes four
    /// bytes per sampled texel; a load leaves the answer unknown.
    #[test]
    fn clear_derivation_names_zero_nonzero_and_unknown() {
        let zero = window(
            3,
            Some(TraceClear {
                is_clear: true,
                color: [0.0, 0.0, 0.0, 0.0],
            }),
            0,
        );
        assert_eq!(zero.draws_since_clear, 3);
        assert_eq!(zero.clear_color, Some([0.0, 0.0, 0.0, 0.0]));
        assert_eq!(zero.nonzero_bytes_after_clear, Some(0));
        assert_eq!(zero.nonzero_bytes_after_draws(), 0);

        let pink = window(
            2,
            Some(TraceClear {
                is_clear: true,
                color: [0.25, 0.5, 0.75, 1.0],
            }),
            0,
        );
        assert_eq!(pink.draws_since_clear, 2);
        assert_eq!(pink.nonzero_bytes_after_clear, Some(64 * 64 * 4));
        assert_eq!(
            pink.nonzero_bytes_after_draws(),
            0,
            "the shader drew zeros over a non-zero clear"
        );

        let loaded = window(
            4,
            Some(TraceClear {
                is_clear: false,
                color: [1.0, 0.0, 0.0, 1.0],
            }),
            4096,
        );
        assert_eq!(loaded.draws_since_clear, 0, "no clear in the window");
        assert_eq!(loaded.clear_color, None);
        assert_eq!(loaded.nonzero_bytes_after_clear, None);
        assert_eq!(loaded.nonzero_bytes_after_draws(), 4096);
        assert_eq!(loaded.distinct_pixels_after_draws, 2);
    }

    /// `next_pass_with_clear` is the only source of `draws_since_clear`, so a
    /// drawless pass never claims draws after a clear.
    #[test]
    fn draws_since_clear_is_the_sampled_window_only() {
        let mut state = TraceState::default();
        assert!(!state.next_pass_with_clear(Some(TraceClear {
            is_clear: true,
            color: [0.0; 4],
        })));
        state.last_pass_draws = 0;
        let mut stats = PixelStats {
            pass_draws: 0,
            ..PixelStats::default()
        };
        apply_clear(
            &mut stats,
            Some(TraceClear {
                is_clear: true,
                color: [0.0; 4],
            }),
        );
        assert_eq!(stats.draws_since_clear, 0);
    }

    /// A draw sample read back non-zero is `written-after-clear`; a later
    /// cleared pass of the same target is `erased-by-later-clear`.
    #[test]
    fn a_later_clear_erases_a_written_target() {
        let mut history = RtHistory::default();
        let rt = target(0x1000);
        let clear = TraceClear {
            is_clear: true,
            color: [0.0; 4],
        };
        history.note_draw_target(rt);
        assert_eq!(history.note_pass(rt, Some(clear)), Some(1));
        assert_eq!(
            history.note_sample(rt, &window(1, Some(clear), 16_384)),
            Some(1)
        );
        assert_eq!(history.class_of(rt.texture), Some(RT_CLASS_WRITTEN));

        // The second pass clears the same target before encoding its draw.
        assert_eq!(history.note_pass(rt, Some(clear)), Some(1));
        assert_eq!(history.class_of(rt.texture), Some(RT_CLASS_ERASED));
        assert_eq!(history.note_sample(rt, &window(1, Some(clear), 0)), Some(1));
        let evidence = history.evidence();
        assert_eq!(evidence.rt_traced, 1);
        assert_eq!(evidence.rt_sampled, 1);
        assert_eq!(evidence.rt_written_after_clear, 1);
        assert_eq!(evidence.rt_erased_by_later_clear, 1);
        assert_eq!(evidence.rt_never_sampled, 0);
        let entry = evidence.rts.first().expect("one retained RT");
        assert_eq!(entry.rt, 1, "the ordinal, not the texture address");
        assert_eq!(entry.clear_color, Some([0.0; 4]));
        assert_eq!(entry.draws_since_clear, 1);
        assert_eq!(entry.nonzero_bytes_after_clear, Some(0));
        assert_eq!(entry.nonzero_bytes_after_draws, 0);
        assert!(entry.written_after_clear);
        assert!(entry.erased_by_later_clear);
    }

    /// A target named by a draw but never sampled is `never-sampled`.
    #[test]
    fn a_draw_target_that_is_never_sampled_is_named() {
        let mut history = RtHistory::default();
        let rt = target(0x2000);
        assert_eq!(history.note_draw_target(rt), Some(1));
        let evidence = history.evidence();
        assert_eq!(evidence.rt_traced, 1);
        assert_eq!(evidence.rt_sampled, 0);
        assert_eq!(evidence.rt_never_sampled, 1);
        assert_eq!(evidence.rts[0].class, RT_CLASS_NEVER_SAMPLED);
        assert_eq!(history.class_of(rt.texture), Some(RT_CLASS_NEVER_SAMPLED));
    }

    /// A cleared sample that reads back all zero is `drew-zeros`, not erased.
    #[test]
    fn a_zero_draw_after_a_clear_is_drew_zeros() {
        let mut history = RtHistory::default();
        let rt = target(0x3000);
        let clear = TraceClear {
            is_clear: true,
            color: [0.0, 0.0, 0.0, 0.0],
        };
        history.note_pass(rt, Some(clear));
        history.note_sample(rt, &window(2, Some(clear), 0));
        assert_eq!(history.class_of(rt.texture), Some(RT_CLASS_ZERO));
        let evidence = history.evidence();
        assert_eq!(evidence.rt_written_after_clear, 0);
        assert_eq!(evidence.rt_never_sampled, 0);
        assert_eq!(evidence.rts[0].class, RT_CLASS_ZERO);
    }

    /// The history never grows past `MAX_RT_HISTORY`; a retained key keeps
    /// updating after the cap.
    #[test]
    fn the_rt_history_is_bounded() {
        let mut history = RtHistory::default();
        for texture in 0..MAX_RT_HISTORY {
            assert_eq!(
                history.note_draw_target(target(0x4000 + texture)),
                Some(texture as u32 + 1)
            );
        }
        assert_eq!(history.len(), MAX_RT_HISTORY);
        assert!(!history.is_empty());
        assert_eq!(history.dropped(), 0);
        for texture in MAX_RT_HISTORY..MAX_RT_HISTORY + 8 {
            assert_eq!(history.note_draw_target(target(0x4000 + texture)), None);
        }
        assert_eq!(history.len(), MAX_RT_HISTORY, "the cap holds");
        assert_eq!(history.dropped(), 8);
        // An already-retained target still records after the cap.
        assert_eq!(history.note_draw_target(target(0x4000)), Some(1));
        assert_eq!(history.evidence().rts[0].draw_notes, 2);
        let evidence = history.evidence();
        assert_eq!(evidence.rt_traced, MAX_RT_HISTORY as u64);
        assert_eq!(evidence.rt_dropped, 8);
    }

    /// The telemetry JSON carries the required class counters and per-RT rows.
    #[test]
    fn the_rt_evidence_json_names_the_classes() {
        let mut history = RtHistory::default();
        let clear = TraceClear {
            is_clear: true,
            color: [0.0, 0.0, 0.0, 0.0],
        };
        let written = target(0x5000);
        history.note_pass(written, Some(clear));
        history.note_sample(written, &window(1, Some(clear), 16_384));
        let never = target(0x5001);
        history.note_draw_target(never);
        let erased = target(0x5002);
        history.note_pass(erased, Some(clear));
        history.note_sample(erased, &window(1, Some(clear), 16_384));
        history.note_pass(erased, Some(clear));

        let evidence = history.evidence();
        assert_eq!(evidence.rt_traced, 3);
        assert_eq!(evidence.rt_sampled, 2);
        assert_eq!(evidence.rt_written_after_clear, 2);
        assert_eq!(evidence.rt_erased_by_later_clear, 1);
        assert_eq!(evidence.rt_never_sampled, 1);
        let json = evidence.json_value();
        for expected in [
            "\"rt_traced\": 3",
            "\"rt_sampled\": 2",
            "\"rt_written_after_clear\": 2",
            "\"rt_erased_by_later_clear\": 1",
            "\"rt_never_sampled\": 1",
            "\"rt_dropped\": 0",
            "\"rts\": [",
            "\"rt\": 1",
            "\"format\": \"rgba8unorm\"",
            "\"swapchain\": false",
            "\"clear_color\": [0.000, 0.000, 0.000, 0.000]",
            "\"nonzero_bytes_after_clear\": 0",
            "\"nonzero_bytes_after_draws\": 16384",
            "\"distinct_pixels_after_draws\": 2",
            "\"class\": \"written-after-clear\"",
            "\"class\": \"erased-by-later-clear\"",
            "\"class\": \"never-sampled\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
        // A loaded window serializes the unknown counts as null.
        let mut loaded = RtHistory::default();
        let load = target(0x5003);
        loaded.note_pass(
            load,
            Some(TraceClear {
                is_clear: false,
                color: [0.0; 4],
            }),
        );
        loaded.note_sample(
            load,
            &window(
                4,
                Some(TraceClear {
                    is_clear: false,
                    color: [0.0; 4],
                }),
                4096,
            ),
        );
        let json = loaded.evidence().json_value();
        assert!(json.contains("\"clear_color\": null"), "{json}");
        assert!(
            json.contains("\"nonzero_bytes_after_clear\": null"),
            "{json}"
        );
        assert!(json.contains("\"class\": \"loaded-unknown\""), "{json}");
    }

    /// Distinct pixels and distinct bytes are different counters.
    #[test]
    fn distinct_pixels_are_not_distinct_bytes() {
        let uniform = vec![0xff_u8, 0x00, 0x00, 0xff].repeat(64 * 64);
        let stats = pixel_stats(&uniform);
        assert_eq!(stats.distinct_pixels_after_draws, 1);
        assert_eq!(stats.distinct_values, 2);

        let mixed = [[0_u8, 0, 0, 0].repeat(8), [0xff_u8, 0, 0, 0xff].repeat(8)].concat();
        let stats = pixel_stats(&mixed);
        assert_eq!(stats.distinct_pixels_after_draws, 2);
        assert_eq!(stats.distinct_values, 2);
    }

    // -----------------------------------------------------------------------
    // ADR-069: fragment texture binding sample. Every case is pure: no GPU,
    // no environment flag, no process-wide state.
    // -----------------------------------------------------------------------

    fn texture_binding(texture: usize) -> TextureBindingInfo {
        TextureBindingInfo {
            texture,
            format: "rgba8unorm",
            width: 64,
            height: 64,
            stage: "fragment",
            sampled_is_pass_target: false,
        }
    }

    /// The class derivation separates an all-zero grid, a fully non-zero grid
    /// and a mixed one, and counts bytes and texels independently.
    #[test]
    fn texture_class_derivation_names_zero_nonzero_and_partial() {
        let zero = texture_sample_stats(&[0u8; 64]);
        assert_eq!(zero.class(), TEXTURE_CLASS_ZERO);
        assert_eq!(zero.nonzero_bytes, 0);
        assert_eq!(zero.sampled_texels, 16);

        let nonzero = texture_sample_stats(&[1u8, 2, 3, 255].repeat(16));
        assert_eq!(nonzero.class(), TEXTURE_CLASS_NONZERO);
        assert_eq!(nonzero.nonzero_bytes, 64);
        assert_eq!(nonzero.sampled_bytes, 64);
        assert_eq!(nonzero.distinct_pixels, 1);

        // 15 non-zero texels and one zero texel: mixed content.
        let mut mixed = [1u8, 2, 3, 255].repeat(16);
        mixed[60..64].fill(0);
        let partial = texture_sample_stats(&mixed);
        assert_eq!(partial.class(), TEXTURE_CLASS_PARTIAL);
        assert_eq!(partial.nonzero_texels, 15);
        assert_eq!(partial.sampled_texels, 16);
        assert_eq!(partial.distinct_pixels, 2);
    }

    /// The per-draw binding list keeps the first eight and counts the rest.
    #[test]
    fn the_texture_binding_list_is_capped_at_eight() {
        let mut list = TextureBindingList::default();
        for index in 0..MAX_TEXTURE_BINDINGS + 3 {
            list.push(texture_binding(0x1000 + index));
        }
        assert_eq!(list.len as usize, MAX_TEXTURE_BINDINGS);
        assert_eq!(list.total as usize, MAX_TEXTURE_BINDINGS + 3);
        assert_eq!(list.dropped(), 3);
        assert_eq!(list.as_slice().len(), MAX_TEXTURE_BINDINGS);
        assert_eq!(list.as_slice()[0].texture, 0x1000);
        assert_eq!(
            list.as_slice()[MAX_TEXTURE_BINDINGS - 1].texture,
            0x1000 + MAX_TEXTURE_BINDINGS - 1
        );
    }

    /// The readback queue respects two textures per submission and four
    /// submissions per process.
    #[test]
    fn texture_samples_are_capped_per_submission_and_process() {
        let mut state = TraceState::default();
        for submission in 0..MAX_TEXTURE_SAMPLE_SUBMISSIONS {
            state.begin_submission(vec![0x1000]);
            assert!(state.is_pass_target(0x1000));
            for index in 0..MAX_TEXTURE_SAMPLES_PER_SUBMISSION + 2 {
                state.pending_texture_samples.push(PendingTextureSample {
                    ordinal: submission * 4 + index as u32 + 1,
                    texture: 0x1000 + index,
                    format: "rgba8unorm",
                    width: 64,
                    height: 64,
                    sampled_is_pass_target: false,
                });
            }
            let taken = state.take_texture_samples_for_readback();
            assert_eq!(taken.len(), MAX_TEXTURE_SAMPLES_PER_SUBMISSION);
        }
        assert_eq!(state.texture_submissions, MAX_TEXTURE_SAMPLE_SUBMISSIONS);
        state.begin_submission(vec![]);
        state.pending_texture_samples.push(PendingTextureSample {
            ordinal: 99,
            texture: 0x2000,
            format: "rgba8unorm",
            width: 64,
            height: 64,
            sampled_is_pass_target: false,
        });
        assert!(
            state.take_texture_samples_for_readback().is_empty(),
            "the process cap holds"
        );
    }

    /// The evidence JSON carries every class/reason key and the bound row shape.
    #[test]
    fn sampled_texture_evidence_json_names_the_classes() {
        let mut log = SampledTextureLog::default();
        let mut bindings = TextureBindingList::default();
        bindings.push(TextureBindingInfo {
            sampled_is_pass_target: true,
            ..texture_binding(0x3000)
        });
        let ordinals = log.note_draw(0xAA, 11, &bindings, MAX_TEXTURE_BINDINGS);
        assert_eq!(ordinals[0], 1);
        log.note_sample(
            ordinals[0],
            TextureSampleOutcome::Sampled(texture_sample_stats(
                &[0xff_u8, 0x10, 0x20, 0xff].repeat(8),
            )),
        );
        let mut second = TextureBindingList::default();
        second.push(texture_binding(0x3001));
        let ordinals = log.note_draw(0xBB, 12, &second, MAX_TEXTURE_BINDINGS);
        log.note_sample(
            ordinals[0],
            TextureSampleOutcome::Unreadable(TEXTURE_UNREADABLE_GONE),
        );
        let mut third = TextureBindingList::default();
        third.push(texture_binding(0x3002));
        let ordinals = log.note_draw(0xCC, 13, &third, MAX_TEXTURE_BINDINGS);
        log.note_sample(ordinals[0], TextureSampleOutcome::NotColor);

        log.submissions = 1;
        let evidence = log.evidence();
        assert_eq!(evidence.bindings_traced, 3);
        assert_eq!(evidence.textures_sampled, 3);
        assert_eq!(evidence.sampled_is_pass_target, 1);
        assert_eq!(evidence.class_non_zero, 1);
        assert_eq!(evidence.class_unreadable, 1);
        assert_eq!(evidence.class_not_color, 1);
        assert_eq!(evidence.unreadable_gone, 1);
        assert_eq!(evidence.unreadable_non_color_format, 1);
        let json = evidence.json_value();
        for expected in [
            "\"bindings_traced\": 3",
            "\"bindings_dropped\": 0",
            "\"submissions_sampled\": 1",
            "\"textures_sampled\": 3",
            "\"sampled_is_pass_target\": 1",
            "\"class_zero\": 0",
            "\"class_non_zero\": 1",
            "\"class_unreadable\": 1",
            "\"class_not_color\": 1",
            "\"unreadable_gone\": 1",
            "\"unreadable_non_color_format\": 1",
            "\"ordinal\": 1",
            "\"pipeline_id\": 170",
            "\"pipeline_draws\": 11",
            "\"stage\": \"fragment\"",
            "\"format\": \"rgba8unorm\"",
            "\"width\": 64",
            "\"height\": 64",
            "\"sampled_is_pass_target\": true",
            "\"sampled\": true",
            "\"class\": \"non-zero\"",
            "\"nonzero_bytes\": 32",
            "\"unreadable\": \"gone\"",
            "\"unreadable\": \"non-color-format\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
    }

    /// A pipeline publishes only after it draws more times than the whole
    /// first-ten line trace, so a light pipeline never crowds out the world.
    #[test]
    fn the_sampler_publishes_heavy_pipelines_not_the_first_ten_draws() {
        let mut log = SampledTextureLog::default();
        let mut light = TextureBindingList::default();
        light.push(texture_binding(0x4000));
        for draw in 0..MAX_TRACED_WORK {
            let ordinals = log.note_weighted_draw(11, &light);
            assert_eq!(
                ordinals[0], 0,
                "light pipeline draw {draw} is not published"
            );
        }
        assert_eq!(
            log.bindings.len(),
            0,
            "the first ten draws are not evidence"
        );

        // The heavy pipeline crosses the threshold on its eleventh draw.
        let mut heavy = TextureBindingList::default();
        heavy.push(texture_binding(0x5000));
        for _ in 0..HEAVY_PIPELINE_DRAWS.saturating_sub(1) {
            assert_eq!(log.note_weighted_draw(22, &heavy)[0], 0);
        }
        let ordinals = log.note_weighted_draw(22, &heavy);
        assert_eq!(ordinals[0], 1, "the heavy pipeline is published once");
        assert_eq!(log.bindings.len(), 1);
        assert_eq!(log.bindings[0].pipeline_id, 22);
        assert_eq!(log.bindings[0].pipeline_draws, HEAVY_PIPELINE_DRAWS);
        // A later draw of the same pipeline does not append a duplicate row;
        // it keeps the heaviest recorded count current.
        assert_eq!(log.note_weighted_draw(22, &heavy)[0], 0);
        assert_eq!(log.bindings.len(), 1);
        assert_eq!(
            log.sampled_pipelines,
            vec![(22, HEAVY_PIPELINE_DRAWS + 1)]
        );
    }

    /// A bounded 8x8 grid reads only 64 texels from a larger texture.
    #[test]
    fn the_texture_grid_is_bounded_to_eight_squared() {
        let mut image = vec![0u8; 64 * 64 * 4];
        // A single lit texel at the origin; the 8x8 grid includes it.
        image[0..4].copy_from_slice(&[1, 2, 3, 255]);
        let stats = sample_texture_grid(&image, 64, 64);
        assert_eq!(
            stats.sampled_texels,
            TEXTURE_SAMPLE_EDGE * TEXTURE_SAMPLE_EDGE
        );
        assert_eq!(stats.sampled_bytes, 8 * 8 * 4);
        assert_eq!(stats.nonzero_bytes, 4);
        assert_eq!(stats.class(), TEXTURE_CLASS_PARTIAL);
    }

    /// The per-draw depth decision publishes every requested field.
    #[test]
    fn draw_depth_row_names_enable_write_func_and_attachment() {
        let depth = DrawDepth {
            enabled: true,
            write: true,
            func: "less",
            attachment_bound: true,
            stencil_enabled: true,
            stencil_func: "equal",
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0x7F,
        };
        let line = depth.line(3);
        for expected in [
            "draw_trace_depth ordinal=3",
            "depth_enable=1",
            "depth_write=1",
            "depth_func=less",
            "depth_attachment=1",
        ] {
            assert!(line.contains(expected), "{expected} missing from {line}");
        }
        let json = depth.json_members();
        for expected in [
            "\"depth_enable\": true",
            "\"depth_write\": true",
            "\"depth_func\": \"less\"",
            "\"depth_attachment\": true",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }

        let default = DrawDepth::default();
        assert!(!default.enabled);
        assert!(!default.write);
        assert_eq!(default.func, "none");
        assert!(!default.attachment_bound);
    }

    /// The depth evidence JSON is bounded, ordinaled and balanced.
    #[test]
    fn draw_depth_evidence_json_is_bounded_and_balanced() {
        let evidence = DrawDepthEvidence {
            rows: vec![
                DrawDepth {
                    enabled: true,
                    write: true,
                    func: "less",
                    attachment_bound: true,
                    stencil_enabled: true,
                    stencil_func: "equal",
                    stencil_read_mask: 0xFF,
                    stencil_write_mask: 0x7F,
                },
                DrawDepth {
                    enabled: false,
                    write: false,
                    func: "always",
                    attachment_bound: true,
                    stencil_enabled: false,
                    stencil_func: "always",
                    stencil_read_mask: 0,
                    stencil_write_mask: 0,
                },
            ],
            dropped: 4,
        };
        let json = evidence.json_value();
        for expected in [
            "\"depth_rows\": 2",
            "\"depth_dropped\": 4",
            "\"ordinal\": 1",
            "\"ordinal\": 2",
            "\"depth_func\": \"less\"",
            "\"depth_func\": \"always\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
    }

    /// The per-RT evidence JSON publishes the last depth decision for a target.
    #[test]
    fn rt_evidence_publishes_the_last_depth_decision() {
        let mut history = RtHistory::default();
        assert_eq!(history.note_draw_target(target(0x5000)), Some(1));
        let depth = DrawDepth {
            enabled: true,
            write: true,
            func: "less",
            attachment_bound: true,
            stencil_enabled: true,
            stencil_func: "equal",
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0x7F,
        };
        assert_eq!(history.note_depth(0x5000, depth), Some(1));
        // An RT the history never retained is ignored, not published.
        assert_eq!(history.note_depth(0x9999, depth), None);

        let evidence = history.evidence();
        let entry = &evidence.rts[0];
        assert!(entry.depth_seen);
        assert!(entry.depth_enable);
        assert!(entry.depth_write);
        assert_eq!(entry.depth_func, "less");
        assert!(entry.depth_attachment);
        let json = evidence.json_value();
        for expected in [
            "\"depth_seen\": true",
            "\"depth_enable\": true",
            "\"depth_write\": true",
            "\"depth_func\": \"less\"",
            "\"depth_attachment\": true",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }
}

/// Cycle 24: the bounded "why is this uniform" indexed-draw probe.
///
/// These proofs are synthetic: they build rows and pass a closure instead of a
/// device, so they never arm the tracer, map memory or read asset bytes.
#[cfg(test)]
mod indexed_probe_tests {
    use super::*;

    fn buffer(
        allocation_id: u64,
        offset: u64,
        length: u64,
        stride: u32,
        probe: Option<BufferByteProbe>,
    ) -> IndexedBufferDetail {
        IndexedBufferDetail {
            present: true,
            slot: 0,
            allocation_id,
            generation: BASE_GENERATION_FOR_TEST,
            offset,
            length,
            stride,
            probe,
        }
    }

    /// The wire generation a test allocation uses; the real constant lives in
    /// `ipc_host` and is `1`.
    const BASE_GENERATION_FOR_TEST: u32 = 1;

    fn row(vertex: IndexedBufferDetail, index: IndexedBufferDetail) -> IndexedDrawDetail {
        IndexedDrawDetail {
            ordinal: 1,
            index_count: 9624,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
            index_format: INDEX_FORMAT_UINT16,
            index_element_bytes: 2,
            pipeline_id: 77,
            index_stride: 2,
            vertex_buffer: vertex,
            index_buffer: index,
            viewport: Some([0.0, 0.0, 1280.0, 720.0]),
            scissor: Some([0, 0, 1280, 720]),
            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            rt_is_swapchain: Some(false),
            bound_tables: 2,
            inert_tables: 0,
            inert_constants: 1,
            root: RootArgumentEvidence::default(),
        }
    }

    fn probed(probed_bytes: u32, nonzero_bytes: u32) -> Option<BufferByteProbe> {
        Some(BufferByteProbe {
            probed_bytes,
            nonzero_bytes,
        })
    }

    /// A known RT with a zero vertex window: the row carries every new field
    /// and names `zero_vertices`.
    #[test]
    fn a_probed_indexed_draw_carries_the_uniform_frame_evidence() {
        let rt = IndexedRtEvidence {
            known: true,
            width: 1280,
            height: 720,
            format: "rgba8unorm",
            is_swapchain: false,
            nonzero_bytes: 0,
            distinct_pixels_after_draws: 1,
        };
        let detail = row(
            buffer(900, 64, 1024, 32, probed(256, 0)),
            buffer(901, 0, 4096, 2, probed(256, 3)),
        );
        let evidence = IndexedProbeEvidence {
            rt,
            draws: vec![detail],
            omitted: 0,
        };
        let json = evidence.json_value();
        println!("indexed_probe={json}");
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces: {json}"
        );
        assert!(json.len() <= MAX_INDEXED_PROBE_JSON_BYTES, "{json}");
        for expected in [
            "\"rt_known\": true",
            "\"rt_width\": 1280",
            "\"rt_height\": 720",
            "\"rt_format\": \"rgba8unorm\"",
            "\"rt_nonzero_bytes\": 0",
            "\"distinct_pixels_after_draws\": 1",
            "\"pipeline\": 77",
            "\"index_count\": 9624",
            "\"first_index\": 0",
            "\"base_vertex\": 0",
            "\"index_format\": \"u16\"",
            "\"index_stride\": 2",
            "\"allocation_id\": 900",
            "\"offset\": 64",
            "\"length\": 1024",
            "\"stride\": 32",
            "\"probed_bytes\": 256",
            "\"nonzero_bytes\": 0",
            "\"vertex_bytes_nonzero\": false",
            "\"index_bytes_nonzero\": true",
            "\"zero_source\": \"zero_vertices\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
    }

    /// Every `zero_source` branch names one of the five fixed words.
    #[test]
    fn zero_source_uses_only_the_fixed_vocabulary() {
        let sampled = IndexedRtEvidence {
            known: true,
            width: 8,
            height: 8,
            format: "bgra8unorm",
            is_swapchain: true,
            nonzero_bytes: 4,
            distinct_pixels_after_draws: 2,
        };
        let unsampled = IndexedRtEvidence::default();
        let zero = probed(64, 0);
        let nonzero = probed(64, 5);

        let cases = [
            (
                row(buffer(1, 0, 64, 4, zero), buffer(2, 0, 64, 2, nonzero)),
                &sampled,
                ZERO_SOURCE_ZERO_VERTICES,
            ),
            (
                row(buffer(1, 0, 64, 4, nonzero), buffer(2, 0, 64, 2, zero)),
                &sampled,
                ZERO_SOURCE_ZERO_INDICES,
            ),
            (
                row(buffer(1, 0, 64, 4, nonzero), buffer(2, 0, 64, 2, nonzero)),
                &unsampled,
                ZERO_SOURCE_NO_RT,
            ),
            (
                row(buffer(1, 0, 64, 4, None), buffer(2, 0, 64, 2, nonzero)),
                &sampled,
                ZERO_SOURCE_UNKNOWN,
            ),
            (
                row(buffer(1, 0, 64, 4, nonzero), buffer(2, 0, 64, 2, nonzero)),
                &sampled,
                ZERO_SOURCE_NONE,
            ),
        ];
        let vocabulary = [
            ZERO_SOURCE_NONE,
            ZERO_SOURCE_ZERO_VERTICES,
            ZERO_SOURCE_ZERO_INDICES,
            ZERO_SOURCE_NO_RT,
            ZERO_SOURCE_UNKNOWN,
        ];
        for (detail, rt, expected) in cases {
            let word = detail.zero_source(rt);
            assert_eq!(word, expected, "{detail:?}");
            assert!(vocabulary.contains(&word), "{word}");
        }
    }

    /// Sixteen realistic rows fit the raised cap entirely; adversarial rows are
    /// trimmed and every trimmed row is counted in `omitted`, so the hard byte
    /// cap is never a silent loss.
    #[test]
    fn the_probe_json_stays_bounded() {
        // A realistic frame: 1280x720, u32 indices, ordinary numbers.
        let realistic_rt = IndexedRtEvidence {
            known: true,
            width: 1280,
            height: 720,
            format: "bgra8unorm",
            is_swapchain: true,
            nonzero_bytes: 3_686_400,
            distinct_pixels_after_draws: 256,
        };
        let realistic: Vec<IndexedDrawDetail> = (0..MAX_INDEXED_PROBE_DRAWS)
            .map(|index| IndexedDrawDetail {
                ordinal: index as u32 + 1,
                index_count: 96_240,
                instance_count: 12,
                first_index: 48_120,
                base_vertex: -65_536,
                first_instance: 3,
                index_format: INDEX_FORMAT_UINT32,
                index_element_bytes: 4,
                pipeline_id: 12_345,
                index_stride: 4,
                vertex_buffer: buffer(9_000, 64, 1_048_576, 32, probed(256, 256)),
                index_buffer: buffer(9_001, 0, 4_194_304, 4, probed(256, 128)),
                viewport: Some([0.0, 0.0, 1280.0, 720.0]),
                scissor: Some([0, 0, 1280, 720]),
                clear_color: Some([0.0, 0.0, 0.0, 1.0]),
                rt_is_swapchain: Some(true),
                bound_tables: 4,
                inert_tables: 1,
                inert_constants: 2,
                root: RootArgumentEvidence::default(),
            })
            .collect();
        let json = IndexedProbeEvidence {
            rt: realistic_rt,
            draws: realistic,
            omitted: 0,
        }
        .json_value();
        assert!(
            json.len() <= MAX_INDEXED_PROBE_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        assert_eq!(
            json.matches("\"zero_source\"").count(),
            MAX_INDEXED_PROBE_DRAWS
        );
        assert!(json.contains("\"omitted\": 0"), "{json}");

        // Adversarial maximal rows: the cap trims and counts the loss.
        let rt = IndexedRtEvidence {
            known: true,
            width: u32::MAX,
            height: u32::MAX,
            format: "rgba16float",
            is_swapchain: true,
            nonzero_bytes: u64::MAX,
            distinct_pixels_after_draws: u32::MAX,
        };
        let draws = (0..MAX_INDEXED_PROBE_DRAWS)
            .map(|index| IndexedDrawDetail {
                ordinal: index as u32 + 1,
                index_count: u32::MAX,
                instance_count: u32::MAX,
                first_index: u32::MAX,
                base_vertex: i32::MIN,
                first_instance: u32::MAX,
                index_format: INDEX_FORMAT_UINT32,
                index_element_bytes: 4,
                pipeline_id: u64::MAX,
                index_stride: 4,
                vertex_buffer: buffer(
                    u64::MAX,
                    u64::MAX,
                    u64::MAX,
                    u32::MAX,
                    probed(u32::MAX, u32::MAX),
                ),
                index_buffer: buffer(u64::MAX, u64::MAX, u64::MAX, 4, probed(u32::MAX, u32::MAX)),
                viewport: Some([f64::MAX, f64::MAX, f64::MAX, f64::MAX]),
                scissor: Some([u32::MAX; 4]),
                clear_color: Some([f64::MIN; 4]),
                rt_is_swapchain: Some(true),
                bound_tables: u32::MAX,
                inert_tables: u32::MAX,
                inert_constants: u32::MAX,
                root: RootArgumentEvidence::default(),
            })
            .collect();
        let json = IndexedProbeEvidence {
            rt,
            draws,
            omitted: 0,
        }
        .json_value();
        assert!(
            json.len() <= MAX_INDEXED_PROBE_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        let retained = json.matches("\"zero_source\"").count();
        assert!(retained < MAX_INDEXED_PROBE_DRAWS, "{retained} retained");
        assert!(
            json.contains(&format!(
                "\"omitted\": {}",
                MAX_INDEXED_PROBE_DRAWS - retained
            )),
            "every trimmed row is counted: {json}"
        );
    }

    /// The scan wires the current pipeline, vertex binding and index binding
    /// into each row, and the host probe result becomes `bytes_nonzero`.
    #[test]
    fn the_scan_captures_bindings_and_probe_results() {
        use crate::wire_v3::{
            BeginRenderPass, ColorAttachment, DrawIndexedState, IndexBufferBinding, IndexFormat,
            LoadOp, PipelineRef, StoreOp, VertexBuffer, VertexBufferSet,
        };
        reset();
        set_work_details_only(true);
        let commands = vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.0, 0.0, 0.0, 1.0],
                }],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 77 }),
            CommandV3::SetVertexBuffers(VertexBufferSet {
                start_slot: 3,
                buffers: vec![VertexBuffer {
                    allocation_id: 900,
                    generation: 1,
                    offset: 64,
                    stride: 32,
                    length: 1024,
                }],
            }),
            CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: 901,
                generation: 1,
                offset: 128,
                length: 4096,
                format: IndexFormat::Uint16,
            }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 9624,
                instance_count: 1,
                start_index: 3,
                base_vertex: 2,
                start_instance: 0,
            }),
        ];
        let mut probed_ids = Vec::new();
        note_submission_work_with_probe(&commands, &mut |id, _generation, offset, length| {
            probed_ids.push((id, offset, length));
            Some(BufferByteProbe {
                probed_bytes: length as u32,
                nonzero_bytes: 7,
            })
        });
        let evidence = work_trace_evidence();
        assert_eq!(evidence.indexed_probe.draws.len(), 1);
        let detail = &evidence.indexed_probe.draws[0];
        assert_eq!(detail.pipeline_id, 77);
        assert_eq!(detail.index_count, 9624);
        assert_eq!(detail.first_index, 3);
        assert_eq!(detail.base_vertex, 2);
        assert_eq!(detail.index_format, INDEX_FORMAT_UINT16);
        assert_eq!(detail.index_stride, 2);
        assert_eq!(detail.vertex_buffer.allocation_id, 900);
        assert_eq!(detail.vertex_buffer.slot, 3);
        assert_eq!(detail.vertex_buffer.offset, 64);
        assert_eq!(detail.vertex_buffer.length, 1024);
        assert_eq!(detail.vertex_buffer.stride, 32);
        assert!(detail.vertex_buffer.bytes_nonzero());
        assert_eq!(detail.index_buffer.allocation_id, 901);
        assert_eq!(detail.index_buffer.offset, 128);
        // The index probe starts at offset + first_index * stride.
        assert_eq!(detail.index_buffer.length, 4096);
        assert!(detail.index_buffer.bytes_nonzero());
        assert_eq!(
            probed_ids,
            vec![
                (900, 64, MAX_BUFFER_PROBE_BYTES),
                (901, 134, MAX_BUFFER_PROBE_BYTES)
            ]
        );
        // No sampled pass in a pure scan: the row names `no_rt`, never a guess.
        assert_eq!(evidence.indexed_probe.rt.known, false);
        assert_eq!(
            detail.zero_source(&evidence.indexed_probe.rt),
            ZERO_SOURCE_NO_RT
        );
        reset();
    }

    /// Boot #47's shape: more than ten non-indexed draws, then the first
    /// `DrawIndexed`. The probe still captures it, with the viewport, scissor,
    /// pass clear colour and declared-shape counters stamped in.
    #[test]
    fn the_probe_captures_the_first_indexed_draw_after_more_than_ten_non_indexed() {
        use crate::wire_v3::{
            BeginRenderPass, ColorAttachment, DrawIndexedState, DrawState, LoadOp, PipelineRef,
            ScissorRect, StoreOp, Viewport,
        };
        reset();
        reset_pipeline_census();
        reset_root_argument_census();
        set_work_details_only(true);
        note_pipeline_root_shape(PipelineRootShape {
            pipeline_id: 51,
            domain: ROOT_DOMAIN_GRAPHICS,
            declared_constants: 0,
            declared_views: 1,
            declared_tables: 0,
        });
        let mut commands = vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![ColorAttachment {
                    view_format: 0,
                    allocation_id: 7,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear_color: [0.25, 0.5, 0.75, 1.0],
                }],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 51 }),
            CommandV3::SetViewport(Viewport {
                x: 0.0,
                y: 0.0,
                width: 1280.0,
                height: 720.0,
                near: 0.0,
                far: 1.0,
            }),
            CommandV3::SetScissor(ScissorRect {
                x: 4,
                y: 8,
                width: 640,
                height: 360,
            }),
        ];
        for _ in 0..12 {
            commands.push(CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }));
        }
        commands.push(CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 6,
            instance_count: 1,
            start_index: 1,
            base_vertex: 0,
            start_instance: 0,
        }));
        note_submission_work_with_probe_plan_and_surfaces(
            &commands,
            None,
            &mut |_, _, _, _| None,
            &|texture| texture == 7,
        );
        let evidence = work_trace_evidence();
        assert_eq!(evidence.indexed_probe.draws.len(), 1);
        assert_eq!(evidence.indexed_probe.omitted, 0);
        let detail = &evidence.indexed_probe.draws[0];
        assert_eq!(detail.pipeline_id, 51);
        assert_eq!(detail.index_count, 6);
        assert_eq!(detail.first_index, 1);
        assert_eq!(detail.viewport, Some([0.0, 0.0, 1280.0, 720.0]));
        assert_eq!(detail.scissor, Some([4, 8, 640, 360]));
        assert_eq!(detail.clear_color, Some([0.25, 0.5, 0.75, 1.0]));
        assert_eq!(detail.rt_is_swapchain, Some(true));
        // Nothing was bound under the pipeline, so the counters are zero.
        assert_eq!(detail.bound_tables, 0);
        assert_eq!(detail.inert_tables, 0);
        assert_eq!(detail.inert_constants, 0);
        let json = evidence.indexed_probe.json_value();
        for expected in [
            "\"pipeline_id\": 51",
            "\"viewport\": [0, 0, 1280, 720]",
            "\"scissor\": [4, 8, 640, 360]",
            "\"clear_color\": [0.25, 0.5, 0.75, 1]",
            "\"rt_is_swapchain\": true",
            "\"bound_tables\": 0",
            "\"inert_tables\": 0",
            "\"inert_constants\": 0",
            "\"rt_readback_available\": false",
            "\"rt_nonzero_bytes_after_draw\": null",
            "\"distinct_pixels_after_draw\": null",
            "\"zero_source\": \"no_rt\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        reset();
        reset_pipeline_census();
        reset_root_argument_census();
    }

    /// The probe has its own 16-row budget: twenty indexed draws fill it and the
    /// four past the cap are counted in `omitted`, while the general indexed
    /// row list keeps its ten-row [`MAX_TRACED_DETAILS`] meaning.
    #[test]
    fn the_probe_budget_is_independent_and_counts_its_overflow() {
        use crate::wire_v3::{DrawIndexedState, PipelineRef};
        reset();
        set_work_details_only(true);
        let mut commands = vec![CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: 61,
        })];
        for _ in 0..20 {
            commands.push(CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 3,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }));
        }
        note_submission_work(&commands);
        let evidence = work_trace_evidence();
        // The required budget is exactly sixteen, independent of the general
        // ten-row detail cap.
        assert_eq!(MAX_INDEXED_PROBE_DRAWS, 16);
        assert_eq!(evidence.indexed_probe.draws.len(), 16);
        assert_eq!(evidence.indexed_probe.omitted, 4);
        assert_eq!(evidence.indexed_traced, MAX_TRACED_DETAILS as u64);
        assert_eq!(evidence.indexed_dropped, 20 - MAX_TRACED_DETAILS as u64);
        assert_eq!(evidence.indexed_probe.draws[0].ordinal, 1);
        assert_eq!(
            evidence.indexed_probe.draws[MAX_INDEXED_PROBE_DRAWS - 1].ordinal,
            MAX_INDEXED_PROBE_DRAWS as u32
        );
        let json = evidence.indexed_probe.json_value();
        assert!(json.contains("\"omitted\": 4"), "{json}");
        assert_eq!(
            json.matches("\"zero_source\"").count(),
            MAX_INDEXED_PROBE_DRAWS
        );
        assert!(
            !json.contains("\"ordinal\": 17"),
            "the probe never retains a row past its cap: {json}"
        );
        // The existing general key set is unchanged.
        for legacy in [
            "\"indexed_traced\"",
            "\"indexed_dropped\"",
            "\"dispatches_traced\"",
            "\"clears_traced\"",
            "\"refused_indexed\"",
            "\"draws_prepared\"",
            "\"draw_indexed_prepared\"",
            "\"draws_encoded\"",
            "\"draw_indexed_encoded\"",
            "\"unique_pipelines_drawn\"",
            "\"indexed_draws\"",
            "\"dispatches\"",
            "\"clears\"",
            "\"indexed_probe\"",
        ] {
            assert!(
                evidence.json_value().contains(legacy),
                "{legacy} missing from work details"
            );
        }
        reset();
    }
}

/// Cycle 25: the bounded root-argument census and the indexed-draw ABI fields.
///
/// These proofs are synthetic: they build keys, plans and wire commands and
/// pass a closure instead of a device, so they never arm the tracer, map memory
/// or read asset bytes.
#[cfg(test)]
mod root_argument_census_tests {
    use super::*;
    use crate::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
    use crate::wire_v3::{DrawIndexedState, PipelineRef, RootConstantsV3};

    fn key(slot: u16) -> RootArgumentKey {
        RootArgumentKey::new(
            5,
            ROOT_DOMAIN_GRAPHICS,
            slot,
            PLAN_KIND_ROOT_VIEW,
            OUTCOME_REFUSED,
            ROOT_REASON_NO_DECLARED_PARAMETER,
            [1, 0, 2],
        )
    }

    fn plan_with(slot: u16, kind: PlanArgumentKind) -> RootParameterPlan {
        RootParameterPlan::from_entries(vec![RootPlanEntry {
            root_parameter: slot,
            space: 0,
            kind,
            register: 0,
            offset: 0,
            size: 8,
        }])
        .expect("the plan validates")
    }

    /// A repeated key bumps one count; a new key adds one row; the serialised
    /// object carries every field and stays under the byte cap.
    #[test]
    fn the_census_counts_one_key_per_identity_and_serialises_every_field() {
        reset_root_argument_census();
        note_root_argument(key(1));
        note_root_argument(key(1));
        note_root_argument(RootArgumentKey {
            wire_slot: 2,
            plan_kind: PLAN_KIND_NONE,
            outcome: OUTCOME_INERT,
            reason: ROOT_REASON_DECLARED_PARAMETER_REJECTED,
            ..key(2)
        });

        let census = root_argument_census();
        assert_eq!(census.distinct_keys, 2, "{census:?}");
        assert_eq!(census.omitted, 0, "{census:?}");
        assert_eq!(census.entries[0].count, 2);
        assert_eq!(census.entries[1].count, 1);

        let json = census.json_value();
        assert!(json.len() <= MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES, "{json}");
        for expected in [
            "\"distinct_keys\": 2",
            "\"omitted\": 0",
            "\"pipeline_id\": 5",
            "\"domain\": \"graphics\"",
            "\"wire_slot\": 1",
            "\"plan_kind\": \"root-view\"",
            "\"outcome\": \"refused\"",
            "\"reason\": \"no-declared-parameter\"",
            "\"declared_constants\": 1",
            "\"declared_views\": 0",
            "\"declared_tables\": 2",
            "\"count\": 2",
            "\"outcome\": \"inert\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert_eq!(
            census.json_fields(),
            format!("\"root_argument_census\": {json}")
        );
        reset_root_argument_census();
        assert!(root_argument_census().is_empty());
    }

    /// Keys past the cap are counted, never retained: the ledger stays bounded
    /// and `omitted` names exactly how many events it dropped.
    #[test]
    fn keys_past_the_cap_are_counted_as_omitted() {
        reset_root_argument_census();
        let overflow = 3u16;
        for slot in 0..(MAX_ROOT_ARGUMENT_CENSUS_KEYS as u16 + overflow) {
            note_root_argument(key(slot));
        }
        let census = root_argument_census();
        assert_eq!(
            census.distinct_keys, MAX_ROOT_ARGUMENT_CENSUS_KEYS as u64,
            "{census:?}"
        );
        assert_eq!(census.entries.len(), MAX_ROOT_ARGUMENT_CENSUS_KEYS);
        assert_eq!(census.omitted, u64::from(overflow), "{census:?}");
        assert!(
            census.json_value().len() <= MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES,
            "the bounded key set still has to serialise under the byte cap"
        );
        reset_root_argument_census();
    }

    /// A maximal or oversized key set trims rows from the end and counts each
    /// dropped row as `omitted`, so the byte bound is never a silent loss.
    #[test]
    fn the_json_cap_trims_rows_and_counts_them_as_omitted() {
        let entries: Vec<RootArgumentCount> = (0..MAX_ROOT_ARGUMENT_CENSUS_KEYS * 3)
            .map(|index| RootArgumentCount {
                key: RootArgumentKey {
                    pipeline_id: u64::MAX,
                    wire_slot: index as u16,
                    declared_constants: u16::MAX,
                    declared_views: u16::MAX,
                    declared_tables: u16::MAX,
                    ..key(0)
                },
                count: u64::MAX,
            })
            .collect();
        let requested = entries.len();
        let census = RootArgumentCensus {
            distinct_keys: requested as u64,
            omitted: 0,
            entries,
        };
        let json = census.json_value();
        assert!(
            json.len() <= MAX_ROOT_ARGUMENT_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        let retained = json.matches("\"pipeline_id\"").count();
        assert!(retained < requested, "{retained} of {requested} retained");
        assert_eq!(retained, json.matches("\"wire_slot\"").count());
        let trimmed = requested - retained;
        assert!(
            json.contains(&format!("\"omitted\": {trimmed}")),
            "every trimmed row is counted: {json}"
        );
        assert!(
            json.contains(&format!("\"distinct_keys\": {retained}")),
            "{json}"
        );
    }

    /// Only the fixed reason words are published: a known diagnostic sentence
    /// maps to its word, and any other string becomes `unclassified`.
    #[test]
    fn the_reason_vocabulary_is_fixed() {
        for word in ROOT_REASONS {
            assert_eq!(root_reason_word(word), word, "{word} is not a fixed word");
        }
        let sentences = [
            (
                "graphics root constants plan names a non-constant root argument",
                ROOT_REASON_PLAN_KIND_MISMATCH,
            ),
            (
                "compute root buffer view plan names a non-view root argument",
                ROOT_REASON_PLAN_KIND_MISMATCH,
            ),
            (
                "graphics root constants exceed the declared parameter size",
                ROOT_REASON_DECLARED_SIZE_OVERRUN,
            ),
            (
                "graphics root constants name a non-constant root parameter",
                ROOT_REASON_DECLARED_PARAMETER_REJECTED,
            ),
            (
                "compute root buffer view names a non-buffer root parameter",
                ROOT_REASON_DECLARED_PARAMETER_REJECTED,
            ),
            (
                "graphics root argument names a parameter the render signature does not declare",
                ROOT_REASON_PLAN_IDENTITY_UNDECLARED,
            ),
            (
                "compute root constants name no declared parameter in the compute root signature",
                ROOT_REASON_NO_DECLARED_PARAMETER,
            ),
        ];
        for (sentence, expected) in sentences {
            let word = root_reason_word(sentence);
            assert_eq!(word, expected, "{sentence}");
            assert!(ROOT_REASONS.contains(&word), "{word}");
        }
        assert_eq!(
            root_reason_word("a sentence the device never publishes"),
            ROOT_REASON_UNCLASSIFIED
        );

        // The note path normalises too: no caller can smuggle free text in.
        reset_root_argument_census();
        note_root_argument(RootArgumentKey {
            reason: "free title-supplied text",
            plan_kind: "a title kind",
            ..key(1)
        });
        let census = root_argument_census();
        assert_eq!(census.entries[0].key.reason, ROOT_REASON_UNCLASSIFIED);
        assert_eq!(census.entries[0].key.plan_kind, PLAN_KIND_UNKNOWN);
        reset_root_argument_census();
    }

    /// The declared shape registry is keyed by pipeline id, bounded, and an
    /// unrecorded id stays absent rather than declaring zero parameters.
    #[test]
    fn the_pipeline_root_shape_registry_is_bounded_and_keyed_by_id() {
        reset_root_argument_census();
        let shape = PipelineRootShape {
            pipeline_id: 9,
            domain: ROOT_DOMAIN_COMPUTE,
            declared_constants: 2,
            declared_views: 3,
            declared_tables: 4,
        };
        note_pipeline_root_shape(shape);
        assert_eq!(pipeline_root_shape(9), Some(shape));
        assert_eq!(pipeline_root_shape(10), None);

        // A re-registration of the same id updates in place.
        note_pipeline_root_shape(PipelineRootShape {
            declared_views: 5,
            ..shape
        });
        assert_eq!(
            pipeline_root_shape(9).map(|known| known.declared_views),
            Some(5)
        );

        for id in 0..=(MAX_ROOT_ARGUMENT_SHAPES as u64 + 10) {
            note_pipeline_root_shape(PipelineRootShape {
                pipeline_id: id,
                ..shape
            });
        }
        assert_eq!(
            pipeline_root_shape(MAX_ROOT_ARGUMENT_SHAPES as u64 + 10),
            None,
            "ids past the cap are not retained"
        );
        reset_root_argument_census();
    }

    /// A planned view bound by a root-constants command publishes a mismatch
    /// with the declared shape; the same kind publishes a match.
    #[test]
    fn an_indexed_draw_publishes_the_root_argument_abi_fields() {
        reset();
        reset_root_argument_census();
        set_work_details_only(true);
        note_pipeline_root_shape(PipelineRootShape {
            pipeline_id: 5,
            domain: ROOT_DOMAIN_GRAPHICS,
            declared_constants: 1,
            declared_views: 2,
            declared_tables: 1,
        });
        let plan = plan_with(3, PlanArgumentKind::RootView);
        let commands = vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 5 }),
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 3,
                bytes: vec![0u8; 8],
            }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }),
        ];
        note_submission_work_with_probe_and_plan(&commands, Some(&plan), &mut |_, _, _, _| None);

        let evidence = work_trace_evidence();
        assert_eq!(evidence.indexed_probe.draws.len(), 1);
        let detail = &evidence.indexed_probe.draws[0];
        assert_eq!(detail.root.plan_kind, PLAN_KIND_ROOT_VIEW);
        assert_eq!(detail.root.root_command_kind, PLAN_KIND_ROOT_CONSTANTS);
        assert_eq!(detail.root.plan_match, PLAN_MATCH_MISMATCH);
        let shape = detail.root.declared.expect("the registered shape is read");
        assert_eq!(
            (
                shape.declared_constants,
                shape.declared_views,
                shape.declared_tables
            ),
            (1, 2, 1)
        );
        assert!(
            detail.line().contains("declared_root_known=true"),
            "{}",
            detail.line()
        );

        let json = evidence.indexed_probe.json_value();
        assert!(
            json.len() <= MAX_INDEXED_PROBE_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        for expected in [
            "\"declared_root_known\": true",
            "\"declared_constants\": 1",
            "\"declared_views\": 2",
            "\"declared_tables\": 1",
            "\"plan_kind\": \"root-view\"",
            "\"root_command_kind\": \"root-constants\"",
            "\"plan_match\": \"mismatch\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }

        // The same plan kind as the command kind is a match, and a pipeline
        // whose shape was never recorded publishes `declared_root_known: false`.
        reset();
        set_work_details_only(true);
        let matching = plan_with(3, PlanArgumentKind::Constants);
        let commands = vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 6 }),
            CommandV3::SetRootConstants(RootConstantsV3 {
                slot: 3,
                bytes: vec![0u8; 8],
            }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }),
        ];
        note_submission_work_with_probe_and_plan(&commands, Some(&matching), &mut |_, _, _, _| {
            None
        });
        let evidence = work_trace_evidence();
        let detail = &evidence.indexed_probe.draws[0];
        assert_eq!(detail.root.plan_match, PLAN_MATCH_MATCH);
        assert_eq!(detail.root.declared, None);
        assert!(
            evidence
                .indexed_probe
                .json_value()
                .contains("\"declared_root_known\": false")
        );

        // A submission with no root command publishes `none` for both kinds.
        reset();
        set_work_details_only(true);
        let commands = vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 5 }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }),
        ];
        note_submission_work_with_probe_and_plan(&commands, None, &mut |_, _, _, _| None);
        let evidence = work_trace_evidence();
        let detail = &evidence.indexed_probe.draws[0];
        assert_eq!(detail.root.plan_kind, PLAN_KIND_NONE);
        assert_eq!(detail.root.root_command_kind, ROOT_COMMAND_NONE);
        assert_eq!(detail.root.plan_match, PLAN_MATCH_NONE);
        assert!(detail.root.declared.is_some(), "pipeline 5 is registered");

        reset();
        reset_root_argument_census();
    }
}

/// Cycle 26: the bounded per-pipeline census.
///
/// These proofs are synthetic: they note wire commands and census keys directly
/// and never arm the tracer, map memory or read asset bytes.
#[cfg(test)]
mod pipeline_census_tests {
    use super::*;
    use crate::wire_v3::{
        DescriptorKind, DescriptorTableV3, DrawIndexedState, DrawState, PipelineRef,
    };

    fn draw(pipeline_id: u64, indexed: usize, plain: usize, tables: usize) -> Vec<CommandV3> {
        let mut commands = vec![CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id })];
        for _ in 0..tables {
            commands.push(CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Cbv,
                bindings: Vec::new(),
            }));
        }
        for _ in 0..indexed {
            commands.push(CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 3,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }));
        }
        for _ in 0..plain {
            commands.push(CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }));
        }
        commands
    }

    /// Two pipelines aggregate their exact counts and the object is sorted by
    /// `pipeline_id`, not by first-seen order.
    #[test]
    fn the_census_aggregates_every_field_and_sorts_by_pipeline_id() {
        reset_pipeline_census();
        reset_root_argument_census();
        reset_descriptor_table_refusal_census();
        note_pipeline_root_shape(PipelineRootShape {
            pipeline_id: 90,
            domain: ROOT_DOMAIN_GRAPHICS,
            declared_constants: 2,
            declared_views: 1,
            declared_tables: 3,
        });
        // Pipeline 90 is seen first, pipeline 7 second: the output sorts.
        note_pipeline_work(&draw(90, 3, 2, 2));
        note_pipeline_work(&draw(7, 1, 0, 1));
        note_pipeline_work(&draw(90, 1, 0, 1));

        let census = pipeline_census();
        assert_eq!(census.observed, 2, "{census:?}");
        assert_eq!(census.omitted, 0);
        assert_eq!(census.entries.len(), 2);
        assert_eq!(census.entries[0].pipeline_id, 7);
        assert_eq!(census.entries[1].pipeline_id, 90);
        let ninety = &census.entries[1];
        assert_eq!(ninety.draws, 2);
        assert_eq!(ninety.draw_indexed, 4);
        assert_eq!(ninety.dispatches, 0);
        assert_eq!(ninety.bound_tables, 3);
        assert_eq!(ninety.inert_tables, 0);
        assert_eq!(ninety.declared_tables, Some(3));
        assert_eq!(ninety.declared_constants, Some(2));
        let seven = &census.entries[0];
        assert_eq!((seven.draws, seven.draw_indexed), (0, 1));
        assert_eq!(seven.bound_tables, 1);
        assert_eq!(seven.declared_tables, None);

        let json = census.json_value();
        assert!(json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES, "{json}");
        for expected in [
            "\"observed\": 2",
            "\"omitted\": 0",
            "\"pipeline_id\": 7",
            "\"pipeline_id\": 90",
            "\"draws\": 2",
            "\"draw_indexed\": 4",
            "\"bound_tables\": 3",
            "\"declared_tables\": 3",
            "\"declared_constants\": 2",
            "\"rt_sampled\": false",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert_eq!(census.json_fields(), format!("\"pipeline_census\": {json}"));
        reset_pipeline_census();
        reset_root_argument_census();
    }

    /// Inert tables and constants are attributed per pipeline from the
    /// always-on device censuses, with the existing fixed reason words.
    #[test]
    fn the_census_attributes_inert_tables_and_constants_per_pipeline() {
        reset_pipeline_census();
        reset_root_argument_census();
        reset_descriptor_table_refusal_census();
        note_pipeline_work(&draw(5, 2, 0, 4));
        // A zero-table signature: the plan-less set is the `no-declared-table`
        // inert class.
        note_descriptor_table_refusal(DescriptorTableRefusalKey {
            pipeline_id: 5,
            wire_set: 1,
            declared_tables: 0,
            reflected_tables: 0,
            stage_mask: 0b11,
            map_tables: 0,
            had_plan: false,
            plan_kind: PLAN_KIND_NONE,
            outcome: OUTCOME_INERT,
        });
        note_descriptor_table_mix(DescriptorTableMixKey {
            pipeline_id: 5,
            wire_set: 2,
            mix_class: "all",
            outcome: OUTCOME_INERT,
        });
        note_descriptor_table_binding_drop(DescriptorTableBindingDropKey {
            pipeline_id: 5,
            wire_set: 2,
            declared_kind: "Texture",
            declared_tables: 1,
            declared_slots: 1,
            mix_class: "all",
            reason: DROP_NO_DECLARED_SLOT,
        });
        note_root_argument(RootArgumentKey::new(
            5,
            ROOT_DOMAIN_GRAPHICS,
            3,
            PLAN_KIND_ROOT_CONSTANTS,
            OUTCOME_INERT,
            ROOT_REASON_NO_DECLARED_PARAMETER,
            [0, 0, 0],
        ));

        let census = pipeline_census();
        let entry = census
            .entries
            .iter()
            .find(|entry| entry.pipeline_id == 5)
            .expect("pipeline 5");
        assert_eq!(entry.draw_indexed, 2);
        assert_eq!(entry.inert_tables, 2, "{entry:?}");
        assert_eq!(entry.bound_tables, 2);
        assert_eq!(entry.inert_constants, 1);
        let reasons: Vec<(&'static str, u64)> = entry.inert_table_reasons.clone();
        assert!(
            reasons.contains(&(DROP_NO_DECLARED_TABLE, 1)),
            "{reasons:?}"
        );
        assert!(reasons.contains(&(DROP_NO_DECLARED_SLOT, 1)), "{reasons:?}");
        let json = census.json_value();
        assert!(
            json.contains(&format!("\"inert_table_reasons\": {{\"{DROP_NO_DECLARED_SLOT}\": 1, \"{DROP_NO_DECLARED_TABLE}\": 1}}")),
            "reasons are sorted by word: {json}"
        );
        reset_pipeline_census();
        reset_root_argument_census();
        reset_descriptor_table_refusal_census();
    }

    /// A refused submission is moved back out, so `draws`/`draw_indexed` keep
    /// the same meaning as the encoded counters.
    #[test]
    fn refused_work_is_subtracted() {
        reset_pipeline_census();
        note_pipeline_work(&draw(11, 4, 3, 1));
        note_refused_pipeline_work(&draw(11, 1, 2, 1));
        let census = pipeline_census();
        let entry = &census.entries[0];
        assert_eq!(entry.pipeline_id, 11);
        assert_eq!(entry.draw_indexed, 3);
        assert_eq!(entry.draws, 1);
        reset_pipeline_census();
    }

    /// Post-draw RT samples publish the cumulative maximum per pipeline; zero
    /// is a real sample, so `rt_sampled` is true with `rt_nonzero_bytes_max 0`.
    #[test]
    fn rt_samples_publish_cumulative_maxima_per_pipeline() {
        reset_pipeline_census();
        note_pipeline_work(&draw(42, 1, 0, 0));
        note_pipeline_rt_sample(42, 0, 1);
        note_pipeline_rt_sample(42, 128, 3);
        note_pipeline_rt_sample(42, 64, 9);
        // A sample for a pipeline with no scanned work never invents a row.
        note_pipeline_rt_sample(99, 512, 16);

        let census = pipeline_census();
        assert_eq!(census.entries.len(), 1, "{census:?}");
        let entry = &census.entries[0];
        assert_eq!(entry.pipeline_id, 42);
        assert!(entry.rt_sampled);
        assert_eq!(entry.rt_nonzero_bytes_max, 128);
        assert_eq!(entry.distinct_pixels_max, 9);
        let json = census.json_value();
        assert!(json.contains("\"rt_sampled\": true"), "{json}");
        assert!(json.contains("\"rt_nonzero_bytes_max\": 128"), "{json}");
        assert!(json.contains("\"distinct_pixels_max\": 9"), "{json}");

        // A pipeline whose only sample wrote zeros keeps `rt_sampled = true`.
        reset_pipeline_census();
        note_pipeline_work(&draw(43, 1, 0, 0));
        note_pipeline_rt_sample(43, 0, 0);
        let census = pipeline_census();
        let entry = &census.entries[0];
        assert!(entry.rt_sampled);
        assert_eq!(entry.rt_nonzero_bytes_max, 0);
        assert_eq!(entry.distinct_pixels_max, 0);
        reset_pipeline_census();
    }

    /// A zero RT byte count is only a colour verdict when a row was sampled.
    ///
    /// This is the combination Boot #62 published without a way to separate:
    /// `rt_nonzero_bytes_max = 0` beside `rt_sampled = false` is *unmeasured*,
    /// and the same zero beside a sampled row is a measured zero.
    #[test]
    fn the_verdict_separates_an_unmeasured_zero_from_a_measured_one() {
        reset_pipeline_census();
        note_pipeline_work(&draw(3, 5, 0, 0));

        let unmeasured = pipeline_census().verdict();
        assert_eq!(unmeasured.rt_nonzero_bytes_max, 0);
        assert_eq!(unmeasured.rt_sampled_rows, 0);
        assert!(!unmeasured.rt_sampled());
        assert_eq!(unmeasured.rt_max_pipeline, None);
        assert_eq!(unmeasured.rt_verdict(), RT_VERDICT_UNMEASURED);
        let json = unmeasured.json_members();
        assert!(json.contains("\"rt_sampled\": false"), "{json}");
        assert!(json.contains("\"rt_verdict\": \"unmeasured\""), "{json}");
        assert!(json.contains("\"rt_max_pipeline\": null"), "{json}");

        // A real sample that read zero is a different answer.
        note_pipeline_rt_sample(3, 0, 0);
        let measured = pipeline_census().verdict();
        assert!(measured.rt_sampled());
        assert_eq!(measured.rt_sampled_rows, 1);
        assert_eq!(measured.rt_max_pipeline, Some(3));
        assert_eq!(measured.rt_verdict(), RT_VERDICT_MEASURED_ZERO);
        // A non-zero sample is the third answer, and names its pipeline.
        note_pipeline_work(&draw(4, 5, 0, 0));
        note_pipeline_rt_sample(4, 4096, 2);
        let coloured = pipeline_census().verdict();
        assert_eq!(coloured.rt_sampled_rows, 2);
        assert_eq!(coloured.rt_max_pipeline, Some(4));
        assert_eq!(coloured.rt_nonzero_bytes_max, 4096);
        assert_eq!(coloured.rt_verdict(), RT_VERDICT_MEASURED_NONZERO);
        reset_pipeline_census();
    }

    /// The draw-state probe publishes every field of one non-indexed draw, and
    /// counts a compiled/declared blend mismatch.
    ///
    /// This is the row `p2` (passes) and `p3` (zero) are compared on, so each
    /// requested field is pinned here: kind, compiled blend factors, the wire's
    /// declaration, the mismatch counter, depth compare/write/load/store,
    /// depth-clip, viewport and scissor.
    #[test]
    fn the_draw_state_probe_publishes_every_non_indexed_field() {
        reset_draw_state();
        let compiled = crate::wire_v3::BlendState {
            independent_blend: false,
            alpha_to_coverage: false,
            attachments: vec![crate::wire_v3::BlendAttachment {
                enable: true,
                src_color: crate::wire_v3::BlendFactor::SrcAlpha,
                dst_color: crate::wire_v3::BlendFactor::InvSrcAlpha,
                color_op: crate::wire_v3::BlendOperation::Add,
                src_alpha: crate::wire_v3::BlendFactor::One,
                dst_alpha: crate::wire_v3::BlendFactor::Zero,
                alpha_op: crate::wire_v3::BlendOperation::Add,
                write_mask: 0b0111,
            }],
        };
        // The wire declares a different destination factor, so the row must
        // count one mismatch.
        let declared = crate::wire_v3::BlendState {
            attachments: vec![crate::wire_v3::BlendAttachment {
                dst_color: crate::wire_v3::BlendFactor::Zero,
                ..compiled.attachments[0]
            }],
            ..compiled.clone()
        };
        note_draw_state(
            2,
            &DrawStateRecord {
                kind: "draw",
                indexed: false,
                rect_list: false,
                compiled_blend: FragmentBlendFactors::from_wire(&compiled),
                declared_blend: FragmentBlendFactors::from_wire(&declared),
                depth: Some(DrawDepthFacts {
                    enabled: true,
                    write: true,
                    compare: "less_equal",
                }),
                depth_load: "clear",
                depth_store: "store",
                depth_clip_enabled: false,
                viewport: Some([0.0, 0.0, 3840.0, 2160.0, 0.0, 1.0]),
                scissor: Some([0, 0, 3840, 2160]),
            },
        );
        // A second, agreeing draw under the same pipeline accumulates counts.
        note_draw_state(
            2,
            &DrawStateRecord {
                kind: "draw",
                indexed: false,
                rect_list: true,
                compiled_blend: FragmentBlendFactors::from_wire(&compiled),
                declared_blend: FragmentBlendFactors::from_wire(&compiled),
                depth: Some(DrawDepthFacts {
                    enabled: true,
                    write: true,
                    compare: "less_equal",
                }),
                depth_load: "clear",
                depth_store: "store",
                depth_clip_enabled: false,
                viewport: Some([0.0, 0.0, 3840.0, 2160.0, 0.0, 1.0]),
                scissor: Some([0, 0, 3840, 2160]),
            },
        );

        let json = draw_state_probe_member();
        assert!(json.starts_with("\"draw_state_probe\": {"), "{json}");
        for expected in [
            "\"pipeline_id\": 2",
            "\"draws\": 2",
            "\"indexed_draws\": 0",
            "\"rect_list_draws\": 1",
            "\"compiled_blend\": {\"known\": true, \"enabled\": true",
            "\"src_rgb\": \"src_alpha\"",
            "\"dst_rgb\": \"inv_src_alpha\"",
            "\"rgb_op\": \"add\"",
            "\"src_alpha\": \"one\"",
            "\"dst_alpha\": \"zero\"",
            "\"alpha_op\": \"add\"",
            "\"write_mask_wire\": 7",
            "\"write_mask_mtl\": 14",
            "\"declared_blend\": {\"known\": true, \"enabled\": true",
            "\"blend_mismatch_draws\": 1",
            "\"depth\": {\"known\": true, \"enabled\": true, \"write\": true, \
             \"compare\": \"less_equal\", \"load\": \"clear\", \"store\": \"store\"}",
            "\"depth_clip_enabled\": false",
            "\"viewport\": [0.000000,0.000000,3840.000000,2160.000000,0.000000,1.000000]",
            "\"scissor\": {\"x\": 0, \"y\": 0, \"width\": 3840, \"height\": 2160}",
            "\"source\": \"encoded\"",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        // `last_kind` names the most recent draw's kind.
        assert!(json.contains("\"last_kind\": \"draw\""), "{json}");
        reset_draw_state();
    }

    /// A pipeline with no measured blend or depth publishes `null` and a
    /// reason, never a zero that reads as a measurement.
    #[test]
    fn an_unmeasured_draw_state_publishes_a_reason_not_a_zero() {
        reset_draw_state();
        note_draw_state(
            5,
            &DrawStateRecord {
                kind: "draw_indexed",
                indexed: true,
                rect_list: false,
                compiled_blend: None,
                declared_blend: None,
                depth: None,
                depth_load: "none",
                depth_store: "none",
                depth_clip_enabled: true,
                viewport: None,
                scissor: None,
            },
        );
        let json = draw_state_probe_member();
        for expected in [
            "\"indexed_draws\": 1",
            "\"last_kind\": \"draw_indexed\"",
            "\"compiled_blend\": {\"known\": false, \"enabled\": null",
            "\"reason\": \"no_encoded_blend\"",
            "\"declared_blend\": {\"known\": false, \"enabled\": null",
            "\"reason\": \"no_wire_blend_state\"",
            "\"blend_mismatch_draws\": 0",
            "\"depth\": {\"known\": false, \"enabled\": null, \"write\": null, \
             \"compare\": null, \"load\": \"none\", \"store\": \"none\", \
             \"reason\": \"no_depth_state\"}",
            "\"viewport\": null",
            "\"scissor\": null",
        ] {
            assert!(json.contains(expected), "{expected} missing from {json}");
        }
        assert!(json.len() <= MAX_DRAW_STATE_JSON_BYTES, "{json}");
        reset_draw_state();
    }

    /// The draw-state ledger is bounded to eight rows and counts the rest.
    #[test]
    fn the_draw_state_ledger_is_bounded() {
        reset_draw_state();
        for pipeline_id in 1..=10u64 {
            note_draw_state(
                pipeline_id,
                &DrawStateRecord {
                    kind: "draw",
                    indexed: false,
                    rect_list: false,
                    compiled_blend: None,
                    declared_blend: None,
                    depth: None,
                    depth_load: "none",
                    depth_store: "none",
                    depth_clip_enabled: false,
                    viewport: None,
                    scissor: None,
                },
            );
        }
        let json = draw_state_probe_member();
        assert!(json.contains("\"rows\": 8"), "{json}");
        assert!(json.contains("\"omitted\": 2"), "{json}");
        assert!(json.len() <= MAX_DRAW_STATE_JSON_BYTES, "{json}");
        reset_draw_state();
    }

    /// The RT sample ledger is bounded to 32 pipelines and never allocates a
    /// row for pipeline id 0.    #[test]
    fn rt_samples_are_bounded_and_ignore_pipeline_zero() {
        reset_pipeline_census();
        note_pipeline_rt_sample(0, 1, 1);
        for pipeline_id in 1..=40 {
            note_pipeline_work(&draw(pipeline_id, 1, 0, 0));
            note_pipeline_rt_sample(pipeline_id, pipeline_id, 1);
        }
        let census = pipeline_census();
        assert_eq!(census.entries.len(), MAX_PIPELINE_CENSUS);
        assert_eq!(census.entries[0].pipeline_id, 1);
        assert!(census.entries[0].rt_sampled);
        assert_eq!(census.entries[0].rt_nonzero_bytes_max, 1);
        assert!(
            census.entries.iter().all(|entry| entry.pipeline_id != 0),
            "pipeline 0 is never a census row"
        );
        reset_pipeline_census();
    }

    /// Forty observed pipelines keep 32 rows and count eight as `omitted`; an
    /// oversized hand-built object trims to the byte cap and counts the loss.
    #[test]
    fn the_census_is_bounded_and_counts_omitted() {
        reset_pipeline_census();
        for pipeline_id in 1..=40 {
            note_pipeline_work(&draw(pipeline_id, 1, 0, 0));
        }
        let census = pipeline_census();
        assert_eq!(census.observed, 40);
        assert_eq!(census.omitted, 8);
        assert_eq!(census.entries.len(), MAX_PIPELINE_CENSUS);
        assert_eq!(census.entries[0].pipeline_id, 1);
        assert_eq!(
            census.entries[MAX_PIPELINE_CENSUS - 1].pipeline_id,
            MAX_PIPELINE_CENSUS as u64
        );
        let json = census.json_value();
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        assert!(json.contains("\"omitted\": 8"), "{json}");

        let entries: Vec<PipelineCensusEntry> = (0..100)
            .map(|index| PipelineCensusEntry {
                pipeline_id: u64::MAX - index as u64,
                draws: u64::MAX,
                draw_indexed: u64::MAX,
                dispatches: u64::MAX,
                bound_tables: u64::MAX,
                inert_tables: u64::MAX,
                inert_table_reasons: vec![(DROP_NO_DECLARED_TABLE, u64::MAX)],
                inert_constants: u64::MAX,
                declared_tables: Some(u16::MAX),
                declared_constants: Some(u16::MAX),
                rt_nonzero_bytes_max: u64::MAX,
                distinct_pixels_max: u32::MAX,
                rt_sampled: true,
                rt_color: Some(RtColorVerdict {
                    pixels: u32::MAX,
                    nonzero_pixels: u32::MAX,
                    unique_luma_buckets: u32::MAX,
                    min_rgba: [u8::MAX; 4],
                    max_rgba: [u8::MAX; 4],
                    mean_rgba: [u8::MAX; 4],
                }),
                probe: None,
                stage_in: None,
            })
            .collect();
        let oversized = PipelineCensus {
            observed: 100,
            omitted: 0,
            stage_in_omitted: 0,
            stage_in_registered: 0,
            position_sources: Vec::new(),
            position_sources_omitted: 0,
            position_sources_registered: 0,
            entries,
        };
        let json = oversized.json_value();
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        let retained = json.matches("\"pipeline_id\"").count();
        assert!(retained < 100, "{retained} retained");
        assert!(
            json.contains(&format!("\"omitted\": {}", 100 - retained)),
            "every trimmed row is counted: {json}"
        );
        reset_pipeline_census();
    }

    /// The same observation sequence produces the same object byte for byte.
    #[test]
    fn the_census_is_deterministic() {
        reset_pipeline_census();
        for pipeline_id in [19u64, 4, 27, 4, 19] {
            note_pipeline_work(&draw(pipeline_id, 2, 1, 1));
        }
        let first = pipeline_census();
        let second = pipeline_census();
        assert_eq!(first, second);
        assert_eq!(first.json_value(), second.json_value());
        let ids: Vec<u64> = first
            .entries
            .iter()
            .map(|entry| entry.pipeline_id)
            .collect();
        assert_eq!(ids, vec![4, 19, 27]);
        reset_pipeline_census();
    }
}

/// Cycle 27: the draw-probe publish path.
///
/// The producer notes numeric visibility counts through
/// [`crate::macos::draw_probe`]; these proofs serialise the evidence object and
/// the census rows and assert the numbers arrive unchanged. They are synthetic
/// (no device, no asset bytes, no guest name) and every one fails if the publish
/// path is removed.
#[cfg(test)]
mod draw_probe_publish_tests {
    use super::*;
    use crate::macos::draw_probe::{
        self, CullMode, DrawState as ProbeDrawState, MAX_PIPELINES, MAX_VMVD_FORMATS,
        MAX_VMVD_SLOTS, StepFunction, VertexBounds, VmvdSlot, VmvdSummary, Winding,
    };
    use crate::wire_v3::{DrawIndexedState, PipelineRef};

    fn indexed_draw(pipeline_id: u64) -> Vec<CommandV3> {
        vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 3,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }),
        ]
    }

    fn reset_censuses() {
        reset_pipeline_census();
        reset_root_argument_census();
        reset_descriptor_table_refusal_census();
        reset_stage_in();
        reset_position_sources();
    }

    /// A row noted through the shared contract appears in the evidence object
    /// with the same numbers, byte for byte.
    #[test]
    fn a_recorded_probe_row_reaches_the_evidence_object() {
        draw_probe::reset();
        draw_probe::note_visibility(6, 12);
        draw_probe::note_visibility(6, 0);
        draw_probe::note_vertex_bounds(
            6,
            VertexBounds {
                min: [-1.0, 0.0, 0.5],
                max: [2.0, 3.0, 0.5],
                vertices: 3,
            },
        );
        draw_probe::note_index_range(6, 7, 40);
        draw_probe::note_root_views(6, 4, 0);

        let json = WorkTraceEvidence::default().json_value();
        // The member is the contract's own object, not a re-derivation.
        assert!(json.contains(&draw_probe::json_fields()), "{json}");
        assert!(
            json.contains(
                "\"draw_probe\":{\"pipelines\":[{\"pipeline\":6,\
                 \"visibility_samples_passed\":12,\"visibility_draws\":2,\
                 \"visibility_samples_max\":12"
            ),
            "{json}"
        );
        assert!(
            json.contains("\"vertex_bounds\":{\"min\":[-1.000000,0.000000,0.500000]"),
            "{json}"
        );
        assert!(json.contains("\"index_range\":[7,40]"), "{json}");
        assert!(
            json.contains("\"root_views\":{\"bound\":4,\"nonzero\":0}"),
            "{json}"
        );
        draw_probe::reset();
    }

    /// An empty probe is still one member inside the object and keeps the JSON
    /// structurally valid.
    #[test]
    fn an_empty_probe_is_published_inside_the_object() {
        draw_probe::reset();
        let json = WorkTraceEvidence::default().json_value();
        assert!(json.contains("\"draw_probe\":{\"pipelines\":[]}"), "{json}");
        assert!(json.starts_with('{') && json.ends_with('}'), "{json}");
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "{json}"
        );
        assert!(!json.contains("NaN"), "{json}");
        draw_probe::reset();
    }

    /// A zero-sample pipeline and a passing pipeline are different numbers in
    /// the emitted JSON; that distinction is the whole point of the counter.
    #[test]
    fn a_passing_row_and_a_zero_row_are_distinguishable() {
        draw_probe::reset();
        draw_probe::note_visibility(6, 0);
        draw_probe::note_visibility(7, 12);
        // The boot reads the evidence object, so the distinction must survive
        // the publish path, not only the contract's own serialiser.
        let json = WorkTraceEvidence::default().json_value();
        let zero = "\"pipeline\":6,\"visibility_samples_passed\":0,\
                    \"visibility_draws\":1,\"visibility_samples_max\":0";
        let passing = "\"pipeline\":7,\"visibility_samples_passed\":12,\
                       \"visibility_draws\":1,\"visibility_samples_max\":12";
        assert!(json.contains(zero), "{json}");
        assert!(json.contains(passing), "{json}");
        assert_ne!(zero, passing);
        draw_probe::reset();
    }

    /// The census row of a pipeline carries the probe numbers, and its members
    /// are byte-identical to the contract's own row serialisation.
    #[test]
    fn a_census_row_carries_the_probe_numbers() {
        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&indexed_draw(6));
        draw_probe::note_visibility(6, 12);
        draw_probe::note_visibility(6, 3);
        draw_probe::note_vmvd(
            6,
            VmvdSummary {
                attributes: 2,
                slots: vec![VmvdSlot {
                    buffer_index: 0,
                    stride: 32,
                    step: StepFunction::PerVertex,
                    attributes: 2,
                }],
                formats: vec!["float3", "float2"],
            },
        );
        draw_probe::note_vertex_bounds(
            6,
            VertexBounds {
                min: [-1.0, 0.0, 0.5],
                max: [2.0, 3.0, 0.5],
                vertices: 3,
            },
        );
        draw_probe::note_index_range(6, 7, 40);
        draw_probe::note_root_views(6, 4, 0);
        draw_probe::note_draw_state(
            6,
            ProbeDrawState {
                blend_enabled: true,
                color_write_mask: 15,
                cull_mode: CullMode::Back,
                winding: Winding::CounterClockwise,
                viewport_depth_min: 0.0,
                viewport_depth_max: 1.0,
            },
        );

        let census = pipeline_census();
        let entry = census
            .entries
            .iter()
            .find(|entry| entry.pipeline_id == 6)
            .expect("pipeline 6");
        let probe = entry.probe.as_ref().expect("the probe row is attached");
        assert_eq!(probe.visibility_samples_passed, 15);
        assert_eq!(probe.visibility_draws, 2);
        assert_eq!(probe.visibility_samples_max, 12);

        let json = census.json_value();
        assert!(json.contains("\"probe_known\": true"), "{json}");
        assert!(
            json.contains("\"visibility_scope\": \"pipeline\""),
            "{json}"
        );
        assert!(
            json.contains(
                "\"visibility_samples_passed\":15,\"visibility_draws\":2,\
                 \"visibility_samples_max\":12"
            ),
            "{json}"
        );
        assert!(json.contains("\"index_range\":[7,40]"), "{json}");
        assert!(
            json.contains("\"root_views\":{\"bound\":4,\"nonzero\":0}"),
            "{json}"
        );
        assert!(json.contains("\"cull_mode\":\"back\""), "{json}");
        assert!(
            draw_probe::json_fields().contains(&probe_row_members(probe)),
            "the census row mirrors the contract row"
        );
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );

        draw_probe::reset();
        reset_censuses();
    }

    /// The census publishes one bounded `stage_in` member: totals as integers,
    /// and one row per *drawing* pipeline carrying its fixed verdict word and
    /// the two attribute counts only.
    #[test]
    fn the_stage_in_member_is_bounded_counts_and_fixed_words() {
        use crate::macos::vertex_layout::{
            STAGE_IN_COUNT_MISMATCH, STAGE_IN_MATCH, STAGE_IN_ORDER_MISMATCH, StageInVerdict,
        };

        reset_censuses();
        draw_probe::reset();
        let refused_before = stage_in_refusals();
        // Pipeline 4 draws, pipeline 5 draws, pipeline 6 had its only draw
        // refused, so it keeps an entry but is not a drawing pipeline.
        note_pipeline_work(&indexed_draw(4));
        note_pipeline_work(&indexed_draw(5));
        note_pipeline_work(&indexed_draw(6));
        note_refused_pipeline_work(&indexed_draw(6));
        note_stage_in(4, StageInVerdict::Match, 2, 2);
        note_stage_in(5, StageInVerdict::OrderMismatch, 3, 3);
        note_stage_in(6, StageInVerdict::CountMismatch, 1, 2);

        let json = pipeline_census().json_value();
        assert!(json.contains("\"stage_in\": {"), "{json}");
        assert!(json.contains("\"registered\": 3"), "{json}");
        assert!(
            json.contains(&format!("\"refused\": {}", stage_in_refusals())),
            "the refusal total is published even though a refused pipeline has no row: {json}"
        );
        // Two drawing pipelines carry rows; the non-drawing one is `registered`
        // only, never a row.
        assert!(json.contains("\"rows\": 2"), "{json}");
        assert!(json.contains("\"match\": 1"), "{json}");
        assert!(json.contains("\"order_mismatch\": 1"), "{json}");
        assert!(json.contains("\"unavailable\": 0"), "{json}");
        assert!(
            json.contains(&format!("\"verdict\": \"{STAGE_IN_MATCH}\"")),
            "{json}"
        );
        assert!(
            json.contains(&format!("\"verdict\": \"{STAGE_IN_ORDER_MISMATCH}\"")),
            "{json}"
        );
        assert!(
            !json.contains(&format!("\"verdict\": \"{STAGE_IN_COUNT_MISMATCH}\"")),
            "a pipeline that never drew publishes no row: {json}"
        );
        assert!(
            json.contains(
                "\"pipeline_id\": 4, \"verdict\": \"stage-in-match\", \"attributes\": 2, \
                 \"signature_attributes\": 2"
            ),
            "{json}"
        );
        // The member is a substring of the census object and both stay valid.
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces"
        );
        assert_eq!(stage_in_refusals(), refused_before);
        reset_censuses();
        draw_probe::reset();
    }

    /// A stage-in verdict replaced for the same pipeline is published once, and
    /// a ledger over its cap still publishes one valid, bounded member.
    #[test]
    fn the_stage_in_member_replaces_rows_and_stays_under_its_cap() {
        use crate::macos::vertex_layout::StageInVerdict;

        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&indexed_draw(11));
        note_stage_in(11, StageInVerdict::OrderMismatch, 3, 3);
        note_stage_in(11, StageInVerdict::Match, 3, 3);
        let json = pipeline_census().json_value();
        assert!(json.contains("\"registered\": 1"), "{json}");
        assert!(json.contains("\"rows\": 1"), "{json}");
        assert_eq!(
            json.matches("\"verdict\": \"stage-in-match\"").count(),
            1,
            "the later verdict replaces the earlier one: {json}"
        );

        // Fill the ledger past its cap: the extra verdicts are counted.
        reset_censuses();
        for pipeline_id in 1..=(MAX_STAGE_IN_PIPELINES as u64 + 6) {
            note_pipeline_work(&indexed_draw(pipeline_id));
            note_stage_in(pipeline_id, StageInVerdict::Match, u32::MAX, u32::MAX);
        }
        let census = pipeline_census();
        let json = census.json_value();
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces"
        );
        assert!(
            census.stage_in_omitted > 0,
            "a verdict past the ledger cap is counted, not dropped silently"
        );
        assert!(json.contains("\"stage_in\": {"), "{json}");
        assert!(
            json.contains(&format!(
                "\"rows\": {}, \"omitted\": {}",
                MAX_STAGE_IN_PIPELINES, census.stage_in_omitted
            )),
            "the stage-in row cap and its omission count are published: {json}"
        );
        reset_censuses();
        draw_probe::reset();
    }

    /// Cycle 28C: the census publishes one bounded `position_sources` member —
    /// four fixed words per drawing pipeline — so a boot reads off that a
    /// two-component position's `w` is a fill and not a program value.
    #[test]
    fn the_position_sources_member_is_bounded_fixed_words() {
        use victory_shader::emit::PositionSource::{Default, Program, Unsourced};

        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&indexed_draw(4));
        note_pipeline_work(&indexed_draw(5));
        note_pipeline_work(&indexed_draw(6));
        note_refused_pipeline_work(&indexed_draw(6));
        // The two-component position: x and y fetched, z and w filled.
        note_position_sources(4, [Program, Program, Default, Default]);
        // A position channel nothing supplies: x and y fetched, w unsourced.
        note_position_sources(5, [Program, Program, Unsourced, Unsourced]);
        // A pipeline whose only draw was refused is not a drawing pipeline.
        note_position_sources(6, [Program, Program, Program, Program]);

        let census = pipeline_census();
        assert_eq!(census.position_sources_registered, 3);
        let json = census.json_value();
        assert!(json.contains("\"position_sources\": {"), "{json}");
        assert!(json.contains("\"registered\": 3"), "{json}");
        assert!(json.contains("\"rows\": 2"), "{json}");
        assert!(
            json.contains(
                "\"pipeline_id\": 4, \"channels\": [\"program\", \"program\", \"default\", \
                 \"default\"]"
            ),
            "{json}"
        );
        assert!(
            !json.contains("\"pipeline_id\": 6, \"channels\""),
            "a pipeline that never drew publishes no row: {json}"
        );
        // Two fills, both in channels 2 and 3 of the same row.
        assert!(json.contains("\"default\": 2"), "{json}");
        assert!(json.contains("\"unsourced\": 2"), "{json}");
        assert!(
            json.contains("\"default_by_channel\": [0, 0, 1, 1]"),
            "the fourth channel is a fill in one of the two rows: {json}"
        );
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces"
        );
        reset_censuses();
        draw_probe::reset();
    }

    /// A row replaced for the same pipeline is published once, and a ledger
    /// over its cap still publishes one valid, bounded member.
    #[test]
    fn the_position_sources_member_replaces_rows_and_stays_under_its_cap() {
        use victory_shader::emit::PositionSource::{Default, Program};

        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&indexed_draw(11));
        note_position_sources(11, [Program, Program, Program, Program]);
        note_position_sources(11, [Program, Program, Default, Default]);
        let json = pipeline_census().json_value();
        assert!(json.contains("\"rows\": 1"), "{json}");
        assert_eq!(
            json.matches("[\"program\", \"program\"").count(),
            1,
            "the later row replaces the earlier one: {json}"
        );
        assert!(
            json.contains("\"channels\": [\"program\", \"program\", \"default\", \"default\"]"),
            "{json}"
        );

        reset_censuses();
        for pipeline_id in 1..=(MAX_POSITION_SOURCES as u64 + 4) {
            note_pipeline_work(&indexed_draw(pipeline_id));
            note_position_sources(pipeline_id, [Program, Program, Default, Default]);
        }
        let census = pipeline_census();
        let json = census.json_value();
        assert!(
            json.len() <= MAX_PIPELINE_CENSUS_JSON_BYTES,
            "{} bytes",
            json.len()
        );
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "balanced braces"
        );
        assert_eq!(census.position_sources.len(), MAX_POSITION_SOURCES);
        assert!(
            census.position_sources_omitted > 0,
            "a row past the ledger cap is counted, not dropped silently"
        );
        assert!(
            json.contains(&format!(
                "\"rows\": {}, \"omitted\": {}",
                MAX_POSITION_SOURCES, census.position_sources_omitted
            )),
            "the row cap and its omission count are published: {json}"
        );
        reset_censuses();
        draw_probe::reset();
    }

    /// Cycle 29: a `VMPP`-carrying registration publishes its exact row —
    /// the four channel tags plus the flag/mask words — inside the same
    /// bounded `position_sources` member.
    #[test]
    fn the_position_sources_member_publishes_the_provenance_chunk() {
        use crate::macos::registry::{PositionChannelSource, PositionProvenance};

        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&indexed_draw(21));
        note_position_provenance(
            21,
            &PositionProvenance {
                pos0_exported: true,
                reads_root_cbv: true,
                reads_memory_space: false,
                reads_stage_in: true,
                reads_vertex_id: true,
                channels: [
                    PositionChannelSource::Program,
                    PositionChannelSource::DefaultZero,
                    PositionChannelSource::DefaultOne,
                    PositionChannelSource::Unsourced,
                ],
                written_mask: 0b0001,
            },
        );
        let census = pipeline_census();
        let json = census.json_value();
        assert!(
            json.contains(
                "\"pipeline_id\": 21, \"channels\": [\"program\", \"default_zero\", \
                 \"default_one\", \"unsourced\"], \"pos0_exported\": true, \
                 \"written_mask\": 1, \"reads_root_cbv\": true, \
                 \"reads_memory_space\": false, \"reads_stage_in\": true, \
                 \"reads_vertex_id\": true, \"any_unsourced\": true"
            ),
            "{json}"
        );
        // The legacy counts still name both fills and the unsourced channel.
        assert!(json.contains("\"default\": 2"), "{json}");
        assert!(json.contains("\"default_zero\": 1"), "{json}");
        assert!(json.contains("\"default_one\": 1"), "{json}");
        assert!(json.contains("\"unsourced\": 1"), "{json}");
        assert!(json.contains("\"pos0_exported\": 1"), "{json}");
        assert!(json.contains("\"any_unsourced\": 1"), "{json}");
        reset_censuses();
        draw_probe::reset();
    }

    /// Cycle 29: the root-view member publishes bounded numbers and one shape
    /// word per pipeline; every shape word is decided from the numbers alone.
    #[test]
    fn the_root_view_words_member_is_bounded_numbers_and_one_shape_word() {
        reset_root_view_words();
        let mut words = [0u8; 64];
        // Column-major 4x4 with a 2D scale and a translation.
        let values: [f32; 16] = [
            2.0, 0.0, 0.0, 0.0, //
            0.0, 3.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            1.5, -2.0, 0.0, 1.0,
        ];
        for (index, value) in values.iter().enumerate() {
            words[index * 4..index * 4 + 4].copy_from_slice(&value.to_bits().to_le_bytes());
        }
        for pipeline_id in 1..=5u64 {
            assert!(wants_root_view_words(pipeline_id));
            note_root_view_words(pipeline_id, Some(&words), true);
        }
        let member = root_view_words_member();
        assert!(member.contains("\"rows\": 5"), "{member}");
        assert!(
            member.contains("\"shape\": \"2d-scale-offset\""),
            "{member}"
        );
        assert!(member.contains("\"finite_words\": 16"), "{member}");
        assert!(member.contains("\"words_read\": 16"), "{member}");
        assert!(member.contains("\"vertex_stage\": true"), "{member}");
        // The 3.0 magnitude is the largest and the smallest non-zero one is 1.0.
        assert!(member.contains("\"min_magnitude\": 1.000000"), "{member}");
        assert!(member.contains("\"max_magnitude\": 3.000000"), "{member}");
        assert!(
            member.len() <= MAX_ROOT_VIEW_WORDS_JSON_BYTES,
            "{} bytes",
            member.len()
        );
        assert_eq!(
            member.matches('{').count(),
            member.matches('}').count(),
            "balanced braces"
        );
        assert_eq!(
            member.matches('[').count(),
            member.matches(']').count(),
            "balanced brackets"
        );

        // Sampling stops after ROOT_VIEW_WORD_SAMPLES draws.
        for _ in 0..ROOT_VIEW_WORD_SAMPLES {
            note_root_view_words(1, Some(&[0u8; 64]), true);
        }
        assert!(!wants_root_view_words(1));

        // A ledger at its cap takes no more rows and counts the omission.
        for pipeline_id in 6..=12u64 {
            note_root_view_words(pipeline_id, Some(&words), false);
        }
        assert!(!wants_root_view_words(99));
        let member = root_view_words_member();
        assert!(member.contains("\"rows\": 8"), "{member}");
        assert!(member.contains("\"omitted\": 4"), "{member}");
        reset_root_view_words();
    }

    /// The shape classifier: structural decisions only, from the numbers.
    #[test]
    fn the_root_view_shape_is_decided_from_the_numbers_only() {
        let mut words = [0.0f32; ROOT_VIEW_WORD_COUNT];
        assert_eq!(classify_root_view_shape(&words), ROOT_VIEW_SHAPE_ZEROS);

        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        assert_eq!(
            classify_root_view_shape(&identity),
            ROOT_VIEW_SHAPE_IDENTITY
        );

        // A pure 2D scale with no translation is still a 2D affine transform.
        words = [0.0; ROOT_VIEW_WORD_COUNT];
        words[0] = 2.0;
        words[5] = 0.5;
        words[10] = 1.0;
        words[15] = 1.0;
        assert_eq!(
            classify_root_view_shape(&words),
            ROOT_VIEW_SHAPE_2D_SCALE_OFFSET
        );

        // A full 3D affine world-view-projection transform.
        words = identity;
        words[14] = -1.0;
        words[10] = 0.25;
        assert_eq!(classify_root_view_shape(&words), ROOT_VIEW_SHAPE_4X4);

        // A projective matrix has a non-zero last column.
        words = identity;
        words[3] = 0.001;
        assert_eq!(classify_root_view_shape(&words), ROOT_VIEW_SHAPE_OTHER);
    }

    /// The root-view member stays under its hard cap with maximum-width numbers.
    #[test]
    fn a_full_root_view_member_stays_under_its_hard_cap() {
        reset_root_view_words();
        let mut words = [0u8; 64];
        for index in 0..16 {
            // A large negative, non-finite and integer mix.
            let bits = match index % 3 {
                0 => u32::MAX,
                1 => (-1.0e30f32).to_bits(),
                _ => 3_276_500u32,
            };
            words[index * 4..index * 4 + 4].copy_from_slice(&bits.to_le_bytes());
        }
        for pipeline_id in 1..=MAX_ROOT_VIEW_WORDS_ROWS as u64 {
            note_root_view_words(pipeline_id, Some(&words), true);
        }
        let member = root_view_words_member();
        assert!(
            member.len() <= MAX_ROOT_VIEW_WORDS_JSON_BYTES,
            "{} bytes",
            member.len()
        );
        assert!(
            !member.contains("NaN") && !member.contains("inf"),
            "a non-finite word is published as null: {member}"
        );
        reset_root_view_words();
    }

    /// A full probe (every row, every layout slot, every format) stays inside
    /// its hard cap and the object stays balanced.
    #[test]
    fn a_full_probe_stays_under_its_hard_cap() {
        draw_probe::reset();
        for pipeline_id in 1..=MAX_PIPELINES as u64 {
            draw_probe::note_visibility(pipeline_id, u64::MAX);
            draw_probe::note_vmvd(
                pipeline_id,
                VmvdSummary {
                    attributes: u32::MAX,
                    slots: (0..(MAX_VMVD_SLOTS as u32 + 4))
                        .map(|buffer_index| VmvdSlot {
                            buffer_index,
                            stride: u32::MAX,
                            step: StepFunction::PerInstance,
                            attributes: u32::MAX,
                        })
                        .collect(),
                    formats: vec!["uint4x4"; MAX_VMVD_FORMATS + 4],
                },
            );
            draw_probe::note_vertex_bounds(
                pipeline_id,
                VertexBounds {
                    min: [f32::MIN; 3],
                    max: [f32::MAX; 3],
                    vertices: u32::MAX,
                },
            );
            draw_probe::note_index_range(pipeline_id, 0, u32::MAX);
            draw_probe::note_root_views(pipeline_id, u32::MAX, 0);
            draw_probe::note_draw_state(
                pipeline_id,
                ProbeDrawState {
                    blend_enabled: true,
                    color_write_mask: u32::MAX,
                    cull_mode: CullMode::Back,
                    winding: Winding::CounterClockwise,
                    viewport_depth_min: f32::MIN,
                    viewport_depth_max: f32::MAX,
                },
            );
        }
        let member = draw_probe_member();
        assert!(
            member.len() <= MAX_DRAW_PROBE_JSON_BYTES,
            "{} bytes over the {MAX_DRAW_PROBE_JSON_BYTES}-byte cap",
            member.len()
        );
        assert!(
            !member.contains("\"bounded\":true"),
            "a full probe fits the cap without the fallback: {} bytes",
            member.len()
        );
        assert_eq!(member.matches("\"pipeline\":").count(), MAX_PIPELINES);

        let json = WorkTraceEvidence::default().json_value();
        assert!(
            json.contains(&member),
            "the full probe is published in the evidence object"
        );
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "{} bytes are structurally balanced",
            json.len()
        );
        assert!(
            !json.contains("NaN") && !json.contains("inf"),
            "no non-finite token reaches the object"
        );
        draw_probe::reset();
    }

    /// A traced indexed row never presents a pipeline total as one draw's count:
    /// it publishes `..._pipeline_total` with `visibility_scope: "pipeline"`, or
    /// `null` with `"none"` when the producer noted nothing.
    #[test]
    fn an_indexed_probe_row_publishes_a_named_visibility_scope() {
        draw_probe::reset();
        reset();
        set_work_details_only(true);
        note_submission_work(&indexed_draw(6));
        draw_probe::note_visibility(6, 9);
        let json = work_trace_evidence().indexed_probe.json_value();
        assert!(
            json.contains("\"visibility_samples_passed_pipeline_total\": 9"),
            "{json}"
        );
        assert!(
            json.contains("\"visibility_scope\": \"pipeline\""),
            "{json}"
        );
        assert!(
            !json.contains("\"visibility_samples_passed\":"),
            "a total is never published as a draw count: {json}"
        );

        reset();
        set_work_details_only(true);
        note_submission_work(&indexed_draw(7));
        let json = work_trace_evidence().indexed_probe.json_value();
        assert!(
            json.contains("\"visibility_samples_passed\": null"),
            "{json}"
        );
        assert!(json.contains("\"visibility_scope\": \"none\""), "{json}");
        reset();
        draw_probe::reset();
    }

    // ---- Cycle 28: the member is the producer's own string ------------------

    /// The emitted member is byte-identical to the producer's own object.
    ///
    /// This is the containment contract: nothing here enumerates a probe field,
    /// so a field added to `draw_probe.rs` later arrives without an edit in this
    /// file. It is also the regression guard for the old field-by-field
    /// re-serialisation: that code could not reproduce an unknown field (the
    /// `root_view_nonzero_bytes` and `stride_mismatch_draws` rows below are
    /// published by the producer and never enumerated here), so replacing the
    /// pass-through makes this assertion fail.
    #[test]
    fn the_probe_member_is_the_producers_own_string() {
        draw_probe::reset();
        draw_probe::note_visibility(6, 12);
        draw_probe::note_stride_mismatch(6, 24, 16);
        draw_probe::note_root_view_prefix(6, 18);
        let producer = draw_probe::json_fields();
        let member = draw_probe_member();
        assert_eq!(member, producer, "the member is never re-serialised");
        assert!(member.contains("\"stride_mismatch_draws\":1"), "{member}");
        assert!(
            member.contains("\"root_view_nonzero_bytes\":18"),
            "{member}"
        );
        let json = WorkTraceEvidence::default().json_value();
        assert!(json.contains(&producer), "{json}");
        draw_probe::reset();
    }

    /// The verbatim member is still one balanced object under the hard cap with
    /// every pipeline row present, and the evidence object stays balanced.
    #[test]
    fn the_verbatim_member_is_valid_and_bounded() {
        draw_probe::reset();
        for pipeline_id in 1..=MAX_PIPELINES as u64 {
            draw_probe::note_visibility(pipeline_id, u64::MAX);
            draw_probe::note_vmvd(
                pipeline_id,
                VmvdSummary {
                    attributes: u32::MAX,
                    slots: (0..MAX_VMVD_SLOTS)
                        .map(|buffer_index| VmvdSlot {
                            buffer_index: buffer_index as u32,
                            stride: u32::MAX,
                            step: StepFunction::PerVertex,
                            attributes: u32::MAX,
                        })
                        .collect(),
                    formats: vec!["uint4x4"; MAX_VMVD_FORMATS],
                },
            );
        }
        let member = draw_probe_member();
        assert!(
            member.len() <= MAX_DRAW_PROBE_JSON_BYTES,
            "{}",
            member.len()
        );
        assert_eq!(member, draw_probe::json_fields());
        assert_eq!(member.matches("\"pipeline\":").count(), MAX_PIPELINES);
        assert_structural_json(&member);
        let json = WorkTraceEvidence::default().json_value();
        assert_structural_json(&json);
        assert!(json.contains(&member), "the member is embedded whole");
        draw_probe::reset();
    }

    /// The over-cap fallback keeps whole producer rows only, closes the array,
    /// and marks the truncation with the fixed `bounded` word.
    #[test]
    fn an_over_cap_probe_is_truncated_at_a_row_boundary() {
        // A synthetic producer string: the real probe cannot exceed the cap with
        // its own row/layout/format bounds, so the boundary scanner is exercised
        // directly with two oversized rows.
        let row = format!(
            "{{\"pipeline\":1,\"blob\":\"{}{}\"}}",
            "x".repeat(14_000),
            "}]}"
        );
        let producer = format!("{DRAW_PROBE_PREFIX}{row},{row}]}}");
        assert!(producer.len() > MAX_DRAW_PROBE_JSON_BYTES);
        let bounded = bounded_draw_probe(&producer);
        assert!(
            bounded.len() <= MAX_DRAW_PROBE_JSON_BYTES,
            "{} bytes",
            bounded.len()
        );
        assert!(bounded.contains("\"bounded\":true"), "{bounded}");
        assert!(bounded.contains("\"omitted\":1"), "{bounded}");
        assert_eq!(
            bounded.matches("\"pipeline\":").count(),
            1,
            "one whole row is kept"
        );
        assert!(bounded.contains("\"blob\":\"xxx"), "{bounded}");
        assert!(
            !bounded.contains("\"blob\":\"x}}"),
            "no row is cut mid-string"
        );
        assert!(
            bounded.starts_with("\"draw_probe\":{\"pipelines\":[{\"pipeline\":1,"),
            "{bounded}"
        );
        assert!(
            bounded.ends_with("],\"bounded\":true,\"omitted\":1}"),
            "{bounded}"
        );
        assert_structural_json(&bounded);
    }

    // ---- Cycle 28: per-pipeline visibility on every drawing pipeline --------

    fn drawing_commands(pipeline_id: u64) -> Vec<CommandV3> {
        vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 3,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }),
        ]
    }

    /// Structural JSON check for the generated, numbers-only members.
    ///
    /// The crate has no JSON-parser dependency and this task may not add one, so
    /// the test walks the bytes outside string literals and requires every
    /// bracket and brace to close, nothing to remain inside a string, and no
    /// non-finite token. That is exactly the malformation a hand-built
    /// serialiser can introduce here; a full parse would need a new dependency.
    fn assert_structural_json(json: &str) {
        let mut depth = 0i32;
        let mut in_string = false;
        let mut escaped = false;
        for byte in json.bytes() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => in_string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => depth -= 1,
                _ => {}
            }
            assert!(depth >= 0, "a closing bracket has no opener: {json}");
        }
        assert_eq!(depth, 0, "unbalanced brackets: {json}");
        assert!(!in_string, "unterminated string: {json}");
        assert!(!json.contains("NaN") && !json.contains("inf"), "{json}");
    }

    /// One census row's text, from its `pipeline_id` to the next row or the end.
    fn census_row(json: &str, pipeline_id: u64) -> &str {
        let marker = format!("\"pipeline_id\": {pipeline_id},");
        let start = json
            .find(&marker)
            .unwrap_or_else(|| panic!("{marker} missing from {json}"));
        let rest = &json[start..];
        let end = rest[1..]
            .find("{\"pipeline_id\":")
            .map_or(rest.len(), |offset| offset + 1);
        &rest[..end]
    }

    /// Every drawing pipeline publishes explicit visibility numbers, including
    /// the pipelines the probe never armed: `0/0` with
    /// `visibility_armed: false`, never a missing row and never `null`.
    #[test]
    fn every_drawing_pipeline_publishes_explicit_visibility_numbers() {
        reset_censuses();
        draw_probe::reset();
        for pipeline_id in [1u64, 2, 3, 5, 6] {
            note_pipeline_work(&drawing_commands(pipeline_id));
        }
        let census = pipeline_census();
        assert_eq!(census.verdict().drawing_pipelines, 5);
        assert_eq!(census.verdict().drawing_pipelines_armed, 0);
        let json = census.json_value();
        for pipeline_id in [1u64, 2, 3, 5, 6] {
            let row = census_row(&json, pipeline_id);
            assert!(
                row.contains("\"visibility_armed\": false"),
                "pipeline {pipeline_id}: {row}"
            );
            assert!(
                row.contains("\"visibility_armed_draws\": 0"),
                "pipeline {pipeline_id}: {row}"
            );
            assert!(
                row.contains("\"visibility_samples_passed\": 0"),
                "pipeline {pipeline_id}: {row}"
            );
            assert!(
                !row.contains("\"visibility_armed_draws\": null")
                    && !row.contains("\"visibility_samples_passed\": null"),
                "explicit numbers: pipeline {pipeline_id}: {row}"
            );
        }
        assert!(
            census_row(&json, 1).contains(
                "\"probe_known\": false, \"visibility_scope\": \"none\", \
                 \"visibility_armed\": false, \"visibility_armed_draws\": 0, \
                 \"visibility_samples_passed\": 0"
            ),
            "{}",
            census_row(&json, 1)
        );
        draw_probe::reset();
        reset_censuses();
    }

    /// A pipeline that armed and read `0` is a different row from one that armed
    /// and read samples: the census carries the distinction, not only the
    /// top-level probe.
    #[test]
    fn a_census_row_distinguishes_measured_zero_from_measured_passes() {
        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&drawing_commands(5));
        note_pipeline_work(&drawing_commands(6));
        draw_probe::note_visibility(5, 0);
        draw_probe::note_visibility(6, 2);
        let json = pipeline_census().json_value();
        let five = json
            .split("\"pipeline_id\": 5,")
            .nth(1)
            .expect("pipeline 5 row");
        let six = json
            .split("\"pipeline_id\": 6,")
            .nth(1)
            .expect("pipeline 6 row");
        assert!(
            five.contains(
                "\"visibility_armed\": true, \"visibility_armed_draws\": 1, \
                 \"visibility_samples_passed\":0"
            ),
            "{five}"
        );
        assert!(
            six.contains(
                "\"visibility_armed\": true, \"visibility_armed_draws\": 1, \
                 \"visibility_samples_passed\":2"
            ),
            "{six}"
        );
        let verdict = pipeline_census().verdict();
        assert_eq!(verdict.drawing_pipelines, 2);
        assert_eq!(verdict.drawing_pipelines_armed, 2);
        assert_eq!(verdict.visibility_armed_draws, 2);
        assert_eq!(verdict.visibility_samples_passed, 2);
        draw_probe::reset();
        reset_censuses();
    }

    /// The aggregate publishes the one number per verdict question and stays
    /// bounded and asset-free.
    ///
    /// Cycle 32: the sampled pipeline's colour verdict is folded in beside the
    /// byte maximum, so one member answers "did the target get pixels" and "what
    /// colour". A row with no colour verdict publishes `null` pixel members (see
    /// `a_byte_only_sample_publishes_null_pixel_members`); here every sampled
    /// row carries one.
    #[test]
    fn the_verdict_aggregate_folds_the_retained_rows() {
        reset_censuses();
        draw_probe::reset();
        note_pipeline_work(&drawing_commands(6));
        note_pipeline_work(&drawing_commands(5));
        note_pipeline_work(&drawing_commands(2));
        draw_probe::note_visibility(6, 0);
        draw_probe::note_visibility(5, 3);
        note_pipeline_rt_sample_color(
            6,
            4_096,
            64,
            Some(RtColorVerdict {
                pixels: 4_096,
                nonzero_pixels: 64,
                unique_luma_buckets: 2,
                min_rgba: [0, 0, 0, 255],
                max_rgba: [255, 0, 0, 255],
                mean_rgba: [4, 0, 0, 255],
            }),
        );
        note_pipeline_rt_sample(5, 2_048, 32);
        let fields = pipeline_verdict_fields();
        for expected in [
            "\"drawing_pipelines\": 3",
            "\"drawing_pipelines_armed\": 2",
            "\"visibility_armed_draws\": 2",
            "\"visibility_samples_passed\": 3",
            "\"rt_nonzero_bytes_max\": 4096",
            "\"rt_max_pipeline\": 6",
            "\"rt_pixels_known\": true",
            "\"rt_sample_pixels\": 4096",
            "\"rt_nonzero_pixels\": 64",
            "\"rt_unique_luma_buckets\": 2",
            "\"rt_min_rgba\": [0, 0, 0, 255]",
            "\"rt_max_rgba\": [255, 0, 0, 255]",
            "\"rt_mean_rgba\": [4, 0, 0, 255]",
        ] {
            assert!(
                fields.contains(expected),
                "{expected} missing from {fields}"
            );
        }
        assert!(fields.len() < 768, "{} bytes", fields.len());
        assert!(!fields.contains("null"), "{fields}");
        draw_probe::reset();
        reset_censuses();
    }

    /// A sampled row with no pixel verdict publishes `null` pixel members and
    /// `rt_pixels_known: false`: a bytes-only sample is never a measured zero
    /// pixel count.
    #[test]
    fn a_byte_only_sample_publishes_null_pixel_members() {
        reset_censuses();
        note_pipeline_work(&drawing_commands(3));
        note_pipeline_rt_sample(3, 128, 1);
        let fields = pipeline_verdict_fields();
        assert!(fields.contains("\"rt_pixels_known\": false"), "{fields}");
        assert!(fields.contains("\"rt_sample_pixels\": null"), "{fields}");
        assert!(
            fields.contains("\"rt_unique_luma_buckets\": null"),
            "{fields}"
        );
        assert!(fields.contains("\"rt_nonzero_bytes_max\": 128"), "{fields}");
        reset_censuses();
    }

    /// The attribute offsets the fragment-probe decode tests use: a 24-byte
    /// element, `uchar_norm4` colour at 0, `float3` position at 4, `float2` UV
    /// at 16.
    fn probe_offsets() -> VertexAttributeOffsets {
        VertexAttributeOffsets {
            stride: 24,
            color: Some(0),
            position: Some(4),
            uv: Some(16),
        }
    }

    /// Cycle 31: `fragment_probe` carries one bounded row per drawing pipeline
    /// with every required field, and every unmeasured field is `null` with a
    /// reason word rather than a zero that looks like a measurement.
    #[test]
    fn the_fragment_probe_publishes_a_row_for_every_drawing_pipeline() {
        reset_censuses();
        crate::macos::device::reset_pipeline_pass_compatibility();
        draw_probe::reset();
        reset_fragment_probe();
        for pipeline_id in [1u64, 2, 3, 5, 6] {
            note_declared_blend(
                pipeline_id,
                FragmentBlendFactors {
                    enabled: pipeline_id == 2,
                    src_rgb: "src_alpha",
                    dst_rgb: "inv_src_alpha",
                    rgb_op: "add",
                    src_alpha: "one",
                    dst_alpha: "zero",
                    alpha_op: "add",
                    write_mask: 0x0F,
                },
                u64::from(pipeline_id == 2),
            );
        }
        let member = fragment_probe_member();
        assert_structural_json(&member);
        assert!(
            member.starts_with("\"fragment_probe\": {\"rows\": 5, \"omitted\": 0"),
            "{member}"
        );
        assert!(
            member.len() <= MAX_FRAGMENT_PROBE_JSON_BYTES,
            "{} bytes exceeds the cap",
            member.len()
        );
        for pipeline_id in [1u64, 2, 3, 5, 6] {
            let row = census_row(&member, pipeline_id);
            for field in [
                "\"blend\": {",
                "\"factors\": null",
                "\"factors_reason\": \"no_compiled_blend_producer\"",
                "\"declared_blend\": {",
                "\"src_rgb\": \"src_alpha\"",
                "\"dst_rgb\": \"inv_src_alpha\"",
                "\"rgb_op\": \"add\"",
                "\"src_alpha\": \"one\"",
                "\"dst_alpha\": \"zero\"",
                "\"alpha_op\": \"add\"",
                "\"write_mask\": 15",
                "\"format\": null",
                "\"format_word\": \"none\"",
                "\"vertex\": {",
                "\"color_attribute\": null",
                "\"color_min\": null",
                "\"color_max\": null",
                "\"samples\": {",
                "\"color\": null",
                "\"position\": null",
                "\"uv\": null",
                "\"fragment\": {",
                "\"argbuf_nonzero_words\": null",
                "\"argbuf_scan_words\": null",
                "\"argbuf_total_bytes\": null",
                "\"textures\": null",
                "\"samplers\": null",
                "\"written_mask\": null",
                "\"writes_target0\": null",
                "\"reads_stage_in\": null",
                "\"reads_texture\": null",
                "\"reads_constant_buffer\": null",
                "\"source\": \"not_wired\"",
            ] {
                assert!(
                    row.contains(field),
                    "pipeline {pipeline_id} is missing {field}: {row}"
                );
            }
        }
        reset_fragment_probe();
        draw_probe::reset();
        crate::macos::device::reset_pipeline_pass_compatibility();
        reset_censuses();
    }

    /// An all-zero vertex window is a *measurement* of a black stream: the
    /// colour extent is exactly zero and the reason word says the decode
    /// succeeded, so `max = 0` can never be read as "not measured".
    #[test]
    fn an_all_zero_vertex_window_measures_a_zero_colour_max() {
        let offsets = probe_offsets();
        let bytes = vec![0u8; offsets.stride as usize * FRAGMENT_PROBE_VERTEX_SAMPLES];
        let window = decode_vertex_window(&bytes, &offsets);
        assert_eq!(window.vertices, FRAGMENT_PROBE_VERTEX_SAMPLES as u32);
        assert!(window.finite, "{window:?}");
        assert_eq!(window.reason, FRAGMENT_REASON_NONE);
        assert_eq!(window.color_max, [0.0; 4]);
        assert_eq!(window.color_min, [0.0; 4]);
        assert_eq!(window.position[0], [0.0; 3]);
        assert_eq!(window.uv[3], [0.0; 2]);

        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
        note_fragment_vertex_window(2, &bytes, &offsets);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(
            row.contains("\"color_max\": [0.000000,0.000000,0.000000,0.000000]"),
            "{row}"
        );
        assert!(
            row.contains("\"color_source\": \"decoded_window\""),
            "{row}"
        );
        assert!(row.contains("\"color_reason\": \"none\""), "{row}");
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// One non-zero colour channel survives the decode exactly: `0x80` is
    /// `128/255` in f32, `0xFF` is exactly `1.0`, and the untouched channels
    /// stay at an exact zero.
    #[test]
    fn a_single_non_zero_colour_channel_round_trips_exactly() {
        let offsets = probe_offsets();
        let stride = offsets.stride as usize;
        let mut bytes = vec![0u8; stride * FRAGMENT_PROBE_VERTEX_SAMPLES];
        for vertex in 0..FRAGMENT_PROBE_VERTEX_SAMPLES {
            bytes[vertex * stride + 1] = 128;
        }
        let window = decode_vertex_window(&bytes, &offsets);
        let expected = 128.0f32 / 255.0f32;
        assert_eq!(window.color_max, [0.0, expected, 0.0, 0.0]);
        assert_eq!(window.color_min, [0.0, expected, 0.0, 0.0]);
        for vertex in 0..FRAGMENT_PROBE_VERTEX_SAMPLES {
            assert_eq!(window.color[vertex][1], expected);
        }

        // `0xFF` is exactly one, and the other channels are exactly zero.
        let mut full = vec![0u8; stride * FRAGMENT_PROBE_VERTEX_SAMPLES];
        for vertex in 0..FRAGMENT_PROBE_VERTEX_SAMPLES {
            full[vertex * stride + 3] = 255;
        }
        let window = decode_vertex_window(&full, &offsets);
        assert_eq!(window.color_max, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(window.color_min, [0.0, 0.0, 0.0, 1.0]);

        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
        note_fragment_vertex_window(2, &bytes, &offsets);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(
            row.contains("\"color_max\": [0.000000,0.501961,0.000000,0.000000]"),
            "{row}"
        );
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// A short window is a named value, not four invented zeros.
    #[test]
    fn a_window_shorter_than_one_element_publishes_a_reason() {
        let offsets = probe_offsets();
        let window = decode_vertex_window(&[0u8; 8], &offsets);
        assert_eq!(window.vertices, 0);
        assert!(!window.finite);
        assert_eq!(window.reason, FRAGMENT_REASON_SHORT_WINDOW);
        // A stream with no colour attribute is not a black colour.
        let no_colour = VertexAttributeOffsets {
            color: None,
            ..offsets
        };
        let window = decode_vertex_window(&vec![0u8; 24 * 4], &no_colour);
        assert_eq!(window.vertices, 0);
        assert_eq!(window.reason, FRAGMENT_REASON_NO_LAYOUT);
    }

    /// The always-on wire scan attributes the guest's declared blend state to
    /// the pipeline that drew, and a second, different declaration under the
    /// same pipeline is published as a conflict instead of being averaged.
    #[test]
    fn the_wire_blend_state_reaches_the_fragment_probe() {
        use crate::wire_v3::{
            BlendAttachment, BlendFactor, BlendOperation, BlendState, DrawIndexedState, PipelineRef,
        };
        reset_censuses();
        draw_probe::reset();
        reset_fragment_probe();
        let blend = |write_mask: u8| BlendState {
            independent_blend: false,
            alpha_to_coverage: false,
            attachments: vec![BlendAttachment {
                enable: false,
                src_color: BlendFactor::One,
                dst_color: BlendFactor::Zero,
                color_op: BlendOperation::Add,
                src_alpha: BlendFactor::One,
                dst_alpha: BlendFactor::Zero,
                alpha_op: BlendOperation::Add,
                write_mask,
            }],
        };
        let draw = || {
            CommandV3::DrawIndexed(DrawIndexedState {
                index_count: 6,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            })
        };
        let commands = vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 2 }),
            CommandV3::SetBlendState(blend(0x0F)),
            draw(),
            draw(),
        ];
        note_pipeline_work(&commands);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"src_rgb\": \"one\""), "{row}");
        assert!(row.contains("\"dst_rgb\": \"zero\""), "{row}");
        assert!(row.contains("\"write_mask\": 15"), "{row}");
        assert!(row.contains("\"draws\": 2"), "{row}");
        assert!(row.contains("\"conflict\": false"), "{row}");
        assert!(row.contains("\"enabled\": false"), "{row}");

        let commands = vec![
            CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 2 }),
            CommandV3::SetBlendState(blend(0b0111)),
            draw(),
        ];
        note_pipeline_work(&commands);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"write_mask\": 7"), "{row}");
        assert!(row.contains("\"draws\": 3"), "{row}");
        assert!(row.contains("\"conflict\": true"), "{row}");
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// The compiled side of the blend comparison: a producer that notes the
    /// state the descriptor was built with publishes its factors, and they sit
    /// beside the guest's declaration rather than replacing it.
    #[test]
    fn a_compiled_blend_state_is_published_beside_the_declaration() {
        use crate::wire_v3::{BlendAttachment, BlendFactor, BlendOperation, BlendState};
        reset_censuses();
        draw_probe::reset();
        reset_fragment_probe();
        let state = BlendState {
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
                write_mask: 0x0F,
            }],
        };
        note_pipeline_blend(2, &state);
        // The guest declares something else under the same pipeline.
        note_declared_blend(
            2,
            FragmentBlendFactors {
                enabled: false,
                src_rgb: "one",
                dst_rgb: "zero",
                ..FragmentBlendFactors::default()
            },
            581,
        );
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"enabled\": true"), "{row}");
        // The wire mask `0x0F` is Metal's `MTLColorWriteMaskAll` (15).
        assert!(row.contains("\"mask_mtl\": 15"), "{row}");
        assert!(
            row.contains(
                "\"factors\": {\"src_rgb\": \"src_alpha\", \"dst_rgb\": \"inv_src_alpha\", \
                 \"rgb_op\": \"add\", \"src_alpha\": \"one\", \"dst_alpha\": \"zero\", \
                 \"alpha_op\": \"add\"}"
            ),
            "{row}"
        );
        assert!(row.contains("\"factors_reason\": \"none\""), "{row}");
        assert!(row.contains("\"src_rgb\": \"one\""), "{row}");
        assert!(row.contains("\"draws\": 581"), "{row}");
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// The shape a Boot #61 row has: the descriptor declares the `uchar_norm4`
    /// colour attribute, and the extent decode produced nothing for it (a
    /// draw-time stride leaves no declared stride to decode with). The row
    /// names the format, keeps the extent `null`, and says why.
    #[test]
    fn a_declared_but_undecoded_colour_attribute_is_named_as_such() {
        reset_censuses();
        crate::macos::device::reset_pipeline_pass_compatibility();
        draw_probe::reset();
        reset_fragment_probe();
        draw_probe::note_vmvd(
            2,
            VmvdSummary {
                attributes: 3,
                slots: vec![VmvdSlot {
                    buffer_index: 0,
                    stride: 0,
                    step: StepFunction::PerVertex,
                    attributes: 3,
                }],
                formats: vec!["float3", "uchar_norm4", "float2"],
            },
        );
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"color_format\": \"uchar_norm4\""), "{row}");
        assert!(row.contains("\"color_attribute\": null"), "{row}");
        assert!(row.contains("\"color_min\": null"), "{row}");
        assert!(row.contains("\"color_max\": null"), "{row}");
        assert!(
            row.contains("\"color_reason\": \"no_decoded_extent\""),
            "{row}"
        );
        reset_fragment_probe();
        draw_probe::reset();
        crate::macos::device::reset_pipeline_pass_compatibility();
        reset_censuses();
    }

    /// The compiled and declared states are two measurements, so the row marks
    /// a disagreement between them and leaves the flag `null` while one side is
    /// unmeasured.
    #[test]
    fn the_compiled_and_declared_states_are_compared() {
        use crate::wire_v3::{BlendAttachment, BlendFactor, BlendOperation, BlendState};
        reset_censuses();
        draw_probe::reset();
        reset_fragment_probe();
        let compiled = BlendState {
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
                write_mask: 0x0F,
            }],
        };
        let declared = |enabled: bool, mask: u8| FragmentBlendFactors {
            enabled,
            src_rgb: "one",
            dst_rgb: "zero",
            write_mask: mask,
            ..FragmentBlendFactors::default()
        };

        // Only the compiled side: no comparison is possible yet.
        note_pipeline_blend(2, &compiled);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"factors_reason\": \"none\""), "{row}");
        assert!(row.contains("\"mismatch\": null"), "{row}");
        assert!(row.contains("\"checked\": \"SetBlendState\""), "{row}");

        // A declaration that disagrees with the compiled state is a mismatch.
        note_declared_blend(2, declared(false, 0x0F), 7);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"mismatch\": true"), "{row}");

        // The same factors on both sides: measured and equal.
        note_declared_blend(
            2,
            FragmentBlendFactors {
                enabled: true,
                src_rgb: "src_alpha",
                dst_rgb: "inv_src_alpha",
                ..FragmentBlendFactors::default()
            },
            1,
        );
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"mismatch\": false"), "{row}");
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// A pipeline whose own state was read and carries no blend attachment is a
    /// measurement of absence: the row names it instead of `no_encoded_state`.
    #[test]
    fn a_pipeline_without_a_blend_state_names_the_measurement() {
        reset_censuses();
        draw_probe::reset();
        reset_fragment_probe();
        note_pipeline_blend_absent(2, FRAGMENT_REASON_NO_PIPELINE_BLEND);
        let member = fragment_probe_member();
        let row = census_row(&member, 2);
        assert!(row.contains("\"known\": false"), "{row}");
        assert!(
            row.contains("\"reason\": \"no_blend_state_in_pipeline\""),
            "{row}"
        );
        assert!(
            row.contains("\"factors_reason\": \"no_blend_state_in_pipeline\""),
            "{row}"
        );
        assert!(row.contains("\"mismatch\": null"), "{row}");
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// An absent vertex window publishes the stride the decode would have used
    /// and the exact reason, never four zeros dressed as a measurement.
    #[test]
    fn an_absent_vertex_window_names_its_reason_and_stride() {
        reset_censuses();
        draw_probe::reset();
        reset_fragment_probe();
        note_fragment_vertex_window_absent(2, 24, FRAGMENT_REASON_UNREADABLE);
        let member = fragment_probe_member();
        assert_structural_json(&member);
        let row = census_row(&member, 2);
        assert!(row.contains("\"stride\": 24"), "{row}");
        assert!(row.contains("\"color_min\": null"), "{row}");
        assert!(row.contains("\"color_max\": null"), "{row}");
        assert!(row.contains("\"color_reason\": \"unreadable\""), "{row}");
        assert!(
            row.contains(
                "\"samples\": {\"vertices\": 0, \"finite\": false, \"color\": null, \
                 \"position\": null, \"uv\": null, \"source\": \"not_wired\", \
                 \"reason\": \"unreadable\"}"
            ),
            "{row}"
        );
        // No stride means no stride: the member is `null`, not `0`.
        note_fragment_vertex_window_absent(3, 0, FRAGMENT_REASON_NO_STRIDE);
        let member = fragment_probe_member();
        let row = census_row(&member, 3);
        assert!(row.contains("\"stride\": null"), "{row}");
        assert!(row.contains("\"reason\": \"no_stride\""), "{row}");
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// The fragment stage's own argument buffer is a measurement beside the
    /// pixel program's named absence: the numbers are the scan's, and every
    /// program fact stays `null` with the seam that refused it.
    #[test]
    fn the_fragment_argument_buffer_is_published_beside_a_named_pixel_reason() {
        reset_censuses();
        draw_probe::reset();
        reset_fragment_probe();
        note_fragment_stage_inputs(
            2,
            FragmentStageInputs::from_argbuf(FragmentArgBufInputs {
                nonzero_words: 3,
                scan_words: 6,
                total_bytes: 24,
                textures: 1,
                samplers: 1,
                source: FRAGMENT_SOURCE_ARGBUF,
                reason: FRAGMENT_REASON_NONE,
            }),
        );
        let member = fragment_probe_member();
        assert_structural_json(&member);
        let row = census_row(&member, 2);
        for expected in [
            "\"argbuf_nonzero_words\": 3",
            "\"argbuf_scan_words\": 6",
            "\"argbuf_total_bytes\": 24",
            "\"textures\": 1",
            "\"samplers\": 1",
            "\"written_mask\": null",
            "\"writes_target0\": null",
            "\"reads_stage_in\": null",
            "\"source\": \"fragment_argument_buffer\"",
            "\"reason\": \"none\"",
            "\"program_reason\": \"no_pixel_summary_producer\"",
        ] {
            assert!(row.contains(expected), "{expected} missing from {row}");
        }
        reset_fragment_probe();
        draw_probe::reset();
        reset_censuses();
    }

    /// A pipeline the probe never measured is absent, never a fabricated row;
    /// an empty ledger still publishes the object.
    #[test]
    fn an_empty_fragment_probe_still_publishes_the_object() {
        reset_censuses();
        crate::macos::device::reset_pipeline_pass_compatibility();
        draw_probe::reset();
        reset_fragment_probe();
        let member = fragment_probe_member();
        assert_eq!(
            member,
            "\"fragment_probe\": {\"rows\": 0, \"omitted\": 0, \"pipelines\": []}"
        );
    }
}
