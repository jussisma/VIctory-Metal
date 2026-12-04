//! D3D12 command-list to Wire v3 producer.
//!
//! Implements the `VICTORY_BACKEND=metal` translation of recorded command-list
//! state (render targets, viewports, PSOs, root arguments, vertex/index
//! buffers, draws, dispatches, barriers, copies, present) into
//! [`SubmissionV3`] batches, the version 3 stateful command stream described
//! by `crates/victory-metal/src/wire_v3.rs`.
//!
//! # Dependency direction
//!
//! `victory-gpu` is the Win64 guest-side crate and reuses the canonical
//! version 3 model from `victory_metal::wire_v3` ([`SubmissionV3`],
//! [`CommandV3`], [`BeginRenderPass`], ...): the producer owns recording and
//! lowering, the codec owns encoding. The IPC transport itself stays in the
//! separate bridge task; this module opens no socket and carries its
//! submissions only through [`WireV3Sink`].
//!
//! # Recording model
//!
//! Every method mirrors one D3D12 graphics-command-list entry point. State
//! calls only update the producer's state; the ordered command stream is
//! lowered when the state is first needed:
//!
//! - [`MetalProducer::set_render_targets`] (`OMSetRenderTargets`) records the
//!   requested attachments but does not emit `BeginRenderPass` yet, so clears
//!   and viewport/scissor calls that follow fold into the pass.
//! - The first draw or mesh dispatch opens the pass. Work never opens a
//!   second pass for the same attachments, so a pipeline, viewport or scissor
//!   change does not split it; changing the render targets or depth attachment
//!   does.
//! - [`MetalProducer::resource_barrier`], copies, compute dispatches and
//!   present close the pass first: the wire forbids those inside a pass.
//! - `flush` closes the pass and returns the submission for the commands
//!   recorded so far, with no sequence assigned; the transport assigns the
//!   session-wide sequence when the submission is enqueued, so a pass never
//!   spans two submissions and an empty or dropped stream consumes nothing.
//!
//! # Graphics and compute state stay separate
//!
//! D3D12 keeps one state block per command list and lets a title interleave
//! compute and graphics work in any order. Wire v3 does not: the host encodes
//! a dispatch on a compute encoder and a draw on a render encoder, and refuses
//! a command in the wrong one (`plan_encoder_segments` plus the per-segment
//! executor). The producer therefore keeps two disjoint state blocks and
//! settles them at different points in the stream:
//!
//! - `GraphicsState` (graphics PSO, viewport, scissor, primitive topology,
//!   vertex/index buffers, blend factor, stencil reference, graphics root
//!   constants/views/tables) is emitted only by `flush_graphics_state`, which
//!   requires an open render pass. A graphics-only command therefore never
//!   appears before `BeginRenderPass` or in a compute dispatch's preamble.
//! - `ComputeState` (compute PSO, threadgroup size, compute root
//!   arguments/tables/views) is emitted only by `begin_compute_dispatch`, which
//!   refuses to run while a render pass is open. Every compute segment
//!   re-emits its full state, because each segment is its own encoder.
//! - `SetDescriptorHeaps` is list-wide state, not encoder state: it is
//!   emitted once per change, outside any render pass, before the work that
//!   needs it (ADR-064). A repeated call with the same heaps emits nothing.
//! - Render-target and depth *formats* are not wire state: the host resolves
//!   them from the allocation registry. The producer tracks an attachment by
//!   `ResourceId`, mip level and slice only.
//!
//! A pass boundary invalidates the per-segment bookkeeping: an
//! `EndRenderPass` forgets which compute pipeline the last compute segment
//! emitted, so the next dispatch re-emits `SetComputePipeline` instead of
//! relying on an encoder that no longer exists (and, on the host, losing the
//! translated root-signature ABI for that segment).
//!
//! # Clears
//!
//! `ClearRenderTargetView` and `ClearDepthStencilView` name a descriptor's
//! resource, not a currently bound slot: D3D12 lets a title clear a target
//! before it binds one, and lets it clear a target it never draws into. The
//! producer therefore never drops a clear and never refuses one just because
//! the target is not bound yet. It keeps clears by [`ResourceId`] (allocation
//! plus generation) and lowers each one at the first point where the wire can
//! express it in recording order:
//!
//! - A clear for a target that a later `OMSetRenderTargets` binds becomes that
//!   attachment's `LoadOp::Clear`/`StoreOp::Store`, and is removed from the
//!   pending set, so binding the same target again does not clear it twice.
//!   A second clear before the bind replaces the first: the last value is the
//!   target's content when the pass opens.
//! - A clear for a target that is never bound is encoded as its own
//!   single-attachment render pass (`BeginRenderPass` with
//!   `LoadOp::Clear`/`StoreOp::Store`, no draws, `EndRenderPass`) before the
//!   next draw, dispatch, copy, barrier, present or `flush` that would
//!   otherwise be encoded first.
//! - A clear issued while a pass is already open closes that pass (its
//!   attachments are stored), encodes the clear as that standalone pass, and
//!   leaves the same attachment set recorded; the next draw reopens it with
//!   `LoadOp::Load`. Nothing is reordered and nothing is dropped, even when no
//!   draw follows. `EndRenderPass` therefore resets the recorded load actions:
//!   a pass that already ran loads its attachments when it is reopened.
//! - A recorded attachment cleared but never drawn still clears: `flush`
//!   materialises the recorded pass (`BeginRenderPass` + `EndRenderPass`) so
//!   its clear load action executes.
//! - Depth/stencil clears take the same path. The wire can express a
//!   depth-only pass (0 colour attachments + 1 depth attachment), so a depth
//!   clear with no recorded colour attachment is encoded directly. When a
//!   colour target is recorded it still anchors the clear as a
//!   loaded-and-stored attachment, keeping the historical one-colour-pass
//!   shape.
//!
//! # Failure
//!
//! Anything the producer cannot express returns
//! [`ProducerError::Unsupported`] without appending a command. There is no
//! host-D3D12 or D3DMetal call on this path (ADR-008): `list.rs` forwards a
//! refused call to [`MetalList::note_error`].
//!
//! A refusal drops that call **and nothing else**. The refused call appended no
//! command, so the commands the list did record are still submitted at
//! [`MetalList::close`]; the drop is counted under
//! [`command_drop_census`] and named once per distinct reason, and `Close`
//! still returns the first refusal's failure HRESULT because the list did not
//! execute exactly what the title recorded. A failure HRESULT is therefore not
//! a promise that nothing ran: the submitted commands are bounded by the
//! counted drops. A submission the title never executes is dropped by `Reset`
//! and logged there. Nothing is skipped silently: every lost command has a
//! counted class.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::native_metal::bindings::{
    ConstantsSlot, DescriptorEntry, RootArgument, RootArgumentError, RootArgumentKind,
    MAX_ROOT_ARGUMENTS,
};
use victory_metal::wire::{
    BufferBinding, Dispatch3d, DispatchMesh, ListIdentity, Reply, ReplyStatus, ResourceBarrier,
    WireError, MAX_BINDINGS_PER_DISPATCH, MAX_RESOURCE_LEN,
};
pub use victory_metal::wire::BarrierEntry;
use victory_metal::wire_v3::{
    BeginRenderPass, BlendFactorValue, ColorAttachment, CommandV3, CopyBuffer,
    CopyBufferToTexture, CopyTexture,
    CopyTextureRegion as WireCopyTextureRegion, CopyTextureToBuffer, DepthStencilAttachment, DescriptorKind,
    DescriptorTableEntryV3, DescriptorTableV3,
    DescriptorHeapsV3,
    DrawIndexedInstanced, DrawInstanced, ExecuteIndirectDispatch, ExecuteIndirectDispatchMesh,
    ExecuteIndirectDraw, ExecuteIndirectDrawIndexed, IndirectArguments,
    IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, Present, PrimitiveTopology,
    ResolveSubresource as WireResolveSubresource, RootBufferView, RootConstantsV3, ScissorRect,
    StencilRef, StoreOp, UserDataStage, TextureSubresource, VertexBuffer, VertexBufferSet, Viewport,
    MAX_BARRIERS_V3, MAX_COLOR_ATTACHMENTS, MAX_COMMANDS_V3, MAX_INDIRECT_COMMANDS_V3,
    MAX_ROOT_CONSTANT_BYTES_V3, MAX_VERTEX_BUFFERS, OP_BEGIN_RENDER_PASS, OP_COPY_BUFFER,
    OP_COPY_BUFFER_TO_TEXTURE,
    OP_COPY_TEXTURE, OP_COPY_TEXTURE_REGION, OP_COPY_TEXTURE_TO_BUFFER, OP_DESCRIPTOR_TABLE, OP_DISPATCH_3D, OP_DISPATCH_MESH,    OP_DRAW_INDEXED_INSTANCED, OP_EXECUTE_INDIRECT_DISPATCH, OP_EXECUTE_INDIRECT_DISPATCH_MESH,
    OP_EXECUTE_INDIRECT_DRAW,
    OP_EXECUTE_INDIRECT_DRAW_INDEXED, OP_PRESENT, OP_RESOURCE_BARRIER,
    OP_ROOT_CONSTANTS, OP_SET_BLEND_FACTOR, OP_SET_INDEX_BUFFER, OP_SET_PRIMITIVE_TOPOLOGY,
    OP_SET_ROOT_BUFFER_VIEW,
    OP_SET_SCISSOR, OP_SET_VIEWPORT, OP_SET_VERTEX_BUFFERS,
};
pub use victory_metal::wire_v3::SubmissionV3;
use victory_shader::emit::USER_DATA_SPACE;
use victory_shader::native::{NativeProgram, ResourceType, RootType};

/// One translated shader's exact packed user-data reads.
#[derive(Debug, Clone)]
pub struct StageUserData {
    pub stage: UserDataStage,
    pub dwords: u32,
    pub entries: Vec<victory_shader::emit::UserData>,
    pub title_memory: bool,
    pub tables: Vec<(u8, u32)>,
}

#[derive(Debug, Clone, Copy)]
enum UserDataRoot {
    View(u64),
    Table { handle: u64, first_entry: u16 },
}

type TranslatedTableEntries = BTreeMap<(u16, u16), Option<DescriptorTableV3>>;

/// Every stage bit of [`UserDataStage`], used by a bind recorded before any
/// pipeline declared an exact read set: it serves whichever stage reads the
/// slot later, exactly like D3D12's global root state.
const ALL_STAGES: u16 = 0x1f;

/// One descriptor-table bind, owned by the stages that read its root slot.
///
/// A title can bind a different table for the same root parameter for
/// different shader stages: the console's root state is per stage, so a
/// fragment stage's texture table must not replace the vertex stage's constant
/// table at the same slot. `mask` names the stages that declared a read of the
/// slot when this bind was recorded; a stage selects the newest bind whose
/// mask contains it, and falls back to the single-stage/global state when no
/// per-stage bind names it.
#[derive(Debug)]
struct StageTableBind {
    mask: u16,
    generation: u64,
    table: DescriptorTableV3,
}

/// The guest handle and first entry a table bind enumerated, per stage mask.
#[derive(Debug, Clone, Copy)]
struct StageRootBind {
    mask: u16,
    generation: u64,
    root: UserDataRoot,
}

/// One descriptor the active stages read beyond the bound run, with the stage
/// mask that reads it. The wire heap cell is per `(root, index)`, so the mask
/// only tells the host which stage the resolved entry belongs to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TableRequest {
    pub root: u16,
    pub index: u16,
    pub address: u64,
    pub mask: u16,
}

/// The user-data dword a translated table root carries: its run's byte offset
/// in the translated heap, `index * descriptor size` (32 bytes for views, 16
/// for samplers). The emitted shader recovers the index with `value >> 5`
/// (`>> 4` for samplers) and hands it to `createHandleFromHeap`.
///
/// The value is host-relative: the translated heap's index base is 0 and the
/// host places the same slot's run at the same index in the narrow or wide
/// table region. It is never the title's GPU
/// descriptor handle, so neither the guest heap's `gpu_base` nor a nonzero
/// console descriptor base is subtracted here.
fn translated_table_handle(slot: u8, title_memory: bool, sampler: bool, wide: bool) -> u32 {
    let title_memory = title_memory && !sampler;
    let index = if wide {
        victory_metal::wire_v3::translated_wide_heap_index(slot, title_memory)
    } else {
        victory_metal::wire_v3::translated_heap_index(slot, title_memory)
    };
    index * if sampler { 16 } else { 32 }
}

/// Byte alignment the wire's buffer entries need
/// (`victory_metal::macos::device::MTL_BUFFER_OFFSET_ALIGNMENT`). A translated
/// heap slice is a wire buffer entry, so it must start at a multiple of it.
const TRANSLATED_VIEW_ALIGN: u64 = 4;

/// The `(offset, length, residual)` a translated root-view heap slice carries.
///
/// A translated root SRV/UAV is read as `heap[index] + ROOT_VIEW_OFFSET`, so
/// the slice must begin at or before the view's first byte and reach its last:
///
/// * `offset` is the view's in-allocation offset rounded down to
///   [`TRANSLATED_VIEW_ALIGN`] (the wire's buffer-entry alignment);
/// * `length` is the view's own byte length plus the few bytes the rounding
///   left in the residual — **never** the view's end offset, which is what the
///   heap slice used to carry and which a view 5.37 GB into its allocation
///   turns into a length past [`MAX_RESOURCE_LEN`];
/// * `residual` is `view.offset - offset`, the byte offset the shader adds
///   through `ROOT_VIEW_OFFSET` (`0..TRANSLATED_VIEW_ALIGN`).
///
/// A range this cannot express (a length past the wire limit, or an offset
/// that does not fit) is an error; the caller refuses it by name.
fn translated_view_slice(view: &RootBufferView) -> Result<(u64, u64, u32), &'static str> {
    let offset = view.offset & !(TRANSLATED_VIEW_ALIGN - 1);
    let residual = view.offset - offset;
    let length = view
        .length
        .checked_add(residual)
        .ok_or("the root view's translated range overflows u64")?;
    if length == 0 {
        return Err("the root view's translated range is empty");
    }
    if length > MAX_RESOURCE_LEN {
        return Err("the root view's translated range exceeds one wire binding");
    }
    let residual = u32::try_from(residual)
        .map_err(|_| "the root view's residual offset does not fit the user-data dword")?;
    Ok((offset, length, residual))
}

/// The named, counted refusal for a root view whose translated heap slice the
/// wire cannot carry.
///
/// The producer refuses the whole submission rather than letting the canonical
/// encoder reject the frame: an encode failure is unnamed and (before the
/// sequence fix) consumed a wire sequence, so it hid the real binding defect.
fn translated_view_range_refusal(why: &'static str) -> ProducerError {
    crate::native_metal::telemetry::note_named_refusal(
        "a translated root view's heap range cannot be represented on the wire",
    );
    ProducerError::unsupported_opcode(why, OP_DESCRIPTOR_TABLE)
}

/// A contiguous packed constants block, cached until a state mutation makes
/// it stale.
#[derive(Debug)]
struct PackedConstants {
    epoch: u64,
    slot: u16,
    bytes: Vec<u8>,
}

/// One stage's packed root-constant block, in user-data dword order.
#[derive(Debug, Default)]
struct ConstantsBlock {
    /// The block's dwords, zero where no title write covers them.
    words: Vec<u32>,
    /// Title slot -> (first dword, dwords).
    entries: BTreeMap<u16, (u32, u32)>,
}

impl ConstantsBlock {
    /// Places `dwords` zeroed dwords for `slot` at `base`, growing the block
    /// as needed. An already placed slot keeps its first placement.
    fn place(&mut self, slot: u16, base: u32, dwords: u32) {
        if self.entries.contains_key(&slot) {
            return;
        }
        let Some(end) = base.checked_add(dwords) else {
            return;
        };
        let end = usize::try_from(end).unwrap_or(usize::MAX).min(MAX_CONSTANTS_DWORDS);
        let base = usize::try_from(base).unwrap_or(usize::MAX).min(end);
        if self.words.len() < end {
            self.words.resize(end, 0);
        }
        self.entries
            .insert(slot, (u32::try_from(base).unwrap_or(u32::MAX), dwords));
    }

    /// The block as little-endian bytes.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for word in &self.words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Whether the block fits one `SetRootConstants` command.
    fn fits_wire(&self) -> bool {
        self.words.len() * 4 <= MAX_ROOT_CONSTANT_BYTES_V3
    }

    /// Whether the placed slots tile `0..words.len()` with no gap.
    ///
    /// Only then is a whole-block write exactly the declared dwords: a gap is
    /// a dword no title slot claims, and writing it as zero would overwrite
    /// whatever another translated binding puts there.
    fn tiles_from_zero(&self) -> bool {
        let mut entries: Vec<&(u32, u32)> = self.entries.values().collect();
        entries.sort_by_key(|(base, _)| *base);
        let mut expect = 0u32;
        for (base, dwords) in entries {
            if *base != expect {
                return false;
            }
            let Some(end) = base.checked_add(*dwords) else {
                return false;
            };
            expect = end;
        }
        usize::try_from(expect).is_ok_and(|end| end == self.words.len())
    }
}

/// The largest packed block this producer will build.
///
/// D3D12's user-data window is far smaller (a console program's first
/// user-data dword is an 8-bit index); the bound only stops a malformed layout
/// from asking for an unbounded allocation.
const MAX_CONSTANTS_DWORDS: usize = 1 << 14;

/// Input-assembler vertex-buffer slots a D3D12 list tracks.
pub const MAX_VERTEX_SLOTS: usize = 32;

/// Sequence numbers are session-wide so two lists never collide.
static NEXT_SEQUENCE: AtomicU32 = AtomicU32::new(1);

/// The sequence value that means "not assigned to a transport frame yet".
///
/// A submission leaves [`MetalProducer::flush`] with this placeholder; only
/// the choke points before the wire ([`MetalProducer::submit`] and
/// `NativeQueue::enqueue`) assign a real sequence, exactly once.
pub const UNASSIGNED_SEQUENCE: u32 = 0;

/// A resource's stable identity on the wire.
///
/// The native bridge owns the allocation registry; until it registers a
/// guest range, the guest uses the title allocation's base address as the
/// key with generation `1`. Both are never zero, so a submission is always
/// encodable; the bridge validates the key against its registry before any
/// GPU work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceId {
    /// Allocation registry key, never zero.
    pub allocation_id: u64,
    /// Allocation generation, never zero.
    pub generation: u32,
}

impl ResourceId {
    /// Builds a checked identity.
    pub fn new(allocation_id: u64, generation: u32) -> Result<Self, ProducerError> {
        if allocation_id == 0 || generation == 0 {
            return Err(ProducerError::InvalidResource {
                operation: "resource identity",
            });
        }
        Ok(Self {
            allocation_id,
            generation,
        })
    }

    /// The provisional guest identity of an allocation at `address`.
    pub fn from_guest_address(address: u64) -> Result<Self, ProducerError> {
        Self::new(address, 1)
    }

    /// The wire identity of a guest range the share resolver resolved.
    ///
    /// This is the identity a kind 2 registration and the wire bindings use:
    /// the share allocation id, never the guest address. Callers register the
    /// range first (`native_metal::queue::register_resolved_range`), so the host
    /// validates the same pair the submission names.
    pub fn from_range(
        range: &crate::native_metal::bindings::GuestRange,
    ) -> Result<Self, ProducerError> {
        Self::new(range.allocation_id, range.generation)
    }
}

/// A checked list identity (both fields nonzero).
fn checked_identity(
    list_id: u64,
    list_generation: u32,
) -> Result<ListIdentity, ProducerError> {
    if list_id == 0 || list_generation == 0 {
        return Err(ProducerError::InvalidListIdentity);
    }
    Ok(ListIdentity {
        list_id,
        list_generation,
    })
}

// ------------------------------------------------- streamed list identities
//
// A recording longer than [`MAX_COMMANDS_V3`] becomes several submissions, and
// both exactly-once guards on the host key an executed list by
// `(list_id, list_generation)` alone, *ignoring the submission sequence*:
//
// * `victory_metal::cmdlist::ListLedger::begin` refuses an identity that is
//   already in flight or completed with **any** sequence
//   (`executed_identities.contains(&identity_key)`), and
// * `victory_metal::macos::device::DeviceState::list_was_executed` keeps the
//   same `(list_id, list_generation)` set.
//
// So a continuation cannot carry its list's recording identity: the host would
// read it as a replay of the first submission and drop the draw it carries
// (Boot #171: `list 92 generation 104 was already executed`, 49 refusals).
//
// The recording identity instead stays exactly what it always meant — one
// recording, one generation, replay-refused — and every continuation after the
// first carries a **virtual list id** derived from it:
//
// ```text
// bit 63        tag: this id names a continuation, not a recorded list
// bits 16..63   47-bit logical list id (the identity the producer recorded)
// bits 0..16    16-bit part index inside this recording (1, 2, 3, ...)
// ```
//
// The mapping is a pure function of `(logical list id, part)`, so
// * a continuation delivered twice carries the same virtual identity and the
//   same sequence, and both host guards still refuse it — exactly-once is not
//   weakened into "accept everything";
// * a re-recording of the same list generation reproduces the same virtual
//   identities, so re-executing it is refused exactly as before;
// * the logical identity stays recoverable ([`logical_list_identity`]), which
//   is what telemetry counts "one list, N submissions" with.
//
// The tag bit keeps continuation ids out of the recorded list-id space: guest
// list ids come from a monotonic counter that starts at 1
// (`list::metal_list_id`), so they only reach bit 63 after 2^63 command-list
// objects. The two bounds are therefore unreachable in a boot, and the
// producer refuses to split rather than silently wrap if one is ever hit.

/// Bit 63 of a virtual list id: this identity names a streamed continuation.
const CONTINUATION_ID_TAG: u64 = 1 << 63;

/// Bits of a virtual list id that carry the part index inside one recording.
const CONTINUATION_PART_BITS: u32 = 16;

/// Largest part index a continuation identity can carry, exclusive: 65,536
/// continuations of 1,024 commands each, 67 million commands in one recording.
const CONTINUATION_PART_LIMIT: u32 = 1 << CONTINUATION_PART_BITS;

/// Largest logical list id a continuation identity can carry, exclusive: a
/// 47-bit id, 140 trillion recorded lists.
const LOGICAL_LIST_ID_LIMIT: u64 = 1 << (u64::BITS - 1 - CONTINUATION_PART_BITS);

/// The virtual identity of part `part` of `identity`'s recording.
///
/// `part == 0` is the recording itself and keeps its recorded identity
/// unchanged, so an unsplit list is byte-for-byte what it always was.
fn continuation_identity(identity: ListIdentity, part: u32) -> Option<ListIdentity> {
    if part == 0 {
        return Some(identity);
    }
    if part >= CONTINUATION_PART_LIMIT || identity.list_id >= LOGICAL_LIST_ID_LIMIT {
        return None;
    }
    Some(ListIdentity {
        list_id: CONTINUATION_ID_TAG
            | (identity.list_id << CONTINUATION_PART_BITS)
            | u64::from(part),
        list_generation: identity.list_generation,
    })
}

/// The recorded identity a wire identity belongs to, and its part index.
///
/// A recording's own identity is part 0; a continuation's virtual id decodes
/// back to the list id and generation it was split from, so a boot can count
/// one list's submissions as one list instead of N unrelated ids.
pub fn logical_list_identity(identity: ListIdentity) -> (ListIdentity, u32) {
    if identity.list_id & CONTINUATION_ID_TAG == 0 {
        return (identity, 0);
    }
    let part = (identity.list_id & u64::from(CONTINUATION_PART_LIMIT - 1)) as u32;
    let list_id = (identity.list_id & !CONTINUATION_ID_TAG) >> CONTINUATION_PART_BITS;
    (
        ListIdentity {
            list_id,
            list_generation: identity.list_generation,
        },
        part,
    )
}

/// What `IASetPrimitiveTopology` asks the native path to do with one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopologyChange {
    /// A topology the Wire v3 stream expresses directly.
    Map(PrimitiveTopology),
    /// `D3D12_PRIMITIVE_TOPOLOGY_UNDEFINED`: leave the recorded topology alone.
    Undefined,
    /// A valid D3D12 value the Metal path cannot express (strips with
    /// adjacency, control-point patch lists, or a reserved enum gap). It is an
    /// accepted, non-fatal hint: the title keeps drawing with the topology it
    /// last set, exactly as D3D12 "no change" state would.
    Named(&'static str),
}

/// `IASetPrimitiveTopology`'s number as a [`TopologyChange`].
///
/// The full D3D12 enum is accepted: `0` is undefined (no change), `1..=5` map
/// to the five PC Wire v3 topologies, `17` is the console's rect list (ADR-065)
/// and maps to [`PrimitiveTopology::RectList`], adjacency (`10..=13`),
/// control-point patch lists (`33..=64`) and the remaining reserved gaps are
/// named state hints, never refusals. A value outside `0..=64` is the only
/// refusal.
fn primitive_topology(value: u32) -> Result<TopologyChange, ProducerError> {
    Ok(match value {
        0 => TopologyChange::Undefined,
        1 => TopologyChange::Map(PrimitiveTopology::PointList),
        2 => TopologyChange::Map(PrimitiveTopology::LineList),
        3 => TopologyChange::Map(PrimitiveTopology::LineStrip),
        4 => TopologyChange::Map(PrimitiveTopology::TriangleList),
        5 => TopologyChange::Map(PrimitiveTopology::TriangleStrip),
        // The console's rect list (AMD DI_PT_RECTLIST, `IASetPrimitiveTopology(17)`):
        // three vertices of a rectangle, the fourth implied. ADR-065.
        17 => TopologyChange::Map(PrimitiveTopology::RectList),
        10 => TopologyChange::Named("LINELIST_ADJ"),
        11 => TopologyChange::Named("LINESTRIP_ADJ"),
        12 => TopologyChange::Named("TRIANGLELIST_ADJ"),
        13 => TopologyChange::Named("TRIANGLESTRIP_ADJ"),
        33..=64 => TopologyChange::Named("a control-point patch list"),
        6..=9 | 14..=16 | 18..=32 => TopologyChange::Named("a reserved D3D12 topology value"),
        _ => {
            return Err(ProducerError::unsupported_opcode(
                "IASetPrimitiveTopology: topology value outside the D3D12 enum",
                OP_SET_PRIMITIVE_TOPOLOGY,
            ));
        }
    })
}

/// Draw-list state that D3D12 allows but Wire v3 has no command for.
///
/// These are hints or legal unbinds, not failures: counting them under their
/// own names keeps a boot's refusal budget for real errors and makes the
/// state changes visible in the log. A counter is logged at powers of two, so
/// the log stays bounded however long a title runs.
pub mod hint_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// `IASetIndexBuffer(null)`: the index buffer was unbound.
    pub const DRAW_LIST_INDEX_UNBIND: usize = 0;
    /// `SetPixelShaderDepthOrder`: a recorded depth-order hint.
    pub const DEPTH_ORDER_HINTS: usize = 1;
    /// `SetShadingRate`: a recorded shading-rate hint.
    pub const SHADING_RATE_HINTS: usize = 2;
    /// A topology D3D12 defines but Wire v3 cannot express.
    pub const TOPOLOGY_HINTS: usize = 3;
    /// `D3D12_PRIMITIVE_TOPOLOGY_UNDEFINED`: no change to the topology.
    pub const TOPOLOGY_UNDEFINED: usize = 4;

    /// The static counter names, in the order of the constants above.
    pub const NAMES: [&str; 5] = [
        "draw_list_index_unbind",
        "depth_order_hints",
        "shading_rate_hints",
        "topology_hints",
        "topology_undefined",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// Counts one hint and logs the whole census at powers of two.
    pub(crate) fn note(outcome: usize) -> u64 {
        let count = COUNTS[outcome].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            let [index_unbind, depth_order, shading_rate, topology, undefined] =
                std::array::from_fn(|i| COUNTS[i].load(Relaxed));
            tracing::info!(
                draw_list_index_unbind = index_unbind,
                depth_order_hints = depth_order,
                shading_rate_hints = shading_rate,
                topology_hints = topology,
                topology_undefined = undefined,
                "draw-list hint census"
            );
        }
        count
    }

    /// The counters, in [`NAMES`] order.
    pub fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }
}

/// `ExecuteIndirect` argument types this backend admits by *record shape*
/// rather than by D3D12 type alone (Cycle 67).
///
/// The guest issues GPU-driven dispatches under argument type 10, a value this
/// layer used to drop. Its signature's record is the same 12-byte
/// `{X, Y, Z}` thread-group record types 2 and 105 execute, not a
/// ray-dispatch record. Admission is counted here so a live boot can attribute
/// the recovered dispatches numerically; one logged line at powers of two keeps
/// it bounded and carries no payload.
pub mod indirect_argument_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// An argument type 10 dispatch admitted because its record stride is 12
    /// bytes.
    pub const TYPE10_DISPATCH: usize = 0;

    /// The static counter names, in the order of the constants above.
    pub const NAMES: [&str; 1] = ["indirect_type10_dispatch"];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// Counts one admitted dispatch and logs the census at powers of two.
    pub(crate) fn note(outcome: usize) -> u64 {
        let count = COUNTS[outcome].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            let counts = counts();
            tracing::info!(?counts, "indirect argument admission census");
        }
        count
    }

    /// The counters, in [`NAMES`] order.
    pub fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }
}

/// Root arguments the producer cannot express, counted under bounded names.
///
/// A root argument that names a space, a sampler table or a constants write the
/// translated root signature cannot address is a refusal, never a silent drop.
/// The counters are logged at powers of two, so a title that repeats one every
/// frame does not fill the log.
pub mod root_argument_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// The argument names a register space past
    /// [`bindings::MAX_ROOT_SPACE`](crate::native_metal::bindings::MAX_ROOT_SPACE).
    pub const UNKNOWN_SPACE: usize = 0;
    /// A sampler table is not in the sampler space.
    pub const SAMPLER_NON_SAMPLER_SPACE: usize = 1;
    /// A constants write reaches past the block the translated pipeline declared.
    pub const CONSTANTS_BEYOND_BLOCK: usize = 2;
    /// A root-argument plan is already at its bounded capacity.
    pub const PLAN_FULL: usize = 3;
    /// A root-argument record is otherwise malformed.
    pub const MALFORMED: usize = 4;

    /// The static counter names, in the order of the constants above.
    pub const NAMES: [&str; 5] = [
        "root_argument_unknown_space",
        "root_argument_sampler_non_sampler_space",
        "root_argument_constants_beyond_block",
        "root_argument_plan_full",
        "root_argument_malformed",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// Counts one refusal and logs the whole census at powers of two.
    pub(crate) fn note(outcome: usize) -> u64 {
        let count = COUNTS[outcome].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            let counts = counts();
            tracing::warn!(?counts, "root-argument refusal census");
        }
        count
    }

    /// The counters, in [`NAMES`] order.
    pub fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }
}

/// Guest-side counts for the title's 32-bit root-constant writes.
///
/// The host publishes `root_constants_writes`/`root_constants_applied`/
/// `root_constants_dropped_undeclared`. These are the guest's own halves of the
/// same invariant, so a boot can tell a write the guest never sent from one the
/// host refused. A write is *applied* when the bound stage declared its title
/// slot (so the packed block carries it) and *dropped undeclared* when the
/// stage declared a constants layout that has no such slot: the latter is
/// counted and named, never placed at a guessed dword.
pub mod root_constants_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Writes the bound stage's declaration accepts into the packed block.
    pub const APPLIED: usize = 0;
    /// Writes the bound stage's declaration has no slot for.
    pub const DROPPED_UNDECLARED: usize = 1;
    /// Dropped writes the **emitted artifact** did declare a block for but whose
    /// title slot it names no dword range for. A diagnostic subset of
    /// [`DROPPED_UNDECLARED`], so the named drop says which of the two reasons
    /// applied instead of conflating "no block" with "block, no slot".
    pub const DROPPED_WITH_BLOCK: usize = 2;

    /// The static counter names, in the order of the constants above.
    pub const NAMES: [&str; 3] = [
        "root_constants_applied",
        "root_constants_dropped_undeclared",
        "root_constants_dropped_with_declared_block",
    ];

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// Counts one decision and logs the census at powers of two.
    pub(crate) fn note(outcome: usize) -> u64 {
        let count = COUNTS[outcome].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            tracing::warn!(?count, counts = ?counts(), "root-constant write census");
        }
        count
    }

    /// The counters, in [`NAMES`] order.
    pub fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }

    /// Every write the guest classified: `applied + dropped_undeclared`.
    ///
    /// This is the guest's `root_constants_writes`, the same invariant the host
    /// publishes. [`DROPPED_WITH_BLOCK`] is a subset of the dropped count and is
    /// deliberately not added again.
    pub fn writes() -> u64 {
        let counts = counts();
        counts[APPLIED] + counts[DROPPED_UNDECLARED]
    }
}

/// The first finite 32-bit float values of the most recent accepted
/// root-constant write (at most [`CENSUS_WORDS`]).
///
/// It answers "what shape does this title send" without a dump: only finite
/// `f32`s, only the first few, and only the latest write, so a title that
/// writes thousands of blocks cannot grow it.
pub const CENSUS_WORDS: usize = 8;

static LAST_CONSTANT_WORDS: std::sync::Mutex<(usize, [u32; CENSUS_WORDS])> =
    std::sync::Mutex::new((0, [0; CENSUS_WORDS]));

/// Records the leading finite floats of one accepted write.
pub(crate) fn note_constant_words(values: &[u32]) {
    let mut words = [0u32; CENSUS_WORDS];
    let mut spoken = 0;
    for &word in values {
        if spoken == CENSUS_WORDS {
            break;
        }
        if f32::from_bits(word).is_finite() {
            words[spoken] = word;
            spoken += 1;
        }
    }
    *LAST_CONSTANT_WORDS
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = (spoken, words);
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let writes = WRITES.fetch_add(1, Relaxed) + 1;
    if writes.is_power_of_two() {
        tracing::info!(
            writes,
            words = ?last_constant_words(),
            "title root-constant words (leading finite)"
        );
    }
}

/// The leading finite floats of the latest accepted write, as numbers.
pub fn last_constant_words() -> Vec<f32> {
    let (spoken, words) = *LAST_CONSTANT_WORDS
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    words[..spoken.min(CENSUS_WORDS)]
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect()
}

//
// Cycle 27 wave 27B. One root buffer view is bound on every probed indexed
// draw and the host measured no non-zero byte in it. Two readings are possible
// and they lead to opposite fixes: the view is a live input the guest never
// filled (a pack or upload fault), or the program never reads it (and its zero
// content is irrelevant). Only the guest can settle that question without a
// guess, because the console program's own reflection — its root layout and its
// used-resource list — is here, not on the host.
//
// The host mirrors these fixed words in
// `victory_metal::macos::root_arguments` (`RootViewState`), which owns the
// content probe and the fourth word (`unreadable`: the host could not read the
// bound bytes at all). Both sides publish the same strings, and the host
// module's tests pin them.

/// The fixed state words of one bound root view.
///
/// The host's `victory_metal::macos::root_arguments::RootViewState` publishes
/// the same four strings; this crate cannot import that module while it is
/// `pub(crate)`, so the words are restated here and a test pins them.
pub mod root_view_state {
    /// The reflection declares the root parameter and the program reads it.
    pub const DECLARED_AND_READ: &str = "declared-and-read";
    /// The reflection declares the root parameter and never reads it.
    pub const DECLARED_NOT_READ: &str = "declared-not-read";
    /// A view is bound where the reflection declares no root view.
    pub const BOUND_NOT_DECLARED: &str = "bound-not-declared";
    /// Neither reading can be proven.
    pub const UNREADABLE: &str = "unreadable";

    /// The words in counter order.
    pub const NAMES: [&str; 4] = [
        DECLARED_AND_READ,
        DECLARED_NOT_READ,
        BOUND_NOT_DECLARED,
        UNREADABLE,
    ];
}

/// The most declared root views one stage's reflection may contribute.
pub const MAX_DECLARED_ROOT_VIEWS: usize = 16;

/// The most bound root views one list records for its report.
pub const MAX_ROOT_VIEW_OBSERVATIONS: usize = 8;

/// The view kind a root parameter carries in the console program's reflection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootViewKind {
    /// A constant buffer read through the root parameter.
    ConstantBufferView,
    /// A shader resource read through the root parameter.
    ShaderResourceView,
    /// An unordered access written through the root parameter.
    UnorderedAccessView,
}

impl RootViewKind {
    /// The fixed word.
    pub fn word(self) -> &'static str {
        match self {
            RootViewKind::ConstantBufferView => "cbv",
            RootViewKind::ShaderResourceView => "srv",
            RootViewKind::UnorderedAccessView => "uav",
        }
    }

    /// The kind a console program's used-resource entry names.
    pub fn from_resource_type(kind: ResourceType) -> Option<Self> {
        match kind {
            ResourceType::Cbv => Some(RootViewKind::ConstantBufferView),
            ResourceType::Srv => Some(RootViewKind::ShaderResourceView),
            ResourceType::Uav => Some(RootViewKind::UnorderedAccessView),
            ResourceType::Sampler | ResourceType::Other(_) => None,
        }
    }
}

/// Which command list domain declared or bound a root view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootViewDomain {
    /// The graphics root signature.
    Graphics,
    /// The compute root signature.
    Compute,
}

impl RootViewDomain {
    /// The fixed word.
    pub fn word(self) -> &'static str {
        match self {
            RootViewDomain::Graphics => "graphics",
            RootViewDomain::Compute => "compute",
        }
    }
}

/// Stage bit names for [`RootViewDeclaration::stages`] and
/// [`RootViewBinding::stages`].
///
/// A bitmask stays numeric and bounded while still naming every stage that
/// declares the parameter: a merged graphics pipeline can declare one view in
/// two stages.
pub mod root_view_stage {
    /// Vertex-stage family (`Ls`/`Hs`/`Es`/`Gs`/`Vs`).
    pub const VERTEX: u8 = 1 << 0;
    /// Pixel stage.
    pub const PIXEL: u8 = 1 << 1;
    /// Compute and amplification programs.
    pub const COMPUTE: u8 = 1 << 2;
    /// Mesh program.
    pub const MESH: u8 = 1 << 3;

    /// The bit a console program's hardware stage sets.
    pub fn bit(stage: victory_shader::native::HwStage) -> u8 {
        use victory_shader::native::HwStage;
        match stage {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Vs => VERTEX,
            HwStage::Ps => PIXEL,
            HwStage::Cs | HwStage::As => COMPUTE,
            HwStage::Ms => MESH,
        }
    }

    /// The fixed stage words of a mask, `+`-joined in bit order.
    pub fn words(mask: u8) -> String {
        let mut words: Vec<&'static str> = Vec::new();
        if mask & VERTEX != 0 {
            words.push("vertex");
        }
        if mask & PIXEL != 0 {
            words.push("pixel");
        }
        if mask & COMPUTE != 0 {
            words.push("compute");
        }
        if mask & MESH != 0 {
            words.push("mesh");
        }
        if words.is_empty() {
            "none".to_string()
        } else {
            words.join("+")
        }
    }
}

/// One root buffer view the console program's reflection declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootViewDeclaration {
    /// Root parameter index the title sets (the wire slot).
    pub slot: u16,
    /// Translated register space the view's address is bound in.
    pub space: u16,
    /// The console shader register (`b`/`t`/`u` number).
    pub register: u32,
    /// The view kind, when the reflection states one.
    pub kind: Option<RootViewKind>,
    /// Which stages declare the parameter ([`root_view_stage`] bits).
    pub stages: u8,
    /// Whether the program reads the parameter.
    pub read: bool,
}

/// Every root buffer view a set of console programs declares, and whether it is
/// read.
///
/// A `RootType::Descriptor` root parameter *is* a 64-bit buffer address, so it
/// can only be a root CBV, SRV or UAV. The program's used-resource list says
/// which kind it is and whether the program reads it: a declared descriptor
/// with no used entry is `declared-not-read`, which is the reflection's own
/// answer and not a guess. Entries merge by root parameter — a read in any stage
/// marks it read, because the question is per draw, not per stage — and at most
/// [`MAX_DECLARED_ROOT_VIEWS`] are returned.
pub fn declared_root_views(programs: &[NativeProgram]) -> Vec<RootViewDeclaration> {
    let mut out: Vec<RootViewDeclaration> = Vec::new();
    let push = |out: &mut Vec<RootViewDeclaration>, entry: RootViewDeclaration| {
        if let Some(known) = out.iter_mut().find(|known| known.slot == entry.slot) {
            known.read |= entry.read;
            known.stages |= entry.stages;
            if known.kind.is_none() {
                known.kind = entry.kind;
            }
            return;
        }
        if out.len() < MAX_DECLARED_ROOT_VIEWS {
            out.push(entry);
        }
    };
    let space = victory_shader::emit::ROOT_CBV_SPACE as u16;
    for program in programs {
        for parameter in &program.layout {
            if parameter.root != RootType::Descriptor {
                continue;
            }
            let used = program
                .used
                .iter()
                .find(|used| used.slot == parameter.slot && used.root == RootType::Descriptor);
            push(
                &mut out,
                RootViewDeclaration {
                    slot: u16::from(parameter.slot),
                    space,
                    register: parameter.base_register,
                    kind: used.and_then(|used| RootViewKind::from_resource_type(used.kind)),
                    stages: root_view_stage::bit(program.stage),
                    read: used.is_some(),
                },
            );
        }
        for used in &program.used {
            if used.root != RootType::Descriptor {
                continue;
            }
            push(
                &mut out,
                RootViewDeclaration {
                    slot: u16::from(used.slot),
                    space,
                    register: used.lower_bound,
                    kind: RootViewKind::from_resource_type(used.kind),
                    stages: root_view_stage::bit(program.stage),
                    read: true,
                },
            );
        }
    }
    out.sort_by_key(|entry| entry.slot);
    out
}

/// One bound root view as this list reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootViewBinding {
    /// Wire root parameter the title's command named.
    pub wire_slot: u16,
    /// Register space of the declaration.
    pub space: u16,
    /// Console shader register of the declaration, when one declared it.
    pub register: Option<u32>,
    /// The view kind, when the reflection states one.
    pub kind: Option<RootViewKind>,
    /// Which stages declare the parameter ([`root_view_stage`] bits); zero when
    /// the reflected contract does not declare the bound parameter.
    pub stages: u8,
    /// Which root signature bound it.
    pub domain: RootViewDomain,
    /// Byte offset of the view inside its allocation.
    pub offset: u64,
    /// Length of the resolved range in bytes.
    pub length: u64,
    /// The decided state word.
    pub state: &'static str,
}

impl RootViewBinding {
    /// The row as a JSON object with numeric fields only.
    pub fn json(&self) -> String {
        format!(
            "{{\"wire_slot\":{},\"kind\":\"{}\",\"space\":{},\"register\":{},\
             \"stages\":\"{}\",\"stage_mask\":{},\"domain\":\"{}\",\
             \"offset\":{},\"length\":{},\"state\":\"{}\"}}",
            self.wire_slot,
            self.kind.map_or("unknown", RootViewKind::word),
            self.space,
            self.register
                .map_or("null".to_string(), |register| register.to_string()),
            root_view_stage::words(self.stages),
            self.stages,
            self.domain.word(),
            self.offset,
            self.length,
            self.state
        )
    }
}

/// Root views bound by one list, counted by their fixed state word.
///
/// Each bound view is classified once from the reflection, counted, and logged
/// at powers of two, so a title that rebinds the same view every draw cannot
/// fill the log.
pub mod root_view_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::root_view_state;

    /// The counter names, in [`root_view_state::NAMES`] order.
    pub const NAMES: [&str; 4] = root_view_state::NAMES;

    static COUNTS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    /// The counter slot of one state word, if it is one of the four.
    fn slot(state: &str) -> Option<usize> {
        NAMES.iter().position(|word| *word == state)
    }

    /// Counts one bound root view and logs the whole census at powers of two.
    pub(crate) fn note(state: &'static str) -> u64 {
        let Some(slot) = slot(state) else {
            return 0;
        };
        let count = COUNTS[slot].fetch_add(1, Relaxed) + 1;
        if count.is_power_of_two() {
            let counts = counts();
            tracing::info!(
                declared_and_read = counts[0],
                declared_not_read = counts[1],
                bound_not_declared = counts[2],
                unreadable = counts[3],
                "root view state census"
            );
        }
        count
    }

    /// The counters, in [`NAMES`] order.
    pub fn counts() -> [u64; NAMES.len()] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }
}

/// Commands the producer dropped, counted under bounded reason classes.
///
/// A call the producer refuses appends no command, so it is dropped on its
/// own: the rest of the list still submits (see [`MetalList::close`]). The
/// census keeps the session total and a small histogram by reason class, and
/// logs both at powers of two so a title that repeats one refusal every frame
/// does not fill the log. A dropped command is never a refused binding:
/// [`root_argument_census`] and the named-refusal counters keep naming the
/// binding refusals, and this census counts only the work that was lost.
pub mod command_drop_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::ProducerError;

    /// A call the producer cannot express ([`ProducerError::Unsupported`]).
    pub const UNSUPPORTED: usize = 0;
    /// A binding whose allocation the host has not registered.
    pub const UNREGISTERED: usize = 1;
    /// A binding whose guest range the resolver could not pin.
    pub const UNRESOLVED: usize = 2;
    /// A draw or dispatch with no pipeline of its stage.
    pub const MISSING_PIPELINE: usize = 3;
    /// A draw with no render targets bound.
    pub const NO_RENDER_TARGETS: usize = 4;
    /// A zero or malformed resource identity.
    pub const INVALID_RESOURCE: usize = 5;
    /// A bounded capacity (commands, attachments, barriers).
    pub const CAPACITY: usize = 6;
    /// Anything else: a wrapped sequence, a bad reply, a sink refusal.
    pub const OTHER: usize = 7;

    /// The static class names, in the order of the constants above.
    pub const NAMES: [&str; 8] = [
        "unsupported",
        "unregistered",
        "unresolved",
        "missing_pipeline",
        "no_render_targets",
        "invalid_resource",
        "capacity",
        "other",
    ];

    /// The number of reason classes.
    pub const KINDS: usize = NAMES.len();

    static COUNTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
    static TOTAL: AtomicU64 = AtomicU64::new(0);

    /// The reason class `error` is counted under.
    pub const fn class(error: &ProducerError) -> usize {
        match error {
            ProducerError::Unsupported { .. } => UNSUPPORTED,
            ProducerError::Unregistered { .. } => UNREGISTERED,
            ProducerError::Unresolved { .. } => UNRESOLVED,
            ProducerError::MissingPipeline { .. } => MISSING_PIPELINE,
            // A compute command whose PSO never became a host pipeline is a
            // *named* refusal, not the generic missing-pipeline class.
            ProducerError::ComputePipelineUnavailable { .. } => UNSUPPORTED,
            ProducerError::NoRenderTargets { .. } => NO_RENDER_TARGETS,
            ProducerError::InvalidResource { .. } | ProducerError::InvalidListIdentity => {
                INVALID_RESOURCE
            }
            ProducerError::TooManyColorAttachments(_)
            | ProducerError::TooManyBarriers(_)
            | ProducerError::TooManyCommands(_) => CAPACITY,
            ProducerError::ListIdentitySpaceExhausted
            | ProducerError::SequenceExhausted
            | ProducerError::ReplySequenceMismatch { .. }
            | ProducerError::SinkRejected { .. } => OTHER,
        }
    }

    /// Counts `dropped` commands lost for `error`'s reason class.
    ///
    /// Returns the class total after the increment. The whole census is logged
    /// when the session total reaches a power of two.
    pub(crate) fn note(error: &ProducerError, dropped: u64) -> u64 {
        let class = class(error);
        let class_total = COUNTS[class].fetch_add(dropped, Relaxed) + dropped;
        let total = TOTAL.fetch_add(dropped, Relaxed) + dropped;
        if total.is_power_of_two() {
            tracing::warn!(
                commands_dropped = total,
                reason_classes = ?NAMES,
                counts = ?counts(),
                "native command drop census"
            );
        }
        class_total
    }

    /// The counters, in [`NAMES`] order.
    pub fn counts() -> [u64; KINDS] {
        std::array::from_fn(|i| COUNTS[i].load(Relaxed))
    }

    /// Every command dropped in this session.
    pub fn total() -> u64 {
        TOTAL.load(Relaxed)
    }
}

/// The fixed census word a refused `Dispatch` is counted under.
///
/// `named` is the reason the validation itself set; it is only overridden for a
/// class the validation cannot see (a submission-budget refusal, which surfaces
/// from a later `push`).
fn compute_dispatch_refusal(error: &ProducerError, named: &'static str) -> &'static str {
    match error {
        ProducerError::TooManyCommands(_) | ProducerError::TooManyBarriers(_) => {
            crate::native_metal::telemetry::dispatch_refusals::CAPACITY
        }
        ProducerError::MissingPipeline { .. }
        | ProducerError::ComputePipelineUnavailable { .. }
        | ProducerError::Unsupported { .. }
        | ProducerError::InvalidResource { .. } => named,
        _ => crate::native_metal::telemetry::dispatch_refusals::WIRE,
    }
}

/// A DXGI index format number as a version 3 element width.
pub(crate) fn index_format(format: u32) -> Result<IndexFormat, ProducerError> {
    match format {
        57 => Ok(IndexFormat::Uint16),
        42 => Ok(IndexFormat::Uint32),
        _ => Err(ProducerError::unsupported_opcode(
            "IASetIndexBuffer: only R16_UINT and R32_UINT are expressed",
            OP_SET_INDEX_BUFFER,
        )),
    }
}

/// A render target requested by `OMSetRenderTargets`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderTarget {
    /// Effective RTV DXGI format, or zero for storage format.
    pub view_format: u32,
    /// Texture identity.
    pub resource: ResourceId,
    /// Mip level the view renders into.
    pub mip_level: u16,
    /// Array slice the view renders into.
    pub slice: u16,
    /// Load action at pass start.
    pub load: LoadOp,
    /// Store action at pass end.
    pub store: StoreOp,
    /// Clear color, used when `load == LoadOp::Clear`.
    pub clear_color: [f64; 4],
}

impl RenderTarget {
    /// A target that preserves and stores its contents.
    pub fn new(resource: ResourceId) -> Self {
        Self {
            view_format: 0,
            resource,
            mip_level: 0,
            slice: 0,
            load: LoadOp::Load,
            store: StoreOp::Store,
            clear_color: [0.0; 4],
        }
    }

    /// A target cleared to `clear_color` when the pass opens.
    pub fn cleared(resource: ResourceId, clear_color: [f64; 4]) -> Self {
        Self {
            load: LoadOp::Clear,
            clear_color,
            ..Self::new(resource)
        }
    }

    fn attachment(&self) -> ColorAttachment {
        ColorAttachment {
            view_format: self.view_format,
            allocation_id: self.resource.allocation_id,
            generation: self.resource.generation,
            mip_level: self.mip_level,
            slice: self.slice,
            load: self.load,
            store: self.store,
            clear_color: self.clear_color,
        }
    }
}

/// A depth/stencil target requested by `OMSetRenderTargets`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthTarget {
    /// Texture identity.
    pub resource: ResourceId,
    /// Mip level the view renders into.
    pub mip_level: u16,
    /// Array slice the view renders into.
    pub slice: u16,
    /// Depth load action.
    pub depth_load: LoadOp,
    /// Depth store action.
    pub depth_store: StoreOp,
    /// Depth clear value.
    pub clear_depth: f32,
    /// Stencil load action.
    pub stencil_load: LoadOp,
    /// Stencil store action.
    pub stencil_store: StoreOp,
    /// Stencil clear value.
    pub clear_stencil: u32,
}

impl DepthTarget {
    /// A depth target that preserves and stores its contents.
    pub fn new(resource: ResourceId) -> Self {
        Self {
            resource,
            mip_level: 0,
            slice: 0,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::Store,
            clear_depth: 1.0,
            stencil_load: LoadOp::Load,
            stencil_store: StoreOp::Store,
            clear_stencil: 0,
        }
    }

    fn attachment(&self) -> DepthStencilAttachment {
        DepthStencilAttachment {
            allocation_id: self.resource.allocation_id,
            generation: self.resource.generation,
            mip_level: self.mip_level,
            slice: self.slice,
            depth_load: self.depth_load,
            depth_store: self.depth_store,
            clear_depth: self.clear_depth,
            stencil_load: self.stencil_load,
            stencil_store: self.stencil_store,
            clear_stencil: self.clear_stencil,
        }
    }
}

/// One `IASetVertexBuffer` view as the title passed it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexBufferView {
    /// Guest address of the first element.
    pub address: u64,
    /// Byte length visible to the shader.
    pub size: u32,
    /// Byte stride between elements.
    pub stride: u32,
}

/// Why the producer or its sink refused a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProducerError {
    /// A resource identity or guest address was zero.
    InvalidResource {
        /// Operation that named it.
        operation: &'static str,
    },
    /// The list identity must be `(nonzero, nonzero)`.
    InvalidListIdentity,
    /// The producer cannot express the D3D12 operation.
    Unsupported {
        /// D3D12 operation, for the log and the report.
        operation: &'static str,
        /// Wire opcode that would be needed, when one exists.
        opcode: Option<u16>,
    },
    /// A binding named an allocation the host has not registered.
    ///
    /// The operation is supported; the guest backing is not visible to the
    /// host, so the submission the host would receive could only be refused.
    /// The title sees `E_FAIL`, not `E_NOTIMPL`.
    Unregistered {
        /// Operation whose binding named it.
        operation: &'static str,
    },
    /// A binding's guest range could not be resolved to a share allocation.
    ///
    /// The operation is supported; the guest address names no range the
    /// resolver can pin, so the submission the host would receive could only
    /// be refused. The title sees `E_FAIL`, not `E_NOTIMPL`.
    Unresolved {
        /// Operation whose binding could not be resolved.
        operation: &'static str,
    },
    /// A draw or dispatch ran without a pipeline of that stage.
    MissingPipeline {
        /// Stage the command needs (`graphics`, `compute`, `mesh`).
        stage: &'static str,
    },
    /// A compute command had no pipeline because the last compute PSO bind
    /// could not be registered, or no compute PSO was ever bound on this list
    /// generation.
    ///
    /// The operation names the exact mechanism (the translation/host refusal
    /// class, or the list-generation fact), so the command-drop census never
    /// collapses this into the generic [`MissingPipeline`] class. It is a named
    /// failure (`E_FAIL`), not an unsupported operation: the title did ask for
    /// work the backend supports, but the PSO it named never became a host
    /// pipeline.
    ComputePipelineUnavailable {
        /// Operation and the exact reason no pipeline is bound.
        operation: &'static str,
    },
    /// A draw was recorded with no render targets bound.
    NoRenderTargets {
        /// Operation that needed them.
        operation: &'static str,
    },
    /// More color attachments than one pass can carry.
    TooManyColorAttachments(usize),
    /// More barriers than one command can carry.
    TooManyBarriers(usize),
    /// The submission command budget is full.
    TooManyCommands(usize),
    /// A streamed list ran out of the identity space a continuation needs
    /// (2^16 parts, or a 47-bit logical list id). Unreachable in a boot: the
    /// split is refused by name instead of ever wrapping onto a used identity.
    ListIdentitySpaceExhausted,
    /// The session sequence counter wrapped.
    SequenceExhausted,
    /// The sink answered a different sequence.
    ReplySequenceMismatch {
        /// Sequence the producer sent.
        expected: u32,
        /// Sequence the sink answered.
        actual: u32,
    },
    /// The sink completed the submission with a failure status.
    SinkRejected {
        /// Sequence the producer sent.
        sequence: u32,
        /// Status the sink reported.
        status: ReplyStatus,
    },
}

impl ProducerError {
    /// An unsupported operation that needs no specific wire opcode.
    pub fn unsupported(operation: &'static str) -> Self {
        Self::Unsupported {
            operation,
            opcode: None,
        }
    }

    /// A binding whose allocation the host has not registered: `E_FAIL`,
    /// because the operation is supported and the backing is what is missing.
    pub fn unregistered(operation: &'static str) -> Self {
        Self::Unregistered { operation }
    }

    /// A binding whose guest range the resolver could not map: `E_FAIL`,
    /// because the operation is supported and the backing is what is missing.
    pub fn unresolved(operation: &'static str) -> Self {
        Self::Unresolved { operation }
    }

    /// An unsupported operation that would need `opcode`.
    pub fn unsupported_opcode(operation: &'static str, opcode: u16) -> Self {
        Self::Unsupported {
            operation,
            opcode: Some(opcode),
        }
    }

    /// The wire opcode a refused call needed, when there is one.
    ///
    /// The queue records this in the unsupported-call histogram at the moment
    /// of refusal, so a list that fails `Close` still names its opcode.
    pub const fn opcode(&self) -> Option<u16> {
        match self {
            Self::Unsupported { opcode, .. } => *opcode,
            _ => None,
        }
    }

    /// The D3D12 operation a refusal names, when it names one.
    ///
    /// The named-refusal telemetry uses it so calls without a wire opcode are
    /// still countable by name instead of collapsing into one bucket.
    pub const fn operation(&self) -> Option<&'static str> {
        match self {
            Self::InvalidResource { operation }
            | Self::Unsupported { operation, .. }
            | Self::Unregistered { operation }
            | Self::Unresolved { operation }
            | Self::ComputePipelineUnavailable { operation }
            | Self::NoRenderTargets { operation } => Some(operation),
            _ => None,
        }
    }

    /// The static submission-refusal reason this variant is counted under.
    ///
    /// The names come from the fixed
    /// [`telemetry::SUBMIT_REFUSAL_NAMES`](crate::native_metal::telemetry::SUBMIT_REFUSAL_NAMES)
    /// table, so a refused submission is never counted without one: a
    /// `ReplySequenceMismatch` is the sequence-mismatch reason and a
    /// `SinkRejected` reply is the host-refused one, everything else keeps its
    /// own `producer_*` name.
    pub const fn submit_refusal_name(&self) -> &'static str {
        use crate::native_metal::telemetry::submit_refusals as names;
        match self {
            Self::InvalidResource { .. } => names::PRODUCER_INVALID_RESOURCE,
            Self::InvalidListIdentity => names::PRODUCER_INVALID_LIST_IDENTITY,
            Self::Unsupported { .. } => names::PRODUCER_UNSUPPORTED,
            Self::Unregistered { .. } => names::PRODUCER_UNREGISTERED,
            Self::Unresolved { .. } => names::PRODUCER_UNRESOLVED,
            Self::MissingPipeline { .. } => names::PRODUCER_MISSING_PIPELINE,
            Self::ComputePipelineUnavailable { .. } => names::PRODUCER_MISSING_PIPELINE,
            Self::NoRenderTargets { .. } => names::PRODUCER_NO_RENDER_TARGETS,
            Self::TooManyColorAttachments(_) => names::PRODUCER_TOO_MANY_COLOR_ATTACHMENTS,
            Self::TooManyBarriers(_) => names::PRODUCER_TOO_MANY_BARRIERS,
            Self::TooManyCommands(_) => names::PRODUCER_TOO_MANY_COMMANDS,
            Self::ListIdentitySpaceExhausted => names::PRODUCER_LIST_IDENTITY_EXHAUSTED,
            Self::SequenceExhausted => names::PRODUCER_SEQUENCE_EXHAUSTED,
            Self::ReplySequenceMismatch { .. } => names::SEQUENCE_MISMATCH,
            Self::SinkRejected { .. } => names::HOST_REFUSED,
        }
    }

    /// The D3D12 HRESULT the guest entry point returns to the title.
    ///
    /// Unsupported operations are `E_NOTIMPL` (`0x8000_4001`), everything
    /// else `E_FAIL` (`0x8000_4005`); the title never falls back to
    /// D3D12/D3DMetal.
    pub const fn hresult(&self) -> i32 {
        match self {
            Self::Unsupported { .. } => 0x8000_4001_u32 as i32,
            _ => 0x8000_4005_u32 as i32,
        }
    }
}

impl fmt::Display for ProducerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidResource { operation } => {
                write!(f, "{operation}: resource identity is zero")
            }
            Self::InvalidListIdentity => write!(f, "list identity must be nonzero"),
            Self::Unsupported { operation, opcode } => match opcode {
                Some(opcode) => write!(f, "{operation} is not expressible (opcode {opcode})"),
                None => write!(f, "{operation} is not expressible"),
            },
            Self::Unregistered { operation } => write!(
                f,
                "{operation}: the binding's allocation is not registered with the host"
            ),
            Self::Unresolved { operation } => write!(
                f,
                "{operation}: the binding could not be resolved to a guest allocation"
            ),
            Self::MissingPipeline { stage } => write!(f, "a {stage} command has no pipeline"),
            Self::ComputePipelineUnavailable { operation } => write!(f, "{operation}"),
            Self::NoRenderTargets { operation } => {
                write!(f, "{operation} has no render targets bound")
            }
            Self::TooManyColorAttachments(count) => {
                write!(
                    f,
                    "{count} color attachments exceed {MAX_COLOR_ATTACHMENTS}"
                )
            }
            Self::TooManyBarriers(count) => {
                write!(f, "{count} barriers exceed {MAX_BARRIERS_V3}")
            }
            Self::TooManyCommands(count) => {
                write!(f, "{count} commands exceed {MAX_COMMANDS_V3}")
            }
            Self::ListIdentitySpaceExhausted => {
                write!(f, "the streamed list ran out of continuation identities")
            }
            Self::SequenceExhausted => write!(f, "the submission sequence wrapped"),
            Self::ReplySequenceMismatch { expected, actual } => {
                write!(f, "reply sequence {actual} for submission {expected}")
            }
            Self::SinkRejected { sequence, status } => {
                write!(f, "submission {sequence} failed: {status:?}")
            }
        }
    }
}

impl std::error::Error for ProducerError {}

/// Where a finished submission goes.
///
/// The real IPC sink is `WIRE-V3-HOST-BRIDGE`'s task; this crate keeps no
/// socket code, so the trait is the only seam.
pub trait WireV3Sink {
    /// Carries one submission to its execution host.
    fn submit(&mut self, submission: &SubmissionV3) -> Result<Reply, ProducerError>;

    /// Carries a submission together with the versioned root-argument plan.
    ///
    /// The default keeps a sink that predates the plan working unchanged: it
    /// forwards the submission and ignores the plan, exactly as an older host
    /// keeps decoding the version 3 frame it already knows. A transport that
    /// does carry the plan encodes it with
    /// [`bindings::encode_root_arguments`](crate::native_metal::bindings::encode_root_arguments).
    fn submit_with_root_arguments(
        &mut self,
        submission: &SubmissionV3,
        _root_arguments: &[RootArgument],
    ) -> Result<Reply, ProducerError> {
        self.submit(submission)
    }
}

/// Sink that keeps every submission, for tests and diagnostics.
#[derive(Debug, Default)]
pub struct RecordingSink {
    submissions: Vec<SubmissionV3>,
    root_arguments: Vec<Vec<RootArgument>>,
    status: Option<ReplyStatus>,
}

impl RecordingSink {
    /// A sink that answers `Ok`.
    pub fn new() -> Self {
        Self::default()
    }

    /// A sink that answers `status` to the next submission.
    pub fn with_status(status: ReplyStatus) -> Self {
        Self {
            submissions: Vec::new(),
            root_arguments: Vec::new(),
            status: Some(status),
        }
    }

    /// The submissions received so far.
    pub fn submissions(&self) -> &[SubmissionV3] {
        &self.submissions
    }

    /// The root-argument plan that arrived with submission `index`, if the
    /// sink was handed one.
    pub fn root_arguments(&self, index: usize) -> Option<&[RootArgument]> {
        self.root_arguments.get(index).map(Vec::as_slice)
    }

    /// Takes the submissions received so far.
    pub fn take(&mut self) -> Vec<SubmissionV3> {
        std::mem::take(&mut self.submissions)
    }
}

impl WireV3Sink for RecordingSink {
    fn submit(&mut self, submission: &SubmissionV3) -> Result<Reply, ProducerError> {
        self.submissions.push(submission.clone());
        self.root_arguments.push(Vec::new());
        Ok(Reply {
            sequence: submission.sequence,
            status: self.status.take().unwrap_or(ReplyStatus::Ok),
        })
    }

    fn submit_with_root_arguments(
        &mut self,
        submission: &SubmissionV3,
        root_arguments: &[RootArgument],
    ) -> Result<Reply, ProducerError> {
        self.submissions.push(submission.clone());
        self.root_arguments.push(root_arguments.to_vec());
        Ok(Reply {
            sequence: submission.sequence,
            status: self.status.take().unwrap_or(ReplyStatus::Ok),
        })
    }
}

/// Viewport/scissor state of the pass being recorded.
#[derive(Debug, Clone, Default)]
struct PassState {
    colors: Vec<ColorAttachment>,
    depth_stencil: Option<DepthStencilAttachment>,
}

/// A clear recorded before a pass can carry it.
///
/// Keyed by resource and subresource in recording order: a later clear of the
/// same subresource replaces the earlier one. Independent clears are retained,
/// so their relative order does not change the result.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PendingClear {
    Color {
        resource: ResourceId,
        subresource: (u16, u16),
        view_format: u32,
        clear_color: [f64; 4],
    },
    Depth {
        resource: ResourceId,
        subresource: (u16, u16),
        clear_depth: Option<f32>,
        clear_stencil: Option<u32>,
    },
}

/// Graphics state kept across draws, emitted in a fixed order.
///
/// This block is **graphics-only**. It is never read by
/// `begin_compute_dispatch` and never emitted unless a render
/// pass is open, so no field here can reach a compute dispatch preamble.
#[derive(Debug, Default)]
struct GraphicsState {
    viewport: Option<Viewport>,
    scissor: Option<ScissorRect>,
    topology: Option<PrimitiveTopology>,
    pipeline: Option<u64>,
    vertex_buffers: [Option<VertexBuffer>; MAX_VERTEX_SLOTS],
    index: Option<IndexBufferBinding>,
    /// Last `OMSetBlendFactor` value, emitted inside the pass at the next draw.
    blend_factor: Option<[f32; 4]>,
    /// Last `OMSetStencilRef` value, emitted inside the pass at the next draw.
    stencil_ref: Option<u32>,
    constants: BTreeMap<u16, Vec<u8>>,
    stage_user_data: Option<Arc<[StageUserData]>>,
    user_data_roots: BTreeMap<u16, UserDataRoot>,
    translated_table_entries: TranslatedTableEntries,
    /// Where each title root-constant parameter's words live in the stage's
    /// single `USER_DATA_SPACE` block (see [`ConstantsSlot`]).
    constants_layout: BTreeMap<u16, ConstantsSlot>,
    /// Whether a bound pipeline stated this stage's root-constant layout.
    ///
    /// A stated layout (even an empty one) is authoritative: a title slot it
    /// does not name is a named drop, never a fabricated dword. Without a
    /// statement (a caller that only declared a block size) the older
    /// ascending placement stays, so a pre-declaration caller keeps working.
    constants_declared: bool,
    /// The user-data dwords the **emitted stage** declared for this domain, or
    /// `0` when it declared none. It never places a write; it names why a write
    /// the stated layout does not map was dropped (a block exists, or none).
    emitted_user_data_dwords: u32,
    views: BTreeMap<u16, RootBufferView>,
    tables: BTreeMap<(u16, u16), DescriptorTableV3>,
    /// Descriptor-table binds owned by the stages that read the root slot.
    ///
    /// The console root state is per shader stage: one stage's table may not
    /// replace another stage's table for the same root parameter. The
    /// `tables` map above stays the global/last-writer state (the wire's own
    /// root argument and the plan use it); this map is what a stage reads.
    stage_tables: BTreeMap<u16, Vec<StageTableBind>>,
    /// The guest handle and first entry each per-stage table bind enumerated.
    stage_roots: BTreeMap<u16, Vec<StageRootBind>>,
    /// The stage mask each resolved translated entry was published for.
    translated_table_entry_masks: BTreeMap<(u16, u16), u16>,
    /// Bumped by every per-stage table/root bind, so a stage selects the newest
    /// bind whose mask contains it.
    stage_table_epoch: u64,
    /// Stage mask that reads each root slot in the current `stage_user_data`
    /// layout. Cleared by `bind_stage_user_data` and filled on first use, so a
    /// per-bind lookup is a map hit instead of a stage scan.
    stage_slot_masks: BTreeMap<u16, u16>,
    /// Last `SetPixelShaderDepthOrder` value, kept for a consistent read.
    pixel_shader_depth_order: Option<u32>,
    /// Last `SetShadingRate` value, kept for a consistent read.
    shading_rate: Option<u32>,
}

/// Compute state kept across dispatches.
///
/// This block is **compute-only**. It is never read by
/// `flush_graphics_state` and never emitted while a render
/// pass is open, so no field here can land inside a render segment. Every
/// dispatch re-emits all of it: each compute segment is its own
/// `MTLComputeCommandEncoder` and inherits nothing from the previous one.
#[derive(Debug, Default)]
struct ComputeState {
    /// Compute PSO selected by `SetPipelineState` of a compute-only PSO.
    pipeline: Option<u64>,
    /// Whether the last compute `SetPipelineState` named a PSO the native host
    /// refused to register.
    ///
    /// This is a *named fail-safe state*, not a missing pipeline: the title did
    /// bind a PSO and the host could not register it, so every following
    /// dispatch is refused under
    /// [`dispatch_refusals::PSO_REFUSED`](crate::native_metal::telemetry::dispatch_refusals::PSO_REFUSED)
    /// rather than anonymously. The host is the only place that decides whether
    /// such work executes; the guest never substitutes a different pipeline.
    pipeline_refused: bool,
    /// The named operation a dispatch reports when it has no pipeline because
    /// the last compute bind was refused.
    ///
    /// The bind path fills this with the translation/host class word, so the
    /// command-drop census names *why* the PSO is absent instead of collapsing
    /// into a bare `missing_pipeline`. Cleared by every successful bind, the
    /// placeholder bind and `SetPipelineState(NULL)`.
    pipeline_refusal_operation: Option<&'static str>,
    /// Whether `pipeline` is the host's no-op placeholder rather than the
    /// title PSO's own program.
    ///
    /// The placeholder is a real host pipeline (so `SetPipelineState` names an
    /// id the host registered), but it runs one empty thread. Every dispatch to
    /// it is counted as a no-op and never as encoded work: the title's program
    /// did not run and nothing may say it did.
    placeholder: bool,
    /// Whether `pipeline` was carried from the previous list generation by a
    /// guest `Reset` rather than bound in this generation.
    ///
    /// `D3D12` leaves command-list state undefined after `Reset`; a title that
    /// reuses one list for hundreds of generations may dispatch on a generation
    /// where it never binds a compute PSO. The producer carries only the
    /// compute binding across the reset, and only until the title binds or
    /// clears compute again. This flag is provenance for the
    /// `compute_dispatch_carried` counter; it does not change what the
    /// pipeline is or how much work runs.
    carried: bool,
    /// Local threads per threadgroup, from the registered pipeline or an
    /// explicit `set_compute_threadgroup_size`.
    local_size: Option<[u32; 3]>,
    /// Whether `local_size` was applied automatically from the registered
    /// pipeline (as opposed to set explicitly by a caller).
    local_size_auto: bool,
    constants: BTreeMap<u16, Vec<u8>>,
    stage_user_data: Option<Arc<[StageUserData]>>,
    user_data_roots: BTreeMap<u16, UserDataRoot>,
    translated_table_entries: TranslatedTableEntries,
    /// Where each title root-constant parameter's words live in the stage's
    /// single `USER_DATA_SPACE` block (see [`ConstantsSlot`]).
    constants_layout: BTreeMap<u16, ConstantsSlot>,
    /// Whether a bound pipeline stated this stage's root-constant layout.
    constants_declared: bool,
    /// The user-data dwords the emitted stage declared for this domain (see
    /// [`GraphicsState::emitted_user_data_dwords`]).
    emitted_user_data_dwords: u32,
    views: BTreeMap<u16, RootBufferView>,
    unavailable_views: BTreeMap<u16, ProducerError>,
    tables: BTreeMap<(u16, u16), DescriptorTableV3>,
    /// Descriptor-table binds owned by the stage that reads the root slot (see
    /// [`GraphicsState::stage_tables`]).
    stage_tables: BTreeMap<u16, Vec<StageTableBind>>,
    /// The guest handle and first entry each per-stage table bind enumerated.
    stage_roots: BTreeMap<u16, Vec<StageRootBind>>,
    /// The stage mask each resolved translated entry was published for.
    translated_table_entry_masks: BTreeMap<(u16, u16), u16>,
    /// Bumped by every per-stage table/root bind.
    stage_table_epoch: u64,
    /// Stage mask that reads each root slot in the current `stage_user_data`
    /// layout. Cleared by `bind_stage_user_data` and filled on first use, so a
    /// per-bind lookup is a map hit instead of a stage scan.
    stage_slot_masks: BTreeMap<u16, u16>,
}

/// The compute binding a guest `Reset` carries into the next generation.
///
/// Only compute state is captured: a reset never carries graphics or mesh
/// state, so no draw can observe a stale pipeline. A generation with no compute
/// binding captures nothing, so the carry can never invent one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CarriedCompute {
    pipeline: u64,
    placeholder: bool,
    local_size: Option<[u32; 3]>,
    local_size_auto: bool,
}

/// Which parts of [`GraphicsState`] still need a command in the current pass.
#[derive(Debug, Default)]
struct GraphicsDirty {
    user_data: bool,
    viewport: bool,
    scissor: bool,
    topology: bool,
    pipeline: bool,
    vertex_buffers: bool,
    index: bool,
    blend_factor: bool,
    stencil_ref: bool,
    constants: BTreeSet<u16>,
    views: BTreeSet<u16>,
    tables: BTreeSet<(u16, u16)>,
    /// Emit every constant slot the state currently holds, not just the keys
    /// in `constants`. Set when a pass opens or a split re-dirties everything,
    /// so the common case allocates no set at all.
    all_constants: bool,
    /// Emit every root view, not just the keys in `views`.
    all_views: bool,
    /// Emit every descriptor table, not just the keys in `tables`.
    all_tables: bool,
}

impl GraphicsDirty {
    fn all(state: &GraphicsState) -> Self {
        Self {
            user_data: state
                .stage_user_data
                .as_ref()
                .is_some_and(|stages| !stages.is_empty()),
            viewport: state.viewport.is_some(),
            scissor: state.scissor.is_some(),
            topology: state.topology.is_some(),
            pipeline: state.pipeline.is_some(),
            vertex_buffers: state.vertex_buffers.iter().any(Option::is_some),
            index: state.index.is_some(),
            blend_factor: state.blend_factor.is_some(),
            stencil_ref: state.stencil_ref.is_some(),
            // A new encoder needs every current binding. The flags let the
            // flush walk the state maps it already has instead of building
            // three BTreeSets on every pass open.
            constants: BTreeSet::new(),
            views: BTreeSet::new(),
            tables: BTreeSet::new(),
            all_constants: !state.constants.is_empty(),
            all_views: !state.views.is_empty(),
            all_tables: !state.tables.is_empty(),
        }
    }

    fn any(&self) -> bool {
        self.user_data
            || self.viewport
            || self.scissor
            || self.topology
            || self.pipeline
            || self.vertex_buffers
            || self.index
            || self.blend_factor
            || self.stencil_ref
            || self.all_constants
            || self.all_views
            || self.all_tables
            || !self.constants.is_empty()
            || !self.views.is_empty()
            || !self.tables.is_empty()
    }
}

/// Which root signature a list committed (`SetGraphicsRootSignature` or
/// `SetComputeRootSignature`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootSignatureStage {
    /// The graphics root signature.
    Graphics,
    /// The compute root signature.
    Compute,
}

/// The D3D12 command list as a Wire v3 producer.
///
/// One producer records one list generation. [`flush`](Self::flush) yields
/// the submission for the commands recorded since the previous flush; the
/// list identity and session sequence are carried with it.
#[derive(Debug)]
pub struct MetalProducer {
    identity: ListIdentity,
    pass: PassState,
    pass_open: bool,
    pending_clears: Vec<PendingClear>,
    /// Graphics-only state: emitted by `flush_graphics_state` inside a pass.
    graphics: GraphicsState,
    dirty: GraphicsDirty,
    graphics_root_signature: Option<u64>,
    compute_root_signature: Option<u64>,
    /// Compute-only state: emitted by `begin_compute_dispatch` outside a pass.
    compute: ComputeState,
    mesh_pipeline: Option<u64>,
    emitted_compute_pipeline: Option<u64>,
    emitted_mesh_pipeline: Option<u64>,
    commands: Vec<CommandV3>,
    /// Every root argument recorded so far, with the register space the
    /// translated root signature binds it in. This is the versioned binding
    /// plan the submission seam carries; the wire's own root commands keep
    /// their existing slot/register shape byte-for-byte.
    root_arguments: Vec<crate::native_metal::bindings::RootArgument>,
    /// Declared roots-constant blocks, per stage: `(graphics, root parameter,
    /// space)` to the translated block's dword count.
    root_constant_blocks: BTreeMap<(bool, u16, u16), u32>,
    /// Root buffer views the bound console programs declare, per domain
    /// (`true` graphics). A domain key exists only once a pipeline selected
    /// there declared its contract, so "no contract" and "a contract with no
    /// root view" stay distinguishable.
    root_view_declarations: BTreeMap<bool, Vec<RootViewDeclaration>>,
    /// Every root view this list bound, classified against those declarations,
    /// in binding order and bounded by [`MAX_ROOT_VIEW_OBSERVATIONS`].
    root_views: Vec<RootViewBinding>,
    /// `(graphics, slot, state)` rows already logged, so a title that rebinds
    /// the same view on every draw cannot fill the log.
    root_views_logged: BTreeSet<(bool, u16, &'static str)>,
    /// The active descriptor heaps once the list called `SetDescriptorHeaps`
    /// (ADR-064). `None` means the list never bound one, so root descriptor
    /// tables keep resolving through the live-slot registry fallback.
    descriptor_heaps: Option<DescriptorHeapsV3>,
    /// The heap set the current submission already carries. A repeated
    /// `SetDescriptorHeaps` with the same heaps emits no second command; the
    /// field is cleared by `flush` so every submission states its heaps once.
    emitted_descriptor_heaps: Option<DescriptorHeapsV3>,
    /// Submissions sealed by a capacity split, in recording order, waiting for
    /// [`MetalProducer::flush_all`]. A recording that never reaches
    /// [`MAX_COMMANDS_V3`] leaves this empty.
    finished: Vec<SubmissionV3>,
    /// Part index of the segment being recorded: 0 for the recording itself,
    /// 1, 2, ... for each continuation a capacity split began.
    ///
    /// It selects the segment's identity ([`continuation_identity`]) so no two
    /// submissions of one recording share a list identity, and it is reset by
    /// [`MetalProducer::flush_all`] and [`MetalProducer::abandon`] so the next
    /// recording of the same list reproduces the same identities.
    part: u32,
    /// Cached contiguous constants block per stage: index 0 graphics, 1
    /// compute. The epoch matches [`Self::packed_constants_epoch`] only while
    /// every state the packed block depends on is unchanged, so a hit is
    /// guaranteed to carry the same bytes the general builder would produce.
    packed_constants: [Option<PackedConstants>; 2],
    /// Bumped by every mutation that can change a packed constants block.
    packed_constants_epoch: [u64; 2],
    /// Bumped by every mutation that can create a translated-table request
    /// (a stage's user data, a root table bind, a table's own entries).
    ///
    /// `Graph == 0`, `Compute == 1`. The list wrappers publish a stage's
    /// translated table entries only when this differs from
    /// [`Self::translated_tables_published`]: the common operation pays one
    /// integer compare instead of a producer lock, a `BTreeMap` build and a
    /// `Vec` allocation in `translated_table_requests`.
    translated_table_epoch: [u64; 2],
    /// The epoch last published, per stage. See
    /// [`Self::translated_table_epoch`].
    translated_tables_published: [u64; 2],
    /// Debug builds only: force the general (pre-Cycle-65) constants encoder.
    ///
    /// The 25,000-op stream identity test sets this on a second producer so it
    /// can compare the contiguous fast path with the general block builder
    /// byte for byte. Shipped profiles have `debug-assertions` off, so neither
    /// the field nor the branch exists there.
    #[cfg(debug_assertions)]
    reference_constants: bool,
}

/// The stage whose title PSO the native host refused to register.
///
/// The list's `SetPipelineState` clears the corresponding binding with this and
/// then records the refusal, so a following draw or dispatch cannot run with a
/// pipeline id the host never registered (the previous bind, if any, is
/// dropped with it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusedStage {
    /// Graphics pipelines selected by `SetPipeline`/`Draw*`.
    Graphics,
    /// The pipeline selected by `SetComputePipeline`/`Dispatch`.
    Compute,
    /// Mesh pipelines selected by `SetMeshPipeline`/`DispatchMesh`.
    Mesh,
}

impl MetalProducer {
    /// Starts a producer for one recorded list generation.
    pub fn new(list_id: u64, list_generation: u32) -> Result<Self, ProducerError> {
        Ok(Self {
            identity: checked_identity(list_id, list_generation)?,
            pass: PassState::default(),
            pass_open: false,
            pending_clears: Vec::new(),
            graphics: GraphicsState::default(),
            dirty: GraphicsDirty::default(),
            graphics_root_signature: None,
            compute_root_signature: None,
            compute: ComputeState::default(),
            mesh_pipeline: None,
            emitted_compute_pipeline: None,
            emitted_mesh_pipeline: None,
            commands: Vec::new(),
            root_arguments: Vec::new(),
            root_constant_blocks: BTreeMap::new(),
            root_view_declarations: BTreeMap::new(),
            root_views: Vec::new(),
            root_views_logged: BTreeSet::new(),
            descriptor_heaps: None,
            emitted_descriptor_heaps: None,
            finished: Vec::new(),
            part: 0,
            packed_constants: [None, None],
            packed_constants_epoch: [0, 0],
            translated_table_epoch: [0, 0],
            translated_tables_published: [0, 0],
            #[cfg(debug_assertions)]
            reference_constants: false,
        })
    }

    /// Identity carried by this producer's submissions.
    pub fn identity(&self) -> ListIdentity {
        self.identity
    }

    /// Debug builds only: use the general constants block builder instead of
    /// the contiguous fast path.
    ///
    /// This exists for the Cycle 65 identity test, which encodes one stream
    /// through both encoders and compares every byte. Shipped profiles have
    /// `debug-assertions` off and do not compile this method or its branch.
    #[cfg(debug_assertions)]
    #[doc(hidden)]
    pub fn use_reference_constants(&mut self) {
        self.reference_constants = true;
    }

    /// The identity of the part `part` of this recording.
    ///
    /// Part 0 is the recording's own identity; each continuation a capacity
    /// split began is `1, 2, ...` and carries a virtual list id derived from it
    /// ([`continuation_identity`]). Every submission of one recording therefore
    /// names a distinct identity, which is what lets the host's exactly-once
    /// ledger admit all of them — see the identity note above.
    fn identity_for_part(&self, part: u32) -> Result<ListIdentity, ProducerError> {
        continuation_identity(self.identity, part)
            .ok_or(ProducerError::ListIdentitySpaceExhausted)
    }

    /// Commands recorded and not yet flushed.
    pub fn commands(&self) -> &[CommandV3] {
        &self.commands
    }

    /// Every root argument recorded so far, in the order the title set it.
    ///
    /// The records carry the register space each argument is bound in, which
    /// the wire's root commands cannot express on their own. Same-slot
    /// arguments in different spaces stay distinct entries.
    pub fn root_arguments(&self) -> &[RootArgument] {
        &self.root_arguments
    }

    /// Encodes [`root_arguments`](Self::root_arguments) as the versioned
    /// `(root_parameter, space, kind, register/offset, size)` plan.
    pub fn encode_root_arguments(&self) -> Result<Vec<u8>, RootArgumentError> {
        crate::native_metal::bindings::encode_root_arguments(&self.root_arguments)
    }

    /// The plan every submission of this list carries.
    ///
    /// Every root argument the title actually set is already recorded. This
    /// method also synthesises the plan entries the producer can prove without a
    /// `Set*Root*` call:
    ///
    /// * each root-constants block a selected pipeline declared through
    ///   [`Self::declare_root_constant_block`], so a batch that never writes
    ///   constants still describes the signature's constants slot;
    /// * each descriptor table the list currently holds for graphics or compute,
    ///   so a table bound before a flush keeps its `(space, register)` identity
    ///   in every later submission.
    ///
    /// Entries are appended after the recorded ones and de-duplicated by
    /// `(root_parameter, space, kind)`, so a recorded argument always wins and a
    /// declaration never changes what the title actually bound.
    pub fn plan_for_submission(&self) -> Vec<RootArgument> {
        fn contains(
            plan: &[RootArgument],
            root_parameter: u16,
            space: u16,
            kind: RootArgumentKind,
        ) -> bool {
            plan.iter().any(|argument| {
                argument.root_parameter == root_parameter
                    && argument.space == space
                    && argument.kind == kind
            })
        }

        // A `Set*Root32BitConstant(s)` call records its raw words, but the
        // submission does not carry them per slot: the wire carries the
        // stage's single packed `USER_DATA_SPACE` block. Replace every
        // recorded user-data constants entry by the block's own entry, so the
        // plan describes exactly the bytes the submission carries and still
        // keys each title slot.
        let mut plan: Vec<RootArgument> = self
            .root_arguments
            .iter()
            .filter(|argument| {
                !(argument.kind == RootArgumentKind::Constants
                    && argument.space == USER_DATA_SPACE as u16)
            })
            .copied()
            .collect();
        for stage in [RootSignatureStage::Graphics, RootSignatureStage::Compute] {
            let stages = match stage {
                RootSignatureStage::Graphics => &self.graphics.stage_user_data,
                RootSignatureStage::Compute => &self.compute.stage_user_data,
            };
            if stages.is_some() {
                continue;
            }
            let block = self.constants_block(stage);
            if block.words.is_empty() {
                continue;
            }
            // The plan must describe exactly the command shape
            // `constants_commands` emits: one whole-block write only when the
            // declared slots tile `0..` with no gap, otherwise one entry per
            // written slot at its own base. Taking `fits_wire()` alone would
            // claim offset 0 for a block whose leading dwords belong to no
            // title slot (a gap), which is not the dword the program reads.
            let whole = block.fits_wire() && block.tiles_from_zero();
            for (&root_parameter, &(base, _dwords)) in &block.entries {
                if contains(
                    &plan,
                    root_parameter,
                    USER_DATA_SPACE as u16,
                    RootArgumentKind::Constants,
                ) {
                    continue;
                }
                let (offset, words) = if whole {
                    (0, block.words.len())
                } else {
                    // A chunked block carries each slot's words at its own
                    // base; a declared slot with no write carries nothing.
                    let written = self.written_constants(stage, root_parameter);
                    if written == 0 {
                        continue;
                    }
                    (base, written)
                };
                if let Ok(argument) = RootArgument::constants(
                    root_parameter,
                    USER_DATA_SPACE as u16,
                    offset,
                    words,
                ) {
                    plan.push(argument);
                }
            }
        }
        for table in self
            .graphics
            .tables
            .values()
            .chain(self.compute.tables.values())
        {
            let (kind, space) = if table.kind == DescriptorKind::Sampler {
                (
                    RootArgumentKind::SamplerTable,
                    victory_shader::emit::SAMPLER_SPACE as u16,
                )
            } else {
                (
                    RootArgumentKind::DescriptorTable,
                    victory_shader::emit::ROOT_CBV_SPACE as u16,
                )
            };
            if contains(&plan, table.set, space, kind) {
                continue;
            }
            let entries = u32::try_from(table.bindings.len()).unwrap_or(u32::MAX);
            // The declaration identity is the title root-parameter index
            // (`table.set`); the plan's `register` is derived from it, never
            // from the table's wire base register.
            plan.push(RootArgument::descriptor_table(
                table.set,
                space,
                table.base_register,
                kind,
                entries,
            ));
        }
        plan
    }

    /// Declares the translated root-constants block a pipeline gives
    /// `(root_parameter, space)` on a stage.
    ///
    /// A later `Set*Root32BitConstants` that reaches past it is refused by
    /// name instead of updating bytes the translated shader never reads.
    pub fn declare_root_constant_block(
        &mut self,
        stage: RootSignatureStage,
        root_parameter: u16,
        space: u16,
        dwords: u32,
    ) {
        self.root_constant_blocks.insert(
            (stage == RootSignatureStage::Graphics, root_parameter, space),
            dwords,
        );
        self.invalidate_packed_constants(stage);
    }

    /// Declares where each title root-constant parameter's words live in the
    /// stage's single packed `USER_DATA_SPACE` block.
    ///
    /// [`ConstantsSlot`] comes from the console program's own root layout
    /// ([`crate::native_metal::bindings::constants_layout`]): a title slot's
    /// first word is the program's first user-data dword for that parameter.
    /// Every declared entry also becomes the block size a write is checked
    /// against, so a write past the parameter's own dwords is still refused by
    /// name. Entries at another register space are ignored: only the
    /// translated `USER_DATA_SPACE` block is packed.
    pub fn declare_root_constant_layout(
        &mut self,
        stage: RootSignatureStage,
        layout: &[ConstantsSlot],
    ) {
        let graphics = stage == RootSignatureStage::Graphics;
        // A new bound pipeline replaces the previous one's layout wholesale:
        // a stale slot range from another signature would otherwise extend
        // the block with words no shader reads.
        self.root_constant_blocks.retain(|(is_graphics, _, space), _| {
            *is_graphics != graphics || *space != USER_DATA_SPACE as u16
        });
        if graphics {
            self.graphics.constants_layout.clear();
            self.graphics.constants_declared = true;
            self.graphics.emitted_user_data_dwords = 0;
        } else {
            self.compute.constants_layout.clear();
            self.compute.constants_declared = true;
            self.compute.emitted_user_data_dwords = 0;
        }
        for entry in layout {
            // D3D12 caps a root-constant parameter at 64 dwords; a declared
            // range past the wire's inline limit cannot be carried at the
            // parameter's own offset, so it keeps the ascending fallback.
            let wire_dwords = u32::try_from(MAX_ROOT_CONSTANT_BYTES_V3 / 4).unwrap_or(64);
            if entry.dwords == 0 || entry.dwords > wire_dwords || entry.end().is_none() {
                continue;
            }
            self.root_constant_blocks.insert(
                (graphics, entry.slot, USER_DATA_SPACE as u16),
                entry.dwords,
            );
            let map = if graphics {
                &mut self.graphics.constants_layout
            } else {
                &mut self.compute.constants_layout
            };
            map.insert(entry.slot, *entry);
        }
        self.invalidate_packed_constants(stage);
    }

    /// Declares the user-data dword count the **emitted stage** produced for
    /// this domain.
    ///
    /// It is telemetry for a drop reason, never a placement: a write the stated
    /// layout does not map is still dropped, but the reason says whether the
    /// artifact declared a block at all. `0` is the honest "no block" answer.
    pub fn declare_root_constant_block_size(&mut self, stage: RootSignatureStage, dwords: u32) {
        if stage == RootSignatureStage::Graphics {
            self.graphics.emitted_user_data_dwords = dwords;
        } else {
            self.compute.emitted_user_data_dwords = dwords;
        }
    }

    /// Declares the root buffer views the bound stage's console program
    /// declares, and whether it reads them.
    ///
    /// A new bound pipeline replaces the previous one's contract wholesale, so
    /// a stale declaration can never classify a view of another signature. An
    /// empty list still records the contract: "the program declares no root
    /// view" is an answer, and a view bound there is `bound-not-declared`.
    pub fn declare_root_view_layout(
        &mut self,
        stage: RootSignatureStage,
        declarations: &[RootViewDeclaration],
    ) {
        let bounded: Vec<RootViewDeclaration> = declarations
            .iter()
            .take(MAX_DECLARED_ROOT_VIEWS)
            .copied()
            .collect();
        self.root_view_declarations
            .insert(stage == RootSignatureStage::Graphics, bounded);
    }

    /// Every root view this list bound, in binding order, bounded.
    pub fn root_views(&self) -> &[RootViewBinding] {
        &self.root_views
    }

    /// The list's root-view answer as one bounded JSON object.
    ///
    /// `root_view_state` is the decisive word across the views this list bound
    /// (a view the program reads outranks an undeclared binding, which outranks
    /// a declared-but-unread view), so a boot reads one word per pipeline rather
    /// than a table it has to reduce itself.
    pub fn root_view_report(&self) -> String {
        const PRIORITY: [&str; 4] = [
            root_view_state::UNREADABLE,
            root_view_state::DECLARED_NOT_READ,
            root_view_state::BOUND_NOT_DECLARED,
            root_view_state::DECLARED_AND_READ,
        ];
        let mut state = None;
        for view in &self.root_views {
            let rank = PRIORITY
                .iter()
                .position(|word| *word == view.state)
                .unwrap_or(0);
            state = Some(match state {
                None => (rank, view.state),
                Some((seen, _)) if rank > seen => (rank, view.state),
                Some(seen) => seen,
            });
        }
        let word = state.map_or(root_view_state::UNREADABLE, |(_, word)| word);
        let views: Vec<String> = self.root_views.iter().map(RootViewBinding::json).collect();
        format!(
            "{{\"root_view_state\":\"{word}\",\"root_views_bound\":{},\"root_views\":[{}]}}",
            self.root_views.len(),
            views.join(",")
        )
    }

    /// Classifies one bound root view against the domain's declared contract.
    ///
    /// The host cannot answer this: the console program's used-resource list
    /// never leaves this process. The content probe is the host's half of the
    /// contract (`root_view_nonzero_bytes`), so this row carries no byte count.
    fn note_bound_root_view(
        &mut self,
        stage: RootSignatureStage,
        view: &RootBufferView,
        length: u32,
    ) {
        let graphics = stage == RootSignatureStage::Graphics;
        let declared = self.root_view_declarations.get(&graphics);
        let declaration = declared.and_then(|list| {
            list.iter()
                .find(|declaration| declaration.slot == view.slot)
        });
        let state = match (declared, declaration) {
            (None, _) => root_view_state::UNREADABLE,
            (Some(_), None) => root_view_state::BOUND_NOT_DECLARED,
            (Some(_), Some(declaration)) if declaration.read => root_view_state::DECLARED_AND_READ,
            (Some(_), Some(_)) => root_view_state::DECLARED_NOT_READ,
        };
        root_view_census::note(state);
        // One bounded line per (domain, slot, state): the boot's answer to
        // "which root parameter is this, and is it read". A title that rebinds
        // the same view every draw repeats nothing.
        if self.root_views_logged.len() < 64
            && self.root_views_logged.insert((graphics, view.slot, state))
        {
            tracing::info!(
                domain = if graphics { "graphics" } else { "compute" },
                wire_slot = view.slot,
                space = declaration
                    .map_or(victory_shader::emit::ROOT_CBV_SPACE as u16, |d| { d.space }),
                register = declaration.map(|d| d.register),
                kind = declaration
                    .and_then(|d| d.kind)
                    .map_or("unknown", RootViewKind::word),
                offset = view.offset,
                length,
                root_view_state = state,
                "root view bound"
            );
        }
        if self.root_views.len() < MAX_ROOT_VIEW_OBSERVATIONS {
            self.root_views.push(RootViewBinding {
                wire_slot: view.slot,
                space: declaration.map_or(victory_shader::emit::ROOT_CBV_SPACE as u16, |d| d.space),
                register: declaration.map(|d| d.register),
                kind: declaration.and_then(|d| d.kind),
                stages: declaration.map_or(0, |d| d.stages),
                domain: if graphics {
                    RootViewDomain::Graphics
                } else {
                    RootViewDomain::Compute
                },
                offset: view.offset,
                length: u64::from(length),
                state,
            });
        }
    }

    fn constants_state(
        &self,
        stage: RootSignatureStage,
    ) -> (&BTreeMap<u16, Vec<u8>>, &BTreeMap<u16, ConstantsSlot>) {
        if stage == RootSignatureStage::Graphics {
            (&self.graphics.constants, &self.graphics.constants_layout)
        } else {
            (&self.compute.constants, &self.compute.constants_layout)
        }
    }

    fn written_constants(&self, stage: RootSignatureStage, slot: u16) -> usize {
        self.constants_state(stage)
            .0
            .get(&slot)
            .map_or(0, |bytes| bytes.len() / 4)
    }

    /// The stage's packed `USER_DATA_SPACE` block.
    ///
    /// Every title slot's words sit at the dword the translated program reads
    /// them from (a declared [`ConstantsSlot`]). A stated layout is
    /// authoritative: a slot it does not name is never placed, so no write
    /// lands at a fabricated dword. Only a caller that never stated a layout
    /// (the legacy block-size declaration) keeps the ascending placement, and
    /// then only for the slots it actually declared. Dwords no title write
    /// covers stay zero.
    fn constants_block(&self, stage: RootSignatureStage) -> ConstantsBlock {
        let graphics = stage == RootSignatureStage::Graphics;
        let (constants, layout) = self.constants_state(stage);
        let declared = if graphics {
            self.graphics.constants_declared
        } else {
            self.compute.constants_declared
        };
        let mut block = ConstantsBlock::default();
        for entry in layout.values() {
            block.place(entry.slot, entry.base, entry.dwords);
        }
        // Slots with a declared block but no translated base: place them after
        // everything already placed, in ascending slot order. Raw writes join
        // only when the stage never stated a layout.
        let mut others: BTreeSet<u16> = BTreeSet::new();
        if !declared {
            others.extend(constants.keys().copied());
        }
        for &(is_graphics, slot, space) in self.root_constant_blocks.keys() {
            if is_graphics == graphics && space == USER_DATA_SPACE as u16 {
                others.insert(slot);
            }
        }
        for slot in others {
            if block.entries.contains_key(&slot) {
                continue;
            }
            let declared = self
                .root_constant_blocks
                .get(&(graphics, slot, USER_DATA_SPACE as u16))
                .copied()
                .unwrap_or(0);
            let written = u32::try_from(self.written_constants(stage, slot)).unwrap_or(u32::MAX);
            let dwords = declared.max(written);
            if dwords == 0 {
                continue;
            }
            let base = u32::try_from(block.words.len()).unwrap_or(u32::MAX);
            block.place(slot, base, dwords);
        }
        for (&slot, bytes) in constants {
            let Some(&(base, _)) = block.entries.get(&slot) else {
                continue;
            };
            for (index, word) in bytes.chunks_exact(4).enumerate() {
                let at = base as usize + index;
                if at >= block.words.len() {
                    block.words.resize(at + 1, 0);
                }
                block.words[at] = u32::from_le_bytes(word.try_into().expect("four bytes"));
            }
        }
        block
    }

    /// Selects the exact emitted layouts independently of title root state.
    pub fn bind_stage_user_data(
        &mut self,
        domain: RootSignatureStage,
        stages: Arc<[StageUserData]>,
    ) {
        match domain {
            RootSignatureStage::Graphics => {
                self.dirty.user_data |= self
                    .graphics
                    .stage_user_data
                    .as_ref()
                    .is_none_or(|active| !Arc::ptr_eq(active, &stages));
                self.graphics.stage_user_data = Some(stages);
            }
            RootSignatureStage::Compute => self.compute.stage_user_data = Some(stages),
        }
        match domain {
            RootSignatureStage::Graphics => self.graphics.stage_slot_masks.clear(),
            RootSignatureStage::Compute => self.compute.stage_slot_masks.clear(),
        }
        self.note_translated_tables_changed(domain);
    }

    /// The stage mask that reads `slot` in `domain`'s current stage layout.
    ///
    /// A table bind updates only the stages that declared a read of the slot,
    /// so a later fragment-stage bind cannot replace the table a vertex stage
    /// reads at the same root parameter. A bind recorded before the pipeline
    /// declares the slot belongs to no stage yet and serves every stage.
    fn stage_mask_for(&mut self, domain: RootSignatureStage, slot: u16) -> u16 {
        let cached = match domain {
            RootSignatureStage::Graphics => self.graphics.stage_slot_masks.get(&slot).copied(),
            RootSignatureStage::Compute => self.compute.stage_slot_masks.get(&slot).copied(),
        };
        if let Some(mask) = cached {
            return mask;
        }
        let stages = match domain {
            RootSignatureStage::Graphics => &self.graphics.stage_user_data,
            RootSignatureStage::Compute => &self.compute.stage_user_data,
        };
        let mut mask = 0u16;
        if let Some(stages) = stages {
            for stage in stages.iter() {
                if stage
                    .tables
                    .iter()
                    .any(|&(read_slot, _)| u16::from(read_slot) == slot)
                {
                    mask |= stage.stage.mask();
                }
            }
        }
        let mask = if mask == 0 { ALL_STAGES } else { mask };
        match domain {
            RootSignatureStage::Graphics => {
                self.graphics.stage_slot_masks.insert(slot, mask);
            }
            RootSignatureStage::Compute => {
                self.compute.stage_slot_masks.insert(slot, mask);
            }
        }
        mask
    }

    /// The stage mask a bind to `slot` will be recorded under.
    ///
    /// The list uses it to memo the same bind for the same readers.
    #[inline]
    pub(crate) fn table_stage_mask(&mut self, domain: RootSignatureStage, slot: u16) -> u16 {
        self.stage_mask_for(domain, slot)
    }

    /// The next generation a per-stage table/root bind carries.
    fn next_stage_table_epoch(&mut self, domain: RootSignatureStage) -> u64 {
        let epoch = match domain {
            RootSignatureStage::Graphics => &mut self.graphics.stage_table_epoch,
            RootSignatureStage::Compute => &mut self.compute.stage_table_epoch,
        };
        *epoch += 1;
        *epoch
    }

    /// Stores one descriptor-table bind under the stage mask that reads it.
    fn record_stage_table(
        &mut self,
        domain: RootSignatureStage,
        root: u16,
        table: DescriptorTableV3,
        mask: u16,
        generation: u64,
    ) {
        // A bind recorded before any pipeline declared a read of this slot
        // serves every stage, exactly like D3D12's global root state. It is
        // kept in the global last-writer map only: storing a second copy here
        // would clone the whole binding vector on the common bind path (the
        // Cycle 66 fast-path harness showed a 6x descriptor-class regression)
        // and would shadow the global state that a later stage declaration
        // must see. The per-stage map is only for a bind that names the
        // stages which read the slot.
        if mask == ALL_STAGES {
            let tables = match domain {
                RootSignatureStage::Graphics => &mut self.graphics.stage_tables,
                RootSignatureStage::Compute => &mut self.compute.stage_tables,
            };
            if !tables.is_empty() {
                tables.remove(&root);
            }
            return;
        }
        let table = StageTableBind {
            mask,
            generation,
            table,
        };
        let entries = match domain {
            RootSignatureStage::Graphics => &mut self.graphics.stage_tables,
            RootSignatureStage::Compute => &mut self.compute.stage_tables,
        }
        .entry(root)
        .or_default();
        if let Some(existing) = entries
            .iter_mut()
            .find(|known| known.mask == mask)
        {
            *existing = table;
        } else {
            entries.push(table);
        }
    }

    /// Stores one table's guest root binding under the stage mask that reads it.
    fn record_stage_root(
        &mut self,
        domain: RootSignatureStage,
        slot: u16,
        root: UserDataRoot,
        mask: u16,
        generation: u64,
    ) {
        let bind = StageRootBind {
            mask,
            generation,
            root,
        };
        let entries = match domain {
            RootSignatureStage::Graphics => &mut self.graphics.stage_roots,
            RootSignatureStage::Compute => &mut self.compute.stage_roots,
        }
        .entry(slot)
        .or_default();
        if let Some(existing) = entries
            .iter_mut()
            .find(|known| known.mask == mask)
        {
            *existing = bind;
        } else {
            entries.push(bind);
        }
    }

    /// The newest per-stage table bind whose mask contains `mask`.
    ///
    /// `None` leaves the caller on the global last-writer state, so a
    /// single-stage title (and a bind recorded before any pipeline declared a
    /// read) keeps the pre-Cycle-81 behaviour byte for byte.
    fn select_stage_table(
        &self,
        domain: RootSignatureStage,
        root: u16,
        mask: u16,
    ) -> Option<(u64, &DescriptorTableV3)> {
        let tables = match domain {
            RootSignatureStage::Graphics => &self.graphics.stage_tables,
            RootSignatureStage::Compute => &self.compute.stage_tables,
        };
        tables
            .get(&root)?
            .iter()
            .filter(|bind| bind.mask & mask != 0)
            .max_by_key(|bind| bind.generation)
            .map(|bind| (bind.generation, &bind.table))
    }

    /// The newest per-stage guest root binding whose mask contains `mask`.
    fn select_stage_root(
        &self,
        domain: RootSignatureStage,
        slot: u16,
        mask: u16,
    ) -> Option<(u64, UserDataRoot)> {
        let roots = match domain {
            RootSignatureStage::Graphics => &self.graphics.stage_roots,
            RootSignatureStage::Compute => &self.compute.stage_roots,
        };
        roots
            .get(&slot)?
            .iter()
            .filter(|bind| bind.mask & mask != 0)
            .max_by_key(|bind| bind.generation)
            .map(|bind| (bind.generation, bind.root))
    }

    /// The table a stage reads at `slot`: its own newest bind when one names
    /// it, otherwise the global last-writer table.
    fn table_for_stage(
        &self,
        domain: RootSignatureStage,
        slot: u16,
        mask: u16,
    ) -> Option<&DescriptorTableV3> {
        if let Some((_, table)) = self.select_stage_table(domain, slot, mask) {
            return Some(table);
        }
        let tables = match domain {
            RootSignatureStage::Graphics => &self.graphics.tables,
            RootSignatureStage::Compute => &self.compute.tables,
        };
        tables.get(&(slot, slot))
    }

    /// The guest root binding a stage reads at `slot`.
    fn root_for_stage(
        &self,
        domain: RootSignatureStage,
        slot: u16,
        mask: u16,
    ) -> Option<UserDataRoot> {
        if let Some((_, root)) = self.select_stage_root(domain, slot, mask) {
            return Some(root);
        }
        let roots = match domain {
            RootSignatureStage::Graphics => &self.graphics.user_data_roots,
            RootSignatureStage::Compute => &self.compute.user_data_roots,
        };
        roots.get(&slot).copied()
    }

    #[cfg(any(windows, test))]
    pub(crate) fn record_user_data_view(
        &mut self,
        domain: RootSignatureStage,
        slot: u16,
        address: u64,
    ) {
        self.record_user_data_root(domain, slot, UserDataRoot::View(address));
    }

    /// Records the guest handle a table bind enumerated and clears the
    /// translated entries the bind supersedes for its stages.
    ///
    /// Returns the stage mask the bind was stored under, so the list can memo
    /// the same bind for the same stages.
    #[cfg(any(windows, test, target_os = "macos"))]
    pub fn record_user_data_table(
        &mut self,
        domain: RootSignatureStage,
        slot: u16,
        handle: u64,
        first_entry: usize,
    ) -> u16 {
        let root = UserDataRoot::Table {
            handle,
            first_entry: first_entry as u16,
        };
        self.record_user_data_root(domain, slot, root);
        let mask = self.stage_mask_for(domain, slot);
        if mask != ALL_STAGES {
            let generation = self.next_stage_table_epoch(domain);
            self.record_stage_root(domain, slot, root, mask, generation);
        } else {
            // No stage declared a read of this slot: the global root state is
            // authoritative, so drop any older per-stage root for it without
            // touching the per-stage map on the common bind path.
            let roots = match domain {
                RootSignatureStage::Graphics => &mut self.graphics.stage_roots,
                RootSignatureStage::Compute => &mut self.compute.stage_roots,
            };
            if !roots.is_empty() {
                roots.remove(&slot);
            }
        }
        self.translated_table_entries_mut(domain)
            .retain(|(root, _), _| *root != slot);
        let entry_masks = match domain {
            RootSignatureStage::Graphics => &mut self.graphics.translated_table_entry_masks,
            RootSignatureStage::Compute => &mut self.compute.translated_table_entry_masks,
        };
        entry_masks.retain(|(root, _), _| *root != slot);
        self.note_translated_tables_changed(domain);
        mask
    }

    #[cfg(any(windows, test, target_os = "macos"))]
    fn translated_table_entries_mut(
        &mut self,
        domain: RootSignatureStage,
    ) -> &mut TranslatedTableEntries {
        match domain {
            RootSignatureStage::Graphics => &mut self.graphics.translated_table_entries,
            RootSignatureStage::Compute => &mut self.compute.translated_table_entries,
        }
    }

    /// The index [`Self::translated_table_epoch`] keeps a stage at.
    const fn translated_epoch_index(domain: RootSignatureStage) -> usize {
        match domain {
            RootSignatureStage::Graphics => 0,
            RootSignatureStage::Compute => 1,
        }
    }

    /// Bumps the translated-table epoch of `domain`.
    ///
    /// Called by every mutation whose result `translated_table_requests` can
    /// newly report. Publishing entries (the `extra` map) never bumps it: a
    /// publish only removes requests, so an unchanged epoch means nothing new
    /// to publish.
    #[inline]
    fn note_translated_tables_changed(&mut self, domain: RootSignatureStage) {
        self.translated_table_epoch[Self::translated_epoch_index(domain)] += 1;
    }

    /// Whether `domain` has changed since its translated-table entries were
    /// last published.
    ///
    /// One compare, no allocation, no lock: the wrapper's fast-path gate.
    #[inline]
    pub(crate) fn translated_tables_pending(&self, domain: RootSignatureStage) -> bool {
        let index = Self::translated_epoch_index(domain);
        self.translated_table_epoch[index] != self.translated_tables_published[index]
    }

    /// Records that `domain`'s translated-table entries are published up to its
    /// current epoch.
    #[inline]
    pub(crate) fn note_translated_tables_published(&mut self, domain: RootSignatureStage) {
        let index = Self::translated_epoch_index(domain);
        self.translated_tables_published[index] = self.translated_table_epoch[index];
    }

    /// All stages using the same table root must agree on its heap placement.
    fn translated_table_is_wide(
        &self,
        domain: RootSignatureStage,
        stages: &[StageUserData],
        root: u16,
    ) -> bool {
        use victory_metal::wire_v3::{MAX_DESCRIPTOR_BINDINGS_V3, MAX_WIDE_TRANSLATED_HEAP_ENTRIES};
        const FIRST_WIDE_BYTE: u64 = 16 * MAX_DESCRIPTOR_BINDINGS_V3 as u64;
        stages.iter().any(|stage| {
            stage.tables.iter().any(|&(slot, dwords)| {
                let offset = u64::from(dwords) * 4;
                if u16::from(slot) != root || offset < FIRST_WIDE_BYTE {
                    return false;
                }
                self.table_for_stage(domain, root, stage.stage.mask())
                    .is_some_and(|table| {
                        let stride = crate::native_metal::bindings::descriptor_increment(table.kind);
                        let index = offset / stride;
                        offset.is_multiple_of(stride)
                            && (MAX_DESCRIPTOR_BINDINGS_V3..MAX_WIDE_TRANSLATED_HEAP_ENTRIES)
                                .contains(&(index as usize))
                    })
            })
        })
    }

    /// Live descriptors beyond the first typed run, at offsets read by the active stages.
    ///
    /// Each entry names the stage mask that reads it: the same root slot can
    /// carry a different table for a different stage, and the published entry
    /// must be resolved against the table the *reading* stage bound, not the
    /// last table another stage wrote.
    #[cfg(any(windows, test, target_os = "macos"))]
    pub(crate) fn translated_table_requests(
        &self,
        domain: RootSignatureStage,
    ) -> Vec<TableRequest> {
        let (stages, extra) = match domain {
            RootSignatureStage::Graphics => (
                &self.graphics.stage_user_data,
                &self.graphics.translated_table_entries,
            ),
            RootSignatureStage::Compute => (
                &self.compute.stage_user_data,
                &self.compute.translated_table_entries,
            ),
        };
        let Some(stages) = stages else {
            return Vec::new();
        };
        // `(root, index)` is one physical translated heap cell. When two stages
        // name it, the newest bind owns the cell and both masks are recorded so
        // the wire slice is still accepted for each reader.
        let mut requests: BTreeMap<(u16, u16), (u64, u16, u64)> = BTreeMap::new();
        for stage in stages.iter() {
            let mask = stage.stage.mask();
            for &(slot, dwords) in &stage.tables {
                let root = u16::from(slot);
                let Some(UserDataRoot::Table {
                    handle,
                    first_entry,
                }) = self.root_for_stage(domain, root, mask)
                else {
                    continue;
                };
                let Some(table) = self.table_for_stage(domain, root, mask) else {
                    continue;
                };
                let generation = self
                    .select_stage_table(domain, root, mask)
                    .map_or(0, |(generation, _)| generation);
                let byte_offset = u64::from(dwords) * 4;
                let stride = crate::native_metal::bindings::descriptor_increment(table.kind);
                let index = byte_offset / stride;
                // Cycle 39 audit: every static descriptor offset a shader
                // reads through a table, including one the wide-table guard
                // below would drop. Off by default, bounded.
                #[cfg(all(windows, feature = "diagnostics"))]
                if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some() {
                    use std::sync::Mutex;
                    static SEEN: Mutex<Vec<(u16, u64)>> = Mutex::new(Vec::new());
                    let fresh = {
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() >= 256
                            || seen.iter().any(|&(r, d)| r == root && d == byte_offset)
                        {
                            false
                        } else {
                            seen.push((root, byte_offset));
                            true
                        }
                    };
                    if fresh {
                        eprintln!(
                            "c39b1024 request root={root} table_slot={slot} dwords={dwords} \
                             byte_offset={byte_offset} stride={stride} index={index} \
                             first_entry={first_entry} table_len={} dropped={} \
                             stage_mask={mask:#x} gen={generation}",
                            table.bindings.len(),
                            !byte_offset.is_multiple_of(stride)
                                || index >= victory_metal::wire_v3::MAX_WIDE_TRANSLATED_HEAP_ENTRIES as u64,
                        );
                    }
                }
                if !byte_offset.is_multiple_of(stride)
                    || index >= victory_metal::wire_v3::MAX_WIDE_TRANSLATED_HEAP_ENTRIES as u64
                {
                    continue;
                }
                let index = index as u16;
                if index < first_entry + table.bindings.len() as u16
                    || extra.contains_key(&(root, index))
                {
                    continue;
                }
                if let Some(address) = handle.checked_add(byte_offset) {
                    match requests.entry((root, index)) {
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            entry.insert((address, mask, generation));
                        }
                        std::collections::btree_map::Entry::Occupied(mut entry) => {
                            let known = entry.get_mut();
                            if generation > known.2 {
                                *known = (address, mask, generation);
                            } else if generation == known.2 {
                                known.1 |= mask;
                            }
                        }
                    }
                }
            }
        }
        requests
            .into_iter()
            .map(|((root, index), (address, mask, _))| TableRequest {
                root,
                index,
                address,
                mask,
            })
            .collect()
    }

    #[cfg(any(windows, test))]
    pub(crate) fn record_translated_table_entry(
        &mut self,
        domain: RootSignatureStage,
        root: u16,
        index: u16,
        mask: u16,
        table: Option<DescriptorTableV3>,
    ) {
        let present = table.is_some();
        self.translated_table_entries_mut(domain)
            .insert((root, index), table);
        if present {
            let masks = match domain {
                RootSignatureStage::Graphics => &mut self.graphics.translated_table_entry_masks,
                RootSignatureStage::Compute => &mut self.compute.translated_table_entry_masks,
            };
            masks.insert((root, index), mask);
        }
        self.dirty.user_data |= domain == RootSignatureStage::Graphics;
    }

    #[cfg(any(windows, test, target_os = "macos"))]
    fn record_user_data_root(&mut self, domain: RootSignatureStage, slot: u16, root: UserDataRoot) {
        match domain {
            RootSignatureStage::Graphics => {
                self.graphics.constants.remove(&slot);
                self.invalidate_packed_constants(RootSignatureStage::Graphics);
                self.graphics.user_data_roots.insert(slot, root);
                self.dirty.user_data = true;
            }
            RootSignatureStage::Compute => {
                self.compute.constants.remove(&slot);
                self.invalidate_packed_constants(RootSignatureStage::Compute);
                self.compute.user_data_roots.insert(slot, root);
            }
        }
    }

    fn staged_tables(
        &self,
        domain: RootSignatureStage,
    ) -> Result<Vec<DescriptorTableV3>, ProducerError> {
        use victory_metal::wire_v3::{
            TRANSLATED_HEAP_RESET, TRANSLATED_HEAP_SET, TRANSLATED_HEAP_WIDE,
            translated_heap_register,
        };
        use victory_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW};
        let (stages, views, extra, entry_masks) = match domain {
            RootSignatureStage::Graphics => (
                &self.graphics.stage_user_data,
                &self.graphics.views,
                &self.graphics.translated_table_entries,
                &self.graphics.translated_table_entry_masks,
            ),
            RootSignatureStage::Compute => (
                &self.compute.stage_user_data,
                &self.compute.views,
                &self.compute.translated_table_entries,
                &self.compute.translated_table_entry_masks,
            ),
        };
        let Some(stages) = stages else {
            return Ok(Vec::new());
        };
        let mut slices: BTreeMap<u8, (u16, bool)> = BTreeMap::new();
        for stage in stages.iter() {
            let stage_mask = stage.stage.mask();
            for entry in &stage.entries {
                let root = self.root_for_stage(domain, u16::from(entry.slot), stage_mask);
                let reads_table = matches!(
                    (entry.root, root),
                    (RootType::Table, Some(UserDataRoot::Table { .. }))
                );
                let reads_view = matches!(
                    (entry.root, root),
                    (RootType::Descriptor, Some(UserDataRoot::View(_)))
                ) && matches!(entry.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW);
                if reads_table || reads_view {
                    let (mask, write) = slices.entry(entry.slot).or_default();
                    *mask |= stage_mask;
                    *write |= reads_view && entry.dword == ROOT_UAV_VIEW;
                }
            }
        }
        let mut commands = Vec::new();
        for (slot, (mask, write)) in slices {
            let root = u16::from(slot);
            let set = TRANSLATED_HEAP_SET + root;
            let wide = if self.translated_table_is_wide(domain, stages, root) {
                TRANSLATED_HEAP_WIDE
            } else {
                0
            };

            // A stage that reads this root slot with a bound table selects the
            // newest bind whose stage mask contains it. When two stages hold
            // different binds (the live shape: the vertex stage's constant
            // table and the fragment stage's texture table at one root slot),
            // each stage's table is emitted with its own stage mask.
            let mut groups: BTreeMap<u64, (u16, u16, DescriptorTableV3)> = BTreeMap::new();
            for stage in stages.iter() {
                let stage_mask = stage.stage.mask();
                if !stage
                    .entries
                    .iter()
                    .any(|entry| u16::from(entry.slot) == root)
                {
                    continue;
                }
                let Some(UserDataRoot::Table { first_entry, .. }) =
                    self.root_for_stage(domain, root, stage_mask)
                else {
                    continue;
                };
                let Some((generation, table)) =
                    self.select_stage_table(domain, root, stage_mask)
                else {
                    continue;
                };
                let group = groups
                    .entry(generation)
                    .or_insert_with(|| (0, first_entry, table.clone()));
                group.0 |= stage_mask;
            }
            if groups.len() >= 2 {
                // Emit the highest-priority reader last so the vertex stage's
                // table (the lowest stage ordinal) is the base the heap keeps.
                for (_, (group_mask, first_entry, mut table)) in groups.into_iter().rev() {
                    table.set = set;
                    table.base_register = translated_heap_register(group_mask, first_entry)
                        | TRANSLATED_HEAP_RESET
                        | wide;
                    commands.push(table);
                }
                for (&(_, index), table) in extra.range((root, 0)..=(root, u16::MAX)) {
                    if let Some(table) = table {
                        let entry_mask = entry_masks
                            .get(&(root, index))
                            .copied()
                            .unwrap_or(mask);
                        let mut table = table.clone();
                        table.set = set;
                        table.base_register = translated_heap_register(entry_mask, index) | wide;
                        commands.push(table);
                    }
                }
                continue;
            }

            // One bind serves every reading stage: emit it exactly as before
            // the per-stage split (byte-identical for a single stage).
            let selected = self
                .root_for_stage(domain, root, mask)
                .or_else(|| self.global_root(domain, root));
            match selected {
                Some(UserDataRoot::Table { first_entry, .. }) => {
                    let table = self
                        .table_for_stage(domain, root, mask)
                        .or_else(|| self.global_table(domain, root));
                    if let Some(table) = table {
                        let mut table = table.clone();
                        table.set = set;
                        table.base_register = translated_heap_register(mask, first_entry)
                            | TRANSLATED_HEAP_RESET
                            | wide;
                        commands.push(table);
                    }
                    for (&(_, index), table) in extra.range((root, 0)..=(root, u16::MAX)) {
                        if let Some(table) = table {
                            let entry_mask = entry_masks
                                .get(&(root, index))
                                .copied()
                                .unwrap_or(mask);
                            let mut table = table.clone();
                            table.set = set;
                            table.base_register = translated_heap_register(entry_mask, index) | wide;
                            commands.push(table);
                        }
                    }
                }
                Some(UserDataRoot::View(_)) => {
                    let Some(view) = views.get(&root) else {
                        continue;
                    };
                    // The heap slice starts at the view's own byte offset (the
                    // shader adds the small residual the alignment leaves) and
                    // its length is the view's length. It must never be the
                    // view's *end offset*: a view 5.37 GB into its allocation
                    // would then carry a 5.37 GB length, past the wire's
                    // `MAX_RESOURCE_LEN`, and the whole submission would be
                    // refused at encode instead of binding this one view.
                    let (offset, length, _) = translated_view_slice(view)
                        .map_err(translated_view_range_refusal)?;
                    commands.push(DescriptorTableV3 {
                        set,
                        base_register: translated_heap_register(mask, 0) | TRANSLATED_HEAP_RESET,
                        kind: if write {
                            DescriptorKind::Uav
                        } else {
                            DescriptorKind::Srv
                        },
                        bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                            allocation_id: view.allocation_id,
                            generation: view.generation,
                            offset,
                            length,
                        })],
                    });
                }
                None => {}
            }
        }
        Ok(commands)
    }

    /// The global (last-writer) guest root binding for `slot`.
    fn global_root(&self, domain: RootSignatureStage, slot: u16) -> Option<UserDataRoot> {
        match domain {
            RootSignatureStage::Graphics => self.graphics.user_data_roots.get(&slot).copied(),
            RootSignatureStage::Compute => self.compute.user_data_roots.get(&slot).copied(),
        }
    }

    /// Test/diagnostic seam: the translated graphics heap slices a draw emits.
    #[cfg(any(windows, test, target_os = "macos"))]
    #[doc(hidden)]
    pub fn staged_graphics_tables(&self) -> Result<Vec<DescriptorTableV3>, ProducerError> {
        self.staged_tables(RootSignatureStage::Graphics)
    }

    /// The global (last-writer) table for `slot`.
    fn global_table(&self, domain: RootSignatureStage, slot: u16) -> Option<&DescriptorTableV3> {
        match domain {
            RootSignatureStage::Graphics => self.graphics.tables.get(&(slot, slot)),
            RootSignatureStage::Compute => self.compute.tables.get(&(slot, slot)),
        }
    }

    fn staged_constants_commands(
        &self,
        domain: RootSignatureStage,
    ) -> Result<Option<Vec<RootConstantsV3>>, ProducerError> {
        use victory_metal::wire_v3::translated_heap_index;
        use victory_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        let (stages, constants, views) = match domain {
            RootSignatureStage::Graphics => (
                &self.graphics.stage_user_data,
                &self.graphics.constants,
                &self.graphics.views,
            ),
            RootSignatureStage::Compute => (
                &self.compute.stage_user_data,
                &self.compute.constants,
                &self.compute.views,
            ),
        };
        let Some(stages) = stages else {
            return Ok(None);
        };
        let mut commands = Vec::with_capacity(stages.len());
        for stage in stages.iter() {
            let stage_mask = stage.stage.mask();
            let len = stage.dwords as usize * 4;
            if len == 0 || len > MAX_ROOT_CONSTANT_BYTES_V3 {
                return Err(ProducerError::unsupported_opcode(
                    "translated USER_DATA block exceeds the wire limit",
                    OP_ROOT_CONSTANTS,
                ));
            }
            let mut bytes = vec![0u8; len];
            for entry in &stage.entries {
                let slot = u16::from(entry.slot);
                let root = self.root_for_stage(domain, slot, stage_mask);
                let value = match (entry.root, root) {
                    (RootType::Constants, None) => {
                        let start = entry.dword as usize * 4;
                        constants
                            .get(&slot)
                            .and_then(|block| block.get(start..start + 4))
                            .map_or(0, |word| {
                                u32::from_le_bytes(word.try_into().expect("four bytes"))
                            })
                    }
                    (RootType::Descriptor, Some(UserDataRoot::View(address)))
                        if entry.dword < 2 =>
                    {
                        (address >> (32 * entry.dword)) as u32
                    }
                    (RootType::Descriptor, Some(UserDataRoot::View(_)))
                        if entry.dword == ROOT_VIEW_OFFSET =>
                    {
                        // The heap slice already starts at the view's aligned
                        // offset, so the shader adds only the alignment
                        // residual. It used to add the whole in-allocation
                        // offset over a slice that began at 0; that slice's
                        // length was the end offset, which a 5.37 GB view made
                        // exceed the wire limit. The residual fits the dword by
                        // construction, so this never silently becomes 0.
                        match views.get(&slot) {
                            Some(view) => translated_view_slice(view)
                                .map_err(translated_view_range_refusal)?
                                .2,
                            None => 0,
                        }
                    }
                    (RootType::Descriptor, Some(UserDataRoot::View(_)))
                        if matches!(entry.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW) =>
                    {
                        translated_heap_index(entry.slot, stage.title_memory)
                    }
                    (RootType::Table, Some(UserDataRoot::Table { .. })) => {
                        self.table_for_stage(domain, slot, stage_mask)
                            .map_or(0, |table| {
                                let sampler = table.kind == DescriptorKind::Sampler;
                                let wide = self.translated_table_is_wide(domain, stages, slot);
                                translated_table_handle(entry.slot, stage.title_memory, sampler, wide)
                            })
                    }
                    _ => 0,
                };
                // Cycle 39C heap audit: the value the host writes into a
                // user-data dword that names a table or a root view, and the
                // heap index the emitted shader reads from it (`Table` values
                // are byte offsets: index = value >> 5; root-view values are
                // already indices). Off by default, bounded.
                #[cfg(all(windows, feature = "diagnostics"))]
                if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some()
                    && (entry.root == RootType::Table
                        || (entry.root == RootType::Descriptor
                            && matches!(entry.dword, ROOT_SRV_VIEW | ROOT_UAV_VIEW)))
                {
                    use std::sync::atomic::{AtomicU32, Ordering};
                    static LINES: AtomicU32 = AtomicU32::new(0);
                    if LINES.fetch_add(1, Ordering::Relaxed) < 32 {
                        let index = if entry.root == RootType::Table {
                            value >> 5
                        } else {
                            value
                        };
                        eprintln!(
                            "c39c constants root={:?} slot={} dword={} index={} \
                             value={:#x} title_memory={}",
                            entry.root, entry.slot, entry.dword, index, value, stage.title_memory,
                        );
                    }
                }
                let start = entry.index as usize * 4;
                let word =
                    bytes
                        .get_mut(start..start + 4)
                        .ok_or(ProducerError::unsupported_opcode(
                            "USER_DATA index exceeds its declaration",
                            OP_ROOT_CONSTANTS,
                        ))?;
                word.copy_from_slice(&value.to_le_bytes());
            }
            commands.push(RootConstantsV3 {
                slot: stage.stage as u16,
                bytes,
            });
        }
        Ok(Some(commands))
    }

    /// The wire commands that carry the stage's packed block.
    ///
    /// When the declared slots tile the block from dword 0 with no gap, the
    /// whole block is one `SetRootConstants` keyed by its lowest title slot:
    /// every dword of the parameter is then exactly what the title declared.
    /// Otherwise each written slot is carried at its own declared dword range
    /// (`base`, `base + dwords`), so a gap the title does not fill is never
    /// zeroed and the plan entry's `offset` is the exact dword the reference
    /// path writes. A declared-but-unwritten slot emits nothing: its plan
    /// entry would have no bytes to describe.
    fn constants_commands(&mut self, stage: RootSignatureStage) -> Vec<RootConstantsV3> {
        // Cycle 65 identity seam: a debug build can force the general builder
        // so one stream can be encoded through both paths and compared.
        #[cfg(debug_assertions)]
        if self.reference_constants {
            return self.constants_commands_general(stage);
        }
        match self.contiguous_constants_command(stage) {
            Some(commands) => commands,
            None => self.constants_commands_general(stage),
        }
    }

    /// Marks a stage's cached contiguous constants block stale.
    ///
    /// Every mutation of `constants`, `constants_layout`,
    /// `constants_declared` or `root_constant_blocks` calls this. Nothing else
    /// can change what the packed block contains.
    fn invalidate_packed_constants(&mut self, stage: RootSignatureStage) {
        let index = usize::from(stage == RootSignatureStage::Compute);
        self.packed_constants_epoch[index] = self.packed_constants_epoch[index].wrapping_add(1);
        self.packed_constants[index] = None;
    }

    /// The contiguous-layout fast path for [`Self::constants_commands`].
    ///
    /// Without a stated translated layout and without a declared
    /// USER_DATA_SPACE block, every written slot is placed end to end from
    /// dword zero ([`Self::constants_block`] ends up doing exactly that in
    /// ascending slot order). When the whole block fits one wire command, that
    /// command is the concatenation of the per-slot little-endian words keyed
    /// by the lowest slot. This skips the BTreeMap/BTreeSet and the sort the
    /// general path uses to prove the same result, and the packed bytes are
    /// cached until a constant-state mutation bumps the stage's epoch, so a
    /// draw that reopens a pass re-emits the same block with one copy instead
    /// of two map traversals and sixteen slice copies.
    ///
    /// `None` means the state is not the contiguous case, or the block does
    /// not fit one command; the caller then uses the general builder.
    fn contiguous_constants_command(
        &mut self,
        stage: RootSignatureStage,
    ) -> Option<Vec<RootConstantsV3>> {
        let index = usize::from(stage == RootSignatureStage::Compute);
        let graphics = stage == RootSignatureStage::Graphics;
        {
            let (constants, layout) = self.constants_state(stage);
            let declared = if graphics {
                self.graphics.constants_declared
            } else {
                self.compute.constants_declared
            };
            if !layout.is_empty() || declared || constants.is_empty() {
                return None;
            }
            // A declared block with no translated base joins the general block
            // at an offset this fast path cannot prove contiguous.
            if self.root_constant_blocks.keys().any(|(is_graphics, _, space)| {
                *is_graphics == graphics && *space == USER_DATA_SPACE as u16
            }) {
                return None;
            }
        }
        // The epoch is bumped by every mutation the packed bytes depend on, so
        // a matching entry is the exact block the build below would produce.
        let epoch = self.packed_constants_epoch[index];
        if let Some(cached) = &self.packed_constants[index] {
            if cached.epoch == epoch {
                return Some(vec![RootConstantsV3 {
                    slot: cached.slot,
                    bytes: cached.bytes.clone(),
                }]);
            }
        }
        let (slot, total) = {
            let (constants, _) = self.constants_state(stage);
            let mut total = 0usize;
            for block in constants.values() {
                if block.is_empty() || !block.len().is_multiple_of(4) {
                    return None;
                }
                total = total.checked_add(block.len())?;
            }
            if total == 0 || total > MAX_ROOT_CONSTANT_BYTES_V3 {
                return None;
            }
            let slot = *constants.keys().next().expect("a non-empty map has a key");
            (slot, total)
        };
        let mut bytes = Vec::with_capacity(total);
        {
            let (constants, _) = self.constants_state(stage);
            for block in constants.values() {
                bytes.extend_from_slice(block);
            }
        }
        self.packed_constants[index] = Some(PackedConstants {
            epoch,
            slot,
            bytes: bytes.clone(),
        });
        Some(vec![RootConstantsV3 { slot, bytes }])
    }

    fn constants_commands_general(&self, stage: RootSignatureStage) -> Vec<RootConstantsV3> {
        let block = self.constants_block(stage);
        if block.words.is_empty() {
            return Vec::new();
        }
        if block.fits_wire() && block.tiles_from_zero() {
            let slot = *block
                .entries
                .keys()
                .next()
                .expect("a non-empty block has an entry");
            return vec![RootConstantsV3 {
                slot,
                bytes: block.bytes(),
            }];
        }
        let mut commands = Vec::new();
        for (&slot, &(base, dwords)) in &block.entries {
            if self.written_constants(stage, slot) == 0 {
                continue;
            }
            let start = base as usize;
            let end = start.saturating_add(dwords as usize).min(block.words.len());
            if start >= end {
                continue;
            }
            let bytes: Vec<u8> = block.words[start..end]
                .iter()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect();
            commands.push(RootConstantsV3 { slot, bytes });
        }
        commands
    }

    fn record_root_argument(&mut self, argument: RootArgument) -> Result<(), ProducerError> {
        // A root argument is *state*, not an event: D3D12 has one binding per
        // `(root parameter, space, kind)` and a later `Set*Root*` call replaces
        // the earlier one. The plan used to append every call, so a title that
        // rebinds the same root parameter each draw filled the 256-entry plan
        // within a frame and every later bind was refused ("a root-argument plan
        // is already at its capacity": 6,632 refusals in Boot #168). Those
        // refusals then starved the compute root views and descriptor tables,
        // which is one of the reasons dispatches were refused downstream.
        //
        // The plan is therefore keyed by identity, not by call count:
        //
        // * a root view or a table is replaced in place (last write wins, which
        //   is the value the title expects);
        // * a constants block widens to the union of the ranges written, because
        //   a title that writes dwords `0..4` and then `4..8` describes `0..8`.
        //
        // Either way the plan is bounded by the root signature's real size
        // instead of by how often the title rebinds it.
        if let Err(error) = argument.validate() {
            return Err(refuse_root_argument(error));
        }
        if let Some(existing) = self.root_arguments.iter_mut().find(|existing| {
            existing.root_parameter == argument.root_parameter
                && existing.space == argument.space
                && existing.kind == argument.kind
        }) {
            if argument.kind == RootArgumentKind::Constants {
                let start = existing.offset.min(argument.offset);
                let end = existing
                    .offset
                    .saturating_add(existing.size)
                    .max(argument.offset.saturating_add(argument.size));
                existing.offset = start;
                existing.size = end.saturating_sub(start);
            } else {
                *existing = argument;
            }
            return Ok(());
        }
        if self.root_arguments.len() >= MAX_ROOT_ARGUMENTS {
            root_argument_census::note(root_argument_census::PLAN_FULL);
            return Err(ProducerError::unsupported(
                "a root-argument plan is already at its capacity",
            ));
        }
        self.root_arguments.push(argument);
        Ok(())
    }

    /// Drops one constants write by name when the bound stage declared a
    /// layout without this title slot.
    ///
    /// A stated layout is authoritative: the words have no provable dword in
    /// the packed block, so they are counted (`root_constants_dropped_undeclared`)
    /// and named once per `(stage, slot)` instead of being placed at a guessed
    /// dword or written past the block. The call still succeeds, exactly as an
    /// unread root argument does in D3D12; what the title cannot see is that no
    /// shader will read it. Without a stated layout (a caller that only
    /// declared a block size) the older placement keeps working, because then
    /// nothing contradicts the write.
    fn drop_undeclared_constants(
        &self,
        stage: RootSignatureStage,
        slot: u16,
        space: u16,
    ) -> bool {
        if space != USER_DATA_SPACE as u16 {
            return false;
        }
        let (layout, declared, emitted) = if stage == RootSignatureStage::Graphics {
            (
                &self.graphics.constants_layout,
                self.graphics.constants_declared,
                self.graphics.emitted_user_data_dwords,
            )
        } else {
            (
                &self.compute.constants_layout,
                self.compute.constants_declared,
                self.compute.emitted_user_data_dwords,
            )
        };
        if !declared || layout.contains_key(&slot) {
            return false;
        }
        root_constants_census::note(root_constants_census::DROPPED_UNDECLARED);
        // The emitted artifact may declare a block that still names no dword
        // range for this title slot. That is a *different* named drop from "the
        // stage declares no user-data block at all", and the counter says which
        // one happened without placing the words at a guessed dword.
        if emitted > 0 {
            root_constants_census::note(root_constants_census::DROPPED_WITH_BLOCK);
        }
        let reason = if emitted > 0 {
            "the emitted stage declares a user-data block but names no dword range for the title slot"
        } else {
            "the emitted stage declares no user-data block for the title slot"
        };
        use std::sync::LazyLock;
        // One named line per (stage, slot): a title that repeats the write on
        // every draw must not fill the log.
        static LOGGED: LazyLock<std::sync::Mutex<BTreeSet<(bool, u16)>>> =
            LazyLock::new(|| std::sync::Mutex::new(BTreeSet::new()));
        let mut logged = LOGGED
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if logged.len() < 64 && logged.insert((stage == RootSignatureStage::Graphics, slot)) {
            tracing::warn!(
                domain = if stage == RootSignatureStage::Graphics {
                    "graphics"
                } else {
                    "compute"
                },
                slot,
                emitted_user_data_dwords = emitted,
                reason,
                "root-constant write dropped undeclared"
            );
        }
        true
    }

    fn check_declared_block(
        &self,
        stage: RootSignatureStage,
        root_parameter: u16,
        space: u16,
        offset: u32,
        words: usize,
    ) -> Result<(), ProducerError> {
        let key = (
            stage == RootSignatureStage::Graphics,
            root_parameter,
            space,
        );
        let Some(&dwords) = self.root_constant_blocks.get(&key) else {
            return Ok(());
        };
        crate::native_metal::bindings::check_constant_block(
            root_parameter,
            space,
            offset,
            words,
            dwords,
        )
        .map_err(refuse_root_argument)
    }

    /// Whether a render pass is open (commands are inside it).
    pub fn has_open_pass(&self) -> bool {
        self.pass_open
    }

    /// Clears everything recorded without producing a submission.
    ///
    /// Used when a flush cannot finish: the remaining stream cannot become a
    /// submission, so [`MetalList::close`] counts it as dropped instead of
    /// carrying a half-encoded list. A single refused call does not come here:
    /// it drops on its own and the rest of the list still submits.
    pub fn abandon(&mut self) {
        self.commands.clear();
        self.finished.clear();
        self.part = 0;
        self.pass_open = false;
        self.pass.colors.clear();
        self.pass.depth_stencil = None;
        self.pending_clears.clear();
        self.emitted_compute_pipeline = None;
        self.emitted_mesh_pipeline = None;
        self.emitted_descriptor_heaps = None;
        self.root_arguments.clear();
        self.root_views.clear();
        self.root_views_logged.clear();
    }

    /// The pure capacity check: `extra` more commands must fit the current
    /// submission. It never splits and is the safety net for an accounting
    /// error inside an atomic group — the refusal stays named and counted.
    fn ensure_room(&self, extra: usize) -> Result<(), ProducerError> {
        let total = self.commands.len().saturating_add(extra);
        if total > MAX_COMMANDS_V3 {
            return Err(ProducerError::TooManyCommands(total));
        }
        Ok(())
    }

    /// Ensures room for `extra` more commands, sealing the current submission
    /// and starting a continuation when they do not fit.
    ///
    /// A split is only ever taken at a group boundary: callers build a whole
    /// atomic unit (a compute dispatch's preamble, a draw's state) and reserve
    /// for it up front, so a dispatch or draw can never land in a submission
    /// without the state it needs. An open render pass is closed into the
    /// sealed submission (its `EndRenderPass` stores the attachments) and
    /// reopened in the continuation with `LoadOp::Load`, so the split is
    /// invisible to the device (see [`Self::split_submission`]).
    ///
    /// Returns whether a split happened, so a caller that does not otherwise
    /// re-emit its encoder state (an indirect mesh dispatch) can restore it.
    ///
    /// A unit that does not fit even in an empty continuation is refused with
    /// [`ProducerError::TooManyCommands`], never truncated.
    fn make_room(&mut self, extra: usize) -> Result<bool, ProducerError> {
        // While a pass is open the sealed submission must still carry its
        // `EndRenderPass`; reserve that slot so the split can always close it.
        let reserve = usize::from(self.pass_open);
        if self
            .commands
            .len()
            .saturating_add(extra)
            .saturating_add(reserve)
            <= MAX_COMMANDS_V3
        {
            return Ok(false);
        }
        if self.commands.is_empty() {
            // Nothing to seal: the unit itself is larger than one submission.
            return Err(ProducerError::TooManyCommands(
                extra.saturating_add(reserve),
            ));
        }
        self.split_submission()?;
        let total = self
            .commands
            .len()
            .saturating_add(extra)
            .saturating_add(usize::from(self.pass_open));
        if total > MAX_COMMANDS_V3 {
            return Err(ProducerError::TooManyCommands(total));
        }
        Ok(true)
    }

    /// Seals the current submission and starts a continuation at a group
    /// boundary.
    ///
    /// The sealed submission keeps every command recorded so far, in order.
    /// The continuation re-emits the state a new command buffer needs so the
    /// split is invisible to the device:
    ///
    /// * the active descriptor heaps (list-wide state, ADR-064);
    /// * an open render pass is reopened with the same attachments and
    ///   `LoadOp::Load` — the sealed submission ended it with `EndRenderPass`,
    ///   whose store already committed the attachments, so loading them is
    ///   exactly the state a render pass that never split would observe;
    /// * every encoder-scoped "already emitted" flag is forgotten
    ///   (`emitted_compute_pipeline`, `emitted_mesh_pipeline`,
    ///   `emitted_descriptor_heaps`), and the graphics dirty set is set to
    ///   everything, so the next draw re-emits pipeline, viewport, scissor,
    ///   topology, vertex/index buffers, blend/stencil, root constants, root
    ///   views and descriptor tables;
    /// * the compute state is re-emitted by the next dispatch in full
    ///   (`begin_compute_dispatch`), because every compute segment is its own
    ///   encoder.
    fn split_submission(&mut self) -> Result<(), ProducerError> {
        debug_assert!(
            !self.commands.is_empty(),
            "only a non-empty recording can be split"
        );
        // The continuation's identity is decided before anything is sealed, so
        // an exhausted identity space refuses the split with the recording
        // still intact instead of half-sealed.
        let part = self.part;
        let next = part
            .checked_add(1)
            .ok_or(ProducerError::ListIdentitySpaceExhausted)?;
        let continuation = self.identity_for_part(next)?;
        let identity = self.identity_for_part(part)?;
        let reopen_pass = self.pass_open;
        // `make_room` reserved the `EndRenderPass` slot before calling here.
        self.close_pass()?;
        let commands = std::mem::take(&mut self.commands);
        let sealed = commands.len();
        self.finished.push(SubmissionV3 {
            sequence: UNASSIGNED_SEQUENCE,
            list: Some(identity),
            commands,
        });
        self.part = next;
        // One bounded line per split: a boot can count "one list, N
        // submissions" from the recorded list id and the part index, even
        // though the host sees a distinct identity per submission.
        tracing::debug!(
            list_id = self.identity.list_id,
            list_generation = self.identity.list_generation,
            part,
            continuations = next,
            continuation_list_id = continuation.list_id,
            commands = sealed,
            "native list streamed: a continuation was sealed"
        );
        // A submission is its own command buffer: encoder-scoped echoes start
        // empty and the next work re-states them.
        self.emitted_compute_pipeline = None;
        self.emitted_mesh_pipeline = None;
        self.emitted_descriptor_heaps = None;
        if let Some(heaps) = self.descriptor_heaps {
            self.commands.push(CommandV3::SetDescriptorHeaps(heaps));
            self.emitted_descriptor_heaps = Some(heaps);
        }
        if reopen_pass {
            self.commands
                .push(CommandV3::BeginRenderPass(BeginRenderPass {
                    colors: self.pass.colors.clone(),
                    depth_stencil: self.pass.depth_stencil,
                }));
            self.pass_open = true;
            self.dirty = GraphicsDirty::all(&self.graphics);
            self.emitted_mesh_pipeline = None;
        }
        Ok(())
    }

    /// Records one standalone command, sealing the current submission first
    /// when it does not fit. Never used for part of a multi-command group:
    /// those reserve and then push directly.
    fn emit(&mut self, command: CommandV3) -> Result<(), ProducerError> {
        self.make_room(1)?;
        self.commands.push(command);
        Ok(())
    }

    fn push(&mut self, command: CommandV3) -> Result<(), ProducerError> {
        self.ensure_room(1)?;
        self.commands.push(command);
        Ok(())
    }

    // ---------------------------------------------------------------- pass

    /// `OMSetRenderTargets`: records the pass's attachments.
    ///
    /// `BeginRenderPass` is emitted by the first draw, so clears and fixed
    /// function state recorded after this call fold into the pass. Re-binding
    /// the same attachments does not split an open pass; different
    /// attachments (or a different depth target) do.
    ///
    /// A clear recorded before this call for one of the attachments becomes
    /// that attachment's load action (see the module's clears section). A
    /// recorded set that never opened still owes its clears, so they are
    /// encoded before the new attachments replace it.
    ///
    /// An empty `colors` slice with no `depth` unbinds the targets and closes
    /// any open pass. An empty `colors` slice with a `depth` target is a
    /// depth-only pass (a shadow map or a Z pre-pass), which D3D12 titles bind
    /// routinely and the wire encodes as 0 colour + 1 depth attachment.
    pub fn set_render_targets(
        &mut self,
        colors: &[RenderTarget],
        depth: Option<DepthTarget>,
    ) -> Result<(), ProducerError> {
        if colors.len() > MAX_COLOR_ATTACHMENTS {
            return Err(ProducerError::TooManyColorAttachments(colors.len()));
        }
        for color in colors {
            ResourceId::new(color.resource.allocation_id, color.resource.generation)?;
        }
        if let Some(depth) = depth {
            ResourceId::new(depth.resource.allocation_id, depth.resource.generation)?;
        }

        let mut next: Vec<ColorAttachment> = colors.iter().map(RenderTarget::attachment).collect();
        let mut next_depth = depth.map(|depth| depth.attachment());

        if self.pass_open {
            if !same_attachments(
                &self.pass.colors,
                &next,
                &self.pass.depth_stencil,
                &next_depth,
            ) {
                self.close_pass_split()?;
            } else {
                // Same render targets: the pass continues. Its load/store
                // actions were latched when it opened.
                return Ok(());
            }
        } else {
            // The recorded set is about to be replaced. A clear it carries and
            // never executed still has to happen.
            self.materialize_latent_clear()?;
        }

        self.apply_pending_clears(&mut next, &mut next_depth);
        self.pass.colors = next;
        self.pass.depth_stencil = next_depth;
        Ok(())
    }

    /// Alias of [`set_render_targets`](Self::set_render_targets) named after
    /// the D3D12 call it derives from.
    pub fn begin_render_pass(
        &mut self,
        colors: &[RenderTarget],
        depth: Option<DepthTarget>,
    ) -> Result<(), ProducerError> {
        self.set_render_targets(colors, depth)
    }

    /// Closes the active render pass, if one is open.
    pub fn end_render_pass(&mut self) -> Result<(), ProducerError> {
        self.close_pass_split()
    }

    /// Closes the pass for a point that must start a new encoder, reserving the
    /// `EndRenderPass` slot (and splitting the recording when a pass is open at
    /// the boundary) instead of refusing the frame.
    fn close_pass_split(&mut self) -> Result<(), ProducerError> {
        self.make_room(0)?;
        self.close_pass()
    }

    fn close_pass(&mut self) -> Result<(), ProducerError> {
        if !self.pass_open {
            return Ok(());
        }
        self.push(CommandV3::EndRenderPass)?;
        self.pass_open = false;
        // The render encoder is finished. Whatever follows is a new encoder,
        // so the next graphics work re-draws its state... and the next compute
        // segment must select its pipeline again: the host's compute segment
        // starts with no pipeline (and therefore no translated root-signature
        // ABI) unless `SetComputePipeline` is in it.
        self.emitted_compute_pipeline = None;
        self.emitted_mesh_pipeline = None;
        // The pass stored its attachments. A later pass over the same set loads
        // them instead of repeating the clear its load action already applied.
        for color in &mut self.pass.colors {
            color.load = LoadOp::Load;
        }
        if let Some(depth) = &mut self.pass.depth_stencil {
            depth.depth_load = LoadOp::Load;
            depth.stencil_load = LoadOp::Load;
        }
        Ok(())
    }

    /// `ClearRenderTargetView`: clears `target`, whether or not it is bound.
    ///
    /// A target already recorded for the pass folds the clear into that pass's
    /// load action. A clear inside an open pass closes it and is encoded as its
    /// own pass (see the module's clears section). A target that is not
    /// recorded at all is remembered until a bind applies it or the stream
    /// reaches a point where it is encoded as a standalone clear pass.
    pub fn clear_render_target(
        &mut self,
        target: ResourceId,
        clear_color: [f32; 4],
    ) -> Result<(), ProducerError> {
        self.clear_render_target_view(target, 0, clear_color)
    }

    /// Clears a target through the effective DXGI format of its RTV descriptor.
    pub fn clear_render_target_view(
        &mut self,
        target: ResourceId,
        view_format: u32,
        clear_color: [f32; 4],
    ) -> Result<(), ProducerError> {
        let subresource = self.recorded_subresource(target);
        self.clear_render_target_subresource(target, subresource, view_format, clear_color)
    }

    pub(crate) fn clear_render_target_subresource(
        &mut self,
        target: ResourceId,
        subresource: (u16, u16),
        view_format: u32,
        clear_color: [f32; 4],
    ) -> Result<(), ProducerError> {
        ResourceId::new(target.allocation_id, target.generation)?;
        let clear_color = clear_color.map(f64::from);
        let bound = self.pass.colors.iter().position(|color| {
            color.allocation_id == target.allocation_id
                && color.generation == target.generation
                && (color.mip_level, color.slice) == subresource
                && (view_format == 0 || view_format == color.view_format)
        });
        match bound {
            Some(index) if self.pass_open => {
                // The target is an attachment of the pass that is already
                // recording: close it, encode the clear, and let the next draw
                // reopen the same attachments with `LoadOp::Load`.
                let format = self.pass.colors[index].view_format;
                self.close_pass_split()?;
                self.push_color_clear_pass(target, subresource, format, clear_color)
            }
            Some(index) => {
                let color = &mut self.pass.colors[index];
                color.load = LoadOp::Clear;
                color.store = StoreOp::Store;
                color.clear_color = clear_color;
                Ok(())
            }
            None => {
                if self.pass_open {
                    self.close_pass_split()?;
                }
                self.materialize_latent_clear()?;
                self.record_pending_color(target, subresource, view_format, clear_color);
                Ok(())
            }
        }
    }

    /// `ClearDepthStencilView`: clears the depth and/or stencil plane of
    /// `target`, whether or not it is bound.
    ///
    /// `clear_depth` and `clear_stencil` follow the D3D12 clear flags. A target
    /// that is the recorded depth attachment folds the clear into the pass's
    /// load actions; a clear inside an open pass closes it and is encoded as
    /// its own pass; any other target is remembered and applied on bind or
    /// encoded later. A clear encoded later with no colour attachment is its
    /// own depth-only pass.
    pub fn clear_depth_stencil(
        &mut self,
        target: ResourceId,
        clear_depth: bool,
        depth: f32,
        clear_stencil: bool,
        stencil: u8,
    ) -> Result<(), ProducerError> {
        let subresource = self.recorded_subresource(target);
        self.clear_depth_stencil_subresource(
            target,
            subresource,
            clear_depth,
            depth,
            clear_stencil,
            stencil,
        )
    }

    pub(crate) fn clear_depth_stencil_subresource(
        &mut self,
        target: ResourceId,
        subresource: (u16, u16),
        clear_depth: bool,
        depth: f32,
        clear_stencil: bool,
        stencil: u8,
    ) -> Result<(), ProducerError> {
        if !clear_depth && !clear_stencil {
            return Ok(());
        }
        ResourceId::new(target.allocation_id, target.generation)?;
        let bound = self.pass.depth_stencil.is_some_and(|attachment| {
            attachment.allocation_id == target.allocation_id
                && attachment.generation == target.generation
                && (attachment.mip_level, attachment.slice) == subresource
        });
        if bound && !self.pass_open {
            let attachment = self
                .pass
                .depth_stencil
                .as_mut()
                .expect("the target is the recorded depth attachment");
            if clear_depth {
                attachment.depth_load = LoadOp::Clear;
                attachment.depth_store = StoreOp::Store;
                attachment.clear_depth = depth;
            }
            if clear_stencil {
                attachment.stencil_load = LoadOp::Clear;
                attachment.stencil_store = StoreOp::Store;
                attachment.clear_stencil = u32::from(stencil);
            }
            return Ok(());
        }
        if bound {
            self.close_pass_split()?;
            return self.push_depth_clear_pass(
                target,
                subresource,
                clear_depth.then_some(depth),
                clear_stencil.then_some(u32::from(stencil)),
            );
        }
        if self.pass_open {
            self.close_pass_split()?;
        }
        self.record_pending_depth(
            target,
            subresource,
            clear_depth.then_some(depth),
            clear_stencil.then_some(u32::from(stencil)),
        );
        Ok(())
    }

    // ------------------------------------------------------- fixed state

    /// `RSSetViewports` for the single viewport the wire expresses.
    pub fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        near: f32,
        far: f32,
    ) -> Result<(), ProducerError> {
        if !(x.is_finite() && y.is_finite() && width.is_finite() && height.is_finite()) {
            return Err(ProducerError::unsupported_opcode(
                "RSSetViewports: non-finite viewport",
                OP_SET_VIEWPORT,
            ));
        }
        if width <= 0.0 || height <= 0.0 {
            return Err(ProducerError::unsupported_opcode(
                "RSSetViewports: empty viewport",
                OP_SET_VIEWPORT,
            ));
        }
        self.graphics.viewport = Some(Viewport {
            x: f64::from(x),
            y: f64::from(y),
            width: f64::from(width),
            height: f64::from(height),
            near: f64::from(near),
            far: f64::from(far),
        });
        self.dirty.viewport = true;
        Ok(())
    }

    /// `RSSetScissorRects` for the single rectangle the wire expresses.
    pub fn set_scissor_edges(
        &mut self,
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    ) -> Result<(), ProducerError> {
        if left < 0 || top < 0 || right <= left || bottom <= top {
            return Err(ProducerError::unsupported_opcode(
                "RSSetScissorRects: rectangle the wire cannot express",
                OP_SET_SCISSOR,
            ));
        }
        self.graphics.scissor = Some(ScissorRect {
            x: left as u32,
            y: top as u32,
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        });
        self.dirty.scissor = true;
        Ok(())
    }

    /// `OMSetBlendFactor`: records the blend constant for the next draw.
    ///
    /// Graphics-only state: the value is lowered by
    /// `flush_graphics_state` inside the open
    /// render pass, so it never appears in a compute dispatch's preamble. A
    /// draw already in flight is unaffected, exactly as D3D12 records it.
    pub fn set_blend_factor(&mut self, factor: [f32; 4]) -> Result<(), ProducerError> {
        if !factor.iter().all(|component| component.is_finite()) {
            return Err(ProducerError::unsupported_opcode(
                "OMSetBlendFactor: non-finite factor",
                OP_SET_BLEND_FACTOR,
            ));
        }
        self.graphics.blend_factor = Some(factor);
        self.dirty.blend_factor = true;
        Ok(())
    }

    /// The last `OMSetBlendFactor` value, when the title set one.
    pub fn blend_factor(&self) -> Option<[f32; 4]> {
        self.graphics.blend_factor
    }

    /// `OMSetStencilRef`: records the stencil reference for the next draw.
    ///
    /// Graphics-only state, emitted like the blend factor inside the pass.
    pub fn set_stencil_ref(&mut self, reference: u32) -> Result<(), ProducerError> {
        self.graphics.stencil_ref = Some(reference);
        self.dirty.stencil_ref = true;
        Ok(())
    }

    /// The last `OMSetStencilRef` value, when the title set one.
    pub fn stencil_ref(&self) -> Option<u32> {
        self.graphics.stencil_ref
    }

    /// `IASetPrimitiveTopology` with a D3D12 topology number.
    ///
    /// Every D3D12 value is accepted: the five Wire v3 topologies are recorded
    /// as before, `UNDEFINED` leaves the recorded topology alone, and the
    /// non-expressible values (adjacency, patch lists, reserved gaps) are
    /// counted hints rather than a refusal of the whole list.
    pub fn set_topology_value(&mut self, topology: u32) -> Result<(), ProducerError> {
        // ADR-065: a bounded per-value census, so a boot names the real rect
        // list (17) instead of folding it into one hint total.
        crate::native_metal::state::topology_census::note(topology);
        match primitive_topology(topology)? {
            TopologyChange::Map(topology) => self.set_topology(topology),
            TopologyChange::Undefined => {
                hint_census::note(hint_census::TOPOLOGY_UNDEFINED);
                Ok(())
            }
            TopologyChange::Named(_) => {
                hint_census::note(hint_census::TOPOLOGY_HINTS);
                Ok(())
            }
        }
    }

    /// `SetPixelShaderDepthOrder`: a hint Wire v3 carries no command for.
    ///
    /// The value is recorded so a later read sees what the title set, and the
    /// call is counted; it never refuses and never drops a draw.
    pub fn set_pixel_shader_depth_order(&mut self, order: u32) -> Result<(), ProducerError> {
        self.graphics.pixel_shader_depth_order = Some(order);
        hint_census::note(hint_census::DEPTH_ORDER_HINTS);
        Ok(())
    }

    /// The last `SetPixelShaderDepthOrder` value, when the title set one.
    pub fn pixel_shader_depth_order(&self) -> Option<u32> {
        self.graphics.pixel_shader_depth_order
    }

    /// `SetShadingRate`: a hint Wire v3 carries no command for.
    ///
    /// Recorded and counted like [`set_pixel_shader_depth_order`], never a
    /// refusal.
    pub fn set_shading_rate(&mut self, flags: u32) -> Result<(), ProducerError> {
        self.graphics.shading_rate = Some(flags);
        hint_census::note(hint_census::SHADING_RATE_HINTS);
        Ok(())
    }

    /// The last `SetShadingRate` value, when the title set one.
    pub fn shading_rate(&self) -> Option<u32> {
        self.graphics.shading_rate
    }

    /// `IASetPrimitiveTopology` with a version 3 topology.
    pub fn set_topology(&mut self, topology: PrimitiveTopology) -> Result<(), ProducerError> {
        self.graphics.topology = Some(topology);
        self.dirty.topology = true;
        Ok(())
    }

    /// `SetPipelineState` named a PSO the native host refused to register.
    ///
    /// The stage's previous pipeline is cleared, so the next draw or dispatch
    /// is refused by name (and counted) instead of running with an id the host
    /// does not have. An explicitly chosen compute threadgroup size survives
    /// (the title set it independently of the PSO); a size this producer
    /// applied automatically for the previous PSO does not.
    ///
    /// The compute stage keeps a distinct, countable fail-safe
    /// ([`ComputeState::pipeline_refused`]) instead of collapsing into the same
    /// state as "the title never bound a compute PSO": Boot #168 could not tell
    /// those apart, and 132,330 dispatches were refused without a reason.
    pub fn set_pipeline_refused(&mut self, stage: RefusedStage) {
        match stage {
            RefusedStage::Compute => {
                self.compute.pipeline = None;
                self.compute.pipeline_refused = true;
                self.compute.pipeline_refusal_operation = None;
                self.compute.placeholder = false;
                // An explicit refused bind replaces any carried binding.
                self.compute.carried = false;
                if self.compute.local_size_auto {
                    self.compute.local_size = None;
                    self.compute.local_size_auto = false;
                }
            }
            RefusedStage::Graphics => self.graphics.pipeline = None,
            RefusedStage::Mesh => {
                self.mesh_pipeline = None;
                // A mesh bind also clears the host's graphics selection; a
                // following draw must not reuse the id either.
                self.graphics.pipeline = None;
            }
        }
    }

    /// `SetPipelineState` on a compute PSO the host refused to register, with
    /// the named class of that refusal.
    ///
    /// This is [`set_pipeline_refused`](Self::set_pipeline_refused)'s compute
    /// arm plus the reason: a following `Dispatch` or `ExecuteIndirect` has no
    /// pipeline and reports `operation`, so the drop census names the
    /// translation/host failure instead of a bare `missing_pipeline`.
    pub fn set_compute_pipeline_refused(&mut self, operation: &'static str) {
        self.set_pipeline_refused(RefusedStage::Compute);
        self.compute.pipeline_refusal_operation = Some(operation);
    }

    /// `SetPipelineState` on a compute PSO whose own program the host cannot
    /// express: bind the pre-registered no-op placeholder.
    ///
    /// The id is a pipeline the host actually made, so no command names an
    /// unregistered id and the title sees a successful bind. Every dispatch to
    /// it is counted as a no-op ([`dispatch`](Self::dispatch)); none is encoded
    /// and none claims the title's work ran. The threadgroup size the title may
    /// have set is kept: it belongs to the title's dispatch, not to this
    /// pipeline.
    pub fn set_compute_placeholder(&mut self, pipeline_id: u64) {
        self.compute.pipeline = Some(pipeline_id);
        self.compute.pipeline_refused = false;
        self.compute.pipeline_refusal_operation = None;
        self.compute.placeholder = true;
        // An explicit placeholder bind replaces any carried binding.
        self.compute.carried = false;
        crate::native_metal::overlap::note_pipeline_bind("compute", pipeline_id);
    }

    /// `SetPipelineState(NULL)`: no stage has a pipeline until the title binds
    /// one. An explicitly chosen compute threadgroup size survives, as it does
    /// through [`set_pipeline_refused`](Self::set_pipeline_refused).
    pub fn clear_pipeline_state(&mut self) {
        self.graphics.pipeline = None;
        self.mesh_pipeline = None;
        self.compute.pipeline = None;
        self.compute.pipeline_refused = false;
        self.compute.pipeline_refusal_operation = None;
        self.compute.placeholder = false;
        // `SetPipelineState(NULL)` clears the stage; a later reset has nothing
        // to carry.
        self.compute.carried = false;
        if self.compute.local_size_auto {
            self.compute.local_size = None;
            self.compute.local_size_auto = false;
        }
    }

    /// `SetPipelineState`: the stage is chosen by the first draw or dispatch
    /// that uses it, as in D3D12.
    pub fn set_pipeline(&mut self, pipeline_id: u64) -> Result<(), ProducerError> {
        if pipeline_id == 0 {
            return Err(ProducerError::InvalidResource {
                operation: "SetPipelineState",
            });
        }
        self.graphics.pipeline = Some(pipeline_id);
        self.dirty.pipeline = true;
        crate::native_metal::overlap::note_pipeline_bind("graphics", pipeline_id);
        Ok(())
    }

    /// The graphics pipeline the next draw uses, when one is bound (read-only;
    /// audit diagnostics only).
    pub(crate) const fn graphics_pipeline(&self) -> Option<u64> {
        self.graphics.pipeline
    }

    /// `IASetVertexBuffers`: binds `views` from `start_slot`.
    pub fn set_vertex_buffers_at(
        &mut self,
        start_slot: u32,
        views: &[VertexBufferView],
    ) -> Result<(), ProducerError> {
        let start = usize::try_from(start_slot).map_err(|_| ProducerError::InvalidResource {
            operation: "IASetVertexBuffers",
        })?;
        if start
            .checked_add(views.len())
            .is_none_or(|end| end > MAX_VERTEX_SLOTS)
        {
            return Err(ProducerError::InvalidResource {
                operation: "IASetVertexBuffers",
            });
        }
        for view in views {
            if view.size == 0 || view.stride == 0 {
                return Err(ProducerError::unsupported_opcode(
                    "IASetVertexBuffers: empty buffer or stride",
                    OP_SET_VERTEX_BUFFERS,
                ));
            }
            ResourceId::from_guest_address(view.address)?;
        }
        for (offset, view) in views.iter().enumerate() {
            self.graphics.vertex_buffers[start + offset] = Some(VertexBuffer {
                allocation_id: view.address,
                generation: 1,
                offset: 0,
                stride: view.stride,
                length: u64::from(view.size),
            });
        }
        self.dirty.vertex_buffers = true;
        Ok(())
    }

    /// `IASetVertexBuffers` with null views: unbinds the slots.
    ///
    /// The wire has no unbind, so a clear before the pass opens simply drops
    /// the slots; a clear inside a pass is refused rather than silently
    /// leaving the old buffer bound.
    pub fn clear_vertex_buffers(
        &mut self,
        start_slot: u32,
        count: u32,
    ) -> Result<(), ProducerError> {
        let start = usize::try_from(start_slot).map_err(|_| ProducerError::InvalidResource {
            operation: "IASetVertexBuffers(null)",
        })?;
        let count = usize::try_from(count).map_err(|_| ProducerError::InvalidResource {
            operation: "IASetVertexBuffers(null)",
        })?;
        if start.saturating_add(count) > MAX_VERTEX_SLOTS {
            return Err(ProducerError::unsupported_opcode(
                "IASetVertexBuffers(null): slot out of range",
                OP_SET_VERTEX_BUFFERS,
            ));
        }
        if self.pass_open {
            return Err(ProducerError::unsupported_opcode(
                "IASetVertexBuffers(null) inside a recorded pass",
                OP_SET_VERTEX_BUFFERS,
            ));
        }
        for slot in &mut self.graphics.vertex_buffers[start..start + count] {
            *slot = None;
        }
        self.dirty.vertex_buffers = true;
        Ok(())
    }

    /// `IASetVertexBuffers` with views already resolved to wire bindings.
    ///
    /// The guest resolves each title view's GPU address through the
    /// `GuestRangeResolver` seam (allocation id, generation, exact in-page
    /// offset) and requires the host to have registered that allocation, so the
    /// host's `binding_within_allocation` check is satisfied at execution. The
    /// allocation id is never the address: an unregistered or unresolved range
    /// is refused before anything is recorded.
    pub fn set_vertex_buffers_bound(
        &mut self,
        start_slot: u32,
        views: &[VertexBuffer],
    ) -> Result<(), ProducerError> {
        let start = usize::try_from(start_slot).map_err(|_| ProducerError::InvalidResource {
            operation: "IASetVertexBuffers",
        })?;
        if start
            .checked_add(views.len())
            .is_none_or(|end| end > MAX_VERTEX_SLOTS)
        {
            return Err(ProducerError::InvalidResource {
                operation: "IASetVertexBuffers",
            });
        }
        for view in views {
            if view.length == 0 || view.stride == 0 {
                return Err(ProducerError::unsupported_opcode(
                    "IASetVertexBuffers: empty buffer or stride",
                    OP_SET_VERTEX_BUFFERS,
                ));
            }
            ResourceId::new(view.allocation_id, view.generation)?;
        }
        for (offset, view) in views.iter().enumerate() {
            self.graphics.vertex_buffers[start + offset] = Some(*view);
        }
        self.dirty.vertex_buffers = true;
        Ok(())
    }

    /// `IASetIndexBuffer` with a view already resolved to a wire binding.
    pub fn set_index_buffer_bound(
        &mut self,
        binding: IndexBufferBinding,
    ) -> Result<(), ProducerError> {
        if binding.length == 0 {
            return Err(ProducerError::unsupported_opcode(
                "IASetIndexBuffer: empty buffer",
                OP_SET_INDEX_BUFFER,
            ));
        }
        ResourceId::new(binding.allocation_id, binding.generation)?;
        self.graphics.index = Some(binding);
        self.dirty.index = true;
        Ok(())
    }

    /// `IASetIndexBuffer(null)`.
    ///
    /// D3D12 clears the index-buffer *view*, but the title's state block keeps
    /// using the last non-null binding: after nulling the view it issues
    /// `DrawIndexed` and expects the previously bound buffer to be read. The
    /// producer therefore remembers the last binding instead of dropping it,
    /// and emits no wire command (Wire v3 has no unbind). A draw is refused by
    /// name only when no index buffer was ever bound in this list, which is the
    /// one case where there is genuinely nothing to read. The call is counted
    /// as [`hint_census::DRAW_LIST_INDEX_UNBIND`].
    pub fn unbind_index_buffer(&mut self) -> Result<(), ProducerError> {
        // Keep `self.graphics.index`: a null view is not a buffer release. The
        // binding was already emitted for the current pass (or is re-emitted
        // when the next pass opens), so a following `DrawIndexed` reads it.
        hint_census::note(hint_census::DRAW_LIST_INDEX_UNBIND);
        Ok(())
    }

    /// `IASetIndexBuffer`.
    pub fn set_index_buffer_at(
        &mut self,
        address: u64,
        size: u32,
        format: u32,
    ) -> Result<(), ProducerError> {
        if size == 0 {
            return Err(ProducerError::unsupported_opcode(
                "IASetIndexBuffer: empty buffer",
                OP_SET_INDEX_BUFFER,
            ));
        }
        ResourceId::from_guest_address(address)?;
        self.graphics.index = Some(IndexBufferBinding {
            allocation_id: address,
            generation: 1,
            offset: 0,
            length: u64::from(size),
            format: index_format(format)?,
        });
        self.dirty.index = true;
        Ok(())
    }

    /// `SetGraphicsRoot32BitConstants`: merges the words into the slot.
    ///
    /// The translated graphics root signature puts per-stage user data in
    /// [`USER_DATA_SPACE`](victory_shader::emit::USER_DATA_SPACE); the call
    /// keeps its existing slot behaviour and records that space with it.
    pub fn set_graphics_root_constants(
        &mut self,
        slot: u32,
        values: &[u32],
        offset: u32,
    ) -> Result<(), ProducerError> {
        self.set_graphics_root_constants_at(
            slot,
            victory_shader::emit::USER_DATA_SPACE as u16,
            values,
            offset,
        )
    }

    /// `SetGraphicsRoot32BitConstants` in an explicit register space.
    ///
    /// The space is the one the translated root signature binds the block in.
    /// It is recorded with the argument and checked against any block a
    /// pipeline declared; the wire command itself keeps the title's slot
    /// exactly as before.
    pub fn set_graphics_root_constants_at(
        &mut self,
        slot: u32,
        space: u16,
        values: &[u32],
        offset: u32,
    ) -> Result<(), ProducerError> {
        let slot_u16 = u16::try_from(slot).map_err(|_| {
            ProducerError::unsupported_opcode(
                "SetGraphicsRoot32BitConstants: slot out of range",
                OP_ROOT_CONSTANTS,
            )
        })?;
        if self.graphics.stage_user_data.is_none()
            && self.drop_undeclared_constants(RootSignatureStage::Graphics, slot_u16, space)
        {
            return Ok(());
        }
        self.check_declared_block(
            RootSignatureStage::Graphics,
            slot_u16,
            space,
            offset,
            values.len(),
        )?;
        let merge = merge_constants(&self.graphics.constants, slot, values, offset)?;
        self.graphics.constants.insert(slot_u16, merge);
        self.invalidate_packed_constants(RootSignatureStage::Graphics);
        self.graphics.user_data_roots.remove(&slot_u16);
        self.dirty.user_data = true;
        self.dirty.constants.insert(slot_u16);
        if self.graphics.stage_user_data.is_none() {
            let argument = RootArgument::constants(slot_u16, space, offset, values.len())
                .map_err(refuse_root_argument)?;
            self.record_root_argument(argument)?;
        }
        if space == USER_DATA_SPACE as u16 {
            root_constants_census::note(root_constants_census::APPLIED);
            note_constant_words(values);
        }
        Ok(())
    }

    /// `SetComputeRoot32BitConstants`: merges the words into the slot.
    ///
    /// Root constants are inline root arguments, not buffer bindings: they are
    /// emitted before every dispatch so each compute segment carries them.
    pub fn set_compute_root_constants(
        &mut self,
        slot: u32,
        values: &[u32],
        offset: u32,
    ) -> Result<(), ProducerError> {
        self.set_compute_root_constants_at(
            slot,
            victory_shader::emit::USER_DATA_SPACE as u16,
            values,
            offset,
        )
    }

    /// `SetComputeRoot32BitConstants` in an explicit register space.
    pub fn set_compute_root_constants_at(
        &mut self,
        slot: u32,
        space: u16,
        values: &[u32],
        offset: u32,
    ) -> Result<(), ProducerError> {
        let slot_u16 = u16::try_from(slot).map_err(|_| {
            ProducerError::unsupported_opcode(
                "SetComputeRoot32BitConstants: slot out of range",
                OP_ROOT_CONSTANTS,
            )
        })?;
        if self.drop_undeclared_constants(RootSignatureStage::Compute, slot_u16, space) {
            return Ok(());
        }
        self.check_declared_block(
            RootSignatureStage::Compute,
            slot_u16,
            space,
            offset,
            values.len(),
        )?;
        let merge = merge_constants(&self.compute.constants, slot, values, offset)?;
        self.compute.constants.insert(slot_u16, merge);
        self.invalidate_packed_constants(RootSignatureStage::Compute);
        self.compute.user_data_roots.remove(&slot_u16);
        if self.compute.stage_user_data.is_none() {
            let argument = RootArgument::constants(slot_u16, space, offset, values.len())
                .map_err(refuse_root_argument)?;
            self.record_root_argument(argument)?;
        }
        if space == USER_DATA_SPACE as u16 {
            root_constants_census::note(root_constants_census::APPLIED);
            note_constant_words(values);
        }
        Ok(())
    }

    /// A compute root CBV/SRV/UAV (already resolved to an allocation).
    ///
    /// The guest call names only a GPU virtual address; `list.rs` resolves it
    /// through the `GuestRangeResolver`, pins the backing and refuses an
    /// unresolved or unregistered allocation before this call. A view at slot
    /// `i` is Metal `[[buffer(i)]]`, matching the backend's graphics
    /// convention.
    pub fn set_compute_root_buffer_view(
        &mut self,
        view: RootBufferView,
    ) -> Result<(), ProducerError> {
        self.set_compute_root_buffer_view_at(
            view,
            victory_shader::emit::ROOT_CBV_SPACE as u16,
        )
    }

    /// A compute root view in an explicit register space.
    pub fn set_compute_root_buffer_view_at(
        &mut self,
        view: RootBufferView,
        space: u16,
    ) -> Result<(), ProducerError> {
        ResourceId::new(view.allocation_id, view.generation)?;
        if view.length == 0 {
            return Err(ProducerError::unsupported_opcode(
                "SetComputeRoot*View: empty range",
                OP_SET_ROOT_BUFFER_VIEW,
            ));
        }
        if view.length > MAX_RESOURCE_LEN {
            crate::native_metal::telemetry::note_named_refusal(
                "a root view's length exceeds the wire binding limit",
            );
            return Err(ProducerError::unsupported_opcode(
                "SetComputeRoot*View: range length exceeds the wire binding limit",
                OP_SET_ROOT_BUFFER_VIEW,
            ));
        }
        self.record_root_argument(RootArgument::root_view(view.slot, space, view.length as u32))?;
        self.compute.unavailable_views.remove(&view.slot);
        self.compute.views.insert(view.slot, view);
        self.note_bound_root_view(RootSignatureStage::Compute, &view, view.length as u32);
        Ok(())
    }

    /// Records a failed void root-view setter. A dispatch that consumes this
    /// slot must fail, even if an earlier setter left a valid view there.
    #[cfg(any(windows, test))]
    pub(crate) fn set_unavailable_compute_view(&mut self, slot: u16, error: ProducerError) {
        self.compute.views.remove(&slot);
        self.compute.user_data_roots.remove(&slot);
        self.compute.stage_roots.remove(&slot);
        if self.compute.constants.remove(&slot).is_some() {
            self.invalidate_packed_constants(RootSignatureStage::Compute);
        }
        self.compute.unavailable_views.insert(slot, error);
    }

    fn validate_compute_views(&self) -> Result<(), ProducerError> {
        let stages = self.compute.stage_user_data.as_deref();
        for (&slot, error) in &self.compute.unavailable_views {
            if stages.is_none_or(|stages| {
                stages.iter().any(|stage| {
                    stage.entries.iter().any(|entry| {
                        entry.root == RootType::Descriptor && u16::from(entry.slot) == slot
                    })
                })
            }) {
                return Err(error.clone());
            }
        }
        Ok(())
    }

    /// A compute descriptor table (already resolved to buffer ranges).
    /// `SetDescriptorHeaps`: records the active CBV_SRV_UAV and sampler heaps
    /// and emits the Wire v3 command the host uses for heap identity (ADR-064).
    ///
    /// The guest stays authoritative for table contents: later table binds
    /// enumerate from these heaps and emit already-resolved entries. A bind
    /// recorded inside an open pass splits the pass so the heap command is a
    /// list-state command outside it, as D3D12 intends.
    ///
    /// This is list-wide state, not encoder state, so it is emitted **once per
    /// change**: a repeated call with the heaps already on the wire records the
    /// call and emits nothing, which keeps a title that re-binds the same heaps
    /// every pass from flooding — and, because a list-wide command is the only
    /// command that may legally sit immediately before a compute dispatch,
    /// from widening a compute dispatch's preamble. `flush` forgets what the
    /// last submission emitted, so every submission still states its heaps
    /// before the work that uses them instead of relying on an earlier one.
    pub fn set_descriptor_heaps(
        &mut self,
        heaps: DescriptorHeapsV3,
    ) -> Result<(), ProducerError> {
        if self.emitted_descriptor_heaps == Some(heaps) {
            self.descriptor_heaps = Some(heaps);
            return Ok(());
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        // Cycle 39C heap audit: the guest GPU handle base each bound heap
        // indexes from. Off by default, bounded, geometry only.
        #[cfg(all(windows, feature = "diagnostics"))]
        if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some() {
            use std::sync::atomic::{AtomicU32, Ordering};
            static LINES: AtomicU32 = AtomicU32::new(0);
            for (kind, heap) in [
                ("cbv_srv_uav", heaps.cbv_srv_uav),
                ("sampler", heaps.sampler),
            ] {
                let Some(heap) = heap else { continue };
                if LINES.fetch_add(1, Ordering::Relaxed) >= 16 {
                    break;
                }
                eprintln!(
                    "c39c heap kind={kind} gpu_base={:#x} stride={} count={} \
                     allocation_id={:#x} generation={} offset={:#x} active={}",
                    heap.gpu_base,
                    heap.stride,
                    heap.count,
                    heap.allocation_id,
                    heap.generation,
                    heap.offset,
                    heap.active,
                );
            }
        }
        self.emit(CommandV3::SetDescriptorHeaps(heaps))?;
        self.descriptor_heaps = Some(heaps);
        self.emitted_descriptor_heaps = Some(heaps);
        Ok(())
    }

    /// The active descriptor heaps, once this list has bound any.
    ///
    /// `None` means the list never called `SetDescriptorHeaps`, so table
    /// enumeration keeps the live-slot registry fallback.
    pub const fn descriptor_heaps(&self) -> Option<&DescriptorHeapsV3> {
        self.descriptor_heaps.as_ref()
    }

    /// `SetComputeRootDescriptorTable(root parameter, base descriptor)`.
    pub fn set_compute_descriptor_table(
        &mut self,
        table: DescriptorTableV3,
    ) -> Result<(), ProducerError> {
        let space = if table.kind == DescriptorKind::Sampler {
            victory_shader::emit::SAMPLER_SPACE as u16
        } else {
            victory_shader::emit::ROOT_CBV_SPACE as u16
        };
        self.set_compute_descriptor_table_at(table, space)
    }

    /// A compute descriptor table in an explicit register space.
    pub fn set_compute_descriptor_table_at(
        &mut self,
        table: DescriptorTableV3,
        space: u16,
    ) -> Result<(), ProducerError> {
        if table.bindings.is_empty() {
            return Err(ProducerError::unsupported_opcode(
                "SetComputeRootDescriptorTable: empty table",
                OP_DESCRIPTOR_TABLE,
            ));
        }
        for entry in &table.bindings {
            match entry {
                DescriptorTableEntryV3::Buffer(binding) => {
                    ResourceId::new(binding.allocation_id, binding.generation)?;
                    if binding.length == 0 {
                        return Err(ProducerError::unsupported_opcode(
                            "SetComputeRootDescriptorTable: empty range",
                            OP_DESCRIPTOR_TABLE,
                        ));
                    }
                }
                DescriptorTableEntryV3::Texture(handle)
                | DescriptorTableEntryV3::Sampler(handle) => {
                    if *handle == 0 {
                        return Err(ProducerError::unsupported_opcode(
                            "SetComputeRootDescriptorTable: zero resource handle",
                            OP_DESCRIPTOR_TABLE,
                        ));
                    }
                }
            }
        }
        let kind = if table.kind == DescriptorKind::Sampler {
            RootArgumentKind::SamplerTable
        } else {
            RootArgumentKind::DescriptorTable
        };
        let entries = u32::try_from(table.bindings.len()).unwrap_or(u32::MAX);
        let argument = RootArgument::descriptor_table(
            table.set,
            space,
            table.base_register,
            kind,
            entries,
        );
        self.record_root_argument(argument)?;
        let mask = self.stage_mask_for(RootSignatureStage::Compute, table.set);
        let generation = self.next_stage_table_epoch(RootSignatureStage::Compute);
        self.record_stage_table(
            RootSignatureStage::Compute,
            table.set,
            table.clone(),
            mask,
            generation,
        );
        self.compute
            .tables
            .insert((table.set, table.base_register), table);
        self.note_translated_tables_changed(RootSignatureStage::Compute);
        Ok(())
    }

    /// A graphics root buffer view (already resolved to an allocation).
    pub fn set_graphics_root_buffer_view(
        &mut self,
        view: RootBufferView,
    ) -> Result<(), ProducerError> {
        self.set_graphics_root_buffer_view_at(
            view,
            victory_shader::emit::ROOT_CBV_SPACE as u16,
        )
    }

    /// A graphics root view in an explicit register space.
    pub fn set_graphics_root_buffer_view_at(
        &mut self,
        view: RootBufferView,
        space: u16,
    ) -> Result<(), ProducerError> {
        ResourceId::new(view.allocation_id, view.generation)?;
        if view.length == 0 {
            return Err(ProducerError::unsupported_opcode(
                "SetGraphicsRootShaderResourceView: empty range",
                OP_SET_ROOT_BUFFER_VIEW,
            ));
        }
        if view.length > MAX_RESOURCE_LEN {
            crate::native_metal::telemetry::note_named_refusal(
                "a root view's length exceeds the wire binding limit",
            );
            return Err(ProducerError::unsupported_opcode(
                "SetGraphicsRoot*View: range length exceeds the wire binding limit",
                OP_SET_ROOT_BUFFER_VIEW,
            ));
        }
        let length = u32::try_from(view.length).unwrap_or(u32::MAX);
        self.graphics.views.insert(view.slot, view);
        self.dirty.views.insert(view.slot);
        self.note_bound_root_view(RootSignatureStage::Graphics, &view, length);
        self.record_root_argument(RootArgument::root_view(view.slot, space, length))
    }

    /// A graphics descriptor table (already resolved to buffer ranges).
    pub fn set_graphics_descriptor_table(
        &mut self,
        table: DescriptorTableV3,
    ) -> Result<(), ProducerError> {
        let space = if table.kind == DescriptorKind::Sampler {
            victory_shader::emit::SAMPLER_SPACE as u16
        } else {
            victory_shader::emit::ROOT_CBV_SPACE as u16
        };
        self.set_graphics_descriptor_table_at(table, space)
    }

    /// A graphics descriptor table in an explicit register space.
    pub fn set_graphics_descriptor_table_at(
        &mut self,
        table: DescriptorTableV3,
        space: u16,
    ) -> Result<(), ProducerError> {
        if table.bindings.is_empty() {
            return Err(ProducerError::unsupported_opcode(
                "SetGraphicsRootDescriptorTable: empty table",
                OP_DESCRIPTOR_TABLE,
            ));
        }
        for entry in &table.bindings {
            match entry {
                DescriptorTableEntryV3::Buffer(binding) => {
                    ResourceId::new(binding.allocation_id, binding.generation)?;
                    if binding.length == 0 {
                        return Err(ProducerError::unsupported_opcode(
                            "SetGraphicsRootDescriptorTable: empty range",
                            OP_DESCRIPTOR_TABLE,
                        ));
                    }
                }
                DescriptorTableEntryV3::Texture(handle)
                | DescriptorTableEntryV3::Sampler(handle) => {
                    if *handle == 0 {
                        return Err(ProducerError::unsupported_opcode(
                            "SetGraphicsRootDescriptorTable: zero resource handle",
                            OP_DESCRIPTOR_TABLE,
                        ));
                    }
                }
            }
        }
        let kind = if table.kind == DescriptorKind::Sampler {
            RootArgumentKind::SamplerTable
        } else {
            RootArgumentKind::DescriptorTable
        };
        let entries = u32::try_from(table.bindings.len()).unwrap_or(u32::MAX);
        let argument = RootArgument::descriptor_table(
            table.set,
            space,
            table.base_register,
            kind,
            entries,
        );
        self.record_root_argument(argument)?;
        let key = (table.set, table.base_register);
        let mask = self.stage_mask_for(RootSignatureStage::Graphics, table.set);
        let generation = self.next_stage_table_epoch(RootSignatureStage::Graphics);
        #[cfg(all(windows, feature = "diagnostics"))]
        if std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some() {
            use std::sync::Mutex;
            static SEEN: Mutex<Vec<(u16, u16, DescriptorKind, u16)>> = Mutex::new(Vec::new());
            let fresh = {
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let key = (table.set, mask, table.kind, table.base_register);
                if seen.len() >= 256 || seen.contains(&key) {
                    false
                } else {
                    seen.push(key);
                    true
                }
            };
            if fresh {
                eprintln!(
                    "c81 per-stage bind root={} mask={mask:#x} kind={:?} base={:#x} entries={} gen={generation}",
                    table.set,
                    table.kind,
                    table.base_register,
                    table.bindings.len(),
                );
            }
        }
        self.record_stage_table(
            RootSignatureStage::Graphics,
            table.set,
            table.clone(),
            mask,
            generation,
        );
        self.graphics.tables.insert(key, table);
        self.dirty.tables.insert(key);
        self.note_translated_tables_changed(RootSignatureStage::Graphics);
        Ok(())
    }

    // ------------------------------------------------------------ draws

    /// Reserves room for one graphics work command and every command that will
    /// be recorded with it, so a split can only happen *before* the group and
    /// the work never lands in a continuation without its state.
    ///
    /// The bound is exact for the common case: a closed pass contributes its
    /// `BeginRenderPass` (and the slot `make_room` keeps for its
    /// `EndRenderPass`), and only a dirty pass or a pass that is about to open
    /// contributes the graphics state that `flush_graphics_state` re-emits.
    fn reserve_graphics_work(&mut self, work: usize) -> Result<(), ProducerError> {
        let needs_state = !self.pass_open || self.dirty.any();
        let mut total = work;
        if !self.pass_open {
            // BeginRenderPass plus the matching EndRenderPass slot.
            total = total.saturating_add(2);
        }
        if needs_state {
            total = total
                .saturating_add(graphics_state_count(
                    &self.graphics,
                    &self.root_constant_blocks,
                ))
                .saturating_add(self.staged_tables(RootSignatureStage::Graphics)?.len());
        }
        self.make_room(total)?;
        Ok(())
    }

    /// `DrawInstanced`.
    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> Result<(), ProducerError> {
        if vertex_count == 0 || instance_count == 0 {
            // D3D12 records a draw, but it produces nothing.
            return Ok(());
        }
        self.require_graphics_pipeline()?;
        self.reserve_graphics_work(1)?;
        self.open_pass("draw")?;
        self.flush_graphics_state(1)?;
        self.push(CommandV3::DrawInstanced(DrawInstanced {
            vertex_count_per_instance: vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        }))
    }

    /// `DrawIndexedInstanced`.
    ///
    /// The wire command carries the five draw parameters verbatim
    /// (`index_count_per_instance`, `instance_count`, `start_index`,
    /// `base_vertex`, `start_instance`); the index buffer itself is the
    /// `SetIndexBuffer` state emitted earlier in the same pass, so the draw is
    /// only legal once that binding exists:
    ///
    /// * [`set_index_buffer_bound`](Self::set_index_buffer_bound) (the
    ///   production path, from `IASetIndexBuffer`) has already refused a zero
    ///   allocation, generation or length, so the wire binding names a real
    ///   allocation with its exact in-page byte offset;
    /// * [`set_index_buffer_at`](Self::set_index_buffer_at) refuses an empty
    ///   buffer and any format other than `R16_UINT`/`R32_UINT`
    ///   (`index_format`), so the element width on the wire is one of the
    ///   two the host encodes — never a default;
    /// * a null `IASetIndexBuffer` keeps the last real binding
    ///   ([`unbind_index_buffer`](Self::unbind_index_buffer)).
    ///
    /// A draw with no index buffer ever bound, or with no graphics pipeline
    /// selected, is a named refusal instead of a draw with a zeroed or
    /// invented binding. The graphics state the draw needs (pipeline, vertex
    /// buffers, index buffer, topology, viewport, scissor) is re-emitted into
    /// the pass because `open_pass` marks it all dirty.
    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> Result<(), ProducerError> {
        if index_count == 0 || instance_count == 0 {
            return Ok(());
        }
        if self.graphics.index.is_none() {
            // No `IASetIndexBuffer` ever bound a buffer in this list: the draw
            // has nothing to read. `IASetIndexBuffer(null)` after a real bind
            // keeps that bind (see `unbind_index_buffer`), so it does not land
            // here.
            return Err(ProducerError::unsupported_opcode(
                "DrawIndexed: no index buffer was ever bound",
                OP_DRAW_INDEXED_INSTANCED,
            ));
        }
        self.require_graphics_pipeline()?;
        self.reserve_graphics_work(1)?;
        self.open_pass("draw")?;
        self.flush_graphics_state(1)?;
        self.push(CommandV3::DrawIndexedInstanced(DrawIndexedInstanced {
            index_count_per_instance: index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        }))
    }

    // -------------------------------------------------------- indirect

    /// Validates one GPU-resident argument range, `stride` bytes per record.
    fn checked_indirect(
        arguments: &IndirectArguments,
        stride: u32,
        opcode: u16,
    ) -> Result<(), ProducerError> {
        ResourceId::new(arguments.allocation_id, arguments.generation)?;
        if arguments.max_count == 0 || arguments.max_count > MAX_INDIRECT_COMMANDS_V3 {
            return Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect: max command count outside 1..=256",
                opcode,
            ));
        }
        if !arguments.offset.is_multiple_of(4) {
            return Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect: argument offset is not 4-byte aligned",
                opcode,
            ));
        }
        if u64::from(arguments.max_count)
            .checked_mul(u64::from(stride))
            .is_none()
        {
            return Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect: argument range overflows",
                opcode,
            ));
        }
        if let Some(count) = arguments.count {
            ResourceId::new(count.allocation_id, count.generation)?;
            if !count.offset.is_multiple_of(4) {
                return Err(ProducerError::unsupported_opcode(
                    "ExecuteIndirect: count offset is not 4-byte aligned",
                    opcode,
                ));
            }
        }
        Ok(())
    }

    /// `ExecuteIndirect` of a draw signature (record stride 16).
    pub fn execute_indirect_draw(
        &mut self,
        arguments: IndirectArguments,
    ) -> Result<(), ProducerError> {
        Self::checked_indirect(&arguments, 16, OP_EXECUTE_INDIRECT_DRAW)?;
        self.require_graphics_pipeline()?;
        self.reserve_graphics_work(1)?;
        self.open_pass("draw")?;
        self.flush_graphics_state(1)?;
        self.push(CommandV3::ExecuteIndirectDraw(ExecuteIndirectDraw {
            arguments,
        }))
    }

    /// `ExecuteIndirect` of an indexed draw signature (record stride 20).
    pub fn execute_indirect_draw_indexed(
        &mut self,
        arguments: IndirectArguments,
    ) -> Result<(), ProducerError> {
        Self::checked_indirect(&arguments, 20, OP_EXECUTE_INDIRECT_DRAW_INDEXED)?;
        self.require_graphics_pipeline()?;
        self.reserve_graphics_work(1)?;
        self.open_pass("draw")?;
        self.flush_graphics_state(1)?;
        self.push(CommandV3::ExecuteIndirectDrawIndexed(
            ExecuteIndirectDrawIndexed { arguments },
        ))
    }

    /// `ExecuteIndirect` of a mesh dispatch signature (record stride 12).
    ///
    /// The host encodes an indirect mesh dispatch on a live
    /// `MTLRenderCommandEncoder` inside a render pass, exactly like a direct
    /// [`dispatch_mesh`](Self::dispatch_mesh): this call opens the pass when
    /// none is open and keeps an already open pass, so the indirect dispatch
    /// executes between `BeginRenderPass` and the matching `EndRenderPass`.
    /// `SetMeshPipeline` is emitted before it unless it is already current.
    ///
    /// A following draw reselects its graphics pipeline before emitting its state.
    pub fn execute_indirect_dispatch_mesh(
        &mut self,
        pipeline_id: u64,
        arguments: IndirectArguments,
    ) -> Result<(), ProducerError> {
        Self::checked_indirect(&arguments, 12, OP_EXECUTE_INDIRECT_DISPATCH_MESH)?;
        if pipeline_id == 0 {
            return Err(ProducerError::InvalidResource {
                operation: "ExecuteIndirect(mesh)",
            });
        }
        self.open_pass("ExecuteIndirect(mesh)")?;
        self.flush_render_state(1, Some(pipeline_id))?;
        self.push(CommandV3::ExecuteIndirectDispatchMesh(
            ExecuteIndirectDispatchMesh {
                pipeline_id,
                arguments,
            },
        ))
    }

    /// `ExecuteIndirect` of a compute dispatch signature (record stride 12).
    pub fn execute_indirect_dispatch(
        &mut self,
        arguments: IndirectArguments,
    ) -> Result<(), ProducerError> {
        Self::checked_indirect(&arguments, 12, OP_EXECUTE_INDIRECT_DISPATCH)?;
        if self.compute.placeholder {
            // The bound compute PSO is the no-op placeholder: the title's
            // program cannot run, so this dispatch is a counted no-op and no
            // command is encoded.
            crate::native_metal::telemetry::note_compute_dispatch_placeholder();
            return Ok(());
        }
        let Some(pipeline_id) = self.compute.pipeline else {
            return Err(ProducerError::ComputePipelineUnavailable {
                operation: self.missing_compute_operation(true),
            });
        };
        let Some(threads_per_group) = self.compute.local_size else {
            return Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect(dispatch): compute threadgroup size not set",
                OP_EXECUTE_INDIRECT_DISPATCH,
            ));
        };
        if threads_per_group.iter().any(|&dimension| dimension == 0) {
            return Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect(dispatch): zero threadgroup size",
                OP_EXECUTE_INDIRECT_DISPATCH,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        self.begin_compute_dispatch(pipeline_id)?;
        if self.compute.carried {
            crate::native_metal::telemetry::note_compute_dispatch_carried(pipeline_id, true);
        }
        self.note_unbound_dispatch();
        self.push(CommandV3::ExecuteIndirectDispatch(ExecuteIndirectDispatch {
            pipeline_id,
            arguments,
            threads_per_group,
        }))
    }

    // -------------------------------------------------------- dispatches

    /// The named operation a compute dispatch reports when no pipeline is
    /// bound: the last bind's refusal class when there was one, else the
    /// list-generation fact that no compute PSO was ever bound.
    ///
    /// The command still drops: nothing here invents a pipeline. It is only
    /// the *reason* the drop census records, so a world-load burst can name
    /// the translation failure instead of a bare `missing_pipeline`.
    fn missing_compute_operation(&self, indirect: bool) -> &'static str {
        if let Some(operation) = self.compute.pipeline_refusal_operation {
            return operation;
        }
        match (indirect, self.compute.pipeline_refused) {
            (true, true) => {
                "ExecuteIndirect(dispatch): the bound compute PSO could not be registered with the host"
            }
            (false, true) => {
                "Dispatch: the bound compute PSO could not be registered with the host"
            }
            (true, false) => {
                "ExecuteIndirect(dispatch): no compute pipeline was bound on this list generation"
            }
            (false, false) => "Dispatch: no compute pipeline was bound on this list generation",
        }
    }

    /// `Dispatch`: the local threadgroup size must be known (set from the
    /// compute pipeline). A dispatch with an unknown size is refused rather
    /// than guessed.
    ///
    /// Every call is counted as an attempt before validation, so the guest
    /// telemetry line separates "the title never dispatched" (`attempted == 0`)
    /// from "a dispatch was refused" (`attempted > 0`, `encoded` short of it).
    /// Every refusal is additionally counted under exactly one fixed reason
    /// word ([`compute_dispatch_refusal`]), so a boot can never again read
    /// 132,330 refusals with no reason census (Boot #168).
    ///
    /// `D3D12` performs no work for a dispatch whose group count has a zero
    /// dimension, so a zero count is encoded as nothing and counted as
    /// `compute_dispatch_empty` — the correct encoding of that call, not a
    /// refusal and not a silent drop.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), ProducerError> {
        use crate::native_metal::telemetry as telemetry;
        telemetry::note_compute_dispatch_attempted();
        if self.compute.placeholder {
            // The bound compute PSO is the host's no-op placeholder, so the
            // title's program did not and cannot run. Count the dispatch where
            // nothing can mistake it for encoded work, and encode nothing.
            telemetry::note_compute_dispatch_placeholder();
            return Ok(());
        }
        if x == 0 || y == 0 || z == 0 {
            // No work: `D3D12` defines this as a no-op, and encoding nothing is
            // exactly the operation the title asked for. Counted, never silent.
            telemetry::note_compute_dispatch_empty();
            return Ok(());
        }
        // Anything that can fail after the named checks is a wire/capacity
        // refusal, so the default reason is set before the first fallible call.
        let mut reason = telemetry::dispatch_refusals::WIRE;
        let result = self.dispatch_validated(x, y, z, &mut reason);
        match &result {
            Ok(()) => telemetry::note_compute_dispatch_encoded(),
            Err(error) => {
                let reason = compute_dispatch_refusal(error, reason);
                telemetry::note_compute_dispatch_refused(reason);
            }
        }
        result
    }

    /// [`Self::dispatch`] without the attempt census; `reason` is filled with
    /// the fixed census word for whichever check refuses.
    fn dispatch_validated(
        &mut self,
        x: u32,
        y: u32,
        z: u32,
        reason: &mut &'static str,
    ) -> Result<(), ProducerError> {
        let Some(pipeline_id) = self.compute.pipeline else {
            *reason = if self.compute.pipeline_refused {
                crate::native_metal::telemetry::dispatch_refusals::PSO_REFUSED
            } else {
                crate::native_metal::telemetry::dispatch_refusals::MISSING_PSO
            };
            return Err(ProducerError::ComputePipelineUnavailable {
                operation: self.missing_compute_operation(false),
            });
        };
        let Some(threads_per_group) = self.compute.local_size else {
            *reason = crate::native_metal::telemetry::dispatch_refusals::THREADGROUP_UNSET;
            return Err(ProducerError::unsupported_opcode(
                "Dispatch: compute threadgroup size not set",
                OP_DISPATCH_3D,
            ));
        };
        if threads_per_group.iter().any(|&dimension| dimension == 0) {
            *reason = crate::native_metal::telemetry::dispatch_refusals::ZERO_THREADGROUP;
            return Err(ProducerError::unsupported_opcode(
                "Dispatch: zero threadgroup size",
                OP_DISPATCH_3D,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        self.begin_compute_dispatch(pipeline_id)?;
        if self.compute.carried {
            crate::native_metal::telemetry::note_compute_dispatch_carried(pipeline_id, false);
        }
        let bindings = self.compute_bindings();
        self.note_unbound_dispatch();
        self.push(CommandV3::Dispatch3d(Dispatch3d {
            pipeline_id,
            group_counts: [x, y, z],
            threads_per_group,
            bindings,
        }))
    }

    /// The local threads per threadgroup of the compute pipeline.
    ///
    /// An explicit call overrides the size the pipeline registration recorded
    /// and is kept across a later `SetComputePipeline` (a caller that knows the
    /// size better than the container may set it before or after the bind).
    pub fn set_compute_threadgroup_size(&mut self, size: [u32; 3]) -> Result<(), ProducerError> {
        if size.iter().any(|&dimension| dimension == 0) {
            return Err(ProducerError::unsupported_opcode(
                "SetPipelineState: zero compute threadgroup size",
                OP_DISPATCH_3D,
            ));
        }
        self.compute.local_size = Some(size);
        self.compute.local_size_auto = false;
        Ok(())
    }

    /// `DispatchMesh` with the current mesh pipeline.
    ///
    /// The host records a mesh dispatch inside a render pass, so this call
    /// opens the pass like a draw does: `set_render_targets` followed by a
    /// mesh dispatch records `BeginRenderPass`, `SetMeshPipeline`,
    /// `DispatchMesh` and, at `flush`/`Close`, `EndRenderPass` even when no
    /// `Draw` occurs. A pass already open is kept: a later draw joins it.
    ///
    /// Group counts follow the host's rules: every dimension must be nonzero
    /// and their product must fit `u64`. A dispatch with no targets bound or
    /// no mesh pipeline is refused with a named reason.
    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) -> Result<(), ProducerError> {
        if x == 0 || y == 0 || z == 0 {
            return Err(ProducerError::unsupported_opcode(
                "DispatchMesh: zero group count",
                OP_DISPATCH_MESH,
            ));
        }
        if u64::from(x)
            .checked_mul(u64::from(y))
            .and_then(|groups| groups.checked_mul(u64::from(z)))
            .is_none()
        {
            return Err(ProducerError::unsupported_opcode(
                "DispatchMesh: group counts overflow u64",
                OP_DISPATCH_MESH,
            ));
        }
        let Some(pipeline_id) = self.mesh_pipeline else {
            crate::native_metal::telemetry::note_draw_refused();
            return Err(ProducerError::MissingPipeline { stage: "mesh" });
        };
        self.open_pass("DispatchMesh")?;
        self.flush_render_state(1, Some(pipeline_id))?;
        self.push(CommandV3::DispatchMesh(DispatchMesh {
            pipeline_id,
            group_counts: [x, y, z],
            bindings: Vec::new(),
        }))
    }

    /// The mesh pipeline selected so far, if any.
    pub fn mesh_pipeline(&self) -> Option<u64> {
        self.mesh_pipeline
    }

    /// Selects the mesh pipeline used by [`dispatch_mesh`](Self::dispatch_mesh).
    pub fn set_mesh_pipeline(&mut self, pipeline_id: u64) -> Result<(), ProducerError> {
        if pipeline_id == 0 {
            return Err(ProducerError::InvalidResource {
                operation: "SetPipelineState(mesh)",
            });
        }
        self.mesh_pipeline = Some(pipeline_id);
        crate::native_metal::overlap::note_pipeline_bind("mesh", pipeline_id);
        Ok(())
    }

    /// Selects the compute pipeline used by [`dispatch`](Self::dispatch).
    ///
    /// This is the production caller of
    /// [`set_compute_threadgroup_size`](Self::set_compute_threadgroup_size): a
    /// pipeline whose registration discovered its translated `[numthreads]`
    /// applies that size here automatically. A pipeline with no discoverable
    /// size leaves the historical refusal in place and is a named, counted
    /// class — never a `[1, 1, 1]` default. An explicitly set size survives the
    /// bind; a size auto-applied for a previous pipeline does not leak to one
    /// with no record.
    pub fn set_compute_pipeline(&mut self, pipeline_id: u64) -> Result<(), ProducerError> {
        if pipeline_id == 0 {
            return Err(ProducerError::InvalidResource {
                operation: "SetPipelineState(compute)",
            });
        }
        self.compute.pipeline = Some(pipeline_id);
        self.compute.pipeline_refused = false;
        self.compute.pipeline_refusal_operation = None;
        self.compute.placeholder = false;
        // An explicit compute bind replaces any binding carried across reset.
        self.compute.carried = false;
        crate::native_metal::overlap::note_pipeline_bind("compute", pipeline_id);
        match crate::native_metal::pso::compute_threadgroup_for(pipeline_id) {
            Some(size) => {
                self.compute.local_size = Some(size);
                self.compute.local_size_auto = true;
                crate::native_metal::pso::compute_threadgroup_census::note(
                    crate::native_metal::pso::compute_threadgroup_census::APPLIED,
                );
            }
            None => {
                // Do not reuse a size auto-applied for a different pipeline.
                if self.compute.local_size_auto {
                    self.compute.local_size = None;
                    self.compute.local_size_auto = false;
                }
                crate::native_metal::pso::compute_threadgroup_census::note(
                    crate::native_metal::pso::compute_threadgroup_census::UNAPPLIED,
                );
            }
        }
        Ok(())
    }

    /// The compute binding a `Reset` may carry into the next generation.
    ///
    /// `D3D12` leaves command-list state undefined after `Reset`. This snapshot
    /// is the compatibility decision: only a compute pipeline that was actually
    /// bound (registered or placeholder) is carried, together with the
    /// threadgroup size that belongs to it. A generation with no compute
    /// binding, or one cleared by `SetPipelineState(NULL)`, captures nothing.
    fn carried_compute(&self) -> Option<CarriedCompute> {
        let pipeline = self.compute.pipeline?;
        Some(CarriedCompute {
            pipeline,
            placeholder: self.compute.placeholder,
            local_size: self.compute.local_size,
            local_size_auto: self.compute.local_size_auto,
        })
    }

    /// Applies a compute binding captured by
    /// [`carried_compute`](Self::carried_compute) to a fresh generation.
    ///
    /// The binding is marked carried so dispatches can count and name it. It
    /// never touches graphics or mesh state, and the next explicit compute bind
    /// or `SetPipelineState(NULL)` replaces or clears it.
    fn adopt_carried_compute(&mut self, carried: Option<CarriedCompute>) {
        let Some(carried) = carried else {
            return;
        };
        self.compute.pipeline = Some(carried.pipeline);
        self.compute.pipeline_refused = false;
        self.compute.pipeline_refusal_operation = None;
        self.compute.placeholder = carried.placeholder;
        self.compute.local_size = carried.local_size;
        self.compute.local_size_auto = carried.local_size_auto;
        self.compute.carried = true;
    }

    /// Records `SetGraphicsRootSignature`/`SetComputeRootSignature`.
    ///
    /// Wire v3 has no root-signature command: the host binds a PSO's own root
    /// signature when that PSO is registered (kind 4/129), so the commit
    /// selects which guest layout the following root arguments describe. It
    /// is kept on the producer instead of dropped, so the choice survives for
    /// a later PSO comparison (a zero pointer unbinds it, as D3D12 allows).
    pub fn commit_root_signature(
        &mut self,
        stage: RootSignatureStage,
        signature: u64,
    ) -> Result<(), ProducerError> {
        let slot = match stage {
            RootSignatureStage::Graphics => &mut self.graphics_root_signature,
            RootSignatureStage::Compute => &mut self.compute_root_signature,
        };
        *slot = (signature != 0).then_some(signature);
        Ok(())
    }

    /// The signature committed for `stage`, `None` when unbound.
    pub const fn root_signature(&self, stage: RootSignatureStage) -> Option<u64> {
        match stage {
            RootSignatureStage::Graphics => self.graphics_root_signature,
            RootSignatureStage::Compute => self.compute_root_signature,
        }
    }

    // ------------------------------------------------------ copies/barriers

    /// The kind 8 registrations one copy needs before its command is pushed.
    ///
    /// A texture that is only ever copied is registered by no other path:
    /// creation registers GPU-write targets only, and the first table bind and
    /// the first RTV/DSV bind never happen. The guest therefore registers the
    /// copy's textures here, through the same `TextureTableRegistration` the
    /// table and attachment paths send (no second transport, no new request
    /// shape).
    ///
    /// `lookup` resolves one guest memory base to its live title texture.
    /// Registration is best-effort by construction: a handle that no live
    /// title texture starts at, or one whose shape kind 8 cannot express, is
    /// counted and named and the copy still proceeds. Refusing the copy here
    /// would turn a handle the host can still resolve (a harness-registered or
    /// already-registered texture) into a lost frame — Cycle 40 measured
    /// exactly that against the pre-boot gate — while the host's own
    /// `UnknownHandle` remains the correct, named refusal for a handle it
    /// really does not know.
    #[cfg(any(windows, test))]
    fn copy_registration_plan<F>(
        textures: &[(&'static str, ResourceId)],
        mut lookup: F,
    ) -> Vec<crate::resource::TextureTableRegistration>
    where
        F: FnMut(u64) -> Option<Result<crate::resource::TextureTableRegistration, &'static str>>,
    {
        let mut plan = Vec::with_capacity(textures.len());
        for &(role, resource) in textures {
            match lookup(resource.allocation_id) {
                Some(Ok(registration)) => plan.push(registration),
                Some(Err(reason)) => {
                    crate::native_metal::queue::note_copy_texture_registration_unresolved();
                    tracing::warn!(
                        role,
                        handle = format_args!("{:#x}", resource.allocation_id),
                        reason,
                        "a copied texture cannot be registered; the copy proceeds"
                    );
                }
                None => {
                    crate::native_metal::queue::note_copy_texture_registration_unresolved();
                    tracing::warn!(
                        role,
                        handle = format_args!("{:#x}", resource.allocation_id),
                        "no live title texture starts at a copied handle; the copy proceeds"
                    );
                }
            }
        }
        plan
    }

    /// Sends the kind 8 registrations a copy's textures need.
    ///
    /// On the Win64 guest the descriptor is looked up in title memory; a macOS
    /// build has no title memory and no host session, so it sends nothing and
    /// the harness submissions name textures it already registered.
    #[cfg(windows)]
    fn register_copy_textures(
        textures: &[(&'static str, ResourceId)],
    ) -> Result<(), ProducerError> {
        let plan = Self::copy_registration_plan(
            textures,
            crate::resource::texture_copy_registration,
        );
        // A copy whose texture cannot be named to the host must not reach the
        // wire: the host would answer `UnknownHandle` for the whole submission
        // (Boot #101's one `unknown-handle` refusal was exactly this). A handle
        // the session already registered is fine: it needs no second frame and
        // the copy proceeds. Only an *unregistered* handle with no resolvable
        // descriptor is refused, so the pre-boot gate's own registered textures
        // keep working (Cycle 40's regression).
        let unresolved = textures.iter().any(|(_, resource)| {
            !crate::native_metal::queue::texture_registered(resource.allocation_id)
                && !plan
                    .iter()
                    .any(|registration| registration.handle == resource.allocation_id)
        });
        if unresolved {
            return Err(ProducerError::unregistered(
                "copy: a copied texture is not registered with the host",
            ));
        }
        for registration in plan {
            // Re-registering an accepted handle is a host refusal by design, so
            // skipping it keeps every later copy of the same texture on the
            // wire instead of dropping it locally.
            if crate::native_metal::queue::texture_registered(registration.handle) {
                crate::native_metal::queue::note_copy_texture_registration(true);
                continue;
            }
            let outcome = registration.send();
            let accepted = matches!(outcome, Ok((true, _)));
            crate::native_metal::queue::note_copy_texture_registration(accepted);
            match outcome {
                Ok((true, _)) => {}
                Ok((false, reason)) => {
                    tracing::warn!(
                        handle = format_args!("{:#x}", registration.handle),
                        reason = reason.as_deref().unwrap_or("the host named no reason"),
                        "the host refused a copied texture registration"
                    );
                    return Err(ProducerError::unregistered(
                        "copy: the host refused a copied texture registration",
                    ));
                }
                Err(error) => {
                    tracing::warn!(
                        handle = format_args!("{:#x}", registration.handle),
                        %error,
                        "a copied texture registration failed"
                    );
                    return Err(ProducerError::unregistered(
                        "copy: a copied texture registration failed",
                    ));
                }
            }
        }
        Ok(())
    }

    /// The macOS/no-title-memory arm of [`Self::register_copy_textures`].
    #[cfg(not(windows))]
    fn register_copy_textures(
        _textures: &[(&'static str, ResourceId)],
    ) -> Result<(), ProducerError> {
        Ok(())
    }

    /// `CopyBufferRegion`.
    pub fn copy_buffer(
        &mut self,
        src: ResourceId,
        src_offset: u64,
        dst: ResourceId,
        dst_offset: u64,
        length: u64,
    ) -> Result<(), ProducerError> {
        if length == 0 {
            return Err(ProducerError::unsupported_opcode(
                "CopyBufferRegion: zero bytes",
                OP_COPY_BUFFER,
            ));
        }
        ResourceId::new(src.allocation_id, src.generation)?;
        ResourceId::new(dst.allocation_id, dst.generation)?;
        if src_offset.checked_add(length).is_none() || dst_offset.checked_add(length).is_none() {
            return Err(ProducerError::unsupported_opcode(
                "CopyBufferRegion: range overflow",
                OP_COPY_BUFFER,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        self.emit(CommandV3::CopyBuffer(CopyBuffer {
            src_allocation_id: src.allocation_id,
            src_generation: src.generation,
            src_offset,
            dst_allocation_id: dst.allocation_id,
            dst_generation: dst.generation,
            dst_offset,
            length,
        }))
    }

    /// `CopyTextureRegion` of one whole mip/slice.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture(
        &mut self,
        src: ResourceId,
        src_mip: u16,
        src_slice: u16,
        dst: ResourceId,
        dst_mip: u16,
        dst_slice: u16,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<(), ProducerError> {
        ResourceId::new(src.allocation_id, src.generation)?;
        ResourceId::new(dst.allocation_id, dst.generation)?;
        if width == 0 || height == 0 || depth == 0 {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: empty extent",
                OP_COPY_TEXTURE,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        Self::register_copy_textures(
            &[("source", src), ("destination", dst)],
        )?;
        self.emit(CommandV3::CopyTexture(CopyTexture {
            src_allocation_id: src.allocation_id,
            src_generation: src.generation,
            src_mip,
            src_slice,
            dst_allocation_id: dst.allocation_id,
            dst_generation: dst.generation,
            dst_mip,
            dst_slice,
            width,
            height,
            depth,
        }))
    }

    /// `CopyTextureRegion` from a guest buffer footprint into a texture.
    ///
    /// The wire carries one pitched copy: `offset` is the first source row,
    /// `bytes_per_row` its pitch and `extent`/`origin` one destination box.
    /// The host encodes a single depth slice per command, so an extent deeper
    /// than one is refused instead of truncated.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture(
        &mut self,
        source: ResourceId,
        destination: TextureSubresource,
        offset: u64,
        bytes_per_row: u32,
        extent: [u32; 3],
        origin: [u32; 3],
    ) -> Result<(), ProducerError> {
        ResourceId::new(source.allocation_id, source.generation)?;
        let destination_id = ResourceId::new(destination.allocation_id, destination.generation)?;
        if extent.iter().any(|&extent| extent == 0) {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: empty buffer-upload box",
                OP_COPY_BUFFER_TO_TEXTURE,
            ));
        }
        if extent[2] != 1 {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: a buffer upload of more than one depth slice",
                OP_COPY_BUFFER_TO_TEXTURE,
            ));
        }
        if bytes_per_row == 0 {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: a buffer upload with no row pitch",
                OP_COPY_BUFFER_TO_TEXTURE,
            ));
        }
        // The wire offset is a byte address, not a word index: a legal
        // placed-footprint row can start on a 16-bit boundary. The host
        // re-aligns an unaligned source through staging when it encodes the
        // blit (Cycle 53), so refusing here would drop a copy the title asked
        // for.
        self.close_pass_split()?;
        // The destination is a texture the copy may be the only use of; the
        // source is a registered buffer range and needs no kind 8 request.
        Self::register_copy_textures(
            &[("destination", destination_id)],
        )?;
        self.emit(CommandV3::CopyBufferToTexture(CopyBufferToTexture {
            allocation_id: source.allocation_id,
            generation: source.generation,
            destination_allocation_id: destination.allocation_id,
            destination_generation: destination.generation,
            offset,
            bytes_per_row,
            // One depth slice per command: no image pitch is needed.
            bytes_per_image: 0,
            extent,
            mip_level: destination.mip_level,
            slice: destination.slice,
            origin,
        }))
    }

    /// `CopyTextureRegion` from a texture subresource into a guest buffer
    /// footprint.
    ///
    /// The wire carries one pitched copy: `offset` is the first destination
    /// row's byte offset, `bytes_per_row` its pitch and `extent`/`origin` one
    /// source box. One depth slice per command, matching the host encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_buffer(
        &mut self,
        source: TextureSubresource,
        destination: ResourceId,
        offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
        extent: [u32; 3],
        origin: [u32; 3],
    ) -> Result<(), ProducerError> {
        let source_id = ResourceId::new(source.allocation_id, source.generation)?;
        ResourceId::new(destination.allocation_id, destination.generation)?;
        if extent.iter().any(|&extent| extent == 0) {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: empty readback box",
                OP_COPY_TEXTURE_TO_BUFFER,
            ));
        }
        if extent[2] != 1 {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: a readback of more than one depth slice",
                OP_COPY_TEXTURE_TO_BUFFER,
            ));
        }
        if bytes_per_row == 0 {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: a readback with no row pitch",
                OP_COPY_TEXTURE_TO_BUFFER,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        Self::register_copy_textures(&[("source", source_id)])?;
        self.emit(CommandV3::CopyTextureToBuffer(CopyTextureToBuffer {
            source_allocation_id: source.allocation_id,
            source_generation: source.generation,
            destination_allocation_id: destination.allocation_id,
            destination_generation: destination.generation,
            offset,
            bytes_per_row,
            bytes_per_image,
            extent,
            mip_level: source.mip_level,
            slice: source.slice,
            origin,
        }))
    }

    /// `CopyTextureRegion` of an explicit texel box between two textures.    ///
    /// A buffer footprint is never a texture-to-texture box: uploads lower to
    /// [`copy_buffer_to_texture`](Self::copy_buffer_to_texture), and readbacks
    /// are refused by the caller.
    pub fn copy_texture_region(
        &mut self,
        src: TextureSubresource,
        dst: TextureSubresource,
        src_origin: [u32; 3],
        dst_origin: [u32; 3],
        size: [u32; 3],
    ) -> Result<(), ProducerError> {
        let src_id = ResourceId::new(src.allocation_id, src.generation)?;
        let dst_id = ResourceId::new(dst.allocation_id, dst.generation)?;
        if size.iter().any(|&extent| extent == 0) {
            return Err(ProducerError::unsupported_opcode(
                "CopyTextureRegion: empty extent",
                OP_COPY_TEXTURE_REGION,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        Self::register_copy_textures(
            &[("source", src_id), ("destination", dst_id)],
        )?;
        self.emit(CommandV3::CopyTextureRegion(WireCopyTextureRegion {
            src,
            dst,
            src_origin,
            dst_origin,
            size,
        }))
    }

    /// `ResolveSubresource`: a multisample source into a single-sample
    /// target.
    pub fn resolve_subresource(
        &mut self,
        src: TextureSubresource,
        dst: TextureSubresource,
    ) -> Result<(), ProducerError> {
        let src_id = ResourceId::new(src.allocation_id, src.generation)?;
        let dst_id = ResourceId::new(dst.allocation_id, dst.generation)?;
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        Self::register_copy_textures(
            &[("source", src_id), ("destination", dst_id)],
        )?;
        self.emit(CommandV3::ResolveSubresource(WireResolveSubresource {
            src,
            dst,
        }))
    }

    /// `ResourceBarrier`: closes the pass first, like D3D12 requires.
    pub fn resource_barrier(&mut self, entries: &[BarrierEntry]) -> Result<(), ProducerError> {
        if entries.is_empty() {
            return Ok(());
        }
        if entries.len() > MAX_BARRIERS_V3 {
            return Err(ProducerError::TooManyBarriers(entries.len()));
        }
        for entry in entries {
            if *entry == victory_metal::wire_v3::GLOBAL_UAV_BARRIER {
                continue;
            }
            ResourceId::new(entry.allocation_id, entry.generation)?;
            if entry.length == 0 || entry.offset.checked_add(entry.length).is_none() {
                return Err(ProducerError::unsupported_opcode(
                    "ResourceBarrier: empty or overflowing range",
                    OP_RESOURCE_BARRIER,
                ));
            }
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        self.emit(CommandV3::ResourceBarrier(ResourceBarrier {
            entries: entries.to_vec(),
        }))
    }

    /// `Present`, emitted after closing the pass.
    pub fn present(&mut self, surface_id: u64, sync_interval: u32) -> Result<(), ProducerError> {
        if surface_id == 0 {
            return Err(ProducerError::InvalidResource {
                operation: "Present",
            });
        }
        if sync_interval > 1 {
            return Err(ProducerError::unsupported_opcode(
                "Present: sync interval other than 0 or 1",
                OP_PRESENT,
            ));
        }
        self.flush_pending_clears()?;
        self.close_pass_split()?;
        self.emit(CommandV3::Present(Present {
            surface_id,
            sync_interval,
        }))
    }

    /// Records an explicit refusal without touching the stream.
    ///
    /// `list.rs` uses it for entry points the producer cannot express yet
    /// (indirect execution, subresource copies, ...): the call is dropped on
    /// its own, counted by [`command_drop_census`], and surfaces as the failure
    /// HRESULT at `Close`, never as a fallback. Commands already recorded stay.
    pub fn refuse(
        &mut self,
        operation: &'static str,
        opcode: Option<u16>,
    ) -> Result<(), ProducerError> {
        Err(ProducerError::Unsupported { operation, opcode })
    }

    // ------------------------------------------------------------- flush

    /// Seals everything recorded so far into an ordered segment ahead of a
    /// mid-list queue wait, keeping list-wide pipeline, pass-target, heap and
    /// root-argument state for any commands that follow the wait.
    pub(crate) fn cut_segment(&mut self) -> Result<Vec<SubmissionV3>, ProducerError> {
        self.close_pass_split()?;
        self.materialize_latent_clear()?;
        self.flush_pending_clears()?;
        if !self.commands.is_empty() {
            let identity = self.identity_for_part(self.part)?;
            let next = self
                .part
                .checked_add(1)
                .ok_or(ProducerError::ListIdentitySpaceExhausted)?;
            let commands = std::mem::take(&mut self.commands);
            self.finished.push(SubmissionV3 {
                sequence: UNASSIGNED_SEQUENCE,
                list: Some(identity),
                commands,
            });
            self.part = next;
        }
        self.emitted_compute_pipeline = None;
        self.emitted_mesh_pipeline = None;
        self.emitted_descriptor_heaps = None;
        self.dirty = GraphicsDirty::all(&self.graphics);
        Ok(std::mem::take(&mut self.finished))
    }

    pub(crate) fn finished_empty(&self) -> bool {
        self.finished.is_empty()
    }

    pub(crate) fn pending_clears_empty(&self) -> bool {
        self.pending_clears.is_empty()
    }

    pub(crate) const fn pass_open(&self) -> bool {
        self.pass_open
    }

    /// Finalizes the recording (closing the pass and encoding owed clears) and
    /// returns **every** submission it produced, in order.
    ///
    /// A recording longer than [`MAX_COMMANDS_V3`] was streamed: each
    /// continuation was sealed by [`Self::split_submission`] and is returned
    /// here before the final submission. A recording that never split yields
    /// exactly one submission, which may be empty.
    ///
    /// Every submission carries no sequence yet ([`UNASSIGNED_SEQUENCE`]): the
    /// transport assigns the next session-wide sequence when it enqueues the
    /// frame, exactly once, so an empty stream or a submission a list drops
    /// before execution consumes nothing and the host's ledger stays dense.
    /// Everything else about the flush (closing pass, latent clears, pending
    /// clears) is unchanged.
    ///
    /// Clears that no draw or bind consumed are encoded here too: a recorded
    /// pass whose clear never ran is materialised, and a clear of a target that
    /// was never bound becomes its own pass.
    pub fn flush_all(&mut self) -> Result<Vec<SubmissionV3>, ProducerError> {
        self.close_pass_split()?;
        self.materialize_latent_clear()?;
        self.flush_pending_clears()?;
        let identity = self.identity_for_part(self.part)?;
        let commands = std::mem::take(&mut self.commands);
        self.finished.push(SubmissionV3 {
            sequence: UNASSIGNED_SEQUENCE,
            list: Some(identity),
            commands,
        });
        // The recording is over: its next recording (a `Close` after a
        // `Reset`, or a second close of the same generation) starts at part 0
        // again, so it reproduces the same identities and a re-execution of
        // the same recording is still refused by the host.
        self.part = 0;
        self.emitted_compute_pipeline = None;
        self.emitted_mesh_pipeline = None;
        // A submission is its own command buffer: it states its descriptor
        // heaps once even when the recorded set is unchanged since the last
        // one, so no submission depends on an earlier submission's list state.
        self.emitted_descriptor_heaps = None;
        self.dirty = GraphicsDirty::all(&self.graphics);
        Ok(std::mem::take(&mut self.finished))
    }

    /// Finalizes the recording and returns the single submission it produced.
    ///
    /// A recording that split its command list produces more than one
    /// submission and must be drained with [`Self::flush_all`]; this convenience
    /// is for the single-submission callers (the present path and tests).
    pub fn flush(&mut self) -> Result<SubmissionV3, ProducerError> {
        let mut submissions = self.flush_all()?;
        debug_assert_eq!(
            submissions.len(),
            1,
            "a recording that split its command list must be drained with flush_all"
        );
        Ok(submissions.remove(0))
    }

    /// Encodes a submission with the canonical version 3 codec.
    pub fn encode(submission: &SubmissionV3) -> Result<Vec<u8>, WireError> {
        victory_metal::wire_v3::encode_submission_v3(submission)
    }

    /// Flushes and carries the submission to `sink`, checking its reply.
    ///
    /// The direct sink path assigns the sequence here, through the same
    /// single helper the native queue uses at enqueue.
    pub fn submit<S: WireV3Sink + ?Sized>(&mut self, sink: &mut S) -> Result<Reply, ProducerError> {
        let mut submission = self.flush()?;
        ensure_sequence(&mut submission)?;
        let plan = self.plan_for_submission();
        let reply = sink.submit_with_root_arguments(&submission, &plan)?;
        if reply.sequence != submission.sequence {
            return Err(ProducerError::ReplySequenceMismatch {
                expected: submission.sequence,
                actual: reply.sequence,
            });
        }
        if reply.status != ReplyStatus::Ok {
            return Err(ProducerError::SinkRejected {
                sequence: submission.sequence,
                status: reply.status,
            });
        }
        Ok(reply)
    }

    // ----------------------------------------------------------- lowering

    fn require_graphics_pipeline(&self) -> Result<u64, ProducerError> {
        match self.graphics.pipeline {
            Some(pipeline) => Ok(pipeline),
            None => {
                // A draw with no graphics pipeline is skipped, never encoded
                // with a stale or invented id. Count it beside the compute
                // dispatch refusals so a refused PSO cannot disappear into a
                // silent frame.
                crate::native_metal::telemetry::note_draw_refused();
                Err(ProducerError::MissingPipeline { stage: "graphics" })
            }
        }
    }

    /// Applies the clear of any attachment `next` binds and forgets it.
    fn apply_pending_clears(
        &mut self,
        colors: &mut [ColorAttachment],
        depth: &mut Option<DepthStencilAttachment>,
    ) {
        for color in colors.iter_mut() {
            let Some(index) = self.pending_clears.iter().position(|clear| {
                matches!(
                    clear,
                    PendingClear::Color { resource, subresource, view_format, .. }
                        if resource.allocation_id == color.allocation_id
                            && resource.generation == color.generation
                            && *subresource == (color.mip_level, color.slice)
                            && (*view_format == 0 || *view_format == color.view_format)
                )
            }) else {
                continue;
            };
            let PendingClear::Color { clear_color, .. } = self.pending_clears.remove(index) else {
                continue;
            };
            color.load = LoadOp::Clear;
            color.store = StoreOp::Store;
            color.clear_color = clear_color;
        }
        let Some(depth) = depth.as_mut() else {
            return;
        };
        let Some(index) = self.pending_clears.iter().position(|clear| {
            matches!(
                clear,
                PendingClear::Depth { resource, subresource, .. }
                    if resource.allocation_id == depth.allocation_id
                        && resource.generation == depth.generation
                        && *subresource == (depth.mip_level, depth.slice)
            )
        }) else {
            return;
        };
        let PendingClear::Depth {
            clear_depth,
            clear_stencil,
            ..
        } = self.pending_clears.remove(index)
        else {
            return;
        };
        if let Some(value) = clear_depth {
            depth.depth_load = LoadOp::Clear;
            depth.depth_store = StoreOp::Store;
            depth.clear_depth = value;
        }
        if let Some(value) = clear_stencil {
            depth.stencil_load = LoadOp::Clear;
            depth.stencil_store = StoreOp::Store;
            depth.clear_stencil = value;
        }
    }

    /// Remembers a colour clear until a bind consumes it; the last one wins.
    fn record_pending_color(
        &mut self,
        resource: ResourceId,
        subresource: (u16, u16),
        view_format: u32,
        clear_color: [f64; 4],
    ) {
        self.pending_clears.retain(|clear| {
            !matches!(clear, PendingClear::Color { resource: pending, subresource: level, .. } if *pending == resource && *level == subresource)
        });
        self.pending_clears.push(PendingClear::Color {
            resource,
            subresource,
            view_format,
            clear_color,
        });
    }

    /// Remembers a depth/stencil clear until a bind consumes it.
    ///
    /// Clears of the two planes merge, so clearing depth and then stencil
    /// before the bind clears both.
    fn record_pending_depth(
        &mut self,
        resource: ResourceId,
        subresource: (u16, u16),
        clear_depth: Option<f32>,
        clear_stencil: Option<u32>,
    ) {
        let mut merged_depth = clear_depth;
        let mut merged_stencil = clear_stencil;
        self.pending_clears.retain(|clear| match clear {
            PendingClear::Depth {
                resource: pending,
                subresource: level,
                clear_depth,
                clear_stencil,
            } if *pending == resource && *level == subresource => {
                merged_depth = merged_depth.or(*clear_depth);
                merged_stencil = merged_stencil.or(*clear_stencil);
                false
            }
            _ => true,
        });
        self.pending_clears.push(PendingClear::Depth {
            resource,
            subresource,
            clear_depth: merged_depth,
            clear_stencil: merged_stencil,
        });
    }

    /// The mip level and array slice the recorded attachments give `resource`.
    ///
    /// The clear convenience methods inherit the currently bound view and
    /// default to mip 0, slice 0 for an unbound resource. Guest descriptor
    /// calls pass the exact subresource explicitly.
    fn recorded_subresource(&self, resource: ResourceId) -> (u16, u16) {
        if let Some(color) = self.pass.colors.iter().find(|color| {
            color.allocation_id == resource.allocation_id && color.generation == resource.generation
        }) {
            return (color.mip_level, color.slice);
        }
        if let Some(depth) = self.pass.depth_stencil.as_ref().filter(|depth| {
            depth.allocation_id == resource.allocation_id && depth.generation == resource.generation
        }) {
            return (depth.mip_level, depth.slice);
        }
        (0, 0)
    }

    /// Encodes one standalone, single-attachment colour clear pass.
    fn push_color_clear_pass(
        &mut self,
        resource: ResourceId,
        subresource: (u16, u16),
        view_format: u32,
        clear_color: [f64; 4],
    ) -> Result<(), ProducerError> {
        let (mip_level, slice) = subresource;
        let attachment = ColorAttachment {
            view_format,
            allocation_id: resource.allocation_id,
            generation: resource.generation,
            mip_level,
            slice,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color,
        };
        // A clear pass is an atomic Begin/End pair: reserve both so a split can
        // never land between them, and split before the pair when it must.
        self.make_room(2)?;
        self.commands
            .push(CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![attachment],
                depth_stencil: None,
            }));
        self.commands.push(CommandV3::EndRenderPass);
        Ok(())
    }

    /// Encodes one standalone depth/stencil clear pass.
    ///
    /// The wire can express a depth-only pass, so a clear with no recorded
    /// colour attachment is encoded directly. When a colour target *is*
    /// recorded it still anchors the clear as a loaded-and-stored attachment,
    /// keeping the historical one-colour-pass shape for that case.
    fn push_depth_clear_pass(
        &mut self,
        resource: ResourceId,
        subresource: (u16, u16),
        clear_depth: Option<f32>,
        clear_stencil: Option<u32>,
    ) -> Result<(), ProducerError> {
        let anchor = self.pass.colors.first().copied();
        let (mip_level, slice) = subresource;
        let depth = DepthStencilAttachment {
            allocation_id: resource.allocation_id,
            generation: resource.generation,
            mip_level,
            slice,
            depth_load: if clear_depth.is_some() {
                LoadOp::Clear
            } else {
                LoadOp::Load
            },
            depth_store: StoreOp::Store,
            clear_depth: clear_depth.unwrap_or(1.0),
            stencil_load: if clear_stencil.is_some() {
                LoadOp::Clear
            } else {
                LoadOp::Load
            },
            stencil_store: StoreOp::Store,
            clear_stencil: clear_stencil.unwrap_or(0),
        };
        let colors = match anchor {
            Some(anchor) => vec![ColorAttachment {
                load: LoadOp::Load,
                store: StoreOp::Store,
                ..anchor
            }],
            None => Vec::new(),
        };
        // A clear pass is an atomic Begin/End pair: reserve both so a split can
        // never land between them, and split before the pair when it must.
        self.make_room(2)?;
        self.commands
            .push(CommandV3::BeginRenderPass(BeginRenderPass {
                colors,
                depth_stencil: Some(depth),
            }));
        self.commands.push(CommandV3::EndRenderPass);
        Ok(())
    }

    /// Encodes every clear that no bind consumed, in recording order.
    ///
    /// Called before any work that would otherwise be encoded first and at
    /// `flush`, so a clear is never moved after a later command. A depth clear
    /// with no recorded colour attachment is encoded as a depth-only pass, so
    /// no pending clear is refused at this point.
    fn flush_pending_clears(&mut self) -> Result<(), ProducerError> {
        if self.pending_clears.is_empty() {
            return Ok(());
        }
        // Reserve the open pass's EndRenderPass, then close it: a clear is
        // outside any pass, encoded as its own atomic Begin/End pair.
        self.make_room(0)?;
        self.close_pass()?;
        let pending = std::mem::take(&mut self.pending_clears);
        for clear in pending {
            match clear {
                PendingClear::Color {
                    resource,
                    subresource,
                    view_format,
                    clear_color,
                } => self.push_color_clear_pass(resource, subresource, view_format, clear_color)?,
                PendingClear::Depth {
                    resource,
                    subresource,
                    clear_depth,
                    clear_stencil,
                } => self.push_depth_clear_pass(resource, subresource, clear_depth, clear_stencil)?,
            }
        }
        Ok(())
    }

    /// Encodes the recorded pass when a clear it carries never got to run.
    ///
    /// A recorded attachment keeps `LoadOp::Clear` only while the pass never
    /// opened: `close_pass` resets a pass that ran to `Load`. Opening and
    /// immediately closing the recorded set therefore executes exactly the
    /// clears that are still owed, with no draws.
    fn materialize_latent_clear(&mut self) -> Result<(), ProducerError> {
        // A depth-only recorded set still owes its depth clear; only a set
        // with no attachment at all has nothing to materialise.
        if self.pass_open || (self.pass.colors.is_empty() && self.pass.depth_stencil.is_none()) {
            return Ok(());
        }
        let color_clear = self
            .pass
            .colors
            .iter()
            .any(|color| color.load == LoadOp::Clear);
        let depth_clear = self.pass.depth_stencil.is_some_and(|depth| {
            depth.depth_load == LoadOp::Clear || depth.stencil_load == LoadOp::Clear
        });
        if !color_clear && !depth_clear {
            return Ok(());
        }
        self.open_pass("Clear (no following draw)")?;
        self.close_pass_split()
    }

    fn open_pass(&mut self, operation: &'static str) -> Result<(), ProducerError> {
        if self.pass_open {
            return Ok(());
        }
        // A graphics op needs an attachment to open a pass for: colour, or a
        // depth plane for a depth-only pass.
        if self.pass.colors.is_empty() && self.pass.depth_stencil.is_none() {
            return Err(ProducerError::NoRenderTargets { operation });
        }
        // A clear that no attachment consumed must execute before this pass's
        // work, never after it. This is self-reserving and may split.
        self.flush_pending_clears()?;
        // Ensure active descriptor heaps are re-emitted at the start of a new
        // segment (e.g., after `cut_segment` at a mid-list wait).
        if self.emitted_descriptor_heaps != self.descriptor_heaps
            && let Some(heaps) = self.descriptor_heaps
        {
            self.emit(CommandV3::SetDescriptorHeaps(heaps))?;
            self.emitted_descriptor_heaps = Some(heaps);
        }
        // Reserve the BeginRenderPass plus the slot the matching EndRenderPass
        // will need, so a pass always has room to close.
        self.make_room(2)?;
        self.commands
            .push(CommandV3::BeginRenderPass(BeginRenderPass {
                colors: self.pass.colors.clone(),
                depth_stencil: self.pass.depth_stencil,
            }));
        self.pass_open = true;
        // A new encoder starts with no state: everything bound is re-emitted.
        self.dirty = GraphicsDirty::all(&self.graphics);
        self.emitted_mesh_pipeline = None;
        Ok(())
    }

    /// Emits the graphics state a draw still owes, **inside** the open pass.
    ///
    /// This is the only producer of the graphics-only wire commands
    /// (`SetViewport`, `SetScissor`, `SetPrimitiveTopology`,
    /// `SetGraphicsPipeline`, `SetVertexBuffers`, `SetIndexBuffer`,
    /// `SetBlendFactor`, `SetStencilRef`), so they can never be recorded in
    /// the pending run that precedes a compute dispatch. `SetRootConstants`,
    /// `SetRootBufferView` and `SetDescriptorTable` are shared with compute on
    /// the wire; here they are the *graphics* root arguments, and only a
    /// dispatch's own preamble carries the compute ones.
    fn flush_graphics_state(&mut self, work: usize) -> Result<(), ProducerError> {
        self.flush_render_state(work, None)
    }

    fn flush_render_state(
        &mut self,
        work: usize,
        mesh_pipeline: Option<u64>,
    ) -> Result<(), ProducerError> {
        if !self.pass_open {
            // Unreachable from the recording entry points: they open the pass
            // before lowering. Refuse instead of emitting encoder state that
            // has no render encoder (and would be captured by a compute
            // segment) if that ever changes.
            return Err(ProducerError::unsupported_opcode(
                "graphics state outside a render pass",
                OP_BEGIN_RENDER_PASS,
            ));
        }
        let switch_family = self.emitted_mesh_pipeline != mesh_pipeline;
        if !self.dirty.any() && !switch_family {
            self.make_room(work)?;
            // A continuation re-dirties state even when this pass was clean.
            if !self.dirty.any() {
                return Ok(());
            }
        }
        // Reserve an upper bound for the whole state batch and for the `work`
        // commands the caller records after it. `make_room` also reserves the
        // open pass's `EndRenderPass`, so the push loop below never splits and
        // never separates state from the work command that needs it.
        //
        // The heap-slice tables are built once: they depend on the bound stage
        // layout and root bindings, neither of which `make_room`/a split
        // changes, so the same vector is both the reservation count and the
        // emitted commands.
        let emit_tables = self.dirty.pipeline || self.dirty.user_data || switch_family;
        let mut heap_tables = if emit_tables {
            self.staged_tables(RootSignatureStage::Graphics)?
        } else {
            Vec::new()
        };
        let pipeline_slots = usize::from(mesh_pipeline.is_some() && self.graphics.pipeline.is_none());
        let count = graphics_state_count(&self.graphics, &self.root_constant_blocks)
            .saturating_add(pipeline_slots)
            .saturating_add(work);
        if self.make_room(count.saturating_add(heap_tables.len()))? && !emit_tables {
            heap_tables = self.staged_tables(RootSignatureStage::Graphics)?;
            self.make_room(count.saturating_add(heap_tables.len()))?;
        }
        // A split re-dirties every state field; take the dirty set only after
        // the reservation so the continuation re-emits what it needs.
        let dirty = std::mem::take(&mut self.dirty);
        if dirty.viewport
            && let Some(viewport) = self.graphics.viewport
        {
            self.commands.push(CommandV3::SetViewport(viewport));
        }
        if dirty.scissor
            && let Some(scissor) = self.graphics.scissor
        {
            self.commands.push(CommandV3::SetScissor(scissor));
        }
        if dirty.topology
            && let Some(topology) = self.graphics.topology
        {
            self.commands
                .push(CommandV3::SetPrimitiveTopology(topology));
        }
        if let Some(pipeline_id) = mesh_pipeline {
            if self.emitted_mesh_pipeline != mesh_pipeline {
                self.commands
                    .push(CommandV3::SetMeshPipeline(PipelineRef { pipeline_id }));
                self.emitted_mesh_pipeline = mesh_pipeline;
            }
        } else if (dirty.pipeline || switch_family)
            && let Some(pipeline_id) = self.graphics.pipeline
        {
            self.commands
                .push(CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }));
            self.emitted_mesh_pipeline = None;
        }
        if dirty.vertex_buffers {
            for mut set in vertex_buffer_sets(&self.graphics.vertex_buffers) {
                if self.graphics.stage_user_data.is_some() {
                    set.start_slot |= victory_metal::wire_v3::TRANSLATED_VERTEX_SLOTS;
                }
                self.commands.push(CommandV3::SetVertexBuffers(set));
            }
        }
        if dirty.index
            && let Some(index) = self.graphics.index
        {
            self.commands.push(CommandV3::SetIndexBuffer(index));
        }
        if dirty.blend_factor
            && let Some(value) = self.graphics.blend_factor
        {
            self.commands
                .push(CommandV3::SetBlendFactor(BlendFactorValue { value }));
        }
        if dirty.stencil_ref
            && let Some(reference) = self.graphics.stencil_ref
        {
            // D3D12 takes a `UINT`; the stencil buffer compares 8 bits, so the
            // wire's `u8` carries exactly the value a comparison can see.
            self.commands.push(CommandV3::SetStencilRef(StencilRef {
                value: (reference & 0xff) as u8,
            }));
        }
        if dirty.user_data
            || dirty.pipeline
            || (switch_family && (mesh_pipeline.is_none() || self.graphics.stage_user_data.is_some()))
            || dirty.all_constants
            || !dirty.constants.is_empty()
        {
            let commands = match self.staged_constants_commands(RootSignatureStage::Graphics)? {
                Some(commands) => commands,
                None => self.constants_commands(RootSignatureStage::Graphics),
            };
            self.commands
                .extend(commands.into_iter().map(CommandV3::SetRootConstants));
        }
        if dirty.all_views {
            for view in self.graphics.views.values() {
                self.commands.push(CommandV3::SetRootBufferView(*view));
            }
        } else {
            for slot in dirty.views {
                if let Some(view) = self.graphics.views.get(&slot) {
                    self.commands.push(CommandV3::SetRootBufferView(*view));
                }
            }
        }
        let skip_heap = |register: &(u16, u16)| {
            heap_tables
                .iter()
                .any(|slice| slice.set - victory_metal::wire_v3::TRANSLATED_HEAP_SET == register.0)
        };
        if dirty.all_tables {
            for (register, table) in &self.graphics.tables {
                if !skip_heap(register) {
                    self.commands
                        .push(CommandV3::SetDescriptorTable(table.clone()));
                }
            }
        } else {
            for register in dirty.tables {
                if !skip_heap(&register)
                    && let Some(table) = self.graphics.tables.get(&register)
                {
                    self.commands
                        .push(CommandV3::SetDescriptorTable(table.clone()));
                }
            }
        }
        self.commands
            .extend(heap_tables.into_iter().map(CommandV3::SetDescriptorTable));
        Ok(())
    }

    /// The wire commands that re-state the whole compute block for one
    /// dispatch, **outside** any pass.
    ///
    /// Every dispatch re-emits the whole compute block: each compute segment
    /// is its own encoder, so a view, constant or table bound for an earlier
    /// segment is not visible to this one. Nothing here is graphics state and
    /// nothing here may run while a render pass is open — a dispatch closes
    /// the pass before it calls this.
    fn compute_state_commands(&mut self) -> Result<Vec<CommandV3>, ProducerError> {
        let constants = match self.staged_constants_commands(RootSignatureStage::Compute)? {
            Some(commands) => commands,
            None => self.constants_commands(RootSignatureStage::Compute),
        };
        let views: Vec<RootBufferView> = self.compute.views.values().copied().collect();
        let mut tables = self.staged_tables(RootSignatureStage::Compute)?;
        for table in self.compute.tables.values() {
            if !tables.iter().any(|slice| {
                slice.set >= victory_metal::wire_v3::TRANSLATED_HEAP_SET
                    && slice.set - victory_metal::wire_v3::TRANSLATED_HEAP_SET == table.set
            }) {
                tables.push(table.clone());
            }
        }
        let mut commands = Vec::with_capacity(constants.len() + views.len() + tables.len());
        commands.extend(constants.into_iter().map(CommandV3::SetRootConstants));
        commands.extend(views.into_iter().map(CommandV3::SetRootBufferView));
        commands.extend(tables.into_iter().map(CommandV3::SetDescriptorTable));
        Ok(commands)
    }

    /// Emits the compute pipeline (when it is not already current) and the full
    /// compute block for one dispatch, reserving the whole dispatch group so a
    /// split never separates the preamble from its dispatch.
    ///
    /// After a split `emitted_compute_pipeline` is cleared, so the pipeline is
    /// re-emitted into the continuation exactly as the sealed submission's
    /// dispatch had it. The caller then pushes the dispatch command itself,
    /// which fits in the one slot this reservation leaves free.
    fn begin_compute_dispatch(&mut self, pipeline_id: u64) -> Result<(), ProducerError> {
        self.validate_compute_views()?;
        if self.pass_open {
            // Unreachable: every compute entry point closes the pass first.
            // A compute bind inside a render pass would be encoded by the
            // render encoder and silently mis-bound.
            return Err(ProducerError::unsupported_opcode(
                "compute state inside an open render pass",
                OP_DISPATCH_3D,
            ));
        }
        // Build the whole preamble before reserving: a fallible build must not
        // leave a half-emitted state behind.
        let state = self.compute_state_commands()?;
        let pending_heaps = if self.emitted_descriptor_heaps != self.descriptor_heaps {
            self.descriptor_heaps
        } else {
            None
        };
        let extra_heaps = usize::from(pending_heaps.is_some());
        // Room for the state, optional heaps (restated after a segment cut),
        // the pipeline (restated after a split), and the dispatch command.
        self.make_room(state.len().saturating_add(2 + extra_heaps))?;
        if let Some(heaps) = pending_heaps {
            self.commands.push(CommandV3::SetDescriptorHeaps(heaps));
            self.emitted_descriptor_heaps = Some(heaps);
        }
        if self.emitted_compute_pipeline != Some(pipeline_id) {
            self.commands
                .push(CommandV3::SetComputePipeline(PipelineRef { pipeline_id }));
            self.emitted_compute_pipeline = Some(pipeline_id);
        }
        self.commands.extend(state);
        Ok(())
    }

    /// The buffer bindings a dispatch carries in `[[buffer(0)]]` order.
    ///
    /// The wire binds this list at `[[buffer(0)]]`, `[[buffer(1)]]`, ..., so
    /// only the contiguous run of root views from slot 0 can ride on the
    /// dispatch. Every view is also emitted as a stateful `SetRootBufferView`
    /// at its own slot, which covers a sparse set (a descriptor table or a
    /// root constant at an earlier slot) without mis-binding.
    fn compute_bindings(&self) -> Vec<BufferBinding> {
        self.compute
            .views
            .iter()
            .enumerate()
            .take(MAX_BINDINGS_PER_DISPATCH)
            .take_while(|(index, (slot, _))| usize::from(**slot) == *index)
            .map(|(_, (_, view))| BufferBinding {
                allocation_id: view.allocation_id,
                generation: view.generation,
                offset: view.offset,
                length: view.length,
            })
            .collect()
    }

    /// Makes a dispatch with no recorded buffer binding visible in telemetry.
    ///
    /// The producer cannot see a pipeline's declared root layout, so it cannot
    /// prove a kernel expected a buffer; it can prove the recording produced
    /// none. The named counter keeps that from being a silent empty dispatch
    /// (`Dispatch3d.bindings` empty and no compute descriptor table).
    fn note_unbound_dispatch(&self) {
        if self.compute.views.is_empty() && self.compute.tables.is_empty() {
            crate::native_metal::telemetry::note_compute_dispatch_without_bindings();
        }
    }
}

fn graphics_state_count(
    state: &GraphicsState,
    blocks: &BTreeMap<(bool, u16, u16), u32>,
) -> usize {
    let mut count = 0;
    if state.viewport.is_some() {
        count += 1;
    }
    if state.scissor.is_some() {
        count += 1;
    }
    if state.topology.is_some() {
        count += 1;
    }
    if state.pipeline.is_some() {
        count += 1;
    }
    count += vertex_buffer_run_count(&state.vertex_buffers);
    if state.index.is_some() {
        count += 1;
    }
    if state.blend_factor.is_some() {
        count += 1;
    }
    if state.stencil_ref.is_some() {
        count += 1;
    }
    // The packed block is one command when it fits the wire and one command
    // per placed slot otherwise; count both written and declared-only slots
    // as an upper bound.
    let mut constant_commands = 0;
    if !state.constants.is_empty() {
        constant_commands = 1;
        if state.constants.len() * 4 > MAX_ROOT_CONSTANT_BYTES_V3
            || blocks
                .keys()
                .any(|(graphics, _, space)| *graphics && *space == USER_DATA_SPACE as u16)
        {
            constant_commands = state
                .constants
                .len()
                .saturating_add(state.constants_layout.len())
                .max(1);
        }
    }
    let constant_commands = state
        .stage_user_data
        .as_ref()
        .map_or(constant_commands, |stages| stages.len());
    count + constant_commands + state.views.len() + state.tables.len()
}

/// Splits bound vertex slots into wire-sized contiguous runs.
fn vertex_buffer_sets(slots: &[Option<VertexBuffer>; MAX_VERTEX_SLOTS]) -> Vec<VertexBufferSet> {
    let mut sets = Vec::new();
    let mut slot = 0;
    while slot < slots.len() {
        if slots[slot].is_none() {
            slot += 1;
            continue;
        }
        let start = slot;
        let mut buffers = Vec::new();
        while slot < slots.len()
            && buffers.len() < MAX_VERTEX_BUFFERS
            && let Some(buffer) = slots[slot]
        {
            buffers.push(buffer);
            slot += 1;
        }
        sets.push(VertexBufferSet {
            start_slot: start as u16,
            buffers,
        });
    }
    sets
}

/// How many wire-sized runs [`vertex_buffer_sets`] would produce, without
/// building them.
///
/// [`graphics_state_count`] only needs the count; it runs on every draw, so it
/// must not allocate a set (and a buffer vector) just to call `.len()`.
fn vertex_buffer_run_count(slots: &[Option<VertexBuffer>; MAX_VERTEX_SLOTS]) -> usize {
    let mut runs = 0;
    let mut slot = 0;
    while slot < slots.len() {
        if slots[slot].is_none() {
            slot += 1;
            continue;
        }
        runs += 1;
        let mut buffers = 0;
        while slot < slots.len()
            && buffers < MAX_VERTEX_BUFFERS
            && slots[slot].is_some()
        {
            buffers += 1;
            slot += 1;
        }
    }
    runs
}

fn same_attachments(
    colors: &[ColorAttachment],
    next_colors: &[ColorAttachment],
    depth: &Option<DepthStencilAttachment>,
    next_depth: &Option<DepthStencilAttachment>,
) -> bool {
    let same_color = colors.len() == next_colors.len()
        && colors.iter().zip(next_colors).all(|(a, b)| {
            a.allocation_id == b.allocation_id
                && a.generation == b.generation
                && a.mip_level == b.mip_level
                && a.slice == b.slice
                && a.view_format == b.view_format
        });
    let same_depth = match (depth, next_depth) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.allocation_id == b.allocation_id
                && a.generation == b.generation
                && a.mip_level == b.mip_level
                && a.slice == b.slice
        }
        _ => false,
    };
    same_color && same_depth
}

/// Turns a root-argument refusal into a named producer error and counts it.
///
/// Every case is a call the translated root signature cannot address; the
/// title sees `E_NOTIMPL` with the argument's own operation name instead of a
/// binding that silently reaches the wrong parameter.
fn refuse_root_argument(error: RootArgumentError) -> ProducerError {
    match error {
        RootArgumentError::UnknownSpace { .. } => {
            root_argument_census::note(root_argument_census::UNKNOWN_SPACE);
            ProducerError::unsupported_opcode(
                "Set*Root*: the root argument names an unknown register space",
                OP_ROOT_CONSTANTS,
            )
        }
        RootArgumentError::SamplerNonSamplerSpace { .. } => {
            root_argument_census::note(root_argument_census::SAMPLER_NON_SAMPLER_SPACE);
            ProducerError::unsupported_opcode(
                "Set*RootDescriptorTable: a sampler table is outside the sampler space",
                OP_DESCRIPTOR_TABLE,
            )
        }
        RootArgumentError::ConstantsBeyondBlock { .. } => {
            root_argument_census::note(root_argument_census::CONSTANTS_BEYOND_BLOCK);
            ProducerError::unsupported_opcode(
                "Set*Root32BitConstants: the write is past the declared root-constant block",
                OP_ROOT_CONSTANTS,
            )
        }
        RootArgumentError::TooMany(_) => {
            root_argument_census::note(root_argument_census::PLAN_FULL);
            ProducerError::unsupported("Set*Root*: the root-argument plan is full")
        }
        _ => {
            root_argument_census::note(root_argument_census::MALFORMED);
            ProducerError::unsupported("Set*Root*: the root argument is malformed")
        }
    }
}

fn merge_constants(
    existing: &BTreeMap<u16, Vec<u8>>,
    slot: u32,
    values: &[u32],
    offset: u32,
) -> Result<Vec<u8>, ProducerError> {
    if slot > u32::from(u16::MAX) {
        return Err(ProducerError::unsupported_opcode(
            "SetRoot32BitConstants: slot out of range",
            OP_ROOT_CONSTANTS,
        ));
    }
    if values.is_empty() {
        return Err(ProducerError::unsupported_opcode(
            "SetRoot32BitConstants: no values",
            OP_ROOT_CONSTANTS,
        ));
    }
    let end = (offset as usize)
        .checked_add(values.len())
        .and_then(|words| words.checked_mul(4))
        .ok_or(ProducerError::unsupported_opcode(
            "SetRoot32BitConstants: offset overflow",
            OP_ROOT_CONSTANTS,
        ))?;
    if end > MAX_ROOT_CONSTANT_BYTES_V3 {
        return Err(ProducerError::unsupported_opcode(
            "SetRoot32BitConstants: more than 256 bytes",
            OP_ROOT_CONSTANTS,
        ));
    }
    let mut bytes = existing.get(&(slot as u16)).cloned().unwrap_or_default();
    if bytes.len() < end {
        bytes.resize(end, 0);
    }
    let start = offset as usize * 4;
    for (index, value) in values.iter().enumerate() {
        let at = start + index * 4;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

fn next_sequence() -> Result<u32, ProducerError> {
    let sequence = NEXT_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    if sequence == 0 {
        return Err(ProducerError::SequenceExhausted);
    }
    Ok(sequence)
}

/// Assigns the next session-wide sequence to `submission` unless it already
/// carries one.
///
/// This is the only place outside tests where a sequence is handed out.
/// [`MetalProducer::flush`] leaves the field unassigned, so an empty stream or
/// a submission a list drops before execution consumes nothing; both choke
/// points before the wire ([`MetalProducer::submit`] and
/// `NativeQueue::enqueue`) call this, and a submission that was already sent
/// keeps its sequence when it is retried, never renumbering it.
pub fn ensure_sequence(submission: &mut SubmissionV3) -> Result<u32, ProducerError> {
    if submission.sequence != UNASSIGNED_SEQUENCE {
        return Ok(submission.sequence);
    }
    let sequence = next_sequence()?;
    submission.sequence = sequence;
    Ok(sequence)
}

/// Resets the session sequence counter (tests only: it is process-global).
#[cfg(test)]
pub(crate) fn reset_sequences(start: u32) {
    NEXT_SEQUENCE.store(start, Ordering::Relaxed);
}

/// One finished submission and the root-argument plan its producer recorded.
///
/// The plan names the translated `(space, register, kind)` each title
/// root-parameter index feeds, which the wire's root commands cannot express;
/// the bridge encodes it beside the unchanged frame
/// ([`encode_root_arguments`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedSubmission {
    /// The closed list's version 3 submission.
    pub submission: SubmissionV3,
    /// Root arguments recorded while it was recorded, in set order.
    pub root_arguments: Vec<RootArgument>,
}

/// One ordered native segment produced by a command list (separated by any
/// `Wait32/64BitValueX` cuts), carrying its wire submissions, its entry memory
/// waits, and the bottom-of-pipe writes recorded before the cut/close.
#[derive(Debug)]
pub struct NativeSegment {
    /// Non-empty Wire v3 submissions of this segment, in recorded order.
    pub submissions: Vec<RecordedSubmission>,
    /// Guest-memory value waits that must hold before this segment runs.
    pub(crate) waits: Vec<crate::hold::ValueWait>,
    /// Bottom-of-pipe writes that take effect after this segment completes.
    pub(crate) writes: Vec<crate::native_metal::queue::BottomOfPipeWrite>,
}

/// One recorded list on the native path: its producer and the submissions
/// waiting for the bridge.
///
/// `list.rs` creates one when `VICTORY_BACKEND=metal`; `Close` flushes into
/// [`pending`](Self::take) and `Reset` starts the next generation. The
/// How many root-table slots a list remembers for the repeated-bind fast path.
pub(crate) const MAX_REMEMBERED_TABLE_SLOTS: usize = 64;

/// The last descriptor table a list recorded, for the repeated-bind fast path.
///
/// A title rebinds the same root table on every draw: `Set*RootDescriptorTable`
/// carries the same handle, slot, kind and enumerated entries thousands of
/// times. The first bind resolves and pins the table (and the list keeps its
/// pins until the queue retires the recording); a repeat with identical inputs
/// and an unchanged resolver generation reuses the resolved wire table and only
/// re-records the command, exactly as the base path recorded the same bytes.
#[derive(Clone, Debug)]
pub(crate) struct LastTableBind {
    pub handle: u64,
    pub slot: u16,
    pub kind: DescriptorKind,
    pub entries: Vec<DescriptorEntry>,
    pub table: DescriptorTableV3,
    pub resolver_generation: u64,
    /// The stage mask that read the slot when this bind was recorded.
    pub mask: u16,
    /// Bind order within the list, so a stage selects its newest applicable
    /// bind instead of the last table any stage wrote.
    pub generation: u64,
}

impl LastTableBind {
    /// Whether this memo answers `handle`/`slot`/`kind` with `entries`.
    #[inline]
    pub fn matches(
        &self,
        handle: u64,
        slot: u16,
        kind: DescriptorKind,
        entries: &[DescriptorEntry],
    ) -> bool {
        self.handle == handle
            && self.slot == slot
            && self.kind == kind
            && self.entries == entries
            && self.resolver_generation == crate::native_metal::bindings::resolver_generation()
    }
}

/// queue/bridge task drains the pending submissions; this crate never opens
/// a socket.
#[derive(Debug)]
pub struct MetalList {
    list_id: u64,
    generation: u32,
    producer: MetalProducer,
    pending_segments: Vec<NativeSegment>,
    current_waits: Vec<crate::hold::ValueWait>,
    current_writes: Vec<crate::native_metal::queue::BottomOfPipeWrite>,
    failed: Option<ProducerError>,
    failures: u64,
    /// Commands dropped since the list was created (cumulative, like
    /// [`failures`](Self::failures)).
    dropped: u64,
    /// The dropped-command histogram, in [`command_drop_census::NAMES`] order.
    dropped_kinds: [u64; command_drop_census::KINDS],
    /// The first dropped reason per `(operation, class)`, so each distinct
    /// refusal is named once instead of once per frame.
    named: BTreeSet<(&'static str, usize)>,
    /// The first dropped operation, for the per-close log line.
    first_drop: Option<&'static str>,
    /// The last recorded descriptor table per stage (`Graphics == 0`,
    /// `Compute == 1`), keyed by root slot and stage mask, for the
    /// repeated-bind fast path. An exact-key map keeps the common bind an
    /// O(log n) lookup instead of a scan of every remembered slot.
    last_table_binds: [std::collections::BTreeMap<(u16, u16), LastTableBind>; 2],
    /// Bind order for [`LastTableBind::generation`].
    last_table_generation: u64,
}

impl MetalList {
    /// Starts a list at generation 1.
    pub fn new(list_id: u64) -> Result<Self, ProducerError> {
        Ok(Self {
            list_id,
            generation: 1,
            producer: MetalProducer::new(list_id, 1)?,
            pending_segments: Vec::new(),
            current_waits: Vec::new(),
            current_writes: Vec::new(),
            failed: None,
            failures: 0,
            dropped: 0,
            dropped_kinds: [0; command_drop_census::KINDS],
            named: BTreeSet::new(),
            first_drop: None,
            last_table_binds: [std::collections::BTreeMap::new(), std::collections::BTreeMap::new()],
            last_table_generation: 0,
        })
    }

    /// The newest descriptor table of `stage` (`0` graphics, `1` compute)
    /// bound to root `slot` whose stage mask contains `mask`.
    ///
    /// A stage that reads the slot selects its own newest bind. The last table
    /// another stage wrote at the same root parameter is never returned for it;
    /// a title that binds only one table for every stage still sees that table
    /// (its mask contains every reader).
    #[inline]
    pub(crate) fn last_table_bind(
        &self,
        stage: usize,
        slot: u16,
        mask: u16,
    ) -> Option<&LastTableBind> {
        let binds = self.last_table_binds.get(stage)?;
        // The common case: this exact stage mask bound the slot before.
        if let Some(bind) = binds.get(&(slot, mask)) {
            return Some(bind);
        }
        // A bind recorded before the pipeline declared the slot serves every
        // stage, so a specific reader may still hit the global entry.
        if mask != ALL_STAGES
            && let Some(bind) = binds.get(&(slot, ALL_STAGES))
        {
            return Some(bind);
        }
        // Rare: several masks bound the same slot. Pick the newest applicable
        // one without putting a scan on the exact-hit path.
        binds
            .range((slot, 0)..=(slot, u16::MAX))
            .filter(|(_, bind)| mask == 0 || bind.mask & mask != 0)
            .max_by_key(|(_, bind)| bind.generation)
            .map(|(_, bind)| bind)
    }

    /// Remembers the descriptor table a bind just recorded, per root slot and
    /// stage mask.
    ///
    /// A title binds one table per root slot in a stable sequence, so keying
    /// by `(slot, mask)` makes the repeated bind of a draw hit. The list keeps
    /// at most [`MAX_REMEMBERED_TABLE_SLOTS`] entries; a title with more falls
    /// back to the descriptor-table cache for the rest.
    #[inline]
    pub(crate) fn set_last_table_bind(&mut self, stage: usize, mut bind: LastTableBind) {
        let Some(binds) = self.last_table_binds.get_mut(stage) else {
            return;
        };
        self.last_table_generation += 1;
        bind.generation = self.last_table_generation;
        let key = (bind.slot, bind.mask);
        if binds.contains_key(&key) || binds.len() < MAX_REMEMBERED_TABLE_SLOTS {
            binds.insert(key, bind);
        }
    }

    /// The producer calls record into.
    pub fn producer_mut(&mut self) -> &mut MetalProducer {
        &mut self.producer
    }

    /// The producer, read-only (the active descriptor heaps, ADR-064).
    pub const fn producer(&self) -> &MetalProducer {
        &self.producer
    }

    /// Remembers a refused call and counts the command it dropped.
    ///
    /// The refused call appended no command, so this drop is the whole blast
    /// radius: the rest of the list still submits. Every refusal is counted in
    /// [`failures`](Self::failures) and [`commands_dropped`](Self::commands_dropped);
    /// the first occurrence of each distinct `(operation, reason class)` is
    /// named in the log (counts only, no addresses), and the census is logged
    /// at powers of two, so repeating one refusal every frame stays bounded.
    pub fn note_error(&mut self, error: ProducerError) {
        self.failures += 1;
        let class = command_drop_census::class(&error);
        command_drop_census::note(&error, 1);
        self.dropped += 1;
        self.dropped_kinds[class] += 1;
        let operation = error.operation().unwrap_or(command_drop_census::NAMES[class]);
        if self.first_drop.is_none() {
            self.first_drop = Some(operation);
        }
        if self.named.insert((operation, class)) {
            tracing::warn!(
                operation,
                reason = command_drop_census::NAMES[class],
                %error,
                "VICTORY_BACKEND=metal: a call was dropped on its own; the rest of the list is kept"
            );
        }
        if self.failed.is_none() {
            self.failed = Some(error);
        }
    }

    /// Records `wait` on the active segment, sealing anything already recorded
    /// into its own earlier segment so mid-list waits preserve execution order.
    /// Returns `true` when an earlier non-empty segment was sealed.
    pub(crate) fn defer_wait(
        &mut self,
        wait: crate::hold::ValueWait,
    ) -> Result<bool, ProducerError> {
        let has_work = !self.producer.commands().is_empty()
            || !self.producer.finished_empty()
            || !self.producer.pending_clears_empty()
            || self.producer.pass_open()
            || !self.current_writes.is_empty();
        let cut = if has_work {
            let submissions = self.producer.cut_segment()?;
            let plan = self.producer.plan_for_submission();
            self.push_segment(submissions, plan);
            true
        } else {
            false
        };
        self.current_waits.push(wait);
        Ok(cut)
    }

    /// Stages a bottom-of-pipe write on the active segment so even a write-only
    /// command list executes its writebacks behind completion.
    pub(crate) fn defer_write(
        &mut self,
        address: u64,
        what: crate::queue::Written,
        bytes: usize,
    ) -> bool {
        if self.list_id == 0 || address == 0 || (bytes != 4 && bytes != 8) {
            return false;
        }
        self.current_writes
            .push(crate::native_metal::queue::BottomOfPipeWrite {
                address,
                what,
                bytes,
            });
        true
    }

    fn push_segment(&mut self, submissions: Vec<SubmissionV3>, root_arguments: Vec<RootArgument>) -> usize {
        let waits = std::mem::take(&mut self.current_waits);
        let writes = std::mem::take(&mut self.current_writes);
        let mut non_empty = Vec::new();
        let mut submitted = 0usize;
        for submission in submissions {
            let count = submission.commands.len();
            if count == 0 {
                // An empty stream is not a frame: it holds no sequence.
                continue;
            }
            debug_assert_eq!(
                submission.sequence, UNASSIGNED_SEQUENCE,
                "a list closes a submission before the transport assigns its sequence"
            );
            submitted += count;
            non_empty.push(RecordedSubmission {
                submission,
                root_arguments: root_arguments.clone(),
            });
        }
        if !non_empty.is_empty() || !waits.is_empty() || !writes.is_empty() {
            self.pending_segments.push(NativeSegment {
                submissions: non_empty,
                waits,
                writes,
            });
        }
        submitted
    }

    /// `Close`: flushes the commands that survived into the pending batch.
    ///
    /// A refused call appended no command, so it is dropped on its own and the
    /// commands the list did record are still submitted here — one refused call
    /// no longer discards a frame's recorded GPU work. The first refusal's
    /// error is still returned, so the title sees the failure HRESULT and knows
    /// the list did not run exactly as recorded; the count and reason class of
    /// what was dropped are published by [`command_drop_census`] and the
    /// per-close log line below. No command is invented and nothing is skipped
    /// silently.
    ///
    /// An empty stream without waits or bottom-of-pipe writes is not kept: it
    /// carries no work and holds no sequence, so dropping it cannot open a hole
    /// in the host's ledger.
    ///
    /// A list longer than the wire bound is streamed into several submissions
    /// (see [`MetalProducer::split_submission`]); every one is kept, in order,
    /// each with the root-argument plan that describes its bindings.
    pub fn close(&mut self) -> Result<(), ProducerError> {
        let refusal = self.failed.take();
        let submissions = match self.producer.flush_all() {
            Ok(submissions) => submissions,
            Err(error) => {
                // The flush itself could not finish, so the recorded stream
                // cannot become a submission: count what it loses, drop it and
                // report the failure. The first refused call still wins the
                // HRESULT: the title was told that failure first.
                let lost = u64::try_from(self.producer.commands().len())
                    .unwrap_or(u64::MAX)
                    .max(1);
                command_drop_census::note(&error, lost);
                self.dropped += lost;
                self.dropped_kinds[command_drop_census::class(&error)] += lost;
                self.current_waits.clear();
                self.current_writes.clear();
                self.producer.abandon();
                return Err(refusal.unwrap_or(error));
            }
        };
        // The plan the list recorded (plus the signature declarations it can
        // prove) travels with each submission it describes; it is encoded by
        // the bridge, not here. Every continuation re-states the same list-wide
        // root bindings, so the plan is the same for all of them.
        let root_arguments = self.producer.plan_for_submission();
        let submitted = self.push_segment(submissions, root_arguments);
        if self.dropped != 0 && self.dropped.is_power_of_two() {
            tracing::warn!(
                commands_dropped = self.dropped,
                commands_submitted = submitted,
                dropped_kinds = ?self.dropped_kinds,
                dropped_kind_names = ?command_drop_census::NAMES,
                first_drop = self.first_drop.unwrap_or("none"),
                "native list closed with dropped commands: the rest was submitted"
            );
        }
        match refusal {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// `Reset`: starts the next list generation and drops submissions the
    /// bridge did not take (the title reset before executing this list).
    ///
    /// The dropped submissions are still unassigned: `Close` never takes a
    /// sequence, the queue does at enqueue, so a reset before execution cannot
    /// desynchronise the host's ledger.
    ///
    /// The **compute** binding carries into the new generation. `D3D12` leaves
    /// command-list state undefined after `Reset`, and the title reuses one
    /// list for hundreds of generations, dispatching indirect compute on
    /// generations where it never binds a compute PSO. Carrying only compute
    /// (never graphics or mesh state) keeps every draw exactly as it was, and
    /// the carry ends at the next explicit compute bind or
    /// `SetPipelineState(NULL)`.
    pub fn reset(&mut self) -> Result<(), ProducerError> {
        if !self.pending_segments.is_empty() {
            tracing::debug!(
                count = self.pending_segments.len(),
                "native segments dropped by a list reset before the bridge took them"
            );
            debug_assert!(
                self.pending_segments
                    .iter()
                    .flat_map(|segment| &segment.submissions)
                    .all(|recorded| recorded.submission.sequence == UNASSIGNED_SEQUENCE),
                "a pending submission is dropped before the transport assigned it a sequence"
            );
        }
        self.pending_segments.clear();
        self.current_waits.clear();
        self.current_writes.clear();
        self.failed = None;
        self.last_table_binds = [std::collections::BTreeMap::new(), std::collections::BTreeMap::new()];
        let generation = self.generation.wrapping_add(1).max(1);
        self.generation = generation;
        let carried = self.producer.carried_compute();
        self.producer = MetalProducer::new(self.list_id, generation)?;
        self.producer.adopt_carried_compute(carried);
        Ok(())
    }

    /// Ordered segments finished by `Close` and not yet taken by the queue.
    pub fn take_segments(&mut self) -> Vec<NativeSegment> {
        std::mem::take(&mut self.pending_segments)
    }

    /// Submissions finished by `Close` and not yet taken by the bridge.
    ///
    /// The root-argument plans are left behind: a caller that only needs the
    /// frames uses this, one that carries the plan uses
    /// [`take_with_root_arguments`](Self::take_with_root_arguments).
    pub fn take(&mut self) -> Vec<SubmissionV3> {
        self.take_with_root_arguments()
            .into_iter()
            .map(|recorded| recorded.submission)
            .collect()
    }

    /// Submissions finished by `Close` with the root-argument plan each one
    /// recorded, for the transport that carries it.
    pub fn take_with_root_arguments(&mut self) -> Vec<RecordedSubmission> {
        std::mem::take(&mut self.pending_segments)
            .into_iter()
            .flat_map(|segment| segment.submissions)
            .collect()
    }

    /// The list's current producer generation.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// Refused calls since the list was created.
    pub fn failures(&self) -> u64 {
        self.failures
    }

    /// Commands dropped since the list was created.
    ///
    /// One per refused call, plus the commands a failed `flush` could not
    /// turn into a submission. The rest of each list is still submitted.
    pub const fn commands_dropped(&self) -> u64 {
        self.dropped
    }

    /// The dropped-command histogram, in
    /// [`command_drop_census::NAMES`] order.
    pub const fn commands_dropped_kinds(&self) -> [u64; command_drop_census::KINDS] {
        self.dropped_kinds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::GpuBackend;
    use victory_metal::wire_v3::{
        decode_submission_v3, DescriptorKind, IndirectCountBuffer, RootBufferView,
        OP_DESCRIPTOR_TABLE, OP_DRAW_INDEXED_INSTANCED, OP_END_RENDER_PASS,
        OP_EXECUTE_INDIRECT_DISPATCH, OP_EXECUTE_INDIRECT_DISPATCH_MESH,
        OP_EXECUTE_INDIRECT_DRAW, OP_EXECUTE_INDIRECT_DRAW_INDEXED, OP_ROOT_CONSTANTS,
        OP_SET_COMPUTE_PIPELINE, OP_SET_GRAPHICS_PIPELINE, OP_SET_MESH_PIPELINE,
        OP_SET_ROOT_BUFFER_VIEW,
    };

    fn resource(allocation_id: u64) -> ResourceId {
        ResourceId::new(allocation_id, 1).expect("test resource identity")
    }

    /// A kind 8 request as the table path would decode it for a BC1 texture.
    fn copy_registration(handle: u64) -> crate::resource::TextureTableRegistration {
        crate::resource::TextureTableRegistration {
            handle,
            dimension: 3,
            format: 70,
            usage: 0,
            sample_count: 1,
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// Cycle 40: a copy registers both of its textures, in copy order, before
    /// the command exists.
    #[test]
    fn a_copy_plan_registers_both_textures_before_the_copy() {
        let mut asked = Vec::new();
        let plan = MetalProducer::copy_registration_plan(
            &[
                ("source", resource(0x4000)),
                ("destination", resource(0x5000)),
            ],
            |base| {
                asked.push(base);
                Some(Ok(copy_registration(base)))
            },
        );
        assert_eq!(asked, vec![0x4000, 0x5000]);
        assert_eq!(
            plan.iter().map(|request| request.handle).collect::<Vec<_>>(),
            vec![0x4000, 0x5000]
        );
        assert!(plan.iter().all(|request| request.format == 70 && request.usage == 0));
    }

    /// A copied handle no live title texture starts at is skipped and counted,
    /// never fatal: the copy still proceeds, and the host's own `UnknownHandle`
    /// stays the refusal for a handle it really does not know.
    ///
    /// Cycle 40 measured the fatal form as a regression: the pre-boot gate
    /// registers its own textures, so a copy that names one no title texture
    /// starts at aborted frame 0 and the whole gate reported 0 frames.
    #[test]
    fn a_copy_plan_skips_a_handle_no_live_texture_starts_at() {
        let plan = MetalProducer::copy_registration_plan(
            &[
                ("source", resource(0x4000)),
                ("destination", resource(0x5000)),
            ],
            |base| (base == 0x5000).then(|| Ok(copy_registration(base))),
        );
        assert_eq!(
            plan.iter().map(|request| request.handle).collect::<Vec<_>>(),
            vec![0x5000],
            "the resolvable sibling still registers"
        );
    }

    /// A shape kind 8 cannot express is skipped for that handle only; the
    /// decode's own reason is logged at the call site and the census counts it.
    #[test]
    fn a_copy_plan_skips_a_shape_kind_eight_cannot_express() {
        let plan = MetalProducer::copy_registration_plan(
            &[
                ("source", resource(0x4000)),
                ("destination", resource(0x5000)),
            ],
            |base| match base {
                0x4000 => Some(Err("a texture format with no host code")),
                other => Some(Ok(copy_registration(other))),
            },
        );
        assert_eq!(
            plan.iter().map(|request| request.handle).collect::<Vec<_>>(),
            vec![0x5000],
            "an unrepresentable sibling must not drop the copy"
        );
    }

    fn targets() -> (Vec<RenderTarget>, Option<DepthTarget>) {
        (
            vec![
                RenderTarget::cleared(resource(0x1000), [0.0, 0.0, 0.0, 1.0]),
                RenderTarget::new(resource(0x2000)),
            ],
            Some(DepthTarget::new(resource(0x3000))),
        )
    }

    fn record_draw(producer: &mut MetalProducer) {
        // Every test that records an indexed draw must name an index buffer:
        // an indexed draw with no buffer ever bound is a named refusal now.
        if producer.graphics.index.is_none() {
            producer
                .set_index_buffer_at(0x20_0000, 1024, 57)
                .expect("test index buffer");
        }
        producer
            .draw_indexed(36, 1, 0, 0, 0)
            .expect("indexed draw recorded");
    }

    /// Flushes `producer` and assigns the sequence the transport would, so a
    /// test can encode the frame it just recorded.
    fn flush_for_wire(producer: &mut MetalProducer) -> SubmissionV3 {
        let mut submission = producer.flush().expect("flush");
        ensure_sequence(&mut submission).expect("the transport assigns a sequence");
        submission
    }

    /// The ARM64 host planner (the real encoder-segment rules) accepts the
    /// recorded stream. Only builds where the host exists can check this.
    #[cfg(target_os = "macos")]
    fn assert_host_planner_accepts(commands: &[CommandV3]) {
        victory_metal::macos::render::plan_encoder_segments(commands)
            .expect("the host planner accepts the recorded mesh pass");
    }

    /// A non-empty heap set the producer records as list-wide state (ADR-064).
    fn test_heaps(generation: u32) -> DescriptorHeapsV3 {
        DescriptorHeapsV3 {
            cbv_srv_uav: Some(victory_metal::wire_v3::DescriptorHeapRefV3 {
                allocation_id: 0x31,
                generation,
                offset: 128,
                gpu_base: 0x1_0000_0000,
                stride: 32,
                count: 1024,
                active: true,
            }),
            sampler: Some(victory_metal::wire_v3::DescriptorHeapRefV3 {
                allocation_id: 0x32,
                generation,
                offset: 0,
                gpu_base: 0x2_0000_0000,
                stride: 16,
                count: 64,
                active: true,
            }),
        }
    }

    /// Commands whose opcode can only execute on a render encoder.
    ///
    /// `SetRootConstants`, `SetRootBufferView` and `SetDescriptorTable` are
    /// shared by both stages on the wire, so they are deliberately absent: the
    /// producer's segment discipline (graphics root state only inside a pass,
    /// compute root state only in a dispatch preamble) is what keeps a
    /// *graphics* root argument out of a compute segment.
    #[cfg(target_os = "macos")]
    fn is_graphics_only(command: &CommandV3) -> bool {
        matches!(
            command,
            CommandV3::SetViewport(_)
                | CommandV3::SetScissor(_)
                | CommandV3::SetPrimitiveTopology(_)
                | CommandV3::SetVertexBuffers(_)
                | CommandV3::SetIndexBuffer(_)
                | CommandV3::SetGraphicsPipeline(_)
                | CommandV3::SetMeshPipeline(_)
                | CommandV3::SetBlendFactor(_)
                | CommandV3::SetStencilRef(_)
                | CommandV3::SetBlendState(_)
                | CommandV3::SetDepthStencilState(_)
                | CommandV3::SetRasterizerState(_)
                | CommandV3::DispatchMesh(_)
                | CommandV3::ExecuteIndirectDispatchMesh(_)
                | CommandV3::Draw(_)
                | CommandV3::DrawIndexed(_)
                | CommandV3::DrawInstanced(_)
                | CommandV3::DrawIndexedInstanced(_)
                | CommandV3::ExecuteIndirectDraw(_)
                | CommandV3::ExecuteIndirectDrawIndexed(_)
                | CommandV3::BeginRenderPass(_)
                | CommandV3::EndRenderPass
                | CommandV3::ClearRenderTargetView(_)
                | CommandV3::ClearDepthStencilView(_)
        )
    }

    /// Commands the host's compute encoder accepts (`prepare_compute_segment`).
    ///
    /// `SetDescriptorHeaps` is list-wide state with no GPU work of its own
    /// (ADR-064): the guest resolves every table entry before the wire, so the
    /// command only carries heap identity. It is the one command a compute
    /// range may hold that is not compute-only, and the host executor accepts
    /// it there in both places (`prepare_compute_segment`/`prepare_render_segment`);
    /// the C22-HOST planner fix owns keeping it out of a compute *range*.
    #[cfg(target_os = "macos")]
    fn is_compute_legal(command: &CommandV3) -> bool {
        matches!(
            command,
            CommandV3::SetComputePipeline(_)
                | CommandV3::SetPipeline(_)
                | CommandV3::SetRootConstants(_)
                | CommandV3::SetRootBufferView(_)
                | CommandV3::SetDescriptorTable(_)
                | CommandV3::Dispatch1d(_)
                | CommandV3::Dispatch3d(_)
                | CommandV3::ExecuteIndirectDispatch(_)
                | CommandV3::ResourceBarrier(_)
                | CommandV3::SetDescriptorHeaps(_)
        )
    }

    /// Asserts every compute segment in `plan` is clean: compute-legal
    /// commands only, and never a graphics-only one. Returns the per-compute
    /// segment `(dispatch_count, has_compute_pipeline_before_first_dispatch)`.
    #[cfg(target_os = "macos")]
    fn assert_compute_segments_are_clean(
        commands: &[CommandV3],
        plan: &[victory_metal::macos::render::Segment],
    ) -> Vec<(usize, bool)> {
        use victory_metal::macos::render::SegmentKind;

        let mut summary = Vec::new();
        for segment in plan {
            let SegmentKind::Compute(range) = &segment.kind else {
                continue;
            };
            let mut dispatches = 0usize;
            let mut pipeline_before_first_dispatch = false;
            for index in range.clone() {
                let command = &commands[index];
                assert!(
                    !is_graphics_only(command),
                    "command {index} ({command:?}) is graphics-only but sits in compute range {range:?}"
                );
                assert!(
                    is_compute_legal(command),
                    "command {index} ({command:?}) is not executable in a compute segment"
                );
                match command {
                    CommandV3::Dispatch3d(_) | CommandV3::ExecuteIndirectDispatch(_) => {
                        dispatches += 1;
                    }
                    CommandV3::SetComputePipeline(_) if dispatches == 0 => {
                        pipeline_before_first_dispatch = true;
                    }
                    _ => {}
                }
            }
            summary.push((dispatches, pipeline_before_first_dispatch));
        }
        summary
    }

    #[test]
    fn recorded_sequence_flushes_in_wire_order() {
        let mut producer = MetalProducer::new(7, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer
            .set_viewport(0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0)
            .expect("viewport");
        producer
            .set_scissor_edges(0, 0, 1920, 1080)
            .expect("scissor");
        producer.set_pipeline(0x900).expect("pipeline");
        producer
            .set_vertex_buffers_at(
                0,
                &[VertexBufferView {
                    address: 0x10_0000,
                    size: 1024,
                    stride: 32,
                }],
            )
            .expect("vertex buffer");
        record_draw(&mut producer);
        producer
            .resource_barrier(&[BarrierEntry {
                allocation_id: 0x2000,
                generation: 1,
                offset: 0,
                length: 64,
                before_state: 0x4,
                after_state: 0x20,
            }])
            .expect("barrier");
        producer
            .copy_buffer(resource(0x4000), 0, resource(0x5000), 0, 256)
            .expect("copy");
        producer.present(3, 1).expect("present");

        let mut submission = producer.flush().expect("flush");
        assert_eq!(
            submission.list,
            Some(ListIdentity {
                list_id: 7,
                list_generation: 1
            })
        );
        assert_eq!(
            submission.sequence, UNASSIGNED_SEQUENCE,
            "flush leaves the sequence to the transport, which assigns it once"
        );
        ensure_sequence(&mut submission).expect("the transport assigns a sequence");
        assert!(submission.sequence >= 1);
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_VIEWPORT,
                OP_SET_SCISSOR,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_VERTEX_BUFFERS,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
                OP_RESOURCE_BARRIER,
                OP_COPY_BUFFER,
                OP_PRESENT,
            ]
        );

        match &submission.commands[0] {
            CommandV3::BeginRenderPass(pass) => {
                assert_eq!(pass.colors.len(), 2);
                assert_eq!(pass.colors[0].allocation_id, 0x1000);
                assert_eq!(pass.colors[0].load, LoadOp::Clear);
                assert_eq!(pass.colors[0].clear_color, [0.0, 0.0, 0.0, 1.0]);
                assert_eq!(pass.colors[1].allocation_id, 0x2000);
                assert_eq!(pass.colors[1].load, LoadOp::Load);
                assert_eq!(
                    pass.depth_stencil.map(|depth| depth.allocation_id),
                    Some(0x3000)
                );
            }
            other => panic!("first command is {other:?}"),
        }
        match &submission.commands[6] {
            CommandV3::DrawIndexedInstanced(draw) => {
                assert_eq!(draw.index_count_per_instance, 36);
                assert_eq!(draw.instance_count, 1);
            }
            other => panic!("seventh command is {other:?}"),
        }
        match &submission.commands[9] {
            CommandV3::CopyBuffer(copy) => {
                assert_eq!(copy.src_allocation_id, 0x4000);
                assert_eq!(copy.dst_allocation_id, 0x5000);
                assert_eq!(copy.length, 256);
            }
            other => panic!("tenth command is {other:?}"),
        }
        match &submission.commands[10] {
            CommandV3::Present(present) => {
                assert_eq!(present.surface_id, 3);
                assert_eq!(present.sync_interval, 1);
            }
            other => panic!("last command is {other:?}"),
        }
    }

    #[test]
    fn pipeline_changes_do_not_split_the_pass() {
        let mut producer = MetalProducer::new(8, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("first pipeline");
        record_draw(&mut producer);
        producer.set_pipeline(0x901).expect("second pipeline");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_SET_GRAPHICS_PIPELINE,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
    }

    /// A mesh pass the title records as `OMSetRenderTargets` + `DispatchMesh`
    /// with no intervening draw still opens and closes its render pass.
    #[test]
    fn a_mesh_dispatch_opens_and_records_its_render_pass() {
        let mut producer = MetalProducer::new(22, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_mesh_pipeline(0x902).expect("mesh pipeline");
        producer.dispatch_mesh(4, 2, 1).expect("mesh dispatch");
        assert!(
            producer.has_open_pass(),
            "a mesh dispatch opens the pass it needs"
        );

        let mut sink = RecordingSink::new();
        producer.submit(&mut sink).expect("submit");
        assert_eq!(sink.submissions().len(), 1, "one mesh pass, one submission");
        let submission = &sink.submissions()[0];
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_MESH_PIPELINE,
                OP_DISPATCH_MESH,
                OP_END_RENDER_PASS,
            ]
        );
        match &submission.commands[2] {
            CommandV3::DispatchMesh(mesh) => {
                assert_eq!(mesh.pipeline_id, 0x902);
                assert_eq!(mesh.group_counts, [4, 2, 1]);
            }
            other => panic!("the third command is {other:?}"),
        }
        let bytes = MetalProducer::encode(submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), *submission);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A mesh dispatch with no targets to open a pass for is refused, and the
    /// refusal names the operation instead of recording a partial pass.
    #[test]
    fn a_mesh_dispatch_without_render_targets_is_refused_by_name() {
        let mut producer = MetalProducer::new(23, 1).expect("producer");
        producer.set_mesh_pipeline(0x902).expect("mesh pipeline");
        let error = producer
            .dispatch_mesh(1, 1, 1)
            .expect_err("a mesh dispatch needs a render pass");
        assert!(matches!(
            error,
            ProducerError::NoRenderTargets {
                operation: "DispatchMesh"
            }
        ));
        assert!(error.to_string().contains("DispatchMesh"));
        assert!(
            producer.commands().is_empty(),
            "a refusal records no command"
        );
    }

    #[test]
    fn a_mesh_dispatch_without_a_mesh_pipeline_is_refused() {
        let mut producer = MetalProducer::new(24, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        let error = producer
            .dispatch_mesh(1, 1, 1)
            .expect_err("a mesh dispatch needs a mesh pipeline");
        assert!(matches!(
            error,
            ProducerError::MissingPipeline { stage: "mesh" }
        ));
    }

    /// `SetMeshPipeline` clears the host's graphics pipeline selection, so the
    /// draw that follows re-emits `SetGraphicsPipeline` in the same pass.
    #[test]
    fn a_graphics_draw_after_a_mesh_dispatch_keeps_the_pass_open() {
        let mut producer = MetalProducer::new(25, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        producer.set_mesh_pipeline(0x902).expect("mesh pipeline");
        producer.dispatch_mesh(1, 1, 1).expect("mesh dispatch");
        record_draw(&mut producer);
        assert!(
            producer.has_open_pass(),
            "the draw joins the mesh pass instead of splitting it"
        );

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_MESH_PIPELINE,
                OP_DISPATCH_MESH,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// An indirect mesh dispatch executes inside a render pass: the producer
    /// opens `BeginRenderPass`, emits `SetMeshPipeline` before the indirect
    /// command, and keeps the pass open for a following draw.
    #[test]
    fn an_indirect_mesh_dispatch_opens_the_pass_and_a_draw_joins_it() {
        let mut producer = MetalProducer::new(26, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_mesh_pipeline(0xa00).expect("mesh pipeline");
        producer
            .execute_indirect_dispatch_mesh(0xa00, arguments(3, false))
            .expect("indirect mesh dispatch");
        assert!(
            producer.has_open_pass(),
            "an indirect mesh dispatch opens the pass it executes in"
        );

        producer.set_pipeline(0x900).expect("graphics pipeline");
        record_draw(&mut producer);
        assert!(
            producer.has_open_pass(),
            "the draw joins the indirect mesh pass instead of splitting it"
        );

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_MESH_PIPELINE,
                OP_EXECUTE_INDIRECT_DISPATCH_MESH,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        let position = |wanted: u16| {
            opcodes
                .iter()
                .position(|opcode| *opcode == wanted)
                .unwrap_or_else(|| panic!("opcode {wanted} is missing from {opcodes:?}"))
        };
        assert!(
            position(OP_BEGIN_RENDER_PASS) < position(OP_SET_MESH_PIPELINE),
            "the mesh pipeline is selected inside the pass"
        );
        assert!(
            position(OP_SET_MESH_PIPELINE) < position(OP_EXECUTE_INDIRECT_DISPATCH_MESH),
            "SetMeshPipeline must precede ExecuteIndirect"
        );
        assert!(
            position(OP_EXECUTE_INDIRECT_DISPATCH_MESH) < position(OP_DRAW_INDEXED_INSTANCED),
            "the following draw stays in the same pass"
        );
        assert_eq!(
            opcodes
                .iter()
                .filter(|opcode| **opcode == OP_END_RENDER_PASS)
                .count(),
            1,
            "the pass closes once, at flush"
        );
        match &submission.commands[2] {
            CommandV3::ExecuteIndirectDispatchMesh(dispatch) => {
                assert_eq!(dispatch.pipeline_id, 0xa00);
                assert_eq!(dispatch.arguments.max_count, 3);
            }
            other => panic!("the third command is {other:?}"),
        }
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    #[test]
    fn indirect_mesh_binds_its_user_data_after_selecting_the_mesh_pipeline() {
        let mut producer = drawable(0xc68);
        producer.set_mesh_pipeline(0xc682).unwrap();
        producer.bind_stage_user_data(
            RootSignatureStage::Graphics,
            Arc::from(vec![StageUserData {
                stage: UserDataStage::Mesh,
                dwords: 1,
                entries: Vec::new(),
                title_memory: false,
                tables: Vec::new(),
            }]),
        );
        producer
            .execute_indirect_dispatch_mesh(
                0xc682,
                IndirectArguments {
                    allocation_id: 0xc685,
                    generation: 1,
                    offset: 0,
                    max_count: 1,
                    count: None,
                },
            )
            .unwrap();
        let submission = producer.flush().unwrap();
        let commands = &submission.commands;
        assert!(!commands.iter().any(|command| matches!(command, CommandV3::SetGraphicsPipeline(_))));
        let state_then_dispatch = commands.windows(3).any(|commands| {
            matches!(
                commands,
                [
                    CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: 0xc682 }),
                    CommandV3::SetRootConstants(constants),
                    CommandV3::ExecuteIndirectDispatchMesh(_),
                ] if constants.slot == UserDataStage::Mesh as u16
            )
        });
        assert!(state_then_dispatch);
    }

    /// An indirect mesh dispatch into an already open pass joins it: no second
    /// `BeginRenderPass` is recorded.
    #[test]
    fn an_indirect_mesh_dispatch_joins_an_open_pass() {
        let mut producer = MetalProducer::new(27, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        record_draw(&mut producer);
        assert!(producer.has_open_pass(), "the draw opened the pass");

        producer.set_mesh_pipeline(0xa00).expect("mesh pipeline");
        producer
            .execute_indirect_dispatch_mesh(0xa00, arguments(1, false))
            .expect("indirect mesh dispatch");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes
                .iter()
                .filter(|opcode| **opcode == OP_BEGIN_RENDER_PASS)
                .count(),
            1,
            "the indirect mesh joins the open pass: {opcodes:?}"
        );
        assert_eq!(
            opcodes
                .iter()
                .filter(|opcode| **opcode == OP_END_RENDER_PASS)
                .count(),
            1,
            "one pass, one close: {opcodes:?}"
        );
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// An indirect mesh dispatch with no pipeline handle is refused before it
    /// can open a pass, so no partial stream is recorded.
    #[test]
    fn an_indirect_mesh_dispatch_without_a_pipeline_handle_is_refused() {
        let mut producer = MetalProducer::new(28, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        let error = producer
            .execute_indirect_dispatch_mesh(0, arguments(1, false))
            .expect_err("an indirect mesh dispatch needs a pipeline");
        assert!(matches!(
            error,
            ProducerError::InvalidResource {
                operation: "ExecuteIndirect(mesh)"
            }
        ));
        assert!(!producer.has_open_pass(), "the refusal opens no pass");
        assert!(
            producer.commands().is_empty(),
            "the refusal records no command"
        );
    }

    #[test]
    fn render_target_changes_split_the_pass() {
        let mut producer = MetalProducer::new(9, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);

        let (other, other_depth) = (
            vec![RenderTarget::new(resource(0x6000))],
            Some(DepthTarget::new(resource(0x7000))),
        );
        producer
            .set_render_targets(&other, other_depth)
            .expect("new render targets");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        let begins: Vec<&BeginRenderPass> = submission
            .commands
            .iter()
            .filter_map(|command| match command {
                CommandV3::BeginRenderPass(pass) => Some(pass),
                _ => None,
            })
            .collect();
        assert_eq!(begins.len(), 2);
        assert_eq!(begins[0].colors[0].allocation_id, 0x1000);
        assert_eq!(begins[1].colors[0].allocation_id, 0x6000);
    }

    #[test]
    fn clears_for_distinct_mips_keep_their_own_values() {
        let mut producer = MetalProducer::new(0xc688, 1).unwrap();
        let texture = ResourceId::new(0xc688, 1).unwrap();
        producer
            .clear_depth_stencil_subresource(texture, (1, 0), true, 0.25, false, 0)
            .unwrap();
        producer
            .clear_depth_stencil_subresource(texture, (2, 0), true, 0.75, false, 0)
            .unwrap();
        let submission = producer.flush().unwrap();
        let clears: Vec<_> = submission.commands.iter().filter_map(|command| {
            let CommandV3::BeginRenderPass(pass) = command else {
                return None;
            };
            pass.depth_stencil
                .map(|attachment| (attachment.mip_level, attachment.clear_depth))
        }).collect();
        assert_eq!(clears, vec![(1, 0.25), (2, 0.75)]);
    }

    #[test]
    fn rtv_format_change_splits_pass_and_preserves_clear_view() {
        let mut producer = MetalProducer::new(9, 1).unwrap();
        producer.set_pipeline(0x900).unwrap();
        let resource = ResourceId::new(0x1000, 1).unwrap();
        let linear = RenderTarget { view_format: 28, ..RenderTarget::new(resource) };
        let srgb = RenderTarget { view_format: 29, ..linear };
        producer.set_render_targets(&[linear], None).unwrap();
        record_draw(&mut producer);
        producer.set_render_targets(&[srgb], None).unwrap();
        producer.clear_render_target_view(resource, 28, [0.25, 0.5, 1.0, 1.0]).unwrap();
        record_draw(&mut producer);
        let submission = producer.flush().unwrap();
        let passes = passes(&submission.commands);
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[0].colors[0].view_format, 28);
        assert_eq!(passes[1].colors[0].view_format, 28);
        assert_eq!(passes[1].colors[0].load, LoadOp::Clear);
        assert_eq!(passes[2].colors[0].view_format, 29);
        assert_eq!(passes[2].colors[0].load, LoadOp::Load);
    }

    /// The colour attachments of the passes in `commands`, by load action.
    fn passes(commands: &[CommandV3]) -> Vec<&BeginRenderPass> {
        commands
            .iter()
            .filter_map(|command| match command {
                CommandV3::BeginRenderPass(pass) => Some(pass),
                _ => None,
            })
            .collect()
    }

    /// How many encoded passes clear at least one colour attachment.
    fn clear_passes(commands: &[CommandV3]) -> usize {
        passes(commands)
            .into_iter()
            .filter(|pass| pass.colors.iter().any(|color| color.load == LoadOp::Clear))
            .count()
    }

    /// `ClearRenderTargetView` names a descriptor, not a bound slot: a title may
    /// clear before `OMSetRenderTargets`. The clear becomes the pass's load
    /// action and the command list carries no separate clear pass.
    #[test]
    fn a_clear_before_the_bind_clears_only_that_pass() {
        let mut producer = MetalProducer::new(30, 1).expect("producer");
        let clear_color = [0.25, 0.5, 0.75, 1.0];
        producer
            .clear_render_target(resource(0x1000), clear_color)
            .expect("a clear before the bind is expressible");
        assert!(
            producer.commands().is_empty(),
            "a pending clear records no command yet"
        );

        producer
            .set_render_targets(&[RenderTarget::new(resource(0x1000))], None)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes.len(), 1, "the clear folds into the draw's pass");
        assert_eq!(
            clear_passes(&submission.commands),
            1,
            "exactly one clear pass: {opcodes:?}"
        );
        assert_eq!(passes[0].colors.len(), 1);
        assert_eq!(passes[0].colors[0].allocation_id, 0x1000);
        assert_eq!(passes[0].colors[0].load, LoadOp::Clear);
        assert_eq!(passes[0].colors[0].store, StoreOp::Store);
        assert_eq!(passes[0].colors[0].clear_color, clear_color.map(f64::from));
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A clear whose target is never bound and never drawn still takes effect:
    /// it is encoded once as a single-attachment clear pass at flush.
    #[test]
    fn a_clear_with_no_bind_and_no_draw_is_still_encoded_once() {
        let mut producer = MetalProducer::new(31, 1).expect("producer");
        producer
            .clear_render_target(resource(0x1100), [1.0, 0.0, 0.0, 1.0])
            .expect("pending clear");

        let mut submission = producer.flush().expect("flush");
        super::ensure_sequence(&mut submission).expect("sequence");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![OP_BEGIN_RENDER_PASS, OP_END_RENDER_PASS],
            "one standalone clear pass, no draws"
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes.len(), 1);
        assert_eq!(passes[0].colors.len(), 1);
        assert_eq!(passes[0].colors[0].allocation_id, 0x1100);
        assert_eq!(passes[0].colors[0].load, LoadOp::Clear);
        assert_eq!(passes[0].colors[0].store, StoreOp::Store);
        assert_eq!(
            passes[0].colors[0].clear_color,
            [1.0, 0.0, 0.0, 1.0].map(f64::from)
        );
        assert!(passes[0].depth_stencil.is_none());
        assert_eq!(clear_passes(&submission.commands), 1);

        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A clear issued while the target is already in an open pass closes that
    /// pass, encodes the clear as its own pass, and the next draw reopens the
    /// same attachment with `LoadOp::Load`. The clear is never dropped and never
    /// moves after the draw that follows it.
    #[test]
    fn a_clear_inside_an_open_pass_is_encoded_as_its_own_pass() {
        let mut producer = MetalProducer::new(32, 1).expect("producer");
        let target = resource(0x1000);
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);
        assert!(producer.has_open_pass(), "the draw opened the pass");

        producer
            .clear_render_target(target, [0.0, 1.0, 0.0, 1.0])
            .expect("an in-pass clear is expressible");
        assert!(
            !producer.has_open_pass(),
            "the pass closes so the clear keeps its place in the stream"
        );
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ],
            "draw, standalone clear, then the reopened draw"
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[0].colors[0].load, LoadOp::Load);
        assert_eq!(passes[1].colors[0].allocation_id, 0x1000);
        assert_eq!(passes[1].colors[0].load, LoadOp::Clear);
        assert_eq!(passes[1].colors[0].store, StoreOp::Store);
        assert_eq!(
            passes[1].colors[0].clear_color,
            [0.0, 1.0, 0.0, 1.0].map(f64::from)
        );
        assert_eq!(
            passes[2].colors[0].load,
            LoadOp::Load,
            "the reopened pass loads the cleared content"
        );
        assert_eq!(
            clear_passes(&submission.commands),
            1,
            "the clear is encoded once: {opcodes:?}"
        );
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// Clearing and binding the same target twice applies each recorded clear
    /// exactly once: a pending clear is consumed by the bind that uses it and
    /// is not re-emitted as a standalone pass.
    #[test]
    fn clearing_and_binding_the_same_target_twice_clears_once_per_clear() {
        let mut producer = MetalProducer::new(33, 1).expect("producer");
        let target = resource(0x1200);
        producer
            .clear_render_target(target, [1.0, 0.0, 0.0, 1.0])
            .expect("pending red clear");
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("first bind");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);

        producer
            .clear_render_target(target, [0.0, 0.0, 1.0, 1.0])
            .expect("in-pass blue clear");
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("second bind");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[0].colors[0].load, LoadOp::Clear);
        assert_eq!(
            passes[0].colors[0].clear_color,
            [1.0, 0.0, 0.0, 1.0].map(f64::from)
        );
        assert_eq!(passes[1].colors[0].load, LoadOp::Clear);
        assert_eq!(
            passes[1].colors[0].clear_color,
            [0.0, 0.0, 1.0, 1.0].map(f64::from)
        );
        assert_eq!(passes[2].colors[0].load, LoadOp::Load);
        assert_eq!(
            clear_passes(&submission.commands),
            2,
            "one clear per recorded clear, not one per bind: {opcodes:?}"
        );
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A single clear must survive a bind that replaces the recorded set: the
    /// clear is materialised when the second bind arrives, and the draw that
    /// follows loads the cleared content instead of clearing it again.
    #[test]
    fn one_clear_bound_twice_clears_once() {
        let mut producer = MetalProducer::new(37, 1).expect("producer");
        let target = resource(0x1300);
        producer
            .clear_render_target(target, [0.0, 0.5, 1.0, 1.0])
            .expect("pending clear");
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("first bind");
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("second bind");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ],
            "the clear is encoded once, then the draw's pass loads it"
        );
        assert_eq!(
            clear_passes(&submission.commands),
            1,
            "binding the target twice must not clear it twice"
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes[0].colors[0].load, LoadOp::Clear);
        assert_eq!(passes[1].colors[0].load, LoadOp::Load);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// `ClearDepthStencilView` before the bind clears the depth/stencil planes
    /// through the pass's load actions, like the colour clear.
    #[test]
    fn a_depth_clear_before_the_bind_clears_the_pass() {
        let mut producer = MetalProducer::new(34, 1).expect("producer");
        producer
            .clear_depth_stencil(resource(0x3000), true, 0.25, true, 9)
            .expect("a depth clear before the bind is expressible");
        assert!(producer.commands().is_empty());
        producer
            .set_render_targets(
                &[RenderTarget::new(resource(0x1000))],
                Some(DepthTarget::new(resource(0x3000))),
            )
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        let depth = passes(&submission.commands)[0]
            .depth_stencil
            .expect("the pass keeps its depth attachment");
        assert_eq!(depth.allocation_id, 0x3000);
        assert_eq!(depth.depth_load, LoadOp::Clear);
        assert_eq!(depth.depth_store, StoreOp::Store);
        assert_eq!(depth.clear_depth, 0.25);
        assert_eq!(depth.stencil_load, LoadOp::Clear);
        assert_eq!(depth.stencil_store, StoreOp::Store);
        assert_eq!(depth.clear_stencil, 9);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A depth/stencil clear inside an open pass closes it and is encoded as
    /// its own pass, anchored on the pass's first colour attachment (the wire
    /// has no depth-only pass).
    #[test]
    fn a_depth_clear_inside_an_open_pass_is_encoded_as_its_own_pass() {
        let mut producer = MetalProducer::new(35, 1).expect("producer");
        producer
            .set_render_targets(
                &[RenderTarget::new(resource(0x1000))],
                Some(DepthTarget::new(resource(0x3000))),
            )
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);
        producer
            .clear_depth_stencil(resource(0x3000), true, 1.0, false, 0)
            .expect("an in-pass depth clear is expressible");
        assert!(!producer.has_open_pass());
        record_draw(&mut producer);

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
            ]
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[1].colors.len(), 1);
        assert_eq!(passes[1].colors[0].allocation_id, 0x1000);
        assert_eq!(
            passes[1].colors[0].load,
            LoadOp::Load,
            "the anchor colour is preserved"
        );
        assert_eq!(passes[1].colors[0].store, StoreOp::Store);
        let depth = passes[1]
            .depth_stencil
            .expect("the clear pass carries the depth target");
        assert_eq!(depth.allocation_id, 0x3000);
        assert_eq!(depth.depth_load, LoadOp::Clear);
        assert_eq!(depth.depth_store, StoreOp::Store);
        assert_eq!(
            depth.stencil_load,
            LoadOp::Load,
            "only the flagged plane clears"
        );
        let reopened = passes[2]
            .depth_stencil
            .expect("the reopened pass keeps its depth attachment");
        assert_eq!(reopened.depth_load, LoadOp::Load);
        assert_eq!(reopened.stencil_load, LoadOp::Load);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A depth clear with no colour attachment is carried by its own
    /// depth-only pass (0 colour attachments + 1 depth attachment) instead of
    /// being refused or dropped.
    #[test]
    fn a_depth_clear_with_no_colour_attachment_is_a_depth_only_pass() {
        let mut producer = MetalProducer::new(36, 1).expect("producer");
        producer
            .clear_depth_stencil(resource(0x3000), true, 1.0, false, 0)
            .expect("the clear is remembered until the stream needs it");
        assert!(producer.commands().is_empty());

        let submission = flush_for_wire(&mut producer);
        let passes: Vec<_> = submission
            .commands
            .iter()
            .filter_map(|command| match command {
                CommandV3::BeginRenderPass(pass) => Some(pass),
                _ => None,
            })
            .collect();
        assert_eq!(passes.len(), 1, "one standalone depth-only pass");
        assert!(
            passes[0].colors.is_empty(),
            "the clear pass has no colour attachment"
        );
        let depth = passes[0]
            .depth_stencil
            .expect("the clear pass carries the depth attachment");
        assert_eq!(depth.allocation_id, 0x3000);
        assert_eq!(depth.depth_load, LoadOp::Clear);
        assert_eq!(depth.depth_store, StoreOp::Store);
        assert_eq!(depth.clear_depth, 1.0);

        // The recorded frame must survive the wire unchanged.
        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
    }

    /// `OMSetRenderTargets` with no colour attachment but a depth target opens
    /// a depth-only pass; draws inside it are still recorded.
    #[test]
    fn a_depth_only_render_target_set_opens_a_depth_only_pass() {
        let mut producer = MetalProducer::new(37, 1).expect("producer");
        producer
            .clear_depth_stencil(resource(0x3100), true, 1.0, false, 0)
            .expect("depth clear");
        producer
            .set_render_targets(&[], Some(DepthTarget::new(resource(0x3100))))
            .expect("a depth target without colour is accepted");
        producer.set_pipeline(0x910).expect("pipeline");
        record_draw(&mut producer);

        let submission = flush_for_wire(&mut producer);
        let pass = match &submission.commands[0] {
            CommandV3::BeginRenderPass(pass) => pass,
            other => panic!("first command is {other:?}"),
        };
        assert!(pass.colors.is_empty(), "depth-only pass has no colours");
        let depth = pass.depth_stencil.expect("depth attachment");
        assert_eq!(depth.allocation_id, 0x3100);
        assert_eq!(
            depth.depth_load,
            LoadOp::Clear,
            "the earlier clear folds into the pass load action"
        );
        assert!(
            submission
                .commands
                .iter()
                .any(|command| matches!(command, CommandV3::DrawIndexedInstanced(_))),
            "the draw is recorded inside the depth-only pass"
        );
    }

    /// `OMSetRenderTargets` with no colour and no depth unbinds the targets
    /// and closes any open pass; it does not open a pass with no attachment.
    #[test]
    fn an_empty_render_target_set_unbinds_and_closes_the_pass() {
        let mut producer = MetalProducer::new(38, 1).expect("producer");
        producer
            .set_render_targets(&[RenderTarget::new(resource(0x1200))], None)
            .expect("colour targets");
        producer.set_pipeline(0x920).expect("pipeline");
        record_draw(&mut producer);
        assert!(producer.has_open_pass());

        producer
            .set_render_targets(&[], None)
            .expect("an empty set unbinds");
        assert!(!producer.has_open_pass(), "the open pass is closed");

        let submission = flush_for_wire(&mut producer);
        assert_eq!(
            submission
                .commands
                .iter()
                .filter(|command| matches!(command, CommandV3::BeginRenderPass(_)))
                .count(),
            1,
            "no second pass with no attachment is opened"
        );
        assert_eq!(
            submission.commands.last().map(CommandV3::opcode),
            Some(OP_END_RENDER_PASS)
        );
    }

    /// A clear inside an open pass is not dropped when no draw follows: it is
    /// already encoded as its own pass and only the previous pass had to close.
    #[test]
    fn a_clear_inside_an_open_pass_with_no_following_draw_still_clears() {
        let mut producer = MetalProducer::new(38, 1).expect("producer");
        let target = resource(0x1400);
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);
        producer
            .clear_render_target(target, [0.5, 0.5, 0.5, 1.0])
            .expect("in-pass clear");

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_BEGIN_RENDER_PASS,
                OP_SET_GRAPHICS_PIPELINE,
                OP_SET_INDEX_BUFFER,
                OP_DRAW_INDEXED_INSTANCED,
                OP_END_RENDER_PASS,
                OP_BEGIN_RENDER_PASS,
                OP_END_RENDER_PASS,
            ],
            "the clear is encoded even though no draw follows it"
        );
        let passes = passes(&submission.commands);
        assert_eq!(passes[1].colors[0].load, LoadOp::Clear);
        assert_eq!(
            passes[1].colors[0].clear_color,
            [0.5, 0.5, 0.5, 1.0].map(f64::from)
        );
        assert_eq!(clear_passes(&submission.commands), 1);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    /// A recorded attachment cleared but never drawn still clears at flush, and
    /// the pass is emitted exactly once.
    #[test]
    fn a_clear_of_a_bound_target_with_no_draw_is_encoded_once() {
        let mut producer = MetalProducer::new(39, 1).expect("producer");
        let target = resource(0x1500);
        producer
            .set_render_targets(&[RenderTarget::new(target)], None)
            .expect("render targets");
        producer
            .clear_render_target(target, [0.0, 0.0, 0.0, 1.0])
            .expect("recorded clear");

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![OP_BEGIN_RENDER_PASS, OP_END_RENDER_PASS]
        );
        assert_eq!(clear_passes(&submission.commands), 1);
        let passes = passes(&submission.commands);
        assert_eq!(passes[0].colors[0].allocation_id, 0x1500);
        assert_eq!(passes[0].colors[0].load, LoadOp::Clear);
        assert_eq!(passes[0].colors[0].store, StoreOp::Store);
        #[cfg(target_os = "macos")]
        assert_host_planner_accepts(&submission.commands);
    }

    #[test]
    fn an_unsupported_operation_leaves_no_partial_command() {
        let mut producer = MetalProducer::new(10, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        record_draw(&mut producer);
        let before = producer.commands().to_vec();

        let error = producer
            .dispatch(1, 1, 1)
            .expect_err("a dispatch with no compute pipeline is refused");
        assert!(
            matches!(error, ProducerError::ComputePipelineUnavailable { .. }),
            "a dispatch with no compute PSO names the generation, not a bare missing pipeline: {error:?}"
        );
        assert_eq!(
            error.operation(),
            Some("Dispatch: no compute pipeline was bound on this list generation")
        );
        let error = producer
            .set_topology_value(65)
            .expect_err("a value outside the D3D12 enum has no topology");
        assert!(matches!(error, ProducerError::Unsupported { .. }));
        let error = producer
            .refuse("ExecuteIndirect", None)
            .expect_err("indirect execution is refused explicitly");
        assert_eq!(
            error,
            ProducerError::Unsupported {
                operation: "ExecuteIndirect",
                opcode: None
            }
        );
        assert_eq!(
            producer.commands(),
            before.as_slice(),
            "a refusal must not append or mutate a command"
        );
        assert_eq!(error.hresult(), 0x8000_4001_u32 as i32);
    }

    #[test]
    fn dispatches_need_the_threadgroup_size_and_emit_it_once_per_submission() {
        let mut producer = MetalProducer::new(11, 1).expect("producer");
        let error = {
            producer.set_pipeline(0x901).expect("pipeline");
            producer
                .set_compute_pipeline(0x901)
                .expect("compute pipeline");
            producer
                .dispatch(2, 3, 4)
                .expect_err("unknown threadgroup size")
        };
        assert!(matches!(error, ProducerError::Unsupported { .. }));

        producer
            .set_compute_threadgroup_size([8, 8, 1])
            .expect("threadgroup size");
        producer.dispatch(2, 3, 4).expect("dispatch");
        producer.dispatch(1, 1, 1).expect("second dispatch");
        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![OP_SET_COMPUTE_PIPELINE, OP_DISPATCH_3D, OP_DISPATCH_3D]
        );
        match &submission.commands[1] {
            CommandV3::Dispatch3d(dispatch) => {
                assert_eq!(dispatch.group_counts, [2, 3, 4]);
                assert_eq!(dispatch.threads_per_group, [8, 8, 1]);
            }
            other => panic!("second command is {other:?}"),
        }
    }

    /// A registered compute pipeline applies the `[numthreads]` its container
    /// declared, with no explicit `set_compute_threadgroup_size` call.
    #[test]
    fn a_registered_compute_pipeline_applies_its_threadgroup_automatically() {
        let pipeline_id = 0xC20_0001;
        crate::native_metal::pso::record_compute_threadgroup(pipeline_id, [16, 4, 1]);
        assert_eq!(
            crate::native_metal::pso::compute_threadgroup_for(pipeline_id),
            Some([16, 4, 1])
        );

        let mut producer = MetalProducer::new(0xC20, 1).expect("producer");
        producer
            .set_compute_pipeline(pipeline_id)
            .expect("compute pipeline");
        producer.dispatch(2, 1, 1).expect("dispatch");
        let submission = producer.flush().expect("flush");
        match &submission.commands[1] {
            CommandV3::Dispatch3d(dispatch) => {
                assert_eq!(dispatch.threads_per_group, [16, 4, 1]);
            }
            other => panic!("second command is {other:?}"),
        }
    }

    /// A pipeline with no discoverable record is refused by name; a zero group
    /// count is a counted no-op, exactly as `D3D12` defines it.
    #[test]
    fn a_missing_threadgroup_record_is_named_and_a_zero_group_count_is_empty() {
        let unknown = 0xC20_00FF;
        assert_eq!(
            crate::native_metal::pso::compute_threadgroup_for(unknown),
            None,
            "the id carries no record"
        );
        let mut producer = MetalProducer::new(0xC21, 1).expect("producer");
        producer
            .set_compute_pipeline(unknown)
            .expect("compute pipeline");
        let error = producer
            .dispatch(1, 1, 1)
            .expect_err("no discoverable threadgroup size");
        assert_eq!(
            error.opcode(),
            Some(OP_DISPATCH_3D),
            "the refusal names the dispatch site"
        );
        assert!(
            error.to_string().contains("compute threadgroup size not set"),
            "the refusal names the missing size: {error}"
        );

        let pipeline_id = 0xC20_0002;
        crate::native_metal::pso::record_compute_threadgroup(pipeline_id, [8, 1, 1]);
        producer
            .set_compute_pipeline(pipeline_id)
            .expect("compute pipeline");
        // `D3D12` performs no work when any group count is zero, so the call
        // succeeds and encodes nothing. It is counted, never silently dropped.
        let empty_before = crate::native_metal::telemetry::compute_dispatch_empty_count();
        let commands_before = producer.commands().len();
        producer
            .dispatch(0, 1, 1)
            .expect("a zero group count is a no-op, not a refusal");
        assert_eq!(
            producer.commands().len(),
            commands_before,
            "an empty dispatch encodes no command"
        );
        assert_eq!(
            crate::native_metal::telemetry::compute_dispatch_empty_count() - empty_before,
            1,
            "the empty dispatch is counted"
        );
    }

    #[test]
    fn indirect_dispatch_distinguishes_pipeline_refusal_from_missing_metadata() {
        let mut producer = MetalProducer::new(0xc68, 1).expect("producer");
        let arguments = IndirectArguments {
            allocation_id: 0xc680,
            generation: 1,
            offset: 0,
            max_count: 1,
            count: None,
        };
        assert_eq!(
            producer.execute_indirect_dispatch(arguments),
            Err(ProducerError::ComputePipelineUnavailable {
                operation:
                    "ExecuteIndirect(dispatch): no compute pipeline was bound on this list generation",
            }),
        );

        producer.set_pipeline_refused(RefusedStage::Compute);
        let error = producer.execute_indirect_dispatch(arguments).unwrap_err();
        assert!(
            error.to_string().contains("could not be registered"),
            "a refused bind names its registration failure: {error}"
        );

        let pipeline = 0xc68001;
        producer.set_compute_pipeline(pipeline).unwrap();
        let error = producer.execute_indirect_dispatch(arguments).unwrap_err();
        assert!(error.to_string().contains("compute threadgroup size not set"));

        let threads = [8, 4, 2];
        crate::native_metal::pso::record_compute_threadgroup(pipeline, threads);
        producer.set_compute_pipeline(pipeline).unwrap();
        producer.execute_indirect_dispatch(arguments).unwrap();
        assert!(producer.commands().iter().any(|command| {
            matches!(
                command,
                CommandV3::ExecuteIndirectDispatch(dispatch)
                    if dispatch.pipeline_id == pipeline && dispatch.threads_per_group == threads
            )
        }));
    }

    /// A dispatch bound to the host's no-op placeholder is accepted, counted
    /// as a placeholder no-op, and encodes nothing: the title's program did not
    /// run, and neither `encoded` nor a refusal may say it did.
    #[test]
    fn a_placeholder_dispatch_is_counted_as_a_noop_and_never_encoded() {
        use crate::native_metal::telemetry;
        let mut producer = MetalProducer::new(0xC70, 1).expect("producer");
        producer.set_compute_placeholder(0xC70_0001);
        let before = telemetry::compute_dispatch_counts();
        let placeholder_before = telemetry::compute_dispatch_placeholder_count();
        let empty_before = telemetry::compute_dispatch_empty_count();
        let commands = producer.commands().len();
        producer
            .dispatch(4, 2, 1)
            .expect("a placeholder dispatch is accepted");
        assert_eq!(
            producer.commands().len(),
            commands,
            "a placeholder dispatch encodes no command"
        );
        let after = telemetry::compute_dispatch_counts();
        assert_eq!(after.0 - before.0, 1, "the dispatch is attempted");
        assert_eq!(after.1 - before.1, 0, "no work was encoded");
        assert_eq!(after.2 - before.2, 0, "a placeholder is not a refusal");
        assert_eq!(
            telemetry::compute_dispatch_placeholder_count() - placeholder_before,
            1,
            "the placeholder dispatch is its own bucket"
        );
        assert_eq!(
            telemetry::compute_dispatch_empty_count(),
            empty_before,
            "a placeholder dispatch is not an empty group count"
        );

        let arguments = IndirectArguments {
            allocation_id: 0xC700,
            generation: 1,
            offset: 0,
            max_count: 1,
            count: None,
        };
        producer
            .execute_indirect_dispatch(arguments)
            .expect("a placeholder indirect dispatch is a no-op");
        assert_eq!(producer.commands().len(), commands);
        assert_eq!(
            telemetry::compute_dispatch_placeholder_count() - placeholder_before,
            2
        );

        // A later real bind clears the placeholder: the same dispatch now
        // refuses for the missing threadgroup, so the placeholder is not a
        // sticky success.
        producer
            .set_compute_pipeline(0xC70_0002)
            .expect("a real compute bind");
        let error = producer
            .dispatch(1, 1, 1)
            .expect_err("the real pipeline has no threadgroup size");
        assert!(
            error.to_string().contains("compute threadgroup size not set"),
            "{error}"
        );
    }

    /// A refused `Dispatch` is counted as an attempt and a refusal, never as
    /// encoded: Boot #38 can separate "the title never dispatched" from "the
    /// guest refused a dispatch".
    #[test]
    fn compute_dispatch_attempts_are_counted_before_refusal() {
        let before = crate::native_metal::telemetry::compute_dispatch_counts();
        let unknown = 0xC22_00FF;
        assert_eq!(crate::native_metal::pso::compute_threadgroup_for(unknown), None);
        let mut producer = MetalProducer::new(0xC22, 1).expect("producer");
        producer
            .set_compute_pipeline(unknown)
            .expect("compute pipeline");
        let error = producer
            .dispatch(1, 1, 1)
            .expect_err("the missing size is refused by name");
        assert!(
            error.to_string().contains("compute threadgroup size not set"),
            "{error}"
        );
        let after = crate::native_metal::telemetry::compute_dispatch_counts();
        assert_eq!(after.0 - before.0, 1, "one attempt");
        assert_eq!(after.1 - before.1, 0, "nothing encoded");
        assert_eq!(after.2 - before.2, 1, "one named refusal");
    }

    /// Every refused `Dispatch` is counted under exactly one fixed reason
    /// word, and a refused compute PSO keeps a named fail-safe state instead of
    /// collapsing into "no pipeline was ever bound" (Boot #168 refused 132,330
    /// dispatches with no reason census at all).
    #[test]
    fn every_dispatch_refusal_names_the_compute_pso_fail_safe() {
        use crate::native_metal::telemetry::dispatch_refusals;
        crate::native_metal::telemetry::reset_compute_dispatch_refusals();

        // A compute PSO the host refused to register.
        let mut producer = MetalProducer::new(0xC23, 1).expect("producer");
        producer.set_pipeline_refused(RefusedStage::Compute);
        let error = producer
            .dispatch(1, 1, 1)
            .expect_err("a refused PSO refuses the dispatch");
        assert!(
            matches!(error, ProducerError::ComputePipelineUnavailable { .. }),
            "a refused PSO names the registration failure: {error:?}"
        );
        assert_eq!(
            error.operation(),
            Some("Dispatch: the bound compute PSO could not be registered with the host")
        );
        let reasons = crate::native_metal::telemetry::compute_dispatch_refusal_reasons();
        assert_eq!(
            reasons.get(dispatch_refusals::PSO_REFUSED).copied(),
            Some(1),
            "the refused-PSO fail-safe is a distinct, countable state: {reasons:?}"
        );
        assert!(
            !reasons.contains_key(dispatch_refusals::MISSING_PSO),
            "a refused PSO is not an unbound pipeline: {reasons:?}"
        );

        // A later successful bind clears the fail-safe state again.
        let pipeline_id = 0xC20_0003;
        crate::native_metal::pso::record_compute_threadgroup(pipeline_id, [8, 8, 1]);
        producer
            .set_compute_pipeline(pipeline_id)
            .expect("compute pipeline");
        producer.dispatch(1, 1, 1).expect("a valid dispatch encodes");

        // No pipeline at all is the other reason.
        let mut bare = MetalProducer::new(0xC24, 1).expect("producer");
        bare.dispatch(1, 1, 1)
            .expect_err("no compute pipeline is refused");
        let reasons = crate::native_metal::telemetry::compute_dispatch_refusal_reasons();
        assert_eq!(
            reasons.get(dispatch_refusals::MISSING_PSO).copied(),
            Some(1),
            "an unbound compute stage keeps its own reason: {reasons:?}"
        );

        // `SetPipelineState(NULL)` clears the fail-safe state as well.
        producer.clear_pipeline_state();
        producer
            .dispatch(1, 1, 1)
            .expect_err("a cleared compute stage is refused");
        let reasons = crate::native_metal::telemetry::compute_dispatch_refusal_reasons();
        assert_eq!(
            reasons.get(dispatch_refusals::MISSING_PSO).copied(),
            Some(2),
            "a cleared stage is missing, not refused: {reasons:?}"
        );
        // Every reason word is one of the fixed set.
        assert!(
            reasons
                .keys()
                .all(|reason| dispatch_refusals::NAMES.contains(reason)),
            "the census has a bounded key set: {reasons:?}"
        );
    }

    /// The root-argument plan is keyed by `(root parameter, space, kind)`, so a
    /// title that rebinds the same root view every draw cannot fill it. Boot #168
    /// refused 6,632 binds with "a root-argument plan is already at its
    /// capacity".
    #[test]
    fn rebinding_one_root_view_does_not_fill_the_plan() {
        let mut producer = MetalProducer::new(0xC25, 1).expect("producer");
        let view = |slot: u16, length: u64| RootBufferView {
            slot,
            allocation_id: 9,
            generation: 1,
            offset: 0,
            length,
        };
        // The same slot, rebound `MAX_ROOT_ARGUMENTS * 4` times with different
        // lengths: every call must be accepted and the plan must stay at one.
        for repetition in 0..(MAX_ROOT_ARGUMENTS as u64 * 4) {
            producer
                .set_compute_root_buffer_view(view(0, 16 + repetition))
                .expect("a repeated root view bind is not a capacity refusal");
        }
        assert_eq!(
            producer.root_arguments().len(),
            1,
            "one identity, one plan entry"
        );
        assert_eq!(
            producer.root_arguments()[0].size,
            16 + MAX_ROOT_ARGUMENTS as u32 * 4 - 1,
            "the last write wins for a root view"
        );

        // Distinct identities still fill the plan, and the cap still refuses.
        let mut distinct = MetalProducer::new(0xC26, 1).expect("producer");
        for slot in 0..MAX_ROOT_ARGUMENTS as u16 {
            distinct
                .set_compute_root_buffer_view(view(slot, 16))
                .expect("a distinct root view fits");
        }
        assert_eq!(distinct.root_arguments().len(), MAX_ROOT_ARGUMENTS);
        assert_eq!(
            distinct.set_compute_root_buffer_view(view(u16::MAX, 16)),
            Err(ProducerError::unsupported(
                "a root-argument plan is already at its capacity"
            )),
            "the cap still refuses a plan that is genuinely full"
        );
    }

    /// `flush` is sequence-free: the transport (the native queue at enqueue,
    /// or `submit` for the direct sink) assigns the session sequence exactly
    /// once, so an empty flush consumes nothing.
    #[test]
    fn flushes_do_not_consume_sequences() {
        let mut producer = MetalProducer::new(12, 1).expect("producer");
        producer.present(1, 0).expect("present");
        let first = producer.flush().expect("first flush");
        assert_eq!(first.sequence, UNASSIGNED_SEQUENCE);
        assert!(!first.commands.is_empty(), "the first flush carries a frame");
        // A second flush with nothing recorded is still unassigned: it must
        // not take a sequence the host will never see.
        let empty = producer.flush().expect("second flush");
        assert_eq!(empty.sequence, UNASSIGNED_SEQUENCE);
        assert!(empty.commands.is_empty());
        let mut first = first;
        let assigned = ensure_sequence(&mut first).expect("the transport assigns");
        assert!(assigned >= 1);
        // A submission that already carries a sequence keeps it on a retry.
        assert_eq!(
            ensure_sequence(&mut first).expect("an assigned frame is not renumbered"),
            assigned
        );
    }

    /// A single dispatch whose preamble alone exceeds the wire bound cannot be
    /// split (it is one unit): it keeps its named capacity refusal, is counted
    /// as capacity, and leaves no half preamble behind.
    #[test]
    fn a_dispatch_preamble_larger_than_one_submission_is_refused_by_name() {
        let mut producer = MetalProducer::new(77, 1).expect("producer");
        producer.set_compute_pipeline(0x700).expect("pipeline");
        producer
            .set_compute_threadgroup_size([8, 1, 1])
            .expect("threadgroup");
        // One `SetRootBufferView` per slot: the single dispatch's state alone is
        // larger than one submission, so no split boundary can hold it.
        for slot in 0..=MAX_COMMANDS_V3 as u16 {
            producer.compute.views.insert(
                slot,
                RootBufferView {
                    slot,
                    allocation_id: 0x4000 + u64::from(slot),
                    generation: 1,
                    offset: 0,
                    length: 16,
                },
            );
        }
        let before = crate::native_metal::telemetry::compute_dispatch_refusal_reasons()
            .get(crate::native_metal::telemetry::dispatch_refusals::CAPACITY)
            .copied()
            .unwrap_or(0);
        let error = producer
            .dispatch(1, 1, 1)
            .expect_err("an oversized dispatch preamble is refused");
        assert!(
            matches!(error, ProducerError::TooManyCommands(_)),
            "the refusal keeps its named variant: {error:?}"
        );
        assert!(
            producer.commands().is_empty(),
            "a refused dispatch leaves no partial preamble"
        );
        let after = crate::native_metal::telemetry::compute_dispatch_refusal_reasons()
            .get(crate::native_metal::telemetry::dispatch_refusals::CAPACITY)
            .copied()
            .unwrap_or(0);
        assert_eq!(after, before + 1, "counted as a capacity refusal");
    }

    /// `Close` keeps every submission a streamed list produced, in order, with
    /// no dispatch lost across the split.
    #[test]
    fn a_metal_list_close_keeps_every_streamed_submission() {
        const DISPATCHES: usize = MAX_COMMANDS_V3 + 10;
        let mut list = MetalList::new(78).expect("list");
        {
            let producer = list.producer_mut();
            producer.set_compute_pipeline(0x700).expect("pipeline");
            producer
                .set_compute_threadgroup_size([8, 1, 1])
                .expect("threadgroup");
            for _ in 0..DISPATCHES {
                producer.dispatch(1, 1, 1).expect("dispatch");
            }
        }
        list.close().expect("close");

        let pending = list.take();
        assert!(
            pending.len() > 1,
            "a list over the wire bound closes into several submissions"
        );
        let dispatches: usize = pending
            .iter()
            .flat_map(|submission| &submission.commands)
            .filter(|command| matches!(command, CommandV3::Dispatch3d(_)))
            .count();
        assert_eq!(dispatches, DISPATCHES, "no dispatch is lost across the split");
        assert!(
            pending
                .iter()
                .all(|submission| !submission.commands.is_empty())
        );
        assert!(
            pending
                .iter()
                .all(|submission| submission.commands.len() <= MAX_COMMANDS_V3)
        );
    }

    /// The identity rule of a streamed list: part 0 keeps the recorded
    /// identity, every continuation after it carries its own derived one that
    /// still decodes back to the same recorded list and generation.
    ///
    /// Both host guards key an executed list by `(list_id, generation)` alone,
    /// so reusing the recorded identity for a continuation is exactly the
    /// `AlreadyExecuted` replay Boot #171 refused 49 times.
    #[test]
    fn a_streamed_list_names_one_distinct_identity_per_part() {
        const DISPATCHES: usize = MAX_COMMANDS_V3 + 10;
        let mut producer = MetalProducer::new(92, 104).expect("producer");
        producer.set_compute_pipeline(0x700).expect("pipeline");
        producer
            .set_compute_threadgroup_size([8, 1, 1])
            .expect("threadgroup");
        for _ in 0..DISPATCHES {
            producer.dispatch(1, 1, 1).expect("dispatch");
        }
        let submissions = producer.flush_all().expect("flush_all");
        assert!(submissions.len() > 1, "the list must stream");

        let mut identities = Vec::new();
        for (part, submission) in submissions.iter().enumerate() {
            let identity = submission.list.expect("every submission names a list");
            assert_eq!(identity.list_generation, 104, "the generation is unchanged");
            let (logical, decoded_part) = logical_list_identity(identity);
            assert_eq!(
                (logical.list_id, logical.list_generation, decoded_part),
                (92, 104, part as u32),
                "submission {part} must decode to the recorded list and its part"
            );
            if part == 0 {
                assert_eq!(
                    identity,
                    producer.identity(),
                    "the recording itself keeps its recorded identity"
                );
            } else {
                assert_eq!(identity.list_id, (1 << 63) | (92 << 16) | part as u64);
                assert_ne!(identity.list_id, producer.identity().list_id);
            }
            identities.push((identity.list_id, identity.list_generation));
        }
        let mut sorted = identities.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            identities.len(),
            "two submissions of one recording share an identity"
        );
    }

    /// The virtual identity encoding is exact at both bounds: the largest
    /// representable pair fills the word, and anything past it is refused
    /// instead of wrapping onto an identity already executed.
    #[test]
    fn a_continuation_identity_is_bound_exact() {
        let recorded = ListIdentity {
            list_id: 92,
            list_generation: 104,
        };
        assert_eq!(
            continuation_identity(recorded, 0),
            Some(recorded),
            "part 0 is the recording itself, unchanged"
        );
        assert_eq!(
            continuation_identity(recorded, 1).map(|identity| identity.list_id),
            Some((1 << 63) | (92 << 16) | 1)
        );
        assert_eq!(
            continuation_identity(recorded, CONTINUATION_PART_LIMIT - 1).map(|identity| identity
                .list_id
                & 0xFFFF),
            Some(u64::from(CONTINUATION_PART_LIMIT - 1))
        );
        assert_eq!(
            continuation_identity(recorded, CONTINUATION_PART_LIMIT),
            None,
            "a part past the field is refused, never wrapped"
        );
        let largest = ListIdentity {
            list_id: LOGICAL_LIST_ID_LIMIT - 1,
            list_generation: u32::MAX,
        };
        assert_eq!(
            continuation_identity(largest, CONTINUATION_PART_LIMIT - 1).map(|identity| identity
                .list_id),
            Some(u64::MAX),
            "the largest representable pair fills the word exactly"
        );
        assert_eq!(
            continuation_identity(
                ListIdentity {
                    list_id: LOGICAL_LIST_ID_LIMIT,
                    list_generation: 1,
                },
                1
            ),
            None,
            "a list id past the field is refused, never shifted onto another"
        );
    }

    /// An exhausted identity space refuses the split by name with the
    /// recording untouched: no half-sealed submission, no wrapped identity.
    #[test]
    fn an_exhausted_identity_space_refuses_the_split() {
        const DISPATCHES: usize = MAX_COMMANDS_V3 + 10;
        let mut producer = MetalProducer::new(0x54_E0, 1).expect("producer");
        producer.set_compute_pipeline(0x700).expect("pipeline");
        producer
            .set_compute_threadgroup_size([8, 1, 1])
            .expect("threadgroup");
        // Stand the producer on the last representable part: the next split
        // needs part 65,536, which the identity field cannot carry.
        producer.part = CONTINUATION_PART_LIMIT - 1;
        let mut error = None;
        for _ in 0..DISPATCHES {
            if let Err(refusal) = producer.dispatch(1, 1, 1) {
                error = Some(refusal);
                break;
            }
        }
        let error = error.expect("the split past the identity field is refused");
        assert_eq!(
            error,
            ProducerError::ListIdentitySpaceExhausted,
            "the refusal is the named identity-space one"
        );
        assert!(
            producer.finished.is_empty(),
            "a refused split seals nothing"
        );
        assert!(
            !producer.commands().is_empty(),
            "the recording is kept, not half-sealed"
        );
    }

    /// The identity a part carries is a pure function of the recording and the
    /// part index, so re-recording the same generation reproduces it: a
    /// re-execution of the same recording is refused exactly as before.
    #[test]
    fn a_rerecorded_generation_reproduces_the_same_continuation_identities() {
        const DISPATCHES: usize = MAX_COMMANDS_V3 + 10;
        let mut producer = MetalProducer::new(93, 7).expect("producer");
        producer.set_compute_pipeline(0x700).expect("pipeline");
        producer
            .set_compute_threadgroup_size([8, 1, 1])
            .expect("threadgroup");
        let mut identities = Vec::new();
        for recording in 0..2 {
            for _ in 0..DISPATCHES {
                producer.dispatch(1, 1, 1).expect("dispatch");
            }
            let submissions = producer.flush_all().expect("flush_all");
            assert!(submissions.len() > 1, "recording {recording} must stream");
            let recorded: Vec<(u64, u32)> = submissions
                .iter()
                .map(|submission| {
                    let identity = submission.list.expect("identity");
                    (identity.list_id, identity.list_generation)
                })
                .collect();
            if recording == 0 {
                identities = recorded;
            } else {
                assert_eq!(
                    recorded, identities,
                    "a second recording of the same generation must reuse its identities"
                );
            }
        }
    }

    #[test]
    fn the_sink_receives_the_submission_and_the_reply_is_checked() {
        let mut producer = MetalProducer::new(13, 1).expect("producer");
        producer.present(9, 0).expect("present");
        let mut sink = RecordingSink::new();
        let reply = producer.submit(&mut sink).expect("submit");
        assert_eq!(reply.status, ReplyStatus::Ok);
        assert_eq!(sink.submissions().len(), 1);
        assert_eq!(sink.submissions()[0].sequence, reply.sequence);

        let mut producer = MetalProducer::new(14, 1).expect("producer");
        producer.present(9, 0).expect("present");
        let mut sink = RecordingSink::with_status(ReplyStatus::AlreadyExecuted);
        let error = producer.submit(&mut sink).expect_err("refused reply");
        assert!(matches!(error, ProducerError::SinkRejected { .. }));
    }

    /// Every `ProducerError` variant names a static submission-refusal reason
    /// from the fixed table: a producer refusal can never be counted bare.
    #[test]
    fn every_producer_error_names_a_submit_refusal_reason() {
        use crate::native_metal::telemetry::submit_refusal_index;

        let variant = |error: &ProducerError| error.submit_refusal_name();
        let errors = [
            ProducerError::InvalidResource { operation: "test" },
            ProducerError::InvalidListIdentity,
            ProducerError::unsupported("test"),
            ProducerError::unsupported_opcode("test", 7),
            ProducerError::unregistered("test"),
            ProducerError::unresolved("test"),
            ProducerError::MissingPipeline { stage: "compute" },
            ProducerError::ComputePipelineUnavailable { operation: "test" },
            ProducerError::NoRenderTargets { operation: "test" },
            ProducerError::TooManyColorAttachments(9),
            ProducerError::TooManyBarriers(9),
            ProducerError::TooManyCommands(9),
            ProducerError::ListIdentitySpaceExhausted,
            ProducerError::SequenceExhausted,
            ProducerError::ReplySequenceMismatch {
                expected: 1,
                actual: 2,
            },
            ProducerError::SinkRejected {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            },
        ];

        let mut names: Vec<&'static str> = errors.iter().map(&variant).collect();
        for name in &names {
            assert!(
                submit_refusal_index(name).is_some(),
                "{name} is not in SUBMIT_REFUSAL_NAMES"
            );
        }
        // Every variant keeps its own name, except the two whose refusal is not
        // a producer-class one: a sequence mismatch and a host-rejected reply.
        assert_eq!(
            variant(&ProducerError::ReplySequenceMismatch {
                expected: 1,
                actual: 2
            }),
            crate::native_metal::telemetry::submit_refusals::SEQUENCE_MISMATCH
        );
        assert_eq!(
            variant(&ProducerError::SinkRejected {
                sequence: 1,
                status: ReplyStatus::ExecutionFailed,
            }),
            crate::native_metal::telemetry::submit_refusals::HOST_REFUSED
        );
        names.retain(|name| !name.starts_with("producer_"));
        names.sort_unstable();
        names.dedup();
        assert_eq!(
            names,
            vec![
                crate::native_metal::telemetry::submit_refusals::HOST_REFUSED,
                crate::native_metal::telemetry::submit_refusals::SEQUENCE_MISMATCH,
            ]
        );
    }

    /// A compute command without a pipeline is a *named* failure the title sees
    /// as `E_FAIL`, not `E_NOTIMPL`: the operation is supported; the PSO it
    /// named never became a host pipeline.
    #[test]
    fn a_compute_pipeline_unavailable_is_e_fail_not_e_notimpl() {
        let error = ProducerError::ComputePipelineUnavailable {
            operation: "ExecuteIndirect(dispatch): no compute pipeline was bound",
        };
        assert_eq!(error.hresult(), 0x8000_4005_u32 as i32);
        assert_eq!(
            error.operation(),
            Some("ExecuteIndirect(dispatch): no compute pipeline was bound")
        );
    }

    #[test]
    fn a_metal_list_flushes_on_close_and_keeps_commands_after_an_error() {
        let mut list = MetalList::new(15).expect("list");
        list.producer_mut().present(1, 0).expect("present");
        list.close().expect("close");
        let pending = list.take();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].list.map(|list| list.list_id), Some(15));

        list.producer_mut().present(1, 0).expect("present");
        list.note_error(ProducerError::unsupported("ExecuteIndirect"));
        let error = list.close().expect_err("close reports the refusal");
        assert_eq!(error.hresult(), 0x8000_4001_u32 as i32);
        let pending = list.take();
        assert_eq!(
            pending.len(),
            1,
            "the recorded command still reaches the host"
        );
        assert_eq!(
            pending[0]
                .commands
                .iter()
                .map(CommandV3::opcode)
                .collect::<Vec<_>>(),
            vec![OP_PRESENT],
            "the refused call is the only command lost"
        );
        assert_eq!(list.generation(), 1);
        list.reset().expect("reset");
        assert_eq!(list.generation(), 2);
        assert_eq!(list.failures(), 1);
        assert_eq!(list.commands_dropped(), 1);
    }

    #[test]
    fn emitted_opcodes_match_the_wire_constants_and_round_trip() {
        use victory_metal::wire_v3::{decode_submission_v3, DescriptorKind};

        let mut producer = MetalProducer::new(21, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer
            .set_viewport(0.0, 0.0, 640.0, 360.0, 0.0, 1.0)
            .expect("viewport");
        producer
            .set_scissor_edges(0, 0, 640, 360)
            .expect("scissor");
        producer
            .set_topology(PrimitiveTopology::TriangleList)
            .expect("topology");
        producer.set_pipeline(0x900).expect("pipeline");
        producer
            .set_vertex_buffers_at(
                0,
                &[VertexBufferView {
                    address: 0x10_0000,
                    size: 4096,
                    stride: 32,
                }],
            )
            .expect("vertex buffer");
        producer
            .set_index_buffer_at(0x20_0000, 1024, 57)
            .expect("index buffer");
        producer
            .set_graphics_root_constants(0, &[1, 2, 3, 4], 0)
            .expect("root constants");
        producer
            .set_graphics_root_buffer_view(RootBufferView {
                slot: 1,
                allocation_id: 0x30_0000,
                generation: 1,
                offset: 0,
                length: 64,
            })
            .expect("root view");
        producer
            .set_graphics_descriptor_table(DescriptorTableV3 {
                set: 0,
                base_register: 2,
                kind: DescriptorKind::Cbv,
                bindings: vec![DescriptorTableEntryV3::Buffer(
                    victory_metal::wire::BufferBinding {
                        allocation_id: 0x40_0000,
                        generation: 1,
                        offset: 0,
                        length: 256,
                    },
                )],
            })
            .expect("descriptor table");
        record_draw(&mut producer);
        producer.set_mesh_pipeline(0x902).expect("mesh pipeline");
        producer.dispatch_mesh(1, 1, 1).expect("mesh dispatch");
        producer
            .resource_barrier(&[BarrierEntry {
                allocation_id: 0x2000,
                generation: 1,
                offset: 0,
                length: 64,
                before_state: 0x4,
                after_state: 0x20,
            }])
            .expect("barrier");
        producer
            .copy_buffer(resource(0x4000), 0, resource(0x5000), 0, 256)
            .expect("copy buffer");
        producer
            .copy_texture(resource(0x6000), 0, 0, resource(0x7000), 0, 0, 64, 64, 1)
            .expect("copy texture");
        producer
            .set_compute_threadgroup_size([8, 8, 1])
            .expect("compute threadgroup");
        producer.set_compute_pipeline(0x901).expect("compute pipeline");
        producer.dispatch(2, 3, 4).expect("dispatch");
        producer.present(3, 1).expect("present");

        let submission = flush_for_wire(&mut producer);
        let expected = [
            (CommandV3::BeginRenderPass(BeginRenderPass {
                colors: Vec::new(),
                depth_stencil: None,
            }), OP_BEGIN_RENDER_PASS),
            (CommandV3::SetViewport(Viewport {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
                near: 0.0,
                far: 0.0,
            }), OP_SET_VIEWPORT),
            (CommandV3::SetScissor(ScissorRect { x: 0, y: 0, width: 0, height: 0 }), OP_SET_SCISSOR),
            (CommandV3::SetPrimitiveTopology(PrimitiveTopology::PointList), OP_SET_PRIMITIVE_TOPOLOGY),
            (CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 1 }), OP_SET_GRAPHICS_PIPELINE),
            (CommandV3::SetVertexBuffers(VertexBufferSet { start_slot: 0, buffers: Vec::new() }), OP_SET_VERTEX_BUFFERS),
            (CommandV3::SetIndexBuffer(IndexBufferBinding {
                allocation_id: 1,
                generation: 1,
                offset: 0,
                length: 1,
                format: IndexFormat::Uint16,
            }), OP_SET_INDEX_BUFFER),
            (CommandV3::SetRootConstants(RootConstantsV3 { slot: 0, bytes: Vec::new() }), OP_ROOT_CONSTANTS),
            (CommandV3::SetRootBufferView(RootBufferView {
                slot: 0,
                allocation_id: 1,
                generation: 1,
                offset: 0,
                length: 1,
            }), OP_SET_ROOT_BUFFER_VIEW),
            (CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Cbv,
                bindings: Vec::new(),
            }), OP_DESCRIPTOR_TABLE),
            (CommandV3::DrawIndexedInstanced(DrawIndexedInstanced {
                index_count_per_instance: 1,
                instance_count: 1,
                start_index: 0,
                base_vertex: 0,
                start_instance: 0,
            }), OP_DRAW_INDEXED_INSTANCED),
            (CommandV3::SetMeshPipeline(PipelineRef { pipeline_id: 1 }), OP_SET_MESH_PIPELINE),
            (CommandV3::DispatchMesh(DispatchMesh {
                pipeline_id: 1,
                group_counts: [1, 1, 1],
                bindings: Vec::new(),
            }), OP_DISPATCH_MESH),
            (CommandV3::EndRenderPass, OP_END_RENDER_PASS),
            (CommandV3::ResourceBarrier(ResourceBarrier { entries: Vec::new() }), OP_RESOURCE_BARRIER),
            (CommandV3::CopyBuffer(CopyBuffer {
                src_allocation_id: 1,
                src_generation: 1,
                src_offset: 0,
                dst_allocation_id: 1,
                dst_generation: 1,
                dst_offset: 0,
                length: 1,
            }), OP_COPY_BUFFER),
            (CommandV3::CopyTexture(CopyTexture {
                src_allocation_id: 1,
                src_generation: 1,
                src_mip: 0,
                src_slice: 0,
                dst_allocation_id: 1,
                dst_generation: 1,
                dst_mip: 0,
                dst_slice: 0,
                width: 1,
                height: 1,
                depth: 1,
            }), OP_COPY_TEXTURE),
            (CommandV3::SetComputePipeline(PipelineRef { pipeline_id: 1 }), OP_SET_COMPUTE_PIPELINE),
            (CommandV3::Dispatch3d(Dispatch3d {
                pipeline_id: 1,
                group_counts: [1, 1, 1],
                threads_per_group: [1, 1, 1],
                bindings: Vec::new(),
            }), OP_DISPATCH_3D),
            (CommandV3::Present(Present { surface_id: 1, sync_interval: 0 }), OP_PRESENT),
        ];

        assert_eq!(
            submission.commands.len(),
            expected.len(),
            "the recorded stream should exercise every emitted command"
        );
        for (command, (shape, opcode)) in submission.commands.iter().zip(expected.iter()) {
            assert_eq!(
                core::mem::discriminant(command),
                core::mem::discriminant(shape),
                "unexpected command {command:?}"
            );
            assert_eq!(
                command.opcode(),
                *opcode,
                "opcode for {command:?} differs from wire_v3"
            );
        }
        // Keep the compile-time link to the constants explicit: an opcode the
        // producer can emit but the wire does not define would not build.
        let bytes = MetalProducer::encode(&submission).expect("encode");
        let decoded = decode_submission_v3(&bytes).expect("decode");
        assert_eq!(decoded, submission, "the frame must round-trip exactly");
    }

    #[test]
    fn the_backend_default_remains_d3d12() {
        assert_eq!(GpuBackend::default(), GpuBackend::D3d12);
        assert_eq!(GpuBackend::parse(None), GpuBackend::D3d12);
    }

    fn arguments(max_count: u32, counted: bool) -> IndirectArguments {
        IndirectArguments {
            allocation_id: 0x4000,
            generation: 1,
            offset: 0,
            max_count,
            count: counted.then_some(IndirectCountBuffer {
                allocation_id: 0x5000,
                generation: 1,
                offset: 0,
            }),
        }
    }

    /// The exercised indirect set becomes the matching v3 commands, with the
    /// pass opened for draws and the compute group size taken from the
    /// pipeline state.
    #[test]
    fn indirect_draws_and_dispatches_become_their_wire_commands() {
        let mut producer = MetalProducer::new(9, 1).expect("producer");
        let (colors, depth) = targets();
        producer.set_render_targets(&colors, depth).expect("targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        producer
            .execute_indirect_draw(arguments(4, false))
            .expect("indirect draw");
        producer
            .execute_indirect_draw_indexed(arguments(2, true))
            .expect("indirect indexed draw");
        assert!(
            producer.has_open_pass(),
            "an indirect draw opens the pass like a draw"
        );

        producer.end_render_pass().expect("close the draw pass");
        producer.set_mesh_pipeline(0xa00).expect("mesh pipeline");
        producer
            .execute_indirect_dispatch_mesh(0xa00, arguments(3, false))
            .expect("indirect mesh dispatch");
        assert!(
            producer.has_open_pass(),
            "an indirect mesh dispatch opens the pass it executes in"
        );

        producer.set_compute_pipeline(0xb00).expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([64, 1, 1])
            .expect("threadgroup size");
        producer
            .execute_indirect_dispatch(arguments(5, false))
            .expect("indirect dispatch");

        let submission = flush_for_wire(&mut producer);
        let indirect: Vec<u16> = submission
            .commands
            .iter()
            .filter_map(|command| {
                matches!(
                    command,
                    CommandV3::ExecuteIndirectDraw(_)
                        | CommandV3::ExecuteIndirectDrawIndexed(_)
                        | CommandV3::ExecuteIndirectDispatchMesh(_)
                        | CommandV3::ExecuteIndirectDispatch(_)
                )
                .then_some(command.opcode())
            })
            .collect();
        assert_eq!(
            indirect,
            vec![
                OP_EXECUTE_INDIRECT_DRAW,
                OP_EXECUTE_INDIRECT_DRAW_INDEXED,
                OP_EXECUTE_INDIRECT_DISPATCH_MESH,
                OP_EXECUTE_INDIRECT_DISPATCH,
            ]
        );
        // Every command round-trips through the canonical codec.
        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
    }

    /// An indirect range outside the wire's limits is refused with the
    /// opcode the histogram names, not clamped or dropped.
    #[test]
    fn an_unexpressible_indirect_range_is_refused_with_its_opcode() {
        let mut producer = MetalProducer::new(10, 1).expect("producer");
        let (colors, depth) = targets();
        producer.set_render_targets(&colors, depth).expect("targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        let error = producer
            .execute_indirect_draw(arguments(0, false))
            .expect_err("zero max count is not expressible");
        assert_eq!(error.opcode(), Some(OP_EXECUTE_INDIRECT_DRAW));
        let error = producer
            .execute_indirect_draw(arguments(MAX_INDIRECT_COMMANDS_V3 + 1, false))
            .expect_err("too many commands");
        assert_eq!(error.opcode(), Some(OP_EXECUTE_INDIRECT_DRAW));
        let mut unaligned = arguments(1, false);
        unaligned.offset = 3;
        let error = producer
            .execute_indirect_draw(unaligned)
            .expect_err("unaligned offset");
        assert_eq!(error.opcode(), Some(OP_EXECUTE_INDIRECT_DRAW));
    }

    /// Subresource copies and resolves reach the wire with the mip/slice
    /// identity the caller named.
    #[test]
    fn texture_regions_and_resolves_become_their_wire_commands() {
        let mut producer = MetalProducer::new(11, 1).expect("producer");
        let src = TextureSubresource {
            allocation_id: 0x1000,
            generation: 1,
            mip_level: 2,
            slice: 1,
        };
        let dst = TextureSubresource {
            allocation_id: 0x2000,
            generation: 1,
            mip_level: 0,
            slice: 0,
        };
        producer
            .copy_texture_region(src, dst, [1, 2, 0], [0, 0, 0], [16, 16, 1])
            .expect("copy region");
        producer
            .resolve_subresource(src, dst)
            .expect("resolve");
        let submission = flush_for_wire(&mut producer);
        assert!(matches!(
            submission.commands.as_slice(),
            [
                CommandV3::CopyTextureRegion(copy),
                CommandV3::ResolveSubresource(resolve),
            ] if copy.src == src
                && copy.dst == dst
                && copy.size == [16, 16, 1]
                && resolve.src == src
                && resolve.dst == dst
        ));
        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
    }

    /// Root signature commits are kept per stage: Wire v3 has no command for
    /// them, so they live on the producer for a later PSO comparison instead
    /// of being dropped. A null commit unbinds, as D3D12 allows.
    #[test]
    fn root_signature_commits_are_kept_per_stage() {
        let mut producer = MetalProducer::new(17, 1).expect("producer");
        assert_eq!(producer.root_signature(RootSignatureStage::Graphics), None);
        producer
            .commit_root_signature(RootSignatureStage::Graphics, 0x7000)
            .expect("graphics root signature");
        producer
            .commit_root_signature(RootSignatureStage::Compute, 0x9000)
            .expect("compute root signature");
        assert_eq!(
            producer.root_signature(RootSignatureStage::Graphics),
            Some(0x7000)
        );
        assert_eq!(
            producer.root_signature(RootSignatureStage::Compute),
            Some(0x9000)
        );
        producer
            .commit_root_signature(RootSignatureStage::Graphics, 0)
            .expect("unbind");
        assert_eq!(producer.root_signature(RootSignatureStage::Graphics), None);
        assert_eq!(
            producer.root_signature(RootSignatureStage::Compute),
            Some(0x9000),
            "the other stage is untouched"
        );
        assert!(producer.commands().is_empty(), "a commit emits no command");
    }

    /// A guest buffer footprint becomes one pitched `CopyBufferToTexture`
    /// command: the host receives the source allocation, its offset and row
    /// pitch, and the destination mip/slice/origin for the texture it resolves.
    #[test]
    fn a_buffer_footprint_upload_becomes_a_pitched_copy() {
        let mut producer = MetalProducer::new(18, 1).expect("producer");
        let destination = TextureSubresource {
            allocation_id: 0x2000,
            generation: 1,
            mip_level: 1,
            slice: 2,
        };
        producer
            .copy_buffer_to_texture(
                resource(0x1000),
                destination,
                0x140,
                256,
                [16, 16, 1],
                [8, 4, 0],
            )
            .expect("buffer upload");
        let mut submission = producer.flush().expect("submission");
        super::ensure_sequence(&mut submission).expect("sequence");
        assert!(matches!(
            submission.commands.as_slice(),
            [CommandV3::CopyBufferToTexture(copy)]
                if copy.allocation_id == 0x1000
                    && copy.generation == 1
                    && copy.destination_allocation_id == 0x2000
                    && copy.destination_generation == 1
                    && copy.offset == 0x140
                    && copy.bytes_per_row == 256
                    && copy.bytes_per_image == 0
                    && copy.extent == [16, 16, 1]
                    && copy.origin == [8, 4, 0]
                    && copy.mip_level == 1
                    && copy.slice == 2
        ));
        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
    }

    /// The host copies one depth slice per blit: a deeper box is refused with
    /// the pitched-copy opcode instead of being silently truncated.
    #[test]
    fn a_multi_slice_buffer_upload_is_refused() {
        let mut producer = MetalProducer::new(19, 1).expect("producer");
        let destination = TextureSubresource {
            allocation_id: 0x2000,
            generation: 1,
            mip_level: 0,
            slice: 0,
        };
        let error = producer
            .copy_buffer_to_texture(
                resource(0x1000),
                destination,
                0,
                256,
                [16, 16, 2],
                [0, 0, 0],
            )
            .expect_err("a volume upload");
        assert_eq!(error.opcode(), Some(OP_COPY_BUFFER_TO_TEXTURE));
        assert!(producer.commands().is_empty(), "no partial copy is recorded");
    }

    // ------------------------------------------------- compute root bindings

    fn compute_view(slot: u16, allocation_id: u64) -> RootBufferView {
        RootBufferView {
            slot,
            allocation_id,
            generation: 1,
            offset: 0,
            length: 64,
        }
    }

    fn compute_binding(allocation_id: u64) -> BufferBinding {
        BufferBinding {
            allocation_id,
            generation: 1,
            offset: 0,
            length: 64,
        }
    }

    fn compute_producer(list_id: u64) -> MetalProducer {
        let mut producer = MetalProducer::new(list_id, 1).expect("producer");
        producer.set_compute_pipeline(0xb00).expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([64, 1, 1])
            .expect("threadgroup size");
        producer
    }

    #[test]
    fn c95_unavailable_compute_view_fails_only_a_dispatch_that_may_read_it() {
        let mut list = MetalList::new(0xC95).expect("list");
        let producer = list.producer_mut();
        producer.set_compute_pipeline(1).expect("pipeline");
        producer.set_compute_threadgroup_size([1, 1, 1]).expect("threadgroup");
        let view = RootBufferView {
            slot: 2,
            allocation_id: 1,
            generation: 1,
            offset: 0,
            length: 64,
        };
        producer.set_compute_root_buffer_view(view).expect("first binding");
        let error = ProducerError::unresolved("test compute root view");
        producer.set_unavailable_compute_view(view.slot, error.clone());
        assert_eq!(producer.dispatch(1, 1, 1), Err(error.clone()));
        assert!(producer.commands().is_empty(), "the old view must not dispatch");

        producer.bind_stage_user_data(RootSignatureStage::Compute, Arc::from([]));
        producer.dispatch(1, 1, 1).expect("layout has no root views");
        producer.bind_stage_user_data(
            RootSignatureStage::Compute,
            Arc::from([StageUserData {
                stage: UserDataStage::Compute,
                dwords: 1,
                entries: vec![victory_shader::emit::UserData {
                    index: 0,
                    slot: 2,
                    root: RootType::Descriptor,
                    dword: 0,
                }],
                title_memory: false,
                tables: Vec::new(),
            }]),
        );
        assert_eq!(producer.dispatch(1, 1, 1), Err(error));
        producer.set_compute_root_buffer_view(view).expect("replacement");
        producer.dispatch(1, 1, 1).expect("the replacement can dispatch");
        list.close().expect("the list itself has no failed dispatch");
    }

    /// A compute root UAV reaches the dispatch as exactly one binding, with
    /// the resolved allocation, generation, offset and length.
    #[test]
    fn a_compute_root_view_produces_one_dispatch_binding() {
        let mut producer = compute_producer(30);
        let mut view = compute_view(0, 0x4000);
        view.offset = 0x80;
        view.length = 0x120;
        producer
            .set_compute_root_buffer_view(view)
            .expect("compute root view");
        producer.dispatch(2, 1, 1).expect("dispatch");

        let submission = flush_for_wire(&mut producer);
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_SET_COMPUTE_PIPELINE,
                OP_SET_ROOT_BUFFER_VIEW,
                OP_DISPATCH_3D,
            ]
        );
        match &submission.commands[1] {
            CommandV3::SetRootBufferView(recorded) => assert_eq!(*recorded, view),
            other => panic!("second command is {other:?}"),
        }
        match &submission.commands[2] {
            CommandV3::Dispatch3d(dispatch) => assert_eq!(
                dispatch.bindings,
                vec![BufferBinding {
                    allocation_id: 0x4000,
                    generation: 1,
                    offset: 0x80,
                    length: 0x120,
                }]
            ),
            other => panic!("third command is {other:?}"),
        }
        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
    }

    /// Two views set in call order produce two bindings in that order, and
    /// each is also emitted at its own slot for a sparse root signature.
    #[test]
    fn two_compute_root_views_produce_two_bindings_in_call_order() {
        let mut producer = compute_producer(31);
        producer
            .set_compute_root_buffer_view(compute_view(0, 0x4000))
            .expect("first view");
        producer
            .set_compute_root_buffer_view(compute_view(1, 0x5000))
            .expect("second view");
        producer.dispatch(1, 1, 1).expect("dispatch");

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_SET_COMPUTE_PIPELINE,
                OP_SET_ROOT_BUFFER_VIEW,
                OP_SET_ROOT_BUFFER_VIEW,
                OP_DISPATCH_3D,
            ]
        );
        let views: Vec<u16> = submission
            .commands
            .iter()
            .filter_map(|command| match command {
                CommandV3::SetRootBufferView(view) => Some(view.slot),
                _ => None,
            })
            .collect();
        assert_eq!(views, vec![0, 1], "stateful views keep their slots");
        match &submission.commands[3] {
            CommandV3::Dispatch3d(dispatch) => assert_eq!(
                dispatch.bindings,
                vec![compute_binding(0x4000), compute_binding(0x5000)]
            ),
            other => panic!("last command is {other:?}"),
        }
    }

    /// A view at a slot after a gap is still bound at its own slot; the
    /// dispatch payload only carries the contiguous run from slot 0 (the wire
    /// binds it at `[[buffer(0)]]`), so nothing is mis-bound.
    #[test]
    fn a_sparse_compute_view_is_bound_at_its_own_slot() {
        let mut producer = compute_producer(32);
        producer
            .set_compute_root_constants(0, &[7], 0)
            .expect("slot 0 constants");
        producer
            .set_compute_root_buffer_view(compute_view(2, 0x6000))
            .expect("slot 2 view");
        producer.dispatch(1, 1, 1).expect("dispatch");

        let submission = producer.flush().expect("flush");
        match &submission.commands[2] {
            CommandV3::SetRootBufferView(view) => assert_eq!(view.slot, 2),
            other => panic!("third command is {other:?}"),
        }
        match &submission.commands[3] {
            CommandV3::Dispatch3d(dispatch) => {
                assert!(
                    dispatch.bindings.is_empty(),
                    "a slot 2 view is not [[buffer(0)]]"
                );
            }
            other => panic!("fourth command is {other:?}"),
        }
    }

    /// Root constants stay inline and are re-emitted before every dispatch,
    /// alongside the bindings.
    #[test]
    fn compute_constants_and_bindings_reach_every_dispatch() {
        let mut producer = compute_producer(33);
        producer
            .set_compute_root_constants(2, &[0x1122_3344, 0x5566_7788], 0)
            .expect("root constants");
        producer
            .set_compute_root_buffer_view(compute_view(0, 0x4000))
            .expect("root view");
        producer.dispatch(1, 1, 1).expect("first dispatch");
        producer.dispatch(1, 1, 1).expect("second dispatch");

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_SET_COMPUTE_PIPELINE,
                OP_ROOT_CONSTANTS,
                OP_SET_ROOT_BUFFER_VIEW,
                OP_DISPATCH_3D,
                OP_ROOT_CONSTANTS,
                OP_SET_ROOT_BUFFER_VIEW,
                OP_DISPATCH_3D,
            ]
        );
        match &submission.commands[1] {
            CommandV3::SetRootConstants(constants) => {
                assert_eq!(constants.slot, 2);
                assert_eq!(
                    constants.bytes,
                    [0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55]
                );
            }
            other => panic!("second command is {other:?}"),
        }
        for index in [3, 6] {
            match &submission.commands[index] {
                CommandV3::Dispatch3d(dispatch) => {
                    assert_eq!(dispatch.bindings, vec![compute_binding(0x4000)]);
                }
                other => panic!("command {index} is {other:?}"),
            }
        }
    }

    /// A mixed buffer+texture table is recorded as one table and survives the
    /// wire, so a registered resource sits beside a buffer range without
    /// dropping either entry.
    #[test]
    fn a_mixed_descriptor_table_is_recorded_and_round_trips() {
        let mut producer = compute_producer(46);
        let table = DescriptorTableV3 {
            set: 0,
            base_register: 1,
            kind: DescriptorKind::Uav,
            bindings: vec![
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: 0x7000,
                    generation: 1,
                    offset: 16,
                    length: 256,
                }),
                DescriptorTableEntryV3::Texture(0x2100),
            ],
        };
        producer
            .set_compute_descriptor_table(table.clone())
            .expect("a mixed table is accepted");
        producer.dispatch(1, 1, 1).expect("dispatch");

        let submission = flush_for_wire(&mut producer);
        let recorded = submission
            .commands
            .iter()
            .find_map(|command| match command {
                CommandV3::SetDescriptorTable(recorded) => Some(recorded.clone()),
                _ => None,
            })
            .expect("the table command");
        assert_eq!(recorded, table, "both entries reached the producer submission");

        let frame = victory_metal::wire_v3::encode_submission_v3(&submission)
            .expect("a mixed table encodes");
        let decoded = decode_submission_v3(&frame).expect("a mixed table decodes");
        assert_eq!(decoded, submission);
    }

    /// A compute descriptor table is recorded at its root slot before the
    /// dispatch; its ranges are the table's, not dispatch bindings.
    #[test]
    fn a_compute_descriptor_table_precedes_the_dispatch() {
        let mut producer = compute_producer(34);
        let table = DescriptorTableV3 {
            set: 1,
            base_register: 1,
            kind: DescriptorKind::Uav,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: 0x7000,
                generation: 1,
                offset: 16,
                length: 256,
            })],
        };
        producer
            .set_compute_descriptor_table(table.clone())
            .expect("compute table");
        producer.dispatch(1, 1, 1).expect("dispatch");

        let submission = producer.flush().expect("flush");
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        assert_eq!(
            opcodes,
            vec![
                OP_SET_COMPUTE_PIPELINE,
                OP_DESCRIPTOR_TABLE,
                OP_DISPATCH_3D,
            ]
        );
        match &submission.commands[1] {
            CommandV3::SetDescriptorTable(recorded) => assert_eq!(*recorded, table),
            other => panic!("second command is {other:?}"),
        }
        match &submission.commands[2] {
            CommandV3::Dispatch3d(dispatch) => assert!(
                dispatch.bindings.is_empty(),
                "a table's ranges ride on the table, not [[buffer(0)]]"
            ),
            other => panic!("last command is {other:?}"),
        }
    }

    /// A dispatch with no compute root view or table is counted by name, so an
    /// empty-binding dispatch is visible instead of silent.
    #[test]
    fn a_compute_dispatch_without_bindings_is_counted() {
        use crate::native_metal::telemetry;

        let before = telemetry::compute_dispatches_without_bindings();
        let mut producer = compute_producer(35);
        producer.dispatch(1, 1, 1).expect("unbound dispatch");
        producer.flush().expect("flush");
        assert_eq!(
            telemetry::compute_dispatches_without_bindings(),
            before + 1,
            "an unbound dispatch must be counted"
        );

        let before = telemetry::compute_dispatches_without_bindings();
        let mut producer = compute_producer(36);
        producer
            .set_compute_root_buffer_view(compute_view(0, 0x4000))
            .expect("bound view");
        producer.dispatch(1, 1, 1).expect("bound dispatch");
        producer.flush().expect("flush");
        assert_eq!(
            telemetry::compute_dispatches_without_bindings(),
            before,
            "a bound dispatch must not be counted"
        );
    }

    /// The compute dispatch that writes the indirect argument buffer is
    /// ordered before the indirect draw that reads it, with the barrier the
    /// title recorded between them, and both name the same allocation.
    #[test]
    fn a_compute_dispatch_precedes_the_indirect_draw_it_feeds() {
        let arguments = arguments(1, false);
        let mut producer = compute_producer(37);
        producer
            .set_compute_root_buffer_view(compute_view(0, arguments.allocation_id))
            .expect("argument buffer as UAV");
        producer.dispatch(1, 1, 1).expect("compute culling");
        producer
            .resource_barrier(&[BarrierEntry {
                allocation_id: arguments.allocation_id,
                generation: 1,
                offset: 0,
                length: 64,
                before_state: 0x8,
                after_state: 0x40,
            }])
            .expect("UAV barrier");
        let (colors, depth) = targets();
        producer.set_render_targets(&colors, depth).expect("targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        producer
            .execute_indirect_draw(arguments)
            .expect("indirect draw");

        let submission = flush_for_wire(&mut producer);
        let opcodes: Vec<u16> = submission.commands.iter().map(CommandV3::opcode).collect();
        let dispatch_at = opcodes
            .iter()
            .position(|opcode| *opcode == OP_DISPATCH_3D)
            .expect("compute dispatch");
        let barrier_at = opcodes
            .iter()
            .position(|opcode| *opcode == OP_RESOURCE_BARRIER)
            .expect("barrier");
        let indirect_at = opcodes
            .iter()
            .position(|opcode| *opcode == OP_EXECUTE_INDIRECT_DRAW)
            .expect("indirect draw");
        assert!(
            dispatch_at < barrier_at && barrier_at < indirect_at,
            "dispatch -> barrier -> indirect draw, got {opcodes:?}"
        );
        match &submission.commands[dispatch_at] {
            CommandV3::Dispatch3d(dispatch) => assert_eq!(
                dispatch.bindings,
                vec![compute_binding(arguments.allocation_id)],
                "the dispatch writes the buffer the indirect draw reads"
            ),
            other => panic!("command {dispatch_at} is {other:?}"),
        }
        match &submission.commands[indirect_at] {
            CommandV3::ExecuteIndirectDraw(draw) => {
                assert_eq!(draw.arguments.allocation_id, arguments.allocation_id)
            }
            other => panic!("command {indirect_at} is {other:?}"),
        }
        let bytes = MetalProducer::encode(&submission).expect("encode");
        assert_eq!(decode_submission_v3(&bytes).expect("decode"), submission);
    }

    /// An unregistered or unresolved compute binding is `E_FAIL` with a named
    /// reason, and a list that recorded nothing else submits nothing while
    /// counting the drop.
    #[test]
    fn an_unregistered_or_unresolved_compute_binding_is_e_fail() {
        const E_FAIL: i32 = 0x8000_4005_u32 as i32;
        for (index, error) in [
            ProducerError::unregistered(
                "a compute root view's allocation is not registered with the host",
            ),
            ProducerError::unresolved("a compute root view could not be resolved"),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(error.hresult(), E_FAIL, "the title sees E_FAIL");
            assert_eq!(error.opcode(), None, "no opcode is invented");

            let mut list = MetalList::new(38).expect("list");
            list.note_error(error);
            let closed = list.close().expect_err("close reports the refusal");
            assert_eq!(closed.hresult(), E_FAIL);
            assert!(
                list.take().is_empty(),
                "a list with no surviving command submits nothing"
            );
            assert_eq!(list.commands_dropped(), 1);
            let class = if index == 0 {
                command_drop_census::UNREGISTERED
            } else {
                command_drop_census::UNRESOLVED
            };
            assert_eq!(list.commands_dropped_kinds()[class], 1);
        }
    }

    /// One unrepresentable call drops itself: the three commands the list did
    /// record still reach the host, and the one drop is counted and classed.
    #[test]
    fn one_refused_call_drops_itself_and_the_rest_of_the_list_submits() {
        let before = command_drop_census::counts();
        let mut list = MetalList::new(41).expect("list");
        list.producer_mut()
            .copy_buffer(resource(0x1000), 0, resource(0x2000), 0, 64)
            .expect("first copy");
        // The unrepresentable call in the middle: a descriptor table that
        // cannot be enumerated is a binding refusal, and it appends no command.
        list.note_error(ProducerError::unsupported(
            "SetComputeRootDescriptorTable: the table could not be enumerated",
        ));
        list.producer_mut()
            .copy_buffer(resource(0x3000), 0, resource(0x4000), 0, 64)
            .expect("second copy");
        list.producer_mut()
            .copy_buffer(resource(0x5000), 0, resource(0x6000), 0, 64)
            .expect("third copy");

        let error = list.close().expect_err("close still reports the refusal");
        assert_eq!(error.hresult(), 0x8000_4001_u32 as i32, "E_NOTIMPL");

        let pending = list.take();
        assert_eq!(pending.len(), 1, "the survivors are one submission");
        let opcodes: Vec<u16> = pending[0]
            .commands
            .iter()
            .map(CommandV3::opcode)
            .collect();
        assert_eq!(
            opcodes,
            vec![OP_COPY_BUFFER, OP_COPY_BUFFER, OP_COPY_BUFFER],
            "the three recorded commands submit and nothing is invented"
        );
        assert_eq!(list.failures(), 1, "the refusal counter is unchanged");
        assert_eq!(list.commands_dropped(), 1, "one command dropped");
        assert_eq!(
            list.commands_dropped_kinds(),
            {
                let mut kinds = [0; command_drop_census::KINDS];
                kinds[command_drop_census::UNSUPPORTED] = 1;
                kinds
            },
            "the drop is classed as unsupported, not as a refusal"
        );
        let after = command_drop_census::counts();
        assert_eq!(
            after[command_drop_census::UNSUPPORTED] - before[command_drop_census::UNSUPPORTED],
            1,
            "the session census counts the same drop once"
        );
    }

    /// A list whose every command is refused submits nothing and reports the
    /// count under each reason class.
    #[test]
    fn a_list_whose_every_command_is_refused_submits_nothing_and_counts_them() {
        let before = command_drop_census::total();
        let mut list = MetalList::new(42).expect("list");
        list.note_error(ProducerError::unsupported("ExecuteIndirect"));
        list.note_error(ProducerError::unregistered(
            "a compute root view's allocation is not registered with the host",
        ));
        list.note_error(ProducerError::unresolved(
            "a compute root view could not be resolved",
        ));

        let error = list.close().expect_err("close reports the first refusal");
        assert_eq!(error.hresult(), 0x8000_4001_u32 as i32);
        assert!(
            list.take().is_empty(),
            "a list with no surviving command submits nothing"
        );
        assert_eq!(list.commands_dropped(), 3);
        assert_eq!(
            list.commands_dropped_kinds(),
            {
                let mut kinds = [0; command_drop_census::KINDS];
                kinds[command_drop_census::UNSUPPORTED] = 1;
                kinds[command_drop_census::UNREGISTERED] = 1;
                kinds[command_drop_census::UNRESOLVED] = 1;
                kinds
            }
        );
        assert_eq!(
            command_drop_census::total() - before,
            3,
            "every dropped command is in the session census"
        );
    }

    /// A view or table that names no live allocation is refused before it can
    /// reach a dispatch.
    #[test]
    fn invalid_compute_bindings_are_refused() {
        let mut producer = compute_producer(39);
        let error = producer
            .set_compute_root_buffer_view(RootBufferView {
                slot: 0,
                allocation_id: 0,
                generation: 1,
                offset: 0,
                length: 64,
            })
            .expect_err("zero allocation");
        assert_eq!(
            error,
            ProducerError::InvalidResource {
                operation: "resource identity"
            }
        );
        let error = producer
            .set_compute_descriptor_table(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Cbv,
                bindings: Vec::new(),
            })
            .expect_err("empty table");
        assert_eq!(error.opcode(), Some(OP_DESCRIPTOR_TABLE));
        assert!(
            producer.commands().is_empty(),
            "a refusal leaves no command"
        );
    }

    // ------------------------------------------ draw-list hint state (Boot #13)

    /// The four Boot #13 draw-list calls are state changes, not refusals: a
    /// null index buffer unbinds, the two hints record their value, and both
    /// the undefined topology and an adjacency topology are accepted without a
    /// command. No named refusal is counted and no command is emitted.
    #[test]
    fn the_four_boot_refusal_cases_are_named_counters_not_refusals() {
        let before = hint_census::counts();
        let refusals_before = crate::native_metal::telemetry::named_refusal_histogram();
        let mut producer = MetalProducer::new(40, 1).expect("producer");

        producer.unbind_index_buffer().expect("a null index is a legal unbind");
        producer
            .set_pixel_shader_depth_order(2)
            .expect("a depth-order hint");
        producer.set_shading_rate(3).expect("a shading-rate hint");
        producer
            .set_topology_value(0)
            .expect("UNDEFINED is no change");
        producer
            .set_topology_value(10)
            .expect("adjacency is a named hint");

        assert_eq!(
            producer.pixel_shader_depth_order(),
            Some(2),
            "the depth-order value is recorded"
        );
        assert_eq!(
            producer.shading_rate(),
            Some(3),
            "the shading-rate value is recorded"
        );
        assert!(
            producer.graphics.topology.is_none(),
            "neither UNDEFINED nor an adjacency hint changes the topology"
        );
        assert!(
            producer.commands().is_empty(),
            "none of the four emits a wire command"
        );

        let after = hint_census::counts();
        assert_eq!(
            [
                after[hint_census::DRAW_LIST_INDEX_UNBIND]
                    - before[hint_census::DRAW_LIST_INDEX_UNBIND],
                after[hint_census::DEPTH_ORDER_HINTS] - before[hint_census::DEPTH_ORDER_HINTS],
                after[hint_census::SHADING_RATE_HINTS] - before[hint_census::SHADING_RATE_HINTS],
                after[hint_census::TOPOLOGY_HINTS] - before[hint_census::TOPOLOGY_HINTS],
                after[hint_census::TOPOLOGY_UNDEFINED] - before[hint_census::TOPOLOGY_UNDEFINED],
            ],
            [1, 1, 1, 1, 1],
            "every accepted call is counted under its own name"
        );
        assert_eq!(
            crate::native_metal::telemetry::named_refusal_histogram(),
            refusals_before,
            "none of the four is a refusal"
        );
    }

    /// Every value of the D3D12 primitive-topology enum (`0..=64`) is either
    /// mapped to a Wire v3 topology or accepted as a named hint: zero refusals.
    #[test]
    fn every_d3d12_topology_value_is_mapped_or_an_accepted_hint() {
        let refusals_before = crate::native_metal::telemetry::named_refusal_histogram();
        let mut mapped = 0;
        let mut hints = 0;
        let mut undefined = 0;
        for value in 0..=64u32 {
            let before = hint_census::counts();
            let mut producer = MetalProducer::new(41, 1).expect("producer");
            producer
                .set_topology_value(value)
                .unwrap_or_else(|error| panic!("topology {value} was refused: {error}"));

            let expected = match value {
                0 => {
                    undefined += 1;
                    None
                }
                1 => {
                    mapped += 1;
                    Some(PrimitiveTopology::PointList)
                }
                2 => {
                    mapped += 1;
                    Some(PrimitiveTopology::LineList)
                }
                3 => {
                    mapped += 1;
                    Some(PrimitiveTopology::LineStrip)
                }
                4 => {
                    mapped += 1;
                    Some(PrimitiveTopology::TriangleList)
                }
                5 => {
                    mapped += 1;
                    Some(PrimitiveTopology::TriangleStrip)
                }
                17 => {
                    // ADR-065: the Xbox rect list is a real topology, not a hint.
                    mapped += 1;
                    Some(PrimitiveTopology::RectList)
                }
                _ => {
                    hints += 1;
                    None
                }
            };
            assert_eq!(
                producer.graphics.topology, expected,
                "topology {value} recorded the wrong mapping"
            );
            let after = hint_census::counts();
            assert_eq!(
                after[hint_census::TOPOLOGY_HINTS] > before[hint_census::TOPOLOGY_HINTS],
                !matches!(value, 0 | 1..=5 | 17),
                "topology {value} hint count"
            );
            assert_eq!(
                after[hint_census::TOPOLOGY_UNDEFINED] > before[hint_census::TOPOLOGY_UNDEFINED],
                value == 0,
                "topology {value} undefined count"
            );
            assert!(
                producer.commands().is_empty(),
                "topology {value} emits no command before a draw"
            );
        }
        assert_eq!((mapped, hints, undefined), (6, 58, 1));
        assert_eq!(
            crate::native_metal::telemetry::named_refusal_histogram(),
            refusals_before,
            "the whole enum is accepted without a refusal"
        );
    }

    /// A valid topology still lowers to the same `SetPrimitiveTopology` command
    /// as before: accepting the rest of the enum changes nothing for `1..=5`.
    #[test]
    fn a_mapped_topology_still_emits_the_same_wire_command() {
        for (value, expected) in [
            (1, PrimitiveTopology::PointList),
            (2, PrimitiveTopology::LineList),
            (3, PrimitiveTopology::LineStrip),
            (4, PrimitiveTopology::TriangleList),
            (5, PrimitiveTopology::TriangleStrip),
        ] {
            let mut producer = MetalProducer::new(42, 1).expect("producer");
            let (colors, depth) = targets();
            producer
                .set_render_targets(&colors, depth)
                .expect("render targets");
            producer.set_pipeline(0x900).expect("pipeline");
            producer
                .set_topology_value(value)
                .expect("a mapped topology");
            producer.draw(3, 1, 0, 0).expect("draw");

            let submission = flush_for_wire(&mut producer);
            assert!(
                submission.commands.iter().any(|command| {
                    matches!(
                        command,
                        CommandV3::SetPrimitiveTopology(topology) if *topology == expected
                    )
                }),
                "topology {value} did not emit {expected:?}"
            );
        }
    }

    /// `IASetIndexBuffer(null)` after a valid binding keeps the last buffer:
    /// D3D12 clears the view, but the title's state block draws with the
    /// retained binding. The unbind emits no command, is counted by name, and
    /// the following indexed draw succeeds against the remembered buffer.
    #[test]
    fn a_null_index_unbind_keeps_the_last_binding_and_a_later_indexed_draw_uses_it() {
        let mut producer = MetalProducer::new(43, 1).expect("producer");
        producer
            .set_index_buffer_at(0x20_0000, 256, 57)
            .expect("a valid index buffer");
        let before = hint_census::counts();
        producer
            .unbind_index_buffer()
            .expect("a null index is a legal unbind");
        assert_eq!(
            producer.graphics.index,
            Some(IndexBufferBinding {
                allocation_id: 0x20_0000,
                generation: 1,
                offset: 0,
                length: 256,
                format: IndexFormat::Uint16,
            }),
            "the last non-null index binding is retained"
        );
        assert!(
            producer.commands().is_empty(),
            "an unbind emits no wire command"
        );
        let after = hint_census::counts();
        assert_eq!(
            after[hint_census::DRAW_LIST_INDEX_UNBIND]
                - before[hint_census::DRAW_LIST_INDEX_UNBIND],
            1,
            "the unbind is counted by name"
        );

        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        producer
            .draw_indexed(3, 1, 0, 0, 0)
            .expect("a draw after a null view reads the retained index buffer");
        let submission = flush_for_wire(&mut producer);
        assert!(
            submission
                .commands
                .iter()
                .any(|command| matches!(command, CommandV3::DrawIndexedInstanced(_))),
            "the indexed draw reached the wire"
        );
        assert!(
            submission.commands.iter().any(|command| matches!(
                command,
                CommandV3::SetIndexBuffer(binding)
                    if binding.allocation_id == 0x20_0000 && binding.length == 256
            )),
            "the retained binding is re-emitted when the pass opens"
        );
    }

    /// A draw with no index buffer *ever* bound is the one genuine absence and
    /// keeps its named refusal (the refusal leaves no command behind).
    #[test]
    fn an_indexed_draw_with_no_index_buffer_ever_bound_is_refused_by_name() {
        let mut producer = MetalProducer::new(44, 1).expect("producer");
        producer
            .unbind_index_buffer()
            .expect("a null index is a legal unbind");

        let error = producer
            .draw_indexed(3, 1, 0, 0, 0)
            .expect_err("an indexed draw with no index buffer is a real error");
        assert_eq!(
            error.operation(),
            Some("DrawIndexed: no index buffer was ever bound")
        );
        assert_eq!(error.opcode(), Some(OP_DRAW_INDEXED_INSTANCED));
        assert!(
            producer.commands().is_empty(),
            "the refused draw leaves no command"
        );

        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("pipeline");
        producer
            .set_index_buffer_at(0x20_0000, 256, 57)
            .expect("a first index buffer");
        producer
            .draw_indexed(3, 1, 0, 0, 0)
            .expect("an index buffer now exists");
    }

    /// Two root constants with the same title slot but different translated
    /// spaces stay two records in the encoded plan, in set order.
    #[test]
    fn root_constants_with_the_same_slot_but_different_spaces_survive_encoding() {
        let mut producer = MetalProducer::new(51, 1).expect("producer");
        producer
            .set_graphics_root_constants_at(0, 0, &[0x11], 0)
            .expect("space 0 constants");
        producer
            .set_graphics_root_constants_at(0, 1, &[0x22], 0)
            .expect("space 1 constants");

        let plan = producer.root_arguments();
        assert_eq!(plan.len(), 2, "neither argument is collapsed");
        assert_eq!((plan[0].root_parameter, plan[0].space), (0, 0));
        assert_eq!((plan[1].root_parameter, plan[1].space), (0, 1));

        let encoded = producer.encode_root_arguments().expect("the plan encodes");
        assert_eq!(
            crate::native_metal::bindings::decode_root_arguments(&encoded)
                .expect("the plan decodes"),
            plan,
            "the plan round-trips with both spaces"
        );

        // The wire frame itself is untouched: the canonical codec still
        // round-trips the submission the producer flushes.
        let submission = flush_for_wire(&mut producer);
        let frame = MetalProducer::encode(&submission).expect("the frame encodes");
        let decoded = decode_submission_v3(&frame).expect("the frame decodes");
        assert_eq!(decoded, submission);
    }

    /// A constants write past the block a translated pipeline declared is a
    /// named refusal, counted under its own class.
    #[test]
    fn a_constants_write_past_the_declared_block_is_refused_by_name() {
        let mut producer = MetalProducer::new(52, 1).expect("producer");
        producer.declare_root_constant_block(RootSignatureStage::Graphics, 0, 0, 2);
        producer
            .set_graphics_root_constants(0, &[1, 2], 0)
            .expect("two dwords fit the declared block");
        let before = root_argument_census::counts()[root_argument_census::CONSTANTS_BEYOND_BLOCK];
        let error = producer
            .set_graphics_root_constants(0, &[1, 2, 3], 0)
            .expect_err("a third dword is past the block");
        assert_eq!(
            error.operation(),
            Some("Set*Root32BitConstants: the write is past the declared root-constant block")
        );
        assert_eq!(
            root_argument_census::counts()[root_argument_census::CONSTANTS_BEYOND_BLOCK],
            before + 1
        );
    }

    /// The submission seam hands a sink the plan beside the unchanged frame.
    #[test]
    fn a_submission_carries_the_root_argument_plan_to_its_sink() {
        let mut producer = MetalProducer::new(53, 1).expect("producer");
        producer
            .set_graphics_root_constants_at(4, 0, &[7], 0)
            .expect("space 0 constants");
        producer
            .set_graphics_root_constants_at(4, 1, &[9], 0)
            .expect("space 1 constants");

        let mut sink = RecordingSink::new();
        producer.submit(&mut sink).expect("submit");
        let plan = sink.root_arguments(0).expect("the sink kept the plan");
        assert_eq!(plan.len(), 2);
        // The user-data-space entry describes the packed block the wire
        // carries; the explicit non-user-data-space entry keeps its raw
        // shape. Their relative order is not part of the contract.
        let packed = plan
            .iter()
            .find(|argument| argument.space == USER_DATA_SPACE as u16)
            .expect("the packed block is in the plan");
        assert_eq!(packed.root_parameter, 4);
        assert_eq!(packed.offset, 0);
        assert_eq!(packed.size, 4, "one dword");
        let legacy = plan
            .iter()
            .find(|argument| argument.space == 1)
            .expect("the non-user-data-space entry is still named");
        assert_eq!((legacy.root_parameter, legacy.space), (4, 1));
        assert_eq!(
            sink.submissions().len(),
            1,
            "the frame is still carried exactly once"
        );
    }

    /// ADR-064: `SetDescriptorHeaps` is recorded as list state and carried as
    /// one wire command; a later table bind can read the active heaps.
    #[test]
    fn set_descriptor_heaps_is_recorded_and_emitted() {
        let view = victory_metal::wire_v3::DescriptorHeapRefV3 {
            allocation_id: 31,
            generation: 2,
            offset: 128,
            gpu_base: 0x1_0000_0000,
            stride: 32,
            count: 1024,
            active: true,
        };
        let sampler = victory_metal::wire_v3::DescriptorHeapRefV3 {
            allocation_id: 32,
            generation: 1,
            offset: 0,
            gpu_base: 0x2_0000_0000,
            stride: 16,
            count: 64,
            active: true,
        };
        let heaps = DescriptorHeapsV3 {
            cbv_srv_uav: Some(view),
            sampler: Some(sampler),
        };
        let mut producer = MetalProducer::new(43, 1).expect("producer");
        assert!(producer.descriptor_heaps().is_none());
        producer
            .set_descriptor_heaps(heaps)
            .expect("the heaps record");
        assert_eq!(producer.descriptor_heaps(), Some(&heaps));
        let submission = flush_for_wire(&mut producer);
        assert!(
            submission.commands.iter().any(|command| {
                matches!(command, CommandV3::SetDescriptorHeaps(recorded) if *recorded == heaps)
            }),
            "the heaps command is on the wire"
        );
    }

    /// A producer-generated stream that mixes every family the boot recorded —
    /// list-wide heap state, graphics setup, a dispatch, a pass with a clear
    /// and an indexed draw, then a second dispatch — is accepted by the real
    /// ARM64 segment planner, and every compute segment holds only commands a
    /// compute encoder executes.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_mixed_producer_stream_plans_into_clean_encoder_segments() {
        use victory_metal::macos::render::{SegmentKind, plan_encoder_segments};

        let mut producer = MetalProducer::new(61, 1).expect("producer");
        let heaps = test_heaps(2);
        producer
            .set_descriptor_heaps(heaps)
            .expect("list-wide heap state");

        // Graphics setup recorded before any work, as a title does.
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer
            .set_viewport(0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0)
            .expect("viewport");
        producer
            .set_scissor_edges(0, 0, 1920, 1080)
            .expect("scissor");
        producer.set_topology_value(4).expect("topology");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        producer
            .set_blend_factor([0.5, 0.25, 0.0, 1.0])
            .expect("blend factor");
        producer.set_stencil_ref(3).expect("stencil reference");
        producer
            .set_vertex_buffers_at(
                0,
                &[VertexBufferView {
                    address: 0x10_0000,
                    size: 4096,
                    stride: 32,
                }],
            )
            .expect("vertex buffer");
        producer
            .set_index_buffer_bound(IndexBufferBinding {
                allocation_id: 0x20_0000,
                generation: 1,
                offset: 512,
                length: 4096,
                format: IndexFormat::Uint32,
            })
            .expect("index buffer");

        // First dispatch: compute state only.
        producer
            .set_compute_pipeline(0x700)
            .expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([8, 8, 1])
            .expect("threadgroup size");
        producer
            .set_compute_root_constants(0, &[1, 2, 3, 4], 0)
            .expect("compute constants");
        producer
            .set_compute_root_buffer_view_at(
                victory_metal::wire_v3::RootBufferView {
                    slot: 2,
                    allocation_id: 0x40_0000,
                    generation: 1,
                    offset: 0,
                    length: 4096,
                },
                0,
            )
            .expect("compute root view");
        producer.dispatch(4, 4, 1).expect("first dispatch");

        // The recorded pass: its clear folds into the pass load action.
        producer
            .clear_render_target(resource(0x1000), [0.0, 0.25, 0.5, 1.0])
            .expect("clear");
        record_draw(&mut producer);
        // Second dispatch: a new compute segment after the render segment.
        producer.dispatch(2, 2, 1).expect("second dispatch");

        let submission = flush_for_wire(&mut producer);
        let commands = &submission.commands;
        let plan =
            plan_encoder_segments(commands).expect("the host planner accepts the mixed stream");

        // The counts the plan must reflect, counted on the emitted stream.
        let dispatches = commands
            .iter()
            .filter(|command| matches!(command, CommandV3::Dispatch3d(_)))
            .count();
        let draws = commands
            .iter()
            .filter(|command| matches!(command, CommandV3::DrawIndexedInstanced(_)))
            .count();
        let clear_loads: usize = commands
            .iter()
            .filter_map(|command| match command {
                CommandV3::BeginRenderPass(pass) => Some(
                    pass.colors
                        .iter()
                        .filter(|color| color.load == LoadOp::Clear)
                        .count(),
                ),
                _ => None,
            })
            .sum();
        assert_eq!(
            (dispatches, draws, clear_loads),
            (2, 1, 1),
            "the producer emitted two dispatches, one indexed draw and one clear load action"
        );

        let compute = assert_compute_segments_are_clean(commands, &plan);
        assert_eq!(compute.len(), 2, "one compute segment per dispatch run");
        assert_eq!(
            compute
                .iter()
                .map(|(dispatches, _)| dispatches)
                .sum::<usize>(),
            dispatches,
            "every dispatch executes in a compute segment"
        );
        // The only command a compute range may hold that is not compute-only
        // is the list-wide `SetDescriptorHeaps` (ADR-064) the title recorded
        // before any work: the wire has no segment separator, so a command
        // recorded before the first work opens the run the first segment
        // starts at. Accepting list-wide state in a compute range is the
        // host's half of the contract (C22-HOST); the guest guarantees that no
        // encoder state ever leaks there.
        let heaps_at = commands
            .iter()
            .position(|command| matches!(command, CommandV3::SetDescriptorHeaps(_)))
            .expect("the heaps command is on the wire");
        for segment in &plan {
            let SegmentKind::Compute(indexes) = &segment.kind else {
                continue;
            };
            for &index in indexes {
                let list_wide = matches!(commands[index], CommandV3::SetDescriptorHeaps(_));
                assert_eq!(
                    list_wide,
                    index == heaps_at,
                    "command {index} is list-wide state only at the heap bind"
                );
            }
        }

        let mut render_draws = 0usize;
        let mut render_clear_loads = 0usize;
        let mut render_viewports = 0usize;
        for segment in &plan {
            let SegmentKind::Render { carried, body, .. } = &segment.kind else {
                continue;
            };
            for index in carried.iter().copied().chain(body.clone()) {
                match &commands[index] {
                    CommandV3::BeginRenderPass(pass) => {
                        render_clear_loads += pass
                            .colors
                            .iter()
                            .filter(|color| color.load == LoadOp::Clear)
                            .count();
                    }
                    CommandV3::DrawIndexedInstanced(_) => render_draws += 1,
                    CommandV3::SetViewport(_) => render_viewports += 1,
                    CommandV3::Dispatch3d(_) | CommandV3::ExecuteIndirectDispatch(_) => {
                        panic!("a dispatch reached a render segment")
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(render_draws, draws, "the indexed draw executes in its pass");
        assert_eq!(
            render_clear_loads, clear_loads,
            "the clear executes in its pass"
        );
        assert_eq!(
            render_viewports, 1,
            "the viewport is encoder state in the pass"
        );
        assert!(
            commands
                .iter()
                .any(|command| matches!(command, CommandV3::SetBlendFactor(_))),
            "the blend factor reaches the render segment"
        );
        assert!(
            commands
                .iter()
                .any(|command| matches!(command, CommandV3::SetStencilRef(_))),
            "the stencil reference reaches the render segment"
        );
    }

    /// Graphics-only state recorded before a dispatch is never emitted in the
    /// dispatch's preamble: it waits for the render pass that needs it, and the
    /// host planner puts it inside that pass's segment.
    #[cfg(target_os = "macos")]
    #[test]
    fn graphics_state_recorded_before_a_dispatch_never_reaches_a_compute_segment() {
        use victory_metal::macos::render::{SegmentKind, plan_encoder_segments};

        let mut producer = MetalProducer::new(62, 1).expect("producer");
        // A title that sets its pass state and then runs a compute job.
        producer
            .set_viewport(0.0, 0.0, 1280.0, 720.0, 0.0, 1.0)
            .expect("viewport");
        producer
            .set_scissor_edges(0, 0, 1280, 720)
            .expect("scissor");
        producer.set_topology_value(4).expect("topology");
        producer
            .set_blend_factor([1.0, 1.0, 1.0, 1.0])
            .expect("blend factor");
        producer.set_stencil_ref(9).expect("stencil reference");
        producer.set_pipeline(0x900).expect("graphics pipeline");

        producer
            .set_compute_pipeline(0x700)
            .expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([4, 4, 1])
            .expect("threadgroup size");
        producer
            .dispatch(1, 1, 1)
            .expect("dispatch with no pass open");

        let after_dispatch = producer.commands().to_vec();
        assert!(
            after_dispatch
                .iter()
                .all(|command| !is_graphics_only(command)),
            "no graphics-only command was emitted for a dispatch: {after_dispatch:?}"
        );

        // Now the graphics work that needs the state.
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        record_draw(&mut producer);

        let submission = flush_for_wire(&mut producer);
        let commands = &submission.commands;
        let plan = plan_encoder_segments(commands).expect("the host planner accepts the stream");
        let compute = assert_compute_segments_are_clean(commands, &plan);
        assert_eq!(compute.len(), 1);
        assert_eq!(compute[0].0, 1, "one dispatch in the compute segment");
        assert!(
            compute[0].1,
            "the compute segment selects its pipeline before the dispatch"
        );

        let viewport_indices: Vec<usize> = commands
            .iter()
            .enumerate()
            .filter(|(_, command)| matches!(command, CommandV3::SetViewport(_)))
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            viewport_indices.len(),
            1,
            "the viewport is emitted once, for the pass that needs it"
        );
        let viewport_index = viewport_indices[0];
        let in_render_segment = plan.iter().any(|segment| {
            matches!(
                &segment.kind,
                SegmentKind::Render { carried, body, .. }
                    if carried.contains(&viewport_index) || body.contains(&viewport_index)
            )
        });
        assert!(
            in_render_segment,
            "the viewport belongs to a render segment, not the compute preamble"
        );
    }

    /// `DrawIndexedInstanced` reaches the wire with every parameter verbatim
    /// and with a complete, real index-buffer binding in the same pass: a
    /// non-zero allocation, its generation, the exact byte offset and the
    /// element width the title named.
    #[test]
    fn an_indexed_draw_carries_its_exact_parameters_and_index_binding() {
        let mut producer = MetalProducer::new(63, 1).expect("producer");
        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        producer
            .set_vertex_buffers_at(
                0,
                &[VertexBufferView {
                    address: 0x10_0000,
                    size: 2048,
                    stride: 24,
                }],
            )
            .expect("vertex buffer");
        let binding = IndexBufferBinding {
            allocation_id: 0x20_0000,
            generation: 7,
            offset: 512,
            length: 4096,
            format: IndexFormat::Uint32,
        };
        producer
            .set_index_buffer_bound(binding)
            .expect("index buffer");
        producer
            .draw_indexed(12, 3, 5, -2, 7)
            .expect("indexed draw");

        let submission = flush_for_wire(&mut producer);
        let commands = &submission.commands;
        let index_at = commands
            .iter()
            .position(|command| matches!(command, CommandV3::SetIndexBuffer(_)))
            .expect("the pass carries the index binding");
        let draw_at = commands
            .iter()
            .position(|command| matches!(command, CommandV3::DrawIndexedInstanced(_)))
            .expect("the indexed draw reached the wire");
        assert!(
            index_at < draw_at,
            "the index buffer is bound before the draw that reads it"
        );

        match &commands[index_at] {
            CommandV3::SetIndexBuffer(recorded) => {
                assert_eq!(
                    *recorded, binding,
                    "allocation, generation, offset, length and format survive verbatim"
                );
                assert_ne!(recorded.allocation_id, 0, "a real allocation, never zero");
                assert_ne!(recorded.generation, 0);
                assert_eq!(recorded.offset, 512, "the in-page byte offset is kept");
                assert_eq!(recorded.format, IndexFormat::Uint32);
            }
            other => panic!("expected SetIndexBuffer, found {other:?}"),
        }
        match &commands[draw_at] {
            CommandV3::DrawIndexedInstanced(draw) => {
                assert_eq!(draw.index_count_per_instance, 12);
                assert_eq!(draw.instance_count, 3);
                assert_eq!(draw.start_index, 5, "first_index is not defaulted");
                assert_eq!(draw.base_vertex, -2, "a negative base_vertex is kept");
                assert_eq!(draw.start_instance, 7, "first_instance is not defaulted");
            }
            other => panic!("expected DrawIndexedInstanced, found {other:?}"),
        }
        assert!(
            commands
                .iter()
                .any(|command| matches!(command, CommandV3::SetVertexBuffers(_))),
            "the draw's vertex buffer set is in the same pass"
        );
        assert!(
            commands
                .iter()
                .any(|command| matches!(command, CommandV3::SetGraphicsPipeline(_))),
            "the draw has an active graphics pipeline in the same pass"
        );

        #[cfg(target_os = "macos")]
        {
            use victory_metal::macos::render::{SegmentKind, plan_encoder_segments};
            let plan = plan_encoder_segments(commands).expect("the host planner accepts the pass");
            assert!(plan.iter().any(|segment| matches!(
                &segment.kind,
                SegmentKind::Render { carried, body, .. }
                    if (carried.contains(&index_at) || body.contains(&index_at))
                        && (carried.contains(&draw_at) || body.contains(&draw_at))
            )));
        }

        // A 16-bit index buffer keeps its own width instead of inheriting the
        // 32-bit default.
        let mut producer = MetalProducer::new(64, 1).expect("producer");
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        producer
            .set_index_buffer_bound(IndexBufferBinding {
                allocation_id: 0x21_0000,
                generation: 2,
                offset: 0,
                length: 2048,
                format: IndexFormat::Uint16,
            })
            .expect("16-bit index buffer");
        producer
            .draw_indexed(6, 1, 0, 0, 0)
            .expect("indexed draw");
        let submission = flush_for_wire(&mut producer);
        assert!(
            submission.commands.iter().any(|command| matches!(
                command,
                CommandV3::SetIndexBuffer(recorded) if recorded.format == IndexFormat::Uint16
            )),
            "the R16_UINT width reaches the wire"
        );
    }

    /// A repeated `SetDescriptorHeaps` with the heaps already on the wire is
    /// recorded but emits nothing; a changed set emits once; and each
    /// submission states its heaps once instead of relying on an earlier one.
    #[test]
    fn a_repeated_descriptor_heap_bind_emits_once_per_change() {
        fn heap_commands(commands: &[CommandV3]) -> usize {
            commands
                .iter()
                .filter(|command| matches!(command, CommandV3::SetDescriptorHeaps(_)))
                .count()
        }

        let mut producer = MetalProducer::new(65, 1).expect("producer");
        let heaps = test_heaps(2);
        producer.set_descriptor_heaps(heaps).expect("first bind");
        producer.set_descriptor_heaps(heaps).expect("same heaps again");
        assert_eq!(
            heap_commands(producer.commands()),
            1,
            "one list-wide command per change, not per call"
        );
        assert_eq!(
            producer.descriptor_heaps(),
            Some(&heaps),
            "the recorded heaps are still authoritative for table enumeration"
        );

        let changed = test_heaps(3);
        producer.set_descriptor_heaps(changed).expect("a change");
        assert_eq!(heap_commands(producer.commands()), 2, "a change emits once");

        let first = flush_for_wire(&mut producer);
        assert_eq!(heap_commands(&first.commands), 2);
        // The same set again in the next submission: the submission is its own
        // command buffer, so it states its heaps instead of inheriting them.
        producer
            .set_descriptor_heaps(changed)
            .expect("same heaps, new submission");
        let second = flush_for_wire(&mut producer);
        assert_eq!(
            heap_commands(&second.commands),
            1,
            "the second submission carries its own heap command"
        );
    }

    /// After a render pass splits two dispatches, the second compute segment
    /// selects its pipeline and re-emits its root arguments: the host's compute
    /// encoder is new, so inherited state would be silently missing.
    #[cfg(target_os = "macos")]
    #[test]
    fn every_compute_segment_reselects_its_pipeline_after_a_render_pass() {
        use victory_metal::macos::render::{SegmentKind, plan_encoder_segments};

        let mut producer = MetalProducer::new(66, 1).expect("producer");
        producer
            .set_compute_pipeline(0x700)
            .expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([8, 4, 1])
            .expect("threadgroup size");
        producer
            .set_compute_root_constants(0, &[0xAA, 0xBB], 0)
            .expect("compute constants");
        producer.dispatch(2, 2, 1).expect("first dispatch");

        let (colors, depth) = targets();
        producer
            .set_render_targets(&colors, depth)
            .expect("render targets");
        producer.set_pipeline(0x900).expect("graphics pipeline");
        record_draw(&mut producer);

        producer.dispatch(1, 1, 1).expect("second dispatch");

        let submission = flush_for_wire(&mut producer);
        let commands = &submission.commands;
        let plan =
            plan_encoder_segments(commands).expect("the host planner accepts the stream");
        let compute = assert_compute_segments_are_clean(commands, &plan);
        assert_eq!(compute.len(), 2, "the render pass splits the dispatches");
        for (segment, (dispatches, pipeline_first)) in compute.iter().enumerate() {
            assert_eq!(*dispatches, 1, "segment {segment} runs one dispatch");
            assert!(
                *pipeline_first,
                "segment {segment} selects its compute pipeline before the dispatch"
            );
        }

        // Both compute segments carry the root constants the kernel reads.
        for segment in &plan {
            let SegmentKind::Compute(indexes) = &segment.kind else {
                continue;
            };
            assert!(
                indexes.iter().any(|&index| matches!(
                    &commands[index],
                    CommandV3::SetRootConstants(constants) if constants.slot == 0 && !constants.bytes.is_empty()
                )),
                "compute segment {indexes:?} re-emits its root constants"
            );
        }
    }

    /// A console program whose root layout declares `layout` and whose used
    /// list is `used`.
    fn root_view_program(
        layout: Vec<victory_shader::native::RootParam>,
        used: Vec<victory_shader::native::UsedResource>,
    ) -> victory_shader::native::NativeProgram {
        victory_shader::native::NativeProgram {
            stage: victory_shader::native::HwStage::Vs,
            wave64: false,
            vgprs: 0,
            layout,
            used,
            io: victory_shader::native::StageIo::None,
            code: Vec::new(),
        }
    }

    fn descriptor_root(slot: u8) -> victory_shader::native::RootParam {
        victory_shader::native::RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: u32::from(slot) + 2,
            user_data: slot.saturating_mul(2),
            slot,
        }
    }

    fn used_root(kind: ResourceType, slot: u8) -> victory_shader::native::UsedResource {
        victory_shader::native::UsedResource {
            kind,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: u32::from(slot) + 2,
            stride: 1,
            dwords: 2,
            user_data: slot.saturating_mul(2),
            slot,
        }
    }

    /// The reflection names which root parameter is a buffer view and whether
    /// the program reads it: a declared descriptor with no used entry is
    /// `declared-not-read`, never a guess.
    #[test]
    fn reflection_names_read_and_unread_root_views() {
        let read = declared_root_views(&[root_view_program(
            vec![descriptor_root(0)],
            vec![used_root(ResourceType::Cbv, 0)],
        )]);
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].slot, 0);
        assert_eq!(read[0].register, 2);
        assert_eq!(read[0].kind, Some(RootViewKind::ConstantBufferView));
        assert_eq!(read[0].stages, root_view_stage::VERTEX);
        assert!(read[0].read);

        let unread =
            declared_root_views(&[root_view_program(vec![descriptor_root(1)], Vec::new())]);
        assert_eq!(unread.len(), 1);
        assert_eq!(unread[0].slot, 1);
        assert!(!unread[0].read);
        // A used descriptor the layout omits is still named and read.
        let missing = declared_root_views(&[root_view_program(
            Vec::new(),
            vec![used_root(ResourceType::Srv, 3)],
        )]);
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].slot, 3);
        assert_eq!(missing[0].kind, Some(RootViewKind::ShaderResourceView));
        assert!(missing[0].read);
    }

    /// The fixed words this crate publishes are the host contract's words.
    #[test]
    fn the_root_view_state_words_are_the_host_contract_words() {
        assert_eq!(root_view_state::DECLARED_AND_READ, "declared-and-read");
        assert_eq!(root_view_state::DECLARED_NOT_READ, "declared-not-read");
        assert_eq!(root_view_state::BOUND_NOT_DECLARED, "bound-not-declared");
        assert_eq!(root_view_state::UNREADABLE, "unreadable");
        assert_eq!(RootViewKind::ConstantBufferView.word(), "cbv");
        assert_eq!(RootViewKind::ShaderResourceView.word(), "srv");
        assert_eq!(RootViewKind::UnorderedAccessView.word(), "uav");
    }

    /// A root view bound at a parameter the pipeline reads is
    /// `declared-and-read` and reports the parameter it names; the same view
    /// against a program that never reads it is `declared-not-read`; a slot the
    /// contract does not declare is `bound-not-declared`; and a list with no
    /// contract at all is `unreadable`.
    #[test]
    fn a_bound_root_view_is_classified_against_the_declared_contract() {
        let mut producer = MetalProducer::new(30, 1).expect("producer");
        let view = |slot: u16| RootBufferView {
            slot,
            allocation_id: 0x40_0000,
            generation: 1,
            offset: 0x10_0000,
            length: 64,
        };

        // No contract yet: nothing can be proven.
        producer
            .set_graphics_root_buffer_view(view(0))
            .expect("root view");
        assert_eq!(
            producer.root_views().last().map(|binding| binding.state),
            Some(root_view_state::UNREADABLE)
        );

        // The contract declares slot 0 and reads it.
        producer.declare_root_view_layout(
            RootSignatureStage::Graphics,
            &[RootViewDeclaration {
                slot: 0,
                space: 1,
                register: 2,
                kind: Some(RootViewKind::ConstantBufferView),
                stages: root_view_stage::VERTEX,
                read: true,
            }],
        );
        producer
            .set_graphics_root_buffer_view(view(0))
            .expect("root view");
        let binding = *producer.root_views().last().expect("binding");
        assert_eq!(binding.state, root_view_state::DECLARED_AND_READ);
        assert_eq!(binding.wire_slot, 0);
        assert_eq!(binding.register, Some(2));
        assert_eq!(binding.kind, Some(RootViewKind::ConstantBufferView));
        assert_eq!(binding.stages, root_view_stage::VERTEX);
        assert!(binding.json().contains("\"stages\":\"vertex\""));
        assert_eq!(binding.offset, 0x10_0000);
        assert_eq!(binding.length, 64);
        assert!(binding.json().contains("\"state\":\"declared-and-read\""));
        assert!(
            producer
                .root_view_report()
                .contains("\"root_view_state\":\"declared-and-read\"")
        );

        // The same declaration without the used entry: declared, not read.
        producer.declare_root_view_layout(
            RootSignatureStage::Graphics,
            &[RootViewDeclaration {
                slot: 0,
                space: 1,
                register: 2,
                kind: None,
                stages: root_view_stage::VERTEX,
                read: false,
            }],
        );
        producer
            .set_graphics_root_buffer_view(view(0))
            .expect("root view");
        assert_eq!(
            producer.root_views().last().map(|binding| binding.state),
            Some(root_view_state::DECLARED_NOT_READ)
        );

        // A slot the contract does not declare reaches no input.
        producer
            .set_graphics_root_buffer_view(view(4))
            .expect("root view");
        assert_eq!(
            producer.root_views().last().map(|binding| binding.state),
            Some(root_view_state::BOUND_NOT_DECLARED)
        );
        assert_eq!(producer.root_views().last().map(|b| b.register), Some(None));

        // A read view outranks the others in the list's single word.
        assert!(
            producer
                .root_view_report()
                .contains("\"root_view_state\":\"declared-and-read\"")
        );
    }

    /// A translated root view's heap slice carries the view's **length**, never
    /// its end offset.
    ///
    /// Boot #100 bound a view at in-allocation offset 5,368,512,512 with
    /// length 65,536. The heap slice the translated shader reads was encoded
    /// with `offset = 0` and `length = offset + length = 5,368,578,048`, which
    /// is past the wire's `MAX_RESOURCE_LEN`; the canonical encoder then
    /// refused the whole submission and no draw ran. This fails at that base
    /// revision at the `MetalProducer::encode` step.
    #[test]
    fn a_deep_root_view_encodes_a_length_not_an_end_offset() {
        use victory_shader::emit::{ROOT_SRV_VIEW, ROOT_VIEW_OFFSET, UserData};

        // A root view 5.37 GB into its allocation, one 64 KiB page wide: the
        // Boot #100 shape, and deliberately unaligned by two bytes so the
        // shader's residual is exercised too.
        const DEEP_OFFSET: u64 = 5_368_512_512 + 2;
        const VIEW_LENGTH: u64 = 65_536;

        let mut producer = drawable(70);
        producer
            .set_graphics_root_buffer_view(RootBufferView {
                slot: 3,
                allocation_id: 0x40_0000,
                generation: 1,
                offset: DEEP_OFFSET,
                length: VIEW_LENGTH,
            })
            .expect("root view");
        // `list.rs` records the guest address beside the resolved view; that is
        // what makes the stage's heap read resolve to this root parameter.
        producer.record_user_data_view(RootSignatureStage::Graphics, 3, DEEP_OFFSET);
        producer.bind_stage_user_data(
            RootSignatureStage::Graphics,
            Arc::from(vec![StageUserData {
                stage: UserDataStage::Vertex,
                dwords: 2,
                entries: vec![
                    UserData {
                        index: 0,
                        slot: 3,
                        root: RootType::Descriptor,
                        dword: ROOT_SRV_VIEW,
                    },
                    UserData {
                        index: 1,
                        slot: 3,
                        root: RootType::Descriptor,
                        dword: ROOT_VIEW_OFFSET,
                    },
                ],
                title_memory: false,
                tables: Vec::new(),
            }]),
        );
        producer.set_pipeline(0x9001).expect("pipeline");
        producer.draw(3, 1, 0, 0).expect("draw");

        let submission = flush_for_wire(&mut producer);

        // The translated heap slice names the view's own range: an aligned
        // offset and the view's length plus the alignment residual.
        let slice = submission
            .commands
            .iter()
            .find_map(|command| match command {
                CommandV3::SetDescriptorTable(table)
                    if table.set == victory_metal::wire_v3::TRANSLATED_HEAP_SET + 3 =>
                {
                    Some(table)
                }
                _ => None,
            })
            .expect("the root view's translated heap slice");
        let DescriptorTableEntryV3::Buffer(binding) = &slice.bindings[0] else {
            panic!("a root view slice is a buffer entry: {slice:?}");
        };
        assert_eq!(
            binding.offset,
            DEEP_OFFSET & !3,
            "the slice starts at the view's aligned offset"
        );
        assert_eq!(
            binding.length,
            VIEW_LENGTH + 2,
            "the slice length is the view's length plus the residual, not its end offset"
        );
        assert!(
            binding.length <= MAX_RESOURCE_LEN,
            "a length past the wire limit can never reach the frame: {binding:?}"
        );

        // The shader adds only the residual the alignment left.
        let constants = submission
            .commands
            .iter()
            .find_map(|command| match command {
                CommandV3::SetRootConstants(constants) => Some(constants.clone()),
                _ => None,
            })
            .expect("the translated user-data block");
        let residual = u32::from_le_bytes(constants.bytes[4..8].try_into().expect("four bytes"));
        assert_eq!(
            residual,
            u32::try_from(DEEP_OFFSET & 3).expect("a small residual"),
            "ROOT_VIEW_OFFSET carries only the residual, so the shader reads the view's first byte"
        );

        // The canonical encoder accepts the frame: the base revision refused it
        // with `ResourceTooLarge(5_368_578_048)`.
        let frame = MetalProducer::encode(&submission).expect("the wire accepts the frame");
        assert_eq!(
            decode_submission_v3(&frame).expect("the frame decodes"),
            submission
        );
    }

    /// A root view whose own length is past the wire's binding cap is refused
    /// at the bind by name (counted), not at encode.
    #[test]
    fn an_oversized_root_view_length_is_refused_by_name() {
        let named = crate::native_metal::telemetry::named_refusal_histogram()
            .get("a root view's length exceeds the wire binding limit")
            .copied()
            .unwrap_or(0);
        let mut producer = MetalProducer::new(71, 1).expect("producer");
        let error = producer
            .set_graphics_root_buffer_view(RootBufferView {
                slot: 0,
                allocation_id: 0x40_0000,
                generation: 1,
                offset: 0,
                length: MAX_RESOURCE_LEN + 1,
            })
            .expect_err("a length past the wire cap is not a binding");
        assert!(
            format!("{error}").contains("wire binding limit"),
            "the refusal names the limit: {error}"
        );
        assert!(producer.root_views().is_empty(), "a refused view binds nothing");
        let after = crate::native_metal::telemetry::named_refusal_histogram()
            .get("a root view's length exceeds the wire binding limit")
            .copied()
            .unwrap_or(0);
        assert_eq!(after, named + 1, "the refusal is counted, once");
    }

    /// A root view whose aligned heap slice does not fit one wire binding is
    /// refused at flush with a named reason, before any frame exists.
    ///
    /// A length at the cap plus an unaligned offset is the smallest shape the
    /// wire cannot express; the producer must refuse the submission locally
    /// rather than let `encode_submission_v3` reject a 4 GiB+ range.
    #[test]
    fn a_root_view_slice_past_the_wire_cap_is_refused_before_encoding() {
        use victory_shader::emit::{ROOT_SRV_VIEW, UserData};

        let mut producer = drawable(72);
        producer
            .set_graphics_root_buffer_view(RootBufferView {
                slot: 0,
                allocation_id: 0x40_0000,
                generation: 1,
                offset: 2,
                length: MAX_RESOURCE_LEN,
            })
            .expect("the view length itself is at the cap");
        producer.record_user_data_view(RootSignatureStage::Graphics, 0, 2);
        producer.bind_stage_user_data(
            RootSignatureStage::Graphics,
            Arc::from(vec![StageUserData {
                stage: UserDataStage::Vertex,
                dwords: 1,
                entries: vec![UserData {
                    index: 0,
                    slot: 0,
                    root: RootType::Descriptor,
                    dword: ROOT_SRV_VIEW,
                }],
                title_memory: false,
                tables: Vec::new(),
            }]),
        );
        producer.set_pipeline(0x9002).expect("pipeline");
        let error = producer
            .draw(3, 1, 0, 0)
            .expect_err("a slice past the wire cap is not a frame");
        assert!(
            format!("{error}").contains("exceeds one wire binding"),
            "the refusal names the wire limit: {error}"
        );
        assert!(
            producer.commands().iter().all(|command| !matches!(
                command,
                CommandV3::SetDescriptorTable(_)
            )),
            "no unrepresentable heap slice reached the command stream"
        );
    }

    /// An empty contract is an answer: the program declares no root view, so a
    /// view bound there is `bound-not-declared`, not unreadable.
    #[test]
    fn an_empty_declared_contract_still_classifies_a_bound_view() {
        let mut producer = MetalProducer::new(31, 1).expect("producer");
        producer.declare_root_view_layout(RootSignatureStage::Graphics, &[]);
        producer
            .set_graphics_root_buffer_view(RootBufferView {
                slot: 1,
                allocation_id: 0x40_0000,
                generation: 1,
                offset: 0,
                length: 16,
            })
            .expect("root view");
        assert_eq!(
            producer.root_views().last().map(|binding| binding.state),
            Some(root_view_state::BOUND_NOT_DECLARED)
        );
        // The compute domain still has no contract.
        producer.declare_root_view_layout(RootSignatureStage::Compute, &[]);
        producer
            .set_compute_root_buffer_view(RootBufferView {
                slot: 1,
                allocation_id: 0x40_0000,
                generation: 1,
                offset: 0,
                length: 16,
            })
            .expect("compute root view");
        assert_eq!(
            producer.root_views().last().map(|binding| binding.state),
            Some(root_view_state::BOUND_NOT_DECLARED)
        );
        assert_eq!(
            producer.root_views().last().map(|binding| binding.domain),
            Some(RootViewDomain::Compute)
        );
    }

    /// The report is bounded however many views a list binds.
    #[test]
    fn the_root_view_report_stays_bounded() {
        let mut producer = MetalProducer::new(32, 1).expect("producer");
        producer.declare_root_view_layout(RootSignatureStage::Graphics, &[]);
        for slot in 0..(MAX_ROOT_VIEW_OBSERVATIONS as u16 + 6) {
            producer
                .set_graphics_root_buffer_view(RootBufferView {
                    slot,
                    allocation_id: 0x40_0000,
                    generation: 1,
                    offset: 0,
                    length: 16,
                })
                .expect("root view");
        }
        assert_eq!(producer.root_views().len(), MAX_ROOT_VIEW_OBSERVATIONS);
        assert_eq!(
            producer
                .root_view_report()
                .matches("\"wire_slot\":")
                .count(),
            MAX_ROOT_VIEW_OBSERVATIONS
        );
    }

    // ------------------------------------------------- title root constants

    /// A graphics list with a render target and the fixed draw state, so a
    /// draw flushes the recorded root-constant state.
    fn drawable(list_id: u64) -> MetalProducer {
        use crate::native_metal::producer::{RenderTarget, ResourceId};
        use victory_metal::wire_v3::{LoadOp, PrimitiveTopology, StoreOp};

        let target = RenderTarget {
            view_format: 0,
            resource: ResourceId::new(0x1000, 1).expect("target identity"),
            mip_level: 0,
            slice: 0,
            load: LoadOp::Clear,
            store: StoreOp::Store,
            clear_color: [0.0; 4],
        };
        let mut producer = MetalProducer::new(list_id, 1).expect("producer");
        producer
            .set_render_targets(&[target], None)
            .expect("render target");
        producer
            .set_viewport(0.0, 0.0, 64.0, 64.0, 0.0, 1.0)
            .expect("viewport");
        producer.set_scissor_edges(0, 0, 64, 64).expect("scissor");
        producer
            .set_topology(PrimitiveTopology::TriangleList)
            .expect("topology");
        producer
    }

    /// The title's slot 1 words land at the dword the translated program reads
    /// them from, and the plan names the one translated constants parameter
    /// `(USER_DATA_SPACE, register 0)` rather than the raw title slot.
    #[test]
    fn a_declared_title_slot_writes_at_the_translated_dword_base() {
        let mut producer = drawable(61);
        // The console root table: title slot 0 fills dwords 0..4, slot 1
        // dwords 4..8. The translated stage reads one packed block.
        producer.declare_root_constant_layout(
            RootSignatureStage::Graphics,
            &[ConstantsSlot::new(0, 0, 4), ConstantsSlot::new(1, 4, 4)],
        );
        producer.set_pipeline(0x900).expect("pipeline");
        producer
            .set_graphics_root_constants(1, &[0x3f80_0000, 0xc000_0000, 0x3f00_0000, 0xbf00_0000], 0)
            .expect("slot 1 constants");
        producer.draw(3, 1, 0, 0).expect("draw");

        let command = producer
            .commands()
            .iter()
            .find_map(|command| match command {
                CommandV3::SetRootConstants(constants) => Some(constants.clone()),
                _ => None,
            })
            .expect("the declared block reaches the wire");
        let expected: Vec<u8> = [
            0u32, 0, 0, 0, // slot 0's declared dwords, never written
            0x3f80_0000,
            0xc000_0000,
            0x3f00_0000,
            0xbf00_0000,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        assert_eq!(
            command.bytes, expected,
            "slot 1's words start at user-data dword 4, not at dword 0"
        );

        let plan = producer.plan_for_submission();
        let entry = plan
            .iter()
            .find(|argument| {
                argument.kind == RootArgumentKind::Constants && argument.root_parameter == 1
            })
            .expect("slot 1 has a plan entry");
        assert_eq!(
            (entry.space, entry.register),
            (USER_DATA_SPACE as u16, 0),
            "the plan names the translated block, not the title slot as a register"
        );
        assert_eq!(entry.offset, 0, "the command carries the whole block");
        assert_eq!(entry.size, 32, "eight dwords");
    }

    /// A title slot the bound stage's declaration does not name is dropped by
    /// name: no command carries its words, no plan entry is invented, and the
    /// write census says `applied + dropped_undeclared` is exactly the number
    /// of writes.
    #[test]
    fn an_undeclared_title_slot_is_dropped_by_name() {
        let before = root_constants_census::counts();
        let mut producer = drawable(62);
        producer.declare_root_constant_layout(
            RootSignatureStage::Graphics,
            &[ConstantsSlot::new(0, 0, 4)],
        );
        producer.set_pipeline(0x901).expect("pipeline");
        // Slot 2 has no declaration at all: the call succeeds (D3D12 accepts
        // it), but no shader of the bound pipeline can read it.
        producer
            .set_graphics_root_constants(2, &[0x1111_1111, 0x2222_2222], 0)
            .expect("an undeclared write still succeeds");
        producer.draw(3, 1, 0, 0).expect("draw");

        let after = root_constants_census::counts();
        assert_eq!(
            after[root_constants_census::APPLIED] - before[root_constants_census::APPLIED],
            0,
            "no declared slot was written"
        );
        assert_eq!(
            after[root_constants_census::DROPPED_UNDECLARED]
                - before[root_constants_census::DROPPED_UNDECLARED],
            1,
            "the undeclared write is counted by name"
        );
        assert_eq!(
            (after[root_constants_census::APPLIED] + after[root_constants_census::DROPPED_UNDECLARED])
                - (before[root_constants_census::APPLIED]
                    + before[root_constants_census::DROPPED_UNDECLARED]),
            1,
            "writes == applied + dropped_undeclared"
        );

        assert!(
            !producer.graphics.constants.contains_key(&2),
            "the dropped words are not kept as a guessed slot"
        );
        let words: Vec<u8> = producer
            .commands()
            .iter()
            .filter_map(|command| match command {
                CommandV3::SetRootConstants(constants) => Some(constants.bytes.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        let needle: Vec<u8> = 0x1111_1111u32.to_le_bytes().to_vec();
        assert!(
            !words.windows(needle.len()).any(|window| window == needle),
            "the dropped words never reach the wire"
        );
        let plan = producer.plan_for_submission();
        assert!(
            !plan.iter().any(|argument| {
                argument.kind == RootArgumentKind::Constants && argument.root_parameter == 2
            }),
            "no plan entry is invented for the undeclared slot"
        );
    }

    /// The `p6` shape: the emitted stage declares a 12-dword block but the
    /// stated layout names no dword range for the written title slot. The write
    /// is still a **named** drop (it is never placed at a guessed dword), and
    /// the census says the block existed rather than conflating it with "the
    /// stage declares nothing".
    #[test]
    fn a_dropped_write_names_whether_the_emitted_stage_declared_a_block() {
        let before = root_constants_census::counts();
        let mut producer = drawable(63);
        producer.declare_root_constant_layout(
            RootSignatureStage::Graphics,
            &[ConstantsSlot::new(0, 0, 4)],
        );
        producer.declare_root_constant_block_size(RootSignatureStage::Graphics, 12);
        producer.set_pipeline(0x902).expect("pipeline");
        producer
            .set_graphics_root_constants(2, &[0x3f80_0000, 0xc000_0000], 0)
            .expect("an unmapped write still succeeds");
        producer.draw(3, 1, 0, 0).expect("draw");

        let after = root_constants_census::counts();
        assert_eq!(
            after[root_constants_census::DROPPED_UNDECLARED]
                - before[root_constants_census::DROPPED_UNDECLARED],
            1,
            "the write is still counted as an undeclared drop"
        );
        assert_eq!(
            after[root_constants_census::DROPPED_WITH_BLOCK]
                - before[root_constants_census::DROPPED_WITH_BLOCK],
            1,
            "the drop names the declared block it could not map"
        );
        assert_eq!(
            root_constants_census::writes(),
            after[root_constants_census::APPLIED]
                + after[root_constants_census::DROPPED_UNDECLARED],
            "the diagnostic subset never inflates root_constants_writes"
        );
        assert!(
            !producer.graphics.constants.contains_key(&2),
            "the unmapped words are not kept at a guessed dword"
        );
    }

    /// A stage that stated an empty layout declares no root-constant parameter:
    /// a write there is still a named drop, not a fabricated dword 0.
    #[test]
    fn an_empty_stated_layout_drops_every_constants_write_by_name() {        let before = root_constants_census::counts();
        let mut producer = MetalProducer::new(63, 1).expect("producer");
        producer.declare_root_constant_layout(RootSignatureStage::Compute, &[]);
        producer.set_compute_pipeline(0x702).expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([8, 8, 1])
            .expect("threadgroup");
        producer
            .set_compute_root_constants(1, &[1, 2, 3, 4], 0)
            .expect("the call succeeds");
        producer.dispatch(1, 1, 1).expect("dispatch");
        let after = root_constants_census::counts();
        assert_eq!(
            after[root_constants_census::DROPPED_UNDECLARED]
                - before[root_constants_census::DROPPED_UNDECLARED],
            1
        );
        assert!(
            !producer
                .commands()
                .iter()
                .any(|command| matches!(command, CommandV3::SetRootConstants(_))),
            "nothing is packed for a signature that declares no block"
        );
    }

    /// The guest's own invariant: every write the title makes is one of
    /// `applied` or `dropped_undeclared`, on both stages.
    #[test]
    fn every_constants_write_is_applied_or_dropped_undeclared() {        let before = root_constants_census::counts();
        let mut producer = MetalProducer::new(64, 1).expect("producer");
        producer.declare_root_constant_layout(
            RootSignatureStage::Graphics,
            &[ConstantsSlot::new(0, 0, 2)],
        );
        producer.declare_root_constant_layout(RootSignatureStage::Compute, &[]);
        producer.set_pipeline(0x902).expect("graphics pipeline");
        producer.set_compute_pipeline(0x703).expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([8, 8, 1])
            .expect("threadgroup");
        // Four writes: two on a declared graphics slot, one undeclared
        // graphics slot, one on a compute signature with no constants block.
        producer
            .set_graphics_root_constants(0, &[1, 2], 0)
            .expect("declared graphics slot");
        producer
            .set_graphics_root_constants(0, &[3], 1)
            .expect("declared graphics slot, partial");
        producer
            .set_graphics_root_constants(5, &[4, 5], 0)
            .expect("undeclared graphics slot");
        producer
            .set_compute_root_constants(0, &[6], 0)
            .expect("undeclared compute slot");
        let after = root_constants_census::counts();
        let applied =
            after[root_constants_census::APPLIED] - before[root_constants_census::APPLIED];
        let dropped = after[root_constants_census::DROPPED_UNDECLARED]
            - before[root_constants_census::DROPPED_UNDECLARED];
        assert_eq!(applied, 2, "two writes hit a declared slot");
        assert_eq!(dropped, 2, "two writes hit no declaration");
        assert_eq!(
            applied + dropped,
            4,
            "writes == applied + dropped_undeclared"
        );
        let counts = root_constants_census::counts();
        assert_eq!(
            root_constants_census::writes(),
            counts[root_constants_census::APPLIED]
                + counts[root_constants_census::DROPPED_UNDECLARED],
            "the published writes are the sum of the two named counters"
        );
        assert!(
            counts[root_constants_census::DROPPED_WITH_BLOCK]
                <= counts[root_constants_census::DROPPED_UNDECLARED],
            "the block diagnostic is a subset of the drops, never a third outcome"
        );
    }

    /// A declared slot that does not start at dword 0 is carried at its own
    /// dword range: the wire command holds only that slot's words, and the
    /// plan entry's `offset` is the exact dword the reference path writes.
    #[test]
    fn a_declared_slot_above_dword_zero_is_carried_at_its_exact_offset() {
        let mut producer = drawable(65);
        // User-data dwords 0..8 belong to other root parameters of the
        // console program; title slot 1 is dwords 8..10.
        producer.declare_root_constant_layout(
            RootSignatureStage::Graphics,
            &[ConstantsSlot::new(1, 8, 2)],
        );
        producer.set_pipeline(0x903).expect("pipeline");
        producer
            .set_graphics_root_constants(1, &[0x3f80_0000, 0xbf80_0000], 0)
            .expect("slot 1 constants");
        producer.draw(3, 1, 0, 0).expect("draw");

        let commands: Vec<_> = producer
            .commands()
            .iter()
            .filter_map(|command| match command {
                CommandV3::SetRootConstants(constants) => Some(constants.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(commands.len(), 1, "one command for the one written slot");
        assert_eq!(commands[0].slot, 1);
        let expected: Vec<u8> = [0x3f80_0000u32, 0xbf80_0000]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(
            commands[0].bytes, expected,
            "the command carries dwords 8..10, not zero-filled dwords 0..8"
        );

        let plan = producer.plan_for_submission();
        let entry = plan
            .iter()
            .find(|argument| {
                argument.kind == RootArgumentKind::Constants && argument.root_parameter == 1
            })
            .expect("slot 1 has a plan entry");
        assert_eq!(
            (entry.space, entry.register),
            (USER_DATA_SPACE as u16, 0),
            "the identity is the translated block"
        );
        assert_eq!(entry.offset, 8, "the exact dword the program reads");
        assert_eq!(entry.size, 8, "two dwords");
    }

    /// Cycle 39C: a table's user-data dword is the translated heap byte
    /// offset, not the title's GPU descriptor handle. The emitted shader
    /// recovers the index with `>> 5`; the host places the same slot's run at
    /// that index. A nonzero guest heap base (the live title's is not 0) is
    /// never subtracted, and the reserved prefix below the first translated
    /// slot cannot be read as root slot 0.
    #[test]
    fn a_table_user_data_dword_is_the_translated_heap_byte_offset() {
        use victory_metal::wire_v3::{MAX_DESCRIPTOR_BINDINGS_V3, translated_heap_index};

        for slot in 0u8..8 {
            let index = translated_heap_index(slot, false);
            assert_eq!(
                index,
                (u32::from(slot) + 1) * MAX_DESCRIPTOR_BINDINGS_V3 as u32,
                "the translated run for root slot {slot} starts after the reserved prefix"
            );
            let value = translated_table_handle(slot, false, false, false);
            assert_eq!(value, index * 32, "views are 32-byte descriptors");
            assert_eq!(value >> 5, index, "the shader recovers the index with >> 5");
            let sampler = translated_table_handle(slot, false, true, false);
            assert_eq!(sampler >> 4, translated_heap_index(slot, false));
        }

        // The live pipeline's root constant is 0x400. It is the host's own
        // offset for root slot 0 (index 32), not a title GPU handle:
        // 0x400 >> 5 == 32, and the host places root slot 0 at index 32.
        assert_eq!(translated_heap_index(0, false), 32);
        assert_eq!(translated_table_handle(0, false, false, false), 0x400);
        assert_eq!(translated_table_handle(0, false, false, false) >> 5, 32);

        // Re-basing it to the reserved prefix (index 0) would be a different
        // run: root slot 0 does not live there.
        let rebased = 0u32;
        assert_ne!(rebased >> 5, translated_heap_index(0, false));
        assert_eq!(
            translated_heap_index(0, true),
            2 + 2 * (1 << 16) + 32,
            "title memory reserves a larger prefix but keeps the slot ordinal"
        );
    }

    #[test]
    fn a_compute_table_publishes_its_sparse_read_beyond_the_first_wire_record() {
        use victory_metal::wire_v3::{
            TRANSLATED_HEAP_RESET, TRANSLATED_HEAP_WIDE, translated_heap_register,
            translated_wide_heap_index,
        };

        let domain = RootSignatureStage::Compute;
        let stage = UserDataStage::Compute;
        let handle = 0x2000;
        let mut producer = MetalProducer::new(1, 1).unwrap();
        producer.bind_stage_user_data(domain, Arc::from([StageUserData {
            stage,
            dwords: 1,
            entries: vec![victory_shader::emit::UserData {
                index: 0,
                slot: 0,
                dword: 0,
                root: RootType::Table,
            }],
            title_memory: false,
            tables: vec![(0, 21 * 8), (0, 36 * 8)],
        }]));
        let mask = producer.record_user_data_table(domain, 0, handle, 21);
        assert_eq!(mask, stage.mask());
        let table = DescriptorTableV3 {
            set: 0,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: 1,
                generation: 1,
                offset: 0,
                length: 4,
            })],
        };
        producer.set_compute_descriptor_table(table.clone()).unwrap();

        let requests = producer.translated_table_requests(domain);
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].index, 36);
        assert_eq!(requests[0].address, handle + 36 * 32);
        producer.record_translated_table_entry(domain, 0, 36, mask, Some(table));

        let commands = producer.staged_tables(domain).unwrap();
        assert_eq!(commands.len(), 2);
        assert_eq!(
            commands[0].base_register,
            translated_heap_register(mask, 21) | TRANSLATED_HEAP_RESET | TRANSLATED_HEAP_WIDE
        );
        assert_eq!(
            commands[1].base_register,
            translated_heap_register(mask, 36) | TRANSLATED_HEAP_WIDE
        );
        let constants = producer.staged_constants_commands(domain).unwrap().unwrap();
        assert_eq!(
            constants[0].bytes,
            (translated_wide_heap_index(0, false) * 32).to_le_bytes()
        );
    }
}
