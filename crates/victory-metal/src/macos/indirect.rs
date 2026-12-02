//! GPU-driven indirect command encoding (ADR-015).
//!
//! This module owns Metal encoding of indirect draws (`drawIndirect`,
//! `drawIndexedIndirect`) and indirect mesh/compute dispatch
//! (`drawMeshThreadgroupsWithIndirectBuffer`,
//! `dispatchThreadgroupsWithIndirectBuffer`) including the optional count
//! buffer. Argument buffers stay GPU-resident: no CPU readback.
//!
//! # Argument layout
//!
//! Metal's indirect argument structs are the ABI the GPU reads, so the wire
//! strides are Metal's, not D3D12's:
//!
//! ```text
//! MTLDrawPrimitivesIndirectArguments          16 bytes
//!   vertexCount:u32, instanceCount:u32, vertexStart:u32, baseInstance:u32
//! MTLDrawIndexedPrimitivesIndirectArguments   20 bytes
//!   indexCount, instanceCount, indexStart, baseVertex:i32, baseInstance
//! MTLDispatchThreadgroupsIndirectArguments    12 bytes
//!   threadgroupsPerGrid:u32[3]
//! ```
//!
//! The indexed record carries a fifth `baseInstance` word that D3D12's
//! `D3D12_DRAW_INDEXED_ARGUMENTS` does not have; a producer that writes only
//! the D3D12 prefix must leave the following word zero.
//!
//! # Count buffer
//!
//! D3D12 clamps the executed commands to `min(MaxCommandCount, count value)`.
//! Metal's legacy indirect draw/dispatch selectors have no count-buffer
//! operand (`drawCount:stride:` and friends are not in
//! `MTLRenderCommandEncoder.h`), and reading the count on the CPU would break
//! the no-readback rule. [`IndirectArguments::count`] is therefore resolved and
//! validated by the caller, then refused with [`MetalError::NotSupported`]
//! before any encoder call. Without a count buffer the executor issues one
//! GPU-read indirect call per argument record, which is exactly D3D12's
//! `MaxCommandCount` semantics.

use crate::macos::objc::{self, MTLSize};
use crate::macos::render::{IndexType, PrimitiveType};
use crate::transport::MetalError;
use crate::wire_v3::MAX_INDIRECT_COMMANDS_V3;

/// Bytes of one `MTLDrawPrimitivesIndirectArguments` record.
pub(crate) const DRAW_ARGUMENT_STRIDE: u64 = 16;
/// Bytes of one `MTLDrawIndexedPrimitivesIndirectArguments` record.
pub(crate) const DRAW_INDEXED_ARGUMENT_STRIDE: u64 = 20;
/// Bytes of one `MTLDispatchThreadgroupsIndirectArguments` record.
pub(crate) const DISPATCH_ARGUMENT_STRIDE: u64 = 12;

/// One GPU-resident indirect argument range.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndirectArguments {
    /// Argument `MTLBuffer` resolved from the live registry.
    pub(crate) argument_buffer: objc::Id,
    /// Byte offset of the first record; 4-byte aligned.
    pub(crate) argument_offset: usize,
    /// Records to execute; nonzero and at most `MAX_INDIRECT_COMMANDS_V3`.
    pub(crate) max_count: u32,
    /// Optional GPU count buffer; unsupported by Metal's legacy selectors.
    pub(crate) count: Option<IndirectCount>,
}

/// One GPU-resident count-buffer reference.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndirectCount {
    /// Count `MTLBuffer` resolved from the live registry.
    pub(crate) buffer: objc::Id,
    /// Byte offset of the 32-bit count; 4-byte aligned.
    pub(crate) offset: usize,
}

/// Validates one indirect range before any encoder is touched.
///
/// The caller resolves the argument and count buffers from the live registry
/// first, so an unknown handle is reported as `UnknownHandle` before this
/// function runs. A present count buffer is refused here because no Metal
/// legacy indirect selector can consume it without a CPU readback.
pub(crate) fn validate(arguments: &IndirectArguments) -> Result<(), MetalError> {
    if arguments.argument_buffer.is_null() {
        return Err(MetalError::InvalidArg("indirect argument buffer is nil"));
    }
    if !arguments.argument_offset.is_multiple_of(4) {
        return Err(MetalError::InvalidArg(
            "indirect argument offset must be 4-byte aligned",
        ));
    }
    if arguments.max_count == 0 {
        return Err(MetalError::InvalidArg(
            "indirect max command count must be nonzero",
        ));
    }
    if arguments.max_count > MAX_INDIRECT_COMMANDS_V3 {
        return Err(MetalError::InvalidArg(
            "indirect max command count exceeds the v3 limit",
        ));
    }
    if let Some(count) = arguments.count {
        if count.buffer.is_null() {
            return Err(MetalError::InvalidArg("indirect count buffer is nil"));
        }
        if !count.offset.is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "indirect count offset must be 4-byte aligned",
            ));
        }
        return Err(MetalError::NotSupported(
            "Metal's legacy indirect selectors have no count-buffer operand \
             (drawPrimitives:indirectBuffer:indirectBufferOffset:drawCount:stride: \
             does not exist in MTLRenderCommandEncoder.h); ExecuteIndirect count \
             clamping needs an MTLIndirectCommandBuffer execution-range path",
        ));
    }
    Ok(())
}

/// Encodes `max_count` non-indexed indirect draws into `enc`.
///
/// `enc` is a live `MTLRenderCommandEncoder`; the primitive topology and the
/// bound graphics pipeline/vertex buffers are already set by the caller.
pub(crate) fn encode_draw(
    enc: objc::Id,
    primitive: PrimitiveType,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    for offset in record_offsets(arguments, DRAW_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live render encoder, `argument_buffer` is a
        // registry-held buffer, and `offset` was bounds-checked by the caller
        // and advanced within `max_count * stride`.
        unsafe {
            type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, objc::Id, usize);
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(c"drawPrimitives:indirectBuffer:indirectBufferOffset:"),
                primitive_code(primitive),
                arguments.argument_buffer,
                offset,
            );
        }
    }
    Ok(())
}

/// Encodes `max_count` indexed indirect draws into `enc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_draw_indexed(
    enc: objc::Id,
    primitive: PrimitiveType,
    index_type: IndexType,
    index_buffer: objc::Id,
    index_offset: usize,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    if index_buffer.is_null() {
        return Err(MetalError::InvalidArg("indirect index buffer is nil"));
    }
    for offset in record_offsets(arguments, DRAW_INDEXED_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live render encoder, both buffers are
        // registry-held, and every offset was validated.
        unsafe {
            type Fn = unsafe extern "C" fn(
                objc::Id,
                objc::Sel,
                usize,
                usize,
                objc::Id,
                usize,
                objc::Id,
                usize,
            );
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(
                    c"drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:",
                ),
                primitive_code(primitive),
                index_type_code(index_type),
                index_buffer,
                index_offset,
                arguments.argument_buffer,
                offset,
            );
        }
    }
    Ok(())
}

/// Encodes `max_count` indirect compute dispatches into `enc`.
pub(crate) fn encode_dispatch_threadgroups(
    enc: objc::Id,
    threads_per_threadgroup: MTLSize,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "compute encoder is nil".to_string(),
        ));
    }
    if threads_per_threadgroup.width == 0
        || threads_per_threadgroup.height == 0
        || threads_per_threadgroup.depth == 0
    {
        return Err(MetalError::InvalidArg(
            "indirect dispatch threadgroup size must be nonzero",
        ));
    }
    for offset in record_offsets(arguments, DISPATCH_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live compute encoder, the buffer is registry-held
        // and `offset` names a complete 12-byte threadgroup record.
        unsafe {
            type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, MTLSize);
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(
                    c"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
                ),
                arguments.argument_buffer,
                offset,
                threads_per_threadgroup,
            );
        }
    }
    Ok(())
}

/// Encodes `max_count` indirect mesh-shader dispatches into `enc`.
pub(crate) fn encode_dispatch_mesh(
    enc: objc::Id,
    threads_per_object_threadgroup: MTLSize,
    threads_per_mesh_threadgroup: MTLSize,
    arguments: &IndirectArguments,
) -> Result<(), MetalError> {
    validate(arguments)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "render encoder is nil".to_string(),
        ));
    }
    for offset in record_offsets(arguments, DISPATCH_ARGUMENT_STRIDE)? {
        // SAFETY: `enc` is a live render encoder with the mesh pipeline set;
        // the buffer is registry-held and every offset is a full record.
        unsafe {
            type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, MTLSize, MTLSize);
            let send: Fn = std::mem::transmute(objc::msg_send_entry());
            send(
                enc,
                objc::sel(
                    c"drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
                ),
                arguments.argument_buffer,
                offset,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            );
        }
    }
    Ok(())
}

/// Bytes of one rewritten `MTLDrawIndexedPrimitivesIndirectArguments` record.
///
/// The pre-pass turns one 16-byte `MTLDrawPrimitivesIndirectArguments` into one
/// 20-byte indexed record, so this is Metal's indexed stride unchanged.
pub(crate) const RECT_LIST_ARGUMENT_STRIDE: u64 = DRAW_INDEXED_ARGUMENT_STRIDE;

/// Widest rectangle list the pre-pass rewrites in one draw.
///
/// The synthesized id buffer is universal (its ids do not depend on the guest's
/// `vertexStart`, which the rewritten record carries as `baseVertex`), so one
/// device-cached buffer serves every indirect rect list. Its capacity bounds
/// the records the pre-pass accepts; a wider record is refused by name on the
/// GPU instead of reading past the buffer.
pub(crate) const MAX_INDIRECT_RECTS: u32 = 16_384;

/// Triangle indices that buffer holds (`6` per rectangle).
pub(crate) const RECT_LIST_INDEX_CAPACITY: usize = MAX_INDIRECT_RECTS as usize * 6;

/// Bytes of the synthesized rect-list index buffer.
pub(crate) const RECT_LIST_INDEX_BYTES: usize = RECT_LIST_INDEX_CAPACITY * 4;

/// Bound on the synthesized *vertex* scratch of one Cycle-54C expansion.
///
/// The position-stream shapes copy the guest's own vertex records (three per
/// rectangle) and append the synthesized fourth `p3 = p0 + p2 - p1`. Sixteen
/// mebibytes is the same bound the direct CPU expansion uses, so a list the
/// direct path accepts cannot be refused here for its size alone.
pub(crate) const MAX_RECT_LIST_EXPAND_BYTES: usize = 16 * 1024 * 1024;

/// Rectangles one expansion pass may synthesize for a vertex stride.
///
/// The synthesized vertex buffer is `4 * rects * stride` bytes, so a wide
/// vertex record narrows the rectangle count instead of overflowing it. A
/// stride too wide to hold even one rectangle returns `0`, which the caller
/// turns into a named refusal.
pub(crate) fn rect_list_expand_capacity(stride: usize) -> usize {
    if stride == 0 {
        return 0;
    }
    (MAX_RECT_LIST_EXPAND_BYTES / (4 * stride)).min(MAX_INDIRECT_RECTS as usize)
}

/// Entry point of the ADR-210 argument rewrite kernel.
pub(crate) const RECT_LIST_REWRITE_ENTRY: &str = "c54_rectlist_rewrite";

/// MSL source of the indirect rect-list argument rewrite.
///
/// The kernel is the only reader of the guest's GPU-resident argument record:
/// it copies the instance count and base instance through unchanged, turns
/// `vertexCount` into `indexCount = 2 * vertexCount` (six indices per three
/// guest vertices), and carries `vertexStart` into `baseVertex` so the
/// synthesized ids (`4r+0..4r+3`) are never renumbered.
pub(crate) const RECT_LIST_REWRITE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// One thread rewrites one MTLDrawPrimitivesIndirectArguments record:
//   in  = { vertexCount, instanceCount, vertexStart, baseInstance }
// into one MTLDrawIndexedPrimitivesIndirectArguments record:
//   out = { indexCount, instanceCount, indexStart, baseVertex, baseInstance }
// and publishes one status word so the host can count a refusal it could not
// see on the CPU.
kernel void c54_rectlist_rewrite(
    device const uint *in_args [[buffer(0)]],
    device uint *out_args [[buffer(1)]],
    device uint *status [[buffer(2)]],
    constant uint &rect_capacity [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint vertex_count = in_args[gid * 4u + 0u];
    const uint instance_count = in_args[gid * 4u + 1u];
    const uint vertex_start = in_args[gid * 4u + 2u];
    const uint base_instance = in_args[gid * 4u + 3u];

    uint index_count = 0u;
    uint code = 0u;
    if (vertex_count < 3u || (vertex_count % 3u) != 0u) {
        code = 1u;
    } else if ((vertex_start % 3u) != 0u) {
        code = 3u;
    } else {
        const uint rects = vertex_count / 3u;
        if (rects > rect_capacity) {
            code = 2u;
        } else {
            const ulong last_id =
                (ulong)vertex_start + (ulong)rects * 4ul - 1ul;
            if (last_id > 0x7FFFFFFFul) {
                code = 4u;
            } else {
                index_count = rects * 6u;
            }
        }
    }

    device uint *out = out_args + gid * 5u;
    out[0] = index_count;
    out[1] = instance_count;
    out[2] = 0u;
    out[3] = vertex_start;
    out[4] = base_instance;
    status[gid] = code;
}
"#;

/// Named reasons the pre-pass itself can refuse one record.
///
/// The guest's argument values live only on the GPU, so these are decided by
/// the kernel and published as one status word per record. The host counts them
/// after the command buffer completes; a refused record writes
/// `indexCount = 0`, so nothing is drawn for it and nothing is dropped in
/// silence.
pub const RECT_LIST_REWRITE_REFUSALS: [&str; 4] = [
    "indirect rect-list vertex count is not a multiple of three",
    "indirect rect-list rectangle count exceeds the pre-pass index capacity",
    "indirect rect-list start vertex is not on a rectangle boundary",
    "indirect rect-list id range exceeds the signed base-vertex range",
];

/// `MTLResourceUsageRead`.
const MTL_RESOURCE_USAGE_READ: usize = 1;
/// `MTLResourceUsageWrite`.
const MTL_RESOURCE_USAGE_WRITE: usize = 2;
/// Threads per threadgroup the rewrite kernel asks for.
const REWRITE_THREADS_PER_GROUP: usize = 32;

/// The synthesized index ids one rect list feeds its vertex shader.
///
/// For rectangle `r` the ids are `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2` — the
/// same sequence the direct vertexless path encodes (ADR-065): triangles
/// `(0,1,2)` and `(1,3,2)` with the synthesized fourth corner `p3 = p1 + p2 -
/// p0`. The ids start at zero, so one buffer serves every draw: the guest's
/// `vertexStart` reaches the shader as the record's `baseVertex`.
pub(crate) fn rect_list_index_ids() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECT_LIST_INDEX_BYTES);
    for rect in 0..MAX_INDIRECT_RECTS as usize {
        let base = rect * 4;
        for offset in [0usize, 1, 2, 1, 3, 2] {
            bytes.extend_from_slice(&((base + offset) as u32).to_le_bytes());
        }
    }
    bytes
}

/// The synthesized ids of a *position-stream* rect-list expansion.
///
/// The two shapes triangulate the same parallelogram differently because their
/// fourth corner is defined differently:
///
/// * a vertexless rect list (ADR-210, [`rect_list_index_ids`]) feeds ids the
///   shader turns into corners, and its `p3 = p1 + p2 - p0` is opposite `p0`,
///   so its triangles are `(0,1,2)` and `(1,3,2)`;
/// * a position-stream expansion writes the corners `p0, p1, p2, p3` with
///   `p3 = p0 + p2 - p1` (the direct CPU expansion's own order), so its
///   triangles are `(0,1,2)` and `(0,2,3)`.
///
/// Both are six ids per rectangle starting at zero; each record's own region in
/// the expanded vertex buffer is named by the rewritten record's `baseVertex`,
/// so one buffer still serves every draw.
pub(crate) fn rect_list_position_index_ids() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECT_LIST_INDEX_BYTES);
    for rect in 0..MAX_INDIRECT_RECTS as usize {
        let base = (rect * 4) as u32;
        for offset in [0u32, 1, 2, 0, 2, 3] {
            bytes.extend_from_slice(&(base + offset).to_le_bytes());
        }
    }
    bytes
}

/// Entry points of the Cycle-54C rect-list expansion kernels.
pub(crate) const RECT_LIST_POSITION_STATUS_ENTRY: &str = "c54_rectlist_position_status";
/// Per-rectangle vertex copy of a position-stream rect list.
pub(crate) const RECT_LIST_POSITION_VERTICES_ENTRY: &str = "c54_rectlist_position_vertices";
/// Record rewrite for an indexed rect list that carries synthesized ids.
pub(crate) const RECT_LIST_INDEXED_STATUS_ENTRY: &str = "c54_rectlist_indexed_status";
/// Record status of an indexed position-stream rect list.
pub(crate) const RECT_LIST_INDEXED_POSITION_STATUS_ENTRY: &str =
    "c54_rectlist_indexed_position_status";
/// Per-rectangle vertex copy of an indexed position-stream rect list.
pub(crate) const RECT_LIST_INDEXED_POSITION_VERTICES_ENTRY: &str =
    "c54_rectlist_indexed_position_vertices";

/// The five kernels above, as one dispatchable choice.
///
/// Each kernel binds a different subset of the same buffers, so the encoding
/// helper takes the choice instead of five near-copies of the same message
/// sends. A shape that needs no vertex copy (the synthesized-id indexed list)
/// never dispatches a vertices kernel at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RectListExpandKernel {
    /// Arguments in, rewritten records + status words out.
    PositionStatus,
    /// Arguments in, expanded vertex records out.
    PositionVertices,
    /// Arguments + guest indices in, rewritten records + status words out.
    IndexedStatus,
    /// Arguments + guest indices in, rewritten records + status words out.
    IndexedPositionStatus,
    /// Arguments + guest indices + guest vertices in, expanded records out.
    IndexedPositionVertices,
}

impl RectListExpandKernel {
    /// MSL entry point of this kernel.
    pub(crate) const fn entry(self) -> &'static str {
        match self {
            Self::PositionStatus => RECT_LIST_POSITION_STATUS_ENTRY,
            Self::PositionVertices => RECT_LIST_POSITION_VERTICES_ENTRY,
            Self::IndexedStatus => RECT_LIST_INDEXED_STATUS_ENTRY,
            Self::IndexedPositionStatus => RECT_LIST_INDEXED_POSITION_STATUS_ENTRY,
            Self::IndexedPositionVertices => RECT_LIST_INDEXED_POSITION_VERTICES_ENTRY,
        }
    }

    /// Whether this kernel reads the guest's index stream.
    pub(crate) const fn reads_indices(self) -> bool {
        matches!(
            self,
            Self::IndexedStatus | Self::IndexedPositionStatus | Self::IndexedPositionVertices
        )
    }

    /// Whether this kernel copies guest vertex records.
    pub(crate) const fn copies_vertices(self) -> bool {
        matches!(self, Self::PositionVertices | Self::IndexedPositionVertices)
    }

    /// Whether this kernel rewrites the argument record and publishes status.
    pub(crate) const fn writes_records(self) -> bool {
        matches!(
            self,
            Self::PositionStatus | Self::IndexedStatus | Self::IndexedPositionStatus
        )
    }

    /// Position of this kernel in the device-cached pipeline table.
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::PositionStatus => 0,
            Self::PositionVertices => 1,
            Self::IndexedStatus => 2,
            Self::IndexedPositionStatus => 3,
            Self::IndexedPositionVertices => 4,
        }
    }
}

/// The `constant` block every expansion kernel reads.
///
/// Seven 32-bit words, `repr(C)`, uploaded with `setBytes:length:atIndex:` — the
/// same mechanism the ADR-210 rewrite kernel uses for its capacity. Lengths are
/// clipped to `u32::MAX` by the caller because a guest buffer range larger than
/// 4 GiB cannot be described by a 32-bit indirect record either.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RectListExpandConfig {
    /// Bytes of one guest vertex record.
    pub(crate) stride: u32,
    /// Byte offset of the `float2` position inside one guest vertex record.
    ///
    /// The three fetched corners are copied verbatim, but the synthesized
    /// fourth corner `p3 = p0 + p2 - p1` has to be written where the installed
    /// descriptor actually reads the position. A layout that stores the colour
    /// first (`R8G8B8A8_UNORM` at 0, `R32G32_FLOAT` at 4) reads offset 4; the
    /// historic offset 0 wrote `p3` over the colour and computed it from the
    /// colour bytes.
    pub(crate) position_offset: u32,
    /// Guest index width in bytes (2 or 4); unused by the position kernels.
    pub(crate) index_width: u32,
    /// Readable bytes of the bound vertex stream.
    pub(crate) source_length: u32,
    /// Readable bytes of the bound index stream.
    pub(crate) index_length: u32,
    /// Rectangles this dispatch may expand in total.
    pub(crate) rect_capacity: u32,
    /// Argument records this dispatch covers.
    pub(crate) records: u32,
}

/// Smallest vertex stride that can hold the `float2` position a rect list reads.
pub(crate) const MIN_RECT_LIST_POSITION_STRIDE: u32 = 8;

/// Smallest vertex stride that can hold a `float2` position at `position_offset`.
///
/// The rect-list expansion only refuses a stride that cannot hold the position
/// at the byte the installed descriptor reads it from, so a colour-first record
/// needs `4 + 8` bytes while a position-first record needs `8`.
pub(crate) fn min_rect_list_stride(position_offset: u32) -> u32 {
    position_offset.saturating_add(MIN_RECT_LIST_POSITION_STRIDE)
}

/// MSL of the Cycle-54C rect-list expansion.
///
/// The kernels are the only readers of the guest's GPU-resident argument
/// records and of the guest's own vertex/index streams. Nothing here is
/// readable by the host: the records, the copies and the fourth corner are all
/// produced on the GPU, and the host only counts the status words afterwards.
///
/// Codes are shared with [`RECT_LIST_REWRITE_REFUSALS`] (1..=4) and
/// [`RECT_LIST_EXPAND_REFUSALS`] (5..=10), so one status buffer always means the
/// same thing whatever kernel wrote it.
pub(crate) const RECT_LIST_EXPAND_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct c54_rect_config {
    uint stride;         // bytes of one guest vertex record
    uint position_offset;// byte offset of the float2 position inside a record
    uint index_width;    // 2 or 4; unused by the position kernels
    uint source_length;  // readable bytes of the bound vertex stream
    uint index_length;   // readable bytes of the bound index stream
    uint rect_capacity;  // rectangles this dispatch may expand in total
    uint records;        // argument records this dispatch covers
};

// Rectangles one 16-byte MTLDrawPrimitivesIndirectArguments record names.
static inline uint c54_primitive_rects(const device uint *args, uint record,
                                       uint capacity, thread uint &code)
{
    const uint vertex_count = args[record * 4u + 0u];
    const uint vertex_start = args[record * 4u + 2u];
    if (vertex_count < 3u || (vertex_count % 3u) != 0u) { code = 1u; return 0u; }
    if ((vertex_start % 3u) != 0u) { code = 3u; return 0u; }
    const uint rects = vertex_count / 3u;
    if (rects > capacity) { code = 2u; return 0u; }
    code = 0u;
    return rects;
}

// Rectangles one 20-byte MTLDrawIndexedPrimitivesIndirectArguments record names.
static inline uint c54_indexed_rects(const device uint *args, uint record,
                                     uint capacity, thread uint &code)
{
    const uint index_count = args[record * 5u + 0u];
    const uint index_start = args[record * 5u + 2u];
    if (index_count < 3u || (index_count % 3u) != 0u) { code = 5u; return 0u; }
    if ((index_start % 3u) != 0u) { code = 6u; return 0u; }
    const uint rects = index_count / 3u;
    if (rects > capacity) { code = 2u; return 0u; }
    code = 0u;
    return rects;
}

// One index value, decoded little-endian from a byte view so both guest widths
// share one kernel signature.
static inline uint c54_index_at(const device uchar *indices, ulong element, uint width)
{
    const device uchar *at = indices + element * (ulong)width;
    if (width == 2u) {
        return (uint)at[0] | ((uint)at[1] << 8);
    }
    return (uint)at[0] | ((uint)at[1] << 8) | ((uint)at[2] << 16) | ((uint)at[3] << 24);
}

static inline float c54_float_at(const device uchar *bytes, ulong offset)
{
    const uint bits = (uint)bytes[offset] | ((uint)bytes[offset + 1] << 8)
        | ((uint)bytes[offset + 2] << 16) | ((uint)bytes[offset + 3] << 24);
    return as_type<float>(bits);
}

static inline void c54_store_float(device uchar *bytes, ulong offset, float value)
{
    const uint bits = as_type<uint>(value);
    bytes[offset] = uchar(bits & 0xFFu);
    bytes[offset + 1] = uchar((bits >> 8) & 0xFFu);
    bytes[offset + 2] = uchar((bits >> 16) & 0xFFu);
    bytes[offset + 3] = uchar((bits >> 24) & 0xFFu);
}

// Copies the three fetched guest vertex records and writes the API's fourth
// corner `p3 = p0 + p2 - p1` into a fourth record that starts as p0's copy, so
// every non-position attribute of the synthesized corner comes from `p0`. The
// position is read and written at `position_offset`, the byte the installed
// descriptor fetches it from; a colour-first record keeps its `R32G32_FLOAT`
// position at offset 4, and reading offset 0 there would compute `p3` from the
// colour bytes.
static inline void c54_copy_rect(const device uchar *source, ulong i0, ulong i1, ulong i2,
                                 device uchar *expanded, ulong rect, uint stride,
                                 uint position_offset)
{
    const device uchar *p0 = source + i0 * (ulong)stride;
    const device uchar *p1 = source + i1 * (ulong)stride;
    const device uchar *p2 = source + i2 * (ulong)stride;
    device uchar *dest = expanded + rect * 4ul * (ulong)stride;
    for (uint i = 0u; i < stride; ++i) { dest[i] = p0[i]; }
    for (uint i = 0u; i < stride; ++i) { dest[(ulong)stride + i] = p1[i]; }
    for (uint i = 0u; i < stride; ++i) { dest[2ul * (ulong)stride + i] = p2[i]; }
    for (uint i = 0u; i < stride; ++i) { dest[3ul * (ulong)stride + i] = p0[i]; }
    if (stride >= position_offset + 8u) {
        const float2 p0v = float2(c54_float_at(p0, position_offset),
                                  c54_float_at(p0, position_offset + 4ul));
        const float2 p1v = float2(c54_float_at(p1, position_offset),
                                  c54_float_at(p1, position_offset + 4ul));
        const float2 p2v = float2(c54_float_at(p2, position_offset),
                                  c54_float_at(p2, position_offset + 4ul));
        const float2 p3v = p0v + p2v - p1v;
        device uchar *fourth = dest + 3ul * (ulong)stride;
        c54_store_float(fourth, position_offset, p3v.x);
        c54_store_float(fourth, position_offset + 4ul, p3v.y);
    }
}

// Total rectangles every record of this dispatch names, or 0 for one that the
// kernels refuse. Both the status and the vertices kernel recompute this, so
// neither depends on the other's dispatches having completed.
static inline uint c54_primitive_total(const device uint *args, constant c54_rect_config &cfg)
{
    uint total = 0u;
    for (uint record = 0u; record < cfg.records; ++record) {
        uint code = 0u;
        total += c54_primitive_rects(args, record, cfg.rect_capacity, code);
    }
    return total;
}

static inline uint c54_indexed_total(const device uint *args, constant c54_rect_config &cfg)
{
    uint total = 0u;
    for (uint record = 0u; record < cfg.records; ++record) {
        uint code = 0u;
        total += c54_indexed_rects(args, record, cfg.rect_capacity, code);
    }
    return total;
}

// Rewrites one primitive record into an indexed record over the synthesized
// corners, with the record's own region of the expanded vertex buffer as
// `baseVertex`.
kernel void c54_rectlist_position_status(
    device const uint *in_args [[buffer(0)]],
    device uint *out_args [[buffer(1)]],
    device uint *status [[buffer(2)]],
    constant c54_rect_config &cfg [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg.records) { return; }
    uint code = 0u;
    const uint rects = c54_primitive_rects(in_args, gid, cfg.rect_capacity, code);
    uint region_base = 0u;
    for (uint record = 0u; record < gid && record < cfg.records; ++record) {
        uint other = 0u;
        region_base += c54_primitive_rects(in_args, record, cfg.rect_capacity, other);
    }
    const uint total = c54_primitive_total(in_args, cfg);
    if (code == 0u && cfg.stride < cfg.position_offset + 8u) { code = 9u; }
    if (code == 0u && total > cfg.rect_capacity) { code = 2u; }
    if (code == 0u) {
        const ulong last = (ulong)in_args[gid * 4u + 2u] + 3ul * (ulong)rects;
        if (last * (ulong)cfg.stride > (ulong)cfg.source_length) { code = 7u; }
    }
    device uint *out = out_args + gid * 5u;
    out[0] = (code == 0u) ? 6u * rects : 0u;
    out[1] = in_args[gid * 4u + 1u];
    out[2] = 0u;
    out[3] = (code == 0u) ? region_base * 4u : 0u;
    out[4] = in_args[gid * 4u + 3u];
    status[gid] = code;
}

// Copies one rectangle's three guest vertices plus the synthesized fourth.
kernel void c54_rectlist_position_vertices(
    device const uint *in_args [[buffer(0)]],
    device const uchar *source [[buffer(1)]],
    device uchar *expanded [[buffer(2)]],
    constant c54_rect_config &cfg [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (cfg.stride < cfg.position_offset + 8u || gid >= cfg.rect_capacity) { return; }
    if (c54_primitive_total(in_args, cfg) > cfg.rect_capacity) { return; }
    uint region = 0u;
    for (uint record = 0u; record < cfg.records; ++record) {
        uint code = 0u;
        const uint rects = c54_primitive_rects(in_args, record, cfg.rect_capacity, code);
        if (code != 0u) { continue; }
        if (gid < region + rects) {
            const uint local = gid - region;
            const ulong first = (ulong)in_args[record * 4u + 2u] + 3ul * (ulong)local;
            if ((first + 3ul) * (ulong)cfg.stride > (ulong)cfg.source_length) { return; }
            c54_copy_rect(source, first, first + 1ul, first + 2ul, expanded, (ulong)gid,
                          cfg.stride, cfg.position_offset);
            return;
        }
        region += rects;
    }
}

// Whether one index window is the canonical synthesized sequence of `per_rect`
// ids per rectangle.
static inline bool c54_id_window_matches(const device uchar *indices, ulong index_start,
                                        ulong elements, uint per_rect, uint id_base, uint width)
{
    for (ulong i = 0ul; i < elements; ++i) {
        const uint value = c54_index_at(indices, index_start + i, width);
        const uint expect = (per_rect == 3u)
            ? id_base + (uint)(4ul * (i / 3ul) + (i % 3ul))
            : id_base + (uint)i;
        if (value != expect) { return false; }
    }
    return true;
}

// Record rewrite for an indexed rect list whose geometry is the synthesized id
// space, so the ids *are* the corners. Two guest encodings carry that window:
//
//   * three ids per rectangle (`base, base+1, base+2`), and
//   * the full four-id sequence (`base, base+1, base+2, base+3`), which is
//     already the ADR-065 id space.
//
// Both expand to six ids per rectangle, so both rewrite to the same synthesis.
// Anything else is refused by name: a window that is neither canonical sequence
// would renumber the id space.
kernel void c54_rectlist_indexed_status(
    device const uint *in_args [[buffer(0)]],
    device const uchar *indices [[buffer(1)]],
    device uint *out_args [[buffer(2)]],
    device uint *status [[buffer(3)]],
    constant c54_rect_config &cfg [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg.records) { return; }
    const uint index_count = in_args[gid * 5u + 0u];
    const uint index_start = in_args[gid * 5u + 2u];
    const int base_vertex = as_type<int>(in_args[gid * 5u + 3u]);
    const uint rects_three = (index_count % 3u == 0u) ? index_count / 3u : 0u;
    const uint rects_four = (index_count % 4u == 0u) ? index_count / 4u : 0u;
    uint code = 0u;
    uint rects = 0u;
    uint id_base = 0u;
    if (rects_three == 0u && rects_four == 0u) {
        code = 5u;
    } else if (rects_three > cfg.rect_capacity && rects_four > cfg.rect_capacity) {
        code = 2u;
    } else if (base_vertex < 0) {
        code = 4u;
    } else if ((ulong)index_start + (ulong)index_count
               > (ulong)cfg.index_length / (ulong)cfg.index_width) {
        code = 7u;
    } else if ((ulong)base_vertex + 4ul * (ulong)rects_three > 0x7FFFFFFFul) {
        code = 4u;
    } else {
        id_base = c54_index_at(indices, (ulong)index_start, cfg.index_width);
        if ((id_base % 4u) != 0u) {
            code = 10u;
        } else {
            bool matched = false;
            if (rects_three != 0u && rects_three <= cfg.rect_capacity
                && c54_id_window_matches(indices, (ulong)index_start, (ulong)index_count,
                                         3u, id_base, cfg.index_width)) {
                rects = rects_three;
                matched = true;
            }
            if (!matched && rects_four != 0u && rects_four <= cfg.rect_capacity
                && c54_id_window_matches(indices, (ulong)index_start, (ulong)index_count,
                                         4u, id_base, cfg.index_width)) {
                rects = rects_four;
                matched = true;
            }
            if (!matched) { code = 8u; }
        }
    }
    device uint *out = out_args + gid * 5u;
    out[0] = (code == 0u) ? 6u * rects : 0u;
    out[1] = in_args[gid * 5u + 1u];
    out[2] = 0u;
    out[3] = (code == 0u) ? (uint)(base_vertex + (int)id_base) : 0u;
    out[4] = in_args[gid * 5u + 4u];
    status[gid] = code;
}

// Record rewrite for an indexed rect list that fetches its corners through the
// guest's own index stream.
kernel void c54_rectlist_indexed_position_status(
    device const uint *in_args [[buffer(0)]],
    device const uchar *indices [[buffer(1)]],
    device uint *out_args [[buffer(2)]],
    device uint *status [[buffer(3)]],
    constant c54_rect_config &cfg [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= cfg.records) { return; }
    uint code = 0u;
    const uint rects = c54_indexed_rects(in_args, gid, cfg.rect_capacity, code);
    const uint index_start = in_args[gid * 5u + 2u];
    const int base_vertex = as_type<int>(in_args[gid * 5u + 3u]);
    uint region_base = 0u;
    for (uint record = 0u; record < gid && record < cfg.records; ++record) {
        uint other = 0u;
        region_base += c54_indexed_rects(in_args, record, cfg.rect_capacity, other);
    }
    const uint total = c54_indexed_total(in_args, cfg);
    if (code == 0u && cfg.stride < cfg.position_offset + 8u) { code = 9u; }
    if (code == 0u && total > cfg.rect_capacity) { code = 2u; }
    if (code == 0u) {
        const ulong elements = 3ul * (ulong)rects;
        if ((ulong)index_start + elements > (ulong)cfg.index_length / (ulong)cfg.index_width) {
            code = 7u;
        } else {
            for (ulong i = 0ul; i < elements; ++i) {
                const long value =
                    (long)c54_index_at(indices, (ulong)index_start + i, cfg.index_width)
                    + (long)base_vertex;
                if (value < 0l || (value + 1l) * (long)cfg.stride > (long)cfg.source_length) {
                    code = 7u;
                    break;
                }
            }
        }
    }
    device uint *out = out_args + gid * 5u;
    out[0] = (code == 0u) ? 6u * rects : 0u;
    out[1] = in_args[gid * 5u + 1u];
    out[2] = 0u;
    out[3] = (code == 0u) ? region_base * 4u : 0u;
    out[4] = in_args[gid * 5u + 4u];
    status[gid] = code;
}

// Copies one rectangle's three fetched vertices plus the synthesized fourth.
kernel void c54_rectlist_indexed_position_vertices(
    device const uint *in_args [[buffer(0)]],
    device const uchar *indices [[buffer(1)]],
    device const uchar *source [[buffer(2)]],
    device uchar *expanded [[buffer(3)]],
    constant c54_rect_config &cfg [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (cfg.stride < cfg.position_offset + 8u || gid >= cfg.rect_capacity) { return; }
    if (c54_indexed_total(in_args, cfg) > cfg.rect_capacity) { return; }
    uint region = 0u;
    for (uint record = 0u; record < cfg.records; ++record) {
        uint code = 0u;
        const uint rects = c54_indexed_rects(in_args, record, cfg.rect_capacity, code);
        if (code != 0u) { continue; }
        if (gid < region + rects) {
            const uint local = gid - region;
            const uint index_start = in_args[record * 5u + 2u];
            const int base_vertex = as_type<int>(in_args[record * 5u + 3u]);
            const ulong element = (ulong)index_start + 3ul * (ulong)local;
            if ((element + 3ul) > (ulong)cfg.index_length / (ulong)cfg.index_width) { return; }
            const long i0 = (long)c54_index_at(indices, element, cfg.index_width) + (long)base_vertex;
            const long i1 = (long)c54_index_at(indices, element + 1ul, cfg.index_width) + (long)base_vertex;
            const long i2 = (long)c54_index_at(indices, element + 2ul, cfg.index_width) + (long)base_vertex;
            if (i0 < 0l || i1 < 0l || i2 < 0l) { return; }
            const long last = max(max(i0, i1), i2);
            if ((last + 1l) * (long)cfg.stride > (long)cfg.source_length) { return; }
            c54_copy_rect(source, (ulong)i0, (ulong)i1, (ulong)i2, expanded, (ulong)gid,
                          cfg.stride, cfg.position_offset);
            return;
        }
        region += rects;
    }
}
"#;

/// Named reasons the Cycle-54C expansion kernels refuse one record.
///
/// Index `n` here is status code `n + 5`: codes `1..=4` stay
/// [`RECT_LIST_REWRITE_REFUSALS`], so the two tables together describe one
/// status space and no code can be read as another word.
pub const RECT_LIST_EXPAND_REFUSALS: [&str; 6] = [
    "indirect rect-list index count is not a multiple of three",
    "indirect rect-list index start is not on a triangle boundary",
    "indirect rect-list vertex is outside the bound vertex stream",
    "indirect rect-list index stream is not the synthesized rect-list id sequence",
    "indirect rect-list vertex stride is smaller than a position",
    "indirect rect-list id base is not on a rectangle boundary",
];

/// Word of any rect-list pre-pass status code, whichever kernel wrote it.
pub fn rect_list_refusal_word(code: u32) -> Option<&'static str> {
    let index = code.checked_sub(1)? as usize;
    if let Some(word) = RECT_LIST_REWRITE_REFUSALS.get(index) {
        return Some(*word);
    }
    RECT_LIST_EXPAND_REFUSALS
        .get(index - RECT_LIST_REWRITE_REFUSALS.len())
        .copied()
}

/// Process-wide counters of the GPU-driven rect-list path (ADR-210).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RectListIndirectStats {
    /// Draws whose records a pre-pass rewrote and that encoded an indexed draw.
    pub rewritten_draws: u64,
    /// Input records those pre-passes rewrote.
    pub rewritten_records: u64,
    /// Records the GPU refused, per [`RECT_LIST_REWRITE_REFUSALS`] index.
    pub refusals: [u64; 4],
    /// Draws whose records a Cycle-54C expansion rewrote and that encoded.
    pub expanded_draws: u64,
    /// Input records those expansions rewrote.
    pub expanded_records: u64,
    /// Records the expansion kernels refused, per
    /// [`RECT_LIST_EXPAND_REFUSALS`] index (status codes `5..=10`).
    pub expand_refusals: [u64; 6],
}

static REWRITTEN_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REWRITTEN_RECORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REWRITE_REFUSALS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static EXPANDED_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EXPANDED_RECORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EXPAND_REFUSALS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Reads the indirect rect-list counters without clearing them.
pub fn rect_list_indirect_stats() -> RectListIndirectStats {
    let mut refusals = [0u64; 4];
    for (slot, counter) in refusals.iter_mut().zip(REWRITE_REFUSALS.iter()) {
        *slot = counter.load(std::sync::atomic::Ordering::Relaxed);
    }
    let mut expand_refusals = [0u64; 6];
    for (slot, counter) in expand_refusals.iter_mut().zip(EXPAND_REFUSALS.iter()) {
        *slot = counter.load(std::sync::atomic::Ordering::Relaxed);
    }
    RectListIndirectStats {
        rewritten_draws: REWRITTEN_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
        rewritten_records: REWRITTEN_RECORDS.load(std::sync::atomic::Ordering::Relaxed),
        refusals,
        expanded_draws: EXPANDED_DRAWS.load(std::sync::atomic::Ordering::Relaxed),
        expanded_records: EXPANDED_RECORDS.load(std::sync::atomic::Ordering::Relaxed),
        expand_refusals,
    }
}

/// Clears the indirect rect-list counters (test/diagnostic only).
pub fn reset_rect_list_indirect_stats() {
    REWRITTEN_DRAWS.store(0, std::sync::atomic::Ordering::Relaxed);
    REWRITTEN_RECORDS.store(0, std::sync::atomic::Ordering::Relaxed);
    EXPANDED_DRAWS.store(0, std::sync::atomic::Ordering::Relaxed);
    EXPANDED_RECORDS.store(0, std::sync::atomic::Ordering::Relaxed);
    for counter in &REWRITE_REFUSALS {
        counter.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    for counter in &EXPAND_REFUSALS {
        counter.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Counts one draw whose records the pre-pass rewrote and that encoded.
pub(crate) fn note_rewrite_drawn(records: u32) {
    REWRITTEN_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    REWRITTEN_RECORDS.fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
}

/// Counts one draw whose records a Cycle-54C expansion rewrote and that encoded.
pub(crate) fn note_expand_drawn(records: u32) {
    EXPANDED_DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    EXPANDED_RECORDS.fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
}

/// Counts the status words one completed pre-pass published.
///
/// Word `0` is "rewrote this record"; every other value names a refusal under
/// [`RECT_LIST_REWRITE_REFUSALS`]. Called only after the command buffer that
/// wrote the words completed.
pub(crate) fn note_rewrite_status(words: &[u32]) -> usize {
    let mut refused = 0usize;
    for word in words {
        if *word == 0 {
            // The pre-pass rewrote this record; nothing to count.
            continue;
        }
        let index = *word as usize;
        if let Some(counter) = REWRITE_REFUSALS.get(index.saturating_sub(1)) {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            refused += 1;
        } else if let Some(counter) = EXPAND_REFUSALS.get(
            index
                .saturating_sub(1)
                .saturating_sub(RECT_LIST_REWRITE_REFUSALS.len()),
        ) {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            refused += 1;
        }
    }
    refused
}

/// One readable guest range a pre-pass kernel binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RectListBinding {
    /// Live `MTLBuffer`.
    pub(crate) buffer: objc::Id,
    /// Byte offset of the range inside it.
    pub(crate) offset: usize,
}

/// Everything one Cycle-54C expansion dispatch binds.
///
/// The kernels bind different subsets, so the caller fills only the ranges its
/// kernel names; a kernel that reads the guest's index stream declares it and
/// one that copies vertices declares the vertex stream.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RectListExpandTargets<'a> {
    /// The guest's GPU-resident argument records.
    pub(crate) input: &'a IndirectArguments,
    /// The guest's bound index stream, when the shape is indexed.
    pub(crate) indices: Option<RectListBinding>,
    /// The guest's bound vertex stream, when the shape expands positions.
    pub(crate) source: Option<RectListBinding>,
    /// Rewritten records, or the expanded vertex buffer for a vertices kernel.
    pub(crate) output: objc::Id,
    /// One status word per record; `None` for a vertices kernel.
    pub(crate) status: Option<objc::Id>,
}

/// Bulk `MTLBuffer` indices one expansion kernel declares.
///
/// Metal binds by index, so each kernel's own signature decides the slots; this
/// table is the Rust half of [`RECT_LIST_EXPAND_MSL`] and the unit tests pin it
/// to the MSL text so the two cannot drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RectListExpandSlots {
    /// The guest's argument records (`in_args`).
    pub(crate) input: usize,
    /// The guest's index stream (`indices`), when the kernel names it.
    pub(crate) indices: Option<usize>,
    /// The guest's vertex stream (`source`), when the kernel names it.
    pub(crate) source: Option<usize>,
    /// Rewritten records (`out_args`) or expanded vertices (`expanded`).
    pub(crate) output: usize,
    /// One status word per record (`status`), when the kernel names it.
    pub(crate) status: Option<usize>,
    /// The `constant` configuration block (`cfg`).
    pub(crate) config: usize,
}

impl RectListExpandKernel {
    /// The buffer indices this kernel's MSL declares.
    pub(crate) const fn slots(self) -> RectListExpandSlots {
        match self {
            Self::PositionStatus => RectListExpandSlots {
                input: 0,
                indices: None,
                source: None,
                output: 1,
                status: Some(2),
                config: 3,
            },
            Self::PositionVertices => RectListExpandSlots {
                input: 0,
                indices: None,
                source: Some(1),
                output: 2,
                status: None,
                config: 3,
            },
            Self::IndexedStatus | Self::IndexedPositionStatus => RectListExpandSlots {
                input: 0,
                indices: Some(1),
                source: None,
                output: 2,
                status: Some(3),
                config: 4,
            },
            Self::IndexedPositionVertices => RectListExpandSlots {
                input: 0,
                indices: Some(1),
                source: Some(2),
                output: 3,
                status: None,
                config: 4,
            },
        }
    }
}

/// Encodes one Cycle-54C expansion kernel dispatch.
///
/// `enc` is a live `MTLComputeCommandEncoder` on the same command buffer that
/// will open the render pass afterwards, so encoder boundaries order the
/// expansion before the draw that reads it. The guest's argument record and the
/// guest's own streams are bound as compute inputs only; nothing is mapped by
/// the host.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rect_list_expand(
    enc: objc::Id,
    pipeline: objc::Id,
    kernel: RectListExpandKernel,
    targets: RectListExpandTargets<'_>,
    config: RectListExpandConfig,
    threads: u32,
) -> Result<(), MetalError> {
    validate(targets.input)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "compute encoder is nil".to_string(),
        ));
    }
    if pipeline.is_null() {
        return Err(MetalError::InvalidArg(
            "indirect rect-list expansion is missing its pipeline",
        ));
    }
    if targets.output.is_null() {
        return Err(MetalError::InternalError(
            "indirect rect-list expansion output is nil".to_string(),
        ));
    }
    if kernel.reads_indices() && targets.indices.is_none() {
        return Err(MetalError::InvalidArg(
            "indirect rect-list expansion needs the guest's index stream",
        ));
    }
    if kernel.copies_vertices() && targets.source.is_none() {
        return Err(MetalError::InvalidArg(
            "indirect rect-list expansion needs the guest's vertex stream",
        ));
    }
    if kernel.writes_records() && targets.status.is_none() {
        return Err(MetalError::InternalError(
            "indirect rect-list expansion has no status buffer".to_string(),
        ));
    }
    if threads == 0 {
        return Err(MetalError::InvalidArg(
            "indirect rect-list expansion dispatch is empty",
        ));
    }
    let thread_count = threads as usize;
    let threads_per_group = thread_count.min(REWRITE_THREADS_PER_GROUP).max(1);
    let slots = kernel.slots();
    // A cached indirect kernel has no registry pipeline id; name its stable
    // entry identity so a fault still attributes the lowering.
    crate::macos::gpu_fault::note_encoder_shader(
        enc,
        crate::macos::gpu_fault::shader_id(kernel.entry()),
    );
    // SAFETY: `enc` is a live compute encoder; every buffer is live for the
    // encoder's lifetime, the guest ranges were validated when they were
    // resolved, and `config` is a plain `repr(C)` block Metal copies.
    unsafe {
        objc::msg_send_void_1(enc, objc::sel(c"setComputePipelineState:"), pipeline);
        objc::msg_send_set_buffer(
            enc,
            targets.input.argument_buffer,
            targets.input.argument_offset,
            slots.input,
        );
        if let (Some(slot), Some(indices)) = (slots.indices, targets.indices) {
            objc::msg_send_set_buffer(enc, indices.buffer, indices.offset, slot);
            objc::msg_send_use_resource(enc, indices.buffer, MTL_RESOURCE_USAGE_READ);
        }
        if let (Some(slot), Some(source)) = (slots.source, targets.source) {
            objc::msg_send_set_buffer(enc, source.buffer, source.offset, slot);
            objc::msg_send_use_resource(enc, source.buffer, MTL_RESOURCE_USAGE_READ);
        }
        objc::msg_send_set_buffer(enc, targets.output, 0, slots.output);
        objc::msg_send_use_resource(enc, targets.output, MTL_RESOURCE_USAGE_WRITE);
        if let (Some(slot), Some(status)) = (slots.status, targets.status) {
            objc::msg_send_set_buffer(enc, status, 0, slot);
            objc::msg_send_use_resource(enc, status, MTL_RESOURCE_USAGE_WRITE);
        }
        set_bytes(
            enc,
            std::ptr::from_ref(&config).cast::<u8>(),
            std::mem::size_of::<RectListExpandConfig>(),
            slots.config,
        );
        objc::msg_send_use_resource(enc, targets.input.argument_buffer, MTL_RESOURCE_USAGE_READ);
        objc::msg_send_dispatch_threads(
            enc,
            MTLSize {
                width: thread_count,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads_per_group,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}


/// Encodes the ADR-210 compute pre-pass for one rect-list indirect draw.
///
/// `enc` is a live `MTLComputeCommandEncoder` on the same command buffer that
/// will later open the render pass, so the rewritten records are complete
/// before the render encoder reads them. The guest's argument buffer is only
/// ever bound here, as a compute input; it is never mapped by the host.
///
/// `index_buffer` must be [`rect_list_index_ids`] uploaded once; it is bound as
/// a readable resource so the draw that consumes it cannot fault on an
/// untracked dependency.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rect_list_rewrite(
    enc: objc::Id,
    pipeline: objc::Id,
    index_buffer: objc::Id,
    input: &IndirectArguments,
    output: objc::Id,
    status: objc::Id,
) -> Result<(), MetalError> {
    validate(input)?;
    if enc.is_null() {
        return Err(MetalError::InternalError(
            "compute encoder is nil".to_string(),
        ));
    }
    if pipeline.is_null() || index_buffer.is_null() {
        return Err(MetalError::InvalidArg(
            "indirect rect-list pre-pass is missing its pipeline or index buffer",
        ));
    }
    if output.is_null() || status.is_null() {
        return Err(MetalError::InternalError(
            "indirect rect-list pre-pass output buffer is nil".to_string(),
        ));
    }
    let records = input.max_count as usize;
    let threads_per_group = records.min(REWRITE_THREADS_PER_GROUP).max(1);
    let capacity = MAX_INDIRECT_RECTS;
    // The rewrite kernel is a cached indirect pipeline with no registry id;
    // its stable entry identity is the attributable lowering.
    crate::macos::gpu_fault::note_encoder_shader(
        enc,
        crate::macos::gpu_fault::shader_id(RECT_LIST_REWRITE_ENTRY),
    );
    // SAFETY: `enc` is a live compute encoder, both host buffers are owned by
    // the caller for the encoder's lifetime, and the guest argument buffer was
    // range-validated against the registry when it was resolved.
    unsafe {
        objc::msg_send_void_1(enc, objc::sel(c"setComputePipelineState:"), pipeline);
        objc::msg_send_set_buffer(enc, input.argument_buffer, input.argument_offset, 0);
        objc::msg_send_set_buffer(enc, output, 0, 1);
        objc::msg_send_set_buffer(enc, status, 0, 2);
        set_bytes(
            enc,
            std::ptr::from_ref(&capacity).cast::<u8>(),
            std::mem::size_of::<u32>(),
            3,
        );
        objc::msg_send_use_resource(enc, input.argument_buffer, MTL_RESOURCE_USAGE_READ);
        objc::msg_send_use_resource(enc, output, MTL_RESOURCE_USAGE_WRITE);
        objc::msg_send_use_resource(enc, status, MTL_RESOURCE_USAGE_WRITE);
        objc::msg_send_use_resource(enc, index_buffer, MTL_RESOURCE_USAGE_READ);
        objc::msg_send_dispatch_threads(
            enc,
            MTLSize {
                width: records,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads_per_group,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}

/// Byte offsets of every argument record, checked for `usize` overflow.
fn record_offsets(
    arguments: &IndirectArguments,
    stride: u64,
) -> Result<std::iter::StepBy<std::ops::Range<usize>>, MetalError> {
    let stride = usize::try_from(stride)
        .map_err(|_| MetalError::InvalidArg("indirect argument stride exceeds usize"))?;
    let max_count = arguments.max_count as usize;
    let base = arguments.argument_offset;
    let end = base
        .checked_add(max_count.checked_mul(stride).ok_or(MetalError::InvalidArg(
            "indirect argument range overflows usize",
        ))?)
        .ok_or(MetalError::InvalidArg(
            "indirect argument range overflows usize",
        ))?;
    Ok((base..end).step_by(stride))
}

/// `-[MTLComputeCommandEncoder setBytes:length:atIndex:]`.
///
/// # Safety
///
/// `enc` must be a live compute encoder and `bytes` must be valid for `len`
/// bytes for the duration of the call; Metal copies the payload immediately.
unsafe fn set_bytes(enc: objc::Id, bytes: *const u8, len: usize, index: usize) {
    // SAFETY: the caller supplies the live encoder and a readable payload.
    unsafe {
        type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, *const std::ffi::c_void, usize, usize);
        let send: Fn = std::mem::transmute(objc::msg_send_entry());
        send(
            enc,
            objc::sel(c"setBytes:length:atIndex:"),
            bytes.cast(),
            len,
            index,
        );
    }
}

const fn primitive_code(primitive: PrimitiveType) -> usize {
    match primitive {
        PrimitiveType::Point => 0,
        PrimitiveType::Line => 1,
        PrimitiveType::LineStrip => 2,
        PrimitiveType::Triangle => 3,
        PrimitiveType::TriangleStrip => 4,
    }
}

const fn index_type_code(index_type: IndexType) -> usize {
    match index_type {
        IndexType::Uint16 => 0,
        IndexType::Uint32 => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(offset: usize, max_count: u32) -> IndirectArguments {
        IndirectArguments {
            // A non-null sentinel: every test below stops before a message send.
            argument_buffer: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            argument_offset: offset,
            max_count,
            count: None,
        }
    }

    #[test]
    fn macos_indirect_accepts_aligned_nonzero_ranges() {
        assert!(validate(&arguments(0, 1)).is_ok());
        assert!(validate(&arguments(64, MAX_INDIRECT_COMMANDS_V3)).is_ok());
    }

    #[test]
    fn macos_indirect_rejects_null_unaligned_zero_and_oversized_ranges() {
        let mut null = arguments(0, 1);
        null.argument_buffer = std::ptr::null_mut();
        assert!(matches!(
            validate(&null),
            Err(MetalError::InvalidArg("indirect argument buffer is nil"))
        ));

        assert!(matches!(
            validate(&arguments(2, 1)),
            Err(MetalError::InvalidArg(
                "indirect argument offset must be 4-byte aligned"
            ))
        ));
        assert!(matches!(
            validate(&arguments(0, 0)),
            Err(MetalError::InvalidArg(
                "indirect max command count must be nonzero"
            ))
        ));
        assert!(matches!(
            validate(&arguments(0, MAX_INDIRECT_COMMANDS_V3 + 1)),
            Err(MetalError::InvalidArg(
                "indirect max command count exceeds the v3 limit"
            ))
        ));
    }

    #[test]
    fn macos_indirect_refuses_a_count_buffer_without_reading_it() {
        let mut arguments = arguments(0, 1);
        arguments.count = Some(IndirectCount {
            buffer: std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
            offset: 0,
        });
        assert!(matches!(
            validate(&arguments),
            Err(MetalError::NotSupported(_))
        ));

        arguments.count = Some(IndirectCount {
            buffer: std::ptr::null_mut(),
            offset: 0,
        });
        assert!(matches!(
            validate(&arguments),
            Err(MetalError::InvalidArg("indirect count buffer is nil"))
        ));
    }

    #[test]
    fn macos_indirect_record_stride_matches_the_metal_abi() {
        assert_eq!(DRAW_ARGUMENT_STRIDE, 16);
        assert_eq!(DRAW_INDEXED_ARGUMENT_STRIDE, 20);
        assert_eq!(DISPATCH_ARGUMENT_STRIDE, 12);
        let offsets: Vec<usize> = record_offsets(&arguments(8, 3), DRAW_ARGUMENT_STRIDE)
            .expect("offsets")
            .collect();
        assert_eq!(offsets, vec![8, 24, 40]);
    }

    #[test]
    fn macos_indirect_rect_list_ids_follow_the_direct_convention() {
        let bytes = rect_list_index_ids();
        assert_eq!(bytes.len(), RECT_LIST_INDEX_BYTES);
        assert_eq!(RECT_LIST_INDEX_CAPACITY, MAX_INDIRECT_RECTS as usize * 6);
        let ids: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        assert_eq!(ids.len(), RECT_LIST_INDEX_CAPACITY);
        // Rectangle `r` is `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2`, exactly the
        // sequence the integrated direct vertexless path encodes (ADR-065).
        for rect in [0usize, 1, 2, 4095, MAX_INDIRECT_RECTS as usize - 1] {
            let at = rect * 6;
            let base = (rect * 4) as u32;
            assert_eq!(
                &ids[at..at + 6],
                &[base, base + 1, base + 2, base + 1, base + 3, base + 2],
                "rectangle {rect} id sequence"
            );
        }
        // The last triangle closes on the synthesized `p3` of the last
        // rectangle; no id is ever renumbered past `4r+3`.
        assert_eq!(
            ids[RECT_LIST_INDEX_CAPACITY - 1],
            MAX_INDIRECT_RECTS * 4 - 2
        );
        assert_eq!(*ids.iter().max().expect("ids"), MAX_INDIRECT_RECTS * 4 - 1);
    }

    #[test]
    fn macos_indirect_rect_list_refusal_words_are_distinct_and_counted() {
        let mut seen: Vec<&str> = Vec::new();
        for word in RECT_LIST_REWRITE_REFUSALS
            .iter()
            .chain(RECT_LIST_EXPAND_REFUSALS.iter())
        {
            assert!(!seen.contains(word), "duplicate refusal word {word:?}");
            seen.push(word);
        }
        reset_rect_list_indirect_stats();
        // Word 0 is "rewrote", 1..=4 name [RECT_LIST_REWRITE_REFUSALS] and
        // 5..=10 name [RECT_LIST_EXPAND_REFUSALS].
        assert_eq!(note_rewrite_status(&[0, 0, 1, 2, 3, 4]), 4);
        let stats = rect_list_indirect_stats();
        assert_eq!(stats.refusals, [1, 1, 1, 1]);
        assert_eq!(stats.expand_refusals, [0; 6]);
        assert_eq!(note_rewrite_status(&[5, 6, 7, 8, 9, 10]), 6);
        let stats = rect_list_indirect_stats();
        assert_eq!(stats.refusals, [1, 1, 1, 1]);
        assert_eq!(stats.expand_refusals, [1, 1, 1, 1, 1, 1]);
        assert_eq!(
            note_rewrite_status(&[0, 11]),
            0,
            "a word past both tables is ignored"
        );
        reset_rect_list_indirect_stats();
        assert_eq!(rect_list_indirect_stats(), RectListIndirectStats::default());
    }

    #[test]
    fn macos_indirect_expand_refusal_words_cover_every_status_code() {
        // Codes 1..=10 each name exactly one word, and no code is anonymous.
        for code in 1..=10u32 {
            let word = rect_list_refusal_word(code).expect("every code names a word");
            assert!(!word.is_empty());
        }
        assert_eq!(rect_list_refusal_word(0), None);
        assert_eq!(rect_list_refusal_word(11), None);
        assert_eq!(
            rect_list_refusal_word(1),
            Some("indirect rect-list vertex count is not a multiple of three")
        );
        assert_eq!(
            rect_list_refusal_word(5),
            Some("indirect rect-list index count is not a multiple of three")
        );
        assert_eq!(
            rect_list_refusal_word(7),
            Some("indirect rect-list vertex is outside the bound vertex stream")
        );
    }

    #[test]
    fn macos_indirect_position_rect_list_ids_close_the_quad() {
        let bytes = rect_list_position_index_ids();
        assert_eq!(bytes.len(), RECT_LIST_INDEX_BYTES);
        let ids: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        for rect in [0usize, 1, 7, MAX_INDIRECT_RECTS as usize - 1] {
            let at = rect * 6;
            let base = (rect * 4) as u32;
            // The copied corners are p0, p1, p2, p3 = p0 + p2 - p1, so the two
            // triangles are (0,1,2) and (0,2,3): exactly the direct CPU
            // expansion's own sequence.
            assert_eq!(
                &ids[at..at + 6],
                &[base, base + 1, base + 2, base, base + 2, base + 3],
                "rectangle {rect} position-stream id sequence"
            );
        }
    }

    #[test]
    fn macos_indirect_expand_config_is_seven_words_and_fits_set_bytes() {
        assert_eq!(std::mem::size_of::<RectListExpandConfig>(), 28);
        assert_eq!(MIN_RECT_LIST_POSITION_STRIDE, 8);
        assert_eq!(min_rect_list_stride(0), 8);
        assert_eq!(min_rect_list_stride(4), 12);
        assert_eq!(min_rect_list_stride(u32::MAX), u32::MAX);
        assert_eq!(
            rect_list_expand_capacity(0),
            0,
            "a zero stride cannot hold a position"
        );
        assert_eq!(
            rect_list_expand_capacity(MIN_RECT_LIST_POSITION_STRIDE as usize),
            MAX_INDIRECT_RECTS as usize
        );
        // A wide record narrows the rectangle count instead of overflowing the
        // scratch bound.
        assert_eq!(
            rect_list_expand_capacity(64 * 1024),
            MAX_RECT_LIST_EXPAND_BYTES / (4 * 64 * 1024)
        );
        assert_eq!(
            rect_list_expand_capacity(MAX_RECT_LIST_EXPAND_BYTES),
            0,
            "one rectangle would not fit"
        );
    }

    #[test]
    fn macos_indirect_expand_kernel_slots_match_the_msl_signature() {
        let source = RECT_LIST_EXPAND_MSL;
        for kernel in [
            RectListExpandKernel::PositionStatus,
            RectListExpandKernel::PositionVertices,
            RectListExpandKernel::IndexedStatus,
            RectListExpandKernel::IndexedPositionStatus,
            RectListExpandKernel::IndexedPositionVertices,
        ] {
            let entry = kernel.entry();
            let start = source
                .find(entry)
                .unwrap_or_else(|| panic!("{entry} is in the MSL"));
            let body = &source[start..];
            let end = body.find("\n}").expect("kernel body ends");
            let body = &body[..end];
            let slots = kernel.slots();
            let params: Vec<&str> = body
                .lines()
                .filter(|line| line.contains("[[buffer("))
                .collect();
            let expect: Vec<(usize, &str)> = {
                let mut expect = vec![(slots.input, "in_args")];
                if let Some(slot) = slots.indices {
                    expect.push((slot, "indices"));
                }
                if let Some(slot) = slots.source {
                    expect.push((slot, "source"));
                }
                expect.push((
                    slots.output,
                    if kernel.copies_vertices() {
                        "expanded"
                    } else {
                        "out_args"
                    },
                ));
                if let Some(slot) = slots.status {
                    expect.push((slot, "status"));
                }
                expect.push((slots.config, "cfg"));
                expect
            };
            assert_eq!(
                params.len(),
                expect.len(),
                "{entry} declares exactly the bound parameters"
            );
            for ((slot, name), line) in expect.iter().zip(params.iter()) {
                let declaration = format!("{name} [[buffer({slot})]]");
                assert!(
                    line.contains(&declaration),
                    "{entry}: {line:?} should declare {declaration}"
                );
            }
        }
    }

    #[test]
    fn macos_indirect_production_source_has_no_readback_call() {
        // The host side must never map the argument or count buffer. This is
        // the structural half of the no-readback proof; the GPU test asserts
        // the pixel half.
        let source = include_str!("indirect.rs");
        let code = source
            .split("#[cfg(test)]")
            .next()
            .expect("production half");
        assert!(!code.contains("getBytes"));
        assert!(!code.contains("didModifyRange"));
        assert!(!code.contains("contents"));
    }
}
