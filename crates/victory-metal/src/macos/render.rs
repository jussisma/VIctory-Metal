//! ARM64 Metal 3D render encoding: render passes, graphics pipelines and
//! draw submission.
//!
//! Scope of this module:
//!
//! - `MTLRenderPassDescriptor` with colour and depth/stencil attachments,
//!   load/store actions and clear values.
//! - A render command encoder that binds a graphics pipeline state, vertex
//!   and index buffers, viewport and scissor, root constants and
//!   descriptor-table ranges, then issues indexed and non-indexed draws.
//! - One command buffer per recorded list with an explicit completion and
//!   error path; no implicit CPU readback and no double execution.
//!
//! The Metal FFI lives here (or in private helpers of this module) so the
//! module can grow without editing `objc.rs`, which other modules share.
//!
//! # Ownership model
//!
//! [`RenderTarget`] owns a retained `MTLTexture`. [`RenderPass`] borrows it for
//! the duration of a recorded pass, and [`RenderEncoder`] borrows the pass and
//! pipeline. The encoder creates its `MTLCommandBuffer` lazily on the first
//! encoding call, so argument errors (zero-size attachments, zero vertex
//! counts, nil index buffers) are reported before any GPU object exists.

use std::ffi::c_void;
use std::mem;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::abi::VmBufferId;
use crate::macos::device::{DirectMetalTransport, RegisteredBuffer};
use crate::macos::objc::{self, AutoreleasePool, MTLSize, ObjcObject};
use crate::macos::registry::{FormatKind, TextureFormat};
use crate::macos::texture::VmTextureId;
use crate::macos::vertex_layout::{
    VertexAttribute, VertexBindingSelector, VertexFormat, vertex_binding_selector,
};
use crate::transport::MetalError;
use crate::wire_v3::{
    BlendState, CommandV3, DepthStencilState, IndexFormat, MAX_COLOR_ATTACHMENTS, PrimitiveTopology,
};

/// `MTLStorageModeShared`.
const MTL_STORAGE_MODE_SHARED: usize = 0;
/// `MTLStorageModePrivate`.
const MTL_STORAGE_MODE_PRIVATE: usize = 2;
/// `MTLTextureUsageShaderRead`.
const MTL_TEXTURE_USAGE_SHADER_READ: usize = 1;
/// `MTLTextureUsageRenderTarget`.
const MTL_TEXTURE_USAGE_RENDER_TARGET: usize = 4;
const MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW: usize = 0x10;
/// `MTLCommandBufferStatusCompleted`.
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
/// `MTLLoadActionLoad`.
const MTL_LOAD_ACTION_LOAD: usize = 1;
/// `MTLLoadActionClear`.
const MTL_LOAD_ACTION_CLEAR: usize = 2;
/// `MTLLoadActionDontCare`.
const MTL_LOAD_ACTION_DONT_CARE: usize = 0;
/// `MTLStoreActionStore`.
const MTL_STORE_ACTION_STORE: usize = 1;
/// `MTLStoreActionDontCare`.
const MTL_STORE_ACTION_DONT_CARE: usize = 0;
/// `MTLStoreActionMultisampleResolve`: resolves and discards the samples.
const MTL_STORE_ACTION_MULTISAMPLE_RESOLVE: usize = 2;
/// `MTLStoreActionStoreAndMultisampleResolve`: resolves and keeps the samples.
const MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE: usize = 3;
/// `MTLBarrierScopeBuffers`.
pub(crate) const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
/// `MTLBarrierScopeTextures`.
pub(crate) const MTL_BARRIER_SCOPE_TEXTURES: usize = 2;
/// Named refusal when a bind offset is past the live allocation.
///
/// `set*Buffer:offset:atIndex:` accepts the offset and only the shader's later
/// fetch faults, so the host must refuse it before Metal can read the next
/// allocation. Shared with the Cycle 82 hardware probe.
#[doc(hidden)]
pub const RENDER_BUFFER_OFFSET_EXCEEDS_LENGTH: &str =
    "render buffer offset exceeds the buffer length";
/// `MTLIndexTypeUInt16`.
const MTL_INDEX_TYPE_UINT16: usize = 0;
/// `MTLIndexTypeUInt32`.
const MTL_INDEX_TYPE_UINT32: usize = 1;
/// `MTLPrimitiveTypePoint`.
const MTL_PRIMITIVE_TYPE_POINT: usize = 0;
/// `MTLPrimitiveTypeLine`.
const MTL_PRIMITIVE_TYPE_LINE: usize = 1;
/// `MTLPrimitiveTypeLineStrip`.
const MTL_PRIMITIVE_TYPE_LINE_STRIP: usize = 2;
/// `MTLPrimitiveTypeTriangle`.
const MTL_PRIMITIVE_TYPE_TRIANGLE: usize = 3;
/// `MTLPrimitiveTypeTriangleStrip`.
const MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP: usize = 4;
/// Largest `setVertexBytes:length:atIndex:` payload accepted by Metal.
const MAX_INLINE_BYTES: usize = 4096;
/// Largest supported level-0 2D render-target edge.
const MAX_RENDER_TARGET_DIMENSION: u32 = 16_384;

/// Xbox rect lists carry three vertices per rectangle. The fourth corner is
/// synthesized as `v3 = v0 + v2 - v1` from two little-endian `f32` position
/// components. This is the *legacy* offset used when no vertex layout is known;
/// the layout's own position attribute offset wins whenever it is available,
/// because the UI's colour-first record stores `R8G8B8A8_UNORM` at 0 and
/// `R32G32_FLOAT` at 4.
pub(crate) const RECT_LIST_POSITION_OFFSET: usize = 0;
/// Bytes of one rect-list position (`float2`), the minimum usable stride.
const RECT_LIST_POSITION_BYTES: usize = 8;
/// Bound on one rect-list expansion: 2^14 rects become 2^16 vertices, which
/// keeps the synthesized index buffer at `u16` width.
const MAX_RECT_LIST_RECTS: usize = 16_384;
/// Bound on the synthesized vertex scratch of one rect-list draw (16 MiB).
const MAX_RECT_LIST_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
/// Vertex buffer indices Metal accepts, the bound on one encoder's
/// [`BoundVertexBinding`] ledger (one entry per slot, replaced on rebind).
const MAX_VERTEX_SLOTS: usize = 32;

/// Apple `MTLClearColor` (`double red, green, blue, alpha`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct MTLClearColor {
    red: f64,
    green: f64,
    blue: f64,
    alpha: f64,
}

/// Apple `MTLViewport` (`double originX, originY, width, height, znear, zfar`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
struct MTLViewport {
    origin_x: f64,
    origin_y: f64,
    width: f64,
    height: f64,
    znear: f64,
    zfar: f64,
}

/// Apple `MTLScissorRect` (`NSUInteger x, y, width, height`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MTLScissorRect {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

/// Apple `MTLOrigin` (`NSUInteger x, y, z`).
///
/// Used by the test readback blit and by the bounded `state_trace` sample that
/// copies one 4x4 corner and one 4x4 centre block out of a pass attachment.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MTLOrigin {
    x: usize,
    y: usize,
    z: usize,
}

/// Supported attachment pixel formats.
///
/// Every variant is one row of the canonical
/// [`TextureFormat`] table in [`crate::macos::registry`], so the guest
/// `DXGI_FORMAT_*` -> `MTLPixelFormat` mapping is defined in exactly one
/// place. This enum is the *attachment-facing* subset: the formats a render
/// pass may actually bind, either as colour output or as depth. A guest
/// format that is not in the subset (block-compressed, typeless, stencil-only,
/// R9G9B9E5 and so on) is still refused by name rather than approximated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// `MTLPixelFormatBGRA8Unorm`, the common swapchain/camera format.
    Bgra8Unorm,
    /// `MTLPixelFormatBGRA8Unorm_sRGB`.
    Bgra8Srgb,
    /// `MTLPixelFormatRGBA8Unorm`.
    Rgba8Unorm,
    /// `MTLPixelFormatRGBA8Unorm_sRGB`, with sRGB color conversion.
    Rgba8Srgb,
    /// `MTLPixelFormatR8Unorm`, a one-channel colour attachment.
    R8Unorm,
    /// `MTLPixelFormatR8Unorm_sRGB`, the Metal-only sRGB sibling of
    /// [`Self::R8Unorm`] (DXGI has no single-channel 8-bit sRGB row).
    R8UnormSrgb,
    /// `MTLPixelFormatR8Uint`, an eight-bit unsigned integer colour target.
    ///
    /// Cycle 66: a guest `DXGI_FORMAT_R8_UINT` resource bound as an RTV reports
    /// raw `MTLPixelFormat` **13**. The value was misread as the two-channel
    /// sRGB sibling in the handoff; Metal's own enum makes 13 `R8Uint` and 31
    /// `RG8Unorm_sRGB`, so this row is the one the live texture needs.
    R8Uint,
    /// `MTLPixelFormatR8Snorm`, an eight-bit signed-normalized target.
    R8Snorm,
    /// `MTLPixelFormatR8Sint`, an eight-bit signed integer target.
    R8Sint,
    /// `MTLPixelFormatA8Unorm`.
    A8Unorm,
    /// `MTLPixelFormatR16Float`, a 16-bit float colour target.
    R16Float,
    /// `MTLPixelFormatR16Unorm`, a 16-bit normalized colour target.
    R16Unorm,
    /// `MTLPixelFormatR16Snorm`, a 16-bit signed-normalized colour target.
    R16Snorm,
    /// `MTLPixelFormatR16Uint`, a 16-bit unsigned integer colour target.
    R16Uint,
    /// `MTLPixelFormatR16Sint`, a 16-bit signed integer colour target.
    R16Sint,
    /// `MTLPixelFormatRGBA8Snorm`, a four-channel signed-normalized target.
    Rgba8Snorm,
    /// `MTLPixelFormatRGBA8Uint`, a four-channel unsigned integer target.
    Rgba8Uint,
    /// `MTLPixelFormatRGBA8Sint`, a four-channel signed integer target.
    Rgba8Sint,
    /// `MTLPixelFormatRG8Unorm`, a two-channel 8-bit colour target.
    Rg8Unorm,
    /// `MTLPixelFormatRG8Unorm_sRGB`, the Metal-only sRGB sibling of
    /// [`Self::Rg8Unorm`] (raw value 31, not 13).
    Rg8UnormSrgb,
    /// `MTLPixelFormatRG8Snorm`, a two-channel signed-normalized target.
    Rg8Snorm,
    /// `MTLPixelFormatRG8Uint`, a two-channel unsigned integer target.
    Rg8Uint,
    /// `MTLPixelFormatRG8Sint`, a two-channel signed integer target.
    Rg8Sint,
    /// `MTLPixelFormatB5G6R5Unorm`, a packed 16-bit colour target.
    B5g6r5Unorm,
    /// `MTLPixelFormatBGR5A1Unorm`, a packed 16-bit colour target.
    Bgr5a1Unorm,
    /// `MTLPixelFormatABGR4Unorm`, the packed 4-4-4-4 colour target that
    /// carries `DXGI_FORMAT_B4G4R4A4_UNORM` channels by name (Cycle 52).
    Abgr4Unorm,
    /// `MTLPixelFormatR32Uint`, a 32-bit unsigned integer colour target.
    R32Uint,
    /// `MTLPixelFormatR32Sint`, a 32-bit signed integer colour target.
    R32Sint,
    /// `MTLPixelFormatR32Float`, a 32-bit float colour target (G-buffer).
    R32Float,
    /// `MTLPixelFormatRG16Unorm`.
    Rg16Unorm,
    /// `MTLPixelFormatRG16Snorm`.
    Rg16Snorm,
    /// `MTLPixelFormatRG16Uint`.
    Rg16Uint,
    /// `MTLPixelFormatRG16Sint`.
    Rg16Sint,
    /// `MTLPixelFormatRG16Float`, a 16-bit float G-buffer target.
    Rg16Float,
    /// `MTLPixelFormatRGB10A2Unorm`, a packed 10-10-10-2 colour target.
    Rgb10a2Unorm,
    /// `MTLPixelFormatRGB10A2Uint`, its unsigned-integer sibling.
    Rgb10a2Uint,
    /// `MTLPixelFormatRG11B10Float`, the packed HDR colour target.
    Rg11b10Float,
    /// `MTLPixelFormatRG32Uint`.
    Rg32Uint,
    /// `MTLPixelFormatRG32Sint`.
    Rg32Sint,
    /// `MTLPixelFormatRG32Float`, a 32-bit float G-buffer target.
    Rg32Float,
    /// `MTLPixelFormatRGBA16Unorm`.
    Rgba16Unorm,
    /// `MTLPixelFormatRGBA16Snorm`.
    Rgba16Snorm,
    /// `MTLPixelFormatRGBA16Uint`, a four-channel 16-bit unsigned target.
    Rgba16Uint,
    /// `MTLPixelFormatRGBA16Sint`, a four-channel 16-bit signed target.
    Rgba16Sint,
    /// `MTLPixelFormatRGBA16Float`, the common HDR colour target.
    Rgba16Float,
    /// `MTLPixelFormatRGBA32Uint`.
    Rgba32Uint,
    /// `MTLPixelFormatRGBA32Sint`.
    Rgba32Sint,
    /// `MTLPixelFormatRGBA32Float`.
    Rgba32Float,
    /// `MTLPixelFormatDepth32Float`, valid only for depth attachments.
    Depth32Float,
    /// `MTLPixelFormatDepth32Float_Stencil8`, a depth/stencil attachment.
    ///
    /// Apple's value is **260** (`MTLPixelFormatStencil8` is
    /// 253). The registry table carries it; the value is asserted in this
    /// module's tests because a wrong depth constant once made `texture_info`
    /// reject every `D32_FLOAT_S8X24_UINT` attachment (ADR-054).
    Depth32FloatStencil8,
    /// `MTLPixelFormatDepth16Unorm`, a 16-bit depth attachment (a title's
    /// `R16_TYPELESS` resource that declares the depth-stencil flag).
    Depth16Unorm,
}

impl PixelFormat {
    /// Every attachment format, for round-trip lookups and tests.
    pub const ALL: [Self; 51] = [
        Self::Bgra8Unorm,
        Self::Bgra8Srgb,
        Self::Rgba8Unorm,
        Self::Rgba8Srgb,
        Self::R8Unorm,
        Self::R8UnormSrgb,
        Self::R8Uint,
        Self::R8Snorm,
        Self::R8Sint,
        Self::A8Unorm,
        Self::R16Float,
        Self::R16Unorm,
        Self::R16Snorm,
        Self::R16Uint,
        Self::R16Sint,
        Self::Rg8Unorm,
        Self::Rg8UnormSrgb,
        Self::Rg8Snorm,
        Self::Rg8Uint,
        Self::Rg8Sint,
        Self::Rgba8Snorm,
        Self::Rgba8Uint,
        Self::Rgba8Sint,
        Self::B5g6r5Unorm,
        Self::Bgr5a1Unorm,
        Self::Abgr4Unorm,
        Self::R32Uint,
        Self::R32Sint,
        Self::R32Float,
        Self::Rg16Unorm,
        Self::Rg16Snorm,
        Self::Rg16Uint,
        Self::Rg16Sint,
        Self::Rg16Float,
        Self::Rgb10a2Unorm,
        Self::Rgb10a2Uint,
        Self::Rg11b10Float,
        Self::Rg32Uint,
        Self::Rg32Sint,
        Self::Rg32Float,
        Self::Rgba16Unorm,
        Self::Rgba16Snorm,
        Self::Rgba16Uint,
        Self::Rgba16Sint,
        Self::Rgba16Float,
        Self::Rgba32Uint,
        Self::Rgba32Sint,
        Self::Rgba32Float,
        Self::Depth32Float,
        Self::Depth32FloatStencil8,
        Self::Depth16Unorm,
    ];

    /// The canonical registry row this attachment format is created with.
    ///
    /// The mapping is total: every [`PixelFormat`] is a real renderable guest
    /// format, so the Metal value below is always the table's own, never a
    /// second hand-maintained constant.
    pub const fn texture_format(self) -> TextureFormat {
        match self {
            Self::Bgra8Unorm => TextureFormat::Bgra8Unorm,
            Self::Bgra8Srgb => TextureFormat::Bgra8Srgb,
            Self::Rgba8Unorm => TextureFormat::Rgba8Unorm,
            Self::Rgba8Srgb => TextureFormat::Rgba8Srgb,
            Self::R8Unorm => TextureFormat::R8Unorm,
            Self::R8UnormSrgb => TextureFormat::R8UnormSrgb,
            Self::R8Uint => TextureFormat::R8Uint,
            Self::R8Snorm => TextureFormat::R8Snorm,
            Self::R8Sint => TextureFormat::R8Sint,
            Self::A8Unorm => TextureFormat::A8Unorm,
            Self::R16Float => TextureFormat::R16Float,
            Self::R16Unorm => TextureFormat::R16Unorm,
            Self::R16Snorm => TextureFormat::R16Snorm,
            Self::R16Uint => TextureFormat::R16Uint,
            Self::R16Sint => TextureFormat::R16Sint,
            Self::Rg8Unorm => TextureFormat::Rg8Unorm,
            Self::Rg8UnormSrgb => TextureFormat::Rg8UnormSrgb,
            Self::Rg8Snorm => TextureFormat::Rg8Snorm,
            Self::Rg8Uint => TextureFormat::Rg8Uint,
            Self::Rg8Sint => TextureFormat::Rg8Sint,
            Self::Rgba8Snorm => TextureFormat::Rgba8Snorm,
            Self::Rgba8Uint => TextureFormat::Rgba8Uint,
            Self::Rgba8Sint => TextureFormat::Rgba8Sint,
            Self::B5g6r5Unorm => TextureFormat::B5g6r5Unorm,
            Self::Bgr5a1Unorm => TextureFormat::Bgr5a1Unorm,
            Self::Abgr4Unorm => TextureFormat::Bgra4Unorm,
            Self::R32Uint => TextureFormat::R32Uint,
            Self::R32Sint => TextureFormat::R32Sint,
            Self::R32Float => TextureFormat::R32Float,
            Self::Rg16Unorm => TextureFormat::Rg16Unorm,
            Self::Rg16Snorm => TextureFormat::Rg16Snorm,
            Self::Rg16Uint => TextureFormat::Rg16Uint,
            Self::Rg16Sint => TextureFormat::Rg16Sint,
            Self::Rg16Float => TextureFormat::Rg16Float,
            Self::Rgb10a2Unorm => TextureFormat::Rgb10a2Unorm,
            Self::Rgb10a2Uint => TextureFormat::Rgb10a2Uint,
            Self::Rg11b10Float => TextureFormat::Rg11g11b10Float,
            Self::Rg32Uint => TextureFormat::Rg32Uint,
            Self::Rg32Sint => TextureFormat::Rg32Sint,
            Self::Rg32Float => TextureFormat::Rg32Float,
            Self::Rgba16Unorm => TextureFormat::Rgba16Unorm,
            Self::Rgba16Snorm => TextureFormat::Rgba16Snorm,
            Self::Rgba16Uint => TextureFormat::Rgba16Uint,
            Self::Rgba16Sint => TextureFormat::Rgba16Sint,
            Self::Rgba16Float => TextureFormat::Rgba16Float,
            Self::Rgba32Uint => TextureFormat::Rgba32Uint,
            Self::Rgba32Sint => TextureFormat::Rgba32Sint,
            Self::Rgba32Float => TextureFormat::Rgba32Float,
            Self::Depth32Float => TextureFormat::Depth32Float,
            Self::Depth32FloatStencil8 => TextureFormat::Depth32FloatStencil8,
            Self::Depth16Unorm => TextureFormat::Depth16Unorm,
        }
    }

    /// Whether this format can back a colour attachment.
    ///
    /// Colour here is the D3D12 sense: float, unorm, snorm and integer planes
    /// all accept colour writes. Integer planes clamp and round differently
    /// from float ones, which [`Self::is_integer`] names separately.
    pub const fn is_color(self) -> bool {
        matches!(self.texture_format().kind(), FormatKind::Colour)
    }

    pub(crate) const fn is_rgba8(self) -> bool {
        matches!(
            self,
            Self::Bgra8Unorm | Self::Bgra8Srgb | Self::Rgba8Unorm | Self::Rgba8Srgb
        )
    }

    /// Whether this is an integer colour format (UINT/SINT write semantics).
    ///
    /// D3D12 clamps and rounds colour writes differently for integer planes,
    /// so callers that reason about values (rather than bytes) ask this
    /// instead of treating every colour format as a float plane.
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::R32Uint
                | Self::R8Uint
                | Self::R8Sint
                | Self::R16Uint
                | Self::R16Sint
                | Self::Rg8Uint
                | Self::Rg8Sint
                | Self::Rgba8Uint
                | Self::Rgba8Sint
                | Self::Rgba16Uint
                | Self::Rgba16Sint
                | Self::Rgb10a2Uint
                | Self::R32Sint
                | Self::Rg16Uint
                | Self::Rg16Sint
                | Self::Rg32Uint
                | Self::Rg32Sint
                | Self::Rgba32Uint
                | Self::Rgba32Sint
        )
    }

    /// Whether this format can back a depth attachment.
    pub const fn is_depth(self) -> bool {
        self.texture_format().is_depth_stencil()
    }

    /// Whether this format carries a stencil plane.
    pub const fn has_stencil(self) -> bool {
        self.texture_format().has_stencil()
    }

    /// Bytes per texel for the supported uncompressed formats.
    pub const fn bytes_per_texel(self) -> u32 {
        match self.texture_format().bytes_per_pixel() {
            Some(bytes) => bytes,
            // The registry records no uncompressed byte size for depth
            // planes; their element size is fixed by the depth format.
            None => match self {
                Self::Depth32Float => 4,
                Self::Depth32FloatStencil8 => 8,
                Self::Depth16Unorm => 2,
                _ => 0,
            },
        }
    }

    pub(crate) const fn mtl_pixel_format(self) -> usize {
        self.texture_format().mtl_pixel_format()
    }

    /// Stable lower-case name used in diagnostics and draw-trace rows.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Bgra8Unorm => "bgra8unorm",
            Self::Bgra8Srgb => "bgra8srgb",
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Rgba8Srgb => "rgba8srgb",
            Self::R8Unorm => "r8unorm",
            Self::R8UnormSrgb => "r8unorm-srgb",
            Self::R8Uint => "r8uint",
            Self::R8Snorm => "r8snorm",
            Self::R8Sint => "r8sint",
            Self::A8Unorm => "a8unorm",
            Self::R16Float => "r16float",
            Self::R16Unorm => "r16unorm",
            Self::R16Snorm => "r16snorm",
            Self::R16Uint => "r16uint",
            Self::R16Sint => "r16sint",
            Self::Rg8Unorm => "rg8unorm",
            Self::Rg8UnormSrgb => "rg8unorm-srgb",
            Self::Rg8Snorm => "rg8snorm",
            Self::Rg8Uint => "rg8uint",
            Self::Rg8Sint => "rg8sint",
            Self::Rgba8Snorm => "rgba8snorm",
            Self::Rgba8Uint => "rgba8uint",
            Self::Rgba8Sint => "rgba8sint",
            Self::B5g6r5Unorm => "b5g6r5unorm",
            Self::Bgr5a1Unorm => "bgr5a1unorm",
            Self::Abgr4Unorm => "abgr4unorm",
            Self::R32Uint => "r32uint",
            Self::R32Sint => "r32sint",
            Self::R32Float => "r32float",
            Self::Rg16Unorm => "rg16unorm",
            Self::Rg16Snorm => "rg16snorm",
            Self::Rg16Uint => "rg16uint",
            Self::Rg16Sint => "rg16sint",
            Self::Rg16Float => "rg16float",
            Self::Rgb10a2Unorm => "rgb10a2unorm",
            Self::Rgb10a2Uint => "rgb10a2uint",
            Self::Rg11b10Float => "rg11b10float",
            Self::Rg32Uint => "rg32uint",
            Self::Rg32Sint => "rg32sint",
            Self::Rg32Float => "rg32float",
            Self::Rgba16Unorm => "rgba16unorm",
            Self::Rgba16Snorm => "rgba16snorm",
            Self::Rgba16Uint => "rgba16uint",
            Self::Rgba16Sint => "rgba16sint",
            Self::Rgba16Float => "rgba16float",
            Self::Rgba32Uint => "rgba32uint",
            Self::Rgba32Sint => "rgba32sint",
            Self::Rgba32Float => "rgba32float",
            Self::Depth32Float => "depth32float",
            Self::Depth32FloatStencil8 => "depth32float-stencil8",
            Self::Depth16Unorm => "depth16unorm",
        }
    }

    /// Resolves a live texture's `MTLPixelFormat` to an attachment format.
    ///
    /// The lookup walks [`Self::ALL`] instead of a second numeric table, so a
    /// value is accepted only when this module really models it. The walk is
    /// order-sensitive on purpose: several registry rows share one Metal value
    /// (a depth plane and its typed view both report 252), and the
    /// attachment-facing variant must win over the guest row order.
    pub(crate) fn from_mtl_pixel_format(value: usize) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|format| format.mtl_pixel_format() == value)
    }
}

/// Load action for a render attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadAction {
    /// Preserve the attachment's previous contents.
    Load,
    /// Discard previous contents and apply the clear value.
    Clear,
    /// Previous contents are undefined and not read.
    DontCare,
}

impl LoadAction {
    const fn mtl_value(self) -> usize {
        match self {
            Self::Load => MTL_LOAD_ACTION_LOAD,
            Self::Clear => MTL_LOAD_ACTION_CLEAR,
            Self::DontCare => MTL_LOAD_ACTION_DONT_CARE,
        }
    }
}

/// Store action for a render attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreAction {
    /// Keep the rendered contents in the attachment.
    Store,
    /// Discard the rendered contents at the end of the pass.
    DontCare,
}

impl StoreAction {
    const fn mtl_value(self) -> usize {
        match self {
            Self::Store => MTL_STORE_ACTION_STORE,
            Self::DontCare => MTL_STORE_ACTION_DONT_CARE,
        }
    }
}

/// Primitive topology accepted by the draw entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveType {
    /// `MTLPrimitiveTypePoint`.
    Point,
    /// `MTLPrimitiveTypeLine`.
    Line,
    /// `MTLPrimitiveTypeLineStrip`.
    LineStrip,
    /// `MTLPrimitiveTypeTriangle`.
    Triangle,
    /// `MTLPrimitiveTypeTriangleStrip`.
    TriangleStrip,
}

impl PrimitiveType {
    const fn mtl_value(self) -> usize {
        match self {
            Self::Point => MTL_PRIMITIVE_TYPE_POINT,
            Self::Line => MTL_PRIMITIVE_TYPE_LINE,
            Self::LineStrip => MTL_PRIMITIVE_TYPE_LINE_STRIP,
            Self::Triangle => MTL_PRIMITIVE_TYPE_TRIANGLE,
            Self::TriangleStrip => MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP,
        }
    }
}

/// Why a rect-list draw was not expanded into triangles.
///
/// A refusal is always counted by [`rect_list_stats`] and never degrades into a
/// triangle-list draw, so a caller can tell "no rectangle was painted" apart
/// from "rectangles were forwarded incorrectly".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectListRefusal {
    /// The vertex count is below one rect or not a multiple of three.
    VertexCountNotRectMultiple,
    /// The caller supplied a zero stride.
    ZeroStride,
    /// The stride cannot hold a `float2` position at the documented offset.
    StrideTooSmall,
    /// The requested vertex range is outside the CPU-readable slice.
    VertexRangeUnreadable,
    /// The requested rectangle count exceeds [`MAX_RECT_LIST_RECTS`] or its
    /// synthesized scratch exceeds [`MAX_RECT_LIST_SCRATCH_BYTES`].
    ScratchLimit,
    /// The bound `MTLBuffer` has no CPU-visible contents (private storage).
    BufferNotCpuReadable,
    /// A vertexless rect list named a `start_vertex` that is not on a
    /// three-vertex rectangle boundary.
    StartVertexNotRectAligned,
}

impl RectListRefusal {
    /// Stable index used by the bounded refusal histogram.
    ///
    /// Appending [`Self::StartVertexNotRectAligned`] at index 6 keeps every
    /// earlier index stable.
    pub const fn index(self) -> usize {
        match self {
            Self::VertexCountNotRectMultiple => 0,
            Self::ZeroStride => 1,
            Self::StrideTooSmall => 2,
            Self::VertexRangeUnreadable => 3,
            Self::ScratchLimit => 4,
            Self::BufferNotCpuReadable => 5,
            Self::StartVertexNotRectAligned => 6,
        }
    }

    /// Stable name reported in diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::VertexCountNotRectMultiple => "vertex_count_not_rect_multiple",
            Self::ZeroStride => "zero_stride",
            Self::StrideTooSmall => "stride_too_small",
            Self::VertexRangeUnreadable => "vertex_range_unreadable",
            Self::ScratchLimit => "scratch_limit",
            Self::BufferNotCpuReadable => "buffer_not_cpu_readable",
            Self::StartVertexNotRectAligned => "start_vertex_not_rect_aligned",
        }
    }
}

/// Result of one [`RenderEncoder::draw_rect_list`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectListOutcome {
    /// The rect list was expanded and encoded as two triangles per rect.
    Drawn {
        /// Rectangles expanded.
        rects: usize,
        /// Synthesized vertices (four per rect).
        vertices: usize,
        /// Encoded triangle indices (six per rect).
        indices: usize,
        /// Bytes of synthesized vertex scratch.
        vertex_bytes: usize,
    },
    /// The draw was refused; nothing was encoded.
    Refused {
        /// Named, counted reason.
        reason: RectListRefusal,
    },
}

/// Aggregate rect-list counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RectListStats {
    /// Calls that expanded at least one rectangle.
    pub drawn_calls: u64,
    /// Rectangles expanded into two triangles.
    pub drawn_rects: u64,
    /// Synthesized vertices across those calls.
    pub expanded_vertices: u64,
    /// Encoded triangle indices across those calls.
    pub encoded_indices: u64,
    /// Vertexless rect-list calls (no bound position stream) that encoded.
    pub vertexless_drawn_calls: u64,
    /// Rectangles those vertexless calls encoded.
    pub vertexless_rects: u64,
    /// Synthesized vertex ids (four per rectangle) those calls fed the shader.
    pub vertexless_expanded_ids: u64,
    /// Triangle indices those vertexless calls encoded.
    pub vertexless_encoded_indices: u64,
    /// Refusals per [`RectListRefusal`], indexed by
    /// [`RectListRefusal::index`].
    pub refusals: [u64; 7],
}

/// Process-wide rect-list counters, bounded to counters only (no payloads).
static RECT_LIST_DRAWN_CALLS: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_DRAWN_RECTS: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_EXPANDED_VERTICES: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_ENCODED_INDICES: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_VERTEXLESS_DRAWN_CALLS: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_VERTEXLESS_RECTS: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_VERTEXLESS_EXPANDED_IDS: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_VERTEXLESS_ENCODED_INDICES: AtomicU64 = AtomicU64::new(0);
static RECT_LIST_REFUSALS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Reads the rect-list counters without clearing them.
pub fn rect_list_stats() -> RectListStats {
    let mut refusals = [0u64; 7];
    for (slot, counter) in refusals.iter_mut().zip(RECT_LIST_REFUSALS.iter()) {
        *slot = counter.load(Ordering::Relaxed);
    }
    RectListStats {
        drawn_calls: RECT_LIST_DRAWN_CALLS.load(Ordering::Relaxed),
        drawn_rects: RECT_LIST_DRAWN_RECTS.load(Ordering::Relaxed),
        expanded_vertices: RECT_LIST_EXPANDED_VERTICES.load(Ordering::Relaxed),
        encoded_indices: RECT_LIST_ENCODED_INDICES.load(Ordering::Relaxed),
        vertexless_drawn_calls: RECT_LIST_VERTEXLESS_DRAWN_CALLS.load(Ordering::Relaxed),
        vertexless_rects: RECT_LIST_VERTEXLESS_RECTS.load(Ordering::Relaxed),
        vertexless_expanded_ids: RECT_LIST_VERTEXLESS_EXPANDED_IDS.load(Ordering::Relaxed),
        vertexless_encoded_indices: RECT_LIST_VERTEXLESS_ENCODED_INDICES.load(Ordering::Relaxed),
        refusals,
    }
}

/// Clears the rect-list counters (test/diagnostic only).
pub fn reset_rect_list_stats() {
    RECT_LIST_DRAWN_CALLS.store(0, Ordering::Relaxed);
    RECT_LIST_DRAWN_RECTS.store(0, Ordering::Relaxed);
    RECT_LIST_EXPANDED_VERTICES.store(0, Ordering::Relaxed);
    RECT_LIST_ENCODED_INDICES.store(0, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_DRAWN_CALLS.store(0, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_RECTS.store(0, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_EXPANDED_IDS.store(0, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_ENCODED_INDICES.store(0, Ordering::Relaxed);
    for counter in &RECT_LIST_REFUSALS {
        counter.store(0, Ordering::Relaxed);
    }
}

fn note_rect_list_drawn(rects: usize) {
    RECT_LIST_DRAWN_CALLS.fetch_add(1, Ordering::Relaxed);
    RECT_LIST_DRAWN_RECTS.fetch_add(rects as u64, Ordering::Relaxed);
    RECT_LIST_EXPANDED_VERTICES.fetch_add((rects * 4) as u64, Ordering::Relaxed);
    RECT_LIST_ENCODED_INDICES.fetch_add((rects * 6) as u64, Ordering::Relaxed);
}

fn note_rect_list_vertexless_drawn(rects: usize) {
    RECT_LIST_VERTEXLESS_DRAWN_CALLS.fetch_add(1, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_RECTS.fetch_add(rects as u64, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_EXPANDED_IDS.fetch_add((rects * 4) as u64, Ordering::Relaxed);
    RECT_LIST_VERTEXLESS_ENCODED_INDICES.fetch_add((rects * 6) as u64, Ordering::Relaxed);
}

pub(crate) fn note_rect_list_refusal(reason: RectListRefusal) {
    RECT_LIST_REFUSALS[reason.index()].fetch_add(1, Ordering::Relaxed);
}

/// One encoded chunk of a vertexless rect-list index sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RectListVertexlessChunk {
    /// Index element width this chunk encodes.
    pub(crate) index_type: IndexType,
    /// Little-endian index values, exactly [`Self::index_count`] of them.
    pub(crate) bytes: Vec<u8>,
    /// Triangle indices in this chunk (`6` per rectangle).
    pub(crate) index_count: usize,
    /// Rectangles this chunk covers.
    pub(crate) rects: usize,
    /// Index of the first rectangle this chunk covers.
    pub(crate) first_rect: usize,
}

/// Plans the index sequence a vertexless rect list feeds its vertex shader.
///
/// The guest submits three vertices per rectangle and no position stream; the
/// shader derives its position from `[[vertex_id]]`, so the host synthesizes
/// the fourth id. For rectangle `r` the ids are `4r+0, 4r+1, 4r+2, 4r+3`
/// (where `p3 = p1 + p2 - p0`) and the two triangles are `(0,1,2)` and
/// `(1,3,2)`, i.e. six ids per rectangle:
///
/// ```text
/// 4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2
/// ```
///
/// Metal's `[[vertex_id]]` for `drawIndexedPrimitives` is the fetched index
/// value, so this buffer gives the shader exactly the ids the guest's own rect
/// list would. `start_vertex` offsets every id (and the first rectangle runs
/// `start_vertex/3`); a `start_vertex` that is not a rectangle boundary is a
/// named refusal. A very large list is split into chunks that respect
/// [`MAX_RECT_LIST_RECTS`] and [`MAX_RECT_LIST_SCRATCH_BYTES`] instead of being
/// refused.
pub(crate) fn plan_rect_list_vertexless(
    vertex_start: usize,
    vertex_count: usize,
) -> Result<Vec<RectListVertexlessChunk>, RectListRefusal> {
    if !vertex_start.is_multiple_of(3) {
        return Err(RectListRefusal::StartVertexNotRectAligned);
    }
    if vertex_count < 3 || !vertex_count.is_multiple_of(3) {
        return Err(RectListRefusal::VertexCountNotRectMultiple);
    }
    let rects = vertex_count / 3;
    let Some(last_id) = rects
        .checked_mul(4)
        .and_then(|ids| vertex_start.checked_add(ids))
        .and_then(|end| end.checked_sub(1))
    else {
        return Err(RectListRefusal::VertexRangeUnreadable);
    };
    // The id space is never renumbered: a u16 buffer is used only when every
    // id (including `start_vertex`) fits it.
    let index_type = if last_id > usize::from(u16::MAX) {
        IndexType::Uint32
    } else {
        IndexType::Uint16
    };
    let width = index_type.stride();
    let max_rects_by_bytes = MAX_RECT_LIST_SCRATCH_BYTES
        .checked_div(6 * width)
        .unwrap_or(0)
        .max(1);
    let per_chunk = MAX_RECT_LIST_RECTS.min(max_rects_by_bytes).max(1);

    let mut chunks = Vec::new();
    let mut first_rect = 0;
    while first_rect < rects {
        let chunk_rects = (rects - first_rect).min(per_chunk);
        let index_count = chunk_rects * 6;
        let mut bytes = Vec::with_capacity(index_count * width);
        for rect in 0..chunk_rects {
            let base = first_rect
                .checked_add(rect)
                .and_then(|index| index.checked_mul(4))
                .and_then(|offset| vertex_start.checked_add(offset))
                .ok_or(RectListRefusal::VertexRangeUnreadable)?;
            for offset in [0usize, 1, 2, 1, 3, 2] {
                let Some(id) = base.checked_add(offset) else {
                    return Err(RectListRefusal::VertexRangeUnreadable);
                };
                match index_type {
                    IndexType::Uint16 => {
                        let Ok(id) = u16::try_from(id) else {
                            return Err(RectListRefusal::VertexRangeUnreadable);
                        };
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                    IndexType::Uint32 => {
                        let Ok(id) = u32::try_from(id) else {
                            return Err(RectListRefusal::VertexRangeUnreadable);
                        };
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                }
            }
        }
        chunks.push(RectListVertexlessChunk {
            index_type,
            bytes,
            index_count,
            rects: chunk_rects,
            first_rect,
        });
        first_rect += chunk_rects;
    }
    Ok(chunks)
}

/// Bytes the two position components of one rect-list vertex occupy.
///
/// The legacy (no layout) form is `float2`, 8 bytes. A declared position can be
/// `half2`, `short2`, `short_norm2`, and so on; the expansion must read and
/// write exactly the width the descriptor fetches.
fn rect_list_position_bytes(format: Option<VertexFormat>) -> usize {
    format.map_or(RECT_LIST_POSITION_BYTES, |format| {
        2 * usize::from(format.component_size())
    })
}

/// One format group from a `VertexFormat` code: 0 float, 1 half, 2 uint8,
/// 3 sint8, 4 unorm8, 5 snorm8, 6 uint16, 7 sint16, 8 unorm16, 9 snorm16,
/// 10 uint32, 11 sint32.
fn position_group(format: VertexFormat) -> usize {
    usize::from((format.code() - 1) / 4)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x03ff);
    match exponent {
        0 if fraction == 0.0 => sign * 0.0,
        0 => sign * fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let unbiased = ((bits >> 23) & 0xff) as i32 - 127;
    let exponent = unbiased + 15;
    let fraction = (bits >> 13) & 0x03ff;
    if value.is_nan() {
        return (sign << 15) | 0x7e00;
    }
    if exponent >= 0x1f {
        return (sign << 15) | 0x7c00;
    }
    if exponent <= 0 {
        // Subnormal or zero: shift the mantissa into the 10-bit field.
        if exponent < -10 {
            return sign << 15;
        }
        let mantissa = (bits & 0x7f_ffff) | 0x80_0000;
        let shift = 14 - exponent;
        return (sign << 15) | ((mantissa >> shift) as u16 & 0x03ff);
    }
    (sign << 15) | ((exponent as u16) << 10) | (fraction as u16)
}

fn decode_position_component(format: VertexFormat, bytes: &[u8]) -> f32 {
    match position_group(format) {
        0 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        1 => f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]])),
        2 => f32::from(bytes[0]),
        3 => f32::from(i8::from_le_bytes([bytes[0]])),
        4 => f32::from(bytes[0]) / 255.0,
        5 => (f32::from(i8::from_le_bytes([bytes[0]])) / 127.0).clamp(-1.0, 1.0),
        6 => f32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        7 => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])),
        8 => f32::from(u16::from_le_bytes([bytes[0], bytes[1]])) / 65535.0,
        9 => (f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32767.0).clamp(-1.0, 1.0),
        10 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        _ => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
    }
}

fn encode_position_component(format: VertexFormat, value: f32) -> Vec<u8> {
    match position_group(format) {
        0 => value.to_le_bytes().to_vec(),
        1 => f32_to_f16_bits(value).to_le_bytes().to_vec(),
        2 => vec![value.clamp(0.0, 255.0).round() as u8],
        3 => vec![(value.clamp(-128.0, 127.0).round() as i8).to_le_bytes()[0]],
        4 => vec![(value.clamp(0.0, 1.0) * 255.0).round() as u8],
        5 => vec![(value.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8],
        6 => (value.clamp(0.0, 65535.0).round() as u16)
            .to_le_bytes()
            .to_vec(),
        7 => (value.clamp(-32768.0, 32767.0).round() as i16)
            .to_le_bytes()
            .to_vec(),
        8 => ((value.clamp(0.0, 1.0) * 65535.0).round() as u16)
            .to_le_bytes()
            .to_vec(),
        9 => ((value.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .to_le_bytes()
            .to_vec(),
        10 => (value.clamp(0.0, u32::MAX as f32) as u32)
            .to_le_bytes()
            .to_vec(),
        _ => (value.clamp(i32::MIN as f32, i32::MAX as f32) as i32)
            .to_le_bytes()
            .to_vec(),
    }
}

/// Reads the two position components of one rect-list vertex in the declared
/// format. `None` without a layout keeps the legacy `float2` read.
fn read_rect_list_position(
    vertex: &[u8],
    position_offset: usize,
    format: Option<VertexFormat>,
) -> Option<[f32; 2]> {
    let width = format.map_or(4, |format| usize::from(format.component_size()));
    let at = position_offset;
    if at.checked_add(2 * width)? > vertex.len() {
        return None;
    }
    let format = format.unwrap_or_else(|| VertexFormat::with_components(VertexFormat::FLOAT, 2)
        .expect("float2 is a valid format"));
    let x = decode_position_component(format, &vertex[at..at + width]);
    let y = decode_position_component(format, &vertex[at + width..at + 2 * width]);
    Some([x, y])
}

/// Writes two position components back in the declared format.
fn write_rect_list_position(
    vertex: &mut [u8],
    position_offset: usize,
    format: Option<VertexFormat>,
    position: [f32; 2],
) -> bool {
    let format = format.unwrap_or_else(|| {
        VertexFormat::with_components(VertexFormat::FLOAT, 2).expect("float2 is a valid format")
    });
    let width = usize::from(format.component_size());
    let Some(end) = position_offset.checked_add(2 * width) else {
        return false;
    };
    if end > vertex.len() {
        return false;
    }
    let x = encode_position_component(format, position[0]);
    let y = encode_position_component(format, position[1]);
    vertex[position_offset..position_offset + width].copy_from_slice(&x);
    vertex[position_offset + width..end].copy_from_slice(&y);
    true
}

/// Index width for indexed draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexType {
    /// `MTLIndexTypeUInt16`.
    Uint16,
    /// `MTLIndexTypeUInt32`.
    Uint32,
}

impl IndexType {
    pub(crate) const fn mtl_value(self) -> usize {
        match self {
            Self::Uint16 => MTL_INDEX_TYPE_UINT16,
            Self::Uint32 => MTL_INDEX_TYPE_UINT32,
        }
    }

    /// Bytes per index element: the stride used by every index-offset and
    /// index-range calculation.
    pub const fn stride(self) -> usize {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }

    /// The Metal index width for one wire `IndexFormat`.
    pub const fn from_format(format: IndexFormat) -> Self {
        match format {
            IndexFormat::Uint16 => Self::Uint16,
            IndexFormat::Uint32 => Self::Uint32,
        }
    }

    const fn alignment(self) -> usize {
        self.stride()
    }
}

/// Why an indexed draw encoded nothing.
///
/// A refusal is counted by [`indexed_draw_stats`] under its own stable name and
/// returns `Ok` from [`RenderEncoder::draw_indexed`], so one refused draw never
/// aborts the rest of the pass. A refusal always means "no GPU work for this
/// draw", never "draw something with a guessed shape".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexedDrawRefusal {
    /// The draw named no index buffer (nil `MTLBuffer`).
    MissingIndexBuffer,
    /// The bound index buffer has zero bytes.
    EmptyIndexBuffer,
    /// The draw names zero instances.
    ZeroInstanceCount,
    /// `binding offset + (first index + index count) * width` overflowed.
    IndexOffsetOverflow,
    /// The index window the draw reads exceeds the bound buffer length.
    IndexRangeOutOfBounds,
    /// The binding offset is not a multiple of the index width.
    UnalignedIndexBufferOffset,
    /// The wire topology has no Metal primitive (Xbox `RECTLIST`).
    UnsupportedTopology,
}

impl IndexedDrawRefusal {
    /// Stable index used by the bounded refusal histogram.
    pub const fn index(self) -> usize {
        match self {
            Self::MissingIndexBuffer => 0,
            Self::EmptyIndexBuffer => 1,
            Self::ZeroInstanceCount => 2,
            Self::IndexOffsetOverflow => 3,
            Self::IndexRangeOutOfBounds => 4,
            Self::UnalignedIndexBufferOffset => 5,
            Self::UnsupportedTopology => 6,
        }
    }

    /// Stable name reported in diagnostics and counters.
    pub const fn name(self) -> &'static str {
        match self {
            Self::MissingIndexBuffer => "missing_index_buffer",
            Self::EmptyIndexBuffer => "empty_index_buffer",
            Self::ZeroInstanceCount => "zero_instance_count",
            Self::IndexOffsetOverflow => "index_offset_overflow",
            Self::IndexRangeOutOfBounds => "index_range_out_of_bounds",
            Self::UnalignedIndexBufferOffset => "unaligned_index_buffer_offset",
            Self::UnsupportedTopology => "unsupported_topology",
        }
    }
}

/// Why an indexed draw is a named, counted no-op rather than a refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexedDrawNoOp {
    /// The wire states zero indices; Metal would reject the encoder call, so
    /// none is emitted.
    ZeroIndexCount,
}

impl IndexedDrawNoOp {
    /// Stable name reported in diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::ZeroIndexCount => "zero_index_count",
        }
    }
}

/// The exact values one indexed draw passes to Metal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedDrawPlan {
    /// Metal primitive selected from the wire topology.
    pub primitive: PrimitiveType,
    /// Index element width.
    pub index_type: IndexType,
    /// `indexBufferOffset`: binding offset plus `first_index * width`.
    pub index_buffer_offset: usize,
    /// `indexCount`: exactly the wire's index count.
    pub index_count: usize,
    /// `instanceCount`: exactly the wire's instance count.
    pub instance_count: usize,
    /// `baseVertex`: the wire's signed base vertex, sign preserved.
    pub base_vertex: isize,
    /// `baseInstance`: exactly the wire's first instance.
    pub base_instance: usize,
}

/// One indexed draw as the wire states it, plus the bound buffer's geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedDrawRequest {
    /// Wire primitive topology.
    pub topology: PrimitiveTopology,
    /// Index element width.
    pub index_type: IndexType,
    /// `IndexBufferBinding.offset`: byte offset of element zero.
    pub binding_offset: usize,
    /// `MTLBuffer.length`, or `None` when no buffer is bound (nil).
    pub buffer_length: Option<usize>,
    /// Indices this draw reads (`index_count_per_instance` when instanced).
    pub index_count: u32,
    /// Instances this draw encodes.
    pub instance_count: u32,
    /// First index element read.
    pub first_index: u32,
    /// Signed value added to every fetched index.
    pub base_vertex: i32,
    /// First instance.
    pub base_instance: u32,
}

/// Result of one [`RenderEncoder::draw_indexed`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexedDrawOutcome {
    /// The indexed draw was encoded with the planned values.
    Drawn(IndexedDrawPlan),
    /// Nothing was encoded; the draw is a named, counted no-op.
    NoOp {
        /// Named no-op reason.
        reason: IndexedDrawNoOp,
    },
    /// Nothing was encoded; the draw is a named, counted refusal.
    Refused {
        /// Named refusal reason.
        reason: IndexedDrawRefusal,
    },
}

/// Aggregate indexed-draw counters (bounded: counters only).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexedDrawStats {
    /// Indexed draws that reached Metal.
    pub encoded: u64,
    /// Indexed draws counted as no-ops.
    pub noops: u64,
    /// Refusals per [`IndexedDrawRefusal`], indexed by
    /// [`IndexedDrawRefusal::index`].
    pub refusals: [u64; 7],
}

static INDEXED_DRAW_ENCODED: AtomicU64 = AtomicU64::new(0);
static INDEXED_DRAW_NOOPS: AtomicU64 = AtomicU64::new(0);
static INDEXED_DRAW_REFUSALS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Reads the indexed-draw counters without clearing them.
pub fn indexed_draw_stats() -> IndexedDrawStats {
    let mut refusals = [0u64; 7];
    for (slot, counter) in refusals.iter_mut().zip(INDEXED_DRAW_REFUSALS.iter()) {
        *slot = counter.load(Ordering::Relaxed);
    }
    IndexedDrawStats {
        encoded: INDEXED_DRAW_ENCODED.load(Ordering::Relaxed),
        noops: INDEXED_DRAW_NOOPS.load(Ordering::Relaxed),
        refusals,
    }
}

/// Clears the indexed-draw counters (test/diagnostic only).
pub fn reset_indexed_draw_stats() {
    INDEXED_DRAW_ENCODED.store(0, Ordering::Relaxed);
    INDEXED_DRAW_NOOPS.store(0, Ordering::Relaxed);
    for counter in &INDEXED_DRAW_REFUSALS {
        counter.store(0, Ordering::Relaxed);
    }
}

fn note_indexed_draw_encoded() {
    INDEXED_DRAW_ENCODED.fetch_add(1, Ordering::Relaxed);
}

fn note_indexed_draw_noop() {
    INDEXED_DRAW_NOOPS.fetch_add(1, Ordering::Relaxed);
}

fn note_indexed_draw_refusal(reason: IndexedDrawRefusal) {
    INDEXED_DRAW_REFUSALS[reason.index()].fetch_add(1, Ordering::Relaxed);
}

/// Counts one plan outcome under its own bucket.
///
/// A drawn outcome is recorded only after the encoder call returned, so a
/// Metal failure never inflates `encoded`.
fn note_indexed_draw_outcome(outcome: IndexedDrawOutcome) {
    match outcome {
        IndexedDrawOutcome::Drawn(_) => note_indexed_draw_encoded(),
        IndexedDrawOutcome::NoOp { .. } => note_indexed_draw_noop(),
        IndexedDrawOutcome::Refused { reason } => note_indexed_draw_refusal(reason),
    }
}

/// The Metal primitive for one wire topology, or `None` when Metal cannot
/// express it.
///
/// `RECTLIST` is refused rather than collapsed into a triangle: a rect list
/// carries three vertices per rectangle and synthesizes the fourth from vertex
/// data (ADR-065), which an indexed draw cannot do without the vertex side, so
/// forwarding the same index count would paint half of every rectangle.
pub const fn indexed_primitive(topology: PrimitiveTopology) -> Option<PrimitiveType> {
    match topology {
        PrimitiveTopology::PointList => Some(PrimitiveType::Point),
        PrimitiveTopology::LineList => Some(PrimitiveType::Line),
        PrimitiveTopology::LineStrip => Some(PrimitiveType::LineStrip),
        PrimitiveTopology::TriangleList => Some(PrimitiveType::Triangle),
        PrimitiveTopology::TriangleStrip => Some(PrimitiveType::TriangleStrip),
        PrimitiveTopology::RectList => None,
    }
}

/// Validates one indexed draw and computes the exact Metal arguments.
///
/// This is pure: it never touches Metal, so every refusal and every offset can
/// be unit-tested. The live encoder calls it with the bound buffer's real
/// length before any encoder work happens.
///
/// Order of checks: a missing or empty buffer is a refusal (the draw cannot be
/// correct), then a zero index count is a counted no-op (Metal rejects the
/// call, and no indices were requested), then topology, instance count, offset
/// alignment and the guarded range arithmetic.
pub fn plan_indexed_draw(request: IndexedDrawRequest) -> IndexedDrawOutcome {
    let Some(buffer_length) = request.buffer_length else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::MissingIndexBuffer,
        };
    };
    if buffer_length == 0 {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::EmptyIndexBuffer,
        };
    }
    if request.index_count == 0 {
        return IndexedDrawOutcome::NoOp {
            reason: IndexedDrawNoOp::ZeroIndexCount,
        };
    }
    let Some(primitive) = indexed_primitive(request.topology) else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::UnsupportedTopology,
        };
    };
    if request.instance_count == 0 {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::ZeroInstanceCount,
        };
    }
    let width = request.index_type.stride();
    if !request.binding_offset.is_multiple_of(width) {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::UnalignedIndexBufferOffset,
        };
    }
    let (Ok(index_count), Ok(first_index), Ok(instance_count), Ok(base_instance), Ok(base_vertex)) = (
        usize::try_from(request.index_count),
        usize::try_from(request.first_index),
        usize::try_from(request.instance_count),
        usize::try_from(request.base_instance),
        isize::try_from(request.base_vertex),
    ) else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::IndexOffsetOverflow,
        };
    };
    let Some(first_byte) = first_index.checked_mul(width) else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::IndexOffsetOverflow,
        };
    };
    let Some(window_bytes) = index_count.checked_mul(width) else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::IndexOffsetOverflow,
        };
    };
    let Some(index_buffer_offset) = request.binding_offset.checked_add(first_byte) else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::IndexOffsetOverflow,
        };
    };
    let Some(absolute_end) = index_buffer_offset.checked_add(window_bytes) else {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::IndexOffsetOverflow,
        };
    };
    if absolute_end > buffer_length {
        return IndexedDrawOutcome::Refused {
            reason: IndexedDrawRefusal::IndexRangeOutOfBounds,
        };
    }
    IndexedDrawOutcome::Drawn(IndexedDrawPlan {
        primitive,
        index_type: request.index_type,
        index_buffer_offset,
        index_count,
        instance_count,
        base_vertex,
        base_instance,
    })
}

/// Explicit viewport rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    /// Left origin in pixels.
    pub origin_x: f64,
    /// Top origin in pixels.
    pub origin_y: f64,
    /// Width in pixels; must be positive.
    pub width: f64,
    /// Height in pixels; must be positive.
    pub height: f64,
    /// Near depth plane, normally `0.0`.
    pub znear: f64,
    /// Far depth plane, normally `1.0`.
    pub zfar: f64,
}

/// Explicit scissor rectangle in attachment pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScissorRect {
    /// Left edge in pixels.
    pub x: u32,
    /// Top edge in pixels.
    pub y: u32,
    /// Width in pixels; must be nonzero.
    pub width: u32,
    /// Height in pixels; must be nonzero.
    pub height: u32,
}

/// Clamps a viewport to a render pass's render-target extent.
///
/// Metal validates a viewport against the pass's `renderTargetWidth` /
/// `renderTargetHeight` and refuses the pass at commit when it extends past
/// them (`invalid argument: viewport exceeds the render pass attachment
/// extent`). D3D12, in contrast, clips a viewport at the render target's bounds
/// and runs the pass. Cycle 66 sizes a pass whose attachments disagree to the
/// *smallest* bound extent, so a title's full-surface viewport legitimately
/// exceeds it: clamping is the D3D12 rasterisation result, and the alternative
/// is a refused pass that also poisons the command buffer behind it.
///
/// The result is always a legal rectangle: the origin lands inside the extent
/// and the size stays at least one pixel, because Metal rejects a zero or
/// negative viewport. A viewport entirely outside the extent becomes the
/// single pixel at the clamped corner, which writes at most one fragment of a
/// pass that D3D12 would have scissored away.
pub(crate) fn clamp_viewport_to_extent(viewport: Viewport, extent: (u32, u32)) -> Viewport {
    let width = f64::from(extent.0.max(1));
    let height = f64::from(extent.1.max(1));
    let origin_x = viewport.origin_x.clamp(0.0, width - 1.0);
    let origin_y = viewport.origin_y.clamp(0.0, height - 1.0);
    Viewport {
        origin_x,
        origin_y,
        width: viewport.width.min(width - origin_x).max(1.0),
        height: viewport
            .height
            .min(height - origin_y)
            .max(1.0),
        znear: viewport.znear,
        zfar: viewport.zfar,
    }
}

/// Clamps a scissor rectangle to a render pass's render-target extent.
///
/// Same rule as [`clamp_viewport_to_extent`]: Metal validates the scissor
/// against the pass extent, D3D12 clips it. The result keeps a nonzero width
/// and height because Metal rejects an empty scissor.
pub(crate) fn clamp_scissor_to_extent(rect: ScissorRect, extent: (u32, u32)) -> ScissorRect {
    let width = extent.0.max(1);
    let height = extent.1.max(1);
    let x = rect.x.min(width - 1);
    let y = rect.y.min(height - 1);
    ScissorRect {
        x,
        y,
        width: rect.width.min(width - x).max(1),
        height: rect.height.min(height - y).max(1),
    }
}

/// Owning handle to a retained `MTLTexture` used as a render attachment.
pub struct RenderTarget {
    texture: ObjcObject,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
}

impl RenderTarget {
    /// Wraps a retained texture and queries its geometry and pixel format.
    pub(crate) fn from_objc(texture: ObjcObject) -> Result<Self, MetalError> {
        let raw = texture.as_raw();
        // SAFETY: `raw` is a retained `MTLTexture` owned by `texture`.
        let width = unsafe { objc::msg_send_usize_0(raw, objc::sel(c"width")) };
        // SAFETY: See above.
        let height = unsafe { objc::msg_send_usize_0(raw, objc::sel(c"height")) };
        // SAFETY: See above.
        let pixel_format = unsafe { objc::msg_send_usize_0(raw, objc::sel(c"pixelFormat")) };
        if width == 0 || height == 0 {
            return Err(MetalError::InvalidArg(
                "render attachment width and height must be nonzero",
            ));
        }
        let width = u32::try_from(width)
            .map_err(|_| MetalError::InvalidArg("render attachment width exceeds u32"))?;
        let height = u32::try_from(height)
            .map_err(|_| MetalError::InvalidArg("render attachment height exceeds u32"))?;
        let pixel_format =
            PixelFormat::from_mtl_pixel_format(pixel_format).ok_or(MetalError::NotSupported(
                "render attachment must be a colour format or a supported depth format",
            ))?;
        Ok(Self {
            texture,
            width,
            height,
            pixel_format,
        })
    }

    /// Wraps a caller-owned, retained (+1) `MTLTexture *`.
    ///
    /// # Safety
    ///
    /// `raw` must be null or a valid retained `id<MTLTexture>`. On success this
    /// takes ownership of that +1 reference and releases it when the
    /// [`RenderTarget`] drops; the caller must not release or use the pointer
    /// afterwards.
    pub unsafe fn from_retained_raw(raw: *mut c_void) -> Result<Self, MetalError> {
        if raw.is_null() {
            return Err(MetalError::InvalidArg("render attachment texture is nil"));
        }
        let texture = ObjcObject::from_retained(raw)
            .ok_or(MetalError::InvalidArg("render attachment texture is nil"))?;
        Self::from_objc(texture)
    }

    /// Texture width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Texture height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Attachment pixel format.
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    pub(crate) fn as_raw(&self) -> objc::Id {
        self.texture.as_raw()
    }

    /// Retains the underlying texture as an independent +1 `ObjcObject`.
    pub(crate) fn clone_objc(&self) -> Result<ObjcObject, MetalError> {
        // SAFETY: `self.texture` is a live retained `MTLTexture`; `retain`
        // returns that same object with an additional +1 reference.
        let raw = unsafe { objc::msg_send_id_0(self.texture.as_raw(), objc::sel(c"retain")) };
        ObjcObject::from_retained(raw).ok_or(MetalError::InternalError(
            "MTLTexture retain returned null".to_string(),
        ))
    }
}

/// Geometry, format and subresource counts of a live `MTLTexture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureInfo {
    /// Level-0 width in texels.
    pub width: u32,
    /// Level-0 height in texels.
    pub height: u32,
    /// Supported pixel format.
    pub format: PixelFormat,
    /// Number of mip levels.
    pub mip_levels: u32,
    /// Number of array slices.
    pub slices: u32,
}

/// Geometry, raw pixel format and subresource counts of a live `MTLTexture`.
///
/// A copy or a blit only needs the shape of a texture and the pixel format
/// Metal reports: it moves bytes and never interprets them. Keeping the raw
/// `pixelFormat` here is what lets a block-compressed copy resolve without
/// asking the render-attachment format table, which models only the formats a
/// render pass may write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureGeometry {
    /// Level-0 width in texels (blocks for a block-compressed format).
    pub width: u32,
    /// Level-0 height in texels (blocks for a block-compressed format).
    pub height: u32,
    /// The raw `MTLPixelFormat` value the texture was created with.
    pub mtl_format: usize,
    /// Number of mip levels.
    pub mip_levels: u32,
    /// Number of array slices.
    pub slices: u32,
}

/// Reads the geometry and raw pixel format of a live `MTLTexture`.
///
/// This never refuses a format: an unmodelled `MTLPixelFormat` is still a
/// readable geometry, and a copy path must not gate on the attachment table.
pub(crate) fn texture_geometry(raw: objc::Id) -> Result<TextureGeometry, MetalError> {
    // SAFETY: `raw` is a live `MTLTexture`; the accessors only read immutable
    // texture properties.
    let (width, height, mtl_format, mip_levels, slices) = unsafe {
        (
            objc::msg_send_usize_0(raw, objc::sel(c"width")),
            objc::msg_send_usize_0(raw, objc::sel(c"height")),
            objc::msg_send_usize_0(raw, objc::sel(c"pixelFormat")),
            objc::msg_send_usize_0(raw, objc::sel(c"mipmapLevelCount")),
            objc::msg_send_usize_0(raw, objc::sel(c"arrayLength")),
        )
    };
    let width = u32::try_from(width)
        .map_err(|_| MetalError::InternalError("texture width exceeds u32".to_string()))?;
    let height = u32::try_from(height)
        .map_err(|_| MetalError::InternalError("texture height exceeds u32".to_string()))?;
    let mip_levels = u32::try_from(mip_levels)
        .map_err(|_| MetalError::InternalError("texture mip count exceeds u32".to_string()))?;
    let slices = u32::try_from(slices)
        .map_err(|_| MetalError::InternalError("texture slice count exceeds u32".to_string()))?;
    Ok(TextureGeometry {
        width,
        height,
        mtl_format,
        mip_levels,
        slices,
    })
}

/// Reads the geometry and attachment format of a live `MTLTexture`.
///
/// The render-pass path is deliberately fail-closed: a format this renderer
/// does not model as an attachment is refused by name, because a wrong
/// attachment format silently changes what the guest's shader writes. A copy
/// must call [`texture_geometry`] instead.
pub(crate) fn texture_info(raw: objc::Id) -> Result<TextureInfo, MetalError> {
    let geometry = texture_geometry(raw)?;
    let format = PixelFormat::from_mtl_pixel_format(geometry.mtl_format).ok_or(
        MetalError::NotSupported("texture format is unsupported for render attachments"),
    )?;
    Ok(TextureInfo {
        width: geometry.width,
        height: geometry.height,
        format,
        mip_levels: geometry.mip_levels,
        slices: geometry.slices,
    })
}

impl DirectMetalTransport {
    /// Creates a private, level-0 2D texture usable as a render attachment.
    ///
    /// Colour formats are created with shader-read and render-target usage so
    /// the result can be sampled after the pass; depth formats are created with
    /// render-target usage only. Zero or oversized dimensions fail with
    /// [`MetalError::InvalidArg`] before any Metal object is created.
    pub fn create_render_target_2d(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<RenderTarget, MetalError> {
        self.create_render_target_2d_samples(width, height, format, 1)
    }

    /// Creates a private, level-0 2D render-target texture with `samples`
    /// samples.
    ///
    /// `samples == 1` is exactly [`Self::create_render_target_2d`]. A
    /// multi-sample target declares that sample count to every pass that binds
    /// it, which is how a hardware proof offers a pass whose sample count the
    /// pipeline cannot serve. Only sample counts Metal supports for a 2D render
    /// target are accepted; an unsupported count reports its own error.
    pub fn create_render_target_2d_samples(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
        samples: u32,
    ) -> Result<RenderTarget, MetalError> {
        if width == 0 || height == 0 {
            return Err(MetalError::InvalidArg(
                "render target width and height must be nonzero",
            ));
        }
        if !matches!(samples, 1 | 2 | 4 | 8) {
            return Err(MetalError::InvalidArg(
                "render target sample count must be 1, 2, 4 or 8",
            ));
        }
        if width > MAX_RENDER_TARGET_DIMENSION || height > MAX_RENDER_TARGET_DIMENSION {
            return Err(MetalError::InvalidArg(
                "render target exceeds the supported 2D dimension limit",
            ));
        }
        let usage = if format.is_color() {
            MTL_TEXTURE_USAGE_SHADER_READ
                | MTL_TEXTURE_USAGE_RENDER_TARGET
                | MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW
        } else {
            MTL_TEXTURE_USAGE_RENDER_TARGET
        };

        let _pool = AutoreleasePool::new();
        let descriptor =
            texture_2d_descriptor(format.mtl_pixel_format(), width as usize, height as usize)?;
        // SAFETY: `descriptor` is a live `MTLTextureDescriptor` in this pool and
        // the selectors take documented `MTLStorageMode`/`MTLTextureUsage` values.
        unsafe {
            msg_send_void_usize(
                descriptor,
                objc::sel(c"setStorageMode:"),
                MTL_STORAGE_MODE_PRIVATE,
            );
            msg_send_void_usize(descriptor, objc::sel(c"setUsage:"), usage);
            if samples != 1 {
                // Metal requires an explicitly multisample texture type; a
                // `texture2DDescriptor` is single-sample by construction.
                msg_send_void_usize(descriptor, objc::sel(c"setTextureType:"), 4);
                msg_send_void_usize(
                    descriptor,
                    objc::sel(c"setSampleCount:"),
                    samples as usize,
                );
            }
        }

        // SAFETY: `device` is a valid `MTLDevice`, `descriptor` is a live
        // descriptor, and `newTextureWithDescriptor:` returns a retained texture.
        let raw = unsafe {
            objc::msg_send_id_1(
                self.device_raw(),
                objc::sel(c"newTextureWithDescriptor:"),
                descriptor,
            )
        };
        let texture = ObjcObject::from_retained(raw).ok_or_else(|| {
            MetalError::InternalError(
                "MTLDevice.newTextureWithDescriptor returned null".to_string(),
            )
        })?;
        // A fresh allocation starts undefined; a reused address must not inherit
        // a previous texture's written state.
        state_trace::forget_attachment(texture.as_raw());
        RenderTarget::from_objc(texture)
    }
}

/// Admitted render passes whose bound attachments did not all share one extent.
///
/// D3D12 lets a depth attachment be a different size from the colour
/// attachments; the pass area is the viewport/scissor. Metal instead wants an
/// explicit `renderTargetWidth`/`renderTargetHeight` no larger than any bound
/// attachment, so the host admits the pair at the minimum extent and counts it
/// here. The counter is bounded: a running total plus the first sixteen log
/// rows, never a per-pass payload.
static PASS_EXTENT_MISMATCH_PASSES: AtomicU64 = AtomicU64::new(0);
static PASS_EXTENT_MISMATCH_NOTES: AtomicU64 = AtomicU64::new(0);

/// Records one admitted mismatched-extent pass and names it in the host log.
pub(crate) fn note_pass_extent_mismatch(
    width: u32,
    height: u32,
    color_extent: (u32, u32),
    depth_extent: (u32, u32),
) {
    let count = PASS_EXTENT_MISMATCH_PASSES.fetch_add(1, Ordering::Relaxed) + 1;
    if PASS_EXTENT_MISMATCH_NOTES.fetch_add(1, Ordering::Relaxed) < 16 {
        // The two attachments' own extents name which side is the odd one: a
        // 256x256 depth under a 3840x2160 colour target is a texture created
        // at the wrong size, not a pass that needs a small area.
        eprintln!(
            "victory-metal-host: pass_extent_mismatch admitted={count} size={width}x{height} \
             color={}x{} depth={}x{}",
            color_extent.0, color_extent.1, depth_extent.0, depth_extent.1
        );
    }
}

/// Total admitted render passes whose attachments had different extents.
pub fn pass_extent_mismatch_count() -> u64 {
    PASS_EXTENT_MISMATCH_PASSES.load(Ordering::Relaxed)
}

/// Clears the extent-mismatch counter (test/diagnostic only).
#[doc(hidden)]
pub fn reset_pass_extent_mismatch_count() {
    PASS_EXTENT_MISMATCH_PASSES.store(0, Ordering::Relaxed);
    PASS_EXTENT_MISMATCH_NOTES.store(0, Ordering::Relaxed);
}

/// One colour or depth attachment plus its load/store/clear state.
pub struct RenderAttachment {
    target: RenderTarget,
    load_action: LoadAction,
    store_action: StoreAction,
    clear_color: [f64; 4],
    clear_depth: f64,
}

impl RenderAttachment {
    /// Colour attachment that clears to opaque black by default.
    pub fn color(target: RenderTarget) -> Self {
        Self {
            target,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_depth: 1.0,
        }
    }

    /// Depth attachment that clears to `clear_depth` by default.
    pub fn depth(target: RenderTarget, clear_depth: f64) -> Self {
        Self {
            target,
            load_action: LoadAction::Clear,
            store_action: StoreAction::Store,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_depth,
        }
    }

    /// Overrides the load action.
    pub fn with_load_action(mut self, action: LoadAction) -> Self {
        self.load_action = action;
        self
    }

    /// Overrides the store action.
    pub fn with_store_action(mut self, action: StoreAction) -> Self {
        self.store_action = action;
        self
    }

    /// Overrides the RGBA clear colour (only used with [`LoadAction::Clear`]).
    pub fn with_clear_color(mut self, color: [f64; 4]) -> Self {
        self.clear_color = color;
        self
    }

    /// Overrides the depth clear value (only used with [`LoadAction::Clear`]).
    pub fn with_clear_depth(mut self, depth: f64) -> Self {
        self.clear_depth = depth;
        self
    }

    /// The attachment texture.
    pub fn target(&self) -> &RenderTarget {
        &self.target
    }
}

/// A validated colour attachment plus an optional matching depth attachment.
pub struct RenderPass {
    color: RenderAttachment,
    depth: Option<RenderAttachment>,
}

impl RenderPass {
    /// Starts a pass with a colour attachment.
    ///
    /// Rejects a non-colour or nil attachment texture with
    /// [`MetalError::InvalidArg`].
    pub fn new(color: RenderAttachment) -> Result<Self, MetalError> {
        if !color.target.pixel_format.is_color() {
            return Err(MetalError::InvalidArg(
                "colour attachment must be BGRA8Unorm or RGBA8Unorm",
            ));
        }
        Ok(Self { color, depth: None })
    }

    /// Attaches a depth target.
    ///
    /// The depth format must be [`PixelFormat::Depth32Float`] or
    /// [`PixelFormat::Depth32FloatStencil8`]. The depth extent may differ from
    /// the colour extent: D3D12 legalises that pair and limits the pass area to
    /// the viewport/scissor, so the descriptor is built with Metal's equivalent
    /// minimum extent instead of refusing the pass.
    pub fn with_depth(mut self, depth: RenderAttachment) -> Result<Self, MetalError> {
        if !matches!(
            depth.target.pixel_format,
            PixelFormat::Depth32Float | PixelFormat::Depth32FloatStencil8
        ) {
            return Err(MetalError::InvalidArg(
                "depth attachment must be Depth32Float or Depth32Float_Stencil8",
            ));
        }
        self.depth = Some(depth);
        Ok(self)
    }

    /// The colour attachment texture.
    pub fn color_target(&self) -> &RenderTarget {
        &self.color.target
    }

    /// The optional depth attachment texture.
    pub fn depth_target(&self) -> Option<&RenderTarget> {
        self.depth.as_ref().map(|depth| &depth.target)
    }
}

/// One vertex-buffer binding a render encoder actually encoded.
///
/// It is recorded by [`RenderEncoder::bind_vertex_stream`], the single place a
/// vertex slot reaches Metal, so a published row can name the offset and the
/// stride that were really set instead of the ones a caller intended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundVertexBinding {
    /// Metal vertex buffer index.
    pub slot: usize,
    /// Byte offset of vertex zero inside the buffer.
    pub offset: usize,
    /// Draw-time attribute stride actually supplied, `0` when the binding used
    /// the plain selector (the descriptor's own stride is then in force).
    pub stride: u32,
    /// Whether the attribute-stride selector was used.
    pub dynamic: bool,
}

/// A compiled `MTLRenderPipelineState` for one vertex/fragment pair.
pub struct GraphicsPipeline {
    state: ObjcObject,
    color_formats: Vec<PixelFormat>,
    depth_format: Option<PixelFormat>,
    depth_state: Option<ObjcObject>,
    /// Blend state baked into the pipeline state (ADR-026a).
    blend: Option<BlendState>,
    /// Depth/stencil parameters the pipeline's depth state was built from.
    depth_params: Option<DepthStencilState>,
}

impl GraphicsPipeline {
    /// Compiles `source` and builds a single-colour render pipeline state.
    ///
    /// The library is compiled once; both named entry points are resolved from
    /// it. MSL or pipeline-creation failures return
    /// [`MetalError::CompileFailed`] carrying Metal's diagnostic message.
    pub fn compile(
        transport: &DirectMetalTransport,
        source: &str,
        vertex_entry: &str,
        fragment_entry: &str,
        color_format: PixelFormat,
        depth_format: Option<PixelFormat>,
    ) -> Result<Self, MetalError> {
        Self::compile_mrt(
            transport,
            source,
            vertex_entry,
            fragment_entry,
            &[color_format],
            depth_format,
        )
    }

    /// Compiles `source` into a pipeline with 0..=8 colour attachments.
    ///
    /// Every colour format is written into the pipeline descriptor at its
    /// attachment index, so an MRT pass can use one pipeline state. Zero
    /// colour formats is a depth-only pipeline and requires a depth format.
    /// When a depth format is given, the pipeline owns a depth-stencil state
    /// with `MTLCompareFunctionLess` and depth writes enabled, which is what
    /// makes draw order respect depth instead of painting order.
    pub fn compile_mrt(
        transport: &DirectMetalTransport,
        source: &str,
        vertex_entry: &str,
        fragment_entry: &str,
        color_formats: &[PixelFormat],
        depth_format: Option<PixelFormat>,
    ) -> Result<Self, MetalError> {
        Self::compile_mrt_with_state(
            transport,
            source,
            vertex_entry,
            fragment_entry,
            color_formats,
            depth_format,
            None,
            None,
        )
    }

    /// Compiles a pipeline with the recorded blend and depth-stencil state.
    ///
    /// Metal bakes per-attachment blending into `MTLRenderPipelineState`, so a
    /// blend state can only take effect when the pipeline is created from the
    /// same recorded state. A caller that passes `None` keeps the previous
    /// behaviour: no blending and, with a depth format, `Less` plus depth
    /// writes. The wire `SetBlendState` command is still validated against the
    /// baked state so a mismatch is an explicit error rather than a silent
    /// default.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_mrt_with_state(
        transport: &DirectMetalTransport,
        source: &str,
        vertex_entry: &str,
        fragment_entry: &str,
        color_formats: &[PixelFormat],
        depth_format: Option<PixelFormat>,
        blend: Option<&BlendState>,
        depth_params: Option<&DepthStencilState>,
    ) -> Result<Self, MetalError> {
        if source.is_empty() || vertex_entry.is_empty() {
            return Err(MetalError::InvalidArg(
                "MSL source and the vertex entry point name must be non-empty",
            ));
        }
        // An empty fragment entry is legal only for the depth-only shape: no
        // colour attachment and one depth attachment. Any other empty-fragment
        // pipeline still needs a fragment function to write its colour.
        let depth_only = fragment_entry.is_empty();
        if depth_only && (!color_formats.is_empty() || depth_format.is_none()) {
            return Err(MetalError::InvalidArg(
                "an empty fragment entry is only legal for a depth-only pipeline (no colour \
                 attachment and a depth format)",
            ));
        }
        // A depth-only pipeline (shadow map, Z pre-pass) declares no colour
        // outputs and one depth format. Metal rejects a pipeline with neither.
        if color_formats.len() > MAX_COLOR_ATTACHMENTS
            || (color_formats.is_empty() && depth_format.is_none())
        {
            return Err(MetalError::InvalidArg(
                "render pipeline needs 0..=8 colour attachment formats and, without any, a depth format",
            ));
        }
        if color_formats.iter().any(|format| !format.is_color()) {
            return Err(MetalError::InvalidArg(
                "render pipeline colour formats must be colour attachment formats",
            ));
        }
        if let Some(format) = depth_format
            && !format.is_depth()
        {
            return Err(MetalError::InvalidArg(
                "render pipeline depth format must be a depth attachment format",
            ));
        }
        if let Some(blend) = blend {
            if blend.attachments.is_empty() {
                return Err(MetalError::InvalidArg(
                    "blend state must have at least one render-target entry",
                ));
            }
            if blend.independent_blend && blend.attachments.len() != color_formats.len() {
                return Err(MetalError::InvalidArg(
                    "independent blend state must have one entry per colour attachment",
                ));
            }
        }
        if depth_params.is_some() && depth_format.is_none() {
            return Err(MetalError::InvalidArg(
                "depth-stencil state requires a depth attachment format",
            ));
        }

        let _pool = AutoreleasePool::new();
        let source_ns = objc::nsstring(source).ok_or(MetalError::InvalidArg(
            "MSL source string allocation failed",
        ))?;
        let mut ns_err = objc::empty_id();
        // SAFETY: `device` is a valid `MTLDevice`, `source_ns` is an immutable
        // `NSString`, `options` is nil, and `ns_err` receives an `NSError *`.
        let lib_raw = unsafe {
            objc::msg_send_id_3_err(
                transport.device_raw(),
                objc::sel(c"newLibraryWithSource:options:error:"),
                source_ns.as_raw(),
                objc::empty_id(),
                &mut ns_err,
            )
        };
        let library = ObjcObject::from_retained(lib_raw).ok_or_else(|| {
            // SAFETY: Metal populated `ns_err` when compilation failed.
            let message = unsafe { objc::nserror_message(ns_err) };
            MetalError::CompileFailed(message)
        })?;

        let vertex = new_library_function(&library, vertex_entry)?;
        // A depth-only pipeline resolves no fragment function; the descriptor's
        // `fragmentFunction` stays nil.
        let fragment = if depth_only {
            None
        } else {
            Some(new_library_function(&library, fragment_entry)?)
        };

        let descriptor_class = objc::class(c"MTLRenderPipelineDescriptor");
        if descriptor_class.is_null() {
            return Err(MetalError::InternalError(
                "MTLRenderPipelineDescriptor class unavailable".to_string(),
            ));
        }
        // SAFETY: `descriptor_class` is the documented class and `new` returns a
        // retained, zero-initialized descriptor.
        let descriptor_raw = unsafe { objc::msg_send_id_0(descriptor_class, objc::sel(c"new")) };
        let descriptor = ObjcObject::from_retained(descriptor_raw).ok_or_else(|| {
            MetalError::InternalError(
                "MTLRenderPipelineDescriptor creation returned null".to_string(),
            )
        })?;

        // SAFETY: All receivers are live Metal objects and the selectors take
        // the documented object/`NSUInteger` arguments.
        unsafe {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setVertexFunction:"),
                vertex.as_raw(),
            );
            if let Some(fragment) = fragment.as_ref() {
                objc::msg_send_void_1(
                    descriptor.as_raw(),
                    objc::sel(c"setFragmentFunction:"),
                    fragment.as_raw(),
                );
            }
            let attachments =
                objc::msg_send_id_0(descriptor.as_raw(), objc::sel(c"colorAttachments"));
            if attachments.is_null() {
                return Err(MetalError::InternalError(
                    "MTLRenderPipelineDescriptor.colorAttachments is nil".to_string(),
                ));
            }
            for (index, format) in color_formats.iter().enumerate() {
                let attachment =
                    msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), index);
                if attachment.is_null() {
                    return Err(MetalError::InternalError(
                        "colour attachment descriptor is nil".to_string(),
                    ));
                }
                msg_send_void_usize(
                    attachment,
                    objc::sel(c"setPixelFormat:"),
                    format.mtl_pixel_format(),
                );
                if let Some(blend) = blend {
                    // Independent blending uses each target's own entry; the
                    // shared mode replicates entry 0 onto every target, exactly
                    // like D3D12.
                    let entry = if blend.independent_blend {
                        blend.attachments.get(index)
                    } else {
                        blend.attachments.first()
                    };
                    if let Some(entry) = entry {
                        crate::macos::state::apply_blend_attachment(attachment, format.mtl_pixel_format(), entry)?;
                    }
                }
            }
            if let Some(blend) = blend
                && blend.alpha_to_coverage
            {
                objc::msg_send_void_u8(
                    descriptor.as_raw(),
                    objc::sel(c"setAlphaToCoverageEnabled:"),
                    1,
                );
            }
            if let Some(format) = depth_format {
                msg_send_void_usize(
                    descriptor.as_raw(),
                    objc::sel(c"setDepthAttachmentPixelFormat:"),
                    format.mtl_pixel_format(),
                );
                if format.has_stencil() {
                    msg_send_void_usize(
                        descriptor.as_raw(),
                        objc::sel(c"setStencilAttachmentPixelFormat:"),
                        format.mtl_pixel_format(),
                    );
                }
            }
        }

        let depth_state = match depth_format {
            Some(_) => match depth_params {
                Some(params) => Some(crate::macos::state::new_depth_stencil_state(
                    transport, params,
                )?),
                // The host-API pipeline constructor keeps its documented
                // `Less` + depth-write default: the caller asked for a depth
                // attachment on a pipeline it compiled itself, so this is an
                // explicit request, not the invented default the content-hashed
                // path falls back to (`RenderEncoder::set_pipeline_state`).
                None => {
                    let state = new_less_depth_state(transport)?;
                    state_trace::note_depth_class(
                        state.as_raw(),
                        state_trace::DepthClass::Explicit,
                    );
                    Some(state)
                }
            },
            None => None,
        };

        let mut ns_err = objc::empty_id();
        // SAFETY: `descriptor` is fully configured and `ns_err` receives an
        // autoreleased `NSError *` on failure.
        let state_raw = unsafe {
            objc::msg_send_id_err(
                transport.device_raw(),
                objc::sel(c"newRenderPipelineStateWithDescriptor:error:"),
                descriptor.as_raw(),
                &mut ns_err,
            )
        };
        let state = ObjcObject::from_retained(state_raw).ok_or_else(|| {
            // SAFETY: Metal populated `ns_err` when pipeline creation failed.
            let message = unsafe { objc::nserror_message(ns_err) };
            MetalError::CompileFailed(message)
        })?;

        // Record the pipeline's fragment-export facts for the per-pass landing
        // rows. Bounded to one row per compiled state and keyed by the object
        // `set_pipeline_state` later binds, so it is the exact pipeline the
        // draw runs with, not a guess from a pipeline id.
        state_trace::note_pipeline_landing(state.as_raw(), color_formats, blend);
        Ok(Self {
            state,
            color_formats: color_formats.to_vec(),
            depth_format,
            depth_state,
            blend: blend.cloned(),
            depth_params: depth_params.copied(),
        })
    }

    /// Colour attachment formats this pipeline declares, in slot order.
    pub(crate) fn color_formats(&self) -> &[PixelFormat] {
        &self.color_formats
    }

    /// Depth attachment format this pipeline declares.
    pub(crate) fn depth_format(&self) -> Option<PixelFormat> {
        self.depth_format
    }

    /// Raw `MTLRenderPipelineState` handle.
    pub(crate) fn state_raw(&self) -> objc::Id {
        self.state.as_raw()
    }

    /// Raw `MTLDepthStencilState` handle, when the pipeline tests depth.
    pub(crate) fn depth_state_raw(&self) -> Option<objc::Id> {
        self.depth_state.as_ref().map(ObjcObject::as_raw)
    }

    /// Blend state baked into this pipeline, when it was compiled with one.
    pub(crate) fn blend_state(&self) -> Option<&BlendState> {
        self.blend.as_ref()
    }

    /// Depth/stencil parameters this pipeline's depth state was built from.
    pub(crate) fn depth_params(&self) -> Option<&DepthStencilState> {
        self.depth_params.as_ref()
    }
}

/// Builds a depth-stencil state with `MTLCompareFunctionLess` and writes on.
pub(crate) fn new_less_depth_state(
    transport: &DirectMetalTransport,
) -> Result<ObjcObject, MetalError> {
    /// `MTLCompareFunctionLess`.
    const MTL_COMPARE_FUNCTION_LESS: usize = 1;
    let class = objc::class(c"MTLDepthStencilDescriptor");
    if class.is_null() {
        return Err(MetalError::InternalError(
            "MTLDepthStencilDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `class` is the documented class and `new` returns a retained,
    // zero-initialized descriptor.
    let raw = unsafe { objc::msg_send_id_0(class, objc::sel(c"new")) };
    let descriptor = ObjcObject::from_retained(raw).ok_or_else(|| {
        MetalError::InternalError("MTLDepthStencilDescriptor creation returned null".to_string())
    })?;
    // SAFETY: The descriptor is live and both values are the documented
    // `MTLCompareFunction`/`BOOL` encodings.
    unsafe {
        msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setDepthCompareFunction:"),
            MTL_COMPARE_FUNCTION_LESS,
        );
        objc::msg_send_void_u8(descriptor.as_raw(), objc::sel(c"setDepthWriteEnabled:"), 1);
    }
    // SAFETY: `descriptor` is a live depth-stencil descriptor. The device
    // selector has no `error:` argument and returns a retained state or nil.
    let state_raw = unsafe {
        objc::msg_send_id_1(
            transport.device_raw(),
            objc::sel(c"newDepthStencilStateWithDescriptor:"),
            descriptor.as_raw(),
        )
    };
    let state = ObjcObject::from_retained(state_raw).ok_or_else(|| {
        MetalError::InternalError(
            "MTLDevice.newDepthStencilStateWithDescriptor returned nil".to_string(),
        )
    })?;
    // The bind path refuses this class for a pass that never saw a wire depth
    // state: `Less` against a depth plane that was never cleared rejects every
    // fragment and zeroes the draw. Recorded even when the trace is off.
    state_trace::note_depth_class(state.as_raw(), state_trace::DepthClass::Invented);
    crate::macos::state::note_depth_test_state(
        state.as_raw(),
        crate::macos::state::DepthTestParams {
            enabled: true,
            write: true,
            func: "less",
            stencil_enabled: false,
            stencil_func: "none",
            stencil_read_mask: 0,
            stencil_write_mask: 0,
        },
    );
    Ok(state)
}

/// Resolves one named function from a compiled `MTLLibrary`.
fn new_library_function(library: &ObjcObject, entry: &str) -> Result<ObjcObject, MetalError> {
    let name = objc::nsstring(entry).ok_or(MetalError::InvalidArg(
        "shader entry string allocation failed",
    ))?;
    // SAFETY: `library` is a valid `MTLLibrary` and `name` is a retained
    // `NSString`; `newFunctionWithName:` returns a retained `MTLFunction`.
    let raw = unsafe {
        objc::msg_send_id_1(
            library.as_raw(),
            objc::sel(c"newFunctionWithName:"),
            name.as_raw(),
        )
    };
    ObjcObject::from_retained(raw).ok_or_else(|| {
        MetalError::NotFound(format!("shader function `{entry}` not found in MTLLibrary"))
    })
}

/// Records one render pass into one command buffer.
///
/// The command buffer and render encoder are created on the first encoding
/// call, so draw/binding validation errors are reported before any GPU work is
/// submitted. Call [`RenderEncoder::finish`] to close, commit and wait.
pub struct RenderEncoder<'a> {
    transport: &'a DirectMetalTransport,
    pass: Option<&'a RenderPass>,
    pipeline: Option<&'a GraphicsPipeline>,
    descriptor: Option<objc::Id>,
    encoder_index: usize,
    command_buffer: Option<objc::Id>,
    extent: (u32, u32),
    pool: Option<AutoreleasePool>,
    cb: objc::Id,
    enc: objc::Id,
    ended: bool,
    /// Encoder-state trace of this pass, when `VICTORY_METAL_STATE_TRACE` is on.
    state_trace: Option<state_trace::PassState>,
    /// Depth decision of the depth-stencil state currently bound, when one is.
    ///
    /// Copied from the state the host built; `None` means Metal's own default
    /// (compare `Always`, no depth writes) is in force.
    depth_test: Option<crate::macos::state::DepthTestParams>,
    /// Whether the pass carries a depth attachment.
    depth_attachment: bool,
    /// Colour attachment 0 of this pass, for per-RT depth evidence.
    trace_target: Option<usize>,
    /// Class of the pass's first colour attachment: `swapchain` or `offscreen`.
    trace_attachment: &'static str,
    /// Wire pipeline selected for the pass's last draw-family work.
    trace_pipeline_id: u64,
    frame_audit: Option<crate::macos::trace::AuditPoint>,
    /// Whether the C69 framegraph probe is recording this pass's frame. Set at
    /// construction so the encoder reads no schedule on a plain boot.
    framegraph: bool,
    /// Synthesized rect-list vertex/index buffers kept alive until the render
    /// encoder ends. Metal's command buffer retains resources named by encoded
    /// draws, so they can be released after `endEncoding`.
    rect_list_scratch: Vec<ObjcObject>,
    /// Vertex buffer indices the current pipeline's `MTLVertexDescriptor`
    /// installs as `MTLBufferLayoutStrideDynamic`, in index order.
    ///
    /// Every vertex-slot bind consults this set through
    /// [`vertex_binding_selector`], so a dynamic slot can never reach Metal
    /// through the plain selector. Empty for a legacy `GraphicsPipeline`, which
    /// installs no vertex descriptor at all (`GraphicsPipeline::compile_mrt_with_state`
    /// never calls `setVertexDescriptor:`).
    dynamic_slots: Vec<u8>,
    /// Every vertex-slot bind this encoder actually encoded, in bind order.
    bound_vertex_slots: Vec<BoundVertexBinding>,
    /// Clip-space corners the last rect-list expansion fed for vertex ids
    /// `0..4`, as the two little-endian `f32` components it wrote.
    last_rect_list_clip: Option<[[f32; 2]; 4]>,
}

impl<'a> RenderEncoder<'a> {
    /// Prepares an encoder for `pass` using `pipeline`.
    ///
    /// Pipeline and pass formats must agree; a mismatch or nil attachment is
    /// reported as [`MetalError::InvalidArg`] before a command buffer exists.
    pub fn new(
        transport: &'a DirectMetalTransport,
        pass: &'a RenderPass,
        pipeline: &'a GraphicsPipeline,
    ) -> Result<Self, MetalError> {
        if pipeline.color_formats.first() != Some(&pass.color.target.pixel_format) {
            return Err(MetalError::InvalidArg(
                "pipeline colour format does not match the render pass",
            ));
        }
        let pass_depth = pass.depth.as_ref().map(|depth| depth.target.pixel_format);
        if pass_depth != pipeline.depth_format {
            return Err(MetalError::InvalidArg(
                "pipeline depth format does not match the render pass",
            ));
        }
        Ok(Self {
            transport,
            pass: Some(pass),
            pipeline: Some(pipeline),
            descriptor: None,
            encoder_index: 0,
            command_buffer: None,
            extent: (pass.color.target.width, pass.color.target.height),
            pool: None,
            cb: objc::empty_id(),
            enc: objc::empty_id(),
            ended: false,
            state_trace: None,
            depth_test: None,
            depth_attachment: pass.depth.is_some(),
            trace_target: Some(pass.color.target.as_raw() as usize),
            trace_attachment: "offscreen",
            trace_pipeline_id: 0,
            frame_audit: None,
            framegraph: crate::macos::framegraph::frame_open(),
            rect_list_scratch: Vec::new(),
            // A `GraphicsPipeline` never installs an `MTLVertexDescriptor`, so
            // no slot of it is dynamic: the plain selector stays correct for
            // this encoder's whole life.
            dynamic_slots: Vec::new(),
            bound_vertex_slots: Vec::new(),
            last_rect_list_clip: None,
        })
    }

    /// Prepares an encoder over a caller-built `MTLRenderPassDescriptor` on an
    /// existing, uncommitted command buffer.
    ///
    /// The descriptor must stay alive for the encoder's lifetime (for example
    /// in the caller's autorelease pool). The default viewport and scissor
    /// cover `width`x`height`; the pipeline state is set by the caller through
    /// [`Self::set_pipeline_state`]. This is the v3 path: several encoders of
    /// different classes share one command buffer.
    pub(crate) fn new_with_descriptor(
        transport: &'a DirectMetalTransport,
        command_buffer: objc::Id,
        descriptor: objc::Id,
        width: u32,
        height: u32,
        trace_attachment: &'static str,
        encoder_index: usize,
    ) -> Self {
        Self {
            transport,
            pass: None,
            pipeline: None,
            descriptor: Some(descriptor),
            encoder_index,
            command_buffer: Some(command_buffer),
            extent: (width, height),
            pool: None,
            cb: objc::empty_id(),
            enc: objc::empty_id(),
            ended: false,
            state_trace: None,
            depth_test: None,
            // Read from the descriptor once the encoder starts; the caller's
            // shape is not otherwise carried on this path.
            depth_attachment: false,
            trace_target: None,
            trace_attachment,
            trace_pipeline_id: 0,
            frame_audit: None,
            framegraph: crate::macos::framegraph::frame_open(),
            rect_list_scratch: Vec::new(),
            // Set by `set_pipeline_state` from the bound pipeline's own
            // descriptor; until then no slot is known to be dynamic.
            dynamic_slots: Vec::new(),
            bound_vertex_slots: Vec::new(),
            last_rect_list_clip: None,
        }
    }

    /// Creates the command buffer, pass descriptor and encoder if they do not
    /// exist yet, so an empty (clear-only) pass still records its work.
    pub(crate) fn ensure_started(&mut self) -> Result<(), MetalError> {
        self.ensure_encoder()
    }

    /// Ends the encoder without committing the shared command buffer.
    pub(crate) fn end_encoding(&mut self) {
        if !self.enc.is_null() && !self.ended {
            // SAFETY: `self.enc` is a live render encoder not yet ended.
            unsafe { objc::msg_send_void_0(self.enc, objc::sel(c"endEncoding")) };
            self.ended = true;
            // Every rect-list draw's buffers were named by an encoded draw on
            // this command buffer, which retains them until completion.
            self.rect_list_scratch.clear();
            self.finish_state_trace();
        }
    }

    /// Publishes this pass's bounded encoder-state record and, when armed,
    /// appends the after-pass attachment sample to the still-open command
    /// buffer. Must run after the render encoder ended and before the caller
    /// commits.
    pub(crate) fn set_frame_audit(&mut self, audit: Option<crate::macos::trace::AuditPoint>) {
        self.frame_audit = audit;
    }

    fn finish_state_trace(&mut self) {
        let Some(pass) = self.state_trace.take() else {
            return;
        };
        let pipeline_id = self.trace_pipeline_id;
        let ordinary = pass.ordinary();
        // The C69 framegraph probe tags every drawn pass of a probed frame; the
        // same sample then serves both outputs when the ordinary trace is armed
        // too. The tag is built after the encoder ended, so every attachment
        // ordinal names a bound subresource.
        let tag = if pass.draws() > 0 {
            let (pipelines, pipeline_count) = pass.pipelines();
            crate::macos::framegraph::note_pass(
                pass.info(),
                pass.draws(),
                pipelines,
                pipeline_count,
            )
        } else {
            None
        };
        let wanted_ordinary = ordinary
            && pass.draws() > 0
            && (self.frame_audit.is_some() || state_trace::should_sample_pipeline(pipeline_id));
        let targets = pass.sample_targets();
        let sample = if (wanted_ordinary || tag.is_some()) && targets.is_some() {
            let started = tag.map(|_| std::time::Instant::now());
            let sample = self.encode_state_sample(targets, pipeline_id, wanted_ordinary, tag);
            if let Some(started) = started {
                crate::macos::framegraph::note_encode_ns(started.elapsed());
            }
            sample
        } else {
            if let (Some(tag), None) = (tag, targets) {
                crate::macos::framegraph::note_skip(
                    tag,
                    crate::macos::framegraph::SKIP_NO_COLOUR_TARGET,
                );
            }
            None
        };
        // A `DontCare` colour attachment that a later pass samples has no
        // defined contents. Counting the pair is a named defect: the
        // sample plan skips the read, and the counter says why the colour
        // verdict for this pass is unmeasured rather than zero.
        if wanted_ordinary && pass.color_store() == Some(MTL_STORE_ACTION_DONT_CARE) {
            state_trace::note_color_store_dont_care_sampled();
        }
        state_trace::finish(pass, sample, pipeline_id);
    }

    /// Encodes a bounded whole-frame grid of colour attachment 0 into a shared
    /// buffer, so the report can read it once the command buffer completes
    /// without ever blocking the render thread.
    ///
    /// The grid is [`state_trace::sample_grid`]'s plan: up to 4,096 texels in
    /// small blocks spread over the whole attachment (the first block at the
    /// top-left corner, the last flush with the bottom-right corner, the rest
    /// evenly spaced), and never more than
    /// [`state_trace::MAX_SAMPLE_BYTES`] of readback per pass. Encoding one
    /// blit per block keeps the cost bounded; nothing is allocated per draw.
    ///
    /// The read addresses the subresource the pass rendered into (mip level,
    /// array slice) and never reads multisample storage as single-sample
    /// pixels: a multisampled attachment is read from the pass's own resolve
    /// texture, or resolved into a single-sample scratch first. A subresource
    /// that cannot be read is a named skip, never a zero byte count.
    fn encode_state_sample(
        &mut self,
        targets: Option<state_trace::PassSample>,
        pipeline_id: u64,
        ordinary: bool,
        framegraph: Option<crate::macos::framegraph::FrameGraphTag>,
    ) -> Option<state_trace::PendingSample> {
        let note_skip = |framegraph: Option<crate::macos::framegraph::FrameGraphTag>,
                         reason: &'static str| {
            if let Some(tag) = framegraph {
                crate::macos::framegraph::note_skip(tag, reason);
            }
        };
        let note_failure = |framegraph: Option<crate::macos::framegraph::FrameGraphTag>,
                            reason: &'static str| {
            if let Some(tag) = framegraph {
                crate::macos::framegraph::note_sample_failure();
                crate::macos::framegraph::note_skip(tag, reason);
            }
        };
        let targets = targets?;
        let target = targets.target;
        let plan = state_trace::sample_plan(
            target.sample_count,
            targets.store,
            targets.resolve.is_some(),
            target.bytes_per_texel,
            target.width,
            target.height,
        );
        let (source, scratch) = match plan {
            state_trace::SamplePlan::Direct => (target, 0usize),
            state_trace::SamplePlan::Resolved => match targets.resolve {
                Some(resolve) => (resolve, 0usize),
                // `sample_plan` only answers `Resolved` when the descriptor
                // names a resolve texture; this arm keeps a missing one a named
                // skip instead of a silent no-op.
                None => {
                    state_trace::note_sample_skip(state_trace::SAMPLE_SKIP_MSAA_NO_RESOLVE);
                    note_skip(framegraph, state_trace::SAMPLE_SKIP_MSAA_NO_RESOLVE);
                    return None;
                }
            },
            state_trace::SamplePlan::ResolveToScratch => {
                match self.resolve_msaa_to_scratch(target) {
                    Some(scratch) => (scratch, scratch.texture as usize),
                    None => {
                        state_trace::note_sample_skip(state_trace::SAMPLE_SKIP_RESOLVE_FAILED);
                        note_failure(framegraph, crate::macos::framegraph::SKIP_SAMPLE_FAILED);
                        return None;
                    }
                }
            }
            state_trace::SamplePlan::Skip(reason) => {
                state_trace::note_sample_skip(reason);
                note_skip(framegraph, reason);
                return None;
            }
        };
        let Some(grid) =
            state_trace::sample_grid(source.bytes_per_texel, source.width, source.height)
        else {
            state_trace::note_sample_skip(state_trace::SAMPLE_SKIP_FORMAT);
            note_skip(framegraph, state_trace::SAMPLE_SKIP_FORMAT);
            return None;
        };
        let len = grid.len;
        let row = grid.row_bytes();
        // SAFETY: `device` is live; storage mode `0` is shared, so the CPU can
        // read the buffer after the command buffer completes.
        let buffer = unsafe { objc::msg_send_new_buffer(self.transport.device_raw(), len, 0) };
        if buffer.is_null() {
            release_scratch(scratch);
            state_trace::note_sample_failure("sample buffer allocation failed");
            note_failure(framegraph, crate::macos::framegraph::SKIP_SAMPLE_BUFFER);
            return None;
        }
        // SAFETY: `cb` is the live command buffer whose render encoder just
        // closed, so a blit encoder can be appended to it.
        let blit = crate::macos::gpu_fault::begin_blit_encoder(self.cb, 0, 0);
        if blit.is_null() {
            // SAFETY: `buffer` was just retained by `newBufferWithLength:`.
            unsafe { objc::msg_send_void_0(buffer, objc::sel(c"release")) };
            release_scratch(scratch);
            state_trace::note_sample_failure("blit encoder unavailable");
            note_failure(framegraph, crate::macos::framegraph::SKIP_BLIT_ENCODER);
            return None;
        }
        let block = grid.block;
        let size = objc::MTLSize {
            width: block as usize,
            height: block as usize,
            depth: 1,
        };
        // The opt-in 4K frame audit samples the UI band, including the
        // rightmost column. Ordinary pass probes keep their full-target grid,
        // and the C69 framegraph probe always keeps it: its whole point is the
        // 3D scene the UI band cannot see.
        let (start_x, start_y, width, height) = if framegraph.is_none()
            && self.frame_audit.is_some()
            && (source.width, source.height) == (3840, 2160)
        {
            (3550, 2044, 290, 61)
        } else {
            (0, 0, source.width, source.height)
        };
        for grid_row in 0..grid.grid {
            let y = start_y
                + state_trace::sample_block_origin(grid_row, grid.grid, height, grid.block);
            for grid_column in 0..grid.grid {
                let x = start_x
                    + state_trace::sample_block_origin(grid_column, grid.grid, width, grid.block);
                let offset = state_trace::sample_block_offset(grid, grid_column, grid_row);
                // SAFETY: `blit` is a live blit encoder, `source.texture` is a
                // live attachment texture at least one block square at the
                // level/slice it names, the origin lies inside that subresource
                // (`sample_block_origin` clamps to `extent - block`), and
                // `offset + block * row` bytes stay inside the `len`-byte
                // buffer (`sample_grid` sized it for exactly this grid).
                unsafe {
                    msg_send_copy_texture_to_buffer(
                        blit,
                        source.texture,
                        MTLOrigin {
                            x: x as usize,
                            y: y as usize,
                            z: 0,
                        },
                        size,
                        buffer,
                        offset,
                        row,
                        source.level,
                        source.slice,
                    );
                }
            }
        }
        // SAFETY: `blit` is the live encoder opened above and has not ended.
        unsafe { objc::msg_send_void_0(blit, objc::sel(c"endEncoding")) };
        // SAFETY: `cb` is live; the extra retain keeps it alive until the
        // deferred read in `state_trace::report`.
        let retained = unsafe { objc::msg_send_id_0(self.cb, objc::sel(c"retain")) };
        if retained.is_null() {
            // SAFETY: `buffer` was just retained by `newBufferWithLength:`.
            unsafe { objc::msg_send_void_0(buffer, objc::sel(c"release")) };
            release_scratch(scratch);
            state_trace::note_sample_failure("command buffer retain failed");
            note_failure(framegraph, crate::macos::framegraph::SKIP_COMMAND_BUFFER);
            return None;
        }
        if scratch != 0 {
            state_trace::note_msaa_resolve();
        }
        Some(state_trace::PendingSample {
            cb: retained as usize,
            buffer: buffer as usize,
            scratch,
            grid,
            order: pixel_order(source.pixel_format),
            pipeline_id,
            audit: self.frame_audit.map(|point| {
                (
                    point,
                    crate::macos::trace::audit_texture(target.texture as usize),
                    [start_x, start_y, width, height],
                )
            }),
            ordinary,
            framegraph,
        })
    }

    /// Resolves a multisampled attachment into a fresh single-sample texture.
    ///
    /// Metal has no resolve on the blit encoder, so the resolve is a render
    /// pass store action (`blit::encode_resolve`). The scratch is sized to the
    /// sampled level's extent, in the attachment's own pixel format, and is
    /// held by the pending sample until its command buffer completes.
    fn resolve_msaa_to_scratch(
        &mut self,
        target: state_trace::SampleTarget,
    ) -> Option<state_trace::SampleTarget> {
        let _pool = AutoreleasePool::new();
        let descriptor = match texture_2d_descriptor(
            target.pixel_format,
            target.width as usize,
            target.height as usize,
        ) {
            Ok(descriptor) => descriptor,
            Err(_) => return None,
        };
        // SAFETY: `descriptor` is a live texture descriptor and every value is
        // a documented `MTLStorageMode`/`MTLTextureUsage` encoding. A resolve
        // destination is a render target; private storage keeps it off the CPU
        // and the following blit reads it on the GPU.
        unsafe {
            msg_send_void_usize(
                descriptor,
                objc::sel(c"setStorageMode:"),
                MTL_STORAGE_MODE_PRIVATE,
            );
            msg_send_void_usize(
                descriptor,
                objc::sel(c"setUsage:"),
                MTL_TEXTURE_USAGE_RENDER_TARGET,
            );
        }
        // SAFETY: `device` is live, `descriptor` is a live descriptor owned by
        // this pool, and `newTextureWithDescriptor:` returns a retained texture.
        let raw = unsafe {
            objc::msg_send_id_1(
                self.transport.device_raw(),
                objc::sel(c"newTextureWithDescriptor:"),
                descriptor,
            )
        };
        if raw.is_null() {
            return None;
        }
        let source = crate::macos::blit::TextureSubresourceRef {
            texture: target.texture,
            slice: target.slice,
            level: target.level,
        };
        let destination = crate::macos::blit::TextureSubresourceRef {
            texture: raw,
            slice: 0,
            level: 0,
        };
        if crate::macos::blit::encode_resolve(self.cb, source, destination).is_err() {
            // SAFETY: `raw` was just retained by `newTextureWithDescriptor:`.
            unsafe { objc::msg_send_void_0(raw, objc::sel(c"release")) };
            return None;
        }
        Some(state_trace::SampleTarget::of(
            raw,
            target.width,
            target.height,
            0,
            0,
        ))
    }

    /// Raw `MTLRenderCommandEncoder`, or null before the first binding.
    pub(crate) fn raw_encoder(&self) -> objc::Id {
        self.enc
    }

    /// Sets a raw render pipeline state and its optional depth-stencil state.
    ///
    /// A depth state the host invented itself (the hardcoded `Less` + depth
    /// write default built for a content-hashed pipeline that carried a depth
    /// format but no wire `SetDepthStencilState`) is *not* bound: D3D12 has no
    /// such default, and `Less` against an attachment whose depth plane was
    /// never cleared rejects every fragment, which zeroes the draw while the
    /// wire has not asked for depth at all. The encoder keeps Metal's own
    /// default (compare `Always`, no depth writes), which cannot reject.
    pub(crate) fn set_pipeline_state(
        &mut self,
        state: objc::Id,
        depth_state: Option<objc::Id>,
        pipeline_id: u64,
        dynamic_slots: &[u8],
    ) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        self.trace_pipeline_id = pipeline_id;
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_landing_pipeline(state_trace::pipeline_landing_for(state));
            pass.note_pipeline(pipeline_id);
        }
        // The pipeline's own descriptor is authoritative for which slots carry
        // a draw-time stride; every later vertex bind consults this set.
        //
        // `bound_vertex_slots` is deliberately *not* cleared here: a vertex
        // binding is encoder state and survives a pipeline change, so the set of
        // bindings in force at the next draw is what a row must report.
        self.dynamic_slots.clear();
        self.dynamic_slots.extend_from_slice(dynamic_slots);
        let suppressed = depth_state.is_some_and(|depth_state| {
            state_trace::depth_class(depth_state) == Some(state_trace::DepthClass::Invented)
        });
        let depth_state = if suppressed { None } else { depth_state };
        // SAFETY: `self.enc` is a live render encoder; `state` and
        // `depth_state` are live Metal objects owned by the pipeline registry.
        unsafe {
            objc::msg_send_void_1(self.enc, objc::sel(c"setRenderPipelineState:"), state);
            if let Some(depth_state) = depth_state {
                objc::msg_send_void_1(self.enc, objc::sel(c"setDepthStencilState:"), depth_state);
            }
        }
        // Attribute the pipeline to this encoder now that it is actually bound;
        // the label created at encoder creation cannot know it yet.
        crate::macos::gpu_fault::note_encoder_pipeline(self.enc, pipeline_id, None);
        if let Some(pass) = self.state_trace.as_mut() {
            if depth_state.is_some() {
                pass.note_depth(state_trace::DepthBind::Explicit);
            } else if suppressed {
                pass.note_depth(state_trace::DepthBind::InventedSuppressed);
            }
        }
        // A suppressed invented default is not bound, so Metal's encoder
        // default (compare `Always`, no writes) is the decision in force.
        self.depth_test = if suppressed {
            Some(crate::macos::state::DepthTestParams {
                enabled: false,
                write: false,
                func: "invented_suppressed",
                stencil_enabled: false,
                stencil_func: "none",
                stencil_read_mask: 0,
                stencil_write_mask: 0,
            })
        } else {
            depth_state.map(|raw| {
                crate::macos::state::depth_test_state(raw).unwrap_or(
                    crate::macos::state::DepthTestParams {
                        enabled: true,
                        write: false,
                        func: "unknown",
                        stencil_enabled: false,
                        stencil_func: "unknown",
                        stencil_read_mask: 0,
                        stencil_write_mask: 0,
                    },
                )
            })
        };
        Ok(())
    }

    /// Binds a raw `MTLDepthStencilState` on the live encoder.
    pub(crate) fn set_depth_stencil_state(&mut self, state: objc::Id) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is live and `state` is a live cached
        // `MTLDepthStencilState` owned by the device.
        unsafe { objc::msg_send_void_1(self.enc, objc::sel(c"setDepthStencilState:"), state) };
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_depth(state_trace::DepthBind::Wire);
        }
        self.depth_test = Some(crate::macos::state::depth_test_state(state).unwrap_or(
            crate::macos::state::DepthTestParams {
                enabled: true,
                write: false,
                func: "unknown",
                stencil_enabled: false,
                stencil_func: "unknown",
                stencil_read_mask: 0,
                stencil_write_mask: 0,
            },
        ));
        Ok(())
    }

    /// Records the depth state a bound raw handle was built from.
    fn note_depth_test(&mut self, raw: objc::Id, suppressed: bool) {
        self.depth_test = if suppressed {
            Some(crate::macos::state::DepthTestParams {
                enabled: false,
                write: false,
                func: "invented_suppressed",
                stencil_enabled: false,
                stencil_func: "none",
                stencil_read_mask: 0,
                stencil_write_mask: 0,
            })
        } else if raw.is_null() {
            None
        } else {
            crate::macos::state::depth_test_state(raw).or(Some(
                crate::macos::state::DepthTestParams {
                    enabled: true,
                    write: false,
                    func: "unknown",
                    stencil_enabled: false,
                    stencil_func: "unknown",
                    stencil_read_mask: 0,
                    stencil_write_mask: 0,
                },
            ))
        };
    }

    /// Publishes the depth decision of the draw about to be encoded.
    fn note_draw_depth(&self) {
        if !crate::macos::trace::enabled() {
            return;
        }
        let decision = match self.depth_test {
            Some(params) => crate::macos::trace::DrawDepth {
                enabled: params.enabled,
                write: params.write,
                func: params.func,
                attachment_bound: self.depth_attachment,
                stencil_enabled: params.stencil_enabled,
                stencil_func: params.stencil_func,
                stencil_read_mask: params.stencil_read_mask,
                stencil_write_mask: params.stencil_write_mask,
            },
            None => crate::macos::trace::DrawDepth {
                enabled: false,
                write: false,
                func: "always",
                attachment_bound: self.depth_attachment,
                stencil_enabled: false,
                stencil_func: "none",
                stencil_read_mask: 0,
                stencil_write_mask: 0,
            },
        };
        crate::macos::trace::note_draw_depth(decision);
        if let Some(target) = self.trace_target {
            crate::macos::trace::note_draw_target_depth(target, decision);
        }
    }

    /// Emits an explicit `memoryBarrierWithScope:` on the active encoder.
    pub(crate) fn memory_barrier(&mut self, scope: usize) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder and `scope` is a
        // documented `MTLBarrierScope` mask.
        unsafe {
            msg_send_void_usize(self.enc, objc::sel(c"memoryBarrierWithScope:"), scope);
        }
        Ok(())
    }

    /// Sets the viewport. Width and height must be positive.
    pub fn set_viewport(&mut self, viewport: Viewport) -> Result<(), MetalError> {
        if viewport.width <= 0.0 || viewport.height <= 0.0 {
            return Err(MetalError::InvalidArg(
                "viewport width and height must be positive",
            ));
        }
        self.ensure_encoder()?;
        // D3D12 clips a viewport at the render target; Metal refuses the pass.
        // A pass sized to its smallest attachment (Cycle 66) makes a full
        // surface viewport exceed it, so clamp to the pass extent.
        let viewport = clamp_viewport_to_extent(viewport, self.extent);
        let viewport = MTLViewport {
            origin_x: viewport.origin_x,
            origin_y: viewport.origin_y,
            width: viewport.width,
            height: viewport.height,
            znear: viewport.znear,
            zfar: viewport.zfar,
        };
        // SAFETY: `self.enc` is a live render encoder and `viewport` matches
        // the `MTLViewport` argument layout.
        unsafe { msg_send_void_viewport(self.enc, objc::sel(c"setViewport:"), viewport) };
        Ok(())
    }

    /// Sets the scissor rectangle. Width and height must be nonzero.
    pub fn set_scissor_rect(&mut self, rect: ScissorRect) -> Result<(), MetalError> {
        if rect.width == 0 || rect.height == 0 {
            return Err(MetalError::InvalidArg(
                "scissor width and height must be nonzero",
            ));
        }
        self.ensure_encoder()?;
        // Same clamp as the viewport: Metal validates the scissor against the
        // pass extent, D3D12 clips it there.
        let rect = clamp_scissor_to_extent(rect, self.extent);
        let rect = MTLScissorRect {
            x: rect.x as usize,
            y: rect.y as usize,
            width: rect.width as usize,
            height: rect.height as usize,
        };
        // SAFETY: `self.enc` is a live render encoder and `rect` matches the
        // `MTLScissorRect` argument layout.
        unsafe { msg_send_void_scissor(self.enc, objc::sel(c"setScissorRect:"), rect) };
        Ok(())
    }

    /// Applies cull, winding, fill and depth bias from a wire rasterizer state.
    pub(crate) fn apply_rasterizer_state(
        &mut self,
        state: &crate::wire_v3::RasterizerState,
    ) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder created by
        // `ensure_encoder`.
        unsafe { crate::macos::state::apply_rasterizer(self.enc, state) }?;
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_rasterizer(state);
        }
        Ok(())
    }

    /// Applies cull, winding, fill and depth bias carried by a content-hashed
    /// pipeline's `PipelineState`.
    ///
    /// The device render path calls this after binding the pipeline and before
    /// the draw whenever the content key carries a
    /// [`crate::macos::registry::PipelineState::rasterizer`]. A pipeline that
    /// carries none keeps Metal's default (cull `None`), which the state trace
    /// labels `default` rather than `unset`.
    pub(crate) fn apply_pipeline_rasterizer_state(
        &mut self,
        state: &crate::wire_v3::RasterizerState,
    ) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder created by
        // `ensure_encoder`.
        unsafe { crate::macos::state::apply_pipeline_rasterizer(self.enc, state) }?;
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_pipeline_rasterizer(state);
        }
        Ok(())
    }

    /// Applies the wire stencil reference value.
    pub(crate) fn apply_stencil_ref(&mut self, value: u8) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder created by
        // `ensure_encoder`.
        unsafe { crate::macos::state::apply_stencil_ref(self.enc, value) }
    }

    /// Applies the wire blend colour constant.
    pub(crate) fn apply_blend_color(&mut self, color: [f32; 4]) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder created by
        // `ensure_encoder`.
        unsafe { crate::macos::state::apply_blend_color(self.enc, color) }
    }

    /// Binds an `MTLBuffer` for the vertex stage at `index`.
    ///
    /// This is the **only** plain vertex-slot entry point and it carries no
    /// wire stride: it is correct exactly when the bound pipeline's layout for
    /// `index` is a fixed-stride descriptor. The decision is not made here — it
    /// is made by [`vertex_binding_selector`] against the dynamic-slot set of
    /// the pipeline this encoder last bound, so a dynamic slot reaching this
    /// method is refused by name (and counted in
    /// [`crate::macos::vertex_layout::dynamic_slots_bound_without_stride`])
    /// instead of being bound with `attributeStride = 0`.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live `id<MTLBuffer>` (or null) whose backing storage
    /// stays valid until the pass's command buffer completes.
    pub unsafe fn set_vertex_buffer(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        index: usize,
    ) -> Result<(), MetalError> {
        // SAFETY: the caller guarantees the buffer is live for the pass.
        unsafe { self.bind_vertex_stream(buffer, offset, index, 0) }
    }

    /// Binds an `MTLBuffer` for the vertex stage with a draw-time attribute
    /// stride.
    ///
    /// `stride` is the wire `StrideInBytes` of this binding, so the vertex
    /// function fetches element `n` at `base + n * stride`. It is set only when
    /// the bound pipeline's descriptor installs
    /// `MTLBufferLayoutStrideDynamic` for `index`; a fixed slot keeps the plain
    /// selector, whose descriptor stride is the one Metal fetches with (that is
    /// the pre-existing behaviour, and the probe reports a disagreement as
    /// `stride_mismatch` rather than re-pitching the descriptor silently).
    ///
    /// # Safety
    ///
    /// `buffer` must be a live `id<MTLBuffer>` whose backing storage stays valid
    /// until the pass's command buffer completes.
    pub unsafe fn set_vertex_buffer_attribute_stride(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        stride: usize,
        index: usize,
    ) -> Result<(), MetalError> {
        if buffer.is_null() {
            return Err(MetalError::InvalidArg("render buffer is nil"));
        }
        if !offset.is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "render buffer offset must be 4-byte aligned",
            ));
        }
        if stride == 0 {
            return Err(MetalError::InvalidArg(
                "dynamic vertex attribute stride must be nonzero",
            ));
        }
        let stride = u32::try_from(stride)
            .map_err(|_| MetalError::InvalidArg("dynamic vertex attribute stride exceeds u32"))?;
        // SAFETY: the caller guarantees the buffer is live for the pass.
        unsafe { self.bind_vertex_stream(buffer, offset, index, stride) }
    }

    /// Binds one vertex slot through the single selector decision.
    ///
    /// `wire_stride` is `0` on a path that never carried a `StrideInBytes`.
    /// This is the one place a vertex slot reaches Metal: it refuses a dynamic
    /// slot with no stride by name and records the binding it actually encoded,
    /// so no emitter and no measurement can disagree about what was set.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live `id<MTLBuffer>` whose backing storage stays valid
    /// until the pass's command buffer completes.
    unsafe fn bind_vertex_stream(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        index: usize,
        wire_stride: u32,
    ) -> Result<(), MetalError> {
        if buffer.is_null() {
            return Err(MetalError::InvalidArg("render buffer is nil"));
        }
        if !offset.is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "render buffer offset must be 4-byte aligned",
            ));
        }
        // A bind offset past the live allocation can only read the next
        // allocation. Refuse it by name, exactly like the indexed-draw window
        // guard below, instead of letting the shader page fault.
        // SAFETY: `buffer` is live (non-null, checked above); `length` is an
        // immutable `NSUInteger`.
        let length = unsafe { objc::msg_send_usize_0(buffer, objc::sel(c"length")) };
        if offset > length {
            return Err(MetalError::InvalidArg(
                RENDER_BUFFER_OFFSET_EXCEEDS_LENGTH,
            ));
        }
        // C70B: the vertex path is the other entry point a non-index value can
        // reach; it refuses the same `0xFF04`/31+ class as every other bind.
        let index = crate::macos::bindings::validate_metal_buffer_index(index)?;
        let slot = u8::try_from(index).ok();
        let selector = match slot {
            Some(slot) => vertex_binding_selector(&self.dynamic_slots, slot, wire_stride)
                .map_err(MetalError::InvalidArg)?,
            // Metal accepts vertex buffer indices 0..=31; an index outside `u8`
            // cannot be a slot the layout names, so it stays a plain bind and
            // Metal refuses it at encode time exactly as before.
            None => VertexBindingSelector::Fixed,
        };
        self.ensure_encoder()?;
        match selector {
            VertexBindingSelector::AttributeStride => {
                // SAFETY: `self.enc` is a live render encoder, `buffer` is the
                // caller's live `MTLBuffer` (non-null, checked above), and the
                // offset/stride/index match the selector's `NSUInteger`
                // arguments.
                unsafe {
                    msg_send_void_buffer_stride(
                        self.enc,
                        objc::sel(c"setVertexBuffer:offset:attributeStride:atIndex:"),
                        buffer,
                        offset,
                        wire_stride as usize,
                        index,
                    )
                };
            }
            VertexBindingSelector::Fixed => {
                // SAFETY: `self.enc` is a live render encoder and `buffer` is
                // the caller's live `MTLBuffer`; the plain selector takes the
                // descriptor's own stride.
                unsafe {
                    msg_send_void_buffer(
                        self.enc,
                        objc::sel(c"setVertexBuffer:offset:atIndex:"),
                        buffer,
                        offset,
                        index,
                    )
                };
            }
        }
        self.note_bound_vertex_slot(index, offset, wire_stride, selector);
        crate::macos::gpu_fault::note_buffer_binding_at(self.enc, buffer, offset, false);
        Ok(())
    }

    /// Records the binding in force at `slot`, replacing an older one.
    ///
    /// One entry per slot keeps the ledger bounded by the 32 Metal vertex
    /// buffer indices however many times a pass rebinds.
    fn note_bound_vertex_slot(
        &mut self,
        slot: usize,
        offset: usize,
        wire_stride: u32,
        selector: VertexBindingSelector,
    ) {
        let binding = BoundVertexBinding {
            slot,
            offset,
            // The pitch actually in force through *this* selector: the
            // descriptor's own stride for a plain bind (reported as `0`, since
            // this row does not guess it), or the draw's wire stride for the
            // attribute-stride selector.
            stride: match selector {
                VertexBindingSelector::AttributeStride => wire_stride,
                VertexBindingSelector::Fixed => 0,
            },
            dynamic: selector == VertexBindingSelector::AttributeStride,
        };
        if let Some(existing) = self
            .bound_vertex_slots
            .iter_mut()
            .find(|existing| existing.slot == slot)
        {
            *existing = binding;
            return;
        }
        if self.bound_vertex_slots.len() < MAX_VERTEX_SLOTS {
            self.bound_vertex_slots.push(binding);
        }
    }

    /// Every vertex binding in force on this encoder, in bind order.
    pub fn bound_vertex_slots(&self) -> &[BoundVertexBinding] {
        &self.bound_vertex_slots
    }

    /// The buffer indices the current pipeline installs a draw-time stride for.
    pub fn dynamic_vertex_slots(&self) -> &[u8] {
        &self.dynamic_slots
    }

    /// Clip-space corners the last rect-list expansion fed for vertex ids
    /// `0..4`, when one was expanded on this encoder.
    pub fn last_rect_list_clip(&self) -> Option<[[f32; 2]; 4]> {
        self.last_rect_list_clip
    }

    /// Binds an `MTLBuffer` for the fragment stage at `index`.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live `id<MTLBuffer>` (or null) whose backing storage
    /// stays valid until the pass's command buffer completes.
    pub unsafe fn set_fragment_buffer(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        index: usize,
    ) -> Result<(), MetalError> {
        self.bind_buffer(buffer, offset, index, BufferStage::Fragment, false)
    }

    /// Binds an `MTLBuffer` for the mesh stage at `index`.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live `id<MTLBuffer>` (or null) whose backing storage
    /// stays valid until the pass's command buffer completes.
    pub unsafe fn set_mesh_buffer(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        index: usize,
    ) -> Result<(), MetalError> {
        self.bind_buffer(buffer, offset, index, BufferStage::Mesh, false)
    }

    /// Binds an `MTLBuffer` for the object stage at `index`.
    ///
    /// # Safety
    ///
    /// `buffer` must be a live `id<MTLBuffer>` (or null) whose backing storage
    /// stays valid until the pass's command buffer completes.
    pub unsafe fn set_object_buffer(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        index: usize,
    ) -> Result<(), MetalError> {
        self.bind_buffer(buffer, offset, index, BufferStage::Object, false)
    }

    /// Binds one already-uploaded converted argument buffer for `stage`.
    ///
    /// `stage` selects the `setVertex|Fragment|Mesh|ObjectBuffer:` selector and
    /// `index` is the converter-reflected top-level argument buffer index
    /// (normally `buffer(2)`). Metal copies nothing here: the buffer already
    /// carries checked device addresses.
    ///
    /// A vertex-stage argument buffer is not a vertex stream, but it is bound at
    /// a *vertex buffer index*: when the bound pipeline installs a dynamic
    /// vertex slot at that same index, the two cannot both own it (the argument
    /// buffer is bound after the streams and would be fetched as vertices).
    /// That is the named `vertex-input-slot-collides-argument-buffer` class,
    /// refused with a count, never a silent bind.
    pub(crate) fn bind_argument_buffer(
        &mut self,
        stage: super::device::ShaderStage,
        buffer: *mut c_void,
        index: usize,
    ) -> Result<(), MetalError> {
        let stage = match stage {
            super::device::ShaderStage::Vertex => BufferStage::Vertex,
            super::device::ShaderStage::Fragment => BufferStage::Fragment,
            super::device::ShaderStage::Mesh => BufferStage::Mesh,
            super::device::ShaderStage::Object => BufferStage::Object,
            super::device::ShaderStage::Compute => {
                return Err(MetalError::InvalidArg(
                    "a compute argument buffer cannot bind to a render encoder",
                ));
            }
        };
        // SAFETY: the caller owns the live `MTLBuffer` for the whole encoder
        // scope; `index` was validated by root-signature layout construction.
        if stage == BufferStage::Vertex
            && let Ok(slot) = u8::try_from(index)
            && self.dynamic_slots.contains(&slot)
            && let Err(refusal) =
                crate::macos::vertex_layout::refuse_vertex_slot_collision(&[slot], &[slot])
        {
            return Err(MetalError::from(refusal));
        }
        self.bind_buffer(buffer, 0, index, stage, true)
    }

    /// Copies root constants into a reflected `set*Bytes` index for `stage`.
    pub(crate) fn set_stage_bytes(
        &mut self,
        stage: super::device::ShaderStage,
        bytes: &[u8],
        index: usize,
    ) -> Result<(), MetalError> {
        let stage = match stage {
            super::device::ShaderStage::Vertex => BufferStage::Vertex,
            super::device::ShaderStage::Fragment => BufferStage::Fragment,
            super::device::ShaderStage::Mesh => BufferStage::Mesh,
            super::device::ShaderStage::Object => BufferStage::Object,
            super::device::ShaderStage::Compute => {
                return Err(MetalError::InvalidArg(
                    "compute root constants cannot bind to a render encoder",
                ));
            }
        };
        self.set_inline_bytes(bytes, index, stage)
    }

    /// Sets the encoder's visibility-result mode for the next draws.
    ///
    /// `mode` is an `MTLVisibilityResultMode`: `0` (`Disabled`) disables
    /// counting, `1` (`Boolean`) only records that some sample passed, and `2`
    /// (`Counting`) adds the exact number of samples that pass the
    /// depth/stencil/cull/clip tests to the 8-byte slot at `offset` of the pass
    /// descriptor's `visibilityResultBuffer`. The caller arms one slot per traced draw and
    /// disables counting immediately after it, so every slot belongs to exactly
    /// one draw. Requires no command-buffer work of its own.
    pub(crate) fn set_visibility_result_mode(&mut self, mode: usize, offset: usize) {
        if self.enc.is_null() {
            return;
        }
        // SAFETY: `self.enc` is a live render encoder; both arguments are the
        // documented `NSUInteger` forms (`MTLVisibilityResultMode` and a byte
        // offset into the bound visibility buffer).
        unsafe {
            objc::msg_send_void_usize_usize(
                self.enc,
                objc::sel(c"setVisibilityResultMode:offset:"),
                mode,
                offset,
            );
        }
    }

    /// Binds one `MTLBuffer` with the plain `set*Buffer:offset:atIndex:`
    /// selector. **Never a vertex input.**
    ///
    /// A vertex input must go through [`Self::bind_vertex_stream`], which is the
    /// only place a vertex slot reaches Metal and the only place the dynamic
    /// descriptor decision is made. This method's callers are:
    ///
    /// * the fragment, mesh and object stages (different slot tables, no
    ///   vertex descriptor);
    /// * [`Self::bind_argument_buffer`], which binds the converted top-level
    ///   **argument buffer** at its reflected index. That index is not a vertex
    ///   stream: a guest stream occupying it is the separate, named
    ///   `vertex-input-slot-collides-argument-buffer` class
    ///   ([`crate::macos::vertex_layout::refuse_vertex_slot_collision`]), and
    ///   `crate::macos::vertex_layout::ARGUMENT_BUFFER_VERTEX_SLOT` documents the
    ///   reserved index.
    fn bind_buffer(
        &mut self,
        buffer: *mut c_void,
        offset: usize,
        index: usize,
        stage: BufferStage,
        argument: bool,
    ) -> Result<(), MetalError> {
        if buffer.is_null() {
            return Err(MetalError::InvalidArg("render buffer is nil"));
        }
        if !offset.is_multiple_of(4) {
            return Err(MetalError::InvalidArg(
                "render buffer offset must be 4-byte aligned",
            ));
        }
        // A slice placed past its live allocation can only read the next
        // allocation. Refuse it by name before Metal can fault on it; the
        // record below still names every accepted binding.
        // SAFETY: `buffer` is live (non-null, checked above); `length` is an
        // immutable `NSUInteger`.
        let length = unsafe { objc::msg_send_usize_0(buffer, objc::sel(c"length")) };
        if offset > length {
            return Err(MetalError::InvalidArg(
                RENDER_BUFFER_OFFSET_EXCEEDS_LENGTH,
            ));
        }
        // C70B: every render buffer bind takes its index through the one
        // provenance check. A kind discriminator (`0xFF04`), a register-space
        // encoding or any value at or above 31 is refused here, before Metal
        // sees it.
        let index = crate::macos::bindings::validate_metal_buffer_index(index)?;
        self.ensure_encoder()?;
        let selector = match stage {
            BufferStage::Vertex => objc::sel(c"setVertexBuffer:offset:atIndex:"),
            BufferStage::Fragment => objc::sel(c"setFragmentBuffer:offset:atIndex:"),
            BufferStage::Mesh => objc::sel(c"setMeshBuffer:offset:atIndex:"),
            BufferStage::Object => objc::sel(c"setObjectBuffer:offset:atIndex:"),
        };
        // SAFETY: `self.enc` is a live render encoder, `buffer` is a caller-
        // provided live `MTLBuffer` (non-null, per the check above), and the
        // offset/index match the selector's `NSUInteger` arguments.
        unsafe { msg_send_void_buffer(self.enc, selector, buffer, offset, index) };
        crate::macos::gpu_fault::note_buffer_binding_at(self.enc, buffer, offset, argument);
        Ok(())
    }

    /// Copies `bytes` into the vertex shader's constant argument slot `index`.
    ///
    /// Metal copies the payload during the call, so `bytes` need not outlive
    /// it. Payloads larger than 4 KiB are rejected.
    pub fn set_vertex_bytes(&mut self, bytes: &[u8], index: usize) -> Result<(), MetalError> {
        self.set_inline_bytes(bytes, index, BufferStage::Vertex)
    }

    /// Copies `bytes` into the fragment shader's constant argument slot `index`.
    ///
    /// Metal copies the payload during the call, so `bytes` need not outlive
    /// it. Payloads larger than 4 KiB are rejected.
    pub fn set_fragment_bytes(&mut self, bytes: &[u8], index: usize) -> Result<(), MetalError> {
        self.set_inline_bytes(bytes, index, BufferStage::Fragment)
    }

    fn set_inline_bytes(
        &mut self,
        bytes: &[u8],
        index: usize,
        stage: BufferStage,
    ) -> Result<(), MetalError> {
        if bytes.is_empty() || bytes.len() > MAX_INLINE_BYTES {
            return Err(MetalError::InvalidArg(
                "inline root constants must be 1..=4096 bytes",
            ));
        }
        let index = crate::macos::bindings::validate_metal_buffer_index(index)?;
        self.ensure_encoder()?;
        let selector = match stage {
            BufferStage::Vertex => objc::sel(c"setVertexBytes:length:atIndex:"),
            BufferStage::Fragment => objc::sel(c"setFragmentBytes:length:atIndex:"),
            BufferStage::Mesh => objc::sel(c"setMeshBytes:length:atIndex:"),
            BufferStage::Object => objc::sel(c"setObjectBytes:length:atIndex:"),
        };
        // SAFETY: `self.enc` is a live render encoder, `bytes` is valid for
        // `bytes.len()` bytes during the call, and Metal copies it immediately.
        unsafe {
            msg_send_void_bytes(self.enc, selector, bytes.as_ptr(), bytes.len(), index);
        }
        Ok(())
    }

    /// Draws `vertex_count` non-indexed vertices starting at `vertex_start`.
    ///
    /// A zero vertex count returns [`MetalError::InvalidArg`] without creating
    /// the command buffer.
    pub fn draw_primitives(
        &mut self,
        primitive: PrimitiveType,
        vertex_start: usize,
        vertex_count: usize,
    ) -> Result<(), MetalError> {
        if vertex_count == 0 {
            return Err(MetalError::InvalidArg("draw vertex count must be nonzero"));
        }
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder and both counts are
        // passed as the selector's `NSUInteger` arguments.
        unsafe {
            msg_send_void_two_usize(
                self.enc,
                objc::sel(c"drawPrimitives:vertexStart:vertexCount:"),
                primitive.mtl_value(),
                vertex_start,
                vertex_count,
            );
        }
        crate::macos::gpu_fault::note_draw(
            self.enc,
            crate::macos::gpu_fault::CapturedDraw {
                primitive: primitive.mtl_value() as u64,
                indexed: false,
                vertex_start,
                vertex_count,
                index_count: 0,
                index_offset: 0,
                instance_count: 1,
                base_vertex: 0,
                base_instance: 0,
            },
        );
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_draw(primitive);
        }
        self.note_draw_depth();
        Ok(())
    }

    /// Draws `instance_count` instances of `vertex_count` non-indexed vertices.
    ///
    /// A zero vertex or instance count is rejected before the command buffer
    /// exists.
    pub fn draw_primitives_instanced(
        &mut self,
        primitive: PrimitiveType,
        vertex_start: usize,
        vertex_count: usize,
        instance_count: usize,
        base_instance: usize,
    ) -> Result<(), MetalError> {
        if vertex_count == 0 {
            return Err(MetalError::InvalidArg("draw vertex count must be nonzero"));
        }
        if instance_count == 0 {
            return Err(MetalError::InvalidArg(
                "draw instance count must be nonzero",
            ));
        }
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder and every count is passed
        // as the selector's `NSUInteger` arguments.
        unsafe {
            msg_send_draw_primitives_instanced(
                self.enc,
                objc::sel(c"drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:"),
                primitive.mtl_value(),
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            );
        }
        crate::macos::gpu_fault::note_draw(
            self.enc,
            crate::macos::gpu_fault::CapturedDraw {
                primitive: primitive.mtl_value() as u64,
                indexed: false,
                vertex_start,
                vertex_count,
                index_count: 0,
                index_offset: 0,
                instance_count,
                base_vertex: 0,
                base_instance,
            },
        );
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_draw(primitive);
        }
        self.note_draw_depth();
        Ok(())
    }

    /// Encodes a mesh draw: `threadgroups_per_grid` mesh threadgroups, each
    /// split into object and mesh stage threadgroups.
    ///
    /// The render encoder must already have a mesh pipeline selected (see
    /// `SetMeshPipeline`); a zero dimension in any argument returns
    /// [`MetalError::InvalidArg`] before the command buffer is created.
    pub(crate) fn draw_mesh_threadgroups(
        &mut self,
        threadgroups_per_grid: MTLSize,
        threads_per_object_threadgroup: MTLSize,
        threads_per_mesh_threadgroup: MTLSize,
    ) -> Result<(), MetalError> {
        for (label, size) in [
            ("threadgroups_per_grid", threadgroups_per_grid),
            (
                "threads_per_object_threadgroup",
                threads_per_object_threadgroup,
            ),
            ("threads_per_mesh_threadgroup", threads_per_mesh_threadgroup),
        ] {
            if size.width == 0 || size.height == 0 || size.depth == 0 {
                return Err(MetalError::InvalidArg(match label {
                    "threadgroups_per_grid" => "mesh threadgroup count must be nonzero",
                    "threads_per_object_threadgroup" => {
                        "object threadgroup dimensions must be nonzero"
                    }
                    _ => "mesh threadgroup dimensions must be nonzero",
                }));
            }
        }
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder with a mesh pipeline
        // selected and every size has nonzero dimensions.
        unsafe {
            objc::msg_send_draw_mesh_threadgroups(
                self.enc,
                threadgroups_per_grid,
                threads_per_object_threadgroup,
                threads_per_mesh_threadgroup,
            );
        }
        self.note_draw_depth();
        Ok(())
    }

    /// Draws `index_count` indices from `index_buffer`, adding `base_vertex` to
    /// every fetched index.
    ///
    /// A zero index count, a nil index buffer or a misaligned index-buffer
    /// offset returns [`MetalError::InvalidArg`] without creating the command
    /// buffer.
    ///
    /// # Safety
    ///
    /// `index_buffer` must be a live `id<MTLBuffer>` whose backing storage
    /// stays valid until the pass's command buffer completes.
    pub unsafe fn draw_indexed_primitives(
        &mut self,
        primitive: PrimitiveType,
        index_count: usize,
        index_type: IndexType,
        index_buffer: *mut c_void,
        index_buffer_offset: usize,
        base_vertex: isize,
    ) -> Result<(), MetalError> {
        // SAFETY: Forwarded with the caller's buffer guarantees.
        unsafe {
            self.draw_indexed_primitives_instanced(
                primitive,
                index_count,
                index_type,
                index_buffer,
                index_buffer_offset,
                1,
                base_vertex,
                0,
            )
        }
    }

    /// Draws `instance_count` instances of an indexed primitive range.
    ///
    /// # Safety
    ///
    /// `index_buffer` must be a live `id<MTLBuffer>` whose backing storage
    /// stays valid until the pass's command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_indexed_primitives_instanced(
        &mut self,
        primitive: PrimitiveType,
        index_count: usize,
        index_type: IndexType,
        index_buffer: *mut c_void,
        index_buffer_offset: usize,
        instance_count: usize,
        base_vertex: isize,
        base_instance: usize,
    ) -> Result<(), MetalError> {
        if index_count == 0 {
            return Err(MetalError::InvalidArg("draw index count must be nonzero"));
        }
        if instance_count == 0 {
            return Err(MetalError::InvalidArg(
                "draw instance count must be nonzero",
            ));
        }
        if index_buffer.is_null() {
            return Err(MetalError::InvalidArg("index buffer is nil"));
        }
        if !index_buffer_offset.is_multiple_of(index_type.alignment()) {
            return Err(MetalError::InvalidArg(
                "index buffer offset is not aligned to the index type",
            ));
        }
        // The caller passes the already-combined offset (`binding offset +
        // first_index * width`), so the window this draw reads is
        // `offset + indexCount * width`. A window past the live buffer's
        // declared length is a mistyped read: refuse it before Metal can fault
        // on it instead of encoding a draw that reads the next allocation.
        // SAFETY: `index_buffer` is a live `MTLBuffer` (non-null, checked
        // above); `length` is immutable and unsigned.
        let buffer_length = unsafe { objc::msg_send_usize_0(index_buffer, objc::sel(c"length")) };
        let Some(window_bytes) = index_count.checked_mul(index_type.stride()) else {
            return Err(MetalError::InvalidArg(
                "indexed draw range overflows the host usize",
            ));
        };
        let Some(window_end) = index_buffer_offset.checked_add(window_bytes) else {
            return Err(MetalError::InvalidArg(
                "indexed draw range overflows the host usize",
            ));
        };
        if window_end > buffer_length {
            return Err(MetalError::InvalidArg(
                "indexed draw range exceeds the index buffer length",
            ));
        }
        self.ensure_encoder()?;
        // SAFETY: `self.enc` is a live render encoder, `index_buffer` is a
        // caller-provided live `MTLBuffer` (non-null, checked above), and the
        // scalar arguments match the selector's ABI.
        unsafe {
            msg_send_draw_indexed(
                self.enc,
                objc::sel(c"drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:"),
                primitive.mtl_value(),
                index_count,
                index_type.mtl_value(),
                index_buffer,
                index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            );
        }
        crate::macos::gpu_fault::note_draw(
            self.enc,
            crate::macos::gpu_fault::CapturedDraw {
                primitive: primitive.mtl_value() as u64,
                indexed: true,
                vertex_start: 0,
                vertex_count: 0,
                index_count,
                index_offset: index_buffer_offset,
                instance_count,
                base_vertex,
                base_instance,
            },
        );
        if let Some(pass) = self.state_trace.as_mut() {
            pass.note_draw_indexed(primitive);
        }
        self.note_draw_depth();
        Ok(())
    }

    /// Encodes one indexed draw exactly as the wire states it.
    ///
    /// `binding_offset` is the byte offset of index element zero (the wire
    /// `IndexBufferBinding.offset`), not the offset Metal receives: the encoder
    /// adds `first_index * width` itself and passes
    /// `indexBufferOffset = binding_offset + first_index * width`, plus the
    /// wire's `base_vertex` (negative preserved), `instance_count`,
    /// `base_instance` and `index_count`.
    ///
    /// A missing/empty index buffer, an unsupported topology, a zero instance
    /// count, an unaligned binding offset, an arithmetic overflow or a window
    /// past the buffer's `length` is a counted [`IndexedDrawRefusal`] and
    /// returns `Ok`: one refused draw never aborts the rest of the pass. A
    /// zero index count is a counted [`IndexedDrawNoOp`] and emits no encoder
    /// call, because Metal would reject it.
    ///
    /// # Safety
    ///
    /// `index_buffer` must be a live `id<MTLBuffer>` whose backing storage
    /// stays valid until the pass's command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_indexed(
        &mut self,
        topology: PrimitiveTopology,
        index_type: IndexType,
        index_buffer: *mut c_void,
        binding_offset: usize,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        base_instance: u32,
    ) -> Result<IndexedDrawOutcome, MetalError> {
        let buffer_length = if index_buffer.is_null() {
            None
        } else {
            // SAFETY: the caller guarantees a live `MTLBuffer`; `length` is
            // immutable and unsigned and creates no GPU work.
            Some(unsafe { objc::msg_send_usize_0(index_buffer, objc::sel(c"length")) })
        };
        let outcome = plan_indexed_draw(IndexedDrawRequest {
            topology,
            index_type,
            binding_offset,
            buffer_length,
            index_count,
            instance_count,
            first_index,
            base_vertex,
            base_instance,
        });
        match outcome {
            IndexedDrawOutcome::Drawn(plan) => {
                // SAFETY: the plan was validated against the live buffer's
                // length, the buffer is live for the pass, and every count is
                // the wire's own value.
                unsafe {
                    self.draw_indexed_primitives_instanced(
                        plan.primitive,
                        plan.index_count,
                        plan.index_type,
                        index_buffer,
                        plan.index_buffer_offset,
                        plan.instance_count,
                        plan.base_vertex,
                        plan.base_instance,
                    )?;
                }
            }
            IndexedDrawOutcome::NoOp { .. } | IndexedDrawOutcome::Refused { .. } => {}
        }
        note_indexed_draw_outcome(outcome);
        Ok(outcome)
    }

    /// Expands one D3D/Xbox rect list into triangles and encodes it.
    ///
    /// A rect list consumes three vertices per rectangle, `v0`, `v1`, `v2`,
    /// with the fourth corner implicit: `v3 = v0 + v2 - v1`. Each rectangle is
    /// encoded as the two triangles `[0,1,2, 0,2,3]` with `PrimitiveType::Triangle`
    /// index draws, so a rect list never degrades into a triangle-list draw
    /// with the wrong coverage.
    ///
    /// Every vertex position is read as two little-endian `f32` components at
    /// [`RECT_LIST_POSITION_OFFSET`] (the legacy position-first offset). All
    /// other bytes of each stride are copied verbatim; the synthesized fourth
    /// vertex copies `v0`'s bytes and only its position components are
    /// recomputed. `vertices` starts at the first vertex the draw reads and
    /// `vertex_start` is a further vertex offset.
    ///
    /// The expansion uses bounded shared-storage scratch (at most
    /// [`MAX_RECT_LIST_RECTS`] rectangles and [`MAX_RECT_LIST_SCRATCH_BYTES`]
    /// vertex bytes) that the command buffer retains and the encoder releases
    /// when it ends. An unusable stride or range is counted as one named
    /// [`RectListRefusal`] and encodes nothing.
    pub fn draw_rect_list(
        &mut self,
        vertices: &[u8],
        stride: usize,
        vertex_buffer_index: usize,
        vertex_start: usize,
        vertex_count: usize,
    ) -> Result<RectListOutcome, MetalError> {
        let (Some(source_start), Some(source_len)) = (
            vertex_start.checked_mul(stride),
            vertex_count.checked_mul(stride),
        ) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        let Some(source_end) = source_start.checked_add(source_len) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        let Some(source) = vertices.get(source_start..source_end) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        self.expand_rect_list(
            source,
            stride,
            vertex_buffer_index,
            vertex_count,
            None,
            RECT_LIST_POSITION_OFFSET,
            None,
            &[],
        )
    }

    /// Encodes a rect list whose vertices carry no position stream.
    ///
    /// The guest submits three vertices per rectangle and the pipeline's
    /// vertex function derives its position from `[[vertex_id]]`, so the host
    /// synthesizes the missing fourth id as an index buffer and encodes two
    /// triangles per rectangle with `drawIndexedPrimitives`. For rectangle `r`
    /// the ids are `4r+0, 4r+1, 4r+2, 4r+3` and the encoded index sequence is
    /// `4r+0, 4r+1, 4r+2, 4r+1, 4r+3, 4r+2`; Metal's `[[vertex_id]]` is the
    /// fetched index value, so the shader sees exactly the ids the guest's rect
    /// list would. `vertex_start` offsets every id (the first rectangle runs
    /// `vertex_start/3`); a `vertex_start` that is not a rectangle boundary is
    /// a named [`RectListRefusal::StartVertexNotRectAligned`].
    ///
    /// `instance_count` and `base_instance` are forwarded unchanged: an
    /// instanced vertexless rect list is legal, and the pipeline's vertex
    /// function may read `[[instance_id]]`.
    ///
    /// The index buffer lives in shared-storage scratch retained until the
    /// encoder ends (the command buffer also retains it). A list larger than
    /// [`MAX_RECT_LIST_RECTS`] or [`MAX_RECT_LIST_SCRATCH_BYTES`] is split into
    /// several encoded draws, never refused.
    pub fn draw_rect_list_vertexless(
        &mut self,
        vertex_start: usize,
        vertex_count: usize,
        instance_count: usize,
        base_instance: usize,
    ) -> Result<RectListOutcome, MetalError> {
        // This path reads no vertex positions, so any corners an earlier
        // position-stream expansion published must not be attributed to it.
        self.last_rect_list_clip = None;
        if instance_count == 0 {
            return Err(MetalError::InvalidArg(
                "draw instance count must be nonzero",
            ));
        }
        let chunks = match plan_rect_list_vertexless(vertex_start, vertex_count) {
            Ok(chunks) => chunks,
            Err(reason) => return Ok(self.refuse_rect_list(reason)),
        };
        let mut rects = 0usize;
        let mut indices = 0usize;
        for chunk in &chunks {
            let index_buffer = self.new_rect_list_scratch(chunk.bytes.len())?;
            // SAFETY: the scratch buffer is a shared-storage `MTLBuffer` with at
            // least `chunk.bytes.len()` bytes; the copy is exactly that length.
            unsafe {
                let contents =
                    objc::msg_send_ptr_0(index_buffer.as_raw(), objc::sel(c"contents"));
                if contents.is_null() {
                    return Err(MetalError::InternalError(
                        "rect-list index scratch buffer has no CPU-visible contents".to_string(),
                    ));
                }
                std::ptr::copy_nonoverlapping(
                    chunk.bytes.as_ptr(),
                    contents.cast::<u8>(),
                    chunk.bytes.len(),
                );
            }
            let index_raw = index_buffer.as_raw();
            // The encoder owns the buffer until it ends; the command buffer also
            // retains it once the draw below is encoded.
            self.rect_list_scratch.push(index_buffer);
            // SAFETY: the scratch buffer is live and retained above, holds
            // exactly `chunk.index_count` aligned indices, and the window is
            // inside its declared length.
            unsafe {
                self.draw_indexed_primitives_instanced(
                    PrimitiveType::Triangle,
                    chunk.index_count,
                    chunk.index_type,
                    index_raw,
                    0,
                    instance_count,
                    0,
                    base_instance,
                )?;
            }
            rects += chunk.rects;
            indices += chunk.index_count;
        }
        note_rect_list_vertexless_drawn(rects);
        Ok(RectListOutcome::Drawn {
            rects,
            vertices: rects * 4,
            indices,
            // There is no synthesized vertex data on this path: the shader
            // derives every position from the id the index buffer carries.
            vertex_bytes: 0,
        })
    }

    /// Expands a rect list straight out of a bound `MTLBuffer`'s CPU-visible
    /// contents.
    ///
    /// This is the shape the v3 executor can call after resolving a guest
    /// vertex buffer: a private-storage buffer, or a range outside the buffer,
    /// is a counted [`RectListRefusal`] and draws nothing.
    ///
    /// # Safety
    ///
    /// `vertex_buffer` must be a live `id<MTLBuffer>` whose backing storage
    /// stays valid until the pass's command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_rect_list_buffer(
        &mut self,
        vertex_buffer: *mut c_void,
        vertex_buffer_offset: usize,
        stride: usize,
        vertex_buffer_index: usize,
        vertex_start: usize,
        vertex_count: usize,
    ) -> Result<RectListOutcome, MetalError> {
        // SAFETY: the caller guarantees a live `MTLBuffer` exactly as for the
        // stride-carrying entry point below.
        unsafe {
            self.draw_rect_list_buffer_with_attribute_stride(
                vertex_buffer,
                vertex_buffer_offset,
                stride,
                vertex_buffer_index,
                vertex_start,
                vertex_count,
                None,
            )
        }
    }

    /// Expands a rect list and rebinds the corner slot with a draw-time stride.
    ///
    /// The expansion writes its synthesized vertices with the wire `stride` it
    /// read them from, and it always offers that pitch as the corner slot's
    /// attribute stride. Whether the rebind is actually encoded with
    /// `setVertexBuffer:offset:attributeStride:atIndex:` is decided by
    /// [`vertex_binding_selector`] against the **bound pipeline's** dynamic-slot
    /// set, not by the caller: a descriptor that installs
    /// `MTLBufferLayoutStrideDynamic` anywhere — slot 0 or any other slot —
    /// receives the pitch, and a fixed descriptor keeps the plain bind.
    ///
    /// `attribute_stride` overrides the offered pitch; `None` means "the stride
    /// the scratch was written with", which is the correct value for every
    /// caller. It exists for a caller that synthesized a different pitch.
    ///
    /// # Safety
    ///
    /// `vertex_buffer` must be a live `id<MTLBuffer>` whose backing storage
    /// stays valid until the pass's command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draw_rect_list_buffer_with_attribute_stride(
        &mut self,
        vertex_buffer: *mut c_void,
        vertex_buffer_offset: usize,
        stride: usize,
        vertex_buffer_index: usize,
        vertex_start: usize,
        vertex_count: usize,
        attribute_stride: Option<usize>,
    ) -> Result<RectListOutcome, MetalError> {
        // SAFETY: the caller's contract is forwarded unchanged.
        unsafe {
            self.draw_rect_list_buffer_with_layout(
                vertex_buffer,
                vertex_buffer_offset,
                stride,
                vertex_buffer_index,
                vertex_start,
                vertex_count,
                attribute_stride,
                RECT_LIST_POSITION_OFFSET,
                None,
                &[],
            )
        }
    }

    /// Expands a rect list whose position starts at `position_offset` bytes.
    ///
    /// `position_offset` is the byte the installed descriptor fetches the
    /// position from inside one vertex record, and `position_format` is the
    /// width it fetches (`float2`, `half2`, `short2`, `short_norm2`, ...). The
    /// three guest corners are copied verbatim. Float-register attributes in
    /// this stream also need the fourth corner synthesized in their own
    /// formats so interpolation continues across the rectangle's diagonal.
    ///
    /// # Safety
    ///
    /// As [`Self::draw_rect_list_buffer_with_attribute_stride`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn draw_rect_list_buffer_with_layout(
        &mut self,
        vertex_buffer: *mut c_void,
        vertex_buffer_offset: usize,
        stride: usize,
        vertex_buffer_index: usize,
        vertex_start: usize,
        vertex_count: usize,
        attribute_stride: Option<usize>,
        position_offset: usize,
        position_format: Option<VertexFormat>,
        corner_attributes: &[VertexAttribute],
    ) -> Result<RectListOutcome, MetalError> {
        if vertex_buffer.is_null() {
            return Ok(self.refuse_rect_list(RectListRefusal::BufferNotCpuReadable));
        }
        // SAFETY: caller guarantees a live `MTLBuffer`; `contents` is null for
        // private storage, which is the CPU-readability test this path names.
        let contents = unsafe { objc::msg_send_ptr_0(vertex_buffer, objc::sel(c"contents")) };
        if contents.is_null() {
            return Ok(self.refuse_rect_list(RectListRefusal::BufferNotCpuReadable));
        }
        // SAFETY: a live `MTLBuffer`; `length` is immutable and unsigned.
        let length = unsafe { objc::msg_send_usize_0(vertex_buffer, objc::sel(c"length")) };
        let (Some(start), Some(len)) = (
            vertex_start
                .checked_mul(stride)
                .and_then(|offset| vertex_buffer_offset.checked_add(offset)),
            vertex_count.checked_mul(stride),
        ) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        let Some(end) = start.checked_add(len) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        if end > length {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        }
        // SAFETY: `contents` spans `length` readable bytes and `start..end` is
        // inside that span, as checked above.
        let source = unsafe { std::slice::from_raw_parts(contents.cast::<u8>().add(start), len) };
        self.expand_rect_list(
            source,
            stride,
            vertex_buffer_index,
            vertex_count,
            attribute_stride,
            position_offset,
            position_format,
            corner_attributes,
        )
    }

    /// Records one named rect-list refusal without encoding any GPU work.
    fn refuse_rect_list(&self, reason: RectListRefusal) -> RectListOutcome {
        note_rect_list_refusal(reason);
        RectListOutcome::Refused { reason }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_rect_list(
        &mut self,
        source: &[u8],
        stride: usize,
        vertex_buffer_index: usize,
        vertex_count: usize,
        attribute_stride: Option<usize>,
        position_offset: usize,
        position_format: Option<VertexFormat>,
        corner_attributes: &[VertexAttribute],
    ) -> Result<RectListOutcome, MetalError> {
        if stride == 0 {
            return Ok(self.refuse_rect_list(RectListRefusal::ZeroStride));
        }
        let position_bytes = rect_list_position_bytes(position_format);
        let Some(minimum) = position_offset.checked_add(position_bytes) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        if stride < minimum {
            return Ok(self.refuse_rect_list(RectListRefusal::StrideTooSmall));
        }
        if vertex_count < 3 || !vertex_count.is_multiple_of(3) {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexCountNotRectMultiple));
        }
        let Some(source_len) = vertex_count.checked_mul(stride) else {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        };
        if source.len() < source_len {
            return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
        }
        let rects = vertex_count / 3;
        if rects > MAX_RECT_LIST_RECTS {
            return Ok(self.refuse_rect_list(RectListRefusal::ScratchLimit));
        }
        let (Some(expanded_len), Some(index_len)) = (
            rects
                .checked_mul(4)
                .and_then(|vertices| vertices.checked_mul(stride)),
            rects
                .checked_mul(6)
                .and_then(|indices| indices.checked_mul(2)),
        ) else {
            return Ok(self.refuse_rect_list(RectListRefusal::ScratchLimit));
        };
        if expanded_len > MAX_RECT_LIST_SCRATCH_BYTES {
            return Ok(self.refuse_rect_list(RectListRefusal::ScratchLimit));
        }

        let mut expanded = vec![0u8; expanded_len];
        for rect in 0..rects {
            let source_at = rect * 3 * stride;
            let three = &source[source_at..source_at + 3 * stride];
            let dest_at = rect * 4 * stride;
            expanded[dest_at..dest_at + stride].copy_from_slice(&three[..stride]);
            expanded[dest_at + stride..dest_at + 2 * stride]
                .copy_from_slice(&three[stride..2 * stride]);
            expanded[dest_at + 2 * stride..dest_at + 3 * stride]
                .copy_from_slice(&three[2 * stride..3 * stride]);
            let (Some(p0), Some(p1), Some(p2)) = (
                read_rect_list_position(&three[..stride], position_offset, position_format),
                read_rect_list_position(
                    &three[stride..2 * stride],
                    position_offset,
                    position_format,
                ),
                read_rect_list_position(
                    &three[2 * stride..3 * stride],
                    position_offset,
                    position_format,
                ),
            ) else {
                return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
            };
            let p3 = [p0[0] + p2[0] - p1[0], p0[1] + p2[1] - p1[1]];
            let fourth = dest_at + 3 * stride;
            expanded[fourth..fourth + stride].copy_from_slice(&three[..stride]);
            if !write_rect_list_position(
                &mut expanded[fourth..fourth + stride],
                position_offset,
                position_format,
                p3,
            ) {
                return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
            }
            let position_end = position_offset + position_bytes;
            for attribute in corner_attributes {
                let offset = attribute.offset as usize;
                let format = attribute.format;
                if offset + format.byte_size() as usize > stride {
                    return Ok(self.refuse_rect_list(RectListRefusal::VertexRangeUnreadable));
                }
                let width = usize::from(format.component_size());
                for component in 0..usize::from(format.components()) {
                    let at = offset + component * width;
                    if at < position_end && at + width > position_offset {
                        continue;
                    }
                    let a = &three[at..at + width];
                    let b = &three[stride + at..stride + at + width];
                    let c = &three[2 * stride + at..2 * stride + at + width];
                    if b == c {
                        continue;
                    }
                    let p3 = decode_position_component(format, a)
                        + (decode_position_component(format, c)
                            - decode_position_component(format, b));
                    expanded[fourth + at..fourth + at + width]
                        .copy_from_slice(&encode_position_component(format, p3));
                }
            }
            // The corners of the first rectangle are exactly the clip-space
            // positions vertex ids 0..4 of this draw are fed, so publishing them
            // is a measurement of what the expansion wrote, not a re-derivation.
            if rect == 0 {
                self.last_rect_list_clip = Some([p0, p1, p2, p3]);
            }
        }

        let mut indices = Vec::with_capacity(index_len);
        for rect in 0..rects {
            let base = u16::try_from(rect * 4).expect("rect vertices stay below u16");
            for offset in [0u16, 1, 2, 0, 2, 3] {
                indices.extend_from_slice(&(base + offset).to_le_bytes());
            }
        }

        let vertex_buffer = self.new_rect_list_scratch(expanded_len)?;
        let index_buffer = self.new_rect_list_scratch(index_len)?;
        // SAFETY: both scratch buffers are shared-storage `MTLBuffer`s with at
        // least the lengths written below; `expanded`/`indices` are exactly
        // those lengths.
        unsafe {
            let vertex_contents =
                objc::msg_send_ptr_0(vertex_buffer.as_raw(), objc::sel(c"contents"));
            let index_contents =
                objc::msg_send_ptr_0(index_buffer.as_raw(), objc::sel(c"contents"));
            if vertex_contents.is_null() || index_contents.is_null() {
                return Err(MetalError::InternalError(
                    "rect-list scratch buffer has no CPU-visible contents".to_string(),
                ));
            }
            std::ptr::copy_nonoverlapping(
                expanded.as_ptr(),
                vertex_contents.cast::<u8>(),
                expanded_len,
            );
            std::ptr::copy_nonoverlapping(indices.as_ptr(), index_contents.cast::<u8>(), index_len);
        }

        let vertex_raw = vertex_buffer.as_raw();
        let index_raw = index_buffer.as_raw();
        let index_count = rects * 6;
        // The encoder owns both buffers until it ends; the command buffer also
        // retains them once the draw below is encoded.
        self.rect_list_scratch.push(vertex_buffer);
        self.rect_list_scratch.push(index_buffer);
        // SAFETY: both scratch buffers are live and retained above, the index
        // buffer holds `index_count` aligned `u16` values, and the vertex
        // buffer holds `rects * 4` stride-sized vertices.
        unsafe {
            // The pitch the scratch was written with is offered unconditionally;
            // `bind_vertex_stream` decides whether the descriptor needs it or
            // already carries it, and refuses a dynamic slot that has none.
            let attribute_stride = attribute_stride.unwrap_or(stride);
            self.set_vertex_buffer_attribute_stride(
                vertex_raw,
                0,
                attribute_stride,
                vertex_buffer_index,
            )?;
            self.draw_indexed_primitives_instanced(
                PrimitiveType::Triangle,
                index_count,
                IndexType::Uint16,
                index_raw,
                0,
                1,
                0,
                0,
            )?;
        }
        note_rect_list_drawn(rects);
        Ok(RectListOutcome::Drawn {
            rects,
            vertices: rects * 4,
            indices: index_count,
            vertex_bytes: expanded_len,
        })
    }

    /// Allocates one shared-storage `MTLBuffer` for rect-list scratch.
    fn new_rect_list_scratch(&self, len: usize) -> Result<ObjcObject, MetalError> {
        debug_assert!(len > 0);
        // SAFETY: `device` is a valid `MTLDevice`; storage mode `0` is shared,
        // `len` is nonzero, and the result is retained (+1).
        let raw = unsafe { objc::msg_send_new_buffer(self.transport.device_raw(), len, 0) };
        ObjcObject::from_retained(raw).ok_or_else(|| {
            MetalError::InternalError(
                "rect-list scratch MTLBuffer allocation returned null".to_string(),
            )
        })
    }

    /// Closes the encoder, commits the command buffer and waits for completion.
    ///
    /// GPU faults are returned as [`MetalError::InternalError`] with Metal's
    /// command-buffer diagnostic. No pixels are read back here.
    pub fn finish(mut self) -> Result<(), MetalError> {
        self.ensure_encoder()?;
        let cb = self.cb;
        let enc = self.enc;
        // SAFETY: `enc` is a live render encoder that has not been ended yet.
        unsafe { objc::msg_send_void_0(enc, objc::sel(c"endEncoding")) };
        self.ended = true;
        // The bounded attachment sample must be appended before the commit.
        self.finish_state_trace();
        // SAFETY: `cb` is a live command buffer with every encoder closed.
        unsafe {
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
            objc::msg_send_void_0(cb, objc::sel(c"waitUntilCompleted"));
        }
        // SAFETY: `cb` completed via `waitUntilCompleted`.
        let status = unsafe { objc::msg_send_usize_0(cb, objc::sel(c"status")) };
        // The GPU is done with every encoded draw, so the rect-list scratch
        // can be released now (the command buffer also retains it).
        self.rect_list_scratch.clear();
        if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
            // SAFETY: `[cb error]` returns null or an autoreleased `NSError *`.
            let error_raw = unsafe { objc::msg_send_id_0(cb, objc::sel(c"error")) };
            // SAFETY: `error_raw` is null or a valid `NSError *`.
            let message = unsafe { objc::nserror_message(error_raw) };
            return Err(MetalError::InternalError(format!(
                "Metal render command buffer failed (status={status}): {message}"
            )));
        }
        Ok(())
    }

    /// Creates the pipe (command buffer, pass descriptor, render encoder) on
    /// first use.
    fn ensure_encoder(&mut self) -> Result<(), MetalError> {
        if !self.enc.is_null() {
            return Ok(());
        }
        let pool = AutoreleasePool::new();
        let cb = match self.command_buffer {
            Some(command_buffer) => command_buffer,
            None => {
                // SAFETY: `queue` is a valid `MTLCommandQueue`; the returned
                // command buffer is autoreleased and stays alive for `pool`.
                // The fault recorder labels it only while armed.
                crate::macos::gpu_fault::create_command_buffer(
                    self.transport.queue_raw(),
                    "transport",
                    crate::macos::gpu_fault::SiteKind::Render,
                    0,
                    0,
                )
            }
        };
        if cb.is_null() {
            return Err(MetalError::InternalError(
                "MTLCommandQueue.commandBuffer returned null".to_string(),
            ));
        }
        let descriptor = match self.descriptor {
            Some(descriptor) => descriptor,
            None => {
                let pass = self.pass.ok_or(MetalError::InternalError(
                    "render encoder has neither a descriptor nor a pass".to_string(),
                ))?;
                build_render_pass_descriptor(pass)?
            }
        };
        // A registered surface's colour is the only copy a present can show, so
        // a `DontCare` store there is a proven drop, not a transient hint. The
        // promotion runs before the encoder reads the descriptor, so both the
        // encoder and the landing row see `Store`.
        if self.trace_attachment == "swapchain" && promote_surface_color_store(descriptor) {
            state_trace::note_surface_store_promoted();
        }
        // SAFETY: `cb` is a live uncommitted command buffer and `descriptor`
        // is a live `MTLRenderPassDescriptor` in this pool.
        let enc = crate::macos::gpu_fault::begin_render_encoder(cb, descriptor, self.encoder_index, 0);
        if enc.is_null() {
            return Err(MetalError::InternalError(
                "MTLCommandBuffer.renderCommandEncoderWithDescriptor returned null".to_string(),
            ));
        }

        let (width, height) = self.extent;
        let viewport = MTLViewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: f64::from(width),
            height: f64::from(height),
            znear: 0.0,
            zfar: 1.0,
        };
        let scissor = MTLScissorRect {
            x: 0,
            y: 0,
            width: width as usize,
            height: height as usize,
        };
        // SAFETY: `enc` is a live render encoder, the optional pipeline state
        // and depth state are live Metal objects, and the default
        // viewport/scissor cover the attachment extent.
        unsafe {
            if let Some(pipeline) = self.pipeline {
                objc::msg_send_void_1(
                    enc,
                    objc::sel(c"setRenderPipelineState:"),
                    pipeline.state.as_raw(),
                );
                if let Some(depth_state) = pipeline.depth_state_raw() {
                    objc::msg_send_void_1(enc, objc::sel(c"setDepthStencilState:"), depth_state);
                }
            }
            msg_send_void_viewport(enc, objc::sel(c"setViewport:"), viewport);
            msg_send_void_scissor(enc, objc::sel(c"setScissorRect:"), scissor);
        }

        self.pool = Some(pool);
        self.cb = cb;
        self.enc = enc;
        if crate::macos::trace::enabled() {
            // The descriptor is the only place a v3 pass's attachment shape is
            // visible to the encoder; a legacy pass already knows it.
            if let Some(info) = read_pass_info(descriptor) {
                self.depth_attachment = info.depth_attachment;
                self.trace_target = info.sample.map(|sample| sample.texture as usize);
            }
            // A legacy encoder binds its pipeline's depth state right above.
            if let Some(pipeline) = self.pipeline
                && let Some(depth_state) = pipeline.depth_state_raw()
            {
                self.note_depth_test(depth_state, false);
            }
        }
        if state_trace::enabled() || self.framegraph {
            // The descriptor is the only place a v3 pass's load/store and
            // attachment formats are visible to the encoder.
            self.state_trace = read_pass_info(descriptor)
                .and_then(|info| state_trace::begin_with_attachment(info, self.trace_attachment));
            if let Some(pass) = self.state_trace.as_mut() {
                if let Some(pipeline) = self.pipeline {
                    pass.note_landing_pipeline(state_trace::pipeline_landing_for(
                        pipeline.state_raw(),
                    ));
                    if pipeline.depth_state_raw().is_some() {
                        // The legacy encoder binds the pipeline's own depth state here.
                        pass.note_depth(state_trace::DepthBind::Explicit);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for RenderEncoder<'_> {
    fn drop(&mut self) {
        // `end_encoding` also publishes the pass's bounded state record, so an
        // abandoned encoder does not silently lose its trace entry.
        self.end_encoding();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferStage {
    Vertex,
    Fragment,
    Mesh,
    Object,
}

/// Builds an autoreleased `MTLRenderPassDescriptor` for `pass`.
///
/// The descriptor's `renderTargetWidth`/`renderTargetHeight` are the minimum
/// extent over the colour and depth attachments. D3D12 lets the depth plane be
/// a different size while the viewport/scissor defines the pass area; Metal
/// expresses the same pair with an explicit render-target extent, so a
/// mismatched pass is admitted at the intersection and counted by
/// [`pass_extent_mismatch_count`].
fn build_render_pass_descriptor(pass: &RenderPass) -> Result<objc::Id, MetalError> {
    let color_extent = (pass.color.target.width, pass.color.target.height);
    let mut width = color_extent.0;
    let mut height = color_extent.1;
    let mut mismatched = false;
    let mut depth_extent = color_extent;
    if let Some(depth) = &pass.depth {
        depth_extent = (depth.target.width, depth.target.height);
        mismatched = depth_extent != color_extent;
        width = width.min(depth_extent.0);
        height = height.min(depth_extent.1);
    }
    // Metal requires a nonzero render-target extent; a zero attachment cannot
    // produce a pass area, so it stays a named refusal instead of a silent
    // clamp.
    if width == 0 || height == 0 {
        return Err(MetalError::InvalidArg(
            "render pass extent must be non-zero",
        ));
    }

    let cls = objc::class(c"MTLRenderPassDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class factory and the returned descriptor
    // is autoreleased into the caller's active pool.
    let descriptor = unsafe { objc::msg_send_id_0(cls, objc::sel(c"renderPassDescriptor")) };
    if descriptor.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor creation returned null".to_string(),
        ));
    }

    // SAFETY: `descriptor` is a live render pass descriptor.
    let colors = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if colors.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor.colorAttachments is nil".to_string(),
        ));
    }
    // SAFETY: `colors` is the colour attachment array and index 0 exists.
    let color = unsafe { msg_send_id_usize(colors, objc::sel(c"objectAtIndexedSubscript:"), 0) };
    if color.is_null() {
        return Err(MetalError::InternalError(
            "colour attachment descriptor at index 0 is nil".to_string(),
        ));
    }
    configure_color_attachment(color, &pass.color);

    if let Some(depth) = &pass.depth {
        // SAFETY: `descriptor` is a live render pass descriptor.
        let depth_attachment =
            unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"depthAttachment")) };
        if depth_attachment.is_null() {
            return Err(MetalError::InternalError(
                "MTLRenderPassDescriptor.depthAttachment is nil".to_string(),
            ));
        }
        configure_depth_attachment(depth_attachment, depth);
    }

    // SAFETY: `descriptor` is a live render pass descriptor and both extents
    // are nonzero `NSUInteger` values no larger than every bound attachment.
    unsafe {
        msg_send_void_usize(
            descriptor,
            objc::sel(c"setRenderTargetWidth:"),
            width as usize,
        );
        msg_send_void_usize(
            descriptor,
            objc::sel(c"setRenderTargetHeight:"),
            height as usize,
        );
    }
    if mismatched {
        note_pass_extent_mismatch(width, height, color_extent, depth_extent);
    }

    Ok(descriptor)
}

/// Applies texture/load/store/clear state to an `MTLRenderPassColorAttachmentDescriptor`.
fn configure_color_attachment(raw: objc::Id, attachment: &RenderAttachment) {
    let clear = MTLClearColor {
        red: attachment.clear_color[0],
        green: attachment.clear_color[1],
        blue: attachment.clear_color[2],
        alpha: attachment.clear_color[3],
    };
    // SAFETY: `raw` is a live colour attachment descriptor, the texture is a
    // retained render target, and the selectors take the documented value types.
    unsafe {
        objc::msg_send_void_1(raw, objc::sel(c"setTexture:"), attachment.target.as_raw());
        msg_send_void_usize(
            raw,
            objc::sel(c"setLoadAction:"),
            attachment.load_action.mtl_value(),
        );
        msg_send_void_usize(
            raw,
            objc::sel(c"setStoreAction:"),
            attachment.store_action.mtl_value(),
        );
        msg_send_void_clear_color(raw, objc::sel(c"setClearColor:"), clear);
    }
}

/// Reads the attachment state a live `MTLRenderPassDescriptor` encodes with.
///
/// This is the only view [`RenderEncoder`] has of a v3 pass's attachments: the
/// descriptor is built in the device layer, so formats, load/store actions and
/// the depth attachment are read back from the object instead of plumbed
/// through every call. `None` only when the descriptor has no attachment array.
fn read_pass_info(descriptor: objc::Id) -> Option<state_trace::PassInfo> {
    // SAFETY: `descriptor` is a live `MTLRenderPassDescriptor`.
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return None;
    }
    let mut color_attachments = 0u32;
    let mut color_format = None;
    let mut color_load = 0usize;
    let mut color_store = 0usize;
    let mut sample = None;
    let mut resolve = None;
    let mut color_targets = [None; state_trace::MAX_LANDED_ATTACHMENTS];
    let mut landing = [state_trace::LandingTarget::default(); state_trace::MAX_LANDED_ATTACHMENTS];
    for index in 0..MAX_COLOR_ATTACHMENTS {
        // SAFETY: `attachments` is the colour attachment array and `index` is
        // below the declared 1..=8 limit.
        let attachment = unsafe {
            msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), index)
        };
        if attachment.is_null() {
            break;
        }
        // SAFETY: `attachment` is a live render pass attachment descriptor.
        let texture = unsafe { objc::msg_send_id_0(attachment, objc::sel(c"texture")) };
        if texture.is_null() {
            break;
        }
        // SAFETY: every getter below returns a documented `NSUInteger` field of
        // a live attachment descriptor or texture.
        unsafe {
            let load = objc::msg_send_usize_0(attachment, objc::sel(c"loadAction"));
            let store = objc::msg_send_usize_0(attachment, objc::sel(c"storeAction"));
            let format = objc::msg_send_usize_0(texture, objc::sel(c"pixelFormat"));
            let width = objc::msg_send_usize_0(texture, objc::sel(c"width")) as u32;
            let height = objc::msg_send_usize_0(texture, objc::sel(c"height")) as u32;
            if let Some(slot) = landing.get_mut(index) {
                *slot = state_trace::LandingTarget {
                    index: u8::try_from(index).unwrap_or(u8::MAX),
                    format,
                    width,
                    height,
                    load,
                    store,
                    bound: true,
                };
            }
            let level = objc::msg_send_usize_0(attachment, objc::sel(c"level"));
            let slice = objc::msg_send_usize_0(attachment, objc::sel(c"slice"));
            if let Some(slot) = color_targets.get_mut(index) {
                *slot = Some(state_trace::SampleTarget::of(
                    texture, width, height, level, slice,
                ));
            }
            if index == 0 {
                let parsed = PixelFormat::from_mtl_pixel_format(format);
                color_format = parsed;
                color_load = load;
                color_store = store;
                if let Some(parsed) = parsed
                    && parsed.is_color()
                {
                    // Cycle 31: the sample addresses the subresource the pass
                    // rendered into, not level 0 slice 0, and carries the
                    // texture's sample count so a multisampled attachment is
                    // never read as single-sample storage.
                    sample = color_targets[0];
                    let resolved = objc::msg_send_id_0(attachment, objc::sel(c"resolveTexture"));
                    if !resolved.is_null() {
                        let rwidth = objc::msg_send_usize_0(resolved, objc::sel(c"width")) as u32;
                        let rheight = objc::msg_send_usize_0(resolved, objc::sel(c"height")) as u32;
                        let rlevel = objc::msg_send_usize_0(attachment, objc::sel(c"resolveLevel"));
                        let rslice = objc::msg_send_usize_0(attachment, objc::sel(c"resolveSlice"));
                        resolve = Some(state_trace::SampleTarget::of(
                            resolved, rwidth, rheight, rlevel, rslice,
                        ));
                    }
                }
            }
        }
        color_attachments += 1;
    }
    let mut depth_attachment = false;
    let mut depth_load = 0usize;
    let mut depth_format = 0usize;
    let mut depth_target = None;
    // SAFETY: `descriptor` is a live render pass descriptor.
    let depth = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"depthAttachment")) };
    if !depth.is_null() {
        // SAFETY: `depth` is a live depth attachment descriptor.
        let texture = unsafe { objc::msg_send_id_0(depth, objc::sel(c"texture")) };
        if !texture.is_null() {
            depth_attachment = true;
            // SAFETY: every getter returns a documented `NSUInteger` field.
            unsafe {
                depth_load = objc::msg_send_usize_0(depth, objc::sel(c"loadAction"));
                depth_format = objc::msg_send_usize_0(texture, objc::sel(c"pixelFormat"));
                let width = objc::msg_send_usize_0(texture, objc::sel(c"width")) as u32;
                let height = objc::msg_send_usize_0(texture, objc::sel(c"height")) as u32;
                let level = objc::msg_send_usize_0(depth, objc::sel(c"level"));
                let slice = objc::msg_send_usize_0(depth, objc::sel(c"slice"));
                depth_target = Some(state_trace::SampleTarget::of(
                    texture, width, height, level, slice,
                ));
            }
        }
    }
    Some(state_trace::PassInfo {
        color_attachments,
        color_format,
        color_load,
        color_store,
        depth_attachment,
        depth_load,
        depth_format,
        sample,
        resolve,
        color_targets,
        depth_target,
        landing,
    })
}

/// Promotes colour attachment 0's `DontCare` store to `Store`.
///
/// A `DontCare` store discards the pass's colour at `endEncoding`. For an
/// offscreen transient that is the guest's declared intent, but for a texture
/// registered as the presented surface it discards the only colour the window
/// could show: the surface then presents undefined bytes while the draws did
/// write the attachment. The v3 executor names such a pass `swapchain`; this
/// is the bounded repair for that case. Returns whether it changed anything.
fn promote_surface_color_store(descriptor: objc::Id) -> bool {
    // SAFETY: `descriptor` is a live `MTLRenderPassDescriptor`.
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return false;
    }
    // SAFETY: index 0 always exists in the colour attachment array.
    let attachment = unsafe {
        msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), 0)
    };
    if attachment.is_null() {
        return false;
    }
    // SAFETY: `attachment` is a live colour attachment descriptor.
    let store = unsafe { objc::msg_send_usize_0(attachment, objc::sel(c"storeAction")) };
    if store != MTL_STORE_ACTION_DONT_CARE {
        return false;
    }
    // SAFETY: the same live descriptor; `MTLStoreAction` is an `NSUInteger`.
    unsafe {
        msg_send_void_usize(
            attachment,
            objc::sel(c"setStoreAction:"),
            MTL_STORE_ACTION_STORE,
        );
    }
    true
}

/// Applies texture/load/store/clear state to an `MTLRenderPassDepthAttachmentDescriptor`.
fn configure_depth_attachment(raw: objc::Id, attachment: &RenderAttachment) {
    let (effective_load, promoted) =
        state_trace::resolve_depth_load(attachment.target.as_raw(), attachment.load_action);
    // SAFETY: `raw` is a live depth attachment descriptor, the texture is a
    // retained depth render target, and the selectors take documented values.
    unsafe {
        objc::msg_send_void_1(raw, objc::sel(c"setTexture:"), attachment.target.as_raw());
        msg_send_void_usize(
            raw,
            objc::sel(c"setLoadAction:"),
            effective_load.mtl_value(),
        );
        msg_send_void_usize(
            raw,
            objc::sel(c"setStoreAction:"),
            attachment.store_action.mtl_value(),
        );
        msg_send_void_f64(
            raw,
            objc::sel(c"setClearDepth:"),
            if promoted {
                1.0
            } else {
                attachment.clear_depth
            },
        );
    }
    if attachment.store_action == StoreAction::Store {
        state_trace::note_attachment_defined(attachment.target.as_raw());
    }
}

/// One already-resolved colour attachment of a v3 render pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawColorAttachment {
    /// Live `id<MTLTexture>` held by the attachment registry.
    pub texture: objc::Id,
    /// Load action applied at pass start.
    pub load: LoadAction,
    /// Store action applied at pass end.
    pub store: StoreAction,
    /// Clear colour used with [`LoadAction::Clear`].
    pub clear_color: [f64; 4],
    /// Mip level rendered into.
    pub level: usize,
    /// Array slice rendered into.
    pub slice: usize,
}

/// One already-resolved depth/stencil attachment of a v3 render pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawDepthAttachment {
    /// Live `id<MTLTexture>` held by the attachment registry.
    pub texture: objc::Id,
    /// Whether the texture carries a stencil plane.
    pub has_stencil: bool,
    /// Load action applied to depth at pass start.
    pub depth_load: LoadAction,
    /// Store action applied to depth at pass end.
    pub depth_store: StoreAction,
    /// Clear depth used with [`LoadAction::Clear`].
    pub clear_depth: f64,
    /// Load action applied to stencil at pass start.
    pub stencil_load: LoadAction,
    /// Store action applied to stencil at pass end.
    pub stencil_store: StoreAction,
    /// Clear stencil used with [`LoadAction::Clear`].
    pub clear_stencil: u32,
    /// Mip level rendered into.
    pub level: usize,
    /// Array slice rendered into.
    pub slice: usize,
}

/// Builds an autoreleased `MTLRenderPassDescriptor` from resolved attachments.
///
/// This is the v3 encoding path: every texture handle, level, slice and extent
/// was validated against the registry before this call, so the descriptor is
/// pure CPU object configuration. `render_width`/`render_height` are the minimum
/// extent over the bound attachments; Metal needs them explicitly when the
/// depth plane and the colour planes differ, because the pass area is then the
/// intersection rather than any single attachment's extent.
pub(crate) fn build_mrt_render_pass_descriptor(
    colors: &[RawColorAttachment],
    depth: Option<&RawDepthAttachment>,
    render_width: u32,
    render_height: u32,
) -> Result<objc::Id, MetalError> {
    // A depth-only pass (shadow map, Z pre-pass) has zero colour attachments
    // and one depth/stencil attachment; Metal rejects a pass with neither.
    if colors.len() > MAX_COLOR_ATTACHMENTS || (colors.is_empty() && depth.is_none()) {
        return Err(MetalError::InvalidArg(
            "render pass needs 0..=8 colour attachments and, without any, a depth attachment",
        ));
    }
    // Metal requires a nonzero render-target extent. The callers compute the
    // minimum over every attachment, so a zero here means an attachment with no
    // area at all: a named refusal, never a silent clamp.
    if render_width == 0 || render_height == 0 {
        return Err(MetalError::InvalidArg(
            "render pass extent must be non-zero",
        ));
    }
    let cls = objc::class(c"MTLRenderPassDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class factory and the returned descriptor
    // is autoreleased into the caller's active pool.
    let descriptor = unsafe { objc::msg_send_id_0(cls, objc::sel(c"renderPassDescriptor")) };
    if descriptor.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor creation returned null".to_string(),
        ));
    }
    // SAFETY: `descriptor` is a live render pass descriptor.
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return Err(MetalError::InternalError(
            "MTLRenderPassDescriptor.colorAttachments is nil".to_string(),
        ));
    }
    for (index, attachment) in colors.iter().enumerate() {
        // SAFETY: `attachments` is the colour attachment array and `index` is
        // below the declared 1..=8 limit.
        let raw = unsafe {
            msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), index)
        };
        if raw.is_null() {
            return Err(MetalError::InternalError(
                "colour attachment descriptor is nil".to_string(),
            ));
        }
        let clear = MTLClearColor {
            red: attachment.clear_color[0],
            green: attachment.clear_color[1],
            blue: attachment.clear_color[2],
            alpha: attachment.clear_color[3],
        };
        // SAFETY: `raw` is a live colour attachment descriptor, `texture` is a
        // live retained texture, and the values are documented encodings.
        unsafe {
            objc::msg_send_void_1(raw, objc::sel(c"setTexture:"), attachment.texture);
            msg_send_void_usize(raw, objc::sel(c"setLevel:"), attachment.level);
            msg_send_void_usize(raw, objc::sel(c"setSlice:"), attachment.slice);
            msg_send_void_usize(
                raw,
                objc::sel(c"setLoadAction:"),
                attachment.load.mtl_value(),
            );
            msg_send_void_usize(
                raw,
                objc::sel(c"setStoreAction:"),
                attachment.store.mtl_value(),
            );
            msg_send_void_clear_color(raw, objc::sel(c"setClearColor:"), clear);
        }
    }

    if let Some(depth) = depth {
        // SAFETY: `descriptor` is a live render pass descriptor.
        let depth_attachment =
            unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"depthAttachment")) };
        if depth_attachment.is_null() {
            return Err(MetalError::InternalError(
                "MTLRenderPassDescriptor.depthAttachment is nil".to_string(),
            ));
        }
        // SAFETY: `depth_attachment` is a live depth attachment descriptor.
        let (effective_load, promoted) =
            state_trace::resolve_depth_load(depth.texture, depth.depth_load);
        unsafe {
            objc::msg_send_void_1(depth_attachment, objc::sel(c"setTexture:"), depth.texture);
            msg_send_void_usize(depth_attachment, objc::sel(c"setLevel:"), depth.level);
            msg_send_void_usize(depth_attachment, objc::sel(c"setSlice:"), depth.slice);
            msg_send_void_usize(
                depth_attachment,
                objc::sel(c"setLoadAction:"),
                effective_load.mtl_value(),
            );
            msg_send_void_usize(
                depth_attachment,
                objc::sel(c"setStoreAction:"),
                depth.depth_store.mtl_value(),
            );
            // A promoted load starts a defined far plane: 1.0 is the only
            // clear that cannot reject a fragment with z in [0, 1].
            msg_send_void_f64(
                depth_attachment,
                objc::sel(c"setClearDepth:"),
                if promoted { 1.0 } else { depth.clear_depth },
            );
        }
        if depth.depth_store == StoreAction::Store {
            state_trace::note_attachment_defined(depth.texture);
        }
        if depth.has_stencil {
            // SAFETY: `descriptor` is a live render pass descriptor.
            let stencil_attachment =
                unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"stencilAttachment")) };
            if stencil_attachment.is_null() {
                return Err(MetalError::InternalError(
                    "MTLRenderPassDescriptor.stencilAttachment is nil".to_string(),
                ));
            }
            // SAFETY: `stencil_attachment` is a live stencil attachment
            // descriptor and `clear_stencil` is a `uint32_t` value.
            unsafe {
                objc::msg_send_void_1(stencil_attachment, objc::sel(c"setTexture:"), depth.texture);
                msg_send_void_usize(stencil_attachment, objc::sel(c"setLevel:"), depth.level);
                msg_send_void_usize(stencil_attachment, objc::sel(c"setSlice:"), depth.slice);
                msg_send_void_usize(
                    stencil_attachment,
                    objc::sel(c"setLoadAction:"),
                    depth.stencil_load.mtl_value(),
                );
                msg_send_void_usize(
                    stencil_attachment,
                    objc::sel(c"setStoreAction:"),
                    depth.stencil_store.mtl_value(),
                );
                msg_send_void_u32(
                    stencil_attachment,
                    objc::sel(c"setClearStencil:"),
                    depth.clear_stencil,
                );
            }
        }
    }

    // SAFETY: `descriptor` is a live render pass descriptor and both extents
    // are nonzero `NSUInteger` values no larger than every bound attachment.
    unsafe {
        msg_send_void_usize(
            descriptor,
            objc::sel(c"setRenderTargetWidth:"),
            render_width as usize,
        );
        msg_send_void_usize(
            descriptor,
            objc::sel(c"setRenderTargetHeight:"),
            render_height as usize,
        );
    }

    Ok(descriptor)
}

/// Creates an autoreleased `MTLTextureDescriptor` for a non-mipmapped 2D texture.
fn texture_2d_descriptor(
    pixel_format: usize,
    width: usize,
    height: usize,
) -> Result<objc::Id, MetalError> {
    let cls = objc::class(c"MTLTextureDescriptor");
    if cls.is_null() {
        return Err(MetalError::InternalError(
            "MTLTextureDescriptor class unavailable".to_string(),
        ));
    }
    // SAFETY: `cls` is the documented class factory and `mipmapped` receives
    // `NO` as a `BOOL` byte.
    let descriptor = unsafe {
        msg_send_id_texture_descriptor(
            cls,
            objc::sel(c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            pixel_format,
            width,
            height,
            0,
        )
    };
    if descriptor.is_null() {
        return Err(MetalError::InternalError(
            "MTLTextureDescriptor creation returned null".to_string(),
        ));
    }
    Ok(descriptor)
}

/// Result of the Cycle 82 render-buffer window probe.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct BufferWindowProbe {
    /// True when the three valid bindings (fragment, vertex, argument) encoded.
    pub valid_bind_accepted: bool,
    /// Named refusal of the deliberately out-of-range offset, if it was caught.
    pub refusal: Option<&'static str>,
    /// True when a real draw encoded and its command buffer completed.
    pub draw_completed: bool,
}

/// Drives the production `RenderEncoder` bind/draw path on a real device.
///
/// This is the Cycle 82 hardware seam: it binds a 64-byte allocation at offset
/// 0 for the fragment and vertex stages, binds the same allocation as an
/// argument buffer, refuses a 68-byte offset, then encodes and completes a
/// real triangle. The recorder must capture all three accepted bindings and
/// the draw ranges, and the out-of-range bind must be a named refusal instead
/// of a page fault. No deliberately invalid command ever reaches Metal, so
/// this is safe with `MTL_DEBUG_LAYER=1`.
#[doc(hidden)]
pub fn run_buffer_window_probe() -> Option<BufferWindowProbe> {
    const PROBE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut c82_vertex(uint vid [[vertex_id]]) {
    VOut out;
    float x = (vid == 1) ? 3.0 : -1.0;
    float y = (vid == 2) ? 3.0 : -1.0;
    out.position = float4(x, y, 0.0, 1.0);
    return out;
}

fragment float4 c82_fragment() {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#;

    let transport = DirectMetalTransport::new().ok()?;
    let pipeline = GraphicsPipeline::compile(
        &transport,
        PROBE_MSL,
        "c82_vertex",
        "c82_fragment",
        PixelFormat::Rgba8Unorm,
        None,
    )
    .ok()?;
    let target = transport
        .create_render_target_2d(8, 8, PixelFormat::Rgba8Unorm)
        .ok()?;
    let pass = RenderPass::new(RenderAttachment::color(target)).ok()?;
    // SAFETY: the transport owns a live `MTLDevice` and `64` is nonzero.
    let buffer_raw = unsafe { objc::msg_send_new_buffer(transport.device_raw(), 64, 0) };
    let buffer = ObjcObject::from_retained(buffer_raw)?;
    let mut encoder = RenderEncoder::new(&transport, &pass, &pipeline).ok()?;
    // A known wire pipeline id makes the capture's `pipe=` field meaningful.
    crate::macos::gpu_fault::note_pipeline_shader(
        4242,
        crate::macos::gpu_fault::shader_id("c82_vertex"),
    );
    encoder
        .set_pipeline_state(pipeline.state_raw(), None, 4242, &[])
        .ok()?;
    let valid_bind_accepted = unsafe { encoder.set_fragment_buffer(buffer.as_raw(), 0, 0) }.is_ok()
        && unsafe { encoder.set_vertex_buffer(buffer.as_raw(), 0, 0) }.is_ok()
        && encoder
            .bind_argument_buffer(
                super::device::ShaderStage::Fragment,
                buffer.as_raw(),
                2,
            )
            .is_ok();
    // Four bytes past the allocation, still 4-byte aligned, so the length
    // guard (not the alignment rule) is the one that must name it.
    let refusal = match unsafe { encoder.set_fragment_buffer(buffer.as_raw(), 68, 1) } {
        Err(MetalError::InvalidArg(reason)) => Some(reason),
        _ => None,
    };
    let draw_completed = encoder
        .draw_primitives(PrimitiveType::Triangle, 0, 3)
        .is_ok()
        && encoder.finish().is_ok();
    Some(BufferWindowProbe {
        valid_bind_accepted,
        refusal,
        draw_completed,
    })
}

/// Copies a level-0 2D texture into a CPU-visible buffer and returns its bytes.
#[cfg(test)]
fn read_back_texture(transport: &DirectMetalTransport, target: &RenderTarget) -> Vec<u8> {
    let width = target.width as usize;
    let height = target.height as usize;
    let bytes_per_row = width * 4;
    let len = bytes_per_row * height;

    let _pool = AutoreleasePool::new();
    // SAFETY: `device` is a valid `MTLDevice`; storage mode `0` is shared, so
    // the buffer is CPU-visible, and `newBufferWithLength:options:` returns a
    // retained buffer.
    let buffer_raw = unsafe { objc::msg_send_new_buffer(transport.device_raw(), len, 0) };
    let buffer = ObjcObject::from_retained(buffer_raw)
        .expect("readback MTLBuffer allocation should succeed");

    // SAFETY: `queue` is a valid `MTLCommandQueue`; the command buffer is
    // autoreleased and stays alive for this pool.
    let cb = crate::macos::gpu_fault::create_command_buffer(
        transport.queue_raw(),
        "transport",
        crate::macos::gpu_fault::SiteKind::Blit,
        0,
        0,
    );
    assert!(!cb.is_null(), "readback command buffer should exist");
    // SAFETY: `cb` is a live uncommitted command buffer.
    let enc = crate::macos::gpu_fault::begin_blit_encoder(cb, 0, 0);
    assert!(!enc.is_null(), "readback blit encoder should exist");

    // SAFETY: `enc` is a live blit encoder, `target` is a live texture and
    // `buffer` can hold exactly one level-0 2D image with this row pitch.
    unsafe {
        msg_send_copy_texture_to_buffer(
            enc,
            target.as_raw(),
            MTLOrigin { x: 0, y: 0, z: 0 },
            objc::MTLSize {
                width,
                height,
                depth: 1,
            },
            buffer.as_raw(),
            0,
            bytes_per_row,
            0,
            0,
        );
        objc::msg_send_void_0(enc, objc::sel(c"endEncoding"));
        objc::msg_send_void_0(cb, objc::sel(c"commit"));
        objc::msg_send_void_0(cb, objc::sel(c"waitUntilCompleted"));
    }

    // SAFETY: `cb` completed via `waitUntilCompleted`.
    let status = unsafe { objc::msg_send_usize_0(cb, objc::sel(c"status")) };
    assert_eq!(
        status, MTL_COMMAND_BUFFER_STATUS_COMPLETED,
        "readback blit did not complete"
    );

    // SAFETY: `buffer` uses shared storage and `contents` points to `len`
    // readable bytes while the buffer is alive.
    let contents = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) };
    assert!(!contents.is_null(), "readback buffer has no contents");
    // SAFETY: `contents` is valid for `len` bytes for the buffer's lifetime.
    let bytes = unsafe { std::slice::from_raw_parts(contents.cast::<u8>(), len) };
    bytes.to_vec()
}

/// A CPU-visible texture and the `MTLBuffer` that backs it.
///
/// Both registry entries share **one** ID: the same `(allocation_id,
/// generation)` handle names the buffer for compute/UAV bindings and the
/// texture for attachments or blits. That aliasing is deliberate and lets a
/// blit populate GPU-visible bytes that a later compute segment reads as a
/// buffer without a second copy.
pub struct SharedTexture2d {
    /// Registered texture handle.
    pub texture_id: VmTextureId,
    /// Registered buffer handle (same numeric ID as `texture_id`).
    pub buffer_id: VmBufferId,
    /// Texture width in texels.
    pub width: u32,
    /// Texture height in texels.
    pub height: u32,
    /// Padded row pitch of the backing buffer in bytes.
    pub bytes_per_row: usize,
    /// Backing buffer length in bytes.
    pub len: usize,
}

impl DirectMetalTransport {
    /// Creates a shared-storage texture backed by a CPU-visible `MTLBuffer`.
    ///
    /// The buffer is registered by [`VmBufferId`] and the texture is registered
    /// by [`VmTextureId`] under the same numeric ID, so one allocation handle
    /// can be a blit destination and a compute binding. Rows are padded to a
    /// 256-byte pitch, which satisfies linear-texture alignment for 4-byte
    /// formats on Apple GPUs.
    pub fn create_shared_texture_2d(
        &self,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<SharedTexture2d, MetalError> {
        if !matches!(format, PixelFormat::Bgra8Unorm | PixelFormat::Rgba8Unorm) {
            return Err(MetalError::InvalidArg(
                "shared texture format must be BGRA8Unorm or RGBA8Unorm",
            ));
        }
        if width == 0 || height == 0 {
            return Err(MetalError::InvalidArg(
                "shared texture width and height must be nonzero",
            ));
        }
        if width > MAX_RENDER_TARGET_DIMENSION || height > MAX_RENDER_TARGET_DIMENSION {
            return Err(MetalError::InvalidArg(
                "shared texture exceeds the supported 2D dimension limit",
            ));
        }
        let row_bytes = usize::try_from(width)
            .ok()
            .and_then(|width| width.checked_mul(format.bytes_per_texel() as usize))
            .ok_or(MetalError::InvalidArg(
                "shared texture row length overflows",
            ))?;
        let bytes_per_row = row_bytes.next_multiple_of(256);
        let len = bytes_per_row
            .checked_mul(height as usize)
            .ok_or(MetalError::InvalidArg("shared texture length overflows"))?;

        let _pool = AutoreleasePool::new();
        // SAFETY: `device` is a valid `MTLDevice`; storage mode `0` is shared,
        // `len` is nonzero, and the result is retained (+1).
        let buffer_raw = unsafe { objc::msg_send_new_buffer(self.device_raw(), len, 0) };
        let buffer = ObjcObject::from_retained(buffer_raw).ok_or_else(|| {
            MetalError::InternalError("shared texture buffer allocation returned null".to_string())
        })?;
        let descriptor =
            texture_2d_descriptor(format.mtl_pixel_format(), width as usize, height as usize)?;
        // SAFETY: `descriptor` is a live `MTLTextureDescriptor` in this pool;
        // the shared buffer storage mode must match the descriptor.
        unsafe {
            msg_send_void_usize(
                descriptor,
                objc::sel(c"setStorageMode:"),
                MTL_STORAGE_MODE_SHARED,
            );
            msg_send_void_usize(
                descriptor,
                objc::sel(c"setUsage:"),
                MTL_TEXTURE_USAGE_SHADER_READ,
            );
        }
        // SAFETY: `buffer` is a live shared buffer with `len` bytes and the
        // descriptor requests a nonzero `bytes_per_row`; the selector is
        // `MTLBuffer`'s buffer-backed texture factory.
        let texture_raw = unsafe {
            msg_send_texture_from_buffer(
                buffer.as_raw(),
                objc::sel(c"newTextureWithDescriptor:offset:bytesPerRow:"),
                descriptor,
                0,
                bytes_per_row,
            )
        };
        let texture = ObjcObject::from_retained(texture_raw).ok_or_else(|| {
            MetalError::InternalError(
                "MTLBuffer.newTextureWithDescriptor:offset:bytesPerRow: returned null".to_string(),
            )
        })?;

        let mut state = self.lock_state()?;
        let id = state.alloc_id();
        state.buffers.insert(id, RegisteredBuffer { buffer, len });
        state.textures.insert(id, texture);
        Ok(SharedTexture2d {
            texture_id: VmTextureId(id),
            buffer_id: VmBufferId(id),
            width,
            height,
            bytes_per_row,
            len,
        })
    }
}

/// One encoder segment of a version 3 command stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// Segment class and the commands it encodes.
    pub kind: SegmentKind,
}

/// Encoder class and commands of a [`Segment`].
///
/// Commands are named by their index in the submission's command slice and are
/// always listed in recording order. A compute or blit segment lists only the
/// commands its encoder can carry, so it may skip host-side state that belongs
/// to the other domain (D3D12's graphics and compute state machines are
/// independent). A render segment keeps the contiguous body of its pass and
/// separately lists the graphics state commands carried into it from before
/// `BeginRenderPass`; the `Begin`/`End` commands themselves are skipped by the
/// executor and the pass descriptor comes from `pass_index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentKind {
    /// One `MTLComputeCommandEncoder` over these command indexes, in order.
    Compute(Vec<usize>),
    /// One `MTLRenderCommandEncoder` for render pass `pass_index`.
    Render {
        /// Zero-based index of the `BeginRenderPass` in submission order.
        pass_index: usize,
        /// Graphics state replayed before the pass's first draw.
        carried: Vec<usize>,
        /// The pass body: `BeginRenderPass` up to (excluding) `EndRenderPass`.
        body: Range<usize>,
    },
    /// One `MTLBlitCommandEncoder` over these command indexes, in order.
    Blit(Vec<usize>),
}

impl Segment {
    /// The command extent this segment encloses.
    ///
    /// Index lists are reported as `first..last + 1`; the executor uses the
    /// explicit list, and this method only bounds a diagnostic.
    pub fn range(&self) -> Range<usize> {
        match &self.kind {
            SegmentKind::Compute(indexes) | SegmentKind::Blit(indexes) => {
                match (indexes.first(), indexes.last()) {
                    (Some(first), Some(last)) => *first..last + 1,
                    _ => 0..0,
                }
            }
            SegmentKind::Render { body, .. } => body.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkKind {
    Compute,
    Render,
    Blit,
}

fn plan_error(message: &'static str) -> MetalError {
    MetalError::InvalidArg(message)
}

/// Whether a command only selects a pipeline (host-side state with no encoder
/// call for the segment that carries it).
fn is_pipeline_selection(command: &CommandV3) -> bool {
    matches!(
        command,
        CommandV3::SetGraphicsPipeline(_)
            | CommandV3::SetMeshPipeline(_)
            | CommandV3::SetPipeline(_)
            | CommandV3::SetComputePipeline(_)
    )
}

/// Appends `extra` to `target` and restores recording order.
///
/// `extra` only ever holds commands recorded after `target`'s last entry, so
/// the sort is a cheap merge in practice and a correctness guard in principle.
fn sorted_merge(target: &mut Vec<usize>, extra: &mut Vec<usize>) {
    if extra.is_empty() {
        return;
    }
    target.append(extra);
    target.sort_unstable();
}

/// The D3D12 state machine a wire root argument belongs to.
///
/// The wire carries `SetRootConstants`/`SetDescriptorTable`/
/// `SetRootBufferView` without a domain tag, but D3D12 has two independent
/// root signatures. The planner attributes each root argument to the domain of
/// the pipeline selection that is active when it is recorded, so a graphics
/// constant is never handed to the compute encoder (and the reverse).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RootDomain {
    /// The graphics/mesh state machine: applied by a render encoder.
    Graphics,
    /// The compute state machine: applied by a compute encoder.
    Compute,
}

impl RootDomain {
    /// Fixed word that names this domain in a refusal reason.
    pub(crate) fn noun(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Compute => "compute",
        }
    }
}

/// Moves root arguments recorded before any pipeline selection to the domain of
/// the selection that follows them.
///
/// A root argument recorded before the first pipeline selection has no domain
/// of its own. D3D12 keeps the bindings of the root signature the list has
/// set, so the first pipeline selection that follows names the domain the
/// arguments become visible in; until then they stay unattributed.
fn attribute_unattributed_roots(
    domain: RootDomain,
    graphics_root_run: &mut Vec<usize>,
    compute_root_run: &mut Vec<usize>,
    unattributed_root_run: &mut Vec<usize>,
) {
    let target = match domain {
        RootDomain::Graphics => graphics_root_run,
        RootDomain::Compute => compute_root_run,
    };
    sorted_merge(target, unattributed_root_run);
}

/// Opens or extends the compute segment consumed by one dispatch.
///
/// Only compute-domain state and neutral commands join the segment: graphics
/// state (including graphics root arguments) stays carried for the next render
/// pass, so a graphics-only command can never land in a compute range and cause
/// a compute refusal.
fn open_compute_segment(
    segments: &mut Vec<Segment>,
    current: &mut Option<(WorkKind, usize)>,
    compute_run: &mut Vec<usize>,
    compute_root_run: &mut Vec<usize>,
    unattributed_root_run: &mut Vec<usize>,
    barrier_run: &mut Vec<usize>,
    index: usize,
) {
    if let Some((WorkKind::Compute, segment_index)) = *current
        && let SegmentKind::Compute(indexes) = &mut segments[segment_index].kind
    {
        // Consecutive dispatches share one encoder, so state recorded between
        // them (root arguments, barriers) is appended in place.
        sorted_merge(indexes, compute_run);
        sorted_merge(indexes, compute_root_run);
        // A dispatch recorded before any pipeline selection names the compute
        // domain for arguments that preceded it (today's behaviour).
        sorted_merge(indexes, unattributed_root_run);
        sorted_merge(indexes, barrier_run);
        indexes.push(index);
        return;
    }
    let mut indexes = Vec::new();
    sorted_merge(&mut indexes, compute_run);
    sorted_merge(&mut indexes, compute_root_run);
    sorted_merge(&mut indexes, unattributed_root_run);
    sorted_merge(&mut indexes, barrier_run);
    indexes.push(index);
    segments.push(Segment {
        kind: SegmentKind::Compute(indexes),
    });
    *current = Some((WorkKind::Compute, segments.len() - 1));
}

/// Opens or extends the blit segment consumed by one copy.
///
/// Domain state (graphics, compute and their root arguments) is carried past
/// the copy exactly as D3D12 keeps it; only barriers join the blit list, where
/// a command the blit encoder cannot encode is refused by name.
fn open_blit_segment(
    segments: &mut Vec<Segment>,
    current: &mut Option<(WorkKind, usize)>,
    barrier_run: &mut Vec<usize>,
    index: usize,
) {
    if let Some((WorkKind::Blit, segment_index)) = *current
        && let SegmentKind::Blit(indexes) = &mut segments[segment_index].kind
    {
        sorted_merge(indexes, barrier_run);
        indexes.push(index);
        return;
    }
    let mut indexes = Vec::new();
    sorted_merge(&mut indexes, barrier_run);
    indexes.push(index);
    segments.push(Segment {
        kind: SegmentKind::Blit(indexes),
    });
    *current = Some((WorkKind::Blit, segments.len() - 1));
}

/// Plans encoder segments for one version 3 command stream.
///
/// This is a pure CPU function: it inspects opcodes and ordering only, creates
/// no Metal objects and can be tested without a device. D3D12 keeps two
/// independent state machines and Metal needs one encoder per class, so the
/// plan carries each domain's state to the next encoder that can apply it:
///
/// * Graphics-only state recorded outside a pass is carried to the next
///   [`SegmentKind::Render`] and replayed there before the pass's first draw.
///   It never enters a compute range, so it can never be the cause of a
///   compute refusal, and a dispatch recorded after that state neither
///   consumes nor reorders it.
/// * Compute state (`SetComputePipeline`) is carried to the next compute
///   segment, including across an intervening render pass, and never enters a
///   render range.
/// * Root arguments (`SetRootConstants`, `SetDescriptorTable`,
///   `SetRootBufferView`) belong to the D3D12 state machine of the pipeline
///   selection that is active when they are recorded, as
///   [`RootDomain`] states: a graphics/mesh selection makes them graphics root
///   arguments, a compute selection makes them compute root arguments. A
///   graphics root argument is only ever applied by a render encoder and a
///   compute root argument only ever by a compute encoder; each waits for the
///   next segment of its own domain, including across segments of the other
///   domain. A root argument recorded before any pipeline selection is
///   unattributed and joins the next segment of whichever domain opens next,
///   exactly as before, so an old producer that selects no pipeline keeps its
///   behaviour. `SetPipeline` is ambiguous on the wire (it serves both state
///   machines), so it leaves root arguments unattributed; they join the
///   segment of the dispatch or draw they were recorded for.
/// * Resource barriers are domain-neutral: each joins the next segment that
///   opens, in recording order.
/// * `SetDescriptorHeaps` is list-wide state with no encoder command of its
///   own; it is legal anywhere on a list and is never a refusal.
/// * Consecutive compute dispatches (including neutral commands between them)
///   share one [`SegmentKind::Compute`]; consecutive copies share one
///   [`SegmentKind::Blit`].
/// * A render pass lists its carried graphics state explicitly and keeps its
///   body contiguous, so a compute dispatch recorded between that state and
///   `BeginRenderPass` stays in its own earlier segment: work is never
///   reordered or dropped. The Metal encoder boundary is the execution barrier
///   between the domains.
/// * `DispatchMesh` is render-encoder work: it needs an open render pass and a
///   preceding `SetMeshPipeline`, and it shares the pass's
///   [`SegmentKind::Render`].
/// * Compute, copy and present commands inside an open pass, a second `Begin`
///   without `End`, `End` without `Begin`, a draw without a graphics pipeline,
///   a mesh dispatch without an open pass or a mesh pipeline, and any command
///   after `Present` are explicit [`MetalError::InvalidArg`] errors instead of
///   being silently dropped.
///
/// A trailing open pass, or state that no work encoder ever applies, is also an
/// error; nothing is skipped without the caller knowing. A trailing pipeline
/// selection is host-side state with no encoder effect, so it stays legal
/// exactly as before.
pub fn plan_encoder_segments(commands: &[CommandV3]) -> Result<Vec<Segment>, MetalError> {
    let mut segments: Vec<Segment> = Vec::new();
    let mut current: Option<(WorkKind, usize)> = None;
    let mut pass_open: Option<usize> = None;
    let mut pass_count = 0usize;
    let mut graphics_pipeline_selected = false;
    let mut mesh_pipeline_selected = false;
    // D3D12's two independent state machines, plus the neutral commands either
    // encoder class can apply.
    let mut graphics_run: Vec<usize> = Vec::new();
    let mut compute_run: Vec<usize> = Vec::new();
    // Root arguments are per-domain state: each run is applied only by an
    // encoder of its own class. `unattributed_root_run` holds arguments
    // recorded before any pipeline selection.
    let mut graphics_root_run: Vec<usize> = Vec::new();
    let mut compute_root_run: Vec<usize> = Vec::new();
    let mut unattributed_root_run: Vec<usize> = Vec::new();
    let mut active_root_domain: Option<RootDomain> = None;
    let mut barrier_run: Vec<usize> = Vec::new();
    let mut pending_work_state = 0usize;
    let mut presented = false;

    for (index, command) in commands.iter().enumerate() {
        if presented {
            return Err(plan_error("commands are recorded after Present"));
        }
        match command {
            CommandV3::Dispatch1d(dispatch) => {
                if pass_open.is_some() {
                    return Err(plan_error("compute dispatch inside an open render pass"));
                }
                if dispatch.pipeline_id == 0
                    || dispatch.threads == 0
                    || dispatch.threads_per_group == 0
                {
                    return Err(plan_error(
                        "dispatch pipeline handle and thread counts must be nonzero",
                    ));
                }
                open_compute_segment(
                    &mut segments,
                    &mut current,
                    &mut compute_run,
                    &mut compute_root_run,
                    &mut unattributed_root_run,
                    &mut barrier_run,
                    index,
                );
                pending_work_state = 0;
            }
            CommandV3::Dispatch3d(dispatch) => {
                if pass_open.is_some() {
                    return Err(plan_error("compute dispatch inside an open render pass"));
                }
                if dispatch.pipeline_id == 0
                    || dispatch.group_counts.contains(&0)
                    || dispatch.threads_per_group.contains(&0)
                    || dispatch.checked_total_threads().is_none()
                {
                    return Err(plan_error(
                        "3D dispatch handle, dimensions and thread product must be nonzero",
                    ));
                }
                open_compute_segment(
                    &mut segments,
                    &mut current,
                    &mut compute_run,
                    &mut compute_root_run,
                    &mut unattributed_root_run,
                    &mut barrier_run,
                    index,
                );
                pending_work_state = 0;
            }
            CommandV3::ExecuteIndirectDispatch(dispatch) => {
                if pass_open.is_some() {
                    return Err(plan_error("compute dispatch inside an open render pass"));
                }
                if dispatch.pipeline_id == 0 {
                    return Err(plan_error("dispatch pipeline handle must be nonzero"));
                }
                if dispatch.arguments.max_count == 0 || dispatch.threads_per_group.contains(&0) {
                    return Err(plan_error(
                        "indirect dispatch handle, count and threadgroup must be nonzero",
                    ));
                }
                open_compute_segment(
                    &mut segments,
                    &mut current,
                    &mut compute_run,
                    &mut compute_root_run,
                    &mut unattributed_root_run,
                    &mut barrier_run,
                    index,
                );
                pending_work_state = 0;
            }
            CommandV3::DispatchMesh(mesh) => {
                if pass_open.is_none() {
                    return Err(plan_error("mesh dispatch requires an open render pass"));
                }
                if mesh.pipeline_id == 0 {
                    return Err(plan_error("mesh dispatch pipeline handle must be nonzero"));
                }
                if mesh.group_counts.contains(&0) {
                    return Err(plan_error("mesh dispatch group counts must be nonzero"));
                }
                if mesh.checked_group_count().is_none() {
                    return Err(plan_error("mesh dispatch group counts overflow u64"));
                }
                if !mesh_pipeline_selected {
                    return Err(plan_error(
                        "mesh dispatch requires a preceding SetMeshPipeline",
                    ));
                }
                if let Some((WorkKind::Render, segment_index)) = current {
                    if let SegmentKind::Render { body, .. } = &mut segments[segment_index].kind
                        && body.end < index + 1
                    {
                        body.end = index + 1;
                    }
                } else {
                    return Err(plan_error("mesh dispatch outside a render pass"));
                }
                pending_work_state = 0;
            }
            CommandV3::ExecuteIndirectDispatchMesh(dispatch) => {
                if pass_open.is_none() {
                    return Err(plan_error("mesh dispatch requires an open render pass"));
                }
                if dispatch.pipeline_id == 0 {
                    return Err(plan_error("mesh dispatch pipeline handle must be nonzero"));
                }
                if dispatch.arguments.max_count == 0 {
                    return Err(plan_error(
                        "indirect mesh dispatch max command count must be nonzero",
                    ));
                }
                if !mesh_pipeline_selected {
                    return Err(plan_error(
                        "mesh dispatch requires a preceding SetMeshPipeline",
                    ));
                }
                if let Some((WorkKind::Render, segment_index)) = current {
                    if let SegmentKind::Render { body, .. } = &mut segments[segment_index].kind
                        && body.end < index + 1
                    {
                        body.end = index + 1;
                    }
                } else {
                    return Err(plan_error("mesh dispatch outside a render pass"));
                }
                pending_work_state = 0;
            }
            CommandV3::CopyBuffer(copy) => {
                if pass_open.is_some() {
                    return Err(plan_error("buffer copy inside an open render pass"));
                }
                if copy.length == 0 {
                    return Err(plan_error("buffer copy length must be nonzero"));
                }
                open_blit_segment(&mut segments, &mut current, &mut barrier_run, index);
                pending_work_state = 0;
            }
            CommandV3::CopyTexture(copy) => {
                if pass_open.is_some() {
                    return Err(plan_error("texture copy inside an open render pass"));
                }
                if copy.width == 0 || copy.height == 0 || copy.depth == 0 {
                    return Err(plan_error(
                        "texture copy width, height and depth must be nonzero",
                    ));
                }
                open_blit_segment(&mut segments, &mut current, &mut barrier_run, index);
                pending_work_state = 0;
            }
            CommandV3::CopyTextureRegion(copy) => {
                if pass_open.is_some() {
                    return Err(plan_error("texture copy inside an open render pass"));
                }
                if copy.size.contains(&0) {
                    return Err(plan_error(
                        "texture copy width, height and depth must be nonzero",
                    ));
                }
                open_blit_segment(&mut segments, &mut current, &mut barrier_run, index);
                pending_work_state = 0;
            }
            CommandV3::CopyBufferToTexture(copy) => {
                if pass_open.is_some() {
                    return Err(plan_error(
                        "buffer-to-texture copy inside an open render pass",
                    ));
                }
                if copy.extent.contains(&0) {
                    return Err(plan_error(
                        "texture copy width, height and depth must be nonzero",
                    ));
                }
                open_blit_segment(&mut segments, &mut current, &mut barrier_run, index);
                pending_work_state = 0;
            }
            CommandV3::CopyTextureToBuffer(copy) => {
                if pass_open.is_some() {
                    return Err(plan_error(
                        "texture-to-buffer copy inside an open render pass",
                    ));
                }
                if copy.extent.contains(&0) {
                    return Err(plan_error(
                        "texture copy width, height and depth must be nonzero",
                    ));
                }
                open_blit_segment(&mut segments, &mut current, &mut barrier_run, index);
                pending_work_state = 0;
            }
            CommandV3::ResolveSubresource(_) => {
                if pass_open.is_some() {
                    return Err(plan_error("texture resolve inside an open render pass"));
                }
                open_blit_segment(&mut segments, &mut current, &mut barrier_run, index);
                pending_work_state = 0;
            }
            CommandV3::BeginRenderPass(pass) => {
                if pass_open.is_some() {
                    return Err(plan_error(
                        "BeginRenderPass while a render pass is already open",
                    ));
                }
                // 0 colours is a depth-only pass and needs a depth attachment;
                // 0 of both is not a pass Metal can encode.
                if pass.colors.len() > MAX_COLOR_ATTACHMENTS
                    || (pass.colors.is_empty() && pass.depth_stencil.is_none())
                {
                    return Err(plan_error(
                        "render pass needs 0..=8 colour attachments and, without any, a depth attachment",
                    ));
                }
                for color in &pass.colors {
                    if color.allocation_id == 0 || color.generation == 0 {
                        return Err(plan_error(
                            "colour attachment allocation and generation must be nonzero",
                        ));
                    }
                }
                if let Some(depth) = &pass.depth_stencil
                    && (depth.allocation_id == 0 || depth.generation == 0)
                {
                    return Err(plan_error(
                        "depth attachment allocation and generation must be nonzero",
                    ));
                }
                pass_count += 1;
                let pass_index = pass_count - 1;
                // The graphics state machine is applied before the pass's first
                // draw, exactly as it would have been before the `Begin` in the
                // original stream.
                let mut carried = Vec::new();
                sorted_merge(&mut carried, &mut graphics_run);
                sorted_merge(&mut carried, &mut graphics_root_run);
                // Root arguments recorded before any pipeline selection are
                // applied by the first encoder that opens, as before; a pass
                // recorded before any selection is the render encoder.
                sorted_merge(&mut carried, &mut unattributed_root_run);
                sorted_merge(&mut carried, &mut barrier_run);
                segments.push(Segment {
                    kind: SegmentKind::Render {
                        pass_index,
                        carried,
                        body: index..index + 1,
                    },
                });
                pass_open = Some(segments.len() - 1);
                current = Some((WorkKind::Render, segments.len() - 1));
                pending_work_state = 0;
            }
            CommandV3::EndRenderPass => {
                let Some(segment_index) = pass_open.take() else {
                    return Err(plan_error("EndRenderPass without an open render pass"));
                };
                if let SegmentKind::Render { body, .. } = &mut segments[segment_index].kind {
                    body.end = index;
                }
                current = None;
                pending_work_state = 0;
            }
            CommandV3::Draw(_)
            | CommandV3::DrawIndexed(_)
            | CommandV3::DrawInstanced(_)
            | CommandV3::DrawIndexedInstanced(_)
            | CommandV3::ExecuteIndirectDraw(_)
            | CommandV3::ExecuteIndirectDrawIndexed(_) => {
                if pass_open.is_none() {
                    return Err(plan_error("draw outside a render pass"));
                }
                if !graphics_pipeline_selected {
                    return Err(plan_error("draw requires a preceding SetGraphicsPipeline"));
                }
                if let CommandV3::ExecuteIndirectDraw(draw) = command
                    && draw.arguments.max_count == 0
                {
                    return Err(plan_error(
                        "indirect draw max command count must be nonzero",
                    ));
                }
                if let CommandV3::ExecuteIndirectDrawIndexed(draw) = command
                    && draw.arguments.max_count == 0
                {
                    return Err(plan_error(
                        "indirect draw max command count must be nonzero",
                    ));
                }
                if let Some((WorkKind::Render, segment_index)) = current {
                    if let SegmentKind::Render { body, .. } = &mut segments[segment_index].kind
                        && body.end < index + 1
                    {
                        body.end = index + 1;
                    }
                } else {
                    return Err(plan_error("draw outside a render pass"));
                }
                pending_work_state = 0;
            }
            CommandV3::SetGraphicsPipeline(pipeline) => {
                if pipeline.pipeline_id == 0 {
                    return Err(plan_error("graphics pipeline handle must be nonzero"));
                }
                graphics_pipeline_selected = true;
                mesh_pipeline_selected = false;
                // The graphics state machine is now the active selection: root
                // arguments recorded from here belong to it.
                attribute_unattributed_roots(
                    RootDomain::Graphics,
                    &mut graphics_root_run,
                    &mut compute_root_run,
                    &mut unattributed_root_run,
                );
                active_root_domain = Some(RootDomain::Graphics);
                if pass_open.is_none() {
                    // Host-side state carried to the next render pass. It is
                    // not "state that must be followed by work": selecting a
                    // pipeline alone stays a legal, no-work list.
                    graphics_run.push(index);
                }
            }
            CommandV3::SetMeshPipeline(pipeline) => {
                if pipeline.pipeline_id == 0 {
                    return Err(plan_error("mesh pipeline handle must be nonzero"));
                }
                // A mesh pipeline cannot serve a normal draw; a following draw
                // must re-select a graphics pipeline. Likewise a mesh dispatch
                // must select a mesh pipeline again.
                graphics_pipeline_selected = false;
                mesh_pipeline_selected = true;
                // A mesh pipeline is graphics-domain work for the root state
                // machine: its root arguments are applied by the render
                // encoder.
                attribute_unattributed_roots(
                    RootDomain::Graphics,
                    &mut graphics_root_run,
                    &mut compute_root_run,
                    &mut unattributed_root_run,
                );
                active_root_domain = Some(RootDomain::Graphics);
                if pass_open.is_none() {
                    graphics_run.push(index);
                }
            }
            CommandV3::SetPipeline(pipeline) => {
                if pipeline.pipeline_id == 0 {
                    return Err(plan_error("pipeline handle must be nonzero"));
                }
                graphics_pipeline_selected = true;
                mesh_pipeline_selected = false;
                // `SetPipeline` serves both state machines on the wire and is
                // the legacy producer's compute selection too, so it cannot
                // name a root-argument domain by itself. Root arguments that
                // follow it stay unattributed and join the next segment, which
                // is the domain of the work they were recorded for.
                active_root_domain = None;
                if pass_open.is_none() {
                    graphics_run.push(index);
                }
            }
            CommandV3::SetComputePipeline(pipeline) => {
                if pipeline.pipeline_id == 0 {
                    return Err(plan_error("compute pipeline handle must be nonzero"));
                }
                if pass_open.is_some() {
                    return Err(plan_error("compute pipeline inside an open render pass"));
                }
                // The compute state machine is now the active selection: root
                // arguments recorded from here belong to it.
                attribute_unattributed_roots(
                    RootDomain::Compute,
                    &mut graphics_root_run,
                    &mut compute_root_run,
                    &mut unattributed_root_run,
                );
                active_root_domain = Some(RootDomain::Compute);
                // Compute PSO state persists across an intervening render pass
                // and is re-applied on the next compute encoder.
                compute_run.push(index);
            }
            CommandV3::ResourceBarrier(barrier) => {
                if barrier.entries.is_empty() {
                    return Err(plan_error("resource barrier needs at least one entry"));
                }
                if pass_open.is_none() {
                    // A barrier recorded after a dispatch is encoded by the
                    // compute encoder at its exact position, as before. The
                    // encoder boundary provides the fence for the other classes.
                    if let Some((WorkKind::Compute, segment_index)) = current {
                        if let SegmentKind::Compute(indexes) = &mut segments[segment_index].kind {
                            indexes.push(index);
                            pending_work_state = 0;
                            continue;
                        }
                    }
                    if barrier.entries.as_slice() == [crate::wire_v3::GLOBAL_UAV_BARRIER] {
                        // A global barrier between encoders needs no resource
                        // lookup. A boundary orders the preceding blit; render
                        // passes already end their encoder here.
                        if let Some((WorkKind::Blit, segment_index)) = current {
                            if let SegmentKind::Blit(indexes) = &mut segments[segment_index].kind {
                                indexes.push(index);
                            }
                            current = None;
                        }
                        continue;
                    }
                    if matches!(current, Some((WorkKind::Blit, _))) {
                        // A blit encoder has no `memoryBarrier`; the encoder
                        // boundary after the barrier provides the fence, so the
                        // current blit segment closes and the barrier waits for
                        // the next segment of any class.
                        current = None;
                    }
                    barrier_run.push(index);
                    pending_work_state += 1;
                }
            }
            CommandV3::Present(present) => {
                if pass_open.is_some() {
                    return Err(plan_error("Present inside an open render pass"));
                }
                if present.surface_id == 0 {
                    return Err(plan_error("Present surface handle must be nonzero"));
                }
                if pending_work_state > 0 {
                    return Err(plan_error(
                        "state commands are not followed by work before Present",
                    ));
                }
                presented = true;
                pending_work_state = 0;
            }
            CommandV3::SetViewport(_)
            | CommandV3::SetScissor(_)
            | CommandV3::SetPrimitiveTopology(_)
            | CommandV3::SetVertexBuffers(_)
            | CommandV3::SetIndexBuffer(_)
            | CommandV3::SetBlendState(_)
            | CommandV3::SetDepthStencilState(_)
            | CommandV3::SetRasterizerState(_)
            | CommandV3::SetStencilRef(_)
            | CommandV3::SetBlendFactor(_) => {
                if pass_open.is_some() {
                    // Inside a pass the contiguous body already covers this
                    // command up to `EndRenderPass`.
                    continue;
                }
                graphics_run.push(index);
                pending_work_state += 1;
            }
            CommandV3::SetRootConstants(_)
            | CommandV3::SetDescriptorTable(_)
            | CommandV3::SetRootBufferView(_) => {
                if pass_open.is_some() {
                    // The render body applies these to the graphics state
                    // machine; they stay out of both pending runs.
                    continue;
                }
                // A root argument belongs to the state machine of the active
                // pipeline selection. It is applied only by an encoder of that
                // domain; a cross-domain argument waits for the next segment of
                // its own domain. With no selection yet it stays unattributed
                // and joins the next segment that opens (the historical
                // behaviour for a producer that never selects a pipeline).
                match active_root_domain {
                    Some(RootDomain::Graphics) => graphics_root_run.push(index),
                    Some(RootDomain::Compute) => compute_root_run.push(index),
                    None => unattributed_root_run.push(index),
                }
                pending_work_state += 1;
            }
            // ADR-064: `SetDescriptorHeaps` carries no GPU work of its own; the
            // table entries it governs were resolved on the guest. It is legal
            // anywhere on a list and never leaves pending state behind.
            CommandV3::SetDescriptorHeaps(_) | CommandV3::UpdateDescriptorHeap(_) => {}
            CommandV3::ClearRenderTargetView(_) | CommandV3::ClearDepthStencilView(_) => {
                if pass_open.is_none() {
                    return Err(plan_error(
                        "clear requires an open render pass; use the pass load action outside one",
                    ));
                }
            }
        }
    }

    if pass_open.is_some() {
        return Err(plan_error(
            "render pass is opened but never ended with EndRenderPass",
        ));
    }
    if pending_work_state > 0 {
        return Err(plan_error(
            "state commands are not followed by a dispatch, draw or copy",
        ));
    }
    // A run that survives the list is state no encoder ever applied. A pure
    // pipeline selection has no encoder effect and stays legal; anything else
    // is an error rather than a silent drop. Root arguments are held to the
    // same rule: an argument of a domain whose encoder never opened would be
    // dropped, so it is named instead.
    let unapplied_state = !graphics_run.is_empty()
        || !compute_run.is_empty()
        || !graphics_root_run.is_empty()
        || !compute_root_run.is_empty()
        || !unattributed_root_run.is_empty()
        || !barrier_run.is_empty();
    if unapplied_state {
        let selections_only = graphics_run
            .iter()
            .all(|&index| is_pipeline_selection(&commands[index]))
            && compute_run
                .iter()
                .all(|&index| is_pipeline_selection(&commands[index]))
            && graphics_root_run.is_empty()
            && compute_root_run.is_empty()
            && unattributed_root_run.is_empty()
            && barrier_run.is_empty();
        if !selections_only {
            return Err(plan_error(
                "state commands are not followed by a dispatch, draw or copy",
            ));
        }
    }
    Ok(segments)
}

/// The bounded refusal reason a compute segment reports for a command it cannot
/// encode.
///
/// The message is chosen by an exhaustive match, so naming the offending
/// `CommandV3` variant allocates nothing on the per-command path, and adding a
/// new variant fails to compile here instead of producing an opaque refusal.
pub(crate) fn compute_segment_rejection(command: &CommandV3) -> &'static str {
    macro_rules! rejection {
        ($($variant:ident),* $(,)?) => {
            match command {
                $(CommandV3::$variant(_) => concat!(
                    "command ",
                    stringify!($variant),
                    " is not valid in a compute segment"
                ),)*
                CommandV3::EndRenderPass => {
                    "command EndRenderPass is not valid in a compute segment"
                }
            }
        };
    }
    rejection!(
        Dispatch1d,
        Dispatch3d,
        DrawIndexed,
        Draw,
        DispatchMesh,
        ResourceBarrier,
        SetPipeline,
        SetRootConstants,
        SetDescriptorTable,
        SetDescriptorHeaps,
        UpdateDescriptorHeap,
        BeginRenderPass,
        SetViewport,
        SetScissor,
        SetGraphicsPipeline,
        SetMeshPipeline,
        SetComputePipeline,
        SetPrimitiveTopology,
        SetVertexBuffers,
        SetIndexBuffer,
        SetRootBufferView,
        DrawInstanced,
        DrawIndexedInstanced,
        CopyBuffer,
        CopyTexture,
        ExecuteIndirectDraw,
        ExecuteIndirectDrawIndexed,
        ExecuteIndirectDispatchMesh,
        ExecuteIndirectDispatch,
        CopyTextureRegion,
        ResolveSubresource,
        SetBlendState,
        SetDepthStencilState,
        SetRasterizerState,
        SetStencilRef,
        SetBlendFactor,
        ClearRenderTargetView,
        ClearDepthStencilView,
        CopyBufferToTexture,
        CopyTextureToBuffer,
        Present,
    )
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
}

unsafe fn msg_send_void_u32(target: objc::Id, s: objc::Sel, value: u32) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, u32);
    // SAFETY: Caller supplies a valid receiver/selector taking one `uint32_t`.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, value) }
}

unsafe fn msg_send_texture_from_buffer(
    buffer: objc::Id,
    s: objc::Sel,
    descriptor: objc::Id,
    offset: usize,
    bytes_per_row: usize,
) -> objc::Id {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, usize) -> objc::Id;
    // SAFETY: Caller supplies a live `MTLBuffer` with at least
    // `offset + rows * bytes_per_row` bytes and a matching texture descriptor.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(buffer, s, descriptor, offset, bytes_per_row) }
}

unsafe fn msg_send_draw_primitives_instanced(
    target: objc::Id,
    s: objc::Sel,
    primitive: usize,
    vertex_start: usize,
    vertex_count: usize,
    instance_count: usize,
    base_instance: usize,
) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, usize, usize, usize);
    // SAFETY: Caller supplies a valid render encoder and nonzero counts.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe {
        f(
            target,
            s,
            primitive,
            vertex_start,
            vertex_count,
            instance_count,
            base_instance,
        )
    }
}

unsafe fn msg_send_id_usize(target: objc::Id, s: objc::Sel, value: usize) -> objc::Id {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize) -> objc::Id;
    // SAFETY: Caller supplies a valid receiver/selector returning an object
    // with one `NSUInteger` argument.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, value) }
}

unsafe fn msg_send_void_usize(target: objc::Id, s: objc::Sel, value: usize) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize);
    // SAFETY: Caller supplies a valid receiver/selector returning `void` with
    // one `NSUInteger` argument.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, value) }
}

unsafe fn msg_send_void_f64(target: objc::Id, s: objc::Sel, value: f64) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, f64);
    // SAFETY: Caller supplies a valid receiver/selector returning `void` with
    // one `double` argument.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, value) }
}

unsafe fn msg_send_void_buffer(
    target: objc::Id,
    s: objc::Sel,
    buffer: objc::Id,
    offset: usize,
    index: usize,
) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, usize);
    // SAFETY: Caller supplies a valid receiver/selector and a live `MTLBuffer`.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, buffer, offset, index) }
}

/// `setVertexBuffer:offset:attributeStride:atIndex:`: three `NSUInteger`
/// arguments after the buffer.
unsafe fn msg_send_void_buffer_stride(
    target: objc::Id,
    s: objc::Sel,
    buffer: objc::Id,
    offset: usize,
    stride: usize,
    index: usize,
) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, objc::Id, usize, usize, usize);
    // SAFETY: Caller supplies a valid receiver/selector and a live `MTLBuffer`.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, buffer, offset, stride, index) }
}

unsafe fn msg_send_void_bytes(
    target: objc::Id,
    s: objc::Sel,
    bytes: *const u8,
    len: usize,
    index: usize,
) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, *const c_void, usize, usize);
    // SAFETY: Caller guarantees `bytes` is valid for `len` bytes during the call.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout; Metal
    // copies the payload before returning.
    unsafe { f(target, s, bytes.cast(), len, index) }
}

unsafe fn msg_send_void_two_usize(
    target: objc::Id,
    s: objc::Sel,
    first: usize,
    second: usize,
    third: usize,
) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, usize);
    // SAFETY: Caller supplies a valid receiver/selector returning `void` with
    // three `NSUInteger` arguments.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, first, second, third) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn msg_send_draw_indexed(
    target: objc::Id,
    s: objc::Sel,
    primitive: usize,
    index_count: usize,
    index_type: usize,
    index_buffer: objc::Id,
    index_buffer_offset: usize,
    instance_count: usize,
    base_vertex: isize,
    base_instance: usize,
) {
    type Fn = unsafe extern "C" fn(
        objc::Id,
        objc::Sel,
        usize,
        usize,
        usize,
        objc::Id,
        usize,
        usize,
        isize,
        usize,
    );
    // SAFETY: Caller supplies a valid receiver/selector and a live index buffer.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe {
        f(
            target,
            s,
            primitive,
            index_count,
            index_type,
            index_buffer,
            index_buffer_offset,
            instance_count,
            base_vertex,
            base_instance,
        )
    }
}

unsafe fn msg_send_void_clear_color(target: objc::Id, s: objc::Sel, clear: MTLClearColor) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, MTLClearColor);
    // SAFETY: Caller supplies a valid receiver/selector returning `void` with
    // one `MTLClearColor` argument.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, clear) }
}

unsafe fn msg_send_void_viewport(target: objc::Id, s: objc::Sel, viewport: MTLViewport) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, MTLViewport);
    // SAFETY: Caller supplies a valid receiver/selector returning `void` with
    // one `MTLViewport` argument.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, viewport) }
}

unsafe fn msg_send_void_scissor(target: objc::Id, s: objc::Sel, rect: MTLScissorRect) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, MTLScissorRect);
    // SAFETY: Caller supplies a valid receiver/selector returning `void` with
    // one `MTLScissorRect` argument.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(target, s, rect) }
}

unsafe fn msg_send_id_texture_descriptor(
    cls: objc::Id,
    s: objc::Sel,
    pixel_format: usize,
    width: usize,
    height: usize,
    mipmapped: u8,
) -> objc::Id {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, usize, u8) -> objc::Id;
    // SAFETY: Caller supplies the `MTLTextureDescriptor` class and the
    // documented factory selector.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe { f(cls, s, pixel_format, width, height, mipmapped) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn msg_send_copy_texture_to_buffer(
    enc: objc::Id,
    texture: objc::Id,
    origin: MTLOrigin,
    size: objc::MTLSize,
    buffer: objc::Id,
    buffer_offset: usize,
    bytes_per_row: usize,
    source_level: usize,
    source_slice: usize,
) {
    type Fn = unsafe extern "C" fn(
        objc::Id,
        objc::Sel,
        objc::Id,
        usize,
        usize,
        MTLOrigin,
        objc::MTLSize,
        objc::Id,
        usize,
        usize,
        usize,
    );
    // SAFETY: Caller supplies a live blit encoder and live Metal objects. The
    // per-image stride is `0` for a single 2D image; `source_level` and
    // `source_slice` address exactly the subresource the pass rendered into.
    let f: Fn = unsafe { mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe {
        f(
            enc,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"),
            texture,
            source_slice,
            source_level,
            origin,
            size,
            buffer,
            buffer_offset,
            bytes_per_row,
            0,
        )
    }
}

/// Releases a scratch texture the multisample sample path created, if any.
fn release_scratch(handle: usize) {
    if handle == 0 {
        return;
    }
    let texture = handle as objc::Id;
    // SAFETY: `handle` is a texture this process retained with
    // `newTextureWithDescriptor:` and has not released yet.
    unsafe { objc::msg_send_void_0(texture, objc::sel(c"release")) };
}

/// Byte order of a sampled colour attachment, for the pixel verdict.
///
/// `None` for a format the luma classifier cannot read (a depth attachment or
/// a format [`PixelFormat`] does not model): the byte verdict still stands, the
/// pixel verdict is then published as unavailable with a named reason instead
/// of an invented zero.
fn pixel_order(pixel_format: usize) -> Option<crate::macos::present::PixelOrder> {
    use crate::macos::present::PixelOrder;
    match PixelFormat::from_mtl_pixel_format(pixel_format) {
        Some(PixelFormat::Bgra8Unorm | PixelFormat::Bgra8Srgb) => Some(PixelOrder::Bgra),
        Some(PixelFormat::Rgba8Unorm | PixelFormat::Rgba8Srgb) => Some(PixelOrder::Rgba),
        _ => None,
    }
}

/// Opt-in, bounded trace of the encoder state a render pass runs with.
///
/// `draw_trace` (ADR-053) describes the *work* of a draw (kind, counts,
/// viewport, scissor, bindings). It cannot say what Metal state the encoder
/// carried, so Cycle 17's gates G2 (topology), G3 (load/store) and G8
/// (cull/winding/depth/write mask) were unobservable. This module records that
/// state per pass, plus a bounded pixel sample of the colour attachment taken
/// *after* the pass's encoder, so two very different failures separate:
///
/// - `pass_nonzero_after_draw == 0`: the draw wrote nothing (state, geometry,
///   shader or binding).
/// - `pass_nonzero_after_draw > 0` with `draw_trace.last_offscreen_nonzero_bytes
///   == 0`: something later in the submission replaced the pixels.
///
/// Armed by `VICTORY_METAL_STATE_TRACE=1`. Everything is a counter or a bounded
/// key; no payloads, no per-draw strings, and at most [`MAX_LOGGED_PASSES`]
/// log lines and [`MAX_SAMPLED_PASSES`] attachment samples per process.
pub mod state_trace {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::{Mutex, OnceLock};

    use crate::macos::objc;
    // Cycle 32: the pixel verdict is the swapchain probe's own classifier, so
    // "luma bucket" has exactly one definition in this crate.
    use super::MTL_STORE_ACTION_DONT_CARE;
    use crate::macos::present::{PixelOrder, analyze_pixels};
    use crate::macos::render::{LoadAction, PixelFormat, PrimitiveType};
    use crate::macos::state::{METAL_DEFAULT_RASTERIZER, RasterizerSource};
    use crate::wire_v3::{
        BlendAttachment, BlendFactor, BlendOperation, BlendState, CullMode, FrontFaceWinding,
        RasterizerState,
    };

    /// Environment flag that arms the encoder-state trace. Off when unset.
    pub const STATE_TRACE_ENV: &str = "VICTORY_METAL_STATE_TRACE";

    /// Passes that get one log line per process.
    pub const MAX_LOGGED_PASSES: u64 = 8;

    /// Pass attachments sampled per process.
    pub const MAX_SAMPLED_PASSES: u64 = 4;

    /// Extra per-pipeline attachment samples per process.
    ///
    /// After the first [`MAX_SAMPLED_PASSES`] passes (the composition chain is
    /// always covered), the first sampled pass of each distinct pipeline is
    /// read back too, up to this many. This is what lets the census name the
    /// geometry pipeline whose draws produce pixels instead of re-sampling the
    /// composition chain. Bounded at eight extra readbacks per process.
    pub const MAX_PIPELINE_RT_SAMPLES: u64 = 8;

    /// Distinct pipeline ids the per-pipeline sample ledger remembers.
    const MAX_PIPELINE_RT_SAMPLED: usize = 32;

    /// Edge, in texels, of each bounded attachment sample block.
    ///
    /// Cycle 32: the probe used to read two 4x4 blocks (one corner, one
    /// centre), which could not see a centred logo, a HUD or any pixel outside
    /// those two windows. It now reads a whole-frame grid of these blocks.
    pub const SAMPLE_EDGE: u32 = 2;

    /// Grid points per axis: at most `SAMPLE_GRID_EDGE^2` blocks of
    /// [`SAMPLE_EDGE`]² texels, so at most 4,096 sampled texels for a 4-byte
    /// format.
    ///
    /// A 4K attachment is 8.3 M texels. The blocks are spread over the whole
    /// extent (first block at the top-left corner, last block flush with the
    /// bottom-right corner, the rest evenly spaced), so a 32-wide grid samples
    /// every ~124 texels in the first row and every ~68 rows: a 200-texel-wide
    /// logo, a HUD band or a text run anywhere in the frame reaches at least
    /// one window, while the old two-block plan could only see its two corners.
    pub const SAMPLE_GRID_EDGE: u32 = 32;

    /// Hard cap on the bytes one sampled pass reads back.
    ///
    /// Every plan is derived from it, so a pass can never allocate or copy more
    /// than this and a boot's readback stays bounded by
    /// [`MAX_SAMPLED_PASSES`] + [`MAX_PIPELINE_RT_SAMPLES`] passes.
    pub const MAX_SAMPLE_BYTES: usize = 16 * 1024;

    /// Samples kept in flight before the oldest is dropped.
    const MAX_PENDING_SAMPLES: usize =
        MAX_SAMPLED_PASSES as usize + MAX_PIPELINE_RT_SAMPLES as usize;

    /// Pipeline/attachment class rows the pass-class ledger retains.
    const MAX_PASS_CLASSES: usize = 32;

    /// Depth-state classifications kept for exact bind-time attribution.
    ///
    /// One host submission selects a pipeline per prepared op, so a ring of
    /// this size always covers a whole submission; the oldest entry is dropped
    /// beyond it, which can only downgrade a classification to "unclassified".
    const MAX_DEPTH_CLASSES: usize = 1024;

    /// Attachment handles whose contents a command in this process has written.
    ///
    /// Bounded so a long boot cannot grow it without limit. An evicted handle
    /// is treated as unknown, never as defined, so a later `Load` on it is
    /// promoted to `Clear` rather than reading undefined memory.
    const MAX_DEFINED_ATTACHMENTS: usize = 4096;

    static ENABLED: AtomicU8 = AtomicU8::new(0);

    /// Environment flag that arms the trace, read once.
    pub fn enabled() -> bool {
        match ENABLED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let value = enabled_from(std::env::var(STATE_TRACE_ENV).ok().as_deref());
                ENABLED.store(if value { 2 } else { 1 }, Ordering::Relaxed);
                value
            }
        }
    }

    /// Pure form of [`enabled`]: `1`, `true`, `on` or `yes` arm the trace.
    pub fn enabled_from(value: Option<&str>) -> bool {
        matches!(
            value.map(str::trim),
            Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
        )
    }

    /// How a `MTLDepthStencilState` came into existence.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum DepthClass {
        /// Built from an explicit wire/`DepthStencilState` value.
        Explicit,
        /// The host's hardcoded `Less` + depth-write default.
        Invented,
    }

    /// Which depth state one pass ended up with.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum DepthBind {
        /// No depth state was bound: either the pass has no depth attachment, or
        /// nothing on the wire asked for one, so Metal's default (compare
        /// `Always`, no depth writes) stayed in force.
        None = 0,
        /// A wire `SetDepthStencilState` bound the state.
        Wire = 1,
        /// A pipeline's explicit depth state bound the state.
        Explicit = 2,
        /// The host-invented default was refused, so Metal's own default
        /// (compare `Always`, no depth writes) stays in force.
        InventedSuppressed = 3,
    }

    impl DepthBind {
        const fn as_index(self) -> usize {
            self as usize
        }
    }

    /// One colour subresource a pass can sample after its encoder.
    ///
    /// A pass renders into one mip level and array slice of a texture that can
    /// be multisampled. Reading level 0 of a level-N attachment, or reading
    /// multisample storage as if it were single-sample, produces zeros that
    /// look like a colour verdict, so every field the reader needs to address
    /// the *rendered* subresource is carried here.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct SampleTarget {
        /// Live `id<MTLTexture>` owned by the device registry for this
        /// submission.
        pub texture: objc::Id,
        /// Texels of the sampled mip level along x (never the level-0 width).
        pub width: u32,
        /// Texels of the sampled mip level along y (never the level-0 height).
        pub height: u32,
        /// Bytes per texel of the attachment format.
        pub bytes_per_texel: u32,
        /// `MTLPixelFormat` code of the subresource, needed to build a
        /// single-sample resolve destination of the same format.
        pub pixel_format: usize,
        /// Mip level the attachment descriptor names.
        pub level: usize,
        /// Array slice the attachment descriptor names.
        pub slice: usize,
        /// `MTLTexture.sampleCount` of the subresource (`1` when resolved).
        pub sample_count: u32,
    }

    impl SampleTarget {
        /// One subresource of `texture`, sized to `level`'s extent.
        ///
        /// `width`/`height` are the texture's level-0 extent, so the sampled
        /// extent is `>> level`, floored at one texel. A level outside the
        /// texture is clamped rather than shifting by more than the word.
        pub(crate) fn of(
            texture: objc::Id,
            width: u32,
            height: u32,
            level: usize,
            slice: usize,
        ) -> Self {
            let shift = u32::try_from(level).unwrap_or(u32::MAX).min(31);
            // SAFETY: `texture` is a live `MTLTexture`; both properties are
            // immutable `NSUInteger` fields.
            let (pixel_format, sample_count) = unsafe {
                (
                    objc::msg_send_usize_0(texture, objc::sel(c"pixelFormat")),
                    objc::msg_send_usize_0(texture, objc::sel(c"sampleCount")),
                )
            };
            let format = PixelFormat::from_mtl_pixel_format(pixel_format);
            Self {
                texture,
                width: (width >> shift).max(1),
                height: (height >> shift).max(1),
                bytes_per_texel: format.map_or(0, |format| format.bytes_per_texel()),
                pixel_format,
                level,
                slice,
                sample_count: u32::try_from(sample_count).unwrap_or(0),
            }
        }
    }

    /// What one pass offers the after-pass sample: the attachment's own
    /// subresource, the descriptor's resolve texture (when it names one), and
    /// the store action that decides whether either still holds colour.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct PassSample {
        /// Colour attachment 0's rendered subresource.
        pub target: SampleTarget,
        /// The descriptor's `resolveTexture`, when it names one.
        pub resolve: Option<SampleTarget>,
        /// `MTLStoreAction` of colour attachment 0.
        pub store: usize,
    }

    /// Colour attachments one landing row carries.
    ///
    /// A v3 pass declares 1..=8 colour attachments; the row is bounded to the
    /// first four, which covers every observed title MRT layout without letting
    /// one pass grow telemetry without limit. Beyond the bound the row says
    /// `truncated` and the count stays exact.
    pub const MAX_LANDED_ATTACHMENTS: usize = 4;

    /// One colour attachment as the render-pass descriptor binds it.
    ///
    /// Every field is read back from the live descriptor: the index it is bound
    /// at, its pixel format, extent, and the load/store actions that decide
    /// whether the pass's exported colour survives. No texture address is
    /// carried.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct LandingTarget {
        /// Colour attachment index on the descriptor.
        pub index: u8,
        /// `MTLPixelFormat` code of the bound texture.
        pub format: usize,
        /// Level-0 width in texels.
        pub width: u32,
        /// Level-0 height in texels.
        pub height: u32,
        /// `MTLLoadAction` (`0..=2`).
        pub load: usize,
        /// `MTLStoreAction` (`0..=4`).
        pub store: usize,
        /// The descriptor really names a texture at this index.
        pub bound: bool,
    }

    /// One colour attachment a pipeline state declares for fragment export.
    ///
    /// This is the pipeline's half of the landing verdict: which target index
    /// it was compiled for, the format it requires and the baked blend state
    /// that can still zero the export. It is read at compile time, before any
    /// pass is encoded.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct PipelineExport {
        /// Colour attachment index the pipeline declares.
        pub index: u8,
        /// `MTLPixelFormat` the pipeline requires at this index.
        pub format: usize,
        /// `MTLColorWriteMask` bits baked for this target.
        pub write_mask: u8,
        /// `BlendEnable` baked for this target.
        pub blend_enabled: bool,
        /// Source colour factor is `Zero`.
        pub src_zero: bool,
        /// Destination colour factor is `Zero`.
        pub dst_zero: bool,
        /// Colour blend operation is `Add`.
        pub color_op_add: bool,
        /// D3D12 source colour factor code (`0` when no blend state).
        pub src_color: u16,
        /// D3D12 destination colour factor code (`0` when no blend state).
        pub dst_color: u16,
        /// D3D12 colour blend operation code (`0` when no blend state).
        pub color_op: u16,
    }

    /// The bounded fragment-export facts of one compiled pipeline state.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct PipelineLanding {
        /// Declared colour exports, index order.
        pub exports: [PipelineExport; MAX_LANDED_ATTACHMENTS],
        /// Declared exports retained (at most [`MAX_LANDED_ATTACHMENTS`]).
        pub count: u8,
        /// Colour attachments the pipeline declares, including truncated ones.
        pub declared: u8,
    }

    /// Bounded fragment-export facts of the pipeline states compiled so far.
    ///
    /// Keyed by the `MTLRenderPipelineState` object, which is the identity
    /// `set_pipeline_state` receives on the v3 path. Recording is unconditional
    /// (a pipeline can be compiled before the trace is armed) but capped at
    /// [`MAX_PIPELINE_LANDINGS`]; an object past the cap reads as unrecorded,
    /// which a landing row names instead of guessing.
    const MAX_PIPELINE_LANDINGS: usize = 64;

    static PIPELINE_LANDINGS: OnceLock<Mutex<Vec<(usize, PipelineLanding)>>> = OnceLock::new();

    fn pipeline_landings() -> &'static Mutex<Vec<(usize, PipelineLanding)>> {
        PIPELINE_LANDINGS.get_or_init(|| Mutex::new(Vec::new()))
    }

    /// Records the export facts a compiled pipeline state will run with.
    ///
    /// `state` is the live `MTLRenderPipelineState`; `formats` are the colour
    /// formats it was compiled for; `blend` is the baked D3D12 blend state, or
    /// `None` when the pipeline keeps Metal's no-blend, full-write-mask
    /// default. Called once per compiled pipeline.
    pub(crate) fn note_pipeline_landing(
        state: objc::Id,
        formats: &[PixelFormat],
        blend: Option<&BlendState>,
    ) {
        if state.is_null() {
            return;
        }
        let mut landing = PipelineLanding {
            declared: u8::try_from(formats.len()).unwrap_or(u8::MAX),
            ..PipelineLanding::default()
        };
        for (index, format) in formats
            .iter()
            .take(MAX_LANDED_ATTACHMENTS)
            .enumerate()
        {
            let entry = blend.and_then(|blend| {
                if blend.independent_blend {
                    blend.attachments.get(index)
                } else {
                    blend.attachments.first()
                }
            });
            landing.exports[index] = PipelineExport {
                index: u8::try_from(index).unwrap_or(u8::MAX),
                format: format.mtl_pixel_format(),
                write_mask: entry.map_or(0x0f, |entry| entry.write_mask & 0x0f),
                blend_enabled: entry.is_some_and(|entry| entry.enable),
                src_zero: entry.is_some_and(|entry| entry.src_color == BlendFactor::Zero),
                dst_zero: entry.is_some_and(|entry| entry.dst_color == BlendFactor::Zero),
                color_op_add: entry.is_none_or(|entry| entry.color_op == BlendOperation::Add),
                src_color: entry.map_or(0, |entry| entry.src_color.code()),
                dst_color: entry.map_or(0, |entry| entry.dst_color.code()),
                color_op: entry.map_or(0, |entry| entry.color_op.code()),
            };
            landing.count = u8::try_from(index + 1).unwrap_or(u8::MAX);
        }
        let key = state as usize;
        let Ok(mut rows) = pipeline_landings().lock() else {
            return;
        };
        if let Some(row) = rows.iter_mut().find(|(seen, _)| *seen == key) {
            row.1 = landing;
            return;
        }
        if rows.len() < MAX_PIPELINE_LANDINGS {
            rows.push((key, landing));
        }
    }

    /// The export facts recorded for `state`, when it fit the bound.
    pub(crate) fn pipeline_landing_for(state: objc::Id) -> Option<PipelineLanding> {
        if state.is_null() {
            return None;
        }
        let key = state as usize;
        pipeline_landings()
            .lock()
            .ok()
            .and_then(|rows| rows.iter().find(|(seen, _)| *seen == key).map(|(_, l)| *l))
    }

    /// Clears the pipeline-landing ledger (tests).
    #[cfg(test)]
    fn reset_pipeline_landings() {
        if let Ok(mut rows) = pipeline_landings().lock() {
            rows.clear();
        }
    }

    /// Attachment state read back from the live `MTLRenderPassDescriptor`.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct PassInfo {
        /// Colour attachments configured on the descriptor.
        pub color_attachments: u32,
        /// Format of colour attachment 0.
        pub color_format: Option<PixelFormat>,
        /// `MTLLoadAction` of colour attachment 0 (`0..=2`).
        pub color_load: usize,
        /// `MTLStoreAction` of colour attachment 0 (`0..=4`).
        pub color_store: usize,
        /// Whether the pass carries a depth attachment.
        pub depth_attachment: bool,
        /// `MTLLoadAction` of the depth attachment (`0..=2`).
        pub depth_load: usize,
        /// `MTLPixelFormat` of the depth attachment (`0` when absent).
        pub depth_format: usize,
        /// Colour attachment 0's own subresource, when its format is cheap to
        /// read back.
        pub sample: Option<SampleTarget>,
        /// The descriptor's `resolveTexture` for colour attachment 0, when the
        /// pass already resolved its multisample storage into one.
        pub resolve: Option<SampleTarget>,
        /// Every bound colour attachment's own subresource, bounded to
        /// [`MAX_LANDED_ATTACHMENTS`]. The C69 framegraph probe names them by
        /// ordinal, format, extent, level and slice; only index 0 is sampled.
        pub color_targets: [Option<SampleTarget>; MAX_LANDED_ATTACHMENTS],
        /// The bound depth texture's subresource, when the pass has one. The
        /// C69 framegraph probe names it; it is never sampled.
        pub depth_target: Option<SampleTarget>,
        /// The first [`MAX_LANDED_ATTACHMENTS`] colour attachments as bound.
        pub landing: [LandingTarget; MAX_LANDED_ATTACHMENTS],
    }

    /// What the frame probe may read after a pass, and how.
    ///
    /// The decision is pure: it reads the numbers the descriptor and its
    /// attachment texture expose and names one of four outcomes. A
    /// multisampled attachment is never read as single-sample storage.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum SamplePlan {
        /// Read the attachment's own subresource: it is single-sample.
        Direct,
        /// Read the pass's own resolve texture: it already holds the resolved
        /// colour and the multisample storage is not preserved.
        Resolved,
        /// Resolve the multisample attachment into a single-sample scratch,
        /// then read that.
        ResolveToScratch,
        /// The subresource cannot be read. The word names why, so the skip is
        /// never published as a zero byte count.
        Skip(&'static str),
    }

    /// Fixed skip word: the attachment is smaller than one sample block.
    pub const SAMPLE_SKIP_EXTENT: &str = "sample_extent_too_small";
    /// Fixed skip word: the pixel format has no 4/8-byte readback form.
    pub const SAMPLE_SKIP_FORMAT: &str = "sample_format_unsupported";
    /// Fixed skip word: a multisampled attachment whose pass discards it, so
    /// nothing is left to read.
    pub const SAMPLE_SKIP_MSAA_DONT_CARE: &str = "msaa_dont_care_store";
    /// Fixed skip word: a multisampled attachment whose pass resolved it into
    /// a texture the descriptor does not name.
    pub const SAMPLE_SKIP_MSAA_NO_RESOLVE: &str = "msaa_no_resolve_path";
    /// Fixed skip word: the pass stores its colour attachment `DontCare`, so
    /// the attachment's contents after the pass are undefined.
    pub const SAMPLE_SKIP_COLOR_DONT_CARE: &str = "color_store_dont_care";
    /// Fixed skip word: the multisample resolve could not be encoded.
    pub const SAMPLE_SKIP_RESOLVE_FAILED: &str = "msaa_resolve_failed";

    /// Decides how one colour attachment is read after its pass.
    ///
    /// `store` is the attachment's `MTLStoreAction`, `has_resolve` whether the
    /// descriptor names a `resolveTexture`, and `bytes_per_texel`/extent the
    /// shape the readback blit needs. A single-sample attachment is read in
    /// place; a multisampled one is read from its resolve texture when the
    /// pass produced one, resolved into a scratch texture when the pass kept
    /// its samples, and skipped by name otherwise.
    pub(crate) fn sample_plan(
        sample_count: u32,
        store: usize,
        has_resolve: bool,
        bytes_per_texel: u32,
        width: u32,
        height: u32,
    ) -> SamplePlan {
        if width < SAMPLE_EDGE || height < SAMPLE_EDGE {
            return SamplePlan::Skip(SAMPLE_SKIP_EXTENT);
        }
        if !matches!(bytes_per_texel, 4 | 8) {
            return SamplePlan::Skip(SAMPLE_SKIP_FORMAT);
        }
        if sample_count <= 1 {
            if store == super::MTL_STORE_ACTION_DONT_CARE {
                // A single-sample `DontCare` attachment's contents after the
                // pass are undefined; reading them would publish undefined
                // memory as a colour verdict.
                return SamplePlan::Skip(SAMPLE_SKIP_COLOR_DONT_CARE);
            }
            return SamplePlan::Direct;
        }
        match store {
            // The samples were kept, so the host can resolve them itself.
            super::MTL_STORE_ACTION_STORE => SamplePlan::ResolveToScratch,
            super::MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE => {
                if has_resolve {
                    SamplePlan::Resolved
                } else {
                    SamplePlan::ResolveToScratch
                }
            }
            // The samples were resolved and then discarded: only the resolve
            // texture holds the colour.
            super::MTL_STORE_ACTION_MULTISAMPLE_RESOLVE => {
                if has_resolve {
                    SamplePlan::Resolved
                } else {
                    SamplePlan::Skip(SAMPLE_SKIP_MSAA_NO_RESOLVE)
                }
            }
            _ => SamplePlan::Skip(SAMPLE_SKIP_MSAA_DONT_CARE),
        }
    }

    /// Skip word: the sampled subresource's format has no luma verdict.
    ///
    /// The byte verdict was still read (`pass_nonzero_after_draw`,
    /// `pass_sample_bytes`); only the pixel fields are unavailable, and this
    /// named reason stands beside `pass_pixel_verdict_known: false` instead of a
    /// fabricated zero.
    pub const SAMPLE_PIXEL_SKIP_FORMAT: &str = "pixel_format_not_rgba8";

    /// One pass's bounded whole-frame sample plan.
    ///
    /// The plan is pure: `sample_grid` derives it from the subresource's byte
    /// width alone, so the encoder, the reader and the unit tests agree on the
    /// exact block count, byte count and destination layout.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct SampleGrid {
        /// Texels per block edge.
        pub(crate) block: u32,
        /// Blocks per axis.
        pub(crate) grid: u32,
        /// Sampled texels (`block^2 * grid^2`).
        pub(crate) pixels: u32,
        /// Bytes per texel of the sampled format.
        pub(crate) bytes_per_texel: u32,
        /// Bytes the pass reads back (`pixels * bytes_per_texel`).
        pub(crate) len: usize,
    }

    impl SampleGrid {
        /// Bytes one block occupies in the readback buffer.
        pub(crate) fn block_bytes(self) -> usize {
            (self.block as usize) * (self.block as usize) * self.bytes_per_texel as usize
        }

        /// Destination row pitch, in bytes, of one block.
        pub(crate) fn row_bytes(self) -> usize {
            self.block as usize * self.bytes_per_texel as usize
        }

        /// Index of the block whose origin is nearest the attachment centre.
        pub(crate) fn centre_block(self) -> usize {
            let middle = (self.grid / 2) as usize;
            middle * self.grid as usize + middle
        }
    }

    /// The bounded whole-frame grid for one colour subresource.
    ///
    /// `None` when the subresource is smaller than one block or its format has
    /// no cheap 4-byte/8-byte-per-texel readback: the caller turns that into a
    /// named skip, never a zero byte count. Otherwise the grid is
    /// `SAMPLE_GRID_EDGE` blocks per axis, shrunk until `MAX_SAMPLE_BYTES`
    /// holds and never wider than the extent, so a small attachment cannot be
    /// sampled with duplicated windows.
    pub(crate) fn sample_grid(bytes_per_texel: u32, width: u32, height: u32) -> Option<SampleGrid> {
        if width < SAMPLE_EDGE || height < SAMPLE_EDGE {
            return None;
        }
        if !matches!(bytes_per_texel, 4 | 8) {
            return None;
        }
        let block = SAMPLE_EDGE;
        let block_bytes = (block as usize) * (block as usize) * bytes_per_texel as usize;
        let budget_blocks = (MAX_SAMPLE_BYTES / block_bytes) as u32;
        let grid = u32::isqrt(budget_blocks)
            .min(SAMPLE_GRID_EDGE)
            .min(width - block + 1)
            .min(height - block + 1)
            .max(1);
        let pixels = grid * grid * block * block;
        let len = pixels as usize * bytes_per_texel as usize;
        (len <= MAX_SAMPLE_BYTES).then_some(SampleGrid {
            block,
            grid,
            pixels,
            bytes_per_texel,
            len,
        })
    }

    /// Source texel origin of block `index` along one axis.
    ///
    /// Index `0` is the low edge; index `grid - 1` is flush with the high edge
    /// (`extent - block`), so the grid always reaches the opposite corner
    /// instead of stopping short of it. The origins are evenly spaced in
    /// between.
    pub(crate) fn sample_block_origin(index: u32, grid: u32, extent: u32, block: u32) -> u32 {
        let span = extent.saturating_sub(block);
        if grid <= 1 || span == 0 {
            return 0;
        }
        let offset = u64::from(index) * u64::from(span) / u64::from(grid - 1);
        u32::try_from(offset).unwrap_or(span).min(span)
    }

    /// Destination byte offset of block `(column, row)` in the readback buffer.
    ///
    /// Blocks are packed contiguously in row-major grid order, so a block's own
    /// rows use [`SampleGrid::row_bytes`] as the destination pitch.
    pub(crate) fn sample_block_offset(grid: SampleGrid, column: u32, row: u32) -> usize {
        let index = row as usize * grid.grid as usize + column as usize;
        index * grid.block_bytes()
    }

    /// Gathers the same buffer the GPU blits fill, from a tightly packed CPU
    /// image.
    ///
    /// This is the CPU mirror of [`Self::sample_block_origin`] plus
    /// [`Self::sample_block_offset`]: the unit tests prove the frame coverage
    /// (corners, centre, last row/column) against it without a device, and the
    /// encoder uses the same origins to address its blits.
    #[cfg(test)]
    pub(crate) fn gather_sample_grid(
        source: &[u8],
        width: u32,
        height: u32,
        grid: SampleGrid,
    ) -> Vec<u8> {
        let row_bytes = width as usize * grid.bytes_per_texel as usize;
        let mut out = vec![0u8; grid.len];
        for row in 0..grid.grid {
            let y = sample_block_origin(row, grid.grid, height, grid.block);
            for column in 0..grid.grid {
                let x = sample_block_origin(column, grid.grid, width, grid.block);
                let offset = sample_block_offset(grid, column, row);
                for line in 0..grid.block as usize {
                    let src = (y as usize + line) * row_bytes
                        + x as usize * grid.bytes_per_texel as usize;
                    let dst = offset + line * grid.row_bytes();
                    let len = grid.row_bytes();
                    if let (Some(from), Some(to)) =
                        (source.get(src..src + len), out.get_mut(dst..dst + len))
                    {
                        to.copy_from_slice(from);
                    }
                }
            }
        }
        out
    }

    /// The colour verdict of one sampled pass buffer.
    ///
    /// `unique_luma_buckets`, the per-channel min/max/mean and the byte counts
    /// come from [`crate::macos::present::analyze_pixels`], the classifier the
    /// swapchain probe already publishes, measured against transparent black
    /// (class `0`). `nonzero_pixels` counts texels with at least one non-zero
    /// byte, so an opaque-black pixel is non-zero storage but one luma class.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct SampleColorVerdict {
        /// Sampled texels.
        pub pixels: u32,
        /// Sampled texels with at least one non-zero byte.
        pub nonzero_pixels: u32,
        /// Distinct colour classes: class `0` is black, one class per content
        /// luma bucket (see
        /// [`crate::macos::present::FrameProbeSample::unique_luma_buckets`]).
        pub unique_luma_buckets: u32,
        /// Per-channel minimum, canonical RGBA.
        pub min_rgba: [u8; 4],
        /// Per-channel maximum, canonical RGBA.
        pub max_rgba: [u8; 4],
        /// Per-channel integer mean, canonical RGBA.
        pub mean_rgba: [u8; 4],
        /// Bytes in the sample that were non-zero.
        pub nonzero_bytes: u64,
        /// Distinct byte values in the sample.
        pub distinct_values: u64,
    }

    /// Measures a sampled pass buffer, or `None` for a non-RGBA8 format.
    ///
    /// A half-float or depth subresource still yields a byte verdict through
    /// the counters; only the pixel fields are unavailable, and the caller
    /// publishes that as a named reason instead of a fabricated zero.
    pub(crate) fn analyze_sample(
        bytes: &[u8],
        grid: SampleGrid,
        order: Option<PixelOrder>,
    ) -> Option<SampleColorVerdict> {
        let order = order?;
        if grid.bytes_per_texel != 4 {
            return None;
        }
        let mut pixels = Vec::with_capacity(grid.pixels as usize);
        let mut nonzero_pixels = 0u32;
        for texel in bytes.chunks_exact(4) {
            let pixel = [texel[0], texel[1], texel[2], texel[3]];
            if texel.iter().any(|byte| *byte != 0) {
                nonzero_pixels = nonzero_pixels.saturating_add(1);
            }
            pixels.push(pixel);
        }
        let sample = analyze_pixels(&pixels, order, [0, 0, 0, 0], 0);
        Some(SampleColorVerdict {
            pixels: u32::try_from(sample.probe_pixels).unwrap_or(u32::MAX),
            nonzero_pixels,
            unique_luma_buckets: sample.unique_luma_buckets,
            min_rgba: sample.min_rgba,
            max_rgba: sample.max_rgba,
            mean_rgba: sample.mean_rgba,
            nonzero_bytes: sample.nonzero_bytes,
            distinct_values: count_bytes(bytes).1,
        })
    }

    /// Colour-landing counters for one pass.
    ///
    /// A draw is *reachable* when a colour attachment is bound at index 0, the
    /// pipeline declares an export for index 0, its write mask keeps at least
    /// one channel, and the blend state cannot multiply the export to zero.
    /// Every other draw is counted by the one reason that names the drop, so a
    /// zero pixel verdict is always explained.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct LandingFacts {
        draws: u64,
        indexed_draws: u64,
        nonindexed_draws: u64,
        reachable: u64,
        no_attachment: u64,
        export_missing: u64,
        write_mask_zero: u64,
        blend_zero: u64,
        format_mismatch: u64,
        store_discarded: u64,
    }

    /// Fixed verdict word: the export reaches the bound attachment.
    pub const LANDING_LANDED: &str = "landed";
    /// Fixed verdict word: the pass bound no colour attachment at index 0.
    pub const LANDING_NO_ATTACHMENT: &str = "no-colour-attachment";
    /// Fixed verdict word: the pipeline declares no export for index 0.
    pub const LANDING_EXPORT_MISSING: &str = "export-missing";
    /// Fixed verdict word: the bound pipeline's write mask keeps no channel.
    pub const LANDING_WRITE_MASK_ZERO: &str = "write-mask-zero";
    /// Fixed verdict word: the blend state multiplies the export to zero.
    pub const LANDING_BLEND_ZERO: &str = "blend-zero";
    /// Fixed verdict word: the pipeline's format disagrees with the bound one.
    pub const LANDING_FORMAT_MISMATCH: &str = "format-mismatch";
    /// Fixed verdict word: every draw reached, but the store discards the pass.
    pub const LANDING_STORE_DISCARDED: &str = "store-dont-care";

    impl LandingFacts {
        /// The one verdict word this pass's draws support.
        fn verdict(&self) -> &'static str {
            if self.reachable > 0 {
                if self.store_discarded > 0 {
                    LANDING_STORE_DISCARDED
                } else {
                    LANDING_LANDED
                }
            } else if self.no_attachment > 0 {
                LANDING_NO_ATTACHMENT
            } else if self.export_missing > 0 {
                LANDING_EXPORT_MISSING
            } else if self.write_mask_zero > 0 {
                LANDING_WRITE_MASK_ZERO
            } else if self.blend_zero > 0 {
                LANDING_BLEND_ZERO
            } else if self.format_mismatch > 0 {
                LANDING_FORMAT_MISMATCH
            } else {
                LANDING_LANDED
            }
        }

        /// Draws that reached no colour attachment, by any named reason.
        fn unreachable(&self) -> u64 {
            self.no_attachment
                .saturating_add(self.export_missing)
                .saturating_add(self.write_mask_zero)
                .saturating_add(self.blend_zero)
                .saturating_add(self.format_mismatch)
        }
    }

    /// Encoder state accumulated for one pass.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct PassState {
        info: PassInfo,
        draws: u32,
        topology: [u32; 5],
        depth: DepthBind,
        cull: Option<CullMode>,
        winding: Option<FrontFaceWinding>,
        /// Class of the pass's first colour attachment.
        attachment: &'static str,
        /// Source of the encoder's current rasterizer state. [`RasterizerSource::Default`]
        /// until a wire or pipeline state is applied.
        raster_source: RasterizerSource,
        /// Fragment-export facts of the bound pipeline, when it was recorded.
        landing: Option<PipelineLanding>,
        /// Per-pass colour-landing counters.
        landing_facts: LandingFacts,
        /// Distinct wire pipeline ids encoded in this pass, first-encoded order.
        pipelines: [u64; 4],
        /// Pipelines retained in [`Self::pipelines`].
        pipeline_count: u8,
        /// Whether the ordinary `VICTORY_METAL_STATE_TRACE` accounting may
        /// consume this pass. `false` when only the C69 framegraph probe armed
        /// the encoder, so no ordinary counter or line is perturbed.
        ordinary: bool,
    }

    /// A retained pass attachment sample that has not completed yet.
    ///
    /// The handles are stored as `usize` because the process-wide report is
    /// a `Sync` static and a raw Objective-C pointer is not `Send`.
    pub(crate) struct PendingSample {
        /// Retained `MTLCommandBuffer` whose completion gates the read.
        pub(crate) cb: usize,
        /// Retained shared `MTLBuffer` holding the whole sample grid.
        pub(crate) buffer: usize,
        /// Retained single-sample resolve scratch the sample read from, or `0`
        /// when the attachment was read in place.
        pub(crate) scratch: usize,
        /// The pass's bounded grid: block size, block count and exact byte
        /// count (`SAMPLE_EDGE`, `SAMPLE_GRID_EDGE` and `MAX_SAMPLE_BYTES`
        /// bound every field).
        pub(crate) grid: SampleGrid,
        /// Byte order of the sampled format, `None` when it is not an RGBA8
        /// colour format (the byte verdict still stands, the pixel verdict is
        /// then unavailable and named).
        pub(crate) order: Option<PixelOrder>,
        /// Wire pipeline handle the sampled pass encoded with.
        pub(crate) pipeline_id: u64,
        pub(crate) audit: Option<(crate::macos::trace::AuditPoint, usize, [u32; 4])>,
        /// Whether the ordinary trace accounting may consume this sample.
        /// `false` when only the C69 framegraph probe queued it.
        pub(crate) ordinary: bool,
        /// The C69 framegraph tag, when this sample belongs to a probed frame.
        pub(crate) framegraph: Option<crate::macos::framegraph::FrameGraphTag>,
    }

    impl PendingSample {
        fn release(&self) {
            let cb = self.cb as objc::Id;
            let buffer = self.buffer as objc::Id;
            if !cb.is_null() {
                // SAFETY: `cb` was retained by the recorder and is released
                // exactly once here.
                unsafe { objc::msg_send_void_0(cb, objc::sel(c"release")) };
            }
            if !buffer.is_null() {
                // SAFETY: `buffer` was retained by the recorder and is released
                // exactly once here.
                unsafe { objc::msg_send_void_0(buffer, objc::sel(c"release")) };
            }
            crate::macos::render::release_scratch(self.scratch);
        }
    }

    /// Bounded pass summary for telemetry.
    #[derive(Debug, Clone, Copy, Default)]
    pub struct PassLine {
        /// Draws encoded in the pass.
        pub draws: u32,
        /// Colour attachments on the descriptor.
        pub color_attachments: u32,
        /// Colour attachment 0 format.
        pub color_format: &'static str,
        /// Colour attachment 0 load action.
        pub color_load: &'static str,
        /// Colour attachment 0 store action.
        pub color_store: &'static str,
        /// Whether the pass has a depth attachment.
        pub depth_attachment: bool,
        /// Depth load action.
        pub depth_load: &'static str,
        /// Depth attachment format.
        pub depth_format: &'static str,
        /// Which depth state the pass ran with.
        pub depth_bind: &'static str,
        /// Cull mode the encoder carried.
        pub cull: &'static str,
        /// Front-face winding the encoder carried.
        pub winding: &'static str,
        /// Topology of the pass's draws (`mixed` when they differ).
        pub topology: &'static str,
        /// One-word colour-landing verdict for the pass.
        pub landing: &'static str,
        /// Pipeline's fragment-export index the verdict compares (`0`).
        pub landing_export: u32,
        /// Pipeline's baked write mask for that export.
        pub landing_mask: u32,
        /// Indexed (and rect-list) draws the landing ledger counted.
        pub landing_indexed: u64,
        /// Non-indexed draws the landing ledger counted.
        pub landing_nonindexed: u64,
        /// Draws whose export reaches the bound attachment.
        pub landing_reachable: u64,
        /// Draws that reach no colour attachment.
        pub landing_unreachable: u64,
    }

    impl PassLine {
        /// One bounded log line, counts and class names only.
        pub fn line(&self) -> String {
            format!(
                "state_trace_pass draws={} color={} format={} load={} store={} \
                 depth={} dformat={} dload={} dstate={} cull={} winding={} topology={} \
                 landing={} export={} mask=0x{:x} indexed={} nonindexed={} \
                 reachable={} unreachable={}",
                self.draws,
                self.color_attachments,
                self.color_format,
                self.color_load,
                self.color_store,
                u8::from(self.depth_attachment),
                self.depth_format,
                self.depth_load,
                self.depth_bind,
                self.cull,
                self.winding,
                self.topology,
                self.landing,
                self.landing_export,
                self.landing_mask,
                self.landing_indexed,
                self.landing_nonindexed,
                self.landing_reachable,
                self.landing_unreachable,
            )
        }
    }

    /// Aggregate encoder-state report published as `state_trace` in telemetry.
    #[derive(Debug, Clone, Default)]
    pub struct StateTraceReport {
        /// Whether the trace was armed.
        pub enabled: bool,
        /// Render passes described.
        pub passes: u64,
        /// Draws encoded inside those passes.
        pub draws: u64,
        /// Draws per `MTLPrimitiveType` (point, line, line strip, triangle,
        /// triangle strip).
        pub topology: [u64; 5],
        /// Colour attachments summed over every pass.
        pub color_attachments: u64,
        /// Colour attachment 0 load actions (don't care, load, clear).
        pub color_load: [u64; 3],
        /// Colour attachment 0 store actions (don't care, store).
        pub color_store: [u64; 2],
        /// Passes with a depth attachment.
        pub depth_attachment_passes: u64,
        /// Depth load actions (don't care, load, clear).
        pub depth_load: [u64; 3],
        /// Depth `Load`s promoted to `Clear` because the attachment was never
        /// written in this process.
        pub depth_load_promoted_to_clear: u64,
        /// Depth state per pass (none, wire, explicit, invented suppressed).
        pub depth_bind: [u64; 4],
        /// Colour attachments a wire blend state was baked into.
        pub blend_baked_attachments: u64,
        /// Baked attachments with `BlendEnable`.
        pub blend_enabled: u64,
        /// Baked attachments without `BlendEnable`.
        pub blend_disabled: u64,
        /// Baked attachments whose D3D12 write mask was `0`.
        pub blend_write_mask_zero: u64,
        /// Baked attachments whose D3D12 write mask was `0xf`.
        pub blend_write_mask_full: u64,
        /// Baked attachments with a partial write mask.
        pub blend_write_mask_partial: u64,
        /// Non-default rasterizer applications (wire or pipeline).
        pub rasterizer_applied: u64,
        /// Cull mode in force for each encoded draw (none, front, back).
        ///
        /// This is per draw, so `cull_none == draws` says the title's draws ran
        /// with culling disabled — including Metal's default when nothing was
        /// applied. The pass line names which source decided it.
        pub cull: [u64; 3],
        /// Front-face winding in force for each encoded draw (clockwise,
        /// counter-clockwise).
        pub winding: [u64; 2],
        /// Pass attachments sampled after their encoder.
        pub pass_sampled_passes: u64,
        /// Non-zero bytes in the most recent completed sample.
        pub pass_nonzero_after_draw: u64,
        /// Bytes in that sample.
        pub pass_sample_bytes: u64,
        /// Distinct byte values in that sample.
        pub pass_sample_distinct_values: u64,
        /// Non-zero bytes in the sample's top-left window (block `0`).
        ///
        /// Cycle 32 kept the key: with the whole-frame grid it names the block
        /// whose origin is the attachment's `(0,0)` corner.
        pub pass_corner_nonzero: u64,
        /// Non-zero bytes in the window nearest the attachment centre.
        ///
        /// Cycle 32 kept the key: it names the grid block whose origin is the
        /// middle of the grid, not a second fixed 4x4 patch.
        pub pass_centre_nonzero: u64,
        /// Cycle 32: sampled texels in the last completed pass sample.
        pub pass_sample_pixels: u32,
        /// Cycle 32: sampled texels with at least one non-zero byte.
        pub pass_nonzero_pixels: u32,
        /// Cycle 32: distinct colour classes of the last sample (class `0` is
        /// black, one class per content luma bucket).
        pub pass_sample_luma_buckets: u32,
        /// Cycle 32: per-channel minimum of the last sample, canonical RGBA.
        pub pass_min_rgba: [u8; 4],
        /// Cycle 32: per-channel maximum of the last sample, canonical RGBA.
        pub pass_max_rgba: [u8; 4],
        /// Cycle 32: per-channel mean of the last sample, canonical RGBA.
        pub pass_mean_rgba: [u8; 4],
        /// Cycle 32: whether the pixel fields above are a measurement. `false`
        /// means no sample completed or its format has no luma verdict; the
        /// reason word is then [`Self::pass_pixel_skip_reason`], never a zero.
        pub pass_pixel_verdict_known: bool,
        /// Cycle 32: fixed reason word when the pixel verdict is unavailable
        /// (`none` when it is known).
        pub pass_pixel_skip_reason: &'static str,
        /// Samples encoded but not complete at report time.
        pub pass_samples_pending: u64,
        /// Samples that could not be encoded or read.
        pub pass_sample_failures: u64,
        /// Samples deliberately not attempted because the subresource could not
        /// be read. A skip is never a zero byte count.
        pub pass_sample_skips: u64,
        /// The last skip's fixed reason word, or `none` when nothing skipped.
        pub pass_sample_skip_reason: &'static str,
        /// Multisampled attachments resolved into a single-sample scratch
        /// before the read.
        pub pass_msaa_resolves: u64,
        /// Drawn passes whose colour attachment stored `DontCare` and that the
        /// sample ledger reached. The pair is a named defect: the attachment's
        /// contents after the pass are undefined.
        pub color_store_dont_care_sampled: u64,
        /// Surface passes whose colour `DontCare` store was promoted to `Store`
        /// before the encoder ran, so the presented colour is not discarded.
        pub surface_store_promoted: u64,
        /// Passes that encoded at least one draw and contributed a landing row.
        pub landing_passes: u64,
        /// Draws folded into the landing ledger.
        pub landing_draws: u64,
        /// Draws whose fragment export reaches the bound colour attachment.
        pub landing_reachable_draws: u64,
        /// Draws that reach no colour attachment, by any named reason.
        pub landing_unreachable_draws: u64,
        /// Indexed (and rect-list) draws in the landing ledger.
        pub landing_indexed_draws: u64,
        /// Non-indexed draws in the landing ledger.
        pub landing_nonindexed_draws: u64,
        /// Draws with no colour attachment bound at index 0.
        pub landing_no_attachment_draws: u64,
        /// Draws whose pipeline declares no export for index 0.
        pub landing_export_missing_draws: u64,
        /// Draws whose pipeline write mask keeps no channel.
        pub landing_write_mask_zero_draws: u64,
        /// Draws a blend state multiplies to zero.
        pub landing_blend_zero_draws: u64,
        /// Draws whose pipeline format disagrees with the bound attachment.
        pub landing_format_mismatch_draws: u64,
        /// Reachable draws whose attachment store discards the pass.
        pub landing_store_discarded_draws: u64,
        /// Bounded per-pass/pipeline colour-landing rows.
        pub landing_rows: Vec<LandingRow>,
        /// Distinct landing rows dropped after the bound was reached.
        pub landing_dropped_rows: u64,
        /// Last bounded pass summary (a pass with at least one draw).
        pub last_pass: Option<PassLine>,
        /// Latest bounded failure reason.
        pub failure: Option<String>,
    }

    /// One bounded per-pass/pipeline colour-landing row.
    ///
    /// It names the colour attachment actually bound (index 0 carries the
    /// verdict), the pipeline's export target and write mask, the blend state
    /// that can still zero it, the store action, and whether the export can
    /// reach the attachment. Both indexed and non-indexed draws are counted.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct LandingRow {
        /// Wire pipeline id whose draws this row describes (`0` when unknown).
        pub pipeline_id: u64,
        /// Metal pixel-format name of attachment 0.
        pub format: &'static str,
        /// Attachment 0 width in texels.
        pub width: u32,
        /// Attachment 0 height in texels.
        pub height: u32,
        /// Colour attachments bound on the pass descriptor.
        pub attachments: u32,
        /// Attachment 0 load action word.
        pub load: &'static str,
        /// Attachment 0 store action word.
        pub store: &'static str,
        /// Pipeline export index this row's verdict compares (`0`).
        pub export_index: u32,
        /// Pipeline write mask for export 0.
        pub write_mask: u32,
        /// Whether blending is baked for export 0.
        pub blend_enabled: bool,
        /// Baked source colour factor word (`none` when blending is absent).
        pub src_factor: &'static str,
        /// Baked destination colour factor word.
        pub dst_factor: &'static str,
        /// Baked colour blend operation word.
        pub op: &'static str,
        /// `indexed`, `non-indexed` or `mixed`.
        pub style: &'static str,
        /// One-word landing verdict.
        pub verdict: &'static str,
        /// Passes folded into this row.
        pub passes: u64,
        /// Draws folded into this row.
        pub draws: u64,
        /// Indexed draws in this row.
        pub indexed_draws: u64,
        /// Non-indexed draws in this row.
        pub nonindexed_draws: u64,
        /// Draws reaching attachment 0.
        pub reachable: u64,
        /// Draws that reach no colour attachment.
        pub unreachable: u64,
    }

    impl LandingRow {
        /// One stable `landing verdict: ...` line, counts and class names only.
        pub fn line(&self) -> String {
            format!(
                "landing verdict: pipeline={} target=color0 export={} mask=0x{:x} \
                 blend={} src={} dst={} op={} format={} extent={}x{} bound={} load={} store={} style={} \
                 passes={} draws={} indexed={} nonindexed={} reachable={} unreachable={} verdict={}",
                self.pipeline_id,
                self.export_index,
                self.write_mask,
                u8::from(self.blend_enabled),
                self.src_factor,
                self.dst_factor,
                self.op,
                self.format,
                self.width,
                self.height,
                self.attachments,
                self.load,
                self.store,
                self.style,
                self.passes,
                self.draws,
                self.indexed_draws,
                self.nonindexed_draws,
                self.reachable,
                self.unreachable,
                self.verdict,
            )
        }

        fn json_value(&self) -> String {
            format!(
                "{{\"pipeline_id\": {}, \"format\": \"{}\", \"width\": {}, \"height\": {}, \
                 \"attachments\": {}, \"load\": \"{}\", \"store\": \"{}\", \
                 \"export_index\": {}, \"write_mask\": {}, \"blend_enabled\": {}, \
                 \"src_factor\": \"{}\", \"dst_factor\": \"{}\", \"op\": \"{}\", \
                 \"style\": \"{}\", \"verdict\": \"{}\", \"passes\": {}, \"draws\": {}, \
                 \"indexed_draws\": {}, \"nonindexed_draws\": {}, \"reachable\": {}, \
                 \"unreachable\": {}}}",
                self.pipeline_id,
                self.format,
                self.width,
                self.height,
                self.attachments,
                self.load,
                self.store,
                self.export_index,
                self.write_mask,
                self.blend_enabled,
                self.src_factor,
                self.dst_factor,
                self.op,
                self.style,
                self.verdict,
                self.passes,
                self.draws,
                self.indexed_draws,
                self.nonindexed_draws,
                self.reachable,
                self.unreachable,
            )
        }
    }

    impl StateTraceReport {
        /// Fixed-key JSON object for `telemetry.json`.
        pub fn json_value(&self) -> String {
            let failure = self.failure.as_deref().map_or_else(
                || "null".to_string(),
                |message| format!("\"{}\"", json_escape(message)),
            );
            let last_pass = self.last_pass.as_ref().map_or_else(
                || "null".to_string(),
                |pass| format!("\"{}\"", json_escape(&pass.line())),
            );
            let landing_rows = self
                .landing_rows
                .iter()
                .map(LandingRow::json_value)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                concat!(
                    "{{",
                    "\"enabled\": {}, ",
                    "\"passes\": {}, ",
                    "\"draws\": {}, ",
                    "\"topology_point\": {}, ",
                    "\"topology_line\": {}, ",
                    "\"topology_line_strip\": {}, ",
                    "\"topology_triangle\": {}, ",
                    "\"topology_triangle_strip\": {}, ",
                    "\"color_attachments\": {}, ",
                    "\"color_load_dont_care\": {}, ",
                    "\"color_load_load\": {}, ",
                    "\"color_load_clear\": {}, ",
                    "\"color_store_dont_care\": {}, ",
                    "\"color_store_store\": {}, ",
                    "\"depth_attachment_passes\": {}, ",
                    "\"depth_load_dont_care\": {}, ",
                    "\"depth_load_load\": {}, ",
                    "\"depth_load_clear\": {}, ",
                    "\"depth_load_promoted_to_clear\": {}, ",
                    "\"depth_state_none\": {}, ",
                    "\"depth_state_wire\": {}, ",
                    "\"depth_state_explicit\": {}, ",
                    "\"depth_state_invented_suppressed\": {}, ",
                    "\"blend_baked_attachments\": {}, ",
                    "\"blend_enabled\": {}, ",
                    "\"blend_disabled\": {}, ",
                    "\"blend_write_mask_zero\": {}, ",
                    "\"blend_write_mask_full\": {}, ",
                    "\"blend_write_mask_partial\": {}, ",
                    "\"rasterizer_applied\": {}, ",
                    "\"cull_none\": {}, ",
                    "\"cull_front\": {}, ",
                    "\"cull_back\": {}, ",
                    "\"winding_clockwise\": {}, ",
                    "\"winding_counter_clockwise\": {}, ",
                    "\"pass_sampled_passes\": {}, ",
                    "\"pass_nonzero_after_draw\": {}, ",
                    "\"pass_sample_bytes\": {}, ",
                    "\"pass_sample_distinct_values\": {}, ",
                    "\"pass_corner_nonzero\": {}, ",
                    "\"pass_centre_nonzero\": {}, ",
                    "\"pass_sample_pixels\": {}, ",
                    "\"pass_nonzero_pixels\": {}, ",
                    "\"pass_sample_luma_buckets\": {}, ",
                    "\"pass_min_rgba\": [{}, {}, {}, {}], ",
                    "\"pass_max_rgba\": [{}, {}, {}, {}], ",
                    "\"pass_mean_rgba\": [{}, {}, {}, {}], ",
                    "\"pass_pixel_verdict_known\": {}, ",
                    "\"pass_pixel_skip_reason\": \"{}\", ",
                    "\"pass_samples_pending\": {}, ",
                    "\"pass_sample_failures\": {}, ",
                    "\"pass_sample_skips\": {}, ",
                    "\"pass_sample_skip_reason\": \"{}\", ",
                    "\"pass_msaa_resolves\": {}, ",
                    "\"color_store_dont_care_sampled\": {}, ",
                    "\"surface_store_promoted\": {}, ",
                    "\"landing_passes\": {}, ",
                    "\"landing_draws\": {}, ",
                    "\"landing_reachable_draws\": {}, ",
                    "\"landing_unreachable_draws\": {}, ",
                    "\"landing_indexed_draws\": {}, ",
                    "\"landing_nonindexed_draws\": {}, ",
                    "\"landing_no_attachment_draws\": {}, ",
                    "\"landing_export_missing_draws\": {}, ",
                    "\"landing_write_mask_zero_draws\": {}, ",
                    "\"landing_blend_zero_draws\": {}, ",
                    "\"landing_format_mismatch_draws\": {}, ",
                    "\"landing_store_discarded_draws\": {}, ",
                    "\"landing_rows\": [{}], ",
                    "\"landing_dropped_rows\": {}, ",
                    "\"last_pass\": {}, ",
                    "\"failure\": {}",
                    "}}"
                ),
                self.enabled,
                self.passes,
                self.draws,
                self.topology[0],
                self.topology[1],
                self.topology[2],
                self.topology[3],
                self.topology[4],
                self.color_attachments,
                self.color_load[0],
                self.color_load[1],
                self.color_load[2],
                self.color_store[0],
                self.color_store[1],
                self.depth_attachment_passes,
                self.depth_load[0],
                self.depth_load[1],
                self.depth_load[2],
                self.depth_load_promoted_to_clear,
                self.depth_bind[0],
                self.depth_bind[1],
                self.depth_bind[2],
                self.depth_bind[3],
                self.blend_baked_attachments,
                self.blend_enabled,
                self.blend_disabled,
                self.blend_write_mask_zero,
                self.blend_write_mask_full,
                self.blend_write_mask_partial,
                self.rasterizer_applied,
                self.cull[0],
                self.cull[1],
                self.cull[2],
                self.winding[0],
                self.winding[1],
                self.pass_sampled_passes,
                self.pass_nonzero_after_draw,
                self.pass_sample_bytes,
                self.pass_sample_distinct_values,
                self.pass_corner_nonzero,
                self.pass_centre_nonzero,
                self.pass_sample_pixels,
                self.pass_nonzero_pixels,
                self.pass_sample_luma_buckets,
                self.pass_min_rgba[0],
                self.pass_min_rgba[1],
                self.pass_min_rgba[2],
                self.pass_min_rgba[3],
                self.pass_max_rgba[0],
                self.pass_max_rgba[1],
                self.pass_max_rgba[2],
                self.pass_max_rgba[3],
                self.pass_mean_rgba[0],
                self.pass_mean_rgba[1],
                self.pass_mean_rgba[2],
                self.pass_mean_rgba[3],
                self.pass_pixel_verdict_known,
                self.pass_pixel_skip_reason,
                self.pass_samples_pending,
                self.pass_sample_failures,
                self.pass_sample_skips,
                self.pass_sample_skip_reason,
                self.pass_msaa_resolves,
                self.color_store_dont_care_sampled,
                self.surface_store_promoted,
                self.landing_passes,
                self.landing_draws,
                self.landing_reachable_draws,
                self.landing_unreachable_draws,
                self.landing_indexed_draws,
                self.landing_nonindexed_draws,
                self.landing_no_attachment_draws,
                self.landing_export_missing_draws,
                self.landing_write_mask_zero_draws,
                self.landing_blend_zero_draws,
                self.landing_format_mismatch_draws,
                self.landing_store_discarded_draws,
                landing_rows,
                self.landing_dropped_rows,
                last_pass,
                failure
            )
        }
    }

    /// Bounded colour-landing rows retained per process.
    const MAX_LANDING_ROWS: usize = 16;

    /// Identity of one retained landing row.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct LandingRowKey {
        pipeline_id: u64,
        format: usize,
        width: u32,
        height: u32,
        load: usize,
        store: usize,
        attachments: u32,
        /// `0` non-indexed only, `1` indexed only, `2` mixed.
        style: u8,
        verdict: &'static str,
        /// Pipeline's export index the verdict compares.
        export_index: u8,
        /// Pipeline's baked write mask for that export.
        write_mask: u8,
        /// Whether blending is baked for that export.
        blend_enabled: bool,
        /// Baked source colour factor code.
        src_color: u16,
        /// Baked destination colour factor code.
        dst_color: u16,
        /// Baked colour blend operation code.
        color_op: u16,
    }

    /// The bounded per-pass/pipeline colour-landing ledger.
    #[derive(Default)]
    struct LandingLedger {
        passes: u64,
        draws: u64,
        reachable: u64,
        unreachable: u64,
        indexed: u64,
        nonindexed: u64,
        no_attachment: u64,
        export_missing: u64,
        write_mask_zero: u64,
        blend_zero: u64,
        format_mismatch: u64,
        store_discarded: u64,
        rows: Vec<(LandingRowKey, u64, LandingFacts)>,
        dropped_rows: u64,
    }

    impl LandingLedger {
        /// Folds one finished drawn pass into the totals and its row.
        fn note(
            &mut self,
            pipeline_id: u64,
            info: &PassInfo,
            landing: Option<PipelineLanding>,
            facts: LandingFacts,
        ) -> Option<LandingRow> {
            self.passes = self.passes.saturating_add(1);
            self.draws = self.draws.saturating_add(facts.draws);
            self.reachable = self.reachable.saturating_add(facts.reachable);
            self.unreachable = self.unreachable.saturating_add(facts.unreachable());
            self.indexed = self.indexed.saturating_add(facts.indexed_draws);
            self.nonindexed = self.nonindexed.saturating_add(facts.nonindexed_draws);
            self.no_attachment = self.no_attachment.saturating_add(facts.no_attachment);
            self.export_missing = self.export_missing.saturating_add(facts.export_missing);
            self.write_mask_zero = self.write_mask_zero.saturating_add(facts.write_mask_zero);
            self.blend_zero = self.blend_zero.saturating_add(facts.blend_zero);
            self.format_mismatch = self.format_mismatch.saturating_add(facts.format_mismatch);
            self.store_discarded = self.store_discarded.saturating_add(facts.store_discarded);
            let attachment = info.landing[0];
            let style = if facts.indexed_draws > 0 && facts.nonindexed_draws > 0 {
                2
            } else if facts.indexed_draws > 0 {
                1
            } else {
                0
            };
            let key = LandingRowKey {
                pipeline_id,
                format: attachment.format,
                width: attachment.width,
                height: attachment.height,
                load: attachment.load,
                store: attachment.store,
                attachments: info.color_attachments,
                style,
                verdict: facts.verdict(),
                export_index: landing.map_or(0, |landing| landing.exports[0].index),
                write_mask: landing.map_or(0, |landing| landing.exports[0].write_mask),
                blend_enabled: landing.is_some_and(|landing| landing.exports[0].blend_enabled),
                src_color: landing.map_or(0, |landing| landing.exports[0].src_color),
                dst_color: landing.map_or(0, |landing| landing.exports[0].dst_color),
                color_op: landing.map_or(0, |landing| landing.exports[0].color_op),
            };
            if let Some((_, passes, retained)) =
                self.rows.iter_mut().find(|(seen, _, _)| *seen == key)
            {
                *passes = passes.saturating_add(1);
                retained.draws = retained.draws.saturating_add(facts.draws);
                retained.indexed_draws = retained.indexed_draws.saturating_add(facts.indexed_draws);
                retained.nonindexed_draws = retained
                    .nonindexed_draws
                    .saturating_add(facts.nonindexed_draws);
                retained.reachable = retained.reachable.saturating_add(facts.reachable);
                retained.store_discarded = retained.store_discarded.saturating_add(facts.store_discarded);
            } else if self.rows.len() < MAX_LANDING_ROWS {
                self.rows.push((key, 1, facts));
            } else {
                self.dropped_rows = self.dropped_rows.saturating_add(1);
            }
            Some(LandingRow {
                pipeline_id,
                format: format_name(PixelFormat::from_mtl_pixel_format(attachment.format)),
                width: attachment.width,
                height: attachment.height,
                attachments: info.color_attachments,
                load: load_name(attachment.load),
                store: store_name(attachment.store),
                export_index: landing.map_or(0, |landing| u32::from(landing.exports[0].index)),
                write_mask: landing.map_or(0, |landing| u32::from(landing.exports[0].write_mask)),
                blend_enabled: landing.is_some_and(|landing| landing.exports[0].blend_enabled),
                src_factor: blend_factor_name(
                    landing.map_or(0, |landing| landing.exports[0].src_color),
                ),
                dst_factor: blend_factor_name(
                    landing.map_or(0, |landing| landing.exports[0].dst_color),
                ),
                op: blend_op_name(landing.map_or(0, |landing| landing.exports[0].color_op)),
                style: match style {
                    2 => "mixed",
                    1 => "indexed",
                    _ => "non-indexed",
                },
                verdict: facts.verdict(),
                passes: 1,
                draws: facts.draws,
                indexed_draws: facts.indexed_draws,
                nonindexed_draws: facts.nonindexed_draws,
                reachable: facts.reachable,
                unreachable: facts.unreachable(),
            })
        }
    }

    /// Aggregate counters plus the bounded sample ring.
    #[derive(Default)]
    struct Global {
        passes: u64,
        draws: u64,
        topology: [u64; 5],
        color_attachments: u64,
        color_load: [u64; 3],
        color_store: [u64; 2],
        depth_attachment_passes: u64,
        depth_load: [u64; 3],
        depth_load_promoted: u64,
        depth_bind: [u64; 4],
        blend_baked_attachments: u64,
        blend_enabled: u64,
        blend_disabled: u64,
        blend_write_mask_zero: u64,
        blend_write_mask_full: u64,
        blend_write_mask_partial: u64,
        rasterizer_applied: u64,
        cull: [u64; 3],
        winding: [u64; 2],
        logged: u64,
        sample_requests: u64,
        pass_sampled_passes: u64,
        pass_nonzero_after_draw: u64,
        pass_sample_bytes: u64,
        pass_sample_distinct_values: u64,
        pass_corner_nonzero: u64,
        pass_centre_nonzero: u64,
        /// Cycle 32: the colour verdict of the last completed pass sample.
        pass_pixel_verdict: Option<SampleColorVerdict>,
        /// Why the last completed sample has no colour verdict, when it has
        /// none. A named reason, never a fabricated zero.
        pass_pixel_skip: Option<&'static str>,
        pass_sample_failures: u64,
        pass_sample_skips: u64,
        last_skip: Option<&'static str>,
        pass_msaa_resolves: u64,
        color_store_dont_care_sampled: u64,
        /// Surface passes whose `DontCare` colour store was promoted to `Store`.
        surface_store_promoted: u64,
        /// Colour-landing totals and bounded rows.
        landing: LandingLedger,
        failure: Option<String>,
        last_pass: Option<PassLine>,
        /// Distinct pipeline ids whose pass was sampled (bounded).
        sampled_pipelines: Vec<u64>,
        /// Per-pipeline samples taken beyond [`MAX_SAMPLED_PASSES`].
        pipeline_sample_requests: u64,
        /// Bounded `(pipeline, attachment class, passes, draws)` rows.
        pass_classes: Vec<(u64, &'static str, u64, u64)>,
        depth_classes: Vec<(usize, DepthClass)>,
        /// Attachment handles a command has written, oldest first.
        defined_attachments: Vec<usize>,
        pending: Vec<PendingSample>,
    }

    fn global() -> &'static Mutex<Global> {
        static GLOBAL: OnceLock<Mutex<Global>> = OnceLock::new();
        GLOBAL.get_or_init(|| Mutex::new(Global::default()))
    }

    fn with_global<R>(f: impl FnOnce(&mut Global) -> R) -> R {
        let mut guard = global().lock().unwrap_or_else(|error| error.into_inner());
        f(&mut guard)
    }

    fn note_failure(message: &str) {
        with_global(|global| {
            if global.failure.is_none() {
                global.failure = Some(message.to_string());
            }
        });
    }

    /// Records how one `MTLDepthStencilState` was created.
    ///
    /// Recorded even when the trace is off: the bind path must be able to
    /// refuse the host-invented default whether or not telemetry is armed.
    pub(crate) fn note_depth_class(raw: objc::Id, class: DepthClass) {
        if raw.is_null() {
            return;
        }
        with_global(|global| {
            if global.depth_classes.len() >= MAX_DEPTH_CLASSES {
                global.depth_classes.remove(0);
            }
            global.depth_classes.push((raw as usize, class));
        });
    }

    /// The classification recorded for `raw`, when it was created while armed.
    pub(crate) fn depth_class(raw: objc::Id) -> Option<DepthClass> {
        if raw.is_null() {
            return None;
        }
        with_global(|global| {
            global
                .depth_classes
                .iter()
                .rev()
                .find(|(id, _)| *id == raw as usize)
                .map(|(_, class)| *class)
        })
    }

    /// Whether `texture` has been written by a command since registration.
    ///
    /// An evicted or never-seen handle is `false` (unknown), never `true`.
    pub(crate) fn attachment_is_defined(texture: objc::Id) -> bool {
        if texture.is_null() {
            return false;
        }
        with_global(|global| {
            global
                .defined_attachments
                .iter()
                .any(|handle| *handle == texture as usize)
        })
    }

    /// Records that `texture`'s contents were written (a clear, a copy
    /// destination or a pass that stores to it).
    pub(crate) fn note_attachment_defined(texture: objc::Id) {
        if texture.is_null() {
            return;
        }
        with_global(|global| {
            if global
                .defined_attachments
                .iter()
                .any(|handle| *handle == texture as usize)
            {
                return;
            }
            if global.defined_attachments.len() >= MAX_DEFINED_ATTACHMENTS {
                global.defined_attachments.remove(0);
            }
            global.defined_attachments.push(texture as usize);
        });
    }

    /// Forgets `texture`, e.g. when a new allocation reuses its address.
    pub(crate) fn forget_attachment(texture: objc::Id) {
        if texture.is_null() {
            return;
        }
        with_global(|global| {
            global
                .defined_attachments
                .retain(|handle| *handle != texture as usize);
        });
    }

    /// Pure promotion rule: `Load` on an undefined attachment becomes `Clear`.
    const fn resolve_depth_load_for(defined: bool, load: LoadAction) -> (LoadAction, bool) {
        match (defined, load) {
            (false, LoadAction::Load) => (LoadAction::Clear, true),
            _ => (load, false),
        }
    }

    /// Effective depth load for one attachment, promoting undefined `Load`s.
    ///
    /// Metal leaves `Load` on a texture no command ever wrote undefined; in
    /// practice it reads zeros, and a `Less`/`LessEqual` compare against an
    /// all-zero plane rejects every fragment. Promoting the first load to
    /// `Clear(1.0)` gives the pass a defined far plane. A later pass whose
    /// depth was stored by an earlier one keeps `Load`.
    pub(crate) fn resolve_depth_load(texture: objc::Id, load: LoadAction) -> (LoadAction, bool) {
        if load != LoadAction::Load {
            return (load, false);
        }
        let defined = attachment_is_defined(texture);
        let (effective, promoted) = resolve_depth_load_for(defined, load);
        if promoted {
            with_global(|global| global.depth_load_promoted += 1);
            if enabled() {
                eprintln!("state_trace_depth_promoted depth_load=clear reason=undefined");
            }
        }
        (effective, promoted)
    }

    /// Records one wire blend attachment baked into a pipeline state.
    ///
    /// Metal bakes per-attachment blending (and the colour write mask) into
    /// `MTLRenderPipelineState`, so this is the only place the host can observe
    /// what a title's blend state will do: `blend_write_mask_zero > 0` is the
    /// one class that cannot write any colour.
    pub(crate) fn note_blend(attachment: &BlendAttachment) {
        if !enabled() {
            return;
        }
        with_global(|global| {
            global.blend_baked_attachments += 1;
            if attachment.enable {
                global.blend_enabled += 1;
            } else {
                global.blend_disabled += 1;
            }
            match attachment.write_mask & 0x0f {
                0 => global.blend_write_mask_zero += 1,
                0x0f => global.blend_write_mask_full += 1,
                _ => global.blend_write_mask_partial += 1,
            }
        });
    }

    /// Records one rasterizer application and the source it came from.
    ///
    /// Only the application count is recorded here. The cull/winding counters
    /// are per encoded *draw* (`PassState::note_draw`), so a state that is set
    /// and never drawn cannot inflate them.
    pub(crate) fn note_rasterizer_source(_state: &RasterizerState, _source: RasterizerSource) {
        if !enabled() {
            return;
        }
        with_global(|global| {
            global.rasterizer_applied += 1;
        });
    }

    const fn cull_index(cull: CullMode) -> usize {
        match cull {
            CullMode::None => 0,
            CullMode::Front => 1,
            CullMode::Back => 2,
        }
    }

    const fn winding_index(winding: FrontFaceWinding) -> usize {
        match winding {
            FrontFaceWinding::Clockwise => 0,
            FrontFaceWinding::CounterClockwise => 1,
        }
    }

    /// Names a cull mode and the source that decided it, e.g. `back/pipeline`.
    ///
    /// A pass with no encoded draw has no applied decision and stays `unset`.
    fn cull_label(cull: Option<CullMode>, source: RasterizerSource) -> &'static str {
        match cull {
            Some(CullMode::None) => match source {
                RasterizerSource::Default => "none/default",
                RasterizerSource::Wire => "none/wire",
                RasterizerSource::Pipeline => "none/pipeline",
            },
            Some(CullMode::Front) => match source {
                RasterizerSource::Default => "front/default",
                RasterizerSource::Wire => "front/wire",
                RasterizerSource::Pipeline => "front/pipeline",
            },
            Some(CullMode::Back) => match source {
                RasterizerSource::Default => "back/default",
                RasterizerSource::Wire => "back/wire",
                RasterizerSource::Pipeline => "back/pipeline",
            },
            None => "unset",
        }
    }

    /// Names a winding and the source that decided it.
    fn winding_label(winding: Option<FrontFaceWinding>, source: RasterizerSource) -> &'static str {
        match winding {
            Some(FrontFaceWinding::Clockwise) => match source {
                RasterizerSource::Default => "clockwise/default",
                RasterizerSource::Wire => "clockwise/wire",
                RasterizerSource::Pipeline => "clockwise/pipeline",
            },
            Some(FrontFaceWinding::CounterClockwise) => match source {
                RasterizerSource::Default => "counter_clockwise/default",
                RasterizerSource::Wire => "counter_clockwise/wire",
                RasterizerSource::Pipeline => "counter_clockwise/pipeline",
            },
            None => "unset",
        }
    }

    const fn load_name(value: usize) -> &'static str {
        match value {
            1 => "load",
            2 => "clear",
            _ => "dont_care",
        }
    }

    const fn store_name(value: usize) -> &'static str {
        if value == 1 { "store" } else { "dont_care" }
    }

    const fn depth_bind_name(bind: DepthBind) -> &'static str {
        match bind {
            DepthBind::None => "none",
            DepthBind::Wire => "wire",
            DepthBind::Explicit => "explicit",
            DepthBind::InventedSuppressed => "invented_suppressed",
        }
    }

    const fn topology_name(index: usize) -> &'static str {
        match index {
            0 => "point",
            1 => "line",
            2 => "line_strip",
            3 => "triangle",
            4 => "triangle_strip",
            _ => "unknown",
        }
    }

    const fn format_name(format: Option<PixelFormat>) -> &'static str {
        match format {
            Some(PixelFormat::Rgba8Unorm) => "rgba8unorm",
            Some(PixelFormat::Rgba8Srgb) => "rgba8srgb",
            Some(PixelFormat::R8Unorm) => "r8unorm",
            Some(PixelFormat::Bgra8Unorm) => "bgra8unorm",
            Some(_) => "non_colour",
            None => "none",
        }
    }

    /// Names one D3D12 blend-factor code.
    ///
    /// `0` is reserved for "no blend state was baked", so a disabled blend
    /// never pretends to carry factors the pipeline does not have.
    const fn blend_factor_name(code: u16) -> &'static str {
        match code {
            1 => "zero",
            2 => "one",
            3 => "src_color",
            4 => "inv_src_color",
            5 => "src_alpha",
            6 => "inv_src_alpha",
            7 => "dest_alpha",
            8 => "inv_dest_alpha",
            9 => "dest_color",
            10 => "inv_dest_color",
            11 => "src_alpha_sat",
            14 => "blend_factor",
            15 => "inv_blend_factor",
            16 => "src1_color",
            17 => "inv_src1_color",
            18 => "src1_alpha",
            19 => "inv_src1_alpha",
            0 => "none",
            _ => "other",
        }
    }

    /// Names one D3D12 blend-operation code (`0` is "no blend state").
    const fn blend_op_name(code: u16) -> &'static str {
        match code {
            1 => "add",
            2 => "subtract",
            3 => "rev_subtract",
            4 => "min",
            5 => "max",
            0 => "none",
            _ => "other",
        }
    }

    /// Names the depth attachment's `MTLPixelFormat` value.
    pub(crate) const fn depth_format_name(value: usize) -> &'static str {
        match value {
            252 => "depth32float",
            260 => "depth32float_stencil8",
            250 => "depth16unorm",
            0 => "none",
            _ => "other",
        }
    }

    /// Starts recording one pass, or `None` when neither the ordinary trace nor
    /// the C69 framegraph probe is armed.
    #[cfg(test)]
    pub(crate) fn begin(info: PassInfo) -> Option<PassState> {
        begin_with_attachment(info, "offscreen")
    }

    /// [`begin`] carrying the attachment class the pass writes.
    pub(crate) fn begin_with_attachment(
        info: PassInfo,
        attachment: &'static str,
    ) -> Option<PassState> {
        let ordinary = enabled();
        let framegraph = crate::macos::framegraph::frame_open();
        (ordinary || framegraph).then_some(PassState {
            info,
            draws: 0,
            topology: [0; 5],
            // Metal's own default until an encoder call says otherwise:
            // compare `Always`, no depth writes.
            depth: DepthBind::None,
            cull: None,
            winding: None,
            raster_source: RasterizerSource::Default,
            attachment,
            landing: None,
            landing_facts: LandingFacts::default(),
            pipelines: [0; 4],
            pipeline_count: 0,
            ordinary,
        })
    }

    /// Reads the live descriptor's bounded pass shape for the framegraph probe.
    pub(crate) fn read_pass_info(descriptor: objc::Id) -> Option<PassInfo> {
        super::read_pass_info(descriptor)
    }

    impl PassState {
        /// Records one encoded draw and its topology.
        ///
        /// Also counts the rasterizer state that is *in force* for this draw.
        /// Before any wire or pipeline state is applied that is Metal's encoder
        /// default (cull `None`, clockwise front faces), recorded with the
        /// `default` source. This is why a drawn pass never says `cull=unset`
        /// again: `cull_none == draws` means no culling was active, which is a
        /// fact about the draw rather than a missing record.
        pub(crate) fn note_draw(&mut self, primitive: PrimitiveType) {
            self.note_draw_kind(primitive, false);
        }

        /// Records one indexed draw: same counters as [`Self::note_draw`], with
        /// the indexed shape named separately so the landing row covers both
        /// non-indexed and indexed/rect-list work.
        pub(crate) fn note_draw_indexed(&mut self, primitive: PrimitiveType) {
            self.note_draw_kind(primitive, true);
        }

        fn note_draw_kind(&mut self, primitive: PrimitiveType, indexed: bool) {
            self.draws += 1;
            let index = primitive.mtl_value();
            if let Some(slot) = self.topology.get_mut(index) {
                *slot += 1;
            }
            let cull = self.cull.unwrap_or(METAL_DEFAULT_RASTERIZER.cull);
            let winding = self.winding.unwrap_or(METAL_DEFAULT_RASTERIZER.front_face);
            // Publish the effective decision so `finish` can name its source.
            self.cull = Some(cull);
            self.winding = Some(winding);
            self.note_landing_draw(indexed);
            // The C69 framegraph probe records pass state without arming the
            // ordinary trace; its pass line carries no cull/winding field, so
            // the ordinary counters stay untouched in that mode.
            if self.ordinary {
                with_global(|global| {
                    global.cull[cull_index(cull)] += 1;
                    global.winding[winding_index(winding)] += 1;
                });
            }
        }

        /// Records the wire pipeline id encoded in this pass, first-encoded
        /// order, at most four distinct ids.
        pub(crate) fn note_pipeline(&mut self, pipeline_id: u64) {
            if pipeline_id == 0 {
                return;
            }
            let count = usize::from(self.pipeline_count);
            if count >= self.pipelines.len() || self.pipelines[..count].contains(&pipeline_id) {
                return;
            }
            self.pipelines[count] = pipeline_id;
            self.pipeline_count += 1;
        }

        /// Folds one encoded draw into this pass's colour-landing counters.
        ///
        /// The verdict is decided from measured facts only: the attachment the
        /// descriptor really binds and the export facts the bound pipeline was
        /// compiled with. A draw is never left uncounted: the one reason that
        /// keeps its export from the attachment is incremented, and a reachable
        /// draw increments `reachable`.
        fn note_landing_draw(&mut self, indexed: bool) {
            let facts = &mut self.landing_facts;
            facts.draws = facts.draws.saturating_add(1);
            if indexed {
                facts.indexed_draws = facts.indexed_draws.saturating_add(1);
            } else {
                facts.nonindexed_draws = facts.nonindexed_draws.saturating_add(1);
            }
            let attachment = self.info.landing[0];
            if !attachment.bound {
                facts.no_attachment = facts.no_attachment.saturating_add(1);
                return;
            }
            if attachment.store == MTL_STORE_ACTION_DONT_CARE {
                facts.store_discarded = facts.store_discarded.saturating_add(1);
            }
            let Some(landing) = self.landing else {
                facts.export_missing = facts.export_missing.saturating_add(1);
                return;
            };
            let export = landing
                .exports
                .iter()
                .find(|export| export.index == 0)
                .copied();
            let Some(export) = export else {
                facts.export_missing = facts.export_missing.saturating_add(1);
                return;
            };
            if export.write_mask == 0 {
                facts.write_mask_zero = facts.write_mask_zero.saturating_add(1);
                return;
            }
            if export.blend_enabled && export.src_zero && export.dst_zero && export.color_op_add {
                facts.blend_zero = facts.blend_zero.saturating_add(1);
                return;
            }
            if export.format != 0 && export.format != attachment.format {
                facts.format_mismatch = facts.format_mismatch.saturating_add(1);
                return;
            }
            facts.reachable = facts.reachable.saturating_add(1);
        }

        /// Records the fragment-export facts of the pipeline in force.
        pub(crate) fn note_landing_pipeline(&mut self, landing: Option<PipelineLanding>) {
            if landing.is_some() {
                self.landing = landing;
            }
        }

        /// Draws encoded in this pass so far.
        pub(crate) fn draws(&self) -> u32 {
            self.draws
        }

        /// The bounded descriptor shape this pass encoded with.
        pub(crate) fn info(&self) -> &PassInfo {
            &self.info
        }

        /// Distinct wire pipeline ids encoded in this pass, first-encoded order.
        pub(crate) fn pipelines(&self) -> ([u64; 4], u8) {
            (self.pipelines, self.pipeline_count)
        }

        /// Whether the ordinary trace accounting may consume this pass.
        pub(crate) fn ordinary(&self) -> bool {
            self.ordinary
        }

        /// The colour subresource this pass can sample, its resolve texture and
        /// the store action that decides whether either holds defined colour.
        pub(crate) fn sample_targets(&self) -> Option<PassSample> {
            self.info.sample.map(|target| PassSample {
                target,
                resolve: self.info.resolve,
                store: self.info.color_store,
            })
        }

        /// `MTLStoreAction` of the pass's first colour attachment.
        pub(crate) fn color_store(&self) -> Option<usize> {
            (self.info.color_attachments > 0).then_some(self.info.color_store)
        }

        /// Records which depth state the encoder carries.
        pub(crate) fn note_depth(&mut self, bind: DepthBind) {
            self.depth = bind;
        }

        /// Records the wire rasterizer state applied to the encoder.
        pub(crate) fn note_rasterizer(&mut self, state: &RasterizerState) {
            self.note_rasterizer_source(state, RasterizerSource::Wire);
        }

        /// Records the rasterizer state a content-hashed pipeline carries.
        pub(crate) fn note_pipeline_rasterizer(&mut self, state: &RasterizerState) {
            self.note_rasterizer_source(state, RasterizerSource::Pipeline);
        }

        fn note_rasterizer_source(&mut self, state: &RasterizerState, source: RasterizerSource) {
            self.cull = Some(state.cull);
            self.winding = Some(state.front_face);
            self.raster_source = source;
        }
    }

    /// Whether this process may encode one more attachment sample.
    ///
    /// The first [`MAX_SAMPLED_PASSES`] drawn passes are always sampled, then
    /// the first drawn pass of each distinct pipeline (up to
    /// [`MAX_PIPELINE_RT_SAMPLES`] extra samples). That names the geometry
    /// pipeline's output, not only the composition chain. A pass with no draw
    /// is never selected.
    pub(crate) fn should_sample_pipeline(pipeline_id: u64) -> bool {
        if !enabled() {
            return false;
        }
        with_global(|global| {
            if global.sample_requests < MAX_SAMPLED_PASSES {
                return true;
            }
            if global.pipeline_sample_requests >= MAX_PIPELINE_RT_SAMPLES {
                return false;
            }
            pipeline_id == 0 || !global.sampled_pipelines.contains(&pipeline_id)
        })
    }

    /// Registers a retained sample for later, non-blocking readback.
    pub(crate) fn record_sample(sample: PendingSample) {
        with_global(|global| {
            if sample.ordinary {
                if global.sample_requests >= MAX_SAMPLED_PASSES {
                    // This sample went beyond the composition budget and is one
                    // of the bounded per-pipeline extras.
                    global.pipeline_sample_requests =
                        global.pipeline_sample_requests.saturating_add(1);
                }
                global.sample_requests += 1;
                if sample.pipeline_id != 0
                    && !global.sampled_pipelines.contains(&sample.pipeline_id)
                    && global.sampled_pipelines.len() < MAX_PIPELINE_RT_SAMPLED
                {
                    global.sampled_pipelines.push(sample.pipeline_id);
                }
            }
            // The C69 framegraph probe samples every drawn pass of a probed
            // frame, so it gets its own bounded in-flight budget instead of
            // consuming the ordinary one. Ordinary samples keep exactly their
            // historical limit.
            let framegraph = sample.framegraph.is_some();
            let limit = MAX_PENDING_SAMPLES
                + if framegraph {
                    crate::macos::framegraph::MAX_PENDING_SAMPLES
                } else {
                    0
                }
                + if sample.audit.is_some() { 40 } else { 0 };
            while global.pending.len() >= limit {
                if let Some(oldest) = global.pending.first() {
                    oldest.release();
                    if let Some(tag) = oldest.framegraph {
                        crate::macos::framegraph::note_sample_dropped(tag);
                    }
                }
                global.pending.remove(0);
            }
            if let Some(tag) = sample.framegraph {
                crate::macos::framegraph::note_sample_recorded(tag.frame);
            }
            global.pending.push(sample);
        });
    }

    /// Records a sample that could not even be encoded.
    pub(crate) fn note_sample_failure(message: &str) {
        if !enabled() {
            return;
        }
        with_global(|global| global.pass_sample_failures += 1);
        note_failure(message);
    }

    /// Records a sample the probe deliberately did not attempt.
    ///
    /// `reason` is one of the fixed `SAMPLE_SKIP_*` words. A skip is not a
    /// failure to encode and not a measurement: it is counted on its own so a
    /// subresource the host could not read can never be published as a zero
    /// byte count.
    pub(crate) fn note_sample_skip(reason: &'static str) {
        if !enabled() {
            return;
        }
        with_global(|global| {
            global.pass_sample_skips = global.pass_sample_skips.saturating_add(1);
            global.last_skip = Some(reason);
        });
    }

    /// Records one multisampled attachment resolved into a single-sample
    /// scratch before its read.
    pub(crate) fn note_msaa_resolve() {
        if !enabled() {
            return;
        }
        with_global(|global| {
            global.pass_msaa_resolves = global.pass_msaa_resolves.saturating_add(1);
        });
    }

    /// Records a drawn pass whose `DontCare` colour attachment the sample
    /// ledger reached.
    ///
    /// `DontCare` means the attachment's contents after the pass are
    /// undefined, so a later sample of it is a named defect: the counter says
    /// the colour verdict for that pass is unmeasured, and the sample plan
    /// records the reason it was skipped.
    pub(crate) fn note_color_store_dont_care_sampled() {
        if !enabled() {
            return;
        }
        with_global(|global| {
            global.color_store_dont_care_sampled =
                global.color_store_dont_care_sampled.saturating_add(1);
        });
        note_failure("color_store_dont_care_sampled");
    }

    /// Records that a pass targeting a registered surface had its colour
    /// `DontCare` store promoted to `Store`.
    ///
    /// This is the concrete drop the landing rows prove: a `DontCare` store
    /// discards the only colour a presented surface has, so the surface would
    /// present undefined bytes. The promotion is bounded to the surface path;
    /// an offscreen `DontCare` attachment keeps its declared action and stays a
    /// named counter.
    pub(crate) fn note_surface_store_promoted() {
        if !enabled() {
            return;
        }
        with_global(|global| {
            global.surface_store_promoted = global.surface_store_promoted.saturating_add(1);
        });
    }

    /// Reads every completed sample without blocking.
    fn poll_samples(global: &mut Global) {
        if global.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut global.pending);
        for sample in pending {
            let cb = sample.cb as objc::Id;
            let buffer = sample.buffer as objc::Id;
            // SAFETY: `cb` is a retained live `MTLCommandBuffer`.
            let status = unsafe { objc::msg_send_usize_0(cb, objc::sel(c"status")) };
            if status < 4 {
                global.pending.push(sample);
                continue;
            }
            let mut completed = false;
            let mut verdict = None;
            if status == 4 {
                // SAFETY: the command buffer completed, so the shared buffer
                // contents are stable for the CPU read below.
                let ptr = unsafe { objc::msg_send_ptr_0(buffer, objc::sel(c"contents")) };
                if !ptr.is_null() {
                    // SAFETY: the buffer holds exactly `grid.len` bytes.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), sample.grid.len) };
                    let read_started = std::time::Instant::now();
                    // Cycle 32: the colour verdict, measured with the swapchain
                    // probe's own classifier. A format the classifier cannot
                    // read keeps the byte verdict and names the pixel verdict
                    // unavailable instead of publishing zeros.
                    verdict = analyze_sample(bytes, sample.grid, sample.order);
                    if sample.framegraph.is_some() {
                        crate::macos::framegraph::note_read_ns(read_started.elapsed());
                    }
                    completed = true;
                    if sample.ordinary {
                        let (nonzero, distinct) = count_bytes(bytes);
                        let block_bytes = sample.grid.block_bytes();
                        // Cycle 32: the buffer is a row-major grid of blocks, so
                        // block 0 is the top-left window and the window at the
                        // middle of the grid is the centre window. Both counters
                        // stay meaningful on the wider plan.
                        let corner = nonzero_in_block(bytes, 0, block_bytes);
                        let centre =
                            nonzero_in_block(bytes, sample.grid.centre_block(), block_bytes);
                        global.pass_sampled_passes += 1;
                        global.pass_nonzero_after_draw = nonzero;
                        global.pass_sample_bytes = sample.grid.len as u64;
                        global.pass_sample_distinct_values = distinct;
                        global.pass_corner_nonzero = corner;
                        global.pass_centre_nonzero = centre;
                        if let Some((point, rt, region)) = sample.audit
                            && let Some(verdict) = verdict
                        {
                            let crc = crate::macos::present::crc64_ecma_update(0, bytes);
                            eprintln!(
                                "frame_audit_rt {point} pipeline={} rt={rt} region={region:?} pixels={} luma={} min_rgba={:?} max_rgba={:?} crc={crc:016x}",
                                sample.pipeline_id,
                                verdict.pixels,
                                verdict.unique_luma_buckets,
                                verdict.min_rgba,
                                verdict.max_rgba,
                            );
                        }
                        global.pass_pixel_verdict = verdict;
                        global.pass_pixel_skip = if verdict.is_none() {
                            Some(SAMPLE_PIXEL_SKIP_FORMAT)
                        } else {
                            None
                        };
                        // Per-pipeline RT evidence: name the pipeline whose pass
                        // was sampled and what its post-draw pixels actually
                        // are. The ledger is bounded (32 pipelines) and updates
                        // a cumulative maximum, so it names a geometry pipeline
                        // once per boot.
                        if sample.pipeline_id != 0 {
                            let distinct_pixels = verdict
                                .map_or_else(|| count_pixels(bytes), |verdict| verdict.pixels);
                            crate::macos::trace::note_pipeline_rt_sample_color(
                                sample.pipeline_id,
                                nonzero,
                                distinct_pixels,
                                verdict.map(|verdict| crate::macos::trace::RtColorVerdict {
                                    pixels: verdict.pixels,
                                    nonzero_pixels: verdict.nonzero_pixels,
                                    unique_luma_buckets: verdict.unique_luma_buckets,
                                    min_rgba: verdict.min_rgba,
                                    max_rgba: verdict.max_rgba,
                                    mean_rgba: verdict.mean_rgba,
                                }),
                            );
                        }
                    }
                }
            }
            if completed {
                if let Some(tag) = sample.framegraph {
                    let result = verdict.map_or(
                        crate::macos::framegraph::PassResult::Skip(SAMPLE_PIXEL_SKIP_FORMAT),
                        crate::macos::framegraph::PassResult::Measured,
                    );
                    crate::macos::framegraph::note_result(tag, result);
                }
            } else {
                if sample.ordinary {
                    global.pass_sample_failures += 1;
                }
                if let Some(tag) = sample.framegraph {
                    crate::macos::framegraph::note_sample_failure();
                    crate::macos::framegraph::note_result(
                        tag,
                        crate::macos::framegraph::PassResult::Skip(
                            crate::macos::framegraph::SKIP_SAMPLE_FAILED,
                        ),
                    );
                }
            }
            sample.release();
        }
    }

    /// Non-zero bytes in one block of a sample buffer, saturating at zero when
    /// the block is past the buffer.
    fn nonzero_in_block(bytes: &[u8], index: usize, block_bytes: usize) -> u64 {
        let start = index.saturating_mul(block_bytes);
        bytes
            .get(start..start.saturating_add(block_bytes))
            .map_or(0, |block| {
                block.iter().filter(|byte| **byte != 0).count() as u64
            })
    }

    fn count_bytes(bytes: &[u8]) -> (u64, u64) {
        let mut seen = [false; 256];
        let mut nonzero = 0u64;
        let mut distinct = 0u64;
        for byte in bytes {
            if *byte != 0 {
                nonzero += 1;
            }
            if !seen[*byte as usize] {
                seen[*byte as usize] = true;
                distinct += 1;
            }
        }
        (nonzero, distinct)
    }

    /// Distinct RGBA texels in a bounded sample.
    ///
    /// The sample is at most [`SAMPLE_GRID_EDGE`]² blocks of [`SAMPLE_EDGE`]²
    /// texels, so the ledger stops at 4,096 entries. Only the byte-format
    /// fallback needs it: a colour verdict carries the same count from the
    /// shared classifier.
    fn count_pixels(bytes: &[u8]) -> u32 {
        let max_pixels =
            (SAMPLE_GRID_EDGE * SAMPLE_EDGE) as usize * (SAMPLE_GRID_EDGE * SAMPLE_EDGE) as usize;
        let mut seen: Vec<[u8; 4]> = Vec::new();
        for texel in bytes.chunks_exact(4) {
            if seen.len() >= max_pixels {
                break;
            }
            let pixel = [texel[0], texel[1], texel[2], texel[3]];
            if !seen.contains(&pixel) {
                seen.push(pixel);
            }
        }
        seen.len() as u32
    }

    impl Global {
        /// Adds one drawn pass to the bounded pipeline/attachment ledger.
        fn note_pass_class(&mut self, pipeline_id: u64, attachment: &'static str, draws: u32) {
            if let Some(row) = self
                .pass_classes
                .iter_mut()
                .find(|(id, class, _, _)| *id == pipeline_id && *class == attachment)
            {
                row.2 = row.2.saturating_add(1);
                row.3 = row.3.saturating_add(u64::from(draws));
                return;
            }
            if self.pass_classes.len() >= MAX_PASS_CLASSES {
                return;
            }
            self.pass_classes
                .push((pipeline_id, attachment, 1, u64::from(draws)));
        }
    }

    /// Publishes one finished pass into the aggregate counters and queues its
    /// attachment sample.
    ///
    /// The pass is folded into the ordinary `VICTORY_METAL_STATE_TRACE`
    /// counters only when that trace armed the encoder ([`PassState::ordinary`]).
    /// A pass recorded only for the C69 framegraph probe still queues its
    /// sample, but publishes no ordinary counter or line.
    pub(crate) fn finish(pass: PassState, sample: Option<PendingSample>, pipeline_id: u64) {
        if pass.ordinary {
            finish_ordinary(&pass, pipeline_id);
        }
        if let Some(sample) = sample {
            record_sample(sample);
        }
    }

    fn finish_ordinary(pass: &PassState, pipeline_id: u64) {
        let dominant = {
            let mut best = 0usize;
            let mut mixed = false;
            for (index, count) in pass.topology.iter().enumerate() {
                if *count > 0 {
                    if pass.topology[best] == 0 {
                        best = index;
                    } else if index != best {
                        mixed = true;
                    }
                }
            }
            if mixed { "mixed" } else { topology_name(best) }
        };
        let facts = pass.landing_facts;
        let verdict = facts.verdict();
        let export = pass
            .landing
            .map_or(0, |landing| u32::from(landing.exports[0].index));
        let mask = pass
            .landing
            .map_or(0, |landing| u32::from(landing.exports[0].write_mask));
        let line = PassLine {
            draws: pass.draws,
            color_attachments: pass.info.color_attachments,
            color_format: format_name(pass.info.color_format),
            color_load: load_name(pass.info.color_load),
            color_store: store_name(pass.info.color_store),
            depth_attachment: pass.info.depth_attachment,
            depth_load: load_name(pass.info.depth_load),
            depth_format: depth_format_name(pass.info.depth_format),
            depth_bind: depth_bind_name(pass.depth),
            cull: cull_label(pass.cull, pass.raster_source),
            winding: winding_label(pass.winding, pass.raster_source),
            topology: dominant,
            landing: verdict,
            landing_export: export,
            landing_mask: mask,
            landing_indexed: facts.indexed_draws,
            landing_nonindexed: facts.nonindexed_draws,
            landing_reachable: facts.reachable,
            landing_unreachable: facts.unreachable(),
        };
        let log_line = with_global(|global| {
            global.passes += 1;
            global.draws += u64::from(pass.draws);
            for (index, count) in pass.topology.iter().enumerate() {
                global.topology[index] += u64::from(*count);
            }
            global.color_attachments += u64::from(pass.info.color_attachments);
            if pass.info.color_attachments > 0 {
                if let Some(slot) = global.color_load.get_mut(pass.info.color_load) {
                    *slot += 1;
                }
                if let Some(slot) = global.color_store.get_mut(pass.info.color_store) {
                    *slot += 1;
                }
            }
            if pass.info.depth_attachment {
                global.depth_attachment_passes += 1;
                if let Some(slot) = global.depth_load.get_mut(pass.info.depth_load) {
                    *slot += 1;
                }
            }
            if let Some(slot) = global.depth_bind.get_mut(pass.depth.as_index()) {
                *slot += 1;
            }
            // Only a pass that actually encoded a draw replaces the summary, so
            // a clear-only continuation pass cannot hide the drawn pass.
            if pass.draws > 0 {
                global.last_pass = Some(line);
                if pipeline_id != 0 {
                    global.note_pass_class(pipeline_id, pass.attachment, pass.draws);
                }
                let landing = global
                    .landing
                    .note(pipeline_id, &pass.info, pass.landing, facts);
                if let Some(row) = landing
                    && global.logged < MAX_LOGGED_PASSES
                {
                    eprintln!("{}", row.line());
                }
            }
            if global.logged < MAX_LOGGED_PASSES {
                global.logged += 1;
                if pass.draws > 0 {
                    eprintln!(
                        "state_trace_pass_class pipeline={} attachment={} draws={}",
                        pipeline_id, pass.attachment, pass.draws
                    );
                }
                Some(line)
            } else {
                None
            }
        });
        if let Some(line) = log_line {
            eprintln!("{}", line.line());
        }
    }

    /// Drains completed samples without blocking.
    ///
    /// The C69 framegraph probe calls this when a frame starts (and at process
    /// end), so a probed frame's samples are classified and released even
    /// before the final telemetry report.
    pub(crate) fn poll() {
        with_global(poll_samples);
    }

    /// The current aggregate report, polling completed samples first.
    pub fn report() -> StateTraceReport {
        let armed = enabled();
        with_global(|global| {
            poll_samples(global);
            StateTraceReport {
                enabled: armed,
                passes: global.passes,
                draws: global.draws,
                topology: global.topology,
                color_attachments: global.color_attachments,
                color_load: global.color_load,
                color_store: global.color_store,
                depth_attachment_passes: global.depth_attachment_passes,
                depth_load: global.depth_load,
                depth_load_promoted_to_clear: global.depth_load_promoted,
                depth_bind: global.depth_bind,
                blend_baked_attachments: global.blend_baked_attachments,
                blend_enabled: global.blend_enabled,
                blend_disabled: global.blend_disabled,
                blend_write_mask_zero: global.blend_write_mask_zero,
                blend_write_mask_full: global.blend_write_mask_full,
                blend_write_mask_partial: global.blend_write_mask_partial,
                rasterizer_applied: global.rasterizer_applied,
                cull: global.cull,
                winding: global.winding,
                pass_sampled_passes: global.pass_sampled_passes,
                pass_nonzero_after_draw: global.pass_nonzero_after_draw,
                pass_sample_bytes: global.pass_sample_bytes,
                pass_sample_distinct_values: global.pass_sample_distinct_values,
                pass_corner_nonzero: global.pass_corner_nonzero,
                pass_centre_nonzero: global.pass_centre_nonzero,
                pass_sample_pixels: global
                    .pass_pixel_verdict
                    .map_or(0, |verdict| verdict.pixels),
                pass_nonzero_pixels: global
                    .pass_pixel_verdict
                    .map_or(0, |verdict| verdict.nonzero_pixels),
                pass_sample_luma_buckets: global
                    .pass_pixel_verdict
                    .map_or(0, |verdict| verdict.unique_luma_buckets),
                pass_min_rgba: global.pass_pixel_verdict.map_or([0; 4], |v| v.min_rgba),
                pass_max_rgba: global.pass_pixel_verdict.map_or([0; 4], |v| v.max_rgba),
                pass_mean_rgba: global.pass_pixel_verdict.map_or([0; 4], |v| v.mean_rgba),
                pass_pixel_verdict_known: global.pass_pixel_verdict.is_some(),
                pass_pixel_skip_reason: global.pass_pixel_skip.unwrap_or("none"),
                pass_samples_pending: global.pending.len() as u64,
                pass_sample_failures: global.pass_sample_failures,
                pass_sample_skips: global.pass_sample_skips,
                pass_sample_skip_reason: global.last_skip.unwrap_or("none"),
                pass_msaa_resolves: global.pass_msaa_resolves,
                color_store_dont_care_sampled: global.color_store_dont_care_sampled,
                surface_store_promoted: global.surface_store_promoted,
                landing_passes: global.landing.passes,
                landing_draws: global.landing.draws,
                landing_reachable_draws: global.landing.reachable,
                landing_unreachable_draws: global.landing.unreachable,
                landing_indexed_draws: global.landing.indexed,
                landing_nonindexed_draws: global.landing.nonindexed,
                landing_no_attachment_draws: global.landing.no_attachment,
                landing_export_missing_draws: global.landing.export_missing,
                landing_write_mask_zero_draws: global.landing.write_mask_zero,
                landing_blend_zero_draws: global.landing.blend_zero,
                landing_format_mismatch_draws: global.landing.format_mismatch,
                landing_store_discarded_draws: global.landing.store_discarded,
                landing_rows: global
                    .landing
                    .rows
                    .iter()
                    .map(|(key, passes, facts)| LandingRow {
                        pipeline_id: key.pipeline_id,
                        format: format_name(PixelFormat::from_mtl_pixel_format(key.format)),
                        width: key.width,
                        height: key.height,
                        attachments: key.attachments,
                        load: load_name(key.load),
                        store: store_name(key.store),
                        export_index: u32::from(key.export_index),
                        write_mask: u32::from(key.write_mask),
                        blend_enabled: key.blend_enabled,
                        src_factor: blend_factor_name(key.src_color),
                        dst_factor: blend_factor_name(key.dst_color),
                        op: blend_op_name(key.color_op),
                        style: match key.style {
                            2 => "mixed",
                            1 => "indexed",
                            _ => "non-indexed",
                        },
                        verdict: key.verdict,
                        passes: *passes,
                        draws: facts.draws,
                        indexed_draws: facts.indexed_draws,
                        nonindexed_draws: facts.nonindexed_draws,
                        reachable: facts.reachable,
                        unreachable: facts.unreachable(),
                    })
                    .collect(),
                landing_dropped_rows: global.landing.dropped_rows,
                last_pass: global.last_pass,
                failure: global.failure.clone(),
            }
        })
    }

    /// Bounded per-pipeline pass attribution: `(pipeline_id, attachment class,
    /// passes, draws)` rows, one per distinct pair, sorted by pipeline id.
    ///
    /// This is the "which pipeline rendered into a swapchain/offscreen
    /// attachment" half of the RT evidence. It never carries a handle, path or
    /// shader bytes.
    pub fn pass_class_report() -> Vec<(u64, &'static str, u64, u64)> {
        if !enabled() {
            return Vec::new();
        }
        with_global(|global| {
            let mut rows = global.pass_classes.clone();
            rows.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(right.1)));
            rows
        })
    }

    /// [`pass_class_report`] as one bounded JSON array.
    pub fn pass_classes_json() -> String {
        let rows = pass_class_report();
        let body = rows
            .iter()
            .map(|(pipeline_id, attachment, passes, draws)| {
                format!(
                    "{{\"pipeline_id\": {pipeline_id}, \"attachment\": \"{attachment}\", \
                     \"passes\": {passes}, \"draws\": {draws}}}"
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!("[{body}]")
    }

    /// Drops every counter, classification and pending sample.
    pub fn reset() {
        ENABLED.store(0, Ordering::Relaxed);
        #[cfg(test)]
        reset_pipeline_landings();
        with_global(|global| {
            for sample in &global.pending {
                sample.release();
            }
            *global = Global::default();
        });
    }

    /// Minimal JSON string escaping for the bounded failure line.
    fn json_escape(value: &str) -> String {
        let mut out = String::with_capacity(value.len());
        for character in value.chars() {
            match character {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                other if other.is_control() => out.push(' '),
                other => out.push(other),
            }
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The process-wide counters are shared, so these tests run one at a
        /// time even if the harness uses more than one thread.
        static TEST_LOCK: Mutex<()> = Mutex::new(());

        fn info() -> PassInfo {
            PassInfo {
                color_attachments: 1,
                color_format: Some(PixelFormat::Rgba8Unorm),
                color_load: 2,
                color_store: 1,
                depth_attachment: false,
                depth_load: 0,
                depth_format: 0,
                sample: None,
                resolve: None,
                color_targets: [None; MAX_LANDED_ATTACHMENTS],
                depth_target: None,
                landing: [LandingTarget::default(); MAX_LANDED_ATTACHMENTS],
            }
        }

        fn raster(cull: CullMode, front_face: FrontFaceWinding) -> RasterizerState {
            RasterizerState {
                fill: crate::wire_v3::FillMode::Solid,
                cull,
                front_face,
                depth_bias: 0,
                slope_scaled_depth_bias: 0.0,
                depth_bias_clamp: 0.0,
                depth_clip: true,
            }
        }

        fn arm() {
            reset();
            // Bypass the environment read: `enabled()` caches, and the tests
            // want a deterministic armed state regardless of other tests.
            ENABLED.store(2, Ordering::Relaxed);
        }

        /// One draw with no rasterizer state is counted as Metal's default
        /// (cull `None`, clockwise) and the pass line names `default`.
        #[test]
        fn a_draw_without_rasterizer_state_is_recorded_as_default() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            let mut pass = begin(info()).expect("the trace is armed");
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 0);

            let report = report();
            assert_eq!(report.draws, 1);
            assert_eq!(report.cull, [1, 0, 0], "cull none was in force");
            assert_eq!(report.winding, [1, 0], "clockwise was in force");
            assert_eq!(
                report.rasterizer_applied, 0,
                "no non-default rasterizer application"
            );
            let line = report.last_pass.expect("the pass summary").line();
            assert!(line.contains("cull=none/default"), "{line}");
            assert!(line.contains("winding=clockwise/default"), "{line}");
            reset();
        }

        /// A bound colour attachment plus a pipeline export that keeps every
        /// channel is the `landed` verdict, and both indexed and non-indexed
        /// draws are counted in the row.
        #[test]
        fn a_bound_export_lands_and_both_draw_shapes_are_counted() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            let mut bound = info();
            bound.landing[0] = LandingTarget {
                index: 0,
                format: 70,
                width: 64,
                height: 64,
                load: 2,
                store: 1,
                bound: true,
            };
            let mut pass = begin(bound).expect("the trace is armed");
            pass.note_landing_pipeline(Some(PipelineLanding {
                exports: [PipelineExport {
                    index: 0,
                    format: 70,
                    write_mask: 0x0f,
                    blend_enabled: false,
                    src_zero: false,
                    dst_zero: false,
                    color_op_add: true,
                    src_color: 0,
                    dst_color: 0,
                    color_op: 0,
                }; MAX_LANDED_ATTACHMENTS],
                count: 1,
                declared: 1,
            }));
            pass.note_draw(PrimitiveType::Triangle);
            pass.note_draw_indexed(PrimitiveType::Triangle);
            finish(pass, None, 7);

            let report = report();
            assert_eq!(report.landing_passes, 1, "{report:?}");
            assert_eq!(report.landing_draws, 2);
            assert_eq!(report.landing_reachable_draws, 2);
            assert_eq!(report.landing_unreachable_draws, 0);
            assert_eq!(report.landing_indexed_draws, 1);
            assert_eq!(report.landing_nonindexed_draws, 1);
            let row = report.landing_rows.first().expect("one landing row");
            assert_eq!(row.verdict, LANDING_LANDED, "{row:?}");
            assert_eq!(row.style, "mixed");
            assert_eq!(row.write_mask, 0x0f);
            assert_eq!(row.export_index, 0);
            assert!(row.line().contains("landing verdict:"));
            reset();
        }

        /// A reachable export stored `DontCare` keeps reaching the attachment
        /// during the pass but is discarded at the end: the row says
        /// `store-dont-care` and the counter is named, never a silent zero.
        #[test]
        fn a_dont_care_store_is_a_named_landing_drop() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            let mut bound = info();
            bound.landing[0] = LandingTarget {
                index: 0,
                format: 70,
                width: 64,
                height: 64,
                load: 2,
                store: 0,
                bound: true,
            };
            let mut pass = begin(bound).expect("the trace is armed");
            pass.note_landing_pipeline(Some(PipelineLanding {
                exports: [PipelineExport {
                    index: 0,
                    format: 70,
                    write_mask: 0x0f,
                    blend_enabled: false,
                    src_zero: false,
                    dst_zero: false,
                    color_op_add: true,
                    src_color: 0,
                    dst_color: 0,
                    color_op: 0,
                }; MAX_LANDED_ATTACHMENTS],
                count: 1,
                declared: 1,
            }));
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 8);

            let report = report();
            assert_eq!(report.landing_store_discarded_draws, 1, "{report:?}");
            assert_eq!(report.landing_reachable_draws, 1);
            let row = report.landing_rows.first().expect("one landing row");
            assert_eq!(row.verdict, LANDING_STORE_DISCARDED, "{row:?}");
            assert_eq!(row.store, "dont_care");
            reset();
        }

        /// A pipeline whose bake zeroes the write mask is the named
        /// `write-mask-zero` drop, not a measured zero pixel count.
        #[test]
        fn a_zero_write_mask_is_a_named_landing_drop() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            let mut bound = info();
            bound.landing[0] = LandingTarget {
                index: 0,
                format: 70,
                width: 64,
                height: 64,
                load: 2,
                store: 1,
                bound: true,
            };
            let mut pass = begin(bound).expect("the trace is armed");
            pass.note_landing_pipeline(Some(PipelineLanding {
                exports: [PipelineExport {
                    index: 0,
                    format: 70,
                    write_mask: 0,
                    blend_enabled: false,
                    src_zero: false,
                    dst_zero: false,
                    color_op_add: true,
                    src_color: 0,
                    dst_color: 0,
                    color_op: 0,
                }; MAX_LANDED_ATTACHMENTS],
                count: 1,
                declared: 1,
            }));
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 9);

            let report = report();
            assert_eq!(report.landing_write_mask_zero_draws, 1, "{report:?}");
            assert_eq!(report.landing_reachable_draws, 0);
            let row = report.landing_rows.first().expect("one landing row");
            assert_eq!(row.verdict, LANDING_WRITE_MASK_ZERO, "{row:?}");
            reset();
        }

        /// A wire and a pipeline state with the same values are counted per
        /// draw identically, but the pass line names the different sources.
        #[test]
        fn counters_and_pass_line_distinguish_wire_pipeline_and_default() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());

            // Wire: cull back, counter-clockwise.
            arm();
            let wire = raster(CullMode::Back, FrontFaceWinding::CounterClockwise);
            let mut pass = begin(info()).expect("the trace is armed");
            pass.note_rasterizer(&wire);
            note_rasterizer_source(&wire, RasterizerSource::Wire);
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 0);
            let report_wire = report();
            assert_eq!(report_wire.cull, [0, 0, 1], "one back-culled draw");
            assert_eq!(report_wire.winding, [0, 1], "one counter-clockwise draw");
            assert_eq!(report_wire.rasterizer_applied, 1);
            let line = report_wire.last_pass.expect("the pass summary").line();
            assert!(line.contains("cull=back/wire"), "{line}");
            assert!(line.contains("winding=counter_clockwise/wire"), "{line}");

            // Pipeline: cull front, clockwise. Same counting, different source.
            arm();
            let pipeline = raster(CullMode::Front, FrontFaceWinding::Clockwise);
            let mut pass = begin(info()).expect("the trace is armed");
            pass.note_pipeline_rasterizer(&pipeline);
            note_rasterizer_source(&pipeline, RasterizerSource::Pipeline);
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 0);
            let report_pipeline = report();
            assert_eq!(report_pipeline.cull, [0, 1, 0], "one front-culled draw");
            assert_eq!(report_pipeline.winding, [1, 0], "one clockwise draw");
            assert_eq!(report_pipeline.rasterizer_applied, 1);
            let line = report_pipeline.last_pass.expect("the pass summary").line();
            assert!(line.contains("cull=front/pipeline"), "{line}");
            assert!(line.contains("winding=clockwise/pipeline"), "{line}");

            // A default-only pass must not be mistaken for either source.
            arm();
            let mut pass = begin(info()).expect("the trace is armed");
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 0);
            let line = report().last_pass.expect("the pass summary").line();
            assert!(line.contains("cull=none/default"), "{line}");
            assert!(!line.contains("/wire"), "{line}");
            assert!(!line.contains("/pipeline"), "{line}");
            reset();
        }

        /// The cull/winding counters are per draw: setting a state in a pass
        /// with no draw does not inflate them.
        #[test]
        fn rasterizer_counters_are_per_draw_not_per_application() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            let state = raster(CullMode::Back, FrontFaceWinding::Clockwise);
            let mut pass = begin(info()).expect("the trace is armed");
            pass.note_rasterizer(&state);
            note_rasterizer_source(&state, RasterizerSource::Wire);
            // Two applications from two executors, one draw.
            note_rasterizer_source(&state, RasterizerSource::Wire);
            pass.note_draw(PrimitiveType::Triangle);
            finish(pass, None, 0);
            let report = report();
            assert_eq!(report.cull[2], 1, "one draw, not two applications");
            assert_eq!(report.winding[0], 1);
            assert_eq!(report.rasterizer_applied, 2);
            reset();
        }

        /// An undefined `Load` is promoted to `Clear`; a defined `Load` is
        /// kept. The counter rises by exactly the promotions.
        #[test]
        fn undefined_depth_load_is_promoted_and_a_defined_load_is_kept() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            reset();
            assert_eq!(
                resolve_depth_load_for(false, LoadAction::Load),
                (LoadAction::Clear, true),
                "an undefined Load must become Clear"
            );
            assert_eq!(
                resolve_depth_load_for(true, LoadAction::Load),
                (LoadAction::Load, false),
                "a defined Load must be kept"
            );
            assert_eq!(
                resolve_depth_load_for(false, LoadAction::Clear),
                (LoadAction::Clear, false)
            );
            assert_eq!(
                resolve_depth_load_for(false, LoadAction::DontCare),
                (LoadAction::DontCare, false)
            );

            let raw = 0x1234usize as objc::Id;
            forget_attachment(raw);
            assert_eq!(
                resolve_depth_load(raw, LoadAction::Load),
                (LoadAction::Clear, true)
            );
            assert_eq!(
                report().depth_load_promoted_to_clear,
                1,
                "one promotion is published"
            );
            // Still undefined until a command stores to it, so a second Load is
            // promoted again.
            assert_eq!(
                resolve_depth_load(raw, LoadAction::Load),
                (LoadAction::Clear, true)
            );
            note_attachment_defined(raw);
            assert_eq!(
                resolve_depth_load(raw, LoadAction::Load),
                (LoadAction::Load, false),
                "a stored attachment keeps Load"
            );
            assert_eq!(
                report().depth_load_promoted_to_clear,
                2,
                "only the two promoted loads are counted"
            );
            forget_attachment(raw);
            reset();
        }

        /// The skip vocabulary is fixed, and a skip is counted apart from a
        /// failure so an unreadable subresource can never look like a measured
        /// zero.
        #[test]
        fn a_skip_is_named_and_counted_apart_from_a_failure() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            note_sample_skip(SAMPLE_SKIP_MSAA_DONT_CARE);
            note_sample_skip(SAMPLE_SKIP_COLOR_DONT_CARE);
            note_sample_failure("blit encoder unavailable");
            let report = report();
            assert_eq!(report.pass_sample_skips, 2, "two named skips");
            assert_eq!(
                report.pass_sample_skip_reason, SAMPLE_SKIP_COLOR_DONT_CARE,
                "the last skip names its reason"
            );
            assert_eq!(report.pass_sample_failures, 1, "one encoded read failed");
            assert_eq!(
                report.pass_sampled_passes, 0,
                "a skip is not a sample and not a measured zero"
            );
            let json = report.json_value();
            assert!(json.contains("\"pass_sample_skips\": 2"), "{json}");
            assert!(
                json.contains("\"pass_sample_skip_reason\": \"color_store_dont_care\""),
                "{json}"
            );
            assert!(json.contains("\"pass_sampled_passes\": 0"), "{json}");
            reset();
        }

        /// A `DontCare` colour attachment the sample ledger reaches is counted
        /// as a named defect: its contents after the pass are undefined.
        #[test]
        fn a_dont_care_colour_store_is_a_named_defect() {
            let _guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
            arm();
            note_color_store_dont_care_sampled();
            let report = report();
            assert_eq!(
                report.color_store_dont_care_sampled, 1,
                "the pair is counted"
            );
            assert_eq!(
                report.failure.as_deref(),
                Some("color_store_dont_care_sampled"),
                "the defect is named"
            );
            let json = report.json_value();
            assert!(
                json.contains("\"color_store_dont_care_sampled\": 1"),
                "{json}"
            );
            reset();
        }

        /// The sample-subresource decision: a multisampled attachment is never
        /// read in place, a `DontCare` attachment is never read at all, and
        /// every unreadable subresource names its reason.
        #[test]
        fn the_sample_plan_never_reads_multisample_storage_as_one_sample() {
            use super::super::{
                MTL_STORE_ACTION_DONT_CARE, MTL_STORE_ACTION_MULTISAMPLE_RESOLVE,
                MTL_STORE_ACTION_STORE, MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE,
            };
            // Single-sample, stored: read in place.
            assert_eq!(
                sample_plan(1, MTL_STORE_ACTION_STORE, false, 4, 3840, 2160),
                SamplePlan::Direct
            );
            // Multisample, stored: resolve into a scratch.
            assert_eq!(
                sample_plan(4, MTL_STORE_ACTION_STORE, false, 4, 1920, 1080),
                SamplePlan::ResolveToScratch
            );
            // Multisample, stored and resolved: the pass's resolve texture.
            assert_eq!(
                sample_plan(
                    4,
                    MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE,
                    true,
                    4,
                    1920,
                    1080
                ),
                SamplePlan::Resolved
            );
            // Multisample, resolved and discarded without a resolve texture:
            // nothing is readable.
            assert_eq!(
                sample_plan(
                    4,
                    MTL_STORE_ACTION_MULTISAMPLE_RESOLVE,
                    false,
                    4,
                    1920,
                    1080
                ),
                SamplePlan::Skip(SAMPLE_SKIP_MSAA_NO_RESOLVE)
            );
            // Multisample, `DontCare`: the samples are undefined.
            assert_eq!(
                sample_plan(4, MTL_STORE_ACTION_DONT_CARE, false, 4, 1920, 1080),
                SamplePlan::Skip(SAMPLE_SKIP_MSAA_DONT_CARE)
            );
            // Single-sample `DontCare`: also undefined.
            assert_eq!(
                sample_plan(1, MTL_STORE_ACTION_DONT_CARE, false, 4, 8, 8),
                SamplePlan::Skip(SAMPLE_SKIP_COLOR_DONT_CARE)
            );
            // An attachment smaller than one block, and an unreadable format.
            assert_eq!(
                sample_plan(1, MTL_STORE_ACTION_STORE, false, 4, 1, 4),
                SamplePlan::Skip(SAMPLE_SKIP_EXTENT)
            );
            assert_eq!(
                sample_plan(1, MTL_STORE_ACTION_STORE, false, 2, 64, 64),
                SamplePlan::Skip(SAMPLE_SKIP_FORMAT)
            );
        }

        /// A 4K black target with one coloured quad at its centre: the `(0,0)`
        /// corner reads zero, the whole-frame grid reads the quad. This is the
        /// case the two-window probe could not see.
        #[test]
        fn a_centred_quad_in_a_black_4k_target_is_detected() {
            let (width, height) = (3840u32, 2160u32);
            let grid = sample_grid(4, width, height).expect("a 4K RGBA8 target is samplable");
            assert_eq!(grid.len, 16_384, "4,096 RGBA8 texels");
            // Transparent black with a 400x400 opaque green quad at the centre.
            let mut image = vec![0u8; width as usize * height as usize * 4];
            let quad = 400u32;
            let left = width / 2 - quad / 2;
            let top = height / 2 - quad / 2;
            for y in top..top + quad {
                for x in left..left + quad {
                    let at = (y as usize * width as usize + x as usize) * 4;
                    image[at..at + 4].copy_from_slice(&[0, 200, 0, 255]);
                }
            }
            let sample = gather_sample_grid(&image, width, height, grid);
            assert_eq!(sample.len(), grid.len);
            assert!(
                sample[..grid.block_bytes()].iter().all(|byte| *byte == 0),
                "the (0,0) corner window is black"
            );
            let verdict = analyze_sample(&sample, grid, Some(PixelOrder::Rgba))
                .expect("an RGBA8 sample is classifiable");
            assert_eq!(verdict.pixels, 4_096, "{verdict:?}");
            assert!(
                verdict.nonzero_pixels > 0,
                "the centred quad reached the grid: {verdict:?}"
            );
            assert!(
                verdict.unique_luma_buckets > 1,
                "black plus the quad is at least two luma classes: {verdict:?}"
            );
            assert_eq!(verdict.min_rgba, [0, 0, 0, 0], "{verdict:?}");
            assert!(
                verdict.max_rgba[1] > 0,
                "the quad's green channel is the maximum: {verdict:?}"
            );
        }

        /// An all-black target is a measured zero: no non-zero pixel and one
        /// luma class (the classifier's class `0`).
        #[test]
        fn an_all_black_target_reports_a_measured_zero() {
            let (width, height) = (3840u32, 2160u32);
            let grid = sample_grid(4, width, height).expect("a 4K RGBA8 target is samplable");
            let image = vec![0u8; width as usize * height as usize * 4];
            let sample = gather_sample_grid(&image, width, height, grid);
            let verdict = analyze_sample(&sample, grid, Some(PixelOrder::Rgba))
                .expect("an RGBA8 sample is classifiable");
            assert_eq!(verdict.pixels, 4_096, "{verdict:?}");
            assert_eq!(verdict.nonzero_pixels, 0, "{verdict:?}");
            assert_eq!(verdict.nonzero_bytes, 0, "{verdict:?}");
            assert_eq!(
                verdict.unique_luma_buckets, 1,
                "one class, not an unmeasured zero: {verdict:?}"
            );
        }

        /// The grid reaches the last row and column of the attachment, and the
        /// plan never reads more than [`MAX_SAMPLE_BYTES`].
        #[test]
        fn the_grid_reaches_the_far_corner_and_stays_bounded() {
            let (width, height) = (3840u32, 2160u32);
            let grid = sample_grid(4, width, height).expect("a 4K RGBA8 target is samplable");
            assert!(grid.pixels >= 4_000, "at least 4,000 sampled pixels");
            assert!(grid.len <= MAX_SAMPLE_BYTES, "{} bytes", grid.len);
            assert_eq!(sample_block_origin(0, grid.grid, width, grid.block), 0);
            assert_eq!(
                sample_block_origin(grid.grid - 1, grid.grid, width, grid.block),
                width - grid.block,
                "the last column window is flush with the right edge"
            );
            assert_eq!(
                sample_block_origin(grid.grid - 1, grid.grid, height, grid.block),
                height - grid.block,
                "the last row window is flush with the bottom edge"
            );

            // A texel at the opposite corner really is in the grid.
            let mut image = vec![0u8; width as usize * height as usize * 4];
            let at = ((height - 1) as usize * width as usize + (width - 1) as usize) * 4;
            image[at..at + 4].copy_from_slice(&[9, 9, 9, 9]);
            let sample = gather_sample_grid(&image, width, height, grid);
            assert!(
                sample.chunks_exact(4).any(|texel| texel == [9, 9, 9, 9]),
                "the bottom-right texel is sampled"
            );

            // An 8-byte format halves the plan to stay inside the byte budget.
            let wide = sample_grid(8, width, height).expect("an 8-byte format is samplable");
            assert!(wide.len <= MAX_SAMPLE_BYTES, "{} bytes", wide.len);
            assert!(wide.pixels < grid.pixels, "{wide:?}");

            // A tiny attachment is sampled no wider than its own extent, and
            // anything smaller than one block is a named skip, not a sample.
            let small = sample_grid(4, 8, 8).expect("an 8x8 target holds one block");
            assert_eq!(small.grid, 7, "{small:?}");
            assert!(small.len <= MAX_SAMPLE_BYTES, "{small:?}");
            assert!(sample_grid(4, 1, 4).is_none(), "smaller than one block");
            assert!(sample_grid(2, 64, 64).is_none(), "unreadable format");
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::transport::MetalTransport;

    /// A pass sized to its smallest attachment (Cycle 66) makes a title's
    /// full-surface viewport exceed the pass extent; Metal refuses the pass at
    /// commit unless the viewport is clipped the way D3D12 clips it. The clamp
    /// keeps a legal rectangle for every input, including one entirely outside
    /// the extent.
    #[test]
    fn a_viewport_and_scissor_are_clamped_to_the_pass_extent() {
        let extent = (256, 128);
        let full = Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 3840.0,
            height: 2160.0,
            znear: 0.0,
            zfar: 1.0,
        };
        let clamped = clamp_viewport_to_extent(full, extent);
        assert_eq!(
            (clamped.origin_x, clamped.origin_y),
            (0.0, 0.0),
            "an in-bounds origin is kept"
        );
        assert_eq!(
            (clamped.width, clamped.height),
            (256.0, 128.0),
            "a larger viewport is clipped to the extent, not refused"
        );
        assert_eq!(
            (clamped.znear, clamped.zfar),
            (0.0, 1.0),
            "the depth range is carried, not normalised"
        );
        // A smaller viewport is untouched.
        let small = Viewport {
            origin_x: 16.0,
            origin_y: 8.0,
            width: 32.0,
            height: 24.0,
            znear: 0.25,
            zfar: 0.75,
        };
        assert_eq!(clamp_viewport_to_extent(small, extent), small);
        // A partial overlap is clipped at the far edge.
        let offset = Viewport {
            origin_x: 200.0,
            origin_y: 100.0,
            width: 200.0,
            height: 100.0,
            znear: 0.0,
            zfar: 1.0,
        };
        let clipped = clamp_viewport_to_extent(offset, extent);
        assert_eq!((clipped.width, clipped.height), (56.0, 28.0));
        // A viewport beyond the extent still names one legal pixel.
        let outside = Viewport {
            origin_x: 9000.0,
            origin_y: 9000.0,
            width: 16.0,
            height: 16.0,
            znear: 0.0,
            zfar: 1.0,
        };
        let corner = clamp_viewport_to_extent(outside, extent);
        assert_eq!(
            (corner.origin_x, corner.origin_y, corner.width, corner.height),
            (255.0, 127.0, 1.0, 1.0)
        );

        let scissor = ScissorRect {
            x: 0,
            y: 0,
            width: 3840,
            height: 2160,
        };
        let clamped = clamp_scissor_to_extent(scissor, extent);
        assert_eq!((clamped.width, clamped.height), (256, 128));
        let outside = ScissorRect {
            x: 9000,
            y: 9000,
            width: 0,
            height: 0,
        };
        let corner = clamp_scissor_to_extent(outside, extent);
        assert_eq!(
            (corner.x, corner.y, corner.width, corner.height),
            (255, 127, 1, 1),
            "a zero-sized scissor outside the extent stays legal"
        );
    }

    /// Every `PrimitiveType` must keep its own `MTLPrimitiveType` value: a
    /// collapsed mapping is exactly what made Boot #33 encode strips, lines and
    /// points as triangles (ADR-065).
    #[test]
    fn every_primitive_type_maps_to_its_own_metal_value() {
        let expected = [
            (PrimitiveType::Point, MTL_PRIMITIVE_TYPE_POINT),
            (PrimitiveType::Line, MTL_PRIMITIVE_TYPE_LINE),
            (PrimitiveType::LineStrip, MTL_PRIMITIVE_TYPE_LINE_STRIP),
            (PrimitiveType::Triangle, MTL_PRIMITIVE_TYPE_TRIANGLE),
            (
                PrimitiveType::TriangleStrip,
                MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP,
            ),
        ];
        let mut seen = std::collections::HashSet::new();
        for (primitive, mtl) in expected {
            assert_eq!(primitive.mtl_value(), mtl, "{primitive:?}");
            assert!(seen.insert(mtl), "{primitive:?} collapsed onto {mtl}");
        }
        assert_eq!(seen.len(), 5, "five distinct Metal primitive values");
    }

    /// The process-wide indexed-draw counters are shared, so the cases that
    /// reset and read them run one at a time.
    static INDEXED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn indexed_request(
        topology: PrimitiveTopology,
        index_type: IndexType,
        binding_offset: usize,
        buffer_length: Option<usize>,
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
    ) -> IndexedDrawRequest {
        IndexedDrawRequest {
            topology,
            index_type,
            binding_offset,
            buffer_length,
            index_count,
            instance_count: 1,
            first_index,
            base_vertex,
            base_instance: 0,
        }
    }

    fn drawn_plan(outcome: IndexedDrawOutcome) -> IndexedDrawPlan {
        match outcome {
            IndexedDrawOutcome::Drawn(plan) => plan,
            other => panic!("expected an encoded indexed draw, got {other:?}"),
        }
    }

    fn refusal(outcome: IndexedDrawOutcome) -> IndexedDrawRefusal {
        match outcome {
            IndexedDrawOutcome::Refused { reason } => reason,
            other => panic!("expected a named refusal, got {other:?}"),
        }
    }

    /// 16-bit and 32-bit wire formats must select their own `MTLIndexType`
    /// (0 vs 1) and their own element width. A collapsed mapping reads every
    /// index as the wrong width and every range check is then wrong too.
    #[test]
    fn index_format_selects_the_matching_metal_index_width() {
        assert_eq!(
            IndexType::from_format(IndexFormat::Uint16),
            IndexType::Uint16
        );
        assert_eq!(
            IndexType::from_format(IndexFormat::Uint32),
            IndexType::Uint32
        );
        assert_eq!(IndexType::Uint16.mtl_value(), MTL_INDEX_TYPE_UINT16);
        assert_eq!(IndexType::Uint32.mtl_value(), MTL_INDEX_TYPE_UINT32);
        assert_ne!(IndexType::Uint16.mtl_value(), IndexType::Uint32.mtl_value());
        assert_eq!(IndexType::Uint16.stride(), 2);
        assert_eq!(IndexType::Uint32.stride(), 4);
    }

    #[test]
    fn indexed_draw_16bit_happy_path_keeps_the_wire_index_count() {
        let plan = drawn_plan(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(12),
            6,
            0,
            0,
        )));
        assert_eq!(plan.primitive, PrimitiveType::Triangle);
        assert_eq!(plan.index_buffer_offset, 0);
        assert_eq!(plan.index_count, 6, "the wire's index count is forwarded");
        assert_eq!(plan.instance_count, 1);
        assert_eq!(plan.base_vertex, 0);
        assert_eq!(plan.base_instance, 0);
    }

    #[test]
    fn indexed_draw_32bit_happy_path_keeps_the_wire_index_count() {
        let plan = drawn_plan(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleStrip,
            IndexType::Uint32,
            0,
            Some(24),
            6,
            0,
            0,
        )));
        assert_eq!(plan.primitive, PrimitiveType::TriangleStrip);
        assert_eq!(plan.index_buffer_offset, 0);
        assert_eq!(plan.index_count, 6);
    }

    /// A non-zero binding offset alone reaches Metal unchanged.
    #[test]
    fn indexed_draw_offset_only_is_forwarded() {
        let plan = drawn_plan(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            8,
            Some(20),
            6,
            0,
            0,
        )));
        assert_eq!(plan.index_buffer_offset, 8);
    }

    /// `first_index` is multiplied by the element width, not added raw.
    #[test]
    fn indexed_draw_first_index_only_advances_by_the_element_width() {
        let u16_plan = drawn_plan(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(32),
            6,
            5,
            0,
        )));
        assert_eq!(u16_plan.index_buffer_offset, 10, "5 indices * 2 bytes");

        let u32_plan = drawn_plan(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint32,
            0,
            Some(64),
            6,
            5,
            0,
        )));
        assert_eq!(u32_plan.index_buffer_offset, 20, "5 indices * 4 bytes");
    }

    /// A negative base vertex must reach Metal with its sign intact.
    #[test]
    fn indexed_draw_base_vertex_only_preserves_the_sign() {
        let plan = drawn_plan(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(12),
            6,
            0,
            -3,
        )));
        assert_eq!(plan.base_vertex, -3);
        assert_eq!(plan.index_buffer_offset, 0, "baseVertex is not an offset");
    }

    /// The combined shape a real title sends: non-zero binding offset,
    /// non-zero first index, negative base vertex, several instances and a
    /// non-zero first instance.
    #[test]
    fn indexed_draw_combined_offsets_instances_and_base_vertex() {
        let mut request = indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint32,
            12,
            Some(64),
            4,
            3,
            -5,
        );
        request.instance_count = 7;
        request.base_instance = 2;
        let plan = drawn_plan(plan_indexed_draw(request));
        assert_eq!(plan.index_buffer_offset, 24, "12 + 3 indices * 4 bytes");
        assert_eq!(plan.base_vertex, -5);
        assert_eq!(plan.instance_count, 7);
        assert_eq!(plan.base_instance, 2);
        assert_eq!(plan.index_count, 4);
    }

    #[test]
    fn indexed_draw_window_past_the_buffer_is_a_named_refusal() {
        let reason = refusal(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(20),
            11,
            0,
            0,
        )));
        assert_eq!(reason, IndexedDrawRefusal::IndexRangeOutOfBounds);
        assert_eq!(reason.name(), "index_range_out_of_bounds");

        // The binding offset counts against the same window.
        let offset_reason = refusal(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint32,
            20,
            Some(40),
            6,
            0,
            0,
        )));
        assert_eq!(offset_reason, IndexedDrawRefusal::IndexRangeOutOfBounds);
    }

    #[test]
    fn indexed_draw_offset_arithmetic_overflow_is_a_named_refusal() {
        let reason = refusal(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            usize::MAX - 1,
            Some(usize::MAX),
            6,
            0,
            0,
        )));
        assert_eq!(reason, IndexedDrawRefusal::IndexOffsetOverflow);
        assert_eq!(reason.name(), "index_offset_overflow");
    }

    #[test]
    fn indexed_draw_zero_index_count_is_a_counted_noop() {
        let _guard = INDEXED_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        reset_indexed_draw_stats();
        let outcome = plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(12),
            0,
            0,
            0,
        ));
        assert_eq!(
            outcome,
            IndexedDrawOutcome::NoOp {
                reason: IndexedDrawNoOp::ZeroIndexCount
            }
        );
        note_indexed_draw_outcome(outcome);
        let stats = indexed_draw_stats();
        assert_eq!(stats.noops, 1, "the no-op is counted");
        assert_eq!(stats.encoded, 0, "a no-op is not an encoded draw");
        assert_eq!(stats.refusals, [0; 7], "a no-op is not a refusal");
        reset_indexed_draw_stats();
    }

    /// Each named refusal lands in its own bucket and never in `encoded`.
    #[test]
    fn indexed_draw_refusals_are_counted_under_their_own_names() {
        let _guard = INDEXED_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        reset_indexed_draw_stats();
        let cases = [
            (
                indexed_request(
                    PrimitiveTopology::TriangleList,
                    IndexType::Uint16,
                    0,
                    None,
                    6,
                    0,
                    0,
                ),
                IndexedDrawRefusal::MissingIndexBuffer,
            ),
            (
                indexed_request(
                    PrimitiveTopology::RectList,
                    IndexType::Uint16,
                    0,
                    Some(12),
                    6,
                    0,
                    0,
                ),
                IndexedDrawRefusal::UnsupportedTopology,
            ),
        ];
        for (request, expected) in cases {
            let outcome = plan_indexed_draw(request);
            assert_eq!(outcome, IndexedDrawOutcome::Refused { reason: expected });
            note_indexed_draw_outcome(outcome);
        }
        let stats = indexed_draw_stats();
        assert_eq!(stats.encoded, 0);
        assert_eq!(stats.noops, 0);
        assert_eq!(
            stats.refusals[IndexedDrawRefusal::MissingIndexBuffer.index()],
            1
        );
        assert_eq!(
            stats.refusals[IndexedDrawRefusal::UnsupportedTopology.index()],
            1
        );
        assert_eq!(
            stats.refusals.iter().sum::<u64>(),
            2,
            "exactly the two refusals are counted"
        );
        reset_indexed_draw_stats();
    }

    #[test]
    fn indexed_draw_missing_or_empty_index_buffer_is_a_named_refusal() {
        let missing = refusal(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            None,
            6,
            0,
            0,
        )));
        assert_eq!(missing, IndexedDrawRefusal::MissingIndexBuffer);
        assert_eq!(missing.name(), "missing_index_buffer");

        let empty = refusal(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(0),
            6,
            0,
            0,
        )));
        assert_eq!(empty, IndexedDrawRefusal::EmptyIndexBuffer);
        assert_eq!(empty.name(), "empty_index_buffer");
    }

    #[test]
    fn indexed_draw_zero_instance_count_is_a_named_refusal() {
        let mut request = indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint16,
            0,
            Some(12),
            6,
            0,
            0,
        );
        request.instance_count = 0;
        let reason = refusal(plan_indexed_draw(request));
        assert_eq!(reason, IndexedDrawRefusal::ZeroInstanceCount);
        assert_eq!(reason.name(), "zero_instance_count");
    }

    #[test]
    fn indexed_draw_unaligned_binding_offset_is_a_named_refusal() {
        let reason = refusal(plan_indexed_draw(indexed_request(
            PrimitiveTopology::TriangleList,
            IndexType::Uint32,
            2,
            Some(32),
            6,
            0,
            0,
        )));
        assert_eq!(reason, IndexedDrawRefusal::UnalignedIndexBufferOffset);
        assert_eq!(reason.name(), "unaligned_index_buffer_offset");
    }

    /// Every non-rect topology keeps its own Metal primitive and its wire
    /// index count; a rect list is refused by name instead of being drawn as
    /// a half-covered triangle (ADR-065).
    #[test]
    fn indexed_topologies_keep_their_primitive_or_refuse_by_name() {
        let cases = [
            (PrimitiveTopology::PointList, Some(PrimitiveType::Point)),
            (PrimitiveTopology::LineList, Some(PrimitiveType::Line)),
            (PrimitiveTopology::LineStrip, Some(PrimitiveType::LineStrip)),
            (
                PrimitiveTopology::TriangleList,
                Some(PrimitiveType::Triangle),
            ),
            (
                PrimitiveTopology::TriangleStrip,
                Some(PrimitiveType::TriangleStrip),
            ),
            (PrimitiveTopology::RectList, None),
        ];
        for (topology, primitive) in cases {
            assert_eq!(indexed_primitive(topology), primitive, "{topology:?}");
            let outcome = plan_indexed_draw(indexed_request(
                topology,
                IndexType::Uint16,
                0,
                Some(18),
                9,
                0,
                0,
            ));
            match primitive {
                Some(primitive) => {
                    let plan = drawn_plan(outcome);
                    assert_eq!(plan.primitive, primitive, "{topology:?}");
                    assert_eq!(plan.index_count, 9, "{topology:?} keeps the count");
                }
                None => {
                    let reason = refusal(outcome);
                    assert_eq!(reason, IndexedDrawRefusal::UnsupportedTopology);
                    assert_eq!(reason.name(), "unsupported_topology");
                }
            }
        }
    }

    /// The HDR and integer colour formats a title binds as render targets map
    /// to the `MTLPixelFormat` values in the Metal headers and back.
    ///
    /// The values are asserted literally (not read from the registry) so a
    /// wrong table row cannot make the test agree with the bug. An attachment
    /// format this module does not model stays refused.
    #[test]
    fn hdr_and_integer_attachment_formats_round_trip_to_metals_values() {
        let expected = [
            (PixelFormat::R16Float, 25u32, 2u32),
            (PixelFormat::R16Unorm, 20, 2),
            (PixelFormat::R8UnormSrgb, 11, 1),
            (PixelFormat::R8Uint, 13, 1),
            (PixelFormat::Rg8Unorm, 30, 2),
            (PixelFormat::Rg8UnormSrgb, 31, 2),
            (PixelFormat::Bgr5a1Unorm, 43, 2),
            (PixelFormat::Abgr4Unorm, 42, 2),
            (PixelFormat::R32Uint, 53, 4),
            (PixelFormat::R32Sint, 54, 4),
            (PixelFormat::R32Float, 55, 4),
            (PixelFormat::Rg16Unorm, 60, 4),
            (PixelFormat::Rg16Snorm, 62, 4),
            (PixelFormat::Rg16Uint, 63, 4),
            (PixelFormat::Rg16Sint, 64, 4),
            (PixelFormat::Rg16Float, 65, 4),
            (PixelFormat::Rgb10a2Unorm, 90, 4),
            (PixelFormat::Rg11b10Float, 92, 4),
            (PixelFormat::Rg32Uint, 103, 8),
            (PixelFormat::Rg32Sint, 104, 8),
            (PixelFormat::Rg32Float, 105, 8),
            (PixelFormat::Rgba16Unorm, 110, 8),
            (PixelFormat::Rgba16Snorm, 112, 8),
            (PixelFormat::Rgba16Float, 115, 8),
            (PixelFormat::Rgba32Uint, 123, 16),
            (PixelFormat::Rgba32Sint, 124, 16),
        ];
        for (format, mtl, bytes) in expected {
            assert_eq!(format.mtl_pixel_format(), mtl as usize, "{format:?}");
            assert_eq!(
                PixelFormat::from_mtl_pixel_format(mtl as usize),
                Some(format),
                "{format:?} must resolve from MTL {mtl}"
            );
            assert!(format.is_color(), "{format:?} is a colour attachment");
            assert!(!format.is_depth(), "{format:?} is not a depth attachment");
            assert_eq!(format.bytes_per_texel(), bytes, "{format:?}");
        }
    }

    /// The formats that were already supported keep their values, and a Metal
    /// format this module does not model is still refused rather than guessed.
    #[test]
    fn existing_attachment_formats_and_unknown_metal_values_are_unchanged() {
        let kept = [
            (PixelFormat::Bgra8Unorm, 80usize),
            (PixelFormat::Bgra8Srgb, 81),
            (PixelFormat::Rgba8Unorm, 70),
            (PixelFormat::Rgba8Srgb, 71),
            (PixelFormat::R8Unorm, 10),
            (PixelFormat::A8Unorm, 1),
            (PixelFormat::Rgba32Float, 125),
            (PixelFormat::Depth32Float, 252),
            (PixelFormat::Depth32FloatStencil8, 260),
            (PixelFormat::Depth16Unorm, 250),
        ];
        for (format, mtl) in kept {
            assert_eq!(format.mtl_pixel_format(), mtl, "{format:?}");
            assert_eq!(
                PixelFormat::from_mtl_pixel_format(mtl),
                Some(format),
                "{format:?}"
            );
        }

        // Stencil8 (253), BC1 (130), a video format (240) and invalid (0) are
        // not render-attachment formats and stay refused.
        for unsupported in [0usize, 130, 240, 253, 261, 262, 9999] {
            assert_eq!(
                PixelFormat::from_mtl_pixel_format(unsupported),
                None,
                "MTL {unsupported} must stay unsupported"
            );
        }
    }

    /// Every uncompressed colour row of the canonical `TextureFormat` table
    /// must resolve through the attachment-facing `PixelFormat`.
    ///
    /// This is the guard against the class that cost Cycle 65 and 66 one
    /// unknown-handle refusal family each: the registry could create a texture
    /// (RG8_SNORM at MTL 32, R8_UINT at 13) that the attachment enum did not
    /// name, so the render pass collapsed into `UnknownHandle` and the real
    /// cause stayed hidden for a whole cycle.
    #[test]
    fn every_renderable_canonical_colour_format_has_an_attachment_row() {
        use crate::macos::registry::{FormatKind, TextureFormat};
        let mut checked = 0;
        for format in TextureFormat::ALL {
            if format.kind() != FormatKind::Colour || format.is_block_compressed() {
                continue;
            }
            // R9G9B9E5 (shared exponent) is a colour *sample* format only:
            // Metal does not accept it as a colour attachment, so it has no
            // attachment row and must not be given one.
            if format == TextureFormat::Rg9b9e5Float {
                continue;
            }
            let mtl = format.mtl_pixel_format();
            assert!(
                PixelFormat::from_mtl_pixel_format(mtl).is_some(),
                "{format:?} maps to MTL {mtl} but has no PixelFormat attachment row"
            );
            checked += 1;
        }
        assert!(checked >= 20, "the census must cover the real table, saw {checked}");
    }

    /// Integer planes name their write semantics separately from float ones,
    /// because D3D12 clamps and rounds integer colour writes differently.
    #[test]
    fn integer_colour_formats_are_flagged_separately_from_float_ones() {
        for format in PixelFormat::ALL {
            let integer = matches!(
                format,
                PixelFormat::R32Uint
                    | PixelFormat::R8Uint
                    | PixelFormat::R8Sint
                    | PixelFormat::R16Uint
                    | PixelFormat::R16Sint
                    | PixelFormat::Rg8Uint
                    | PixelFormat::Rg8Sint
                    | PixelFormat::Rgba8Uint
                    | PixelFormat::Rgba8Sint
                    | PixelFormat::Rgba16Uint
                    | PixelFormat::Rgba16Sint
                    | PixelFormat::Rgb10a2Uint
                    | PixelFormat::R32Sint
                    | PixelFormat::Rg16Uint
                    | PixelFormat::Rg16Sint
                    | PixelFormat::Rg32Uint
                    | PixelFormat::Rg32Sint
                    | PixelFormat::Rgba32Uint
                    | PixelFormat::Rgba32Sint
            );
            assert_eq!(format.is_integer(), integer, "{format:?}");
        }
        assert!(!PixelFormat::R32Float.is_integer());
        assert!(PixelFormat::R32Float.is_color());
    }

    /// Apple's `MTLPixelFormatDepth32Float_Stencil8` is 260, not 253
    /// (`Stencil8` is 253). The wrong constant here made every
    /// `D32_FLOAT_S8X24_UINT` render attachment unresolvable and was the true
    /// cause of Boot #26's 52 `BeginRenderPass` refusals (ADR-054).
    #[test]
    fn depth32_float_stencil8_uses_metals_real_pixel_format_value() {
        assert_eq!(PixelFormat::Depth32FloatStencil8.mtl_pixel_format(), 260);
        assert_eq!(
            PixelFormat::from_mtl_pixel_format(260),
            Some(PixelFormat::Depth32FloatStencil8)
        );
        assert_eq!(PixelFormat::from_mtl_pixel_format(253), None);
        assert!(PixelFormat::Depth32FloatStencil8.is_depth());
        assert!(PixelFormat::Depth32FloatStencil8.has_stencil());
    }

    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;
    const PIXEL_COUNT: usize = (WIDTH * HEIGHT) as usize;

    /// Full-screen triangle driven entirely by inline root constants: three
    /// positions in vertex bytes and the fragment colour in fragment bytes.
    const FULLSCREEN_MSL: &str = r#"
        #include <metal_stdlib>
        using namespace metal;

        struct VOut {
            float4 position [[position]];
        };

        vertex VOut vm_fullscreen_vertex(uint vid [[vertex_id]],
                                         constant float2 *positions [[buffer(0)]]) {
            VOut out;
            out.position = float4(positions[vid], 0.0, 1.0);
            return out;
        }

        fragment float4 vm_fullscreen_fragment(constant float4 &color [[buffer(0)]]) {
            return color;
        }
    "#;

    /// Indexed draw with a non-zero base vertex: the index buffer addresses the
    /// first three slots, which `baseVertex` shifts onto the real triangle.
    const INDEXED_MSL: &str = r#"
        #include <metal_stdlib>
        using namespace metal;

        struct VOut {
            float4 position [[position]];
        };

        vertex VOut vm_indexed_vertex(uint vid [[vertex_id]],
                                      constant float2 *positions [[buffer(0)]]) {
            VOut out;
            out.position = float4(positions[vid], 0.0, 1.0);
            return out;
        }

        fragment float4 vm_indexed_fragment() {
            return float4(1.0, 0.0, 0.0, 1.0);
        }
    "#;

    fn open_transport() -> DirectMetalTransport {
        DirectMetalTransport::new().expect("Metal device should open")
    }

    fn color_target(transport: &DirectMetalTransport) -> RenderTarget {
        transport
            .create_render_target_2d(WIDTH, HEIGHT, PixelFormat::Bgra8Unorm)
            .expect("BGRA8 render target should be created")
    }

    fn as_bytes<T>(values: &[T]) -> &[u8] {
        // SAFETY: Only `f32` and `u16` arrays are passed here; both are plain
        // data with no padding, so the byte view covers exactly the values.
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    /// Allocates a shared-storage `MTLBuffer` preloaded with `bytes`.
    fn shared_buffer(transport: &DirectMetalTransport, bytes: &[u8]) -> ObjcObject {
        // SAFETY: `device` is valid; storage mode `0` is shared and the length
        // is at least one byte, so Metal returns a retained CPU-visible buffer.
        let raw =
            unsafe { objc::msg_send_new_buffer(transport.device_raw(), bytes.len().max(4), 0) };
        let buffer = ObjcObject::from_retained(raw).expect("shared MTLBuffer allocation");
        // SAFETY: `buffer` is a live shared-storage buffer with `contents`
        // pointing at least `bytes.len()` writable bytes.
        let contents = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) };
        assert!(!contents.is_null(), "shared buffer has no contents");
        // SAFETY: `contents` is valid for `bytes.len()` bytes and does not
        // overlap `bytes`, which is a Rust slice.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.cast::<u8>(), bytes.len());
        }
        buffer
    }

    /// Reads every pixel back as BGRA8 quads.
    fn read_back(transport: &DirectMetalTransport, target: &RenderTarget) -> Vec<[u8; 4]> {
        let bytes = read_back_texture(transport, target);
        assert_eq!(bytes.len(), PIXEL_COUNT * 4, "readback byte count mismatch");
        bytes.as_chunks::<4>().0.to_vec()
    }

    #[test]
    fn full_screen_triangle_writes_expected_bgra_pixels() {
        const GREEN_BGRA: [u8; 4] = [0, 255, 0, 255];

        let transport = open_transport();
        let color = color_target(&transport);
        let pass =
            RenderPass::new(RenderAttachment::color(color).with_clear_color([0.0, 0.0, 0.0, 1.0]))
                .expect("colour-only render pass should validate");
        let pipeline = GraphicsPipeline::compile(
            &transport,
            FULLSCREEN_MSL,
            "vm_fullscreen_vertex",
            "vm_fullscreen_fragment",
            PixelFormat::Bgra8Unorm,
            None,
        )
        .expect("full-screen pipeline should compile");

        let positions: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

        let mut encoder =
            RenderEncoder::new(&transport, &pass, &pipeline).expect("encoder should be created");
        encoder
            .set_viewport(Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: WIDTH as f64,
                height: HEIGHT as f64,
                znear: 0.0,
                zfar: 1.0,
            })
            .expect("viewport should be valid");
        encoder
            .set_scissor_rect(ScissorRect {
                x: 0,
                y: 0,
                width: WIDTH,
                height: HEIGHT,
            })
            .expect("scissor should be valid");
        encoder
            .set_vertex_bytes(as_bytes(&positions), 0)
            .expect("vertex root constants should bind");
        encoder
            .set_fragment_bytes(as_bytes(&green), 0)
            .expect("fragment root constants should bind");
        encoder
            .draw_primitives(PrimitiveType::Triangle, 0, 3)
            .expect("full-screen draw should encode");
        encoder.finish().expect("render pass should complete");

        let pixels = read_back(&transport, pass.color_target());
        let mut mismatches = 0usize;
        let mut first_bad = None;
        for (index, pixel) in pixels.iter().enumerate() {
            if *pixel != GREEN_BGRA {
                mismatches += 1;
                first_bad.get_or_insert((index, *pixel));
            }
        }
        assert_eq!(
            mismatches, 0,
            "expected all {PIXEL_COUNT} pixels green, first mismatch at {first_bad:?}"
        );

        let device = transport.device_info().expect("device_info should succeed");
        eprintln!(
            "render full-screen triangle: device={}, pixels={PIXEL_COUNT}, expected={GREEN_BGRA:?}",
            device.name_str()
        );
    }

    #[test]
    fn indexed_draw_base_vertex_hits_centre_not_corner() {
        const RED_BGRA: [u8; 4] = [0, 0, 255, 255];
        const BLACK_BGRA: [u8; 4] = [0, 0, 0, 255];
        const CENTRE: usize = (HEIGHT / 2 * WIDTH + WIDTH / 2) as usize;
        const CORNER: usize = 0;

        let transport = open_transport();
        let color = color_target(&transport);
        let pass = RenderPass::new(RenderAttachment::color(color))
            .expect("colour-only render pass should validate");
        let pipeline = GraphicsPipeline::compile(
            &transport,
            INDEXED_MSL,
            "vm_indexed_vertex",
            "vm_indexed_fragment",
            PixelFormat::Bgra8Unorm,
            None,
        )
        .expect("indexed pipeline should compile");

        // Slot 0 is deliberately unused; indices [0,1,2] + baseVertex 1 select
        // slots 1..=3, forming a triangle that reaches the top-centre and covers
        // the middle pixel while leaving the top-left corner cleared.
        let vertices: [f32; 8] = [0.0, 0.0, -1.0, -1.0, 1.0, -1.0, 0.0, 1.0];
        let indices: [u16; 3] = [0, 1, 2];
        let vertex_buffer = shared_buffer(&transport, as_bytes(&vertices));
        let index_buffer = shared_buffer(&transport, as_bytes(&indices));

        let mut encoder =
            RenderEncoder::new(&transport, &pass, &pipeline).expect("encoder should be created");
        // SAFETY: Both buffers are live for the whole `encoder` scope, which is
        // consumed by `finish` before either `ObjcObject` drops.
        unsafe {
            encoder
                .set_vertex_buffer(vertex_buffer.as_raw(), 0, 0)
                .expect("vertex buffer should bind");
            encoder
                .draw_indexed_primitives(
                    PrimitiveType::Triangle,
                    indices.len(),
                    IndexType::Uint16,
                    index_buffer.as_raw(),
                    0,
                    1,
                )
                .expect("indexed draw should encode");
        }
        encoder
            .finish()
            .expect("indexed render pass should complete");

        let pixels = read_back(&transport, pass.color_target());
        assert_eq!(
            pixels[CENTRE], RED_BGRA,
            "centre pixel should be covered by the indexed triangle"
        );
        assert_eq!(
            pixels[CORNER], BLACK_BGRA,
            "top-left corner should remain cleared"
        );
        assert_ne!(
            pixels[CENTRE], pixels[CORNER],
            "covered and uncovered pixels must differ"
        );

        let device = transport.device_info().expect("device_info should succeed");
        eprintln!(
            "render indexed draw: device={}, centre={:?}, corner={:?}, base_vertex=1",
            device.name_str(),
            pixels[CENTRE],
            pixels[CORNER]
        );
    }

    /// A refused indexed draw returns `Ok` and leaves the pass encodable: the
    /// full-screen draw that follows still covers every pixel, so one bad
    /// indexed draw cannot cost the rest of the pass.
    #[test]
    fn refused_indexed_draw_does_not_abort_the_pass() {
        const GREEN_BGRA: [u8; 4] = [0, 255, 0, 255];

        let transport = open_transport();
        let color = color_target(&transport);
        let pass = RenderPass::new(RenderAttachment::color(color))
            .expect("colour-only render pass should validate");
        let pipeline = GraphicsPipeline::compile(
            &transport,
            FULLSCREEN_MSL,
            "vm_fullscreen_vertex",
            "vm_fullscreen_fragment",
            PixelFormat::Bgra8Unorm,
            None,
        )
        .expect("full-screen pipeline should compile");

        let indices: [u16; 3] = [0, 1, 2];
        let index_buffer = shared_buffer(&transport, as_bytes(&indices));
        let positions: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

        let mut encoder =
            RenderEncoder::new(&transport, &pass, &pipeline).expect("encoder should be created");
        encoder
            .set_viewport(Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: WIDTH as f64,
                height: HEIGHT as f64,
                znear: 0.0,
                zfar: 1.0,
            })
            .expect("viewport should be valid");
        encoder
            .set_scissor_rect(ScissorRect {
                x: 0,
                y: 0,
                width: WIDTH,
                height: HEIGHT,
            })
            .expect("scissor should be valid");
        // SAFETY: the real buffer is live for the whole encoder scope; the null
        // case never dereferences it.
        unsafe {
            let missing = encoder
                .draw_indexed(
                    PrimitiveTopology::TriangleList,
                    IndexType::Uint16,
                    std::ptr::null_mut(),
                    0,
                    6,
                    1,
                    0,
                    0,
                    0,
                )
                .expect("a refused indexed draw returns Ok");
            assert_eq!(
                missing,
                IndexedDrawOutcome::Refused {
                    reason: IndexedDrawRefusal::MissingIndexBuffer
                }
            );
            let zero = encoder
                .draw_indexed(
                    PrimitiveTopology::TriangleList,
                    IndexType::Uint16,
                    index_buffer.as_raw(),
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                )
                .expect("a zero-count indexed draw is a no-op");
            assert_eq!(
                zero,
                IndexedDrawOutcome::NoOp {
                    reason: IndexedDrawNoOp::ZeroIndexCount
                }
            );
        }
        encoder
            .set_vertex_bytes(as_bytes(&positions), 0)
            .expect("vertex root constants should bind");
        encoder
            .set_fragment_bytes(as_bytes(&green), 0)
            .expect("fragment root constants should bind");
        encoder
            .draw_primitives(PrimitiveType::Triangle, 0, 3)
            .expect("the pass still encodes after the refusal");
        encoder.finish().expect("render pass should complete");

        let pixels = read_back(&transport, pass.color_target());
        assert!(
            pixels.iter().all(|pixel| *pixel == GREEN_BGRA),
            "every pixel should be green after the refused draw"
        );
        let device = transport.device_info().expect("device_info should succeed");
        eprintln!(
            "render refused indexed draw: device={}, pixels={PIXEL_COUNT}",
            device.name_str()
        );
    }

    #[test]
    fn invalid_msl_reports_compile_failed() {
        const BROKEN_MSL: &str = r#"
            #include <metal_stdlib>
            using namespace metal;
            vertex void broken_vertex() { this is not MSL }
        "#;

        let transport = open_transport();
        let error = GraphicsPipeline::compile(
            &transport,
            BROKEN_MSL,
            "broken_vertex",
            "broken_fragment",
            PixelFormat::Bgra8Unorm,
            None,
        )
        .err()
        .expect("invalid MSL must not produce a pipeline");
        match &error {
            MetalError::CompileFailed(message) => {
                assert!(!message.is_empty(), "Metal diagnostic should not be empty");
            }
            other => panic!("expected CompileFailed, got {other:?}"),
        }
        eprintln!("render invalid MSL rejected: {error}");
    }

    #[test]
    fn invalid_render_arguments_rejected_without_command_buffer() {
        let transport = open_transport();

        // Zero-size attachment is rejected before any texture exists.
        let zero_size = transport
            .create_render_target_2d(0, HEIGHT, PixelFormat::Bgra8Unorm)
            .err()
            .expect("zero-size attachment must be rejected");
        assert!(
            matches!(zero_size, MetalError::InvalidArg(_)),
            "unexpected zero-size error: {zero_size:?}"
        );

        // A depth target of a different size is legal input: D3D12 admits it and
        // the pass area is the viewport/scissor. Cycle 66 builds Metal's
        // equivalent minimum-extent descriptor instead of refusing the pair.
        let color = color_target(&transport);
        let small_depth = transport
            .create_render_target_2d(WIDTH / 2, HEIGHT / 2, PixelFormat::Depth32Float)
            .expect("depth target should be created");
        let pass = RenderPass::new(RenderAttachment::color(color))
            .expect("colour-only render pass should validate")
            .with_depth(RenderAttachment::depth(small_depth, 1.0))
            .expect("mismatched depth attachment is admitted at the minimum extent");
        reset_pass_extent_mismatch_count();
        build_render_pass_descriptor(&pass).expect("descriptor builds with the minimum extent");
        assert_eq!(
            pass_extent_mismatch_count(),
            1,
            "the admitted mismatched-extent pass is counted"
        );

        // Zero vertex count is rejected before the lazy command buffer exists.
        let color = color_target(&transport);
        let pass = RenderPass::new(RenderAttachment::color(color))
            .expect("colour-only render pass should validate");
        let pipeline = GraphicsPipeline::compile(
            &transport,
            FULLSCREEN_MSL,
            "vm_fullscreen_vertex",
            "vm_fullscreen_fragment",
            PixelFormat::Bgra8Unorm,
            None,
        )
        .expect("full-screen pipeline should compile");
        let mut encoder =
            RenderEncoder::new(&transport, &pass, &pipeline).expect("encoder should be created");
        assert!(
            encoder.cb.is_null(),
            "encoder must start without a command buffer"
        );
        let zero_draw = encoder
            .draw_primitives(PrimitiveType::Triangle, 0, 0)
            .expect_err("zero vertex count must be rejected");
        assert!(
            matches!(zero_draw, MetalError::InvalidArg(_)),
            "unexpected zero-vertex error: {zero_draw:?}"
        );
        assert!(
            encoder.cb.is_null(),
            "rejected draw must not create a command buffer"
        );
        encoder
            .finish()
            .expect("empty clear-only pass should complete");
    }

    #[test]
    fn depth_attachment_clear_and_draw_completes() {
        const GREEN_BGRA: [u8; 4] = [0, 255, 0, 255];

        let transport = open_transport();
        let color = color_target(&transport);
        let depth = transport
            .create_render_target_2d(WIDTH, HEIGHT, PixelFormat::Depth32Float)
            .expect("Depth32Float target should be created");
        assert_eq!(depth.pixel_format(), PixelFormat::Depth32Float);
        let pass = RenderPass::new(RenderAttachment::color(color))
            .expect("colour-only render pass should validate")
            .with_depth(RenderAttachment::depth(depth, 1.0).with_clear_depth(1.0))
            .expect("matching depth attachment should validate");

        let pipeline = GraphicsPipeline::compile(
            &transport,
            FULLSCREEN_MSL,
            "vm_fullscreen_vertex",
            "vm_fullscreen_fragment",
            PixelFormat::Bgra8Unorm,
            Some(PixelFormat::Depth32Float),
        )
        .expect("depth-enabled pipeline should compile");

        let positions: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        let mut encoder =
            RenderEncoder::new(&transport, &pass, &pipeline).expect("encoder should be created");
        encoder
            .set_vertex_bytes(as_bytes(&positions), 0)
            .expect("vertex root constants should bind");
        encoder
            .set_fragment_bytes(as_bytes(&green), 0)
            .expect("fragment root constants should bind");
        encoder
            .draw_primitives(PrimitiveType::Triangle, 0, 3)
            .expect("depth pass draw should encode");
        encoder
            .finish()
            .expect("pass with depth clear 1.0 should complete");

        let pixels = read_back(&transport, pass.color_target());
        assert!(
            pixels.iter().all(|pixel| *pixel == GREEN_BGRA),
            "depth-enabled pass should still write the expected colour"
        );
        assert_eq!(
            pass.depth_target().map(RenderTarget::pixel_format),
            Some(PixelFormat::Depth32Float)
        );

        let device = transport.device_info().expect("device_info should succeed");
        eprintln!(
            "render depth pass: device={}, depth_clear=1.0, pixels={PIXEL_COUNT}",
            device.name_str()
        );
    }
    // ---- plan_encoder_segments (pure CPU, no Metal objects) ----------------

    use crate::wire::{BarrierEntry, Dispatch1d, Dispatch3d, DispatchMesh, ResourceBarrier};
    use crate::wire_v3::{
        BeginRenderPass, ClearRenderTargetView, ColorAttachment, CommandV3, CopyBuffer,
        CopyTexture, DescriptorHeapsV3, DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3,
        DrawIndexedState, DrawState, IndexBufferBinding, IndexFormat, LoadOp, PipelineRef, Present,
        RootConstantsV3, ScissorRect as WireScissor, StoreOp, VertexBuffer, VertexBufferSet,
        Viewport as WireViewport,
    };

    fn segment_dispatch(pipeline_id: u64) -> CommandV3 {
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id,
            threads: 64,
            threads_per_group: 64,
            bindings: Vec::new(),
        })
    }

    fn segment_compute_pipeline(pipeline_id: u64) -> CommandV3 {
        CommandV3::SetComputePipeline(PipelineRef { pipeline_id })
    }

    fn segment_root_constants(slot: u16) -> CommandV3 {
        CommandV3::SetRootConstants(RootConstantsV3 {
            slot,
            bytes: vec![1, 2, 3, 4],
        })
    }

    fn segment_root_table(set: u16) -> CommandV3 {
        CommandV3::SetDescriptorTable(DescriptorTableV3 {
            set,
            base_register: 0,
            kind: DescriptorKind::Srv,
            bindings: vec![DescriptorTableEntryV3::Buffer(crate::wire::BufferBinding {
                allocation_id: 3,
                generation: 1,
                offset: 0,
                length: 16,
            })],
        })
    }

    /// Root arguments that a compute segment carries (compute-domain ones).
    fn compute_domain_roots(commands: &[CommandV3], indexes: &[usize]) -> Vec<usize> {
        indexes
            .iter()
            .copied()
            .filter(|&index| {
                matches!(
                    commands[index],
                    CommandV3::SetRootConstants(_)
                        | CommandV3::SetDescriptorTable(_)
                        | CommandV3::SetRootBufferView(_)
                )
            })
            .collect()
    }

    fn segment_begin() -> CommandV3 {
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
        })
    }

    fn segment_begin_with_colors(count: usize) -> CommandV3 {
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: (0..count)
                .map(|_| ColorAttachment {
                    view_format: 0,
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                    clear_color: [0.0; 4],
                })
                .collect(),
            depth_stencil: None,
        })
    }

    fn segment_pipeline() -> CommandV3 {
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id: 7 })
    }

    fn segment_mesh_pipeline(pipeline_id: u64) -> CommandV3 {
        CommandV3::SetMeshPipeline(PipelineRef { pipeline_id })
    }

    fn segment_mesh_dispatch(pipeline_id: u64) -> CommandV3 {
        CommandV3::DispatchMesh(DispatchMesh {
            pipeline_id,
            group_counts: [1, 1, 1],
            bindings: Vec::new(),
        })
    }

    fn segment_viewport() -> CommandV3 {
        CommandV3::SetViewport(WireViewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            near: 0.0,
            far: 1.0,
        })
    }

    fn segment_scissor() -> CommandV3 {
        CommandV3::SetScissor(WireScissor {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        })
    }

    fn segment_draw() -> CommandV3 {
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        })
    }

    fn segment_draw_indexed() -> CommandV3 {
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        })
    }

    fn segment_copy_buffer() -> CommandV3 {
        CommandV3::CopyBuffer(CopyBuffer {
            src_allocation_id: 1,
            src_generation: 1,
            src_offset: 0,
            dst_allocation_id: 2,
            dst_generation: 1,
            dst_offset: 0,
            length: 16,
        })
    }

    fn segment_copy_texture() -> CommandV3 {
        CommandV3::CopyTexture(CopyTexture {
            src_allocation_id: 1,
            src_generation: 1,
            src_mip: 0,
            src_slice: 0,
            dst_allocation_id: 2,
            dst_generation: 1,
            dst_mip: 0,
            dst_slice: 0,
            width: 64,
            height: 64,
            depth: 1,
        })
    }

    fn segment_barrier() -> CommandV3 {
        CommandV3::ResourceBarrier(ResourceBarrier {
            entries: vec![BarrierEntry {
                allocation_id: 1,
                generation: 1,
                offset: 0,
                length: 16,
                before_state: 0,
                after_state: 1,
            }],
        })
    }

    fn segment_present() -> CommandV3 {
        CommandV3::Present(Present {
            surface_id: 1,
            sync_interval: 1,
        })
    }

    fn segment_dispatch3d(pipeline_id: u64) -> CommandV3 {
        CommandV3::Dispatch3d(Dispatch3d {
            pipeline_id,
            group_counts: [1, 1, 1],
            threads_per_group: [64, 1, 1],
            bindings: Vec::new(),
        })
    }

    fn segment_descriptor_heaps() -> CommandV3 {
        CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
            cbv_srv_uav: None,
            sampler: None,
        })
    }

    fn segment_vertex_buffers() -> CommandV3 {
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: 3,
                generation: 1,
                offset: 0,
                stride: 16,
                length: 48,
            }],
        })
    }

    fn segment_index_buffer() -> CommandV3 {
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: 4,
            generation: 1,
            offset: 0,
            length: 12,
            format: IndexFormat::Uint32,
        })
    }

    fn segment_clear() -> CommandV3 {
        CommandV3::ClearRenderTargetView(ClearRenderTargetView {
            slot: 0,
            rect: None,
            color: [0.0, 0.0, 0.0, 1.0],
        })
    }

    fn segment_primitive_topology() -> CommandV3 {
        CommandV3::SetPrimitiveTopology(crate::wire_v3::PrimitiveTopology::TriangleList)
    }

    /// Commands that only the graphics state machine owns: they may never be
    /// encoded by a compute encoder and must never appear in a compute segment.
    fn is_graphics_only(command: &CommandV3) -> bool {
        matches!(
            command,
            CommandV3::SetGraphicsPipeline(_)
                | CommandV3::SetMeshPipeline(_)
                | CommandV3::SetPipeline(_)
                | CommandV3::SetViewport(_)
                | CommandV3::SetScissor(_)
                | CommandV3::SetPrimitiveTopology(_)
                | CommandV3::SetVertexBuffers(_)
                | CommandV3::SetIndexBuffer(_)
                | CommandV3::SetBlendState(_)
                | CommandV3::SetDepthStencilState(_)
                | CommandV3::SetRasterizerState(_)
                | CommandV3::SetStencilRef(_)
                | CommandV3::SetBlendFactor(_)
        )
    }

    fn assert_no_compute_segment_holds_graphics_state(plan: &[Segment], commands: &[CommandV3]) {
        for segment in plan {
            if let SegmentKind::Compute(indexes) = &segment.kind {
                for &index in indexes {
                    assert!(
                        !is_graphics_only(&commands[index]),
                        "compute segment {segment:?} holds graphics-only command {index}: {:?}",
                        commands[index]
                    );
                }
            }
        }
    }

    #[test]
    fn segment_plan_coalesces_consecutive_dispatches_into_one_compute_segment() {
        let plan = plan_encoder_segments(&[
            segment_dispatch(1),
            segment_dispatch(2),
            segment_dispatch(3),
        ])
        .expect("three dispatches should plan");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Compute(vec![0, 1, 2])
            }]
        );
    }

    #[test]
    fn segment_plan_keeps_consecutive_dispatches_with_barrier_in_one_segment() {
        let plan =
            plan_encoder_segments(&[segment_dispatch(1), segment_barrier(), segment_dispatch(2)])
                .expect("a barrier between dispatches should keep one compute segment");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Compute(vec![0, 1, 2])
            }]
        );
    }

    #[test]
    fn segment_plan_coalesces_copies_into_one_blit_segment() {
        let plan = plan_encoder_segments(&[segment_copy_buffer(), segment_copy_texture()])
            .expect("two copies should plan");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Blit(vec![0, 1])
            }]
        );
    }

    #[test]
    fn segment_plan_uses_one_render_segment_per_pass_and_covers_its_commands() {
        let plan = plan_encoder_segments(&[
            segment_pipeline(),
            segment_begin(),
            segment_viewport(),
            segment_scissor(),
            segment_draw(),
            segment_draw_indexed(),
            CommandV3::EndRenderPass,
            segment_begin(),
            segment_draw(),
            CommandV3::EndRenderPass,
        ])
        .expect("two passes with draws should plan");

        assert_eq!(plan.len(), 2, "one render segment per pass: {plan:?}");
        assert_eq!(
            plan[0],
            Segment {
                kind: SegmentKind::Render {
                    pass_index: 0,
                    carried: vec![0],
                    body: 1..6,
                }
            },
            "the first pass carries its pipeline state and owns both draws"
        );
        assert_eq!(
            plan[1],
            Segment {
                kind: SegmentKind::Render {
                    pass_index: 1,
                    carried: Vec::new(),
                    body: 7..9,
                }
            }
        );
    }

    #[test]
    fn segment_plan_splits_segments_on_encoder_class_changes() {
        let plan = plan_encoder_segments(&[
            segment_dispatch(1),
            segment_copy_buffer(),
            segment_pipeline(),
            segment_begin(),
            segment_draw(),
            CommandV3::EndRenderPass,
            segment_copy_texture(),
            segment_dispatch(2),
        ])
        .expect("mixed encoder classes should plan");

        assert_eq!(plan.len(), 5, "expected five segments: {plan:?}");
        assert_eq!(
            plan[0],
            Segment {
                kind: SegmentKind::Compute(vec![0])
            }
        );
        assert_eq!(
            plan[1],
            Segment {
                kind: SegmentKind::Blit(vec![1])
            }
        );
        assert!(matches!(
            plan[2].kind,
            SegmentKind::Render { pass_index: 0, .. }
        ));
        assert_eq!(
            plan[3],
            Segment {
                kind: SegmentKind::Blit(vec![6])
            }
        );
        assert_eq!(
            plan[4],
            Segment {
                kind: SegmentKind::Compute(vec![7])
            }
        );
    }

    #[test]
    fn segment_plan_rejects_empty_command_list_with_no_segments() {
        assert!(
            plan_encoder_segments(&[])
                .expect("empty stream is legal")
                .is_empty()
        );
    }

    #[test]
    fn segment_plan_rejects_dispatch_inside_an_open_pass() {
        let error = plan_encoder_segments(&[
            segment_begin(),
            segment_dispatch(1),
            CommandV3::EndRenderPass,
        ])
        .expect_err("compute inside a pass must be refused");
        assert!(
            matches!(error, MetalError::InvalidArg(message) if message.contains("open render pass")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_copy_inside_an_open_pass() {
        let error = plan_encoder_segments(&[
            segment_begin(),
            segment_copy_buffer(),
            CommandV3::EndRenderPass,
        ])
        .expect_err("copy inside a pass must be refused");
        assert!(matches!(error, MetalError::InvalidArg(_)), "{error:?}");
    }

    #[test]
    fn segment_plan_rejects_present_inside_an_open_pass() {
        let error = plan_encoder_segments(&[segment_begin(), segment_present()])
            .expect_err("present inside a pass must be refused");
        assert!(matches!(error, MetalError::InvalidArg(_)), "{error:?}");
    }

    #[test]
    fn segment_plan_rejects_end_without_begin() {
        let error = plan_encoder_segments(&[CommandV3::EndRenderPass])
            .expect_err("EndRenderPass without Begin must be refused");
        assert!(
            matches!(error, MetalError::InvalidArg(message) if message.contains("without an open render pass")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_draw_without_a_graphics_pipeline() {
        let error = plan_encoder_segments(&[segment_begin(), segment_draw()])
            .expect_err("draw without a pipeline must be refused");
        assert!(
            matches!(error, MetalError::InvalidArg(message) if message.contains("SetGraphicsPipeline")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_second_begin_before_end() {
        let error = plan_encoder_segments(&[segment_begin(), segment_begin()])
            .expect_err("a second Begin must be refused");
        assert!(
            matches!(error, MetalError::InvalidArg(message) if message.contains("already open")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_commands_after_present() {
        let error = plan_encoder_segments(&[segment_present(), segment_dispatch(1)])
            .expect_err("work after Present must be refused");
        assert!(
            matches!(error, MetalError::InvalidArg(message) if message.contains("after Present")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_accepts_present_as_the_last_command() {
        let plan = plan_encoder_segments(&[segment_dispatch(1), segment_present()])
            .expect("a terminal Present should plan");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Compute(vec![0])
            }]
        );
    }

    #[test]
    fn segment_plan_rejects_an_unclosed_pass() {
        let error = plan_encoder_segments(&[segment_begin(), segment_pipeline(), segment_draw()])
            .expect_err("an unclosed pass must be refused");
        assert!(
            matches!(error, MetalError::InvalidArg(message) if message.contains("never ended")),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_more_than_eight_color_attachments() {
        let error =
            plan_encoder_segments(&[segment_begin_with_colors(9), CommandV3::EndRenderPass])
                .expect_err("nine color attachments must be refused");
        assert!(matches!(error, MetalError::InvalidArg(_)), "{error:?}");
    }

    #[test]
    fn segment_plan_rejects_zero_color_attachments() {
        let error =
            plan_encoder_segments(&[segment_begin_with_colors(0), CommandV3::EndRenderPass])
                .expect_err("an empty MRT with no depth must be refused");
        assert!(matches!(error, MetalError::InvalidArg(_)), "{error:?}");
    }

    /// 0 colour attachments + 1 depth attachment is a depth-only pass and the
    /// encoder planner must accept it; only a pass with no attachment at all is
    /// refused.
    #[test]
    fn segment_plan_accepts_a_depth_only_pass() {
        let plan = plan_encoder_segments(&[
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: Vec::new(),
                depth_stencil: Some(crate::wire_v3::DepthStencilAttachment {
                    allocation_id: 1,
                    generation: 1,
                    mip_level: 0,
                    slice: 0,
                    depth_load: LoadOp::Clear,
                    depth_store: StoreOp::Store,
                    clear_depth: 1.0,
                    stencil_load: LoadOp::DontCare,
                    stencil_store: StoreOp::DontCare,
                    clear_stencil: 0,
                }),
            }),
            CommandV3::EndRenderPass,
        ])
        .expect("a depth-only pass must plan");
        assert_eq!(plan.len(), 1, "{plan:?}");
        assert!(
            matches!(plan[0].kind, SegmentKind::Render { .. }),
            "the planned segment is a render pass: {plan:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_mesh_dispatch_without_a_mesh_pipeline() {
        let error = plan_encoder_segments(&[
            segment_begin(),
            segment_mesh_dispatch(7),
            CommandV3::EndRenderPass,
        ])
        .expect_err("a mesh dispatch without SetMeshPipeline must be refused");
        assert!(
            matches!(
                error,
                MetalError::InvalidArg(message)
                    if message.contains("preceding SetMeshPipeline")
            ),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_mesh_dispatch_outside_a_render_pass() {
        let error = plan_encoder_segments(&[segment_mesh_pipeline(7), segment_mesh_dispatch(7)])
            .expect_err("a mesh dispatch outside a pass must be refused");
        assert!(
            matches!(
                error,
                MetalError::InvalidArg(message) if message.contains("open render pass")
            ),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_rejects_a_mesh_pipeline_named_by_a_draw() {
        let error = plan_encoder_segments(&[
            segment_begin(),
            segment_mesh_pipeline(7),
            segment_draw(),
            CommandV3::EndRenderPass,
        ])
        .expect_err("a graphics draw must not follow SetMeshPipeline");
        assert!(
            matches!(
                error,
                MetalError::InvalidArg(message)
                    if message.contains("requires a preceding SetGraphicsPipeline")
            ),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn segment_plan_accepts_a_mesh_dispatch_after_its_pipeline() {
        let plan = plan_encoder_segments(&[
            segment_begin(),
            segment_mesh_pipeline(7),
            segment_mesh_dispatch(7),
            CommandV3::EndRenderPass,
        ])
        .expect("a mesh pass should plan");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Render {
                    pass_index: 0,
                    carried: Vec::new(),
                    body: 0..3,
                }
            }]
        );
    }

    /// The Boot #41 shape: graphics setup, a list-wide heap set, a compute
    /// dispatch, a render pass that draws, and a second dispatch. The plan must
    /// be accepted and no compute segment may carry graphics-only state.
    #[test]
    fn mixed_compute_graphics_list_plans_without_graphics_state_in_a_compute_segment() {
        let commands = vec![
            segment_viewport(),
            segment_scissor(),
            segment_primitive_topology(),
            segment_vertex_buffers(),
            segment_index_buffer(),
            segment_descriptor_heaps(),
            segment_dispatch3d(5),
            segment_begin(),
            segment_pipeline(),
            segment_clear(),
            segment_draw_indexed(),
            CommandV3::EndRenderPass,
            segment_dispatch3d(5),
        ];
        let plan = plan_encoder_segments(&commands).expect("the mixed list must plan");
        assert_no_compute_segment_holds_graphics_state(&plan, &commands);
        assert_eq!(
            plan,
            vec![
                Segment {
                    kind: SegmentKind::Compute(vec![6])
                },
                Segment {
                    kind: SegmentKind::Render {
                        pass_index: 0,
                        carried: vec![0, 1, 2, 3, 4],
                        body: 7..11,
                    }
                },
                Segment {
                    kind: SegmentKind::Compute(vec![12])
                },
            ],
            "graphics state is carried to the pass; both dispatches keep their own segment"
        );
    }

    /// A viewport recorded between two dispatches belongs to the graphics state
    /// machine: it is carried to the next render segment instead of being
    /// swallowed by the second compute segment.
    #[test]
    fn a_viewport_between_dispatches_is_carried_to_the_next_render_segment() {
        let commands = vec![
            segment_dispatch3d(5),
            segment_viewport(),
            segment_dispatch3d(5),
            segment_begin(),
            segment_pipeline(),
            segment_draw(),
            CommandV3::EndRenderPass,
        ];
        let plan = plan_encoder_segments(&commands).expect("the mixed list must plan");
        assert_no_compute_segment_holds_graphics_state(&plan, &commands);
        assert_eq!(
            plan[0].kind,
            SegmentKind::Compute(vec![0, 2]),
            "the dispatches keep one encoder and never encode the viewport"
        );
        assert_eq!(
            plan[1].kind,
            SegmentKind::Render {
                pass_index: 0,
                carried: vec![1],
                body: 3..6,
            },
            "the pass replays the viewport before the draw"
        );
        assert_eq!(
            plan.len(),
            2,
            "one compute and one render segment: {plan:?}"
        );
    }

    /// Graphics state recorded before a compute dispatch is replayed by the
    /// render pass that follows, so the draw runs with it and the dispatch keeps
    /// its own segment.
    #[test]
    fn a_pass_replays_graphics_state_recorded_before_a_dispatch() {
        let commands = vec![
            segment_viewport(),
            segment_scissor(),
            segment_dispatch3d(5),
            segment_begin(),
            segment_pipeline(),
            segment_draw(),
            CommandV3::EndRenderPass,
        ];
        let plan = plan_encoder_segments(&commands).expect("the mixed list must plan");
        assert_no_compute_segment_holds_graphics_state(&plan, &commands);
        assert_eq!(plan[0].kind, SegmentKind::Compute(vec![2]));
        assert_eq!(
            plan[1].kind,
            SegmentKind::Render {
                pass_index: 0,
                carried: vec![0, 1],
                body: 3..6,
            },
            "the pass replays the viewport and scissor recorded before the dispatch"
        );
    }

    /// A graphics root constant recorded before a dispatch belongs to the
    /// graphics state machine: it is replayed by the render pass that follows
    /// and never enters the compute segment.
    #[test]
    fn graphics_root_constants_before_a_dispatch_stay_out_of_the_compute_segment() {
        let commands = vec![
            segment_pipeline(),
            segment_root_constants(0),
            segment_root_table(1),
            segment_dispatch(5),
            segment_begin(),
            segment_draw(),
            CommandV3::EndRenderPass,
        ];
        let plan = plan_encoder_segments(&commands).expect("the mixed list must plan");
        assert_eq!(
            plan[0].kind,
            SegmentKind::Compute(vec![3]),
            "the compute segment holds only the dispatch"
        );
        assert_eq!(
            compute_domain_roots(
                &commands,
                match &plan[0].kind {
                    SegmentKind::Compute(indexes) => indexes,
                    other => panic!("expected a compute segment: {other:?}"),
                }
            ),
            Vec::<usize>::new(),
            "no graphics root argument may reach the compute encoder"
        );
        assert_eq!(
            plan[1].kind,
            SegmentKind::Render {
                pass_index: 0,
                carried: vec![0, 1, 2],
                body: 4..6,
            },
            "the graphics root constant and table are carried to the pass"
        );
    }

    /// A compute root constant recorded before a render pass belongs to the
    /// compute state machine: it waits for the next compute segment and is
    /// never applied by the render encoder.
    #[test]
    fn compute_root_constants_before_a_pass_stay_out_of_the_render_segment() {
        let commands = vec![
            segment_compute_pipeline(5),
            segment_root_constants(0),
            segment_begin(),
            segment_pipeline(),
            segment_draw(),
            CommandV3::EndRenderPass,
            segment_dispatch(5),
        ];
        let plan = plan_encoder_segments(&commands).expect("the mixed list must plan");
        assert_eq!(
            plan[0].kind,
            SegmentKind::Render {
                pass_index: 0,
                carried: Vec::new(),
                body: 2..5,
            },
            "the pass carries no compute root argument"
        );
        assert_eq!(
            plan[1].kind,
            SegmentKind::Compute(vec![0, 1, 6]),
            "the compute pipeline and constant wait for the dispatch"
        );
    }

    /// A root argument recorded before any pipeline selection is unattributed:
    /// it joins the next segment of whichever domain opens first, which is the
    /// historical behaviour for an old producer.
    #[test]
    fn an_unattributed_root_argument_joins_the_next_segment() {
        let compute = vec![segment_root_constants(0), segment_dispatch(5)];
        let plan = plan_encoder_segments(&compute).expect("a dispatch defines the domain");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Compute(vec![0, 1]),
            }]
        );

        let render = vec![
            segment_root_constants(0),
            segment_begin(),
            segment_pipeline(),
            segment_draw(),
            CommandV3::EndRenderPass,
        ];
        let plan = plan_encoder_segments(&render).expect("a pass defines the domain");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Render {
                    pass_index: 0,
                    carried: vec![0],
                    body: 1..4,
                }
            }]
        );
    }

    /// `SetPipeline` serves both state machines on the wire. Root arguments
    /// recorded after it join the next work's segment, so a legacy compute
    /// selection keeps its roots in the compute encoder.
    #[test]
    fn a_setpipeline_root_argument_joins_the_next_works_domain() {
        let compute = vec![
            CommandV3::SetPipeline(crate::wire::SetPipeline { pipeline_id: 5 }),
            segment_root_constants(0),
            segment_dispatch(5),
        ];
        let plan = plan_encoder_segments(&compute).expect("the dispatch defines the domain");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Compute(vec![1, 2]),
            }],
            "the root constant follows the dispatch, not the pipeline selection"
        );

        let render = vec![
            CommandV3::SetPipeline(crate::wire::SetPipeline { pipeline_id: 5 }),
            segment_root_constants(0),
            segment_begin(),
            segment_draw(),
            CommandV3::EndRenderPass,
        ];
        let plan = plan_encoder_segments(&render).expect("the pass defines the domain");
        assert_eq!(
            plan,
            vec![Segment {
                kind: SegmentKind::Render {
                    pass_index: 0,
                    carried: vec![0, 1],
                    body: 2..4,
                }
            }]
        );
    }

    /// A domain-attributed root argument that no encoder of its domain ever
    /// applies is named instead of silently dropped.
    #[test]
    fn a_trailing_domain_root_argument_is_named_not_dropped() {
        let graphics = plan_encoder_segments(&[segment_pipeline(), segment_root_constants(0)])
            .expect_err("a graphics root constant with no render pass must be named");
        assert!(
            matches!(graphics, MetalError::InvalidArg(message) if message.contains("not followed")),
            "unexpected error: {graphics:?}"
        );
        let compute =
            plan_encoder_segments(&[segment_compute_pipeline(5), segment_root_constants(0)])
                .expect_err("a compute root constant with no dispatch must be named");
        assert!(
            matches!(compute, MetalError::InvalidArg(message) if message.contains("not followed")),
            "unexpected error: {compute:?}"
        );
    }

    /// Decodes one vertexless rect-list chunk as its integer id sequence.
    fn vertexless_ids(chunk: &RectListVertexlessChunk) -> Vec<u32> {
        match chunk.index_type {
            IndexType::Uint16 => chunk
                .bytes
                .chunks_exact(2)
                .map(|pair| u32::from(u16::from_le_bytes([pair[0], pair[1]])))
                .collect(),
            IndexType::Uint32 => chunk
                .bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect(),
        }
    }

    #[test]
    fn vertexless_rect_list_three_vertices_synthesise_the_fourth_id() {
        let chunks =
            plan_rect_list_vertexless(0, 3).expect("one vertexless rectangle is legal");
        assert_eq!(chunks.len(), 1, "one rectangle is one encoded chunk");
        let chunk = &chunks[0];
        assert_eq!(chunk.index_type, IndexType::Uint16);
        assert_eq!(chunk.index_count, 6);
        assert_eq!(chunk.rects, 1);
        assert_eq!(chunk.bytes.len(), 12);
        assert_eq!(
            vertexless_ids(chunk),
            vec![0, 1, 2, 1, 3, 2],
            "the synthesized fourth id fills the missing corner"
        );
    }

    #[test]
    fn vertexless_rect_list_three_rectangles_keep_the_global_id_space() {
        let chunks =
            plan_rect_list_vertexless(0, 9).expect("three vertexless rectangles are legal");
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            vertexless_ids(&chunks[0]),
            vec![
                0, 1, 2, 1, 3, 2, // rectangle 0
                4, 5, 6, 5, 7, 6, // rectangle 1
                8, 9, 10, 9, 11, 10, // rectangle 2
            ]
        );
    }

    #[test]
    fn vertexless_rect_list_start_vertex_offsets_every_id() {
        let chunks = plan_rect_list_vertexless(9, 6).expect("a rect-aligned start is legal");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].first_rect, 0);
        assert_eq!(
            vertexless_ids(&chunks[0]),
            vec![
                9, 10, 11, 10, 12, 11, // first rectangle runs start_vertex/3 = 3
                13, 14, 15, 14, 16, 15, // second rectangle
            ]
        );
    }

    #[test]
    fn vertexless_rect_list_switches_to_u32_when_an_id_exceeds_u16() {
        // 16,384 rectangles end at id 65,535: the u16 ceiling still fits.
        let fits = plan_rect_list_vertexless(0, 3 * MAX_RECT_LIST_RECTS)
            .expect("a u16-sized list is legal");
        assert_eq!(fits.len(), 1);
        assert_eq!(fits[0].index_type, IndexType::Uint16);
        assert_eq!(fits[0].index_count, MAX_RECT_LIST_RECTS * 6);

        // A start vertex that pushes the first id past u16 must widen.
        let widened =
            plan_rect_list_vertexless(65_535, 3).expect("a u32-sized list is legal");
        assert_eq!(widened[0].index_type, IndexType::Uint32);
        assert_eq!(
            vertexless_ids(&widened[0]),
            vec![65_535, 65_536, 65_537, 65_536, 65_538, 65_537]
        );
    }

    #[test]
    fn vertexless_rect_list_splits_a_list_past_the_scratch_bounds() {
        let rects = MAX_RECT_LIST_RECTS + 1;
        let chunks = plan_rect_list_vertexless(0, 3 * rects).expect("a large list splits");
        assert_eq!(chunks.len(), 2, "one chunk per MAX_RECT_LIST_RECTS");
        assert_eq!(chunks[0].rects, MAX_RECT_LIST_RECTS);
        assert_eq!(chunks[1].rects, 1);
        assert_eq!(chunks[1].first_rect, MAX_RECT_LIST_RECTS);
        assert_eq!(chunks[0].index_type, IndexType::Uint32);
        let mut total = 0usize;
        for chunk in &chunks {
            assert!(
                chunk.bytes.len() <= MAX_RECT_LIST_SCRATCH_BYTES,
                "chunk bytes {} exceed the scratch bound",
                chunk.bytes.len()
            );
            assert_eq!(chunk.bytes.len(), chunk.index_count * chunk.index_type.stride());
            total += chunk.rects;
        }
        // The second chunk's first rectangle keeps the global id space.
        assert_eq!(
            vertexless_ids(&chunks[1]),
            vec![
                65_536, 65_537, 65_538, 65_537, 65_539, 65_538,
            ]
        );
        assert_eq!(total, rects);
    }

    #[test]
    fn vertexless_rect_list_names_a_misaligned_start_and_count() {
        assert_eq!(
            plan_rect_list_vertexless(1, 3),
            Err(RectListRefusal::StartVertexNotRectAligned)
        );
        assert_eq!(
            RectListRefusal::StartVertexNotRectAligned.index(),
            6,
            "the new refusal is appended after the existing six"
        );
        assert_eq!(
            RectListRefusal::StartVertexNotRectAligned.name(),
            "start_vertex_not_rect_aligned"
        );
        assert_eq!(
            plan_rect_list_vertexless(0, 4),
            Err(RectListRefusal::VertexCountNotRectMultiple)
        );
        assert_eq!(
            plan_rect_list_vertexless(0, 0),
            Err(RectListRefusal::VertexCountNotRectMultiple)
        );
    }

    /// The rect-list expansion reads the declared position width, not eight
    /// bytes as `float2`. The live text family declares a two-component
    /// position at byte 8 in a 16-byte record; a `short_norm2` pair there is
    /// two 16-bit components, and reading it as `float2` folds the second
    /// pair of components into the first `f32`, which is what sent the
    /// synthesized fourth corner off-viewport.
    #[test]
    fn rect_list_reads_the_declared_position_format() {
        let snorm2 = VertexFormat::with_components(VertexFormat::SNORM16, 2).expect("snorm2");
        assert_eq!(rect_list_position_bytes(Some(snorm2)), 4);
        assert_eq!(rect_list_position_bytes(None), 8);

        // Vertex bytes: colour at 0, position `short_norm2` at 8, stride 16.
        let mut vertex = [0u8; 16];
        vertex[8..10].copy_from_slice(&(-32767i16).to_le_bytes());
        vertex[10..12].copy_from_slice(&(16384i16).to_le_bytes());
        let read = read_rect_list_position(&vertex, 8, Some(snorm2)).expect("snorm2 reads");
        assert!((read[0] + 1.0).abs() < 1e-6, "x reads -1, got {}", read[0]);
        assert!((read[1] - 0.5).abs() < 1e-4, "y reads 0.5, got {}", read[1]);

        // Writing the synthesized corner back round-trips the same widths.
        assert!(write_rect_list_position(&mut vertex, 8, Some(snorm2), [-0.25, 0.75]));
        let read = read_rect_list_position(&vertex, 8, Some(snorm2)).expect("snorm2 re-reads");
        assert!((read[0] + 0.25).abs() < 1e-4, "x round-trips, got {}", read[0]);
        assert!((read[1] - 0.75).abs() < 1e-4, "y round-trips, got {}", read[1]);

        // The legacy no-layout path is unchanged: two little-endian f32.
        let mut legacy = [0u8; 16];
        legacy[8..12].copy_from_slice(&0.25f32.to_le_bytes());
        legacy[12..16].copy_from_slice(&(-0.5f32).to_le_bytes());
        assert_eq!(
            read_rect_list_position(&legacy, 8, None),
            Some([0.25, -0.5])
        );
    }

    /// A compute-segment refusal must name the exact offending opcode instead
    /// of the old opaque "not valid in a compute segment" text.
    #[test]
    fn compute_segment_refusal_names_the_offending_opcode() {
        let cases = [
            (segment_viewport(), "SetViewport"),
            (segment_draw(), "Draw"),
            (segment_draw_indexed(), "DrawIndexed"),
            (CommandV3::EndRenderPass, "EndRenderPass"),
            (segment_copy_buffer(), "CopyBuffer"),
        ];
        for (command, name) in cases {
            let reason = compute_segment_rejection(&command);
            assert!(
                reason.contains(name),
                "refusal {reason:?} does not name {name}"
            );
            assert!(reason.contains("compute segment"));
        }
    }
}
