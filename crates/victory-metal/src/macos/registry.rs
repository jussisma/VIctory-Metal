//! Host texture and pipeline registry (ADR-013).
//!
//! This module owns host-side registration of Metal textures
//! (2D/2DArray/Cube/CubeArray/3D, mipmaps, BC1-BC7, depth/stencil,
//! R11G11B10F, R10G10B10A2 and RTV/DSV/SRV/UAV views) and content-hashed
//! graphics/mesh/compute pipeline states created from converted metallibs. It
//! never owns a transport or a session, so a future `submit_v3` can hold one of
//! each registry and resolve wire handles through [`TextureRegistry::get`] and
//! [`PipelineRegistry::get`] without a second ownership model.
//!
//! # Textures
//!
//! [`TextureRegistry::register`] validates the complete descriptor, builds an
//! `MTLTextureDescriptor` with `MTLStorageModePrivate`, calls
//! `newTextureWithDescriptor:` and then re-reads the object's attributes from
//! Metal so a silent driver substitution cannot be reported as success. Every
//! descriptor is rejected explicitly: zero extents, impossible dimension/array
//! combinations, unsupported sample counts, block-compressed textures that are
//! not 4x4 aligned, depth formats used as colour attachments and vice versa.
//! Views are created with
//! `newTextureViewWithPixelFormat:textureType:levels:slices:`; the view kind
//! must match the usage the texture was registered with, and every mip/slice
//! range is checked against the source descriptor before Metal sees it.
//!
//! # Pipelines
//!
//! [`PipelineKey::from_parts`] is a BLAKE3 digest over a length-prefixed
//! canonical encoding of the metallib, entry point, stage and caller state. The
//! key keeps the canonical bytes, so duplicate detection compares bytes rather
//! than trusting a 256-bit digest. [`PipelineKey::from_stages`] is the
//! one-library-per-stage form: it hashes every stage's metallib and entry, so a
//! graphics pipeline whose pixel library changed is a different key even when
//! the vertex library is identical. [`PipelineRegistry`] creates at most one
//! Metal pipeline object per key; repeated registration returns the existing
//! handle and counts the reuse.
//!
//! The byte blob passed as `state` is the seam for the D3D12 state translation.
//! It is parsed with [`PipelineState::decode`] for graphics and mesh pipelines
//! (attachment formats, fragment/object entry points, mesh threadgroup budgets
//! and — from `VPS2` on — blend, depth/stencil and rasterizer state) and is
//! opaque for compute. A `VPS1` blob keeps the pre-`VPS2` meaning: every
//! render-state field is its default. A metallib that does not load, an entry
//! point that does not exist, or an entry point whose
//! `MTLFunction.functionType` does not match the requested stage is always an
//! explicit error: the registry never substitutes a different entry point.
//!
//! # Pipeline state versus encoder state
//!
//! Metal bakes per-attachment blending (enable, factors, operations, write
//! mask) and alpha-to-coverage into `MTLRenderPipelineState`, so those
//! [`PipelineState`] fields are applied to the descriptor this module builds.
//! Cull mode, fill mode, front-face winding and depth bias are
//! `MTLRenderCommandEncoder` state and stay on the Cycle 06 encoder path
//! (`macos::state::apply_rasterizer`). Depth/stencil comparison state is a
//! separate cached `MTLDepthStencilState` bound per draw; the encoded values
//! participate in the content key so two pipelines that differ only in depth
//! test or stencil operations are distinct, while `macos::device` keeps binding
//! its existing content-hashed depth state.
//! [`PipelineRegistry::register_graphics_stages`] and
//! [`PipelineRegistry::register_mesh_stages`] take one [`StageLibrary`] per
//! stage, so a persistent compiler that emits one metallib per stage registers
//! without a combined library.

mod binary_archive;
pub use binary_archive::{
    CompileGateReport, CompilePriority, CompileSession, compile_gate_report, compile_gate_stats,
    compile_session, compile_test_hook_stats, gate_timeout_ms,
};

/// Enables the persistent PSO archive for the native host daemon.
pub fn initialize_binary_archive(transport: &DirectMetalTransport) {
    binary_archive::initialize(transport.device_raw());
}

/// Persists outstanding archive entries after the daemon joins its peers.
pub fn flush_binary_archive() {
    binary_archive::flush();
    // Cycle 48: one summary line for the whole host registration path.
    eprintln!("victory-metal-host: {}", crate::pipeline_timing::report());
    // Cycle 58: raw versus Metal-visible registration content, with the
    // archive's own hit/miss accounting on the same line.
    eprintln!(
        "victory-metal-host: {} {}",
        crate::pipeline_census::report(),
        binary_archive::census_summary(),
    );
    // Cycle 58: the slowest host pipeline request, with its queue position and
    // the bucket it actually waited in.
    if let Some(line) = crate::pipeline_timing::slowest_report() {
        eprintln!("victory-metal-host: {line}");
    }
}

/// Archive state as it would appear in the shutdown census.
///
/// Exposed so a test can assert the default boot did not silently start
/// recording; it never mutates the archive.
pub fn binary_archive_census() -> String {
    binary_archive::census_summary()
}

use std::sync::{Arc, Mutex, OnceLock};
use std::collections::{BTreeMap, HashMap};
use std::mem;

use crate::abi::VmBufferId;
use crate::macos::device::DirectMetalTransport;
use crate::macos::objc::{self, AutoreleasePool, MTLSize, ObjcObject};
use crate::macos::vertex_layout::{
    MTL_BUFFER_LAYOUT_STRIDE_DYNAMIC, VertexLayout, VertexLayoutError, VertexStepFunction,
};
use crate::macos::views::FormatSupport;
use crate::transport::MetalError;
use crate::wire_v3::{
    BlendAttachment, BlendFactor, BlendOperation, BlendState, CompareFunction, CullMode,
    DepthStencilState, FillMode, FrontFaceWinding, RasterizerState, StencilFaceState,
    StencilOperation,
};

// The canonical `MTLTextureType` values, exactly as Metal.framework declares
// them (ADR-042). They are NOT sequential from 2: `Cube` is 5, `CubeArray` 6,
// `3D` 7 and `2DMultisampleArray` 8. Before ADR-042 this table shifted every
// cube/3D constant up by one, so a 3D texture was created as a multisample
// array and the 33x33x33 FP16 volume asserted on the host.
/// `MTLTextureType1D`.
const MTL_TEXTURE_TYPE_1D: usize = 0;
/// `MTLTextureType1DArray`.
const MTL_TEXTURE_TYPE_1D_ARRAY: usize = 1;
/// `MTLTextureType2D`.
const MTL_TEXTURE_TYPE_2D: usize = 2;
/// `MTLTextureType2DArray`.
const MTL_TEXTURE_TYPE_2D_ARRAY: usize = 3;
/// `MTLTextureType2DMultisample`.
const MTL_TEXTURE_TYPE_2D_MULTISAMPLE: usize = 4;
/// `MTLTextureTypeCube`.
const MTL_TEXTURE_TYPE_CUBE: usize = 5;
/// `MTLTextureTypeCubeArray`.
const MTL_TEXTURE_TYPE_CUBE_ARRAY: usize = 6;
/// `MTLTextureType3D`.
const MTL_TEXTURE_TYPE_3D: usize = 7;
/// `MTLTextureType2DMultisampleArray`.
const MTL_TEXTURE_TYPE_2D_MULTISAMPLE_ARRAY: usize = 8;

/// `MTLStorageModePrivate`.
const MTL_STORAGE_MODE_PRIVATE: usize = 2;
/// `MTLTextureUsageShaderRead`.
const MTL_TEXTURE_USAGE_SHADER_READ: usize = 1;
/// `MTLTextureUsageShaderWrite`.
const MTL_TEXTURE_USAGE_SHADER_WRITE: usize = 2;
/// `MTLTextureUsageRenderTarget` (colour and depth/stencil attachments).
const MTL_TEXTURE_USAGE_RENDER_TARGET: usize = 4;
/// `MTLTextureUsagePixelFormatView`.
const MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW: usize = 16;

/// `MTLLoadActionClear`.
const MTL_LOAD_ACTION_CLEAR: usize = 2;
/// `MTLStoreActionStore`.
const MTL_STORE_ACTION_STORE: usize = 1;

/// `MTLCommandBufferStatusCompleted`.
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;

/// `MTLFunctionTypeVertex`.
const MTL_FUNCTION_TYPE_VERTEX: usize = 1;
/// `MTLFunctionTypeFragment`.
const MTL_FUNCTION_TYPE_FRAGMENT: usize = 2;
/// `MTLFunctionTypeKernel`.
const MTL_FUNCTION_TYPE_KERNEL: usize = 3;
/// `MTLFunctionTypeMesh`.
const MTL_FUNCTION_TYPE_MESH: usize = 7;
/// `MTLFunctionTypeObject`.
const MTL_FUNCTION_TYPE_OBJECT: usize = 8;

/// `MTLVertexStepFunctionPerVertex`.
const MTL_VERTEX_STEP_FUNCTION_PER_VERTEX: usize = 1;
/// `MTLVertexStepFunctionPerInstance`.
const MTL_VERTEX_STEP_FUNCTION_PER_INSTANCE: usize = 2;

/// Apple `NSRange` (`NSUInteger location, length`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NSRange {
    location: usize,
    length: usize,
}

/// Apple `MTLOrigin` (`NSUInteger x, y, z`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MTLOrigin {
    x: usize,
    y: usize,
    z: usize,
}

/// Apple `MTLClearColor` (four `double` components).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MTLClearColor {
    red: f64,
    green: f64,
    blue: f64,
    alpha: f64,
}

/// Errors produced by the host registries.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    /// The texture descriptor is internally inconsistent or unsupported.
    #[error("invalid texture descriptor: {0}")]
    InvalidDesc(&'static str),
    /// The requested view/subresource range is invalid for the texture.
    #[error("invalid subresource: {0}")]
    InvalidSubresource(&'static str),
    /// The operation is not supported by Metal or by this host.
    #[error("unsupported operation: {0}")]
    Unsupported(&'static str),
    /// A texture id was registered twice.
    #[error("texture id {0} is already registered")]
    DuplicateTexture(u64),
    /// A texture id is not registered.
    #[error("texture id {0} is not registered")]
    UnknownTexture(u64),
    /// A pipeline id is not registered.
    #[error("pipeline id {0} is not registered")]
    UnknownPipeline(u64),
    /// The pipeline key does not describe the supplied bytes and stage.
    #[error("pipeline key does not match its parts")]
    KeyMismatch,
    /// The metallib could not be loaded by Metal.
    #[error("metallib is not parsable: {0}")]
    InvalidMetallib(String),
    /// The named entry point is missing or has the wrong `MTLFunctionType`.
    #[error("entry point `{0}` was not found or has the wrong stage")]
    EntryPointNotFound(String),
    /// A stage's entry point is missing from that stage's own library.
    ///
    /// The stage is named so a per-stage registration failure is diagnosable:
    /// the vertex library may resolve while the pixel library does not.
    #[error(
        "the {stage} stage entry point `{entry}` was not found or has the wrong type in its library"
    )]
    MissingStageFunction {
        /// Stage whose function could not be resolved.
        stage: &'static str,
        /// Entry point the stage asked for.
        entry: String,
    },
    /// The opaque pipeline state blob is malformed.
    #[error("pipeline state blob is invalid: {0}")]
    InvalidState(&'static str),
    /// A vertex-layout chunk in the state blob is malformed.
    #[error("vertex layout is invalid: {0}")]
    InvalidVertexLayout(String),
    /// A vertex-layout chunk names a format this host cannot express in Metal.
    #[error("vertex attribute format code {0} is not supported")]
    UnsupportedVertexFormat(u8),
    /// A mesh draw asks for more threads than the shader declared.
    ///
    /// The mesh (or object) function's own
    /// `[[max_total_threads_per_threadgroup(N)]]` is the pipeline's bound;
    /// `draw` is the product of the state's per-stage threadgroup dimensions,
    /// which `DispatchMesh` uses. They are independent, and a draw above the
    /// declaration is refused by name rather than handed to Metal as a
    /// descriptor maximum.
    #[error(
        "mesh draw threadgroup size {draw} exceeds the shader's declared max total threads per \
         {stage} threadgroup ({declared})"
    )]
    ThreadgroupOverflow {
        /// Stage that declared the maximum (`"mesh"` or `"object"`).
        stage: &'static str,
        /// Product of the draw's threadgroup dimensions.
        draw: usize,
        /// Shader-declared maximum total threads per threadgroup.
        declared: usize,
    },
    /// A Metal object could not be created.
    #[error(transparent)]
    Metal(#[from] MetalError),
    /// The one-at-a-time Metal compiler slot was not admitted in time.
    ///
    /// This is a named refusal for one pipeline, not a host failure: the guest
    /// sees "the {stage} pipeline was not admitted" with the wait, and the
    /// process keeps serving. The bounded wait exists so a wedged compiler
    /// cannot hold a guest socket forever.
    #[error(
        "the {stage} pipeline was not admitted: the Metal compiler slot was busy for the whole \
         {waited_ms} ms bounded wait"
    )]
    CompileGateTimeout {
        /// Pipeline family whose registration was refused.
        stage: &'static str,
        /// The admission wait that expired.
        waited_ms: u64,
    },
}

/// Texture dimensionality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    /// `MTLTextureType1D`.
    D1,
    /// `MTLTextureType2D`.
    D2,
    /// `MTLTextureType2DArray`.
    D2Array,
    /// `MTLTextureTypeCube` (six 2D faces).
    Cube,
    /// `MTLTextureTypeCubeArray` (a multiple of six 2D faces).
    CubeArray,
    /// `MTLTextureType3D`.
    D3,
}

/// The canonical `MTLTextureType` for a dimension, sample count and layer
/// count (ADR-042).
///
/// This is the one table both a resource descriptor and a typed view plan go
/// through, so neither can drift from Metal's enum again. `array_layers` is
/// the descriptor's array length for a resource and the view's slice count for
/// a view; a single layer of an arrayable dimension is a plain 2D (or 2D
/// multisample) texture, exactly as `newTextureViewWithPixelFormat:` expects.
/// `D1` with more than one layer is the 1D array Metal also declares.
pub(crate) const fn canonical_texture_type(
    dimension: TextureDimension,
    sample_count: u32,
    array_layers: u32,
) -> usize {
    use TextureDimension::{Cube, CubeArray, D1, D2, D2Array, D3};
    match dimension {
        D1 if array_layers > 1 => MTL_TEXTURE_TYPE_1D_ARRAY,
        D1 => MTL_TEXTURE_TYPE_1D,
        D2 if sample_count > 1 => MTL_TEXTURE_TYPE_2D_MULTISAMPLE,
        D2 => MTL_TEXTURE_TYPE_2D,
        D2Array if sample_count > 1 && array_layers > 1 => MTL_TEXTURE_TYPE_2D_MULTISAMPLE_ARRAY,
        D2Array if sample_count > 1 => MTL_TEXTURE_TYPE_2D_MULTISAMPLE,
        D2Array if array_layers > 1 => MTL_TEXTURE_TYPE_2D_ARRAY,
        D2Array => MTL_TEXTURE_TYPE_2D,
        // A cube array with exactly one cube (six layers) is the `Cube` type;
        // only more than one cube selects `CubeArray`. `validate` refuses
        // non-multiple-of-six layer counts before Metal sees them.
        Cube | CubeArray if array_layers == 6 => MTL_TEXTURE_TYPE_CUBE,
        // A single face of a cube texture is a plain 2D view.
        Cube if array_layers == 1 => MTL_TEXTURE_TYPE_2D,
        Cube | CubeArray if array_layers % 6 == 0 && array_layers > 6 => {
            MTL_TEXTURE_TYPE_CUBE_ARRAY
        }
        Cube | CubeArray => MTL_TEXTURE_TYPE_CUBE,
        D3 => MTL_TEXTURE_TYPE_3D,
    }
}

/// Host texture formats mirrored from D3D12/DXGI.
///
/// `TextureFormat` is a handle into [`FORMAT_TABLE`], the one canonical
/// `DXGI_FORMAT` -> `MTLPixelFormat` table shared by the Metal registry, the
/// native views layer and the guest-side pipeline/registration code
/// (ADR-033). The numeric `DXGI_FORMAT_*` values are the ones in the Windows
/// SDK, cross-checked against `windows` crate 0.62 (`Win32::Graphics::Dxgi::
/// Common`): 62 is `R8_UINT`, 63 `R8_SNORM`, 64 `R8_SINT`, 65 `A8_UNORM`,
/// 57 `R16_UINT`, 87 `B8G8R8A8_UNORM` and 88 `B8G8R8X8_UNORM`.
///
/// The associated constants preserve every name the existing registry code
/// and its callers used. The private index keeps the table authoritative:
/// [`TextureFormat::mtl_pixel_format`], [`TextureFormat::code`] and the family
/// questions all read the same entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureFormat(u16);

/// A DXGI value this build cannot represent on Metal.
///
/// The value is kept so callers can name it; [`Self::name`] returns the
/// canonical `DXGI_FORMAT_*` name instead of a guessed substitute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnsupportedDxgiFormat(pub u32);

impl UnsupportedDxgiFormat {
    /// Canonical name of the refused format.
    pub const fn name(self) -> &'static str {
        match self.0 {
            0 => "DXGI_FORMAT_UNKNOWN",
            5 => "DXGI_FORMAT_R32G32B32_TYPELESS",
            6 => "DXGI_FORMAT_R32G32B32_FLOAT",
            7 => "DXGI_FORMAT_R32G32B32_UINT",
            8 => "DXGI_FORMAT_R32G32B32_SINT",
            68 => "DXGI_FORMAT_R8G8_B8G8_UNORM",
            69 => "DXGI_FORMAT_G8R8_G8B8_UNORM",
            89 => "DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM",
            103..=132 => "a video/planar DXGI format",
            _ => "an unmapped DXGI format",
        }
    }
}

impl std::fmt::Display for UnsupportedDxgiFormat {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "{} ({}) has no Metal pixel format",
            self.name(),
            self.0
        )
    }
}

/// What a pixel format is used for as an attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormatKind {
    /// Colour (including packed and block-compressed formats).
    Colour,
    /// Depth only (`D32_FLOAT`, `D16_UNORM`).
    Depth,
    /// Combined depth and stencil (`D24_UNORM_S8_UINT`,
    /// `D32_FLOAT_S8X24_UINT`).
    DepthStencil,
    /// Stencil-only read view (`X32_STENCIL8`, `X24_STENCIL8`).
    Stencil,
}

impl FormatKind {
    /// Whether the kind carries guest depth state.
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::Depth | Self::DepthStencil)
    }
}

/// View-compatibility family for typeless reinterpretation.
///
/// D3D12 groups formats by element size and category: a typeless resource may
/// be viewed with any format in its family, never across families. The sizes
/// are the whole element sizes Metal's `newTextureViewWithPixelFormat:` also
/// accepts, so `R8G8B8A8_TYPELESS` can be viewed as `R32_UINT` (both 32 bits)
/// but not as `R16G16B16A16_FLOAT` (64 bits) or `D32_FLOAT` (depth).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewClass {
    /// A 128-bit colour element (16 bytes).
    Bits128,
    /// A 64-bit colour element (8 bytes).
    Bits64,
    /// A 32-bit colour element (4 bytes).
    Bits32,
    /// A 16-bit colour element (2 bytes).
    Bits16,
    /// An 8-bit colour element (1 byte).
    Bits8,
    /// An 8-byte 4x4 block (`BC1`, `BC4`).
    Block64,
    /// A 16-byte 4x4 block (`BC2`, `BC3`, `BC5`, `BC6H`, `BC7`).
    Block128,
    /// A depth-only plane.
    Depth,
    /// A combined depth/stencil plane.
    DepthStencil,
    /// A stencil-only plane.
    Stencil,
}

/// One row of the canonical format table.
///
/// Every field answers one question the renderer asks of a guest format: the
/// DXGI value, the Metal pixel format, the stable PSO code, the stable kind 8
/// wire code, the depth/stencil kind, the view-compatibility family, the
/// element size, the block size, the sRGB bit, the concrete base of a typeless
/// format, and whether a pixel-format view may reinterpret it.
#[derive(Debug, Clone, Copy)]
pub struct FormatEntry {
    /// Handle this row describes.
    pub format: TextureFormat,
    /// Canonical `DXGI_FORMAT_*` name.
    pub name: &'static str,
    /// Canonical DXGI value; `None` for the Metal-only sRGB mirrors.
    pub dxgi: Option<u32>,
    /// `MTLPixelFormat` value for this row's nominal format.
    pub mtl: usize,
    /// Stable one-byte `VPS1`/`VPS2` format code.
    pub code: u8,
    /// Stable one-byte kind 8 host-registration code.
    pub wire: u8,
    /// View-compatibility family.
    pub view_class: ViewClass,
    /// Depth/stencil kind.
    pub kind: FormatKind,
    /// Uncompressed bytes per pixel (`0` for depth and block formats).
    pub bytes_per_pixel: u8,
    /// Bytes in one 4x4 block (`0` for uncompressed and depth formats).
    pub block_bytes: u8,
    /// Whether this is the sRGB variant of its family.
    pub srgb: bool,
    /// For a `*_TYPELESS` resource format: the concrete format to create with.
    pub typeless_base: Option<TextureFormat>,
    /// Whether a pixel-format view may reinterpret a resource of this family.
    pub view_compatible: bool,
}

macro_rules! format_table {
    ($count:literal; $(
        $idx:literal => $variant:ident ($name:literal): dxgi $dxgi:expr, mtl $mtl:literal,
        code $code:literal, wire $wire:literal, class $class:ident, kind $kind:ident,
        bpp $bpp:literal, block $block:literal, srgb $srgb:literal,
        typeless $typeless:expr, view $view:literal;
    )*) => {
        #[allow(non_upper_case_globals)]
        impl TextureFormat {
            $(pub const $variant: Self = Self($idx);)*

            /// `MTLPixelFormatBC4_RUnorm` (the pre-ADR-033 registry name).
            pub const Bc4Rgba: Self = Self::Bc4RUnorm;
            /// `MTLPixelFormatBC5_RGUnorm` (the pre-ADR-033 registry name).
            pub const Bc5Rgba: Self = Self::Bc5RgUnorm;

            /// Every mapped format, in canonical table order.
            pub const ALL: [Self; $count] = [$(Self($idx)),*];
        }

        /// The canonical `DXGI_FORMAT` -> `MTLPixelFormat` table (ADR-033).
        pub const FORMAT_TABLE: &[FormatEntry] = &[
            $(FormatEntry {
                format: TextureFormat($idx),
                name: $name,
                dxgi: $dxgi,
                mtl: $mtl,
                code: $code,
                wire: $wire,
                view_class: ViewClass::$class,
                kind: FormatKind::$kind,
                bytes_per_pixel: $bpp,
                block_bytes: $block,
                srgb: $srgb,
                typeless_base: $typeless,
                view_compatible: $view,
            }),*
        ];
    };
}

format_table! {
    94;
    0 => Rgba32Float ("DXGI_FORMAT_R32G32B32A32_FLOAT"): dxgi Some(2), mtl 125,
        code 20, wire 12, class Bits128, kind Colour, bpp 16, block 0, srgb false,
        typeless None, view true;
    1 => Rgba32Uint ("DXGI_FORMAT_R32G32B32A32_UINT"): dxgi Some(3), mtl 123,
        code 21, wire 13, class Bits128, kind Colour, bpp 16, block 0, srgb false,
        typeless None, view true;
    2 => Rgba32Sint ("DXGI_FORMAT_R32G32B32A32_SINT"): dxgi Some(4), mtl 124,
        code 22, wire 14, class Bits128, kind Colour, bpp 16, block 0, srgb false,
        typeless None, view true;
    3 => Rgba32Typeless ("DXGI_FORMAT_R32G32B32A32_TYPELESS"): dxgi Some(1), mtl 125,
        code 23, wire 15, class Bits128, kind Colour, bpp 16, block 0, srgb false,
        typeless Some(TextureFormat::Rgba32Float), view true;
    4 => Rgba16Float ("DXGI_FORMAT_R16G16B16A16_FLOAT"): dxgi Some(10), mtl 115,
        code 17, wire 9, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    5 => Rgba16Unorm ("DXGI_FORMAT_R16G16B16A16_UNORM"): dxgi Some(11), mtl 110,
        code 24, wire 16, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    6 => Rgba16Uint ("DXGI_FORMAT_R16G16B16A16_UINT"): dxgi Some(12), mtl 113,
        code 25, wire 17, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    7 => Rgba16Snorm ("DXGI_FORMAT_R16G16B16A16_SNORM"): dxgi Some(13), mtl 112,
        code 26, wire 18, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    8 => Rgba16Sint ("DXGI_FORMAT_R16G16B16A16_SINT"): dxgi Some(14), mtl 114,
        code 27, wire 19, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    9 => Rgba16Typeless ("DXGI_FORMAT_R16G16B16A16_TYPELESS"): dxgi Some(9), mtl 115,
        code 28, wire 20, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless Some(TextureFormat::Rgba16Float), view true;
    10 => Rg32Float ("DXGI_FORMAT_R32G32_FLOAT"): dxgi Some(16), mtl 105,
        code 29, wire 21, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    11 => Rg32Uint ("DXGI_FORMAT_R32G32_UINT"): dxgi Some(17), mtl 103,
        code 30, wire 22, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    12 => Rg32Sint ("DXGI_FORMAT_R32G32_SINT"): dxgi Some(18), mtl 104,
        code 31, wire 23, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless None, view true;
    13 => Rg32Typeless ("DXGI_FORMAT_R32G32_TYPELESS"): dxgi Some(15), mtl 105,
        code 32, wire 24, class Bits64, kind Colour, bpp 8, block 0, srgb false,
        typeless Some(TextureFormat::Rg32Float), view true;
    14 => Depth32FloatStencil8 ("DXGI_FORMAT_D32_FLOAT_S8X24_UINT"): dxgi Some(20), mtl 260,
        code 16, wire 8, class DepthStencil, kind DepthStencil, bpp 0, block 0, srgb false,
        typeless None, view true;
    15 => R32FloatX8X24Typeless ("DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS"): dxgi Some(21), mtl 252,
        code 33, wire 25, class DepthStencil, kind Depth, bpp 0, block 0, srgb false,
        typeless None, view true;
    16 => X32TypelessG8X24Uint ("DXGI_FORMAT_X32_TYPELESS_G8X24_UINT"): dxgi Some(22), mtl 261,
        code 34, wire 26, class Stencil, kind Stencil, bpp 0, block 0, srgb false,
        typeless None, view true;
    17 => R32G8X24Typeless ("DXGI_FORMAT_R32G8X24_TYPELESS"): dxgi Some(19), mtl 260,
        code 35, wire 27, class DepthStencil, kind DepthStencil, bpp 0, block 0, srgb false,
        typeless Some(TextureFormat::Depth32FloatStencil8), view true;
    18 => Rgb10a2Unorm ("DXGI_FORMAT_R10G10B10A2_UNORM"): dxgi Some(24), mtl 90,
        code 11, wire 6, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    19 => Rgb10a2Uint ("DXGI_FORMAT_R10G10B10A2_UINT"): dxgi Some(25), mtl 91,
        code 36, wire 28, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    20 => Rgb10a2Typeless ("DXGI_FORMAT_R10G10B10A2_TYPELESS"): dxgi Some(23), mtl 90,
        code 37, wire 29, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless Some(TextureFormat::Rgb10a2Unorm), view true;
    21 => Rg11g11b10Float ("DXGI_FORMAT_R11G11B10_FLOAT"): dxgi Some(26), mtl 92,
        code 10, wire 5, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    22 => Rgba8Unorm ("DXGI_FORMAT_R8G8B8A8_UNORM"): dxgi Some(28), mtl 70,
        code 7, wire 0, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    23 => Rgba8Srgb ("DXGI_FORMAT_R8G8B8A8_UNORM_SRGB"): dxgi Some(29), mtl 71,
        code 8, wire 2, class Bits32, kind Colour, bpp 4, block 0, srgb true,
        typeless None, view true;
    24 => Rgba8Uint ("DXGI_FORMAT_R8G8B8A8_UINT"): dxgi Some(30), mtl 73,
        code 38, wire 30, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    25 => Rgba8Snorm ("DXGI_FORMAT_R8G8B8A8_SNORM"): dxgi Some(31), mtl 72,
        code 39, wire 31, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    26 => Rgba8Sint ("DXGI_FORMAT_R8G8B8A8_SINT"): dxgi Some(32), mtl 74,
        code 40, wire 32, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    27 => Rgba8Typeless ("DXGI_FORMAT_R8G8B8A8_TYPELESS"): dxgi Some(27), mtl 70,
        code 41, wire 33, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless Some(TextureFormat::Rgba8Unorm), view true;
    28 => Rg16Float ("DXGI_FORMAT_R16G16_FLOAT"): dxgi Some(34), mtl 65,
        code 42, wire 34, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    29 => Rg16Unorm ("DXGI_FORMAT_R16G16_UNORM"): dxgi Some(35), mtl 60,
        code 43, wire 35, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    30 => Rg16Uint ("DXGI_FORMAT_R16G16_UINT"): dxgi Some(36), mtl 63,
        code 44, wire 36, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    31 => Rg16Snorm ("DXGI_FORMAT_R16G16_SNORM"): dxgi Some(37), mtl 62,
        code 45, wire 37, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    32 => Rg16Sint ("DXGI_FORMAT_R16G16_SINT"): dxgi Some(38), mtl 64,
        code 46, wire 38, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    33 => Rg16Typeless ("DXGI_FORMAT_R16G16_TYPELESS"): dxgi Some(33), mtl 65,
        code 47, wire 39, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless Some(TextureFormat::Rg16Float), view true;
    34 => R32Float ("DXGI_FORMAT_R32_FLOAT"): dxgi Some(41), mtl 55,
        code 12, wire 3, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    35 => R32Uint ("DXGI_FORMAT_R32_UINT"): dxgi Some(42), mtl 53,
        code 18, wire 10, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    36 => R32Sint ("DXGI_FORMAT_R32_SINT"): dxgi Some(43), mtl 54,
        code 19, wire 11, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    37 => Depth32Float ("DXGI_FORMAT_D32_FLOAT"): dxgi Some(40), mtl 252,
        code 14, wire 7, class Depth, kind Depth, bpp 0, block 0, srgb false,
        typeless None, view true;
    38 => R32Typeless ("DXGI_FORMAT_R32_TYPELESS"): dxgi Some(39), mtl 55,
        code 48, wire 40, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless Some(TextureFormat::R32Float), view true;
    39 => Depth24Stencil8 ("DXGI_FORMAT_D24_UNORM_S8_UINT"): dxgi Some(45), mtl 255,
        code 15, wire 41, class DepthStencil, kind DepthStencil, bpp 0, block 0, srgb false,
        typeless None, view true;
    40 => R24UnormX8Typeless ("DXGI_FORMAT_R24_UNORM_X8_TYPELESS"): dxgi Some(46), mtl 252,
        code 49, wire 42, class DepthStencil, kind Depth, bpp 0, block 0, srgb false,
        typeless None, view true;
    41 => X24TypelessG8Uint ("DXGI_FORMAT_X24_TYPELESS_G8_UINT"): dxgi Some(47), mtl 261,
        code 50, wire 43, class Stencil, kind Stencil, bpp 0, block 0, srgb false,
        typeless None, view true;
    42 => R24G8Typeless ("DXGI_FORMAT_R24G8_TYPELESS"): dxgi Some(44), mtl 260,
        code 51, wire 44, class DepthStencil, kind DepthStencil, bpp 0, block 0, srgb false,
        typeless Some(TextureFormat::Depth24Stencil8), view true;
    43 => Rg8Unorm ("DXGI_FORMAT_R8G8_UNORM"): dxgi Some(49), mtl 30,
        code 52, wire 45, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    44 => Rg8Uint ("DXGI_FORMAT_R8G8_UINT"): dxgi Some(50), mtl 33,
        code 53, wire 46, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    45 => Rg8Snorm ("DXGI_FORMAT_R8G8_SNORM"): dxgi Some(51), mtl 32,
        code 54, wire 47, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    46 => Rg8Sint ("DXGI_FORMAT_R8G8_SINT"): dxgi Some(52), mtl 34,
        code 55, wire 48, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    47 => Rg8Typeless ("DXGI_FORMAT_R8G8_TYPELESS"): dxgi Some(48), mtl 30,
        code 56, wire 49, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless Some(TextureFormat::Rg8Unorm), view true;
    48 => R16Float ("DXGI_FORMAT_R16_FLOAT"): dxgi Some(54), mtl 25,
        code 13, wire 4, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    49 => R16Unorm ("DXGI_FORMAT_R16_UNORM"): dxgi Some(56), mtl 20,
        code 57, wire 50, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    50 => R16Uint ("DXGI_FORMAT_R16_UINT"): dxgi Some(57), mtl 23,
        code 58, wire 51, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    51 => R16Snorm ("DXGI_FORMAT_R16_SNORM"): dxgi Some(58), mtl 22,
        code 59, wire 52, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    52 => R16Sint ("DXGI_FORMAT_R16_SINT"): dxgi Some(59), mtl 24,
        code 60, wire 53, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view true;
    53 => Depth16Unorm ("DXGI_FORMAT_D16_UNORM"): dxgi Some(55), mtl 250,
        code 61, wire 54, class Depth, kind Depth, bpp 0, block 0, srgb false,
        typeless None, view true;
    54 => R16Typeless ("DXGI_FORMAT_R16_TYPELESS"): dxgi Some(53), mtl 25,
        code 62, wire 55, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless Some(TextureFormat::R16Float), view true;
    55 => R8Unorm ("DXGI_FORMAT_R8_UNORM"): dxgi Some(61), mtl 10,
        code 63, wire 56, class Bits8, kind Colour, bpp 1, block 0, srgb false,
        typeless None, view true;
    56 => R8Uint ("DXGI_FORMAT_R8_UINT"): dxgi Some(62), mtl 13,
        code 64, wire 57, class Bits8, kind Colour, bpp 1, block 0, srgb false,
        typeless None, view true;
    57 => R8Snorm ("DXGI_FORMAT_R8_SNORM"): dxgi Some(63), mtl 12,
        code 65, wire 58, class Bits8, kind Colour, bpp 1, block 0, srgb false,
        typeless None, view true;
    58 => R8Sint ("DXGI_FORMAT_R8_SINT"): dxgi Some(64), mtl 14,
        code 66, wire 59, class Bits8, kind Colour, bpp 1, block 0, srgb false,
        typeless None, view true;
    59 => R8Typeless ("DXGI_FORMAT_R8_TYPELESS"): dxgi Some(60), mtl 10,
        code 67, wire 60, class Bits8, kind Colour, bpp 1, block 0, srgb false,
        typeless Some(TextureFormat::R8Unorm), view true;
    60 => A8Unorm ("DXGI_FORMAT_A8_UNORM"): dxgi Some(65), mtl 1,
        code 68, wire 61, class Bits8, kind Colour, bpp 1, block 0, srgb false,
        typeless None, view false;
    61 => Rg9b9e5Float ("DXGI_FORMAT_R9G9B9E5_SHAREDEXP"): dxgi Some(67), mtl 93,
        code 69, wire 62, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view false;
    62 => B5g6r5Unorm ("DXGI_FORMAT_B5G6R5_UNORM"): dxgi Some(85), mtl 40,
        code 70, wire 63, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view false;
    63 => Bgr5a1Unorm ("DXGI_FORMAT_B5G5R5A1_UNORM"): dxgi Some(86), mtl 43,
        code 71, wire 64, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view false;
    64 => Bgra8Unorm ("DXGI_FORMAT_B8G8R8A8_UNORM"): dxgi Some(87), mtl 80,
        code 9, wire 1, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    65 => Bgra8Srgb ("DXGI_FORMAT_B8G8R8A8_UNORM_SRGB"): dxgi Some(91), mtl 81,
        code 72, wire 65, class Bits32, kind Colour, bpp 4, block 0, srgb true,
        typeless None, view true;
    66 => Bgra8Typeless ("DXGI_FORMAT_B8G8R8A8_TYPELESS"): dxgi Some(90), mtl 80,
        code 73, wire 66, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless Some(TextureFormat::Bgra8Unorm), view true;
    67 => Bgrx8Unorm ("DXGI_FORMAT_B8G8R8X8_UNORM"): dxgi Some(88), mtl 80,
        code 74, wire 67, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless None, view true;
    68 => Bgrx8Srgb ("DXGI_FORMAT_B8G8R8X8_UNORM_SRGB"): dxgi Some(93), mtl 81,
        code 75, wire 68, class Bits32, kind Colour, bpp 4, block 0, srgb true,
        typeless None, view true;
    69 => Bgrx8Typeless ("DXGI_FORMAT_B8G8R8X8_TYPELESS"): dxgi Some(92), mtl 80,
        code 76, wire 69, class Bits32, kind Colour, bpp 4, block 0, srgb false,
        typeless Some(TextureFormat::Bgrx8Unorm), view true;
    70 => Bc1Rgba ("DXGI_FORMAT_BC1_UNORM"): dxgi Some(71), mtl 130,
        code 0, wire 70, class Block64, kind Colour, bpp 0, block 8, srgb false,
        typeless None, view true;
    71 => Bc1RgbaSrgb ("DXGI_FORMAT_BC1_UNORM_SRGB"): dxgi Some(72), mtl 131,
        code 77, wire 71, class Block64, kind Colour, bpp 0, block 8, srgb true,
        typeless None, view true;
    72 => Bc2Rgba ("DXGI_FORMAT_BC2_UNORM"): dxgi Some(74), mtl 132,
        code 1, wire 72, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    73 => Bc2RgbaSrgb ("DXGI_FORMAT_BC2_UNORM_SRGB"): dxgi Some(75), mtl 133,
        code 78, wire 73, class Block128, kind Colour, bpp 0, block 16, srgb true,
        typeless None, view true;
    74 => Bc3Rgba ("DXGI_FORMAT_BC3_UNORM"): dxgi Some(77), mtl 134,
        code 2, wire 74, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    75 => Bc3RgbaSrgb ("DXGI_FORMAT_BC3_UNORM_SRGB"): dxgi Some(78), mtl 135,
        code 79, wire 75, class Block128, kind Colour, bpp 0, block 16, srgb true,
        typeless None, view true;
    76 => Bc4RUnorm ("DXGI_FORMAT_BC4_UNORM"): dxgi Some(80), mtl 140,
        code 3, wire 76, class Block64, kind Colour, bpp 0, block 8, srgb false,
        typeless None, view true;
    77 => Bc4RSnorm ("DXGI_FORMAT_BC4_SNORM"): dxgi Some(81), mtl 141,
        code 80, wire 77, class Block64, kind Colour, bpp 0, block 8, srgb false,
        typeless None, view true;
    78 => Bc5RgUnorm ("DXGI_FORMAT_BC5_UNORM"): dxgi Some(83), mtl 142,
        code 4, wire 78, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    79 => Bc5RgSnorm ("DXGI_FORMAT_BC5_SNORM"): dxgi Some(84), mtl 143,
        code 81, wire 79, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    80 => Bc6hRgbUf16 ("DXGI_FORMAT_BC6H_UF16"): dxgi Some(95), mtl 151,
        code 5, wire 80, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    81 => Bc6hRgbSf16 ("DXGI_FORMAT_BC6H_SF16"): dxgi Some(96), mtl 150,
        code 82, wire 81, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    82 => Bc7Rgba ("DXGI_FORMAT_BC7_UNORM"): dxgi Some(98), mtl 152,
        code 6, wire 82, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless None, view true;
    83 => Bc7RgbaSrgb ("DXGI_FORMAT_BC7_UNORM_SRGB"): dxgi Some(99), mtl 153,
        code 83, wire 83, class Block128, kind Colour, bpp 0, block 16, srgb true,
        typeless None, view true;
    84 => Bc1Typeless ("DXGI_FORMAT_BC1_TYPELESS"): dxgi Some(70), mtl 130,
        code 84, wire 84, class Block64, kind Colour, bpp 0, block 8, srgb false,
        typeless Some(TextureFormat::Bc1Rgba), view true;
    85 => Bc2Typeless ("DXGI_FORMAT_BC2_TYPELESS"): dxgi Some(73), mtl 132,
        code 85, wire 85, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless Some(TextureFormat::Bc2Rgba), view true;
    86 => Bc3Typeless ("DXGI_FORMAT_BC3_TYPELESS"): dxgi Some(76), mtl 134,
        code 86, wire 86, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless Some(TextureFormat::Bc3Rgba), view true;
    87 => Bc4Typeless ("DXGI_FORMAT_BC4_TYPELESS"): dxgi Some(79), mtl 140,
        code 87, wire 87, class Block64, kind Colour, bpp 0, block 8, srgb false,
        typeless Some(TextureFormat::Bc4RUnorm), view true;
    88 => Bc5Typeless ("DXGI_FORMAT_BC5_TYPELESS"): dxgi Some(82), mtl 142,
        code 88, wire 88, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless Some(TextureFormat::Bc5RgUnorm), view true;
    89 => Bc6hTypeless ("DXGI_FORMAT_BC6H_TYPELESS"): dxgi Some(94), mtl 151,
        code 89, wire 89, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless Some(TextureFormat::Bc6hRgbUf16), view true;
    90 => Bc7Typeless ("DXGI_FORMAT_BC7_TYPELESS"): dxgi Some(97), mtl 152,
        code 90, wire 90, class Block128, kind Colour, bpp 0, block 16, srgb false,
        typeless Some(TextureFormat::Bc7Rgba), view true;
    91 => R8UnormSrgb ("Metal MTLPixelFormatR8Unorm_sRGB"): dxgi None, mtl 11,
        code 91, wire 91, class Bits8, kind Colour, bpp 1, block 0, srgb true,
        typeless None, view true;
    92 => Rg8UnormSrgb ("Metal MTLPixelFormatRG8Unorm_sRGB"): dxgi None, mtl 31,
        code 92, wire 92, class Bits16, kind Colour, bpp 2, block 0, srgb true,
        typeless None, view true;
    // Cycle 52: the console's 16-bit 4-4-4-4 colour target. Metal names packed
    // formats from the least significant bit, so `MTLPixelFormatABGR4Unorm`
    // (42) holds the same four channels at rotated bit positions: channels map
    // by name (render, blend, sample, clear and same-format copies are exact),
    // and every byte-level path (buffer<->texture copies, reinterpreting views)
    // is refused by name instead of silently rotating the channels.
    93 => Bgra4Unorm ("DXGI_FORMAT_B4G4R4A4_UNORM"): dxgi Some(115), mtl 42,
        code 93, wire 93, class Bits16, kind Colour, bpp 2, block 0, srgb false,
        typeless None, view false;
}

impl TextureFormat {
    /// The canonical table row for this format.
    pub const fn entry(self) -> &'static FormatEntry {
        &FORMAT_TABLE[self.0 as usize]
    }

    /// Human-readable DXGI-style name for diagnostics.
    pub const fn name(self) -> &'static str {
        self.entry().name
    }

    /// The canonical `DXGI_FORMAT_*` value, or `None` for a Metal-only mirror.
    pub const fn dxgi(self) -> Option<u32> {
        self.entry().dxgi
    }

    /// The nominal Metal pixel format.
    ///
    /// For a `*_TYPELESS` resource format this is the concrete base the texture
    /// is created with; typed views select their own family member.
    pub const fn mtl_pixel_format(self) -> usize {
        self.entry().mtl
    }

    /// Stable one-byte `VPS1`/`VPS2` code. Unique per table row.
    pub const fn code(self) -> u8 {
        self.entry().code
    }

    /// Stable one-byte kind 8 host-registration code. Unique per table row.
    pub const fn wire_code(self) -> u8 {
        self.entry().wire
    }

    /// View-compatibility family.
    pub const fn view_class(self) -> ViewClass {
        self.entry().view_class
    }

    /// Depth/stencil kind.
    pub const fn kind(self) -> FormatKind {
        self.entry().kind
    }

    /// Whether this is a depth or combined depth/stencil format.
    pub const fn is_depth_stencil(self) -> bool {
        self.entry().kind.is_depth()
    }

    /// Whether this format carries a stencil plane.
    pub const fn has_stencil(self) -> bool {
        matches!(self.entry().kind, FormatKind::DepthStencil)
    }

    /// Whether this is a block-compressed colour format.
    pub const fn is_block_compressed(self) -> bool {
        self.entry().block_bytes != 0
    }

    /// Whether this format may back a colour render target.
    pub const fn is_color_render_target(self) -> bool {
        matches!(self.entry().kind, FormatKind::Colour) && !self.is_block_compressed()
    }

    /// Whether this is a `*_TYPELESS` resource format.
    pub const fn is_typeless(self) -> bool {
        self.entry().typeless_base.is_some()
    }

    /// For a `*_TYPELESS` format, the concrete format to create the texture
    /// with; `None` for typed formats.
    pub const fn typeless_base(self) -> Option<Self> {
        self.entry().typeless_base
    }

    /// Whether this row is the sRGB variant of its family.
    pub const fn is_srgb(self) -> bool {
        self.entry().srgb
    }

    /// Whether a pixel-format view may reinterpret a resource of this family.
    pub const fn is_view_compatible(self) -> bool {
        self.entry().view_compatible
    }

    /// Uncompressed bytes per pixel (`None` for depth and BC formats).
    pub const fn bytes_per_pixel(self) -> Option<u32> {
        if self.entry().bytes_per_pixel == 0 {
            None
        } else {
            Some(self.entry().bytes_per_pixel as u32)
        }
    }

    /// Bytes in one 4x4 BC block (`None` for uncompressed and depth formats).
    pub const fn block_bytes(self) -> Option<u32> {
        if self.entry().block_bytes == 0 {
            None
        } else {
            Some(self.entry().block_bytes as u32)
        }
    }

    /// Exact bytes in one row of `width` pixels, without pitch padding.
    pub fn row_bytes(self, width: u32) -> Option<u64> {
        if let Some(bytes_per_pixel) = self.bytes_per_pixel() {
            return Some(u64::from(width) * u64::from(bytes_per_pixel));
        }
        let block = self.block_bytes()?;
        if width == 0 || !width.is_multiple_of(4) {
            return None;
        }
        Some(u64::from(width / 4) * u64::from(block))
    }

    /// Resolves a canonical guest `DXGI_FORMAT_*` value.
    ///
    /// A typeless value resolves to its typeless table row; callers that need
    /// a concrete creation format use [`Self::typeless_base`]. A value Metal
    /// cannot represent is [`UnsupportedDxgiFormat`], named, never guessed.
    pub fn from_dxgi(value: u32) -> Result<Self, UnsupportedDxgiFormat> {
        FORMAT_TABLE
            .iter()
            .find(|entry| entry.dxgi == Some(value))
            .map(|entry| entry.format)
            .ok_or(UnsupportedDxgiFormat(value))
    }

    /// Decodes a stable one-byte `VPS1`/`VPS2` format code.
    pub fn from_code(code: u8) -> Option<Self> {
        FORMAT_TABLE
            .iter()
            .find(|entry| entry.code == code)
            .map(|entry| entry.format)
    }

    /// Decodes a stable one-byte kind 8 host-registration code.
    pub fn from_wire_code(code: u8) -> Option<Self> {
        FORMAT_TABLE
            .iter()
            .find(|entry| entry.wire == code)
            .map(|entry| entry.format)
    }

    /// The Metal pixel format a descriptor may use on `support`'s device.
    pub const fn mtl_pixel_format_on(self, support: FormatSupport) -> usize {
        match self {
            Self::Depth24Stencil8 if !support.depth24_stencil8 => 260,
            Self::Depth24Stencil8 => 255,
            _ => self.mtl_pixel_format(),
        }
    }

    /// The stencil-plane pixel format for a combined depth/stencil format, or
    /// `None` for formats without a stencil plane.
    pub const fn stencil_plane_format(self, support: FormatSupport) -> Option<usize> {
        match self {
            Self::Depth24Stencil8 => Some(if support.depth24_stencil8 { 262 } else { 261 }),
            Self::Depth32FloatStencil8 => Some(261),
            _ => None,
        }
    }

    /// Reverse lookup from a Metal pixel format.
    ///
    /// Several guest formats can share one Metal format (a typeless base and
    /// its typed member, or `B8G8R8X8` and `B8G8R8A8`). The typed, non-typeless
    /// row is preferred so callers get an uploadable format.
    pub fn from_mtl_pixel_format(pixel_format: usize) -> Option<Self> {
        FORMAT_TABLE
            .iter()
            .find(|entry| entry.mtl == pixel_format && !entry.format.is_typeless())
            .or_else(|| FORMAT_TABLE.iter().find(|entry| entry.mtl == pixel_format))
            .map(|entry| entry.format)
    }

    /// The paired sRGB or linear format, when the pair keeps the same memory
    /// layout (D3D12 allows this cast for SRVs and RTVs).
    pub const fn srgb_pair(self) -> Option<Self> {
        Some(match self {
            Self::R8Unorm => Self::R8UnormSrgb,
            Self::R8UnormSrgb => Self::R8Unorm,
            Self::Rg8Unorm => Self::Rg8UnormSrgb,
            Self::Rg8UnormSrgb => Self::Rg8Unorm,
            Self::Rgba8Unorm => Self::Rgba8Srgb,
            Self::Rgba8Srgb => Self::Rgba8Unorm,
            Self::Bgra8Unorm => Self::Bgra8Srgb,
            Self::Bgra8Srgb => Self::Bgra8Unorm,
            Self::Bgrx8Unorm => Self::Bgrx8Srgb,
            Self::Bgrx8Srgb => Self::Bgrx8Unorm,
            Self::Bc1Rgba => Self::Bc1RgbaSrgb,
            Self::Bc1RgbaSrgb => Self::Bc1Rgba,
            Self::Bc2Rgba => Self::Bc2RgbaSrgb,
            Self::Bc2RgbaSrgb => Self::Bc2Rgba,
            Self::Bc3Rgba => Self::Bc3RgbaSrgb,
            Self::Bc3RgbaSrgb => Self::Bc3Rgba,
            Self::Bc7Rgba => Self::Bc7RgbaSrgb,
            Self::Bc7RgbaSrgb => Self::Bc7Rgba,
            _ => return None,
        })
    }

    const fn is_rgba8_storage(self) -> bool {
        matches!(self, Self::Rgba8Unorm | Self::Bgra8Unorm)
    }
}

/// Texture usage flags.
///
/// `depth_stencil` maps to Metal's single `MTLTextureUsageRenderTarget` bit; it
/// is tracked separately here so the descriptor validation can reject a depth
/// format registered as a colour target and a colour format registered as a
/// depth target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextureUsage {
    /// The texture is read by a shader (`MTLTextureUsageShaderRead`).
    pub shader_read: bool,
    /// The texture is written by a shader (`MTLTextureUsageShaderWrite`).
    pub shader_write: bool,
    /// The texture is a colour render target (`MTLTextureUsageRenderTarget`).
    pub render_target: bool,
    /// The texture is a depth/stencil attachment (`MTLTextureUsageRenderTarget`).
    pub depth_stencil: bool,
}

impl TextureUsage {
    /// Shader-read-only usage, the common sampled-texture case.
    pub const fn sampled() -> Self {
        Self {
            shader_read: true,
            shader_write: false,
            render_target: false,
            depth_stencil: false,
        }
    }

    /// Colour render target usage (RTV plus optional sampling).
    pub const fn color_attachment() -> Self {
        Self {
            shader_read: true,
            shader_write: false,
            render_target: true,
            depth_stencil: false,
        }
    }

    /// Depth/stencil attachment usage (DSV plus optional sampling).
    pub const fn depth_attachment() -> Self {
        Self {
            shader_read: true,
            shader_write: false,
            render_target: false,
            depth_stencil: true,
        }
    }

    const fn is_empty(self) -> bool {
        !self.shader_read && !self.shader_write && !self.render_target && !self.depth_stencil
    }

    /// The union of two usage sets: the use a handle requested across every
    /// registration.
    ///
    /// This is the *requested* set. Whether a live `MTLTexture` already carries
    /// a bit is tracked separately by the allocation usage, because the two are
    /// no longer the same after the creation-time capability filter.
    pub const fn union(self, other: Self) -> Self {
        Self {
            shader_read: self.shader_read || other.shader_read,
            shader_write: self.shader_write || other.shader_write,
            render_target: self.render_target || other.render_target,
            depth_stencil: self.depth_stencil || other.depth_stencil,
        }
    }

    /// Whether every allocation bit of `other` is already set here.
    ///
    /// `render_target` and `depth_stencil` are two host-side meanings of the one
    /// Metal `MTLTextureUsageRenderTarget` bit, so either set flag satisfies
    /// both.
    const fn contains_usage(self, other: Self) -> bool {
        (!other.shader_read || self.shader_read)
            && (!other.shader_write || self.shader_write)
            && (!(other.render_target || other.depth_stencil)
                || (self.render_target || self.depth_stencil))
    }

    const fn mtl_bits(self) -> usize {
        let mut bits = MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW;
        if self.shader_read {
            bits |= MTL_TEXTURE_USAGE_SHADER_READ;
        }
        if self.shader_write {
            bits |= MTL_TEXTURE_USAGE_SHADER_WRITE;
        }
        if self.render_target || self.depth_stencil {
            bits |= MTL_TEXTURE_USAGE_RENDER_TARGET;
        }
        bits
    }
}

/// Whether a texture shape can carry `MTLTextureUsageRenderTarget`.
///
/// C70 measured a live boot whose first render pass aborted because a texture
/// registered as a UAV (`0x13` = pixel-format view, shader read, shader write)
/// was later bound as colour attachment `[0]`. The driver validates the live
/// `MTLTexture.usage`, not the host's descriptor bookkeeping, so every texture
/// Metal can attach must be *allocated* with the render-target bit even when
/// the first registration only names a sampled or storage use.
///
/// The answer comes from the canonical format table and `FormatSupport`, never
/// a second hand-written format list: colour formats use
/// [`TextureFormat::is_color_render_target`], depth and combined depth/stencil
/// formats use [`TextureFormat::is_depth_stencil`]. `FormatSupport` already
/// decides the device's concrete depth/stencil pixel format
/// ([`TextureFormat::mtl_pixel_format_on`]), so the shape tested here is the
/// one Metal will allocate. Three-dimensional textures and block-compressed
/// formats are the deliberate conservative boundary: a 3D texture is not an
/// attachment on this path and a BC texture is a read-only sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttachmentCapability {
    /// Metal can bind a texture of this shape as a colour/depth/stencil target.
    Supported,
    /// Block-compressed textures are sampled-only.
    BlockCompressed,
    /// 3D textures are outside the attachment boundary here.
    Volume3d,
    /// A depth format outside the 2D / 2D-array shapes Metal attaches.
    DepthShape,
    /// A colour format the table does not model as renderable.
    FormatKind,
    /// A stencil-only view format cannot back a texture at all.
    StencilOnly,
    /// A 1D array shape this path does not allocate as an attachment.
    ArrayShape,
    /// A multisampled shape outside 2D / 2D-array.
    SampleShape,
}

impl AttachmentCapability {
    /// Stable telemetry class, never formatted on the hot path.
    const fn class(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::BlockCompressed => "block_compressed",
            Self::Volume3d => "volume_3d",
            Self::DepthShape => "depth_shape",
            Self::FormatKind => "format_kind",
            Self::StencilOnly => "stencil_only",
            Self::ArrayShape => "array_shape",
            Self::SampleShape => "sample_shape",
        }
    }

    const fn is_supported(self) -> bool {
        matches!(self, Self::Supported)
    }
}

/// The attachment capability of `desc`'s format, dimension and sample count.
fn attachment_capability(desc: &TextureDesc) -> AttachmentCapability {
    use TextureDimension::{D2, D2Array, D3};
    if desc.format.is_block_compressed() {
        return AttachmentCapability::BlockCompressed;
    }
    if matches!(desc.dimension, D3) {
        return AttachmentCapability::Volume3d;
    }
    match desc.format.kind() {
        FormatKind::Colour => {
            if !desc.format.is_color_render_target() {
                return AttachmentCapability::FormatKind;
            }
        }
        FormatKind::Depth | FormatKind::DepthStencil => {
            if !matches!(desc.dimension, D2 | D2Array) {
                return AttachmentCapability::DepthShape;
            }
        }
        FormatKind::Stencil => return AttachmentCapability::StencilOnly,
    }
    if matches!(desc.dimension, TextureDimension::D1) && desc.array_layers > 1 {
        return AttachmentCapability::ArrayShape;
    }
    if desc.sample_count > 1 && !matches!(desc.dimension, D2 | D2Array) {
        return AttachmentCapability::SampleShape;
    }
    AttachmentCapability::Supported
}

/// The usage the live `MTLTexture` is allocated with.
///
/// This is the requested set plus `MTLTextureUsageRenderTarget` whenever the
/// shape can actually be attached. It is intentionally a superset of what the
/// guest asked for: a D3D12 texture registered UAV-first is a legal colour
/// target later in the same frame, and Metal's usage is immutable, so the bit
/// has to be there from creation.
fn effective_allocation_usage(desc: &TextureDesc) -> TextureUsage {
    let mut usage = desc.usage;
    if attachment_capability(desc).is_supported() {
        usage.render_target = true;
    }
    usage
}

/// Complete host texture description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureDesc {
    /// Width in texels (or blocks for block-compressed formats).
    pub width: u32,
    /// Height in texels (or blocks for block-compressed formats).
    pub height: u32,
    /// Depth in slices for [`TextureDimension::D3`]; `1` otherwise.
    pub depth: u32,
    /// Mipmap level count, at least `1`.
    pub mip_levels: u32,
    /// Sample count: `1`, `2`, `4` or `8`.
    pub sample_count: u32,
    /// Array element count; `1` for non-array dimensions and `6` (or a
    /// multiple of `6`) for cube dimensions.
    pub array_layers: u32,
    /// Texture dimensionality.
    pub dimension: TextureDimension,
    /// Pixel format.
    pub format: TextureFormat,
    /// Usage flags.
    pub usage: TextureUsage,
    /// Optional host-side label.
    ///
    /// `MTLTextureDescriptor` exposes no public `label` property on this SDK,
    /// so the label is stored in the registry entry (and passed to the
    /// descriptor only when the runtime implements `setLabel:`). It is never
    /// silently dropped from the descriptor metadata reported by
    /// [`TextureRegistry::get`].
    pub label: Option<String>,
}

impl TextureDesc {
    /// Validates every descriptor field against Metal's texture rules.
    pub fn validate(&self) -> Result<(), RegistryError> {
        use TextureDimension::{Cube, CubeArray, D1, D2, D2Array, D3};
        if self.width == 0 || self.height == 0 || self.depth == 0 {
            return Err(RegistryError::InvalidDesc(
                "width, height and depth must be nonzero",
            ));
        }
        if self.width > crate::macos::texture::MAX_TEXTURE_DIMENSION_2D
            || self.height > crate::macos::texture::MAX_TEXTURE_DIMENSION_2D
        {
            return Err(RegistryError::InvalidDesc(
                "texture exceeds the supported 2D dimension limit",
            ));
        }
        if self.mip_levels == 0 {
            return Err(RegistryError::InvalidDesc("mip_levels must be at least 1"));
        }
        if self.array_layers == 0 {
            return Err(RegistryError::InvalidDesc(
                "array_layers must be at least 1",
            ));
        }
        if !matches!(self.sample_count, 1 | 2 | 4 | 8) {
            return Err(RegistryError::InvalidDesc(
                "sample_count must be 1, 2, 4 or 8",
            ));
        }
        if self.usage.is_empty() {
            return Err(RegistryError::InvalidDesc(
                "at least one usage flag must be set",
            ));
        }
        if matches!(self.format.kind(), FormatKind::Stencil) {
            return Err(RegistryError::InvalidDesc(
                "a stencil-only view format cannot back a texture",
            ));
        }

        match self.dimension {
            D1 => {
                if self.height != 1 || self.depth != 1 || self.array_layers != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "1D textures must have height = depth = array_layers = 1",
                    ));
                }
                if self.sample_count != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "1D textures cannot be multisampled",
                    ));
                }
            }
            D2 => {
                if self.depth != 1 || self.array_layers != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "2D textures must have depth = array_layers = 1",
                    ));
                }
            }
            D2Array => {
                if self.depth != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "2D array textures must have depth = 1",
                    ));
                }
            }
            Cube => {
                if self.width != self.height || self.depth != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "cube textures must be square with depth = 1",
                    ));
                }
                if self.array_layers != 6 {
                    return Err(RegistryError::InvalidDesc(
                        "cube textures must declare exactly 6 array layers",
                    ));
                }
                if self.sample_count != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "cube textures cannot be multisampled",
                    ));
                }
            }
            CubeArray => {
                if self.width != self.height || self.depth != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "cube array textures must be square with depth = 1",
                    ));
                }
                if self.array_layers == 0 || !self.array_layers.is_multiple_of(6) {
                    return Err(RegistryError::InvalidDesc(
                        "cube array textures need a nonzero multiple of 6 array layers",
                    ));
                }
                if self.sample_count != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "cube array textures cannot be multisampled",
                    ));
                }
            }
            D3 => {
                if self.array_layers != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "3D textures must declare exactly 1 array layer",
                    ));
                }
                if self.sample_count != 1 {
                    return Err(RegistryError::InvalidDesc(
                        "3D textures cannot be multisampled",
                    ));
                }
                if self.usage.render_target || self.usage.depth_stencil {
                    return Err(RegistryError::InvalidDesc(
                        "3D textures cannot be render or depth attachments here",
                    ));
                }
            }
        }

        if self.sample_count > 1 {
            if self.mip_levels != 1 {
                return Err(RegistryError::InvalidDesc(
                    "multisampled textures cannot have mipmaps",
                ));
            }
            if !matches!(self.dimension, D2 | D2Array) {
                return Err(RegistryError::InvalidDesc(
                    "only 2D and 2D array textures can be multisampled",
                ));
            }
        }

        if self.format.is_depth_stencil() {
            if self.usage.render_target {
                return Err(RegistryError::InvalidDesc(
                    "a depth format cannot be registered as a colour render target",
                ));
            }
            if self.usage.shader_write {
                return Err(RegistryError::InvalidDesc(
                    "depth formats cannot be shader-written on this path",
                ));
            }
            if !matches!(self.dimension, D2 | D2Array) {
                return Err(RegistryError::InvalidDesc(
                    "depth textures must be 2D or 2D arrays",
                ));
            }
        } else if self.usage.depth_stencil {
            return Err(RegistryError::InvalidDesc(
                "a colour format cannot be registered as a depth attachment",
            ));
        }

        if self.format.is_block_compressed() {
            if self.usage.shader_write || self.usage.render_target || self.usage.depth_stencil {
                return Err(RegistryError::InvalidDesc(
                    "block-compressed textures are read-only samples",
                ));
            }
            if self.sample_count != 1 {
                return Err(RegistryError::InvalidDesc(
                    "block-compressed textures cannot be multisampled",
                ));
            }
            if matches!(self.dimension, D1) {
                return Err(RegistryError::InvalidDesc(
                    "block-compressed textures must be 2D or cube",
                ));
            }
            if !self.width.is_multiple_of(4) || !self.height.is_multiple_of(4) {
                return Err(RegistryError::InvalidDesc(
                    "block-compressed textures need 4x4-aligned extents",
                ));
            }
        }

        if self.mip_levels > self.max_mip_levels() {
            return Err(RegistryError::InvalidDesc(
                "mip_levels exceeds the texture's maximum mip chain",
            ));
        }
        Ok(())
    }

    /// Largest legal mip count for the declared extents.
    pub fn max_mip_levels(&self) -> u32 {
        let widest = self.width.max(self.height).max(self.depth).max(1);
        32 - widest.leading_zeros()
    }

    /// Whether `other` names the same host texture: dimension, format, sample
    /// count, extents, mip chain and array layers.
    ///
    /// Usage and label may differ. One handle registered again with a wider use
    /// is the same allocation, so the registry either widens the entry (when
    /// the live object already has the bits) or re-creates it transactionally;
    /// a different geometry is a real descriptor conflict.
    pub fn same_geometry(&self, other: &Self) -> bool {
        self.dimension == other.dimension
            && self.format == other.format
            && self.sample_count == other.sample_count
            && self.width == other.width
            && self.height == other.height
            && self.depth == other.depth
            && self.mip_levels == other.mip_levels
            && self.array_layers == other.array_layers
    }

    const fn mtl_texture_type(&self) -> usize {
        canonical_texture_type(self.dimension, self.sample_count, self.array_layers)
    }
}

/// Whether a typed view of a resource stored as `stored` may use `view`.
///
/// D3D12 typeless reinterpretation stays inside one element-size family; a
/// combined depth/stencil resource may additionally expose its depth or
/// stencil plane. Depth never mixes with colour.
fn view_classes_compatible(stored: TextureFormat, view: TextureFormat) -> bool {
    use FormatKind::{Colour, Depth, DepthStencil, Stencil};
    match (stored.kind(), view.kind()) {
        (DepthStencil, Depth | DepthStencil | Stencil) => true,
        (Depth, Depth) => true,
        (Stencil, Stencil) => true,
        (Colour, Colour) => stored.view_class() == view.view_class(),
        _ => false,
    }
}

/// Kind of view to create over a registered texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureViewKind {
    /// Colour render target view (`MTLTextureUsageRenderTarget`).
    Rtv,
    /// Depth/stencil view (`MTLTextureUsageRenderTarget`).
    Dsv,
    /// Shader resource view (`MTLTextureUsageShaderRead`).
    Srv,
    /// Unordered access view (`MTLTextureUsageShaderWrite`).
    Uav,
}

impl TextureViewKind {
    /// Stable name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rtv => "RTV",
            Self::Dsv => "DSV",
            Self::Srv => "SRV",
            Self::Uav => "UAV",
        }
    }
}

/// Mip and array-slice range for one view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureSubresource {
    /// First mip level.
    pub base_mip_level: u32,
    /// Number of mip levels (at least 1).
    pub mip_level_count: u32,
    /// First array layer (0 for non-array textures).
    pub base_array_layer: u32,
    /// Number of array layers (at least 1).
    pub array_layer_count: u32,
}

impl TextureSubresource {
    /// One mip level of one array slice.
    pub const fn single(mip_level: u32, array_layer: u32) -> Self {
        Self {
            base_mip_level: mip_level,
            mip_level_count: 1,
            base_array_layer: array_layer,
            array_layer_count: 1,
        }
    }

    /// Every mip level of one array slice.
    pub const fn all_mips_of(mip_levels: u32, array_layer: u32) -> Self {
        Self {
            base_mip_level: 0,
            mip_level_count: mip_levels,
            base_array_layer: array_layer,
            array_layer_count: 1,
        }
    }
}

/// A validated view creation plan, produced before any Metal call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ViewPlan {
    pixel_format: usize,
    texture_type: usize,
    levels: NSRange,
    slices: NSRange,
}

impl ViewPlan {
    #[cfg(test)]
    fn resolve(
        desc: &TextureDesc,
        kind: TextureViewKind,
        sub: TextureSubresource,
    ) -> Result<Self, RegistryError> {
        Self::resolve_as(
            desc,
            kind,
            sub,
            desc.format,
            FormatSupport {
                bc_texture_compression: true,
                depth24_stencil8: false,
            },
        )
    }

    fn resolve_as(
        desc: &TextureDesc,
        kind: TextureViewKind,
        sub: TextureSubresource,
        format: TextureFormat,
        support: FormatSupport,
    ) -> Result<Self, RegistryError> {
        use TextureDimension::{Cube, CubeArray, D1, D2, D2Array, D3};
        if sub.mip_level_count == 0 || sub.array_layer_count == 0 {
            return Err(RegistryError::InvalidSubresource(
                "mip_level_count and array_layer_count must be at least 1",
            ));
        }
        let mip_end = sub
            .base_mip_level
            .checked_add(sub.mip_level_count)
            .ok_or(RegistryError::InvalidSubresource("mip range overflows"))?;
        if mip_end > desc.mip_levels {
            return Err(RegistryError::InvalidSubresource(
                "mip range exceeds the texture's mip levels",
            ));
        }
        let layer_end = sub
            .base_array_layer
            .checked_add(sub.array_layer_count)
            .ok_or(RegistryError::InvalidSubresource("array range overflows"))?;
        if layer_end > desc.array_layers {
            return Err(RegistryError::InvalidSubresource(
                "array range exceeds the texture's array layers",
            ));
        }
        if matches!(desc.dimension, D3) && (sub.base_array_layer != 0 || sub.array_layer_count != 1)
        {
            return Err(RegistryError::InvalidSubresource(
                "3D views use one slice range and no array layers",
            ));
        }

        let texture_type = match kind {
            TextureViewKind::Rtv | TextureViewKind::Dsv => {
                if sub.mip_level_count != 1 || sub.array_layer_count != 1 {
                    return Err(RegistryError::InvalidSubresource(
                        "render/depth views cover exactly one mip and one array layer",
                    ));
                }
                if matches!(desc.dimension, D3) {
                    return Err(RegistryError::InvalidSubresource(
                        "render/depth views require a 1D, 2D, array or cube texture",
                    ));
                }
                // One attachment layer: 1D, 2D, or 2D multisample when the
                // source texture is multisampled.
                match desc.dimension {
                    D1 => canonical_texture_type(D1, desc.sample_count, 1),
                    _ => canonical_texture_type(D2Array, desc.sample_count, 1),
                }
            }
            TextureViewKind::Srv => match desc.dimension {
                D1 => canonical_texture_type(D1, desc.sample_count, sub.array_layer_count),
                D2 => canonical_texture_type(D2, desc.sample_count, sub.array_layer_count),
                D2Array => {
                    canonical_texture_type(D2Array, desc.sample_count, sub.array_layer_count)
                }
                Cube => {
                    if !matches!(sub.array_layer_count, 1 | 6) {
                        return Err(RegistryError::InvalidSubresource(
                            "cube SRV views need 1 face or all 6 faces",
                        ));
                    }
                    canonical_texture_type(Cube, desc.sample_count, sub.array_layer_count)
                }
                CubeArray => {
                    if !sub.array_layer_count.is_multiple_of(6) {
                        return Err(RegistryError::InvalidSubresource(
                            "cube array SRV views need a multiple of 6 layers",
                        ));
                    }
                    canonical_texture_type(CubeArray, desc.sample_count, sub.array_layer_count)
                }
                D3 => MTL_TEXTURE_TYPE_3D,
            },
            TextureViewKind::Uav => {
                if sub.mip_level_count != 1 {
                    return Err(RegistryError::InvalidSubresource(
                        "UAV views cover exactly one mip level",
                    ));
                }
                match desc.dimension {
                    D2 => canonical_texture_type(D2, desc.sample_count, sub.array_layer_count),
                    D2Array => {
                        canonical_texture_type(D2Array, desc.sample_count, sub.array_layer_count)
                    }
                    D3 => MTL_TEXTURE_TYPE_3D,
                    D1 | Cube | CubeArray => {
                        return Err(RegistryError::InvalidSubresource(
                            "UAV views require a 2D, 2D array or 3D texture",
                        ));
                    }
                }
            }
        };

        if format != desc.format {
            let allowed = desc.format.is_typeless() || desc.format.srgb_pair() == Some(format);
            if !allowed || !view_classes_compatible(desc.format, format) {
                return Err(RegistryError::Unsupported(
                    "view format is not in the texture's typeless family",
                ));
            }
        }

        match kind {
            TextureViewKind::Rtv => {
                if !desc.usage.render_target {
                    return Err(RegistryError::Unsupported(
                        "texture was not registered with render_target usage",
                    ));
                }
                if !format.is_color_render_target() {
                    return Err(RegistryError::Unsupported(
                        "RTV views require a colour, non-block-compressed format",
                    ));
                }
            }
            TextureViewKind::Dsv => {
                if !desc.usage.depth_stencil {
                    return Err(RegistryError::Unsupported(
                        "texture was not registered with depth_stencil usage",
                    ));
                }
                if !format.is_depth_stencil() {
                    return Err(RegistryError::Unsupported(
                        "DSV views require a depth or depth/stencil format",
                    ));
                }
            }
            TextureViewKind::Srv => {
                if !desc.usage.shader_read {
                    return Err(RegistryError::Unsupported(
                        "texture was not registered with shader_read usage",
                    ));
                }
            }
            TextureViewKind::Uav => {
                if !desc.usage.shader_write {
                    return Err(RegistryError::Unsupported(
                        "texture was not registered with shader_write usage",
                    ));
                }
                if format.is_depth_stencil() || format.is_block_compressed() {
                    return Err(RegistryError::Unsupported(
                        "depth and block-compressed formats cannot be UAVs on this path",
                    ));
                }
            }
        }

        Ok(Self {
            pixel_format: format.mtl_pixel_format_on(support),
            texture_type,
            levels: NSRange {
                location: sub.base_mip_level as usize,
                length: sub.mip_level_count as usize,
            },
            slices: NSRange {
                location: sub.base_array_layer as usize,
                length: sub.array_layer_count as usize,
            },
        })
    }
}

/// Bounded per-texture count of writes the host did not observe through a GPU
/// command (ADR-069).
///
/// A title may write a texture's contents into guest RAM (a mapped upload
/// heap, a `DStorage`-style CPU write) and then sample it. The registry cannot
/// see such a write, so it records that one may have happened. The count
/// saturates instead of wrapping, so a long boot cannot turn it into a zero,
/// and it changes no behaviour by itself: the owner decides what to do with a
/// non-zero count.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ExternalWriteCounter {
    writes: u64,
}

impl ExternalWriteCounter {
    const fn count(self) -> u64 {
        self.writes
    }

    /// Bumps the count. Called by [`TextureEntry::note_external_write`]; the
    /// device path (Wave 21B) is its production caller.
    #[allow(dead_code)]
    fn note(&mut self) -> u64 {
        self.writes = self.writes.saturating_add(1);
        self.writes
    }
}

/// Registered texture plus its validated description.
pub struct TextureEntry {
    texture: ObjcObject,
    /// What the guest asked for across registrations. This is the descriptor a
    /// caller sees; it never includes a capability bit the guest did not name.
    desc: TextureDesc,
    /// What the live `MTLTexture` was allocated with (requested usage plus a
    /// supported attachment bit, or the widened set after a re-creation).
    effective_usage: TextureUsage,
    external_writes: ExternalWriteCounter,
}

impl TextureEntry {
    /// Descriptor this texture was registered with (the requested usage).
    pub fn desc(&self) -> &TextureDesc {
        &self.desc
    }

    /// Usage the live `MTLTexture` was allocated with.
    ///
    /// This may be wider than [`Self::desc`]'s usage: a shape Metal can attach
    /// always carries `MTLTextureUsageRenderTarget`, so a UAV-first texture can
    /// be bound as a colour or depth attachment without a driver assertion.
    pub fn effective_usage(&self) -> TextureUsage {
        self.effective_usage
    }

    /// Raw `MTLTextureUsage` bits read back from the live object.
    ///
    /// Diagnostics and hardware gates call this to prove the object, not the
    /// registry entry, carries the bit a pass needs.
    #[doc(hidden)]
    pub fn live_mtl_usage(&self) -> usize {
        // SAFETY: `self.texture` is a live `MTLTexture`; `usage` is immutable.
        unsafe { objc::msg_send_usize_0(self.texture.as_raw(), objc::sel(c"usage")) }
    }

    /// Process-local object identity of the live `MTLTexture`.
    ///
    /// Exposed so a hardware gate can prove a transaction replaced the object;
    /// never used on the frame path.
    #[doc(hidden)]
    pub fn object_identity(&self) -> usize {
        self.texture.as_raw() as usize
    }

    /// Retained raw `MTLTexture`.
    pub(crate) fn raw(&self) -> objc::Id {
        self.texture.as_raw()
    }

    /// Records that this texture's contents may have been written in guest RAM.
    ///
    /// Returns the saturating count after the write. No GPU work and no
    /// descriptor change: the wire format still carries no guest address.
    #[allow(dead_code)] // Wave 21B: the device path notes an xmem-backed write.
    pub(crate) fn note_external_write(&mut self) -> u64 {
        self.external_writes.note()
    }

    /// How many possible guest-RAM writes this texture's handle has noted.
    pub fn external_write_count(&self) -> u64 {
        self.external_writes.count()
    }
}

/// A retained `MTLTexture` view over part of a registered texture.
pub struct TextureView {
    texture: ObjcObject,
    source_id: u64,
    kind: TextureViewKind,
    format: TextureFormat,
    subresource: TextureSubresource,
    /// The view is the full resource in the source format, so it resolved to
    /// the source `MTLTexture` object itself (one object per allocation).
    aliases_source: bool,
}

impl TextureView {
    /// Id of the texture this view was created from.
    pub fn source_id(&self) -> u64 {
        self.source_id
    }

    /// View kind.
    pub fn kind(&self) -> TextureViewKind {
        self.kind
    }

    /// Pixel format of the view (currently always the source format).
    pub fn format(&self) -> TextureFormat {
        self.format
    }

    /// Mip/slice range of the view.
    pub fn subresource(&self) -> TextureSubresource {
        self.subresource
    }

    /// Whether this view is the source `MTLTexture` object itself.
    pub fn aliases_source(&self) -> bool {
        self.aliases_source
    }

    /// Process-local object identity of the view's `MTLTexture`.
    ///
    /// Exposed so the hardware identity gate can prove two handles resolve to
    /// one object; never used on the frame path.
    #[doc(hidden)]
    pub fn object_identity(&self) -> usize {
        self.texture.as_raw() as usize
    }

    pub(crate) fn raw(&self) -> objc::Id {
        self.texture.as_raw()
    }

    pub(crate) fn into_object(self) -> ObjcObject {
        self.texture
    }
}

/// Why a second `MTLTexture` object exists for one registered handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextureObjectOrigin {
    /// `newTextureWithDescriptor` for the handle itself.
    Creation,
    /// `newTextureViewWithPixelFormat` over a sub-range or another format.
    View,
}

/// One distinct host `MTLTexture` object created for a registered handle.
#[derive(Debug, Clone, Copy)]
struct TextureObjectRecord {
    texture: usize,
}

#[derive(Debug)]
struct TextureObjectRegistration {
    ordinal: u64,
    handles: Vec<u64>,
}

/// Bounded host object identity census.
///
/// The contract is one `MTLTexture` object per guest allocation (the kind-8
/// handle): a duplicate registration widens the stored usage and a full-resource
/// same-format RTV is aliased to the base object. A real sub-range or
/// different-format view is a second object and is counted as a conflict, never
/// silently aliased. Bounded so a long boot cannot grow it without limit.
#[derive(Debug, Default)]
struct TextureObjectCensus {
    per_handle: HashMap<u64, Vec<TextureObjectRecord>>,
    /// Registration ordinal of every object the registry created, so two
    /// objects that share a descriptor can be ordered by when the host made
    /// them. It is evidence for a tie-break only: the present path never
    /// decides an alias from registration order alone.
    registration_order: HashMap<usize, TextureObjectRegistration>,
    dropped_orders: u64,
    next_order: u64,
    dropped_handles: u64,
    dropped_objects: u64,
    views_aliased: u64,
    conflicts: u64,
}

static TEXTURE_OBJECT_CENSUS: std::sync::Mutex<Option<TextureObjectCensus>> =
    std::sync::Mutex::new(None);

/// Handles the objects-per-allocation census remembers.
const TEXTURE_OBJECT_HANDLE_MAX: usize = 4096;
/// Distinct objects remembered per handle.
const TEXTURE_OBJECTS_PER_HANDLE_MAX: usize = 8;
/// Objects whose registration ordinal is remembered. Eight objects for each of
/// [`TEXTURE_OBJECT_HANDLE_MAX`] handles is the bound the per-handle records
/// already imply, so this cannot drop an object the census kept.
const TEXTURE_OBJECT_ORDER_MAX: usize = TEXTURE_OBJECT_HANDLE_MAX * TEXTURE_OBJECTS_PER_HANDLE_MAX;

fn with_texture_object_census<R>(f: impl FnOnce(&mut TextureObjectCensus) -> R) -> R {
    let mut guard = TEXTURE_OBJECT_CENSUS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let census = guard.get_or_insert_with(TextureObjectCensus::default);
    f(census)
}

/// Records one live `MTLTexture` object for `id`.
///
/// Recording the same pointer twice is idempotent: a retain is the same object.
/// A second pointer for one handle is a conflict, and a `View` is named as such
/// so the histogram reason can distinguish an RTV wrapper from a re-created
/// allocation. Every newly observed object also receives a monotonically
/// increasing registration ordinal.
fn note_texture_object_for(id: u64, texture: usize, origin: TextureObjectOrigin) {
    with_texture_object_census(|census| {
        if !census.per_handle.contains_key(&id) {
            if census.per_handle.len() >= TEXTURE_OBJECT_HANDLE_MAX {
                census.dropped_handles = census.dropped_handles.saturating_add(1);
                return;
            }
            census
                .per_handle
                .insert(id, vec![TextureObjectRecord { texture }]);
            note_texture_registration(census, texture, id);
            return;
        }
        let records = census
            .per_handle
            .get_mut(&id)
            .expect("handle was just checked");
        if records.iter().any(|record| record.texture == texture) {
            return;
        }
        if records.len() >= TEXTURE_OBJECTS_PER_HANDLE_MAX {
            census.dropped_objects = census.dropped_objects.saturating_add(1);
            return;
        }
        records.push(TextureObjectRecord { texture });
        note_texture_registration(census, texture, id);
        if origin == TextureObjectOrigin::View {
            census.conflicts = census.conflicts.saturating_add(1);
        }
    });
}

/// Records the reverse allocation membership and the object's first ordinal.
fn note_texture_registration(census: &mut TextureObjectCensus, texture: usize, handle: u64) {
    if let Some(registration) = census.registration_order.get_mut(&texture) {
        registration.handles.push(handle);
        return;
    }
    if census.registration_order.len() >= TEXTURE_OBJECT_ORDER_MAX {
        census.dropped_orders = census.dropped_orders.saturating_add(1);
        return;
    }
    census.registration_order.insert(texture, TextureObjectRegistration {
        ordinal: census.next_order,
        handles: vec![handle],
    });
    census.next_order = census.next_order.saturating_add(1);
}

fn registered_textures_share_handle(census: &TextureObjectCensus, left: usize, right: usize) -> bool {
    let (Some(left), Some(right)) = (
        census.registration_order.get(&left),
        census.registration_order.get(&right),
    ) else {
        return false;
    };
    left.handles.iter().any(|handle| right.handles.contains(handle))
}

/// Notes that a full-resource RTV resolved to the base object instead of a new
/// `MTLTexture` view (one object per allocation).
fn note_texture_view_aliased() {
    with_texture_object_census(|census| {
        census.views_aliased = census.views_aliased.saturating_add(1);
    });
}

/// Histogram of distinct `MTLTexture` objects per registered handle:
/// `(objects, handles)` rows sorted by object count.
///
/// A healthy process reports `(1, n)` only. A row with `objects >= 2` names an
/// identity split (a view wrapper or a handle re-created while a surface or
/// pass still used the old object).
pub fn texture_objects_per_allocation() -> Vec<(u64, u64)> {
    let guard = TEXTURE_OBJECT_CENSUS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let Some(census) = guard.as_ref() else {
        return Vec::new();
    };
    let mut histogram: HashMap<u64, u64> = HashMap::new();
    for records in census.per_handle.values() {
        let count = u64::try_from(records.len().max(1)).unwrap_or(u64::MAX);
        *histogram.entry(count).or_insert(0) += 1;
    }
    let mut rows: Vec<(u64, u64)> = histogram.into_iter().collect();
    rows.sort_unstable();
    rows
}

/// Whether both texture pointers were observed for the same registered handle.
///
/// True means one is a view (or an alias) of the other's allocation; false
/// means they are two different allocations that merely share a descriptor.
pub fn texture_objects_share_handle(left: usize, right: usize) -> bool {
    let guard = TEXTURE_OBJECT_CENSUS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let Some(census) = guard.as_ref() else {
        return false;
    };
    registered_textures_share_handle(census, left, right)
}

/// Registration ordinal of one `MTLTexture` object the registry created.
///
/// Higher means the host created the object later. It orders two objects that
/// share a descriptor; it is never the only reason to prefer one of them. An
/// object the registry never created has no ordinal, so it cannot be ordered —
/// the present path falls back to the other evidence rather than inventing one.
pub(crate) fn texture_object_registration_order(object: usize) -> Option<u64> {
    let guard = TEXTURE_OBJECT_CENSUS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    guard
        .as_ref()
        .and_then(|census| census.registration_order.get(&object).map(|registration| registration.ordinal))
}

/// Views that were resolved to the base object (one object per allocation).
pub fn texture_views_aliased() -> u64 {
    with_texture_object_census(|census| census.views_aliased)
}

/// Second objects created for one handle (view wrappers or re-creations).
pub fn texture_view_conflicts() -> u64 {
    with_texture_object_census(|census| census.conflicts)
}

/// Clears the object identity census (tests and the hardware identity gate).
///
/// Public and hidden so an integration test can start each case from a clean
/// census; the host never calls it.
#[doc(hidden)]
pub fn reset_texture_object_census() {
    with_texture_object_census(|census| *census = TextureObjectCensus::default());
}

/// Pitched bytes read back from one texture region.
///
/// `bytes_per_row` is the buffer pitch the blit used (the exact row size
/// rounded up to 256 bytes, Metal's texture-to-buffer row alignment); the
/// first `format.row_bytes(width)` bytes of every row are texture data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureRegionBytes {
    /// Bytes between the starts of consecutive rows in `bytes`.
    pub bytes_per_row: usize,
    /// `bytes_per_row * height` bytes, one pitched row per copied row.
    pub bytes: Vec<u8>,
}

/// Bounded counters that make every usage widen visible.
///
/// The guest's use code is not the allocation usage any more: a supported
/// attachment bit is allocated at creation, and a later wider request either
/// fits the live object (entry-only widen) or re-creates it with a copied
/// generation. These counters separate the two so a silent re-creation cannot
/// hide in a boot log, and a named refusal is always attributable to a class.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextureUsageTelemetry {
    /// Registrations that widened only the stored (requested) usage because the
    /// live object already carried every requested bit.
    pub widened: u64,
    /// Transactions that created a second `MTLTexture` and copied the old
    /// generation into it.
    pub recreated: u64,
    /// Texel bytes copied by those transactions, summed over every level,
    /// slice and aspect.
    pub recreate_bytes: u64,
    /// Widens refused before any command buffer because the contents could not
    /// be preserved (3D, multisampled, block-compressed) or creation failed.
    pub recreate_refused: u64,
    /// Refusals by stable class (`volume_3d`, `multisample`, ...).
    pub recreate_refusal_classes: BTreeMap<&'static str, u64>,
}

impl TextureUsageTelemetry {
    /// The counters as `telemetry.json`-shaped members (no trailing comma).
    pub fn json_fields(&self) -> String {
        let classes = self
            .recreate_refusal_classes
            .iter()
            .map(|(class, count)| format!("\"{class}\": {count}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "\"usage_widened\": {}, \"usage_recreated\": {}, \
             \"usage_recreate_bytes\": {}, \"usage_recreate_refused\": {}, \
             \"usage_recreate_refusal_classes\": {{{classes}}}",
            self.widened, self.recreated, self.recreate_bytes, self.recreate_refused
        )
    }
}

static TEXTURE_USAGE_TELEMETRY: Mutex<TextureUsageTelemetry> =
    Mutex::new(TextureUsageTelemetry {
        widened: 0,
        recreated: 0,
        recreate_bytes: 0,
        recreate_refused: 0,
        recreate_refusal_classes: BTreeMap::new(),
    });

fn update_usage_telemetry(f: impl FnOnce(&mut TextureUsageTelemetry)) {
    let mut guard = TEXTURE_USAGE_TELEMETRY
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    f(&mut guard);
}

fn note_usage_widened() {
    update_usage_telemetry(|telemetry| {
        telemetry.widened = telemetry.widened.saturating_add(1);
    });
}

fn note_usage_recreated(bytes: u64) {
    update_usage_telemetry(|telemetry| {
        telemetry.recreated = telemetry.recreated.saturating_add(1);
        telemetry.recreate_bytes = telemetry.recreate_bytes.saturating_add(bytes);
    });
}

fn note_usage_recreate_refused(class: &'static str) {
    update_usage_telemetry(|telemetry| {
        telemetry.recreate_refused = telemetry.recreate_refused.saturating_add(1);
        let count = telemetry.recreate_refusal_classes.entry(class).or_insert(0);
        *count = count.saturating_add(1);
    });
}

/// Counts and names one refused widen. Refusals are rare but must never be
/// silent: the class, the handle and the running total reach `host.log`.
fn note_refused_widen(id: u64, class: &'static str) {
    note_usage_recreate_refused(class);
    eprintln!(
        "victory-metal-host: texture_usage_recreate_refused id={id:#x} class={class} \
         refused_total={}",
        texture_usage_telemetry().recreate_refused,
    );
}

/// The process-wide usage-widen counters.
pub fn texture_usage_telemetry() -> TextureUsageTelemetry {
    let guard = TEXTURE_USAGE_TELEMETRY
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    guard.clone()
}

/// Clears the usage-widen counters (tests and a fresh session).
#[doc(hidden)]
pub fn reset_texture_usage_telemetry() {
    update_usage_telemetry(|telemetry| *telemetry = TextureUsageTelemetry::default());
}

/// One re-created texture generation retained until its contents-copy command
/// buffer completes.
struct PendingTextureGeneration {
    /// Holds the old +1 reference until the copy command buffer completes.
    #[allow(dead_code)]
    texture: ObjcObject,
    command_buffer: ObjcObject,
}

/// Upper bound on retained old generations.
///
/// A usage widen is rare (a texture is normally created with every bit it will
/// need). If this ever fills, the oldest generation is drained with a bounded
/// wait rather than leaking: the frame path itself never calls
/// `waitUntilCompleted`.
const MAX_PENDING_TEXTURE_GENERATIONS: usize = 8;

/// Host texture registry: one `MTLTexture` per caller-supplied id.
pub struct TextureRegistry {
    device: ObjcObject,
    queue: ObjcObject,
    support: FormatSupport,
    textures: HashMap<u64, TextureEntry>,
    /// Old generations kept alive until their copy command buffer completes.
    pending_generations: Vec<PendingTextureGeneration>,
}

impl TextureRegistry {
    /// Retains the transport's device and queue and starts an empty registry.
    pub fn new(transport: &DirectMetalTransport) -> Result<Self, RegistryError> {
        Ok(Self {
            device: retain(transport.device_raw())?,
            queue: retain(transport.queue_raw())?,
            support: transport.format_support(),
            textures: HashMap::new(),
            pending_generations: Vec::new(),
        })
    }

    /// Registers `id` as a real private `MTLTexture`.
    ///
    /// Duplicate ids are rejected before Metal sees the descriptor. The created
    /// object's type, pixel format, extents, mip count, sample count and array
    /// length are read back and compared with the request.
    ///
    /// # Requested versus allocated usage
    ///
    /// [`TextureEntry::desc`] keeps what the guest asked for. The live
    /// `MTLTexture` is allocated with [`TextureEntry::effective_usage`], which
    /// adds `MTLTextureUsageRenderTarget` whenever the shape can be attached.
    /// C70 measured why this is not optional: a live boot created an RGBA8
    /// texture from a UAV-first registration (`0x13` = pixel-format view,
    /// shader read, shader write) and the title's *first* render pass aborted in
    /// `_MTLDebugValidateRenderPassDescriptorAndTrackAttachments:370` because
    /// colorAttachment[0] did not have `MTLTextureUsageRenderTarget` (`0x04`).
    /// Metal's `MTLTexture.usage` is immutable, so the bit must be present at
    /// creation; the host's descriptor bookkeeping cannot supply it later.
    ///
    /// # A later wider registration
    ///
    /// Re-registering the same handle and geometry unions the *requested* use.
    /// If the live object already carries every bit, only the entry changes.
    /// Otherwise the texture is re-created transactionally at the same geometry
    /// with the widened usage, every level/slice/aspect is copied on the
    /// registry queue, the old object is retained until that copy's command
    /// buffer completes, and only then does the entry point at the new object.
    /// A widen whose contents cannot be preserved (3D, multisampled,
    /// block-compressed) is a named refusal *before* any encoder exists, and the
    /// entry is left untouched. A different geometry or format stays a named
    /// [`RegistryError::DuplicateTexture`] conflict.
    pub fn register(&mut self, id: u64, desc: TextureDesc) -> Result<(), RegistryError> {
        self.retire_completed_generations();
        if id == 0 {
            return Err(RegistryError::InvalidDesc("texture id 0 is reserved"));
        }
        desc.validate()?;
        let mut entry_only = None;
        let mut widen = None;
        if let Some(existing) = self.textures.get(&id) {
            if !existing.desc.same_geometry(&desc) {
                return Err(RegistryError::DuplicateTexture(id));
            }
            let requested = existing.desc.usage.union(desc.usage);
            let mut widened = desc.clone();
            widened.usage = requested;
            let wanted = effective_allocation_usage(&widened);
            if existing.effective_usage.contains_usage(wanted) {
                entry_only = Some(requested);
            } else {
                widen = Some((widened, wanted));
            }
        }
        if let Some(requested) = entry_only {
            if let Some(entry) = self.textures.get_mut(&id)
                && entry.desc.usage != requested
            {
                entry.desc.usage = requested;
                note_usage_widened();
            }
            return Ok(());
        }
        if let Some((widened, wanted)) = widen {
            return self.recreate_texture(id, widened, wanted);
        }
        if self.textures.contains_key(&id) {
            return Ok(());
        }

        let effective = effective_allocation_usage(&desc);
        let texture = self.create_texture_object(&desc, effective)?;
        note_texture_object_for(id, texture.as_raw() as usize, TextureObjectOrigin::Creation);
        let raw = texture.as_raw();
        self.textures.insert(
            id,
            TextureEntry {
                texture,
                desc,
                effective_usage: effective,
                external_writes: ExternalWriteCounter::default(),
            },
        );
        // A freshly allocated object starts undefined even when its address was
        // previously recorded as written by an older, freed texture.
        crate::macos::render::state_trace::forget_attachment(raw);
        Ok(())
    }

    /// Releases the texture registered under `id`.
    pub fn destroy(&mut self, id: u64) -> Result<(), RegistryError> {
        self.retire_completed_generations();
        let entry = self
            .textures
            .remove(&id)
            .ok_or(RegistryError::UnknownTexture(id))?;
        crate::macos::render::state_trace::forget_attachment(entry.raw());
        Ok(())
    }

    /// Creates one `MTLTexture` and proves its live attributes and usage.
    fn create_texture_object(
        &self,
        desc: &TextureDesc,
        usage: TextureUsage,
    ) -> Result<ObjcObject, RegistryError> {
        let _pool = AutoreleasePool::new();
        let mut allocation = desc.clone();
        allocation.usage = usage;
        let descriptor = new_texture_descriptor(&allocation, self.support)?;
        let raw = unsafe {
            objc::msg_send_id_1(
                self.device.as_raw(),
                objc::sel(c"newTextureWithDescriptor:"),
                descriptor.as_raw(),
            )
        };
        let texture = ObjcObject::from_retained(raw).ok_or_else(|| {
            RegistryError::Metal(MetalError::InternalError(
                "MTLDevice.newTextureWithDescriptor returned null".to_string(),
            ))
        })?;
        verify_texture_attributes(&texture, &allocation, self.support)?;
        verify_texture_usage(&texture, usage)?;
        Ok(texture)
    }

    /// Transactional re-creation for a wider use the live object cannot take.
    ///
    /// Every refusal happens before a new `MTLTexture` or command buffer
    /// exists, so the existing entry stays usable. On success the new object is
    /// installed and the old one is retained by
    /// [`Self::pending_generations`] until the copy completes.
    fn recreate_texture(
        &mut self,
        id: u64,
        requested: TextureDesc,
        wanted: TextureUsage,
    ) -> Result<(), RegistryError> {
        let capability = attachment_capability(&requested);
        if !capability.is_supported()
            && (requested.usage.render_target || requested.usage.depth_stencil)
        {
            note_refused_widen(id, capability.class());
            return Err(RegistryError::Unsupported(
                "this texture shape cannot be allocated as an attachment",
            ));
        }
        if matches!(requested.dimension, TextureDimension::D3) {
            note_refused_widen(id, "volume_3d");
            return Err(RegistryError::Unsupported(
                "a 3D texture cannot preserve its contents across a usage widen here",
            ));
        }
        if requested.sample_count > 1 {
            note_refused_widen(id, "multisample");
            return Err(RegistryError::Unsupported(
                "a multisampled texture cannot preserve its contents across a usage widen",
            ));
        }
        if requested.format.is_block_compressed() {
            note_refused_widen(id, "block_compressed");
            return Err(RegistryError::Unsupported(
                "a block-compressed texture cannot preserve its contents across a usage widen",
            ));
        }

        let old_entry = self
            .textures
            .remove(&id)
            .ok_or(RegistryError::UnknownTexture(id))?;
        let old_raw = old_entry.texture.as_raw();
        let new_texture = match self.create_texture_object(&requested, wanted) {
            Ok(texture) => texture,
            Err(error) => {
                note_refused_widen(id, "creation_failed");
                self.textures.insert(id, old_entry);
                return Err(error);
            }
        };
        let new_raw = new_texture.as_raw();
        let (bytes, command_buffer) =
            match self.copy_texture_generation(old_raw, new_raw, &requested) {
                Ok(copy) => copy,
                Err(error) => {
                    note_refused_widen(id, "copy_failed");
                    self.textures.insert(id, old_entry);
                    return Err(error);
                }
            };

        note_texture_object_for(id, new_raw as usize, TextureObjectOrigin::Creation);
        // The old object's recorded state does not describe the new allocation,
        // and the new allocation starts undefined even at a reused address.
        crate::macos::render::state_trace::forget_attachment(old_raw);
        crate::macos::render::state_trace::forget_attachment(new_raw);
        self.pending_generations.push(PendingTextureGeneration {
            texture: old_entry.texture,
            command_buffer,
        });
        self.textures.insert(
            id,
            TextureEntry {
                texture: new_texture,
                desc: requested,
                effective_usage: wanted,
                external_writes: old_entry.external_writes,
            },
        );
        note_usage_recreated(bytes);
        eprintln!(
            "victory-metal-host: texture_usage_recreated id={id:#x} bytes={bytes} \
             recreate_bytes_total={} recreated_total={}",
            texture_usage_telemetry().recreate_bytes,
            texture_usage_telemetry().recreated,
        );
        Ok(())
    }

    /// Copies every mip level and array slice of one generation into another.
    ///
    /// The command buffer is committed on the registry queue, which is the
    /// transport's own queue: producers that committed earlier run before the
    /// copy, and consumers committed later run after it. The returned command
    /// buffer is retained so the old generation can stay alive until it
    /// completes without a CPU-blocking `waitUntilCompleted` on the frame path.
    fn copy_texture_generation(
        &self,
        source: objc::Id,
        destination: objc::Id,
        desc: &TextureDesc,
    ) -> Result<(u64, ObjcObject), RegistryError> {
        let _pool = AutoreleasePool::new();
        let command_buffer =
            self.new_command_buffer(crate::macos::gpu_fault::SiteKind::Blit, 0)?;
        // SAFETY: `command_buffer` is a live, uncommitted command buffer.
        let encoder = unsafe { objc::msg_send_id_0(command_buffer, objc::sel(c"blitCommandEncoder")) };
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "blitCommandEncoder returned null".to_string(),
            )));
        }
        let mut bytes = 0u64;
        for level in 0..desc.mip_levels {
            let width = (desc.width >> level).max(1);
            let height = (desc.height >> level).max(1);
            let texels = u64::from(width) * u64::from(height);
            let level_bytes = texture_texel_bytes(desc.format).map_or(0, |texel| texels * texel);
            for slice in 0..desc.array_layers {
                // SAFETY: source and destination share the descriptor's
                // geometry; the box is the whole level of one slice.
                unsafe {
                    copy_texture_to_texture(
                        encoder,
                        source,
                        slice as usize,
                        level as usize,
                        destination,
                        slice as usize,
                        level as usize,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize {
                            width: width as usize,
                            height: height as usize,
                            depth: 1,
                        },
                    );
                }
                bytes = bytes.saturating_add(level_bytes);
            }
        }
        // SAFETY: the encoder is live and every copy has been recorded.
        unsafe {
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(command_buffer, objc::sel(c"commit"));
        }
        let retained = unsafe { objc::msg_send_id_0(command_buffer, objc::sel(c"retain")) };
        let command_buffer = ObjcObject::from_retained(retained).ok_or_else(|| {
            RegistryError::Metal(MetalError::InternalError(
                "texture recreation command buffer retain returned null".to_string(),
            ))
        })?;
        Ok((bytes, command_buffer))
    }

    /// Drops old generations whose copy command buffer has finished.
    fn retire_completed_generations(&mut self) {
        self.pending_generations.retain(|pending| {
            let status = unsafe {
                objc::msg_send_usize_0(pending.command_buffer.as_raw(), objc::sel(c"status"))
            };
            status != MTL_COMMAND_BUFFER_STATUS_COMPLETED && status != MTL_COMMAND_BUFFER_STATUS_ERROR
        });
        while self.pending_generations.len() >= MAX_PENDING_TEXTURE_GENERATIONS {
            let oldest = self.pending_generations.remove(0);
            let _ = wait_for_completion(
                oldest.command_buffer.as_raw(),
                "texture recreation retention",
            );
        }
    }

    /// Borrows the entry registered under `id`.
    pub fn get(&self, id: u64) -> Option<&TextureEntry> {
        self.textures.get(&id)
    }

    /// Number of live textures.
    pub fn len(&self) -> usize {
        self.textures.len()
    }

    /// Whether the registry holds no textures.
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }

    /// Raw retained `MTLTexture` for `id` (crate-internal consumers only).
    pub(crate) fn raw(&self, id: u64) -> Option<objc::Id> {
        self.get(id).map(TextureEntry::raw)
    }

    /// Creates a typed view over `subresource` of the texture registered at `id`.
    ///
    /// The kind must match the usage flags the texture was registered with and
    /// the range must fit the source mip chain and array layers. Every failure
    /// is reported before `newTextureViewWithPixelFormat:` is called.
    pub fn create_view(
        &self,
        id: u64,
        kind: TextureViewKind,
        subresource: TextureSubresource,
    ) -> Result<TextureView, RegistryError> {
        let format = self
            .get(id)
            .ok_or(RegistryError::UnknownTexture(id))?
            .desc
            .format;
        self.create_view_as(id, kind, subresource, format)
    }

    /// Creates a typed view of `format` over `subresource` of texture `id`.
    ///
    /// A typeless source texture may be viewed with any format of its
    /// element-size family (a combined depth/stencil source may expose its
    /// depth or stencil plane); a typed source only accepts its own format or
    /// its sRGB pair. The view is created with
    /// `newTextureViewWithPixelFormat:` before any caller can bind it.
    pub fn create_view_as(
        &self,
        id: u64,
        kind: TextureViewKind,
        subresource: TextureSubresource,
        format: TextureFormat,
    ) -> Result<TextureView, RegistryError> {
        let entry = self.get(id).ok_or(RegistryError::UnknownTexture(id))?;
        let plan = ViewPlan::resolve_as(&entry.desc, kind, subresource, format, self.support)?;
        // A full-resource, same-format RTV is not a distinct texture: it names
        // exactly the registered object. Returning the base `MTLTexture` keeps
        // the present surface, the pass target and the copy destination one
        // object per guest allocation, so a draw into the RTV lands directly on
        // the texture the present path samples. A sub-range or different-format
        // view is a genuine second object and stays one (counted as a conflict).
        let full_resource = subresource.base_mip_level == 0
            && subresource.mip_level_count == entry.desc.mip_levels
            && subresource.base_array_layer == 0
            && subresource.array_layer_count == entry.desc.array_layers;
        if kind == TextureViewKind::Rtv && full_resource && format == entry.desc.format {
            let texture = retain(entry.raw())?;
            note_texture_view_aliased();
            return Ok(TextureView {
                texture,
                source_id: id,
                kind,
                format,
                subresource,
                aliases_source: true,
            });
        }
        let _pool = AutoreleasePool::new();
        let raw = unsafe { new_texture_view(entry.raw(), plan) };
        let texture = ObjcObject::from_retained(raw).ok_or_else(|| {
            RegistryError::Metal(MetalError::InternalError(format!(
                "newTextureViewWithPixelFormat returned null for texture {id}"
            )))
        })?;
        note_texture_object_for(id, texture.as_raw() as usize, TextureObjectOrigin::View);
        Ok(TextureView {
            texture,
            source_id: id,
            kind,
            format,
            subresource,
            aliases_source: false,
        })
    }

    /// Clears a colour view with a render pass and waits for completion.
    ///
    /// This is a host-side diagnostic that proves the registered texture and
    /// its RTV view are real Metal objects; it is never part of the frame path.
    pub fn clear_color(&self, view: &TextureView, color: [f64; 4]) -> Result<(), RegistryError> {
        if view.kind != TextureViewKind::Rtv {
            return Err(RegistryError::Unsupported(
                "clear_color requires an RTV view",
            ));
        }
        let _pool = AutoreleasePool::new();
        let descriptor = new_render_pass_descriptor(view, color)?;
        let cb = self.new_command_buffer(crate::macos::gpu_fault::SiteKind::Render, 0)?;
        let encoder = crate::macos::gpu_fault::begin_render_encoder(cb, descriptor, 0, 0);
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "renderCommandEncoderWithDescriptor: returned null".to_string(),
            )));
        }
        unsafe {
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
        }
        wait_for_completion(cb, "texture clear")
    }

    /// Reads a level-0, slice-0 RGBA8/BGRA8 view back through a blit.
    ///
    /// The returned texels are in the texture's byte order: `[r, g, b, a]` for
    /// RGBA8 and `[b, g, r, a]` for BGRA8. The view must start at mip 0,
    /// layer 0 and cover one mip and one slice.
    pub fn read_view_rgba8(&self, view: &TextureView) -> Result<Vec<[u8; 4]>, RegistryError> {
        if !view.format.is_rgba8_storage() {
            return Err(RegistryError::Unsupported(
                "readback requires an RGBA8 or BGRA8 view",
            ));
        }
        if view.subresource.base_mip_level != 0
            || view.subresource.mip_level_count != 1
            || view.subresource.base_array_layer != 0
            || view.subresource.array_layer_count != 1
        {
            return Err(RegistryError::Unsupported(
                "readback requires mip 0 of array layer 0",
            ));
        }
        let entry = self
            .get(view.source_id)
            .ok_or(RegistryError::UnknownTexture(view.source_id))?;
        let width = entry.desc.width as usize;
        let height = entry.desc.height as usize;
        let bytes_per_row = width
            .checked_mul(4)
            .ok_or(RegistryError::InvalidDesc("row length overflows usize"))?;
        let len = bytes_per_row
            .checked_mul(height)
            .ok_or(RegistryError::InvalidDesc("texture length overflows usize"))?;

        let _pool = AutoreleasePool::new();
        let buffer_raw = unsafe { objc::msg_send_new_buffer(self.device.as_raw(), len, 0) };
        let buffer = ObjcObject::from_retained(buffer_raw).ok_or_else(|| {
            RegistryError::Metal(MetalError::InternalError(
                "readback MTLBuffer allocation returned null".to_string(),
            ))
        })?;
        let cb = self.new_command_buffer(crate::macos::gpu_fault::SiteKind::Blit, 0)?;
        let encoder = crate::macos::gpu_fault::begin_blit_encoder(cb, 0, 0);
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "blitCommandEncoder returned null".to_string(),
            )));
        }
        unsafe {
            copy_texture_to_buffer(
                encoder,
                view.raw(),
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize {
                    width,
                    height,
                    depth: 1,
                },
                buffer.as_raw(),
                0,
                bytes_per_row,
            );
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
        }
        wait_for_completion(cb, "texture readback")?;

        let contents = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) };
        if contents.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "readback buffer has no CPU-visible contents".to_string(),
            )));
        }
        let bytes = unsafe { std::slice::from_raw_parts(contents.cast::<u8>(), len) };
        Ok(bytes
            .chunks_exact(4)
            .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
            .collect())
    }

    /// Uploads host bytes into one subresource through the ADR-069 upload seam.
    ///
    /// `bytes` is host memory staged into a shared buffer; the live texture's
    /// format decides the exact row size, so a depth or unknown format is
    /// refused before a command buffer exists. The call encodes one pitched
    /// `copyFromBuffer:...toTexture:...`, commits it and waits, so the pixels
    /// are visible to the next command buffer on this queue.
    ///
    /// A 3D texture addresses its depth slice with `origin[2]` and
    /// `subresource` layer 0, exactly as Metal's blit selector does.
    pub fn upload_texture_region(
        &self,
        id: u64,
        subresource: TextureSubresource,
        bytes: &[u8],
        bytes_per_row: usize,
        origin: [u32; 3],
        size: [u32; 3],
    ) -> Result<(), RegistryError> {
        let reference = self.single_subresource(id, subresource)?;
        let _pool = AutoreleasePool::new();
        let cb = self.new_command_buffer(crate::macos::gpu_fault::SiteKind::Blit, 0)?;
        // SAFETY: `cb` is a live uncommitted command buffer.
        let encoder = crate::macos::gpu_fault::begin_blit_encoder(cb, 0, 0);
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "blitCommandEncoder returned null".to_string(),
            )));
        }
        let result = crate::macos::blit::upload_texture_bytes(
            encoder,
            reference.texture,
            reference,
            bytes,
            bytes_per_row,
            origin.map(|value| value as usize),
            size.map(|value| value as usize),
        );
        // SAFETY: `encoder` is the live blit encoder opened above; `cb` is
        // uncommitted. A refusal still closes the encoder so the command
        // buffer is never submitted with an open encoder.
        unsafe {
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
        }
        result.map_err(RegistryError::Metal)?;
        let completion = wait_for_completion(cb, "texture upload");
        if completion.is_ok()
            && let Some(entry) = self.get(id)
        {
            crate::macos::render::state_trace::note_attachment_defined(entry.raw());
        }
        completion
    }

    /// Reads one texel box of a registered texture back as pitched raw bytes.
    ///
    /// Any format with a texel byte layout is readable (RGBA8/BGRA8, RGBA16F,
    /// BC1-BC7, R10G10B10A2, ...): the blit copies raw texel bytes and never
    /// converts. [`Self::read_view_rgba8`] stays the typed 8-bit view readback.
    /// A 3D texture addresses its depth slice with `origin[2]`.
    pub fn read_texture_region(
        &self,
        id: u64,
        subresource: TextureSubresource,
        origin: [u32; 3],
        size: [u32; 3],
    ) -> Result<TextureRegionBytes, RegistryError> {
        let reference = self.single_subresource(id, subresource)?;
        let entry = self.get(id).ok_or(RegistryError::UnknownTexture(id))?;
        let desc = entry.desc();
        let extent = level_extent_of(desc, subresource.base_mip_level);
        let origin_usize = origin.map(|value| value as usize);
        let size_usize = size.map(|value| value as usize);
        for axis in 0..3 {
            let end = origin_usize[axis].checked_add(size_usize[axis]).ok_or(
                RegistryError::InvalidSubresource("readback box overflows usize"),
            )?;
            if size_usize[axis] == 0 || end > extent[axis] {
                return Err(RegistryError::InvalidSubresource(
                    "readback box exceeds the mip extent",
                ));
            }
        }
        let layout = crate::macos::blit::region_layout(desc.format, origin_usize, size_usize)
            .map_err(RegistryError::Metal)?;
        let bytes_per_row = layout.row_bytes.next_multiple_of(256);
        let len =
            bytes_per_row
                .checked_mul(size_usize[1])
                .ok_or(RegistryError::InvalidSubresource(
                    "readback byte length overflows usize",
                ))?;

        let _pool = AutoreleasePool::new();
        // SAFETY: `self.device` is a live `MTLDevice`; storage mode `0` is
        // shared and `len` is nonzero; the result is retained (+1).
        let buffer = ObjcObject::from_retained(unsafe {
            objc::msg_send_new_buffer(self.device.as_raw(), len, 0)
        })
        .ok_or_else(|| {
            RegistryError::Metal(MetalError::InternalError(
                "readback MTLBuffer allocation returned null".to_string(),
            ))
        })?;
        let cb = self.new_command_buffer(crate::macos::gpu_fault::SiteKind::Blit, 0)?;
        // SAFETY: `cb` is a live uncommitted command buffer.
        let encoder = crate::macos::gpu_fault::begin_blit_encoder(cb, 0, 0);
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "blitCommandEncoder returned null".to_string(),
            )));
        }
        // A 3D texture uses origin.z for the depth slice and slice 0; every
        // other dimension uses the array-layer index for slice 0.
        let source_slice = if desc.dimension == TextureDimension::D3 {
            0
        } else {
            reference.slice
        };
        // SAFETY: `encoder` is a live blit encoder, the texture is registry-held,
        // and the source box and destination pitch were checked above.
        unsafe {
            copy_texture_to_buffer(
                encoder,
                reference.texture,
                source_slice,
                reference.level,
                MTLOrigin {
                    x: origin_usize[0],
                    y: origin_usize[1],
                    z: origin_usize[2],
                },
                MTLSize {
                    width: size_usize[0],
                    height: size_usize[1],
                    depth: size_usize[2],
                },
                buffer.as_raw(),
                0,
                bytes_per_row,
            );
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
        }
        wait_for_completion(cb, "texture readback")?;

        // SAFETY: the buffer is shared; `contents` is valid for `len` bytes.
        let contents = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) };
        if contents.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "readback buffer has no CPU-visible contents".to_string(),
            )));
        }
        // SAFETY: `contents` points to `len` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(contents.cast::<u8>(), len) };
        Ok(TextureRegionBytes {
            bytes_per_row,
            bytes: bytes.to_vec(),
        })
    }

    /// Copies one texel box between two registered textures
    /// (`copyFromTexture:...toTexture:...`).
    ///
    /// Both subresources must be one mip of one layer and both textures must
    /// share one pixel format, which Metal's texture-to-texture blit requires.
    /// Every box is checked against the live geometry before the selector.
    pub fn copy_region(
        &self,
        source: (u64, TextureSubresource),
        source_origin: [u32; 3],
        destination: (u64, TextureSubresource),
        destination_origin: [u32; 3],
        size: [u32; 3],
    ) -> Result<(), RegistryError> {
        let source_ref = self.single_subresource(source.0, source.1)?;
        let destination_ref = self.single_subresource(destination.0, destination.1)?;
        let source_format = self
            .get(source.0)
            .ok_or(RegistryError::UnknownTexture(source.0))?
            .desc()
            .format;
        let destination_format = self
            .get(destination.0)
            .ok_or(RegistryError::UnknownTexture(destination.0))?
            .desc()
            .format;
        if source_format != destination_format {
            return Err(RegistryError::Unsupported(
                "a texture copy requires matching pixel formats",
            ));
        }
        let region = crate::macos::blit::TextureRegion {
            source: source_ref,
            source_origin: source_origin.map(|value| value as usize),
            destination: destination_ref,
            destination_origin: destination_origin.map(|value| value as usize),
            size: size.map(|value| value as usize),
        };
        region.validate().map_err(RegistryError::Metal)?;

        let _pool = AutoreleasePool::new();
        let cb = self.new_command_buffer(crate::macos::gpu_fault::SiteKind::Blit, 0)?;
        // SAFETY: `cb` is a live uncommitted command buffer.
        let encoder = crate::macos::gpu_fault::begin_blit_encoder(cb, 0, 0);
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "blitCommandEncoder returned null".to_string(),
            )));
        }
        let result = crate::macos::blit::copy_texture_region(encoder, &region);
        // SAFETY: `encoder` is the live blit encoder opened above; `cb` is
        // uncommitted. A refusal still closes the encoder.
        unsafe {
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
        }
        result.map_err(RegistryError::Metal)?;
        let completion = wait_for_completion(cb, "texture region copy");
        if completion.is_ok()
            && let Some(entry) = self.get(destination.0)
        {
            crate::macos::render::state_trace::note_attachment_defined(entry.raw());
        }
        completion
    }

    /// Notes that `id`'s contents may have been written in guest RAM (ADR-069).
    ///
    /// No GPU work and no descriptor change: this is the bookkeeping the device
    /// path raises when a registered texture's guest bytes are non-zero, before
    /// it resolves them to the upload seam.
    #[allow(dead_code)] // Wave 21B wires the device path to this accessor.
    pub(crate) fn note_external_write(&mut self, id: u64) -> Result<u64, RegistryError> {
        let entry = self
            .textures
            .get_mut(&id)
            .ok_or(RegistryError::UnknownTexture(id))?;
        Ok(entry.note_external_write())
    }

    /// Possible guest-RAM writes noted for `id`, saturating at `u64::MAX`.
    pub fn external_write_count(&self, id: u64) -> Option<u64> {
        self.get(id).map(TextureEntry::external_write_count)
    }

    /// Resolves one mip of one array layer of a registered texture.
    fn single_subresource(
        &self,
        id: u64,
        subresource: TextureSubresource,
    ) -> Result<crate::macos::blit::TextureSubresourceRef, RegistryError> {
        if subresource.mip_level_count != 1 || subresource.array_layer_count != 1 {
            return Err(RegistryError::InvalidSubresource(
                "one mip level of one array layer is addressed",
            ));
        }
        let entry = self.get(id).ok_or(RegistryError::UnknownTexture(id))?;
        if subresource.base_mip_level >= entry.desc.mip_levels {
            return Err(RegistryError::InvalidSubresource(
                "mip level is out of range",
            ));
        }
        if subresource.base_array_layer >= entry.desc.array_layers {
            return Err(RegistryError::InvalidSubresource(
                "array layer is out of range",
            ));
        }
        Ok(crate::macos::blit::TextureSubresourceRef {
            texture: entry.raw(),
            slice: subresource.base_array_layer as usize,
            level: subresource.base_mip_level as usize,
        })
    }

    fn new_command_buffer(
        &self,
        kind: crate::macos::gpu_fault::SiteKind,
        index: usize,
    ) -> Result<objc::Id, RegistryError> {
        let cb = crate::macos::gpu_fault::create_command_buffer(
            self.queue.as_raw(),
            "transport",
            kind,
            index,
            0,
        );
        if cb.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "MTLCommandQueue.commandBuffer returned null".to_string(),
            )));
        }
        Ok(cb)
    }
}

/// Pipeline stage of a registered pipeline state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineStage {
    /// Vertex/fragment render pipeline.
    Graphics,
    /// Mesh/object/fragment render pipeline.
    Mesh,
    /// Compute kernel.
    Compute,
}

impl PipelineStage {
    /// Stable one-byte encoding used by [`PipelineKey`] and [`PipelineState`].
    pub const fn code(self) -> u8 {
        match self {
            Self::Graphics => 0,
            Self::Mesh => 1,
            Self::Compute => 2,
        }
    }

    /// Stable name used by diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Mesh => "mesh",
            Self::Compute => "compute",
        }
    }

    /// Decodes a stable one-byte stage code.
    pub const fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Graphics,
            1 => Self::Mesh,
            2 => Self::Compute,
            _ => return None,
        })
    }
}

/// The role one shader function plays in a registered pipeline.
///
/// A version 2 registration carries one library per stage, so the registry
/// resolves every function in its own library instead of assuming one metallib
/// holds both render stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FunctionRole {
    /// Vertex function of a graphics pipeline.
    Vertex,
    /// Fragment (pixel) function of a graphics or mesh pipeline.
    Fragment,
    /// Mesh function of a mesh pipeline.
    Mesh,
    /// Object function of a mesh pipeline that declares an object stage.
    Object,
    /// Kernel function of a compute pipeline.
    Kernel,
}

impl FunctionRole {
    /// Stable one-byte encoding used by [`PipelineKey::from_stages`].
    pub const fn code(self) -> u8 {
        match self {
            Self::Vertex => 0,
            Self::Fragment => 1,
            Self::Mesh => 2,
            Self::Object => 3,
            Self::Kernel => 4,
        }
    }

    /// Stage name used by entry-point and library diagnostics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "pixel",
            Self::Mesh => "mesh",
            Self::Object => "object",
            Self::Kernel => "compute",
        }
    }

    /// The `MTLFunctionType` this role must declare.
    const fn mtl_function_type(self) -> usize {
        match self {
            Self::Vertex => MTL_FUNCTION_TYPE_VERTEX,
            Self::Fragment => MTL_FUNCTION_TYPE_FRAGMENT,
            Self::Mesh => MTL_FUNCTION_TYPE_MESH,
            Self::Object => MTL_FUNCTION_TYPE_OBJECT,
            Self::Kernel => MTL_FUNCTION_TYPE_KERNEL,
        }
    }
}

/// One shader function and the `.metallib` that contains it.
///
/// The version 2 wire frame names one ticket (one library file) per stage, so a
/// pipeline may be built from distinct libraries. Nothing here concatenates
/// them or requires them to be equal.
#[derive(Debug, Clone, Copy)]
pub struct StageLibrary<'a> {
    /// Role this function plays in the pipeline.
    pub role: FunctionRole,
    /// The stage's own metallib bytes.
    pub metallib: &'a [u8],
    /// Entry point resolved inside `metallib`.
    pub entry: &'a str,
}

/// Content-addressed pipeline key.
///
/// The key retains the canonical byte encoding as well as the BLAKE3 digest, so
/// registry lookups compare exact bytes and never trust the digest alone.
///
/// Cycle 73: the canonical bytes are shared behind an [`Arc`], and [`Hash`]
/// hashes only the stored 32-byte digest. The registry maps are consulted while
/// the device state lock is held; the old derived `Hash` hashed the whole
/// canonical blob (one library per stage, up to ~160 KB in the live world load)
/// on every lookup and insert, extending that critical section. Equality still
/// compares the exact canonical bytes, so a digest collision can bucket two
/// different pipelines together but `Eq` always separates them — the digest is
/// never trusted alone.
#[derive(Debug, Clone)]
pub struct PipelineKey {
    canonical: Arc<[u8]>,
    digest: [u8; 32],
}

impl PartialEq for PipelineKey {
    fn eq(&self, other: &Self) -> bool {
        // The digest is a cheap first comparison; the exact bytes decide.
        self.digest == other.digest && self.canonical == other.canonical
    }
}

impl Eq for PipelineKey {}

impl std::hash::Hash for PipelineKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // The BLAKE3 digest over the canonical bytes is already stored, so a
        // map operation hashes 32 bytes instead of the whole pipeline blob.
        // Equal keys always carry equal digests, so this stays consistent with
        // `PartialEq`; unequal keys that share a digest still compare their
        // exact canonical bytes in `Eq`.
        std::hash::Hash::hash(&self.digest, state);
    }
}

impl PipelineKey {
    /// Hashes the length-prefixed canonical encoding of every pipeline input.
    pub fn from_parts(metallib: &[u8], entry: &str, stage: PipelineStage, state: &[u8]) -> Self {
        let mut canonical = Vec::with_capacity(64 + metallib.len() + entry.len() + state.len());
        canonical.extend_from_slice(b"VPSO");
        canonical.extend_from_slice(&1u16.to_le_bytes());
        canonical.push(stage.code());
        push_length_prefixed(&mut canonical, metallib);
        push_length_prefixed(&mut canonical, entry.as_bytes());
        push_length_prefixed(&mut canonical, state);
        let digest = *blake3::hash(&canonical).as_bytes();
        Self {
            canonical: canonical.into(),
            digest,
        }
    }

    /// Exact canonical bytes hashed by [`Self::digest`].
    pub fn canonical_bytes(&self) -> &[u8] {
        &self.canonical
    }

    /// Hashes one library per stage.
    ///
    /// Unlike [`Self::from_parts`], every stage's role, metallib and entry
    /// point participate, so a changed pixel library is a different key even
    /// when the vertex library is unchanged. Stages are ordered by role before
    /// hashing, so the same stage set listed in another order maps to the same
    /// object.
    pub fn from_stages(stages: &[StageLibrary<'_>], stage: PipelineStage, state: &[u8]) -> Self {
        let mut ordered: Vec<&StageLibrary<'_>> = stages.iter().collect();
        ordered.sort_by_key(|entry| entry.role.code());
        let mut canonical = Vec::with_capacity(
            32 + state.len()
                + ordered
                    .iter()
                    .map(|entry| entry.metallib.len() + entry.entry.len() + 9)
                    .sum::<usize>(),
        );
        canonical.extend_from_slice(b"VPS2");
        canonical.extend_from_slice(&2u16.to_le_bytes());
        canonical.push(stage.code());
        canonical.push(u8::try_from(ordered.len()).expect("stage count exceeds u8"));
        for entry in ordered {
            canonical.push(entry.role.code());
            push_length_prefixed(&mut canonical, entry.metallib);
            push_length_prefixed(&mut canonical, entry.entry.as_bytes());
        }
        push_length_prefixed(&mut canonical, state);
        let digest = *blake3::hash(&canonical).as_bytes();
        Self {
            canonical: canonical.into(),
            digest,
        }
    }

    /// Whether this key is exactly the single-library encoding of these inputs.
    ///
    /// Cycle 73: the registration path validates the caller's key before using
    /// it. Re-deriving the key with [`Self::from_stages`]/[`Self::from_parts`]
    /// re-allocated and re-hashed every stage blob *under the device state
    /// lock*; this walk compares the stored canonical bytes in place and never
    /// hashes or allocates the blob. It is exact: a key built by the
    /// constructors is accepted iff its canonical bytes are the same encoding.
    pub(crate) fn matches_parts(
        &self,
        metallib: &[u8],
        entry: &str,
        stage: PipelineStage,
        state: &[u8],
    ) -> bool {
        let canonical = &self.canonical;
        let mut cursor = 0usize;
        if !take_part(canonical, &mut cursor, b"VPSO") {
            return false;
        }
        if !take_part(canonical, &mut cursor, &1u16.to_le_bytes()) {
            return false;
        }
        if !take_part(canonical, &mut cursor, &[stage.code()]) {
            return false;
        }
        if !take_length_prefixed(canonical, &mut cursor, metallib) {
            return false;
        }
        if !take_length_prefixed(canonical, &mut cursor, entry.as_bytes()) {
            return false;
        }
        take_length_prefixed(canonical, &mut cursor, state) && cursor == canonical.len()
    }

    /// Whether this key is exactly the one-library-per-stage encoding of these
    /// inputs; see [`Self::matches_parts`].
    pub(crate) fn matches_stages(
        &self,
        stages: &[StageLibrary<'_>],
        stage: PipelineStage,
        state: &[u8],
    ) -> bool {
        let mut ordered: Vec<&StageLibrary<'_>> = stages.iter().collect();
        ordered.sort_by_key(|entry| entry.role.code());
        let canonical = &self.canonical;
        let mut cursor = 0usize;
        if !take_part(canonical, &mut cursor, b"VPS2") {
            return false;
        }
        if !take_part(canonical, &mut cursor, &2u16.to_le_bytes()) {
            return false;
        }
        if !take_part(canonical, &mut cursor, &[stage.code()]) {
            return false;
        }
        let Ok(count) = u8::try_from(ordered.len()) else {
            return false;
        };
        if !take_part(canonical, &mut cursor, &[count]) {
            return false;
        }
        for entry in ordered {
            if !take_part(canonical, &mut cursor, &[entry.role.code()]) {
                return false;
            }
            if !take_length_prefixed(canonical, &mut cursor, entry.metallib) {
                return false;
            }
            if !take_length_prefixed(canonical, &mut cursor, entry.entry.as_bytes()) {
                return false;
            }
        }
        take_length_prefixed(canonical, &mut cursor, state) && cursor == canonical.len()
    }

    /// BLAKE3 digest of the canonical bytes.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Lowercase hexadecimal digest.
    pub fn digest_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.digest {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }
}

/// Takes `expected` from `canonical` at `*cursor`, advancing only on a match.
fn take_part(canonical: &[u8], cursor: &mut usize, expected: &[u8]) -> bool {
    let end = match cursor.checked_add(expected.len()) {
        Some(end) => end,
        None => return false,
    };
    if canonical.get(*cursor..end) != Some(expected) {
        return false;
    }
    *cursor = end;
    true
}

/// Takes a `u32` little-endian length and then exactly that many bytes.
fn take_length_prefixed(canonical: &[u8], cursor: &mut usize, expected: &[u8]) -> bool {
    let length_end = match cursor.checked_add(4) {
        Some(end) => end,
        None => return false,
    };
    let Some(length) = canonical.get(*cursor..length_end) else {
        return false;
    };
    let length = u32::from_le_bytes([length[0], length[1], length[2], length[3]]) as usize;
    if length != expected.len() {
        return false;
    }
    *cursor = length_end;
    take_part(canonical, cursor, expected)
}

fn push_length_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("pipeline key part exceeds u32");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Encoded graphics/mesh pipeline state carried in the `state` blob.
///
/// Compute pipelines treat their `state` bytes as opaque; graphics and mesh
/// pipelines decode them with [`Self::decode`]. The encoding starts with
/// `VPS1` or `VPS2` and is length-checked, so a malformed blob is rejected
/// before Metal sees a descriptor.
///
/// A `VPS1` blob carries only the attachment/entry/mesh shape; it decodes with
/// every render-state field `None`, exactly the state a pipeline had before
/// `VPS2`. A `VPS2` blob appends the D3D12 render state in a fixed order:
/// per-attachment blend, depth/stencil and rasterizer. The render-state enums
/// are the D3D12-valued wire enums, so the guest and the host share one
/// mapping (`victory-gpu/src/native_metal/state.rs`).
///
/// D3D12 logic-op blending and depth bounds have no Metal equivalent and are
/// not encoded; the arithmetic blend path and the encoder-side depth state keep
/// their Cycle 06 behaviour. Depth/stencil and rasterizer values are encoded so
/// they change the content key; only blend is baked into the pipeline
/// descriptor here (see the module note for the pipeline/encoder split).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PipelineState {
    /// Colour attachment formats in slot order (`0..=8`).
    pub color_formats: Vec<TextureFormat>,
    /// Optional depth/stencil attachment format.
    pub depth_format: Option<TextureFormat>,
    /// Fragment entry point (required for graphics and mesh).
    pub fragment_entry: Option<String>,
    /// Object entry point (mesh only).
    pub object_entry: Option<String>,
    /// Per-draw mesh threadgroup dimensions: the `threadsPerMeshThreadgroup`
    /// a `DispatchMesh` uses. This is the *draw* size, never the descriptor's
    /// `maxTotalThreadsPerMeshThreadgroup` (the shader's own declaration is the
    /// authority for that maximum).
    pub mesh_threadgroup: [u32; 3],
    /// Per-draw object threadgroup dimensions (mesh only), likewise a draw
    /// size, never a descriptor maximum.
    pub object_threadgroup: [u32; 3],
    /// `payloadMemoryLength` (mesh only).
    pub payload_memory_length: u32,
    /// `maxTotalThreadgroupsPerMeshGrid`, `0` for the descriptor default.
    pub max_total_threadgroups_per_mesh_grid: u32,
    /// Per-attachment blend state baked into the render pipeline descriptor.
    pub blend: Option<BlendState>,
    /// Depth/stencil comparison state carried in the content key.
    pub depth_stencil: Option<DepthStencilState>,
    /// Rasterizer state carried in the content key (cycle 06 encoder state).
    pub rasterizer: Option<RasterizerState>,
    /// Metal vertex layout appended after the state encoding.
    ///
    /// Most state blobs do not carry one: a graphics pipeline whose vertex
    /// function reads no `[[attribute(n)]]` input needs no descriptor. A
    /// version 3 host translation appends a chunk derived from the vertex
    /// stage's DXIL `ISG1` signature, and the descriptor is set from it before
    /// the pipeline state is created.
    pub vertex_layout: Option<VertexLayout>,
    /// The `VMPP` clip-position provenance a guest carried for this graphics
    /// pipeline, or `None` when the blob had no such tail.
    ///
    /// The chunk is the producer's statement from the lowering pass that wrote
    /// the DXIL; the host publishes it and never re-derives it.
    pub position_provenance: Option<PositionProvenance>,
}

/// Magic of the compute threadgroup chunk a compute `PipelineState` carries.
///
/// A compute `PipelineState` used to be opaque/empty. The chunk is appended to
/// the state bytes (and therefore participates in the content key) so a
/// registered compute pipeline records the `[numthreads]` its translated DXIL
/// declared. Absent bytes keep the historical meaning: the size is unknown.
pub const COMPUTE_THREADGROUP_MAGIC: [u8; 4] = *b"VCTG";
/// Version byte of [`COMPUTE_THREADGROUP_MAGIC`]'s chunk.
pub const COMPUTE_THREADGROUP_VERSION: u8 = 1;
/// Exact byte length of the compute threadgroup chunk.
pub const COMPUTE_THREADGROUP_LEN: usize = 11;

/// Encodes the compute threadgroup size as the state chunk a compute pipeline
/// registers with.
///
/// `[0, 0, 0]` (an unknown size) encodes as an empty blob so a state with no
/// discoverable `numthreads` keeps the historical empty compute state.
pub fn encode_compute_threadgroup_state(threadgroup: [u32; 3]) -> Vec<u8> {
    if threadgroup.iter().any(|&dimension| dimension == 0) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(COMPUTE_THREADGROUP_LEN);
    out.extend_from_slice(&COMPUTE_THREADGROUP_MAGIC);
    out.push(COMPUTE_THREADGROUP_VERSION);
    for value in threadgroup {
        out.extend_from_slice(
            &u16::try_from(value)
                .expect("compute threadgroup dimension exceeds u16")
                .to_le_bytes(),
        );
    }
    out
}

/// Decodes the compute threadgroup chunk from a compute state blob.
///
/// * empty state: `Ok(None)` (no size was recorded);
/// * a state that is not this chunk: `Ok(None)`, preserving the historical
///   opaque meaning of compute state bytes;
/// * a state that starts with the chunk magic but is truncated, has another
///   version, or declares a zero dimension: a named
///   [`RegistryError::InvalidState`], never a guessed size.
pub fn compute_threadgroup_from_state(state: &[u8]) -> Result<Option<[u32; 3]>, RegistryError> {
    if state.is_empty() {
        return Ok(None);
    }
    if state.len() < COMPUTE_THREADGROUP_MAGIC.len()
        || state[..COMPUTE_THREADGROUP_MAGIC.len()] != COMPUTE_THREADGROUP_MAGIC
    {
        return Ok(None);
    }
    if state.len() != COMPUTE_THREADGROUP_LEN {
        return Err(RegistryError::InvalidState(
            "compute threadgroup record has the wrong length",
        ));
    }
    if state[COMPUTE_THREADGROUP_MAGIC.len()] != COMPUTE_THREADGROUP_VERSION {
        return Err(RegistryError::InvalidState(
            "compute threadgroup record has an unknown version",
        ));
    }
    let mut dimensions = [0u32; 3];
    for (index, value) in dimensions.iter_mut().enumerate() {
        let at = COMPUTE_THREADGROUP_MAGIC.len() + 1 + 2 * index;
        *value = u32::from(u16::from_le_bytes(
            state[at..at + 2].try_into().expect("two bytes"),
        ));
    }
    if dimensions.iter().any(|&dimension| dimension == 0) {
        return Err(RegistryError::InvalidState(
            "compute threadgroup record declares a zero dimension",
        ));
    }
    Ok(Some(dimensions))
}

/// Magic that starts the clip-position provenance chunk appended to a graphics
/// pipeline state blob.
///
/// The chunk is an append-only tail: a blob without it keeps its historical
/// meaning, and a blob whose trailing bytes are not this chunk is still
/// rejected exactly as before.
pub const POSITION_PROVENANCE_MAGIC: [u8; 4] = *b"VMPP";
/// Version byte of [`POSITION_PROVENANCE_MAGIC`]. Any other value is a named
/// refusal, never a guess.
pub const POSITION_PROVENANCE_VERSION: u8 = 1;
/// Exact byte length of the chunk (`4` magic, `1` version, `1` flags,
/// four channel tags and one written mask).
pub const POSITION_PROVENANCE_LEN: usize = 11;

/// Flag bit: the vertex program exports a clip position (`exp pos0`).
pub const POSITION_PROVENANCE_POS0_EXPORTED: u8 = 1 << 0;
/// Flag bit: the vertex program reads a root CBV.
pub const POSITION_PROVENANCE_READS_ROOT_CBV: u8 = 1 << 1;
/// Flag bit: the vertex program reads title memory at a computed address.
pub const POSITION_PROVENANCE_READS_MEMORY_SPACE: u8 = 1 << 2;
/// Flag bit: the vertex program declares stage-in (`ISG1`) inputs.
pub const POSITION_PROVENANCE_READS_STAGE_IN: u8 = 1 << 3;
/// Flag bit: the vertex program reads the vertex id / vertex-buffer index.
pub const POSITION_PROVENANCE_READS_VERTEX_ID: u8 = 1 << 4;
/// Flag bit: at least one channel tag is [`PositionChannelSource::Unsourced`].
///
/// Redundant with the tags, so the decoder derives the answer from them and
/// never publishes a flag that disagrees with the row it accompanies.
pub const POSITION_PROVENANCE_ANY_UNSOURCED: u8 = 1 << 5;
/// Every flag bit this version defines.
pub const POSITION_PROVENANCE_KNOWN_FLAGS: u8 =
    POSITION_PROVENANCE_POS0_EXPORTED | POSITION_PROVENANCE_READS_ROOT_CBV
        | POSITION_PROVENANCE_READS_MEMORY_SPACE | POSITION_PROVENANCE_READS_STAGE_IN
        | POSITION_PROVENANCE_READS_VERTEX_ID | POSITION_PROVENANCE_ANY_UNSOURCED;
/// Highest channel tag code this version defines.
pub const POSITION_CHANNEL_SOURCE_MAX_CODE: u8 = 4;

/// Where one channel of a translated vertex program's clip position comes from.
///
/// The tags are the producer's statement from the same lowering pass that wrote
/// the DXIL. They are never re-derived on the host from the DXIL a receiver
/// holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionChannelSource {
    /// The program computes the channel, or its stage-in element supplies it.
    Program,
    /// The fetched format supplies no value for it: the input assembler fills
    /// `0.0`.
    DefaultZero,
    /// The input assembler fills `1.0` (the fourth channel's fill).
    DefaultOne,
    /// Nothing supplies it and no fill applies.
    Unsourced,
    /// The program exports no clip position; only legal when `pos0_exported` is
    /// clear, and then all four channels carry this tag.
    Absent,
}

impl PositionChannelSource {
    /// Stable one-byte wire code.
    pub const fn code(self) -> u8 {
        match self {
            Self::Program => 0,
            Self::DefaultZero => 1,
            Self::DefaultOne => 2,
            Self::Unsourced => 3,
            Self::Absent => 4,
        }
    }

    /// Wire code, or `None` for a code this version does not define.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Program),
            1 => Some(Self::DefaultZero),
            2 => Some(Self::DefaultOne),
            3 => Some(Self::Unsourced),
            4 => Some(Self::Absent),
            _ => None,
        }
    }

    /// Fixed word telemetry publishes for this tag.
    pub const fn word(self) -> &'static str {
        match self {
            Self::Program => "program",
            Self::DefaultZero => "default_zero",
            Self::DefaultOne => "default_one",
            Self::Unsourced => "unsourced",
            Self::Absent => "absent",
        }
    }

    /// Whether the input assembler fills this channel.
    pub const fn is_default(self) -> bool {
        matches!(self, Self::DefaultZero | Self::DefaultOne)
    }
}

/// The `VMPP` clip-position provenance chunk of one graphics pipeline.
///
/// Every field is an enum tag or a boolean: no register value, shader byte,
/// path or title identifier can appear here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionProvenance {
    /// The vertex program exports a clip position at all.
    pub pos0_exported: bool,
    /// The vertex program reads a root CBV.
    pub reads_root_cbv: bool,
    /// The vertex program reads title memory at a computed address.
    pub reads_memory_space: bool,
    /// The vertex program declares stage-in (`ISG1`) inputs.
    pub reads_stage_in: bool,
    /// The vertex program reads the vertex id / vertex-buffer index.
    pub reads_vertex_id: bool,
    /// Per channel `(x, y, z, w)`, the source tag.
    pub channels: [PositionChannelSource; 4],
    /// Bit *n* set means the translated program itself writes that channel.
    pub written_mask: u8,
}

impl PositionProvenance {
    /// Whether any channel is [`PositionChannelSource::Unsourced`].
    ///
    /// Derived from the tags so the published row can never contradict itself.
    pub fn any_unsourced(&self) -> bool {
        self.channels
            .iter()
            .any(|channel| *channel == PositionChannelSource::Unsourced)
    }

    /// Flag byte this struct encodes to (reserved bits always clear).
    pub fn flags(&self) -> u8 {
        let mut flags = 0u8;
        if self.pos0_exported {
            flags |= POSITION_PROVENANCE_POS0_EXPORTED;
        }
        if self.reads_root_cbv {
            flags |= POSITION_PROVENANCE_READS_ROOT_CBV;
        }
        if self.reads_memory_space {
            flags |= POSITION_PROVENANCE_READS_MEMORY_SPACE;
        }
        if self.reads_stage_in {
            flags |= POSITION_PROVENANCE_READS_STAGE_IN;
        }
        if self.reads_vertex_id {
            flags |= POSITION_PROVENANCE_READS_VERTEX_ID;
        }
        if self.any_unsourced() {
            flags |= POSITION_PROVENANCE_ANY_UNSOURCED;
        }
        flags
    }

    /// Encodes the chunk, including its magic and version.
    pub fn encode(&self) -> [u8; POSITION_PROVENANCE_LEN] {
        let mut out = [0u8; POSITION_PROVENANCE_LEN];
        out[..4].copy_from_slice(&POSITION_PROVENANCE_MAGIC);
        out[4] = POSITION_PROVENANCE_VERSION;
        out[5] = self.flags();
        for (index, channel) in self.channels.iter().enumerate() {
            out[6 + index] = channel.code();
        }
        out[10] = self.written_mask & 0x0F;
        out
    }

    /// Decodes one complete chunk.
    ///
    /// * a chunk of the wrong length: a named [`RegistryError::InvalidState`];
    /// * another magic or version: a named refusal, never a guess;
    /// * an unknown channel tag, an `absent` channel beside an exported
    ///   position, or an `absent` set that is not the whole position: a named
    ///   refusal.
    pub fn decode(bytes: &[u8]) -> Result<Self, RegistryError> {
        if bytes.len() != POSITION_PROVENANCE_LEN {
            return Err(RegistryError::InvalidState(
                "clip-position provenance record has the wrong length",
            ));
        }
        if bytes[..4] != POSITION_PROVENANCE_MAGIC {
            return Err(RegistryError::InvalidState(
                "clip-position provenance record has a bad magic",
            ));
        }
        if bytes[4] != POSITION_PROVENANCE_VERSION {
            return Err(RegistryError::InvalidState(
                "clip-position provenance record has an unknown version",
            ));
        }
        // Bits 6 and 7 are reserved: written zero, ignored by readers.
        let flags = bytes[5] & POSITION_PROVENANCE_KNOWN_FLAGS;
        let mut channels = [PositionChannelSource::Program; 4];
        for (index, channel) in channels.iter_mut().enumerate() {
            *channel = PositionChannelSource::from_code(bytes[6 + index]).ok_or(
                RegistryError::InvalidState("clip-position provenance channel tag is unknown"),
            )?;
        }
        let pos0_exported = flags & POSITION_PROVENANCE_POS0_EXPORTED != 0;
        let absent = channels
            .iter()
            .filter(|channel| **channel == PositionChannelSource::Absent)
            .count();
        if absent != 0 && (pos0_exported || absent != channels.len()) {
            return Err(RegistryError::InvalidState(
                "clip-position provenance marks an exported position absent",
            ));
        }
        let written_mask = bytes[10];
        if written_mask & 0xF0 != 0 {
            return Err(RegistryError::InvalidState(
                "clip-position provenance written mask names a channel beyond w",
            ));
        }
        Ok(Self {
            pos0_exported,
            reads_root_cbv: flags & POSITION_PROVENANCE_READS_ROOT_CBV != 0,
            reads_memory_space: flags & POSITION_PROVENANCE_READS_MEMORY_SPACE != 0,
            reads_stage_in: flags & POSITION_PROVENANCE_READS_STAGE_IN != 0,
            reads_vertex_id: flags & POSITION_PROVENANCE_READS_VERTEX_ID != 0,
            channels,
            written_mask: written_mask & 0x0F,
        })
    }
}

/// Reads the compute stage's `[numthreads(x,y,z)]` from a DXBC container's
/// `PSV0` runtime info.
///
/// The translated container's `PSV0` runtime info version 2 carries the
/// thread-group size at bytes 36/40/44 (`NumThreadsX/Y/Z`). The container must
/// declare itself a compute shader (`PSV0` stage byte 5) and a runtime info
/// block large enough to hold all three; anything else is `None`, never a
/// guessed `[1, 1, 1]`. Graphics containers and runtime-info version 1 blobs
/// (too short) are rejected.
pub fn compute_threadgroup_from_dxil_container(container: &[u8]) -> Option<[u32; 3]> {
    let parsed = victory_shader::Container::parse(container).ok()?;
    let psv = parsed.part(victory_shader::FourCC::PSV0)?.data;
    let size = u32::from_le_bytes(psv.get(0..4)?.try_into().ok()?) as usize;
    if size < 48 {
        return None;
    }
    let info = psv.get(4..4 + size)?;
    // `PSV0` shader kind 5 is compute (`D3D12_SHADER_VERSION_TYPE_CS`).
    if info.get(24).copied() != Some(5) {
        return None;
    }
    let x = u32::from_le_bytes(info.get(36..40)?.try_into().ok()?);
    let y = u32::from_le_bytes(info.get(40..44)?.try_into().ok()?);
    let z = u32::from_le_bytes(info.get(44..48)?.try_into().ok()?);
    (x != 0 && y != 0 && z != 0).then_some([x, y, z])
}

/// Render-state section flag: a [`BlendState`] follows.
const RENDER_SECTION_BLEND: u8 = 1;
/// Render-state section flag: a [`DepthStencilState`] follows.
const RENDER_SECTION_DEPTH_STENCIL: u8 = 2;
/// Render-state section flag: a [`RasterizerState`] follows.
const RENDER_SECTION_RASTERIZER: u8 = 4;
/// Every bit the render-state section defines.
const RENDER_SECTION_KNOWN: u8 =
    RENDER_SECTION_BLEND | RENDER_SECTION_DEPTH_STENCIL | RENDER_SECTION_RASTERIZER;

impl PipelineState {
    /// Serialises this state into the versioned `state` blob.
    ///
    /// A state with no blend, depth/stencil or rasterizer field is byte-for-byte
    /// the historical `VPS1` encoding. Any render state appends a `VPS2`
    /// section in one fixed order, so the bytes (and therefore the BLAKE3 key)
    /// change whenever any encoded state changes.
    pub fn encode(&self, stage: PipelineStage) -> Vec<u8> {
        let has_render_state =
            self.blend.is_some() || self.depth_stencil.is_some() || self.rasterizer.is_some();
        let mut out = Vec::with_capacity(if has_render_state { 192 } else { 64 });
        out.extend_from_slice(if has_render_state { b"VPS2" } else { b"VPS1" });
        out.push(stage.code());
        out.push(u8::try_from(self.color_formats.len()).expect("colour format count exceeds u8"));
        for format in &self.color_formats {
            out.push(format.code());
        }
        match self.depth_format {
            Some(format) => {
                out.push(1);
                out.push(format.code());
            }
            None => out.push(0),
        }
        let fragment = self.fragment_entry.as_deref().unwrap_or("");
        let object = self.object_entry.as_deref().unwrap_or("");
        out.push(u8::from(!fragment.is_empty()) | (u8::from(!object.is_empty()) << 1));
        push_u16_string(&mut out, fragment);
        push_u16_string(&mut out, object);
        for value in self
            .mesh_threadgroup
            .iter()
            .chain(self.object_threadgroup.iter())
        {
            out.extend_from_slice(
                &u16::try_from(*value)
                    .expect("threadgroup dimension exceeds u16")
                    .to_le_bytes(),
            );
        }
        out.extend_from_slice(
            &u16::try_from(self.payload_memory_length)
                .expect("payload memory length exceeds u16")
                .to_le_bytes(),
        );
        out.extend_from_slice(&self.max_total_threadgroups_per_mesh_grid.to_le_bytes());
        if has_render_state {
            self.encode_render_state(&mut out);
        }
        if let Some(layout) = self.vertex_layout.as_ref()
            && !layout.is_empty()
        {
            layout.append_to(&mut out);
        }
        if let Some(provenance) = self.position_provenance.as_ref() {
            out.extend_from_slice(&provenance.encode());
        }
        out
    }

    /// Appends the `VPS2` render-state section.
    fn encode_render_state(&self, out: &mut Vec<u8>) {
        let mut flags = 0u8;
        if self.blend.is_some() {
            flags |= RENDER_SECTION_BLEND;
        }
        if self.depth_stencil.is_some() {
            flags |= RENDER_SECTION_DEPTH_STENCIL;
        }
        if self.rasterizer.is_some() {
            flags |= RENDER_SECTION_RASTERIZER;
        }
        out.push(flags);
        if let Some(blend) = self.blend.as_ref() {
            out.push(u8::from(blend.independent_blend));
            out.push(u8::from(blend.alpha_to_coverage));
            out.push(
                u8::try_from(blend.attachments.len()).expect("blend attachment count exceeds u8"),
            );
            for attachment in &blend.attachments {
                push_blend_attachment(out, attachment);
            }
        }
        if let Some(depth) = self.depth_stencil.as_ref() {
            out.push(u8::from(depth.depth_enable));
            out.push(u8::from(depth.depth_write));
            push_u16(out, depth.depth_func.code());
            out.push(u8::from(depth.stencil_enable));
            push_stencil_face(out, &depth.front);
            push_stencil_face(out, &depth.back);
        }
        if let Some(raster) = self.rasterizer.as_ref() {
            push_u16(out, raster.fill.code());
            push_u16(out, raster.cull.code());
            push_u16(out, raster.front_face.code());
            out.extend_from_slice(&raster.depth_bias.to_le_bytes());
            out.extend_from_slice(&raster.slope_scaled_depth_bias.to_bits().to_le_bytes());
            out.extend_from_slice(&raster.depth_bias_clamp.to_bits().to_le_bytes());
            out.push(u8::from(raster.depth_clip));
        }
    }

    /// The vertex-input contract this pipeline's draw must satisfy.
    ///
    /// Returns `Ok(())` when the pipeline installs no vertex descriptor, or
    /// when every slot the descriptor reads is bound with exactly the stride it
    /// installs. `bound` is each bound slot's `(buffer index, StrideInBytes)`
    /// in wire order.
    ///
    /// This is the hand-off the draw path uses: the descriptor is fixed when
    /// the pipeline is created, but the stride is a property of the buffer a
    /// draw binds, so only the draw can compare them. A difference is a
    /// silently corrupting fetch (Metal reads element `n` at `base + n *
    /// stride`), never an error Metal reports, so it is refused by its fixed
    /// word instead.
    pub fn vertex_input_refusal(
        &self,
        bound: &[(u8, u32)],
    ) -> Result<(), crate::macos::vertex_layout::VertexInputRefusal> {
        match self.vertex_layout.as_ref() {
            Some(layout) => layout.check_bound_strides(bound),
            None => Ok(()),
        }
    }

    /// Whether this state's vertex descriptor reads the reserved
    /// argument-buffer slot.
    ///
    /// Reports the slot index when a guest stream is routed through
    /// [`crate::macos::vertex_layout::ARGUMENT_BUFFER_VERTEX_SLOT`], so a draw
    /// path that is about to bind a stage argument buffer there can refuse
    /// instead of overwriting the stream.
    pub fn argument_buffer_slot_collision(&self) -> Option<u8> {
        let reserved = crate::macos::vertex_layout::ARGUMENT_BUFFER_VERTEX_SLOT;
        self.vertex_layout
            .as_ref()?
            .slots()
            .iter()
            .find(|slot| slot.buffer_index == reserved)
            .map(|slot| slot.buffer_index)
    }

    /// Parses a `VPS1` or `VPS2` state blob, requiring it to belong to `stage`.
    ///
    /// The stage byte is part of the encoding, so a mesh blob passed to the
    /// graphics registration path is rejected instead of silently accepted.
    pub fn decode_for(bytes: &[u8], stage: PipelineStage) -> Result<Self, RegistryError> {
        if bytes.get(4).copied() != Some(stage.code()) {
            return Err(RegistryError::InvalidState(
                "state stage does not match the pipeline stage",
            ));
        }
        Self::decode(bytes)
    }

    /// Parses a state blob and validates its bounds.
    ///
    /// `VPS1` is accepted byte-compatibly: every render-state field decodes to
    /// `None`. A truncated or malformed `VPS2` section is a typed
    /// [`RegistryError::InvalidState`], never a panic.
    pub fn decode(bytes: &[u8]) -> Result<Self, RegistryError> {
        let mut reader = BlobReader::new(bytes);
        let version = match reader.take(4)? {
            b"VPS1" => 1,
            b"VPS2" => 2,
            _ => return Err(RegistryError::InvalidState("bad magic")),
        };
        let stage = reader.u8()?;
        if PipelineStage::from_code(stage).is_none() {
            return Err(RegistryError::InvalidState("unknown stage"));
        }
        let color_count = reader.u8()? as usize;
        if color_count > 8 {
            return Err(RegistryError::InvalidState(
                "colour attachment count exceeds 8",
            ));
        }
        let mut color_formats = Vec::with_capacity(color_count);
        for _ in 0..color_count {
            color_formats.push(
                TextureFormat::from_code(reader.u8()?)
                    .ok_or(RegistryError::InvalidState("unknown colour format"))?,
            );
        }
        let depth_format = match reader.u8()? {
            0 => None,
            1 => Some(
                TextureFormat::from_code(reader.u8()?)
                    .ok_or(RegistryError::InvalidState("unknown depth format"))?,
            ),
            _ => return Err(RegistryError::InvalidState("bad depth format flag")),
        };
        let flags = reader.u8()?;
        if flags & !0b11 != 0 {
            return Err(RegistryError::InvalidState("unknown entry-point flags"));
        }
        let fragment_entry = reader.u16_string()?;
        let object_entry = reader.u16_string()?;
        let mut mesh_threadgroup = [0u32; 3];
        let mut object_threadgroup = [0u32; 3];
        for value in mesh_threadgroup.iter_mut() {
            *value = u32::from(reader.u16()?);
        }
        for value in object_threadgroup.iter_mut() {
            *value = u32::from(reader.u16()?);
        }
        let payload_memory_length = u32::from(reader.u16()?);
        let max_total_threadgroups_per_mesh_grid = reader.u32()?;
        let (blend, depth_stencil, rasterizer) = if version >= 2 {
            decode_render_state(&mut reader)?
        } else {
            (None, None, None)
        };
        // A version 3 host translation appends the vertex stage's layout after
        // the state, and a guest may append the `VMPP` clip-position provenance
        // chunk after that (or, when it installs no descriptor, directly after
        // the state). A blob without either keeps its historical meaning
        // exactly; any other trailing byte is still rejected.
        let mut remaining = reader.remaining();
        let mut vertex_layout = None;
        let mut position_provenance = None;
        while !remaining.is_empty() {
            if vertex_layout.is_none()
                && remaining.starts_with(&crate::macos::vertex_layout::VERTEX_LAYOUT_MAGIC)
            {
                let Some(len) = vertex_layout_chunk_len(remaining) else {
                    // Hand the whole tail to the layout decoder so a truncated
                    // or unknown-version chunk fails exactly as it always did.
                    return Err(match VertexLayout::decode(remaining) {
                        Ok(_) => RegistryError::InvalidState("trailing bytes"),
                        Err(VertexLayoutError::UnknownFormat(code)) => {
                            RegistryError::UnsupportedVertexFormat(code)
                        }
                        Err(error) => RegistryError::InvalidVertexLayout(error.to_string()),
                    });
                };
                match VertexLayout::decode(&remaining[..len]) {
                    Ok(layout) => vertex_layout = Some(layout),
                    Err(VertexLayoutError::UnknownFormat(code)) => {
                        return Err(RegistryError::UnsupportedVertexFormat(code));
                    }
                    Err(error) => {
                        return Err(RegistryError::InvalidVertexLayout(error.to_string()));
                    }
                }
                remaining = &remaining[len..];
                continue;
            }
            if position_provenance.is_none() && remaining.starts_with(&POSITION_PROVENANCE_MAGIC) {
                if remaining.len() < POSITION_PROVENANCE_LEN {
                    return Err(RegistryError::InvalidState(
                        "clip-position provenance record has the wrong length",
                    ));
                }
                position_provenance =
                    Some(PositionProvenance::decode(&remaining[..POSITION_PROVENANCE_LEN])?);
                remaining = &remaining[POSITION_PROVENANCE_LEN..];
                continue;
            }
            // Historical VPS1/VPS2 blobs reject every trailing byte; the only
            // trailing sections this host understands start with their own
            // magic and are accepted at most once.
            return Err(RegistryError::InvalidState("trailing bytes"));
        }
        Ok(Self {
            color_formats,
            depth_format,
            fragment_entry: (flags & 1 != 0).then_some(fragment_entry),
            object_entry: (flags & 2 != 0).then_some(object_entry),
            mesh_threadgroup,
            object_threadgroup,
            payload_memory_length,
            max_total_threadgroups_per_mesh_grid,
            blend,
            depth_stencil,
            rasterizer,
            vertex_layout,
            position_provenance,
        })
    }

    /// The clip-position provenance this blob carried, when it carried one.
    pub fn position_provenance(&self) -> Option<&PositionProvenance> {
        self.position_provenance.as_ref()
    }
}

/// Byte length of the `VMVD` chunk that starts `bytes`.
///
/// `None` means the header cannot describe a chunk (truncated header, an
/// impossible attribute/slot count, or a version this host does not know); the
/// caller then lets [`VertexLayout::decode`] produce its own typed error.
fn vertex_layout_chunk_len(bytes: &[u8]) -> Option<usize> {
    use crate::macos::vertex_layout::{
        MAX_VERTEX_ATTRIBUTES, VERTEX_ATTRIBUTE_LEN, VERTEX_LAYOUT_HEADER_LEN,
        VERTEX_LAYOUT_V2_TRAILER_LEN, VERTEX_LAYOUT_VERSION, VERTEX_LAYOUT_VERSION_1,
        VERTEX_LAYOUT_VERSION_3, VERTEX_SLOT_LEN,
    };

    if bytes.len() < VERTEX_LAYOUT_HEADER_LEN {
        return None;
    }
    let count = usize::from(bytes[5]);
    if count == 0 || count > MAX_VERTEX_ATTRIBUTES {
        return None;
    }
    let attributes_end = VERTEX_LAYOUT_HEADER_LEN + VERTEX_ATTRIBUTE_LEN * count;
    match bytes[4] {
        VERTEX_LAYOUT_VERSION_1 => Some(attributes_end),
        VERTEX_LAYOUT_VERSION | VERTEX_LAYOUT_VERSION_3 => {
            let slots_at = attributes_end;
            let slot_count = usize::from(*bytes.get(slots_at)?);
            if slot_count == 0 || slot_count > MAX_VERTEX_ATTRIBUTES {
                return None;
            }
            attributes_end
                .checked_add(VERTEX_LAYOUT_V2_TRAILER_LEN)?
                .checked_add(VERTEX_SLOT_LEN * slot_count)
        }
        _ => None,
    }
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_blend_attachment(out: &mut Vec<u8>, attachment: &BlendAttachment) {
    out.push(u8::from(attachment.enable));
    push_u16(out, attachment.src_color.code());
    push_u16(out, attachment.dst_color.code());
    push_u16(out, attachment.color_op.code());
    push_u16(out, attachment.src_alpha.code());
    push_u16(out, attachment.dst_alpha.code());
    push_u16(out, attachment.alpha_op.code());
    out.push(attachment.write_mask);
}

fn push_stencil_face(out: &mut Vec<u8>, face: &StencilFaceState) {
    push_u16(out, face.fail.code());
    push_u16(out, face.depth_fail.code());
    push_u16(out, face.pass.code());
    push_u16(out, face.func.code());
    out.push(face.read_mask);
    out.push(face.write_mask);
}

fn decode_render_state(
    reader: &mut BlobReader<'_>,
) -> Result<
    (
        Option<BlendState>,
        Option<DepthStencilState>,
        Option<RasterizerState>,
    ),
    RegistryError,
> {
    let flags = reader.u8()?;
    if flags & !RENDER_SECTION_KNOWN != 0 {
        return Err(RegistryError::InvalidState(
            "unknown render-state section flag",
        ));
    }
    let blend = if flags & RENDER_SECTION_BLEND != 0 {
        Some(decode_blend_state(reader)?)
    } else {
        None
    };
    let depth_stencil = if flags & RENDER_SECTION_DEPTH_STENCIL != 0 {
        Some(decode_depth_stencil_state(reader)?)
    } else {
        None
    };
    let rasterizer = if flags & RENDER_SECTION_RASTERIZER != 0 {
        Some(decode_rasterizer_state(reader)?)
    } else {
        None
    };
    Ok((blend, depth_stencil, rasterizer))
}

fn decode_blend_state(reader: &mut BlobReader<'_>) -> Result<BlendState, RegistryError> {
    let independent_blend = decode_bool(reader, "blend independent flag")?;
    let alpha_to_coverage = decode_bool(reader, "alpha-to-coverage flag")?;
    let count = usize::from(reader.u8()?);
    if count == 0 || count > 8 {
        return Err(RegistryError::InvalidState(
            "blend attachment count is not 1..=8",
        ));
    }
    let mut attachments = Vec::with_capacity(count);
    for _ in 0..count {
        attachments.push(BlendAttachment {
            enable: decode_bool(reader, "blend enable flag")?,
            src_color: decode_blend_factor(reader)?,
            dst_color: decode_blend_factor(reader)?,
            color_op: decode_blend_operation(reader)?,
            src_alpha: decode_blend_factor(reader)?,
            dst_alpha: decode_blend_factor(reader)?,
            alpha_op: decode_blend_operation(reader)?,
            write_mask: reader.u8()?,
        });
    }
    Ok(BlendState {
        independent_blend,
        alpha_to_coverage,
        attachments,
    })
}

fn decode_depth_stencil_state(
    reader: &mut BlobReader<'_>,
) -> Result<DepthStencilState, RegistryError> {
    let depth_enable = decode_bool(reader, "depth enable flag")?;
    let depth_write = decode_bool(reader, "depth write flag")?;
    let depth_func = decode_compare_function(reader)?;
    let stencil_enable = decode_bool(reader, "stencil enable flag")?;
    let front = decode_stencil_face(reader)?;
    let back = decode_stencil_face(reader)?;
    Ok(DepthStencilState {
        depth_enable,
        depth_write,
        depth_func,
        stencil_enable,
        front,
        back,
    })
}

fn decode_stencil_face(reader: &mut BlobReader<'_>) -> Result<StencilFaceState, RegistryError> {
    Ok(StencilFaceState {
        fail: decode_stencil_operation(reader)?,
        depth_fail: decode_stencil_operation(reader)?,
        pass: decode_stencil_operation(reader)?,
        func: decode_compare_function(reader)?,
        read_mask: reader.u8()?,
        write_mask: reader.u8()?,
    })
}

fn decode_rasterizer_state(reader: &mut BlobReader<'_>) -> Result<RasterizerState, RegistryError> {
    Ok(RasterizerState {
        fill: decode_fill_mode(reader)?,
        cull: decode_cull_mode(reader)?,
        front_face: decode_winding(reader)?,
        depth_bias: reader.u32()? as i32,
        slope_scaled_depth_bias: f32::from_bits(reader.u32()?),
        depth_bias_clamp: f32::from_bits(reader.u32()?),
        depth_clip: decode_bool(reader, "depth-clip flag")?,
    })
}

fn decode_bool(reader: &mut BlobReader<'_>, field: &'static str) -> Result<bool, RegistryError> {
    match reader.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(RegistryError::InvalidState(field)),
    }
}

fn decode_blend_factor(reader: &mut BlobReader<'_>) -> Result<BlendFactor, RegistryError> {
    BlendFactor::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown blend factor code"))
}

fn decode_blend_operation(reader: &mut BlobReader<'_>) -> Result<BlendOperation, RegistryError> {
    BlendOperation::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown blend operation code"))
}

fn decode_compare_function(reader: &mut BlobReader<'_>) -> Result<CompareFunction, RegistryError> {
    CompareFunction::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown comparison function code"))
}

fn decode_stencil_operation(
    reader: &mut BlobReader<'_>,
) -> Result<StencilOperation, RegistryError> {
    StencilOperation::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown stencil operation code"))
}

fn decode_fill_mode(reader: &mut BlobReader<'_>) -> Result<FillMode, RegistryError> {
    FillMode::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown fill mode code"))
}

fn decode_cull_mode(reader: &mut BlobReader<'_>) -> Result<CullMode, RegistryError> {
    CullMode::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown cull mode code"))
}

fn decode_winding(reader: &mut BlobReader<'_>) -> Result<FrontFaceWinding, RegistryError> {
    FrontFaceWinding::from_code(reader.u16()?)
        .map_err(|_| RegistryError::InvalidState("unknown front-face winding code"))
}

fn push_u16_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(
        &u16::try_from(text.len())
            .expect("pipeline state string exceeds u16")
            .to_le_bytes(),
    );
    out.extend_from_slice(text.as_bytes());
}

struct BlobReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> BlobReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], RegistryError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(RegistryError::InvalidState("offset overflows"))?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or(RegistryError::InvalidState("truncated blob"))?;
        self.offset = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, RegistryError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, RegistryError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, RegistryError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u16_string(&mut self) -> Result<String, RegistryError> {
        let len = self.u16()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| RegistryError::InvalidState("entry point is not UTF-8"))
    }

    fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.offset..]
    }
}

/// Handle returned by [`PipelineRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineId(pub u64);

/// A registered pipeline object and the metadata resolved from its key.
pub struct PipelineEntry {
    id: PipelineId,
    key: PipelineKey,
    stage: PipelineStage,
    /// The Metal-visible (canonical) content identity. Two entries may share
    /// this object while keeping distinct raw keys, so the guest identity is
    /// the raw [`PipelineKey`] and the compile identity is this digest.
    canonical: [u8; 32],
    object: Arc<ObjcObject>,
    depth_only: Option<Arc<DepthOnlyPipeline>>,
    /// The pixel-less PSO's variant for a pass that binds colour attachments.
    /// `None` for a colour pipeline and for a depth-only state that declares no
    /// colour format.
    colour_pass: Option<Arc<ColourPassPipeline>>,
    /// Variants of a colour pipeline compiled for a pass whose attachment
    /// formats differ from the declared ones only within a shader output class
    /// (Cycle 76). `None` for compute and pixel-less pipelines.
    formats: Option<Arc<FormatVariants>>,
    state: PipelineState,
    raw_state: Vec<u8>,
    reuse_count: u64,
    /// Compute `[numthreads(x,y,z)]` decoded from the pipeline's state chunk.
    compute_threadgroup: Option<[u32; 3]>,
    /// `MTLRenderPipelineDescriptor.rasterSampleCount` this object was created
    /// from, read back from the descriptor rather than assumed.
    ///
    /// `0` for compute pipelines, which have no rasterizer. A render pipeline
    /// created without an explicit sample count reports Metal's default `1`.
    raster_sample_count: u32,
}

impl PipelineEntry {
    /// Registry id.
    pub fn id(&self) -> PipelineId {
        self.id
    }

    /// Content key this object was created for.
    pub fn key(&self) -> &PipelineKey {
        &self.key
    }

    /// Metal-visible (compile) identity shared with an entry registered under a
    /// different raw key.
    pub fn canonical_digest(&self) -> [u8; 32] {
        self.canonical
    }

    /// Pipeline stage.
    pub fn stage(&self) -> PipelineStage {
        self.stage
    }

    /// Parsed state (defaults for compute).
    pub fn state(&self) -> &PipelineState {
        &self.state
    }

    /// Exact caller state bytes hashed into the key.
    pub fn raw_state(&self) -> &[u8] {
        &self.raw_state
    }

    /// How many later registrations reused this object.
    pub fn reuse_count(&self) -> u64 {
        self.reuse_count
    }

    /// The compute `[numthreads(x,y,z)]` this pipeline declared, when its
    /// translated container's `PSV0` carried one.
    pub fn compute_threadgroup(&self) -> Option<[u32; 3]> {
        self.compute_threadgroup
    }

    /// `MTLRenderPipelineDescriptor.rasterSampleCount` the object was created
    /// from; `0` for a compute pipeline.
    ///
    /// This is the sample count a render pass must offer for the pipeline to
    /// rasterize at all. It is read from the descriptor that produced the
    /// state, so a future descriptor change publishes its real value here.
    pub fn raster_sample_count(&self) -> u32 {
        self.raster_sample_count
    }

    /// The lazily compiled depth-only variant handle, when this pipeline
    /// declares one. Held as an `Arc` so a submission pre-pass can compile it
    /// without borrowing the registry entry across a released state lock.
    pub(crate) fn depth_only_variant(&self) -> Option<Arc<DepthOnlyPipeline>> {
        self.depth_only.clone()
    }

    /// The lazily compiled colour-pass variant handle, when this pipeline
    /// declares one. Same `Arc` contract as [`Self::depth_only_variant`].
    pub(crate) fn colour_pass_variant(&self) -> Option<Arc<ColourPassPipeline>> {
        self.colour_pass.clone()
    }

    /// The colour-format variant cache, when this pipeline may serve one.
    pub(crate) fn format_variants(&self) -> Option<Arc<FormatVariants>> {
        self.formats.clone()
    }

    pub(crate) fn depth_only_raw(&self, device: objc::Id) -> Option<objc::Id> {
        self.depth_only.as_ref()?.raw(device)
    }

    /// Raw state of the pixel-less pipeline's colour-pass variant.
    ///
    /// The variant declares the state's colour formats and a fragment function
    /// that produces no colour output, with every attachment's write mask
    /// cleared. It is what lets a D3D12 PSO with no pixel shader draw into a
    /// pass whose RTVs the guest bound, without writing any of them.
    pub(crate) fn colour_pass_raw(&self, device: objc::Id) -> Option<objc::Id> {
        self.colour_pass.as_ref()?.raw(device)
    }

    /// Raw state of this colour pipeline compiled for `pass_formats`, the
    /// pass's actual colour attachment formats (Metal pixel-format numbers).
    ///
    /// D3D12 hardware stores what the render target's own format says and
    /// converts the shader's export to it; Metal instead requires the pipeline
    /// to name the attachment formats exactly. A variant is built only when
    /// every attachment keeps its shader output class (float, unsigned or
    /// signed integer) and both formats are colour-renderable, so the variant
    /// is the same program writing the same values through the conversion the
    /// pass's texture defines. Anything else returns `None` and the pair keeps
    /// its named refusal.
    pub(crate) fn colour_formats_raw(
        &self,
        device: objc::Id,
        declared: &[u32],
        pass_formats: &[u32],
    ) -> Option<objc::Id> {
        let variants = self.formats.as_ref()?;
        variants.get(device, declared, pass_formats)
    }

    /// Raw `MTLComputePipelineState`/`MTLRenderPipelineState` handle.
    pub(crate) fn raw(&self) -> objc::Id {
        self.object.as_raw()
    }
}

/// Content-hashed pipeline registry.
pub struct PipelineRegistry {
    device: ObjcObject,
    queue: ObjcObject,
    pipelines: HashMap<PipelineKey, PipelineEntry>,
    by_id: HashMap<u64, PipelineKey>,
    /// Canonical digest -> one representative raw key. Every entry under the
    /// same canonical digest shares the representative's Metal object.
    canonical_entries: HashMap<[u8; 32], PipelineKey>,
    next_id: u64,
    created: u64,
    reused: u64,
    canonical_reused: u64,
}

impl PipelineRegistry {
    /// Retains the transport's device and queue and starts an empty registry.
    pub fn new(transport: &DirectMetalTransport) -> Result<Self, RegistryError> {
        Ok(Self {
            device: retain(transport.device_raw())?,
            queue: retain(transport.queue_raw())?,
            pipelines: HashMap::new(),
            by_id: HashMap::new(),
            canonical_entries: HashMap::new(),
            next_id: 1,
            created: 0,
            reused: 0,
            canonical_reused: 0,
        })
    }

    /// Registers (or reuses) a compute pipeline from metallib bytes.
    ///
    /// `state` is opaque for compute; it still participates in the key so two
    /// callers that disagree about compute state never share a pipeline.
    pub fn register_compute(
        &mut self,
        key: PipelineKey,
        metallib: &[u8],
        entry: &str,
        state: &[u8],
    ) -> Result<PipelineId, RegistryError> {
        let compute_threadgroup = compute_threadgroup_from_state(state)?;
        self.register(
            key,
            metallib,
            entry,
            state,
            PipelineStage::Compute,
            PipelineState::default(),
            compute_threadgroup,
        )
    }

    /// Registers (or reuses) a graphics pipeline from metallib bytes.
    ///
    /// `entry` is the vertex function; the fragment function, colour formats
    /// and optional depth format come from the [`PipelineState`] blob.
    pub fn register_graphics(
        &mut self,
        key: PipelineKey,
        metallib: &[u8],
        entry: &str,
        state: &[u8],
    ) -> Result<PipelineId, RegistryError> {
        let parsed = PipelineState::decode_for(state, PipelineStage::Graphics)?;
        require_entries(&parsed, PipelineStage::Graphics)?;
        self.register(
            key,
            metallib,
            entry,
            state,
            PipelineStage::Graphics,
            parsed,
            None,
        )
    }

    /// Registers (or reuses) a mesh pipeline from metallib bytes.
    ///
    /// `entry` is the mesh function; the fragment/object entries and budgets
    /// come from the [`PipelineState`] blob. The library may contain both the
    /// mesh and fragment functions.
    pub fn register_mesh(
        &mut self,
        key: PipelineKey,
        metallib: &[u8],
        entry: &str,
        state: &[u8],
    ) -> Result<PipelineId, RegistryError> {
        let parsed = PipelineState::decode_for(state, PipelineStage::Mesh)?;
        require_entries(&parsed, PipelineStage::Mesh)?;
        self.register(
            key,
            metallib,
            entry,
            state,
            PipelineStage::Mesh,
            parsed,
            None,
        )
    }

    /// Registers (or reuses) a graphics pipeline from one library per stage.
    ///
    /// `stages` must carry exactly the vertex and fragment functions, each with
    /// its own metallib and entry point; the fragment entry must be the one the
    /// [`PipelineState`] blob names. Every function is resolved in its own
    /// library, then one `MTLRenderPipelineState` is created from them.
    pub fn register_graphics_stages(
        &mut self,
        key: PipelineKey,
        stages: &[StageLibrary<'_>],
        state: &[u8],
    ) -> Result<PipelineId, RegistryError> {
        self.register_stages(key, stages, state, PipelineStage::Graphics)
    }

    /// Registers or reuses a mesh pipeline with one library per supplied stage.
    pub fn register_mesh_stages(
        &mut self,
        key: PipelineKey,
        stages: &[StageLibrary<'_>],
        state: &[u8],
    ) -> Result<PipelineId, RegistryError> {
        self.register_stages(key, stages, state, PipelineStage::Mesh)
    }

    /// Registers or reuses a compute pipeline from its kernel library.
    pub fn register_compute_stages(
        &mut self,
        key: PipelineKey,
        stages: &[StageLibrary<'_>],
        state: &[u8],
    ) -> Result<PipelineId, RegistryError> {
        self.register_stages(key, stages, state, PipelineStage::Compute)
    }

    fn register_stages(
        &mut self,
        key: PipelineKey,
        stages: &[StageLibrary<'_>],
        state: &[u8],
        stage: PipelineStage,
    ) -> Result<PipelineId, RegistryError> {
        let layout = StagedPipelineLayout::validate(stages, state, stage)?;
        if !key.matches_stages(stages, stage, state) {
            return Err(RegistryError::KeyMismatch);
        }
        // An exact raw-key hit already carries its canonical digest, so the
        // (metallib-hashing) canonical digest is only built on a miss.
        if let Some(id) = self.reuse_by_key(&key) {
            return Ok(id);
        }
        let canonical = layout.canonical_digest(stages);
        if let Some(id) = self.reuse_canonical_staged(&canonical, key.clone(), &layout, state) {
            return Ok(id);
        }
        let compiled = layout.compile(self.device.as_raw(), key, stages, state, canonical)?;
        Ok(self.insert_entry(compiled))
    }

    /// Reuses an exact raw key without recomputing its canonical digest.
    pub(crate) fn reuse_by_key(&mut self, key: &PipelineKey) -> Option<PipelineId> {
        let _registry =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Registry);
        let canonical = self.pipelines.get(key)?.canonical;
        self.reuse_with(key, canonical)
    }

    /// Reuses the exact raw key, counting the registration in the census.
    pub(crate) fn reuse_with(
        &mut self,
        key: &PipelineKey,
        canonical: [u8; 32],
    ) -> Option<PipelineId> {
        let existing = self.pipelines.get_mut(key)?;
        existing.reuse_count += 1;
        self.reused += 1;
        let id = existing.id;
        let stage = existing.stage;
        crate::pipeline_census::note(
            stage.code(),
            key.digest(),
            canonical,
            crate::pipeline_census::Outcome::ReusedByKey,
            false,
        );
        Some(id)
    }

    /// Reuses an already-compiled object when the *Metal-visible* content
    /// matches even though the raw key differs. The new raw key still gets its
    /// own id and entry; only the `MTL*PipelineState` object is shared.
    pub(crate) fn reuse_canonical_staged(
        &mut self,
        canonical: &[u8; 32],
        key: PipelineKey,
        layout: &StagedPipelineLayout,
        state: &[u8],
    ) -> Option<PipelineId> {
        let _registry =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Registry);
        self.reuse_canonical_common(
            canonical,
            key,
            layout.stage,
            layout.parsed.clone(),
            state,
            layout.compute_threadgroup,
        )
    }

    fn reuse_canonical_common(
        &mut self,
        canonical: &[u8; 32],
        key: PipelineKey,
        stage: PipelineStage,
        parsed: PipelineState,
        state: &[u8],
        compute_threadgroup: Option<[u32; 3]>,
    ) -> Option<PipelineId> {
        let representative = self.canonical_entries.get(canonical)?.clone();
        let (object, depth_only, colour_pass, formats, raster_sample_count, state_matches) = {
            let entry = self.pipelines.get(&representative)?;
            (
                entry.object.clone(),
                entry.depth_only.clone(),
                entry.colour_pass.clone(),
                entry.formats.clone(),
                entry.raster_sample_count,
                entry.raw_state == state,
            )
        };
        let id = PipelineId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.canonical_reused += 1;
        let raw_digest = key.digest();
        self.by_id.insert(id.0, key.clone());
        self.pipelines.insert(
            key.clone(),
            PipelineEntry {
                id,
                key,
                stage,
                canonical: *canonical,
                object,
                depth_only,
                colour_pass,
                formats,
                state: parsed,
                raw_state: state.to_vec(),
                reuse_count: 0,
                compute_threadgroup,
                raster_sample_count,
            },
        );
        crate::pipeline_census::note(
            stage.code(),
            raw_digest,
            *canonical,
            crate::pipeline_census::Outcome::CanonicalReuse,
            stage == PipelineStage::Compute && !state_matches,
        );
        Some(id)
    }

    fn register(
        &mut self,
        key: PipelineKey,
        metallib: &[u8],
        entry: &str,
        state: &[u8],
        stage: PipelineStage,
        parsed_state: PipelineState,
        compute_threadgroup: Option<[u32; 3]>,
    ) -> Result<PipelineId, RegistryError> {
        if entry.is_empty() {
            return Err(RegistryError::EntryPointNotFound(String::new()));
        }
        if !key.matches_parts(metallib, entry, stage, state) {
            return Err(RegistryError::KeyMismatch);
        }
        if let Some(id) = self.reuse_by_key(&key) {
            return Ok(id);
        }
        let canonical = canonical_single(stage, metallib, entry, &parsed_state);
        if let Some(id) = self.reuse_canonical_common(
            &canonical,
            key.clone(),
            stage,
            parsed_state.clone(),
            state,
            compute_threadgroup,
        ) {
            return Ok(id);
        }

        let _pool = AutoreleasePool::new();
        // The single-metallib path is a whole compile too: one admission for
        // the library load, the function lookups and the creation.
        let _compile = admit_compile(stage.as_str())?;
        let (object, depth_only, colour_pass, formats, raster_sample_count) = match stage {
            PipelineStage::Compute => (
                create_compute_pso(self.device.as_raw(), canonical, metallib, entry)?,
                None,
                None,
                None,
                0,
            ),
            PipelineStage::Graphics => {
                let built = create_graphics_pso(
                    self.device.as_raw(),
                    canonical,
                    metallib,
                    entry,
                    &parsed_state,
                )?;
                (
                    built.object,
                    built.depth_only,
                    built.colour_pass,
                    built.formats,
                    built.raster_sample_count,
                )
            }
            PipelineStage::Mesh => {
                let built =
                    create_mesh_pso(self.device.as_raw(), canonical, metallib, entry, &parsed_state)?;
                (
                    built.object,
                    built.depth_only,
                    built.colour_pass,
                    built.formats,
                    built.raster_sample_count,
                )
            }
        };

        Ok(self.insert_pipeline(
            key,
            stage,
            canonical,
            object,
            depth_only,
            colour_pass,
            formats,
            parsed_state,
            state,
            compute_threadgroup,
            raster_sample_count,
        ))
    }

    /// Records one created object under its content key.
    #[allow(clippy::too_many_arguments)]
    fn insert_pipeline(
        &mut self,
        key: PipelineKey,
        stage: PipelineStage,
        canonical: [u8; 32],
        object: ObjcObject,
        depth_only: Option<Arc<DepthOnlyPipeline>>,
        colour_pass: Option<Arc<ColourPassPipeline>>,
        formats: Option<Arc<FormatVariants>>,
        parsed_state: PipelineState,
        state: &[u8],
        compute_threadgroup: Option<[u32; 3]>,
        raster_sample_count: u32,
    ) -> PipelineId {
        self.insert_entry(PipelineEntry {
            id: PipelineId(0),
            key,
            stage,
            canonical,
            object: Arc::new(object),
            depth_only,
            colour_pass,
            formats,
            state: parsed_state,
            raw_state: state.to_vec(),
            reuse_count: 0,
            compute_threadgroup,
            raster_sample_count,
        })
    }

    pub(crate) fn insert_entry(&mut self, mut entry: PipelineEntry) -> PipelineId {
        let _registry =
            crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Registry);
        let id = PipelineId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.created += 1;
        entry.id = id;
        self.canonical_entries
            .entry(entry.canonical)
            .or_insert_with(|| entry.key.clone());
        let raw_digest = entry.key.digest();
        let stage = entry.stage;
        let canonical = entry.canonical;
        self.by_id.insert(id.0, entry.key.clone());
        self.pipelines.insert(entry.key.clone(), entry);
        crate::pipeline_census::note(
            stage.code(),
            raw_digest,
            canonical,
            crate::pipeline_census::Outcome::Created,
            false,
        );
        id
    }

    /// Borrows the pipeline registered under `id`.
    pub fn get(&self, id: PipelineId) -> Option<&PipelineEntry> {
        self.by_id
            .get(&id.0)
            .and_then(|key| self.pipelines.get(key))
    }

    /// Borrows the pipeline registered under a content key.
    pub fn get_by_key(&self, key: &PipelineKey) -> Option<&PipelineEntry> {
        self.pipelines.get(key)
    }

    /// Releases the pipeline registered under `id`.
    ///
    /// An entry whose object is shared with a canonical duplicate keeps the
    /// object alive through the other entries; only the last entry under a
    /// canonical digest removes it from the compile-identity table, so a
    /// destroyed pipeline never leaks a `MTL*PipelineState`.
    pub fn destroy(&mut self, id: PipelineId) -> Result<(), RegistryError> {
        let key = self
            .by_id
            .remove(&id.0)
            .ok_or(RegistryError::UnknownPipeline(id.0))?;
        let removed = self
            .pipelines
            .remove(&key)
            .ok_or(RegistryError::UnknownPipeline(id.0))?;
        if self.canonical_entries.get(&removed.canonical) == Some(&key) {
            let replacement = self
                .pipelines
                .values()
                .find(|entry| entry.canonical == removed.canonical)
                .map(|entry| entry.key.clone());
            match replacement {
                Some(next) => {
                    self.canonical_entries.insert(removed.canonical, next);
                }
                None => {
                    self.canonical_entries.remove(&removed.canonical);
                }
            }
        }
        Ok(())
    }

    /// Number of live pipeline objects.
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    /// Whether the registry holds no pipelines.
    pub fn is_empty(&self) -> bool {
        self.pipelines.is_empty()
    }

    /// Number of pipeline objects actually created.
    pub fn created_count(&self) -> u64 {
        self.created
    }

    /// Number of registrations that reused an existing object.
    pub fn reuse_count(&self) -> u64 {
        self.reused
    }

    /// Number of registrations that reused an object by canonical (Metal
    /// visible) identity while carrying a different raw key.
    pub fn canonical_reuse_count(&self) -> u64 {
        self.canonical_reused
    }

    /// Encodes one 1D compute dispatch with a pipeline owned by this registry.
    ///
    /// Every buffer must be registered on `transport`; an unknown handle or a
    /// threadgroup larger than the pipeline's maximum is rejected before a
    /// command buffer exists. The transport state lock is held through
    /// synchronous completion, exactly like the device's own dispatch path.
    pub fn dispatch_compute_1d(
        &self,
        transport: &DirectMetalTransport,
        id: PipelineId,
        buffers: &[VmBufferId],
        threads: u32,
        threads_per_group: u32,
    ) -> Result<(), RegistryError> {
        if threads == 0 || threads_per_group == 0 {
            return Err(RegistryError::InvalidDesc(
                "threads and threads_per_group must be nonzero",
            ));
        }
        let entry = self.get(id).ok_or(RegistryError::UnknownPipeline(id.0))?;
        if entry.stage != PipelineStage::Compute {
            return Err(RegistryError::Unsupported(
                "dispatch_compute_1d requires a compute pipeline",
            ));
        }

        let _pool = AutoreleasePool::new();
        let state = transport.lock_state()?;
        let mut bound = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            let registered = state.buffers.get(&buffer.0).ok_or_else(|| {
                RegistryError::Metal(MetalError::NotFound(format!("buffer {}", buffer.0)))
            })?;
            bound.push(registered.buffer.as_raw());
        }

        let pso_max = unsafe {
            objc::msg_send_usize_0(entry.raw(), objc::sel(c"maxTotalThreadsPerThreadgroup"))
        }
        .max(1);
        if threads_per_group as usize > pso_max {
            return Err(RegistryError::InvalidDesc(
                "threads_per_group exceeds the pipeline maximum",
            ));
        }

        let cb = crate::macos::gpu_fault::create_command_buffer(
            self.queue.as_raw(),
            "transport",
            crate::macos::gpu_fault::SiteKind::Compute,
            0,
            0,
        );
        if cb.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "MTLCommandQueue.commandBuffer returned null".to_string(),
            )));
        }
        let encoder = crate::macos::gpu_fault::begin_compute_encoder(cb, 0, 0);
        if encoder.is_null() {
            return Err(RegistryError::Metal(MetalError::InternalError(
                "computeCommandEncoder returned null".to_string(),
            )));
        }
        // Attribute the registry pipeline id to the live encoder; the label
        // created above could not know it.
        crate::macos::gpu_fault::note_encoder_pipeline(encoder, id.0, None);
        unsafe {
            objc::msg_send_void_1(encoder, objc::sel(c"setComputePipelineState:"), entry.raw());
            for (slot, buffer) in bound.iter().enumerate() {
                objc::msg_send_set_buffer(encoder, *buffer, 0, slot);
            }
            objc::msg_send_dispatch_threads(
                encoder,
                MTLSize {
                    width: threads as usize,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: threads_per_group as usize,
                    height: 1,
                    depth: 1,
                },
            );
            objc::msg_send_void_0(encoder, objc::sel(c"endEncoding"));
            objc::msg_send_void_0(cb, objc::sel(c"commit"));
        }
        wait_for_completion(cb, "registry compute dispatch")
    }
}

/// Validated staged pipeline inputs, independent of the device registry lock.
pub(crate) struct StagedPipelineLayout {
    stage: PipelineStage,
    parsed: PipelineState,
    compute_threadgroup: Option<[u32; 3]>,
}

/// Takes the process-wide Metal compiler slot for one whole pipeline compile.
///
/// Loads the stage libraries, resolves the functions, builds the descriptor and
/// creates the state under one admission, so no two threads are inside Apple's
/// compiler at once — not even for the library load. `None` is the bounded
/// wait expiring, which becomes a named per-pipeline refusal.
fn admit_compile(stage: &'static str) -> Result<binary_archive::CompileSession, RegistryError> {
    binary_archive::compile_session().ok_or(RegistryError::CompileGateTimeout {
        stage,
        waited_ms: binary_archive::gate_timeout_ms(),
    })
}

/// Maps a creation that never reached Metal to its named refusal.
fn admitted(
    raw: Result<objc::Id, binary_archive::CompileRefusal>,
    stage: &'static str,
) -> Result<objc::Id, RegistryError> {
    raw.map_err(|refusal| match refusal {
        binary_archive::CompileRefusal::NotAdmitted { waited_ms } => {
            RegistryError::CompileGateTimeout { stage, waited_ms }
        }
    })
}

impl StagedPipelineLayout {
    pub(crate) fn validate(
        stages: &[StageLibrary<'_>],
        state: &[u8],
        stage: PipelineStage,
    ) -> Result<Self, RegistryError> {
        let (parsed, compute_threadgroup) = match stage {
            PipelineStage::Compute => (PipelineState::default(), compute_threadgroup_from_state(state)?),
            PipelineStage::Graphics | PipelineStage::Mesh => {
                let parsed = PipelineState::decode_for(state, stage)?;
                require_entries(&parsed, stage)?;
                (parsed, None)
            }
        };
        let roles: &[FunctionRole] = match stage {
            // A graphics state whose fragment entry is empty is the depth-only
            // pipeline: the frame carries the vertex stage and no fragment.
            PipelineStage::Graphics
                if parsed.fragment_entry.as_deref().is_none_or(str::is_empty) =>
            {
                &[FunctionRole::Vertex]
            }
            PipelineStage::Graphics => &[FunctionRole::Vertex, FunctionRole::Fragment],
            PipelineStage::Compute => &[FunctionRole::Kernel],
            PipelineStage::Mesh => match (parsed.object_entry.is_some(), parsed.fragment_entry.is_some()) {
                (true, true) => &[FunctionRole::Mesh, FunctionRole::Object, FunctionRole::Fragment],
                (false, true) => &[FunctionRole::Mesh, FunctionRole::Fragment],
                (true, false) => &[FunctionRole::Mesh, FunctionRole::Object],
                (false, false) => &[FunctionRole::Mesh],
            },
        };
        validate_stage_set(stages, roles, stage, &parsed)?;
        if stages.iter().any(|entry| entry.entry.is_empty()) {
            return Err(RegistryError::EntryPointNotFound(String::new()));
        }
        Ok(Self { stage, parsed, compute_threadgroup })
    }

    /// Canonical (Metal-visible) compile identity for this validated layout.
    pub(crate) fn canonical_digest(&self, stages: &[StageLibrary<'_>]) -> [u8; 32] {
        let functions: Vec<(FunctionRole, [u8; 32], &str)> = stages
            .iter()
            .map(|stage| {
                (
                    stage.role,
                    *blake3::hash(stage.metallib).as_bytes(),
                    stage.entry,
                )
            })
            .collect();
        canonical_digest(
            self.stage,
            functions,
            matches!(self.stage, PipelineStage::Graphics | PipelineStage::Mesh)
                .then_some(&self.parsed),
        )
    }

    /// Compiles one pipeline. `canonical` is the archive key: it is stable
    /// across raw keys that share Metal-visible content.
    pub(crate) fn compile(
        self,
        device: objc::Id,
        key: PipelineKey,
        stages: &[StageLibrary<'_>],
        state: &[u8],
        canonical: [u8; 32],
    ) -> Result<PipelineEntry, RegistryError> {
        let _pool = AutoreleasePool::new();
        // One admission before the first metallib byte is read: the library
        // load, the function lookups and the creation are one compiler unit.
        let _compile = admit_compile(self.stage.as_str())?;
        let (object, depth_only, colour_pass, formats, raster_sample_count) = match self.stage {
            PipelineStage::Graphics => {
                let built = create_graphics_pso_stages(device, canonical, stages, &self.parsed)?;
                (
                    built.object,
                    built.depth_only,
                    built.colour_pass,
                    built.formats,
                    built.raster_sample_count,
                )
            }
            PipelineStage::Mesh => {
                let built = create_mesh_pso_stages(device, canonical, stages, &self.parsed)?;
                (
                    built.object,
                    built.depth_only,
                    built.colour_pass,
                    built.formats,
                    built.raster_sample_count,
                )
            }
            PipelineStage::Compute => {
                (create_compute_pso_stages(device, canonical, stages)?, None, None, None, 0)
            }
        };
        Ok(PipelineEntry {
            id: PipelineId(0),
            key,
            stage: self.stage,
            canonical,
            object: Arc::new(object),
            depth_only,
            colour_pass,
            formats,
            state: self.parsed,
            raw_state: state.to_vec(),
            reuse_count: 0,
            compute_threadgroup: self.compute_threadgroup,
            raster_sample_count,
        })
    }
}

/// The canonical (compile) identity of a pipeline.
///
/// It is built from the stage, the sorted `(function role, function content
/// digest, entry)` set and the decoded [`PipelineState`] re-encoded through
/// [`PipelineState::encode`]. Re-encoding normalises the raw state framing: a
/// `VPS1` blob and a `VPS2` blob that decode to the same state produce the same
/// canonical bytes. `state` is `None` for compute, whose Metal descriptor never
/// reads the state blob.
fn canonical_digest(
    stage: PipelineStage,
    mut functions: Vec<(FunctionRole, [u8; 32], &str)>,
    state: Option<&PipelineState>,
) -> [u8; 32] {
    functions.sort_by_key(|(role, _, _)| role.code());
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"VPC1");
    hasher.update(&[stage.code()]);
    hasher.update(&[u8::try_from(functions.len()).unwrap_or(u8::MAX)]);
    for (role, digest, entry) in functions {
        hasher.update(&[role.code()]);
        hasher.update(&digest);
        hasher.update(&u32::try_from(entry.len()).unwrap_or(u32::MAX).to_le_bytes());
        hasher.update(entry.as_bytes());
    }
    match state {
        Some(state) => {
            let bytes = state.encode(stage);
            hasher.update(&[1]);
            hasher.update(&u32::try_from(bytes.len()).unwrap_or(u32::MAX).to_le_bytes());
            hasher.update(&bytes);
        }
        None => {
            hasher.update(&[0]);
        }
    }
    *hasher.finalize().as_bytes()
}

/// Identity used by prepared compute dispatches in the fault recorder.
pub(crate) fn compute_shader_id(metallib: &[u8], entry: &str) -> u64 {
    let digest = canonical_digest(
        PipelineStage::Compute,
        vec![(FunctionRole::Kernel, *blake3::hash(metallib).as_bytes(), entry)],
        None,
    );
    u64::from_le_bytes(digest[..8].try_into().expect("digest prefix"))
}

/// Canonical identity for a one-library registration.
fn canonical_single(
    stage: PipelineStage,
    metallib: &[u8],
    entry: &str,
    parsed: &PipelineState,
) -> [u8; 32] {
    let digest = *blake3::hash(metallib).as_bytes();
    let mut functions = vec![(
        match stage {
            PipelineStage::Graphics => FunctionRole::Vertex,
            PipelineStage::Mesh => FunctionRole::Mesh,
            PipelineStage::Compute => FunctionRole::Kernel,
        },
        digest,
        entry,
    )];
    let fragment = parsed
        .fragment_entry
        .as_deref()
        .filter(|entry| !entry.is_empty());
    match stage {
        PipelineStage::Graphics => {
            if let Some(fragment) = fragment {
                functions.push((FunctionRole::Fragment, digest, fragment));
            }
        }
        PipelineStage::Mesh => {
            if let Some(object) = parsed
                .object_entry
                .as_deref()
                .filter(|entry| !entry.is_empty())
            {
                functions.push((FunctionRole::Object, digest, object));
            }
            if let Some(fragment) = fragment {
                functions.push((FunctionRole::Fragment, digest, fragment));
            }
        }
        PipelineStage::Compute => {}
    }
    canonical_digest(
        stage,
        functions,
        matches!(stage, PipelineStage::Graphics | PipelineStage::Mesh).then_some(parsed),
    )
}

fn require_entries(state: &PipelineState, stage: PipelineStage) -> Result<(), RegistryError> {
    // A graphics or mesh pipeline with no fragment stage is depth-only: it
    // needs a depth attachment instead of colour ones. Shadow maps and
    // Z-prepasses are legitimate, and Metal's descriptor for them has no
    // fragment function and no colour attachment. A set that still declares a
    // colour format is refused: it would need a fragment function to write it.
    let fragment_missing = state.fragment_entry.as_deref().is_none_or(str::is_empty);
    let depth_only =
        fragment_missing && matches!(stage, PipelineStage::Graphics | PipelineStage::Mesh);
    if depth_only {
        let (colour_why, depth_why, blend_why) = match stage {
            PipelineStage::Graphics => (
                "a depth-only graphics pipeline has no fragment stage, so it cannot write a \
                 colour attachment",
                "a depth-only graphics pipeline needs a depth attachment format",
                "a depth-only graphics pipeline has no colour attachment to blend",
            ),
            _ => (
                "a depth-only mesh pipeline has no fragment stage, so it cannot write a colour \
                 attachment",
                "a depth-only mesh pipeline needs a depth attachment format",
                "a depth-only mesh pipeline has no colour attachment to blend",
            ),
        };
        if state.depth_format.is_none() {
            return Err(RegistryError::InvalidState(depth_why));
        }
        // A graphics state with no pixel stage cannot write colour: D3D12's
        // `RTVFormats`/blend description is inert for it. The guest may still
        // carry the formats it would have used (a depth prepass PSO built from
        // the same description as a colour PSO), but only when the state also
        // carries the depth/stencil state a real depth pass declares. Without
        // that evidence the colour format is not provably stale, so the
        // historical named refusal stays. A mesh depth-only state keeps its
        // refusal unconditionally: no live mesh shape has proved stale colour
        // formats there.
        let stale_colour = stage == PipelineStage::Graphics && state.depth_stencil.is_some();
        if stage == PipelineStage::Mesh || !stale_colour {
            if !state.color_formats.is_empty() {
                return Err(RegistryError::InvalidState(colour_why));
            }
            if state.blend.is_some() {
                return Err(RegistryError::InvalidState(blend_why));
            }
        }
    } else if state.color_formats.is_empty() || state.color_formats.len() > 8 {
        return Err(RegistryError::InvalidState(
            "graphics/mesh pipelines need 1..=8 colour formats",
        ));
    }
    if !(depth_only && stage == PipelineStage::Graphics)
        && state
            .color_formats
            .iter()
            .any(|format| !format.is_color_render_target())
    {
        return Err(RegistryError::InvalidState(
            "colour attachments must be colour, non-block-compressed formats",
        ));
    }
    if let Some(depth) = state.depth_format
        && !depth.is_depth_stencil()
    {
        return Err(RegistryError::InvalidState(
            "depth attachment must be a depth format",
        ));
    }
    if let Some(blend) = state.blend.as_ref() {
        if blend.attachments.is_empty() || blend.attachments.len() > 8 {
            return Err(RegistryError::InvalidState(
                "blend state needs 1..=8 render-target entries",
            ));
        }
        // D3D12 always carries eight entries and uses the first
        // `NumRenderTargets`; a guest state may therefore carry more entries
        // than the pipeline has colour attachments. Fewer is a real error: a
        // target with no entry would silently lose its blend state.
        if blend.independent_blend && blend.attachments.len() < state.color_formats.len() {
            return Err(RegistryError::InvalidState(
                "independent blend needs an entry for every colour attachment",
            ));
        }
    }
    if !depth_only && state.fragment_entry.as_deref().is_none_or(str::is_empty) {
        return Err(RegistryError::InvalidState(
            "graphics/mesh pipelines need a fragment entry point",
        ));
    }
    if stage == PipelineStage::Graphics && state.object_entry.is_some() {
        return Err(RegistryError::InvalidState(
            "graphics pipelines do not have an object entry point",
        ));
    }
    Ok(())
}

fn create_compute_pso(
    device: objc::Id,
    key: [u8; 32],
    metallib: &[u8],
    entry: &str,
) -> Result<ObjcObject, RegistryError> {
    let library = load_library(device, metallib, "compute")?;
    let function = new_function(&library, entry, MTL_FUNCTION_TYPE_KERNEL)?;
    build_compute_pso(device, key, function.as_raw(), entry)
}

/// Creates one `MTLComputePipelineState` from an already-resolved kernel.
fn build_compute_pso(
    device: objc::Id,
    key: [u8; 32],
    function: objc::Id,
    entry: &str,
) -> Result<ObjcObject, RegistryError> {
    let descriptor = ObjcObject::from_retained(unsafe {
        objc::msg_send_id_0(objc::class(c"MTLComputePipelineDescriptor"), objc::sel(c"new"))
    }).ok_or(RegistryError::Unsupported("MTLComputePipelineDescriptor is unavailable"))?;
    unsafe {
        objc::msg_send_void_1(descriptor.as_raw(), objc::sel(c"setComputeFunction:"), function);
    }
    let mut err = objc::empty_id();
    let raw = admitted(
        binary_archive::compile(
            device,
            descriptor.as_raw(),
            binary_archive::Kind::Compute,
            binary_archive::Key::new(key, 0),
            &mut err,
        ),
        "compute",
    )?;
    ObjcObject::from_retained(raw).ok_or_else(|| {
        let message = unsafe { objc::nserror_message(err) };
        RegistryError::Metal(MetalError::CompileFailed(format!(
            "compute `{entry}` pipeline: {message}"
        )))
    })
}

/// One created pipeline object plus the raster sample count its descriptor
/// declared.
///
/// The count is read from the same `MTLRenderPipelineDescriptor` the state was
/// created from, so the published fact is what Metal was told, not a constant
/// the registry assumes.
struct CreatedPipeline {
    object: ObjcObject,
    depth_only: Option<Arc<DepthOnlyPipeline>>,
    colour_pass: Option<Arc<ColourPassPipeline>>,
    formats: Option<Arc<FormatVariants>>,
    raster_sample_count: u32,
}

/// A colour pipeline's descriptor template and the variants compiled from it
/// for the attachment formats a pass actually binds (Cycle 76).
///
/// The template is a shallow `copy` of the creation descriptor taken before any
/// other variant edits it: it shares the creation's `MTLFunction`s and only
/// differs in the attachment pixel formats each variant sets.
pub(crate) struct FormatVariants {
    template: Mutex<ObjcObject>,
    kind: binary_archive::Kind,
    key: binary_archive::Key,
    built: Mutex<HashMap<Vec<u32>, Option<ObjcObject>>>,
}

/// Bounded number of distinct format variants one pipeline may hold.
const MAX_FORMAT_VARIANTS: usize = 8;

impl FormatVariants {
    fn new(
        descriptor: &ObjcObject,
        state: &PipelineState,
        kind: binary_archive::Kind,
        key: binary_archive::Key,
    ) -> Option<Arc<Self>> {
        if state.fragment_entry.as_deref().is_none_or(str::is_empty)
            || state.color_formats.is_empty()
        {
            return None;
        }
        // SAFETY: `copy` on a live descriptor returns a +1 retained copy.
        let copy = unsafe { objc::msg_send_id_0(descriptor.as_raw(), objc::sel(c"copy")) };
        let template = ObjcObject::from_retained(copy)?;
        Some(Arc::new(Self {
            template: Mutex::new(template),
            kind,
            key,
            built: Mutex::new(HashMap::new()),
        }))
    }

    pub(crate) fn get(&self, device: objc::Id, declared: &[u32], pass: &[u32]) -> Option<objc::Id> {
        if !format_variant_admissible(declared, pass) {
            return None;
        }
        // C78: the cache mutex is never held across `compile`. A submission
        // that reaches this cache while another thread is building the same
        // pipeline's variant would otherwise wait for the Metal compiler here,
        // and the prepare path calls this with the device state lock held.
        // The double check below makes a lost race cheap: at most one
        // speculative duplicate compile, and the winner's object is kept.
        if let Some(found) = self
            .built
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .get(pass)
        {
            return found.as_ref().map(ObjcObject::as_raw);
        }
        let made = self.compile(device, pass);
        if made.is_some() {
            FORMAT_VARIANTS_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            FORMAT_VARIANTS_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mut built = self
            .built
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(found) = built.get(pass) {
            // Another thread finished first; keep its object and drop ours.
            return found.as_ref().map(ObjcObject::as_raw);
        }
        if built.len() >= MAX_FORMAT_VARIANTS {
            return None;
        }
        let raw = made.as_ref().map(ObjcObject::as_raw);
        built.insert(pass.to_vec(), made);
        raw
    }

    fn compile(&self, device: objc::Id, pass: &[u32]) -> Option<ObjcObject> {
        let _pool = AutoreleasePool::new();
        let _compile = admit_compile("colour-format variant").ok()?;
        let template = self.template.lock().unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: a +1 copy of a live descriptor; the template stays unedited.
        let copy = unsafe { objc::msg_send_id_0(template.as_raw(), objc::sel(c"copy")) };
        drop(template);
        let descriptor = ObjcObject::from_retained(copy)?;
        let attachments = unsafe {
            objc::msg_send_id_0(descriptor.as_raw(), objc::sel(c"colorAttachments"))
        };
        if attachments.is_null() {
            return None;
        }
        for (index, &format) in pass.iter().enumerate() {
            let attachment = unsafe {
                objc::msg_send_id_usize(
                    attachments,
                    objc::sel(c"objectAtIndexedSubscript:"),
                    index,
                )
            };
            if attachment.is_null() {
                return None;
            }
            unsafe {
                objc::msg_send_void_usize(
                    attachment,
                    objc::sel(c"setPixelFormat:"),
                    format as usize,
                );
            }
        }
        let mut error = objc::empty_id();
        let raw = admitted(
            binary_archive::compile(device, descriptor.as_raw(), self.kind, self.key, &mut error),
            "colour-format variant",
        )
        .ok()?;
        ObjcObject::from_retained(raw)
    }
}

/// Colour-format variants compiled, and variants Metal refused.
static FORMAT_VARIANTS_BUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FORMAT_VARIANTS_FAILED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `(built, failed)` colour-format variants so far.
pub fn format_variant_counts() -> (u64, u64) {
    (
        FORMAT_VARIANTS_BUILT.load(std::sync::atomic::Ordering::Relaxed),
        FORMAT_VARIANTS_FAILED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// The fragment output class a Metal colour format accepts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OutputClass {
    Float,
    Unsigned,
    Signed,
}

/// The output class of a colour-renderable Metal pixel format, or `None` for a
/// format that is not an ordinary colour render target here (compressed,
/// depth/stencil, shared-exponent, YUV, sRGB-only aliases or unknown).
fn colour_output_class(format: u32) -> Option<OutputClass> {
    match format {
        // Unsigned integer colour formats.
        13 | 23 | 33 | 53 | 63 | 73 | 91 | 103 | 113 | 123 => Some(OutputClass::Unsigned),
        // Signed integer colour formats.
        14 | 24 | 34 | 54 | 64 | 74 | 104 | 114 | 124 => Some(OutputClass::Signed),
        // Normalised and floating-point colour formats, including the packed
        // 16-bit ones Apple GPUs render to.
        10 | 11 | 12 | 20 | 22 | 25 | 30 | 31 | 32 | 40 | 41 | 42 | 43 | 55 | 60 | 62 | 65
        | 70 | 71 | 72 | 80 | 81 | 90 | 92 | 94 | 105 | 110 | 112 | 115 | 125 => {
            Some(OutputClass::Float)
        }
        _ => None,
    }
}

/// Whether a pipeline declaring `declared` may be served for a pass binding
/// `pass` through a colour-format variant: same attachment count, at least one
/// difference, and every attachment keeps its output class.
pub(crate) fn format_variant_admissible(declared: &[u32], pass: &[u32]) -> bool {
    declared.len() == pass.len()
        && declared != pass
        && declared.iter().zip(pass).all(|(&from, &to)| {
            from == to
                || matches!(
                    (colour_output_class(from), colour_output_class(to)),
                    (Some(a), Some(b)) if a == b
                )
        })
}


/// A pixel-less PSO's variant for a pass that binds colour attachments.
///
/// D3D12 lets a PSO with no pixel shader draw into a pass with RTVs; it writes
/// no colour. Metal's exact expression of that rule is a fragment function
/// that declares no colour output, the pass's colour formats in the descriptor
/// and every attachment's colour write mask cleared. The variant is compiled
/// lazily, from the same descriptor the depth-only object was created from.
pub(crate) struct ColourPassPipeline {
    object: OnceLock<Option<ObjcObject>>,
    descriptor: Mutex<Option<ObjcObject>>,
    kind: binary_archive::Kind,
    key: binary_archive::Key,
}

pub(crate) struct DepthOnlyPipeline {
    object: OnceLock<Option<ObjcObject>>,
    descriptor: Mutex<Option<ObjcObject>>,
    kind: binary_archive::Kind,
    key: binary_archive::Key,
}

impl DepthOnlyPipeline {
    /// The lazily compiled depth-only object, compiled on first use.
    ///
    /// This is a pipeline creation and must never run while the device state
    /// lock is held (C78); callers build it from a pre-pass that owns the
    /// variant through an `Arc` instead. The `OnceLock` makes a later call a
    /// pure cache hit.
    pub(crate) fn raw(&self, device: objc::Id) -> Option<objc::Id> {
        self.object
            .get_or_init(|| {
                let _pool = AutoreleasePool::new();
                // A lazy depth-only compile is a compiler unit like any other: the
                // first draw that needs it admits it through the same gate.
                let _compile = admit_compile("depth-only").ok()?;
                let descriptor = self
                    .descriptor
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take()?;
                let mut error = objc::empty_id();
                let raw = admitted(
                    binary_archive::compile(
                        device,
                        descriptor.as_raw(),
                        self.kind,
                        self.key,
                        &mut error,
                    ),
                    "depth-only",
                )
                .ok()?;
                ObjcObject::from_retained(raw)
            })
            .as_ref()
            .map(ObjcObject::as_raw)
    }
}

impl ColourPassPipeline {
    /// The lazily compiled colour-pass object, compiled on first use.
    ///
    /// Same contract as [`DepthOnlyPipeline::raw`]: never call this with the
    /// device state lock held.
    pub(crate) fn raw(&self, device: objc::Id) -> Option<objc::Id> {
        self.object
            .get_or_init(|| {
                let _pool = AutoreleasePool::new();
                let _compile = admit_compile("depth-only colour pass").ok()?;
                let descriptor = self
                    .descriptor
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take()?;
                // The library must outlive the pipeline creation.
                let (_library, fragment) = no_colour_fragment(device)?;
                unsafe {
                    objc::msg_send_void_1(
                        descriptor.as_raw(),
                        objc::sel(c"setFragmentFunction:"),
                        fragment.as_raw(),
                    );
                }
                let mut error = objc::empty_id();
                let raw = admitted(
                    binary_archive::compile(
                        device,
                        descriptor.as_raw(),
                        self.kind,
                        self.key,
                        &mut error,
                    ),
                    "depth-only colour pass",
                )
                .ok()?;
                ObjcObject::from_retained(raw)
            })
            .as_ref()
            .map(ObjcObject::as_raw)
    }
}

/// MSL for the fragment function a pixel-less PSO uses in a colour pass.
///
/// `fragment void` declares no colour output, so with every write mask cleared
/// the draw cannot alter any attachment. It is a constant host string: no guest
/// shader byte, name or path is involved.
const NO_COLOUR_FRAGMENT_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

fragment void c63b_depth_only_no_colour() {}
"#;
const NO_COLOUR_FRAGMENT_ENTRY: &str = "c63b_depth_only_no_colour";

/// Compiles the constant no-colour fragment function for this device.
///
/// Returns the library alongside the function because the function's pipeline
/// creation must not outlive the library that owns it.
fn no_colour_fragment(device: objc::Id) -> Option<(ObjcObject, ObjcObject)> {
    let _library_scope = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Library);
    let source = objc::nsstring(NO_COLOUR_FRAGMENT_SOURCE)?;
    let mut error = objc::empty_id();
    let library = ObjcObject::from_retained(unsafe {
        objc::msg_send_id_3_err(
            device,
            objc::sel(c"newLibraryWithSource:options:error:"),
            source.as_raw(),
            objc::empty_id(),
            &mut error,
        )
    })?;
    let function =
        new_function(&library, NO_COLOUR_FRAGMENT_ENTRY, MTL_FUNCTION_TYPE_FRAGMENT).ok()?;
    Some((library, function))
}

/// Builds the colour-pass variant of a pixel-less graphics PSO.
///
/// The descriptor already carries the vertex function and the depth format;
/// this adds the pass's colour formats with every write mask cleared. A state
/// with a fragment stage is a colour pipeline and needs no such variant.
fn colour_pass_pipeline(
    descriptor: ObjcObject,
    state: &PipelineState,
    kind: binary_archive::Kind,
    key: binary_archive::Key,
) -> Option<Arc<ColourPassPipeline>> {
    if state
        .fragment_entry
        .as_deref()
        .is_some_and(|entry| !entry.is_empty())
    {
        return None;
    }
    if state.depth_format.is_none() || state.color_formats.is_empty() {
        return None;
    }
    let attachments = unsafe {
        objc::msg_send_id_0(descriptor.as_raw(), objc::sel(c"colorAttachments"))
    };
    if attachments.is_null() {
        return None;
    }
    for (index, format) in state.color_formats.iter().enumerate() {
        let (pixel_format, _) = attachment_pixel_format(*format).ok()?;
        let attachment = unsafe {
            objc::msg_send_id_usize(
                attachments,
                objc::sel(c"objectAtIndexedSubscript:"),
                index,
            )
        };
        if attachment.is_null() {
            return None;
        }
        unsafe {
            objc::msg_send_void_usize(attachment, objc::sel(c"setPixelFormat:"), pixel_format);
            // D3D12 cannot write colour without a pixel shader; clearing every
            // write mask is Metal's exact expression of "no colour writes".
            objc::msg_send_void_usize(attachment, objc::sel(c"setWriteMask:"), 0);
            objc::msg_send_void_u8(attachment, objc::sel(c"setBlendingEnabled:"), 0);
        }
    }
    Some(Arc::new(ColourPassPipeline {
        object: OnceLock::new(),
        descriptor: Mutex::new(Some(descriptor)),
        kind,
        key,
    }))
}

fn depth_only_pipeline(
    descriptor: ObjcObject,
    state: &PipelineState,
    kind: binary_archive::Kind,
    key: binary_archive::Key,
) -> Option<Arc<DepthOnlyPipeline>> {
    // A graphics or mesh state that already has no fragment function is the
    // depth-only pipeline itself; there is no fragment-preserving variant to
    // compile. Only a state with a fragment stage (a colour PSO) needs the
    // separate depth-only variant that keeps discard/resource writes.
    if state.fragment_entry.as_deref().is_none_or(str::is_empty) {
        return None;
    }
    if state.depth_format.is_none() || state.color_formats.is_empty() {
        return None;
    }
    // Keep fragment discards, resource writes and explicit depth outputs.
    let attachments = unsafe {
        objc::msg_send_id_0(descriptor.as_raw(), objc::sel(c"colorAttachments"))
    };
    for index in 0..state.color_formats.len() {
        unsafe {
            let attachment = objc::msg_send_id_usize(
                attachments, objc::sel(c"objectAtIndexedSubscript:"), index,
            );
            objc::msg_send_void_u8(attachment, objc::sel(c"setBlendingEnabled:"), 0);
            objc::msg_send_void_usize(attachment, objc::sel(c"setPixelFormat:"), 0);
        }
    }
    Some(Arc::new(DepthOnlyPipeline {
        object: OnceLock::new(),
        descriptor: Mutex::new(Some(descriptor)),
        kind,
        key,
    }))
}

/// Reads `rasterSampleCount` from a live render pipeline descriptor.
///
/// Metal's default is `1` when no value was set; reading the property returns
/// the value the state is created with either way.
fn descriptor_raster_sample_count(descriptor: objc::Id) -> u32 {
    // SAFETY: `descriptor` is a live `MTLRenderPipelineDescriptor`/mesh
    // descriptor; `rasterSampleCount` is a documented `NSUInteger` property.
    let count = unsafe { objc::msg_send_usize_0(descriptor, objc::sel(c"rasterSampleCount")) };
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Creates a compute pipeline from a per-stage library set.
fn create_compute_pso_stages(
    device: objc::Id,
    key: [u8; 32],
    stages: &[StageLibrary<'_>],
) -> Result<ObjcObject, RegistryError> {
    let kernel_stage = stage_with_role(stages, FunctionRole::Kernel)?;
    let (_kernel_library, kernel) = stage_function(device, kernel_stage)?;
    build_compute_pso(device, key, kernel.as_raw(), kernel_stage.entry)
}

fn create_graphics_pso(
    device: objc::Id,
    key: [u8; 32],
    metallib: &[u8],
    vertex_entry: &str,
    state: &PipelineState,
) -> Result<CreatedPipeline, RegistryError> {
    let library = load_library(device, metallib, "graphics")?;
    let vertex = new_function(&library, vertex_entry, MTL_FUNCTION_TYPE_VERTEX)?;
    // A depth-only graphics pipeline names no fragment entry: no function is
    // resolved and the descriptor's `fragmentFunction` stays nil.
    let fragment = match state.fragment_entry.as_deref() {
        Some(entry) => Some(new_function(
            &library,
            entry,
            MTL_FUNCTION_TYPE_FRAGMENT,
        )?),
        None => None,
    };
    build_graphics_pso(
        device,
        key,
        vertex.as_raw(),
        fragment.as_ref().map(ObjcObject::as_raw),
        vertex_entry,
        state.fragment_entry.as_deref().unwrap_or(""),
        state,
    )
}

/// Creates a graphics pipeline from one library per stage.
///
/// The vertex function comes from the vertex stage's library and the fragment
/// function from the pixel stage's library; the two libraries need not be the
/// same file and are never concatenated.
fn create_graphics_pso_stages(
    device: objc::Id,
    key: [u8; 32],
    stages: &[StageLibrary<'_>],
    state: &PipelineState,
) -> Result<CreatedPipeline, RegistryError> {
    let vertex_stage = stage_with_role(stages, FunctionRole::Vertex)?;
    // Both libraries stay held until the creation returns, on success and
    // failure. A depth-only pipeline has no fragment stage, so its library is
    // never loaded.
    let (_vertex_library, vertex) = stage_function(device, vertex_stage)?;
    let fragment = match state.fragment_entry.as_deref() {
        Some(_) => {
            let fragment_stage = stage_with_role(stages, FunctionRole::Fragment)?;
            let (fragment_library, fragment) = stage_function(device, fragment_stage)?;
            Some((fragment_library, fragment, fragment_stage.entry))
        }
        None => None,
    };
    let built = build_graphics_pso(
        device,
        key,
        vertex.as_raw(),
        fragment.as_ref().map(|(_library, function, _entry)| function.as_raw()),
        vertex_stage.entry,
        fragment.as_ref().map_or("", |(_library, _function, entry)| *entry),
        state,
    );
    // The fragment library is released exactly once, after the creation and
    // its failure path.
    drop(fragment);
    built
}

/// Creates one `MTLRenderPipelineState` from already-resolved functions.
fn build_graphics_pso(
    device: objc::Id,
    key: [u8; 32],
    vertex: objc::Id,
    fragment: Option<objc::Id>,
    vertex_entry: &str,
    fragment_entry: &str,
    state: &PipelineState,
) -> Result<CreatedPipeline, RegistryError> {
    let descriptor_class = objc::class(c"MTLRenderPipelineDescriptor");
    if descriptor_class.is_null() {
        return Err(RegistryError::Unsupported(
            "MTLRenderPipelineDescriptor is unavailable on this host",
        ));
    }
    let raw = unsafe { objc::msg_send_id_0(descriptor_class, objc::sel(c"new")) };
    let descriptor = ObjcObject::from_retained(raw).ok_or_else(|| {
        RegistryError::Metal(MetalError::InternalError(
            "MTLRenderPipelineDescriptor creation returned null".to_string(),
        ))
    })?;
    unsafe {
        objc::msg_send_void_1(
            descriptor.as_raw(),
            objc::sel(c"setVertexFunction:"),
            vertex,
        );
        // A depth-only graphics pipeline sets no fragment function: Metal
        // renders it into the depth attachment alone (no colour attachment).
        if let Some(fragment) = fragment {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setFragmentFunction:"),
                fragment,
            );
        }
    }
    set_attachment_formats(descriptor.as_raw(), state)?;
    if let Some(layout) = state.vertex_layout.as_ref()
        && !layout.is_empty()
    {
        apply_vertex_descriptor(descriptor.as_raw(), layout)?;
    }

    let raster_sample_count = descriptor_raster_sample_count(descriptor.as_raw());
    let mut err = objc::empty_id();
    let mut depth_variant = 2;
    let mut raw = admitted(
        binary_archive::compile(
            device,
            descriptor.as_raw(),
            binary_archive::Kind::Render,
            binary_archive::Key::new(key, 0),
            &mut err,
        ),
        "graphics",
    )?;
    // A host whose Metal predates dynamic vertex strides refuses the whole
    // pipeline, but the guest layout is still expressible at its packed stride.
    // Retry exactly once with that stride and record the fallback, so the boot
    // telemetry says the descriptor is not dynamic. Nothing else is retried and
    // no refusal in this module is weakened.
    if raw.is_null()
        && let Some(layout) = state.vertex_layout.as_ref()
        && layout.has_dynamic_slots()
        && let Some(packed) = layout.with_packed_dynamic_strides()
    {
        apply_vertex_descriptor(descriptor.as_raw(), &packed)?;
        depth_variant = 3;
        note_dynamic_stride_fallback(layout, &packed);
        err = objc::empty_id();
        raw = admitted(
            binary_archive::compile(
                device,
                descriptor.as_raw(),
                binary_archive::Kind::Render,
                binary_archive::Key::new(key, 1),
                &mut err,
            ),
            "graphics",
        )?;
    }
    let object = ObjcObject::from_retained(raw).ok_or_else(|| {
        let message = unsafe { objc::nserror_message(err) };
        if fragment_entry.is_empty() {
            RegistryError::Metal(MetalError::CompileFailed(format!(
                "graphics `{vertex_entry}` depth-only pipeline: {message}"
            )))
        } else {
            RegistryError::Metal(MetalError::CompileFailed(format!(
                "graphics `{vertex_entry}` / `{fragment_entry}` pipeline: {message}"
            )))
        }
    })?;
    let kind = binary_archive::Kind::Render;
    // The two variants are mutually exclusive: a state with a fragment stage is
    // a colour pipeline whose depth-only variant strips the colour slots, while
    // a state with no fragment stage is depth-only by construction and needs a
    // variant that declares the pass's colour slots without writing them.
    let fragment_missing = state.fragment_entry.as_deref().is_none_or(str::is_empty);
    // Taken before either variant edits the descriptor.
    let formats = FormatVariants::new(&descriptor, state, kind, binary_archive::Key::new(key, 6));
    let (depth_only, colour_pass) = if fragment_missing {
        (
            None,
            colour_pass_pipeline(
                descriptor,
                state,
                kind,
                // A variant distinct from the main (0) and stride (1/3) keys.
                binary_archive::Key::new(key, 4),
            ),
        )
    } else {
        (
            depth_only_pipeline(
                descriptor,
                state,
                kind,
                binary_archive::Key::new(key, depth_variant),
            ),
            None,
        )
    };
    Ok(CreatedPipeline {
        object,
        depth_only,
        colour_pass,
        formats,
        raster_sample_count,
    })
}

/// How many converted graphics pipelines fell back from a dynamic vertex stride
/// to their packed stride.
static DYNAMIC_STRIDE_FALLBACKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// How many graphics pipelines this process created without a dynamic stride.
pub fn dynamic_stride_fallbacks() -> u64 {
    DYNAMIC_STRIDE_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Records one dynamic-to-packed fallback: a counter and one bounded log line.
///
/// The line names only host-side numbers, never a guest asset: the slots that
/// lost their dynamic stride and the packed stride each one was given.
fn note_dynamic_stride_fallback(dynamic: &VertexLayout, packed: &VertexLayout) {
    let count = DYNAMIC_STRIDE_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if count.is_power_of_two() || count == 1 {
        let slots: Vec<(u8, u32)> = dynamic
            .dynamic_buffers()
            .iter()
            .map(|buffer| {
                let stride = packed
                    .slots()
                    .iter()
                    .find(|slot| slot.buffer_index == *buffer)
                    .map_or(0, |slot| slot.stride);
                (*buffer, stride)
            })
            .collect();
        tracing::warn!(
            dynamic_stride_fallbacks = count,
            packed_slots = ?slots,
            "the host refused MTLBufferLayoutStrideDynamic; the pipeline installed the packed stride"
        );
    }
}

/// The buffer-layout values one slot writes into `MTLVertexDescriptor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VertexSlotValues {
    /// `setStride:` value in bytes, or
    /// [`crate::macos::vertex_layout::MTL_BUFFER_LAYOUT_STRIDE_DYNAMIC`] when
    /// the draw supplies it.
    stride: usize,
    /// `setStepFunction:` value (`MTLVertexStepFunction`).
    step_function: usize,
    /// `setStepRate:` value.
    step_rate: usize,
    /// Whether the draw must bind this slot with
    /// `setVertexBuffer:offset:attributeStride:atIndex:`.
    dynamic: bool,
}

/// The descriptor values every slot of `layout` applies.
///
/// The values come from the decoded guest layout, so a per-instance slot keeps
/// its guest step rate and a per-vertex slot is always rate 1 (the decode
/// already normalised it). A per-instance slot with a zero rate is refused by
/// name: Metal would read it as "advance never" instead of the guest's
/// `InstanceDataStepRate`.
///
/// A dynamic slot installs `MTLBufferLayoutStrideDynamic` instead of inventing
/// a packed stride: its authoritative stride is the one the draw binds through
/// `IASetVertexBuffers`.
fn vertex_slot_values(layout: &VertexLayout) -> Result<Vec<(u8, VertexSlotValues)>, RegistryError> {
    let mut values = Vec::with_capacity(layout.slots().len());
    for slot in layout.slots() {
        let step_function = match slot.step_function {
            VertexStepFunction::PerVertex => MTL_VERTEX_STEP_FUNCTION_PER_VERTEX,
            VertexStepFunction::PerInstance => MTL_VERTEX_STEP_FUNCTION_PER_INSTANCE,
        };
        if slot.step_function == VertexStepFunction::PerInstance && slot.step_rate == 0 {
            return Err(RegistryError::InvalidVertexLayout(format!(
                "vertex buffer {} is per-instance with a zero step rate",
                slot.buffer_index
            )));
        }
        let dynamic = layout.is_dynamic_slot(slot.buffer_index);
        values.push((
            slot.buffer_index,
            VertexSlotValues {
                stride: if dynamic {
                    MTL_BUFFER_LAYOUT_STRIDE_DYNAMIC
                } else {
                    slot.stride as usize
                },
                step_function,
                step_rate: if slot.step_function == VertexStepFunction::PerVertex {
                    1
                } else {
                    slot.step_rate as usize
                },
                dynamic,
            },
        ));
    }
    Ok(values)
}

/// Applies a derived vertex layout to a live `MTLRenderPipelineDescriptor`.
///
/// The descriptor is the one Metal requires before it will accept a vertex
/// function with `[[attribute(n)]]` inputs. Every attribute's format, offset
/// and buffer index and every used buffer's stride, step function and step
/// rate are set; nothing is defaulted or dropped. The array subscripts return
/// objects owned by the `MTLVertexDescriptor`, so they are never retained or
/// released here.
fn apply_vertex_descriptor(
    descriptor: objc::Id,
    layout: &VertexLayout,
) -> Result<(), RegistryError> {
    let class = objc::class(c"MTLVertexDescriptor");
    if class.is_null() {
        return Err(RegistryError::Unsupported(
            "MTLVertexDescriptor is unavailable on this host",
        ));
    }
    let raw = unsafe { objc::msg_send_id_0(class, objc::sel(c"new")) };
    let vertex_descriptor = ObjcObject::from_retained(raw).ok_or_else(|| {
        RegistryError::Metal(MetalError::InternalError(
            "MTLVertexDescriptor creation returned null".to_string(),
        ))
    })?;
    let attributes =
        unsafe { objc::msg_send_id_0(vertex_descriptor.as_raw(), objc::sel(c"attributes")) };
    if attributes.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "MTLVertexDescriptor attributes is nil".to_string(),
        )));
    }

    for attribute in layout.attributes() {
        let target = unsafe {
            objc::msg_send_id_usize(
                attributes,
                objc::sel(c"objectAtIndexedSubscript:"),
                usize::from(attribute.index),
            )
        };
        if target.is_null() {
            return Err(RegistryError::InvalidVertexLayout(format!(
                "attribute {} has no Metal attribute descriptor",
                attribute.index
            )));
        }
        // SAFETY: `target` is a live attribute descriptor owned by the
        // `MTLVertexDescriptor`; every value is the documented NSUInteger form.
        unsafe {
            objc::msg_send_void_usize(
                target,
                objc::sel(c"setFormat:"),
                attribute.format.mtl_format(),
            );
            objc::msg_send_void_usize(target, objc::sel(c"setOffset:"), attribute.offset as usize);
            objc::msg_send_void_usize(
                target,
                objc::sel(c"setBufferIndex:"),
                usize::from(attribute.buffer_index),
            );
        }
    }

    let layout_array =
        unsafe { objc::msg_send_id_0(vertex_descriptor.as_raw(), objc::sel(c"layouts")) };
    if layout_array.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "MTLVertexDescriptor layouts is nil".to_string(),
        )));
    }
    for (buffer_index, values) in vertex_slot_values(layout)? {
        let target = unsafe {
            objc::msg_send_id_usize(
                layout_array,
                objc::sel(c"objectAtIndexedSubscript:"),
                usize::from(buffer_index),
            )
        };
        if target.is_null() {
            return Err(RegistryError::InvalidVertexLayout(format!(
                "buffer {buffer_index} has no Metal vertex layout descriptor"
            )));
        }
        // SAFETY: `target` is a live buffer layout descriptor owned by the
        // `MTLVertexDescriptor`; `stride` is 4-byte aligned and nonzero (or
        // `MTLBufferLayoutStrideDynamic`, which the draw resolves), the step
        // function is one of Metal's two values and a per-instance rate was
        // validated nonzero above.
        unsafe {
            objc::msg_send_void_usize(target, objc::sel(c"setStride:"), values.stride);
            objc::msg_send_void_usize(target, objc::sel(c"setStepFunction:"), values.step_function);
            objc::msg_send_void_usize(target, objc::sel(c"setStepRate:"), values.step_rate);
        }
    }

    // SAFETY: `descriptor` is the live pipeline descriptor under construction
    // and `vertex_descriptor` is a complete MTLVertexDescriptor.
    unsafe {
        objc::msg_send_void_1(
            descriptor,
            objc::sel(c"setVertexDescriptor:"),
            vertex_descriptor.as_raw(),
        );
    }
    Ok(())
}

fn create_mesh_pso(
    device: objc::Id,
    key: [u8; 32],
    metallib: &[u8],
    mesh_entry: &str,
    state: &PipelineState,
) -> Result<CreatedPipeline, RegistryError> {
    let library = load_library(device, metallib, "mesh")?;
    let mesh = new_function(&library, mesh_entry, MTL_FUNCTION_TYPE_MESH)?;
    // A depth-only mesh pipeline has no fragment entry: the descriptor gets no
    // fragment function and no colour attachment.
    let fragment = match state.fragment_entry.as_deref() {
        Some(entry) => Some(new_function(
            &library,
            entry,
            MTL_FUNCTION_TYPE_FRAGMENT,
        )?),
        None => None,
    };
    let object = match state.object_entry.as_deref() {
        Some(entry) => Some(new_function(&library, entry, MTL_FUNCTION_TYPE_OBJECT)?),
        None => None,
    };
    build_mesh_pso(
        device,
        key,
        mesh.as_raw(),
        fragment.as_ref().map(ObjcObject::as_raw),
        object.as_ref().map(ObjcObject::as_raw),
        mesh_entry,
        state.fragment_entry.as_deref().unwrap_or(""),
        state,
    )
}

/// Creates a mesh pipeline from one library per stage.
///
/// The mesh, optional object and fragment functions each come from their own
/// stage's library; a frame that names an object entry must carry an object
/// stage, which the role validation has already enforced.
///
/// Every stage library is held in `held` until the creation has returned, on
/// success *and* on failure. Metal's compiler reads the function's library
/// while it builds the program key, and this path historically dropped the
/// fragment library as soon as its `MTLLibrary` binding left scope — the only
/// stage arm that did. The guest's mesh pipelines take exactly this shape
/// (one library per stage, a separate pixel library), so the retention is part
/// of the fix for the compiler crash, not a tidiness pass.
fn create_mesh_pso_stages(
    device: objc::Id,
    key: [u8; 32],
    stages: &[StageLibrary<'_>],
    state: &PipelineState,
) -> Result<CreatedPipeline, RegistryError> {
    let mut held: Vec<ObjcObject> = Vec::with_capacity(stages.len());
    let mesh_stage = stage_with_role(stages, FunctionRole::Mesh)?;
    let (mesh_library, mesh) = stage_function(device, mesh_stage)?;
    held.push(mesh_library);
    // Only a pipeline whose state names a fragment entry has a fragment stage;
    // a depth-only mesh pipeline has none.
    let fragment = match state.fragment_entry.as_deref() {
        Some(_) => {
            let fragment_stage = stage_with_role(stages, FunctionRole::Fragment)?;
            let (fragment_library, fragment) = stage_function(device, fragment_stage)?;
            held.push(fragment_library);
            Some((fragment_stage.entry, fragment))
        }
        None => None,
    };
    let object = match state.object_entry.as_deref() {
        Some(_) => {
            let object_stage = stage_with_role(stages, FunctionRole::Object)?;
            let (object_library, function) = stage_function(device, object_stage)?;
            held.push(object_library);
            Some(function)
        }
        None => None,
    };
    let built = build_mesh_pso(
        device,
        key,
        mesh.as_raw(),
        fragment.as_ref().map(|(_entry, function)| function.as_raw()),
        object.as_ref().map(ObjcObject::as_raw),
        mesh_stage.entry,
        fragment.as_ref().map_or("", |(entry, _function)| *entry),
        state,
    );
    // Released exactly once, after the creation and its failure path.
    drop(held);
    built
}

/// Creates one `MTLRenderPipelineState` with a mesh descriptor.
fn build_mesh_pso(
    device: objc::Id,
    key: [u8; 32],
    mesh: objc::Id,
    fragment: Option<objc::Id>,
    object: Option<objc::Id>,
    mesh_entry: &str,
    fragment_entry: &str,
    state: &PipelineState,
) -> Result<CreatedPipeline, RegistryError> {
    let descriptor_class = objc::class(c"MTLMeshRenderPipelineDescriptor");
    if descriptor_class.is_null() {
        return Err(RegistryError::Unsupported(
            "MTLMeshRenderPipelineDescriptor is unavailable on this host",
        ));
    }
    // SAFETY: `device` is a live MTLDevice; the selector check is a pure query.
    if !unsafe {
        objc::msg_send_responds_to(
            device,
            objc::sel(c"newRenderPipelineStateWithMeshDescriptor:options:reflection:error:"),
        )
    } {
        return Err(RegistryError::Unsupported(
            "MTLDevice does not implement newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
        ));
    }

    let mesh_threads = threadgroup_product(state.mesh_threadgroup).ok_or(
        RegistryError::InvalidState("mesh threadgroup dimensions overflow"),
    )?;
    if mesh_threads == 0 {
        return Err(RegistryError::InvalidState(
            "mesh threadgroup dimensions must be nonzero",
        ));
    }
    let object_threads = threadgroup_product(state.object_threadgroup).ok_or(
        RegistryError::InvalidState("object threadgroup dimensions overflow"),
    )?;
    if object_threads == 0 {
        return Err(RegistryError::InvalidState(
            "object threadgroup dimensions must be nonzero",
        ));
    }
    let max = unsafe { objc::msg_send_mtl_size_0(device, objc::sel(c"maxThreadsPerThreadgroup")) };
    let device_max = max
        .width
        .saturating_mul(max.height)
        .saturating_mul(max.depth)
        .max(1);
    if mesh_threads > device_max || object_threads > device_max {
        return Err(RegistryError::InvalidState(
            "threadgroup size exceeds the device maximum",
        ));
    }

    let raw = unsafe { objc::msg_send_id_0(descriptor_class, objc::sel(c"new")) };
    let descriptor = ObjcObject::from_retained(raw).ok_or_else(|| {
        RegistryError::Metal(MetalError::InternalError(
            "MTLMeshRenderPipelineDescriptor creation returned null".to_string(),
        ))
    })?;
    unsafe {
        objc::msg_send_void_1(descriptor.as_raw(), objc::sel(c"setMeshFunction:"), mesh);
        // A depth-only mesh pipeline sets no fragment function: Metal renders
        // it into the depth attachment alone (no colour attachment below).
        if let Some(fragment) = fragment {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setFragmentFunction:"),
                fragment,
            );
        }
        if let Some(object) = object {
            objc::msg_send_void_1(
                descriptor.as_raw(),
                objc::sel(c"setObjectFunction:"),
                object,
            );
        }
        // Neither `maxTotalThreadsPerMeshThreadgroup` nor
        // `maxTotalThreadsPerObjectThreadgroup` is written here: at their
        // default `0` Metal uses each function's own
        // `[[max_total_threads_per_threadgroup(N)]]`. The per-stage threadgroup
        // sizes in `state` are the draw sizes, and copying them here is what
        // refused 253 distinct mesh pipelines per boot with "Kernel specified
        // max total threads per threadgroup (128) must match compute pipeline
        // specified max total threads per threadgroup (32)". The draw is
        // validated against the resolved maxima after creation.
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setPayloadMemoryLength:"),
            state.payload_memory_length as usize,
        );
        if state.max_total_threadgroups_per_mesh_grid != 0 {
            objc::msg_send_void_usize(
                descriptor.as_raw(),
                objc::sel(c"setMaxTotalThreadgroupsPerMeshGrid:"),
                state.max_total_threadgroups_per_mesh_grid as usize,
            );
        }
    }
    set_attachment_formats(descriptor.as_raw(), state)?;

    let raster_sample_count = descriptor_raster_sample_count(descriptor.as_raw());
    let mut err = objc::empty_id();
    let raw = admitted(
        binary_archive::compile(
            device,
            descriptor.as_raw(),
            binary_archive::Kind::Mesh,
            binary_archive::Key::new(key, 0),
            &mut err,
        ),
        "mesh",
    )?;
    let object = ObjcObject::from_retained(raw).ok_or_else(|| {
        let message = unsafe { objc::nserror_message(err) };
        if fragment_entry.is_empty() {
            RegistryError::Metal(MetalError::CompileFailed(format!(
                "mesh `{mesh_entry}` depth-only pipeline: {message}"
            )))
        } else {
            RegistryError::Metal(MetalError::CompileFailed(format!(
                "mesh `{mesh_entry}` / `{fragment_entry}` pipeline: {message}"
            )))
        }
    })?;
    // The created state resolved each stage's declared maximum; the draw sizes
    // in `state` are validated against them here, by name, so a pipeline whose
    // shader declares 32 total threads and whose draw asks for 128 cannot be
    // inserted and dispatched silently.
    check_draw_within_declared(&object, "mesh", mesh_threads)?;
    if state.object_entry.as_deref().is_some() {
        check_draw_within_declared(&object, "object", object_threads)?;
    }
    let formats = FormatVariants::new(
        &descriptor, state, binary_archive::Kind::Mesh, binary_archive::Key::new(key, 6),
    );
    let depth_only = depth_only_pipeline(
        descriptor, state, binary_archive::Kind::Mesh, binary_archive::Key::new(key, 1),
    );
    Ok(CreatedPipeline {
        object,
        depth_only,
        colour_pass: None,
        formats,
        raster_sample_count,
    })
}

/// Refuses a draw whose threadgroup product exceeds the maximum the created
/// mesh pipeline state resolved from its shader declaration.
///
/// A state that does not implement the property reports no bound (`0`), which
/// skips the check rather than inventing one.
fn check_draw_within_declared(
    state: &ObjcObject,
    stage: &'static str,
    draw: usize,
) -> Result<(), RegistryError> {
    let selector = match stage {
        "object" => c"maxTotalThreadsPerObjectThreadgroup",
        _ => c"maxTotalThreadsPerMeshThreadgroup",
    };
    let selector = objc::sel(selector);
    // SAFETY: `state` is a live MTLRenderPipelineState; the selector check is a
    // pure query and the protocol declares the property as `NSUInteger`.
    if !unsafe { objc::msg_send_responds_to(state.as_raw(), selector) } {
        return Ok(());
    }
    let declared = unsafe { objc::msg_send_usize_0(state.as_raw(), selector) };
    if crate::macos::mesh::draw_exceeds_declared(draw, declared) {
        return Err(RegistryError::ThreadgroupOverflow {
            stage,
            draw,
            declared,
        });
    }
    Ok(())
}

/// Rejects a stage set that cannot describe one pipeline of `stage`'s family.
///
/// Every role must appear exactly once, no other role may appear, and the
/// fragment/object entries must be the ones the [`PipelineState`] blob names, so
/// the created functions and the content key cannot disagree.
fn validate_stage_set(
    stages: &[StageLibrary<'_>],
    expected: &[FunctionRole],
    stage: PipelineStage,
    parsed: &PipelineState,
) -> Result<(), RegistryError> {
    if stages.len() != expected.len() {
        return Err(RegistryError::InvalidState(match stage {
            PipelineStage::Graphics => {
                "graphics pipelines need exactly a vertex and a fragment stage"
            }
            PipelineStage::Mesh => {
                "mesh pipelines need a mesh stage, the fragment stage when the state names a \
                 fragment entry, and the object stage when the state names an object entry"
            }
            PipelineStage::Compute => "compute pipelines need exactly one kernel stage",
        }));
    }
    for role in expected {
        if stages.iter().filter(|entry| entry.role == *role).count() != 1 {
            return Err(RegistryError::InvalidState(
                "a pipeline stage is missing or repeated",
            ));
        }
    }
    if stages.iter().any(|entry| !expected.contains(&entry.role)) {
        return Err(RegistryError::InvalidState(
            "a stage does not belong to this pipeline family",
        ));
    }
    for entry in stages {
        let declared = match entry.role {
            FunctionRole::Fragment => Some(parsed.fragment_entry.as_deref()),
            FunctionRole::Object => Some(parsed.object_entry.as_deref()),
            _ => None,
        };
        if let Some(declared) = declared
            && declared != Some(entry.entry)
        {
            return Err(RegistryError::InvalidState(match entry.role {
                FunctionRole::Fragment => {
                    "the fragment stage entry point does not match the pipeline state"
                }
                _ => "the object stage entry point does not match the pipeline state",
            }));
        }
    }
    Ok(())
}

/// Borrows the stage that plays `role`.
fn stage_with_role<'a, 'b: 'a>(
    stages: &'a [StageLibrary<'b>],
    role: FunctionRole,
) -> Result<&'a StageLibrary<'b>, RegistryError> {
    stages
        .iter()
        .find(|entry| entry.role == role)
        .ok_or(RegistryError::InvalidState("a pipeline stage is missing"))
}

/// Resolves one stage's function inside that stage's own library.
///
/// The library is returned alongside the function so the caller can keep it
/// alive until the pipeline descriptor has consumed the function.
fn stage_function(
    device: objc::Id,
    stage: &StageLibrary<'_>,
) -> Result<(ObjcObject, ObjcObject), RegistryError> {
    let library = load_library(device, stage.metallib, stage.role.label())?;
    let function =
        new_function(&library, stage.entry, stage.role.mtl_function_type()).map_err(|error| {
            match error {
                RegistryError::EntryPointNotFound(_) => RegistryError::MissingStageFunction {
                    stage: stage.role.label(),
                    entry: stage.entry.to_string(),
                },
                other => other,
            }
        })?;
    Ok((library, function))
}

fn set_attachment_formats(
    descriptor: objc::Id,
    state: &PipelineState,
) -> Result<(), RegistryError> {
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "pipeline descriptor colorAttachments is nil".to_string(),
        )));
    }
    // A depth-only pipeline has no fragment function, so it cannot write a
    // colour attachment. A guest PSO may carry the colour formats it would have
    // used in a colour variant; those are inert here and must not reach Metal's
    // descriptor, or the compile fails with "fragment function is nil".
    let depth_only = state
        .fragment_entry
        .as_deref()
        .is_none_or(str::is_empty)
        && state.depth_format.is_some();
    if !depth_only {
        for (index, format) in state.color_formats.iter().enumerate() {
            let (pixel_format, _) = attachment_pixel_format(*format)?;
            let attachment = unsafe {
                objc::msg_send_id_usize(
                    attachments,
                    objc::sel(c"objectAtIndexedSubscript:"),
                    index,
                )
            };
            if attachment.is_null() {
                return Err(RegistryError::Metal(MetalError::InternalError(
                    "colour attachment descriptor is nil".to_string(),
                )));
            }
            unsafe {
                objc::msg_send_void_usize(attachment, objc::sel(c"setPixelFormat:"), pixel_format);
                // Blending is pipeline state in Metal. The shared
                // (`IndependentBlendEnable = FALSE`) form applies entry 0 to
                // every target, exactly like D3D12. `apply_blend_attachment` is
                // the one D3D12 -> MTLBlendFactor/Operation/mask mapping
                // (macos::state).
                if let Some(blend) = state.blend.as_ref() {
                    let entry = if blend.independent_blend {
                        blend.attachments.get(index)
                    } else {
                        blend.attachments.first()
                    };
                    if let Some(entry) = entry {
                        crate::macos::state::apply_blend_attachment(
                            attachment,
                            pixel_format,
                            entry,
                        )?;
                    }
                }
            }
        }
    }
    if !depth_only
        && state
            .blend
            .as_ref()
            .is_some_and(|blend| blend.alpha_to_coverage)
    {
        unsafe {
            objc::msg_send_void_u8(descriptor, objc::sel(c"setAlphaToCoverageEnabled:"), 1);
        }
    }
    if let Some(format) = state.depth_format {
        let (pixel_format, has_stencil) = attachment_pixel_format(format)?;
        unsafe {
            objc::msg_send_void_usize(
                descriptor,
                objc::sel(c"setDepthAttachmentPixelFormat:"),
                pixel_format,
            );
            if has_stencil {
                objc::msg_send_void_usize(
                    descriptor,
                    objc::sel(c"setStencilAttachmentPixelFormat:"),
                    pixel_format,
                );
            }
        }
    }
    Ok(())
}

/// The `MTLPixelFormat` of one pipeline attachment and whether it carries a
/// stencil plane.
///
/// Only formats that can legitimately back a colour or depth attachment are
/// accepted. RGBA16Float is a colour format (`MTLPixelFormatRGBA16Float`,
/// 115), never depth; block-compressed and depth formats stay out of the
/// colour path exactly as before.
fn attachment_pixel_format(format: TextureFormat) -> Result<(usize, bool), RegistryError> {
    if format.is_depth_stencil() {
        return Ok((format.mtl_pixel_format(), format.has_stencil()));
    }
    if format.is_color_render_target() {
        return Ok((format.mtl_pixel_format(), false));
    }
    Err(RegistryError::Unsupported(
        "attachment format is not supported by the render pipeline path",
    ))
}

fn threadgroup_product(dims: [u32; 3]) -> Option<usize> {
    (dims[0] as usize)
        .checked_mul(dims[1] as usize)?
        .checked_mul(dims[2] as usize)
}

fn load_library(
    device: objc::Id,
    metallib: &[u8],
    kind: &'static str,
) -> Result<ObjcObject, RegistryError> {
    let _library = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Library);
    binary_archive::note_library_load();
    if metallib.is_empty() {
        return Err(RegistryError::InvalidMetallib(format!(
            "{kind} metallib bytes are empty"
        )));
    }
    let data = objc::dispatch_data_copy(metallib).ok_or_else(|| {
        RegistryError::InvalidMetallib(format!("{kind} metallib copy allocation failed"))
    })?;
    let mut err = objc::empty_id();
    let raw = unsafe {
        objc::msg_send_id_err(
            device,
            objc::sel(c"newLibraryWithData:error:"),
            data.as_raw(),
            &mut err,
        )
    };
    ObjcObject::from_retained(raw).ok_or_else(|| {
        let message = unsafe { objc::nserror_message(err) };
        RegistryError::InvalidMetallib(format!("{kind} metallib: {message}"))
    })
}

fn new_function(
    library: &ObjcObject,
    entry: &str,
    expected_type: usize,
) -> Result<ObjcObject, RegistryError> {
    let _function = crate::pipeline_timing::Scope::new(crate::pipeline_timing::Bucket::Function);
    binary_archive::note_function_lookup();
    if entry.is_empty() {
        return Err(RegistryError::EntryPointNotFound(String::new()));
    }
    let name = objc::nsstring(entry).ok_or_else(|| {
        RegistryError::Metal(MetalError::InvalidArg("entry point name allocation failed"))
    })?;
    let raw = unsafe {
        objc::msg_send_id_1(
            library.as_raw(),
            objc::sel(c"newFunctionWithName:"),
            name.as_raw(),
        )
    };
    let function = ObjcObject::from_retained(raw)
        .ok_or_else(|| RegistryError::EntryPointNotFound(entry.to_string()))?;
    let actual = unsafe { objc::msg_send_usize_0(function.as_raw(), objc::sel(c"functionType")) };
    if actual != expected_type {
        return Err(RegistryError::EntryPointNotFound(entry.to_string()));
    }
    Ok(function)
}

fn retain(raw: objc::Id) -> Result<ObjcObject, RegistryError> {
    if raw.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "cannot retain a null Metal object".to_string(),
        )));
    }
    let retained = unsafe { objc::msg_send_id_0(raw, objc::sel(c"retain")) };
    ObjcObject::from_retained(retained).ok_or_else(|| {
        RegistryError::Metal(MetalError::InternalError(
            "Metal retain returned null".to_string(),
        ))
    })
}

fn new_texture_descriptor(
    desc: &TextureDesc,
    support: FormatSupport,
) -> Result<ObjcObject, RegistryError> {
    let class = objc::class(c"MTLTextureDescriptor");
    if class.is_null() {
        return Err(RegistryError::Unsupported(
            "MTLTextureDescriptor is unavailable on this host",
        ));
    }
    let raw = unsafe { objc::msg_send_id_0(class, objc::sel(c"new")) };
    let descriptor = ObjcObject::from_retained(raw).ok_or_else(|| {
        RegistryError::Metal(MetalError::InternalError(
            "MTLTextureDescriptor creation returned null".to_string(),
        ))
    })?;
    unsafe {
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setTextureType:"),
            desc.mtl_texture_type(),
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setPixelFormat:"),
            desc.format.mtl_pixel_format_on(support),
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setWidth:"),
            desc.width as usize,
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setHeight:"),
            desc.height as usize,
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setDepth:"),
            desc.depth as usize,
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setMipmapLevelCount:"),
            desc.mip_levels as usize,
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setSampleCount:"),
            desc.sample_count as usize,
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setArrayLength:"),
            desc.array_layers as usize,
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setUsage:"),
            desc.usage.mtl_bits(),
        );
        objc::msg_send_void_usize(
            descriptor.as_raw(),
            objc::sel(c"setStorageMode:"),
            MTL_STORAGE_MODE_PRIVATE,
        );
        if let Some(label) = desc.label.as_deref()
            && let Some(text) = objc::nsstring(label)
            && objc::msg_send_responds_to(descriptor.as_raw(), objc::sel(c"setLabel:"))
        {
            objc::msg_send_void_1(descriptor.as_raw(), objc::sel(c"setLabel:"), text.as_raw());
        }
    }
    Ok(descriptor)
}

fn verify_texture_attributes(
    texture: &ObjcObject,
    desc: &TextureDesc,
    support: FormatSupport,
) -> Result<(), RegistryError> {
    let raw = texture.as_raw();
    let check = |selector, expected: usize| -> Result<(), RegistryError> {
        let actual = unsafe { objc::msg_send_usize_0(raw, objc::sel(selector)) };
        if actual != expected {
            return Err(RegistryError::Metal(MetalError::InternalError(format!(
                "Metal texture attribute `{}` is {actual}, expected {expected}",
                selector.to_string_lossy()
            ))));
        }
        Ok(())
    };
    check(c"textureType", desc.mtl_texture_type())?;
    check(c"pixelFormat", desc.format.mtl_pixel_format_on(support))?;
    check(c"width", desc.width as usize)?;
    check(c"height", desc.height as usize)?;
    check(c"depth", desc.depth as usize)?;
    check(c"mipmapLevelCount", desc.mip_levels as usize)?;
    check(c"sampleCount", desc.sample_count as usize)?;
    check(c"arrayLength", desc.array_layers as usize)
}

/// Proves the live object was allocated with every usage bit the host asked
/// for.
///
/// `MTLTextureUsage` is immutable, so a bit the driver silently dropped would
/// only surface later as a render-pass validation abort. C70 made that failure
/// concrete; this check turns it into a named registration error at creation.
fn verify_texture_usage(
    texture: &ObjcObject,
    expected: TextureUsage,
) -> Result<(), RegistryError> {
    let required = expected.mtl_bits();
    let actual = unsafe { objc::msg_send_usize_0(texture.as_raw(), objc::sel(c"usage")) };
    if actual & required != required {
        return Err(RegistryError::Metal(MetalError::InternalError(format!(
            "Metal texture usage is {actual:#x}, which does not contain the requested \
             allocation bits {required:#x}"
        ))));
    }
    Ok(())
}

/// Bytes per texel for the formats a re-creation can copy.
///
/// Colour formats and block-compressed formats answer through the canonical
/// table. Depth formats carry no `bytes_per_pixel` row because the renderer
/// never pretends a depth texel is a colour channel, so their storage size is
/// named here for the copy metric only; the blit itself moves the subresource
/// and never interprets it. An unmodelled format contributes zero bytes to
/// `usage_recreate_bytes` rather than failing a correct copy.
const fn texture_texel_bytes(format: TextureFormat) -> Option<u64> {
    if let Some(bytes) = format.bytes_per_pixel() {
        return Some(bytes as u64);
    }
    Some(match format {
        TextureFormat::Depth16Unorm => 2,
        TextureFormat::Depth32Float => 4,
        TextureFormat::Depth24Stencil8 => 4,
        TextureFormat::Depth32FloatStencil8 => 8,
        _ => return None,
    })
}

unsafe fn new_texture_view(texture: objc::Id, plan: ViewPlan) -> objc::Id {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, usize, usize, NSRange, NSRange) -> objc::Id;
    // SAFETY: Caller supplies a live MTLTexture and a plan derived from its
    // descriptor. `NSRange` is two `NSUInteger`s, passed per the platform C ABI.
    let f: Fn = unsafe { mem::transmute(objc::msg_send_entry()) };
    // SAFETY: `f` matches the selector's documented argument layout.
    unsafe {
        f(
            texture,
            objc::sel(c"newTextureViewWithPixelFormat:textureType:levels:slices:"),
            plan.pixel_format,
            plan.texture_type,
            plan.levels,
            plan.slices,
        )
    }
}

fn new_render_pass_descriptor(
    view: &TextureView,
    color: [f64; 4],
) -> Result<objc::Id, RegistryError> {
    let class = objc::class(c"MTLRenderPassDescriptor");
    if class.is_null() {
        return Err(RegistryError::Unsupported(
            "MTLRenderPassDescriptor is unavailable on this host",
        ));
    }
    // `renderPassDescriptor` returns an autoreleased object owned by the pool.
    let descriptor = unsafe { objc::msg_send_id_0(class, objc::sel(c"renderPassDescriptor")) };
    if descriptor.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "MTLRenderPassDescriptor creation returned null".to_string(),
        )));
    }
    let attachments = unsafe { objc::msg_send_id_0(descriptor, objc::sel(c"colorAttachments")) };
    if attachments.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "MTLRenderPassDescriptor.colorAttachments is nil".to_string(),
        )));
    }
    let attachment =
        unsafe { objc::msg_send_id_usize(attachments, objc::sel(c"objectAtIndexedSubscript:"), 0) };
    if attachment.is_null() {
        return Err(RegistryError::Metal(MetalError::InternalError(
            "colour attachment descriptor is nil".to_string(),
        )));
    }
    let clear = MTLClearColor {
        red: color[0],
        green: color[1],
        blue: color[2],
        alpha: color[3],
    };
    unsafe {
        objc::msg_send_void_1(attachment, objc::sel(c"setTexture:"), view.raw());
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setLoadAction:"),
            MTL_LOAD_ACTION_CLEAR,
        );
        objc::msg_send_void_usize(
            attachment,
            objc::sel(c"setStoreAction:"),
            MTL_STORE_ACTION_STORE,
        );
        set_clear_color(attachment, clear);
    }
    Ok(descriptor)
}

unsafe fn set_clear_color(attachment: objc::Id, clear: MTLClearColor) {
    type Fn = unsafe extern "C" fn(objc::Id, objc::Sel, MTLClearColor);
    // SAFETY: Caller supplies a live MTLRenderPassColorAttachmentDescriptor and
    // a four-double clear colour, passed per the platform C ABI.
    let f: Fn = unsafe { mem::transmute(objc::msg_send_entry()) };
    // SAFETY: `f` matches `setClearColor:`.
    unsafe { f(attachment, objc::sel(c"setClearColor:"), clear) };
}

/// Level dimensions of a registered description, halved per mip and floored at
/// one texel (the rule `blit` reads from a live texture).
fn level_extent_of(desc: &TextureDesc, level: u32) -> [usize; 3] {
    let shift = level.min(31);
    let half = |value: u32| ((value >> shift).max(1)) as usize;
    [half(desc.width), half(desc.height), half(desc.depth)]
}

unsafe fn copy_texture_to_buffer(
    encoder: objc::Id,
    texture: objc::Id,
    source_slice: usize,
    source_level: usize,
    origin: MTLOrigin,
    size: MTLSize,
    buffer: objc::Id,
    buffer_offset: usize,
    bytes_per_row: usize,
) {
    type Fn = unsafe extern "C" fn(
        objc::Id,
        objc::Sel,
        objc::Id,
        usize,
        usize,
        MTLOrigin,
        MTLSize,
        objc::Id,
        usize,
        usize,
        usize,
    );
    // SAFETY: Caller supplies a live blit encoder and live Metal objects; the
    // per-image stride is `0` for a single image.
    let f: Fn = unsafe { mem::transmute(objc::msg_send_entry()) };
    // SAFETY: Argument layout matches the selector declaration.
    unsafe {
        f(
            encoder,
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
        );
    }
}

/// Copies one whole slice/level of a texture into another.
///
/// Metal's texture-to-texture blit moves the complete subresource, including
/// both planes of a combined depth/stencil format, so a re-created generation
/// preserves every aspect without the host interpreting texels.
unsafe fn copy_texture_to_texture(
    encoder: objc::Id,
    source: objc::Id,
    source_slice: usize,
    source_level: usize,
    destination: objc::Id,
    destination_slice: usize,
    destination_level: usize,
    origin: MTLOrigin,
    size: MTLSize,
) {
    type Fn = unsafe extern "C" fn(
        objc::Id,
        objc::Sel,
        objc::Id,
        usize,
        usize,
        MTLOrigin,
        MTLSize,
        objc::Id,
        usize,
        usize,
        MTLOrigin,
    );
    // SAFETY: Caller supplies a live blit encoder and two live textures with
    // the same geometry; `origin` and `size` are the whole level of one slice.
    let f: Fn = unsafe { mem::transmute(objc::msg_send_entry()) };
    // SAFETY: Argument layout matches the selector declaration.
    unsafe {
        f(
            encoder,
            objc::sel(c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            source,
            source_slice,
            source_level,
            origin,
            size,
            destination,
            destination_slice,
            destination_level,
            origin,
        );
    }
}

/// How long a registry diagnostic/dispatch wait may block before it is named.
const REGISTRY_COMPLETION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// Poll interval of a bounded registry completion wait.
const REGISTRY_COMPLETION_POLL: std::time::Duration = std::time::Duration::from_micros(250);
/// `MTLCommandBufferStatusError`.
const MTL_COMMAND_BUFFER_STATUS_ERROR: usize = 5;

/// Waits for a command buffer without an unbounded `waitUntilCompleted`.
///
/// Polls the status with a sleep (never a busy spin) and returns a named
/// timeout after [`REGISTRY_COMPLETION_TIMEOUT`], so a wedged queue fails the
/// caller instead of hanging the process. Registry work is host-side
/// diagnostics and registry compute; the frame path never waits here.
fn wait_for_completion(cb: objc::Id, what: &'static str) -> Result<(), RegistryError> {
    let started = std::time::Instant::now();
    loop {
        let status = unsafe { objc::msg_send_usize_0(cb, objc::sel(c"status")) };
        if status == MTL_COMMAND_BUFFER_STATUS_COMPLETED {
            return Ok(());
        }
        if status == MTL_COMMAND_BUFFER_STATUS_ERROR {
            let err = unsafe { objc::msg_send_id_0(cb, objc::sel(c"error")) };
            let message = unsafe { objc::nserror_message(err) };
            return Err(RegistryError::Metal(MetalError::InternalError(format!(
                "{what} failed (status={status}): {message}"
            ))));
        }
        if started.elapsed() >= REGISTRY_COMPLETION_TIMEOUT {
            return Err(RegistryError::Metal(MetalError::InternalError(format!(
                "{what} timed out after {} ms waiting for the GPU (status={status})",
                REGISTRY_COMPLETION_TIMEOUT.as_millis()
            ))));
        }
        std::thread::sleep(REGISTRY_COMPLETION_POLL);
    }
}

#[cfg(test)]
mod format_variant_tests {
    use super::format_variant_admissible;

    /// Cycle 76: the admission rule for a colour-format variant.
    #[test]
    fn a_variant_is_admitted_only_within_an_output_class() {
        // The live pair: RGBA8 -> ABGR4 in slot 1, both float-class.
        assert!(format_variant_admissible(&[55, 70, 13], &[55, 42, 13]));
        // Float to unsigned integer changes the output class.
        assert!(!format_variant_admissible(&[55, 70, 13], &[55, 13, 13]));
        // Unsigned to signed changes the output class.
        assert!(!format_variant_admissible(&[13], &[14]));
        // Block-compressed (BC7, 152) and depth (252) are never colour targets.
        assert!(!format_variant_admissible(&[70], &[152]));
        assert!(!format_variant_admissible(&[70], &[252]));
        // Identical formats need no variant; a count change is not a variant.
        assert!(!format_variant_admissible(&[70, 13], &[70, 13]));
        assert!(!format_variant_admissible(&[70, 13], &[70]));
        // Unsigned to unsigned (R8Uint -> RGBA8Uint) keeps the class.
        assert!(format_variant_admissible(&[13], &[73]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macos::vertex_layout::{
        VERTEX_LAYOUT_HEADER_LEN, VERTEX_LAYOUT_MAGIC, VERTEX_LAYOUT_VERSION_3, VertexAttribute,
        VertexFormat,
    };

    fn desc() -> TextureDesc {
        TextureDesc {
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 1,
            sample_count: 1,
            array_layers: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::sampled(),
            label: None,
        }
    }

    /// A depth-only (pixel-less) mesh state is accepted; every other shape
    /// keeps its named refusal. No GPU object is created here.
    #[test]
    fn a_depth_only_mesh_state_is_accepted_and_colour_shapes_are_not_weakened() {
        // No fragment entry, no colour attachment, a depth attachment: the
        // descriptor a shadow map or Z-prepass needs.
        let state = PipelineState {
            color_formats: Vec::new(),
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: None,
            ..PipelineState::default()
        };
        require_entries(&state, PipelineStage::Mesh).expect("a depth-only mesh pipeline is valid");

        // With an object entry the same holds.
        let mut with_object = state.clone();
        with_object.object_entry = Some("as_main".to_string());
        require_entries(&with_object, PipelineStage::Mesh)
            .expect("a depth-only mesh+object pipeline is valid");

        // Depth-only needs a depth attachment.
        let mut no_depth = state.clone();
        no_depth.depth_format = None;
        assert!(matches!(
            require_entries(&no_depth, PipelineStage::Mesh),
            Err(RegistryError::InvalidState(why)) if why.contains("depth attachment")
        ));

        // A fragment-less pipeline cannot claim a colour attachment (there is
        // nothing to write it).
        let mut colour = state.clone();
        colour.color_formats = vec![TextureFormat::Rgba8Unorm];
        assert!(matches!(
            require_entries(&colour, PipelineStage::Mesh),
            Err(RegistryError::InvalidState(why)) if why.contains("cannot write a colour")
        ));

        // A graphics state with no fragment stage is accepted only when it is
        // a depth-only shape: no colour attachment and one depth format.
        let depth_only_graphics = PipelineState {
            color_formats: Vec::new(),
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: None,
            ..PipelineState::default()
        };
        require_entries(&depth_only_graphics, PipelineStage::Graphics)
            .expect("a depth-only graphics pipeline is valid");

        // A graphics state with no fragment stage and no depth attachment has
        // nothing to render into: it stays a named refusal even when it carries
        // a (then inert) colour format.
        let graphics = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: None,
            ..PipelineState::default()
        };
        assert!(matches!(
            require_entries(&graphics, PipelineStage::Graphics),
            Err(RegistryError::InvalidState(why)) if why.contains("depth attachment")
        ));
        // Stale RTV formats with the depth/stencil state of a real depth pass
        // are inert without a pixel stage: the depth-only pipeline must
        // register and write depth, with no colour attachment in its Metal
        // descriptor.
        let mut stale_colour = depth_only_graphics.clone();
        stale_colour.color_formats = vec![TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm];
        stale_colour.depth_stencil = Some(test_depth_stencil());
        require_entries(&stale_colour, PipelineStage::Graphics)
            .expect("stale colour formats are inert without a pixel stage");
        // Without that state the colour shape is not provably inert and keeps
        // the historical named refusal.
        let mut unproved_colour = depth_only_graphics.clone();
        unproved_colour.color_formats = vec![TextureFormat::Rgba8Unorm];
        assert!(matches!(
            require_entries(&unproved_colour, PipelineStage::Graphics),
            Err(RegistryError::InvalidState(why)) if why.contains("cannot write a colour")
        ));
        // A depth-only graphics pipeline needs its depth attachment.
        let mut no_depth = depth_only_graphics.clone();
        no_depth.depth_format = None;
        assert!(matches!(
            require_entries(&no_depth, PipelineStage::Graphics),
            Err(RegistryError::InvalidState(why)) if why.contains("depth attachment")
        ));
        // Blend is also inert without a fragment stage once the depth/stencil
        // state proves the PSO is a real depth pass; it is dropped from the
        // descriptor rather than refusing a legal depth-only pipeline.
        let mut blended = depth_only_graphics.clone();
        blended.depth_stencil = Some(test_depth_stencil());
        blended.blend = Some(test_blend(true, BlendFactor::One, BlendFactor::Zero));
        require_entries(&blended, PipelineStage::Graphics)
            .expect("blend is inert without a colour attachment");
        // Without that evidence blend keeps its own refusal.
        let mut unproved_blend = depth_only_graphics.clone();
        unproved_blend.blend = Some(test_blend(true, BlendFactor::One, BlendFactor::Zero));
        assert!(matches!(
            require_entries(&unproved_blend, PipelineStage::Graphics),
            Err(RegistryError::InvalidState(why)) if why.contains("blend")
        ));
        let no_colour = PipelineState {
            color_formats: Vec::new(),
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: Some("ps_main".to_string()),
            ..PipelineState::default()
        };
        assert!(matches!(
            require_entries(&no_colour, PipelineStage::Graphics),
            Err(RegistryError::InvalidState(why)) if why.contains("1..=8 colour")
        ));
    }

    /// The mesh stage-role list follows the state: a pixel-less state expects
    /// no fragment stage, so a frame that carries one is refused and a frame
    /// with only the mesh (and optional object) stage is accepted.
    #[test]
    fn the_mesh_stage_roles_follow_the_pixel_less_state() {
        let state = PipelineState {
            color_formats: Vec::new(),
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: None,
            object_entry: None,
            ..PipelineState::default()
        };
        let mesh = StageLibrary {
            role: FunctionRole::Mesh,
            metallib: &[],
            entry: "ms_main",
        };
        validate_stage_set(&[mesh], &[FunctionRole::Mesh], PipelineStage::Mesh, &state)
            .expect("a lone mesh stage is a depth-only mesh pipeline");
        let extra = StageLibrary {
            role: FunctionRole::Fragment,
            metallib: &[],
            entry: "ps_main",
        };
        assert!(matches!(
            validate_stage_set(
                &[mesh, extra],
                &[FunctionRole::Mesh],
                PipelineStage::Mesh,
                &state
            ),
            Err(RegistryError::InvalidState(_))
        ));
    }

    /// The graphics role list is `[vertex]` for a depth-only state and
    /// `[vertex, fragment]` when the state names a fragment entry.
    #[test]
    fn the_graphics_stage_roles_follow_the_depth_only_state() {
        let depth_only = PipelineState {
            color_formats: Vec::new(),
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: None,
            ..PipelineState::default()
        };
        let vertex = StageLibrary {
            role: FunctionRole::Vertex,
            metallib: &[],
            entry: "vs_main",
        };
        validate_stage_set(
            &[vertex],
            &[FunctionRole::Vertex],
            PipelineStage::Graphics,
            &depth_only,
        )
        .expect("a lone vertex stage is a depth-only graphics pipeline");

        let with_fragment = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("ps_main".to_string()),
            ..PipelineState::default()
        };
        let vertex = StageLibrary {
            role: FunctionRole::Vertex,
            metallib: &[],
            entry: "vs_main",
        };
        let fragment = StageLibrary {
            role: FunctionRole::Fragment,
            metallib: &[],
            entry: "ps_main",
        };
        validate_stage_set(
            &[vertex, fragment],
            &[FunctionRole::Vertex, FunctionRole::Fragment],
            PipelineStage::Graphics,
            &with_fragment,
        )
        .expect("a colour graphics pipeline still carries both stages");
    }

    #[test]
    fn the_external_write_counter_is_per_texture_and_saturates() {
        let mut counter = ExternalWriteCounter::default();
        assert_eq!(counter.count(), 0);
        assert_eq!(counter.note(), 1);
        assert_eq!(counter.note(), 2);
        assert_eq!(counter.count(), 2);
        counter.writes = u64::MAX;
        assert_eq!(counter.note(), u64::MAX, "the count saturates, never wraps");
        assert_eq!(counter.count(), u64::MAX);
    }

    #[test]
    fn a_descriptor_level_extent_halves_and_floors_at_one() {
        let mut target = desc();
        target.width = 64;
        target.height = 32;
        target.depth = 8;
        assert_eq!(level_extent_of(&target, 0), [64, 32, 8]);
        assert_eq!(level_extent_of(&target, 1), [32, 16, 4]);
        assert_eq!(level_extent_of(&target, 3), [8, 4, 1]);
        assert_eq!(level_extent_of(&target, 9), [1, 1, 1]);
    }

    #[test]
    fn every_declared_format_maps_to_a_distinct_metal_pixel_format() {
        let formats = [
            (TextureFormat::Bc1Rgba, 130),
            (TextureFormat::Bc2Rgba, 132),
            (TextureFormat::Bc3Rgba, 134),
            (TextureFormat::Bc4Rgba, 140),
            (TextureFormat::Bc5Rgba, 142),
            (TextureFormat::Bc6hRgbUf16, 151),
            (TextureFormat::Bc7Rgba, 152),
            (TextureFormat::Rgba8Unorm, 70),
            (TextureFormat::Rgba8Srgb, 71),
            (TextureFormat::Bgra8Unorm, 80),
            (TextureFormat::Rgba16Float, 115),
            (TextureFormat::Rg11g11b10Float, 92),
            (TextureFormat::Rgb10a2Unorm, 90),
            (TextureFormat::R32Float, 55),
            (TextureFormat::R32Uint, 53),
            (TextureFormat::R32Sint, 54),
            (TextureFormat::R16Float, 25),
            (TextureFormat::Depth32Float, 252),
            (TextureFormat::Depth24Stencil8, 255),
            (TextureFormat::Depth32FloatStencil8, 260),
        ];
        let mut seen = std::collections::HashSet::new();
        for (format, mtl) in formats {
            assert_eq!(format.mtl_pixel_format(), mtl, "{format:?}");
            assert!(seen.insert(mtl), "duplicate MTLPixelFormat {mtl}");
            assert_eq!(TextureFormat::from_code(format.code()), Some(format));
        }
        assert_eq!(TextureFormat::from_code(200), None);
    }

    /// A 2560x1440 RGBA16Float colour target (the title's format-10
    /// back-buffer) is a valid registry texture and a valid 115 attachment;
    /// no GPU is touched.
    #[test]
    fn a_2560x1440_rgba16_float_colour_target_is_accepted() {
        let mut target = desc();
        target.width = 2560;
        target.height = 1440;
        target.format = TextureFormat::Rgba16Float;
        target.usage = TextureUsage::color_attachment();
        assert!(target.validate().is_ok());
        assert!(matches!(
            attachment_pixel_format(target.format),
            Ok((115, false))
        ));
    }

    /// ADR-042: every canonical `MTLTextureType` value is what Metal.framework
    /// declares, and the one table distinguishes all nine cases. The old
    /// table was shifted from `Cube` on (`Cube` 6, `CubeArray` 7, `3D` 8), so
    /// a 3D resource became a multisample array.
    #[test]
    fn mtl_texture_type_matches_the_canonical_metal_enum() {
        use TextureDimension::{Cube, CubeArray, D1, D2, D2Array, D3};

        assert_eq!(MTL_TEXTURE_TYPE_1D, 0);
        assert_eq!(MTL_TEXTURE_TYPE_1D_ARRAY, 1);
        assert_eq!(MTL_TEXTURE_TYPE_2D, 2);
        assert_eq!(MTL_TEXTURE_TYPE_2D_ARRAY, 3);
        assert_eq!(MTL_TEXTURE_TYPE_2D_MULTISAMPLE, 4);
        assert_eq!(MTL_TEXTURE_TYPE_CUBE, 5);
        assert_eq!(MTL_TEXTURE_TYPE_CUBE_ARRAY, 6);
        assert_eq!(MTL_TEXTURE_TYPE_3D, 7);
        assert_eq!(MTL_TEXTURE_TYPE_2D_MULTISAMPLE_ARRAY, 8);

        // D1, D1Array, D2, D2Array, D2 multisample, 2D multisample array,
        // Cube, CubeArray and D3, in that order.
        assert_eq!(canonical_texture_type(D1, 1, 1), 0);
        assert_eq!(canonical_texture_type(D1, 1, 2), 1);
        assert_eq!(canonical_texture_type(D2, 1, 1), 2);
        assert_eq!(canonical_texture_type(D2Array, 1, 4), 3);
        assert_eq!(canonical_texture_type(D2, 4, 1), 4);
        assert_eq!(canonical_texture_type(D2Array, 4, 4), 8);
        assert_eq!(canonical_texture_type(Cube, 1, 6), 5);
        assert_eq!(canonical_texture_type(CubeArray, 1, 12), 6);
        assert_eq!(canonical_texture_type(D3, 1, 1), 7);

        // A single layer of an arrayable dimension is the plain 2D type, and a
        // six-layer cube array is one cube, never the shifted 3D value.
        assert_eq!(canonical_texture_type(D2Array, 1, 1), 2);
        assert_eq!(canonical_texture_type(CubeArray, 1, 6), 5);
        assert_eq!(canonical_texture_type(D2Array, 4, 1), 4);
    }

    /// Boot #11/#12's 33x33x33 `R16G16B16A16_FLOAT` unordered-access volume
    /// (ADR-042): one mip, one array layer, depth 33, and `MTLTextureType3D`
    /// (7). The old table sent 8 (`MTLTextureType2DMultisampleArray`), which
    /// the host refused/asserted on. No GPU is touched here.
    #[test]
    fn a_33x33x33_fp16_uav_volume_is_a_3d_texture() {
        let mut volume = desc();
        volume.width = 33;
        volume.height = 33;
        volume.depth = 33;
        volume.mip_levels = 1;
        volume.array_layers = 1;
        volume.dimension = TextureDimension::D3;
        volume.format = TextureFormat::Rgba16Float;
        volume.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        };

        assert!(volume.validate().is_ok());
        assert_eq!(volume.mtl_texture_type(), MTL_TEXTURE_TYPE_3D);
        assert_eq!(volume.mtl_texture_type(), 7);
        assert_eq!(volume.depth, 33);
        assert_eq!(volume.array_layers, 1);
        let uav = ViewPlan::resolve(
            &volume,
            TextureViewKind::Uav,
            TextureSubresource::single(0, 0),
        )
        .expect("a 33x33x33 FP16 UAV volume must resolve");
        assert_eq!(uav.texture_type, 7);
        assert_eq!(
            uav.levels,
            NSRange {
                location: 0,
                length: 1
            }
        );
        assert_eq!(
            uav.slices,
            NSRange {
                location: 0,
                length: 1
            }
        );
    }

    /// The Boot #2b compute-storage target (1280x720 R32_UINT) is both a
    /// colour attachment (RTV, Metal 53) and a shader-written storage target
    /// (UAV); R32_SINT is its signed sibling (Metal 54). No GPU is touched.
    #[test]
    fn a_1280x720_r32_uint_storage_colour_target_is_accepted() {
        let mut target = desc();
        target.width = 1280;
        target.height = 720;
        target.format = TextureFormat::R32Uint;
        target.usage = TextureUsage::color_attachment();
        assert!(target.validate().is_ok());
        assert!(matches!(
            attachment_pixel_format(target.format),
            Ok((53, false))
        ));

        let mut storage = target.clone();
        storage.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: true,
            depth_stencil: false,
        };
        assert!(storage.validate().is_ok());
        assert!(
            ViewPlan::resolve(
                &storage,
                TextureViewKind::Uav,
                TextureSubresource::single(0, 0),
            )
            .is_ok(),
            "an R32_UINT storage target must bind as a UAV"
        );
        assert!(
            ViewPlan::resolve(
                &storage,
                TextureViewKind::Rtv,
                TextureSubresource::single(0, 0),
            )
            .is_ok(),
            "an R32_UINT storage target is also a colour attachment"
        );

        target.format = TextureFormat::R32Sint;
        assert!(target.validate().is_ok());
        assert!(matches!(
            attachment_pixel_format(target.format),
            Ok((54, false))
        ));
    }

    #[test]
    fn texture_descriptor_rejects_inconsistent_geometry() {
        assert!(desc().validate().is_ok());

        let mut zero = desc();
        zero.width = 0;
        assert!(matches!(
            zero.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut huge = desc();
        huge.width = crate::macos::texture::MAX_TEXTURE_DIMENSION_2D + 1;
        assert!(matches!(
            huge.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut one_d = desc();
        one_d.dimension = TextureDimension::D1;
        one_d.height = 2;
        assert!(matches!(
            one_d.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut cube = desc();
        cube.dimension = TextureDimension::Cube;
        cube.array_layers = 6;
        assert!(cube.validate().is_ok());
        cube.array_layers = 5;
        assert!(matches!(
            cube.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut cube_array = desc();
        cube_array.dimension = TextureDimension::CubeArray;
        cube_array.array_layers = 12;
        assert!(cube_array.validate().is_ok());
        cube_array.array_layers = 7;
        assert!(matches!(
            cube_array.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut volume = desc();
        volume.dimension = TextureDimension::D3;
        volume.depth = 16;
        assert!(volume.validate().is_ok());
        volume.usage = TextureUsage::color_attachment();
        assert!(matches!(
            volume.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut msaa = desc();
        msaa.sample_count = 3;
        assert!(matches!(
            msaa.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));
        msaa.sample_count = 4;
        msaa.mip_levels = 2;
        assert!(matches!(
            msaa.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut no_usage = desc();
        no_usage.usage = TextureUsage::default();
        assert!(matches!(
            no_usage.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut mips = desc();
        mips.mip_levels = 7;
        assert!(mips.validate().is_ok());
        mips.mip_levels = 8;
        assert!(matches!(
            mips.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));
    }

    #[test]
    fn texture_descriptor_rejects_mismatched_format_usage() {
        let mut depth_as_color = desc();
        depth_as_color.format = TextureFormat::Depth32Float;
        depth_as_color.usage = TextureUsage::color_attachment();
        assert!(matches!(
            depth_as_color.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut color_as_depth = desc();
        color_as_depth.usage = TextureUsage::depth_attachment();
        assert!(matches!(
            color_as_depth.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));

        let mut depth = desc();
        depth.format = TextureFormat::Depth32Float;
        depth.usage = TextureUsage::depth_attachment();
        assert!(depth.validate().is_ok());

        let mut bc_small = desc();
        bc_small.format = TextureFormat::Bc1Rgba;
        bc_small.width = 6;
        bc_small.height = 8;
        assert!(matches!(
            bc_small.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));
        bc_small.width = 8;
        assert!(bc_small.validate().is_ok());

        let mut bc_write = desc();
        bc_write.format = TextureFormat::Bc7Rgba;
        bc_write.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        };
        assert!(matches!(
            bc_write.validate(),
            Err(RegistryError::InvalidDesc(_))
        ));
    }

    #[test]
    fn view_resolution_rejects_out_of_range_and_wrong_usage() {
        let texture = desc();
        assert!(
            ViewPlan::resolve(
                &texture,
                TextureViewKind::Rtv,
                TextureSubresource::single(0, 0)
            )
            .is_err()
        );
        assert!(
            ViewPlan::resolve(
                &texture,
                TextureViewKind::Srv,
                TextureSubresource::single(0, 0)
            )
            .is_ok()
        );
        assert!(matches!(
            ViewPlan::resolve(
                &texture,
                TextureViewKind::Srv,
                TextureSubresource::single(1, 0)
            ),
            Err(RegistryError::InvalidSubresource(_))
        ));
        assert!(matches!(
            ViewPlan::resolve(
                &texture,
                TextureViewKind::Srv,
                TextureSubresource {
                    base_mip_level: 0,
                    mip_level_count: 1,
                    base_array_layer: 1,
                    array_layer_count: 1,
                }
            ),
            Err(RegistryError::InvalidSubresource(_))
        ));

        let mut color = desc();
        color.usage = TextureUsage::color_attachment();
        let rtv = ViewPlan::resolve(
            &color,
            TextureViewKind::Rtv,
            TextureSubresource::single(0, 0),
        )
        .expect("an RTV over a colour target is valid");
        assert_eq!(rtv.texture_type, MTL_TEXTURE_TYPE_2D);
        assert!(matches!(
            ViewPlan::resolve(
                &color,
                TextureViewKind::Dsv,
                TextureSubresource::single(0, 0)
            ),
            Err(RegistryError::Unsupported(_))
        ));

        let mut depth = desc();
        depth.format = TextureFormat::Depth32Float;
        depth.usage = TextureUsage::depth_attachment();
        assert!(
            ViewPlan::resolve(
                &depth,
                TextureViewKind::Dsv,
                TextureSubresource::single(0, 0)
            )
            .is_ok()
        );
        assert!(matches!(
            ViewPlan::resolve(
                &depth,
                TextureViewKind::Rtv,
                TextureSubresource::single(0, 0)
            ),
            Err(RegistryError::Unsupported(_))
        ));

        let mut storage = desc();
        storage.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        };
        let uav = ViewPlan::resolve(
            &storage,
            TextureViewKind::Uav,
            TextureSubresource::single(0, 0),
        )
        .expect("a UAV over a shader-written 2D texture is valid");
        assert_eq!(uav.texture_type, MTL_TEXTURE_TYPE_2D);
        assert!(matches!(
            ViewPlan::resolve(
                &storage,
                TextureViewKind::Uav,
                TextureSubresource {
                    base_mip_level: 0,
                    mip_level_count: 2,
                    base_array_layer: 0,
                    array_layer_count: 1,
                }
            ),
            Err(RegistryError::InvalidSubresource(_))
        ));
    }

    #[test]
    fn texture_alias_index_preserves_multiple_handle_memberships() {
        let mut census = TextureObjectCensus::default();
        for (object, handle) in [(1, 21), (2, 22), (3, 21), (3, 22), (4, 23)] {
            note_texture_registration(&mut census, object, handle);
        }
        assert!(!registered_textures_share_handle(&census, 1, 2));
        assert!(registered_textures_share_handle(&census, 1, 3));
        assert!(registered_textures_share_handle(&census, 3, 2));
        assert!(!registered_textures_share_handle(&census, 3, 4));
        assert!(!registered_textures_share_handle(&census, 3, 5));
        assert_eq!(census.registration_order[&3].ordinal, 2);
    }

    #[test]
    fn pipeline_key_is_length_prefixed_and_changes_on_one_byte() {
        let metallib = b"METALLIB".to_vec();
        let state = b"STATE".to_vec();
        let base = PipelineKey::from_parts(&metallib, "main", PipelineStage::Compute, &state);
        assert_eq!(
            base,
            PipelineKey::from_parts(&metallib, "main", PipelineStage::Compute, &state)
        );
        assert_eq!(base.digest_hex().len(), 64);

        let mut byte = metallib.clone();
        byte[0] ^= 1;
        assert_ne!(
            base,
            PipelineKey::from_parts(&byte, "main", PipelineStage::Compute, &state)
        );

        let mut one_state = state.clone();
        one_state[0] ^= 1;
        assert_ne!(
            base,
            PipelineKey::from_parts(&metallib, "main", PipelineStage::Compute, &one_state)
        );
        assert_ne!(
            base,
            PipelineKey::from_parts(&metallib, "maiN", PipelineStage::Compute, &state)
        );
        assert_ne!(
            base,
            PipelineKey::from_parts(&metallib, "main", PipelineStage::Graphics, &state)
        );

        // Length prefixing keeps part boundaries unambiguous.
        let split_a = PipelineKey::from_parts(b"ab", "c", PipelineStage::Compute, b"");
        let split_b = PipelineKey::from_parts(b"a", "bc", PipelineStage::Compute, b"");
        assert_ne!(split_a, split_b);
    }

    fn test_blend(enable: bool, src: BlendFactor, dst: BlendFactor) -> BlendState {
        BlendState {
            independent_blend: false,
            alpha_to_coverage: false,
            attachments: vec![BlendAttachment {
                enable,
                src_color: src,
                dst_color: dst,
                color_op: BlendOperation::Add,
                src_alpha: BlendFactor::One,
                dst_alpha: BlendFactor::Zero,
                alpha_op: BlendOperation::Add,
                write_mask: 0x0f,
            }],
        }
    }

    fn test_depth_stencil() -> DepthStencilState {
        let face = StencilFaceState {
            fail: StencilOperation::Keep,
            depth_fail: StencilOperation::IncrSat,
            pass: StencilOperation::Replace,
            func: CompareFunction::LessEqual,
            read_mask: 0x7f,
            write_mask: 0x0f,
        };
        DepthStencilState {
            depth_enable: true,
            depth_write: true,
            depth_func: CompareFunction::Less,
            stencil_enable: true,
            front: face,
            back: face,
        }
    }

    fn test_rasterizer() -> RasterizerState {
        RasterizerState {
            fill: FillMode::Wireframe,
            cull: CullMode::Front,
            front_face: FrontFaceWinding::CounterClockwise,
            depth_bias: -8,
            slope_scaled_depth_bias: 2.5,
            depth_bias_clamp: 0.25,
            depth_clip: false,
        }
    }

    #[test]
    fn pipeline_state_round_trips_and_rejects_malformed_blobs() {
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm, TextureFormat::Bgra8Unorm],
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: Some("fs_main".to_string()),
            object_entry: Some("obj_main".to_string()),
            mesh_threadgroup: [32, 1, 1],
            object_threadgroup: [8, 1, 1],
            payload_memory_length: 128,
            max_total_threadgroups_per_mesh_grid: 4,
            blend: Some(test_blend(
                true,
                BlendFactor::SrcAlpha,
                BlendFactor::InvSrcAlpha,
            )),
            depth_stencil: Some(test_depth_stencil()),
            rasterizer: Some(test_rasterizer()),
            ..PipelineState::default()
        };
        let encoded = state.encode(PipelineStage::Mesh);
        assert_eq!(PipelineState::decode(&encoded).unwrap(), state);
        assert_eq!(
            PipelineState::decode_for(&encoded, PipelineStage::Mesh).unwrap(),
            state
        );
        assert!(matches!(
            PipelineState::decode_for(&encoded, PipelineStage::Graphics),
            Err(RegistryError::InvalidState(_))
        ));
        assert_eq!(encoded[..4], *b"VPS2");

        let mut truncated = encoded.clone();
        truncated.pop();
        assert!(matches!(
            PipelineState::decode(&truncated),
            Err(RegistryError::InvalidState(_))
        ));
        // Every prefix of a VPS2 blob is a typed error, never a panic.
        for cut in 0..encoded.len() {
            assert!(
                matches!(
                    PipelineState::decode(&encoded[..cut]),
                    Err(RegistryError::InvalidState(_))
                ),
                "a {cut}-byte VPS2 prefix must be rejected"
            );
        }

        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            PipelineState::decode(&trailing),
            Err(RegistryError::InvalidState(_))
        ));

        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            PipelineState::decode(&bad_magic),
            Err(RegistryError::InvalidState(_))
        ));

        let mut bad_stage = encoded.clone();
        bad_stage[4] = 9;
        assert!(matches!(
            PipelineState::decode(&bad_stage),
            Err(RegistryError::InvalidState(_))
        ));

        // A VPS1 blob is still accepted and means the scaffold's default state.
        let v1 = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            depth_format: Some(TextureFormat::Depth32Float),
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        assert_eq!(v1[..4], *b"VPS1");
        let decoded_v1 = PipelineState::decode(&v1).expect("VPS1 stays decodable");
        assert!(decoded_v1.blend.is_none());
        assert!(decoded_v1.depth_stencil.is_none());
        assert!(decoded_v1.rasterizer.is_none());

        let empty = PipelineState::default();
        let empty_bytes = empty.encode(PipelineStage::Compute);
        assert_eq!(empty_bytes[..4], *b"VPS1");
        assert_eq!(PipelineState::decode(&empty_bytes).unwrap(), empty);
    }

    #[test]
    fn pipeline_state_carries_an_appended_vertex_layout() {
        let float4 = VertexFormat::with_components(VertexFormat::FLOAT, 4).unwrap();
        let layout = VertexLayout::from_attributes(vec![
            VertexAttribute {
                index: 0,
                format: float4,
                offset: 0,
                buffer_index: 0,
                stride: 32,
            },
            VertexAttribute {
                index: 1,
                format: float4,
                offset: 16,
                buffer_index: 0,
                stride: 32,
            },
        ])
        .expect("two float4 attributes");
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            vertex_layout: Some(layout.clone()),
            ..PipelineState::default()
        };
        let encoded = state.encode(PipelineStage::Graphics);
        let decoded = PipelineState::decode_for(&encoded, PipelineStage::Graphics).unwrap();
        assert_eq!(decoded.vertex_layout, Some(layout));
        // The chunk is at the very end and keeps the VPS1 header.
        assert_eq!(&encoded[..4], b"VPS1");
        let magic = encoded
            .windows(4)
            .position(|window| window == VERTEX_LAYOUT_MAGIC)
            .expect("the encoded state carries a vertex layout chunk");
        assert_eq!(&encoded[magic..magic + 4], &VERTEX_LAYOUT_MAGIC);
        assert_eq!(encoded[magic + 5], 2, "two attributes are encoded");

        // A state without a layout still decodes with no descriptor.
        let plain = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        assert_eq!(PipelineState::decode(&plain).unwrap().vertex_layout, None);

        // A chunk format outside the supported set is a named RegistryError.
        let mut corrupt = encoded.clone();
        corrupt[magic + VERTEX_LAYOUT_HEADER_LEN + 1] = 0x31;
        assert!(matches!(
            PipelineState::decode(&corrupt),
            Err(RegistryError::UnsupportedVertexFormat(0x31))
        ));
    }

    #[test]
    fn a_blob_carrying_a_provenance_tail_decodes_to_the_exact_row() {
        use PositionChannelSource::{Absent, DefaultOne, DefaultZero, Program, Unsourced};

        let provenance = PositionProvenance {
            pos0_exported: true,
            reads_root_cbv: true,
            reads_memory_space: false,
            reads_stage_in: true,
            reads_vertex_id: false,
            channels: [Program, Program, DefaultZero, DefaultOne],
            written_mask: 0b0011,
        };
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            position_provenance: Some(provenance),
            ..PipelineState::default()
        };
        let encoded = state.encode(PipelineStage::Graphics);
        // The chunk is exactly 11 bytes at the very end.
        assert_eq!(&encoded[encoded.len() - 11..encoded.len() - 7], b"VMPP");
        assert_eq!(encoded[encoded.len() - 7], POSITION_PROVENANCE_VERSION);
        let decoded = PipelineState::decode_for(&encoded, PipelineStage::Graphics).unwrap();
        assert_eq!(decoded.position_provenance(), Some(&provenance));
        assert!(!decoded.position_provenance().unwrap().any_unsourced());

        // A blob with no tail publishes no row, never an error.
        let plain = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        };
        let plain_bytes = plain.encode(PipelineStage::Graphics);
        let plain_decoded = PipelineState::decode(&plain_bytes).unwrap();
        assert_eq!(plain_decoded.position_provenance(), None);

        // A provenance-only tail (no descriptor) decodes too.
        let only = PositionProvenance {
            pos0_exported: true,
            reads_root_cbv: false,
            reads_memory_space: true,
            reads_stage_in: false,
            reads_vertex_id: true,
            channels: [Program, Program, Program, Program],
            written_mask: 0b1111,
        };
        let mut mixed = plain.encode(PipelineStage::Graphics);
        mixed.extend_from_slice(&only.encode());
        assert_eq!(PipelineState::decode(&mixed).unwrap().position_provenance(), Some(&only));

        // A row with an unsourced channel says so, whatever the flag byte said.
        let row = PositionProvenance {
            pos0_exported: true,
            reads_root_cbv: false,
            reads_memory_space: false,
            reads_stage_in: false,
            reads_vertex_id: false,
            channels: [Program, Program, Unsourced, DefaultZero],
            written_mask: 0b0001,
        };
        let mut bytes = plain.encode(PipelineStage::Graphics);
        let mut chunk = row.encode();
        chunk[5] &= !POSITION_PROVENANCE_ANY_UNSOURCED;
        bytes.extend_from_slice(&chunk);
        let decoded_row = PipelineState::decode(&bytes).unwrap();
        assert!(decoded_row.position_provenance().unwrap().any_unsourced());

        // `absent` is legal only when no position is exported, and then for all
        // four channels.
        let absent_row = PositionProvenance {
            pos0_exported: false,
            reads_root_cbv: false,
            reads_memory_space: false,
            reads_stage_in: false,
            reads_vertex_id: false,
            channels: [Absent; 4],
            written_mask: 0,
        };
        let mut bytes = plain.encode(PipelineStage::Graphics);
        bytes.extend_from_slice(&absent_row.encode());
        assert_eq!(
            PipelineState::decode(&bytes).unwrap().position_provenance(),
            Some(&absent_row)
        );
    }

    #[test]
    fn a_malformed_or_unknown_provenance_tail_is_a_named_refusal() {
        let plain = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        let good = PositionProvenance {
            pos0_exported: true,
            reads_root_cbv: false,
            reads_memory_space: false,
            reads_stage_in: false,
            reads_vertex_id: false,
            channels: [PositionChannelSource::Program; 4],
            written_mask: 0x0F,
        }
        .encode();

        // Truncated tail: never accepted as a shorter row.
        let mut short = plain.clone();
        short.extend_from_slice(&good[..POSITION_PROVENANCE_LEN - 1]);
        assert!(matches!(
            PipelineState::decode(&short),
            Err(RegistryError::InvalidState(
                "clip-position provenance record has the wrong length"
            ))
        ));

        // Unknown version: a named refusal, never a guess.
        let mut bad_version = plain.clone();
        let mut chunk = good;
        chunk[4] = POSITION_PROVENANCE_VERSION + 1;
        bad_version.extend_from_slice(&chunk);
        assert!(matches!(
            PipelineState::decode(&bad_version),
            Err(RegistryError::InvalidState(
                "clip-position provenance record has an unknown version"
            ))
        ));

        // Unknown channel tag.
        let mut bad_tag = plain.clone();
        let mut chunk = good;
        chunk[8] = 9;
        bad_tag.extend_from_slice(&chunk);
        assert!(matches!(
            PipelineState::decode(&bad_tag),
            Err(RegistryError::InvalidState(
                "clip-position provenance channel tag is unknown"
            ))
        ));

        // An absent channel beside an exported position.
        let mut bad_absent = plain.clone();
        let mut chunk = good;
        chunk[9] = PositionChannelSource::Absent.code();
        bad_absent.extend_from_slice(&chunk);
        assert!(matches!(
            PipelineState::decode(&bad_absent),
            Err(RegistryError::InvalidState(
                "clip-position provenance marks an exported position absent"
            ))
        ));

        // An unknown magic in the tail is still a trailing-bytes refusal.
        let mut bad_magic = plain.clone();
        let mut chunk = good;
        chunk[..4].copy_from_slice(b"XXXX");
        bad_magic.extend_from_slice(&chunk);
        assert!(matches!(
            PipelineState::decode(&bad_magic),
            Err(RegistryError::InvalidState("trailing bytes"))
        ));

        // A written mask naming a channel beyond w.
        let mut bad_mask = plain;
        let mut chunk = good;
        chunk[10] = 0x10;
        bad_mask.extend_from_slice(&chunk);
        assert!(matches!(
            PipelineState::decode(&bad_mask),
            Err(RegistryError::InvalidState(
                "clip-position provenance written mask names a channel beyond w"
            ))
        ));
    }

    #[test]
    fn the_vertex_layout_and_provenance_tails_decode_in_either_order() {
        use PositionChannelSource::Program;

        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        let layout = VertexLayout::from_attributes(vec![VertexAttribute {
            index: 0,
            format: float2,
            offset: 0,
            buffer_index: 0,
            stride: 8,
        }])
        .expect("one float2 attribute");
        let provenance = PositionProvenance {
            pos0_exported: true,
            reads_root_cbv: true,
            reads_memory_space: false,
            reads_stage_in: false,
            reads_vertex_id: false,
            channels: [Program; 4],
            written_mask: 0x0F,
        };
        let body = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        let mut layout_bytes = Vec::new();
        layout.append_to(&mut layout_bytes);

        // The encoder's order: layout then provenance.
        let mut ordered = body.clone();
        ordered.extend_from_slice(&layout_bytes);
        ordered.extend_from_slice(&provenance.encode());
        let decoded = PipelineState::decode(&ordered).unwrap();
        assert_eq!(decoded.vertex_layout, Some(layout.clone()));
        assert_eq!(decoded.position_provenance(), Some(&provenance));

        // The same two chunks in the other order decode identically.
        let mut reversed = body;
        reversed.extend_from_slice(&provenance.encode());
        reversed.extend_from_slice(&layout_bytes);
        let decoded = PipelineState::decode(&reversed).unwrap();
        assert_eq!(decoded.vertex_layout, Some(layout));
        assert_eq!(decoded.position_provenance(), Some(&provenance));
    }

    #[test]
    fn the_pipeline_state_names_the_stream_stride_its_descriptor_requires() {
        use crate::macos::vertex_layout::{
            ARGUMENT_BUFFER_VERTEX_SLOT, VERTEX_INPUT_STRIDE_MISMATCH, VertexSlot,
        };

        let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).unwrap();
        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        // The measured two-indexed-pipeline shape: two R8G8B8A8_UNORM
        // attributes and one R32G32_FLOAT in slot 0, declared 24-byte stride.
        let layout = VertexLayout::from_attributes_and_slots(
            vec![
                VertexAttribute {
                    index: 11,
                    format: unorm8x4,
                    offset: 0,
                    buffer_index: 0,
                    stride: 24,
                },
                VertexAttribute {
                    index: 12,
                    format: unorm8x4,
                    offset: 4,
                    buffer_index: 0,
                    stride: 24,
                },
                VertexAttribute {
                    index: 13,
                    format: float2,
                    offset: 8,
                    buffer_index: 0,
                    stride: 24,
                },
            ],
            vec![VertexSlot {
                buffer_index: 0,
                stride: 24,
                step_function: VertexStepFunction::PerVertex,
                step_rate: 1,
            }],
        )
        .expect("the declared layout packs inside its stride");
        assert_eq!(layout.packed_stride_for(0), Some(16));

        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            vertex_layout: Some(layout.clone()),
            ..PipelineState::default()
        };
        let encoded = state.encode(PipelineStage::Graphics);
        let decoded = PipelineState::decode_for(&encoded, PipelineStage::Graphics).unwrap();
        assert_eq!(decoded.vertex_layout, Some(layout));
        assert_eq!(
            vertex_slot_values(decoded.vertex_layout.as_ref().unwrap())
                .expect("descriptor values")
                .into_iter()
                .map(|(buffer, values)| (buffer, values.stride))
                .collect::<Vec<_>>(),
            vec![(0, 24)],
            "the descriptor installs the stride the guest declared"
        );
        // The draw's bound stride is the authority: 24 agrees, 16 is refused by
        // its fixed word instead of fetching every vertex at the wrong byte.
        assert_eq!(decoded.vertex_input_refusal(&[(0, 24)]), Ok(()));
        let refusal = decoded.vertex_input_refusal(&[(0, 16)]).unwrap_err();
        assert_eq!(refusal.word(), VERTEX_INPUT_STRIDE_MISMATCH);
        assert!(refusal.to_string().contains("stride 24"));
        assert!(refusal.to_string().contains("stride 16"));
        assert_eq!(decoded.argument_buffer_slot_collision(), None);

        // A state whose chunk places an attribute past its stride never
        // reaches Metal: the decode names the contradiction.
        let mut past = encoded.clone();
        let magic = past
            .windows(4)
            .position(|window| window == VERTEX_LAYOUT_MAGIC)
            .expect("the encoded state carries a vertex layout chunk");
        // Third attribute's offset is at +2 of its 11-byte block; byte 13 has
        // already sorted the attributes by Metal index.
        past[magic + VERTEX_LAYOUT_HEADER_LEN + 2 * 11 + 2..magic + VERTEX_LAYOUT_HEADER_LEN + 2 * 11 + 6]
            .copy_from_slice(&20u32.to_le_bytes());
        let error = PipelineState::decode(&past).unwrap_err();
        let text = error.to_string();
        assert!(
            text.contains(crate::macos::vertex_layout::VERTEX_INPUT_ATTRIBUTE_PAST_STRIDE),
            "{text}"
        );

        // A guest stream routed through the argument-buffer slot is named.
        let collision = VertexLayout::from_attributes_and_slots(
            vec![VertexAttribute {
                index: 11,
                format: float2,
                offset: 0,
                buffer_index: ARGUMENT_BUFFER_VERTEX_SLOT,
                stride: 8,
            }],
            vec![VertexSlot {
                buffer_index: ARGUMENT_BUFFER_VERTEX_SLOT,
                stride: 8,
                step_function: VertexStepFunction::PerVertex,
                step_rate: 1,
            }],
        )
        .expect("a layout may declare the reserved slot; the draw must refuse it");
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            vertex_layout: Some(collision),
            ..PipelineState::default()
        };
        let decoded =
            PipelineState::decode(&state.encode(PipelineStage::Graphics)).expect("decodes");
        assert_eq!(
            decoded.argument_buffer_slot_collision(),
            Some(ARGUMENT_BUFFER_VERTEX_SLOT)
        );
    }

    #[test]
    fn a_per_instance_slot_reaches_the_descriptor_values() {
        use crate::macos::vertex_layout::VertexSlot;

        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        let float4 = VertexFormat::with_components(VertexFormat::FLOAT, 4).unwrap();
        let layout = VertexLayout::from_attributes_and_slots(
            vec![
                VertexAttribute {
                    index: 0,
                    format: float2,
                    offset: 0,
                    buffer_index: 0,
                    stride: 8,
                },
                VertexAttribute {
                    index: 1,
                    format: float4,
                    offset: 0,
                    buffer_index: 1,
                    stride: 16,
                },
            ],
            vec![
                VertexSlot {
                    buffer_index: 0,
                    stride: 8,
                    step_function: VertexStepFunction::PerVertex,
                    step_rate: 1,
                },
                VertexSlot {
                    buffer_index: 1,
                    stride: 16,
                    step_function: VertexStepFunction::PerInstance,
                    step_rate: 2,
                },
            ],
        )
        .expect("a two-slot layout with one per-instance slot");

        let decoded = VertexLayout::decode(&layout.encode()).expect("the v2 chunk decodes");
        assert_eq!(decoded, layout, "the per-instance slot survives the wire");

        assert_eq!(
            vertex_slot_values(&decoded).expect("descriptor values are valid"),
            vec![
                (
                    0,
                    VertexSlotValues {
                        stride: 8,
                        step_function: MTL_VERTEX_STEP_FUNCTION_PER_VERTEX,
                        step_rate: 1,
                        dynamic: false,
                    },
                ),
                (
                    1,
                    VertexSlotValues {
                        stride: 16,
                        step_function: MTL_VERTEX_STEP_FUNCTION_PER_INSTANCE,
                        step_rate: 2,
                        dynamic: false,
                    },
                ),
            ],
            "the apply loop writes the decoded step function and rate"
        );

        // The layout's own mapping and the registry's SDK constants agree.
        assert_eq!(
            VertexStepFunction::PerVertex.mtl_step_function(),
            MTL_VERTEX_STEP_FUNCTION_PER_VERTEX as u32
        );
        assert_eq!(
            VertexStepFunction::PerInstance.mtl_step_function(),
            MTL_VERTEX_STEP_FUNCTION_PER_INSTANCE as u32
        );
    }

    /// A version 3 `VMVD` chunk for the measured two-attribute shape:
    /// `uchar_norm4` at 0 and `float2` at 8, both in slot 0, both dynamic.
    fn dynamic_vmvd_chunk() -> Vec<u8> {
        let unorm8x4 = VertexFormat::with_components(VertexFormat::UNORM8, 4).unwrap();
        let float2 = VertexFormat::with_components(VertexFormat::FLOAT, 2).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&VERTEX_LAYOUT_MAGIC);
        out.push(VERTEX_LAYOUT_VERSION_3);
        out.push(2);
        for (index, format, offset) in [(11u8, unorm8x4, 0u32), (12, float2, 8)] {
            out.push(index);
            out.push(format.code());
            out.extend_from_slice(&offset.to_le_bytes());
            out.push(0);
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.push(1);
        out.push(0);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(VertexStepFunction::PerVertex.code());
        out.extend_from_slice(&1u32.to_le_bytes());
        out
    }

    #[test]
    fn a_dynamic_slot_installs_the_dynamic_stride_and_never_a_packed_one() {
        let layout = VertexLayout::decode(&dynamic_vmvd_chunk()).expect("the v3 chunk decodes");
        assert!(layout.has_dynamic_slots());
        assert!(layout.is_dynamic_slot(0));
        assert_eq!(
            vertex_slot_values(&layout).expect("descriptor values"),
            vec![(
                0,
                VertexSlotValues {
                    stride: MTL_BUFFER_LAYOUT_STRIDE_DYNAMIC,
                    step_function: MTL_VERTEX_STEP_FUNCTION_PER_VERTEX,
                    step_rate: 1,
                    dynamic: true,
                },
            )],
            "the descriptor installs MTLBufferLayoutStrideDynamic, not a guess"
        );
        assert_eq!(MTL_BUFFER_LAYOUT_STRIDE_DYNAMIC, usize::MAX);

        // The same layout survives the pipeline-state wire: a converted
        // pipeline's `VPS` blob keeps its dynamic slot.
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            vertex_layout: Some(layout.clone()),
            ..PipelineState::default()
        };
        let encoded = state.encode(PipelineStage::Graphics);
        let decoded = PipelineState::decode_for(&encoded, PipelineStage::Graphics).unwrap();
        assert_eq!(decoded.vertex_layout, Some(layout));
        let decoded_layout = decoded.vertex_layout.expect("layout");
        assert!(decoded_layout.is_dynamic_slot(0));
        assert_eq!(
            vertex_slot_values(&decoded_layout).expect("descriptor values")[0]
                .1
                .stride,
            MTL_BUFFER_LAYOUT_STRIDE_DYNAMIC
        );

        // The draw's bound stride is the authority for a dynamic slot, and the
        // guard refuses one that cannot hold the `float2` at offset 8.
        assert_eq!(decoded_layout.check_bound_strides(&[(0, 16)]), Ok(()));
        assert_eq!(decoded_layout.check_bound_strides(&[(0, 24)]), Ok(()));
        let refusal = decoded_layout.check_bound_strides(&[(0, 12)]).unwrap_err();
        assert_eq!(
            refusal.word(),
            crate::macos::vertex_layout::VERTEX_INPUT_ATTRIBUTE_PAST_BOUND_STRIDE
        );
        assert_eq!(
            decoded_layout.check_bound_strides(&[]).unwrap_err().word(),
            crate::macos::vertex_layout::VERTEX_INPUT_UNBOUND_DYNAMIC_SLOT
        );
    }

    #[test]
    fn the_dynamic_fallback_pins_the_packed_stride_and_is_counted() {
        use crate::macos::vertex_layout::vertex_input_refusals;

        let layout = VertexLayout::decode(&dynamic_vmvd_chunk()).expect("the v3 chunk decodes");
        let packed = layout
            .with_packed_dynamic_strides()
            .expect("the packed stride exists");
        assert!(!packed.has_dynamic_slots());
        assert_eq!(
            vertex_slot_values(&packed).expect("descriptor values"),
            vec![(
                0,
                VertexSlotValues {
                    stride: 16,
                    step_function: MTL_VERTEX_STEP_FUNCTION_PER_VERTEX,
                    step_rate: 1,
                    dynamic: false,
                },
            )],
            "the fallback installs the packed 16-byte stride"
        );
        assert_eq!(
            packed.attributes().iter().map(|a| a.stride).collect::<Vec<_>>(),
            vec![16, 16]
        );
        // The fallback is telemetry, not silence: the counter moves.
        let before = dynamic_stride_fallbacks();
        note_dynamic_stride_fallback(&layout, &packed);
        assert_eq!(dynamic_stride_fallbacks(), before + 1);
        // Counting the refusal is independent of the fallback counter.
        let refusals = vertex_input_refusals();
        assert!(layout.check_bound_strides(&[(0, 4)]).is_err());
        assert!(vertex_input_refusals() >= refusals);
    }

    #[test]
    fn staged_pipeline_key_covers_every_stage_library() {
        let vertex = StageLibrary {
            role: FunctionRole::Vertex,
            metallib: b"vertex metallib",
            entry: "vs_main",
        };
        let pixel_a = StageLibrary {
            role: FunctionRole::Fragment,
            metallib: b"pixel metallib",
            entry: "ps_main",
        };
        let pixel_b = StageLibrary {
            role: FunctionRole::Fragment,
            metallib: b"other pixel metallib",
            entry: "ps_main",
        };
        let state = b"graphics state";
        let with_a = PipelineKey::from_stages(&[vertex, pixel_a], PipelineStage::Graphics, state);
        assert_eq!(
            with_a,
            PipelineKey::from_stages(&[pixel_a, vertex], PipelineStage::Graphics, state),
            "stage order does not change the key"
        );
        let with_b = PipelineKey::from_stages(&[vertex, pixel_b], PipelineStage::Graphics, state);
        assert_ne!(
            with_a, with_b,
            "a changed pixel library is a different pipeline"
        );
        assert_ne!(
            with_a,
            PipelineKey::from_parts(
                b"vertex metallib",
                "vs_main",
                PipelineStage::Graphics,
                state
            ),
            "the single-library key covers neither stage's separate library"
        );
        let single = StageLibrary {
            role: FunctionRole::Kernel,
            metallib: b"compute metallib",
            entry: "cs_main",
        };
        assert_ne!(
            PipelineKey::from_stages(&[single], PipelineStage::Compute, state),
            PipelineKey::from_stages(&[single], PipelineStage::Graphics, state),
            "the pipeline family participates in the key"
        );
    }

    #[test]
    fn staged_role_validation_rejects_wrong_sets_and_entries() {
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("ps_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        let parsed = PipelineState::decode_for(&state, PipelineStage::Graphics).unwrap();
        let vertex = StageLibrary {
            role: FunctionRole::Vertex,
            metallib: b"vs",
            entry: "vs_main",
        };
        let pixel = StageLibrary {
            role: FunctionRole::Fragment,
            metallib: b"ps",
            entry: "ps_main",
        };
        let expected = [FunctionRole::Vertex, FunctionRole::Fragment];
        assert!(
            validate_stage_set(
                &[vertex, pixel],
                &expected,
                PipelineStage::Graphics,
                &parsed
            )
            .is_ok()
        );

        let wrong_role = StageLibrary {
            role: FunctionRole::Mesh,
            metallib: b"ms",
            entry: "ms_main",
        };
        assert!(matches!(
            validate_stage_set(
                &[vertex, wrong_role],
                &expected,
                PipelineStage::Graphics,
                &parsed
            ),
            Err(RegistryError::InvalidState(_))
        ));
        let missing = StageLibrary {
            role: FunctionRole::Fragment,
            metallib: b"ps",
            entry: "ps_other",
        };
        assert!(matches!(
            validate_stage_set(
                &[vertex, missing],
                &expected,
                PipelineStage::Graphics,
                &parsed
            ),
            Err(RegistryError::InvalidState(_))
        ));
        assert!(matches!(
            validate_stage_set(&[vertex], &expected, PipelineStage::Graphics, &parsed),
            Err(RegistryError::InvalidState(_))
        ));
    }

    #[test]
    fn pipeline_registration_rejects_a_key_that_does_not_match() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = PipelineRegistry::new(&transport).expect("registry");
        let key = PipelineKey::from_parts(b"x", "main", PipelineStage::Compute, b"");
        let error = registry
            .register_compute(key, b"y", "main", b"")
            .unwrap_err();
        assert!(matches!(error, RegistryError::KeyMismatch));
        assert!(registry.is_empty());
        assert_eq!(registry.created_count(), 0);
    }

    /// A legal 1D colour target is accepted (Metal `MTLTextureType1D`), and
    /// its RTV view resolves to the same 1D type. No GPU is touched.
    #[test]
    fn a_one_dimensional_render_target_is_accepted() {
        let mut one_d = desc();
        one_d.width = 256;
        one_d.height = 1;
        one_d.dimension = TextureDimension::D1;
        one_d.usage = TextureUsage::color_attachment();
        assert!(one_d.validate().is_ok());
        assert_eq!(one_d.mtl_texture_type(), MTL_TEXTURE_TYPE_1D);
        let view = ViewPlan::resolve(
            &one_d,
            TextureViewKind::Rtv,
            TextureSubresource::single(0, 0),
        )
        .expect("a 1D colour target must resolve an RTV view");
        assert_eq!(view.texture_type, MTL_TEXTURE_TYPE_1D);
    }

    /// The offscreen target shapes the title path uses: a mipmapped 2D array
    /// RGBA8 target, a mipmapped RGBA16F target, and a 4x multisampled target
    /// all validate and produce the expected `MTLTextureType`. No GPU is
    /// touched.
    #[test]
    fn offscreen_colour_target_shapes_validate() {
        let mut rgba8_mips = desc();
        rgba8_mips.width = 256;
        rgba8_mips.height = 128;
        rgba8_mips.mip_levels = 8;
        rgba8_mips.dimension = TextureDimension::D2Array;
        rgba8_mips.array_layers = 4;
        rgba8_mips.usage = TextureUsage::color_attachment();
        assert!(rgba8_mips.validate().is_ok());
        assert_eq!(
            rgba8_mips.mtl_texture_type(),
            MTL_TEXTURE_TYPE_2D_ARRAY,
            "four layers with one sample select a 2D array"
        );

        let mut fp16_mips = desc();
        fp16_mips.width = 640;
        fp16_mips.height = 360;
        fp16_mips.mip_levels = 10;
        fp16_mips.format = TextureFormat::Rgba16Float;
        fp16_mips.usage = TextureUsage::color_attachment();
        assert!(fp16_mips.validate().is_ok());

        let mut msaa = desc();
        msaa.width = 1280;
        msaa.height = 720;
        msaa.sample_count = 4;
        msaa.usage = TextureUsage::color_attachment();
        assert!(msaa.validate().is_ok());
        assert_eq!(msaa.mtl_texture_type(), MTL_TEXTURE_TYPE_2D_MULTISAMPLE);
        let view = ViewPlan::resolve(
            &msaa,
            TextureViewKind::Rtv,
            TextureSubresource::single(0, 0),
        )
        .expect("a 4x target must resolve an RTV view");
        assert_eq!(view.texture_type, MTL_TEXTURE_TYPE_2D_MULTISAMPLE);
    }

    /// GPU proof: register an offscreen RGBA8 and RGBA16Float colour target
    /// with a real mip chain, plus a 4x multisampled RGBA8 target, create the
    /// RTV, and read the cleared RGBA8 texel back exactly. Ignored by default;
    /// run under the GPU lock with `--ignored`.
    #[test]
    #[ignore = "GPU proof; run under .swarm/bin/gpu-lock with --ignored"]
    fn gpu_registers_offscreen_colour_targets_with_mips_and_samples() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = TextureRegistry::new(&transport).expect("texture registry");

        let mut target = desc();
        target.width = 256;
        target.height = 128;
        target.usage = TextureUsage::color_attachment();

        let mut rgba8 = target.clone();
        rgba8.mip_levels = 5;
        registry
            .register(1, rgba8.clone())
            .expect("RGBA8 mipmapped target");
        assert_eq!(registry.get(1).expect("registered").desc(), &rgba8);
        let view = registry
            .create_view(1, TextureViewKind::Rtv, TextureSubresource::single(0, 0))
            .expect("RGBA8 RTV");
        registry
            .clear_color(&view, [0.25, 0.5, 0.75, 1.0])
            .expect("clear RGBA8 target");
        let pixels = registry.read_view_rgba8(&view).expect("read RGBA8 target");
        assert_eq!(pixels.len(), 256 * 128);
        assert_eq!(pixels[0], [64, 128, 191, 255]);

        let mut fp16 = target.clone();
        fp16.format = TextureFormat::Rgba16Float;
        fp16.mip_levels = 5;
        registry
            .register(2, fp16.clone())
            .expect("RGBA16F mipmapped target");
        assert_eq!(registry.get(2).expect("registered").desc(), &fp16);
        registry
            .create_view(2, TextureViewKind::Rtv, TextureSubresource::single(0, 0))
            .expect("RGBA16F RTV");

        let mut msaa = target.clone();
        msaa.width = 128;
        msaa.height = 128;
        msaa.sample_count = 4;
        registry.register(3, msaa.clone()).expect("4x RGBA8 target");
        assert_eq!(registry.get(3).expect("registered").desc(), &msaa);
        registry
            .create_view(3, TextureViewKind::Rtv, TextureSubresource::single(0, 0))
            .expect("4x RTV");
    }

    /// Every descriptor the registry refuses names a reason; none collapses to
    /// a bare boolean. 3D attachments and block-compressed targets keep their
    /// own named refusals.
    #[test]
    fn texture_refusals_are_named() {
        let mut volume = desc();
        volume.dimension = TextureDimension::D3;
        volume.depth = 4;
        volume.usage = TextureUsage::color_attachment();
        assert!(matches!(
            volume.validate(),
            Err(RegistryError::InvalidDesc(
                "3D textures cannot be render or depth attachments here"
            ))
        ));

        let mut bc_target = desc();
        bc_target.width = 64;
        bc_target.height = 64;
        bc_target.format = TextureFormat::Bc1Rgba;
        bc_target.usage = TextureUsage::color_attachment();
        assert!(matches!(
            bc_target.validate(),
            Err(RegistryError::InvalidDesc(
                "block-compressed textures are read-only samples"
            ))
        ));

        let mut depth_as_colour = desc();
        depth_as_colour.format = TextureFormat::Depth32Float;
        depth_as_colour.usage = TextureUsage::color_attachment();
        assert!(matches!(
            depth_as_colour.validate(),
            Err(RegistryError::InvalidDesc(
                "a depth format cannot be registered as a colour render target"
            ))
        ));
    }

    /// Re-registering the same handle with the same descriptor is idempotent
    /// on the executor, so a guest reconnect or a re-created resource cannot
    /// turn a live handle into an `UnknownHandle`. A different descriptor is
    /// still a named conflict.
    #[test]
    fn re_registering_the_same_handle_is_idempotent() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut first = desc();
        first.width = 256;
        first.height = 128;
        first.usage = TextureUsage::color_attachment();
        transport
            .register_registry_texture(41, first.clone())
            .expect("first registration");
        transport
            .register_registry_texture(41, first)
            .expect("the same descriptor must be reused, not refused");

        let mut different = desc();
        different.width = 64;
        different.height = 64;
        different.usage = TextureUsage::color_attachment();
        let error = transport
            .register_registry_texture(41, different)
            .expect_err("a different descriptor is a conflict");
        assert!(
            error
                .to_string()
                .contains("already registered with a different descriptor"),
            "the conflict is named: {error}"
        );
    }

    /// The creation-time capability filter decides the allocation usage from
    /// the canonical format table. Colour formats the table models as renderable
    /// and depth/combined formats are attachable; block-compressed and 3D
    /// textures are the named conservative boundary. The requested set is never
    /// widened by the filter.
    #[test]
    fn attachment_capability_filter_uses_the_format_table() {
        let colour = |format| {
            let mut desc = desc();
            desc.format = format;
            desc
        };
        for format in [
            TextureFormat::Rgba8Unorm,
            TextureFormat::Rgba16Float,
            TextureFormat::R32Uint,
            TextureFormat::R8Uint,
            TextureFormat::R16Uint,
        ] {
            let desc = colour(format);
            assert_eq!(
                attachment_capability(&desc),
                AttachmentCapability::Supported,
                "{} is a colour target the table models",
                format.name()
            );
            assert!(
                effective_allocation_usage(&desc).render_target,
                "{} must be allocated with render-target usage",
                format.name()
            );
            assert!(
                !desc.usage.render_target,
                "the requested usage is not widened by the filter"
            );
        }

        for format in [
            TextureFormat::Depth32Float,
            TextureFormat::Depth32FloatStencil8,
        ] {
            let desc = colour(format);
            assert_eq!(
                attachment_capability(&desc),
                AttachmentCapability::Supported,
                "{} is a depth/stencil target",
                format.name()
            );
            let effective = effective_allocation_usage(&desc);
            assert!(effective.render_target);
            assert!(!effective.depth_stencil, "the filter adds the RT bit only");
        }

        let mut block = colour(TextureFormat::Bc1Rgba);
        block.width = 64;
        block.height = 64;
        assert_eq!(
            attachment_capability(&block),
            AttachmentCapability::BlockCompressed
        );
        assert!(!effective_allocation_usage(&block).render_target);

        let mut volume = colour(TextureFormat::Rgba8Unorm);
        volume.dimension = TextureDimension::D3;
        volume.depth = 4;
        assert_eq!(
            attachment_capability(&volume),
            AttachmentCapability::Volume3d
        );
        assert!(!effective_allocation_usage(&volume).render_target);

        let mut one_d_array = colour(TextureFormat::Rgba8Unorm);
        one_d_array.dimension = TextureDimension::D1;
        one_d_array.height = 1;
        one_d_array.array_layers = 2;
        assert_eq!(
            attachment_capability(&one_d_array),
            AttachmentCapability::ArrayShape
        );
        assert!(!effective_allocation_usage(&one_d_array).render_target);
    }

    /// A UAV-first colour texture is allocated with the attachment bit and the
    /// entry keeps the guest's requested use separate. The live object, not the
    /// descriptor, is the evidence.
    #[test]
    fn requested_and_effective_usage_are_separate_and_the_object_is_attachable() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = TextureRegistry::new(&transport).expect("registry");
        let mut uav_first = desc();
        uav_first.width = 16;
        uav_first.height = 16;
        uav_first.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        };
        registry
            .register(36, uav_first.clone())
            .expect("UAV-first registration");
        let entry = registry.get(36).expect("registered");
        assert_eq!(
            entry.desc().usage, uav_first.usage,
            "the entry keeps exactly what the guest asked for"
        );
        assert!(
            entry.effective_usage().render_target,
            "the allocation adds the attachment bit"
        );
        assert_ne!(
            entry.live_mtl_usage() & MTL_TEXTURE_USAGE_RENDER_TARGET,
            0,
            "the live MTLTexture carries MTLTextureUsageRenderTarget"
        );

        // A second identical registration keeps the split and does not widen.
        registry
            .register(36, uav_first.clone())
            .expect("idempotent registration");
        let entry = registry.get(36).expect("still registered");
        assert_eq!(entry.desc().usage, uav_first.usage);
        assert!(entry.effective_usage().render_target);
    }

    /// A widen the live object already satisfies is an entry-only change: the
    /// same `MTLTexture` stays, and the widen/ recreate counters say so.
    #[test]
    fn a_widen_the_live_object_already_satisfies_does_not_recreate() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = TextureRegistry::new(&transport).expect("registry");
        reset_texture_usage_telemetry();

        let sampled = desc();
        registry
            .register(21, sampled.clone())
            .expect("sampled registration");
        let before = registry.raw(21).expect("a live sampled texture");
        assert_ne!(before, std::ptr::null_mut());

        let mut colour = sampled.clone();
        colour.usage = TextureUsage::color_attachment();
        registry
            .register(21, colour)
            .expect("the colour use is already allocated");
        assert_eq!(
            before,
            registry.raw(21).expect("still the same live texture"),
            "the live object already had the render-target bit"
        );
        let entry = registry.get(21).expect("still registered");
        assert!(entry.desc().usage.render_target, "the use is recorded");
        assert!(entry.desc().usage.shader_read, "the sampled use stays");
        let telemetry = texture_usage_telemetry();
        assert_eq!(telemetry.recreated, 0, "no object was re-created");
        assert_eq!(telemetry.recreate_bytes, 0);
        assert_eq!(telemetry.widened, 1, "the entry-only widen is counted");

        // The depth twin: sampled first, then a DSV. The creation filter already
        // added the render-target bit, so no object changes.
        let mut depth = desc();
        depth.format = TextureFormat::Depth32Float;
        registry.register(22, depth.clone()).expect("sampled depth");
        let depth_before = registry.raw(22).expect("a live depth texture");
        let mut depth_usage = depth;
        depth_usage.usage = TextureUsage::depth_attachment();
        registry
            .register(22, depth_usage)
            .expect("the depth use is already allocated");
        assert_eq!(
            depth_before,
            registry.raw(22).expect("still the same live depth texture")
        );
        assert!(
            registry
                .get(22)
                .expect("still registered")
                .desc()
                .usage
                .depth_stencil
        );
        registry
            .create_view(22, TextureViewKind::Dsv, TextureSubresource::single(0, 0))
            .expect("the requested depth usage allows a DSV");

        // A different geometry or format is still a real conflict.
        let mut wider = sampled.clone();
        wider.width = 128;
        assert!(matches!(
            registry.register(21, wider),
            Err(RegistryError::DuplicateTexture(21))
        ));
        let mut other_format = sampled;
        other_format.format = TextureFormat::Rgba8Srgb;
        assert!(matches!(
            registry.register(21, other_format),
            Err(RegistryError::DuplicateTexture(21))
        ));
    }

    /// A supported late widen re-creates the object and copies every mip and
    /// array slice, so contents written before the widen survive exactly.
    #[test]
    fn a_late_widen_recreates_and_preserves_every_level_and_slice() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = TextureRegistry::new(&transport).expect("registry");
        reset_texture_usage_telemetry();

        let mut desc = desc();
        desc.width = 8;
        desc.height = 8;
        desc.mip_levels = 2;
        desc.dimension = TextureDimension::D2Array;
        desc.array_layers = 2;
        desc.usage = TextureUsage::sampled();
        registry.register(31, desc.clone()).expect("sampled array");
        let before = registry.raw(31).expect("live texture");

        // A unique first texel per (level, slice); the rest of the row is the
        // same value so a partial copy cannot pass by accident.
        let marker = |level: u32, slice: u32| -> [u8; 4] {
            [10 + level as u8 * 10 + slice as u8, 0x40 + slice as u8, 0x80, 0xff]
        };
        for level in 0..desc.mip_levels {
            let width = (desc.width >> level).max(1);
            let height = (desc.height >> level).max(1);
            for slice in 0..desc.array_layers {
                let payload = marker(level, slice);
                let mut rows = vec![0u8; 256 * height as usize];
                for row in 0..height as usize {
                    for texel in 0..width as usize {
                        let at = row * 256 + texel * 4;
                        rows[at..at + 4].copy_from_slice(&payload);
                    }
                }
                registry
                    .upload_texture_region(
                        31,
                        TextureSubresource::single(level, slice),
                        &rows,
                        256,
                        [0, 0, 0],
                        [width, height, 1],
                    )
                    .expect("upload a known subresource");
            }
        }

        let mut widened = desc.clone();
        widened.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        };
        registry
            .register(31, widened.clone())
            .expect("the shader-write widen is supported");
        assert_ne!(
            before,
            registry.raw(31).expect("a new live texture"),
            "the live object could not carry shader-write, so it was re-created"
        );
        let entry = registry.get(31).expect("still registered");
        assert!(entry.desc().usage.shader_write, "the requested use widened");
        assert!(
            entry.effective_usage().shader_write,
            "the new allocation carries shader-write"
        );
        assert!(
            entry.effective_usage().render_target,
            "the new allocation keeps the attachment bit"
        );
        let telemetry = texture_usage_telemetry();
        assert_eq!(telemetry.recreated, 1, "the re-creation is counted");
        assert!(
            telemetry.recreate_bytes > 0,
            "the copied bytes are counted, not silent"
        );

        for level in 0..desc.mip_levels {
            let width = (desc.width >> level).max(1);
            let height = (desc.height >> level).max(1);
            for slice in 0..desc.array_layers {
                let read = registry
                    .read_texture_region(
                        31,
                        TextureSubresource::single(level, slice),
                        [0, 0, 0],
                        [width, height, 1],
                    )
                    .expect("read the re-created subresource");
                let payload = marker(level, slice);
                for row in 0..height as usize {
                    let at = row * read.bytes_per_row;
                    assert_eq!(
                        &read.bytes[at..at + 4],
                        &payload,
                        "level {level} slice {slice} row {row} survived the copy"
                    );
                }
            }
        }
    }

    /// A widen whose contents cannot be preserved is refused by name before any
    /// command buffer exists, and the entry is left exactly as it was.
    #[test]
    fn an_unpreservable_widen_is_refused_by_name_and_leaves_the_entry_unchanged() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = TextureRegistry::new(&transport).expect("registry");
        reset_texture_usage_telemetry();

        let mut volume = desc();
        volume.width = 4;
        volume.height = 4;
        volume.depth = 4;
        volume.dimension = TextureDimension::D3;
        volume.usage = TextureUsage::sampled();
        registry.register(32, volume.clone()).expect("sampled volume");
        let before = registry.raw(32).expect("live volume");
        let mut wider_volume = volume.clone();
        wider_volume.usage = TextureUsage {
            shader_read: true,
            shader_write: true,
            render_target: false,
            depth_stencil: false,
        };
        let error = registry
            .register(32, wider_volume)
            .expect_err("a 3D texture cannot preserve contents here");
        assert!(
            error.to_string().contains("3D texture"),
            "the refusal is named: {error}"
        );
        assert_eq!(
            before,
            registry.raw(32).expect("the original volume stays live")
        );
        let entry = registry.get(32).expect("still registered");
        assert_eq!(entry.desc().usage, volume.usage, "entry left unchanged");
        assert!(!entry.effective_usage().shader_write);
        let telemetry = texture_usage_telemetry();
        assert_eq!(telemetry.recreate_refused, 1);
        assert_eq!(telemetry.recreate_refusal_classes.get("volume_3d"), Some(&1));

        let mut msaa = desc();
        msaa.width = 16;
        msaa.height = 16;
        msaa.sample_count = 4;
        msaa.usage = TextureUsage::sampled();
        registry.register(33, msaa.clone()).expect("sampled MSAA");
        let msaa_before = registry.raw(33).expect("live MSAA texture");
        let error = registry
            .register(
                33,
                TextureDesc {
                    usage: TextureUsage {
                        shader_read: true,
                        shader_write: true,
                        render_target: false,
                        depth_stencil: false,
                    },
                    ..msaa.clone()
                },
            )
            .expect_err("a multisampled texture cannot preserve contents here");
        assert!(
            error.to_string().contains("multisampled"),
            "the refusal is named: {error}"
        );
        assert_eq!(
            msaa_before,
            registry.raw(33).expect("the original MSAA texture stays live")
        );
        assert_eq!(
            registry.get(33).expect("still registered").desc().usage,
            msaa.usage
        );
        assert_eq!(texture_usage_telemetry().recreate_refused, 2);
        assert_eq!(
            texture_usage_telemetry()
                .recreate_refusal_classes
                .get("multisample"),
            Some(&1)
        );
    }

    #[test]
    fn texture_registry_rejects_zero_and_duplicate_ids_without_gpu_objects() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = TextureRegistry::new(&transport).expect("registry");
        assert!(matches!(
            registry.register(0, desc()),
            Err(RegistryError::InvalidDesc(_))
        ));
        registry
            .register(7, desc())
            .expect("a valid descriptor must create a real texture");
        // The same handle with the same geometry is the same allocation, so the
        // idempotent re-registration succeeds; only a different geometry is a
        // conflict.
        registry
            .register(7, desc())
            .expect("the same descriptor is idempotent");
        let mut other = desc();
        other.width = 32;
        assert!(matches!(
            registry.register(7, other),
            Err(RegistryError::DuplicateTexture(7))
        ));
        assert!(matches!(
            registry.destroy(8),
            Err(RegistryError::UnknownTexture(8))
        ));
        assert!(registry.get(7).is_some());
        registry
            .destroy(7)
            .expect("registered texture must destroy");
        assert!(registry.get(7).is_none());
    }

    /// Compiles a tiny vertex/fragment metallib, or `None` without Apple's
    /// offline Metal toolchain (the test then skips instead of pretending).
    fn compile_graphics_library() -> Option<Vec<u8>> {
        use std::process::Command;
        let tool = |name: &str| -> Option<std::path::PathBuf> {
            let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
            if !output.status.success() {
                return None;
            }
            let text = String::from_utf8(output.stdout).ok()?;
            let text = text.trim().to_owned();
            (!text.is_empty()).then(|| std::path::PathBuf::from(text))
        };
        let metal = tool("metal")?;
        let metallib = tool("metallib")?;
        let dir =
            std::env::temp_dir().join(format!("victory-registry-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).ok()?;
        let source = dir.join("state.metal");
        let air = dir.join("state.air");
        let library = dir.join("state.metallib");
        std::fs::write(
            &source,
            r#"
#include <metal_stdlib>
using namespace metal;
vertex float4 vs_main(uint vid [[vertex_id]]) { return float4(0.0, 0.0, 0.0, 1.0); }
fragment float4 fs_main() { return float4(1.0, 0.0, 0.0, 1.0); }
"#,
        )
        .ok()?;
        let compiled = Command::new(metal)
            .arg("-c")
            .arg(&source)
            .arg("-o")
            .arg(&air)
            .output()
            .ok()?;
        if !compiled.status.success() {
            eprintln!(
                "SKIP: metal -c failed: {}",
                String::from_utf8_lossy(&compiled.stderr).trim()
            );
            let _ = std::fs::remove_dir_all(&dir);
            return None;
        }
        let linked = Command::new(metallib)
            .arg(&air)
            .arg("-o")
            .arg(&library)
            .output()
            .ok()?;
        if !linked.status.success() {
            eprintln!(
                "SKIP: metallib failed: {}",
                String::from_utf8_lossy(&linked.stderr).trim()
            );
            let _ = std::fs::remove_dir_all(&dir);
            return None;
        }
        let bytes = std::fs::read(&library).ok();
        let _ = std::fs::remove_dir_all(&dir);
        bytes
    }

    /// ADR-029: the content key covers the render state, so two blend states
    /// create two pipelines and the identical registration is reused.
    #[test]
    fn pipeline_registry_creates_on_blend_change_and_reuses_identical_state() {
        let Some(library) = compile_graphics_library() else {
            eprintln!("SKIP: Apple Metal toolchain not installed");
            return;
        };
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = PipelineRegistry::new(&transport).expect("registry");
        let colors = vec![TextureFormat::Rgba8Unorm];
        let make_state = |blend: BlendState| {
            PipelineState {
                color_formats: colors.clone(),
                fragment_entry: Some("fs_main".to_string()),
                blend: Some(blend),
                ..PipelineState::default()
            }
            .encode(PipelineStage::Graphics)
        };
        let additive = BlendState {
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
                write_mask: 0x0f,
            }],
        };
        let disabled = BlendState {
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
                write_mask: 0x0f,
            }],
        };
        let state_a = make_state(additive);
        let key_a = PipelineKey::from_parts(&library, "vs_main", PipelineStage::Graphics, &state_a);
        let first = registry
            .register_graphics(key_a.clone(), &library, "vs_main", &state_a)
            .expect("the blended pipeline registers");
        let reused = registry
            .register_graphics(key_a.clone(), &library, "vs_main", &state_a)
            .expect("the identical registration reuses the pipeline");
        assert_eq!(first, reused, "identical state shares one pipeline id");
        assert_eq!(registry.created_count(), 1);
        assert_eq!(registry.reuse_count(), 1);
        // The sample count is read back from the descriptor that created the
        // state, not assumed: a render pipeline with no explicit
        // `rasterSampleCount` publishes Metal's default.
        assert_eq!(
            registry
                .get(first)
                .expect("the registered pipeline")
                .raster_sample_count(),
            1,
            "the pipeline's descriptor raster sample count is published"
        );

        let state_b = make_state(disabled);
        let key_b = PipelineKey::from_parts(&library, "vs_main", PipelineStage::Graphics, &state_b);
        assert_ne!(key_a.digest(), key_b.digest());
        let second = registry
            .register_graphics(key_b, &library, "vs_main", &state_b)
            .expect("the disabled pipeline registers");
        assert_ne!(
            first, second,
            "a different blend state is a different PSO id"
        );
        assert_eq!(registry.created_count(), 2);
        assert_eq!(registry.reuse_count(), 1);
    }

    /// Cycle 58: two raw keys that decode to the same `PipelineState` must
    /// compile exactly once, while a different decoded descriptor or entry
    /// must never share the object.
    #[test]
    fn canonical_dedup_compiles_identical_decoded_state_once() {
        let Some(library) = compile_graphics_library() else {
            eprintln!("SKIP: Apple Metal toolchain not installed");
            return;
        };
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let mut registry = PipelineRegistry::new(&transport).expect("registry");
        let state = PipelineState {
            color_formats: vec![TextureFormat::Rgba8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        // The same decoded state in a different raw framing: `VPS2` with an
        // empty render-state section. Both decode to the same PipelineState,
        // so the Metal descriptor is byte-for-byte the same.
        let mut vps2 = state.clone();
        vps2[..4].copy_from_slice(b"VPS2");
        vps2.push(0);
        assert_eq!(
            PipelineState::decode_for(&state, PipelineStage::Graphics).unwrap(),
            PipelineState::decode_for(&vps2, PipelineStage::Graphics).unwrap(),
            "the two raw framings decode to one state"
        );
        let key_a =
            PipelineKey::from_parts(&library, "vs_main", PipelineStage::Graphics, &state);
        let key_b = PipelineKey::from_parts(&library, "vs_main", PipelineStage::Graphics, &vps2);
        assert_ne!(key_a.digest(), key_b.digest(), "raw keys differ");

        let created_before = registry.created_count();
        let first = registry
            .register_graphics(key_a, &library, "vs_main", &state)
            .expect("the first registration compiles");
        let second = registry
            .register_graphics(key_b, &library, "vs_main", &vps2)
            .expect("the canonical duplicate reuses the object");
        assert_eq!(
            registry.created_count() - created_before,
            1,
            "identical Metal-visible content compiles exactly once"
        );
        assert_eq!(
            registry.canonical_reuse_count(),
            1,
            "the second registration is a canonical reuse"
        );
        assert_ne!(
            first, second,
            "the guest keeps a distinct PipelineId per raw key"
        );
        assert_eq!(
            registry.get(first).expect("first").raw(),
            registry.get(second).expect("second").raw(),
            "both entries name the same MTLRenderPipelineState object"
        );

        // A different decoded descriptor is a different compile identity and
        // must never share the object.
        let other = PipelineState {
            color_formats: vec![TextureFormat::Bgra8Unorm],
            fragment_entry: Some("fs_main".to_string()),
            ..PipelineState::default()
        }
        .encode(PipelineStage::Graphics);
        let key_other =
            PipelineKey::from_parts(&library, "vs_main", PipelineStage::Graphics, &other);
        let third = registry
            .register_graphics(key_other, &library, "vs_main", &other)
            .expect("the different descriptor compiles again");
        assert_eq!(
            registry.created_count() - created_before,
            2,
            "a different descriptor never dedups"
        );
        assert_ne!(
            registry.get(first).expect("first").canonical_digest(),
            registry.get(third).expect("third").canonical_digest(),
            "different decoded state is a different canonical key"
        );
        assert_ne!(
            registry.get(first).expect("first").raw(),
            registry.get(third).expect("third").raw(),
            "different content does not share a Metal object"
        );
    }

    /// Cycle 58: the canonical identity ignores compute state bytes because
    /// `MTLComputePipelineDescriptor` never reads them.
    #[test]
    fn canonical_compute_identity_ignores_state_bytes() {
        let library = b"same-metallib";
        let empty =
            canonical_single(PipelineStage::Compute, library, "main", &PipelineState::default());
        let mut decorated = PipelineState::default();
        decorated.color_formats = vec![TextureFormat::Rgba8Unorm];
        assert_eq!(
            empty,
            canonical_single(PipelineStage::Compute, library, "main", &decorated),
            "compute state bytes do not change the Metal-visible content"
        );
        assert_ne!(
            empty,
            canonical_single(PipelineStage::Graphics, library, "main", &decorated),
            "a different stage is a different canonical key"
        );
        assert_ne!(
            empty,
            canonical_single(PipelineStage::Compute, library, "other", &PipelineState::default()),
            "a different function entry is a different canonical key"
        );
        assert_ne!(
            empty,
            canonical_single(
                PipelineStage::Compute,
                b"other-metallib",
                "main",
                &PipelineState::default()
            ),
            "a different function library is a different canonical key"
        );
    }
    /// ADR-033: one canonical table covers the standard D3D12 / Xbox Series
    /// set, the BC formats and every `*_TYPELESS` family. Every row has a
    /// distinct PSO code and kind 8 wire code; the pre-ADR codes 0-19 keep
    /// their meaning.
    #[test]
    fn canonical_table_covers_the_standard_set_and_round_trips_codes() {
        let required = [
            (2u32, "R32G32B32A32_FLOAT"),
            (10, "R16G16B16A16_FLOAT"),
            (11, "R16G16B16A16_UNORM"),
            (12, "R16G16B16A16_UINT"),
            (13, "R16G16B16A16_SNORM"),
            (14, "R16G16B16A16_SINT"),
            (16, "R32G32_FLOAT"),
            (17, "R32G32_UINT"),
            (18, "R32G32_SINT"),
            (20, "D32_FLOAT_S8X24_UINT"),
            (24, "R10G10B10A2_UNORM"),
            (25, "R10G10B10A2_UINT"),
            (26, "R11G11B10_FLOAT"),
            (28, "R8G8B8A8_UNORM"),
            (29, "R8G8B8A8_UNORM_SRGB"),
            (30, "R8G8B8A8_UINT"),
            (31, "R8G8B8A8_SNORM"),
            (32, "R8G8B8A8_SINT"),
            (34, "R16G16_FLOAT"),
            (35, "R16G16_UNORM"),
            (36, "R16G16_UINT"),
            (37, "R16G16_SNORM"),
            (38, "R16G16_SINT"),
            (40, "D32_FLOAT"),
            (41, "R32_FLOAT"),
            (42, "R32_UINT"),
            (43, "R32_SINT"),
            (45, "D24_UNORM_S8_UINT"),
            (49, "R8G8_UNORM"),
            (50, "R8G8_UINT"),
            (51, "R8G8_SNORM"),
            (52, "R8G8_SINT"),
            (54, "R16_FLOAT"),
            (55, "D16_UNORM"),
            (56, "R16_UNORM"),
            (57, "R16_UINT"),
            (58, "R16_SNORM"),
            (59, "R16_SINT"),
            (61, "R8_UNORM"),
            (62, "R8_UINT"),
            (63, "R8_SNORM"),
            (64, "R8_SINT"),
            (65, "A8_UNORM"),
            (67, "R9G9B9E5_SHAREDEXP"),
            (71, "BC1_UNORM"),
            (72, "BC1_UNORM_SRGB"),
            (74, "BC2_UNORM"),
            (75, "BC2_UNORM_SRGB"),
            (77, "BC3_UNORM"),
            (78, "BC3_UNORM_SRGB"),
            (80, "BC4_UNORM"),
            (81, "BC4_SNORM"),
            (83, "BC5_UNORM"),
            (84, "BC5_SNORM"),
            (85, "B5G6R5_UNORM"),
            (86, "B5G5R5A1_UNORM"),
            (87, "B8G8R8A8_UNORM"),
            (88, "B8G8R8X8_UNORM"),
            (91, "B8G8R8A8_UNORM_SRGB"),
            (93, "B8G8R8X8_UNORM_SRGB"),
            (95, "BC6H_UF16"),
            (96, "BC6H_SF16"),
            (98, "BC7_UNORM"),
            (99, "BC7_UNORM_SRGB"),
        ];
        for (dxgi, name) in required {
            let format = TextureFormat::from_dxgi(dxgi)
                .unwrap_or_else(|error| panic!("DXGI {dxgi}: {error}"));
            assert!(
                format.name().contains(name),
                "DXGI {dxgi} maps to {} ({})",
                format.name(),
                format.mtl_pixel_format()
            );
        }

        // Every typeless family resolves and names its concrete base.
        for dxgi in [
            1u32, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60, 70, 73, 76, 79, 82, 90, 92, 94, 97,
        ] {
            let format = TextureFormat::from_dxgi(dxgi)
                .unwrap_or_else(|error| panic!("typeless DXGI {dxgi}: {error}"));
            assert!(format.is_typeless(), "DXGI {dxgi} must be typeless");
            assert!(
                format.typeless_base().is_some(),
                "DXGI {dxgi} must name a concrete base"
            );
        }

        // Codes 0-19 keep their pre-ADR meaning.
        for (code, expected) in [
            (0u8, TextureFormat::Bc1Rgba),
            (1, TextureFormat::Bc2Rgba),
            (2, TextureFormat::Bc3Rgba),
            (3, TextureFormat::Bc4RUnorm),
            (4, TextureFormat::Bc5RgUnorm),
            (5, TextureFormat::Bc6hRgbUf16),
            (6, TextureFormat::Bc7Rgba),
            (7, TextureFormat::Rgba8Unorm),
            (8, TextureFormat::Rgba8Srgb),
            (9, TextureFormat::Bgra8Unorm),
            (10, TextureFormat::Rg11g11b10Float),
            (11, TextureFormat::Rgb10a2Unorm),
            (12, TextureFormat::R32Float),
            (13, TextureFormat::R16Float),
            (14, TextureFormat::Depth32Float),
            (15, TextureFormat::Depth24Stencil8),
            (16, TextureFormat::Depth32FloatStencil8),
            (17, TextureFormat::Rgba16Float),
            (18, TextureFormat::R32Uint),
            (19, TextureFormat::R32Sint),
        ] {
            assert_eq!(
                TextureFormat::from_code(code),
                Some(expected),
                "code {code}"
            );
            assert_eq!(expected.code(), code, "{} code", expected.name());
        }
        let mut codes = std::collections::HashSet::new();
        let mut wires = std::collections::HashSet::new();
        for format in TextureFormat::ALL {
            assert!(codes.insert(format.code()), "duplicate code for {format:?}");
            assert_eq!(TextureFormat::from_code(format.code()), Some(format));
            assert!(wires.insert(format.wire_code()), "duplicate wire code");
        }

        // Unsupported DXGI values are named refusals, never substitutes.
        for (dxgi, name) in [
            (5u32, "R32G32B32_TYPELESS"),
            (6, "R32G32B32_FLOAT"),
            (7, "R32G32B32_UINT"),
            (8, "R32G32B32_SINT"),
            (68, "R8G8_B8G8_UNORM"),
            (69, "G8R8_G8B8_UNORM"),
            (89, "R10G10B10_XR_BIAS_A2_UNORM"),
        ] {
            let error = TextureFormat::from_dxgi(dxgi).expect_err("must be refused");
            assert!(error.name().contains(name), "DXGI {dxgi}: {error}");
        }
    }

    /// The D24S8 substitution keeps Metal from aborting on Apple Silicon while
    /// devices that report 24-bit support keep the 24-bit descriptor.
    #[test]
    fn d24s8_substitutes_on_devices_without_24_bit_depth() {
        let legacy = FormatSupport {
            bc_texture_compression: true,
            depth24_stencil8: false,
        };
        let native = FormatSupport {
            bc_texture_compression: true,
            depth24_stencil8: true,
        };
        assert_eq!(
            TextureFormat::Depth24Stencil8.mtl_pixel_format_on(legacy),
            260
        );
        assert_eq!(
            TextureFormat::Depth24Stencil8.mtl_pixel_format_on(native),
            255
        );
        assert_eq!(
            TextureFormat::Depth24Stencil8.stencil_plane_format(legacy),
            Some(261)
        );
        assert_eq!(
            TextureFormat::Depth24Stencil8.stencil_plane_format(native),
            Some(262)
        );
        // The typeless D24G8 base is always created with the safe combined
        // format; its depth and stencil views use the plane formats.
        assert_eq!(TextureFormat::R24G8Typeless.mtl_pixel_format(), 260);
        assert_eq!(TextureFormat::R24UnormX8Typeless.mtl_pixel_format(), 252);
        assert_eq!(TextureFormat::X24TypelessG8Uint.mtl_pixel_format(), 261);
    }

    /// Typeless -> typed views are accepted inside one element-size family and
    /// refused across families; typed textures need the sRGB pair or their own
    /// format.
    #[test]
    fn typeless_view_reinterpretation_is_family_limited() {
        let typeless = |format| TextureDesc {
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 1,
            sample_count: 1,
            array_layers: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsage {
                shader_read: true,
                shader_write: true,
                render_target: true,
                depth_stencil: false,
            },
            label: None,
        };
        let rgba8 = typeless(TextureFormat::Rgba8Typeless);
        // Inside the 32-bit family: R32_UINT and RGBA8 both resolve.
        assert!(
            ViewPlan::resolve_as(
                &rgba8,
                TextureViewKind::Uav,
                TextureSubresource::single(0, 0),
                TextureFormat::R32Uint,
                FormatSupport {
                    bc_texture_compression: true,
                    depth24_stencil8: false,
                },
            )
            .is_ok()
        );
        assert!(
            ViewPlan::resolve_as(
                &rgba8,
                TextureViewKind::Srv,
                TextureSubresource::single(0, 0),
                TextureFormat::Rgba8Unorm,
                FormatSupport {
                    bc_texture_compression: true,
                    depth24_stencil8: false,
                },
            )
            .is_ok()
        );
        // Across the 64-bit family and to depth: refused.
        for refused in [TextureFormat::Rgba16Float, TextureFormat::Depth32Float] {
            assert!(
                ViewPlan::resolve_as(
                    &rgba8,
                    TextureViewKind::Srv,
                    TextureSubresource::single(0, 0),
                    refused,
                    FormatSupport {
                        bc_texture_compression: true,
                        depth24_stencil8: false,
                    },
                )
                .is_err(),
                "{} must not view a typeless RGBA8 resource",
                refused.name()
            );
        }
    }

    /// The GPU proof required by ADR-033: on the real device, create the
    /// Boot #2 target and every family the table grew, and create the typed
    /// views. Ignored by default; run under `.swarm/bin/gpu-lock` with
    /// `--ignored`.
    #[test]
    #[ignore = "GPU proof; run under .swarm/bin/gpu-lock with --ignored"]
    fn gpu_creates_the_full_format_set_and_typeless_views() {
        let transport = DirectMetalTransport::new().expect("Metal device should open");
        let support = transport.format_support();
        println!(
            "gpu proof: BC {}, 24-bit depth {}",
            support.bc_texture_compression, support.depth24_stencil8
        );
        let mut registry = TextureRegistry::new(&transport).expect("texture registry");

        let colour = |format, shader_write, render_target| TextureDesc {
            width: 640,
            height: 360,
            depth: 1,
            mip_levels: 1,
            sample_count: 1,
            array_layers: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsage {
                shader_read: true,
                shader_write,
                render_target,
                depth_stencil: false,
            },
            label: None,
        };

        // Boot #2: a 640x360 R8Uint UAV + RT texture, exactly the resource
        // the live title failed to register.
        registry
            .register(1, colour(TextureFormat::R8Uint, true, true))
            .expect("640x360 R8Uint UAV+RT creation");
        registry
            .create_view(1, TextureViewKind::Uav, TextureSubresource::single(0, 0))
            .expect("R8Uint UAV view");
        registry
            .create_view(1, TextureViewKind::Rtv, TextureSubresource::single(0, 0))
            .expect("R8Uint RTV view");

        // Typeless RGBA8 viewed as R32Uint and as RGBA8.
        registry
            .register(2, colour(TextureFormat::Rgba8Typeless, true, true))
            .expect("typeless RGBA8 creation");
        registry
            .create_view_as(
                2,
                TextureViewKind::Uav,
                TextureSubresource::single(0, 0),
                TextureFormat::R32Uint,
            )
            .expect("typeless RGBA8 -> R32Uint UAV");
        registry
            .create_view_as(
                2,
                TextureViewKind::Srv,
                TextureSubresource::single(0, 0),
                TextureFormat::Rgba8Unorm,
            )
            .expect("typeless RGBA8 -> RGBA8 SRV");
        assert!(
            registry
                .create_view_as(
                    2,
                    TextureViewKind::Srv,
                    TextureSubresource::single(0, 0),
                    TextureFormat::Rgba16Float,
                )
                .is_err(),
            "cross-family typeless view must be refused"
        );

        // BC1/BC3/BC7 (the device reports BC support on Apple Silicon).
        if support.bc_texture_compression {
            for (id, format) in [
                (3u64, TextureFormat::Bc1Rgba),
                (4, TextureFormat::Bc3Rgba),
                (5, TextureFormat::Bc7Rgba),
            ] {
                let mut desc = colour(format, false, false);
                desc.width = 64;
                desc.height = 64;
                registry
                    .register(id, desc)
                    .unwrap_or_else(|error| panic!("{} creation: {error}", format.name()));
                registry
                    .create_view(id, TextureViewKind::Srv, TextureSubresource::single(0, 0))
                    .unwrap_or_else(|error| panic!("{} SRV: {error}", format.name()));
            }
        }

        // R11G11B10F colour target.
        registry
            .register(6, colour(TextureFormat::Rg11g11b10Float, false, true))
            .expect("R11G11B10F target creation");
        registry
            .create_view(6, TextureViewKind::Rtv, TextureSubresource::single(0, 0))
            .expect("R11G11B10F RTV view");

        // D32F and D24S8 targets; D24S8 uses the substitution on Apple.
        let depth = |format| TextureDesc {
            width: 640,
            height: 360,
            depth: 1,
            mip_levels: 1,
            sample_count: 1,
            array_layers: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsage::depth_attachment(),
            label: None,
        };
        registry
            .register(7, depth(TextureFormat::Depth32Float))
            .expect("D32F target creation");
        registry
            .create_view(7, TextureViewKind::Dsv, TextureSubresource::single(0, 0))
            .expect("D32F DSV view");
        registry
            .register(8, depth(TextureFormat::Depth24Stencil8))
            .expect("D24S8 target creation (substituted on Apple Silicon)");
        registry
            .create_view(8, TextureViewKind::Dsv, TextureSubresource::single(0, 0))
            .expect("D24S8 DSV view");
        assert_eq!(
            registry
                .get(8)
                .unwrap()
                .desc()
                .format
                .mtl_pixel_format_on(support),
            if support.depth24_stencil8 { 255 } else { 260 },
            "D24S8 effective Metal format"
        );

        // ADR-042 / Boot #11/#12: the 33x33x33 FP16 unordered-access volume
        // must create as a real `MTLTextureType3D` (7) and take a UAV view.
        // Before the canonical enum fix this descriptor was built as a
        // multisample array and the host asserted.
        let mut volume = colour(TextureFormat::Rgba16Float, true, false);
        volume.width = 33;
        volume.height = 33;
        volume.depth = 33;
        volume.dimension = TextureDimension::D3;
        assert_eq!(volume.mtl_texture_type(), MTL_TEXTURE_TYPE_3D);
        registry
            .register(9, volume)
            .expect("33x33x33 FP16 UAV 3D creation");
        let created = registry.get(9).expect("33x33x33 volume registered");
        assert_eq!(created.desc().dimension, TextureDimension::D3);
        assert_eq!(created.desc().depth, 33);
        assert_eq!(created.desc().array_layers, 1);
        assert_eq!(created.desc().mtl_texture_type(), 7);
        registry
            .create_view(9, TextureViewKind::Uav, TextureSubresource::single(0, 0))
            .expect("33x33x33 FP16 UAV 3D view");
        println!("gpu proof: 33x33x33 FP16 UAV volume created as MTLTextureType3D and viewed");
        println!(
            "gpu proof: every creation and view succeeded ({} textures)",
            registry.len()
        );
    }

    /// Boot #37 regression: a compute state with no `VCTG` metadata records
    /// `missing` (`Ok(None)`), so registration is never vetoed for missing
    /// metadata. Only a `VCTG`-prefixed record that contradicts itself is a
    /// named refusal.
    #[test]
    fn a_compute_state_without_threadgroup_metadata_records_missing() {
        assert!(
            matches!(compute_threadgroup_from_state(&[]), Ok(None)),
            "an empty compute state records a missing size, not a refusal"
        );
        assert!(
            matches!(
                compute_threadgroup_from_state(b"VPS1 opaque compute state"),
                Ok(None)
            ),
            "historical opaque compute state is still accepted"
        );
        // A container with no PSV0 part yields no size rather than a refusal.
        assert_eq!(
            compute_threadgroup_from_dxil_container(b"DXBC but not a real container"),
            None
        );
    }

    /// The compute threadgroup chunk round-trips and a malformed record is a
    /// named refusal, never a guessed size.
    #[test]
    fn compute_threadgroup_state_round_trips_and_rejects_malformed_records() {
        assert_eq!(
            compute_threadgroup_from_state(&[]).unwrap(),
            None,
            "an empty compute state records no size"
        );
        assert_eq!(
            compute_threadgroup_from_state(b"VPS1 opaque compute state").unwrap(),
            None,
            "historical opaque compute state keeps its meaning"
        );

        let encoded = encode_compute_threadgroup_state([16, 4, 1]);
        assert_eq!(encoded.len(), COMPUTE_THREADGROUP_LEN);
        assert_eq!(
            compute_threadgroup_from_state(&encoded).unwrap(),
            Some([16, 4, 1])
        );
        assert!(
            encode_compute_threadgroup_state([0, 4, 1]).is_empty(),
            "an unknown size contributes no state bytes"
        );

        let mut truncated = encoded.clone();
        truncated.pop();
        assert!(matches!(
            compute_threadgroup_from_state(&truncated),
            Err(RegistryError::InvalidState(
                "compute threadgroup record has the wrong length"
            ))
        ));

        let mut bad_version = encoded.clone();
        bad_version[4] = 9;
        assert!(matches!(
            compute_threadgroup_from_state(&bad_version),
            Err(RegistryError::InvalidState(
                "compute threadgroup record has an unknown version"
            ))
        ));

        let mut zero = encoded;
        zero[5..7].copy_from_slice(&0u16.to_le_bytes());
        assert!(matches!(
            compute_threadgroup_from_state(&zero),
            Err(RegistryError::InvalidState(
                "compute threadgroup record declares a zero dimension"
            ))
        ));
    }

    /// The `PSV0` runtime-info parse reads a real compute container's declared
    /// `numthreads` and refuses a graphics container.
    #[test]
    fn compute_threadgroup_from_psv0_reads_only_a_compute_stage() {
        let psv = |stage: u8, threads: [u16; 3]| {
            let mut out = Vec::new();
            out.extend_from_slice(&48u32.to_le_bytes());
            let mut info = [0u8; 48];
            info[24] = stage;
            for (index, value) in threads.into_iter().enumerate() {
                info[36 + 4 * index..40 + 4 * index]
                    .copy_from_slice(&u32::from(value).to_le_bytes());
            }
            out.extend_from_slice(&info);
            out
        };
        let container = |psv: &[u8]| {
            // `DXBC` header + one part table entry, enough for `Container::parse`.
            const HEADER: usize = 0x20;
            let table = HEADER + 4;
            let total = table + 8 + psv.len();
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0; 16]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(table as u32).to_le_bytes());
            out.extend_from_slice(b"PSV0");
            out.extend_from_slice(&(psv.len() as u32).to_le_bytes());
            out.extend_from_slice(psv);
            out
        };

        // Stage 5 is compute; the PSV0 runtime info carries 16x4x1.
        assert_eq!(
            compute_threadgroup_from_dxil_container(&container(&psv(5, [16, 4, 1]))),
            Some([16, 4, 1])
        );
        // A pixel shader's PSV0 has no threadgroup fields to read, even when
        // the bytes at those offsets are nonzero.
        assert_eq!(
            compute_threadgroup_from_dxil_container(&container(&psv(0, [16, 4, 1]))),
            None
        );
        // A runtime info block shorter than version 2 is not a source.
        let mut short = psv(5, [16, 4, 1]);
        short[0..4].copy_from_slice(&40u32.to_le_bytes());
        short.truncate(4 + 40);
        assert_eq!(
            compute_threadgroup_from_dxil_container(&container(&short)),
            None
        );
        // A container with no PSV0 part is not a source.
        let mut no_psv = container(&psv(5, [16, 4, 1]));
        let part_at = 0x20 + 4;
        no_psv[part_at..part_at + 4].copy_from_slice(b"NOPE");
        assert_eq!(compute_threadgroup_from_dxil_container(&no_psv), None);
    }

    /// Cycle 73: the state-lock hold is narrowed by hashing the stored digest
    /// instead of the whole canonical blob, and by validating a caller's key
    /// against the inputs in place instead of re-deriving it. Both changes must
    /// stay exact: a key never matches different inputs, and equal keys still
    /// compare equal.
    #[test]
    fn the_cheap_pipeline_key_still_validates_exact_inputs() {
        let vertex = vec![0xA5u8; 4096];
        let fragment = vec![0x5Au8; 4096];
        let stages = [
            StageLibrary {
                role: FunctionRole::Vertex,
                metallib: &vertex,
                entry: "vs_main",
            },
            StageLibrary {
                role: FunctionRole::Fragment,
                metallib: &fragment,
                entry: "ps_main",
            },
        ];
        let state = b"VPS1state";
        let key = PipelineKey::from_stages(&stages, PipelineStage::Graphics, state);
        assert!(key.matches_stages(&stages, PipelineStage::Graphics, state));

        // The same stage set in the other order is the same key and matches.
        let reordered = [
            StageLibrary {
                role: FunctionRole::Fragment,
                metallib: &fragment,
                entry: "ps_main",
            },
            StageLibrary {
                role: FunctionRole::Vertex,
                metallib: &vertex,
                entry: "vs_main",
            },
        ];
        assert_eq!(
            key,
            PipelineKey::from_stages(&reordered, PipelineStage::Graphics, state)
        );
        assert!(key.matches_stages(&reordered, PipelineStage::Graphics, state));

        // Any changed input is a mismatch, never a silent acceptance.
        assert!(!key.matches_stages(&stages, PipelineStage::Graphics, b"VPS1stafe"));
        assert!(!key.matches_stages(&stages, PipelineStage::Mesh, state));
        assert!(!key.matches_stages(&stages[..1], PipelineStage::Graphics, state));
        let renamed = [
            StageLibrary {
                role: FunctionRole::Vertex,
                metallib: &vertex,
                entry: "vs_other",
            },
            StageLibrary {
                role: FunctionRole::Fragment,
                metallib: &fragment,
                entry: "ps_main",
            },
        ];
        assert!(!key.matches_stages(&renamed, PipelineStage::Graphics, state));

        // The single-library constructor validates the same way.
        let single = PipelineKey::from_parts(&vertex, "cs_main", PipelineStage::Compute, state);
        assert!(single.matches_parts(&vertex, "cs_main", PipelineStage::Compute, state));
        assert!(!single.matches_parts(&vertex, "cs_other", PipelineStage::Compute, state));
        assert!(!single.matches_parts(&fragment, "cs_main", PipelineStage::Compute, state));

        // Equal keys hash equal; a different key has a different digest, so a
        // digest-only hash cannot merge them in a map bucket.
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let same = PipelineKey::from_stages(&stages, PipelineStage::Graphics, state);
        let mut a = DefaultHasher::new();
        key.hash(&mut a);
        let mut b = DefaultHasher::new();
        same.hash(&mut b);
        assert_eq!(a.finish(), b.finish());
        assert_eq!(key, same);
        assert_ne!(
            key,
            PipelineKey::from_stages(&stages, PipelineStage::Graphics, b"VPS1statf")
        );
    }
}
