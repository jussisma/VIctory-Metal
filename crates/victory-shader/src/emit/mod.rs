//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it; a wave64 one on a
//! host of 32-lane waves declares 32 and runs in halves
//! ([`Options::host_wave32`]). `narrow_waves` only ever travels with
//! `host_wave32`: the pair without it would read the upper half of every lane
//! mask as zero and is refused ([`ShaderError::Options`], ADR-025a).
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host. One
//!   of two immediate samplers chosen by uniform control flow takes two
//!   entries; the sampling runs with both and the result is chosen.
//! * **Root CBVs** as root descriptors `b<i>` in [`ROOT_CBV_SPACE`], `i`
//!   the title's root parameter index ([`HostShader::root_cbvs`]); the
//!   address the title sets is the buffer's.
//! * **Root SRVs and root UAVs** (raw buffers; changed 2026-11-24) are
//!   resource-heap views the host makes: a raw SRV (UAV) of the whole host
//!   copy holding the root address, at the heap index the host writes into
//!   the [`HostShader::user_data`] entry marked [`ROOT_SRV_VIEW`]
//!   ([`ROOT_UAV_VIEW`]) (dword `index` = the root descriptor's own first
//!   user-data dword, which such a program never reads as data), and the
//!   root address's byte offset in that copy into the entry marked
//!   [`ROOT_VIEW_OFFSET`] (its second); the shader adds that offset to
//!   every offset it reads at. Host root descriptors have no bounds, so a
//!   shader reading past the copy read other memory or faulted; through
//!   the view it reads 0 and its writes there are dropped. One view per
//!   host copy (and kind) serves every draw of a list. In programs that
//!   use title memory (below) root SRVs and UAVs are title memory instead;
//!   elsewhere [`HostShader::root_srvs`] and [`HostShader::root_uavs`] now
//!   hold only the host's own tables (`VIEW_STRIDES`).
//! * **Vertex fetch** (added 2026-11-23). Grand Theft Auto VI's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the shader reads it as the root SRV view above. The
//!   vertex index, the stride and the attribute offset are the shader's
//!   own arithmetic on data in that buffer (per-stream headers), not
//!   descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. A dynamic integer
//!   view gets a second, integer-annotated handle and guarded `.i32` loads
//!   and stores; float views keep the `.f32` path. The host's view at that
//!   index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way. Buffers read by element through
//!   the resource heap (no used-resource entry, so no stride) are raw too,
//!   addressed at element × the view's stride + offset, the stride from
//!   the view-stride table: root SRV `t`[`VIEW_STRIDES`] in
//!   [`ROOT_CBV_SPACE`], listed in [`HostShader::root_srvs`], whose dword
//!   `i` the host keeps at the byte stride of the buffer view at heap
//!   index `i`.
//! * **Constant buffers in the heap** (added 2026-11-24): scalar buffer
//!   loads through a descriptor taken from the resource heap itself (root
//!   type 5, so no used-resource entry) read a raw buffer view, not a
//!   constant buffer view: the title's constant buffers are 16-byte
//!   aligned, the host's views 256. The host makes a raw view at the
//!   constant buffer's address for each constant buffer view in the heap.
//!   Constant buffers in descriptor tables are read the same way (scalar
//!   loads and per-lane rows), so tables are never copied per draw.
//! * **Rectangle lists** ([`rectangle_gs`]): a geometry shader made from a
//!   vertex shader's outputs completes each rectangle with its fourth
//!   corner opposite the right angle ([`right_angle`]), as the console's
//!   hardware does.
//! * **Non-provoking vertex values** (#203): a pixel program's reads of
//!   P10 and P20 (`v_interp_mov_f32`) are flat inputs of their own
//!   ([`VERTEX_DELTAS`]), which a geometry shader made from the vertex
//!   shader computes per triangle ([`vertex_delta_gs`]). The host's
//!   `GetAttributeAtVertex` makes a pipeline D3DMetal runs as a no-op.
//! * **Heap indices** (added 2026-11-24) are clamped to [`HEAP_VIEWS`] − 1
//!   (samplers [`HEAP_SAMPLERS`] − 1): the host's heaps have at least that
//!   many slots, those past its own null, so an index past the heap (data
//!   still wrong; the console would read whatever memory follows its heap)
//!   reads nothing instead of faulting the device.
//! * **Buffer views at computed heap indices** (added 2026-11-24): a
//!   buffer read through a descriptor the shader takes from the resource
//!   heap itself first looks up the view-stride table (root SRV
//!   `t`[`VIEW_STRIDES`], which then covers every index below
//!   [`HEAP_VIEWS`], dynamic slots too); where it holds 0 (no buffer view
//!   there) the shader reads heap index [`NULL_BUFFER_VIEW`] instead (for
//!   unordered access the index below), which the host keeps a null raw
//!   buffer SRV (UAV). The index comes from data, and a texture descriptor
//!   read as a buffer one is a wild address (the texture's shifted 8 bits
//!   down: GPU faults at low addresses).
//! * **Heap access** ([`HostShader::heap`], [`HostShader::heap_writes`],
//!   added 2026-11-24): whether the shader takes descriptors from the
//!   resource heap itself, and unordered access views among them; the
//!   host then keeps everything the heap's views reach current, and
//!   copies back what such views may have written.
//!
//! * **Texture atomics** (added 2026-11-23): a texture UAV the shader uses
//!   atomically is declared a 32-bit unsigned single-channel view; the
//!   host's view at that index must be an R32 integer view. Global loads
//!   from a root SRV read it raw. 64-bit texture atomics (two dwords per
//!   value; added 2026-11-24) are SM 6.6's on typed heap resources: the
//!   host's view must be `R32G32_UINT` (low dword in R) and the device must
//!   report 64-bit atomics on typed resources (options 9) and on descriptor
//!   heap resources (options 11), else the pipeline is refused.
//!
//! * **Root parameters past the user SGPRs** (added 2026-11-24): a
//!   compute program whose root signature does not fit its 16 user SGPRs
//!   loads the rest from memory whose 40-bit address is in user data 0-1;
//!   the table starts with user-data dword 16. They are user data as any
//!   other: the host fills dword `index` as above.
//! * What shaders write through a root UAV is the title's to see.
//! * **Title memory** (added 2026-11-24, decision 0005's unified-memory
//!   item): accesses at addresses the program computes (pointers in root
//!   constants or loaded from memory, BVH nodes) go through a page table,
//!   the root SRV `t0` in [`MEMORY_SPACE`] ([`HostShader::memory`]), dwords:
//!   4096 level-1 entries for address bits 28-39 (a level-2 block number,
//!   0 for none), then blocks of 4096 entries for bits 16-27 (64 KiB pages),
//!   two dwords each: the resource-heap index of a raw SRV of the host
//!   memory holding the page, whose raw UAV is the next index, and the low
//!   dword of the title address that memory starts at (byte offset =
//!   address low dword - it). Block 0 names null views (its entry 0 is
//!   how the shader tells a miss); addresses at or above 2^40 use it. The
//!   root UAV `u0` in [`MEMORY_SPACE`] ([`HostShader::memory_writes`]) takes
//!   bit `block × 4096 + page` for each page a shader writes (pages of an
//!   access's first and last byte: what the host copies back) and for each
//!   page with no copy an access reached, or for an address whose 256 MiB
//!   region has no block, bit `level-1 index` (block 0's bits). Reads there
//!   give 0, writes are dropped. In such a program (and one with root
//!   parameters past its user SGPRs) root SRVs and UAVs are title memory
//!   too: no root views; the shader reads their addresses as user data
//!   (root type [`RootType::Descriptor`] in [`HostShader::user_data`],
//!   dword 0 the address's low dword, 1 the high), and the host must have
//!   a copy holding each such address.
//! * **View addresses** ([`HostShader::view_addresses`]): a buffer
//!   descriptor's dwords 0-1 read as numbers (the BVH SRV's base address)
//!   and an image descriptor's dwords 1-3 read only for sizes come from the
//!   root SRV `t1` in [`MEMORY_SPACE`]: per resource-heap index, four
//!   dwords, a console descriptor's first four as far as the host knows
//!   them: a buffer view's title address (high dword bits 0-15; stride bits
//!   0), a texture view's width and height - 1 (dword 1 bits 30-31, dword 2
//!   bits 0-13 and 14-29), first and last level (dword 3 bits 12-15, 16-19)
//!   and type (bits 28-31) with an identity swizzle; zeros for anything
//!   else.
//! * **Write marks** ([`HostShader::view_marks`], with
//!   [`Options::view_marks`]; added 2026-11-25): every store or atomic
//!   through an unordered buffer view from the heap (tables, the heap
//!   itself, root UAVs as their heap views) also sets bits in the root UAV
//!   `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`], a bitmap of
//!   [`VIEW_WRITE_BITS`] bits, so the host copies back only what shaders
//!   wrote. The root SRV `t`[`VIEW_MARKS`] there holds two dwords per heap
//!   index: a base bit and a phase (0-65535); a write of byte `x` of the
//!   view (its offset in the view, an element times the stride plus the
//!   offset) sets bit `base + ((phase + x) >> 16)`, for the access's first
//!   and last byte, at most [`VIEW_WRITE_BITS`] − 1. Base
//!   [`VIEW_MARK_NONE`]: nothing is marked. The host gives each copy of
//!   title memory a run of bits, one per 64 KiB title page it touches, and
//!   a view the bit of its first byte's page as base with that byte's
//!   offset in its page as phase. Writes at computed addresses mark the
//!   page-table bitmap instead ("Title memory").
//! * **Atomic locks** ([`Options::atomic_locks`]; added 2026-11-25): a
//!   64-bit image atomic (an R32G32_UINT view) takes a lock word, reads
//!   the texel, writes the result and frees the lock, in a loop each lane
//!   leaves once it has had the lock. The [`ATOMIC_LOCKS`] lock words are
//!   dwords of the root UAV `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`] from
//!   byte [`ATOMIC_LOCKS_AT`], past the written pages and the read marks,
//!   chosen by a hash of the coordinates (texels that share one only wait
//!   for each other), so such a shader sets [`HostShader::view_marks`] and
//!   the host makes that buffer [`VIEW_WRITES_BYTES`] long, zeroed. Locks
//!   are free again when the shader ends. The lanes of a wave take turns,
//!   one lane a turn. With [`Options::atomic_lock_rounds`] (added
//!   2026-11-26, #240) every lane first tries its lock once in each of
//!   [`ATOMIC_LOCK_ROUNDS`] rounds, the lanes that take it finishing in
//!   that round together, and only the lanes still not done take turns,
//!   in a branch a wave whose lanes all finished skips. On D3DMetal (M5 Pro)
//!   a wave's 64-bit `umax` on distinct texels took 29 µs in turns and
//!   6 µs in rounds. With [`Options::atomic_umax`] (also #240) a
//!   glc-clear `umax` first reduces each texel's lanes of the wave to
//!   their maximum key, one representative a group, in registers, so
//!   only the representatives run the rounds and the turns. In a pixel
//!   program helper lanes skip the lock in rounds: their atomics are
//!   discarded, so they could never take it. A
//!   lane waiting for a lock another wave holds gives up after
//!   [`ATOMIC_LOCK_SPINS`] tries in compute and mesh programs
//!   ([`ATOMIC_LOCK_SPINS_DRAWN`] in the others, whose draws macOS ends
//!   when they run long) and goes on without it, so a lock nobody frees
//!   cannot hang the GPU, but that lane's update can be lost (#240). A
//!   lock is left taken when the host GPU ends a shader that held it, so
//!   the host frees all of them after a submission it ended. A lane that
//!   gives up adds one to the dword at [`ATOMIC_LOCKS_GAVE_UP_AT`], which
//!   the host reads, clears and logs after every submission.
//! * **Read marks** (with [`Options::view_marks`]; added 2026-11-25):
//!   every image instruction that reads a texture shader view the program
//!   takes from the resource heap itself (not through a table, whose slots
//!   the host makes for the draw) also sets bit
//!   [`VIEW_READS`] + the view's heap index in the same bitmap, after the
//!   written pages, where still clear: the host makes views it left null
//!   until a shader reads them (textures the title placed itself).
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). [`translate_shader`] and [`emit_shader`] are
//! the same two with the translation's own statistics attached
//! ([`TranslatedShader`], task C32): the numbers are computed where the decoded
//! program is in memory, so no consumer parses the payload again and the vertex
//! stage — the one that decides clip position — gets a row even when the bytes
//! the guest hands over are not a container. The root constants of each stage
//! must cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).

mod bitcode;
#[cfg(test)]
mod census_tests;
#[cfg(test)]
mod xbox_helpers_tests;
#[cfg(all(test, windows))]
mod bvh_tests;
mod container;
#[cfg(all(test, windows))]
mod crosslane_tests;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod flow_tests;
#[cfg(all(test, windows))]
mod halves_tests;
/// The phase-safe cross-half design and its threadgroup budget (ADR-216).
mod halves_cross;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
#[cfg(all(test, windows))]
mod image_store_tests;
mod lower;
mod mesh_pack;
#[cfg(test)]
mod position_store_tests;
#[cfg(test)]
mod mark_tests;
mod deltas;
mod rect;
mod root_signature;
pub use container::sign as sign_container;
pub use deltas::{VERTEX_DELTA_TOP, VERTEX_DELTAS, needs_vertex_deltas, vertex_delta_gs};
pub use mesh_pack::{
    MeshPackProof, MeshPruneReason, MeshRowProof, fits_mesh_output_budget, mesh_pack_proof,
};
pub use rect::{rectangle_gs, right_angle};
pub use root_signature::{
    DescriptorKind, DescriptorRange, MAX_BLOB_BYTES, MAX_ROOT_PARAMETERS, MAX_STATIC_SAMPLERS,
    ParameterKind, RangeKind, RootParameter, RootSampler, RootSignature, SignatureFlags,
    Visibility, translated_pipeline_root_signature, translated_root_signature,
};
#[cfg(all(test, windows))]
mod memory_tests;
#[cfg(test)]
mod defaults_tests;
mod sampler;
#[cfg(all(test, windows))]
mod semantics_tests;
mod shader;
pub mod stats;
#[cfg(all(test, windows))]
mod stride_tests;
#[cfg(all(test, windows))]
mod synthetic_tests;
#[cfg(test)]
mod typed_buffer_tests;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
mod wave;
mod wave_audit;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType, StageIo};
use crate::{ShaderError, io, ir, resource, structure};

pub use lower::{
    POSITION_CHANNEL_UNSOURCED, POSITION_CHANNEL_UNSTORED, POSITION_W_FILL, PositionRow,
    PositionSource, two_slot_read_family_counts,
};
pub use sampler::StaticSampler;
pub use stats::{
    StatsSource, StatsUnavailable, TranslationStats, ZeroStubClass, ZeroStubCounts,
    program_translation_stats, program_words, stage_translation_summary, translation_stats,
    translation_stats_or_reason, vertex_translation_summary,
};
pub use shader::{
    ATOMIC_LOCK_ROUNDS, ATOMIC_LOCK_SPINS, ATOMIC_LOCK_SPINS_DRAWN, ATOMIC_LOCKS, ATOMIC_LOCKS_AT,
    ATOMIC_LOCKS_GAVE_UP_AT, HEAP_SAMPLERS, HEAP_VIEWS, MEMORY_SPACE, NULL_BUFFER_VIEW,
    ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE, VIEW_INTEGER, VIEW_MARK_NONE, VIEW_MARKS,
    VIEW_READS, VIEW_SIGNED, VIEW_STRIDE_BITS, VIEW_STRIDES, VIEW_WRITE_BITS, VIEW_WRITES,
    VIEW_WRITES_BYTES,
};

/// The loop limit without an override: 2^14.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `VICTORY_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass is still slow (2^14 times a 4K screen
/// is about 10^11 iterations); a lower limit shows whether such loops are
/// what makes a frame slow, a higher one whether the limit cuts a genuine
/// loop short. The value is part of the translation, so the shader cache
/// must key on it (`victory-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the host binds as root descriptors: `t<index>`
    /// in [`ROOT_CBV_SPACE`] (the host's own tables, and title root SRVs in
    /// programs using title memory; others are views, module notes).
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the host binds as root descriptors:
    /// `u<index>` in [`ROOT_CBV_SPACE`] (likewise).
    pub root_uavs: Vec<u8>,
    /// The exclusive byte end of reads from each raw root SRV whose offsets
    /// are all known. An omitted slot may read anywhere in its buffer.
    pub root_srv_bytes: Vec<(u8, u32)>,
    /// Whether the shader reads title memory at addresses it computes: the
    /// host binds the page table `t0` in [`MEMORY_SPACE`] (module notes,
    /// "Title memory").
    pub memory: bool,
    /// Whether the host binds the page bitmap `u0` in [`MEMORY_SPACE`]
    /// (pages written and pages missed): whenever [`HostShader::memory`].
    pub memory_writes: bool,
    /// Whether it reads buffer views' title addresses or texture views'
    /// sizes from their descriptors: the host binds the view addresses `t1`
    /// in [`MEMORY_SPACE`] (module notes, "View addresses").
    pub view_addresses: bool,
    /// Whether it takes descriptors from the resource heap at indices it
    /// computes (root type 5, not through a table): the host cannot tell
    /// which views it reads, so every view in the heap must be current.
    pub heap: bool,
    /// Whether some of those are unordered access views: it may write
    /// through any of the heap's.
    pub heap_writes: bool,
    /// Whether it marks the pages it writes through buffer views: the host
    /// binds the view-mark table `t`[`VIEW_MARKS`] and the bitmap
    /// `u`[`VIEW_WRITES`] in [`MEMORY_SPACE`] (module notes, "Write
    /// marks").
    pub view_marks: bool,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// A translated stage and the numbers the translation itself produced: one
/// lowering is the source of both, so a published row describes exactly the
/// DXIL the host binds (task C32).
///
/// [`Self::host`] is what the pipeline is built from,
/// [`Self::position_row`] the clip position's provenance and
/// [`Self::stats`] the decoder's census, exports, read classes and — for a
/// vertex program — the evaluated clip space
/// ([`TranslationStats::clip_eval`]). [`Self::stage_line`] is the stable,
/// bounded rendering a census publishes.
///
/// `stats` is `Err` only for words the decoder states no instruction for
/// ([`StatsUnavailable::Undecodable`]); a program this crate translated decoded
/// by definition, so a row is never fabricated for one that did not.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedShader {
    /// The host shader: stage, DXIL, and the bindings the root signature is
    /// built from.
    pub host: HostShader,
    /// The clip position's per-channel provenance of the same lowering
    /// (ADR-111); `None` for a program that exports none.
    pub position_row: Option<PositionRow>,
    /// Which seam produced [`Self::stats`]: the emitter
    /// ([`StatsSource::Emit`]) for a translation.
    pub source: StatsSource,
    /// The translation's own numbers, or the named refusal.
    pub stats: Result<TranslationStats, StatsUnavailable>,
    /// Every table entry the program reads at a fixed offset, `(slot,
    /// dword)` ([`resource::table_reads`]): the entries the host binds beside
    /// the ranges the console's metadata declares (Cycle 60).
    pub table_reads: Vec<(u8, u32)>,
}

impl TranslatedShader {
    /// The stage's short tag: `vs`, `ps`, `cs`, `ms`, `as`, `gs`, `hs`, `ds`,
    /// `ls`, `es`. The artifact's own word, never a second mapping.
    pub fn stage_word(&self) -> &'static str {
        match &self.stats {
            Ok(stats) => stats
                .stage
                .unwrap_or_else(|| stats::stage_name(self.host.stage)),
            Err(_) => stats::stage_name(self.host.stage),
        }
    }

    /// The stage's bounded row prefix: `stage=vs src=emit ` and
    /// [`TranslationStats::summary_line`], or `stage=vs src=emit
    /// unavailable=<class>` when the words did not decode.
    ///
    /// Never longer than [`stats::MAX_STAGE_LINE`], never a newline, never a
    /// byte, a path or an asset. A publication adds its own fields (the bind
    /// metadata of [`Self::host`]) under its own bound.
    pub fn stage_line(&self) -> String {
        match &self.stats {
            Ok(stats) => stats.stage_line(self.source),
            Err(why) => format!(
                "stage={} src={} unavailable={}",
                stats::stage_name(self.host.stage),
                self.source.name(),
                why.name()
            ),
        }
    }
}

/// [`UserData::dword`] of a root descriptor's entry that takes the heap
/// index of the host's raw SRV of it (module notes, "Root SRVs and root
/// UAVs"); dwords 0 and 1 are its address (programs using title memory).
pub const ROOT_SRV_VIEW: u32 = 2;
/// As [`ROOT_SRV_VIEW`], for the raw UAV of a root UAV.
pub const ROOT_UAV_VIEW: u32 = 3;
/// [`UserData::dword`] of a root descriptor's entry that takes its
/// address's byte offset in the view [`ROOT_SRV_VIEW`] or [`ROOT_UAV_VIEW`]
/// names.
pub const ROOT_VIEW_OFFSET: u32 = 4;

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants`, `Table` or `Descriptor` (see the module notes for the
    /// value).
    pub root: RootType,
    /// Dword within the parameter; for a root descriptor
    /// [`ROOT_SRV_VIEW`], [`ROOT_UAV_VIEW`] or [`ROOT_VIEW_OFFSET`] name
    /// its view's heap index or its offset in that view instead.
    pub dword: u32,
}

/// How a translation is made.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// Writes through buffer views mark the pages they write (module notes,
    /// "Write marks"); the host must then bind the view-mark table and the
    /// bitmap ([`HostShader::view_marks`]).
    pub view_marks: bool,
    /// 64-bit image atomics run as 32-bit locks around plain loads and
    /// stores (module notes, "Atomic locks"), for hosts that claim the
    /// 64-bit atomics and leave the texels untouched (D3DMetal).
    pub atomic_locks: bool,
    /// With [`Options::atomic_locks`]: every lane of a wave first tries its
    /// lock in [`ATOMIC_LOCK_ROUNDS`] rounds, and only lanes still not done
    /// take turns (module notes, "Atomic locks"). The translation differs,
    /// so the shader cache keys on it.
    pub atomic_lock_rounds: bool,
    /// With [`Options::atomic_lock_rounds`]: a glc-clear 64-bit `umax`
    /// first reduces each texel's lanes of a wave to their maximum key, one
    /// representative a group locking (module notes, "Atomic locks"). The
    /// translation differs, so the shader cache keys on it.
    pub atomic_umax: bool,
    /// Compute-stage biased samples run as gradient samples with the quad
    /// gradients scaled by `2^bias`, for hosts that ignore the bias of a
    /// compute shader's sample (D3DMetal, #30).
    pub bias_as_gradients: bool,
    /// The host's waves have at most 32 lanes (`WaveLaneCountMax` 32:
    /// NVIDIA, Intel), so it refuses `WaveSize(64)`: a console wave64
    /// compute program that needs the console's lanes runs as two waves of
    /// 32, and is refused where it reads across them (`lower::halves`).
    /// The translation differs, so the shader cache keys on it.
    pub host_wave32: bool,
    /// A console wave64 compute program runs as two slots per host lane on a
    /// 32-lane host (`lower::two_slot`): host lane `n` holds console lane `n`
    /// in slot 0 and console lane `n + 32` in slot 1, so a cross-half mask,
    /// reduction, first-lane or lane read is an in-register operation with no
    /// barrier and no threadgroup exchange. Chosen per shader (after `halves`
    /// refuses) and refused by name where it cannot be represented. Requires
    /// [`Options::host_wave32`].
    ///
    /// The translation differs, so the shader cache keys on it.
    pub wave64_two_slot: bool,
    /// The host runs wave64 programs in 32-lane waves whatever `WaveSize`
    /// says (D3DMetal): a compute group that is one console wave of more
    /// than 32 lanes gets group barriers where its lanes read LDS other
    /// lanes may have written, which the console's lockstep made safe.
    ///
    /// ADR-025a: this option must be paired with [`Options::host_wave32`].
    /// Alone it would declare `WaveSize(64)` while the host runs 32-lane
    /// waves, and the upper half of every lane mask would read as zero;
    /// [`translate_with`] and [`emit_with`] refuse that pair with
    /// [`ShaderError::Options`] instead of lowering it.
    pub narrow_waves: bool,
    /// When the acceleration-structure builder does not run (`VICTORY_BVH_NO_HIT=1`),
    /// BVH intersection instructions answer miss immediately without reading
    /// unbuilt title memory.
    pub bvh_no_hit: bool,
}

/// Why [`Options::narrow_waves`] without [`Options::host_wave32`] is refused
/// (ADR-025a): the lowering would declare `WaveSize(64)` and take ballot
/// dword 1 from a host whose waves are 32 lanes, so bits 32..63 of every EXEC
/// and BALLOT read as zero. Refused, never repaired into halves: that is the
/// caller's explicit choice.
pub(crate) const NARROW_WAVES_WITHOUT_HOST_WAVE32: &str =
    "narrow_waves requires host_wave32 (else the upper half of every lane mask reads as zero)";

/// Why [`Options::wave64_two_slot`] is refused without
/// [`Options::host_wave32`]: the two-slot model assumes the host's SIMD wave
/// is 32 lanes, and its family builders take two host ballots, so a 64-lane
/// host would combine two 32-bit ballots that are not the console's halves.
pub(crate) const TWO_SLOT_WITHOUT_HOST_WAVE32: &str =
    "wave64_two_slot requires host_wave32 (two-slot lanes assume a 32-lane SIMD wave)";

impl Options {
    /// Why no sound translation can be made with these options, if none can
    /// (ADR-025a).
    pub(crate) fn refusal(self) -> Option<ShaderError> {
        if self.narrow_waves && !self.host_wave32 {
            return Some(ShaderError::Options(NARROW_WAVES_WITHOUT_HOST_WAVE32));
        }
        (self.wave64_two_slot && !self.host_wave32)
            .then_some(ShaderError::Options(TWO_SLOT_WITHOUT_HOST_WAVE32))
    }
}

/// Metal's limit on a mesh shader's outputs per thread group, in bytes
/// (#132): D3DMetal makes such a pipeline, then marks it a no-op, so its
/// draws are dropped without an error.
pub const METAL_MESH_OUTPUT_BYTES: u32 = 32768;

/// A translated mesh shader's declared outputs per thread group: the counts
/// it declares (the console program's maxima) and the signature components
/// of a vertex and of a primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshOutputs {
    pub vertices: u32,
    pub primitives: u32,
    pub vertex_components: u32,
    pub primitive_components: u32,
}

impl MeshOutputs {
    /// The outputs' size as Metal counts it: 4 bytes per declared component
    /// of each declared vertex and primitive (indices are not counted), not
    /// 16 per signature row. Measured on an M4 with D3DMetal 4.0 beta 3: the
    /// largest shape that draws is exactly [`METAL_MESH_OUTPUT_BYTES`], and
    /// at 128 vertices 17 rows of 59 components draw, 17 of 65 do not.
    pub fn bytes(&self) -> u32 {
        4 * (self.vertex_components * self.vertices + self.primitive_components * self.primitives)
    }

    /// The outputs of a mesh shader being lowered: its declared counts and
    /// the components of the signature elements that have a register.
    pub(crate) fn of(
        outputs: &[container::SigElement],
        prims: &[container::SigElement],
        vertices: u32,
        primitives: u32,
    ) -> Self {
        let components = |els: &[container::SigElement]| {
            els.iter()
                .filter(|e| e.row.is_some())
                .map(|e| u32::from(e.cols))
                .sum()
        };
        MeshOutputs {
            vertices,
            primitives,
            vertex_components: components(outputs),
            primitive_components: components(prims),
        }
    }
}

/// The declared outputs of a translated mesh shader: the counts from its
/// `PSV0` part, the components from its `OSG1` and `PSG1`. None for other
/// stages or a container without them.
pub fn mesh_outputs(dxil: &[u8]) -> Option<MeshOutputs> {
    use crate::dxbc::u32_at;
    let c = Container::parse(dxil).ok()?;
    let psv = c.part(FourCC::PSV0)?.data;
    // The runtime info follows its size; mesh fields up to byte 33.
    let size = u32_at(psv, 0).ok()? as usize;
    let info = psv.get(4..4 + size).filter(|i| i.len() >= 33)?;
    // Shader kind 13: mesh.
    if info[24] != 13 {
        return None;
    }
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    // The components of a signature's elements that have a register.
    let components = |fourcc| -> Option<u32> {
        let Some(part) = c.part(fourcc) else {
            return Some(0);
        };
        let (count, base) = (u32_at(part.data, 0).ok()?, u32_at(part.data, 4).ok()?);
        (0..count as usize).try_fold(0, |sum, i| {
            let at = base as usize + 32 * i;
            let register = u32_at(part.data, at + 20).ok()?;
            let mask = *part.data.get(at + 24)?;
            let counted = (register != u32::MAX).then(|| mask.count_ones());
            Some(sum + counted.unwrap_or(0))
        })
    };
    Some(MeshOutputs {
        vertices: half(12),
        primitives: half(14),
        vertex_components: components(FourCC::OSG1)?,
        primitive_components: components(FourCC::PSG1)?,
    })
}

/// A mesh output signature before and after the linked packer's whole-signature
/// ordering, as the runtime counts it. Produced by [`mesh_output_layout`] for
/// callers that must prove a pair fits without an `MTLDevice` (the hardware
/// integration test in `victory-metal`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshOutputLayout {
    pub vertices: u32,
    pub primitives: u32,
    /// 4 bytes per declared, register-bearing component, before packing.
    pub packed_before: u32,
    /// Metal's aligned layout, before packing.
    pub aligned_before: u32,
    /// The same two counts for the packed signature.
    pub packed_after: u32,
    pub aligned_after: u32,
    /// The packed vertex outputs: `(register row, col, cols, kind)`.
    pub rows_after: Vec<(u32, u8, u8, u8)>,
}

/// The mesh output footprint a translated mesh container declares, and the
/// footprint the linked packer's within-row ordering, row permutation and
/// wide-row splitting reach. `None` for a non-mesh or non-`DXBC` container.
///
/// This is the CPU-side half of the hardware proof: it shows a pair whose
/// aligned layout is over [`METAL_MESH_OUTPUT_BYTES`] fits after packing.
pub fn mesh_output_layout(dxil: &[u8]) -> Result<Option<MeshOutputLayout>, ShaderError> {
    let Some((vertices, primitives)) = mesh_pack::declared_mesh_counts(dxil)? else {
        return Ok(None);
    };
    let c = Container::parse(dxil)?;
    let read = |fourcc| match c.part(fourcc) {
        Some(part) => signature(part.data),
        None => Ok(Vec::new()),
    };
    let before = read(FourCC::OSG1)?;
    let prims = read(FourCC::PSG1)?;
    let packed = |outputs: &[container::SigElement], prims: &[container::SigElement]| -> u32 {
        let components = |els: &[container::SigElement]| -> u32 {
            els.iter()
                .filter(|e| e.row.is_some())
                .map(|e| u32::from(e.cols))
                .sum()
        };
        4 * (components(outputs) * vertices + components(prims) * primitives)
    };
    let packed_before = packed(&before, &prims);
    let aligned_before = vertices
        .saturating_mul(mesh_pack::vertex_aligned(&before))
        .saturating_add(primitives.saturating_mul(mesh_pack::primitive_aligned(&prims)));

    let mut after = before.clone();
    mesh_pack::split_wide_rows(&mut after);
    mesh_pack::pack_within_rows(&mut after);
    if let Some(order) = mesh_pack::row_order(&after) {
        for e in &mut after {
            if let Some(emitted) = e.row.and_then(|row| order.get(&row).copied()) {
                e.row = Some(emitted);
            }
        }
        after.sort_by_key(|e| e.row.unwrap_or(u32::MAX));
    }
    let packed_after = packed(&after, &prims);
    let aligned_after = vertices
        .saturating_mul(mesh_pack::vertex_aligned(&after))
        .saturating_add(primitives.saturating_mul(mesh_pack::primitive_aligned(&prims)));
    Ok(Some(MeshOutputLayout {
        vertices,
        primitives,
        packed_before,
        aligned_before,
        packed_after,
        aligned_after,
        rows_after: after
            .iter()
            .filter_map(|e| e.row.map(|row| (row, e.col, e.cols, e.kind)))
            .collect(),
    }))
}

struct Prepared<'a> {
    c: Container<'a>,
    native: NativeProgram,
    p: ir::Program,
    st: structure::Structured,
    io: io::Io,
    res: resource::Resources,
}

fn prepare(container: &[u8]) -> Result<Prepared<'_>, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::As
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute, mesh or amplification program",
        })?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let (p, st) = crate::range::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    Ok(Prepared {
        c,
        native,
        p,
        st,
        io,
        res,
    })
}

/// Arbitrary (`kind == 0`) input channels read by an emitted pixel shader,
/// keyed by `(UPPERCASE_NAME, semantic_index)` -> 4-bit absolute channel mask.
pub(crate) fn pixel_input_reads(dxil: &[u8]) -> Result<lower::KeptOutputs, ShaderError> {
    let c = Container::parse(dxil)?;
    let Some(part) = c.part(FourCC::ISG1) else {
        return Ok(lower::KeptOutputs::new());
    };
    let mut reads = lower::KeptOutputs::new();
    let count = crate::dxbc::u32_at(part.data, 0)? as usize;
    let base = crate::dxbc::u32_at(part.data, 4)? as usize;
    for i in 0..count {
        let at = base + 32 * i;
        // System value at +12: 0 is arbitrary (non-SV).
        if crate::dxbc::u32_at(part.data, at + 12)? != 0 {
            continue;
        }
        let name_at = crate::dxbc::u32_at(part.data, at + 4)? as usize;
        let name = part
            .data
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let index = crate::dxbc::u32_at(part.data, at + 8)?;
        let rw = *part
            .data
            .get(at + 25)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if rw != 0 {
            let key = (String::from_utf8_lossy(name).to_ascii_uppercase(), index);
            *reads.entry(key).or_insert(0) |= rw;
        }
    }
    Ok(reads)
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container, without write marks.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    translate_with(container, Options::default())
}

/// The real `DXIL` module of the host's no-op compute placeholder.
///
/// A title compute PSO whose console program the lowering refuses still needs a
/// pipeline the host can register: this module is a one-thread `s_endpgm`
/// program, translated by the same emitter every other console compute stage
/// uses, so it is a genuine converter input and never a stub. Its dispatch is
/// never emitted for the title: the producer counts it as a no-op (see
/// `MetalProducer::set_compute_placeholder`).
pub fn placeholder_compute_module() -> Result<Vec<u8>, ShaderError> {
    let container =
        crate::dxbc::build(&[(FourCC::ACCC, &crate::native::noop_compute_part())]);
    let translated = translate_shader(&container, Options::default())?;
    Ok(translated.host.dxil)
}

/// [`translate`] made as `options` say.
pub fn translate_with(container: &[u8], options: Options) -> Result<HostShader, ShaderError> {
    translate_with_row(container, options).map(|(shader, _)| shader)
}

/// [`translate_with`] beside the clip position's provenance
/// ([`PositionRow`]): both come from the one lowering, so the row describes
/// exactly the DXIL the returned shader carries, and a caller that needs the
/// row never translates the container a second time (ADR-111).
///
/// `None` for a program that exports no clip position (a pixel, compute or
/// mesh program, or a vertex program without `exp pos0`).
pub fn translate_with_row(
    container: &[u8],
    options: Options,
) -> Result<(HostShader, Option<PositionRow>), ShaderError> {
    translate_shader(container, options)
        .map(|translated| (translated.host, translated.position_row))
}

/// [`translate_with_row`] beside the translation's own statistics
/// ([`TranslatedShader`], task C32): one lowering, so the numbers describe
/// exactly the DXIL returned and no consumer parses the payload again.
///
/// This is the entry point a pipeline's census should use: the vertex stage —
/// the one that decides clip position — gets rows for the words the guest
/// hands over even when those bytes are not a container.
pub fn translate_shader(
    container: &[u8],
    options: Options,
) -> Result<TranslatedShader, ShaderError> {
    let prep = prepare(container)?;
    emit_pruned_shader(
        &EmitInput {
            c: &prep.c,
            native: &prep.native,
            p: &prep.p,
            st: &prep.st,
            io: &prep.io,
            res: &prep.res,
        },
        options,
        None,
    )
}

/// Re-translates a mesh shader together with its paired pixel shader (or
/// `None` for depth-only draws), pruning arbitrary mesh outputs the pixel
/// shader never reads so the mesh shader fits within [`METAL_MESH_OUTPUT_BYTES`]
/// (32 KiB) while keeping both stages' signatures linked for D3D12.
pub fn translate_linked(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    options: Options,
) -> Result<(HostShader, Option<HostShader>), ShaderError> {
    let mp = prepare(mesh)?;
    let ms_in = EmitInput {
        c: &mp.c,
        native: &mp.native,
        p: &mp.p,
        st: &mp.st,
        io: &mp.io,
        res: &mp.res,
    };
    let emit_mesh = |reads: &lower::KeptOutputs| {
        let linked = emit_pruned(&ms_in, options, Some(reads))?;
        // The runtime refuses on the larger of the packed footprint and Metal's
        // aligned layout (`mesh_output_bytes`), not only the packed count: a
        // signature the packed count puts under 32 KiB can still overrun the
        // limit through per-element padding (#172, the title's refused pairs).
        if !mesh_pack::fits_mesh_output_budget(&linked.dxil)? {
            // The declared footprint is measured on the standalone lowering
            // (the same container the pipeline layer publishes beside its
            // refusal), so the reason carries the before and after numbers.
            let (declared_aligned, declared_packed) = emit_pruned(&ms_in, options, None)
                .ok()
                .and_then(|standalone| {
                    mesh_pack::mesh_pack_proof(&standalone.dxil, None)
                        .ok()
                        .flatten()
                })
                .map(|proof| (proof.declared_aligned, proof.declared_packed))
                .unwrap_or((0, 0));
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: intern_budget_refusal(mesh_pack::budget_refusal_text(
                    &linked.dxil,
                    declared_aligned,
                    declared_packed,
                )),
            });
        }
        Ok(linked)
    };
    let Some(ps_bytes) = pixel else {
        return Ok((emit_mesh(&lower::KeptOutputs::new())?, None));
    };
    let pp = prepare(ps_bytes)?;
    if pp.native.stage != HwStage::Ps {
        return Err(ShaderError::Malformed(
            "mesh output consumer is not a pixel shader",
        ));
    }
    let ps_in = EmitInput {
        c: &pp.c,
        native: &pp.native,
        p: &pp.p,
        st: &pp.st,
        io: &pp.io,
        res: &pp.res,
    };
    let full_ps = emit_pruned(&ps_in, options, None)?;
    let reads = pixel_input_reads(&full_ps.dxil)?;
    let linked_ms = emit_mesh(&reads)?;
    let linked_ps = emit_pruned(&ps_in, options, Some(&reads))?;
    Ok((linked_ms, Some(linked_ps)))
}

/// Returns `text` as the `&'static str` [`ShaderError::Unsupported`] carries,
/// without leaking an unbounded number of distinct refusals.
///
/// A refused mesh pair is rare (a handful per boot) and repeats; the table
/// keeps one copy per distinct measurement and falls back to the historical
/// generic reason once it is full.
fn intern_budget_refusal(text: String) -> &'static str {
    use std::sync::{Mutex, OnceLock};
    const GENERIC: &str = "mesh outputs required by the next stage exceed 32 KiB";
    static CACHE: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut cache = cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(found) = cache.iter().find(|entry| **entry == text) {
        return found;
    }
    if cache.len() >= 32 {
        return GENERIC;
    }
    let leaked: &'static str = Box::leak(text.into_boxed_str());
    cache.push(leaked);
    leaked
}

struct EmitInput<'a> {
    c: &'a Container<'a>,
    native: &'a NativeProgram,
    p: &'a ir::Program,
    st: &'a structure::Structured,
    io: &'a io::Io,
    res: &'a resource::Resources,
}

/// Emits a program whose earlier stages already ran, without write marks.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    emit_with(c, native, p, st, io, res, Options::default())
}

/// [`emit`] made as `options` say.
pub fn emit_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    options: Options,
) -> Result<HostShader, ShaderError> {
    emit_pruned(
        &EmitInput {
            c,
            native,
            p,
            st,
            io,
            res,
        },
        options,
        None,
    )
}

/// [`emit_with`] beside the clip position's provenance ([`PositionRow`]).
///
/// [`translate_with_row`] for a caller that already ran the earlier stages
/// (the same contract as [`emit_with`]): the payload and the row come from one
/// lowering, so the row describes exactly the DXIL returned (ADR-111). A
/// caller that holds the container uses [`translate_with_row`] instead.
pub fn emit_with_row(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    options: Options,
) -> Result<(HostShader, Option<PositionRow>), ShaderError> {
    emit_shader(c, native, p, st, io, res, options)
        .map(|translated| (translated.host, translated.position_row))
}

/// [`emit_with_row`] beside the translation's own statistics
/// ([`TranslatedShader`], task C32): one lowering for the payload, the clip
/// position's row and the numbers, so a published row describes exactly the
/// DXIL returned.
pub fn emit_shader(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    options: Options,
) -> Result<TranslatedShader, ShaderError> {
    emit_pruned_shader(
        &EmitInput {
            c,
            native,
            p,
            st,
            io,
            res,
        },
        options,
        None,
    )
}

fn emit_pruned(
    input: &EmitInput<'_>,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
) -> Result<HostShader, ShaderError> {
    emit_pruned_shader(input, options, keep).map(|translated| translated.host)
}

/// [`emit_pruned`], with the clip position's provenance ([`PositionRow`]) and
/// the translation's own statistics ([`TranslatedShader`]) beside the payload.
fn emit_pruned_shader(
    input: &EmitInput<'_>,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
) -> Result<TranslatedShader, ShaderError> {
    // A wave64 compute program needs the console's 64 lanes for any cross-lane
    // operation. On Apple's converter `WaveSize(64)` does not compile
    // (`UnsupportedWaveSize`: "Wave size is not supported. Must be 32."), so a
    // caller that has not declared the host's wave size must not get that
    // declaration by default. Halves are exact on both 32- and 64-lane hosts
    // (each console wave runs as two host waves, exchanging across them through
    // group-shared memory), so try them first. Where a program reads across the
    // halves, which only a whole 64-lane wave can do, fall back to the console's
    // wave size: that is the caller's explicit 64-lane choice, unchanged.
    if prefers_halves(input.native, options) {
        let halved = Options {
            host_wave32: true,
            ..options
        };
        match emit_pruned_shader_with(input, halved, keep) {
            Ok(translated) => return Ok(translated),
            Err(err) if is_halves_refusal(&err) => {}
            Err(err) => return Err(err),
        }
    } else if wants_two_slot(input.native, options) {
        // The caller declared a 32-lane host and opted into the two-slot
        // model ([`Options::wave64_two_slot`]). Every shape the halves
        // transport already admits keeps that lowering byte for byte, so
        // halves is tried first; a shape it refuses (a mask read in a block
        // `in_step` cannot prove) falls through to two slots, which needs no
        // barrier there. A shape the two-slot model cannot represent is
        // refused by name: the caller's host has no other exact transport, so
        // the refusal is returned rather than silently widened to 64 lanes.
        let halved = Options {
            wave64_two_slot: false,
            ..options
        };
        match emit_pruned_shader_with(input, halved, keep) {
            Ok(translated) => return Ok(translated),
            Err(err) if is_halves_refusal(&err) => {}
            Err(err) => return Err(err),
        }
        let two = Options {
            host_wave32: true,
            wave64_two_slot: true,
            ..options
        };
        return emit_pruned_shader_with(input, two, keep);
    }
    emit_pruned_shader_with(input, options, keep)
}

/// Whether a caller that already chose a 32-lane host wants the two-slot model
/// tried where halves refuses: a wave64 compute program, `host_wave32`, and
/// [`Options::wave64_two_slot`].
fn wants_two_slot(native: &NativeProgram, options: Options) -> bool {
    native.stage == HwStage::Cs
        && native.wave64
        && options.host_wave32
        && options.wave64_two_slot
}

/// Whether to try the 32-lane-halves lowering before the console's 64-lane one.
///
/// Only a wave64 compute stage can need `WaveSize(64)`, and only when the
/// caller did not already choose halves (`host_wave32`) or say the host is
/// believed to run 32-lane waves (`narrow_waves`, refused without
/// `host_wave32`).
fn prefers_halves(native: &NativeProgram, options: Options) -> bool {
    native.stage == HwStage::Cs
        && native.wave64
        && !options.host_wave32
        && !options.narrow_waves
}

/// Whether a halves lowering failed only because a value crosses the halves.
///
/// Those refusals are the `lower::halves` reasons ("... on a host of 32-lane
/// waves", "... (wave64 on a 32-lane host)"). Any other error is a real
/// translation failure and is reported as it is.
fn is_halves_refusal(error: &ShaderError) -> bool {
    match error {
        ShaderError::Unsupported { what, .. } => {
            what.contains("32-lane") || what.contains("halves")
        }
        _ => false,
    }
}

/// The translation itself, after the halves preference above.
fn emit_pruned_shader_with(
    input: &EmitInput<'_>,
    options: Options,
    keep: Option<&lower::KeptOutputs>,
) -> Result<TranslatedShader, ShaderError> {
    // ADR-025a: refuse an unsound host-width pair before any work, so no
    // path (translate, translate_linked, emit) reaches the lowering with it.
    // `lower_pruned` repeats the check for direct lowering.
    if let Some(refusal) = options.refusal() {
        return Err(refusal);
    }
    // An amplification program's payload and mesh dispatch grid have no DXIL
    // form yet. Its FSSM record shares the compute slot, so lowering it on
    // the compute path would silently drop the payload and the dispatch (a
    // miscompile). Refuse it by name instead; identification is complete and
    // the rest of an AS+MS+PS set translates.
    if input.native.stage == HwStage::As {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "an amplification (object) program",
        });
    }
    let EmitInput {
        c,
        native,
        p,
        st,
        io,
        res,
    } = *input;
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say. The console's own flat flag
    // outranks that default.
    assign_interpolation(pixel, &native.io, &mut inputs, &mut outputs);
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (Grand Theft Auto VI's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = |st, res| lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs: inputs.clone(),
        outputs: outputs.clone(),
        prims: prims.clone(),
        mesh_stride,
        view_marks: options.view_marks,
        atomic_locks: options.atomic_locks,
        atomic_lock_rounds: options.atomic_lock_rounds,
        atomic_umax: options.atomic_umax,
        bias_as_gradients: options.bias_as_gradients,
        host_wave32: options.host_wave32,
        two_slot: options.wave64_two_slot,
        narrow_waves: options.narrow_waves,
        bvh_no_hit: options.bvh_no_hit,
    };
    let mut emitted = None;
    let mut table_reads = resource::table_reads(res, &native.layout);
    let l = match lower::lower_pruned(&parts(st, res), keep) {
        // Discarded lanes kept on as helpers can read what no surviving
        // lane does (a register only killed lanes skipped writing); such a
        // program kills them as the console does (`structure::killing`).
        Err(_) if !st.discards.is_empty() => {
            let st = structure::killing(p)?;
            let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
            // The numbers describe the resources the lowering that succeeded
            // used, not the first attempt's.
            emitted = Some(stats::emitted_translation_stats(native, p, io, &res));
            table_reads = resource::table_reads(&res, &native.layout);
            lower::lower_pruned(&parts(&st, &res), keep)?
        }
        l => l?,
    };
    // `Err` only for words the decoder states no instruction for; the lowering
    // above decoded them, so this is the fail-closed branch, never a zero row.
    let stats = emitted.unwrap_or_else(|| stats::emitted_translation_stats(native, p, io, res));
    let row = l.position_row();
    Ok(TranslatedShader {
        host: HostShader {
            stage: native.stage,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: l
                .samplers
                .iter()
                .enumerate()
                .map(|(n, &w)| {
                    let mut s = StaticSampler::from_words(w);
                    if l.cmp_samplers >> n & 1 != 0 {
                        s.filter |= 0x80;
                    }
                    s
                })
                .collect(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            view_marks: l.view_marks,
        },
        position_row: row,
        source: StatsSource::Emit,
        stats,
        table_reads,
    })
}

/// The clip position's per-channel provenance in a translated vertex
/// container: for each of its four channels, whether the program supplies it,
/// whether D3D's input assembler fills it, or whether nothing does
/// ([`lower::PositionSource`]).
///
/// `None` for a container that is not a vertex program, or one whose program
/// exports no clip position. It re-runs the translation, so a caller publishes
/// it from a container it already keeps rather than on a draw path; a caller
/// that wants the row beside the payload uses [`translate_with_row`] instead.
pub fn position_sources(
    container: &[u8],
) -> Result<Option<[lower::PositionSource; 4]>, ShaderError> {
    let prep = prepare(container)?;
    if prep.native.stage != HwStage::Vs {
        return Ok(None);
    }
    let translated = emit_pruned_shader(
        &EmitInput {
            c: &prep.c,
            native: &prep.native,
            p: &prep.p,
            st: &prep.st,
            io: &prep.io,
            res: &prep.res,
        },
        Options::default(),
        None,
    )?;
    Ok(translated.position_row.map(|row| row.sources))
}

/// Declares each emitted signature element's interpolation mode.
///
/// The type-based default is DXC's. A console pixel input's own `flat` flag
/// ([`crate::native::PsInput::flat`], the stage data's `v_interp_mov_f32`) is authoritative
/// and outranks it: a title also carries integer bit patterns through a float
/// row (a glyph or record index), and interpolating those bits changes the
/// value every fragment. The trailing fragments then read a different record
/// while the console keeps one value for the whole primitive.
///
/// With a conservative depth output (`SV_DepthLessEqual`, `GreaterEqual`)
/// DXIL wants the position centroid (or per sample), as DXC declares it then.
fn assign_interpolation(
    pixel: bool,
    io: &StageIo,
    inputs: &mut [container::SigElement],
    outputs: &mut [container::SigElement],
) {
    {
        let interpolated: &mut [container::SigElement] = if pixel {
            &mut *inputs
        } else {
            &mut *outputs
        };
        for e in interpolated.iter_mut() {
            e.interp = match (e.kind, e.comp) {
                (3, _) => 4,
                // Direct console reads below select the exact sample/centroid
                // mode. DXIL defaults index 0 to perspective and index 1 to affine.
                (28, 9) if e.index == 1 => 4,
                (28, 9) => 2,
                // Constant, as DXC declares it (the AMD compiler crashed on a
                // front face without a mode).
                (13, _) => 1,
                (0 | 6 | 7, 9) => 2,
                (0, _) => 1,
                _ => 0,
            };
        }
    }
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // A console pixel input's flat flag outranks the type-based default: the
    // default marks a float row linear even when the row carries an integer
    // payload that must reach every fragment unchanged.
    if pixel
        && let StageIo::Ps {
            inputs: console, ..
        } = io
    {
        for e in inputs.iter_mut() {
            let Some(row) = e.row else { continue };
            if console
                .iter()
                .any(|input| u32::from(input.row) == row && input.flat)
            {
                e.interp = 1;
            }
        }
    }
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // D3D_NAME_BARYCENTRICS -> DXIL semantic kind
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }
    use super::container::SigElement;
    use super::shader::Shader;
    use super::*;

    /// A translated mesh shader's output bytes, as the runtime counts them.
    fn mesh_bytes(dxil: &[u8]) -> Option<u32> {
        mesh_outputs(dxil).map(|o| o.bytes())
    }
    use crate::native::{AmplificationIo, ComputeIo, StageIo};

    /// An amplification program with a dispatch grid and payload memory; its
    /// code is just `s_endpgm`.
    fn amplification_native() -> NativeProgram {
        NativeProgram {
            stage: HwStage::As,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::As(AmplificationIo {
                compute: ComputeIo {
                    rsrc2: 0,
                    threads: [8, 1, 1],
                },
                payload_bytes: 256,
            }),
            code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        }
    }

    #[test]
    fn an_amplification_program_fails_closed() {
        let native = amplification_native();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let bytes = crate::dxbc::build(&[]);
        let c = Container::parse(&bytes).unwrap();
        let err = emit(&c, &native, &p, &st, &io, &res).unwrap_err();
        // Named as amplification, never lowered on the compute path its FSSM
        // record slot shares.
        assert_eq!(
            err,
            ShaderError::Unsupported {
                offset: 0,
                what: "an amplification (object) program",
            }
        );
    }

    #[test]
    fn narrow_waves_without_host_wave32_is_refused_for_every_stage() {
        // One compute-shaped program supplies the IR; the options refusal
        // runs before any stage-specific work.
        let base = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        };
        let p = ir::build(&base.patched_code(), base.wave64, base.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &base.layout, base.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &base).unwrap();
        let bytes = crate::dxbc::build(&[]);
        let c = Container::parse(&bytes).unwrap();
        for stage in [
            HwStage::Ls,
            HwStage::Hs,
            HwStage::Es,
            HwStage::Gs,
            HwStage::Vs,
            HwStage::Ps,
            HwStage::Cs,
            HwStage::Ms,
            HwStage::As,
        ] {
            let mut native = base.clone();
            native.stage = stage;
            let err = emit_with(
                &c,
                &native,
                &p,
                &st,
                &io,
                &res,
                Options {
                    narrow_waves: true,
                    ..Options::default()
                },
            )
            .unwrap_err();
            assert_eq!(
                err,
                ShaderError::Options(NARROW_WAVES_WITHOUT_HOST_WAVE32),
                "{stage:?}"
            );
        }
    }

    #[test]
    fn indexed_move_initializes_an_input_before_its_first_use() {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Case {
            Complete,
            NonzeroBase,
            WrongStart,
            SkippedSlot,
            Decrement,
            Wrap,
            UnknownStart,
            ShortLoop,
            ClobberedScc,
            EarlyExit,
            DivergentExit,
            MaskedWrite,
            SourceIsOld,
            ReadBeforeWrite,
            ReadOnBackedge,
        }
        use Case::*;

        // A two-block do-while loop writes v[M0] from v2, then exports v1.
        // On the first two passes M0 selects v0 and v1 respectively. Both
        // registers initially contain raw perspective pull-model values, which
        // have no direct translation (the direct modes now do), so a loop
        // wrongly accepted shows as a successful lowering and a loop whose
        // output still reads the input stays unsupported.
        let words = |case| {
            let init = match case {
                WrongStart => 0xbe80_0382,   // s_mov_b32 s0, 2
                Wrap => 0xbe80_03c1,         // s_mov_b32 s0, -1
                UnknownStart => 0x8000_8080, // s_add_u32 s0, 0, 0
                _ => 0xbe80_0380,            // s_mov_b32 s0, 0
            };
            let mut w = vec![init, 0x7e04_0281, 0xbf82_0000]; // v_mov_b32 v2, 1; s_branch header
            let latch = w.len();
            if case == EarlyExit {
                w.extend([0xbf06_8000, 0xbf85_0000]); // s_cmp_eq_u32 s0, 0; s_cbranch_scc1 exit
            }
            w.push(0xbe80_0302); // s_mov_b32 s0, s2
            let header = w.len();
            w[2] |= (header - 3) as u32;
            w.push(0xbefc_0300); // s_mov_b32 m0, s0
            w.push(match case {
                SkippedSlot => 0x8102_8200, // s_add_i32 s2, s0, 2
                Decrement => 0x8102_c100,   // s_add_i32 s2, s0, -1
                _ => 0x8102_8100,           // s_add_i32 s2, s0, 1
            });
            if case == ReadBeforeWrite {
                w.push(0x7e06_0301);
            } // v_mov_b32 v3, v1
            if case == MaskedWrite {
                w.extend([0x7d84_0480, 0xbe84_3c6a]); // v_cmp_eq_u32 vcc, 0, v2; s_and_saveexec_b32 s4, vcc_lo
            }
            w.push(match case {
                SourceIsOld => 0x7e00_8501, // v_movreld_b32 v0, v1
                NonzeroBase => 0x7e02_8502, // v_movreld_b32 v1, v2
                _ => 0x7e00_8502,           // v_movreld_b32 v0, v2
            });
            if case == MaskedWrite {
                w.push(0x887e_047e);
            } // s_or_b32 exec_lo, exec_lo, s4
            if case == ReadOnBackedge {
                w.push(0x7e06_0301);
            } // v_mov_b32 v3, v1
            let branch = if case == DivergentExit {
                w.push(0x7d84_0480); // v_cmp_eq_u32 vcc, 0, v2
                0xbf87_0000 // s_cbranch_vccnz latch
            } else {
                w.push(if matches!(case, ShortLoop | NonzeroBase) {
                    0xbf06_8102
                } else {
                    0xbf06_8402
                }); // s_cmp_eq_u32 s2, 1/4
                if case == ClobberedScc {
                    w.push(0xbf06_8000); // s_cmp_eq_u32 s0, 0 exits on the first pass
                }
                0xbf84_0000 // s_cbranch_scc0 latch
            };
            let rel = latch as i32 - (w.len() as i32 + 1);
            w.push(branch | u32::from(rel as u16));
            let exit = w.len();
            if case == EarlyExit {
                w[latch + 1] |= (exit - latch - 2) as u32;
            }
            let output = if matches!(case, ReadBeforeWrite | ReadOnBackedge) {
                3
            } else {
                1
            };
            w.extend([0xf800_1801, output, 0xbf81_0000]); // exp mrt0.x done vm; s_endpgm
            w
        };
        let target = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let sig = super::container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &sig)]);
        let c = Container::parse(&bytes).unwrap();
        for case in [
            Complete,
            NonzeroBase,
            WrongStart,
            SkippedSlot,
            Decrement,
            Wrap,
            UnknownStart,
            ShortLoop,
            ClobberedScc,
            EarlyExit,
            DivergentExit,
            MaskedWrite,
            SourceIsOld,
            ReadBeforeWrite,
            ReadOnBackedge,
        ] {
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: StageIo::Ps {
                    inputs: vec![],
                    input_addr: 1 << 3,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words(case).iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let shader = emit(&c, &native, &p, &st, &io, &res);
            if matches!(case, Complete | NonzeroBase) {
                let shader = shader.unwrap();
                assert!(
                    Container::parse(&shader.dxil)
                        .unwrap()
                        .part(FourCC::DXIL)
                        .is_some()
                );
                #[cfg(windows)]
                if let Ok(mut validator) =
                    validator::Validator::load(validator::Validator::default_path().as_deref())
                {
                    let mut dxil = shader.dxil;
                    validator.validate(&mut dxil).unwrap();
                    eprintln!("synthetic {case:?} SDK valid bytes={}", dxil.len());
                }
            } else {
                eprintln!("synthetic {case:?} {:?}", shader.as_ref().err());
                assert!(
                    matches!(
                        shader,
                        Err(ShaderError::Unsupported {
                            what: "barycentrics read directly",
                            ..
                        })
                    ),
                    "{case:?}"
                );
            }
        }
    }

    #[test]
    fn direct_barycentrics_emit_supported_dxil_inputs() {
        // One GFX10 I or J VGPR moved to MRT0.x. `input_addr` has exactly
        // one enabled barycentric pair, so v0/v1 are its I/J values.
        let isg1 = rows(&[], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let cases = [
            (0, 0), // perspective sample
            (1, 0), // perspective center
            (2, 0), // perspective centroid
            (4, 1), // affine sample
            (5, 1), // affine center
            (6, 1), // affine centroid
        ];
        for (bit, semantic_index) in cases {
            for (reg, col) in [(0, 1), (1, 2)] {
                let words = [
                    0x7E06_0300 | reg, // v_mov_b32 v3, v0/v1
                    0xF800_1801,
                    3, // exp mrt0.x done vm
                    0xBF81_0000,
                ];
                let out = emit_pixel(&words, vec![], 1 << bit, &isg1, &osg1).unwrap();
                let host = Container::parse(&out.dxil).unwrap();
                let signature = host.part(FourCC::ISG1).unwrap().data;
                let read_u32 = |at| u32::from_le_bytes(signature[at..at + 4].try_into().unwrap());
                assert_eq!(read_u32(0), 1, "bit {bit}, VGPR {reg}");
                assert_eq!(read_u32(8 + 8), semantic_index, "semantic index");
                assert_eq!(read_u32(8 + 12), 23, "D3D_NAME_BARYCENTRICS");
                assert_eq!(read_u32(8 + 16), 3, "float32 component type");
                assert_eq!(read_u32(8 + 20), u32::MAX, "unallocated signature row");
                assert_eq!(signature[8 + 24], 0b111, "three barycentric weights");
                assert_eq!(signature[8 + 25], 1 << col, "I/J component selection");
                let name_at = read_u32(8 + 4) as usize;
                assert_eq!(
                    signature[name_at..]
                        .split(|&byte| byte == 0)
                        .next()
                        .unwrap(),
                    b"SV_Barycentrics"
                );
                let features =
                    u64::from_le_bytes(host.part(FourCC::SFI0).unwrap().data.try_into().unwrap());
                assert_ne!(features & (1 << 17), 0, "Barycentrics feature bit");
                assert_eq!(features & (1 << 22), 0, "do not claim typed 64-bit atomics");
                let psv = host.part(FourCC::PSV0).unwrap().data;
                let sample_mode = bit == 0 || bit == 4;
                assert_eq!(psv[5], u8::from(sample_mode), "sample frequency");
            }
        }
    }

    #[test]
    fn barycentric_system_value_round_trips_without_a_register_row() {
        let input = SigElement {
            name: "SV_Barycentrics".into(),
            index: 1,
            kind: 28,
            comp: 9,
            interp: 4,
            row: None,
            col: 0,
            cols: 3,
            usage: 0b110,
            half: false,
        };
        let bytes = container::signature(&[input], true);
        let parsed = super::signature(&bytes).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "SV_Barycentrics");
        assert_eq!(parsed[0].index, 1);
        assert_eq!(parsed[0].kind, 28);
        assert_eq!(parsed[0].comp, 9);
        assert_eq!(parsed[0].row, None);
        assert_eq!(parsed[0].cols, 3);
        assert_eq!(parsed[0].usage, 0);
    }

    #[test]
    fn direct_barycentric_reads_keep_unrepresentable_modes_unsupported() {
        let isg1 = rows(&[], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0x7E06_0300u32, // v_mov_b32 v3, v0
            0xF800_1801,
            3, // exp mrt0.x done vm
            0xBF81_0000,
        ];
        let pull_model = emit_pixel(&words, vec![], 1 << 3, &isg1, &osg1).unwrap_err();
        assert!(
            pull_model
                .to_string()
                .contains("barycentrics read directly")
        );

        // Two perspective locations cannot share DXIL's single semantic 0.
        let two_locations = [
            0x7E08_0300u32, // v_mov_b32 v4, v0 (sample I)
            0x7E0A_0302,    // v_mov_b32 v5, v2 (center I)
            0xF800_1801,
            5, // exp mrt0.x done vm
            0xBF81_0000,
        ];
        let conflict =
            emit_pixel(&two_locations, vec![], (1 << 0) | (1 << 1), &isg1, &osg1).unwrap_err();
        assert!(conflict.to_string().contains("barycentrics read directly"));
    }

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    #[test]
    fn immediate_sampler_slots_distinguish_comparison_uses() {
        let words = [
            0xBE81_0380u32, // s_mov_b32 s1, 0
            0xF40C_0000,
            0xFA00_0000, // s_load_dwordx8 s[0:7], s[0:1], null
            0xBE88_0380, // s_mov_b32 s8, 0
            0xBE89_0380, // s_mov_b32 s9, 0
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xBE8B_0380, // s_mov_b32 s11, 0
            0x7E00_02F0, // v_mov_b32 v0, 0.5 (comparison reference)
            0x7E02_02F0, // v_mov_b32 v1, 0.5 (u)
            0x7E04_02F0, // v_mov_b32 v2, 0.5 (v)
            0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
            0xF080_0108,
            0x0040_0301, // image_sample v3, v[1:2], s[0:7], s[8:11]
            0xF0A0_0108,
            0x0040_0400, // image_sample_c v4, v[0:2], s[0:7], s[8:11]
            0xF0BC_0108,
            0x0040_0500, // image_sample_c_lz v5, v[0:2], s[0:7], s[8:11]
            0xF080_0108,
            0x0040_0601, // image_sample v6, v[1:2], s[0:7], s[8:11]
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xF800_180F,
            0x0605_0403, // exp mrt0, v3, v4, v5, v6 done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 7,
            layout: vec![crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![crate::native::UsedResource {
                kind: crate::native::ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let output = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let osg1 = container::signature(&[output], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();

        let sampler = StaticSampler::from_words([0; 4]);
        let comparison = StaticSampler {
            filter: sampler.filter | 0x80,
            ..sampler
        };
        assert_eq!(out.samplers, [[0; 4]; 2]);
        assert_eq!(out.static_samplers, [sampler, comparison]);
        #[cfg(windows)]
        if let Some(path) = super::validator::Validator::default_path() {
            let mut v = super::validator::Validator::load(Some(&path)).unwrap();
            v.validate(&mut out.dxil.clone()).unwrap();
        }
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask is
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let host = match super::host::Host::new(false) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 device ({e}); skipped");
                return;
            }
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_srv_bytes: Vec::new(),
                memory: false,
                memory_writes: false,
                view_addresses: false,
                heap: false,
                heap_writes: false,
                view_marks: false,
            })
        };
        let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        // D3DMetal under Wine does not check the hash, so it accepts both.
        // SAFETY: ntdll is always loaded; both names end with a NUL.
        let wine = unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            GetProcAddress(
                GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
                c"wine_get_version".as_ptr().cast(),
            )
        }
        .is_some();
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        let digests: &[&[u8]] = if wine { &[] } else { &[&[0u8; 16], &wrong] };
        for &digest in digests {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    /// Triangle (0, 1, 2), each corner's 9-bit index in its 10-bit field.
    const TRIANGLE: u32 = 1 << 10 | 2 << 20;
    /// The edge flags of the three corners (bits 9, 19 and 29).
    const EDGE_FLAGS: u32 = 1 << 9 | 1 << 19 | 1 << 29;
    /// The culling bit.
    const CULL: u32 = 1 << 31;

    /// A one-wave (32-lane) triangle mesh program whose lanes all export
    /// primitive `prim` and, as vertex `lane`, the position
    /// (lane & 1 ? 3 : -1, lane & 2 ? 3 : -1, 0.5, 1): triangle (0, 1, 2)
    /// covers the whole target.
    fn triangle_mesh(prim: u32) -> Result<HostShader, ShaderError> {
        let words = [
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, prim
            prim,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let position = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        };
        let osg1 = container::signature(&[position], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// [`triangle_mesh`] exporting one 16-bit `TEXCOORD` of four channels,
    /// one per dword's low half: the corner's x and y bits (0 or 1, 0 or 2)
    /// converted to f16 there, then f16 0.5 and 4.0.
    fn half_output_mesh() -> Result<HostShader, ShaderError> {
        let words = [
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E14_1502, // v_cvt_f16_f32 v10, v2
            0x7E16_1503, // v_cvt_f16_f32 v11, v3
            0x7E18_02FF, // v_mov_b32 v12, f16 0.5
            0x3800,
            0x7E1A_02FF, // v_mov_b32 v13, f16 4.0
            0x4400,
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
            0xF800_020F, // exp param0 v10, v11, v12, v13
            0x0D0C_0B0A,
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![crate::native::VsOutput {
                    usage: crate::native::Usage::Generic,
                    row: 1,
                    param: 0,
                    fp16: true,
                    pack2: false,
                }],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let element = |name: &str, kind: u8, row: u32, half: bool| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0xF,
            half,
        };
        let osg = [
            element("SV_Position", 3, 0, false),
            element("TEXCOORD", 0, 1, true),
        ];
        let osg1 = container::signature(&osg, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// A mesh program's 16-bit output reaches the pixel shader, converted,
    /// on the host GPU and on WARP (where they have mesh shaders), with its
    /// channels converted before any of their stores.
    #[test]
    #[cfg(windows)]
    fn half_mesh_outputs_reach_the_pixel_shader() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // The pixel shader: TEXCOORD0 as the color.
        let mut s = Shader::new(true);
        s.inputs.push(SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(1),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        });
        let b = s.entry;
        for c in 0..4u8 {
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), s.m.undef(s.t.i32)];
            let v = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), v];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        let ps = s.finish();
        let ms = half_output_mesh().unwrap();
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                eprintln!("no mesh shaders on the {label} device; skipped");
                continue;
            }
            let root = host
                .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])
                .unwrap();
            let pso = host
                .mesh_pipeline_with(&root, &ms.dxil, &ps)
                .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: vec![(0, Root::Constants(vec![0]))],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
            // x and y interpolate between the corners; z and w are constant.
            let right = |t: &[f32; 4]| {
                (0.0..=1.0).contains(&t[0]) && (0.0..=2.0).contains(&t[1]) && t[2..] == [0.5, 4.0]
            };
            let wrong = texels.iter().filter(|t| !right(t)).count();
            assert_eq!(
                wrong, 0,
                "{label}: {wrong} of 256 texels wrong, first {:?}",
                texels[0]
            );
            ran += 1;
        }
        eprintln!("16-bit mesh outputs drew on {ran} device(s)");
    }

    /// A primitive export's corners are 9-bit indices: the edge flag above
    /// each (bits 9, 19, 29) is no part of it. Masking ten bits made a
    /// flagged corner index 512 or more, past any mesh program's vertices
    /// (the draw test below shows the triangle). Flagged, unflagged and
    /// culled exports translate, and dxil.dll, where there is one, takes
    /// each module.
    #[test]
    fn primitive_export_indices_drop_the_edge_flags() {
        #[cfg(windows)]
        let mut validator = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        )
        .ok();
        for prim in [
            TRIANGLE,
            TRIANGLE | EDGE_FLAGS,
            TRIANGLE | EDGE_FLAGS | CULL,
        ] {
            let ms = triangle_mesh(prim).unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            #[cfg(windows)]
            if let Some(v) = validator.as_mut() {
                v.validate(&mut ms.dxil.clone())
                    .unwrap_or_else(|e| panic!("{prim:#x}: {e}"));
            }
        }
    }

    /// A triangle mesh program on the host GPU and on WARP (where they have
    /// mesh shaders): triangle (0, 1, 2) covers the target with its corners'
    /// edge flags set as without them; with the culling bit, nothing is lit.
    #[test]
    #[cfg(windows)]
    fn edge_flagged_triangles_draw_as_unflagged_ones() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ps = constant_color();
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
                eprintln!("no mesh shaders on the {label} device; skipped");
                continue;
            }
            for (prim, culled) in [
                (TRIANGLE, false),
                (TRIANGLE | EDGE_FLAGS, false),
                (TRIANGLE | EDGE_FLAGS | CULL, true),
            ] {
                let ms = triangle_mesh(prim).unwrap();
                let root = host
                    .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])
                    .unwrap();
                let pso = host
                    .mesh_pipeline_with(&root, &ms.dxil, &ps)
                    .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![(0, Root::Constants(vec![0]))],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
                let lit = texels.iter().filter(|t| t[3] != 0.0).count();
                if culled {
                    assert_eq!(lit, 0, "{label}, {prim:#x}: a culled triangle lit texels");
                    continue;
                }
                assert!(
                    texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]),
                    "{label}, {prim:#x}: {lit} of 256 texels lit"
                );
            }
            eprintln!("{label}: edge-flagged triangles drew");
            ran += 1;
        }
        if ran == 0 {
            eprintln!("no device with mesh shaders; skipped");
        }
    }

    /// The triangle mesh program of [`triangle_mesh`] declaring `vertices`
    /// and `primitives`, with `vertex_rows` rows per vertex (the position,
    /// then full `TEXCOORD` rows) and `primitive_rows` full rows per
    /// primitive.
    fn sized_mesh(
        vertices: u32,
        primitives: u32,
        vertex_rows: u32,
        primitive_rows: u32,
    ) -> Result<HostShader, ShaderError> {
        let rows = vec![&[4u8][..]; vertex_rows.saturating_sub(1) as usize];
        shaped_mesh(vertices, primitives, &rows, primitive_rows)
    }

    /// [`sized_mesh`] with the vertex rows after the position given: each
    /// the widths of its `TEXCOORD` elements, side by side.
    fn shaped_mesh(
        vertices: u32,
        primitives: u32,
        vertex_rows: &[&[u8]],
        primitive_rows: u32,
    ) -> Result<HostShader, ShaderError> {
        let (bytes, native) = shaped_mesh_parts(vertices, primitives, vertex_rows, primitive_rows)?;
        let c = Container::parse(&bytes)?;
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// [`shaped_mesh`] before emission: its container bytes and native
    /// program, for tests that emit it with the linked path's pruning.
    fn shaped_mesh_parts(
        vertices: u32,
        primitives: u32,
        vertex_rows: &[&[u8]],
        primitive_rows: u32,
    ) -> Result<(Vec<u8>, NativeProgram), ShaderError> {
        shaped_mesh_parts_with(vertices, primitives, vertex_rows, primitive_rows, None)
    }

    /// [`shaped_mesh_parts`] with the vertex row `distinct` (0 is the
    /// position) exporting four distinct constants instead of the quad's
    /// coordinates: 0.25, then 0.5, 0.75 and 1.0. A paired pixel shader can
    /// tell which channel of a reordered row it read.
    fn shaped_mesh_parts_with(
        vertices: u32,
        primitives: u32,
        vertex_rows: &[&[u8]],
        primitive_rows: u32,
        distinct: Option<u32>,
    ) -> Result<(Vec<u8>, NativeProgram), ShaderError> {
        let mut words: Vec<u32> = vec![
            0xD765_0001, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
        ];
        if distinct.is_some() {
            words.extend([
                0x7E10_02FF, // v_mov_b32 v8, 0.25
                0.25f32.to_bits(),
                0x7E14_02FF, // v_mov_b32 v10, 0.5
                0.5f32.to_bits(),
                0x7E16_02FF, // v_mov_b32 v11, 0.75
                0.75f32.to_bits(),
                0x7E18_02FF, // v_mov_b32 v12, 1.0
                1.0f32.to_bits(),
            ]);
        }
        let element = |name: &str, kind: u8, index: u32, row: u32, col: u8, cols: u8| SigElement {
            name: name.into(),
            index,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        };
        let mut osg = vec![element("SV_Position", 3, 0, 0, 0, 4)];
        let mut psg = Vec::new();
        let mut outputs = Vec::new();
        let mut param = 0u32;
        let mut export = |words: &mut Vec<u32>, row: u32, mask: u32, src: u32, primitive: bool| {
            // exp param<n> v4, v5, v6, v7 (the channels of `mask`)
            words.extend([0xF800_0000 | mask | (32 + param) << 4, src]);
            outputs.push(crate::native::VsOutput {
                usage: crate::native::Usage::Generic,
                row: row as u8,
                param: param as u8 | if primitive { 0x80 } else { 0 },
                fp16: false,
                pack2: false,
            });
            param += 1;
        };
        let mut index = 0;
        for (row, widths) in (1..).zip(vertex_rows) {
            let mut col = 0;
            for &cols in *widths {
                osg.push(element("TEXCOORD", 0, index, row, col, cols));
                (index, col) = (index + 1, col + cols);
            }
            let src = if distinct == Some(row) {
                0x0C0B_0A08 // v8, v10, v11, v12
            } else {
                0x0706_0504 // v4, v5, v6, v7
            };
            export(&mut words, row, (1 << col) - 1, src, false);
        }
        for n in 0..primitive_rows {
            export(&mut words, n, 0xF, 0x0706_0504, true);
            psg.push(element("PRIMDATA", 0, n, n, 0, 4));
        }
        words.extend([
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ]);
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: if distinct.is_some() { 13 } else { 10 },
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs,
                clip_cntl: 0,
                threads: 32,
                max_vertices: vertices,
                max_primitives: primitives,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let osg1 = container::signature(&osg, false);
        let psg1 = container::signature(&psg, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1), (FourCC::PSG1, &psg1)]);
        Ok((bytes, native))
    }

    /// Rows of 4 + 4 + 4 + 4 + 4, 3 and 1, 2, 3 and 1, then 3 seven times
    /// and a last 4: 17 rows of 59 components (the position's with them),
    /// a shape Metal draws at 128 vertices though its rows are 34816 bytes.
    const HALF_FILLED: [&[u8]; 16] = [
        &[4],
        &[4],
        &[4],
        &[4],
        &[4],
        &[3, 1],
        &[2],
        &[3, 1],
        &[3],
        &[3],
        &[3],
        &[3],
        &[3],
        &[3],
        &[3],
        &[4],
    ];

    /// A translated mesh shader's declared outputs come back from its
    /// `PSV0` and signatures, and their size is Metal's count: 4 bytes per
    /// component of each declared vertex and primitive. 17 full rows of
    /// 128 vertices are 34816 bytes; 17 rows of 59 components are under
    /// the limit. A shader over the limit has its counts capped at its 32
    /// lanes, which export one vertex and one primitive each (the last two
    /// columns). Other stages have none.
    #[test]
    fn mesh_outputs_are_counted_as_metal_counts_them() {
        for (v, p, vr, pr, ev, ep) in [
            (32, 32, 1, 0, 32, 32),
            (128, 128, 16, 0, 128, 128),
            (128, 128, 17, 0, 32, 32),
            (128, 64, 16, 1, 32, 32),
            (64, 128, 24, 4, 64, 128),
        ] {
            let ms = sized_mesh(v, p, vr, pr).unwrap_or_else(|e| panic!("{v} {p} {vr} {pr}: {e}"));
            let o = mesh_outputs(&ms.dxil).expect("a mesh shader's outputs");
            assert_eq!(
                o,
                MeshOutputs {
                    vertices: ev,
                    primitives: ep,
                    vertex_components: 4 * vr,
                    primitive_components: 4 * pr,
                }
            );
            assert_eq!(o.bytes(), 4 * (4 * vr * ev + 4 * pr * ep), "{o:?}");
            if (ev, ep) == (v, p) {
                assert!(o.bytes() <= METAL_MESH_OUTPUT_BYTES, "{o:?}");
            }
        }
        let ms = shaped_mesh(128, 128, &HALF_FILLED, 0).unwrap();
        let o = mesh_outputs(&ms.dxil).unwrap();
        assert_eq!((o.vertex_components, o.bytes()), (59, 30208), "{o:?}");
        assert_eq!(mesh_outputs(&[]), None);
        #[cfg(windows)]
        assert_eq!(mesh_outputs(&constant_color()), None);
    }

    /// Metal counts a mesh shader's outputs in its aligned layout, not the
    /// packed component count: 4 bytes per component, but every signature
    /// element rounded up to its own size. 29 full rows, then a row emitted
    /// as 1+3 components, then two 2-component rows make 128 components and
    /// exactly 32 KiB packed. The 1-then-3 order pads to 33,280 B (over the
    /// limit); the 3-then-1 order fits at 32,768 B. Linked pruning keeps the
    /// same elements and masks, only their order within one register row
    /// changes. Structure only: D3DMetal refuses 128 unique scalars before
    /// the byte budget applies, so the hardware draw uses the 116-scalar
    /// fixture below.
    #[test]
    fn linked_mesh_row_packing_fits_metal_aligned_budget() {
        let mut rows: Vec<&[u8]> = vec![&[4]; 29];
        rows.push(&[1, 3]);
        rows.extend([&[2][..]; 2]);
        let (bytes, native) = shaped_mesh_parts(64, 32, &rows, 0).unwrap();
        let c = Container::parse(&bytes).unwrap();
        let before = super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let mut keep = lower::KeptOutputs::new();
        for e in before.iter().filter(|e| e.kind == 0) {
            keep.insert((e.name.to_ascii_uppercase(), e.index), 0xF);
        }
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let ms = emit_pruned(
            &EmitInput {
                c: &c,
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
            },
            Options::default(),
            Some(&keep),
        )
        .unwrap();
        let after = super::signature(
            Container::parse(&ms.dxil)
                .unwrap()
                .part(FourCC::OSG1)
                .unwrap()
                .data,
        )
        .unwrap();
        let components =
            |els: &[SigElement]| -> u32 { els.iter().map(|e| u32::from(e.cols)).sum() };
        assert_eq!(components(&before), 128);
        assert_eq!(components(&after), components(&before));
        let aligned = |els: &[SigElement]| -> u32 {
            let distances: u32 = els
                .iter()
                .filter(|e| matches!(e.kind, 6 | 7))
                .map(|e| 4 * u32::from(e.cols))
                .sum();
            let mut end = distances + 16;
            for e in els.iter().filter(|e| e.kind != 3) {
                let size = 4 * u32::from(e.cols);
                end = end.next_multiple_of(size) + size;
            }
            end * 64
        };
        assert!(aligned(&before) > METAL_MESH_OUTPUT_BYTES);
        assert_eq!(aligned(&before), 33_280);
        assert_eq!(aligned(&after), 32_768);
        assert_eq!(mesh_bytes(&ms.dxil), Some(32_768));
        let fields = |els: &[SigElement]| {
            let mut v: Vec<(String, u32, u8, Option<u32>, u8, u8)> = els
                .iter()
                .map(|e| (e.name.clone(), e.index, e.kind, e.row, e.col, e.cols))
                .collect();
            v.sort();
            v
        };
        assert_eq!(fields(&before), fields(&after));
    }

    /// Regression for the 19 title pairs refused after linking (#172): the
    /// packed count fits but Metal's aligned layout does not, so the linked
    /// path must refuse on the aligned end, not the packed one. 17 rows of 3
    /// components plus the position declare 55 components at 144 vertices:
    /// 31,680 B packed (under 32 KiB), but every 12-byte element after the
    /// 16-byte position lands on a 12-byte boundary and the first pads 8 bytes,
    /// 228 B per vertex and 32,832 B total. No within-row or whole-row order
    /// can remove that pad (all rows are the same width), so it stays refused.
    #[test]
    fn linked_mesh_budget_uses_metal_aligned_layout() {
        let rows: Vec<&[u8]> = vec![&[3u8][..]; 17];
        let (bytes, native) = shaped_mesh_parts(144, 32, &rows, 0).unwrap();
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let ms = emit(
            &c,
            &native,
            &p,
            &st,
            &io,
            &res,
        )
        .unwrap();
        let packed = mesh_pack::packed_mesh_bytes(&ms.dxil).unwrap();
        let aligned = mesh_pack::aligned_mesh_bytes(&ms.dxil).unwrap().unwrap();
        assert_eq!(packed, 55 * 4 * 144);
        assert!(packed <= METAL_MESH_OUTPUT_BYTES);
        assert_eq!(aligned, 228 * 144);
        assert!(aligned > METAL_MESH_OUTPUT_BYTES);
        assert_eq!(
            mesh_pack::mesh_output_bytes(&ms.dxil).unwrap(),
            Some(aligned)
        );
        // The linked path checks the larger count, so this pair is refused
        // with the existing explicit error instead of emitting a signature the
        // host drops.
        assert!(!mesh_pack::fits_mesh_output_budget(&ms.dxil).unwrap());
    }

    /// Whole-register row order: a mesh whose 128 vertices declare 64
    /// components (the position, 14 full rows and three partial rows,
    /// 1 + 2 + 1) is exactly 32 KiB packed but 33,280 B in Metal's aligned
    /// layout, whose 4 + 8 + 4 tail pads to 260 B per vertex. Moving the
    /// 2-component row before the two scalars is a cross-row reorder (no
    /// element changes row grouping, semantics, channels or interpolation)
    /// and lands on 32,768 B exactly. The rows are only numbers the host
    /// lays out by, so a paired pixel shader reading the moved 2-component
    /// row's distinct values (0.25, 0.5) keeps its linkage; the hardware
    /// draw is ready for a host run. 64 unique components stays under
    /// D3DMetal's 124-scalar refusal.
    #[test]
    fn linked_whole_row_order_fits_metal_aligned_budget_and_links() {
        let vertices = 128;
        let cols = [4u8; 14];
        let vertex_rows: Vec<&[u8]> = cols
            .iter()
            .map(|c| std::slice::from_ref(c))
            .chain([&[1u8][..], &[2][..], &[1][..]])
            .collect();
        // The 2-component row exports four distinct constants; a paired pixel
        // shader can tell whether the moved row still links by semantic.
        let (bytes, native) =
            shaped_mesh_parts_with(vertices, 32, &vertex_rows, 0, Some(16)).unwrap();
        let c = Container::parse(&bytes).unwrap();
        let before = super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let aligned = |els: &[SigElement], vertices: u32| -> u32 {
            let distances: u32 = els
                .iter()
                .filter(|e| matches!(e.kind, 6 | 7))
                .map(|e| 4 * u32::from(e.cols))
                .sum();
            let mut end = distances + 16;
            for e in els.iter().filter(|e| e.kind != 3) {
                let size = 4 * u32::from(e.cols);
                end = end.next_multiple_of(size) + size;
            }
            end * vertices
        };
        assert_eq!(aligned(&before, vertices), 33_280);

        // The paired pixel shader reads every kept channel: 14 full rows and
        // the 1 + 2 + 1 tail. Its last reads are the moved row's channels.
        let mut ps_sig = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }];
        let texcoord = |index: u32, row: u32, col: u8, cols: u8| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: false,
        };
        let mut index = 0u32;
        let mut mask = Vec::new();
        for row in 1..=17u32 {
            let width = vertex_rows[row as usize - 1];
            for (col, &n) in (0u8..).zip(width) {
                ps_sig.push(texcoord(index, row, col, n));
                index += 1;
            }
            let total: u32 = width.iter().map(|&n| u32::from(n)).sum();
            mask.push(total);
        }
        let p1 = |vdst: u32, attr: u32, ch: u32| {
            0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let p2 = |vdst: u32, attr: u32, ch: u32| {
            0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let mut ps_words = Vec::new();
        for (attr, &n) in mask.iter().enumerate() {
            for ch in 0..n {
                ps_words.extend([p1(2, attr as u32, ch), p2(2, attr as u32, ch)]);
            }
        }
        // The moved row is TEXCOORD15 (two components).
        ps_words.extend([p1(2, 15, 0), p2(2, 15, 0), p1(3, 15, 1), p2(3, 15, 1)]);
        ps_words.extend([
            0x7E08_02FF, // v_mov_b32 v4, 0.0
            0.0f32.to_bits(),
            0x7E0A_02FF, // v_mov_b32 v5, 1.0
            1.0f32.to_bits(),
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ]);
        let ps_inputs: Vec<crate::native::PsInput> = mask
            .iter()
            .enumerate()
            .map(|(k, &n)| crate::native::PsInput {
                usage: crate::native::Usage::Generic,
                row: k as u8 + 1,
                mask: (1u8 << n) - 1,
                attr: k as u8,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 6,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: ps_inputs,
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let ps_bytes = crate::dxbc::build(&[
            (FourCC::ISG1, &container::signature(&ps_sig, true)),
            (FourCC::OSG1, &rows(&[("SV_Target", 16, false)], false)),
        ]);
        let pc = Container::parse(&ps_bytes).unwrap();
        let pp = ir::build(&ps_native.patched_code(), ps_native.wave64, ps_native.vgprs).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let ps_in = EmitInput {
            c: &pc,
            native: &ps_native,
            p: &pp,
            st: &pst,
            io: &pio,
            res: &pres,
        };
        let full_ps = emit_pruned(&ps_in, Options::default(), None).unwrap();
        let reads = pixel_input_reads(&full_ps.dxil).unwrap();
        assert_eq!(reads.get(&("TEXCOORD".into(), 15)), Some(&0b0011));
        assert_eq!(reads.get(&("TEXCOORD".into(), 14)), Some(&0b0001));

        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let ms_in = EmitInput {
            c: &c,
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
        };
        let linked_ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
        let linked_ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
        let after = super::signature(
            Container::parse(&linked_ms.dxil)
                .unwrap()
                .part(FourCC::OSG1)
                .unwrap()
                .data,
        )
        .unwrap();

        let components =
            |els: &[SigElement]| -> u32 { els.iter().map(|e| u32::from(e.cols)).sum() };
        assert_eq!(components(&before), 64);
        assert_eq!(components(&after), components(&before));
        assert_eq!(aligned(&after, vertices), 32_768);
        assert_eq!(mesh_bytes(&linked_ms.dxil), Some(32_768));
        assert_eq!(super::mesh_outputs(&linked_ms.dxil).unwrap().bytes(), 32_768);

        // Same intended exports: everything but the register row is pinned.
        let strip = |els: &[SigElement]| {
            let mut v: Vec<(String, u32, u8, u8, u8, u8, u8, u8, bool)> = els
                .iter()
                .map(|e| {
                    (
                        e.name.clone(),
                        e.index,
                        e.kind,
                        e.comp,
                        e.interp,
                        e.col,
                        e.cols,
                        e.usage,
                        e.half,
                    )
                })
                .collect();
            v.sort();
            v
        };
        assert_eq!(strip(&before), strip(&after));
        // Whole rows move, never elements: each row's set of element
        // identities and channels is the same multiset of blocks after the
        // reorder as before it.
        let blocks = |els: &[SigElement]| {
            let mut by_row: Vec<(u32, Vec<(u32, u8, u8, u8)>)> = Vec::new();
            for e in els.iter().filter(|e| e.kind == 0) {
                let key = (e.index, e.col, e.cols, e.usage);
                let row = e.row.unwrap();
                match by_row.iter_mut().find(|b| b.0 == row) {
                    Some(b) => b.1.push(key),
                    None => by_row.push((row, vec![key])),
                }
            }
            for b in &mut by_row {
                b.1.sort_unstable();
            }
            by_row
        };
        let mut groupings_before: Vec<Vec<(u32, u8, u8, u8)>> =
            blocks(&before).into_iter().map(|b| b.1).collect();
        let mut groupings_after: Vec<Vec<(u32, u8, u8, u8)>> =
            blocks(&after).into_iter().map(|b| b.1).collect();
        groupings_before.sort();
        groupings_after.sort();
        assert_eq!(groupings_before, groupings_after);
        let mut rows_before: Vec<u32> = blocks(&before).into_iter().map(|b| b.0).collect();
        let mut rows_after: Vec<u32> = blocks(&after).into_iter().map(|b| b.0).collect();
        rows_before.sort_unstable();
        rows_after.sort_unstable();
        assert_eq!(rows_before, rows_after);
        assert_eq!(
            before.iter().find(|e| e.kind == 3).unwrap().row,
            after.iter().find(|e| e.kind == 3).unwrap().row
        );
        // The reorder is real (no tie-equivalent no-op), and a guest row
        // still names the same elements: the rows differ only by which
        // register number carries which whole block.
        let row_of = |els: &[SigElement], index: u32| {
            els.iter()
                .find(|e| e.kind == 0 && e.index == index)
                .unwrap()
                .row
                .unwrap()
        };
        assert!(
            (0..17).any(|i| row_of(&before, i) != row_of(&after, i)),
            "no whole row moved"
        );
        eprintln!(
            "whole-row order: declared {} B aligned, after {} B aligned, {} B counted",
            aligned(&before, vertices),
            aligned(&after, vertices),
            mesh_bytes(&linked_ms.dxil).unwrap()
        );

        #[cfg(windows)]
        {
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut linked_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ps.dxil.clone()).unwrap();
            }
            use super::host::{Draw, Host, Root};
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
                D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let host = Host::new(false).expect("the hardware device");
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            assert!(
                queried.is_ok()
                    && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED,
                "no mesh shaders on the hardware device"
            );
            let root = host
                .root_signature_for(&[
                    (&linked_ms, D3D12_SHADER_VISIBILITY_MESH),
                    (&linked_ps, D3D12_SHADER_VISIBILITY_PIXEL),
                ])
                .unwrap();
            let pso = host
                .mesh_pipeline_with(&root, &linked_ms.dxil, &linked_ps.dxil)
                .unwrap_or_else(|e| panic!("hardware: mesh pipeline: {e}"));
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: vec![
                            (0, Root::Constants(vec![0])),
                            (1, Root::Constants(vec![0])),
                        ],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                    },
                )
                .unwrap_or_else(|e| panic!("hardware: draw: {e}"));
            let expected = [0.25, 0.5, 0.0, 1.0];
            assert!(
                texels.iter().all(|t| *t == expected),
                "hardware: expected {expected:?}, drew {:?}",
                texels.first()
            );
            eprintln!(
                "hardware whole-row order: {} texels all {:?}",
                texels.len(),
                expected
            );
        }
    }

    /// The linked path's row packing keeps a 1+3 register row's semantics in
    /// a paired pixel draw: the scalar channel (0.25) and the vec3 (0.5,
    /// 0.75, 1.0) survive the reorder that fits Metal's aligned 32 KiB
    /// budget, next to every other kept channel. The pixel shader reads all
    /// 112 arbitrary channels in four 1+3 rows, with 68 declared vertices
    /// (116 unique scalars, under D3DMetal's 124-scalar limit: 128 is
    /// refused, see the first run), so pruning keeps them and only the
    /// packed rows draw: the aligned estimator counts 33,456 B declared and
    /// 32,096 B packed, 31,552 B in Metal's declared-component count, and
    /// the hardware device must write those exact pixels (a dropped
    /// pipeline draws nothing).
    #[test]
    fn linked_packed_row_draws_distinct_scalar_and_vec3_channels() {
        let vertices = 68;
        let vertex_rows: Vec<&[u8]> = [
            vec![&[4u8][..]; 24],
            vec![&[1, 3][..]; 4],
        ]
        .concat();
        let (bytes, native) =
            shaped_mesh_parts_with(vertices, 32, &vertex_rows, 0, Some(28)).unwrap();
        let c = Container::parse(&bytes).unwrap();
        let before = super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let aligned = |els: &[SigElement]| -> u32 {
            let distances: u32 = els
                .iter()
                .filter(|e| matches!(e.kind, 6 | 7))
                .map(|e| 4 * u32::from(e.cols))
                .sum();
            let mut end = distances + 16;
            for e in els.iter().filter(|e| e.kind != 3) {
                let size = 4 * u32::from(e.cols);
                end = end.next_multiple_of(size) + size;
            }
            end * vertices
        };
        assert_eq!(aligned(&before), 33_456);
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let ms_in = EmitInput {
            c: &c,
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
        };
        // The paired pixel shader: position, then TEXCOORD0..23 as full rows,
        // then four 1+3 rows (TEXCOORD24..31). It reads every arbitrary
        // channel; the last reads are row 28's four channels, written to the
        // target.
        let mut ps_sig = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }];
        let texcoord = |index: u32, row: u32, col: u8, cols: u8| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: false,
        };
        for k in 0..24u32 {
            ps_sig.push(texcoord(k, k + 1, 0, 4));
        }
        let mut index = 24u32;
        for row in 25..=28u32 {
            ps_sig.push(texcoord(index, row, 0, 1));
            ps_sig.push(texcoord(index + 1, row, 1, 3));
            index += 2;
        }
        let p1 = |vdst: u32, attr: u32, ch: u32| {
            0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let p2 = |vdst: u32, attr: u32, ch: u32| {
            0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let mut ps_words = Vec::new();
        let mut read = |attr: u32, ch: u32| {
            ps_words.extend([p1(2, attr, ch), p2(2, attr, ch)]);
        };
        for attr in 0..27u32 {
            for ch in 0..4 {
                read(attr, ch);
            }
        }
        // Row 28's channels side by side: scalar (0.25), vec3 (0.5, 0.75, 1).
        for ch in 0..4u32 {
            ps_words.extend([p1(2 + ch, 27, ch), p2(2 + ch, 27, ch)]);
        }
        ps_words.extend([
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ]);
        let ps_inputs: Vec<crate::native::PsInput> = (0..28u8)
            .map(|k| crate::native::PsInput {
                usage: crate::native::Usage::Generic,
                row: k + 1,
                mask: 0xF,
                attr: k,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: ps_inputs,
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let ps_bytes = crate::dxbc::build(&[
            (FourCC::ISG1, &container::signature(&ps_sig, true)),
            (FourCC::OSG1, &rows(&[("SV_Target", 16, false)], false)),
        ]);
        let pc = Container::parse(&ps_bytes).unwrap();
        let pp = ir::build(&ps_native.patched_code(), ps_native.wave64, ps_native.vgprs).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let ps_in = EmitInput {
            c: &pc,
            native: &ps_native,
            p: &pp,
            st: &pst,
            io: &pio,
            res: &pres,
        };
        let full_ps = emit_pruned(&ps_in, Options::default(), None).unwrap();
        let reads = pixel_input_reads(&full_ps.dxil).unwrap();
        assert_eq!(reads.get(&("TEXCOORD".into(), 30)), Some(&0b0001));
        assert_eq!(reads.get(&("TEXCOORD".into(), 31)), Some(&0b1110));
        let linked_ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
        let linked_ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
        let after = super::signature(
            Container::parse(&linked_ms.dxil)
                .unwrap()
                .part(FourCC::OSG1)
                .unwrap()
                .data,
        )
        .unwrap();
        assert_eq!(mesh_bytes(&linked_ms.dxil), Some(31_552));
        assert_eq!(aligned(&after), 32_096);
        eprintln!(
            "row packing: declared {} B aligned, packed {} B, {} B counted",
            aligned(&before),
            aligned(&after),
            mesh_bytes(&linked_ms.dxil).unwrap()
        );

        #[cfg(windows)]
        {
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut linked_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ps.dxil.clone()).unwrap();
            }
            use super::host::{Draw, Host, Root};
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
                D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let host = Host::new(false).expect("the hardware device");
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            // SAFETY: the query writes the structure of the given size.
            let queried = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            assert!(
                queried.is_ok()
                    && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED,
                "no mesh shaders on the hardware device"
            );
            let root = host
                .root_signature_for(&[
                    (&linked_ms, D3D12_SHADER_VISIBILITY_MESH),
                    (&linked_ps, D3D12_SHADER_VISIBILITY_PIXEL),
                ])
                .unwrap();
            let pso = host
                .mesh_pipeline_with(&root, &linked_ms.dxil, &linked_ps.dxil)
                .unwrap_or_else(|e| panic!("hardware: mesh pipeline: {e}"));
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: vec![
                            (0, Root::Constants(vec![0])),
                            (1, Root::Constants(vec![0])),
                        ],
                        textures: &[],
                        samplers: &[],
                        vertices: &[],
                        stride: 0,
                        size: (16, 16),
                        mesh_groups: 1,
                    },
                )
                .unwrap_or_else(|e| panic!("hardware: draw: {e}"));
            let expected = [0.25, 0.5, 0.75, 1.0];
            assert!(
                texels.iter().all(|t| *t == expected),
                "hardware: expected {expected:?}, drew {:?}",
                texels.first()
            );
            eprintln!("hardware draw: {} texels all {:?}", texels.len(), expected);
        }
    }

    /// Mesh shaders whose outputs fill Metal's limit exactly still draw on
    /// the hardware device, as do rows only partly filled whose components
    /// fit (one row or component more, D3DMetal marks the pipeline a no-op
    /// and nothing is drawn: reported, not asserted, as other hosts may
    /// allow it).
    #[test]
    #[cfg(windows)]
    fn mesh_shaders_at_metals_output_limit_draw() {
        use super::host::{Draw, Host, Root};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
            D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
        };
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; skipped");
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        // SAFETY: the query writes the structure of the given size.
        let queried = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if queried.is_err() || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            eprintln!("no mesh shaders on the hardware device; skipped");
            return;
        }
        let ps = constant_color();
        let shaped = |v, p, rows: &[&[u8]], pr| -> Result<bool, String> {
            let ms = shaped_mesh(v, p, rows, pr).map_err(|e| e.to_string())?;
            let root = host.root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH)])?;
            let pso = host.mesh_pipeline_with(&root, &ms.dxil, &ps)?;
            let texels = host.draw(
                &root,
                &pso,
                &Draw {
                    roots: vec![(0, Root::Constants(vec![0]))],
                    textures: &[],
                    samplers: &[],
                    vertices: &[],
                    stride: 0,
                    size: (16, 16),
                    mesh_groups: 1,
                },
            )?;
            Ok(texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]))
        };
        let draws = |v, p, vr: u32, pr| shaped(v, p, &vec![&[4u8][..]; vr as usize - 1], pr);
        // 17 rows of 59 components: whole rows would be over the limit.
        assert_eq!(
            shaped(128, 128, &HALF_FILLED, 0),
            Ok(true),
            "17 rows of 59 components"
        );
        let one_more: Vec<&[u8]> = [&[&[4u8][..]; 15][..], &[&[1]]].concat();
        eprintln!(
            "128 vertices, 17 rows of 65 components: drawn {:?}",
            shaped(128, 128, &one_more, 0)
        );
        for (v, p, vr, pr) in [
            (128, 128, 16, 0),
            (128, 128, 15, 1),
            (256, 128, 8, 0),
            (64, 128, 24, 4),
        ] {
            assert_eq!(
                draws(v, p, vr, pr),
                Ok(true),
                "{v} vertices, {p} primitives, rows {vr} + {pr}"
            );
            eprintln!(
                "{v} vertices, {p} primitives, rows {} + {pr}: drawn {:?}",
                vr + 1,
                draws(v, p, vr + 1, pr)
            );
        }
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// Emits a pixel program of `words` with these inputs and signatures.
    fn emit_pixel(
        words: &[u32],
        inputs: Vec<crate::native::PsInput>,
        input_addr: u32,
        isg1: &[u8],
        osg1: &[u8],
    ) -> Result<HostShader, ShaderError> {
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, isg1), (FourCC::OSG1, osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native)?;
        let out = emit(&c, &native, &p, &st, &io, &res)?;
        // dxil.dll, where there is one, checks the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        Ok(out)
    }

    /// A float4 element per row (16-bit ones declared so in the part).
    fn rows(elements: &[(&str, u8, bool)], input: bool) -> Vec<u8> {
        let els: Vec<SigElement> = elements
            .iter()
            .enumerate()
            .map(|(row, &(name, kind, _))| SigElement {
                name: name.into(),
                index: if kind == 3 { 0 } else { row as u32 },
                kind,
                comp: 9,
                interp: 0,
                row: Some(row as u32),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            })
            .collect();
        let mut part = container::signature(&els, input);
        for (row, &(.., half)) in elements.iter().enumerate() {
            if half {
                part[8 + 32 * row + 16] = 6;
            }
        }
        part
    }

    /// Attribute 0 in row 0, 16-bit (one value per dword) or not.
    fn texcoord(fp16: bool) -> crate::native::PsInput {
        crate::native::PsInput {
            usage: crate::native::Usage::Generic,
            row: 0,
            mask: 1,
            attr: 0,
            flat: false,
            fp16,
            pack2: false,
            row2: 0,
        }
    }

    /// A 16-bit result written over a first interpolation half keeps that
    /// half's high 16 bits, which have no host form: what reads only the low
    /// half translates, a read of the whole dword does not.
    #[test]
    fn a_half_over_a_first_interpolation_half_reads_as_a_half() {
        let program = |read: u32| {
            let words = [
                0xD742_0002u32,
                0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
                0xD75A_0003,
                0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
                0xCC21_0002,
                0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
                read,        // v4 from v2
                0xF800_180F,
                0x0404_0404, // exp mrt0, v4, v4, v4, v4 done vm
                0xBF81_0000,
            ];
            let isg1 = rows(&[("TEXCOORD", 0, true)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![texcoord(true)], 1 << 1, &isg1, &osg1)
        };
        program(0x7E08_1702).unwrap(); // v_cvt_f32_f16 v4, v2
        program(0x3408_0490).unwrap(); // v_lshlrev_b32 v4, 16, v2
        let whole = program(0x7E08_0302).unwrap_err(); // v_mov_b32 v4, v2
        assert!(whole.to_string().contains("first half"), "{whole}");
        let part = program(0x3408_0488).unwrap_err(); // v_lshlrev_b32 v4, 8, v2
        assert!(part.to_string().contains("first half"), "{part}");
    }

    /// A pixel export before the `done` one, both under a lane guard (EXEC
    /// narrowed without a branch): the lanes outside it are discarded at the
    /// `done` export, so the first one stores in every lane. With EXEC
    /// restored before the `done` export those lanes would write only the
    /// second target, which stays refused.
    #[test]
    fn an_export_before_a_discarding_done_export_stores_unguarded() {
        let program = |restore: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0080,    // v_cmpx_lt_f32 exec, 0, v0
                0xF800_000F,
                0x0000_0000, // exp mrt0, v0, v0, v0, v0
            ];
            words.extend(restore);
            words.extend([
                0xF800_181F,
                0x0000_0000, // exp mrt1, v0, v0, v0, v0 done vm
                0xBF81_0000,
            ]);
            let isg1 = rows(&[("SV_Position", 3, false)], true);
            let osg1 = rows(&[("SV_Target", 16, false), ("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![], 1 << 8, &isg1, &osg1)
        };
        program(&[]).unwrap();
        let e = program(&[0xBEFE_0300]).unwrap_err(); // s_mov_b32 exec_lo, s0
        assert!(e.to_string().contains("a conditional export"), "{e}");
    }

    /// The compiler reuses the j register (`v_mov` under a kill's EXEC) and
    /// interpolates in the other lanes: those still hold j, which
    /// structurisation's lane conditions prove. Interpolating in the lanes
    /// the copy ran in stays refused.
    #[test]
    fn an_interpolation_after_j_is_reused_in_other_lanes_translates() {
        let program = |other_lanes: &[u32]| {
            let mut words = vec![
                0xBE80_037Eu32, // s_mov_b32 s0, exec_lo
                0x7C22_0480,    // v_cmpx_lt_f32 exec, 0, v2
                0x7E02_0280,    // v_mov_b32 v1, 0
            ];
            words.extend(other_lanes);
            words.extend([
                0xC80C_0000, // v_interp_p1_f32 v3, v0, attr0.x
                0xC80D_0001, // v_interp_p2_f32 v3, v1, attr0.x
                0xBEFE_0300, // s_mov_b32 exec_lo, s0
                0xF800_180F,
                0x0303_0303, // exp mrt0, v3, v3, v3, v3 done vm
                0xBF81_0000,
            ]);
            let isg1 = rows(&[("TEXCOORD", 0, false), ("SV_Position", 3, false)], true);
            let osg1 = rows(&[("SV_Target", 16, false)], false);
            emit_pixel(&words, vec![texcoord(false)], 1 << 1 | 1 << 8, &isg1, &osg1)
        };
        program(&[0x8A7E_7E00]).unwrap(); // s_andn2_b32 exec_lo, s0, exec_lo
        let e = program(&[]).unwrap_err();
        assert!(e.to_string().contains("computed barycentrics"), "{e}");
    }

    /// Two elements sharing a row, the one at the higher channels listed
    /// first (as console signatures have them): the signature part keeps
    /// them in element order within the row, as the validator does.
    #[test]
    fn elements_sharing_a_row_keep_their_order() {
        let el = |index, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col,
            cols,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(&[el(1, 1, 2), el(0, 0, 1)], true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        emit_pixel(&words, vec![texcoord(false)], 1 << 1, &isg1, &osg1).unwrap();
    }

    /// An unread float input packed beside the front face (as console
    /// signatures have it when the float was `nointerpolation`) takes the
    /// row's constant mode: DXIL wants one mode per row.
    #[test]
    fn a_row_keeps_one_interpolation_mode() {
        let el = |name: &str, kind, comp, row, col| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = container::signature(
            &[
                el("TEXCOORD", 0, 9, 0, 0),
                el("SV_IsFrontFace", 13, 5, 0, 1),
                el("COLOR", 0, 9, 1, 0),
            ],
            true,
        );
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let color = crate::native::PsInput {
            row: 1,
            ..texcoord(false)
        };
        emit_pixel(&words, vec![color], 1 << 1, &isg1, &osg1).unwrap();
    }

    /// The LLVM text `dxc -dumpbin` prints for a DXIL container, when dxc
    /// is installed.
    #[cfg(windows)]
    fn dump_dxil(container: &[u8]) -> Option<String> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let file = std::env::temp_dir().join(format!("victory-interp-{}.dxil", std::process::id()));
        std::fs::write(&file, container).ok()?;
        let out = std::process::Command::new(dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "dxc -dumpbin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[cfg(windows)]
    #[test]
    fn interpolated_f16_writes_the_op_sel_half_with_modifiers() {
        // p1_f32 v2, v0, attr0.x; then a p2_f16 completing it into v2.
        let p2 = |dst_high: bool, omod: u32, clamp: bool| {
            let vgpr = |n: u32| 256 + n;
            let mut w0 = 0x35u32 << 26 | 0x35au32 << 16 | 2;
            if dst_high {
                w0 |= 1 << 14; // op_sel[3]: the high destination half.
            }
            if clamp {
                w0 |= 1 << 15;
            }
            let w1 = vgpr(1) << 9 | vgpr(2) << 18;
            [w0, w1 | omod << 27]
        };
        let dump = |dst_high: bool, omod: u32, clamp: bool| {
            let [w0, w1] = p2(dst_high, omod, clamp);
            let words = [
                0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
                w0,
                w1, // v_interp_p2_f16 v2, attr0, v1, v0
                0xF800_180F,
                0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
                0xBF81_0000,
            ];
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: true,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr: 2,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage, half| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0, true)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15, false)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            super::emit(&c, &native, &p, &st, &io, &res).unwrap().dxil
        };
        let (Some(low), Some(high)) = (
            dump_dxil(&dump(false, 0, false)),
            dump_dxil(&dump(true, 1, true)),
        ) else {
            eprintln!("no dxc.exe; DXIL check skipped");
            return;
        };
        // The low-half write keeps the destination's high half.
        assert!(low.contains("-65536"), "low write keeps the high half");
        // The high-half write shifts the result up by 16.
        assert!(high.contains("shl i32"), "op_sel[3] writes the high half");
        // omod mul:2 and clamp (dx.op.unary.f32, opcode 7) are applied.
        assert!(high.contains("2.000000e+00"), "omod multiplies by two");
        assert!(
            high.contains("dx.op.unary.f32(i32 7"),
            "clamp saturates the result"
        );
        assert!(!low.contains("dx.op.unary.f32(i32 7"));
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    /// Builds a synthetic mesh shader declaring `SV_Position` plus 16 `float4`
    /// `TEXCOORD` outputs (68 components total). At 128 vertices that is
    /// 34,816 bytes (> 32 KiB DXIL budget).
    fn wide_mesh_parts(
        threads: u32,
        max_vertices: u32,
        max_primitives: u32,
    ) -> (Vec<u8>, NativeProgram) {
        let mut words = vec![
            0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x0001_00C1,
            0x3604_0281, // v_and_b32 v2, 1, v1
            0x3606_0282, // v_and_b32 v3, 2, v1
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x1008_04F6, // v_mul_f32 v4, 4.0, v2
            0x0608_08F3, // v_add_f32 v4, -1.0, v4
            0x100A_06F4, // v_mul_f32 v5, 2.0, v3
            0x060A_0AF3, // v_add_f32 v5, -1.0, v5
            0x7E0C_02F0, // v_mov_b32 v6, 0.5
            0x7E0E_02F2, // v_mov_b32 v7, 1.0
            0x7E10_02FF, // v_mov_b32 v8, 0.25
            0.25f32.to_bits(),
            0x7E12_02FF, // v_mov_b32 v9, TRIANGLE
            TRIANGLE,
            0x7E14_0280, // v_mov_b32 v10, 0.0
        ];
        // param0 = (1.0, 0.5, 0.0, 0.0)
        words.extend([0xF800_000F | (32 << 4), 0x0A0A_0607]);
        // param1..14 = (0.0, 0.0, 0.0, 0.0)
        for k in 1..15u32 {
            words.extend([0xF800_000F | ((32 + k) << 4), 0x0A0A_0A0A]);
        }
        // param15 = (0.0, 0.0, 0.25, 1.0)
        words.extend([0xF800_000F | ((32 + 15) << 4), 0x0708_0A0A]);
        words.extend([
            0xF800_0941, // exp prim v9, off, off, off done
            0x0000_0009,
            0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
            0x0706_0504,
            0xBF81_0000, // s_endpgm
        ]);
        let outputs: Vec<crate::native::VsOutput> = (0..16u8)
            .map(|k| crate::native::VsOutput {
                usage: crate::native::Usage::Generic,
                row: k + 1,
                param: k,
                fp16: false,
                pack2: false,
            })
            .collect();
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 12,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs,
                clip_cntl: 0,
                threads,
                max_vertices,
                max_primitives,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut sig = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        for k in 0..16u32 {
            sig.push(SigElement {
                name: "TEXCOORD".into(),
                index: k,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(k + 1),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            });
        }
        let osg1 = container::signature(&sig, false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        (bytes, native)
    }

    /// A 64-lane mesh shader whose declared `max_vertices`/`max_primitives`
    /// (128) would push its 68 output components past 32 KiB tightens those
    /// maxima down to its thread count (64), fitting in 17,408 bytes and
    /// passing DXIL validation standalone.
    #[test]
    fn mesh_exceeding_32k_tightens_counts_to_group_threads() {
        let (bytes, native) = wide_mesh_parts(64, 128, 128);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let ms = emit(&c, &native, &p, &st, &io, &res).unwrap();
        assert_eq!(mesh_bytes(&ms.dxil), Some(68 * 4 * 64));
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut ms.dxil.clone()).unwrap();
        }
    }

    /// A 128-lane mesh shader with 68 output components (34,816 B > 32 KiB
    /// even at one vertex per lane) linked with its pixel shader: pruning
    /// unread attributes (`TEXCOORD1..14`) and unread leading/trailing channels
    /// (`TEXCOORD0.zw`, `TEXCOORD15.xy`) brings both stages into matching
    /// signatures under 32 KiB, passes DXIL validation, and draws the exact
    /// pixel output on hardware and WARP.
    #[test]
    fn linked_mesh_and_pixel_prune_unused_outputs_under_32k_and_draw() {
        let (ms_bytes, ms_native) = wide_mesh_parts(128, 128, 128);
        let mc = Container::parse(&ms_bytes).unwrap();
        let mp = ir::build(&ms_native.patched_code(), ms_native.wave64, ms_native.vgprs).unwrap();
        let mst = structure::structure(&mp).unwrap();
        let mres = resource::track(&mp, &ms_native.layout, ms_native.stage, Some(&mst)).unwrap();
        let mio = io::raise(&mp, &ms_native).unwrap();
        let ms_in = EmitInput {
            c: &mc,
            native: &ms_native,
            p: &mp,
            st: &mst,
            io: &mio,
            res: &mres,
        };
        // Standalone emission stays over 32 KiB (68 * 4 * 128 = 34,816 B).
        let standalone = emit_pruned(&ms_in, Options::default(), None).unwrap();
        assert_eq!(mesh_bytes(&standalone.dxil), Some(34_816));
        assert!(mesh_bytes(&standalone.dxil).unwrap() > METAL_MESH_OUTPUT_BYTES);

        // Depth-only linking (no pixel shader) drops all arbitrary outputs.
        let empty = lower::KeptOutputs::new();
        let depth_ms = emit_pruned(&ms_in, Options::default(), Some(&empty)).unwrap();
        assert_eq!(mesh_bytes(&depth_ms.dxil), Some(4 * 4 * 128));

        // Paired pixel shader declaring the same 17 rows, reading only
        // TEXCOORD0.xy and TEXCOORD15.zw.
        let p1 = |vdst: u32, attr: u32, ch: u32| {
            0xC800_0000u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let p2 = |vdst: u32, attr: u32, ch: u32| {
            0xC801_0001u32 | (vdst << 18) | (attr << 10) | (ch << 8)
        };
        let ps_words = [
            p1(2, 0, 0),
            p2(2, 0, 0), // v2 = TEXCOORD0.x (1.0)
            p1(3, 0, 1),
            p2(3, 0, 1), // v3 = TEXCOORD0.y (0.5)
            p1(4, 15, 2),
            p2(4, 15, 2), // v4 = TEXCOORD15.z (0.25)
            p1(5, 15, 3),
            p2(5, 15, 3), // v5 = TEXCOORD15.w (1.0)
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ];
        let ps_inputs: Vec<crate::native::PsInput> = (0..16u8)
            .map(|k| crate::native::PsInput {
                usage: crate::native::Usage::Generic,
                row: k + 1,
                mask: 0xF,
                attr: k,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            })
            .collect();
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: ps_inputs,
                input_addr: 1 << 1,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut ps_sig = vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }];
        for k in 0..16u32 {
            ps_sig.push(SigElement {
                name: "TEXCOORD".into(),
                index: k,
                kind: 0,
                comp: 9,
                interp: 0,
                row: Some(k + 1),
                col: 0,
                cols: 4,
                usage: 0,
                half: false,
            });
        }
        let isg1 = container::signature(&ps_sig, true);
        let osg1 = rows(&[("SV_Target", 16, false)], false);
        let ps_bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let pc = Container::parse(&ps_bytes).unwrap();
        let pp = ir::build(&ps_native.patched_code(), ps_native.wave64, ps_native.vgprs).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let ps_in = EmitInput {
            c: &pc,
            native: &ps_native,
            p: &pp,
            st: &pst,
            io: &pio,
            res: &pres,
        };
        let full_ps = emit_pruned(&ps_in, Options::default(), None).unwrap();
        let reads = pixel_input_reads(&full_ps.dxil).unwrap();
        assert_eq!(reads.len(), 2);
        assert_eq!(reads.get(&("TEXCOORD".into(), 0)), Some(&0b0011));
        assert_eq!(reads.get(&("TEXCOORD".into(), 15)), Some(&0b1100));

        let linked_ms = emit_pruned(&ms_in, Options::default(), Some(&reads)).unwrap();
        let linked_ps = emit_pruned(&ps_in, Options::default(), Some(&reads)).unwrap();
        // SV_Position (4) + TEXCOORD0.xy (2) + TEXCOORD15.zw (2) = 8 components.
        assert_eq!(mesh_bytes(&linked_ms.dxil), Some(8 * 4 * 128));
        assert!(!linked_ps.dxil.is_empty());

        #[cfg(windows)]
        {
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut depth_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ms.dxil.clone()).unwrap();
                v.validate(&mut linked_ps.dxil.clone()).unwrap();
            }
            use super::host::{Draw, Host, Root};
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7,
                D3D12_MESH_SHADER_TIER_NOT_SUPPORTED, D3D12_SHADER_VISIBILITY_MESH,
                D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let _one = super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let Ok(host) = Host::new(warp) else {
                    eprintln!("no SM 6.6 {label} device; skipped");
                    continue;
                };
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
                // SAFETY: the query writes the structure of the given size.
                let queried = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                };
                if queried.is_err()
                    || options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                {
                    eprintln!("no mesh shaders on the {label} device; skipped");
                    continue;
                }
                let root = host
                    .root_signature_for(&[
                        (&linked_ms, D3D12_SHADER_VISIBILITY_MESH),
                        (&linked_ps, D3D12_SHADER_VISIBILITY_PIXEL),
                    ])
                    .unwrap();
                let pso = host
                    .mesh_pipeline_with(&root, &linked_ms.dxil, &linked_ps.dxil)
                    .unwrap_or_else(|e| panic!("{label}: mesh pipeline: {e}"));
                let texels = host
                    .draw(
                        &root,
                        &pso,
                        &Draw {
                            roots: vec![
                                (0, Root::Constants(vec![0])),
                                (1, Root::Constants(vec![0])),
                            ],
                            textures: &[],
                            samplers: &[],
                            vertices: &[],
                            stride: 0,
                            size: (16, 16),
                            mesh_groups: 1,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: draw: {e}"));
                assert!(
                    texels.iter().all(|t| *t == [1.0, 0.5, 0.25, 1.0]),
                    "{label}: unexpected pixel {:?}",
                    texels.first()
                );
            }
        }
    }

    /// A console input the stage data marks flat (`v_interp_mov_f32`) is
    /// declared with DXIL's constant mode, whatever its register type. The
    /// type-based default would mark a float row linear and interpolate the
    /// integer bit pattern a title carries through it.
    #[test]
    fn a_flat_console_input_is_declared_constant() {
        use crate::native::{PsInput, Usage};
        let element = |row: u32| container::SigElement {
            name: format!("row{row}"),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let input = |row: u8, flat: bool| PsInput {
            usage: Usage::Other(row),
            row,
            mask: 0xF,
            attr: row,
            flat,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        let mut inputs = vec![element(0), element(1)];
        let mut outputs = Vec::new();
        let io = StageIo::Ps {
            inputs: vec![input(0, true), input(1, false)],
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        };
        assign_interpolation(true, &io, &mut inputs, &mut outputs);
        assert_eq!(
            inputs[0].interp, 1,
            "the flat console row is declared constant"
        );
        assert_eq!(
            inputs[1].interp, 2,
            "the non-flat float row keeps DXC's linear default"
        );
    }

    /// The host's no-op placeholder is a real compute module, not a stub: the
    /// emitter turns the one-thread `s_endpgm` console program into the same
    /// kind of `DXIL` every converted pipeline uses.
    #[test]
    fn a_placeholder_compute_module_is_a_real_compute_program() {
        let dxil = placeholder_compute_module().expect("the no-op compute program translates");
        let c = crate::Container::parse(&dxil).expect("the emitter writes a container");
        let part = c
            .part(crate::FourCC::DXIL)
            .expect("the translated placeholder carries a DXIL part");
        let program =
            crate::dxil::DxilProgram::parse(part.data).expect("a DXIL program header");
        assert_eq!(
            program.kind,
            crate::dxil::ShaderKind::Compute,
            "the placeholder is a compute program"
        );
        assert!(
            program.bitcode.len() >= 512,
            "a real module, not a 4-byte stub: {} bytes",
            program.bitcode.len()
        );
    }
}
