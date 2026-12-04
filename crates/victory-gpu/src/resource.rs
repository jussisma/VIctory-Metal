//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table,
    This, guid,
};
// A refused host registration answers `S_FALSE` on a valid resource: only the
// windows guest and the tests that exercise the registration seam see it.
#[cfg(any(windows, test))]
use crate::object::S_FALSE;
use crate::native_metal::abi_trace;
#[cfg(any(windows, test, target_os = "macos"))]
use crate::native_metal::telemetry::{self, call_names};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB). Grand Theft Auto
        // VI keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 32-bit float ones stand
/// in, so that depth its shaders write through unordered views
/// (`crate::twin`) arrives as the very float a draw rasterises; copied into
/// 24-bit depth it never tested EQUAL against a draw on the RX 6700 XT.
/// shortcut: a depth bias on such a target counts in float steps, not
/// 1/65535; scale it if a title's 16-bit depth biased draws show acne.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 20,
        119 => 21,
        120 => 22,
        other => other,
    }
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
#[cfg(windows)]
pub(crate) fn view_format(this: This) -> Option<u32> {
    let own = pc_format(resource(this).desc.format);
    let host = host_resource(this)?;
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    (format != own).then_some(own)
}

/// Without a host device there is no host copy, so no view needs to
/// rename its format.
#[cfg(not(windows))]
pub(crate) fn view_format(_this: This) -> Option<u32> {
    None
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

impl PlacedFootprint {
    /// A footprint at `offset` (tests).
    #[cfg(test)]
    pub(crate) fn new(offset: u64, format: u32, width: u32, height: u32, row_pitch: u32) -> Self {
        Self { offset, format, width, height, depth: 1, row_pitch }
    }

    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// The byte ranges (from the footprint's start) that a `size` texel
    /// region at texel `at` covers: one per row of blocks; `None` if the
    /// format has no size or the region leaves the footprint.
    pub(crate) fn rows(&self, at: [u32; 3], size: [u32; 3]) -> Option<Vec<(u64, u64)>> {
        let (element, block) = element(self.format)?;
        let blocks = |texels: u32| u64::from(texels).div_ceil(block);
        let [x, y, z] = at.map(u64::from);
        let (w, h, d) = (blocks(size[0]), blocks(size[1]), u64::from(size[2]));
        let (x, y) = (x / block, y / block);
        if x + w > blocks(self.width) || y + h > blocks(self.height) || z + d > u64::from(self.depth) {
            return None;
        }
        let pitch = u64::from(self.row_pitch);
        let slice = pitch * blocks(self.height);
        Some(
            (z..z + d)
                .flat_map(|k| (y..y + h).map(move |r| (k * slice + r * pitch + x * element, w * element)))
                .collect(),
        )
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed memory standing in for GPU memory: the title's own when its
/// allocator is in force, host memory otherwise.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    allocation: MemoryAllocation,
}

enum MemoryAllocation {
    Runtime,
    Title(u64, FreeRoutine),
    #[cfg(windows)]
    SharedReadback(u64, ReadbackFree),
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

#[cfg(windows)]
type ReadbackAlloc = fn(size: usize, alignment: usize) -> Option<(NonNull<u8>, u64)>;
#[cfg(windows)]
type ReadbackFree = fn(NonNull<u8>, u64);
#[cfg(windows)]
static READBACK_ALLOCATOR: std::sync::OnceLock<(ReadbackAlloc, ReadbackFree)> =
    std::sync::OnceLock::new();

/// Installs the provider for newly created, resource-owned Metal readback buffers.
#[cfg(windows)]
pub fn use_readback_allocator(allocate: ReadbackAlloc, free: ReadbackFree) {
    let _ = READBACK_ALLOCATOR.set((allocate, free));
}

/// Tests choose the allocator: `Some(None)` forces the host path,
/// `Some(Some(pair))` installs one, `None` uses [`ALLOCATOR`].
#[cfg(test)]
static TEST_ALLOCATOR: std::sync::Mutex<Option<Option<(AllocRoutine, FreeRoutine)>>> =
    std::sync::Mutex::new(None);

/// The title's allocator, if one is in force.
fn allocator() -> Option<(AllocRoutine, FreeRoutine)> {
    #[cfg(test)]
    if let Some(choice) = *TEST_ALLOCATOR.lock().unwrap_or_else(|e| e.into_inner()) {
        return choice;
    }
    ALLOCATOR.get().copied()
}

/// Whether a title allocator is in force (it may still refuse one
/// allocation), as the descriptor-heap ABI trace reports the backing class.
pub(crate) fn allocator_installed() -> bool {
    allocator().is_some()
}

/// Installs (or forces the host path with `None`) the allocator for a test,
/// replacing the runtime's for the test's duration.
#[cfg(test)]
pub(crate) fn set_allocator_for_test(choice: Option<(AllocRoutine, FreeRoutine)>) {
    *TEST_ALLOCATOR.lock().unwrap_or_else(|e| e.into_inner()) = Some(choice);
}

/// Drops the test choice: the runtime's allocator (if any) applies again.
#[cfg(test)]
pub(crate) fn clear_allocator_for_test() {
    *TEST_ALLOCATOR.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Committed resources and descriptor heaps get their memory from the
/// title's general allocator, as on the console, where titles hook it to
/// place graphics memory themselves (Grand Theft Auto VI places its back
/// buffers in a block of its own and checks they fill it). The runtime
/// names it before the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes: allocator id, page size (bits 14-15: 2 MiB pages
/// from 2 MiB up, else 64 KiB), alignment as log2 (bits 24-28) and memory
/// type (bits 29-32: write-combined for GPU-only heaps, cacheable for the
/// CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn allocation_attributes(info: AllocationInfo, memory: u64) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

/// The memory type field's cacheable value (CPU-visible memory).
const CACHEABLE: u64 = 3;
/// The memory type field's write-combined value (GPU-only memory).
const WRITE_COMBINED: u64 = 1;
#[cfg(any(windows, test, target_os = "macos"))]
const READBACK_HEAP: u32 = 3;

fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const DEFAULT_HEAP: u32 = 1;
    let memory = if heap_kind == DEFAULT_HEAP {
        WRITE_COMBINED
    } else {
        CACHEABLE
    };
    allocation_attributes(info, memory)
}

/// Descriptor heaps are CPU-visible: the title writes handles into them
/// itself, so their memory is cacheable.
fn descriptor_attributes(info: AllocationInfo) -> u64 {
    allocation_attributes(info, CACHEABLE)
}

impl Memory {
    /// Metal readback buffers own a fresh share mapping. Other committed
    /// resources use the title allocator, or zeroed runtime memory if absent.
    fn for_resource(info: AllocationInfo, heap_kind: u32, _dimension: u32) -> Result<Memory, HRESULT> {
        #[cfg(windows)]
        if let Some(memory) = Self::shared_readback(info, _dimension, heap_kind) {
            return Ok(memory);
        }
        let Some((alloc, free)) = allocator() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            allocation: MemoryAllocation::Title(attributes, free),
        })
    }

    #[cfg(windows)]
    fn shared_readback(info: AllocationInfo, dimension: u32, heap_kind: u32) -> Option<Self> {
        if dimension != BUFFER
            || heap_kind != READBACK_HEAP
            || crate::backend::GpuBackend::from_env() != crate::backend::GpuBackend::Metal
        {
            return None;
        }
        let &(allocate, free) = READBACK_ALLOCATOR.get()?;
        let layout =
            Layout::from_size_align(info.size.try_into().ok()?, info.alignment.try_into().ok()?)
                .ok()?;
        if layout.size() == 0 {
            return None;
        }
        let (ptr, id) = allocate(layout.size(), layout.align())?;
        Some(Self {
            ptr,
            layout,
            allocation: MemoryAllocation::SharedReadback(id, free),
        })
    }

    /// A descriptor heap's memory: from the title's allocator if the runtime
    /// named one and it hands out the heap, else our own zeroed host memory.
    /// Descriptor heaps are CPU-visible, so the title's memory gets cacheable
    /// attributes and the heap's own size and alignment.
    pub(crate) fn for_descriptors(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        let info = AllocationInfo { size, alignment };
        let Some((alloc, free)) = allocator() else {
            return Memory::new(info);
        };
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        let attributes = descriptor_attributes(info);
        let Some(ptr) = NonNull::new(alloc(layout.size(), attributes).cast::<u8>()) else {
            // The title's allocator refused: host memory stands in, as before
            // the allocator was in force.
            return Memory::new(info);
        };
        // SAFETY: the allocator handed out `layout.size()` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        // C70: a descriptor heap's memory is a guest-visible range: the
        // title's CPU handle is this address.
        crate::guest_va::record(
            crate::guest_va::Op::Map,
            ptr.as_ptr() as usize,
            layout.size(),
            crate::guest_va::PAGE_READWRITE,
            "gpu.heap",
        );
        Ok(Memory {
            ptr,
            layout,
            allocation: MemoryAllocation::Title(attributes, free),
        })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    /// Whether the memory came from the title's allocator (rather than the
    /// host fallback).
    pub(crate) fn from_title_allocator(&self) -> bool {
        matches!(self.allocation, MemoryAllocation::Title(..))
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // C70: a heap or resource's memory is a guest-visible range.
        crate::guest_va::record(
            crate::guest_va::Op::Map,
            ptr.as_ptr() as usize,
            layout.size(),
            crate::guest_va::PAGE_READWRITE,
            "gpu.memory",
        );
        Ok(Memory {
            ptr,
            layout,
            allocation: MemoryAllocation::Runtime,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // C70: the range goes at the release, whatever freed it.
        crate::guest_va::record(
            crate::guest_va::Op::Free,
            self.ptr.as_ptr() as usize,
            self.layout.size(),
            0,
            "gpu.memory.free",
        );
        match self.allocation {
            MemoryAllocation::Title(attributes, free) => free(self.ptr.as_ptr().cast(), attributes),
            #[cfg(windows)]
            MemoryAllocation::SharedReadback(id, free) => free(self.ptr, id),
            // SAFETY: allocated in `new` with this layout.
            MemoryAllocation::Runtime => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

/// Where memory this backend created came from: the branch that has to
/// explain a guest range the share table cannot resolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CreatedRangeOrigin {
    /// A D3D12 heap this backend allocated (`CreateHeap`). The memory is
    /// host memory unless a share-backed allocator is installed: the title's
    /// general allocator (`XMemAlloc`) is not a section and does not resolve
    /// (see `register_native_buffer`), so a heap range this table names has
    /// no host-visible backing.
    Heap,
    /// A resource at a guest address the title mapped itself
    /// (`CreatePlacedResourceX` at an address): the backing, if any, is the
    /// title's mapping, not this backend's.
    AtAddress,
}

/// One range of guest memory this backend created, as the range tables keep
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CreatedRange {
    /// First guest byte of the range.
    pub(crate) base: u64,
    /// Range length in bytes.
    pub(crate) len: u64,
    /// Which table and backing class named it.
    pub(crate) origin: CreatedRangeOrigin,
}

/// The resolver branch a refused guest range falls to.
///
/// The native backend's resolver has five places a range can be claimed:
/// the heap table (this module), the title-mapped address table (this
/// module), the `xmem` share table, the loader images and the sections the
/// share resolver owns. The last three live in `victory-hle` (the dependency
/// runs the other way), so a range neither table here covers is reported as
/// the share table's own refusal, `no shared xmem range`; the loader image
/// and section tables are that resolver's internal branches. The point of
/// this enum is that a range inside memory *this* backend created is never
/// silently indistinguishable from one the share table never knew.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeRefusalBranch {
    /// The heap table: this process created the heap, and the range's
    /// backing is not host-visible.
    Heap(CreatedRange),
    /// The title-mapped address table: the title created the memory.
    AtAddress(CreatedRange),
    /// No table here covers the range: the share resolver's tables rejected
    /// it and the refusal keeps the share resolver's name.
    ShareTable,
}

impl RangeRefusalBranch {
    /// The branch's name, for a log line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Heap(_) => "heap_table",
            Self::AtAddress(_) => "title_address_table",
            Self::ShareTable => "xmem_share_table",
        }
    }

    /// The refusal this branch gives a range it cannot back.
    ///
    /// `None` keeps the share resolver's own error, which is already named
    /// (`no shared xmem range` or `the range's section has no host-visible
    /// backing`). A heap or title-mapped address this backend created gets
    /// its own name, so the two are never conflated.
    pub(crate) fn refusal(self) -> Option<&'static str> {
        match self {
            Self::Heap(_) => Some("heap has no host-visible backing"),
            Self::AtAddress(_) => Some("title-mapped address has no host-visible backing"),
            Self::ShareTable => None,
        }
    }

    /// The range this branch named, when it is one of this backend's tables.
    pub(crate) fn range(self) -> Option<CreatedRange> {
        match self {
            Self::Heap(range) | Self::AtAddress(range) => Some(range),
            Self::ShareTable => None,
        }
    }
}

/// The most heap and title-address ranges the tables keep; a boot creates a
/// few hundred. Oldest entries are dropped first, so the tables stay bounded
/// rather than growing with a long run.
const MAX_CREATED_RANGES: usize = 4096;

/// Guest ranges this backend created: heaps (`CreateHeap`) and resources at
/// title-mapped addresses. Guarded by one lock; lookups are a linear scan of
/// a small table.
static CREATED_RANGES: std::sync::Mutex<Vec<CreatedRange>> = std::sync::Mutex::new(Vec::new());

/// Records a range this backend created, replacing an entry at the same base.
fn note_created_range(range: CreatedRange) {
    let mut ranges = CREATED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = ranges.iter_mut().find(|held| held.base == range.base) {
        *slot = range;
        return;
    }
    if ranges.len() >= MAX_CREATED_RANGES {
        // A title address is streaming and may churn; a heap is the long-lived
        // table a vertex or index refusal needs, so give up the oldest title
        // address first.
        let index = ranges
            .iter()
            .position(|held| held.origin == CreatedRangeOrigin::AtAddress)
            .unwrap_or(0);
        ranges.remove(index);
    }
    ranges.push(range);
}

/// Drops a range when its heap or resource goes, so a reused address is not
/// reported as the old backing.
fn forget_created_range(base: u64) {
    CREATED_RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|held| held.base != base);
}

/// The branch that names a guest range starting at `address`: a heap this
/// backend created, a title-mapped address it created a resource at, or the
/// share table (which owns the loader image and section branches). The
/// branch is chosen by where the range starts, so a buffer's first byte names
/// the heap that owns it.
pub(crate) fn guest_range_branch(address: u64, _len: u64) -> RangeRefusalBranch {
    let ranges = CREATED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(range) = ranges.iter().rev().find(|held| {
        held.len != 0 && address >= held.base && address < held.base.saturating_add(held.len)
    }) else {
        return RangeRefusalBranch::ShareTable;
    };
    match range.origin {
        CreatedRangeOrigin::Heap => RangeRefusalBranch::Heap(*range),
        CreatedRangeOrigin::AtAddress => RangeRefusalBranch::AtAddress(*range),
    }
}

/// Empties the range tables: tests start each case from a known state.
#[cfg(test)]
pub(crate) fn clear_created_ranges_for_test() {
    CREATED_RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Records a synthetic range for another module's tests (the queue's resolver
/// wrapper), which cannot create a real heap without a device.
#[cfg(test)]
pub(crate) fn note_created_range_for_test(base: u64, len: u64, origin: CreatedRangeOrigin) {
    note_created_range(CreatedRange { base, len, origin });
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

impl Drop for Heap {
    fn drop(&mut self) {
        forget_created_range(self.memory.address());
    }
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::ResourceCreate);
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    // Heap memory is the host's, as before: the title's general allocator
    // (`XMemAlloc`) is not a share-backed section either (the Boot #15b log
    // shows committed resources allocated through it still refused as
    // `no shared xmem range`), so switching the source here would move a
    // heap without making it resolvable. The range is registered instead, so
    // a refused bind in it is named (`heap has no host-visible backing`)
    // rather than reading as an `xmem` miss.
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let base = memory.address();
    note_created_range(CreatedRange {
        base,
        len: desc.size,
        origin: CreatedRangeOrigin::Heap,
    });
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        base = format_args!("{base:#x}"),
        "heap"
    );
    // The refusal census and the named heap branch live in the queue module;
    // wrap the installed resolver once so a bind in this heap is named.
    #[cfg(any(windows, test, target_os = "macos"))]
    crate::native_metal::queue::install_created_range_resolver();
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

/// The resource creation path and D3D12 heap type, captured while the
/// resource object still owns its backing.
#[cfg(windows)]
fn resource_backing_provenance(resource: &Resource) -> (&'static str, u32) {
    let origin = match &resource.backing {
        Backing::Committed(memory) => match memory.allocation {
            MemoryAllocation::Title(..) => "committed-xmem-allocator",
            MemoryAllocation::Runtime => "committed-runtime-allocator",
            MemoryAllocation::SharedReadback(..) => "committed-shared-readback",
        },
        Backing::Placed { .. } => "placed-heap",
        Backing::Address(_) => "placed-address",
    };
    (origin, resource.heap.kind)
}

#[cfg(windows)]
pub(crate) fn backing_provenance(this: This) -> (&'static str, u32) {
    resource_backing_provenance(resource(this))
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007), made on first use
    /// ([`Resource::host`]); buffers do not yet. `None`: not made (yet, or
    /// given up by [`evict`]); `Some(None)`: the host refused it.
    #[cfg(windows)]
    host: std::sync::Mutex<Option<Option<std::sync::Arc<HostTexture>>>>,
    /// The creation's initial state and clear value, for the host texture.
    #[cfg(windows)]
    made_with: (u32, Option<[u32; 5]>),
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
///
/// One per texture memory (decision 0007, "One host texture per texture
/// memory"): title textures at the same address with the same shape and
/// element size share it, each viewing it in its own format.
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// Formats views may take besides the texture's own family: the host
    /// took them as castable formats when it made the texture.
    pub(crate) castable: Vec<u32>,
    /// A host copy or resolve wrote it: its contents are the host's, not
    /// title memory's (`crate::texture`).
    pub(crate) host_written: std::sync::atomic::AtomicBool,
    /// A list moved it to a GPU write state (render target, depth write,
    /// unordered access): its flags alone do not say so, since a memory's
    /// host texture takes the uses of every title texture there. Never
    /// cleared: a texture the GPU wrote once is never given up, even if the
    /// title later overwrites it from memory.
    gpu_written: std::sync::atomic::AtomicBool,
    /// A heap slot views it for unordered access (`VICTORY_EVICT_HEAP_UAV`):
    /// written by the GPU once shaders write through heaps.
    heap_writable: std::sync::atomic::AtomicBool,
    /// Its uploads from title memory (`crate::texture`), made on first use.
    pub(crate) staging: std::sync::Mutex<Option<std::sync::Arc<crate::texture::Staging>>>,
    /// A depth texture's writable twin (`crate::twin`), made with its first
    /// unordered access view; `None` inside if it has none.
    pub(crate) twin: std::sync::OnceLock<Option<crate::twin::Twin>>,
    /// Its resource flags, read when it was made: a desc never changes, and
    /// a draw asks for them per texture it reads or renders to (a `GetDesc`
    /// into the host each time).
    flags: u32,
    /// Bytes it takes on the host GPU.
    bytes: u64,
    /// A list used it (counted once).
    used: std::sync::atomic::AtomicBool,
    /// A shader-visible heap slot viewed it (diagnostics: [`texture_census`]).
    pub(crate) viewed: std::sync::atomic::AtomicBool,
    /// The memory it copies, for title textures fed from it.
    key: Option<MemoryKey>,
    /// Its range in a heap of textures (`crate::placement`), given back
    /// when it goes; `None` for a committed texture.
    placement: Option<crate::placement::Placement>,
    /// When the title last used it: presented frame and milliseconds since
    /// the first stamp ([`HostTexture::stamp`]).
    last: [std::sync::atomic::AtomicU64; 2],
}

#[cfg(windows)]
impl HostTexture {
    /// A host texture made outside the title's resources (twins).
    pub(crate) fn new(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        castable: Vec<u32>,
    ) -> Self {
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = crate::host::host().map_or(0, |h| {
            // SAFETY: a plain query.
            unsafe { h.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes
        });
        TEXTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        TEXTURE_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        HostTexture {
            texture,
            state: state.into(),
            castable,
            host_written: false.into(),
            gpu_written: false.into(),
            heap_writable: false.into(),
            staging: std::sync::Mutex::new(None),
            twin: std::sync::OnceLock::new(),
            flags: desc.Flags.0 as u32,
            bytes,
            used: false.into(),
            viewed: false.into(),
            key: None,
            placement: None,
            last: [crate::queue::presented().into(), now_ms().into()],
        }
    }

    /// Whether its contents come from title memory: the host GPU does not
    /// render to or write it (`crate::texture::title_written`).
    pub(crate) fn title_written(&self) -> bool {
        crate::texture::flags_title_written(self.flags)
    }

    /// `state` without the bits its flags forbid (`crate::host::legal_state`).
    pub(crate) fn legal_state(&self, state: u32) -> u32 {
        crate::host::legal_for(self.flags, state)
    }

    /// The title used it now: a list of the title's names it, or a shader
    /// read a heap slot viewing it (`crate::descriptor::make_read`).
    pub(crate) fn stamp(&self) {
        self.stamp_at(crate::queue::presented(), now_ms());
    }

    /// Used at presented frame `frame`, `ms` milliseconds in.
    fn stamp_at(&self, frame: u64, ms: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.last[0].store(frame, Relaxed);
        self.last[1].store(ms, Relaxed);
    }

    /// When the title last used it: presented frame and milliseconds
    /// (tests).
    #[cfg(test)]
    pub(crate) fn last_used(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.last[0].load(Relaxed), self.last[1].load(Relaxed))
    }

    /// Forgets its uses (tests: a stamp is then seen to happen).
    #[cfg(test)]
    pub(crate) fn unstamp(&self) {
        self.stamp_at(NEVER, 0);
    }

    /// Whether the title used it in this presented frame or the last one
    /// (made then, named by a list of its own, or read through the heap as
    /// the last pass found).
    pub(crate) fn used_recently(&self) -> bool {
        let frame = self.last[0].load(std::sync::atomic::Ordering::Relaxed);
        frame != NEVER && frame.saturating_add(1) >= crate::queue::presented()
    }

    /// A list moves it to `state` (a host state): a write state marks it
    /// written by the GPU, never to be given up.
    pub(crate) fn note_state(&self, state: u32) {
        const RENDER_TARGET_UNORDERED_DEPTH_WRITE: u32 = 0x4 | 0x8 | 0x10;
        if state & RENDER_TARGET_UNORDERED_DEPTH_WRITE != 0 {
            self.gpu_written.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// A heap slot views it for unordered access.
    pub(crate) fn note_heap_writable(&self) {
        self.heap_writable.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// A list uses it: counted the first time (diagnostics of how much of
    /// the host textures' memory the GPU ever touches).
    pub(crate) fn note_used(&self) {
        if !self.used.swap(true, std::sync::atomic::Ordering::Relaxed) {
            USED.fetch_add(self.bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Bytes of host textures some list used (while they live).
#[cfg(windows)]
static USED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host textures alive and the bytes they take (the fps line's companion).
#[cfg(windows)]
static TEXTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(windows)]
static TEXTURE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Title textures that found their memory's host texture made already.
#[cfg(windows)]
static SHARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Bytes the title textures that shared would have taken in host textures
/// of their own.
#[cfg(windows)]
static SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Title textures whose memory's host texture could not take them (more
/// uses, a format it cannot be viewed in): a new one replaced it.
#[cfg(windows)]
static REPLACED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host textures alive, their bytes and the bytes of those lists used,
/// title textures that shared one (and the bytes that saved), those that
/// replaced their memory's.
#[cfg(windows)]
pub(crate) fn texture_counts() -> (u64, u64, u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let shared = (SHARED.load(Relaxed), SAVED.load(Relaxed), REPLACED.load(Relaxed));
    (TEXTURES.load(Relaxed), TEXTURE_BYTES.load(Relaxed), USED.load(Relaxed), shared.0, shared.1, shared.2)
}

/// Bytes of the live host textures of title textures by what wrote them
/// (index 0 the GPU: render target, depth or unordered access; 1 title
/// memory) and how they were reached (0 by lists, 1 only by heap slots, 2
/// neither).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_census() -> [[u64; 3]; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut bytes = [[0; 3]; 2];
    let map = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    for t in map.iter().flat_map(|m| m.values()).filter_map(std::sync::Weak::upgrade) {
        let gpu = usize::from(!t.title_written());
        let reach = if t.used.load(Relaxed) { 0 } else if t.viewed.load(Relaxed) { 1 } else { 2 };
        bytes[1 - gpu][reach] += t.bytes;
    }
    bytes
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        if let Some(p) = self.placement.take() {
            crate::placement::free(self.texture.clone(), p);
        }
        TEXTURES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        TEXTURE_BYTES.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
        if *self.used.get_mut() {
            USED.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            use windows::core::Interface;
            life::note(self.texture.as_raw() as usize, life::LET_GO, 0, life::holders(&self.texture));
        }
    }
}

/// Diagnostics: the last events in host textures' lives, for
/// device-removed reports that find a fault inside a freed one (host
/// textures are named with their address, `@0x...`).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) mod life {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// The title released the resource the texture copies.
    pub(crate) const RELEASED: u8 = 1;
    /// A view heap slot (the value) stopped viewing it.
    pub(crate) const SLOT: u8 = 2;
    /// The shared host copy (title resource and lists) let go of it.
    pub(crate) const LET_GO: u8 = 3;
    /// A submission started (value: its number; no texture).
    pub(crate) const SUBMITTED: u8 = 4;
    /// That submission's lists have run.
    pub(crate) const RAN: u8 = 5;

    /// (texture, time, kind, value, references left after the event).
    type Event = (usize, std::time::Instant, u8, u64, u32);
    static EVENTS: Mutex<VecDeque<Event>> = Mutex::new(VecDeque::new());
    const KEPT: usize = 1 << 18;

    /// The references `texture` has besides the one about to go.
    pub(crate) fn holders(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u32 {
        use windows::core::Interface;
        // SAFETY: a live COM object; one reference taken and given back.
        unsafe {
            let raw = texture.as_raw();
            let unknown = &*(raw as *const *const windows::core::IUnknown_Vtbl);
            ((**unknown).AddRef)(raw);
            ((**unknown).Release)(raw).saturating_sub(1)
        }
    }

    /// `left`: the texture's references once the event's own is gone.
    pub(crate) fn note(texture: usize, kind: u8, value: u64, left: u32) {
        let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        if events.len() >= KEPT {
            events.pop_front();
        }
        events.push_back((texture, std::time::Instant::now(), kind, value, left));
    }

    /// What happened to the texture named `name` (`...@0x<address>`), with
    /// the submissions around it, times relative to now.
    pub(crate) fn of(name: &str) -> String {
        let Some(at) = name
            .rsplit_once("@0x")
            .and_then(|(_, a)| usize::from_str_radix(a.split(|c: char| !c.is_ascii_hexdigit()).next()?, 16).ok())
        else {
            return String::new();
        };
        let now = std::time::Instant::now();
        let events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut text = Vec::new();
        let mut last_submission = None;
        for &(t, when, kind, value, left) in events.iter() {
            let ago = now.duration_since(when).as_secs_f64() * 1e3;
            match kind {
                SUBMITTED | RAN => last_submission = Some((kind, value, ago)),
                _ if t == at => {
                    if let Some((k, n, a)) = last_submission.take() {
                        let what = if k == SUBMITTED { "started" } else { "ran" };
                        text.push(format!("(submission {n} {what} {a:.1} ms ago)"));
                    }
                    let what = match kind {
                        RELEASED => "the title released its resource".to_owned(),
                        SLOT => format!("view heap slot {value} stopped viewing it"),
                        _ => "the shared host copy let go".to_owned(),
                    };
                    let freed = match (kind, left) {
                        (SLOT, 0) => ", its last holder (freed after the submission running then)",
                        (LET_GO, 0) => ", FREED",
                        _ => "",
                    };
                    text.push(format!("{ago:.1} ms ago {what}{freed}"));
                }
                _ => {}
            }
        }
        if let Some((k, n, a)) = last_submission {
            let what = if k == SUBMITTED { "started" } else { "ran" };
            text.push(format!("(last: submission {n} {what} {a:.1} ms ago)"));
        }
        format!(" [{name}: {}]", text.join("; "))
    }
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let host = resource(this).host()?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one (made on first
/// use). Owned: [`evict`] may give the host texture up meanwhile.
#[cfg(windows)]
pub(crate) fn host_resource(this: This) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    resource(this).host().map(|h| h.texture.clone())
}

/// A title texture's host copy if it is made, without making it: for work
/// that is no use of the title's (uploads of what heap slots view).
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    resource(this).host.lock().unwrap_or_else(|e| e.into_inner()).clone().flatten()
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    resource(this).host()
}

/// The host description of a title texture: the same, without the
/// console's layout and flags, in a format the host takes for its use.
#[cfg(windows)]
fn host_desc(desc: &ResourceDesc) -> Option<ResourceDesc> {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; Grand Theft Auto VI's shadow maps and material depth ask
    // for it): unordered views of such a texture write its twin
    // (`crate::twin`).
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    Some(d)
}

const DEPTH: u32 = 2;
#[cfg(windows)]
const UNORDERED: u32 = 4;
/// Render target, depth, unordered access: what a host texture allows.
#[cfg(windows)]
const USES: u32 = 0x7;

/// What a texture memory is, for the one host texture it gets: its address
/// and shape (the console's layout resolved, mips counted, and the bytes
/// and texels of an element), and whether it is a depth texture (which
/// cannot share with colour ones on the host).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MemoryKey {
    address: u64,
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u32,
    samples: u32,
    swizzle: u32,
    element: (u64, u64),
    depth: bool,
}

/// The texture memory `desc` describes at `address`; `None` for buffers
/// and formats without a known element.
pub(crate) fn memory_key(address: u64, desc: &ResourceDesc) -> Option<MemoryKey> {
    if desc.dimension == BUFFER {
        return None;
    }
    Some(MemoryKey {
        address,
        dimension: desc.dimension,
        width: desc.width,
        height: desc.height,
        depth_or_array: desc.depth_or_array_size,
        mips: mip_count(desc),
        samples: desc.sample_count.max(1),
        swizzle: texture_layout(desc).map_or(desc.layout, |t| t.planes[0].layout.desc.swizzle.0),
        element: element(desc.format)?,
        depth: desc.flags & DEPTH != 0,
    })
}

/// The formats a host texture of `format` is made castable to: every
/// format of the same element (bytes and block texels), as the host's
/// format list casting allows (uncompressed among uncompressed, block
/// formats among block formats of the same block size), but depth ones
/// (refused in lists on the RX 6700 XT and WARP alike), typeless ones (no
/// view takes them) and R10G10B10_XR_BIAS_A2_UNORM (D3DMetal has no Metal
/// format for it and refuses every list that names it), nor the packed
/// R8G8_B8G8_UNORM and G8R8_G8B8_UNORM (refused the same way).
pub(crate) fn castable(format: u32) -> Vec<u32> {
    const DEPTH_FAMILIES: [u32; 10] = [19, 20, 21, 22, 40, 44, 45, 46, 47, 55];
    const XR_BIAS: u32 = 89;
    // R8G8_B8G8_UNORM and G8R8_G8B8_UNORM: D3DMetal refuses any list that
    // names them, as it does XR_BIAS, so no 2-byte texture took castable
    // formats on a Mac (VIctory-macOS issue #15).
    const PACKED_PAIRS: [u32; 2] = [68, 69];
    let Some(e) = element(format) else {
        return Vec::new();
    };
    (1..=115)
        .filter(|&f| f != format && element(f) == Some(e) && !DEPTH_FAMILIES.contains(&f))
        .filter(|&f| f != XR_BIAS && !PACKED_PAIRS.contains(&f))
        .filter(|&f| !(family(f) == f && family(f + 1) == f))
        .collect()
}

/// Live host textures by texture memory: title textures (resource objects
/// and placed views) of one memory share one.
#[cfg(windows)]
static MEMORY: std::sync::Mutex<
    Option<std::collections::HashMap<MemoryKey, std::sync::Weak<HostTexture>>>,
> = std::sync::Mutex::new(None);

/// The host texture of the memory at `address` that `desc` describes: the
/// live one if it takes `desc` (its uses, a format it can be viewed in),
/// else a new one, which becomes the memory's.
#[cfg(windows)]
fn shared_texture(
    address: u64,
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<std::sync::Arc<HostTexture>> {
    let d = host_desc(desc)?;
    let key = memory_key(address, desc);
    let mut map = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(Default::default);
    let live = key.and_then(|k| map.get(&k)?.upgrade());
    if let Some(t) = &live
        && takes(t, &d)
    {
        SHARED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(host) = crate::host::host() {
            // The live texture's own description: `d` may ask for uses its
            // format does not take on this host (unordered access on
            // B5G5R5A1 on NVIDIA), which the query rejects by removing the
            // device. SAFETY: plain queries on a live resource.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[t.texture.GetDesc()]) };
            SAVED.fetch_add(info.SizeInBytes, std::sync::atomic::Ordering::Relaxed);
        }
        return live;
    }
    // Host textures are made on first use, in any order: the new one takes
    // the uses of every title texture of the memory, so none replaces it.
    let mut d = d;
    if let Some(k) = key {
        let at = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
        for r in at.get(&address).into_iter().flatten().map(|&r| resource(r as This)) {
            if memory_key(address, &r.desc) == Some(k) {
                d.flags |= host_desc(&r.desc).map_or(0, |h| h.flags & USES);
            }
        }
    }
    // shortcut: title textures of a replaced host texture keep it (placed
    // views move to the new one, `texture_at`); copies (`alias_source`)
    // bridge the two where the shapes allow.
    let mut t = make_texture(&d, state, clear)?;
    t.key = key;
    let t = std::sync::Arc::new(t);
    if let Some(k) = key {
        remade(&k);
        if live.is_some() {
            REPLACED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::debug!(?k, "a texture memory's host texture replaced by one with more uses or another format");
        }
        if map.len().is_power_of_two() {
            map.retain(|_, w| w.strong_count() > 0);
        }
        map.insert(k, std::sync::Arc::downgrade(&t));
    }
    Some(t)
}

/// Whether host texture `t` takes a title texture of host description
/// `d` at its memory: its uses, and a view format of its family or
/// castable list.
#[cfg(windows)]
fn takes(t: &HostTexture, d: &ResourceDesc) -> bool {
    // SAFETY: a live resource.
    let td = unsafe { t.texture.GetDesc() };
    let (flags, own) = (td.Flags.0 as u32, td.Format.0 as u32);
    d.flags & USES & !flags == 0
        && (family(d.format) == family(own)
            || t.castable.iter().any(|&c| family(c) == family(d.format)))
}

/// Whether `this`'s host texture is still its memory's (not replaced by one
/// with more uses).
#[cfg(windows)]
fn current(this: This) -> bool {
    let r = resource(this);
    let made = r.host.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (Some(Some(h)), Some(k)) = (made, memory_key(r.data() as u64, &r.desc)) else {
        return true;
    };
    let map = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|m| m.get(&k)?.upgrade())
        .is_none_or(|live| std::sync::Arc::ptr_eq(&live, &h))
}

/// A host texture of host description `d` in GPU memory, castable to
/// [`castable`]'s formats (colour textures, through the enhanced-barrier
/// creation; it starts in the common state) where the host takes that.
#[cfg(windows)]
fn make_texture(d: &ResourceDesc, state: u32, clear: *const c_void) -> Option<HostTexture> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    let host = crate::host::host()?;
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        value
    });
    let clear_value = clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast::<D3D12_CLEAR_VALUE>());
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    let mut castable_formats = if d.flags & DEPTH == 0 { castable(d.format) } else { Vec::new() };
    let mut initial = crate::host::legal_for(d.flags, crate::host::texture_state(state));
    // In a heap of textures if it fits there (`crate::placement`).
    // SAFETY: the description has the host layout (checked size).
    let plain = unsafe { std::ptr::from_ref(d).cast::<D3D12_RESOURCE_DESC>().read_unaligned() };
    let mut placement = None;
    if clear_value.is_none()
        && crate::placement::fits(&host.device, &plain)
        && let Some((heap, p)) = crate::placement::place(&host.device, &plain)
    {
        let formats: Vec<DXGI_FORMAT> = castable_formats.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
        let made = match host.device.cast::<ID3D12Device10>() {
            Ok(device) if !formats.is_empty() => {
                let desc1 = desc1_of(&plain);
                // SAFETY: a range of the heap for this description; the
                // list of formats lives through the call.
                unsafe {
                    device.CreatePlacedResource2(&heap, p.offset(), &desc1, D3D12_BARRIER_LAYOUT_COMMON, None, Some(&formats), &mut texture)
                }
                .map(|()| 0)
            }
            _ => {
                // SAFETY: as above.
                unsafe {
                    host.device.CreatePlacedResource(&heap, p.offset(), &plain, D3D12_RESOURCE_STATES(initial as i32), None, &mut texture)
                }
                .map(|()| {
                    castable_formats.clear();
                    initial
                })
            }
        };
        match made {
            Ok(state) => {
                initial = state;
                placement = Some(p);
            }
            Err(e) => {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(error = %e, desc = ?d, "a texture not placed in a heap: committed"));
                crate::placement::unplace(p);
                texture = None;
            }
        }
    }
    if texture.is_none()
        && !castable_formats.is_empty()
        && let Ok(device) = host.device.cast::<ID3D12Device10>()
    {
        let desc1 = desc1_of(&plain);
        let formats: Vec<DXGI_FORMAT> = castable_formats.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
        // SAFETY: a host description and our out pointer; the list and the
        // clear value live through the call.
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                clear_value,
                None::<&ID3D12ProtectedResourceSession>,
                Some(&formats),
                &mut texture,
            )
        };
        if let Err(e) = made {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(error = %e, desc = ?d, "the host refuses castable formats: textures of one memory in other formats get their own host texture");
            });
            texture = None;
        } else {
            // The common layout is the common state.
            initial = 0;
        }
    }
    if texture.is_none() {
        castable_formats.clear();
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                std::ptr::from_ref(d).cast(),
                D3D12_RESOURCE_STATES(initial as i32),
                clear_value,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no host texture");
        }
    }
    let texture = texture?;
    crate::host::name(&texture, || {
        // Its address, for the lifetime notes (`life`) of a freed one.
        format!("texture {}x{} f{} flags {:#x} @{:#x}", d.width, d.height, d.format, d.flags, texture.as_raw() as usize)
    });
    let initial = crate::host::legal_state(&texture, initial);
    let mut t = HostTexture::new(texture, initial, castable_formats);
    t.placement = placement;
    Some(t)
}

/// A plain description plus the sampler feedback region (none).
#[cfg(windows)]
fn desc1_of(p: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1 {
    windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1 {
        Dimension: p.Dimension,
        Alignment: p.Alignment,
        Width: p.Width,
        Height: p.Height,
        DepthOrArraySize: p.DepthOrArraySize,
        MipLevels: p.MipLevels,
        Format: p.Format,
        SampleDesc: p.SampleDesc,
        Layout: p.Layout,
        Flags: p.Flags,
        SamplerFeedbackMipRegion: Default::default(),
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// A texture's description as words (the layout of placed views'
/// resource descriptions); `None` for buffers.
pub(crate) fn texture_desc(this: This) -> Option<[u32; 14]> {
    let (_, desc) = texture_memory(this)?;
    let mut words = [0u32; 14];
    // SAFETY: 56 bytes in the description's layout.
    unsafe { words.as_mut_ptr().cast::<ResourceDesc>().write_unaligned(desc) };
    Some(words)
}

/// A texture's format as the title gave it.
pub(crate) fn title_format(this: This) -> Option<u32> {
    (!this.is_null()).then(|| resource(this).desc.format)
}

/// A texture subresource as the wire names it: allocation base, mip level,
/// array slice and the subresource's texel extent.
///
/// D3D12 numbers subresources as `mip + slice * mip_levels` for 1D/2D
/// arrays; a 3D texture has one slice per mip (`mip = index`).
pub(crate) fn texture_subresource(
    this: This,
    index: u32,
) -> Option<(u64, u16, u16, [u32; 3])> {
    let (base, desc) = texture_memory(this)?;
    let mips = u32::from(desc.mip_levels.max(1));
    let (mip, slice) = if desc.dimension == TEXTURE_3D {
        (index, 0)
    } else {
        (index % mips, index / mips)
    };
    if mip >= mips {
        return None;
    }
    let depth_or_array = u32::from(desc.depth_or_array_size.max(1));
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        depth_or_array
    };
    if slice >= slices {
        return None;
    }
    let width = (u32::try_from(desc.width >> mip).ok()?.max(1)).min(u32::MAX);
    let height = (desc.height >> mip).max(1);
    let depth = if desc.dimension == TEXTURE_3D {
        (depth_or_array >> mip).max(1)
    } else {
        1
    };
    Some((
        base as u64,
        u16::try_from(mip).ok()?,
        u16::try_from(slice).ok()?,
        [width, height, depth],
    ))
}

/// A texture's top-level extent, for the native presenter registration.
///
/// This is the one call the presenter makes while installing its surface
/// (`queue` present path), so it also records the surface identity in the
/// bounded [`present_surface_census`]. The side effect is counts only: no
/// content, no title asset and no raw address leaves the census line.
pub(crate) fn texture_extent(this: This) -> Option<(u32, u32)> {
    let (base, desc) = texture_memory(this)?;
    note_present_surface(base as u64, &desc);
    Some((
        u32::try_from(desc.width).ok()?,
        desc.height,
    ))
}

// ---------------------------------------------------------------------------
// Present-surface identity census
// ---------------------------------------------------------------------------
//
// One bounded process-wide answer to "is the texture the guest registered as
// its present surface the same object that draws and copies target?". The
// surface handle is the guest memory base (`texture_memory`) the presenter
// installs; every render-pass attachment and copy destination is compared with
// it. Entries are keyed by that handle and bounded to
// [`PRESENT_SURFACE_MAX`], so a long boot cannot grow the census.

/// Distinct present surfaces the census remembers.
pub(crate) const PRESENT_SURFACE_MAX: usize = 8;

/// Distinct foreign pass/copy targets the census remembers.
pub(crate) const PRESENT_TARGET_MAX: usize = 16;

/// Lines the census emits at most, so a boot log stays bounded.
const PRESENT_CENSUS_MAX_LINES: u64 = 12;

#[derive(Debug, Clone, Copy)]
struct PresentSurfaceFacts {
    handle: u64,
    format: u32,
    width: u64,
    height: u32,
    flags: u32,
    pass_binds: u64,
    copy_writes: u64,
    descriptor_mismatch: bool,
}

impl PresentSurfaceFacts {
    fn matches(&self, desc: &ResourceDesc) -> bool {
        self.format == desc.format
            && self.width == desc.width
            && self.height == desc.height
            && self.flags == desc.flags
    }
}

#[derive(Debug, Default)]
struct PresentSurfaceCensus {
    surfaces: Vec<PresentSurfaceFacts>,
    /// Distinct attachment handles that are not the present surface.
    pass_targets_not_surface: Vec<u64>,
    /// Distinct copy/upload destinations that are not the present surface.
    copy_targets_not_surface: Vec<u64>,
    registered_twice: u64,
    descriptor_mismatch: u64,
    dropped_surfaces: u64,
    emitted: u64,
}

static PRESENT_SURFACE_CENSUS: std::sync::OnceLock<std::sync::Mutex<PresentSurfaceCensus>> =
    std::sync::OnceLock::new();

fn present_surface_census() -> &'static std::sync::Mutex<PresentSurfaceCensus> {
    PRESENT_SURFACE_CENSUS.get_or_init(|| std::sync::Mutex::new(PresentSurfaceCensus::default()))
}

/// The DXGI usage class of a texture, named rather than numbered.
fn usage_class(flags: u32) -> &'static str {
    if flags & 0x1 != 0 {
        "color"
    } else if flags & 0x2 != 0 {
        "depth"
    } else if flags & 0x4 != 0 {
        "storage"
    } else {
        "sampled"
    }
}

/// Formats one census snapshot as a stable `present_surface_census=...` line.
fn present_surface_census_line_locked(census: &PresentSurfaceCensus) -> String {
    let targeted_by_pass = census
        .surfaces
        .iter()
        .filter(|surface| surface.pass_binds > 0)
        .count();
    let targeted_by_copy = census
        .surfaces
        .iter()
        .filter(|surface| surface.copy_writes > 0)
        .count();
    let mut words = String::new();
    for (index, surface) in census.surfaces.iter().enumerate() {
        words.push_str(&format!(
            " surface{index}={}x{}:fmt{}:{}:pass{}:copy{}",
            surface.width,
            surface.height,
            surface.format,
            usage_class(surface.flags),
            u8::from(surface.pass_binds > 0),
            u8::from(surface.copy_writes > 0),
        ));
    }
    format!(
        "present_surface_census=surfaces={} targeted_by_pass={} targeted_by_copy={} \
         registered_twice={} descriptor_mismatch={} pass_targets_not_surface={} \
         copy_targets_not_surface={} dropped_surfaces={}{}",
        census.surfaces.len(),
        targeted_by_pass,
        targeted_by_copy,
        census.registered_twice,
        census.descriptor_mismatch,
        census.pass_targets_not_surface.len(),
        census.copy_targets_not_surface.len(),
        census.dropped_surfaces,
        words,
    )
}

/// The census as one stable `present_surface_census=...` line (counts only).
pub(crate) fn present_surface_census_line() -> String {
    let census = present_surface_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    present_surface_census_line_locked(&census)
}

/// Emits the census at most [`PRESENT_CENSUS_MAX_LINES`] times per process.
fn emit_present_surface_census(census: &mut PresentSurfaceCensus) {
    if census.emitted >= PRESENT_CENSUS_MAX_LINES {
        return;
    }
    census.emitted = census.emitted.saturating_add(1);
    tracing::info!("{}", present_surface_census_line_locked(census));
}

/// Records the texture the presenter installed as its surface.
pub(crate) fn note_present_surface(handle: u64, desc: &ResourceDesc) {
    if handle == 0 {
        return;
    }
    let mut census = present_surface_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match census
        .surfaces
        .iter()
        .position(|surface| surface.handle == handle)
    {
        Some(index) => {
            let first_mismatch = {
                let surface = &mut census.surfaces[index];
                let changed = !surface.matches(desc);
                let first_mismatch = changed && !surface.descriptor_mismatch;
                if changed {
                    surface.descriptor_mismatch = true;
                    surface.format = desc.format;
                    surface.width = desc.width;
                    surface.height = desc.height;
                    surface.flags = desc.flags;
                }
                first_mismatch
            };
            census.registered_twice = census.registered_twice.saturating_add(1);
            if first_mismatch {
                census.descriptor_mismatch = census.descriptor_mismatch.saturating_add(1);
            }
        }
        None => {
            if census.surfaces.len() >= PRESENT_SURFACE_MAX {
                census.dropped_surfaces = census.dropped_surfaces.saturating_add(1);
                return;
            }
            census.surfaces.push(PresentSurfaceFacts {
                handle,
                format: desc.format,
                width: desc.width,
                height: desc.height,
                flags: desc.flags,
                pass_binds: 0,
                copy_writes: 0,
                descriptor_mismatch: false,
            });
        }
    }
    // The composition census needs the surface's shape to recognise the
    // allocations a pass may legitimately hand off to. It takes its own lock;
    // nothing takes the composition lock before this one.
    note_composition_surface(handle, desc);
    // A surface registration always prints its descriptor, even when the
    // foreign-target line budget is already spent.
    tracing::info!("{}", present_surface_census_line_locked(&census));
}

fn note_surface_descriptor_mismatch(census: &mut PresentSurfaceCensus) {
    census.descriptor_mismatch = census.descriptor_mismatch.saturating_add(1);
}

/// Records one texture bound as a render-pass attachment.
pub(crate) fn note_pass_attachment(handle: u64, desc: &ResourceDesc) {
    if handle == 0 {
        return;
    }
    let mut census = present_surface_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut known = false;
    let mut mismatch = false;
    if let Some(surface) = census
        .surfaces
        .iter_mut()
        .find(|surface| surface.handle == handle)
    {
        known = true;
        surface.pass_binds = surface.pass_binds.saturating_add(1);
        if !surface.matches(desc) && !surface.descriptor_mismatch {
            surface.descriptor_mismatch = true;
            mismatch = true;
        }
    }
    if mismatch {
        note_surface_descriptor_mismatch(&mut census);
    }
    if !known {
        if census.pass_targets_not_surface.contains(&handle) {
            return;
        }
        if census.pass_targets_not_surface.len() < PRESENT_TARGET_MAX {
            census.pass_targets_not_surface.push(handle);
        }
    }
    emit_present_surface_census(&mut census);
}

/// Counts bytes the `DStorage` seam finished decompressing into guest memory,
/// for the guest command census (`dstorage_completed_bytes`).
///
/// The decompressor is `crate::native_metal`'s peer in `victory-hle`
/// (`modules::dstorage`), which calls this at each completed request. The
/// counter is cumulative for the boot, one relaxed add per completion, and is
/// published by [`crate::list`]'s census line together with the copies and the
/// CPU-written texture ranges those bytes later need.
pub fn note_dstorage_completed_bytes(bytes: u64) {
    crate::list::census::note_dstorage_completed_bytes(bytes);
}

/// Records one texture written as a copy or upload destination.
pub(crate) fn note_copy_destination(handle: u64) {
    if handle == 0 {
        return;
    }
    let mut census = present_surface_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match census
        .surfaces
        .iter()
        .position(|surface| surface.handle == handle)
    {
        Some(index) => {
            let surface = &mut census.surfaces[index];
            surface.copy_writes = surface.copy_writes.saturating_add(1);
        }
        None => {
            if census.copy_targets_not_surface.contains(&handle) {
                return;
            }
            if census.copy_targets_not_surface.len() < PRESENT_TARGET_MAX {
                census.copy_targets_not_surface.push(handle);
            }
        }
    }
    emit_present_surface_census(&mut census);
}

/// Clears the present-surface census (tests).
#[cfg(test)]
pub(crate) fn reset_present_surface_census() {
    if let Ok(mut census) = present_surface_census().lock() {
        *census = PresentSurfaceCensus::default();
    }
}

// ---------------------------------------------------------------------------
// Composition-target census
// ---------------------------------------------------------------------------
//
// Boot #32 proved the presenter freezes its surface at the first presented
// plane's allocation while the title keeps drawing into other 4K colour
// allocations of the same descriptor. The title issues no copy at all
// (`copy_targets_not_surface=0`), so the handoff can only be pass-target
// identity: the presenter must present the allocation the last colour pass
// actually targeted. This census answers that question with counts only.

/// Colour targets the composition census remembers (a rotation set is small).
pub(crate) const COMPOSITION_TARGET_MAX: usize = 16;

/// Lines the composition census emits at most, so a boot log stays bounded.
const COMPOSITION_CENSUS_MAX_LINES: u64 = 12;

/// Formats a present target can carry with four 8-bit or 16-bit channels.
fn composition_format_bytes(format: u32) -> Option<u8> {
    match format {
        // DXGI_FORMAT_R8G8B8A8_UNORM / B8G8R8A8_UNORM
        28 | 87 => Some(4),
        // DXGI_FORMAT_R16G16B16A16_FLOAT / R16G16B16A16_UNORM
        10 | 11 => Some(8),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct CompositionTarget {
    handle: u64,
    format: u32,
    width: u64,
    height: u32,
    sequence: u64,
}

#[derive(Debug, Default)]
struct CompositionCensus {
    /// The descriptor the presenter registered as its surface.
    surface: Option<(u64, u32, u64, u32)>,
    targets: Vec<CompositionTarget>,
    sequence: u64,
    dropped: u64,
    emitted: u64,
}

static COMPOSITION_CENSUS: std::sync::OnceLock<std::sync::Mutex<CompositionCensus>> =
    std::sync::OnceLock::new();

fn composition_census() -> &'static std::sync::Mutex<CompositionCensus> {
    COMPOSITION_CENSUS.get_or_init(|| std::sync::Mutex::new(CompositionCensus::default()))
}

/// The allocation the last colour pass targeted that can be presented.
///
/// Only a target whose extent and four-channel format family match the
/// registered surface is eligible, so a shadow map, a depth target or an
/// effect buffer of another shape is never chosen.
fn latest_composition_target_locked(census: &CompositionCensus) -> Option<u64> {
    let (_, surface_format, width, height) = census.surface?;
    let bytes = composition_format_bytes(surface_format)?;
    census
        .targets
        .iter()
        .filter(|target| {
            target.width == width
                && target.height == height
                && composition_format_bytes(target.format) == Some(bytes)
        })
        .max_by_key(|target| target.sequence)
        .map(|target| target.handle)
}

/// Formats the composition census as one stable `composition_census=...` line.
///
/// `selected` is the allocation a pass-target handoff would present. When it is
/// the surface handle itself the title composes by passing-target identity at
/// the moment of the bind; when it differs, the draw target is the frame and
/// the frozen surface is not.
fn composition_census_line_locked(census: &CompositionCensus) -> String {
    let surface = census
        .surface
        .map(|(handle, format, width, height)| {
            format!("surface={handle:#x}:{width}x{height}:fmt{format}")
        })
        .unwrap_or_else(|| "surface=none".to_string());
    let selected = latest_composition_target_locked(census)
        .map(|handle| format!("{handle:#x}"))
        .unwrap_or_else(|| "none".to_string());
    let selected_is_surface = census
        .surface
        .zip(latest_composition_target_locked(census))
        .is_some_and(|((handle, ..), target)| handle == target);
    format!(
        "composition_census={surface} targets={} dropped={} selected={selected} \
         selected_is_surface={}",
        census.targets.len(),
        census.dropped,
        u8::from(selected_is_surface),
    )
}

/// The census as one stable `composition_census=...` line (counts only).
#[allow(dead_code)]
pub(crate) fn composition_census_line() -> String {
    let census = composition_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    composition_census_line_locked(&census)
}

fn emit_composition_census(census: &mut CompositionCensus) {
    if census.emitted >= COMPOSITION_CENSUS_MAX_LINES {
        return;
    }
    census.emitted = census.emitted.saturating_add(1);
    tracing::info!("{}", composition_census_line_locked(census));
}

/// Remembers the descriptor of the surface the presenter installed.
///
/// Called from [`note_present_surface`]; the presenter's auto-install path
/// seeds it from the first presented plane.
fn note_composition_surface(handle: u64, desc: &ResourceDesc) {
    if handle == 0 {
        return;
    }
    let mut census = composition_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if census.surface.is_none() {
        census.surface = Some((handle, desc.format, desc.width, desc.height));
        emit_composition_census(&mut census);
    }
}

/// Records one colour render-pass attachment as a candidate composition target.
///
/// Only the last bind of each allocation matters, so a handle keeps one row and
/// its sequence advances. The record is bounded; a title with an unbounded set
/// of 4K targets keeps the first [`COMPOSITION_TARGET_MAX`] and counts drops.
pub(crate) fn note_colour_target(handle: u64, desc: &ResourceDesc) {
    if handle == 0 {
        return;
    }
    let mut census = composition_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    census.sequence = census.sequence.saturating_add(1);
    let sequence = census.sequence;
    if let Some(target) = census
        .targets
        .iter_mut()
        .find(|target| target.handle == handle)
    {
        target.format = desc.format;
        target.width = desc.width;
        target.height = desc.height;
        target.sequence = sequence;
    } else if census.targets.len() < COMPOSITION_TARGET_MAX {
        census.targets.push(CompositionTarget {
            handle,
            format: desc.format,
            width: desc.width,
            height: desc.height,
            sequence,
        });
    } else {
        census.dropped = census.dropped.saturating_add(1);
    }
    emit_composition_census(&mut census);
}

/// The allocation the last colour pass targeted that can be presented.
///
/// Returns `None` until the presenter has registered a surface and a matching
/// colour pass has run. The presenter's per-frame rebind uses this selection.
pub(crate) fn latest_composition_target() -> Option<u64> {
    let census = composition_census()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    latest_composition_target_locked(&census)
}

/// Clears the composition census (tests).
#[cfg(test)]
pub(crate) fn reset_composition_census() {
    if let Ok(mut census) = composition_census().lock() {
        *census = CompositionCensus::default();
    }
}

// ---------------------------------------------------------------------------
// Present composition rebind counters
// ---------------------------------------------------------------------------
//
// Counts of the presenter's per-frame decision to show the freshly drawn
// allocation. Every outcome is named; nothing here changes pixels, copies or
// the installed extent/format.

static COMPOSITION_REBIND_ATTEMPTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static COMPOSITION_REBIND_ACCEPTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static COMPOSITION_REBIND_REFUSED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static COMPOSITION_REBIND_FROZEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static COMPOSITION_TARGET_ABSENT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// One snapshot of the present composition rebind counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CompositionRebindCounts {
    /// Targets whose registration the presenter attempted.
    pub attempts: u64,
    /// Registrations the host accepted; the presenter followed that target.
    pub accepted: u64,
    /// Registrations the host refused (or a bounded/unknown target).
    pub refused: u64,
    /// Frames that kept the frozen surface after a refusal.
    pub frozen: u64,
    /// Frames with no selected composition target at all.
    pub absent: u64,
}

/// Counts one rebind attempt, before the host is asked.
pub(crate) fn note_composition_rebind_attempt() {
    COMPOSITION_REBIND_ATTEMPTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Counts a rebind the host accepted.
pub(crate) fn note_composition_rebind_accepted() {
    COMPOSITION_REBIND_ACCEPTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Counts a rebind the host refused (or a rotation set past its bound).
pub(crate) fn note_composition_rebind_refused() {
    COMPOSITION_REBIND_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Counts one presented frame that kept the frozen surface after a refusal.
pub(crate) fn note_composition_rebind_frozen() {
    COMPOSITION_REBIND_FROZEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Counts one frame whose present found no selected composition target.
pub(crate) fn note_composition_target_absent() {
    COMPOSITION_TARGET_ABSENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The present composition rebind counters.
pub(crate) fn composition_rebind_counts() -> CompositionRebindCounts {
    let load = |counter: &std::sync::atomic::AtomicU64| {
        counter.load(std::sync::atomic::Ordering::Relaxed)
    };
    CompositionRebindCounts {
        attempts: load(&COMPOSITION_REBIND_ATTEMPTS),
        accepted: load(&COMPOSITION_REBIND_ACCEPTED),
        refused: load(&COMPOSITION_REBIND_REFUSED),
        frozen: load(&COMPOSITION_REBIND_FROZEN),
        absent: load(&COMPOSITION_TARGET_ABSENT),
    }
}

/// The rebind counters as one stable line naming each counter exactly.
pub(crate) fn composition_rebind_line() -> String {
    let counts = composition_rebind_counts();
    format!(
        "composition_rebind_attempts={} composition_rebind_accepted={} \
         composition_rebind_refused={} composition_rebind_frozen={} \
         composition_target_absent={}",
        counts.attempts, counts.accepted, counts.refused, counts.frozen, counts.absent,
    )
}

/// Clears the rebind counters (tests).
#[cfg(test)]
pub(crate) fn reset_composition_rebind_for_test() {
    for counter in [
        &COMPOSITION_REBIND_ATTEMPTS,
        &COMPOSITION_REBIND_ACCEPTED,
        &COMPOSITION_REBIND_REFUSED,
        &COMPOSITION_REBIND_FROZEN,
        &COMPOSITION_TARGET_ABSENT,
    ] {
        counter.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The resource-shape fields a whole-resource `CopyResource` must compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureCopyLayout {
    /// `D3D12_RESOURCE_DIMENSION`.
    pub dimension: u32,
    /// `DXGI_FORMAT`.
    pub format: u32,
    /// Top-level width in texels.
    pub width: u64,
    /// Top-level height in texels.
    pub height: u32,
    /// Array layers, or depth for a 3D texture.
    pub depth_or_array_size: u16,
    /// Mip levels.
    pub mip_levels: u16,
    /// Sample count.
    pub sample_count: u32,
    /// Mips times array slices (mips only for a 3D texture): the number of
    /// subresources a whole-resource copy must move.
    pub subresources: u32,
}

/// Reads [`TextureCopyLayout`] for a texture, or `None` for a buffer.
pub(crate) fn texture_copy_layout(this: This) -> Option<TextureCopyLayout> {
    let (_, desc) = texture_memory(this)?;
    let mips = u32::from(desc.mip_levels.max(1));
    let subresources = if desc.dimension == TEXTURE_3D {
        mips
    } else {
        mips.saturating_mul(u32::from(desc.depth_or_array_size.max(1)))
    };
    Some(TextureCopyLayout {
        dimension: desc.dimension,
        format: desc.format,
        width: desc.width,
        height: desc.height,
        depth_or_array_size: desc.depth_or_array_size,
        mip_levels: desc.mip_levels,
        sample_count: desc.sample_count.max(1),
        subresources,
    })
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    /// Its host texture, made the first time it is asked for: a list uses
    /// the texture, a heap slot views it, a copy or upload reaches it. Most
    /// of the title's textures are never used (decision 0007, "Host
    /// textures made on first use").
    #[cfg(windows)]
    fn host(&self) -> Option<std::sync::Arc<HostTexture>> {
        if let Some(made) = self.host.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return made;
        }
        // Made without the lock held (`shared_texture` takes the memory
        // maps, which `evict` holds while it takes this lock).
        let (state, clear) = self.made_with;
        let clear = clear.as_ref().map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast());
        let made = shared_texture(self.data() as u64, &self.desc, state, clear);
        // A texture made meanwhile by another thread is the memory's too.
        self.host.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(made).clone()
    }

    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

/// Whether `p` points at one of our resource objects: its first word, read
/// without faulting, is the resource method table.
#[cfg(windows)]
pub(crate) fn is_resource(p: This) -> bool {
    let mut word = [0u8; 8];
    !p.is_null()
        && crate::host::read_into(p.cast(), &mut word)
        && usize::from_le_bytes(word) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

/// A title texture's host texture if it is made.
#[cfg(windows)]
fn made(r: &Resource) -> Option<std::sync::Arc<HostTexture>> {
    r.host.lock().unwrap_or_else(|e| e.into_inner()).clone().flatten()
}

/// Milliseconds since the first call: host textures' use stamps.
#[cfg(windows)]
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// A host texture fed from title memory that the title has not used for
/// this long (and this many presented frames) is given up ([`evict`]).
/// Two minutes: of the textures given up after 20 s, nine in ten were
/// read again within a minute (run evict4).
#[cfg(windows)]
pub(crate) const IDLE_MS: u64 = 120_000;
/// Frames as well as time: in slow runs (seconds a frame) 20 s alone cycled
/// the textures of a cutscene's alternating shots (run evict2), and 30
/// frames gave up what the menus and loading made (at 30 fps) before the
/// world read it (run evict3). At 30 fps the idle time decides; slower, the
/// card's budget does.
#[cfg(windows)]
pub(crate) const IDLE_FRAMES: u64 = 300;
/// A use stamp's frame for "never" (tests).
#[cfg(windows)]
const NEVER: u64 = u64::MAX;
/// Past this share of the card's memory budget, host textures fed from
/// title memory are given up least recently used first, until the card's
/// use is back under [`BUDGET_LOW`].
#[cfg(windows)]
const BUDGET_HIGH: f64 = 0.90;
#[cfg(windows)]
const BUDGET_LOW: f64 = 0.85;
/// A texture made again within this many frames of being given up counts
/// as remade soon ([`EVICTIONS`]): too eager an [`IDLE_MS`].
#[cfg(windows)]
pub(crate) const SOON_FRAMES: u64 = 10;

/// Host textures given up, their bytes, those made again since, and those
/// made again within [`SOON_FRAMES`].
#[cfg(windows)]
pub(crate) static EVICTIONS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Memories whose host texture was given up, with the frame it was.
#[cfg(windows)]
static GIVEN_UP: std::sync::Mutex<Option<std::collections::HashMap<MemoryKey, u64>>> = std::sync::Mutex::new(None);

/// A host texture is made for memory `k`: counted if it had been given up.
#[cfg(windows)]
fn remade(k: &MemoryKey) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut given = GIVEN_UP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(at) = given.as_mut().and_then(|g| g.remove(k)) {
        EVICTIONS[2].fetch_add(1, Relaxed);
        if crate::queue::presented().saturating_sub(at) <= SOON_FRAMES {
            EVICTIONS[3].fetch_add(1, Relaxed);
        }
    }
}

/// Whether host texture `t` may be given up: nothing on the host wrote it
/// (no list moved it to a write state, no heap slot views it for unordered
/// access, no host copy or resolve), so a texture made again has its
/// contents back: title memory's, or none for one with GPU uses that
/// nothing wrote yet (#135: 2 GB of those, viewed by heap slots alone,
/// filled an 8 GB Mac).
#[cfg(windows)]
fn evictable(t: &HostTexture) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    t.key.is_some()
        && !t.host_written.load(Relaxed)
        && !t.gpu_written.load(Relaxed)
        && !(t.heap_writable.load(Relaxed) && crate::bindless::heap_written())
}

/// `VICTORY_EVICT_HEAP_UAV=1`: textures viewed for unordered access in
/// shader-visible heaps may be given up until a shader writes through a
/// heap (#135: ~1.5 GB on an 8 GB Mac, where none did); their null slots
/// are made again before that write reaches the GPU.
pub(crate) fn evict_heap_uav() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EVICT_HEAP_UAV").is_some_and(|v| v != "0"))
}

/// Once per presented frame, before a submission (`Host::execute`, one at a
/// time, the last one has run): gives up host textures fed from title memory
/// that the title has not used for [`IDLE_MS`], and past [`BUDGET_HIGH`] of
/// the card's budget the least recently used ones until [`BUDGET_LOW`].
#[cfg(windows)]
pub(crate) fn evict_unused() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let frame = crate::queue::presented();
    if LAST.swap(frame, Relaxed) == frame {
        return;
    }
    let over = crate::host::video_memory().map_or(0, |[(used, budget), _]| {
        let budget = budget_mb(budget);
        // Free space in the heaps of textures takes the card's memory but
        // is not in use: new textures go there first.
        let used = used - crate::placement::free_bytes() as f64 / 1e6;
        if used > BUDGET_HIGH * budget { ((used - BUDGET_LOW * budget) * 1e6) as u64 } else { 0 }
    });
    evict(frame, now_ms(), over.max(ram_over()));
}

/// Where the card's memory is the computer's own (unified: Apple silicon
/// under D3DMetal, integrated GPUs), host textures also go while less than
/// [`RAM_LOW`] of the computer's memory is free, until [`RAM_FREE`] would
/// be. The card's budget leaves out what the title and the host copies of
/// title memory take of that same memory: on a Mac with 16 GB the budget
/// was 12.7 GB, host copies took 5.7 GB, and the system swapped long before
/// the card's use reached it; each guard's `VirtualProtect` then took about
/// 2.3 ms instead of 10-60 us, 7-11 s a frame (a clean process under the
/// same Wine: 2-5 us).
#[cfg(windows)]
const RAM_LOW: f64 = 0.10;
#[cfg(windows)]
const RAM_FREE: f64 = 0.15;

/// The bytes [`evict_unused`] gives up for the computer's free memory
/// ([`RAM_LOW`]): none unless the card's memory is unified.
#[cfg(windows)]
fn ram_over() -> u64 {
    if !unified() {
        return 0;
    }
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data, its length set as the call asks.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a valid out pointer.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return 0;
    }
    ram_excess(m.ullAvailPhys, m.ullTotalPhys)
}

/// With `available` of `total` bytes free: what to give up so that
/// [`RAM_FREE`] is, once less than [`RAM_LOW`] is.
#[cfg(windows)]
fn ram_excess(available: u64, total: u64) -> u64 {
    let total = total as f64;
    if (available as f64) < RAM_LOW * total {
        (RAM_FREE * total) as u64 - available
    } else {
        0
    }
}

/// Whether the host card's memory is the computer's own, logged once: its
/// architecture's UMA, or its local and non-local segments offering one
/// and the same budget (D3DMetal reports no UMA on Apple silicon, and both
/// segments as the same 12713 MB on a 16 GB Mac).
#[cfg(windows)]
fn unified() -> bool {
    static UNIFIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&unified) = UNIFIED.get() {
        return unified;
    }
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE,
    };
    // Not decided until the adapter answers.
    let (Some(host), Some([(_, local), (_, other)])) =
        (crate::host::host(), crate::host::video_memory())
    else {
        return false;
    };
    let mut a = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: the query writes its own structure of the given size.
    let uma = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&raw mut a).cast(),
            size_of_val(&a) as u32,
        )
    }
    .is_ok()
        && a.UMA.as_bool();
    let unified = *UNIFIED.get_or_init(|| one_memory(uma, local, other));
    tracing::info!(
        unified,
        uma,
        local_mb = local,
        non_local_mb = other,
        "host card memory unified with the computer's: host textures also kept under its free memory"
    );
    unified
}

/// [`unified`]'s rule: the architecture says so, or both segments' budgets
/// (MB) are one.
#[cfg(windows)]
fn one_memory(uma: bool, local: f64, non_local: f64) -> bool {
    uma || (local > 0.0 && local == non_local)
}

/// The card's budget in MB that [`evict_unused`] keeps host textures under:
/// `VICTORY_GPU_BUDGET_MB` when set, else the device's (`device`). Under
/// D3DMetal the device's is about four fifths of the Mac's memory, which the
/// title's own memory shares, and memory freed through D3DMetal stays with
/// the process for its next resources: on a Mac with 8 GB, unused textures
/// filled memory into swap long before the pass would start (#135).
#[cfg(windows)]
fn budget_mb(device: f64) -> f64 {
    static SET: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let set = SET.get_or_init(|| {
        let mb = budget_setting(std::env::var("VICTORY_GPU_BUDGET_MB").ok().as_deref());
        if let Some(mb) = mb {
            tracing::info!(
                mb,
                "host textures kept under a card budget of VICTORY_GPU_BUDGET_MB"
            );
        }
        mb
    });
    set.unwrap_or(device)
}

/// A `VICTORY_GPU_BUDGET_MB` value: a number of MB above zero, else none.
#[cfg(windows)]
fn budget_setting(value: Option<&str>) -> Option<f64> {
    value?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|mb| mb.is_finite() && *mb > 0.0)
}

/// A host texture and the title textures (resource objects) holding it.
#[cfg(windows)]
pub(crate) type Owned = (std::sync::Arc<HostTexture>, Vec<usize>);

/// Gives up the host textures fed from title memory that the title has
/// not used for [`IDLE_MS`] and [`IDLE_FRAMES`] at (`frame`, `now` ms),
/// then least recently used ones until `over` bytes are gone
/// ([`give_up`]). Returns how many and their bytes.
#[cfg(windows)]
fn evict(frame: u64, now: u64, over: u64) -> (u64, u64) {
    // Read through the heap since the last pass: used (a slot's read mark is
    // reported as new only once, so its first read alone stamped it; run
    // evict1 gave up and made again hundreds of textures a frame).
    let read = crate::descriptor::read_textures(&crate::shadow::reads_since());
    evict_among(&candidates(), &read, frame, now, over)
}

/// [`evict`] among `candidates`, with `read` (raw pointers) the host
/// textures shaders read through the heap since the last pass.
#[cfg(windows)]
pub(crate) fn evict_among(
    candidates: &[Owned],
    read: &std::collections::HashSet<usize>,
    frame: u64,
    now: u64,
    over: u64,
) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    for (t, _) in candidates {
        if read.contains(&(windows::core::Interface::as_raw(&t.texture) as usize)) {
            t.stamp_at(frame, now);
        }
    }
    let uses: Vec<(u64, u64, u64)> =
        candidates.iter().map(|(t, _)| (t.last[0].load(Relaxed), t.last[1].load(Relaxed), t.bytes)).collect();
    let chosen = choose(&uses, frame, now, over);
    let gone: Vec<Owned> = chosen.into_iter().map(|i| candidates[i].clone()).collect();
    give_up(&gone, frame)
}

/// The host textures that may be given up ([`evictable`]), each with the
/// title textures holding it.
#[cfg(windows)]
fn candidates() -> Vec<Owned> {
    let at = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
    let mut by: std::collections::HashMap<usize, Owned> = std::collections::HashMap::new();
    for &r in at.values().flatten() {
        if let Some(t) = made(resource(r as This)).filter(|t| evictable(t)) {
            by.entry(std::sync::Arc::as_ptr(&t) as usize).or_insert_with(|| (t, Vec::new())).1.push(r);
        }
    }
    by.into_values().collect()
}

/// Of textures last used at (frame, ms) taking (bytes) each, those to give
/// up at (`frame`, `now`): every one idle for [`IDLE_FRAMES`] and
/// [`IDLE_MS`], then the least recently used others until `over` bytes are
/// gone (indices). Past the budget, none used within the last
/// [`SOON_FRAMES`] frames goes: those are the frames' own textures, made
/// again at once (on a 16 GB Mac with `VICTORY_GPU_BUDGET_MB=4096`, 53 % of
/// the textures given up were made again within [`SOON_FRAMES`], and the
/// picture flickered), and the card's use stays where it was.
#[cfg(windows)]
fn choose(uses: &[(u64, u64, u64)], frame: u64, now: u64, over: u64) -> Vec<usize> {
    let idle = |&(f, ms, _): &(u64, u64, u64)| frame.saturating_sub(f) >= IDLE_FRAMES && now.saturating_sub(ms) >= IDLE_MS;
    let (mut gone, mut rest): (Vec<usize>, Vec<usize>) = (0..uses.len()).partition(|&i| idle(&uses[i]));
    let mut over = over.saturating_sub(gone.iter().map(|&i| uses[i].2).sum());
    rest.retain(|&i| frame.saturating_sub(uses[i].0) > SOON_FRAMES);
    rest.sort_by_key(|&i| uses[i].1);
    for i in rest {
        if over == 0 {
            break;
        }
        over = over.saturating_sub(uses[i].2);
        gone.push(i);
    }
    gone
}

/// Gives up host textures `gone` at `frame`: first every heap slot viewing
/// one gets a null view (made again when a draw or a shader reads it), then
/// the title textures let go of it. Lists recorded before hold it until
/// they are reset, so no GPU work reads it freed; the next use makes it
/// again from title memory.
/// shortcut: a use racing this (a title thread recording) may view the
/// texture made again in a list that moved the one given up; the pass
/// gives up only textures unused for a while, or the least recently used.
#[cfg(windows)]
fn give_up(gone: &[Owned], frame: u64) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if gone.is_empty() {
        return (0, 0);
    }
    {
        use windows::core::Interface;
        let raws = gone.iter().map(|(t, _)| t.texture.as_raw() as usize).collect();
        crate::descriptor::evict(&raws);
    }
    let at = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
    let live: std::collections::HashSet<usize> = at.values().flatten().copied().collect();
    let mut given = GIVEN_UP.lock().unwrap_or_else(|e| e.into_inner());
    let given = given.get_or_insert_with(Default::default);
    given.retain(|_, &mut f| frame.saturating_sub(f) <= SOON_FRAMES);
    let bytes = gone.iter().map(|(t, _)| t.bytes).sum();
    for (t, owners) in gone {
        for &r in owners.iter().filter(|r| live.contains(r)) {
            let mut h = resource(r as This).host.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(&*h, Some(Some(x)) if std::sync::Arc::ptr_eq(x, t)) {
                *h = None;
            }
        }
        if let Some(k) = t.key {
            given.insert(k, frame);
        }
    }
    EVICTIONS[0].fetch_add(gone.len() as u64, Relaxed);
    EVICTIONS[1].fetch_add(bytes, Relaxed);
    (gone.len() as u64, bytes)
}

/// Gives up `this`'s host texture as [`evict`] would (tests); false if it
/// has none or may not be given up.
#[cfg(all(windows, test))]
pub(crate) fn give_up_now(this: This) -> bool {
    owned(this).is_some_and(|o| give_up(&[o], crate::queue::presented()).0 == 1)
}

/// `this`'s host texture with the title textures holding it, if it may be
/// given up (tests: [`evict_among`] over textures of their own).
#[cfg(all(windows, test))]
pub(crate) fn owned(this: This) -> Option<Owned> {
    let t = made(resource(this))?;
    candidates().into_iter().find(|(c, _)| std::sync::Arc::ptr_eq(c, &t))
}

// The creation methods' own arguments, passed on.
/// The resource flags that make the GPU write a texture, as the title sets
/// them (`D3D12_RESOURCE_FLAGS`: render target `0x1`, depth `0x2`, unordered
/// access `0x4`).
///
/// `0x8` is `DENY_SHADER_RESOURCE` and `0x10` names no D3D12 resource flag;
/// neither is a write use, so neither may select a kind 8 usage code.
#[cfg(any(windows, test))]
const TARGET_TEXTURE_FLAGS: u32 = 0x1 | 0x2 | 0x4;

/// The kind 8 usage code for a target texture: depth `2`, unordered `3`, else
/// colour attachment `1` (Boot #11's 33x33x33 fp16 volume is an unordered
/// access target and must not be sent as a colour attachment, which the host
/// refuses for a 3D texture).
#[cfg(any(windows, test))]
fn target_texture_usage(flags: u32) -> u8 {
    if flags & 0x2 != 0 {
        2
    } else if flags & 0x4 != 0 {
        3
    } else {
        1
    }
}

/// The host registration of one texture, when the native path needs it.
///
/// Only textures the GPU writes (render targets, depth targets, UAVs) and a
/// present surface are host-owned at creation; a sampled texture stays in
/// guest memory until a descriptor table names it, at which point
/// [`texture_table_registration`] supplies the same codes. `None` means "no
/// host object": a buffer, or a texture the native path never names directly.
#[cfg(any(windows, test))]
fn native_texture_registration(
    desc: &ResourceDesc,
) -> Option<Result<(u8, u8, u8), &'static str>> {
    if desc.dimension == BUFFER || desc.flags & TARGET_TEXTURE_FLAGS == 0 {
        return None;
    }
    Some(texture_registration_codes(
        desc,
        target_texture_usage(desc.flags),
    ))
}

/// Kind 8 registration request for one target texture at creation.
///
/// Built once from the description (and the codes
/// [`native_texture_registration`] resolved) so the Windows creation path and
/// its tests agree on every argument: dimension, format, usage, sample count,
/// extents, mips and array layers.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NativeTextureRegistration {
    /// Guest memory base, the kind 8 handle.
    id: u64,
    /// Registration generation (the resource's first).
    generation: u32,
    /// Kind 8 dimension code.
    dimension: u8,
    /// Kind 8 format code.
    format: u8,
    /// Kind 8 usage code.
    usage: u8,
    /// Sample count.
    sample_count: u8,
    /// Top-level width.
    width: u32,
    /// Top-level height.
    height: u32,
    /// Depth for a 3D texture, otherwise 1.
    depth: u32,
    /// Mip levels.
    mip_levels: u16,
    /// Array layers (1 for a 3D texture).
    array_layers: u16,
}

#[cfg(any(windows, test))]
impl NativeTextureRegistration {
    /// The kind 8 request for `desc` at guest `id`, with `codes` resolved.
    fn from_desc(id: u64, desc: &ResourceDesc, (dimension, format, usage): (u8, u8, u8)) -> Self {
        Self {
            id,
            // A resource has one identity for its life; the host keys the
            // handle's first registration by generation 1.
            generation: 1,
            dimension,
            format,
            usage,
            sample_count: desc.sample_count.max(1).try_into().unwrap_or(1),
            width: u32::try_from(desc.width).unwrap_or(u32::MAX),
            height: desc.height,
            depth: if desc.dimension == TEXTURE_3D {
                u32::from(desc.depth_or_array_size)
            } else {
                1
            },
            mip_levels: desc.mip_levels.max(1),
            array_layers: if desc.dimension == TEXTURE_3D {
                1
            } else {
                desc.depth_or_array_size.max(1)
            },
        }
    }

    /// Sends this registration to the live host session.
    #[cfg(any(windows, test, target_os = "macos"))]
    fn send(
        self,
    ) -> Result<(bool, Option<String>), crate::native_metal::queue::NativeQueueError> {
        crate::native_metal::queue::register_texture_with_reason(
            self.id,
            self.generation,
            self.dimension,
            self.format,
            self.usage,
            self.sample_count,
            self.width,
            self.height,
            self.depth,
            self.mip_levels,
            self.array_layers,
        )
    }
}

/// The D3D12 descriptor shape a creation-time refusal logs.
///
/// Raw `ResourceDesc` fields are kept beside the kind-8 codes so a refusal is
/// unambiguous even when [`native_texture_registration`] rejected the shape
/// before it produced codes.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TargetTextureShape {
    id: u64,
    dimension: u32,
    format: u32,
    flags: u32,
    sample_count: u32,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
}

#[cfg(any(windows, test))]
fn target_texture_shape(id: u64, desc: &ResourceDesc) -> TargetTextureShape {
    TargetTextureShape {
        id,
        dimension: desc.dimension,
        format: desc.format,
        flags: desc.flags,
        sample_count: desc.sample_count,
        width: desc.width,
        height: desc.height,
        depth_or_array_size: desc.depth_or_array_size,
        mip_levels: desc.mip_levels,
    }
}

/// The creation-time kind 8 request for `desc` at guest `id`, or the named
/// reason the native path cannot express it.
#[cfg(any(windows, test))]
fn native_texture_request(
    id: u64,
    desc: &ResourceDesc,
) -> Option<Result<NativeTextureRegistration, &'static str>> {
    native_texture_registration(desc)
        .map(|codes| codes.map(|codes| NativeTextureRegistration::from_desc(id, desc, codes)))
}

/// Target textures whose creation-time registration was refused.
///
/// Bounded (one `AtomicU64`, never a growing list) and separate from
/// `telemetry::registration_failures` (buffers and pipelines), so Boot #12 can
/// tell a texture-view gap from a buffer gap. A session total, never reset.
#[cfg(any(windows, test))]
static TEXTURE_REGISTRATION_REFUSALS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Target texture registrations refused at creation so far (tests, Boot #12).
#[cfg(test)]
pub(crate) fn texture_registration_refusals() -> u64 {
    TEXTURE_REGISTRATION_REFUSALS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Records one refused target texture registration at creation.
///
/// Creation never fails for a registration gap, exactly as it does not for a
/// buffer: the resource exists and the first explicit bind refuses with the
/// same named reason (see `list.rs`). The refusal is logged and counted here,
/// so it is never silent and never falls back to D3DMetal; the answer is
/// `S_FALSE` on the valid resource, never `S_OK`, so a refused registration is
/// not reported as success.
#[cfg(any(windows, test))]
fn refuse_target_texture_registration(
    shape: TargetTextureShape,
    reason: &str,
    codes: Option<(u8, u8, u8)>,
) -> HRESULT {
    let refusals = TEXTURE_REGISTRATION_REFUSALS
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        .saturating_add(1);
    crate::native_metal::queue::null_handle_refusals::note(
        crate::native_metal::queue::null_handle_refusals::TEXTURE_REGISTRATION_REFUSED,
    );
    let (dimension_code, format_code, usage_code) = codes.unwrap_or((u8::MAX, u8::MAX, u8::MAX));
    tracing::warn!(
        id = format_args!("{:#x}", shape.id),
        dimension = shape.dimension,
        format = shape.format,
        flags = shape.flags,
        sample_count = shape.sample_count,
        width = shape.width,
        height = shape.height,
        depth_or_array_size = shape.depth_or_array_size,
        mip_levels = shape.mip_levels,
        dimension_code,
        format_code,
        usage_code,
        reason,
        texture_registration_refusals = refusals,
        "VICTORY_BACKEND=metal: target texture registration refused at creation; \
         the resource is still created and its first bind will be refused"
    );
    S_FALSE
}

/// Records one refused eager attachment registration made while a view was
/// created (ADR-054), and answers whether it was counted.
///
/// View creation has no D3D12 failure contract, so this never fails it: the
/// refusal is counted in the same [`TEXTURE_REGISTRATION_REFUSALS`] census a
/// creation-time refusal uses and logged with the handle, usage and exact
/// reason. The lazy bind path still refuses the pass if the handle stays
/// unregistered.
#[cfg(any(windows, test))]
pub(crate) fn note_view_registration_refusal(handle: u64, usage: u8, reason: &str) -> u64 {
    let refusals = TEXTURE_REGISTRATION_REFUSALS
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        .saturating_add(1);
    tracing::warn!(
        handle = format_args!("{handle:#x}"),
        usage,
        reason,
        texture_registration_refusals = refusals,
        "VICTORY_BACKEND=metal: eager attachment registration refused at view creation; \
         the view still exists and its first bind will be refused"
    );
    refusals
}

/// Settles a creation-time target texture registration, never failing creation.
///
/// `send` is the transport call (injected in tests): `Ok((true, _))` registered,
/// `Ok((false, reason))` is the host's named refusal, `Err` is a transport
/// refusal. Every non-success outcome is a named, counted registration refusal
/// answered as `S_FALSE` (a valid resource, a degradation) — never `S_OK`, and
/// never a creation failure. A description with no host code
/// ([`native_texture_registration`]'s `Err`) is the same named refusal, not a
/// creation failure; a description that is not a target texture at all has
/// nothing to register and stays `S_OK`.
#[cfg(any(windows, test))]
fn settle_native_texture_registration(
    shape: TargetTextureShape,
    registration: Option<Result<NativeTextureRegistration, &'static str>>,
    send: impl FnOnce(
        NativeTextureRegistration,
    ) -> Result<(bool, Option<String>), crate::native_metal::queue::NativeQueueError>,
) -> HRESULT {
    let Some(registration) = registration else {
        return S_OK;
    };
    let request = match registration {
        Ok(request) => request,
        Err(reason) => return refuse_target_texture_registration(shape, reason, None),
    };
    let codes = Some((request.dimension, request.format, request.usage));
    match send(request) {
        Ok((true, _)) => {
            tracing::debug!(id = format_args!("{:#x}", shape.id), "native texture registered");
            S_OK
        }
        Ok((false, reason)) => refuse_target_texture_registration(
            shape,
            reason.as_deref().unwrap_or("the host refused the registration"),
            codes,
        ),
        Err(error) => refuse_target_texture_registration(shape, &error.to_string(), codes),
    }
}

/// Parameters for registering a texture at its first table bind or attachment
/// bind.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureTableRegistration {
    /// Guest memory base, the kind 8 handle.
    pub handle: u64,
    /// Kind 8 dimension code.
    pub dimension: u8,
    /// Kind 8 format code.
    pub format: u8,
    /// Kind 8 usage code (`0` sampled, `1` colour, `2` depth, `3` storage).
    pub usage: u8,
    /// Sample count.
    pub sample_count: u8,
    /// Top-level width.
    pub width: u32,
    /// Top-level height.
    pub height: u32,
    /// Depth for a 3D texture, otherwise 1.
    pub depth: u32,
    /// Mip levels.
    pub mip_levels: u16,
    /// Array layers (1 for a 3D texture).
    pub array_layers: u16,
}

/// Texture objects with the same guest address can have different Metal
/// storage. Keep the first handle for compatible users and give each
/// incompatible storage shape a stable handle of its own.
#[cfg(any(windows, test))]
#[derive(Default)]
struct NativeTextureIdentities {
    by_address: std::collections::HashMap<u64, Vec<TextureTableRegistration>>,
    aliases: std::collections::HashMap<u64, TextureTableRegistration>,
    next_alias: u64,
}

#[cfg(any(windows, test))]
impl NativeTextureIdentities {
    fn assign(&mut self, mut registration: TextureTableRegistration) -> TextureTableRegistration {
        let address = registration.handle;
        let variants = self.by_address.entry(address).or_default();
        if let Some(existing) = variants.iter().find(|existing| {
            **existing == TextureTableRegistration {
                handle: existing.handle,
                usage: existing.usage,
                ..registration
            }
        }) {
            registration.handle = existing.handle;
            return registration;
        }
        if !variants.is_empty() {
            // Console GPU virtual addresses occupy 40 bits. Synthetic texture
            // handles cannot overlap an address or a share allocation ID.
            self.next_alias += 1;
            registration.handle = (1 << 62) | self.next_alias;
            self.aliases.insert(registration.handle, registration);
        }
        variants.push(registration);
        registration
    }

    /// Forgets every assigned identity, so a test starts from the first shape
    /// at each address the way a fresh session does.
    #[cfg(test)]
    fn reset(&mut self) {
        self.by_address.clear();
        self.aliases.clear();
        self.next_alias = 0;
    }
}

#[cfg(any(windows, test))]
static NATIVE_TEXTURE_IDENTITIES: std::sync::LazyLock<std::sync::Mutex<NativeTextureIdentities>> =
    std::sync::LazyLock::new(Default::default);

#[cfg(any(windows, test))]
pub(crate) fn texture_address_has_aliases(address: u64) -> bool {
    NATIVE_TEXTURE_IDENTITIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .by_address
        .get(&address)
        .is_some_and(|variants| variants.len() > 1)
}

#[cfg(any(windows, test))]
pub(crate) fn native_texture_handle(this: This) -> Option<u64> {
    let (base, desc) = texture_memory(this)?;
    registration_from_desc(base as u64, &desc, 0)
        .ok()
        .map(|registration| registration.handle)
}

/// The kind 8 usage code of a colour render-target attachment.
pub(crate) const ATTACHMENT_USAGE_COLOR: u8 = 1;

/// The kind 8 usage code of a depth/stencil attachment.
pub(crate) const ATTACHMENT_USAGE_DEPTH: u8 = 2;

#[cfg(any(windows, test))]
impl TextureTableRegistration {
    /// Sends this registration to the live host session (kind 8).
    ///
    /// One transport for the table path, the attachment path and the eager
    /// view-creation path, so the three can never send different requests for
    /// one texture.
    pub(crate) fn send(
        &self,
    ) -> Result<(bool, Option<String>), crate::native_metal::queue::NativeQueueError> {
        crate::native_metal::queue::register_texture_with_reason(
            self.handle,
            1,
            self.dimension,
            self.format,
            self.usage,
            self.sample_count,
            self.width,
            self.height,
            self.depth,
            self.mip_levels,
            self.array_layers,
        )
    }
}

/// The registration a texture table entry needs, when it is not registered yet.
///
/// A texture that is only sampled has no creation-time registration
/// (`desc.flags` names no GPU-write usage), so the first table entry that names
/// it registers it here with `usage` (`0` sampled for an SRV, `3` storage for a
/// UAV). The dimension and format codes are the same stable subset kind 8 uses;
/// an unsupported dimension or format is an explicit error. `None` means the
/// descriptor names a buffer, not a texture.
#[cfg(windows)]
pub(crate) fn texture_table_registration(
    this: This,
    usage: u8,
) -> Option<Result<TextureTableRegistration, &'static str>> {
    let (base, desc) = texture_memory(this)?;
    Some(registration_from_desc(base as u64, &desc, usage))
}

/// The kind 8 registration a texture needs at its first RTV/DSV bind
/// (ADR-054).
///
/// A texture created with no GPU-write flag (`flags == 0`: an at-address,
/// placed or otherwise lazily made texture) has no creation-time registration
/// ([`native_texture_registration`]), yet a title may use it only as a render
/// or depth attachment (`OMSetRenderTargets`, a clear). This is the same decode
/// the table bind uses ([`registration_from_desc`]), with `usage` the
/// attachment code: [`ATTACHMENT_USAGE_COLOR`] for an RTV,
/// [`ATTACHMENT_USAGE_DEPTH`] for a DSV. `None` means the object is a buffer,
/// not a texture; an `Err` is the named shape the kind 8 codes cannot express,
/// never a guessed format.
#[cfg(any(windows, test))]
pub(crate) fn texture_attachment_registration(
    this: This,
    usage: u8,
) -> Option<Result<TextureTableRegistration, &'static str>> {
    if usage != ATTACHMENT_USAGE_COLOR && usage != ATTACHMENT_USAGE_DEPTH {
        return Some(Err(
            "texture attachment registration: usage is neither colour nor depth",
        ));
    }
    let (base, desc) = texture_memory(this)?;
    Some(registration_from_desc(base as u64, &desc, usage))
}

/// The kind 8 registration a texture needs at its first copy.
///
/// A texture that is only ever copied is named by no other registration path:
/// creation registers only GPU-write targets ([`native_texture_registration`]),
/// and the first table bind and the first RTV/DSV bind never happen. The copy's
/// handle is the texture's guest memory base, exactly the identity
/// [`TextureTableRegistration`] carries, so this resolves the live title texture
/// at `base` and decodes the same request the table and attachment paths use.
///
/// The request carries the sampled usage code: a blit needs no render-target
/// or storage bit, and a later table or attachment bind widens the host
/// texture's usage.
/// `None` means no live texture starts at `base` (a buffer, or stale memory),
/// which the caller refuses by name; an `Err` is a shape kind 8 cannot express.
#[cfg(any(windows, test))]
fn alias_registration(handle: u64) -> Option<TextureTableRegistration> {
    NATIVE_TEXTURE_IDENTITIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .aliases
        .get(&handle)
        .copied()
}

#[cfg(windows)]
pub(crate) fn texture_copy_registration(
    base: u64,
) -> Option<Result<TextureTableRegistration, &'static str>> {
    if base == 0 {
        return Some(Err("a copy names no texture memory"));
    }
    if let Some(registration) = alias_registration(base) {
        return Some(Ok(registration));
    }
    let map = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
    // The map holds every live host texture's resource pointer, so a match is
    // a live object: its entry is removed when the resource drops.
    let objects = map.get(&base)?;
    let mut refused = None;
    for &object in objects {
        let (_, desc) = texture_memory(object as This)?;
        match registration_from_desc(base, &desc, 0) {
            Ok(registration) if registration.handle == base => return Some(Ok(registration)),
            Ok(_) => {}
            Err(reason) => {
                refused.get_or_insert(reason);
            }
        }
    }
    refused.map(Err)
}

/// The live texture objects at guest `address`, as the kind-8 registrations a
/// whole-heap raw image descriptor would send for each.
///
/// [`TEXTURES_AT`] holds every live texture object by the guest memory it
/// starts at, and its entry is removed when the object drops, so a match is a
/// live object. A resource whose description cannot be a kind-8 request is not
/// silently omitted: when no representable object remains the first refusal
/// reason is returned, and the caller keeps the slot unresolved with it. Empty
/// means no live texture starts at exactly `address`; a descriptor naming a
/// subresource offset rather than a base is such a case and is never
/// registered under another object's identity.
#[cfg(windows)]
pub(crate) fn texture_objects_at(
    address: u64,
) -> Result<Vec<crate::native_metal::bindings::RawTextureObject>, &'static str> {
    let map = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(objects) = map.get(&address) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    let mut refused = None;
    for &object in objects {
        let this = object as This;
        if this.is_null() {
            continue;
        }
        let Some((base, desc)) = texture_memory(this) else {
            continue;
        };
        if base as u64 != address {
            continue;
        }
        // A GPU-write object was registered at creation; a sampled object was
        // not. The usage code follows the object's own flags, so a retry sends
        // the same code the creation path would have sent.
        let usage = if desc.flags & TARGET_TEXTURE_FLAGS != 0 {
            target_texture_usage(desc.flags)
        } else {
            0
        };
        match registration_from_desc(address, &desc, usage) {
            Ok(registration) => out.push(crate::native_metal::bindings::RawTextureObject {
                address,
                host_handle: registration.handle,
                dimension: registration.dimension,
                format: registration.format,
                usage: registration.usage,
                sample_count: registration.sample_count,
                width: registration.width,
                height: registration.height,
                depth: registration.depth,
                mip_levels: registration.mip_levels,
                array_layers: registration.array_layers,
            }),
            Err(reason) => {
                refused.get_or_insert(reason);
            }
        }
    }
    if out.is_empty()
        && let Some(reason) = refused
    {
        return Err(reason);
    }
    Ok(out)
}

/// Sends the kind-8 registration for one live raw texture object.
///
/// The object came from [`texture_objects_at`], so it carries the live
/// resource's own description; this path never invents a format, dimension or
/// usage. A host refusal is logged and returned by name, never replaced by a
/// default texture.
#[cfg(windows)]
pub(crate) fn register_raw_texture(
    object: &crate::native_metal::bindings::RawTextureObject,
) -> Result<bool, &'static str> {
    let registration = TextureTableRegistration {
        handle: object.host_handle,
        dimension: object.dimension,
        format: object.format,
        usage: object.usage,
        sample_count: object.sample_count,
        width: object.width,
        height: object.height,
        depth: object.depth,
        mip_levels: object.mip_levels,
        array_layers: object.array_layers,
    };
    match registration.send() {
        Ok((accepted, reason)) => {
            if !accepted && let Some(reason) = reason {
                tracing::info!(
                    address = format_args!("{:#x}", object.address),
                    reason = %reason,
                    "raw texture registration refused"
                );
            }
            Ok(accepted)
        }
        Err(error) => {
            tracing::info!(
                address = format_args!("{:#x}", object.address),
                %error,
                "raw texture registration transport failed"
            );
            Err("no live host session for the raw texture registration")
        }
    }
}

/// The kind 8 parameters for a texture of `desc` at guest `handle`.
///
/// `handle` is the texture's guest memory base, the identity the host's
/// texture registry (kind 8) names it by. This is the one decode both a
/// resource-backed texture's first table bind ([`texture_table_registration`])
/// and a placed texture view ([`placed_texture_registration`]) go through, so
/// the two can never disagree about a dimension, format or usage code.
#[cfg(any(windows, test))]
fn registration_from_desc(
    handle: u64,
    desc: &ResourceDesc,
    usage: u8,
) -> Result<TextureTableRegistration, &'static str> {
    if handle == 0 {
        return Err("a texture descriptor names no guest memory");
    }
    let usage = if desc.flags & TARGET_TEXTURE_FLAGS != 0 {
        target_texture_usage(desc.flags)
    } else {
        usage
    };
    let (dimension, format, usage) = texture_registration_codes(desc, usage)?;
    let registration = TextureTableRegistration {
        handle,
        dimension,
        format,
        usage,
        sample_count: desc.sample_count.max(1).try_into().unwrap_or(1),
        width: u32::try_from(desc.width).unwrap_or(u32::MAX),
        height: desc.height,
        depth: if desc.dimension == TEXTURE_3D {
            u32::from(desc.depth_or_array_size)
        } else {
            1
        },
        mip_levels: desc.mip_levels.max(1),
        array_layers: if desc.dimension == TEXTURE_3D {
            1
        } else {
            desc.depth_or_array_size.max(1)
        },
    };
    Ok(NATIVE_TEXTURE_IDENTITIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .assign(registration))
}

/// The registration a placed texture view needs, from the words the title
/// passed to device 0x230/0x238 (ADR-040).
///
/// A placed view names no resource object: its resource description (the same
/// 56-byte layout a title resource uses) and the view's guest memory address
/// are all there is. The handle is that address, exactly the guest memory base
/// a resource-backed texture registers under; a zero address or a description
/// with no console footprint is an explicit, named error, never a guessed one.
#[cfg(any(windows, test))]
pub(crate) fn placed_texture_registration(
    address: u64,
    resource: &[u32; 14],
    usage: u8,
) -> Result<TextureTableRegistration, &'static str> {
    if address == 0 {
        return Err("a placed texture view names no device memory");
    }
    // SAFETY: 56 bytes in the description's layout.
    let desc = unsafe { resource.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if desc.dimension == BUFFER {
        return Err("a placed buffer resource is not a texture");
    }
    if footprint(&desc).is_none() {
        return Err("a placed texture view's resource description has no footprint");
    }
    registration_from_desc(address, &desc, usage)
}

/// Canonical DXGI -> kind 8 wire code, after resolving a typeless format to
/// the concrete base the host creates.
///
/// The canonical table in `victory_metal::macos::registry::FORMAT_TABLE` is the
/// source of truth. The Windows guest cannot link that macOS-only module, so
/// this mirror carries the same numbers; the macOS test
/// `wire_codes_match_the_canonical_table` asserts they agree row for row.
#[allow(dead_code)]
const DXGI_WIRE_CODES: &[(u32, u8)] = &[
    (1, 12), (2, 12), (3, 13), (4, 14),
    (9, 9), (10, 9), (11, 16), (12, 17), (13, 18), (14, 19),
    (15, 21), (16, 21), (17, 22), (18, 23),
    (19, 8), (20, 8), (21, 25), (22, 26),
    (23, 6), (24, 6), (25, 28), (26, 5),
    (27, 0), (28, 0), (29, 2), (30, 30), (31, 31), (32, 32),
    (33, 34), (34, 34), (35, 35), (36, 36), (37, 37), (38, 38),
    (39, 3), (40, 7), (41, 3), (42, 10), (43, 11),
    (44, 41), (45, 41), (46, 42), (47, 43),
    (48, 45), (49, 45), (50, 46), (51, 47), (52, 48),
    (53, 4), (54, 4), (55, 54), (56, 50), (57, 51), (58, 52), (59, 53),
    (60, 56), (61, 56), (62, 57), (63, 58), (64, 59), (65, 61), (67, 62),
    (70, 70), (71, 70), (72, 71), (73, 72), (74, 72), (75, 73),
    (76, 74), (77, 74), (78, 75), (79, 76), (80, 76), (81, 77),
    (82, 78), (83, 78), (84, 79),
    (85, 63), (86, 64), (87, 1), (88, 67), (90, 1), (91, 65), (92, 67), (93, 68),
    (94, 80), (95, 80), (96, 81), (97, 82), (98, 82), (99, 83),
    // Cycle 52: B4G4R4A4 maps by channel name to Metal ABGR4Unorm.
    (115, 93),
];

#[cfg(target_os = "macos")]
fn wire_format_code(dxgi: u32) -> Option<u8> {
    let format = victory_metal::macos::registry::TextureFormat::from_dxgi(dxgi).ok()?;
    let concrete = format.typeless_base().unwrap_or(format);
    Some(concrete.wire_code())
}

#[cfg(not(target_os = "macos"))]
fn wire_format_code(dxgi: u32) -> Option<u8> {
    DXGI_WIRE_CODES
        .iter()
        .find(|(value, _)| *value == dxgi)
        .map(|(_, code)| *code)
}

/// Maps a texture description to the kind 8 `(dimension, format, usage)` codes.
#[cfg(any(windows, test))]
fn texture_registration_codes(
    desc: &ResourceDesc,
    usage: u8,
) -> Result<(u8, u8, u8), &'static str> {
    let dimension = match desc.dimension {
        2 => 0,                                  // D1
        3 if desc.depth_or_array_size > 1 => 2, // D2Array
        3 => 1,                                  // D2
        4 => 5,                                  // D3
        _ => return Err("texture registration: unknown dimension"),
    };
    // A console format reaches the host in the PC format the creation path
    // already makes for it: 118 (16-bit depth with an 8-bit stencil plane) and
    // its typeless views 119/120 are the 32-bit float depth-stencil
    // [`pc_format`] names. Looking the console number up directly is what
    // refused Boot #27's 1024x1024 and 2560x1440 depth targets with "format
    // has no host code" while their host copies were DXGI 20 all along.
    let host_format = pc_format(desc.format);
    let format = wire_format_code(host_format)
        .ok_or("texture registration: format has no host code")?;
    // A typeless colour-family resource the title declares as depth (the
    // `ALLOW_DEPTH_STENCIL` bit) must be registered with its concrete depth
    // format: the host correctly refuses a colour format as a depth attachment.
    let format = if usage == 2 {
        depth_wire_code(desc.format)
            .or_else(|| depth_wire_code(host_format))
            .unwrap_or(format)
    } else {
        format
    };
    Ok((dimension, format, usage))
}

/// The concrete depth wire code a typeless DXGI format resolves to.
///
/// A `*_TYPELESS` declaration is ambiguous by design; the resource's
/// `ALLOW_DEPTH_STENCIL` flag disambiguates it. Only the DXGI values whose
/// depth counterpart exists in the host table are listed.
#[cfg(any(windows, test))]
fn depth_wire_code(dxgi: u32) -> Option<u8> {
    Some(match dxgi {
        // R16_TYPELESS -> D16_UNORM.
        53 => 54,
        // R32_TYPELESS -> D32_FLOAT.
        39 => 7,
        // R24G8_TYPELESS -> D24_UNORM_S8_UINT.
        44 => 41,
        // R32G8X24_TYPELESS -> D32_FLOAT_S8X24_UINT.
        22 => 8,
        _ => return None,
    })
}

/// The host registration of one buffer, made at creation (kind 2).
///
/// The share allocation id comes from the `GuestRangeResolver` seam (the HLE's
/// `xmem::share`), and the registrable length is the whole share file that id
/// names; neither is fabricated. Registration is idempotent, so every buffer
/// placed in one heap costs one frame (the heap's allocation), and aliased or
/// placed buffers share that first descriptor.
///
/// Creation itself never fails for a missing registration: a D3D12 resource may
/// be created and never bound, and the first bind resolves the range again and
/// refuses explicitly when the host has no registration (see `list.rs`). The
/// failure is logged and counted here, so it is never silent, and nothing falls
/// back to D3DMetal.
///
/// A refused registration answers `S_FALSE` on a resource that still exists: the
/// resource is valid and may be bound later, but this call is not allowed to
/// report the registration as success ([`hand_out_resource`] treats only a
/// failed `HRESULT` as fatal).
#[cfg(windows)]
fn register_native_buffer(resource: &Resource, desc: &ResourceDesc) -> HRESULT {
    use crate::native_metal::{bindings, queue, telemetry};

    let refused = || {
        queue::null_handle_refusals::note(queue::null_handle_refusals::BUFFER_REGISTRATION_REFUSED);
        S_FALSE
    };
    let Some(resolver) = bindings::resolver() else {
        telemetry::note_registration_failure();
        tracing::warn!(
            bytes = desc.width,
            "VICTORY_BACKEND=metal: a buffer was created without the guest range resolver; \
             its first bind will be refused (no D3DMetal fallback)"
        );
        return refused();
    };
    let address = resource.data() as u64;
    let len = desc.width.max(1);
    // Registration names an allocation, not a byte range: the host's kind 2
    // length comes from the share file itself. Probing only the page that
    // contains the buffer's first byte means a multi-chunk resource whose
    // page table has a gap outside the pages a binding touches still
    // registers; the bind resolves its own subrange (the same rule
    // `ExecuteIndirect`/`CopyBufferRegion` follow). A resource whose first
    // page is itself unbacked still fails, by name.
    let range = match resolver.resolve_prefix(address) {
        Ok(range) => range,
        Err(error) => {
            telemetry::note_registration_failure();
            let (origin, heap_kind) = resource_backing_provenance(resource);
            tracing::warn!(
                address = format_args!("{address:#x}"),
                bytes = len,
                origin,
                heap_kind,
                "buffer-registration-refused: resource backing provenance"
            );
            // Name the branch that rejected the range: the heap table, the
            // title-mapped address table, or the share table. A heap this
            // backend created that has no host-visible backing says so by
            // name instead of reading as an `xmem` miss. The probe does not
            // count itself, so this is the one count for the buffer.
            queue::note_creation_refusal(address, len, &error);
            return refused();
        }
    };
    match queue::ensure_allocation(range.allocation_id) {
        Ok(true) => {
            telemetry::note_buffer_registered();
            tracing::debug!(
                allocation = range.allocation_id,
                bytes = len,
                "native buffer registered"
            );
            S_OK
        }
        Ok(false) => {
            telemetry::note_registration_failure();
            tracing::warn!(
                allocation = range.allocation_id,
                "VICTORY_BACKEND=metal: the host did not register the buffer's allocation"
            );
            refused()
        }
        Err(error) => {
            telemetry::note_registration_failure();
            tracing::warn!(
                allocation = range.allocation_id,
                %error,
                "VICTORY_BACKEND=metal: a buffer could not be registered with the host"
            );
            refused()
        }
    }
}

#[cfg(windows)]
fn register_native_texture(resource: &Resource, desc: &ResourceDesc) -> HRESULT {
    let address = resource.data() as u64;
    let id = registration_from_desc(address, desc, 0)
        .map_or(address, |registration| registration.handle);
    settle_native_texture_registration(
        target_texture_shape(id, desc),
        native_texture_request(id, desc),
        |request| request.send(),
    )
}

#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: std::sync::Mutex::new(None),
        // The clear value names the format too: format, then color or
        // depth and stencil (5 words), kept for when the texture is made.
        #[cfg(windows)]
        // SAFETY: the title passes a whole clear value (or null).
        made_with: (state, (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() })),
    });
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    } else if host_desc(&desc).is_some() {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        let mut map = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(resource.data() as u64).or_default().push(at);
    }
    #[cfg(windows)]
    if crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::Metal {
        let registration = if desc.dimension == BUFFER {
            register_native_buffer(&resource, &desc)
        } else {
            register_native_texture(&resource, &desc)
        };
        // `S_FALSE` is a counted degradation: the host refused the
        // registration, the resource still exists and its first bind refuses
        // by name. Only a failed `HRESULT` frees the object, and it hands the
        // title a concrete failure with a null out pointer instead of a
        // half-made resource.
        if registration < 0 {
            if !out.is_null() {
                // SAFETY: checked non-null; the title passes room for a pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return registration;
        }
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Title textures with a host copy, by the console memory they start at.
/// Title textures of one memory share a host texture where the host can
/// view it in each one's format; where it cannot (block-compressed against
/// plain formats, a cast the host refused, a host texture replaced),
/// [`alias_source`] finds the one the GPU writes.
#[cfg(windows)]
static TEXTURES_AT: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For a texture made for a placed view (`texture_at`): a title texture
/// the GPU writes (render target, depth or unordered access) at the same
/// memory, in the same layout and with the same bytes per row and rows
/// (elements of the same size, block-compressed ones counted in blocks),
/// that has another host texture: what the GPU wrote there lives in that
/// one, to be copied over (`texture::alias_copy`).
/// shortcut: same start only; overlapping ranges, other mips or slices of
/// one memory, and views of buffers are not matched.
#[cfg(windows)]
pub(crate) fn alias_source(placed: This) -> Option<This> {
    const WRITTEN: u32 = 0x7; // render target, depth, unordered access
    // A shader view of no resource (a null view) has no memory.
    if placed.is_null() {
        return None;
    }
    let b = resource(placed);
    let map = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = |d: &ResourceDesc| {
        let (size, block) = element(d.format)?;
        let swizzle = texture_layout(d).map_or(d.layout, |t| t.planes[0].layout.desc.swizzle.0);
        let rows = u64::from(d.height).div_ceil(block);
        Some((d.dimension, d.width.div_ceil(block) * size, rows, d.depth_or_array_size, d.sample_count, swizzle))
    };
    // Most views have no such sibling: look for one before laying `placed`
    // out (every texture read of a draw comes here, under the lock).
    let mut written = map
        .get(&(b.data() as u64))?
        .iter()
        .map(|&r| r as This)
        .filter(|&r| r != placed && resource(r).desc.flags & WRITTEN != 0)
        .peekable();
    written.peek()?;
    let want = bytes(&b.desc)?;
    written.find(|&r| {
        let a = resource(r);
        bytes(&a.desc) == Some(want)
            && matches!((made(a), made(b)), (Some(x), Some(y)) if !std::sync::Arc::ptr_eq(&x, &y))
    })
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        if made(self).is_some_and(|h| std::sync::Arc::strong_count(&h) > 2)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some(h) = made(self) {
            use windows::core::Interface;
            life::note(h.texture.as_raw() as usize, life::RELEASED, 0, life::holders(&h.texture));
        }
        crate::bindless::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension != BUFFER {
            if let Some(handle) = native_texture_handle(std::ptr::from_mut(self).cast()) {
                forget_dirty_texture_upload(handle);
            }
            let mut map = TEXTURES_AT.lock().unwrap_or_else(|e| e.into_inner());
            let at = self.data() as u64;
            if let Some(list) = map.get_mut(&at) {
                list.retain(|&r| r != std::ptr::from_ref::<Resource>(self) as usize);
                if list.is_empty() {
                    map.remove(&at);
                }
            }
        }
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // C81: a released range's tails are no longer readable. The same
        // footprint the title-address placement registered is removed.
        let len = footprint(&self.desc).map_or(0, |info| info.size);
        crate::descriptor::tail_watch::unregister(self.data() as u64, len);
    }
}

pub(crate) extern "system" fn create_committed(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::ResourceCreate);
    let result = create_committed_impl(this, heap, heap_flags, desc, state, clear, iid, out);
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        // SAFETY: read only to name the failing arguments; null is tolerated.
        let (dimension, width, format) = unsafe { desc.as_ref() }
            .map(|desc| {
                (
                    u64::from(desc.dimension),
                    desc.width,
                    u64::from(desc.format),
                )
            })
            .unwrap_or((0, 0, 0));
        telemetry::note_call_result(
            call_names::CREATE_COMMITTED_RESOURCE,
            result,
            [dimension, width, format],
        );
        if result == S_OK && out.is_null() {
            telemetry::note_call_failure(
                call_names::CREATE_COMMITTED_RESOURCE,
                result,
                [dimension, width, format],
            );
        }
    }
    // One line per guest query; the engine's own helpers pass a null device.
    if !this.is_null() {
        abi_trace::record(
            abi_trace::calls::CREATE_COMMITTED_RESOURCE,
            &resource_trace_values(desc, result, created_gpu_address(result, out)),
        );
    }
    result
}

/// The numeric words the resource-creation traces carry, in one documented
/// order: `[dimension, width, height, depth_or_array, format, hr, gpu_va]`.
fn resource_trace_values(desc: *const ResourceDesc, hr: HRESULT, gpu_va: u64) -> [u64; 7] {
    // SAFETY: read only for the numeric description; null is tolerated.
    let (dimension, width, height, depth_or_array, format) = unsafe { desc.as_ref() }
        .map(|desc| {
            (
                u64::from(desc.dimension),
                desc.width,
                u64::from(desc.height),
                u64::from(desc.depth_or_array_size),
                u64::from(desc.format),
            )
        })
        .unwrap_or((0, 0, 0, 0, 0));
    [
        dimension,
        width,
        height,
        depth_or_array,
        format,
        u64::from(hr as u32),
        gpu_va,
    ]
}

/// The GPU address a creation handed back, zero when it did not succeed.
fn created_gpu_address(hr: HRESULT, out: *const This) -> u64 {
    if hr != S_OK || out.is_null() {
        return 0;
    }
    // SAFETY: a successful creation wrote one of our resources there.
    resource(unsafe { *out }).data() as u64
}

#[allow(clippy::too_many_arguments)]
fn create_committed_impl(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind, desc.dimension) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from Grand Theft Auto VI's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::ResourceCreate);
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From Grand Theft Auto VI's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::ResourceCreate);
    // ADR-036: entry record, so a crash inside the creation is distinguishable
    // from a title that never reached the call at all.
    if !this.is_null() {
        let (dimension, width, height, format) = unsafe { desc.as_ref() }
            .map(|desc| {
                (
                    u64::from(desc.dimension),
                    desc.width,
                    u64::from(desc.height),
                    u64::from(desc.format),
                )
            })
            .unwrap_or((0, 0, 0, 0));
        abi_trace::record(
            "CreateAtAddressReq",
            &[address, dimension, width, height, format],
        );
    }
    let result = create_at_address_impl(this, address, desc, layout, clear, iid, out);
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        // SAFETY: read only to name the failing arguments; null is tolerated.
        let (dimension, width) = unsafe { desc.as_ref() }
            .map(|desc| (u64::from(desc.dimension), desc.width))
            .unwrap_or((0, 0));
        telemetry::note_call_result(
            call_names::CREATE_AT_ADDRESS,
            result,
            [address, dimension, width],
        );
        if result == S_OK && out.is_null() {
            telemetry::note_call_failure(
                call_names::CREATE_AT_ADDRESS,
                result,
                [address, dimension, width],
            );
        }
    }
    // The same answer surface as the committed/placed traces, so a diff can
    // line the address-placed creation up with the other two.
    if !this.is_null() {
        abi_trace::record(
            abi_trace::calls::CREATE_AT_ADDRESS,
            &resource_trace_values(desc, result, created_gpu_address(result, out)),
        );
    }
    result
}

fn create_at_address_impl(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let result = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    );
    if result == S_OK {
        // The title mapped this memory itself: it is not one of our heaps.
        // Remembering the range lets a refused bind say so by name instead of
        // reading like an `xmem` range this backend never created.
        if let Some(info) = footprint(&desc).filter(|info| info.size != 0) {
            note_created_range(CreatedRange {
                base: address,
                len: info.size,
                origin: CreatedRangeOrigin::AtAddress,
            });
            // C81: a title-placed resource's 64 KiB tails (the record's block).
            // Secondary: only host overlaps (or a fault inside the tail) name
            // it, so ordinary texture writes do not spend the report budget.
            crate::descriptor::tail_watch::register_resource(address, info.size);
        }
        #[cfg(any(windows, test, target_os = "macos"))]
        crate::native_metal::queue::install_created_range_resolver();
    }
    result
}

/// Device method 0xf0, `CreateReservedResource`.
///
/// Reserved (tiled) resources need `UpdateTileMappings`, which no queue in
/// this tree implements, so the export keeps the missing-table stub's answer
/// (`E_NOTIMPL`) and becomes measurable: the trace records the query, where a
/// bare stub left no guest-visible row. Implementing tiling is a separate
/// change, not an invented constant here.
pub(crate) extern "system" fn create_reserved(
    this: This,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    _iid: *const Iid,
    _out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::ResourceCreate);
    let hr = E_NOTIMPL;
    if !this.is_null() {
        abi_trace::record(
            abi_trace::calls::CREATE_RESERVED_RESOURCE,
            &resource_trace_values(desc, hr, 0),
        );
    }
    hr
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, Grand Theft Auto VI's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// shortcut: never released (one host texture per distinct address and
/// description viewed); release them when the title unmaps or reuses the
/// memory once streaming grows VRAM use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Console bytes of the placed textures [`texture_at`] made (they are never
/// released).
#[cfg(windows)]
pub(crate) static PLACED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Console bytes of a texture of resource description `desc` (as words).
#[cfg(windows)]
pub(crate) fn placed_size(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    (d.dimension != BUFFER).then(|| footprint(&d).map(|f| f.size)).flatten()
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // Words 1 and 13 are padding (stack bytes in the title's records).
    let mut desc = *desc;
    (desc[1], desc[13]) = (0, 0);
    let desc = &desc;
    // A resource whose memory's host texture was replaced since (one with
    // more uses) is made again, sharing the new one.
    // shortcut: the old one is kept (view heap slots made from it view its
    // host texture until the title rewrites them).
    if let Some(&r) = map.get(&(address, *desc))
        && current(r as This)
    {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    PLACED_BYTES.fetch_add(placed_size(desc).unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    map.insert((address, *desc), out as usize);
    // Its host texture is made without the map's lock: the textures of the
    // slots a submission's shaders read are made several at a time.
    drop(map);
    resource(out).host().is_some().then_some(out)
}

pub(crate) extern "system" fn create_placed(
    this: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::ResourceCreate);
    let result = create_placed_impl(this, heap, offset, desc, state, clear, iid, out);
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        // SAFETY: read only to name the failing arguments; null is tolerated.
        let (dimension, width) = unsafe { desc.as_ref() }
            .map(|desc| (u64::from(desc.dimension), desc.width))
            .unwrap_or((0, 0));
        telemetry::note_call_result(
            call_names::CREATE_PLACED_RESOURCE,
            result,
            [offset, dimension, width],
        );
        if result == S_OK && out.is_null() {
            telemetry::note_call_failure(
                call_names::CREATE_PLACED_RESOURCE,
                result,
                [offset, dimension, width],
            );
        }
    }
    // One line per guest query; the engine's own helpers pass a null device.
    if !this.is_null() {
        abi_trace::record(
            abi_trace::calls::CREATE_PLACED_RESOURCE,
            &resource_trace_values(desc, result, created_gpu_address(result, out)),
        );
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn create_placed_impl(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
///
/// A resource with no backing bytes has no pointer to hand over. The call used
/// to answer `S_OK` with a null data pointer, which turns the title's first
/// store through that pointer into a write to address zero (the
/// `+0x23cf683` fault of Boots 176–178). It now writes the null pointer *and*
/// answers a concrete failure, so a title that checks the `HRESULT` never
/// stores, and one that does not is named by
/// [`null_handle_refusals`](crate::native_metal::queue::null_handle_refusals).
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if this.is_null() {
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(std::ptr::null_mut()) };
        }
        #[cfg(any(windows, test, target_os = "macos"))]
        {
            let class = crate::native_metal::queue::null_handle_refusals::MAP_WITHOUT_RESOURCE;
            telemetry::note_call_failure(call_names::MAP, E_INVALIDARG, [0, 0, 0]);
            crate::native_metal::queue::null_handle_refusals::note(class);
        }
        return E_INVALIDARG;
    }
    if out.is_null() {
        // A residency query asks whether the memory is resident, not for the
        // pointer: nothing is written, so this is not a null pointer with
        // success.
        return S_OK;
    }
    let data = resource(this).data();
    if data.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null_mut()) };
        #[cfg(any(windows, test, target_os = "macos"))]
        {
            let class = crate::native_metal::queue::null_handle_refusals::MAP_WITHOUT_BACKING;
            telemetry::note_call_failure(call_names::MAP, E_OUTOFMEMORY, [0, 0, 0]);
            crate::native_metal::queue::null_handle_refusals::note(class);
        }
        return E_OUTOFMEMORY;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(data) };
    S_OK
}

extern "system" fn unmap(this: This, sub: u32, written: *const c_void) {
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        if this.is_null() {
            telemetry::note_call_failure(
                call_names::UNMAP,
                crate::object::S_OK,
                [u64::from(sub), 0, 0],
            );
        } else {
            note_mapped_texture_write(this, sub, written);
        }
    }
    #[cfg(not(any(windows, test, target_os = "macos")))]
    let _ = (this, sub, written);
}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    if this.is_null() {
        // No address exists for no resource, and this call has no `HRESULT` to
        // name it: zero plus a counted class is the only signal available.
        #[cfg(any(windows, test, target_os = "macos"))]
        {
            let class = crate::native_metal::queue::null_handle_refusals::ADDRESS_WITHOUT_RESOURCE;
            telemetry::note_call_failure(call_names::GET_GPU_VIRTUAL_ADDRESS, S_OK, [0, 0, 0]);
            crate::native_metal::queue::null_handle_refusals::note(class);
        }
        return 0;
    }
    let r = resource(this);
    let at = r.data() as u64;
    #[cfg(any(windows, test, target_os = "macos"))]
    if at == 0 {
        let class = crate::native_metal::queue::null_handle_refusals::ZERO_GPU_ADDRESS;
        telemetry::note_call_failure(
            call_names::GET_GPU_VIRTUAL_ADDRESS,
            S_OK,
            [
                u64::from(r.desc.dimension),
                r.desc.width,
                u64::from(r.desc.flags),
            ],
        );
        crate::native_metal::queue::null_handle_refusals::note(class);
    }
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => {
                let attributes = match m.allocation {
                    MemoryAllocation::Title(attributes, _) => Some(attributes),
                    _ => None,
                };
                format!("committed, attributes {attributes:?}")
            }
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    // One line per guest query: the address and whether it is a buffer or a
    // texture (`0` buffer, `1` texture), the class a diff compares.
    abi_trace::record(
        abi_trace::calls::GET_GPU_VIRTUAL_ADDRESS,
        &[at, u64::from(r.desc.dimension != BUFFER)],
    );
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// One CPU-written texture range waiting for the first bind that samples or
/// copies it (ADR-069, the guest half).
///
/// `handle` is the texture's guest memory base, the same identity kind 8
/// registers, and `guest_address` is the first scattered-free source row
/// inside it. The destination is the subresource (`mip_level`, `slice`) the
/// write named; the extent and origin are in texels, exactly as the wire
/// `CopyBufferToTexture` carries them.
#[cfg(any(windows, test, target_os = "macos"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PendingTextureUpload {
    /// Guest memory base, the kind 8 registration handle.
    pub(crate) handle: u64,
    /// Guest GPU virtual address of the first source row.
    pub(crate) guest_address: u64,
    /// Byte length of the pitched source rows.
    pub(crate) guest_len: u64,
    /// Source row pitch in bytes.
    pub(crate) bytes_per_row: u32,
    /// Destination box size in texels.
    pub(crate) extent: [u32; 3],
    /// Destination box origin in texels.
    pub(crate) origin: [u32; 3],
    /// Destination mip level.
    pub(crate) mip_level: u16,
    /// Destination array slice (0 for a 3D texture).
    pub(crate) slice: u16,
}

#[cfg(any(windows, test, target_os = "macos"))]
impl PendingTextureUpload {
    /// The wire upload request for the list this bind records under.
    pub(crate) fn request(
        &self,
        identity: victory_metal::wire::ListIdentity,
    ) -> crate::native_metal::copy::GuestTextureUpload {
        crate::native_metal::copy::GuestTextureUpload {
            guest_address: self.guest_address,
            guest_len: self.guest_len,
            list_id: identity.list_id,
            list_generation: identity.list_generation,
            destination: victory_metal::wire_v3::TextureSubresource {
                allocation_id: self.handle,
                // A resource has one identity for its life; kind 8 keys the
                // handle's registration by generation 1.
                generation: 1,
                mip_level: self.mip_level,
                slice: self.slice,
            },
            bytes_per_row: self.bytes_per_row,
            extent: self.extent,
            origin: self.origin,
        }
    }
}

/// One bind's worth of pending uploads: what was taken, and how many dirty
/// resources the per-submission cap left behind (counted, never silent).
#[cfg(any(windows, test, target_os = "macos"))]
#[derive(Debug, Default)]
pub(crate) struct PendingTextureUploadBatch {
    /// Pending uploads removed from the registry for this bind.
    pub(crate) uploads: Vec<PendingTextureUpload>,
    /// Dirty resources the cap left for a later submission.
    pub(crate) dropped: u64,
}

/// Distinct texture subresources whose CPU-written range is waiting for a
/// bind.
///
/// One entry per wire copy — the texture's guest handle, its mip, array slice
/// and depth plane. Writes to separate mips or planes before the first bind
/// need both carried, not just the newest. A second write to the same plane supersedes the
/// earlier range (the newest bytes are what guest memory holds) and is counted
/// as dropped. Bounded, so a title cannot grow it without limit.
#[cfg(any(windows, test, target_os = "macos"))]
const MAX_PENDING_TEXTURE_UPLOADS: usize = 1024;

/// The plane a pending upload writes: guest handle, mip, array slice, z.
#[cfg(any(windows, test, target_os = "macos"))]
type UploadKey = (u64, u16, u16, u32);

#[cfg(any(windows, test, target_os = "macos"))]
fn upload_key(upload: &PendingTextureUpload) -> UploadKey {
    (
        upload.handle,
        upload.mip_level,
        upload.slice,
        upload.origin[2],
    )
}

#[cfg(any(windows, test, target_os = "macos"))]
static PENDING_TEXTURE_UPLOADS: std::sync::Mutex<
    Option<std::collections::BTreeMap<UploadKey, PendingTextureUpload>>,
> = std::sync::Mutex::new(None);

#[cfg(any(windows, test, target_os = "macos"))]
fn pending_texture_uploads() -> std::sync::MutexGuard<
    'static,
    Option<std::collections::BTreeMap<UploadKey, PendingTextureUpload>>,
> {
    PENDING_TEXTURE_UPLOADS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Records (or supersedes) the pending upload of one texture subresource.
///
/// Returns `false` when the bounded registry is full: the write still reached
/// guest memory, but no later bind can carry it, so the caller names the
/// refusal. A write that replaces an earlier one to the same subresource before
/// a bind is counted as a dropped upload: the newest range is what guest memory
/// holds, and the earlier one is no longer a separate command. A write to a
/// *different* subresource of the same texture is a separate copy command and
/// is kept.
#[cfg(any(windows, test, target_os = "macos"))]
fn note_pending_texture_uploads(uploads: &[PendingTextureUpload]) -> bool {
    let mut map = pending_texture_uploads();
    let map = map.get_or_insert_with(std::collections::BTreeMap::new);
    // A validated box supplies each plane exactly once. Admit all of its new
    // planes together, so capacity exhaustion cannot partially queue a box.
    let new_planes = uploads
        .iter()
        .filter(|u| !map.contains_key(&upload_key(u)))
        .count();
    if new_planes > MAX_PENDING_TEXTURE_UPLOADS - map.len() {
        crate::list::census::note_texture_upload_dropped(uploads.len() as u64);
        return false;
    }
    for upload in uploads {
        if map.insert(upload_key(upload), upload.clone()).is_some() {
            crate::list::census::note_texture_upload_dropped(1);
        }
    }
    true
}

/// Takes up to `limit` pending uploads for `handles`, counting the rest as
/// dropped for this submission. The cap leaves them pending, so a later
/// submission retries rather than losing the write.
///
/// Every subresource of a named texture is a candidate: a bind of a texture
/// carries all of its dirty mips and slices that fit the cap. Allocates only
/// when the registry holds a write for one of `handles`.
#[cfg(any(windows, test, target_os = "macos"))]
pub(crate) fn take_dirty_texture_uploads(
    handles: &[u64],
    limit: usize,
) -> PendingTextureUploadBatch {
    let mut batch = PendingTextureUploadBatch::default();
    if handles.is_empty() {
        return batch;
    }
    let mut map = pending_texture_uploads();
    let Some(map) = map.as_mut() else {
        return batch;
    };
    if map.is_empty() {
        return batch;
    }
    let keys: Vec<UploadKey> = map
        .keys()
        .copied()
        .filter(|(handle, _, _, _)| handles.contains(handle))
        .collect();
    for key in keys {
        if batch.uploads.len() >= limit {
            batch.dropped += 1;
            continue;
        }
        if let Some(upload) = map.remove(&key) {
            batch.uploads.push(upload);
        }
    }
    if batch.dropped > 0 {
        crate::list::census::note_texture_upload_dropped(batch.dropped);
    }
    batch
}

/// Puts an upload back after its command was refused, unless a newer write
/// already superseded it.
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(dead_code)] // used by the Windows list bind path only
pub(crate) fn restore_dirty_texture_upload(upload: PendingTextureUpload) {
    let key = upload_key(&upload);
    let mut map = pending_texture_uploads();
    let map = map.get_or_insert_with(std::collections::BTreeMap::new);
    if map.len() < MAX_PENDING_TEXTURE_UPLOADS {
        map.entry(key).or_insert(upload);
    }
}

/// Forgets every pending upload of a texture when the resource goes (a reused
/// guest address must not inherit another resource's writes).
#[cfg(any(windows, test, target_os = "macos"))]
#[allow(dead_code)] // `Resource::drop` is the Windows object path
fn forget_dirty_texture_upload(handle: u64) {
    if let Some(map) = pending_texture_uploads().as_mut() {
        map.retain(|&(pending, _, _, _), _| pending != handle);
    }
}

/// The registry size (tests).
#[cfg(all(test, any(windows, test, target_os = "macos")))]
pub(crate) fn pending_texture_upload_count() -> usize {
    pending_texture_uploads().as_ref().map_or(0, std::collections::BTreeMap::len)
}

/// Clears the registry (tests).
#[cfg(all(test, any(windows, test, target_os = "macos")))]
pub(crate) fn reset_dirty_texture_uploads() {
    *pending_texture_uploads() = None;
    // The identity map is process-wide, and tests reuse freed guest pages.
    // Clear it with the uploads so one test's shape never renames another's.
    #[cfg(any(windows, test))]
    NATIVE_TEXTURE_IDENTITIES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset();
}

/// Inserts a synthetic pending upload (tests).
#[cfg(all(test, any(windows, test, target_os = "macos")))]
pub(crate) fn note_pending_texture_upload_for_test(handle: u64) {
    let _ = note_pending_texture_uploads(&[PendingTextureUpload {
        handle,
        guest_address: handle.saturating_add(64),
        guest_len: 4,
        bytes_per_row: 4,
        extent: [1, 1, 1],
        origin: [0, 0, 0],
        mip_level: 0,
        slice: 0,
    }]);
}

/// The formats the xmem -> host texture seam can carry (ADR-069): every
/// single-plane texel format the console layout table knows, because the seam
/// carries one pitched range of whole elements and [`element`] already says
/// how large one element is.
///
/// The earlier form was a hand-picked list (RGBA8, RGBA16F, BC1/BC3), so Boot
/// #48 refused an A8_UNORM (`65`) and an RGBA32F (`2`) write for a reason that
/// was the list's, not the seam's. Depth/stencil formats (two planes for the
/// stencil ones) and the packed 4:2:2 / video rows have no one-texel-per-element
/// linear range, so both stay named refusals.
#[cfg(any(windows, test, target_os = "macos"))]
fn upload_texel_layout(format: u32) -> Option<(u64, u64)> {
    /// Depth/stencil formats: the stencil families are two planes and the
    /// rest are depth planes, so none is one pitched row range of sampled
    /// colour. They stay named refusals.
    const DEPTH_FORMATS: [u32; 13] =
        [19, 20, 21, 22, 40, 44, 45, 46, 47, 55, 118, 119, 120];
    /// R8G8_B8G8_UNORM, G8R8_G8B8_UNORM (packed 4:2:2 texel pairs) and AYUV.
    const NO_LINEAR_ROW: [u32; 3] = [67, 68, 99];
    if DEPTH_FORMATS.contains(&format) || NO_LINEAR_ROW.contains(&format) {
        return None;
    }
    element(format)
}

/// Why one CPU write could not become a host texture upload.
#[cfg(any(windows, test, target_os = "macos"))]
enum TextureWriteRefusal {
    /// The format has no CPU texel layout in the seam.
    Format(u32),
    /// A shape or layout the one-pitched-range seam cannot express.
    Named(&'static str),
}

#[cfg(any(windows, test, target_os = "macos"))]
impl TextureWriteRefusal {
    /// The fixed census reason this write refusal is counted under.
    ///
    /// The `Named` strings stay the log's detail; this is the bounded
    /// vocabulary the cumulative census publishes, so a boot can sum the
    /// classes instead of matching free text.
    fn census_reason(&self) -> crate::list::census::UploadRefusal {
        use crate::list::census::UploadRefusal as Reason;
        match self {
            Self::Format(_) => Reason::FormatUnsupported,
            Self::Named(why) => {
                if why.starts_with("the texture's console layout is not linear") {
                    Reason::LayoutNotLinear
                } else if *why == "the pending upload registry is full" {
                    Reason::RegistryFull
                } else if why.contains("overflow")
                    || why.contains("does not fit the host address size")
                {
                    Reason::RangeOverflow
                } else if why.contains("no texel range")
                    || why.contains("not a texture")
                    || why.contains("no console layout")
                    || why.contains("no guest memory range")
                    || why.contains("no resource")
                {
                    Reason::NoGuestRange
                } else if why.contains("box")
                    || why.contains("pitch")
                    || why.contains("depth")
                    || why.contains("block")
                {
                    Reason::ShapeUnsupported
                } else {
                    Reason::RangeInvalid
                }
            }
        }
    }
}

/// Counts and (once per named reason or format) logs one refused CPU write.
#[cfg(any(windows, test, target_os = "macos"))]
fn refuse_texture_write(refusal: TextureWriteRefusal) {
    crate::list::census::note_texture_upload_refused(refusal.census_reason());
    match refusal {
        TextureWriteRefusal::Format(format) => {
            static SEEN: std::sync::Mutex<Option<std::collections::BTreeSet<u32>>> =
                std::sync::Mutex::new(None);
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.get_or_insert_with(std::collections::BTreeSet::new).insert(format) {
                tracing::warn!(
                    format,
                    "VICTORY_BACKEND=metal: WriteToSubresource names a format the CPU texture \
                     upload seam cannot express; the write is a counted refusal"
                );
            }
        }
        TextureWriteRefusal::Named(reason) => {
            static SEEN: std::sync::Mutex<Option<std::collections::BTreeSet<&'static str>>> =
                std::sync::Mutex::new(None);
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.get_or_insert_with(std::collections::BTreeSet::new).insert(reason) {
                tracing::warn!(
                    reason,
                    "VICTORY_BACKEND=metal: WriteToSubresource is a counted refusal"
                );
            }
        }
    }
}

/// Writes one subresource box from CPU memory into the texture's guest range
/// and records the linear upload a later bind can carry.
///
/// The destination is the console layout the texture was created with, so a
/// swizzled texture gets its texels at the addresses its GPU expects. The host
/// seam carries one pitched range of linear rows per depth plane. A non-linear
/// console layout still reaches guest memory but is refused for host upload.
#[cfg(any(windows, test, target_os = "macos"))]
fn write_texture_subresource(
    this: This,
    subresource: u32,
    box_: *const u8,
    data: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
) -> Result<(), TextureWriteRefusal> {
    use victory_formats::texture::Swizzle;

    let (base, desc) = texture_memory(this)
        .ok_or(TextureWriteRefusal::Named("the object is not a texture"))?;
    let Some((element, block)) = upload_texel_layout(desc.format) else {
        return Err(TextureWriteRefusal::Format(desc.format));
    };
    let Ok(block) = u32::try_from(block) else {
        return Err(TextureWriteRefusal::Format(desc.format));
    };
    if data.is_null() {
        return Err(TextureWriteRefusal::Named(
            "the CPU source pointer is null",
        ));
    }
    let (handle, mip, slice, extent) = texture_subresource(this, subresource)
        .ok_or(TextureWriteRefusal::Named(
            "the subresource index names no texel range",
        ))?;
    if base.is_null() || handle == 0 {
        return Err(TextureWriteRefusal::Named(
            "the texture has no guest memory range",
        ));
    }
    let texture = texture_layout(&desc).ok_or(TextureWriteRefusal::Named(
        "the texture description has no console layout",
    ))?;
    let plane = &texture.planes[0];
    let layout = &plane.layout;
    let linear = layout.desc.swizzle == Swizzle::LINEAR;

    // A null box is the whole subresource. A title box is
    // [left, top, front, right, bottom, back] in texels.
    let whole = [0, 0, 0, extent[0], extent[1], extent[2]];
    // SAFETY: the title passes a box or null; a `D3D12_BOX` is six `u32`s.
    let [left, top, front, right, bottom, back] = if box_.is_null() {
        whole
    } else {
        unsafe { box_.cast::<[u32; 6]>().read_unaligned() }
    };
    if right <= left || bottom <= top || back <= front {
        return Err(TextureWriteRefusal::Named("the CPU write box is empty"));
    }
    if right > extent[0] || bottom > extent[1] || back > extent[2] {
        return Err(TextureWriteRefusal::Named(
            "the CPU write box leaves its subresource",
        ));
    }
    if block == 4
        && (left % 4 != 0 || top % 4 != 0 || right % 4 != 0 || bottom % 4 != 0)
    {
        return Err(TextureWriteRefusal::Named(
            "a block-compressed CPU write must cover whole 4x4 blocks",
        ));
    }
    let blocks_x = (right - left).div_ceil(block);
    let blocks_y = (bottom - top).div_ceil(block);
    let box_row_bytes = u64::from(blocks_x) * element;
    if u64::from(row_pitch) < box_row_bytes {
        return Err(TextureWriteRefusal::Named(
            "the CPU row pitch is smaller than one box row",
        ));
    }
    if back - front > 1
        && u64::from(depth_pitch)
            < u64::from(row_pitch) * u64::from(bottom - top)
    {
        return Err(TextureWriteRefusal::Named(
            "the CPU depth pitch is smaller than one box",
        ));
    }

    // Copy every texel to the address the console layout gives it. For a
    // linear layout this is one pitched block of rows; for a swizzled one it
    // is the scatter the GPU itself reads.
    for z in front..back {
        let z_index = if desc.dimension == TEXTURE_3D {
            z
        } else {
            u32::from(slice)
        };
        for row in 0..blocks_y {
            for column in 0..blocks_x {
                let destination = layout
                    .offset(mip.into(), left / block + column, top / block + row, z_index)
                    .map_err(|_| {
                        TextureWriteRefusal::Named(
                            "a box texel has no address in the console layout",
                        )
                    })?;
                let destination = plane
                    .offset
                    .checked_add(destination)
                    .filter(|end| (*end).saturating_add(element) <= texture.size)
                    .ok_or(TextureWriteRefusal::Named(
                        "a box texel leaves the texture's guest memory",
                    ))?;
                let source = u64::from(z - front) * u64::from(depth_pitch)
                    + u64::from(row) * u64::from(row_pitch)
                    + u64::from(column) * element;
                let (Ok(destination), Ok(source)) =
                    (usize::try_from(destination), usize::try_from(source))
                else {
                    return Err(TextureWriteRefusal::Named(
                        "a box texel offset does not fit the host address size",
                    ));
                };
                // SAFETY: the destination was checked against the texture's
                // layout size and the source against the caller's pitches;
                // the title's `pSrcData` names readable memory (D3D12 contract).
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.add(source),
                        base.cast_mut().add(destination),
                        element as usize,
                    );
                }
            }
        }
    }

    if !linear {
        return Err(TextureWriteRefusal::Named(
            "the texture's console layout is not linear; the upload seam carries \
             linear pitched rows only (the write reached guest memory)",
        ));
    }

    note_subresource_uploads(
        this,
        handle,
        &desc,
        &texture,
        mip,
        slice,
        [left, top, front, right, bottom, back],
    )
}

#[cfg(any(windows, test, target_os = "macos"))]
fn note_subresource_uploads(
    this: This,
    handle: u64,
    desc: &ResourceDesc,
    texture: &texture::Texture,
    mip: u16,
    slice: u16,
    [left, top, front, right, bottom, back]: [u32; 6],
) -> Result<(), TextureWriteRefusal> {
    let depth = back - front;
    if depth as usize > MAX_PENDING_TEXTURE_UPLOADS {
        return Err(TextureWriteRefusal::Named(
            "the pending upload registry is full",
        ));
    }
    #[cfg(any(windows, test))]
    let native_handle = native_texture_handle(this).unwrap_or(handle);
    #[cfg(not(any(windows, test)))]
    let native_handle = {
        let _ = this;
        handle
    };
    let plan = |z| {
        let mut upload = plan_subresource_upload(
            handle,
            desc,
            texture,
            mip,
            slice,
            [left, top, z, right, bottom, z + 1],
        )?;
        upload.handle = native_handle;
        Ok(upload)
    };
    let recorded = if depth == 1 {
        note_pending_texture_uploads(&[plan(front)?])
    } else {
        let uploads = (front..back).map(plan).collect::<Result<Vec<_>, _>>()?;
        note_pending_texture_uploads(&uploads)
    };
    if !recorded {
        return Err(TextureWriteRefusal::Named(
            "the pending upload registry is full",
        ));
    }
    Ok(())
}

/// The one pitched range a linear subresource box becomes on the wire.
///
/// `texture` is the console layout of `desc` and `box6` a validated
/// `[left, top, front, right, bottom, back]` in texels of subresource
/// `(mip, slice)`. Nothing is read or written here — the caller owns how the
/// texels reached guest memory — so a mapped write and a CPU copy share one
/// plan. A swizzled layout, a box deeper than the one depth slice a wire copy
/// carries, a mip with no console layout or an overflowing address is a named
/// refusal, never an approximation.
#[cfg(any(windows, test, target_os = "macos"))]
fn plan_subresource_upload(
    handle: u64,
    desc: &ResourceDesc,
    texture: &texture::Texture,
    mip: u16,
    slice: u16,
    box6: [u32; 6],
) -> Result<PendingTextureUpload, TextureWriteRefusal> {
    use victory_formats::texture::Swizzle;

    let Some((element, block)) = upload_texel_layout(desc.format) else {
        return Err(TextureWriteRefusal::Format(desc.format));
    };
    let Ok(block) = u32::try_from(block) else {
        return Err(TextureWriteRefusal::Format(desc.format));
    };
    let plane = &texture.planes[0];
    let layout = &plane.layout;
    if layout.desc.swizzle != Swizzle::LINEAR {
        return Err(TextureWriteRefusal::Named(
            "the texture's console layout is not linear; the upload seam carries \
             linear pitched rows only (the write reached guest memory)",
        ));
    }
    let [left, top, front, right, bottom, back] = box6;
    if back.saturating_sub(front) != 1 {
        return Err(TextureWriteRefusal::Named(
            "a guest upload covers exactly one destination depth slice",
        ));
    }

    let blocks_x = (right - left).div_ceil(block);
    let blocks_y = (bottom - top).div_ceil(block);
    let box_row_bytes = u64::from(blocks_x) * element;
    let pitch = u64::from(
        layout
            .mips
            .get(mip as usize)
            .ok_or(TextureWriteRefusal::Named(
                "the mip level has no console layout",
            ))?
            .pitch,
    ) * element;
    let pitch = u32::try_from(pitch).map_err(|_| {
        TextureWriteRefusal::Named("the source row pitch does not fit the wire")
    })?;
    let z_index = if desc.dimension == TEXTURE_3D {
        front
    } else {
        u32::from(slice)
    };
    let first_row = layout
        .offset(mip.into(), left / block, top / block, z_index)
        .map_err(|_| {
            TextureWriteRefusal::Named("the box origin has no address in the console layout")
        })?;
    let guest_address = handle
        .checked_add(plane.offset)
        .and_then(|address| address.checked_add(first_row))
        .ok_or(TextureWriteRefusal::Named("the upload address overflows"))?;
    let rows = u64::from(blocks_y);
    let guest_len = u64::from(pitch)
        .checked_mul(rows - 1)
        .and_then(|pitched| pitched.checked_add(box_row_bytes))
        .ok_or(TextureWriteRefusal::Named("the upload byte range overflows"))?;
    Ok(PendingTextureUpload {
        handle,
        guest_address,
        guest_len,
        bytes_per_row: pitch,
        extent: [right - left, bottom - top, 1],
        origin: [
            left,
            top,
            if desc.dimension == TEXTURE_3D { front } else { 0 },
        ],
        mip_level: mip,
        slice,
    })
}

/// Records the upload a title's mapped write of a texture leaves behind.
///
/// A console heap is unified memory, so a title may `Map` a *texture* and write
/// its texels through the returned pointer. Those bytes are in guest memory and
/// the host texture has none of them: only the pending-upload seam carries
/// them. `Unmap` is therefore the only place that can see the write, and its
/// `pWrittenRange` says whether one happened (`NULL` is D3D12's "the whole
/// resource", an empty range means nothing was written).
///
/// The whole subresource the call names is recorded — a byte range inside a
/// console layout is not texel-addressable — so a linear texture becomes one
/// pitched copy per depth plane. Nonlinear layouts and unsupported formats
/// are counted refusals, as in `WriteToSubresource`. Nothing is copied: the title's own bytes are
/// already the guest range the host reads.
///
/// A readback texture is the one heap this seam must not touch: there the
/// *host* writes guest memory, so its contents are a copy of GPU work, not a
/// title write, and uploading them back would only replay the readback.
#[cfg(any(windows, test, target_os = "macos"))]
fn note_mapped_texture_write(this: This, subresource: u32, written: *const c_void) {
    if !written.is_null() {
        // SAFETY: the title passes a `D3D12_RANGE` (two `usize`s) or null.
        let [begin, end] = unsafe { written.cast::<[usize; 2]>().read_unaligned() };
        if begin >= end {
            return;
        }
    }
    if this.is_null() {
        return;
    }
    if resource(this).heap.kind == READBACK_HEAP {
        return;
    }
    let (base, desc) = match texture_memory(this) {
        Some(memory) => memory,
        // Buffers are not this seam: the host reads their share file directly.
        None => return,
    };
    let Some((handle, mip, slice, extent)) = texture_subresource(this, subresource) else {
        refuse_texture_write(TextureWriteRefusal::Named(
            "the mapped subresource index names no texel range",
        ));
        return;
    };
    if base.is_null() || handle == 0 {
        refuse_texture_write(TextureWriteRefusal::Named(
            "the mapped texture has no guest memory range",
        ));
        return;
    }
    let Some(texture) = texture_layout(&desc) else {
        refuse_texture_write(TextureWriteRefusal::Named(
            "the mapped texture description has no console layout",
        ));
        return;
    };
    let whole = [0, 0, 0, extent[0], extent[1], extent[2]];
    if let Err(refusal) = note_subresource_uploads(this, handle, &desc, &texture, mip, slice, whole) {
        refuse_texture_write(refusal);
    }
}

/// `WriteToSubresource` (slot 12): the CPU writes a resource's memory
/// directly.
///
/// The call returns void, so no HRESULT can carry a refusal. The bytes are
/// copied into the texture's guest range at the address the console layout
/// gives each texel, and a linear subresource is recorded as a pending upload
/// for the first bind that samples or copies it (ADR-069). A format, layout or
/// box the one-pitched-range seam cannot express is a named, counted refusal:
/// `guest_texture_upload_refused` in the command census, logged once per
/// format or reason, never a silent no-op.
extern "system" fn write_to_subresource(
    this: This,
    subresource: u32,
    box_: *const u8,
    data: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
) {
    let _upload = crate::guest_timing::guard(crate::guest_timing::Bucket::CopyUpload);
    #[cfg(any(windows, test, target_os = "macos"))]
    {
        let entry = crate::list::census::enter(
            crate::list::census::Method::WriteSubresource,
            [
                u64::from(subresource),
                u64::from(row_pitch),
                u64::from(depth_pitch),
                u64::from(!box_.is_null()),
            ],
        );
        if this.is_null() {
            refuse_texture_write(TextureWriteRefusal::Named(
                "WriteToSubresource has no resource",
            ));
            entry.refused();
            return;
        }
        match write_texture_subresource(this, subresource, box_, data, row_pitch, depth_pitch) {
            // A CPU write is not a wire command: it is handled without one,
            // and the bind that samples the texture records the copy.
            Ok(()) => entry.dismissed(),
            Err(refusal) => {
                refuse_texture_write(refusal);
                entry.refused();
            }
        }
    }
    #[cfg(not(any(windows, test, target_os = "macos")))]
    {
        let _ = (this, subresource, box_, data, row_pitch, depth_pitch);
        crate::list::census::enter(
            crate::list::census::Method::WriteSubresource,
            [
                u64::from(subresource),
                u64::from(row_pitch),
                u64::from(depth_pitch),
                u64::from(!box_.is_null()),
            ],
        )
        .dropped();
    }
}

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[12] = write_to_subresource as *const (); // 0x60
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

/// A plain 2D texture description for tests: `dimension` 3, one mip, one
/// array layer, `flags` as the title would pass them.
#[cfg(test)]
pub(crate) fn test_texture_desc(width: u64, height: u32, format: u32, flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    }
}

/// A texture resource the title placed at `address` (the at-address creation).
///
/// This is the class of texture that has no creation-time registration when
/// `desc.flags == 0`; the guest handle is `address` itself (ADR-054).
#[cfg(test)]
pub(crate) fn test_texture_at_address(desc: ResourceDesc, address: u64) -> This {
    let mut out = std::ptr::null();
    let hr = create_at_address_impl(
        std::ptr::null(),
        address,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn a_null_view_has_no_alias_source() {
        assert_eq!(alias_source(std::ptr::null()), None);
    }

    /// A resource whose backing address is null has no pointer to hand over.
    /// `Map` used to answer `S_OK` with that null pointer, which turns the
    /// title's first store into a write to address zero (the `+0x23cf683`
    /// fault). It now writes the null pointer *and* fails with a concrete
    /// `HRESULT`, counted and named by class.
    #[test]
    fn mapping_a_null_data_resource_fails_and_names_its_class() {
        use crate::native_metal::queue::null_handle_refusals;
        let desc = buffer(64);
        let resource = Box::new(Resource {
            object: Object::new(&RESOURCE_FUNCTIONS),
            desc,
            heap: PROPERTIES,
            heap_flags: 0,
            backing: Backing::Address(std::ptr::null_mut()),
            #[cfg(windows)]
            host: std::sync::Mutex::new(None),
            #[cfg(windows)]
            made_with: (0, None),
        });
        let this: This = Box::into_raw(resource) as This;

        let telemetry = crate::native_metal::telemetry::global();
        telemetry.reset_call_failures();
        let before = null_handle_refusals::counts();
        let mut mapped = 0x1usize as *mut u8;
        let hr = map(this, 0, std::ptr::null(), &mut mapped);

        assert_eq!(
            hr, E_OUTOFMEMORY,
            "a null data pointer is a concrete failure, never S_OK"
        );
        assert!(mapped.is_null(), "the failed Map writes the null pointer");
        assert_eq!(telemetry.call_failure_count(), 1);
        assert_eq!(
            telemetry.first_call_failure().map(|failure| failure.name),
            Some(crate::native_metal::telemetry::call_names::MAP)
        );
        assert_eq!(
            telemetry.call_failure_histogram(),
            std::collections::BTreeMap::from([(
                crate::native_metal::telemetry::call_names::MAP,
                1
            )])
        );
        let after = null_handle_refusals::counts();
        assert_eq!(
            after[null_handle_refusals::MAP_WITHOUT_BACKING],
            before[null_handle_refusals::MAP_WITHOUT_BACKING] + 1,
            "the refusal is counted under its own class"
        );

        // A residency-only query (a null `out`) writes nothing and stays
        // `S_OK`: it is not a null pointer handed over with success.
        assert_eq!(
            map(this, 0, std::ptr::null(), std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(
            null_handle_refusals::counts()[null_handle_refusals::MAP_WITHOUT_BACKING],
            after[null_handle_refusals::MAP_WITHOUT_BACKING],
            "a residency query is not a second refusal"
        );

        // SAFETY: made by `Box::into_raw` just above.
        unsafe { drop(Box::from_raw(this.cast_mut().cast::<Resource>())) };
    }

    /// A `Map` on no resource is an invalid argument, not a null dereference
    /// inside this DLL and not a success.
    #[test]
    fn mapping_a_null_resource_is_invalid_and_counted() {
        use crate::native_metal::queue::null_handle_refusals;
        let before = null_handle_refusals::counts();
        let mut mapped = 0x1usize as *mut u8;
        let hr = map(std::ptr::null(), 0, std::ptr::null(), &mut mapped);
        assert_eq!(hr, E_INVALIDARG);
        assert!(mapped.is_null(), "the failed Map writes the null pointer");
        let after = null_handle_refusals::counts();
        assert_eq!(
            after[null_handle_refusals::MAP_WITHOUT_RESOURCE],
            before[null_handle_refusals::MAP_WITHOUT_RESOURCE] + 1
        );
    }

    /// A GPU address of zero is the only signal this call has (it returns a
    /// `u64`, not an `HRESULT`), so it is counted and named; no resource is
    /// dereferenced when there is none.
    #[test]
    fn a_zero_gpu_address_is_named_by_class() {
        use crate::native_metal::queue::null_handle_refusals;
        assert_eq!(gpu_address(std::ptr::null()), 0);
        let before = null_handle_refusals::counts();
        assert_eq!(gpu_address(std::ptr::null()), 0);
        let after = null_handle_refusals::counts();
        assert_eq!(
            after[null_handle_refusals::ADDRESS_WITHOUT_RESOURCE],
            before[null_handle_refusals::ADDRESS_WITHOUT_RESOURCE] + 1
        );
    }

    #[test]
    fn a_regions_rows_in_a_footprint() {
        // R32_FLOAT (41) 100x8x1, pitch 512.
        let f = PlacedFootprint { offset: 4096, format: 41, width: 100, height: 8, depth: 1, row_pitch: 512 };
        assert_eq!(f.rows([2, 3, 0], [10, 2, 1]), Some(vec![(3 * 512 + 8, 40), (4 * 512 + 8, 40)]));
        assert_eq!(f.rows([95, 0, 0], [10, 1, 1]), None, "past the width");
        // BC1 (71) 16x16, 8 bytes a 4x4 block, pitch 256: a block row per 4 texel rows.
        let bc = PlacedFootprint { offset: 0, format: 71, width: 16, height: 16, depth: 1, row_pitch: 256 };
        assert_eq!(bc.rows([4, 4, 0], [8, 8, 1]), Some(vec![(256 + 8, 16), (2 * 256 + 8, 16)]));
    }
    use crate::object::slot;

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    /// The title's SDR-presented FP16 back-buffer (`DXGI_FORMAT` 10,
    /// `R16G16B16A16_FLOAT`) maps to kind 8 host format code 9. Boot #1
    /// refused it as "format has no host code"; 2560x1440 must now register,
    /// including as a plain colour render target (flag `0x1`), which the old
    /// `0x4 | 0x8 | 0x10` mask skipped.
    #[test]
    fn a_fp16_present_target_registers_with_host_code_9() {
        let desc = ResourceDesc {
            flags: 0x1, // ALLOW_RENDER_TARGET
            ..texture(2560, 1440, 10, 1)
        };
        assert_eq!(native_texture_registration(&desc), Some(Ok((1, 9, 1))));
    }

    /// Boot #2b's compute-storage target (`DXGI_FORMAT` 42, R32_UINT, a UAV
    /// target with flags 0x4) maps to kind 8 host code 10; its signed sibling
    /// 43 (R32_SINT) maps to 11. A UAV is usage code 3 (storage), not a
    /// colour attachment: the flag names `ALLOW_UNORDERED_ACCESS`.
    #[test]
    fn an_r32_uint_storage_target_registers_with_host_code_10() {
        let desc = ResourceDesc {
            flags: 0x4,
            ..texture(1280, 720, 42, 1)
        };
        assert_eq!(native_texture_registration(&desc), Some(Ok((1, 10, 3))));
        let signed = ResourceDesc { format: 43, ..desc };
        assert_eq!(native_texture_registration(&signed), Some(Ok((1, 11, 3))));
    }

    /// The first-bind path (`texture_table_registration`'s codes) names the
    /// same formats for a UAV: storage usage 3 with code 10/11. No GPU is
    /// needed to prove the binding descriptor.
    #[test]
    fn an_r32_uint_storage_texture_binds_with_the_same_codes() {
        let desc = ResourceDesc {
            flags: 0x4,
            ..texture(1280, 720, 42, 1)
        };
        assert_eq!(texture_registration_codes(&desc, 3), Ok((1, 10, 3)));
        let signed = ResourceDesc { format: 43, ..desc };
        assert_eq!(texture_registration_codes(&signed, 3), Ok((1, 11, 3)));
    }

    /// A typeless `R16_TYPELESS` resource the title declares as depth must be
    /// registered with its concrete depth format: the host refuses a colour
    /// format as a depth attachment (Boot #24's 300 refusals).
    #[test]
    fn a_typeless_depth_target_registers_with_its_concrete_depth_format() {
        let desc = ResourceDesc {
            flags: 0x2,
            ..texture(512, 512, 53, 1)
        };
        assert_eq!(native_texture_registration(&desc), Some(Ok((1, 54, 2))));
        let r32 = ResourceDesc { format: 39, ..desc };
        assert_eq!(native_texture_registration(&r32), Some(Ok((1, 7, 2))));
        // A colour resource keeps its colour code even with a depth-shaped
        // name: only the ALLOW_DEPTH_STENCIL flag selects the depth format.
        let colour = ResourceDesc { flags: 0x1, ..desc };
        assert_eq!(native_texture_registration(&colour), Some(Ok((1, 4, 1))));
    }

    /// Boot #11's failing at-address target: a 33x33x33 `R16G16B16A16_FLOAT`
    /// (DXGI 10) volume with `ALLOW_UNORDERED_ACCESS` (`0x4`) at guest
    /// `0xe2e190000`. It used to be sent as usage 1 (colour attachment), which
    /// the host's `TextureDesc::validate` D3 arm refuses ("3D textures cannot
    /// be render or depth attachments here"), turning CreateAtAddress into
    /// E_FAIL. It must be usage 3 (unordered) with every other argument
    /// matching the description, and a host refusal must not fail creation.
    #[test]
    fn boot_11_fp16_volume_target_registers_as_unordered_access() {
        let desc = ResourceDesc {
            dimension: 4, // TEXTURE_3D
            depth_or_array_size: 33,
            flags: 0x4,
            ..texture(33, 33, 10, 1)
        };
        assert_eq!(native_texture_registration(&desc), Some(Ok((5, 9, 3))));
        let request = native_texture_request(0xe2e_190000u64, &desc)
            .expect("a target texture")
            .expect("DXGI 10 has a host code");
        assert_eq!(
            request,
            NativeTextureRegistration {
                id: 0xe2e_190000u64,
                generation: 1,
                dimension: 5, // D3
                format: 9,    // Rgba16Float
                usage: 3,     // unordered access
                sample_count: 1,
                width: 33,
                height: 33,
                depth: 33,
                mip_levels: 1,
                array_layers: 1,
            }
        );
        let before = texture_registration_refusals();
        let before_class = crate::native_metal::queue::null_handle_refusals::counts();
        let mut seen = None;
        let hr = settle_native_texture_registration(
            target_texture_shape(0xe2e_190000u64, &desc),
            Some(Ok(request)),
            |sent| {
                seen = Some(sent);
                Ok((false, Some("the host refused the registration".to_string())))
            },
        );
        assert_eq!(
            hr, S_FALSE,
            "a host refusal is a counted degradation on a valid resource, not success"
        );
        assert_eq!(seen, Some(request), "the request reached the registration");
        assert_eq!(texture_registration_refusals(), before + 1);
        let after_class = crate::native_metal::queue::null_handle_refusals::counts();
        let index =
            crate::native_metal::queue::null_handle_refusals::TEXTURE_REGISTRATION_REFUSED;
        assert_eq!(
            after_class[index],
            before_class[index] + 1,
            "the refusal is counted under its own class"
        );
    }

    /// A format the host cannot view (DXGI 6, `R32G32B32_FLOAT`: Metal has no
    /// 3-channel format) is a named refusal at creation, not E_FAIL: the
    /// resource exists and its first bind refuses explicitly.
    #[test]
    fn a_format_the_host_cannot_view_is_a_named_refusal_not_a_creation_failure() {
        let desc = ResourceDesc {
            flags: 0x4,
            ..texture(2560, 1440, 6, 1)
        };
        let request = native_texture_request(0x1234, &desc);
        assert_eq!(
            request,
            Some(Err("texture registration: format has no host code"))
        );
        let before = texture_registration_refusals();
        let hr = settle_native_texture_registration(
            target_texture_shape(0x1234, &desc),
            request,
            |_| panic!("a format with no host code must not reach register_texture"),
        );
        assert_eq!(
            hr, S_FALSE,
            "a description with no host code is a counted degradation too"
        );
        assert_eq!(texture_registration_refusals(), before + 1);
    }

    /// A 2D array target passes its layer count (not 1), dimension D2Array
    /// (code 2) and depth 1; a 3D target passes its depth and one layer.
    #[test]
    fn a_2d_array_target_passes_its_array_layers() {
        for layers in [2u16, 6, 12] {
            let desc = ResourceDesc {
                depth_or_array_size: layers,
                flags: 0x1,
                ..texture(256, 256, 28, 1)
            };
            assert_eq!(native_texture_registration(&desc), Some(Ok((2, 0, 1))));
            let request = native_texture_request(0x1000, &desc)
                .expect("a target texture")
                .expect("DXGI 28 has a host code");
            assert_eq!(
                (request.dimension, request.depth, request.array_layers),
                (2, 1, layers)
            );
        }
        let volume = ResourceDesc {
            dimension: 4,
            depth_or_array_size: 4,
            flags: 0x4,
            ..texture(64, 64, 10, 1)
        };
        let request = native_texture_request(0x1000, &volume)
            .expect("a target texture")
            .expect("DXGI 10 has a host code");
        assert_eq!(
            (request.dimension, request.depth, request.array_layers),
            (5, 4, 1)
        );
    }

    /// Only the target flags name a kind 8 usage: render target 1, depth 2,
    /// unordered 3; `DENY_SHADER_RESOURCE` (0x8) and the unassigned 0x10 are
    /// not write uses.
    #[test]
    fn only_target_flags_name_a_usage_code() {
        let rgb = texture(64, 64, 28, 1);
        let depth = texture(64, 64, 40, 1);
        assert_eq!(
            native_texture_registration(&ResourceDesc { flags: 0x1, ..rgb }),
            Some(Ok((1, 0, 1)))
        );
        assert_eq!(
            native_texture_registration(&ResourceDesc { flags: 0x2, ..depth }),
            Some(Ok((1, 7, 2)))
        );
        assert_eq!(
            native_texture_registration(&ResourceDesc { flags: 0x4, ..rgb }),
            Some(Ok((1, 0, 3)))
        );
        assert_eq!(
            native_texture_registration(&ResourceDesc { flags: 0x8, ..rgb }),
            None
        );
        assert_eq!(
            native_texture_registration(&ResourceDesc { flags: 0x10, ..rgb }),
            None
        );
    }

    /// A format outside the kind 8 table still refuses explicitly, so no
    /// format falls back to a default host code.
    #[test]
    fn an_unmapped_texture_format_still_refuses_explicitly() {
        let desc = ResourceDesc {
            flags: 0x4,
            ..texture(2560, 1440, 6, 1) // R32G32B32_FLOAT: Metal has no 3-channel format
        };
        assert_eq!(
            native_texture_registration(&desc),
            Some(Err("texture registration: format has no host code"))
        );
        // XR_BIAS has no Metal format either.
        let xr_bias = ResourceDesc { format: 89, ..desc };
        assert_eq!(
            native_texture_registration(&xr_bias),
            Some(Err("texture registration: format has no host code"))
        );
    }

    /// Boot #27's two depth shapes. The console's 16-bit depth with an 8-bit
    /// stencil plane is format 118 (119/120 its typeless views); the creation
    /// path already makes it as `pc_format`'s DXGI 20
    /// (`D32_FLOAT_S8X24_UINT`), whose kind 8 code is 8. Both shapes refused
    /// with "format has no host code" only because this decode looked up the
    /// console number instead of the format the host copy is made in.
    #[test]
    fn console_depth_stencil_targets_register_with_the_mapped_pc_format() {
        assert_eq!(wire_format_code(20), Some(8), "DXGI 20 is the mapped PC format");
        // The 1024x1024 shadow map: ALLOW_DEPTH_STENCIL only.
        let shadow = ResourceDesc {
            flags: 0x2,
            ..texture(1024, 1024, 118, 1)
        };
        assert_eq!(native_texture_registration(&shadow), Some(Ok((1, 8, 2))));
        // The 2560x1440 target that is depth and unordered at once: the depth
        // attachment code wins, as for any depth target.
        let depth_uav = ResourceDesc {
            flags: 0x2 | 0x4,
            ..texture(2560, 1440, 118, 1)
        };
        assert_eq!(native_texture_registration(&depth_uav), Some(Ok((1, 8, 2))));
        let dxgi_depth = ResourceDesc { format: 20, ..shadow };
        assert_eq!(native_texture_registration(&dxgi_depth), Some(Ok((1, 8, 2))));
        // Every target usage decodes to the mapped format's code.
        for usage in [1u8, 2, 3] {
            assert_eq!(texture_registration_codes(&shadow, usage), Ok((1, 8, usage)));
        }
        // The typeless views keep their own mapped PC format's code: 119 is
        // R32_FLOAT_X8X24_TYPELESS (code 25), 120 X32_TYPELESS_G8X24_UINT
        // (code 26) — and 8 as a depth attachment, its concrete depth family.
        let depth_plane = ResourceDesc { format: 119, ..shadow };
        assert_eq!(native_texture_registration(&depth_plane), Some(Ok((1, 25, 2))));
        let stencil_plane = ResourceDesc { format: 120, ..shadow };
        assert_eq!(native_texture_registration(&stencil_plane), Some(Ok((1, 8, 2))));
    }

    /// Boot #27's 2560x1440 colour target is console format 115
    /// (`DXGI_FORMAT_B4G4R4A4_UNORM`, 2 bytes per texel). Cycle 52 maps it by
    /// channel name to the host's ABGR4 row (wire 93) in every target usage;
    /// the host refuses byte-level uploads into it by name.
    #[test]
    fn console_format_115_registers_as_the_host_4444_row() {
        let desc = ResourceDesc {
            flags: 0x1,
            ..texture(2560, 1440, 115, 1)
        };
        for usage in [1u8, 2, 3] {
            assert_eq!(texture_registration_codes(&desc, usage), Ok((1, 93, usage)));
        }
        assert_eq!(native_texture_registration(&desc), Some(Ok((1, 93, 1))));
    }

    /// A console format this build has no mapping for keeps the generic named
    /// refusal: no default host code and no approximate format.
    #[test]
    fn an_unknown_console_format_still_refuses_explicitly() {
        for console in [116u32, 117, 189, 190, 191] {
            let desc = ResourceDesc {
                flags: 0x1,
                ..texture(256, 256, console, 1)
            };
            assert_eq!(
                native_texture_registration(&desc),
                Some(Err("texture registration: format has no host code")),
                "console format {console}"
            );
        }
    }

    /// ADR-033: the Boot #2 target and the format families it needed resolve
    /// to distinct kind 8 codes. 62 is R8_UINT (not R16_UINT), 63 R8_SNORM,
    /// 64 R8_SINT, 65 A8_UNORM, 88 B8G8R8X8_UNORM and 93 its sRGB pair.
    #[test]
    fn the_full_format_set_resolves_to_wire_codes() {
        for (dxgi, wire) in [
            (24u32, 6u8),  // R10G10B10A2_UNORM
            (26, 5),      // R11G11B10_FLOAT
            (62, 57),     // R8_UINT -> R8_UNORM base layout, new code
            (63, 58),     // R8_SNORM
            (64, 59),     // R8_SINT
            (65, 61),     // A8_UNORM
            (88, 67),     // B8G8R8X8_UNORM
            (93, 68),     // B8G8R8X8_UNORM_SRGB
            (71, 70),     // BC1_UNORM
            (77, 74),     // BC3_UNORM
            (98, 82),     // BC7_UNORM
        ] {
            assert_eq!(wire_format_code(dxgi), Some(wire), "DXGI {dxgi}");
            let desc = ResourceDesc {
                flags: 0x4,
                ..texture(640, 360, dxgi, 1)
            };
            assert!(
                native_texture_registration(&desc).is_some_and(|r| r.is_ok()),
                "DXGI {dxgi} must register"
            );
        }
        // A typeless resource registers with its concrete base's code.
        assert_eq!(wire_format_code(27), Some(0), "R8G8B8A8_TYPELESS -> RGBA8");
        assert_eq!(wire_format_code(44), Some(41), "R24G8_TYPELESS -> D24S8");
        assert_eq!(wire_format_code(97), Some(82), "BC7_TYPELESS -> BC7");
    }

    /// The Windows mirror and the canonical Metal table agree row for row.
    #[cfg(target_os = "macos")]
    #[test]
    fn wire_codes_match_the_canonical_table() {
        use victory_metal::macos::registry::TextureFormat;
        for &(dxgi, wire) in DXGI_WIRE_CODES {
            let format = TextureFormat::from_dxgi(dxgi)
                .unwrap_or_else(|error| panic!("DXGI {dxgi}: {error}"));
            let concrete = format.typeless_base().unwrap_or(format);
            assert_eq!(concrete.wire_code(), wire, "{} wire", format.name());
        }
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    /// A title texture's host texture is made when first asked for, and a
    /// texture of the same memory made later with more uses (unordered
    /// access) shares it: the first one made takes every use the memory's
    /// title textures have.
    #[cfg(windows)]
    #[test]
    fn host_textures_are_made_on_first_use_with_every_use_of_their_memory() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let h = heap(1 << 20);
        let place = |desc: &ResourceDesc| {
            let mut out = null;
            assert_eq!(create_placed(null, h, 0, desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut out), S_OK);
            out
        };
        let read = place(&texture(64, 64, 28, 1));
        let written = place(&ResourceDesc { flags: UNORDERED, ..texture(64, 64, 28, 1) });
        assert!(made(resource(read)).is_none() && made(resource(written)).is_none(), "made at creation");
        let first = host_copy(read).expect("a host texture");
        // SAFETY: a live resource.
        assert_ne!(unsafe { first.texture.GetDesc() }.Flags.0 as u32 & UNORDERED, 0, "the memory's uses");
        assert!(std::sync::Arc::ptr_eq(&first, &host_copy(written).unwrap()), "shared");
        for r in [read, written] {
            assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        }
        assert_eq!(slot::<Release>(h, 0x10)(h), 0);
    }

    /// Host textures the GPU wrote (a list moved them to a write state) are
    /// never given up, and the title releasing its texture frees its host
    /// texture (nothing else holds it); one fed from title memory, or one
    /// with GPU uses that nothing wrote yet, is given up and made again on
    /// its next use.
    #[cfg(windows)]
    #[test]
    fn only_textures_the_gpu_did_not_write_are_given_up() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let h = heap(1 << 20);
        let place = |offset: u64, desc: &ResourceDesc| {
            let mut out = null;
            assert_eq!(create_placed(null, h, offset, desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut out), S_OK);
            out
        };
        let read = place(0, &texture(64, 64, 28, 1));
        let target = place(1 << 18, &ResourceDesc { flags: 1, ..texture(64, 64, 28, 1) });
        let unwritten = place(1 << 19, &ResourceDesc { flags: 1, ..texture(64, 64, 28, 1) });
        let (r, t) = (host_copy(read).unwrap(), host_copy(target).unwrap());
        assert!(owned(target).is_some(), "a render target nothing wrote yet");
        t.note_state(0x4);
        let listed = candidates();
        assert!(listed.iter().any(|(c, _)| std::sync::Arc::ptr_eq(c, &r)), "fed from title memory");
        assert!(!listed.iter().any(|(c, _)| std::sync::Arc::ptr_eq(c, &t)), "the GPU wrote it");
        assert!(host_copy(unwritten).is_some());
        assert!(give_up_now(unwritten), "nothing wrote it");
        assert!(made(resource(unwritten)).is_none(), "given up");
        assert_eq!(slot::<Release>(unwritten, 0x10)(unwritten), 0);
        let (weak_r, weak_t) = (std::sync::Arc::downgrade(&r), std::sync::Arc::downgrade(&t));
        drop((listed, r, t));
        let (r, t) = (weak_r, weak_t);
        assert!(!give_up_now(target), "never given up");
        assert!(give_up_now(read));
        // (Not checked freed: a pass in another test may hold it a moment.)
        assert!(made(resource(read)).is_none(), "given up");
        drop(r);
        assert!(host_copy(read).is_some(), "made again on its next use");
        assert_eq!(slot::<Release>(target, 0x10)(target), 0);
        assert!(t.upgrade().is_none(), "freed with its title texture");
        assert_eq!(slot::<Release>(read, 0x10)(read), 0);
        assert_eq!(slot::<Release>(h, 0x10)(h), 0);
    }

    /// Placed textures asked for from several threads at once: one resource
    /// and one host texture for each memory, made side by side.
    #[cfg(windows)]
    #[test]
    fn placed_textures_made_side_by_side_are_one_each() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let memory = vec![0u8; 4 << 16];
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let base = memory.as_ptr() as u64;
        let made: Vec<Vec<usize>> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..4)
                .map(|_| s.spawn(move || (0..4u64).map(|k| texture_at(base + (k << 16), &words).unwrap() as usize).collect::<Vec<_>>()))
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        for k in 0..4 {
            assert!(made.iter().all(|m| m[k] == made[0][k]), "one resource for memory {k}");
            assert!(made_copy(made[0][k] as This).is_some(), "with a host texture");
        }
    }

    /// Unified: by the architecture, or by one budget for both segments.
    #[cfg(windows)]
    #[test]
    fn one_budget_for_both_segments_is_one_memory() {
        assert!(one_memory(true, 8192.0, 16384.0));
        assert!(
            one_memory(false, 12713.0, 12713.0),
            "D3DMetal on a 16 GB Mac"
        );
        assert!(!one_memory(false, 8192.0, 16384.0), "a card of its own");
        assert!(!one_memory(false, 0.0, 0.0));
    }

    /// Below [`RAM_LOW`] of the computer's memory free, what is given up
    /// brings it back to [`RAM_FREE`].
    #[cfg(windows)]
    #[test]
    fn free_memory_below_its_share_gives_up_up_to_the_higher_share() {
        let gb = 1u64 << 30;
        assert_eq!(ram_excess(4 * gb, 16 * gb), 0);
        assert_eq!(
            ram_excess(16 * gb / 10 + 1, 16 * gb),
            0,
            "just above the line"
        );
        assert_eq!(
            ram_excess(gb, 16 * gb),
            (0.15 * (16 * gb) as f64) as u64 - gb
        );
        assert_eq!(ram_excess(0, 8 * gb), (0.15 * (8 * gb) as f64) as u64);
    }

    /// Textures idle for the idle time and frames are given up; past the
    /// budget the least recently used others follow until the excess is
    /// gone, but never one used within the last [`SOON_FRAMES`] frames.
    #[cfg(windows)]
    #[test]
    fn idle_textures_go_and_past_the_budget_the_least_recently_used() {
        let (frame, now) = (1_000, 1_000_000);
        let recent = (frame, now - 1_000, 10);
        let idle = (frame - IDLE_FRAMES, now - IDLE_MS, 10);
        let older = (frame - SOON_FRAMES - 1, now - 5_000, 30);
        let oldest = (frame - SOON_FRAMES - 2, now - 6_000, 20);
        let uses = [recent, idle, older, oldest];
        assert_eq!(choose(&uses, frame, now, 0), vec![1], "idle only");
        assert_eq!(choose(&uses, frame, now, 10), vec![1], "the idle one covers the excess");
        assert_eq!(choose(&uses, frame, now, 11), vec![1, 3], "then the least recently used");
        assert_eq!(choose(&uses, frame, now, 31), vec![1, 3, 2], "and the next");
        assert_eq!(
            choose(&uses, frame, now, 1 << 20),
            vec![1, 3, 2],
            "all of them if need be, except those of the last frames"
        );
        let just = (frame - SOON_FRAMES, now - 5_000, 30);
        assert!(
            choose(&[just], frame, now, 1 << 20).is_empty(),
            "used within the last frames"
        );
        let early = (frame - 1, now - IDLE_MS, 10);
        assert!(choose(&[early], frame, now, 0).is_empty(), "too few frames ago");
    }

    /// `VICTORY_GPU_BUDGET_MB` takes a number of MB above zero; anything
    /// else leaves the device's budget.
    #[cfg(windows)]
    #[test]
    fn a_budget_setting_is_megabytes_above_zero() {
        assert_eq!(budget_setting(Some("2500")), Some(2500.0));
        assert_eq!(budget_setting(Some(" 3072.5 ")), Some(3072.5));
        for bad in ["", "0", "-1", "lots", "NaN", "inf"] {
            assert_eq!(budget_setting(Some(bad)), None, "{bad:?}");
        }
        assert_eq!(budget_setting(None), None);
    }

    /// Title textures of one memory share a key in any format of the same
    /// element; another address, shape, element size or a depth texture is
    /// another memory. The library's own layout pick resolves as spelled.
    #[test]
    fn one_memory_one_key_in_any_format_of_its_element() {
        let a = ResourceDesc { flags: 4, ..texture(192, 108, 42, 1) };
        let b = ResourceDesc { format: 67, flags: 0, ..a };
        let key = memory_key(0x1_0000, &a);
        assert!(key.is_some());
        assert_eq!(key, memory_key(0x1_0000, &b));
        assert_eq!(key, memory_key(0x1_0000, &ResourceDesc { layout: 0x105, ..b }));
        assert_ne!(key, memory_key(0x2_0000, &a));
        assert_ne!(key, memory_key(0x1_0000, &ResourceDesc { width: 96, ..a }));
        assert_ne!(key, memory_key(0x1_0000, &ResourceDesc { format: 10, ..a }));
        assert_ne!(key, memory_key(0x1_0000, &ResourceDesc { layout: 0x102, ..a }));
        assert_ne!(key, memory_key(0x1_0000, &ResourceDesc { flags: 2, format: 40, ..a }));
        assert_eq!(memory_key(0x1_0000, &buffer(256)), None);
    }

    /// Castable formats: every format of the same element but typeless,
    /// depth and XR-bias ones; block formats among block formats of their
    /// block size.
    #[test]
    fn castable_formats_share_the_element() {
        let c = castable(42);
        for f in [67, 28, 29, 41, 24, 26, 87, 35] {
            assert!(c.contains(&f), "{f}");
        }
        for f in [42, 39, 40, 45, 27, 10, 56, 89] {
            assert!(!c.contains(&f), "{f}");
        }
        let bc1 = castable(71);
        assert!(bc1.contains(&72) && bc1.contains(&80) && bc1.contains(&81));
        assert!(!bc1.contains(&70) && !bc1.contains(&98) && !bc1.contains(&17));
        assert!(castable(98).contains(&95) && castable(98).contains(&77));
        assert!(castable(53).contains(&56) && !castable(53).contains(&55));
        assert!(castable(57).contains(&56) && !castable(57).contains(&68) && !castable(57).contains(&69));
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    /// Every heap joins the range table, so a refused bind in it is named.
    #[test]
    fn a_heap_joins_the_heap_table_and_a_released_heap_is_forgotten() {
        clear_created_ranges_for_test();
        let heap = heap(4 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        let base = memory.address();
        assert!(
            !memory.from_title_allocator(),
            "heap memory is host memory: the title allocator is not share-backed either"
        );
        match guest_range_branch(base + 0x1000, KIB_64) {
            branch @ RangeRefusalBranch::Heap(range) => {
                assert_eq!((range.base, range.len), (base, 4 << 20));
                assert_eq!(range.origin, CreatedRangeOrigin::Heap);
                assert_eq!(
                    branch.refusal(),
                    Some("heap has no host-visible backing"),
                    "a heap range's refusal is named"
                );
                assert_eq!(branch.name(), "heap_table");
            }
            other => panic!("expected the heap table, got {other:?}"),
        }
        assert_eq!(
            guest_range_branch(base + (4 << 20), KIB_64),
            RangeRefusalBranch::ShareTable,
            "a byte past the heap is not the heap's"
        );
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);
        assert_eq!(
            guest_range_branch(base + 0x1000, KIB_64),
            RangeRefusalBranch::ShareTable,
            "releasing the heap forgets its range"
        );
    }

    /// The Boot #15b shape: a ~1 MiB buffer at a non-zero offset inside a
    /// heap is the heap table's, not the share table's.
    #[test]
    fn a_one_mib_buffer_inside_a_heap_with_a_nonzero_offset_is_the_heap_table() {
        clear_created_ranges_for_test();
        let heap = heap(2 << 20);
        // SAFETY: a heap we just made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.address() };
        let address = base + 0x2b0f0;
        let len = 1_010_960;
        match guest_range_branch(address, len) {
            RangeRefusalBranch::Heap(range) => {
                assert_eq!(range.base, base);
                assert_eq!(range.len, 2 << 20);
                assert_eq!(range.origin, CreatedRangeOrigin::Heap);
            }
            other => panic!("expected the heap table, got {other:?}"),
        }
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);
        clear_created_ranges_for_test();
    }

    /// A resource at an address the title mapped itself is named by its own
    /// table, so it is never confused with an `xmem` range.
    #[test]
    fn a_title_mapped_address_is_named_by_its_own_table() {
        clear_created_ranges_for_test();
        let desc = buffer(4096);
        let mut out = std::ptr::null();
        let hr = create_at_address(
            std::ptr::null(),
            0x147a_0000,
            &desc,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut out,
        );
        assert_eq!(hr, S_OK);
        match guest_range_branch(0x147a_0100, 16) {
            branch @ RangeRefusalBranch::AtAddress(range) => {
                assert_eq!(range.base, 0x147a_0000);
                assert_eq!(range.len, footprint(&desc).expect("a footprint").size);
                assert_eq!(
                    branch.refusal(),
                    Some("title-mapped address has no host-visible backing")
                );
                assert_eq!(branch.name(), "title_address_table");
            }
            other => panic!("expected the title address table, got {other:?}"),
        }
        assert_eq!(slot::<Release>(out, 0x10)(out), 0);
        clear_created_ranges_for_test();
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as GTA VI asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                &host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// A texture region copied into a title buffer through our list and
    /// queue: once the list has run, its rows are in the buffer at the
    /// footprint's offset and pitch, and nothing else of the buffer moved.
    #[cfg(windows)]
    #[test]
    fn a_texture_read_back_reaches_the_title_buffer() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source, mut target) = (null, null, null);
        let created = |desc: &ResourceDesc, state, out: &mut This| {
            assert_eq!(create_committed(null, &PROPERTIES, 0, desc, state, null.cast(), iid, out), S_OK);
        };
        created(&texture(4, 4, 28, 1), COPY_DEST, &mut image);
        created(&buffer(1024), 0, &mut source);
        created(&buffer(4096), 0, &mut target);
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let (out, _) = buffer_bytes(target).unwrap();
        // SAFETY: the buffer holds 4096 bytes.
        unsafe { std::ptr::write_bytes(out, 0xEE, 4096) };
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &guid(0x0ec870a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed]), &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]), &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]), &mut list),
            S_OK
        );
        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint { offset: 0, format: 28, width: 4, height: 4, depth: 1, row_pitch: 256 };
        let image_at = Location { resource: image, kind: 0, footprint: rows };
        let from_source = Location { resource: source, kind: 1, footprint: rows };
        // Texels (1..3, 1..3) into the target's footprint at 512, at texel (2, 1).
        let into_target = Location { resource: target, kind: 1, footprint: PlacedFootprint { offset: 512, ..rows } };
        let region: [u32; 6] = [1, 1, 0, 3, 3, 1];
        type Copy = extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        let copy = slot::<Copy>(list, 0x80);
        copy(list, &image_at, 0, 0, 0, &from_source, null.cast());
        copy(list, &into_target, 2, 1, 0, &image_at, region.as_ptr().cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        // SAFETY: the buffer holds 4096 bytes; the submission has run.
        let read = unsafe { std::slice::from_raw_parts(out, 4096) };
        let mut want = vec![0xEEu8; 4096];
        for row in 0..2 {
            let (to, from) = (512 + (1 + row) * 256 + 2 * 4, (1 + row) * 256 + 4);
            want[to..to + 8].copy_from_slice(&bytes[from..from + 8]);
        }
        assert!(read == want.as_slice(), "the region's rows, and nothing else");
    }

    /// Two queues, as Grand Theft Auto VI's: a compute list copies a buffer,
    /// then waits for a value a graphics list writes at its end, then reads
    /// back the texture that graphics list fills. Submitted first, its first
    /// part runs at once and the rest waits for the graphics list, then
    /// reads what it wrote.
    #[cfg(windows)]
    #[test]
    fn a_list_waiting_for_another_queues_write_reads_what_it_wrote() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source, mut target, mut early, mut words) = (null, null, null, null, null);
        let created = |desc: &ResourceDesc, state, out: &mut This| {
            assert_eq!(create_committed(null, &PROPERTIES, 0, desc, state, null.cast(), iid, out), S_OK);
        };
        // A plain texture: its contents are the host's from the graphics
        // list's submission on (`texture::host_writes`), not from when the
        // compute list was recorded.
        created(&texture(4, 4, 28, 1), COPY_DEST, &mut image);
        created(&buffer(1024), 0, &mut source);
        created(&buffer(1024), 0, &mut target);
        created(&buffer(1024), 0, &mut early);
        created(&buffer(256), 0, &mut words);
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let (out, _) = buffer_bytes(target).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        unsafe { std::ptr::write_bytes(out, 0xEE, 1024) };
        let (flag, _) = buffer_bytes(words).unwrap();
        let flag = flag.cast::<u64>();

        let queue_iid = guid(0x0ec870a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed]);
        let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
        let list_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        let (mut graphics, mut compute, mut allocator, mut drawing, mut computing) = (null, null, null, null, null);
        for (kind, queue) in [(0u32, &mut graphics), (2, &mut compute)] {
            let desc = [kind, 0, 0, 0];
            assert_eq!(crate::queue::create(null, desc.as_ptr().cast(), &queue_iid, queue), S_OK);
        }
        assert_eq!(crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator), S_OK);
        for (kind, list) in [(0u32, &mut drawing), (2, &mut computing)] {
            assert_eq!(crate::list::create_list(null, 0, kind, allocator, null, &list_iid, list), S_OK);
        }
        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint { offset: 0, format: 28, width: 4, height: 4, depth: 1, row_pitch: 256 };
        let image_at = Location { resource: image, kind: 0, footprint: rows };
        type Copy = extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        type CopyBuffer = extern "system" fn(This, This, u64, This, u64, u64);
        type Close = extern "system" fn(This) -> HRESULT;
        type Execute = extern "system" fn(This, u32, *const This);
        const GREATER_EQUAL: u32 = 7;

        // Compute: [copy source → early][wait flag ≥ 1][image → target].
        slot::<CopyBuffer>(computing, 0x78)(computing, early, 0, source, 0, 1024);
        crate::list::wait64(computing, flag as u64, GREATER_EQUAL, 1, 0);
        let into_target = Location { resource: target, kind: 1, footprint: rows };
        slot::<Copy>(computing, 0x80)(computing, &into_target, 0, 0, 0, &image_at, null.cast());
        slot::<Close>(computing, 0x48)(computing);
        // Graphics: [source → image][flag = 1 at its end].
        let from_source = Location { resource: source, kind: 1, footprint: rows };
        slot::<Copy>(drawing, 0x80)(drawing, &image_at, 0, 0, 0, &from_source, null.cast());
        crate::list::write64(drawing, flag as u64, 1, 0, 0);
        slot::<Close>(drawing, 0x48)(drawing);

        slot::<Execute>(compute, 0x50)(compute, 1, &computing);
        let (copied, _) = buffer_bytes(early).unwrap();
        // SAFETY: the buffers hold 1024 bytes; nothing runs meanwhile.
        let read = |at: *mut u8| unsafe { std::slice::from_raw_parts(at, 1024) }.to_vec();
        assert_eq!(read(copied), bytes, "the part before the wait ran");
        assert!(read(out).iter().all(|&b| b == 0xEE), "the part after it waits");
        // SAFETY: the buffer holds 256 bytes.
        assert_eq!(unsafe { flag.read_volatile() }, 0);
        // D3D12 lets the title reset a list as soon as it has submitted it:
        // the held part keeps its own host list and what it reads.
        type Reset = extern "system" fn(This, This, This) -> HRESULT;
        assert_eq!(slot::<Reset>(computing, 0x50)(computing, allocator, null), S_OK);
        slot::<Close>(computing, 0x48)(computing);

        slot::<Execute>(graphics, 0x50)(graphics, 1, &drawing);
        // SAFETY: as above.
        assert_eq!(unsafe { flag.read_volatile() }, 1);
        let read = read(out);
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}: the texture as the graphics list filled it");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    /// The committed path records `[dimension, width, height, depth_or_array,
    /// format, hr, gpu_va]` and the address query records
    /// `[address, buffer_or_texture]`; each guest query gets one row.
    #[test]
    fn committed_creation_and_the_address_query_record_one_row_each() {
        let _serial = crate::native_metal::abi_trace::test_serial();
        let device = crate::device::device();
        let desc = buffer(64);
        let mut out = std::ptr::null();
        crate::native_metal::abi_trace::begin_test_trace();
        assert_eq!(
            create_committed(
                device,
                &PROPERTIES,
                0,
                &desc,
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut out
            ),
            S_OK
        );
        let at = resource(out).data() as u64;
        assert_eq!(slot::<Address>(out, 0x58)(out), at);
        let lines = crate::native_metal::abi_trace::end_test_trace();
        let created =
            format!("abi_trace call=CreateCommittedResource values=[1, 64, 1, 1, 0, 0, {at}]");
        let address = format!("abi_trace call=GetGPUVirtualAddress values=[{at}, 0]");
        assert!(lines.iter().any(|line| line == &created), "{lines:?}");
        assert!(lines.iter().any(|line| line == &address), "{lines:?}");
        for name in ["CreateCommittedResource", "GetGPUVirtualAddress"] {
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| line.contains(&format!("call={name} ")))
                    .count(),
                1,
                "one row for {name}: {lines:?}"
            );
        }
        assert_eq!(slot::<Release>(out, 0x10)(out), 0);
    }

    /// Placed creation uses the same seven-value order; a reserved creation
    /// is refused (`E_NOTIMPL`) but now produces a row, so the missing tiling
    /// support is measurable instead of a bare stub.
    #[test]
    fn placed_and_reserved_creations_record_the_same_order() {
        let _serial = crate::native_metal::abi_trace::test_serial();
        let device = crate::device::device();
        let heap = heap(4 * KIB_64);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        let mut placed = std::ptr::null();
        crate::native_metal::abi_trace::begin_test_trace();
        assert_eq!(
            create_placed(
                device,
                heap,
                KIB_64,
                &buffer(KIB_64),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut placed
            ),
            S_OK
        );
        let mut reserved = std::ptr::null();
        assert_eq!(
            create_reserved(
                device,
                &buffer(64),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut reserved
            ),
            E_NOTIMPL
        );
        assert!(reserved.is_null());
        let lines = crate::native_metal::abi_trace::end_test_trace();
        let at = base + KIB_64;
        let placed_row =
            format!("abi_trace call=CreatePlacedResource values=[1, 65536, 1, 1, 0, 0, {at}]");
        let reserved_row = format!(
            "abi_trace call=CreateReservedResource values=[1, 64, 1, 1, 0, {}, 0]",
            E_NOTIMPL as u32
        );
        assert!(lines.iter().any(|line| line == &placed_row), "{lines:?}");
        assert!(lines.iter().any(|line| line == &reserved_row), "{lines:?}");
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);
    }

    #[test]
    fn present_surface_census_names_pass_copy_and_foreign_targets() {
        reset_present_surface_census();
        let surface = test_texture_desc(3840, 2160, 28, 0x1);
        note_present_surface(0x1273_3000, &surface);
        let line = present_surface_census_line();
        assert!(line.contains("surfaces=1"), "{line}");
        assert!(line.contains("targeted_by_pass=0"), "{line}");
        assert!(line.contains("targeted_by_copy=0"), "{line}");
        assert!(line.contains("3840x2160:fmt28:color"), "{line}");

        // The title's offscreen target is a different object: nothing targets
        // the registered surface.
        let offscreen = test_texture_desc(3840, 2160, 28, 0x1);
        note_pass_attachment(0x1300_0000, &offscreen);
        let line = present_surface_census_line();
        assert!(line.contains("targeted_by_pass=0"), "{line}");
        assert!(line.contains("pass_targets_not_surface=1"), "{line}");

        // Binding and copying the surface itself flips both verdicts.
        note_pass_attachment(0x1273_3000, &surface);
        note_copy_destination(0x1273_3000);
        let line = present_surface_census_line();
        assert!(line.contains("targeted_by_pass=1"), "{line}");
        assert!(line.contains("targeted_by_copy=1"), "{line}");

        // A second registration with a changed descriptor is a mismatch.
        let changed = test_texture_desc(1920, 1080, 28, 0x1);
        note_present_surface(0x1273_3000, &changed);
        let line = present_surface_census_line();
        assert!(line.contains("registered_twice=1"), "{line}");
        assert!(line.contains("descriptor_mismatch=1"), "{line}");
        reset_present_surface_census();
    }

    /// Boot #32's shape: the surface is one 4K allocation while the colour
    /// passes target other 4K allocations of the same format. The census must
    /// name the last-drawn matching allocation, and never a different shape.
    #[test]
    fn composition_census_names_the_last_drawn_matching_allocation() {
        reset_composition_census();
        reset_present_surface_census();
        let surface = test_texture_desc(3840, 2160, 28, 0x1);
        note_present_surface(0x1273_3000, &surface);
        assert_eq!(latest_composition_target(), None);

        // Effect / shadow targets of another shape are never selected.
        let small = test_texture_desc(1024, 1024, 28, 0x1);
        note_colour_target(0x1300_0000, &small);
        let depth = test_texture_desc(3840, 2160, 45, 0x2);
        note_colour_target(0x1400_0000, &depth);
        assert_eq!(latest_composition_target(), None);

        // Two frame-sized colour targets: the most recent bind is the frame.
        note_colour_target(0x1500_0000, &surface);
        note_colour_target(0x1600_0000, &surface);
        assert_eq!(latest_composition_target(), Some(0x1600_0000));
        note_colour_target(0x1500_0000, &surface);
        assert_eq!(latest_composition_target(), Some(0x1500_0000));

        // A BGRA sibling of the same element size is still a legal target.
        let bgra = test_texture_desc(3840, 2160, 87, 0x1);
        note_colour_target(0x1700_0000, &bgra);
        assert_eq!(latest_composition_target(), Some(0x1700_0000));

        let line = composition_census_line();
        assert!(line.contains("surface=0x12733000:3840x2160:fmt28"), "{line}");
        assert!(line.contains("selected=0x17000000"), "{line}");
        assert!(line.contains("selected_is_surface=0"), "{line}");

        // Binding the surface itself is the identity composition path.
        note_colour_target(0x1273_3000, &surface);
        let line = composition_census_line();
        assert!(line.contains("selected=0x12733000"), "{line}");
        assert!(line.contains("selected_is_surface=1"), "{line}");
        assert_eq!(latest_composition_target(), Some(0x1273_3000));

        reset_composition_census();
        reset_present_surface_census();
    }

    #[test]
    fn present_surface_census_is_bounded() {
        reset_present_surface_census();
        for index in 0..(PRESENT_SURFACE_MAX + 3) {
            let desc = test_texture_desc(64, 64, 28, 0x1);
            note_present_surface(0x2000_0000 + index as u64, &desc);
        }
        let line = present_surface_census_line();
        assert!(
            line.contains(&format!("surfaces={PRESENT_SURFACE_MAX}")),
            "{line}"
        );
        assert!(line.contains("dropped_surfaces=3"), "{line}");
        reset_present_surface_census();
    }

    /// Every rebind outcome is counted under the name the boot digest reads.
    #[test]
    fn composition_rebind_counters_name_every_outcome() {
        reset_composition_rebind_for_test();
        note_composition_rebind_attempt();
        note_composition_rebind_accepted();
        note_composition_rebind_attempt();
        note_composition_rebind_refused();
        note_composition_rebind_frozen();
        note_composition_target_absent();

        assert_eq!(
            composition_rebind_counts(),
            CompositionRebindCounts {
                attempts: 2,
                accepted: 1,
                refused: 1,
                frozen: 1,
                absent: 1,
            }
        );
        let line = composition_rebind_line();
        for expected in [
            "composition_rebind_attempts=2",
            "composition_rebind_accepted=1",
            "composition_rebind_refused=1",
            "composition_rebind_frozen=1",
            "composition_target_absent=1",
        ] {
            assert!(line.contains(expected), "{line}");
        }
        reset_composition_rebind_for_test();
    }
}

/// ADR-069 (guest half): `WriteToSubresource` writes into the texture's
/// guest range and leaves one linear upload for the first sampling bind.
#[cfg(all(test, any(windows, test, target_os = "macos")))]
mod texture_upload_tests {
    use super::*;
    use crate::native_metal::bindings::GuestRange;
    use crate::native_metal::copy::plan_guest_texture_upload;
    use victory_metal::wire::ListIdentity;

    const PAGE: u64 = 64 * 1024;

    fn guest_memory(size: usize) -> (*mut u8, std::alloc::Layout) {
        let layout = std::alloc::Layout::from_size_align(size, PAGE as usize).unwrap();
        // SAFETY: a nonzero layout the size of one guest page.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        (memory, layout)
    }

    /// A linear RGBA8 texture, the layout the CPU upload seam carries.
    fn linear_rgba8(width: u64, height: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 1, // linear
            flags: 0,
        }
    }

    fn release(this: This) {
        resource_release(this);
    }

    #[test]
    fn c93_volume_cpu_write_preserves_both_boxed_depth_planes() {
        reset_dirty_texture_uploads();
        let mut desc = linear_rgba8(8, 8);
        desc.dimension = TEXTURE_3D;
        desc.depth_or_array_size = 4;
        let (memory, allocation) = guest_memory(PAGE as usize);
        let address = memory as u64;
        let resource = test_texture_at_address(desc, address);
        let box6 = [1u32, 1, 1, 3, 3, 3];
        let mut source = [0u8; 64];
        source[0..8].fill(0x11);
        source[12..20].fill(0x12);
        source[32..40].fill(0x21);
        source[44..52].fill(0x22);
        assert!(
            write_texture_subresource(resource, 0, box6.as_ptr().cast(), source.as_ptr(), 12, 32)
                .is_ok(),
            "a linear volume box can be uploaded plane by plane"
        );
        let batch = take_dirty_texture_uploads(&[address], 64);
        assert_eq!(batch.uploads.len(), 2);
        for (i, upload) in batch.uploads.iter().enumerate() {
            assert_eq!(upload.extent, [2, 2, 1]);
            assert_eq!(upload.origin, [1, 1, i as u32 + 1]);
            assert_eq!(upload.slice, 0);
            assert_eq!(upload.guest_len, u64::from(upload.bytes_per_row) + 8);
            let offset = (upload.guest_address - address) as usize;
            for row in 0..2 {
                let offset = offset + row * upload.bytes_per_row as usize;
                assert!(offset + 8 <= allocation.size());
                let stored = unsafe { std::slice::from_raw_parts(memory.add(offset), 8) };
                let start = i * 32 + row * 12;
                assert_eq!(stored, &source[start..start + 8]);
            }
        }
        assert_ne!(
            batch.uploads[0].guest_address,
            batch.uploads[1].guest_address
        );
        assert_eq!(pending_texture_upload_count(), 0);
        release(resource);
        unsafe { std::alloc::dealloc(memory, allocation) };
        reset_dirty_texture_uploads();
    }

    /// A 2x2 box at (1, 1) of an 8x8 linear RGBA8 texture: the first bind
    /// plans exactly one upload with the right extent, pitch and origin, and
    /// a second bind with no new write plans none. A clean texture plans none.
    #[test]
    fn a_cpu_write_plans_one_upload_and_a_clean_texture_plans_none() {
        reset_dirty_texture_uploads();
        crate::list::census::reset_texture_uploads_for_test();

        let (memory, layout) = guest_memory(PAGE as usize);
        let address = memory as u64;
        let resource = test_texture_at_address(linear_rgba8(8, 8), address);

        let source = [0xA5u8; 32];
        let box6 = [1u32, 1, 0, 3, 3, 1];
        // Two RGBA8 rows, 8 bytes each.
        write_to_subresource(
            resource,
            0,
            box6.as_ptr().cast(),
            source.as_ptr(),
            8,
            0,
        );
        assert_eq!(
            crate::list::census::texture_upload_counts()[2],
            0,
            "a supported write is not a refusal"
        );
        assert_eq!(pending_texture_upload_count(), 1);

        // The bytes reached the texture's guest memory at the linear place.
        // SAFETY: the box was checked inside the layout, and the allocation
        // is a full page.
        let stored = unsafe { std::slice::from_raw_parts(memory.add(256 + 4), 8) };
        assert_eq!(stored, &source[..8]);

        let batch = take_dirty_texture_uploads(&[address], 64);
        assert_eq!(batch.uploads.len(), 1, "one upload, not one per texel");
        assert_eq!(batch.dropped, 0);
        let upload = &batch.uploads[0];
        assert_eq!(upload.extent, [2, 2, 1]);
        assert_eq!(upload.origin, [1, 1, 0]);
        // Linear 8-texel rows are padded to 256 bytes by the console layout;
        // the box starts one row and one RGBA8 texel in.
        assert_eq!(upload.bytes_per_row, 256);
        assert_eq!(upload.guest_address, address + 256 + 4);
        assert_eq!(upload.guest_len, 256 + 8);

        // The producer's plan is the same copy: one command-sized range.
        let range = GuestRange {
            allocation_id: 9,
            generation: 1,
            byte_offset: 0,
            size: PAGE,
        };
        let request = upload.request(ListIdentity {
            list_id: 7,
            list_generation: 1,
        });
        let plan = plan_guest_texture_upload(Some(&range), &request)
            .expect("the write must be expressible as one pitched copy");
        assert_eq!(plan.extent, [2, 2, 1]);
        assert_eq!(plan.origin, [1, 1, 0]);
        assert_eq!(plan.bytes_per_row, 256);
        assert_eq!(plan.source_offset, 256 + 4);
        assert_eq!(plan.destination.allocation_id, address);
        assert_eq!(plan.destination.mip_level, 0);

        // The dirty flag cleared with the upload: a second bind plans none.
        assert!(
            take_dirty_texture_uploads(&[address], 64).uploads.is_empty(),
            "one upload per dirty range"
        );
        assert_eq!(pending_texture_upload_count(), 0);

        // A texture nobody wrote from the CPU plans no upload.
        let (other_memory, other_layout) = guest_memory(PAGE as usize);
        let clean = test_texture_at_address(linear_rgba8(8, 8), other_memory as u64);
        assert!(
            take_dirty_texture_uploads(&[other_memory as u64], 64)
                .uploads
                .is_empty()
        );

        release(resource);
        release(clean);
        // SAFETY: each allocation is freed once, after its resource is gone.
        unsafe {
            std::alloc::dealloc(memory, layout);
            std::alloc::dealloc(other_memory, other_layout);
        }
        reset_dirty_texture_uploads();
    }

    /// A format the seam cannot express is a named, counted refusal; the call
    /// stays void and leaves no pending upload behind.
    #[test]
    fn an_unsupported_format_is_refused_and_counted_once_per_call() {
        reset_dirty_texture_uploads();
        crate::list::census::reset_texture_uploads_for_test();

        let (memory, layout) = guest_memory(PAGE as usize);
        let mut desc = linear_rgba8(8, 8);
        // DXGI_FORMAT_YUY2: no element layout in this backend's table, so no
        // one-pitched-row copy can name it.
        desc.format = 100;
        let resource = test_texture_at_address(desc, memory as u64);
        let source = [0u8; 64];
        let box6 = [0u32, 0, 0, 2, 2, 1];
        for _ in 0..2 {
            write_to_subresource(
                resource,
                0,
                box6.as_ptr().cast(),
                source.as_ptr(),
                32,
                0,
            );
        }
        assert_eq!(
            crate::list::census::texture_upload_counts()[2],
            2,
            "each refused write is counted"
        );
        assert_eq!(
            crate::list::census::texture_upload_refusals_by_reason(),
            vec![("format-unsupported", 2)],
            "the refusal says which class it is, not just that it happened"
        );
        assert_eq!(pending_texture_upload_count(), 0, "no silent upload");

        release(resource);
        // SAFETY: freed once, after the resource is gone.
        unsafe { std::alloc::dealloc(memory, layout) };
        reset_dirty_texture_uploads();
    }

    /// The seam carries every single-plane texel layout the console table
    /// knows: Boot #48's refused A8_UNORM (`65`) and RGBA32F (`2`) writes
    /// become uploads, while two-plane depth/stencil formats stay refusals.
    #[test]
    fn an_a8_and_a_float_rgba_write_plan_an_upload_instead_of_a_refusal() {
        assert_eq!(upload_texel_layout(65), Some((1, 1)), "A8_UNORM");
        assert_eq!(upload_texel_layout(2), Some((16, 1)), "RGBA32F");
        assert_eq!(upload_texel_layout(45), None, "D24_UNORM_S8_UINT is two planes");
        assert_eq!(upload_texel_layout(100), None, "YUY2 has no texel row");

        for (format, row_pitch) in [(65u32, 2u32), (2, 32)] {
            reset_dirty_texture_uploads();
            crate::list::census::reset_texture_uploads_for_test();

            let (memory, layout) = guest_memory(PAGE as usize);
            let mut desc = linear_rgba8(8, 8);
            desc.format = format;
            let resource = test_texture_at_address(desc, memory as u64);
            let source = [0x5Au8; 128];
            let box6 = [0u32, 0, 0, 2, 2, 1];
            write_to_subresource(
                resource,
                0,
                box6.as_ptr().cast(),
                source.as_ptr(),
                row_pitch,
                0,
            );
            assert_eq!(
                crate::list::census::texture_upload_counts()[2],
                0,
                "format {format} is no longer a counted refusal"
            );
            assert_eq!(
                pending_texture_upload_count(),
                1,
                "format {format} leaves one pending upload for the next bind"
            );
            let batch = take_dirty_texture_uploads(&[memory as u64], 64);
            assert_eq!(batch.uploads.len(), 1);
            assert_eq!(batch.uploads[0].extent, [2, 2, 1]);

            release(resource);
            // SAFETY: freed once, after the resource is gone.
            unsafe { std::alloc::dealloc(memory, layout) };
        }
        reset_dirty_texture_uploads();
    }

    /// Two storage shapes at one guest address are two host textures: the
    /// first keeps the address as its handle, a later incompatible shape gets
    /// a synthetic one, and a copy naming either resolves to its own shape.
    #[test]
    fn two_storage_shapes_at_one_address_get_distinct_handles() {
        reset_dirty_texture_uploads();
        let (memory, layout) = guest_memory(PAGE as usize);
        let address = memory as u64;
        let wide = test_texture_at_address(linear_rgba8(16, 8), address);
        let narrow = test_texture_at_address(linear_rgba8(8, 8), address);
        let same = test_texture_at_address(linear_rgba8(16, 8), address);

        let wide_handle = native_texture_handle(wide).expect("a wide RGBA8 texture has a handle");
        assert_eq!(wide_handle, address, "the first shape keeps the address");
        let narrow_handle = native_texture_handle(narrow).expect("a narrow RGBA8 texture has a handle");
        assert_ne!(narrow_handle, address, "the second shape needs its own handle");
        assert_eq!(narrow_handle, 1 << 62 | 1, "synthetic handles stay out of the address space");
        assert_eq!(
            native_texture_handle(same),
            Some(wide_handle),
            "a compatible user shares the first handle"
        );
        assert!(texture_address_has_aliases(address));

        let resolved = alias_registration(narrow_handle).expect("a synthetic handle names its shape");
        assert_eq!(resolved.handle, narrow_handle);
        assert_eq!((resolved.width, resolved.height), (8, 8));
        assert_eq!(
            alias_registration(address),
            None,
            "a guest address is never a synthetic handle"
        );

        release(same);
        release(narrow);
        release(wide);
        // SAFETY: freed once, after every resource at it is gone.
        unsafe { std::alloc::dealloc(memory, layout) };
        reset_dirty_texture_uploads();
    }

    /// The per-submission cap takes 64 and counts the rest as dropped, leaving
    /// them pending so a later submission retries.
    #[test]
    fn the_upload_cap_drops_and_counts_but_leaves_the_write_pending() {
        reset_dirty_texture_uploads();
        crate::list::census::reset_texture_uploads_for_test();

        let handles: Vec<u64> = (0..65).map(|index| 0x10_0000 + index * PAGE).collect();
        for &handle in &handles {
            note_pending_texture_upload_for_test(handle);
        }
        let batch = take_dirty_texture_uploads(&handles, 64);
        assert_eq!(batch.uploads.len(), 64);
        assert_eq!(batch.dropped, 1);
        assert_eq!(crate::list::census::texture_upload_counts()[3], 1);
        assert_eq!(pending_texture_upload_count(), 1);

        reset_dirty_texture_uploads();
    }

    /// A swizzled console layout still receives the texels (the GPU reads
    /// them there) but cannot be one pitched linear range, so the host upload
    /// is a named refusal rather than a wrong copy.
    #[test]
    fn a_swizzled_layout_writes_guest_memory_but_refuses_the_linear_upload() {
        reset_dirty_texture_uploads();
        crate::list::census::reset_texture_uploads_for_test();

        let (memory, layout) = guest_memory(PAGE as usize);
        let mut desc = linear_rgba8(16, 16);
        desc.layout = 0; // the console's library pick: swizzled
        let resource = test_texture_at_address(desc, memory as u64);
        let source = [0x5Au8; 128];
        let box6 = [0u32, 0, 0, 16, 16, 1];
        write_to_subresource(
            resource,
            0,
            box6.as_ptr().cast(),
            source.as_ptr(),
            64,
            0,
        );
        assert_eq!(crate::list::census::texture_upload_counts()[2], 1);
        assert_eq!(pending_texture_upload_count(), 0);

        release(resource);
        // SAFETY: freed once, after the resource is gone.
        unsafe { std::alloc::dealloc(memory, layout) };
        reset_dirty_texture_uploads();
    }

    /// Every dirty subresource of one texture is carried to the next bind, not
    /// only the newest: mip 0 then mip 1 is two wire copies. Before this held,
    /// the registry kept one entry per texture and the first mip's bytes were
    /// counted as "dropped" and never reached the host.
    #[test]
    fn each_dirty_subresource_of_one_texture_is_carried() {
        reset_dirty_texture_uploads();
        crate::list::census::reset_texture_uploads_for_test();

        let (memory, layout) = guest_memory(PAGE as usize);
        let address = memory as u64;
        let mut desc = linear_rgba8(8, 8);
        desc.mip_levels = 2;
        let resource = test_texture_at_address(desc, address);
        let source = [0x3Cu8; 256];
        // A null box is the whole subresource: 8x8 then 4x4 RGBA8.
        write_to_subresource(resource, 0, std::ptr::null(), source.as_ptr(), 32, 0);
        write_to_subresource(resource, 1, std::ptr::null(), source.as_ptr(), 16, 0);
        assert_eq!(
            crate::list::census::texture_upload_counts()[2],
            0,
            "both writes are carryable"
        );
        assert_eq!(
            pending_texture_upload_count(),
            2,
            "one entry per dirty subresource"
        );

        let batch = take_dirty_texture_uploads(&[address], 64);
        assert_eq!(batch.uploads.len(), 2, "both mips, not just the newest");
        assert_eq!(batch.dropped, 0, "a new subresource is not a superseded write");
        let mips: Vec<u16> = batch.uploads.iter().map(|u| u.mip_level).collect();
        assert_eq!(mips, vec![0, 1]);
        assert_eq!(batch.uploads[0].extent, [8, 8, 1]);
        assert_eq!(batch.uploads[0].bytes_per_row, 256);
        assert_eq!(batch.uploads[1].extent, [4, 4, 1]);
        // Both ranges are inside the texture's guest page, and each names the
        // layout's own place for its mip (the chain is not ordered by index).
        for upload in &batch.uploads {
            assert!(upload.guest_address >= address);
            assert!(upload.guest_address - address < PAGE);
        }
        assert_ne!(
            batch.uploads[0].guest_address,
            batch.uploads[1].guest_address,
            "two subresources cannot share one source range"
        );

        // The same subresource written twice before a bind is still one copy
        // command: the newest bytes are what guest memory holds.
        write_to_subresource(resource, 0, std::ptr::null(), source.as_ptr(), 32, 0);
        write_to_subresource(resource, 0, std::ptr::null(), source.as_ptr(), 32, 0);
        assert_eq!(
            crate::list::census::texture_upload_counts()[3],
            1,
            "the superseded range is counted, not silently merged"
        );
        assert_eq!(take_dirty_texture_uploads(&[address], 64).uploads.len(), 1);

        release(resource);
        // SAFETY: freed once, after the resource is gone.
        unsafe { std::alloc::dealloc(memory, layout) };
        reset_dirty_texture_uploads();
    }

    /// A texture the title maps and writes through the returned pointer is
    /// carried by the next bind. The bytes are already in the guest range, so
    /// `Unmap` records the whole subresource and copies nothing; a buffer's
    /// unmap is not this seam and an empty written range is not a write.
    #[test]
    fn a_mapped_texture_write_becomes_one_pending_upload() {
        reset_dirty_texture_uploads();
        crate::list::census::reset_texture_uploads_for_test();

        let (memory, layout) = guest_memory(PAGE as usize);
        let address = memory as u64;
        let resource = test_texture_at_address(linear_rgba8(8, 8), address);
        let mut at = std::ptr::null_mut();
        assert_eq!(map(resource, 0, std::ptr::null(), &mut at), S_OK);
        assert_eq!(at as u64, address, "console memory is the mapped pointer");
        // SAFETY: the mapped pointer is the 8x8 RGBA8 texture's first row.
        unsafe { at.write_bytes(0x5A, 16) };

        // D3D12's empty written range says the CPU wrote nothing.
        let empty = [0usize, 0];
        unmap(resource, 0, empty.as_ptr().cast());
        assert_eq!(
            pending_texture_upload_count(),
            0,
            "an empty written range is not a write"
        );

        // A null written range is D3D12's "the whole resource was written".
        unmap(resource, 0, std::ptr::null());
        assert_eq!(pending_texture_upload_count(), 1);
        let batch = take_dirty_texture_uploads(&[address], 64);
        assert_eq!(batch.uploads.len(), 1, "one upload, not one per texel");
        let upload = &batch.uploads[0];
        assert_eq!(upload.extent, [8, 8, 1], "the whole subresource");
        assert_eq!(upload.origin, [0, 0, 0]);
        assert_eq!(upload.guest_address, address);
        assert_eq!(upload.bytes_per_row, 256);
        assert_eq!(upload.guest_len, 256 * 7 + 32);
        assert_eq!(upload.mip_level, 0);

        // A buffer's unmap is not this seam: the host reads its share file.
        let buffer = test_buffer(64);
        unmap(buffer, 0, std::ptr::null());
        assert!(
            take_dirty_texture_uploads(&[buffer as u64], 64)
                .uploads
                .is_empty(),
            "a buffer mapped write needs no texture upload"
        );

        // A readback texture is written by the host, not the title, so a
        // mapped write there must not replay the readback into the texture.
        let readback = HeapProperties {
            kind: 3,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 0,
            visible_nodes: 0,
        };
        let mut staging = std::ptr::null();
        assert_eq!(
            create_committed(
                std::ptr::null(),
                &readback,
                0,
                &linear_rgba8(8, 8),
                0,
                std::ptr::null(),
                &RESOURCE_IIDS[0],
                &mut staging,
            ),
            S_OK
        );
        unmap(staging, 0, std::ptr::null());
        assert_eq!(
            pending_texture_upload_count(),
            0,
            "a readback texture is not a title write"
        );

        release(staging);
        release(buffer);
        release(resource);
        // SAFETY: freed once, after the resource is gone.
        unsafe { std::alloc::dealloc(memory, layout) };
        reset_dirty_texture_uploads();
    }
}
