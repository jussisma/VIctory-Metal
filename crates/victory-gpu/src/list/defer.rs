//! `VICTORY_DEFER_RECORD=1`: a title list's calls are only written down on
//! the title's thread (the call and its arguments, a few words each) and
//! translated into its host lists later, when the list is closed, on a
//! pool of threads of ours, one list per thread (`victory-translate`).
//!
//! The translation is the one every call made at once before: each
//! recorded call is replayed, in order, through the same method. Only what
//! the title may change or free right after the call returns is taken when
//! the call is made:
//!
//! - arguments the title passes by pointer (root constants, viewports,
//!   scissors, blend factor, vertex and index buffer views, barriers and
//!   barrier groups, copy locations and boxes, clear values and
//!   rectangles), copied into the list's own memory ([`Arena`]);
//! - descriptors read through CPU handles, which D3D12 and the console read
//!   when the call is made: the render target and depth records of
//!   `OMSetRenderTargets` and of the clears, and the view an unordered
//!   access clear names; the replay reads the copies;
//! - pipelines: Grand Theft Auto VI releases some before it submits the
//!   lists that use them, so each one a list sets holds a reference from
//!   the call until its translation is done.
//!
//! What the GPU reads when it runs the list on the console is read at the
//! translation instead, which is later and so closer to it: the slots of
//! shader-visible descriptor heaps, title memory (constants, vertices,
//! indirect arguments: brought up to date at submission as before), the
//! textures placed in memory.
//!
//! The translation of a list is done before anything reads its host lists:
//! `ExecuteCommandLists` (before the queues' lock), `Reset` and the last
//! `Release` wait for it, and run it themselves if no thread of the pool
//! has started it ([`settle`]). Whoever else asks for a list's host list
//! while it is open (a host library recording into it, tests) has what was
//! written down so far translated first, on its own thread.
#![allow(clippy::too_many_arguments)]

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{Barrier, CopyLocation, List, Rect, This};
use crate::draw::{IndexView, VertexView};

/// Off, on, not read yet.
static MODE: AtomicU8 = AtomicU8::new(0);

/// Whether lists made or reset from now on defer their translation
/// (`VICTORY_DEFER_RECORD=1`).
pub(crate) fn on() -> bool {
    match MODE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = crate::switch::on("VICTORY_DEFER_RECORD")
                && crate::backend::GpuBackend::from_env() == crate::backend::GpuBackend::D3d12;
            MODE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

/// A title call written down: its arguments, those passed by pointer as
/// pointers into the list's [`Arena`].
#[derive(Clone, Copy)]
pub(super) enum Cmd {
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    Dispatch(u32, u32, u32),
    DispatchX(u32, u32, u32, u32),
    DispatchMesh(u32, u32, u32),
    DispatchMeshX(u32, u64, u64, u64),
    Indirect {
        signature: This,
        max: u32,
        arguments: This,
        offset: u64,
        count: This,
        count_offset: u64,
    },
    /// Compute (or graphics), root parameter, table.
    Table(bool, u32, u64),
    /// Compute, root parameter, value, offset.
    Constant(bool, u32, u32, u32),
    /// Compute, root parameter, values and their count, offset.
    Constants(bool, u32, *const u32, u32, u32),
    View(bool, u32, u64),
    Pipeline(This),
    Heaps(u32, *const This),
    IndexBuffer(*const IndexView),
    /// First slot, count, views (null: the slots are cleared).
    VertexBuffers(u32, u32, *const VertexView),
    Topology(u32),
    Viewports(u32, *const D3D12_VIEWPORT),
    Scissors(u32, *const RECT),
    BlendFactor(*const [f32; 4]),
    StencilRef(u32),
    DepthBounds(f32, f32),
    /// The copies of the render target records, and of the depth record
    /// (or 0), by their addresses.
    Targets(u32, *const u64, u64),
    Barrier(u32, *const Barrier),
    BarrierGroups(u32, *const u8),
    CopyBuffer(This, u64, This, u64, u64),
    CopyTexture(
        *const CopyLocation,
        [u32; 3],
        *const CopyLocation,
        *const [u32; 6],
    ),
    CopyResource(This, This),
    Resolve(This, u32, This, u32, u32),
    /// The record's copy, color, rectangles.
    ClearRtv(u64, *const [f32; 4], u32, *const Rect),
    ClearDsv(u64, u32, f32, u8, u32, *const Rect),
    /// Float, GPU handle, the view record's copy, resource, values, rectangles.
    ClearUav(bool, u64, u64, This, *const [u32; 4], u32, *const RECT),
    CopyMemory(u64, u64, u64, u32),
    Write32(u64, u32, u32, u32),
    Write64(u64, u64, u32, u32),
    Wait32(u64, u32, u32, u32, u32),
    Wait64(u64, u32, u64, u32),
    ResolveQueries(This, u32, u32, u32, This, u64),
}

/// The title methods [`Cmd`]s stand for, by [`Cmd::code`] (the watchdog's
/// report).
const NAMES: [&str; 34] = [
    "DrawInstanced",
    "DrawIndexedInstanced",
    "Dispatch",
    "DispatchX",
    "DispatchMesh",
    "DispatchMeshX",
    "ExecuteIndirect",
    "Set*RootDescriptorTable",
    "Set*Root32BitConstants",
    "Set*RootView",
    "SetPipelineState",
    "SetDescriptorHeaps",
    "IASetIndexBuffer",
    "IASetVertexBuffers",
    "IASetPrimitiveTopology",
    "RSSetViewports",
    "RSSetScissorRects",
    "OMSetBlendFactor",
    "OMSetStencilRef",
    "OMSetDepthBounds",
    "OMSetRenderTargets",
    "ResourceBarrier",
    "BarrierX",
    "CopyBufferRegion",
    "CopyTextureRegion",
    "CopyResource",
    "ResolveSubresource",
    "ClearRenderTargetView",
    "ClearDepthStencilView",
    "ClearUnorderedAccessView",
    "CopyMemoryX",
    "WriteValueBottomOfPipe",
    "WaitBitValueX",
    "ResolveQueryData",
];

impl Cmd {
    fn code(&self) -> u8 {
        match self {
            Cmd::Draw(..) => 0,
            Cmd::DrawIndexed(..) => 1,
            Cmd::Dispatch(..) => 2,
            Cmd::DispatchX(..) => 3,
            Cmd::DispatchMesh(..) => 4,
            Cmd::DispatchMeshX(..) => 5,
            Cmd::Indirect { .. } => 6,
            Cmd::Table(..) => 7,
            Cmd::Constant(..) | Cmd::Constants(..) => 8,
            Cmd::View(..) => 9,
            Cmd::Pipeline(..) => 10,
            Cmd::Heaps(..) => 11,
            Cmd::IndexBuffer(..) => 12,
            Cmd::VertexBuffers(..) => 13,
            Cmd::Topology(..) => 14,
            Cmd::Viewports(..) => 15,
            Cmd::Scissors(..) => 16,
            Cmd::BlendFactor(..) => 17,
            Cmd::StencilRef(..) => 18,
            Cmd::DepthBounds(..) => 19,
            Cmd::Targets(..) => 20,
            Cmd::Barrier(..) => 21,
            Cmd::BarrierGroups(..) => 22,
            Cmd::CopyBuffer(..) => 23,
            Cmd::CopyTexture(..) => 24,
            Cmd::CopyResource(..) => 25,
            Cmd::Resolve(..) => 26,
            Cmd::ClearRtv(..) => 27,
            Cmd::ClearDsv(..) => 28,
            Cmd::ClearUav(..) => 29,
            Cmd::CopyMemory(..) => 30,
            Cmd::Write32(..) | Cmd::Write64(..) => 31,
            Cmd::Wait32(..) | Cmd::Wait64(..) => 32,
            Cmd::ResolveQueries(..) => 33,
        }
    }
}

/// Memory of a list's own for what its calls pass by pointer: blocks that
/// never move while the list records (a draw state keeps the addresses of
/// the render target copies for the list's next segment), all reused once
/// the list is reset.
#[derive(Default)]
pub(super) struct Arena {
    blocks: Vec<Box<[u64]>>,
    /// The block being filled and the words of it taken.
    block: usize,
    used: usize,
}

/// Words in a block (64 KiB).
const BLOCK: usize = 8192;

impl Arena {
    /// A copy of `bytes` bytes at `from`, 8-byte aligned.
    fn copy_bytes(&mut self, from: *const u8, bytes: usize) -> *const u8 {
        let words = bytes.div_ceil(8).max(1);
        loop {
            match self.blocks.get(self.block) {
                Some(b) if self.used + words <= b.len() => break,
                // The next block, if this one is full (or too small).
                Some(_) => (self.block, self.used) = (self.block + 1, 0),
                // Past the last block: a new one.
                None => {
                    self.blocks
                        .push(vec![0u64; BLOCK.max(words)].into_boxed_slice());
                    break;
                }
            }
        }
        let at = self.blocks[self.block][self.used..]
            .as_mut_ptr()
            .cast::<u8>();
        self.used += words;
        // SAFETY: `bytes` readable at `from` (the caller's), `words * 8`
        // writable at `at`; distinct memory.
        unsafe { std::ptr::copy_nonoverlapping(from, at, bytes) };
        at
    }

    /// A copy of `items`, or null for none.
    fn copy<T: Copy>(&mut self, items: &[T]) -> *const T {
        const { assert!(align_of::<T>() <= 8) };
        if items.is_empty() {
            return std::ptr::null();
        }
        self.copy_bytes(items.as_ptr().cast(), size_of_val(items))
            .cast()
    }

    /// A copy of `count` items at `at` (null or none: null).
    pub(super) fn values<T: Copy>(&mut self, at: *const T, count: u32) -> *const T {
        if at.is_null() || count == 0 {
            return std::ptr::null();
        }
        // SAFETY: the title passes `count` items at `at`.
        self.copy(unsafe { std::slice::from_raw_parts(at, count as usize) })
    }

    fn reset(&mut self) {
        (self.block, self.used) = (0, 0);
    }
}

/// What a list records into on the title's thread.
#[derive(Default)]
pub(super) struct Recorder {
    cmds: Vec<Cmd>,
    arena: Arena,
    /// Pipelines and indirect command signatures held until translation.
    pins: Vec<usize>,
    // The title commonly reuses one signature across successive draws.
    last_signature: usize,
}

/// A list's deferred recording: written by the one thread recording into
/// the list (D3D12's rule), read by the translation once the list is
/// closed.
pub(super) struct Deferred {
    /// Whether this recording defers (decided when the list is made or
    /// reset, so a recording is never half one way).
    deferring: AtomicBool,
    /// The thread replaying the list's calls ([`me`], 0 for none): its calls
    /// into the list run at once, and other threads that ask for the list's
    /// host lists wait for the translation.
    replaying: std::sync::atomic::AtomicUsize,
    recorder: UnsafeCell<Recorder>,
    /// The translation of the closed recording, kept once done for the
    /// memory it hands back.
    job: Mutex<Option<Arc<Job>>>,
}

impl Default for Deferred {
    fn default() -> Self {
        Deferred {
            deferring: AtomicBool::new(on()),
            replaying: std::sync::atomic::AtomicUsize::new(0),
            recorder: UnsafeCell::default(),
            job: Mutex::new(None),
        }
    }
}

fn deferred<'a>(this: This) -> &'a Deferred {
    // SAFETY: the title passes one of our lists.
    unsafe { &(*this.cast::<List>()).defer }
}

/// Writes the call `f` makes down instead of translating it, if the list
/// defers: true then.
#[inline]
pub(super) fn record(this: This, f: impl FnOnce(&mut Arena) -> Cmd) -> bool {
    if this.is_null() {
        return false;
    }
    let d = deferred(this);
    if !d.deferring.load(Relaxed) || d.replaying.load(Relaxed) != 0 {
        return false;
    }
    // SAFETY: only the thread recording into the list touches its recorder
    // (D3D12: one at a time), and no translation of it runs (`replaying`).
    let r = unsafe { &mut *d.recorder.get() };
    let cmd = f(&mut r.arena);
    if let Cmd::Indirect { signature, .. } = cmd
        && !signature.is_null()
        && r.last_signature != signature as usize
        && crate::object::try_add_ref(signature)
    {
        // The guest signature owns the argument layout read by execute_indirect.
        r.last_signature = signature as usize;
        r.pins.push(signature as usize);
    }
    r.cmds.push(cmd);
    true
}

/// Holds a reference on `pipeline` until the recording is translated.
pub(super) fn pin(this: This, pipeline: This) {
    if this.is_null() || pipeline.is_null() {
        return;
    }
    let d = deferred(this);
    if !d.deferring.load(Relaxed) || d.replaying.load(Relaxed) != 0 {
        return;
    }
    if crate::object::try_add_ref(pipeline) {
        // SAFETY: as in `record`.
        unsafe { &mut *d.recorder.get() }
            .pins
            .push(pipeline as usize);
    }
}

thread_local! {
    static ME: u8 = const { 0 };
}

/// This thread, as the list's `replaying` names it (never 0).
fn me() -> usize {
    ME.with(|m| std::ptr::from_ref(m) as usize)
}

/// The record copy of a CPU descriptor handle's (0 stays 0).
pub(super) fn record_copy(arena: &mut Arena, handle: u64, bytes: usize) -> u64 {
    if handle == 0 {
        return 0;
    }
    arena.copy_bytes(handle as *const u8, bytes) as u64
}

const RECORD: usize = size_of::<crate::descriptor::RtvRecord>();
/// A view record's bytes (`crate::descriptor::view` reads 12).
const VIEW_RECORD: usize = size_of::<[u32; 3]>();

pub(super) fn targets(
    arena: &mut Arena,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) -> Cmd {
    let n = if handles.is_null() { 0 } else { count as usize };
    let mut standard = [0u64; 8];
    let mut extra;
    let copies = if n <= standard.len() {
        &mut standard[..n]
    } else {
        extra = vec![0u64; n];
        &mut extra[..]
    };
    for (i, c) in copies.iter_mut().enumerate() {
        let h = if one_range != 0 {
            // SAFETY: the title passes the first handle.
            (unsafe { *handles }) + 128 * i as u64
        } else {
            // SAFETY: the title passes `count` handles.
            unsafe { *handles.add(i) }
        };
        *c = record_copy(arena, h, RECORD);
    }
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    Cmd::Targets(
        n as u32,
        arena.copy(copies),
        record_copy(arena, depth, RECORD),
    )
}

pub(super) fn clear_rtv(
    arena: &mut Arena,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) -> Cmd {
    Cmd::ClearRtv(
        record_copy(arena, handle, RECORD),
        arena.values(color, 1),
        count,
        arena.values(rects, count),
    )
}

pub(super) fn clear_dsv(
    arena: &mut Arena,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) -> Cmd {
    Cmd::ClearDsv(
        record_copy(arena, handle, RECORD),
        flags,
        depth,
        stencil,
        count,
        arena.values(rects, count),
    )
}

pub(super) fn clear_uav(
    arena: &mut Arena,
    float: bool,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) -> Cmd {
    Cmd::ClearUav(
        float,
        gpu,
        record_copy(arena, cpu, VIEW_RECORD),
        resource,
        arena.values(values, 1),
        count,
        arena.values(rects, count),
    )
}

/// D3D12 emits a single global UAV barrier for a nonempty call. Only its
/// diagnostics read the headers (kind and count). No code on this path reads
/// any nested payload or depends on its address.
pub(super) fn barrier_groups(_arena: &mut Arena, count: u32, _groups: *const u8) -> Cmd {
    #[cfg(feature = "diagnostics")]
    if count > 0 && !_groups.is_null() {
        let headers: Vec<[u32; 4]> = (0..count)
            .map(|i| {
                let header = super::barrier_group_header(_groups, i);
                [header.kind, header.count, 0, 0]
            })
            .collect();
        return Cmd::BarrierGroups(count, _arena.copy(&headers).cast());
    }
    Cmd::BarrierGroups(count, std::ptr::null())
}

pub(super) fn copy_texture(
    arena: &mut Arena,
    dst: *const CopyLocation,
    at: [u32; 3],
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) -> Cmd {
    Cmd::CopyTexture(
        arena.values(dst, 1),
        at,
        arena.values(src, 1),
        arena.values(source_box, 1),
    )
}

/// Replays `cmds` into the list, in order, through the methods the title
/// called.
fn replay(this: This, cmds: &[Cmd], progress: &watchdog::Progress) {
    use super::state;
    for (at, &cmd) in cmds.iter().enumerate() {
        progress.at.store(at as u32, Relaxed);
        progress.cmd.store(cmd.code(), Relaxed);
        match cmd {
            Cmd::Draw(v, i, f, fi) => state::draw(this, v, i, f, fi),
            Cmd::DrawIndexed(n, i, f, b, fi) => state::draw_indexed(this, n, i, f, b, fi),
            Cmd::Dispatch(x, y, z) => state::dispatch(this, x, y, z),
            Cmd::DispatchX(x, y, z, flags) => super::dispatch_x(this, x, y, z, flags),
            Cmd::DispatchMesh(x, y, z) => state::dispatch_mesh(this, x, y, z),
            Cmd::DispatchMeshX(x, flags, indirect, payload) => {
                state::dispatch_mesh_x(this, x, flags, indirect, payload)
            }
            Cmd::Indirect {
                signature,
                max,
                arguments,
                offset,
                count,
                count_offset,
            } => {
                super::execute_indirect(
                    this,
                    signature,
                    max,
                    arguments,
                    offset,
                    count,
                    count_offset,
                );
            }
            Cmd::Table(true, slot, handle) => state::compute_table(this, slot, handle),
            Cmd::Table(false, slot, handle) => state::graphics_table(this, slot, handle),
            Cmd::Constant(true, slot, value, offset) => {
                state::compute_constant(this, slot, value, offset)
            }
            Cmd::Constant(false, slot, value, offset) => {
                state::graphics_constant(this, slot, value, offset)
            }
            Cmd::Constants(true, slot, values, count, offset) => {
                state::compute_constants(this, slot, count, values, offset)
            }
            Cmd::Constants(false, slot, values, count, offset) => {
                state::graphics_constants(this, slot, count, values, offset)
            }
            Cmd::View(true, slot, address) => state::compute_view(this, slot, address),
            Cmd::View(false, slot, address) => state::graphics_view(this, slot, address),
            Cmd::Pipeline(p) => super::set_pipeline(this, p),
            Cmd::Heaps(count, heaps) => state::heaps(this, count, heaps),
            Cmd::IndexBuffer(view) => state::index_buffer(this, view),
            Cmd::VertexBuffers(start, count, views) => {
                state::vertex_buffers(this, start, count, views)
            }
            Cmd::Topology(t) => state::topology(this, t),
            Cmd::Viewports(count, v) => state::viewports(this, count, v),
            Cmd::Scissors(count, r) => state::scissors(this, count, r),
            Cmd::BlendFactor(f) => state::blend_factor(this, f),
            Cmd::StencilRef(s) => state::stencil_ref(this, s),
            Cmd::DepthBounds(min, max) => super::depth_bounds(this, min, max),
            Cmd::Targets(count, copies, depth) => {
                let handles = if copies.is_null() {
                    &[][..]
                } else {
                    // SAFETY: `count` copies in the arena.
                    unsafe { std::slice::from_raw_parts(copies, count as usize) }
                };
                super::with_state(this, |list, s| s.set_targets(list, handles, depth));
            }
            Cmd::Barrier(count, barriers) => {
                super::barrier(this, count, barriers);
            }
            Cmd::BarrierGroups(count, groups) => super::barrier_groups(this, count, groups),
            Cmd::CopyBuffer(dst, dst_offset, src, src_offset, len) => {
                super::copy_buffer_region(this, dst, dst_offset, src, src_offset, len);
            }
            Cmd::CopyTexture(dst, [x, y, z], src, source_box) => {
                super::copy_texture_region(this, dst, x, y, z, src, source_box);
            }
            Cmd::CopyResource(dst, src) => super::copy_resource(this, dst, src),
            Cmd::Resolve(dst, dst_sub, src, src_sub, format) => {
                super::resolve(this, dst, dst_sub, src, src_sub, format)
            }
            Cmd::ClearRtv(handle, color, count, rects) => {
                super::clear_rtv(this, handle, color, count, rects)
            }
            Cmd::ClearDsv(handle, flags, depth, stencil, count, rects) => {
                super::clear_dsv(this, handle, flags, depth, stencil, count, rects);
            }
            Cmd::ClearUav(false, gpu, cpu, resource, values, count, rects) => {
                state::clear_unordered_uint(this, gpu, cpu, resource, values, count, rects);
            }
            Cmd::ClearUav(true, gpu, cpu, resource, values, count, rects) => {
                state::clear_unordered_float(this, gpu, cpu, resource, values, count, rects);
            }
            Cmd::CopyMemory(dst, src, len, flags) => super::copy_memory(this, dst, src, len, flags),
            Cmd::Write32(address, value, flush, flags) => {
                super::write32(this, address, value, flush, flags)
            }
            Cmd::Write64(address, value, flush, flags) => {
                super::write64(this, address, value, flush, flags)
            }
            Cmd::Wait32(address, comparison, reference, mask, flags) => {
                super::wait32(this, address, comparison, reference, mask, flags);
            }
            Cmd::Wait64(address, comparison, reference, flags) => {
                super::wait64(this, address, comparison, reference, flags)
            }
            Cmd::ResolveQueries(heap, kind, first, count, buffer, offset) => {
                super::resolve_queries(this, heap, kind, first, count, buffer, offset);
            }
        }
    }
}

/// What a translation replays: the calls and the pipelines they hold.
struct Work {
    cmds: Vec<Cmd>,
    pins: Vec<usize>,
    /// The recording closed before this one on the same thread, translated
    /// first (`VICTORY_DEFER_ORDER`); let go once it is.
    after: Option<Arc<Job>>,
}

/// A closed recording's translation.
pub(super) struct Job {
    list: usize,
    /// Taken by the thread that runs it; the calls' memory, emptied, after.
    work: UnsafeCell<Work>,
    /// Queued, running, done.
    state: AtomicU8,
    done: (Mutex<bool>, Condvar),
    closed: Instant,
    /// `VICTORY_DEFER_ORDER=thread`: the recording its thread closed next,
    /// given to the pool once this one is done, so that no thread of the
    /// pool waits for this one.
    next: Mutex<Option<Arc<Job>>>,
}

// SAFETY: `work` is touched by the one thread that won `state` (queued to
// running), then, once done, by the list's own thread after `settle`; the
// arena's pointers in it stay valid until the list is reset, which waits.
unsafe impl Send for Job {}
// SAFETY: as above.
unsafe impl Sync for Job {}

const QUEUED: u8 = 0;
const RUNNING: u8 = 1;
const DONE: u8 = 2;

impl Job {
    /// Runs it if no one has started it: true then.
    fn try_run(&self, by_pool: bool) -> bool {
        if self
            .state
            .compare_exchange(QUEUED, RUNNING, AcqRel, Acquire)
            .is_err()
        {
            return false;
        }
        // SAFETY: this thread won `state`.
        let work = unsafe { &mut *self.work.get() };
        // What the title recorded before on this thread is translated first,
        // as it was recorded first: a list's translation may look at what
        // an earlier one did (a texture it wrote, a copy it made in place).
        if let Some(before) = work.after.take() {
            before.wait_for(ORDER_WAITS);
        }
        let this = self.list as This;
        let started = Instant::now();
        STATS[WAITED_QUEUED].fetch_add((started - self.closed).as_nanos() as u64, Relaxed);
        let n = work.cmds.len();
        translate(this, &work.cmds, &mut work.pins, true);
        work.cmds.clear();
        let ns = started.elapsed().as_nanos() as u64;
        STATS[LISTS].fetch_add(1, Relaxed);
        STATS[COMMANDS].fetch_add(n as u64, Relaxed);
        STATS[TRANSLATE_NS].fetch_add(ns, Relaxed);
        STATS[LONGEST_NS].fetch_max(ns, Relaxed);
        if !by_pool {
            STATS[RUN_BY_JOINER].fetch_add(1, Relaxed);
        }
        self.state.store(DONE, Release);
        let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.done.1.notify_all();
        drop(done);
        // The thread's next recording may go now.
        let next = self.next.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(next) = next {
            pool::push(next);
        }
        true
    }

    /// Gives the pool `next` once this one is done (thread order): false if
    /// it is done already.
    fn chain(&self, next: &Arc<Job>) -> bool {
        let mut slot = self.next.lock().unwrap_or_else(|e| e.into_inner());
        // `try_run` marks it done before it takes `next`.
        if self.state.load(Acquire) == DONE {
            return false;
        }
        *slot = Some(next.clone());
        true
    }

    fn wait(&self) {
        self.wait_for(JOIN_WAITS);
    }

    /// Waits until it is done (or runs it), counted at `stat` and the one
    /// after (waits, nanoseconds).
    fn wait_for(&self, stat: usize) {
        if self.try_run(false) || self.state.load(Acquire) == DONE {
            return;
        }
        let started = Instant::now();
        let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            let (guard, timed_out) = self
                .done
                .1
                .wait_timeout(done, watchdog::REPORT)
                .unwrap_or_else(|e| e.into_inner());
            done = guard;
            if timed_out.timed_out() && !*done {
                watchdog::waiting(self.list, self.state.load(Acquire), started.elapsed());
            }
        }
        STATS[stat].fetch_add(1, Relaxed);
        STATS[stat + 1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Replays `cmds` into the list with its calls running at once (and
/// closes it, at the title's `Close`), then lets the pipelines go.
fn translate(this: This, cmds: &[Cmd], pins: &mut Vec<usize>, close: bool) {
    let d = deferred(this);
    d.replaying.store(me(), Release);
    let progress = watchdog::begin(this, cmds.len(), close);
    replay(this, cmds, &progress);
    progress.at.store(cmds.len() as u32, Relaxed);
    if close {
        super::close_now(this);
    }
    d.replaying.store(0, Release);
    unpin(pins);
}

fn unpin(pins: &mut Vec<usize>) {
    for p in pins.drain(..) {
        crate::object::release_ref(p as This);
    }
}

/// At the title's `Close`: the recording goes to the pool (true), if the
/// list defers.
pub(super) fn close(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let d = deferred(this);
    if !d.deferring.load(Relaxed) || d.replaying.load(Relaxed) == me() {
        return false;
    }
    // A recording closed before (twice without a reset) is translated first.
    wait_job(d);
    // SAFETY: as in `record`.
    let r = unsafe { &mut *d.recorder.get() };
    let spare = d.job.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut cmds = spare
        // SAFETY: done (`wait_job`), so no thread runs it.
        .map(|j| std::mem::take(unsafe { &mut (*j.work.get()).cmds }))
        .unwrap_or_default();
    std::mem::swap(&mut cmds, &mut r.cmds);
    r.last_signature = 0;
    let before = order_by_thread()
        .then(|| LAST.with(|l| l.replace(None)))
        .flatten();
    let job = Arc::new(Job {
        list: this as usize,
        work: UnsafeCell::new(Work {
            cmds,
            pins: std::mem::take(&mut r.pins),
            after: before.clone(),
        }),
        state: AtomicU8::new(QUEUED),
        done: (Mutex::new(false), Condvar::new()),
        closed: Instant::now(),
        next: Mutex::new(None),
    });
    if order_by_thread() {
        LAST.with(|l| l.set(Some(job.clone())));
    }
    *d.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job.clone());
    // In thread order it goes to the pool once the thread's recording
    // before it is translated.
    let chained = before.is_some_and(|b| b.chain(&job));
    if !chained {
        pool::push(job);
    }
    true
}

thread_local! {
    /// The last recording this thread closed (`VICTORY_DEFER_ORDER`).
    static LAST: std::cell::Cell<Option<Arc<Job>>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_DEFER_ORDER`: `thread` (the default) translates the lists one
/// thread closed in the order it closed them, as they were recorded before;
/// `any` lets them go in any order, all at once. What a list's translation
/// decides may follow from an earlier one's on the same thread (whether a
/// buffer goes in place, the textures the GPU writes at an address); the
/// tests find no difference, but in Grand Theft Auto VI a run in any order
/// hung in the loading screen with every thread waiting, which the tests do
/// not show yet, so `thread` stays the default until that is found (the
/// watchdog reports a translation that does not end, and where it is).
fn order_by_thread() -> bool {
    static THREAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *THREAD.get_or_init(|| std::env::var("VICTORY_DEFER_ORDER").map_or(true, |v| v != "any"))
}

fn wait_job(d: &Deferred) -> bool {
    let job = d.job.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(job) = job {
        job.wait();
        return true;
    }
    false
}

/// Everything the list recorded is translated: its closed recording's
/// translation is waited for (or run here), and calls written down since
/// are replayed here. Nothing while the list replays (its own methods ask).
pub(crate) fn settle(this: This) {
    if this.is_null() {
        return;
    }
    let d = deferred(this);
    // Asked by the list's own replay: it is being translated, here. Any
    // other thread waits for the translation below.
    if !d.deferring.load(Relaxed) || d.replaying.load(Acquire) == me() || wait_job(d) {
        return;
    }
    // SAFETY: called by the thread recording into the list, or with no
    // thread recording into it (a submission, a release).
    let r = unsafe { &mut *d.recorder.get() };
    if r.cmds.is_empty() {
        return;
    }
    // After what this thread closed before (`VICTORY_DEFER_ORDER`).
    if order_by_thread() {
        let last = LAST.with(|l| {
            let last = l.take();
            l.set(last.clone());
            last
        });
        if let Some(last) = last {
            last.wait_for(ORDER_WAITS);
        }
    }
    // The pipelines stay held until the recording is closed (later calls
    // may draw with them) or the list reset.
    let mut cmds = std::mem::take(&mut r.cmds);
    STATS[FLUSHES].fetch_add(1, Relaxed);
    STATS[FLUSHED].fetch_add(cmds.len() as u64, Relaxed);
    translate(this, &cmds, &mut Vec::new(), false);
    cmds.clear();
    // SAFETY: as above; the replay wrote nothing down (`replaying`).
    unsafe { &mut *d.recorder.get() }.cmds = cmds;
}

/// At the title's `Reset` (after [`settle`]), reuse the arena for the next recording.
pub(super) fn restart(this: This) {
    let d = deferred(this);
    if !d.deferring.load(Relaxed) {
        // The switch and backend are fixed for the lifetime of the process.
        return;
    }
    // SAFETY: settled; the list's own thread.
    let r = unsafe { &mut *d.recorder.get() };
    r.arena.reset();
    r.last_signature = 0;
    unpin(&mut r.pins);
    if let Some(job) = d.job.lock().unwrap_or_else(|e| e.into_inner()).take()
        && r.cmds.capacity() == 0
    {
        // SAFETY: done (`settle` waited).
        r.cmds = std::mem::take(unsafe { &mut (*job.work.get()).cmds });
    }
}

/// At the list's last `Release` (after [`settle`]): what it held goes.
pub(super) fn forget(this: This) {
    let d = deferred(this);
    if !d.deferring.load(Relaxed) {
        return;
    }
    // SAFETY: settled, and the last reference.
    unpin(&mut unsafe { &mut *d.recorder.get() }.pins);
    d.job.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// The translation pool: `VICTORY_DEFER_WORKERS` threads (default: half
/// the processors, 2 to 8), started with the first closed recording. A
/// thread done with a list looks for the next one for
/// `VICTORY_DEFER_SPIN_US` (default 200) before it sleeps: the title closes
/// lists in bursts, and waking a sleeping thread takes a millisecond or two
/// under Wine (a list waited 1.7-2.8 ms in the queue in the list bench).
mod pool {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static QUEUE: (Mutex<std::collections::VecDeque<Arc<Job>>>, Condvar) = (
        Mutex::new(std::collections::VecDeque::new()),
        Condvar::new(),
    );
    /// Jobs in the queue, read without its lock by threads looking for one.
    static QUEUED: AtomicUsize = AtomicUsize::new(0);
    /// Threads asleep on the queue (changed under its lock).
    static ASLEEP: AtomicUsize = AtomicUsize::new(0);

    fn env(name: &str) -> Option<usize> {
        std::env::var(name).ok().and_then(|v| v.parse().ok())
    }

    /// Jobs queued and threads asleep now (the watchdog's report).
    pub(super) fn state() -> (usize, usize) {
        (QUEUED.load(Relaxed), ASLEEP.load(Relaxed))
    }

    pub(super) fn workers() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            env("VICTORY_DEFER_WORKERS")
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map_or(4, |n| n.get() / 2)
                        .clamp(2, 8)
                })
                .max(1)
        })
    }

    fn spin() -> std::time::Duration {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        std::time::Duration::from_micros(
            *US.get_or_init(|| env("VICTORY_DEFER_SPIN_US").map_or(200, |n| n as u64)),
        )
    }

    pub(super) fn push(job: Arc<Job>) {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let n = workers();
            tracing::info!(
                threads = n,
                "deferred list recording: translation on a pool of threads"
            );
            for k in 0..n {
                let _ = std::thread::Builder::new()
                    .name(format!("victory-translate-{k}"))
                    .spawn(work);
            }
        });
        let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
        queue.push_back(job);
        QUEUED.fetch_add(1, Release);
        // A thread looking for work finds it without being woken.
        let wake = ASLEEP.load(Relaxed) > 0;
        drop(queue);
        if wake {
            QUEUE.1.notify_one();
        }
    }

    fn take() -> Arc<Job> {
        let looking = Instant::now();
        let spin = spin();
        loop {
            if QUEUED.load(Acquire) > 0 || looking.elapsed() >= spin {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = queue.pop_front() {
                        QUEUED.fetch_sub(1, Relaxed);
                        return job;
                    }
                    if looking.elapsed() < spin {
                        break;
                    }
                    ASLEEP.fetch_add(1, Relaxed);
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                    ASLEEP.fetch_sub(1, Relaxed);
                }
            }
            std::hint::spin_loop();
        }
    }

    fn work() {
        loop {
            take().try_run(true);
        }
    }
}

/// Translations that take long, reported (`VICTORY_DEFER_RECORD`): a list
/// translated or a wait for one that lasts [`watchdog::REPORT`] or longer is
/// logged with the list, the call being replayed, the thread, and the pool,
/// and again at every multiple of it, so a translation that never ends says
/// where it is.
mod watchdog {
    use super::*;

    /// A translation under way.
    pub(super) struct Progress {
        list: usize,
        calls: usize,
        close: bool,
        started: Instant,
        thread: String,
        /// The call being replayed (its index) and its method ([`NAMES`]).
        pub(super) at: std::sync::atomic::AtomicU32,
        pub(super) cmd: AtomicU8,
        /// Reports made of it.
        reported: std::sync::atomic::AtomicU32,
    }

    /// How long a translation or a wait for one runs before it is reported.
    pub(super) const REPORT: std::time::Duration = std::time::Duration::from_secs(5);

    static RUNNING: Mutex<Vec<Arc<Progress>>> = Mutex::new(Vec::new());

    /// A translation of `calls` calls of `list` begins on this thread;
    /// dropped, it is over.
    pub(super) fn begin(list: This, calls: usize, close: bool) -> Running {
        start();
        let p = Arc::new(Progress {
            list: list as usize,
            calls,
            close,
            started: Instant::now(),
            thread: thread_name(),
            at: std::sync::atomic::AtomicU32::new(0),
            cmd: AtomicU8::new(u8::MAX),
            reported: std::sync::atomic::AtomicU32::new(0),
        });
        RUNNING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(p.clone());
        Running(p)
    }

    pub(super) struct Running(Arc<Progress>);

    impl std::ops::Deref for Running {
        type Target = Progress;
        fn deref(&self) -> &Progress {
            &self.0
        }
    }

    impl Drop for Running {
        fn drop(&mut self) {
            let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
            running.retain(|p| !Arc::ptr_eq(p, &self.0));
            drop(running);
            let reported = self.0.reported.load(Relaxed);
            if reported > 0 {
                tracing::warn!(
                    list = format_args!("{:#x}", self.0.list),
                    secs = self.0.started.elapsed().as_secs_f64(),
                    "a list's translation reported as long ended"
                );
            }
        }
    }

    fn thread_name() -> String {
        let name = std::thread::current().name().unwrap_or("").to_owned();
        // SAFETY: no arguments.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        format!("{tid:#x} {name}")
    }

    /// A wait of this thread for `list`'s translation (in `state`) has
    /// lasted `waited`.
    pub(super) fn waiting(list: usize, state: u8, waited: std::time::Duration) {
        tracing::warn!(
            list = format_args!("{list:#x}"),
            state = ["queued", "running", "done"]
                .get(usize::from(state))
                .copied()
                .unwrap_or("?"),
            thread = thread_name(),
            secs = waited.as_secs_f64(),
            "a wait for a list's translation is long (VICTORY_DEFER_RECORD)"
        );
        report();
    }

    fn start() {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-translate-watch".into())
                .spawn(|| {
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(1));
                        report();
                    }
                });
        });
    }

    /// Logs the translations running for [`REPORT`] or longer, once per
    /// [`REPORT`] each, and the pool's state with them.
    fn report() {
        let running: Vec<Arc<Progress>> = RUNNING.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut any = false;
        for p in &running {
            let took = p.started.elapsed();
            let due = (took.as_secs() / REPORT.as_secs()) as u32;
            if due == 0 || p.reported.fetch_max(due, Relaxed) >= due {
                continue;
            }
            any = true;
            let at = p.at.load(Relaxed);
            let cmd = NAMES
                .get(usize::from(p.cmd.load(Relaxed)))
                .copied()
                .unwrap_or("none yet");
            tracing::warn!(
                list = format_args!("{:#x}", p.list),
                thread = %p.thread,
                secs = took.as_secs_f64(),
                call = at,
                calls = p.calls,
                method = cmd,
                closing = p.close && at as usize >= p.calls,
                "a list's translation is long (VICTORY_DEFER_RECORD): where it is"
            );
        }
        if any {
            let (queued, asleep) = pool::state();
            tracing::warn!(
                translating = running.len(),
                threads = pool::workers(),
                queued,
                asleep,
                "the translation pool now"
            );
        }
    }
}

const LISTS: usize = 0;
const COMMANDS: usize = 1;
const TRANSLATE_NS: usize = 2;
const LONGEST_NS: usize = 3;
const RUN_BY_JOINER: usize = 4;
const JOIN_WAITS: usize = 5;
const JOIN_WAIT_NS: usize = 6;
const WAITED_QUEUED: usize = 7;
const FLUSHES: usize = 8;
const FLUSHED: usize = 9;
const ORDER_WAITS: usize = 10;
const ORDER_WAIT_NS: usize = 11;
// `Job::wait_for` counts the time in the counter after the waits'.
const _: () = assert!(JOIN_WAIT_NS == JOIN_WAITS + 1 && ORDER_WAIT_NS == ORDER_WAITS + 1);
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// The deferred translations since the last call: lists, commands,
/// nanoseconds translating, the longest list's, lists the joiner ran,
/// joins that waited and how long, nanoseconds lists waited in the queue,
/// open lists translated where asked and their commands, waits for the
/// list closed before on the same thread and how long.
pub(crate) fn take_stats() -> [u64; 12] {
    std::array::from_fn(|i| STATS[i].swap(0, Relaxed))
}

/// One line for the frame report, if any list deferred.
pub(crate) fn line(frames: f64) -> Option<String> {
    let [
        lists,
        cmds,
        ns,
        longest,
        joiner,
        waits,
        wait_ns,
        queued_ns,
        flushes,
        flushed,
        order_waits,
        order_ns,
    ] = take_stats();
    if lists == 0 && flushes == 0 {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6;
    let per = |a: u64, n: u64| if n == 0 { 0.0 } else { a as f64 / n as f64 };
    Some(format!(
        "deferred list recording (VICTORY_DEFER_RECORD=1, {} threads), per frame: {:.1} lists, {:.0} calls translated in {:.1} ms ({:.0} us a list, {:.2} us a call, longest list {:.1} ms), {:.1} lists run by the thread that waited for them, {:.1} waits for a translation {:.2} ms, {:.0} us a list queued before its translation, {:.1} waits for the thread's list before {:.2} ms; open lists translated where asked {:.1} ({:.0} calls)",
        pool::workers(),
        lists as f64 / frames,
        cmds as f64 / frames,
        ms(ns) / frames,
        per(ns, lists) / 1e3,
        per(ns, cmds) / 1e3,
        ms(longest),
        joiner as f64 / frames,
        waits as f64 / frames,
        ms(wait_ns) / frames,
        per(queued_ns, lists) / 1e3,
        order_waits as f64 / frames,
        ms(order_ns) / frames,
        flushes as f64 / frames,
        flushed as f64 / frames,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enhanced_barriers_preserve_only_headers_used_by_d3d12() {
        let payload = [0u64; 8];
        let address = payload.as_ptr() as u64;
        let mut bytes = vec![0u8];
        for word in [2, 1, address as u32, (address >> 32) as u32] {
            bytes.extend_from_slice(&word.to_ne_bytes());
        }
        let mut arena = Arena::default();
        let Cmd::BarrierGroups(count, snapshot) =
            barrier_groups(&mut arena, 1, bytes[1..].as_ptr())
        else {
            panic!("expected an enhanced barrier");
        };
        drop(bytes);
        assert_eq!(count, 1);
        #[cfg(feature = "diagnostics")]
        // SAFETY: the snapshot contains one aligned four-word group header.
        unsafe {
            assert_eq!(*snapshot.cast::<[u32; 4]>(), [2, 1, 0, 0]);
        }
        #[cfg(not(feature = "diagnostics"))]
        assert!(snapshot.is_null());
    }

    #[test]
    fn the_arena_keeps_its_copies_where_they_are_and_reuses_them_after_a_reset() {
        let mut arena = Arena::default();
        let first = arena.copy(&[1u32, 2, 3]);
        let mut kept = Vec::new();
        for i in 0..3 * BLOCK as u64 {
            kept.push((i, arena.copy(&[i])));
        }
        let big: Vec<u64> = (0..2 * BLOCK as u64).collect();
        let at = arena.copy(&big);
        // SAFETY: copies in the arena, which has not been reset.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(first, 3), &[1, 2, 3]);
            for (i, p) in &kept {
                assert_eq!(**p, *i);
            }
            assert_eq!(std::slice::from_raw_parts(at, big.len()), &big[..]);
        }
        let blocks = arena.blocks.len();
        arena.reset();
        for i in 0..3 * BLOCK as u64 {
            arena.copy(&[i]);
        }
        arena.copy(&big);
        assert_eq!(arena.blocks.len(), blocks, "the blocks are reused");
        assert!(arena.copy::<u32>(&[]).is_null());
    }

    #[test]
    fn a_call_is_a_few_words() {
        assert!(size_of::<Cmd>() <= 56, "{}", size_of::<Cmd>());
    }
}
