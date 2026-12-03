//! Records whole-heap descriptor deltas at ExecuteCommandLists. The command
//! list supplies identity and the execution boundary supplies contents.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_metal::wire::BufferBinding;
use victory_metal::wire_v3::{
    CommandV3, DescriptorHeapRefV3, DescriptorHeapSlotV3, DescriptorHeapUpdateV3,
    DescriptorTableEntryV3, MAX_HEAP_CHANGES, MAX_WHOLE_SAMPLERS, MAX_WHOLE_VIEW_DESCRIPTORS,
    SubmissionV3,
};

use super::{Heap, SHADER_HEAPS, VIEW_TAG, View, heap_at, view_at, views_forgot};
use crate::native_metal::bindings::{self, DescriptorSlot};
use crate::native_metal::queue;

pub(crate) static SUBMIT: Mutex<()> = Mutex::new(());
static NEXT_VERSION: AtomicU64 = AtomicU64::new(1);
static RESET: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
pub(super) struct Snapshot {
    bytes: Vec<u8>,
    scratch: Vec<u8>,
    reference: Option<DescriptorHeapRefV3>,
    // Only non-null entries and unresolved tagged writes need reconsideration
    // when a resource dies or its guest VA mapping changes.
    live: BTreeMap<u32, Option<(DescriptorTableEntryV3, u32)>>,
    forgot: u64,
    mapping: u64,
    reset: u64,
    version: u64,
}

pub(crate) fn reset_after_send_failure() {
    RESET.fetch_add(1, Ordering::Relaxed);
}

/// Whole-heap captures, bytes scanned, scan microseconds and in-place scans
/// (Cycle 76 attribution of the execute cost under Rosetta).
static CAPTURES: AtomicU64 = AtomicU64::new(0);
static CAPTURE_BYTES: AtomicU64 = AtomicU64::new(0);
static CAPTURE_SCAN_US: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_CAPTURES: AtomicU64 = AtomicU64::new(0);

/// `(captures, bytes scanned, scan microseconds, in-place range scans)`.
pub(crate) fn capture_counts() -> (u64, u64, u64, u64) {
    (
        CAPTURES.load(Ordering::Relaxed),
        CAPTURE_BYTES.load(Ordering::Relaxed),
        CAPTURE_SCAN_US.load(Ordering::Relaxed),
        IN_PLACE_CAPTURES.load(Ordering::Relaxed),
    )
}

#[derive(Default)]
pub(crate) struct ExecuteCapture {
    seen: HashSet<DescriptorHeapRefV3>,
    reset: u64,
}

pub(crate) fn updates(
    submissions: &[SubmissionV3],
    execution: &mut ExecuteCapture,
) -> Vec<CommandV3> {
    let reset = RESET.load(Ordering::Relaxed);
    if execution.reset != reset {
        execution.seen.clear();
        execution.reset = reset;
    }
    let mut updates = Vec::new();
    // Producer continuations restate their own bindings. Copy and clear
    // submissions can carry heap state but never execute a shader using it.
    for command in submissions
        .iter()
        .filter(|submission| queue::reads_shader_descriptors(&submission.commands))
        .flat_map(|submission| &submission.commands)
    {
        let CommandV3::SetDescriptorHeaps(heaps) = command else {
            continue;
        };
        for reference in [heaps.cbv_srv_uav, heaps.sampler].into_iter().flatten() {
            if reference.active && execution.seen.insert(reference) {
                if let Some(update) = capture(reference) {
                    let mut previous_version = update.previous_version;
                    // Large sparse heaps may need several consecutive wire
                    // records even though each record's index is unrestricted.
                    for slots in update
                        .slots
                        .chunks(MAX_HEAP_CHANGES)
                        .chain(update.slots.is_empty().then_some(&[][..]))
                    {
                        let version = NEXT_VERSION.fetch_add(1, Ordering::Relaxed);
                        updates.push(CommandV3::UpdateDescriptorHeap(DescriptorHeapUpdateV3 {
                            heap: Some(reference),
                            previous_version,
                            version,
                            slots: slots.to_vec(),
                        }));
                        previous_version = version;
                    }
                    set_current_version(reference, previous_version);
                }
            }
        }
    }
    updates
}

struct Changes {
    previous_version: u64,
    slots: Vec<DescriptorHeapSlotV3>,
}

fn tracked(reference: DescriptorHeapRefV3, heaps: &[(u64, u64, usize)]) -> Option<&Heap> {
    let at = heap_at(heaps, reference.gpu_base)?;
    // SAFETY: the caller holds the read guard which keeps the heap live.
    let heap = unsafe { &*(at as *const Heap) };
    (heap.start == reference.gpu_base
        && heap.descriptor_stride() == Some(reference.stride)
        && heap.descriptor_count() == reference.count)
        .then_some(heap)
}

fn set_current_version(reference: DescriptorHeapRefV3, version: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(heap) = tracked(reference, &heaps) {
        heap.native_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .version = version;
    }
}

fn capture(reference: DescriptorHeapRefV3) -> Option<Changes> {
    let started = std::time::Instant::now();
    let sampler = reference.stride == 16;
    let cap = if sampler {
        MAX_WHOLE_SAMPLERS
    } else {
        MAX_WHOLE_VIEW_DESCRIPTORS
    };
    if reference.count > cap {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let heap = tracked(reference, &heaps)?;
    let stride = reference.stride as usize;
    let start = heap.start as usize;
    let end = start + reference.count as usize * stride;
    let mut snapshot = heap
        .native_snapshot
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let reset = RESET.load(Ordering::Relaxed);
    let initial = snapshot.reference != Some(reference) || snapshot.reset != reset;
    let had_version = if initial { 0 } else { snapshot.version };
    let forgot = views_forgot();
    let mapping = bindings::resolver_generation();
    let revalidate = snapshot.forgot != forgot || snapshot.mapping != mapping;
    let mut changed = BTreeMap::new();

    if initial {
        snapshot.bytes.clear();
        snapshot.bytes.resize(end - start, 0);
        snapshot.live.clear();
    }
    let ranges = match &heap.written {
        Some(watch) if !initial => {
            let mut ranges = watch.untracked(start, end);
            ranges.extend(watch.take(start, end));
            ranges
        }
        _ => vec![(start, end)],
    };
    let Snapshot {
        bytes,
        scratch,
        live,
        ..
    } = &mut *snapshot;
    for (from, to) in ranges {
        let begin = (from - start) / stride * stride;
        let end = (to - start).div_ceil(stride) * stride;
        let old = &mut bytes[begin..end];
        CAPTURE_BYTES.fetch_add(old.len() as u64, Ordering::Relaxed);
        // Cycle 76: a committed span is compared in place. Under Rosetta there
        // is no write watch, so every execute that binds the heap scans its
        // whole span; copying it through `ReadProcessMemory` first doubled
        // the memory traffic and added a kernel round trip per capture. A span
        // that is not wholly committed keeps the guarded copy.
        #[cfg(windows)]
        let in_place = crate::texture::committed((start + begin) as *const u8, old.len());
        #[cfg(not(windows))]
        let in_place = false;
        if in_place {
            IN_PLACE_CAPTURES.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `committed` proved every page of the span readable; the
            // title may write it concurrently, exactly as during the copy this
            // replaces, and a torn slot is caught by the next capture.
            let now_all = unsafe {
                std::slice::from_raw_parts((start + begin) as *const u8, old.len())
            };
            const PAGE_BYTES: usize = 4096;
            for (page, (now, before)) in now_all
                .chunks(PAGE_BYTES)
                .zip(old.chunks_mut(PAGE_BYTES))
                .enumerate()
            {
                if now == before {
                    continue;
                }
                let first = (begin + page * PAGE_BYTES) / stride;
                for (index, (now, before)) in now
                    .chunks_exact(stride)
                    .zip(before.chunks_exact_mut(stride))
                    .enumerate()
                {
                    if now != before {
                        before.copy_from_slice(now);
                        changed.insert((first + index) as u32, slot_words(now));
                    }
                }
            }
            continue;
        }
        scratch.resize(old.len(), 0);
        crate::host::copy_mapped(
            scratch.as_mut_ptr(),
            (start + begin) as *const u8,
            old.len(),
            false,
        );
        // Compare whole pages before decoding individual slots. One dirty
        // descriptor should not force a scalar walk over the other pages.
        const PAGE_BYTES: usize = 4096;
        for (page, (now, before)) in scratch
            .chunks(PAGE_BYTES)
            .zip(old.chunks_mut(PAGE_BYTES))
            .enumerate()
        {
            if now == before {
                continue;
            }
            let first = (begin + page * PAGE_BYTES) / stride;
            for (index, (now, before)) in now
                .chunks_exact(stride)
                .zip(before.chunks_exact_mut(stride))
                .enumerate()
            {
                if now != before {
                    before.copy_from_slice(now);
                    changed.insert((first + index) as u32, slot_words(now));
                }
            }
        }
    }
    if revalidate {
        for &index in live.keys() {
            let offset = index as usize * stride;
            changed
                .entry(index)
                .or_insert_with(|| slot_words(&bytes[offset..offset + stride]));
        }
    }

    CAPTURES.fetch_add(1, Ordering::Relaxed);
    CAPTURE_SCAN_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    if changed.is_empty() && !initial {
        snapshot.forgot = forgot;
        snapshot.mapping = mapping;
        return None;
    }
    // Releasing the heap registry before resolving descriptors avoids nesting
    // it with resource creation, registration, and the queue's session lock.
    drop(snapshot);
    drop(heaps);
    let resolver = bindings::resolver();
    let report = initial && slot_report_enabled();
    let mut unresolved = 0usize;
    let mut census: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut evidence: Vec<SlotEvidence> = Vec::new();
    let mut resolved_records = HashMap::new();
    let entries: Vec<_> = changed
        .into_iter()
        .map(|(index, words)| {
            let tagged = words[0] == VIEW_TAG;
            if slot_is_null(sampler, words) {
                return (index, None, tagged);
            }
            // A heap can contain thousands of copies of one hardware
            // descriptor. Resolve its backing once for this snapshot.
            let outcome = match resolved_records.get(&words) {
                Some(&outcome) => outcome,
                None => {
                    let outcome = resolve_slot(sampler, words, resolver.as_deref());
                    if resolved_records.len() < 4096 {
                        resolved_records.insert(words, outcome);
                    }
                    outcome
                }
            };
            match outcome {
                Ok(entry) => (index, Some(entry), tagged),
                Err(reason) => {
                    unresolved += 1;
                    if report {
                        *census.entry(reason).or_default() += 1;
                        evidence.push(SlotEvidence::new(index, reason, &words, sampler));
                    }
                    (index, None, tagged)
                }
            }
        })
        .collect();
    if report {
        tracing::info!(
            total = evidence.len(),
            classes = census.len(),
            "whole heap unresolved slot report"
        );
        // One line per distinct reason is the census a live boot needs; the
        // per-slot lines that follow are capped so a huge heap cannot flood
        // the log, and they carry descriptor words, not title bytes.
        for (reason, count) in &census {
            tracing::info!(reason, count, "whole heap unresolved class");
        }
        const MAX_REPORTED_SLOTS: usize = 32;
        for slot in evidence.iter().take(MAX_REPORTED_SLOTS) {
            let (image_type, image_format, image_width, image_height, image_mips) =
                slot.image.map_or((0, 0, 0, 0, 0), |image| {
                    (
                        image.image_type,
                        image.format,
                        image.width,
                        image.height,
                        image.mip_levels,
                    )
                });
            tracing::info!(
                index = slot.index,
                class = slot.class,
                reason = slot.reason,
                words = ?slot.words,
                address = format_args!("{:#x}", slot.address),
                image_type,
                image_format,
                image_width,
                image_height,
                image_mips,
                "whole heap unresolved slot"
            );
        }
        if evidence.len() > MAX_REPORTED_SLOTS {
            tracing::info!(
                reported = MAX_REPORTED_SLOTS,
                total = evidence.len(),
                "whole heap unresolved slots truncated"
            );
        }
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let heap = tracked(reference, &heaps)?;
    let mut snapshot = heap
        .native_snapshot
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut slots = Vec::new();
    for (index, entry, tagged) in entries {
        let old = snapshot.live.get(&index).copied().flatten();
        if old != entry {
            slots.push(DescriptorHeapSlotV3 {
                index,
                descriptor: entry.map(|(entry, _)| entry),
                view_stride: entry.map_or(0, |(_, stride)| stride),
            });
        }
        if entry.is_some() || tagged {
            snapshot.live.insert(index, entry);
        } else {
            snapshot.live.remove(&index);
        }
    }
    snapshot.forgot = forgot;
    snapshot.mapping = mapping;
    snapshot.reference = Some(reference);
    snapshot.reset = reset;
    if initial {
        tracing::info!(
            sampler,
            count = reference.count,
            converted = slots.len(),
            unresolved,
            write_watch = heap.written.is_some(),
            capture_us = started.elapsed().as_micros() as u64,
            "whole heap snapshot"
        );
    }
    (initial || !slots.is_empty()).then_some(Changes {
        previous_version: had_version,
        slots,
    })
}

fn slot_words(bytes: &[u8]) -> [u32; 8] {
    let mut words = [0; 8];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes(chunk.try_into().expect("descriptor word"));
    }
    words
}

fn slot_is_null(sampler: bool, words: [u32; 8]) -> bool {
    if words[0] == VIEW_TAG {
        return false;
    }
    if sampler {
        return words.iter().all(|&word| word == 0);
    }
    // A native null view can still carry format, stride and mode bits.
    // An image address uses eight high bits, a buffer address uses sixteen.
    let image = words[3] >> 28 >= 8;
    let high_bits = if image { 0xff } else { 0xffff };
    (words[0] == 0 && words[1] & high_bits == 0) || (!image && words[2] == 0)
}

/// Whether the first whole-heap snapshot should record per-slot evidence.
///
/// Off by default: the evidence walks every unresolved slot once and writes
/// bounded lines. A live boot opts in with `VICTORY_METAL_HEAP_SLOT_REPORT`.
fn slot_report_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_METAL_HEAP_SLOT_REPORT")
            .is_some_and(|value| !value.is_empty() && value != "0")
    })
}

/// The bounded per-slot evidence for one unresolved whole-heap slot: the
/// kind, the eight descriptor words, the decoded image fields and the
/// resolver's own refusal reason. No title bytes, strings or paths.
struct SlotEvidence {
    index: u32,
    reason: &'static str,
    class: &'static str,
    words: [u32; 8],
    image: Option<bindings::RawImageDescriptor>,
    address: u64,
}

impl SlotEvidence {
    fn new(index: u32, reason: &'static str, words: &[u32; 8], sampler: bool) -> Self {
        let image = bindings::rdna2_image_descriptor(words);
        let class = if words[0] == VIEW_TAG {
            "tagged-view"
        } else if sampler {
            "sampler-record"
        } else if image.is_some() {
            "raw-image"
        } else {
            "raw-buffer"
        };
        let address = if words[0] == VIEW_TAG || sampler {
            0
        } else {
            image.map_or_else(
                || u64::from(words[0]) | (u64::from(words[1] & 0xFFFF) << 32),
                |image| image.address,
            )
        };
        Self {
            index,
            reason,
            class,
            words: *words,
            image,
            address,
        }
    }
}

/// Resolves one live-view tag, raw buffer or raw texture descriptor.
///
/// `Err` is the resolver's own bounded refusal reason: the slot stays
/// unresolved and is counted, never replaced by a placeholder.
fn resolve_slot(
    sampler: bool,
    words: [u32; 8],
    resolver: Option<&dyn bindings::GuestRangeResolver>,
) -> Result<(DescriptorTableEntryV3, u32), &'static str> {
    let mut stride = 0;
    let tagged = words[0] == VIEW_TAG;
    let slot = if tagged {
        let view = view_at(words[1], words[2]).ok_or("a tagged view is stale or released")?;
        if !sampler {
            stride = super::host::view_stride(&view) | super::host::view_kind(&view);
        }
        if let View::ConsoleSampler(words) = &*view {
            let desc = crate::sampler::console(words, false);
            // SAFETY: D3D12_SAMPLER_DESC has the same 13-word ABI accepted
            // by the ordinary CreateSampler registration path.
            let words = unsafe {
                std::ptr::from_ref(&desc)
                    .cast::<[u32; 13]>()
                    .read_unaligned()
            };
            let handle = crate::list::sampler_entry(&words)
                .map_err(|_| "a console sampler has no host sampler entry")?;
            return Ok((DescriptorTableEntryV3::Sampler(handle), 0));
        }
        crate::list::descriptor_view_slot(Some(view))
    } else if sampler {
        let raw = [words[0], words[1], words[2], words[3]];
        let desc = bindings::rdna2_sampler_state(&raw)?;
        let handle = queue::register_sampler_state(&desc)
            .map_err(|_| "a raw sampler has no host sampler state")?;
        return Ok((DescriptorTableEntryV3::Sampler(handle), 0));
    } else {
        // A raw buffer view stores the hardware stride alongside BASE_ADDR.
        stride = ((words[1] >> 16) & 0x3fff).max(1);
        bindings::rdna2_view_descriptor_slot(&words)
    };
    match slot {
        DescriptorSlot::Live(_, binding) if !sampler => {
            let resolver = resolver.ok_or("no guest range resolver is installed")?;
            let length = binding.len.min(u64::from(u32::MAX));
            let window = queue::resolve_guest_window_cached(resolver, binding.address, length)
                .ok()
                .or_else(|| {
                    if tagged {
                        return None;
                    }
                    // Hardware views may claim an unbounded interval. Use
                    // the same real-backed prefix policy as table bindings.
                    let (range, length) =
                        resolver.resolve_clamped(binding.address, length).ok()?;
                    let offset = queue::window_offset(&range, binding.address)?;
                    Some(queue::GuestWindow { range, offset, length })
                })
                .ok_or("a raw buffer descriptor's range does not resolve")?;
            queue::register_allocation_cached(window.range.allocation_id)
                .map_err(|_| "a raw buffer descriptor's allocation is not registered")?;
            Ok((
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: window.range.allocation_id,
                    generation: window.range.generation,
                    offset: window.offset,
                    length: window.length,
                }),
                stride.max(1),
            ))
        }
        DescriptorSlot::Texture(_, handle) if !sampler => {
            if queue::texture_registered(handle) {
                return Ok((DescriptorTableEntryV3::Texture(handle), 0));
            }
            if tagged {
                return Err("a tagged texture view is not registered");
            }
            resolve_raw_texture(handle, &words)
        }
        DescriptorSlot::Sampler(handle) if sampler => {
            Ok((DescriptorTableEntryV3::Sampler(handle), 0))
        }
        DescriptorSlot::Empty => Err("a raw descriptor is empty"),
        DescriptorSlot::Unresolvable(reason) => Err(reason),
        _ => Err("a raw view descriptor is neither a texture nor a buffer"),
    }
}

/// Resolves a raw image descriptor whose address the host does not know,
/// registering the live guest object's own texture when one exists.
///
/// A registered handle takes the same one-boolean path it always did, so the
/// clean-bind cost does not change. Only an unregistered raw image descriptor
/// consults the resource registry; a slot whose object is absent stays
/// unresolved with the reason, never a placeholder.
fn resolve_raw_texture(
    handle: u64,
    words: &[u32; 8],
) -> Result<(DescriptorTableEntryV3, u32), &'static str> {
    let resolution = bindings::raw_texture_resolution(
        words,
        |address| {
            queue::texture_registered(address)
                && !crate::resource::texture_address_has_aliases(address)
        },
        crate::resource::texture_objects_at,
    );
    match resolution {
        bindings::RawTextureResolution::Registered(address) => {
            Ok((DescriptorTableEntryV3::Texture(address), 0))
        }
        bindings::RawTextureResolution::NeedsRegistration(object) => {
            match crate::resource::register_raw_texture(&object) {
                Ok(true) => {}
                Ok(false) => return Err("the host refused the raw texture registration"),
                Err(reason) => return Err(reason),
            }
            if queue::texture_registered(object.host_handle) {
                return Ok((DescriptorTableEntryV3::Texture(object.host_handle), 0));
            }
            Err("a raw texture registration is not live after the host accepted it")
        }
        bindings::RawTextureResolution::NoObject { .. }
        | bindings::RawTextureResolution::Ambiguous { .. }
        | bindings::RawTextureResolution::ObjectRefused(_)
        | bindings::RawTextureResolution::NoMemory
        | bindings::RawTextureResolution::NotAnImage => {
            tracing::debug!(
                handle = format_args!("{handle:#x}"),
                reason = resolution.reason(),
                "raw texture descriptor refused"
            );
            Err(resolution.reason())
        }
    }
}
