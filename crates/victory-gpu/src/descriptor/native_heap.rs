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

pub(crate) fn updates(submissions: &[SubmissionV3]) -> Vec<CommandV3> {
    let mut seen = HashSet::new();
    let mut updates = Vec::new();
    for command in submissions
        .iter()
        .flat_map(|submission| &submission.commands)
    {
        let CommandV3::SetDescriptorHeaps(heaps) = command else {
            continue;
        };
        for reference in [heaps.cbv_srv_uav, heaps.sampler].into_iter().flatten() {
            if reference.active && seen.insert(reference) {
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

    // Releasing the heap registry before resolving descriptors avoids nesting
    // it with resource creation, registration, and the queue's session lock.
    drop(snapshot);
    drop(heaps);
    let resolver = bindings::resolver();
    let mut unresolved = 0usize;
    let mut resolved_records = HashMap::new();
    let entries: Vec<_> = changed
        .into_iter()
        .map(|(index, words)| {
            let tagged = words[0] == VIEW_TAG;
            let empty = slot_is_null(sampler, words);
            let entry = if empty {
                None
            } else if let Some(entry) = resolved_records.get(&words) {
                *entry
            } else {
                // A heap can contain thousands of copies of one hardware
                // descriptor. Resolve its backing once for this snapshot.
                let entry = resolve_slot(sampler, words, resolver.as_deref());
                if resolved_records.len() < 4096 {
                    resolved_records.insert(words, entry);
                }
                entry
            };
            unresolved += usize::from(entry.is_none() && !empty);
            (index, entry, tagged)
        })
        .collect();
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

fn resolve_slot(
    sampler: bool,
    words: [u32; 8],
    resolver: Option<&dyn bindings::GuestRangeResolver>,
) -> Option<(DescriptorTableEntryV3, u32)> {
    let mut stride = 0;
    let tagged = words[0] == VIEW_TAG;
    let slot = if tagged {
        let view = view_at(words[1], words[2])?;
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
            let handle = crate::list::sampler_entry(&words).ok()?;
            return Some((DescriptorTableEntryV3::Sampler(handle), 0));
        }
        crate::list::descriptor_view_slot(Some(view))
    } else if sampler {
        let raw = [words[0], words[1], words[2], words[3]];
        let desc = bindings::rdna2_sampler_state(&raw).ok()?;
        let handle = queue::register_sampler_state(&desc).ok()?;
        return Some((DescriptorTableEntryV3::Sampler(handle), 0));
    } else {
        // A raw buffer view stores the hardware stride alongside BASE_ADDR.
        stride = ((words[1] >> 16) & 0x3fff).max(1);
        bindings::rdna2_view_descriptor_slot(&words)
    };
    match slot {
        DescriptorSlot::Live(_, binding) if !sampler => {
            let resolver = resolver?;
            let length = binding.len.min(u64::from(u32::MAX));
            let window = queue::resolve_guest_window_cached(resolver, binding.address, length)
                .ok()
                .or_else(|| {
                    if tagged {
                        return None;
                    }
                    // Hardware views may claim an unbounded interval. Use
                    // the same real-backed prefix policy as table bindings.
                    let (range, length) = resolver.resolve_clamped(binding.address, length).ok()?;
                    let offset = queue::window_offset(&range, binding.address)?;
                    Some(queue::GuestWindow {
                        range,
                        offset,
                        length,
                    })
                })?;
            queue::register_allocation_cached(window.range.allocation_id).ok()?;
            Some((
                DescriptorTableEntryV3::Buffer(BufferBinding {
                    allocation_id: window.range.allocation_id,
                    generation: window.range.generation,
                    offset: window.offset,
                    length: window.length,
                }),
                stride.max(1),
            ))
        }
        DescriptorSlot::Texture(_, handle) if !sampler && queue::texture_registered(handle) => {
            Some((DescriptorTableEntryV3::Texture(handle), 0))
        }
        DescriptorSlot::Sampler(handle) if sampler => {
            Some((DescriptorTableEntryV3::Sampler(handle), 0))
        }
        _ => None,
    }
}
