use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::wire_v3::{
    DescriptorHeapRefV3, DescriptorHeapSlotV3, DescriptorHeapUpdateV3, DescriptorTableEntryV3,
};

// Three submitted buffers and one buffer being prepared.
const MAX_REPLICAS: usize = 4;

#[derive(Default)]
pub(super) struct WholeHeapCache {
    heaps: HashMap<DescriptorHeapRefV3, Heap>,
    used: HashMap<DescriptorHeapRefV3, usize>,
    null: Option<ObjcObject>,
    texture_pins: HashMap<usize, usize>,
}

struct Heap {
    version: u64,
    slots: BTreeMap<u32, DescriptorHeapSlotV3>,
    replicas: Vec<Replica>,
}

struct Replica {
    buffer: ObjcObject,
    strides: Option<ObjcObject>,
    fence: u64,
    dirty: BTreeSet<u32>,
    // A replacement in the registry must not free a handle referenced by an
    // older version. These pins are replaced only after this replica retires.
    pins: HashMap<u32, Pin>,
}

struct Pin {
    object: ObjcObject,
    texture: bool,
}

pub(super) struct BoundHeap {
    pub(super) buffer: ObjcObject,
    pub(super) strides: Option<ObjcObject>,
}

impl Replica {
    fn binding(&self) -> Option<BoundHeap> {
        Some(BoundHeap {
            buffer: retain_object(self.buffer.as_raw())?,
            strides: self
                .strides
                .as_ref()
                .and_then(|strides| retain_object(strides.as_raw())),
        })
    }
}

/// Metal zero-initializes newly allocated shared storage, including indices
/// that do not appear in the sparse snapshot.
fn zero_buffer(device: objc::Id, bytes: usize) -> Result<ObjcObject, MetalError> {
    // SAFETY: a live Metal device and a checked nonzero size.
    let raw = unsafe { objc::msg_send_new_buffer(device, bytes, 0) };
    ObjcObject::from_retained(raw).ok_or_else(|| {
        MetalError::InternalError("whole descriptor heap allocation failed".to_string())
    })
}

fn contents(buffer: &ObjcObject) -> Result<*mut u8, MetalError> {
    // SAFETY: caller provides a live host-owned shared Metal buffer.
    let ptr = unsafe { objc::msg_send_ptr_0(buffer.as_raw(), objc::sel(c"contents")) }.cast::<u8>();
    if ptr.is_null() {
        return Err(MetalError::InvalidArg(
            "whole descriptor heap has no contents",
        ));
    }
    Ok(ptr)
}

impl WholeHeapCache {
    pub(super) fn begin(&mut self) {
        self.used.clear();
    }

    pub(super) fn commit(&mut self, fence: u64) {
        for (reference, index) in self.used.drain() {
            self.heaps.get_mut(&reference).expect("bound heap").replicas[index].fence = fence;
        }
    }

    /// Called after the GPU drain, before a no-copy buffer can be unmapped.
    /// Dirty slots are rebuilt against the registry before a replica is read.
    pub(super) fn invalidate_buffer(&mut self, buffer: objc::Id) {
        for replica in self.heaps.values_mut().flat_map(|heap| &mut heap.replicas) {
            replica.pins.retain(|slot, pin| {
                if pin.object.as_raw() == buffer {
                    replica.dirty.insert(*slot);
                    false
                } else {
                    true
                }
            });
        }
    }

    pub(super) fn pins_texture(&self, raw: objc::Id) -> bool {
        self.texture_pins.contains_key(&(raw as usize))
    }

    pub(super) fn apply(&mut self, update: &DescriptorHeapUpdateV3) -> Result<(), MetalError> {
        let reference = update
            .heap
            .ok_or(MetalError::InvalidArg("heap update has no identity"))?;
        let heap = self.heaps.entry(reference).or_insert_with(|| Heap {
            version: 0,
            slots: BTreeMap::new(),
            replicas: Vec::new(),
        });
        // IPC applies stream metadata before validating GPU work. A direct
        // caller uses the same path from submit; a second application is inert.
        if update.version <= heap.version {
            return Ok(());
        }
        if update.previous_version == 0 {
            for replica in &mut heap.replicas {
                replica.dirty.extend(heap.slots.keys().copied());
            }
            heap.slots.clear();
        } else if update.previous_version != heap.version {
            return Err(MetalError::InvalidArg("whole descriptor heap version gap"));
        }
        for slot in &update.slots {
            if slot.descriptor.is_some() {
                heap.slots.insert(slot.index, *slot);
            } else {
                heap.slots.remove(&slot.index);
            }
        }
        for replica in &mut heap.replicas {
            replica
                .dirty
                .extend(update.slots.iter().map(|slot| slot.index));
        }
        heap.version = update.version;
        Ok(())
    }

    pub(super) fn bind(
        state: &mut DeviceState,
        transport: &DirectMetalTransport,
        allocations: &HashMap<(u64, u32), VmBufferId>,
        reference: DescriptorHeapRefV3,
    ) -> Result<Option<BoundHeap>, MetalError> {
        use victory_shader::emit::{HEAP_SAMPLERS, HEAP_VIEWS, NULL_BUFFER_VIEW};

        let sampler = reference.stride == 16;
        if !state.whole_heaps.heaps.contains_key(&reference) {
            return Ok(None);
        }
        if !sampler && state.whole_heaps.null.is_none() {
            const NULL_BYTES: usize = 16 << 10;
            let null = zero_buffer(transport.device_raw(), NULL_BYTES)?;
            transport
                .ensure_residency(state)?
                .add_resource_raw(null.as_raw(), NULL_BYTES, MTL_RESOURCE_USAGE_READ)
                .map_err(|error| MetalError::InternalError(error.to_string()))?;
            state.whole_heaps.null = Some(null);
        }
        let cache = &mut state.whole_heaps;
        let heap = cache.heaps.get_mut(&reference).expect("recorded heap");
        let null = cache
            .null
            .as_ref()
            .filter(|_| !sampler)
            .map(ObjcObject::as_raw);
        if let Some(index) = cache.used.get(&reference) {
            return Ok(heap.replicas[*index].binding());
        }
        if let Some((index, replica)) = heap
            .replicas
            .iter()
            .enumerate()
            .find(|(_, r)| r.dirty.is_empty())
        {
            cache.used.insert(reference, index);
            return Ok(replica.binding());
        }
        let completed = transport.lock_async()?.watermark.completed();
        // Prefer reusing a retired replica, whose dirty set contains just the
        // indices missed while it was in flight. A fresh replica is populated
        // from the live sparse map and Metal zero-initializes the other slots.
        let index = match heap.replicas.iter().position(|r| r.fence <= completed) {
            Some(index) => index,
            None if heap.replicas.len() < MAX_REPLICAS => {
                let device = transport.device_raw();
                let count = if sampler { HEAP_SAMPLERS } else { HEAP_VIEWS };
                let buffer = zero_buffer(device, count as usize * TEXTURE_DESCRIPTOR_BYTES)?;
                let strides = if let Some(null) = null {
                    let ptr = contents(&buffer)?;
                    // Each translator-reserved fallback slot names a real
                    // buffer with zero logical length for bounded accesses.
                    for index in [NULL_BUFFER_VIEW - 1, NULL_BUFFER_VIEW, HEAP_VIEWS - 1] {
                        // SAFETY: fresh shared buffer; each entry is in bounds.
                        unsafe {
                            ptr.add(index as usize * TEXTURE_DESCRIPTOR_BYTES)
                                .cast::<u64>()
                                .write_unaligned(buffer_gpu_address(null).to_le());
                        }
                    }
                    Some(zero_buffer(device, count as usize * size_of::<u32>())?)
                } else {
                    None
                };
                let index = heap.replicas.len();
                heap.replicas.push(Replica {
                    buffer,
                    strides,
                    fence: 0,
                    dirty: heap.slots.keys().copied().collect(),
                    pins: HashMap::new(),
                });
                index
            }
            None => {
                return Err(MetalError::InvalidArg(
                    "whole descriptor heap replicas in flight",
                ));
            }
        };
        let replica = &heap.replicas[index];
        let descriptor_bytes = contents(&replica.buffer)?;
        let stride_bytes = replica.strides.as_ref().map(contents).transpose()?;
        let changes: Vec<_> = replica
            .dirty
            .iter()
            .map(|i| (*i, heap.slots.get(i).copied()))
            .collect();
        let kind = if reference.stride == 16 {
            crate::macos::bindings::HEAP_KIND_SAMPLER
        } else {
            crate::macos::bindings::HEAP_KIND_RESOURCE
        };
        let mut pins = Vec::with_capacity(changes.len());
        let mut unresolved = BTreeSet::new();
        for (slot, change) in changes {
            let (bytes, resource, stride) = match change
                .and_then(|slot| slot.descriptor.map(|entry| (entry, slot.view_stride)))
            {
                Some((entry, stride)) => match encode_slot(state, allocations, &entry) {
                    Ok((bytes, pin)) => (bytes, pin, stride),
                    Err(PrepareAbort::UnknownHandle) => {
                        // Retry intermittently registered resources on later
                        // submissions, and keep the original slot index.
                        unresolved.insert(slot);
                        ([0; TEXTURE_DESCRIPTOR_BYTES], None, 0)
                    }
                    Err(PrepareAbort::Error(error)) => return Err(error),
                },
                None => ([0; TEXTURE_DESCRIPTOR_BYTES], None, 0),
            };
            pins.push((slot, bytes, resource, stride));
        }
        if !sampler {
            let residency = transport.ensure_residency(state)?;
            for (_, _, pin, _) in &pins {
                let Some(pin) = pin else { continue };
                if pin.texture {
                    residency.add_owned_texture(&pin.object)
                } else {
                    let raw = pin.object.as_raw();
                    // SAFETY: this pin owns a registered MTLBuffer.
                    let len = unsafe { objc::msg_send_usize_0(raw, objc::sel(c"length")) };
                    residency.add_buffer_raw(raw, len)
                }
                .map_err(|error| MetalError::InternalError(error.to_string()))?;
            }
        }
        let cache = &mut state.whole_heaps;
        let heap = cache.heaps.get_mut(&reference).expect("materialized heap");
        let replica = &mut heap.replicas[index];
        for (slot, bytes, pin, stride) in pins {
            // SAFETY: the validated index is in range and this replica was
            // confirmed idle above. All conversions have finished successfully.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    descriptor_bytes.add(slot as usize * TEXTURE_DESCRIPTOR_BYTES),
                    bytes.len(),
                );
                if let Some(stride_bytes) = stride_bytes {
                    stride_bytes
                        .cast::<u32>()
                        .add(slot as usize)
                        .write_unaligned(stride.to_le());
                }
            }
            if let Some(old) = replica.pins.remove(&slot).filter(|pin| pin.texture) {
                let raw = old.object.as_raw() as usize;
                let count = cache.texture_pins.get_mut(&raw).expect("pinned texture");
                *count -= 1;
                if *count == 0 {
                    cache.texture_pins.remove(&raw);
                }
            }
            if let Some(pin) = pin {
                if pin.texture {
                    *cache.texture_pins.entry(pin.object.as_raw() as usize).or_default() += 1;
                }
                replica.pins.insert(slot, pin);
            }
        }
        if !unresolved.is_empty() {
            crate::macos::bindings::note_heap_unresolved_count(
                kind,
                if reference.stride == 16 {
                    "sampler_shape"
                } else {
                    "guest_buffer"
                },
                unresolved.len() as u64,
            );
        }
        replica.dirty = unresolved;
        crate::macos::bindings::note_heap_bound_descriptors(replica.pins.len() as u64);
        cache.used.insert(reference, index);
        Ok(replica.binding())
    }
}

fn encode_slot(
    state: &DeviceState,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    entry: &DescriptorTableEntryV3,
) -> Result<([u8; TEXTURE_DESCRIPTOR_BYTES], Option<Pin>), PrepareAbort> {
    let shape = match entry {
        DescriptorTableEntryV3::Buffer(_) => DescriptorTableKind::Unspecified,
        DescriptorTableEntryV3::Texture(_) => DescriptorTableKind::Texture,
        DescriptorTableEntryV3::Sampler(_) => DescriptorTableKind::Sampler,
    };
    let mut builder = DescriptorTableBuilder::new(shape);
    let mut resources = Vec::new();
    encode_table_entry(
        state,
        allocations,
        entry,
        shape,
        MTL_RESOURCE_USAGE_READ,
        &mut builder,
        &mut resources,
        &mut Vec::new(),
    )?;
    let pin = match entry {
        DescriptorTableEntryV3::Sampler(id) => state
            .samplers
            .get(id)
            .and_then(|sampler| retain_object(sampler.as_raw())),
        _ => resources.first().and_then(|&(raw, _)| retain_object(raw)),
    };
    Ok((
        builder.bytes().try_into().expect("one converter entry"),
        pin.map(|object| Pin {
            object,
            texture: matches!(entry, DescriptorTableEntryV3::Texture(_)),
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::BufferBinding;
    use std::time::Instant;

    #[test]
    #[ignore = "hardware: needs the GPU lock"]
    fn full_size_heap_cold_clean_dirty_and_retirement() {
        const COUNT: u32 = 1_245_184;
        const INDEX: u32 = COUNT - 1;
        const ITERATIONS: usize = 32;

        let transport = DirectMetalTransport::new().expect("Metal device");
        let (source, source_id) = {
            let mut state = transport.lock_state().unwrap();
            let source = zero_buffer(transport.device_raw(), 4096).unwrap();
            let source_id = state.alloc_id();
            state.buffers.insert(
                source_id,
                RegisteredBuffer {
                    buffer: retain_object(source.as_raw()).unwrap(),
                    len: 4096,
                },
            );
            (source, VmBufferId(source_id))
        };
        let allocations = HashMap::from([((1, 1), source_id)]);
        let address = buffer_gpu_address(source.as_raw());
        let entry_offset = INDEX as usize * TEXTURE_DESCRIPTOR_BYTES;
        let mut state = transport.lock_state().unwrap();
        let mut cold = Vec::new();
        let mut dirty = Vec::new();
        let mut clean = Vec::new();
        for id in 1..=ITERATIONS as u64 {
            let reference = DescriptorHeapRefV3 {
                allocation_id: id,
                generation: 1,
                offset: 0,
                gpu_base: 0x400000,
                stride: 32,
                count: COUNT,
                active: true,
            };
            let update = |previous_version, version, offset: Option<u64>| DescriptorHeapUpdateV3 {
                heap: Some(reference),
                previous_version,
                version,
                slots: vec![DescriptorHeapSlotV3 {
                    index: INDEX,
                    view_stride: 4,
                    descriptor: offset.map(|offset| {
                        DescriptorTableEntryV3::Buffer(BufferBinding {
                            allocation_id: 1,
                            generation: 1,
                            offset,
                            length: 4,
                        })
                    }),
                }],
            };
            let bind = |state: &mut DeviceState| {
                let bound = WholeHeapCache::bind(state, &transport, &allocations, reference)
                    .unwrap()
                    .unwrap();
                bound.buffer
            };
            let assert_residency = |state: &DeviceState| {
                let residency = state.residency.as_ref().unwrap();
                assert!(residency.is_native());
                assert!(residency.contains_raw(source.as_raw()));
                let null = state.whole_heaps.null.as_ref().unwrap();
                assert!(residency.contains_raw(null.as_raw()));
                assert_eq!(residency.allocation_count(), 2);
            };
            let word = |buffer: &ObjcObject| {
                // SAFETY: this is the live, in-range GPU address field in the synthetic buffer.
                u64::from_le(unsafe {
                    contents(buffer)
                        .unwrap()
                        .add(entry_offset)
                        .cast::<u64>()
                        .read_unaligned()
                })
            };
            state.whole_heaps.begin();
            let start = Instant::now();
            state.whole_heaps.apply(&update(0, 1, Some(0))).unwrap();
            let first = bind(&mut state);
            cold.push(start.elapsed());
            assert_residency(&state);
            assert_eq!(word(&first), address);
            state.whole_heaps.commit(1);

            state.whole_heaps.begin();
            let start = Instant::now();
            let unchanged = bind(&mut state);
            clean.push(start.elapsed());
            assert_residency(&state);
            assert_eq!(first.as_raw(), unchanged.as_raw());
            state.whole_heaps.commit(2);

            state.whole_heaps.begin();
            state.whole_heaps.apply(&update(1, 2, Some(4))).unwrap();
            let second = bind(&mut state);
            assert_ne!(first.as_raw(), second.as_raw());
            assert_eq!(word(&first), address);
            assert_eq!(word(&second), address + 4);
            // This replica has no live GPU work in this CPU-side test.
            state.whole_heaps.commit(0);

            state.whole_heaps.begin();
            let start = Instant::now();
            state.whole_heaps.apply(&update(2, 3, None)).unwrap();
            let cleared = bind(&mut state);
            dirty.push(start.elapsed());
            assert_residency(&state);
            assert_eq!(second.as_raw(), cleared.as_raw());
            assert_eq!(word(&cleared), 0);
            state.whole_heaps.commit(0);
            state.whole_heaps.heaps.remove(&reference);
        }
        let p95 = |samples: &mut [std::time::Duration]| {
            samples.sort_unstable();
            samples[(samples.len() * 95).div_ceil(100) - 1]
        };
        let (cold, clean, dirty) = (p95(&mut cold), p95(&mut clean), p95(&mut dirty));
        eprintln!(
            "whole heap benchmark count={COUNT} iterations={ITERATIONS} cold_p95={cold:?} clean_p95={clean:?} dirty_p95={dirty:?}"
        );
        assert!(cold.as_micros() < 1000, "cold p95 {cold:?}");
        assert!(clean.as_micros() < 1000, "clean p95 {clean:?}");
        assert!(dirty.as_micros() < 1000, "dirty p95 {dirty:?}");
    }
}
