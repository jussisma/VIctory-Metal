//! Target-independent record cores for the three dominant guest list
//! operations: `ExecuteIndirect`, `Set*RootDescriptorTable` and `Dispatch`.
//!
//! The Windows entry points in [`crate::list`] keep the guest-facing work
//! (read the title's signature, buffer and descriptor handles), take the list
//! lock once and call one of these cores. Keeping the per-operation body here,
//! on plain `std`, is what lets the aarch64 cost harness
//! (`tests/c66_list_fastpath.rs`) measure the live wrapper instead of the
//! producer alone.
//!
//! The cores preserve the exact command, refusal and ordering behaviour of the
//! pre-Cycle-66 entry bodies. The fast path removes per-operation overhead that
//! is not part of the stream:
//!
//! * [`crate::native_metal::bindings::with_cached_resolver`] instead of an
//!   `RwLock` read and an `Arc` clone per operation;
//! * [`crate::native_metal::queue::register_guest_windows_into`] with a
//!   per-thread resolved-window cache instead of a `Vec`, one resolver call
//!   per range and a sort;
//! * [`crate::native_metal::queue::register_allocation_cached`] instead of the
//!   live client's registration check per buffer;
//! * a translated-table publish only when the list reports the stage dirty,
//!   instead of a producer lock plus a `BTreeMap`/`Vec` build per operation;
//! * inline texture-handle scratch instead of a `Vec` per descriptor bind.
//!
//! `reference` selects the pre-Cycle-66 behaviour (per-call resolver use is
//! the caller's; uncached registration, `Vec` windows, always-build requests)
//! and exists only for the cost harness's differential measurement.

use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use victory_metal::wire_v3::DescriptorHeapsV3;

use crate::native_metal::bindings::{GuestRangeResolver, TypedDescriptorTableRun};
use crate::native_metal::producer::{MetalList, ProducerError, RootSignatureStage};
use crate::native_metal::queue::{self, GuestWindow};
use crate::native_metal::table_cache::{self, TablePins};

/// The list a record core runs for, as the primitive values a harness can also
/// supply.
///
/// `handle` is the list's native pointer as an address (0 for a harness with no
/// list object); `uploads` is the per-submission texture-upload counter the
/// guest list owns.
#[derive(Clone, Copy)]
pub struct RecordSite<'a> {
    pub handle: usize,
    pub uploads: Option<&'a AtomicU32>,
}

impl RecordSite<'_> {
    /// A site with no list object: the translated-table publish then has no
    /// list to mark and is skipped (the harness measures the gate, not a
    /// descriptor resolution).
    pub const HEADLESS: Self = Self {
        handle: 0,
        uploads: None,
    };

    #[cfg(windows)]
    fn this(self) -> crate::object::This {
        self.handle as crate::object::This
    }
}

/// One prepared `ExecuteIndirect` call: everything the guest entry point reads
/// from the title's signature and buffers, resolved before the list lock.
#[derive(Clone, Copy, Debug)]
pub struct IndirectPlan {
    /// The signature's single argument type when it has exactly one; `None`
    /// when the guest signature is not one this backend lowers.
    pub layout: Option<IndirectLayout>,
    /// The argument buffer's `(address, size)`, `None` when it is not a buffer.
    pub arguments: Option<(u64, u64)>,
    /// The command's argument offset.
    pub offset: u64,
    /// The D3D12 maximum count.
    pub max: u32,
    /// Whether the title named a count buffer at all.
    pub count_present: bool,
    /// The optional count buffer's `(address, size, offset)`; `None` with
    /// `count_present` means the count argument is not a buffer.
    pub count: Option<(u64, u64, u64)>,
}

/// The signature fields one indirect call needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectLayout {
    /// The argument type (draw 0, indexed draw 1, dispatch 2, mesh 9, the
    /// console's single-pass dispatch 105, and the GPU-driven dispatch whose
    /// type value is 10 when its record is the 12-byte dispatch record).
    pub kind: u32,
    /// The argument record stride in bytes.
    pub stride: u32,
    /// Whether the signature names more than one argument record (which Wire
    /// v3's indirect commands cannot express).
    pub multi_argument: bool,
}

/// Bytes of a thread-group dispatch record: `X`, `Y`, `Z` as three `u32`.
///
/// This is the record type 2 and 105 execute, and the one
/// `MTLDispatchThreadgroupsIndirectArguments` reads.
pub const DISPATCH_RECORD_STRIDE: u32 = 12;

impl IndirectLayout {
    /// The wire stage this argument kind consumes.
    pub const fn domain(self) -> RootSignatureStage {
        if matches!(self.kind, 2 | 105)
            || (self.kind == 10 && self.stride == DISPATCH_RECORD_STRIDE)
        {
            RootSignatureStage::Compute
        } else {
            RootSignatureStage::Graphics
        }
    }
}

/// The stage a descriptor-table bind records into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorStage {
    Graphics,
    Compute,
}

/// Maps a lazy first-bind registration refusal to the producer error a copy or
/// indirect call records (the same mapping the entry used).
fn registration_refusal(
    operation: &'static str,
    error: queue::BufferRegistrationError,
) -> ProducerError {
    use queue::BufferRegistrationError;

    tracing::warn!(%error, "{operation}");
    match error {
        BufferRegistrationError::NoResolver | BufferRegistrationError::Unresolved { .. } => {
            ProducerError::unresolved(operation)
        }
        _ => {
            crate::native_metal::telemetry::note_registration_failure();
            ProducerError::unregistered(operation)
        }
    }
}

/// Publishes a stage's translated table entries when the list says they may
/// have changed.
///
/// The gate is one relaxed atomic load. On Windows the list owns that flag (a
/// guest list can set it without the producer lock). On a test target there is
/// no guest list, so the producer's epoch is the gate: either way a publish
/// that is not needed takes no producer lock and builds no `BTreeMap`.
fn maybe_publish(
    list: &mut MetalList,
    resolver: Option<&dyn GuestRangeResolver>,
    site: RecordSite<'_>,
    domain: RootSignatureStage,
    reference: bool,
) {
    #[cfg(windows)]
    {
        let dirty = reference
            || (site.handle != 0 && crate::list::translated_dirty(site.this(), domain));
        if !dirty {
            return;
        }
        let Some(resolver) = resolver else {
            return;
        };
        crate::list::publish_translated_tables_locked(
            list,
            site.this(),
            resolver,
            site.uploads,
            domain,
        );
    }
    #[cfg(not(windows))]
    {
        let _ = (site, resolver);
        let pending = reference || list.producer().translated_tables_pending(domain);
        if !pending {
            return;
        }
        // A macOS harness has no guest descriptor heaps, so requests are
        // always empty here: this measures the gate and the request build the
        // fast path removes, not a descriptor resolution.
        let _ = list.producer_mut().translated_table_requests(domain);
        list.producer_mut().note_translated_tables_published(domain);
    }
}

/// Records one `ExecuteIndirect`, or returns the named refusal the entry
/// returned.
pub fn record_execute_indirect(
    list: &mut MetalList,
    resolver: &dyn GuestRangeResolver,
    plan: &IndirectPlan,
    site: RecordSite<'_>,
    reference: bool,
) -> Result<(), ProducerError> {
    use crate::list::census;

    if let Some(layout) = plan.layout {
        maybe_publish(list, Some(resolver), site, layout.domain(), reference);
    }
    let producer = list.producer_mut();
    if plan.max == 0 {
        // D3D12 executes nothing; no wire command is needed.
        return Ok(());
    }
    let Some(layout) = plan.layout else {
        census::signature_miss(census::SIG_MISS_NO_LAYOUT);
        return producer.refuse("ExecuteIndirect: signature is not one of ours", None);
    };
    // A signature that also changes root arguments or geometry is not
    // expressible: the wire command carries only the argument range.
    if layout.multi_argument {
        census::signature_miss(census::SIG_MISS_MULTI_ARGUMENT);
        return producer.refuse(
            "ExecuteIndirect: a multi-argument signature",
            Some(victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW),
        );
    }
    let Some((address, size)) = plan.arguments else {
        return producer.refuse(
            "ExecuteIndirect: arguments are not a buffer",
            Some(victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW),
        );
    };
    let Some(argument_region) =
        queue::indirect_argument_region(address, size, plan.offset, plan.max, layout.stride)
    else {
        return producer.refuse(
            "ExecuteIndirect: argument range outside its buffer",
            Some(victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW),
        );
    };
    let count_region = match plan.count {
        None if plan.count_present => {
            return producer.refuse(
                "ExecuteIndirect: count is not a buffer",
                Some(victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW),
            );
        }
        None => None,
        Some((counter, count_size, count_offset)) => {
            let Some(region) = queue::indirect_count_region(counter, count_size, count_offset)
            else {
                return producer.refuse(
                    "ExecuteIndirect: count outside its buffer",
                    Some(victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW),
                );
            };
            Some(region)
        }
    };
    // The argument subrange (and the optional 4-byte count subrange) are guest
    // buffers: resolve and register both, ascending by allocation id, before
    // the indirect command names them. The fixed arrays keep the common path
    // allocation-free; the reference path keeps the pre-Cycle-66 `Vec` and
    // uncached resolution.
    let windows: [GuestWindow; 2] = if reference {
        let mut subranges = vec![argument_region];
        if let Some(count_region) = count_region {
            subranges.push(count_region);
        }
        let resolved = queue::register_guest_windows(&subranges)
            .map_err(|error| {
                registration_refusal(
                    "ExecuteIndirect: a buffer is not registered with the host",
                    error,
                )
            })?;
        [resolved[0], resolved.get(1).copied().unwrap_or(GuestWindow::EMPTY)]
    } else {
        let mut subranges = [argument_region; 2];
        let count = match count_region {
            Some(region) => {
                subranges[1] = region;
                2
            }
            None => 1,
        };
        let mut windows = [GuestWindow::EMPTY; 2];
        queue::register_guest_windows_into(resolver, &subranges[..count], &mut windows[..count])
            .map_err(|error| {
                registration_refusal(
                    "ExecuteIndirect: a buffer is not registered with the host",
                    error,
                )
            })?;
        windows
    };
    let count = match count_region {
        None => None,
        Some(_) => {
            let counter = crate::native_metal::producer::ResourceId::from_range(&windows[1].range)?;
            Some(victory_metal::wire_v3::IndirectCountBuffer {
                allocation_id: counter.allocation_id,
                generation: counter.generation,
                offset: windows[1].offset,
            })
        }
    };
    let allocation = crate::native_metal::producer::ResourceId::from_range(&windows[0].range)?;
    let arguments = victory_metal::wire_v3::IndirectArguments {
        allocation_id: allocation.allocation_id,
        generation: allocation.generation,
        offset: windows[0].offset,
        max_count: plan.max,
        count,
    };
    // D3D12 indirect argument types: draw 0, indexed draw 1, dispatch 2,
    // mesh dispatch 9; 105 is the console's single-pass dispatch.
    match layout.kind {
        0 => producer.execute_indirect_draw(arguments),
        1 => producer.execute_indirect_draw_indexed(arguments),
        2 | 105 => producer.execute_indirect_dispatch(arguments),
        // Argument type 10 is a GPU-driven dispatch this backend admits *only*
        // when the signature's record is the 12-byte `{X, Y, Z}` thread-group
        // record types 2 and 105 execute. The type value alone proves nothing
        // about the record: D3D12's ray dispatch carries a 100-byte
        // `D3D12_DISPATCH_RAYS_DESC` (four shader-table ranges plus
        // width/height/depth), and running that record through the 12-byte path
        // would read its first three dwords as group counts: a silently wrong
        // dispatch. The guard is therefore `(kind, stride)`, never kind alone,
        // and any other stride keeps refusing by its own word below.
        10 if layout.stride == DISPATCH_RECORD_STRIDE => {
            producer.execute_indirect_dispatch(arguments)?;
            crate::native_metal::producer::indirect_argument_census::note(
                crate::native_metal::producer::indirect_argument_census::TYPE10_DISPATCH,
            );
            Ok(())
        }
        10 => {
            census::signature_miss_shape(layout.kind, layout.stride, plan.max);
            Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect: argument type 10 is not a 12-byte dispatch record",
                victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW,
            ))
        }
        9 => {
            let Some(pipeline) = producer.mesh_pipeline() else {
                return Err(ProducerError::MissingPipeline { stage: "mesh" });
            };
            producer.execute_indirect_dispatch_mesh(pipeline, arguments)
        }
        kind => {
            census::signature_miss_shape(kind, layout.stride, plan.max);
            Err(ProducerError::unsupported_opcode(
                "ExecuteIndirect: argument type has no native command",
                victory_metal::wire_v3::OP_EXECUTE_INDIRECT_DRAW,
            ))
        }
    }
}

/// Records one `Dispatch`, or returns its named refusal.
pub fn record_dispatch(
    list: &mut MetalList,
    resolver: Option<&dyn GuestRangeResolver>,
    x: u32,
    y: u32,
    z: u32,
    site: RecordSite<'_>,
    reference: bool,
) -> Result<(), ProducerError> {
    maybe_publish(list, resolver, site, RootSignatureStage::Compute, reference);
    list.producer_mut().dispatch(x, y, z)
}

/// Records one descriptor-table bind, returning the pins the list must keep
/// until the queue retires it.
///
/// The caller has already enumerated `run` (that needs the guest heap) and has
/// the resolver in hand. A refusal is returned as the error `with_metal` notes
/// on the list; the pins are released before it.
/// What a recorded descriptor bind leaves for the list.
pub enum DescriptorPins {
    /// The bind reused the table the list already recorded (and already holds
    /// the pins for); nothing new to retain.
    Reused,
    /// A fresh resolution; the list must keep these pins until the queue
    /// retires the recording.
    Held(TablePins<'static>),
}

/// Records one descriptor table on the producer.
#[allow(clippy::too_many_arguments)]
fn record_table(
    list: &mut MetalList,
    stage: DescriptorStage,
    slot: u16,
    handle: u64,
    first_entry: usize,
    table: victory_metal::wire_v3::DescriptorTableV3,
    space: u16,
    site: RecordSite<'_>,
) -> Result<u16, ProducerError> {
    #[cfg(windows)]
    {
        let texture_handles = crate::list::table_texture_handles_small(&table);
        if let Some(uploads) = site.uploads {
            crate::list::flush_dirty_texture_uploads(
                list.producer_mut(),
                texture_handles.as_slice(),
                uploads,
            );
        }
        let mask = match stage {
            DescriptorStage::Graphics => {
                list.producer_mut()
                    .set_graphics_descriptor_table_at(table, space)?;
                list.producer_mut()
                    .record_user_data_table(RootSignatureStage::Graphics, slot, handle, first_entry)
            }
            DescriptorStage::Compute => {
                list.producer_mut()
                    .set_compute_descriptor_table_at(table, space)?;
                list.producer_mut()
                    .record_user_data_table(RootSignatureStage::Compute, slot, handle, first_entry)
            }
        };
        crate::list::note_translated_dirty(
            site.this(),
            match stage {
                DescriptorStage::Graphics => RootSignatureStage::Graphics,
                DescriptorStage::Compute => RootSignatureStage::Compute,
            },
        );
        Ok(mask)
    }
    #[cfg(not(windows))]
    {
        let _ = (site, first_entry, handle);
        match stage {
            DescriptorStage::Graphics => {
                list.producer_mut()
                    .set_graphics_descriptor_table_at(table, space)?;
            }
            DescriptorStage::Compute => {
                list.producer_mut()
                    .set_compute_descriptor_table_at(table, space)?;
            }
        }
        Ok(0)
    }
}

/// Records one descriptor-table bind, returning what the list must retain.
///
/// The caller has already enumerated `run` (that needs the guest heap) and has
/// the resolver in hand. A refusal is returned as the error `with_metal` notes
/// on the list; the pins are released before it.
///
/// A repeat of the table this list recorded last (same handle, slot, kind and
/// enumerated entries, same resolver generation) reuses the resolved wire table
/// and needs no new resolve, cache lookup or registration: the list already
/// holds the first bind's pins until the queue retires the recording, so the
/// guest backing the repeated command names stays pinned. The command is still
/// re-recorded, so the stream is byte-for-byte the base stream.
#[allow(clippy::too_many_arguments)]
pub fn record_bind_descriptor_table(
    list: &mut MetalList,
    resolver: &Arc<dyn GuestRangeResolver>,
    slot: u16,
    handle: u64,
    run: &TypedDescriptorTableRun,
    heaps: Option<DescriptorHeapsV3>,
    site: RecordSite<'_>,
    stage: DescriptorStage,
    reference: bool,
) -> Result<DescriptorPins, ProducerError> {
    use crate::native_metal::bindings;

    let stage_index = match stage {
        DescriptorStage::Graphics => 0,
        DescriptorStage::Compute => 1,
    };
    let domain = match stage {
        DescriptorStage::Graphics => RootSignatureStage::Graphics,
        DescriptorStage::Compute => RootSignatureStage::Compute,
    };
    let mask = list.producer_mut().table_stage_mask(domain, slot);
    if !reference
        && let Some(last) = list.last_table_bind(stage_index, slot, mask)
        && last.matches(handle, slot, run.kind, &run.entries)
    {
        let table = last.table.clone();
        bindings::guard_uav_table(&run.entries, &table)
            .map_err(|_| ProducerError::unsupported("a UAV overlaps a placed-heap page trailer"))?;
        let space = if table.kind == victory_metal::wire_v3::DescriptorKind::Sampler {
            victory_shader::emit::SAMPLER_SPACE as u16
        } else {
            victory_shader::emit::ROOT_CBV_SPACE as u16
        };
        record_table(
            list,
            stage,
            slot,
            handle,
            run.outcome.null_leading(),
            table,
            space,
            site,
        )?;
        return Ok(DescriptorPins::Reused);
    }

    let binding = match table_cache::bind_table(
        resolver,
        handle,
        slot,
        slot,
        run.kind,
        &run.entries,
        heaps,
    ) {
        Ok(binding) => binding,
        Err(error) => {
            tracing::warn!(
                %error,
                "{}",
                if stage == DescriptorStage::Graphics {
                    "a descriptor table could not be resolved"
                } else {
                    "a compute descriptor table could not be resolved"
                }
            );
            return Err(match stage {
                DescriptorStage::Graphics => {
                    ProducerError::unsupported("a descriptor table could not be resolved")
                }
                DescriptorStage::Compute => {
                    ProducerError::unresolved("a compute descriptor table could not be resolved")
                }
            });
        }
    };
    let table = binding.table();
    if bindings::guard_uav_table(&run.entries, table).is_err() {
        binding.release();
        return Err(ProducerError::unsupported("a UAV overlaps a placed-heap page trailer"));
    }
    if let Err(error) = bindings::require_registered_handles(
        table,
        queue::texture_registered,
        queue::sampler_registered,
    ) {
        binding.release();
        tracing::warn!(
            %error,
            "{}",
            if stage == DescriptorStage::Graphics {
                "a descriptor table names a handle this session did not register"
            } else {
                "a compute descriptor table names a handle this session did not register"
            }
        );
        return Err(match stage {
            DescriptorStage::Graphics => ProducerError::unsupported(
                "a descriptor table names a handle this session did not register",
            ),
            DescriptorStage::Compute => ProducerError::unregistered(
                "a compute descriptor table names a handle this session did not register",
            ),
        });
    }
    for entry in &table.bindings {
        let Some(descriptor) = entry.as_buffer() else {
            continue;
        };
        let registered = if reference {
            queue::register_allocation_entry(descriptor.allocation_id)
        } else {
            queue::register_allocation_cached(descriptor.allocation_id)
        };
        if let Err(error) = registered {
            binding.release();
            tracing::warn!(%error, "a descriptor table's allocation is not registered with the host");
            crate::native_metal::telemetry::note_registration_failure();
            return Err(match stage {
                DescriptorStage::Graphics => ProducerError::unregistered(
                    "a descriptor table's allocation is not registered with the host",
                ),
                DescriptorStage::Compute => ProducerError::unregistered(
                    "a compute descriptor table's allocation is not registered with the host",
                ),
            });
        }
    }
    let space = if table.kind == victory_metal::wire_v3::DescriptorKind::Sampler {
        victory_shader::emit::SAMPLER_SPACE as u16
    } else {
        victory_shader::emit::ROOT_CBV_SPACE as u16
    };
    let (table, pins) = binding.into_parts();
    let mut memo = crate::native_metal::producer::LastTableBind {
        handle,
        slot,
        kind: run.kind,
        entries: run.entries.clone(),
        table: table.clone(),
        resolver_generation: crate::native_metal::bindings::resolver_generation(),
        mask,
        generation: 0,
    };
    match record_table(
        list,
        stage,
        slot,
        handle,
        run.outcome.null_leading(),
        table,
        space,
        site,
    ) {
        // On a target whose record_table does not report the producer's mask
        // (the non-Windows branch returns 0), keep the mask computed above so
        // the memo is stored under the key the next bind will look up. Storing
        // it under 0 made every repeat miss the fast path.
        Ok(recorded_mask) if recorded_mask != 0 => memo.mask = recorded_mask,
        Ok(_) => {}
        Err(error) => {
            pins.release();
            return Err(error);
        }
    }
    list.set_last_table_bind(stage_index, memo);
    Ok(DescriptorPins::Held(pins))
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::native_metal::bindings;
    use crate::native_metal::bindings::{GuestRange, ResolveError};
    use crate::native_metal::producer::{indirect_argument_census, MetalList};
    use victory_metal::wire_v3::{CommandV3, ExecuteIndirectDispatch};

    /// The synthetic guest buffer both the argument and the count record live
    /// in. The address is synthetic; no guest allocation exists.
    const GUEST_BUFFER: u64 = 0x6_7000_0000;
    /// The allocation the resolver names.
    const ALLOCATION: u64 = 0xC67;

    /// A resolver over one page of the synthetic guest buffer. Both the
    /// argument range and the count range lie inside that page.
    struct OnePage;

    impl GuestRangeResolver for OnePage {
        fn resolve(&self, guest_address: u64, len: u64) -> Result<GuestRange, ResolveError> {
            let end = guest_address.checked_add(len);
            let inside = guest_address >= GUEST_BUFFER
                && end.is_some_and(|end| end <= GUEST_BUFFER + crate::native_metal::bindings::PAGE);
            if len == 0 || !inside {
                return Err(ResolveError::Unmapped {
                    address: guest_address,
                    len,
                });
            }
            Ok(GuestRange {
                allocation_id: ALLOCATION,
                generation: victory_metal::guest_ipc::REGISTRATION_GENERATION,
                byte_offset: 0,
                size: crate::native_metal::bindings::PAGE,
            })
        }

        fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
            Ok(1)
        }

        fn retire(&self, _token: u64) -> Result<(), ResolveError> {
            Ok(())
        }
    }

    /// Installs the synthetic session the record core resolves against.
    fn install_session() -> Arc<OnePage> {
        let resolver = Arc::new(OnePage);
        bindings::set_resolver_arc(resolver.clone());
        // The live client answers "registered" for a range the host session
        // already knows; the harness mirrors that early return.
        queue::bench_install_registered([ALLOCATION]);
        resolver
    }

    fn clear_session() {
        queue::bench_clear_registered();
        bindings::clear_resolver();
    }

    /// A list whose compute pipeline and threadgroup size are set, so a
    /// refusal can only come from the indirect guard under test.
    fn compute_list() -> MetalList {
        let mut list = MetalList::new(0xC67).expect("list");
        let producer = list.producer_mut();
        producer
            .set_compute_pipeline(0x9C67)
            .expect("compute pipeline");
        producer
            .set_compute_threadgroup_size([64, 1, 1])
            .expect("threadgroup size");
        list
    }

    fn plan(kind: u32, stride: u32, max: u32, counted: bool) -> IndirectPlan {
        IndirectPlan {
            layout: Some(IndirectLayout {
                kind,
                stride,
                multi_argument: false,
            }),
            arguments: Some((GUEST_BUFFER, 4096)),
            offset: 0,
            max,
            count_present: counted,
            count: counted.then_some((GUEST_BUFFER + 16, 4096, 0)),
        }
    }

    fn indirect_dispatch(submission: &victory_metal::wire_v3::SubmissionV3) -> &ExecuteIndirectDispatch {
        submission
            .commands
            .iter()
            .find_map(|command| match command {
                CommandV3::ExecuteIndirectDispatch(dispatch) => Some(dispatch),
                _ => None,
            })
            .expect("the plan recorded an indirect dispatch")
    }

    /// `(kind = 10, stride = 12)` is a GPU-driven group-count dispatch: the
    /// plan encodes the same `ExecuteIndirectDispatch` types 2 and 105 do, with
    /// the argument range read from the guest buffer, and no direct dispatch is
    /// synthesised instead.
    #[test]
    fn a_type10_dispatch_record_encodes_an_indirect_dispatch() {
        let resolver = install_session();
        let mut list = compute_list();
        let before = indirect_argument_census::counts()
            [indirect_argument_census::TYPE10_DISPATCH];
        let mut plan = plan(10, DISPATCH_RECORD_STRIDE, 3, false);
        plan.offset = 4;
        record_execute_indirect(
            &mut list,
            &*resolver,
            &plan,
            RecordSite::HEADLESS,
            false,
        )
        .expect("a 12-byte type-10 record is a dispatch record");
        let submission = list.producer_mut().flush().expect("flush");
        let dispatch = indirect_dispatch(&submission);
        assert_eq!(dispatch.arguments.allocation_id, ALLOCATION);
        assert_eq!(dispatch.arguments.offset, 4, "the guest offset is carried");
        assert_eq!(dispatch.arguments.max_count, 3, "the guest max count is carried");
        assert_eq!(dispatch.arguments.count, None, "no count buffer was named");
        assert_eq!(
            dispatch.threads_per_group, [64, 1, 1],
            "the compute threadgroup size is the pipeline's"
        );
        assert!(
            !submission
                .commands
                .iter()
                .any(|command| matches!(command, CommandV3::Dispatch3d(_))),
            "the guest's command stays indirect, never a direct dispatch"
        );
        let after =
            indirect_argument_census::counts()[indirect_argument_census::TYPE10_DISPATCH];
        assert_eq!(after, before + 1, "one admitted type-10 dispatch is counted");
        clear_session();
    }

    /// The count-buffer form of the same record still encodes as one indirect
    /// dispatch carrying the count reference: the guest half of the max-count
    /// path the host then refuses (Metal's legacy selectors have no count
    /// operand), never a guessed count.
    #[test]
    fn a_type10_dispatch_record_carries_its_count_buffer() {
        let resolver = install_session();
        let mut list = compute_list();
        record_execute_indirect(
            &mut list,
            &*resolver,
            &plan(10, DISPATCH_RECORD_STRIDE, 2, true),
            RecordSite::HEADLESS,
            false,
        )
        .expect("a counted 12-byte type-10 record is a dispatch record");
        let submission = list.producer_mut().flush().expect("flush");
        let dispatch = indirect_dispatch(&submission);
        assert_eq!(dispatch.arguments.max_count, 2);
        let count = dispatch
            .arguments
            .count
            .expect("the count buffer is carried");
        assert_eq!(count.allocation_id, ALLOCATION);
        assert_eq!(count.offset, 16);
        clear_session();
    }

    /// The same type value with any other record stride is not a dispatch
    /// record, so it keeps refusing with its own named word (a 100-byte record
    /// is `D3D12_DISPATCH_RAYS_DESC`, which a 12-byte read would mis-run).
    #[test]
    fn a_type10_record_with_a_foreign_stride_refuses_by_name() {
        use crate::list::census;

        let resolver = install_session();
        let mut list = compute_list();
        let before = census::snapshot().signature_miss_count(10);
        let error = record_execute_indirect(
            &mut list,
            &*resolver,
            &plan(10, 100, 1, false),
            RecordSite::HEADLESS,
            false,
        )
        .expect_err("a 100-byte type-10 record is not a dispatch record");
        assert!(
            error
                .to_string()
                .contains("argument type 10 is not a 12-byte dispatch record"),
            "the refusal names the record, not the type alone: {error}"
        );
        assert!(
            list.producer().commands().is_empty(),
            "a refused record records no command"
        );
        let after = census::snapshot().signature_miss_count(10);
        assert_eq!(after, before + 1, "the foreign shape stays in the census");
        clear_session();
    }
}
