//! Cycle 77: a post-`Reset` indirect compute dispatch runs with the compute
//! PSO the guest last bound on that list, as an explicit, counted carry.
//!
//! `D3D12` leaves command-list state undefined after `Reset`. The live title
//! reuses one list for hundreds of generations and issues
//! `ExecuteIndirect(dispatch)` on generations where it never binds a compute
//! PSO, so the producer used to drop the work with
//! `ExecuteIndirect(dispatch): no compute pipeline was bound on this list
//! generation`. The compatibility decision is to carry **only** the compute
//! binding across a reset (never graphics or mesh state) until the guest binds
//! or clears compute again.
//!
//! These tests pin the carry, its counter, and its bounds:
//!
//! * [`a_reset_carries_the_last_compute_pso_into_an_indirect_dispatch`] is the
//!   live sequence. On the base revision it fails with the exact refusal above;
//!   after the change the encoded dispatch names the carried PSO and
//!   `compute_dispatch_carried` moves by one.
//! * [`a_fresh_list_and_a_null_set_pipeline_state_do_not_carry`] proves the
//!   carry is per list object and `SetPipelineState(NULL)` still clears it.
//! * [`a_carried_placeholder_stays_a_counted_placeholder`] proves a carried
//!   placeholder is never upgraded to encoded work.

#![cfg(target_os = "macos")]

use victory_gpu::native_metal::producer::{MetalList, ProducerError};
use victory_gpu::native_metal::telemetry::{
    compute_dispatch_carried_count, compute_dispatch_placeholder_count,
};
use victory_metal::wire_v3::{CommandV3, IndirectArguments};

/// The refusal the live boot reported and this cycle removes.
const NO_PIPELINE_ON_GENERATION: &str =
    "ExecuteIndirect(dispatch): no compute pipeline was bound on this list generation";

const PIPELINE: u64 = 0xC77_D1_0001;
const PLACEHOLDER: u64 = 0xC77_D1_0002;
const ARGUMENTS_ALLOCATION: u64 = 0xC77_D1_0003;

fn arguments() -> IndirectArguments {
    IndirectArguments {
        allocation_id: ARGUMENTS_ALLOCATION,
        generation: 1,
        offset: 0,
        max_count: 1,
        count: None,
    }
}

fn bind_registered_compute(list: &mut MetalList) {
    list.producer_mut()
        .set_compute_pipeline(PIPELINE)
        .expect("compute pipeline A");
    list.producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
}

/// The live sequence: bind compute A, `Reset` with a null initial PSO, then an
/// indirect compute dispatch. The dispatch is encoded with A. The threadgroup
/// size is deliberately not re-set after the reset, so the test also proves the
/// carried binding includes the size that belongs to A.
#[test]
fn a_reset_carries_the_last_compute_pso_into_an_indirect_dispatch() {
    let mut list = MetalList::new(0xC77_D1_1000).expect("list");
    bind_registered_compute(&mut list);
    let carried_before = compute_dispatch_carried_count();

    // `MetalList::reset` is what the guest's `Reset(allocator, null)` reaches.
    list.reset().expect("reset");
    list.producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect("the carried compute PSO encodes the indirect dispatch");

    let commands = list.producer().commands();
    let bind = commands
        .iter()
        .position(|command| matches!(command, CommandV3::SetComputePipeline(_)))
        .unwrap_or_else(|| panic!("the carried bind is re-emitted: {commands:?}"));
    let dispatch = commands
        .iter()
        .position(|command| matches!(command, CommandV3::ExecuteIndirectDispatch(_)))
        .expect("the indirect dispatch is encoded");
    assert!(bind < dispatch, "the carried bind precedes the dispatch");
    assert!(
        matches!(
            &commands[bind],
            CommandV3::SetComputePipeline(pipeline) if pipeline.pipeline_id == PIPELINE
        ),
        "the encoded bind names the carried PSO, not an invented one"
    );
    assert!(
        matches!(
            &commands[dispatch],
            CommandV3::ExecuteIndirectDispatch(dispatch) if dispatch.pipeline_id == PIPELINE
        ),
        "the encoded dispatch names the carried PSO"
    );
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before + 1,
        "the carried dispatch is counted exactly once"
    );
}

/// The carry is per list object and bounded by `SetPipelineState(NULL)`.
#[test]
fn a_fresh_list_and_a_null_set_pipeline_state_do_not_carry() {
    // A fresh list starts empty: no other list's carry reaches it.
    let mut carrier = MetalList::new(0xC77_D1_2001).expect("carrier list");
    bind_registered_compute(&mut carrier);
    carrier.reset().expect("carrier reset");

    let mut fresh = MetalList::new(0xC77_D1_2002).expect("fresh list");
    fresh
        .producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
    let carried_before = compute_dispatch_carried_count();
    let error = fresh
        .producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect_err("a fresh list inherits no compute binding");
    assert!(
        matches!(error, ProducerError::ComputePipelineUnavailable { .. }),
        "the fresh list is the named missing-pipeline class: {error:?}"
    );
    assert_eq!(error.operation(), Some(NO_PIPELINE_ON_GENERATION));
    assert!(
        fresh.producer().commands().is_empty(),
        "the refused dispatch encodes nothing"
    );
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before,
        "a fresh list is not a carried dispatch"
    );

    // `SetPipelineState(NULL)` clears the compute stage; a later reset has
    // nothing to carry.
    let mut cleared = MetalList::new(0xC77_D1_2003).expect("cleared list");
    bind_registered_compute(&mut cleared);
    cleared.producer_mut().clear_pipeline_state();
    cleared.reset().expect("reset after clear");
    cleared
        .producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
    let error = cleared
        .producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect_err("a null SetPipelineState leaves nothing to carry");
    assert_eq!(error.operation(), Some(NO_PIPELINE_ON_GENERATION));
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before,
        "a cleared stage is not carried"
    );
}

/// A carried placeholder stays a counted placeholder: no command, no refusal,
/// and no `compute_dispatch_carried` claim of encoded work.
#[test]
fn a_carried_placeholder_stays_a_counted_placeholder() {
    let mut list = MetalList::new(0xC77_D1_3000).expect("list");
    list.producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
    list.producer_mut().set_compute_placeholder(PLACEHOLDER);

    let placeholders_before = compute_dispatch_placeholder_count();
    let carried_before = compute_dispatch_carried_count();

    list.reset().expect("reset carries the placeholder");
    list.producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect("a carried placeholder dispatch is a counted no-op");

    assert!(
        list.producer().commands().is_empty(),
        "the carried placeholder encodes nothing"
    );
    assert_eq!(
        compute_dispatch_placeholder_count(),
        placeholders_before + 1,
        "the carried dispatch is still a counted placeholder"
    );
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before,
        "a placeholder is never counted as carried encoded work"
    );
}
