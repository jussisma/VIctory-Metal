//! Cycle 77: compute-pipeline continuity across the encoder and generation
//! boundaries that can make `ExecuteIndirect(dispatch)` report
//! `no compute pipeline was bound on this list generation`.
//!
//! `MetalProducer` keeps the selected compute PSO in `ComputeState`. Two
//! boundaries can end a compute encoder:
//!
//! * a render pass and a capacity split (a streamed continuation): every
//!   compute segment is its own encoder, so the next indirect dispatch must
//!   re-state `SetComputePipeline` ahead of `ExecuteIndirectDispatch`; the
//!   producer must not lose the PSO itself;
//! * a new list generation (`MetalList::reset`): D3D12 leaves command-list
//!   state undefined after `Reset`, so the producer carries only the compute
//!   binding into the new generation. An indirect dispatch with no bind runs
//!   with that carried PSO and is counted as `compute_dispatch_carried`; a
//!   *fresh* list (never bound) still has no PSO and is the named drop
//!   `ExecuteIndirect(dispatch): no compute pipeline was bound on this list
//!   generation`.
//!
//! The tests pin both sides so a future change that loses the bind across a
//! split or loses/upgrades the carried compute binding across a reset fails
//! here.

#![cfg(target_os = "macos")]

use victory_gpu::native_metal::producer::{
    DepthTarget, MetalList, MetalProducer, ProducerError, RenderTarget, ResourceId,
};
use victory_gpu::native_metal::telemetry::{
    compute_dispatch_carried_count, compute_dispatch_empty_count,
    compute_dispatch_placeholder_count,
};
use victory_metal::wire_v3::{
    CommandV3, IndirectArguments, LoadOp, StoreOp, MAX_COMMANDS_V3,
};

/// The refusal this cycle targets, byte-for-byte.
const NO_PIPELINE_ON_GENERATION: &str =
    "ExecuteIndirect(dispatch): no compute pipeline was bound on this list generation";

const PIPELINE: u64 = 0xC77_C0_0001;
const MESH_PIPELINE: u64 = 0xC77_C0_0002;
const PLACEHOLDER: u64 = 0xC77_C0_0003;
const ARGUMENTS_ALLOCATION: u64 = 0xC77_C0_0004;
const TARGET_ALLOCATION: u64 = 0xC77_C0_0005;

fn arguments() -> IndirectArguments {
    IndirectArguments {
        allocation_id: ARGUMENTS_ALLOCATION,
        generation: 1,
        offset: 0,
        max_count: 1,
        count: None,
    }
}

fn color_target() -> RenderTarget {
    RenderTarget {
        view_format: 0,
        resource: ResourceId::new(TARGET_ALLOCATION, 1).expect("target identity"),
        mip_level: 0,
        slice: 0,
        load: LoadOp::Load,
        store: StoreOp::Store,
        clear_color: [0.0; 4],
    }
}

fn no_depth() -> Option<DepthTarget> {
    None
}

fn bind_compute(producer: &mut MetalProducer) {
    producer.set_compute_pipeline(PIPELINE).expect("pipeline");
    producer
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
}

/// Returns the indices of the first `SetComputePipeline` and the
/// `ExecuteIndirectDispatch` in one submission.
fn bind_then_indirect(commands: &[CommandV3]) -> (Option<usize>, Option<usize>) {
    (
        commands
            .iter()
            .position(|command| matches!(command, CommandV3::SetComputePipeline(_))),
        commands
            .iter()
            .position(|command| matches!(command, CommandV3::ExecuteIndirectDispatch(_))),
    )
}

/// The PSO outlives a render pass and a capacity split: the continuation that
/// carries the indirect dispatch selects the same pipeline ahead of it.
#[test]
fn a_compute_bind_survives_a_render_pass_and_a_streamed_split() {
    let mut producer = MetalProducer::new(0xC77_1000, 1).expect("producer");
    bind_compute(&mut producer);
    producer
        .set_render_targets(&[color_target()], no_depth())
        .expect("render targets");

    // Enough direct dispatches to force at least one capacity split; each one
    // re-emits the pipeline only when the encoder is new.
    for _ in 0..(MAX_COMMANDS_V3 + 32) {
        producer.dispatch(1, 1, 1).expect("direct dispatch");
    }

    // Open a render pass so the next compute dispatch starts a fresh compute
    // encoder (a compute segment may not sit inside a render segment).
    producer.set_mesh_pipeline(MESH_PIPELINE).expect("mesh pipeline");
    producer.dispatch_mesh(1, 1, 1).expect("mesh dispatch opens a pass");

    producer
        .execute_indirect_dispatch(arguments())
        .expect("the indirect dispatch keeps the bound compute PSO");

    let submissions = producer.flush_all().expect("flush");
    assert!(
        submissions.len() >= 2,
        "the recording must stream into a continuation, got {}",
        submissions.len()
    );

    let submitted = submissions
        .iter()
        .find(|submission| {
            submission
                .commands
                .iter()
                .any(|command| matches!(command, CommandV3::ExecuteIndirectDispatch(_)))
        })
        .expect("the indirect dispatch is in exactly one submission");

    let (bind, dispatch) = bind_then_indirect(&submitted.commands);
    let bind = bind.unwrap_or_else(|| {
        panic!(
            "the submission carries the indirect dispatch but no SetComputePipeline: {:?}",
            submitted.commands
        )
    });
    let dispatch = dispatch.expect("the indirect dispatch is present");
    assert!(
        bind < dispatch,
        "the continuation re-selects the compute PSO before its dispatch \
         (bind at {bind}, dispatch at {dispatch})"
    );
    assert!(
        matches!(
            &submitted.commands[bind],
            CommandV3::SetComputePipeline(pipeline) if pipeline.pipeline_id == PIPELINE
        ),
        "the continuation selects the PSO the list bound, not an invented one"
    );
}

/// A fresh list with no compute bind is the exact named drop, and a later
/// `Reset` carries the last compute PSO instead of losing it.
///
/// The refusal side is unchanged for a list that never bound compute; the drop
/// is neither a placeholder nor an empty dispatch and encodes no command.
#[test]
fn a_fresh_list_without_a_compute_bind_is_a_named_drop_and_reset_carries_the_bind() {
    let mut list = MetalList::new(0xC77_2000).expect("list");
    list.producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");

    let placeholders_before = compute_dispatch_placeholder_count();
    let empty_before = compute_dispatch_empty_count();
    let carried_before = compute_dispatch_carried_count();

    let error = list
        .producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect_err("no compute PSO was bound on this generation");
    assert!(
        matches!(error, ProducerError::ComputePipelineUnavailable { .. }),
        "the refusal is the named missing-pipeline class: {error:?}"
    );
    assert_eq!(error.operation(), Some(NO_PIPELINE_ON_GENERATION));
    assert!(
        list.producer().commands().is_empty(),
        "a refused indirect dispatch appends no command"
    );
    assert_eq!(
        compute_dispatch_placeholder_count(),
        placeholders_before,
        "the refusal is not a placeholder dispatch"
    );
    assert_eq!(
        compute_dispatch_empty_count(),
        empty_before,
        "the refusal is not an empty dispatch"
    );
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before,
        "a fresh list carries nothing"
    );

    // A real bind on the same generation encodes the dispatch.
    bind_compute(list.producer_mut());
    list.producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect("a bound compute PSO encodes the indirect dispatch");
    assert!(
        list.producer().commands().iter().any(|command| matches!(
            command,
            CommandV3::ExecuteIndirectDispatch(dispatch)
                if dispatch.pipeline_id == PIPELINE
        )),
        "the encoded dispatch names the bound PSO"
    );
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before,
        "an explicit bind on the same generation is not a carried dispatch"
    );

    // `Reset` carries the compute binding: the next generation dispatches with
    // the same PSO, counted as carried. It is still not a placeholder and not
    // an empty dispatch.
    list.reset().expect("reset carries the compute binding");
    list.producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
    list.producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect("the carried compute PSO encodes the indirect dispatch");
    assert!(
        list.producer().commands().iter().any(|command| matches!(
            command,
            CommandV3::ExecuteIndirectDispatch(dispatch)
                if dispatch.pipeline_id == PIPELINE
        )),
        "the carried dispatch names the PSO the list last bound"
    );
    assert_eq!(
        compute_dispatch_carried_count(),
        carried_before + 1,
        "the dispatch after reset is counted as carried"
    );
    assert_eq!(
        compute_dispatch_placeholder_count(),
        placeholders_before,
        "the carried dispatch is not a placeholder dispatch"
    );
    assert_eq!(
        compute_dispatch_empty_count(),
        empty_before,
        "the carried dispatch is not an empty dispatch"
    );
}

/// A placeholder PSO stays a counted placeholder across a generation boundary:
/// it is never upgraded to encoded work and never turned into the refusal.
#[test]
fn a_placeholder_pso_stays_a_counted_placeholder() {
    let mut list = MetalList::new(0xC77_3000).expect("list");
    list.producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");

    let before = compute_dispatch_placeholder_count();
    list.producer_mut().set_compute_placeholder(PLACEHOLDER);
    list.producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect("a placeholder dispatch is a counted no-op");
    assert_eq!(
        compute_dispatch_placeholder_count(),
        before + 1,
        "the placeholder dispatch is counted"
    );
    assert!(
        list.producer().commands().is_empty(),
        "the placeholder dispatch encodes nothing"
    );

    list.reset().expect("reset");
    list.producer_mut()
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
    list.producer_mut().set_compute_placeholder(PLACEHOLDER);
    list.producer_mut()
        .execute_indirect_dispatch(arguments())
        .expect("the placeholder stays a counted no-op on the new generation");
    assert_eq!(
        compute_dispatch_placeholder_count(),
        before + 2,
        "the new generation counts its own placeholder dispatch"
    );
    assert!(
        list.producer().commands().is_empty(),
        "no placeholder dispatch is encoded"
    );
}
