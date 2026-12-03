//! Cycle 74: a compute PSO bound before a capacity split still reaches an
//! `ExecuteIndirect(dispatch)` recorded in the continuation.
//!
//! `MetalProducer` streams a recording longer than the wire's
//! `MAX_COMMANDS_V3` into several submissions. Each submission is its own
//! command buffer, so a continuation must re-state the encoder-scoped state the
//! next command needs. For a compute dispatch that is the `SetComputePipeline`
//! command: every compute segment starts with no pipeline, and without the
//! re-emitted bind the host cannot run the dispatch.
//!
//! This test records one producer, binds a compute PSO, records enough direct
//! dispatches to force at least one capacity split, then records an
//! `ExecuteIndirect(dispatch)`. The continuation that carries the indirect
//! dispatch must contain the `SetComputePipeline` bind ahead of the dispatch,
//! in exact command order.

#![cfg(target_os = "macos")]

use victory_gpu::native_metal::producer::MetalProducer;
use victory_metal::wire_v3::{
    CommandV3, IndirectArguments, RootBufferView, MAX_COMMANDS_V3,
};

/// The synthetic compute pipeline id.
const PIPELINE: u64 = 0x74_C0_0001;
/// The argument buffer the indirect dispatch reads.
const ARGUMENTS_ALLOCATION: u64 = 0x74_C0_0002;
/// The destination the synthetic kernel writes.
const DESTINATION_ALLOCATION: u64 = 0x74_C0_0003;

fn indirect_arguments() -> IndirectArguments {
    IndirectArguments {
        allocation_id: ARGUMENTS_ALLOCATION,
        generation: 1,
        offset: 0,
        max_count: 1,
        count: None,
    }
}

/// A producer that bound the compute PSO before any split.
fn bound_producer() -> MetalProducer {
    let mut producer = MetalProducer::new(0x74_C0_1000, 1).expect("producer");
    producer.set_compute_pipeline(PIPELINE).expect("pipeline");
    producer
        .set_compute_threadgroup_size([4, 1, 1])
        .expect("threadgroup");
    producer
        .set_compute_root_buffer_view(RootBufferView {
            slot: 0,
            allocation_id: DESTINATION_ALLOCATION,
            generation: 1,
            offset: 0,
            length: 4096,
        })
        .expect("destination view");
    producer
}

/// Returns `(index, command)` pairs for the first `SetComputePipeline` and the
/// `ExecuteIndirectDispatch` of `commands`.
fn bind_before_indirect(commands: &[CommandV3]) -> (Option<usize>, Option<usize>) {
    let bind = commands
        .iter()
        .position(|command| matches!(command, CommandV3::SetComputePipeline(_)));
    let dispatch = commands
        .iter()
        .position(|command| matches!(command, CommandV3::ExecuteIndirectDispatch(_)));
    (bind, dispatch)
}

/// The bind recorded before the split is re-emitted in the continuation that
/// carries the indirect dispatch, ahead of it.
#[test]
fn a_compute_bind_reaches_an_indirect_dispatch_after_a_split() {
    let mut producer = bound_producer();
    // Each dispatch records the pipeline (first only), its root view and the
    // dispatch command, so this is several commands per call and forces more
    // than one capacity split.
    for _ in 0..(MAX_COMMANDS_V3 + 32) {
        producer.dispatch(1, 1, 1).expect("direct dispatch");
    }
    producer
        .execute_indirect_dispatch(indirect_arguments())
        .expect("indirect dispatch after the bind");

    let submissions = producer.flush_all().expect("flush");
    assert!(
        submissions.len() >= 2,
        "the recording must split into at least two submissions, got {}",
        submissions.len()
    );

    let (part, submission) = submissions
        .iter()
        .enumerate()
        .find(|(_, submission)| {
            submission
                .commands
                .iter()
                .any(|command| matches!(command, CommandV3::ExecuteIndirectDispatch(_)))
        })
        .expect("the indirect dispatch is in exactly one submission");

    let (bind, dispatch) = bind_before_indirect(&submission.commands);
    let bind = bind.unwrap_or_else(|| {
        panic!(
            "submission {part} carries the indirect dispatch but no SetComputePipeline: {:?}",
            submission.commands
        )
    });
    let dispatch = dispatch.expect("the indirect dispatch is present");
    assert!(
        bind < dispatch,
        "the continuation must bind the compute PSO before its dispatch \
         (bind at {bind}, dispatch at {dispatch})"
    );
    assert_eq!(
        bind, 0,
        "the continuation re-states the bind as its first command, before any compute state"
    );

    // The exact continuation prefix: the bind, then the compute root view, then
    // the indirect dispatch is not necessarily next (earlier dispatches were
    // streamed), so assert the first two commands and the final dispatch.
    assert!(matches!(
        submission.commands[0],
        CommandV3::SetComputePipeline(ref pipeline) if pipeline.pipeline_id == PIPELINE
    ));
    assert!(matches!(
        submission.commands[1],
        CommandV3::SetRootBufferView(ref view) if view.slot == 0
    ));
    assert!(matches!(
        submission.commands.last(),
        Some(CommandV3::ExecuteIndirectDispatch(dispatch))
            if dispatch.pipeline_id == PIPELINE
    ));
}
