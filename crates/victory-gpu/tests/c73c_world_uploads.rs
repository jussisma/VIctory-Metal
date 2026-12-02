//! Cycle 73C: the guest half of the world-load upload and compute gaps.
//!
//! The Cycle 73 armed boot dropped 69 compute commands as
//! `missing_pipeline` and 7 upload copies because their staging buffer named
//! committed title memory the host has no share for. This file proves the
//! guest-side behaviour that replaces those bare classes:
//!
//! * a compute command with no pipeline names *why* — the last bind's static
//!   refusal class (translation/host) or the list-generation fact that no
//!   compute PSO was ever bound — and is never reported as `MissingPipeline`;
//! * an upload footprint's wire offset is the **in-allocation** offset of its
//!   first source row, so a buffer placed partway into a share file lands at
//!   its real bytes, and a box outside the footprint/destination is refused
//!   by name.
//!
//! Nothing here runs a title: the producer records commands into its own
//! stream and the planner is a pure function of a resolved share window.
//! The companion hardware proof is
//! `crates/victory-metal/tests/c73c_copy_footprint_gpu.rs`.

#![cfg(any(target_os = "macos", windows))]

use victory_gpu::native_metal::bindings::{GuestRange, PAGE};
use victory_gpu::native_metal::copy::plan_buffer_footprint_upload;
use victory_gpu::native_metal::producer::{MetalProducer, ProducerError};
use victory_metal::wire_v3::IndirectArguments;

const LIST_ID: u64 = 0xC73C;
const LIST_GENERATION: u32 = 1;
/// A synthetic guest base address (well below the console's 40-bit limit).
const GUEST_BASE: u64 = 0x1_C73C_0000;
/// DXGI_FORMAT_R16_UNORM: a two-byte element, so rows may start half a word in.
const R16_UNORM: u32 = 48;

fn arguments() -> IndirectArguments {
    IndirectArguments {
        allocation_id: 0xC73C_0042,
        generation: 1,
        offset: 0,
        max_count: 1,
        count: None,
    }
}

fn producer() -> MetalProducer {
    MetalProducer::new(LIST_ID, LIST_GENERATION).expect("a nonzero list identity is a producer")
}

/// A share window that starts two pages into its share file.
fn window() -> GuestRange {
    GuestRange {
        allocation_id: 7,
        generation: 1,
        byte_offset: 2 * PAGE,
        size: PAGE,
    }
}

#[test]
fn an_indirect_dispatch_after_a_refused_pso_names_the_translation() {
    let mut producer = producer();
    producer.set_compute_pipeline_refused(
        "the compute PSO's DXIL translation was refused (translation)",
    );

    let error = producer
        .execute_indirect_dispatch(arguments())
        .expect_err("a refused compute PSO must not run a dispatch");
    assert!(
        matches!(error, ProducerError::ComputePipelineUnavailable { .. }),
        "the drop is a named pipeline-unavailable refusal, not a bare missing pipeline: {error:?}"
    );
    assert!(
        !matches!(error, ProducerError::MissingPipeline { .. }),
        "the compute missing_pipeline class is gone: {error:?}"
    );
    assert_eq!(
        error.operation(),
        Some("the compute PSO's DXIL translation was refused (translation)")
    );
    assert!(
        error.to_string().contains("translation"),
        "the translation class is visible: {error}"
    );
}

#[test]
fn an_indirect_dispatch_with_no_compute_bind_names_the_list_generation() {
    let mut producer = producer();

    let error = producer
        .execute_indirect_dispatch(arguments())
        .expect_err("no compute PSO was ever bound on this list");
    assert!(matches!(
        error,
        ProducerError::ComputePipelineUnavailable { .. }
    ));
    assert_eq!(
        error.operation(),
        Some("ExecuteIndirect(dispatch): no compute pipeline was bound on this list generation")
    );
}

#[test]
fn a_graphics_bind_does_not_erase_a_refused_compute_bind() {
    let mut producer = producer();
    producer.set_compute_pipeline_refused(
        "the host refused to translate the compute PSO (host-translation)",
    );
    // A graphics PSO bind must leave the compute stage exactly as it was.
    producer.set_pipeline(0x900).expect("graphics pipeline");

    let error = producer
        .execute_indirect_dispatch(arguments())
        .expect_err("the compute stage is still refused");
    assert_eq!(
        error.operation(),
        Some("the host refused to translate the compute PSO (host-translation)")
    );
}

#[test]
fn a_successful_compute_bind_clears_the_refusal() {
    let mut producer = producer();
    producer.set_compute_pipeline_refused(
        "the compute PSO's DXIL translation was refused (translation)",
    );
    producer
        .set_compute_pipeline(0xC73C_0001)
        .expect("a nonzero host pipeline id");
    producer
        .set_compute_threadgroup_size([4, 2, 1])
        .expect("a nonzero threadgroup");

    producer
        .execute_indirect_dispatch(arguments())
        .expect("a bound, sized compute pipeline records the indirect dispatch");
}

#[test]
fn an_upload_footprint_uses_the_in_allocation_offset() {
    let plan = plan_buffer_footprint_upload(
        &window(),
        GUEST_BASE,
        0x40,
        R16_UNORM,
        4,
        2,
        1,
        256,
        [8, 8, 1],
        [1, 1, 0],
        None,
    )
    .expect("a 4x2 R16 footprint is one pitched copy");

    // The share window starts two pages in; the first row is 0x40 into it.
    assert_eq!(plan.source_offset, 2 * PAGE + 0x40);
    assert_eq!(plan.bytes_per_row, 256);
    assert_eq!(plan.extent, [4, 2, 1]);
    assert_eq!(plan.origin, [1, 1, 0]);
}

#[test]
fn a_boxed_upload_uses_the_first_source_row() {
    let plan = plan_buffer_footprint_upload(
        &window(),
        GUEST_BASE,
        0x40,
        R16_UNORM,
        4,
        2,
        1,
        256,
        [8, 8, 1],
        [1, 1, 0],
        Some([0, 1, 0, 4, 2, 1]),
    )
    .expect("the whole R16 box is one pitched copy");

    // Row 1 of a 256-byte pitch starts one full row after the footprint.
    assert_eq!(plan.source_offset, 2 * PAGE + 0x40 + 256);
}

#[test]
fn a_non_page_aligned_buffer_base_keeps_its_in_page_bytes() {
    let plan = plan_buffer_footprint_upload(
        &window(),
        0x1_C73C_0040,
        0,
        R16_UNORM,
        4,
        2,
        1,
        256,
        [4, 4, 1],
        [0, 0, 0],
        None,
    )
    .expect("an unaligned resource base still names exact bytes");

    assert_eq!(plan.source_offset, 2 * PAGE + 0x40);
}

#[test]
fn an_upload_box_outside_its_footprint_is_refused() {
    let error = plan_buffer_footprint_upload(
        &window(),
        GUEST_BASE,
        0,
        R16_UNORM,
        4,
        2,
        1,
        256,
        [8, 8, 1],
        [0, 0, 0],
        Some([0, 3, 0, 4, 4, 1]),
    )
    .expect_err("row 3 is outside a 2-row footprint");
    assert!(error.contains("outside its footprint"), "{error}");
}

#[test]
fn a_deep_upload_box_is_refused_by_name() {
    let error = plan_buffer_footprint_upload(
        &window(),
        GUEST_BASE,
        0,
        R16_UNORM,
        4,
        2,
        2,
        256,
        [8, 8, 2],
        [0, 0, 0],
        Some([0, 0, 0, 4, 2, 2]),
    )
    .expect_err("one wire command carries one depth slice");
    assert!(error.contains("more than one depth slice"), "{error}");
}

#[test]
fn an_upload_box_outside_its_destination_is_refused() {
    let error = plan_buffer_footprint_upload(
        &window(),
        GUEST_BASE,
        0,
        R16_UNORM,
        4,
        2,
        1,
        256,
        [4, 4, 1],
        [2, 0, 0],
        None,
    )
    .expect_err("2 + 4 leaves a 4-texel destination");
    assert!(error.contains("outside its destination"), "{error}");
}
