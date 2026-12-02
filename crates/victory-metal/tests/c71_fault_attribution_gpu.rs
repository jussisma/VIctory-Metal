//! C71 hardware proof that the GPU-fault recorder attributes a real pipeline.
//!
//! The production failure this covers is `pipe=0` on every fault line: an
//! encoder is created before its pipeline is known, so the only label Metal
//! ever saw named pipeline zero. [`gpu_fault::note_encoder_pipeline`] updates
//! that already-created encoder when the pipeline is actually bound.
//!
//! The real-Metal test creates a command buffer and compute encoder with
//! `pipeline_id = 0`, records a real `MTLComputePipelineState` with a known id,
//! commits, and asserts both the live encoder label and the encode trail name
//! that id. It induces no fault, so it is safe under Metal API validation.
//!
//! Run serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock \
//!   --wait 2400 -- cargo test --locked --profile diag -p victory-metal \
//!   --target aarch64-apple-darwin --test c71_fault_attribution_gpu \
//!   -- --test-threads=1 --include-ignored
//! ```
//!
//! Clean room: one synthetic dispatch, no title binary, asset, name or path.

#![cfg(target_os = "macos")]

use victory_metal::macos::gpu_fault;

/// A real dispatch records a pipeline id on an encoder that started at zero.
#[test]
#[ignore = "requires a Metal device: creates a real compute pipeline"]
fn recorded_pipeline_is_named_in_the_live_label_and_trail() {
    gpu_fault::reset_for_tests();
    gpu_fault::force_gate_for_tests(true);
    let probe = gpu_fault::run_pipeline_attribution_probe(
        77,
        Some(gpu_fault::shader_id("c70_fault_kernel")),
    )
    .expect("Metal pipeline-attribution probe should open");
    gpu_fault::force_gate_for_tests(false);

    assert_eq!(
        probe.status, 4,
        "probe command buffer did not complete: status={}",
        probe.status
    );
    assert!(
        probe.encoder_label.contains("pass=0 kind=compute pipe=77"),
        "live encoder label did not name the pipeline: {:?}",
        probe.encoder_label
    );
    assert!(
        probe.encoder_label.contains("shader="),
        "live encoder label did not name the shader identity: {:?}",
        probe.encoder_label
    );
    assert!(
        probe
            .trail
            .iter()
            .any(|label| label.contains("pass=0 kind=compute pipe=77")),
        "encode trail did not name the pipeline: {:?}",
        probe.trail
    );
    println!(
        "c71 attribution: live_label={:?} trail={:?}",
        probe.encoder_label, probe.trail
    );
}

/// An encoder the recorder never created is ignored without a panic, while the
/// gate is armed.
#[test]
fn unknown_encoder_pointer_is_ignored_safely() {
    gpu_fault::reset_for_tests();
    gpu_fault::force_gate_for_tests(true);
    gpu_fault::note_encoder_pipeline(std::ptr::null_mut(), 9, None);
    // A non-null pointer that was never registered by a `begin_*_encoder`
    // helper: the lookup misses before any Objective-C message is sent.
    let unknown = 1usize as *mut std::ffi::c_void;
    gpu_fault::note_encoder_pipeline(unknown, 9, None);
    gpu_fault::note_encoder_shader(unknown, 0xabc);
    gpu_fault::force_gate_for_tests(false);
}
