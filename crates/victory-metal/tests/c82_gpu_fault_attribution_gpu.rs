//! Cycle 82 hardware proof: a render fault names the pipeline and every bound
//! resource, and an out-of-range bind is refused by name.
//!
//! The `c81-tail2` page fault named render pipeline 13382 but no bound
//! address. The v3 render path reached Metal through `RenderEncoder`, whose
//! binding calls never recorded anything, and the encode ring had overflowed
//! by 53,465 rows, so the faulted row could not be reconstructed either. This
//! target drives the real production bind/draw path on a 64-byte allocation:
//!
//! * fragment and vertex bindings at offset 0 are captured with their exact
//!   GPU address, length and offset;
//! * the argument buffer is captured separately;
//! * the draw's primitive, vertex range and instance count are captured;
//! * a 68-byte offset (four bytes past the allocation) is a **named refusal**
//!   instead of a shader access that can page fault.
//!
//! No deliberately invalid command ever reaches Metal, so the target is safe
//! under `MTL_DEBUG_LAYER=1`. Run serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock \
//!   --wait 2400 -- cargo test --locked -p victory-metal \
//!   --target aarch64-apple-darwin --test c82_gpu_fault_attribution_gpu \
//!   -- --test-threads=1 --nocapture
//! ```
//!
//! Clean room: synthetic MSL, fixed numbers only. No title name, path, asset
//! or string.

#![cfg(target_os = "macos")]

use victory_metal::macos::gpu_fault;
use victory_metal::macos::render::{self, RENDER_BUFFER_OFFSET_EXCEEDS_LENGTH};

/// The production render path records the pipeline, the buffer windows and the
/// draw, and refuses an offset past the live allocation by name.
#[test]
fn render_binding_capture_names_pipeline_buffers_and_draw() {
    gpu_fault::reset_for_tests();
    gpu_fault::force_gate_for_tests(true);
    let probe =
        render::run_buffer_window_probe().expect("Metal render-buffer probe should open");
    let captures = gpu_fault::recent_encoders_for_tests();
    gpu_fault::force_gate_for_tests(false);

    assert!(
        probe.valid_bind_accepted,
        "the fragment, vertex and argument bindings must encode"
    );
    assert_eq!(
        probe.refusal,
        Some(RENDER_BUFFER_OFFSET_EXCEEDS_LENGTH),
        "a bind offset past the live allocation must be a named refusal"
    );
    assert!(
        probe.draw_completed,
        "the valid triangle draw and its command-buffer completion must succeed"
    );

    let capture = captures
        .iter()
        .find(|capture| capture.pipeline_id == 4242)
        .expect("the probe encoder must be captured with its wire pipeline id");
    assert_eq!(capture.kind, "render");
    assert_ne!(
        capture.shader, 0,
        "the capture must name the shader identity: {capture:?}"
    );
    assert!(
        capture.bindings.len() >= 2,
        "fragment and vertex bindings must both be captured: {capture:?}"
    );
    assert!(
        capture.bindings.iter().all(|binding| {
            binding.gpu_address != 0
                && binding.length == 64
                && binding.offset == 0
                && !binding.over_range
                && !binding.argument
        }),
        "every accepted plain binding must name a live 64-byte window: {capture:?}"
    );
    assert_eq!(
        capture.arguments.len(),
        1,
        "the argument buffer must be captured separately: {capture:?}"
    );
    assert!(
        capture.arguments[0].argument
            && capture.arguments[0].gpu_address != 0
            && capture.arguments[0].length == 64
    );
    assert_eq!(
        capture.draws.len(),
        1,
        "the draw ranges must be captured: {capture:?}"
    );
    let draw = capture.draws[0];
    assert!(!draw.indexed);
    assert_eq!(draw.vertex_count, 3);
    assert_eq!(draw.vertex_start, 0);
    assert_eq!(draw.instance_count, 1);

    println!("c82 attribution: {capture:?}");
}
