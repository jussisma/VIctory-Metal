//! C69 hardware/CPU proof for the opt-in framegraph probe.
//!
//! The probe answers one question with measured pixels: for a named frame,
//! what does every render pass that encoded a draw actually write, and is the
//! presented texture one of those colour attachments?
//!
//! This file proves:
//!
//! * the environment schedule parses every documented form, rejects junk and
//!   enforces the 32-frame bound, and names nothing when unset (CPU-only);
//! * on a real Metal device, a frame with two offscreen colour attachments
//!   reports pass A (opaque mid-grey + triangle) with `nonzero_pixels > 0` and
//!   a non-zero `max_rgba`, pass B (transparent black + a draw that writes
//!   nothing) with `nonzero_pixels == 0`, and
//!   `framegraph_present ... written_by_pass=2`;
//! * a deliberately non-black presented texture reports
//!   `present_in_pass_color=1`;
//! * ordinary `VICTORY_METAL_STATE_TRACE` pass sampling still counts when both
//!   variables are set.
//!
//! The region is the **full attachment grid** (`state_trace::sample_grid`, at
//! most 4,096 texels), never the 4K frame audit's bottom-right UI band.
//!
//! Run the hardware cases serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock --wait 2400 -- \
//!   cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test c69_framegraph_probe_gpu -- --test-threads=1 --include-ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::time::Instant;

use victory_metal::MetalError;
use victory_metal::VmBufferId;
use victory_metal::macos::device::DirectMetalTransport;
use victory_metal::macos::framegraph::{self, FrameSchedule, MAX_PROBED_FRAMES};
use victory_metal::macos::render::{GraphicsPipeline, PixelFormat, RenderTarget, state_trace};
use victory_metal::macos::trace;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawState, LoadOp, PipelineRef, Present,
    PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 64;
const GREY_CLEAR: [f64; 4] = [0.5, 0.5, 0.5, 1.0];
const BLACK_CLEAR: [f64; 4] = [0.0, 0.0, 0.0, 0.0];

/// One full-viewport triangle plus the two fragment behaviours this proof needs.
const PROBE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut probe_vertex(uint vid [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2(3.0, -1.0),
        float2(-1.0, 3.0),
    };
    VOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    return out;
}

fragment float4 grey_fragment() {
    return float4(0.5, 0.5, 0.5, 1.0);
}

fragment float4 black_fragment() {
    return float4(0.0, 0.0, 0.0, 0.0);
}
"#;

// --- CPU-only schedule contract ------------------------------------------------

#[test]
fn schedule_accepts_every_documented_form() {
    let single = FrameSchedule::parse(Some("5400"));
    assert!(single.is_active());
    assert_eq!(single.exact_frames(), &[5400]);
    assert!(single.names(5400));
    assert!(!single.names(5401));

    let list = FrameSchedule::parse(Some("5400,5500"));
    assert_eq!(list.exact_frames(), &[5400, 5500]);
    assert!(list.names(5400) && list.names(5500));
    assert!(!list.names(5499));

    let every = FrameSchedule::parse(Some("every:600"));
    assert_eq!(every.every(), Some(600));
    assert!(every.names(600));
    assert!(every.names(1200));
    assert!(!every.names(601));

    let mixed = FrameSchedule::parse(Some("every:600,5500"));
    assert_eq!(mixed.every(), Some(600));
    assert!(mixed.names(5500), "the explicit frame is named");
    assert!(mixed.names(600), "the period still names its multiples");
    assert!(!mixed.names(1234));

    // Duplicates are one probe, not two.
    let duplicate = FrameSchedule::parse(Some("5400, 5400"));
    assert_eq!(duplicate.exact_frames(), &[5400]);
}

#[test]
fn schedule_rejects_junk_and_enforces_the_bound() {
    for junk in ["nonsense", "every:", "every:zero", "every:0", "12x"] {
        let schedule = FrameSchedule::parse(Some(junk));
        assert!(!schedule.is_active(), "{junk} must not arm the probe");
        assert!(
            schedule.rejected() >= 1,
            "{junk} must be counted, not dropped"
        );
        assert!(!schedule.names(0) && !schedule.names(5400));
    }

    // A junk token beside a valid one only drops itself.
    let partial = FrameSchedule::parse(Some("1,abc"));
    assert!(partial.names(1));
    assert_eq!(partial.rejected(), 1);

    // 40 numeric frames name 32 explicitly; the other 8 are counted.
    let value = (0..40).map(|frame| frame.to_string()).collect::<Vec<_>>();
    let schedule = FrameSchedule::parse(Some(&value.join(",")));
    assert_eq!(schedule.exact_frames().len(), MAX_PROBED_FRAMES);
    assert_eq!(schedule.exact_frames()[0], 0);
    assert_eq!(
        schedule.exact_frames()[MAX_PROBED_FRAMES - 1],
        (MAX_PROBED_FRAMES - 1) as u64
    );
    assert_eq!(schedule.overflow(), 8);
    assert!(schedule.wants(0, 0));
    // The process budget is a second, independent bound.
    assert!(!schedule.wants(1, MAX_PROBED_FRAMES));
}

#[test]
fn unarmed_schedule_names_no_frame() {
    for value in [None, Some(""), Some("   ")] {
        let schedule = FrameSchedule::parse(value);
        assert!(!schedule.is_active());
        for frame in 0..10_000u64 {
            assert!(!schedule.names(frame), "frame {frame} must not be probed");
            assert!(!schedule.wants(frame, 0));
        }
    }
}

// --- Hardware proof -------------------------------------------------------------

fn set_env(key: &str, value: &str) {
    // SAFETY: these hardware tests run with `--test-threads=1`; no other test
    // reads the variables concurrently.
    unsafe { std::env::set_var(key, value) };
}

fn remove_env(key: &str) {
    // SAFETY: same serialisation argument as `set_env`.
    unsafe { std::env::remove_var(key) };
}

fn open_transport() -> Option<DirectMetalTransport> {
    match DirectMetalTransport::new() {
        Ok(transport) => Some(transport),
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the C69 probe did not run");
            None
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    }
}

fn create_target(
    transport: &DirectMetalTransport,
    allocation_id: u64,
    allocations: &mut HashMap<(u64, u32), VmBufferId>,
) -> RenderTarget {
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("offscreen RGBA8 target");
    let id = transport
        .register_render_target(&target)
        .expect("offscreen target registers");
    allocations.insert((allocation_id, 1), VmBufferId(id.0));
    target
}

fn compile(transport: &DirectMetalTransport, fragment: &str) -> u64 {
    let pipeline = GraphicsPipeline::compile(
        transport,
        PROBE_MSL,
        "probe_vertex",
        fragment,
        PixelFormat::Rgba8Unorm,
        None,
    )
    .expect("probe pipeline compiles");
    transport
        .register_graphics_pipeline_state(pipeline)
        .expect("probe pipeline registers")
        .0
}

fn pass_commands(allocation_id: u64, clear: [f64; 4], pipeline_id: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: clear,
            }],
            depth_stencil: None,
        }),
        CommandV3::SetGraphicsPipeline(PipelineRef { pipeline_id }),
        CommandV3::SetViewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: f64::from(EDGE),
            height: f64::from(EDGE),
            near: 0.0,
            far: 1.0,
        }),
        CommandV3::SetScissor(ScissorRect {
            x: 0,
            y: 0,
            width: EDGE,
            height: EDGE,
        }),
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::Draw(DrawState {
            vertex_count: 3,
            instance_count: 1,
            start_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn submit(
    transport: &DirectMetalTransport,
    allocations: &HashMap<(u64, u32), VmBufferId>,
    commands: Vec<CommandV3>,
    sequence: u32,
) {
    let submission = SubmissionV3 {
        sequence,
        list: None,
        commands,
    };
    let (reply, _stats) = transport
        .submit_v3_with_stats(&submission, allocations)
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    transport.wait_for_gpu().expect("GPU completes");
}

/// `key=value` from one emitted line.
fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|token| token.strip_prefix(&prefix))
}

fn find_pass<'a>(lines: &'a [String], frame: u64, pass: u64) -> &'a str {
    lines
        .iter()
        .map(String::as_str)
        .find(|line| {
            line.starts_with("framegraph_pass")
                && field(line, "frame").and_then(|value| value.parse().ok()) == Some(frame)
                && field(line, "pass").and_then(|value| value.parse().ok()) == Some(pass)
        })
        .unwrap_or_else(|| panic!("no framegraph_pass for frame {frame} pass {pass}: {lines:#?}"))
}

fn find_present<'a>(lines: &'a [String], frame: u64) -> &'a str {
    lines
        .iter()
        .map(String::as_str)
        .find(|line| {
            line.starts_with("framegraph_present")
                && field(line, "frame").and_then(|value| value.parse().ok()) == Some(frame)
        })
        .unwrap_or_else(|| panic!("no framegraph_present for frame {frame}: {lines:#?}"))
}

fn u64_field(line: &str, key: &str) -> u64 {
    field(line, key)
        .unwrap_or_else(|| panic!("missing {key} in {line}"))
        .parse()
        .unwrap_or_else(|_| panic!("non-numeric {key} in {line}"))
}

#[test]
#[ignore = "hardware: serialized Metal test; run with --include-ignored"]
fn framegraph_probe_reports_pass_writes_and_presentation() {
    set_env(framegraph::FRAMEGRAPH_FRAME_ENV, "7,8");
    remove_env(state_trace::STATE_TRACE_ENV);
    trace::reset();
    state_trace::reset();
    framegraph::reset();

    let Some(transport) = open_transport() else {
        return;
    };
    let mut allocations = HashMap::new();
    let target_a = create_target(&transport, 1, &mut allocations);
    let target_b = create_target(&transport, 2, &mut allocations);
    let target_c = create_target(&transport, 3, &mut allocations);
    let _ = &target_a;
    let _ = &target_c;
    transport
        .register_present_surface(9, &target_b)
        .expect("frame 1 presents target B");
    transport
        .register_present_surface(10, &target_c)
        .expect("frame 2 presents target C");

    let grey = compile(&transport, "grey_fragment");
    let black = compile(&transport, "black_fragment");

    // Warm the device on an identical, unprobed submission (frame 3 is not in
    // the schedule), then time the same shape without and with the probe.
    let mut commands = pass_commands(1, GREY_CLEAR, grey);
    commands.extend(pass_commands(2, BLACK_CLEAR, black));
    commands.push(CommandV3::Present(Present {
        surface_id: 9,
        sync_interval: 0,
    }));
    submit(&transport, &allocations, commands, 400);

    // --- frame 1: pass A mid-grey, pass B black, present B.
    let commands = {
        let mut commands = pass_commands(1, GREY_CLEAR, grey);
        commands.extend(pass_commands(2, BLACK_CLEAR, black));
        commands.push(CommandV3::Present(Present {
            surface_id: 9,
            sync_interval: 0,
        }));
        commands
    };
    let submission = SubmissionV3 {
        sequence: 501,
        list: None,
        commands,
    };
    let started = Instant::now();
    let result = trace::with_framegraph_frame(7, 501, || {
        transport.submit_v3_with_stats(&submission, &allocations)
    });
    let submit_us = started.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(
        result.expect("probed submission executes").0.status,
        ReplyStatus::Ok
    );
    transport.wait_for_gpu().expect("GPU completes");

    framegraph::flush();
    let lines = framegraph::drain_lines();
    eprintln!("C69 frame 1 lines:\n{}", lines.join("\n"));

    let pass_a = find_pass(&lines, 7, 1);
    assert_eq!(field(pass_a, "verdict"), Some("measured"), "{pass_a}");
    assert!(u64_field(pass_a, "nonzero_pixels") > 0, "{pass_a}");
    let max_a = field(pass_a, "max_rgba").expect("measured max_rgba");
    assert_ne!(
        max_a, "0,0,0,0",
        "pass A's maximum must be non-zero: {pass_a}"
    );
    assert!(pass_a.contains("color0="), "{pass_a}");
    assert!(pass_a.contains("@mip0slice0"), "{pass_a}");
    assert_eq!(field(pass_a, "color_attachments"), Some("1"), "{pass_a}");
    assert_eq!(field(pass_a, "depth"), Some("none"), "{pass_a}");
    assert_ne!(field(pass_a, "pipelines"), Some("none"), "{pass_a}");

    let pass_b = find_pass(&lines, 7, 2);
    assert_eq!(field(pass_b, "verdict"), Some("measured"), "{pass_b}");
    assert_eq!(
        u64_field(pass_b, "nonzero_pixels"),
        0,
        "pass B writes transparent black: {pass_b}"
    );
    assert_eq!(field(pass_b, "max_rgba"), Some("0,0,0,0"), "{pass_b}");

    let present = find_present(&lines, 7);
    assert_eq!(field(present, "written_by_pass"), Some("2"), "{present}");
    assert_eq!(
        field(present, "present_in_pass_color"),
        Some("0"),
        "{present}"
    );
    assert_eq!(
        field(present, "swapchain_pass_count"),
        Some("1"),
        "{present}"
    );
    assert_eq!(field(present, "scene_passes"), Some("1"), "{present}");
    assert_eq!(field(present, "scene_draws"), Some("1"), "{present}");
    assert!(u64_field(present, "scene_nonzero_pixels") > 0, "{present}");
    assert!(
        u64_field(present, "presented_ordinal") > 0,
        "the presented surface has a per-frame ordinal: {present}"
    );

    // --- frame 2: present a deliberately non-black texture.
    let commands = {
        let mut commands = pass_commands(3, GREY_CLEAR, grey);
        commands.push(CommandV3::Present(Present {
            surface_id: 10,
            sync_interval: 0,
        }));
        commands
    };
    let submission = SubmissionV3 {
        sequence: 502,
        list: None,
        commands,
    };
    trace::with_framegraph_frame(8, 502, || {
        transport
            .submit_v3_with_stats(&submission, &allocations)
            .expect("frame 2 executes")
    });
    transport.wait_for_gpu().expect("GPU completes");

    framegraph::flush();
    let lines = framegraph::drain_lines();
    eprintln!("C69 frame 2 lines:\n{}", lines.join("\n"));
    let present = find_present(&lines, 8);
    assert_eq!(field(present, "written_by_pass"), Some("1"), "{present}");
    assert_eq!(
        field(present, "present_in_pass_color"),
        Some("1"),
        "a non-black presented colour output must report 1: {present}"
    );

    let summary = framegraph::summary_line().expect("armed probe emits a summary");
    eprintln!("{summary}");
    assert_eq!(field(&summary, "probed_frames"), Some("2"), "{summary}");
    assert_eq!(field(&summary, "probed_passes"), Some("3"), "{summary}");
    assert_eq!(field(&summary, "dropped_frames"), Some("0"), "{summary}");

    let state = state_trace::report();
    assert_eq!(
        state.pass_sampled_passes, 0,
        "the probe alone must not move the ordinary counter: {state:?}"
    );

    let timing = framegraph::timing();
    let per_probe_us = if timing.measured_samples > 0 {
        (timing.encode_ns + timing.read_ns) as f64 / 1_000.0 / timing.measured_samples as f64
    } else {
        0.0
    };
    eprintln!(
        "C69 cost: measured_samples={} encode_ns={} read_ns={} per_probe_cpu_us={per_probe_us:.1}",
        timing.measured_samples, timing.encode_ns, timing.read_ns,
    );
    eprintln!("C69 wall: probed_submit_us={submit_us:.1} (encode only; GPU wait excluded)");
}

#[test]
#[ignore = "hardware: serialized Metal test; run with --include-ignored"]
fn unarmed_probe_emits_no_line_and_samples_nothing() {
    remove_env(framegraph::FRAMEGRAPH_FRAME_ENV);
    remove_env(state_trace::STATE_TRACE_ENV);
    trace::reset();
    state_trace::reset();
    framegraph::reset();
    assert!(
        !framegraph::enabled(),
        "an unset variable is completely off"
    );
    assert!(framegraph::summary_line().is_none());

    let Some(transport) = open_transport() else {
        return;
    };
    let mut allocations = HashMap::new();
    let target = create_target(&transport, 1, &mut allocations);
    let _ = &target;
    let grey = compile(&transport, "grey_fragment");
    let commands = pass_commands(1, GREY_CLEAR, grey);
    submit(&transport, &allocations, commands, 701);

    // Nothing new is encoded and nothing new is printed: the probe's own line
    // set is empty and the ordinary counter stays at its historical zero.
    framegraph::flush();
    assert!(
        framegraph::drain_lines().is_empty(),
        "an unarmed probe must print no line"
    );
    assert!(framegraph::summary_line().is_none());
    assert_eq!(state_trace::report().pass_sampled_passes, 0);
}

#[test]
#[ignore = "hardware: serialized Metal test; run with --include-ignored"]
fn ordinary_pass_sampling_still_counts_when_both_are_armed() {
    set_env(state_trace::STATE_TRACE_ENV, "1");
    set_env(framegraph::FRAMEGRAPH_FRAME_ENV, "11");
    trace::reset();
    state_trace::reset();
    framegraph::reset();

    let Some(transport) = open_transport() else {
        return;
    };
    let mut allocations = HashMap::new();
    let target = create_target(&transport, 1, &mut allocations);
    let _ = &target;
    let grey = compile(&transport, "grey_fragment");
    let commands = pass_commands(1, GREY_CLEAR, grey);
    let submission = SubmissionV3 {
        sequence: 601,
        list: None,
        commands,
    };
    trace::with_framegraph_frame(11, 601, || {
        transport
            .submit_v3_with_stats(&submission, &allocations)
            .expect("submission executes")
    });
    transport.wait_for_gpu().expect("GPU completes");

    framegraph::flush();
    let lines = framegraph::drain_lines();
    assert!(
        lines.iter().any(|line| line.starts_with("framegraph_pass")),
        "the framegraph line is still emitted: {lines:#?}"
    );
    let report = state_trace::report();
    assert!(
        report.pass_sampled_passes >= 1,
        "the ordinary pass sample still counts when both variables are set: {report:?}"
    );
    eprintln!(
        "C69 both-armed: pass_sampled_passes={} framegraph_passes={}",
        report.pass_sampled_passes,
        lines
            .iter()
            .filter(|line| line.starts_with("framegraph_pass"))
            .count(),
    );
}
