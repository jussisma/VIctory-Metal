//! Exercises full-size native view-tracking buffers through the v3 compute ABI.
//! Run with the external GPU lock and MTL_DEBUG_LAYER=1.
#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::process::Command;

use victory_metal::MetalTransport;
use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::wire::{BufferBinding, Dispatch1d, ReplyStatus};
use victory_metal::wire_v3::{CommandV3, PipelineRef, SubmissionV3};
use victory_shader::emit::{
    HEAP_VIEWS, MEMORY_SPACE, VIEW_MARK_NONE, VIEW_MARKS, VIEW_WRITES, VIEW_WRITES_BYTES,
};

const PIPELINE: u64 = 79;
const OUTPUT: u64 = 790;
const PAGE: usize = 16 * 1024;

#[repr(align(16384))]
struct Readback([u32; PAGE / 4]);

fn compile_metallib() -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!("victory-c79-tracking-{}", std::process::id()));
    std::fs::create_dir(&dir).expect("create synthetic shader directory");
    let source = dir.join("test.metal");
    let air = dir.join("test.air");
    let library = dir.join("test.metallib");
    let msl = format!(
        r#"
#include <metal_stdlib>
using namespace metal;

struct Tracking {{
    device const uint2 *marks [[id(0)]];
    device atomic_uint *writes [[id(1)]];
}};

kernel void check_tracking(device uint *out [[buffer(0)]],
                           constant Tracking &tracking [[buffer(2)]]) {{
    // The old ABI binding can safely read its first record, then fails
    // this sentinel before attempting any access past its tiny allocation.
    out[0] = tracking.marks[0].x;
    if (out[0] != {VIEW_MARK_NONE}u) return;
    uint2 tail = tracking.marks[{last_mark}u];
    out[1] = tail.x;
    out[2] = tail.y;
    out[3] = atomic_fetch_add_explicit(&tracking.writes[{last_word}u], 1u,
                                       memory_order_relaxed);
}}
"#,
        last_mark = HEAP_VIEWS - 1,
        last_word = VIEW_WRITES_BYTES / 4 - 1,
    );
    std::fs::write(&source, msl).expect("write synthetic MSL");
    for (tool, args) in [
        (
            "metal",
            vec![
                std::path::Path::new("-c"),
                &source,
                std::path::Path::new("-o"),
                &air,
            ],
        ),
        ("metallib", vec![&air, std::path::Path::new("-o"), &library]),
    ] {
        let result = Command::new("xcrun")
            .arg(tool)
            .args(args)
            .output()
            .expect("run xcrun");
        assert!(
            result.status.success(),
            "{tool} failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let bytes = std::fs::read(library).expect("load synthetic metallib");
    std::fs::remove_dir_all(dir).expect("remove synthetic shader directory");
    bytes
}

#[test]
#[ignore = "hardware: needs the GPU lock, a Metal device and Metal compiler tools"]
fn native_view_tracking_covers_the_last_descriptor_and_shares_atomic_storage() {
    let mut output = Box::new(Readback([0; PAGE / 4]));
    let transport = DirectMetalTransport::new().expect("open Metal");
    // SAFETY: this page is aligned and lives until after the transport drops.
    let output_id = unsafe { transport.register_zerocopy(output.0.as_mut_ptr().cast(), PAGE) }
        .expect("register readback page");
    let parameters = [
        (RootParameterKind::ShaderResourceView, VIEW_MARKS),
        (RootParameterKind::UnorderedAccessView, VIEW_WRITES),
    ]
    .map(|(kind, register)| RootParameterSpec {
        kind,
        register,
        space: MEMORY_SPACE,
        size: 8,
    });
    let layout = RootSignatureLayout::from_parameters(ReflectedStage::Compute, &parameters)
        .expect("build view-tracking ABI");
    transport
        .register_content_hashed_compute_pipeline(
            PIPELINE,
            &compile_metallib(),
            "check_tracking",
            b"",
            PipelineAbi::compute(layout),
        )
        .expect("register synthetic pipeline");

    let allocations = HashMap::from([((OUTPUT, 1), output_id)]);
    for sequence in 1..=2 {
        let (reply, stats) = transport
            .submit_v3_with_stats(
                &SubmissionV3 {
                    sequence,
                    list: None,
                    commands: vec![
                        CommandV3::SetComputePipeline(PipelineRef {
                            pipeline_id: PIPELINE,
                        }),
                        CommandV3::Dispatch1d(Dispatch1d {
                            pipeline_id: PIPELINE,
                            threads: 1,
                            threads_per_group: 1,
                            bindings: vec![BufferBinding {
                                allocation_id: OUTPUT,
                                generation: 1,
                                offset: u64::from(sequence - 1) * 16,
                                length: 16,
                            }],
                        }),
                    ],
                },
                &allocations,
            )
            .expect("submit tracking dispatch");
        assert_eq!(reply.status, ReplyStatus::Ok);
        assert_eq!(stats.compute_encoders, 1);
        transport
            .wait_for_gpu()
            .expect("tracking dispatch completes");
    }
    transport
        .unregister_buffer(output_id)
        .expect("unregister readback");
    assert_eq!(
        &output.0[..8],
        &[
            VIEW_MARK_NONE,
            VIEW_MARK_NONE,
            0,
            0,
            VIEW_MARK_NONE,
            VIEW_MARK_NONE,
            0,
            1
        ]
    );
}
