//! C71B hardware proof that the prepared executors feed the fault recorder.
//!
//! The recorder can already name a pipeline (`pipe=77`) on an encoder created
//! before that pipeline was known, but only if the executor that binds the
//! pipeline tells it. This test drives the real submission paths with the
//! recorder armed and asserts the label Metal holds on the encoder names the
//! *wire* pipeline handle — not `pipe=?`:
//!
//! 1. [`prepared_compute_and_indirect_render_record_the_wire_pipeline`] runs one
//!    v3 submission through `prepare_compute_segment`/`encode_v3_segments`: a
//!    `SetComputePipeline`, a 1D dispatch, an indirect dispatch and an indirect
//!    indexed draw in a render pass. The compute encoder and the
//!    indirect-render encoder must both carry the id the wire command named.
//! 2. [`legacy_compute_batch_records_the_wire_pipeline`] runs one legacy
//!    `submit_batch` compute dispatch through the same `execute_compute_batch`
//!    encoder the IPC host uses.
//!
//! `victory_metal::macos::device::begin_encoder_label_capture` is the test-only
//! seam that copies the recorder's label out; production never reads it back.
//! No fault is induced, so the run is safe under Metal API validation.
//!
//! Run serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock \
//!   --wait 2400 -- cargo test --locked --profile diag -p victory-metal \
//!   --target aarch64-apple-darwin --test c71_pipe_wire_gpu \
//!   -- --test-threads=1 --include-ignored
//! ```
//!
//! Clean room: this repository's own MSL, no title binary, asset, name or path.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::device::{
    DirectMetalTransport, begin_encoder_label_capture, take_captured_encoder_labels,
};
use victory_metal::macos::gpu_fault;
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::{BufferBinding, Command, Dispatch1d, Submission};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, ExecuteIndirectDispatch,
    ExecuteIndirectDrawIndexed, IndirectArguments, IndexBufferBinding, IndexFormat, LoadOp,
    PipelineRef, ScissorRect, StoreOp, SubmissionV3, VertexBuffer, VertexBufferSet, Viewport,
};

const GEOMETRY: u64 = 1;
const ARGUMENTS: u64 = 2;
const GENERATION: u32 = 1;
const INDEX_OFFSET: usize = 256;
const EDGE: u32 = 16;

/// Writes the five words a `dispatchThreadgroupsWithIndirectBuffer:` and an
/// indirect indexed draw both read from their argument buffer.
const ARGUMENTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c71b_write_indirect_args(device uint* arguments [[buffer(0)]],
                                     uint tid [[thread_position_in_grid]]) {
    if (tid == 0) {
        arguments[0] = 3u; // indexCount
        arguments[1] = 1u; // instanceCount
        arguments[2] = 0u; // indexStart
        arguments[3] = 0u; // baseVertex
        arguments[4] = 0u; // baseInstance (Metal's fifth word)
    }
}
"#;

/// The pipeline the indirect dispatch names. It reads nothing, so the encoded
/// dispatch needs no binding of its own.
const INDIRECT_DISPATCH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void c71b_indirect_probe(uint tid [[thread_position_in_grid]]) {
    (void)tid;
}
"#;

const VERTEX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct C71bOut {
    float4 position [[position]];
    float4 color;
};

vertex C71bOut c71b_vertex(uint vid [[vertex_id]],
                           device const float2* positions [[buffer(0)]]) {
    float2 p = positions[vid];
    C71bOut out;
    out.position = float4(p, 0.0, 1.0);
    out.color = float4(0.5, 0.5, 0.5, 1.0);
    return out;
}

fragment float4 c71b_fragment(C71bOut in [[stage_in]]) {
    return in.color;
}
"#;

/// Page-aligned host memory backing one `register_zerocopy` allocation.
struct PageBuffer {
    ptr: *mut u8,
    len: usize,
}

impl PageBuffer {
    fn new(page_size: usize, len: usize) -> Self {
        assert!(len != 0 && len.is_multiple_of(page_size));
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: the output pointer is a valid slot and the alignment/size are
        // the device page size and a multiple of it.
        let status = unsafe { posix_memalign(&mut ptr, page_size, len) };
        assert_eq!(status, 0, "posix_memalign failed with {status}");
        // SAFETY: `ptr` covers `len` writable bytes.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Self {
            ptr: ptr.cast::<u8>(),
            len,
        }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr
    }

    /// Writes three `float2` positions and three 32-bit indices.
    fn write_geometry(&self) {
        let positions: [[f32; 2]; 3] = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
        for (index, position) in positions.iter().enumerate() {
            // SAFETY: the first 24 bytes hold three float2 values and are
            // writable by the host before submission.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    position.as_ptr().cast::<u8>(),
                    self.ptr.add(index * 8),
                    8,
                );
            }
        }
        for (index, value) in [0u32, 1, 2].into_iter().enumerate() {
            // SAFETY: the index window at `INDEX_OFFSET` is 12 bytes and lies
            // inside the allocation.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    value.to_le_bytes().as_ptr(),
                    self.ptr.add(INDEX_OFFSET + index * 4),
                    4,
                );
            }
        }
    }
}

impl Drop for PageBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `posix_memalign` above and is freed once.
        unsafe { free(self.ptr.cast::<c_void>()) };
    }
}

unsafe extern "C" {
    fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
    fn free(ptr: *mut c_void);
}

fn register_buffer(transport: &DirectMetalTransport, buffer: &PageBuffer) -> VmBufferId {
    // SAFETY: `buffer` is page-aligned, page-multiple and outlives every
    // submission in the test.
    unsafe { transport.register_zerocopy(buffer.raw(), buffer.len) }
        .expect("zero-copy allocation should register")
}

fn color_target(allocation_id: u64) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: GENERATION,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: [0.0, 0.0, 0.0, 1.0],
    }
}

fn draw_state(pipeline: u64) -> Vec<CommandV3> {
    vec![
        CommandV3::SetGraphicsPipeline(PipelineRef {
            pipeline_id: pipeline,
        }),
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
        CommandV3::SetVertexBuffers(VertexBufferSet {
            start_slot: 0,
            buffers: vec![VertexBuffer {
                allocation_id: GEOMETRY,
                generation: GENERATION,
                offset: 0,
                stride: 8,
                length: 4096,
            }],
        }),
        CommandV3::SetIndexBuffer(IndexBufferBinding {
            allocation_id: GEOMETRY,
            generation: GENERATION,
            offset: INDEX_OFFSET as u64,
            length: 64,
            format: IndexFormat::Uint32,
        }),
    ]
}

/// Arms the recorder for one test, runs `body`, then disarms it and returns the
/// labels the executors installed on their encoders.
fn captured_labels(body: impl FnOnce()) -> Vec<String> {
    gpu_fault::reset_for_tests();
    gpu_fault::force_gate_for_tests(true);
    begin_encoder_label_capture();
    body();
    let labels = take_captured_encoder_labels();
    gpu_fault::force_gate_for_tests(false);
    labels
}

/// One v3 submission exercises the prepared compute `Pipeline`/`Dispatch`/
/// `DispatchIndirect` call sites and the indirect-render call site.
#[test]
#[ignore = "requires a Metal device: encodes real compute and render pipelines"]
fn prepared_compute_and_indirect_render_record_the_wire_pipeline() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let page_size = usize::try_from(transport.device_info().expect("device info").page_size)
        .expect("page size fits usize");
    let geometry = PageBuffer::new(page_size, page_size);
    geometry.write_geometry();
    let arguments = PageBuffer::new(page_size, page_size);
    // The kernel writes the argument record; the CPU leaves it zeroed.

    let geometry_id = register_buffer(&transport, &geometry);
    let arguments_id = register_buffer(&transport, &arguments);

    let compute = transport
        .compile_msl(ARGUMENTS_MSL, "c71b_write_indirect_args")
        .expect("argument-writing kernel should compile");
    let indirect = transport
        .compile_msl(INDIRECT_DISPATCH_MSL, "c71b_indirect_probe")
        .expect("indirect-dispatch kernel should compile");
    let graphics = transport
        .register_graphics_pipeline(
            VERTEX_MSL,
            "c71b_vertex",
            "c71b_fragment",
            PixelFormat::Rgba8Unorm,
        )
        .expect("graphics pipeline should compile");
    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("render target");
    let target_id = transport
        .register_render_target(&target)
        .expect("render target registers")
        .0;

    let mut allocations = HashMap::new();
    allocations.insert((GEOMETRY, GENERATION), geometry_id);
    allocations.insert((ARGUMENTS, GENERATION), arguments_id);
    allocations.insert((target_id, GENERATION), VmBufferId(target_id));

    let mut commands = vec![
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: compute.0,
        }),
        CommandV3::Dispatch1d(Dispatch1d {
            pipeline_id: compute.0,
            threads: 1,
            threads_per_group: 1,
            bindings: vec![BufferBinding {
                allocation_id: ARGUMENTS,
                generation: GENERATION,
                offset: 0,
                length: 4096,
            }],
        }),
        CommandV3::SetComputePipeline(PipelineRef {
            pipeline_id: indirect.0,
        }),
        CommandV3::ExecuteIndirectDispatch(ExecuteIndirectDispatch {
            pipeline_id: indirect.0,
            threads_per_group: [1, 1, 1],
            arguments: IndirectArguments {
                allocation_id: ARGUMENTS,
                generation: GENERATION,
                offset: 0,
                max_count: 1,
                count: None,
            },
        }),
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![color_target(target_id)],
            depth_stencil: None,
        }),
    ];
    commands.extend(draw_state(graphics.0));
    commands.push(CommandV3::ExecuteIndirectDrawIndexed(
        ExecuteIndirectDrawIndexed {
            arguments: IndirectArguments {
                allocation_id: ARGUMENTS,
                generation: GENERATION,
                offset: 0,
                max_count: 1,
                count: None,
            },
        },
    ));
    commands.push(CommandV3::EndRenderPass);

    let submission = SubmissionV3 {
        sequence: 1,
        list: None,
        commands,
    };
    let labels = captured_labels(|| {
        let reply = transport
            .submit_v3(&submission, &allocations)
            .expect("the prepared submission must execute");
        assert_eq!(
            reply.status,
            victory_metal::wire::ReplyStatus::Ok,
            "prepared submission status"
        );
        transport.wait_for_gpu().expect("the submission should complete");
    });

    let compute_label = format!("kind=compute pipe={}", compute.0);
    let indirect_label = format!("kind=compute pipe={}", indirect.0);
    let render_label = format!("kind=render pipe={}", graphics.0);
    assert!(
        labels.iter().any(|label| label.contains(&compute_label)),
        "the 1D compute dispatch did not name pipeline {}: {labels:?}",
        compute.0
    );
    assert!(
        labels.iter().any(|label| label.contains(&indirect_label)),
        "the indirect dispatch did not name pipeline {}: {labels:?}",
        indirect.0
    );
    assert!(
        labels.iter().any(|label| label.contains(&render_label)),
        "the indirect render pass did not name pipeline {}: {labels:?}",
        graphics.0
    );
    assert!(
        !labels.iter().any(|label| label.contains("pipe=?")),
        "every recorded encoder must name a real pipeline: {labels:?}"
    );

    transport
        .unregister_buffer(geometry_id)
        .expect("unregister the geometry page");
    transport
        .unregister_buffer(arguments_id)
        .expect("unregister the argument page");
    println!("c71b pipe wire v3: labels={labels:?}");
}

/// The legacy IPC batch encoder (`execute_compute_batch`) records the wire
/// pipeline id on its compute encoder too.
#[test]
#[ignore = "requires a Metal device: encodes a real compute pipeline"]
fn legacy_compute_batch_records_the_wire_pipeline() {
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let page_size = usize::try_from(transport.device_info().expect("device info").page_size)
        .expect("page size fits usize");
    let geometry = PageBuffer::new(page_size, page_size);
    geometry.write_geometry();
    let arguments = PageBuffer::new(page_size, page_size);
    let geometry_id = register_buffer(&transport, &geometry);
    let arguments_id = register_buffer(&transport, &arguments);

    let compute = transport
        .compile_msl(ARGUMENTS_MSL, "c71b_write_indirect_args")
        .expect("argument-writing kernel should compile");

    let mut allocations = HashMap::new();
    allocations.insert((GEOMETRY, GENERATION), geometry_id);
    allocations.insert((ARGUMENTS, GENERATION), arguments_id);

    let submission = Submission {
        sequence: 1,
        commands: vec![Command::Dispatch1d(Dispatch1d {
            pipeline_id: compute.0,
            threads: 1,
            threads_per_group: 1,
            bindings: vec![BufferBinding {
                allocation_id: ARGUMENTS,
                generation: GENERATION,
                offset: 0,
                length: 4096,
            }],
        })],
    };

    let labels = captured_labels(|| {
        let reply = transport
            .submit_batch(&submission, &allocations)
            .expect("the legacy compute batch must execute");
        assert_eq!(reply.status, victory_metal::wire::ReplyStatus::Ok);
    });

    let expected = format!("kind=compute pipe={}", compute.0);
    assert!(
        labels.iter().any(|label| label.contains(&expected)),
        "the legacy compute batch did not name pipeline {}: {labels:?}",
        compute.0
    );
    assert!(
        !labels.iter().any(|label| label.contains("pipe=?")),
        "the legacy compute encoder must name a real pipeline: {labels:?}"
    );

    transport
        .unregister_buffer(geometry_id)
        .expect("unregister the geometry page");
    transport
        .unregister_buffer(arguments_id)
        .expect("unregister the argument page");
    println!("c71b pipe wire legacy: labels={labels:?}");
}
