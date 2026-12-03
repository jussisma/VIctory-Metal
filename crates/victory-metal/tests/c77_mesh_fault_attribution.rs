//! C77 hardware proof that a mesh pipeline's GPU-fault label names its shader.
//!
//! The live fault this covers is `pass=0 kind=render pipe=13209 shader=?` from
//! `c76-armed7`: the encoder named the wire pipeline handle but no shader, and
//! the handle alone does not identify the entry point. The registration path
//! already knows the mesh entry name, so it records the same stable FNV-1a
//! identity the compute path uses (`shader_id`). The recorder resolves that
//! identity when a bind site can name only the handle.
//!
//! Two real-Metal cases:
//!
//! 1. A content-hashed mesh pipeline is compiled from this repository's own
//!    MSL, registered under a handle, and drawn through the live v3
//!    `BeginRenderPass`/`SetMeshPipeline`/`DispatchMesh` path. The encode trail
//!    must contain `pipe=<handle> shader=<shader_id(entry)>` with
//!    `kind=render`.
//! 2. An encoder bound to a handle with no registered shader must still read
//!    `shader=?`; the reserved unknown value is never printed as `0`.
//!
//! Both skip cleanly when no Metal device (or no Metal toolchain) is present.
//! Run serialised under the GPU lock:
//! ```text
//! export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
//! MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock --lock /tmp/victory-gpu.lock \
//!   --wait 2400 -- cargo test --locked --profile diag -p victory-metal \
//!   --target aarch64-apple-darwin --test c77_mesh_fault_attribution \
//!   -- --test-threads=1 --include-ignored --nocapture
//! ```
//!
//! Clean room: synthetic MSL defined here, no title binary, asset, name or path.

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::VmBufferId;
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::gpu_fault;
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::render::PixelFormat;
use victory_metal::wire::{DispatchMesh, ReplyStatus};
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, LoadOp, PipelineRef, StoreOp, SubmissionV3,
};

const EDGE: u32 = 16;
const GENERATION: u32 = 1;
const HANDLE: u64 = 0xC77;
const MESH_ENTRY: &str = "c77_mesh_entry";
const FRAGMENT_ENTRY: &str = "c77_fragment";

/// One triangle from one thread, plus a fragment stage that writes it.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct C77MeshOut {
    float4 position [[position]];
};

[[mesh]] void c77_mesh_entry(
        mesh<C77MeshOut, void, 3, 1, topology::triangle> out,
        uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0) {
        C77MeshOut v;
        v.position = float4(-0.5, -0.5, 0.5, 1.0);
        out.set_vertex(0, v);
        v.position = float4(0.5, -0.5, 0.5, 1.0);
        out.set_vertex(1, v);
        v.position = float4(0.0, 0.5, 0.5, 1.0);
        out.set_vertex(2, v);
        out.set_index(0, 0);
        out.set_index(1, 1);
        out.set_index(2, 2);
        out.set_primitive_count(1);
    }
}

fragment float4 c77_fragment() {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Option<Self> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path =
            std::env::temp_dir().join(format!("victory-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).ok()?;
        Some(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

/// Compiles [`MSL`] into a real `.metallib`; `None` when the toolchain is
/// absent, so the test skips instead of failing the host.
fn compile_metallib(dir: &Path) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join("c77_mesh.metal");
    let air = dir.join("c77_mesh.air");
    let library = dir.join("c77_mesh.metallib");
    fs::write(&source, MSL).ok()?;

    let compiled = Command::new(metal)
        .args(["-c"])
        .arg(&source)
        .args(["-o"])
        .arg(&air)
        .output()
        .ok()?;
    if !compiled.status.success() {
        return None;
    }
    let linked = Command::new(metallib)
        .arg(&air)
        .args(["-o"])
        .arg(&library)
        .output()
        .ok()?;
    if !linked.status.success() {
        return None;
    }
    fs::read(&library).ok()
}

fn color_attachment(allocation_id: u64) -> ColorAttachment {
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

/// Registration-to-label seam: a real mesh pipeline registered with the live
/// content-hashed path must yield a render encoder label naming its entry hash.
#[test]
#[ignore = "requires a Metal device and the Metal toolchain: compiles and draws a mesh pipeline"]
fn registered_mesh_pipeline_names_its_entry_hash_in_the_encoder_trail() {
    gpu_fault::reset_for_tests();
    gpu_fault::force_gate_for_tests(true);
    let Some(transport) = DirectMetalTransport::new().ok() else {
        eprintln!("SKIP: no Metal device");
        gpu_fault::force_gate_for_tests(false);
        return;
    };
    let Some(dir) = TempDir::new("c77-mesh-fault") else {
        eprintln!("SKIP: no temporary directory");
        gpu_fault::force_gate_for_tests(false);
        return;
    };
    let Some(metallib) = compile_metallib(dir.path()) else {
        eprintln!("SKIP: no Metal toolchain");
        gpu_fault::force_gate_for_tests(false);
        return;
    };

    let state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some(FRAGMENT_ENTRY.to_string()),
        object_entry: None,
        mesh_threadgroup: [1, 1, 1],
        object_threadgroup: [1, 1, 1],
        ..Default::default()
    }
    .encode(PipelineStage::Mesh);

    transport
        .register_content_hashed_mesh_pipeline(
            HANDLE,
            &metallib,
            MESH_ENTRY,
            &state,
            PipelineAbi::mesh(None, None, None),
        )
        .expect("the content-hashed mesh pipeline should register");

    let target = transport
        .create_render_target_2d(EDGE, EDGE, PixelFormat::Rgba8Unorm)
        .expect("the colour target is created");
    let target_id = transport
        .register_render_target(&target)
        .expect("the colour target registers")
        .0;
    let allocations: HashMap<(u64, u32), VmBufferId> = [(target_id, GENERATION)]
        .into_iter()
        .map(|(id, generation)| ((id, generation), VmBufferId(id)))
        .collect();

    let reply = transport
        .submit_v3(
            &SubmissionV3 {
                sequence: 1,
                list: None,
                commands: vec![
                    CommandV3::BeginRenderPass(BeginRenderPass {
                        colors: vec![color_attachment(target_id)],
                        depth_stencil: None,
                    }),
                    CommandV3::SetMeshPipeline(PipelineRef {
                        pipeline_id: HANDLE,
                    }),
                    CommandV3::DispatchMesh(DispatchMesh {
                        pipeline_id: HANDLE,
                        group_counts: [1, 1, 1],
                        bindings: Vec::new(),
                    }),
                    CommandV3::EndRenderPass,
                ],
            },
            &allocations,
        )
        .expect("the v3 mesh submission executes");
    assert_eq!(
        reply.status,
        ReplyStatus::Ok,
        "the v3 mesh submission failed: {:?}",
        reply.status
    );

    let expected = format!("shader={:016x}", gpu_fault::shader_id(MESH_ENTRY));
    let handle = format!("pipe={HANDLE}");
    let labels = gpu_fault::trail_labels_for_tests();
    let named = labels
        .iter()
        .find(|label| label.contains("kind=render") && label.contains(&handle));
    let Some(label) = named else {
        panic!("no render encoder trail row named {handle}: {labels:?}");
    };
    assert!(
        label.contains(&expected),
        "the render encoder row did not name the registered mesh entry hash: {label:?}"
    );
    assert!(
        !label.contains("shader=?"),
        "a registered mesh pipeline must not render as an unknown shader: {label:?}"
    );
    println!("c77 mesh attribution: label={label:?} expected={expected}");

    gpu_fault::force_gate_for_tests(false);
}

/// Regression: an encoder whose handle has no registered shader still prints
/// the explicit unknown identity, never the reserved `0`.
#[test]
#[ignore = "requires a Metal device: creates a real compute pipeline"]
fn unknown_shader_still_renders_a_question_mark() {
    gpu_fault::reset_for_tests();
    gpu_fault::force_gate_for_tests(true);
    let Some(probe) = gpu_fault::run_pipeline_attribution_probe(0xC77_FFFF, None) else {
        eprintln!("SKIP: no Metal device");
        gpu_fault::force_gate_for_tests(false);
        return;
    };
    gpu_fault::force_gate_for_tests(false);

    assert_eq!(
        probe.status, 4,
        "the probe command buffer did not complete: status={}",
        probe.status
    );
    assert!(
        probe.encoder_label.contains("shader=?"),
        "an unregistered shader must render as `?`: {:?}",
        probe.encoder_label
    );
    assert!(
        !probe.encoder_label.contains("shader=0"),
        "the reserved unknown value must never be printed as `0`: {:?}",
        probe.encoder_label
    );
    println!(
        "c77 unknown attribution: live_label={:?}",
        probe.encoder_label
    );
}
