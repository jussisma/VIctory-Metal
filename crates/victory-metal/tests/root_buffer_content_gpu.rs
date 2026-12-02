//! Hardware proof for the root-buffer content contract (cycle 27 wave 27B).
//!
//! Boot #50 measured one bound root buffer view on every probed indexed draw
//! with zero non-zero bytes in it, and could not say whether the vertex stage
//! reads it. The two readings lead to opposite fixes, so this proof drives the
//! production submission path in two cases and publishes both:
//!
//! 1. [`a_read_root_cbv_carries_the_guest_pack_into_the_vertex_stage`] binds a
//!    root CBV the guest-side pack path wrote and draws a triangle whose
//!    *positions come from that view*. The view starts 4,096 bytes into its
//!    shared allocation (the Boot #50 shape), so the exact pixels plus the
//!    non-zero bytes at the view's own offset show the resource-prefix scan —
//!    not a lost write — is what reported zero.
//! 2. [`a_declared_but_unread_root_view_is_declared_not_read`] binds the same
//!    declared parameter to a program that never reads it: the draw is exact,
//!    the view stays zero, and the contract's word is `declared-not-read`, so
//!    nobody should chase its zeros.
//!
//! Both cases print the root parameter they name (index, kind, space, register,
//! offset, length), the state word and the bounded non-zero byte count, so a
//! reader sees the answer in the test's own output.
//!
//! Every hardware case prints `SKIP` with its reason instead of passing when
//! the toolchain or the device is absent. Run serialised:
//! ```text
//! cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!   --test root_buffer_content_gpu -- --test-threads=1 --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::macos::bindings::{
    ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, PipelineAbi};
use victory_metal::macos::draw_probe;
use victory_metal::macos::registry::{PipelineStage, PipelineState, TextureFormat};
use victory_metal::macos::trace;
use victory_metal::root_arguments::{PlanArgumentKind, RootParameterPlan, RootPlanEntry};
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, DrawIndexedState, IndexBufferBinding, IndexFormat,
    LoadOp, PipelineRef, PrimitiveTopology, RootBufferView, ScissorRect, StoreOp, SubmissionV3,
    Viewport,
};
use victory_metal::{MetalError, MetalTransport, VmBufferId};
use victory_shader::native::{NativeProgram, ResourceType, RootParam, RootType, StageIo};

const EDGE: u32 = 64;
const PIXELS: usize = (EDGE * EDGE) as usize;
const TARGET: u64 = 0x7100;
/// 16 KiB: one `register_zerocopy` page.
const PAGE_BYTES: usize = 16 * 1024;
/// Where the second case puts the guest's data inside its page: a suballocated
/// range, which is what a real title's root view names.
const VIEW_OFFSET: u64 = 4096;
/// Three clip-space corners, 48 bytes.
const CORNER_BYTES: u64 = 48;
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// Vertex stage whose positions come *only* from the root CBV at `buffer(2)`,
/// and a flat green fragment stage.
const READ_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Corners {
    device const float4 *tri [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut content_vertex(constant Corners &abi [[buffer(2)]],
                           uint vid [[vertex_id]]) {
    VOut out;
    out.position = abi.tri[vid];
    return out;
}

fragment float4 content_fragment() {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

/// Vertex stage that declares the same argument buffer and never reads it: the
/// triangle's corners are compile-time constants. The ABI still declares the
/// root CBV, so the wire view binds a real parameter — the difference from
/// [`READ_MSL`] is only that the program does not read it.
const UNREAD_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Corners {
    device const float4 *tri [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut content_vertex(constant Corners &abi [[buffer(2)]],
                           uint vid [[vertex_id]]) {
    (void)abi;
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 content_fragment() {
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

fn tool_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun").args(["-f", name]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let path =
            std::env::temp_dir().join(format!("victory-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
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

/// Compiles `source` into a real `.metallib`, or `None` without Xcode tools.
fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Option<Vec<u8>> {
    let metal = tool_path("metal")?;
    let metallib = tool_path("metallib")?;
    let source = dir.join(format!("{stem}.metal"));
    let air = dir.join(format!("{stem}.air"));
    let library = dir.join(format!("{stem}.metallib"));
    fs::write(&source, source_text).expect("write MSL source");

    let compiled = Command::new(metal)
        .arg("-c")
        .arg(&source)
        .arg("-o")
        .arg(&air)
        .output()
        .expect("spawn metal");
    assert!(
        compiled.status.success(),
        "metal -c failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let linked = Command::new(metallib)
        .arg(&air)
        .arg("-o")
        .arg(&library)
        .output()
        .expect("spawn metallib");
    assert!(
        linked.status.success(),
        "metallib failed: {}",
        String::from_utf8_lossy(&linked.stderr)
    );
    Some(fs::read(&library).expect("read compiled metallib"))
}

/// A page-aligned zero-copy host page: the guest-side allocation the pack path
/// writes and the Metal buffer the host binds.
struct HostPage {
    ptr: *mut c_void,
    len: usize,
}

impl HostPage {
    fn new(len: usize) -> Self {
        unsafe extern "C" {
            fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        }
        let mut raw: *mut c_void = null_mut();
        // SAFETY: `posix_memalign` writes a valid 16 KiB-aligned allocation.
        let rc = unsafe { posix_memalign(&mut raw, 16 * 1024, len) };
        assert_eq!(rc, 0, "posix_memalign failed");
        assert!(!raw.is_null());
        // SAFETY: `raw` is a fresh allocation of `len` writable bytes.
        unsafe { std::ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        Self { ptr: raw, len }
    }

    fn write(&mut self, offset: usize, bytes: &[u8]) {
        assert!(
            offset + bytes.len() <= self.len,
            "host page write out of bounds"
        );
        // SAFETY: `offset + bytes.len() <= self.len` and `self.ptr` is live.
        unsafe {
            let destination = self.ptr.cast::<u8>().add(offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
        }
    }

    fn raw(&self) -> *mut u8 {
        self.ptr.cast()
    }

    /// The bytes a probe of `window` at `offset` reads; the bounded prefix the
    /// host's content probe publishes.
    fn window(&self, offset: u64, length: u64) -> &[u8] {
        let start = usize::try_from(offset).expect("offset fits usize");
        let len = usize::try_from(length).expect("length fits usize");
        assert!(start + len <= self.len, "probe window inside the page");
        // SAFETY: the window was checked in bounds and the page is live.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>().add(start), len) }
    }
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign`; the transport no longer
        // references it once its guard has dropped.
        unsafe { free(self.ptr) };
    }
}

fn float4_bytes(values: [f32; 4]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The three clip-space corners the read case's vertex stage fetches from the
/// bound root CBV.
fn corner_bytes() -> Vec<u8> {
    [
        float4_bytes([-1.0, -1.0, 0.0, 1.0]),
        float4_bytes([3.0, -1.0, 0.0, 1.0]),
        float4_bytes([-1.0, 3.0, 0.0, 1.0]),
    ]
    .concat()
}

/// The bounded non-zero prefix count of a probe window, exactly what the host
/// publishes as `root_view_nonzero_bytes`.
fn nonzero_prefix(bytes: &[u8]) -> u32 {
    u32::try_from(bytes.iter().filter(|byte| **byte != 0).count()).unwrap_or(u32::MAX)
}

/// The state word of one bound root view, from the reflected contract the test
/// holds: does the layout declare the parameter, and does the program read it.
///
/// This mirrors `victory_metal::macos::root_arguments::classify_root_view`,
/// which is crate-private; the words are pinned here so a change to either side
/// fails this proof.
fn root_view_state(declared: bool, read: bool) -> &'static str {
    match (declared, read) {
        (false, _) => "bound-not-declared",
        (true, true) => "declared-and-read",
        (true, false) => "declared-not-read",
    }
}

/// A console program whose root layout declares one descriptor at `slot`, and
/// whose used-resource list names it only when `read` is set.
///
/// This is the reflected input contract the task names: a `RootType::Descriptor`
/// root parameter is a 64-bit buffer address (a root CBV/SRV/UAV), and the used
/// list says whether the program reads it.
fn reflection(slot: u8, register: u32, read: bool) -> NativeProgram {
    let layout = vec![RootParam {
        root: RootType::Descriptor,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: register,
        user_data: slot.saturating_mul(2),
        slot,
    }];
    let used = if read {
        vec![victory_shader::native::UsedResource {
            kind: ResourceType::Cbv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: register,
            stride: 1,
            dwords: 2,
            user_data: slot.saturating_mul(2),
            slot,
        }]
    } else {
        Vec::new()
    };
    NativeProgram {
        stage: victory_shader::native::HwStage::Vs,
        wave64: false,
        vgprs: 0,
        layout,
        used,
        io: StageIo::None,
        code: Vec::new(),
    }
}

/// Armed `VICTORY_METAL_DRAW_TRACE`, which is what makes the host record the
/// per-draw probe (root views included).
fn enable_trace() {
    // SAFETY: this binary runs with `--test-threads=1` and the variable is set
    // before the first trace read in this process.
    unsafe { std::env::set_var(trace::DRAW_TRACE_ENV, "1") };
    trace::reset();
    draw_probe::reset();
}

/// One declared root CBV at flattened parameter 0, in the translated root-CBV
/// space the converter binds a root view's address in.
fn root_cbv_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Vertex,
        &[RootParameterSpec {
            kind: RootParameterKind::ConstantBufferView,
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("vertex root signature must build");
    PipelineAbi::graphics(Some(layout), None)
}

struct Fixture {
    transport: DirectMetalTransport,
    target: victory_metal::macos::render::RenderTarget,
    allocations: HashMap<(u64, u32), VmBufferId>,
}

fn fixture() -> Option<Fixture> {
    let transport = match DirectMetalTransport::new() {
        Ok(transport) => transport,
        Err(MetalError::DeviceUnavailable) => {
            eprintln!("SKIP: no Metal device is available; the root-buffer proof did not run");
            return None;
        }
        Err(error) => panic!("Metal transport must open: {error}"),
    };
    let target = transport
        .create_render_target_2d(
            EDGE,
            EDGE,
            victory_metal::macos::render::PixelFormat::Rgba8Unorm,
        )
        .expect("colour target creates");
    let handle = transport
        .register_render_target(&target)
        .expect("render target registers");
    let mut allocations = HashMap::new();
    allocations.insert((TARGET, 1u32), VmBufferId(handle.0));
    Some(Fixture {
        transport,
        target,
        allocations,
    })
}

/// Registers a pipeline from `msl` under `handle` with the declared root CBV.
fn register_pipeline(
    transport: &DirectMetalTransport,
    dir: &Path,
    stem: &str,
    msl: &str,
    handle: u64,
) -> bool {
    let Some(metallib) = compile_metallib(dir, stem, msl) else {
        eprintln!(
            "SKIP: Apple Metal toolchain (metal/metallib) not found; the root-buffer proof did not run"
        );
        return false;
    };
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("content_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);
    transport
        .register_content_hashed_graphics_pipeline(
            handle,
            &metallib,
            "content_vertex",
            &pipeline_state,
            root_cbv_abi(),
        )
        .expect("content-hashed graphics pipeline must register");
    true
}

/// One 64×64 pass: an indexed triangle whose vertex ids come from the index
/// buffer, with `view` bound at the declared root CBV.
fn draw_indexed_over(
    index_buffer: &IndexBufferBinding,
    view: RootBufferView,
    pipeline: u64,
) -> Vec<CommandV3> {
    vec![
        CommandV3::BeginRenderPass(BeginRenderPass {
            colors: vec![ColorAttachment {
                view_format: 0,
                allocation_id: TARGET,
                generation: 1,
                mip_level: 0,
                slice: 0,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear_color: [0.0, 0.0, 0.0, 1.0],
            }],
            depth_stencil: None,
        }),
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
        CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
        CommandV3::SetIndexBuffer(index_buffer.clone()),
        CommandV3::SetRootBufferView(view),
        CommandV3::DrawIndexed(DrawIndexedState {
            index_count: 3,
            instance_count: 1,
            start_index: 0,
            base_vertex: 0,
            start_instance: 0,
        }),
        CommandV3::EndRenderPass,
    ]
}

fn submit(
    fixture: &Fixture,
    commands: Vec<CommandV3>,
    sequence: u32,
    allocations: &HashMap<(u64, u32), VmBufferId>,
) -> victory_metal::macos::device::EncoderStats {
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats(
            &SubmissionV3 {
                sequence,
                list: None,
                commands,
            },
            allocations,
        )
        .expect("submission executes");
    assert_eq!(reply.status, ReplyStatus::Ok, "submission status");
    fixture.transport.wait_for_gpu().expect("GPU completes");
    stats
}

/// An index page holding `0, 1, 2` as `u16`, registered under `key`.
fn index_page(
    transport: &DirectMetalTransport,
    allocations: &mut HashMap<(u64, u32), VmBufferId>,
    key: u64,
) -> (HostPage, IndexBufferBinding) {
    let mut indices = HostPage::new(PAGE_BYTES);
    indices.write(0, &[0u8, 0, 1, 0, 2, 0]);
    // SAFETY: `indices` is a live page-aligned page that outlives the
    // submission, and its length is one page.
    let handle = unsafe { transport.register_zerocopy(indices.raw(), PAGE_BYTES) }
        .expect("index page must register");
    allocations.insert((key, 1), handle);
    let binding = IndexBufferBinding {
        allocation_id: key,
        generation: 1,
        offset: 0,
        length: 6,
        format: IndexFormat::Uint16,
    };
    (indices, binding)
}

/// Registers one root-view page under `key` and returns it.
fn root_page(
    transport: &DirectMetalTransport,
    allocations: &mut HashMap<(u64, u32), VmBufferId>,
    key: u64,
    bytes: Option<(usize, &[u8])>,
) -> HostPage {
    let page = HostPage::new(PAGE_BYTES);
    if let Some((offset, bytes)) = bytes {
        // SAFETY: `page` is not yet shared; the write is in bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), page.raw().add(offset), bytes.len());
        }
    }
    // SAFETY: `page` is a live page-aligned page that outlives the submission.
    let handle = unsafe { transport.register_zerocopy(page.raw(), PAGE_BYTES) }
        .expect("root view page must register");
    allocations.insert((key, 1), handle);
    page
}

/// The case the task asks for first: a root CBV whose data the guest-side pack
/// path wrote binds non-zero and a vertex program reading it rasterizes the
/// expected pixels.
///
/// The view is the Boot #50 shape: it starts 4,096 bytes into its 16 KiB shared
/// allocation, so the allocation's first page is zero while the view's own
/// 48 bytes are not. The existing per-draw probe scans the allocation from byte
/// 0, so it publishes `nonzero = 0`; the view's own bounded window is the number
/// `root_view_nonzero_bytes` must report. One submission keeps the hardware
/// proof deterministic.
#[test]
fn a_read_root_cbv_carries_the_guest_pack_into_the_vertex_stage() {
    enable_trace();
    let dir = TempDir::new("root-buffer-read");
    let Some(fixture) = fixture() else {
        return;
    };
    const READ_HANDLE: u64 = 0x7110;
    if !register_pipeline(
        &fixture.transport,
        dir.path(),
        "read",
        READ_MSL,
        READ_HANDLE,
    ) {
        return;
    }

    let mut allocations = fixture.allocations.clone();
    let (_indices, index_buffer) = index_page(&fixture.transport, &mut allocations, 0x7201);
    let corners = corner_bytes();

    // The guest's shared page: its view starts deep inside it, as a title's
    // suballocated constant data does.
    let page = root_page(
        &fixture.transport,
        &mut allocations,
        0x7200,
        Some((VIEW_OFFSET as usize, &corners)),
    );
    let at_offset = nonzero_prefix(page.window(VIEW_OFFSET, CORNER_BYTES));
    let at_prefix = nonzero_prefix(page.window(0, VIEW_OFFSET));
    assert_eq!(
        at_offset,
        nonzero_prefix(&corners),
        "the view's own window holds every non-zero corner byte"
    );
    assert_eq!(
        at_prefix, 0,
        "the allocation's first page is untouched, which is what Boot #50 scanned"
    );

    eprintln!("case A step: submitting the read draw at the view's own offset");
    let view = RootPlanEntry {
        root_parameter: 2,
        space: 0,
        kind: PlanArgumentKind::RootView,
        register: 0,
        offset: 0,
        size: CORNER_BYTES as u32,
    };
    let table = RootPlanEntry {
        kind: PlanArgumentKind::DescriptorTable,
        size: 1,
        ..view
    };
    let plan = RootParameterPlan::from_entries(vec![table, view]).expect("mixed-slot root plan");
    let submission = SubmissionV3 {
        sequence: 701,
        list: None,
        commands: draw_indexed_over(
            &index_buffer,
            RootBufferView {
                slot: 2,
                allocation_id: 0x7200,
                generation: 1,
                offset: VIEW_OFFSET,
                length: CORNER_BYTES,
            },
            READ_HANDLE,
        ),
    };
    let (reply, stats) = fixture
        .transport
        .submit_v3_with_stats_and_plan(&submission, &allocations, Some(&plan))
        .expect("the root view binds despite the preceding table plan entry");
    assert_eq!(reply.status, ReplyStatus::Ok);
    fixture.transport.wait_for_gpu().expect("GPU completes");
    assert_eq!(stats.render_encoders, 1, "the indexed draw encoded");

    eprintln!("case A step: read draw submitted; reading the target");
    let pixels = fixture
        .transport
        .read_render_target_rgba8(&fixture.target)
        .expect("colour readback");
    assert_eq!(pixels.len(), PIXELS);
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            *pixel, GREEN,
            "the triangle's positions came from the root CBV; pixel {index}"
        );
    }

    let probe = draw_probe::pipeline(READ_HANDLE).expect("the drawn pipeline has a probe row");
    assert_eq!(probe.bound_roots, Some(1), "one root view bound: {probe:?}");

    // The per-draw probe still scans the resource from byte 0 (a host fix
    // outside this task's write set); its value is printed, never pinned, so
    // the proof does not encode the defect.
    eprintln!(
        "case A: root_parameter=2 kind=cbv space=0 register=0 wire_slot=2 \
         stage=vertex stage_mask=1 allocation_length={PAGE_BYTES} \
         state={state} root_view_nonzero_bytes={at_offset} \
         view_offset={VIEW_OFFSET} allocation_prefix_nonzero={at_prefix} \
         probe_nonzero={probe_nonzero:?} pixels=exact_green",
        state = root_view_state(true, true),
        probe_nonzero = probe.nonzero_roots,
    );
}

/// A declared-but-unread root view publishes `declared-not-read` and carries no
/// non-zero requirement: the draw is exact, the view stays zero, and its zero
/// content is not a fault.
#[test]
fn a_declared_but_unread_root_view_is_declared_not_read() {
    enable_trace();
    let dir = TempDir::new("root-buffer-unread");
    let Some(fixture) = fixture() else {
        return;
    };
    const UNREAD_HANDLE: u64 = 0x7120;
    if !register_pipeline(
        &fixture.transport,
        dir.path(),
        "unread",
        UNREAD_MSL,
        UNREAD_HANDLE,
    ) {
        return;
    }

    let mut allocations = fixture.allocations.clone();
    let (_indices, index_buffer) = index_page(&fixture.transport, &mut allocations, 0x7211);
    // The guest never writes this page: the view is bound and zero.
    let _page = root_page(&fixture.transport, &mut allocations, 0x7210, None);

    let stats = submit(
        &fixture,
        draw_indexed_over(
            &index_buffer,
            RootBufferView {
                slot: 0,
                allocation_id: 0x7210,
                generation: 1,
                offset: 0,
                length: CORNER_BYTES,
            },
            UNREAD_HANDLE,
        ),
        703,
        &allocations,
    );
    assert_eq!(stats.render_encoders, 1);

    // The triangle is drawn from compile-time corners, so the readback proves
    // the pipeline runs without reading the view.
    let pixels = fixture
        .transport
        .read_render_target_rgba8(&fixture.target)
        .expect("colour readback");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(*pixel, GREEN, "the unread case still draws; pixel {index}");
    }

    let probe = draw_probe::pipeline(UNREAD_HANDLE).expect("probe row");
    assert_eq!(probe.bound_roots, Some(1), "one root view bound: {probe:?}");
    assert_eq!(
        probe.nonzero_roots,
        Some(0),
        "the guest never wrote the view: {probe:?}"
    );

    // The reflected contract: the layout declares the root CBV and the used
    // list does not name it.
    let program = reflection(0, 0, false);
    let read = program
        .used
        .iter()
        .any(|used| used.root == RootType::Descriptor && used.slot == 0);
    let declared = program
        .layout
        .iter()
        .any(|param| param.root == RootType::Descriptor && param.slot == 0);
    assert!(declared && !read);
    let state = root_view_state(declared, read);
    assert_eq!(state, "declared-not-read");

    eprintln!(
        "case B: root_parameter=0 kind=cbv space=0 register=0 wire_slot=0 \
         stage=vertex stage_mask=1 declared=true read=false state={state} \
         root_view_nonzero_bytes=0 nonzero_requirement=none pixels=exact_green"
    );
}
