//! Hardware proof for a converted multi-entry SRV **texture** table plus a
//! sampler table on Apple Silicon.
//!
//! This is the path the Cycle 07 wire extension unlocks: a v3 descriptor-table
//! entry can name a registered texture (transport kind 8) or a registered
//! sampler handle, instead of only a buffer range. One submission:
//!
//! * pitched-upload copies two DIFFERENT 4x4 RGBA8 images into two registered
//!   textures;
//! * a count==2 SRV texture table and a count==1 sampler table are bound through
//!   the reflected argument-buffer ABI;
//! * one fragment draw samples both table entries with the table sampler and
//!   writes a colour derived from every sampled component, so a wrong entry
//!   index or a wrong texture produces different exact pixels.
//!
//! A second submission binds an unregistered texture handle and asserts the
//! host refuses it with `UnknownHandle` before any command buffer exists.
//!
//! Run serialised with the GPU lock:
//! ```text
//! sh -c 'while ! mkdir /tmp/victory-gpu.lock 2>/dev/null; do sleep 5; done;
//!        trap "rmdir /tmp/victory-gpu.lock" EXIT;
//!        export PATH="/opt/homebrew/opt/rustup/bin:$PATH";
//!        cargo test --locked -p victory-metal --target aarch64-apple-darwin \
//!          --test srv_texture_table_gpu -- --test-threads=1 --nocapture'
//! ```

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::null_mut;
use std::time::{SystemTime, UNIX_EPOCH};

use victory_metal::MetalTransport;
use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    DescriptorTableKind, ReflectedStage, RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::device::{DirectMetalTransport, EncoderStats, PipelineAbi, SamplerDesc};
use victory_metal::macos::present::SurfaceImage;
use victory_metal::macos::registry::{
    PipelineStage, PipelineState, TextureDesc, TextureDimension, TextureFormat, TextureUsage,
};
use victory_metal::macos::render::RenderTarget;
use victory_metal::wire::ReplyStatus;
use victory_metal::wire_v3::{
    BeginRenderPass, ColorAttachment, CommandV3, CopyBufferToTexture, DescriptorHeapRefV3,
    DescriptorHeapsV3, DescriptorKind, DescriptorTableEntryV3, DescriptorTableV3, DrawState,
    LoadOp, PipelineRef, Present, PrimitiveTopology, ScissorRect, StoreOp, SubmissionV3, Viewport,
};

const EDGE: u32 = 16;
const PIXELS: usize = (EDGE * EDGE) as usize;
const TEXTURE_EDGE: u32 = 4;
const ROW_PITCH: usize = 256;
const PAGE_BYTES: usize = 16 * 1024;

const TARGET: u64 = 0x2000;
const TEXTURE0: u64 = 0x3000;
const TEXTURE1: u64 = 0x3001;
const SAMPLER: u64 = 0x4000;
const UNKNOWN_TEXTURE: u64 = 0xdead_beef;

const ALLOC_TARGET: u64 = 1;
const ALLOC_TEXTURE0: u64 = 2;
const ALLOC_TEXTURE1: u64 = 3;
const ALLOC_UPLOAD: u64 = 4;

/// Exact RGBA8 upload colours: distinct per table entry.
const COLOR0: [u8; 4] = [10, 20, 30, 255];
const COLOR1: [u8; 4] = [40, 50, 60, 255];

/// `a.r`, `b.g`, `a.b + b.r`, so both entries contribute and an index swap or
/// a missing second handle cannot pass.
const TARGET_RGBA: [u8; 4] = [10, 50, 70, 255];

/// Hand-written stand-in for the converter's per-table argument buffer.
///
/// `TextureDescriptor` is the converter's 24-byte `{texture, texture, i64}`
/// descriptor: the host writes the `gpuResourceID` into both handle slots. The
/// second entry reads `duplicate`, so a host that wrote only the first slot
/// would fail. `SamplerDescriptor` is `{sampler, 0, 0}` and is read by the same
/// fragment through the sampler table.
const SRV_TABLE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float> primary;
    texture2d<float> duplicate;
    long reserved;
};

struct SamplerDescriptor {
    sampler state;
    long reserved0;
    long reserved1;
};

struct TableAbi {
    device TextureDescriptor *textures [[id(0)]];
    device SamplerDescriptor *samplers [[id(1)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut srv_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 srv_fragment(constant TableAbi &abi [[buffer(2)]]) {
    float4 a = abi.textures[0].primary.sample(abi.samplers[0].state, float2(0.5, 0.5));
    float4 b = abi.textures[1].duplicate.sample(abi.samplers[0].state, float2(0.5, 0.5));
    return float4(a.r, b.g, a.b + b.r, 1.0);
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

/// Compiles `source` into a real `.metallib`.
///
/// The proof fails loudly when the Metal toolchain is missing: a skipped
/// hardware proof is not evidence.
fn compile_metallib(dir: &Path, stem: &str, source_text: &str) -> Vec<u8> {
    let metal = tool_path("metal").expect("the Metal toolchain (metal) must be installed");
    let metallib = tool_path("metallib").expect("the Metal toolchain (metallib) must be installed");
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
    fs::read(&library).expect("read compiled metallib")
}

fn rgba8_desc(width: u32, height: u32, usage: TextureUsage, label: &str) -> TextureDesc {
    TextureDesc {
        width,
        height,
        depth: 1,
        mip_levels: 1,
        sample_count: 1,
        array_layers: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage,
        label: Some(label.to_string()),
    }
}

/// The reflected ABI: SRV texture table then sampler table, in root-parameter
/// order (`set` is the parameter index, as the guest records it).
fn texture_table_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Sampler),
                size: 8,
                register: 0,
                space: 0,
            },
        ],
    )
    .expect("fragment root signature must build");
    PipelineAbi::graphics(None, Some(layout))
}

fn color_attachment(allocation_id: u64, clear: [f64; 4]) -> ColorAttachment {
    ColorAttachment {
        view_format: 0,
        allocation_id,
        generation: 1,
        mip_level: 0,
        slice: 0,
        load: LoadOp::Clear,
        store: StoreOp::Store,
        clear_color: clear,
    }
}

fn full_viewport() -> Viewport {
    Viewport {
        x: 0.0,
        y: 0.0,
        width: f64::from(EDGE),
        height: f64::from(EDGE),
        near: 0.0,
        far: 1.0,
    }
}

fn full_scissor() -> ScissorRect {
    ScissorRect {
        x: 0,
        y: 0,
        width: EDGE,
        height: EDGE,
    }
}

/// A page-aligned zero-copy host page.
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
}

impl Drop for HostPage {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn free(ptr: *mut c_void);
        }
        // SAFETY: `self.ptr` came from `posix_memalign` and is no longer
        // registered with the transport when this guard drops.
        unsafe { free(self.ptr) };
    }
}

fn assert_uniform(pixels: &[[u8; 4]], expected: [u8; 4], label: &str) {
    assert_eq!(pixels.len(), PIXELS, "{label} pixel count");
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(*pixel, expected, "{label} pixel {index}");
    }
}

fn copy_to_texture(allocation_id: u64, destination_allocation_id: u64, offset: u64) -> CommandV3 {
    CommandV3::CopyBufferToTexture(CopyBufferToTexture {
        allocation_id,
        generation: 1,
        destination_allocation_id,
        destination_generation: 1,
        offset,
        bytes_per_row: ROW_PITCH as u32,
        bytes_per_image: 0,
        extent: [TEXTURE_EDGE, TEXTURE_EDGE, 1],
        mip_level: 0,
        slice: 0,
        origin: [0, 0, 0],
    })
}

/// Exact texel proof through a count==2 SRV texture table and a sampler table.
#[test]
fn srv_texture_table_samples_both_entries_exactly() {
    let dir = TempDir::new("srv-texture-table");
    let metallib = compile_metallib(dir.path(), "srv_table", SRV_TABLE_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");

    for (handle, label) in [
        (TEXTURE0, "texture0"),
        (TEXTURE1, "texture1"),
        (TARGET, "target"),
    ] {
        transport
            .register_registry_texture(
                handle,
                rgba8_desc(
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    TextureUsage::color_attachment(),
                    label,
                ),
            )
            .expect("registry texture must create");
    }
    transport
        .register_sampler(SAMPLER, SamplerDesc::nearest_clamp())
        .expect("sampler must register");

    // Two pitched 4x4 images, one page apart. Every texel of an image has the
    // same colour; the pitch gap is poison so a tight-pitch copy is visible.
    let mut upload = HostPage::new(PAGE_BYTES);
    let poison = [0xaau8; PAGE_BYTES];
    upload.write(0, &poison);
    for (slot, color) in [COLOR0, COLOR1].into_iter().enumerate() {
        let image = slot * PAGE_BYTES / 2;
        for row in 0..TEXTURE_EDGE as usize {
            for column in 0..TEXTURE_EDGE as usize {
                upload.write(image + row * ROW_PITCH + column * 4, &color);
            }
        }
    }
    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives the
    // synchronous submission and is unregistered before it drops.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_TEXTURE1, 1), VmBufferId(TEXTURE1));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);

    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("srv_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);

    const HANDLE: u64 = 0x5000;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "srv_vertex",
            &pipeline_state,
            texture_table_abi(),
        )
        .expect("content-hashed graphics pipeline must register");

    let texture_table = DescriptorTableV3 {
        set: 0,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![
            DescriptorTableEntryV3::Texture(TEXTURE0),
            DescriptorTableEntryV3::Texture(TEXTURE1),
        ],
    };
    let sampler_table = DescriptorTableV3 {
        set: 1,
        base_register: 0,
        kind: DescriptorKind::Sampler,
        bindings: vec![DescriptorTableEntryV3::Sampler(SAMPLER)],
    };

    let submission = SubmissionV3 {
        sequence: 301,
        list: None,
        commands: vec![
            copy_to_texture(ALLOC_UPLOAD, ALLOC_TEXTURE0, 0),
            copy_to_texture(ALLOC_UPLOAD, ALLOC_TEXTURE1, (PAGE_BYTES / 2) as u64),
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(texture_table),
            CommandV3::SetDescriptorTable(sampler_table),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("the texture-table submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "texture-table status");
    assert_eq!(
        stats,
        EncoderStats {
            command_buffers: 1,
            compute_encoders: 0,
            render_encoders: 1,
            blit_encoders: 1,
            barriers: 0,
        },
        "one blit segment uploads both images and one render encoder draws"
    );

    transport
        .wait_for_gpu()
        .expect("the texture-table pass should complete");

    let pixels = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&pixels, TARGET_RGBA, "srv texture table target");

    // Exact texel values per entry, reported for the gate evidence.
    assert_eq!(
        pixels[0],
        [COLOR0[0], COLOR1[1], COLOR0[2] + COLOR1[0], 255],
        "entry 0 supplies R/B, entry 1 supplies G and the B addend"
    );

    let allocations_in_set = transport
        .residency_allocation_count()
        .expect("residency allocation count");
    assert!(
        allocations_in_set >= 3,
        "residency set must hold both sampled textures and the target (got {allocations_in_set})"
    );

    // --- negative proof: an unregistered texture handle is refused before any
    // command buffer exists. Reuse the same pipeline and tables, but name a
    // handle that was never registered.
    let unknown = SubmissionV3 {
        sequence: 302,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Srv,
                bindings: vec![
                    DescriptorTableEntryV3::Texture(TEXTURE0),
                    DescriptorTableEntryV3::Texture(UNKNOWN_TEXTURE),
                ],
            }),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 1,
                base_register: 0,
                kind: DescriptorKind::Sampler,
                bindings: vec![DescriptorTableEntryV3::Sampler(SAMPLER)],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (refused, stats) = transport
        .submit_v3_with_stats(&unknown, &allocations)
        .expect("the negative submission is answered, not errored");
    assert_eq!(
        refused.status,
        ReplyStatus::UnknownHandle,
        "an unregistered texture handle must be UnknownHandle"
    );
    assert_eq!(
        stats,
        EncoderStats::default(),
        "the refusal happens before any command buffer or encoder exists"
    );

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");

    eprintln!(
        "srv texture table proof on {}: texture0={:?}, texture1={:?}, sampled={:?}, \
         unknown_handle={:?}, residency={}",
        info.name_str(),
        COLOR0,
        COLOR1,
        pixels[0],
        refused.status,
        allocations_in_set
    );
}

// ----- Cycle 18B: mixed resource tables -------------------------------------

/// A fragment that reads a texture table partition at `[[id(0)]]` and a buffer
/// view table partition at `[[id(1)]]`. The converter flattens a D3D12 table
/// naming two ranges as two consecutive table parameters, so each partition
/// must land on its own declared slot; a cross-bound partition reads the wrong
/// shape and cannot produce the expected pixel.
const MIXED_RESOURCE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float> primary;
    texture2d<float> duplicate;
    long reserved;
};

struct BufferEntry {
    device const float4 *data;
    long reserved0;
    long reserved1;
};

struct SplitAbi {
    device TextureDescriptor *textures [[id(0)]];
    device BufferEntry *buffers [[id(1)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut split_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 split_fragment(constant SplitAbi &abi [[buffer(2)]]) {
    constexpr sampler smp(filter::nearest, address::clamp_to_edge, coord::normalized);
    float4 tex = abi.textures[0].primary.sample(smp, float2(0.5, 0.5));
    float4 buf = abi.buffers[0].data[0];
    return float4(tex.r, buf.g, tex.b + buf.r, 1.0);
}
"#;

/// The converted layout a two-range D3D12 table produces: a `Texture` table
/// parameter followed by a buffer view table parameter.
fn mixed_resource_abi() -> PipelineAbi {
    let layout = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
                size: 8,
                register: 0,
                space: 0,
            },
            RootParameterSpec {
                kind: RootParameterKind::DescriptorTable(DescriptorTableKind::ShaderResourceView),
                size: 8,
                register: 1,
                space: 0,
            },
        ],
    )
    .expect("mixed-resource fragment root signature must build");
    PipelineAbi::graphics(None, Some(layout))
}

/// One mixed wire table binds both partitions at their declared consecutive
/// slots: the draw samples a texture entry and reads a buffer range entry and
/// writes an exact pixel derived from both, and the pass encodes.
#[test]
fn a_mixed_resource_table_binds_both_partitions_exactly() {
    use victory_metal::macos::trace::{
        OUTCOME_SPLIT, descriptor_table_refusal_census, reset_descriptor_table_refusal_census,
    };
    use victory_metal::wire::BufferBinding;

    reset_descriptor_table_refusal_census();
    // The GPU lock is taken by the sibling test in this binary; the two run
    // serially under `--test-threads=1`.
    let dir = TempDir::new("mixed-resource-table");
    let metallib = compile_metallib(dir.path(), "mixed_resource", MIXED_RESOURCE_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");

    for (handle, label) in [(TEXTURE0, "texture0"), (TARGET, "target")] {
        transport
            .register_registry_texture(
                handle,
                rgba8_desc(
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    TextureUsage::color_attachment(),
                    label,
                ),
            )
            .expect("registry texture must create");
    }

    // A 4x4 image of COLOR0 at pitch `ROW_PITCH` and a `float4` buffer range.
    let mut upload = HostPage::new(PAGE_BYTES);
    let poison = [0xaau8; PAGE_BYTES];
    upload.write(0, &poison);
    for row in 0..TEXTURE_EDGE as usize {
        for column in 0..TEXTURE_EDGE as usize {
            upload.write(row * ROW_PITCH + column * 4, &COLOR0);
        }
    }
    let mut buffer_page = HostPage::new(PAGE_BYTES);
    let buffer_values: Vec<u8> = [40.0f32 / 255.0, 50.0 / 255.0, 60.0 / 255.0, 1.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer_page.write(0, &buffer_values);

    // SAFETY: both pages are live, 16 KiB-aligned allocations that outlive the
    // synchronous submission and are unregistered before they drop.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");
    // SAFETY: same zero-copy contract as the upload page.
    let buffer_id = unsafe { transport.register_zerocopy(buffer_page.raw(), PAGE_BYTES) }
        .expect("buffer page must register");

    const ALLOC_BUFFER: u64 = 0x42;
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);
    allocations.insert((ALLOC_BUFFER, 1), buffer_id);

    const HANDLE: u64 = 0x5100;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "split_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("split_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            mixed_resource_abi(),
        )
        .expect("content-hashed graphics pipeline must register");

    // Texture entries first, then the buffer range: the two ranges of one
    // D3D12 descriptor table, flattened as two table parameters.
    let mixed_table = DescriptorTableV3 {
        set: 0,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![
            DescriptorTableEntryV3::Texture(TEXTURE0),
            DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: ALLOC_BUFFER,
                generation: 1,
                offset: 0,
                length: 16,
            }),
        ],
    };

    let submission = SubmissionV3 {
        sequence: 401,
        list: None,
        commands: vec![
            copy_to_texture(ALLOC_UPLOAD, ALLOC_TEXTURE0, 0),
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(mixed_table),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("a legal mixed resource table must encode");
    assert_eq!(reply.status, ReplyStatus::Ok, "mixed-table status");
    assert_eq!(
        stats,
        EncoderStats {
            command_buffers: 1,
            compute_encoders: 0,
            render_encoders: 1,
            blit_encoders: 1,
            barriers: 0,
        },
        "one blit uploads the image and one render encoder draws"
    );
    assert_eq!(transport.encode_counters().draws, 1, "the draw encodes");
    assert_eq!(
        transport.abi_refusal_count(),
        0,
        "a representable mixed table is not an ABI refusal"
    );
    assert_eq!(
        transport.descriptor_table_mixed_unrepresentable_count(),
        0,
        "two declared slots represent both partitions"
    );
    assert_eq!(
        transport.descriptor_table_inert_acceptance_count(),
        0,
        "the table is bound, not inert"
    );
    let census = descriptor_table_refusal_census();
    assert!(
        census.kind_mismatches.is_empty(),
        "both partitions fit their declared kinds: {}",
        census.json_value()
    );
    assert_eq!(census.mix_keys.len(), 1, "{}", census.json_value());
    assert_eq!(census.mix_keys[0].key.mix_class, "buffer+texture");
    assert_eq!(census.mix_keys[0].key.outcome, OUTCOME_SPLIT);

    transport
        .wait_for_gpu()
        .expect("the mixed-table pass should complete");
    let pixels = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    // tex.r = COLOR0.r, buf.g = 50, tex.b + buf.r = 30 + 40.
    assert_uniform(
        &pixels,
        [COLOR0[0], 50, COLOR0[2] + 40, 255],
        "mixed table target",
    );
    assert_eq!(
        pixels[0],
        [10, 50, 70, 255],
        "texture partition supplies R/B, buffer partition supplies G and the B addend"
    );

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");
    transport
        .unregister_buffer(buffer_id)
        .expect("unregister the buffer page");
    eprintln!(
        "mixed resource table proof on {}: target={:?}, draws=1, abi_refusals=0, census={}",
        info.name_str(),
        pixels[0],
        census.json_value()
    );
    reset_descriptor_table_refusal_census();
}

// ----- Cycle 18C: fragment ABI observability and reachability ---------------

/// One fragment table parameter that samples the wire table's first entry.
const SINGLE_SOURCE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float> primary;
    texture2d<float> duplicate;
    long reserved;
};

struct SingleAbi {
    device TextureDescriptor *textures [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut single_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 single_fragment(constant SingleAbi &abi [[buffer(2)]]) {
    constexpr sampler smp(filter::nearest, address::clamp_to_edge, coord::normalized);
    return abi.textures[0].primary.sample(smp, float2(0.5, 0.5));
}
"#;

/// A fragment that ignores the wire table, so an inert table cannot abort and
/// the draw's exact colour still proves the pass encoded.
const CONSTANT_FRAGMENT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
};

vertex VOut constant_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 constant_fragment() {
    return float4(7.0 / 255.0, 11.0 / 255.0, 13.0 / 255.0, 1.0);
}
"#;

/// The translated VS carries no parameter; the PS declares exactly one texture
/// table parameter. A wire table with one texture entry must land on it and the
/// exact sampled pixel proves the fragment source is bound.
#[test]
fn a_single_declared_fragment_texture_table_binds_the_wire_entry_exactly() {
    use victory_metal::macos::trace::{
        FRAGMENT_SOURCE_UNREACHABLE_REASON, reset_abi_binding_telemetry, stage_abi_telemetry,
    };

    reset_abi_binding_telemetry();
    // The GPU lock is taken by the sibling test in this binary; the tests run
    // serially under `--test-threads=1`.
    let dir = TempDir::new("fragment-abi-single-source");
    let metallib = compile_metallib(dir.path(), "single_source", SINGLE_SOURCE_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");

    for (handle, label) in [(TEXTURE0, "texture0"), (TARGET, "target")] {
        transport
            .register_registry_texture(
                handle,
                rgba8_desc(
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    TextureUsage::color_attachment(),
                    label,
                ),
            )
            .expect("registry texture must create");
    }

    let mut upload = HostPage::new(PAGE_BYTES);
    let poison = [0xaau8; PAGE_BYTES];
    upload.write(0, &poison);
    for row in 0..TEXTURE_EDGE as usize {
        for column in 0..TEXTURE_EDGE as usize {
            upload.write(row * ROW_PITCH + column * 4, &COLOR0);
        }
    }
    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives the
    // synchronous submission and is unregistered before it drops.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");

    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);

    let vertex = RootSignatureLayout::from_parameters(ReflectedStage::Vertex, &[])
        .expect("empty vertex layout builds");
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("single texture table layout builds");
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("single_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);

    const HANDLE: u64 = 0x5200;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "single_vertex",
            &pipeline_state,
            PipelineAbi::graphics(Some(vertex), Some(fragment)),
        )
        .expect("content-hashed graphics pipeline must register");

    let submission = SubmissionV3 {
        sequence: 501,
        list: None,
        commands: vec![
            copy_to_texture(ALLOC_UPLOAD, ALLOC_TEXTURE0, 0),
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Srv,
                bindings: vec![DescriptorTableEntryV3::Texture(TEXTURE0)],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("the single texturable source submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "single-source status");
    assert_eq!(stats.render_encoders, 1, "one render encoder draws");
    assert_eq!(transport.abi_refusal_count(), 0, "the table resolves");
    assert_eq!(
        transport.descriptor_table_inert_acceptance_count(),
        0,
        "a declared fragment source is bound, not inert"
    );

    transport
        .wait_for_gpu()
        .expect("the single-source pass should complete");
    let pixels = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&pixels, COLOR0, "single declared fragment source");

    let abi = stage_abi_telemetry();
    assert_eq!(
        abi.stage_mask, 0b11,
        "vertex and fragment layouts are bound"
    );
    assert_eq!(abi.ps_abi_parameters, 1, "the fragment declares one table");
    assert_eq!(abi.ps_bound_parameters, 1, "the wire table binds it");
    assert_eq!(abi.ps_bound_tables, 1, "the bound parameter is a table");
    assert_eq!(abi.fragment_texture_sources_declared, 1);
    assert_eq!(
        abi.fragment_texture_sources_bound, 1,
        "the fragment texture source is bound"
    );
    assert_eq!(abi.tables_dropped_inert, 0);
    assert_eq!(abi.fragment_source_unreachable, 0);
    assert_ne!(
        abi.fragment_source_unreachable_reason,
        FRAGMENT_SOURCE_UNREACHABLE_REASON
    );

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");
    eprintln!(
        "fragment ABI single-source proof on {}: pixel={:?}, ps_abi={}, ps_bound={}, \
         sources={}/{}",
        info.name_str(),
        pixels[0],
        abi.ps_abi_parameters,
        abi.ps_bound_parameters,
        abi.fragment_texture_sources_bound,
        abi.fragment_texture_sources_declared
    );
}

/// Boot #32's fragment shape: the pipeline declares **no** table parameter, so
/// a wire table carrying a texture source has no root-parameter path. The table
/// stays inertly accepted, the new counter names the missing wire concept, and
/// the draw still encodes its exact colour (no abort).
#[test]
fn a_wire_texture_source_with_no_declared_fragment_parameter_is_inert_and_named() {
    use victory_metal::macos::trace::{
        FRAGMENT_SOURCE_UNREACHABLE_REASON, OUTCOME_INERT, descriptor_table_refusal_census,
        reset_abi_binding_telemetry, reset_descriptor_table_refusal_census, stage_abi_telemetry,
    };

    reset_descriptor_table_refusal_census();
    reset_abi_binding_telemetry();
    let dir = TempDir::new("fragment-abi-unreachable-source");
    let metallib = compile_metallib(dir.path(), "unreachable_source", CONSTANT_FRAGMENT_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");

    for (handle, label) in [(TEXTURE0, "texture0"), (TARGET, "target")] {
        transport
            .register_registry_texture(
                handle,
                rgba8_desc(
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    TextureUsage::color_attachment(),
                    label,
                ),
            )
            .expect("registry texture must create");
    }

    let side = HostPage::new(PAGE_BYTES);
    // SAFETY: the page is a live, 16 KiB-aligned allocation that outlives the
    // synchronous submission and is unregistered before it drops.
    let side_id = unsafe { transport.register_zerocopy(side.raw(), PAGE_BYTES) }
        .expect("side page must register");
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_UPLOAD, 1), side_id);

    // The Boot #32 shape: one root SRV and no table parameter at all.
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::ShaderResourceView,
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("zero-table fragment layout builds");
    assert_eq!(
        PipelineAbi::graphics(None, Some(fragment.clone())).declared_descriptor_table_count(),
        0,
        "the fixture must declare no table"
    );
    let pipeline_state = PipelineState {
        color_formats: vec![TextureFormat::Rgba8Unorm],
        depth_format: None,
        fragment_entry: Some("constant_fragment".to_string()),
        ..Default::default()
    }
    .encode(PipelineStage::Graphics);

    const HANDLE: u64 = 0x5201;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "constant_vertex",
            &pipeline_state,
            PipelineAbi::graphics(None, Some(fragment)),
        )
        .expect("content-hashed graphics pipeline must register");

    let submission = SubmissionV3 {
        sequence: 502,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Srv,
                bindings: vec![DescriptorTableEntryV3::Texture(TEXTURE0)],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("an unreachable fragment source must not abort the batch");
    assert_eq!(reply.status, ReplyStatus::Ok, "inert-source status");
    assert_eq!(stats.render_encoders, 1, "the draw still encodes");
    assert_eq!(transport.abi_refusal_count(), 0, "inert is not a refusal");
    assert_eq!(
        transport.descriptor_table_inert_acceptance_count(),
        1,
        "the table is counted inert"
    );
    assert_eq!(transport.encode_counters().draws, 1, "the draw encodes");

    let census = descriptor_table_refusal_census();
    assert_eq!(census.distinct_keys, 1);
    assert_eq!(census.entries[0].key.outcome, OUTCOME_INERT);
    assert_eq!(
        census.entries[0].key.stage_mask, 0b10,
        "fragment layout only"
    );

    let abi = stage_abi_telemetry();
    assert_eq!(
        abi.ps_abi_parameters, 1,
        "the fragment declares one root SRV"
    );
    assert_eq!(
        abi.fragment_texture_sources_declared, 0,
        "a root SRV is not a table source"
    );
    assert_eq!(abi.fragment_texture_sources_bound, 0);
    assert_eq!(abi.tables_dropped_inert, 1);
    assert_eq!(abi.ps_tables_dropped_inert, 1);
    assert_eq!(abi.fragment_source_unreachable, 1);
    assert_eq!(
        abi.fragment_source_unreachable_reason, FRAGMENT_SOURCE_UNREACHABLE_REASON,
        "the missing wire concept is SetDescriptorHeaps"
    );

    transport
        .wait_for_gpu()
        .expect("the inert-source pass should complete");
    let pixels = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&pixels, [7, 11, 13, 255], "inert fragment source");

    transport
        .unregister_buffer(side_id)
        .expect("unregister the side page");
    reset_descriptor_table_refusal_census();
    eprintln!(
        "fragment ABI unreachable-source proof on {}: pixel={:?}, ps_abi={}, \
         sources={}/{}, inert={}, unreachable={}, reason={}",
        info.name_str(),
        pixels[0],
        abi.ps_abi_parameters,
        abi.fragment_texture_sources_bound,
        abi.fragment_texture_sources_declared,
        abi.tables_dropped_inert,
        abi.fragment_source_unreachable,
        abi.fragment_source_unreachable_reason
    );
}

// ----- Cycle 19B: one-slot composition table with buffer residue -----------

/// The composition pipeline's translated fragment: ONE declared `Texture`
/// table parameter. The PS samples the wire table's texture entry exactly; the
/// wire table itself also carries a buffer range that the one declared slot
/// cannot address, so that partition must be counted residue, not accepted
/// inertly.
const COMPOSITION_TABLE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct TextureDescriptor {
    texture2d<float> primary;
    texture2d<float> duplicate;
    long reserved;
};

struct CompositionAbi {
    device TextureDescriptor *textures [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut composition_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 composition_fragment(constant CompositionAbi &abi [[buffer(2)]]) {
    constexpr sampler smp(filter::nearest, address::clamp_to_edge, coord::normalized);
    return abi.textures[0].primary.sample(smp, float2(0.5, 0.5));
}
"#;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn sel_registerName(name: *const std::ffi::c_char) -> *mut c_void;
}

/// +1 retain of the IOSurface texture, so it can wrap as a `RenderTarget`.
fn retained_texture(raw: *mut c_void) -> *mut c_void {
    assert!(!raw.is_null(), "present surface texture is nil");
    // SAFETY: `raw` is a live `MTLTexture`; `retain` returns the same object +1.
    unsafe {
        let selector = sel_registerName(c"retain".as_ptr());
        let send: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        send(raw, selector)
    }
}

fn wrap_surface_texture(image: &SurfaceImage) -> RenderTarget {
    let retained = retained_texture(image.texture_raw());
    // SAFETY: `retained` is a +1 retained `MTLTexture` over the IOSurface.
    unsafe { RenderTarget::from_retained_raw(retained) }
        .expect("surface texture should wrap as a render target")
}

/// Cycle 19B proof: a VS+PS composition pipeline whose fragment declares ONE
/// `Texture` table slot binds the wire table's texture entry and counts the
/// buffer entry as named residue. The sampled colour is written into the
/// registered present surface and read back as exact bytes.
#[test]
fn a_composition_mixed_table_binds_its_texture_into_the_present_surface_exactly() {
    use victory_metal::macos::trace::{
        OUTCOME_PARTIAL, descriptor_table_refusal_census, reset_abi_binding_telemetry,
        reset_descriptor_table_refusal_census, stage_abi_telemetry,
    };
    use victory_metal::wire::BufferBinding;

    reset_descriptor_table_refusal_census();
    reset_abi_binding_telemetry();
    let dir = TempDir::new("composition-mixed-table");
    let metallib = compile_metallib(dir.path(), "composition_table", COMPOSITION_TABLE_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");

    // The sampled source texture: 4x4 of COLOR0.
    transport
        .register_registry_texture(
            TEXTURE0,
            rgba8_desc(
                TEXTURE_EDGE,
                TEXTURE_EDGE,
                TextureUsage::color_attachment(),
                "texture0",
            ),
        )
        .expect("registry texture must create");

    // The composition draw writes straight into the presented target.
    let image = SurfaceImage::create_rgba8(&transport, EDGE, EDGE)
        .expect("IOSurface-backed rgba8unorm present surface");
    let surface_id = u64::from(image.surface_id());
    let surface_target = wrap_surface_texture(&image);
    let present_texture_id = transport
        .register_render_target(&surface_target)
        .expect("register the present surface texture");
    transport
        .register_present_surface(surface_id, &surface_target)
        .expect("register the present surface");

    // The image upload page and the buffer range the wire table carries but
    // the one declared Texture slot cannot address.
    let mut upload = HostPage::new(PAGE_BYTES);
    let poison = [0xaau8; PAGE_BYTES];
    upload.write(0, &poison);
    for row in 0..TEXTURE_EDGE as usize {
        for column in 0..TEXTURE_EDGE as usize {
            upload.write(row * ROW_PITCH + column * 4, &COLOR0);
        }
    }
    let buffer_page = HostPage::new(PAGE_BYTES);
    // SAFETY: both pages are live, 16 KiB-aligned allocations that outlive the
    // synchronous submission and are unregistered before they drop.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");
    // SAFETY: same zero-copy contract as the upload page.
    let buffer_id = unsafe { transport.register_zerocopy(buffer_page.raw(), PAGE_BYTES) }
        .expect("buffer page must register");

    const ALLOC_BUFFER: u64 = 0x43;
    let mut allocations = HashMap::new();
    allocations.insert((present_texture_id.0, 1), VmBufferId(present_texture_id.0));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);
    allocations.insert((ALLOC_BUFFER, 1), buffer_id);

    let vertex = RootSignatureLayout::from_parameters(ReflectedStage::Vertex, &[])
        .expect("empty vertex layout builds");
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Texture),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("one-slot texture table layout builds");

    const HANDLE: u64 = 0x5310;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "composition_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("composition_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(Some(vertex), Some(fragment)),
        )
        .expect("composition graphics pipeline must register");

    // One wire table mixing a buffer range (first) and the texture (second).
    // The one declared slot is a Texture range, so only the texture partition
    // can bind; the buffer partition must be counted residue.
    let mixed_table = DescriptorTableV3 {
        set: 0,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![
            DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: ALLOC_BUFFER,
                generation: 1,
                offset: 0,
                length: 16,
            }),
            DescriptorTableEntryV3::Texture(TEXTURE0),
        ],
    };

    let submission = SubmissionV3 {
        sequence: 601,
        list: None,
        commands: vec![
            copy_to_texture(ALLOC_UPLOAD, ALLOC_TEXTURE0, 0),
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(present_texture_id.0, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            // The wire path a composition draw takes: the CBV_SRV_UAV heap is
            // announced, then the root descriptor table names its slice.
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(DescriptorHeapRefV3 {
                    allocation_id: ALLOC_BUFFER,
                    generation: 1,
                    offset: 0,
                    gpu_base: 0,
                    stride: 32,
                    count: 2,
                    active: true,
                }),
                sampler: None,
            }),
            CommandV3::SetDescriptorTable(mixed_table),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
            CommandV3::Present(Present {
                surface_id,
                sync_interval: 0,
            }),
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("the composition mixed-table submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "composition status");
    assert_eq!(stats.render_encoders, 1, "one render encoder draws");
    assert_eq!(transport.abi_refusal_count(), 0, "the table resolves");
    assert_eq!(
        transport.descriptor_table_inert_acceptance_count(),
        0,
        "a table with a bindable partition is not accepted inertly"
    );
    assert_eq!(
        transport.descriptor_table_mixed_unrepresentable_count(),
        0,
        "the texture partition fits the declared slot"
    );
    assert_eq!(
        transport.descriptor_table_partial_binding_count(),
        1,
        "the table is bound partially, not dropped"
    );
    assert_eq!(
        transport.descriptor_table_partition_residue_entry_count(),
        1,
        "exactly the one buffer entry is residue"
    );
    assert_eq!(transport.encode_counters().draws, 1, "the draw encodes");

    let census = descriptor_table_refusal_census();
    assert_eq!(census.mix_keys.len(), 1, "{}", census.json_value());
    assert_eq!(census.mix_keys[0].key.mix_class, "buffer+texture");
    assert_eq!(census.mix_keys[0].key.outcome, OUTCOME_PARTIAL);
    assert_eq!(
        census.partition_residues.len(),
        1,
        "the dropped buffer partition is named: {}",
        census.json_value()
    );
    let residue = &census.partition_residues[0];
    assert_eq!(residue.key.wire_set, 0);
    assert_eq!(residue.key.slot_index, 0, "the one declared slot index");
    assert_eq!(residue.key.declared_kind, "Texture");
    assert_eq!(residue.key.entry_shape, "buffer");
    assert_eq!(residue.key.dropped_entries, 1);

    let abi = stage_abi_telemetry();
    assert_eq!(abi.ps_abi_parameters, 1, "the fragment declares one table");
    assert_eq!(abi.ps_bound_parameters, 1, "the wire table binds it");
    assert_eq!(abi.ps_bound_tables, 1, "the bound parameter is a table");
    assert_eq!(
        abi.fragment_texture_sources_declared, 1,
        "the fragment declares one texture source"
    );
    assert_eq!(
        abi.fragment_texture_sources_bound, 1,
        "the texture partition is bound into that source"
    );
    assert_eq!(abi.tables_dropped_inert, 0, "the table is bound, not inert");
    assert_eq!(abi.fragment_source_unreachable, 0);

    transport
        .wait_for_gpu()
        .expect("the composition pass should complete");
    let pixels = transport
        .read_render_target_rgba8(&surface_target)
        .expect("present surface readback");
    assert_uniform(&pixels, COLOR0, "composition present surface");
    assert_ne!(
        pixels[0],
        [0, 0, 0, 255],
        "the composition target is non-black"
    );
    assert_eq!(
        pixels[0], COLOR0,
        "exact sampled bytes in the present target"
    );

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");
    transport
        .unregister_buffer(buffer_id)
        .expect("unregister the buffer page");
    reset_descriptor_table_refusal_census();
    eprintln!(
        "composition mixed-table proof on {}: pixel={:?}, declared/bound={}/{}, residue={} at slot {}",
        info.name_str(),
        pixels[0],
        abi.fragment_texture_sources_declared,
        abi.fragment_texture_sources_bound,
        residue.key.dropped_entries,
        residue.key.slot_index
    );
}

// ----- Cycle 19C: the one kind-less declared table slot ---------------------

/// The converter's own descriptor type: one 24-byte `{buffer pointer, texture,
/// i64}` element. Converter reflection reports every D3D12 range as `Type=Table`
/// with no range kind, so one declared slot is an array of exactly this shape;
/// entry 0 of the wire table is a buffer range and entry 1 is the texture the
/// composition fragment samples.
const UNSPECIFIED_TABLE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ResourceDescriptor {
    device const float4 *data;
    texture2d<float> image;
    long reserved;
};

struct CompositionAbi {
    device ResourceDescriptor *sources [[id(0)]];
};

struct VOut {
    float4 position [[position]];
};

vertex VOut unspecified_vertex(uint vid [[vertex_id]]) {
    float2 corners[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    VOut out;
    out.position = float4(corners[vid], 0.0, 1.0);
    return out;
}

fragment float4 unspecified_fragment(constant CompositionAbi &abi [[buffer(2)]]) {
    constexpr sampler smp(filter::nearest, address::clamp_to_edge, coord::normalized);
    float4 texel = abi.sources[1].image.sample(smp, float2(0.5, 0.5));
    float4 tint = abi.sources[0].data[0];
    return float4(texel.r, tint.g, texel.b, 1.0);
}
"#;

/// The composition draw's exact shape: a VS+PS pair whose fragment declares ONE
/// table parameter with no range kind (`DescriptorTableKind::Unspecified`, which
/// is what converter reflection reports), fed by
/// `SetDescriptorHeaps` + `SetDescriptorTable` with a wire table whose entries
/// are `[buffer, texture]`.
///
/// The whole table must bind at that one slot in wire order: entry 0 stays the
/// buffer range and entry 1 stays the texture. The fragment samples entry 1 and
/// reads entry 0, so a host that renumbered the entries (texture first), dropped
/// the texture partition, or accepted the table inertly cannot produce the
/// asserted bytes. The result is written into the presented IOSurface.
#[test]
fn a_kindless_declared_table_binds_a_mixed_wire_table_into_the_present_surface() {
    use victory_metal::macos::trace::{
        OUTCOME_MERGED, descriptor_table_refusal_census, reset_abi_binding_telemetry,
        reset_descriptor_table_refusal_census, stage_abi_telemetry,
    };
    use victory_metal::wire::BufferBinding;

    reset_descriptor_table_refusal_census();
    reset_abi_binding_telemetry();
    let dir = TempDir::new("composition-unspecified-table");
    let metallib = compile_metallib(dir.path(), "unspecified_table", UNSPECIFIED_TABLE_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");
    let info = transport.device_info().expect("device info");

    transport
        .register_registry_texture(
            TEXTURE0,
            rgba8_desc(
                TEXTURE_EDGE,
                TEXTURE_EDGE,
                TextureUsage::color_attachment(),
                "texture0",
            ),
        )
        .expect("registry texture must create");

    let image = SurfaceImage::create_rgba8(&transport, EDGE, EDGE)
        .expect("IOSurface-backed rgba8unorm present surface");
    let surface_id = u64::from(image.surface_id());
    let surface_target = wrap_surface_texture(&image);
    let present_texture_id = transport
        .register_render_target(&surface_target)
        .expect("register the present surface texture");
    transport
        .register_present_surface(surface_id, &surface_target)
        .expect("register the present surface");

    // Entry 0 of the wire table: a buffer whose first float4 is the tint.
    let mut buffer_page = HostPage::new(PAGE_BYTES);
    let tint: Vec<u8> = [40.0f32 / 255.0, 50.0 / 255.0, 60.0 / 255.0, 1.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer_page.write(0, &tint);
    // Entry 1: the 4x4 image of COLOR0 the fragment samples.
    let mut upload = HostPage::new(PAGE_BYTES);
    let poison = [0xaau8; PAGE_BYTES];
    upload.write(0, &poison);
    for row in 0..TEXTURE_EDGE as usize {
        for column in 0..TEXTURE_EDGE as usize {
            upload.write(row * ROW_PITCH + column * 4, &COLOR0);
        }
    }
    // SAFETY: both pages are live, 16 KiB-aligned allocations that outlive the
    // synchronous submission and are unregistered before they drop.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");
    // SAFETY: same zero-copy contract as the upload page.
    let buffer_id = unsafe { transport.register_zerocopy(buffer_page.raw(), PAGE_BYTES) }
        .expect("buffer page must register");

    const ALLOC_BUFFER: u64 = 0x44;
    let mut allocations = HashMap::new();
    allocations.insert((present_texture_id.0, 1), VmBufferId(present_texture_id.0));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);
    allocations.insert((ALLOC_BUFFER, 1), buffer_id);

    let vertex = RootSignatureLayout::from_parameters(ReflectedStage::Vertex, &[])
        .expect("empty vertex layout builds");
    // One declared table, no range kind: the converter's `Type=Table`.
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Unspecified),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("one kind-less table layout builds");
    let abi = PipelineAbi::graphics(Some(vertex), Some(fragment));

    const HANDLE: u64 = 0x5410;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "unspecified_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("unspecified_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            abi.clone(),
        )
        .expect("composition graphics pipeline must register");

    // The title's wire table: one range of buffer entries, then the texture
    // range. Both ranges are flattened into this one set.
    let mixed_table = DescriptorTableV3 {
        set: 0,
        base_register: 0,
        kind: DescriptorKind::Srv,
        bindings: vec![
            DescriptorTableEntryV3::Buffer(BufferBinding {
                allocation_id: ALLOC_BUFFER,
                generation: 1,
                offset: 0,
                length: 16,
            }),
            DescriptorTableEntryV3::Texture(TEXTURE0),
        ],
    };

    let submission = SubmissionV3 {
        sequence: 701,
        list: None,
        commands: vec![
            copy_to_texture(ALLOC_UPLOAD, ALLOC_TEXTURE0, 0),
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(present_texture_id.0, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(DescriptorHeapRefV3 {
                    allocation_id: ALLOC_BUFFER,
                    generation: 1,
                    offset: 0,
                    gpu_base: 0,
                    stride: 32,
                    count: 2,
                    active: true,
                }),
                sampler: None,
            }),
            CommandV3::SetDescriptorTable(mixed_table),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
            CommandV3::Present(Present {
                surface_id,
                sync_interval: 0,
            }),
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("the kind-less table submission must execute");
    assert_eq!(reply.status, ReplyStatus::Ok, "composition status");
    assert_eq!(stats.render_encoders, 1, "one render encoder draws");
    assert_eq!(transport.abi_refusal_count(), 0, "the table resolves");
    assert_eq!(
        transport.descriptor_table_inert_acceptance_count(),
        0,
        "a kind-less declared slot binds the table whole"
    );
    assert_eq!(
        transport.descriptor_table_mixed_unrepresentable_count(),
        0,
        "the mix is not unrepresentable at a kind-less slot"
    );
    assert_eq!(
        transport.descriptor_table_partial_binding_count(),
        0,
        "nothing is dropped: every entry keeps its wire index"
    );
    assert_eq!(transport.encode_counters().draws, 1, "the draw encodes");

    let census = descriptor_table_refusal_census();
    assert!(
        census.binding_drops.is_empty(),
        "a bound table has no named drop: {}",
        census.json_value()
    );
    assert_eq!(census.mix_keys.len(), 1, "{}", census.json_value());
    assert_eq!(census.mix_keys[0].key.mix_class, "buffer+texture");
    assert_eq!(census.mix_keys[0].key.outcome, OUTCOME_MERGED);

    let abi = stage_abi_telemetry();
    assert_eq!(abi.ps_abi_parameters, 1, "the fragment declares one table");
    assert_eq!(abi.ps_bound_parameters, 1, "the wire table binds it");
    assert_eq!(abi.ps_bound_tables, 1, "the bound parameter is a table");
    assert_eq!(
        abi.fragment_texture_sources_declared, 1,
        "the fragment declares one texture source"
    );
    assert_eq!(
        abi.fragment_texture_sources_bound, 1,
        "the wire table's texture entry is bound into that source"
    );
    assert_eq!(
        abi.fragment_texture_sources_dropped, 0,
        "nothing is dropped, so declared == bound"
    );
    assert_eq!(abi.tables_dropped_inert, 0, "the table is bound, not inert");

    transport
        .wait_for_gpu()
        .expect("the composition pass should complete");
    let pixels = transport
        .read_render_target_rgba8(&surface_target)
        .expect("present surface readback");
    // texel.r = COLOR0.r, tint.g = 50, texel.b = COLOR0.b.
    assert_uniform(
        &pixels,
        [COLOR0[0], 50, COLOR0[2], 255],
        "kind-less table target",
    );
    assert_eq!(
        pixels[0],
        [10, 50, 30, 255],
        "entry 1 supplied the texture, entry 0 the buffer tint"
    );
    assert_ne!(
        pixels[0],
        [0, 0, 0, 255],
        "the composition target is non-black"
    );
    assert_ne!(
        pixels[0],
        [0, 0, 0, 0],
        "the composition target is not transparent"
    );

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");
    transport
        .unregister_buffer(buffer_id)
        .expect("unregister the buffer page");
    reset_descriptor_table_refusal_census();
    eprintln!(
        "kind-less declared table proof on {}: pixel={:?}, declared/bound={}/{}, \
         dropped={}, outcome={}",
        info.name_str(),
        pixels[0],
        abi.fragment_texture_sources_declared,
        abi.fragment_texture_sources_bound,
        abi.fragment_texture_sources_dropped,
        census.mix_keys[0].key.outcome
    );
}

/// The same pipeline shape with a declared `Sampler` range and the converter's
/// 24-byte descriptor extent: a resource table fills no partition of it, but the
/// field is the converter's descriptor array (ADR-066). The table binds whole
/// there in wire order, so the draw's declared fragment source is bound
/// (`declared == bound == 1`, `inert == 0`) and the adoption is counted and
/// censused.
#[test]
fn an_adopted_declared_table_binds_a_buffer_texture_set() {
    use victory_metal::macos::trace::{
        OUTCOME_MERGED, descriptor_table_refusal_census, reset_abi_binding_telemetry,
        reset_descriptor_table_refusal_census, stage_abi_telemetry,
    };
    use victory_metal::wire::BufferBinding;

    reset_descriptor_table_refusal_census();
    reset_abi_binding_telemetry();
    let dir = TempDir::new("composition-inert-table");
    let metallib = compile_metallib(dir.path(), "inert_source", CONSTANT_FRAGMENT_MSL);
    let transport = DirectMetalTransport::new().expect("Metal device should open");

    for (handle, label) in [(TEXTURE0, "texture0"), (TARGET, "target")] {
        transport
            .register_registry_texture(
                handle,
                rgba8_desc(
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    if handle == TARGET { EDGE } else { TEXTURE_EDGE },
                    TextureUsage::color_attachment(),
                    label,
                ),
            )
            .expect("registry texture must create");
    }
    let mut upload = HostPage::new(PAGE_BYTES);
    upload.write(0, &[0xaau8; PAGE_BYTES]);
    let buffer_page = HostPage::new(PAGE_BYTES);
    // SAFETY: both pages are live, 16 KiB-aligned allocations that outlive the
    // synchronous submission and are unregistered before they drop.
    let upload_id = unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }
        .expect("upload page must register");
    // SAFETY: same zero-copy contract as the upload page.
    let buffer_id = unsafe { transport.register_zerocopy(buffer_page.raw(), PAGE_BYTES) }
        .expect("buffer page must register");

    const ALLOC_BUFFER: u64 = 0x45;
    let mut allocations = HashMap::new();
    allocations.insert((ALLOC_TARGET, 1), VmBufferId(TARGET));
    allocations.insert((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0));
    allocations.insert((ALLOC_UPLOAD, 1), upload_id);
    allocations.insert((ALLOC_BUFFER, 1), buffer_id);

    // The composition's reflected shape: one `Sampler`-typed table field. No
    // buffer/texture partition fits it, so ADR-066 binds the wire set as the
    // converter's descriptor array (the 24-byte extent form is covered by
    // `fragment_table_binding_gpu`).
    let fragment = RootSignatureLayout::from_parameters(
        ReflectedStage::Fragment,
        &[RootParameterSpec {
            kind: RootParameterKind::DescriptorTable(DescriptorTableKind::Sampler),
            size: 8,
            register: 0,
            space: 1,
        }],
    )
    .expect("one sampler table layout builds");

    const HANDLE: u64 = 0x5411;
    transport
        .register_content_hashed_graphics_pipeline(
            HANDLE,
            &metallib,
            "constant_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                depth_format: None,
                fragment_entry: Some("constant_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(None, Some(fragment)),
        )
        .expect("inert-table graphics pipeline must register");

    let submission = SubmissionV3 {
        sequence: 702,
        list: None,
        commands: vec![
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0, 0.0, 0.0, 1.0])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: HANDLE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(DescriptorHeapRefV3 {
                    allocation_id: ALLOC_BUFFER,
                    generation: 1,
                    offset: 0,
                    gpu_base: 0,
                    stride: 32,
                    count: 2,
                    active: true,
                }),
                sampler: None,
            }),
            CommandV3::SetDescriptorTable(DescriptorTableV3 {
                set: 0,
                base_register: 0,
                kind: DescriptorKind::Srv,
                bindings: vec![
                    DescriptorTableEntryV3::Buffer(BufferBinding {
                        allocation_id: ALLOC_BUFFER,
                        generation: 1,
                        offset: 0,
                        length: 16,
                    }),
                    DescriptorTableEntryV3::Texture(TEXTURE0),
                ],
            }),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ],
    };
    let (reply, stats) = transport
        .submit_v3_with_stats(&submission, &allocations)
        .expect("an adopted table must not abort the batch");
    assert_eq!(reply.status, ReplyStatus::Ok, "adopted-table status");
    assert_eq!(stats.render_encoders, 1, "the draw encodes");
    assert_eq!(
        transport.abi_refusal_count(),
        0,
        "adoption is not a refusal"
    );
    assert_eq!(
        transport.descriptor_table_array_adoption_count(),
        1,
        "the declared field adopted the converter's descriptor array"
    );
    assert_eq!(
        transport.descriptor_table_inert_acceptance_count(),
        0,
        "the table is bound, not inert"
    );

    let census = descriptor_table_refusal_census();
    assert_eq!(census.mix_keys.len(), 1, "{}", census.json_value());
    assert_eq!(census.mix_keys[0].key.outcome, OUTCOME_MERGED);
    assert!(
        census.binding_drops.is_empty(),
        "a bound table has no named drop: {}",
        census.json_value()
    );

    let abi = stage_abi_telemetry();
    assert_eq!(abi.fragment_texture_sources_declared, 1);
    assert_eq!(
        abi.fragment_texture_sources_bound, 1,
        "the texture entry is bound into the declared source"
    );
    assert_eq!(
        abi.fragment_texture_sources_dropped, 0,
        "nothing is dropped, so declared == bound"
    );
    assert_eq!(abi.fragment_source_drop_reason, "none");
    assert_eq!(abi.tables_dropped_inert, 0, "the table is bound, not inert");

    transport
        .wait_for_gpu()
        .expect("the adopted-table pass should complete");
    let pixels = transport
        .read_registered_texture_rgba8(TARGET)
        .expect("target readback");
    assert_uniform(&pixels, [7, 11, 13, 255], "adopted table target");

    transport
        .unregister_buffer(upload_id)
        .expect("unregister the upload page");
    transport
        .unregister_buffer(buffer_id)
        .expect("unregister the buffer page");
    reset_descriptor_table_refusal_census();
    eprintln!(
        "adopted declared-table proof: declared/bound={}/{}, dropped={}, reason={}, \
         adoptions={}, outcome={}",
        abi.fragment_texture_sources_declared,
        abi.fragment_texture_sources_bound,
        abi.fragment_texture_sources_dropped,
        abi.fragment_source_drop_reason,
        transport.descriptor_table_array_adoption_count(),
        census.mix_keys[0].key.outcome
    );
}

#[test]
#[ignore = "hardware: needs the Metal toolchain and the GPU lock"]
fn a_streamed_whole_sampler_heap_filters_exact_pixels_without_a_shared_allocation() {
    use victory_metal::wire_v3::{DescriptorHeapSlotV3, DescriptorHeapUpdateV3};
    let source = SRV_TABLE_MSL
        .split("fragment float4 srv_fragment")
        .next()
        .unwrap();
    let source = format!(
        "{source}
fragment float4 srv_fragment(
    device const TextureDescriptor *res_desc_heap_ab [[buffer(0)]],
    device const SamplerDescriptor *smp_desc_heap_ab [[buffer(1)]]) {{
    return res_desc_heap_ab[19].duplicate.sample(smp_desc_heap_ab[2047].state, float2(0.375, 0.5));
}}
"
    );
    let dir = TempDir::new("whole-sampler-residency");
    let library = compile_metallib(dir.path(), "direct_sampler", &source);
    let transport = DirectMetalTransport::new().expect("Metal device");
    transport
        .register_registry_texture(
            TEXTURE0,
            rgba8_desc(2, 2, TextureUsage::sampled(), "sample source"),
        )
        .expect("register source");
    transport
        .register_registry_texture(
            TARGET,
            rgba8_desc(
                EDGE,
                EDGE,
                TextureUsage::color_attachment(),
                "sample target",
            ),
        )
        .expect("register target");
    let make_sampler = |id, filter| {
        transport
            .register_sampler(
                id,
                SamplerDesc {
                    min_filter: filter,
                    mag_filter: filter,
                    s_address_mode: 0,
                    t_address_mode: 0,
                    r_address_mode: 0,
                },
            )
            .expect("register sampler");
    };
    make_sampler(SAMPLER, 1);
    make_sampler(SAMPLER + 1, 0);

    let mut upload = HostPage::new(PAGE_BYTES);
    for row in 0..2 {
        upload.write(row * ROW_PITCH, &[16, 32, 64, 255, 80, 96, 128, 255]);
    }
    // SAFETY: the upload page is aligned and lives through both GPU submissions.
    let upload_id =
        unsafe { transport.register_zerocopy(upload.raw(), PAGE_BYTES) }.expect("register upload");
    let allocations = HashMap::from([
        ((ALLOC_TARGET, 1), VmBufferId(TARGET)),
        ((ALLOC_TEXTURE0, 1), VmBufferId(TEXTURE0)),
        ((ALLOC_UPLOAD, 1), upload_id),
    ]);
    const PIPELINE: u64 = 0xC720;
    let fragment = RootSignatureLayout::from_parameters(ReflectedStage::Fragment, &[])
        .expect("fragment layout");
    transport
        .register_content_hashed_graphics_pipeline(
            PIPELINE,
            &library,
            "srv_vertex",
            &PipelineState {
                color_formats: vec![TextureFormat::Rgba8Unorm],
                fragment_entry: Some("srv_fragment".to_string()),
                ..Default::default()
            }
            .encode(PipelineStage::Graphics),
            PipelineAbi::graphics(None, Some(fragment)),
        )
        .expect("register pipeline");
    let resource = DescriptorHeapRefV3 {
        allocation_id: 0xC721,
        generation: 1,
        offset: 0,
        gpu_base: 0x400000,
        stride: 32,
        count: 32,
        active: true,
    };
    let sampler = DescriptorHeapRefV3 {
        allocation_id: 0xC722,
        generation: 1,
        offset: 0,
        gpu_base: 0x800000,
        stride: 16,
        count: 2048,
        active: true,
    };
    for (sequence, handle, expected) in [
        (1, SAMPLER, [32, 48, 80, 255]),
        (2, SAMPLER + 1, [16, 32, 64, 255]),
    ] {
        let version = u64::from(sequence);
        let mut commands = Vec::new();
        if sequence == 1 {
            commands.push(CommandV3::UpdateDescriptorHeap(DescriptorHeapUpdateV3 {
                heap: Some(resource),
                previous_version: 0,
                version: 1,
                slots: vec![DescriptorHeapSlotV3 {
                    index: 19,
                    view_stride: 0,
                    descriptor: Some(DescriptorTableEntryV3::Texture(TEXTURE0)),
                }],
            }));
        }
        commands.push(CommandV3::UpdateDescriptorHeap(DescriptorHeapUpdateV3 {
            heap: Some(sampler),
            previous_version: version - 1,
            version,
            slots: vec![DescriptorHeapSlotV3 {
                index: 2047,
                view_stride: 0,
                descriptor: Some(DescriptorTableEntryV3::Sampler(handle)),
            }],
        }));
        if sequence == 1 {
            commands.push(CommandV3::CopyBufferToTexture(CopyBufferToTexture {
                allocation_id: ALLOC_UPLOAD,
                generation: 1,
                destination_allocation_id: ALLOC_TEXTURE0,
                destination_generation: 1,
                offset: 0,
                bytes_per_row: ROW_PITCH as u32,
                bytes_per_image: (ROW_PITCH * 2) as u32,
                extent: [2, 2, 1],
                mip_level: 0,
                slice: 0,
                origin: [0; 3],
            }));
        }
        commands.extend([
            CommandV3::SetDescriptorHeaps(DescriptorHeapsV3 {
                cbv_srv_uav: Some(resource),
                sampler: Some(sampler),
            }),
            CommandV3::BeginRenderPass(BeginRenderPass {
                colors: vec![color_attachment(ALLOC_TARGET, [0.0; 4])],
                depth_stencil: None,
            }),
            CommandV3::SetGraphicsPipeline(PipelineRef {
                pipeline_id: PIPELINE,
            }),
            CommandV3::SetViewport(full_viewport()),
            CommandV3::SetScissor(full_scissor()),
            CommandV3::SetPrimitiveTopology(PrimitiveTopology::TriangleList),
            CommandV3::Draw(DrawState {
                vertex_count: 3,
                instance_count: 1,
                start_vertex: 0,
                start_instance: 0,
            }),
            CommandV3::EndRenderPass,
        ]);
        assert_eq!(
            transport
                .submit_v3(
                    &SubmissionV3 {
                        sequence,
                        list: None,
                        commands
                    },
                    &allocations
                )
                .expect("submit filtered quad")
                .status,
            ReplyStatus::Ok
        );
        transport.wait_for_gpu().expect("filtered quad completes");
        let pixels = transport
            .read_registered_texture_rgba8(TARGET)
            .expect("sampled target");
        assert_uniform(&pixels, expected, "streamed sampler readback");
        eprintln!("whole sampler GPU readback index=2047 version={version} rgba={expected:?}");
    }
    assert_eq!(transport.async_submit_stats().failed, 0);
    transport
        .unregister_buffer(upload_id)
        .expect("unregister upload");
}
