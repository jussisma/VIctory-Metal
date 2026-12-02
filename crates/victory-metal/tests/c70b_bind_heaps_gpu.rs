//! C70B: declared argument buffers must be bound for real or refused by name.
//!
//! The non-ignored tests exercise the manifest and the index-provenance rule
//! without a device. The `#[ignore]` hardware tests compile a tiny MSL program
//! with `xcrun metal`, encode one draw/dispatch with a real argument buffer at
//! the heap index, and prove the shader reads the value written there. The
//! refusal half is proven before any encoder exists: removing the supply makes
//! the manifest refuse with a named class instead of issuing an encode.
//!
//! Run under the exclusive GPU lock:
//! `MTL_DEBUG_LAYER=1 .swarm/bin/gpu-lock ... -- cargo test -p victory-metal
//!  --test c70b_bind_heaps_gpu -- --include-ignored`

#![cfg(target_os = "macos")]

use std::ffi::{CStr, CString, c_char, c_void};

use victory_metal::macos::bindings::{
    ArgumentBinding, BindingManifest, BindingRole,
    RESOURCE_DESCRIPTOR_HEAP_BUFFER_INDEX, SAMPLER_DESCRIPTOR_HEAP_BUFFER_INDEX,
};

const COMPUTE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct HeapArg { device uint* src; };

kernel void csmain(constant HeapArg &heap [[buffer(0)]], device uint* out [[buffer(1)]]) {
    out[0] = heap.src[0];
}
"#;

const FRAGMENT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct HeapArg { device uint* src; };
struct ResultArg { device uint* dst; };

vertex float4 vmain(uint vid [[vertex_id]]) {
    float2 positions[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    return float4(positions[vid], 0.0, 1.0);
}

fragment float4 fmain(constant ResultArg &result [[buffer(0)]],
                      constant HeapArg &heap [[buffer(1)]]) {
    result.dst[0] = heap.src[0];
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

const MAGIC: u32 = 0xDEAD_BEEF;

fn layout(stage: victory_metal::macos::bindings::ReflectedStage) -> victory_metal::macos::bindings::RootSignatureLayout
{
    use victory_metal::macos::bindings::{RootParameterKind, RootParameterSpec};
    victory_metal::macos::bindings::RootSignatureLayout::from_parameters(
        stage,
        &[RootParameterSpec {
            kind: RootParameterKind::ConstantBufferView,
            size: 8,
            register: 0,
            space: 0,
        }],
    )
    .expect("test layout")
}

// ---------------------------------------------------------------------------
// Non-hardware manifest tests
// ---------------------------------------------------------------------------

#[test]
fn a_manifest_with_three_declared_arguments_checks_only_the_required_ones() {
    let bindings = [
        ArgumentBinding::new(0, BindingRole::ResourceHeap, 8, 8, true).unwrap(),
        ArgumentBinding::new(1, BindingRole::SamplerHeap, 8, 8, false).unwrap(),
        ArgumentBinding::new(2, BindingRole::TopLevelArgumentBuffer, 24, 8, true).unwrap(),
    ];
    let manifest = BindingManifest::from_declarations(
        victory_metal::macos::bindings::ReflectedStage::Compute,
        &bindings,
    )
    .unwrap();
    let refusal = manifest
        .preflight(|entry| entry.index == 2)
        .expect_err("resource heap at index 0 is required");
    assert_eq!(
        refusal.class_line(),
        "binding_missing:resource_heap@compute:0"
    );
    assert!(
        manifest
            .preflight(|entry| entry.index == 0 || entry.index == 2)
            .is_ok(),
        "the declared-but-unused sampler heap is not a refusal"
    );
}

#[test]
fn an_unknown_declaration_refuses_without_an_encoder() {
    let manifest = BindingManifest::unknown(
        victory_metal::macos::bindings::ReflectedStage::Fragment,
    );
    let refusal = manifest
        .preflight(|_| true)
        .expect_err("an unproven declaration must refuse");
    assert_eq!(refusal.class, "binding_unproven");
    assert!(refusal.reason().contains("cannot be proven"));
}

#[test]
fn the_heap_refusals_carry_their_exact_class() {
    let mut fragment = BindingManifest::from_layout(&layout(
        victory_metal::macos::bindings::ReflectedStage::Fragment,
    ));
    fragment.require(BindingRole::SamplerHeap, SAMPLER_DESCRIPTOR_HEAP_BUFFER_INDEX);
    let refusal = fragment
        .preflight(|entry| entry.role == BindingRole::TopLevelArgumentBuffer)
        .expect_err("sampler heap supplied nowhere");
    assert_eq!(
        refusal.class_line(),
        "binding_missing:sampler_heap@fragment:1"
    );

    let mut compute = BindingManifest::from_layout(&layout(
        victory_metal::macos::bindings::ReflectedStage::Compute,
    ));
    compute.require(
        BindingRole::ResourceHeap,
        RESOURCE_DESCRIPTOR_HEAP_BUFFER_INDEX,
    );
    let refusal = compute
        .preflight(|entry| entry.role == BindingRole::TopLevelArgumentBuffer)
        .expect_err("resource heap supplied nowhere");
    assert_eq!(
        refusal.class_line(),
        "binding_missing:resource_heap@compute:0"
    );
}

#[test]
fn a_kind_code_can_never_become_a_bind_index() {
    use victory_metal::macos::bindings::validate_metal_buffer_index;
    for index in 0..=30 {
        assert_eq!(validate_metal_buffer_index(index).ok(), Some(index));
    }
    for index in [31, 0xFF04, 65_284] {
        assert!(validate_metal_buffer_index(index).is_err());
    }
}

// ---------------------------------------------------------------------------
// Objective-C / Metal FFI
// ---------------------------------------------------------------------------

type Id = *mut c_void;
type Sel = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct MTLSize {
    width: usize,
    height: usize,
    depth: usize,
}

unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn MTLCreateSystemDefaultDevice() -> Id;
    fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *mut c_void,
        destructor: *mut c_void,
    ) -> Id;
}

unsafe fn class(name: &CStr) -> Id {
    unsafe { objc_getClass(name.as_ptr()) }
}

unsafe fn sel(name: &CStr) -> Sel {
    unsafe { sel_registerName(name.as_ptr()) }
}

fn send<T>(receiver: Id, selector: Sel, args: T::Args) -> T::Out
where
    T: SendSignature,
{
    T::send(receiver, selector, args)
}

trait SendSignature {
    type Args;
    type Out;
    fn send(receiver: Id, selector: Sel, args: Self::Args) -> Self::Out;
}

macro_rules! signature {
    ($name:ident, [$($ident:ident : $arg:ty),*], $out:ty) => {
        #[allow(non_camel_case_types)]
        struct $name;
        impl SendSignature for $name {
            type Args = ($($arg,)*);
            type Out = $out;
            #[allow(clippy::too_many_arguments)]
            fn send(receiver: Id, selector: Sel, args: Self::Args) -> Self::Out {
                let ($($ident,)*) = args;
                let function: unsafe extern "C" fn(Id, Sel, $($arg),*) -> $out =
                    unsafe { std::mem::transmute(objc_msgSend as *const ()) };
                unsafe { function(receiver, selector, $($ident),*) }
            }
        }
    };
}

signature!(MsgId, [], Id);
signature!(MsgUsize, [], usize);
signature!(MsgU64, [], u64);
signature!(MsgPtr, [], *mut u8);
signature!(MsgVoid, [], ());
signature!(MsgIdId, [a: Id], Id);
signature!(MsgIdErr, [a: Id, err: *mut Id], Id);
signature!(MsgIdUsize, [a: usize], Id);
signature!(MsgVoidId, [a: Id], ());
signature!(MsgVoidUsize, [a: usize], ());
signature!(MsgVoidIdUsizeUsize, [a: Id, b: usize, c: usize], ());
signature!(MsgVoidUsizeUsizeUsize, [a: usize, b: usize, c: usize], ());
signature!(MsgIdUsizeUsize, [a: usize, b: usize], Id);
signature!(MsgVoidMTLSizeMTLSize, [a: MTLSize, b: MTLSize], ());

fn nsstring(text: &str) -> Id {
    let cls = unsafe { class(c"NSString") };
    let string = CString::new(text).expect("no NUL");
    unsafe {
        let alloc: Id = send::<MsgId>(cls, sel(c"alloc"), ());
        send::<MsgIdId>(alloc, sel(c"initWithUTF8String:"), (string.as_ptr() as Id,))
    }
}

fn compile_msl(dir: &std::path::Path, name: &str, source: &str) -> Option<Vec<u8>> {
    let src = dir.join(format!("{name}.metal"));
    let air = dir.join(format!("{name}.air"));
    let lib = dir.join(format!("{name}.metallib"));
    std::fs::write(&src, source).ok()?;
    let status = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-c", "-o"])
        .arg(&air)
        .arg(&src)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    let status = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib", "-o"])
        .arg(&lib)
        .arg(&air)
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    std::fs::read(lib).ok()
}

struct Metal {
    device: Id,
    queue: Id,
    _pool: Id,
}

impl Metal {
    fn new() -> Option<Self> {
        unsafe {
            let pool: Id = send::<MsgId>(class(c"NSAutoreleasePool"), sel(c"new"), ());
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return None;
            }
            let queue = send::<MsgId>(device, sel(c"newCommandQueue"), ());
            if queue.is_null() {
                return None;
            }
            Some(Self {
                device,
                queue,
                _pool: pool,
            })
        }
    }

    fn library(&self, bytes: &[u8]) -> Id {
        unsafe {
            let data = dispatch_data_create(
                bytes.as_ptr().cast(),
                bytes.len(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            assert!(!data.is_null());
            let mut error: Id = std::ptr::null_mut();
            let library = send::<MsgIdErr>(
                self.device,
                sel(c"newLibraryWithData:error:"),
                (data, &mut error),
            );
            assert!(
                !library.is_null(),
                "library load failed: {}",
                if error.is_null() {
                    "unknown".to_string()
                } else {
                    let desc = send::<MsgId>(error, sel(c"localizedDescription"), ());
                    if desc.is_null() {
                        "unknown".to_string()
                    } else {
                        let utf8 = send::<MsgPtr>(desc, sel(c"UTF8String"), ());
                        if utf8.is_null() {
                            "unknown".to_string()
                        } else {
                            CStr::from_ptr(utf8.cast())
                                .to_string_lossy()
                                .into_owned()
                        }
                    }
                }
            );
            library
        }
    }

    fn function(&self, library: Id, name: &str) -> Id {
        let name = nsstring(name);
        unsafe {
            let function = send::<MsgIdId>(
                library,
                sel(c"newFunctionWithName:"),
                (name,),
            );
            assert!(!function.is_null(), "missing function");
            function
        }
    }

    fn buffer(&self, len: usize) -> Id {
        unsafe {
            let buffer = send::<MsgIdUsizeUsize>(
                self.device,
                sel(c"newBufferWithLength:options:"),
                (len.max(4), 0),
            );
            assert!(!buffer.is_null(), "buffer allocation");
            buffer
        }
    }

    fn gpu_address(&self, buffer: Id) -> u64 {
        unsafe { send::<MsgU64>(buffer, sel(c"gpuAddress"), ()) }
    }

    fn write(&self, buffer: Id, bytes: &[u8]) {
        unsafe {
            let contents = send::<MsgPtr>(buffer, sel(c"contents"), ());
            assert!(!contents.is_null());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents, bytes.len());
        }
    }

    fn read(&self, buffer: Id, len: usize) -> Vec<u8> {
        unsafe {
            let contents = send::<MsgPtr>(buffer, sel(c"contents"), ());
            assert!(!contents.is_null());
            std::slice::from_raw_parts(contents, len).to_vec()
        }
    }

    fn render_pipeline(&self, vertex: Id, fragment: Id) -> Id {
        unsafe {
            let class = class(c"MTLRenderPipelineDescriptor");
            let descriptor: Id = send::<MsgId>(class, sel(c"new"), ());
            send::<MsgVoidId>(descriptor, sel(c"setVertexFunction:"), (vertex,));
            send::<MsgVoidId>(descriptor, sel(c"setFragmentFunction:"), (fragment,));
            let attachments = send::<MsgId>(descriptor, sel(c"colorAttachments"), ());
            let attachment =
                send::<MsgIdUsize>(attachments, sel(c"objectAtIndexedSubscript:"), (0,));
            // MTLPixelFormatRGBA8Unorm = 70.
            send::<MsgVoidUsize>(attachment, sel(c"setPixelFormat:"), (70,));
            let mut error: Id = std::ptr::null_mut();
            let pipeline = send::<MsgIdErr>(
                self.device,
                sel(c"newRenderPipelineStateWithDescriptor:error:"),
                (descriptor, &mut error),
            );
            assert!(!pipeline.is_null(), "render pipeline creation failed");
            pipeline
        }
    }

    fn compute_pipeline(&self, function: Id) -> Id {
        unsafe {
            let mut error: Id = std::ptr::null_mut();
            let pipeline = send::<MsgIdErr>(
                self.device,
                sel(c"newComputePipelineStateWithFunction:error:"),
                (function, &mut error),
            );
            assert!(!pipeline.is_null(), "compute pipeline creation failed");
            pipeline
        }
    }

    fn target_texture(&self) -> Id {
        unsafe {
            let cls = class(c"MTLTextureDescriptor");
            let descriptor = texture_descriptor(cls, 70, 1, 1);
            // MTLTextureUsageRenderTarget = 4; the default is ShaderRead only.
            send::<MsgVoidUsize>(descriptor, sel(c"setUsage:"), (4,));
            let texture = send::<MsgIdId>(
                self.device,
                sel(c"newTextureWithDescriptor:"),
                (descriptor,),
            );
            assert!(!texture.is_null(), "target texture");
            texture
        }
    }

    fn check(&self, command: Id) {
        unsafe {
            send::<MsgVoid>(command, sel(c"waitUntilCompleted"), ());
            let status = send::<MsgUsize>(command, sel(c"status"), ());
            if status != 4 {
                let error = send::<MsgId>(command, sel(c"error"), ());
                panic!("command buffer failed with status {status}: {error:?}");
            }
        }
    }
}

fn texture_descriptor(cls: Id, format: usize, width: usize, height: usize) -> Id {
    // `+texture2DDescriptorWithPixelFormat:width:height:mipmapped:` takes three
    // NSUInteger arguments.
    let f: unsafe extern "C" fn(Id, Sel, usize, usize, usize, bool) -> Id =
        unsafe { std::mem::transmute(objc_msgSend as *const ()) };
    unsafe { f(cls, sel(c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:"), format, width, height, false) }
}

#[test]
#[ignore = "GPU hardware test; run under MTL_DEBUG_LAYER=1 and the GPU lock"]
fn fragment_argument_buffer_at_index_one_reads_the_heap_value() {
    let scratch = std::env::temp_dir().join(format!("victory-c70b-frag-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("scratch");
    let Some(metallib) = compile_msl(&scratch, "frag", FRAGMENT_MSL) else {
        eprintln!("skipping C70B fragment argument-buffer proof: xcrun metal unavailable");
        let _ = std::fs::remove_dir_all(&scratch);
        return;
    };
    let Some(metal) = Metal::new() else {
        eprintln!("skipping C70B fragment argument-buffer proof: no Metal device");
        let _ = std::fs::remove_dir_all(&scratch);
        return;
    };
    let library = metal.library(&metallib);
    let vertex = metal.function(library, "vmain");
    let fragment = metal.function(library, "fmain");
    let pipeline = metal.render_pipeline(vertex, fragment);
    let target = metal.target_texture();

    // Source data and the shared result buffer.
    let source = metal.buffer(4);
    metal.write(source, &MAGIC.to_le_bytes());
    let result = metal.buffer(4);
    metal.write(result, &0u32.to_le_bytes());

    // The two argument buffers: index 0 carries the result pointer, index 1
    // carries the heap's real source `gpuAddress`. A zeroed index 1 would make
    // the shader read address 0, so a non-zero readback proves the real bind.
    let result_arg = metal.buffer(8);
    metal.write(result_arg, &metal.gpu_address(result).to_le_bytes());
    let heap_arg = metal.buffer(8);
    metal.write(heap_arg, &metal.gpu_address(source).to_le_bytes());

    unsafe {
        let pass_class = class(c"MTLRenderPassDescriptor");
        let pass: Id = send::<MsgId>(pass_class, sel(c"new"), ());
        let colors = send::<MsgId>(pass, sel(c"colorAttachments"), ());
        let color = send::<MsgIdUsize>(colors, sel(c"objectAtIndexedSubscript:"), (0,));
        send::<MsgVoidId>(color, sel(c"setTexture:"), (target,));
        send::<MsgVoidUsize>(color, sel(c"setLoadAction:"), (2,)); // Clear
        send::<MsgVoidUsize>(color, sel(c"setStoreAction:"), (1,)); // Store

        let command = send::<MsgId>(metal.queue, sel(c"commandBuffer"), ());
        assert!(!command.is_null());
        let encoder = send::<MsgIdId>(
            command,
            sel(c"renderCommandEncoderWithDescriptor:"),
            (pass,),
        );
        assert!(!encoder.is_null());
        send::<MsgVoidId>(encoder, sel(c"setRenderPipelineState:"), (pipeline,));
        send::<MsgVoidIdUsizeUsize>(
            encoder,
            sel(c"setFragmentBuffer:offset:atIndex:"),
            (result_arg, 0, 0),
        );
        send::<MsgVoidIdUsizeUsize>(
            encoder,
            sel(c"setFragmentBuffer:offset:atIndex:"),
            (heap_arg, 0, 1),
        );
        send::<MsgVoidUsizeUsizeUsize>(
            encoder,
            sel(c"drawPrimitives:vertexStart:vertexCount:"),
            (3, 0, 3),
        );
        send::<MsgVoid>(encoder, sel(c"endEncoding"), ());
        send::<MsgVoid>(command, sel(c"commit"), ());
        metal.check(command);
    }

    let readback = metal.read(result, 4);
    let value = u32::from_le_bytes(readback.try_into().expect("four bytes"));
    assert_eq!(
        value, MAGIC,
        "the fragment shader must read the heap value through buffer(1)"
    );

    // Removing the supply is refused by name before any encoder call. The
    // manifest declares the sampler heap as required once a slice is supplied;
    // with no slice the preflight refuses instead of binding zeros.
    let mut manifest = BindingManifest::from_layout(&layout(
        victory_metal::macos::bindings::ReflectedStage::Fragment,
    ));
    manifest.require(BindingRole::SamplerHeap, SAMPLER_DESCRIPTOR_HEAP_BUFFER_INDEX);
    let refusal = manifest
        .preflight(|entry| entry.role == BindingRole::TopLevelArgumentBuffer)
        .expect_err("a required heap with no supply must refuse");
    assert_eq!(
        refusal.class_line(),
        "binding_missing:sampler_heap@fragment:1"
    );

    let _ = std::fs::remove_dir_all(&scratch);
    eprintln!("C70B fragment proof: buffer(1) heap value read back = 0x{value:08x}");
}

#[test]
#[ignore = "GPU hardware test; run under MTL_DEBUG_LAYER=1 and the GPU lock"]
fn compute_resource_heap_argument_buffer_reads_the_heap_value() {
    let scratch = std::env::temp_dir().join(format!("victory-c70b-comp-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("scratch");
    let Some(metallib) = compile_msl(&scratch, "comp", COMPUTE_MSL) else {
        eprintln!("skipping C70B compute argument-buffer proof: xcrun metal unavailable");
        let _ = std::fs::remove_dir_all(&scratch);
        return;
    };
    let Some(metal) = Metal::new() else {
        eprintln!("skipping C70B compute argument-buffer proof: no Metal device");
        let _ = std::fs::remove_dir_all(&scratch);
        return;
    };
    let library = metal.library(&metallib);
    let function = metal.function(library, "csmain");
    let pipeline = metal.compute_pipeline(function);

    let source = metal.buffer(4);
    metal.write(source, &MAGIC.to_le_bytes());
    let out = metal.buffer(4);
    metal.write(out, &0u32.to_le_bytes());
    let heap_arg = metal.buffer(8);
    metal.write(heap_arg, &metal.gpu_address(source).to_le_bytes());

    unsafe {
        let command = send::<MsgId>(metal.queue, sel(c"commandBuffer"), ());
        assert!(!command.is_null());
        let encoder = send::<MsgId>(command, sel(c"computeCommandEncoder"), ());
        assert!(!encoder.is_null());
        send::<MsgVoidId>(encoder, sel(c"setComputePipelineState:"), (pipeline,));
        send::<MsgVoidIdUsizeUsize>(
            encoder,
            sel(c"setBuffer:offset:atIndex:"),
            (heap_arg, 0, 0),
        );
        send::<MsgVoidIdUsizeUsize>(encoder, sel(c"setBuffer:offset:atIndex:"), (out, 0, 1));
        send::<MsgVoidMTLSizeMTLSize>(
            encoder,
            sel(c"dispatchThreads:threadsPerThreadgroup:"),
            (
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            ),
        );
        send::<MsgVoid>(encoder, sel(c"endEncoding"), ());
        send::<MsgVoid>(command, sel(c"commit"), ());
        metal.check(command);
    }

    let value = u32::from_le_bytes(metal.read(out, 4).try_into().expect("four bytes"));
    assert_eq!(
        value, MAGIC,
        "the kernel must read the resource heap value through buffer(0)"
    );

    let mut manifest = BindingManifest::from_layout(&layout(
        victory_metal::macos::bindings::ReflectedStage::Compute,
    ));
    manifest.require(
        BindingRole::ResourceHeap,
        RESOURCE_DESCRIPTOR_HEAP_BUFFER_INDEX,
    );
    let refusal = manifest
        .preflight(|entry| entry.role == BindingRole::TopLevelArgumentBuffer)
        .expect_err("a required resource heap with no supply must refuse");
    assert_eq!(
        refusal.class_line(),
        "binding_missing:resource_heap@compute:0"
    );

    let _ = std::fs::remove_dir_all(&scratch);
    eprintln!("C70B compute proof: buffer(0) heap value read back = 0x{value:08x}");
}
