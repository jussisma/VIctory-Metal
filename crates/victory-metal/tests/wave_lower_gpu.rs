//! Lane-tagged hardware proof for the wave64 lowering (`emit::lower::halves`
//! and `emit::lower::barriers`).
//!
//! Each test builds a synthetic console compute shader with the same
//! hand-encoded GFX10 words the `victory-shader` emit tests use (a root table
//! load, a UAV store, and the console's own ballot, lane-read, reduction,
//! prefix and LDS sequences), translates it through `victory_shader::emit` to
//! DXIL, converts the DXIL with Apple's IRConverter, dispatches the console
//! threadgroup on the Metal GPU, and asserts every lane's tagged dwords equal
//! the console semantics computed in Rust.
//!
//! # Binding the converted shader
//!
//! The emitted DXIL reads its UAV through the console's root table, so
//! IRConverter's converted function does not take the UAV at
//! `[[buffer(0)]]`. Its AIR takes two implicit buffers:
//!
//! ```text
//! buffer(0) = resource descriptor heap argument buffer, 24-byte descriptors;
//!             the shader loads the buffer's device address from descriptor
//!             index ((user_data[0] + 0x40) >> 5)
//! buffer(2) = top-level global argument buffer; field 0 is the CBV descriptor
//!             whose first dword is the device address of the user-data block
//!             (dword 0: the table's first descriptor byte offset in the heap)
//! ```
//!
//! Reflection (`IRShaderReflectionCopyJSONString`, captured from this exact
//! conversion) reports one entry: `{"EltOffset":0,"Size":24,"Slot":0,
//! "Space":0,"Type":"CBV"}`. The harness builds that layout with
//! [`RootSignatureLayout`], binds the user-data constant block through
//! [`ArgumentBufferEncoder`] (root CBV), fills the descriptor heap entry and
//! binds it at `buffer(0)` itself, and dispatches the console threadgroup.
//!
//! IRConverter's `libmetalirconverter.dylib` is x86_64-only, so on Apple
//! Silicon the conversion runs in the separate x86_64 `victory-irconverter`
//! worker under Rosetta 2 (`ProcessWorker`) and the in-process reflection call
//! cannot load the dylib; the layout then comes from
//! [`RootSignatureLayout::from_parameters`] with the reflected shape above.
//! Build the worker once:
//!
//! ```sh
//! cargo build -p victory-metal --bin victory-irconverter --target x86_64-apple-darwin
//! ```
//!
//! The hardware tests are `#[ignore]`d because the GPU is shared; run them one
//! at a time with `--ignored --test-threads=1`.

#![cfg(target_os = "macos")]

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::ptr::null_mut;

use victory_metal::VmBufferId;
use victory_metal::macos::bindings::{
    ArgumentBufferEncoder, BufferBinding, EncoderKind, ReflectedStage, ResourceUsage,
    RootParameterKind, RootParameterSpec, RootSignatureLayout,
};
use victory_metal::macos::cache::TranslationOptions;
use victory_metal::macos::irconverter::{
    ProcessWorker, convert_dxil_to_metallib_with_reflection, translate_dxil_with,
};
use victory_shader::emit::{self, Options};
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use victory_shader::{dxbc, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)

/// `s[40:43]`: the raw UAV at table dword 16 (s0 is the table's address).
const PROLOGUE: [u32; 5] = [
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0A02,
    0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
    S_WAITCNT_LGKM,
];

/// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn store(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// An empty DXBC container: `emit` reads only signature parts, and a compute
/// shader has none. The bytes are the minimum `Container::parse` accepts.
fn empty_container() -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// Emits the DXIL for `options` (no IRConverter, no GPU work).
fn emitted_dxil(
    words: &[u32],
    threads: u32,
    lds_bytes: u32,
    options: Options,
) -> Result<Vec<u8>, victory_shader::ShaderError> {
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8),
            range(ResourceType::Srv, 8, 4),
            range(ResourceType::Uav, 16, 4),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    emitted_dxil_native(&native, options)
}

/// [`emitted_dxil`] for a program with its own layout (a raw root UAV).
fn emitted_dxil_native(
    native: &NativeProgram,
    options: Options,
) -> Result<Vec<u8>, victory_shader::ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let raised = io::raise(&p, native).expect("io::raise");
    let bytes = empty_container();
    let c = dxbc::Container::parse(&bytes).expect("empty container");
    let host = emit::emit_with(&c, native, &p, &st, &raised, &res, options)?;
    assert!(
        host.dxil.windows(4).any(|w| w == b"DXIL"),
        "emitted container has no DXIL part"
    );
    Ok(host.dxil)
}

/// A wave64 compute program writing `per_lane` dwords per thread at `l * 32`
/// through the root table's UAV, lowered for a host of 32-lane waves
/// (`host_wave32`, with `narrow_waves` as given).
fn lowered_dxil(words: &[u32], threads: u32, lds_bytes: u32, narrow_waves: bool) -> Vec<u8> {
    emitted_dxil(
        words,
        threads,
        lds_bytes,
        Options {
            host_wave32: true,
            narrow_waves,
            ..Options::default()
        },
    )
    .expect("the wave64 program lowers for a 32-lane host")
}

/// The x86_64 Rosetta converter worker and the x86_64 IRConverter library.
fn converter() -> Result<(PathBuf, PathBuf), String> {
    let worker = std::env::var_os("VICTORY_IRCONVERTER_WORKER")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let p = workspace_root()?.join("target/x86_64-apple-darwin/debug/victory-irconverter");
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            "no x86_64 victory-irconverter worker: build it with \
             `cargo build -p victory-metal --bin victory-irconverter \
             --target x86_64-apple-darwin` or set VICTORY_IRCONVERTER_WORKER"
                .to_string()
        })?;
    let lib = std::env::var_os("VICTORY_METAL_IRCONVERTER")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            std::env::var_os("D3DMETAL_RES")
                .map(|r| PathBuf::from(r).join("libmetalirconverter.dylib"))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            let p = PathBuf::from(std::env::var_os("HOME")?).join(
                "Library/Caches/victory-macos/target/wine-cx/lib/external/\
                 D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib",
            );
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            "no libmetalirconverter.dylib (set VICTORY_METAL_IRCONVERTER or D3DMETAL_RES)"
                .to_string()
        })?;
    Ok((worker, lib))
}

fn workspace_root() -> Option<PathBuf> {
    // `CARGO_MANIFEST_DIR` is `crates/victory-metal`; the workspace is two up.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
}

/// Converted metallib and the root-signature layout it was built for.
struct Converted {
    metallib: Vec<u8>,
    layout: RootSignatureLayout,
}

/// The layout reflected for these fixtures' converted program.
///
/// Captured with `convert_dxil_to_metallib_with_reflection` on the same
/// emitted DXIL (x86_64): `TopLevelArgumentBuffer` is one entry,
/// `{"EltOffset":0,"Size":24,"Slot":0,"Space":0,"Type":"CBV"}`. The
/// converter reads field 0 as the device address of the user-data block; its
/// 24-byte extent is the converter's descriptor struct, of which only the
/// 8-byte address is used.
fn reflected_layout() -> RootSignatureLayout {
    RootSignatureLayout::from_parameters(
        ReflectedStage::Compute,
        &[RootParameterSpec {
            kind: RootParameterKind::ConstantBufferView,
            size: 0,
            register: 0,
            space: 0,
        }],
    )
    .expect("one root CBV describes the converted program")
}

/// Converts the emitted DXIL and returns its metallib with the root layout.
fn convert(dxil: &[u8]) -> Result<Converted, String> {
    let (worker_path, lib) = converter()?;
    // An x86_64 process can load the converter and read its reflection. On
    // Apple Silicon the dylib is x86_64-only, so the Rosetta worker converts
    // and the layout is the reflected shape captured for this conversion.
    if let Ok(converted) = convert_dxil_to_metallib_with_reflection(dxil, "main", &lib) {
        let layout =
            RootSignatureLayout::from_converter_reflection_json(&converted.reflection_json)
                .map_err(|e| format!("converter reflection: {e}"))?;
        return Ok(Converted {
            metallib: converted.metallib.bytes,
            layout,
        });
    }
    let worker = ProcessWorker::new(worker_path, lib);
    let out = translate_dxil_with(
        None,
        &worker,
        dxil,
        "main",
        8, // compute
        None,
        &TranslationOptions::default(),
        &[],
    )
    .map_err(|e| format!("IRConverter: {e}"))?;
    Ok(Converted {
        metallib: out.metallib,
        layout: reflected_layout(),
    })
}

// ----- minimal Metal / Objective-C glue ------------------------------------

type Id = *mut c_void;
type Sel = *mut c_void;

/// Apple `MTLSize` (`NSUInteger width, height, depth`).
#[repr(C)]
#[derive(Clone, Copy)]
struct MTLSize {
    width: usize,
    height: usize,
    depth: usize,
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend();
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[link(name = "System")]
unsafe extern "C" {
    fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *mut c_void,
        destructor: *mut c_void,
    ) -> Id;
}

fn sel(name: &CStr) -> Sel {
    // SAFETY: `name` is a valid NUL-terminated C string.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// `MTLResourceStorageModeShared` (0): CPU-visible unified memory.
const STORAGE_MODE_SHARED: usize = 0;

/// Descriptor stride of the converted resource descriptor heap.
const DESCRIPTOR_BYTES: usize = 24;

/// Descriptor the converted shader loads: `(user_data[0] + 0x40) >> 5`.
const DESCRIPTOR_INDEX: usize = 2;

unsafe fn send_id0(target: Id, s: Sel) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel) -> Id;
    // SAFETY: caller supplies a live receiver and a selector returning an object.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_id1(target: Id, s: Sel, a0: Id) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, Id) -> Id;
    // SAFETY: caller supplies a live receiver and one object argument.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0)
    }
}

unsafe fn send_id_err(target: Id, s: Sel, a0: Id, err: *mut Id) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id;
    // SAFETY: caller supplies a live receiver and an `NSError **` slot.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0, err)
    }
}

unsafe fn send_id_cstr(target: Id, s: Sel, text: *const c_char) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, *const c_char) -> Id;
    // SAFETY: caller supplies a live receiver and a NUL-terminated C string.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, text)
    }
}

unsafe fn send_id_len_options(target: Id, s: Sel, len: usize, options: usize) -> Id {
    type Fn = unsafe extern "C" fn(Id, Sel, usize, usize) -> Id;
    // SAFETY: caller supplies a live receiver and two integer arguments.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, len, options)
    }
}

unsafe fn send_void0(target: Id, s: Sel) {
    type Fn = unsafe extern "C" fn(Id, Sel);
    // SAFETY: caller supplies a live receiver and a void selector.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s);
    }
}

unsafe fn send_void1(target: Id, s: Sel, a0: Id) {
    type Fn = unsafe extern "C" fn(Id, Sel, Id);
    // SAFETY: caller supplies a live receiver and one object argument.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s, a0);
    }
}

unsafe fn send_set_buffer(encoder: Id, buffer: Id, offset: usize, index: usize) {
    type Fn = unsafe extern "C" fn(Id, Sel, Id, usize, usize);
    // SAFETY: caller supplies a live compute encoder and buffer.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(
            encoder,
            sel(c"setBuffer:offset:atIndex:"),
            buffer,
            offset,
            index,
        );
    }
}

unsafe fn send_dispatch(encoder: Id, grid: MTLSize, group: MTLSize) {
    type Fn = unsafe extern "C" fn(Id, Sel, MTLSize, MTLSize);
    // SAFETY: caller supplies a live compute encoder and positive sizes.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(
            encoder,
            sel(c"dispatchThreads:threadsPerThreadgroup:"),
            grid,
            group,
        );
    }
}

unsafe fn send_usize0(target: Id, s: Sel) -> usize {
    type Fn = unsafe extern "C" fn(Id, Sel) -> usize;
    // SAFETY: caller supplies a live receiver and a selector returning NSUInteger.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_u64_0(target: Id, s: Sel) -> u64 {
    type Fn = unsafe extern "C" fn(Id, Sel) -> u64;
    // SAFETY: caller supplies a live receiver and a selector returning uint64_t.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_ptr0(target: Id, s: Sel) -> *mut c_void {
    type Fn = unsafe extern "C" fn(Id, Sel) -> *mut c_void;
    // SAFETY: caller supplies a live receiver and a selector returning a pointer.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

unsafe fn send_cstr0(target: Id, s: Sel) -> *const c_char {
    type Fn = unsafe extern "C" fn(Id, Sel) -> *const c_char;
    // SAFETY: caller supplies a live receiver and a selector returning a C string.
    unsafe {
        let f: Fn = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(target, s)
    }
}

struct AutoreleasePool {
    token: *mut c_void,
}

impl AutoreleasePool {
    fn new() -> Self {
        // SAFETY: pushing an autorelease pool is valid on any OS thread.
        let token = unsafe { objc_autoreleasePoolPush() };
        Self { token }
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        if !self.token.is_null() {
            // SAFETY: `token` came from the matching push on this thread.
            unsafe { objc_autoreleasePoolPop(self.token) };
        }
    }
}

fn nsstring(text: &str) -> Id {
    let text = CString::new(text).expect("entry name has no NUL");
    // SAFETY: `objc_getClass` returns the class object for a valid name.
    let cls = unsafe { objc_getClass(c"NSString".as_ptr()) };
    assert!(!cls.is_null(), "no NSString class");
    // SAFETY: `cls` is `NSString` and `text` is a valid C string.
    let string = unsafe { send_id_cstr(cls, sel(c"stringWithUTF8String:"), text.as_ptr()) };
    assert!(!string.is_null(), "NSString creation failed");
    string
}

fn nserror_message(error: Id) -> String {
    if error.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `error` is an `NSError *`; `localizedDescription` returns an autoreleased string.
    let description = unsafe { send_id0(error, sel(c"localizedDescription")) };
    if description.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `description` is an `NSString *`; `UTF8String` is valid inside the pool.
    let utf8 = unsafe { send_cstr0(description, sel(c"UTF8String")) };
    if utf8.is_null() {
        return "unknown Metal error".to_string();
    }
    // SAFETY: `UTF8String` returns a NUL-terminated C string.
    unsafe { CStr::from_ptr(utf8) }
        .to_string_lossy()
        .into_owned()
}

/// A Metal device and command queue created for one dispatch.
struct Gpu {
    device: Id,
    queue: Id,
}

impl Gpu {
    fn new() -> Self {
        // SAFETY: `MTLCreateSystemDefaultDevice` has no preconditions.
        let device = unsafe { MTLCreateSystemDefaultDevice() };
        assert!(!device.is_null(), "no Metal device");
        // SAFETY: `device` is a live `MTLDevice`; `newCommandQueue` returns +1.
        let queue = unsafe { send_id0(device, sel(c"newCommandQueue")) };
        assert!(!queue.is_null(), "no Metal command queue");
        Self { device, queue }
    }
}

fn shared_buffer(gpu: &Gpu, len: usize) -> Id {
    // SAFETY: `gpu.device` is live; shared storage is CPU-visible.
    let buffer = unsafe {
        send_id_len_options(
            gpu.device,
            sel(c"newBufferWithLength:options:"),
            len.max(16),
            STORAGE_MODE_SHARED,
        )
    };
    assert!(!buffer.is_null(), "Metal buffer allocation failed");
    buffer
}

fn contents(buffer: Id) -> *mut u8 {
    // SAFETY: `buffer` is a live shared-storage `MTLBuffer`.
    let ptr = unsafe { send_ptr0(buffer, sel(c"contents")) };
    assert!(!ptr.is_null(), "Metal buffer has no CPU-visible contents");
    ptr.cast::<u8>()
}

fn write_u64(buffer: Id, offset: usize, value: u64) {
    // SAFETY: the caller keeps `offset + 8` inside the allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(
            value.to_le_bytes().as_ptr(),
            contents(buffer).add(offset),
            8,
        )
    };
}

fn gpu_address(buffer: Id) -> u64 {
    // SAFETY: `buffer` is a live `MTLBuffer`.
    unsafe { send_u64_0(buffer, sel(c"gpuAddress")) }
}

fn new_library(gpu: &Gpu, metallib: &[u8]) -> Id {
    // SAFETY: `metallib` is valid for its length during the call; a null queue
    // and destructor request the copying path.
    let data = unsafe {
        dispatch_data_create(
            metallib.as_ptr().cast(),
            metallib.len(),
            null_mut(),
            null_mut(),
        )
    };
    assert!(!data.is_null(), "dispatch_data_create failed");
    let mut error: Id = null_mut();
    // SAFETY: `gpu.device` is live, `data` is a dispatch data object and
    // `error` receives an `NSError *`.
    let library = unsafe {
        send_id_err(
            gpu.device,
            sel(c"newLibraryWithData:error:"),
            data,
            &mut error,
        )
    };
    assert!(
        !library.is_null(),
        "load converted metallib: {}",
        nserror_message(error)
    );
    library
}

fn new_function(library: Id, entry: &str) -> Id {
    let name = nsstring(entry);
    // SAFETY: `library` is a live `MTLLibrary` and `name` an `NSString`.
    let function = unsafe { send_id1(library, sel(c"newFunctionWithName:"), name) };
    assert!(!function.is_null(), "entry point `{entry}` not found");
    function
}

fn new_compute_pipeline(gpu: &Gpu, function: Id) -> Id {
    let mut error: Id = null_mut();
    // SAFETY: `gpu.device` is live and `function` is a live `MTLFunction`.
    let pipeline = unsafe {
        send_id_err(
            gpu.device,
            sel(c"newComputePipelineStateWithFunction:error:"),
            function,
            &mut error,
        )
    };
    assert!(
        !pipeline.is_null(),
        "compute pipeline: {}",
        nserror_message(error)
    );
    pipeline
}

fn check_completion(command_buffer: Id) {
    // SAFETY: `command_buffer` has completed via `waitUntilCompleted`.
    let status = unsafe { send_usize0(command_buffer, sel(c"status")) };
    if status != 4 {
        // SAFETY: `error` returns null or an autoreleased `NSError *`.
        let error = unsafe { send_id0(command_buffer, sel(c"error")) };
        panic!(
            "Metal command buffer failed (status={status}): {}",
            nserror_message(error)
        );
    }
}

/// Lowers, converts, dispatches one console threadgroup, and returns the UAV
/// words.
fn run(words: &[u32], threads: u32, lds_bytes: u32, narrow_waves: bool) -> Vec<u32> {
    let dxil = lowered_dxil(words, threads, lds_bytes, narrow_waves);
    let converted = convert(&dxil).expect("IRConverter conversion");
    dispatch(&converted, threads)
}

/// Lowers `words` as a two-slot wave64 program (32 host threads carry 64
/// console lanes), converts it, dispatches **32** host threads as one
/// threadgroup, and returns the 64 console lanes' UAV rows.
fn run_two_slot(words: &[u32]) -> Vec<u32> {
    run_two_slot_filled(words, None)
}

/// [`run_two_slot`] with the UAV pre-filled by `fill` (one dword per index of
/// its `64 * 8` dwords): the per-lane inputs a read fixture loads.
fn run_two_slot_filled(words: &[u32], fill: Option<&dyn Fn(usize) -> u32>) -> Vec<u32> {
    let dxil = emitted_dxil(
        words,
        64,
        0,
        Options {
            host_wave32: true,
            wave64_two_slot: true,
            ..Options::default()
        },
    )
    .expect("the fixture lowers as two slots");
    // A halves-admitted fixture keeps the halves lowering (bytes equal to the
    // halves result) and dispatches 64 threads, not 32. Every fixture passed
    // here must embed a shape halves refuses (the poison region), so the
    // emitted program has no group barrier.
    assert!(
        !names(&dxil, "dx.op.barrier"),
        "the two-slot fixture must be halves-refused (no barrier)"
    );
    println!("two-slot: emitted {} bytes, converting", dxil.len());
    let converted = convert(&dxil).expect("IRConverter conversion");
    println!("two-slot: converted, dispatching 32 host / 64 console lanes");
    // 64 console lanes write one row each; 32 host threads run the group.
    dispatch_filled(&converted, 32, 32, 64, fill)
}

/// Binds the converted shader's argument buffers and dispatches `threads`
/// threads as one console threadgroup.
fn dispatch(converted: &Converted, threads: u32) -> Vec<u32> {
    dispatch_with(converted, threads, threads, threads)
}

/// [`dispatch`] with the grid and threadgroup sizes and the UAV's lane count
/// independent: a two-slot program dispatches half the console lanes' threads
/// and each thread writes two rows.
fn dispatch_with(converted: &Converted, grid: u32, group: u32, lanes: u32) -> Vec<u32> {
    dispatch_filled(converted, grid, group, lanes, None)
}

/// [`dispatch_with`] whose UAV is pre-filled through `fill` (one dword per
/// index of the `lanes * 8` dwords) before the dispatch: the read fixture's
/// distinct per-lane inputs.
fn dispatch_filled(
    converted: &Converted,
    grid: u32,
    group: u32,
    lanes: u32,
    fill: Option<&dyn Fn(usize) -> u32>,
) -> Vec<u32> {
    dispatch_filled_root(converted, grid, group, lanes, fill, None)
}

/// [`dispatch_filled`] with the user data of a raw root UAV: user-data dword
/// 2 takes `root_view` (a descriptor heap index) and dword 3 its byte offset
/// in that view (zero).
fn dispatch_filled_root(
    converted: &Converted,
    grid: u32,
    group: u32,
    lanes: u32,
    fill: Option<&dyn Fn(usize) -> u32>,
    root_view: Option<u32>,
) -> Vec<u32> {
    let gpu = Gpu::new();
    let _pool = AutoreleasePool::new();
    let library = new_library(&gpu, &converted.metallib);
    let function = new_function(library, "main");
    let pipeline = new_compute_pipeline(&gpu, function);

    // One 32-byte row per console lane: the table descriptor's base address.
    let uav = shared_buffer(&gpu, lanes as usize * 32);
    // The resource descriptor heap argument buffer at `buffer(0)`.
    let heap = shared_buffer(&gpu, DESCRIPTOR_BYTES * (DESCRIPTOR_INDEX + 1));
    // User data: dword 0 is the table's first descriptor byte offset in the
    // heap (0), so the table's 0x40 load names `DESCRIPTOR_INDEX`.
    let user_data = shared_buffer(&gpu, 16);
    // SAFETY: the three buffers are at least the lengths just requested.
    unsafe {
        std::ptr::write_bytes(contents(uav), 0, lanes as usize * 32);
        std::ptr::write_bytes(contents(heap), 0, DESCRIPTOR_BYTES * (DESCRIPTOR_INDEX + 1));
        std::ptr::write_bytes(contents(user_data), 0, 16);
    }
    if let Some(index) = root_view {
        // User-data dwords 2 and 3: the heap index of the host's raw UAV view
        // of the root address, and its byte offset in that view.
        write_u64(user_data, 8, u64::from(index));
    }
    if let Some(f) = fill {
        // SAFETY: `uav` is `lanes * 32` bytes of shared storage and the fill
        // writes exactly its `lanes * 8` dwords.
        let words = unsafe {
            std::slice::from_raw_parts_mut(contents(uav).cast::<u32>(), lanes as usize * 8)
        };
        for (n, w) in words.iter_mut().enumerate() {
            *w = f(n);
        }
    }
    write_u64(heap, DESCRIPTOR_INDEX * DESCRIPTOR_BYTES, gpu_address(uav));
    let user_data_address = gpu_address(user_data);

    // SAFETY: `gpu.queue` is live; the command buffer and encoder are
    // autoreleased into `_pool` and stay alive until completion.
    let command_buffer = unsafe { send_id0(gpu.queue, sel(c"commandBuffer")) };
    assert!(!command_buffer.is_null(), "no command buffer");
    let encoder = unsafe { send_id0(command_buffer, sel(c"computeCommandEncoder")) };
    assert!(!encoder.is_null(), "no compute encoder");
    // SAFETY: `encoder` and `pipeline` are live.
    unsafe {
        send_void1(encoder, sel(c"setComputePipelineState:"), pipeline);
        send_set_buffer(encoder, heap, 0, 0);
    }

    // SAFETY: `gpu.device` and `encoder` are live for this scope.
    let mut binder = unsafe {
        ArgumentBufferEncoder::new(gpu.device, encoder, EncoderKind::Compute, &converted.layout)
    }
    .expect("compute argument-buffer encoder");
    // SAFETY: `user_data` and `uav` are live shared buffers that outlive the
    // dispatch; the bindings carry their device addresses.
    unsafe {
        binder
            .set_root_buffer_view(
                0,
                BufferBinding {
                    buffer: VmBufferId(1),
                    generation: 1,
                    address: user_data_address,
                    offset: 0,
                    length: 16,
                    registered_length: 16,
                },
                user_data,
                ResourceUsage::Read,
            )
            .expect("root CBV: the user-data block");
        binder
            .use_resource(uav, ResourceUsage::ReadWrite)
            .expect("UAV residency");
    }
    let _top_level = binder
        .bind_argument_buffer()
        .expect("top-level argument buffer must upload");

    // SAFETY: `encoder` is live; the console threadgroup is one group.
    unsafe {
        send_dispatch(
            encoder,
            MTLSize {
                width: grid as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: group as usize,
                height: 1,
                depth: 1,
            },
        );
        send_void0(encoder, sel(c"endEncoding"));
        send_void0(command_buffer, sel(c"commit"));
        send_void0(command_buffer, sel(c"waitUntilCompleted"));
    }
    check_completion(command_buffer);

    // SAFETY: the command buffer completed; `uav` is a live shared buffer of
    // `lanes * 32` bytes.
    let out = contents(uav);
    unsafe { std::slice::from_raw_parts(out.cast::<u32>(), lanes as usize * 8).to_vec() }
}

/// Per-lane console semantics for the reduction fixture.
fn console_reduction(
    threads: u32,
    l: u32,
    f: impl Fn(u32, u32) -> u32,
    input: impl Fn(u32) -> u32,
) -> u32 {
    let wave = l & !63;
    (wave + 1..(wave + 64).min(threads)).fold(input(wave), |a, t| f(a, input(t)))
}

/// Asserts each lane's `width` tagged dwords against the console model.
///
/// The fixtures write at `l * 32` bytes, so lane `l`'s dwords start at
/// `l * 8` in the UAV and `want` packs `width` dwords per lane.
fn assert_lanes(fixture: &str, got: &[u32], want: &[u32], width: usize) {
    assert!(
        width > 0 && want.len() % width == 0,
        "{fixture}: want width"
    );
    let lanes = want.len() / width;
    assert!(
        got.len() >= lanes * 8,
        "{fixture}: {} dwords for {lanes} lanes",
        got.len()
    );
    for lane in 0..lanes {
        for dword in 0..width {
            assert_eq!(
                got[lane * 8 + dword],
                want[lane * width + dword],
                "{fixture}: lane {lane}, dword {dword}"
            );
        }
    }
}

// ----- fixtures (the same words as `halves_tests`) -------------------------

const V_ADD_F32: u32 = 0x03;

/// The console compiler's whole-wave reduction by the VOP2 operation `op`,
/// one dword per thread at `l * 32`.
fn reduction(op: u32, ident: u32, input: u32) -> Vec<u32> {
    let vop2 = |word: u32| word & !(0x3F << 25) | op << 25;
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        input,       // v3 from v0
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
    ]);
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([
            vop2(0x0602_02FA),
            0xFF00_0001 | control << 8, // op v1, v1, v1 row_xmask
        ]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // op v1, v2, v1
        0xD760_000E,
        0x0001_4101,       // v_readlane_b32 s14, v1, 32
        vop2(0x0602_020E), // op v1, s14, v1
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// `v_readlane_b32` of the thread id at console lanes `k` and `s`, two dwords
/// per thread at `l * 32`.
fn lane_reads(k: u32, s: u32) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD760_000C,
        0x0001_0100 | (128 + k) << 9, // v_readlane_b32 s12, v0, k
        0xBE8D_03FF,
        s, // s_mov_b32 s13, s
        0xD760_000E,
        0x0000_1B00, // v_readlane_b32 s14, v0, s13
        0x7E02_020C, // v_mov_b32 v1, s12
        0x7E04_020E, // v_mov_b32 v2, s14
    ]);
    w.extend(store(1, 0));
    w.extend(store(2, 4));
    w.push(S_ENDPGM);
    w
}

/// The lanes below 40 as data: count, high ballot dword, compaction index, at
/// `l * 32`.
fn lanes_below() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0x7E02_020C, // v_mov_b32 v1, s12
        0x7E04_026B, // v_mov_b32 v2, vcc_hi
        0xD765_0003,
        0x0001_006A, // v_mbcnt_lo_u32_b32 v3, vcc_lo, 0
        0xD766_0003,
        0x0002_066B, // v_mbcnt_hi_u32_b32 v3, vcc_hi, v3
    ]);
    for (vdata, slot) in [(1, 0), (2, 1), (3, 2)] {
        w.extend(store(vdata, 4 * slot));
    }
    w.push(S_ENDPGM);
    w
}

/// The console's exclusive prefix sum of the thread id, one dword per thread.
fn exclusive_prefix() -> Vec<u32> {
    const EXEC: u32 = 126;
    let sop1 = |sdst: u32, op: u32, ssrc0: u32| 0xBE80_0000 | sdst << 16 | op << 8 | ssrc0;
    let vop1 = |vdst: u32, src0: u32| 0x7E00_0200 | vdst << 17 | src0;
    let add = |src0: u32| 0x4A02_0200 | src0; // v_add_nc_u32 v1, src0, v1
    let dpp = |ctrl: u32| 0xFF00_0001 | ctrl << 8; // of v1, row and bank masks 0xf
    let readlane = |lane: u32| [0xD760_0002, 0x0000_0101 | (128 + lane) << 9]; // s2, v1
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085,        // v_lshlrev_b32 v16, 5, v0
        sop1(0, 0x25, 193), // s_or_saveexec_b64 s[0:1], -1
        0xD501_0001,
        0x0002_0080, // v_cndmask_b32 v1, 0, v0, s[0:1]
    ]);
    for shift in [1, 2, 4, 8] {
        w.extend([add(0xFA), dpp(0x110 + shift)]); // v_add_nc_u32 v1, v1, v1 row_shr
    }
    // Each row's sum so far into the rows after it.
    for (last, exec_lo, exec_hi) in [
        (15, 0xFFFF_0000, 0),
        (31, 0, 0x0000_FFFF),
        (47, 0, 0xFFFF_0000),
    ] {
        w.extend(readlane(last));
        w.extend([
            sop1(EXEC, 0x03, 255),
            exec_lo,
            sop1(EXEC + 1, 0x03, 255),
            exec_hi,
        ]);
        w.push(add(2)); // v_add_nc_u32 v1, s2, v1
    }
    w.extend([
        sop1(EXEC, 0x04, 193), // s_mov_b64 exec, -1
        vop1(3, 257),          // v_mov_b32 v3, v1
        vop1(3, 0xFA),
        dpp(0x111), // v_mov_b32 v3, v1 row_shr:1
    ]);
    // The first lane of each row from the last of the row before.
    for (last, exec_lo, exec_hi) in [(15, 0x0001_0000, 0), (31, 0, 1), (47, 0, 0x0001_0000)] {
        w.extend(readlane(last));
        w.extend([
            sop1(EXEC, 0x03, 255),
            exec_lo,
            sop1(EXEC + 1, 0x03, 255),
            exec_hi,
        ]);
        w.push(vop1(3, 2)); // v_mov_b32 v3, s2
    }
    w.extend([
        sop1(EXEC, 0x04, 193), // s_mov_b64 exec, -1
        vop1(2, 128),          // v_mov_b32 v2, 0
        sop1(EXEC, 0x04, 194), // s_mov_b64 exec, -2
        vop1(2, 259),          // v_mov_b32 v2, v3
        sop1(EXEC, 0x04, 0),   // s_mov_b64 exec, s[0:1]
    ]);
    w.extend(store(2, 0));
    w.push(S_ENDPGM);
    w
}

/// A one-wave group of 64 writes its `v_mbcnt` to LDS and reads the dword of
/// the lane 32 away (the other half), synced by a group barrier.
fn lds_across_halves() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_WAITCNT_LGKM,
        0x3A08_00A0, // v_xor_b32 v4, 32, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xD8D8_0000,
        0x0300_0004, // ds_read_b32 v3, v4
        S_WAITCNT_LGKM,
    ]);
    w.extend(store(3, 0));
    w.push(S_ENDPGM);
    w
}

/// `v_readfirstlane_b32` of `v0 >> 6` (one value per console wave), at `l * 32`.
///
/// The second dword is the lane id from the two-pass `v_mbcnt` (`lo` then
/// `hi`), the same words as `halves_tests::first_lane_alike`.
fn first_lane_alike() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x2C04_0086, // v_lshrrev_b32 v2, 6, v0
        0x7E18_0502, // v_readfirstlane_b32 s12, v2
        0x7E06_020C, // v_mov_b32 v3, s12
    ]);
    w.extend(store(3, 0));
    w.extend(store(1, 4));
    w.push(S_ENDPGM);
    w
}

/// `v_cmp_gt_u32 vcc, k, v0` (the lanes whose thread id is below `k`).
fn cmp_below(k: u32) -> u32 {
    0x7D88_0000 | (128 + k)
}

/// A lane mask written in a loop whose count is one value per console wave
/// (`v0 >> 6`'s first lane), read after the loop: the console wave's 64-bit
/// mask, counted, at `l * 32`. The write's block is the loop, which the two
/// host halves need not reach the same number of times; the block the read
/// starts in is one every lane runs, so that is where the halves' ballots
/// are exchanged.
fn mask_after_a_per_wave_loop() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085,   // v_lshlrev_b32 v16, 5, v0
        0x2C04_0086,   // v_lshrrev_b32 v2, 6, v0
        0x7E2A_0502,   // v_readfirstlane_b32 s21, v2
        0xBE94_0380,   // s_mov_b32 s20, 0
        cmp_below(40), // header: v_cmp_gt_u32 vcc, 40, v0 (the mask)
        0x8014_8114,   // s_add_u32 s20, s20, 1
        0xBF0A_1514,   // s_cmp_lt_u32 s20, s21
        0xBF85_FFFC,   // s_cbranch_scc1 (back to the compare)
        0xBE8C_106A,   // s_bcnt1_i32_b64 s12, vcc
        0x7E02_020C,   // v_mov_b32 v1, s12
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// The live mask (EXEC) of a full console wave read as data, at `l * 32`: 64.
fn live_mask_read() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xBE8C_107E, // s_bcnt1_i32_b64 s12, exec
        0x7E02_020C, // v_mov_b32 v1, s12
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// A literal lane mask (`s[20:21] = -4`, 62 of 64 bits), used as a
/// `v_cndmask` predicate and read as data, at `l * 32`.
fn literal_mask_read() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xBE94_04C4, // s_mov_b64 s[20:21], -4
        0xD501_0006,
        0x0051_0280, // v_cndmask_b32 v6, 0, 1, s[20:21]
        0xBE8C_1014, // s_bcnt1_i32_b64 s12, s[20:21]
        0x7E02_020C, // v_mov_b32 v1, s12
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

// ----- the LDS, reduction, first-lane and lane-read buckets -------------

/// VOP2 opcodes of the integer reductions (see `emit::wave::Op`).
const V_ADD_U32: u32 = 0x25;
const V_MIN_U32: u32 = 0x13;
const V_MAX_U32: u32 = 0x14;
const V_AND_B32: u32 = 0x1b;
const V_OR_B32: u32 = 0x1c;
const V_XOR_B32: u32 = 0x1d;
/// `v_mov_b32 v3, v0`: the thread id as the reduction's input.
const V_MOV_V3_V0: u32 = 0x7E06_0300;
/// `v_add_nc_u32 v3, 1, v0`: 1..64, whose exclusive or is 64.
const V_ADD_V3_1_V0: u32 = 0x4A06_0081;
/// `v_xor_b32 v3, 42, v0`.
const V_XOR_V3_42_V0: u32 = 0x3A06_00AA;
/// `v_not_b32 v3, v0`.
const V_NOT_V3_V0: u32 = 0x7E06_6F00;

/// Four passes writing each lane's running sum to LDS and adding the sum of
/// the lane 32 away (the other half): the barrier each pass needs before its
/// read, and one before the next pass's write.
fn lds_in_a_loop() -> Vec<u32> {
    let body = [
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_WAITCNT_LGKM,
        0xD8D8_0000,
        0x0300_0004, // ds_read_b32 v3, v4
        S_WAITCNT_LGKM,
        0x4A02_0701, // v_add_nc_u32 v1, v1, v3
    ];
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0005,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v5, -1, 0
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0
        0x3A08_00A0, // v_xor_b32 v4, 32, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E02_0300, // v_mov_b32 v1, v0
        0xBE94_0380, // s_mov_b32 s20, 0
    ]);
    w.extend(body);
    let back = -(body.len() as i32 + 3);
    w.extend([
        0x8014_8114,                          // s_add_u32 s20, s20, 1
        0xBF0A_8414,                          // s_cmp_lt_u32 s20, 4
        0xBF85_0000 | (back as u32 & 0xFFFF), // s_cbranch_scc1 (back to the write)
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// What the console gives [`lds_in_a_loop`]: each pass, a lane's sum and
/// that of the lane 32 away both become their total.
fn console_lds_in_a_loop() -> Vec<u32> {
    let mut sum: Vec<u32> = (0..64).collect();
    for _ in 0..4 {
        sum = (0..64).map(|l| sum[l] + sum[l ^ 32]).collect();
    }
    sum
}

/// `v_readfirstlane_b32` of the thread id (a per-lane value): the console's
/// first lane is 0, in the lower half.
fn first_lane_of_the_thread_id() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0 (console lanes)
        0x7E18_0500, // v_readfirstlane_b32 s12, v0
        0x7E04_020C, // v_mov_b32 v2, s12
    ]);
    w.extend(store(2, 0));
    w.push(S_ENDPGM);
    w
}

/// `v_readlane_b32 s12, v3, s13` of a value every lane holds (`v3` = 1, the
/// lane in `s13` = 33): every lane already holds it, so no exchange.
fn lane_read_of_a_uniform_value() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0 (console lanes)
        0x7E06_0281, // v_mov_b32 v3, 1
        0xBE8D_03FF,
        33, // s_mov_b32 s13, 33
        0xD760_000C,
        0x0001_1B03, // v_readlane_b32 s12, v3, s13
        0x7E02_020C, // v_mov_b32 v1, s12
    ]);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// The CPU lowering must emit DXIL for every fixture (no translation refusal).
#[test]
fn lowered_wave_fixtures_emit_dxil() {
    let c = empty_container();
    assert_eq!(
        dxbc::Container::parse(&c)
            .expect("empty container")
            .parts
            .len(),
        0
    );
    for (name, words, threads, lds) in [
        ("reduction", reduction(V_ADD_F32, 0x80, 0x7E06_0D00), 64, 0),
        ("lane_reads", lane_reads(40, 33), 64, 0),
        ("ballot", lanes_below(), 64, 0),
        ("prefix", exclusive_prefix(), 64, 0),
        ("lds", lds_across_halves(), 64, 256),
        ("first_lane", first_lane_alike(), 128, 0),
        ("mask_after_loop", mask_after_a_per_wave_loop(), 128, 0),
        ("live_mask", live_mask_read(), 64, 0),
        ("literal_mask", literal_mask_read(), 64, 0),
        ("lds_in_a_loop", lds_in_a_loop(), 64, 256),
        ("sum_u32", reduction(V_ADD_U32, 0x80, V_MOV_V3_V0), 64, 0),
        ("min_u32", reduction(V_MIN_U32, 0xC1, V_XOR_V3_42_V0), 64, 0),
        ("max_u32", reduction(V_MAX_U32, 0x80, V_XOR_V3_42_V0), 64, 0),
        ("or_u32", reduction(V_OR_B32, 0x80, V_MOV_V3_V0), 64, 0),
        ("and_u32", reduction(V_AND_B32, 0xC1, V_NOT_V3_V0), 64, 0),
        ("xor_u32", reduction(V_XOR_B32, 0x80, V_ADD_V3_1_V0), 64, 0),
        ("first_lane_tid", first_lane_of_the_thread_id(), 64, 0),
        ("lane_read_uniform", lane_read_of_a_uniform_value(), 64, 0),
        ("lds_own_place", lds_own_place_in_a_region(), 64, 512),
        (
            "mask_joined_from_a_region",
            mask_written_in_a_region_read_at_the_join(),
            64,
            0,
        ),
        (
            "two_wave_reduction",
            reduction(V_ADD_U32, 0x80, V_MOV_V3_V0),
            128,
            0,
        ),
    ] {
        let dxil = lowered_dxil(&words, threads, lds, lds > 0);
        assert!(dxil.len() > 4, "{name}: no DXIL");
    }
}

/// ADR-025a: `narrow_waves` without `host_wave32` is refused by the emitter
/// itself, before any DXIL exists (so before any metallib or GPU work), and
/// the supported pair still emits.
#[test]
fn narrow_waves_without_host_wave32_is_refused_before_conversion() {
    for words in [lanes_below(), live_mask_read()] {
        let err = emitted_dxil(
            &words,
            64,
            0,
            Options {
                host_wave32: false,
                narrow_waves: true,
                ..Options::default()
            },
        )
        .expect_err("the unsound pair must not lower");
        let text = err.to_string();
        assert!(
            matches!(err, victory_shader::ShaderError::Options(_)),
            "expected the options refusal: {text}"
        );
        assert!(
            text.contains("narrow_waves") && text.contains("host_wave32"),
            "the refusal must name both flags: {text}"
        );
    }
    // The same program with `host_wave32` emits DXIL.
    let dxil = lowered_dxil(&lanes_below(), 64, 0, true);
    assert!(dxil.windows(4).any(|w| w == b"DXIL"));
}

/// Hardware proof: every fixture, converted and run on the Metal GPU, gives
/// the console's per-lane dwords.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn lowered_wave_patterns_run_like_the_console_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // Whole-wave sum of the thread ids (f32 bits).
    let threads = 64;
    let want: Vec<u32> = (0..threads)
        .map(|l| (console_reduction(threads, l, |a, b| a + b, |t| t) as f32).to_bits())
        .collect();
    assert_lanes(
        "reduction",
        &run(&reduction(V_ADD_F32, 0x80, 0x7E06_0D00), threads, 0, false),
        &want,
        1,
    );

    // Two lane reads of the first console wave.
    let want: Vec<u32> = (0..threads)
        .flat_map(|l| [(l & !63) + 40, (l & !63) + 33])
        .collect();
    assert_lanes(
        "lane reads",
        &run(&lane_reads(40, 33), threads, 0, false),
        &want,
        2,
    );

    // Ballot masks: count, high dword, compaction index.
    let want: Vec<u32> = (0..threads)
        .flat_map(|l| {
            let wave = l & !63;
            let below = |end: u32| 40u32.min(threads).min(end).saturating_sub(wave);
            let high = below(wave + 64).saturating_sub(32);
            [
                below(wave + 64),
                if high == 32 {
                    u32::MAX
                } else {
                    (1 << high) - 1
                },
                below(l),
            ]
        })
        .collect();
    assert_lanes("ballot", &run(&lanes_below(), threads, 0, false), &want, 3);

    // Exclusive prefix sum of the thread id.
    let want: Vec<u32> = (0..threads)
        .map(|l| {
            let (wave, k) = (l & !63, l & 63);
            wave * k + k.saturating_sub(1) * k / 2
        })
        .collect();
    assert_lanes(
        "prefix",
        &run(&exclusive_prefix(), threads, 0, false),
        &want,
        1,
    );

    // LDS after the barrier: the lane 32 away's count.
    let want: Vec<u32> = (0..threads).map(|l| (l ^ 32).min(32)).collect();
    assert_lanes(
        "lds",
        &run(&lds_across_halves(), threads, 256, true),
        &want,
        1,
    );

    // First lane of each console wave, two dwords.
    let threads = 128;
    let want: Vec<u32> = (0..threads).flat_map(|l| [l >> 6, l & 63]).collect();
    assert_lanes(
        "first lane",
        &run(&first_lane_alike(), threads, 0, false),
        &want,
        2,
    );

    // A mask written in a per-wave-count loop, read after it: each console
    // wave's mask as a count. Wave 0 (threads 0-63) has the lanes below 40;
    // wave 1 (64-127) none.
    let threads = 128;
    let want: Vec<u32> = (0..threads).map(|l| if l < 64 { 40 } else { 0 }).collect();
    assert_lanes(
        "mask after loop",
        &run(&mask_after_a_per_wave_loop(), threads, 0, false),
        &want,
        1,
    );

    // The live mask of a full console wave, read as data: 64.
    let threads = 64;
    let want: Vec<u32> = vec![64; threads as usize];
    assert_lanes(
        "live mask",
        &run(&live_mask_read(), threads, 0, false),
        &want,
        1,
    );

    // A literal mask (62 of 64 bits) read as its number: 62.
    let want: Vec<u32> = vec![62; threads as usize];
    assert_lanes(
        "literal mask",
        &run(&literal_mask_read(), threads, 0, false),
        &want,
        1,
    );
}

/// ADR-025a's supported pair, on the hardware: a 64-lane wave64 corpus mask
/// program is lowered with `host_wave32: true`, declares `WaveSize(32)` and
/// runs in halves, and every lane of both halves gets the console's dwords —
/// including the ballot's high dword, the bits 32..63 a 32-lane host would
/// lose if the pair were lowered as if it were 64 lanes.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn a_wave64_corpus_mask_runs_on_both_halves_on_metal() {
    let _ = converter().expect("IRConverter worker and library");
    let threads = 64;

    // The live mask of the whole console wave: 64 in all 64 lanes. A high
    // ballot dword read from a 32-lane host would make it 32.
    let want: Vec<u32> = vec![64; threads as usize];
    assert_lanes(
        "live mask, both halves",
        &run(&live_mask_read(), threads, 0, false),
        &want,
        1,
    );

    // Lanes below 40 as data: the count, the ballot's high dword (bits
    // 32..39 = 0xff) and each lane's compaction index.
    let want: Vec<u32> = (0..threads).flat_map(|l| [40, 0xff, l.min(40)]).collect();
    assert_lanes(
        "ballot masks, both halves",
        &run(&lanes_below(), threads, 0, false),
        &want,
        3,
    );
}

/// The LDS bucket: a group that is one console wave64, whose LDS the console
/// orders by lockstep, gets a group barrier where each host half reads what
/// the other wrote — once in one block, twice in a loop — and every lane of
/// the console threadgroup reads the console's dword.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn lds_barriers_run_like_the_console_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // One barrier between the write and the read of the other half: a lane
    // reads the count the lane 32 away wrote (`v_mbcnt`, at most 32).
    let threads = 64;
    let want: Vec<u32> = (0..threads).map(|l| (l ^ 32).min(32)).collect();
    assert_lanes(
        "lds",
        &run(&lds_across_halves(), threads, 256, true),
        &want,
        1,
    );

    // Two barriers inside the loop: before each pass's read, and before the
    // next pass's write, four passes deep.
    let want = console_lds_in_a_loop();
    assert_lanes(
        "lds in a loop",
        &run(&lds_in_a_loop(), threads, 256, true),
        &want,
        1,
    );
}

/// The reduction bucket: whole-wave sums, min and max, the bit operations
/// and the prefix sum, each taken over both 32-lane halves through the
/// group-shared exchange, give every lane the console wave64's result.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn reductions_across_halves_run_like_the_console_on_metal() {
    let _ = converter().expect("IRConverter worker and library");
    let threads = 64;

    // An unsigned sum of the thread id.
    let want: Vec<u32> = (0..threads)
        .map(|l| console_reduction(threads, l, |a, b| a + b, |t| t))
        .collect();
    assert_lanes(
        "sum",
        &run(&reduction(V_ADD_U32, 0x80, V_MOV_V3_V0), threads, 0, false),
        &want,
        1,
    );

    // The console's own f32 sum of the converted thread id.
    let want: Vec<u32> = (0..threads)
        .map(|l| (console_reduction(threads, l, |a, b| a + b, |t| t) as f32).to_bits())
        .collect();
    assert_lanes(
        "sum f32",
        &run(&reduction(V_ADD_F32, 0x80, 0x7E06_0D00), threads, 0, false),
        &want,
        1,
    );

    // Unsigned min and max of the thread id xor 42, in both halves' lanes.
    for (name, op, ident, f) in [
        ("min_u32", V_MIN_U32, 0xC1, u32::min as fn(u32, u32) -> u32),
        ("max_u32", V_MAX_U32, 0x80, u32::max as fn(u32, u32) -> u32),
    ] {
        let want: Vec<u32> = (0..threads)
            .map(|l| console_reduction(threads, l, f, |t| t ^ 42))
            .collect();
        assert_lanes(
            name,
            &run(&reduction(op, ident, V_XOR_V3_42_V0), threads, 0, false),
            &want,
            1,
        );
    }

    // The bit operations: or of 0..63, and of their complement, xor of 1..64.
    for (name, op, ident, input, f) in [
        (
            "or",
            V_OR_B32,
            0x80,
            V_MOV_V3_V0,
            (|a, b| a | b) as fn(u32, u32) -> u32,
        ),
        ("and", V_AND_B32, 0xC1, V_NOT_V3_V0, |a, b| a & b),
        ("xor", V_XOR_B32, 0x80, V_ADD_V3_1_V0, |a, b| a ^ b),
    ] {
        let input_fn = |t: u32| match name {
            "and" => !t,
            "xor" => t + 1,
            _ => t,
        };
        let want: Vec<u32> = (0..threads)
            .map(|l| console_reduction(threads, l, f, input_fn))
            .collect();
        assert_lanes(
            name,
            &run(&reduction(op, ident, input), threads, 0, false),
            &want,
            1,
        );
    }

    // The exclusive prefix sum of the thread id: the upper half adds the
    // lower half's total before its own.
    let want: Vec<u32> = (0..threads)
        .map(|l| {
            let (wave, k) = (l & !63, l & 63);
            wave * k + k.saturating_sub(1) * k / 2
        })
        .collect();
    assert_lanes(
        "prefix",
        &run(&exclusive_prefix(), threads, 0, false),
        &want,
        1,
    );
}

/// The first-lane and lane-read bucket: a value every lane holds needs no
/// exchange, a per-lane one goes through the halves' exchange, and a lane
/// read of a constant console lane, of a wave-uniform value or of each
/// lane's own index gives every lane the console's dword.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn first_lane_and_lane_reads_across_halves_run_like_the_console_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // One value per console wave (`v0 >> 6`), the same in both its halves:
    // each half keeps its own first lane (no exchange), then its `v_mbcnt`.
    let threads = 128;
    let want: Vec<u32> = (0..threads).flat_map(|l| [l >> 6, l & 63]).collect();
    assert_lanes(
        "first lane alike",
        &run(&first_lane_alike(), threads, 0, false),
        &want,
        2,
    );

    // A per-lane value: the lower half's first lane, exchanged, is 0.
    let threads = 64;
    let want = vec![0u32; threads as usize];
    assert_lanes(
        "first lane",
        &run(&first_lane_of_the_thread_id(), threads, 0, false),
        &want,
        1,
    );

    // Constant console lanes 40 and 33, both in the other half for every
    // lane of the lower one.
    let want: Vec<u32> = (0..threads).flat_map(|_| [40, 33]).collect();
    assert_lanes(
        "lane reads",
        &run(&lane_reads(40, 33), threads, 0, false),
        &want,
        2,
    );

    // A value every lane holds, read at a lane in the other half: kept as
    // it is, no exchange.
    let want = vec![1u32; threads as usize];
    assert_lanes(
        "lane read of a uniform value",
        &run(&lane_read_of_a_uniform_value(), threads, 0, false),
        &want,
        1,
    );
}

/// A lane-tagged console wave64 whose value crosses the halves twice: every
/// lane writes its own id into threadgroup memory (LDS), reads the id of the
/// lane 32 away — the other host half — after a group barrier, and sums the
/// ids over both halves through the staging buffer. Three dwords per thread at
/// `l * 32`: the lane id, the other half's lane id, the wave's sum.
fn lane_tagged_across_halves() -> Vec<u32> {
    let vop2 = |word: u32| word & !(0x3F << 25) | V_ADD_U32 << 25;
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0 (this lane's UAV row)
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0 (this lane's LDS dword)
        0xD834_0000,
        0x0000_0002, // ds_write_b32 v2, v0 (the lane tag)
        S_WAITCNT_LGKM,
        0x3A08_00A0, // v_xor_b32 v4, 32, v0 (the lane 32 away)
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xD8D8_0000,
        0x0500_0004, // ds_read_b32 v5, v4 (the other half's tag)
        S_WAITCNT_LGKM,
        V_MOV_V3_V0, // v_mov_b32 v3, v0 (the value the sum folds)
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | 0x80, // v_cndmask_b32 v1, 0x80, v3, s[12:13]
    ]);
    for control in [0x161, 0x162, 0x164, 0x168] {
        w.extend([
            vop2(0x0602_02FA),
            0xFF00_0001 | control << 8, // v_add_u32 v1, v1, v1 row_xmask
        ]);
    }
    w.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // v_add_u32 v1, v2, v1
        0xD760_000E,
        0x0001_4101,       // v_readlane_b32 s14, v1, 32 (the other half's total)
        vop2(0x0602_020E), // v_add_u32 v1, s14, v1
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    w.extend(store(0, 0)); // the lane tag
    w.extend(store(5, 4)); // the other half's lane tag
    w.extend(store(1, 8)); // the wave's sum over both halves
    w.push(S_ENDPGM);
    w
}

/// The crossing proof: all 64 lanes of one console wave write lane-tagged
/// values 0..63 into threadgroup memory, exchange them across the two 32-lane
/// halves, and reduce them over both halves. Every lane 0..63 must read the
/// exact array `[l, l ^ 32, 2016]`, and the three columns must sum to the
/// checksums 2,016, 2,016 and 129,024.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn a_lane_tagged_group_exchanges_across_the_halves_on_metal() {
    let _ = converter().expect("IRConverter worker and library");
    let threads = 64u32;

    // The console semantics: lane `l` reads the tag of lane `l ^ 32` (the
    // other half, through LDS and a group barrier) and the sum 0..63 = 2,016
    // (over both halves, through the staging buffer and its barriers).
    let want: Vec<u32> = (0..threads).flat_map(|l| [l, l ^ 32, 2016]).collect();
    let got = run(&lane_tagged_across_halves(), threads, 256, true);
    assert_lanes("lane-tagged group, both halves", &got, &want, 3);

    let dword = |lane: u32, k: usize| got[lane as usize * 8 + k];
    let tagged: u32 = (0..threads).map(|l| dword(l, 0)).sum();
    let exchanged: u32 = (0..threads).map(|l| dword(l, 1)).sum();
    let reduced: u32 = (0..threads).map(|l| dword(l, 2)).sum();
    assert_eq!(tagged, 2016, "lanes 0..63 wrote their own tags");
    assert_eq!(exchanged, 2016, "every lane read the other half's tag");
    assert_eq!(reduced, 2016 * threads, "every lane holds the wave's 2,016");
}

// ----- cycle 56: a lane's own LDS place, inside a lane region --------------

/// `s_and_saveexec_b64 s[0:1], vcc` / `s_mov_b64 exec, s[0:1]`.
const SAVE_EXEC: u32 = 0xBE80_246A;
const RESTORE_EXEC: u32 = 0xBEFE_0400;

/// `s_cbranch_execz +n`.
const fn skip(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// `v_mov_b32 v<n>, 0`.
const fn mov_zero(vdst: u32) -> u32 {
    0x7E00_0280 | vdst << 17
}

/// `ds_read_b32 v3, v2`: the dword this lane wrote.
const DS_READ_V3_V2: [u32; 2] = [0xD8D8_0000, 0x0300_0002];

/// A one-wave group of 64: each lane of the lanes below 40 writes its
/// `v_mbcnt` to its own LDS dword and reads it back, inside one lane region
/// (`v_cmp_gt_u32 vcc, 40, v0`, `s_and_saveexec_b64`, an EXEC-zero skip, EXEC
/// restored). The write and the read name the same address value (`v2`), the
/// same offset 0 and the same width, so lane `n` reads the dword lane `n`
/// wrote: no group barrier can go in the region, and none is needed. The lanes
/// 40..63 write nothing and store the 0 in `v3`.
fn lds_own_place_in_a_region() -> Vec<u32> {
    let region = [
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_WAITCNT_LGKM,
        DS_READ_V3_V2[0],
        DS_READ_V3_V2[1], // ds_read_b32 v3, v2
        S_WAITCNT_LGKM,
    ];
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0: this lane's LDS dword
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1: the console lane
        mov_zero(3),
        cmp_below(40),
        SAVE_EXEC,
        skip(region.len() as u32),
    ]);
    w.extend(region);
    w.push(RESTORE_EXEC);
    w.extend(store(0, 0));
    w.extend(store(1, 4));
    w.extend(store(3, 8));
    w.push(S_ENDPGM);
    w
}

/// The console semantics of [`lds_own_place_in_a_region`], three dwords per
/// lane: the thread id, the value the lane writes to its own place (the
/// console lane), and what it reads back — its own value below 40, and the 0
/// it never overwrote at or above 40.
fn console_own_place() -> Vec<u32> {
    (0..64u32)
        .flat_map(|l| [l, l, if l < 40 { l } else { 0 }])
        .collect()
}

/// Cycle 56's LDS admission on the hardware: a read of a lane's own LDS dword
/// inside a lane region, where no group barrier can go, gives every lane the
/// console's value — the dword it wrote — in both halves of the console wave,
/// with no barrier and in one block (the region). Lane-tagged: each lane's
/// dword is its own value, so a half reading the other half's dword would show
/// `l ^ 32` in the upper half's lanes, and a read before the write would show
/// the zero the harness hands the shader.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn a_lanes_own_lds_place_in_a_region_runs_like_the_console_on_metal() {
    let _ = converter().expect("IRConverter worker and library");
    let threads = 64u32;
    let want = console_own_place();
    let got = run(&lds_own_place_in_a_region(), threads, 512, true);
    assert_lanes("a lane's own LDS place", &got, &want, 3);

    // Lane-tagged: the value each lane reads back is its own, in both halves —
    // the upper half's lanes 32..39 do not read the lower half's dwords (31
    // and below), and lanes 40..63 read the 0 they never overwrote.
    let read_back = |lane: u32| got[lane as usize * 8 + 2];
    for lane in 0..40u32 {
        assert_eq!(read_back(lane), lane, "in the region, lane {lane}");
    }
    for lane in 40..64u32 {
        assert_eq!(read_back(lane), 0, "outside the region, lane {lane}");
    }
    // The lower half's lanes read their own dwords, and so do the upper
    // half's (32..39): neither half reads the other's.
    for lane in 0..32u32 {
        assert_eq!(read_back(lane), lane, "lower half, lane {lane}");
    }
    for lane in 32..40u32 {
        assert_eq!(read_back(lane), lane, "upper half, lane {lane}");
    }
}

// ----- cycle 57: the admitted shapes' per-wave structure -------------------

/// `v_cmp_gt_u32 vcc, 40, v0` / `s_and_saveexec_b64 s[0:1], vcc` / an
/// EXEC-zero skip over a second compare / `s_mov_b64 exec, s[0:1]` / the mask
/// read as data: a lane mask written *inside a lane region* and read after
/// reconvergence, at the join the region reconverges to. The region is a block
/// no group barrier can enter; the join is a block every lane of the group
/// runs, so the halves' ballots meet there and the console's 64 bits are
/// rebuilt (cycle 56's "closing shape"; the CPU table is
/// `crates/victory-shader/tests/c57_wave64_mask_reduce.rs`).
///
/// The second compare is `60 > v0`, which leaves the region's mask equal to the
/// branch's (`lanes < 40`): the count is 40 and the ballot's **high** dword is
/// `0xff` — the bits 32..63 that live in the other host wave. A lowering that
/// balloted each half on its own would give the lower half's lanes 32 and the
/// upper half's 8, and a high dword of 0 in both.
fn mask_written_in_a_region_read_at_the_join() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0085, // v_lshlrev_b32 v16, 5, v0 (this lane's UAV row)
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0 (the branch's mask)
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0xBF88_0001, // s_cbranch_execz +1 (skip the region)
        0x7D88_00BC, // region: v_cmp_gt_u32 vcc, 60, v0
        0xBEFE_0400, // s_mov_b64 exec, s[0:1] (the join: every lane)
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0x7E02_020C, // v_mov_b32 v1, s12
        0x7E04_026B, // v_mov_b32 v2, vcc_hi
    ]);
    w.extend(store(0, 0)); // the lane id
    w.extend(store(1, 4)); // the mask's count
    w.extend(store(2, 8)); // the mask's high dword
    w.push(S_ENDPGM);
    w
}

/// The console semantics of [`mask_written_in_a_region_read_at_the_join`], three
/// dwords per lane: the thread id, 40 bits set, and `0xff` in the ballot's high
/// dword. Every lane of the console wave reads the same 64-bit number.
fn console_join_mask() -> Vec<u32> {
    (0..64u32).flat_map(|l| [l, 40, 0xff]).collect()
}

/// Cycle 57's mask proof: a lane mask written inside a lane region and read at
/// the block the region rejoins is lowered to a ballot of both halves at that
/// block, exchanged through the staging array, and every lane of the console
/// wave — in both host halves — reads the console's count 40 and high dword
/// `0xff`. Lane-tagged: lane `l` and lane `l ^ 32` (the other half) must be
/// *equal*, and the upper half must not read its own 8-bit mask or a high dword
/// of 0.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn a_mask_joined_from_a_lane_region_runs_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");
    let threads = 64u32;
    let want = console_join_mask();
    let got = run(&mask_written_in_a_region_read_at_the_join(), threads, 0, false);
    assert_lanes("mask joined from a region", &got, &want, 3);

    // The lane <-> lane^32 relation, stated on its own: a lane and the lane of
    // the other host half hold the same console mask.
    for lane in 0..32u32 {
        let other = lane ^ 32;
        assert_eq!(
            got[lane as usize * 8 + 1],
            got[other as usize * 8 + 1],
            "lanes {lane} and {other} agree on the mask's count"
        );
        assert_eq!(
            got[lane as usize * 8 + 2],
            got[other as usize * 8 + 2],
            "lanes {lane} and {other} agree on the high dword"
        );
    }
    // And the values themselves are the console's, in both halves.
    for lane in [0u32, 15, 31, 32, 33, 39, 47, 63] {
        println!(
            "c57wave gpu mask-join: lane={lane} lane_id={} count={} high=0x{:x}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1],
            got[lane as usize * 8 + 2]
        );
    }
    assert_eq!(got[0], 0, "lane 0 tagged itself");
    assert_eq!(got[32 * 8], 32, "lane 32 tagged itself");
}

/// Cycle 57's two-console-wave reduction proof: one group of 128 threads is two
/// console waves, and the staging array gives each wave its own slot pair
/// (`s & !1` / `s | 1`). The whole-wave sum of the thread id is therefore 2,016
/// for wave 0 and 6,112 for wave 1, and lane `l` of wave 1 must not read wave
/// 0's partial. Every previous reduction proof ran one console wave (64
/// threads), so this is the slot mapping's first lane-tagged hardware proof.
#[test]
#[ignore = "hardware: run once on an exclusive GPU with --ignored --test-threads=1"]
fn a_two_console_wave_group_reduces_each_wave_on_its_own_on_metal() {
    let _ = converter().expect("IRConverter worker and library");
    let threads = 128u32;
    let want: Vec<u32> = (0..threads)
        .map(|l| console_reduction(threads, l, |a, b| a + b, |t| t))
        .collect();
    let got = run(&reduction(V_ADD_U32, 0x80, V_MOV_V3_V0), threads, 0, false);
    assert_lanes("two-wave reduction", &got, &want, 1);

    // Lane-tagged: the two halves of one console wave agree, and the two waves
    // differ by exactly the sums of their own lanes.
    for lane in 0..threads {
        assert_eq!(
            got[lane as usize * 8],
            got[(lane ^ 32) as usize * 8],
            "lanes {lane} and {} agree (one console wave)",
            lane ^ 32
        );
    }
    assert_eq!(got[0], 2016, "wave 0 sums 0..63");
    assert_eq!(got[64 * 8], 6112, "wave 1 sums 64..127, not 0..127");
    println!(
        "c57wave gpu two-wave reduction: wave0={} wave1={} lanes=64 group=128",
        got[0],
        got[64 * 8]
    );
}

// ----- Cycle 58: `Wave64TwoSlot` on hardware ---------------------------------

/// `s_bcnt1_i32_b64 s12, vcc`.
const S_BCNT1_S12_VCC: u32 = 0xBE8C_106A;
/// `v_readfirstlane_b32 s12, v0`.
const V_READFIRSTLANE_S12_V0: u32 = 0x7E18_0500;
/// `v_mov_b32 v2, s12`.
const V_MOV_V2_S12: u32 = 0x7E04_020C;
/// `v_mov_b32 v1, s12`.
const V_MOV_V1_S12: u32 = 0x7E02_020C;
/// `v_mbcnt_lo_u32_b32 v1, -1, 0` then `v_mbcnt_hi_u32_b32 v1, -1, v1`.
const V_MBCNT_V1: [u32; 2] = [0xD765_0001, 0x0001_00C1];
/// `v_cmp_gt_u32 vcc, 40, v0`: the lanes whose thread id is below 40.
const V_CMP_BELOW_40: u32 = 0x7D88_00A8;
/// `v_readlane_b32 s12, v0, 40`.
const V_READLANE_S12_V0_40: [u32; 2] = [0xD760_000C, 0x0001_5100];
/// `v_mov_b32 v3, v0`.
const V_MOV_V3_V0_2S: u32 = 0x7E06_0300;
/// `s_and_saveexec_b64 s[0:1], vcc`.
const TWO_SLOT_SAVE_EXEC: u32 = 0xBE80_246A;
/// `s_mov_b64 exec, s[0:1]`.
const TWO_SLOT_RESTORE_EXEC: u32 = 0xBEFE_0400;

/// The 6-bit units LLVM's `vbr` writes `v` as.
fn vbr6(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 32 {
        out.push((v & 31) as u8 | 32);
        v >>= 5;
    }
    out.push(v as u8);
    out
}

/// Whether the module's bit stream names `name` (a declared function).
fn names(dxil: &[u8], name: &str) -> bool {
    let mut bits = Vec::new();
    for b in name.bytes() {
        for unit in vbr6(u64::from(b)) {
            bits.extend((0..6).map(|k| unit >> k & 1 == 1));
        }
    }
    dxil.iter()
        .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
        .collect::<Vec<_>>()
        .windows(bits.len())
        .any(|w| w == bits.as_slice())
}

/// A small region halves refuses: a lane mask written *and* read inside a
/// per-lane block, where `barriers::in_step` cannot place the exchange. Emitting
/// it in front of a family fixture makes the whole program halves-refused, so
/// the two-slot path runs. Its value (the count 40) is stored at offset 24 and
/// is not read by the family.
fn two_slot_poison_region() -> Vec<u32> {
    let mut w = vec![
        V_CMP_BELOW_40,   // lanes below 40 take the region
        TWO_SLOT_SAVE_EXEC,
        0xBF88_0003,      // s_cbranch_execz +3 (skip cmp, bcnt, mov)
        V_CMP_BELOW_40,   // the mask, written inside the region
        S_BCNT1_S12_VCC,  // its 64-bit count, read there
        V_MOV_V1_S12,
        TWO_SLOT_RESTORE_EXEC,
    ];
    w.extend(store(1, 24));
    w
}

/// A console program of one 64-lane group: the prologue, this lane's UAV row,
/// the halves-refusing poison region, `body` and the stored dword.
fn two_slot_program(body: &[u32], vdata: u8) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    w.extend(two_slot_poison_region());
    w.extend_from_slice(body);
    w.extend(store(vdata, 0));
    w.push(S_ENDPGM);
    w
}

/// The console's whole-wave sum of `v3 = v0` over lanes `0..64`.
fn two_slot_reduction() -> Vec<u32> {
    let ident = 0x80;
    let vop2 = |word: u32| word & !(0x3F << 25) | 0x25 << 25;
    let mut body = vec![
        V_MOV_V3_V0_2S,
        0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
        0xD501_0001,
        0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
    ];
    for control in [0x161, 0x162, 0x164, 0x168] {
        body.extend([vop2(0x0602_02FA), 0xFF00_0001 | control << 8]);
    }
    body.extend([
        0xD778_0002,
        0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
        vop2(0x0602_0302), // op v1, v2, v1
        0xD760_000E,
        0x0001_4101, // v_readlane_b32 s14, v1, 32
        vop2(0x0602_020E),
        0xD760_000F,
        0x0001_0101, // v_readlane_b32 s15, v1, 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E02_020F, // v_mov_b32 v1, s15
    ]);
    two_slot_program(&body, 1)
}

/// The two-slot target fixtures lower through the halves-first selection to a
/// program with no group barrier — i.e. halves refused them and two slots took
/// them. Pure emit, no GPU: this is the local guard for the hardware tests.
#[test]
fn two_slot_target_fixtures_emit_without_a_barrier() {
    let fixtures = [
        (
            "mask",
            two_slot_program(&[V_CMP_BELOW_40, S_BCNT1_S12_VCC, V_MOV_V1_S12], 1),
        ),
        ("reduction", two_slot_reduction()),
        (
            "first",
            two_slot_program(
                &[
                    V_MBCNT_V1[0],
                    V_MBCNT_V1[1],
                    V_READFIRSTLANE_S12_V0,
                    V_MOV_V2_S12,
                ],
                2,
            ),
        ),
        (
            "lane-read",
            two_slot_program(
                &[V_READLANE_S12_V0_40[0], V_READLANE_S12_V0_40[1], V_MOV_V1_S12],
                1,
            ),
        ),
        ("region", two_slot_region_fixture()),
        ("loop", two_slot_loop_fixture()),
        ("branch", two_slot_branch_fixture()),
    ];
    for (name, words) in &fixtures {
        let dxil = emitted_dxil(
            words,
            64,
            0,
            Options {
                host_wave32: true,
                wave64_two_slot: true,
                ..Options::default()
            },
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            !names(&dxil, "dx.op.barrier"),
            "{name}: the two-slot program took a group barrier"
        );
    }
}

/// Four probes of `Wave64TwoSlot` on one GPU: the four residual cross-half
/// families, each read back at **all 64 console lanes**, dispatched as one
/// threadgroup of **32 host threads** where the console group is 64.
///
/// The host dispatch is half the console group because one host lane carries
/// console lane `h` in slot 0 and `h + 32` in slot 1. Every value is uniform
/// across the wave (a mask's number, a reduction's total, the first lane and
/// one read lane), so the expected array is one value in all 64 lanes.
///
/// Each fixture embeds [`two_slot_poison_region`], a shape halves refuses, so
/// the halves-first selection really falls through to the two-slot lowering for
/// the whole program (the poison's own count lands at offset 24, which no
/// assertion reads).
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn two_slot_families_run_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // 1. A lane mask read as data: 40 lanes below 40.
    let got = run_two_slot(&two_slot_program(
        &[V_CMP_BELOW_40, S_BCNT1_S12_VCC, V_MOV_V1_S12],
        1,
    ));
    assert_lanes("c58 two-slot mask", &got, &[40; 64], 1);
    println!("c58 gpu two-slot mask: lanes=64 value=40 rows={}", got.len() / 8);

    // 2. A whole-wave reduction: 0 + .. + 63.
    let got = run_two_slot(&two_slot_reduction());
    assert_lanes("c58 two-slot reduction", &got, &[2016; 64], 1);
    println!("c58 gpu two-slot reduction: lanes=64 value={}", got[0]);

    // 3. A first-lane read: console lane 0's thread id.
    let got = run_two_slot(&two_slot_program(
        &[
            V_MBCNT_V1[0],
            V_MBCNT_V1[1],
            V_READFIRSTLANE_S12_V0,
            V_MOV_V2_S12,
        ],
        2,
    ));
    assert_lanes("c58 two-slot first lane", &got, &[0; 64], 1);
    println!("c58 gpu two-slot first: lanes=64 value={}", got[0]);

    // 4. A lane read across the halves: console lane 40's thread id.
    let got = run_two_slot(&two_slot_program(
        &[V_READLANE_S12_V0_40[0], V_READLANE_S12_V0_40[1], V_MOV_V1_S12],
        1,
    ));
    assert_lanes("c58 two-slot lane read", &got, &[40; 64], 1);
    println!("c58 gpu two-slot lane-read: lanes=64 value={}", got[0]);
}

// ----- Cycle 62: lane masks inside structured control flow, two slots --------

/// Cycle 62's first target shape: a lane mask written *and* read inside a
/// per-lane region, read again at the join, and the lane id, count and mask's
/// high dword stored at offsets 0, 4 and 8.
fn two_slot_region_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    w.extend([
        V_CMP_BELOW_40, // lanes below 40 take the region
        TWO_SLOT_SAVE_EXEC,
        0xBF88_0005, // s_cbranch_execz +5 (skip cmp..store)
        V_CMP_BELOW_40, // the mask, written inside the region
        S_BCNT1_S12_VCC,
        V_MOV_V1_S12,
    ]);
    w.extend(store(1, 12)); // in-region effect: halves refuses
    w.extend([
        TWO_SLOT_RESTORE_EXEC, // the join: every lane
        S_BCNT1_S12_VCC,       // the mask read at the join
        V_MOV_V2_S12,
        0x7E06_026B, // v_mov_b32 v3, vcc_hi
    ]);
    w.extend(store(0, 0)); // the console lane
    w.extend(store(2, 4)); // the mask's 64-bit count
    w.extend(store(3, 8)); // the mask's high dword
    w.push(S_ENDPGM);
    w
}

/// Cycle 62's second target shape: a mask read in a loop whose pass count
/// differs between the slots (`3 - (v0 >> 5)`), stored every pass (the in-loop
/// effect halves refuses), with the accumulated count after the loop.
fn two_slot_loop_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    let mut body = vec![
        0xBE80_047E, // s_mov_b64 s[0:1], exec (save the entry's EXEC)
        0x2C04_0085, // v_lshrrev_b32 v2, 5, v0
        0x3604_0481, // v_and_b32 v2, 1, v2
        0x7E06_0280, // v_mov_b32 v3, 0
    ];
    let loop_at = body.len();
    body.extend([V_CMP_BELOW_40, S_BCNT1_S12_VCC, V_MOV_V1_S12]);
    body.extend(store(1, 0)); // in-loop effect: halves refuses
    body.extend([
        0x7E08_020C, // v_mov_b32 v4, s12
        0x4A060704,  // v_add_u32 v3, v4, v3 (src0 is V4)
        0x4A040481,  // v_add_u32 v2, 1, v2
        0x7DA8_0483, // v_cmpx_gt_u32 exec, 3, v2: this lane's count
        0xBF88_0001, // s_cbranch_execz +1: this lane is done
        0xBF82_0000, // s_branch back to the loop (patched)
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]: the exit
    ]);
    // `s_branch` at `loop_at + 10` jumps back to `loop_at`: PC + 1 + off.
    *body.get_mut(loop_at + 10).unwrap() = 0xBF82_0000 | 0xFFF5;
    w.extend(body);
    w.extend(store(0, 4)); // the console lane
    w.extend(store(3, 8)); // the accumulated mask count
    w.push(S_ENDPGM);
    w
}

/// Cycle 62's third target shape: a per-slot divergent arm with a per-slot
/// phi. Every lane starts with `v3 = 7`; the lanes below 40 take the arm, which
/// writes marker 5 and sets `v3 = 1`; the join stores marker, lane id, the mask
/// count and the joined value. Lanes from 40 must write no marker (0) and keep
/// `v3 = 7`.
fn two_slot_branch_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    let mut body = vec![
        0x7E06_0287, // v_mov_b32 v3, 7 (the value the join keeps off the arm)
        0x7E0A_0285, // v_mov_b32 v5, 5 (the arm's marker)
        V_CMP_BELOW_40,
        TWO_SLOT_SAVE_EXEC,
        0xBF88_0008, // s_cbranch_execz +8 (skip the arm)
        V_CMP_BELOW_40,
        S_BCNT1_S12_VCC,
        V_MOV_V1_S12,
    ];
    body.extend(store(1, 16)); // an effect inside the arm: halves refuses
    body.extend(store(5, 0)); // marker A
    body.push(0x7E06_0281); // v_mov_b32 v3, 1 (the arm's value)
    body.push(TWO_SLOT_RESTORE_EXEC);
    body.push(S_BCNT1_S12_VCC); // the mask read at the join
    body.push(V_MOV_V2_S12);
    w.extend(body);
    w.extend(store(0, 4)); // the console lane
    w.extend(store(2, 8)); // the mask's count
    w.extend(store(3, 12)); // the joined value
    w.push(S_ENDPGM);
    w
}

/// Cycle 62's hardware proof: two target-class shapes on one GPU, read back at
/// **all 64 console lanes**, dispatched as one threadgroup of **32 host
/// threads** (each carries console lane `h` and `h + 32`). Each fixture embeds
/// a shape halves refuses, so the emitted program is the two-slot lowering.
///
/// 1. The region: every console lane reads the console's **64-bit** mask —
///    count 40 and dword 1 `0xff`. A truncating lowering would give 32 bits
///    (the lower half's `0xffff_ffff` count 32, or a high dword of 0).
/// 2. The slot-divergent loop: lanes 0..31 run three passes and read 120,
///    lanes 32..63 two and read 80. The union loop runs three iterations and
///    the slot that has exited performs no further pass.
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn a_two_slot_region_and_loop_run_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    let want: Vec<u32> = (0..64u32).flat_map(|l| [l, 40, 0xff]).collect();
    let got = run_two_slot(&two_slot_region_fixture());
    assert_lanes("c62 two-slot region", &got, &want, 3);
    for lane in [0u32, 31, 32, 39, 40, 63] {
        println!(
            "c62 gpu two-slot region: lane={lane} id={} count={} high=0x{:x}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1],
            got[lane as usize * 8 + 2]
        );
    }

    let want: Vec<u32> = (0..64u32)
        .flat_map(|l| [40, l, if l < 32 { 120 } else { 80 }])
        .collect();
    let got = run_two_slot(&two_slot_loop_fixture());
    assert_lanes("c62 two-slot loop", &got, &want, 3);
    for lane in [0u32, 31, 32, 63] {
        println!(
            "c62 gpu two-slot loop: lane={lane} pass={} id={} total={}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1],
            got[lane as usize * 8 + 2]
        );
    }

    let want: Vec<u32> = (0..64u32)
        .flat_map(|l| [if l < 40 { 5 } else { 0 }, l, 40, if l < 40 { 1 } else { 7 }])
        .collect();
    let got = run_two_slot(&two_slot_branch_fixture());
    assert_lanes("c62 two-slot branch", &got, &want, 4);
    for lane in [0u32, 31, 32, 39, 40, 63] {
        println!(
            "c62 gpu two-slot branch: lane={lane} marker={} id={} count={} joined={}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1],
            got[lane as usize * 8 + 2],
            got[lane as usize * 8 + 3]
        );
    }
}

// ----- Cycle 63: a per-lane read shared by the two passes -------------------

/// `buffer_load_dword v2, v16, s[40:43], 0 offen`: the dword at this console
/// lane's 32-byte UAV row.
const C63_LOAD_V2: [u32; 2] = [0xE030_1000, 0x800A_0210];
/// `v_add_nc_u32 v3, v2, 1`: a value derived from the read.
const C63_ADD_V3_V2_1: u32 = 0x4A06_0481;

/// A console program that reads one dword per lane from the UAV at
/// `lane * 32` and stores `read + 1` at `lane * 32 + 4`. The store's bytes
/// are disjoint from the read's (the proof `lower/two_slot.rs` states), and
/// [`two_slot_poison_region`] makes halves refuse, so the emitted program is
/// the two-slot lowering.
fn two_slot_read_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0 (this lane's row)
    w.extend(two_slot_poison_region());
    w.extend(C63_LOAD_V2);
    w.extend([S_WAITCNT_LGKM]);
    w.push(C63_ADD_V3_V2_1);
    w.extend(store(3, 4));
    w.push(S_ENDPGM);
    w
}

/// Cycle 63's hardware proof of the read class: every console lane loads *its
/// own* dword at a per-lane UAV address, and all 64 rows are read back from
/// one threadgroup of **32 host threads** (each carries console lane `h` in
/// slot 0 and `h + 32` in slot 1).
///
/// The UAV is filled so that every lane's row holds a distinct value at dword
/// 0 (`0x1000 + lane`) and a different one at its other dwords. Every lane
/// must therefore store `0x1001 + lane` at its row's dword 1: a pass that read
/// the wrong slot's row, or ran the read once and reused it, would show a
/// value from another lane.
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn a_two_slot_read_runs_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // Dword 0 of lane `k`'s row (index `8 k`) holds `0x1000 + k`; the rest of
    // the row holds a pattern no assertion reads.
    let fill = |n: usize| {
        if n % 8 == 0 {
            0x1000 + (n / 8) as u32
        } else {
            0xdead_0000u32.wrapping_add(n as u32)
        }
    };
    let got = run_two_slot_filled(&two_slot_read_fixture(), Some(&fill));
    let want: Vec<u32> = (0..64u32).flat_map(|l| [0x1000 + l, 0x1001 + l]).collect();
    assert_lanes("c63 two-slot read", &got, &want, 2);
    for lane in [0u32, 1, 31, 32, 33, 63] {
        println!(
            "c63 gpu two-slot read: lane={lane} loaded=0x{:x} stored=0x{:x}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1]
        );
    }
}

// ----- Cycle 63B: a raw global read shared by the two passes ----------------

/// `v3` = this console lane's 32-byte row of the raw root UAV.
const C63B_V_LSHL_V3_5_V0: u32 = 0x3406_0085;
/// `global_load_dword v2, v3, s[2:3]`.
const C63B_RAW_LOAD: [u32; 2] = [
    0xDC00_0000 | 0x00C << 18 | 2 << 14 | 2 << 16 | 2 << 24,
    0x0202_0003,
];

/// `global_store_dword v<data>, v3, s[2:3] offset:<off>`.
const fn c63b_raw_store(data: u8, off: u32) -> [u32; 2] {
    [
        0xDC00_0000 | 0x01C << 18 | 2 << 14 | (off & 0xFFF) | 2 << 16,
        (data as u32) << 8 | 3 | 2 << 16,
    ]
}

/// A console program that reads a raw global dword at `s[2:3] + 32 * lane`
/// and stores it at `+4` and it plus two at `+8`, all in one per-lane 32-byte
/// window. The mask and a lane-local LDS access sit inside a per-lane region,
/// so halves refuses before the raw access and two slots is the lowering
/// under test. The stored values depend on the read alone: the region's mask
/// count is a per-slot quantity under two slots and is never asserted.
fn two_slot_raw_read_fixture() -> Vec<u32> {
    let mut w = vec![
        V_CMP_BELOW_40,
        TWO_SLOT_SAVE_EXEC,
        0xBF88_0009, // s_cbranch_execz +9 (the nine region words)
        V_CMP_BELOW_40,
        S_BCNT1_S12_VCC,
        V_MOV_V1_S12,
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0 (this lane's LDS dword)
        0xD834_0000, // ds_write_b32 v5, v1
        0x0000_0105,
        S_WAITCNT_LGKM,
        0xD8D8_0000, // ds_read_b32 v6, v5
        0x0600_0005,
        TWO_SLOT_RESTORE_EXEC,
        C63B_V_LSHL_V3_5_V0,
    ];
    w.extend(C63B_RAW_LOAD);
    w.push(S_WAITCNT_LGKM);
    w.extend(c63b_raw_store(2, 4)); // the read itself
    w.push(0x4A04_0482); // v_add_nc_u32 v2, v2, 2: src0 0x82 is the inline constant 2
    w.extend(c63b_raw_store(2, 8)); // the read plus two
    w.push(S_ENDPGM);
    w
}

/// Lowers `words` as a two-slot raw root UAV, converts and dispatches 32 host
/// threads (64 console lanes) with the UAV pre-filled, returning its rows.
fn run_two_slot_raw(words: &[u32], fill: &dyn Fn(usize) -> u32) -> Vec<u32> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 2,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 0,
            user_data: 2,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | 512u32.div_ceil(512) << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let dxil = emitted_dxil_native(
        &native,
        Options {
            host_wave32: true,
            wave64_two_slot: true,
            ..Options::default()
        },
    )
    .expect("the raw fixture lowers as two slots");
    assert!(
        !names(&dxil, "dx.op.barrier"),
        "the two-slot raw fixture must be halves-refused (no barrier)"
    );
    println!("c63b raw two-slot: emitted {} bytes, converting", dxil.len());
    let converted = convert(&dxil).expect("IRConverter conversion");
    // User-data dword 2 is the heap index of the host's raw view of the root
    // UAV (dword 3 is its byte offset, zero).
    dispatch_filled_root(
        &converted,
        32,
        32,
        64,
        Some(fill),
        Some(DESCRIPTOR_INDEX as u32),
    )
}

/// Cycle 63B's hardware proof of a raw global read: every console lane reads
/// *its own* dword at `s[2:3] + 32 * lane` and stores a value derived from it,
/// read back from one threadgroup of **32 host threads** (each carries console
/// lane `h` in slot 0 and `h + 32` in slot 1). A pass that read the wrong
/// slot's lane, or ran the read once and reused it, shows another lane's value.
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn a_two_slot_raw_read_runs_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // Dword 0 of lane `k`'s row (index `8 k`) holds `0x2000 + k`.
    let fill = |n: usize| {
        if n % 8 == 0 {
            0x2000 + (n / 8) as u32
        } else {
            0xdead_0000u32.wrapping_add(n as u32)
        }
    };
    let got = run_two_slot_raw(&two_slot_raw_read_fixture(), &fill);
    // Row dword 0: the fill (read but not written); dword 1: the read;
    // dword 2: the read plus two.
    let want: Vec<u32> = (0..64u32)
        .flat_map(|l| {
            let read = 0x2000 + l;
            [read, read, read + 2]
        })
        .collect();
    assert_lanes("c63b two-slot raw read", &got, &want, 3);
    for lane in [0u32, 1, 31, 32, 63] {
        println!(
            "c63b gpu two-slot raw: lane={lane} loaded=0x{:x} stored=0x{:x} plus_two=0x{:x}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1],
            got[lane as usize * 8 + 2]
        );
    }
}

// ----- Cycle 64: a read beside a disjoint admitted atomic -------------------

/// `v_mov_b32 v1, 1`: the atomic's addend.
const C64_MOV_V1_1: u32 = 0x7E02_0281;
/// `buffer_atomic_add v1, v16, s[40:43], 0 offen offset:8`.
const C64_ATOMIC_ADD_V1_8: [u32; 2] = [0xE0C8_1008, 0x800A_0110];
/// `buffer_load_dword v2, v16, s[40:43], 0 offen offset:0`.
const C64_LOAD_V2_0: [u32; 2] = [0xE030_1000, 0x800A_0210];
/// `v_add_nc_u32 v3, 1, v2`: a value derived from the read.
const C64_ADD_V3_V2_1: u32 = 0x4A06_0481;

/// A console program that atomically adds 1 at this lane's row `+8` and reads
/// the row's dword 0, storing `read + 1` at `+4`. The atomic's four-byte
/// window is inside the same 32-byte lane stride and disjoint from the read's,
/// so the Cycle 64 proof admits the read; [`two_slot_poison_region`] makes
/// halves refuse, so the emitted program is the two-slot lowering.
fn two_slot_atomic_read_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0 (this lane's row)
    w.extend(two_slot_poison_region());
    w.push(C64_MOV_V1_1);
    w.extend(C64_ATOMIC_ADD_V1_8);
    w.extend(C64_LOAD_V2_0);
    w.push(S_WAITCNT_LGKM);
    w.push(C64_ADD_V3_V2_1);
    w.extend(store(3, 4));
    w.push(S_ENDPGM);
    w
}

/// Cycle 64's hardware proof of a read beside an admitted atomic: all 64
/// console lanes run one threadgroup of **32 host threads** (each carries
/// console lane `h` in slot 0 and `h + 32` in slot 1). Every lane's row holds
/// a distinct value at dword 0 (`0x3000 + lane`), its atomic adds one to dword
/// 2, and the lane stores `read + 1` at dword 1. A pass that read the wrong
/// slot's row, reused one read for both passes, or saw another lane's atomic
/// update shows a value from another lane.
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn a_two_slot_atomic_read_runs_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    // Dword 0 of lane `k`'s row (index `8 k`) holds `0x3000 + k`; the atomic
    // target at dword 2 starts at the fill's dead pattern.
    let fill = |n: usize| {
        if n % 8 == 0 {
            0x3000 + (n / 8) as u32
        } else {
            0xdead_0000u32.wrapping_add(n as u32)
        }
    };
    let got = run_two_slot_filled(&two_slot_atomic_read_fixture(), Some(&fill));
    // Dword 0: the fill (read but not written); dword 1: the read plus one;
    // dword 2: the atomic's update of the fill's dead pattern.
    let want: Vec<u32> = (0..64u32)
        .flat_map(|l| {
            let read = 0x3000 + l;
            let atomic = 0xdead_0000u32.wrapping_add(l * 8 + 2).wrapping_add(1);
            [read, read + 1, atomic]
        })
        .collect();
    assert_lanes("c64 two-slot atomic read", &got, &want, 3);
    for lane in [0u32, 1, 31, 32, 63] {
        println!(
            "c64 gpu two-slot atomic read: lane={lane} loaded=0x{:x} stored=0x{:x} atomic=0x{:x}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1],
            got[lane as usize * 8 + 2]
        );
    }
}

// ----- Cycle 65: LDS one console wave shares, two slots ---------------------

/// A console program whose LDS one wave shares: every lane writes its own
/// lane tag to `4 * lane`, then reads the dword of the console lane 32 away
/// (the other slot's lane) from `4 * (lane ^ 32)`. Both tags are stored to
/// the lane's UAV row at offsets 0 and 4. `two_slot_poison_region` makes
/// halves refuse (a mask read inside a per-lane region), so the two-slot
/// lowering is what emits this program, with its wave-scoped fence.
fn two_slot_lds_cross_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0 (this lane's UAV row)
    w.extend(two_slot_poison_region());
    w.extend([
        0x7E02_0300, // v_mov_b32 v1, v0 (the lane tag)
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0 (this lane's LDS dword)
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_WAITCNT_LGKM,
        0x3A08_00A0, // v_xor_b32 v4, 32, v0 (the lane 32 away)
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0xD8D8_0000,
        0x0500_0004, // ds_read_b32 v5, v4
        S_WAITCNT_LGKM,
    ]);
    w.extend(store(0, 0)); // the lane tag
    w.extend(store(5, 4)); // the lane 32 away's tag
    w.push(S_ENDPGM);
    w
}

/// A console program whose LDS one wave shares by broadcast: every lane
/// writes its own tag, then every lane reads the dword at address 0 (console
/// lane 0's tag). The read has no lane term, and its fence orders the write.
fn two_slot_lds_broadcast_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0 (this lane's UAV row)
    w.extend(two_slot_poison_region());
    w.extend([
        0x7E02_0300, // v_mov_b32 v1, v0 (the lane tag)
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0 (this lane's LDS dword)
        0xD834_0000,
        0x0000_0102, // ds_write_b32 v2, v1
        S_WAITCNT_LGKM,
        0x7E08_0280, // v_mov_b32 v4, 0 (the broadcast address)
        0xD8D8_0000,
        0x0500_0004, // ds_read_b32 v5, v4
        S_WAITCNT_LGKM,
    ]);
    w.extend(store(0, 0)); // the lane tag
    w.extend(store(5, 4)); // console lane 0's tag
    w.push(S_ENDPGM);
    w
}

/// Lowers an LDS-sharing fixture as two slots, asserts the halves lowering
/// refuses it and that the emitted program carries the wave fence, converts
/// and dispatches **32** host threads (64 console lanes), and returns the
/// lanes' UAV rows.
fn run_two_slot_lds(words: &[u32], lds_bytes: u32) -> Vec<u32> {
    let halves = emitted_dxil(
        words,
        64,
        lds_bytes,
        Options {
            host_wave32: true,
            ..Options::default()
        },
    );
    assert!(
        halves.is_err(),
        "the LDS fixture must be halves-refused so two slots emits it"
    );
    let dxil = emitted_dxil(
        words,
        64,
        lds_bytes,
        Options {
            host_wave32: true,
            wave64_two_slot: true,
            ..Options::default()
        },
    )
    .expect("the LDS-sharing fixture lowers as two slots");
    assert!(
        names(&dxil, "dx.op.barrier"),
        "the wave-scoped LDS fence is emitted"
    );
    println!("c65 lds: emitted {} bytes, converting", dxil.len());
    let converted = convert(&dxil).expect("IRConverter conversion");
    dispatch_filled(&converted, 32, 32, 64, None)
}

/// The CPU guard for the hardware fixtures: each is halves-refused and the
/// two-slot lowering emits a fence (the wave-scoped `dx.op.barrier`).
#[test]
fn two_slot_lds_fixtures_emit_the_wave_fence() {
    for (name, words) in [
        ("cross-lane", two_slot_lds_cross_fixture()),
        ("broadcast", two_slot_lds_broadcast_fixture()),
    ] {
        let halves = emitted_dxil(
            &words,
            64,
            256,
            Options {
                host_wave32: true,
                ..Options::default()
            },
        );
        assert!(halves.is_err(), "{name}: halves must refuse the poison");
        let dxil = emitted_dxil(
            &words,
            64,
            256,
            Options {
                host_wave32: true,
                wave64_two_slot: true,
                ..Options::default()
            },
        )
        .unwrap_or_else(|e| panic!("{name}: two-slot LDS refused: {e}"));
        assert!(names(&dxil, "dx.op.barrier"), "{name}: no wave fence");
    }
}

/// Cycle 65's hardware proof: all 64 console lanes run one threadgroup of
/// **32 host threads**; each writes its lane tag to LDS, then reads a dword
/// another lane wrote. The cross-lane fixture reads the lane 32 away (the
/// other slot of the same host thread), the broadcast fixture reads console
/// lane 0. Every lane must see the exact console array.
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn a_two_slot_shared_lds_runs_lane_tagged_on_metal() {
    let _ = converter().expect("IRConverter worker and library");

    let got = run_two_slot_lds(&two_slot_lds_cross_fixture(), 256);
    let want: Vec<u32> = (0..64u32).flat_map(|l| [l, l ^ 32]).collect();
    assert_lanes("c65 two-slot LDS cross-lane", &got, &want, 2);
    for lane in [0u32, 1, 31, 32, 63] {
        println!(
            "c65 gpu two-slot LDS cross: lane={lane} tag={} other={}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1]
        );
    }

    let got = run_two_slot_lds(&two_slot_lds_broadcast_fixture(), 256);
    let want: Vec<u32> = (0..64u32).flat_map(|l| [l, 0]).collect();
    assert_lanes("c65 two-slot LDS broadcast", &got, &want, 2);
    for lane in [0u32, 1, 31, 32, 63] {
        println!(
            "c65 gpu two-slot LDS broadcast: lane={lane} tag={} first={}",
            got[lane as usize * 8],
            got[lane as usize * 8 + 1]
        );
    }
}

// ----- Cycle 66: a per-lane idxen read the affine proof cannot place ---------

/// `v_mul_lo_u32 v3, v0, 3`: a per-lane index the affine proof does not name.
const C66_MUL_V3_V0_3: [u32; 2] = [
    0x35 << 26 | 0x169 << 16 | 3, // VOP3 v_mul_lo_u32, vdst = v3
    256 | 131 << 9,               // v0 * 3 (inline constant 3)
];

/// `buffer_load_dword v2, v3, s[40:43], 0 idxen`.
const C66_IDXEN_LOAD_V2_V3: [u32; 2] = [0xE030_2000, 0x800A_0203];

/// The mask + LDS poison region, no buffer write: a lane mask written and read
/// inside a per-lane block (halves cannot place the exchange) whose count is
/// written to and read back from this lane's LDS dword so it stays live.
const C66_POISON_LDS: [u32; 13] = [
    0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
    0xBE80_246A, // s_or_saveexec_b64 s[0:1], vcc
    0xBF88_0009, // s_cbranch_execz +9
    0x7D88_00A8, // the mask, written inside the region
    0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
    0x7E02_020C, // v_mov_b32 v1, s12
    0x340A_0082, // v_lshlrev_b32 v5, 2, v0
    0xD834_0000, // ds_write_b32 v5, v1
    0x0000_0105,
    S_WAITCNT_LGKM,
    0xD8D8_0000, // ds_read_b32 v6, v5
    0x0600_0005,
    0xBEFE_0400, // s_mov_b64 exec, s[0:1]
];

/// A console program that reads one dword per lane through an `idxen` UAV
/// whose declared stride is four bytes, indexed by `3 * lane`. Both slots
/// evaluate the index with their own console lane, so slot 0 lane `n` reads
/// dword `3n` and slot 1 lane `n` reads dword `3(n + 32)`. The read is stored
/// at the lane's own row dword 0. The LDS poison makes halves refuse.
fn two_slot_idxen_read_fixture() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0 (this lane's UAV row)
    w.extend(C66_POISON_LDS);
    w.extend(C66_MUL_V3_V0_3);
    w.extend(C66_IDXEN_LOAD_V2_V3);
    w.push(S_WAITCNT_LGKM);
    w.extend(store(2, 0)); // publish the read at the lane's row dword 0
    w.push(S_ENDPGM);
    w
}

/// Lowers `words` as a two-slot wave64 with a 4-byte `idxen` stride on the
/// table UAV, converts it, dispatches 32 host threads (64 console lanes) and
/// returns the 64 rows. The UAV is pre-filled by `fill`.
fn run_two_slot_idxen(words: &[u32], fill: &dyn Fn(usize) -> u32) -> Vec<u32> {
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Srv, 8, 4, 0),
            range(ResourceType::Uav, 16, 4, 4), // the idxen element stride
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 1 | 512u32.div_ceil(512) << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let halves = emitted_dxil(
        words,
        64,
        512,
        Options {
            host_wave32: true,
            ..Options::default()
        },
    );
    assert!(
        halves.is_err(),
        "the LDS poison must make halves refuse the fixture"
    );
    let dxil = emitted_dxil_native(
        &native,
        Options {
            host_wave32: true,
            wave64_two_slot: true,
            ..Options::default()
        },
    )
    .expect("the per-lane idxen read lowers as two slots");
    assert!(!names(&dxil, "dx.op.barrier"), "no group or wave barrier");
    println!("c66 idxen read: emitted {} bytes, converting", dxil.len());
    let converted = convert(&dxil).expect("IRConverter conversion");
    dispatch_filled(&converted, 32, 32, 64, Some(fill))
}

/// Cycle 66's hardware proof: every console lane loads its own `3 * lane`
/// dword through an `idxen` descriptor whose element stride is four bytes,
/// and all 64 rows are read back from one threadgroup of **32 host threads**
/// (each carries console lane `h` in slot 0 and `h + 32` in slot 1).
///
/// Dword `3k` holds `0x5000 + k`; every lane must store `0x5000 + lane` at
/// its row's dword 0. A pass that read the wrong slot's index, reused one
/// load for both passes, or read a uniform address shows another lane's
/// value.
#[test]
#[ignore = "GPU: run with --ignored --test-threads=1"]
fn a_two_slot_per_lane_idxen_read_is_lane_tagged() {
    let _ = converter().expect("IRConverter worker and library");

    let fill = |n: usize| {
        if n % 3 == 0 && n / 3 < 64 {
            0x5000 + (n / 3) as u32
        } else {
            0xdead_0000u32.wrapping_add(n as u32)
        }
    };
    let got = run_two_slot_idxen(&two_slot_idxen_read_fixture(), &fill);
    let want: Vec<u32> = (0..64u32).map(|l| 0x5000 + l).collect();
    assert_lanes("c66 per-lane idxen two-slot read", &got, &want, 1);
    for lane in [0u32, 1, 31, 32, 33, 63] {
        println!(
            "c66 gpu two-slot idxen read: lane={lane} loaded=0x{:x}",
            got[lane as usize * 8]
        );
    }
}
