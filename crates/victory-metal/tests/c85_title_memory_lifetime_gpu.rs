//! Exercise the live v3 mesh path with queued reads held behind a Metal event.
//! The caller holds the absolute gpu-lock and enables MTL_DEBUG_LAYER=1.
#![cfg(target_os = "macos")]

#[path = "support/title_memory_mesh.rs"]
mod title_memory_mesh;

use std::ffi::c_void;
use std::sync::mpsc;
use std::time::Duration;

use title_memory_mesh::{GUEST_ADDRESS, PAGE_BYTES, mesh_fixture, mesh_pass, mesh_target};
use victory_metal::ipc_host::BatchExecutor;
use victory_metal::macos::gpu_fault;
use victory_metal::macos::title_memory::TitleRange;
use victory_metal::wire::ReplyStatus;
use victory_metal::{MetalTransport, VmBufferId};

fn map_page(buffer: VmBufferId, byte_offset: u64) -> TitleRange {
    TitleRange {
        guest_address: GUEST_ADDRESS,
        buffer,
        byte_offset,
        length: PAGE_BYTES as u64,
    }
}

struct Mapping {
    addr: usize,
    len: usize,
}

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

impl Mapping {
    fn new(pages: usize) -> Self {
        let len = pages * PAGE_BYTES;
        // macOS MAP_PRIVATE | MAP_ANON, PROT_READ | PROT_WRITE.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 3, 0x1002, -1, 0) };
        assert_ne!(ptr as usize, usize::MAX, "anonymous mmap");
        Self {
            addr: ptr as usize,
            len,
        }
    }

    fn set_w(&self, page: usize, value: f32) {
        assert!(page < self.len / PAGE_BYTES);
        unsafe {
            ((self.addr + page * PAGE_BYTES) as *mut f32).write(value);
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        assert_eq!(unsafe { munmap(self.addr as *mut c_void, self.len) }, 0);
    }
}

#[test]
fn queued_mesh_reads_survive_map_churn_and_unregister_before_munmap() {
    // This regression requires the converter. A missing fixture is a test
    // failure here, so the validation run cannot mistake a skip for GPU proof.
    let first = Mapping::new(1);
    const HIGH_PAGE: usize = (1 << 32) / PAGE_BYTES;
    let last = Mapping::new(HIGH_PAGE + 1);
    first.set_w(0, 1.0);
    last.set_w(HIGH_PAGE, 1.0);
    let transport = mesh_fixture().expect("translated mesh hardware fixture");
    let (first_target, first_allocations) = mesh_target(&transport);
    let (last_target, last_allocations) = mesh_target(&transport);
    let before = transport.async_submit_stats();
    let first_id = unsafe { transport.register_zerocopy(first.addr as *mut u8, first.len) }
        .expect("first mapping registers");
    let last_id = unsafe { transport.register_zerocopy(last.addr as *mut u8, last.len) }
        .expect("second mapping registers");

    let gate = gpu_fault::hold_queue_for_tests(&transport).expect("Metal event gate");
    transport
        .set_title_memory_map(1, &[map_page(first_id, 0)])
        .unwrap();
    let submit = |sequence, allocations| {
        let (reply, _) = transport
            .submit_v3_with_stats(&mesh_pass(sequence, GUEST_ADDRESS), allocations)
            .expect("mesh submission encodes");
        assert_eq!(reply.status, ReplyStatus::Ok);
    };
    submit(1, &first_allocations);

    // Repoint the same VA repeatedly while the first draw cannot execute.
    // The final generation names the last complete page of the second buffer.
    for generation in 2..=64 {
        let page = if generation % 2 == 0 {
            map_page(last_id, (HIGH_PAGE * PAGE_BYTES) as u64)
        } else {
            map_page(first_id, 0)
        };
        transport.set_title_memory_map(generation, &[page]).unwrap();
    }
    submit(2, &last_allocations);
    assert_eq!(
        transport.async_submit_stats().submitted - before.submitted,
        2
    );
    assert_eq!(transport.async_submit_stats().completed, before.completed);

    let (retired_before_signal, completion_at_unmap) = std::thread::scope(|scope| {
        // Declared inside the scope so a panic signals the event before join.
        let gate = gate;
        let (started_tx, started_rx) = mpsc::channel();
        let (retired_tx, retired_rx) = mpsc::channel();
        let transport = &transport;
        scope.spawn(move || {
            started_tx.send(()).unwrap();
            let result = (|| {
                transport.unregister_buffer(first_id)?;
                transport.unregister_buffer(last_id)?;
                let stats = transport.async_submit_stats();
                drop(first);
                drop(last);
                Ok::<_, victory_metal::MetalError>(stats.completed - before.completed)
            })();
            let _ = retired_tx.send(result);
        });
        let started = started_rx.recv_timeout(Duration::from_secs(5));
        let early = retired_rx.recv_timeout(Duration::from_millis(150));
        drop(gate);
        started.expect("unregister thread started");
        match early {
            Ok(result) => (true, result.unwrap()),
            Err(mpsc::RecvTimeoutError::Timeout) => (
                false,
                retired_rx
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap()
                    .unwrap(),
            ),
            Err(error) => panic!("unregister thread failed: {error}"),
        }
    });
    assert!(
        !retired_before_signal,
        "unregister returned while the GPU event was unsignaled"
    );
    assert_eq!(
        completion_at_unmap, 2,
        "both readers completed before munmap"
    );
    assert_eq!(transport.async_submit_stats().failed, before.failed);
    for target in [&first_target, &last_target] {
        let pixels = transport.read_render_target_rgba8(target).unwrap();
        assert!(
            pixels.iter().all(|pixel| *pixel == [255; 4]),
            "retired map changed queued pixels"
        );
    }

    // The installed generation still names last_id. Its cached addresses must
    // be invalidated, so a later draw reads the complete empty table.
    submit(3, &last_allocations);
    transport.wait_for_gpu().unwrap();
    assert_eq!(transport.async_submit_stats().failed, before.failed);
    let pixels = transport.read_render_target_rgba8(&last_target).unwrap();
    assert!(pixels.iter().all(|pixel| *pixel == [0, 0, 0, 255]));
    eprintln!(
        "C85 mesh: two completed readers before munmap, retired map reads zero, 0 GPU errors"
    );
}
