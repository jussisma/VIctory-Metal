use super::*;
use std::ptr::null;
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Clone, Copy)]
struct Location {
    resource: This,
    kind: u32,
    footprint: PlacedFootprint,
}

fn committed(desc: ResourceDesc, state: u32) -> This {
    let mut resource = null();
    assert_eq!(
        create_committed(
            null(),
            &PROPERTIES,
            0,
            &desc,
            state,
            null(),
            &RESOURCE_IIDS[0],
            &mut resource
        ),
        S_OK
    );
    resource
}

fn rgba(generation: usize, target: usize, pixel: usize) -> [u8; 4] {
    if pixel == 15 {
        return [0, 0, 0, 255];
    }
    let bits = 1 + (generation * 3 + target * 5 + pixel) % 7;
    [0, 1, 2, 3].map(|i| {
        if i == 3 || bits & (1 << i) != 0 {
            255
        } else {
            0
        }
    })
}

fn record_pixels(
    list: This,
    generation: usize,
    target: usize,
    image: This,
    output: This,
    descriptor: &mut [u64; 16],
) {
    type Clear = extern "system" fn(This, u64, *const [f32; 4], u32, *const [i32; 4]);
    type CopyTexture =
        extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const [u32; 6]);
    let handle = descriptor.as_mut_ptr() as u64;
    crate::descriptor::create_rtv(null(), image, null(), handle);
    let clear = slot::<Clear>(list, 0x1a0);
    clear(list, handle, &[0., 0., 0., 1.], 0, null());
    for pixel in 0..15 {
        let (x, y) = ((pixel % 4) as i32, (pixel / 4) as i32);
        let mut rect = [x, y, x + 1, y + 1];
        let mut color = rgba(generation, target, pixel).map(|v| f32::from(v) / 255.);
        clear(list, handle, &color, 1, &rect);
        std::hint::black_box(&mut color).fill(0.);
        std::hint::black_box(&mut rect).fill(0);
    }
    std::hint::black_box(descriptor).fill(0);
    let footprint = PlacedFootprint {
        offset: 0,
        format: 28,
        width: 4,
        height: 4,
        depth: 1,
        row_pitch: 256,
    };
    let mut src = Location {
        resource: image,
        kind: 0,
        footprint,
    };
    let mut dst = Location {
        resource: output,
        kind: 1,
        footprint,
    };
    let mut region = [0, 0, 0, 4, 4, 1];
    slot::<CopyTexture>(list, 0x80)(list, &dst, 0, 0, 0, &src, &region);
    std::hint::black_box(&mut src).resource = null();
    std::hint::black_box(&mut dst).resource = null();
    std::hint::black_box(&mut region).fill(0);
}

#[test]
#[ignore = "requires a D3D12 device and exclusive access to process-wide worker counters"]
fn recycled_guest_recordings_preserve_rtv_arguments_pipeline_owners_and_pixels() {
    crate::host::host().expect("a real D3D12 device is required for GPU readback");
    let deferred = std::env::var("VICTORY_DEFER_RECORD").as_deref() == Ok("1");
    let queue_iid = guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    );
    let alloc_iid = guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    );
    let list_iid = guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    );
    let pso_iid = guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    );
    let (mut queue, mut alloc, mut list) = (null(), null(), null());
    assert_eq!(
        crate::queue::create(null(), [0u32; 4].as_ptr().cast(), &queue_iid, &mut queue),
        S_OK
    );
    assert_eq!(
        crate::list::create_allocator(null(), 0, &alloc_iid, &mut alloc),
        S_OK
    );
    assert_eq!(
        crate::list::create_list(null(), 0, 0, alloc, null(), &list_iid, &mut list),
        S_OK
    );
    let targets = [0, 1].map(|_| {
        committed(
            ResourceDesc {
                flags: 1,
                ..texture(4, 4, 28, 1)
            },
            4,
        )
    });
    let outputs = [0, 1].map(|_| committed(buffer(1024), 0));
    let mut descriptor = [0u64; 16];
    let _ = crate::list::defer_stats();
    let mut receipts = [0u64; 12];
    let collect = |sum: &mut [u64; 12]| {
        for (total, delta) in sum.iter_mut().zip(crate::list::defer_stats()) {
            *total += delta;
        }
    };
    for generation in 0..2 {
        if generation > 0 {
            assert_eq!(
                slot::<extern "system" fn(This) -> HRESULT>(alloc, 0x40)(alloc),
                S_OK
            );
            assert_eq!(
                slot::<extern "system" fn(This, This, This) -> HRESULT>(list, 0x50)(
                    list,
                    alloc,
                    null()
                ),
                S_OK
            );
        }
        // SAFETY: the C compute head consists of two nullable pointers and a
        // size. No shader is required to exercise SetPipelineState ownership.
        let head: crate::pipeline::ComputeHead = unsafe { std::mem::zeroed() };
        let mut pipeline = null();
        assert_eq!(
            crate::pipeline::create_compute(null(), &head, &pso_iid, &mut pipeline),
            S_OK
        );
        assert_eq!(crate::object::add_ref(pipeline), 2); // independent observer
        slot::<extern "system" fn(This, This)>(list, 0xc8)(list, pipeline);
        assert_eq!(
            slot::<Release>(pipeline, 0x10)(pipeline),
            1 + u32::from(deferred)
        );
        for target in 0..2 {
            record_pixels(
                list,
                generation,
                target,
                targets[target],
                outputs[target],
                &mut descriptor,
            );
        }
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        if deferred && generation == 0 {
            // Prove one real pool translation. On the second generation go
            // straight from Close to Execute and allow the ordinary join race.
            let deadline = Instant::now() + Duration::from_secs(10);
            while receipts[0] == 0 {
                collect(&mut receipts);
                assert!(
                    Instant::now() < deadline,
                    "closed list was never translated by the pool"
                );
                std::thread::yield_now();
            }
            assert_eq!(receipts[4], 0);
        }
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        assert_eq!(
            slot::<Release>(pipeline, 0x10)(pipeline),
            0,
            "PSO pin survived completed translation"
        );
        for (target, output) in outputs.iter().enumerate() {
            let (mapped, size) = buffer_bytes(*output).unwrap();
            // SAFETY: these are our 1024-byte guest destinations, read after
            // synchronous execution has landed both GPU readbacks.
            let bytes = unsafe { std::slice::from_raw_parts(mapped, size as usize) };
            for pixel in 0..16 {
                let at = (pixel / 4) * 256 + (pixel % 4) * 4;
                assert_eq!(
                    bytes[at..at + 4],
                    rgba(generation, target, pixel),
                    "generation={generation}, target={target}, pixel={pixel}"
                );
            }
        }
    }
    collect(&mut receipts);
    if deferred {
        assert_eq!(
            (receipts[0], receipts[1]),
            (2, 70),
            "all 35 guest calls in each recording"
        );
        assert!(receipts[4] < receipts[0]);
    } else {
        assert_eq!((receipts[0], receipts[1]), (0, 0));
    }
    eprintln!(
        "checked 64 RGBA pixels, generations=2, pool_lists={}, joiner_lists={}, translated_calls={}",
        receipts[0] - receipts[4],
        receipts[4],
        receipts[1]
    );
    for object in [
        list, alloc, queue, targets[0], targets[1], outputs[0], outputs[1],
    ] {
        assert_eq!(slot::<Release>(object, 0x10)(object), 0);
    }
}
