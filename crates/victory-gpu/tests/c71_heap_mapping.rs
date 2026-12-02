//! Cycle 71B: the created-range resolver must not hide the provider's mappings.
//!
//! `CreatedRangeResolver` wraps the production share resolver so a range this
//! backend created is refused by its own name. It is the resolver
//! `sync_title_memory_map` and the heap-identity diagnostic read, so leaving
//! `mappings()` at the trait default made both see zero host-visible mappings
//! and never send a title-memory frame. `resolve_prefix` similarly bypassed
//! the provider's own allocation probe.
//!
//! Clean-room: synthetic addresses only. No guest binary, asset, path or
//! proprietary name.

#![cfg(any(windows, target_os = "macos"))]

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use victory_gpu::native_metal::bindings::{
    self, GuestMapping, GuestRange, GuestRangeResolver, PAGE, ResolveError,
    descriptor_heap_reference,
};
use victory_gpu::native_metal::client::{
    KIND_ACK, KIND_AUTH, KIND_TITLE_MAP, WireV3Client,
};
use victory_gpu::native_metal::queue::{
    CreatedRangeResolver, native_queue_install_client, native_queue_reset, sync_title_memory_map,
    title_map_send_stats,
};

const SECRET: [u8; 32] = [0x5a; 32];
const TEST_TIMEOUT: Duration = Duration::from_secs(5);
/// An unmappable fence-page path, so the test session registers no page.
const NO_FENCE_PAGE: &str = "/nonexistent/victory-test/c71b-gpu-fence.v1.page";

/// Two host-visible mappings and a probe address that is deliberately outside
/// both.
const MAPPING_A: GuestMapping = GuestMapping {
    guest_address: 0x6_0000_0000,
    allocation_id: 17,
    generation: 1,
    byte_offset: 0,
    length: PAGE,
};
const MAPPING_B: GuestMapping = GuestMapping {
    guest_address: 0x6_0001_0000,
    allocation_id: 23,
    generation: 1,
    byte_offset: PAGE,
    length: PAGE,
};
const PROBE_ADDRESS: u64 = 0x7_0000_0000;

/// Serialises this file's tests: they share the process resolver and queue.
fn serialized() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|error| error.into_inner())
}

/// A fake provider with two mappings.
///
/// `resolve` answers only inside those mappings; `resolve_prefix` answers any
/// address with its own allocation (id 77), so a wrapper that calls
/// `inner.resolve(addr, 1)` instead of the override is observable.
#[derive(Default)]
struct TwoMappings {
    resolve_calls: AtomicU64,
    prefix_calls: AtomicU64,
}

impl GuestRangeResolver for TwoMappings {
    fn resolve(&self, address: u64, len: u64) -> Result<GuestRange, ResolveError> {
        self.resolve_calls.fetch_add(1, Ordering::Relaxed);
        for mapping in [MAPPING_A, MAPPING_B] {
            let end = mapping.guest_address.saturating_add(mapping.length);
            if address >= mapping.guest_address && address.saturating_add(len) <= end {
                return Ok(GuestRange {
                    allocation_id: mapping.allocation_id,
                    generation: mapping.generation,
                    byte_offset: mapping.byte_offset,
                    size: mapping.length,
                });
            }
        }
        Err(ResolveError::Unmapped { address, len })
    }

    fn resolve_prefix(&self, _guest_address: u64) -> Result<GuestRange, ResolveError> {
        self.prefix_calls.fetch_add(1, Ordering::Relaxed);
        Ok(GuestRange {
            allocation_id: 77,
            generation: 1,
            byte_offset: 0,
            size: PAGE,
        })
    }

    fn retain(&self, _range: &GuestRange) -> Result<u64, ResolveError> {
        Ok(1)
    }

    fn retire(&self, _token: u64) -> Result<(), ResolveError> {
        Ok(())
    }

    fn mappings(&self) -> Vec<GuestMapping> {
        vec![MAPPING_A, MAPPING_B]
    }
}

/// A bounded loopback host that authenticates one guest and reports every
/// title-memory-map chunk it receives.
struct TitleMapHost {
    port: u16,
    handle: Option<thread::JoinHandle<()>>,
    chunks: mpsc::Receiver<Vec<u8>>,
}

impl TitleMapHost {
    fn spawn() -> Self {
        let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
            .expect("bind loopback");
        let port = listener.local_addr().expect("listener address").port();
        let (sender, chunks) = mpsc::channel();
        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            stream
                .set_read_timeout(Some(TEST_TIMEOUT))
                .expect("server read timeout");
            let Some((kind, payload)) = read_frame(&mut stream) else {
                return;
            };
            assert_eq!(kind, KIND_AUTH, "the first frame must authenticate");
            assert_eq!(payload, SECRET, "the hello must carry the exact secret");
            write_frame(&mut stream, KIND_ACK, &[0]);
            while let Some((kind, payload)) = read_frame(&mut stream) {
                match kind {
                    KIND_TITLE_MAP => {
                        sender.send(payload).expect("report the title map");
                        write_frame(&mut stream, KIND_ACK, &[0]);
                    }
                    other => panic!("unexpected frame kind {other}"),
                }
            }
        });
        Self {
            port,
            handle: Some(handle),
            chunks,
        }
    }

    fn client(&self) -> WireV3Client {
        WireV3Client::connect_with_fence_page(
            &format!("127.0.0.1:{}", self.port),
            &SECRET,
            TEST_TIMEOUT,
            Some(PathBuf::from(NO_FENCE_PAGE)),
        )
        .expect("the fake host accepts the session")
    }

    fn next_chunk(&self) -> Vec<u8> {
        self.chunks
            .recv_timeout(TEST_TIMEOUT)
            .expect("the host saw a title-memory map")
    }
}

impl Drop for TitleMapHost {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_frame(stream: &mut TcpStream) -> Option<(u8, Vec<u8>)> {
    let mut envelope = [0u8; 5];
    stream.read_exact(&mut envelope).ok()?;
    let length =
        usize::try_from(u32::from_le_bytes(envelope[1..].try_into().ok()?)).ok()?;
    let mut payload = vec![0u8; length];
    stream.read_exact(&mut payload).ok()?;
    Some((envelope[0], payload))
}

fn write_frame(stream: &mut TcpStream, kind: u8, payload: &[u8]) {
    let length = u32::try_from(payload.len()).expect("payload fits u32");
    stream.write_all(&[kind]).expect("server kind");
    stream.write_all(&length.to_le_bytes()).expect("server length");
    stream.write_all(payload).expect("server payload");
    stream.flush().expect("server flush");
}

/// The wrapper forwards both mappings and the provider's own
/// `resolve_prefix`, instead of the trait defaults.
#[test]
fn the_created_range_resolver_forwards_mappings_and_the_prefix_probe() {
    let inner = Arc::new(TwoMappings::default());
    let wrapper = CreatedRangeResolver::new(inner.clone());

    let mappings = wrapper.mappings();
    assert_eq!(
        mappings,
        vec![MAPPING_A, MAPPING_B],
        "both inner mappings are reported through the wrapper"
    );

    // The probe address is outside every mapping, so `inner.resolve` refuses
    // it. Only the inner `resolve_prefix` override can answer.
    let probed = wrapper
        .resolve_prefix(PROBE_ADDRESS)
        .expect("the wrapper uses the inner prefix override");
    assert_eq!(probed.allocation_id, 77);
    assert_eq!(inner.prefix_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        inner.resolve_calls.load(Ordering::Relaxed),
        0,
        "resolve_prefix must not fall back to a one-byte resolve"
    );
}

/// With the wrapper installed as the process resolver, a title-memory map
/// carries both ranges to a live session instead of counting
/// `no_mappings`.
#[test]
fn sync_title_memory_map_sends_the_inner_mappings() {
    let _serial = serialized();
    if std::env::var_os("VICTORY_METAL_TITLE_MEMORY_MAP").is_some_and(|value| value == "0") {
        return;
    }
    native_queue_reset();
    let _ = bindings::clear_resolver();
    let host = TitleMapHost::spawn();
    native_queue_install_client(host.client());
    bindings::set_resolver_arc(Arc::new(CreatedRangeResolver::new(Arc::new(
        TwoMappings::default(),
    ))));

    let before = title_map_send_stats();
    let sent = sync_title_memory_map().expect("the host accepts the map");
    assert!(sent, "a non-empty mapping sends a frame");
    let chunk = victory_metal::title_map::decode(&host.next_chunk())
        .expect("the guest sent one well-formed chunk");
    assert_eq!(chunk.ranges.len(), 2, "both inner mappings were sent");
    assert_eq!(chunk.ranges[0].guest_address, MAPPING_A.guest_address);
    assert_eq!(chunk.ranges[0].allocation_id, MAPPING_A.allocation_id);
    assert_eq!(chunk.ranges[1].guest_address, MAPPING_B.guest_address);
    assert_eq!(chunk.ranges[1].allocation_id, MAPPING_B.allocation_id);

    let after = title_map_send_stats();
    assert_eq!(after.ranges, 2, "the resolver enumerated two ranges");
    assert_eq!(after.no_mappings, before.no_mappings, "no empty-map refusal");
    assert_eq!(after.sent, before.sent + 1, "one frame was sent");

    native_queue_reset();
    let _ = bindings::clear_resolver();
}

/// A heap start inside a mapping keeps that allocation's id; a start outside
/// every mapping stays the named provisional form, never a zero (empty) bound.
#[test]
fn a_resolving_heap_start_keeps_its_allocation_id_and_an_unmapped_one_is_provisional() {
    let inner = Arc::new(TwoMappings::default());
    let wrapper = CreatedRangeResolver::new(inner);
    let start = MAPPING_A.guest_address + 0x80;
    let resolved = wrapper
        .resolve(start, 1)
        .expect("the heap start lies inside mapping A");
    let reference = descriptor_heap_reference(start, 16, 128, Some(resolved));
    assert_eq!(
        reference.allocation_id, MAPPING_A.allocation_id,
        "resolved=yes names the real kind-2 allocation id"
    );
    assert_ne!(
        reference.allocation_id, reference.gpu_base,
        "a resolved heap must not keep the provisional guest-address identity"
    );

    let outside = PROBE_ADDRESS;
    let error = wrapper
        .resolve(outside, 1)
        .expect_err("the address lies outside every mapping");
    assert!(matches!(error, ResolveError::Unmapped { .. }));
    let provisional = descriptor_heap_reference(outside, 16, 128, None);
    assert_eq!(
        provisional.allocation_id, outside,
        "the provisional identity is the guest base, classed provisional_identity"
    );
    assert_eq!(provisional.generation, 1);
    assert_eq!(provisional.offset, 0);
    assert_ne!(provisional.allocation_id, 0, "never a silent empty bind");
    assert!(provisional.active, "the heap stays bound");
}
