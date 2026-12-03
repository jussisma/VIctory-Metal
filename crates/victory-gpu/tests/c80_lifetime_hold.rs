//! A guest backing token is held until the host's completion page proves the
//! submission that recorded it retired.
//!
//! The native transport commits asynchronously: its version-3 reply is written
//! after `commit`, not after GPU completion (ADR-017). A list that is reset or
//! released as soon as `ExecuteCommandLists` returns therefore cannot retire
//! the descriptor-table lease and resolved pins its recording took: a committed
//! command buffer may still read those bytes. The host's shared completion page
//! is the only proof the GPU finished, so the guest holds each batch of tokens
//! behind the sequence of the submission that recorded it and releases it in
//! push order when the page passes that sequence.
//!
//! This test pins the portable part of that contract — the hold queue that
//! `native_metal::queue` drains from the fence poll — so the ordering is
//! checked without a title or a GPU. The device-level half is
//! `victory-metal`'s `c80_lifetime_order_gpu` and the unit test
//! `guest_backing_is_held_until_the_page_completes_the_submission`.

use victory_gpu::RetainedPins;

/// A batch recorded at sequence 4 is not released at 3. Before the hold queue
/// existed the reply at `commit` released it directly, which is the reported
/// lifetime failure: the guest recycled backing a committed buffer still read.
#[test]
fn a_recorded_batch_is_held_until_its_sequence_completes() {
    let mut pins = RetainedPins::new();
    assert!(
        pins.push(4, &[0x1000, 0x1001]).is_empty(),
        "a batch behind an incomplete sequence is held"
    );
    assert_eq!(pins.len(), 1);
    assert!(
        pins.drain_upto(3).is_empty(),
        "3 < 4 must not release the batch"
    );
    assert_eq!(pins.len(), 1, "still held after a stale completion");
    assert_eq!(pins.drain_upto(4), vec![0x1000, 0x1001]);
    assert!(pins.is_empty());
}

/// Release is FIFO: an incomplete front batch holds a later one even when its
/// own sequence is already covered, because the registry observes release
/// order.
#[test]
fn an_incomplete_front_batch_holds_later_ones() {
    let mut pins = RetainedPins::new();
    pins.push(9, &[0x900]);
    pins.push(5, &[0x500]);
    assert!(pins.drain_upto(8).is_empty());
    assert_eq!(pins.len(), 2);
    assert_eq!(pins.drain_upto(9), vec![0x900, 0x500]);
}

/// A batch pushed after the page already covered its sequence is retired at
/// once, never pinned behind a future completion.
#[test]
fn a_late_batch_already_covered_is_released_on_push() {
    let mut pins = RetainedPins::new();
    pins.push(4, &[0x400]);
    assert_eq!(pins.drain_upto(4), vec![0x400]);
    assert_eq!(pins.push(2, &[0x200]), vec![0x200]);
    assert!(pins.is_empty());
    assert_eq!(pins.released_on_push(), 1);
}

/// The completion watermark never moves backwards, so a stale drain cannot
/// re-open a released batch or lower what the page proved.
#[test]
fn a_stale_drain_never_moves_the_watermark_back() {
    let mut pins = RetainedPins::new();
    pins.push(7, &[0x700]);
    assert_eq!(pins.drain_upto(9), vec![0x700]);
    assert!(pins.drain_upto(1).is_empty());
    assert_eq!(pins.completed(), 9);
}

/// A session that ends cannot still have a live command buffer reading the
/// backing, so everything it held is returned for immediate retirement.
#[test]
fn a_lost_session_releases_everything_it_held() {
    let mut pins = RetainedPins::new();
    pins.push(5, &[0x500]);
    pins.push(6, &[0x600, 0x601]);
    assert_eq!(pins.high_watermark(), 2);
    assert_eq!(pins.clear(), vec![0x500, 0x600, 0x601]);
    assert!(pins.is_empty());
    assert_eq!(pins.completed(), 0, "a new session starts at zero");
}

/// An empty batch is never queued and does not raise the watermark.
#[test]
fn an_empty_batch_is_not_queued() {
    let mut pins = RetainedPins::new();
    assert!(pins.push(3, &[]).is_empty());
    assert!(pins.is_empty());
    assert_eq!(pins.high_watermark(), 0);
}
