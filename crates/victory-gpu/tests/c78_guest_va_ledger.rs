//! C78: the guest VA ledger as a non-blocking instrument.
//!
//! `record()` is called from under the xmem physical-page lock. The old
//! implementation formatted and logged synchronously there, so an armed trace
//! could stall the GPU pipeline. This binary proves the replacement is safe to
//! drive from many threads at once: it cannot deadlock, and the bounded ring
//! never grows past its cap while the ledger's totals stay exact.

use victory_gpu::guest_va::{self, MAX_RECORDS, Op, TRACE_ENV};

/// Reads one `name=value` field from a summary line.
fn field(line: &str, name: &str) -> Option<u64> {
    line.split_whitespace()
        .find_map(|part| part.strip_prefix(name)?.parse().ok())
}

#[test]
fn sixteen_concurrent_recorders_stay_bounded_and_never_deadlock() {
    // SAFETY: this integration-test binary runs exactly this one test, so no
    // other thread reads the environment while it is written; `enabled()`
    // caches the value on the first call below, before any thread starts.
    unsafe { std::env::set_var(TRACE_ENV, "1") };
    assert!(guest_va::enabled(), "the trace is armed for this test");

    const THREADS: usize = 16;
    const PER: usize = 512;
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            scope.spawn(move || {
                for i in 0..PER {
                    let n = thread * PER + i;
                    guest_va::record(
                        Op::Map,
                        n * 0x1000,
                        0x1000,
                        guest_va::PAGE_READWRITE,
                        "test.concurrent",
                    );
                }
            });
        }
    });
    // The fatal path's drain must also complete and not lose the totals.
    guest_va::flush();

    let summary = guest_va::summary_line();
    let maps = field(&summary, "maps=").expect("maps field");
    assert_eq!(
        maps,
        (THREADS * PER) as u64,
        "every record is counted even when lines are dropped: {summary}"
    );
    let retained = field(&summary, "retained=").expect("retained field");
    assert!(
        retained <= MAX_RECORDS as u64,
        "retained {retained} past the cap {MAX_RECORDS}: {summary}"
    );
}
