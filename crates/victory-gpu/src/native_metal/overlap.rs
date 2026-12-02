//! C70: `first_bind_during_translation`, the overlap of the world's pipeline
//! registration storm with the first binds that use those pipelines.
//!
//! The native host translates a pipeline's shaders on registration (the
//! guest log's `shader translated … cached=false cache_probe="miss-key"`
//! lines) while the render thread keeps binding pipelines the title already
//! has. The world-load guest fault was reproduced twice with that overlap and
//! not in a warm run that passed the same frame with a settled cache, so it is
//! counted two ways:
//!
//! - [`Census::first_bind_during_translation`]: a pipeline's first bind while
//!   a registration is literally in flight on another thread (the strict
//!   overlap).
//! - [`Census::first_binds_in_translating_frame`]: a pipeline's first bind in
//!   a frame during which at least one registration settled, since
//!   [`Census::note_if`] took the last frame boundary (the overlap the guest
//!   log shows, where the bind's typed log line lands between
//!   `native pipeline registered` lines).
//!
//! `VICTORY_PIPELINE_OVERLAP=1` arms the counter; `VICTORY_GUEST_VA_TRACE=1`
//! arms it too, so one boot settles both questions.
//!
//! Off by default: the disarmed path is one cached boolean read per bind and
//! per frame, keeps no set, allocates nothing and logs nothing.
//! [`Census::note_if`] and [`Census::note_frame_if`] make that testable
//! without touching the environment.
//!
//! # Line shapes
//!
//! ```text
//! pipeline_overlap first_bind_during_translation=17 first_bind_in_translating_frame=402 stage=graphics pipeline=12043 registrations_in_flight=2 translating_frame=true binds=2440 first_binds=1204
//! pipeline_overlap_summary first_bind_during_translation=17 first_bind_in_translating_frame=402 binds=9000 first_binds=6140 registrations=12000 drops=0 tracked=6140 lines=64
//! ```

use std::collections::BTreeSet;
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::guest_va;

/// The counter's own switch.
pub const OVERLAP_ENV: &str = "VICTORY_PIPELINE_OVERLAP";
/// Pipeline ids whose first bind is remembered (past it, the smallest id is
/// forgotten and a repeat bind counts again: the class stays visible, the
/// memory stays bounded).
pub const MAX_TRACKED: usize = 65_536;
/// Lines printed for individual overlaps; past it only the totals move.
pub const MAX_LINES: u64 = 64;

/// Whether the counter is on. Read once.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(OVERLAP_ENV).is_some_and(|v| !v.is_empty() && v != "0")
            || std::env::var_os(guest_va::TRACE_ENV).is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// The counts, kept independent of whether a line was printed.
#[derive(Debug, Default)]
pub struct Census {
    bound: BTreeSet<u64>,
    binds: u64,
    first_binds: u64,
    overlaps: u64,
    frame_overlaps: u64,
    /// The registration epoch at the last frame boundary.
    frame_registrations: u64,
    tracked_drops: u64,
    lines: u64,
}

impl Census {
    /// One frame boundary: registrations settled before it do not overlap a
    /// bind in the next one. `armed` false does not even move the mark.
    pub fn note_frame_if(&mut self, armed: bool, registrations_settled: u64) {
        if armed {
            self.frame_registrations = registrations_settled;
        }
    }

    /// One `SetPipelineState`: counts it when it is the pipeline's first bind
    /// and a registration is in flight (`registrations_in_flight > 0`) or
    /// settled during this frame (`registrations_settled >
    /// frame_registrations`). Returns the line to print, if any.
    ///
    /// `armed` is [`enabled`] at the call site; `false` leaves every counter
    /// untouched.
    pub fn note_if(
        &mut self,
        armed: bool,
        stage: &'static str,
        pipeline_id: u64,
        registrations_in_flight: usize,
        registrations_settled: u64,
    ) -> Option<String> {
        if !armed {
            return None;
        }
        self.binds = self.binds.saturating_add(1);
        let first = if self.bound.contains(&pipeline_id) {
            false
        } else {
            if self.bound.len() >= MAX_TRACKED {
                // Forget the smallest id so the set stays bounded; the drop
                // is counted so a re-count is visible.
                if let Some(&smallest) = self.bound.iter().next() {
                    self.bound.remove(&smallest);
                }
                self.tracked_drops = self.tracked_drops.saturating_add(1);
            }
            self.bound.insert(pipeline_id);
            self.first_binds = self.first_binds.saturating_add(1);
            true
        };
        if !first {
            return None;
        }
        let translating_frame = registrations_settled > self.frame_registrations;
        if translating_frame {
            self.frame_overlaps = self.frame_overlaps.saturating_add(1);
        }
        let in_flight = registrations_in_flight > 0;
        if in_flight {
            self.overlaps = self.overlaps.saturating_add(1);
        }
        if !(in_flight || translating_frame) {
            return None;
        }
        if self.lines >= MAX_LINES {
            return None;
        }
        self.lines = self.lines.saturating_add(1);
        Some(format!(
            "pipeline_overlap first_bind_during_translation={} \
             first_bind_in_translating_frame={} stage={} pipeline={} \
             registrations_in_flight={} translating_frame={} binds={} first_binds={}",
            self.overlaps,
            self.frame_overlaps,
            stage,
            pipeline_id,
            registrations_in_flight,
            translating_frame,
            self.binds,
            self.first_binds
        ))
    }

    /// One `SetPipelineState` with the counter already armed.
    pub fn note(
        &mut self,
        stage: &'static str,
        pipeline_id: u64,
        in_flight: usize,
        settled: u64,
    ) -> Option<String> {
        self.note_if(true, stage, pipeline_id, in_flight, settled)
    }

    /// First binds that saw a registration in flight.
    pub fn first_bind_during_translation(&self) -> u64 {
        self.overlaps
    }

    /// First binds in a frame during which registrations settled.
    pub fn first_binds_in_translating_frame(&self) -> u64 {
        self.frame_overlaps
    }

    /// First binds observed (a repeat bind of the same pipeline is not one).
    pub fn first_binds(&self) -> u64 {
        self.first_binds
    }

    /// Binds observed.
    pub fn binds(&self) -> u64 {
        self.binds
    }

    /// Pipeline ids forgotten to keep the set bounded.
    pub fn tracked_drops(&self) -> u64 {
        self.tracked_drops
    }

    /// The end-of-boot summary line.
    pub fn summary_line(&self, registrations: u64) -> String {
        format!(
            "pipeline_overlap_summary first_bind_during_translation={} \
             first_bind_in_translating_frame={} binds={} first_binds={} \
             registrations={} drops={} tracked={} lines={}",
            self.overlaps,
            self.frame_overlaps,
            self.binds,
            self.first_binds,
            registrations,
            self.tracked_drops,
            self.bound.len(),
            self.lines
        )
    }
}

static CENSUS: LazyLock<Mutex<Census>> = LazyLock::new(|| Mutex::new(Census::default()));

fn census() -> std::sync::MutexGuard<'static, Census> {
    CENSUS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Counts one `SetPipelineState` of `pipeline_id` and prints the bounded
/// overlap line when it is a first bind during translation.
pub fn note_pipeline_bind(stage: &'static str, pipeline_id: u64) {
    if !enabled() || pipeline_id == 0 {
        return;
    }
    let snapshot = crate::native_metal::pso::registration_snapshot();
    let line = {
        let mut census = census();
        census.note_if(
            true,
            stage,
            pipeline_id,
            snapshot.in_flight,
            snapshot.epoch,
        )
    };
    if let Some(line) = line {
        tracing::info!(target: "pipeline_overlap", "{}", line);
    }
}

/// Marks a frame boundary, for the "translating frame" half of the count.
pub fn note_frame() {
    if !enabled() {
        return;
    }
    let settled = crate::native_metal::pso::registration_epoch();
    census().note_frame_if(true, settled);
}

/// First binds that saw a registration in flight (0 when disarmed).
pub fn first_bind_during_translation() -> u64 {
    census().first_bind_during_translation()
}

/// First binds in a frame during which registrations settled (0 when
/// disarmed).
pub fn first_binds_in_translating_frame() -> u64 {
    census().first_binds_in_translating_frame()
}

/// The end-of-boot line: `None` when the counter is off, so a disarmed boot
/// prints nothing.
pub fn summary_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let registrations = crate::native_metal::pso::registration_snapshot().epoch;
    Some(census().summary_line(registrations))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disarmed_census_keeps_every_counter_at_zero() {
        let mut census = Census::default();
        census.note_frame_if(false, 10);
        assert!(
            census.note_if(false, "graphics", 7, 3, 10).is_none(),
            "a disarmed bind prints nothing"
        );
        assert_eq!(census.binds(), 0);
        assert_eq!(census.first_binds(), 0);
        assert_eq!(census.first_bind_during_translation(), 0);
        assert_eq!(census.first_binds_in_translating_frame(), 0);
        assert_eq!(census.tracked_drops(), 0);
        assert!(census.bound.is_empty());
        assert_eq!(census.frame_registrations, 0, "the frame mark did not move");
    }

    #[test]
    fn a_first_bind_with_registration_in_flight_is_counted() {
        let mut census = Census::default();
        census.note_frame_if(true, 10);
        let line = census
            .note("graphics", 12043, 2, 10)
            .expect("a line");
        assert!(line.starts_with(
            "pipeline_overlap first_bind_during_translation=1 \
             first_bind_in_translating_frame=0 stage=graphics pipeline=12043"
        ));
        assert!(line.contains("registrations_in_flight=2"));
        assert!(line.contains("translating_frame=false"));
        assert_eq!(census.first_bind_during_translation(), 1);
        assert_eq!(census.first_binds_in_translating_frame(), 0);
        assert_eq!(census.first_binds(), 1);
        assert_eq!(census.binds(), 1);
    }

    #[test]
    fn a_first_bind_with_nothing_in_flight_is_not_counted() {
        let mut census = Census::default();
        census.note_frame_if(true, 10);
        assert!(census.note("graphics", 1, 0, 10).is_none());
        assert_eq!(census.first_bind_during_translation(), 0);
        assert_eq!(census.first_binds_in_translating_frame(), 0);
        assert_eq!(census.first_binds(), 1, "the bind was still a first bind");
        // The counter is still 0 for a later bind of the same pipeline that
        // happens to overlap: it is not a first bind any more.
        assert!(census.note("graphics", 1, 4, 10).is_none());
        assert_eq!(census.first_bind_during_translation(), 0);
        assert_eq!(census.binds(), 2);
    }

    #[test]
    fn a_first_bind_in_a_frame_where_registrations_settled_is_counted() {
        let mut census = Census::default();
        census.note_frame_if(true, 10);
        // A registration settled since the frame boundary; nothing is in
        // flight *now*, which is how the guest log's interleaving looks.
        let line = census.note("pixel", 55, 0, 11).expect("a line");
        assert!(line.contains("first_bind_during_translation=0"));
        assert!(line.contains("first_bind_in_translating_frame=1"));
        assert!(line.contains("translating_frame=true"));
        // The next frame settles nothing: the same shape is not counted.
        census.note_frame_if(true, 11);
        assert!(census.note("pixel", 56, 0, 11).is_none());
        assert_eq!(census.first_binds_in_translating_frame(), 1);
        assert_eq!(census.first_binds(), 2);
    }

    #[test]
    fn a_repeat_bind_never_counts_as_an_overlap() {
        let mut census = Census::default();
        assert!(census.note("pixel", 9, 0, 0).is_none());
        for _ in 0..10 {
            assert!(census.note("pixel", 9, 3, 0).is_none(), "not a first bind");
        }
        assert_eq!(census.first_bind_during_translation(), 0);
        assert_eq!(census.binds(), 11);
        assert_eq!(census.first_binds(), 1);
    }

    #[test]
    fn lines_are_bounded_but_the_counter_is_not() {
        let mut census = Census::default();
        for id in 0..(MAX_LINES + 20) {
            let _ = census.note("compute", id, 1, 0);
        }
        assert_eq!(census.lines, MAX_LINES);
        assert_eq!(census.first_bind_during_translation(), MAX_LINES + 20);
    }

    #[test]
    fn the_tracked_set_is_bounded_and_every_forgotten_id_is_counted() {
        let mut census = Census::default();
        for id in 0..(MAX_TRACKED as u64 + 5) {
            let _ = census.note("graphics", id, 0, 0);
        }
        assert!(census.bound.len() <= MAX_TRACKED);
        assert_eq!(census.tracked_drops(), 5);
        assert_eq!(census.first_binds(), MAX_TRACKED as u64 + 5);
    }

    #[test]
    fn the_summary_has_a_fixed_greppable_shape() {
        let mut census = Census::default();
        let _ = census.note("graphics", 1, 1, 0);
        let summary = census.summary_line(12000);
        assert!(summary.starts_with("pipeline_overlap_summary first_bind_during_translation=1"));
        for field in [
            "first_bind_in_translating_frame=0",
            "binds=1",
            "first_binds=1",
            "registrations=12000",
            "drops=0",
            "tracked=1",
            "lines=1",
        ] {
            assert!(summary.contains(field), "{field} in {summary}");
        }
    }

    #[test]
    fn the_disarmed_global_counter_stays_at_zero() {
        if std::env::var_os(OVERLAP_ENV).is_some() || std::env::var_os(guest_va::TRACE_ENV).is_some()
        {
            return;
        }
        note_frame();
        note_pipeline_bind("graphics", 42);
        assert_eq!(first_bind_during_translation(), 0);
        assert_eq!(first_binds_in_translating_frame(), 0);
        assert!(summary_line().is_none(), "a disarmed boot prints nothing");
    }
}
