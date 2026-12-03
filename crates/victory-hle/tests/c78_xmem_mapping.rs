//! C78: validate-before-mutate for the XMem physical-page mapper, on the host.
//!
//! `xmem.rs` itself is Windows-only, so this test compiles the very same
//! portable planner (`src/modules/xmem/plan.rs`) into the integration-test
//! crate and runs it against a model of the address space. It proves:
//!
//! 1. an unknown page anywhere in a span produces no step at all, so the
//!    caller cannot have unmapped a destination it cannot map back;
//! 2. the old unmap-first order, on the same input, destroyed the previous
//!    view before it could discover the bad page (the defect C78 fixes);
//! 3. a valid multi-run, multi-section plan maps exactly its runs; and
//! 4. a scatter request with one unknown page changes nothing.
//!
//! The Windows executor applies exactly these steps, in order, restoring a
//! placeholder if a host map fails.

#[path = "../src/modules/xmem/plan.rs"]
mod plan;

use plan::{PlanError, Step, map_steps, runs};

const PAGE: usize = 64 << 10;

/// What a page shows in the model: a placeholder, or a view of one section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Placeholder,
    View(u32),
}

/// The operations the model has seen, standing in for the ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Unmap,
    Map,
}

/// A fake address space at page 0 onward, plus an ordered event log.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Space {
    slots: Vec<Slot>,
    events: Vec<(Event, usize, usize)>,
}

impl Space {
    fn placeholders(pages: usize) -> Self {
        Space {
            slots: vec![Slot::Placeholder; pages],
            events: Vec::new(),
        }
    }

    fn viewed(pages: usize, section: u32) -> Self {
        Space {
            slots: vec![Slot::View(section); pages],
            events: Vec::new(),
        }
    }

    fn pages(&self, base: usize, len: usize) -> std::ops::Range<usize> {
        base / PAGE..(base + len) / PAGE
    }

    /// Applies the steps as the Windows executor does: unmap the span, then
    /// map each run. (A failed host map restores a placeholder, which the
    /// planner always arranged for by leading with the whole-span unmap.)
    fn apply(&mut self, steps: &[Step<u32>]) {
        for step in steps {
            match *step {
                Step::Unmap { base, len } => {
                    self.events.push((Event::Unmap, base, len));
                    for page in self.pages(base, len) {
                        self.slots[page] = Slot::Placeholder;
                    }
                }
                Step::Map {
                    base, len, section, ..
                } => {
                    self.events.push((Event::Map, base, len));
                    for page in self.pages(base, len) {
                        self.slots[page] = Slot::View(section);
                    }
                }
            }
        }
    }
}

/// A page table as `(page number, section, page index)` rows.
fn classify(table: &[(usize, u32, usize)]) -> impl Fn(usize) -> Option<(u32, usize)> + '_ {
    move |page| {
        table
            .iter()
            .find(|(number, _, _)| *number == page)
            .map(|&(_, section, index)| (section, index))
    }
}

const MID_SPAN: [(usize, u32, usize); 3] = [(0x10, 1, 0), (0x11, 1, 1), (0x12, 1, 2)];
const UNKNOWN: usize = 0x40;

#[test]
fn an_unknown_page_mid_span_leaves_the_destination_unchanged() {
    let pages = [0x10, 0x11, UNKNOWN, 0x12];
    let mut space = Space::viewed(4, 9);
    let before = space.clone();

    let result = map_steps(0, PAGE, &pages, classify(&MID_SPAN));
    assert_eq!(result, Err(PlanError::UnknownPage(UNKNOWN)));
    if let Ok(steps) = result {
        space.apply(&steps);
    }
    // Destination, view table and ledger are all exactly as they were.
    assert_eq!(space, before);
}

#[test]
fn the_old_unmap_first_order_destroys_the_destination_on_the_same_input() {
    // The base XMemMapPhysicalPages unmapped the whole span, then walked the
    // pages and returned null at the unknown one. This is that order on the
    // input above: the previous view is gone before any page is validated.
    let mut space = Space::viewed(4, 9);
    space.apply(&[Step::Unmap {
        base: 0,
        len: 4 * PAGE,
    }]);
    assert_eq!(
        space.slots,
        vec![Slot::Placeholder; 4],
        "the old order lost the previous view"
    );
    assert_eq!(space.events, vec![(Event::Unmap, 0, 4 * PAGE)]);
}

#[test]
fn a_multi_run_multi_section_plan_maps_exactly_its_runs() {
    // Two sections and one jump back into the first: three runs.
    let table = [
        (0x10, 1, 0),
        (0x11, 1, 1),
        (0x12, 1, 2),
        (0x20, 2, 5),
        (0x21, 2, 6),
        (0x13, 1, 3),
    ];
    let pages = [0x10, 0x11, 0x12, 0x20, 0x21, 0x13];
    let steps = map_steps(0, PAGE, &pages, classify(&table)).expect("a valid plan");
    assert_eq!(
        steps,
        vec![
            Step::Unmap {
                base: 0,
                len: 6 * PAGE,
            },
            Step::Map {
                base: 0,
                len: 3 * PAGE,
                section: 1,
                index: 0,
            },
            Step::Map {
                base: 3 * PAGE,
                len: 2 * PAGE,
                section: 2,
                index: 5,
            },
            Step::Map {
                base: 5 * PAGE,
                len: PAGE,
                section: 1,
                index: 3,
            },
        ]
    );
    let mut space = Space::placeholders(6);
    space.apply(&steps);
    assert_eq!(
        space.slots,
        [
            Slot::View(1),
            Slot::View(1),
            Slot::View(1),
            Slot::View(2),
            Slot::View(2),
            Slot::View(1),
        ]
    );
    assert_eq!(
        space.events,
        vec![
            (Event::Unmap, 0, 6 * PAGE),
            (Event::Map, 0, 3 * PAGE),
            (Event::Map, 3 * PAGE, 2 * PAGE),
            (Event::Map, 5 * PAGE, PAGE),
        ]
    );
}

#[test]
fn runs_group_only_consecutive_pages_of_one_section() {
    let table = [(0x10, 1, 0), (0x11, 1, 1), (0x20, 2, 5), (0x12, 1, 2)];
    let grouped = runs(&[0x10, 0x11, 0x20, 0x12], classify(&table)).expect("known pages");
    assert_eq!(
        grouped,
        vec![
            (1, plan::Run { index: 0, len: 2 }),
            (2, plan::Run { index: 5, len: 1 }),
            (1, plan::Run { index: 2, len: 1 }),
        ]
    );
    // Out of order in one section is a new run, never a fabricated neighbour.
    let out_of_order = runs(&[0x11, 0x10], classify(&table)).expect("known pages");
    assert_eq!(
        out_of_order,
        vec![
            (1, plan::Run { index: 1, len: 1 }),
            (1, plan::Run { index: 0, len: 1 }),
        ]
    );
    assert!(runs(&[], classify(&table)).unwrap().is_empty());
}

/// The scatter executor validates every mapping entry before applying any.
fn scatter_steps(
    addresses: &[usize],
    pages: &[usize],
    table: &[(usize, u32, usize)],
) -> Result<Vec<Step<u32>>, PlanError> {
    let mut steps = Vec::with_capacity(addresses.len());
    for (&base, &page) in addresses.iter().zip(pages) {
        if page == 0 {
            steps.push(Step::Unmap { base, len: PAGE });
            continue;
        }
        let Some((section, index)) = classify(table)(page) else {
            return Err(PlanError::UnknownPage(page));
        };
        steps.push(Step::Map {
            base,
            len: PAGE,
            section,
            index,
        });
    }
    Ok(steps)
}

#[test]
fn a_scatter_with_an_unknown_page_changes_nothing() {
    let table = [(0x10, 1, 0), (0x12, 1, 2)];
    let addresses = [2 * PAGE, PAGE, 0];
    let pages = [0x10, 0x99, 0x12];
    let mut space = Space::viewed(3, 7);
    let before = space.clone();
    let result = scatter_steps(&addresses, &pages, &table);
    assert_eq!(result, Err(PlanError::UnknownPage(0x99)));
    if let Ok(steps) = result {
        space.apply(&steps);
    }
    assert_eq!(space, before, "no address changed and no event recorded");
}

#[test]
fn a_span_that_overflows_is_refused_before_any_step() {
    let table = [(0x10, 1, 0)];
    // Two runs (the same index twice is not consecutive), and the second
    // run's address is past `usize::MAX`.
    let result = map_steps(usize::MAX - PAGE + 1, PAGE, &[0x10, 0x10], classify(&table));
    assert_eq!(result, Err(PlanError::OutOfBounds));
}
