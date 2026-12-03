//! C80: the ownership invariants of the physical-page mapper, on the host.
//!
//! `xmem.rs` is Windows-only, so this test compiles its portable planner
//! (`src/modules/xmem/plan.rs`) into the integration-test crate and checks the
//! properties the armed fault dump relies on:
//!
//! 1. a validated plan maps each page of a request at exactly
//!    `base + k * 64 KiB`, from exactly the section page the page table names,
//!    including a page order that wraps in the section (the real layout: a
//!    rotated run whose file offsets are not consecutive);
//! 2. one section page mapped at two guest addresses keeps *both* addresses
//!    (an intentional alias) and never loses the first;
//! 3. a mapping at an address already showing another page replaces it
//!    instead of accumulating a second owner;
//! 4. the guest VA ledger's per-page index names the second address of the
//!    same backing, from the record alone and with no GPU.
//!
//! The mapper itself is exercised on Windows by its own tests; these are the
//! portable invariants its address and section-offset arithmetic must keep.

#[path = "../src/modules/xmem/plan.rs"]
mod plan;

use std::collections::HashMap;

use plan::{Step, map_steps, runs};
use victory_gpu::guest_va::{Ledger, Op, PAGE_READWRITE};

const PAGE: usize = 64 << 10;

/// The slice a request's page number shows: section identity and page index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Section(u32);

/// A model of the mapper's `views`/`shown` bookkeeping at 64 KiB granularity.
///
/// `views` is the current view at each guest address; `shown` is every address
/// showing a given section page. Both are what `Physical::views` and
/// `Physical::shown` are, and they must move together on every map and unmap.
#[derive(Default)]
struct Space {
    views: HashMap<usize, (Section, usize)>,
    shown: HashMap<(Section, usize), Vec<usize>>,
}

impl Space {
    fn map(&mut self, base: usize, pages: &[(Section, usize)]) {
        for (k, &(section, index)) in pages.iter().enumerate() {
            let at = base + k * PAGE;
            self.views.insert(at, (section, index));
            let addresses = self.shown.entry((section, index)).or_default();
            if !addresses.contains(&at) {
                addresses.push(at);
            }
        }
    }

    fn unmap(&mut self, base: usize, pages: usize) {
        for k in 0..pages {
            let at = base + k * PAGE;
            if let Some((section, index)) = self.views.remove(&at)
                && let Some(addresses) = self.shown.get_mut(&(section, index))
            {
                addresses.retain(|&shown| shown != at);
                if addresses.is_empty() {
                    self.shown.remove(&(section, index));
                }
            }
        }
    }

    fn aliases(&self, page: (Section, usize)) -> Vec<usize> {
        let mut addresses = self.shown.get(&page).cloned().unwrap_or_default();
        addresses.sort_unstable();
        addresses
    }
}

/// One page table over two sections, with a range whose file offsets wrap,
/// matching the boot's layout: section 8 shown at section pages
/// 2352, 2512, 2528..2960 and 0..752 in one contiguous guest range.
fn rotated_pages() -> Vec<(Section, usize)> {
    let a = Section(8);
    let mut pages = Vec::new();
    pages.extend((2352..2960).map(|i| (a, i)));
    pages.extend((0..752).map(|i| (a, i)));
    pages.extend((752..2352).map(|i| (a, i)));
    pages
}

#[test]
fn a_validated_plan_maps_every_page_from_its_own_section_page_at_its_own_address() {
    let table = rotated_pages();
    let base = 0x0e2c_0000usize;

    // A request whose page table knows none of its pages changes nothing.
    let unknown = map_steps(base, PAGE, &[0, 1], |_| None::<(Section, usize)>)
        .expect_err("unknown page");
    assert_eq!(unknown, plan::PlanError::UnknownPage(0));

    // The planner classifies by page number, exactly as `xmem` looks it up in
    // `physical.pages`.
    let numbers: Vec<usize> = (0..table.len()).collect();
    let steps = map_steps(base, PAGE, &numbers, |number| table.get(number).copied())
        .expect("every page is known");

    let mut seen: Vec<(Section, usize)> = Vec::new();
    for step in &steps {
        match step {
            Step::Unmap { base: at, len } => {
                assert_eq!(*at, base);
                assert_eq!(*len, table.len() * PAGE);
            }
            Step::Map {
                base: at,
                len,
                section,
                index,
            } => {
                let first = (*at - base) / PAGE;
                for k in 0..(*len / PAGE) {
                    assert_eq!(
                        table[first + k],
                        (*section, index + k),
                        "page {} maps the wrong section page",
                        first + k
                    );
                    seen.push(table[first + k]);
                }
            }
        }
    }
    assert_eq!(seen, table, "each page appears once, in request order");
    let mut unique = seen.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), seen.len(), "no section page is mapped twice");
}

#[test]
fn one_section_page_at_two_addresses_keeps_both_and_a_replacement_replaces() {
    let mut space = Space::default();
    let page = (Section(8), 2581);
    space.map(0x0edc_0000, &[page]);
    assert_eq!(space.aliases(page), vec![0x0edc_0000]);
    // The title maps the same slice into its pool too: both addresses stay.
    space.map(0x0615_9000_0000, &[page]);
    assert_eq!(
        space.aliases(page),
        vec![0x0edc_0000, 0x0615_9000_0000],
        "an intentional alias keeps the first mapping"
    );
    // A different page at the first address replaces that view, not the alias.
    // Every caller unmaps the destination span before mapping (the executor's
    // first step, `map_alias`, `back_committed_region`'s overlap check), so
    // the model does the same.
    space.unmap(0x0edc_0000, 1);
    space.map(0x0edc_0000, &[(Section(8), 2582)]);
    assert_eq!(space.aliases(page), vec![0x0615_9000_0000]);
    assert_eq!(space.aliases((Section(8), 2582)), vec![0x0edc_0000]);
    // Unmapping the alias leaves the replacement alone.
    space.unmap(0x0615_9000_0000, 1);
    assert!(space.aliases(page).is_empty());
    assert_eq!(space.aliases((Section(8), 2582)), vec![0x0edc_0000]);
}

#[test]
fn a_page_run_is_one_run_only_when_the_section_indices_are_consecutive() {
    let a = Section(8);
    let b = Section(9);
    let pages = [(a, 5), (a, 6), (a, 8), (b, 0), (b, 1)];
    let groups = runs(&(0..pages.len()).collect::<Vec<_>>(), |i| Some(pages[i]))
        .expect("all known");
    assert_eq!(
        groups,
        vec![
            (a, plan::Run { index: 5, len: 2 }),
            (a, plan::Run { index: 8, len: 1 }),
            (b, plan::Run { index: 0, len: 2 }),
        ],
        "a gap or a different section starts a new run"
    );
}

#[test]
fn the_page_index_keeps_the_same_backing_at_a_second_address_across_ring_turnover() {
    let mut ledger = Ledger::with_capacity(2);
    let first = 0x0edc_0000usize;
    let second = 0x0615_9000_0000usize;
    ledger.record_detail(Op::Map, first, PAGE, PAGE_READWRITE, "xmem.pages", 0xabc);
    ledger.record_detail(Op::Map, second, PAGE, PAGE_READWRITE, "xmem.pages", 0xabc);
    // Turn the ring over: only the page index can still answer.
    for i in 0..64usize {
        ledger.record(Op::Map, 0x4000_0000 + i * PAGE, PAGE, PAGE_READWRITE, "other");
    }
    let aliases = ledger.aliases_of(0xabc, first, 8);
    assert_eq!(aliases.len(), 1, "{aliases:?}");
    assert_eq!(aliases[0].base, second);
    assert_eq!(aliases[0].owner, "xmem.pages");
    let last = ledger.page_last(first).expect("the first page is still indexed");
    assert_eq!(last.detail, 0xabc);
}
