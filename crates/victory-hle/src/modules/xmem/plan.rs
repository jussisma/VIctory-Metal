//! The portable planning half of the physical-page mapper.
//!
//! [`crate::modules::xmem`] is Windows-only: it owns the section handles,
//! placeholders and `MapViewOfFile3` calls. The half that decides *whether* a
//! request may be applied at all — every page known, every run of consecutive
//! pages of one section, every address inside the span — is pure and lives
//! here so it can be compiled and tested on the host (aarch64) as well as in
//! the guest.
//!
//! The contract this module exists to make testable (C78):
//!
//! * A plan is *complete* before a single step is produced. An unknown page,
//!   or a span whose address arithmetic would overflow, returns
//!   [`PlanError`] and yields no steps, so the caller cannot have unmapped a
//!   destination it cannot remap.
//! * A caller applies the returned steps in order. The first step returns the
//!   whole span to placeholders; the following steps map one run each. On a
//!   host failure the executor restores a placeholder for the failed run, so
//!   the span is never free address space another mapping could take.
//!
//! `tests/c78_xmem_mapping.rs` includes this file by path and exercises both
//! halves against a fake address space; the same `plan` module is used by the
//! Windows executor.

/// One run of `len` consecutive pages of one section, starting at that
/// section's page `index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    /// Page index in the run's section.
    pub index: usize,
    /// How many consecutive pages the run covers (at least one).
    pub len: usize,
}

/// Why a plan could not be built.
///
/// No variant permits a partial application: [`map_steps`] and [`runs`]
/// return `Err` before producing any step or run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// The page number is not one this process allocated.
    UnknownPage(usize),
    /// The span's length or one of its run addresses overflows `usize`.
    OutOfBounds,
}

/// Groups `pages` into runs of consecutive pages of one section.
///
/// `classify(page)` returns the page's section identity and page index, or
/// `None` if the page is unknown. Every page is classified before the runs
/// are returned: an unknown page anywhere makes the whole plan `Err`, so a
/// caller that unmaps afterwards only ever does so for a span it can map.
///
/// Two pages join a run when they name the same section (by `K`) and the
/// second's index is exactly one past the first's. Pages of two sections, or
/// one section out of order, start a new run.
pub fn runs<K, F>(pages: &[usize], mut classify: F) -> Result<Vec<(K, Run)>, PlanError>
where
    K: Eq + Clone,
    F: FnMut(usize) -> Option<(K, usize)>,
{
    let mut runs: Vec<(K, Run)> = Vec::with_capacity(pages.len());
    for &page in pages {
        let Some((section, index)) = classify(page) else {
            return Err(PlanError::UnknownPage(page));
        };
        match runs.last_mut() {
            Some((first, run)) if *first == section && index == run.index + run.len => {
                run.len += 1;
            }
            _ => runs.push((section, Run { index, len: 1 })),
        }
    }
    Ok(runs)
}

/// One ordered address operation of a validated mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step<K> {
    /// Return `[base, base + len)` to placeholders (and stop showing its
    /// pages there).
    Unmap { base: usize, len: usize },
    /// Map `len` bytes from page `index` on in section `section` at `base`.
    Map {
        base: usize,
        len: usize,
        section: K,
        index: usize,
    },
}

/// The complete step list that maps `pages` over `[base, base + n * page)`,
/// or `Err` if any page is unknown or the span overflows.
///
/// The list always starts with the whole-span [`Step::Unmap`], exactly as the
/// previous executor did, followed by one [`Step::Map`] per run. Building the
/// list classifies every page and computes every run address before returning,
/// so an error leaves the caller's address space untouched.
pub fn map_steps<K, F>(
    base: usize,
    page: usize,
    pages: &[usize],
    classify: F,
) -> Result<Vec<Step<K>>, PlanError>
where
    K: Eq + Clone,
    F: FnMut(usize) -> Option<(K, usize)>,
{
    let runs = runs(pages, classify)?;
    let total = pages
        .len()
        .checked_mul(page)
        .ok_or(PlanError::OutOfBounds)?;
    let mut steps = Vec::with_capacity(1 + runs.len());
    steps.push(Step::Unmap { base, len: total });
    let mut offset = 0;
    for (section, run) in runs {
        let at = base.checked_add(offset).ok_or(PlanError::OutOfBounds)?;
        let len = run.len.checked_mul(page).ok_or(PlanError::OutOfBounds)?;
        steps.push(Step::Map {
            base: at,
            len,
            section,
            index: run.index,
        });
        offset = offset.checked_add(len).ok_or(PlanError::OutOfBounds)?;
    }
    Ok(steps)
}
