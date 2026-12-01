//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! A pixel's discard (`s_andn2 live, live, exec`, then "no lane is left":
//! the exit) is the exception: on the console a discarded lane whose quad
//! has a live lane stays in EXEC (`s_wqm` of the live mask), a helper of
//! the quad's derivatives, and no lane takes the exit while its wave has a
//! live lane. Here it runs on as a live lane and is discarded at that point
//! ([`Structured::discards`]): the host's `discard` keeps it as a helper
//! (derivatives read it) and drops its outputs and stores.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::resource::lane_of;

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// this value is a dword of.
    Opaque(Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    /// The last variable each node tests: a conjunction with a branch born
    /// above them all is a walk with a one-node table, not the two-operand
    /// apply (see [`Bools::and_above`]).
    width: Vec<u32>,
    unique: Map<(u32, Bool, Bool), Bool>,
    memo: Map<(Bool, Bool, Bool), Bool>,
    /// `ite` with a constant branch is an `and`, an `or` or a `not`; these
    /// tables hold those results, keyed by two nodes or one instead of the
    /// three the general apply hashes. They dominate the pass.
    ands: Map<(Bool, Bool), Bool>,
    ors: Map<(Bool, Bool), Bool>,
    nots: Map<Bool, Bool>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
    /// Calls of [`Bools::and`] (each recursive step) and [`Bools::mk`]: what
    /// a structurisation cost the diagram, counted rather than timed.
    calls: (u64, u64),
}

/// The tables below have small integer keys; SipHash dominated run time. The
/// emitter's tables (`emit::lower`, `emit::bitcode`) use the same hasher.
pub type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// A set of what a walk has met: a list scan while it is small (most lane
/// masks are a handful of nodes), a hash set once it grows.
struct Seen<T> {
    list: Vec<T>,
    set: Set<T>,
}

impl<T> Default for Seen<T> {
    fn default() -> Self {
        Seen {
            list: Vec::new(),
            set: Set::default(),
        }
    }
}

impl<T: Copy + Eq + std::hash::Hash> Seen<T> {
    const SCAN: usize = 32;

    /// Adds `x`; false if it was already in.
    fn insert(&mut self, x: T) -> bool {
        if self.set.is_empty() {
            if self.list.contains(&x) {
                return false;
            }
            if self.list.len() < Self::SCAN {
                self.list.push(x);
                return true;
            }
            self.set.extend(self.list.drain(..));
        }
        self.set.insert(x)
    }
}

/// FxHash's multiply-rotate step.
#[derive(Default)]
pub struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Cap the `ite` memo table so complex shaders cannot trigger multi-tens-of-MB
/// HashMap resizes (e.g. 35 MB at 2^21 buckets) under concurrent compilation.
const MAX_MEMO: usize = 1 << 18;

/// Nodes a diagram holds when its tables are reserved for a heavy one: a
/// small program's diagram is far below this and pays nothing, while a heavy
/// program's (hundreds of thousands of nodes) skips the early doublings that
/// rehash every node once per doubling — the pass's largest allocation
/// traffic (about 25 MB of tables per heavy container).
const LARGE_DIAGRAM: usize = 1 << 14;
/// What the node and unique tables are reserved to at [`LARGE_DIAGRAM`]:
/// growth past it is unchanged, so the reservation only removes the doublings
/// below it.
const RESERVE_NODES: usize = 1 << 18;

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            width: vec![0, 0],
            unique: Map::default(),
            memo: Map::default(),
            ands: Map::default(),
            ors: Map::default(),
            nots: Map::default(),
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
            calls: (0, 0),
        }
    }

    /// Empties the diagram for a new pass, keeping its tables' capacity: a
    /// restart after a refuted join numbers every node exactly as a new
    /// diagram would, without growing (and rehashing) every table again.
    /// The call counts carry on: they are the structurisation's cost.
    fn clear(&mut self) {
        self.nodes.truncate(2);
        self.width.truncate(2);
        self.unique.clear();
        self.memo.clear();
        self.ands.clear();
        self.ors.clear();
        self.nots.clear();
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.overflow = false;
    }

    /// Reserves the node tables once a diagram is known to be large (see
    /// [`LARGE_DIAGRAM`]). Four times the reservation made a heavy diagram
    /// overshoot (a table sized for a million nodes where 619,000 were used),
    /// which cost more than the doublings it removed.
    fn reserve_for_a_large_diagram(&mut self) {
        if self.nodes.capacity() >= RESERVE_NODES {
            return;
        }
        self.nodes.reserve(RESERVE_NODES - self.nodes.len());
        self.width.reserve(RESERVE_NODES - self.width.len());
        self.unique
            .reserve(RESERVE_NODES.saturating_sub(self.unique.len()));
        self.ands
            .reserve(RESERVE_NODES / 4 - self.ands.len().min(RESERVE_NODES / 4));
        self.ors
            .reserve(RESERVE_NODES / 4 - self.ors.len().min(RESERVE_NODES / 4));
    }

    /// `(and, mk)`: the calls of the diagram's conjunction (every recursive
    /// step) and of its node constructor so far. Benchmarks read it.
    #[doc(hidden)]
    pub fn calls(&self) -> (u64, u64) {
        self.calls
    }

    /// Nodes in the diagram's table (both constants included).
    #[doc(hidden)]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The atoms, in variable order.
    #[doc(hidden)]
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// The variable `b` tests first; [`TERMINAL`] for the constants.
    fn top(&self, b: Bool) -> u32 {
        self.nodes[b.0 as usize].0
    }

    /// The latest reverse-postorder block any atom of `b` is born in.
    fn latest_born(&self, b: Bool) -> usize {
        match self.nodes[b.0 as usize] {
            (TERMINAL, ..) => 0,
            (v, lo, hi) if lo.0 <= 1 && hi.0 <= 1 => self.born[v as usize],
            _ => self
                .vars(b)
                .into_iter()
                .map(|v| self.born[v as usize])
                .max()
                .unwrap_or(0),
        }
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    #[cfg(test)]
    fn size_of(&self, f: Bool) -> usize {
        let (mut seen, mut stack) = (Set::default(), vec![f]);
        while let Some(g) = stack.pop() {
            let (v, lo, hi) = self.nodes[g.0 as usize];
            if v != TERMINAL && seen.insert(g) {
                stack.extend([lo, hi]);
            }
        }
        seen.len()
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    /// The variables `b` tests, in the order a depth-first walk meets them.
    /// Each node is visited once: scanning lists of every node and variable
    /// seen made this quadratic in the size of `b`.
    fn vars(&self, b: Bool) -> Vec<u32> {
        let (mut seen, mut found) = (Seen::default(), Seen::default());
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if found.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        self.calls.1 += 1;
        if lo == hi {
            return lo;
        }
        if self.nodes.len() + 1 == LARGE_DIAGRAM {
            self.reserve_for_a_large_diagram();
        }
        // One hash for the lookup and the insert of a new node.
        let slot = match self.unique.entry((v, lo, hi)) {
            std::collections::hash_map::Entry::Occupied(found) => return *found.get(),
            std::collections::hash_map::Entry::Vacant(slot) => slot,
        };
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        slot.insert(b);
        self.nodes.push((v, lo, hi));
        self.width.push(
            v.max(self.width[lo.0 as usize])
                .max(self.width[hi.0 as usize]),
        );
        b
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        if let Some(&r) = self.memo.get(&(f, g, h)) {
            return r;
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            if self.memo.len() >= MAX_MEMO {
                self.memo.clear();
            }
            self.memo.insert((f, g, h), r);
        }
        r
    }

    /// Whether `b` tests no variable `a` can test. A block's reach condition
    /// only knows variables born before it, and the EXEC values its
    /// instructions read are born in it, so most guards are disjoint from the
    /// reach condition: `a` neither decides them nor implies them.
    fn disjoint(&self, a: Bool, b: Bool) -> bool {
        if a == Bool::TRUE || a == Bool::FALSE || b == Bool::TRUE || b == Bool::FALSE {
            return false;
        }
        self.nodes[b.0 as usize].0 > self.width[a.0 as usize]
    }

    fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.calls.0 += 1;
        if a == Bool::TRUE || b == Bool::FALSE {
            return b;
        }
        if a == Bool::FALSE {
            return Bool::FALSE;
        }
        if b == Bool::TRUE || a == b {
            return a;
        }
        if let Some(&r) = self.ands.get(&(a, b)) {
            return r;
        }
        if self.nodes[b.0 as usize].0 > self.width[a.0 as usize] {
            return self.and_above(a, b, &mut Map::default());
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(a).min(top(b));
        let ((a0, a1), (b0, b1)) = (self.split(a, v), self.split(b, v));
        let lo = self.and(a0, b0);
        let hi = self.and(a1, b1);
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            if self.ands.len() >= MAX_MEMO {
                self.ands.clear();
            }
            self.ands.insert((a, b), r);
        }
        r
    }

    fn or(&mut self, a: Bool, b: Bool) -> Bool {
        if a == Bool::TRUE || b == Bool::TRUE {
            return Bool::TRUE;
        }
        if a == Bool::FALSE || a == b {
            return b;
        }
        if b == Bool::FALSE {
            return a;
        }
        if let Some(&r) = self.ors.get(&(a, b)) {
            return r;
        }
        if self.nodes[b.0 as usize].0 > self.width[a.0 as usize] {
            return self.or_above(a, b, &mut Map::default());
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(a).min(top(b));
        let ((a0, a1), (b0, b1)) = (self.split(a, v), self.split(b, v));
        let lo = self.or(a0, b0);
        let hi = self.or(a1, b1);
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            if self.ors.len() >= MAX_MEMO {
                self.ors.clear();
            }
            self.ors.insert((a, b), r);
        }
        r
    }

    /// `a ∧ b` when every variable of `b` is above every variable of `a`:
    /// `b` replaces `a`'s true leaves, a walk of `a` with a one-node table
    /// instead of the two-operand apply. Reach conditions are built this way
    /// (a lane condition conjoined with a branch born after it).
    fn and_above(&mut self, a: Bool, b: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        match a {
            Bool::TRUE => b,
            Bool::FALSE => Bool::FALSE,
            _ => {
                if let Some(&r) = memo.get(&a) {
                    return r;
                }
                let (v, lo, hi) = self.nodes[a.0 as usize];
                let l = self.and_above(lo, b, memo);
                let h = self.and_above(hi, b, memo);
                let r = self.mk(v, l, h);
                memo.insert(a, r);
                r
            }
        }
    }

    /// `a ∨ b` when every variable of `b` is above every variable of `a`:
    /// `b` replaces `a`'s false leaves.
    fn or_above(&mut self, a: Bool, b: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        match a {
            Bool::TRUE => Bool::TRUE,
            Bool::FALSE => b,
            _ => {
                if let Some(&r) = memo.get(&a) {
                    return r;
                }
                let (v, lo, hi) = self.nodes[a.0 as usize];
                let l = self.or_above(lo, b, memo);
                let h = self.or_above(hi, b, memo);
                let r = self.mk(v, l, h);
                memo.insert(a, r);
                r
            }
        }
    }

    fn not(&mut self, a: Bool) -> Bool {
        if a == Bool::TRUE {
            return Bool::FALSE;
        }
        if a == Bool::FALSE {
            return Bool::TRUE;
        }
        if let Some(&r) = self.nots.get(&a) {
            return r;
        }
        let (v, lo, hi) = self.nodes[a.0 as usize];
        let lo = self.not(lo);
        let hi = self.not(hi);
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            if self.nots.len() >= MAX_MEMO {
                self.nots.clear();
            }
            self.nots.insert(a, r);
        }
        r
    }

    fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        let mut budget = MAX_MEET;
        self.meet_in(all.to_vec(), &mut budget, &mut HashSet::new())
    }

    /// `refuted`: conditions no lane meets, so a split reaching them again
    /// stops at once (diagrams sharing most atoms reach the same ones often).
    fn meet_in(
        &self,
        mut all: Vec<(Bool, bool)>,
        budget: &mut usize,
        refuted: &mut HashSet<Vec<(Bool, bool)>>,
    ) -> bool {
        let fails = |&(b, holds): &(Bool, bool)| b == if holds { Bool::FALSE } else { Bool::TRUE };
        if all.iter().any(fails) {
            return false;
        }
        all.retain(|&(b, _)| b != Bool::FALSE && b != Bool::TRUE);
        all.sort_unstable();
        all.dedup();
        if refuted.contains(&all) {
            return false;
        }
        if all.is_empty() || *budget == 0 {
            return true;
        }
        *budget -= 1;
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = all.iter().map(|&(b, _)| top(b)).min().expect("not empty");
        let met = [false, true].into_iter().any(|value| {
            let next = all
                .iter()
                .map(|&(b, holds)| {
                    let (lo, hi) = self.split(b, v);
                    (if value { hi } else { lo }, holds)
                })
                .collect();
            self.meet_in(next, budget, refuted)
        });
        if !met {
            refuted.insert(all);
        }
        met
    }

    /// The value `atom` has in every lane meeting `facts` (as [`Bools::meet`]
    /// takes them), if they decide it.
    pub fn decides(&self, facts: &[(Bool, bool)], atom: Atom) -> Option<bool> {
        let x = *self
            .unique
            .get(&(*self.ids.get(&atom)?, Bool::FALSE, Bool::TRUE))?;
        let can = |value| self.meet(&[facts, &[(x, value)]].concat());
        match (can(false), can(true)) {
            (false, true) => Some(true),
            (true, false) => Some(false),
            _ => None,
        }
    }

    fn implies(&mut self, a: Bool, b: Bool) -> bool {
        let nb = self.not(b);
        self.and(a, nb) == Bool::FALSE
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    /// `b` with every variable in `values` (sorted by variable) replaced by
    /// its value. Nothing below a node testing a later variable than the
    /// last of them changes.
    fn restrict(&mut self, b: Bool, values: &[(u32, bool)], memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL || values.last().is_none_or(|&(last, _)| v > last) {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let decided = values.binary_search_by_key(&v, |&(v, _)| v).ok();
        let r = match decided {
            Some(i) => self.restrict(if values[i].1 { hi } else { lo }, values, memo),
            None => {
                let l = self.restrict(lo, values, memo);
                let h = self.restrict(hi, values, memo);
                self.mk(v, l, h)
            }
        };
        // While only decided nodes were walked the walk is one path, which
        // meets no node twice: the table (and its allocation) can wait.
        if decided.is_none() || !memo.is_empty() {
            memo.insert(b, r);
        }
        r
    }

    /// `b` with each atom that `known` decides replaced by its value. The
    /// atoms are replaced together, in one walk of `b`: cofactors for
    /// different variables commute, and a walk per atom made this cost the
    /// size of `b` times the number of atoms.
    fn given(&mut self, b: Bool, known: Bool) -> Bool {
        let mut values = Vec::new();
        for v in self.vars(b) {
            let x = self.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = self.not(x);
            if self.implies(known, x) {
                values.push((v, true));
            } else if self.implies(known, nx) {
                values.push((v, false));
            }
        }
        if values.is_empty() {
            return b;
        }
        values.sort_unstable();
        self.restrict(b, &values, &mut Map::default())
    }
}

impl Bools {
    /// `f`'s finest split into factors with ascending, disjoint supports:
    /// `f` is their conjunction, every factor's variables come before the
    /// next one's, and no factor splits further. The split is a property of
    /// the function alone, so equal functions give equal factor lists.
    ///
    /// `f` splits at a level when every path that crosses it, other than
    /// those already false, enters the one node at that level: the part
    /// above is then a factor with that node taken as true, and the node is
    /// the rest. Nothing for a constant.
    fn factors(&mut self, f: Bool, out: &mut Vec<Bool>) {
        out.clear();
        let (v, lo, hi) = self.nodes[f.0 as usize];
        if v == TERMINAL {
            return;
        }
        if lo.0 <= 1 && hi.0 <= 1 {
            // One test: most branch conditions and lane bits.
            out.push(f);
            return;
        }
        let (mut dag, mut stack, mut seen) = (Vec::new(), vec![f], Seen::default());
        while let Some(g) = stack.pop() {
            let (v, lo, hi) = self.nodes[g.0 as usize];
            if v != TERMINAL && seen.insert(g) {
                dag.push(g);
                stack.extend([lo, hi]);
            }
        }
        let mut levels: Vec<u32> = dag.iter().map(|&g| self.top(g)).collect();
        levels.sort_unstable();
        levels.dedup();
        let m = levels.len();
        let level = |v: u32| levels.binary_search(&v).expect("a level of the diagram");
        // Per level: its nodes, one of them, and (by a difference array) the
        // edges passing over it to a later level or to true.
        let (mut count, mut one, mut over) = (vec![0u32; m], vec![Bool::FALSE; m], vec![0i32; m + 1]);
        for &g in &dag {
            let (v, lo, hi) = self.nodes[g.0 as usize];
            let j = level(v);
            count[j] += 1;
            one[j] = g;
            for t in [lo, hi] {
                if t == Bool::FALSE {
                    continue;
                }
                let k = if t == Bool::TRUE { m } else { level(self.top(t)) };
                if j + 1 < k {
                    over[j + 1] += 1;
                    over[k] -= 1;
                }
            }
        }
        let mut start = f;
        let mut passing = 0;
        let mut memo = Map::default();
        for j in 0..m {
            passing += over[j];
            if j > 0 && passing == 0 && count[j] == 1 {
                memo.clear();
                let factor = self.cut(start, one[j], &mut memo);
                out.push(factor);
                start = one[j];
            }
        }
        out.push(start);
    }

    /// Whether some lane meets every factor of `fs` (ascending, disjoint
    /// supports; `f` the node reached in `fs[i]`) and `g`: the conjunction
    /// walked as one diagram (a factor's true leaf is the next factor's
    /// root) without building it. Exact, unlike the budgeted [`Bools::meet`].
    fn meets(
        &self,
        fs: &[Bool],
        i: usize,
        f: Bool,
        g: Bool,
        memo: &mut Map<(usize, Bool, Bool), bool>,
    ) -> bool {
        if f == Bool::FALSE || g == Bool::FALSE {
            return false;
        }
        if f == Bool::TRUE {
            return match fs.get(i + 1) {
                Some(&next) => self.meets(fs, i + 1, next, g, memo),
                None => true,
            };
        }
        if g == Bool::TRUE {
            // Each factor left is satisfiable and independent of the rest.
            return true;
        }
        if let Some(&r) = memo.get(&(i, f, g)) {
            return r;
        }
        let v = self.top(f).min(self.top(g));
        let ((f0, f1), (g0, g1)) = (self.split(f, v), self.split(g, v));
        let r = self.meets(fs, i, f0, g0, memo) || self.meets(fs, i, f1, g1, memo);
        memo.insert((i, f, g), r);
        r
    }

    /// `g` with node `at` (below every node of `g` above it) taken as true.
    fn cut(&mut self, g: Bool, at: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        if g == at {
            return Bool::TRUE;
        }
        let (v, lo, hi) = self.nodes[g.0 as usize];
        if v == TERMINAL {
            return g;
        }
        if let Some(&r) = memo.get(&g) {
            return r;
        }
        let l = self.cut(lo, at, memo);
        let h = self.cut(hi, at, memo);
        let r = self.mk(v, l, h);
        memo.insert(g, r);
        r
    }
}

/// A reach condition as a conjunction chain (Cycle 60): factors with
/// ascending, disjoint supports, each its finest split ([`Bools::factors`]),
/// interned as a trie by prefix. Equal functions are equal chains.
///
/// A reach condition is mostly a long conjunction of branch conditions, and
/// each new one is born after (so tests below) all of them. As one diagram,
/// conjoining it rebuilds every node above it, so a block cost the size of its
/// whole condition and a join walked both sides; here it is one link, a join
/// of two arms of a branch is their common prefix, and only the factors a
/// question touches are built into a diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Chain(u32);

impl Chain {
    /// The constants share [`Bool`]'s numbers: an eager chain is its node.
    const FALSE: Chain = Chain(Bool::FALSE.0);
    const TRUE: Chain = Chain(Bool::TRUE.0);
}

#[derive(Debug, Clone, Copy)]
struct Link {
    parent: Chain,
    factor: Bool,
    depth: u32,
    /// The latest block any atom of the chain is born in.
    born: usize,
}

/// The chains of one [`Bools`]. `eager` keeps every chain one diagram and
/// runs exactly the diagram operations the pass ran before chains: the
/// reference the equivalence tests and the benchmark compare against.
struct Chains {
    links: Vec<Link>,
    ids: Map<(Chain, Bool), Chain>,
    built: Map<Chain, Bool>,
    eager: bool,
    memo: Map<Bool, Bool>,
    met: Map<(usize, Bool, Bool), bool>,
    parts: Vec<Bool>,
}

impl Chains {
    fn new(eager: bool) -> Self {
        let root = |factor| Link {
            parent: Chain::TRUE,
            factor,
            depth: 0,
            born: 0,
        };
        Chains {
            links: vec![root(Bool::FALSE), root(Bool::TRUE)],
            ids: Map::default(),
            built: Map::default(),
            eager,
            memo: Map::default(),
            met: Map::default(),
            parts: Vec::new(),
        }
    }

    /// Empties the chains for a new pass, keeping their tables' capacity.
    fn clear(&mut self) {
        self.links.truncate(2);
        self.ids.clear();
        self.built.clear();
    }

    fn link(&mut self, b: &Bools, parent: Chain, factor: Bool) -> Chain {
        if let Some(&c) = self.ids.get(&(parent, factor)) {
            return c;
        }
        let up = self.links[parent.0 as usize];
        let c = Chain(self.links.len() as u32);
        self.links.push(Link {
            parent,
            factor,
            depth: up.depth + 1,
            born: up.born.max(b.latest_born(factor)),
        });
        self.ids.insert((parent, factor), c);
        c
    }

    /// `c ∧ f`, every variable of `f` after every variable of `c`.
    fn push(&mut self, b: &mut Bools, mut c: Chain, f: Bool) -> Chain {
        if c == Chain::FALSE || f == Bool::FALSE {
            return Chain::FALSE;
        }
        if f == Bool::TRUE {
            return c;
        }
        if self.eager {
            debug_assert_eq!(c, Chain::TRUE);
            return Chain(f.0);
        }
        let mut parts = std::mem::take(&mut self.parts);
        b.factors(f, &mut parts);
        for &part in &parts {
            c = self.link(b, c, part);
        }
        self.parts = parts;
        c
    }

    /// The chain of one diagram.
    fn of(&mut self, b: &mut Bools, f: Bool) -> Chain {
        self.push(b, Chain::TRUE, f)
    }

    /// The conjunction of `factors`, given last first: each is above the
    /// ones before it, so it is a walk of each with the rest as its true leaf.
    fn fold(&mut self, b: &mut Bools, factors: &[Bool]) -> Bool {
        let mut acc = Bool::TRUE;
        for &f in factors {
            acc = match b.nodes[f.0 as usize] {
                _ if acc == Bool::TRUE => f,
                // One test (most factors): its true leaf becomes the rest.
                (v, lo, hi) if lo.0 <= 1 && hi.0 <= 1 => {
                    let leaf = |x: Bool| if x == Bool::TRUE { acc } else { x };
                    b.mk(v, leaf(lo), leaf(hi))
                }
                _ => {
                    self.memo.clear();
                    b.and_above(f, acc, &mut self.memo)
                }
            };
        }
        acc
    }

    /// `c` as one diagram.
    fn bdd(&mut self, b: &mut Bools, c: Chain) -> Bool {
        match c {
            Chain::TRUE => return Bool::TRUE,
            Chain::FALSE => return Bool::FALSE,
            _ => {}
        }
        if self.eager {
            return Bool(c.0);
        }
        if let Some(&f) = self.built.get(&c) {
            return f;
        }
        let mut factors = Vec::with_capacity(self.links[c.0 as usize].depth as usize);
        let mut at = c;
        while at != Chain::TRUE {
            let link = self.links[at.0 as usize];
            factors.push(link.factor);
            at = link.parent;
        }
        let f = self.fold(b, &factors);
        self.built.insert(c, f);
        f
    }

    /// The last factor of `c`, and `c` without it.
    fn last(&self, c: Chain) -> (Bool, Chain) {
        let link = self.links[c.0 as usize];
        (link.factor, link.parent)
    }

    fn and(&mut self, b: &mut Bools, c: Chain, w: Bool) -> Chain {
        if self.eager {
            let f = self.bdd(b, c);
            let r = b.and(f, w);
            return self.of(b, r);
        }
        if c == Chain::FALSE || w == Bool::FALSE {
            return Chain::FALSE;
        }
        if w == Bool::TRUE {
            return c;
        }
        // A branch condition often tests an EXEC atom the chain already
        // holds as a literal (`¬(exec ∧ lane)`): `c ∧ w` is `c ∧ w` with
        // those atoms replaced by their values, and the rest no longer
        // reaches back into the chain.
        let mut vars = b.vars(w);
        vars.sort_unstable_by(|x, y| y.cmp(x));
        let (mut values, mut at, mut next) = (Vec::new(), c, 0);
        while at != Chain::TRUE && next < vars.len() {
            let (f, up) = self.last(at);
            let (top, width) = (b.top(f), b.width[f.0 as usize]);
            while next < vars.len() && vars[next] > width {
                next += 1;
            }
            while next < vars.len() && vars[next] >= top {
                let (v, lo, hi) = b.nodes[f.0 as usize];
                if v == vars[next] && lo.0 <= 1 && hi.0 <= 1 {
                    values.push((v, hi == Bool::TRUE));
                }
                next += 1;
            }
            at = up;
        }
        let w = if values.is_empty() {
            w
        } else {
            values.reverse();
            b.restrict(w, &values, &mut Map::default())
        };
        if w == Bool::FALSE {
            return Chain::FALSE;
        }
        let mut parts = std::mem::take(&mut self.parts);
        b.factors(w, &mut parts);
        let mut c = c;
        for &part in &parts {
            c = self.merge(b, c, part);
            if c == Chain::FALSE {
                break;
            }
        }
        self.parts = parts;
        c
    }

    /// `c ∧ f` for one indecomposable `f`: only the factors overlapping `f`'s
    /// span are joined with it; those after it are linked back unchanged.
    fn merge(&mut self, b: &mut Bools, c: Chain, f: Bool) -> Chain {
        let (lo, hi) = (b.top(f), b.width[f.0 as usize]);
        let (mut at, mut after, mut middle) = (c, Vec::new(), Vec::new());
        while at != Chain::TRUE {
            let (g, up) = self.last(at);
            if b.width[g.0 as usize] < lo {
                break;
            }
            if middle.is_empty() && b.top(g) > hi {
                after.push(g);
            } else {
                middle.push(g);
            }
            at = up;
        }
        if !middle.is_empty() {
            // Most such factors are a branch's EXEC test the chain already
            // implies, or tests atoms it decides: answered by walking the
            // factors, which builds no node, before any is built.
            middle.reverse();
            let nf = b.not(f);
            if !self.meets(b, &middle, nf) {
                return c;
            }
            let (first, end) = (b.top(middle[0]), b.width[middle[middle.len() - 1].0 as usize]);
            let mut values = Vec::new();
            for v in b.vars(f) {
                if v < first || v > end {
                    continue;
                }
                let x = b.mk(v, Bool::FALSE, Bool::TRUE);
                let nx = b.not(x);
                if !self.meets(b, &middle, nx) {
                    values.push((v, true));
                } else if !self.meets(b, &middle, x) {
                    values.push((v, false));
                }
            }
            if !values.is_empty() {
                values.sort_unstable();
                let g = b.restrict(f, &values, &mut Map::default());
                // `g` tests fewer atoms than `f`: this ends.
                return self.and(b, c, g);
            }
            // Back to last first, as `fold` takes them.
            middle.reverse();
        }
        let r = if middle.is_empty() {
            f
        } else {
            let s = self.fold(b, &middle);
            b.and(s, f)
        };
        let mut out = self.push(b, at, r);
        for &g in after.iter().rev() {
            if out == Chain::FALSE {
                break;
            }
            out = self.link(b, out, g);
        }
        out
    }

    fn or(&mut self, b: &mut Bools, x: Chain, y: Chain) -> Chain {
        if self.eager {
            let (f, g) = (self.bdd(b, x), self.bdd(b, y));
            let r = b.or(f, g);
            return self.of(b, r);
        }
        if x == y || y == Chain::FALSE {
            return x;
        }
        if x == Chain::FALSE {
            return y;
        }
        if x == Chain::TRUE || y == Chain::TRUE {
            return Chain::TRUE;
        }
        // The common prefix stays; only the two rests are joined.
        let (mut x, mut y) = (x, y);
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        let depth = |c: Chain, l: &Self| l.links[c.0 as usize].depth;
        while depth(x, self) > depth(y, self) {
            let (f, up) = self.last(x);
            xs.push(f);
            x = up;
        }
        while depth(y, self) > depth(x, self) {
            let (f, up) = self.last(y);
            ys.push(f);
            y = up;
        }
        while x != y {
            let (f, up) = self.last(x);
            xs.push(f);
            x = up;
            let (g, up) = self.last(y);
            ys.push(g);
            y = up;
        }
        let (f, g) = (self.fold(b, &xs), self.fold(b, &ys));
        let r = b.or(f, g);
        self.push(b, x, r)
    }

    /// `c` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified ([`Bools::forget`]), factor by factor: the
    /// supports are disjoint, so quantifying commutes with the conjunction.
    fn forget(&mut self, b: &mut Bools, c: Chain, from: usize) -> Chain {
        if self.eager {
            let f = self.bdd(b, c);
            let r = b.forget(f, from, &mut Map::default());
            return self.of(b, r);
        }
        if c == Chain::TRUE || c == Chain::FALSE {
            return c;
        }
        let (mut prefix, mut rest) = (c, Vec::new());
        while prefix != Chain::TRUE && self.links[prefix.0 as usize].born >= from {
            let (f, up) = self.last(prefix);
            rest.push(f);
            prefix = up;
        }
        let mut memo = Map::default();
        for &f in rest.iter().rev() {
            let g = b.forget(f, from, &mut memo);
            prefix = self.push(b, prefix, g);
        }
        prefix
    }

    /// Whether every lane meeting `c` meets `m`. Only the factors whose
    /// supports overlap `m`'s span take part: the rest are satisfiable apart
    /// from `m` and change nothing.
    fn implies(&mut self, b: &mut Bools, c: Chain, m: Bool) -> bool {
        if self.eager {
            let f = self.bdd(b, c);
            return b.implies(f, m);
        }
        if c == Chain::FALSE || m == Bool::TRUE {
            return true;
        }
        if m == Bool::FALSE || c == Chain::TRUE {
            return false;
        }
        let (lo, hi) = (b.top(m), b.width[m.0 as usize]);
        let (mut at, mut middle) = (c, Vec::new());
        while at != Chain::TRUE {
            let (f, up) = self.last(at);
            if b.width[f.0 as usize] < lo {
                break;
            }
            if b.top(f) <= hi {
                middle.push(f);
            }
            at = up;
        }
        if middle.is_empty() {
            return false;
        }
        middle.reverse();
        let nm = b.not(m);
        !self.meets(b, &middle, nm)
    }

    /// Whether some lane meets every factor of `fs` (ascending) and `g`.
    fn meets(&mut self, b: &Bools, fs: &[Bool], g: Bool) -> bool {
        self.met.clear();
        b.meets(fs, 0, fs[0], g, &mut self.met)
    }

    /// [`Bools::disjoint`] of `c` as one diagram: its last factor's width is
    /// the chain's.
    fn disjoint(&mut self, b: &mut Bools, c: Chain, e: Bool) -> bool {
        if self.eager {
            let f = self.bdd(b, c);
            return b.disjoint(f, e);
        }
        if c == Chain::TRUE || c == Chain::FALSE || e == Bool::TRUE || e == Bool::FALSE {
            return false;
        }
        let (last, _) = self.last(c);
        b.top(e) > b.width[last.0 as usize]
    }

    /// [`Bools::given`] with `c` as what is known.
    fn given(&mut self, b: &mut Bools, e: Bool, c: Chain) -> Bool {
        if self.eager {
            let f = self.bdd(b, c);
            return b.given(e, f);
        }
        let mut values = Vec::new();
        for v in b.vars(e) {
            let x = b.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = b.not(x);
            if self.implies(b, c, x) {
                values.push((v, true));
            } else if self.implies(b, c, nx) {
                values.push((v, false));
            }
        }
        if values.is_empty() {
            return e;
        }
        values.sort_unstable();
        b.restrict(e, &values, &mut Map::default())
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: Map<Value, Bool>,
    /// Lane masks not derived from EXEC or VALU results (constants, opaque
    /// values, uniform selects) resolved at uses such as `v_cndmask_b32`.
    pub other: Map<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: Map<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data.
    pub active: Set<Value>,
    /// `v_readlane_b32` results of a constant lane: the SGPR value that
    /// `v_writelane_b32` spilled to that lane, the same along every path.
    pub restored: Map<Value, Value>,
    /// A pixel's discards, by block and instruction: the lanes (EXEC there)
    /// the instruction takes out of the live mask, which here stay in it.
    pub discards: Map<(usize, usize), Bool>,
}

impl Structured {
    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// Whether two structurisations of one program are the same result: the
/// same atoms in the same variable order, and every exit, guard, reach
/// condition, mask and discard the same function. Reduced ordered diagrams
/// over one order are equal functions exactly when they are isomorphic, so
/// their node numbers may differ. Names the first difference.
#[doc(hidden)]
pub fn same_structure(a: &Structured, b: &Structured) -> Result<(), String> {
    fn iso(a: &Bools, b: &Bools, x: Bool, y: Bool, memo: &mut Map<Bool, Bool>) -> bool {
        if let Some(&m) = memo.get(&x) {
            return m == y;
        }
        let same = match (a.nodes[x.0 as usize], b.nodes[y.0 as usize]) {
            ((TERMINAL, ..), _) | (_, (TERMINAL, ..)) => x == y,
            ((va, la, ha), (vb, lb, hb)) => {
                va == vb && iso(a, b, la, lb, memo) && iso(a, b, ha, hb, memo)
            }
        };
        if same {
            memo.insert(x, y);
        }
        same
    }
    if a.bools.atoms != b.bools.atoms {
        return Err(format!(
            "atoms differ: {} against {}",
            a.bools.atoms.len(),
            b.bools.atoms.len()
        ));
    }
    let memo = &mut Map::default();
    let mut same = |x: Bool, y: Bool| iso(&a.bools, &b.bools, x, y, memo);
    let mut same_opt = |x: Option<Bool>, y: Option<Bool>| match (x, y) {
        (Some(x), Some(y)) => same(x, y),
        (None, None) => true,
        _ => false,
    };
    if a.exits.len() != b.exits.len() || a.reach.len() != b.reach.len() {
        return Err("block counts differ".into());
    }
    for (n, (x, y)) in a.exits.iter().zip(&b.exits).enumerate() {
        let equal = match (*x, *y) {
            (
                LaneExit::Branch { when, taken, not_taken },
                LaneExit::Branch {
                    when: w,
                    taken: t,
                    not_taken: f,
                },
            ) => (taken, not_taken) == (t, f) && same_opt(Some(when), Some(w)),
            (x, y) => x == y,
        };
        if !equal {
            return Err(format!("block {n}: exits differ"));
        }
    }
    for (n, (x, y)) in a.reach.iter().zip(&b.reach).enumerate() {
        if !same_opt(Some(*x), Some(*y)) {
            return Err(format!("block {n}: reach conditions differ"));
        }
    }
    for (n, (x, y)) in a.guards.iter().zip(&b.guards).enumerate() {
        if x.len() != y.len() || x.iter().zip(y).any(|(&g, &h)| !same_opt(g, h)) {
            return Err(format!("block {n}: guards differ"));
        }
    }
    for (name, x, y) in [("masks", &a.masks, &b.masks), ("other", &a.other, &b.other)] {
        if x.len() != y.len() || x.iter().any(|(k, &m)| !same_opt(Some(m), y.get(k).copied())) {
            return Err(format!("{name} differ"));
        }
    }
    let paired = &a.paired_masks;
    if paired.len() != b.paired_masks.len()
        || paired
            .iter()
            .any(|(k, &m)| !same_opt(Some(m), b.paired_masks.get(k).copied()))
    {
        return Err("paired masks differ".into());
    }
    if a.discards.len() != b.discards.len()
        || a
            .discards
            .iter()
            .any(|(k, &m)| !same_opt(Some(m), b.discards.get(k).copied()))
    {
        return Err("discards differ".into());
    }
    if a.highs != b.highs || a.active != b.active || a.restored != b.restored {
        return Err("mask values differ".into());
    }
    Ok(())
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, false)
}

/// [`structure`] with every reach condition kept as one diagram, as before
/// Cycle 60's conjunction chains: the same result, built the slow way. The
/// equivalence tests and the structurisation benchmark compare against it.
#[doc(hidden)]
pub fn structure_eager(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, true)
}

/// The per-lane form with a pixel's discarded lanes taken out of the live
/// mask, as the console does: wrong for derivatives after a discard, but
/// what a program needs whose discarded lanes would read values no
/// surviving lane does (see [`Structured::discards`]).
pub fn killing(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, false, false)
}

fn structure_as(program: &Program, helpers: bool, eager: bool) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program, eager)?;
    if !helpers {
        l.kills.clear();
    }
    loop {
        let execs = l.masks_in_order();
        let cond = l.paths()?;
        let wrong = l.wrong_joins(&cond);
        if wrong.is_empty() {
            return l.finish(&execs, &cond);
        }
        l.unresolved.extend(wrong);
        l.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    b: Bools,
    /// Reach conditions over `b`.
    chains: Chains,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Chain>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: Set<Value>,
    /// See [`Structured::restored`].
    restored: Map<Value, Value>,
    /// A pixel's discards (see [`Structured::discards`]) by block and
    /// instruction.
    kills: HashSet<(usize, usize)>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program, eager: bool) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        // `ir::build` splits irreducible loops, and everything here assumes
        // a reducible graph.
        debug_assert!(
            crate::ir::irreducible_edge(blocks, &order, &index).is_none(),
            "irreducible control flow"
        );
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        let mut l = Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::new(),
            b: Bools::new(),
            chains: Chains::new(eager),
            masks: Map::default(),
            other: Map::default(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            first: vec![Chain::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: Set::default(),
            restored: Map::default(),
            kills: HashSet::new(),
        };
        for block in blocks {
            if let Exit::Branch { taken, not_taken } = block.exit
                && let Some(last) = block.insts.last()
                && let Some(live) = l.discards(last)
                && (l.kill_exit(taken, live) || l.kill_exit(not_taken, live))
                && let Some(def) = last.read(Reg::Scc).and_then(|v| l.defs.get(&v))
            {
                l.kills.insert(*def);
            }
        }
        for inst in blocks.iter().flat_map(|b| &b.insts) {
            if let Fields::Valu(v) = &inst.fields
                && inst.name() == "v_readlane_b32"
                && let [Operand::Vector { reg, .. }, lane] = v.src[..]
                && let Some(lane) = lane_of(lane)
                && let Some(spill) = inst.read(Reg::V(reg))
                && let Ok(Some(s)) = l.spilled(spill, lane, &mut Vec::new())
                && let Some(&(_, r)) = inst.writes.first()
            {
                l.restored.insert(r, s);
            }
        }
        Ok(l)
    }

    /// What lane `lane` of VGPR value `v` holds when `v_writelane_b32` put
    /// an SGPR there: `Ok(None)` for a phi in `seen` (being resolved).
    fn spilled(&self, v: Value, lane: u32, seen: &mut Vec<Value>) -> Result<Option<Value>, ()> {
        if let Some(&(b, i)) = self.phis.get(&v) {
            if seen.contains(&v) {
                return Ok(None);
            }
            seen.push(v);
            let mut found = None;
            for &a in &self.p.blocks[b].phis[i].args {
                if let Some(s) = self.spilled(a, lane, seen)? {
                    if found.is_some_and(|f| f != s) {
                        return Err(());
                    }
                    found = Some(s);
                }
            }
            return Ok(found);
        }
        let &(b, i) = self.defs.get(&v).ok_or(())?;
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Valu(w) = &inst.fields else {
            return Err(());
        };
        let (Some(Operand::Vector { reg, .. }), [value, at]) = (w.dst, &w.src[..]) else {
            return Err(());
        };
        if inst.name() != "v_writelane_b32" {
            return Err(());
        }
        if lane_of(*at).ok_or(())? != lane {
            return self.spilled(inst.read(Reg::V(reg)).ok_or(())?, lane, seen);
        }
        match *value {
            Operand::Scalar { code, .. } if code != NULL => {
                inst.read(Reg::S(code)).map(Some).ok_or(())
            }
            _ => Err(()),
        }
    }

    fn reset(&mut self) {
        self.b.clear();
        self.chains.clear();
        self.masks.clear();
        self.other.clear();
        self.scc_lane.clear();
        self.joins.clear();
        self.first.fill(Chain::FALSE);
        self.when.fill(None);
        self.active.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            self.masks.insert((lo, hi), Bool::TRUE);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Chain::TRUE } else { Chain::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.chains.or(&mut self.b, c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if self.kills.contains(&(b, i))
                    && let Fields::Sop {
                        dst: Some(Operand::Scalar { code, .. }),
                        ..
                    } = inst.fields
                    && let (Some(old), Some(new)) = (
                        self.key(|r| inst.read(r), code),
                        self.key(|r| inst.write(r), code),
                    )
                {
                    let m = self.mask(old).0;
                    self.masks.insert(new, m);
                    if let Some(scc) = inst.write(Reg::Scc) {
                        self.scc_lane.insert(scc, m);
                    }
                }
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            if let Exit::Branch { taken, not_taken } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                let mut w = self.branch(last);
                // A discard's "no lane is left" exit: no lane takes it (the
                // live mask keeps every lane, see `kills`).
                if let Some(live) = self.discards(last)
                    && last
                        .read(Reg::Scc)
                        .and_then(|v| self.defs.get(&v))
                        .is_some_and(|d| self.kills.contains(d))
                {
                    if self.kill_exit(taken, live) {
                        w = Bool::FALSE;
                    } else if self.kill_exit(not_taken, live) {
                        w = Bool::TRUE;
                    }
                }
                self.when[b] = Some(w);
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Chain, q: usize, taken: bool) -> Chain {
        match self.when[q] {
            Some(w) if taken => self.chains.and(&mut self.b, c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.chains.and(&mut self.b, c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, given what lanes know.
    fn wrong_joins(&mut self, cond: &[Chain]) -> Vec<Value> {
        let mut wrong = Vec::new();
        let mut j = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() {
            let (block, id, value) = (self.joins[j].block, self.joins[j].id, self.joins[j].value);
            for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                let (q, taken) = self.incoming[block][n];
                let e = self.edge(cond[q], q, taken);
                let mut m = self.mask(a).0;
                if !value {
                    m = self.b.not(m);
                }
                if !self.chains.implies(&mut self.b, e, m) {
                    wrong.push(id);
                    break;
                }
            }
            j += 1;
        }
        wrong
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Chain],
    ) -> Result<Structured, ShaderError> {
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let chains = &mut self.chains;
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                // Reachability is fixed within the block. Vector instructions
                // with the same EXEC therefore need the same guard.
                let mut last_guard = None;
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) => {
                            if let Some((prev, guard)) = last_guard
                                && prev == e
                            {
                                return guard;
                            }
                            let guard = if cond[n] == Chain::FALSE {
                                None
                            } else if chains.disjoint(b, cond[n], e) {
                                // No atom of `e` was known before the block,
                                // so reaching it neither decides nor implies
                                // them: the guard is the EXEC value itself.
                                Some(e)
                            } else {
                                (!chains.implies(b, cond[n], e))
                                    .then(|| chains.given(b, e, cond[n]))
                            };
                            last_guard = Some((e, guard));
                            guard
                        }
                    })
                    .collect()
            })
            .collect();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => {
                    let when = self.when[n].unwrap_or(Bool::FALSE);
                    let when = if cond[n] != Chain::FALSE && chains.disjoint(b, cond[n], when) {
                        when
                    } else {
                        chains.given(b, when, cond[n])
                    };
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
            })
            .collect();
        // Only now is each reach condition built as one diagram.
        let reach = cond.iter().map(|&c| chains.bdd(b, c)).collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        Ok(Structured {
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            other: self.other.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 {
                self.masks
            } else {
                Map::default()
            },
            active: self.active,
            restored: self.restored,
            discards: self
                .kills
                .iter()
                .filter_map(|&(b, i)| execs[b][i].map(|e| ((b, i), e)))
                .collect(),
            bools: self.b,
            exits,
            guards,
            reach,
        })
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let restored = (
            self.restored.get(&k.0).copied(),
            self.restored.get(&k.1).copied(),
        );
        let (m, derived) = match (self.join(k), restored) {
            (Some(join), _) => join,
            // A mask spilled to VGPR lanes and read back: the same mask.
            (None, (Some(lo), Some(hi))) => self.mask((lo, hi)),
            (None, _) => {
                let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write the pass does not follow leaves there.
                let exec_write = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    })
                };
                let derived = exec_write(lo, k.0) || exec_write(hi, k.1);
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0);
                    self.b.atom(Atom::Opaque(k.0), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let block = match (lo, hi) {
            (Some((a, _)), Some((b, _))) if a != b => return None,
            (Some((b, _)), _) | (_, Some((b, _))) => b,
            _ => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = false;
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            for value in [true, false] {
                let (b, chains) = (&mut self.b, &mut self.chains);
                let holds = forward.iter().all(|&(e, m)| {
                    let m = if value { m } else { b.not(m) };
                    chains.implies(b, e, m)
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        let wave64 = self.p.wave64;
        let constant = |b: &mut Bools, v: u64| {
            let v = if wave64 { v } else { v & 0xFFFF_FFFF };
            match v {
                0 => Bool::FALSE,
                _ if v == u64::MAX >> (32 * u8::from(!wave64)) => Bool::TRUE,
                _ => b.atom(Atom::Constant(v), 0),
            }
        };
        Some(match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (constant(&mut self.b, v as u64), false)
            }
            Operand::Literal(x) => (constant(&mut self.b, u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                self.key(|r| inst.write(r), *code)
            }
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                let a = arg(0, self)?;
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let q = self.b.atom(Atom::Quad(lo), born);
                let r = self.b.or(a, q);
                (r, Some(r))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                let born = self.born(scc);
                let u = self.b.atom(Atom::Uniform(scc), born);
                (self.b.ite(u, a, c), None)
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => {
                let nc = b.not(c);
                b.and(a, nc)
            }
            "orn2" => {
                let nc = b.not(c);
                b.or(a, nc)
            }
            "andn1" => {
                let na = b.not(a);
                b.and(na, c)
            }
            "orn1" => {
                let na = b.not(a);
                b.or(na, c)
            }
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                let mut takes_mask = false;
                for s in src {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let phi = self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1);
                        takes_mask |= self.masks.contains_key(&k)
                            || phi && !self.joins_loaded(k) && self.mask(k).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest
                        .strip_suffix(width)
                        .is_some_and(|r| r == "eq_u" || r == "lg_u")
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select reads a mask nothing else may: a join of compare
                // results is resolved here, as for EXEC.
                if name == "v_cndmask_b32"
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Whether a join takes a value loaded from memory on some edge: data
    /// that the other paths leave a stale lane mask in place of (a register
    /// reused after a branch), so operations on it are no mask operations.
    fn joins_loaded(&self, k: Key) -> bool {
        [k.0, k.1].iter().any(|v| {
            self.phis.get(v).is_some_and(|&(b, i)| {
                self.p.blocks[b].phis[i].args.iter().any(|a| {
                    self.defs.get(a).is_some_and(|&(db, di)| {
                        matches!(self.p.blocks[db].insts[di].fields, Fields::Smem { .. })
                    })
                })
            })
        })
    }

    /// Whether `inst` branches on the SCC of `s_andn2 X, X, exec`: whether
    /// any lane is left in a pixel's live mask after a discard. `X`'s
    /// operand code if so.
    fn discards(&self, inst: &Inst) -> Option<u8> {
        if !inst.name().starts_with("s_cbranch_scc") {
            return None;
        }
        let &(db, di) = inst.read(Reg::Scc).and_then(|v| self.defs.get(&v))?;
        let def = &self.p.blocks[db].insts[di];
        let Fields::Sop {
            dst: Some(d @ Operand::Scalar { code, .. }),
            src,
            ..
        } = &def.fields
        else {
            return None;
        };
        (matches!(def.name(), "s_andn2_b32" | "s_andn2_b64")
            && src.first() == Some(d)
            && matches!(src.get(1), Some(Operand::Scalar { code: EXEC, .. })))
        .then_some(*code)
    }

    /// Whether a lane entering block `b` leaves the program doing nothing but
    /// scalar work and a `done` export to `null` (a discard's exit, `live`
    /// the operand code of the live mask the discard emptied).
    ///
    /// An end that first gives EXEC a saved mask other than `live` exports
    /// those lanes as valid: a pixel program with no color output ending
    /// normally, after a loop that leaves through the same test on its own
    /// exit mask (`s_andn2 X, X, exec`, then its SCC). Taken for a discard,
    /// that loop's lanes would never leave it (only the loop limit ends it,
    /// about 0.2 s a draw on the host).
    fn kill_exit(&self, mut b: usize, live: u8) -> bool {
        for _ in 0..8 {
            let block = &self.p.blocks[b];
            let mut null_done = false;
            for inst in &block.insts {
                match &inst.fields {
                    Fields::Exp {
                        target: 9,
                        done: true,
                        ..
                    } => null_done = true,
                    Fields::Sop {
                        dst: Some(Operand::Scalar { code: EXEC, .. }),
                        src,
                        ..
                    } if inst.name().starts_with("s_mov_b")
                        && matches!(src.first(), Some(&Operand::Scalar { code, .. }) if code != live) =>
                    {
                        return false;
                    }
                    Fields::Sop { .. } | Fields::Sopp { .. } => {}
                    _ => return false,
                }
            }
            match block.exit {
                Exit::End => return null_done,
                Exit::Jump(next) if !null_done => b = next,
                _ => return false,
            }
        }
        false
    }

    /// The per-lane condition under which a block's closing branch is taken.
    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                let any = self.b.and(vcc, exec);
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_lane.get(&scc) {
                    Some(&m) => m,
                    None => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    /// `masks_in_order` already swept every block over the forward edges,
    /// which is exactly the first round, so its result is the start.
    fn paths(&mut self) -> Result<Vec<Chain>, ShaderError> {
        let mut cond = self.first.clone();
        if let Some(&entry) = self.order.first() {
            cond[entry] = Chain::TRUE;
        }
        // The seed already holds the forward-edge sweep, so the next round
        // only has the back edges to add: the forward contributions are the
        // ones `masks_in_order` ORed into it. Recomputing them (a walk of
        // every reach condition per edge) is what most of this pass cost.
        let mut delta = vec![Chain::FALSE; cond.len()];
        let mut changed = false;
        for i in 1..self.order.len() {
            let s = self.order[i];
            let mut c = cond[s];
            for k in 0..self.incoming[s].len() {
                let (q, taken) = self.incoming[s][k];
                if i > self.index[q] {
                    continue;
                }
                let e = self.edge(cond[q], q, taken);
                let e = self.chains.forget(&mut self.b, e, i);
                if e != Chain::FALSE {
                    c = self.chains.or(&mut self.b, c, e);
                }
            }
            delta[s] = c;
            changed |= c != cond[s];
        }
        if changed {
            cond = delta;
        }
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        for _ in 0..MAX_ROUNDS {
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
            changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let mut c = Chain::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        e = self.chains.forget(&mut self.b, e, i);
                    }
                    c = self.chains.or(&mut self.b, c, e);
                }
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                }
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build(words: &[u32], wave64: bool) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(&code, wave64, 256).unwrap()
    }

    fn guarded(s: &Structured) -> usize {
        s.guards.iter().flatten().filter(|g| g.is_some()).count()
    }

    /// `exp null done vm`: a pixel program's end with no color output.
    const EXP_NULL_DONE: [u32; 2] = [0xF800_1890, 0x0000_0000];

    /// A loop that leaves through `s_andn2 X, X, exec` and its SCC to a
    /// program end with no output (a pixel program that only writes
    /// through atomics), which gives EXEC back the mask saved before the
    /// loop, is a loop, not a discard: taken as a discard, the back edge was
    /// always taken and every lane ran to the loop limit.
    #[test]
    fn a_loop_exit_to_a_null_export_is_no_discard() {
        let mut words = vec![
            0xBE89_037E, // s_mov_b32 s9, exec_lo
            0xBE88_037E, // s_mov_b32 s8, exec_lo
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBF82_0001, // s_branch -> body
            0xBEFE_0308, // header: s_mov_b32 exec_lo, s8
            0x4A02_0281, // body: v_add_nc_u32 v1, 1, v1
            0x7DA2_0283, // v_cmpx_lt_u32 exec, 3, v1 (the lanes done)
            0x8A08_7E08, // s_andn2_b32 s8, s8, exec_lo
            0xBF85_FFFB, // s_cbranch_scc1 -> header
            0xBEFE_0309, // s_mov_b32 exec_lo, s9
        ];
        words.extend(EXP_NULL_DONE);
        words.push(S_ENDPGM);
        let p = build(&words, false);
        let s = structure(&p).unwrap();
        assert!(s.discards.is_empty(), "{:?}", s.discards);
        // The back edge is taken by the lanes not done, not by every lane.
        let back = p
            .blocks
            .iter()
            .position(|b| b.insts.last().is_some_and(|i| i.name() == "s_cbranch_scc1"))
            .unwrap();
        let LaneExit::Branch { when, .. } = s.exits[back] else {
            panic!("{:?}", s.exits)
        };
        assert_ne!(when, Bool::TRUE);
    }

    /// The same test on a forward branch to a null export is a discard.
    #[test]
    fn a_forward_exit_to_a_null_export_is_a_discard() {
        let mut words = vec![
            0xBE88_037E, // s_mov_b32 s8, exec_lo
            0x7C22_0080, // v_cmpx_lt_f32 exec, 0, v0 (the lanes killed)
            0x8A08_7E08, // s_andn2_b32 s8, s8, exec_lo
            0xBF84_0005, // s_cbranch_scc0 -> kill
            0xBEFE_0308, // s_mov_b32 exec_lo, s8
            0x7E02_0280, // v_mov_b32 v1, 0
            0xF800_180F,
            0x0101_0101, // exp mrt0, v1, v1, v1, v1 done vm
            S_ENDPGM,
        ];
        words.extend(EXP_NULL_DONE); // kill:
        words.push(S_ENDPGM);
        let s = structure(&build(&words, false)).unwrap();
        assert_eq!(s.discards.len(), 1, "{:?}", s.discards);
    }

    #[test]
    fn divergent_if_becomes_a_lane_branch() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_3C6A, // s_and_saveexec_b32 s0, vcc_lo
                0xBF88_0001, // s_cbranch_execz -> 16
                0x7E02_0280, // v_mov_b32 v1, 0
                0x887E_007E, // 16: s_or_b32 exec_lo, exec_lo, s0
                0x7E04_0280, // v_mov_b32 v2, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = s.exits[0]
        else {
            panic!("{:?}", s.exits)
        };
        // Skipped exactly where the compare fails.
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
    }

    #[test]
    fn a_mask_spilled_to_a_vgpr_lane_comes_back_as_itself() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_036A, // s_mov_b32 s0, vcc_lo
                0xD761_0001,
                0x0001_0600, // v_writelane_b32 v1, s0, 3
                0xD760_0005,
                0x0001_0701, // v_readlane_b32 s5, v1, 3
                0xBE86_3C05, // s_and_saveexec_b32 s6, s5
                0xBF88_0001, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let insts = &p.blocks[0].insts;
        let saved = insts[1].write(Reg::S(0)).unwrap();
        let restored = insts[3].write(Reg::S(5)).unwrap();
        assert_eq!(s.restored.get(&restored), Some(&saved));
        // Skipped exactly where the compare fails, as without the spill.
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits)
        };
        let cmp = insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
    }

    #[test]
    fn data_loaded_where_a_mask_was_is_no_mask() {
        // s1 holds a mask on one path and a loaded value on the other; the
        // bit test after the join is data (wave32: `_b32` operations would
        // otherwise read as mask operations).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE81_036A, // s_mov_b32 s1, vcc_lo
                0xBF06_8004, // s_cmp_eq_u32 s4, 0
                0xBF85_0002, // s_cbranch_scc1 -> join
                0xF400_0041,
                0xFA00_0000, // s_load_dword s1, s[2:3], 0
                0x8702_FF01,
                0x0010_0000, // join: s_and_b32 s2, s1, 0x100000
                0xBF06_8002, // s_cmp_eq_u32 s2, 0
                0xBF85_0001, // s_cbranch_scc1 -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let join = p
            .blocks
            .iter()
            .position(|b| b.insts.iter().any(|i| i.name() == "s_and_b32"))
            .unwrap();
        let LaneExit::Branch { when, .. } = s.exits[join] else {
            panic!("{:?}", s.exits)
        };
        let scc = p.blocks[join].insts[1].write(Reg::Scc).unwrap();
        assert_eq!(s.bools.support(when), vec![Atom::Uniform(scc)]);
    }

    #[test]
    fn exec_narrowed_without_a_branch_leaves_a_guard() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(s.guards[0][0], None, "the compare runs in every lane");
        let g = s.guards[0][1].expect("guard");
        assert!(matches!(s.bools.support(g)[..], [Atom::Lane(_)]));
    }

    #[test]
    fn guards_follow_exec_and_block_reachability() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF88_0005, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                0x7DA4_0880, // v_cmpx_eq_u32 exec, 0, v4
                0x7E06_0280, // v_mov_b32 v3, 0
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x7E0A_0280, // v_mov_b32 v5, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let lane = |block: usize, i: usize| {
            Atom::Lane(p.blocks[block].insts[i].write(Reg::S(EXEC)).unwrap())
        };
        let a = s.guards[0][1].unwrap();
        let b = s.guards[1][2].unwrap();
        assert_eq!(s.bools.node(a), Some((lane(0, 0), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[0], [None, Some(a), Some(a), None]);
        // The fallthrough already implies the first compare. Only the second
        // compare needs testing, and the scalar move never needs a guard.
        assert_eq!(s.bools.node(b), Some((lane(1, 1), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[1], [None, None, Some(b), None, Some(b)]);
    }

    #[test]
    fn divergent_loop_exits_per_lane() {
        let p = build(
            &[
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x4A00_0081, // 4: v_add_nc_u32 v0, 1, v0
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
                0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
                0xBF89_FFFB, // s_cbranch_execnz -> 4
                0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
        let LaneExit::Branch {
            when,
            taken: 1,
            not_taken: 2,
        } = s.exits[1]
        else {
            panic!("{:?}", s.exits)
        };
        // Back while the lane's compare fails.
        assert!(matches!(
            s.bools.node(when),
            Some((Atom::Lane(_), Bool::TRUE, Bool::FALSE))
        ));
    }

    #[test]
    fn scalar_branches_stay_uniform() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 12
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!()
        };
        assert!(matches!(s.bools.support(when)[..], [Atom::Uniform(_)]));
        assert_eq!(guarded(&s), 0);
    }

    #[test]
    fn irreducible_loops_are_split() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12, into the loop's middle
                0x8002_8102, // 8: s_add_u32 s2, s2, 1
                0xBF84_FFFE, // 12: s_cbranch_scc0 -> 8
                S_ENDPGM,
            ],
            false,
        );
        // The loop keeps 12 as its header; the entry into 8 gets a copy of it.
        let copy = &p.blocks[4];
        assert_eq!((copy.offset, copy.exit), (8, ir::Exit::Jump(2)));
        assert_eq!(p.blocks[0].exit.successors(), [2, 4]);
        assert_eq!(p.blocks[1].preds, [2]);
        assert!(structure(&p).is_ok());
    }

    /// [`Bools::vars`] as it was: lists of the nodes and variables seen.
    fn vars_by_scan(b: &Bools, root: Bool) -> Vec<u32> {
        let (mut seen, mut vars, mut stack) = (Vec::new(), Vec::new(), vec![root]);
        while let Some(n) = stack.pop() {
            let (v, lo, hi) = b.nodes[n.0 as usize];
            if v == TERMINAL || seen.contains(&n) {
                continue;
            }
            seen.push(n);
            if !vars.contains(&v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    /// One variable's cofactor, as `restrict` did before it took several.
    fn restrict_one(
        b: &mut Bools,
        f: Bool,
        v: u32,
        value: bool,
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        let (bv, lo, hi) = b.nodes[f.0 as usize];
        if bv == TERMINAL || bv > v {
            return f;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&f) {
            return r;
        }
        let l = restrict_one(b, lo, v, value, memo);
        let h = restrict_one(b, hi, v, value, memo);
        let r = b.mk(bv, l, h);
        memo.insert(f, r);
        r
    }

    /// [`Bools::given`] as it was: a walk of `f` per decided variable.
    fn given_by_walks(b: &mut Bools, mut f: Bool, known: Bool) -> Bool {
        for v in vars_by_scan(b, f) {
            let x = b.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = b.not(x);
            if b.implies(known, x) {
                f = restrict_one(b, f, v, true, &mut Map::default());
            } else if b.implies(known, nx) {
                f = restrict_one(b, f, v, false, &mut Map::default());
            }
        }
        f
    }

    /// Atoms `0..n` of a fresh [`Bools`], in variable order.
    fn atoms(n: u64) -> (Bools, Vec<Bool>) {
        let mut b = Bools::new();
        let xs = (0..n).map(|i| b.atom(Atom::Constant(i), 0)).collect();
        (b, xs)
    }

    /// `x[i] == y[i]` for every `i`, with every `x` ordered before every
    /// `y`: the classic order that makes the diagram exponential in `n`.
    fn pairs_equal(b: &mut Bools, xs: &[Bool], n: usize) -> Bool {
        let mut f = Bool::TRUE;
        for i in 0..n {
            let ne = b.xor(xs[i], xs[n + i]);
            let eq = b.not(ne);
            f = b.and(f, eq);
        }
        f
    }

    /// A deterministic mix of ands, ors and xors over `xs`.
    fn mixed(b: &mut Bools, xs: &[Bool], seed: u64, steps: usize) -> Bool {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as usize
        };
        let mut f = xs[next() % xs.len()];
        for _ in 0..steps {
            let x = xs[next() % xs.len()];
            let x = if next() % 2 == 0 { b.not(x) } else { x };
            f = match next() % 3 {
                0 => b.and(f, x),
                1 => b.or(f, x),
                _ => b.xor(f, x),
            };
        }
        f
    }

    /// The function of `f` on the assignment `bits` (bit `v`: variable `v`).
    fn value_at(b: &Bools, mut f: Bool, bits: u64) -> bool {
        loop {
            match f {
                Bool::FALSE => return false,
                Bool::TRUE => return true,
                _ => {
                    let (v, lo, hi) = b.nodes[f.0 as usize];
                    f = if bits >> v & 1 == 1 { hi } else { lo };
                }
            }
        }
    }

    /// The specialised applies must agree with the general `ite` they
    /// replaced (and with each other on shared diagrams).
    #[test]
    fn and_or_and_not_match_ite() {
        let (mut b, xs) = atoms(10);
        let mut pool: Vec<Bool> = xs.clone();
        let mut s = 12345u64;
        let mut next = move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as usize
        };
        for round in 0..200 {
            let a = pool[next() % pool.len()];
            let c = pool[next() % pool.len()];
            let got = b.and(a, c);
            assert_eq!(got, b.ite(a, c, Bool::FALSE), "and round {round}");
            let got = b.or(a, c);
            assert_eq!(got, b.ite(a, Bool::TRUE, c), "or round {round}");
            pool.push(got);
        }
    }

    /// Cycle 60: every chain operation is the diagram operation it stands
    /// for. Equal functions are equal nodes, so a chain built back into one
    /// diagram must be the very node the plain operation gives, and equal
    /// functions must be equal chains (the fixpoint in `paths` compares them).
    #[test]
    fn chain_operations_match_the_diagram() {
        let n = 14;
        let (mut b, xs) = atoms(n);
        for (v, born) in b.born.iter_mut().enumerate() {
            *born = v;
        }
        let mut chains = Chains::new(false);
        let mut s = 0x5eed_u64;
        let mut next = move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as usize
        };
        // Conditions as the pass builds them: literals, small mixes, and
        // conjunctions of a new literal with an old one.
        let mut pool: Vec<(Chain, Bool)> = vec![(Chain::TRUE, Bool::TRUE)];
        for round in 0..4000 {
            let (c, f) = pool[next() % pool.len()];
            let w = match next() % 4 {
                0 => {
                    let x = xs[next() % xs.len()];
                    if next() % 2 == 0 { b.not(x) } else { x }
                }
                1 => mixed(&mut b, &xs, next() as u64, 2),
                2 => {
                    let (x, y) = (xs[next() % xs.len()], xs[next() % xs.len()]);
                    let a = b.and(x, y);
                    b.not(a)
                }
                _ => {
                    let (x, y) = (xs[next() % xs.len()], xs[next() % xs.len()]);
                    b.and(x, y)
                }
            };
            let op = next() % 5;
            let (got, want) = match op {
                0 | 1 => (chains.and(&mut b, c, w), b.and(f, w)),
                2 => {
                    let (d, g) = pool[next() % pool.len()];
                    (chains.or(&mut b, c, d), b.or(f, g))
                }
                3 => {
                    let from = next() % n as usize;
                    (chains.forget(&mut b, c, from), b.forget(f, from, &mut Map::default()))
                }
                _ => {
                    let m = w;
                    assert_eq!(chains.implies(&mut b, c, m), b.implies(f, m), "implies round {round}");
                    let given = chains.given(&mut b, m, c);
                    assert_eq!(given, b.given(m, f), "given round {round}");
                    assert_eq!(chains.disjoint(&mut b, c, m), b.disjoint(f, m), "disjoint round {round}");
                    continue;
                }
            };
            assert_eq!(chains.bdd(&mut b, got), want, "round {round} op {op} c={c:?} f={f:?} w={w:?} wsize={} fsize={}", b.size_of(w), b.size_of(f));
            assert_eq!(chains.of(&mut b, want), got, "canonical, round {round}");
            if want != Bool::FALSE && pool.len() < 400 {
                pool.push((got, want));
            }
        }
    }

    #[test]
    fn vars_match_the_scan() {
        let (mut b, xs) = atoms(16);
        let mut fs = vec![Bool::FALSE, Bool::TRUE, xs[3], pairs_equal(&mut b, &xs, 8)];
        for seed in 0..40 {
            fs.push(mixed(&mut b, &xs, seed, 30));
        }
        for f in fs {
            assert_eq!(b.vars(f), vars_by_scan(&b, f));
        }
    }

    #[test]
    fn given_matches_a_walk_per_variable() {
        let (mut b, xs) = atoms(12);
        for seed in 0..60 {
            let f = mixed(&mut b, &xs, seed, 24);
            let known = mixed(&mut b, &xs, seed ^ 0x9e37, 3);
            let fast = b.given(f, known);
            // Equal functions are equal nodes, so the ids match too.
            assert_eq!(fast, given_by_walks(&mut b, f, known), "seed {seed}");
            // Where `known` holds, the result agrees with `f`.
            for bits in 0..1u64 << 12 {
                if value_at(&b, known, bits) {
                    assert_eq!(value_at(&b, fast, bits), value_at(&b, f, bits));
                }
            }
        }
    }

    #[test]
    fn given_replaces_every_decided_atom() {
        let (mut b, xs) = atoms(12);
        let f = pairs_equal(&mut b, &xs, 6);
        // x0..x5 all true: f becomes y0 && .. && y5.
        let mut known = Bool::TRUE;
        let mut ys = Bool::TRUE;
        for i in 0..6 {
            known = b.and(known, xs[i]);
            ys = b.and(ys, xs[6 + i]);
        }
        assert_eq!(b.given(f, known), ys);
        // Nothing decided: unchanged; a contradiction decides nothing useful
        // but must not panic.
        assert_eq!(b.given(f, Bool::TRUE), f);
        let _ = b.given(f, Bool::FALSE);
        assert_eq!(b.given(Bool::TRUE, known), Bool::TRUE);
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-shader bench_bools -- --ignored --nocapture"]
    fn bench_bools() {
        // Microseconds per call, over at least 3 calls and 50 ms.
        let time = |f: &mut dyn FnMut()| {
            let (t, mut calls) = (std::time::Instant::now(), 0);
            while calls < 3 || t.elapsed().as_millis() < 50 {
                f();
                calls += 1;
            }
            t.elapsed().as_secs_f64() * 1e6 / f64::from(calls)
        };
        for n in [2, 4, 8, 10, 12, 13] {
            let (mut b, xs) = atoms(2 * n as u64);
            let f = pairs_equal(&mut b, &xs, n);
            let count = vars_by_scan(&b, f).len();
            let size = {
                let (mut seen, mut stack) = (Set::default(), vec![f]);
                while let Some(g) = stack.pop() {
                    let (v, lo, hi) = b.nodes[g.0 as usize];
                    if v != TERMINAL && seen.insert(g) {
                        stack.extend([lo, hi]);
                    }
                }
                seen.len()
            };
            // Half the x's known true.
            let mut known = Bool::TRUE;
            for x in &xs[..n / 2] {
                known = b.and(known, *x);
            }
            let (expect, mut got) = (given_by_walks(&mut b, f, known), Bool::FALSE);
            let vars_old = time(&mut || assert_eq!(vars_by_scan(&b, f).len(), count));
            let vars_new = time(&mut || assert_eq!(b.vars(f).len(), count));
            let given_old = time(&mut || got = given_by_walks(&mut b, f, known));
            assert_eq!(got, expect);
            let given_new = time(&mut || got = b.given(f, known));
            assert_eq!(got, expect);
            println!(
                "n={n} nodes={size}: vars {vars_old:.2} -> {vars_new:.2} us ({:.1}x), \
                 given {given_old:.2} -> {given_new:.2} us ({:.1}x)",
                vars_old / vars_new,
                given_old / given_new
            );
        }
    }
}
