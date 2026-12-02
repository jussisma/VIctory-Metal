//! `Wave64TwoSlot`: a console wave of 64 lanes on a host whose SIMD wave is
//! 32 lanes, with a host thread carrying two console lanes in two registers
//! ("slots") instead of the console using two host waves ("halves").
//!
//! # The design, in five lines
//!
//! 1. Host lane `n` (of a 32-lane wave) holds console lane `n` in slot 0 and
//!    console lane `n + 32` in slot 1, so one 32-lane SIMD wave carries a whole
//!    console wave: `slot = lane >> 5`, `host = lane & 31`.
//! 2. Every per-lane value and every per-lane predicate the console holds once
//!    is held twice, once per slot, as two host registers.
//! 3. The four cross-half families are then *in-register*: the high dword of a
//!    mask is the ballot of slot 1's bits, a wave reduction is the two slots'
//!    reductions combined by the operation, a first-lane read is the lowest
//!    active slot's first active lane, and a lane read picks `slot = k >> 5`
//!    and reads host lane `k & 31` with `waveReadLaneAt`.
//! 4. Nothing crosses a wave: **no `barrier`, no threadgroup exchange, no
//!    extra threads**. The families are therefore legal in any block, a
//!    per-lane branch's region and a loop whose pass count differs between
//!    console waves included — exactly the blocks `barriers::in_step` cannot
//!    prove and ADR-228 keeps refused for the barrier transport.
//! 5. It is selected per shader, after `halves` refuses; a program it cannot
//!    represent is refused by name ([`CONTROL`], [`LDS`], [`ATOMIC`],
//!    [`LOAD`], [`MULTI_WAVE`], [`PERMUTE`], [`INDEX`]) and never silently
//!    lowered with changed semantics.
//!
//! # Why this is exact
//!
//! The console's wave operations are defined over lanes `0..64` of one wave.
//! Splitting the lanes by their bit 5 gives two disjoint 32-lane sets whose
//! host waves are the same 32 threads: `lane = host + 32 * slot`. For a
//! per-lane value `v`, write `v0 = v(host, 0)` and `v1 = v(host, 1)`.
//!
//! * **A lane mask's number.** Bit `L` of the console mask is the predicate of
//!   console lane `L`. Dword 0 is bits `0..32` = slot 0's predicates in host
//!   order, so it is `waveActiveBallot(v0)`; dword 1 is bits `32..64` = slot
//!   1's, so `waveActiveBallot(v1)`. Both are host ballots of a 32-lane wave:
//!   no exchange.
//! * **A whole-wave reduction.** The console folds lanes `0..64`. That is the
//!   fold of slot 0's lanes and slot 1's lanes; each is one host
//!   `waveActiveOp`, and the two results are combined by the same operation
//!   in the thread that holds both. A prefix in slot 0 is the host prefix; in
//!   slot 1 it is slot 0's total combined with the host prefix (the console's
//!   order is all of slot 0 before slot 1). The operation is associative, so
//!   the fold order the console uses is not observable.
//! * **A first-lane read.** `v_readfirstlane` reads the lowest lane in EXEC.
//!   If any slot-0 lane is active, the lowest active lane is a slot-0 lane and
//!   is host lane `n0`, the lowest host lane whose slot-0 predicate holds; the
//!   host wave's `waveReadLaneFirst` of `select(v0, active0, -)` gives `v0` at
//!   `n0` — provided the host lanes outside `active0` read something the read
//!   ignores, which is what selecting a constant there does. If no slot-0 lane
//!   is active, the answer is slot 1's. `ballot(active0) != 0` picks between
//!   them.
//! * **A lane read.** Console lane `k` is host lane `k & 31`, slot `k >> 5`:
//!   `select(k >> 5, waveReadLaneAt(v1, k & 31), waveReadLaneAt(v0, k & 31))`.
//!   This is a 64-lane access expressed with two 32-lane reads and a select,
//!   so a per-lane `k` is representable here (unlike the barrier transport,
//!   which carries one dword per half).
//!
//! # Structured control flow
//!
//! The console body is duplicated per slot in **one** host function: every
//! host lane executes every block, in reverse postorder, and a slot's writes
//! and effects in a block are guarded by that slot's reach
//! (`Structured::reach[b]`: the EXEC predicate the console carries into the
//! block). A block only some console lanes reach is lowered once, with the
//! slot's reach multiplied into every write's guard, so a slot outside it
//! keeps the values it entered with and performs none of its effects. The
//! reach is exact: `reach[b]` is the conjunction of the branch conditions the
//! structure took to get there, and `boolean_slot` of it is that slot's own
//! lane predicate.
//!
//! A forward branch is not a host branch: both arms execute for every host
//! lane under their slots' reaches, and the join's phi is the select of the
//! arms' values by the per-slot edge conditions ([`Lower::join_phi`]). A slot
//! that took arm A keeps A's value, a slot that took arm B keeps B's, and
//! neither sees the other's. A mask phi at a non-loop join is merged the same
//! way per slot ([`Lower::two_slot_mask_merge`]).
//!
//! A loop is the one host branch. Its condition is the wave-uniform "either
//! slot continues" (the OR of the slots' own conditions,
//! [`Lower::two_slot_union`], reduced with a ballot), so the whole host wave
//! walks the body together and the in-register ballots keep seeing all 64
//! console lanes. A slot whose own count runs out stops contributing to the
//! union; on the remaining passes its per-slot loop-activity phi is false, its
//! writes are guarded off, and it keeps the values it had when it left. Its
//! loop phi is not advanced, so an exited slot never re-enters and never
//! re-runs an arm. A loop whose body and exit do not form one host loop is
//! refused with [`LOOP_LAYOUT`]; a block whose per-slot reach cannot be built
//! from the values at its entry is refused with [`REACH`], and a mask join the
//! per-slot edge conditions cannot merge is refused with [`MASK_JOIN`].
//!
//! # The LDS bound
//!
//! Two slots need **no staging**: every cross-half value is a register. The
//! pipeline's threadgroup memory is therefore only the program's own LDS, and
//! the bound is the host's 32 KiB: `4 * lds_dwords <= 32768`, i.e. the same
//! [`GROUP_SHARED_DWORDS`] the halves transport spends its 8 bytes per
//! console wave out of. [`stage_dwords`] is zero and [`NO_STAGE`] names the
//! budget a program over the bound keeps — the mode must never admit a
//! pipeline whose LDS does not fit.
//!
//! # What stays refused
//!
//! * [`CONTROL`] — an indirect (computed) jump, which has no structured form
//!   to lay out per slot, or a stage that is not a compute program. A branch,
//!   loop or join is lowered (see "Structured control flow").
//! * [`LDS`] — LDS one console wave shares in a shape whose write/read pairs
//!   the one-console-wave barrier placement cannot separate ("Memory", below):
//!   a read of what another lane wrote in a block `barriers::in_step_one_wave`
//!   does not prove every lane runs. A cross-lane shape the placement *does*
//!   separate is admitted with a wave-scoped barrier.
//! * [`ATOMIC`] — an atomic whose update or result the two passes' order could
//!   make observable ("Memory").
//! * [`LOAD`] — a per-lane buffer/image/raw read the program's writes are not
//!   proven disjoint from ("Memory").
//! * [`MULTI_WAVE`] — a group of several console waves: the reported slot
//!   arithmetic (`console_flat`) covers it, but the body duplication of a
//!   multi-wave group's thread ids is not lowered here.
//! * [`PERMUTE`] — `ds_bpermute`/`ds_bpermute_b32`, a 64-lane permutation
//!   through LDS.
//! * [`INDEX`] — a resource descriptor index that differs between the slots:
//!   the handle would have to be made twice, which the entry-block handle
//!   cache does not do.
//!
//! # Memory: when the two passes are one console instruction
//!
//! The console body is emitted **instruction by instruction**: each IR
//! instruction is lowered once for slot 0 (console lanes 0..32) and then
//! immediately for slot 1 (lanes 32..64), in that order, inside one host
//! thread, at the same host program point. So every memory effect of a write
//! instruction's two slot copies is visible to a later read instruction's two
//! copies, just as the console's single 64-lane instruction is. A memory class
//! is therefore admitted only when that order cannot be observed, or when a
//! wave fence restores the order the console got from lockstep; everything
//! else keeps its named refusal. (Concurrency between the two slots is not the
//! issue — they are sequential by construction.)
//!
//! ## A per-lane read ([`LOAD`])
//!
//! The passes are one instruction when the program **writes no memory at all**
//! (no buffer/image store, no `global`/`flat`/`scratch` store, no atomic, no
//! LDS write): every pass then reads one immutable image, so no order is
//! observable, and a re-read at the console lane's own address is the same
//! read. That is the live title's read-only compute class.
//!
//! A read whose address the affine proof does not name is still one console
//! instruction when it is **slot-local** ([`slot_local_read`]): each pass
//! evaluates the address with its own console lane and per-slot values
//! (`slot_lane()` is `n` for slot 0 and `n + 32` for slot 1), the descriptor is
//! a scalar root/table entry both slots share, and the address contains a VGPR
//! the console wave does not share. The two interleaved loads are then exactly
//! the console's 64-lane read, each into its own slot's result VGPR. A typed
//! or sub-dword buffer read (whose emitted byte window is not the instruction's
//! width), an `idxen` read with an undeclared scale (both slots could collapse
//! onto one record), a uniform address (both slots read the same bytes, so a
//! write could move between the passes) and a per-lane descriptor keep
//! [`LOAD`].
//!
//! A program that writes keeps saying no unless the write is proven disjoint
//! from every read **in address**, which holds in any block order and any
//! control flow — this is *not* a "store before the load" proof, which would
//! need the structured CFG's order in loops, branches and joins. Cycle 64
//! extends the same address proof to an admitted atomic (a commutative,
//! result-free update at bytes no read touches) and to two accesses whose base
//! and form agree but whose constant offset (and therefore byte window)
//! differs; a read still keeps [`LOAD`] when either cannot be placed.
//!
//! * **Buffer reads.** Two buffer accesses are compared only when both name
//!   the same descriptor (the same [`Source`]), the same `offen`/`idxen`
//!   shape, the same index or offset VGPR *form* (`uniform + constant +
//!   stride * lane`, [`Form`]) and the same scalar offset, and their byte
//!   windows `[imm, imm + 4 * count)` both lie inside one per-lane window of
//!   a common stride `S`, and do not overlap. Then no lane of the first pass
//!   writes a byte any lane of the second pass reads. An `idxen` read is
//!   admitted only when its scale is a compile-time constant the program
//!   declares — the descriptor's own stride field for a descriptor the
//!   program builds ([`Source::Built`]) or the used-resource entry's stride
//!   for a structured table view — because the emitter scales the index by
//!   exactly that constant ([`buffer_scale`]). A different or unknown scale
//!   keeps [`LOAD`].
//! * **Raw `global`/`flat`/`scratch` reads.** A raw read reuses [`Form`] on
//!   its computed byte address and is admitted only when every write to the
//!   *same* memory space has the same proven base and form and a byte window
//!   the read's does not overlap. A raw store whose address form is not
//!   proven, in another space, or through a buffer descriptor keeps [`LOAD`].
//! * **Everything else.** An `image_bvh` ray query, an image read, a byte or
//!   half raw read, or any address form the proof does not name keeps
//!   [`LOAD`] unless the program is write-free.
//!
//! A `ds_*` write is another memory space and cannot alias a buffer or raw
//! read. A read beside an atomic is admitted only when every atomic's own byte
//! window is proven disjoint from the read's (the same descriptor or space and
//! base, the same address form, and no overlapping bytes); any atomic whose
//! window the proof cannot place keeps [`LOAD`] as well as [`ATOMIC`]. The
//! read is then unchanged in either pass order, because the only update a pass
//! can make is to bytes the read does not read.
//! A scalar or descriptor read that needs a VGPR stays [`INDEX`].
//!
//! ## An atomic ([`ATOMIC`])
//!
//! The final memory state is the same in either pass order only when every
//! update is commutative and associative, every result (the VGPR the hardware
//! returns with GLC, and SCC) is unused, and every atomic in the program is the
//! **same** operation: `and` then `or` does not commute with `or` then `and`,
//! and two different minima of a set also differ. Admitted: `buffer_atomic_` /
//! `global_atomic_` `add`, `and`, `or`, `xor`, `smin`, `smax`, `umin`, `umax`,
//! `inc`, `dec`, without GLC. `swap`, `cmpswap`, `sub`, `csub`, the float
//! forms, the `_x2` forms, the image forms and the scalar forms keep
//! [`ATOMIC`]. A read beside an admitted atomic keeps [`LOAD`] — a read after
//! the atomic would see one pass's update where the console's one instruction
//! shows both — so the admitted atomic class is read-free by construction.
//!
//! ## LDS one console wave shares ([`LDS`], [`PERMUTE`])
//!
//! The console runs a wave's LDS accesses in lockstep: a write by one lane and
//! a later read by another are ordered by program order alone. The two slots
//! are *interleaved per instruction*, not one whole pass after the other (the
//! instruction loop emits each instruction for slot 0 and then immediately for
//! slot 1 at the same host program point), so all of a write instruction's 64
//! lane effects precede all of a later read instruction's. What is missing is
//! the memory ordering inside one host wave: two host lanes of the same
//! 32-lane wave need a wave-scoped fence between a threadgroup store and a
//! later threadgroup load.
//!
//! Exact for two shapes:
//!
//! * **Lane-local.** Every access is a plain `ds_read_b32`/`b64`/`b96`/
//!   `b128` or `ds_write_b32`/`b64`/`b96`/`b128` whose address is
//!   `U + c + S * lane` with one `U`, one `S` and every byte window inside
//!   `[0, S)`. Then lane `L` owns `U + S * (64 w + L) + [0, S)`: a host
//!   thread's two slots are `32 S` apart, no other lane's window overlaps,
//!   and slot 1's copy sits at [`lds_slot_dword`]`(U + S * L, 1, 32 S)`.
//!   Nothing crosses a lane or a slot, so no barrier is needed. This is the
//!   [`Memory::lds_lane_local`] proof, unchanged.
//! * **Shared in one console wave.** The same plain access shapes, but the
//!   addresses differ (a cross-lane base, a broadcast, two bases or strides):
//!   the addresses themselves are exact because the emitter evaluates each
//!   slot's copy with that slot's console lane (`v0 = n` or `n + 32`), which
//!   is the console's own address for the lane. What the two interleaved
//!   passes lack is the console's lockstep memory order, so the lowering
//!   inserts a **wave-scoped** barrier with a threadgroup memory fence
//!   (`simdgroup_barrier(mem_threadgroup)`, DXIL `dx.op.barrier(4 | 8)`) at
//!   every point [`barriers::split_wave_barriers`] places one. That placement
//!   is the halves transport's: a read of what another lane may have written,
//!   or a write over what another lane may yet read, needs a fence before it.
//!   The fence is emitted once before both slot copies of the instruction, so
//!   every prior access of both slots precedes it and both copies follow it.
//!   Unlike a threadgroup barrier it is legal in every block, and unlike a
//!   lane shuffle it exchanges nothing: it only orders the host wave's own
//!   threadgroup accesses, which is exactly the console instruction's order.
//!   The group must be one console wave: a group of several console waves has
//!   one placement per wave, and `split_wave_barriers`' one-wave proof
//!   (`in_step_one_wave`) is not group-uniform there, so the LDS class keeps
//!   [`LDS`].
//!
//! If the placement returns no proof for a block (a read of another lane's
//! written dword in a per-lane region or a per-lane-count loop), the shape
//! keeps [`LDS`]. `ds_bpermute`/`ds_swizzle` keep [`PERMUTE`]; byte and half
//! accesses, `ds_read2`/`ds_write2`, every LDS atomic, `ds_append`/
//! `ds_consume` and `ds_ordered_count` keep [`LDS`].
//!
//! # The module-level contract
//!
//! The two-slot lowering runs the console body once per slot in one function,
//! with the per-slot values and predicates in two register files, and merges
//! the control flow of the two slots with the OR of their conditions at loop
//! edges and per-slot selects at joins. For the four families it never emits a
//! barrier, an LDS exchange or an extra thread. Shared LDS is the one class
//! that does take a barrier: a wave-scoped one at the placement the console
//! needed none (see "Memory"). The family builders depend only on the two
//! slots' registers and predicates, never on a block, so they are exact in a
//! branch's region, a loop and a join as well as the entry block.

#![allow(dead_code)]

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

/// Host lanes per SIMD wave: the two-slot model's wave is 32 lanes.
pub(super) const HOST_WAVE: u32 = 32;

/// Console lanes per wave: 64, two host lanes' worth of slots.
pub(super) const CONSOLE_WAVE: u32 = 64;

/// Lanes per slot: [`HOST_WAVE`].
pub(super) const SLOT_LANES: u32 = 32;

/// The slimmest group the model lowers: one console wave, two slots.
pub(super) const MIN_THREADS: u32 = CONSOLE_WAVE;

/// Threadgroup dwords a pipeline may declare: 32 KiB, the D3D12 and Metal
/// bound (the same constant the halves transport spends its staging out of).
pub(super) const GROUP_SHARED_DWORDS: u32 = 8192;

/// Staging dwords the two-slot transport needs: none, every cross-half value
/// is a register. Kept as a function so the budget arithmetic is explicit and
/// testable, and so a future staged fallback cannot silently skip it.
pub(super) const fn stage_dwords(_threads: u32) -> u32 {
    0
}

/// Whether a program whose own LDS is `lds_dwords` fits the group-shared
/// bound with the two-slot transport's staging ([`stage_dwords`], zero).
pub(super) const fn lds_fits(lds_dwords: u32, threads: u32) -> bool {
    lds_dwords + stage_dwords(threads) <= GROUP_SHARED_DWORDS
}

/// Why a two-slot program is refused: its LDS does not fit the host's 32 KiB
/// group-shared memory beside the transport's staging.
pub(super) const NO_STAGE: &str =
    "no group-shared memory left for a two-slot wave64 (32 KiB of LDS is full)";

/// Why a two-slot program is refused: a computed (indirect) jump, or a stage
/// that has no compute body.
pub(super) const CONTROL: &str =
    "a wave64 compute program with an unstructured jump, not lowered as two slots";

/// Why a two-slot program is refused: an IR block whose per-slot reach
/// condition could not be built from the values available at its entry.
pub(super) const REACH: &str =
    "a two-slot wave64 block whose per-slot reach cannot be proved";

/// Why a two-slot program is refused: a loop whose body and exit cannot be
/// laid out as one host loop that every host lane walks together.
pub(super) const LOOP_LAYOUT: &str =
    "a two-slot wave64 loop whose body and exit are not one host loop";

/// Why a two-slot program is refused: a join of lane masks whose arms this
/// model cannot merge per slot.
pub(super) const MASK_JOIN: &str =
    "a join of lane masks a two-slot wave64 cannot merge per slot";

/// Why a two-slot program is refused: LDS one console wave shares without
/// barriers, where a slot would read the other slot's thread.
pub(super) const LDS: &str =
    "LDS one console wave64 shares without barriers, in a two-slot wave64";

/// Why a two-slot program is refused: its atomics would run per slot, out of
/// the console's single-wave order.
pub(super) const ATOMIC: &str =
    "atomics whose ordering would change under a two-slot wave64";

/// Why a two-slot program is refused: a per-lane memory read cannot be
/// re-read for the other slot at the same console lane and be proven to see
/// the same value.
pub(super) const LOAD: &str =
    "a per-lane memory read under a two-slot wave64";

/// Why a two-slot program is refused: a group of several console waves.
pub(super) const MULTI_WAVE: &str =
    "a wave64 group of several console waves, not yet lowered as two slots";

/// Why a two-slot program is refused: a 64-lane LDS permutation.
pub(super) const PERMUTE: &str =
    "a 64-lane permutation through LDS in a two-slot wave64";

/// Why a two-slot program is refused: a descriptor index the slots do not
/// share, which would need a second handle the entry-block cache does not make.
pub(super) const INDEX: &str =
    "a resource index that differs between the two slots of a wave64 thread";

/// The slot of console lane `lane` (`0` or `1`).
pub(super) const fn slot_of(lane: u32) -> u32 {
    lane / SLOT_LANES
}

/// The host lane `lane` runs in (`0..32`).
pub(super) const fn host_lane(lane: u32) -> u32 {
    lane % SLOT_LANES
}

/// The console lane host lane `host` carries in `slot`.
pub(super) const fn console_lane(host: u32, slot: u32) -> u32 {
    host + SLOT_LANES * slot
}

/// The console flat thread id host flat id `host` runs in `slot`, for a group
/// of console waves laid along the flat id: console wave `w = host / 32` holds
/// host lanes `32w..32w+31` in slot 0 and their console lanes `+32` in slot 1.
pub(super) const fn console_flat(host: u32, slot: u32) -> u32 {
    host + SLOT_LANES * ((host / HOST_WAVE) + slot)
}

/// The host thread count for a console group of `threads`: half of it.
pub(super) const fn host_threads(threads: u32) -> u32 {
    threads / 2
}

/// The LDS dword for `slot` of a thread that would otherwise use `base`: two
/// slots of one thread are `stride` dwords apart, so a program's own scratch
/// that is per-slot never aliases across the slots.
pub(super) const fn lds_slot_dword(base: u32, slot: u32, stride: u32) -> u32 {
    base + slot * stride
}

/// Why a two-slot program is refused: a per-lane lane index permutation
/// (`v_readlane_b32` with a VGPR lane number). The console reads one of 64
/// lanes; the host would need two 32-lane reads and a select, which the
/// converter was measured to fault on (SIGSEGV), and the barrier transport
/// refuses the shape too.
pub(super) const LANE_INDEX: &str =
    "a per-lane lane index permutation of a wave64 in a two-slot shader";

/// Why a two-slot program is refused: `v_writelane_b32`, which names a lane in
/// the other slot and would write a register the current slot does not hold.
pub(super) const WRITE_LANE: &str =
    "a lane write (v_writelane_b32) of a wave64 in a two-slot shader";

/// Why a two-slot program is refused: the 16-bit wave reduction, whose
/// high-half export needs the barrier transport's own handling.
pub(super) const HALF: &str =
    "a 16-bit wave reduction in a two-slot wave64";

// ---- the memory shape of a two-slot program --------------------------------

/// Which console index an address form's stride counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lane {
    /// The console thread id read on entry (`v0`): console wave `w`'s lane
    /// `L` holds `64 w + L`.
    ThreadId,
    /// The console lane itself (`thread id & 63`).
    Index,
}

/// A per-lane byte address the program computes: `uniform + constant +
/// stride * lane`, where `uniform` is one value for the whole console wave
/// and `stride` is the bytes the lane's own index adds. `lane` is `None`
/// when the value has no lane term at all (every lane holds it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Form {
    uniform: Option<Value>,
    constant: i64,
    stride: i64,
    lane: Option<Lane>,
}

impl Form {
    /// A constant.
    const fn plain(constant: i64) -> Self {
        Self {
            uniform: None,
            constant,
            stride: 0,
            lane: None,
        }
    }

    /// The value `v` as an addend one for the whole console wave.
    const fn uniform(v: Value) -> Self {
        Self {
            uniform: Some(v),
            constant: 0,
            stride: 0,
            lane: None,
        }
    }

    /// This lane's `[at, at + width)` bytes inside its own `stride`-byte
    /// window, when the form has a lane term and the access fits: then no
    /// two lanes' windows overlap.
    fn window(&self, offset: i64, width: i64) -> Option<(i64, i64)> {
        if self.lane.is_none() || self.stride <= 0 || width <= 0 || width > self.stride {
            return None;
        }
        let at = self.constant.checked_add(offset)?;
        (at >= 0 && at.checked_add(width)? <= self.stride).then_some((at, at + width))
    }

    /// Whether two accesses are on the same per-lane base: the same per-wave
    /// addend, the same lane symbol and the same stride. Their constant parts
    /// may differ, because [`Form::window`] places each inside the same
    /// `[0, stride)` lane window and compares the two windows directly.
    fn same_base(self, other: Self) -> bool {
        self.uniform == other.uniform && self.lane == other.lane && self.stride == other.stride
    }
}

/// The constant an operand holds, when it is an inline constant or a literal.
fn konst(op: Operand) -> Option<i64> {
    match op {
        Operand::Const(code @ 128..=192) => Some(i64::from(code) - 128),
        Operand::Const(code @ 193..=208) => Some(192 - i64::from(code)),
        Operand::Literal(word) => Some(i64::from(word as i32)),
        _ => None,
    }
}

/// `a + b` (or `a - b`) as one form: at most one lane term, at most one
/// per-wave addend.
fn add(a: Form, b: Form, sub: bool) -> Option<Form> {
    let b = if sub {
        Form {
            constant: b.constant.checked_neg()?,
            ..b
        }
    } else {
        b
    };
    let lane = match (a.lane, b.lane) {
        (Some(l), None) | (None, Some(l)) => Some(l),
        (None, None) => None,
        // Two lane terms are not one stride: the sum counts lanes twice.
        _ => return None,
    };
    let uniform = match (a.uniform, b.uniform) {
        (None, u) | (u, None) => u,
        // The sum of two per-wave values has no single value's name here
        // (`u + u` is not `u` either), so it is not proven.
        _ => return None,
    };
    Some(Form {
        uniform,
        constant: a.constant.checked_add(b.constant)?,
        stride: a.stride.checked_add(b.stride)?,
        lane,
    })
}

/// `f << k`, for a form with no per-wave addend.
fn shift(f: Form, k: i64) -> Option<Form> {
    if f.uniform.is_some() || !(0..=24).contains(&k) {
        return None;
    }
    let scale = 1i64 << k;
    Some(Form {
        uniform: None,
        constant: f.constant.checked_mul(scale)?,
        stride: f.stride.checked_mul(scale)?,
        lane: f.lane,
    })
}

/// The affine forms a program computes, for the LDS and buffer-address
/// proofs: whether a value is `uniform + constant + stride * lane`, and
/// which lane symbol its stride counts.
struct Forms<'a> {
    p: &'a Program,
    /// The instruction that defines each value.
    inst: HashMap<Value, (usize, usize)>,
    /// The block and index of the phi that defines each value.
    phi: HashMap<Value, (usize, usize)>,
    /// `v0` on entry: the console thread id.
    tid: Option<Value>,
    /// The values proven the same in every lane of the console wave.
    uniform: &'a HashSet<Value>,
    /// Values on the recursion stack: a cycle through one is not proven.
    open: HashSet<Value>,
}

impl<'a> Forms<'a> {
    fn new(x: &Parts<'a>, uniform: &'a HashSet<Value>) -> Self {
        let p = x.p;
        let mut inst = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, ins) in block.insts.iter().enumerate() {
                for &(_, v) in &ins.writes {
                    inst.insert(v, (b, i));
                }
            }
        }
        let mut phi = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, ph) in block.phis.iter().enumerate() {
                phi.insert(ph.value, (b, i));
            }
        }
        // The console thread id: `v0` on entry, when the stage data reads it
        // as one (a compute program's thread id in the group).
        let tid = p
            .inputs
            .iter()
            .find(|(r, _)| *r == Reg::V(0))
            .map(|&(_, v)| v)
            .filter(|&v| {
                x.io.inputs
                    .iter()
                    .any(|&(site, input)| site == v && input == Input::ThreadIdInGroup(0))
            });
        Self {
            p,
            inst,
            phi,
            tid,
            uniform,
            open: HashSet::new(),
        }
    }

    /// The form of `v`, or `None` when the program does not prove one.
    fn form(&mut self, v: Value) -> Option<Form> {
        if self.tid == Some(v) {
            return Some(Form {
                uniform: None,
                constant: 0,
                stride: 1,
                lane: Some(Lane::ThreadId),
            });
        }
        if self.uniform.contains(&v) {
            return Some(Form::uniform(v));
        }
        if !self.open.insert(v) {
            return None;
        }
        let r = self.defined(v);
        self.open.remove(&v);
        r
    }

    fn defined(&mut self, v: Value) -> Option<Form> {
        if let Some(&(b, i)) = self.phi.get(&v) {
            let phi = &self.p.blocks[b].phis[i];
            let mut form = None;
            for &arg in phi.args.clone().iter() {
                let x = self.form(arg)?;
                match form {
                    None => form = Some(x),
                    Some(f) if f == x => {}
                    Some(_) => return None,
                }
            }
            return form;
        }
        let &(b, i) = self.inst.get(&v)?;
        let p = self.p;
        let inst = &p.blocks[b].insts[i];
        let Fields::Valu(val) = &inst.fields else {
            return None;
        };
        if val.dpp.is_some()
            || val.sdwa.is_some()
            || val.opsel != 0
            || val.opsel_hi != 0
            || val.neg != 0
            || val.abs != 0
            || val.clamp
            || val.omod != 0
        {
            return None;
        }
        let src = |n: usize| val.src.get(n).copied();
        match inst.name() {
            "v_mov_b32" => self.operand_form(inst, src(0)?),
            "v_add_u32" | "v_add_nc_u32" | "v_add_i32" => {
                let a = self.operand_form(inst, src(0)?)?;
                let b = self.operand_form(inst, src(1)?)?;
                add(a, b, false)
            }
            "v_sub_u32" | "v_sub_nc_u32" | "v_sub_i32" => {
                let a = self.operand_form(inst, src(0)?)?;
                let b = self.operand_form(inst, src(1)?)?;
                add(a, b, true)
            }
            // `v_lshlrev_b32 v, k, x` is `x << k`; `v_lshl_b32 v, x, k` too.
            "v_lshlrev_b32" => {
                let k = konst(src(0)?)?;
                let f = self.operand_form(inst, src(1)?)?;
                shift(f, k)
            }
            "v_lshl_b32" => {
                let f = self.operand_form(inst, src(0)?)?;
                let k = konst(src(1)?)?;
                shift(f, k)
            }
            "v_lshl_add_u32" => {
                let f = self.operand_form(inst, src(0)?)?;
                let k = konst(src(1)?)?;
                let g = self.operand_form(inst, src(2)?)?;
                add(shift(f, k)?, g, false)
            }
            // `v0 & 63` is the console lane; a mask of all ones is the value.
            "v_and_b32" => {
                let (k, x) = match (konst(src(0)?), konst(src(1)?)) {
                    (Some(k), _) => (k, src(1)?),
                    (None, Some(k)) => (k, src(0)?),
                    _ => return None,
                };
                let f = self.operand_form(inst, x)?;
                if k == -1 {
                    // `& -1` is the value itself.
                    return Some(f);
                }
                (k == 0x3f
                    && f.uniform.is_none()
                    && f.constant == 0
                    && f.lane == Some(Lane::ThreadId)
                    && f.stride == 1)
                    .then_some(Form {
                        uniform: None,
                        constant: 0,
                        stride: 1,
                        lane: Some(Lane::Index),
                    })
            }
            _ => None,
        }
    }

    /// The form of an operand: a register's value, a per-wave scalar, or a
    /// constant.
    fn operand_form(&mut self, inst: &Inst, op: Operand) -> Option<Form> {
        match op {
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg))?;
                self.form(v)
            }
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code))?;
                Some(Form::uniform(v))
            }
            o => konst(o).map(Form::plain),
        }
    }
}

/// A plain one-address dword LDS access's width in bytes, or `None` for any
/// other `ds_*` (a byte or half, a two-address form, an atomic, a count).
fn lds_width(name: &str) -> Option<i64> {
    Some(match name {
        "ds_read_b32" | "ds_write_b32" => 4,
        "ds_read_b64" | "ds_write_b64" => 8,
        "ds_read_b96" | "ds_write_b96" => 12,
        "ds_read_b128" | "ds_write_b128" => 16,
        _ => return None,
    })
}

/// Whether the instruction is a per-lane memory read (a buffer, image, raw
/// or title-memory load, a sample, a ray query): the class [`LOAD`] refuses.
fn per_lane_read(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Buffer { .. } => name.contains("load"),
        // Every image instruction that is not a store or an atomic reads.
        Fields::Image { .. } => !name.contains("store") && !name.contains("atomic"),
        _ => {
            name.starts_with("global_load")
                || name.starts_with("flat_load")
                || name.starts_with("scratch_load")
        }
    }
}

/// A plain dword buffer access's width in bytes, or `None` for any other
/// buffer instruction (a typed form, a byte or half, an atomic).
fn buffer_width(name: &str) -> Option<i64> {
    Some(match name {
        "buffer_load_dword" | "buffer_store_dword" => 4,
        "buffer_load_dwordx2" | "buffer_store_dwordx2" => 8,
        "buffer_load_dwordx3" | "buffer_store_dwordx3" => 12,
        "buffer_load_dwordx4" | "buffer_store_dwordx4" => 16,
        _ => return None,
    })
}

/// One buffer access's address, as two instructions' addresses compare.
struct Access<'a> {
    /// The descriptor the instruction reads (equal sources are one entry).
    source: &'a Source,
    /// The byte offset from the descriptor's base, as
    /// `uniform + constant + stride * lane`.
    form: Form,
    /// The immediate byte offset (part of the address, not of the form).
    imm: i64,
    /// The bytes the access touches.
    bytes: i64,
}

/// `f * scale`, for a form with no per-wave addend: the byte stride a
/// descriptor's index is scaled by.
fn scale_form(f: Form, scale: i64) -> Option<Form> {
    if f.uniform.is_some() || scale <= 0 {
        return None;
    }
    Some(Form {
        uniform: None,
        constant: f.constant.checked_mul(scale)?,
        stride: f.stride.checked_mul(scale)?,
        lane: f.lane,
    })
}

/// The used-resource entry a descriptor source falls in (the same lookup the
/// emitter's `used_kind` makes).
fn descriptor_used<'a>(x: &'a Parts<'a>, src: &'a Source) -> Option<&'a UsedResource> {
    match src {
        Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
            descriptor_used(x, args.first()?)
        }
        Source::LanePhi { args, .. } => args.iter().flatten().find_map(|a| descriptor_used(x, a)),
        Source::Built { address, .. } => {
            let rp = x.native.layout.get(address.param)?;
            x.native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
        }
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            let a = x
                .res
                .scalar
                .iter()
                .find(|(s, _)| s == load)
                .map(|&(_, a)| a)?;
            let rp = x.native.layout.get(a.param)?;
            if rp.root != RootType::Table {
                return None;
            }
            let dword = (a.offset / 4) + u32::from(*first);
            x.native
                .used
                .iter()
                .filter(|u| {
                    u.root == RootType::Table
                        && u.user_data == rp.user_data
                        && u.table_offset_dwords <= dword
                })
                .max_by_key(|u| u.table_offset_dwords)
        }
        _ => None,
    }
}

/// The byte stride an `idxen` buffer access's index is scaled by, when the
/// program declares it as a compile-time constant: the descriptor's own stride
/// field for a built descriptor, or the used-resource entry's stride for a
/// structured table view. `None` for an unknown scale, which keeps [`LOAD`].
fn buffer_scale(x: &Parts<'_>, site: Site) -> Option<i64> {
    let source = x
        .res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)
        .map(|d| &d.source)?;
    match source {
        // The emitter's own condition for a built descriptor it scales
        // (`Lower::buffer`): no swizzle, no record limit, stride in bits
        // 16-29.
        Source::Built {
            address,
            bits,
            words,
        } if address.param < x.native.layout.len() => {
            if bits >> 30 != 0 || words[0] != u32::MAX {
                return None;
            }
            let stride = i64::from(bits >> 16 & 0x3FFF);
            (stride > 0).then_some(stride)
        }
        _ => {
            let stride = i64::from(descriptor_used(x, source)?.stride);
            (stride >= 4 && stride % 4 == 0).then_some(stride)
        }
    }
}

/// The comparable address of a plain buffer load or store at `site`, or
/// `None` when its address is not the one shape the proof names: a scalar
/// offset that is a value or zero, an `offen` byte offset and/or an `idxen`
/// index whose scale is a declared constant, and a dword-wide access.
fn buffer_access<'a>(
    x: &'a Parts<'a>,
    site: Site,
    load: bool,
    uniform: &HashSet<Value>,
) -> Option<Access<'a>> {
    let inst = &x.p.blocks[site.0].insts[site.1];
    let bytes = buffer_width(inst.name())?;
    if load != inst.name().starts_with("buffer_load_") {
        return None;
    }
    buffer_access_with(x, site, bytes, uniform)
}

/// The comparable address of a plain buffer access of `bytes`, whatever its
/// load/store/atomic name: the address fields, the descriptor source and the
/// `[imm, imm + bytes)` window, for the read proof's write and atomic sides.
fn buffer_access_with<'a>(
    x: &'a Parts<'a>,
    site: Site,
    bytes: i64,
    uniform: &HashSet<Value>,
) -> Option<Access<'a>> {
    let inst = &x.p.blocks[site.0].insts[site.1];
    let Fields::Buffer {
        addr,
        soffset,
        offset,
        offen,
        idxen,
        lds,
        tfe,
        format,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if *lds || *tfe || format.is_some() {
        return None;
    }
    let Operand::Vector { reg, .. } = addr else {
        return None;
    };
    let mut forms = Forms::new(x, uniform);
    let mut form = Form::plain(0);
    if *idxen {
        // The index is the first address VGPR (the byte offset, if any, the
        // second). A scale the program does not declare as a constant leaves
        // the stride unknown.
        let scale = buffer_scale(x, site)?;
        let index = inst.read(Reg::V(*reg))?;
        form = add(form, scale_form(forms.form(index)?, scale)?, false)?;
    }
    if *offen {
        let off = inst.read(Reg::V(*reg + u8::from(*idxen)))?;
        form = add(form, forms.form(off)?, false)?;
    }
    let soffset = match soffset {
        Operand::Scalar { code, .. } if *code != NULL => Some(inst.read(Reg::S(*code))?),
        Operand::Scalar { .. } | Operand::Const(128) => None,
        Operand::Literal(0) => None,
        _ => return None,
    };
    if let Some(s) = soffset {
        form = add(form, Form::uniform(s), false)?;
    }
    let source = x
        .res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)
        .map(|d| &d.source)?;
    Some(Access {
        source,
        form,
        imm: i64::from(*offset),
        bytes,
    })
}

/// The comparable address of a `buffer_atomic_*` the atomic class admits, at
/// `site`: the same descriptor and address form as a buffer access, with the
/// atomic's own four-byte update window. `None` for a form the proof cannot
/// place (an `idxen` scale it does not declare, an `lds`/`tfe` form, an
/// operation the atomic class never admits).
fn buffer_atomic_access<'a>(
    x: &'a Parts<'a>,
    site: Site,
    uniform: &HashSet<Value>,
) -> Option<Access<'a>> {
    let inst = &x.p.blocks[site.0].insts[site.1];
    commutative_atomic(inst.name())?;
    buffer_access_with(x, site, 4, uniform)
}

/// The raw memory space a `global_*`/`flat_*`/`scratch_*` instruction names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Space {
    Global,
    Flat,
    Scratch,
}

/// The memory space of a raw instruction's name.
fn raw_space(name: &str) -> Option<Space> {
    if name.starts_with("global_") {
        Some(Space::Global)
    } else if name.starts_with("flat_") {
        Some(Space::Flat)
    } else if name.starts_with("scratch_") {
        Some(Space::Scratch)
    } else {
        None
    }
}

/// The bytes a plain raw dword access touches, or `None` for any other raw
/// instruction (a byte or half form, an atomic, an `addtid`).
fn raw_width(name: &str) -> Option<i64> {
    let rest = name
        .split_once("_load_")
        .map(|(_, r)| r)
        .or_else(|| name.split_once("_store_").map(|(_, r)| r))?;
    Some(match rest {
        "dword" => 4,
        "dwordx2" => 8,
        "dwordx3" => 12,
        "dwordx4" => 16,
        _ => return None,
    })
}

/// One raw access's address, as two instructions' addresses compare.
struct RawAccess {
    space: Space,
    /// The scalar base the offset is relative to (an SGPR pair's low dword),
    /// or `None` when the address is a computed VGPR pair (FLAT, or scratch
    /// with no SGPR base).
    base: Option<Value>,
    /// The per-lane byte form, without the instruction's immediate offset.
    form: Form,
    imm: i64,
    bytes: i64,
}

/// The comparable address of a plain raw `global`/`flat`/`scratch` load or
/// store at `site`.
fn raw_access<'a>(
    x: &'a Parts<'a>,
    site: Site,
    load: bool,
    uniform: &HashSet<Value>,
) -> Option<RawAccess> {
    let inst = &x.p.blocks[site.0].insts[site.1];
    let name = inst.name();
    let space = raw_space(name)?;
    if load != name.contains("_load_") || name.contains("_atomic_") {
        return None;
    }
    let bytes = raw_width(name)?;
    raw_access_with(x, site, space, bytes, uniform)
}

/// The comparable address of a `global_atomic_*` the atomic class admits, at
/// `site`: its space, base and address form, with the atomic's own four-byte
/// update window. `None` for a form the proof cannot place or an operation the
/// atomic class never admits.
fn raw_atomic_access<'a>(
    x: &'a Parts<'a>,
    site: Site,
    uniform: &HashSet<Value>,
) -> Option<RawAccess> {
    let inst = &x.p.blocks[site.0].insts[site.1];
    let name = inst.name();
    let space = raw_space(name)?;
    commutative_atomic(name)?;
    raw_access_with(x, site, space, 4, uniform)
}

/// The comparable address of a raw access in `space` of `bytes`, whatever its
/// load/store/atomic name.
fn raw_access_with<'a>(
    x: &'a Parts<'a>,
    site: Site,
    space: Space,
    bytes: i64,
    uniform: &HashSet<Value>,
) -> Option<RawAccess> {
    let inst = &x.p.blocks[site.0].insts[site.1];
    let Fields::Flat {
        addr,
        saddr,
        offset,
        lds,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if *lds {
        return None;
    }
    let mut forms = Forms::new(x, uniform);
    let mut base = None;
    let mut form = Form::plain(0);
    match space {
        Space::Global => {
            // `s[base:base+1] + vaddr + offset`; with no SGPR base the
            // address is a VGPR pair.
            if let Some(Operand::Scalar { code, .. }) = saddr
                && *code != NULL
            {
                base = Some(inst.read(Reg::S(*code))?);
            }
            if let Some(Operand::Vector { reg, .. }) = addr {
                let v = inst.read(Reg::V(*reg))?;
                form = forms.form(v)?;
            } else {
                return None;
            }
        }
        Space::Flat => {
            // A 64-bit VGPR pair: its low dword is the computed address.
            let Some(Operand::Vector { reg, .. }) = addr else {
                return None;
            };
            let v = inst.read(Reg::V(*reg))?;
            form = forms.form(v)?;
        }
        Space::Scratch => {
            if let Some(Operand::Vector { reg, .. }) = addr {
                let v = inst.read(Reg::V(*reg))?;
                form = forms.form(v)?;
            } else if let Some(Operand::Scalar { code, .. }) = saddr
                && *code != NULL
            {
                base = Some(inst.read(Reg::S(*code))?);
            } else {
                return None;
            }
        }
    }
    Some(RawAccess {
        space,
        base,
        form,
        imm: i64::from(*offset),
        bytes,
    })
}

/// The operation a `buffer_atomic_*`/`global_atomic_*` performs when it is
/// commutative and associative, or `None` for one whose update depends on the
/// order of the two passes (`swap`, `cmpswap`, `sub`, the float and `_x2`
/// forms, every image and scalar atomic).
fn commutative_atomic(name: &str) -> Option<&'static str> {
    let rest = name
        .strip_prefix("buffer_atomic_")
        .or_else(|| name.strip_prefix("global_atomic_"))?;
    Some(match rest {
        "add" => "add",
        "and" => "and",
        "or" => "or",
        "xor" => "xor",
        "smin" => "smin",
        "smax" => "smax",
        "umin" => "umin",
        "umax" => "umax",
        "inc" => "inc",
        "dec" => "dec",
        _ => return None,
    })
}

/// Why the two-slot read proof refused one per-lane read, named for the live
/// diagnostic. The set is the families a real program can reach; the emitter
/// reports each distinct one once per process, without payload bytes,
/// addresses or title strings.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ReadRefusal {
    /// The program also has an atomic, and this read cannot be proven
    /// disjoint from its update window.
    ReadWithAtomic,
    /// A non-atomic write's address is not the proof's named form.
    WriteFormUnproven,
    /// A write's descriptor, space or per-wave base is not the read's.
    WriteBaseDiffers,
    /// Read and write sit on the same base but their byte windows overlap.
    WindowOverlaps,
    /// Read and write share a base but their lane symbols or strides differ,
    /// so the two windows are not comparable.
    TwoReadsDiffer,
    /// An `idxen` access whose scale is not a constant the program declares.
    IdxenScaleUnknown,
    /// A raw write in another memory space than the raw read.
    SpaceMismatch,
    /// A descriptor the proof cannot tie to a root/table used-resource entry.
    DescriptorNotRoot,
    /// The read's own address is not the proof's named form.
    ReadFormUnproven,
    /// A read or write whose per-lane byte window the form cannot place.
    WindowUnproven,
}

impl ReadRefusal {
    /// The number of families: one histogram bucket each.
    pub(super) const COUNT: usize = 10;

    /// Every family, in discriminant (= histogram index) order.
    const ALL: [Self; Self::COUNT] = [
        Self::ReadWithAtomic,
        Self::WriteFormUnproven,
        Self::WriteBaseDiffers,
        Self::WindowOverlaps,
        Self::TwoReadsDiffer,
        Self::IdxenScaleUnknown,
        Self::SpaceMismatch,
        Self::DescriptorNotRoot,
        Self::ReadFormUnproven,
        Self::WindowUnproven,
    ];

    /// This family's index in the histogram.
    const fn index(self) -> usize {
        self as usize
    }

    /// The stable family name the live diagnostic prints.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::ReadWithAtomic => "read-with-atomic",
            Self::WriteFormUnproven => "write-form-unproven",
            Self::WriteBaseDiffers => "write-base-differs",
            Self::WindowOverlaps => "window-overlaps",
            Self::TwoReadsDiffer => "two-reads-differ",
            Self::IdxenScaleUnknown => "idxen-scale-unknown",
            Self::SpaceMismatch => "space-mismatch",
            Self::DescriptorNotRoot => "descriptor-not-root",
            Self::ReadFormUnproven => "read-form-unproven",
            Self::WindowUnproven => "window-unproven",
        }
    }
}

/// Process-global counts of refused two-slot per-lane reads, indexed by
/// [`ReadRefusal::index`]. Bounded and allocation-free: a boot's diagnostic can
/// read it at any time, and `eprintln!` never reaches the guest log. No payload
/// bytes, addresses or title strings are stored.
static READ_FAMILY_COUNTS: [AtomicU32; ReadRefusal::COUNT] =
    [const { AtomicU32::new(0) }; ReadRefusal::COUNT];

/// Count one refused read family (once per refused read of a program).
fn count_read_refusal(reason: ReadRefusal) {
    READ_FAMILY_COUNTS[reason.index()].fetch_add(1, Ordering::Relaxed);
}

/// The process-global histogram of refused two-slot per-lane read families:
/// `(family, count)` per [`ReadRefusal`], in a stable order. A boot's host
/// telemetry reads this to rank the live read families; the names are the
/// stable ones [`ReadRefusal::name`] prints, never title input.
pub fn two_slot_read_family_counts() -> [(&'static str, u32); ReadRefusal::COUNT] {
    let mut out = [("", 0u32); ReadRefusal::COUNT];
    for (slot, reason) in out.iter_mut().zip(ReadRefusal::ALL) {
        *slot = (
            reason.name(),
            READ_FAMILY_COUNTS[reason.index()].load(Ordering::Relaxed),
        );
    }
    out
}

/// Whether a descriptor `source` differs between lanes: a descriptor read from
/// a per-lane load, or one chosen per lane by a mask or a per-lane phi. Such a
/// descriptor is not slot-invariant, so the two slots would use different
/// handles and the read is not the console's one 64-lane read.
fn source_is_per_lane(src: &Source) -> bool {
    match src {
        Source::Lanes { .. } | Source::LanePhi { .. } | Source::Fetched { .. } => true,
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            args.iter().any(source_is_per_lane)
        }
        Source::Loaded { .. } | Source::Built { .. } | Source::Constant(_) => false,
    }
}

/// The per-lane VGPRs a memory read's address is computed from. Scalar
/// (descriptor/offset) values are not per-lane and are not returned.
fn address_values(inst: &Inst) -> Vec<Value> {
    let vector = |op: &Operand, out: &mut Vec<Value>| {
        if let Operand::Vector { reg, dwords } = op {
            for k in 0..*dwords {
                if let Some(v) = inst.read(Reg::V(reg + k)) {
                    out.push(v);
                }
            }
        }
    };
    let mut out = Vec::new();
    match &inst.fields {
        Fields::Buffer { addr, .. } => vector(addr, &mut out),
        Fields::Image { addr, .. } => {
            for op in addr {
                vector(op, &mut out);
            }
        }
        Fields::Flat { addr: Some(addr), .. } => vector(addr, &mut out),
        _ => {}
    }
    out
}

/// Whether a refused per-lane read is nevertheless one console instruction:
/// every pass issues it at its own console lane's address, through a
/// descriptor both slots share. The read's *value* is then exact even though
/// the write-disjointness proof cannot place its byte window.
///
/// This is deliberately narrow:
///
/// * Only [`ReadRefusal::ReadFormUnproven`] reaches here; an address the proof
///   could place stays with the write-disjointness rule, and an overlap, an
///   atomic, another base or a uniform window keeps its named refusal.
/// * The descriptor must be slot-invariant ([`source_is_per_lane`]).
/// * An `idxen` access needs a declared scale: an unknown scale could map both
///   slots to the same record.
/// * The address must contain a VGPR the whole console wave does not share.
///   A uniform address reads the same bytes in both slots, so a write could
///   move between the passes; that shape stays `window-unproven`.
/// * A typed or sub-dword buffer read does not reach it: the emitter reads the
///   format's field or the dword around a byte, so the instruction's own width
///   is not the byte window the proof would need.
fn slot_local_read(x: &Parts<'_>, site: Site, uniform: &HashSet<Value>) -> bool {
    let inst = &x.p.blocks[site.0].insts[site.1];
    if let Some(source) = x
        .res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)
        .map(|d| &d.source)
        && source_is_per_lane(source)
    {
        return false;
    }
    if matches!(&inst.fields, Fields::Buffer { idxen: true, .. })
        && buffer_scale(x, site).is_none()
    {
        return false;
    }
    match &inst.fields {
        Fields::Buffer { format, .. } => {
            // A typed field's byte window is the format's, not `buffer_width`'s.
            if format.is_some() || buffer_width(inst.name()).is_none() {
                return false;
            }
        }
        Fields::Flat { .. } => {
            if raw_width(inst.name()).is_none() {
                return false;
            }
        }
        Fields::Image { .. } => {}
        _ => return false,
    }
    let values = address_values(inst);
    values.iter().any(|v| !uniform.contains(v))
}

/// Whether the descriptor at a buffer `site` falls in a used-resource entry:
/// `false` means its source cannot be tied to a root or table entry, the
/// `descriptor-not-root` family. A built descriptor with a layout entry is
/// always a root the emitter scales itself.
fn descriptor_not_root(x: &Parts<'_>, site: Site) -> bool {
    let Some(source) = x
        .res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)
        .map(|d| &d.source)
    else {
        return true;
    };
    match source {
        Source::Built { address, .. } if address.param < x.native.layout.len() => false,
        _ => descriptor_used(x, source).is_none(),
    }
}

/// What a program's memory accesses are, and which of the three memory
/// classes the two-slot model proves exact for it.
struct Memory {
    /// Whether every atomic is a commutative update with an unused result,
    /// all of the same operation.
    atomics_ok: bool,
    /// Whether every LDS access is exact for the two slots: lane-local, or a
    /// cross-lane shape whose write/read pairs the one-console-wave barrier
    /// placement separates.
    lds_ok: bool,
    /// Whether every per-lane memory read is exact: the program writes no
    /// memory at all, or every write (and every admitted atomic) is proven
    /// disjoint from every read.
    loads_ok: bool,
    /// The load and write sites, for the refused-read diagnostic.
    loads: Vec<Site>,
    writes: Vec<Site>,
}

impl Memory {
    /// The memory classes of `x`. `count`: record every refused read family in
    /// [`READ_FAMILY_COUNTS`]. The gate passes `true` once per program; the
    /// diagnostic helpers pass `false`, so a program's refusals are counted
    /// once, not once per census.
    fn of(x: &Parts<'_>, count: bool) -> Self {
        let p = x.p;
        let mut writes = Vec::new();
        let mut loads = Vec::new();
        let mut atomics = Vec::new();
        let mut lds = Vec::new();
        let mut permutes = false;
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                let site = (b, i);
                match &inst.fields {
                    Fields::Ds { .. } => {
                        if name.starts_with("ds_swizzle") || name.contains("permute") {
                            permutes = true;
                        } else {
                            lds.push(site);
                            if !name.starts_with("ds_read") {
                                writes.push(site);
                            }
                        }
                    }
                    Fields::Buffer { .. } | Fields::Image { .. } => {
                        if name.contains("atomic") {
                            atomics.push(site);
                            writes.push(site);
                        } else if name.contains("store") {
                            writes.push(site);
                        } else {
                            // A load, a sample, a gather, a ray query.
                            loads.push(site);
                        }
                    }
                    Fields::Flat { .. } => {
                        if name.contains("store") || name.contains("atomic") {
                            writes.push(site);
                        } else if name.contains("load") {
                            loads.push(site);
                        }
                    }
                    Fields::Smem { .. } => {
                        // A scalar store or atomic writes memory; a scalar
                        // load is not per-lane (it keeps [`INDEX`]).
                        if name.contains("store") || name.contains("atomic") {
                            writes.push(site);
                        }
                    }
                    _ => {}
                }
            }
        }
        let write_free = writes.is_empty();
        // The address proofs need the forms; a write-free program's loads
        // need no form at all.
        let needs_forms = !permutes && (!lds.is_empty() || (!write_free && !loads.is_empty()));
        let uniform = if needs_forms {
            super::halves::lane_uniform(x)
        } else {
            HashSet::new()
        };
        let lds_ok = !permutes && Self::lds_exact(x, &lds, &uniform);
        let atomics_ok = Self::atomics_commute(x, &atomics);
        // A read may be admitted beside an atomic when every atomic's own
        // update window is proven disjoint from it (Cycle 64), and beside a
        // write whose base and form agree but whose constant window differs.
        // Both are the same address-disjointness proof, so an unproven
        // atomic or write still refuses the read. Every refused read is
        // counted, not only the first: the gate's histogram ranks them all.
        let mut loads_ok = true;
        if !write_free {
            for &site in &loads {
                if let Some(reason) = Self::read_refusal(x, site, &writes, &uniform) {
                    // A read the address proof cannot place is still one
                    // console instruction when every pass issues it at its own
                    // console lane through a slot-invariant descriptor
                    // ([`slot_local_read`]).
                    if reason == ReadRefusal::ReadFormUnproven
                        && slot_local_read(x, site, &uniform)
                    {
                        continue;
                    }
                    loads_ok = false;
                    if count {
                        count_read_refusal(reason);
                    }
                }
            }
        }
        Self {
            atomics_ok,
            lds_ok,
            loads_ok,
            loads,
            writes,
        }
    }

    /// Every `ds_*` is a plain one-address dword access of a proven width:
    /// `b32`/`b64`/`b96`/`b128`, with a VGPR address and no GDS.
    fn lds_plain(x: &Parts<'_>, lds: &[Site]) -> bool {
        lds.iter().all(|&(b, i)| {
            let inst = &x.p.blocks[b].insts[i];
            lds_width(inst.name()).is_some()
                && matches!(
                    inst.fields,
                    Fields::Ds {
                        addr: Some(Operand::Vector { .. }),
                        gds: false,
                        ..
                    }
                )
        })
    }

    /// Where the two slots' LDS sharing is exact.
    ///
    /// Lane-local is exact with no barrier: each lane touches dwords no other
    /// lane and no other slot touches ([`Memory::lds_lane_local`]).
    ///
    /// A cross-lane shape is exact when the group is **one console wave** and
    /// [`barriers::split_wave_barriers`] proves a barrier placement for every
    /// write/read pair: the emitter evaluates each slot's address with that
    /// slot's console lane, so the addresses are the console's; the barrier is
    /// emitted wave-scoped (`simdgroup_barrier(mem_threadgroup)`) at the same
    /// program point of both slot passes, restoring the console's lockstep
    /// order inside the host wave. `split_wave_barriers` returning `None` (a
    /// read of another lane's write in a block it cannot prove every lane
    /// runs) keeps the named refusal. A group of several console waves has one
    /// such placement per wave and is not group-uniform, so it keeps [`LDS`].
    fn lds_exact(x: &Parts<'_>, lds: &[Site], uniform: &HashSet<Value>) -> bool {
        if lds.is_empty() {
            return true;
        }
        if !Self::lds_plain(x, lds) {
            return false;
        }
        if Self::lds_lane_local(x, lds, uniform) {
            return true;
        }
        let Some(cs) = (match &x.native.io {
            StageIo::Cs(cs) => Some(cs),
            _ => None,
        }) else {
            return false;
        };
        // One whole console wave, with its own LDS allocated: the one-wave
        // placement proof is group-uniform and `Lower::new` computes the same
        // set for the emitter.
        if cs.threads.iter().product::<u32>() != CONSOLE_WAVE || cs.lds_bytes() == 0 {
            return false;
        }
        super::barriers::split_wave_barriers(x.p, x.st, uniform).is_some()
    }

    /// Every `ds_*` is lane-local: one per-wave base, one stride, and each
    /// access's bytes inside its lane's own `stride`-byte window.
    fn lds_lane_local(x: &Parts<'_>, lds: &[Site], uniform: &HashSet<Value>) -> bool {
        if lds.is_empty() {
            return true;
        }
        let p = x.p;
        let mut forms = Forms::new(x, uniform);
        let mut shape: Option<(Option<Value>, Lane, i64)> = None;
        for &(b, i) in lds {
            let inst = &p.blocks[b].insts[i];
            let Some(width) = lds_width(inst.name()) else {
                return false;
            };
            let Fields::Ds {
                addr: Some(Operand::Vector { reg, .. }),
                offset0,
                offset1,
                gds: false,
                ..
            } = &inst.fields
            else {
                return false;
            };
            let Some(value) = inst.read(Reg::V(*reg)) else {
                return false;
            };
            let Some(form) = forms.form(value) else {
                return false;
            };
            let Some(lane) = form.lane else {
                return false;
            };
            // The instruction's own byte offset is part of the address.
            let offset = i64::from(u32::from(*offset0) | u32::from(*offset1) << 8);
            if form.window(offset, width).is_none() {
                return false;
            }
            match shape {
                None => shape = Some((form.uniform, lane, form.stride)),
                Some((u, l, s)) if u == form.uniform && l == lane && s == form.stride => {}
                // Two bases or two strides: neither lane's window is known.
                Some(_) => return false,
            }
        }
        true
    }

    /// Every atomic is a commutative, associative update with an unused
    /// result, and all of them are the same operation.
    fn atomics_commute(x: &Parts<'_>, atomics: &[Site]) -> bool {
        let p = x.p;
        let mut op: Option<&'static str> = None;
        for &(b, i) in atomics {
            let inst = &p.blocks[b].insts[i];
            let Some(kind) = commutative_atomic(inst.name()) else {
                return false;
            };
            // The hardware returns the old value only with GLC, and these
            // write no SCC: a written result would make the pass order
            // observable.
            let glc = match &inst.fields {
                Fields::Buffer { cache, lds, tfe, .. } if !*lds && !*tfe => cache.glc,
                Fields::Flat { cache, .. } => cache.glc,
                _ => return false,
            };
            if glc
                || inst
                    .writes
                    .iter()
                    .any(|w| matches!(w.0, Reg::V(_) | Reg::Scc))
            {
                return false;
            }
            match op {
                None => op = Some(kind),
                Some(o) if o == kind => {}
                // Two different operations on one address do not commute
                // (`and` then `or` is not `or` then `and`).
                Some(_) => return false,
            }
        }
        true
    }

    /// Whether every write is proven not to touch the bytes `site` reads.
    fn read_disjoint(
        x: &Parts<'_>,
        site: Site,
        writes: &[Site],
        uniform: &HashSet<Value>,
    ) -> bool {
        match Self::read_refusal(x, site, writes, uniform) {
            None => true,
            Some(ReadRefusal::ReadFormUnproven) => slot_local_read(x, site, uniform),
            Some(_) => false,
        }
    }

    /// Why a read's byte window is not proven disjoint from every write and
    /// every admitted atomic, or `None` when it is. One family names the first
    /// shape that stopped the proof, so the live diagnostic can count it.
    fn read_refusal(
        x: &Parts<'_>,
        site: Site,
        writes: &[Site],
        uniform: &HashSet<Value>,
    ) -> Option<ReadRefusal> {
        let p = x.p;
        let inst = &p.blocks[site.0].insts[site.1];
        if raw_space(inst.name()).is_some() {
            return Self::raw_read_refusal(x, site, writes, uniform);
        }
        let Some(load) = buffer_access(x, site, true, uniform) else {
            return Some(Self::buffer_read_form_refusal(x, site));
        };
        let Some(window) = load.form.window(load.imm, load.bytes) else {
            return Some(ReadRefusal::WindowUnproven);
        };
        for &(b, i) in writes {
            let write = &p.blocks[b].insts[i];
            // LDS is another memory space: an LDS write cannot change what a
            // buffer read sees.
            if matches!(write.fields, Fields::Ds { .. }) {
                continue;
            }
            if write.name().contains("atomic") {
                // A read beside an atomic is exact only when the atomic's own
                // update window is provably disjoint: same descriptor, same
                // base and form, non-overlapping bytes. Anything unproven
                // keeps the read refused.
                let Some(atom) = buffer_atomic_access(x, (b, i), uniform) else {
                    return Some(ReadRefusal::ReadWithAtomic);
                };
                if atom.source != load.source || !atom.form.same_base(load.form) {
                    return Some(ReadRefusal::ReadWithAtomic);
                }
                let Some(atom_window) = atom.form.window(atom.imm, atom.bytes) else {
                    return Some(ReadRefusal::ReadWithAtomic);
                };
                if window.0 < atom_window.1 && atom_window.0 < window.1 {
                    return Some(ReadRefusal::ReadWithAtomic);
                }
                continue;
            }
            let Some(store) = buffer_access(x, (b, i), false, uniform) else {
                return Some(Self::buffer_write_form_refusal(x, (b, i)));
            };
            if store.source != load.source || store.form.uniform != load.form.uniform {
                return Some(ReadRefusal::WriteBaseDiffers);
            }
            if !store.form.same_base(load.form) {
                return Some(ReadRefusal::TwoReadsDiffer);
            }
            let Some(store_window) = store.form.window(store.imm, store.bytes) else {
                return Some(ReadRefusal::WindowUnproven);
            };
            if window.0 < store_window.1 && store_window.0 < window.1 {
                return Some(ReadRefusal::WindowOverlaps);
            }
        }
        None
    }

    /// Why a buffer read's own address form is not the proof's, naming the
    /// `idxen` scale and missing root/table entry cases separately.
    fn buffer_read_form_refusal(x: &Parts<'_>, site: Site) -> ReadRefusal {
        let inst = &x.p.blocks[site.0].insts[site.1];
        if matches!(&inst.fields, Fields::Buffer { idxen: true, .. })
            && buffer_scale(x, site).is_none()
        {
            if descriptor_not_root(x, site) {
                return ReadRefusal::DescriptorNotRoot;
            }
            return ReadRefusal::IdxenScaleUnknown;
        }
        ReadRefusal::ReadFormUnproven
    }

    /// Why a buffer write's own address form is not the proof's.
    fn buffer_write_form_refusal(x: &Parts<'_>, site: Site) -> ReadRefusal {
        if descriptor_not_root(x, site) {
            ReadRefusal::DescriptorNotRoot
        } else {
            ReadRefusal::WriteFormUnproven
        }
    }

    /// Why a raw `global`/`flat`/`scratch` read is not proven disjoint from
    /// every write: a write in another space, on another base, a form whose
    /// window differs, or an atomic whose update window the proof cannot
    /// place.
    fn raw_read_refusal(
        x: &Parts<'_>,
        site: Site,
        writes: &[Site],
        uniform: &HashSet<Value>,
    ) -> Option<ReadRefusal> {
        let p = x.p;
        let Some(read) = raw_access(x, site, true, uniform) else {
            return Some(ReadRefusal::ReadFormUnproven);
        };
        let Some(window) = read.form.window(read.imm, read.bytes) else {
            return Some(ReadRefusal::WindowUnproven);
        };
        for &(b, i) in writes {
            let write = &p.blocks[b].insts[i];
            if matches!(write.fields, Fields::Ds { .. }) {
                continue;
            }
            if write.name().contains("atomic") {
                let Some(atom) = raw_atomic_access(x, (b, i), uniform) else {
                    return Some(ReadRefusal::ReadWithAtomic);
                };
                if atom.space != read.space
                    || atom.base != read.base
                    || !atom.form.same_base(read.form)
                {
                    return Some(ReadRefusal::ReadWithAtomic);
                }
                let Some(atom_window) = atom.form.window(atom.imm, atom.bytes) else {
                    return Some(ReadRefusal::ReadWithAtomic);
                };
                if window.0 < atom_window.1 && atom_window.0 < window.1 {
                    return Some(ReadRefusal::ReadWithAtomic);
                }
                continue;
            }
            let Some(store) = raw_access(x, (b, i), false, uniform) else {
                return Some(ReadRefusal::WriteFormUnproven);
            };
            if store.space != read.space {
                return Some(ReadRefusal::SpaceMismatch);
            }
            if store.base != read.base || store.form.uniform != read.form.uniform {
                return Some(ReadRefusal::WriteBaseDiffers);
            }
            if !store.form.same_base(read.form) {
                return Some(ReadRefusal::TwoReadsDiffer);
            }
            let Some(store_window) = store.form.window(store.imm, store.bytes) else {
                return Some(ReadRefusal::WindowUnproven);
            };
            if window.0 < store_window.1 && store_window.0 < window.1 {
                return Some(ReadRefusal::WindowOverlaps);
            }
        }
        None
    }
}

/// The read family a refused per-lane read belongs to: the instruction and
/// address shape whose proof the two-slot gate could not complete. This is
/// the diagnostic the memory census prints, one bounded line per distinct
/// shape (no title input).
#[cfg(test)]
fn read_family(x: &Parts<'_>, site: Site) -> &'static str {
    let inst = &x.p.blocks[site.0].insts[site.1];
    let name = inst.name();
    match &inst.fields {
        Fields::Buffer { idxen, .. } => {
            if *idxen {
                if buffer_scale(x, site).is_some() {
                    "buffer_load/idxen-constant"
                } else {
                    "buffer_load/idxen-unknown"
                }
            } else if matches!(&inst.fields, Fields::Buffer { offen: true, .. }) {
                "buffer_load/offen"
            } else {
                "buffer_load/other"
            }
        }
        Fields::Image { .. } => "image_load",
        _ if name.starts_with("global_load") => "global_load",
        _ if name.starts_with("flat_load") => "flat_load",
        _ if name.starts_with("scratch_load") => "scratch_load",
        _ => "other_read",
    }
}

/// Count the read families of `x` whose address proof failed, for the
/// refusal diagnostic: one entry per distinct family, in first-seen order.
#[cfg(test)]
pub(super) fn refused_read_families(x: &Parts<'_>) -> Vec<(&'static str, usize)> {
    let mem = Memory::of(x, false);
    let uniform = super::halves::lane_uniform(x);
    let mut out: Vec<(&'static str, usize)> = Vec::new();
    for &site in &mem.loads {
        if Memory::read_disjoint(x, site, &mem.writes, &uniform) {
            continue;
        }
        let family = read_family(x, site);
        match out.iter_mut().find(|(name, _)| *name == family) {
            Some((_, count)) => *count += 1,
            None => out.push((family, 1)),
        }
    }
    out
}

/// The refused byte-window families of `x`, one count per distinct shape in
/// first-seen order: the live diagnostic's table. Unlike
/// [`refused_read_families`] this names *why* the address proof stopped
/// (`read-with-atomic`, `write-form-unproven`, ...), not the read instruction.
pub(super) fn refused_read_reasons(x: &Parts<'_>) -> Vec<(&'static str, usize)> {
    let mem = Memory::of(x, false);
    if mem.loads.is_empty() {
        return Vec::new();
    }
    let uniform = super::halves::lane_uniform(x);
    let mut out: Vec<(&'static str, usize)> = Vec::new();
    for &site in &mem.loads {
        let Some(reason) = Memory::read_refusal(x, site, &mem.writes, &uniform) else {
            continue;
        };
        if reason == ReadRefusal::ReadFormUnproven && slot_local_read(x, site, &uniform) {
            continue;
        }
        let name = reason.name();
        match out.iter_mut().find(|(n, _)| *n == name) {
            Some((_, count)) => *count += 1,
            None => out.push((name, 1)),
        }
    }
    out
}

/// The live refused-read diagnostic: one bounded line for each distinct family
/// the process meets, naming the shape and how many reads of that program it
/// explains. No payload bytes, addresses or title strings are printed. A shape
/// is emitted once per process so a boot's log stays bounded; later programs
/// with the same shape are silent.
pub(super) fn emit_refused_read_diagnostic(x: &Parts<'_>) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let reasons = refused_read_reasons(x);
    if reasons.is_empty() {
        return;
    }
    let mut seen = SEEN
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    for (family, reads) in reasons {
        if seen.insert(family) {
            eprintln!("victory-shader: two-slot refused read shape={family} reads={reads}");
        }
    }
}

/// Whether every `ds_*` in `x` is lane-local ([`Memory::lds_lane_local`]): a
/// program whose LDS the two slots share in no dword needs no wave fence, and
/// the halves placement (which compares exact access *places*, so a write at
/// offset 0 and a read at offset 4 of the same lane's window look different)
/// must not add one.
pub(super) fn lds_is_lane_local(x: &Parts<'_>) -> bool {
    let mut lds = Vec::new();
    for (b, block) in x.p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if matches!(inst.fields, Fields::Ds { .. }) {
                let name = inst.name();
                if name.starts_with("ds_swizzle") || name.contains("permute") {
                    return false;
                }
                lds.push((b, i));
            }
        }
    }
    let uniform = super::halves::lane_uniform(x);
    Memory::lds_lane_local(x, &lds, &uniform)
}

impl Lower<'_> {
    /// Whether an instruction's value is the same for both slots, so it is
    /// emitted once and shared: work that writes no VGPR and reads none is
    /// scalar (constants, user data, a mask's popcount as a whole number), and
    /// its result does not depend on the console lane.
    pub(super) fn slot_invariant(inst: &Inst) -> bool {
        inst.writes.iter().all(|w| !matches!(w.0, Reg::V(_)))
            && inst.reads.iter().all(|r| !matches!(r.0, Reg::V(_)))
    }

    /// Whether a shader is lowered as two slots: a wave64 compute program on a
    /// host whose waves are 32 lanes, chosen for the shader by
    /// [`Options::wave64_two_slot`](super::super::Options).
    pub(super) fn two_slot_wanted(x: &Parts, needs_wave: bool) -> bool {
        needs_wave && x.native.wave64 && x.host_wave32 && x.two_slot
    }

    /// Why the two-slot lowering cannot take a program, or `None` when it can.
    /// The reasons are the module notes' named refusals.
    pub(super) fn two_slot_refusal(x: &Parts) -> Option<Why> {
        let p = x.p;
        // A group of several console waves, or one that is not a whole wave.
        let threads = match &x.native.io {
            StageIo::Cs(cs) => cs.threads.iter().product::<u32>(),
            _ => return Some(CONTROL),
        };
        if threads < MIN_THREADS || threads % CONSOLE_WAVE != 0 {
            return Some(MULTI_WAVE);
        }
        // An indirect jump has no structured form to lay out per slot.
        if p.blocks
            .iter()
            .any(|b| matches!(b.exit, Exit::Indirect))
        {
            return Some(CONTROL);
        }
        // The memory classes: which of LDS, atomics and per-lane reads the
        // program's own shape proves exact for the two passes. This is the one
        // census per program: it fills the process-global read-family
        // histogram.
        let mem = Memory::of(x, true);
        for block in &p.blocks {
            for inst in &block.insts {
                let name = inst.name();
                if matches!(inst.fields, Fields::Ds { .. }) {
                    if name.starts_with("ds_swizzle") || name.contains("permute") {
                        return Some(PERMUTE);
                    }
                    if !mem.lds_ok {
                        return Some(LDS);
                    }
                }
                if name.contains("atomic") && !mem.atomics_ok {
                    return Some(ATOMIC);
                }
                if name == "v_writelane_b32" {
                    return Some(WRITE_LANE);
                }
                if name == "v_readlane_b32"
                    && !matches!(
                        inst.fields,
                        Fields::Valu(ref v)
                            if matches!(
                                v.src.get(1),
                                Some(Operand::Const(_) | Operand::Literal(_))
                            )
                    )
                {
                    // A lane number in a VGPR is a per-lane permutation.
                    return Some(LANE_INDEX);
                }
                if per_lane_read(inst) && !mem.loads_ok {
                    // Name the exact shape once per process before refusing:
                    // this is the live census a later boot reads.
                    emit_refused_read_diagnostic(x);
                    return Some(LOAD);
                }
                // A scalar load (a descriptor or its address) that reads a VGPR
                // is a per-lane index: the two slots would need two handles,
                // which the entry-block handle cache does not make.
                if matches!(inst.fields, Fields::Smem { .. })
                    && inst.reads.iter().any(|r| matches!(r.0, Reg::V(_)))
                {
                    return Some(INDEX);
                }
            }
        }
        if !lds_fits(lds_dwords(x), threads) {
            return Some(NO_STAGE);
        }
        None
    }

    /// A wave-scoped barrier with a threadgroup memory fence,
    /// `simdgroup_barrier(mem_threadgroup)` (DXIL `dx.op.barrier(4 | 8)`):
    /// mode 4 is a group (wave) sync, mode 8 the threadgroup memory fence.
    ///
    /// The two-slot lowering uses this for an LDS write/read pair the console
    /// ordered by lockstep: it is legal in every block of a program, unlike the
    /// threadgroup barrier the halves transport places, because a multi-wave
    /// group's console waves need not reach a loop the same number of times.
    pub(super) fn simdgroup_barrier(&mut self) {
        let mode = self.s.m.i32(4 | 8);
        let void = self.s.t.void;
        self.s
            .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// This lane's console index in its wave, for the slot being lowered: the
    /// host lane for slot 0, `+32` for slot 1.
    pub(super) fn slot_lane(&mut self) -> V {
        let base = self.lane_index();
        if !self.slot1 {
            return base;
        }
        let c = self.cur;
        let k = self.s.m.i32(SLOT_LANES);
        self.s.m.bin(c, Bin::Add, base, k)
    }

    /// Both dwords of the console wave's ballot of the two slots' predicates,
    /// `bit0` for slot 0 and `bit1` for slot 1, in the one host wave: dword 0
    /// is slot 0's ballot, dword 1 slot 1's. No exchange.
    pub(super) fn two_slot_ballot(&mut self, bit0: V, bit1: V) -> (V, V) {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        #[cfg(test)]
        {
            self.two_slot_ops[0] += 2;
        }
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b0 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit0]);
        let b1 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit1]);
        (self.s.m.extract(c, b0, 0), self.s.m.extract(c, b1, 0))
    }

    /// The console wave's reduction of `x0`/`x1` (slot 0/1 values, the
    /// identity already selected into inactive lanes) by `op`: each slot's
    /// host reduction, combined in-register. Wave-uniform in every lane.
    pub(super) fn two_slot_reduce(&mut self, op: super::super::wave::Op, x0: V, x1: V) -> V {
        use super::super::wave::Op;
        let c = self.cur;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (a0, a1) = if float {
            (self.as_float(x0), self.as_float(x1))
        } else {
            (x0, x1)
        };
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        let own = |l: &mut Self, a: V| {
            l.s.flags |= flags::WAVE_OPS;
            #[cfg(test)]
            {
                l.two_slot_ops[2] += 1;
            }
            match op {
                Op::Or | Op::And | Op::Xor => {
                    let k = l.s.m.i8(match op {
                        Op::And => 0,
                        Op::Or => 1,
                        _ => 2,
                    });
                    l.s.op(c, "waveActiveBit.i32", Attr::NoUnwind, l.s.t.i32, 120, &[a, k])
                }
                Op::AddH => {
                    // The 16-bit form is refused with the barrier transport
                    // (`halves::REDUCTION_ACROSS`); the two-slot caller must
                    // not reach here.
                    unreachable!("a 16-bit wave reduction in two slots")
                }
                _ => {
                    let (code, unsigned) = match op {
                        Op::AddU => (0, 1),
                        Op::AddF => (0, 0),
                        Op::MinU => (2, 1),
                        Op::MaxU => (3, 1),
                        Op::MinI | Op::MinF => (2, 0),
                        _ => (3, 0),
                    };
                    let (k, u) = (l.s.m.i8(code), l.s.m.i8(unsigned));
                    l.s.op(
                        c,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[a, k, u],
                    )
                }
            }
        };
        let (r0, r1) = (own(self, a0), own(self, a1));
        let combine = |l: &mut Self, a: V, b: V| match op {
            Op::AddU | Op::AddF => l.s.m.bin(c, Bin::Add, a, b),
            Op::Or => l.s.m.bin(c, Bin::Or, a, b),
            Op::And => l.s.m.bin(c, Bin::And, a, b),
            Op::Xor => l.s.m.bin(c, Bin::Xor, a, b),
            Op::MinU => {
                let t = l.s.m.cmp(c, pred::IULT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MaxU => {
                let t = l.s.m.cmp(c, pred::IUGT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MinI => {
                let t = l.s.m.cmp(c, pred::SLT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MaxI => {
                let t = l.s.m.cmp(c, pred::SGT, a, b);
                l.s.m.select(c, t, a, b)
            }
            Op::MinF => l.binary(36, a, b),
            Op::MaxF => l.binary(35, a, b),
            Op::AddH => unreachable!(),
        };
        let r = combine(self, r0, r1);
        if float { self.as_int(r) } else { r }
    }

    /// The console wave's first active lane's value: slot 0's first active
    /// lane when it has one, slot 1's otherwise. `active0`/`active1` are the
    /// slots' predicates. Wave-uniform.
    pub(super) fn two_slot_first(&mut self, x0: V, x1: V, active0: V, active1: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        #[cfg(test)]
        {
            self.two_slot_ops[1] += 1;
        }
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b0 = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[active0]);
        let low = self.s.m.extract(c, b0, 0);
        let zero = self.s.m.i32(0);
        let any0 = self.s.m.cmp(c, pred::NE, low, zero);
        let f0 = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x0]);
        let f1 = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x1]);
        let _ = active1;
        self.s.m.select(c, any0, f0, f1)
    }

    /// Console lane `lane`'s value of the two slots: `x0` for lanes `0..32`,
    /// `x1` for `32..64`, read with `waveReadLaneAt` at `lane & 31`.
    pub(super) fn two_slot_read_lane(&mut self, x0: V, x1: V, lane: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        let thirty_one = self.s.m.i32(SLOT_LANES - 1);
        let five = self.s.m.i32(5);
        // A constant console lane picks its slot here: one host read.
        if let Some(k) = self.s.m.int_value(lane).filter(|&k| (0..CONSOLE_WAVE as i64).contains(&k))
        {
            let k = k as u32;
            let (x, index) = if k < SLOT_LANES {
                (x0, self.s.m.i32(k))
            } else {
                (x1, self.s.m.i32(k & (SLOT_LANES - 1)))
            };
            #[cfg(test)]
            {
                self.two_slot_ops[3] += 1;
            }
            return self.s.op(
                c,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                117,
                &[x, index],
            );
        }
        let index = self.s.m.bin(c, Bin::And, lane, thirty_one);
        let slot = self.s.m.bin(c, Bin::LShr, lane, five);
        #[cfg(test)]
        {
            self.two_slot_ops[3] += 2;
        }
        let r0 = self.s.op(
            c,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x0, index],
        );
        let r1 = self.s.op(
            c,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x1, index],
        );
        let one = self.s.m.i32(1);
        let upper = self.s.m.cmp(c, pred::UGE, slot, one);
        self.s.m.select(c, upper, r1, r0)
    }

    // ---- structured control flow, per slot -------------------------------

    /// The per-slot value of a join phi whose block is not a loop header.
    ///
    /// Every block of a two-slot program is executed by every host lane (the
    /// host control flow only follows loops, which move all lanes together),
    /// and each slot's register writes in a block are guarded by that slot's
    /// reach: a slot that did not take an arm keeps the value it entered the
    /// arm with. Both arms' resulting values are therefore live at the join,
    /// and the console phi is the select of them by the per-slot edge
    /// conditions.
    pub(super) fn join_phi(&mut self, b: usize, i: usize) -> Result<(Val, Val), Why> {
        let p = self.x.p;
        let phi = &p.blocks[b].phis[i];
        let bit = phi.reg == Reg::Scc;
        let mut xs: [Vec<(Option<V>, V)>; 2] = [Vec::new(), Vec::new()];
        for (n, &q) in p.blocks[b].preds.iter().enumerate() {
            if self.tail[q].is_none() {
                continue;
            }
            let arg = phi.args[n];
            let cond = self
                .edge_cond
                .get(&(q, b))
                .copied()
                .unwrap_or([None, None]);
            for (slot, xs) in xs.iter_mut().enumerate() {
                let val = if slot == 0 {
                    self.vals.get(&arg).copied()
                } else {
                    self.vals1.get(&arg).copied()
                };
                let x = match val {
                    Some(Val::I32(x)) if !bit => x,
                    Some(Val::Bit(x)) if bit => x,
                    Some(Val::Missing(w)) => return Err(w),
                    Some(_) => return Err("a join of mismatched values"),
                    None => return Err("a value defined after its use"),
                };
                xs.push((cond[slot], x));
            }
        }
        let fold = |l: &mut Self, xs: &[(Option<V>, V)]| {
            let mut it = xs.iter();
            let Some(&(_, first)) = it.next() else {
                return if bit { l.s.m.bool(false) } else { l.s.m.i32(0) };
            };
            let mut acc = first;
            for &(c, x) in it {
                acc = match c {
                    Some(c) => l.s.m.select(l.cur, c, x, acc),
                    None => x,
                };
            }
            acc
        };
        let (x0, x1) = (fold(self, &xs[0]), fold(self, &xs[1]));
        Ok(if bit {
            (Val::Bit(x0), Val::Bit(x1))
        } else {
            (Val::I32(x0), Val::I32(x1))
        })
    }

    /// The per-slot lane bit of a lane-mask phi at a non-loop join, the same
    /// selects [`Lower::join_phi`] makes for a data phi.
    pub(super) fn two_slot_mask_merge(
        &mut self,
        id: Value,
        at: usize,
        slot1: bool,
    ) -> Result<V, Why> {
        let &(b, i) = self.phi_at.get(&id).ok_or(MASK_JOIN)?;
        let p = self.x.p;
        let phi = &p.blocks[b].phis[i];
        let mut acc: Option<V> = None;
        for (n, &q) in p.blocks[b].preds.iter().enumerate() {
            if self.tail[q].is_none() {
                continue;
            }
            let arg = phi.args[n];
            let m = self.x.st.masks.get(&arg).copied().ok_or(MASK_JOIN)?;
            let bit = self.boolean_slot(m, at, slot1)?;
            let cond = self
                .edge_cond
                .get(&(q, b))
                .copied()
                .unwrap_or([None, None])[usize::from(slot1)];
            acc = Some(match (acc, cond) {
                (None, _) => bit,
                (Some(prev), Some(c)) => self.s.m.select(at, c, bit, prev),
                (Some(_), None) => bit,
            });
        }
        acc.ok_or(MASK_JOIN)
    }

    /// The host condition of a loop edge: whether either slot continues. A
    /// slot outside the loop contributes nothing.
    fn two_slot_union(&mut self, c0: V, c1: V) -> V {
        let c = self.cur;
        let a0 = match self.slot_active[0] {
            Some(a) => self.s.m.bin(c, Bin::And, a, c0),
            None => c0,
        };
        let a1 = match self.slot_active[1] {
            Some(a) => self.s.m.bin(c, Bin::And, a, c1),
            None => c1,
        };
        self.s.m.bin(c, Bin::Or, a0, a1)
    }

    /// Whether any host lane holds `bit`: the wave-uniform condition a loop
    /// takes, so every host lane walks the loop body together and the
    /// in-register ballots keep seeing all 64 console lanes.
    fn two_slot_wave_any(&mut self, bit: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let b = self
            .s
            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        let lo = self.s.m.extract(c, b, 0);
        let zero = self.s.m.i32(0);
        self.s.m.cmp(c, pred::NE, lo, zero)
    }

    /// Records the per-slot condition of the CFG edge `(from, to)`. `None`
    /// is an unconditional jump.
    pub(super) fn record_edge(&mut self, from: usize, to: usize, cond: [Option<V>; 2]) {
        self.edge_cond.insert((from, to), cond);
    }

    /// Whether `t` is a back edge of the loop header `t` from `b`.
    fn is_back(&self, b: usize, t: usize) -> bool {
        self.counters.contains_key(&t) && self.rpo[t] <= self.rpo[b]
    }

    /// Whether IR block `b` is inside the natural loop of `header`.
    fn in_loop(&self, header: usize, b: usize) -> bool {
        b == header
            || (self.rpo[b] >= self.rpo[header] && self.reaches(b, header, header))
    }

    /// Whether `to` is reachable from `from` without passing through `avoid`.
    fn reaches(&self, from: usize, to: usize, avoid: usize) -> bool {
        let n = self.x.p.blocks.len();
        let mut seen = vec![false; n];
        let mut stack = vec![from];
        while let Some(x) = stack.pop() {
            if x == to {
                return true;
            }
            if x == avoid || seen[x] {
                continue;
            }
            seen[x] = true;
            match self.x.st.exits[x] {
                LaneExit::Jump(t) => stack.push(t),
                LaneExit::Branch {
                    taken, not_taken, ..
                } => {
                    stack.push(taken);
                    stack.push(not_taken);
                }
                LaneExit::End | LaneExit::Indirect => {}
            }
        }
        false
    }

    /// The innermost loop (by reverse postorder) whose header is a real loop
    /// and whose natural loop contains `b` as a non-header block.
    pub(super) fn enclosing_loop(&self, b: usize) -> Option<usize> {
        self.loop_active
            .keys()
            .copied()
            .filter(|&h| h != b && self.in_loop(h, b))
            .max_by_key(|&h| self.rpo[h])
    }

    /// The innermost loop that `b` is in, the header included (a self-loop's
    /// body is its header).
    fn loop_of(&self, b: usize) -> Option<usize> {
        self.loop_active
            .keys()
            .copied()
            .filter(|&h| h == b || self.in_loop(h, b))
            .max_by_key(|&h| self.rpo[h])
    }

    /// The host successor of IR block `b` in the linear schedule: every block
    /// falls through to the next reverse-postorder block. A loop header the
    /// fall-through enters starts its iteration counter at 0 on that edge, so
    /// its counter phi has one incoming per host predecessor (the forward one
    /// here, the back ones in [`Lower::exit_two_slot`]).
    fn fall_through(&mut self, b: usize) -> Result<Term, Stop> {
        let n = self.rpo[b] + 1;
        if n >= self.order.len() {
            return Ok(Term::Ret);
        }
        let next = self.order[n];
        if self.counters.contains_key(&next) {
            self.enter_loop(b, next, self.cur);
        }
        // A loop header a forward edge enters starts each slot active in its
        // first iteration.
        if self.loop_active.contains_key(&next) {
            let entry = [
                self.slot_active[0].unwrap_or(self.s.m.bool(true)),
                self.slot_active[1].unwrap_or(self.s.m.bool(true)),
            ];
            if let Some(incoming) = self.loop_active_in.get_mut(&next) {
                incoming[0].push((entry[0], self.cur));
                incoming[1].push((entry[1], self.cur));
            }
        }
        Ok(Term::Br(self.block[next].expect("reachable")))
    }

    /// The terminator of IR block `b` for a two-slot program.
    ///
    /// A forward branch executes *both* arms for every host lane, each arm
    /// under its own slot's reach ([`Lower::join_phi`]); only the loop edges
    /// branch, on a wave-uniform "either slot continues" ([`Self::two_slot_wave_any`]),
    /// so the host wave never diverges and the in-register ballots see every
    /// console lane. A lane whose slot leaves the loop is masked by its reach
    /// in the body, and keeps its phi values.
    pub(super) fn exit_two_slot(&mut self, b: usize, offset: usize) -> Result<(), Stop> {
        let term = match self.x.st.exits[b] {
            LaneExit::Jump(t) => {
                self.record_edge(b, t, [None, None]);
                if self.is_back(b, t) {
                    // The latch is the header's host predecessor: record the
                    // slot's continue condition on this edge.
                    if let Some(cont) = self.loop_continue.remove(&t) {
                        if let Some(incoming) = self.loop_active_in.get_mut(&t) {
                            incoming[0].push((cont[0], self.cur));
                            incoming[1].push((cont[1], self.cur));
                        }
                    }
                    let ok = self.count_iteration(t, pred::IULT);
                    let abort = self.abort_block();
                    Term::CondBr(ok, self.block[t].expect("reachable"), abort)
                } else {
                    self.fall_through(b)?
                }
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                let header = self.counters.contains_key(&b);
                let c0 = self
                    .boolean_slot(when, self.cur, false)
                    .map_err(|w| unsupported(offset, w))?;
                let c1 = self
                    .boolean_slot(when, self.cur, true)
                    .map_err(|w| unsupported(offset, w))?;
                let (n0, n1) = {
                    let t = self.s.m.bool(true);
                    (
                        self.s.m.bin(self.cur, Bin::Xor, c0, t),
                        self.s.m.bin(self.cur, Bin::Xor, c1, t),
                    )
                };
                self.record_edge(b, taken, [Some(c0), Some(c1)]);
                self.record_edge(b, not_taken, [Some(n0), Some(n1)]);
                let body_choice = if header {
                    match (self.in_loop(b, taken), self.in_loop(b, not_taken)) {
                        (true, false) => Some((taken, not_taken, true)),
                        (false, true) => Some((not_taken, taken, false)),
                        _ => return Err(unsupported(offset, LOOP_LAYOUT)),
                    }
                } else if self.is_back(b, taken) {
                    Some((taken, not_taken, true))
                } else if self.is_back(b, not_taken) {
                    Some((not_taken, taken, false))
                } else {
                    None
                };
                if let Some((body, other, body_taken)) = body_choice {
                    let (cont0, cont1) = if body_taken { (c0, c1) } else { (n0, n1) };
                    // The slot's own continue condition becomes its activity in
                    // the next iteration of the loop it takes. A self-loop's
                    // branch is the back edge; a loop with a latch records it
                    // when the latch jumps back (the header's real host
                    // predecessor).
                    if let Some(h) = self.loop_of(body) {
                        if self.is_back(b, body) {
                            let latch = self.cur;
                            if let Some(incoming) = self.loop_active_in.get_mut(&h) {
                                incoming[0].push((cont0, latch));
                                incoming[1].push((cont1, latch));
                            }
                        } else {
                            self.loop_continue.insert(h, [cont0, cont1]);
                        }
                    }
                    let u = self.two_slot_union(cont0, cont1);
                    let u = self.two_slot_wave_any(u);
                    let cond = if self.is_back(b, body) {
                        let ok = self.count_iteration(body, pred::IULT);
                        self.s.m.bin(self.cur, Bin::And, u, ok)
                    } else {
                        u
                    };
                    Term::CondBr(
                        cond,
                        self.block[body].expect("reachable"),
                        self.block[other].expect("reachable"),
                    )
                } else {
                    self.fall_through(b)?
                }
            }
            LaneExit::End => {
                if self.rpo[b] + 1 == self.order.len() {
                    Term::Ret
                } else {
                    self.fall_through(b)?
                }
            }
            LaneExit::Indirect => return Err(unsupported(offset, "an indirect jump")),
        };
        self.s.m.terminate(self.cur, term);
        Ok(())
    }

    /// A whole-wave section's reduction or prefix, two slots
    /// ([`Lower::shape`]): the result is slot 0's value; slot 1's, when it
    /// differs (a prefix), is left in [`Lower::shape1`].
    pub(super) fn shape_two_slot(
        &mut self,
        op: super::super::wave::Op,
        src: Value,
        m: Bool,
        ident: u32,
        prefix: Option<bool>,
    ) -> Result<V, Why> {
        use super::super::wave::Op;
        let c = self.cur;
        let id = self.s.m.i32(ident);
        let on0 = self.boolean_slot(m, c, false)?;
        let on1 = self.boolean_slot(m, c, true)?;
        let x0 = self.i32_of_slot(src, false)?;
        let x1 = self.i32_of_slot(src, true)?;
        let a0 = self.s.m.select(c, on0, x0, id);
        let a1 = self.s.m.select(c, on1, x1, id);
        if prefix.is_none() {
            self.shape1 = None;
            return Ok(self.two_slot_reduce(op, a0, a1));
        }
        // A prefix is a sum (the only operation the console compiler builds
        // one for); slot 0's prefix is the host's, slot 1's adds slot 0's
        // total, because the console's order is all of slot 0 before slot 1.
        let inclusive = prefix.expect("a prefix");
        let float = matches!(op, Op::AddF);
        if !float && !matches!(op, Op::AddU) {
            return Err("a wave prefix of an operation other than a sum");
        }
        let (p0, p1) = if float {
            (self.as_float(a0), self.as_float(a1))
        } else {
            (a0, a1)
        };
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        self.s.flags |= flags::WAVE_OPS;
        let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
        let prefix_of = |l: &mut Self, a: V| {
            let r = l.s.op(
                c,
                &format!("wavePrefixOp.{sfx}"),
                Attr::NoUnwind,
                ty,
                121,
                &[a, k0, k1],
            );
            if inclusive {
                l.s.m.bin(c, Bin::Add, r, a)
            } else {
                r
            }
        };
        let r0 = prefix_of(self, p0);
        let r1 = prefix_of(self, p1);
        let total0 = self.two_slot_reduce(op, p0, p1);
        let slot1 = if float {
            let t = self.as_float(total0);
            let sum = self.s.m.bin(c, Bin::Add, t, r1);
            self.as_int(sum)
        } else {
            self.s.m.bin(c, Bin::Add, total0, r1)
        };
        self.shape1 = Some(slot1);
        Ok(if float { self.as_int(r0) } else { r0 })
    }
}

/// The program's own LDS dwords: what its `ds_*` accesses declare, from the
/// group's `lds_bytes` (`ComputeIo::lds_bytes`).
fn lds_dwords(x: &Parts) -> u32 {
    match &x.native.io {
        StageIo::Cs(cs) => cs.lds_bytes() / 4,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_WAVE, GROUP_SHARED_DWORDS, HOST_WAVE, SLOT_LANES, console_flat, console_lane,
        host_lane, host_threads, lds_fits, lds_slot_dword, slot_of, stage_dwords,
    };

    /// Console lane `L` lives in `(host lane L mod 32, slot L div 32)`, and the
    /// two maps are mutual inverses on all 64 lanes.
    #[test]
    fn a_console_lane_splits_into_host_lane_and_slot() {
        assert_eq!((HOST_WAVE, CONSOLE_WAVE, SLOT_LANES), (32, 64, 32));
        for lane in 0..CONSOLE_WAVE {
            let (h, s) = (host_lane(lane), slot_of(lane));
            assert_eq!(h, lane % 32, "lane {lane}");
            assert_eq!(s, lane / 32, "lane {lane}");
            assert!(h < HOST_WAVE && s < 2);
            assert_eq!(console_lane(h, s), lane, "inverse of lane {lane}");
        }
        // The two slots of host lane 7 are console lanes 7 and 39.
        assert_eq!((console_lane(7, 0), console_lane(7, 1)), (7, 39));
    }

    /// The flat id a host thread runs in each slot: one console wave is host
    /// id `h` and `h + 32`; a 128-thread group keeps its two waves (host ids
    /// 0..63), and console lane `64w + h + 32s` is host id `32w + h`, slot s.
    #[test]
    fn the_flat_id_follows_the_console_wave() {
        for h in 0..32 {
            assert_eq!((console_flat(h, 0), console_flat(h, 1)), (h, h + 32));
        }
        // 128 console threads: two host waves of 32 (host ids 0..63).
        assert_eq!(host_threads(128), 64);
        assert_eq!(console_flat(0, 0), 0);
        assert_eq!(console_flat(31, 1), 63);
        assert_eq!(console_flat(32, 0), 64, "host id 32 is wave 1 lane 0");
        assert_eq!(console_flat(32, 1), 96);
        assert_eq!(console_flat(63, 1), 127);
        for h in 0..64 {
            for s in 0..2 {
                let lane = console_flat(h, s);
                assert_eq!(host_lane(lane % 64), h % 32, "host {h} slot {s}");
                assert_eq!(slot_of(lane % 64), s, "host {h} slot {s}");
                assert_eq!(lane / 64, h / 32, "wave of host {h}");
            }
        }
    }

    /// Two slots need no staging, so the only threadgroup memory is the
    /// program's own LDS, bounded by 32 KiB exactly.
    #[test]
    fn the_two_slot_budget_is_the_program_lds_alone() {
        assert_eq!(stage_dwords(64), 0);
        assert_eq!(stage_dwords(1024), 0);
        assert_eq!(GROUP_SHARED_DWORDS, 8192);
        assert!(lds_fits(GROUP_SHARED_DWORDS, 64), "exactly full");
        assert!(!lds_fits(GROUP_SHARED_DWORDS + 1, 64));
        assert!(lds_fits(GROUP_SHARED_DWORDS, 1024), "no staging to spend");
        assert!(lds_fits(0, 1024));
    }

    /// A per-slot scratch dword is `stride` apart, so a thread's two slots
    /// never alias.
    #[test]
    fn two_slots_of_one_thread_do_not_alias() {
        for base in [0, 7, 1000] {
            assert_eq!(lds_slot_dword(base, 0, 1), base);
            assert_eq!(lds_slot_dword(base, 1, 1), base + 1);
            assert_ne!(
                lds_slot_dword(base, 0, 64),
                lds_slot_dword(base, 1, 64)
            );
        }
    }

    // ----- the emitted program: wave size, call counts, no barrier ---------

    use crate::emit::lower::{Parts, lower};
    use crate::emit::Options;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const PROLOGUE: [u32; 5] = [
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0A02,
        0xFA00_0040,
        0xBF8C_C07F,
    ];
    const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
    const S_ENDPGM: u32 = 0xBF81_0000;

    fn native(words: &[u32]) -> NativeProgram {
        let range = |kind, table_offset_dwords, dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Srv, 8, 4),
                range(ResourceType::Uav, 16, 4),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn lowered(words: &[u32]) -> super::Lowered {
        let n = native(words);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        lower(&Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        })
        .expect("the fixture lowers as two slots")
    }

    /// The 6-bit units LLVM's `vbr` writes `v` as.
    fn vbr6(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while v >= 32 {
            out.push((v & 31) as u8 | 32);
            v >>= 5;
        }
        out.push(v as u8);
        out
    }

    fn name_bits(name: &str) -> Vec<bool> {
        let mut bits = Vec::new();
        for b in name.bytes() {
            for unit in vbr6(u64::from(b)) {
                bits.extend((0..6).map(|k| unit >> k & 1 == 1));
            }
        }
        bits
    }

    /// How many times a function name appears in the bit stream.
    pub(super) fn calls(dxil: &[u8], name: &str) -> usize {
        let bits = name_bits(name);
        let stream: Vec<bool> = dxil
            .iter()
            .flat_map(|b| (0..8).map(move |k| (b >> k) & 1 == 1))
            .collect();
        let mut n = 0;
        let mut i = 0;
        while i + bits.len() <= stream.len() {
            if stream[i..i + bits.len()] == bits[..] {
                n += 1;
                i += bits.len();
            } else {
                i += 1;
            }
        }
        n
    }

    fn program(body: &[u32], stored: u8) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(V_LSHLREV_V16_5_V0);
        w.extend_from_slice(body);
        w.extend([0xE070_1000, 0x800A_0010 | (stored as u32) << 8]);
        w.push(S_ENDPGM);
        w
    }

    /// The mode declares a 32-lane host wave (the SIMD group size), never the
    /// console's 64, and stages nothing.
    #[test]
    fn the_two_slot_program_declares_a_32_lane_wave() {
        let words = program(&[0x7D88_00A8, 0xBE8C_106A, 0x7E02_020C], 1);
        let l = lowered(&words);
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert!(!calls(&l.dxil, "dx.op.barrier") > 0, "no barrier op");
    }

    /// A mask read is two in-register ballots.
    #[test]
    fn a_two_slot_mask_read_is_two_ballots() {
        let words = program(&[0x7D88_00A8, 0xBE8C_106A, 0x7E02_020C], 1);
        let l = lowered(&words);
        assert_eq!(l.two_slot_ops[0], 2, "one ballot per slot");
        assert_eq!(calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// A lane read is two host reads (one per slot) and a select.
    #[test]
    fn a_two_slot_lane_read_is_two_host_reads() {
        let words = program(&[0xD760_000C, 0x0001_5100, 0x7E02_020C], 1);
        let l = lowered(&words);
        assert_eq!(l.two_slot_ops[3], 2, "one host read per slot run");
        assert_eq!(calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// A whole-wave reduction is one host reduction per slot, combined in
    /// register; no exchange.
    #[test]
    fn a_two_slot_reduction_is_two_host_reductions() {
        let words = program(&reduction_section(), 1);
        let l = lowered(&words);
        assert_eq!(l.two_slot_ops[2], 2, "one host reduction per slot");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// A first-lane read is one host first-lane read of each slot, selected
    /// by whether slot 0 has an active lane.
    #[test]
    fn a_two_slot_first_lane_read_is_one_host_read() {
        let words = program(
            &[
                0xD765_0001,
                0x0001_00C1, // v_mbcnt
                0x7E18_0500, // v_readfirstlane_b32 s12, v0
                0x7E04_020C, // v_mov_b32 v2, s12
            ],
            2,
        );
        let l = lowered(&words);
        assert_eq!(l.two_slot_ops[1], 2, "the selector runs once per slot pass");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// The console compiler's whole-wave sum of `v3`.
    fn reduction_section() -> Vec<u32> {
        let vop2 = |word: u32| word & !(0x3F << 25) | 0x25 << 25;
        let ident = 0x80;
        let mut w = vec![
            0x7E06_0300, // v_mov_b32 v3, v0
            0xBE8C_25C1, // s_or_saveexec_b64 s[12:13], -1
            0xD501_0001,
            0x0032_0600 | ident, // v_cndmask_b32 v1, ident, v3, s[12:13]
        ];
        for control in [0x161, 0x162, 0x164, 0x168] {
            w.extend([vop2(0x0602_02FA), 0xFF00_0001 | control << 8]);
        }
        w.extend([
            0xD778_0002,
            0x0201_0101,       // v_permlanex16_b32 v2, v1, 0, 0
            vop2(0x0602_0302), // op v1, v2, v1
            0xD760_000E,
            0x0001_4101, // v_readlane_b32 s14, v1, 32
            vop2(0x0602_020E),
            0xD760_000F,
            0x0001_0101, // v_readlane_b32 s15, v1, 0
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0x7E02_020F, // v_mov_b32 v1, s15
        ]);
        w
    }

    /// The declared wave size is 32 and the option refuses without
    /// `host_wave32`.
    #[test]
    fn two_slot_requires_a_32_lane_host() {
        let refusal = Options {
            host_wave32: false,
            wave64_two_slot: true,
            ..Options::default()
        };
        let text = refusal.refusal().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            text.contains(crate::emit::TWO_SLOT_WITHOUT_HOST_WAVE32),
            "{text}"
        );
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::super::{Parts, lower};
    use super::tests::calls;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const PROLOGUE: [u32; 5] = [
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0A02,
        0xFA00_0040,
        0xBF8C_C07F,
    ];
    const S_ENDPGM: u32 = 0xBF81_0000;
    const CX_NONE: u32 = 0x7D88_00A8; // v_cmp_gt_u32 vcc, 40, v0
    const S_BCNT1: u32 = 0xBE8C_106A; // s_bcnt1_i32_b64 s12, vcc
    const MOV_V1_S12: u32 = 0x7E02_020C;
    const STORE_V1: [u32; 2] = [0xE070_1000, 0x800A_0110];
    const SAVE_EXEC: u32 = 0xBE80_246A;
    const RESTORE_EXEC: u32 = 0xBEFE_0400;
    const DS_READ: [u32; 2] = [0xD8D8_0000, 0x0300_0002];
    const DS_BPERMUTE: [u32; 2] = [0xDACC_0000, 0x0300_0004];

    fn skip(n: u32) -> u32 {
        0xBF88_0000 | n
    }

    fn program(body: &[u32]) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(0x3420_0085);
        w.extend_from_slice(body);
        w.extend(STORE_V1);
        w.push(S_ENDPGM);
        w
    }

    fn native(words: &[u32], threads: u32) -> NativeProgram {
        let range = |kind, table_offset_dwords, dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Srv, 8, 4),
                range(ResourceType::Uav, 16, 4),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1 | 32u32.div_ceil(512) << 15,
                threads: [threads, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn refusal(words: &[u32], threads: u32) -> String {
        refusal_with(words, threads, true)
    }

    fn refusal_with(words: &[u32], threads: u32, two_slot: bool) -> String {
        let n = native(words, threads);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        match lower(&Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot,
            bvh_no_hit: false,
        }) {
            Ok(_) => "translated".into(),
            Err(e) => e.to_string(),
        }
    }

    fn mask_body() -> Vec<u32> {
        vec![CX_NONE, S_BCNT1, MOV_V1_S12]
    }

    fn lowered_ok(words: &[u32], threads: u32) -> super::super::Lowered {
        lowered_with(words, threads, true)
    }

    fn lowered_with(words: &[u32], threads: u32, two_slot: bool) -> super::super::Lowered {
        let n = native(words, threads);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        let parts = Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot,
            bvh_no_hit: false,
        };
        lower(&parts).expect("the fixture lowers")
    }

    fn store(vdata: u8, offset: u32) -> [u32; 2] {
        [0xE070_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
    }

    fn program_stored(body: &[u32], stores: &[(u8, u32)]) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(0x3420_0085);
        w.extend_from_slice(body);
        for &(v, o) in stores {
            w.extend(store(v, o));
        }
        w.push(S_ENDPGM);
        w
    }

    /// A lane mask written *and* read inside a per-lane region: the region's
    /// block is not one `barriers::in_step` proves, so the halves transport has
    /// no block where it can exchange the two halves' ballots and refuses
    /// (`MASK_ACROSS`). This is the class two slots add.
    fn region_body() -> Vec<u32> {
        vec![
            CX_NONE,     // the region's mask: lanes below 40 take it
            SAVE_EXEC,   // exec = lanes below 40, saved
            skip(4),     // no lane below 40: skip the region
            CX_NONE,     // the mask, written inside the region
            S_BCNT1,     // its 64-bit number, read there
            MOV_V1_S12,  // v1 = the number
            RESTORE_EXEC, // the join: every lane
        ]
    }

    /// A lane mask read in a loop whose pass count differs between the slots:
    /// `v2 = (v0 >> 5) & 1` and `while v2 < 3`, so slot 0 runs three passes and
    /// slot 1 two. The number is stored every pass, which keeps the read live
    /// in the halves transport (it refuses) and the exited slot's pass guarded
    /// off in two slots.
    fn slot_loop_body() -> Vec<u32> {
        let mut body = vec![
            0xBE80_047E, // s_mov_b64 s[0:1], exec (save the entry's EXEC)
            0x2C04_0085, // v_lshrrev_b32 v2, 5, v0
            0x3604_0481, // v_and_b32 v2, 1, v2
            0x7E06_0280, // v_mov_b32 v3, 0
        ];
        let loop_at = body.len();
        body.extend([
            CX_NONE,     // the mask, written in the loop
            S_BCNT1,     // s12 = its 64-bit count
            MOV_V1_S12,  // v1 = s12
            0xE070_1000, // buffer_store_dword v1 (offset 0): the pass
            0x800A_0110,
            0x7E08_020C, // v_mov_b32 v4, s12
            0x4A060704,  // v_add_u32 v3, v4, v3 (src0 is V4)
            0x4A040481,  // v_add_u32 v2, 1, v2
            0x7DA8_0483, // v_cmpx_gt_u32 exec, 3, v2 (this lane's count)
            0xBF88_0001, // s_cbranch_execz +1 (this lane is done)
            0xBF82_FFF5, // s_branch back to the loop
            0xBEFE_0400, // s_mov_b64 exec, s[0:1] (the exit)
        ]);
        // `s_branch` at `loop_at + 10` jumps back to `loop_at`: PC + 1 + off.
        *body.get_mut(loop_at + 10).unwrap() = 0xBF82_0000 | 0xFFF5;
        body
    }

    /// A per-slot phi at a join, with a lane mask read there: lanes below 40
    /// take the arm (`v3 = 1`), no lane below 40 skips it, and the join reads
    /// the mask written inside the arm. The arm's store is its side effect; the
    /// joined value is stored after the join.
    fn branch_body() -> Vec<u32> {
        let mut body = vec![
            CX_NONE,
            SAVE_EXEC,
            skip(4),     // no lane below 40: skip the arm
            CX_NONE,     // the mask, written inside the arm
            0x7E06_0281, // v3 = 1
        ];
        body.extend(store(3, 0));
        body.push(RESTORE_EXEC);
        body.push(S_BCNT1); // the mask read at the join
        body.push(MOV_V1_S12);
        body
    }

    /// The barrier calls in a module's bit stream.
    fn barriers(dxil: &[u8]) -> usize {
        calls(dxil, "dx.op.barrier")
    }

    /// A mask read inside a per-lane region is two in-register ballots (one
    /// per slot), in a 32-lane host wave with no cross-half exchange and no
    /// barrier.
    #[test]
    fn a_region_mask_read_is_two_in_register_ballots() {
        let l = lowered_ok(&program_stored(&region_body(), &[(1, 0)]), 64);
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.two_slot_ops[0], 2, "one ballot per slot");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert_eq!(barriers(&l.dxil), 0, "no barrier op");
    }

    /// The same region read in the halves transport is refused by name: this
    /// is the shape the extended mode exists for.
    #[test]
    fn the_region_mask_read_is_refused_by_halves() {
        let text = refusal_with(&program_stored(&region_body(), &[(1, 0)]), 64, false);
        assert!(text.contains("a lane mask read as data"), "{text}");
    }

    /// A mask read in a slot-divergent loop is two in-register ballots, one
    /// per slot, and the loop keeps its own pass count per slot.
    #[test]
    fn a_slot_divergent_loop_mask_read_is_two_ballots() {
        let l = lowered_ok(&program_stored(&slot_loop_body(), &[(1, 0), (3, 4)]), 64);
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.two_slot_ops[0], 2, "one ballot per slot, once");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert_eq!(barriers(&l.dxil), 0, "no barrier op");
    }

    /// The loop shape is refused by halves; two slots is the only transport
    /// that admits it.
    #[test]
    fn the_slot_divergent_loop_is_refused_by_halves() {
        let text = refusal_with(&program_stored(&slot_loop_body(), &[(1, 0), (3, 4)]), 64, false);
        assert!(text.contains("a lane mask read as data"), "{text}");
    }

    /// A per-slot phi at a join: the program is multi-block, two slots lower it
    /// with no barrier and no exchange, and the join is a per-slot select.
    #[test]
    fn a_join_phi_is_a_per_slot_select() {
        let l = lowered_ok(&program_stored(&branch_body(), &[(1, 4), (3, 8)]), 64);
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.two_slot_ops[0], 2, "one ballot per slot");
        assert_eq!(l.half_exchanges, 0, "no cross-half exchange");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert_eq!(barriers(&l.dxil), 0, "no barrier op");
    }

    /// Every shape the two-slot model cannot represent is refused by name, at
    /// the lowering (before any halves fallback).
    #[test]
    fn the_model_refuses_each_shape_by_name() {
        // A per-lane region is structured control flow the model lowers.
        assert_eq!(refusal(&program_stored(&region_body(), &[(1, 0)]), 64), "translated");

        // A group that is not one whole 64-lane wave.
        let text = refusal(&program(&mask_body()), 32);
        assert!(text.contains("several console waves"), "{text}");

        // An LDS byte access is not the proven shape.
        let mut lds = mask_body();
        lds.extend_from_slice(&[0xD8E8_0000, 0x0300_0002]); // ds_read_u8 v3, v2
        let text = refusal(&program(&lds), 64);
        assert!(text.contains("LDS one console wave64"), "{text}");

        // A 64-lane permutation through LDS.
        let mut permute = mask_body();
        permute.extend_from_slice(&DS_BPERMUTE);
        let text = refusal(&program(&permute), 64);
        assert!(text.contains("permutation through LDS"), "{text}");
    }
}

/// Cycle 63: the memory classes the two-slot passes may share — a per-lane
/// buffer read (write-free, or with every write disjoint in address), an
/// unused commutative atomic, and lane-local LDS — beside the shapes each of
/// them still refuses by name.
#[cfg(test)]
mod memory_tests {
    use super::super::{Parts, lower};
    use super::{ATOMIC, LDS, LOAD};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_WAITCNT_LGKM: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0)

    /// `s[40:43]`: the UAV at table dword 16 (s0 is the table's address).
    const PROLOGUE: [u32; 5] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        S_WAITCNT_LGKM,
    ];
    /// `v16` = this console lane's 32-byte UAV row.
    const V_LSHLREV_V16_5_V0: u32 = 0x3420_0085;
    /// `v_lshlrev_b32 v2, 2, v0`: this lane's LDS dword.
    const V_LSHLREV_V2_2_V0: u32 = 0x3404_0082;
    /// `v_lshlrev_b32 v2, 3, v0`: this lane's 8-byte LDS slot.
    const V_LSHLREV_V2_3_V0: u32 = 0x3404_0083;
    /// `v_xor_b32 v2, 32, v0` then `v_lshlrev_b32 v2, 2, v2`: the dword of
    /// the console lane 32 away (the other slot's), not this lane's.
    const V_OTHER_HALF: [u32; 2] = [0x3A04_00A0, 0x3404_0482];
    /// `v_mov_b32 v2, 0`: one dword every lane reads (a broadcast).
    const V_MOV_V2_0: u32 = 0x7E04_0280;
    /// The shape that makes the console program a *wave* program (a lane
    /// mask read as data): without it the two-slot model is not selected at
    /// all and the program keeps the console's own 64-lane wave, which is not
    /// what these fixtures test. Its value is unused.
    const WAVE_PROBE: [u32; 3] = [
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8C_106A, // s_bcnt1_i32_b64 s12, vcc
        0x7E0A_020C, // v_mov_b32 v5, s12
    ];

    /// `buffer_load_dword v<vdst>, v16, s[40:43], 0 offen offset:<off>`.
    const fn load(vdst: u8, off: u32) -> [u32; 2] {
        [0xE030_1000 | off, 0x800A_0010 | (vdst as u32) << 8]
    }

    /// `buffer_store_dword v<vdata>, v16, s[40:43], 0 offen offset:<off>`.
    const fn store(vdata: u8, off: u32) -> [u32; 2] {
        [0xE070_1000 | off, 0x800A_0010 | (vdata as u32) << 8]
    }

    /// `buffer_atomic_add v<vdata>, v16, s[40:43], 0 offen offset:<off>`,
    /// returning the old value when `glc`.
    const fn atomic_add(vdata: u8, off: u32, glc: bool) -> [u32; 2] {
        [
            0xE0C8_1000 | off | (glc as u32) << 14,
            0x800A_0010 | (vdata as u32) << 8,
        ]
    }

    /// `ds_write_b32 v2, v1`.
    const DS_WRITE_V2_V1: [u32; 2] = [0xD834_0000, 0x0000_0102];
    /// `ds_read_b32 v3, v2`.
    const DS_READ_V3_V2: [u32; 2] = [0xD8D8_0000, 0x0300_0002];
    /// `ds_read_b32 v3, v2` with `offset0:4`.
    const DS_READ_V3_V2_4: [u32; 2] = [0xD8D8_0004, 0x0300_0002];

    fn native(words: &[u32], threads: u32, lds_bytes: u32) -> NativeProgram {
        let range = |kind, table_offset_dwords, dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data: 0,
            slot: 0,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                range(ResourceType::Srv, 0, 8),
                range(ResourceType::Srv, 8, 4),
                range(ResourceType::Uav, 16, 4),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1 | lds_bytes.div_ceil(512) << 15,
                threads: [threads, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// The program lowered as two slots, or the refusal text.
    fn lowered(words: &[u32], lds_bytes: u32) -> Result<super::super::Lowered, String> {
        let n = native(words, 64, lds_bytes);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let raised = io::raise(&p, &n).expect("io::raise");
        lower(&Parts {
            native: &n,
            p: &p,
            st: &st,            io: &raised,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        })
        .map_err(|e| e.to_string())
    }

    fn program(body: &[u32]) -> Vec<u32> {
        let mut w = PROLOGUE.to_vec();
        w.push(V_LSHLREV_V16_5_V0);
        w.extend_from_slice(&WAVE_PROBE);
        w.extend_from_slice(body);
        w.push(S_ENDPGM);
        w
    }

    /// The refusal a fixture keeps, exactly; `None` when it is admitted.
    fn refusal(words: &[u32], lds_bytes: u32) -> Option<String> {
        match lowered(words, lds_bytes) {
            Ok(_) => None,
            Err(text) => Some(text),
        }
    }

    fn exact(why: &str) -> String {
        format!("GFX10 code at 0x0: {why} is not supported")
    }

    /// A write-free program with one per-lane buffer read is admitted, emits
    /// no group barrier and declares the 32-lane host wave. (The read is dead
    /// here — a compute program with no store has no output — so the gate is
    /// what this asserts; the two slots' loads are counted in
    /// [`a_disjoint_store_lowers_both_slots_loads`].)
    #[test]
    fn a_write_free_load_is_admitted() {
        let mut body = load(1, 0).to_vec();
        body.extend([S_WAITCNT_LGKM, 0x7E04_0200 | 1]); // v_mov_b32 v2, v1
        let l = lowered(&program(&body), 0).expect("a write-free read lowers");
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 0);
        assert_eq!(refusal(&program(&body), 0), None, "no refusal");
    }

    /// A store at bytes the read does not touch is disjoint in address from
    /// every lane's read, so the read is admitted and emitted once per slot:
    /// two live `rawBufferLoad` calls, two `rawBufferStore` calls.
    #[test]
    fn a_disjoint_store_lowers_both_slots_loads() {
        let mut body = load(1, 0).to_vec();
        body.push(S_WAITCNT_LGKM);
        body.extend([0x4A04_0301]); // v_add_nc_u32 v2, 1, v1
        body.extend(store(2, 4));
        let l = lowered(&program(&body), 0).expect("a disjoint store lowers");
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(
            l.shape.loads, 2,
            "one live rawBufferLoad per slot: {:#?}",
            l.shape
        );
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// A store over the very dword the read loads keeps the named refusal: a
    /// lane of slot 0's pass could write a byte slot 1's pass reads.
    #[test]
    fn a_store_over_the_read_refuses_by_name() {
        let mut body = load(1, 0).to_vec();
        body.push(S_WAITCNT_LGKM);
        body.extend(store(1, 0));
        assert_eq!(refusal(&program(&body), 0), Some(exact(LOAD)));
    }

    /// A store after the read at the same bytes refuses too: the proof is
    /// address disjointness, not the order the two instructions appear in.
    #[test]
    fn a_store_after_the_read_at_its_bytes_refuses() {
        let mut body = store(1, 0).to_vec();
        body.extend(load(1, 0));
        body.extend([S_WAITCNT_LGKM, 0x7E04_0201]); // v_mov_b32 v2, v1
        assert_eq!(refusal(&program(&body), 0), Some(exact(LOAD)));
    }

    /// An unused commutative atomic (GLC clear) is admitted and emitted once
    /// per slot.
    #[test]
    fn an_unused_commutative_atomic_is_admitted() {
        let mut body = atomic_add(1, 0, false).to_vec();
        body.extend(store(1, 24));
        let l = lowered(&program(&body), 0).expect("an unused atomic add lowers");
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.shape.atomics.len(), 2, "one atomic per slot: {:#?}", l.shape);
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// An atomic that returns its old value (GLC set) keeps the refusal: the
    /// two passes' order becomes observable through the result.
    #[test]
    fn an_atomic_with_a_result_refuses_by_name() {
        let mut body = atomic_add(1, 0, true).to_vec();
        body.extend(store(1, 24));
        assert_eq!(refusal(&program(&body), 0), Some(exact(ATOMIC)));
    }

    /// Two different operations on the same counter do not commute, so they
    /// keep the refusal even with both results unused.
    #[test]
    fn two_different_atomic_operations_refuse() {
        let mut body = atomic_add(1, 0, false).to_vec();
        body.extend([0xE0E8_1000, 0x800A_0110]); // buffer_atomic_or v1, v16
        body.extend(store(1, 24));
        assert_eq!(refusal(&program(&body), 0), Some(exact(ATOMIC)));
    }

    /// A lane-local LDS write and read of this lane's own dword is admitted:
    /// every lane owns `[4L, 4L + 4)` and slot 1's copy is `128` bytes on.
    #[test]
    fn a_lane_local_lds_access_is_admitted() {
        let mut body = vec![V_LSHLREV_V2_2_V0];
        body.extend(DS_WRITE_V2_V1);
        body.push(S_WAITCNT_LGKM);
        body.extend(DS_READ_V3_V2);
        body.push(S_WAITCNT_LGKM);
        body.extend(store(3, 0));
        let l = lowered(&program(&body), 512).expect("lane-local LDS lowers");
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// A cross-lane read is exact beside a write the one-wave barrier
    /// placement separates: the emitter's addresses are each slot's console
    /// lane, and the wave fence orders the write before the read. One fence.
    #[test]
    fn a_cross_lane_lds_access_is_admitted_with_a_wave_fence() {
        let mut body = vec![V_LSHLREV_V2_2_V0];
        body.extend(DS_WRITE_V2_V1);
        body.push(S_WAITCNT_LGKM);
        body.extend(V_OTHER_HALF);
        body.extend(DS_READ_V3_V2);
        body.push(S_WAITCNT_LGKM);
        body.extend(store(3, 0));
        let l = lowered(&program(&body), 512).expect("a cross-lane share lowers");
        assert_eq!(l.wave_size, Some(32), "the host wave is 32 lanes");
        assert_eq!(l.split_barriers, 1, "one write/read pair, one wave fence");
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 1);
    }

    /// A broadcast — one dword every lane reads — is exact beside a write when
    /// the wave fence orders the write before the read: the address is the
    /// console's same dword in both slots. One fence.
    #[test]
    fn a_broadcast_lds_access_is_admitted_with_a_wave_fence() {
        let mut body = vec![V_LSHLREV_V2_2_V0];
        body.extend(DS_WRITE_V2_V1);
        body.push(S_WAITCNT_LGKM);
        body.push(V_MOV_V2_0);
        body.extend(DS_READ_V3_V2);
        body.push(S_WAITCNT_LGKM);
        body.extend(store(3, 0));
        let l = lowered(&program(&body), 512).expect("a broadcast read lowers");
        assert_eq!(l.split_barriers, 1, "the read of the written dword is fenced");
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 1);
    }

    /// One stride, both accesses inside the lane's own window: a write at 0
    /// and a read at 4 of an 8-byte stride are admitted with no fence. A
    /// second *stride* is not lane-local, but the wave fence orders the write
    /// before the read, so it is admitted too.
    #[test]
    fn a_second_lds_stride_is_admitted_with_a_wave_fence() {
        let mut body = vec![V_LSHLREV_V2_3_V0];
        body.extend(DS_WRITE_V2_V1);
        body.push(S_WAITCNT_LGKM);
        body.extend(DS_READ_V3_V2_4);
        body.push(S_WAITCNT_LGKM);
        body.extend(store(3, 0));
        let l = lowered(&program(&body), 512).expect("one stride, in-window");
        assert_eq!(l.split_barriers, 0, "a lane's own dword needs no fence");

        // The write is at this lane's 8-byte window and the read at a stride
        // of 32: two windows, one write/read pair, so one wave fence.
        let mut body = vec![V_LSHLREV_V2_3_V0];
        body.extend(DS_WRITE_V2_V1);
        body.push(S_WAITCNT_LGKM);
        body.extend([0x3404_0482]); // v_lshlrev_b32 v2, 2, v2 (stride 32)
        body.extend(DS_READ_V3_V2);
        body.push(S_WAITCNT_LGKM);
        body.extend(store(3, 0));
        let l = lowered(&program(&body), 512).expect("two strides, one fence");
        assert_eq!(l.split_barriers, 1);
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 1);
    }

    /// A byte LDS access is not the proven shape (the emitter reads and
    /// writes the whole dword around it, which a neighbour lane may own).
    #[test]
    fn a_byte_lds_access_refuses_by_name() {
        let mut body = vec![V_LSHLREV_V2_2_V0];
        body.extend([0xD8E8_0000, 0x0300_0002]); // ds_read_u8 v3, v2
        body.push(S_WAITCNT_LGKM);
        body.extend(store(3, 0));
        assert_eq!(refusal(&program(&body), 512), Some(exact(LDS)));
    }

    /// Every class this cycle proved keeps its own smallest refusal too: the
    /// named text is unchanged for each shape that is still not proven.
    #[test]
    fn the_named_refusals_are_unchanged() {
        // An atomic that is not commutative.
        let mut body = vec![0xE0C0_1000, 0x800A_0110]; // buffer_atomic_swap v1, v16
        body.extend(store(1, 24));
        assert_eq!(refusal(&program(&body), 0), Some(exact(ATOMIC)));
        // A lane write, a per-lane lane index, and a 64-lane permutation.
        let mut body = vec![0xD761_0005, 0x0001_5008]; // v_writelane_b32 v5, s8, 40
        body.extend(store(1, 24));
        assert!(refusal(&program(&body), 0).is_some_and(|t| t.contains("v_writelane_b32")));
        let mut body = vec![0xD760_0000, 0x0002_0200]; // v_readlane_b32 s0, v0, v1
        body.extend(store(1, 24));
        assert!(
            refusal(&program(&body), 0).is_some_and(|t| t.contains("lane index permutation"))
        );
        let mut body = vec![0xDACC_0000, 0x0300_0004]; // ds_bpermute_b32
        body.extend(store(1, 24));
        assert!(
            refusal(&program(&body), 512).is_some_and(|t| t.contains("permutation through LDS"))
        );
    }

    // ----- Cycle 63B: the refused read families ---------------------------

    /// `global_load_dword v2, v3, s[40:41]` and `global_store_dword v1, v3,
    /// s[40:41]`: the read and a write in the same space and window.
    const RAW_GLOBAL: [u32; 4] = [
        0x3406_0085, // v_lshlrev_b32 v3, 5, v0
        0xDC00_0000 | 0x00C << 18 | 2 << 14 | 40 << 16 | 2 << 24,
        0xDC00_0000 | 0x01C << 18 | 2 << 14 | 40 << 16 | 1 << 8,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ];
    /// `flat_load_ubyte v2, v3`: a byte read, whose emitted dword window the
    /// read proof does not name (the Cycle 66 slot-local rule admits only the
    /// plain dword forms whose width it can place).
    const FLAT_LOAD: [u32; 2] = [0xDC00_0000 | 0x008 << 18, 2 << 24 | 3];
    /// `scratch_load_dword v2, off, s0` (a SCRATCH-encoded private read).
    const SCRATCH_LOAD: [u32; 2] = [0xDC00_0000 | 1 << 14 | 0x00C << 18, 2 << 24];
    /// `buffer_load_dword v1, v0, s[40:43], 0 idxen` (an unknown scale: the
    /// used-resource entry declares stride 0).
    const IDXEN_LOAD: [u32; 2] = [0xE030_2000, 0x800A_0110];
    /// `buffer_load_dword v1, v0, s[40:43], 0` (neither offen nor idxen: an
    /// address form the proof does not name).
    const PLAIN_LOAD: [u32; 2] = [0xE030_0000, 0x800A_0110];

    // ----- Cycle 64: the reason families of a refused read ----------------

    /// [`refused_read_reasons`] for a program, through the two-slot gate's own
    /// memory census.
    fn reason_families(n: &NativeProgram) -> Vec<(&'static str, usize)> {
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let raised = io::raise(&p, n).expect("io::raise");
        super::refused_read_reasons(&Parts {
            native: n,
            p: &p,
            st: &st,
            io: &raised,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        })
    }

    fn reasons(words: &[u32], lds_bytes: u32) -> Vec<(&'static str, usize)> {
        reason_families(&native(words, 64, lds_bytes))
    }

    /// The process-global read-family histogram is filled once per refused read
    /// by the gate's `Memory::of(_, true)`, and a later census
    /// (`Memory::of(_, false)`) does not count the same refusal again.
    #[test]
    fn the_read_family_histogram_counts_each_refusal_once() {
        let mut body = load(2, 0).to_vec();
        body.push(S_WAITCNT_LGKM);
        body.push(0x4A04_0482); // v2 = 2 + v2 (publish the read)
        body.extend(store(1, 0)); // a write over the read's own dword
        let n = native(&program(&body), 64, 0);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let raised = io::raise(&p, &n).expect("io::raise");
        let parts = Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &raised,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        };
        let count = |counts: &[(&'static str, u32)]| {
            counts
                .iter()
                .find(|(name, _)| *name == "window-overlaps")
                .map(|&(_, n)| n)
                .expect("the family is named")
        };
        let before = super::two_slot_read_family_counts();
        let mem = super::Memory::of(&parts, true);
        assert!(!mem.loads_ok, "the overlapping write refuses the read");
        let after = super::two_slot_read_family_counts();
        assert_eq!(
            count(&after) - count(&before),
            1,
            "one refused read counts once"
        );
        let _ = super::Memory::of(&parts, false);
        let after_census = super::two_slot_read_family_counts();
        assert_eq!(
            count(&after_census) - count(&before),
            1,
            "a census does not count the same refusal again"
        );
    }

    /// The live diagnostic names each remaining refused-read shape once:
    /// `read-with-atomic`, `write-form-unproven`, `write-base-differs`,
    /// `window-overlaps`, `two-reads-differ`, `idxen-scale-unknown`,
    /// `space-mismatch`, `descriptor-not-root`, `read-form-unproven` and
    /// `window-unproven`. A read beside a disjoint admitted atomic has no
    /// family at all.
    #[test]
    fn the_refused_read_reason_families_are_named_once() {
        // Admitted: a read at +0 and an admitted atomic at +8 of one lane row.
        let mut body = vec![0x7E02_0281]; // v1 = 1 (the atomic's addend)
        body.extend(load(2, 0));
        body.push(S_WAITCNT_LGKM);
        body.extend(atomic_add(1, 8, false));
        body.push(0x4A04_0482); // v2 = 2 + v2 (publish the read)
        body.extend(store(2, 4));
        assert!(
            reasons(&program(&body), 0).is_empty(),
            "a read beside a disjoint atomic has no refusal family"
        );

        let cases: [(&str, Vec<u32>); 10] = [
            // The atomic's own window is the read's window.
            ("read-with-atomic", {
                let mut b = vec![0x7E02_0281];
                b.extend(load(2, 0));
                b.push(S_WAITCNT_LGKM);
                b.extend(atomic_add(1, 0, false));
                b.push(0x4A04_0482);
                b.extend(store(2, 4));
                b
            }),
            // A write through an idxen form whose scale is not declared.
            ("write-form-unproven", {
                let mut b = load(2, 0).to_vec();
                b.push(S_WAITCNT_LGKM);
                b.push(0x4A04_0482);
                b.extend([0xE070_2000, 0x800A_0110]); // idxen store v1, v0
                b
            }),
            // A write on a scalar soffset the read does not use.
            ("write-base-differs", {
                let mut b = load(2, 0).to_vec();
                b.push(S_WAITCNT_LGKM);
                b.push(0x4A04_0482);
                b.extend([0xE070_1000, 0x0C0A_0110]); // store v1, v16, s12
                b
            }),
            // A write at the read's own dword.
            ("window-overlaps", {
                let mut b = load(2, 0).to_vec();
                b.push(S_WAITCNT_LGKM);
                b.push(0x4A04_0482);
                b.extend(store(1, 0));
                b
            }),
            // A write with a different lane stride.
            ("two-reads-differ", {
                let mut b = load(2, 0).to_vec();
                b.push(S_WAITCNT_LGKM);
                b.push(0x4A04_0482);
                b.push(0x3408_0084); // v_lshlrev_b32 v4, 4, v0
                b.extend([0xE070_1000, 0x800A_0104]); // store v1, v4
                b
            }),
            // An idxen read with a used-resource stride of zero.
            ("idxen-scale-unknown", {
                let mut b = IDXEN_LOAD.to_vec();
                b.push(S_WAITCNT_LGKM);
                b.push(0x4A04_0482); // v2 = 2 + v2
                b.extend(store(2, 24));
                b
            }),
            // A typed format read, whose address form the proof does not name.
            ("read-form-unproven", {
                let mut b = vec![0xE000_0000, 0x800A_0110]; // buffer_load_format_x v1, ...
                b.push(S_WAITCNT_LGKM);
                b.extend(store(1, 24));
                b
            }),
            // An offen read with a one-byte stride and a four-byte access.
            ("window-unproven", {
                let mut b = vec![0xE030_1000, 0x800A_0100]; // load v1, v0 offen
                b.push(S_WAITCNT_LGKM);
                b.extend(store(1, 24));
                b
            }),
            // A raw global read and a raw scratch write.
            ("space-mismatch", {
                let mut b = vec![0x3406_0085]; // v3 = v0 << 5
                b.extend([
                    0xDC00_0000 | 0x00C << 18 | 2 << 14,
                    0x0202_0003, // global_load_dword v2, v3, s[2:3]
                ]);
                b.push(S_WAITCNT_LGKM);
                b.extend([
                    0xDC00_0000 | 0x01C << 18 | 2 << 14 | 16,
                    0x0002_0103, // global_store_dword v1, v3, s[2:3] +16
                ]);
                b.extend([
                    0xDC00_0000 | 0x01C << 18 | 1 << 14,
                    125 << 16 | 2 << 8 | 3, // scratch_store_dword v2, v3
                ]);
                b
            }),
            // An idxen read whose descriptor has no used-resource entry.
            ("descriptor-not-root", {
                let mut b = IDXEN_LOAD.to_vec();
                b.push(S_WAITCNT_LGKM);
                b.push(0x4A04_0482);
                b.extend(store(2, 24));
                b
            }),
        ];

        for (expected, body) in cases {
            let mut n = if expected == "space-mismatch" {
                native_raw(&raw_program(&body))
            } else {
                native(&program(&body), 64, 0)
            };
            if expected == "descriptor-not-root" {
                n.used.clear();
            }
            let got = reason_families(&n);
            assert_eq!(
                got,
                vec![(expected, 1)],
                "the diagnostic names {expected} once: {got:?}"
            );
        }
    }

    /// The refused read families of a program, through the gate.
    fn families(words: &[u32], lds_bytes: u32) -> Vec<(&'static str, usize)> {
        let n = native(words, 64, lds_bytes);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let raised = io::raise(&p, &n).expect("io::raise");
        super::refused_read_families(&Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &raised,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        })
    }

    /// The diagnostic names the read family that stopped each refused
    /// program: a raw global read against an overlapping store, a flat read,
    /// a scratch read, an `idxen` descriptor read with no declared scale, and
    /// a buffer read whose address is not the proven form. One bounded line
    /// per distinct shape, printed so a later boot count can be compared
    /// without any title input.
    #[test]
    fn the_refused_read_families_are_named() {
        let mut global = RAW_GLOBAL.to_vec();
        global.push(0x7E04_0280); // v_mov_b32 v2, 0 (keep the loaded value live)
        let mut flat = FLAT_LOAD.to_vec();
        flat.extend(store(1, 24));
        let mut scratch = SCRATCH_LOAD.to_vec();
        scratch.extend(store(1, 24));
        let mut idxen = IDXEN_LOAD.to_vec();
        idxen.extend(store(1, 0));
        let mut plain = PLAIN_LOAD.to_vec();
        plain.extend(store(1, 24));

        let cases = [
            ("global", program(&global), 0),
            ("flat", program(&flat), 0),
            ("scratch", program(&scratch), 0),
            ("idxen", program(&idxen), 0),
            ("plain", program(&plain), 0),
        ];
        let mut seen = Vec::new();
        for (label, words, lds_bytes) in cases {
            let families = families(&words, lds_bytes);
            assert!(!families.is_empty(), "{label}: a refused read is classified");
            for (family, loads) in families {
                println!("c63b refused-read program={label} family={family} loads={loads}");
                seen.push(family);
            }
        }
        for family in [
            "global_load",
            "flat_load",
            "scratch_load",
            "buffer_load/idxen-unknown",
            "buffer_load/other",
        ] {
            assert!(seen.contains(&family), "the diagnostic names {family}: {seen:?}");
        }
    }

    /// A raw layout: `s[2:3]` is a root UAV descriptor (the program's raw
    /// address); no table. The 64-thread group reads and writes it.
    fn native_raw(words: &[u32]) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: vec![RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 2,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 0,
                user_data: 2,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// A wave program of the raw layout: the mask read (so two slots is
    /// selected), `body`, end.
    fn raw_program(body: &[u32]) -> Vec<u32> {
        let mut w = WAVE_PROBE.to_vec();
        w.extend_from_slice(body);
        w.push(0xBF81_0000); // s_endpgm
        w
    }

    fn lowered_raw(words: &[u32]) -> Result<super::super::Lowered, String> {
        let n = native_raw(words);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let raised = io::raise(&p, &n).expect("io::raise");
        lower(&Parts {
            native: &n,
            p: &p,
            st: &st,
            io: &raised,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: false,
            host_wave32: true,
            two_slot: true,
            bvh_no_hit: false,
        })
        .map_err(|e| e.to_string())
    }

    /// `global_load_dword v2, v3, s[2:3]` and `global_store_dword v2, v3,
    /// s[2:3] offset:4`, with `v3 = v0 << 5`: one per-lane window of 32 bytes,
    /// read at `[0, 4)` and written at `[4, 8)`. The read is admitted and the
    /// two slot passes each emit their own load.
    #[test]
    fn a_disjoint_raw_global_read_lowers_both_slots() {
        let mut body = vec![0x3406_0085]; // v_lshlrev_b32 v3, 5, v0
        // global_load_dword v2, v3, s[2:3]
        body.extend([
            0xDC00_0000 | 0x00C << 18 | 2 << 14 | 2 << 16 | 2 << 24,
            0x0202_0003,
        ]);
        // global_store_dword v2, v3, s[2:3] offset:4
        body.extend([
            0xDC00_0000 | 0x01C << 18 | 2 << 14 | 4 | 2 << 16,
            0x0002_0203,
        ]);
        let l = lowered_raw(&raw_program(&body)).expect("the disjoint raw read lowers");
        assert_eq!(l.shape.loads, 2, "one raw load per slot: {:#?}", l.shape);
        assert_eq!(l.split_barriers, 0, "no group barrier");
        assert_eq!(super::tests::calls(&l.dxil, "dx.op.barrier"), 0);
    }

    /// An `idxen` buffer read through a used-resource entry with no stride:
    /// the scale is unknown, so the gate keeps the exact [`LOAD`] text.
    #[test]
    fn an_idxen_read_with_an_unknown_scale_refuses_by_name() {
        let mut body = IDXEN_LOAD.to_vec();
        body.extend(store(1, 0));
        assert_eq!(refusal(&program(&body), 0), Some(exact(LOAD)));
    }

}
