# Native ARM64 Metal Graphics Backend — Engineering Chronicle (Cycles 60–75)

> **Purpose:** Reproducible, clean-room engineering chronicle of the iterative architecture, experiments, negative results, reverts, and verified Apple Silicon (M4 Max) hardware measurements for `VIctory-Metal` from `cycle-59` (`514e860e`) through Cycle 75.
> **Scope & Compliance:** All measurements were collected on Apple M4 Max (macOS, `aarch64-apple-darwin` native host + Win64 guest under CrossOver Wine/Rosetta 2) with authorized local test inputs. No proprietary executables, assets, or keys are included.

---

## 1. Architectural Context & Methodology

The system separates a Win64 x86-64 guest process (running under Wine/Rosetta 2) from a native ARM64 macOS Metal host process (`victory_metal_host`), communicating over a versioned local IPC seam (`Wire v3`) with `MAP_SHARED` backing memory and `newBufferWithBytesNoCopy` zero-copy GPU buffers.

Every engineering cycle follows an evidence-driven loop:
1. **Attribution before implementation:** Profile or instrument the live pipeline to isolate a single falsifiable root cause before modifying production code.
2. **Isolated verification:** Require unit tests, differential equivalence tests (e.g., byte-identical DXIL/Wire v3 streams), and serialized Metal hardware readback tests under `MTL_DEBUG_LAYER=1`.
3. **Matched live evaluation:** Compare binary-identical cold/warm boots under fixed timeouts, requiring deterministic progression past initial setup screens (`CONSENT_CROSSED=yes`) and zero surviving background processes.
4. **Honest accounting of negative results:** Failed hypotheses, invalid comparisons, and regressions are documented and reverted rather than hidden.

---

## 2. Quantitative Progression Summary (Cycles 60–81)

| Milestone | Tag / Commit | Key Architectural Milestone | Cold Translation / Watchdog | Refused Submissions | Compute Dispatches Refused | Draws Refused | Presented Output Progression |
|---|---|---|---|---:|---:|---:|---|
| Baseline | `cycle-59` (`514e860e`) | 5.95× fewer shader allocs in guest | 381 s wall / Watchdog hits | 14,654 (warm drops) | — | — | Static loading screen |
| Cycle 60 | `cycle-60` (`9571f48e`) | Unbounded V# clamping, lazy conjunction chains, multi-entry table reads | 277.6 s (0% live gain from `structure.rs`) | `xmem`/table drops → **0** | 114–161 | — | Deeper load (`19,524` PSOs, `94,743` dispatches) |
| Cycle 61 | `cycle-61` (`b24ce9bb`) | Offload `victory-shader` to native ARM64 host + optimized `diag` host build | 162.7 s (partial fallback) | — | 135 | — | Host p50/p95/p99: `0.002 / 1.12 / 1.38 ms` |
| Cycle 62 | `cycle-62` (`41b4e89d`) | `Wave64TwoSlot` control flow + idle session fix + 120 s translate timeout | **0% local fallback (`offload="local" == 0`); 0 watchdogs (cold & warm)** | 1 | 155–168 | — | First 166 submits/frame 3D transition at `frame 2512` |
| Cycle 63 | `cycle-63` (`27db9a48`) | Two-slot memory reads, depth-only PSOs in 6-colour passes, mesh 32 KiB pack | 0 watchdogs | 26 | 21,304 → 26,015 (deeper) | **153 → 0** | 3D world passes encoded (`59,582` submits) |
| Cycle 64 | `cycle-64` (`a417fba1`) | Raw global/flat/scratch two-slot reads, descriptor-table lease drain (`5×` bind speedup); mesh row-reorder **reverted** | 0 watchdogs | 26 → **8** | **21,304 → 356** (60×) | **0** | World pass clears (`[32,32,44]`), `bind` `997 → 199 ms` |
| Cycle 65 | `cycle-65` (`70c32d16`) | Colour PSO in depth-only pass (discard colour), one-wave LDS + read census | 0 crashes | **834 → 30** (-96%) | **3,368 → 200** (-94%) | **0** | `missing-pipeline`: **807 → 0**; `indirect` `99k` |
| Cycle 66 | `cycle-66` (`b3cb07ff`) | Min-extent render passes, all renderable Metal colour formats, idxen two-slot reads | 0 crashes | **30 → 8** | Unproven reads `13,284 → 1,158` | **0** | **First non-uniform presented world region** (`frame 2700+`) |
| Cycle 67 | `cycle-67` (`93c69a13`) | `ExecuteIndirect` type-10 (12 B) dispatch, staged byte copy, viewport/scissor clip | 0 crashes (c67-final4) | 855 → **0 / 35** | `ExecuteIndirect` drops **`4,496 → 0`** | **0** | `indirect_encoded` **`140k → 647k`** (4.6×) |
| Cycle 68 | `cycle-68` (`da06e472`) | Mip-derived pass extents, mesh/root-plan kind matching, compute threadgroup wiring | 0 crashes (`5,841` presents) | **35 → 2** | `missing_threadgroup`: **`174 → 0`** | **0** | `USER_DATA` refusals: **`35 → 0`** |
| Cycle 69 | `cycle-69` (`60179d17`) | Input latch (`press_observed`), live-texture copy bounds, framegraph probe | 0 crashes (`3,127` presents) | **2 → 0** | **`0`** | **0** | **Full 37-pass deferred 3D renderer enumerated** (`frame 2700`); isolated hidden Metal `SubmissionsIgnored` GPU fault |
| Cycle 70 | `cycle-70` (`66b7f513`) | Tracing sink, first-GPU-error recorder, guest VA ledger, whole-descriptor-heap binding | 0 crashes (`2,832` presents) | 177 | `0` | `0` | **42-pass / 472-draw world frame encoded**; first GPU fault named (hang on `compute#0`); live opening scene on screen |
| Cycle 71 | `cycle-71` (`3839ae67`) | Named pipeline/shader attribution, real fence retirement, guest heap-identity seam, whole-heap budget experiment (reverted) | 0 crashes (`2,440` presents) | 128 | `0` | `0` | Hang class **eliminated** (`41,317 → 21,743` faults, all `SubmissionsIgnored` cascade after one named `PageFault`); **47-pass / 330-draw world frame** enumerated; opening-screen frames sample clean (`0` failures) |
| Cycle 72 | `2c2c48a1`, `51bd94bd`, `daa4d7b2`, `aa451de9` | Versioned whole heaps, fence-safe Metal replicas, streamed sampler records | Guest null write after 3,412 presents in the last binary-identical run | 6 | 191 | 0 indexed | 1.377 ms submit p95 and 166.089 ms p99, zero GPU faults and zero failed samples across 14 opening passes. Exact GPU readbacks through both whole heaps. Lit-world gate open. |
| Cycle 73 | `e94d2131`, `a08ab78e`, `b955d54e`, `3efb90e1`, `8018ba7c`, `2b045118` | Watchdog attribution, residency-hold cut (16.6×), digest-only pipeline keys (594×), per-slot descriptor evidence | Consent crossed at f3600 (`c73-armed3`: 3,672 presents; `c73-armed2`: 3,633; `c73-armed1`: 0 exceptions in 540 s) | 71 refused submissions (`c73-armed3`: 58 `invalid-argument`, 13 `missing-pipeline`) | Compute drops now a named class; upload/readback named; 56 unresolved table entries and 19 no-RT draws named | 297 indexed draws (`c73-armed3`) | `p95 2.169 ms` / `p99 4.000 ms` (`c73-armed3`, down from `166.089 ms`), `0` GPU faults and `0` failed samples; 13 unresolved decomposed (10 + 1 + 2); world frame still open on upload/readback path |
| Cycle 74 | `52e8b27f`, `85fc0db5`, `7444641c`, `7753d70a`, `c369e11a`, `e50f3f16`, `1d2b46ad`, `4da2b3c4` | Wire v3 texture-to-buffer readback (opcode 56), share-staged uploads, boxed-copy origin, vector-glyph descriptor reach, initial-PSO bind, deferred USER_DATA constants | 0 crashes (`c74-armed2`: 15,556 presents, binary-identical) | **71 → 0** | compute `attempted = encoded = 15,488`, **0 placeholders** (was 6,205) | `0` | `p50/p95/p99 0.003 / 0.698 / 0.910 ms`, `0` GPU faults and `0` failed samples; named refusals `2,097 → 11`; first-run wizard reached, world pass still open |
| Cycle 75 | `762169f5`, `86e92f47`, `8990c5a7` | Block-row readbacks, isolated diagnostic controller input, indexed residency membership | Consent crossed automatically. `c75-final` ended on the no-present watchdog after 1,642 presents | 0 | 1,935 / 1,935 encoded, 0 placeholders | 0 indexed | 0 recorded GPU errors, 0 failed samples, 3 privacy-page bands. Lit-world gate open. |
| Cycle 76 | `8558d5a5`, `de6afaf6`, `48169309`, `e8117fb1`, `d8fbf656`, `461044f6`, `dda6a8c2` | Background fence watcher, lazy colour-format pipeline variants, in-place committed heap-span comparison + execute profiler, compressed texel origins, aliased texture handles per storage shape, shader-carrying heap captures | Consent crossed automatically in every armed boot; `c76-armed7` presented 1,806 frames with **0 refused submissions** and then hit one post-consent GPU page fault and `+0x4e9b54a` | **1 → 0** (`c76-armed7`) | 28,019 / 28,681 encoded, 1,098 placeholders, 0 refused | 0 | Heap phase 55.7 s → 21.5 s cumulative and whole-heap scan 308 GiB → 70.8 GiB at comparable frames; pixel probes unchanged; lit-world gate open |
| Cycle 77 | `1fe5a9d5`, `71dbceb7`, `f3b312e0`, `c25b9997` | Mesh-pipeline shader identity in the fault recorder, named-only glyph descriptor reach, counted post-Reset compute-PSO carry | `c77-final` binary-identical, consent crossed at f1200, `0` GPU faults | `0` | **`1,335 → 16`** (`compute_dispatch_carried = 3,235`) | `0` | Host-side mesh PSO compile burst stalled a submission past the 10 s wire timeout at f1825; streak census unchanged (`18` rows / `14` bands); lit-world gate open |
| Cycle 78 | `091cbe75`, `0f669733`, `feaf4fb4`, `556f0c39`, `61188920` | v3 submit commit/backpressure and lazy PSO variants off the device state lock, transactional XMem physical-page mapping, non-blocking guest-VA ledger, bounded live glyph byte probe | `c78-final` binary-identical, consent crossed at f1200, **`0` GPU faults, `0` refused submissions, `0` wire timeouts** | `0` | 9,203 submits / 0 refused; `compute_unbound = 0` | `0` | **The 10 s submit stall and `METAL_SESSION_LOST` are gone** (worst first bind 10,007 → 2,834 ms). The crash becomes a title-side deliberate fatal write (`+0x23cf683`); `+0x4e9b54a` did not reproduce. World gate open: UI-only passes, streaks `18` rows / `14` bands |

| Cycle 79 | `52e8eb35`, `d33ba216`, `c9a77e37`, `4c2b4183`, `51b6ba3b`, `0881c07d`, `addbab19`, `25b6121e`, `d091710a` | Concurrent graphics and mesh first binds, fence-keyed encode trails, full-size view-tracking buffers, direct mesh token resolution, presented-texture capture | `c79-armed4` reached the world command stream and stalled at fence 10437. `c79-armed6` presented 15,736 frames through its 540 s window. `c79-armed7` aborted at Metal startup. | 0 in `c79-armed6` | Five stalled pipeline identities matched to cached DXIL and Metal AIR | — | 12 distinct compiles entered the M4 Max gate together. `c79-armed6` recorded 0 GPU errors and 0 sample failures during first-run UI. Final world acceptance awaits recovery of IOSurface and a repeat boot. |
| Cycle 80 | `9e8e1276`, `2928d809`, `a90a49fc` | Per-page guest-VA ownership index with an armable physical/section/share fault dump; format-aware rect-list fourth corner and a 2 KiB live glyph capture | `c80-world1` binary-identical to `902e6101`, consent crossed at f1800, 2,175 presents, `0` GPU faults, `0` failed samples, `0` refused submissions, `gpu_time slow=0`; the guest still faults at `+0x4e9b54a` | `0` | 13,998 / 13,998 encoded, 0 refused | `0` indexed | The GPU hang is gone. The crash is intermittent and now shows three corruption signatures (null object, garbage object, garbage `next`); the rect-list defect is fixed and proven, the live 14 bands are localised to the indexed text pipeline's projection reach. Lit-world gate open. |
| Cycle 81 | `797c7f4e`, `6d5c4463`, `741a66f8`, `7b39a629`, `beba2ddf`, `0d93b9d9`, `20a24270` | Root-view `vVIE` record resolution; deferred signals, monotonic completion and ordered waits/page mappings; staged bottom-of-pipe writes and session fence rebase; bounded placed-heap tail watch; per-stage descriptor-table ownership | `c81-final` binary-identical, consent f1200, 1,902 presents, `0` GPU faults, `0` failed samples, `0` refusals, `gpu_time slow=0`; `+0x4e9b54a` persists and the tail watch names the title as the 64 KiB block reuser | `0` | 201,487 encoded, 0 refused, ~21,400 placeholders | `0` | 65/65 validation steps; legal-page thin text streaks unchanged (13); world gate open at 4 scene passes |
| Cycle 82 | `4f0b256e`, `3e8dbea4`, `a74a6770` (reverted at `25a01603`) | Opt-in placed-heap tail write trap (`PAGE_READONLY` + VEH, Rosetta poll re-arm) naming 8,287 guest write RIPs; fault-recorder recent-encoder binding/draw attribution and `offset > length` refusal; per-stage translated-heap plane proven then reverted | `c82-final2` binary-identical, consent f1200, 1,831 presents | 0 | 0 (17,562 encoded) | 0 | 71/71 validation steps on `25a01603`; `gpu_time slow=0`, `errors=0`, legal-page streaks unchanged (13); still crashes at `+0x4e9b54a`; one control f1800 frame enumerated 34 passes but no lit world |
| Cycle 83 | `46e5a1dd` | Record-time versus execute-time descriptor audit (0 changed slots in 540 s); the text constant block's `+0x160` is an embedded view descriptor, not a projection; the shader-visible descriptor heap is the title's 128 KiB-page frame arena whose trailer reuse is gated by fence completion | `c83-late1` binary-identical, consent f1200, 2,007 presents, survived `+0x4e9b54a` for 540 s, `gpu_time slow=0`, but `gpu_fault_summary errors=14,187` (render pipeline 17501) | `0` | 0 refused | `0` | 71/71 validation steps; streaks unchanged (13); world gate open at 4 scene passes; neither Cycle 83 defect fixed |
| Cycle 84 | `c590b2d6`, `c4c5f5ac`, `791b1cee`, `d21a5780`, `c30637f9` | Live daemon now forwards the title-memory map (the `MEMORY_SPACE` page table was never bound: `no_map 456,803 → 0`), contiguous title views coalesced before the 65,536-range cap (pages 107,120 → 310,496), opt-in GPU-write overlap watch with a separate placed-heap budget, mesh-stage `MEMORY_SPACE` GPU proof | `c84-final` binary-identical, consent f1200, 1,999 presents, survived 540 s, `gpu_time slow=0`, but `gpu_fault_summary errors=9,168` (`532abaa4a35ce207`, `dd5883c2b7346e64`); `c84-armed1/2` 0 GPU errors until `+0x4e9b54a` | `0` | 0 refused | `0` | 74/74 validation steps; 0 placed-heap GPU-write overlaps; world gate open at 4 scene passes |
| Cycle 85 | `37c24bc0`, `1008b558` | Fence-retained `TitleMemory` share-buffer retirement + translated-binding fault capture; descriptor rebasing for share allocations above 4 GiB | `c85-armed1/2` crossed consent at f1800 (`2,084` / `2,056` presents), **`0` GPU faults**, `gpu_time max_ms=53 / 30 slow=0`, `0` refusals, `0` failed samples; both ended on `+0x4e9b54a` (`read 0xc`); `c85-armed3` (uncrossed) 15,738 presents, `host p99 = 0.758 ms`, `0` errors | `0` | 0 refused | `0` | `c85_title_memory_lifetime_gpu` PASS under `MTL_DEBUG_LAYER=1`; `victory-metal` 958 passed, `victory-gpu` 744 passed, all-targets clean; world gate open pending `+0x4e9b54a` |
| Cycle 86 | `724257ea`, `e7b450bc` | Guard resolved and translated UAV binds against placed-heap trailer overlaps (`resolve_descriptor` + `guard_uav_range`), `u64` range-end overflow checks, and synthetic streak/overlap/UAV GPU proofs | `c86-final-retry` (`724257ea`, f1800): `2,072` presents, **`0` GPU faults**, `max_ms=15 slow=0`, ended on `+0x4e9b54a`; `c86-final-translated-uav` (`e7b450bc`, f1800): **clean 540 s survival** (`2,188` presents, `0` crashes, `0` refusals, `max_ms=66 slow=0`, `host p99=6.154 ms`), but `gpu_fault_summary errors=10,726` starting at `sub=4513` (`pass=6 render pipe=13104 shader=e52fc000212c4ac4`) | `0` | 0 refused | `0` | 16/16 `c86-continuation-validation.sh` steps PASS (`MTL_DEBUG_LAYER=1`); first live post-consent world lights observed on screen; world gate open pending `pipe=13104` page fault & UI streaks |
| Cycle 87 | `4c688720`, `6d1fd6a7`, `ce1da3fc`, `9f5ee712` | **UI text streaks eliminated (`13 → 0` bands):** extrapolate all floating-point attributes (`p0 + p2 - p1`, including UVs) on the 4th synthesized corner of direct CPU-expanded rect lists; per-encoder fault argument/buffer detail capture + compute `Affected` encoder bindings | `c87-final2-rectuv` (`9f5ee712`, f1800): **`shot-0060.png` `streak_bands=0`, `stretched_rows=0`**, `2,036` presents, **`0` GPU faults**, `gpu_time max_ms=42 slow=0`, `0` refusals, `host p50/p95/p99 = 0.004 / 2.030 / 4.190 ms`; exited at 177 s on `+0x4e9b54a` (`read 0xc`) | `0` | 0 refused | `0` | **17/17** `c87-validation-rectuv` steps PASS (`MTL_DEBUG_LAYER=1`, incl. `c73_ui_streak_gpu`); UI streak gate **CLOSED**; world gate open pending `+0x4e9b54a` & post-consent world fault |
| Cycle 88 | `ca5a6e43`, `5c749da7`, `502ae99f` | Order native fence publication after guest writebacks; preserve existing reservations on `XMem` sub-commit; bind full-size zero `empty_view_metadata` fallback + declare cached whole-heap targets resident | `c88-final` (`502ae99f`, f1800): `2,025` presents, **`0` GPU faults**, `0` refusals, `0` failed samples, `shot-0060.png` 392 KiB clean UI; **perf regression from `502ae99f` per-draw `useResource(READ\|WRITE)`** (`encode 624→36,757 ms`, `host p99 4.19→105.8 ms`, `gpu_time slow=1 max=1,057 ms`); exited on `+0x4e9b54a` | `0` | 0 refused | `0` | **19/19** `c88-validation-final` steps PASS; `main` held at `cycle-87` until Cycle 89 moves whole-heap residency to `MTLResidencySet` to remove the 59× encode regression |
| Cycle 89 | `8a48fe91`, `1f725115`, `ff2694fc` | **Perf restored (`encode` 46× faster, `host p99` 22.5× faster):** move cached whole-heap targets into persistent queue `MTLResidencySet`; validate committed `XMem` ranges at host commit/protection boundaries; forward global D3D12 UAV barriers through wire v3 to Metal ordering | `c89-final` (`ff2694fc`, f1800): `2,033` presents, **`encode=794 ms`**, **`host p99=4.696 ms`**, **`gpu_time max_ms=46 slow=0`**, `shot-0060.png` `streak_bands=0`, `0` refusals, `0` failed samples, `1` GPU fault (`sub=5053 compute pipe=9203`); exited on `+0x4e9b54a` | `0` | 0 refused | `0` | **21/21** `c89-validation-final` steps PASS (`MTL_DEBUG_LAYER=1`, incl. `c89-global-uav-barrier`, 49 XMem + 20 DStorage Wine tests); **`main` unblocked & fast-forwarded**; world gate open (unregistered readbacks / unresolved compute root views) |
| Cycle 90 | `0864780b` | **Committed D3D12 READBACK buffers (`heap_kind=3`) now file-backed `XMem` share views** + allocation-provenance tracing; expanded `c74_copy_roundtrip_gpu` (80 B & 16 B RGBA32 exact readback) | `c90-final` (`0864780b`, f1800): **readback destination refusals `36 → 0`** (9 shared readbacks created), `encode=785 ms`, `host p99=4.622 ms`, `streak_bands=0`, `0` host refusals, `2,040` presents; reproduced 4.0 s compute hang in `shader=ced00d64ee07ebb6` (`groups=9..1, local=64`, `150` Metal errors incl. 148 `Ignored`); exited on `+0x4e9b54a` | `0` | 0 refused | `0` | **22/22** `c90-validation-final` steps PASS (`MTL_DEBUG_LAYER=1`, 50 XMem + 20 DStorage Wine tests); readback backing **CLOSED**; Cycle 91 target: repeatable `ced00d64ee07ebb6` compute hang & unresolved compute root views |
| Cycle 91 | `53a87a6e` | **Wide sparse translated descriptor tables across wire-record boundaries** (`producer.rs`, `wire_v3.rs`, `device.rs`), zero-address placed-texture null slots (`list.rs`), and opt-in selected shader dumper (`ipc_host.rs`, `gpu_fault.rs`, `registry.rs`) | `c91-final` (`53a87a6e`, f1800): **`gpu_fault_summary errors=0`**, **`gpu_time max_ms=9 slow=0`** (`ced00d64ee07ebb6` hang eliminated!), `encode=386 ms`, **`host p99=2.052 ms`**, `shot-0060.png` `streak_bands=0`, translated-table warnings **`850 → 213` (-75%)**, `0` refusals, `2,023` presents; exited on `+0x4e9b54a` | `0` | 0 refused | `0` | **22/22** `c91-validation-final` steps PASS (`MTL_DEBUG_LAYER=1`, incl. `c91_compute_reads_and_writes_sparse_table_entries_across_wire_record_boundary`); `ced00d64ee07ebb6` hang **CLOSED**; Cycle 92 target: `+0x4e9b54a` & remaining 213 table warnings / 396 compute root views |

---

## 3. Cycle-by-Cycle Engineering Chronicle

### Cycle 60 (`cycle-60`, `6f85ce30`..`9571f48e`) — Descriptor Resolution & Limits of In-Guest Optimization
- **Objective:** Eliminate post-transition descriptor-table drops, reduce cold shader structurization time (`structure.rs`), and fix multi-entry descriptor-table discovery (`+0x20`).
- **Implementation:**
  - `6f85ce30`: Clamped unbounded (`4 GiB` saturated) console buffer descriptors (`V#`) to the remaining share-backed bytes of their registered `xmem` allocation (`resolve_clamped`), eliminating `no shared xmem range ...+4294967296` and mislabelled `no host-visible backing` drops (`141/813 → 0/0`).
  - `d61f4631`: Replaced eager BDD reach-condition construction in `crates/victory-shader/src/structure.rs` with interned lazy conjunction chains and a node-free implication walk (`5.5×` synthetic speedup on 1,441 blocks, `106×` fewer BDD `and` calls, byte-identical corpus digest `0x72e9c6a60d878143` across 8,610 shaders).
  - `9571f48e`: Recorded all code-read table offsets in `TranslatedShader::table_reads` (cached in `VSH3`) and unioned them into host bindings, eliminating `table-unresolved` drops (`543 → 0`).
- **Critical Negative Result & Methodological Audit:**
  - Despite a `5.5×` synthetic speedup and `2.28×` offline compute speedup (`18.0 → 7.9 ms`), **live cold compute translation time inside Wine/Rosetta did not improve** (`277.6 s` vs `270.1 s` across 1,467 hashes). This conclusively proved that Wine's heap allocator under Rosetta 2 imposes a dominant `10–15×` tax (corroborating ADR-235) and that further CPU micro-optimization inside the guest process yields diminishing returns.
  - Independent audit of raw driver logs also caught a confounded comparison: `c60-boot2` had failed to cross the setup consent page (`consent never crossed`), invalidating its `0` dropped-command comparison until Cycle 61 fixed input determinism (`c61-base2` subsequently survived 240 s post-consent, registering `19,524` PSOs and `94,743` compute dispatches).

### Cycle 61 (`cycle-61`, `d348c423`..`b24ce9bb`) — Architectural Offload of Shader Translation to Native ARM64
- **Architectural Decision:** Move `victory-shader` console-container → DXIL translation across the IPC boundary from the Win64/Wine/Rosetta guest into the native ARM64 `victory_metal_host` process, keeping local translation behind an explicit env toggle (`VICTORY_HOST_SHADER_TRANSLATE=0`) for reversibility and A/B differential testing.
- **Implementation:**
  - `d348c423`: Extracted shared `victory_shader::record` (`VSH3` codec) and `victory_shader::translate::with_used` so host and guest execute identical code and emit identical bytes. Added `KIND_SHADER_TRANSLATE = 12` / `KIND_SHADER_TRANSLATE_REPLY = 130` (`VSQ1`/`VSR1`) with build-revision (`SOURCE_HASH`) validation and lock-free concurrent host sessions (6 guest workers by default; `MAX_CONCURRENT_SESSIONS` 12 → 20).
- **Critical Build-Profile Finding (`b24ce9bb`):**
  - The initial live test ran `victory_metal_host` from the unoptimized `dev` (`-O0`) profile, making heavy Rust shader translation `10–20×` slower (`3,357 ms` worst bind, `46 s` `state_lock` wait). Switching host launch scripts to optimized `--profile diag` immediately cut host `state_lock` by `27×` (`46,048 → 1,685 ms`, max `144 ms`), host frame time `4×` (`p50/p95/p99 = 0.002 / 1.12 / 1.38 ms`), and cold translation time from `381.2 s` to `162.7 s`.

### Cycle 62 (`cycle-62`, `978c7d71`..`41b4e89d`) — Two-Slot Wave64 Control Flow & True Zero-Fallback ARM64 Translation
- **Implementation:**
  - `978c7d71`: Extended `Wave64TwoSlot` (holding 2 console lanes per 32-lane Apple Silicon SIMD thread) to structured control flow (per-slot reach conditions, join phis, and loop-activity phis), reducing `lane mask read as data (wave64 on a 32-lane host)` refusals from `191 → 0` (leaving only 8 wave-size-independent lines) and passing `11/11` `wave_lower_gpu` hardware tests on M4 Max.
  - `2c28d40f` (cherry-picked from `ca2f7439`): Audit of ANSI-stripped logs revealed that `3,281` cold shaders (`114.6 s`) and `362` warm shaders (`24.88 s`, `27.5×` slower than host's `2.5 ms/shader`) were silently falling back to `offload="local"` because a 30 s idle read timeout closed host translation sessions while the guest navigated setup screens. Waiting at envelope boundaries eliminated idle disconnects.
  - `41b4e89d`: Raised the kind-12 socket reply timeout from the 10 s control-plane default to the pool's 120 s translation bound, eliminating the last 2 heavy pixel-shader fallbacks.
- **Breakthrough Result:** Verified **`offload="local" == 0`** (`7,441` host cold, `1,003` host warm in `3.33 s`), **0 unhandled exceptions / 0 watchdogs on BOTH cold and warm boots** for the first time since Cycle 57, and observed submissions surging from `~5/frame` to **`166 submits/frame`** at `frame 2512–2516` right before the 240 s cutoff.

### Cycle 63 (`cycle-63`, `6cebc9c9`..`27db9a48`) — Unblocking World Depth Passes, Two-Slot Memory & Mesh 32 KiB Budget
- **Extended-Window Attribution (`420 s`):** Proved that past `frame 2516`, the title was actively encoding world passes starting at `frame 2433`, but dropping `24,700` compute dispatches (`109` refused compute PSOs), `153` draws (`4` depth-only graphics PSOs), and `8` mesh pairs (>32 KiB output budget).
- **Implementation:**
  - `0cdbe078`: Admitted two-slot wave64 memory classes whose sequential pass order is unobservable.
  - `35f9e5fa` + `27db9a48`: Registered pixel-less depth-only graphics PSOs and enabled drawing them inside six-colour passes (`fragment void`, `writeMask = 0`, hardware-proved with `c63b_depth_pass_gpu`).
  - `c0fed464`: Packed live mesh outputs inside Metal's `32 KiB` threadgroup/stage-out budget.
- **Measured Impact:** `draws_refused` dropped **`153 → 0`**, `graphics/host-translation` dropped **`4 → 0`**, and `c63-final-cold` reached `59,582` submissions and `13,364` registered buffers with `0` exceptions.

### Cycle 64 (`cycle-64`, `7fe35fcd`..`a417fba1`) — 60× Reduction in Refused Compute Dispatches, Descriptor Lease Fix & Mesh Revert
- **Implementation:**
  - `7fe35fcd` + `baa79fe8`: Admitted raw `global`/`flat`/`scratch` two-slot reads, disjoint-atomic reads, and constant-offset write bases — cutting `compute_dispatch_refused` **`60×`** (`21,304 → 356`) and `host_errors` (`25 → 8`).
  - `66e220d5`: Fixed a descriptor-table cache leak where command-list leases were never drained on reset/release (`hits=6,516` vs `not_admitted=116,732`). Achieved **`26×`** synthetic speedup (`30.0 → 1.196 ms` per 96-table frame) and **`5×`** live `bind` reduction (`997 → 199 ms/frame`).
- **Documented Revert (`a52f126e` → `a417fba1`):** System-value mesh row reordering caused a `SIGSEGV` inside Apple's Metal mesh compiler (`MTLCompilerFSCache::getElementImpl`) on live workloads without eliminating the 33,792 B shape. The commit was cleanly reverted, restoring `host_exit = 0`.

### Cycle 65 (`cycle-65`, `b3539b72`..`70c32d16`) — Eliminating `missing-pipeline` Refusals (`807 → 0`)
- **Root Cause Found:** `807` submissions per boot were refused because D3D12 legally binds a colour-declaring PSO into a depth-only render pass (discarding colour when no RTV is bound), whereas `check_pipeline_pass` rejected `color-format-mismatch`.
- **Implementation:**
  - `b3539b72`: Bound the registry's colourless PSO variant when `pass_colors` is empty and depth/sample counts match (hardware-proved under `MTL_DEBUG_LAYER=1`).
  - `5229aeca`: Cached contiguous root constants and added `list` sub-bucket attribution (`list_indirect` 356 s, `list_desc` 320 s, `list_dispatch` 148 s).
  - `70c32d16`: Admitted one-wave shared LDS with wave fence in `Wave64TwoSlot` (`wave_lower_gpu` `15/15` on M4 Max) and added a refused-read census.
- **Measured Impact:** `refused_submissions` fell **`834 → 30` (-96%)**, `missing-pipeline` fell **`807 → 0`**, and `compute_dispatches_refused` fell **`3,368 → 200` (-94%)** with `0` crashes.

### Cycle 66 (`cycle-66`, `303be6ac`..`b3cb07ff`) — Min-Extent Passes, Canonical Colour Formats & First Non-Uniform World Region
- **Implementation:**
  - `79b35e28` + `b3cb07ff`: Derived `MTLRenderPassDescriptor.renderTargetWidth/Height` as the minimum extent across bound attachments (matching D3D12 legal mismatched attachment sizes, closing all `24` depth≠colour refusals) and modeled every renderable Metal colour format with a census guard (`R8Uint`, `RG8Snorm`, `Rgba16Uint/Sint`, etc.).
  - `9b3f9792`: Admitted per-lane `idxen`-scaled reads with slot-invariant descriptors in `Wave64TwoSlot` (`wave_lower_gpu` `16/16`; unproven corpus reads **`13,284 → 1,158`**, `11.5×` reduction).
  - `303be6ac`: Extracted target-independent `record_*` fastpaths and measured mutex lock wait (`0.15 µs` wait vs `63.9 µs` hold — proving no mutex convoy).
- **Measured Impact:** `refused_submissions` dropped **`30 → 8`**, and from `frame 2700+` the presented swapchain showed the **first non-uniform world viewport region** (`3,584/4,096` non-black sampled pixels over `[32,32,44]`, `51,342` armed draws passing `110.8e9` visibility samples).

### Cycle 67 (`cycle-67`, `2aa4e87a`..`93c69a13`) — Unlocking GPU-Driven `ExecuteIndirect` (`4,496 → 0` Drops)
- **Implementation:**
  - `2aa4e87a` + `6c124f54`: Identified that `4,411/4,496` dropped `ExecuteIndirect` commands were a single signature (`kind=10, stride=12, max=1` = 3×`u32` dispatch groups) and encoded them natively (GPU readback verified exact match with direct `Dispatch(4,1,1)`).
  - `b64fc1e6`: Implemented staged byte copy for compatible format-family pairs and named BC3 sRGB attachment refusals.
  - `db08e6d8` + `93c69a13`: Clipped viewport/scissor rectangles to the effective pass extent, eliminating `839` newly exposed rectangle refusals (`855 → 0/35`).
- **Measured Impact:** `ExecuteIndirect` drops fell **`4,496 → 0`**, and `indirect_encoded` surged **`140,165 → 647,380` (4.6×)**.

### Cycle 68 (`cycle-68`, `6622d6f9`..`da06e472`) — Mip Extents, Root-Plan Matching & Compute Threadgroups (`0` Graphics/Threadgroup Refusals)
- **Implementation (executed via Codex `gpt-6.2-sol` `low`):**
  - `6622d6f9`: Preserved RTV/DSV mip and slice through attachment binding and clears; derived effective render-pass extents from the selected mip (`MTL_DEBUG_LAYER=1` verified).
  - `f981ca2f`: Resolved overlapping root slots by argument kind and bound mesh pipelines before applying staged graphics state, eliminating **all `35` `USER_DATA` / `graphics-root-argument` refusals (`35 → 0`)**.
  - `da06e472`: Applied explicit compute threadgroup state or parsed PSV metadata, eliminating **all `174` `missing threadgroup size` diagnostics (`174 → 0`, `1,787` parsed/registered)**.
- **Measured Impact:** `refused_submissions` dropped **`35 → 2`** across `5,841` presents (`0` crashes, `0` D3DMetal, `offload="local" == 0`).

### Cycle 69 (`cycle-69`, `7695bfd2`..`60179d17`) — Zero Layer Refusals & Full 37-Pass Deferred Framegraph Discovery
- **Implementation:**
  - `7695bfd2`: Latched per-key observation counters in `crates/input_page.rs` (`press_observed`) so sub-frame key holds cannot be missed at low load frame rates, making setup navigation deterministic (~70 s).
  - `8c25b35d`: Validated copy subresource bounds against live textures pre-encode, eliminating the out-of-range destination mip copy (`refused_submissions`: **`2 → 0`**, `compute_dispatches_refused`: **`0`**).
  - `60179d17`: Added `VICTORY_PROBE_FRAMEGRAPH_FRAME`, a bounded frame-scoped probe dumping every render pass, attachment format/extent, draw count, and readback pixel statistics.
- **Breakthrough Discovery:**
  - Frame `2,700` was enumerated end-to-end for the first time: a **complete 37-pass deferred 3D renderer** (`308` scene draws, six-target `2560×1440` GBuffer, `2048×8192` + `768×768` `depth16unorm` shadow maps, HDR `rgba16float`, `160×90 → 640×360 → 1280×720` bloom chain, `64×64` `r32float` exposure, `rgb10a2unorm` final, and pass 39 writing the `3840×2160` swapchain).
  - Simultaneously, readbacks revealed that every scene command buffer was being discarded by macOS with **`kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`** after an unlogged prior GPU fault — setting up Cycle 70's Metal debug-layer hunt (`MTL_DEBUG_LAYER_ERROR_MODE=nslog`), which uncovered the missing host tracing sink, `22,496` unbound fragment argument buffers, and `4,353` missing `MTLTextureUsageRenderTarget` flags, immediately breaking through into the live opening scene on screen.

---

## 4. Permanent Documentation Policy (Cycle 70 Onward)
Every subsequent cycle (`cycle-70`, `cycle-71`, …) appends a verified section to `VIctory-Metal/docs/TFG-ENGINEERING-CHRONICLE.md` before tagging and pushing, recording:
1. Hypothesis and attributed root cause (with log/code references).
2. Commits, architectural decisions (ADRs), and any reverted experiments.
3. Reproducible Apple M4 Max test and live-boot measurements (including negative results and open gates).

### Cycle 70 (`cycle-70`, `ca5d336a`..`7888bf31`) — GPU Fault Forensics, Whole-Heap Binding & First Live Opening Scene
- **Root-Cause Instrumentation:**
  - `ca5d336a`: Installed the missing tracing subscriber in `victory_metal_host` (previously all `tracing::error!` GPU completion failures were silently dropped).
  - `4979cc0a`: Added `gpu_fault.rs` — first-GPU-error forensics recorder using `MTLCommandBufferDescriptor` (`MTLCommandBufferErrorOptionEncoderExecutionStatus`), buffer/encoder labels, `compare_exchange` pre-cascade latch, and `MTLCommandBufferEncoderInfoErrorKey` extraction.
  - `65d06a86`: Added guest VA ledger and translation/bind overlap counters.
- **Debug-Layer & Whole-Heap Fixes:**
  - Running under `MTL_DEBUG_LAYER_ERROR_MODE=nslog` exposed `22,496` missing fragment argument-buffer bindings (`smp_desc_heap_ab`), `4,353` missing `MTLTextureUsageRenderTarget` usages on UAV-first textures (disproving ADR-054's descriptor-only widening on Apple Silicon), `4` missing compute argument buffers, and `2` wire-kind-as-index violations (`0xFF04`).
  - `957bbe85` (`C70B-BIND-HEAPS`), `ff0e2ee4` (`C70B-ATTACH-USAGE`), `e4cd6f38` (`C70C-WORLD-COMPUTE-PSO`), and `7888bf31` (`C70D-WHOLE-HEAP-BIND`) implemented declared argument-buffer binding, attachment-capable texture recreation, survivable compute PSO registration, and whole-descriptor-heap argument-buffer binding (`DescriptorHeapRefV3`).
- **Empirical Lesson & Verified Progression:**
  - Consultation `ESC-20261202-160225` rejected blanket zeroed placeholders — subsequently proven right empirically when an 8-byte zero heap itself triggered `code=3 PageFault`.
  - Earlier boots showing `gpu_fault_summary errors=0` were properly invalidated as coverage gaps (they never reached a 20+ pass scene frame). The strict acceptance gate is now fixed: **`errors=0` AND `sample_failures=0` in a boot sampling 20+ scene passes with non-zero pixels**.
  - Scene depth progressed from `0 → 34 → 42` scene passes and `289 → 472` draws (`c70-wholeheap1`), and the title broke past the dark wait screen into the live opening scene on screen.
- **Exact Remaining Gates for Cycle 71:**
  1. `heap_unresolved kind=sampler class=no_allocation` (`11`) + `heap_empty_bound kind=sampler` (`8`) — sampler heap backing allocation not registered in shared memory.
  2. `heap_unresolved kind=resource class=over_cap count=1` (`5`) — resource heap exceeds per-bind descriptor cap.
  3. New fault class: `code=2 Caused GPU Hang Error (kIOGPUCommandBufferCallbackErrorHang)` on `compute#0` (requires recording compute pipeline ID at `setComputePipelineState:` in the fault recorder).
  4. Visual observation on the opening scene: intermittent flickering (disappearance + brief correction of geometry/text extrusion), pointing to a CPU↔GPU dynamic buffer/fence synchronization or snapshot retain-evict race (`FRAMES_IN_FLIGHT = 3`, `device.rs:21991`).

### Cycle 71 (`cycle-71`, `66b7f513`..`3839ae67`) — Named Fault Attribution, Real Fence Retirement & the Cost of a Whole Heap
- **Hypothesis under test:** cycle 70 left three separate defects whose counters were unambiguous but whose *identity* was unknown - an unresolved sampler heap, a resource heap past the per-bind bound, and a GPU fault the recorder could only name as `compute#0 pipe=0`. The cycle's premise was that naming the offending pipeline and making the heap path honest would let the next boot separate a *binding* defect from a *synchronization* defect.
- **Attribution (root causes proven, not assumed):**
  - **`pipe=0` was an instrumentation gap, not a driver fact.** Encoders are created before a pipeline exists, so the label was formatted with `pipeline_id = 0`. `note_encoder_pipeline` / `note_encoder_shader` now update the live encoder's label and its `faulted=`/`trail=` row when the real pipeline is set, and the wire id is threaded into every prepared op (`PreparedDispatch`, `PreparedComputeOp::Pipeline`, `PreparedV3Dispatch`, `DispatchIndirect`, the indirect render path) plus the render, registry and indirect kernels. Fault lines now read `pipe=<id>` and `shader=<16 hex>` or an explicit `?`, never a fabricated zero.
  - **The bound-buffer list is the decisive datum.** The first fault now carries `bufs=<address>@<length>`; the faulting compute binds `…@40`, `…@1680` and **`…@8`**, and the eight-byte binding is the empty whole-descriptor-heap placeholder. The shader dereferences descriptors read from a buffer that holds none.
  - **The resource heap was refused by a byte budget, not a descriptor cap.** Identity words show `count=1,245,184`, `stride=32`, `gpu_base=0xe1b0000`, `offset=0x9300000`: `1,245,184 × 32 = 39,845,888` source bytes against a `32 MiB` read bound (whole-heap entries are 24 B, so converted is 29.9 MiB).
  - **The sampler heap is genuinely unshareable in place.** `start=0xd42d240`, `count=128`, `stride=16`, `allocation_matched=false`, no containing mapping among 6,732 registered mappings. Wine/Win64 probes show a mid-64 KiB `at` exists only as a sub-commit of a plain reservation; the window cannot be re-reserved (`87`), the sub-commit cannot be released (`487`), and `MapViewOfFile3` needs a 64 KiB base (`1132`). No page-window share view can reach `Shared` without stealing live neighbouring commits.
  - **One real synchronization defect was found and fixed.** A live session with no fence page published every pending signal at submit *acceptance* while the transport is asynchronous (ADR-017), so a title could overwrite a buffer the GPU still read. A live session now holds those signals; only a disconnected session completes immediately. The competing hypotheses - global sequence misordering across queues, present ordering, retire lifetimes - were **refuted with tests**, not argued.
  - **The guest identity seam was dropping information.** `CreatedRangeResolver` did not forward `mappings()` (so the title memory map was never sent and the heap diagnostic read `mappings=0`) and bypassed `resolve_prefix`; both now delegate, and every heap refusal prints the resolver reason, the mapping count, the containing allocation and the registration class.
- **Reverted experiment (negative result, measured):** sizing the whole-heap budget for the measured heap (`2^21` descriptors, 32 MiB converted, 64 MiB read) removes `over_cap` but converts 39.8 MB and rebuilds 29.9 MB per bind. `c71-armed2` never crossed the consent page: host p95 **226.7 ms** and **16.4 fps** against `4.07 ms` / `123.7 fps` in the same-window control, with 13,246 submissions instead of 64,511. `errors=0` in that boot is a **coverage gap**, not a fix - the same trap cycle 70 documented. Reverted in `3839ae67`; the budget is only viable once a converted heap is cached and invalidated by an explicit guest signal (ADR-C71-5).
- **Measured on Apple M4 Max (`diag`, 1280×720, 540 s armed boots, `VICTORY_METAL_GPU_FAULT_TRACE=1`, framegraph probe `every:600`):**

  | boot | consent | presenting | host p95 | GPU faults | hang records | first fault | world frame |
  |---|---|---:|---:|---:|---:|---|---|
  | `c70-wholeheap1` | crossed | 2,832 | 3.60 ms | 41,317 | 3 | `compute#0 pipe=0` code=2 | 42 passes / 472 draws |
  | `c71-armed1` | crossed, f2040 | 2,490 | 3.14 ms | 20,876 | **0** | `compute pipe=14969` code=3 | 31 passes, 18 sample-failed |
  | `c71-armed3` | crossed, f1980 | 2,440 | 3.12 ms | 21,743 | **0** | `compute pipe=14467` code=3 | **47 passes / 330 draws**, 21 sample-failed |

  Opening-screen frames now sample cleanly (`frame 600/1200/1800`: 4 passes, every drawn pass measured, `0` sample failures, `max_rgba=249,249,249` for the UI text). The `SubmissionsIgnored` cascade that follows the single address fault is what empties the world frame's readbacks.
- **Tests and validation:** `victory-metal --lib` 937, `victory-gpu --lib` 697, `victory-hle --lib` 89; new hardware tests `c71_sampler_heap_gpu` (1), `c71_fault_attribution_gpu` (2), `c71_fence_sync_gpu` (3), `c71_pipe_wire_gpu` (2); new guest tests `c71_heap_identity` (3), `c71_heap_mapping` (3). Full matrix in `.swarm/logs/c71-validation-*.log`.
- **Open gates (precise, costed):**
  1. **Cache the converted whole heap.** One conversion of the measured heap costs ~200 ms; it must be built once per heap identity and invalidated by an explicit guest dirty/version signal, otherwise either the budget stays too small (empty heap, address fault) or the host runs at 16 fps.
  2. **Sampler heap sharing.** Either placeholder-backed reservations (so a sub-commit can be mapped as a share view) or a guest-converted heap field in the wire; the in-place page-window route is proven impossible on this host.
  3. **Sampler entry identity.** Whole-heap sampler entries carry a content hash; the converter's sampler handle layout was not verified, and it is unreachable while the heap cannot resolve.
  4. **World readbacks.** With the address fault removed, the 45+ pass world frame must reach `sample_failures=0` and non-zero pixels, which is the cycle-70 gate unchanged.

### Cycle 72 — Versioned Whole Heaps and Bindless Sampler Readback

The experiment tested two causes identified in Cycle 71. A resource heap with 1,245,184 entries occupied 39,845,888 guest bytes and exceeded the legacy conversion budget. Raising that budget in Cycle 71 rebuilt the heap at each bind and raised host submission p95 to 226.7 ms. The sampler heap occupied a small sub-commit that Wine could not export as an aligned share mapping. Its legacy host conversion also wrote a content key where the Metal Shader Converter ABI expects a device resource ID.

**Resource heap architecture.** At command-list execution, the guest compares current descriptor records with the last snapshot for that heap. The existing write watch supplies dirty ranges where available. With write watch disabled under Rosetta, the guest reads the mapped span and compares pages before decoding changed slots. Both paths cover descriptor API writes and direct copies into guest memory. Typed Wire v3 updates carry heap identity, monotonic versions, changed slot indices and explicit clears. Stream metadata is consumed before GPU work validation, so an unrelated GPU command refusal leaves the descriptor stream version intact. A reconnect invalidates the guest snapshot for the next execution.

The host retains the converted Metal buffers and the stride table across frames. Clean binds reuse the current replica. Dirty binds patch the stale indices of an idle replica. When an older version remains in flight, a separate replica holds the new version and the existing completion watermark protects the previous buffer and resource references. The full view allocation includes the translator's reserved null buffer slots and the per-index stride table at `t255`. Existing per-table and guest-VA namespaces retain precedence on stages that use them. The protocol is additive to Wire v3 and preserves frames that omit the new opcode.

**Sampler heap architecture.** The guest sends changed records for the sampler heap using its geometry as identity. This route needs no mapping of the sampler heap itself. The host resolves the registered sampler to `MTLSamplerState.gpuResourceID`, enables argument-buffer support and writes the ID through the existing 24-byte Metal Shader Converter table encoder. The registration key continues to identify content on the wire. The registered shape currently represents min/mag filtering and address modes. Comparison, anisotropy, border values, and full mip/LOD behavior remain outside that shape. [Apple argument-buffer documentation](https://developer.apple.com/documentation/Metal/managing-groups-of-resources-with-argument-buffers?language=objc)

**Hardware measurements.** On Apple M4 Max using the optimized `diag` profile and `MTL_DEBUG_LAYER=1`, two submissions read `0xDEADBEEF` and `0x1234ABCD` through view index 1,245,183 before waiting on either submission. The output also required a four-byte stride at the same `t255` index. The pixel test sampled an uploaded RGBA8 texture through sampler index 2,047 and returned `[32,48,80,255]` with the linear sampler and `[16,32,64,255]` after a one-slot update to point filtering. Across 32 sparse full-capacity iterations, p95 was 20.042 µs for cold materialization, 0.208 µs for a clean bind, and 0.709 µs for an update to one slot in a retired replica. These host measurements exclude guest capture, IPC and GPU execution. Cold cost with a dense population remains unmeasured.

**Live acceptance.** Six trials were configured for 540 s with optimized Windows and ARM64 binaries, a 600 s guard, the GPU fault recorder and framegraph sampling every 600 frames. Every guest exited early. The resource and sampler roles bound their whole heaps with zero observed host-side unresolved or eight-byte fallback events in the opening workload. The first trial recorded one compute hang at pipeline 15039, sequence 3969, with 3,072-byte and 1,296-byte entries in the fault buffer list. The next trial added the stride table and translator null entries and ended at a guest null write after consent. The third trial added page-level comparison and stable compute content attribution. A private window PNG shows the opening interface with horizontal streaking. A short-pulse input walkthrough triggered the consent transition in that trial, while the automated driver's verdict remained negative. The fifth trial disabled the separate continuous scene probe and retained the required framegraph probe. The sixth reduced guest logging while retaining shader offload counters, heap capture telemetry, the fault recorder and the same framegraph probe. The guest reproduced the null write with zero observed GPU faults and zero local shader offloads. The launcher rebuilt the x86-64 converter helper before execution in trials one and six. The Windows and ARM64 hashes matched in each before-and-after pair. The converter rebuild prevents either trial from qualifying as binary-identical.

| Boot | Automated consent | Identical artifacts | Presents | Host p95 / p99 | GPU faults | Probed passes / failed samples |
|---|---|---|---:|---|---:|---:|
| `c72-armed1` | crossed | converter rebuilt | 1,915 | 1.321 ms / 183.098 ms | 1 hang | 10 / 0 |
| `c72-armed2` | crossed | yes | 1,788 | 1.340 ms / 192.602 ms | 0 | 8 / 0 |
| `c72-armed3` | negative automated verdict | yes | 5,644 | 1.317 ms / 2.026 ms | 0 | 26 / 0 |
| `c72-armed4` | crossed | yes | 3,451 | 1.274 ms / 159.214 ms | 0 | 14 / 0 |
| `c72-armed5` | crossed | yes | 3,412 | 1.377 ms / 166.089 ms | 0 | 14 / 0 |
| `c72-armed6` | crossed | converter rebuilt | 1,775 | 1.327 ms / 186.117 ms | 0 | 6 / 0 |

The fifth trial had zero local shader offloads and sampled at most four scene passes in a single frame. At frame 1,200 it measured 12,288 nonzero pixels across the sampled passes. One alpha-only attachment was skipped because the probe lacks readback support for its format. The full opening-interface surface had 3,620 distinct RGBA values and 32 luma buckets at 3840 × 2160, with minimum `[0,0,0,255]` and maximum `[249,249,249,255]`. The fault-free traces cover that workload. The guest telemetry recorded six refused submissions, 191 refused compute dispatches and zero refused indexed draws. Its last compute refusal used a buffer argument index outside Metal's 0–30 limit, a refusal also recorded in Cycle 71. The compute hang did not recur, and the later trials did not exercise the deferred-world path that produced faults in Cycle 71. The guest null write matches the earlier termination marker in the engineering devlog. The fifth boot logged five concurrent threads exceeding 1 s of accumulated first-bind time at its last frame, with individual maxima of 226–452 ms. The trigger for the termination remains unverified. Cycle 71's deferred-world frame and lit-world pixels remain unverified in Cycle 72.

Resource snapshot telemetry distinguishes rejected guest records from host heap-identity failures. The fourth trial's first snapshot converted 41 entries and reported 327,639 unresolved records with write watch disabled. A later read-only census identified large repeated record classes with zero buffer length or addresses outside the supported title VA range. The final build handled zero-length buffer records as empty and reused decoded duplicate records within a snapshot. Its initial view snapshot took 89.4 ms and converted 41 entries with 13 unresolved. The 128-entry sampler snapshot took 3.0 ms and converted 11 entries with zero unresolved. Raw textures without a registered Metal view and stages that require both direct indexing and an overlapping translated namespace remain gaps in exact descriptor coverage. The Rosetta fallback still reads the span to identify changed pages. Converted replicas retire by GPU fence, while distinct cached heap identities remain resident for the session.

**Validation.** The Windows diagnostic guest and native ARM64 `victory_metal_host` built successfully. Both targets passed `--all-targets` checks for the shader, GPU, Metal and HLE crates.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 458 | 0 | 5 |
| `victory-gpu --lib` | 697 | 0 | 1 |
| `victory-metal --lib` | 937 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

The serialized Metal debug-layer sweep executed 107 integration suites. It recorded 90 passes, 16 failures and one partial run. The two whole-heap readbacks and the preceding cycle's seven Metal regression suites passed. The 16 failing suites and the partial depth-stencil proof reproduced on the clean `02ed9816` baseline with matching assertion signatures and partial reason. This leaves the expanded integration sweep non-green on both revisions. The full-capacity cache benchmark passed separately under the debug layer. The final process census found zero surviving Wine, guest, native host and converter processes, and the GPU lock was free.

### Cycle 73 — Watchdog Attribution, Load Throughput and Descriptor Evidence

The cycle tested three Cycle 72 assumptions: that the early guest null write was a host defect or a GPU fault, that the whole-heap `unresolved=13` were raw textures, and that the opening-screen bands came from the rect-list expansion. All three assumptions proved wrong, and each was replaced by a measured cause.

**The null write is a deadline, not a crash.** Both Cycle 72 armed boots faulted at `victory-image+0x23cf683` with an identical register shape (store to `0x0`, `rsp=0x262fe50`). The site is the title's own self-terminate store, already decoded in the Cycle 56–58 records as the far end of a timing predicate. `c72-armed5` measured 130 first binds of at least 100 ms on frame 3413 between `at_ms=194208` and `224369` — a 30.2 s window with no present and a 584 ms maximum — while `c72-armed3`, which never entered the load, presented 5,644 frames without faulting. The gate is therefore a latency budget, not a null-handle fix.

**The load's state-lock holder was the residency walk.** A Cycle 72 host summary named the device state lock as the dominant wait (`state_lock=160,966 ms` of `request=191,766 ms`; slowest bind 199 ms) but not its holder. New timing buckets measure the hold rather than the wait (`submit_hold`, `register_hold`, and the nested `residency`, `encode`, `backpressure` spans), with one bounded `pipeline_hold_slow` line per hold over 75 ms and one `pipeline_hold_attribution` line after 2 s of accumulated submit hold. The holder is `sync_residency`: every submission re-added every live buffer and texture to the persistent residency set while the guard was held, and the set deduplicates with a linear scan, so the hold grew with the square of the world's live resources. The transport now records which wire handle was handed over as which raw object and adds only new or replaced ones; the resulting set and append order are unchanged. On the real host path (2,048 buffers and 256 textures, six registration threads contending with a live submit thread) the median submission hold fell from **8,334 µs to 501 µs (16.6×)** and the large-set registration rate rose from **50,056 to 150,816 per second**, closing the small/large throughput ratio from 0.292 to 1.05.

**The pipeline key was hashed whole under the same lock.** `PipelineKey`'s derived `Hash` hashed the canonical blob — one library per stage, up to about 160 KB in a live world load — on every registry lookup and insert inside the state-lock critical section. The canonical bytes are now shared behind an `Arc` and `Hash` covers only the stored 32-byte BLAKE3 digest, while `PartialEq` still compares the exact bytes, so a digest collision can only bucket two keys and never accept one. Caller keys are validated against their inputs in place instead of being re-derived and re-hashed. A world-load-shaped burst of 800 pipelines with two 32 KiB stages costs **388 µs against 230,510 µs (594×)**; a 512-re-registration Metal burst falls from 13 ms to 4 ms.

**The rect-list fourth corner was read at the wrong offset.** The expansion synthesized `p3 = p0 + p2 - p1` from bytes 0..8 of each vertex, but the standing colour-first UI layout puts `R8G8B8A8_UNORM` at 0 and the position at 4, so the kernel read the colour word as the position's x and wrote the synthesized y over position.x. Carrying the installed layout's position offset through the CPU expansion and the compute kernels changes a synthetic colour-first rect list from **172/320 to 320/320 exact pixels** under `MTL_DEBUG_LAYER=1`. The live bands survived that fix, which proved they are a different primitive: the direct indexed vector-glyph text pipeline, whose 68-instruction vertex program reads a second constant-buffer table entry at `+0x20` while the draw binds one 32-byte descriptor, so the projection is the constant buffer's own data reinterpreted as floats and one vertex leaves the viewport. The fix belongs in the translator's lowering or the table-read census.

**The unresolved count is now evidence, not a number.** The whole-heap snapshot returned only `unresolved=13`; its resolver now returns a bounded reason and the first snapshot can print a per-class census and up to 32 per-slot lines under `VICTORY_METAL_HEAP_SLOT_REPORT`. A live boot decomposed the 13 into **10 descriptors that name neither a buffer nor a texture, 1 null constant-buffer descriptor and 2 raw buffer ranges that do not resolve** (converted 41, capture 79.1 ms). No unresolved slot was a raw texture with a live object, so the accompanying resolution path — which registers an unregistered live texture named by a raw image descriptor — correctly leaves this boot's count unchanged. A separate defect was found and fixed in the same pass: a buffer footprint upload used the resource-relative offset instead of the in-allocation offset (share-window page, in-page byte, footprint and first row), so a buffer placed partway into a share file landed at the wrong bytes.

**Live measurements (Apple M4 Max, optimized `diag`, 1280×720, 540 s window, 600 s guard, GPU fault recorder armed, framegraph probe `every:600`).**

| boot | consent | presents | host p50 / p95 / p99 | GPU faults | failed samples | outcome |
|---|---|---:|---|---:|---:|---|
| `c72-armed5` (baseline) | crossed, f3300 | 3,412 | 0.005 / 1.377 / **166.089 ms** | 0 | 0 | watchdog kill after a 30.2 s load stall |
| `c73-armed1` | not crossed | 2,940 | — | 0 | 0 | load never finished; no exception in 540 s; 13 unresolved attributed |
| `c73-armed2` | **crossed, f3600** | 3,633 | 0.004 / **0.992** / **2.863 ms** | **0** | **0** | window p50 33.9 ms; died on a world-load read fault |
| `c73-armed3` (final, binary-identical) | **crossed, f3600** | 3,672 | 0.005 / 2.169 / **4.000 ms** | **0** | **0** | 60 heap entries resolved, 13 still attributed; same read fault at `+0x4e9b54a`, now reading `0x7520` |

`c73-armed2` is the first Cycle 73 boot to cross the consent page, and it removed the 166 ms tail entirely (`p99 2.863 ms`). It then ended on `victory-image+0x4e9b54a`, a read of `0x7e0000957e00060d` (`rcx=0x7e0000957e000601`, a two-dword value used as a pointer) during the world upload, with 13 refused submissions (all `invalid-argument`, `Metal buffer argument index must be below 31`) and 24 refused indexed draws. Its command-drop census names the remaining world gaps: 69 compute `missing_pipeline`, 56 unresolved translated table entries, 19 draws with no render targets, 8 unexpressible descriptor tables, 8 global UAV barriers, 8 unresolved compute root views, 8 unexpressible readback footprints and 7 upload buffers with no host-visible share backing. The compute class is now a named refusal that keeps `E_FAIL` and reports whether a compute PSO bind was refused or no PSO was bound at all; the upload and readback classes report their operands (format, box, pitch, offset, destination range) instead of “is not expressible”.

The final boot `c73-armed3` is the only binary-identical one of the cycle: three artefacts hashed identically before and after, consent crossed at frame 3600, `host p95 2.169 ms` and `p99 4.000 ms` against the `166.089 ms` tail it replaced, `0` GPU faults and `0` failed samples, and the whole-heap view snapshot resolving 60 entries (from 41) with the same 13 attributed unresolved. It ended on the same `+0x4e9b54a` read, now of `0x7520`, with 71 refused submissions (58 `invalid-argument`, 13 `missing-pipeline`) and 297 refused indexed draws — the world path attempting more work than `c73-armed2` before the same failure.

**Negative results.** The rect-list offset fix, correct and proven in isolation, did not remove the visible bands. The throughput fix alone did not finish the load: `c73-armed1` (before it) ran at 5.4 fps and never crossed consent, and `c73-armed2` (after it) crossed consent with a 33.9 ms window p50 but still died before the deferred world frame. Widening the whole-heap budget remained reverted from Cycle 71 and was not retried.

**Validation.** Both `diag` binaries build and the four standard suites pass. The serialized Metal sweep runs every listed suite under `MTL_DEBUG_LAYER=1` inside the GPU lock.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 458 | 0 | 5 |
| `victory-gpu --lib` | 698 | 0 | 1 |
| `victory-metal --lib` | 941 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

**Open gates.**
1. The world-load upload path: staging bytes in committed, non-share-backed title memory are refused (7), and texture-to-buffer readbacks have no Wire v3 command (8). Either needs share-backed upload heaps or a new wire opcode with a device encoder.
2. The read fault at `+0x4e9b54a` follows those dropped uploads; it must be re-measured once the uploads land.
3. The `+0x20` table read in the vector-glyph vertex program: lower it as a data read or bind the descriptor the program names.
4. The 56 unresolved translated table entries and 19 draws with no render targets remain world-load coverage gaps.
5. Residency bookkeeping grows with the resources ever registered in a boot, and the one-time catch-up sync after a mass registration is still quadratic.

### Cycle 74 — World Uploads, the Glyph Descriptor and Zero Refused Submissions

Cycle 73 left seven named drop classes and two visual refusals. Cycle 74 closed four of them with tests, reversed one Cycle 73 conclusion, and moved the frontier from the world load to the title's own first-run flow.

**The world-load copies now land.** Three changes, each additive and byte-exact. A `CopyTextureRegion` whose staging bytes live in committed, non-share-backed guest memory used to be refused because no share allocation could be named; the guest now copies exactly the footprint into a fresh share-backed range and names that, keeping the pitch and box so the bytes land unchanged (`85fc0db5`). A texture-to-buffer readback had no wire command at all; Wire v3 gained the additive opcode 56 (`CopyTextureToBuffer`) with a host blit that validates the nil buffer, zero or overflowing pitches, and the source box before any encoder, and refuses a destination that is not a CPU-visible shared buffer without writing (`52e8b27f`, `7444641c`, `7753d70a`). The 480-row `source box outside its subresource` class was the guest's own arithmetic: the source origin was the destination `(x,y,z)` and the source check compared `x + (right − left)` with the source extent; the box's own `left/top/front` is now used.

**The compute refusals were a missing initial bind.** `ExecuteIndirect(dispatch)` refused with `no compute pipeline was bound on this list generation` 2,097 times in one boot. The producer's continuation handling was already correct — a bind before a capacity split is re-emitted in the continuation, proven by new tests — but D3D12's initial pipeline (`pInitialState` passed to `CreateCommandList`/`Reset`) never reached the producer at all: 87 distinct compute PSOs were first-bound without any translation line, and 220 lists logged the refusal. `CreateCommandList` and `Reset` now bind the non-null initial PSO through the same path an explicit `SetPipelineState` uses, and `Reset` still clears the previous generation first (`4da2b3c4`). The 25 `Metal buffer argument index must be below 31` refusals were one operand, `index=65284` (`0xFF04`, the wire's compute user-data stage address) reaching `setBytes:atIndex:` because the title recorded root constants before the pipeline that declares them; a stage-addressed write is now deferred to the pipeline selection and applied through the reflected argument buffer by one helper shared with the direct path (`c369e11a`).

**The glyph band was descriptor reach, not lowering.** Cycle 73 concluded the indexed vector-glyph program's `+0x20` read was constant data mis-lowered as a descriptor. Cycle 74 reproduced the published instruction shape and measured the opposite: the tracked address names the table root parameter at byte `0x20` with no computed term, and the loaded dwords are consumed as the descriptor of the following `s_buffer_load_dwordx16 … 0x160`. The guest's own audit shows the run is one CBV descriptor whose data block begins at `base+0x20`; at that address the dwords decode to an address outside the resource heap, and the guest's read of `record+0x80` faulted as reserved, never committed. Per-draw handles are exactly `0x620` apart, one 32-byte descriptor followed by the 0x600-byte block, so the block starts at the next descriptor slot by construction. When a translated-table request's slot is the first byte of a buffer the same root table already enumerated, the guest now resolves it to that bound descriptor instead of decoding record bytes as an RDNA 2 descriptor; any other slot keeps the named gap (`1d2b46ad`, proof `d5189a11`: `case=fixed right_edge=0 left_edge=0 interior=64/64`).

**Live measurements (Apple M4 Max, optimized `diag`, 1280×720, 540 s window, 600 s guard, GPU fault recorder armed, framegraph probe `every:600`).**

| boot | artifacts | presents | host p50 / p95 / p99 | GPU faults | failed samples | refused submissions | outcome |
|---|---|---:|---|---:|---:|---:|---|
| `c73-armed3` (baseline) | identical | 3,672 | 0.005 / 2.169 / 4.000 ms | 0 | 0 | 71 | died at `+0x4e9b54a` in the world load |
| `c74-armed1` | converter rebuilt | 8,281 presents observed | not summarised | 0 | 0 | 0 | invalid: stopped by the 300 s guard default, the orchestrator's omission |
| `c74-armed2` | **identical** | **15,556** | 0.003 / 0.698 / **0.910 ms** | **0** | **0** | **0** | five first-run wizard pages, then the privacy page with Confirm disabled |
| `c74-noreadback` (control) | converter rebuilt | — | — | 0 | 0 | — | same wizard with the readback disabled: the readback is not the cause of the flow change |

`c74-armed2` encoded every compute dispatch it attempted (15,488/15,488, zero placeholders, down from 6,205) and logged 11 named refusals in total, all one class, against a peak of 2,097 the cycle before. Window frame time is vsync-bound at 33.4 / 35.8 / 37.1 ms. The 28 framegraph samples are all non-zero but they are first-run UI passes, so the strict world gate is unchanged and open.

**Negative results.** The three landed classes are zero on `c74-armed2`, but that boot never reached the deferred world pass, so they are not a world verdict. The GPU-proven glyph fix does not remove every band: the privacy page still measures three stretched rows, so a second text path or a second table shape remains. `c74-armed1` was invalid because the boot runner's guard defaults to 300 s and the window needed the full 600. The readback was tested as the cause of the new first-run flow with a runtime control and cleared.

**Validation.** Both `diag` binaries build; the four standard suites and every Cycle 74 GPU proof pass, with the Cycle 66–73 regressions, under `MTL_DEBUG_LAYER=1` inside the GPU lock.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 460 | 0 | 5 |
| `victory-gpu --lib` | 707 | 0 | 1 |
| `victory-metal --lib` | 941 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

The matrix ran 23 steps and all passed, including `--all-targets` for both targets and `git diff --check`.

**Open gates.**
1. The consent page's checkboxes stay unchecked and Confirm stays disabled under the blind keyboard walk, while the right-hand policy panel and the `SCROLL` hint that `c73-armed3` rendered are absent. The likely mechanism is the 4.5× frame-rate increase changing which UI frames the wall-clock-paced walk lands on. The world frame needs a pointer-capable or frame-delta-paced walk before it can be re-measured.
2. The 13 `color-format-mismatch` refusals are a packed `B4G4R4A4` surface named where the G-buffer pipeline declares `RGBA8` with `view_format=0`, and the 33 unrenderable attachments are one handle at `BC1_RGBA_sRGB`. Both are fail-closed with bounded decision lines; whether they are stale handles or wrong view formats needs a boot that reaches a world pass.
3. The privacy page's three band rows: the descriptor-reach rebind does not match that text path.
4. Residency catch-up after a mass registration is still quadratic.

### Cycle 75 — Deterministic Consent and Cold World Load

The working hypothesis was that reliable input would expose the post-consent workload on Cycle 74’s upload and readback path. The earlier driver delivered blind, wall-clock pulses through a page shared with the host window’s input code. The host could publish a focus reset between a scripted press and the guest poll. An isolated diagnostic page gave the script sole ownership of its page writes. It waited for the guest to observe and release each pulse and used PNGs to recognize the calibration and privacy pages. The successful walk used controller navigation and verified departure from the privacy page after Confirm across three captures. The individual checkmarks were too ambiguous to verify by pixel classification. The first two 540 s trials stayed at consent. A manual retry in `c75-armed3` reached loading with the wrong success token for the runner. `c75-armed4` reproduced the crossing automatically and recorded it against the most recent framegraph probe.

**ADR-C75-1 — Diagnostic controller input.** `86e92f4739677dc254f27b106c690880141a0cc1` lets a diagnostic Win64 boot route shared-page input through the existing gamepad path without a second keyboard reading. The environment switch is opt-in. The existing diagnostic input test passed under Wine and verified gamepad-only delivery.

**ADR-C75-2 — Block-row readback bounds.** `762169f5bd971b9e40356cac6a57a0b22d04c801` makes upload and Wire v3 opcode 56 use the same format geometry. The host used texel height to check the destination span of compressed readbacks, rejecting tightly bounded legal ranges. The BC1 hardware regression copies an 8 × 8 region with a 32-byte destination pitch into an exact end-of-page range and checks the compressed bytes and padding under Metal API validation. Its connection to the earlier world-load read exception remains unverified.

**ADR-C75-3 — Indexed residency membership.** `8990c5a74bc5ef788c94dedb5feb2c9686fa1207` preserves ordered ownership of Metal allocations while indexing pointer identity. The Cycle 73 change limited the number of additions to new or replaced objects. Each addition still scanned every resident object. `c75-armed4` measured a 162 ms residency hold at 37,490 allocations. A Metal API validation test registered 16,384 textures and two buffers, checked a 4,096-byte GPU copy and verified the stable allocation count. The first submission took 14,939 µs and the repeated submission took 710 µs. Those measurements cover the regression workload. The earlier live hold involved a larger set.

**Post-consent load.** The binary-identical `c75-armed3` and `c75-armed4` runs passed the consent page and reached a black loading surface. The guest then hit the Cycle 73 no-present watchdog at `+0x23cf683`. The gap from the last present to the exception was about 30.8 s and 31.0 s respectively. The host completed 4,129 and 4,040 pipeline registrations during those gaps. A sample of the fourth run saw native mesh PSO construction on the host. One timed request included 552 ms of PSO construction. These observations identify work in the stall interval. The dependency that blocked the next present remains unverified. The earlier read exception at `+0x4e9b54a` was absent from both runs.

**Negative results.** `c75-armed1` omitted the framegraph probe and rebuilt the guest between artifact checks. During `c75-armed2`, candidate builds replaced the diagnostic artifacts before the final hash. Neither run supports a binary-identical comparison. Its checkbox classifier also failed to distinguish the state that allowed Confirm. The automated walk verified page departure in the following runs. UI probes counted up to 55 passes before consent, which prevents treating a pass count alone as evidence of the world. The privacy-page census reproduced the same three edge bands after the Cycle 74 glyph change. The exact draw or descriptor responsible for the remaining bands remains open.

**Live measurements.** Apple M4 Max with 16 CPU cores and 64 GiB, macOS 27.0, optimized `diag` on both sides, a 1280 × 720 host window and 3840 × 2160 probe surface. Cycle 75 used a 540 s requested window, a 600 s guard, the armed GPU error recorder and a framegraph probe every 600 frames. The watchdog ended the post-consent boots before the requested interval.

| Boot | Artifact hashes | Consent | Window presents | Window p50 / p95 / p99 (ms) | Host p50 / p95 / p99 (ms) | Host refused | GPU errors | Failed samples |
|---|---|---|---:|---|---|---:|---:|---:|
| `c74-armed2` | Identical | Stalled | 15,556 | 33.398 / 35.838 / 37.127 | 0.003 / 0.698 / 0.910 | 0 | 0 reported | 0 |
| `c75-armed3` | Identical | Manual retry | 8,782 | 35.601 / 38.124 / 208.847 | 0.005 / 1.068 / 1.151 | 0 | 0 | 0 |
| `c75-armed4` | Identical | Automated | 1,754 | 35.041 / 204.000 / 484.751 | 0.005 / 1.002 / 2.157 | 0 | 0 | 0 |
| `c75-armed5` | Identical | Automated | 1,791 | 35.275 / 201.309 / 447.853 | 0.005 / 1.425 / 2.071 | 0 | 0 | 0 |
| `c75-final` | Identical | Automated | 1,642 | 35.288 / 217.716 / 520.865 | 0.005 / 0.995 / 2.045 | 0 | 0 | 0 |
| `c75-armed6` | Identical | Automated | 1,736 | 35.271 / 208.193 / 401.882 | 0.005 / 1.001 / 1.944 | 0 | 0 | 0 |

`c75-armed5` saved 25 Metal archive entries and captured the same three edge bands at rows 212, 214 and 216 as the historical baseline. The additional draw trace recorded untextured indexed draws with a single 48-byte bound argument in the UI. Attribution to an individual draw remains open. The archive and extra draw trace were temporary runner settings. The cycle recorded zero source reverts. `c75-final` loaded the archive with recording disabled and reduced guest tracing. The archive had zero hits and zero misses, with 16,150 bypasses. The slowest recorded bind took 679 ms, including 564 ms of PSO creation and 114 ms of translation. The final session encoded all 1,935 attempted compute dispatches and recorded zero host-refused submissions or indexed draws. After the last guest present it completed 4,226 pipeline registrations spanning 27.692 s, then exited on `+0x23cf683`. The interval between the artifact hash captures was 146.995 s. The framegraph reported three probed frames, eight probed passes, zero dropped frames, zero failed samples and one unsupported-format skip. The two UI probes with passes each counted four scene passes. The later content crop contained 860,560 pixels with RGB `[0,0,0]`. The final comparable privacy capture still had three bands. No world pass or lit-world PNG was verified. The baseline and final boot covered different phases, which limits direct performance attribution.

`c75-armed6` used eight host translation connections, configured eight converter workers and ran without the archive. It recorded 9,605 ms of accumulated translation across 19,401 requests versus 12,256 ms across 19,023 in `c75-final`. The number of translation-worker calls also differed, 77 versus 126. The control crossed consent and then hit the same watchdog. It completed 4,260 pipeline registrations over 30.733 s after the last guest present telemetry. Changing worker counts alone in that boot configuration did not reach a world pass.

**Validation.** Both `diag` builds, both `--all-targets` checks and the diff check passed. The serialized matrix passed 31 steps. The GPU sweep plus its separate GPU-crate target passed all 61 tests across 23 targets under `MTL_DEBUG_LAYER=1` and the GPU lock. `victory-metal --lib` acquired its own lock. The exact Win64 HLE shared-page input test passed under Wine.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 460 | 0 | 5 |
| `victory-gpu --lib` | 707 | 0 | 1 |
| `victory-metal --lib` | 941 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

**Open gates.** Attribute the post-consent no-present interval through to the waiting guest work and verify the 540 s, 20-plus-pass lit-world gate. Recheck attachment formats, unresolved translated views and tables, draws without a render target and UAV barriers in that workload. The final boot still recorded a peak of 829 named placed-view refusals in one guest census interval. `c75-armed3` also produced a texture-copy subresource-range refusal that did not reproduce in the fourth boot. The world impact of those classes remains unverified. A draw-level proof and a subsequent clean live screenshot are still required for the privacy-page bands.

### Cycle 76 — Aliased Texture Handles, the Heap Capture Cut and the World-Load GPU Fault

Cycle 76 tested two hypotheses. First: the last host refusal on the world path was a texture identity defect, not a copy bug — two live textures can begin at one guest address with different storage, and both registered under that address, so the second shape reached the host with the first one's extent. Second: the execute phase's cost was dominated by re-scanning descriptor heaps that no submission could have read. Both held.

**The aliased identity (`d8fbf656`).** The first storage shape seen at an address keeps the address as its kind-8 handle; a shape that differs in dimension, format, sample count, extent, mip levels or array layers receives a stable synthetic handle above the 40-bit console GPU address space, and every later user of that shape reuses it. A raw image descriptor that names an aliased address resolves through the live objects and selects the candidate whose extent matches the descriptor rather than trusting the address. Copies, CPU-written uploads, presenter installation, copy-destination notes and the pass-attachment note all key on the same native handle, so a pending upload can no longer be taken by the other shape. `texture_address_has_aliases` makes the raw path fall through to object resolution only for addresses that carry more than one shape; single-shape addresses keep the cheaper registered path. New unit tests prove two shapes at one address receive distinct handles, a compatible user shares the first, and a synthetic handle resolves to its own registration; the identity map is cleared with the pending uploads so tests remain hermetic.

**The capture cut (`d8fbf656`).** A submission that carries no draw or dispatch restates no shader binding a heap could serve, so it is no longer scanned; and one `ExecuteCommandLists` call now captures a heap once for the whole list batch instead of once per list. Under Rosetta the 1.24M-slot view heap has no write watch, so each capture compares its whole span; removing captures is the only lever that does not risk a missed byte.

**The earlier Cycle 76 commits.** `8558d5a5` retires native fences without a guest call, polls the shared fence page lock-free and adds a 5 s no-present sentinel. `de6afaf6` serves a colour pipeline through a same-class format variant, removing the G-buffer `[r32float, rgba8unorm, r8uint]` versus `[r32float, abgr4unorm, r8uint]` refusal. `48169309` compares a committed heap span in place after a `VirtualQuery` check and adds the 10 s cumulative execute-phase profiler that made the heap phase measurable. `e8117fb1` preserves texel origins in compressed texture recasts, which removed the last `a texture copy between these formats does not cover one texel per block` refusal, and introduced the `block_to_texel` operand. `461044f6` makes a refused buffer-to-texture copy log its geometry. `dda6a8c2` repairs the Cycle 74 boxed-copy test target that the new operand had broken; no matrix built that target before.

**ADR-C76-1 — Aliased texture identity.** Distinct kind-8 handles per storage shape at one guest address, resolved by the descriptor's extent, with every copy, upload, presenter and attachment key on the native handle.

**ADR-C76-2 — Shader-carrying heap captures.** Only submissions with a draw or dispatch are captured, once per `ExecuteCommandLists` call. Deferred alternative: dirty-range tracking from the backend's own view and copy hooks, because this title also writes descriptor bytes directly and a missed range would silently desynchronise the host heap.

**ADR-C76-3 — Named copy geometry.** A buffer-to-texture copy that leaves the destination extent logs the destination handle, mip, slice, texture width/height/mip count, pixel format, checked level extent and origin/extent before returning the same `InvalidArg`.

**Live measurements (Apple M4 Max, 16 CPU cores, 64 GiB, macOS 27.0, optimized `diag` on both sides, 1280 × 720 window, 3840 × 2160 probe surface, 540 s requested window, 600 s guard, armed GPU fault recorder, framegraph probe `every:600`).**

| Boot | Commits | Window presents | Window p50 / p95 / p99 (ms) | Host p50 / p95 / p99 (ms) | Refused submissions | GPU faults | Consent | Outcome |
|---|---|---:|---|---|---:|---:|---|---|
| `c75-final` | `762169f5`..`8990c5a7` | 1,642 | 35.288 / 217.716 / 520.865 | 0.005 / 0.995 / 2.045 | 0 | 0 | no | `+0x23cf683` before consent |
| `c76-armed3` | `48169309` | 1,822 | 33.360 / 195.431 / 398.320 | 0.006 / 1.650 / 3.612 | 1 | 0 | f1200 | `+0x23cf683` |
| `c76-armed4` | `e8117fb1` | 1,831 | 33.368 / 210.536 / 577.556 | 0.006 / 1.823 / 3.710 | 1 | 0 | f1200 | `+0x4e9b54a` read `0x7e00ff000000003f` |
| `c76-armed6` | `e8117fb1` + capture cut | 2,028 | 33.358 / 196.237 / 1,492.436 | 0.004 / 2.074 / 4.010 | 1 | 0 | f1800 | `+0x4e9b54a` read `0xc` |
| `c76-armed7` | `461044f6` (aliased handles) | 1,806 | 33.359 / 202.170 / 519.755 | 0.004 / 1.810 / 3.702 | **0** | **1** | f1200 | `+0x4e9b54a` read `0xb1c0b67d2ded106c` after one GPU page fault |
| `c76-final` | `dda6a8c2` (final, binary-identical) | 1,834 | 33.367 / 193.348 / 448.228 | 0.004 / 1.810 / 3.823 | 0 | 0 | f1200 | `+0x4e9b54a` read `0x7e00020000b2190c`; the page fault did not reproduce |

Every armed boot crossed the privacy page automatically with the diagnostic controller walk. The post-consent surface stayed uniform (probe at f1800: one luma bucket), so no lit-world frame was captured.

**Heap phase, cumulative over the 10 s execute profile.**

| Boot | Frame | Lists | Heap phase (ms) | Captures | Scan (MiB) | Scan (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `c76-armed3` | 1,822 | 10,137 | 55,683 | 16,629 | 315,986 | 14,574 |
| `c76-armed4` | 1,830 | 10,848 | 37,359 | 18,035 | 342,701 | 15,230 |
| `c76-armed6` | 2,025 | 12,951 | 31,840 | 4,616 | 87,746 | 4,629 |
| `c76-armed7` | 1,803 | 9,776 | 21,474 | 3,818 | 72,545 | 3,758 |
| `c76-final` | 1,831 | 10,017 | 23,671 | 3,891 | 73,951 | 3,829 |

The in-place committed-span comparison took the per-capture cost from 3.35 ms to 2.07 ms; the capture cut then removed 79 % of captures and 79 % of scanned bytes without changing what the host receives. At the same frame count (`c76-armed3` f1,822 versus `c76-final` f1,831) the heap phase fell from 55.7 s to 23.7 s (`-57 %`), captures from 16,629 to 3,891 (`-77 %`) and scanned bytes from 308 GiB to 72.2 GiB (`-77 %`).

**What the aliased identity proved.** `c76-armed7` recorded `host_refused_submissions=0` where `armed3`, `armed4` and `armed6` each recorded one `invalid-argument` refusal, and `armed4`'s was exactly `buffer-to-texture copy exceeds the destination extent`. The guest already refuses an upload box outside its own subresource, so only a host texture smaller than the guest description could produce that refusal.

**New frontier: a post-consent GPU page fault.** `c76-armed7` reached the world work with no refused submission and then faulted on the GPU: submission 4007, `kIOGPUCommandBufferCallbackErrorPageFault`, on a render encoder whose pipeline `13209` the guest had registered as a mesh stage ten seconds earlier; the recorder attributes no shader hash to mesh pipelines. Metal reports no fault address. The guest died at `+0x4e9b54a` ten seconds later reading `0xb1c0b67d2ded106c`. Disassembly of the guest image at that RVA shows a container capacity walk (`mov 0xc(%rcx),%eax` with `rcx = [r15+8]`) whose list payload is garbage — the same site Cycle 73 read `0x7520` and Cycle 74 read `0x7e0000957e00060d` from. `c76-armed7` encoded 28,019 of 28,681 attempted compute dispatches with 1,098 counted placeholders and zero refused draws. The fault did not reproduce in the final binary-identical boot `c76-final`, which recorded `errors=0` across 8,676 encoded passes and 31,908 of 32,758 encoded dispatches, then died at the same `+0x4e9b54a` read of `0x7e00020000b2190c`. The page fault is therefore intermittent, not a fixed part of the post-consent path.

**Negative results.** The capture cut changed cost, not any refusal class. The privacy page still shows stretched text rows: the streak census over `c76-final/shots/shot-0060.png` reports 18 stretched rows in 14 bands (rows 208–218 and 396–524), with rows 212–216 the subset named in Cycles 74–75, so they are not an aliased-texture bind. The post-consent capture `shot-0075.png` reports zero bands. `armed4` and `armed6` each still recorded exactly one refused submission. Whether the page fault is caused by the new identity mapping or merely exposed by reaching the world work is not separated: no control boot of `d8fbf656` with the aliasing filter disabled was run.

**Validation.** Both `diag` builds, both `--all-targets` checks and `git diff --check` passed. The serialized matrix ran 41 steps and all passed, including every Cycle 66–76 `victory-metal` GPU target and every Cycle 66–76 `victory-gpu` target (33 targets, 814 tests) under `MTL_DEBUG_LAYER=1` inside the GPU lock.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 460 | 0 | 5 |
| `victory-gpu --lib` | 711 | 0 | 1 |
| `victory-metal --lib` | 942 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

**Open gates.**
1. The intermittent post-consent GPU page fault on render pipeline `13209` (mesh stage): it fired in `c76-armed7` and not in `c76-final`. Name the binding and separate the aliased-handle mapping from the world work it exposed, with a control boot of the identity change disabled.
2. The `+0x4e9b54a` container walk reads a garbage payload pointer; it follows the GPU fault and is not separately attributable.
3. The privacy page's three stretched rows.
4. `no compute pipeline was bound on this list generation` remains the largest named refusal (1,286 in `c76-armed7`).
5. Residency catch-up after a mass registration is still quadratic.

### Cycle 77 — Post-Reset Compute Continuity, Mesh Fault Identity and the World-Load Host Stall

**Cycle 77 commits on `integrate/metal-arm64`:** `1fe5a9d5` (mesh fault shader identity), `5139898a` (merge), `71dbceb7` (named-only glyph descriptor reach), `1f121e37` (merge), `f3b312e0` (compute continuity test), `0e1c3b7d` (merge), `c25b9997` (post-Reset compute carry), `88da045e` (merge), and the Cycle 77 documentation commit at the branch tip.

Cycle 77 started from three claims. The first was that the `+0x4e9b54a`
container walk was the single crash between the post-consent load and a lit
world. The second was that Cycle 76 had regressed the white highlighted
selection bar from a bounded rectangle to the full window width. The third was
that the 1,286 `ExecuteIndirect(dispatch): no compute pipeline was bound on
this list generation` refusals were a producer state-tracking defect. Two of
the three claims survived contact with evidence; the second did not.

**The selection bar was never a regression.** `c75-armed2/shot-0108.png` is the
same legal page as `c76-final/shot-0045.png`, and it already showed the bar
running from x = 22 to x = 1280. The clean 500-pixel rectangle in
`c75-armed2/shot-0527.png` belongs to a narrower selection widget on a
different page. The bar and the text streaks therefore share one mechanism — a
vector-glyph vertex projected far to the right — and that mechanism is not a
Cycle 76 change. No Cycle 76 commit was bisected, because there was nothing to
bisect.

**Named-only descriptor reach (`71dbceb7`).** The indexed vector-glyph vertex
program reads its projection through descriptor-table entry 1 at byte `0x20`,
while the guest enumerated a single 32-byte record. The Cycle 74 fallback reads
`handle + 0x20`, which is the per-draw constant block, so record bytes were
decoded as a descriptor and the projection became garbage. The new rule
resolves the committed record at a named slot only when that record's own
target proves it names mapped guest memory; otherwise the Cycle 74 bound-buffer
reuse applies, and unnamed entries stay unbound. The reach is bounded twice: to
named indices, and to slots inside the active heap. A unit and Metal test pair
reproduces the live shape — pre-cycle binding `0x101b7a00` (the block), new
binding `0x10190000` (kind `Srv`), finite floats at `+0x160` — and the
pre-cycle control quad sweeps to the viewport edge. **The live streaks did not
change**: the live glyph table's named slot does not resolve as a record, so
the rule correctly keeps the fallback. The census over `c77-final/shots/shot-0060.png`
is byte-for-byte the Cycle 76 result: 18 stretched rows in 14 bands at rows
208–218 and 396–524.

**Post-Reset compute continuity (`c25b9997`).** The refusal requires no bound
compute pipeline, no recorded bind refusal and no placeholder. Continuation
splits, close, flush and abandon all preserve the compute state; only a guest
`Reset` creates a fresh generation. The live evidence is one list at generation
797 issuing indirect compute dispatches on generations where it never binds a
compute PSO. D3D12 leaves command-list state undefined after `Reset`, and the
producer already preserves compute state across continuation splits, so the
reset now carries the last compute pipeline, its placeholder flag and its
threadgroup size into the next generation — compute stage only, per list
object, never graphics or mesh — until the guest binds or clears compute state.
Carried dispatches are counted and logged (first eight, bounded). `c77-final`
recorded `compute_dispatch_carried = 3,235` and the named refusal class fell
from 1,335 to 16 (98.8 %). The 16 residual refusals are generations with no
prior compute bind at all: a truthful drop, not a tracking defect.

**Mesh fault attribution (`1fe5a9d5`).** The mesh registration path now stores
`shader_id` of the entry point for the wire pipeline handle, and the recorder
resolves it when a bind site can name only the handle; an unknown handle still
prints `shader=?`. A hardware test compiles a real mesh pipeline and asserts
`pipe=<handle> shader=<hash>` on the encode trail. Re-reading `c76-armed7` with
the better attribution separated the fault from the identity: pipeline `13209`
was registered as a mesh stage at `03:56:30.246` with
`hash=0f73a9ae763e96e2`, and the fault was at `03:56:32.557` — 2.31 s later,
not the ten seconds of the Cycle 76 report — while the same PSO completed in
another pass of the same submission. The identity is therefore not the trigger;
the binding is. Aliased handles and world-work binding still cannot be
separated without a control boot that disables the aliasing filter.

**Crash forensics and the guest-VM ledger.** The `+0x4e9b54a` read is
`mov 0xc(%rcx),%eax` with `rcx = [r15+8]`, a `{+0 next, +8 pointer, +0x10 u32}`
record in an interval tree whose node always ends 0x18 bytes below a 64 KiB
boundary. Across four boots the control flow is identical and the content
differs, so the slot is stale or uninitialised, not racy. No Rust constant can
emit the `0x7e00…` high dword; it matches a GFX10 `v_mov_b32` encoding, i.e.
the bytes look like a slice of title-compiled shader code, but no
in-repository producer writes guest memory. The slot lies inside a recorded
`CreatedRange` refused 32 times for non-consecutive pages, and no logged host
write covers it. The guest-VM ledger that exists to answer this question was
disarmed in all four boots; the next measurement is
`VICTORY_GUEST_VA_TRACE=1` together with `VICTORY_GUEST_VA_PROBE=<node page>`,
which prints map/free ownership and proves a title-side write or a
use-after-free.

**The new frontier is host-side.** `c77-final` is binary-identical, crossed
consent at frame 1200, presented 1,824 frames, submitted 9,799 lists with zero
refusals and recorded no GPU fault. It did not reach `+0x4e9b54a`. Instead, at
frame 1825 the guest's no-present sentinel fired four times (5 s to 20 s,
`queue_busy=true`) while the host's last log lines were mesh
`binary_archive_compile` entries of 341–487 ms with `pipeline_request`
`inflight=5`. The guest then hit the 10 s wire submit timeout, the replay
allocation timed out, and the session was declared lost
(`METAL_SESSION_LOST reason=reconnect_refused`). The host was terminated by the
launcher and its log carries no panic. Synchronous pipeline compilation on the
submission path, not a GPU fault, is what now holds the post-consent load.
Because the run ended ten frames before the crash site, the container walk is
**not** proven cleared. A repeat boot with the guest-VM ledger armed stalled in
the host's `NativeSwapchain::present` wait 26 s in and produced no frames, so it
is recorded as inconclusive rather than as evidence.

**ADR-C77-1 — Named-only descriptor reach.** A translated requirement may
reach the entry it names past the enumerated run; the slot is bound only when
the committed record's own target resolves to mapped guest memory, else the
Cycle 74 bound-buffer reuse applies, and unnamed entries stay unbound.
Reversible; `crates/victory-gpu/src/list.rs`.

**ADR-C77-2 — Post-Reset compute carry.** A `Reset` carries the list's last
compute pipeline (and its threadgroup size) into the next generation as a
counted compatibility behaviour, until the guest binds or clears compute state.
Compute stage only, per list object. Reversible; `list.rs`, `producer.rs`,
`telemetry.rs`.

**ADR-C77-3 — The bar is one mechanism.** The full-width selection bar is not a
Cycle 76 regression; it and the text streaks are one vector-glyph geometry
defect and must be fixed together. Reversible; documentation only.

**Live measurements (Apple M4 Max, 16 CPU cores, 64 GiB, macOS 27.0, optimized
`diag` on both sides, 1280 × 720 window, 3840 × 2160 probe surface, 540 s
requested window, 600 s guard, armed GPU fault recorder, framegraph probe at
`every:600`).**

| Boot | Commits | Present frames | Telemetry p50 / p95 / p99 (ms) | Refused submissions | GPU faults | Consent | Outcome |
|---|---|---:|---|---:|---:|---|---|
| `c76-final` | `dda6a8c2` | 1,834 | 1.509 / 7.968 / 19.479 | 0 | 0 | f1200 | `+0x4e9b54a` read `0x7e00020000b2190c` |
| `c77-final` | `88da045e` (binary-identical) | 1,824 | 1.558 / 9.085 / 20.136 | 0 | 0 | f1200 | **no crash**; no-present sentinel f1825, 10 s submit timeout, session lost |
| `c77-armed2` | `88da045e` + ledger | — | — | — | — | — | inconclusive: host main thread parked in `NativeSwapchain::present` 26 s in |

**Compute continuity at the last frame telemetry.**

| Counter | `c76-final` (f1835) | `c77-final` (f1825) |
|---|---:|---:|
| `ExecuteIndirect(dispatch): no compute pipeline was bound on this list generation` | 1,335 | **16** |
| `compute_dispatch_carried` | absent | **3,235** |
| `compute_dispatch_placeholder` | 1,318 | 675 |
| `compute_dispatch_attempted / encoded` | 32,758 / 31,908 | 19,834 / 19,430 |
| `a compute root view could not be resolved` | 605 | 686 |
| `a placed texture view names no device memory` | 363 | 4 |

**Negative results.** The glyph reach rule did not change the live binding and
the streak census is identical. The selection-bar regression does not exist.
The `+0x4e9b54a` crash did not reproduce, but the run ended before its frames,
so it is not cleared. The mesh page fault on pipeline `13209` remains
unexplained; the attribution change proves only that the identity is not the
trigger. The ledger-armed repeat boot was inconclusive.

**Validation.** Both `diag` builds, both `--all-targets` checks and
`git diff --check` passed. The serialized matrix ran 45 steps and all passed,
including every Cycle 66–77 `victory-metal` and `victory-gpu` GPU target
(36 targets, 114 tests) under `MTL_DEBUG_LAYER=1` inside the GPU lock.
Logs: `.swarm/logs/c77-validation-*.log`.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 460 | 0 | 5 |
| `victory-gpu --lib` | 712 | 0 | 1 |
| `victory-metal --lib` | 943 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

**Open gates.**
1. Synchronous host-side mesh PSO compilation stalls a submission past the 10 s
   wire timeout at world load (f1825); move compilation off the submission path
   or give the submission a bounded budget that does not expire under a compile
   burst.
2. Run the guest-VM ledger probe (`TRACE` plus `PROBE`) and name the writer of
   the stale `+0x4e9b54a` slot.
3. Dump the live glyph pipeline's named-slot bytes; the reach rule is in place
   but the live slot is not a descriptor record.
4. 686 unresolved compute root views and 16 first-generation compute refusals.
5. Run the alias-disabled control boot for the mesh pipeline `13209` fault and
   read the now-attributed `shader=` value.

### Cycle 78 — Submit/Compile Decoupling, Transactional Guest Mapping and the Glyph Probe

**Cycle 78 commits on `integrate/metal-arm64`:** `091cbe75` (v3 submit commit and PSO variants off the state lock), `2af5ed0e` (decisive first-attempt probe), `7de57d59` (merge `C78-DECOUPLE-PSO-COMPILE-LOCK`), `0f669733` (transactional XMem mapping, buffered ledger), `2800ccb9` (merge `C78-VMEM-NONCONSECUTIVE-AND-4E9B54A`), `feaf4fb4` (variant cache never held across a compile; bounded GPU-wait watchdog), `556f0c39` (live glyph byte capture and synthetic projection proof), `44455c19` (merge `C78-GLYPH-LIVE-BYTES-AND-FIX`), `61188920` (non-indexed capture, pipeline lists, `all` sweep), and the Cycle 78 documentation commit at the branch tip.

Cycle 78 started from the Cycle 77 frontier rather than from a fresh hypothesis:
a submission was stalling past the 10 s wire timeout at world load, the
`+0x4e9b54a` container walk had a stale slot nobody could attribute, and the
vector-glyph streaks had been instrumented only by synthetic fixtures. The
first two became measurable facts; the third became an instrument and a narrowed
mechanism, not a fix.

**A submission no longer commits or waits under the device state lock
(`091cbe75`, `feaf4fb4`).** `c77-final`'s host main thread was parked for more
than 25 s inside `submit_v3 → commit_async → wait_on_buffer →
-[MTLCommandBuffer waitUntilCompleted]` while it held the single
`DirectMetalTransport::state` mutex: the in-flight admission itself was a GPU
wait under the lock, so every other submission, present and pipeline insert
queued behind it. The v3 path is now split into brief state-lock phases around
`prepare_v3`, residency and encode; `await_slot`, `commit` and every GPU
readback run with no `DeviceState` guard alive. A narrow `commit_order` mutex
keeps fence reservation and commit order equal to the old lock order, a
`ListClaimGuard` answers a retried duplicate as `AlreadyExecuted` during the
lock-free window, and a `commit_wait` bucket separates the post-lock wait from
`submit_hold`. Lazily compiled colour-format, depth-only and colour-pass
variants are pre-built from a plan collected under a short lock hold, so
`newRenderPipelineState…` never runs under the state mutex; the variant cache
mutex is likewise never held across a compile. Two GPU tests make the property
falsifiable through a test-only compile delay: with eight workers each inside a
200 ms compile, a submit plus present of an already-compiled pipeline measures
**321 µs wall / 596 µs state-lock wait**, and a submission parked on
backpressure gives a duplicate submit and a registration **0 µs** lock wait. On
the pre-change code the same probes measured 7.87 s and 5.69 s of lock wait.
Only the legacy v1 synchronous batch and the synchronous UAV helper still wait
with a state guard; both are now named as deliberate exceptions in code.

**Guest physical-page mapping is transactional (`0f669733`).** The old
`XMemMapPhysicalPages` unmapped the destination before validating pages, and
`map()` released the placeholder before `MapViewOfFile3`; a mid-span failure
therefore left the title's address free for another view to take — the exact
shape that would explain foreign shader-like bytes at the `+0x4e9b54a` slot.
A portable planner (`xmem/plan.rs`) now validates every page, run and address
before any mutation; a failed map restores a same-size placeholder at the
title's address; the scatter request and `map_alias` validate everything first.
The guest-VA ledger records through a bounded queue drained by one writer
thread, so logging never runs or blocks under the physical-page lock; the
ordering is stated at the call sites. `c78-armed1` then ran with
`VICTORY_GUEST_VA_TRACE=1` for a whole boot with no hang (167,228 maps, 32,622
unmaps, 195,786 records dropped past the 4,096 cap), which answers the Cycle 77
question about the ledger's own cost.

**The live stall is gone; the frontier moved to the title.** `c78-final` is
binary-identical, crosses consent at frame 1200, presents **1,837 frames**,
submits 9,203 lists with **0 refused**, records **0 GPU faults**, has **no**
wire submit timeout, **no** `METAL_SESSION_LOST` and **no**
`submit_gpu_wait_stalled` line, and its host exits 0. The worst guest first
bind fell from **10,007 ms** to **2,834 ms**. What remains is throughput and the
title's own behaviour: `c78-final` compiled 14,865 pipelines (`pso` 86.9 s
total, 649 ms max) and `c78-armed1` recorded 1,880 creations costing 544.9 s
with the compile gate at `cap=4 peak_active=4 violations=0`. The crash that
does occur is no longer a wild-pointer walk: `+0x23cf683` disassembles to
`movl $0x4d8bd421,0x0`, the title's deliberate fatal write, reached from a
worker thread whose caller tests an unset callback pointer. `+0x4e9b54a` did
not reproduce in any Cycle 78 boot.

**The glyph probe and what the bytes say (`556f0c39`, `61188920`).**
`VICTORY_METAL_GLYPH_PROBE` accepts `auto`, `all`, or up to eight pipeline ids;
it writes at most eight captures of at most 64 KiB each to a directory outside
the repository and logs only paths and byte counts. A GPU test proves the
projection-binding mechanism with fixtures — the per-draw block as entry 1
gives `right_edge=32` and 5,752/16,384 drawn pixels, the projection block gives
`right_edge=0` and 8,192/16,384 — and the live captures identify the shape:
six-vertex white quads, `triangle_list`, `uint16` indices `(0,1,2, 3,2,1)`,
stride 16 with a dynamic descriptor stride, `short2` position at `+8`; the
text-run pipeline's first 64 vertices decode to the i16 extremes
`-32765 … 32764`, which is what projects a quad to the window edge. **No
production fix is claimed**: the 256-byte vertex window cannot yet correlate
the extreme vertex with a census row, and clamping or special-casing without
that correlation would be a guess. The next measurement is a 2 KiB window on
the text-run pipeline and a comparison against the index buffer at the census
rows.

**ADR-C78-1 — Commit and PSO creation outside the submit lock.** A v3
submission never commits, never waits for in-flight GPU backpressure, and never
creates a lazily compiled pipeline variant while the device state lock is held;
a narrow commit-order mutex preserves fence/commit order, and a claimed list
identity keeps `AlreadyExecuted` exact. Reversible;
`device.rs`, `registry.rs`, `pipeline_timing.rs`.

**ADR-C78-2 — Transactional guest page mapping.** Every page and run of a span
is validated before a placeholder is released; a failed map restores a
placeholder at the title address; the guest-VA ledger records through a bounded
queue drained by one writer thread. Reversible; `xmem.rs`, `xmem/plan.rs`,
`guest_va.rs`.

**ADR-C78-3 — The glyph capture is an instrument, not a fix.** Captures are
opt-in, bounded, outside the repository, and never log bytes; a production fix
must be justified by a live byte correlation, not by the synthetic shape alone.
Reversible; `draw_probe.rs`, `device.rs`, `c78_glyph_bytes_gpu.rs`.

**Live measurements (Apple M4 Max, 16 CPU cores, 64 GiB, macOS 27.0, optimized
`diag` on both sides, 1280 × 720 window, 3840 × 2160 probe surface, 540 s
requested window, 600 s guard, `VICTORY_METAL_INPUT_KIND=gamepad`, armed GPU
fault recorder, framegraph probe at `every:600`).**

| Boot | Commits | Present frames | Refused submissions | GPU faults | Wire timeout / session loss | Outcome |
|---|---|---:|---:|---:|---|---|
| `c77-final` | `88da045e` | 1,824 | 0 | 0 | **yes**, 10 s submit timeout | `METAL_SESSION_LOST reason=reconnect_refused` |
| `c78-armed1` | `feaf4fb4` + ledger | 1,927 | 0 | 0 | none | host exit 0; fatal write `+0x23cf683` |
| `c78-armed2` | `44455c19` | 1,905 | 0 | 0 | none | probe `auto`, 4 captures |
| `c78-armed3` | `61188920` | 1,824 | 0 | 0 | none | armed ids missed (host-side id shift) |
| `c78-armed4` | `61188920` | 1,830 | 0 | 1 | none | `all` sweep, 8 captures; one GPU page fault (sub 3811, render#0, pipeline 12331) |
| **`c78-final`** | `61188920` (binary-identical) | **1,837** | **0** | **0** | **none** | fatal write `+0x23cf683`; gate not met |

**Host attribution at shutdown.**

| Counter | `c77-final` | `c78-final` |
|---|---|---|
| state-lock hold during submit | main thread parked >25 s in `waitUntilCompleted` | `submit_hold` 2,529 ms total / 258 ms max |
| post-lock commit wait | folded into the held lock | `commit_wait` 16 ms total / 0 ms max |
| guest first-bind worst case | 10,007 ms (timeout) | 2,834 ms |
| PSO creations / total | 1,880 / 544.9 s (`c78-armed1`) | 14,865 / 86.9 s |

**Negative results.** The armed id list captured nothing because pipeline ids
are assigned by the host in registration order and move with the host binary;
the `all` sweep is the id-independent arm. `auto` selected four UI quads whose
extent was an artefact of a non-normalised `short2` decode (`±32765`), i.e.
false positives. The glyph mechanism is narrowed but not fixed. `+0x4e9b54a`
did not reproduce, so the mapping fix is not proven to clear it. The persistent
binary archive stays off (its two recorded risks) and is recorded as the lead
for the 544 s PSO total rather than used.

**Validation.** `c78-validate.sh` ran the matrix twice: 49 steps on `feaf4fb4`
and 50 steps on `61188920`, all passing. Both `diag` builds, the four lib
suites, every `c66`–`c78` GPU target under `MTL_DEBUG_LAYER=1` one at a time
inside the GPU lock (including `c78_pso_decouple_gpu`, `c78_submit_lock_gpu`,
`c78_glyph_bytes_gpu` and `c78_xmem_mapping`), both `--all-targets` checks and
`git diff --check`. Logs: `.swarm/logs/c78-validation-*.log`.

| Suite | Passed | Failed | Ignored |
|---|---:|---:|---:|
| `victory-shader` | 380 + integration | 0 | 2 |
| `victory-gpu --lib` | 715 | 0 | 1 |
| `victory-metal --lib` | 947 | 0 | 11 |
| `victory-hle --lib` | 89 | 0 | 0 |

**Open gates.**
1. The world still never loads: the post-consent surface is the uniform loading
   screen (`scene_passes = 2`, uniform `32,32,44,255`) and the title aborts in a
   worker thread at `+0x23cf683` after a 30 s first-bind window. Name the
   subsystem whose callback (`0x1471b6348`) is still null.
2. PSO throughput: 544.9 s of host PSO time for 1,878 distinct pipelines at
   `cap = 4`; the persistent archive is the lever, with its two recorded risks.
3. Glyph streaks: the probe is in place and the text-run pipeline reads the i16
   position extremes; the next measurement is a 2 KiB vertex window and a
   census-row correlation.
4. `+0x4e9b54a` is unreproduced since the transactional mapping fix; keep the
   ledger armed and probe the page when it recurs.
5. 686 unresolved compute root views and 16 first-generation compute refusals
   remain from Cycle 77.

### Cycle 79 — World-entry submission forensics and native view tracking

The renderer crossed the previous 30 s title watchdog and submitted world work
on Apple M4 Max. The continuation verified a GPU buffer-sizing defect in that
work and a separate guest pipeline-reference defect. The causal contribution
of each fix to the historical stall remains open. The final lit-world gate
remains open.

#### Architecture decisions and integration commits

- **ADR-C79-1 — Register first binds concurrently.** `52e8eb35` publishes
  pending graphics IDs, runs host calls off the recording thread and uses
  per-key compile exclusion. The M4 Max measurements recorded in the commit
  were 5.5, 17.5, 30.7, 38.1 and 38.6 cold unique compiles/s at concurrency 1,
  4, 8, 12 and 16. The derived cap was 12 on this 16-core host.
  `c9a77e37` extends the scheme to mesh, releases registration locks before
  host calls and reports real stage identities. Its recorded baseline was up
  to 22.8 s in `SetPipelineState` during one frame, around 1.0 s in bind work
  and 8,525 mesh registrations.
- **ADR-C79-2 — Attribute waiting to actual command buffers.** `d33ba216`
  adds the encode trail to slow and stalled buffer reports. `4c2b4183` joins
  transport fences to recorder sequences through a bounded map. Earlier
  `c79-armed3` had a stalled fence with no correlated trail.
- **ADR-C79-3 — Allocate for the native shader's pointee ABI.** `0881c07d`
  gives the root SRV `t2` in space 2 a full 16 MiB table initialized with
  `VIEW_MARK_NONE` and zero phase. It gives the companion root UAV `u1`
  1,048,580 zeroed bytes for the write/read bitmap, emulated texture atomic
  locks and timeout counter. The allocations are lazy and shared across
  stages and dispatches. Native shared views require no host copy-back marks.
  Explicit bindings still take precedence. The synthetic GPU test reads the
  last descriptor and checks a tail atomic across separate submissions.
- **ADR-C79-4 — Resolve pipeline IDs on every mesh work command.**
  `25b6121e` covers direct `DispatchMesh` alongside the mesh selection and
  indirect dispatch. The wire record embeds its own ID. An unresolved
  registration token there could reach the host after the selection had
  already been resolved. Tests cover ready and refused tokens in both forms.
- **ADR-C79-5 — Capture from the presented texture.** `addbab19` adds an
  on-demand capture to the existing full readback when
  `VICTORY_METAL_FRAME_PROBE` and `VICTORY_METAL_FRAME_CAPTURE_DIR` are set.
  A `request` file asks the host for an atomic `capture.ppm` publication.
  The local launcher adapter converts it to PNG. `d091710a` adds a
  byte-level color-order test and updates the existing full-surface test for
  the new probe interface.
- **Compile regression.** `51b6ba3b` commits the inherited hardware test.
  The initial serialized matrix recorded 12 distinct registrations and 12
  simultaneous gate entrants in 223 ms with a 200 ms injected compile delay.
  Six same-key registrations compiled once in 221 ms. Those timings measure
  concurrency and de-duplication under Metal API validation.

#### Fault order and exact shader evidence

`c79-armed2` counted 185 errors across two signatures. Sequence 4132 was
the first address page fault (Metal code 3), attributed to render pipeline
12391. Sequence 4217 repeated it. Starting at 4219 the queue reported
`SubmissionsIgnored` (code 4). That run's render shader identity
`1f5962a2ce9803c8` was the hash of the shared entry name. It cannot identify a
distinct render library.

`c79-armed4` first reported a hang at sequence 3986. Its affected encoders
named mesh library `46c50d306f389548` and compute identity `d741ee48a01f9cd1`.
Sequence 3987 was an innocent recovery victim. At fence 10437 the host then
waited 11,948 ms in Metal completion for sequence 4339, whose last recorded
operation was compute pass 6. The capture ended without a terminal GPU
callback for 4339. An earlier fault and a later blocked fence are separate
observations.

| Recorded stage and pipeline | Shader identity | Trail entries | DXIL bytes | Metal library bytes |
|---|---|---:|---:|---:|
| Compute 14089 | `a4ad584746ee702d` | 9 | 2,948 | 4,832 |
| Compute 14124 | `ec7566df9e37cb37` | 2 | 84,304 | 70,512 |
| Compute 14125 | `5e96b990e9065302` | 2 | 32,260 | 28,628 |
| Mesh 12344 | `dd5883c2b7346e64` | 8 | 29,544 | 28,344 |
| Mesh 12011 | `e52fc000212c4ac4` | 10 | 30,258 | 28,864 |

All five libraries matched local guest translation records via the
converter's reflected DXIL digest. The two affected identities from 3986
also matched. Metal AIR for `a4ad584746ee702d` shows no loop or barrier. It
writes a 16-byte record, reads two view-mark dwords at a descriptor-indexed
offset and can issue atomic ORs to the mark bitmap. The old host allocated
eight bytes per pointer, placed `t2` and `u1` in adjacent slices, and
initialized them to zero. A legal descriptor index can read beyond that
storage and zero enables marking. All five stalled identities declare view
tracking and omit the separate `t1` view-address table. The mapped AIR and
DXIL establish the out-of-bounds binding hazard. The exact GPU access behind
3986 or 4339 and the original console instruction streams remain unresolved.
The report retains hashes and metadata only.

#### Hardware observations and remaining gates

| Boot | 540 s window | Presents | GPU errors | Failed pass samples | Host refusals | Visual result |
|---|---|---:|---:|---:|---:|---|
| `c79-armed5` | Completed | 15,143 | 0 | 0 | 1 | First-run UI and calibration. Consent unconfirmed. |
| `c79-armed6` | Completed | 15,736 | 0 | 0 | 0 | First-run UI. Peak two draw passes per sampled frame and no confirmed consent. |
| `c79-armed7` | Aborted before ready | 0 | — | — | — | macOS IOSurface startup failure. |

Pre/post artifact hashes matched in all three launches. `c79-armed5`
reused the historical host and guest build. `c79-armed6` included the
view-tracking change. It sampled 54 passes over 27 frames. The first
boot had one mixed-submission refusal and the host's last site was
`pipeline:mesh`. The direct-dispatch token bug is independently present
in that source revision. The exact failing command in that mixed
submission remains unresolved.

The initial validation matrix launched at `51b6ba3b` passed all 51
steps, including both optimized builds, all four lib suites and the
serialized Cycle 66–79 hardware targets then present. On the combined
revision both optimized builds and both `--all-targets` checks passed,
as did 460 shader tests, 724 GPU-crate lib tests, 89 HLE lib tests, 36 host
binding tests and the capture byte-order test. The view-tracking hardware
test compiled and aborted before dispatch.
IOSurface reported `e00002c7` and 1,020 existing clients, including 701
attributed to the window-capture executable. The same initialization
failure prevented the ordinary optimized host from becoming ready in
`c79-armed7`. The two existing exiting process entries did not clear
after targeted signals. The GPU lock was released.

- Recover the macOS GPU service, then run the view-tracking GPU test and
  full serialized matrix on the combined revision.
- Correlate the equivalent pipeline identities across a clean world-entry
  replay, including the first fault site if any.
- Complete a binary-identical 540 s `c79-final` with at least 20 sampled
  deferred scene passes, zero GPU errors, failed samples and host refusals,
  and directly inspected captures showing lit world pixels.

Evidence is under `.swarm/logs/c79-armed{2,4,5,6,7}/`,
`.swarm/logs/c79-shader-identity-census.log` and
`.swarm/logs/c79-validation-*`.

### Cycle 80 — The GPU hang is gone; the crash is a lifetime failure, not a mapping failure

Cycle 79's post-reboot confirmation removed the last GPU stall: `gpu_time
buffers=4056 total_ms=3394 max_ms=57 slow=0`, `gpu_fault_summary errors=0`,
`host_refused_submissions=0`, `1,621` presents, `0` survivors and no 32 s
watchdog. The 16 MiB view-tracking buffer (`0881c07d`) and the mesh token
resolution (`25b6121e`) are the measured cause. Cycle 80 therefore attacked the
single remaining wall — the deterministic `+0x4e9b54a` guest access violation —
and the 14 horizontal text bands, and discovered that the wall has moved rather
than fallen.

#### Architecture decisions and integration commits

- **ADR-C80-1 — Keep page ownership after the VA ring turns over (`9e8e1276`).**
  The ledger retained 4,096 records against roughly 230,000 drops per boot, so
  the page a late fault lands on had no retained history; ownership had been
  inferred for four cycles. Behind the same `VICTORY_GUEST_VA_TRACE` switch the
  ledger now keeps a per-page index: every 4 KiB page a record covers gets its
  last four transitions (op, owner, base, length, protection, sequence, and an
  optional physical-section identity so two addresses backed by one section are
  recognisable as aliases). Ranges above 4,096 pages stay whole in a bounded
  coarse list; the index is capped at 32,768 pages with oldest-first eviction.
  `dump_lines` answers from the index first. Nothing is allocated and no lock is
  taken when the switch is off. `xmem` registers the same dump, so a fault also
  prints the physical view, section index and size, share id and generation, and
  the sibling views of the same section.
- **ADR-C80-2 — The rect-list fourth corner follows the declared position
  format (`2928d809`).** `expand_rect_list` read the three guest corners and
  wrote `p3 = p0 + p2 - p1` as two `f32` regardless of the installed layout. A
  16-byte UI record with a `short_norm2` position at `+8` was therefore read as
  one `f32` and written back as eight bytes, corrupting the synthesized corner
  and the UV that follows it. The expansion now decodes and encodes the
  declared format (`float`, `half`, 8- and 16-bit signed/unsigned/normalised,
  32-bit integer), writes only that format's component width, and leaves the
  legacy no-layout `float2` path byte-identical. `VertexLayout::position_attribute`
  exposes offset and format, threaded through `PreparedRenderOp::DrawRectList`.
  The live capture also grew to 2 KiB of vertex bytes, the whole 8 KiB index
  run, a referenced-span window, the aligned tail, 40 translated-heap slots and
  a 512-byte constant window that reads past the narrow wire view.
- **ADR-C80-3 — The `+0x4e9b54a` fault is a lifetime failure, not a mapping
  failure.** Five armed boots produced three corruption signatures at the same
  RVA: a null object pointer (`at=0xc`), a garbage object pointer and a garbage
  `next` pointer. The armed dump proves the faulting page is mapped exactly once,
  share-backed, never unmapped after its heap placement, free of duplicate
  section offsets, and named by no runtime descriptor write or DirectStorage
  copy. Disassembly confirms the record is created by the title's own allocator
  at `(u32)global + [rdi+0x10] - 0x18`, with an explicit refusal of a null
  object, so a null or garbage field cannot come from the creation path: the
  record's memory is overwritten or reused after it was linked. The walk is a
  deferred-release queue over live COM objects. The ordering and lifetime audit
  is therefore the next instrument, not another mapping change.
- **ADR-C80-4 — Hold guest backing until the completion page proves the
  submission retired (`a90a49fc`).** Since ADR-017 the version-3 reply is
  written after `commit`, not after GPU completion, but `retire_list_pins`
  released a finished list's descriptor-table leases and resolved backing pins
  as soon as the list was reset or released, on the stated assumption that the
  reply is synchronous. It is not, so the guest could evict or recycle backing
  while a committed command buffer still read it. A portable `RetainedPins` FIFO
  now holds each batch behind the submitted sequence, drains only what a
  contiguous completion value proves, releases already-covered batches at once
  and clears on session loss. The Metal side drains and retires a fence's staged
  objects and caller pins before publishing that fence's completion value, with a
  debug assertion and a test that pins the order; guest-visible fence values and
  event ordering are unchanged. The fix is a real defect in its own right but did
  not remove the guest fault: `c80-world2` on `3a506dbc` still dies at
  `+0x4e9b54a` with a null object pointer.

#### Live measurements

| boot | source | window | presents | consent | GPU errors | failed samples | refusals | outcome |
|---|---|---|---:|---|---:|---:|---:|---|
| `c79-postreboot` | `425b13e3` | 300 s | 1,621 | never | 0 | 0 | 0 | `+0x4e9b54a` on the legal page |
| `c80-regdump` | `9e8e1276` | 300 s | — | yes | 0 | 0 | 0 | `+0x4e9b54a`, armed dump |
| `c80-attach` | `9e8e1276` | 300 s | 3,716 | f3000 | **3,045** | 0 | 0 | post-consent GPU address fault |
| `c80-final` | `9e8e1276` | 300 s | 3,719 | f3600 | **2** | 0 | 0 | post-consent GPU hang |
| `c80-world1` | `902e6101` | 540 s | 2,175 | f1800 | **0** | **0** | **0** | `+0x4e9b54a` after consent |
| `c80-world2` | `3a506dbc` | 540 s | 1,835 | f1200 | **0** | **0** | **0** | `+0x4e9b54a` after consent |

Both 540 s boots are binary-identical to their merge. `c80-world2` (`3a506dbc`)
recorded `gpu_time buffers=3860 total_ms=3319 max_ms=48 slow=0`,
`gpu_fault_summary errors=0`, `pass_sample_failures=0`,
`host_refused_submissions=0`, consent at frame 1200 and 1,835 presents before the
same `+0x4e9b54a` with `rcx=0`. `c80-world1` is binary-identical to `902e6101`: `gpu_time buffers=3494
total_ms=3223 max_ms=32 slow=0`, transport p50/p95/p99 = 0.006 / 2.328 / 4.128 ms,
window p50/p95/p99 = 33.401 / 297.485 / 2,159.336 ms, `pass_sample_failures=0`,
`host_refused_submissions=0`, `0` indexed-draw refusals. The framegraph sampled
four frames and ten passes with no failed sample; the peak probed frame was 600
at `scene_passes=4 scene_nonzero_pixels=16384`. Boots that survive the guest
fault encode far more work — `18,065` render passes and `39,363` compute
dispatches in `c80-attach`, against `9,343` / `22,381` on a legal-page-only boot —
so the post-consent load does run before the GPU fault or hang.

#### The streaks

The reference capture is the privacy/legal page at `shot-0060.png`:
`stretched_rows=22 bands=14`, the same fourteen rows as Cycle 79
(405, 408, 459, 461, 463, 467, 486, 488, 509, 534, 535, 537, 539, 542). The
2 KiB capture shows the page's text pipelines are ordinary **indexed `float2`**
draws (stride 20 with colour at 0, `float2` UV at 4, `float2` position at 12;
and stride 16 with `float2` position at 8 and a 3,903-entry index run). All
580 of 905 referenced vertices decode cleanly, x 56.25 … 35707.25 and
y 515 … 5791.5, and the band colour matches the text colour. The band is
therefore the projection/binding signature of the glyph test's negative control,
not the rect-list expansion, and the constant entry the program would reach
holds a guest descriptor record rather than the converted projection. The live
bands are localised but not fixed. The rect-list defect is nevertheless real:
the new hardware test renders a 16-byte `short_norm2`-at-+8 text layout through
the real v3 path and the row-run census, reports ten stretched rows before the
change and `stretched_rows=0 bands=0` after it, while `c73_ui_streak_gpu` and
`c74_glyph_text_gpu` keep their exact verdicts.

#### Hardware observations and remaining gates

The serialized matrix on `3a506dbc` passed 56 of 56 steps (54 of 54 on
`902e6101` before the lifetime merge), including the two new lifetime targets
`c80_lifetime_order_gpu` and `c80_lifetime_hold`: both optimized
builds, 953 `victory-metal` library tests (11 ignored), 460 shader tests
(5 ignored), 731 `victory-gpu` library tests (1 ignored), 89 `victory-hle`
library tests, 28 Metal `*_gpu` targets including `c79_view_tracking_gpu`,
`c79_compile_throughput_gpu`, `c80_glyph_streaks_gpu` and
`c80_lifetime_order_gpu`, the mesh fault
attribution target, the two xmem ownership targets, 13 `victory-gpu` targets,
both `--all-targets` checks and `git diff --check`. Every Metal target ran with
`MTL_DEBUG_LAYER=1`, one at a time, inside the GPU lock.

- The strict lit-world gate is **not met**: zero GPU faults and zero failed
  samples, but only four scene passes at the peak probed frame and no captured
  lit world frame.
- `+0x4e9b54a` persists intermittently with three corruption signatures. The
  release-record block is recycled while a list still references it; the
  ordering test is the next gate.
- Surviving the guest fault only moves the failure to a post-consent GPU address
  fault or hang, which is the same lifetime class.
- The live text bands need the indexed text pipeline's projection reach; the
  rect-list defect is fixed and proven separately.

Evidence is under `.swarm/logs/c80-{regdump,writes,probe,attach,final,world1,world2}/`,
`.swarm/logs/c80-validation-*`, `.swarm/logs/c80-glyph4-captures/` and
`.swarm/reports/c80-kill-4e9b54a-and-world.md`.

### Cycle 81 — The `vVIE` projection record, the per-stage table, and a title-side block reuse

Cycle 81 attacked the two defects Cycle 80 localised: the 13 thin text streaks
on the legal page and the `+0x4e9b54a` access violation at the tail of a 64 KiB
block in a placed heap. It removed several real defects and, for the crash,
produced a decisive negative: the block is reused **by the title itself**, not
by a host write or an early completion.

#### Architecture decisions and integration commits

- **ADR-C81-1 — The streak census separates thin text streaks from a solid
  highlight.** The raw `bands` count always included the legitimate
  selected-row highlight (an 8–13 row full-width run), so raw `14 → 0` was
  unattainable. `c73-streak-census.py` now also prints `streak_rows` /
  `streak_bands` (bands at most 3 rows tall) and the report states both.
  Baseline `c80-world1/shot-0060.png`: `22 rows / 14 bands / 14 streak_rows /
  13 streak_bands`.
- **ADR-C81-2 — A root CBV/SRV/UAV handle may be a descriptor slot
  (`797c7f4e`).** `bind_graphics_root_view` passed the root view's guest address
  straight to `root_buffer_view_page`, so a call carrying a tracked
  descriptor-handle address bound the `vVIE` record's own storage; the
  projection read was `[tag, index, generation]`. `descriptor::constant_view`
  resolves a live record through the registry to the block it names, and
  `list::resolve_root_view_address` applies it to graphics and compute root
  views. Raw descriptors and ordinary buffer addresses are byte-identical.
  `c81_vvie_projection_gpu`: fixed `stretched_rows=0 bands=0`, control `102`.
- **ADR-C81-3 — Signals over unsent frames are deferred, completion is
  monotonic, and waits/page mappings are ordered (`6d5c4463`).** A queue
  `Signal` recorded while frames were still outbound completed at connect time
  or on the first no-host poll; publication could be lowered by an out-of-order
  poll; `queue::Wait` was a no-op on the native path and
  `CopyPageMappingsBatchX` rewrote guest pages ahead of in-flight submissions.
  All four are closed (named 10 s timeout where a wait is unavoidable).
  `c81_fence_writers` fails 3/9 with the fixes forced back and passes 9/9.
- **ADR-C81-4 — Native bottom-of-pipe writes are staged until completion and
  the host fence is rebased on attach (`741a66f8`).** `defer_write` executed
  `Write32/64BitValue` at record time because `host_list` is `None` for Metal;
  a reset or re-recorded list still wrote guest memory. Writes are now staged
  with the recording, armed after the host accepts the frame, and applied in
  order once the contiguous completion value covers them. `reserve_fence` was
  never rebased by `attach_shared_fence_page`, so a reconnect could publish an
  internal fence above the new session's sequences; the attach path now drains
  and rebases the session state.
- **ADR-C81-5 — The fixed root-view path is not the live band path.** The live
  census is unchanged by `797c7f4e`. The banded paragraph is the indexed
  870-vertex text family (viewport 3840 × 2160, bounds ≈ 0.997 × 0.0425),
  reading root slot 1, entries 0 / 3 / 4, with the 4×4 at entry 3 `+0x160`.
  Its captured constant entry has `+0x160 = 45495676 000001ff 00000001` (a
  `vVIE` record), and the root-1 base table stored for the slot is the fragment
  stage's `Srv` texture table.
- **ADR-C81-6 — The `+0x4e9b54a` block is reused by the title itself
  (`7b39a629`).** A bounded tail watch registers every 64 KiB placed-heap block,
  remembers its last `0x18` bytes, and checks descriptor record/attachment,
  `WriteBufferImmediate`, staged bottom-of-pipe writes, DirectStorage physical
  writes/windows and XMem remap at the fence poll and at the fault. On the third
  armed boot it caught the overwrite three seconds before the crash
  (`site=title`, before `…18ed784701000000…`, after
  `ffff007e00000000 ffff007e ffff007e ffff007e 0f000000`, seq 21273, frame
  3333); no host site overlapped. The fault then read
  `0x7e00ffff7e01000b` with `rcx=0x7e00ffff7e00ffff`. One armed boot
  (`c81-tail2`) survived the guest fault (`BOOT_RC=0`, 3,417 frames) and hit
  the pre-existing post-consent GPU address-fault class (`errors=3614`).
- **ADR-C81-7 — Descriptor-table storage is per-stage (`0d93b9d9`).** Binds are
  stored as `StageTableBind { mask, generation, table }` and a stage selects the
  newest bind whose mask contains it; `staged_tables` emits one base slice per
  stage mask and `translated_table_requests` carries the reading stage mask.
  The two-stage test prints `vertex_kind=Cbv entry3=0x160+0x40
  fragment_kind=Srv slices=2` and fails under the old single-key behaviour. The
  live streaks survive it: the audit now shows graphics text resolutions reading
  a real 4×4, with the residual on root-1 entry-3 requests carrying
  `stage_mask=0x10` (compute), and the wire heap cell is per `(root, index)`.

- **ADR-C81-8 — The per-stage bind stays on its fast path (`20a24270`).** The
  per-stage work added a stage-mask lookup and a linear memo scan to every
  descriptor bind, and on the non-Windows branch `record_table` returned `0`,
  which overwrote the memo's real mask so every repeat missed. The stage mask
  is cached per layout, the memo is a `(slot, mask)` map, and the non-Windows
  bind keeps the computed mask. Cycle 66's descriptor class went from `0.90x`
  the reference back to `3.6–4.3x` (`~36–40 ns`).

#### Live measurements

| boot | source | window | presents | consent | GPU errors | failed samples | refusals | outcome |
|---|---|---|---:|---|---:|---:|---:|---|
| `c81-final` | `200c4687` | 540 s | 1,902 | f1200 | 0 | 0 | 0 | `+0x4e9b54a` after consent |
| `c81-diag1` | `200c4687` | 300 s | 3,685 | f3600 | 0 | 0 | 0 | `+0x4e9b54a`, ledger armed |
| `c81-tail2` | `6e26eced` | 300 s | 3,417 | f3240 | **3,614** | 0 | 0 | survived `+0x4e9b54a`, post-consent GPU address fault |
| `c81-tail3` | `6e26eced` | 300 s | 3,333 | f3180 | 0 | 0 | 0 | `+0x4e9b54a`, tail watch fired |
| `C81-PERSTAGE-1` | `fa0aabb2` | 300 s | — | f3600 | 0 | 0 | 0 | `+0x4e9b54a`; bands 13 |

`c81-final` is binary-identical (`sha256.before == .after`) and recorded
`gpu_time buffers=8916 total_ms=6730 max_ms=55 slow=0`,
`gpu_fault_summary errors=0`, `pass_sample_failures=0`,
`host_refused_submissions=0`, transport/graphics p50/p95/p99 =
2.49/5.56/16.78 ms at ~70 fps on the last snapshot. The framegraph peak is
`scene_passes=4 scene_draws=46 scene_nonzero_pixels=12288
scene_max_rgba=249,249,249,255` at frame 1200; frame 600 reports
`scene_nonzero_pixels=16384 scene_max_rgba=152,73,156,255`. The strict world
gate (20+ scene passes and a lit world frame) is **not met**.

The legal-page census is unchanged: `c81-final/shot-0060.png` reports
`stretched_rows=18 bands=14 streak_rows=14 streak_bands=13`, the same 13 thin
streaks as `c80-world1`.

#### Hardware observations

The serialized matrix on `20a24270` passed **65 of 65 steps**: both optimized
builds, 954 `victory-metal` library tests (11 ignored), 460 shader tests, 742
`victory-gpu` library tests (1 ignored), 89 `victory-hle` library tests, every
checked-in Metal `*_gpu` target for Cycles 66–81 (including the eight new Cycle
81 targets), the mesh fault attribution and xmem ownership targets, 16
`victory-gpu` targets, both `--all-targets` checks plus the `victory-gpu`
Windows all-targets check, and `git diff --check`. Every Metal target ran with
`MTL_DEBUG_LAYER=1`, one at a time, inside the GPU lock. The per-stage bind
change initially tripped the Cycle 66 descriptor cost harness (`0.90x`); the
memo and mask fast path at `20a24270` restores it to `3.6–4.3x`.

#### Negative results

* The root-view `vVIE` fix, the named-entry block alias and per-stage table
  ownership are each correct and proven on hardware, and none of them changes
  the live 13 thin streaks. The residual is a compute-stage/compute-root table
  entry (or another projection source), not the graphics stage collision.
* The five ordering fixes do not remove `+0x4e9b54a`; the tail watch proves the
  overwrite is a title write, so more host-side ordering work is not indicated.
* The wave-1 resolver compiled on aarch64 but not for the guest target
  (`crate::descriptor_view_slot` instead of the same-module function, hidden by
  `#[cfg(windows)]`); fixed at `b42872ee`, and the Windows `victory-gpu`
  all-targets check was added to the matrix.
* The first probe boot on the fixed binary still captures the Cycle 80 shape;
  the named-entry table label (`table-ff01-entry-0`) is a wire
  `DescriptorTableV3`, not the root-view arm.

#### Open gates

0. **Strict world gate not met:** `errors=0`, `sample_failures=0`,
   `refusals=0`, `gpu_time slow=0`, but `scene_passes=4` peak and no lit world
   frame.
1. **Live text bands not removed.** The remaining lead is the root-1 entry-3
   request with `stage_mask=0x10` (compute) naming the registry page, and the
   per-`(root, index)` wire heap cell cannot carry two tables at one index.
2. **`+0x4e9b54a` is title-side block reuse.** The next step is the title
   thread's allocator/completion path, not another host writer.
3. The post-consent GPU address fault/hang (`errors=3,614` in `c81-tail2`) is
   unchanged and follows once the guest fault is survived.
4. `compute_dispatch_placeholder` remains ~21,000 per boot, with 686 unresolved
   compute root views and the residual no-compute-pipeline refusals from
   Cycle 77.

### Cycle 82 — The tail write trap, the fault-encoder evidence, and the reverted heap plane

Cycle 82 attacked the three leads Cycle 81 left: the exact instruction that
overwrites a still-linked 64 KiB placed-heap tail in `+0x4e9b54a`, the
post-consent GPU address fault that follows when that guest fault is survived,
and the 13 thin text streaks on the legal page. It shipped two hardware-proven
diagnostics and reverted a correct-but-unbeneficial core change; none of the
three strict gates is fully met.

#### Architecture decisions and integration commits

- **ADR-C82-2 — The tail write trap (`4f0b256e`).** `VICTORY_TAIL_WRITE_TRAP=1`
  arms up to 256 placed-heap tails whose snapshot is a live linked node, one per
  4 KiB page, and makes each page `PAGE_READONLY`. A VEH handler records
  `(rip, accessed address, thread, sequence, before/after)`, gives the page
  write access and continues; the completion poll re-arms. Disarmed is a cached
  boolean. A dispatched armed boot (`c82-trap-validate`) captured 8,287
  `tail_write_trap` lines with real RIPs, binary-identical, consent crossed,
  clean. Recurrent writer RVAs were `0x18849c`, `0x4e9b4e2`, `0x2474afc`; the
  crash reproduced at `+0x4e9b54a` (tail `0xf69ffe8`, node word1 zeroed,
  corruption `word0=0x7e00ffff`) with stack RVAs
  `0x4e9b54a, 0x4e9b4bf, 0x4a4a, 0x4d9f49c, 0x4d9f3ea, 0x4d9f234, 0x4d9f089, 0x321d8`.
- **ADR-C82-3 — The fault recorder names the faulted encoder's resources
  (`3e8dbea4`).** A bounded recent-encoder ring (16 encoders, 8+8 bindings, 4
  draws) is retained past encode-trail overflow; the production v3 bind path
  records every accepted bind and refuses `offset > live length` by name
  (`render buffer offset exceeds the buffer length`). Both live boots recorded
  `host_refused_submissions=0`, so the refusal changed no title submission.
- **ADR-C82-4 — Rosetta cannot single-step the trap (`4f0b256e`).** The
  `PAGE_READONLY` + VEH trap fires, but a trap-flag resume never delivers
  `EXCEPTION_SINGLE_STEP` (`re_arms=0`), so the poll re-arm is the working
  mechanism. The exact corrupting store can still land between re-arms or
  through an alias mapping; full coverage needs every placed-heap tail plus the
  XMem `Physical::shown` alias addresses.
- **ADR-C82-1 / ADR-C82-5 / ADR-C82-6 — The per-stage heap plane was proven and
  reverted (`a74a6770`, revert `25a01603`).** `translated_heap_index` reserved
  `MAX_DESCRIPTOR_BINDINGS_V3 * 5` per slot, the producer encoded the absolute
  cell `plane*MAX + entry`, and the host decoded the plane from the stage mask.
  `c82_stage_heap_planes_gpu` proved `vertex_cell=32 fragment_cell=64
  left=[255,128,0,255] right=[0,0,0,255]` and failed on the base. But it removed
  no live streak (`shot-0060` stayed `18/14/14/13`), and the only head carrying
  it produced a 22 s GPU slow buffer (`gpu_time slow=2 max_ms=22081`) while
  every pre-T3 boot, including the immediately preceding control, recorded
  `slow=0` (max 56 ms). The framegraph is not a T3 regression: `c81-final2` and
  `c82-final` both sampled 2 passes at f1800, so the control's 34-pass frame is
  a trajectory difference. The merge was reverted as a precaution.

#### Live measurements

| boot | source | window | presents | consent | GPU errors | failed samples | refusals | `slow`/max ms | streaks | outcome |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|
| `c81-final2` | `20a24270` | 540 s | 1,806 | f1200 | 0 | 0 | 0 | 0 / 14 | 13 | `+0x4e9b54a` |
| `c82-final` (with T3) | `36f6be8d` | 540 s | 1,875 | f1200 | 0 | 0 | 0 | 2 / 22,081 | 13 | `+0x23cf683` |
| `c82-control-pret3` (same tree) | `9d1ab967` | 540 s | 1,812 | f1200 | 0 | 0 | 0 | 0 / 56 | 13 | `+0x4e9b54a` |
| `c82-final2` (shipped head) | `25a01603` | 540 s | 1,831 | f1200 | 0 | 0 | 0 | 0 / 51 | 13 | `+0x4e9b54a` |

`c82-final2` recorded `gpu_fault_summary errors=0 ring_overflow=44415`,
`gpu_time buffers=4306 total_ms=3424 max_ms=51 slow=0`,
`pass_sample_failures=0`, `host_refused_submissions=0`, `d3dmetal_loaded=False`,
compute `17,562 encoded / 0 refused`, 8,660 draws and 39,656 indexed draws
encoded, 0 refused. The legal page `shot-0060` is `18/14/14/13`. The dbghelp
`+0x1d549` line is the crash handler; the real first-chance fault is
`+0x4e9b54a` (`read 0xc`). One sampled control frame enumerated 34 passes /
411 draws at f1800 (`scene_nonzero_pixels=4096 scene_max_rgba=128,128,127,127`)
but the sampled pixels are not a lit world; other boots sampled 2 passes at
f1800, so this is a trajectory observation, not a gate pass.

#### Hardware observations

The serialized matrix on `36f6be8d` passed **72 of 72 steps**; the shipped head
`25a01603` passed **71 of 71** (the T3-only target is gone). Both cover the
optimized builds, the four lib suites, every checked-in Metal `*_gpu` target for
Cycles 66–82, the mesh/xmem targets, ARM64 and Windows all-targets checks for
metal/gpu/hle/loader, and `git diff --check`, with every Metal target under
`MTL_DEBUG_LAYER=1`, one at a time, inside the GPU lock. An armed boot
(`c82-trap-validate`) logged 8,287 `tail_write_trap` lines with real RIPs.

#### Negative results

* The write trap proves the title writes the tails and names recurrent writer
  RVAs and the `+0x4e9b54a` crash stack, but the exact corrupting store landed
  between re-arms; the overwriter is not yet named.
* The per-stage heap plane is a correct invariant that removes no live streak;
  the live residual is pipeline 8853's own selected root-1 table naming the
  registry page (`+0x160 = 0x45495676, 0x0003407f, 0x1, 0`), not a cross-plane
  overwrite. It was reverted.
* The c81-tail2 GPU fault is linked to the title block reuse (same `0x7e00ffff`
  shape) but the old logs cannot reconstruct the faulted address.

#### Open gates

0. Strict world gate (20+ scene passes, lit world, `errors==0`, `slow==0`): the
   shipped tree runs clean (`slow=0`, `errors=0`) but still crashes at
   `+0x4e9b54a` and no lit world frame is captured.
1. The 13 live text streaks: unchanged; the plane invariant is reverted; the
   residual is pipeline 8853's own registry-page table binding.
2. `+0x4e9b54a`: title-side block reuse reconfirmed; exact writer RVA not yet
   captured.
3. The post-consent GPU address fault: attribution now possible; not fixed.
4. `compute_dispatch_placeholder` remains ~21,000/boot.

### Cycle 83 — The streak premise was wrong, the descriptor heap is a frame arena, and the survived guest fault becomes a GPU fault

Cycle 83 set out to remove the 13 legal-page text streaks and the `+0x4e9b54a`
placed-heap lifetime crash, then reach a lit 3D world. **Neither defect is
fixed and the strict world gate is not met.** The cycle instead overturned the
premise the previous three cycles used for the streaks, established what the
crashing memory actually is and which emulator contract gates its reuse, and
shipped one diagnostic. One 540 s boot survived the guest fault for its whole
window and exposed the post-consent GPU address fault on a named pipeline.

#### Architecture decisions and integration commits

- **ADR-C83-1 — `+0x160` in the text constant block is an embedded view
  descriptor, not a projection.** Decoding the captured 512-byte constant block
  of the 870-vertex paragraph (`table-ff00-entry-0`) dword by dword shows
  32-byte `vVIE` records at `+0x60`, `+0x140`, `+0x160`, `+0x180` and `+0x1a0`
  — the title copies its descriptors into constant memory and the shader loads
  them from there — while the position transform is a 2 × 4 at `+0x40/+0x50`
  (`x' = 2.536e-5·x + 0.0344`, `y' = −4.508e-5·y + 0.2376`). The
  `root=1 index=3` resolutions that Cycles 81–82 read as the "projection reach"
  are `stage_mask=0x10` (compute) requests whose raw slot decodes to a block
  `0xa0` bytes past the table; that block holds title objects (image-relative
  pointers, list links), not constants.
- **ADR-C83-2 — The captured text draw is not the streaked draw.** The host
  capture reads all 580 referenced vertices (stride 20, `float2` position at
  `+12`) from the Metal buffer the GPU binds; every line is monotone in x up to
  ~35,700 units and wraps to 56.25 on the next line, with no runaway value. The
  live streak geometry is different from a bad projection: each affected line
  renders normally up to one glyph, that glyph stretches to the right edge,
  every later glyph on the same line is absent, and the next line starts
  cleanly (one list line is complete). The defect is a per-line horizontal
  runaway in another draw. The deterministic rows (`18/14/14/13`, identical
  rows since Cycle 79) argue against a recycle race.
- **ADR-C83-3 — Eager descriptor resolution is not the cause (`46e5a1dd`).**
  D3D12 descriptor tables are volatile until execution, and the producer
  resolves raw slot bytes at bind/draw time. `VICTORY_LATE_DESCRIPTOR_AUDIT=1`
  (diagnostics builds) snapshots the first eight slots of every table bind and
  every translated-table request per list, and re-reads them at
  `ExecuteCommandLists`. The 540 s boot `c83-late1` printed **0 changed
  slots** (512 translated-entry resolutions audited: 511 `Cbv`, 1 texture
  `Uav`). Disarmed cost is one cached boolean. Negative result, kept as an
  instrument.
- **ADR-C83-4 — The 38 MiB shader-visible descriptor heap is the title's
  frame arena, and page reuse is gated by fence completion.** The
  1,245,184-descriptor CBV/SRV/UAV heap is placed in title memory (`source=2`,
  the same range the ledger names `gpu.heap.placed`). The title carves it into
  128 KiB pages: per-draw descriptor tables, constants and title objects live in
  a page, and the last `0x18` bytes hold a trailer node `{next, tracker,
  value}`. On reacquire the title walks the trailer and waits until the
  tracker's `ID3D12Fence::GetCompletedValue` reaches `value`; a pooled page is
  reused only when its 56-bit retire token (queue index in the top byte) is
  reached. Every corrupted tail in Cycles 81–82 ends on a 128 KiB boundary, and
  `+0x4e9b54a` is that walk dereferencing an overwritten tracker. The contracts
  that could recycle a page early or write into an idle one were audited by
  reading and excluded: guest fence publication (`fetch_max`, only from the
  shared completion page), host completion (only from the completed handler for
  the asynchronous transport; the IPC-side publish is guarded), one device
  command queue, bottom-of-pipe writes (staged, applied once at proven
  completion), rect-list rewrites (host-owned buffers only), and no queue-wait
  or async-bind timeouts recorded. The Cycle 82 corruption pattern
  (`ffff007e 00000000 ffff007e ffff007e ffff007e 0f000000`) reads as repeated
  RGBA8 texels, consistent with a GPU or texel write that the CPU write trap
  cannot observe. Not root-caused.

#### Live measurements

| boot | source | window | presents | consent | GPU errors | failed samples | refusals | `slow`/max ms | streaks | outcome |
|---|---|---:|---:|---|---:|---:|---:|---|---|---|
| `c82-final2` (before) | `25a01603` | 540 s | 1,831 | f1200 | 0 | 0 | 0 | 0 / 51 | 13 | `+0x4e9b54a` |
| `c83-armed1`² | `7f9dd7a2` | 540 s | n/a | f1800 | n/a | n/a | n/a | n/a | 15 | `+0x23cf683` |
| `c83-late1` | `46e5a1dd`¹ | 540 s | 2,007 | f1200 | **14,187** | 0 | 0 | 0 / 12 | 13 | survived; post-consent GPU address fault |

¹ Built from the working tree later committed as `46e5a1dd`, before a
whitespace-only `rustfmt` of the new module; `sha256.before == .after` for all
three binaries.
² Launched by an earlier, aborted session of this cycle on the unmodified
tree; the guest crashed before the host wrote its end-of-boot summaries, so
only the crash site, the consent frame and the `shot-0060` census (taken at a
different trajectory point: `18/15/18/15`) are available.

`c83-late1` ran with the heap and late-descriptor audits armed:
`status=PASS boot_class=presenting-timeout`, `gpu_time buffers=16942
total_ms=2428 max_ms=12 slow=0`, `pass_sample_failures=0`,
`host_refused_submissions=0`, `d3dmetal_loaded=False`, `0` survivors. It is
the first 540 s boot since `c81-tail2` to survive `+0x4e9b54a` (the fault is
intermittent; `c83-armed1` on the unmodified tree crashed at the other known
site `+0x23cf683`). Surviving it exposes the post-consent GPU address fault:
`gpu_fault_summary errors=14187 first_seq=4351 signatures=2`, first fault a
page fault in render pipeline `17501` (shader `dd5883c2b7346e64`) followed by
Metal's ignored-submission cascade. Framegraph: f600 `scene_passes=4
scene_nonzero_pixels=16384`, f1200 `4` passes / 46 draws, f1800 `2` passes /
5 draws — no lit world. Legal page `shot-0060`: `stretched_rows=18 bands=14
streak_rows=14 streak_bands=13`, unchanged.

#### Hardware observations

The serialized matrix (`.swarm/bin/c83-validate.sh`, the Cycle 82 matrix
unchanged because Cycle 83 adds no GPU target) passed **71 of 71 steps** on the
tree committed as `46e5a1dd`: both optimized `--profile diag` builds,
`victory-metal` lib 957 passed / 11 ignored, `victory-shader` 460 / 5 ignored,
`victory-gpu` lib 742 / 1 ignored, `victory-hle` lib 89, every checked-in Metal
`*_gpu` target for Cycles 66–82 under `MTL_DEBUG_LAYER=1`, one at a time inside
the GPU lock, the mesh and xmem targets, the ARM64 and Windows `--all-targets`
checks and `git diff --check`. The new audit is compiled only for the Windows
diagnostics guest, so no ARM64 test exercises it; its live evidence is the
`c83-late1` boot. Hardware: Apple M4 Max (16 CPU cores, 64 GiB), macOS 27.0.

#### Negative results

* The `+0x160` projection premise of Cycles 81–82 is false; the per-stage
  table and heap-plane work targeted a projection that is not there.
* Record-time versus execute-time descriptor bytes: 0 changes in 540 s.
* No early-completion or host-write path into title pages was found in the
  fence, completion-page, bottom-of-pipe, rect-list, queue-wait or async-bind
  contracts.

#### Open gates

0. Strict world gate: not met (`errors=14,187` when the guest survives; 4
   scene passes peak; no lit world frame).
1. Text streaks: 13, unchanged. Next: capture the streaked draws (not the
   870-vertex paragraph) and compare per-glyph x on the GPU output.
2. `+0x4e9b54a`: mechanism known (128 KiB arena page trailer overwritten while
   pooled), writer unknown. Next: a host-side check that no GPU write range
   (UAV, copy destination, texel copy) covers a live page trailer.
3. Post-consent GPU address fault: named to render pipeline `17501`
   (`dd5883c2b7346e64`) at `seq=4351`; not fixed.
4. `compute_dispatch_placeholder` remains ~21,000/boot.

Evidence: `.swarm/logs/c83-{armed1,late1}/`, `.swarm/logs/c83-validation-*`,
`.swarm/reports/c83-codex-world.md`.

### Cycle 84 — The page table was never bound: a missing daemon delegation

Cycle 84 set out to stop the post-consent GPU page faults that Cycle 83 named
to the mesh library `dd5883c2b7346e64`. That library declares a three-entry
top-level argument buffer (a 64-byte constant, an SRV and a UAV in space 2,
`MEMORY_SPACE`). Live telemetry showed why reads through space 2 could not
work: `c83-late1` recorded `requests=456,803 no_map=456,803 bindings=0
updates=0 ranges=0`. Every flush that wanted the title page table found no
map, so every translated stage that dereferenced a title address read the
zero fallback.

**The page table is now bound live, but the strict world gate is not met.**
One 540 s boot that survived the guest fault still recorded 9,168 GPU errors,
and no lit 3D world was captured.

#### Architecture decisions and integration commits

- **ADR-084-1 — Forward the title-memory map through the live daemon
  (`c590b2d6`).**
  - *Cause.* The guest sent the map (wire kind 11) and `IpcHost` accepted
    it. `BatchExecutor::set_title_memory_map` has a no-op default.
    `DirectMetalTransport` overrides it, but `DaemonExecutor`, the executor
    that `victory_metal_host` actually runs, did not delegate it. Every
    accepted map was therefore dropped one call before the transport.
    `apply_descriptor_heap_updates` was undelegated in the same way, but the
    submit path re-applies heap updates, which masked it. This is the defect
    class of the Cycle 05/07 missing delegations.
  - *Fix.* Both methods now forward to the transport. The host publishes
    `title_map_{received,applied,updates,refusals,published,published_ranges,missing,ranges}`.
  - *Test.* A bin test proves the map reaches `TitleMemory` through the
    daemon. It fails when the forwarder is stubbed.
- **ADR-084-2 — Coalesce contiguous title views before the range cap
  (`c30637f9`).**
  - *Cause.* The first live boot with the fix delivered exactly 65,536
    ranges, which equals both the guest's enumeration cap and the host's
    `MAX_RANGES`. The view table is address-ordered, so the top of the
    title's address space was dropped silently.
  - *Fix.* Views that continue one another in both VA and share-file offset
    of one allocation are merged first. The merge is a portable, unit-tested
    helper beside `GuestMapping`.
  - *Effect.* Mapped pages went from 107,120 to 310,496: about 65 % of the
    mapped title memory had been missing. Map re-sends fell from 14,602
    chunks to 2,594.
- **ADR-084-3 — Opt-in GPU-write overlap watch (`c4c5f5ac`, harvested from
  worker `1a5a363f`) with a separate placed-heap budget (`791b1cee`).**
  - *What it does.* Every recorded GPU write destination is compared with
    the live 128 KiB page-trailer registry. Destinations covering a
    placed-heap trailer are refused by name.
  - *Budget defect.* In the first armed boot, 96 conservative render-target
    hits on secondary resource tails used up the shared report budget by
    frame 914. Placed-heap hits now have their own budget and a `primary=`
    field.
- **ADR-084-4 — Mesh-stage `MEMORY_SPACE` GPU proof (`d21a5780`).**
  - *Setup.* An emit-translated mesh program (user data at `s[8:9]`) takes
    its clip `w` from `global_load_dword` at the title address in root
    constants `b0`. Apple's converter builds the mesh pipeline.
  - *Result.* The mapped address draws 64/64 white pixels and an unmapped
    address draws none. Telemetry shows `no_map` unchanged, `misses=0` and
    no failed command buffer under `MTL_DEBUG_LAYER=1`. Clearing the map
    fails the test.

#### Live measurements

All boots: Apple M4 Max, 540 s, optimized `--profile diag`, gamepad input,
fault recorder, tail watch and GPU-write watch armed, framegraph probe every
600 frames, window PNG captures. Every boot is binary-identical before and
after, crossed consent at f1200, used no D3DMetal module and left 0 survivors.

| boot | tree | presents | outcome | `no_map` / requests | ranges / pages | GPU errors | `slow` / max ms | failed samples | refusals | host p50/p95/p99 ms |
|---|---|---:|---|---|---|---:|---|---:|---:|---|
| `c83-late1` (before) | `46e5a1dd` | 2,007 | survived | 456,803 / 456,803 | 0 / 0 | 14,187 | 0 / 12 | 0 | 0 | — |
| `c84-armed1` | `c4c5f5ac` | 1,835 | `+0x4e9b54a` at 2 m 57 s | **0** / 59,267 | 65,536 (capped) / 107,120 | **0** | 0 / 46 | 0 | 0 | 0.005 / 2.32 / 5.32 |
| `c84-armed2` | `c30637f9` | 1,908 | `+0x4e9b54a` at 3 m 21 s | **0** / 83,924 | 18,596 / 310,496 | **0** | 0 / 59 | 0 | 0 | 0.005 / 2.47 / 5.78 |
| `c84-final` | `c30637f9` | 1,999 | **survived 540 s** | **0** / 275,040 | 36,997 / 329,649 | **9,168** | 0 / 42 | 0 | 0 | 0.005 / 3.68 / 7.29 |

- **Armed boots.** `c84-armed1` and `c84-armed2` recorded **0 GPU errors**
  for their whole windows (11,946 and 13,529 submits). Before Cycle 84 the
  first fault arrived at seq 4,351.
- **`c84-final`.**
  - It survived the guest fault but recorded `errors=9,168 signatures=2`
    from 2 m 17 s on.
  - The first fault was render pipeline `12807` (`532abaa4a35ce207`) at sub
    4,176. Pipeline `17491` (`dd5883c2b7346e64`) faulted at sub 4,455, after
    the same shader had completed cleanly earlier in the faulted buffer.
  - Table misses cannot be the cause, because the null block is 4 GiB. The
    residual faults are intermittent and depend on the trajectory.
- **Framegraph and PNGs.** Every boot peaks at 4 scene passes (f600, f1200)
  and drops to 2 passes / 5 draws at f1800. The PNGs after consent are dark
  or black.
- **`+0x4e9b54a`.** In `c84-armed2` the crash read `0x7e00ffff7e01000b`,
  the RGBA8-like pattern from Cycle 82. The fixed watch recorded **0
  placed-heap overlaps** for every recorded GPU write up to the crash:
  copies, texture uploads and readbacks, resolves, clears, render targets and
  UAV-table buffers.

#### Hardware observations

`.swarm/bin/c84-validate.sh` passed **74 of 74 steps** on `c30637f9`. The
matrix is the Cycle 83 matrix plus the `victory_metal_host` bin tests and
the Cycle 84 targets:

- both optimized `--profile diag` builds;
- lib suites: `victory-metal` 957 passed / 11 ignored, `victory-shader`
  460 / 5 ignored, `victory-gpu` 744 / 1 ignored, `victory-hle` 89, and the
  host bin 25;
- every Cycle 66–84 Metal `*_gpu` target under `MTL_DEBUG_LAYER=1`, run one
  at a time inside the GPU lock, including `c84_memory_space_mesh_gpu`;
- the GPU-crate targets, including `c84_gpu_write_overlap` (7 passed);
- the ARM64 and Windows `--all-targets` checks and `git diff --check`.

Hardware: Apple M4 Max (16 CPU cores, 64 GiB), macOS 27.0.

#### Negative results and harvest decisions

- **Recorded GPU writes are not the `+0x4e9b54a` writer.** With the working
  watch, no recorded GPU write touched a placed-heap trailer.
- **Shader stores through `MEMORY_SPACE` are not the historical cause.**
  Before this cycle those stores went to the null fallback, and the crash
  already occurred then.
- **The worker "recorded mapping" fallback (submit-time views empty) was not
  harvested.** Its premise is false: the live view walk returned more than
  65,536 views. The gap was on the host.
- **The worker change that makes the implicit heaps required when
  `UsedResources` names them was not harvested.** It changes refusal
  semantics, and its report was empty. It stays a candidate for the residual
  faults.

#### Open gates

0. **Strict world gate:** not met. `c84-final` has 9,168 GPU errors, at most
   4 scene passes, and no lit world frame.
1. **Residual post-consent page faults with the table bound**
   (`532abaa4a35ce207`, `dd5883c2b7346e64`). Next: check share-buffer
   unregister and unmap against in-flight tables, then check every table
   entry's `byte_offset + 64 KiB` against its buffer length.
2. **`+0x4e9b54a`:** recorded GPU writes are excluded. The remaining
   channels are shader stores through table and root UAVs, and host writes
   into share memory.
3. **Text streaks:** not worked this cycle.
4. **Map churn:** the whole map is re-sent on every change (6,028 updates in
   `c84-final`). A delta protocol would cut IPC and table rebuilds.

Evidence: `.swarm/logs/c84-{probe1,armed1,armed2,final}/`,
`.swarm/logs/c84-validation-*`,
`.swarm/reports/c84-opus-memory-space-and-world.md`.

### Cycle 85 — Fence-Safe `TitleMemory` Retirement and >4 GiB Share Descriptor Rebasing

**Hypothesis.** The residual post-consent GPU page faults in `c84-final` (`532abaa4a35ce207`, `dd5883c2b7346e64`, `errors=9,168` during 6,028 `TitleMemory` updates) were caused by either (a) releasing or unmapping share-backed `MTLBuffer`s referenced by an in-flight `TitleMemory` page table before GPU completion, or (b) 32-bit byte-offset overflow when a `TitleMemory` descriptor addressed a share allocation larger than 4 GiB.

**Commits (`integrate/metal-arm64`).**
- `37c24bc0` — **Fence-retained `TitleMemory` share retirement & translated-binding capture.** Retains share-backed `MTLBuffer`s referenced by published `TitleMemory` page tables until the GPU completion fence retires the submissions that bound them, keeps residency consistent across updates, and extends `gpu_fault.rs` to capture translated bindings on faulted encoders. Adds `c85_title_memory_lifetime_gpu` (`MTL_DEBUG_LAYER=1`).
- `1008b558` — **Rebase `TitleMemory` descriptors for shares above 4 GiB.** Rebases descriptor base GPU addresses and offsets when a share-backed mapping exceeds the 32-bit offset window so `TitleMemory` entries never wrap or point out of bounds.

**Live measurements (Apple M4 Max, `--profile diag`, 1280×720, 540 s window, fault recorder armed, framegraph `every:600`).**

| boot | source | consent | presents | GPU errors | `slow` / max ms | failed samples | refused | host p50/p95/p99 (ms) | outcome |
|---|---|---|---:|---:|---|---:|---:|---|---|
| `c85-armed1` | `37c24bc0` | f1800 | 2,084 | **0** | 0 / 53 | 0 | 0 | 0.005 / 2.163 / 4.193 | `+0x4e9b54a` (`read 0xc`) |
| `c85-armed2` | `1008b558` | f1800 | 2,056 | **0** | 0 / 30 | 0 | 0 | 0.005 / 1.751 / 3.486 | `+0x4e9b54a` (`read 0xc`) |
| `c85-armed3` | `1008b558` | uncrossed (driver stopped) | 15,738 | **0** | 0 / 4 | 0 | 0 | 0.003 / 0.719 / 0.758 | clean 540 s UI timeout |

**Validation.** `c85_title_memory_lifetime_gpu` and `c84_memory_space_mesh_gpu` passed under `MTL_DEBUG_LAYER=1` inside `gpu-lock` (alongside steps 1–48 of the Cycle 85 matrix); `victory-metal --lib` (958 passed, 11 ignored), `victory-gpu --lib`, ARM64 + Windows `--all-targets` checks, and `git diff --check` all passed.

**Negative results & operational note.** Both post-consent boots (`c85-armed1`, `c85-armed2`) recorded `0` GPU faults and `gpu_time slow=0`, but both terminated on the intermittent `+0x4e9b54a` (`read 0xc`) crash before surviving a full 540 s post-consent world window, so a 540 s post-consent survival run without `+0x4e9b54a` is still required to confirm the `c84-final` fault class (`errors=9,168`) is fully closed. The UI text-streak family (`9518..9535`) was not modified this cycle.

**Open gates.**
0. **Strict world gate:** not met (`c85-armed1/2` hit `0` GPU errors and `max_ms=30–53`, but exited on `+0x4e9b54a` at ~2,060 presents before 20+ lit world passes).
1. **`+0x4e9b54a` (`read 0xc`):** remains the primary obstacle to surviving into the 3D world; shader UAV stores and host-side share writes remain the unexcluded channels.
2. **UI text streaks (`9518..9535`, `slot 3`, stride 16, `±32765` / `+32764` corners):** next UI target.

Evidence: `.swarm/logs/c85-{armed1,armed2,armed3}/`, `.swarm/logs/c85-validation-*`.

### Cycle 86 — Placed-Heap Trailer UAV Guards and First 540 s Post-Consent Survival with Live Fault Attribution

**Hypothesis.** Shader UAV writes overlapping the placed-heap trailer region (via either root/table UAV binds or independently published translated descriptor entries) could corrupt the guest frame arena (`+0x4e9b54a`). Guarding resolved and translated UAV ranges before pinning—and covering `u64` guest/share end-offset overflow—tests whether UAV trailer overlap drives the crash and isolates the remaining post-consent GPU page fault.

**Commits (`integrate/metal-arm64`).**
- `724257ea` — **Guard resolved UAV binds against placed-heap trailers.** Refuses root and table UAV bindings whose resolved range overlaps a watched placed-heap trailer before pinning, while permitting boundary-exact non-overlapping binds.
- `e7b450bc` — **Guard translated UAV binds and extend overlap/streak proofs.** Extends `resolve_descriptor` (`crates/victory-gpu/src/native_metal/bindings.rs`) to enforce `guard_uav_range("UAV.descriptor", ...)` on `DescriptorKind::Uav` before retaining share pins, verifies both guest and share range ends fit in `u64`, and adds targeted regression tests in `c84_gpu_write_overlap.rs`, `c74_buffer_index_gpu.rs`, and `c80_glyph_streaks_gpu.rs` (including an indexed dynamic-stride float-position test matching the UI streak census).

**Live measurements (Apple M4 Max, `--profile diag`, 1280×720, 540 s window, fault recorder armed, framegraph `every:600`).**

| boot | source | consent | presents | GPU errors | `slow` / max ms | failed samples | refused | host p50/p95/p99 (ms) | outcome |
|---|---|---|---:|---:|---|---:|---:|---|---|
| `c86-final-retry` | `724257ea` | f1800 | 2,072 | **0** | 0 / 15 | 0 | 0 | 0.004 / 1.050 / 2.584 | `+0x4e9b54a` (`exit 5`) |
| `c86-final-translated-uav` | `e7b450bc` | f1800 | 2,188 | 10,726 | 0 / 66 | 0 | 0 | 0.005 / 3.550 / 6.154 | **clean 540 s timeout** (`0` crashes, `0` survivors) |

**Validation.** `c86-continuation-validation.sh`: **16/16 passed, 0 failed** (`build-windows-guest`, `build-arm64-host`, `c74_buffer_index_gpu`, `c80_glyph_streaks_gpu`, `c37_pipeline6_gpu`, `c84_memory_space_mesh_gpu`, `c85_title_memory_lifetime_gpu`, `c84_gpu_write_overlap`, `test-metal-lib`, `test-shader`, `test-gpu-lib`, `test-hle-lib`, `test-host-bin`, `check-arm64-all-targets`, `check-windows-all-targets`, `diff-check`).

**Key findings & negative results.**
- `c86-final-translated-uav` survived the entire 540 s post-consent window with `0` guest crashes, `0` host refusals, `0` slow command buffers (`13,264` buffers, `max_ms = 66`), and `0` survivors. Visual inspection during Cycle 86 live testing also showed the first ~5 world light sources rendering on screen before the faulted pass.
- However, `c86-final-translated-uav` still hit `MTLCommandBufferErrorDomain code=3` (`kIOGPUCommandBufferCallbackErrorPageFault`, `10,726` total errors, `2` signatures) starting at `sub=4513` in `pass=6 kind=render pipe=13104 shader=e52fc000212c4ac4` (Mesh+Fragment, `root2:3/3:heaps=bound,bound:required=0x3`). Notably, the same pipeline `13104` (`e52fc000212c4ac4`) **completed cleanly** in `pass=0`, `pass=3`, and `pass=4` of that very command buffer (and `pipe=13433` `dd5883c2b7346e64` completed in `pass=1, 2, 5`) before `pass=6` faulted, followed by `code=4 Ignored` at `sub=4604`.

**Open gates.**
0. **Strict world gate:** not met (540 s post-consent survival achieved, but `pipe=13104` `shader=e52fc000212c4ac4` page fault at `sub=4513` triggers `code=4` ignored submissions and blocks the full 20+ pass lit 3D world).
1. **Post-consent GPU Page Fault (`sub=4513`, `pass=6`, `pipe=13104`, `shader=e52fc000212c4ac4`):** primary Cycle 87 target — determine why pass 6 faults when passes 0/3/4 with the same pipeline succeed in the same command buffer.
2. **UI text streaks (`9518..9535`, `slot 3`, stride 16, `±32765` / `+32764` corners):** secondary Cycle 87 target (`streak_bands == 0`).

Evidence: `.swarm/logs/c86-{final-retry,final-translated-uav}/`, `.swarm/logs/c86-continuation-*.log`.

### Cycle 87 — Direct Rect-List Affine Attribute Extrapolation (`streak_bands: 13 → 0`) and Per-Encoder Fault Attribution

**Root cause of the 13 UI text streaks (Cycles 73–87).** Frame-level auditing of `shot-0060.png` and the raw 3840×2160 swapchain drawable proved that all 13 horizontal streak bands started on the exact viewport diagonal—even on rows without text—because the fullscreen composition `RectList` draw supplied three corners `(0, 0)`, `(0, 2160)`, `(3840, 2160)`, and the host's direct CPU rect-list expander synthesized the fourth corner's *position* as `p0 + p2 - p1 = (3840, 0)` while **copying all non-position attributes (including UVs) verbatim from vertex 0 `(0, 0)`**, collapsing horizontal texture sampling onto the diagonal across the right triangle.

**Commits (`integrate/metal-arm64`).**
- `4c688720` — **Per-encoder GPU fault argument & buffer detail capture.** Captures root argument buffers, descriptor heaps, and bound resource details per encoder in `device.rs` and `gpu_fault.rs` so faulted passes print exact binding details without losing priority to completed peers.
- `6d1fd6a7` — **Compute `Affected` encoder bindings & multi-shader fault filters.** Extends fault detail capture to compute encoders marked `Affected` during hangs and supports multiple shader-fingerprint filters.
- `ce1da3fc` — **Indexed glyph offset GPU test.** Exercises slot-3 dynamic stride-16 indexed glyph draws with nonzero vertex-buffer offsets and nonzero `first_index` on Metal hardware (`c80_glyph_streaks_gpu`).
- `9f5ee712` — **Preserve affine attributes across direct rect-list corners.** Extrapolates all declared floating-point vertex attributes as `p0 + p2 - p1` in their declared formats when expanding direct `RectList` vertices (`crates/victory-metal/src/macos/render.rs`, `device.rs`), closing the diagonal UV collapse. Proven on Metal hardware in `c73_ui_streak_gpu` (failed at `(8, 8)` before patch; passed all 320 rectangle pixels with 0 stray pixels after patch).

**Live measurements (Apple M4 Max, `--profile diag`, 1280×720, 540 s window, fault recorder armed, framegraph `every:600`).**

| boot | source | consent | presents | `streak_bands` (`shot-0060`) | GPU errors | `slow` / max ms | refused | host p50/p95/p99 (ms) | outcome |
|---|---|---|---:|---:|---:|---|---:|---|---|
| `c87-probe` | `4c688720` (WIP) | f1800 | 1,889 | 13 | **0** | 0 / 58 | 0 | — / — / 4.427 | `+0x4e9b54a` (`exit 5`) |
| `c87-final` | `4c688720` (WIP) | f1800 | 1,886 | 13 | 1 (`code=2` hang `pipe=14310`) | 0 / 172 | 0 | — / — / 4.772 | `+0x4e9b54a` (`exit 5`) |
| `c87-final2-rectuv` | `9f5ee712` | f1800 | 2,036 | **0** (`stretched_rows=0`) | **0** | 0 / 42 | 0 | 0.004 / 2.030 / 4.190 | `+0x4e9b54a` (`exit 5`, 177 s) |

**Validation.** `c87-validation-rectuv`: **17/17 passed, 0 failed** (`build-windows-guest`, `build-arm64-host`, `c73_ui_streak_gpu`, `c74_buffer_index_gpu`, `c80_glyph_streaks_gpu`, `c37_pipeline6_gpu`, `c84_memory_space_mesh_gpu`, `c85_title_memory_lifetime_gpu`, `c84_gpu_write_overlap`, `test-metal-lib`, `test-shader`, `test-gpu-lib`, `test-hle-lib`, `test-host-bin`, `check-arm64-all-targets`, `check-windows-all-targets`, `diff-check`).

**Open gates.**
0. **Strict world gate:** not met (`c87-final2-rectuv` reached `0` GPU errors, `0` UI streak bands, and `max_ms=42 slow=0`, but exited at 177 s / 2,036 presents on `+0x4e9b54a` before rendering 20+ lit world passes).
1. **UI text streaks (`shot-0060.png`):** **CLOSED** (`13 → 0` bands, `0` stretched rows, all 10 sampled diagonal-right rows vary across RGB channels).
2. **`+0x4e9b54a` (`read 0xc`) & post-consent world faults (`pipe=13104` / `pipe=14310`):** sole remaining focus for Cycle 88.

Evidence: `.swarm/logs/c87-{probe,final,final2-rectuv}/`, `.swarm/logs/c87-final2-rectuv.streak.log`, `.swarm/logs/c87-validation-rectuv-runner.log`, `.swarm/reports/c87-codex-summary.md`.

### Cycle 88 — Fence/Writeback Ordering, `XMem` Sub-Commit Preservation, and Whole-Heap Residency Regression Audit

**Commits (`integrate/metal-arm64`).**
- `ca5a6e43` — **Order native fence publication after guest writebacks.** Ensures guest-visible native fence completion is published only after staged bottom-of-pipe writebacks complete (`crates/victory-gpu/src/native_metal/queue.rs`, `telemetry.rs`).
- `5c749da7` — **Preserve existing reservations on `XMem` sub-commit.** Prevents `XMem` sub-commits from clobbering existing virtual/share reservations (`crates/victory-hle/src/modules/xmem.rs`, `xmem/share.rs`).
- `502ae99f` — **Bind safe view metadata and declare cached heap targets.** Allocates a full `HEAP_VIEWS * 16` zero-initialized `empty_view_metadata` fallback buffer when `VIEW_ADDRESSES` / `VIEW_STRIDES` tables are absent (replacing an 8-byte placeholder), and emits `useResource(READ | WRITE)` for cached whole-heap targets in `flush_abi` (`crates/victory-metal/src/macos/device.rs`, `whole_heap_cache.rs`, `c70d_whole_heap_gpu.rs`, `c84_memory_space_mesh_gpu.rs`).

**Validation.** `c88-validation-final.sh`: **19/19 passed, 0 failed** (all 17 Cycle 87 steps plus `c70d_whole_heap_gpu` and `c88-whole-heap-residency-list`).

**Live measurement (`c88-final`, `502ae99f`, M4 Max, `--profile diag`, 1280×720, f1800 consent, 540 s window).**
- `presenting_frames = 2,025`, `gpu_fault_summary errors = 0`, `host_refused_submissions = 0`, `sample_failures = 0`, `survivors = 0`, exited on `+0x4e9b54a` (`exit 5`).
- **Critical performance regression caught by Architect audit:** Pushing all `whole_heap_cache` targets into `resources` with `MTL_RESOURCE_USAGE_READ | MTL_RESOURCE_USAGE_WRITE` on **every** `flush_abi` call caused:
  - `encode`: `624 ms (max 3 ms)` → **`36,757 ms (max 1,769 ms)`** (**59× slower**)
  - `submit_hold`: `4,808 ms (max 29 ms)` → **`113,872 ms (max 5,441 ms)`** (**24× slower**)
  - `gpu_time`: `3,117 ms (max 42 ms, slow=0)` → **`22,728 ms (max 1,057 ms, slow=1)`** (**7.3× slower**, due to `READ | WRITE` hazard serialization)
  - `host p99`: `4.190 ms` → **`105.832 ms`** (**25× slower**)
- Because of this regression, **`main` is held at `cycle-87` (`2ea32c50`)** while `integrate/metal-arm64` is pushed for Cycle 89 to move whole-heap residency into the persistent `MTLResidencySet` (or deduplicated once-per-encoder batching without spurious `WRITE` hazards) before fast-forwarding `main`.

**Open gates.**
0. **Perf regression in `502ae99f` (`device.rs:16358`):** P0 first fix for Cycle 89 — restore `encode < 1 s`, `host p99 < 5 ms`, and `gpu_time slow == 0`.
1. **`+0x4e9b54a` (`read 0xc`) & strict lit-world gate:** primary Cycle 89 target after fixing `502ae99f` residency overhead.

Evidence: `.swarm/logs/c88-final/`, `.swarm/logs/c88-final.runner.log`, `.swarm/logs/c88-validation-final*.log`.

### Cycle 89 — Queue `MTLResidencySet` Whole-Heap Residency (46× Encode Recovery), `XMem` Boundary Validation, and Global UAV Barriers

**Commits (`integrate/metal-arm64`).**
- `8a48fe91` — **Keep cached heap targets in queue residency.** Registers cached whole-heap targets and the null fallback in the queue's persistent `MTLResidencySet` instead of emitting per-draw `useResource(READ | WRITE)` in `flush_abi`, preserving the `HEAP_VIEWS * 16` zero `empty_view_metadata` fallback. Clean replica binds reach `p95 = 250 ns` across 32 iterations (`c70d_whole_heap_gpu` 3/3 PASS, including exact readback at descriptor index `1,245,183`).
- `1f725115` — **Validate committed `XMem` ranges at host commit/protection boundaries.** Fixes `XMem` refusal classification at host boundaries inside 64 KiB pages (49 `xmem::share` + 20 `dstorage` Wine tests PASS).
- `ff2694fc` — **Translate global D3D12 UAV barriers to Metal ordering.** Forwards `resource == NULL` global UAV barriers across wire v3 to Metal encoder ordering (`c89-global-uav-barrier` PASS under `MTL_DEBUG_LAYER=1`).

**Performance recovery (`c87` vs `c88` vs `c89`, M4 Max, `--profile diag`, 1280×720, f1800 consent).**

| Metric | `c87-final2-rectuv` | `c88-final` (`502ae99f`) | `c89-final` (`ff2694fc`) |
|---|---:|---:|---:|
| Total `encode` | 624 ms | 36,757 ms | **794 ms** (46× faster) |
| Total `submit_hold` | 4,808 ms | 113,872 ms | **5,982 ms** (19× faster) |
| `host p99` | 4.190 ms | 105.832 ms | **4.696 ms** (22.5× faster) |
| `gpu_time` total / `slow` | 3,117 ms / 0 | 22,728 ms / 1 | **3,299 ms / 0** (`max_ms=46`) |
| `shot-0060.png` `streak_bands` | 0 | 0 | **0** |

**Validation.** `c89-validation-final.log`: **21/21 passed, 0 failed** (all 19 Cycle 88 steps plus `c89-global-uav-barrier` and `committed-diff-check`). Because performance is fully restored and `slow == 0`, **`main` is fast-forwarded to `cycle-89`**.

**Transition census & Cycle 90 leads.**
- `c89-final` presented `2,033` frames (`0` host refusals, `0` sample failures, `1` GPU fault at `sub=5053 compute pipe=9203 shader=3bffbb585430215c`) before exiting on `+0x4e9b54a` (`exit 5`). A 240 s diagnostic retry (`c89-fault-detail`) exited at `2,037` presents with a different compute hang (`sub=5453 pipe=19478 shader=ced00d64ee07ebb6`).
- Transition census in `c89-final` pinpoints three concrete unbacked-memory channels still firing right before the crash: **two GPU→CPU readback destinations without registered share backing**, **unresolved compute root views**, and **`16,384` `sub-commit` / `4,096` `outside-xmem` lookups** (plus placed textures without device memory). Establishing allocation provenance and fence-ordered writeback / share backing for those private ranges is the primary Cycle 90 target.

Evidence: `.swarm/logs/c89-{final,fault-detail}/`, `.swarm/logs/c89-validation-final.log`, `.swarm/reports/c89-codex-summary.md`.

### Cycle 90 — Shared File-Backed Committed Readback Buffers (`36 → 0` Refusals) and Repeatable Compute Hang Attribution

**Commits (`integrate/metal-arm64`).**
- `0864780b` — **Share committed Metal readback buffers and trace backing provenance.** Provenance tracing identified both refused texture-copy destinations (80 B and 16 B) as committed D3D12 `READBACK` buffers (`heap_kind=3`) allocated through the `XMem` hook. Committed Metal `READBACK` buffers now own an aligned file-backed `XMem` share view so the ARM64 Metal host writes directly into the same bytes the Win64 guest maps, ordered behind Metal completion via `ca5a6e43`.

**Validation.** `c90-validation-final.log`: **22/22 passed, 0 failed** (all 21 Cycle 89 checks plus expanded `c74_copy_roundtrip_gpu` proving exact 80 B and 16 B RGBA32 readback with surrounding-byte preservation under `MTL_DEBUG_LAYER=1`, plus 50 `XMem` and 20 `DirectStorage` Wine tests).

**Live measurements (`c90-final` & `c90-compute-fault`, `0864780b`, M4 Max, `--profile diag`, 1280×720, f1800 consent).**
- **Readback refusals eliminated:** 9 shared readback buffers created; destination registration refusals dropped **`36 → 0`**.
- **Perf & UI intact:** `encode = 785 ms`, `host p50/p95/p99 = 0.004 / 2.234 / 4.622 ms`, `shot-0060.png` `streak_bands = 0`, `host_refused_submissions = 0`, `survivors = 0`.
- **Repeatable compute hang isolated (`ced00d64ee07ebb6`):** Across `c89-fault-detail`, `c90-final` (`sub=5586`, `2,040` presents), and `c90-compute-fault` (`sub=5580`, `2,039` presents), compute shader `ced00d64ee07ebb6` repeatedly hung for `4.0–5.0 s` (`kIOGPUCommandBufferCallbackErrorHang`, `groups = 9/2/4/1 × 1 × 1`, `local = 64 × 1 × 1`), triggering `148` subsequent `code=4 Ignored` command buffers before the guest exited at `~2,040` presents.
- **Remaining unbacked census:** `1,032` nonzero compute root-view refusals across 396 distinct addresses (`8,192` `sub-commit`, `4,096` `outside-xmem`) and zero-address placed-texture descriptors (no null texture entry in wire v3 typed tables).

**Open gates (Cycle 91 targets).**
0. **Repeatable compute hang (`shader=ced00d64ee07ebb6`, `local=64×1×1`):** inspect translated IR/DXIL/MSL and live root bindings for `ced00d64ee07ebb6` (e.g. Wave64 two-slot control flow, spin-wait, or zero-read from an unresolved root view) to restore `gpu_time slow == 0` and `errors == 0`.
1. **Unresolved compute root views & null placed-texture wire entry:** resolve the remaining `1,032` nonzero compute root-view refusals and support null texture descriptors in wire v3 typed tables.
2. **Strict lit-world gate:** 540 s post-consent survival with `errors == 0`, `slow == 0`, `streak_bands == 0`, and 20+ lit 3D world passes.

Evidence: `.swarm/logs/c90-{provenance,final,compute-fault}/`, `.swarm/logs/c90-validation-final.log`, `.swarm/reports/c90-codex-summary.md`.

### Cycle 91 — Wide Sparse Translated Descriptor Tables, Zero-Address Placed-Texture Null Slots, and `ced00d64ee07ebb6` Hang Closure

**Commits (`integrate/metal-arm64`).**
- `53a87a6e` — **Wide sparse translated descriptor tables, zero-address placed-texture null slots, and shader dump capture.**
  - Extends translated descriptor-table publishing (`crates/victory-gpu/src/native_metal/producer.rs`, `crates/victory-metal/src/wire_v3.rs`, `device.rs`) to support wide sparse compute tables spanning beyond the first wire record (`c91_compute_reads_and_writes_sparse_table_entries_across_wire_record_boundary` in `c74_buffer_index_gpu.rs` PASS under `MTL_DEBUG_LAYER=1`).
  - Treats zero-address placed textures as explicit empty table slots (`a_zero_address_placed_texture_is_an_empty_table_slot` in `crates/victory-gpu/src/list.rs`).
  - Adds opt-in selected shader dumping (`dump_selected_shader`, `selected_shader_id`, `compute_shader_id`) in `ipc_host.rs`, `gpu_fault.rs`, and `registry.rs`.

**Validation.** `c91-validation-final.sh`: **22/22 passed, 0 failed** (`build-windows-guest`, `build-arm64-host`, `c73_ui_streak_gpu`, `c74_buffer_index_gpu`, `c74_copy_roundtrip_gpu`, `c80_glyph_streaks_gpu`, `c37_pipeline6_gpu`, `c70d_whole_heap_gpu`, `c84_memory_space_mesh_gpu`, `c85_title_memory_lifetime_gpu`, `c84_gpu_write_overlap`, `test-metal-lib`, `c88-whole-heap-residency-list`, `c89-global-uav-barrier`, `test-shader`, `test-gpu-lib`, `test-hle-lib`, `test-host-bin`, ARM64 + Windows `--all-targets`, `diff-check`, `committed-diff-check`).

**Live measurements (`c91-final`, `53a87a6e`, M4 Max, `--profile diag`, 1280×720, f1800 consent).**
- **Compute hang eliminated:** `gpu_fault_summary errors = 0` (down from `150` in `c90-final`), `gpu_time buffers = 2,177`, `total_ms = 2,290`, **`max_ms = 9`, `slow = 0`** (down from `max_ms = 4,010, slow = 2`).
- **Translated-table warnings cut 75%:** `a translated table entry could not be resolved` dropped **`850 → 213`**.
- **Perf & UI:** `encode = 386 ms (max 3 ms)`, **`host p50/p95/p99 = 0.005 / 1.045 / 2.052 ms`**, `shot-0060.png` `streak_bands = 0`, `stretched_rows = 0`, `host_refused_submissions = 0`, `sample_failures = 0`, `survivors = 0`.
- **Remaining exit:** `c91-final` presented `2,023` frames before exiting on `+0x4e9b54a` (`exit 5`).

**Open gates (Cycle 92 targets).**
0. **`+0x4e9b54a` (`exit 5` at ~2,023 presents):** primary blocker to 540 s post-consent survival and 20+ lit 3D world passes.
1. **Remaining 213 unresolved translated table entries & 396 distinct nonzero compute root-view addresses:** investigate whether any remaining unbacked guest buffer or descriptor-table entry triggers the transition crash.

Evidence: `.swarm/logs/c91-{investigate,final}/`, `.swarm/logs/c91-streak-0060.txt`, `.swarm/logs/c91-validation-final-*.log`.


### Cycle 92 — Native `Wait32/64` Queue Ordering, Write-Only Bottom-of-Pipe Writes, Unlocked Held Pump, and Warm Stage-Translation Memoization

**Commits (`integrate/metal-arm64`).**
- `edee2da2` — **Enforce `Wait32/64` queue ordering, execute write-only bottom-of-pipe lists, unlock `NATIVE_HELD` across I/O, and memoize stage translation.**
  - Restores `ID3D12GraphicsCommandList::Wait32BitValueX` / `Wait64BitValueX` and bottom-of-pipe ordering on `VICTORY_BACKEND=metal` (`crates/victory-gpu/src/list.rs`, `native_metal/producer.rs`, `native_metal/queue.rs`, `hold.rs`, `queue.rs`, `fence.rs`): mid-list waits cut recordings into continuation segments (`MetalProducer::cut_segment`, `NativeSegment`) queued FIFO per queue in an unlocked `NATIVE_HELD` state (`NativeHeldState` + `Held::pop_next_ready`) while re-emitting `SetDescriptorHeaps` lazily when subsequent encoders open. Write-only command lists with zero Wire v3 commands arm or apply their `BottomOfPipeWrite`s directly behind `LAST_SEQUENCE` via `submit_write_only_writes` rather than being dropped at `batch.is_empty()`. Adds `FenceWait` age-out safety valves and per-queue front diagnostics in `no_present_sentinel`.
  - Adds opt-in `VICTORY_METAL_HOST_TRAILER_AUDIT=1` in `crates/victory-metal/src/macos/device.rs` to snapshot `0x...ffe8` slots across `>= 1 MiB` buffers before `commit_reserved` and flag post-`waitUntilCompleted` overwrites via `host_trailer_corrupt`.
  - Eliminates synchronous shader re-translation on cached `first_bind` (`crates/victory-gpu/src/native_metal/pso.rs`, `pipeline.rs`): `remember_translation` now checks `pipeline::census::translation_of` and `STAGE_TRANSLATION_MEMO` (`MAX_STAGE_TRANSLATION_MEMO` & `MAX_REMEMBERED_TRANSLATIONS` raised `64 -> 1024`) before re-lifting console shaders, and `select_stage_program_with_translated` reuses the already-decoded `HostShader` user-data layout.

**Validation.** `.swarm/logs/c92-validation.sh` (`c92-validation2.out`): **21 passed, 0 failed** (`build-windows-guest`, `build-arm64-host`, all `c73`..`c87` `*_gpu` targets under `MTL_DEBUG_LAYER=1` inside `gpu-lock`, `test-metal-lib` including `c92_host_trailer_audit_detects_fp16_overwrite_of_live_node`, `c88-whole-heap-residency-list`, `c89-global-uav-barrier`, `test-shader`, `test-gpu-lib` including `c92_wait32_holds_native_segment_until_bottom_of_pipe_write_completes`, `c92_mid_list_wait_cuts_native_list_and_preserves_writes`, `c92_write_only_native_list_applies_bottom_of_pipe_write`, `c92_fence_wait_in_native_held_is_diagnosed_and_valved`, and `c92_remember_translation_skips_when_emitted_cached`, `test-hle-lib`, `test-host-bin`, ARM64 + Windows `--all-targets`, and `git diff --check`).

**Live measurements (Apple M4 Max, `--profile diag`, 1280×720, `f1200` consent crossed).**
- **`c92-final` (`540 s` window):** Proved the title relies heavily on both restored queue mechanisms (`held_segments=7418`, `held_waited=1901`, `write_only_segments=1738`, `held_forced=0`); `+0x4e9b54a` did not occur, `gpu_time` `buffers=1971 max_ms=11 slow=0`, `encode=258 ms`, `host p50/p95/p99=0.003/0.95/1.842 ms`, `host_refused_submissions=0`, `shot-0063.png` crisp (`401,957` B). Stopped presenting at `1,882` frames and exited via `victory-image-b99f876b74d4a77f.dll+0x23cf683` (`write 0x0`).
- **`c92-trailer-audit` (`VICTORY_METAL_HOST_TRAILER_AUDIT=1`, `240 s`):** `BOOT_RC=0` (`1,773` presents, `host_frames=8814`, `held_forced=0`). Flagged `81` `host_trailer_corrupt` events across CPU-writable shared guest-RAM buffers (`buffer_id=1/4/13` via `bytesNoCopy`) before stalling at `frame=1774`.
- **`c92-valve` (`240 s` diagnostic):** `1,864` presents; `no-present sentinel` revealed `native_held=locked` during a `>30 s` synchronous `first_bind` compilation/re-translation stall on Thread 3 (`pipeline_timing count=17009`) before triggering `+0x23cf683`.
- **`c92-final2` (`540 s` window, final fixes):** `1,921` presents (`host_frames=9656`, `gpu_time buffers=2017 max_ms=12 slow=0`, `encode=271 ms`, `host p50/p95/p99=0.004/0.975/1.77 ms`, `host_refused_submissions=0`, `held_segments=7265`, `held_waited=1856`, `write_only_segments=1763`, `held_forced=0`, `survivors=0`). Eliminated post-consent `no-present sentinel` stalls and compressed frame-1922 `first_bind burst` (`297` pipelines, `vsh3_hits=9943`) from `>30 s` to **`1.001 s`**, then immediately hit `victory-image-b99f876b74d4a77f.dll+0x23cf683 (write 0x0)`.

**Open gates (Cycle 93 targets).**
0. **`victory-image-b99f876b74d4a77f.dll+0x23cf683` (`write 0x0` at frame ~1922):** now reached cleanly in `~1 s` on transition without any `Wait32/64` drop or 30 s sentinel stall; isolate what missing/uninitialized guest state or GPU result at `+0x23cf683` / caller `+0x2215c35` triggers the immediate null write on world entry.
1. **Strict lit-world gate:** 540 s post-consent survival with `errors == 0`, `slow == 0`, `streak_bands == 0`, and 20+ lit 3D world passes.

Evidence: `.swarm/logs/c92-{final,trailer-audit,valve,final2}/`, `.swarm/logs/c92-validation2.out`.

### Cycle 93 — Linear volume uploads; transition gate still open

**Attribution.** In `c92-final2`, the frame-1922 bind records span 2.602 s.
The 1.001 s line is a per-thread cumulative logging threshold, not the
wall-clock duration of the entire transition. The Cycle 92 trace shows a
refused linear volume upload, unresolved bindings, and finally a cached
two-slot per-lane-read rejection for compute shader `cabb87599722e59a`, which
gets the counted no-op PSO. An unmodified Cycle 93 diagnostic again ended its
structured guest trace with the same rejection, after crossing consent at
f1800, but its launcher timed out without host telemetry. That ordering does
not establish what called the termination store at `+0x23cf683`. The shader
lowering still lacks proof that its per-lane reads and writes preserve their
ordering across slots; the refusal remains in place.

**Fix.** `0c3a9803` removes the observed one-slice restriction in the guest
CPU upload path for linear volumes. `WriteToSubresource` and mapped writes
now queue a pitched copy per Z plane at the actual console-layout offset;
the pending registry distinguishes Z from array slice and admits a box's
new planes together. The wire format is unchanged.

**Validation.** Both `diag` builds passed. The texture-upload unit suite
passed 9/9; the locked Metal copy round-trip target passed 7/7, including
exact readback of distinct boxed planes at Z=1 and Z=2. `git diff --check`
passed. The 22-step matrix in `.swarm/logs/c93-validation.sh` printed six
passes before the converter-backed `c37_pipeline6_gpu` test hung and was
stopped. The full GPU library test attempt also timed out. The incomplete
matrix is not a zero-failure acceptance result. Separate follow-up runs
passed the HLE library suite (89/89) and both ARM64 and Windows
`--all-targets` checks.

**Live gate.** `c93-final` was configured for 540 s with GPU fault tracing.
The Metal host started, but Wine remained in uninterruptible wait with an
empty guest log. The run was stopped before consent; there is no final
telemetry or world capture. The GPU lock was released, but a Wine server
from the diagnostic and the final-run Wine process remained in macOS state
`U` after `SIGKILL`. The survival, cleanliness and lit-world gates remain
open; `main` and the release tag were not advanced.

**December 4 post-reboot validation.** At `a658e287` (including `0c3a9803`),
both full matrices finished at 21 passed / 1 failed. The only failure was
the pre-existing frame-pacing test's wall-clock assumption: a zero-timeout
poll can legally succeed if the next tick has already passed. The focused
frame tests reproduced the failure. `7856a5fa` replaced the timing assumptions
with test-only virtual time; production timing policy is unchanged. The
focused frame tests passed 3/3, and the full matrix passed **22/22, 0 failed**,
including both builds, `git diff --check`, the GPU library (755 passed, one
ignored), the focused volume upload test (1/1), and the locked Metal copy
round-trip target (7/7).

**December 4 `c93-final`.** The binary hashes matched before and after the
run. The macOS screen was locked, the consent driver recorded no crossing,
and the capture loop produced zero PNGs. The launcher reported
`presenting-timeout`, 15,734 presents, guest exit 143 (timeout), host exit 1,
and zero host submission refusals. The runner correctly marked the boot
invalid (`consent-never-crossed`). GPU time covered 15,734 command buffers
with a 4 ms maximum and `slow=0`; host telemetry p50/p95/p99 was
0.001/0.421/0.453 ms, and window pacing was 33.349/34.821/35.329 ms.
Pipeline timing recorded 11,317 requests (533 ms maximum). The sparse probe
CRC was unchanged from frame 180 through the final sample at frame 15,600.
GPU fault tracing was not armed, so `errors` was not measured; without PNGs,
`streak_bands` was not measured either.

The structured guest scan found 53 execute profiles, one startup no-present
sentinel at frame 70, and 23 sampled XMem committed-refusal warnings while the
guest continued to present. The `+0x23cf683` exception marker was not seen, but
the transition was not exercised. Its trigger remains unproven; there is no
transition fix or `c93-final2` result. The GPU lock was released and no guest,
host, or Wine server remained. Keep the screen unlocked for the next run and
arm `VICTORY_METAL_GPU_FAULT_TRACE=1`; the post-consent survival, streak, and
lit-world gates still block release.

Evidence: `.swarm/logs/c93-post-reboot-validation{,-retry,-final}.log` and
`.swarm/logs/c93-final/` with its sibling runner, driver, and shot-loop logs.

**December 4 `c93-final-unlocked` (`36bdc4ce`, 540 s configured).** The driver
confirmed consent departure (last probe f1200). The run ended early with
1,869 presents, guest exit 5, host exit 0, and a null write at `+0x23cf683`
on frame 1870. The structured guest scan found zero `WriteToSubresource`
refusals and one startup no-present sentinel at f67, none after consent.
Frame 1870 logged 1,726 first-bind stage records across 3.008 s; the 285-pipeline
line is a per-thread cumulative threshold (1.001 s, 12 ms max), not the
duration of the transition. The host logged 9,408 frames, zero refused
submissions, `gpu_fault_summary errors=0`, and `gpu_time` of 1,961 buffers,
2,085 ms total, 11 ms max, and `slow=0`. Encode totaled 350 ms; host frame
p50/p95/p99 was 0.003/1.032/1.828 ms. There were 21,400 pipeline requests
(702 ms max). The f1800 probe was a uniform clear. `shot-0062.png`
(401,957 B) had `streak_bands=0` but was the consent page, not world
rendering. The driver's departure capture (36,772 B) also had no streak
bands and showed a clear surface, not a 3D scene.

**Transition investigation.** Both final traces show a cached refusal of
compute shader `cabb87599722e59a` and substitution of the counted no-op PSO
before the exit. A single-container run of the existing two-slot census
reproduced the refusal with three `read-form-unproven` sites. Offline
inspection found three indexed formatted-buffer loads, two image stores,
and `ds_swizzle_b32`, which is independently refused by the two-slot gate.
The buffer format and the image bindings do not by themselves prove that
memory cannot alias or that slot ordering is unobservable. The existing
placeholder-dispatch unit test passed: a placeholder dispatch is counted
but not encoded. This does not show that the transition consumed a missing
result. The Cycle 93 window also contains 209 null-CBV warnings and sampled
XMem and root-view refusals; the exact unregistered texture-table warning
seen in Cycle 92 did not recur before this exit. The last logged mesh
output-budget warning was before f1812. None of these warnings was tied to
the terminating predicate.

Static control-flow inspection found a candidate watchdog edge at
`+0x2215bdc`: a branch on a scaled counter age at or above `300.0` leads to
the block calling the callback immediately before the fallback null store
at `+0x2215c35`. This agrees with the reported caller, but does not identify
which entry aged out or prove that this branch was taken in the live run.
Two diagnostic boots armed the branch but did not cross consent: one hit
the outer guard after rebuilding, and the second timed out at 4,439
presents with no recorded edge. The current diagnostic recognizes the
branch but reports `compare="none"` for the preceding AVX compare.

No transition fix or `c93-final2` acceptance result was established. The
22/22 post-reboot validation still applies to the tested baseline; the
survival and lit-world gates remain open. No fast-forward, tag, or push
was performed. No guest, Metal host, or Wine server remained, and the GPU
lock was free.

Evidence: `.swarm/logs/c93-final-unlocked/`,
`.swarm/logs/c93-watchdog-predicate/`, and `.swarm/logs/c93-watchdog-edge/`.

### Cycle 94 — Break the native queue deadlock at the post-consent transition

The Cycle 93 baseline reproduced the `+0x23cf683` termination on two
post-consent boots at 1,876 and 1,930 presents. Three one-second stack samples
after the transition in `c94-stacks` found the fence watcher blocked in an
address wait and the guest main thread waiting on an object. All 16
DirectStorage workers were idle in those samples.

The watchdog imports the host's `QueryPerformanceCounter` and derives seconds
from `1.0 / QueryPerformanceFrequency`. Both checkouts use host passthrough
for those imports. The `+0x2215bdc` path compares the age of an active
per-thread scope against 300 seconds. A separate path reaches the same
callback when a frame heartbeat stays unchanged for 30 one-second checks.
The diagnostic armed `+0x2215bdc` and recorded zero taken edges. On
`c94-diagnostic` the host shut down 31.83 s after the last shader refusal.
That timing fits the heartbeat countdown. The exact branch and any expired
scope remain unverified.

`fa7966e0` removes a lock cycle introduced with held native segments.
`submit_native_segment` held the descriptor heap submission mutex while
its post-submit poll published completed writes and pumped held queues.
A write could make another queue ready, causing the same thread to
reenter submission and wait for its own mutex. Completion polling still
applies writes and publishes fences in retirement order. The outer queue
pump submits newly ready segments after the protected submission returns.
Descriptor capture and send-failure recovery remain serialized.

Both diagnostics builds succeeded. The full validation passed 22 of 22 steps
and `git diff --check` passed. The new `c94_post_submit_retires_writes_without_pumping_another_queue`
regression verified that a completed write satisfies a cross-queue Wait32
and that the dependent submission reaches the host only through the outer
pump. Both cases in the serialized Metal fence-order regression passed.

| Fixed run | Presents | GPU buffers / max ms / slow | Encode ms | Host p50 / p95 / p99 ms | Outcome |
|---|---:|---|---:|---|---|
| `c94-final` (540 s configured) | 1,875 | 1,981 / 22 / 0 | 344 | 0.003 / 1.040 / 1.858 | Guest exit 5, invalid pointer read at `+0x40206` |
| `c94-fixed-recheck` (180 s configured) | 1,856 | 2,543 / 42 / 0 | 467 | 0.003 / 1.762 / 4.230 | Guest exit 5, multiple read faults after held waits timed out |

Both fixed boots crossed consent, reported `BOOT_VALID=yes` and
`BINARY_IDENTICAL=yes`, and recorded zero GPU fault errors and zero host
submission refusals. Neither emitted the old `+0x23cf683` marker.
`c94-final` logged eight execute profiles, one startup no-present sentinel,
zero `WriteToSubresource` refusal warnings, and 18 null-CBV warning lines
before the fault. The frame 1800 probe and both post-consent captures were a
clear surface. Every capture from the run had zero streak bands. Both
post-consent PNGs were 36,772 B and were inspected. The screenshot loop was
stopped after the guest exited. Captures it took during the recheck were
archived outside the final run's shot set.

The recheck still refused compute shader `cabb87599722e59a` and used the
counted placeholder. The active fence watcher reported that the completion
page had caught up to the last submitted sequence, with no pending signals,
while several Wait64 words were still below their reference values. The last
execute profile counted 294 held segments released by the existing safety
valve. The source of those missing values and their relationship to the
placeholder or the subsequent invalid reads remain open.

Both guests ended early. The 540 s survival and lit-world gates remain open.
Cycle 94 has no fast-forward, tag, or push. No guest, native host, or Wine
server remained and the GPU lock was free.

Evidence in `.swarm/logs/` includes `c94-diagnostic/`, `c94-stacks/`,
`c94-validation.sh`, `c94-validation.log`, `c94-hardware-fence-regression.log`,
`c94-final/`, `c94-final-streak-census.log`, and `c94-fixed-recheck/`.

### Cycle 95 — Find the missing Wait64 writers at the post-consent transition

In `c94-fixed-recheck`, the 18:41:11.798761Z sentinel at frame 1854 showed
Metal completed sequence 9484, the last sequence submitted. There were no
pending signals or armed writes. The queue still held these 64-bit waits:

| Address | Observed | Reference | Status |
|---|---:|---:|---|
| `0x14797fe60` | 0 | 1856 | Unsatisfied |
| `0x14797fe68` | 0 | 1856 | Unsatisfied |
| `0x14797fef0` | 0 | 1856 | Unsatisfied |
| `0x14797fef8` | 0 | 1856 | Unsatisfied |
| `0x14797fee8` | 1856 | 1856 | Satisfied companion wait |
| `0x14797ff68`, `0x14797ff78` | 1856 | 1857 | Unsatisfied |

The first safety-valve release appeared at 18:41:13.044931Z. The last
execute profile counted 294 held segments released by the valve. At
18:41:29.501669Z, `0x14797fe60` and `0x14797fe68` were still zero against
1858, while `0x14797fef0` and `0x14797fef8` had advanced to 1857. The
structured `c94-final` log showed only the startup no-present sentinel.

In `c95-trace-lifecycle`, list 535 generation 3 recorded explicit
`Write64BitValueBottomOfPipeX` writes of 1862 to `0x14797fe60` and
`0x14797fe68`. `Close` returned the compute root-view resolution failure
at 18:57:21.234923Z. The list reset about two seconds later without an
`ExecuteCommandLists` take or queue admission for either write. List 536
generation 2 repeated the failure at 1863. List 534 generation 3 reached
the queue with the `0x14797fef0` writer behind the missing `0x14797fe68`
and the satisfied `0x14797fee8` wait. The `0x14797fee8` writer retired, and
the `0x14797fef8` writer reached the graphics queue behind earlier work.

`c95-trace-roots` reproduced the writer loss with relocated cells. The
first root setter error on three affected list generations was a read-only
view at `0x12dd70000`. The range was committed guest memory without Metal
share backing. The same lists also recorded failures on null views. The
two primary wait values come from the explicit list writes. The trace did
not attribute either value to copies, query resolves, DirectStorage, or
the compute shader `cabb87599722e59a` that still used a placeholder in the
trace boots.

In `deb1bb82`, a failed void compute root-view setter marks its slot unavailable and
invalidates any previous view at that slot. Before encoding a dispatch, the
producer checks the emitted shader layout. A dispatch fails with the original
error if it needs the unavailable slot or lacks layout metadata. A later
valid bind clears the error. This allows lists to close and submit their
deferred writes when their dispatches never use the failed slot. Submitted
writes still become visible in retirement order.

The `c95_unavailable_compute_view_fails_only_a_dispatch_that_may_read_it`
unit test covers stale bindings, known and unknown layouts, and a valid
replacement. The serialized
`c95_unused_compute_view_preserves_wait64_writer_on_gpu` test executes a
real Metal dispatch and verifies that the dependent Wait64 becomes satisfied
after the tracked submission retires. Both tests passed. The full validation
passed 22 of 22 steps, including both diagnostics builds and
`git diff --check`.

The unlocked `c95-final` boot crossed consent (`BOOT_VALID=yes`) and exited
with code 5 after 1,859 presents, before the configured 540-second window
elapsed. At frame 1858,
the 19:11:11.831837Z sentinel showed that sequences 9485 of 9485 had retired
with no pending signals or armed writes. The four zero-valued addresses in
the Cycle 94 table were zero again against reference 1860. The structured
guest log recorded 136 safety-valve warning lines before the exit. Shader
`cabb87599722e59a` still refused translation with a two-slot wave64 read.

The host reported zero GPU faults, zero slow command buffers, zero submission
refusals, 2,278 command buffers with a 28 ms maximum, and 417 ms of encoding.
Host p99 was 3.433 ms versus 1.858 ms in `c94-final`. Frame 1800 stayed
uniform and all seven screenshots had zero streak bands. The three
post-consent PNGs were 36,772 to 36,808 bytes and were inspected. The runner
rebuilt the guest and host before launch, so its before/after artifact hash
comparison returned `BINARY_IDENTICAL=no`.

A follow-up `c95-consumer` boot queried the emitted layout at each refusal.
List 535 generation 3 attempted dispatches that required slot 3 with a null
UAV and other dispatches that required slots 0 and 3 with nonzero addresses
in unshared committed memory. The allocation ledger recorded 201,228 events
and no covering range for three checked nonzero inputs (`0x12d1a0000`,
`0x13b500000`, `0x143730000`). This trace exited with code 5 before logging a
matching writer `Close`. It establishes that the affected list generation
can have real dispatch dependencies, while the lifecycle trace establishes
where the recorded writes were lost. The allocation owner and the correct
backing for these required inputs remain open.

Cycle 95 leaves the validated unused-binding fix on the integration branch.
The live Wait64 and world-rendering gates failed, so `main`, the release tag,
and the remote branches were left at their previous revisions.

Evidence in `.swarm/logs/` includes `c95-trace-lifecycle/`,
`c95-trace-roots/`, `c95-final/`, `c95-final.runner.log`,
`c95-final-streak-census.log`, `c95-consumer/`, `c95-consumer-trace.patch`,
`c95-validation.sh`, `c95-validation.log`, and `c95-focused-gpu.log`.
