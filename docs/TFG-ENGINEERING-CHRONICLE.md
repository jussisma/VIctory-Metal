# Native ARM64 Metal Graphics Backend — Engineering Chronicle (Cycles 60–69)

> **Purpose:** Reproducible, clean-room engineering chronicle of the iterative architecture, experiments, negative results, reverts, and verified Apple Silicon (M4 Max) hardware measurements for `VIctory-Metal` from `cycle-59` (`514e860e`) through `cycle-69` (`60179d17`).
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

## 2. Quantitative Progression Summary (Cycles 60–69)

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
