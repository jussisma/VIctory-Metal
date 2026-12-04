# Development log — native ARM64 Metal renderer

Chronological engineering record for the native ARM64 Metal path in
`VIctory-Metal`, Cycles 01–03. It records what was built, what ran on hardware,
and what did not work. It contains no game assets, shader bytes, cache contents,
logs, prompts or credentials, and it names no title beyond what the repository
already records.

## Scope

Proven (synthetic, hardware): a Win64 guest can reach an ARM64 Metal device
through a versioned command protocol, encode compute/graphics/mesh work on one
ordered `MTLCommandBuffer`, draw exact pixels, present an IOSurface frame, and
do all of it with zero D3DMetal modules loaded in the measured process.
Rendering is proven against synthetic lists, synthetic shaders and synthetic
sizes derived from the title's diagnostic census.

Not proven: any frame of the title itself. The title still runs on D3DMetal.
No geometry, material, lighting or streaming data from the title has been
rendered on this path, and no frame time on this path has been measured.

Status at `210df67c`: the synthetic vertical slice is complete and
GPU-verified; the production guest transport and resource binding that a title
needs are still missing. The title is not on this path.

Hardware for every hardware claim below: Apple M4 Max, macOS 27.0 (26A428),
Metal 4. All GPU suites were run serialized with `--test-threads=1` on an
exclusive device (../.swarm/reports/architect-sync-03.md,
docs/ARM64-RENDERER.md).

All file paths in this document are relative to the `VIctory-Metal` repository
root; `../.swarm/` is the sibling orchestration state directory, outside the
tracked tree.

## Chronology

| Cycle | Date (2026) | Base → head | Headline | Gate |
| --- | --- | --- | --- | --- |
| 01 | 2026-11-26 | `1da600cf` → `25fe0caf` | Native device, wire v2, ring, present, first Wine→ARM64 synthetic frame | PASS (synthetic only) |
| 02 | 2026-11-26 | `25fe0caf` → `5d4875c0` | Wire v3 stateful stream, mixed encoder, root-signature ABI, mesh census | PARTIAL (mesh draw refused) |
| 03 | 2026-11-26 → 2026-11-27 | `5d4875c0` → `210df67c` | Mesh pipeline, packed mesh pair on hardware, production `submit_v3` slice, wave64 bucket lowering | PARTIAL (production sink disconnected) |
| 04 | 2026-11-27 | `210df67c` → `79a5e039` | Async fence page, resource/PSO registries, `ExecuteIndirect`+blit, shader pool/archive, live client, AAA synthetic gate | PASS (synthetic AAA-shaped) |
| 05 | 2026-11-27 | `79a5e039` → `11b2fa66` | Live D3D12 device/lists/fences/present, guest-owned PSOs, per-stage libraries, native window | PASS (live gate, 120 frames) |
| 06 | 2026-11-27 | `11b2fa66` → cycle-06 head | Multi-entry tables, AS+MS+PS, in-pass indirect mesh, fail-closed wave64, bounded xmem GC, core render states, one-command launcher | PASS (pre-boot gate, see 6.3) |

Base and head values: `1da600cf` and `210df67c` from
`integration.base` / `integration.head` in ../.swarm/state.json. `25fe0caf` is
the Cycle 01 head and Cycle 02 base in
../.swarm/reports/architect-sync-01.md and -02.md; `5d4875c0` is the Cycle 02
head and Cycle 03 base in ../.swarm/reports/architect-sync-02.md and -03.md.
Dates are the commit dates of those heads.

## Cycle 01 — device path and the first synthetic frame

### Objective

Stand up the Wine-independent `victory-metal` crate and prove on hardware that a
Win64 guest can drive an ARM64 Metal device through a versioned protocol and
present a frame, with no D3DMetal in the guest.

### Decisions

- **ADR-001** — role-based, model-agnostic orchestration: role is assigned by
  the launcher, never inferred from the model, so planning, execution and review
  stay auditable and substitutable (../.swarm/decisions.json).
- **ADR-002** — close the preserved 3D-dispatch, xmem byte-range and
  compute-threadgroup branches before the synthetic entry: those three were the
  direct blockers for a synthetic draw list reaching ordered native submission,
  and the WIP branches already held bounded implementations
  (../.swarm/decisions.json).
- **ADR-003** (file ownership) — pre-declared owner modules keep ten concurrent
  writers off `lib.rs` and `macos/mod.rs` (../.swarm/decisions.json).
- **ADR-004** — exactly-once keyed by `(list_id, list_generation)`, not by
  session sequence: a retry after an uncertain execution must neither duplicate
  GPU work nor be refused outright (../.swarm/decisions.json).

### What changed

`crates/victory-metal/src/{cmdlist,wire}.rs`,
`crates/victory-metal/src/macos/{render,present,views,cache}.rs`,
`crates/victory-metal/src/frame_e2e.rs`; `crates/victory-gpu/src/backend.rs`
and `crates/victory-gpu/src/native_metal/producer.rs`; mesh packing and wave
lowering in
`crates/victory-shader/src/emit/{mesh_pack.rs,lower.rs,lower/barriers.rs,lower/halves.rs}`;
the xmem share provider in `crates/victory-hle/src/modules/xmem/share.rs`; and
`tools/macos/metal-poc/synthetic-frame.sh`. Module names per
../.swarm/reports/architect-sync-01.md and ../.swarm/decisions.json.

### Evidence

| Check | Result | Source |
| --- | --- | --- |
| Win64 diagnostic build + all-targets checks | exit 0 (4/4) | ../.swarm/reports/architect-sync-01.md |
| `victory-metal` aarch64, serialized | 126 passed / 0 failed / 3 ignored | ../.swarm/reports/architect-sync-01.md |
| `victory-shader` aarch64 | 215 passed (+3 integration) / 0 failed | ../.swarm/reports/architect-sync-01.md |
| `victory-hle` aarch64 | 81 passed / 0 failed | ../.swarm/reports/architect-sync-01.md |
| `victory-gpu` | 105 passed / 0 failed / 1 ignored | ../.swarm/state.json (`integration.final_gate`) |
| `git diff --check` | clean | ../.swarm/reports/architect-sync-01.md |

GPU proofs on the M4 Max: 22 new live-device tests — render 5, present 5, frame
2, views 6, device 4 — asserting pixels, formats, depth planes and in-flight
refusal (../.swarm/reports/architect-sync-01.md). Present latency on a 64×64
clear was samples `[5.96 ms, 0.216 ms, 0.185 ms]`, median `0.216 ms`, first
sample inflated by queue warmup (../.swarm/reports/NATIVE-PRESENT-1.md).

End-to-end: `tools/macos/metal-poc/synthetic-frame.sh` exited 0. The Wine guest
submitted an indexed draw plus a compute dispatch; the host drew
`centre=0,255,0,255 pixels=4096`, returned the computed value `25` through the
guest alias, and refused a replayed list identity as `AlreadyExecuted` with the
alias byte-identical. The guest loaded no D3DMetal module
(../.swarm/state.json `integration.e2e_frame_gate`;
../.swarm/reports/architect-sync-01.md).

### What stayed unproven

- It is one synthetic frame, not an FPS measurement, and not title geometry or
  streaming (../.swarm/state.json `integration.e2e_frame_gate.caveat`).
- The draw shape is host-fixed: binding 0 is the index buffer, `Uint32`,
  triangles, one 64×64 target. Wire v2 cannot carry attachments, topology,
  index type or input layout (../.swarm/reports/architect-sync-01.md).
- Mixed compute+graphics lists are refused outright
  (../.swarm/reports/architect-sync-01.md).
- No production guest producer: `victory-gpu` still records to host D3D12 and
  nothing publishes a title list into the ring
  (../.swarm/reports/architect-sync-01.md).
- Shader gates are CPU-only at this point: 19 of 21 observed mesh pairs refused,
  111 compute rejects unclassified (../.swarm/reports/architect-sync-01.md).

## Cycle 02 — Wire v3, mixed encoding, mesh census

### Objective

Replace the fixed v2 preamble with a stateful command stream, permit mixed
compute/graphics/copy work on one ordered command buffer, and classify the two
hardware-stage gaps that blocked mesh and compute coverage.

### Decisions

- **ADR-006** — permit mixed compute, graphics and copy in one list, segmented
  by encoder class on one `MTLCommandBuffer`, with barriers only where the list
  asks: one encoder per command cannot express the passes a title records
  (../.swarm/decisions.json).
- **ADR-007** — upgrade the protocol to Wire v3 (stateful command stream, up to
  8 colour attachments plus depth/stencil, full draw state, present ordering),
  keeping v2 decodable (../.swarm/decisions.json).
- **ADR-008** — run the native producer and the shader unblocking concurrently
  behind a hard `VICTORY_BACKEND=metal` switch: a partial native path must fail
  loudly, never silently fall back to D3DMetal (../.swarm/decisions.json).

The directive's proposed ADR-003/004/005 collided with existing IDs and were
recorded as ADR-006/007/008 instead
(../.swarm/reports/architect-sync-02.md).

### What changed

`crates/victory-metal/src/wire_v3.rs`, `crates/victory-metal/src/ipc_host.rs`,
`crates/victory-metal/src/macos/render.rs` (contiguous encoder segmentation),
`crates/victory-metal/src/macos/device.rs` (`submit_v3`),
`crates/victory-metal/src/macos/bindings.rs` (root-signature ABI),
`crates/victory-metal/src/macos/irconverter.rs` (reflection JSON),
`crates/victory-metal/src/macos/present.rs` (`NativeSwapchain`);
`crates/victory-shader/src/emit/{mesh_pack.rs,lower.rs,lower/barriers.rs,lower/halves.rs,wave_audit.rs}`;
`crates/victory-gpu/src/native_metal/producer.rs`.

### Evidence

| Check | Result | Source |
| --- | --- | --- |
| Win64 diagnostic build + all-targets checks | exit 0 | ../.swarm/reports/architect-sync-02.md |
| `victory-metal` aarch64, serialized | 177 passed / 0 failed / 5 ignored | ../.swarm/reports/architect-sync-02.md |
| `victory-shader` aarch64 | 227 passed / 0 failed / 2 ignored (+3 integration) | ../.swarm/reports/architect-sync-02.md |
| `victory-gpu` | 121 passed / 0 failed / 1 ignored | ../.swarm/reports/architect-sync-02.md |
| `git diff --check` | clean | ../.swarm/reports/architect-sync-02.md |

GPU proofs on the M4 Max:

- Mixed encoder, `macos::device::tests::v3_mixed_segments_one_command_buffer_mrt_depth_scissor_and_checksum`:
  `pixels=4096`, `EncoderStats { command_buffers: 1, compute_encoders: 2,
  render_encoders: 2, blit_encoders: 1, barriers: 1 }`, `checksum=0xf9f70000`;
  two-colour MRT plus depth, scissor on pass two, depth-rejected draw absent,
  replay `AlreadyExecuted` with zero encoders
  (../.swarm/reports/MIXED-ENCODER-3D-2.md).
- Root-signature ABI: `root_signature_abi_compute_hardware` asserted 64 dwords
  exactly `7.75` (root constants, root CBV/SRV/UAV, texture and sampler
  tables); `root_signature_abi_graphics_hardware` asserted 4 pixels exactly
  `[255, 0, 128, 255]` (../.swarm/reports/ROOT-BINDINGS-ABI-2.md).
- Present: `macos::present::tests::two_surfaces_present_distinct_frames_with_interval_and_refusal_discipline`,
  two frames exact BGRA, in-flight and refused-sink discipline
  (../.swarm/reports/SWAPCHAIN-NATIVE-PRESENT-1.md).
- Wave: six lane-tagged fixtures matched console semantics through the converted
  root-signature ABI, commit `c6843aec`
  (../.swarm/reports/architect-sync-02.md,
  ../.swarm/state.json `wave_5.tasks.WAVE-GPU-PROOF`).
- Wire v3: 25 opcodes, 13 `wire_v3` tests, the 45 v2 tests unchanged; producer
  ring 16 tests (../.swarm/reports/architect-sync-02.md).

Census work: all 19 mesh-pixel refusals classified as the same Metal-aligned
`>32 KiB` budget — 7×33,280 B, 9×33,792 B, 3×35,328 B — with zero linkage
failures; general packing implemented and one fixture proven to fit
33,280 → 32,768 B (../.swarm/reports/architect-sync-02.md,
../.swarm/reports/MESH-19-UNBLOCK-2.md). The 111 compute rejects were
classified into the buckets recorded in the shader scorecard below
(../.swarm/reports/WAVE64-111-AUDIT-FIX-2.md).

### What stayed unproven

- No mesh draw: `DirectMetalTransport` refused `SetMeshPipeline`/`DispatchMesh`
  and `load_metallib(mesh)` failed with `XPC_ERROR_CONNECTION_INTERRUPTED`
  (../.swarm/reports/architect-sync-02.md). The packing proof was CPU layout
  plus IRConverter translation only, no texels
  (../.swarm/reports/MESH-19-UNBLOCK-2.md).
- The wave audit's own GPU test wrote nothing because the emitted root table was
  not bound by `dispatch_compute_1d`; it was reported blocked, not passed
  (../.swarm/reports/WAVE64-111-AUDIT-FIX-2.md). The lane-tagged proof came
  from the separate `WAVE-GPU-PROOF` task through the root-signature ABI.
- No production guest path: `WIRE-V3-HOST-BRIDGE` was unwritten, and `list.rs`
  could not resolve descriptor-table or root-view heap addresses
  (../.swarm/reports/architect-sync-02.md).
- No title frame under `VICTORY_BACKEND=metal`; 105 of 111 compute rejects
  remained refused by design (../.swarm/reports/architect-sync-02.md).

## Cycle 03 — mesh pipeline, packed pair on hardware, production slice

### Objective

Finish the mesh stage, connect a real production-shaped transport slice to
`submit_v3`, and lower the highest-frequency wave64 buckets with hardware proof.

### Decisions

- **ADR-009** — implement the native mesh pipeline
  (`MTLMeshRenderPipelineDescriptor`, `SetMeshPipeline`, `DispatchMesh`) and
  unblock all 19 refused mesh+pixel size classes by pruning provably unread
  output rows while preserving export lookup, OSG1, PSV0 and pixel linkage
  (../.swarm/decisions.json).
- **ADR-010** — close the remaining guest→host gaps: v3 decode plus ledger in
  `ipc_host`, `xmem::share` descriptor resolution, and a `VICTORY_BACKEND=metal`
  queue/present path with no silent D3D12 fallback. Recorded in the directive
  but absent from `decisions.json` (see Known gaps);
  source: ../.swarm/prompts/architect-directive-03.md and
  ../.swarm/state.json `wave_6.adrs`.
- **ADR-011** — lower the three highest-frequency wave64 buckets (54 lane-mask,
  30 unbarriered one-wave LDS, 12 cross-half reduction, plus 8 first-lane) with
  sound wave-uniformity proofs and 64-lane lane-tagged hardware fixtures; CPU
  tests are not acceptance (../.swarm/decisions.json).

### What changed

`crates/victory-metal/src/ipc_host.rs` (v3 envelope, kind 5),
`crates/victory-metal/src/macos/{mesh.rs,objc.rs,render.rs}`,
`crates/victory-metal/src/macos/device.rs`;
`crates/victory-shader/src/emit/{mesh_pack.rs,lower.rs,lower/barriers.rs,lower/halves.rs,wave_audit.rs}`;
`crates/victory-gpu/src/native_metal/{queue.rs,present.rs}`;
`crates/victory-hle/src/modules/xmem/share.rs` (guest range resolver);
`crates/victory-metal/tests/{mesh_pipeline_gpu,mesh_pair_gpu,producer_e2e}.rs`.

### Evidence

| Check | Result | Source |
| --- | --- | --- |
| Win64 diagnostic build + all-targets checks | exit 0 | ../.swarm/reports/architect-sync-03.md |
| `victory-metal` aarch64, serialized | 188 passed / 0 failed / 5 ignored | ../.swarm/reports/architect-sync-03.md |
| `victory-shader` aarch64 | 245 passed / 0 failed / 2 ignored | ../.swarm/reports/architect-sync-03.md |
| `victory-gpu` | 136 passed / 0 failed / 1 ignored | ../.swarm/reports/architect-sync-03.md |
| `git diff --check` | clean | ../.swarm/reports/architect-sync-03.md |

GPU suites on the M4 Max (../.swarm/reports/architect-sync-03.md):

- `wave_lower_gpu` 4 passed: `lowered_wave_patterns_run_like_the_console_on_metal`,
  `lds_barriers_run_like_the_console_on_metal`,
  `reductions_across_halves_run_like_the_console_on_metal`,
  `first_lane_and_lane_reads_across_halves_run_like_the_console_on_metal`
  (../.swarm/reports/WAVE64-LDS-REDUCE-1.md; names from
  crates/victory-metal/tests/wave_lower_gpu.rs).
- `mesh_pack_gpu` 1 passed: paired fixture in the 33,280 B class, aligned
  33,280 → 32,768 B (1,280 B packed), both stages IRConverter-translated, no
  draw (../.swarm/reports/MESH-19-PACK-ALL-1.md).
- `mesh_pipeline_gpu` 3 passed: `irconverter_mesh_pair_draws_exact_pixels`
  (256 px exact), over-budget descriptor refused cleanly, and the XPC failure
  isolated to a mesh stage fed to `newComputePipelineState`
  (crates/victory-metal/tests/mesh_pipeline_gpu.rs;
  ../.swarm/reports/architect-sync-03.md).
- `mesh_pair_gpu` 2 passed: `packed_pair_draws_exact_pixels` —
  33,280 B declared, 1,280 B packed, 256 px on 16×16 RGBA8Unorm, columns
  `[0,0,0,0,0,0,0,0,16,48,80,112,143,175,207,239]`, checksum
  `0x98e4ed7c5ed77c00`; `unpacked_pair_above_32k_is_refused` never draws
  (../.swarm/reports/MESH-HW-PAIR-2.md).
- `producer_e2e` 1 passed: 2×32×32 MRT pixels exactly (`centre0
  [0,255,0,255]`, `centre1 [255,0,255,255]`), depth-rejected draw absent,
  64-dword compute alias, two replay refusals, unsupported opcode fails with
  recovery; `pixels=1024` total. The Wine guest probe printed
  `GUEST_V3_PASS ... d3dmetal_modules=0 method=psapi_EnumProcessModules`,
  `session complete submissions=4 allocations=1`
  (../.swarm/reports/PRODUCER-E2E-GATE-2.md).

Supporting CPU counts: Wire v3 host bridge 21 `ipc_host` tests plus 5 bridge
tests; `GPU-QUEUE-PRESENT-WIRE` added 6 tests; `MESH-19-PACK-ALL` proved the
33,280/33,792/35,328 B classes fit under 32,768 B
(../.swarm/reports/architect-sync-03.md).

### What stayed unproven

- The 19/19 mesh pairs remain inferred from size classes; no title shader bytes
  were available, and the hardware pixel proof is one 33,280 B pair
  (../.swarm/reports/architect-sync-03.md).
- `96/111` is shape coverage measured against the census, not a re-measured
  title count; adversarial per-lane and cross-half cases still refuse
  (../.swarm/reports/architect-sync-03.md).
- The production sink is still `DisconnectedSink` and `GuestIpcClient` has no v3
  encoder, so title lists never reach the host
  (../.swarm/state.json `global_blockers`).
- IPC cannot register render-target textures; `submit_v3` has no graphics PSO
  from converted metallibs and no IRConverter argument-buffer binder
  (../.swarm/state.json `global_blockers`).
- No frame capture or fallback counter on a real title run, and no measured
  frame time on this path (../.swarm/reports/architect-sync-03.md).

## Shader scorecard

Both tables come from the historical diagnostic census taken from one
diagnostic run of the title (`victory-mesh-a5991572`), as recorded in
../.swarm/reports/WAVE64-111-AUDIT-FIX-1.md and
../.swarm/reports/MESH-19-UNBLOCK-2.md. They are not from a fresh run, and
the repository contains no shader bytes that would let the counts be
re-attributed to specific pipelines
(../.swarm/reports/WAVE64-111-AUDIT-FIX-1.md,
../.swarm/reports/WAVE64-LDS-REDUCE-1.md).

### Compute rejects — 111 refusals

| Bucket | Count | Lowered in cycle | Hardware proof |
| --- | --- | --- | --- |
| Lane mask read as data (wave64 on a 32-lane host) | 54 | 03, `f71b0b3d` | 64-lane fixtures `live_mask_read`, `literal_mask_read`, `mask_after_a_per_wave_loop`; `wave_lower_gpu` 4/4 |
| LDS one console wave64 shares without barriers | 30 | 03, `d42b7694` | `lds_barriers_run_like_the_console_on_metal` |
| Wave reduction over both 32-lane halves | 12 | 03, `d42b7694` | `reductions_across_halves_run_like_the_console_on_metal` |
| First-lane read of a value that may differ between halves | 8 | 03, `d42b7694` (`guard_alike` widened; the CPU rule was tested in 02, `8a5429d3`) | `first_lane_and_lane_reads_across_halves_run_like_the_console_on_metal` |
| Lane read that may cross 32-lane halves | 3 | 02 rule `8a5429d3`, extended and proven in 03 `d42b7694` | same fixture |
| Lane mask read as data (non-wave variant) | 2 | 03, `f71b0b3d` | same mask fixtures; buckets 1+6 counted as 56 of 111 |
| Screen-probe ray activation skipped without rays | 1 | not a lowering (diagnostic flag, `VICTORY_BVH_NO_HIT=1`) | n/a |
| Descriptor read only as data | 1 | still refused | n/a |

Total 111 (../.swarm/reports/WAVE64-111-AUDIT-FIX-1.md). The `96/111` figure
quoted by Cycle 03 (ADR-011 and ../.swarm/reports/architect-sync-03.md) is
the three-bucket sum 54 + 30 + 12; Cycle 03 additionally quotes the mask bucket
as 56, which includes the two non-wave mask rejects. The GPU proofs are
lane-tagged 64-lane compute fixtures; they prove the lowering shapes, not the
title shaders.

### Mesh + pixel pairs — 19 refused of 21 observed

| Refused size class | Count | Classified | Packed proof | Hardware proof |
| --- | --- | --- | --- | --- |
| 33,280 B aligned | 7 | 02, `186b39dc` | 03, `b30fd36c` (33,280 → 32,768 B) | 03, `189bd9b4` (→ 1,280 B, 256 px exact, checksum `0x98e4ed7c5ed77c00`) |
| 33,792 B aligned | 9 | 02, `186b39dc` | 03, `b30fd36c`, fits per ../.swarm/reports/architect-sync-03.md | inferred only, no title bytes |
| 35,328 B aligned | 3 | 02, `186b39dc` | 03, `b30fd36c`, fits per ../.swarm/reports/architect-sync-03.md | inferred only, no title bytes |

Sources: ../.swarm/reports/architect-sync-02.md,
../.swarm/reports/MESH-19-PACK-ALL-1.md,
../.swarm/reports/MESH-HW-PAIR-2.md. Two further non-pair diagnostics were
recorded (one standalone mesh output at 34,816 B, one "no host pipeline") and
are not counted among the 19 (../.swarm/reports/MESH-19-UNBLOCK-2.md).

## Reproducible commands

Run from the repository root (`VIctory-Metal`). Use the Homebrew rustup first;
the keg is not on `PATH` by default.

```sh
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

# 1. Win64 diagnostic build of the full title binary.
cargo build --locked --profile diag --target x86_64-pc-windows-gnullvm --package victory --features diagnostics
# expected: "Finished ...", exit 0

# 2. Renderer crate, native ARM64, serialized (exclusive GPU for the hardware tests).
cargo test --locked -p victory-metal --target aarch64-apple-darwin -- --test-threads=1
# expected at 210df67c: "test result: ok. 188 passed; 0 failed; 5 ignored"

# 3. Shader compiler, native ARM64.
cargo test --locked -p victory-shader --target aarch64-apple-darwin
# expected at 210df67c: "test result: ok. 245 passed; 0 failed; 2 ignored" (plus 3 integration)

# 4. Guest-layer and GPU-layer counts recorded for the same head.
cargo test --locked -p victory-gpu
# expected at 210df67c: "test result: ok. 136 passed; 0 failed; 1 ignored"

# 5. Whitespace and conflict-marker check.
git diff --check
# expected: no output
```

Hardware suites that are `#[ignore]`d by default and must be run one at a time
on a free device:

```sh
cargo test --locked -p victory-metal --target aarch64-apple-darwin --test mesh_pair_gpu -- --ignored --test-threads=1
# expected: "test result: ok. 2 passed; 0 failed"

cargo test --locked -p victory-metal --target aarch64-apple-darwin --test wave_lower_gpu -- --ignored --test-threads=1
# expected: "test result: ok. 4 passed; 0 failed"

cargo test --locked -p victory-metal --target aarch64-apple-darwin --test producer_e2e -- --ignored --test-threads=1
# expected: "test result: ok. 1 passed; 0 failed"
```

Synthetic probes, each self-contained and asset-free:

| Script | What it proves | Expected output (one line) |
| --- | --- | --- |
| `tools/macos/metal-poc/build-and-run.sh` | zero-copy `newBufferWithBytesNoCopy` + DXIL→`MTLLibrary` under Rosetta | `PASS Test 1 (Zero-Copy Unified Memory): ... verified=1024 dwords` (Test 2 needs a cached or supplied `.dxil`) |
| `tools/macos/metal-poc/arm64-shared-buffer.sh` | Win64 client ↔ ARM64 GPU over a shared section, plus a GPU blit triangle | `PASS verified_words=2293760 app_copy_bytes=0`, `PASS triangle_verified_pixels=4096` |
| `tools/macos/metal-poc/xmem-arm64.sh` | real HLE xmem alias write read by an ARM64 Metal shader at offset 64 KiB | `PASS xmem-arm64 offset=65536 sum=<v> xor=<v> sentinel=<v> guard=<v>` |
| `tools/macos/metal-poc/xmem-ipc.sh` | real guest IPC client → native host, two ordered dispatches, ticket registration | `PASS xmem-ipc wine-guest=1 guest-alias=1 ordered-dispatches=2 ...` |
| `tools/macos/metal-poc/arm64-dxil.sh` | DXIL→metallib in an x86_64 Rosetta process, executed in an ARM64 process | `PASS stage=compute root_sig=embedded-dxil binding=argument-buffer(2)/uav0 gpu_verified=1024` |
| `tools/macos/metal-poc/synthetic-frame.sh` | Wire v3 guest probe plus `submit_v3` MRT/depth graphics and converted compute | `PASS synthetic-frame mode=host-v3 graphics=MRT+depth dxil=rosetta pixels=1024` |

The last script also prints
`PARTIAL synthetic-frame wine-guest-consumes-victory-gpu=0` and
`NOTE one frame; this is not an FPS measurement.` —
both are expected at Cycle 03 (tools/macos/metal-poc/synthetic-frame.sh).
The shared-buffer probe's 2,293,760 words are 140 dispatches of 16,384 words
(docs/ARM64-RENDERER.md). Scripts print their own pass lines; do not run two at
once on one GPU.

## Cycle 04 — transport, registries, indirect work and the AAA synthetic frame

Base `210df67c`, code head `6d14b9db`, scaffold `a43c8dee`. Decisions ADR-012
through ADR-016 (../.swarm/decisions.json). Hardware: Apple M4 Max, macOS 27.0
(26A428); every GPU run serialized with `/tmp/victory-gpu.lock` and
`--test-threads=1`.

Result: a Wine Win64 guest drives an ARM64 Metal host through 120 measured
frames of a synthetic AAA-shaped pipeline (compute culling -> indirect draw ->
MRT/depth graphics -> post-FX compute -> present) with exact pixels, a replay
guard, a shared fence page, zero D3DMetal and no leaked processes. The frame is
synthetic: no title list, no title assets, no title frame time.

### 4.1 Transport and fence (ADR-012)

`FencePage` is one 4 KiB `#[repr(C)]` page (`completed_fence`, `submitted_fence`,
epoch) mapped `MAP_SHARED`, published after a real v3 submission returns `Ok`
and never republished by a replay or a refusal; `GuestTransport` is Wine-free and
`Wake` has `LoopbackTcpWake` and `UnixSocketWake` (`Unsupported` off-Unix).

- Reply-less async submissions (kind 7): one reply frame removed per
  `ExecuteCommandLists`; the transport test observes completion with a cloned
  socket and zero reply frames (`tests/transport_fence.rs`, 6 passed).
- 0-IPC fence read: 0.67 ns per atomic load, measured as a loop average in the
  benchmark guest, not as a cache-miss latency.
- Host submit is still synchronous (`waitUntilCompleted` in
  `macos/device.rs`), so the 0-IPC property is proven; the host-side
  non-blocking submit is not.

### 4.2 Resource, PSO and residency (ADR-013)

`macos/registry.rs` registers 17 formats (BC1-BC7, D32F, D32F_S8, R11G11B10F,
R10G10B10A2, colour and depth), 2D/array/cube/3D dimensions, mips and MSAA, with
RTV/DSV/SRV/UAV views and blake3 content keys; `macos/residency.rs` creates a
native `MTLResidencySet` with a documented `useResources` fallback.

- Graphics proof (`tests/submit_v3_bindings_gpu.rs`, 3 passed): two registry
  RGBA8 targets plus D32F depth, content-hashed MRT PSO, root constants and root
  CBV through the reflected ABI -> target0 `[255,128,0,255]` for all 4096 texels,
  target1 `[0,128,255,255]` for all 4096 texels; residency native = true, 4
  allocations, fallback = none.
- Compute ABI proof: content-hashed compute PSO, root constants + CBV/UAV ->
  exact 64 dwords `7..70`.
- Content-key dedup: `created=1 reused=1` for a duplicate key; one pipeline
  object per key.
- Handle validation: unknown pipeline and unknown texture return `UnknownHandle`
  with `EncoderStats::default()` and the 4096-pixel target unchanged.
- Mesh PSO construction is implemented but not hardware-proven; the mesh draw
  proof remains the Cycle 03 `mesh_pair_gpu` fixture.

### 4.3 Indirect and blit (ADR-015)

Wire v3 opcodes 40-45: indirect draw, indexed draw, mesh dispatch and compute
dispatch (optional count buffer), `CopyTextureRegion` with independent origins
and a texel box, and `ResolveSubresource` as a render-pass store action.

- Direct vs indirect indexed draw: identical exact pixels, checksum
  `0xc25466880556e425`, 256/256 pixels, 256 distinct colours; the argument
  record is written by a compute kernel and never read back.
- `CopyTextureRegion` 32x32 sub-box: 0 differing pixels, checksum
  `0xabbeaf356e39f5a5`.
- 4x MSAA `ResolveSubresource` equals a direct clear: checksum
  `0x80af855529174d25`.
- `tests/indirect_gpu.rs`, 4 passed.

### 4.4 Shader pool and archive (ADR-014)

`compiler_pool.rs` runs a bounded pool (1-8 workers from
`VICTORY_SHADER_WORKERS`, default 4) over a length-prefixed job/result framing
with the content-hashed disk cache in front; `macos/binary_archive.rs` persists
an `MTLBinaryArchive` with atomic writes and corrupt-archive recovery.

- Pool: 7 tests pass (8 concurrent id-matched jobs, cache hit without a second
  worker, crash containment, env clamping, timeout).
- `MTLBinaryArchive`: supported (`respondsToSelector:` probe true). Cold
  9.707 ms (open 0.026, PSO 0.097, store 9.495) -> warm 0.182 ms (open 0.152,
  PSO 0.016), 53.27x, archive 12,992 B; 3 tests pass.
- The control PSO without the archive costs 0.002 ms, so on this trivial kernel
  the ratio is dominated by skipping archive serialization, not by PSO
  compilation. The pool's real converter path is untested because
  `victory-irconverter` has no stdin/stdout mode.

### 4.5 Host daemon, live client and telemetry (ADR-016)

`victory_metal_host` serves the authenticated loopback session with a
machine-readable ready banner (`compute_pipeline`, `graphics_pipeline` ids),
`--once`, `--frame-gate`, `--share-dir` and `--telemetry-json`.
`crates/victory-gpu/src/native_metal/client.rs` authenticates, sends one
`KIND_SUBMISSION_V3` frame per batch and maps the reply status; the native queue
connects lazily from `VICTORY_METAL_ENDPOINT`/`VICTORY_METAL_SECRET` and still
fails explicitly without one. `telemetry.rs` records record/ring/encode/GPU
microseconds, exact nearest-rank p50/p95/p99, FPS, an unsupported-opcode
histogram and a hard `d3dmetal_fallback_count`.

- Client 11 tests, telemetry 11 tests, `native_metal` 59 tests, Windows
  all-targets clean.
- Histogram is exact on fixtures only: the producer's refusal detail is private,
  so the live path records `opcode: None` (`list.rs:234`).
- `gpu_us` is 0 on the live path: the reply carries status, not GPU time.

### 4.6 120-frame benchmark (20 warmup frames)

`tools/macos/metal-poc/aaa-frame-bench.sh`, one measured run on the integrated
head (`6d14b9db`), exit 0:

| Metric | Measured |
| --- | --- |
| Frames measured | 120 / 120 (140 submitted, 20 warmup) |
| Frame time p50 | 0.624 ms |
| Frame time p95 | 0.857 ms |
| Frame time p99 | 1.672 ms |
| Sustained FPS | 1440.68 |
| Host-side telemetry p50 / p95 / p99 | 0.116 / 0.462 / 0.527 ms |
| 0-IPC fence read | 0.67 ns per atomic load (loop average) |
| Shader pool cold vs warm | 9.707 -> 0.182 ms, 53.27x (archive, not a game shader) |
| Present checksum | `0xd5791f96cdb32383` (matches expected) |
| `AlreadyExecuted` replay guard | status 3, alias unchanged |
| D3DMetal calls / modules | 0 / 0 (host fallback count 0) |
| Leaked processes | 0 |

Stage statuses were all 0: `texture0`, `texture1`, `depth`, `surface`,
`graphics`, `present`. Two submissions per frame (281 executions including the
replay probe). This is a synthetic pipeline; the ms values are not a prediction
of title frame time.

The target (p50 <= 33.3 ms, zero D3DMetal) is met on the synthetic pipeline only.

### 4.7 Readiness for Cycle 05

- Geometry/materials/lighting/streaming on a title frame: **not demonstrated**;
  no title list has reached the native path.
- Title frame time p50 / p95: **not measured**.
- Top three blockers: (1) title command-list recording into Wire v3 and the
  production queue still installing the disconnected sink at runtime, so no
  title submission exists (`crates/victory-gpu/src/native_metal/queue.rs`);
  (2) the shader pool cannot drive the real converter (no stdio mode,
  `crates/victory-metal/src/bin/victory-irconverter.rs:29`) and 105 of 111
  historical compute rejects remain refused; (3) mesh PSOs are not yet proven
  through the live ABI, and Wine-only `xmem::share` lease tests have four
  pre-existing failures.
- Go / no-go: **go for a diagnostic title boot under `VICTORY_BACKEND=metal`
  only after the title command-list producer is wired**; expect explicit native
  failures rather than D3DMetal output, and do not treat a frame count as visual
  acceptance.

## Known gaps

State at `6d14b9db`, traced to source:

1. **No title frame on this path.** The title still runs on D3DMetal; only
   synthetic frames exist (../.swarm/state.json `goal`;
   ../.swarm/reports/architect-sync-04.md).
2. **No title command list reaches the native path.** `victory-gpu` now installs
   a lazy live `WireV3Client`, but nothing records a recorded D3D12 title list
   into Wire v3, so no title submission has been made
   (`crates/victory-gpu/src/native_metal/queue.rs`;
   ../.swarm/state.json `global_blockers`).
3. **The new resource/PSO/IPC path is synthetic-only.** Textures and surfaces
   can be registered over IPC (kinds 8/9) and `submit_v3` binds content-hashed
   PSOs and argument buffers, but no title pipeline, texture or shader has gone
   through it (`crates/victory-metal/src/ipc_host.rs`,
   `tests/submit_v3_bindings_gpu.rs`).
4. **Telemetry covers the synthetic gate only.** `d3dmetal_fallback_count`
   exists and is asserted on the benchmark, but there is no title frame capture
   and no title frame time; the >=30 FPS acceptance is unmet and unmeasured
   (../.swarm/reports/architect-sync-04.md).
5. **Shader coverage is shape coverage.** 105 of 111 compute rejects are still
   refused by design and 19/19 mesh pairs remain inferred from size classes; the
   one hardware pixel proof is a single 33,280 B pair
   (../.swarm/reports/architect-sync-03.md).
6. **Wine-backed xmem range lease tests are partly red.**
   `victory-hle` is unchanged from `210df67c` and its aarch64 host suite is
   81/81 green, but on the Windows target four `xmem::share` lease tests fail
   (release order, retained ranges, stale generations, two-submission share);
   the guard test passes under Wine. Pre-existing, not introduced by Cycle 04
   (../.swarm/logs/; ../.swarm/reports/architect-sync-04.md).
7. **Census is historical.** The 111 and 19 counts come from one diagnostic run
   and cannot be re-attributed without the shader bytes
   (../.swarm/reports/WAVE64-111-AUDIT-FIX-1.md).
8. **The D3DMetal reference is still the measured baseline.** It measured
   544–585 ms/frame (1.7–1.8 FPS) in world gameplay on `mac-turbo` `v5`; that is
   a historical lead from another tree, not a measurement of the native path
   (docs/ROADMAP-METAL-NATIVE.md).
9. **Decision ledger has holes.** `decisions.json` contains two distinct
   ADR-003 entries and no ADR-005 or ADR-010; the directive-03 text for ADR-010
   is the only record of that decision (../.swarm/decisions.json versus
   ../.swarm/prompts/architect-directive-03.md).

## Cycle 05 — live D3D12 wiring, async GPU pipelining, persistent IRConverter, native window

Base `79a5e039` (`cycle-04`). Scaffold `246b48cb`. Integration head is the
commit this section lands on; local annotated tag `cycle-05` marks it. Every
number below comes from a command run in this workspace on Apple M4 Max; a
number that could not be reproduced is labelled as such.

### 5.1 Decisions (ADR-017…022)

- **ADR-017 — async host execution.** Each Wire v3 submission is committed
  without `waitUntilCompleted`; an `addCompletedHandler` block publishes the
  contiguous completion watermark into the shared `FencePage` and retires the
  submission's pinned staging slices and leases through `RetireQueue`. Frames in
  flight are capped (`VICTORY_METAL_FRAMES_IN_FLIGHT`, default 3); backpressure
  happens at the frame boundary, never per command list.
- **ADR-018 — persistent `--stdio` converter.** `victory-irconverter --stdio`
  stays alive and answers the pool's framed jobs, so Rosetta startup is paid once
  per worker. A crashed worker is reaped and respawned; the disk cache still
  absorbs repeats.
- **ADR-019 — live `victory-gpu` D3D12 wiring.** Under `VICTORY_BACKEND=metal`,
  device connect, buffer (kind 2), texture (kind 8), surface (kind 9), versioned
  pipeline (kind 4/129), command-list recording, exactly-once
  `ExecuteCommandLists`, `Fence::GetCompletedValue` from the shared page, and
  `Present` all go through `GuestTransport`. An unimplemented call is an explicit
  native failure with an opcode histogram entry; `d3dmetal_fallback_count` stays 0.
- **ADR-020 — opt-in native presenter.** `VICTORY_METAL_WINDOW` (or `--window`)
  opens an `NSWindow` + `CAMetalLayer` and presents the registered surface
  drawable with no CPU readback. Headless `IOSurface` remains the default.
- **ADR-021 — reply semantics.** A kind-5 reply means *committed*, not
  *complete*. Completion is only the shared fence. The Cycle 04 AAA gate polled
  the fence once right after the reply and failed under the new semantics until
  it used its bounded `wait_fence` helper.
- **ADR-022 — reflection-derived ABIs.** The stdio converter returns reflection
  (`VMRES2`) and the guest builds its `VAB1` ABI from the converter JSON. Without
  it the host records bindings but binds no root arguments: the gate saw
  `dispatch_bindings=1` with a zero argument buffer before this landed.

### 5.2 Chronology of the work

| Step | Commit | Evidence |
|---|---|---|
| scaffold`retire.rs`/`window.rs` | `246b48cb` | 9 unit tests on the two seams |
| W5-XMEM-WINE-LEASE-FIX | `c8aa3182` | the four "Wine-only" failures were test isolation (fixed submission ids shared through a process-global registry), not lease lifetime; Wine `xmem::share` 12/12, full Wine 178, aarch64 81 |
| W5-WAVE64-LIVE-GAP-CLOSE | `9e774b44` | barrier split keyed to `narrow_waves` instead of `narrow_waves \|\| host_wave32` (`emit/lower.rs:853/872`); reproducible 35-program corpus 16 → 11 refusals on a 32-lane host, LDS 7 → 2 |
| W5-IRCONVERTER-STDIO-POOL | `4de3c508` | one worker served 16 jobs; cold 6.569 ms/job → warm 0.026 ms/job (254.5×); V/P/M/C translated |
| W5-NATIVE-WINDOW-PRESENT | `ca80fa25` | real window, 2 drawables acquired and presented, windowed checksum == headless, 0 D3DMetal images |
| W5-ASYNC-SUBMIT-PIPELINE | `fb9161ad` | peak in-flight 3 of cap 3, fence below the sequence while busy, 200-submission checksum, retire depth 0 after Present |
| W5-MESH-LIVE-ABI-PROOF | `c8a3bb02` | live `submit_v3` mesh draw, 256 px exact `0x98e4ed7c5ed77c00`, resident 4 |
| W5-TITLE-CMDLIST-LIVE | `04eac489` | device once-connect, texture/surface registration, `ExecuteIndirect`/`CopyTextureRegion`/`Resolve`, fence page, `Present`; `victory-gpu` 178 |
| W5-HOST-FENCE-AND-MESH-FIX | `b146b545` | completion published only by the GPU handler; content-hashed mesh PSO, mesh-stage descriptor tables, table-buffer retention (removing the retain reproduced the SIGSEGV) |
| W5-GUEST-PSO-BUFFER-REG | `e05bb51d` | kind 2 buffers idempotent through `GuestRangeResolver`, compute PSO 4/129, `CompilerPool` wired; `victory-gpu` 185 |
| orchestrator fixes | `e46a0790`, `f514bd14`, `15a51f1b` | daemon forwards fence-page attach; AAA gate waits on the fence; daemon forwards the five `register_*_pipeline*` calls the gate proved were missing |
| W5-PIPELINE-REG-GRAPHICS | `fd5a1efc` | kind 4 v2: per-stage tickets, `PipelineState`, `PipelineAbi`, root signature; v1 compute byte-compatible |
| W5-LIVE-D3D12-TITLE-GATE (first) | `df0aec78` | real API path, 120/120, p50 0.374 ms; PARTIAL on the guest's own PSO |
| W5-PSO-MULTISTAGE-LIB | `d6bb7cca` | one `MTLLibrary` per stage file, BLAKE3 key over every stage, missing function names its stage |
| W5-COMPUTE-ROOT-BINDINGS | `3aa7ff88` | compute CBV/SRV/UAV/table/constants into Wire v3 bindings, `compute_unbound` counter, dispatch→indirect ordering test |
| W5-LIVE-D3D12-TITLE-GATE-2 | `22af74d4` | 120/120, p50 0.385 ms; PARTIAL with three named blockers |
| W5-MESH-PASS-OPEN | `5f274356` | `BeginRenderPass → SetMeshPipeline → DispatchMesh → EndRenderPass` for a mesh pass opened by targets only |
| W5-STDIO-REFLECTION | `b22866a5` | `VMRES2` reflection, `compile_with_reflection`, ABI from `TopLevelArgumentBuffer`; 576 B reflection, ~6 ms/job extra |
| W5-LIVE-D3D12-TITLE-GATE-3 | `94caf219` | PASS: guest-owned PSO ids (graphics 3, compute 2, mesh 1), compute-written indirect arguments `3,1,0,0`, exact pixels, 120/120 |

### 5.3 Measured evidence

**Synthetic AAA gate after the async landing** (`tools/macos/metal-poc/aaa-frame-bench.sh`,
exit 0, 120 measured frames after 20 warmup): p50 **0.577 ms**, p95 **1.285 ms**,
p99 **1.638 ms**, **1733 FPS** at p50 (script average 1597), 281 executions,
0-IPC fence read **0.77 ns**, present checksum `0xd5791f96cdb32383` unchanged,
replay `AlreadyExecuted`, D3DMetal modules 0, leaks 0. Cycle 04's synchronous gate
was p50 0.624 ms / 1440 FPS.

**Live D3D12 gate** (`tools/macos/metal-poc/live-d3d12-gate.sh`, exit 0,
1280×720, MRT RGBA8×2 + Depth32Float, 120 measured frames after 20 warmup):
two independent runs: p50 **0.405 ms** / p95 0.768 / p99 0.793 / **2106 FPS**
(orchestrator) and p50 0.443 / p95 0.798 / p99 0.820 / 1962 FPS (worker). The graphics
(id 3), compute (id 2) and mesh (id 1) pipelines are the guest's own v2
registrations (`owner=guest_v2`), not the daemon's built-ins, and the recorded
streams name exactly those ids. The compute dispatch carries one root binding and
a barrier, the argument buffer it writes is the one `ExecuteIndirectDraw` reads
(`args_after_frames=3,1,0,0`, `unbound_dispatches=0`, linkage 140/140), the
present checksum is exactly `0xd5791f96cdb32383`, replay is `AlreadyExecuted`
with the target unchanged, `d3dmetal_fallback_count` 0, host D3DMetal images `[]`,
the unsupported-opcode histogram is empty, and the fence was observed 140 times
with 0 timeouts. Pool: 5 jobs, 16.44–31.32 jobs/s across runs, first job 150.9–296.3 ms
(the converter start dominates), subsequent 1.1–1.3 ms, disk cache 14.7–27.2×. In-flight depth is 1 because this guest waits on the
fence per frame; the 3-deep overlap is proven separately by
`async_pipeline_gpu::completion_is_published_only_after_the_gpu_finishes`.

### 5.4 Counts (integration head)

- Compiled: Win64 `diag` `victory` build; `victory-metal`/`victory-gpu`
  Windows all-targets checks; x86_64 `victory-irconverter`.
- CPU-tested: `victory-metal` lib **261 passed / 5 ignored**, `victory-shader`
  **246 + 3** integration, `victory-gpu` **205 passed / 1 ignored**,
  `victory-hle` **81** aarch64 and **178** under Wine (focused `xmem::share`
  12/12 re-run by the orchestrator).
- GPU-verified on M4 Max, serialized with `/tmp/victory-gpu.lock` and
  `--test-threads=1`: async pipeline, mesh live ABI, window presenter,
  IRConverter pool (9 tests), AAA gate, live D3D12 gate.

### 5.5 Reproduce

```sh
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
cd VIctory-Metal
cargo test --locked -p victory-metal --target aarch64-apple-darwin --lib -- --test-threads=1
cargo test --locked -p victory-shader --target aarch64-apple-darwin
cargo test --locked -p victory-gpu -- --test-threads=1
tools/macos/test-wine.sh -p victory-hle -- --test-threads=1
tools/macos/metal-poc/aaa-frame-bench.sh
tools/macos/metal-poc/live-d3d12-gate.sh
```

### 5.6 Remaining gaps (honest)

- **No title binary has run.** The gate drives the real `victory-gpu` D3D12
  entry points and the real host, but not a retail title; no proprietary asset
  was used. Geometry/materials/streaming on a title frame remain unproven, and
  the >=30 FPS game gate is still unmet.
- **In-flight depth 1 in the gate** because the harness waits per frame. The
  3-deep pipeline is proven by a separate GPU test, not by the gate.
- **Indirect mesh dispatch** (`execute_indirect_dispatch_mesh`) still records
  outside a render pass and refuses an open pass; direct `DispatchMesh` is fixed.
- **`narrow_waves` without `host_wave32`** lowers 34/35 corpus programs with a
  zero high ballot dword — a silent miscompile on the D3DMetal reference path.
  Deferred with a fail-closed recommendation; not reachable on the native
  64-lane path.
- **Placed/aliased textures** share the first registered descriptor.
- **Guest object stages and multi-entry descriptor tables** are explicit
  refusals; the ABI witness is the reflection JSON (the host checks it is
  non-empty, not semantically).
- **The 105/111 historical compute rejects are not reproduced** from this tree;
  the census is the 35-program corpus above (11 refusals on a 32-lane host).
- **xmem registry growth**: one `Retired` entry per submission that ever
  retained a range; bounded-memory design is still open.

## Cycle 06 — pre-boot AAA hardening: multi-entry tables, object+mesh+pixel, in-pass indirect mesh, fail-closed wave64, bounded xmem GC, core render states, one-command launcher

Base `11b2fa66` (`cycle-05`). Scaffold `6c6e20b7` reserves `macos/state.rs` and
`victory-gpu/src/native_metal/state.rs` as owner modules and raises the v3
`SetDescriptorTable` cap from the frozen v2 16 to `MAX_DESCRIPTOR_BINDINGS_V3`
(32) in both the compute and graphics prepare paths. The integration head is the
commit this section lands on; local annotated tag `cycle-06` marks it. Every
number below comes from a command run in this workspace on Apple M4 Max; a number
or behaviour that could not be observed is labelled as such.

### 6.1 Decisions (ADR-023…026)

- **ADR-023 — multi-entry descriptor tables.** A D3D12 root descriptor table binds
  1..=32 homogeneous CBV, SRV or UAV descriptors (and sampler tables where the
  guest can carry them). The guest enumerates live consecutive slots from the
  table base at the kind's real increment (views 32 B, samplers 16 B) and stops at
  the first empty, unresolvable, mixed-kind or off-end slot; the host binds the
  enumerated prefix as one argument-buffer table under the pipeline's reflection
  offsets with bulk `MTLResidencySet` residency. More than 32 entries is
  `OverCap{count}` — never a silent truncation.
- **ADR-024 — Amplification/Object + Mesh + Pixel and in-pass indirect mesh.** The
  optional object stage joins the `VPS1`/`VPS2` registration (`converter_stage()`
  6, wire code 3, `from_name("amplification")`) and maps to
  `MTLMeshRenderPipelineDescriptor.objectFunction`, `payloadMemoryLength` and
  `maxTotalThreadsPerObjectThreadgroup`. `ExecuteIndirect` for `DispatchMesh`
  records inside the open `BeginRenderPass`..`EndRenderPass` instead of refusing
  an open pass; a following graphics draw re-emits its pipeline into the same
  pass.
- **ADR-025 — fail-closed `narrow_waves` and bounded xmem retirement.**
  `narrow_waves && !host_wave32` refuses at `lower::lower_pruned` (and again at
  the public `Options` boundary) with one explicit message, so the silent
  zero-high-ballot-dword lowering is unreachable; Apple Silicon Metal lowering
  always sets `host_wave32`. The `xmem::share` registry evicts retired submission
  rows deterministically (ascending id, `Retired` rows only) to a capacity
  (default 4096, `VICTORY_XMEM_RETIRED_CAPACITY`), keeps a monotonic retired
  watermark so an evicted id can never resurrect a range, and the retire queue
  exposes capacity/`high_watermark`/`try_push`/`refusals`.
- **ADR-026 — AAA core render state and the turnkey launcher.** Wire v3 opcodes
  46..=53 carry blend, depth-stencil, rasterizer, stencil ref, blend factor,
  `ClearRenderTargetView`, `ClearDepthStencilView` and `CopyBufferToTexture`. The
  host bakes blend into the pipeline and the depth state into a cached
  `MTLDepthStencilState`, applies cull/winding/fill/depth bias per encoder,
  folds an explicit clear into the next continuation pass load action (never a
  dropped clear), and performs the pitched upload as
  `copyFromBuffer:sourceBytesPerRow:sourceBytesPerImage:...`. `run-title-metal.sh`
  turns the diagnostics into one command.

### 6.2 Chronology of the work

| Step | Commit | Evidence |
|---|---|---|
| scaffold | `6c6e20b7` | owner modules reserved; v3 descriptor-table cap 16 → 32 |
| C6-WAVE64-FAIL-CLOSED | `06dab3d1` | refusal at `emit/lower.rs` `lower_pruned` + `emit/mod.rs`; 35/35 corpus programs refused with one reason each (13 mask, 7 LDS, 7 reduction, 4 first-lane, 4 lane-read); supported pair unchanged 24 translated / 11 refused; `victory-shader` 248 / 0 / 2; M4 Max `wave_lower_gpu` 5 passed incl. both-halves mask/ballot |
| C6-XMEM-BOUNDED-GC | `333461f3` | deterministic eviction + watermark; capacity 4096 (env-overridable); retire queue capacity/high-watermark/`try_push`; Wine `victory-hle` 180 passed / 1 ignored (pre-existing display test); stress `cycles=10000 peak=64 capacity=64 watermark=20936`; evicted id refused as `Retired`, id above watermark `UnknownSubmission` |
| C6-MULTI-ENTRY-TABLES | `29ac5fea` | guest enumeration 1/2/4/32 admit, 33rd `OverCap`; M4 Max one submission with 4 CBV + 4 SRV + 4 UAV + root constants: target `[100,200,255,255]`, UAV words per entry `[0,4,0,8]`…`[30,16,60,32]`, builder extents 4×8 B and 4×24 B, 7 residency allocations; fixed the host rejecting unaligned opaque `gpuResourceID`s |
| C6-OBJECT-MESH-PIPELINE | `5d802a58` | `[Mesh, Object, Pixel]` `VPS1` flags `0b11`, object threadgroup `[1,1,1]`, payload 1024 B; `[Object, Mesh, Pixel]` refused as `HostCannotRegister`; M4 Max: 8 object threads, odd culled, 4 payloads drawn = 112 exact px; `victory-gpu` serial 208 / 0 / 1 |
| C6-INDIRECT-MESH-IN-PASS | `713e4d1b` | producer opens the pass for indirect mesh; compute-written count 1 → 64 px (`0x0fcebc438a043e25`), count 2 → 128 px (`0x60094f9b132ff125`) equal to direct `DispatchMesh` (`diff = 0`); record buffer written only by the GPU; `indirect_gpu` 4 passed; producer tests 26 → 29 |
| C6-AAA-RENDER-STATES | `e34744b9`+`a1fd12b5` | wire opcodes 46..=53 and host state modules; see 6.3 for the two root causes of the vanishing draw and the restored proof; `render_states_gpu` 1/1, `submit_v3_bindings_gpu` 3/3, `indirect_gpu` 4/4 |
| C6-TITLE-LAUNCHER | `c91686de` | `tools/macos/metal-poc/run-title-metal.sh` (942 lines) + host `--headless`/ready-line fields; headless exit 0, 120 measured frames, p50 0.395 / p95 0.766 / p99 0.779 ms, 2153.76 FPS, guest `frames_ok=140`, `d3dmetal_fallback_count=0`, teardown with no leaked process; window mode vsync-limited 61.18 FPS; `--window --headless` exit 2 |
| orchestrator fix | `11f0c0d8` | the macOS-only `ipc_host` import in `bin/metal-worker.rs` is gated so Windows `--all-targets` checks compile (pre-existing failure surfaced by C6-TITLE-LAUNCHER) |
| C6-AAA-PREBOOT-GATE | `826a0f37` | `crates/victory-gpu/tests/aaa_preboot_gate.rs` (1710 lines) + `tools/macos/metal-poc/aaa-preboot-gate.sh` (719 lines); two serialized 120-frame runs, exit 12 / PARTIAL because three integrated host gaps are observed and named rather than skipped (see 6.3 and 6.6) |

### 6.3 Measured evidence

**Render-state root causes (C6-AAA-RENDER-STATES).** The blend submission
rendered no fragments whenever a `SetRasterizerState` command was present, even
with the rasterizer selector bodies neutered. Two real defects, both in
`macos/state.rs`:

1. `MTLTriangleFillMode` constants were inverted (`Lines = 0`, `Fill = 1`), so
   `FillMode::Solid` called `setTriangleFillMode:` with line fill; almost no
   fragments landed. Corrected to `Fill = 0`, `Lines = 1`, and the unit test that
   locked the wrong values was fixed with it.
2. D3D12 colour write masks were passed straight to `MTLColorWriteMask`, whose bit
   order is reversed (D3D12 `R=1,G=2,B=4,A=8`; Metal `R=8,G=4,B=2,A=1`), so mask
   `0b0101` blacked the second target. A translation helper now maps the mask
   (`0b0101 → 0b1010`) and is unit-tested.

The bisection had also disabled `setDepthBias:slopeScale:clamp:`; that emission is
restored. `CopyBufferToTexture` carried no destination handle, so the host could
never resolve the upload target; the opcode now carries
`destination_allocation_id`/`destination_generation`. Converted texture descriptor
tables are encoded from `gpuResourceID` directly because those ids are opaque and
not address-aligned.

**Render-state proof (M4 Max, debug, serialized).** Submission 1 (pipeline
compiled with blending, explicit `ClearRenderTargetView`/`ClearDepthStencilView`,
wire blend + depth state): target 0 all `[255,0,255,255]`, target 1 all
`[255,255,0,255]`. Submission 2 (depth test Less, back-face culling, depth bias):
`(8,8)` green, `(56,8)` cyan (biased quad wins at equal z), `(8,56)` yellow,
`(56,56)` blue (far quad survives; clockwise quad culled). Submission 3: target 0
all `[0,255,0,255]` and target 1 all `[0,0,255,255]`, i.e. the pitched-uploaded
4×4 texture sampled at `(1,1)` and `(2,2)` with a 0xAA-poisoned source and
`blit_encoders=1`.

**Wave64 fail-closed.** 35/35 corpus programs refuse the unsound pair with one
reason each; the supported pair is unchanged. On hardware the 64-lane fixture
reports live mask 64 and a high ballot dword of `0xff`, so both halves execute.

**Bounded xmem GC.** 10,000 alloc/use/unmap/retire cycles under Wine with the
registry capacity deliberately set to 64: peak map 64, watermark 20936, the live
pin's range and lease held every cycle, evicted id 2 refused as `Retired`.

**AAA pre-boot gate.** `tools/macos/metal-poc/aaa-preboot-gate.sh`, two
serialized runs, 1280×720, warmup 20, 120 measured frames, dev profile, exit 12
(`status=PARTIAL`). Run 1: p50 **0.829 ms**, p95 0.929, p99 0.956, **1193.56
FPS**; run 2: p50 0.839, p95 0.928, p99 0.971, 1194.57 FPS. Present checksum
`17274905532806365283` (`0xefbccb0e435a8063`) identical in both runs. 120/120
frames measured, 140/140 guest frames ok, 140 presents, 280 submissions ok and
one refused (the replay), replay `AlreadyExecuted` with the sentinel unchanged,
`d3dmetal_fallback_count=0`, guest D3DMetal module 0, unsupported-opcode
histogram empty, fence timeouts 0, registration failures 0, `compute_unbound` 0,
`PROCESS_CHECK host=0 guest=0 leaks=0`.

Observed in both runs: device/queue/fence, 4 textures, guest PSO ids (mesh 1,
compute 2, graphics 3); compute culling writes mesh counts
(`compute_mesh_counts_after=1,1,1,49374` with the `0xC0DE` marker, 140/140 linkage
frames); in-pass `ExecuteIndirectDispatchMesh` with the
compute → barrier → indirect → direct order checked; AS+MS+PS payload
(`object_payload_after=3,1,49374`, `mesh_pixels=64,512,000` =
140×(320×720+640×360)); depth test (`far_pixels=0`, `near_pixels=32,256,000`);
back-face culling (`cull_pixels=0`, `middle_pixels=0`); explicit MRT+depth clears
spliced every frame; pitched `CopyBufferToTexture` (row pitch 256, 4×4) every
frame; bounded xmem churn 10,000 cycles with peak retired rows **4096** at the
4096 capacity.

Not observed, and the reason the gate is PARTIAL rather than PASS:

1. **UAV table entry 1.** A count==2 UAV table binds entry 0 (`uav0=11`) but entry
   1 stays 0 (`uav1=0`, expected 22). The host binds one converted array; the
   second entry does not reach the shader. Candidate sites:
   `macos/bindings.rs:186` (8-byte `Unspecified` stride),
   `device.rs:3276-3311` (`abi_table_kind`/`with_descriptor_table_kinds`).
2. **SRV texture tables.** Reflection `Type=Table` maps to
   `DescriptorTableKind::Unspecified` (`macos/bindings.rs:365-376`), and
   `macos/device.rs:3199` only takes the texture path for kind `Texture`, so a
   guest texture handle resolves as a buffer range (`device.rs:2904`); the gate
   binds two SRV buffers instead. The pitched upload is proven by its copy into
   the presented target, not by sampling.
3. **Alpha blending with a guest PSO.** `check_blend_state`
   (`macos/device.rs:5007-5034`) refuses an enabled wire blend state for
   content-hashed v2 pipelines, because those compile without blending. Depth,
   cull and clears are real; an alpha-blended draw is not claimed.

The launcher's independent rectangle model does not reproduce the host checksum;
the measured checksum is exact and stable but is not an independently predicted
image. It is reported as informational, not as a pass criterion.

### 6.4 Counts (integration head)

- Compiled: Win64 `diag` `victory`; `victory-metal`/`victory-hle`/`victory-gpu`
  Windows all-targets; x86_64 `victory-irconverter`.
- Compiled: Win64 `diag` `victory` (exit 0); `victory-metal`/`victory-hle`/
  `victory-gpu` (diagnostics) Windows all-targets (exit 0); x86_64
  `victory-irconverter` binary (exit 0).
- CPU-tested at head `9a6477f1`, serialized: `victory-metal` **325 passed /
  0 failed / 33 ignored** across 26 test binaries (lib 278 / 5 ignored, the rest
  hardware-gated); `victory-shader` **251 / 0 / 3**; `victory-gpu` **229 / 0 / 1**;
  `victory-hle` under Wine **183 / 0 / 2** (lib 180 / 1 pre-existing display test).
- GPU-verified on M4 Max, serialized with `/tmp/victory-gpu.lock` and
  `--test-threads=1`: 16 hardware tests across 7 binaries — `render_states_gpu`
  1, `multi_entry_tables_gpu` 1, `object_mesh_gpu` 1, `indirect_mesh_gpu` 1,
  `wave_lower_gpu` 5, `submit_v3_bindings_gpu` 3, `indirect_gpu` 4 — plus the
  two-run pre-boot gate.

### 6.5 Reproduce

```sh
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
cd VIctory-Metal
cargo build --locked --profile diag --target x86_64-pc-windows-gnullvm --package victory --features diagnostics
cargo test --locked -p victory-metal --target aarch64-apple-darwin --lib -- --test-threads=1
cargo test --locked -p victory-shader --target aarch64-apple-darwin
cargo test --locked -p victory-gpu --target aarch64-apple-darwin -- --test-threads=1
tools/macos/test-wine.sh -p victory-hle -- --test-threads=1
cargo test --locked -p victory-metal --target aarch64-apple-darwin --test render_states_gpu -- --ignored --test-threads=1
tools/macos/metal-poc/run-title-metal.sh --headless --frames 120 -- <win64-exe> [args...]
```

### 6.6 Remaining gaps (honest)

- **No title binary has run.** The gate drives the real `victory-gpu` D3D12 entry
  points through the launcher, but not a retail title; no proprietary asset was
  used. Geometry, materials and streaming on a title frame remain unproven, and
  the ≥30 FPS game gate is still unmet.
- **The pre-boot gate is PARTIAL, not PASS.** Three integration gaps are observed
  in the merged code and named above: multi-entry UAV tables stop after entry 0,
  SRV tables never take the texture path, and an enabled blend state is refused
  for content-hashed guest pipelines. A title that uses multi-entry tables or
  alpha blending will hit them on frame 1, so a first live boot is a diagnostics
  run, not an acceptance run, until they are fixed.
- **The new render-state opcodes have no guest D3D12 entry point yet.** Blend,
  depth-stencil, rasterizer, clears and pitched upload are reachable through Wire
  v3 and proven on the host, but `victory-gpu`'s `OMSet*`/`Clear*`/upload
  entry points still record into `ignored_state` (owned by `list.rs`). A title
  will not exercise them until that wiring lands.
- **Sampler descriptor tables** are refused end to end: the host builder supports
  them, the guest has no sampler-registration route.
- **Guest texture-SRV tables** stop as unresolvable; textures do not yet travel as
  buffer ranges.
- **Object-stage conversion** is exercised through hand-authored MSL, not through
  console DXIL: `victory-shader` has no amplification `HwStage` yet.
- **Retire queue capacity is a soft bound** when the front fence never completes;
  `device.rs` still uses `push` (which retains and counts) rather than `try_push`
  backpressure.
- **`victory-gpu` parallel execution** has pre-existing global-state races in
  `native_metal::queue` tests; every suite here is run with `--test-threads=1`.

## Cycle 07 — pre-boot gate PASS: 24-byte converter tables, guest texture/sampler tables, blended content-hashed PSOs, amplification identification, hard retire bound

The Cycle 06 gate was PARTIAL with three named frame-1 gaps (multi-entry UAV
tables, SRV texture tables, blend on content-hashed guest PSOs). Cycle 07 closed
those three, added the two remaining hardenings, and turned the gate into a
zero-gap contract: `tools/macos/metal-poc/aaa-preboot-gate.sh --runs 2` exits 0
with `not_observed=none` on both 120-frame runs.

### 7.1 What changed

- **Converter descriptor tables (ADR-027).** `metal-objdump` of the converted
  gate shader shows `%struct__desc = { i8 addrspace(1)*,
  %struct._texture_buffer_1d_t addrspace(1)*, i64 }` and entry 1 at byte offset
  `+24`; the host wrote 8-byte addresses, so `uav1` read zeroes. Address tables
  (CBV/SRV/UAV/`Unspecified`) now emit 24-byte `{device_address,0,0}`,
  textures `{gpuResourceID,gpuResourceID,0}` and samplers `{gpuResourceID,0,0}`.
  The old 8-byte shape existed only in a hand-written fixture.
- **Typed wire tables and guest texture/sampler binding (ADR-028).**
  `DescriptorTableV3` entries are tagged buffer/texture/sampler; buffer entries
  keep the old encoding. `victory-gpu` enumerates a heap range by its real kind,
  registers textures on first bind and samplers by content (kind 10, bounded
  256, no eviction) with idempotent handles. Host-side residency attaches every
  referenced texture/sampler; an unregistered handle is a typed refusal before
  any encoder.
- **Render state inside content-hashed PSOs (ADR-029).** `PipelineState` emits
  VPS1 byte-for-byte when no render state is present and VPS2 when it is; blend,
  alpha-to-coverage, depth/stencil and rasterizer state are encoded
  deterministically into the blob, which is part of the BLAKE3 key. Two PSOs
  that differ only in blending are `PipelineId(1)` and `PipelineId(2)`; the
  identical registration is reused. VPS1 blobs still decode to defaults.
- **Amplification stage.** `HwStage::As` exists, AS+MS+PS containers parse
  without a stage refusal and AS is never read as GS/CS. The record slot is a
  documented fallback (compute slot +x60, selected by the kind-14 program
  header) because no shipped AS FSSM payload exists in the repository. Native
  AS lowering still fails closed by name; the converter path is what is proven.
- **Hard retire bound.** `RetireQueue` capacity is now a hard bound; the device
  pins only through `try_push`, waits on the oldest committed command buffer,
  publishes the completion, drains and retries within `MAX_BACKPRESSURE_WAITS`.
  A never-completing fence returns `MetalError::Backpressure` instead of growing
  the queue or hanging.
- **Process hygiene.** A shared `process-hygiene.sh` gives every metal-poc script
  tracked PIDs, TERM→KILL escalation, ownership-proven reaping and an orphan
  assertion (exit 13), with a hermetic self-test.
- **Host defect found by the gate.** `DaemonExecutor` and `FrameGateExecutor` did
  not forward `BatchExecutor::register_sampler` (trait default refuses), so the
  guest sampler table was refused by the daemon while the bare transport
  accepted it. Same defect class as Cycle 05's five missing delegations.

### 7.2 Gate evidence (Apple M4 Max, both runs PASS)

```text
run1 status=PASS frames=120 p50=0.825 p95=0.891 p99=0.947 ms fps=1205.78
run2 status=PASS frames=120 p50=0.822 p95=0.903 p99=0.960 ms fps=1201.21
checksum both runs = 11527919792119713699   not_observed=none
uav0=11 uav1=22
mesh counts = 1,1,1,49374        payload = 3,85,49374,112
AS+MS+PS = 4 of 8 payloads, 112 px exact; count sweep 1->64, 2->128, direct=128
clear=[0,0,255,255] copy=[0,255,0,255]/[255,0,255,255] upload=[255,255,255,255]
srv=[10,20,30,255],[40,50,60,255]   blend=[128,0,128,128] (VPS2 id 5)
xmem 10000 cycles peak=4096/4096; retire pins=24 cap=4 peak=4 waits=5 released=24
fence_waits=140 timeouts=0 d3dmetal_fallback=0 guest_module=0 unsupported=none
teardown: zero victory_metal_host / victory-irconverter / wine survivors
```

### 7.3 Counts (integration head)

- Win64 `diag` `victory` build exit 0 (35 s); `victory-metal`, `victory-hle`,
  `victory-gpu` (diagnostics) Windows all-targets exit 0; Win64
  `victory-irconverter` exit 0.
- `victory-metal` lib **284 passed / 0 failed / 5 ignored**;
  `victory-shader` **254 / 0 / 2** (+ integration 3 / 0 / 1);
  `victory-gpu` **237 / 0 / 1**; `victory-hle` under Wine **183 / 0 / 2**.
- GPU, serialized: `retire_backpressure_gpu` 2, `object_mesh_gpu` 2,
  `multi_entry_tables_gpu` 2, `srv_texture_table_gpu` 1, `render_states_gpu`
  1 (legacy `#[ignore]` proof re-run: 1), plus the two-run gate.

### 7.4 Reproduce

```sh
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
cd VIctory-Metal
cargo test --locked -p victory-metal --target aarch64-apple-darwin --lib -- --test-threads=1
cargo test --locked -p victory-shader --target aarch64-apple-darwin -- --test-threads=1
cargo test --locked -p victory-gpu --target aarch64-apple-darwin --lib -- --test-threads=1
tools/macos/test-wine.sh -p victory-hle -- --test-threads=1
tools/macos/metal-poc/aaa-preboot-gate.sh --runs 2   # exit 0 required
```

### 7.5 Remaining gaps (honest)

- **No title binary has run.** The gate drives the real `victory-gpu` D3D12
  entry points, not a retail title. Geometry, materials, streaming and ≥30 FPS
  on a world sequence remain unproven; no proprietary asset was used.
- **Native amplification lowering fails closed.** AS is identified, parsed and
  resource-tracked, and the converter path draws exact pixels, but
  `victory-shader` refuses to lower an AS program to DXIL because payload
  writes and the mesh grid have no DXIL form yet. The record-slot rule is a
  documented fallback, unverified against a shipped AS payload.
- **The measured checksum is synthetic.** `11527919792119713699` identifies this
  gate frame, not a game frame.
- **Logic-op blending and depth bounds** are not representable in Metal and are
  explicitly omitted rather than approximated.
- **Guest texture bytes** are uploaded by the gate through `CopyBufferToTexture`;
  a sampled guest texture with no upload samples its cleared contents.
- **Retire capacity** is a hard bound only where the device pins through
  `push_backpressure`; `RetireQueue::push` remains as documented legacy.

## Cycle 08 — first live title execution on the native path: two presented frames, zero D3DMetal, and the sequence ledger

Base `7d7bc67b` (cycle-07). This cycle crossed into real-title execution under
`VICTORY_BACKEND=metal` with a locally authorized title. No proprietary binary,
asset, key or path is recorded here: only counts, formats, opcodes and frame
times. Every number below comes from a run in this workspace on the Apple M4 Max.

### 8.1 What changed

- **ADR-030 — no silent state drops.** Every former `ignored_state` slot of the
  console list table now has a named handler: root-signature commits are recorded
  per stage, `DiscardResource` reuses the clear lowering, and the three console
  hints with no Wire v3 form (pixel-shader depth order, shading rate, state
  flush) are refused by name and counted by operation instead of vanishing. A
  table audit test fails the suite if a future slot becomes a silent stub.
- **ADR-030 — no host D3D12 device on the metal path.** `host::host()` returns
  `None` when `VICTORY_BACKEND=metal`, before any `D3D12CreateDevice` or factory,
  with a one-shot guard line (`host_d3d12_creation_attempts=0`). The d3d12
  backend is unchanged.
- **ADR-030 — clear discipline.** `ClearRenderTargetView`/`ClearDepthStencilView`
  before the bind, inside a pass, and with no following draw are all expressible:
  pending clears latch onto the attachment at pass open, and an unconsumed clear
  becomes its own single-attachment pass. Duplicate clear+bind pairs clear once
  per clear.
- **ADR-031 — turnkey launcher.** `tools/macos/victory-metal.sh` wraps
  `run-title-metal.sh`: builds the Win64 `diag` binary, the ARM64 host and the
  x86_64 converter, supports `--window/--headless/--timeout/--frames/--out/--dry-run`,
  exports `VICTORY_BACKEND=metal` plus the full IPC/share/fence environment,
  advertises AVX/AVX2 under Rosetta, bounds the run, and reports backend,
  endpoint, share dir and fence page without the secret.
- **ADR-032 — PID-verified GPU lock.** `tools/macos/metal-poc/gpu-lock` and the
  rewritten `process-hygiene.sh` lock share one protocol: atomic `mkdir`, an
  `owner` record, stale reclaim when `kill -0` fails, a bounded wait (exit 75),
  release only by the creator, and re-entrant acquisition by a wrapper's child.
- **Submission sequence ledger.** `MetalProducer::flush()` no longer consumes a
  sequence; `NativeQueue::enqueue` assigns exactly one per real frame. An empty
  `Close` and a reset that drops unassigned pending frames can no longer desync
  the host.
- **Formats.** Guest kind-8 code 9 is RGBA16Float (`MTLPixelFormatRGBA16Float`,
  115) for the title's FP16 present target; codes 10/11 are R32Uint/R32Sint
  (Metal 53/54, registry codes 18/19).
- **Host failure telemetry.** A failed Metal command buffer carries its
  `localizedDescription` coarsely attributed to a command family, host telemetry
  gains `last_error`, and session counters survive a `serve_once` error. A GPU
  `ExecutionFailed` is a reply; only transport/protocol errors end the session.

### 8.2 Boot telemetry (counts only)

| | Boot #1 (cycle-07 head) | Boot #2 (integrated head) |
|---|---|---|
| host handshake / fence page | ready / registered | ready / registered |
| `d3dmetal_fallback_count` | 0 | 0 |
| host D3D12 device created | **yes (defect)** | **no** (`creation_attempts=0`) |
| D3D12.X device | created (v0x20004) | created (v0x20004) |
| native submissions / frames presented | 0 / 0 | **2 / 2** (`graphics_status=0`, `present_status=0`) |
| host p50 / p95 | — | 0.008 / 2.873 ms |
| guest p50 / p95 / fps sample | — | 0.400 / 3.952 ms / 167.7 |
| producer refusals | 1 (`ClearRenderTargetView` before targets) | 0 |
| target texts with no host code | 1 (2560x1440, DXGI 10) | 1 (640x360, DXGI 62) after DXGI 10 and 42 registered |
| buffers created before the resolver | 6 (largest 182,452,224 B) | 6 (unchanged) |
| furthest milestone | first present attempt, then title assert | two frames presented, then title assert on the next resource |
| teardown | 0 survivors | 0 survivors |

Intermediate boots located the two defects that dominated the cycle: an empty
`Close` consumed a sequence and was then dropped (host answered `protocol
violation: submission sequence is not the next expected value` at frame 586), and
the guest still created a host D3D12 device. Both are fixed above.

### 8.3 Why the title still stops

The title probes resource classes in order. DXGI 10 (FP16 present) and DXGI 42
(R32_UINT storage, 1280x720) now register; DXGI 62 (640x360, UAV flag) does not,
device creation returns `E_FAIL`, and the title raises its own breakpoint
(`0x80000003`) and then faults inside Wine's crash logger. This is a format-table
completeness problem, not an architectural one: the guest maps nine formats and
the host decodes eleven.

### 8.4 Counts at the integration head

- `victory-gpu` lib **268 passed / 0 failed / 1 ignored**;
  `victory-metal` lib **294 / 0 / 5**; `victory-shader` **254 / 0 / 2**
  (+ integration 3 / 0 / 1); `victory-hle` under Wine **180 / 0 / 1** plus two
  targeted single-test runs; `victory` bin **16 / 0 / 0**.
- Harness: `test-gpu-lock.sh` and `test-process-hygiene.sh` exit 0.
- Win64 `diag` build exit 0; `victory-metal`/`victory-hle` Windows all-targets and
  `victory-gpu` (diagnostics) all-targets exit 0; Win64 `victory-irconverter`
  exit 0.
- `aaa-preboot-gate.sh --runs 1` exit 0 at the integration head, `status=PASS`,
  `not_observed=none`, `d3dmetal_fallback_count=0`; checksum
  `11527919792119713699` unchanged; p50 0.839 / p95 0.977 / p99 1.082 ms,
  1179.95 FPS. An earlier run of the same gate at the Wave 8A head measured
  p50 0.931 ms while three workers were compiling; both exited 0 with the same
  checksum.

### 8.5 Remaining gaps (honest)

- **Two frames, not a world.** No geometry, materials, streaming or controls have
  been validated; the two frames are the title's first presented submissions, and
  no frame checksum is read back in title mode (`present_checksum=-1`).
- **The title still aborts** on the third unmapped resource format (DXGI 62). The
  next cycle should replace the incremental format mapping with one complete
  DXGI-to-host table and prove it against the title's probe order.
- **Six buffers are created before the guest range resolver exists.** Their first
  bind is refused unless a later bind resolves again; the 182 MB allocation is
  the first thing to watch once frames advance.
- **DStorage creates duplicate queues** for the same source (eleven identical
  queue descriptions in one startup); not fatal, unexplained.
- **Wire replies carry no failure text.** The Metal reason reaches host telemetry
  and tracing only; the guest shows a bare `ExecutionFailed`. A bounded reason
  frame is the follow-up.
- **Retail shader translation is unexercised.** No title pipeline reached the
  converter in these boots; the 19/21 mesh-pair and 111 compute census remains
  historical.

## Cycle 09 — structural unblock: the complete format table, lazy buffer registration, wire failure text, and a title-side assert

Base `c78ef5f5` (cycle-08). This cycle removed the three structural blockers
Cycle 08 identified, then pushed the same locally authorized title past resource
probes into its full render-target set and descriptor-heap binding. No
proprietary binary, asset, key or path is recorded here: only counts, DXGI
values, categories and frame times. Every number comes from a run in this
workspace on the Apple M4 Max.

### 9.1 What changed

- **ADR-033 — one canonical DXGI→MTLPixelFormat table.** The three partial maps
  (`PixelFormat` in the host views module, the host `TextureFormat` code table,
  and the guest wire/PSO code mirrors) are replaced by a 93-row table: 91
  DXGI-backed rows plus two Metal-only sRGB mirrors. Every row answers dxgi
  value, Metal pixel format, one-byte PSO code, one-byte kind 8 wire code,
  view family, depth kind, element size, sRGB pair, typeless base and
  view-compatibility. `*_TYPELESS` resources are created with
  `MTLTextureUsagePixelFormatView` and a compatible base format; typed views
  are accepted inside a family only. Existing codes 0–19 (PSO) and 0–11
  (kind 8) keep their meaning. The SDK enumeration is authoritative: **62 is
  `R8_UINT` (Metal 13), 63 `R8_SNORM`, 64 `R8_SINT`, 65 `A8_UNORM`,
  57 `R16_UINT`, 87 `B8G8R8A8_UNORM`, 88 `B8G8R8X8_UNORM`**; the cycle
  directive's guessed names were off by one and are corrected in the table and
  tests. Formats Metal cannot express stay explicit named refusals.
- **ADR-034 — lazy first-bind buffer registration.** One idempotent helper
  family resolves a guest address or a resolved range, registers ascending (the
  host closes a session on a decreasing id), discovers a share backing that
  appeared after bind time, and never caps buffer size. The Boot #2 set
  (182,452,224 B plus four 19,680 B plus 352 B) is reproduced in tests and
  registers in one ascending sequence; copy, indirect and both descriptor-table
  paths use the same helper.
- **ADR-035 — bounded failure reason on Wire v3 error replies.** An error reply
  may carry `VMR3`, a u16 length and up to 256 UTF-8 bytes, truncated on a
  character boundary. Legacy four-byte payloads and v3 success replies stay
  byte-identical; the guest logs one `METAL_HOST_ERROR sequence=<n> reason=…`
  line and keeps a bounded count plus the last reason in telemetry.
- **Diagnostics that made the next failure visible.** A hermetic boot census
  (`tools/macos/metal-poc/boot-census.py`, 224 assertions, `--gate`), a bounded
  first-failure latch across descriptor/resource create and `Map`
  (`call_failures` / `first_call_failure`), a pipeline attempt census
  (`pipeline_attempts` by kind and outcome with the first bounded refusal), a
  descriptor-heap binding census (`heaps_bound`, `heaps_distinct`,
  `heaps_last`, `heap_bind_refusals`), and descriptor-heap memory taken from the
  title's own allocator when one is installed.
- **The native `SetDescriptorHeaps` gap.** The binding path routed through a
  state helper that returns early when no host D3D12 list exists, so on
  `VICTORY_BACKEND=metal` every title binding was dropped silently. The
  classification is now shared: the host path keeps its slot selection, the
  native path records the same binds.
- **DStorage duplicate lanes.** Eleven identical queue descriptions in one
  startup shared one scheduler lane (bounded dedup map of 64 descriptions,
  per-object status arrays, unchanged single-queue behaviour).

### 9.2 Boot progression (counts only)

| | Boot #1 | Boot #2 | Boot #3 | Boot #4 | Boot #5 |
|---|---|---|---|---|---|
| head | `44df1d70` | `c78ef5f5` | `6d8eb117` | `58319d96` | `c652a848` |
| host D3D12 (D3DMetal) device | yes | **no** | **no** | **no** | **no** |
| fallback count | 0 | 0 | 0 | 0 | 0 |
| host submissions / frames in window | 0 / 0 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| host p50 / p95 ms | — | 0.008 / 2.873 | 0.015 / 2.119 | 0.006 / 1.882 | 0.006 / 2.201 |
| guest p50 / p95 ms | — | 0.400 / 3.952 | 0.470 / 3.954 | 0.245 / 3.048 | 0.271 / 3.602 |
| unmapped-format refusals | 1 | 1 (DXGI 62) | **0** | **0** | **0** |
| buffers created before the resolver | 6 | 6 | 8 | 8 | 8 |
| descriptor heaps created / bound | — | — | 10 / not recorded | 10 / not recorded | 10 / 4 (2 distinct) |
| pipeline attempts / created | — | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| furthest event | first present attempt, then assert | 2 submissions, then DXGI 62 abort | 2 submissions, full RT set + 10 heaps, then title assert | same | same, with heaps bound and audited |
| surviving processes | 0 | 0 | 0 | 0 | 0 |

The 640x360 `R8_UINT` UAV+RT target that aborted Boot #2 now registers and is
accepted as one texture that is readable, writable and attachable. Boot #3
continued into a 1024x1024 `D32_FLOAT_S8X24` texture, three 994x624 and four
3840x2160 `B8G8R8A8` textures, ten CBV_SRV_UAV descriptor heaps of 3128
descriptors, one 460,800 B and one 16 B buffer, and a 4K `BGRA8` present
surface before it stopped.

### 9.3 Why the title still stops

The fault at title image `+0x2215c35` is not a dereference of one of our null
returns: it is the title's own fatal-assert stub — `movl $0,0x0; int3` —
reached from a guard loop over a table with a 0x48-byte stride whose addresses
come from globals next to the title's `__XMemAllocationHooks__`. At that point
`call_failures=0` (no instrumented export returned a failure or left a null
output), `pipeline_attempts=0` (no shader was attempted yet) and
`heap_bind_refusals=0` (the bound heaps were accepted). The remaining condition
is inside the title's own resource/heap validation, not an unmapped format, a
refused registration or a wire error. Resolving it needs the guard's predicate,
which this cycle did not establish.

### 9.4 Counts at the integration head

- `victory-metal` lib **308 passed / 0 failed / 6 ignored**; `victory-gpu`
  **303 / 0 / 1**; `victory-shader` **254 / 0 / 2**; Wine `victory-hle`
  **183 / 0 / 1**; `victory` bin **16 / 0 / 0**; DStorage subset under Wine
  **20 / 0 / 0** (three new lane-sharing tests included).
- Win64 `diag` build exit 0; `victory-metal` and `victory-hle` Windows
  all-targets exit 0; `victory-gpu` (diagnostics) Windows all-targets exit 0;
  x86_64 `victory-irconverter` exit 0.
- `boot-census.py --gate` exit 0 on Boot #3, #4 and #5 (fallback 0, host D3D12
  attempts 0, no surviving process); `git diff --check` clean; `pgrep` clean
  after every boot.
- GPU proofs: the format-table proof created 8 textures and every typed view on
  the M4 Max (6/6 ignored tests pass); heap-memory and heap-binding tests are
  host-side.

### 9.5 Remaining gaps (honest)

- **The title still stops before its first pipeline**, so no retail shader has
  been compiled, no 3D draw or compute dispatch has been submitted, and no
  world frame is validated. The pipeline census is ready to report the moment
  the title reaches one.
- **The assert predicate is unknown.** The next cycle should read the guard
  (the 0x48-stride table and the float comparison) or bisect it by supplying
  console-exact heap and allocation metadata; descriptor heap memory still
  landed at host allocator addresses, not in the title's XMem range.
- **Six create-time registrations still fail** (the pre-resolver buffers); the
  bind-time lazy path covers them, but the create-time counter still reports 6.
- **One submission per boot is refused guest-side** in every boot since #2; it
  is not a host refusal and is still unnamed.
- **Present counts are not asserted.** `present_status=0` and `graphics_status=0`
  are success codes; no frame checksum is read back in title mode.

## Cycle 10 — the assert was a headless predicate: real presents, real pipeline attempts, and a measured reference oracle

Base `ba05cee6` (cycle-09). This cycle removed the unnamed submission refusal,
made the guest-visible ABI measurable, and settled the Cycle 09 question — the
fatal assert at title image `+0x2215c35` is **not** an ABI/metadata delta. It is
the title's response to a headless session with no real swapchain. The same
tree, windowed, submits 72 command batches, presents 70 frames and reaches its
first real pipeline attempts. No proprietary binary, asset, key, shader or path
is recorded here: counts, DXGI values, address classes, categories and timings
only. Every number comes from a run in this workspace on the Apple M4 Max.

### 10.1 What changed

- **ADR-036 — differential guest-ABI parity, measured not guessed.** A bounded,
  opt-in trace (`VICTORY_GUEST_ABI_TRACE=1`) records the numeric answer of every
  guest-visible query: `CreateDescriptorHeap` (kind, count, flags, start halves,
  memory source), `GetCPU/GPUDescriptorHandleForHeapStart`,
  `GetDescriptorHandleIncrementSize`, `GetGPUVirtualAddress`,
  `CheckFeatureSupport`, the three resource creators, at-address creation (entry
  and answer), descriptor writes (destination halves, view kind) and the title's
  own `__XMemAllocationHooks__` path (size, attributes, address class, whether
  the hook answered). 64 records per call, 4,096 per process, nothing recorded
  when unset. `tools/macos/metal-poc/abi-diff.py` diffs two logs and names the
  first differing call, row and value; `test-abi-diff.sh` proves it hermetically.
  A zero-descriptor heap is refused (`E_INVALIDARG`) like the reference; the
  reserved-resource creator is now a named export instead of a silent stub.
- **ADR-037 — launcher and workspace hygiene.** Both launchers remove the
  session directory they own on every exit path (success, guest failure,
  timeout, signal, setup failure, a failure inside cleanup) unless
  `--keep-session` is passed; removal is ownership-proven, never a wildcard
  sweep, and a caller's `--out` is never touched. `VICTORY_BACKEND` is resolved
  once (`metal` default, `d3d12` reference) and printed in the dry run and
  summary. Integrated worker `target/` directories are pruned per wave.
- **The unnamed refusal.** Every boot since #2 counted one refused submission
  with no name. It was an empty list batch: `ExecuteCommandLists` carrying no
  recorded submission was enqueued, refused as `Empty`, and counted. An empty
  batch is now not a submission at all, every refusal carries a static name
  (`SUBMIT_REFUSAL_NAMES`, plus a session-wide `named_submit_refusals`
  histogram), and a no-client submission defers for a bounded streak before it
  is counted once. Boot #6 reports `submits=2/0` — zero refusals.
- **The frame probe.** `VICTORY_METAL_FRAME_PROBE=1` copies a 64x64 grid (8x8
  blocks of 8x8 texels) from the presented drawable into one 16 KiB staging
  texture on frame 0 and every 30th frame, with a 10 ms bounded wait and at most
  one probe in flight, and reports `non_black_pixels`, `unique_luma_buckets`,
  `frame_crc`, `sampled_frames`, `probe_pixels` and `failure`. Off by default:
  no command buffer, blit, readback or allocation.

### 10.2 The reference oracle

The D3D12 host reference path (same guest binary, same shim, `VICTORY_BACKEND=d3d12`)
was run under the same trace for the first time this cycle. It **passes**
`+0x2215c35` and runs to the launcher timeout: 9,413 submissions, real DXIL
translation ("shader translated" for vertex and pixel stages), host pipeline
creation and 168 MB/frame title-memory refreshes. Its first 22 `XMemAlloc`
rows, all 16 descriptor heaps and all 23 increment queries are **identical** to
the native run's. The ABI is therefore not the delta; device behaviour is.

### 10.3 Boot progression (counts only)

| | Boot #5 | Boot #6 | Ref #6 (D3D12) | Boot #9 | Boot #10 |
|---|---|---|---|---|---|
| head | `c652a848` | Wave 10A | Wave 10A | Wave 10A | +resolver `248cbe86` |
| session | headless | headless | headless | windowed | windowed |
| D3DMetal attempts / fallback | 0 / 0 | 0 / 0 | reference | 0 / 0 | 0 / 0 |
| submissions ok/refused | 2 / 1 | **2 / 0** | 9,413 | 72 / 0 | 67 / 0 |
| frames presented | 0 | 0 | n/a | **70** (71 drawables) | **65** (66) |
| assert `+0x2215c35` | yes | yes | no | **no** | **no** |
| pipeline attempts (graphics) | 0 | 0 | many | **3** | **3** |
| translator unavailable | 0 | 0 | 0 | 3 | 3 |
| "needs the guest range resolver" | n/a | n/a | n/a | many | **0** |
| buffers / PSOs registered | 0 / 0 | 0 / 0 | host n/a | 0 / 0 | 0 / 0 |
| non-black pixel probe | n/a | n/a (headless) | n/a | 0 of 4,096 | 0 of 4,096 |
| furthest event | assert | assert | frames | **real presents, first pipelines** | same, bindings resolve one layer deeper |

### 10.4 Why the headline is a headless predicate

Boots #6, #7 and #8 kept the assert while the trace showed identical call
sequences, identical increments and no request in flight at the fault: the
title faults between the last descriptor heap and its next at-address creation
without calling the shim. Boot #9 changed one variable — `--window` instead of
`--headless` — and the fault disappeared, with 72 submissions and 70 presented
frames. The predicate is the title's swapchain/present requirement. Headless
sessions remain useful for resource-path measurements but cannot cross this
gate; the harness now reports the mode in every summary.

### 10.5 Counts at the integration head

- `victory-metal` lib **314 passed / 0 failed / 7 ignored**; `victory-shader`
  **254 / 0 / 2**; `victory-gpu` **325 / 0 / 1**; `victory-hle` **81 / 0 / 0**
  (Wine suite 186 / 0 / 1); `victory` bin **20 / 0 / 0** under Wine; DStorage
  and the Wine share module green.
- Win64 `diag` build exit 0; `victory-metal` and `victory-hle` Windows
  all-targets exit 0; `victory-gpu` (diagnostics) exit 0; x86_64
  `victory-irconverter` exit 0.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.826 / p95 0.902 / p99 0.962 ms,
  1,211 FPS, model checksum `11527919792119713699` unchanged, xmem and retire
  proofs measured, `fallback=0`.
- Hermetic suites: `test-abi-diff` 8 checks, `test-launcher-session` 8,
  process-hygiene 13, GPU lock 10. `git diff --check` clean; no surviving
  process after any boot; 140 GB free.
- Frames are presented but still blank: `non_black_pixels=0`,
  `unique_luma_buckets=1`, `fallback_clear=1` on every sampled frame. **No
  loading screen, title screen or 3D frame is claimed.**

### 10.6 Remaining gaps (honest)

- **No real draw yet, for two named reasons.** Every graphics pipeline attempt
  is refused as `graphics/converter-unavailable`: the guest is a Win64 process
  under Wine and cannot run the macOS IRConverter, and the kind 4 v2 pipeline
  registration carries only a *ticket naming a pre-existing metallib* — no DXIL,
  no hash, no reflection and no capability advertisement (verified field by
  field; the host daemon owns no translator pool at all). With the resolver now
  installed, binds get one layer further and fail as
  `unsupported guest binding: the range's section has no host-visible backing`
  (134 vertex buffers, 67 root views, 67 descriptor tables per run), plus
  `a placed view is not a buffer descriptor` for 67 table enumerations.
- **Host-side translation is a real wire change**, not a wiring fix: a
  file-backed or chunked stage upload (the transport frame is 64 KiB against a
  16 MiB stage cap), a host translator-pool owner, a capability reply and a
  bounded rejection reason. That is the Cycle 11 headline.
- **Presents are blank**, so no loading screen, title screen or 3D frame is
  claimed; the probe is the instrument that will say so when it changes.
- **The headless gate is the title's**, not ours; the harness must run windowed
  to cross it, which is recorded rather than worked around.

## Cycle 11 — the three named gaps closed in code, host translation reached, and the next three named

Base `1dcafcd5` (cycle-10). This cycle implemented the three architectural gaps
Cycle 10 named precisely, measured each one at runtime, and removed two of them
from the boot log. The first real pipeline translation still does not complete:
the wire that carries it desynchronizes its reply. No proprietary binary, asset,
key, shader or path appears here — counts, codes, categories and timings only.
Every number comes from a run in this workspace on the Apple M4 Max.

### 11.1 What changed

- **ADR-038 — host-owned Rosetta DXIL translator pool.** `victory_metal_host`
  owns one bounded `CompilerPool` (`victory-irconverter --stdio`, VMRES2
  reflection) and the persistent content-hashed disk cache. The guest writes
  each stage's DXIL to `VICTORY_METAL_SHARE_DIR/stages/<blake3>.bin` (idempotent,
  up to the 16 MiB stage cap, never through the 64 KiB transport frame) and sends
  a new `VP3\0` kind 4 frame naming the stage files, entries, pipeline state and
  an optional root-signature file. The host validates the whole frame before any
  GPU work, translates uncached stages concurrently, derives the per-stage
  `PipelineAbi` from the reflection JSON, registers through the existing per-stage
  registry and replies `(pipeline_id, status, bounded <= 256 B reason)`. Host
  telemetry gained `pool_status`/`pool_*`, `host_translated_stage_*`,
  `host_pipeline_translations_ok/refused` and `host_translation_reason`. The
  launcher exports the converter worker and library paths to the host.
- **ADR-039 — universal host-visible XMem backing.** Every XMem section now takes
  the share path in the diagnostics build too (the launcher's guest is a
  diagnostics build), a size that is not a whole 64 KiB page is rounded up
  instead of silently downgrading to the pagefile, the directory is resolved once
  per process, and `share::live()` counts backings. `Section::size` stays the
  allocation's real size while `map_size` is the padded mapping, so padding never
  resolves.
- **ADR-040 — placed views as first-class table entries.** `View::Placed` now
  decodes the resource dimension, the view's memory address and the buffer
  union: a placed buffer resolves to `(address, len)` bounded by its footprint, a
  placed texture resolves to a registered host handle (auto-registering on first
  use), CBVs resolve from the footprint, and every remaining case is a named
  refusal. The blanket `a placed view is not a buffer descriptor` is gone.
- **Boot environment isolation.** The host-only converter variables were reaching
  the Wine guest, which then tried to run the macOS x86_64 worker; the launcher
  now unsets them for the guest and the Windows guest ignores a macOS worker path,
  so a converter-less guest reports `ConverterUnavailable` and takes the host path.
- **A stale mesh-ABI assertion** (pre-ea88d4cd 8-byte table entries) was corrected
  to the current 24-byte converter entry; it failed at cycle-10's head as well.

### 11.2 Boot progression (counts only)

| | Boot #10 | Boot #11 | Boot #12b (reverted) | Boot #13 |
|---|---|---|---|---|
| head | `1dcafcd5` | 11A | 11A + env + at-address | 11A + env |
| D3DMetal attempts / fallback | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| submissions ok/refused | 67 / 0 | 68 / 0 | 55 / 0 | 66 / 0 |
| frames presented | 65 | 67 | 1 | 65 |
| placed buffer / texture resolved | 0 / 0 | **64 / 0** | 64 / 0 | **64 / 0** |
| placed-view refusals | 67 | 0 | 0 | **0** |
| "no host-visible backing" | 201 | 0 | 0 | **0** |
| heaps bound | 0 | 406 | 394 | 394 |
| PSO attempts / created / refused | 3 / 0 / 3 | 3 / 0 / 3 | 3 / 0 / 3 | 3 / 0 / 3 |
| refusal class | `graphics/converter-unavailable` | `graphics/translation` (guest leak) | `graphics/host-translation` | `graphics/host-translation` (1-byte reply) |
| host-translated stages | 0 | 0 | 0 | 0 |
| `non_black_pixels` / `unique_luma_buckets` | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| furthest event | first pipelines | placed views + sections resolve | host aborts on a texture descriptor | VP3 reaches the host, reply lost |

`frame_crc` is unchanged (`11712555351105894739`) across every sampled frame in
#10, #11 and #13: the presented surface is the fallback clear.

### 11.3 Counts at the integration head

- `victory-metal` lib **319 passed / 0 failed / 7 ignored**, all integration
  test binaries green (mesh live ABI 3/3); `victory-gpu` **336 / 0 / 1**;
  `victory-shader` **254 / 0 / 2**; `victory-hle` **81 / 0 / 0**.
- Win64 `diag` build exit 0; `victory-metal`, `victory-hle` and `victory-gpu`
  (diagnostics) Windows all-targets exit 0; x86_64 `victory-irconverter` exit 0.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.811 / p95 0.898 / p99 0.964 ms,
  1,221 FPS, checksum unchanged, 283 submits / 1 refused, 140 presents / 0.
- `git diff --check` clean; no surviving process after any boot; 136 GB free.

### 11.4 Remaining gaps (honest)

- **The VP3 reply is lost, not the translation.** The host answers the pipeline
  frame with a one-byte rejection, which its decoder only emits when the payload
  does not start with `VP3\0`, while the guest demonstrably built that payload.
  The client socket is now shared (`Arc<Mutex<TcpStream>>`) between the pipeline
  worker and the render thread; request and reply are not serialized as one
  transaction, so a reply can be consumed out of order. Serializing the
  write+read pair (or giving the pipeline channel its own connection) is the
  single highest-leverage Cycle 12 change, and the host's bounded rejection
  reason must reach the log either way.
- **A 33x33 fp16 3D target crashes the host.** Registering that volume at
  creation (usage 3, unordered) makes the host build a
  `MTLTextureType2DMultisampleArray` with depth 33 and assert in
  `MTLTextureDescriptor`. The change that exposed it is reverted; the host's
  dimension/depth mapping for D3 and the multisample decision need fixing before
  at-address textures can be enabled.
- **XMem virtual allocations are still not share-backed.** Every guest-memory
  path was inventoried and the `XMemVirtualAlloc` region path was implemented,
  but the merged change left a reserved page uncommitted and the title faulted at
  frame 2 (`read ...: reserved, never committed`). It is reverted; 211
  registration failures per run still come from buffers in that memory.
- **No draw, no dispatch, no non-black pixel.** Frames are presented and blank;
  no loading screen, title screen or 3D frame is claimed.

## Cycle 12 — serialized pipeline channel, canonical texture types, live title draw progression

Base `0045347f`; ADRs **041** (dedicated transaction-isolated pipeline connection),
**042** (canonical `MTLTextureType` mapping and at-address textures), **043**
(exact `XMemVirtualAlloc` reserve/commit semantics — implemented, then **reverted**
after the title asserted; see 12.4) and **044** (per-entry kinds in a mixed
descriptor table).

### 12.1 What changed

- `victory_metal_host` serves concurrent loopback sessions; `victory-gpu` opens a
  dedicated, mutex-serialized pipeline connection, so a translation can never
  consume a render reply. Every pipeline error carries a bounded ≤256-byte preview
  of what the host sent, so a "1-byte rejection" now names itself. `--once` serves
  the whole guest (render session on the main thread — AppKit is main-thread-only —
  plus the pipeline session on a supervisor thread), which is what made the channel
  usable in a real boot.
- The nine `MTLTextureType` constants are canonical (`Cube=5`, `CubeArray=6`,
  `3D=7`, `2DMSArray=8`); one table is used by the descriptor, the view plan and
  texture creation. Proven on the M4 Max GPU: a 33×33×33 FP16 UAV volume is created
  as `MTLTextureType3D` and viewed (exit 0).
- At-address target textures register again and resource creation never fails on a
  host registration gap (the C11 `e4ef01cf` behaviour, re-applied on the fixed enum).
- The four trivial draw-list refusals (`IASetIndexBuffer(null)`,
  `IASetPrimitiveTopology`, `SetPixelShaderDepthOrder`, `SetShadingRate`) are named
  state changes with counters, not refusals.
- The host's stdio converter worker now always receives `--converter`, captures its
  bounded stderr, and the refusal carries that text.

### 12.2 Boot #13 → #14 → #17 (windowed, frame probe on)

| | #13 | #14 | #17 (final) |
|---|---|---|---|
| D3DMetal attempts / fallback | 0 / 0 | 0 / 0 | **0 / 0** |
| host submissions accepted / refused | 66 / 0 | 0 / 0 | **4223 / 0** (final run 5157 presents) |
| host frames presented | 66 | 0 | **5157** |
| registered buffers / psos | 0 / 0 | 0 / 0 | **112 / 0** |
| pipeline attempts / created / refused | 3 / 0 / 3 | 0 / 0 / 0 | **6 / 0 / 6** |
| pipeline refusal class | host-translation (1-byte) | — | **converter worker exited** (named, with its stderr) |
| host p50 / p95 / p99 ms | 0.009 / 0.013 / 1.114 | — | **0.016 / 0.032 / 0.038** |
| `non_black_pixels` / `unique_luma_buckets` | 0 / 1 | 0 / 1 | **0 / 1** |
| `fallback_clear` | 1 | 1 | **1** |

The surface is still the fallback clear and `frame_crc` is unchanged, so **no
non-black title, loading-screen or 3D frame is claimed**. What did change is that
the title now runs continuously (4223 submissions, no crash) instead of dying at
66 frames, and the VP3 pipeline frame finally reaches the host over its own
connection.

### 12.3 Counts at the integration head

- `victory-metal` lib **331 passed / 0 failed / 7 ignored** plus every integration
  binary; `victory-gpu` **354 / 0 / 1**; `victory-shader` **254 / 0 / 2**;
  Wine `victory-hle` **187 / 0 / 1** (`--test-threads=1`; four tests fail only under
  the harness's parallel default, which is pre-existing process-global contention).
- Win64 `diag` build exit 0; `victory-metal` all-targets, `victory-gpu`
  (diagnostics) and `victory-hle` Windows checks exit 0; x86_64
  `victory-irconverter` exit 0.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.827 / p95 0.917 / p99 0.945 ms,
  1,205.6 FPS, checksum unchanged.
- `git diff --check` clean; no surviving process after any boot.

### 12.4 Remaining gaps (honest)

- **The converter worker dies on a real job.** It starts with `--converter <path>`
  (its banner proves the argument reaches it), then exits while serving the first
  real vertex/compute stage: the only x86_64 `libmetalirconverter.dylib` is
  exercised under Rosetta and produces no stderr before dying. Every pipeline is
  therefore refused for a named reason and no PSO is created. Capturing the child's
  exit status/signal and either fixing the Rosetta path or exploring a native
  conversion path is the highest-leverage Cycle 13 change.
- **`XMemVirtualAlloc` backing is still absent.** Both ADR-043 attempts make the
  title assert at its first `CreateAtAddress` (guest VA in the low heap, before the
  xmem hooks are installed) and the crash handler then faults on a page reported as
  "reserved, never committed". Reverted again to keep the boot alive; the assertion
  needs to be identified from the title's own memory-init path, not guessed.
- **112 buffers register, but vertex/index ranges still refuse.** The new naming
  separates "heap has no host-visible backing" from "no shared xmem range"; the
  remaining blocker is the missing backing above.
- **`DrawIndexed` after an explicit null unbind is refused by name (18×).** Correct
  per D3D12, but it drops draws the title expects; it needs a per-list decision in
  Cycle 13.

---

## 13. Cycle 13 — real title shaders reach the converter; heap backing lands; the presented surface is finally sampled honestly

Cycle 13 attacked the three blockers Cycle 12 named and added a fifth track that the
Boot #17 log justified. Base `73701a70`; ADRs 045–047.

### 13.1 Decisions

- **ADR-045** — the `--stdio` supervisor never converts in-process (a short-lived
  re-exec per job), reports the child's exit code or signal plus its bounded, path-
  scrubbed stderr in a structured error frame, and keeps serving. Separately, the
  host now hands the converter the **complete `DXBC` container**, not a bare `DXIL`
  part, and takes the entry point from `PSV0`.
- **ADR-046** — `XMemVirtualAlloc` reserve/commit stays exactly as it was; committed
  regions are backed by share files at the same address through an additive share-
  layer hook with an in-place rollback. The allocation-semantics rewrite that asserted
  twice is not the path and stays reverted.
- **ADR-047** — `Present` reconfigures the drawable to the source extent before
  blitting, and `IASetIndexBuffer(null)` keeps the last non-null binding.
- **ADR-044 completion** — a descriptor table that mixes buffer and registered-
  resource entries is carried by the per-entry wire tag instead of refused.

### 13.2 Boots (windowed, frame probe on)

| | #17 | #18b | #19 | #20 |
|---|---|---|---|---|
| D3DMetal fallback / host D3D12 attempts | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| host frames, refused submits | 5157, 0 | 4257, 0 | 4175, 0 | 4199, 0 |
| buffers registered | 112 | 112 | **3371** | 3338 |
| pipelines attempted / created / refused | 6 / 0 / 6 | 6 / 0 / 6 | 6 / 0 / 6 | 6 / 0 / 6 |
| converter jobs / worker starts / restarts | 11 / 11 / 11 | 11 / 11 / 11 | **11 / 4 / 0** | 11 / 4 / 0 |
| converter outcome | worker exited (banner only) | container validation refusal | **child SIGSEGV, named** | SIGSEGV + `MSC unavailable` |
| vertex/index/descriptor refusals | present | present | **0** | **0** |
| `DrawIndexed` after null unbind | 18 | 18 | **0** | 0 |
| `SetStateX (0x470)` | 1/frame | 1/frame | **0** | 0 |
| `non_black_pixels` / buckets | 0 / 1 | 4096 / 1 | 0 / 1 | **0 / 1** |
| `uniform_color` | — | — | — | **transparent_black**, `nonzero_bytes=0` |
| `fallback_clear` | true | false | false | **false** |
| host p50/p95 ms, FPS | 0.017/0.036, 54.3k | 0.016/0.038, 51.5k | 0.011/0.027, 72.7k | 0.011/0.027, ~72k |

The round trip through #18b's `4096` non-black reading was a probe defect, not content:
#18b counted alpha as a colour. #20 replaced that with one classification pass and
self-describing fields (`nonzero_bytes`, min/max/mean RGBA, variance, distinct sample
values, exact sample byte offsets), which prove the drawable is fully transparent and
that the sampled bytes are inside the 3840×2160 source.

### 13.3 What the converter is actually given

`VICTORY_METAL_PART_CENSUS=1` (opt-in, numbers only) reports, per distinct container:
`parts=7 [SFI0 ISG1 OSG1 PSV0 HASH DXIL PRIV]`, `dxil=kind:1(Vertex) sm:6.6`,
`bitcode_offset/size` within a ≤1 KiB container. These are **stub** containers: the
`DXIL` payload carries 4 bytes of bitcode, and the legacy x86_64 converter segfaults on
it. `metal-shaderconverter` is not installed next to `libmetalirconverter.dylib` on this
host, so the new MSC fallback records a named one-line reason instead of panicking.

### 13.4 Counts at the integration head

- `victory-metal` **351 passed / 0 failed / 9 ignored** (`--test-threads=1`);
  `victory-gpu` **377 / 0 / 1**; Wine `victory-hle` **81 / 0 / 0** (lib,
  `--test-threads=1`); `victory-shader` clean.
- Win64 `diag` build exit 0; `victory-metal`, `victory-gpu` and `victory-hle` Windows
  all-targets checks exit 0; x86_64 `victory-irconverter` exit 0.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.825 / p95 0.892 / p99 0.966 ms,
  1,209.8 FPS.
- `git diff --check` clean; `pgrep` empty after every boot; worker `target/`
  directories pruned each wave; 122 GB free.

### 13.5 Remaining gaps (honest)

- **No PSO exists, so no draw is issued and no non-black frame is claimed.** The single
  remaining blocker for real geometry is translation of the title's container: the
  legacy converter dies on the stub `DXIL` payload and MSC is absent on this host.
- **`heaps_bound` grows every frame** (≈41k after 4.2k frames) — a per-frame heal
  census that needs bounding.
- **Probe cost** is ≈1.39 ms on each sampled frame; acceptable at `probe_every=30` but
  it should be measured against a real frame budget once draws exist.

## 14. Cycle 14 — the Rosetta stone: console shaders translated to real DXIL, six Metal PSOs created on M4 Max

Cycle 13 ended with a proven smoking gun: the six refused pipelines were refused because the
legacy converter was handed a console container whose `DXIL` part is a 4-byte placeholder beside
the console ISA chunk, and it died with `SIGSEGV` on every one. `victory_shader::emit::translate`
already emits a complete, valid DXIL container from the console ISA, and `victory_gpu::pipeline::
Shader::translated` already cached it — but the native Metal pipeline path never called it.
Cycle 14 wired that translation (and its root signature) into `VICTORY_BACKEND=metal`. Base
`cd2a2d0e`; ADRs 048–050.

### 14.1 Decisions

- **ADR-048** — on the native backend, `victory-gpu` translates each console stage with
  `Shader::translated()` (and `translate_linked(ms, ps)` when a mesh pair's outputs exceed
  `METAL_MESH_OUTPUT_BYTES`) **before** uploading anything over VP3. A container that already
  carries a real DXIL module (declared bitcode ≥ 512 bytes and inside the part) is passed through
  unchanged, so the D3DMetal reference path keeps byte parity. A stub with no translation is a
  named refusal; a 4-byte stub never reaches `victory-irconverter` again. The translated root
  signature has one canonical description in `victory-shader::emit`, used by both paths: the
  D3DMetal reference serializes it with `D3D12SerializeVersionedRootSignature`, and the Metal path
  serializes it purely (`to_versioned_blob`, byte-identical to four `dxc`-produced `RTS0` parts)
  and sends it as the VP3 witness, dropping it and retrying once if the converter refuses it.
- **ADR-049** — the descriptor-heap census holds no growable state (fixed `[Option<BoundHeap>; 64]`
  plus fixed last-set array), reports `heaps_bound` as distinct identities and
  `heaps_bind_calls` as the saturating slot total, folds every `frame_probe` field into
  `telemetry.json` (13 keys in both the sampled and the not-sampled shape), and defaults
  `probe_every` to 60.
- **ADR-050** — Boot #21 showed the translation works and moved the blocker to three named host
  gaps, each fixed in Wave 14B: a host-translated graphics PSO needs an `MTLVertexDescriptor`
  derived from the translated `ISG1` signature (carried as a `VMVD` chunk in the pipeline state
  blob; Apple's converter assigns attribute `11 + ISG1 element index`, measured, with
  `SV_VertexID`/`SV_InstanceID` skipped but still advancing the index); the host root-layout
  parser must accept every legal converter reflection (`Sampler` tables, 24-byte extents, empty
  `TopLevelArgumentBuffer`) and name the failing entry/field; and a host-refused submission is a
  spent reply that must never be re-sent at an already-consumed sequence.

### 14.2 Boots (windowed, frame probe on)

| | #20 (Cycle 13) | #21 | **#22 (final)** |
|---|---|---|---|
| D3DMetal fallback / loaded / host D3D12 | 0/0/no/0 | 0/0/no/0 | **0/0/no/0** |
| host-translated stages | 0 | 2 | **11** |
| host pipeline translations ok / refused | 0/6 | 1/2 | **6/0** |
| Metal PSOs created | 0 | 1 | **6** |
| `pipeline_stages_translated_locally` / passed through | — | — | **11 / 0** |
| submissions / refused submissions | 4199/0 | 4/2 | **5083/52** |
| frames presented (window) | 4198 | 1 | **5082** |
| buffers registered / PSOs in guest census | 3338 / 0 | 2 / 1 | **3371 / 6** |
| heaps bound / distinct / bind calls | 41k (cumulative) | — | **2 / 2 / 50,596** |
| draws / dispatches executed | 0 | 0 | **0 (no counter exists)** |
| `non_black_pixels` / `unique_luma_buckets` | 0/1 | 0/1 | **0/1** |
| `uniform_color`, `nonzero_bytes` | transparent_black, 0 | transparent_black, 0 | **transparent_black, 0** |
| `fallback_clear` | 0 | 0 | **0** |
| probe samples / cost | 140 / 1.39 ms | 1 / 1.21 ms | **85 / 1.35 ms at every 60** |
| host p50/p95/p99 ms, FPS | .011/.027/.039, 72.7k | .007/2.227, 895 | **.011/.025/.037, 73.1k** |
| orphan processes after the boot | 0 | 0 | **0** |

Boot #21 is the milestone that matters: the converter no longer crashes, and the host reports
real translated stages. Boot #22 is the quantitative one: **six content-hashed Metal pipelines
were created from real title shaders with zero D3DMetal, zero host D3D12 device and zero
translation refusals**, 5,083 submissions and 5,082 presented frames, and the heap census that
used to show ~41k now shows 2 distinct heaps with 50,596 bind calls.

### 14.3 What is still not true

- **No draw is proven executed, and no non-black frame is claimed.** The probe honestly samples
  the real back buffer 85 times and finds `transparent_black` every time; there is no host counter
  for draws/dispatches yet, so "draws executed" cannot be stated either way. 52 submissions are
  refused with `UnknownHandle` (first-frame lists naming a pipeline handle that is not registered
  yet); after that the session stays healthy instead of desynchronising.
- **The translated root-argument binding is only half wired.** The guest now records each root
  argument's translated space in a versioned `VRAB` plan (same slot in two spaces stays distinct,
  inexpressible arguments are named refusals), but the host still resolves a title slot as the
  translated parameter index; it does not match `(space, register, kind)` against the pipeline
  ABI, and no `USER_DATA_SPACE` block is bound to a Metal buffer index. A translated pipeline
  whose parameter order differs from the title's therefore binds the wrong parameter.
- **A linked mesh/pixel pair sends no root-signature witness** (its signature is the pruned one);
  that is deliberate but leaves its bindings on the converter's own derivation.
- The title still ends by launcher timeout (`exit 10`) after the measured window, as in every
  previous cycle; the guest's own frame measurement remains unavailable.

### 14.4 Counts at the integration head

- `victory-gpu` **397 passed / 0 failed / 1 ignored** (`--test-threads=1`); `victory-shader`
  **260 / 0 / 2**; Wine `victory-hle` **81 / 0 / 0**; `victory` bin **1 / 0 / 0**.
- `victory-metal` **368 passed / 3 failed / 9 ignored**: the three failures are the known
  nested-`gpu-lock` artifact (`binary_archive` self-acquires `/tmp/victory-gpu.lock` while the
  harness holds it); the same three pass unlocked (**3 passed**), so no code failure.
- Win64 `diag` build, three Windows all-targets checks, x86_64 `victory-irconverter` build and
  the ARM64 host build all exit 0; `git diff --check` clean.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.824 / p95 0.891 / p99 1.010 ms, 1,199.5 FPS,
  checksum unchanged.
- Worker `target/` directories pruned after each wave; 115 GB free; zero orphaned processes.

## 15. Cycle 15 — host VRAB binding, exact encode accounting, and the texture-registration gate

### 15.1 What changed

- **ADR-051, host `VRAB v2` bridge.** Every wire root argument now resolves by
  `(space, register, kind)` against the converter-reflected layout, with the wire index as the
  legacy identity for a reflection table whose `Slot`/`Space` is `u32::MAX` (converter reflection
  reports every table that way, so a triple-only lookup binds the first table twice).
  `USER_DATA_SPACE`, `ROOT_CBV_SPACE` and `SAMPLER_SPACE` bind through the argument buffer; every
  declared `MEMORY_SPACE` parameter that receives no title data gets a bounded zero-filled shared
  buffer (1 MiB per-submission budget). A pipeline whose translated root signature cannot be parsed
  keeps the title-index path and records the fallback instead of losing the PSO. New counters:
  `memory_space_bound`, `memory_space_bytes`, `abi_refusals`.
- **ADR-052, refusal attribution and a registration invariant.** The host names the refused handle
  class (`buffer`, `texture`, `pipeline:{graphics,mesh,compute}`, `sampler`, `surface`) and, for an
  attachment, the exact allocation id (`unknown_handle_site`/`unknown_handle_id` in
  `telemetry.json`). The guest records each refusal's sequence, list identity and first work opcode
  (capped at 32 entries). Pipeline registration is synchronous in this code, so the "52 races" are
  not a pipeline ordering defect; the epoch barrier landed as a bounded (250 ms) invariant guard,
  and a failed registration poisons its content key so it is refused locally instead of re-sent.
- **ADR-053, exact encode accounting and an opt-in X-ray.** `draws_encoded`,
  `draw_indexed_encoded`, `dispatches_encoded`, `mesh_dispatches_encoded`, `indirect_encoded`,
  `render_passes_encoded` and `clear_ops_encoded` are in `telemetry.json`.
  `VICTORY_METAL_DRAW_TRACE=1` logs at most ten encoded draws/dispatches (kind, pipeline, counts,
  viewport, scissor, argument-buffer shape, attachment offscreen-vs-swapchain with size and format)
  and samples at most ten draw-bearing passes with a bounded 64x64-grid non-zero summary, folded
  into a `draw_trace` telemetry object. Off by default and inert when unset.
- **Texture registration diagnosis and fixes.** A texture-registration refusal now carries the host
  reason on both sides (backward-compatible extended reply; a classic host still answers one byte).
  A typeless resource the title declares `ALLOW_DEPTH_STENCIL` registers with its concrete depth
  format (`R16_TYPELESS` -> `D16_UNORM`, `R32_TYPELESS` -> `D32_FLOAT`), a 3D integer storage volume
  no longer claims render-target use, and `Depth16Unorm` is a supported depth attachment.
  Creation-time target texture refusals fell from **358 to 0**.
- **xmem backing.** Sub-page `XMemVirtualAlloc` commits are now share-backed with exact bounds, and
  memory the title allocates with its own `VirtualAlloc` is refused under its own named reason
  instead of "no shared xmem range".

### 15.2 Windowed boots (probe on; draw trace on from #23)

| | #22 (cycle 14) | #23 | #24 | #25 | #26 |
|---|---|---|---|---|---|
| host submissions / refused | 5135 / 52 | 4244 / 53 | 4253 / 55 | 4269 / 52 | 4287 / 52 |
| frames | 5083 | 4191 | 4198 | 4217 | 4235 |
| Metal PSOs / translation refusals | 6 / 0 | 6 / 0 | 6 / 0 | 6 / 0 | 6 / 0 |
| draws / indexed / dispatches | no counter | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| render passes encoded | no counter | 54 | 56 | 53 | 53 |
| texture-registration refusals | no counter | not reported | **358** | **0** | **0** |
| refusal class / attachment | bare status | `texture` | `texture` | `texture` | `texture`, id `0xe2a6a0000` |
| swapchain `non_black_pixels` / buckets | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| `uniform_color` | transparent_black | same | same | same | same |
| host p50 / p95 ms | .011 / .025 | .012 / .028 | .012 / .034 | .012 / .030 | .012 / .026 |
| D3DMetal fallback / host D3D12 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

### 15.3 What the boots proved

- Every one of the 53 early refusals is a `BeginRenderPass` (guest opcode 16, index 0, class
  `binding`): the host cannot resolve a render-pass attachment texture. They are texture-attachment
  refusals, not pipeline-registration races.
- Boot #24 named the two descriptor refusals behind 358 creation-time refusals: 3D integer storage
  volumes sent as attachments, and typeless `R16`/`R32` targets sent as colour while declared depth.
- Boot #25 proved the creation-time path is fixed (358 -> 0 refusals) yet 52 passes still refuse.
  Boot #26 named the attachment: allocation `0xe2a6a0000`, which is neither the installed present
  surface (`0x127330000`) nor one of the registered creation-time targets.
- The Synthetic pre-boot gate passes again at the final head (PASS, exit 0, checksum unchanged)
  after the ABI resolution was corrected to keep the wire index for a table whose reflected triple
  is unknown. No title boot ran after those last fixes.

### 15.4 What is still not true

- **No draw is proven executed and no non-black pixel is claimed.** The counters are exact and say
  `draws_encoded=0` in every boot; the swapchain probe finds `transparent_black` every sample.
- **The root-argument bridge is wired but unproven on a title.** GPU proofs show a translated
  VS+PS drawing exact pixels from `USER_DATA_SPACE` + `ROOT_CBV_SPACE` and a translated CS reading
  `MEMORY_SPACE`, but no title pass reached a draw.
- **`0xe2a6a0000` is the next gate.** Cycle 16 must trace where that attachment is created (the
  creation path does not register it, and it is not the present surface).
- **`MEMORY_SPACE` holds zeros.** The page-table/view-address contents need the guest's VA map; no
  data is faked.
- **A guest range spanning several share files still refuses** (`not one contiguous shared
  allocation`): Wire v3 maps one allocation id to one file.

### 15.5 Counts at the integration head

- `victory-metal` **393 passed / 0 failed / 10 ignored** (lib, no outer GPU lock); `victory-gpu`
  **412 / 0 / 1**; `victory-shader` **260 / 0 / 2** plus **3 / 0 / 1**; Wine `victory-hle`
  **195 / 0 / 1**; `victory` bin (native aarch64) **16 / 0 / 0**, **2 / 0 / 0**, **1 / 0 / 0**.
- Win64 `diag` build, three Windows all-targets checks, x86_64 `victory-irconverter` build and the
  ARM64 host build all exit 0; `git diff --check` clean.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.837 / p95 0.922 / p99 0.958 ms, 1,191 FPS,
  checksum unchanged.
- Worker `target/` directories pruned after every wave; **118 GB free**; zero orphaned processes.

## 16. Cycle 16 — attachment registration, the depth-format constant, and the first executed draws

### 16.1 What changed

- **ADR-054, complete attachment registration.** Every guest render-target, depth-stencil and
  swapchain attachment is registered with the host before a pass needs it: eagerly at texture
  creation for flag-declared targets and at RTV/DSV creation, and lazily before
  `OMSetRenderTargets`, `ClearRenderTargetView` and `ClearDepthStencilView` for any handle the
  session has not registered. Registration is idempotent; re-registering one handle with equal
  geometry but a wider usage unions the usage (an SRV-first texture can later become an
  attachment) instead of refusing; a differing descriptor stays a named conflict.
- **ADR-056, Metal pixel formats are the values Apple declares.** `MTLPixelFormatDepth32Float_Stencil8`
  is **260** (`253` is `Depth24Unorm_Stencil8`). The wrong constant made `texture_info` reject every
  `D32_FLOAT_S8X24_UINT` attachment, which is why Boot #26/#27 refused all 52/53 `BeginRenderPass`
  batches on one depth target even once registration made the handle resolvable. A regression test
  pins the value.
- **Root-argument plan end to end.** The guest's versioned `VRAB` plan travels as an optional
  trailing section of the version-3 submission frame (a frame without the section decodes exactly
  as before), the host decodes it, and `SetRootConstants`/`SetRootBufferView`/`SetDescriptorTable`
  resolve the translated parameter by `(space, register, kind)` with the plan authoritative.
  Without a plan the host resolves from the converter's own reflection: a root view/constants by
  the reflected kind and register, a descriptor table by the unique reflected table when the
  signature declares exactly one, and only then the legacy slot lookup (counted separately).
  Boot #28 showed the reflected root CBV at `(space 0, register 0)` while the emitter's convention
  named `ROOT_CBV_SPACE`, so the plan alone was not sufficient.
- **Console formats.** Console virtual format 118 maps through the existing `pc_format` table to
  `D32_FLOAT_S8X24_UINT` before the host-code lookup, so both Boot #27 depth targets register;
  format 115 (`B4G4R4A4_UNORM`) has no exact PC host format and is refused by name rather than
  guessed.
- **ADR-055, title memory (partial).** The guest's VA → share-allocation map is transmitted in a
  versioned, chunked frame; the host keeps it and builds the documented two-level `MEMORY_SPACE`
  page table from already-mapped share buffers, binds `t0`/`u0` for translated pipelines that
  declare title memory, and counts `memory_space_bound`/`memory_space_bytes`. No GPU proof of a
  translated shader dereferencing a guest VA landed this cycle (counters read 0 in Boot #28).
- **xmem ranges.** Multi-view/multi-slice ranges of one share backing resolve exactly; a span over
  two share files is refused by a dedicated, bounded, counted `CrossBacking` reason instead of a
  generic one.

### 16.2 Windowed boots (probe on, draw trace on)

| | #26 | #27 | **#28** |
|---|---|---|---|
| host submissions / refused | 4287 / 52 | 4249 / 52 | **4312 / 51** |
| frames | 4235 | 4197 | **4261** |
| Metal PSOs / translation refusals | 6 / 0 | 6 / 0 | **6 / 0** |
| **draws / indexed / dispatches** | 0 / 0 / 0 | 0 / 0 / 0 | **52 / 0 / 0** |
| render passes encoded | 53 | 53 | **54** |
| `abi_refusals` | 0 | 0 | **51** |
| texture-registration refusals | 0 | 0 | **0** |
| refusal class | texture, id one depth target | texture, same id | **descriptor-table root-argument mapping** |
| `draw_trace` work / passes | 0 / 0 | 0 / 0 | **10 / 1** |
| offscreen RT non-zero bytes | 0 | 0 | **0** (16,384 sampled, 1 distinct value) |
| swapchain `non_black_pixels` / buckets | 0 / 1 | 0 / 1 | **0 / 1** |
| `uniform_color` | transparent_black | same | same |
| host p50 / p95 ms | .012 / .026 | .013 / .030 | **.012 / .030** |
| D3DMetal fallback / host D3D12 | 0 / 0 | 0 / 0 | **0 / 0** |

### 16.3 What the boots proved

- Attachment registration plus the corrected Metal depth format removed the whole attachment class:
  `UnknownHandle` at `BeginRenderPass` is gone (`unknown_handle_site` null), texture-registration
  refusals stay 0, and the refused batches no longer name a texture at all.
- **Draws execute.** Boot #28 encodes 52 draws and captures ten `draw_trace` records: a 3-vertex
  draw through pipeline 1, viewport and scissor `0,0,3840,2160`, ABI 1 parameter / 32 bytes, into a
  3840×2160 offscreen `rgba8unorm` attachment. The traced pass reports one draw.
- The remaining 51 refusals are one named class: a descriptor table whose set does not resolve to a
  declared table parameter (`descriptor table names no declared root parameter`), i.e. submissions
  that carry no root-argument plan. That is the next concrete gate, not an attachment or format
  problem.

### 16.4 What is still not true

- **No non-black pixel and no title FPS are claimed.** Every probe sample is still
  `transparent_black` (0 non-black pixels, 1 luma bucket), and the traced offscreen attachment holds
  one distinct value (0). Executed draws currently write nothing that reaches the swapchain.
- **`MEMORY_SPACE` is still zeros on a title.** The map/page-table path is implemented but
  `memory_space_bound`/`memory_space_bytes` read 0 and no translated shader was proven to read
  guest bytes at a computed address.
- Console format 115's colour target stays unregistered; a guest range spanning two share files is
  still refused (now by name and counter).

### 16.5 Counts at the integration head

- `victory-metal` **420 passed / 0 failed / 10 ignored** (lib, no outer GPU lock); `victory-gpu`
  **427 / 0 / 1**; `victory-shader` **260 / 0 / 2** plus **3 / 0 / 1**; Wine `victory-hle`
  **198 / 0 / 1**; `victory` bin **16 / 0 / 0**, **2 / 0 / 0**, **1 / 0 / 0**.
- Win64 `diag` build, three Windows all-targets checks, x86_64 `victory-irconverter` build and the
  ARM64 host build all exit 0; `git diff --check` clean.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.832 / p95 0.912 / p99 0.955 ms, 1,200 FPS,
  checksum unchanged (`11527919792119713699`).
- Worker `target/` directories pruned after each wave; zero orphaned processes.

## 17. Cycle 17 — descriptor-table set mapping, live `MEMORY_SPACE` plumbing, and present-surface truth

### 17.1 What changed

- **ADR-057, the descriptor-table ABI is total and named.** The translated root
  signature from `victory-shader` never declares a descriptor table: every title
  table is lowered to directly-indexed heap access. A plan-less `SetDescriptorTable`
  on such a signature is therefore not an error; it is an **inert acceptance**
  that encodes the batch and is counted (41 batches in Boot #30). Every frame now
  carries a `VRAB` plan (an empty plan is the versioned header), sets resolve by
  a documented ordinal rule shared by the graphics and compute arms, and genuine
  contradictions are separate named classes: a stale set (named table the bound
  pipeline lacks), and a wire/reflected **kind** mismatch, which is censused as
  `(pipeline, set, reflected kind, wire kind, entry shape)` under the one 16-key
  cap. Address-class pairs (CBV/SRV/UAV buffer ranges, all one 24-byte
  `{device_address,0,0}` descriptor) are accepted; texture and sampler shapes
  stay exact and an impossible pair is refused by name.
- **ADR-058, `MEMORY_SPACE` is live end to end.** The empty-`pending` shortcut in
  `flush_render_abi`/`flush_compute_abi` skipped the only caller that binds the
  page table, so a host-owned `t0`/`u0` never bound. The gate now asks the
  reflected stages; the map is kept across allocation-registration order and
  published for the resolvable ranges (unregistered pages keep the null block),
  republishing when a named allocation appears. Exact counters:
  `memory_space_{updates,pages,bindings,misses,invalidations,ranges,heap_pairs,
  declared_stages,gate_checks,requests,no_map}`. On hardware the emitted VS+PS
  path binds (`updates=1, pages=1, bindings>=2, misses=0`) and the control VS
  rasterizes exact pixels; the translated pixel stage still reads black because
  the converter's heap-entry stride is unresolved (tracked as `C17-MEMSPACE-HEAP`,
  the one ignored test).
- **ADR-059, present identity and the missing copy.** Present identity was already
  correct, and the missing step was a copy: guest texture `CopyResource` had no
  lowering and is now expanded per mip/slice into exact `CopyTextureRegion`
  extents. New bounded `present_trace` reports per present: copy kind into the
  source, `source_is_presented`, `probe_sampled_presented`, a counted
  `probe_source_mismatch` that suppresses pixel success, and per-surface
  `(format, size, usage, targeted_by_pass, targeted_by_copy)`. A hardware test
  proves offscreen draw → region copy → IOSurface present with 4096/4096
  non-black pixels and identity.

### 17.2 Windowed boots (probe on, draw trace on)

| | #28 | **#29** | **#30** | **#31** |
|---|---|---|---|---|
| submissions / refused | 4312 / 51 | 4262 / 44 | 4246 / 41 | **4218 / 40** |
| `abi_refusals` | 51 | 44 | **0** | **0** |
| inert table acceptances / stale | — | — | 41 / 0 | **40 / 0** |
| **draws / indexed / dispatches** | 52 / 0 / 0 | 45 / 0 / 0 | 83 / 0 / 0 | **81 / 0 / 0** |
| render passes | 54 | 47 | 85 | **83** |
| `memory_space_updates` / `pages` | — / — | 0 / 0 | 0 / 0 | **0 / 0** |
| `memory_space_gate_checks` / declared | — | — | 83 / 0 | **81 / 0** |
| offscreen RT non-zero bytes / distinct | 0 / 1 | 0 / 1 | 0 / 1 | **0 / 1** |
| swapchain `non_black_pixels` / buckets | 0 / 1 | 0 / 1 | 0 / 1 | **0 / 1** |
| `uniform_color` | transparent_black | same | same | **same** |
| surface targeted by pass / by copy | — | — | 0 / 0 | **0 / 0** |
| present copy kind | — | — | none 4203 | **none 4176** |
| host p50 / p95 ms | .012 / .030 | .012 / .027 | .012 / .028 | **.010 / .011** |
| D3DMetal fallback / host D3D12 | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |

### 17.3 What the boots proved

- The whole "descriptor table names no declared root parameter" class is gone:
  `abi_refusals` 0 in Boot #30 and #31, and the batches encode — draws rose from
  45 to 83 (81 in the repeat run; the title's submission count varies a few
  percent between runs).
- The remaining 40 refusals are one precisely named class:
  `descriptor table wire kind Srv cannot fill a reflected Sampler range`, i.e. a
  wire table ordinal that lands on a reflected **sampler** parameter. This is the
  next mapping question, not an attachment, format or framing problem.
- `MEMORY_SPACE` liveness is fully instrumented and the mechanism is proven on
  hardware, but **no translated title stage declares `MEMORY_SPACE`**
  (`gate_checks` 81–83, `declared_stages` 0). Title-memory reads are therefore
  not the current black-pixel cause on this title; the counters say so directly.
- Present truth: the guest says its surface is a pass target
  (`targeted_by_pass=1`), the host says the registered surface object is not the
  object the passes target (`surface_targeted_by_pass=0`,
  `surface_pass_targets_not_surface=1`) with identical 3840×2160 `rgba8unorm`
  descriptors. Two host objects exist for one guest texture.

### 17.4 What is still not true

- **No non-black pixel and no title FPS are claimed.** Every probe sample is
  `transparent_black` and the traced 4K attachment still holds one distinct
  value. An encoded draw is not a drawn pixel.
- The audit names the two gates that can consume all draws while every counter
  advances: **G6** (declared root-argument data never uploaded because the flush
  returns early on an empty `pending`) and **G7** (the vertex descriptor is
  host-invented: buffer 0 and a signature-packed stride, while the guest's
  slot/stride are dropped).
- The presented-surface alias split is unresolved: `C17C-PRESENT-ALIAS` was left
  uncommitted after its identity hardware test spun at ~100% CPU in two attempts;
  the watchdog killed the hung leaf and the worktree was not integrated.
- `C17-MEMSPACE-HEAP` (converter heap-entry stride) keeps one hardware pixel
  proof ignored.

### 17.5 Counts at the integration head

- `victory-metal` **451 passed / 0 failed / 10 ignored** (lib, no outer GPU lock);
  `victory-gpu` **429 / 0 / 1**; `victory-shader` **260 / 0 / 2** plus **3 / 0 / 1**;
  Wine `victory-hle` **198 / 0 / 1** (plus 1 lane test); `victory` bin
  **16 / 2 / 1**.
- Win64 `diag` build, three Windows all-targets checks, x86_64
  `victory-irconverter` build and the ARM64 host build all exit 0;
  `git diff --check` clean.
- Pre-boot gate `--runs 1` **PASS exit 0**: p50 0.841 / p95 0.893 / p99 0.904 ms,
  1,200 FPS, checksum unchanged (`11527919792119713699`).
- Worker `target/` directories pruned after every wave; zero orphaned processes;
  the stale GPU lock left by a killed hung test was reclaimed by PID check.

## 18. Cycle 18 — root-argument upload, guest IA layout, kind-compatible tables, present composition

### 18.1 What changed

- **ADR-060, the root argument buffer is always bound.** `flush_render_abi`/
  `flush_compute_abi` no longer skip the top-level argument buffer when
  `pending` is empty: a declaring stage receives a zero-filled argument buffer
  at `buffer(2)`, root arguments persist as D3D12 state across pipeline
  changes, and `abi_bound_parameters` / `abi_unbound_parameters` /
  `abi_bound_bytes` / `bound=constants|view|table` are reported per draw and in
  `telemetry.json`. Boot #32 first measured the title's own writes: 85 draws,
  85 bound parameters, 0 defaults.
- **ADR-061, the guest input layout is authoritative.** `VMVD` version 2 carries
  the guest `D3D12_INPUT_LAYOUT` (element order, format, slot, byte offset,
  slot class, step rate) and per-slot strides; the host builds
  `MTLVertexDescriptor` from it, applies per-instance step function/rate, and
  falls back to the `ISG1` layout only when no guest layout is carried
  (`vertex_layout_source` counters). A two-slot padded-stride hardware proof
  draws exact pixels; the old packed-buffer-0 control differs.
- **ADR-062a, kind-compatible descriptor tables.** The ordinal resolver never
  matches an `Srv`/`Uav`/`Cbv` table to a reflected `Sampler` parameter; when
  the ordinal is incompatible it selects the unique shape-compatible declared
  table, and ambiguity stays a counted refusal. Mixed resource tables (buffer +
  texture entries in one heap) are split across consecutive declared table
  slots; an unrepresentable mix is an inert acceptance, not a submission
  abort. Boot #33: refused submissions 42 → 0.
- **ADR-062b, present composition.** One full-resource same-format RTV resolves
  to the base `MTLTexture` (no pixel-format wrapper); copy destinations and
  pass targets are censused per allocation; all GPU completion waits are
  bounded (30 s, named timeout), which removes the Cycle 17 hang. The presenter
  rebinds the surface to the latest drawn composition target with a counted,
  non-fatal fallback: Boot #32 `surface_targeted_by_pass=0`,
  `source_is_presented=4196` → Boot #33 `surface_targeted_by_pass=1`,
  `source_is_presented=4180`.
- **ADR-063, carried depth state and encoder state trace.** A content-hashed or
  indirect pipeline applies the depth-stencil state carried in its
  `PipelineState`; a wire state set before a pass is re-bound in the drawing
  encoder. An opt-in `state_trace` records topology, colour/depth load/store,
  depth-state class, blend/write mask, cull/winding and a bounded after-draw
  attachment sample. It proved the previously unobservable gates: 136 triangles,
  47 clear/91 load colour passes, 46 depth passes, 3 blended pipelines, 0
  zero-write masks.
- **Fragment ABI observability.** Per draw, per stage: declared parameters,
  bound parameters by kind, declared/bound texture sources, inert tables and a
  fixed `fragment_source_unreachable` reason. Boot #33 reads
  `ps_abi_parameters=2`, `ps_bound_parameters=1`,
  `fragment_texture_sources_declared=1`, `bound=0`, and the reason
  `no wire SetDescriptorHeaps command and the fragment declares no
  table/texture root parameter` (45 draws).

### 18.2 Windowed boots (probe, draw trace, state trace)

| | **#31** | **#32** | **#33** |
|---|---|---|---|
| submissions / refused | 4218 / 40 | 4240 / 42 | **4227 / 0** |
| `abi_refusals` | 0 | 0 | **0** |
| draws / indexed / dispatches | 81 / 0 / 0 | 85 / 0 / 0 | **136 / 0 / 0** |
| render passes | 83 | 87 | **138** |
| `abi_bound` / `abi_unbound` | — / — | 85 / 0 | **181 / 45** |
| inert table acceptances | 40 | 42 | **90** |
| `vertex_layout_guest` / signature | — / — | 4 / 0 | **4 / 0** |
| RT non-zero bytes / distinct | 0 / 1 | 0 / 1 | **0 / 1** |
| swapchain `non_black_pixels` / buckets | 0 / 1 | 0 / 1 | **0 / 1** |
| `uniform_color` | transparent_black | same | **same** |
| surfaces / targeted by pass | 1 / 0 | 1 / 0 | **4 / 1** |
| `source_is_presented` | 0 | 4196 | **4180** |
| host p50 / p95 ms | .010 / .011 | .012 / .026 | **.012 / .030** |
| D3DMetal fallback / host D3D12 | 0 / 0 | 0 / 0 | **0 / 0** |

### 18.3 What Boot #33 proved and what it did not

- The named refusal class is gone: mixed tables no longer abort a submission
  (42 → 0), draws rose 85 → 136, and the presented surface is the drawn target
  (`surface_targeted_by_pass=1`).
- Root arguments are now measurably uploaded (181 bound, 45 zero defaults) and
  the guest IA layout is the source for all carried pipelines.
- **No non-black pixel and no title FPS are claimed.** The first evidence-ranked
  gate is now named: every declaring fragment stage samples one texture source,
  the wire carries no `SetDescriptorHeaps`, and the fragment's texture is not a
  root-signature table/root view (`fragment_source_unreachable=45`, exact
  reason). Descriptor-heap forwarding plus fragment texture/sampler binding is
  the Cycle 19 milestone; no draw of the 136 can shade correctly without it.

### 18.4 Pre-boot gate regression (open)

- The `aaa-preboot-gate.sh --runs 1` gate **fails at this head**:
  `depth_test_pixels` (near 64,512,000 vs expected 32,256,000, far 129,024,000),
  `not_observed=depth_test,back_face_cull`. It passed at `0d7ad290` (the seam
  plus kind-compatible tables) in two consecutive runs and fails
  deterministically from `205dc962` (ADR-060) onward.
- Bisect evidence: old guest + new host passes; old host + new guest fails;
  reverting the guest counters does not fix it; reverting each ADR-060 runtime
  delta (empty-pending shortcut, binding retention, `set` vs `push`, zero
  stage bytes, transparent argument buffers) does not fix it; a tree that is
  file-identical to `0d7ad290` in the same worktree passes. A pure-counter
  change therefore flips the gate, which points at a gate-side
  registration/state timing race rather than a rendering-semantics change.
- The local annotated tag **`cycle-18` was withheld** because the hard gate is
  not green. Smallest next action: make the gate's pipeline/state registration
  deterministic (wait for the registration epoch before the measured frames),
  re-run `--runs 1`; if green, tag this head without further code changes.

### 18.5 Counts at the integration head

- `victory-metal` lib **484 passed / 0 failed / 10 ignored** (no outer GPU
  lock); `victory-gpu` **440 / 0 / 1**; `victory-shader` **260 / 0 / 2** plus
  **3 / 0 / 1**; Wine `victory-hle` **198 / 0 / 1**; `victory` bin **16 / 2 / 1**.
- Win64 `diag` build, three Windows all-targets checks, x86_64
  `victory-irconverter` and the ARM64 host build all exit 0; `git diff --check`
  clean.
- Worker `target/` directories pruned after every wave; zero orphaned
  processes; GPU lock free. Free SSD 42 GB (APFS snapshots hold the rest;
  `sudo tmutil` is outside authority).

## 19. Cycle 19 — gate determinism restored, descriptor heaps on the wire, real primitive topologies

### 19.1 What changed

- **ADR-063 — gate determinism (test fixture, no weakened assertion).** The
  pre-boot gate's `depth_test_pixels`/`back_face_cull_pixels` stages were
  passing *vacuously* before ADR-060: `flush_render_abi` cleared pending
  bindings after each draw, so the far and cull draws lost their counter UAV
  and their `InterlockedAdd`s went nowhere. ADR-060 correctly made root
  arguments persistent, which exposed the real semantics: the coverage shader
  writes a UAV, so Metal runs **late fragment tests**, and a depth-rejected
  fragment still increments the counter. With depth forced to `Always` the
  presented checksum changes while the counters do not, proving the colour was
  depth-rejected. The fixture now requests `[earlydepthstencil]`, so the probe
  counts only fragments that pass the depth test. No gate constant, comparison,
  stage or checksum check was changed.
- **ADR-064 — `SetDescriptorHeaps` end to end.** Wire v3 opcode 54 carries the
  active CBV_SRV_UAV and sampler heaps (allocation, generation, offset, GPU
  base, stride, count, active). The guest tracks the heaps the title binds and
  enumerates a root descriptor table **from the active heap**: the base handle
  maps to a descriptor index, `VIEW_TAG` registry records are preferred, and
  title-written console bytes are classified by their RDNA 2 bits (image,
  V# buffer range, S# sampler). Lists that never call `SetDescriptorHeaps` keep
  the registry fallback. Unknown table sizes end at the first unfilled slot and
  never exceed the 32-entry wire cap; a known size above the cap stays a named
  refusal. Host side, a mixed buffer+texture table now binds the partition the
  declared slot can address and counts its residue, and a kind-less declared
  table (the converter's own 24-byte descriptor array) binds the whole table in
  wire order with nothing renumbered.
- **ADR-065 — real primitive topologies.** The wire gained
  `PrimitiveTopology::RectList`, the guest records a per-value
  `IASetPrimitiveTopology` census, and the encoder keeps every wire topology
  distinct (point, line, line strip, triangle, triangle strip) for indexed and
  non-indexed draws. An Xbox rect list is expanded on the host: three vertices
  per rect become two triangles with the fourth corner synthesized as
  `v0 + v2 - v1`, in bounded shared-storage scratch. Unreadable/private ranges
  and instanced/indexed/indirect combinations are counted under their own names
  and never silently drawn as triangles.

### 19.2 Windowed boots (probe on, draw trace on, state trace on)

| metric | #33 (Cycle 18) | #34 | #35 | #36 |
|---|---|---|---|---|
| submissions / refused | 4227 / 0 | 16770 / 0 | 16770 / 0 | 15937 / 0 |
| ABI refusals | 0 | 0 | 0 | 0 |
| draws encoded | 136 | 136 | 145 | 154 |
| draw indexed | 0 | 0 | 0 | 0 |
| dispatches | 0 | 0 | 0 | 0 |
| render passes | 138 | 138 | 147 | 156 |
| ABI bound / unbound | 181 / 45 | 181 / 45 | 193 / 48 | 205 / 51 |
| inert table acceptances | 90 | 90 | 96 | 102 |
| distinct surfaces | 4 | 2 | 2 | 2 |
| `surface_path_pass_target` | 0 | 2102 | 4198 | 3958 |
| `surface_path_unrelated` | 2090 | 1 | 1 | 1 |
| swapchain non-black px | 0 | 0 | 0 | 0 |
| swapchain luma buckets | 1 | 1 | 1 | 1 |
| uniform colour | transparent_black | same | same | same |
| window frames presented | ~4180 | 4211 | 4212 | 4004 |
| host p50 / p95 ms | 0.012 / 0.030 | 0.004 / 0.013 | 0.004 / 0.013 | 0.004 / 0.013 |
| D3DMetal fallback | 0 | 0 | 0 | 0 |
| host D3D12 attempts | 0 | 0 | 0 | 0 |

Boot #34's first attempt refused 16,314 submissions: the new active-heap
enumerator took the rest of a 446k-descriptor heap as the table run. Bounding an
unknown-size run by the wire cap removed the refusal, and accepting
`SetDescriptorHeaps` as a no-work list command (it is resolved guest-side)
removed the two planner errors that followed.

The topology census names the values the title really sends: `4`
(`TriangleList`) and `17` (Xbox `RECTLIST`), which decides ADR-065's expansion
path.

### 19.3 What Boots #34–#36 proved and what they did not

- Proved: every submission is accepted, the presented object is the surface a
  pass targeted (`surface_path_unrelated` 2090 → 1), the guest encodes more
  draws each wave (136 → 154) and passes (138 → 156), and the gate's depth and
  cull stages are honest.
- Not proved: any non-black pixel or title FPS. The composition fragment's
  texture source is still unbound in the traced draws
  (`fragment_texture_sources_declared=1`, `..._bound=0`), 102 of 154 draws bind
  an inert table, no compute dispatch encodes (`dispatches_encoded=0` —
  `Dispatch` is refused with "compute threadgroup size not set", and
  `set_compute_threadgroup_size` still has no production caller), and the
  presented drawable reads `transparent_black`.

### 19.4 Gate and local tag

`tools/macos/metal-poc/aaa-preboot-gate.sh --runs 2` exits **0 PASS** on both
runs at this head (`run1_gate: ok=1`, `run2_gate: ok=1`,
`not_observed=none`, identical presented checksum
`11527919792119713699`, `d3dmetal_fallback_count=0`). Local annotated tag
`cycle-19` marks this head.

### 19.5 Counts at the integration head

- `victory-metal` lib **487 passed / 0 failed / 10 ignored**; `victory-gpu`
  **451 / 0 / 1**; `victory-shader` **260 / 0 / 2** plus **3 / 0 / 1**;
  `victory` bin **16 / 0 / 0** plus its integration binaries; Win64 `diag`
  build, three Windows all-targets checks, x86_64 `victory-irconverter` and the
  ARM64 `victory_metal_host` build all exit 0; `git diff --check` clean.
- Worker `target/` directories pruned after every wave; zero orphaned
  processes; GPU lock free.

## 20. Cycle 20 — the composition fragment table binds, the compute PSO registers, and the per-RT trace names the remaining zero

Cycle 19 ended with three named causes: an inert fragment descriptor table
(`declared=1, bound=0`), compute that never encodes (`dispatches=0`), and no
per-render-target evidence separating "drew zeros" from "drew, then got
cleared". Cycle 20 addressed all three and then used the new evidence to move
the blocker one level upstream.

### 20.1 ADR-066 — reflected fragment table kind and slot count

The converted pipeline's own reflected parameter kind and slot count now drive
the descriptor-table packing, so a wire table that partitions into
texture/sampler ranges fills the declared fragment field instead of being
dropped as inert. The GPU proof (M4 Max) draws exact texels `[10, 20, 30, 255]`
through a reflected fragment table plus sampler and reports
`declared=2, bound=2, dropped=0, inert=0`; the single-table case binds with
`outcome=merged`. In the live title, `fragment_texture_sources_declared=1`
reached **`bound=1, dropped=0`**, and inert table acceptances fell **102 → 47**
(the remainder is a different pipeline class that declares no table at all).

### 20.2 ADR-067 — production `set_compute_threadgroup_size`

`[numthreads]` is now parsed from the translated compute container during
production PSO registration (`VCTG`/`PSV0` metadata) and applied automatically;
a container without that metadata still registers and counts `missing` instead of
being refused. The GPU proof parses `[64, 1, 1]` and encodes the first dispatch
(`dispatches 0 → 1`, 64 exact words). Boot #37 briefly regressed compute stage
translation to zero with an *empty* refusal reason; the fix separates the three
decisions (translate / register / dispatch) and gives every refusal a named
class. Boot #38: `compute_stages_translated=1`, `pipelines_registered=1`,
`threadgroup_parsed=1`, `missing=0`, and **`dispatch_attempted=0`** — the host
path is now open and the title simply issues no compute command in the sampled
window.

### 20.3 ADR-068 — per-RT written-after-clear evidence and session hygiene

`draw_trace` now carries a `rt_evidence` object (per RT: format/size, clear
colour, `draws_since_clear`, `nonzero_bytes_after_clear`,
`nonzero_bytes_after_draws`, `distinct_pixels_after_draws`, one class word,
bounded history) and `sampled_textures` (per fragment binding: ordinal, format,
size, whether it is also a pass target, and a bounded 8×8 content sample with a
`zero`/`non-zero`/`partial`/`unreadable` class). Both are opt-in under
`VICTORY_METAL_DRAW_TRACE=1` and bounded to 2 readbacks per submission and 4
submissions per process.

The same decision made temp-session hygiene mandatory: the launchers sweep
stale `victory-title.*` sessions (owner-PID marker plus age), refuse to start
below a free-space threshold, and remove their session on EXIT/INT/TERM/HUP.
The 15-check hermetic launcher test covers the dead-owner, live-owner, fresh,
preflight, double-signal and `--keep-session` cases. Sixty-seven stale sessions
(111 GB) were removed at the start of the cycle; free space never fell below
124 GB afterwards.

### 20.4 Windowed boots (probe on, draw trace on; #38 also state trace)

| metric | #36 (Cycle 19) | #37 | #38 |
|---|---|---|---|
| submissions / refused | 15937 / 0 | 16844 / 0 | 16747 / 0 |
| draws encoded | 154 | 157 | 142 |
| draw indexed | 0 | 0 | 0 |
| dispatches encoded | 0 | 0 | 0 |
| render passes | 156 | 159 | 144 |
| ABI bound / unbound | 205 / 51 | 261 / 0 | 236 / 0 |
| inert table acceptances | 102 | 52 | 47 |
| fragment declared / bound | 1 / 0 | 1 / 1 | 1 / 1 |
| fragment dropped / inert | 1 / 1 | 0 / 0 | 0 / 0 |
| host translated stages (compute) | 11 (1) | 10 (0) | 11 (1) |
| translations ok / refused | 6 / 0 | 5 / 1 | 6 / 0 |
| compute PSOs registered / parsed | — | — | 1 / 1 |
| compute dispatches attempted | — | — | 0 |
| traced RTs / sampled | — | 3 / 3 | 3 / 3 |
| RT `nonzero_bytes_after_draws` | — | 0 | 0 |
| RT `distinct_pixels_after_draws` | — | 1 | 1 |
| RT classes | — | loaded-unknown | loaded-unknown |
| sampled textures / zero class | — | — | 3 / 3 |
| sampled texture is pass target | — | — | 3 / 3 |
| composition source | pass-target | pass-target | pass-target |
| swapchain non-black px | 0 | 0 | 0 |
| swapchain luma buckets | 1 | 1 | 1 |
| uniform colour | transparent_black | same | same |
| cull none / back | unset | unset | 142 / 0 |
| colour load clear / load | 53 / 103 | — | 49 / 95 |
| window frames presented | 4004 | 4231 | 4206 |
| host p50 / p95 ms | 0.004 / 0.013 | 0.004 / 0.012 | 0.004 / 0.013 |
| D3DMetal fallback | 0 | 0 | 0 |
| host D3D12 attempts | 0 | 0 | 0 |

### 20.5 What Boots #37–#38 proved and what they did not

- Proved: the composition fragment table binds its reflected texture and sampler
  handles; a compute PSO translates, registers and parses `[numthreads]`; the
  rasterizer decision is now recorded per draw (`cull=none, winding=cw` for all
  142 draws, source `default`); every sampled RT classifies as `loaded-unknown`
  with zero bytes after draws, and every sampled fragment texture classifies as
  `zero` and is itself a pass target.
- Therefore the composition pipeline is not sampling the wrong resource and the
  rasterizer is not culling the frame: the render target the composition reads
  is genuinely all zero. The next gap is upstream — nothing writes non-zero
  bytes into the scene RT before the composition pass samples it.
- Not proved: any non-black pixel, any title FPS, or that the title ever asks
  for a compute dispatch inside the sampled window (it does not:
  `dispatch_attempted=0`).

### 20.6 Gate and local tag

`tools/macos/metal-poc/aaa-preboot-gate.sh --runs 2` exits **0 PASS** on both
runs (`not_observed=none`, identical presented checksum
`11527919792119713699`, `d3dmetal_fallback_count=0`, zero survivors). Local
annotated tag `cycle-20` marks this head.

### 20.7 Counts at the integration head

- `victory-metal` lib **521 passed / 0 failed / 10 ignored**; `victory-gpu` lib
  **461 / 0 / 1**; `victory-shader` **260 / 0 / 2** plus **3 / 0 / 1**;
  Wine `victory-hle` **198 / 0 / 1** (actually run, not compile-only);
  `victory` bin **20 / 0 / 0**.
- New GPU proofs: `fragment_table_binding_gpu` 2/2,
  `compute_threadgroup_prod_gpu` 2/2, `draw_trace_gpu` 1/2 with the remaining
  hardware proofs `#[ignore]`d, `descriptor_table_plan_gpu` 2/2,
  `srv_texture_table_gpu` 7/7, `rasterizer_cover_gpu` 4/4.
- Win64 `diag` build, three Windows all-targets checks, x86_64
  `victory-irconverter` and ARM64 `victory_metal_host` exit 0;
  `git diff --check` clean; zero orphaned processes; zero session leftovers.
- Known pre-existing failure, unchanged by this cycle and verified at both
  `87d1c7cd` and the seam commit: `descriptor_table_kind_gpu::
  an_unrepresentable_mixed_table_is_inert_and_encodes` returns `UnknownHandle`
  instead of accepting the table inertly.

## 21. Cycle 21 — the upstream producer: the whole frame was being recorded and thrown away

### 21.1 Decisions

- **ADR-069** — Audit every guest path that can write pixels or issue GPU work
  under `VICTORY_BACKEND=metal`; turn every silent early return into a wired
  command or a named, counted refusal; and add the guest-RAM (`xmem`) →
  `MTLTexture` upload seam for textures written by the CPU or DStorage.
- **ADR-070** — Apply a converted pipeline's carried rasterizer state (cull,
  winding, fill, depth bias) on the live encoder with a recorded source, present
  the object the final pass wrote, and fix the long-standing
  `descriptor_table_kind_gpu::an_unrepresentable_mixed_table_is_inert_and_encodes`
  failure.
- **ADR-071** — Publish an exact producer census: guest commands per entry
  point, drops per entry point, the depth decision per draw, and the host's
  encoded counts, so a boot compares guest and host one to one.

### 21.2 What the census proved

The new guest line, cumulative at frame 4096:

| guest command | forwarded | host encoded |
|---|---:|---:|
| `DrawInstanced` | 12,286 | 142 |
| `DrawIndexedInstanced` | 72,054 | 0 |
| `Dispatch` | 4,048 | 0 |
| `ClearRenderTargetView` | 4,097 | 0 |
| copies / resolves / indirect / mesh | 0 | 0 |
| calls that produced no command | 24,530 (all `BarrierGroups`) | — |

The title records the whole frame — about 17.6 indexed draws, one compute
dispatch and one colour clear per frame — and the host received almost none of
it. The cause was a single refused bind:
`SetComputeRootDescriptorTable: the table could not be enumerated` (8,427
times), produced when a compute descriptor table's *first* slot is a legal null
descriptor. `MetalList::close` then abandoned the entire list, so every recorded
draw, pass and dispatch in it was discarded. `refused_submissions` stayed 0
because those lists were never sent at all.

The three sampled fragment textures are the offscreen scene render target plus
the two 4K swapchain surfaces; each is a host-side private `MTLTexture` with no
content transfer at registration, and object identity is healthy (one object per
handle, plus a distinct SRV view sharing the RTV's storage).

### 21.3 Waves 21A–21C

| task | status | commit | evidence |
|---|---|---|---|
| C21-HOST-GUARD-AUDIT | integrated | 49932320 | per-entry calls/forwarded/refused/dropped; `WriteToSubresource` wired to the resource table; 469 lib tests |
| C21-UPSTREAM-TEXTURE-PRODUCER-AUDIT | read-only | — | ranked file:line causes; identified the whole-list abandonment |
| C21-RASTERIZER-AND-SURFACE-FIX | integrated | abe4edf4 | GPU proof: back-facing 0 pixels, front-facing 4096/4096 exact; `cull=back/pipeline`; mixed-table test PASS |
| C21-XMEM-TEXTURE-UPLOAD-SEAM | integrated | a8768544 | exact-texel proof RGBA8/RGBA16F/BC1/BC3/3D/sub-origin; guest upload seam |
| orchestrator folds | integrated | e124f901, e5011ebd | census on the native present path; drops named by method |
| C21B-COMPUTE-TABLE-NULL-FIRST | integrated | ed512705 | leading-null table binds the live suffix; all-null binds null; no refusal |
| C21B-LIST-ABANDON-SCOPE | integrated | f6305d58 | a refused command drops itself, the list still submits; `commands_dropped` histogram |
| C21B-XMEM-CPU-TEXTURE | integrated | 9ce3e272 | `WriteToSubresource` writes the guest range and uploads once on first bind; 64/submission cap |
| C21B-DEPTH-DEFINEDNESS | integrated | 1d6ab8c6 | depth enable/write/func published; undefined depth `Load` → `Clear(1.0)`; GPU proof both directions |
| C21C-LIST-LEDGER-CAPACITY | integrated | 0b2d81fc | refused claims released, completed claims reclaimed at a bound, compute refusals classified |

### 21.4 Boot table (#38 → #39b → #40 → #41)

| metric | #38 | #39b (21A) | #40 (21B) | **#41 (21C)** |
|---|---:|---:|---:|---:|
| host frames | 16,747 | 16,696 | 4,219 | 16,779 |
| submissions ok / refused | 16,747 / 0 | 16,696 / 0 | 21,041 / 16,822 | 20,945 / 4,166 |
| `draws_encoded` | 142 | 139 | 151 | 142 |
| `draw_indexed_encoded` | 0 | 0 | 0 | 0 |
| `dispatches_encoded` | 0 | 0 | 0 | 0 |
| `compute_dispatches_attempted` | 0 | 0 | 1,024 | 4,166 |
| `compute_dispatches_refused` | 0 | 0 | 1,024 (unclassified) | 4,166 (`pipeline`) |
| `render_passes_encoded` | 144 | 141 | 153 | 144 |
| `clear_ops_encoded` | 0 | 0 | 0 | 0 |
| `rasterizer_applied` | 0 | 139 | 151 | **142** |
| `cull_none` / `cull_back` | 142 / 0 | 93 / 46 | 101 / 50 | 95 / 47 |
| winding cw / ccw | 142 / 0 | 0 / 139 | 0 / 151 | 0 / 142 |
| `depth_load_load` / `clear` | 48 / 0 | 47 / 0 | 50 / 1 | 47 / 1 |
| `depth_load_promoted_to_clear` | — | — | 1 | 1 |
| `pass_nonzero_after_draw` | 0 | 0 | 0 | 0 |
| sampled textures / zero | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| swapchain non-black / luma | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| uniform colour | black | black | black | black |
| host p50 / p95 ms | 0.004 / 0.013 | 0.004 / 0.013 | 0.004 / 0.013 | 0.004 / 0.012 |
| D3DMetal fallback / host D3D12 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

### 21.5 What changed in the renderer

- The rasterizer decision is live and sourced: `cull=back/pipeline`,
  `winding=counter_clockwise/pipeline`, 142 of 142 draws applied. The previous
  `cull=none/142` was Metal's default, not the title's state.
- The depth decision is published and defined: `depth_enable`, `depth_write`,
  `depth_func` and `depth_attachment` per traced draw, and a `Load` of a
  never-written depth attachment becomes `Clear(1.0)`, counted. The traced
  composition RT reports `depth_enable=false`, `depth_write=false`,
  `depth_func=always`, so z-fail is **excluded** as the cause of its zero bytes.
- CPU-written textures reach the host: `WriteToSubresource` writes the guest
  range at the console texel layout, and the first sampling bind uploads it once
  (64 uploads per submission, counted).
- A refused command no longer discards a frame: surviving commands are
  submitted, and drops are counted and named per entry point.
- `descriptor_table_kind_gpu::an_unrepresentable_mixed_table_is_inert_and_encodes`
  passes: the assertion was stale since 84446d93 (a texture-declared slot now
  carries the texture partition and names the buffer as residue, `partial`), and
  the test now registers the texture it samples.

### 21.6 Boot #40 → #41 and the next ceiling

Removing the whole-list abandonment exposed a second, pre-existing bound: the
host list ledger only released a claim on an `Ok` reply, so 1,024 refusals
exhausted its live window and every later frame was refused for capacity
(`refused_submissions=16,822`, `last_error="the list ledger refused a claim
(capacity)"`). C21C fixed the release condition, bounded retained identities and
evicts only completed ones. Boot #41 shows the intended result:
`refused_submissions 16,822 → 4,166`, exactly one per frame, and every one is
now classified:

```
compute_refusal_classes = {"pipeline": 4166}
compute_last_refusal_reason = "Metal execution failed: invalid argument:
                               command is not valid in a compute segment"
```

That is the Cycle 22 entry point: the host is now handed the frame and refuses
to encode it because a command that only a render encoder can issue is executed
inside a compute segment. The screen remains black and `rt_nonzero_bytes`
remains 0 because the passes that would write the offscreen scene RT live in
the submissions that still fail to execute.

## 22. Cycle 22 — the frame executes: 8,395 draws and 4,109 dispatches encoded, one root-constant slot left

### 22.1 Decisions

- **ADR-072** — Carry D3D12's two state machines independently through the host
  encoder plan: a compute segment is planned from only compute-domain and
  neutral commands, graphics state is replayed by the next render encoder and
  compute state by the next compute encoder, and an enhanced `BarrierGroup` is
  a named, counted no-op instead of a dropped call.
- **ADR-073** — Attribute every untagged v3 root argument to the state machine
  named by the most recent pipeline selection, apply a graphics root argument
  only in a render encoder and a compute root argument only in a compute
  encoder, publish the refused domain/slot/space/register in a bounded
  `root_refusal_census`, and replay a continuation sub-pass's body prefix while
  counting its load clears as pass-load clear ops.
- **ADR-074** — Replace the coarse compute refusal labels with one fixed
  seven-word vocabulary (`compute-root-signature`, `compute-root-argument`,
  `compute-binding`, `compute-pipeline`, `compute-shader`, `segment-domain`,
  `unknown`), publish `clear_ops_encoded`/`clear_ops_folded`/`clear_ops_pass_load`
  and `refused_indexed_draws`, and make the GPU proofs deterministic: per-case
  watchdog, host pages declared before the transport, explicit drain before
  unregistration, per-case trace reset and a work-detail-only trace mode that
  never arms the device tracer.
- **ADR-075** — The remaining refusal population is one exact render-root-signature
  defect, not a compute-segment or pipeline-class defect. It must be fixed in
  the translated render root signature; the write must not be suppressed.

### 22.2 What the census proved

The guest producer census at frame 4096, cumulative:

| guest command | #41 | #42 (22A) | #43 (22B) |
|---|---:|---:|---:|
| `DrawInstanced` | 12,286 | 12,286 | 12,286 |
| `DrawIndexedInstanced` | 72,054 | 72,002 | 72,100 |
| `Dispatch` | 4,048 | 4,043 | 4,049 |
| `ClearRenderTargetView` | 4,097 | 4,097 | 4,097 |
| `BarrierGroups` classified no-op | — (not classified) | 24,525 | 24,531 |
| calls dropped | 24,530 | **0** | **0** |
| calls refused | 0 | 0 | 0 |

The title records the same frame every cycle; what changed is that no call is
discarded on the guest side any more. The whole frame now reaches the host, and
the host encodes it until the render root signature refuses a root constant.

### 22.3 Waves 22A–22B

| task | status | commit | evidence |
|---|---|---|---|
| C22-GUEST-STREAM-HYGIENE | integrated | ea296367 | graphics and compute state no longer overwrite each other on the producer |
| C22-BARRIER-GROUPS-CENSUS | integrated | 4838eb64, 18a70fd0 | `barriers_noop_by_reason`; an unknown group kind stays a drop |
| C22-HOST-MIXED-SEGMENT-EXEC | integrated | da49f5a7 | one list: 2 dispatches, 1 indexed draw, 1 clear, 0 refusals, exact pixels `[196,0,128,255]` |
| C22-INDEXED-CLEAR-DISPATCH-TELEMETRY | integrated | b65dd95f, 30614bfb | refusal classes, `refused_indexed_draws`, indexed/dispatch/clear work rows |
| C22B-ROOT-DOMAIN | integrated | b3884865 | `root_arguments_are_applied_only_by_their_own_domain`: 0 refusals, 4096 exact pixels, 64 exact words; `indexed_clear_gpu` continuation case 5/5 |
| C22B-TRACE-ISOLATION | integrated | 56900862 | refusal vocabulary, clear accounting; `indexed_clear_gpu` deterministic (6 consecutive runs) |

### 22.4 Boot table (#41 → #42 → #43)

| metric | #41 | #42 (22A) | **#43 (22B)** |
|---|---:|---:|---:|
| host frames | 16,779 | 16,575 | 16,583 |
| submissions ok / refused | 16,779 / 4,166 | 16,575 / 4,065 | 16,583 / **4,071** |
| `draws_encoded` | 142 | 8,401 | **8,395** |
| `draw_indexed_encoded` | 0 | 0 | 0 |
| `dispatches_encoded` | 0 | 4,103 | **4,109** |
| `render_passes_encoded` | 144 | 4,338 | **4,326** |
| `clear_ops_encoded` | 0 | 0 | **86** (86 pass-load, 0 folded) |
| `refused_indexed_draws` | — | — | 73,180 |
| guest dropped | 24,530 | 0 | **0** |
| `frame_probe.non_black_pixels` | 0 | 0 | 0 |
| uniform colour | black | black | black |
| D3DMetal fallback / host D3D12 | 0 / 0 | 0 / 0 | 0 / 0 |
| host p50 / p95 ms | 0.004 / 0.012 | 0.004 / 0.011 | 0.004 / 0.012 |
| host FPS | 104,595 | 26,817 | 27,936 |

The host now encodes 8,395 draws, 4,109 dispatches and 4,326 render passes per
boot where Cycle 21 encoded 142, 0 and 144. The host-FPS fall from 104,595 to
27,936 is the cost of encoding the frame instead of discarding it — the host
loop re-encodes every received submission, so more work per submission is
strictly more host time; it is not a measured title frame-time regression.
Boot #43 still ends `status=FAIL` (`guest exit 143`, `guest exceeded the
launcher timeout`) because no composed frame reaches the swapchain: the pass
that would write the offscreen scene RT is in the refused submissions.

### 22.5 The one exact remaining refusal

All 4,071 remaining refusals — the ones that hold the 73,180 recorded indexed
draws — fail on one identical line, and only that line:

```
victory-metal-host: root argument refused domain=graphics slot=1 space=unknown
register=unknown reason=graphics root constants name no declared parameter in
the render root signature
```

The evidence is exhaustive rather than sampled: 4,071 of 4,071 `METAL_HOST_ERROR`
lines in the Boot #43 guest log carry that single reason; telemetry reports
`refused_submissions=4071`, `refusals_classified=4071`, `unnamed_refusals=0`, one
class key `{"compute-root-signature": 4071}` and `refused_indexed_draws=73,180`
against `draw_indexed_encoded=0`.

That class word is a mislabel worth naming: the diagnostic contains the words
"root signature", so `classify_compute_refusal` claims a *graphics* root-constant
refusal as `compute-root-signature`. The domain, slot and register are correct;
only the class word is wrong. It is recorded rather than papered over, because
the next cycle must read the domain from the diagnostic instead of the words in
it.

What the census rules out: this is no longer a segment-domain error (every
refusal names `domain=graphics`), no longer a dropped or abandoned list (guest drops 0,
`descriptor_table_stale_refusals=0`, `texture_registration_refusals=0`), no
longer an unclassified refusal (`unnamed_refusals=0`), and no longer a missing
pipeline (`host_pipeline_translations_ok=6`,
`refused=0`; 11 translated stages, 5 vertex / 5 pixel / 1 compute). Clears now
execute (`clear_ops_encoded=86`) and the trace shows them as pass-load actions,
so the black frame is not a missing clear either. The single cause left is that
the translated render root signature declares no parameter at graphics root
slot 1 while the title writes graphics root constants there.

### 22.6 Regression at `3b914409`

All 18 steps exit 0: Win64 `diag`; Win64 all-targets checks for `victory-metal`,
`victory-gpu`, `victory-hle`; `victory-metal --lib` 557/0/10; `mixed_segment_gpu`
2/0, `indexed_clear_gpu` 5/0, `fragment_table_binding_gpu` 2/0,
`compute_threadgroup_prod_gpu` 2/0, `draw_trace_gpu` 1/0/5,
`descriptor_table_plan_gpu` 2/0, `srv_texture_table_gpu` 7/0; `victory-shader`
263/0/3; `victory-gpu --lib` 498/0/1; `victory` bin 18/0/0; Wine `victory-hle`
199/0/1; `git diff --check` clean; `aaa-preboot-gate.sh --runs 2` PASS both runs
with checksum `11527919792119713699`, p50/p95/p99 0.768/0.957/1.039 and
0.705/0.776/0.838 ms, 1265.16 and 1397.37 FPS, fallback 0.

---

# Cycle 23 — the plan was never delivered

Tag `cycle-23`, head `9145583c` on `integrate/metal-arm64` (base `3620e78d`,
tag `cycle-22`). Cycles 22 and 23 had both been reading a diagnostic that was
true but not causal: every submission logged `plan_present=false`, so the
graphics root-constant writes fell through to the legacy wire-slot lookup. The
guest was sending a plan the whole time.

### 23.1 The daemon dropped every root-argument plan

`DaemonExecutor` (`crates/victory-metal/src/bin/victory_metal_host.rs`) is the
only live host executor. It implemented `BatchExecutor::submit_v3` but not
`submit_v3_with_root_plan`, so the trait's default forwarded `submit_v3` and
discarded the guest's `VRAB` plan. `DirectMetalTransport` implemented the method
correctly; nothing reached it. Instrumented evidence is unambiguous: for the
same sequence the request decoder logged `section=11 plan_present=true`, and the
executor logged `plan_present=false` two lines later. Fixed by adding the
delegation through a shared `run_v3` that keeps the same accounting, window
present and counter publication (`c5926ace`, ADR-081). This is the same defect
class as the five missing delegations recorded in Cycle 05.

Boot #44 (wave 23A, plan still dropped) encoded 1,161 draws with 454 refusals
and still 0 indexed draws — the plan was never part of that boot's execution.

### 23.2 With the plan delivered, the plan itself was wrong

Boot #44b (`c5926ace`) surfaced two new named refusals and no draws:

- 584 × `descriptor table set names a table the bound pipeline does not
  declare`. The guest recorded a descriptor table's *base descriptor register*
  as its identity; the translated root-parameter map keys a table (and a root
  view) by the title root-parameter index. Root views already did this; tables
  did not (`c80f08e7`, ADR-082).
- 49 × `graphics root argument names a parameter the render signature does not
  declare` at `(space 1, register 0)`.

A plan is advisory with respect to the bound signature: it is recorded per
list, one identity per wire slot, while a list can select several pipelines, and
the translator lowers tables and some views to heap/memory access rather than
declaring them. Refusing the submission on a plan miss aborted whole passes.
Wave 23B therefore routes a missing identity — and a kind mismatch — through the
existing deterministic, kind-gated root ladder and counts the reroute
(`plan_fallbacks`), refusing only when no parameter of the command's kind exists
(`393e1af2`, `9145583c`, ADR-083).

### 23.3 Boot table (#43 → #44 → #44b → #45 → #45b)

`#43` ran the 150 s boot; every later boot is 28–30 s, so absolute frame and
submission counts are not directly comparable.

| metric | #43 (22) | #44 (23A) | #44b (+plan) | #45 (23B) | **#45b** |
|---|---:|---:|---:|---:|---:|
| frames | 16,583 | 2,114 | 2,407 | 2,346 | 2,401 |
| submissions | 20,654 | 2,568 | 3,040 | 2,965 | 2,988 |
| refused | 4,071 | 454 | 633 | 619 | **587** |
| `draws_encoded` | 8,395 | 1,161 | 0 | 53 | **1,232** |
| `draw_indexed_encoded` | 0 | 0 | 0 | 0 | 0 |
| `dispatches_encoded` | 4,109 | 490 | 0 | 567 | 574 |
| `render_passes_encoded` | 4,326 | 709 | 50 | 622 | 695 |
| `clear_ops_encoded` | 86 | 86 | 1 | 2 | 37 |
| `abi_bound_parameters` | 8,563 | 1,329 | 0 | 53 | **1,302** |
| `plan_fallbacks` | — | — | — | 53 | 693 |
| `descriptor_table_stale_refusals` | 0 | 0 | 584 | 0 | **0** |
| probe `nonzero_bytes` | 0 | 0 | 0 | 16,384 | 16,384 |
| probe `uniform_color` | transparent_black | transparent_black | transparent_black | swatch_0d1a33 | swatch_0d1a33 |
| `non_black_pixels` / `rt_nonzero_bytes` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| host p50 / p95 ms | 0.004 / 0.012 | 0.005 / 0.016 | 0.005 / 0.014 | 0.005 / 0.013 | 0.005 / 0.013 |
| D3DMetal / host D3D12 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| launcher status | FAIL (timeout) | PASS presenting | PASS presenting | PASS presenting | PASS presenting |

The probe's `nonzero_bytes=16,384` with a uniform `swatch_0d1a33` is the first
non-transparent composed content any boot has reported: the swapchain is filled
with one dark colour instead of transparent black. It is **not** a rendered
scene and the counted non-black pixels are still 0.

### 23.4 Net effect, stated plainly

Refusals per submission did not improve materially (19.7% in #43, 19.6% in
#45b). The `draws_encoded` recovery in #45b is a recovery of the pre-plan legacy
ladder's work, not new coverage. What Cycle 23 actually established is causal
clarity: the plan now reaches the executor, its identities are correct for
tables, a plan miss no longer aborts a pass, and the refusal taxonomy names the
domain it came from (`graphics-root-signature`, `graphics-root-argument` instead
of `compute-root-signature` for a render failure).

`clear_ops_encoded` dropped from 86 to 37 because fewer submissions now reach
the pass encoder: 90% of the 30 s boot's submits are still refused.

### 23.5 The remaining blocker, exactly

539 of the 587 refusals are `graphics root constants plan names a non-constant
root argument`, and 48 are `descriptor table plan names a non-table root
argument`. Both are commands whose recorded wire-slot identity is another kind
while the bound render signature declares **no parameter of the command's kind**
— for the constants case, no `USER_DATA_SPACE` block at all. The title's words
have nowhere to land in that translated shader. The honest next step is a named,
counted **inert acceptance** for that case, proven against the translated
signature's declared word range, exactly as tables already are — never a silent
drop. 9,624 indexed draws sit behind those 539 submissions.

### 23.6 Regression at `9145583c`

21/21 steps exit 0 (`victory-metal --lib` never wrapped in the GPU lock):
`victory-metal --lib` **590/0/10**; `root_constants_gpu` 2/0,
`fragment_table_binding_gpu` 2/0, `compute_threadgroup_prod_gpu` 2/0,
`draw_trace_gpu` 1/0/5, `descriptor_table_plan_gpu` 2/0, `srv_texture_table_gpu`
7/0, `mixed_segment_gpu` 2/0, `indexed_clear_gpu` 5/0; `victory-shader`
**260/0/2**; `victory-gpu --lib` 499/0/1 and `root_argument_plan` 11/0;
`victory` bin 20/0; Wine `victory-hle` **198/0/1** plus 3 ancillary binaries
(1/0, 1/0, 1 ignored); Win64 `diag` plus all-targets
checks for `victory-metal`, `victory-gpu`, `victory-hle`; launcher hygiene
self-test; `git diff --check` clean. `aaa-preboot-gate.sh --runs 2`: PASS both,
checksum `11527919792119713699` identical, p50/p95/p99 0.720/0.801/0.876 and
0.720/0.809/0.859 ms, 1371.32 and 1368.55 FPS, fallback 0.

`descriptor_table_kind_gpu` — recorded as a pre-existing failure in Cycles 21
and 22 — now passes 6/6; the mixed-table inert acceptance no longer returns
`UnknownHandle`.

`vrab_host_binding_gpu`'s two `#[ignore]` proofs were run once by hand: the
graphics proof passes; `translated_compute_reads_user_data_and_memory_space`
fails (0.0 instead of 10.0) **at base `3620e78d` as well** when the x86_64
converter worker exists, so it is a pre-existing host plan-path defect, not a
Cycle 23 regression. It is not part of the gated suite.

### 23.7 Hygiene

SSD free 119 GB; zero `victory-title.*`, `victory-aaa-gate.*` and
`victory-aaa-pool.*` directories; no surviving host, converter, wine or guest
process; GPU lock free; every worker `target/` pruned. The gate harness invokes
the launcher with `--keep` and never removes its own `mktemp` directories, so a
`--runs 2` gate leaves a ~800 MB session behind; the orchestrator pruned it and
this is a Cycle 24 hygiene item for `aaa-preboot-gate.sh`.

---

# Cycle 24 — the two refusal classes no shader can read

Tag `cycle-24`, head `67542e72` on `integrate/metal-arm64` (base `8ed803a3`,
tag `cycle-23`). Cycle 23 ended with 587 refused submissions holding 9,624
indexed draws: 539 were *graphics root constants plan names a non-constant root
argument* and 48 were *descriptor table plan names a non-table root argument*.
Both are the same defect: a per-list plan records one identity per wire slot for
the whole list, so a slot written as one kind under one pipeline is replayed
against a pipeline whose translated signature declares **no parameter of that
kind at all**. Refusing those submissions aborts every draw behind them, while
no shader of the bound pipeline can read the write.

This cycle also had a lawful-input gate that no code change can clear (24.7),
so all Cycle 24 engineering is proven by clean-room suite, synthetic hardware
proofs and the pre-boot gate. No external binary was executed.

### 24.1 Inert acceptance, fail-closed (ADR-084, ADR-085)

`DirectMetalTransport` gained one gate,
`declared_root_kind_count(abi, kind)`: distinct `(space, register, kind)`
identities counted across the authoritative root-parameter map **and** every
stage layout. It is the only condition under which a write is accepted inertly.

* `SetRootConstants`, graphics and compute arms: when the bound pipeline's
  translated signature declares zero `Constants` parameters, the write is
  accepted, counted in `inert_undeclared_constants`, and a bounded stderr line
  says `root argument accepted inertly ... declared=0` — deliberately distinct
  from the refusal vocabulary. `abi_refusals` does not move and the following
  `Draw`/`DrawIndexed`/`Dispatch` encodes.
* A signature that declares one or more `Constants` parameters keeps the old
  path unchanged: resolution, the named refusal, the overrun refusal and
  `abi_refusals` all still apply. A shader that can read the block is never
  starved by this change.
* `SetDescriptorTable` with a non-table plan entry now runs the deterministic
  `descriptor_table_ladder` instead of refusing immediately: `Declared(slot)`
  binds and counts `plan_fallbacks` (the Cycle 23 `9145583c` precedent),
  `NoTable` is the named inert acceptance
  `inert_undeclared_table_kind` with census `outcome: "inert"`, and
  `Ambiguous`/`Missing` still refuse by name and count an ABI refusal.
* Root views were left untouched: the census contains no view-refusal class and
  no symmetric unreachable case was found, so the conditional scope did not
  apply.

Safety is a declaration-set argument, not an intent argument: a pipeline
registers exactly the translated signature it binds against, so zero
declarations of a kind means no stage of that pipeline has an address to read.
The residual risk is a pipeline registered with an empty ABI while its shader
really reads constants; that case is now a counted acceptance rather than a
refusal, and a nonzero `inert_undeclared_constants` on a pipeline expected to
declare constants is a defect signal.

### 24.2 Telemetry that can answer the next boot

`telemetry.json` now publishes `inert_undeclared_constants`,
`inert_undeclared_table_kind` beside `plan_fallbacks`, through the host `Stats`
snapshot path, and mirrors them in the `ipc_host` aggregate. A flat
`render_output` object repeats `draws_encoded`, `draw_indexed_encoded`,
`rt_nonzero_bytes`, `sampled_textures_zero`, `unique_luma_buckets`,
`frame_crc` without removing or renaming any existing key. `frame_crc` is
published as a decimal integer so the value survives JSON without a precision
loss.

`VICTORY_METAL_DRAW_TRACE=1` gains a bounded `indexed_probe`: the pass RT shape,
and for the first eight real indexed draws the pipeline, index count/format/
stride, first index and base vertex, the resolved vertex and index allocation
(id, offset, length, stride), a 256-byte nonzero probe of each, booleans
`vertex_bytes_nonzero` / `index_bytes_nonzero`, and a fixed-vocabulary
`zero_source` (`none`, `zero_vertices`, `zero_indices`, `no_rt`, `unknown`).
That turns "the frame is still uniform" into one named cause instead of a
bisect.

### 24.3 The gate stopped leaking a session per run

`aaa-preboot-gate.sh` invokes the launcher with `--keep` so it can copy
`report.txt`, `frames.csv` and `pipelines/` out, and never removed the session it
had thus preserved: about 800 MB per `--runs 2`. The gate now records every
session it caused to be kept, copies the artifacts into `--out`, and removes
exactly those recorded paths after reaping, before work removal. Removal is
bounded by four checks (absolute, non-empty, `victory-title.*` basename,
canonical direct child of `$TMPDIR`, not `--out`); a copy failure is now a loud
exit 3. `--keep-artifacts` (alias `--keep`) preserves the sessions and prints
their paths. Verdict, checksum, lock restore, process hygiene and exit codes are
unchanged.

### 24.4 The last known hardware failure was the proof, not the host

`vrab_host_binding_gpu::translated_compute_reads_user_data_and_memory_space`
asserted 10.0 and measured 0.0 at three bases. The host line on the failing run
said `plan_present=false plan_entries=0`. The proof submitted **without** the
root-argument plan the production guest sends, so the plan-less lookup resolved
wire slot 1 (the UAV) by translated *register* and bound the memory-space SRV
`s2r1` instead; the shader wrote 10.0 into an unbound UAV address. The proof now
builds the versioned `VRAB` plan from the same authoritative map the pipeline is
registered with and submits it: compute 10.0 from `USER_DATA` + `MEMORY_SPACE`
with the `(1,8)` default counted, graphics still 4 exact pixels, 2/2 ignored
proofs pass in 0.35 s. It also asserts the converter's declared
`(space, register, size)` order so a silent misregistration fails loudly.

Two production findings are recorded and **not** landed in this cycle, because
they change plan-less binding semantics for every guest and need a boot to
validate: (1) `resolve_wire_root_argument` searches by `register == wire_slot`
before the flattened slot, so a plan-less view whose register differs from its
root-parameter index binds the wrong buffer with no refusal and no counter;
(2) `unique_declared_root_kind` also applies to `Constants`, so a constants write
at an undeclared slot is silently bound to the signature's only constants block.
Both are candidates for the adaptive wave; the inert acceptance added here is
the counted, honest alternative to (2) only when the signature declares nothing.

### 24.5 Regression at `67542e72`

30/30 steps exit 0 (`victory-metal --lib` never wrapped in the GPU lock):
Win64 `diag` build; Win64 all-targets checks for `victory-metal`, `victory-gpu`
(diagnostics), `victory-hle`; Win64 and local x86_64 `victory-irconverter`;
ARM64 `victory_metal_host`; `victory-metal` ARM64 all-targets;
`victory-metal --lib` **594/0/10**; `victory-shader` **260/0/2** plus 3
integration; `victory-gpu --lib` **499/0/1** and `root_argument_plan` 11/0;
`victory` bin 20/0; Wine `victory-hle` **198/0/1** plus ancillary binaries
(1/0, 1/0, 1 ignored); hardware: `root_constants_gpu` 5/0 (3 new paired cases),
`fragment_table_binding_gpu` 2/0, `compute_threadgroup_prod_gpu` 2/0,
`draw_trace_gpu` 1/0/5, `descriptor_table_plan_gpu` 2/0,
`srv_texture_table_gpu` 7/0, `mixed_segment_gpu` 2/0, `indexed_clear_gpu` 5/0,
`descriptor_table_kind_gpu` 6/0, `descriptor_table_pipeline2_gpu` 1/0,
`vrab_host_binding_gpu` 2/0 (both ignored proofs executed); launcher hygiene
self-test PASS; `git diff --check` clean.

A measurement-integrity note for future cycles: `descriptor_table_kind_gpu`
acquires `/tmp/victory-gpu.lock` itself. Wrapping it in the external
`gpu-lock` makes each of its six cases wait 300 s for its own lock and take the
PARTIAL skip path — the first Cycle 24 pass reported "6 passed in 1803.81 s"
without executing a single proof. Run unlocked (it self-serialises) and assert
no `PARTIAL: another GPU run holds` line; the honest numbers are 6 passed in
0.52 s.

### 24.6 Gate

`aaa-preboot-gate.sh --runs 2 --out ../.swarm/logs/c24-gate-out`: PASS both
runs, checksum `11527919792119713699` identical to Cycles 21–23, p50/p95/p99
`0.726/0.812/0.834` and `0.712/0.806/0.850` ms, 1360.75 and 1385.18 FPS, blend
and texture-table probes exact, fallback 0, session leftovers 0. Run 2's
launcher swept run 1's session (`session_sweep removed=1`) and the trap removed
run 2's, so the recorded cleanup count is 1 with 0 leftovers.

### 24.7 The boot gate is blocked on lawful input, not on code

Boot #46/#47 were **not** executed. Cycle 23 closed with an open human gate on
the local title package's provenance, and the Boot #45b launcher log names the
guest's virtual drive root as a scene release. Under `AGENTS.md` that is not an
authorized test asset, so ADR-086 stands: no code change in Cycle 24 can clear
that gate, and the honest outcome is an unmeasured boot. The wave delivered
every instrument the next boot needs (`inert_undeclared_constants`,
`inert_undeclared_table_kind`, `plan_fallbacks`, `render_output`,
`indexed_probe`) and the boot remains a single human-authorized action.

### 24.8 Hygiene

SSD free 120 GB; zero `victory-title.*`, `victory-aaa-*` and test scratch
entries under `$TMPDIR` (1,565 host-stage, pool/stdout fixture and indexed
scratch entries, 6.6 MB, were pruned; the tests still create them per PID and
should move to guarded temporary directories, a Cycle 25 hygiene item); no
surviving host, converter, Wine or guest process; GPU lock free; every Wave 24A
worker `target/` pruned. Frozen state: `integrate/metal-arm64` at `67542e72`,
tag `cycle-24` annotated.

# Cycle 25 — the last refusal class, and what a uniform frame is made of

Tag `cycle-25`, base `a66e1fc4` (tag `cycle-24`). Cycle 24 published the
instruments and could not boot. Cycle 25 booted first, and the boot decided the
wave: one refusal class accounted for every refused submission, and the fix for
it raised `draw_indexed_encoded` from 0 to 8,470 while the presented surface
stayed uniformly transparent black. That contrast is the cycle's result.

### 25.1 Boot #46: one class, and the indexed data was never empty

Boot #46 on `a66e1fc4` (presenting, 30 s window, frame probe + draw trace + state
trace): 2,435 frames, 2,967 submissions, **532 refused**, all 532 classified
`graphics-root-argument`, `refusals_classified = 532`, `unnamed_refusals = 0`.
`plan_fallbacks = 794`, `descriptor_table_inert_acceptances = 1707`,
`inert_undeclared_constants = 0`, `inert_undeclared_table_kind = 50`.
`draws_encoded = 1,326`, **`draw_indexed_encoded = 0`**, 9,468 indexed draws held
in refused submissions, 569 dispatches and 796 passes encoded.

Two measurements mattered more than the counts. The bounded stderr identity was
always the same one: `domain=graphics slot=1 space=1 register=1
reason=graphics root constants plan names a non-constant root argument`. And the
new Cycle 24 trace showed the indexed work had real data:
`draw_trace_indexed ordinal=1 … index_count=30 … index_format=u16 pipeline=5
vertex_bytes_nonzero=true index_bytes_nonzero=true`. The uniform frame was not a
missing vertex or index upload. It was a root-argument resolution that refused
the whole submission before its draws could encode.

### 25.2 The inert gate counted the wrong declaration set (ADR-090)

`accept_inert_undeclared_constants` (Cycle 24, ADR-084) refused to accept when
`declared_root_kind_count(abi, Constants) != 0`, and that count unions the
authoritative root-parameter map with the stage layouts. The translator emits a
`Constants` parameter for a stage whenever the stage uses *any* user-data dword,
and user data also carries root-descriptor metadata. So a pipeline with a root
descriptor and no title constants block has a map-only `Constants` identity: the
gate saw 1 and kept refusing, while the layouts-only ladder
(`unique_declared_root_kind`) saw 0 and could not resolve the write either — the
named refusal.

Cycle 25 gates on `bindable_root_kind_count`, the distinct
`(space, register, kind)` identities in the **stage layouts** only — exactly the
declarations `abi_parameter_index` can place a `PendingAbiBinding::Constants`
into. A map-only identity receives no bytes and no shader can read it, so it
cannot make the write readable. A layout-declared block is unchanged: never
inert, resolution and overrun refusals intact, `abi_refusals` intact. The paired
M4 Max proofs are new cases in `root_constants_gpu` (map-only shape accepted,
inert +1, the following `DrawIndexed` writes exact nonzero pixels; a
layout-declared block keeps the fail-closed path and writes the shifted quad at
its exact pixels).

### 25.3 A census, not eight stderr lines (ADR-091)

`telemetry.json` publishes a bounded `root_argument_census` beside
`descriptor_table_refusal_census`: keys are
`(pipeline_id, domain, wire_slot, plan_kind, outcome, reason)` with the bound
pipeline's declared constants/views/tables, capped at 64 keys and 16 KiB with an
`omitted` counter, cumulative over the boot, fixed vocabulary only
(`root-constants`/`root-view`/`descriptor-table`/`sampler-table`,
`refused`/`inert`/`fallback`,
`no-declared-parameter`/`plan-identity-undeclared`/`plan-kind-mismatch`/
`declared-parameter-rejected`/`declared-size-overrun`). The indexed-draw trace
adds `plan_kind`, `root_command_kind`, `plan_match`, `declared_root_known` and
the three declared counts without removing a key. The device resolver records a
key at each refusal, inert acceptance and plan reroute.

### 25.4 Boot #47: refusals 0, 8,470 indexed draws, still uniform

| Boot | committed | refused | draws | draw_indexed | passes | plan_fallbacks | inert (const/table) |
|---|---|---|---|---|---|---|---|
| #45b | `7ffb133e`-base | 587 | 1,232 | 0 | 695 | 693 | 0 / — |
| #46 | `a66e1fc4` | 532 | 1,326 | 0 | 796 | 794 | 0 / 50 |
| #47 | `4d3c6b6b` | **0** | 1,693 | **8,470** | 1,695 | 1,693 | 952 / 51 |

Boot #47: 2,692 frames/submissions, `abi_refusals = 0`, `abi_bound_parameters =
11,291`, `descriptor_table_inert_acceptances = 10,009`, host
p50/p95/p99 `0.005/4.638/4.829` ms, 565 presented frames, `d3dmetal_loaded =
false`. The census attributes the clearances exactly: 952 inert at wire slot 1
with `declared_constants = 0` on pipelines 3, 5 and 6, and 1,693 fallbacks on the
root-view/descriptor-table plan entries.

And the frame is still uniformly transparent black: `non_black_pixels = 0`,
`unique_luma_buckets = 1`, `uniform_color = transparent_black`, `frame_crc = 0`,
`rt_nonzero_bytes = 0`, `rt_distinct_pixels = 1`. The trace now says why, and it
is not the draw path: all three sampled texture bindings are
`sampled_is_pass_target = 3`, `class_zero = 3` — every fragment texture a draw
samples is the pass's own render target and reads zero. `present_trace` agrees:
`composition_source = pass-target`, `surface_path_pass_target = 563`,
`surface_pass_targets_not_surface = 1`, `composition_copies = 0`,
`fallback_clear = 1`. The draws encode and write into an attachment whose only
readable source is itself.

### 25.5 Cycle 26 #1 blocker

Attribute and break that feedback loop: a fragment source that is the active
pass target must either be resolved to the last completed content (a copy or an
alias of the prior pass) or the pass must not sample its own store target.
`sampled_textures.class_zero = 3` of 3 and `composition_source = pass-target`
are the measured predicates; every material path currently samples zero, so a
correctly encoded 4K draw list can only produce a uniform frame.

### 25.6 Clean-room regression (31/31 steps, exit 0)

Win64 `diag`; Win64 all-targets `victory-metal`, `victory-gpu` (diag),
`victory-hle`; Win64 and local x86_64 `victory-irconverter`; ARM64 host bin and
all-targets; `victory-metal` **602/0/10**; `victory-shader` **260/0/2** (+3
integration); `victory-gpu --lib` **499/0/1** and `root_argument_plan` 11/0;
`victory` bin 20/0; Wine `victory-hle` **198/0/1**; `git diff --check` clean.
Hardware re-run serially on M4 Max: `root_constants_gpu` **6/0** (including the
two new cycle proofs), `draw_trace_gpu` 1/0/5, `vrab_host_binding_gpu` 2/0 with
both `VRAB` proof lines present. `descriptor_table_kind_gpu` was again run
**without** an outer lock (ADR-089): 6 real proofs, no `PARTIAL` line, no
multi-hundred-second wait.

### 25.7 Gate

`aaa-preboot-gate.sh --runs 2 --out ../.swarm/logs/c25-gate-out`: PASS both,
checksum `11527919792119713699` (unchanged since Cycle 21), p50/p95/p99
`0.762/0.953/1.020` and `0.768/0.889/0.974` ms, 1282.00 / 1277.08 FPS, zero
session leftovers and zero gate temp directories.

### 25.8 Hygiene

SSD free 119 GB; zero `victory-title.*` entries after both boots; zero
`victory-aaa-*` gate temp dirs; zero surviving host/converter/Wine/guest
processes; GPU lock free; both Wave 25A worker `target/` directories pruned;
worktree clean; annotated local tag `cycle-25` on `integrate/metal-arm64`; no
pushes. Boots used the existing human-authorized local launcher configuration
(ADR-086 superseded by explicit human re-authorization); no external asset was
added, and this record names no proprietary binary, package or path.

# Cycle 26 — the draws do not rasterize: identity aliases, per-pipeline RT truth, and a measured dead end

Tag `cycle-26`, base `1c24987c` (tag `cycle-25`). Cycle 25 removed the last
refusal class and took `draw_indexed_encoded` from 0 to 8,470 while the presented
surface stayed uniformly transparent black. Cycle 26 asked the two questions that
frame left open: why the composition samples its own target, and why every
encoded draw leaves the target at zero. Two waves and two clean-room boots later
the second question has a measured answer, and it is not the expected one.

### 26.1 Boot #48: the snapshot never fired

Wave 26A's snapshot fix (`6c70dffc`) detects a vertex/fragment SRV that aliases an
active colour or depth attachment immediately before the encoder opens, blits the
attachment into a bounded cached scratch texture (8 shapes, LRU, 256 MiB) and
binds the snapshot instead. On M4 Max its proof writes `[32,64,96,255]`, reads the
transformed `[64,128,192,255]`, and fails without the change at pixel 131,328 with
`[128,255,255,255]` — the undefined live read.

Boot #48 (`4a1712be` + wiring `3d58b1cf`) presented 543 frames with 0 refused
submissions, 1,627 draws, 8,202 indexed draws, 495 dispatches and 1,629 passes.
`pass_target_snapshots = 0`, `pass_target_snapshot_skips = 0`,
`sampled_is_pass_target = 3 / 3`, `surface_path_pass_target = 541`,
`descriptor_table_inert_acceptances = 9,687`, `unique_luma_buckets = 1`,
`frame_crc = 0`.

The reason the detector matched nothing is measured, not inferred:
`present_trace.texture_objects_per_descriptor = [{objects: 2}, {objects: 1}]` and
`surface_pass_target_same_descriptor_other_object = 1`. One 3840×2160
`rgba8unorm` descriptor is wrapped by two `MTLTexture` objects, and a pointer
comparison cannot see that alias.

Boot #48 also closed the copy question with numbers. The guest command census over
13,181 recorded commands reports `copy_tex_calls = 0`, `copy_res_calls = 0`,
`copy_buf_calls = 0`, `write_subresource_calls = 0`, `guest_texture_uploads = 0`
and `xmem_tex_uploads = 0` with 3 refusals. Nothing is silently dropped on the
copy seam: the guest never issues a copy in a whole boot.

### 26.2 The 10,009 inert tables are not dropped inputs (ADR-094)

The read-only audit answers the Cycle 25 #2 lead with an invariant rather than an
opinion. A wire table can only bind to a root parameter of kind
`DescriptorTable`; the generator emits none (`root_signature.rs:458-527`) and the
converter reflection of pipelines 2/4/5/6 declares none, so `Ok(None)` is the
only reachable outcome and the shader cannot address those tables. Per pipeline:
p2 542 inert at `no-declared-table`, p4 1,026 across its compute arm, p5 2,
p6 8,468. Nothing from wrong space, wrong register, vertex/fragment visibility, a
missing `MEMORY_SPACE` table or mixed kinds.

Two adjacent facts stay open. p3's 564 tables are not inert: the plan reroutes
them and ADR-066 adopts the 24-byte descriptor array into the pipeline's single
reflected descriptor-array field, whose kind the converter guessed as `Sampler`.
If that field is a real sampler array, p3's sampler slot receives resource
descriptors — a type confusion, not a drop. And 9,034 draws declare no fragment
texture source at all, which is a translation/reflection question upstream of
`device.rs`; declaring tables would change the shader ABI for every pipeline and
is explicitly not the fix.

### 26.3 Wave 26B: identity aliases below the pointer, and one dead end

`C26B-ALIAS-SNAPSHOT-BY-IDENTITY` (`57799170`) classifies an alias as `object`,
`allocation`, `descriptor+alloc` or `descriptor`, snapshots the attachment the
pass actually writes, and publishes the class. Its GPU proof uses one allocation
with two `MTLTexture` objects: filled `[32,64,96,255]`, doubled
`[64,128,192,255]`, unrelated control `[20,40,60,255]`,
`pass_target_snapshots = 1`, `pass_target_snapshot_bytes = 16,384`,
`reasons = [0,1,0,0]` (`allocation`). It also fixed a latent evidence bug:
`trace::last_target` was consumed during readback, which is why sampled offscreen
passes still reported `rt_known = false`.

`C26B-XMEM-UPLOAD-REFUSAL-ROOT` (`97fbb972`) named every guest texture-upload
refusal with a bounded fixed-word reason, lowered `CopyMemoryToMemoryX` to the same
range path `copy_buffer_region` uses, and counted the created-range refusal. The
three refused uploads of Boot #48 are zero in Boot #49.

`C26B-COMPOSITION-WRITER-ACCOUNTING` is **discarded, not delivered**. Its new GPU
case `a_self_sampled_composition_resolves_from_a_measured_offscreen_target` never
returns from `waitUntilCompleted`: three attempts, 12–19 minutes each at 100% CPU,
the command buffer never completing, and it blocked every peer GPU suite through
the exclusive lock. A present-path substitution that hangs the GPU cannot ship on
the strength of an unmeasured intent; the worktree is kept as the Cycle 27 lead.
ADR-096 records the rule.

### 26.4 Boot #49: the frame is drawn into the surface and the surface stays zero

Boot #49 (`c3cebca4`) presented 579 frames with 0 refusals, 1,735 draws, 8,858
indexed draws, 533 dispatches and 1,737 passes;
`descriptor_table_inert_acceptances = 10,457`, p50/p95/p99
`0.006 / 4.859 / 5.267` ms, 0 D3DMetal. Still `unique_luma_buckets = 1`,
`non_black_pixels = 0`, `frame_crc = 0`, `rt_nonzero_bytes = 0`.

What changed is that the frame is now attributable:

- `pass_classes`: pipeline 6 renders 495 passes / 9,846 draws into an
  **offscreen** attachment; pipeline 3 renders 578 passes / 578 draws into the
  **swapchain**; pipeline 2 splits 51 offscreen / 30 swapchain; pipeline 1 one
  pass; pipeline 5 two passes / 6 draws.
- `indexed_probe`: `rt_known = true`, `rt_width/height = 3840×2160`,
  `rt_format = rgba8unorm`, `rt_is_swapchain = true`,
  `rt_readback_available = true`, and `rt_nonzero_bytes_after_draw = 0` with
  `distinct_pixels_after_draw = 1` on all 16 rows. `zero_source = "none"`: the
  readback is available and the zero is not attributable to a clear or a load.
  The probe's RT fields follow the last sampled pass (the documented policy), so
  the probe's swapchain identity and the `pass_classes` attribution are read
  together, not interchangeably.
- `pipeline_census`: `rt_sampled = true` for pipelines 1, 2, 3, 5 and 6, and
  `rt_nonzero_bytes_max = 0` for every one of them (`distinct_pixels_max = 1`).
  These are per-pipeline samples of that pipeline's own first pass.
- `state_trace`: `pass_sampled_passes = 6`, `pass_nonzero_after_draw = 0`,
  `pass_corner_nonzero = 0`, `pass_centre_nonzero = 0`.

So the first sampled pass of every drawing pipeline — pipeline 6's 495 offscreen
passes and pipeline 3's swapchain passes included — reads all-zero immediately
after its draws. The indexed draws carry non-zero vertex and index windows
(`vb_nonzero_bytes` 180–228 of 256 probed, `ib_nonzero_bytes` 123–222), a
full-screen viewport and scissor, triangle topology, depth testing disabled
(`depth_enable = 0`, `depth_func = always`) and full blend write masks where
blending is baked.

The conclusion the cycle can defend is narrow: the encoded command stream is
complete and the draw path executes, but these draws produce no fragments. The
next measurement must be the vertex stage itself — the position attribute, the
stride/step and the viewport transform of the geometry pipeline — not another
pass or present hypothesis.

### 26.5 Cycle 26 regression

`victory-metal` **615/0/10** (13 new across the two waves), `victory-shader`
**263/0/3**, `victory-gpu --lib` **509/0/1** plus `root_argument_plan` 11/0,
`victory` bin 20/0, Wine `victory-hle` **201/0/2**, Win64 `diag` build and Win64
all-target checks for `victory-metal`, `victory-gpu` (diag) and `victory-hle`,
both converters, ARM64 host and all-target check, `git diff --check` clean.
Hardware, serialized on M4 Max, no outer lock on the self-locking suites: the two
new proofs (`self_sample_alias_gpu`, `offscreen_rt_probe_gpu`) plus
`self_sample_gpu`, `root_constants_gpu`, `draw_trace_gpu`,
`descriptor_table_kind_gpu` and both `vrab` proofs, with zero `PARTIAL` lock
skips; 38/38 steps exit 0. Gate PASS both runs, checksum
`11527919792119713699` unchanged since Cycle 21.

### 26.6 Cycle 27 blockers

1. **Vertex stage.** Decode the geometry pipeline's first vertices (numeric
   min/max only), the vertex descriptor stride/step/slot and the viewport
   transform, then prove one triangle taken from the guest's own vertex buffer
   reaches a fresh 4K target with exact pixels.
2. **Composition resolution needs a design that cannot hang.** The discarded
   worktree shows the intended accounting and substitution; the deadlock is
   attributed to that path and must be reproduced in isolation first.
3. **p3's 564 ADR-066 adoptions** into a field the converter typed `Sampler`.
4. **30 refused xmem ranges / 336.5 MB** need a sharing decision for fragmented
   and backend-committed memory.
5. **9,034 draws with no declared fragment texture source** — a translator
   question, not a binding one.

### 26.7 Hygiene

SSD free 119 GB; zero `victory-title.*` and `victory-aaa-*` entries; zero
surviving host, converter, Wine or guest processes; GPU lock free; every Wave 26A
and 26B worker `target/` pruned; worktree clean; annotated local tag `cycle-26` on
`integrate/metal-arm64`; no pushes. Boots used the existing human-authorized local
launcher configuration; no external asset was added, and this record names no
proprietary binary, package or path.

# Cycle 27 — the counter arms every draw and reads zero: the defect is in the vertex stage

Tag `cycle-27`, base `6e369ecd` (tag `cycle-26`). Cycle 26 left one measured
question: the frame is drawn into the surface and the surface stays zero. Cycle 27
had to separate "no fragment rasterized" from "fragments rasterized and wrote
zero", and it did — by arming the hardware visibility counter on every indexed
draw. The cycle also removed a use-after-free that was hiding in the traced wait
path and that hung two GPU suites at 100 % CPU.

### 27.1 What the cycle had to settle

Cycle 26 left exactly two explanations for a frame that is one uniform colour
while 8,858 indexed draws encode: no fragment is rasterized, or fragments are
rasterized and write zero. Every pass- and present-level counter had been read
already; the only untried measurement was the hardware's own rasterization count.

### 27.2 The counter, and three boots to make it honest

`MTLVisibilityResultModeCounting` reports the samples that pass depth, stencil,
culling and clipping for one draw. Attaching it was not enough: two boots
reported zero *without measuring anything*, and both defects were found by
reading the boot's own numbers.

| Boot | head | presented | draws | indexed | dispatches | armed draws | samples | rt_nonzero | buckets | crc |
|---|---|---|---|---|---|---|---|---|---|---|
| #49 | `6e369ecd` | 579 | 1,735 | 8,858 | 533 | — | — | 0 | 1 | 0 |
| #50 | `08c3614d` | 583 | 1,747 | 8,840 | 533 | 0 | — | 0 | 1 | 0 |
| #51 | `ddff9fd3` | 550 | 1,648 | 8,254 | 501 | 0 | — | 0 | 1 | 0 |
| #52 | `5fa73426` | 587 | 1,759 | 8,940 | 537 | 8,940 | 0 | 0 | 1 | 0 |

Boot #50 armed nothing because the probe budget was spent on the first pass
whose target the draw tracer sampled, and that pass encodes only a non-indexed
`Draw` (ADR-099). Boot #51 still armed nothing because the tracer samples one
submission and the probe was gated on that same decision. Boot #52 arms every
indexed draw of every traced pass and reads the counters from the command
buffer's completion handler, so no submission pays a synchronous wait (ADR-103).
Its counters are real: 8,938 in pipeline 6 and 2 in pipeline 5 — 8,940 in total,
each read after completion.

### 27.3 The verdict

**No fragment is rasterized.** 8,938 armed indexed draws in pipeline 6 and both
in pipeline 5 report zero samples passing depth/stencil/cull/clip. The competing
explanations are measured away in the same boot: cull mode is `none`, the bound
root buffer view holds 1,045–1,115 non-zero bytes *at the view's own offset*
(the earlier zero was a probe that read the allocation's first bytes), vertex and
index buffers are non-zero, viewport and scissor are the full 3840×2160, and no
submission is refused (ADR-101). The frame is still `non_black_pixels = 0`,
`unique_luma_buckets = 1`, `frame_crc = 0`. ADR-098 records the withdrawn
culling-inversion hypothesis: `cull_mode` is `none` on p2/p3/p5/p6, so winding
cannot be the cause.

The one measured defect on the pre-raster path is the vertex input contract:
the installed `MTLVertexDescriptor` declares **stride 24** while every one of
those draws streams **stride 16**, and pipelines 5 and 6 declare no
position-capable attribute at all (`uchar_norm4, uchar_norm4, float2`). Every
indexed draw in the boot carries that contradiction (`stride_mismatch_draws =
8,938`). A vertex program cannot produce clip-space geometry from that binding,
which is exactly what a zero sample count means (ADR-102).

### 27.4 What the cycle added

- `macos/draw_probe.rs`: a bounded, asset-free numeric contract (visibility,
  vertex-descriptor summary, decoded extent, index range, root-view bytes, draw
  state), seeded before the wave so two workers could compile against it
  independently (ADR-097).
- The visibility probe itself, with one armed counter per committed command
  buffer and a completion-handler readback, plus a per-draw count.
- `vertex_input_refusal` / `check_bound_strides` / `argument_buffer_slot_collision`
  in `vertex_layout.rs`, and the argument-buffer index-2 collision proof: the
  converter's top-level argument buffer occupies vertex slot 2, so a guest stream
  bound there is overwritten. Fail-closed, not yet wired into the draw path.
- A vertex-input-contract audit with the converter, a three-slot vertex-stage
  proof (3,600 of 4,096 fragments plus exact pixels, negative control 0), and an
  arm/read proof (4,096 for a covering draw, 0 for a culled one).
- The 30 refused xmem ranges explained: 17 are page-index gaps inside one share
  file (336.0 MB) and 13 are committed regions no section ever created (0.5 MB);
  neither is a size or table cap, and no live binding references them
  (`refused_ranges_referenced_by_live_binding = 0`).
- p3's adopted descriptor-array field is a **view** table, not a `Sampler`:
  the census's own mix key (`buffer+texture`, 578 sets) and the sampled 3840×2160
  target refute the sampler reading, and the field kind now comes from the
  declaration instead of a default (ADR-098 sequence).
- A root-view census that reads the range the view names, and the split refusal
  counters that name both xmem classes at their predicates.

### 27.5 The traced wait's use-after-free (ADR-104)

Two multi-pass GPU suites hung at 100 % CPU for 198 s and 502 s while the cycle
was measuring, and `vertex_stage_gpu` later hung for 499 s and was killed by a
step bound. A `sample` capture located the spin in
`DirectMetalTransport::commit_async`: `state.note_commit` moves the function's
only `ObjcObject` reference of the `MTLCommandBuffer` into `state.in_flight`, the
completion handler releases that reference as soon as the GPU finishes (a 64×64
traced pass completes in about 20 µs on this device), and the traced path then
called `waitUntilCompleted` on a deallocated command buffer whose condition
variable was already destroyed — `_pthread_cond_wait` then returned `EINVAL` in a
tight loop.

`commit_async` now takes its own retain before `commit` and drops it only after
the wait returns (ADR-104). Measured on Apple M4 Max: `vertex_stage_gpu` 5/5 and
`draw_probe_truth_gpu` 5/5, each run 0–4 s, against 499 s plus `SIGTERM` before
the change. The other `commit` + `waitUntilCompleted` sites wait through their own
owned `ObjcObject` and needed no change.

The intermediate variant that armed one counter per pass and merged both test
pipelines into a single submission was reverted: it was present during the 499 s
hang, so it does not fix the defect, and it removed the two-submission coverage
the suite had. Its patch is kept at
`../.swarm/logs/cycle27-discarded-multipass-visibility-experiment.patch`, and
ADR-103's "several counters per command buffer" clause is deferred to a scoped
task that lands with a test for that path. The implemented and tested contract is
one armed counter per submission.

### 27.6 Cycle 27 regression

`victory-metal` **653/0/10**, `victory-shader` **263/0/3**, `victory-gpu --lib`
**520/0/1** plus `root_argument_plan` 11/0, `victory` bin 20/0, Wine
`victory-hle` **205/0/2**, Win64 `diag` build and Win64 all-target checks for
`victory-metal`, `victory-gpu` (diag) and `victory-hle`, both converters, ARM64
host and all-target check, `git diff --check` clean. Hardware, serialized on
M4 Max with no outer lock on the self-locking suites: the previous proofs plus
`vertex_stage_gpu` (3,600/4,096 samples and exact pixels), `draw_probe_truth_gpu`
(armed 2, per-draw `[4096, 0]`, extents matched against a CPU expectation),
`vertex_input_contract_gpu` and `root_buffer_content_gpu`; zero `PARTIAL` lock
skips, **46/46 steps exit 0**. Gate PASS both runs, checksum
`11527919792119713699` unchanged since Cycle 21, p50/p95/p99
`0.733 / 0.831 / 0.844` ms (run 1) and `0.741 / 0.847 / 0.894` ms (run 2).

Every GPU suite now runs under a hard 60 s group kill and every other step under
900 s, so a hung test reports 124 instead of stalling the run or orphaning a
child. The runner also refuses to start a second concurrent instance: two
instances doubled every row of `c27-regression.tsv` during this cycle. Three
`not-vacuous` greps had been matching a literal dollar-`LOGS` path and could
never pass; they now read the real log and pass on measured output. A concurrent
process ran a further title boot (`#53`, log `.swarm/logs/cycle27-boot53.*`)
after this closeout began; it is excluded from this record's evidence because it
was neither requested nor verified here.

### 27.7 Cycle 28 blockers

1. **The vertex input contract.** Reconcile the descriptor's stride (24) with
   the stream's (16) and find where a position actually comes from for pipelines
   5 and 6, from the guest's own PSO declaration. Then wire the fail-closed
   refusal, or fix the side that is wrong, and expect `visibility_samples_passed`
   to become non-zero — that is the next gate.
2. **The argument-buffer index-2 collision.** Decide the vertex slot remap and
   carry it through the wire contract.
3. **The converter stall** (ADR-100) still has no attribution; a title that
   creates a pipeline during play is the common case.
4. **Composition resolution** stays unbuilt: the discarded Cycle 26 design still
   needs a non-hanging shape, and it only matters once fragments exist.
5. The 17 page-index-gap ranges need a multi-window binding decision, or an
   explicit statement that the draw path never touches them (today's counter
   says it does not).

### 27.8 Hygiene

SSD free 116 GB; zero `victory-title.*`, `victory-aaa-*` and
`victory-draw-probe-truth-*` entries; zero surviving host, converter, Wine or
guest processes; GPU lock free; every Wave 27A and 27B worker `target/` pruned;
worktree clean; annotated local tag `cycle-27` on `integrate/metal-arm64`; no
pushes. Boots used the existing human-authorized local launcher configuration; no
external asset was added, and this record names no proprietary binary, package or
path.

# Cycle 28 — the stride is the draw's, the signature is the program's, and every draw is counted

Cycle 27 closed with a single measured contradiction: 8,940 armed indexed draws,
0 visibility samples, and an installed vertex descriptor declaring stride 24
while every draw streamed stride 16. Cycle 28 removed the contradiction by
removing the guess, then measured what was left. The frame is still one uniform
colour, and the cycle's value is that the *reason* is now bounded to one term
with hardware proofs on either side of it.

## 28.1 What changed

**The stride belongs to the draw (ADR-106).** `VMVD` version 3 encodes every
guest-derived slot's stride as `0`, and `0` now means dynamic. The Metal
descriptor installs `MTLBufferLayoutStrideDynamic`; the draw binds with
`setVertexBuffer:offset:attributeStride:atIndex:` passing the wire
`IASetVertexBuffers` stride; and a draw-time guard proves
`offset + format.byte_size() <= bound stride` for every attribute of a dynamic
slot, refusing with `attribute-past-bound-stride` instead of fetching through the
next element. `p5`/`p6`'s contradiction cannot be expressed any more.

**The producer cannot poison a pipeline (ADR-106).** `guest_input_layout()` no
longer reads the process-global last-bound stride table, so a 24-byte
`IASetVertexBuffers` call can never be baked into a later 16-byte pipeline. The
DXGI→VMVD table was also re-keyed to the stock enum values (it had been shifted
across the small families: nine codes mapped to the wrong width or register
class) and unrepresentable vertex formats are now a named refusal
(`vertex-format-unsupported`) instead of a silent wrong mapping.

**The signature is compared, not assumed (ADR-108).** The host parses the vertex
stage's `ISG1` and compares it with the guest's declaration order per index. A
disagreement is refused before a handle exists (`stage-in-order-mismatch`,
`stage-in-format-mismatch`, `stage-in-component-mismatch`,
`stage-in-count-mismatch`), an exact match installs the guest descriptor, and the
verdict is published per pipeline.

**Every draw is counted (ADR-109).** Each `Draw`, `DrawIndexed`, instanced form
and rect-list expansion arms its own 8-byte slot in the submission's results
buffer, indexed or not. The rotating one-counter-per-submission experiment that
Cycle 28B used to reach the non-indexed draws lost per-draw truth and was
replaced by per-draw slots in the same cycle: a two-pass command list now
publishes two rows, `armed [4, 4]` over four submissions.

**The input assembler's defaults exist (ADR-110).** A vertex format that supplies
fewer components than the program reads is filled the way D3D does: `x/y/z = 0`,
`w = 1`. A two-component position now reaches clip space as `(x, y, 0, 1)`, and a
position channel with no source at all is refused as
`position-channel-unsourced` instead of storing `0.0`.

## 28.2 Boots

| Boot | armed (p1/p2/p3/p5/p6) | passed | effective stride | rt_nonzero_max | non_black | luma buckets | crc |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| #52 | —/—/—/2/8,938 | 0 | 24 (descriptor) vs 16 (wire) | 0 | 0 | 1 | 0 |
| #53 | —/—/—/2/8,488 | 0 | **16, dynamic** | 0 | 0 | 1 | 0 |
| #54 | 291/290/291/1/4,304 | 0 | 16, dynamic | 0 | 0 | 1 | 0 |
| #57 | 581/580/580/2/8,776 | 0 | 16, dynamic | 0 | 0 | 1 | 0 |

Boot #53 is the first boot whose descriptor stride is the draw's own: the probe
reports `effective_wire_stride = 16` with `dynamic_stride_active = true` for
`p5`/`p6`, and the guest's layout record confirms `formats [28, 28, 16]`,
`offsets [0, 4, 8]`, `packed_bytes 16`. Boot #54 armed the non-indexed pipelines
for the first time — Cycle 27's 8,940 armed draws were all indexed, and `p1`'s 587
vertexless and `p2`/`p3`'s 586 each had never been measured — and found them at
zero as well. Boot #57 arms every draw there is (`p6` 8,776 of 8,776) and still
reads zero. Ten thousand armed draws with three independent instruments (the
visibility counter, the per-axis RT readback and the per-pass state sample) agree
that no fragment exists.

## 28.3 The proofs

Every claim above is a measured line, not an inference; each suite runs alone on
the M4 Max under the PID-verified GPU lock with a hard 60 s group kill.

- **Dynamic stride**: one pipeline object, four submissions over a 64×64 RGBA8
  target — `visibility samples ["r0/s24/1024", "r0/s16/1024", "r1/s24/1024",
  "r1/s16/1024"]`, 1,024 of 4,096 pixels exactly red at both pitches, twice, 87 ms,
  0 fallbacks, 0 refusals.
- **Stage-in order**: one vertex function, both descriptors —
  `declaration_order=0 signature_order=1024 pixels`. Metal does not validate a
  descriptor's format against `stage_in`; only the coverage differs, which is why
  the refusal has to be the host's.
- **Vertexless path**: `covered=4096 of 4096 armed_samples=4096`, and a viewport
  the triangle cannot reach leaves exactly the clear colour.
- **Clip-space rehearsal**: `emitted=[28199,-3329,0,1] covered=0 degenerate=0` for
  the measured `p5`/`p6` attribute bytes under an identity clip mapping: the raw
  stream, passed through, is far outside NDC.
- **Input defaults**: `two_component=4096/4096 w_zero=0/4096
  w_stream=4096/4096`. `w = 0` alone reproduces a zero-coverage frame, and the
  fill alone restores full coverage.
- **Per-draw truth**: `per-draw visibility: rows=9 pass_draws=[2,2] nonindexed=1
  omitted=0`, plus `visibility_draws=2 per_draw=[4096,0]` on the Cycle 27
  fixture.

## 28.4 What the boots establish

Ruled out by measurement this cycle: a guessed or stale descriptor stride
(dynamic, 16); a declaration/signature order or format disagreement (4
registered, 0 refused, 4 `stage-in-match`); an empty or clamped viewport and
scissor (`[0,0,3840,2160]` both, on a 3,840×2,160 `rgba8unorm` target); an
arm-only-indexed measurement gap (every draw armed); and a host rasterization
defect (a converted pipeline covers exactly, vertexless or dynamic-stride).

What remains is one term with two candidate causes, and the boot cannot separate
them yet. The position element is the third attribute, a two-component
`R32G32_FLOAT` at offset 8, whose measured values are `±32765`: `0.4999` in 16.16
fixed point and `2.8e4` in NDC. If the program transforms it through the root
view it reads (declared views 1, bound at draw time) coverage follows; if it
passes it through, no scale exists to save it. The `w` fill landed and is
hardware-proven, but its effect on these programs is unproven: the provenance row
that would say which channels the program supplies cannot be re-derived from the
DXIL the host receives (measured: 0 of 4 pipelines), so it publishes nothing
(ADR-111).

## 28.5 Regression

`victory-metal` **693/0/10**, `victory-shader` **267/0/2** (plus 3/0/1),
`victory-gpu --lib` **527/0/1** and `root_argument_plan` 11/0, `victory` bin 20/0,
Wine `victory-hle` **203/0/1**, Win64 `diag` build and Win64 all-target checks for
`victory-metal`, `victory-gpu` (diag) and `victory-hle`, both converters, ARM64
host and all-target check, `git diff --check` clean. Hardware, serialized on
M4 Max, no outer lock on the self-locking suite: the previous proofs plus
`dynamic_stride_gpu`, `stage_in_signature_gpu`, `vertexless_fullscreen_gpu`,
`clip_space_rehearsal_gpu`, `input_defaults_gpu`, `draw_probe_truth_gpu` and
`vertex_stage_gpu`; zero `PARTIAL` lock skips, **56/56 steps exit 0**. Gate PASS
both runs, checksum `11527919792119713699` unchanged since Cycle 21,
p50/p95/p99 `0.763 / 0.892 / 0.966` ms and `0.742 / 0.849 / 0.924` ms.

Two suites still asserted Cycle 27 contracts that this cycle replaced on purpose
(a two-component attribute never published as an extent; a Draw-only pass never
armed). Both assertions were rewritten to the new measured contract rather than
deleted, and each was verified to fail if the new behaviour is removed. The
per-draw arming restoration is itself the record of a Cycle 28B design error: the
rotating counter reached the non-indexed draws but cost per-draw truth, and the
Cycle 27 proofs caught it.

## 28.6 Cycle 29 blockers

1. **Position provenance and the transform.** Carry the translated program's
   per-channel position provenance in the pipeline blob — it is already returned
   beside the translated shader — and publish it, then measure whether the
   geometry pipelines' `w` is `program`, `default` or `unsourced`. If `default`,
   the fill is the fix and the remaining question is the raw `±32765` range; if
   `program`, the next target is the root-view transform the vertex stage reads.
2. **The argument-buffer index-2 collision** (unchanged): decide the vertex slot
   remap and carry it through the wire contract. Cycle 28A narrowed it — `p5`/`p6`
   declare 0 tables and bind 0, so it is still unexercised.
3. **The converter stall** (ADR-100) still has no attribution.
4. **Composition resolution** stays unbuilt and still only matters once fragments
   exist.

## 28.7 Hygiene

SSD free 110 GB; zero `victory-title.*`, `victory-aaa-*` and rehearsal temp
entries; zero surviving host, converter, Wine or guest processes; GPU lock free;
every Wave 28A/28B/28C/28D worker `target/` pruned; worktree clean; annotated
local tag `cycle-28` on `integrate/metal-arm64`; no pushes. Boots used the
existing human-authorized local launcher configuration; no external asset was
added, and this record names no proprietary binary, package or path.

# Cycle 29 — the clip position's provenance, and eight links excluded

## 29.1 What the cycle set out to do

Cycle 28 ended with five drawing pipelines (`p1`, `p2`, `p3`, `p5`, `p6`) that
armed 10,519 draws and passed zero visibility samples, while every hand-written
and every synthetic fixture of this repository covered its target. The clip
position was the seam: whether each of its four channels is supplied by the
program, by the input assembler's fill, or by nothing at all was computed beside
the translation and then thrown away, and the host only ever receives DXIL.

Cycle 29 therefore had two jobs: carry that row inside the pipeline blob and
publish it, and then use it to convict or exonerate the clip position.

## 29.2 The carried provenance (`VMPP`, ADR-111)

`victory-shader` now returns the row from the *same* lowering that produced the
DXIL (`translate_with_row`), the shader cache stores it beside the translation so
a warm boot publishes what a cold one does, and registration appends an
11-byte `VMPP` tail after the guest's own input-layout chunk. The tail is enum
tags and booleans only: four channel tags, a written mask, whether `pos0` is
exported at all, and whether the vertex program reads a root CBV, title memory,
fetched attributes, or the vertex id. The host decodes it and publishes one row
per drawing pipeline; Boot #58 registered **5 of 5**.

The wire contract also exposed a defect the moment it was carried: the guest
layout scan stopped at the new tail but its only caller sliced to the end of the
blob, so four of five pipelines were refused as malformed and one draw reached
the GPU in 640 presented frames. That is ADR-113, and it was caught by the boot
rather than by a test, which is why the test now asserts the *slice*.

## 29.3 What Boot #58 measured

Every one of the five pipelines reports all four clip-position channels
`program`, `written_mask` 15, `pos0_exported` true, `any_unsourced` false — and
none of them reads a root CBV or title memory. `p1` reads only the vertex id;
`p2`/`p3` only fetched attributes; `p5`/`p6` both. The `w`-is-missing hypothesis
was therefore dead, and so was the root-view hypothesis that Cycle 28 left open.

## 29.4 The defect the provenance could not see

The recorder and the store are two passes. `note_position` records the identity
of the *value*, while the store loop only emits `storeOutput` for a channel that
falls inside an output element's columns. A console signature that declares three
columns for `SV_Position` while the export enables four therefore dropped `w`
silently, and the row still said `program`.

`translated_vs_e2e_gpu` reproduced it exactly on this host:

```text
e2e verdict: case=3 samples=8294400 pixels=8294400/8294400 first_failing_link=none
e2e verdict: case=4 samples=0 pixels=0/4096 first_failing_link=sv-position-w
```

Case 4 is four fetched position values emitted into a three-column row: **zero of
4,096 samples**, with cases 1 and 3 covering every pixel from the identical
geometry. DXIL declares `SV_Position` as a `float4` with mask `0xF` and D3D12
links a producer output to a consumer input by subset, so the element is now
widened to the export's columns before the stores are planned (ADR-114), and an
unwritten clip/cull distance element is omitted rather than declared. Case 4 now
covers 4,096 of 4,096.

## 29.5 What Boot #59 establishes

The live pipelines still pass zero samples, so the widened element was not their
first link. Boot #59 does, however, exclude the remaining rasterizer inputs by
measurement rather than by argument:

| link | measurement |
|---|---|
| pipeline/pass sample count and formats | `compatible` for all five (`1` sample, colour `70`, depth `260`/`0`) |
| stencil test | `stencil_enable=0`, `stencil_func=always`, write mask 0 |
| depth test | `depth_enable=false`, `depth_func=always` |
| viewport and scissor | `[0,0,3840,2160]` |
| topology | 11,210 of 11,210 draws triangles |
| target size | case 3 covers 8,294,400 of 8,294,400 pixels |
| clip distance | a declared-but-unwritten row still covered fully; now omitted |
| stride / format / order | `dynamic_stride_gpu`, `stage_in_signature_gpu` |
| root view, vertex and fragment stage | case 2 and `vertex_stage_gpu` |
| vertexless and stage-in lowering | cases 1 and 6 |

Boot #59: 608 presenting frames, 11,210 armed draws, 5 drawing pipelines,
`visibility_samples_passed = 0`, `rt_nonzero_bytes = 0`, `non_black_pixels = 0`,
`unique_luma_buckets = 1`, `frame_crc = 0`. The colour attachment is cleared 609
times, so the zero target is the clear, not a sampling error.

## 29.6 Cycle 30's first blocker

The vertex program reads something the host does not supply. The census already
reports it: `p6` marks **9,820 descriptor tables** and 548 constants `inert`,
`p3` 550, `p5` 2 — while `p1` binds none at all and still covers nothing. The
next measurement is the vertex stage's argument buffer itself: a bounded numeric
summary of the words the vertex program's `RTS0` names (inline constants and
table descriptors) beside the values the guest bound. If those words are zero,
the transform is zero, every position collapses, and the geometry pipelines'
zero is explained without touching the clip position again.

## 29.7 Regression

`victory-metal`, `victory-gpu` (diag) and `victory-hle`, both converters, the
ARM64 host and the all-targets check, `git diff --check`, and every hardware
suite including the new `translated_vs_e2e_gpu` (six cases) — serialized on the
M4 Max with a hard 60 s process-group guard on every GPU binary, no outer lock on
the self-locking suites, zero `PARTIAL` lock skips, **58/58 steps exit 0**. Gate
PASS both runs, 0 temp leftovers.

## 29.8 Hygiene

SSD free 112 GB after the run; zero `victory-title.*` and `victory-aaa-*`
entries; zero surviving host, converter, Wine or guest processes; GPU lock free;
every Cycle 29 wave worker `target/` pruned; worktree clean; annotated local tag
`cycle-29` on `integrate/metal-arm64`; no pushes. Boots used the existing
human-authorized local launcher configuration; no external asset was added, and
this record names no proprietary binary, package or path.
## 30.1 Cycle 30 — the vertex stage's own data, a rect-list zero, and coverage without colour

Cycle 29 excluded every host rasterizer input and left one question: what does
the live vertex program compute and what does it read. Cycle 30 built the
instrument, and the instrument changed the picture twice.

## 30.2 The vertex argument buffer is not the geometry pipelines' zero

A bounded per-pipeline census of the vertex stage's own top-level argument
buffer, published at encode time beside the draw arguments, was measured on
Boot #60a:

| pipeline | armed | passed | argbuf bytes | non-zero u32 words | vertex `useResource` views | `cull_back` draws | topology |
|---|---|---|---|---|---|---|---|
| p1 | 582 | 0 | 24 | 2 | 1 | 0 | triangle_list |
| p2 | 581 | 0 | **8** | **0** | **0** | **581** | rect_list |
| p3 | 581 | 0 | 24 | 2 | 1 | 0 | rect_list |
| p5 | 2 | 0 | 24 | 2 | 1 | 0 | triangle_list |
| p6 | 8,848 | 0 | 24 | 2 | 1 | 0 | triangle_list |

`p1` binds nothing in the guest's descriptor sense, but its argument buffer is
not empty and its descriptor pointer is non-zero. The all-zero argument buffer
belongs to `p2` alone, and `p2` is also the only pipeline culling back on every
draw. The 607 `cull_back` draws Cycle 29 could not attribute are therefore
`p2`'s.

## 30.3 A rect list rebound its dynamic vertex slot and collapsed every fetch

The rect-list expansion rebound the guest's dynamic vertex slot with the plain
setter, so every corner fetched element 0. Measured on the M4 Max, 64×64:

```text
cull verdict: rect_list on a dynamic-stride descriptor: pre-change bind covered 0/4096 samples=0;
              with the stride supplied covered 2048/2048
cull verdict: vertex ids: 4 invocations per rect (0,1,2,3; indices [0,1,2,0,2,3])
```

The expansion now supplies the draw-time attribute stride, and a rect list the
host cannot honour (instanced, indexed, indirect, unbound) is a named, counted
refusal instead of a silent drop or a triangle substitution (ADR-117).

Culling itself was measured across twelve cases and is faithful: `cull_back`
with `front=counter_clockwise` zeroes a screen-clockwise triangle and
`cull_none` always covers, so the guest's front-face state is honoured and
unchanged (ADR-118).

## 30.4 The translator's own silent zeros

A read-only audit of the vertex lowering found two ways a clip position can
become zero without a refusal, and both are now closed (ADR-120):

- an unwritten, unloaded VGPR became a literal `0` and was refused only if that
  exact value reached the position, so one `v_mov`, `v_and_b32`, `v_bfe`,
  `v_cndmask` or `s_cselect` laundered it into "program". The provenance now
  follows moves, bit operations, selects, all-leftover phis and the arithmetic
  identity, and reports such a channel `unsourced`.
- a `pos0` export naming three channels against a three-column element left `w`
  at its zero initialiser, which clips every vertex. A vertex program that
  exports `pos0` now always emits four columns, with `w = 1.0`.

Measured on the M4 Max:

```text
case=7 samples=4096 pixels=4096/4096 channels=[program,program,unsourced,program] any_unsourced=true
case=8 samples=4096 pixels=4096/4096
```

The audit also excluded the classic console suspects by reading the code:
`s_getpc_b64` and PC-relative code-table loads are implemented and bake the
table into the module, `SV_VertexID` is `v0` read as `u32`, and a compressed
`exp pos0` is a named refusal that cannot arm a pipeline.

## 30.5 The diagnostic, and its last mile

A numeric, asset-free `TranslationStats` and a clip-space evaluator now exist and
are published once per compiled graphics pipeline. They report `inst`,
`unimpl`, `zero`, `exp0`, `compr`, `mask`, `sgpr`, `vid` and — for a pure
`SV_VertexID` program — the exact `(x, y, z, w)` for `vid = 0, 1, 2`. On a
synthetic full-screen fixture the evaluator returns exactly
`(-1,-1,0,1)`, `(3,-1,0,1)`, `(-1,3,0,1)`.

For the live pipelines it publishes `unavailable`, and after the reason class
was added, `reason=not_a_container` for all five. The guest hands the translator
a stage envelope this crate's container parser does not accept, so the container
path never sees a program; the program-word fallback did not reach either. The
live clip position is therefore still unmeasured — that is Cycle 31's second
item, and it is a parsing gap, not a geometry verdict.

## 30.6 Boot #61: the first non-zero coverage of the campaign

| | #59 `6e122446` | #60 `1f51e39f` | #61 `8833a2b7` |
|---|---|---|---|
| frames | 608 | 2,915 | 2,776 |
| `p1` armed → passed | 608 → 0 | 608 → 0 | 582 → 0 |
| `p2` armed → passed | 607 → 0 | 607 → 0 | **581 → 4,819,046,400** |
| `p3` armed → passed | 607 → 0 | 607 → 0 | 581 → 0 |
| `p5` / `p6` armed → passed | 2 / 9,386 → 0 | 2 / 9,352 → 0 | 2 / 8,830 → 0 |
| `rt_nonzero_bytes_max` | 0 | 0 | **0** |
| `non_black_pixels`, `unique_luma_buckets` | 0, 1 | 0, 1 | 0, 1 |
| `frame_crc` | 0 | 0 | 0 |

581 draws × 8,294,400 samples = 4,819,046,400 exactly: every `p2` draw now
covers the whole 3,840×2,160 target. The gate is still not met, and the
remaining shape of the problem has changed: coverage now exists while the
attachment stays at zero bytes, so the colour link is independent of the
geometry link (ADR-121). `p3` still passes nothing although it shares `p2`'s
published stride-0 slot and draws the same rect lists; the expansion supplies
the stride only for dynamic slot 0 (`device.rs:5747`), so the slot `p3` uses is
the next thing to look at.

## 30.7 Regression and hygiene

Every build, cross-target check, CPU suite and hardware suite, `git diff --check`
and the two-run pre-boot gate, serialized on the M4 Max with a hard 60 s
process-group guard on every GPU binary, no outer lock on the self-locking
suites and zero `PARTIAL` lock skips: **62/62 steps exit 0**, gate PASS both
runs, 0 temp leftovers, 0 surviving processes.

Boots used the existing human-authorized local launcher configuration. No
external asset was added, nothing was pushed, and this record names no
proprietary binary, package or path.

## 31.1 Cycle 31 — every dynamic slot carries its stride, the fragment stage becomes measurable, and the zero is finally attributed

Cycle 31 attacked the three blockers Cycle 30 left: `p3`'s zero beside `p2`'s
full coverage, `p2`'s colour, and the vertex diagnostic's intake. Two boots were
taken (`#62`, `#63`), four Wave 31A tasks and four Wave 31B tasks were
integrated, and the campaign's central number — `rt_nonzero_bytes_max` — stopped
being an unexplained constant.

## 31.2 The stride is per slot, not slot zero

Cycle 30 supplied the draw-time `attributeStride` only for dynamic slot 0
(ADR-117). Every plain `setVertexBuffer:offset:atIndex:` reachable with a
dynamic-stride layout was a silent fetch collapse. The draw path now resolves a
stride per bound slot, refuses by name when a dynamic-indexed slot is bound
without one, and the count `dynamic_slots_bound_without_stride` is published: it
reads **0** in Boot #63 while `p2` still passes 568 x 8,294,400 samples.

The M4 Max proof is three cases on one pipeline object with two dynamic slots:
a rect list `4096/4096` covered with exact `rgba=[255,0,0,255]`, an indexed
triangle list with the same result, and a deliberate collapse control at
`0/4096` so the two covering cases are not vacuous.

Yet `p3` still passes zero. Its row now says why it is not a stride defect:
`p3`'s rect-list corners are published as `[[0,0],[0,2160],[3840,2160],[3840,0]]`
— **pixel-space** — while `p2`'s are `[[-1,1],[-1,-1],[1,-1],[1,1]]`, clip
space. The two pipelines agree on every slot, stride and topology and disagree
on the space of the attribute they hand the vertex stage (ADR-124).

## 31.3 The pixel stage decodes; the vertex stage still does not

The intake now reports both stages. The pixel half works on every live
pipeline, from the container path:

```text
ps pipeline=1 inst=14 mask=15 compr=0 interp=4  tex=0
ps pipeline=2 inst=28 mask=15 compr=0 interp=8  tex=0  zero_stub=1
ps pipeline=3 inst=39 mask=15 compr=0 interp=12 tex=1
```

That retired the export path as a colour suspect (ADR-123): `p2`'s fragment
program writes `SV_Target0` into all four channels. The vertex half still
refuses `not_a_container` on all five pipelines, and a bounded leading-word
probe (offsets `1..=8`, accepting only a decode with a non-zero instruction
count) did not reach a program either, so the live vertex envelope is neither a
container nor the console word stream starting inside its first eight words.
The instrument is honest about that; the offset it publishes never lies
(`src=program+<n>`), and it never fabricates a row.

## 31.4 The argument buffer is a descriptor, and 966 constants are dropped

The read-only audit traced the 24-byte vertex argument buffer end to end: it is
one converter buffer descriptor `{device_address, 0, 0}`, so eight written bytes
plus sixteen reserved zeros is the intended shape, and `buffer(2)` is both
written and read at index 2. `p6`'s `DrawIndexed` shape (format, stride,
`start_index`, `base_vertex`, count, rect-list refusal) is faithful on every
axis asked. `p1`'s draw arguments exclude count, pointer, cull and fill.

What is not faithful is the constant path: the title writes **966**
`SetGraphicsRoot32BitConstants` words into a slot the witness declares as a
view, and every one of them is accepted inertly because no converted pipeline
declares a constants parameter. Cycle 31 made that countable rather than silent:
`root_constants_writes=966`, `root_constants_applied=0`,
`root_constants_dropped_undeclared=966` (ADR-126).

## 31.5 The zero is measured — over 128 bytes

Cycle 31 gave the frame probe a subresource-correct sample (level, slice,
sample count; multisample storage is never read in place but resolved to a 1x
scratch), named skip words, a store-action ledger and an explicit verdict. The
result is the most useful negative of the campaign:

| | #61 `8833a2b7` | #62 `22b2f481` | #63 `58e31d66` |
|---|---|---|---|
| frames / presenting | 2,776 | 2,915 / 537 | 2,717 / 570 |
| `p1` armed → passed | 582 → 0 | 536 → 0 | 569 → 0 |
| `p2` armed → passed | 581 → 4,819,046,400 | 535 → 4,437,504,000 | 568 → **4,711,219,200** |
| `p3` armed → passed | 581 → 0 | 535 → 0 | 568 → 0 |
| `p5` armed → passed | 2 → 0 | 2 → 0 | 2 → 0 |
| `p6` armed → passed | 8,830 → 0 | 7,984 → 0 | 8,614 → 0 |
| `rt_sampled` / `rt_verdict` | — | — | **true / measured_zero** |
| `pass_sampled_passes` / `pass_sample_bytes` | — | 6 / 128 | 6 / 128 |
| `rt_nonzero_bytes_max` | 0 | 0 | 0 |
| `non_black_pixels`, `luma`, `frame_crc` | 0, 1, 0 | 0, 1, 0 | 0, 1, 0 |
| `root_constants_applied` / `dropped` | — | 0 / 990 | **0 / 966** |

`measured_zero` is now accompanied by its extent: six sampled passes, 128 bytes
each, one distinct value. So the frame-level colour verdict is a measurement of
a 128-byte window, not of the 8,294,400-sample target `p2` covers. The next
cycle must widen that window (or sample a stated tile set) before "colour is
lost" is stated again (ADR-125). What is no longer in doubt: `p2`'s coverage is
real, `p2`'s export is real, and the remaining geometry zeros line up with a
constant-fed transform (`p3`, `p5`, `p6`) and a corner space the host does not
yet distinguish (`p3`).

## 31.6 The draw state is published per pipeline

A bounded `draw_state_probe` now covers the non-indexed paths too, one row per
pipeline: draws, indexed/rect counts, compiled blend (factors, ops, write mask),
declared blend, `blend_mismatch_draws`, depth compare/write/load/store,
`depth_clip_enabled`, viewport and scissor. Boot #63 reads `p2` and `p3` as
directly comparable for the first time: same viewport, same scissor, same
`depth_clip_enabled=true`, `p2` blend disabled, `p3` blend `one`/`1-src_alpha`,
`p3` with no depth attachment bound (`reason=no_depth_state`), and zero blend
mismatches on all five pipelines.

## 31.7 Regression and hygiene

Every build, cross-target check, CPU suite and hardware suite, `git diff
--check` and the two-run pre-boot gate, serialized on the M4 Max with a hard
60 s process-group guard on every GPU binary, no outer lock on the self-locking
suite and zero `PARTIAL` lock skips: **64/64 steps exit 0**, gate PASS both
runs, 0 temp leftovers, 0 surviving processes, SSD 110 GB free.

Boots used the existing human-authorized local launcher configuration. No
external asset was added, nothing was pushed, and this record names no
proprietary binary, package, path or asset.

## 32. Cycle 32 — the constants are declared, the descriptor identity is not

Cycle 32 attacked the last named cause of the geometry zeros: 966
accepted-inert 32-bit root-constant writes. It ended with the declaration
measured, the read side measured, the zero measured over the whole target — and
the delivery still blocked, now by a single identified mechanism rather than an
absence.

### 32.1 The declaration was empty on the guest

The native layout was decoded from the **translated** module, which carries no
hardware root table, so it was always empty and every write fell back to
ascending placement. The layout is now decoded at stage selection from the
**console container's own root table**, each declared slot is carried at its
exact user-data dword base, and the submission plan describes exactly the
command shape the encoder emits: one whole-block write only when the declared
slots tile dword 0 upward with no gap, otherwise one entry per written slot at
its base (ADR-129). A write against a stated layout that lacks its slot is a
named, counted, non-wire drop; the title call still succeeds.

### 32.2 The vertex stage became measurable

Translation statistics are now computed inside `victory-shader`'s emit path,
where the decoded program is still in memory, and published with their seam
(`src=emit`). All five live pipelines report real vertex counts and a *named*
clip blocker instead of `not_a_container`, and a new bounded
`pipeline_bind_facts` member states each stage's `user_data_dwords` and root
CBV/SRV/UAV slots from the same artifact (ADR-128). Boot #64 reads
`user_data_dwords=12` on the vertex stages of `p1`, `p3` and `p5` — the direct
answer to "did the transform input exist at all".

A zero-stub read is now attributed to a class before the address test
(`user_data` / `descriptor` / `title_memory` / `constant_table`), which removed
a false-positive class that had been counting tracked descriptor loads as lost
data.

### 32.3 The zero is measured over the frame

The offscreen pass probe read two 4×4 blocks (128 bytes) of a 4K target. It now
reads a bounded 32×32 grid of 2×2 blocks — 4,096 pixels, 16 KiB per pass —
spanning corners, edges and centre, and publishes sample pixels, non-zero
pixels, luma buckets and min/max/mean RGBA per pipeline. A byte-only row states
its pixel verdict unknown rather than zero (ADR-127). `measured_zero` now means
"the target was sampled across the frame and was black", not "the corner was".

A per-pass colour-landing ledger was added beside it: bound colour attachment
(format, extent, load/store), the pipeline's export target and mask, the blend
and whether the export can reach attachment 0, for indexed and non-indexed
shapes.

### 32.4 Boots

| | #63 `58e31d66` | #64 `b88673e1` | #65 `a274ea73` (witness) | #65R `3aab315c` (witness off) |
|---|---|---|---|---|
| frames / presenting | 2,717 / 570 | 2,720 / 569 | 2,256 / 589 | 2,970 / 621 |
| draws / indexed | — | 1,705 / 8,652 | **0 / 0** | 1,861 / 9,499 |
| `p1` armed → passed | 569 → 0 | 569 → 0 | no draw | 621 → 0 |
| `p2` armed → passed | 568 → 4.711e9 | 568 → 4.711e9 | no draw | 620 → 5.143e9 |
| `p3` armed → passed | 568 → 0 | 568 → 0 | no draw | 620 → 0 |
| `p5` / `p6` armed → passed | 2 / 8,614 → 0 | 2 / 8,650 → 0 | no draw | 2 / 9,497 → 0 |
| `root_constants` applied / dropped | 0 / 966 | 0 / 485 | 0 / 0 | 0 / 533 |
| declared constants per pipeline | 0 | 0 | **2,2,4,1,2,2** | 0 |
| `rt_sample_pixels` | 32 (128 B) | **4,096** | — | 4,096 |
| `rt_nonzero_pixels` / luma | 0 / 1 | 0 / 1 | — | 0 / 1 |
| `non_black_pixels`, `frame_crc` | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| `vs_translation_stats` | unavailable ×5 | **`src=emit` ×5** | `src=emit` ×5 | `src=emit` ×5 |

Boot #64 also named each vertex clip blocker: `control_flow` for `p1`,
`undefined_vgpr` for `p2` and `p6`, `memory` for `p3` and `p5` — the shapes
whose position comes from a vertex buffer rather than an immediate.

### 32.5 The witness that declared the block and removed the views

The converter reads a stage's root signature only from the DXIL container, and
the emitter's containers carry no `RTS0` part. Embedding the translated
signature as `RTS0` made the declaration real — `wire_constants=1 / 12 dwords`
against `reflected_constants=2 / 24 dwords`, and a per-pipeline declaration
count above zero for the first time. It also made our signature the container's
**only** signature: the converter then reflected no root views at all, every
root-view argument was refused (`plan-identity-undeclared` 38×,
`plan-kind-mismatch` 550×), no graphics pipeline was created and the guest
submitted **zero draws** (ADR-130). The witness therefore stays behind
`VICTORY_METAL_EMBED_RTS0=1` (default off) until the descriptor identity is
reconciled inside the same witness; Boot #65R restores 1,861 draws at the same
head.

So Cycle 32 answers the question it was given and stops at the next one: the
block can be **declared** through our witness, or the views can be **bound**
without it, but not both yet. The constants census now says which of the two a
boot is in, so the next cycle starts from an identity question, not a zero.

### 32.6 Regression and hygiene

Every build, cross-target check, CPU suite and hardware suite — including the
new `root_constants_transform_gpu` (cases A/B: `applied=1`, 4096/4096 and
2048/4096 samples, exact RGBA, zero-sample control) and
`swapchain_colour_landing_gpu` (5 × `verdict=landed`, 2 × `store-dont-care`) —
`git diff --check` and the two-run pre-boot gate, serialized on the M4 Max with
a hard 60 s process-group guard on every GPU binary, no outer lock on the
self-locking suite and zero `PARTIAL` lock skips: **68/68 steps exit 0**, gate
PASS both runs (1,347.89 fps, p99 0.851 ms), 0 temp leftovers, 0 surviving
processes, SSD 109 GB free.

Boots used the existing human-authorized local launcher configuration. No
external asset was added, nothing was pushed, and this record names no
proprietary binary, package, path or asset.

## Cycle 33 — Stage-local root arguments and the first non-black guest present

The translated Metal path embeds each shader stage's own `RTS0` by default
(`VICTORY_METAL_EMBED_RTS0=0` disables it for debugging). The PSO retains the
translated user-data reads. The guest packs each stage's constants, descriptor
references and table bases in the emitter's dword order. The host forwards each
complete block to that stage's reflected `USER_DATA_SPACE b0` parameter in
Metal `buffer(2)`. The full signature still describes the pipeline's root
identities. An undeclared root view is inert only if no reflected view exists.
Wire v3 keeps its framing and uses reserved slot values for stage-local writes.

The converter's resource and sampler heaps use buffers 0 and 1. The guest
preserves descriptor indices across texture and buffer runs, including p3's
vertex CBV at index 2 and its fragment SRV at index 1. The host encodes typed
24-byte descriptors and binds the static sampler table where the converter
reflects it. Translated input-assembler streams start at buffer 3 and rect-list
expansion uses the resolved physical stream slot. [Metal Shader Converter binding model](https://github.com/apple/game-porting-toolkit/blob/main/game-porting-skills/skills/integrating-metal-shaderconverter-shaders/references/binding-model.md)

On M4 Max, the converted shader pair produced exactly 1,024 pixels with RGBA
`[255, 255, 128, 255]`, two applied constant writes at reflected offsets 0 and 8
and zero positive-case refusals. The proof combines a vertex transform, a
fragment tint, a root CBV, a sparse mixed resource heap and a statically
sampled texture. A zero-transform control produced zero pixels. A draw with
the wrong declared root-view identity was refused.

Boot #66 applied 11,117 constant writes with zero drops or submission refusals.
Boot #67 exposed a collision between the converter heap and vertex stream 0.
The remap restored refusal-free rendering and 4,096/4,096 nonzero offscreen
samples in #67M. With the mixed table and sampler bindings in place, #68R and
#69 each presented 622 frames and sampled 4,096/4,096 non-black swapchain
pixels. p3 passed 5,150,822,400 visibility samples across 621 draws in each
run. Both boots had zero host refusals, crashes or D3DMetal loads.

The repeated 30 s boots at 3840×2160 presented one luma bucket, RGBA
`[32, 32, 44, 255]`, with fixed CRC `dc236f479e14dab4`. The window probe
sampled every 60 presents and confirmed it read the presented surface.
The 60 s verification boot #70 reached 1,533 window presents with 33,517
applied constant writes and zero drops, refusals, crashes or D3DMetal loads.
All 26 swapchain probes returned the same non-black swatch and CRC.
The non-uniform guest frame and world gates remain open. Across 560
guest present-to-present intervals after discarding the first 61 present
records, #69 measured p50/p95/p99 of 33.338/33.637/35.580 ms. The timestamps
come from the diagnostic present call. Host submission p50/p95/p99 was
0.005/6.163/6.359 ms.

Cycle 33 regression passed 70/70 steps with zero `PARTIAL` skips. The two
pre-boot gate runs passed at 120 frames each, with matching checksums and
p99 of 0.921 and 0.916 ms for the synthetic gate workload.

## Cycle 34 — Native input and loading progression

- **ADR-134** publishes keyboard state from the key, active AppKit window to
  a Win64 read-only mapping of `input.v1.page`. The 4 KiB page uses an
  odd/even sequence around focus and bitmap writes. Focus loss clears the
  bitmap. GameInput merges the snapshot with scripted and Wine keyboard
  input for the keyboard device and its stand-in pad.
- **ADR-135** retries authenticated boundary reads after idle timeouts.
  Authentication, partial frames and writes retain their I/O bounds. The
  window pumps events between frames, including during loading pauses.
- **ADR-136** carries case-folded semantic identities with the guest's
  vertex layout in the existing pipeline state. The host removes the
  identities before state validation, matches the ISG1 rows, and changes
  only Metal attribute indices. The stage-in guard still verifies register
  class and component width. The host reports a verified permutation as
  `stage-in-reordered`.
- **ADR-137** accepts R8Unorm and RGBA8Unorm_sRGB render attachments with
  their actual Metal formats and texel sizes. Four-channel readback helpers
  require a four-channel 8-bit format.

Boot #72 reached 88 logged guest registration failures. The value 241
counts window presents. Repeated stage-in refusals occurred while other
submissions still completed. The first scripted Boot #74 attempt registered
ten pipelines and reproduced the null write with a clean host exit and zero
stage-in refusals. The host identified the last unknown handle as a
registered sRGB attachment whose geometry reader rejected its format. The
same reader also rejected an R8 attachment.

Boot #73 presented 2,275 frames with 2,274 measured presentation intervals.
The window interval p50/p95/p99 was 33.335/33.657/35.518 ms. All six pipeline
translations succeeded, the last guest registration failure counter was 29,
and there were no refused submissions or socket timeout kills. At both
frame 180 and frame 600 the full probe measured 49,100 pixels different from
the mode, 326 distinct RGBA values, and bounds `[2461,2044,3839,2104]`.
The full-probe checksum matched the Boot #71 startup image.

The frame 179 audit sampled the right-edge region `[3550,2044,290,61]` as
`[x,y,width,height]`. Pipeline 6 work 16–17 added dark pixels. Work 19 first
raised the maximum to `[249,249,249,255]` and work 20 changed the sampled
region again. Work 21 left the region checksum unchanged. Pipeline 3
composited that target in work 22. The audit narrows the bright pixels to
work 19–20. Per-row coverage is still needed to attribute the three bars
individually, so the draw path keeps the existing geometry and shader logic.

The final Boot #74 used three timed Enter presses and advanced beyond the
startup screen. All ten pipeline translations succeeded. Graphics pipeline
7 accepted a three-attribute semantic reorder, and compute pipeline 10
compiled. After 541 presents, the guest reproduced the same null write.
The host exited cleanly with zero socket timeout kills and zero attachment
geometry failures. The guest registration failure counter peaked at 29.
The window interval p50/p95/p99 was 33.334/33.724/94.385 ms. The frame 180
full probe matched Boot #73 and the run ended before frame 600.

The remaining 63 submission refusals reported a linear RGBA8 pipeline and
an sRGB color attachment, both with sample count one and no depth
attachment. The guest resolves an RTV descriptor, but the pass wire record
carries only the resource identity. Escalón 2 should measure the effective
guest RTV view format and carry that format through to the host attachment
view, then repeat the scripted progression and correlate the first refusal
with the null write.

All 71 regression steps passed with zero PARTIAL skips. The preboot gate
passed both runs. The three-attribute Metal test rendered exactly 1,024
expected red pixels, with zero red pixels in the control. The input tests
covered the shared page and fallback A mapping. The scripted boot exercised
progression with injected guest keys. Physical AppKit key delivery remains
unverified because the automated session lacked event posting access.

## Cycle 35 — RTV view formats and scripted progression

**ADR-138.** The PSO stream preserves DXGI 28 and 29 as distinct formats.
Pipeline 7 declared linear RGBA8 (Metal 70) and its resource stored sRGB
RGBA8 (Metal 71). The native guest now carries the effective RTV format
from the descriptor into each Wire v3 color attachment, including clear
passes. The 56-byte record uses its former reserved word. A zero word
preserves the storage-format behavior for older guest recordings. Updated
guests and hosts should be deployed together.

The host uses the base texture for equal formats and creates a
submission-cached view for the RGBA8 and BGRA8 linear/sRGB pairs. Registered
textures already request pixel-format-view usage. Standalone color targets
and IOSurface-backed textures now also request it. The bound view supplies
the pass format used by the pipeline check. Incompatible formats and
mismatched attachment sample counts still fail before encoding. With Metal
API validation enabled on M4 Max, the two RGBA8 view directions produced 256
expected pixels each. Raw storage readback was `[64,128,255,255]` for the
linear view and `[137,188,255,255]` for the sRGB view.

**ADR-139.** Boot #75 logged two `UnknownHandle` refusals after it advanced.
The host had registered both textures. Its geometry reader rejected Metal
formats 125 (RGBA32Float) and 1 (A8Unorm), preventing their copies. The host
now uses the actual formats and texel sizes. Boot #76 logged zero host
submission refusals.

| Live window, 95-second scripted key schedule | Boot #75 | Boot #76 |
| --- | ---: | ---: |
| Presents | 2,512 | 2,523 |
| Window p50/p95/p99 (ms) | 33.338 / 33.617 / 35.404 | 33.334 / 33.706 / 35.752 |
| Successful pipeline translations | 13 | 13 |
| Pipeline 7 draws / refused selections | 451 / 0 | 451 / 0 |
| Total host submission refusals | 2 | 0 |
| Guest null write at `+0x23cf683` | Absent | Absent |
| Peak guest registration failures | 29 | 29 |

The 29 registration failures correlate with 17 noncontiguous shared backing
ranges and 12 committed ranges with no host-visible backing. A separate
one-byte address probe is logged outside that total. DXGI 115 generated two
separate texture refusal events for one resource, at creation and eager RTV
registration. The shared-memory cases need backing and lifetime attribution
before enabling the affected registrations.

Both boots retained the exact startup frame 180 CRC
`16236237352620583503`, 49,100 differing pixels and 326 distinct RGBA values.
Frame 60 was black. Boot #75 frame 600 was uniform. Boot #76 frame 600 had
199,310 differing pixels, 3,383 distinct RGBA values and bounds
`[1416,1000,3839,1151]`. Both ran to the configured timeout. Boot #76 additionally enabled the
encoder-state trace. These are presentation measurements and do not establish correct world rendering.

The three startup bars remain open. Boot #76 recorded pipeline 6 work
19/20 as uint16 triangle lists with base vertex zero, first indices
59,256/61,744 and a shared effective index-buffer base. The viewport and
scissor covered 3840 × 2160. Position attribute 13 was stored as float2
with signed-range coordinate values. This rules out strip restart for
those draws and supplies the next shader/coverage investigation with the
actual vertex format. Cycle 34's region samples after work 19/20 had CRCs
`b716151646e98389` / `aa273c7824dd791a`. Cycle 35 reproduced the full
startup CRC and did not emit fresh per-work region CRCs. Post-transform
coverage and fragment output remain to be isolated.

Cycle 35 regression passed 73 of 73 steps, including both preboot runs and
the all-target checks, with zero failed steps and zero PARTIAL skips.
Top-level test harnesses reported 1,943 passes and 21 baseline ignores.
The A8 and RGBA32Float GPU copy proof also passed with Metal API validation.

## Cycle 36 — Startup draw audit and setup transition

**ADR-140.** Keep full-surface capture opt-in and allow up to eight extra
frame numbers through `VICTORY_METAL_FRAME_PROBE_FULL_FRAMES`. The probe
counts exact differing pixels in the rightmost column. Its default capture
frames and one-readback-in-flight limit are preserved. The synthetic 4K
Metal readback test distinguishes a one-pixel mark inside the surface from
a mark on the rightmost column.

**ADR-141.** In an opted-in frame audit, decode the complete CPU-readable
index range for draws of up to 8,192 indices. Report unique indices and an
extent for each installed vertex attribute. The ordinary draw probe
continues to sample at most 64 indices. The guest also logs the translator's
pixel zero-stub classification where available. Cached statistics can
retain the total while yielding `zclass=unknown`.

Boot #80 reproduced the Boot #79 startup frame exactly. Frame 180 had
49,100 pixels differing from the mode, 326 distinct RGBA values, bounds
`[2461,2044,3839,2104]` and CRC `16236237352620583503`. The new counter
measured 39 differing pixels in column 3839. Work 19 covered indices
0–565 and work 20 covered indices 0–945. All referenced vertices decoded
through the three Metal attributes in dynamic slot 3 with stride 16:
normalized uchar4 at offsets 0 and 4, and float2 at offset 8. Both
position extents reached −32,765 to 32,764 on both axes. These CPU-side
bounds exclude a failed buffer read in the audit and leave transformed
coverage and fragment interpolation to be isolated. The recorded pipeline
state had depth disabled, full viewport and scissor, and source-alpha
blending. No root cause or rendering fix for the text or checkbox
appearance was verified.

| Windowed boot | Presents | Window p50 / p95 / p99 (ms) | Host pipelines compiled | Host submission refusals | Peak guest registration failures |
| --- | ---: | --- | ---: | ---: | ---: |
| #79 baseline | 3,528 | 33.429 / 67.493 / 70.986 | 19 | 0 | 29 |
| #79 adjusted input | 3,401 | 33.435 / 78.075 / 84.673 | 20 | 0 | 29 |
| #80 diagnostic build, adjusted input | 3,393 | 33.457 / 77.565 / 81.353 | 20 | 0 | 29 |

All three live runs reached the launcher timeout with zero D3DMetal modules
or fallbacks, zero host texture registration refusals and zero crashes. The
adjusted runs advanced beyond the original policy swatch and settled at
sparse mean RGBA `[85,58,92,255]`. Boot #80 full-surface frame 2820 was
non-uniform with 4,772 RGBA values and 7,556,614 pixels differing from the
mode. No event identified that screen as loading or confirmed activation of
the final control. The reported post-confirmation crash was not reproduced
and its cause remains open. Pipeline 11's single zero-stub read was
reported with `zclass=unknown` from cached translation stats.

The full regression passed 74 of 74 steps, including both 120-frame
preboot runs. Top-level harnesses reported 1,944 passes, zero failures
and 21 baseline ignores. The regression logged zero PARTIAL skips.

## Cycle 37 — The four refusal clusters of a loading-path capture

A read-only capture of a live run that crossed the policy prompt and reached
frame 4,353 with 223 compiled pipelines (3,500-instruction 3D pixel shaders, no
unimplemented operations and no zero-stub reads) was clustered into four
refusal families. Cycle 37 fixed three of them, proved the fixes on the M4 Max,
and disproved the fourth's first hypothesis.

**ADR-142.** A render attachment's format comes from the one canonical
`TextureFormat` table. The HDR/G-buffer set (`R32Float`, `RG16Float`,
`RG32Float`, `R16Float`, `RG8Unorm`, `R32Uint/Sint`, `RG16Unorm/Snorm/Uint/Sint`,
`RGB10A2Unorm`, `RG11B10Float`, `RG32Uint/Sint`, `RGBA16Unorm/Snorm/Float`,
`RGBA32Uint/Sint`) is renderable; integer planes are named separately and a
format outside the set is still refused by name. A pass with zero colour
attachments and one depth attachment is a depth-only pass end to end - guest
producer, Wire v3 encoder and decoder, and host binding - while a pass with no
attachment at all stays refused on both sides of the wire.

**ADR-143.** When the container's `OSG1` declares no distance element but the
console stage data exports `pos1`/`pos2` clip distances, the vertex signature
now declares them at the register row the stage data names, and the existing
narrowing still prunes a distance no export writes. This is a general
correctness fix; for the measured 2D text pipeline it is inert, because that
shader exports no distance at all (`clip=none:undefined_vgpr`).

**ADR-144.** `ExecuteIndirect` and `CopyBufferRegion` resolve the subrange the
command touches - the argument window at its offset, the copied byte count at
each side's offset - instead of the whole bound resource, and carry the exact
in-allocation offset. A page-index gap inside one section and a page with no
share file now carry distinguishable classes while the census word stays
`not one contiguous shared allocation`. A touched subrange that really spans two
share files is still refused.

**ADR-145.** Pin tokens are issued and recorded live by the registry inside one
critical section, so a retirement that evicts an older row can no longer mark an
uncommitted token retired; token and explicit-fence watermarks are separate. The
capture's `the pin's submission already retired` came from a token allocated
outside the lock whose watermark newer retirements had advanced past.

**ADR-146.** A mesh stage set without a pixel stage is a depth-only mesh
pipeline on both sides of the wire: no fragment function, no colour attachment,
one depth format. The mesh builder re-classifies its own `Less` depth state as
explicit; without that the encoder suppressed it as invented and a mesh draw
wrote no depth at all.

**ADR-147.** A fragment stage that exports only `[[color(0)]]` never enables
`MTLBlendFactorSource1*`. `Src1Color`/`InvSrc1Color`/`Src1Alpha`/`InvSrc1Alpha`
map to their single-source equivalents, with one counter and one first-occurrence
log line recording the approximation.

**ADR-148.** The emitter prefers the exact 32-lane halves lowering for a wave64
compute program instead of requesting `WaveSize(64)`, which the IRConverter
refuses (`IRError code 6: Wave size is not supported. Must be 32.`). The
converter's own `IRError` payload is read, `VICTORY_CONVERTER_REASON_FULL=1`
records the complete path-scrubbed reason, and the pixel zero-stub class
breakdown survives the VSH3 shader cache into per-pipeline telemetry.

**ADR-149.** `victory-hle` tests that observe process-wide state (live section
counts, the physical page map, the share directory override, scheduler lane
statistics) serialize on one guard, so the crate's suite is deterministic at the
default thread count.

| Refusal family | Capture | Boot #81 | Boot #82 |
| --- | ---: | ---: | ---: |
| unsupported render-attachment format | 3 | 0 | 0 |
| depth-only `OMSetRenderTargets` | 27 | 0 | 0 |
| `the pin's submission already retired` | 182 classes | 0 | 0 |
| mesh PSO without a pixel stage | 6 | 0 | 0 |
| mesh PSO `index(1)` blend refusal | 59 | 0 | 0 |
| converter `IRCom` refusal | 1,453 | 0 | 0 |
| `not one contiguous shared allocation` | 116+ | 17 | 17 |
| committed title memory, no share backing | 221 | 27 | 27 |

Boot #81 and Boot #82 were clean presenting boots with zero host submission
refusals, zero D3DMetal modules or fallbacks, zero surviving processes and zero
crash. Boot #81 presented 4,151 frames with host frame p50/p95/p99
`0.006/5.07/5.44 ms`; Boot #82, which scripted four key presses, presented 5,063
frames with `5.759/5.946` p95/p99. Neither boot crossed the title's policy
prompt, so the deep loading path was not reached: both compiled at most eight
pipelines. The deep-path counters above therefore say "no refusal of that family
occurred in the reachable path", not "the family is proven gone under load".

The 2D text extrusion is **not** fixed. Frame 180 is bit-identical to Cycle 36
(CRC `16236237352620583503`, 326 distinct RGBA values, bounds
`[2461,2044,3839,2104]`, 39 differing pixels in column 3839). The cycle's
evidence narrows the cause: the text vertex shader exports no clip distance and
reads its instance index from `v3`, so the draw is per-instance, and Cycle 36's
audit covered indices rather than instance records. `C37B-P6-INSTANCE-EXTENTS`
is registered to audit per-instance data and the draw's instance count.

The full regression passed 84 of 84 steps, including both 120-frame preboot
runs and the four new Cycle 37 hardware proofs. Top-level harnesses reported
1,979 passes, zero failures and 21 baseline ignores, with zero `PARTIAL` skips.

## Cycle 38 — Flat interpolants, committed-share backing and an honest extrusion gate

Cycle 38 integrated two changes and measured both on the live title.

**Committed-share backing.** A committed title-memory range that never passed an
XMem entry point has no host-visible share file, so a compute root view or buffer
binding that names it still refuses. The refusal is correct: releasing or
remapping those bytes after the commit would discard title-allocator metadata or
guest data, and the host must never fabricate them. The work was to stop
refusing things that are resolvable and to name the rest exactly. Buffer
registration by a kind-2 descriptor now probes only the page that contains the
buffer's first byte, because that descriptor names an allocation and takes its
length from the share file; `CopyResource` and `CopyTextureRegion` now resolve
only the bytes they move, the same touched-subrange rule `ExecuteIndirect` and
`CopyBufferRegion` already followed. Every no-share refusal carries one of four
named causes (`provider-off`, `sub-commit`, `outside-xmem`, `unclassified`).
Live: `not one contiguous shared allocation` went from 17 to 0 on the reachable
path, `registration_failures` from 29 to 12, and all 16 counter entries read
`cause="sub-commit"` with zero `provider-off` and zero `unclassified`.

**Flat interpolants.** A console pixel input whose stage data marks it flat is
now declared constant in both the emitted signature and the interpolation
lowering; the type-based default had marked a float row linear even when it
carried an integer bit pattern (a glyph or record selector) that must reach
every fragment unchanged. The GPU proof reproduces the failure shape: the fixed
case leaves the intended column's edge equal to the interior (`right_edge=0`,
`interior=64/64`) while the negative control, which drops the declaration,
smears to the last column (`right_edge=64`).

**The extrusion is not fixed.** Frame 180 is still bit-identical to Cycles
33–37: `frame_crc 16236237352620583503`, `diff_from_mode_pixels 49100`,
`diff_bounds [2461,2044,3839,2104]`, `right_edge_diff_pixels 39`. Every stage
was translated fresh (`cached=false`), so the flat change did reach the live
pipeline and simply is not this frame's cause. The measurement that replaced the
hypothesis came from a new one-frame, default-off audit of the real draws:

* pipeline 6 draws declare `instance_count=1`, `start_instance=0`,
  `per_instance_slots=0` — the draw is not per-instance, so the instance-overrun
  hypothesis is dead;
* vertex records decode as finite `float2` positions in `[-32765, 32764]`,
  the bound stream advances by exactly `unique_vertices * 16`, there is no
  overrun, `index_range` stays inside the record count, and every draw's
  selector is constant across its primitives (`selector_c2_mismatch=0`);
* skipping draws changes the edge count (the largest contributor accounts for
  21 of the 39 pixels), so the edge content is pipeline-6 UI spread over more
  than one draw, not one stray draw;
* the remaining unmeasured input is the 64-byte glyph-record transform the
  vertex stage reads through a bindless-heap descriptor, which the current audit
  cannot resolve to guest bytes.

**Setup progression.** An orchestrator-local adaptive input driver now watches
the host's per-60-frame screen probe and drives each screen by identity instead
of by a fixed clock; the same fixed schedule had reached the privacy screen
anywhere between 79 s and 223 s across boots. It reliably reaches and
manipulates the privacy flow (17 graphics + 3 compute pipelines registered, zero
pipeline refusal classes), but no consent press has crossed into the 223-pipeline
3D loading path, so deep-path counters are still unexercised under load.
Pipeline 11's pixel zero stub is now named `zct=1:heap_dword` and is not fixed.

**Verification.** Boots #83-#93 measured the changes on the live title: every
one was a clean presenting boot with zero host submission refusals, zero
D3DMetal modules or fallbacks, zero surviving processes and zero crash; the
privacy-stage boots registered 17 graphics and 3 compute pipelines with
`pipeline_refusal_classes=[]` and 12,332 presents at host p50/p95/p99
`0.87/7.86/7.86 ms`. The full regression passed 88 of 88 steps with 1,990
top-level passes, zero failures and 21 baseline ignores, including the new
flat-interpolant hardware proof and its `MTL_DEBUG_LAYER` run, both 120-frame
preboot runs, and `git diff --check`.


## Cycle 39 — A sampler-heap read, a view's own range and the consent crossing

Cycle 39 kept the three open items small and measured each one on the live
title. Two landed with evidence, one crossed a gate it had never crossed, and
one named its remaining input.

**A sampler descriptor is a read, not a zero.** The live pipeline-11 pixel
program (81 instructions, two textures, five scalar reads) loads a sampler
descriptor from a `SamplerHeap` root parameter and the sampling instruction
resolves it. The translation defines the 32-bit heap base as 0 and indexes the
host sampler heap by descriptor, so the base dword is the intended value and the
descriptor's words are never read as data. The zero-stub classifier counted that
load as `ConstantTable/heap_dword`, which is why `ps_zero_stub_reads` read 1 for
a program that reads real data. `zero_stub` now exempts a sampler-heap load a
tracked sampler descriptor draws from; a sampler-heap load whose words the
program reads as numbers stays a named zero, and the existing test pins it.
`user_data_stub` now treats the one dword a heap root parameter fills as its
defined-zero base. A synthetic console shape translates to
`ps_inst_count=8 ps_zero_stub_reads=0 ps_unimplemented_op_count=0` and converts
to a metallib. Live Boot #94: pipeline 11 reads `ps_inst_count=81
ps_unimplemented_op_count=0 ps_zero_stub_reads=0` — the class is gone, not
hidden.

**A heap view's records start at its own first element.** The live pipeline-6
vertex program reads a 64-byte record table through a root descriptor-table
handle (root constant dword 8 = `0x400` is a handle, not a slot index into the
view-address table). The resolved table is an Srv view of 128 bytes: two
64-byte records whose first dword is `1.0`. The translated table now carries the
view's own range (`FirstElement * element`, `NumElements * element`) rather than
the resource base and full length, the same rule the reference path already
used. The M4 Max proof pairs a fixed case (`right_edge=0 interior=64/64`) with a
control that drops the view's offset and extrudes to the last column
(`right_edge=64`), under `MTL_DEBUG_LAYER`. This is a general correctness fix
for every heap buffer view with a first element; it is not yet the frame-180
fix, because that draw's view starts at element 0.

**The consent page is a form, not a scroll.** A full-frame luma grid (now an
opt-in probe diagnostic) and a single-frame inspection showed the page: a
`PRIVACY POLICY` acknowledgement box, a `Privacy Policy` link, a `TERMS OF
SERVICE` box and a `Confirm` button that receives the focus. Pressing Confirm
with unchecked boxes does nothing, which is the Cycle 38 deadlock: the old
driver scrolled the d-pad through the legal page and never selected anything.
The adaptive driver now keys on the page's stable frame CRC and presses
Up, A, Up, Up, A, Down, Down, Down, A, then holds A. `VICTORY_KEYS` also accepts
an optional bounded hold (50..5000 ms, default 200 ms) so an unattended run can
hold a scroll. Boot #94 pressed the full sequence, the page left the screen, and
the title compiled its loading path: pipeline ids reached 368, 371 host
translations, 236 compute pipelines, 228 observed, 2,268 presented frames and
11,295 submissions with zero D3DMetal modules or fallbacks. It then wrote to
address 0 at `victory-image+0x23cf683` and exited 5. Two later boots of the same
sequence at the tagged HEAD stayed on the page (`crc f9db2747306a669f`, 20
pipelines), so the crossing is not yet reproducible on demand: a focus reset or
a dropped press can leave a box unchecked. A focus-confirmed sequence that
re-saturates to the first item before each selection and verifies a frame-CRC
change per toggle is the named next input. The crash reproduces whenever the
page is left, so it is not an input artifact: it is the next
blocking fault on the loading path.

**What is still open.** Frame 180 is still bit-identical: `frame_crc
16236237352620583503`, `diff_bounds [2461,2044,3839,2104]`,
`right_edge_diff_pixels 39`. Three measurements narrowed it without closing it.
The live vertex program reads a table handle from user-data dword 8 (`0x400`),
shifts it right by five to a descriptor index, and loads four 16-byte rows from
that descriptor: row0 and row1 go to the texture coordinates, row2 and row3 are
the clip coefficients, and the console's `v_fma_f32` selector maps an 8-bit
`COLOR1.z` to `4b+0..4b+3`. The emitted translation is semantically identical.
An out-of-bounds bound was measured and falsified: 1024 rows is bit-identical to
the baseline; 8 rows changes the frame, so reads past a two-record view do
influence it but the view is not truncated by the translation. The heap-base
hypothesis was also measured and falsified: the guest view heap has
`gpu_base=0xdf60000 stride=32`, the producer writes its own translated heap
offset (`0x400` = index 32) and places the same run at index 32, so the shader's
index is right and nothing needs re-basing; a hardware proof pairs the correct
index (`right_edge=0`) with a rebased-zero control (`right_edge=64`). The next
measured input is the bound glyph-record descriptor itself: the only live Srv
table carries two identity records while the selector indexes up to record 255,
so the descriptor's `FirstElement`/`NumElements` (or the `buffer_range` decode)
is the leading candidate. The deep path also exposes 224 pipeline registration
refusals, dominated by the legacy converter rejecting compute shaders while the
modern converter is unavailable, and 49 compute dispatches refused with
`UnknownHandle`. Those, not the consent page, are the next gates.

**Verification.** Boot #94 crossed the consent page and compiled the loading
path before the crash: 371 host translations, 236 compute pipelines, 228
observed, 2,268 presented frames, 11,295 submissions, host p50/p95/p99
`0.009/6.44/6.923 ms`, zero D3DMetal modules or fallbacks. The full regression
passed 95 of 95 steps with 2,004 Rust passes, zero failures and zero `PARTIAL`
skips, including the new bindless offset proof, the sampler-heap converter
roundtrip, the consent key parser tests and both 120-frame preboot runs.

## Cycle 40 — Copy geometry, the converter's lost class, a reach that measured wrong, and consent on demand

Cycle 40 took the four gates Boot #94 left and closed two and a half of them:
compressed-texture copies now work, the compute refusals finally name
themselves, and the privacy page is crossed deterministically (2 of 2 boots, one
attempt each). The fourth measurement falsified the leading descriptor
hypothesis instead of closing it, and that negative result is recorded below as
one.

**Consent is now a sequence with a known cursor.** Cycle 39 crossed once and
then could not repeat it, and two Cycle 40 attempts found both reasons by
measurement rather than by another key permutation. The focus ring **wraps**:
the page has four focusable items (privacy acknowledgement, policy link, terms
box, Confirm), so re-saturating with six Ups from Confirm lands on the policy
link and the following press toggles nothing — that was the whole of the first
failure (three `privacy press dropped` lines, exit 7). And the page **animates**:
under one static focus the probe read four distinct frame CRCs alternating, so a
CRC change cannot prove a key landed and per-key verification is not available
on this page. The driver therefore never re-saturates — the consent page's own
CRC is the one state whose cursor is known (both boxes unchecked, Confirm
focused) — holds each key long enough for the guest to sample the input page on
at least one frame, and verifies the *outcome*: the page must leave that CRC
after Confirm. A retry is allowed only when the page reads that CRC again, which
by construction means both boxes are unchecked, so a retry can never untick a
box; a partial state stops the driver instead of pressing blind. Measured on two
consecutive deep boots: crossing on attempt 1 in both, at frames 2220 and 2160.

**Copy geometry stopped asking the attachment table.** The live refusal
`mtl_format=130 error=not supported: texture format is unsupported for render
attachments` came from a `CopyTextureRegion`: the copy path resolved a texture
through the render-attachment format helper, whose format set is the formats a
render pass may write. Copy and blit now read geometry and the raw
`MTLPixelFormat` (never refusing a format) and compare raw formats for
compatibility, while the attachment path keeps the fail-closed helper and still
refuses an unmodelled attachment format by name. BC1 (`mtl=130`) and BC7
(`mtl=152`) copies move exact bytes on the M4 Max with zero refusals, and a
`BC1 -> BC7` pair still refuses by name.

**A copied texture is registered, but registration never decides the copy.**
The two remaining `UnknownHandle` copies were textures that are only ever
copied: creation registers GPU-write targets, and the first table bind and the
first attachment bind never happen, so nothing had registered them. The copy
path now sends the same kind-8 registration the table and attachment paths send,
before the command is pushed. The first form of this made an undescribable
handle fatal, which the pre-boot gate caught immediately: its own textures are
registered by the harness, so frame 0 aborted and both runs reported zero
frames. Registration is now best-effort — an unresolvable or inexpressible
handle is counted and named and the copy proceeds, and the host's own
`UnknownHandle` remains the refusal for a handle it really does not know. Boot
#94's three `UnknownHandle` refusals are gone; the copies now resolve and are
refused one layer later by the format-pair rule (below), which is the next gate.

**The converter's class was hidden by a 70-character head cut.** Every refused
compute pipeline in the deep path reached telemetry as `IRCom…` because the
combined legacy/MSC reason kept only the head of the legacy half, and the class
sits at its end. The line now keeps the head *and* the tail, elides only the
middle, and stays inside the pool's telemetry bound; the `IRError` payload is
path-scrubbed before it is bounded, so a long converter temp path can no longer
spend the budget and lose the class. Measured on the next two boots, the 224
refusals are three named classes: **3,204 payload hits** of `symbol(s) not found
for target 'air64-apple-macosx15.0'` at the AIR link, **241** of `referenced
from: main in program_object_N`, **25** of a forward-thread memory-model refusal,
and **14** naming Xbox driver-library helpers (`xbox.V_ALIGNBYTE_B32`,
`xbox.global_load_dwordx3_with_cache`). The dominant class is not an emission
bug: the title's DXIL calls driver-library helper functions that the converter
does not provide, so the AIR link has nothing to resolve them to. Supplying that
helper surface is the next compute gate; the cache question is closed (the
shader cache's key already contains the emitter's source hash, so no
pre-Cycle-37 entry can be served) and is pinned by a test.

**The descriptor reach measured wrong on the live frame.** Cycle 39's leading
candidate was that the glyph-record view declared two records while the shader
indexes further. The fix — carry the buffer's real end while keeping the view's
first element — is correct in the console's terms and its synthetic proof pairs
`right_edge=0` with a `right_edge=64` control. On the live title it changed
frame 180 and did not close it: `right_edge_diff_pixels` moved 39 → 86 on two
boots and to 151 on a third, with three different frame CRCs, so the frame is no
longer bit-stable. Reverting the change and re-measuring produced the *same*
frame (86, identical CRC), which proves the widening is frame-neutral here and
that the frame change comes from the now-working compressed-texture copies
populating content that was previously refused. The change is kept — it is the
console's own reach semantics, it is counted, and its control keeps the
pre-fix result — but it is not the extrusion's cause, and the frame-180 probe
must be re-baselined against a frame that now carries real texture content.

**Deep path.** Two boots, both crossed consent on the first attempt: 404 and 417
host translations, 224 refusals in both (identical class mix), 267 and 280
compute pipelines registered, 49 and 93 compute dispatches refused, 4 and 5 host
refusals now all `invalid-argument`, zero `UnknownHandle`, zero D3DMetal
modules or fallbacks, host p50/p95/p99 `0.007/6.517/7.063` and
`0.007/6.518/7.052 ms` over 2,391 and 2,337 presented frames. The guest still
exits 5, but the fault changed shape: the write to address 0 at
`victory-image+0x23cf683` is no longer observed, and the run now ends on a read
fault at a non-null title address. That is the next exact fault, not a
regression.

**Verification.** Regression at the integrated head: 109 of 109 steps, zero
failures, zero `PARTIAL` skips, including the new descriptor-range, BCn copy and
cache-identity proofs, the extended converter roundtrip (31 construct cases
through both the converter and the host's pipeline-state stage), the
scrub-before-bound reason tests, and both 120-frame pre-boot runs with an
unchanged model checksum.

## Cycle 41 — The helper class is not ours, legal copies land, the mesh maximum, and a range that was an end

Cycle 41 attacked the three deep-path blockers Boot #99 named and found that one of them
was not the class the evidence had been pointing at.

**Copies.** The three host refusals in Boots #98/#99 were legal console copies, not
mistakes: `R32G32_UINT` (8 B/texel) to `BC1_UNORM` (8 B/block), `R32G32B32A32_UINT` (16 B)
to `BC3_UNORM_SRGB` and to `BC7_UNORM_SRGB`. The guest type-puns a compressed surface as an
uncompressed UINT surface, so one source texel *is* one destination block and the byte
counts agree — `uncompressed_width == ceil(compressed_width / 4)` in each axis. The copy
path now classifies every pair into four relations instead of demanding equal
`MTLPixelFormat`s: **identical** (the old fast path), **view relabel** for a linear/sRGB
family pair, copied through a `newTextureViewWithPixelFormat:` view of the source (the
registry texture is never relabelled), **texel recast** for the UINT/BCn pair, copied on the
same `MTLBlitCommandEncoder` through a transient buffer with a 256-byte row pitch, and a
named refusal for everything else. No CPU staging, no readback, no `waitUntilCompleted` on
the live path. On M4 Max under `MTL_DEBUG_LAYER=1` with zero validation errors: 2048/2048
bytes for `R32G32_UINT` to `BC1`, 4096/4096 for both 16-byte pairs in both directions, and
the linear/sRGB pairs for `RGBA8`, `BGRA8` and `BC1`; `BC1 -> BC7` and a source that is not
one texel per block still refuse by name. The three live refusals did **not** recur in
Boots #100/#101, but the recast relation was not exercised by the deep path either
(`texel_recast=0` observed live), so the live claim is "the refusals are gone", not "the
recast path ran in the title".

**Mesh threadgroup maximum.** The refusal was
`Kernel specified max total threads per threadgroup (128) must match compute pipeline
specified max total threads per threadgroup (32)`. The descriptor was being written with the
D3D `DispatchMesh` threadgroup size instead of letting Metal resolve the kernel's own
`[[max_total_threads_per_threadgroup]]`; both builders now leave the descriptor maximum at
its default, read the resolved maximum back from the `MTLMeshRenderPipelineState`, and
refuse a draw above it by name (`mesh draw threadgroup size 128 exceeds the shader's
declared max total threads per mesh threadgroup (32)`). Proven at base and with the fix on
hardware in both the content-hashed and legacy registration paths. Live, this removed the
retry storm completely: `mesh PSO could not be registered` went from **2,819** (Boot #98c)
to **0** before the session ends, and mesh pipelines now register and draw by name.

**The `xbox.*` helper class is not ours, and it is not what the converter is complaining
about any more.** The measured work this cycle: `xbox.` occurs nowhere in `crates/**/*.rs`;
a new sweep translates every opcode of every ISA table (546 emitted modules) and finds
`helpers=0`; the converter dylib itself contains no `xbox.` in ASCII or in its embedded
bitcode, so the name can only travel inside the module handed to it. Both named classes
(`V_ALIGNBYTE_B32`, `global_load_dwordx3_with_cache`) lower inline to standard DXIL and now
convert with status 0 through library, kernel and compute pipeline state. What the converter
*says* changed between boots: Boot #94's `'xbox.V_ALIGNBYTE_B32', referenced from: main`
does not appear in Boot #101 at all — `referenced from:` occurs **0** times in 54,766 lines.
Instead the refusals retain a path-only payload (`legacy: status 1: conversion failed:
<path>`) with `msc: MSC unavailable`, plus the 26-hit forward-progress class
(`Undefined: Shader might rely on forward progress / thread`). The regression is named, not
hidden: the retained payload of the in-process converter is now a single redacted token, and
naming that class needs a bounded capture of the in-process error, which is Cycle 42's first
diagnostic job. A count-only census at the conversion choke point (both the in-process and
the pool-worker paths) prints `xbox_helpers=…` whenever a refused module carries one, so the
class cannot go unmeasured again.

**A range that was an end.** Boot #100's first new failure was
`root view bound … offset=5368512512 length=65536` becoming a **5,368,578,048-byte** range:
exactly `offset + length`, an end offset used as a length, past the wire's 4 GiB limit. The
producer now emits the view's own aligned start plus its byte length (the 0–3 byte rounding
residual rides in `ROOT_VIEW_OFFSET`), and a range the wire cannot carry is refused by name
and counted. The 5.37 GB offset turned out to be a legitimate 64 KiB share-file page offset
(81,916 × 65,536), not an unrebased small address.

**One refused submission must not kill a session.** That encode refusal consumed wire
sequence 11,194, so the next frame looked like a gap and the host closed the session
(`expected 11194, got 11195`). Sequences are now committed only after a whole batch is proven
encodable, and the host answers a zero-command skip as a defined local refusal that advances
`local_refusals` without moving `refused_submissions`. Boot #101 measured **0** transport
failures and **0** sequence mismatches across 11,617 host frames, so the session now survives
what used to end it.

**Boots.** Both crossed consent on attempt 1. Boot #100 (`28da6cae`): 2,264 frames,
`p50/p95/p99 = 0.007/6.094/6.66 ms`, zero pre-death pipeline refusals, zero copy
`invalid-argument`, then the range refusal and the session close. Boot #101 (`761839b6`):
2,333 frames, `0.007/6.582/7.132 ms`, **669** host translations (404 in Cycle 40), **334**
compute pipelines registered (267 in Cycle 40), 55 refusals, 10 host refusals
(`invalid-argument` 1, `missing-pipeline` 4, `registration` 4, `unknown-handle` 1), zero
D3DMetal. The title still exits 5.

**The fault, now with a sharper correlation.** The write to address 0 at
`victory-image+0x23cf683` is unchanged and is **not** a consequence of the host leaving:
Boot #101 kept its session to the end and still faulted there at frame 2,334, immediately
after a batch of compute pipeline registrations (ids 664–666) and shader translations, with
no stall and no transport error. The `dbghelp.dll` read fault is secondary (Wine's crash
report recursing through its own stack). The leading hypothesis is now narrow and testable:
the title dereferences a compute pipeline object that Victory refused to create. A refused
compute PSO should hand the title a valid, fail-safe object rather than a null one; that is
Cycle 42's first rendering task.

**Verification.** Regression at the integrated head: every step green, zero failures, zero
`PARTIAL` skips, including the new recast/view-relabel proof (twice, once under Metal API
Validation), the mesh threadgroup proof (twice), the helper roundtrip, the sequence-integrity
protocol test and the root-view range proof, plus both pre-boot gate runs.

## Cycle 42 — The helper class named and closed, a fail-safe object that was not the fault, and ten host refusals down to three

Cycle 42 attacked the two things Cycle 41 left open: the unnamed 3,434-refusal converter class, and
the belief that the `+0x23cf683` write-to-0 was the title dereferencing a refused (null) pipeline
object.

**The fault was not a null object.** All four creation slots (`CreateGraphicsPipelineState`,
`CreateComputePipelineState`, its console variant and the stream form) already built a `Pipeline` on
every path, so `S_OK` with a null object was impossible; Boot #101 logged zero unknown-interface and
zero missing-method calls. The fail-safe state is added anyway: a refused PSO carries
`Refused { reason, class }`, `SetPipelineState` refuses it by name without naming an unregistered
host id, and `Dispatch`/`Draw` on it increment `compute_dispatch_refused`/`draws_refused`. Refusal
accounting was corrected where it doubled and where a root-layout-witness failure went uncounted.
Live this changed nothing at the fault: Boots #102b and #103b still fault at `+0x23cf683` at about
frame 2,330 with the object non-null throughout. The remaining leads are title-side — a ready flag
written through the title's own per-PSO slot for a PSO whose registration was refused (H1), or the
zero 32-byte inline packet at `PSO+0x10` executed instead of copied (H2).

**The class, finally named.** Cycle 41's conclusion that the helper class "was not ours" rested on a
literal `xbox.` scan of the source and a census of *emitted* modules; both were blind to the module
actually being converted. Unmasking the retained converter payload — paths stripped before the
200-character bound, the whole 4 KiB text behind `VICTORY_CONVERTER_REASON_FULL` — named it on the
first boot: `IRCompilerAllocCompileAndLink failed (IRError code 13): Error linking metallib:
Undefined symbol(s) for architecture 'air64': 'xbox.BFI', referenced from: main`. The DXIL handed to
the converter declares and calls console driver-library helpers; the console driver defines them and
Apple's converter has none. 32 distinct names across the 26 captured modules, led by `BFI`,
`global_load_dword_with_cache`, `LaneSwizzle.i32`, `V_PK_MAX_F16`, `Med3_U32`, `Med3_F32`,
`s_load_dword_with_cache`, `global_store_dwordx3_with_cache`, `global_atomic_add`,
`TypedLoad.i32`, `Min3_F32` and `Ballot64`.

**The fix is a selection, not a rewriter.** Every captured container also carries the console GFX10
program (`XDAT`), and the emitter already lowers that program to standard DXIL that names no helper.
`select_stage_program` now prefers the emitter's translation for exactly this class
(`xbox_helpers::needs_console_isa`, which excludes the `xbox.compiler.options` metadata key), and
only when a usable translation exists: every other real-DXIL module keeps byte-parity pass-through,
and a helper module with no translation still reaches the converter, which names the symbol.
Measured with the real converter: raw modules **0/26** converted; the same containers through the
ISA path **26/26** converted with non-empty metallibs.

**The host refusals.** Boot #101 answered 10 (`missing-pipeline` 4, `registration` 4,
`invalid-argument` 1, `unknown-handle` 1). The four `registration` refusals were translated heap
slices arriving before the pipeline that declares them; they are deferred until the pipeline
selection and applied then. The copy and unknown-handle classes are validated before encoding (an
unregistered handle, a box past the source), and the colour class is served by opening a linear
attachment as the pipeline's sRGB/linear twin when the wire carries no view format — a genuinely
unservable shape (a non-twin format) still refuses by name. Boot #103b answered **3**
(`invalid-argument` 1, `missing-pipeline` 2).

**Two lifetime defects the boots exposed.** The first Boot #102 segfaulted at teardown: `prepare_v3`
owned the twin-view map and dropped it before the caller encoded prepared segments that hold raw
`MTLTexture` pointers. The map is returned and held across encoding (ADR-168); Boot #102b then
exited 0 and wrote telemetry. A second, intermittent crash remains open: one run in four died in
`sync_residency → add_texture_raw → objc_msgSend` with an invalid isa, a Metal object lifetime bug
no test reproduces yet. It is recorded as an open risk, not claimed fixed.

**Boots.** #102b: 2,329 frames, `0.006/6.351/6.966 ms`, 5 host refusals. #102c/#102d: the class
named, then 26 refused modules captured with their symbol lists through an opt-in dump outside the
repository (bounded, deduplicated, never committed). #103b: **2,330** frames,
`0.006/6.35/7.006 ms`, **681** host translations, **347** compute pipelines, 74 refused dispatches,
**3** host refusals, **zero** `Undefined symbol` lines and **zero** `compute stage translation
failed` lines (3,460 in Boot #101), zero D3DMetal, and a full-frame probe at frame 1800 with 4,433
unique RGBA values spread across the whole frame.

**Verification.** Regression at the integrated head: 135 steps, **0 failures**, 0 `PARTIAL` skips,
including the new fail-safe PSO unit suite, the nine-case host-refusal hardware suite under Metal
API Validation, the unmasked-converter roundtrip, the helper-class conversion harness, both boot
runners' hygiene checks, and both pre-boot gate runs (`--runs 2`, PASS).

## Cycle 43 — BC mip tails, depth-only mesh variants, and fence ownership

- **ADR-169 — BC recasts at mip edges.** Compute the compressed extent in
  blocks from the remaining mip extent after the block-addressed origin.
  Both staging hops use ceiling block counts, including a partial last block.
  Oversized boxes and incompatible storage widths still refuse. Metal API
  Validation on Apple M4 Max verified full-level copies and byte-exact
  RGBA32_UINT → BC7 → RGBA32_UINT round trips at 2×2 and 1×1 mips.
- **ADR-170 — Depth-only mesh variants.** A content-hashed mesh pipeline with
  color and depth formats can build a second Metal state without color
  attachments. Bind it only for a depth-only pass when it exists. Validate
  depth and sample count through the normal pass check. Retain the fragment
  function and its bindings to preserve depth output, discard and side
  effects. Metal API Validation verified that fragment depth 0.25 landed inside
  the triangle and the uncovered depth remained 1.0.
- **ADR-171 — Residency ownership.** Move the owned texture view into device
  state, retain newly resident objects through their owner, and keep stale
  textures alive through the native removal commit. Prune only when the
  tracked command buffers have retired. A 128-cycle replacement test exercised
  the native set. Neither live boot reproduced the prior invalid-isa crash.
  Its original cause and long-run stability remain unconfirmed.
- **ADR-172 — Pending fence ownership.** Native queue signals hold a fence
  reference while waiting for the shared completion watermark and release it
  on completion or session reset. The shared-page test releases the caller's
  reference while the signal is pending. A pre-encode refusal remains an
  error. A committed buffer that retires with a GPU error advances the
  completion watermark and increments the GPU failure count. Native queue
  `Wait` and device-removal reporting still lack the reference backend's
  dependency and status paths.

Both 240-second-budget boots crossed consent with a 300-second outer guard.
The native backend recorded 72 recasts and zero recast-extent or
pipeline/pass color-format refusals in each boot. Neither original refusal
reason recurred. The new refusals included five stale compute
descriptor-table selections on pipeline 28, wire set 1. The host census
classified these as `missing-pipeline` even though the detail named the
descriptor table. Boot 104 also reported one graphics root-signature mismatch
and one unknown buffer from a buffer-to-texture upload.

| Metric | Boot 104 | Boot 105 |
| --- | ---: | ---: |
| Presented frames | 2,278 | 2,336 |
| Full probes at or after frame 2,400 | 0 | 0 |
| Host translation successes | 697 | 715 |
| Compute pipelines registered | 360 | 377 |
| Compute registration refusals in guest log | 86 | 106 |
| Host submission refusals | 7 | 5 |
| Encoded draws / indexed draws / mesh dispatches | 8,540 / 47,714 / 13 | 8,671 / 47,829 / 12 |
| Compute dispatches encoded / refused | 2,681 / 185 | 2,728 / 202 |
| Host submit p50 / p95 / p99 (ms) | 0.006 / 4.564 / 5.095 | 0.006 / 4.458 / 5.033 |
| D3DMetal fallback count | 0 | 0 |

Both boots ended on the null write at +0x23cf683. The last 50 timestamped
GPU/HLE records for each fault are preserved in the local cycle evidence.
They show PSO registration and bindings, including successful compute
registrations near the exception. The last logged host refusal was 19.1 s
before the final timestamped record in Boot 104 and 30.1 s before it in Boot
105. The fault-adjacent records contain no fence or storage event that
identifies the faulting thread's dependency. The
reference and native guest both use a zero inline PSO packet, so that shared
implementation detail alone gives no differential. Compute translation still
fails closed for cross-half masks where neither half can rendezvous safely.
The post-consent loading and 3D gate remains open.

Regression passed all 138 steps with zero failures and zero PARTIAL skips.
The preboot gate passed both runs. The Metal library ran 798 passing tests,
the shader suites 332, and the GPU library 585. The existing ignored tests
kept their recorded status. Both GPU locks were free, and the host, guest,
input driver and temporary boot directories had cleared at exit.

## Cycle 44 — Native pipeline preparation before first bind

- **ADR-173** starts native PSO registration at creation once a live Wire v3
  session exists. Three background workers share a bounded queue and up to
  three authenticated pipeline connections. A first bind can claim queued work
  or wait for that PSO's in-flight result. The host compiles Metal PSOs outside
  its device-state lock and publishes the resulting handle and ABI together.
- **ADR-174** fingerprints the worker and converter inputs in the existing
  metallib cache key. Cache reads verify the reflection checksum against the
  metallib digest. Atomic publication keeps concurrent readers from seeing
  partial files. The host reports disk cache hits and misses separately and used
  eight converter workers on the M4 Max. Win64 forwards translation directly
  to the live host when a share directory is configured.
- **ADR-175** counts a planned compute descriptor-table selection as inert when
  its receiving slot is absent. Declared slots still undergo kind and shape
  validation. Version 2 and 3 registration accept a depth-only mesh pipeline
  with an optional object stage, and the guest omits color blend state for it.

The prior boot already recorded 1,039 shader disk-cache hits and 16 worker jobs.
This made library loading and Metal PSO creation relevant to the watchdog even
when conversion was cached. During this cycle, Boot 106 fired at guest frame
2,146 after presenting 2,145 frames. Boot 107 fired at guest frame 2,296 after
presenting 2,295 frames. The first-bind log spans at the failure frames were
31.33 and 31.32 seconds. The converter fingerprint changed with a rebuild
between these boots, invalidating the intended warm comparison. Both crossed
consent and reported zero D3DMetal loads.

| Boot | Presented | Watchdog frame | Disk hits / misses | Host PSOs registered / refused | Host submission refusals | Present interval p50 / p95 / p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 106 | 2,145 | 2,146 | 1,595 / 1,594 | 1,758 / 75 | 6 | 33.319 / 56.299 / 766.545 |
| 107 | 2,295 | 2,296 | 1,581 / 1,633 | 1,727 / 75 | 3 | 33.338 / 35.018 / 110.282 |
| 108 (fresh cache) | 2,300 | 2,301 | 1,692 / 1,673 | 1,908 / 10 | 1 | 33.323 / 34.310 / 63.463 |
| 109 (same binaries, warm) | 2,378 | 2,379 | 3,784 / 613 | 2,389 / 121 | 4 | 33.338 / 34.520 / 65.159 |
| 110 (warm) | 2,249 | 2,250 | 4,450 / 431 | 2,661 / 129 | 5 | 33.322 / 34.304 / 64.512 |

The watchdog remained at
`+0x23cf683` in all five boots, and the first-bind spans in Boots 108 and 109
were 31.05 seconds and 30.93 seconds. Boot 109 crossed the old frame index
and encoded 8,797 draws, 47,916 indexed draws, 2,817 compute dispatches,
and 15 mesh dispatches. All runs recorded zero stale descriptor-table
refusals, zero ABI refusals, and zero D3DMetal loads. No full-frame probe
reached frame 2,400. Remaining refusals include a texture/sampler table on a
path without a converted argument buffer and a mesh PSO with a 36,352-byte
output footprint above the Metal limit.

The next capture needs timing at PSO creation, background-queue entry, first
bind, cache lookup, Metal library load, and Metal PSO creation. Correlating
those timings with the watchdog frame will give a critical-path breakdown.

The final regression passed 142 checks, including 2,127 test passes, two
preboot gate runs, and zero failures or `PARTIAL` results. The M4 Max compute
proof kept a declared sampler table in the ABI while an absent table slot
was inert. The dispatch wrote the exact expected dwords. The depth-only blend
refusal disappeared in Boots 108–110.

## Cycle 45 — Persistent shader and Metal pipeline caches

ADR-176 keeps guest VSH3 translations under a host cache root mapped through
Wine's Z drive. The launcher supplies the default for the Metal backend.
`VICTORY_SHADER_CACHE_DIR` can override the location or set it to `none`.
The translator and runtime option fingerprints still govern reuse.

ADR-177 reserves one authenticated pipeline socket for first bind and one for
each of six prewarm workers. The bounded queue holds 8,192 jobs. First bind
still claims queued work or joins in-flight work for the same PSO. The live
VP3 path already compiles outside the device-state mutex and checks the
registry again before insertion. The guest's VP3 `warm=false` field describes
the guest-side pool path and is hardcoded for host translation. It does not
measure prewarm completion or host cache hits.

ADR-178 adds a persistent Metal binary archive for compute, render, and mesh
descriptors. An immutable loaded archive serves lookups. A separately locked
writer records successful compilations and atomically checkpoints them.
The M4 Max validation test serialized and reloaded a synthetic compute and
render pipeline and required two archive hits.

Boots #111 and #112 ran on the M4 Max at 3840 × 2160 with matched settings
and identical SHA-256 hashes for all three binaries. Both crossed consent.

| Measurement | #111 | #112 |
| --- | ---: | ---: |
| VSH3 hits / misses | 0 / 2,883 | 2,765 / 1,133 |
| Converter disk hits / misses | 16,816 / 4,244 | 22,672 / 1,108 |
| Binary archive loaded | No | Yes |
| Binary archive hits / misses | 0 / 9,729 | 3 / 11,535 |
| Binary archive additions | 9,729 | 11,534 |
| Archive saves succeeded / failed | 24 / 15 | 26 / 20 |
| Host pipeline registrations / refusals | 9,295 / 1,654 | 10,725 / 1,681 |
| Draws / indexed draws | 8,456 / 45,748 | 8,854 / 48,684 |
| Mesh / compute dispatches | 21 / 2,730 | 17 / 2,874 |
| Host refused submissions | 6 | 5 |
| Host telemetry p50 / p95 / p99 (ms) | 0.008 / 4.421 / 4.973 | 0.008 / 4.429 / 5.005 |
| Maximum window presents | 2,274 | 2,344 |
| D3DMetal images or fallbacks | 0 | 0 |

The VSH3 hit rate reached 70.9% in #112. All 2,765 shader keys observed
in both boots hit, and all 1,133 warm-boot misses were new shader keys. Both guests exited with code 5 and fault `+0x23cf683`. Both
hosts saved an archive at shutdown and exited with code 0. The last full
readback was frame 1,800 in each boot. The frame-2,400 gate and live 3D remain
unverified. The host percentiles describe its submission telemetry and do not
establish world frame rate.

The synthetic archive roundtrip and the live archive hit rate diverged.
Reproduce the low hit rate with identical converter-generated functions and
descriptor inputs across fresh host processes, and capture Metal error codes
for archive misses and unsuccessful checkpoints.

The Cycle 45 regression passed all 146 checks, including both preboot
runs, with zero failures and zero `PARTIAL` skips.

## Cycle 46 — Archive fallback and first-bind scheduling

**ADR-179.** Keep the loaded Metal binary archive attached during pipeline
creation and use Metal's normal fallback. The first eight candidates of each
descriptor kind use strict lookup to sample archive coverage. The host counts
verified hits, verified misses and requests whose archive use Metal did not
report. Set `VICTORY_METAL_BINARY_ARCHIVE_STRICT=1` for a full strict census.
The first three lookup failures include the Metal error domain, code and
localized description.

**ADR-180.** Archive recording is opt-in with
`VICTORY_METAL_BINARY_ARCHIVE_RECORD=1`. The live compiler can enqueue up to
8,192 descriptor snapshots without taking a writer lock. A clean host
shutdown processes those snapshots, reports add and serialization errors,
and publishes the archive via atomic rename after successful serialization.

**ADR-181.** Keep the nonblocking 8,192-entry prewarm queue with two
speculative workers. After dequeue and before registration, a worker waits
while a first bind holds the priority guard. A registration already in flight
can finish, including one that a first bind is waiting on. The diagnostic
build logs a per-thread frame summary when accumulated registration time
first reaches one second.

Boots #113 and #114 ran at 3840 × 2160 on the M4 Max. SHA-256 verification
before each boot and after the pair confirmed identical binaries. Both
crossed consent and reproduced guest fault `+0x23cf683` with guest exit 5
and host exit 0.

| Measurement | #113 | #114 |
| --- | ---: | ---: |
| Maximum window presents | 2,231 | 2,354 |
| Last full surface probe | 1,800 | 1,800 |
| VSH3 translation-log hits / misses | 2,517 / 42 | 1,651 / 248 |
| Converter disk hits / misses | 17,005 / 2,188 | 17,924 / 436 |
| Archive verified hits / misses / unchecked | 0 / 24 / 8,061 | 0 / 24 / 7,873 |
| Fault-frame first-bind span (ms) / unique PSO addresses | 30,436.885 / 547 | 30,072.524 / 688 |
| Host pipeline registrations / refusals | 8,340 / 1,654 | 7,793 / 1,738 |
| Draws / indexed draws | 7,986 / 45,713 | 8,727 / 47,598 |
| Mesh / compute dispatches | 11 / 2,292 | 17 / 2,755 |
| Refused submissions / indexed draws / compute dispatches | 124 / 242 / 365 | 5 / 0 / 136 |
| Host telemetry p50 / p95 / p99 (ms) | 0.008 / 4.443 / 5.002 | 0.010 / 4.340 / 4.994 |
| D3DMetal images or fallbacks | 0 | 0 |

The first three compute misses in each boot returned `AGXMetalG16X`
code 3 with “Unable to find function … in binary archives.” The requested
function hashes matched across the two boots. This establishes missing
entries for those requests. The cause of the earlier serialization
failures remains unknown. Neither boot enabled recording or attempted a save.

The fault-frame span is the interval between the first and last logged
first-bind event across guest threads. The five threads that crossed the
one-second diagnostic threshold reported cumulative registration time
between 1,036 and 1,204 ms in #113 and between 1,012 and 1,759 ms in #114.
The highest single completed bind at those snapshots was 259 ms and
1,011 ms, respectively. The logs establish ongoing PSO work through the
stall. Exclusive time spent in socket contention, IPC, the Metal compiler,
and other waits remains unmeasured.

The frame-2,400 gate remained open. The next diagnostic timestamped
slot-zero mutex acquisition, request and reply, host compilation, and
guest fence and storage waits against the pending present and watchdog.

**Boot #115** ran the same windowed path at 3840 × 2160 with the timeline
below. It crossed consent, reproduced guest fault `+0x23cf683` with guest
exit 5 and host exit 0, and presented 2,502 frames. For the first time a
full surface probe landed at frame 2,400.

| Measurement | Boot #115 |
| --- | ---: |
| Maximum window presents | 2,502 |
| Full surface probes (frames) | 60, 180, 600, 1,800, 2,400 |
| Fault-frame first-bind span (ms) | 31,337 |
| Slow first binds (≥ 100 ms) on the fault frame | 337 |
| Summed first-bind time across the five threads (ms) | 82,898 |
| ... of which socket-mutex wait (ms) | 55,108 (66%) |
| ... of which host round trip (ms) | 21,450 (26%) |
| Host pipeline creation, whole boot (ms) | 2,009 |
| Present-thread slow first binds | 0 |
| Guest / host exit | 5 / 0 |
| D3DMetal images / fallbacks | 0 / 0 |

The attribution is decisive. The render thread never entered a slow first
bind; five command-recording threads did, and two thirds of their time was
spent waiting for the one slot-zero socket mutex. Host pipeline creation
totaled two seconds across the boot, so neither archive coverage nor the
Metal compiler explains the stall. A single pipeline socket serialised the
frame.

**ADR-182.** First bind now draws from five authenticated pipeline sockets,
one per concurrent guest thread, with the two speculative prewarm workers
above that range. The host serves at most seven extra sessions beside the
render session, so the pool is sized to fit. A thread keeps its socket for
its lifetime; a transport failure still closes only that socket.

**Boot #116** ran the same windowed path with the pool, crossing consent and
reproducing the fault with guest exit 5 and host exit 0.

| Measurement | Boot #115 (one socket) | Boot #116 (five sockets) |
| --- | ---: | ---: |
| Maximum window presents | 2,502 | 2,308 |
| Fault-frame first-bind span (ms) | 31,337 | 30,420 |
| Slow first binds on the fault frame | 337 | 112 |
| Summed socket-mutex wait (ms) | 55,108 | 0 |
| Summed host round trip (ms) | 21,450 | 23,667 |
| Host pipeline creation ≥ 50 ms (calls / ms) | 3 / 755 | 86 / 85,958 |
| Host pipeline creation, whole boot (ms) | 2,009 | 87,984 |

The socket pool removed the queueing it was meant to remove: no thread
waited for another. The frame did not get shorter, because it moved the
serialization into the host. Concurrent Metal pipeline creation on one
device costs far more per call than serialized creation — the same corpus
produced 86 calls over 50 ms against three — and the extra concurrency
therefore bought nothing. Two conclusions follow: the guest may keep
independent sockets, and the compiler entry point must be serialized.

**ADR-184.** Serialize Metal pipeline creation on the host around the
compiler call only. Conversion and transport stay independent per guest
socket, so a slow translation no longer blocks another thread's request,
while the compiler is entered by one request at a time.

**ADR-185.** Archive coverage, not concurrency, is the load-bearing fix for
a frame that binds hundreds of pipelines at once. Recording is enabled with
`VICTORY_METAL_BINARY_ARCHIVE_RECORD=1` and flushes on clean host shutdown;
the following identical boot resolves those pipelines from the archive
instead of compiling them.

**Boot #121** carried a host-side concurrency counter, so the serialization
point is measured rather than inferred.

| Measurement | Boot #121 |
| --- | ---: |
| Peak concurrent host pipeline requests | 5 |
| Host pipeline requests / total time | 9,887 / 158.6 s |
| Fault-frame slow first binds (frame 2,223) | 202 |
| Fault-frame span (ms) | 30,184 |
| ... summed thread-busy time (ms) | 29,008 |
| ... summed host round trip (ms) | 25,850 |
| ... summed socket-mutex wait (ms) | 0 |
| Peak simultaneous in-flight round trips | 8 |
| Idle time between a thread's own registrations (ms) | 19,109 – 22,837 per thread |
| Guest / host exit | 5 / 0 |

The host serves five pipeline requests at once and eight round trips
overlap, so neither the host nor the sockets serialize the frame. What the
timeline shows instead is that each thread is busy in a pipeline round trip
for only 3–10 s of its 22–30 s window: 19–23 s of every thread's window is
spent between its own registrations. The fault frame therefore carries a
large amount of guest work per pipeline (container assembly, hashing, stage
upload and the frame's own command recording), not a blocked transport.

The 30 s first-bind span of Boots #113–#121 is the signature of that guest
work, not of pipeline transport. Cycle 46 removed the part of it that was an
artifact — 55.1 s of socket-mutex wait — and left the rest to be attributed
with a guest-side profile around the shader pipeline.

**ADR-186.** Keep the archive recorder single-attempt and opt-in. A fresh
archive opened for a retry crashed the host during serialization (Boot #120,
host exit 139), and Metal refuses to pack a render pipeline without a
fragment stage (Boots #117/#118), which the recorder now excludes up front.
Archive coverage cannot shorten this frame in any case: host pipeline
creation is 2.0 s of a 30 s frame, so the archive is a throughput
optimization, not the fix for the fault frame.

## Cycle 47 — where the guest's own 19–23 s per thread goes

Cycle 46 proved the fault frame is guest-side and left it unmeasured. Cycle 47
measures it: a diagnostics-only module (`victory-gpu::guest_timing`) keeps a
per-thread monotonic bucket for each outermost call — pipeline creation, one
recorded command, one resource creation, one submission, one fence wait, one
DirectStorage submission, one texture upload — plus nested buckets for hashing,
spilling, translation, state building, stage upload, `xmem` range resolution,
descriptor translation and Victory lock waits. A gap of one second or more
between a thread's own first binds, or between presents, emits one structured
line with the gap, the Victory share, the processor time in the same window
(from `GetThreadTimes`) and the unaccounted remainder, at most once per thread
per frame.

The first boots with the buckets (all windowed 3840 × 2160, zero D3DMetal
images):

| Boot | Change under test | Presents | Fault frame |
| --- | --- | ---: | --- |
| #123 / #123c | buckets only | 2,288 / 2,308 | 2,289 / 2,309 |
| #123b / #123d | same binary, next boots | 5,031 / 4,943 | no fault |
| #123h | same binary, next boot | 5,060 | no fault |
| #123k | + per-draw state setters | 2,249 | 2,250 |
| #123l | + descriptor-table sub-phases | 2,365 | 2,366 |

Three of the twelve boots ran the whole 180 s window without the fault and
presented about 5,000 frames; nine faulted at 2,226–2,367. The fault is not
simply "the loading frame takes 30 s": it depends on title state that varies
between identical boots.

Attribution on the fault frame (Boot #123l, frame 2,366):

| Thread | Gap (ms) | Victory (ms) | Descriptor binds | … ms | Recorded commands | … ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 10,586 | 11,680 | 1,831 | 10,701 | 3,787 | 11,680 |
| 7 | 8,525 | 3,371 | 656 | 2,531 | 16,034 | 3,371 |
| 3 | 3,537 | 3,639 | 1,355 | 3,537 | 2,301 | 3,639 |
| 4 | 1,622 | 8,373 | 1,415 | 6,367 | 2,906 | 8,373 |
| 6 | 1,286 | 2,565 | 655 | 2,191 | 1,800 | 2,565 |

The sub-phases put the cost inside `Set*RootDescriptorTable`: on thread 5,
7,271 ms of the 10,701 ms is `descriptor_table_typed` (per-entry `resolve` then
`retain` through the shared-memory seam), 2,770 ms is recording the resolved
table on the producer, and enumeration is 18 ms. `xmem` range resolution itself
is only 19 ms of that window (11,782 lookups): the expensive part is the
per-entry lease bookkeeping around it, not the page walk.

Across the whole boot on the main recording thread (Boot #123c): 83.7 s of
gaps, 20.9 s of instrumented Victory time (descriptor binding 1.6 s, command
recording 20.1 s over 126,000 records, `xmem` 2.6 s over 178,000 lookups), and
about 63 s unaccounted. That thread's processor time over the same window is
105 s, so the unaccounted share is work, not waiting: the title's own code plus
any Victory path outside a D3D12 export. Making the guest's Victory work
cheaper therefore shortens the frame; it cannot shorten the title's own work.

**ADR-188.** Account for guest thread time with per-thread buckets that are
exclusive at the outermost call and reported once per thread per frame, rather
than inferring it from bind spans. Work and waiting are separated by the
thread's own processor-time delta in the same window.

A second measured class belongs to the same path: Boot #123l logged 256
`page-index-gap` refusals from the shared-memory resolver in one boot. A
refused range fails its descriptor table, so the draw that named it drops.

### Cycle 47 — the guest cost the profile named, and what replaced it

Two fixes followed from the sub-phase buckets, and every number below is from
a boot with the previous one applied.

**Descriptor-table binding.** `Set*RootDescriptorTable` resolved every entry
through the shared-memory seam (resolve, then retain) on every bind. The
`native_metal::table_cache` serves a repeated bind of an unchanged table from
a bounded, content-keyed entry (2,048 entries, 2 MiB, 4,096 pinned ranges):
the key is the handle, slot, kind, active heap set and the resolved entry
content, so a rewritten descriptor re-resolves; a hit takes no seam call; the
entry owns its pin set and each recording list names a tagged lease that the
queue releases after its completion, so an entry with a live lease is never
evicted and its pins retire exactly once.

| Fault frame | Descriptor binds | … ms |
| --- | ---: | ---: |
| Boot #125, before | 2,550 | 13,249 |
| Boot #127, after | 2,002-4,098 per thread | 216-356 |

**The seam's pin path.** With resolution cheap, the buckets inside the seam
were split: `resolve` is 2.7 µs, taking the lease out of the pending map 2 µs,
but issuing the pin token cost 577 µs and recording the pin 111 µs. Both took
the registry lock, and every retirement held that lock while collecting and
sorting the whole submission map (capacity 4,096) to evict one row. Retirement
now records the id in an ascending retired set, so eviction is one bounded
removal in id order, and issuing the token and recording the pin share one
critical section.

| Seam, Boot #126 → #127 | Before | After |
| --- | ---: | ---: |
| Pin tokens issued | 9,175 | 17,285 |
| Time issuing a token (ms) | 5,293 | 21 |
| Time recording a pin (ms) | 1,015 | 9 |

**What is left.** Boot #127's fault frame still spans 29.6 s, and it is no
longer guest bookkeeping: it is 337 lazy pipeline registrations at 54-207 ms
each across five threads, i.e. the host round trip and the compile behind it.
The guest's own recorded work on that frame is now 0.2-0.4 s of descriptor
binding per thread and 4-23 s of pipeline registration. Breaking the 30 s
watchdog from here needs the registrations to overlap with the frame, not to
be cheaper to record — the prewarm workers are the measured place to look
next, since a first bind pauses them while the loading frame binds
continuously.

**ADR-189.** Serve a repeated descriptor-table bind from a bounded,
content-keyed cache whose key is the resolved descriptor content, and give the
cache the pins while lists hold tagged leases; never key on the handle alone.

**ADR-190.** Keep retirement's eviction proportional to what it evicts: a
retired id goes into an ascending set, and a pin token is issued and recorded
in one critical section. A 4,096-row scan and sort per retirement is not
affordable at 18,000 pins per frame.

One assumption is worth stating because the cache depends on it: a table's
resolved descriptor content identifies it. A title that reuses one guest
address for a different share allocation while leaving every descriptor word
identical would be served the old binding. No boot has shown that shape, and
the fix is cheap and known — fold the resolver's view epoch into the key —
but it belongs in the cycle that measures how often views change, not in one
that assumed they do not.

## Cycle 48 — what the host actually spends on a pipeline registration

Cycle 47 left one sentence as the next lead: the fault frame is 337 lazy
pipeline registrations at 54–207 ms each, i.e. "the host round trip". This cycle
measured the round trip instead of assuming it. Two diagnostic boots carried 15
monotonic buckets: the whole kind 4 request, the share-directory read, the
converter pool call (split again into key, disk-cache hit and worker dispatch),
`newLibraryWithData`, `newFunctionWithName`, the archive check and record, the
per-key compile-shard wait, the device state lock, `MTLCreatePipelineState*`,
the serialized-compiler wait and the reply write. The guest gained prewarm
counters (queued, started, completed, paused events/total/max) and a lazy/waiting
split on every first bind, so "prewarm starvation" is a number rather than an
inference.

| Boot #130b, host, 9,412 requests | Total | Count | Per call |
| --- | ---: | ---: | ---: |
| whole request | 171,854 ms | 9,412 | 18.3 ms |
| **converter pool** | **170,952 ms** | 9,412 | 18.2 ms |
| — content key | 106 ms | 18,192 | 0.006 ms |
| — disk-cache hit (metallib + sidecar) | 1,309 ms | 18,192 | 0.07 ms |
| — worker dispatch (uncached) | 85,445 ms | 2,232 | 38.3 ms |
| `newLibraryWithData` | 116 ms | 14,711 | 0.008 ms |
| `newFunctionWithName` | 25 ms | 14,711 | 0.002 ms |
| `MTLCreatePipelineState*` | 1,001 ms | 7,875 | 0.13 ms |
| device state lock | 4,269 ms | 7,762 | 0.55 ms |
| archive check | 3 ms | 7,851 | — |

99.5 % of the host time was the converter pool, and *not* the parts the cycle
had planned to cache: a library load is 8 µs and a pipeline creation 130 µs.
The pool's own counters made the second half plain: 15,960 cache hits and 2,232
worker dispatches, and the miss count was ~2,200 on **every identical boot** even
though each boot stores what it translated.

**The cache was capacity-starved, not broken.** The entry cache held 6,035
`.vce` files totalling 268,410,076 B against a 256 MiB bound, i.e. it filled to
the bound and evicted on every put; the working set it was asked for is about
8,267 distinct keys. The reflection sidecars next to the entries (22,254 of them,
16,219 orphaned by evictions) were outside the budget entirely, so they only
grew. `probe` now names why a read missed (`entry missing`, `entry invalid`, key
mismatch), and the counters closed the question in one boot: 0 invalid, 0
mismatched, everything missing.

| Consecutive boots, identical binary | Cache misses | Pool dispatches | Pool translation time |
| --- | ---: | ---: | ---: |
| #130b, before the fix | 2,232 | 2,232 | 85,445 ms (2,232 calls) |
| #132 | 1,283 | 1,283 | 101,457 ms |
| #133 | 299 | 299 | 37,862 ms |
| #134 | 206 | 206 | 24,970 ms |

The first boot after any host rebuild still pays full translation: the cache key
mixes the converter identity, so a rebuilt translator may not serve an old
metallib. That is the right safety property and it has a cost the next cycle has
to plan for — the warm-boot behaviour only exists between rebuilds.

**Prewarm was starved, but starvation was not the wall.** One boot queued
16,467 registrations, started 8,555, completed 8,553, and paused the workers
8,147 times for 1,911 ms in total (longest 256 ms). The watchdog frame itself was
almost entirely bind-path work (bursts of 15/9, 21/21, 16/13 lazy/total), because
the title creates a pipeline and binds it in the same frame; prewarming can only
move work that already exists earlier. The hard pause is now a bounded allowance
(two registrations may proceed beside active binds; the bind path keeps its
reserved socket slots and never waits on the gate).

**What is still 30 s.** With translation off the critical path the frame did not
move: #134 crash frame spans 30.2 s with 64-88 slow binds per thread. The
remaining cost is Metal's own pipeline compilation, and it is a long tail:
165 creations of 50 ms or more in one boot summed to 43.7 s of compile-lock time
(Render 49 calls / 13.5 s, Compute 17 / 7.1 s, Mesh 99 / 23.1 s, longest 1.41 s).
A loading frame that needs ~100 of those creations cannot fit a 30 s watchdog
while they run one at a time. `MTLBinaryArchive` is the mechanism that skips
them; this cycle proved its first half and measured why its second half is not
safe yet.

**The archive, measured.** With a fresh archive path, recording added 8,192
descriptors and saved cleanly (`add_failures=0`, `skipped_no_fragment=228`,
175 MB, 4.7 s at shutdown); a descriptor Metal refuses at add time is now named
with its class and skipped instead of failing the whole save. Loading that
archive on the next identical boot is the problem: 14,984 requests, a 38 s bind
frame and a host abort inside Metal's own descriptor validation — "Blending is
enabled for render target 2; however, the pixelformat MTLPixelFormatR8Uint for
this render target is not blendable" — in a mesh pipeline. Recording therefore
stays opt-in (`VICTORY_METAL_BINARY_ARCHIVE_RECORD=1`) until the blend-on-integer
descriptor class is refused at registration and the archive is bounded.

**ADR-192.** Bound the translation cache by the bytes it actually retains —
entries *and* their reflection sidecars — refresh an entry's order on a validated
read, and restore headroom in one scan when the approximation crosses the bound.
An in-process memo keyed by the same digest (4,096 entries / 192 MiB, 2.26 µs a
hit) keeps a repeat registration inside one boot off the disk.

**ADR-193.** A prewarm worker waits for a *place*, not for the absence of binds:
a bounded number proceed while binds are active and the bind path never waits on
the gate. A queue that only drains when the guest is idle is not a prewarm.

**ADR-194.** Archive recording is a measurement-gated feature: a save that
succeeds is not a hit, a hit is not a correctness proof, and an archive Metal
cannot validate on load is worse than no archive. Record only behind an explicit
switch until a populated archive has produced a faster identical boot.

The honest summary is that this cycle removed a measured 99.5 % host
misattribution and roughly halved translation, and did **not** break the
watchdog: the frame is now Metal's compile tail, one lock and ~100 expensive
compilations deep. That is the next lead, and it is named with numbers.

## Cycle 49 — Indexed pipeline archives and late loading

**ADR-195.** D3D12 render-target write masks still apply to integer attachments.
The shared Metal blend mapping now disables blending for signed and unsigned
integer color formats and keeps the write mask. Metal validation accepted
render and mesh descriptors with an integer attachment and guest blending
enabled.

**ADR-196.** The previous recorder admitted fast descriptors and the loader
attached the archive to every descriptor. A strict miss also left the archive
attached for the fallback compile. The indexed version records successful
Metal creations of at least 15 ms, timed after acquiring the compile lock.
It skips fragment-less render and mesh descriptors, deduplicates by pipeline
digest and descriptor variant, and limits the archive to 1,024 entries and
less than 32 MiB. The sidecar covers only entries Metal accepted. Temporary
files and atomic renames publish the pair. A content digest rejects mixed
generations and unindexed archives. Unindexed requests bypass the Metal
archive path. Indexed requests use only the strict miss option and detach
before falling back. Both paths pass a null reflection output. The existing
sharded registry already serializes and reuses identical content keys.

**ADR-197.** A post-consent SIGBUS stopped the host in the texture allocation
alias scan. The object census now indexes registration ordinals and allocation
memberships by object pointer, so a lookup checks the two objects directly and
preserves membership across multiple handles.

**ADR-198.** A color-declaring graphics pipeline can run in a depth-only pass
with a matching depth format and sample count. It selects a descriptor variant
with color attachments disabled and the original fragment function retained.
Graphics and mesh depth-only variants compile on first use, avoiding driver
work during registration when the variant is never bound. Metal GPU readback
confirmed the fragment's depth of 0.25 for both paths and 1.0 outside the draw.

**ADR-199.** A copy from D32FloatS8 to D32Float stages the selected float
depth plane through a transient Metal buffer. The two blits share an aligned
row pitch and one command encoder. The path validates the source and
destination boxes and requires single-sample textures. GPU readback verified
the copied depth and the destination area outside the box.

The cold retry wrote 34 entries totaling 7,554,320 bytes with zero archive
add failures. An indexed warm run hit Compute, Render, and Mesh with zero
strict misses. Its driver calls of at least 50 ms summed to 84.389 s across
the run. Recording remains opt-in because consecutive warm runs did not
establish an archive speedup or reach the 5 s compile-tail target.

Two final runs used identical host, guest, and converter binaries with a
2 GiB converter cache budget. They presented 2,440 and 2,437 frames without
the 30 s watchdog firing. Driver calls of at least 50 ms summed to 14.508 s
and 13.393 s across the runs. The first run ended with a clean host exit.
The second returned exit 1 after the peer connection reset at cutoff.
At frame 2,400 the full 3,840 × 2,160 readbacks contained two opaque colors
with 11.1111% of pixels differing from the mode, and one uniform transparent
blue color, respectively. Neither used the fallback clear. Rendered loading
and 3D remain unverified. Late attachment and copy handles and rect-list
draws without a bound position stream remain open.

## Cycle 50: Packed render attachments and pitched uploads

**ADR-200.** Accept B5G5R5A1_UNORM as a color attachment using Metal
BGR5A1Unorm. The texture registration already carried the matching format,
but the render-pass format lookup rejected it as an unknown handle. A Wire v3
clear and copy produced the expected 16-bit pixel value throughout the target.

**ADR-201.** Validate buffer-to-texture uploads against the storage row count
and the final row's actual byte width. Block-compressed uploads advance one
pitch per block row, and mappings can end before the final row's pitch padding.
Mip bounds use a minimum of one texel per axis. GPU readback verified both BC1
block rows at the end of a shared allocation and a negative control refused
the same copy when its source range exceeded the allocation.

The previous two runs returned 192 and 208 refusals across the full run.
Each included 109 rect-list failures. The previous logs identify 36 and 56
unknown-handle replies at render-pass start, 15 and 10 at buffer-to-texture
copies, and one at compute pipeline selection. The attachment diagnostics
also identify 12 and 13 occurrences of a registered format-43 texture. The
capped logs lack a complete per-refusal handle and pipeline mapping.

Two consecutive runs with matching host, guest, and converter hashes used a
2 GiB translation cache budget, the indexed archive, and a 240 s time limit.
The first presented 2,420 frames and logged 9 refusals. The second reached
the 2,340-present trace and its guest recorded 105 refusals before the host
exited with SIGSEGV in the Metal compiler filesystem cache during mesh pipeline
creation. Both runs hit the watchdog. The second logged 40 rect-list draws
without a position stream, 13 indirect rect-list draws, and 37 unknown-handle
replies. Its attachment diagnostics identified a registered format-20 texture
and no format-43 occurrence. The converter binary differed from the previous
cycle, so translation cache warmness differed across cycles.

The 2,400 full-surface analysis produced no result in the first run, which
reached that present. The second run only verified presents through 2,340.
The remaining requested frames begin at 2,430 and were unreached. Native
Metal was active in both runs. Late rendered content and the two-run watchdog
gate remain unverified. Next, recover a repeatable compiler-cache baseline,
identify the format-20 attachment role, and lower rect lists through the
vertex shader output when a position stream is unavailable.

## Cycle 51: R16Unorm render attachments

**ADR-202.** Accept R16Unorm as a color attachment. The refusal logged Metal
pixel format 20, which identifies R16Unorm. DXGI format 20 identifies
D32_FLOAT_S8X24_UINT and already registers as Metal pixel format 260. Keep the
two formats distinct in attachment lookup and exercise both through render
passes and copies. The R16Unorm regression checks the entire copied surface.
The packed depth-stencil regression registers the DXGI format through the
texture registry, clears both planes, and checks the copied depth plane and
untouched destination pixels.

Two 240 s bounded boots used matching host, guest, and converter SHA-256
hashes, a 2 GiB translation cache budget, and no binary archive. They
presented 2,229 and 2,433 frames. Both hit the guest watchdog, both hosts
exited with status 0, and both recorded zero D3DMetal images. The host frame
p50/p95/p99 was 0.007/4.264/4.794 ms and 0.008/4.351/4.873 ms.

The two boots logged three and six submission refusals, respectively. Each
had one buffer-to-texture UnknownHandle with the host's resolution site
classified as buffer. No sampled diagnostic identified a missing texture
format. Texture/sampler argument-buffer refusals numbered two and four.
The second boot had one undeclared graphics root argument. Both runs saw
zero rect-list refusals in the submissions they reached. Direct and indirect
positionless rect-list expansion still require a path through vertex shader
outputs, and the previous refusal counts cannot be compared at matched
coverage.

At frame 2,400 in the second boot, all 8,294,400 pixels were
RGBA (32, 32, 44, 255), with no fallback clear. Frame 2,430 was reached and
its 4,096-pixel probe was black, with no full-surface result. Later requested
frames were unreached. Loading-screen and 3D rendering after frame 2,400
remain unverified.

## Cycle 52: Translation identity, compile priority and persistent root state

**ADR-203.** Key the translation cache by the sources that decide a
translation. The x86_64 converter worker links the whole Metal library, so an
unrelated render or registry edit changed the key of roughly 20,000
translations and the next boot paid a full re-translation (1,353-3,305 worker
dispatches, 109-136 s) for bytes that had not changed. The identity is a BLAKE3
of the worker front end, the converter bridge, the cache encoding, the pool
protocol, the ABI structs and the lockfile; the worker reports the same value
through `--translation-identity` and the host uses it only when the two agree.
A worker that cannot answer keeps the binary hash. The default disk budget
rises to 3 GiB because the resident set past the consent frames was 19,962
entries and 1.4 GB. Misses fell from 3,266 on the first boot of the new scheme
to 249 on the last warm boot of an identical binary.

**ADR-204.** Six prewarm workers, a four-worker allowance beside an active bind
and eleven pipeline sockets — five first-bind and six prewarm — with the host's
session bound raised to twelve. A speculative registration is marked in byte 7
of the version 3 kind 4 header, and the compile gate admits a waiting first bind
ahead of speculative work. The gate counted 1,066 urgent and 14,839 speculative
admissions with 67 yields; total Metal compile time was 26.7 s, with a longest
single creation of 788 ms.

**ADR-205.** Console format 115 (B4G4R4A4) maps to Metal ABGR4 by channel name.
Metal names packed formats from the least significant bit, so render, blend,
sample, clear and same-format copies are exact while a raw upload would rotate
channels. The host stages a `rotate_left(4)` copy for pitched uploads and never
rewrites guest memory; reinterpreting views stay refused. GPU readback proves a
red clear lands in bits 15:12 and that every uploaded texel is rotated, and the
same two proofs pass under Metal API validation.

**ADR-206.** Texture and sampler descriptor tables wait for a pipeline ABI, and
a root view whose planned identity the bound pipeline does not declare waits for
one that does. D3D12 root state persists across `SetPipeline`, so refusing these
dropped whole submissions against the previous pipeline's layout.

**ADR-207.** A converted pipeline's carried rasterizer decides a draw with no
wire state. The state trace reports `rasterizer_applied=2` with
`cull=[none:0,back:2]` from wire and pipeline, and the back/cw pipeline culls the
counter-clockwise fullscreen triangle. Two hardware proofs that pinned the
opposite result and the host daemon's one-error-line test were stale — both were
already failing at the previous tag — and now assert the closed behaviour.

An opt-in diagnostic (`VICTORY_METAL_TRANSLATION_MISS_LOG`) writes one line per
cache miss and dumps the first 64 modules, so two boots can be diffed without
retaining anything in the repository.

Eight 240 s bounded boots used recorded host, guest and converter hashes, no
binary archive and a 300 s guard. None hit the render-thread watchdog; the last
four presented 2,391, 2,532, 2,555 and 2,520 frames and exited on the guest
timeout, with zero D3DMetal images and no unsupported opcodes. Submission
refusals measured 123-149 against 192-208 in the previous cycle at fewer frames,
so the reduction holds at higher coverage. The host frame p50/p95/p99 was
0.005/3.99-4.21/4.94-4.98 ms.

Post-consent pixel content is still not a world frame. The full-surface probe
reports one unique colour at frame 2,400 (32, 32, 44, 255) in both verification
boots, and one unique colour at 2,460 (32, 32, 44, 255 in the first boot, black
in the second). The present trace records 2,448 of 2,520 presents with no
composition copy, every presented surface at `identity_path=never-sampled`, and
zero surfaces targeted by a pass or a copy. One boot reached frame 2,520 with a
two-colour surface covering 921,600 pixels, which is a screen transition, not
drawn geometry. The present path has no bridge from a pass target to the
presented surface for this composition, and that is the next gate.

The top remaining refusal is rect-list topology without a bound position stream
(85 invalid-argument, 52 unknown-handle and 8 missing-pipeline refusals per
boot), followed by copy and dispatch families. Positionless rect-list expansion
through vertex-shader output remains unimplemented.

## Cycle 53: Vertexless rect lists, and what the composition census really said

**ADR-208.** The present-composition census is read only when the bounded draw
tracer is armed. `present.rs` asks the tracer for the final pass target, and
with `VICTORY_METAL_DRAW_TRACE` unset that answer is `None` — so
`composition_source=never-sampled`, `surface_targeted_by_pass=0` and
`identity_path=never-sampled` describe an unarmed channel, not an empty one.
Cycle 52's verdict ("the pass target is never bridged to the presented surface")
was read from that counter. The always-available frame audit answers the same
question with identity: at frame 2,100 it prints a pass target of `rt=1`
aliasing registered surface `0x127330000`, the composite's three-vertex draw
sampling `rt=2`, and a present naming that same texture. The bridge was never
broken; the two unmeasured channels were.

**ADR-209.** A `RectList` draw that binds no position stream is the console
fullscreen shape: three vertices per rectangle and a vertex function that
derives its position from `[[vertex_id]]`. The host refused it and dropped the
whole submission — 70 of 97 invalid-argument refusals, all in the scene window
of a boot. It is now encoded: per rectangle the shader must see ids `4r+0`,
`4r+1`, `4r+2` and the synthesized `4r+3` (`p3 = p1 + p2 - p0`), and the two
triangles `(0,1,2)` and `(1,3,2)` are one index sequence
`4r+0,4r+1,4r+2,4r+1,4r+3,4r+2`. Metal's `[[vertex_id]]` for an indexed draw is
the fetched index value, so that buffer gives the shader exactly the ids the
guest rect list would have; `start_vertex` offsets every id, `u16` is used until
an id passes 65,535, and a list past the rect bound is split into several
encoded draws instead of refused. GPU readback proves the exact pixels: one
rectangle covers its 512 pixels only when the synthesized corner exists, and a
second rectangle proves ids `4..7`. A rect list with a *position stream* keeps
its older expansion and its `p3 = p0 + p2 - p1` corner convention.

**ADR-210.** A GPU-driven rect list stays a named, counted refusal until a
compute pre-pass can rewrite the GPU-resident argument record: the expansion
needs `indexCount = 2 * vertexCount` and the count must not be read back on the
CPU, and the rewrite cannot be interleaved inside an open render pass. The two
identical-binary boots that took the direct path reached 6,794 and 6,801
presents with zero refusals; the boot that took the indirect path stopped at
2,422 with 89 indirect rect-list refusals. That one class is the next gate.

**ADR-211.** Buffer ranges are resolved per consumer, not under one global
four-byte rule. An index range aligns to its element width, a descriptor or root
view is a byte address, and a vertex, indirect or blit range keeps the four-byte
rule it needs. Every miss lands in a bounded `(site, why, allocation,
generation)` census with its exact range, submission sequence and command or
probe opcode, printed once with its total and published as
`buffer_range_miss_census`; the old single 24-line budget hid one whole family
behind another. A buffer-to-texture copy with an unaligned source row is
re-aligned through a host-owned shared staging buffer — host memory only, never
a GPU readback — and the guest no longer rejects those legal offsets. An
unaligned `Uint16` index range at byte six paints 4,096 of 4,096 pixels, a copy
at offset 1,026 lands the exact texels, and a copy that really names a missing
allocation still answers `UnknownHandle` naming
`site=copy-buffer-to-texture why=not-in-session-snapshot`.

The two final identical-binary boots (SHA-256 recorded before and after: guest
`5b4190bf`, host `dc7de777`, converter `d6984b75`) present 6,794 and 6,801
frames in 240 s with zero refused submissions, no watchdog fault, no host exit
and no D3DMetal image. Frames 2,400 through 6,000 carry the same drawn surface:
326 distinct RGBA values, 32 luma buckets, mode `(32,32,44,255)`, 49,100 pixels
outside the mode inside bounds `2461,2044–3839,2104`, min `(0,0,0,255)` max
`(249,249,249,255)`, no fallback clear. That is a real user-interface region on
the presented surface — the first time this path has shown drawn pixels after
frame 2,400 — but it is one static screen: the surface is identical at every
sampled frame, so the title's own load makes no further progress inside the
240 s cap and no world geometry is claimed.

The remaining refusals are, in order of size: indirect rect lists (89 in the
one boot that took that path), then any fall-out from that path. Compute
dispatches are the other standing gap: the guest reports 208,410 attempted and
135,711 refused dispatches over a boot, and 1,856 graphics pipelines refused at
translation with `stage-in-component-mismatch`.

## Cycle 54: The three walls of Boot #168, and what they were made of

Boot #168 (Cycle 53) entered the scene window with 142 refusals and three
named walls: 86 indirect rect lists, 48 `descriptor address not 8-byte aligned`,
and 2,067 pipelines refused before a handle existed, with 135,711 refused
compute dispatches behind them. Cycle 54 attacked all three, then discovered a
fourth wall that had been killing the host whenever the title actually crossed
consent.

**ADR-212 — a wide stage-in element is legal.** The largest pipeline family was
not a count disagreement: the guest and the signature described the same
attributes, and one index fetched *more* components than the shader read. On the
console that is legal (the shader reads a prefix); only the reverse is not. The
comparison now admits `guest >= signature` under its own published word,
`stage-in-wide-match`, so the census cannot merge an acceptance into `match`,
and 1,855 graphics plus 10 mesh refusals at translation become zero in the
measured scene boot.

**ADR-213 — a descriptor value is a console byte address.** Boots 161–166 had
zero descriptor-address refusals under the old global `offset % 4` gate; the 48
appeared only after Cycle 53 removed that gate, so the values were sub-4-byte
typed-view byte offsets, not host alignment loss. The table now refuses only
zero, stores the address byte-exactly, keeps range and provenance enforcement
upstream, and logs one bounded line per non-8-aligned value. The hardware proof
reads the exact bytes at residues 4, 2 and 1 and still refuses a zero and a
past-the-end address.

**ADR-214 — no dispatch is refused anonymously.** The dispatches behind those
pipelines were a cascade: 202,822 attempted minus 70,492 encoded is exactly
132,330, and 132,330 divided by 169 refused compute PSOs is 783 refusals per
PSO. The refusal now carries a bounded per-reason census
(`pso-refused`, `missing-pso`, `threadgroup-unset`, `zero-threadgroup`,
`capacity`, `wire`), a refused compute PSO keeps a named fail-safe instead of a
silently cleared stage, and a zero-group `Dispatch` is the counted no-op D3D12
defines.

**ADR-215 — key the root-argument plan, do not append to it.** 6,632 refusals of
`a root-argument plan is already at its capacity` is about 26 fills of a
256-entry plan, which only a duplicate bind stream produces. The plan is now
keyed by identity with last-write-wins for views and tables and a widened union
for constants. `MAX_ROOT_ARGUMENTS` stays 256; a full D3D12 signature exposes at
most 64 identities, so the cap was never the defect.

**ADR-216 — cross-half wave64 compute stays refused this cycle.** The 169
refused compute shaders do reach lowering; 164 fail in halves (mask-as-data 66,
one-wave LDS 60, cross-half reduction 18, first-lane 13, lane read 3). The
architect consultation (ESC-20261201-061734) held that inserting barriers into
divergent control flow can deadlock and a second-dispatch fallback is not
generally correct for mutually dependent halves, and that an admitted-but-wrong
pipeline silently corrupts culling, Hi-Z and lighting. They keep their own
refusal words; general cross-half execution moves to a separately budgeted
design.

**ADR-217 — one bounded compile session.** Boot #169b crossed consent and the
host died with `SIGSEGV` inside `MTLCompilerFSCache::getElementImpl` while
creating mesh pipeline states; the same signature appears in four crash reports
from the previous cycle, so it is a latent host defect. The registry gate had
covered only the device create call (a 9-thread harness ran 291 library loads
ungated). Every registry creation now takes one reentrant, bounded, counted
compile session, a gate timeout is a named refusal, and every stage library is
held across creation. Boot #170 then crossed consent and completed 2,581
presenting frames with `compile_gate_sessions sessions=17895 nested=17895
peak_active=1 violations=0 timeouts=0 libraries_outside_session=0
functions_outside_session=0`.

### Measured, boot by boot

| boot | presents | host | refusals | note |
|---|---:|---|---:|---|
| #168 (Cycle 53) | 2,481 | 0 | 142 | indirect rect list 86, descriptor 48, table 6, mip 1 |
| #169 | 6,854 | 0 | 0 | stayed on the consent page: no scene work |
| #169b | 0 | **139** | — | Metal compiler SIGSEGV after consent |
| #169c | 2,527 | 0 | 56 | consent crossed; indirect indexed 43, position 9, table 4 |
| #170 | 2,581 | 0 | 77 | compile session installed; indexed 53, position 21, table 2 |
| #171 | 2,422 | 0 | 51 | GPU-side expansion + streamed lists; ledger 49, table 2 |

The three Cycle 54 target classes are closed on the scene path: indirect
primitive rect lists `86 -> 0`, unaligned descriptor addresses `48 -> 0`,
translation-refused graphics pipelines `1,855 -> 0`. Boot #171's composition
targets real scene render targets (`rgba16float` 2560x1440, `r16float` 640x360,
`rgba16float` 1280x720) for the first time, but the presented surface is still a
single flat colour: the ledger refusal of 49 streamed continuations
(`list 92 generation 104 was already executed`) and two undeclared descriptor
tables keep the scene composite from landing. Compute dispatches remain
dominated by the command-stream class (`capacity` 103,850 in #170) and the
deferred wave halves.

A guard form was also wrong in this cycle's task prompts: `timeout-guard <secs>
-- <command>` makes `--` the child's `argv[0]`; the correct form is
`timeout-guard <secs> <command>`. Three worker validations reported false
failures until the orchestrator re-ran them.

## Cycle 55: what the scene target actually held, and the transition that still ends the boot

Cycle 54 could not decide whether the flat presented surface meant "the
composition dropped the image" or "the title rendered nothing", because the only
pixels it sampled were the presentation drawable's. Cycle 55 added the
measurement that distinguishes them.

**ADR-218 — measure the pass target, not the drawable.** An opt-in,
env-gated readback of every colour attachment a submission renders into now
publishes numbers only: texel count, non-black texels, per-channel extremes and
means, NaN/Inf counts, occupied luma buckets and a capped distinct-texel count
(`VICTORY_METAL_SCENE_PROBE`; `VICTORY_METAL_FRAME_AUDIT` accepts a
comma-separated frame list). The first boot with it settled the identity
question: the scene pass' first colour attachment *is* the presented swapchain
surface (`swapchain=true`, 3840x2160 `rgba8unorm`). There was never a separate
composite to blame. The probe is bounded per submission and per process and
never runs on the production path.

**What the audit frames held.** On a 240 s boot the surface is exactly uniform
`(32,32,44,255)` at frames 2100/2200/2300 and black at 2400, and the audited
submission carries a compute dispatch plus five small draws (3-vertex fullscreen
quads and 30-index quads): the loading page. Later, in a longer window, frame
2400 holds a real scene: a compute dispatch, nineteen indexed draws of 312 to
4,518 indices into the surface, then a fullscreen composite pass, and the
drawable probe reads `non_black=4096/4096`, `unique_luma_buckets=7`,
`distinct_sample_values=14`, `uniform_color=mixed`. The world does render and it
does reach the presented surface (ADR-219).

**ADR-220 — a stale plan resolves onto the only declared table.** Boot #173b's
six remaining "descriptor table set names a table the bound pipeline does not
declare" refusals came from two stale plan keys whose bound signature declares
exactly one table. A set the ordinal/index ladder cannot place is now rerouted
onto that only declaration under its own census word
(`fallback-unique-table`); two declarations, or one that cannot carry the wire
kind, keep the named refusal. The seventh refusal, a 16-byte-texel to 8-byte
block copy, is not a legal one-texel-per-block family and stays refused with a
reason that names both storage shapes.

**ADR-221 — an over-budget mesh is re-linked before it is uploaded.** The
remaining mesh refusal was a 38,400-byte program against Metal's 32,768-byte
mesh budget. An over-budget program is now linked against its pixel consumer
before translation, so rows the fragment stage provably never reads are pruned:
38,400 B packs to 32,256 B when 30 of 36 rows are read, and the linked pair drew
256 exact pixels on Apple M4 Max. A payload that still cannot fit is refused
with the link step's existing named reason; nothing is truncated.

**ADR-222 — cross-half wave64 has an exact staging budget.** The five published
refusal families (lane mask as data, one-wave LDS, cross-half reduction,
first-lane read, cross-half lane read) keep their words wherever no group
barrier can be placed. Where one can, a console wave is two 32-lane host waves
of the group, a crossing value goes through one named threadgroup array between
two group barriers, and the budget is exact:
`4 * (LDS dwords + 2 * ceil(threads / 64)) <= 32768`. A lane-tagged compute
group returned `[l, l^32, 2016]` for every lane 0..63 on Apple M4 Max. The
exchange also stopped reading an unwritten staging slot when the group is not a
multiple of 64.

**ADR-223 — a connection is a session; a transport failure is terminal.** A
world-load boot once died when one submission exceeded the client's 10 s
timeout: the reconnect kept the old sequence, the host answered "expected 1, got
11838", every later send failed and the title wrote through a null object. The
client now numbers frames per session from 1, re-opens a real session on
reconnect (clearing per-session state, re-registering the fence page and
replaying allocation, texture, sampler and surface payloads before the first
submission), keeps a frame already in the session so a genuine duplicate is
still refused, and turns a transport failure into one bounded retry and one
named terminal state counted once.

**Measured, Cycle 54 -> Cycle 55 (identical binaries `c203ad6f` guest /
`3c492ff2` host in #177 and #178)**

| boot | presents | host exit | refused submissions | watchdog | D3DMetal |
|---|---:|---:|---:|---|---:|
| #172 (Cycle 54) | 2,495 | 0 | 1 | no | 0 |
| #173b (Cycle 54) | 2,501 | 0 | 7 | no | 0 |
| #177 (Cycle 55) | 2,498 | 0 | **0** | yes (at the world transition) | 0 |
| #178 (Cycle 55) | 2,427 | 0 | **0** | yes (at the world transition) | 0 |

- guest pipeline census: `graphics/host-cannot-register` `32 -> 19/18`,
  `mesh/host-translation` `10 -> 1/1`, `compute/translation` `163 -> 135/133`
- host refusals `1-7 -> 0`; refused compute dispatches `5,613` of 202,822
  attempted -> **0** of 3,233 attempted (`0%`, on the smaller world-load
  workload these boots reach); stale descriptor-table refusals `1 -> 0`;
  ABI refusals `0`; texture registration refusals `0`
- window pacing `p50/p95/p99 = 33.336 / 34.827 / 64.913 ms` (#177) and
  `33.333 / 35.015 / 72.889 ms` (#178): a 30 Hz frame budget with tail frames
  past 60 Hz's 16.7 ms
- host submission `p50/p95/p99 = 0.008 / 4.636 / 5.115 ms` (#177)

**Still open.** Both verification boots reach the world transition and then the
guest takes `0xc0000005` writing to address 0 at `victory-image+0x23cf683`, with
zero host refusals and zero transport errors, immediately after a pipeline
registration burst. The remaining pipeline families are the vertex-only
depth-only graphics stage set, whose registration needs host work the cycle did
not land, and the cross-half family table that no safe barrier block covers.

## Cycle 56: the depth-only stage set, the compile stall, and the predicate still unnamed

Cycle 55 ended with three open items and one measurement to defend. Cycle 56
closed the first outright, measured the second into a correlation it can stand
behind, and turned the third into a census instead of a slogan.

**The vertex-only depth-only graphics stage set is closed.** A lone `[Vertex]`
stage with a depth format and zero colour formats is now a
`PipelineKind::Graphics` depth-only pipeline: `pso.rs` stops refusing the stage
set, `registry.rs` admits the state under the same rules the depth-only mesh
path already used (no fragment entry, no colour formats, a depth format, no
blend), `render.rs` builds the descriptor with `fragmentFunction = nil`, and
`ipc_host.rs`/`device.rs` encode a render pass with no colour attachment and
refuse a depth-less pass by the new word
`pipeline/pass depth-attachment-missing`. Boot #180's census reads
`pipeline_by_kind=[graphics:10134/0/0/0/0; ...]`: **`graphics/host-cannot-register`
`20 -> 0`** on hardware.

The proof is a hardware readback, not a code-path argument. Two triangles write
`0.25` and `0.75` into a `Depth32Float` target and, through the v3 copy path,
into a `Depth32Float_Stencil8` target's depth plane; a later `Less` pass paints
exactly the 2,048 texels of the right half and leaves the left half's `0.25`
untouched, an `Always` control paints all 4,096, and a colour format with no
pixel stage is still refused with no encoder opened. The suite runs twice, the
second time under `MTL_DEBUG_LAYER=1` with no validation error.

**The transition fault is a timing correlation, not a closed defect.** Cycle 55
could only say the boot ends at `victory-image+0x23cf683` with zero host
refusals. Cycle 56 measured the burst (`30.26 s`, 2,645 pipelines, 11.44 ms
each) and then changed the one thing it could measure: the ADR-217 compile gate
now admits four sessions by default (still `1..=4` by environment, still
`peak_active <= cap` measured, `violations=0`, zero library or function created
outside a session).

| boot | gate cap | slow first binds (>1 s) | worst first bind | presents | watchdog | refusals | D3DMetal |
|---|---:|---:|---:|---:|---|---:|---:|
| #180 | 2 | 56 | 3,923 ms | 2,481 | yes | 0 | 0 |
| #181 | 4 | **0** | under 1 s | **6,411** | **no** | 0 | 0 |
| #182 | 4 | 61 | 1,883 ms | 2,297 | yes | 0 | 0 |
| #183 | 4 (default) | 68 | 1,515 ms | 2,364 | yes | 0 | 0 |
| #184 | 4 (default) | 118 | 1,211 ms | 2,439 | yes | 0 | 0 |

The separation is clean and it is not the frame number, the wall time, the
refusal count or the device state: the one boot with no first bind at or above
one second presented 6,411 frames and ended only on the 240 s timeout, and every
boot with 56-118 such binds ended at the same guest offset. That makes the fault
host-reachable through the synchronous first-bind cost, but it does **not** name
the title predicate that fires, and Cycle 56 does not pretend otherwise: one
architect consultation (`ESC-20261201-115203`) decided against fabricating
bindings and directed Cycle 57 to capture the predicate (`title_fatal_predicate_taken`,
classified timing / HRESULT / consistency / unknown) before any corrective
patch. The honest result of the verification pair is **0/2**.

**The compute bucket is a census now, not a rumour.** Boot #179's
`compute/translation` bucket is 152 distinct console compute shaders, split by
the word the lowering printed: `mask-across` 61, `lds-across` 53,
`reduction-across` 16, `first-across` 11, `lane-mask-data` 4, `lane-mask-join` 4,
`lane-read-across` 3. None failed on a GFX10 instruction word; the "512-byte
stub" is the container prefix every one carries. The largest subclass then got a
proof: `barriers::split_wave_barriers` names an LDS access's place (address
value, constant offset, width) and the lanes that run it, so a read at the place
the same lanes wrote is the lane's own write and needs no group barrier wherever
it sits - which admits the console compiler's per-lane scratch dword inside a
lane region. A broadcast, a read of another lane's dword, and every shape the
old rules refused keep their published words. On hardware a 64-lane
one-console-wave group is lane-tagged `[tid, value, readback]` and matches the
console with no barrier in the emitted module. Live effect: `compute/translation`
`132 -> 114`.

**What remains.** The remaining 114 console compute shaders (91 of them in the
mask/reduction/first-lane/lane-read families) need a mechanism, not a barrier
placement; the single `mesh/host-translation` refusal is a 38,400-byte mesh
output against Metal's 32,768-byte budget and stays a named refusal until the
lowering links that pair under budget; and the transition predicate is the
capture task above.

`c56-regression.sh`: 221 steps, 0 failures, 0 PARTIAL; `aaa-preboot-gate.sh
--runs 2` PASS; `git diff --check` clean; 70 GB free; 0 survivors; 0 temp
sessions.

## Cycle 57 - the predicate is not at either named RVA, the mesh round trip is gone, and the stall is the Metal compiler

**The predicate capture ran and falsified its own premise.** Cycle 57 built an
opt-in, decoder-gated capture (`VICTORY_FATAL_PREDICATE_CAPTURE=<rva>,...`) that
refuses any site whose bytes are not a conditional branch and classifies a
captured predicate as timing / HRESULT / consistency / unknown. Boot #185 armed
both RVAs the previous consultation named and the log refused both: `0x6159e20`
decodes to the IEEE-754 `300.0f` constant (`00 00 96 43`), and `0x2215a60` is a
function prologue (`push r15..rbx; sub rsp,0x68`). The second consultation
(`ESC-20261201-132628`, 1 of 3 for the cycle) then ruled the implementation
itself non-compliant - it mutates the trap flag, patches and single-steps an
opcode, formats and logs synchronously inside the exception handler, emits
instruction bytes, and assumes `[rsp]` is the caller's return address - so the
mode **stays disabled** and no corrective patch is derived from it (ADR-227).
The routine is still the right place: the shell report times a `0x48`-stride
pointer chase against that `300.0` constant, so the conditional predecessor is a
float-compare branch *inside* the routine. Cycle 58 must capture it with
instruction-boundary and control-flow validation, preallocated bounded records,
deferred formatting and no flag change.

**The mesh host round trip is gone.** The pre-flight that ADR-221 added was a
structural no-op: it was handed the emitter's container (DXIL plus emitted
signatures, no console program), so `translate_linked` could not re-lower it and
the standalone 38,400-byte translation was uploaded and refused by Metal. It now
re-links from the console container the stage program was selected from
(`remember_console_container` / `mesh_link_container`). Boot #186 shows
`mesh/host-translation=0` and a refusal *before upload*, with exact numbers:
`declared_aligned=38,400`, `declared_packed=31,744`, `aligned_after=33,792`,
`retained=20`, `pruned=1`. The class fits at 15 of 17 read rows - exactly
32,768 B, 256 exact pixels, proven plain and under `MTL_DEBUG_LAYER=1` - but the
live consumer reads at least 16, so no legal prune fits and the named refusal is
kept (ADR-230). Truncation remains forbidden.

**The wave64 residuals are a mechanism problem, not a placement problem.** The
Cycle 57 census (`c57wave verdict: family=...`) proves every residual
mask/reduction/first-lane/lane-read read sits in a block `barriers::in_step`
does not enter - a lane branch's region, or a loop whose pass count differs
between console waves - so a group barrier there is either skipped or separates
two passes. Admissions are unchanged, two already-admitted shapes gained their
first lane-tagged 64-lane hardware proofs, and the two-logical-lanes-per-host-lane
emulation is Cycle 58 research with correctness gates, not an admission
(ADR-228).

**The conversion stall is mostly Apple's compiler.** A synthetic 75,980-byte
console compute container costs 139.6 ms of guest translation (64.0 ms front end
+ 73.0 ms lowering) and 20.4 ms of converter work; the live first bind of the
same class is 2,400-3,978 ms, so 2.2-3.7 s is Metal's library/PSO compile. The
part that *was* ours is a quadratic retry cascade in the lowering: 160 joins cost
1,039 ms before and 22 ms after batching every settled-once failure of one pass
(11-48x), with byte-identical fixture digests and the whole shader suite green
(`c425888a`). Heavy-first prewarm (containers >= 48 KiB) then cut the worst warm
bind from 3,978 ms to 1,256-1,361 ms, but the floor stays above the title's
300 ms constant.

**Boots.** All six are matched 1280x720 windowed boots with the scene probe and
grid probe on; #188 is the one permitted 420 s observation window, #186/#187 and
#189/#190 are identical-binary pairs (`BINARY_IDENTICAL=yes`).

| boot | window | cache | presents | distinct slow >=300 ms | >=1 s | worst ms | watchdog | refusal classes |
|---|---|---:|---:|---:|---:|---:|---|---|
| #185 | 240 s | cold | 2,363 | 44 | 11 | 3,978 | yes | compute/translation=101 |
| #186 | 240 s | warm | 2,479 | 38 | 8 | 1,490 | yes | compute/translation=128; mesh/translation=1 |
| #187 | 240 s | warm | 2,373 | 37 | 17 | 1,644 | yes | compute/translation=126; graphics/host-translation=1 |
| #188 | 420 s | cold | 2,471 | 46 | 8 | 3,767 | yes | none reported before the fatal |
| #189 | 240 s | warm | 2,372 | 37 | 4 | 1,256 | yes | compute/translation=105; mesh/translation=1 |
| #190 | 240 s | warm | 2,427 | 35 | 11 | 1,361 | yes | compute/translation=125; mesh/translation=1 |

`graphics/host-cannot-register` is **0** in every boot. `mesh/host-translation`
is **0**; the class is the pre-upload `mesh/translation` refusal above. The
intermittent `graphics/host-translation` "depth-only graphics pipeline state does
not match the vertex stage" also appears in `c56-boot182`, so it predates this
cycle; it is named as a pre-existing intermittent class, not a Cycle 57
regression. The final identical-binary pair is **0/2** and no boot reached the
frame-2,400 scene probes, so the 3D world frame is **not re-observed** this
cycle; #181 (Cycle 56) remains the last observed world frame (6,411 presents,
326-327 distinct texels across frames 2,400-3,600).

`c57-regression.sh` at `c425888a`: **237 steps, 0 failures, 0 PARTIAL**;
`aaa-preboot-gate.sh --runs 2` PASS; `git diff --check` clean; 74 GB free;
0 survivors; 0 temp sessions. The eight Cycle 57 additions are the predicate
decoder/inertness assertions, the host warm-cache replay, the wave family
census and its lane-tagged GPU proofs, the mesh CPU boundary and its plain and
validation-layer GPU runs, and the boot-runner/metrics syntax checks. The
guest-side `#![cfg(windows)]` cache-probe test is asserted present and
reported as **not executed** on this host, not counted as coverage.

## Cycle 58 — the compile floor was not a compile floor

Cycle 57 attributed the remaining 2.2-3.7 s per 74-78 KB container to Apple's
Metal compiler, and Cycle 58 was planned around two consequences of that: dedup
identical PSOs requested under different guest ids, and persist heavy pipelines
in a binary archive. A live census refutes both. The tail bind is a queue
latency over ~13.5 k genuinely distinct pipelines, not one slow compile, and the
duplicate count is one in 13,5xx.

**The census.** The host now prints one `pipeline_census` line from the real
registration path, beside `pipeline_timing`:

```text
pipeline_census registrations=15213 raw_distinct=13717 canonical_distinct=13716
  duplicate_fraction=0.000073 reused_by_key=1496 canonical_reuse=1
  compute_state_only=1 created=13716 stages=[graphics=9369;mesh=4855;compute=989]
```

`raw_distinct` counts the guest's own content keys, `canonical_distinct` the
Metal-visible identity (stage, sorted function digests and entry points, and the
decoded `PipelineState` re-encoded canonically; compute state bytes excluded
because `MTLComputePipelineDescriptor` never reads them). Registrations that
share the canonical identity keep their own guest `PipelineId` and share the
compiled object through an `Arc`; a different decoded descriptor or function
never shares it. Across four boots the canonical duplicate fraction is
`0.000073-0.000077`: **one** pipeline in ~13.7 k. The prewarm, allowance,
archive and admission machinery therefore cannot be asked to remove the tail by
deduplication.

**The timing.** Per-request buckets on the same boots:

| boot | registrations | distinct | created | translate | pso | state_lock | worst bind |
|---|---:|---:|---:|---:|---:|---:|---:|
| #193 | 13,926 | 13,017 | 13,016 | 20.5 s / 326 ms | 3.0 s / 41 ms | 5.6 s / 322 ms | 1,375 ms |
| #194 | 14,650 | 13,390 | 13,389 | 20.9 s / 302 ms | 2.8 s / 45 ms | 5.6 s / 302 ms | 1,304 ms |
| #195 | 15,213 | 13,717 | 13,716 | 22.6 s / 305 ms | 4.1 s / 38 ms | 4.4 s / 301 ms | 1,368 ms |
| #196 | 15,177 | 13,717 | 13,716 | 22.2 s / 324 ms | 2.9 s / 42 ms | 6.5 s / 322 ms | 1,450 ms |

The slowest single host request is 302-502 ms and is attributed in its own
`pipeline_slowest_bind` line; a 1.3 s guest bind therefore spans several requests
and waits, and the aggregate buckets cannot be summed into a critical path. The
architect (`ESC-20261201-162503`) requires bounded bind→request correlation
before any optimization is chosen: the host `translate` bucket measures the host
translation around compiler-pool calls and stage joins, not the guest lowering
the Cycle 57 fixture measured. What is settled is the negative: the Metal
compiler is not the floor (`pso` totals 2.8-4.1 s over 13.7 k creations with a
38-45 ms maximum), the archive is bypassed for every creation, and dedup is
noise.

**The other levers are bounded by the same numbers.** `MTLBinaryArchive` stays opt-in
(ADR-186: a loaded archive crashed the host during serialization; ADR-196: no
repeatable speedup), now keyed by the canonical digest so a future archive entry
is stable across guest ids. Its ceiling is the `pso` total, not the tail.

**Two slots per host lane.** `Wave64TwoSlot` is implemented in
`victory-shader`: a 32-lane host thread carries console lane `L` in (lane
`L mod 32`, slot `L div 32`), so `mask-across`, `reduction-across`,
`first-across` and `lane-read-across` are in-register operations on two slot
files with no barrier and no staging (`stage_dwords = 0`, LDS bound 8,192
dwords with a named `NO_STAGE`). CPU tests assert all 64 console lanes per
family against the console model; the M4 Max GPU proves the same with 64
lane-tagged rows (`mask=40`, `reduction=2016`, `first=0`, `lane-read=40`).
Production residual admissions gained: **0**. Every residual read in the Cycle
57 census sits inside multi-block divergent control flow, and a single-block
body is refused by name as `CONTROL`; the mode falls back to halves, so no
previously admitted shape changed. The next step is a per-slot duplication of
`exit`/`fill_phis` with the branch condition OR-combined, which is what turns a
divergent region into something the two-slot algebra can express.

**Compliant capture.** The Cycle 57 predicate capture (rejected by ADR-227) is
replaced by a strictly compliant, inert-by-default diagnostic: debug-register
execution breakpoints with exact save/restore, a pre-touched 16-record lock-free
ring, no allocation/formatting/logging/syscall inside the handler, and deferred
emission. Fourteen tests assert the old mechanism is gone and the new one is
bounded. The named target is settled as a **negative**: the boot marker at
`+0x23cf683` is a `c0000005` write to address `0` with `rax=0`, i.e. the title's
termination store, and a store is not a conditional branch; the timing
comparison remains inside `[0x2215a60, 0x2215c35]` but no exact RVA is proven, and
none is guessed.

**Boots.** Four 240 s boots on the integrated tree, two of them an
identical-binary pair (`BINARY_IDENTICAL=yes`):

| boot | window | presents | >= 1 s | worst ms | watchdog | host exit | host refusals |
|---|---|---:|---:|---:|---|---:|---:|
| #193 | 240 s | 2,383 | 23 | 1,375 | yes | 0 | 0 |
| #194 | 240 s | 2,321 | 32 | 1,304 | yes | 0 | 0 |
| #195 | 240 s | 2,448 | 27 | 1,368 | yes | 0 | 1 (pre-existing class) |
| #196 | 240 s | 2,379 | 31 | 1,450 | yes | 0 | 0 |

`0` D3DMetal in every boot, `graphics/host-cannot-register` and
`mesh/host-translation` remain `0`, `compute/translation` is 113-126.
#195's single refusal is `invalid-argument: incompatible RTV storage/view format`
on one draw/pass; the same class appears once in `c52-boot157` and not in the
identical-binary partner, so it is a pre-existing intermittent, named and not
counted as a Cycle 58 regression. The pair is **2/2 watchdogs**, not the 0/2 the
cycle aimed at, and the tail bind is unchanged within noise (Cycle 57 pair:
1,256-1,361 ms).

**World frame.** With `VICTORY_METAL_FRAME_AUDIT` armed the frame audit's
`waitUntilCompleted` stalls the host for seconds while pipeline requests queue;
#191/#192 died at 2,297 / early because of it. One audited sample in #192 at
window-present 2,000 is a rich frame: 8,290,295 / 8,294,400 non-black, 3,485
distinct texels, 32 luma buckets, per-channel means 0.32/0.22/0.34. The
presented drawable at 2,400 in #195 is a uniform clear (32,32,44). No boot
reached 2,400-3,600 with the pointer and scene together, so **continuous world
rendering is not proven** this cycle; the last multi-frame observation remains
#181.

**Regression.** `c58-regression.sh` at the integrated HEAD: **250 steps, 0
failures, 0 PARTIAL**, including `aaa-preboot-gate.sh --runs 2`, the two
identical-binary boots and `git diff --check`. The thirteen Cycle 58 additions
are the census wiring and its well-formed GPU line, the canonical-identity CPU
and GPU proofs, the four two-slot family verdicts and their lane-tagged GPU
rows, the compliance assertions for the capture ring, and the boot-runner,
metrics and verify-harness syntax checks. Three environment incidents are
recorded, not hidden: a sibling checkout rebuilt the shared Wine prefix during
the first sweep (three guest-side steps had no `WINE`), and a loaded machine
timed out the self-locking `victory-metal --lib` binary once; both were re-run
on the finished build and pass.

**Next.** Correlate guest first binds with host requests and compiler-pool waits,
profile the 75,980-byte fixture in matched execution profiles, keep the compile
gate at four sessions, and test request concurrency independently at that cap.
The frame audit stays off for acceptance boots; the acceptance target is zero
watchdog firings and zero measured first binds >= 300 ms, which no Cycle 58 boot
met.

---

## Cycle 59 — the cold-boot stall is allocator traffic, and the prewarm queue was refusing every heavy pipeline

**Verdict.** A cold boot no longer takes the `+0x23cf683` watchdog in two
consecutive identical-binary boots (`0/2` on boots #203/#204; `3/4` over all
four boots of the final binary, with #202 still dying). It now presents
6,632-6,732 frames in a 240 s window against 2,287-2,362 for every earlier
boot, and first binds ≥1 s fell from 11 to 0-1. The frame after the transition
is still a **loading screen**, not the world: the surface probe at frames 180
and 600 returns identical statistics (same 3,383 or 8,172 distinct colours, the
same progress-bar bounds), so nothing is claimed about 3D rendering.

**The host was never the stall, and the timer said so wrongly.** The
`translate` bucket held its scope to the end of the pipeline-creation handler,
so it also counted the ABI build, the shard wait, the state lock, the library,
the function and PSO creation: a boot reported 33.8 s of `translate` while the
per-stage translations inside it took 5.2 s. The scope now closes at the join,
and registration has its own appended `register` bucket. On the last cold boot
the host translates 3.3 s over 13,774 requests, maximum 6 ms.

**Measured attribution of a heavy translation** (committed harness
`crates/victory-shader/tests/c59_translate_profile.rs`, 120 containers of
56-78 KB, `--profile diag`):

| stage | native aarch64 | share | x86_64 (Rosetta) |
|---|---:|---:|---:|
| total p50 | 166 ms | — | 256 ms (1.55x) |
| `structure::structure` | 151 ms | 78% | 227 ms |
| emission (lower + bitcode + assemble) | 34 ms | 17% | 54 ms |
| `ir::build` | 6.7 ms | 3% | 11 ms |

Two things followed. First, Rosetta costs 1.55x, not the 6-10x a host-side
translation offload would need to pay for itself, so the offload stays out.
Second, a 56-79 KB compute container costs 2.2-2.7 s inside the guest against
0.15-0.22 s for the same work in a native process, and the difference is
**allocator traffic**: one translation makes 3.8 million allocations (285 MB)
where the sixteen worst containers were measured. Six concurrent processes
inflate p50 by 1.25x, so contention is not it; Wine's heap under Rosetta is.

**The prewarm queue was refusing the heavy class.** A cold boot created 690
heavy pipelines and the bounded queue refused **689** of them
(`queued=false backlog=8192`, `prewarm_overflow` ≈ 45,000-50,000, while the
allowance gate paused 22 times for 438 ms). Every heavy container was therefore
translated on the title's own thread, one after another: 26 translations ≥500 ms
forming a serial chain of 24.77 s union and 37.9 s of walls, at peak
concurrency one. The queue is now two bounded FIFO classes: a heavy job at the
bound displaces the oldest light job (never another heavy one), light-only
overflow is unchanged, and the displacement is counted as `prewarm_evicted`.
The next boots report `heavy_queue_refused=0`.

**What changed** (four commits on `integrate/metal-arm64`):
`structure`'s `and`/`or`/`not` use their own tables with `and_above`/`or_above`
leaf substitution, `paths` is seeded from the forward sweep so a later round
only adds back-edge contributions, and a disjointness guard skips the walk;
`lower` gains a `def_site` index, Fx hashing, a shared lazily copied value map
and a bit-set register key; `Source::each_leaf`/`find_leaf`/`any_leaf` replace
the `Vec`-per-node walks that held 91% of a translation's allocations, and
`Bools` reserves its tables. Output is byte-identical: corpus digest
`0xcb8b836f755fb1e0` over 631 containers and `0xb43729f5901a671a` over 629 with
the guest's options, before and after, same refusals at the same offsets; and
`0xf5ab73ea0e5b2d1b` over all 8,386 translatable corpus containers.

**Throughput.** Allocations per heavy translation 2,154,839 → 361,899 (5.95x);
isolation 1.5x (total) to 3.6x (`structure`) to 4.9x (the largest container's
emission). In the guest, over the 382 containers translated in both the base
boot and the final cold boot: mean 48.4 → 18.7 ms (2.58x), and the 14 containers
that had taken ≥500 ms 16,064 → 4,891 ms (3.28x), median 994 → 318 ms (3.13x),
worst 3,414 → 696 ms (4.9x).

**Boots.** 240 s each, identical binary in each pair
(`victory.exe` `10b60ae8`, host `89c2120b`, converter `6f4cb8e5`), cold boots
on a fresh `VICTORY_SHADER_CACHE_DIR`:

| boot | cache | presents | watchdog | slow binds | ≥1 s binds | worst bind | heavy refused |
|---|---|---:|---|---:|---:|---:|---:|
| #197a base | cold | 2,287 | yes | 222 | 11 | 4,838 ms | 689 |
| #198 wave 1 | cold | 2,362 | yes | 141 | 17 | 2,139 ms | 0 |
| #199 wave 1 | warm | 2,294 | yes | 167 | 1 | 2,164 ms | 0 |
| #201 final | cold | 6,698 | no | 1 | 1 | 1,530 ms | 0 |
| #202 final | warm | 2,466 | yes | 211 | 0 | 597 ms | 0 |
| #203 final | cold | 6,732 | no | 0 | 0 | — | 0 |
| #204 final | warm | 6,632 | no | 0 | 0 | — | 0 |

0 host refusals and 0 D3DMetal fallbacks in every boot; host p50/p95/p99
0.008/3.0-4.7/4.9-5.2 ms. #203/#204 are the required consecutive
identical-binary pair and are `0/2`; #201/#202 are the first pair of the same
binary and are `1/2`, which is reported rather than dropped.

**Instrumentation caveat.** `user_ms`/`kernel_ms` on the `shader translated`
line are unusable here: rows report 19,710 ms of thread CPU for a 4,662 ms wall
in a single-threaded call, so `GetThreadTimes` under Wine on Rosetta is not
per-thread CPU. Wall time, the isolated harness and the digest are the evidence.

**Regression.** `c59-regression.sh`: **257 steps, 0 failures, 0 PARTIAL**,
including `aaa-preboot-gate.sh --runs 2` and `git diff --check`. One failure in
the first sweep was a genuine consequence of this cycle's disk cleanup:
`c42_converter_class` reads `~/Library/Caches/victory-macos/cache/shaders` as a
fixture, and the 3.9 GB of an older cache layout that Cycle 59 pruned was that
fixture. The test's own documentation says the cache is not required, so the
persisted-cache half now states `status=skip (no VSH1 module in <dir>)` instead
of failing, and the synthetic control still runs everywhere.

**Next.** The remaining isolated cost is BDD apply in `structure` (2.7 M `and`
and 2.8 M `mk` calls per heavy translation at only 35 k allocations), which
wants the representation change rather than another constant factor: keep reach
conditions as a conjunction chain until a guard needs the diagram. In the
guest, the cold boot now spends its whole window presenting a static loading
screen, so the next question is what the title waits on after the pipelines are
made — a streamer or fence wait, not translation.

---

> **Continued in [`docs/TFG-ENGINEERING-CHRONICLE.md`](TFG-ENGINEERING-CHRONICLE.md):** Cycles 60 onward (ARM64 shader-translation offload, Wave64 two-slot control flow, wire v3, `MEMORY_SPACE`, and post-consent 3D world bring-up) are documented in the TFG Engineering Chronicle.
