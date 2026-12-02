# Scripted input driver

A dependency-free Python 3 driver for the shared `input.v1.page` used by the
native host and the Win64 guest. It implements the version-2 press-observation
protocol from `crates/input_page.rs`.

## Why

A scripted press held for a fixed time is not deterministic when the guest
renders slowly. A 0.5-0.9 s hold can fall entirely between two guest frames
(one measured world-preload frame was about 0.6 s), so the title never samples
the key. The driver holds a key until the guest *proves* it read the page with
the key set, then waits until the guest read the page with the key clear.

## Page layout (4 KiB, little-endian)

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `VMIN` |
| 4 | 4 | version (1 or 2) |
| 8 | 8 | `seq`, odd while a writer updates key state |
| 16 | 4 | `focused` (1 = the guest may use keys) |
| 24 | 32 | `vk_bits[4]`, 256 virtual-key bits |
| 56 | 1024 | `observed[256]`: successful reads that saw the key set |
| 1080 | 1024 | `cleared[256]`: successful reads that saw the key clear |
| 2104 | 8 | `reads`: successful guest reads |

Offsets 8/16/24 are the published version-1 layout and never move. A version-1
page has no latch tail; the driver reports `NoLatch` instead of pretending a
press was sampled.

## Protocol

1. Read `sequence`; if odd or `focused != 1`, the guest read is torn or
   ignored and records nothing.
2. To press: capture `observed[vk]`, set the bit under the odd/even sequence
   fence, then poll until `observed[vk]` changes (or `--timeout` expires).
3. To release: capture `cleared[vk]`, clear the bit, then poll until
   `cleared[vk]` changes.
4. A timeout raises `NotSampled` (`guest did not sample the key`) or
   `ReleaseNotSampled`. The key is always released.

`observed` and `cleared` are 32-bit wrapping counters. Compare with `!=` (or
wrapping subtraction) rather than `>` so a wrap cannot hang a driver.

## Usage

```sh
VICTORY_METAL_SHARE_DIR=/path/to/share \
  tools/macos/input-driver/input_driver.py Enter --timeout 5

# The simulator target must be focused before the guest samples keys.
VICTORY_METAL_SHARE_DIR=/path/to/share \
  tools/macos/input-driver/input_driver.py Space --focus

# Inspect the page.
VICTORY_METAL_SHARE_DIR=/path/to/share \
  tools/macos/input-driver/input_driver.py --status
```

Exit status is 0 on success and 2 on a page or press error.

## Tests

```sh
python3 -m unittest discover -s tools/macos/input-driver -v
```

`test_input_driver.py` simulates a guest that reads every 700 ms, a guest that
never reads, a torn read, and a version-1 page. It uses only the standard
library (`unittest`, `threading`, `mmap`).

## Constraints

- One writer at a time. The driver uses the same non-CAS odd/even fence as the
  Rust writer, so it must not race another writer. A scripted session has no
  AppKit key events, which is the intended case.
- The page must be writable for the guest to record observations. A read-only
  mapping still returns instantaneous keys but has no latch.
- The page must stay a single 4096-byte file: no second mapping or shared
  object.
