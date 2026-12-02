#!/usr/bin/env python3
"""Reference scripted-key driver for the shared `input.v1.page`.

The page is the same one `crates/input_page.rs` defines:

  offset 0     magic "VMIN"
  offset 4     version (1 or 2)
  offset 8     seq       (odd while a writer updates key state)
  offset 16    focused
  offset 24    vk_bits[4]     256 virtual keys
  offset 56    observed[256]  successful reads that saw the key set
  offset 1080  cleared[256]   successful reads that saw the key clear
  offset 2104  reads          successful guest reads

Protocol (version 2 only):

  1. capture `observed[vk]`, set the bit, and wait (bounded) until the guest
     has read the page with the bit set;
  2. capture `cleared[vk]`, clear the bit, and wait until the guest has read
     the page with the bit clear;
  3. on timeout raise a named error. The key is always released.

That makes a press deterministic at any guest frame rate: a 700 ms guest frame
still observes the key, and a guest that never reads is reported instead of
silently pressing again.

`guest_read` is the reference reader. The real guest is the Rust consumer in
`crates/victory-hle/src/modules/gameinput.rs`; this copy exists so the module
can be tested without a title boot.

Dependency-free: Python 3.8+ standard library only.
"""

from __future__ import annotations

import argparse
import mmap
import os
import struct
import sys
import time
from pathlib import Path

LEN = 4096
MAGIC = b"VMIN"
VERSION = 2
LATCH_VERSION = 2

SEQ = 8
FOCUSED = 16
VK_BITS = 24
OBSERVED = 56
CLEARED = 1080
READS = 2104

MASK32 = 0xFFFF_FFFF
MASK64 = 0xFFFF_FFFF_FFFF_FFFF

#: Poll interval while waiting for the guest. The guest frame can be ~0.6 s.
POLL = 0.001

#: `VICTORY_KEYS` / `VICTORY_METAL_INPUT_PAGE` names, as the Rust helpers use.
NAMED_KEYS = {
    "Enter": 0x0D,
    "Esc": 0x1B,
    "Tab": 0x09,
    "Back": 0x08,
    "Up": 0x26,
    "Down": 0x28,
    "Left": 0x25,
    "Right": 0x27,
}


class PressError(RuntimeError):
    """A scripted press did not complete."""


class NoLatch(PressError):
    """The page is version 1 and has no latch region."""


class NotSampled(PressError):
    """The guest never read the page while the key was held."""


class ReleaseNotSampled(PressError):
    """The guest read the press but never read the release."""


class NotFocused(PressError):
    """The page is not focused, so the guest ignores keys."""


class ReadOnly(PressError):
    """The page is mapped read-only; the guest cannot record observations."""


class InvalidPage(PressError):
    """The file is not a supported input page."""


def default_path() -> Path:
    configured = os.environ.get("VICTORY_METAL_INPUT_PAGE")
    if configured:
        return Path(configured)
    share = os.environ.get("VICTORY_METAL_SHARE_DIR")
    if not share:
        raise InvalidPage(
            "set VICTORY_METAL_INPUT_PAGE or VICTORY_METAL_SHARE_DIR"
        )
    return Path(share) / "input.v1.page"


def parse_key(name: str) -> int:
    """A virtual key from a name or a single alphanumeric character."""
    if name in NAMED_KEYS:
        return NAMED_KEYS[name]
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name.upper())
    raise ValueError(f"unknown key {name!r}")


class InputPage:
    """A writable mapping of the shared input page."""

    def __init__(self, path: Path | str | None = None, writable: bool = True):
        self.path = Path(path) if path is not None else default_path()
        access = mmap.ACCESS_WRITE if writable else mmap.ACCESS_READ
        flags = os.O_RDWR if writable else os.O_RDONLY
        fd = os.open(self.path, flags)
        try:
            if os.fstat(fd).st_size < LEN:
                raise InvalidPage(f"{self.path} is smaller than {LEN} bytes")
            self._mm = mmap.mmap(fd, LEN, access=access)
        finally:
            os.close(fd)
        self.writable = writable
        if self._mm[0:4] != MAGIC:
            self.close()
            raise InvalidPage(f"{self.path} is not an input page")
        if self.version not in (1, VERSION):
            self.close()
            raise InvalidPage(f"unsupported input page version {self.version}")

    # -- raw access -----------------------------------------------------

    def _u32(self, offset: int) -> int:
        return struct.unpack_from("<I", self._mm, offset)[0]

    def _u64(self, offset: int) -> int:
        return struct.unpack_from("<Q", self._mm, offset)[0]

    def _put_u32(self, offset: int, value: int) -> None:
        struct.pack_into("<I", self._mm, offset, value & MASK32)

    def _put_u64(self, offset: int, value: int) -> None:
        struct.pack_into("<Q", self._mm, offset, value & MASK64)

    @property
    def version(self) -> int:
        return self._u32(4)

    @property
    def latched(self) -> bool:
        return self.version >= LATCH_VERSION

    @property
    def focused(self) -> bool:
        return self._u32(FOCUSED) == 1

    def observed(self, vk: int) -> int:
        return self._u32(OBSERVED + (vk & 0xFF) * 4) if self.latched else 0

    def cleared(self, vk: int) -> int:
        return self._u32(CLEARED + (vk & 0xFF) * 4) if self.latched else 0

    @property
    def reads(self) -> int:
        return self._u64(READS) if self.latched else 0

    # -- writer side ----------------------------------------------------

    def _update(self, write) -> None:
        """The odd/even sequence fence from the Rust writer."""
        seq = self._u64(SEQ)
        self._put_u64(SEQ, seq + 1)
        try:
            write()
        finally:
            self._put_u64(SEQ, seq + 2)

    def focus(self, focused: bool) -> None:
        value = 1 if focused else 0
        if self._u32(FOCUSED) == value:
            return

        def write() -> None:
            self._put_u32(FOCUSED, value)
            if not focused:
                for word in range(4):
                    self._put_u64(VK_BITS + word * 8, 0)

        self._update(write)

    def key(self, vk: int, pressed: bool) -> None:
        if not self.focused:
            return
        offset = VK_BITS + (vk >> 6) * 8
        old = self._u64(offset)
        mask = 1 << (vk & 63)
        new = old | mask if pressed else old & ~mask
        if new != old:
            self._update(lambda: self._put_u64(offset, new))

    def press_observed(self, vk: int, timeout: float = 5.0) -> tuple[int, int]:
        """Press `vk`, wait for the guest to sample press and release.

        Returns `(observed_delta, cleared_delta)`. Raises a `PressError`
        subclass on failure; the key is always released.
        """
        if not self.latched:
            raise NoLatch("input page version 1 has no press-observation latch")
        if not self.writable:
            raise ReadOnly("input page is mapped read-only")
        if not self.focused:
            raise NotFocused("input page is not focused; the guest ignores keys")

        deadline = time.monotonic() + timeout
        before = self.observed(vk)
        self.key(vk, True)
        try:
            while self.observed(vk) == before:
                if time.monotonic() >= deadline:
                    raise NotSampled("guest did not sample the key")
                time.sleep(POLL)
            released = self.cleared(vk)
            self.key(vk, False)
            while self.cleared(vk) == released:
                if time.monotonic() >= deadline:
                    raise ReleaseNotSampled(
                        "guest did not sample the key release"
                    )
                time.sleep(POLL)
        finally:
            # Never leave a scripted key held, including on timeout.
            self.key(vk, False)
        return self.observed(vk) - before, self.cleared(vk) - released

    # -- reference guest ------------------------------------------------

    def guest_read(self):
        """A reference guest read; `None` when torn or unfocused.

        Mirrors `InputPage::read` in `crates/input_page.rs`: bookkeeping only
        on a successful read of a version-2 page. The real guest is Rust; this
        is for tests and self-checks.
        """
        before = self._u64(SEQ)
        if before & 1 or not self.focused:
            return None
        bits = [self._u64(VK_BITS + word * 8) for word in range(4)]
        if self._u64(SEQ) != before:
            return None
        if self.latched and self.writable:
            self._put_u64(READS, self._u64(READS) + 1)
            for word, bits_word in enumerate(bits):
                for bit in range(64):
                    vk = word * 64 + bit
                    offset = (OBSERVED if bits_word & (1 << bit) else CLEARED) + vk * 4
                    self._put_u32(offset, self._u32(offset) + 1)
        return bits

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()

    def __enter__(self) -> "InputPage":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "key", nargs="?", help="Enter, Esc, Tab, Back, arrows, A-Z, 0-9"
    )
    parser.add_argument("--page", type=Path, help="input page path")
    parser.add_argument(
        "--timeout", type=float, default=5.0, help="seconds (default 5)"
    )
    parser.add_argument(
        "--focus", action="store_true", help="mark the page focused first"
    )
    parser.add_argument(
        "--status", action="store_true", help="print counters and exit"
    )
    args = parser.parse_args(argv)

    try:
        page = InputPage(args.page)
    except (OSError, InvalidPage) as error:
        print(f"input page: {error}", file=sys.stderr)
        return 2

    try:
        if args.status:
            print(
                f"version={page.version} focused={int(page.focused)} "
                f"reads={page.reads}"
            )
            return 0
        if args.key is None:
            parser.error("a key is required unless --status is given")
        vk = parse_key(args.key)
        if args.focus:
            page.focus(True)
        observed, cleared = page.press_observed(vk, args.timeout)
        print(
            f"pressed {args.key} vk=0x{vk:02x} "
            f"observed+={observed} cleared+={cleared}"
        )
        return 0
    except PressError as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"key: {error}", file=sys.stderr)
        return 2
    finally:
        page.close()


if __name__ == "__main__":
    sys.exit(main())
