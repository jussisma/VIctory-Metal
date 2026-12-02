"""CPU-only tests for the reference press-observation driver."""

from __future__ import annotations

import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

import input_driver as driver


def make_page(directory: Path, version: int = 2, focused: int = 1) -> Path:
    path = directory / "input.v1.page"
    data = bytearray(driver.LEN)
    data[0:4] = driver.MAGIC
    struct.pack_into("<I", data, 4, version)
    struct.pack_into("<I", data, 16, focused)
    path.write_bytes(data)
    return path


class InputDriverTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)

    def tearDown(self) -> None:
        self._dir.cleanup()

    def test_two_reads_that_see_the_key_advance_observed_twice(self) -> None:
        with driver.InputPage(make_page(self.dir)) as page:
            page.key(0x0D, True)
            self.assertEqual(page.guest_read(), [1 << 0x0D, 0, 0, 0])
            self.assertEqual(page.guest_read(), [1 << 0x0D, 0, 0, 0])
            self.assertEqual(page.observed(0x0D), 2)
            page.key(0x0D, False)
            self.assertEqual(page.guest_read(), [0, 0, 0, 0])
            self.assertEqual(page.observed(0x0D), 2)
            self.assertEqual(page.cleared(0x0D), 1)
            self.assertEqual(page.reads, 3)

    def test_torn_read_records_nothing(self) -> None:
        with driver.InputPage(make_page(self.dir)) as page:
            page.key(0x0D, True)
            even = page._u64(driver.SEQ)
            page._put_u64(driver.SEQ, even | 1)
            self.assertIsNone(page.guest_read())
            self.assertEqual(page.observed(0x0D), 0)
            self.assertEqual(page.cleared(0x0D), 0)
            self.assertEqual(page.reads, 0)
            page._put_u64(driver.SEQ, even & ~1)
            self.assertEqual(page.guest_read(), [1 << 0x0D, 0, 0, 0])
            self.assertEqual(page.observed(0x0D), 1)

    def test_version_one_page_has_no_latch(self) -> None:
        with driver.InputPage(make_page(self.dir, version=1)) as page:
            page.key(0x0D, True)
            self.assertEqual(page.guest_read(), [1 << 0x0D, 0, 0, 0])
            self.assertEqual(page.observed(0x0D), 0)
            self.assertEqual(page.reads, 0)
            with self.assertRaises(driver.NoLatch):
                page.press_observed(0x0D, timeout=0.1)

    def test_press_succeeds_against_a_slow_guest(self) -> None:
        with driver.InputPage(make_page(self.dir)) as page:
            def guest() -> None:
                time.sleep(0.7)
                self.assertEqual(page.guest_read(), [1 << 0x0D, 0, 0, 0])
                time.sleep(0.7)
                self.assertEqual(page.guest_read(), [0, 0, 0, 0])

            reader = threading.Thread(target=guest)
            reader.start()
            observed, cleared = page.press_observed(0x0D, timeout=3.0)
            reader.join()
            self.assertEqual((observed, cleared), (1, 1))

    def test_release_timeout_is_named(self) -> None:
        with driver.InputPage(make_page(self.dir)) as page:
            def guest() -> None:
                time.sleep(0.1)
                self.assertEqual(page.guest_read(), [1 << 0x0D, 0, 0, 0])

            reader = threading.Thread(target=guest)
            reader.start()
            with self.assertRaises(driver.ReleaseNotSampled):
                page.press_observed(0x0D, timeout=0.25)
            reader.join()

    def test_press_reports_a_guest_that_never_reads(self) -> None:
        with driver.InputPage(make_page(self.dir)) as page:
            with self.assertRaises(driver.NotSampled) as caught:
                page.press_observed(0x0D, timeout=0.1)
            self.assertEqual(str(caught.exception), "guest did not sample the key")
            self.assertEqual(page.guest_read(), [0, 0, 0, 0])

    def test_unfocused_page_is_named(self) -> None:
        with driver.InputPage(make_page(self.dir, focused=0)) as page:
            with self.assertRaises(driver.NotFocused):
                page.press_observed(0x0D, timeout=0.1)


if __name__ == "__main__":
    unittest.main()
