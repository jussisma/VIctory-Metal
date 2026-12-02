// Shared by the native host and Win64 guest. The host owns `seq`, `focused`
// and `vk_bits`; the guest writes only its own observation counters, below.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

pub const LEN: usize = 4096;
const MAGIC: [u8; 4] = *b"VMIN";
const VERSION: u32 = 2;
/// The first version with the press-observation latch.
const LATCH_VERSION: u32 = 2;

/// One 4 KiB page. Offsets 8/16/24 are the published version-1 layout and
/// never move; the latch is additive tail state.
///
/// | offset | field |
/// |---|---|
/// | 0 | magic `VMIN` |
/// | 4 | version (1 or 2) |
/// | 8 | `seq`, odd while the host writes key state |
/// | 16 | `focused` |
/// | 24 | `vk_bits[4]`, 256 virtual keys |
/// | 56 | `observed[256]`, reads that saw that key set |
/// | 1080 | `cleared[256]`, reads that saw that key clear |
/// | 2104 | `reads`, successful guest reads |
///
/// Version-1 writers leave the tail zero, so `valid` accepts both versions
/// and every latch accessor reads zero on a version-1 page. The guest only
/// records when the page is version 2 and the mapping is writable.
#[repr(C, align(4096))]
pub struct InputPage {
    magic: [u8; 4],
    version: u32,
    seq: AtomicU64,
    focused: AtomicU32,
    vk_bits: [AtomicU64; 4],
    observed: [AtomicU32; 256],
    cleared: [AtomicU32; 256],
    reads: AtomicU64,
}

const _: () = {
    assert!(std::mem::size_of::<InputPage>() == LEN);
    assert!(std::mem::align_of::<InputPage>() == LEN);
    assert!(std::mem::offset_of!(InputPage, seq) == 8);
    assert!(std::mem::offset_of!(InputPage, focused) == 16);
    assert!(std::mem::offset_of!(InputPage, vk_bits) == 24);
    assert!(std::mem::offset_of!(InputPage, observed) == 56);
    assert!(std::mem::offset_of!(InputPage, cleared) == 1080);
    assert!(std::mem::offset_of!(InputPage, reads) == 2104);
};

/// Why `press_observed` did not finish. A driver reports the named failure
/// instead of silently pressing again.
#[cfg(any(target_os = "macos", test))]
#[allow(dead_code)] // the writer API is exercised by the macOS driver/tests
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressError {
    /// The page is version 1 and has no latch region.
    NoLatch,
    /// The guest did not read the page while the key was held.
    NotSampled,
    /// The guest did not read the page after the key was released.
    ReleaseNotSampled,
}

#[cfg(any(target_os = "macos", test))]
impl std::fmt::Display for PressError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoLatch => "input page version 1 has no press-observation latch",
            Self::NotSampled => "guest did not sample the key",
            Self::ReleaseNotSampled => "guest did not sample the key release",
        })
    }
}

#[cfg(any(target_os = "macos", test))]
impl std::error::Error for PressError {}

pub fn path(share: Option<&Path>) -> Option<PathBuf> {
    std::env::var_os("VICTORY_METAL_INPUT_PAGE")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| share.map(|dir| dir.join("input.v1.page")))
}

impl InputPage {
    #[cfg(any(target_os = "macos", test))]
    pub fn new() -> Self {
        Self {
            magic: MAGIC,
            version: VERSION.to_le(),
            seq: AtomicU64::new(0),
            focused: AtomicU32::new(0),
            vk_bits: std::array::from_fn(|_| AtomicU64::new(0)),
            observed: std::array::from_fn(|_| AtomicU32::new(0)),
            cleared: std::array::from_fn(|_| AtomicU32::new(0)),
            reads: AtomicU64::new(0),
        }
    }

    fn version(&self) -> u32 {
        u32::from_le(self.version)
    }

    /// Version 2 pages carry the latch. A version-1 page's tail is absent and
    /// reads as zero.
    fn latched(&self) -> bool {
        self.version() >= LATCH_VERSION
    }

    /// Accepts the version-1 layout as well as the current one: an old writer
    /// leaves the latch tail zero, which behaves exactly as before.
    #[cfg(any(windows, test))]
    pub fn valid(&self) -> bool {
        self.magic == MAGIC && matches!(self.version(), 1 | VERSION)
    }

    /// Instantaneous key bits. Kept for existing callers and records the
    /// latch observation. A caller on a read-only mapping must use
    /// `read(false)` instead; the guest does.
    #[cfg(any(windows, test))]
    #[allow(dead_code)] // retained for version-1 callers; the guest uses `read`
    pub fn keys(&self) -> [u64; 4] {
        self.read(true).unwrap_or([0; 4])
    }

    /// One successful shared-page read: `Some(bits)` only when `seq` was even
    /// before and after the read and the page was focused. A torn or
    /// unfocused read is `None` and records nothing.
    ///
    /// When `record` is true on a version-2 page this advances `reads`, and
    /// for each bit advances `observed` when the bit is set or `cleared` when
    /// it is clear. The guest passes false on a read-only mapping.
    #[cfg(any(windows, test))]
    pub fn read(&self, record: bool) -> Option<[u64; 4]> {
        let before = u64::from_le(self.seq.load(SeqCst));
        if before & 1 != 0 || self.focused.load(SeqCst) != 1u32.to_le() {
            return None;
        }
        let bits = self
            .vk_bits
            .each_ref()
            .map(|word| u64::from_le(word.load(SeqCst)));
        if u64::from_le(self.seq.load(SeqCst)) != before {
            return None;
        }
        if record && self.latched() {
            self.reads.fetch_add(1, SeqCst);
            for (word, word_bits) in bits.iter().enumerate() {
                for bit in 0..64 {
                    let vk = word * 64 + bit;
                    if word_bits & (1 << bit) != 0 {
                        self.observed[vk].fetch_add(1, SeqCst);
                    } else {
                        self.cleared[vk].fetch_add(1, SeqCst);
                    }
                }
            }
        }
        Some(bits)
    }

    /// Successful reads that saw `vk` set. Version-1 pages have no latch and
    /// return zero.
    #[cfg(any(target_os = "macos", test))]
    pub fn observed(&self, vk: u8) -> u32 {
        if self.latched() {
            self.observed[usize::from(vk)].load(SeqCst)
        } else {
            0
        }
    }

    /// Successful reads that saw `vk` clear.
    #[cfg(any(target_os = "macos", test))]
    pub fn cleared(&self, vk: u8) -> u32 {
        if self.latched() {
            self.cleared[usize::from(vk)].load(SeqCst)
        } else {
            0
        }
    }

    /// Successful guest reads recorded so far.
    #[cfg(any(target_os = "macos", test))]
    #[allow(dead_code)] // diagnostics and tests; the protocol waits on per-key counters
    pub fn reads(&self) -> u64 {
        if self.latched() {
            self.reads.load(SeqCst)
        } else {
            0
        }
    }

    /// The scripted-press protocol: hold `vk` until the guest's `observed`
    /// counter advances, release it, then wait until a successful read saw the
    /// key clear. Bounded by `timeout`. The key is always released.
    ///
    /// A caller can distinguish "the guest never sampled it" (`NotSampled`)
    /// from "the guest sampled the press but not the release"
    /// (`ReleaseNotSampled`) and from a version-1 page (`NoLatch`).
    #[cfg(any(target_os = "macos", test))]
    #[allow(dead_code)] // the writer API is exercised by the macOS driver/tests
    pub fn press_observed(&self, vk: u8, timeout: std::time::Duration) -> Result<(), PressError> {
        if !self.latched() {
            return Err(PressError::NoLatch);
        }
        let deadline = std::time::Instant::now().checked_add(timeout);
        let expired = || deadline.is_none_or(|deadline| std::time::Instant::now() >= deadline);
        let before = self.observed(vk);
        self.key(vk, true);
        while self.observed(vk) == before {
            if expired() {
                self.key(vk, false);
                return Err(PressError::NotSampled);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let released = self.cleared(vk);
        self.key(vk, false);
        while self.cleared(vk) == released {
            if expired() {
                return Err(PressError::ReleaseNotSampled);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
    }

    #[cfg(any(target_os = "macos", test))]
    fn update(&self, write: impl FnOnce()) {
        let seq = u64::from_le(self.seq.load(SeqCst));
        self.seq.store(seq.wrapping_add(1).to_le(), SeqCst);
        write();
        self.seq.store(seq.wrapping_add(2).to_le(), SeqCst);
    }

    #[cfg(any(target_os = "macos", test))]
    pub fn focus(&self, focused: bool) {
        let value = u32::from(focused).to_le();
        if self.focused.load(SeqCst) != value {
            self.update(|| {
                self.focused.store(value, SeqCst);
                if !focused {
                    for word in &self.vk_bits {
                        word.store(0, SeqCst);
                    }
                }
            });
        }
    }

    #[cfg(any(target_os = "macos", test))]
    pub fn key(&self, vk: u8, pressed: bool) {
        if self.focused.load(SeqCst) == 0 {
            return;
        }
        let word = &self.vk_bits[usize::from(vk >> 6)];
        let old = u64::from_le(word.load(SeqCst));
        let mask = 1 << (vk & 63);
        let new = if pressed { old | mask } else { old & !mask };
        if new != old {
            self.update(|| word.store(new.to_le(), SeqCst));
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn input_page_clears_keys_on_focus_loss() {
        let page = InputPage::new();
        page.focus(true);
        page.key(13, true);
        assert_eq!(page.keys(), [1 << 13, 0, 0, 0]);
        page.key(13, false);
        assert_eq!(page.keys(), [0; 4]);
        page.key(255, true);
        assert_eq!(page.keys(), [0, 0, 0, 1 << 63]);
        page.focus(false);
        assert_eq!(page.keys(), [0; 4]);
        page.focus(true);
        assert_eq!(page.keys(), [0; 4]);
    }

    #[test]
    fn observed_counts_each_read_that_sees_the_key() {
        let page = InputPage::new();
        page.focus(true);
        page.key(13, true);
        assert_eq!(page.read(true), Some([1 << 13, 0, 0, 0]));
        assert_eq!(page.observed(13), 1);
        assert_eq!(page.read(true), Some([1 << 13, 0, 0, 0]));
        assert_eq!(page.observed(13), 2);
        // Release: the counter stops advancing, the clear counter starts.
        page.key(13, false);
        assert_eq!(page.read(true), Some([0; 4]));
        assert_eq!(page.observed(13), 2);
        assert_eq!(page.cleared(13), 1);
        assert_eq!(page.reads(), 3);
    }

    #[test]
    fn a_press_shorter_than_a_frame_is_latched_exactly_once() {
        let page = InputPage::new();
        page.focus(true);
        // The writer presses and releases inside one guest frame; the single
        // read that happens to sample it reports the press once.
        page.key(b'K', true);
        assert_eq!(page.read(true), Some([0, 1 << 11, 0, 0]));
        page.key(b'K', false);
        assert_eq!(page.read(true), Some([0; 4]));
        assert_eq!(page.observed(b'K'), 1);
    }

    #[test]
    fn torn_and_unfocused_reads_record_nothing() {
        let page = InputPage::new();
        page.focus(true);
        page.key(13, true);
        let even = u64::from_le(page.seq.load(SeqCst));
        page.seq.store(even.wrapping_add(1).to_le(), SeqCst);
        assert_eq!(page.read(true), None);
        assert_eq!(page.keys(), [0; 4]);
        assert_eq!(page.observed(13), 0);
        assert_eq!(page.cleared(13), 0);
        assert_eq!(page.reads(), 0);
        page.seq.store(even.wrapping_add(2).to_le(), SeqCst);
        page.focus(false);
        assert_eq!(page.read(true), None);
        assert_eq!(page.observed(13), 0);
        assert_eq!(page.reads(), 0);
    }

    #[test]
    fn version_one_page_parses_and_records_nothing() {
        let mut page = InputPage::new();
        page.version = 1u32.to_le();
        assert!(page.valid());
        page.focus(true);
        page.key(13, true);
        // Same instantaneous keys as before the latch existed.
        assert_eq!(page.keys(), [1 << 13, 0, 0, 0]);
        assert_eq!(page.keys(), [1 << 13, 0, 0, 0]);
        // The tail is treated as absent.
        assert_eq!(page.observed(13), 0);
        assert_eq!(page.cleared(13), 0);
        assert_eq!(page.reads(), 0);
        assert_eq!(
            page.press_observed(13, Duration::from_millis(10)),
            Err(PressError::NoLatch)
        );
    }

    #[test]
    fn press_observed_succeeds_against_a_slow_reader() {
        let page = Arc::new(InputPage::new());
        page.focus(true);
        let reader = {
            let page = Arc::clone(&page);
            std::thread::spawn(move || {
                // A guest frame is 700 ms: the press must survive it.
                std::thread::sleep(Duration::from_millis(700));
                assert_eq!(page.read(true), Some([1 << 13, 0, 0, 0]));
                std::thread::sleep(Duration::from_millis(700));
                assert_eq!(page.read(true), Some([0; 4]));
            })
        };
        page.press_observed(13, Duration::from_secs(3)).unwrap();
        reader.join().unwrap();
        assert_eq!(page.observed(13), 1);
        assert_eq!(page.cleared(13), 1);
    }

    #[test]
    fn press_observed_reports_a_guest_that_never_reads() {
        let page = InputPage::new();
        page.focus(true);
        let error = page
            .press_observed(13, Duration::from_millis(50))
            .unwrap_err();
        assert_eq!(error, PressError::NotSampled);
        assert_eq!(error.to_string(), "guest did not sample the key");
        // The key is not left held.
        assert_eq!(page.read(true), Some([0; 4]));
        assert_eq!(page.observed(13), 0);
    }
}
