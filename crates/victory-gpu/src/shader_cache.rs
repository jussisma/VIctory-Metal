//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of VIctory keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `victory-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `victory translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{
    HostShader, PositionRow, PositionSource, StaticSampler, StatsSource, StatsUnavailable,
    TranslatedShader, TranslationStats, UserData, ZeroStubClass, ZeroStubCounts,
};
use victory_shader::{FourCC, HwStage, RootType, UsedResource};

/// A cached translation: the host shader, the clip position's provenance the
/// same lowering produced beside it (ADR-111) and the translation's own
/// statistics with the seam that produced them (task C32). The three come from
/// one lowering, so a cache hit produces the same rows a miss does.
pub type CachedShader = TranslatedShader;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened.
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let dir = match std::env::var_os("VICTORY_SHADER_CACHE_DIR") {
        Some(value) if value == "none" => return None,
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => dir,
    };
    let dir = dir.join(&blake3::Hash::from(*build()).to_hex()[..16]);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// Shaders found in the cache and translated since the start.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Why a lookup did or did not serve an entry (Cycle 57). The old `cached`
/// bool could not tell a first sight of a container from an entry that was
/// present but unreadable, or from a run with no cache at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheProbe {
    /// An entry was read back unchanged.
    Hit,
    /// No entry existed for this content; the container was converted.
    MissKey,
    /// An entry existed but could not be read or decoded; it was removed and
    /// the container converted again.
    MissUnreadable,
    /// No cache is open (`VICTORY_SHADER_CACHE_DIR=none` or open failed).
    Disabled,
}

impl CacheProbe {
    pub fn name(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::MissKey => "miss-key",
            Self::MissUnreadable => "miss-unreadable",
            Self::Disabled => "disabled",
        }
    }

    pub fn is_hit(self) -> bool {
        self == Self::Hit
    }
}

/// What a translation depends on besides its container: the translator
/// (`victory_shader::SOURCE_HASH`: its sources, manifest, the lock file and
/// the compiler), the entry's encoding (this file's text) and the
/// translation settings (the loop limit, which a diagnostics build can
/// change at run time, and whether the host's waves are 32 lanes at most,
/// [`host_wave32`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        key(victory_shader::SOURCE_HASH, ENCODING, limit, host_wave32())
    })
}

/// Whether translations are for a host of 32-lane waves: the native Metal
/// backend's (Apple GPUs' simdgroups are 32 lanes; no device query gates it),
/// the D3DMetal switch's (`narrow_waves` says the host runs a wave64 program
/// in 32-lane waves, so it is declared 32 at most too: ADR-025a), or the
/// device's (made here if it is not yet: the cache belongs to the GPU it was
/// filled on, as the pipeline library does). A `CheckFeatureSupport` that
/// failed answers false here but must not leave `narrow_waves` without
/// `host_wave32`: the translator refuses that pair (`ShaderError::Options`).
fn host_wave32() -> bool {
    crate::backend::metal_selected()
        || narrow_waves()
        || crate::host::host().is_some_and(crate::host::Host::wave32)
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

fn key(translator: &str, encoding: &[u8], limit: u32, wave32: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(&[u8::from(wave32)]);
    *h.finalize().as_bytes()
}

/// Whether translations put 64-bit image atomics under locks: under Wine,
/// whose D3DMetal claims the atomics and leaves the texels untouched.
/// `VICTORY_ATOMIC_LOCKS=0` or `1` overrides.
fn atomic_locks() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| match std::env::var("VICTORY_ATOMIC_LOCKS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether the lanes of a wave first try their 64-bit atomics' locks in
/// rounds before the lanes still not done take turns (`emit`, "Atomic
/// locks"; #240): wherever [`atomic_locks`] are on. In the game the rounds
/// took a world frame from 7.9 to 2.5 s on an M2 Max, from 5.29 to 0.71 s
/// on an M4 Pro and from 2.9 to 0.88 s on an M4, and left no GPU resets.
/// `VICTORY_ATOMIC_LOCK_ROUNDS=0` goes back to the turns alone.
fn atomic_lock_rounds() -> bool {
    static ROUNDS: OnceLock<bool> = OnceLock::new();
    *ROUNDS.get_or_init(|| {
        let var = std::env::var("VICTORY_ATOMIC_LOCK_ROUNDS").ok();
        rounds_on(atomic_locks(), var.as_deref())
    })
}

/// Whether a glc-clear 64-bit `umax` first reduces each texel's lanes of
/// a wave to their maximum key, one representative locking (`emit`,
/// "Atomic locks"; #240): opt-in while it is measured,
/// `VICTORY_ATOMIC_UMAX=1`. Only with [`atomic_lock_rounds`].
fn atomic_umax() -> bool {
    static UMAX: OnceLock<bool> = OnceLock::new();
    *UMAX.get_or_init(|| {
        atomic_lock_rounds() && std::env::var("VICTORY_ATOMIC_UMAX").as_deref() == Ok("1")
    })
}

/// The rounds, given whether the locks are on and
/// `VICTORY_ATOMIC_LOCK_ROUNDS`: on with the locks unless it is `0`.
fn rounds_on(locks: bool, var: Option<&str>) -> bool {
    locks && var != Some("0")
}

/// Whether compute shaders' biased samples run as scaled gradient samples:
/// under Wine, whose D3DMetal ignores the bias there (#30).
/// `VICTORY_BIAS_AS_GRADIENTS=0` or `1` overrides.
fn bias_as_gradients() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_BIAS_AS_GRADIENTS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations take wave64 programs to run in 32-lane host waves:
/// under Wine, whose D3DMetal reports 32 lanes and ignores `WaveSize(64)`.
/// `VICTORY_NARROW_WAVES=0` or `1` overrides.
fn narrow_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_NARROW_WAVES").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether BVH node intersection instructions answer miss immediately without
/// reading unbuilt structures in title memory (`VICTORY_BVH_NO_HIT=1`, opt-in).
pub(crate) fn bvh_no_hit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_BVH_NO_HIT"))
}

/// Whether this runs under Wine (on a Mac: D3DMetal's D3D12).
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll is always loaded; both names end with a NUL.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

#[cfg(not(windows))]
pub(crate) fn under_wine() -> bool {
    false
}

/// [`build`] for translations with host workarounds (atomic locks, their
/// rounds and umax reduction, bias as gradients, narrow waves, BVH no-hit):
/// their own cache entries, one per combination.
pub(crate) fn translation_build(options: victory_shader::emit::Options) -> &'static [u8; 32] {
    let locks = options.atomic_locks;
    let bias = options.bias_as_gradients;
    let narrow = options.narrow_waves;
    let rounds = locks && options.atomic_lock_rounds;
    let umax = rounds && options.atomic_umax;
    let no_hit = options.bvh_no_hit;
    if !locks && !bias && !narrow && !no_hit {
        return build();
    }
    static BUILDS: [OnceLock<[u8; 32]>; 64] = [const { OnceLock::new() }; 64];
    let n = usize::from(locks)
        | usize::from(bias) << 1
        | usize::from(narrow) << 2
        | usize::from(rounds) << 3
        | usize::from(umax) << 4
        | usize::from(no_hit) << 5;
    BUILDS[n].get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(build());
        if locks {
            h.update(b"atomic locks");
        }
        if rounds {
            h.update(b"atomic lock rounds");
        }
        if umax {
            h.update(b"atomic umax");
        }
        if bias {
            h.update(b"bias as gradients");
        }
        if narrow {
            h.update(b"narrow waves");
        }
        if no_hit {
            h.update(b"bvh no hit");
        }
        *h.finalize().as_bytes()
    })
}

pub(crate) fn runtime_options() -> victory_shader::emit::Options {
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    // Under Wine (D3DMetal), 64-bit image atomics run under locks: its own
    // leave the texels untouched (`emit`, "Atomic locks"). On a host of
    // 32-lane waves, wave64 programs run in halves (`build` keys on it).
    // ADR-025a: `host_wave32` is set on every such host (native Metal, the
    // `narrow_waves` switch, the device query) and the translator refuses
    // `narrow_waves` without it, so this pair is always sound.
    victory_shader::emit::Options {
        view_marks: true,
        atomic_locks: atomic_locks(),
        atomic_lock_rounds: atomic_lock_rounds(),
        atomic_umax: atomic_umax(),
        bias_as_gradients: bias_as_gradients(),
        host_wave32: host_wave32(),
        narrow_waves: narrow_waves(),
        bvh_no_hit: bvh_no_hit(),
        wave64_two_slot: false,
    }
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
///
/// A success is recorded with the pipeline census
/// ([`crate::pipeline::census::remember_translation`]) by the artifact's own DXIL, so
/// registration can publish the translation's rows without the console payload
/// being parsed again (task C32) — on a hit as on a miss.
pub fn host_shader(container: &[u8]) -> (Result<CachedShader, String>, bool) {
    let (translated, probe) = host_shader_probed(container);
    (translated, probe.is_hit())
}

/// [`host_shader`] with the lookup's own reason, so a caller can state
/// whether a slow conversion was a first sight (`miss-key`), an unreadable
/// entry (`miss-unreadable`), or no cache at all (`disabled`).
pub fn host_shader_probed(container: &[u8]) -> (Result<CachedShader, String>, CacheProbe) {
    let (made, probe, _) = translate_probed(container, false);
    (made.map(|(shader, _)| shader), probe)
}

/// [`host_shader_probed`] beside the console resources the translated program
/// declares — the list the pipeline's bind metadata needs — and where a cold
/// translation's wall time went.
///
/// The translation already reads the container and decodes its program; the
/// `used` list comes out of that same read ([`translate_with_used`]), so a
/// cold translation parses the container once instead of twice (Cycle 59).
/// A cache entry cannot carry the list without changing the key, so a hit
/// parses the container once for it; that is the one parse a hit always cost.
pub(crate) fn host_shader_with_used(
    container: &[u8],
) -> (Made, CacheProbe, TranslationTimings) {
    translate_probed(container, true)
}

/// A translation beside the console resources its program declares.
type Made = Result<(CachedShader, Vec<UsedResource>), String>;

/// Where a translation's wall time went, in microseconds, for the appended
/// `shader translated` fields (Cycle 59). A cache hit records no translation
/// and no write.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TranslationTimings {
    /// The parse, decode, lowering and emission (`emit`'s stages).
    pub(crate) translate_us: u64,
    /// Encoding and publishing the entry into the shader cache (a miss only).
    pub(crate) cache_write_us: u64,
}

/// [`host_shader_with_used`] for an ordinary lookup, and the shared body of
/// both entry points: `used` selects whether a cache hit parses the container
/// for the resource list (a miss always has it from the conversion).
fn translate_probed(container: &[u8], used: bool) -> (Made, CacheProbe, TranslationTimings) {
    let options = runtime_options();
    let translate_us = AtomicU64::new(0);
    let translate = |c: &[u8]| {
        let started = Instant::now();
        let made =
            crate::pipeline::translate_with_used(c, options).map_err(|e| e.to_string());
        let us: u64 = started
            .elapsed()
            .as_micros()
            .try_into()
            .unwrap_or(u64::MAX);
        translate_us.fetch_add(us, Ordering::Relaxed);
        made
    };
    let build = translation_build(options);
    let (made, probe, cache_write_us) = match CACHE.get() {
        Some(cache) => cached_probe(cache, build, container, translate, used),
        None => (translate(container), CacheProbe::Disabled, 0),
    };
    if let Ok((shader, _)) = &made {
        crate::pipeline::census::remember_translation(shader);
    }
    let timings = TranslationTimings {
        translate_us: translate_us.load(Ordering::Relaxed),
        cache_write_us,
    };
    (made, probe, timings)
}

/// The console resources the program in `container` declares: one parse and
/// one decode, for a cache hit whose entry predates the used list.
fn used_resources(container: &[u8]) -> Result<Vec<UsedResource>, String> {
    let c = victory_shader::Container::parse(container).map_err(|e| e.to_string())?;
    let used = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|p| {
                matches!(
                    p.stage,
                    HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
                )
            })
            .map(|p| p.used)
            .unwrap_or_default(),
        None => Vec::new(),
    };
    Ok(used)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit;
/// `made` keeps a miss's translation beside the program's used resources, so
/// the entry just written is not read back (the first read of a new file costs
/// about as much as a small translation where a virus scanner looks at it:
/// 0.5-3 ms here). `write_us` accumulates how long encoding and publishing the
/// entry took.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<Made>>,
    write_us: AtomicU64,
}

impl<F: Fn(&[u8]) -> Made + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning of the
        // translation; the payload's own shape is versioned here, because
        // version 2 appends the clip position's provenance record (ADR-111),
        // version 3 the translation's own statistics and their seam (task
        // C32), and version 4 the zero-stub class breakdown (task C37).
        4
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let made = (self.translate)(&input[32..]);
        // Encoding the entry is cache-side work: price it with the write.
        let encode = Instant::now();
        let bytes = encode_made(&made);
        let us: u64 = encode
            .elapsed()
            .as_micros()
            .try_into()
            .unwrap_or(u64::MAX);
        self.write_us.fetch_add(us, Ordering::Relaxed);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        Ok(bytes)
    }
    fn published(&self, elapsed: Duration) {
        let us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
        self.write_us.fetch_add(us, Ordering::Relaxed);
    }
}

#[cfg(test)]
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<CachedShader, String> + Send + Sync,
) -> (Result<CachedShader, String>, bool) {
    // The tests here hold the entry and the probe, not the used list: a
    // conversion in this test makes no resources.
    let translate = move |c: &[u8]| translate(c).map(|shader| (shader, Vec::new()));
    let (result, probe, _) = cached_probe(cache, build, container, translate, false);
    (result.map(|(shader, _)| shader), probe.is_hit())
}

fn cached_probe(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Made + Send + Sync,
    used: bool,
) -> (Made, CacheProbe, u64) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
        write_us: AtomicU64::new(0),
    };
    let made = || {
        converter
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    let write_us = || converter.write_us.load(Ordering::Relaxed);
    let mut probe = CacheProbe::MissKey;
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some(made) = made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return (made, CacheProbe::MissKey, write_us());
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            let made = match shader {
                Ok(shader) => used_on_hit(container, used).map(|used| (shader, used)),
                Err(reason) => Err(reason),
            };
            return (
                made,
                if hit {
                    CacheProbe::Hit
                } else {
                    CacheProbe::MissKey
                },
                write_us(),
            );
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        probe = CacheProbe::MissUnreadable;
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    // A translation whose entry could not be written is not made again.
    (
        made().unwrap_or_else(|| (converter.translate)(container)),
        probe,
        write_us(),
    )
}

/// The used-resource list a cache hit did not store: the entry cannot carry
/// it without changing the cache key, so it costs one parse. A lookup that
/// does not need it (the draw path's own [`host_shader_probed`]) pays
/// nothing.
fn used_on_hit(container: &[u8], used: bool) -> Result<Vec<UsedResource>, String> {
    if used {
        used_resources(container)
    } else {
        Ok(Vec::new())
    }
}

const MAGIC: &[u8; 4] = b"VSH3";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// The stage tags [`TranslationStats::stage`] uses, in [`STAGES`]' order: the
/// same eight stages, so one index names either.
const STATS_STAGES: [&str; 8] = ["ls", "hs", "es", "gs", "vs", "ps", "ms", "cs"];

/// The zero-stub classes in the order their record codes use: the same four
/// [`ZeroStubCounts`] fields, in [`ZeroStubClass::ALL`]'s order.
const ZERO_STUB_CLASSES: [ZeroStubClass; 4] = [
    ZeroStubClass::UserData,
    ZeroStubClass::Descriptor,
    ZeroStubClass::TitleMemory,
    ZeroStubClass::ConstantTable,
];

/// The bounded reason vocabulary a zero stub states (keep in step with
/// `stats::zero_stub` and `stats::user_data_stub` in `victory-shader`). The
/// entry stores the reason's text; a reason outside this table is not turned
/// into a fabricated `&'static str` — the exact class count is kept and only
/// the reason text is left unstated.
const ZERO_STUB_REASONS: [&str; 5] = [
    "no_layout",
    "untracked",
    "heap_dword",
    "uncovered_dword",
    "root_descriptor",
];

/// Marks the trailing zero-stub class section (task C37): the counts by class
/// and the bounded reasons. A version 3 entry ends before it and decodes with
/// its total and no class, never a guessed one.
const ZERO_STUB_MAGIC: &[u8; 4] = b"ZSC1";

/// Every [`StatsUnavailable`] class, so the entry can carry one by index.
const UNAVAILABLE: [StatsUnavailable; 5] = [
    StatsUnavailable::NotAContainer,
    StatsUnavailable::NotAVertexProgram,
    StatsUnavailable::NoProgram,
    StatsUnavailable::TranslationFailed,
    StatsUnavailable::Undecodable,
];

/// The seam a row came from, as one word: `0` container, `1` program, `2` emit,
/// `3 + n` the word probe at offset `n`.
fn source_code(source: StatsSource) -> u32 {
    match source {
        StatsSource::Container => 0,
        StatsSource::Program => 1,
        StatsSource::Emit => 2,
        StatsSource::ProgramAt(skipped) => 3 + skipped as u32,
    }
}

fn source_from(code: u32) -> Option<StatsSource> {
    Some(match code {
        0 => StatsSource::Container,
        1 => StatsSource::Program,
        2 => StatsSource::Emit,
        // The probe is bounded to eight words; anything past it is damage.
        3..=11 => StatsSource::ProgramAt(code as usize - 3),
        _ => return None,
    })
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<CachedShader, String>) -> Vec<u8> {
    encode_record(translation.as_ref().map_err(|e| e.as_str()), true)
}

/// A conversion's made artifact and the used-resource list beside it: the
/// entry stores only the artifact, so the list is not part of the key.
fn encode_made(made: &Made) -> Vec<u8> {
    match made {
        Ok((shader, _)) => encode_record(Ok(shader), true),
        Err(reason) => encode_record(Err(reason.as_str()), true),
    }
}

/// The version 3 record: the same bytes without the zero-stub class section.
/// Test-only, so the decode of an entry written before task C37 is exercised.
#[cfg(test)]
fn encode_version_3(translation: &Result<CachedShader, String>) -> Vec<u8> {
    encode_record(translation.as_ref().map_err(|e| e.as_str()), false)
}

fn encode_record(translation: Result<&CachedShader, &str>, classes: bool) -> Vec<u8> {
    let shader = match translation {
        Ok(shader) => shader,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    let (s, row) = (&shader.host, shader.position_row);
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory,
        memory_writes,
        view_addresses,
        heap,
        heap_writes,
        view_marks,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, root_srv_bytes.len() as u32);
    for &(slot, end) in root_srv_bytes {
        word(&mut out, u32::from(slot));
        word(&mut out, end);
    }
    // Cycle 60: the table entries the code reads travel with the artifact, so
    // a hit binds every entry a miss does.
    word(&mut out, shader.table_reads.len() as u32);
    for &(slot, dword) in &shader.table_reads {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5,
    );
    // ADR-111: the clip position's provenance travels with the translation, so
    // a cache hit publishes the same row a miss does. One presence byte, then
    // four channel tags and the fill-one mask: enum tags only.
    out.push(u8::from(row.is_some()));
    for tag in row.map_or([0u8; 4], |row| row.sources.map(PositionSource::code)) {
        out.push(tag);
    }
    out.push(row.map_or(0, |row| row.fill_one));
    out.push(u8::from(row.is_some_and(|row| row.reads_vertex_id)));
    out.push(u8::from(row.is_some_and(|row| row.reads_stage_in)));
    // Task C32: the translation's own numbers and the seam that produced them.
    // Every field a published row states travels, so a hit states the row a
    // miss does; the mnemonic breakdown (bounded to eight classes, printed by
    // no row) is a census aid computed on a fresh translation only.
    out.extend(source_code(shader.source).to_le_bytes());
    match &shader.stats {
        Ok(stats) => {
            out.push(1);
            let stage = stats
                .stage
                .and_then(|name| STATS_STAGES.iter().position(|&s| s == name))
                .map_or(u32::MAX, |index| index as u32);
            word(&mut out, stage);
            for count in [
                stats.instruction_count,
                stats.unimplemented_op_count,
                stats.zero_stub_reads,
                stats.exp_pos0_count,
                stats.exp_mrt0_count,
                stats.reads_texture_count,
                stats.reads_interp_count,
                stats.reads_smem_count,
            ] {
                word(&mut out, count as u32);
            }
            out.push(
                u8::from(stats.exp_pos0_compr)
                    | u8::from(stats.exp_mrt0_compr) << 1
                    | u8::from(stats.exp_pos0_done) << 2,
            );
            out.push(stats.exp_pos0_en_mask);
            out.push(stats.exp_mrt0_en_mask);
            word(&mut out, stats.reads_sgpr_mask);
            out.push(stats.vertex_id_vgpr.unwrap_or(0xFF));
            out.push(stats.instance_id_vgpr.unwrap_or(0xFF));
            match &stats.clip_eval {
                Some(eval) => {
                    out.push(1);
                    for position in eval {
                        for value in position {
                            word(&mut out, value.to_bits());
                        }
                    }
                }
                None => out.push(0),
            }
            match &stats.clip_eval_blocker {
                Some(why) => {
                    word(&mut out, why.len() as u32);
                    out.extend_from_slice(why.as_bytes());
                }
                None => word(&mut out, 0),
            }
            // Task C37: the zero-stub breakdown the row prints travels with
            // the entry, so a hit names the class a fresh translation named.
            // The totals above are the exact sum of these counts; a reason is
            // its bounded text.
            if classes {
                out.extend_from_slice(ZERO_STUB_MAGIC);
                let counts = stats.zero_stub_classes;
                for count in [
                    counts.user_data,
                    counts.descriptor,
                    counts.title_memory,
                    counts.constant_table,
                ] {
                    word(&mut out, count as u32);
                }
                word(&mut out, stats.zero_stub_reasons.len() as u32);
                for (class, reason, count) in &stats.zero_stub_reasons {
                    let class = ZERO_STUB_CLASSES
                        .iter()
                        .position(|known| known == class)
                        .map_or(0xff, |index| index as u8);
                    out.push(class);
                    word(&mut out, reason.len() as u32);
                    out.extend_from_slice(reason.as_bytes());
                    word(&mut out, *count as u32);
                }
            }
        }
        Err(why) => {
            out.push(0);
            // Fail closed: a class not in the table is written as `0xff`,
            // which `decode` rejects rather than reading as another class.
            let class = UNAVAILABLE
                .iter()
                .position(|c| c == why)
                .map_or(0xff, |index| index as u8);
            out.push(class);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<Result<CachedShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_srv_bytes = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_srv_bytes.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut table_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        table_reads.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let memory = r.word()?;
    // ADR-111: the record the encoder appends. A miss always writes it, so a
    // well-formed entry that stops here predates it and is re-translated
    // rather than read without its row.
    let present = *r.take(1)?.first()?;
    let mut sources = [PositionSource::Program; 4];
    for source in &mut sources {
        *source = PositionSource::from_code(*r.take(1)?.first()?)?;
    }
    let fill_one = *r.take(1)?.first()?;
    let reads_vertex_id = *r.take(1)?.first()? != 0;
    let reads_stage_in = *r.take(1)?.first()? != 0;
    let row = (present != 0).then_some(PositionRow {
        sources,
        fill_one,
        reads_vertex_id,
        reads_stage_in,
    });
    // Task C32: the seam and the numbers, in the order `encode` writes them.
    let source = source_from(r.word()?)?;
    let stats = match *r.take(1)?.first()? {
        0 => {
            let class = *UNAVAILABLE.get(usize::from(*r.take(1)?.first()?))?;
            Err(class)
        }
        1 => {
            let stage = match r.word()? {
                u32::MAX => None,
                index => Some(*STATS_STAGES.get(index as usize)?),
            };
            let mut counts = [0u32; 8];
            for count in &mut counts {
                *count = r.word()?;
            }
            let [
                instruction_count,
                unimplemented_op_count,
                zero_stub_reads,
                exp_pos0_count,
                exp_mrt0_count,
                reads_texture_count,
                reads_interp_count,
                reads_smem_count,
            ] = counts.map(|n| n as usize);
            let flags = *r.take(1)?.first()?;
            let exp_pos0_en_mask = *r.take(1)?.first()?;
            let exp_mrt0_en_mask = *r.take(1)?.first()?;
            let reads_sgpr_mask = r.word()?;
            let vgpr = |byte: u8| (byte != 0xFF).then_some(byte);
            let vertex_id_vgpr = vgpr(*r.take(1)?.first()?);
            let instance_id_vgpr = vgpr(*r.take(1)?.first()?);
            let clip_eval = match *r.take(1)?.first()? {
                0 => None,
                _ => {
                    let mut eval = [[0f32; 4]; 3];
                    for position in &mut eval {
                        for value in position {
                            *value = f32::from_bits(r.word()?);
                        }
                    }
                    Some(eval)
                }
            };
            let len = r.word()? as usize;
            let clip_eval_blocker = match len {
                0 => None,
                len => Some(String::from_utf8(r.take(len)?.to_vec()).ok()?),
            };
            // Task C37: the trailing zero-stub breakdown. A version 3 entry
            // ends here: it recorded the total only, so its classes stay
            // unstated (`zclass=unknown`) rather than fabricated. Any other
            // trailing bytes must be this section; a damaged or unknown one
            // is refused and the container translated again.
            let (zero_stub_classes, zero_stub_reasons) = if r.0.is_empty() {
                (ZeroStubCounts::default(), Vec::new())
            } else {
                if r.take(4)? != ZERO_STUB_MAGIC {
                    return None;
                }
                let mut counts = [0u32; 4];
                for count in &mut counts {
                    *count = r.word()?;
                }
                let [user_data, descriptor, title_memory, constant_table] =
                    counts.map(|n| n as usize);
                let n = r.word()? as usize;
                let mut reasons = Vec::with_capacity(n.min(256));
                for _ in 0..n {
                    let class = *ZERO_STUB_CLASSES
                        .get(usize::from(*r.take(1)?.first()?))?;
                    let len = r.word()? as usize;
                    let text = std::str::from_utf8(r.take(len)?).ok()?;
                    let count = r.word()? as usize;
                    // A reason the translator no longer states leaves the
                    // class count exact and the reason unstated; it is never
                    // mapped to a different reason.
                    if let Some(reason) = ZERO_STUB_REASONS.iter().find(|known| **known == text) {
                        reasons.push((class, *reason, count));
                    }
                }
                (
                    ZeroStubCounts {
                        user_data,
                        descriptor,
                        title_memory,
                        constant_table,
                    },
                    reasons,
                )
            };
            Ok(TranslationStats {
                stage,
                instruction_count,
                unimplemented_op_count,
                // Not stored: no row prints the classes, and the encoder is
                // the only producer of entries.
                unimplemented_mnemonics: Vec::new(),
                zero_stub_reads,
                exp_pos0_count,
                exp_pos0_compr: flags & 1 != 0,
                exp_pos0_en_mask,
                exp_pos0_done: flags & 4 != 0,
                exp_mrt0_count,
                exp_mrt0_compr: flags & 2 != 0,
                exp_mrt0_en_mask,
                reads_texture_count,
                reads_interp_count,
                reads_smem_count,
                vertex_id_vgpr,
                instance_id_vgpr,
                reads_sgpr_mask,
                clip_eval,
                clip_eval_blocker,
                zero_stub_classes,
                zero_stub_reasons,
            })
        }
        _ => return None,
    };
    let host = HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        view_addresses: memory & 4 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        view_marks: memory & 32 != 0,
    };
    r.0.is_empty().then_some(Ok(TranslatedShader {
        host,
        position_row: row,
        source,
        stats,
        table_reads,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rounds are on wherever the locks are, `VICTORY_ATOMIC_LOCK_ROUNDS=0`
    /// turns them off, and without the locks there are none (#240).
    #[test]
    fn lock_rounds_are_on_with_the_locks_unless_turned_off() {
        assert!(rounds_on(true, None), "on by default with the locks");
        assert!(rounds_on(true, Some("1")), "the old opt-in still works");
        assert!(!rounds_on(true, Some("0")), "0 goes back to the turns");
        assert!(!rounds_on(false, None), "no rounds without the locks");
        assert!(!rounds_on(false, Some("1")), "nor when asked for");
    }

    #[test]
    fn env_shader_cache_reloads_vsh3() {
        const PHASE: &str = "VICTORY_TEST_SHADER_CACHE_PHASE";
        if let Some(phase) = std::env::var_os(PHASE) {
            let path = use_shader_cache(PathBuf::from("unused-default")).unwrap();
            assert!(path.starts_with(std::env::var_os("VICTORY_SHADER_CACHE_DIR").unwrap()));
            let (result, hit) = host_shader(b"synthetic invalid container for VSH3");
            assert!(result.is_err());
            assert_eq!(hit, phase == "read");
            assert_eq!(counts(), if hit { (1, 0) } else { (0, 1) });
            return;
        }
        let cache = tempfile::tempdir().unwrap();
        for phase in ["write", "read"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "shader_cache::tests::env_shader_cache_reloads_vsh3"])
                .env(PHASE, phase)
                .env("VICTORY_SHADER_CACHE_DIR", cache.path())
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            root_srv_bytes: vec![(1, 48), (5, 16384)],
            memory: true,
            memory_writes: true,
            view_addresses: true,
            heap: true,
            heap_writes: true,
            view_marks: true,
        }
    }

    /// A translated artifact whose statistics decode, as the emit path hands
    /// one over (task C32), with an empty mnemonic list: no row prints the
    /// classes, and the entry keeps every field a row does state.
    fn translated() -> TranslatedShader {
        TranslatedShader {
            host: shader(),
            position_row: None,
            source: StatsSource::Emit,
            table_reads: vec![(0, 0), (0, 8), (3, 16)],
            stats: Ok(TranslationStats {
                stage: Some("ps"),
                instruction_count: 9,
                unimplemented_op_count: 1,
                zero_stub_reads: 2,
                exp_mrt0_count: 1,
                exp_mrt0_compr: true,
                exp_mrt0_en_mask: 0b1111,
                reads_texture_count: 3,
                reads_interp_count: 1,
                reads_smem_count: 2,
                reads_sgpr_mask: 0b1010,
                ..TranslationStats::default()
            }),
        }
    }

    /// A pixel translation whose zero-stub read is classified, as the emit
    /// path hands one over (task C37): one uncovered user-data dword and two
    /// untracked descriptors.
    fn zero_stub_stats() -> TranslationStats {
        TranslationStats {
            stage: Some("ps"),
            instruction_count: 12,
            zero_stub_reads: 3,
            zero_stub_classes: ZeroStubCounts {
                user_data: 1,
                descriptor: 2,
                ..ZeroStubCounts::default()
            },
            zero_stub_reasons: vec![
                (ZeroStubClass::Descriptor, "untracked", 2),
                (ZeroStubClass::UserData, "uncovered_dword", 1),
            ],
            reads_texture_count: 1,
            ..TranslationStats::default()
        }
    }

    fn zero_stub_shader() -> TranslatedShader {
        TranslatedShader {
            host: shader(),
            position_row: None,
            source: StatsSource::Emit,
            stats: Ok(zero_stub_stats()),
            table_reads: Vec::new(),
        }
    }

    /// The offset of the trailing class section in an encoded record.
    fn class_section_at(bytes: &[u8]) -> usize {
        bytes
            .windows(4)
            .rposition(|window| window == ZERO_STUB_MAGIC.as_slice())
            .expect("the record carries the class section")
    }

    /// Task C37: a zero-stub class and its reasons survive the entry. A warm
    /// pipeline names the site freely, never `zclass=unknown`; the decoded
    /// statistics equal the fresh translation's, not a reduced default.
    #[test]
    fn a_cached_translation_names_every_zero_stub_class_a_fresh_one_does() {
        let fresh = zero_stub_shader();
        let bytes = encode(&Ok(fresh.clone()));
        let decoded = decode(&bytes)
            .expect("the entry decodes")
            .expect("a translation");
        assert_eq!(decoded.stats, fresh.stats, "the statistics come back whole");
        let stats = decoded.stats.as_ref().expect("they decode");
        assert_eq!(
            stats.zero_stub_classes,
            ZeroStubCounts {
                user_data: 1,
                descriptor: 2,
                ..ZeroStubCounts::default()
            }
        );
        assert_eq!(
            stats.zero_stub_reasons,
            [
                (ZeroStubClass::Descriptor, "untracked", 2),
                (ZeroStubClass::UserData, "uncovered_dword", 1),
            ]
        );
        let line = decoded.stage_line();
        assert!(line.contains("zds=2:untracked"), "{line}");
        assert!(line.contains("zud=1:uncovered_dword"), "{line}");
        assert!(!line.contains("zclass=unknown"), "{line}");
        assert_eq!(line, fresh.stage_line(), "the rendered row is identical");
    }

    /// Task C37: an entry written by the previous format (no class section)
    /// still decodes, but states no class: its total is kept and the row says
    /// `zclass=unknown`, never a fabricated or wrong class.
    #[test]
    fn a_version_3_entry_states_no_class_instead_of_guessing_one() {
        let bytes = encode_version_3(&Ok(zero_stub_shader()));
        let decoded = decode(&bytes)
            .expect("a version 3 entry still decodes")
            .expect("a translation");
        let stats = decoded.stats.as_ref().expect("the statistics stay");
        assert_eq!(stats.zero_stub_reads, 3, "the total was recorded");
        assert_eq!(
            stats.zero_stub_classes,
            ZeroStubCounts::default(),
            "no class was recorded, so none is claimed"
        );
        assert!(stats.zero_stub_reasons.is_empty(), "no reason was recorded");
        let line = decoded.stage_line();
        assert!(line.contains("zclass=unknown"), "{line}");
        for tag in ["zud=", "zds=", "ztm=", "zct="] {
            assert!(!line.contains(tag), "a class it did not record: {line}");
        }
    }

    /// Task C37: a damaged or unknown trailing section is refused, so the
    /// entry is translated again rather than mis-read as another class.
    #[test]
    fn a_damaged_class_section_is_refused() {
        let mut bytes = encode(&Ok(zero_stub_shader()));
        let at = class_section_at(&bytes);
        bytes[at] = b'X';
        assert_eq!(decode(&bytes), None, "an unknown section is refused");

        let bytes = encode(&Ok(zero_stub_shader()));
        let at = class_section_at(&bytes);
        assert_eq!(
            decode(&bytes[..at + 4]),
            None,
            "a section without its counts is refused"
        );
    }

    /// Task C37: a reason outside the translator's bounded vocabulary is not
    /// mapped to a different one; the exact class count stays.
    #[test]
    fn an_unrecognised_reason_leaves_the_class_count_exact() {
        let mut bytes = encode(&Ok(zero_stub_shader()));
        let at = class_section_at(&bytes);
        let reason = b"untracked";
        let offset = bytes[at..]
            .windows(reason.len())
            .position(|window| window == reason.as_slice())
            .expect("the reason is stored")
            + at;
        bytes[offset..offset + reason.len()].copy_from_slice(b"mystery__");

        let decoded = decode(&bytes)
            .expect("the entry decodes")
            .expect("a translation");
        let stats = decoded.stats.as_ref().expect("the statistics stay");
        assert_eq!(stats.zero_stub_classes.descriptor, 2, "the count is exact");
        assert_eq!(
            stats.zero_stub_reasons,
            [(ZeroStubClass::UserData, "uncovered_dword", 1)],
            "only the unknown reason is left unstated"
        );
        let line = decoded.stage_line();
        assert!(line.contains("zds=2"), "{line}");
        assert!(!line.contains("mystery"), "never a fabricated reason: {line}");
        assert!(!line.contains("zclass=unknown"), "the class is still named: {line}");
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(translated())
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(translated()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(translated()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(translated())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(translated()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(translated()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<CachedShader, _>("unsupported".to_owned())
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    /// ADR-111: the clip position's provenance travels inside the entry, so a
    /// cache hit publishes exactly the row the translation produced. Without
    /// this the row exists only on a cold cache and a warm boot loses it.
    ///
    /// Task C32: the translation's own statistics travel beside it, with the
    /// seam that produced them, so a warm boot states the same row a cold one
    /// does (clip-space corners included) instead of `unavailable`.
    #[test]
    fn a_cached_translation_keeps_the_clip_position_row_and_the_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [9u8; 32];
        let container = b"a console container with a vertex program".as_slice();
        let row = PositionRow {
            sources: [
                PositionSource::Program,
                PositionSource::Default,
                PositionSource::Default,
                PositionSource::Default,
            ],
            fill_one: 0b1000,
            reads_vertex_id: true,
            reads_stage_in: true,
        };
        let mut host = shader();
        host.stage = HwStage::Vs;
        let shader = TranslatedShader {
            host,
            position_row: Some(row),
            table_reads: Vec::new(),
            source: StatsSource::Emit,
            stats: Ok(TranslationStats {
                stage: Some("vs"),
                instruction_count: 11,
                unimplemented_op_count: 0,
                zero_stub_reads: 0,
                exp_pos0_count: 1,
                exp_pos0_en_mask: 0b0111,
                vertex_id_vgpr: Some(0),
                clip_eval: Some([
                    [-1.0, -1.0, 0.0, 1.0],
                    [3.0, -1.0, 0.0, 1.0],
                    [-1.0, 3.0, 0.0, 1.0],
                ]),
                ..TranslationStats::default()
            }),
        };
        let translate = |_: &[u8]| Ok(shader.clone());
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader.clone()), false)
        );
        let (hit, cached_hit) = cached(&cache, &build, container, translate);
        assert!(cached_hit, "the second is a hit");
        assert_eq!(
            hit,
            Ok(shader.clone()),
            "a cache hit publishes the row and the numbers a miss does"
        );
        assert_eq!(
            hit.unwrap().stage_line(),
            shader.stage_line(),
            "the rendered row is identical"
        );
    }

    /// A translation whose entry cannot be written (the cache folder is
    /// a file now) is handed back as it was made, not made again.
    #[test]
    fn a_translation_is_made_once_when_its_entry_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        std::fs::write(&root, b"not a folder").unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(translated())
        };
        assert_eq!(
            cached(&cache, &[7; 32], b"a container", translate),
            (Ok(translated()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    /// The key's parts: a change to any of them (the translator's sources,
    /// this file's encoding, the loop limit, the host's wave width) makes
    /// another key, so no entry written before it is read.
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = key("0123456789abcdef", b"encoding", 1 << 20, false);
        assert_eq!(k, key("0123456789abcdef", b"encoding", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdee", b"encoding", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding.", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 19, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 20, true));
        assert_eq!(
            *build(),
            key(
                victory_shader::SOURCE_HASH,
                ENCODING,
                victory_shader::emit::loop_limit(),
                host_wave32()
            )
        );
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<CachedShader, String>)")
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(translated()));
        assert_eq!(decode(&bytes), Some(Ok(translated())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }

    /// Task C32: a stage whose words did not decode keeps its named class
    /// across the entry, so a warm cache never turns a refusal into counts.
    #[test]
    fn a_refused_stage_keeps_its_named_class_across_the_entry() {
        let mut shader = translated();
        shader.stats = Err(StatsUnavailable::Undecodable);
        let bytes = encode(&Ok(shader.clone()));
        assert_eq!(decode(&bytes), Some(Ok(shader.clone())));
        assert!(shader.stage_line().contains("unavailable=undecodable"));
    }

    #[test]
    fn translation_build_changes_when_bvh_no_hit_flips() {
        let base = victory_shader::emit::Options::default();
        assert_ne!(
            translation_build(base),
            translation_build(victory_shader::emit::Options {
                bvh_no_hit: true,
                ..base
            })
        );
    }

    /// ADR-025a: no production option set asks for `narrow_waves` without
    /// `host_wave32` (the translator refuses that pair), and the cache key
    /// carries the flag the key's wave-width bit is made from.
    #[test]
    fn runtime_options_pair_narrow_waves_with_host_wave32() {
        let options = runtime_options();
        assert!(
            !options.narrow_waves || options.host_wave32,
            "narrow_waves without host_wave32: {options:?}"
        );
        assert_eq!(options.host_wave32, host_wave32());
    }

    /// Cycle 40: a pre-Cycle-37 entry can never be served.
    ///
    /// Cycle 37 changed what a wave64 compute program emits (32-lane halves
    /// first, `WaveSize(64)` only where a cross-half read needs it). The
    /// emitted DXIL is part of the cached [`TranslatedShader`], so an entry
    /// written before that change would hand the host DXIL the converter no
    /// longer produces. Three independent key parts already prevent it, and
    /// this test pins all three:
    ///
    /// * `victory_shader::SOURCE_HASH` covers every file under
    ///   `crates/victory-shader/src` (including `emit/halves.rs`), so the
    ///   translator identity — and with it the folder [`use_shader_cache`]
    ///   reads — changes when the emitter changes;
    /// * [`ENCODING`] is this file, and
    /// * the host wave width is a key bit.
    ///
    /// No key-version bump is therefore needed for the Cycle 37 lowering; the
    /// `version()` bump (4) belongs to the C37 *payload* shape.
    #[test]
    fn a_pre_cycle_37_entry_cannot_be_served() {
        // The folder is `blake3(key)[..16]`; a different translator identity
        // is a different folder, so an old entry is never even opened.
        let folder = |translator: &str| {
            blake3::Hash::from(key(
                translator,
                ENCODING,
                victory_shader::emit::loop_limit(),
                host_wave32(),
            ))
            .to_hex()
            .to_string()[..16]
                .to_string()
        };
        assert_ne!(
            folder(victory_shader::SOURCE_HASH),
            folder("pre-cycle-37-emitter"),
            "a translator-source change must move the cache folder"
        );
        assert_eq!(
            folder(victory_shader::SOURCE_HASH),
            blake3::Hash::from(*build()).to_hex().to_string()[..16],
            "use_shader_cache reads the folder build() names"
        );
        // The build script hashes every file under the emitter's source tree,
        // so `emit/halves.rs` is part of SOURCE_HASH.
        let build_rs = include_str!("../../victory-shader/build.rs");
        assert!(
            build_rs.contains(r#"sources(&dir.join("src"), &mut files)"#),
            "SOURCE_HASH must walk the translator's sources recursively"
        );
        assert!(
            build_rs.contains(r#"rerun-if-changed=src"#),
            "a source edit must rerun the hash"
        );
        // The payload version is the C37 record shape, not the lowering.
        assert_eq!(
            Translate {
                translate: |_: &[u8]| Err("unused".to_string()),
                ran: AtomicBool::new(false),
                made: Mutex::new(None),
                write_us: AtomicU64::new(0),
            }
            .version(),
            4,
            "payload version 4 is the C37 record; a shape change bumps it"
        );
    }
}
