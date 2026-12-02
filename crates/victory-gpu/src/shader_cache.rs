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
use victory_shader::emit::TranslatedShader;
use victory_shader::{FourCC, HwStage, UsedResource};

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
    //
    // `wave64_two_slot` is the fallback for a wave64 compute program the
    // halves transport refuses: a lane mask read as data inside a per-lane
    // region or a loop whose pass count differs between the console's halves.
    // The translator tries halves first and takes two slots only where halves
    // refuses, so every shader halves already translates is byte-identical.
    victory_shader::emit::Options {
        view_marks: true,
        atomic_locks: atomic_locks(),
        atomic_lock_rounds: atomic_lock_rounds(),
        atomic_umax: atomic_umax(),
        bias_as_gradients: bias_as_gradients(),
        host_wave32: host_wave32(),
        narrow_waves: narrow_waves(),
        bvh_no_hit: bvh_no_hit(),
        wave64_two_slot: true,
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

/// Where a cold translation was made (Cycle 61): on the native ARM64 host over
/// the IPC channel, or in the guest (`offload=host|local` on the
/// `shader translated` line, so a boot log proves which path ran).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Offload {
    /// No translation was made: the entry came from the cache.
    #[default]
    None,
    /// The host made it (`victory_gpu::native_metal::shader_translate`).
    Host,
    /// The guest made it, as before Cycle 61 (no host, or the switch off).
    Local,
}

impl Offload {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Host => "host",
            Self::Local => "local",
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Host => 1,
            Self::Local => 2,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Host,
            2 => Self::Local,
            _ => Self::None,
        }
    }
}

/// Where a translation's wall time went, in microseconds, for the appended
/// `shader translated` fields (Cycle 59). A cache hit records no translation,
/// no write and no offload (`offload=none`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TranslationTimings {
    /// Which side made the translation (`offload=host|local|none`).
    pub(crate) offload: Offload,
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
    let offload = std::sync::atomic::AtomicU8::new(Offload::None.code());
    let translate = |c: &[u8]| {
        let started = Instant::now();
        // Cycle 61: a cold translation is made on the native ARM64 host when
        // the guest is connected to it, and in the guest otherwise. Both sides
        // call `victory_shader::translate::with_used`, so the artifact, the
        // used list and the cache entry are the same bytes either way; only
        // the process that spends the CPU differs.
        let made = match crate::native_metal::shader_translate::translate_standalone(c, options) {
            crate::native_metal::shader_translate::HostTranslation::Done { shader, used } => {
                offload.store(Offload::Host.code(), Ordering::Relaxed);
                Ok((shader, used))
            }
            crate::native_metal::shader_translate::HostTranslation::Refused(reason) => {
                offload.store(Offload::Host.code(), Ordering::Relaxed);
                Err(reason)
            }
            crate::native_metal::shader_translate::HostTranslation::Unavailable(_) => {
                offload.store(Offload::Local.code(), Ordering::Relaxed);
                crate::pipeline::translate_with_used(c, options).map_err(|e| e.to_string())
            }
        };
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
        offload: Offload::from_code(offload.load(Ordering::Relaxed)),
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

/// The entry's encoding is [`victory_shader::record`]'s: the same bytes a
/// native ARM64 host sends back over the IPC channel (`victory_metal::
/// shader_translate`), so a translation made on the host and one made here are
/// one entry, and this file holds no second field list to keep in step.
fn encode(translation: &Result<CachedShader, String>) -> Vec<u8> {
    victory_shader::record::encode(translation.as_ref().map_err(|e| e.as_str()))
}

/// A conversion's made artifact and the used-resource list beside it: the
/// entry stores only the artifact, so the list is not part of the key.
fn encode_made(made: &Made) -> Vec<u8> {
    match made {
        Ok((shader, _)) => victory_shader::record::encode_shader(shader),
        Err(reason) => victory_shader::record::encode_refusal(reason),
    }
}

/// The version 3 record: the same bytes without the zero-stub class section.
/// Test-only, so the decode of an entry written before task C37 is exercised.
#[cfg(test)]
fn encode_version_3(translation: &Result<CachedShader, String>) -> Vec<u8> {
    victory_shader::record::encode_record(translation.as_ref().map_err(|e| e.as_str()), false)
}

fn decode(bytes: &[u8]) -> Option<Result<CachedShader, String>> {
    victory_shader::record::decode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::RootType;
    use victory_shader::emit::{
        HostShader, PositionRow, PositionSource, StaticSampler, StatsSource, StatsUnavailable,
        TranslationStats, UserData, ZeroStubClass, ZeroStubCounts,
    };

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

    /// The marker `victory-shader`'s record encoder writes before the zero-stub
    /// class section (its `record::ZERO_STUB_MAGIC`, private to that crate).
    const ZERO_STUB_MAGIC: &[u8; 4] = b"ZSC1";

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
