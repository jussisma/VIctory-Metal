//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! Grand Theft Auto VI creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex or mesh plus pixel pipelines from streams and
//! compute pipelines get host pipelines; an amplification/object stage is
//! registered when it is part of a `[mesh, object, pixel]` set (ADR-024a),
//! while tessellation/geometry stages and the plain graphics description keep
//! their containers only. The 32-byte packet after the header stays zero:
//! titles only copy it inline, which our null command-list limits keep from
//! running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
#[cfg(windows)]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    #[cfg(victory_dxc_ambient)]
    pub(crate) ambient_resolve: bool,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    #[cfg(windows)]
    full_hash: [u8; 32],
    /// The container's length, as logged once its bytes are gone.
    size: usize,
    /// Released after translation unless an experimental mesh/pixel pair may need it.
    #[cfg(any(windows, test))]
    container: Mutex<Vec<u8>>,
    /// Its full BLAKE3 once the container is on disk instead
    /// (`VICTORY_SPILL_SHADERS`, [`spill`]).
    #[cfg(windows)]
    spilled: OnceLock<[u8; 32]>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// Why [`Shader::translated`] found nothing, once it ran: the lowering's
    /// own bounded reason (`GFX10 code at 0x…: <what> is not supported`).
    ///
    /// Kept so a refused stage names the instruction family it needs instead
    /// of only "it did not translate": with a console container the shutdown
    /// is either a missing module or a lowering refusal, and those are
    /// different tasks.
    #[cfg(windows)]
    translation_error: OnceLock<Option<String>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = {
        let _hash = crate::guest_timing::guard(crate::guest_timing::Bucket::ShaderHash);
        blake3::hash(bytes)
    };
    let mut created = false;
    let shader = {
        let _lock = crate::guest_timing::guard(crate::guest_timing::Bucket::LockWait);
        let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        shaders
            .get_or_insert_with(HashMap::new)
            .entry(*full.as_bytes())
            .or_insert_with(|| {
                created = true;
                Arc::new(Shader::with_hash(stage, bytes, full))
            })
            .clone()
    };
    // Written outside the lock every pipeline creation takes.
    #[cfg(windows)]
    if created {
        let _spill = crate::guest_timing::guard(crate::guest_timing::Bucket::ShaderSpill);
        spill(&shader, full.as_bytes());
    }
    #[cfg(not(windows))]
    let _ = created;
    shader
}

/// Folder for shader containers kept on disk until translated
/// (`VICTORY_SPILL_SHADERS=1`): the title passes tens of thousands of
/// distinct containers and draws with a few hundred, and holding them all
/// was ~700 MB of an 8 GB Mac's memory (#135).
#[cfg(windows)]
static SPILL_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

/// The file a container with BLAKE3 `full` is kept in.
#[cfg(windows)]
fn spill_path(dir: &std::path::Path, full: &[u8; 32]) -> std::path::PathBuf {
    let hex = blake3::Hash::from(*full).to_hex();
    dir.join(&hex[..2]).join(format!("{hex}.bin"))
}

/// Moves `shader`'s container to disk if spilling is on: written under a
/// temporary name and renamed, so a file found there is whole; one already
/// there from an earlier run is kept.
#[cfg(windows)]
fn spill(shader: &Shader, full: &[u8; 32]) {
    if let Some(dir) = SPILL_DIR.get() {
        spill_to(dir, shader, full);
    }
}

/// [`spill`] into `dir`.
#[cfg(windows)]
fn spill_to(dir: &std::path::Path, shader: &Shader, full: &[u8; 32]) {
    let path = spill_path(dir, full);
    let there = std::fs::File::open(&path).is_ok();
    if !there {
        let Some(shard) = path.parent() else { return };
        let mut container = shader.container.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let ok = crate::make_dir(shard).is_ok()
            && std::fs::write(&tmp, &*container).is_ok()
            && std::fs::rename(&tmp, &path).is_ok();
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        *container = Vec::new();
    } else {
        *shader.container.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
    }
    let _ = shader.spilled.set(*full);
}

impl Shader {
    fn new(stage: &'static str, bytes: &[u8]) -> Shader {
        Self::with_hash(stage, bytes, blake3::hash(bytes))
    }

    fn with_hash(stage: &'static str, bytes: &[u8], digest: blake3::Hash) -> Shader {
        Shader {
            stage,
            #[cfg(victory_dxc_ambient)]
            ambient_resolve: stage == "compute" && crate::ambient::resolve_shader(bytes),
            hash: digest.to_hex()[..16].to_owned(),
            #[cfg(windows)]
            full_hash: *digest.as_bytes(),
            size: bytes.len(),
            #[cfg(any(windows, test))]
            container: Mutex::new(bytes.to_vec()),
            #[cfg(windows)]
            spilled: OnceLock::new(),
            #[cfg(windows)]
            translated: OnceLock::new(),
            #[cfg(windows)]
            translation_error: OnceLock::new(),
        }
    }

    #[cfg(all(test, windows))]
    pub(crate) fn for_test(stage: &'static str, translated: Translated) -> Arc<Shader> {
        let shader = Shader::new(stage, b"");
        let _ = shader.translated.set(Some(translated));
        Arc::new(shader)
    }
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// The table entries the code reads at fixed offsets, `(slot, dword)`
    /// (`victory_shader::resource::table_reads`): the native backend binds
    /// these beside the ranges `used` declares (Cycle 60).
    pub(crate) table_reads: Vec<(u8, u32)>,
    /// The clip position's provenance the same lowering produced beside
    /// `host` (ADR-111), `None` for a program that exports none. It is kept
    /// here so registration carries it into the state blob without
    /// translating the container a second time.
    pub(crate) position_row: Option<victory_shader::emit::PositionRow>,
}

/// The translation census (task C32): what each translated stage states about
/// itself, recorded where the artifact is made and read where a pipeline is
/// registered.
///
/// Written by [`crate::shader_cache::host_shader`] (one record per DXIL
/// artifact, never per draw) and read by the pipeline census at registration
/// ([`translation_stats_line`]). Nothing here parses a console payload a
/// second time: the numbers, the seam and the bind metadata are the artifact's
/// own fields.
#[allow(dead_code)] // recorded on the Windows path; read by registration (task C32)
pub(crate) mod census {
    use super::*;

    /// The bind metadata a stage's row states: the `HostShader` fields the root
    /// signature is built from, so "did this stage declare user-data dwords at
    /// all?" is answered from the same artifact as the counts.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct BindFacts {
        /// [`victory_shader::emit::HostShader::user_data_dwords`].
        pub(crate) user_data_dwords: u32,
        /// Root parameter indices the stage reads as CBVs.
        pub(crate) root_cbvs: Vec<u8>,
        /// The same for root SRVs.
        pub(crate) root_srvs: Vec<u8>,
        /// The same for root UAVs.
        pub(crate) root_uavs: Vec<u8>,
        /// Whether the stage reads title memory at computed addresses.
        pub(crate) memory: bool,
        /// Whether it writes there.
        pub(crate) memory_writes: bool,
    }

    /// One stage's translation facts: the numbers the emitter computed, the seam
    /// that produced them, and the bind metadata of the same artifact.
    #[derive(Debug, Clone, PartialEq)]
    pub(crate) struct StageTranslation {
        /// The stage's short tag (`vs`, `ps`, ...), from the artifact.
        pub(crate) stage: &'static str,
        /// Which seam produced [`Self::stats`] (`emit` for a translation).
        pub(crate) source: victory_shader::emit::StatsSource,
        /// The numbers, or the named class that refused them.
        pub(crate) stats:
            Result<victory_shader::emit::TranslationStats, victory_shader::emit::StatsUnavailable>,
        /// The bindings the root signature is built from.
        pub(crate) bind: BindFacts,
    }

    impl StageTranslation {
        /// The facts of a translated stage, read from the artifact itself: no
        /// second parse, no second lowering.
        pub(crate) fn of(shader: &victory_shader::emit::TranslatedShader) -> Self {
            StageTranslation {
                stage: shader.stage_word(),
                source: shader.source,
                stats: shader.stats.clone(),
                bind: BindFacts {
                    user_data_dwords: shader.host.user_data_dwords(),
                    root_cbvs: shader.host.root_cbvs.clone(),
                    root_srvs: shader.host.root_srvs.clone(),
                    root_uavs: shader.host.root_uavs.clone(),
                    memory: shader.host.memory,
                    memory_writes: shader.host.memory_writes,
                },
            }
        }
    }

    /// Most translated stages whose facts are remembered: one per distinct DXIL
    /// artifact, a pipeline's stages included. Past it the oldest is dropped, so the
    /// ledger is bounded and a miss is a missing row, never a wrong one.
    const MAX_REMEMBERED_TRANSLATIONS: usize = 1024;

    /// The remembered [`StageTranslation`]s, by the BLAKE3 of the artifact's DXIL.
    static TRANSLATIONS: Mutex<Vec<([u8; 32], StageTranslation)>> = Mutex::new(Vec::new());

    /// Records a translated stage's facts by its DXIL, replacing an earlier record
    /// of the same artifact.
    ///
    /// Called exactly where a translation is made or read back
    /// ([`crate::shader_cache::host_shader`]): once per artifact, never per draw.
    pub(crate) fn remember_translation(shader: &victory_shader::emit::TranslatedShader) {
        let key = *blake3::hash(&shader.host.dxil).as_bytes();
        let facts = StageTranslation::of(shader);
        let mut known = TRANSLATIONS
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(entry) = known.iter_mut().find(|(known, _)| *known == key) {
            entry.1 = facts;
            return;
        }
        if known.len() == MAX_REMEMBERED_TRANSLATIONS {
            known.remove(0);
        }
        known.push((key, facts));
    }

    /// The facts recorded for the artifact with `dxil`'s bytes, if it is still
    /// remembered.
    pub(crate) fn translation_of(dxil: &[u8]) -> Option<StageTranslation> {
        let key = blake3::hash(dxil);
        TRANSLATIONS
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .iter()
            .find(|(known, _)| *known == *key.as_bytes())
            .map(|(_, facts)| facts.clone())
    }

    /// Byte budget of a pipeline's rendered translation rows: the same 2048 bytes
    /// `native_metal::pso`'s `pipeline_vs_translation_stats` and
    /// `pipeline_ps_translation_stats` members keep (keep the two in step). Whole
    /// rows are kept while they fit; the rest are counted in `omitted=`.
    pub(crate) const MAX_TRANSLATION_STATS_BYTES: usize = 2048;

    /// Most slot indices a row prints per binding list; the rest are counted.
    const MAX_RENDERED_SLOTS: usize = 8;

    /// A binding list as a row prints it: `-` for none, `0,3` for two, and
    /// `0,1,2,3,4,5,6,7+n` when more than [`MAX_RENDERED_SLOTS`] were recorded.
    fn slots(indices: &[u8]) -> String {
        use std::fmt::Write;
        if indices.is_empty() {
            return "-".to_string();
        }
        let mut out = String::new();
        for (n, index) in indices.iter().take(MAX_RENDERED_SLOTS).enumerate() {
            if n > 0 {
                out.push(',');
            }
            let _ = write!(out, "{index}");
        }
        if indices.len() > MAX_RENDERED_SLOTS {
            let _ = write!(out, "+{}", indices.len() - MAX_RENDERED_SLOTS);
        }
        out
    }

    /// One stage's row: the stage and seam, the translation's own numbers
    /// (`stage=vs src=emit inst=...`), the fragment read classes, and the bind
    /// metadata the root signature is built from.
    ///
    /// Bounded (a few hundred bytes), one line, counts and flags only: never a
    /// byte, a path, an asset or a title identifier. A stage whose words did not
    /// decode prints its named class instead of counts.
    pub(crate) fn stage_translation_row(pipeline_id: u64, stage: &StageTranslation) -> String {
        let head = match &stage.stats {
            Ok(stats) => format!(
                "{} mrt0={} mrt0_compr={} mrt0_mask={} tex={} interp={} smem={}",
                stats.stage_line(stage.source),
                stats.exp_mrt0_count,
                u8::from(stats.exp_mrt0_compr),
                stats.exp_mrt0_en_mask,
                stats.reads_texture_count,
                stats.reads_interp_count,
                stats.reads_smem_count,
            ),
            Err(why) => format!(
                "stage={} src={} unavailable={}",
                stage.stage,
                stage.source.name(),
                why.name()
            ),
        };
        format!(
            "pipeline={pipeline_id} {head} user_data_dwords={} root_cbvs={} root_srvs={} \
             root_uavs={} memory={} memory_writes={}",
            stage.bind.user_data_dwords,
            slots(&stage.bind.root_cbvs),
            slots(&stage.bind.root_srvs),
            slots(&stage.bind.root_uavs),
            u8::from(stage.bind.memory),
            u8::from(stage.bind.memory_writes),
        )
    }

    /// The longest omission suffix: ` omitted=` and twenty digits.
    const MAX_OMITTED: usize = 29;

    /// A pipeline's rows under `budget`: whole rows while they fit, the rest
    /// counted in `omitted=`.
    ///
    /// The omission suffix is reserved from the budget while rows are kept, so
    /// the rendered line is never longer than `budget`. A budget too small for
    /// even the suffix truncates the retained rows to make room for it: the
    /// omission is always stated.
    pub(crate) fn render_translation_stats(
        pipeline_id: u64,
        stages: &[StageTranslation],
        budget: usize,
    ) -> String {
        let mut out = String::new();
        let mut omitted = 0u64;
        for stage in stages {
            let row = stage_translation_row(pipeline_id, stage);
            let needed = row.len() + usize::from(!out.is_empty());
            if out.len() + needed + MAX_OMITTED > budget {
                omitted += 1;
                continue;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&row);
        }
        if omitted > 0 {
            use std::fmt::Write;
            let mut suffix = String::new();
            let _ = write!(suffix, " omitted={omitted}");
            if out.len() + suffix.len() > budget {
                out.truncate(budget.saturating_sub(suffix.len()));
            }
            out.push_str(&suffix);
        }
        out
    }

    /// One registered pipeline's vertex and pixel rows, from the artifacts' own
    /// DXIL: `None` when no stage's translation is remembered (nothing to state,
    /// rather than a row invented from a payload).
    ///
    /// `dxils` are the stage programs' DXIL bytes in registration order; each is
    /// looked up in the ledger [`remember_translation`] fills. The result is one
    /// bounded line under [`MAX_TRANSLATION_STATS_BYTES`].
    pub(crate) fn translation_stats_line(pipeline_id: u64, dxils: &[&[u8]]) -> Option<String> {
        let stages: Vec<StageTranslation> = dxils
            .iter()
            .filter_map(|dxil| translation_of(dxil))
            .collect();
        (!stages.is_empty())
            .then(|| render_translation_stats(pipeline_id, &stages, MAX_TRANSLATION_STATS_BYTES))
    }
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use (or taken from the cache); a
    /// shader that does not translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let (started, cpu) = (std::time::Instant::now(), thread_cpu());
                let (done, probe, cost) = {
                    let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
                    let spill = std::time::Instant::now();
                    if container.is_empty()
                        && let (Some(full), Some(dir)) = (self.spilled.get(), SPILL_DIR.get())
                    {
                        *container = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
                    }
                    let spill_ms = spill.elapsed().as_millis() as u64;
                    let (done, probe, mut cost) = translate(&container);
                    cost.spill_ms = spill_ms;
                    // After the translation, not before: if it panics, the
                    // bytes are still there for the next try.
                    let keep = link_mesh_outputs() && done.as_ref().is_ok_and(|t| {
                        self.stage == "pixel"
                            || (self.stage == "mesh"
                                && host::mesh_output_bytes(&t.host.dxil).is_some_and(|bytes| {
                                    bytes > victory_shader::emit::METAL_MESH_OUTPUT_BYTES
                                }))
                    });
                    if !keep {
                        *container = Vec::new();
                    }
                    (done, probe, cost)
                };
                let ms = started.elapsed().as_millis() as u64;
                let (user_ms, kernel_ms) = thread_cpu_since(cpu);
                match &done {
                    Ok(t) => {
                        // Cycle 59: the four appended fields price what one
                        // cold translation does besides the emitter, so a boot
                        // can say whether the 0.7-3.4 s walls are the
                        // translation, the spill read, the cache write or the
                        // second container parse this cycle removed.
                        tracing::info!(
                            stage = self.stage,
                            hash = %self.hash,
                            user_data = t.host.user_data.len(),
                            samplers = t.host.samplers.len(),
                            cached = probe.is_hit(),
                            cache_probe = probe.name(),
                            offload = cost.offload.name(),
                            ms,
                            user_ms,
                            kernel_ms,
                            spill_ms = cost.spill_ms,
                            translate_ms = cost.translate_ms,
                            cache_write_ms = cost.cache_write_ms,
                            resources_ms = cost.resources_ms,
                            "shader translated"
                        );
                        // D3DMetal makes such a pipeline and marks it a no-op:
                        // its draws are dropped without an error (#132).
                        use victory_shader::emit::{METAL_MESH_OUTPUT_BYTES, mesh_outputs};
                        if let Some(o) = mesh_outputs(&t.host.dxil)
                            .filter(|o| o.bytes() > METAL_MESH_OUTPUT_BYTES)
                            .filter(|_| crate::shader_cache::under_wine())
                        {
                            tracing::warn!(
                                hash = %self.hash,
                                bytes = o.bytes(),
                                limit = METAL_MESH_OUTPUT_BYTES,
                                vertices = o.vertices,
                                primitives = o.primitives,
                                vertex_components = o.vertex_components,
                                primitive_components = o.primitive_components,
                                "mesh shader outputs exceed Metal's limit; its draws are likely dropped"
                            );
                        }
                    }
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        cached = probe.is_hit(),
                        cache_probe = probe.name(),
                        offload = cost.offload.name(),
                        ms,
                        user_ms,
                        kernel_ms,
                        spill_ms = cost.spill_ms,
                        translate_ms = cost.translate_ms,
                        cache_write_ms = cost.cache_write_ms,
                        resources_ms = cost.resources_ms,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                // Recorded before the option is handed out: a stage the
                // registration refused states this reason beside its refusal
                // ([`Shader::translation_error`]).
                let _ = self
                    .translation_error
                    .set(done.as_ref().err().cloned());
                done.ok()
            })
            .as_ref()
    }

    /// The lowering's own reason [`Shader::translated`] returned nothing, once
    /// it has run: `GFX10 code at 0x…: <what> is not supported`, the console
    /// module's own named refusal. `None` before a translation was attempted,
    /// and for a stage that translated.
    pub(crate) fn translation_error(&self) -> Option<&str> {
        self.translation_error.get().and_then(|e| e.as_deref())
    }
}

/// This thread's processor time so far, user and kernel, in 100 ns units.
#[cfg(windows)]
fn thread_cpu() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut t = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let [created, exited, kernel, user] = &mut t;
    // SAFETY: four times of our own thread into our own variables.
    unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
    let v = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    (v(user), v(kernel))
}

/// This thread's processor time since `then` ([`thread_cpu`]): user and
/// kernel milliseconds. Against the wall time, it tells work from waiting
/// (for a processor, a lock, the disk).
#[cfg(windows)]
fn thread_cpu_since(then: (u64, u64)) -> (u64, u64) {
    let now = thread_cpu();
    ((now.0 - then.0) / 10_000, (now.1 - then.1) / 10_000)
}

/// Whether a container's program activates screen-probe rays, which do not run
/// when `bvh_no_hit` is active (Belobug `6986a571`).
fn idle_without_rays(container: &[u8], bvh_no_hit: bool) -> bool {
    const NAME: &[u8] = b"CS_ScreenProbes_ActivateRays";
    bvh_no_hit && container.windows(NAME.len()).any(|w| w == NAME)
}

/// Where a translation's wall time went, in milliseconds: the fields
/// appended to the `shader translated` line (Cycle 59). `spill_ms` is
/// measured by the caller, which owns the container.
#[cfg(windows)]
#[derive(Clone, Copy, Default)]
struct TranslationCost {
    spill_ms: u64,
    translate_ms: u64,
    cache_write_ms: u64,
    resources_ms: u64,
    /// Which process made the translation (Cycle 61): `host` or `local`.
    offload: crate::shader_cache::Offload,
}

/// The translation, and whether it came from the cache.
#[cfg(windows)]
fn translate(
    container: &[u8],
) -> (Result<Translated, String>, crate::shader_cache::CacheProbe, TranslationCost) {
    let _translate = crate::guest_timing::guard(crate::guest_timing::Bucket::Translate);
    if idle_without_rays(container, crate::shader_cache::bvh_no_hit()) {
        return (
            Err("screen-probe ray activation skipped without rays (VICTORY_BVH_NO_HIT=1)".to_owned()),
            crate::shader_cache::CacheProbe::Disabled,
            TranslationCost::default(),
        );
    }
    // One parse: the translation returns the program's used resources beside
    // the artifact (Cycle 59), so nothing here parses the container again.
    let (made, probe, timings) = crate::shader_cache::host_shader_with_used(container);
    let resources = std::time::Instant::now();
    let done = made.map(|(shader, used)| with_resources(shader, used));
    let cost = TranslationCost {
        translate_ms: timings.translate_us / 1_000,
        cache_write_ms: timings.cache_write_us / 1_000,
        resources_ms: resources.elapsed().as_millis() as u64,
        spill_ms: 0,
        offload: timings.offload,
    };
    (done, probe, cost)
}

/// One translation and the console resources its program declares, from one
/// parse of `container` and one decode of its program.
///
/// The stages are [`victory_shader::translate::with_used`]'s: the native ARM64
/// host makes a translation with the same function
/// (`victory_metal::shader_translate`), so a translation offloaded to the host
/// and one made here are one implementation and one set of bytes. The
/// one-parse/one-decode guard lives beside it
/// (`one_parse_and_one_decode_carry_the_used_resources`). Not Windows-only, so
/// its tests run here.
#[cfg(any(windows, test))]
pub(crate) fn translate_with_used(
    container: &[u8],
    options: victory_shader::emit::Options,
) -> Result<
    (victory_shader::emit::TranslatedShader, Vec<victory_shader::UsedResource>),
    victory_shader::ShaderError,
> {
    victory_shader::translate::with_used(container, options)
}

/// Container parses and program decodes since the start of the process, for
/// the cold-path test: a translation must do one of each.
#[cfg(test)]
pub(crate) fn translation_parses() -> (u64, u64) {
    victory_shader::translate::counts()
}

/// The table entries a translated stage reads, `(slot, dword)`: the ranges
/// the console's metadata declares and every entry the code itself loads at a
/// fixed offset, sorted and without repeats (Cycle 60). The metadata alone
/// missed a second descriptor the code loads 32 bytes into a table it lists
/// once, so that entry was never bound.
#[cfg(any(windows, test))]
pub(crate) fn table_fields(used: &[victory_shader::UsedResource], reads: &[(u8, u32)]) -> Vec<(u8, u32)> {
    let mut tables: Vec<(u8, u32)> = used
        .iter()
        .filter(|resource| resource.root == victory_shader::RootType::Table)
        .map(|resource| (resource.slot, resource.table_offset_dwords))
        .chain(reads.iter().copied())
        .collect();
    tables.sort_unstable();
    tables.dedup();
    tables
}

/// [`table_fields`] of a translated stage.
#[cfg(windows)]
fn stage_tables(translated: &Translated) -> Vec<(u8, u32)> {
    table_fields(&translated.used, &translated.table_reads)
}

#[cfg(test)]
mod table_field_tests {
    use super::table_fields;
    use victory_shader::native::{ResourceType, RootType, UsedResource};

    /// Cycle 60: the metadata lists the table once (`8:0:Table:0`); the code
    /// also reads the entry 32 bytes in. Both are fields, so the native
    /// producer requests descriptor index 1 (`dword 8 * 4 / 32`) beside the
    /// first run instead of leaving it unbound.
    #[test]
    fn a_table_entry_the_code_reads_past_the_metadata_is_a_field() {
        let used = [UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 12,
            dwords: 4,
            user_data: 8,
            slot: 0,
        }];
        assert_eq!(table_fields(&used, &[]), [(0, 0)], "the metadata alone");
        let fields = table_fields(&used, &[(0, 0), (0, 8)]);
        assert_eq!(fields, [(0, 0), (0, 8)], "both entries, without repeats");
        let indices: Vec<u32> = fields.iter().map(|&(_, dword)| dword * 4 / 32).collect();
        assert_eq!(indices, [0, 1], "distinct descriptor indices");
        // A root view or constants block is no table field.
        let view = UsedResource {
            root: RootType::Descriptor,
            ..used[0]
        };
        assert_eq!(table_fields(&[view], &[(2, 4)]), [(2, 4)]);
    }
}

/// The translated stage beside the used resources the same parse declared.
#[cfg(windows)]
fn with_resources(
    translated: victory_shader::emit::TranslatedShader,
    used: Vec<victory_shader::UsedResource>,
) -> Translated {
    // The statistics and the bind metadata were recorded beside the artifact by
    // `shader_cache::host_shader`, keyed by this DXIL (task C32); nothing here
    // re-parses the console payload for them.
    Translated {
        host: translated.host,
        used,
        table_reads: translated.table_reads,
        position_row: translated.position_row,
    }
}

#[cfg(windows)]
fn link_mesh_outputs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On by default under Wine (D3DMetal): an over-limit mesh pipeline there
    // is made, draws nothing and its submission never completes (#172).
    *ON.get_or_init(|| match std::env::var_os("VICTORY_LINK_MESH_OUTPUTS") {
        Some(v) => crate::switch::value_is_on(Some(&v)),
        None => crate::shader_cache::under_wine(),
    })
}

/// Whether a compute PSO whose lowering refused may bind the host's no-op
/// placeholder instead of refusing `SetPipelineState`.
///
/// On by default: the world's compute programs are wave64 shapes the 32-lane
/// host cannot express exactly, and a titled bind that never fails is more
/// survivable than a dropped dispatch. `VICTORY_COMPUTE_PLACEHOLDER=0` restores
/// the named refusal for an A/B boot. The placeholder is counted separately and
/// its dispatches never run, so neither setting can claim the title's work ran.
#[cfg(windows)]
fn compute_placeholder_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_COMPUTE_PLACEHOLDER") {
        Some(v) => crate::switch::value_is_on(Some(&v)),
        None => true,
    })
}

/// Turns an eligible compute refusal into the host's no-op placeholder.
///
/// `counted` says the pipeline-attempt census already recorded `refusal` (the
/// registrant did); when it has not, this records it before the placeholder
/// replaces the state, so the refusal is still counted exactly once. Returns
/// `None` when the refusal is not eligible or the placeholder itself cannot be
/// registered, leaving the caller's named refusal intact.
#[cfg(windows)]
fn placeholder_for_compute(
    registration: &mut Registration,
    kind: crate::native_metal::pso::AttemptKind,
    class: crate::native_metal::pso::RefusalClass,
    refusal: Refusal,
    counted: bool,
) -> Option<NativePipeline> {
    if !compute_placeholder_enabled()
        || !crate::native_metal::pso::placeholder_covers(kind, class)
    {
        return None;
    }
    let id = crate::native_metal::pso::placeholder_compute_pipeline().ok()?;
    if !counted {
        crate::native_metal::pso::note_refused(kind, class, refusal.reason());
    }
    crate::native_metal::pso::note_stage_placeholder();
    crate::native_metal::telemetry::note_registration_failure();
    tracing::warn!(
        error = refusal.reason(),
        placeholder = id,
        "compute PSO replaced with the counted no-op placeholder"
    );
    let pipeline = NativePipeline {
        id,
        user_data: Arc::from(Vec::new()),
        placeholder: true,
    };
    registration.placeholder(pipeline.clone(), refusal);
    Some(pipeline)
}

/// Whether a mesh pipeline whose outputs are still over Metal's 32 KiB after
/// linking is refused rather than made. On by default under Wine: on
/// D3DMetal (3.0 and 4.0 beta 3) such a pipeline hangs the queue for good,
/// and the title's watchdog then ends the run (#172). Its draws are
/// dropped instead. `VICTORY_MESH_OVER_LIMIT=1` makes it anyway.
#[cfg(windows)]
pub(crate) fn refuse_over_limit_mesh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_MESH_OVER_LIMIT") {
        Some(v) => !crate::switch::value_is_on(Some(&v)),
        None => crate::shader_cache::under_wine(),
    })
}

#[cfg(windows)]
struct LinkedPair {
    mesh: Arc<Shader>,
    pixel: Option<Arc<Shader>>,
}

#[cfg(windows)]
type LinkedKey = ([u8; 32], Option<[u8; 32]>);

#[cfg(windows)]
impl Shader {
    fn with_translation(&self, translated: Translated) -> Arc<Shader> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        Arc::new(Shader {
            stage: self.stage,
            #[cfg(victory_dxc_ambient)]
            ambient_resolve: self.ambient_resolve,
            hash: self.hash.clone(),
            full_hash: self.full_hash,
            size: self.size,
            container: Mutex::new(Vec::new()),
            spilled: OnceLock::new(),
            translated: cell,
            translation_error: OnceLock::new(),
        })
    }
}

/// Re-translates a mesh shader together with its paired pixel shader (if any)
/// so arbitrary mesh outputs unread by the pixel shader are pruned under
/// Metal's 32 KiB mesh output limit (`victory_shader::emit::METAL_MESH_OUTPUT_BYTES`).
#[cfg(windows)]
pub(crate) fn translate_linked(
    ms: &Shader,
    ps: Option<&Shader>,
) -> Option<(Arc<Shader>, Option<Arc<Shader>>)> {
    static LINKED: Mutex<Option<HashMap<LinkedKey, Option<LinkedPair>>>> = Mutex::new(None);
    let key = (ms.full_hash, ps.map(|p| p.full_hash));
    if let Some(hit) = LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return hit
            .as_ref()
            .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    }
    let mesh_bytes = ms
        .container
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let pixel_bytes = ps.map(|p| {
        p.container
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    });
    let options = crate::shader_cache::runtime_options();
    // Cycle 61: the pair is re-lowered on the native ARM64 host when the guest
    // is connected to it (the same `victory_shader::emit::translate_linked`,
    // reached over the IPC channel). `Ok(None)` is "no host translated it":
    // the guest does, exactly as before.
    let linked: Result<
        (
            victory_shader::emit::HostShader,
            Option<victory_shader::emit::HostShader>,
        ),
        String,
    > = match crate::native_metal::shader_translate::translate_linked(
        &mesh_bytes,
        pixel_bytes.as_deref(),
        options,
    ) {
        Ok(Some(pair)) => Ok(pair),
        Ok(None) => victory_shader::emit::translate_linked(
            &mesh_bytes,
            pixel_bytes.as_deref(),
            options,
        )
        .map_err(|error| error.to_string()),
        Err(reason) => Err(reason),
    };
    let result = match linked {
        Ok((ms_host, ps_host)) => {
            let ms_bytes = victory_shader::emit::mesh_outputs(&ms_host.dxil).map(|o| o.bytes());
            let ms_used = ms.translated()?.used.clone();
            let mesh = ms.with_translation(Translated {
                host: ms_host,
                used: ms_used,
                // The pruned re-lowering reads a subset of what the program
                // did: the first translation's entries cover it.
                table_reads: ms.translated()?.table_reads.clone(),
                // A linked pair is re-lowered with pruned outputs, so it has
                // no row of its own; a mesh program exports no clip position.
                position_row: None,
            });
            let pixel = match (ps, ps_host) {
                (Some(p), Some(host)) => Some(p.with_translation(Translated {
                    host,
                    used: p.translated()?.used.clone(),
                    table_reads: p.translated()?.table_reads.clone(),
                    position_row: None,
                })),
                _ => None,
            };
            tracing::info!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                bytes = ms_bytes,
                "mesh and pixel linked under 32 KiB output budget"
            );
            Some(LinkedPair { mesh, pixel })
        }
        Err(e) => {
            tracing::warn!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                error = %e,
                "linked mesh/pixel translation failed; using standalone translation"
            );
            None
        }
    };
    let out = result
        .as_ref()
        .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, result);
    out
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// The native host pipeline this PSO registered, or the explicit refusal,
    /// set by background registration or first bind. Creation always hands
    /// out a non-null object, and a refusal is this state, never a null
    /// object or a host id that was not registered.
    native: Arc<std::sync::Mutex<Registration>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.size, hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if it is skipped, one of its
/// shaders does not translate, the host refuses it, or it is still being made
/// (its first use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The stages `this` would register with the native host, with DXIL the
/// converter can actually use.
///
/// Only the stages the native pipeline registration understands are listed
/// (vertex, pixel, mesh, object/amplification, compute); a title pipeline
/// carrying hull, domain or geometry stages is a graphics PSO the host cannot
/// register, which the caller refuses explicitly rather than silently dropping
/// a stage. The amplification/object stage keeps its description position, so
/// `[mesh, amplification, pixel]` reaches the registration order check instead
/// of being reordered.
///
/// Each returned [`crate::native_metal::pso::StageProgram`] carries a complete
/// `DXBC` container: the raw console container when it already holds a real
/// DXIL module, otherwise the container `Shader::translated` emitted. An Xbox
/// container's `DXIL` part is a 4-byte placeholder beside the console ISA
/// chunk, so uploading the raw bytes would make the converter child die with
/// SIGSEGV (Cycle 13, Boot #20). A stage with neither a real raw module nor a
/// translation is a named refusal.
///
/// A `[mesh, pixel]` pair whose standalone mesh translation is over Metal's
/// 32 KiB output budget is re-translated together so the outputs the pixel
/// shader never reads are pruned; both linked translations are then used. A
/// linked refusal falls back to the standalone translations (the link helper
/// logs it once and remembers the refusal).
#[cfg(windows)]
fn native_stages(
    source_shaders: &[Arc<Shader>],
) -> Result<
    (
        Vec<crate::native_metal::pso::StageProgram>,
        Vec<Option<Arc<Shader>>>,
    ),
    crate::native_metal::pso::PipelineError,
> {
    use crate::native_metal::pso::{self, PipelineStage};
    let shaders: Vec<&Arc<Shader>> = source_shaders
        .iter()
        .filter(|shader| PipelineStage::from_name(shader.stage).is_some())
        .collect();

    // Over-limit mesh: re-translate the pair before any stage is selected, so
    // both programs come from the linked translation.
    let mut linked: [Option<Arc<Shader>>; 2] = [None, None];
    if let Some(mesh) = shaders.iter().copied().find(|shader| shader.stage == "mesh") {
        let raw = container_of(mesh);
        // The containers are only kept for linking when `link_mesh_outputs`
        // is on (see `Shader::translated`), so linking is gated on the same
        // switch; otherwise the standalone translation is the only one left.
        if !pso::carries_real_dxil(&raw)
            && link_mesh_outputs()
            && let Some(standalone) = mesh.translated().map(|t| t.host.dxil.as_slice())
            && let Some(pixel) = shaders.iter().copied().find(|shader| shader.stage == "pixel")
            && pso::linked_mesh_pair_needed(true, standalone)
            && let Some((linked_mesh, linked_pixel)) = translate_linked(mesh, Some(pixel))
        {
            linked[0] = Some(linked_mesh);
            linked[1] = linked_pixel;
        }
    }

    let mut programs = Vec::with_capacity(shaders.len());
    let mut translations = Vec::with_capacity(shaders.len());
    for shader in shaders {
        // The list was filtered by the same names; a stage that no longer
        // maps is skipped rather than panicking inside title code.
        let Some(stage) = PipelineStage::from_name(shader.stage) else {
            continue;
        };
        let raw = container_of(shader);
        // A stage whose raw container already carries a real module is passed
        // through; translating it anyway would only change bytes the Win64
        // reference path expects to stay identical. The exception is the
        // console driver-library helper class (`xbox.*` in the raw DXIL): the
        // AIR link cannot resolve those symbols, so the emitter's translation
        // of the same container is the only form that can convert. When that
        // translation is unavailable the selection keeps the raw module and the
        // converter's own named refusal.
        let helper_class = victory_shader::xbox_helpers::needs_console_isa(&raw);
        let translated = if pso::carries_real_dxil(&raw) && !helper_class {
            None
        } else {
            let linked = match shader.stage {
                "mesh" => linked[0].as_ref(),
                "pixel" => linked[1].as_ref(),
                _ => None,
            };
            Some(linked.unwrap_or(shader))
        };
        let lowered = translated.and_then(|shader| shader.translated());
        let dxil = lowered.map(|t| t.host.dxil.as_slice());
        let program = match pso::select_stage_program_with_translated(
            stage,
            &raw,
            lowered.map(|t| &t.host),
        ) {
            Ok(program) => program,
            // A console container carries no real DXIL module (its bitcode is a
            // stub) and the local lowering of it refused: the selection's
            // refusal alone names only the absent module, which hides the
            // instruction family the console program actually needs. State the
            // lowering's own bounded reason beside it. The class, the stage and
            // the selection's word are unchanged, so a census that counts
            // `compute/translation` keeps counting it the same way.
            Err(pso::PipelineError::Translation(why)) if dxil.is_none() => {
                let lowered_refusal = translated.and_then(|shader| shader.translation_error());
                return Err(pso::PipelineError::Translation(match lowered_refusal {
                    Some(reason) => format!("{why}; the console lowering refused: {reason}"),
                    None => why,
                }));
            }
            Err(error) => return Err(error),
        };
        programs.push(program);
        translations.push(translated.cloned());
    }
    Ok((programs, translations))
}

/// The container of `shader`: its bytes in memory, or the copy kept on disk
/// (`VICTORY_SPILL_SHADERS`) once the in-memory bytes were released.
#[cfg(windows)]
fn container_of(shader: &Shader) -> Vec<u8> {
    let _read = crate::guest_timing::guard(crate::guest_timing::Bucket::ContainerRead);
    let mut bytes = shader.container.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if bytes.is_empty()
        && let (Some(full), Some(dir)) = (shader.spilled.get(), SPILL_DIR.get())
    {
        bytes = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
    }
    bytes
}

/// Registration and the user-data layout of the exact translations it used.
#[derive(Clone)]
pub(crate) struct NativePipeline {
    pub id: u64,
    pub user_data: Arc<[crate::native_metal::producer::StageUserData]>,
    /// The host id is the pre-registered no-op compute placeholder, not this
    /// title PSO's program. `set_native_pipeline` binds it as a placeholder and
    /// every dispatch to it is a counted no-op; no work is claimed.
    pub placeholder: bool,
}

/// Why a title PSO has no native host pipeline: the bounded reason, the stable
/// refusal class and the attempt family it was counted under.
///
/// The refusal is kept, not retried: registering the same content again reaches
/// the same host answer, and the pipeline-attempt census counts a refusal once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    reason: String,
    class: crate::native_metal::pso::RefusalClass,
    kind: crate::native_metal::pso::AttemptKind,
}

impl Refusal {
    pub(crate) fn new(
        kind: crate::native_metal::pso::AttemptKind,
        class: crate::native_metal::pso::RefusalClass,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            reason: reason.into(),
            class,
            kind,
        }
    }

    pub(crate) fn reason(&self) -> &str {
        &self.reason
    }

    pub(crate) fn class(&self) -> crate::native_metal::pso::RefusalClass {
        self.class
    }

    pub(crate) fn kind(&self) -> crate::native_metal::pso::AttemptKind {
        self.kind
    }
}

/// A title PSO's native-registration state.
///
/// A refused PSO is still a valid, non-null COM object (creation never waits
/// on registration); this state is what later binds and commands consult. It
/// never names a host pipeline id that was not registered.
#[derive(Clone, Default)]
pub(crate) enum Registration {
    /// The host was not asked for this PSO yet.
    #[default]
    Unasked,
    /// The host registered it under `NativePipeline::id`.
    Ready(NativePipeline),
    /// The host registered the no-op placeholder for a compute PSO whose own
    /// program the lowering refused. The refusal is kept (it is why this state
    /// exists and is already counted), and the pipeline's dispatches are
    /// counted no-ops.
    Placeholder {
        pipeline: NativePipeline,
        refusal: Refusal,
    },
    /// The host refused it; every later bind names this refusal instead of
    /// registering again.
    Refused(Refusal),
    /// Cycle 79: a graphics first bind prepared it and its host round trip is
    /// running on an async-bind worker. `pipeline.id` is the pending token the
    /// lists record; the submission resolves it to the host id before encode.
    #[cfg(any(windows, test))]
    Pending {
        pipeline: NativePipeline,
        pending: Arc<crate::native_metal::async_bind::PendingBind>,
    },
}

impl Registration {
    /// The registered host pipeline, if any.
    pub(crate) fn ready(&self) -> Option<&NativePipeline> {
        match self {
            Self::Ready(pipeline) => Some(pipeline),
            Self::Placeholder { pipeline, .. } => Some(pipeline),
            Self::Unasked | Self::Refused(_) => None,
            #[cfg(any(windows, test))]
            Self::Pending { .. } => None,
        }
    }

    /// The refusal, if this PSO has one. A placeholder keeps the refusal that
    /// caused it, even though the bind itself succeeded.
    pub(crate) fn refusal(&self) -> Option<&Refusal> {
        match self {
            Self::Refused(refusal) => Some(refusal),
            Self::Placeholder { refusal, .. } => Some(refusal),
            Self::Unasked | Self::Ready(_) => None,
            #[cfg(any(windows, test))]
            Self::Pending { .. } => None,
        }
    }

    /// Whether the host refused this PSO.
    pub(crate) fn is_refused(&self) -> bool {
        matches!(self, Self::Refused(_))
    }

    /// Stores the placeholder registration. The refusal was already counted by
    /// the registrant, so this adds no second census entry.
    pub(crate) fn placeholder(&mut self, pipeline: NativePipeline, refusal: Refusal) {
        if matches!(self, Self::Unasked) {
            *self = Self::Placeholder { pipeline, refusal };
        }
    }

    /// Stores `refusal` and counts it in the pipeline-attempt census exactly
    /// once. A state that already registered or refused is left unchanged, so
    /// a repeated bind neither refuses again nor undoes a registration.
    pub(crate) fn refuse(&mut self, refusal: Refusal) {
        if matches!(self, Self::Unasked) {
            crate::native_metal::pso::note_refused(
                refusal.kind(),
                refusal.class(),
                refusal.reason(),
            );
            *self = Self::Refused(refusal);
        }
    }

    /// Stores `refusal` without counting it: the registrant
    /// ([`crate::native_metal::pso::register`]) already recorded this attempt
    /// and its class, so counting here would double the census.
    pub(crate) fn refuse_counted(&mut self, refusal: Refusal) {
        if matches!(self, Self::Unasked) {
            *self = Self::Refused(refusal);
        }
    }

    /// Stores the host pipeline once it is registered. A PSO that already
    /// refused never becomes ready.
    pub(crate) fn register(&mut self, pipeline: NativePipeline) {
        if matches!(self, Self::Unasked) {
            *self = Self::Ready(pipeline);
        }
    }
}

/// Every stage name `this` carries, including the ones the native path cannot
/// register.
#[cfg(windows)]
pub(crate) fn stage_names(this: This) -> Vec<&'static str> {
    if this.is_null() {
        return Vec::new();
    }
    pipeline(this).shaders.iter().map(|shader| shader.stage).collect()
}

/// The native host pipeline id of `this`, joining or starting registration.
///
/// The registration is done once per title pipeline and its result is kept on
/// the pipeline: a success is the id every `SetComputePipeline`/`Dispatch`
/// names, and a failure is the explicit [`Refusal`] the list refuses the bind
/// with. A refused PSO stays a valid, non-null COM object; nothing about it is
/// retried, and no command ever names a host id that was not registered.
/// Translation goes through the persistent IRConverter pool
/// ([`crate::native_metal::pso`]), so a repeated creation of the same shader is
/// served by a warm worker or the disk cache instead of a new Rosetta process.
/// The MSL `shader_cache` path is untouched: it keeps serving the draw path it
/// always served, and is never a native pipeline registration.
#[cfg(windows)]
pub(crate) fn native_pipeline(this: This) -> Result<NativePipeline, Refusal> {
    if this.is_null() {
        return Err(Refusal::new(
            crate::native_metal::pso::AttemptKind::Graphics,
            crate::native_metal::pso::RefusalClass::UnsupportedStage,
            "no pipeline to register",
        ));
    }
    let p = pipeline(this);
    // Cycle 48: was the registration still unclaimed when this bind arrived?
    // "Owned" means the bind path does the whole host round trip itself;
    // otherwise a prewarm worker was already inside it and the bind waits.
    let mut owned = false;
    if let Ok(registration) = p.native.try_lock() {
        match &*registration {
            Registration::Ready(known) => return Ok(known.clone()),
            Registration::Placeholder { pipeline, .. } => return Ok(pipeline.clone()),
            Registration::Refused(refusal) => return Err(refusal.clone()),
            Registration::Pending { pipeline, .. } => return Ok(pipeline.clone()),
            Registration::Unasked => owned = true,
        }
    }
    if async_bind_enabled() && async_family(&p.shaders) {
        return bind_async(&p.native, &p.host, &p.shaders);
    }

    let _bind = crate::guest_timing::guard(crate::guest_timing::Bucket::BindRegister);
    let _priority = FirstBind::enter(&ACTIVE_FIRST_BINDS);
    #[cfg(feature = "diagnostics")]
    let start = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    bind_stage::reset();
    #[cfg(feature = "diagnostics")]
    let (slot_before_us, ipc_before_us) = crate::native_metal::client::pipeline_timing();
    let result = register_native(&p.native, &p.host, &p.shaders);
    #[cfg(feature = "diagnostics")]
    {
        let (slot_after_us, ipc_after_us) = crate::native_metal::client::pipeline_timing();
        let elapsed = start.elapsed();
        if owned {
            crate::prewarm::note_lazy_owned(elapsed);
        } else {
            crate::prewarm::note_lazy_waited();
        }
        note_first_bind(
            elapsed,
            slot_after_us.saturating_sub(slot_before_us),
            ipc_after_us.saturating_sub(ipc_before_us),
            result.is_ok(),
            owned,
        );
    }
    result
}

/// Whether graphics first binds register beside the render thread (Cycle 79).
///
/// On by default; `VICTORY_METAL_ASYNC_BIND=0` restores the synchronous bind
/// for a matched comparison.
#[cfg(windows)]
fn async_bind_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_METAL_ASYNC_BIND")
            .map(|value| value.trim() != "0")
            .unwrap_or(true)
    })
}

/// A vertex/pixel or mesh/amplification/pixel PSO: the families whose bind
/// may be asynchronous, because the guest names their host id only in
/// pipeline selections the submission resolves. Compute keeps the synchronous
/// path (its bind reads the threadgroup by host id, and it has the
/// placeholder).
#[cfg(any(windows, test))]
fn async_family(shaders: &[Arc<Shader>]) -> bool {
    !shaders.is_empty()
        && shaders
            .iter()
            .all(|shader| matches!(shader.stage, "vertex" | "pixel" | "mesh" | "amplification"))
}

/// A graphics first bind with nothing registered yet (Cycle 79).
///
/// The stages are prepared here, under the registration lock, so every
/// guest-side refusal is exactly as synchronous as before. The host round
/// trip — one Metal compile, 150-400 ms cold — is handed to an async-bind
/// worker, and the bind returns a pending token at once. `c78-final` bound 121
/// such pipelines serially inside one frame (≈30 s) and the title's own 30 s
/// liveness watchdog fired; with this path those compiles run side by side and
/// the frame's `ExecuteCommandLists` waits for the slowest one, not the sum.
#[cfg(windows)]
fn bind_async(
    native: &Arc<std::sync::Mutex<Registration>>,
    host: &Arc<make::Pending>,
    shaders: &[Arc<Shader>],
) -> Result<NativePipeline, Refusal> {
    let _bind = crate::guest_timing::guard(crate::guest_timing::Bucket::BindRegister);
    let mut registration = native.lock().unwrap_or_else(|e| e.into_inner());
    match &*registration {
        Registration::Ready(known) => return Ok(known.clone()),
        Registration::Placeholder { pipeline, .. } => return Ok(pipeline.clone()),
        Registration::Refused(refusal) => return Err(refusal.clone()),
        Registration::Pending { pipeline, .. } => return Ok(pipeline.clone()),
        Registration::Unasked => {}
    }
    #[cfg(feature = "diagnostics")]
    let start = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    bind_stage::reset();
    let prepared = match prepare_native(&mut registration, host, shaders) {
        Ok(prepared) => prepared,
        Err(settled) => return settled,
    };
    let pending = crate::native_metal::async_bind::reserve();
    let pipeline = NativePipeline {
        id: pending.token(),
        user_data: Arc::clone(&prepared.user_data),
        placeholder: false,
    };
    *registration = Registration::Pending {
        pipeline: pipeline.clone(),
        pending: Arc::clone(&pending),
    };
    drop(registration);
    async_bind_pool().push(AsyncBindJob {
        native: Arc::clone(native),
        prepared,
        pending,
    });
    #[cfg(feature = "diagnostics")]
    note_first_bind(start.elapsed(), 0, 0, true, true);
    Ok(pipeline)
}

/// One host round trip an async-bind worker runs.
#[cfg(windows)]
struct AsyncBindJob {
    native: Arc<std::sync::Mutex<Registration>>,
    prepared: PreparedUpload,
    pending: Arc<crate::native_metal::async_bind::PendingBind>,
}

#[cfg(windows)]
impl AsyncBindJob {
    fn run(self) {
        self.settle(true);
    }

    /// Runs the host round trip and settles the registration and its token.
    /// `first_bind` marks a bind's own job: an outstanding first bind keeps
    /// the prewarm allowance bounded, so speculative registrations do not
    /// crowd the compiles a frame waits on.
    fn settle(self, first_bind: bool) {
        let _priority = first_bind.then(|| FirstBind::enter(&ACTIVE_FIRST_BINDS));
        let registered = upload_native(&self.prepared);
        let mut registration = self.native.lock().unwrap_or_else(|e| e.into_inner());
        // `settle_native` only writes an `Unasked` state; the pending state is
        // this job's own, so it is released first.
        *registration = Registration::Unasked;
        let settled = settle_native(
            &mut registration,
            self.prepared.kind,
            &self.prepared.stages,
            Arc::clone(&self.prepared.user_data),
            registered,
        );
        drop(registration);
        match settled {
            Ok(pipeline) if !pipeline.placeholder => self.pending.complete(Some(pipeline.id)),
            _ => self.pending.complete(None),
        }
    }
}

/// Async-bind workers. Each owns a pipeline socket of its own above the
/// first-bind and prewarm ranges, and none is marked speculative: the host's
/// compile gate admits their compiles ahead of prewarm work.
#[cfg(windows)]
fn async_bind_pool() -> &'static AsyncBindPool {
    static POOL: std::sync::OnceLock<AsyncBindPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| AsyncBindPool {
        jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
        ready: std::sync::Condvar::new(),
    })
}

#[cfg(windows)]
struct AsyncBindPool {
    jobs: std::sync::Mutex<std::collections::VecDeque<AsyncBindJob>>,
    ready: std::sync::Condvar,
}

#[cfg(windows)]
impl AsyncBindPool {
    fn push(&'static self, job: AsyncBindJob) {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            for index in 0..crate::native_metal::client::ASYNC_BIND_WORKERS {
                let slot = crate::native_metal::client::ASYNC_BIND_SOCKET_BASE + index;
                if let Err(error) = std::thread::Builder::new()
                    .name(format!("native-async-bind-{index}"))
                    .spawn(move || {
                        crate::native_metal::client::PIPELINE_WORKER_SLOT
                            .with(|cell| cell.set(slot));
                        loop {
                            self.pop().run();
                        }
                    })
                {
                    tracing::warn!(%error, "could not start an async-bind worker");
                }
            }
        });
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.push_back(job);
        drop(jobs);
        self.ready.notify_one();
    }

    fn pop(&self) -> AsyncBindJob {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = jobs.pop_front() {
                return job;
            }
            jobs = self.ready.wait(jobs).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(windows)]
static ACTIVE_FIRST_BINDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Prewarm registrations currently inside `register_native`. The gate below
/// bounds this only while a first bind is active; with no bind it is recorded
/// but not capped, because an idle guest is not being held up.
#[cfg(windows)]
static PREWARM_PROCEEDING: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// While at least one first bind is active, at most this many prewarm
/// registrations may run at once, so the queue still drains instead of every
/// registration landing on the bind path (Cycle 48). With no bind active the
/// gate is open: every worker may register.
///
/// Cycle 52 raised the pool to six workers and this bound to four: a loading
/// frame binds continuously, so the allowance, not the pool, is what drains
/// the queue beside it (Boot #157). Two places stay free for the bind path's
/// own guest CPU.
#[cfg(any(windows, test))]
const PREWARM_ALLOWANCE: usize = 4;

#[cfg(any(windows, test))]
struct FirstBind<'a>(&'a std::sync::atomic::AtomicUsize);

#[cfg(any(windows, test))]
impl<'a> FirstBind<'a> {
    fn enter(active: &'a std::sync::atomic::AtomicUsize) -> Self {
        active.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self(active)
    }
}

#[cfg(any(windows, test))]
impl Drop for FirstBind<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A prewarm registration that holds one place of [`PREWARM_ALLOWANCE`] while a
/// bind is active. Dropping it gives the place back. The bind path never takes
/// one, so a bind can never wait for a prewarm worker to release it.
#[cfg(any(windows, test))]
struct PrewarmSlot<'a> {
    proceeding: &'a std::sync::atomic::AtomicUsize,
    bounded: bool,
    waited: bool,
}

#[cfg(any(windows, test))]
impl PrewarmSlot<'_> {
    /// Whether the place was taken while a first bind was already active, i.e.
    /// this registration proceeded under the bounded allowance.
    fn bounded(&self) -> bool {
        self.bounded
    }

    /// Whether the gate made this worker wait for a place.
    fn waited(&self) -> bool {
        self.waited
    }
}

#[cfg(any(windows, test))]
impl Drop for PrewarmSlot<'_> {
    fn drop(&mut self) {
        self.proceeding
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Admits one prewarm registration: immediately when no first bind is active,
/// otherwise once fewer than `allowance` prewarm registrations are proceeding.
///
/// This replaces the hard pause that spun until every bind had left
/// (`wait_for_first_binds`). A loading frame that binds continuously starved
/// the whole queue (Boot #130b: 8147 pauses, 1911 ms), so every registration
/// landed on the bind path at 100-500 ms each. A bounded number of prewarm
/// registrations may now run beside the binds, and the rest keep waiting.
///
/// The bind path never calls this: it claims an `Unasked` job and its reserved
/// socket slot exactly as before, so first-bind latency is unchanged.
///
/// The bound is applied at admission: a registration already running when a
/// bind arrives is not interrupted, so the number of concurrent prewarm
/// registrations can exceed the allowance by the ones admitted while the gate
/// was open. That is the intended trade: a bind never waits for the gate, and
/// the gate never pauses the whole queue again.
#[cfg(any(windows, test))]
fn allow_prewarm<'a>(
    binds: &std::sync::atomic::AtomicUsize,
    proceeding: &'a std::sync::atomic::AtomicUsize,
    allowance: usize,
) -> PrewarmSlot<'a> {
    use std::sync::atomic::Ordering;

    let mut waited = false;
    loop {
        let bounded = binds.load(Ordering::SeqCst) != 0;
        let current = proceeding.load(Ordering::SeqCst);
        if bounded && current >= allowance {
            waited = true;
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }
        if proceeding
            .compare_exchange(current, current + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            return PrewarmSlot {
                proceeding,
                bounded,
                waited,
            };
        }
    }
}

/// One monotonic clock shared by the guest's first-bind and present
/// instrumentation, so a single boot yields one comparable timeline
/// (Cycle 46, ADR-181). Diagnostics builds only.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) mod timeline {
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    static NEXT_THREAD: AtomicU64 = AtomicU64::new(0);
    static PRESENT_THREAD: AtomicU64 = AtomicU64::new(0);
    static LAST_PRESENT_MS: AtomicU64 = AtomicU64::new(0);

    /// Milliseconds since the first instrumented event in this process.
    pub(crate) fn now_ms() -> u64 {
        ORIGIN
            .get_or_init(Instant::now)
            .elapsed()
            .as_millis()
            .try_into()
            .unwrap_or(u64::MAX)
    }

    /// A stable small index for the current guest thread (first use assigns).
    pub(crate) fn thread_index() -> u64 {
        thread_local! {
            static INDEX: Cell<u64> = const { Cell::new(0) };
        }
        INDEX.with(|cell| {
            let value = cell.get();
            if value != 0 {
                return value;
            }
            let assigned = NEXT_THREAD.fetch_add(1, Ordering::Relaxed) + 1;
            cell.set(assigned);
            assigned
        })
    }

    /// Records that this thread presented, and returns the gap since the
    /// previous present in milliseconds (0 for the first present).
    pub(crate) fn note_present() -> u64 {
        PRESENT_THREAD.store(thread_index(), Ordering::Relaxed);
        let now = now_ms();
        let previous = LAST_PRESENT_MS.swap(now, Ordering::Relaxed);
        now.saturating_sub(previous)
    }

    /// The thread that presented most recently, or 0 before the first present.
    pub(crate) fn present_thread() -> u64 {
        PRESENT_THREAD.load(Ordering::Relaxed)
    }
}

/// Per-bind stage ledger for the slow first-bind line (Cycle 73).
///
/// The host's `pipeline_slowest_bind` names the host term, but a guest bind also
/// spends time translating, building the render-state blob, deriving the root
/// signature and waiting for a background registration. This ledger records
/// those four terms on the registering thread so one live boot names the
/// dominant guest term instead of inferring it from `total - ipc`. It is
/// O(1) per bind and diagnostics-only; a non-slow bind still pays one
/// thread-local reset and four `Instant` reads.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) mod bind_stage {
    use std::cell::Cell;
    use std::time::Duration;

    /// `native_stages`: the stage translations this bind needed.
    pub(crate) const STAGES: usize = 0;
    /// Render-state blob, guest input layout and position tail.
    pub(crate) const STATE: usize = 1;
    /// Translated root-signature witness for the stage set.
    pub(crate) const SIGNATURE: usize = 2;
    /// `pso::register_with_stage_signatures`: upload, IPC and host reply.
    pub(crate) const UPLOAD: usize = 3;

    const SLOTS: usize = 4;
    const NAMES: [&str; SLOTS] = ["stages", "state", "signature", "upload"];

    thread_local! {
        static LEDGER: Cell<[u64; SLOTS]> = const { Cell::new([0; SLOTS]) };
    }

    /// Clears the ledger before one bind starts on this thread.
    pub(crate) fn reset() {
        LEDGER.with(|ledger| ledger.set([0; SLOTS]));
    }

    /// Adds one measured step to `slot`.
    pub(crate) fn add(slot: usize, elapsed: Duration) {
        let us: u64 = elapsed.as_micros().try_into().unwrap_or(u64::MAX);
        LEDGER.with(|ledger| {
            let mut totals = ledger.get();
            totals[slot] = totals[slot].saturating_add(us);
            ledger.set(totals);
        });
    }

    /// Takes the accumulated microseconds as milliseconds and clears the ledger.
    pub(crate) fn take_ms() -> [u64; SLOTS] {
        LEDGER
            .with(|ledger| ledger.replace([0; SLOTS]))
            .map(|us| us / 1_000)
    }

    /// The largest term and its milliseconds, or `("none", 0)`.
    pub(crate) fn dominant(terms: [u64; SLOTS]) -> (&'static str, u64) {
        let mut dominant = ("none", 0u64);
        for (slot, value) in terms.iter().enumerate() {
            if *value > dominant.1 {
                dominant = (NAMES[slot], *value);
            }
        }
        dominant
    }
}

/// A first bind this slow is named individually, not just counted.
#[cfg(all(windows, feature = "diagnostics"))]
const FIRST_BIND_SLOW_MS: u128 = 100;

#[cfg(all(windows, feature = "diagnostics"))]
fn note_first_bind(
    elapsed: std::time::Duration,
    slot_wait_us: u64,
    ipc_us: u64,
    ok: bool,
    lazy: bool,
) {
    use std::{cell::RefCell, time::Duration};

    #[derive(Default)]
    struct Burst {
        frame: u64,
        count: u64,
        lazy: u64,
        total: Duration,
        max: Duration,
        slot: Duration,
        ipc: Duration,
        reported: bool,
    }
    thread_local! {
        static BURST: RefCell<Burst> = RefCell::default();
    }
    let thread = timeline::thread_index();
    let frame = crate::queue::presented() + 1;
    let (gap_ms, gap_cpu_ms) =
        crate::guest_timing::bind_gap(timeline::now_ms());
    crate::guest_timing::note_gap(frame, thread, gap_ms, gap_cpu_ms);
    // Cycle 73: the per-bind stage ledger this thread filled while registering.
    let terms = bind_stage::take_ms();
    let (dominant, dominant_ms) = bind_stage::dominant(terms);
    if elapsed.as_millis() >= FIRST_BIND_SLOW_MS {
        tracing::info!(
            thread,
            frame,
            at_ms = timeline::now_ms(),
            present_thread = timeline::present_thread(),
            total_ms = elapsed.as_millis() as u64,
            slot_ms = slot_wait_us / 1_000,
            ipc_ms = ipc_us / 1_000,
            stages_ms = terms[bind_stage::STAGES],
            state_ms = terms[bind_stage::STATE],
            signature_ms = terms[bind_stage::SIGNATURE],
            upload_ms = terms[bind_stage::UPLOAD],
            dominant,
            dominant_ms,
            ok,
            lazy,
            "first_bind slow"
        );
    }
    BURST.with_borrow_mut(|burst| {
        if burst.frame != frame {
            *burst = Burst { frame, ..Default::default() };
        }
        burst.count += 1;
        if lazy {
            burst.lazy += 1;
        }
        burst.total += elapsed;
        burst.max = burst.max.max(elapsed);
        burst.slot += Duration::from_micros(slot_wait_us);
        burst.ipc += Duration::from_micros(ipc_us);
        if burst.total >= Duration::from_secs(1) && !burst.reported {
            burst.reported = true;
            let (vsh3_hits, vsh3_misses) = crate::shader_cache::counts();
            // Cycle 48: the frame with the largest lazy share is the watchdog
            // frame; keep it for the session summary.
            crate::prewarm::note_frame_lazy(burst.lazy);
            tracing::info!(
                frame,
                thread,
                count = burst.count,
                lazy = burst.lazy,
                total_ms = burst.total.as_millis() as u64,
                max_ms = burst.max.as_millis() as u64,
                slot_ms = burst.slot.as_millis() as u64,
                ipc_ms = burst.ipc.as_millis() as u64,
                at_ms = timeline::now_ms(),
                vsh3_hits,
                vsh3_misses,
                "first_bind burst threshold"
            );
        }
    });
}

/// A first bind stalls the queue only until a place of
/// [`PREWARM_ALLOWANCE`] frees, and the queue resumes while the bind is still
/// active (Cycle 48: it used to resume only once every bind had left).
#[cfg(test)]
#[test]
fn first_bind_priority_pauses_and_resumes_prewarm() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{sync::mpsc, time::Duration};

    let binds = AtomicUsize::new(0);
    let proceeding = AtomicUsize::new(0);
    let bind = FirstBind::enter(&binds);
    assert_eq!(binds.load(Ordering::SeqCst), 1);
    // Every place is held by registrations that are already running.
    let held: Vec<_> = (0..PREWARM_ALLOWANCE)
        .map(|_| allow_prewarm(&binds, &proceeding, PREWARM_ALLOWANCE))
        .collect();
    assert_eq!(proceeding.load(Ordering::SeqCst), PREWARM_ALLOWANCE);

    std::thread::scope(|scope| {
        let (proceeded, waiting) = mpsc::channel();
        let (release, resume) = mpsc::channel::<()>();
        let (binds, proceeding) = (&binds, &proceeding);
        scope.spawn(move || {
            let slot = allow_prewarm(binds, proceeding, PREWARM_ALLOWANCE);
            assert!(slot.waited(), "the full allowance must make a worker wait");
            assert!(slot.bounded(), "the bind is still active");
            proceeded.send(()).unwrap();
            let _ = resume.recv();
            drop(slot);
        });
        let before = waiting.recv_timeout(Duration::from_millis(30));
        drop(held);
        let after = waiting.recv_timeout(Duration::from_secs(2));
        assert_eq!(before, Err(mpsc::RecvTimeoutError::Timeout));
        assert!(after.is_ok(), "a freed place resumes the queue");
        // The bind is still active here: this is the Cycle 48 fix.
        assert_eq!(binds.load(Ordering::SeqCst), 1);
        release.send(()).unwrap();
    });
    drop(bind);
    assert_eq!(proceeding.load(Ordering::SeqCst), 0);
}

/// A worker may register while one bind is active as long as a place is free.
#[cfg(test)]
#[test]
fn prewarm_proceeds_while_one_bind_is_active_when_a_place_is_free() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{sync::mpsc, time::Duration};

    let binds = AtomicUsize::new(0);
    let proceeding = AtomicUsize::new(0);
    let bind = FirstBind::enter(&binds);
    std::thread::scope(|scope| {
        let (proceeded, took_place) = mpsc::channel();
        let (binds, proceeding) = (&binds, &proceeding);
        scope.spawn(move || {
            let slot = allow_prewarm(binds, proceeding, PREWARM_ALLOWANCE);
            assert!(slot.bounded(), "the bind was active when the place was taken");
            assert!(!slot.waited(), "a free place must not wait");
            proceeded.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(10));
        });
        assert!(took_place.recv_timeout(Duration::from_secs(2)).is_ok());
    });
    assert_eq!(binds.load(Ordering::SeqCst), 1);
    drop(bind);
    assert_eq!(proceeding.load(Ordering::SeqCst), 0);
}

/// While binds are active, no more than [`PREWARM_ALLOWANCE`] workers register
/// at once; the rest wait until the binds leave.
#[cfg(test)]
#[test]
fn prewarm_does_not_exceed_the_allowance_while_binds_are_active() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{sync::mpsc, time::Duration};

    let binds = AtomicUsize::new(0);
    let proceeding = AtomicUsize::new(0);
    let bind = FirstBind::enter(&binds);
    let total = PREWARM_ALLOWANCE + 2;
    std::thread::scope(|scope| {
        let (proceeded, adopted) = mpsc::channel();
        let mut releases = Vec::new();
        for _ in 0..total {
            let (release, resume) = mpsc::channel::<()>();
            releases.push(release);
            let (binds, proceeding) = (&binds, &proceeding);
            let proceeded = proceeded.clone();
            scope.spawn(move || {
                let slot = allow_prewarm(binds, proceeding, PREWARM_ALLOWANCE);
                proceeded.send(slot.bounded()).unwrap();
                let _ = resume.recv();
                drop(slot);
            });
        }
        for index in 0..PREWARM_ALLOWANCE {
            assert_eq!(
                adopted.recv_timeout(Duration::from_secs(2)),
                Ok(true),
                "place {index} is not used while a bind is active"
            );
        }
        assert_eq!(proceeding.load(Ordering::SeqCst), PREWARM_ALLOWANCE);
        assert_eq!(
            adopted.recv_timeout(Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout),
            "a worker registered past the allowance while a bind was active"
        );
        // Dropping the bind opens the gate for the workers still waiting.
        drop(bind);
        for _ in PREWARM_ALLOWANCE..total {
            assert_eq!(
                adopted.recv_timeout(Duration::from_secs(2)),
                Ok(false),
                "a worker that waited past the bind is not bounded by it"
            );
        }
        for release in releases {
            let _ = release.send(());
        }
    });
    assert_eq!(proceeding.load(Ordering::SeqCst), 0);
}

/// With no bind active the gate is open: every worker registers, even past the
/// allowance.
#[cfg(test)]
#[test]
fn prewarm_is_unbounded_with_no_bind_active() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::{sync::mpsc, time::Duration};

    let binds = AtomicUsize::new(0);
    let proceeding = AtomicUsize::new(0);
    let total = PREWARM_ALLOWANCE + 3;
    std::thread::scope(|scope| {
        let (proceeded, running) = mpsc::channel();
        let mut releases = Vec::new();
        for _ in 0..total {
            let (release, resume) = mpsc::channel::<()>();
            releases.push(release);
            let (binds, proceeding) = (&binds, &proceeding);
            let proceeded = proceeded.clone();
            scope.spawn(move || {
                let slot = allow_prewarm(binds, proceeding, PREWARM_ALLOWANCE);
                assert!(!slot.bounded());
                assert!(!slot.waited(), "no bind must never wait");
                proceeded.send(()).unwrap();
                let _ = resume.recv();
                drop(slot);
            });
        }
        for index in 0..total {
            assert!(
                running.recv_timeout(Duration::from_secs(2)).is_ok(),
                "worker {index} did not register"
            );
        }
        assert_eq!(proceeding.load(Ordering::SeqCst), total);
        assert!(proceeding.load(Ordering::SeqCst) > PREWARM_ALLOWANCE);
        for release in releases {
            let _ = release.send(());
        }
    });
    assert_eq!(proceeding.load(Ordering::SeqCst), 0);
}

#[cfg(windows)]
fn register_native(
    native: &std::sync::Mutex<Registration>,
    host: &make::Pending,
    shaders: &[Arc<Shader>],
) -> Result<NativePipeline, Refusal> {
    // Cycle 79: a registration whose host round trip is running on another
    // thread is `Pending`; this synchronous path needs the host id itself (a
    // compute bind reads its threadgroup by id), so it waits for that round
    // trip to settle — outside the registration lock — and reads the outcome.
    loop {
        let pending = {
            let mut registration = native.lock().unwrap_or_else(|e| e.into_inner());
            match &*registration {
                Registration::Ready(known) => return Ok(known.clone()),
                Registration::Placeholder { pipeline, .. } => return Ok(pipeline.clone()),
                Registration::Refused(refusal) => return Err(refusal.clone()),
                Registration::Unasked => {
                    return register_native_inner(&mut registration, host, shaders);
                }
                Registration::Pending { pending, .. } => Arc::clone(pending),
            }
        };
        if !pending.wait_settled(crate::native_metal::async_bind::RESOLVE_TIMEOUT) {
            return Err(Refusal::new(
                crate::native_metal::pso::AttemptKind::Compute,
                crate::native_metal::pso::RefusalClass::HostRefused,
                "a background registration of this pipeline did not settle",
            ));
        }
    }
}

/// A prewarm worker's registration (Cycle 79).
///
/// The registration lock is held only while the stages are prepared on the
/// guest. The host round trip runs with the state `Pending`, so a bind that
/// arrives meanwhile is never parked behind a speculative compile: a graphics
/// or mesh bind records the pending token at once, and a compute bind waits for
/// the outcome without holding the lock. Before this change a prewarm worker
/// held the lock across the whole host round trip (host translation plus a
/// compile queued behind other speculative work), and `c79-armed2`'s render
/// threads spent up to 22.8 s of one frame inside `SetPipelineState`.
#[cfg(windows)]
fn prewarm_register(
    native: &Arc<std::sync::Mutex<Registration>>,
    host: &make::Pending,
    shaders: &[Arc<Shader>],
) {
    let mut registration = native.lock().unwrap_or_else(|e| e.into_inner());
    if !matches!(&*registration, Registration::Unasked) {
        return;
    }
    let prepared = match prepare_native(&mut registration, host, shaders) {
        Ok(prepared) => prepared,
        Err(_settled) => return,
    };
    let pending = crate::native_metal::async_bind::reserve();
    *registration = Registration::Pending {
        pipeline: NativePipeline {
            id: pending.token(),
            user_data: Arc::clone(&prepared.user_data),
            placeholder: false,
        },
        pending: Arc::clone(&pending),
    };
    drop(registration);
    AsyncBindJob {
        native: Arc::clone(native),
        prepared,
        pending,
    }
    .settle(false);
}

/// The one-registration rule the bind path follows, kept as the unit-tested
/// reference (Cycle 79 moved the Windows paths to `register_native`'s
/// pending-aware loop and `prewarm_register`).
#[cfg(test)]
fn register_once(
    native: &std::sync::Mutex<Registration>,
    register: impl FnOnce(&mut Registration) -> Result<NativePipeline, Refusal>,
) -> Result<NativePipeline, Refusal> {
    let mut registration = native.lock().unwrap_or_else(|e| e.into_inner());
    match &*registration {
        Registration::Ready(known) => Ok(known.clone()),
        Registration::Placeholder { pipeline, .. } => Ok(pipeline.clone()),
        Registration::Refused(refusal) => Err(refusal.clone()),
        // The async-bind worker owns the round trip; a prewarm worker or a
        // second bind answers with the token it will settle.
        Registration::Pending { pipeline, .. } => Ok(pipeline.clone()),
        Registration::Unasked => register(&mut registration),
    }
}

#[cfg(windows)]
fn register_native_inner(
    registration: &mut Registration,
    host: &make::Pending,
    shaders: &[Arc<Shader>],
) -> Result<NativePipeline, Refusal> {
    let prepared = match prepare_native(registration, host, shaders) {
        Ok(prepared) => prepared,
        Err(settled) => return settled,
    };
    let registered = upload_native(&prepared);
    settle_native(
        registration,
        prepared.kind,
        &prepared.stages,
        Arc::clone(&prepared.user_data),
        registered,
    )
}

/// Everything a host registration sends, prepared on the guest (Cycle 79).
///
/// Owned so the host round trip can run on another thread: a graphics first
/// bind prepares on the bind thread (a guest-side refusal stays synchronous)
/// and hands this to an async-bind worker.
#[cfg(windows)]
pub(crate) struct PreparedUpload {
    kind: crate::native_metal::pso::AttemptKind,
    programs: Vec<crate::native_metal::pso::StageProgram>,
    state_blob: Option<Vec<u8>>,
    witness: Vec<u8>,
    signatures: Vec<Vec<u8>>,
    user_data: Arc<[crate::native_metal::producer::StageUserData]>,
    /// `stage:hash` of every title stage, so the registration line maps the
    /// host id to the title shaders a host fault or stall line names.
    stages: Arc<str>,
}

/// The host round trip of a prepared registration.
#[cfg(windows)]
fn upload_native(
    prepared: &PreparedUpload,
) -> Result<(u64, crate::native_metal::pso::PoolServing), crate::native_metal::pso::PipelineError> {
    use crate::native_metal::pso;
    let details = pso::PipelineDetails {
        state: prepared.state_blob.as_deref().unwrap_or(&[]),
        root_signature: &prepared.witness,
        ..pso::PipelineDetails::default()
    };
    let _upload = crate::guest_timing::guard(crate::guest_timing::Bucket::StageUpload);
    #[cfg(feature = "diagnostics")]
    let upload_started = std::time::Instant::now();
    let result =
        pso::register_with_stage_signatures(&prepared.programs, &details, &prepared.signatures);
    #[cfg(feature = "diagnostics")]
    bind_stage::add(bind_stage::UPLOAD, upload_started.elapsed());
    result
}

/// Prepares a registration: stage selection, render state, root layout and
/// user data. `Err` carries the settled outcome of a registration that ends
/// here (a refusal, or the compute placeholder), with `registration` already
/// updated exactly as before.
#[cfg(windows)]
fn prepare_native(
    registration: &mut Registration,
    host: &make::Pending,
    shaders: &[Arc<Shader>],
) -> Result<PreparedUpload, Result<NativePipeline, Refusal>> {
    let all: Vec<_> = shaders.iter().map(|shader| shader.stage).collect();
    let kind = crate::native_metal::pso::attempt_kind_of_names(&all);
    let unsupported: Vec<&str> = all
        .iter()
        .copied()
        .filter(|stage| crate::native_metal::pso::PipelineStage::from_name(stage).is_none())
        .collect();
    if !unsupported.is_empty() {
        let error = format!(
            "the native host registers vertex, pixel, mesh, object/amplification and compute \
             stages only; this PSO also carries {}",
            unsupported.join(", ")
        );
        // The attempt never reaches the PSO registrant, so the state records
        // the census entry (exactly once): the boot states that the title asked
        // for a pipeline this host cannot make, and names the stage.
        let refusal = Refusal::new(
            kind,
            crate::native_metal::pso::RefusalClass::UnsupportedStage,
            error,
        );
        registration.refuse(refusal.clone());
        crate::native_metal::telemetry::note_registration_failure();
        return Err(Err(refusal));
    }
    // Each program carries a complete DXBC container: the raw one when it
    // already holds a real DXIL module, otherwise the locally translated one
    // (never a console container whose DXIL is a 4-byte placeholder).
    #[cfg(feature = "diagnostics")]
    let stages_started = std::time::Instant::now();
    let (programs, translations) = match native_stages(shaders) {
        Ok(stages) => stages,
        Err(error) => {
            let class = crate::native_metal::pso::RefusalClass::of(&error);
            let refusal = Refusal::new(kind, class, error.to_string());
            // The refusal is not counted yet on this path: count it before the
            // placeholder takes the state, so the attempt census still names
            // what the title's program needed.
            if let Some(pipeline) =
                placeholder_for_compute(registration, kind, class, refusal.clone(), false)
            {
                return Err(Ok(pipeline));
            }
            registration.refuse(refusal.clone());
            crate::native_metal::telemetry::note_registration_failure();
            tracing::warn!( %error, "native pipeline stage selection failed");
            return Err(Err(refusal));
        }
    };
    #[cfg(feature = "diagnostics")]
    bind_stage::add(bind_stage::STAGES, stages_started.elapsed());
    // The guest render state is part of the content-hashed state blob, so a
    // pipeline that differs only in blending, depth/stencil or rasterizer is a
    // different host PSO instead of colliding on one key. A pipeline with no
    // recorded graphics state (compute, or a legacy description) keeps the
    // historical default blob.
    use crate::native_metal::pso::{self, PipelineStage};
    let pixel_entry = programs
        .iter()
        .find(|program| program.stage == PipelineStage::Pixel)
        .map(|program| program.entry.as_str())
        .unwrap_or_default();
    let object_entry = programs
        .iter()
        .find(|program| program.stage == PipelineStage::Object)
        .map(|program| program.entry.as_str());
    let mesh = programs
        .iter()
        .any(|program| program.stage == PipelineStage::Mesh);
    #[cfg(feature = "diagnostics")]
    let state_started = std::time::Instant::now();
    let state_blob = match host.graphics.as_deref() {
        Some(graphics) => match graphics.pipeline_state(pixel_entry, object_entry, mesh) {
            Ok(mut state) => {
                // ADR-061: carry the guest's own input layout (slots,
                // offsets, strides and step rates) after the versioned
                // state. A layout that cannot be represented is omitted,
                // never guessed: the host then derives it from the vertex
                // signature and counts that path.
                if !mesh {
                    match graphics.guest_input_layout() {
                        Ok(Some(layout)) => {
                            graphics.append_input_semantics(&mut state);
                            layout.append_to(&mut state);
                        }
                        Ok(None) => {}
                        Err(error) => tracing::warn!(

                            %error,
                            "guest vertex layout omitted; the host will fall back to the shader signature"
                        ),
                    }
                }
                // ADR-111: the vertex program's clip position provenance is
                // the last section, beside the layout, because the host reads
                // both tails after the versioned state. It comes from the
                // translation this registration already made, never from a
                // second one.
                if !mesh
                    && let Some(vertex) = shaders
                        .iter()
                        .find(|shader| shader.stage == "vertex")
                    && let Some(translated) = vertex.translated()
                    && let Some(row) = translated.position_row
                {
                    pso::push_position_tail(
                        &mut state,
                        pso::PositionTail::of(&row, &translated.host),
                    );
                }
                Some(state)
            }
            Err(error) => {
                let refusal = Refusal::new(
                    kind,
                    crate::native_metal::pso::RefusalClass::RenderState,
                    format!("pipeline render state is not representable: {error}"),
                );
                registration.refuse(refusal.clone());
                crate::native_metal::telemetry::note_registration_failure();
                tracing::warn!(

                    error = refusal.reason(),
                    "native pipeline registration failed"
                );
                return Err(Err(refusal));
            }
        },
        None => None,
    };
    #[cfg(feature = "diagnostics")]
    bind_stage::add(bind_stage::STATE, state_started.elapsed());
    use crate::native_metal::producer::StageUserData;
    use victory_shader::emit::{SignatureFlags, translated_pipeline_root_signature};

    let flags = SignatureFlags {
        allow_input_assembler_input_layout: programs
            .iter()
            .any(|p| p.stage == PipelineStage::Vertex),
        cbv_srv_uav_heap_directly_indexed: true,
        sampler_heap_directly_indexed: true,
    };
    let hosts: Vec<_> = translations
        .iter()
        .map(|shader| {
            shader
                .as_ref()
                .and_then(|shader| shader.translated())
                .map(|t| &t.host)
        })
        .collect();
    // Cycle 39 heap audit: name the descriptor roots a translated stage
    // declares (the static table offsets the native producer pre-resolves)
    // and the user-data dwords that carry the runtime index. Off by default;
    // at most 64 bounded lines, no payload.
    #[cfg(all(windows, feature = "diagnostics"))]
    if std::ffi::OsStr::new("VICTORY_METAL_HEAP_AUDIT")
        .to_str()
        .is_some_and(|_| std::env::var_os("VICTORY_METAL_HEAP_AUDIT").is_some())
    {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LINES: AtomicU32 = AtomicU32::new(0);
        for (ordinal, shader) in translations.iter().enumerate() {
            let Some(translated) = shader.as_ref().and_then(|shader| shader.translated()) else {
                continue;
            };
            if LINES.fetch_add(1, Ordering::Relaxed) >= 64 {
                break;
            }
            let used: Vec<String> = translated
                .used
                .iter()
                .map(|resource| {
                    format!(
                        "slot={} root={:?} off_dw={} stride={} kind={:?} dwords={} ud={}",
                        resource.slot,
                        resource.root,
                        resource.table_offset_dwords,
                        resource.stride,
                        resource.kind,
                        resource.dwords,
                        resource.user_data,
                    )
                })
                .collect();
            let user_data: Vec<String> = translated
                .host
                .user_data
                .iter()
                .map(|entry| {
                    format!(
                        "i{}:slot{}:{:?}:dword{}",
                        entry.index, entry.slot, entry.root, entry.dword
                    )
                })
                .collect();
            eprintln!(
                "c39b1024 used stage={ordinal} user_data_dwords={} used=[{}] user_data=[{}]",
                translated.host.user_data_dwords(),
                used.join(","),
                user_data.join(","),
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    let signature_started = std::time::Instant::now();
    let signatures = (|| -> Result<_, victory_shader::ShaderError> {
        let stages = hosts
            .iter()
            .map(|host| {
                host.map_or(Ok(Vec::new()), |host| {
                    translated_pipeline_root_signature(&[host], flags)?.to_versioned_blob()
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let witness = match hosts.iter().copied().collect::<Option<Vec<_>>>() {
            Some(hosts) => {
                translated_pipeline_root_signature(&hosts, flags)?.to_versioned_blob()?
            }
            None => Vec::new(),
        };
        Ok((stages, witness))
    })();
    let (signatures, witness) = match signatures {
        Ok(signatures) => signatures,
        Err(error) => {
            // Before Cycle 42 this path cached the error without a census
            // entry, so a PSO refused here was counted as no attempt at all.
            let refusal = Refusal::new(
                kind,
                crate::native_metal::pso::RefusalClass::Reflection,
                error.to_string(),
            );
            registration.refuse(refusal.clone());
            crate::native_metal::telemetry::note_registration_failure();
            tracing::warn!(

                error = refusal.reason(),
                "native pipeline root-layout witness failed"
            );
            return Err(Err(refusal));
        }
    };
    #[cfg(feature = "diagnostics")]
    bind_stage::add(bind_stage::SIGNATURE, signature_started.elapsed());
    let user_data: Arc<[StageUserData]> = programs
        .iter()
        .zip(&translations)
        .filter_map(|(program, shader)| {
            let translated = shader.as_ref()?.translated()?;
            let host = &translated.host;
            (host.user_data_dwords() > 0).then(|| StageUserData {
                stage: program.stage.user_data_stage(),
                dwords: host.user_data_dwords(),
                entries: host.user_data.clone(),
                title_memory: host.memory,
                tables: stage_tables(translated),
            })
        })
        .collect();
    Ok(PreparedUpload {
        kind,
        programs,
        state_blob,
        witness,
        signatures,
        user_data,
        stages: shaders
            .iter()
            .map(|shader| format!("{}:{}", shader.stage, shader.hash))
            .collect::<Vec<_>>()
            .join(",")
            .into(),
    })
}

/// Settles a host round trip into `registration`, exactly as the synchronous
/// path always did: a registration, the compute placeholder, or a refusal the
/// registrant already counted.
#[cfg(windows)]
fn settle_native(
    registration: &mut Registration,
    kind: crate::native_metal::pso::AttemptKind,
    stages: &str,
    user_data: Arc<[crate::native_metal::producer::StageUserData]>,
    registered: Result<
        (u64, crate::native_metal::pso::PoolServing),
        crate::native_metal::pso::PipelineError,
    >,
) -> Result<NativePipeline, Refusal> {
    match registered {
        Ok((id, serving)) => {
            if serving.warm {
                crate::native_metal::telemetry::note_pool_warm();
            } else {
                crate::native_metal::telemetry::note_pool_cold();
            }
            crate::native_metal::telemetry::note_pso_registered();
            tracing::info!(
                id,
                warm = serving.warm,
                stages,
                "native pipeline registered"
            );
            let pipeline = NativePipeline {
                id,
                user_data,
                placeholder: false,
            };
            registration.register(pipeline.clone());
            Ok(pipeline)
        }
        Err(error) => {
            // The registrant (`pso::register_with_stage_signatures`) already
            // recorded this attempt and its class; store the same refusal
            // without counting it a second time.
            let class = crate::native_metal::pso::RefusalClass::of(&error);
            let refusal = Refusal::new(kind, class, error.to_string());
            // A compute PSO whose console program cannot be lowered keeps the
            // title alive: bind the host's pre-registered no-op placeholder
            // instead of refusing `SetPipelineState`. The refusal above stays
            // counted (the attempt census already has it), and every dispatch
            // to the placeholder is a counted no-op, so nothing claims the
            // title's work ran.
            if let Some(pipeline) =
                placeholder_for_compute(registration, kind, class, refusal.clone(), true)
            {
                return Ok(pipeline);
            }
            registration.refuse_counted(refusal.clone());
            crate::native_metal::telemetry::note_registration_failure();
            tracing::warn!(

                error = refusal.reason(),
                "native pipeline registration failed"
            );
            Err(refusal)
        }
    }
}

#[cfg(test)]
#[test]
fn first_bind_joins_background_native_registration() {
    let state = std::sync::Mutex::new(Registration::Unasked);
    let (entered, ready) = std::sync::mpsc::channel();
    let (release, resume) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let state = &state;
        let background = scope.spawn(move || {
            register_once(state, |registration| {
                entered.send(()).unwrap();
                resume.recv().unwrap();
                let pipeline = NativePipeline {
                    id: 44,
                    user_data: Arc::from([]),
                    placeholder: false,
                };
                registration.register(pipeline.clone());
                Ok(pipeline)
            }).unwrap().id
        });
        ready.recv().unwrap();
        assert!(state.try_lock().is_err());
        let first_bind = scope.spawn(|| {
            register_once(state, |_| panic!("duplicate registration")).unwrap().id
        });
        release.send(()).unwrap();
        assert_eq!(first_bind.join().unwrap(), background.join().unwrap());
    });
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(feature = "diagnostics", any(windows, test)))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skip_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    })
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader<'a>(shaders: &'a [Arc<Shader>], hashes: &[String]) -> Option<&'a str> {
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && pipeline(this).host.skipped_shader.is_some()
}

/// The shaders of `this`, as host pipelines are named (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn shaders_of(this: This) -> String {
    if this.is_null() {
        return "no pipeline".into();
    }
    format!("{:?}", pipeline(this).shaders)
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        p.host
            .skipped_shader
            .as_deref()
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    // SAFETY: the title passes `size` bytes of shader code.
    code_of(code).map(|bytes| shader(stage, unsafe { &*bytes }))
}

/// The bytes a stage's bytecode names, if any.
fn code_of(code: &Bytecode) -> Option<*const [u8]> {
    (!code.code.is_null() && code.size != 0)
        .then(|| std::ptr::slice_from_raw_parts(code.code, code.size))
}

/// A job's place in the prewarm queue: heavy containers first, then FIFO.
///
/// Cycle 57: the queue used to be a plain `mpsc` channel, so a 56-68 KB
/// compute container that needs ~0.5-1.1 s to translate could sit behind
/// dozens of millisecond-sized ones and be claimed by the bind path instead.
/// Only the heavy class is reordered, and within a class the order is still
/// creation order.
///
/// Cycle 59: the queue was a bounded binary heap that refused every job past
/// `CAPACITY`. A cold boot filled all 8192 places with light pipelines while
/// the heavy ones kept arriving (`heavy pipeline created queued=false
/// backlog=8192`), so every heavy translation then ran on the title's own
/// thread, one after another: 26 translations took 24.77 s of wall time with
/// a peak concurrency of one. A heavy job that arrives at capacity now
/// displaces the oldest queued light job: that job's first bind handles it as
/// the overflow it always was (it is milliseconds), the heavy class keeps a
/// place, and the caller still never waits. A heavy job never displaces
/// another heavy one: when every place holds heavy work the queue is
/// genuinely full.
///
/// Two FIFO queues express exactly the order the heap did (heavy class first,
/// creation order inside each class) and make both the push and the
/// displacement O(1); the heap needed a full rebuild to drop one light job.
#[cfg(any(windows, test))]
mod prewarm_queue {
    use std::collections::VecDeque;
    use std::sync::{Condvar, Mutex};

    /// The queue bound; beyond it creation latency wins for light work, and
    /// first bind takes the job itself, exactly as before. A heavy job may
    /// displace a light one at the bound instead.
    pub(super) const CAPACITY: usize = 8192;
    /// A container at least this large takes the heavy class. It covers the
    /// 56-68 KB compute containers that dominated the measured stall.
    pub(super) const HEAVY_BYTES: usize = 48 * 1024;

    /// What [`PrewarmQueue::push`] did with a job.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Pushed {
        /// The job waits for a worker.
        Queued,
        /// The job waits for a worker and displaced the oldest light job.
        QueuedEvicting,
        /// The bound refused it; its first bind translates it.
        Refused,
    }

    struct Queues<J> {
        /// Heavy jobs, oldest first.
        heavy: VecDeque<J>,
        /// Light jobs, oldest first.
        light: VecDeque<J>,
    }

    impl<J> Queues<J> {
        fn len(&self) -> usize {
            self.heavy.len() + self.light.len()
        }

        /// The next job: every heavy one before any light one.
        fn pop(&mut self) -> Option<J> {
            self.heavy.pop_front().or_else(|| self.light.pop_front())
        }
    }

    pub(super) struct PrewarmQueue<J> {
        jobs: Mutex<Queues<J>>,
        ready: Condvar,
    }

    impl<J> PrewarmQueue<J> {
        pub(super) fn new() -> Self {
            Self {
                jobs: Mutex::new(Queues {
                    heavy: VecDeque::new(),
                    light: VecDeque::new(),
                }),
                ready: Condvar::new(),
            }
        }

        /// Queues `job`. At capacity a heavy job displaces the oldest light
        /// job ([`Pushed::QueuedEvicting`]) so the heavy class always has a
        /// place; a light job, or a heavy job with no light one to displace,
        /// is refused ([`Pushed::Refused`]).
        pub(super) fn push(&self, heavy: bool, job: J) -> Pushed {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            let mut evicted = false;
            if jobs.len() >= CAPACITY {
                if !heavy {
                    return Pushed::Refused;
                }
                // Keep the heavy class a place: the oldest light job gives up
                // its own. Never displace a heavy job.
                if jobs.light.pop_front().is_none() {
                    return Pushed::Refused;
                }
                evicted = true;
            }
            if heavy {
                jobs.heavy.push_back(job);
            } else {
                jobs.light.push_back(job);
            }
            self.ready.notify_one();
            if evicted {
                Pushed::QueuedEvicting
            } else {
                Pushed::Queued
            }
        }

        /// The next job, waiting while the queue is empty.
        pub(super) fn pop(&self) -> J {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = jobs.pop() {
                    return job;
                }
                jobs = self.ready.wait(jobs).unwrap_or_else(|e| e.into_inner());
            }
        }

        /// Jobs waiting for a worker.
        pub(super) fn len(&self) -> usize {
            self.jobs.lock().unwrap_or_else(|e| e.into_inner()).len()
        }

        /// The next job if one is queued, without waiting.
        #[cfg(test)]
        pub(super) fn try_pop(&self) -> Option<J> {
            self.jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
        }
    }

    /// Whether any stage of the pipeline carries a heavy container.
    pub(super) fn is_heavy(shaders: &[std::sync::Arc<super::Shader>]) -> bool {
        shaders.iter().any(|shader| shader.size >= HEAVY_BYTES)
    }
}

/// Queue owned PSO inputs so COM release can proceed independently. First
/// bind can claim queued work directly or join an in-flight registration.
///
/// Returns whether the job was queued (`false` when the bound was reached and
/// first bind will translate it itself). A heavy job refused nothing but a
/// light one's place: it is queued, and the displaced light job's first bind
/// takes it as overflow.
#[cfg(windows)]
fn prewarm_native(pipeline: &Pipeline) -> bool {
    use std::sync::{Mutex, OnceLock};
    type Job = (Arc<Mutex<Registration>>, Arc<make::Pending>, Vec<Arc<Shader>>);
    static QUEUE: OnceLock<Arc<prewarm_queue::PrewarmQueue<Job>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let queue: Arc<prewarm_queue::PrewarmQueue<Job>> =
            Arc::new(prewarm_queue::PrewarmQueue::new());
        for index in 0..crate::native_metal::client::PREWARM_WORKERS {
            let queue = Arc::clone(&queue);
            if let Err(error) = std::thread::Builder::new()
                .name(format!("native-psos-{index}"))
                .spawn(move || {
                    crate::native_metal::client::PIPELINE_WORKER_SLOT.with(|slot| {
                        slot.set(crate::native_metal::client::FIRST_BIND_SOCKETS + index)
                    });
                    // No list can name a prewarm registration before its reply,
                    // so no submission waits on it (Cycle 76).
                    crate::native_metal::pso::mark_thread_speculative();
                    loop {
                        let (native, host, shaders) = queue.pop();
                        crate::prewarm::note_started();
                        let paused = std::time::Instant::now();
                        let slot = allow_prewarm(
                            &ACTIVE_FIRST_BINDS,
                            &PREWARM_PROCEEDING,
                            PREWARM_ALLOWANCE,
                        );
                        if slot.waited() {
                            crate::prewarm::note_pause(paused.elapsed());
                        }
                        if slot.bounded() {
                            crate::prewarm::note_allowance_used();
                        }
                        prewarm_register(&native, &host, &shaders);
                        drop(slot);
                        crate::prewarm::note_completed();
                    }
                })
            {
                tracing::warn!(%error, "could not start native pipeline worker");
            }
        }
        queue
    });
    // A full queue preserves creation latency. A heavy job displaces the
    // oldest light job instead of being refused; first bind handles the rest.
    let heavy = prewarm_queue::is_heavy(&pipeline.shaders);
    let pushed = queue.push(
        heavy,
        (
            Arc::clone(&pipeline.native),
            Arc::clone(&pipeline.host),
            pipeline.shaders.clone(),
        ),
    );
    let queued = pushed != prewarm_queue::Pushed::Refused;
    if queued {
        crate::prewarm::note_queued();
    } else {
        crate::prewarm::note_overflow();
    }
    if pushed == prewarm_queue::Pushed::QueuedEvicting {
        crate::prewarm::note_evicted();
    }
    if heavy {
        // Cycle 59: one line per heavy creation, so a boot can say whether a
        // slow first bind's container was created long before it (and sat in
        // the queue) or just before it (nothing could start it earlier).
        for shader in pipeline.shaders.iter().filter(|s| s.size >= prewarm_queue::HEAVY_BYTES) {
            tracing::info!(
                stage = shader.stage,
                size = shader.size,
                hash = %shader.hash,
                queued,
                evicted = pushed == prewarm_queue::Pushed::QueuedEvicting,
                backlog = queue.len(),
                "heavy pipeline created"
            );
        }
    }
    queued
}

/// A heavy container is translated before lighter ones queued after it, so a
/// later bind finds it done instead of paying its whole conversion.
#[cfg(any(windows, test))]
#[test]
fn heavy_containers_are_converted_before_lighter_ones() {
    use prewarm_queue::Pushed;
    let queue = prewarm_queue::PrewarmQueue::<u32>::new();
    assert_eq!(queue.push(false, 1), Pushed::Queued);
    assert_eq!(queue.push(true, 2), Pushed::Queued);
    assert_eq!(queue.push(false, 3), Pushed::Queued);
    assert_eq!(queue.push(true, 4), Pushed::Queued);
    // Heavies first, each class still in creation order.
    assert_eq!(queue.try_pop(), Some(2));
    assert_eq!(queue.try_pop(), Some(4));
    assert_eq!(queue.try_pop(), Some(1));
    assert_eq!(queue.try_pop(), Some(3));
    assert_eq!(queue.try_pop(), None);
    // The measured class (56-68 KB compute) is heavy; a small shader is not.
    let heavy = Arc::new(Shader::new("compute", &vec![0u8; 59 * 1024]));
    let light = Arc::new(Shader::new("pixel", &vec![0u8; 4 * 1024]));
    assert!(prewarm_queue::is_heavy(&[heavy]));
    assert!(!prewarm_queue::is_heavy(&[light]));
}

/// Cycle 59: the cold boot filled the queue with light pipelines and every
/// heavy one after that was refused (`heavy pipeline created queued=false
/// backlog=8192`), so its translation landed on the title's own thread. A
/// heavy job at capacity must now displace the oldest light job and be
/// queued itself.
#[cfg(any(windows, test))]
#[test]
fn a_heavy_job_at_capacity_displaces_a_light_one() {
    use prewarm_queue::{CAPACITY, Pushed};
    let queue = prewarm_queue::PrewarmQueue::<u32>::new();
    for n in 0..CAPACITY as u32 {
        assert_eq!(queue.push(false, n), Pushed::Queued);
    }
    assert_eq!(queue.len(), CAPACITY);
    // The heavy job is queued, not dropped to first bind, and one light job
    // is gone: the oldest, 0.
    assert_eq!(queue.push(true, u32::MAX), Pushed::QueuedEvicting);
    assert_eq!(queue.len(), CAPACITY);
    // Heavies still pop first; the surviving lights keep creation order.
    assert_eq!(queue.try_pop(), Some(u32::MAX));
    let mut lights = Vec::new();
    while let Some(job) = queue.try_pop() {
        lights.push(job);
    }
    assert_eq!(lights.len(), CAPACITY - 1);
    assert_eq!(lights.first(), Some(&1), "the oldest light job gave up its place");
    assert_eq!(lights.last(), Some(&(CAPACITY as u32 - 1)));
}

/// A heavy job may not displace another heavy job: when every place holds
/// heavy work the queue is genuinely full and first bind takes the job.
#[cfg(any(windows, test))]
#[test]
fn a_heavy_job_never_displaces_another_heavy_job() {
    use prewarm_queue::{CAPACITY, Pushed};
    let queue = prewarm_queue::PrewarmQueue::<u32>::new();
    for n in 0..CAPACITY as u32 {
        assert_eq!(queue.push(true, n), Pushed::Queued);
    }
    assert_eq!(queue.len(), CAPACITY);
    assert_eq!(queue.push(true, u32::MAX), Pushed::Refused);
    assert_eq!(queue.push(false, u32::MAX), Pushed::Refused);
    assert_eq!(queue.len(), CAPACITY);
    // The refused job was not queued; the oldest heavy is still first.
    assert_eq!(queue.try_pop(), Some(0));
}

/// Light-only overflow is unchanged: a light job at capacity is refused, not
/// queued, and never displaces anything.
#[cfg(any(windows, test))]
#[test]
fn light_only_overflow_is_unchanged() {
    use prewarm_queue::{CAPACITY, Pushed};
    let queue = prewarm_queue::PrewarmQueue::<u32>::new();
    for n in 0..CAPACITY as u32 {
        assert_eq!(queue.push(false, n), Pushed::Queued);
    }
    assert_eq!(queue.push(false, u32::MAX), Pushed::Refused);
    assert_eq!(queue.len(), CAPACITY);
    assert_eq!(queue.try_pop(), Some(0));
}

/// A mixed full queue gives the heavy class the oldest light job's place and
/// keeps the heavy jobs in creation order.
#[cfg(any(windows, test))]
#[test]
fn a_heavy_job_displaces_the_oldest_light_job_in_a_mixed_queue() {
    use prewarm_queue::{CAPACITY, Pushed};
    let queue = prewarm_queue::PrewarmQueue::<u32>::new();
    assert_eq!(queue.push(true, 1_000_000), Pushed::Queued);
    for n in 0..CAPACITY as u32 - 1 {
        assert_eq!(queue.push(false, n), Pushed::Queued);
    }
    assert_eq!(queue.len(), CAPACITY);
    assert_eq!(queue.push(true, 2_000_000), Pushed::QueuedEvicting);
    assert_eq!(queue.len(), CAPACITY);
    // Both heavies first, in creation order; then the lights from 1 on.
    assert_eq!(queue.try_pop(), Some(1_000_000));
    assert_eq!(queue.try_pop(), Some(2_000_000));
    assert_eq!(queue.try_pop(), Some(1));
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _create = crate::guest_timing::guard(crate::guest_timing::Bucket::PsoCreate);
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(
        shaders.clone(),
        graphics,
        #[cfg(feature = "diagnostics")]
        skip_hashes(),
    ));
    #[cfg(windows)]
    {
        let _early = crate::guest_timing::guard(crate::guest_timing::Bucket::MakeEarly);
        make::early(&host);
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        native: Arc::new(std::sync::Mutex::new(Registration::Unasked)),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    #[cfg(windows)]
    if crate::native_metal::client::live_pipeline_session().is_some() {
        let _ = prewarm_native(&pipeline);
    }
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a whole stream.
    let stream = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    #[allow(unused_variables)]
    let (shaders, graphics) = read_stream(stream, copy);
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

#[cfg(windows)]
type Graphics = host::GraphicsState;
#[cfg(not(windows))]
type Graphics = ();

/// A stream's shaders (each made by `shader` from its stage and bytecode)
/// and graphics state. Its pointers (shader code, input elements) must be
/// valid: the title's own, or the pre-build's.
fn read_stream(
    stream: &[u8],
    shader: impl Fn(&'static str, &Bytecode) -> Option<Arc<Shader>>,
) -> (Vec<Arc<Shader>>, Graphics) {
    let mut shaders = Vec::new();
    #[allow(unused_mut, clippy::let_unit_value)]
    let mut graphics = Graphics::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32::from_le_bytes(stream[at..at + 4].try_into().expect("4 bytes"));
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at + size > stream.len() {
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8, which the
            // slice does not promise to be aligned.
            let code = unsafe { stream.as_ptr().add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(shader(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, stream.as_ptr().add(at))
        };
        at += size;
    }
    (shaders, graphics)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(all(test, windows, feature = "diagnostics"))]
mod placed_uav_tests;

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    if std::env::var_os("VICTORY_SPILL_SHADERS").is_some_and(|v| v != "0") {
        let spill = dir.with_file_name("shader-containers");
        if crate::make_dir(&spill).is_ok() {
            tracing::info!(dir = %spill.display(), "shader containers kept on disk until translated");
            let _ = SPILL_DIR.set(spill);
        }
    }
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

/// The pre-build: a title pipeline made ahead of a run into the pipeline
/// library (`use_pipeline_cache`), by the code a run makes it with, so the
/// run finds it there under the same name.
#[cfg(windows)]
pub struct Prebuild {
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<host::GraphicsState>>,
}

// SAFETY: as `make::Pending`: the graphics state's input elements point
// into its own names, and it is only read.
#[cfg(windows)]
unsafe impl Send for Prebuild {}

#[cfg(windows)]
impl Prebuild {
    /// The pipeline a creation stream describes, as the title passes it to
    /// the device.
    ///
    /// # Safety
    /// The stream's pointers point at live shader code and input elements.
    pub unsafe fn graphics(stream: &[u8]) -> Prebuild {
        // Shaders of their own: a pre-build must not keep every container.
        let own = |stage, code: &Bytecode| {
            // SAFETY: the caller's pointers.
            code_of(code).map(|b| Arc::new(Shader::new(stage, unsafe { &*b })))
        };
        let (shaders, graphics) = read_stream(stream, own);
        Prebuild {
            shaders,
            graphics: Some(Box::new(graphics)),
        }
    }

    /// The compute pipeline of a container.
    pub fn compute(container: &[u8]) -> Prebuild {
        Prebuild {
            shaders: vec![Arc::new(Shader::new("compute", container))],
            graphics: None,
        }
    }

    /// What a run lists the pipeline by (its early list).
    pub fn key(&self) -> String {
        make::key(&self.shaders, self.graphics.as_deref())
    }

    /// Its shaders and state as a diagnostics build logs them.
    pub fn describe(&self) -> String {
        let state = self.graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
        format!("{:?}\t{state}", self.shaders)
    }

    /// Makes the host pipeline, or finds it in the library; why not if it
    /// gets none.
    pub fn make(&self) -> Result<(), String> {
        let key = self.key();
        library::keep_early_list();
        // Without the run's log lines per shader and pipeline: tens of
        // thousands of them would bury the pre-build's own report.
        let quiet = tracing::Dispatch::none();
        let made = tracing::dispatcher::with_default(&quiet, || {
            host::HostPipeline::new(&self.shaders, self.graphics.as_deref())
        });
        #[cfg(feature = "diagnostics")]
        make::log_built(&key);
        if made.is_some() {
            // shortcut: a pipeline the library refused to store is listed
            // too; a run then makes it at first use.
            library::note_prebuilt(key);
        }
        library::save(false);
        match made {
            Some(_) => Ok(()),
            None => Err(match self.shaders.iter().find(|s| s.translated().is_none()) {
                Some(s) => format!("{} shader does not translate", s.stage),
                None => "the host refuses it".into(),
            }),
        }
    }
}

/// Host pipelines made, and loaded from the library, since the start.
#[cfg(windows)]
pub fn pipeline_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (library::MADE.load(Relaxed), library::LOADED.load(Relaxed))
}

/// Whether a pre-build has put the title pipeline `key` in the library
/// (a second pre-build skips it without translating or loading anything).
#[cfg(windows)]
pub fn prebuilt(key: &str) -> bool {
    library::prebuilt(key)
}

/// Whether an earlier run drew or dispatched with the title pipeline `key`.
#[cfg(windows)]
pub fn wanted_early(key: &str) -> bool {
    library::wanted_early(key)
}

#[cfg(test)]
mod tests {
    /// Cycle 54 (C54-COMPUTE-DXIL): the compute container the boot's refusals
    /// name is *parsed*, and the pipeline's refusal word is the selection's,
    /// not a missing-program one.
    ///
    /// Boot #168 (`.swarm/logs/c53-boot168/guest.log`) had 169 compute PSO
    /// registrations refused with exactly [`UNTRANSLATED_COMPUTE`] and 169
    /// `shader does not translate ... stage="compute"` warnings beside them:
    /// the translation *was* attempted and the console lowering refused it.
    /// These tests hold both halves of that statement to the bytes.
    ///
    /// The container is constructed, not captured (no title shader bytes are in
    /// the repository). Only the fields the parsers read are filled in:
    /// `DXBC` header, a `DXIL` part whose program header says kind 5 / SM 6.6
    /// with a 4-byte stub bitcode, an `XDAT` table with one kind-0x0d entry,
    /// the `XBCH`/`FSSM` wrapper (real zlib) and one compute-slot record.
    mod c54_compute_dxil {
        use crate::native_metal::pso::{
            PipelineStage, REAL_DXIL_BITCODE_FLOOR, carries_real_dxil, select_stage_program,
        };
        use victory_shader::emit::{Options, translate_shader};
        use victory_shader::native::StageIo;
        use victory_shader::{Container, FourCC, HwStage, native_programs};

        /// The refusal word Boot #168 recorded 7,546 times, byte for byte.
        const UNTRANSLATED_COMPUTE: &str = "DXIL translation failed: the compute stage's console \
                                            container carries no real DXIL module (a bitcode size \
                                            below 512 bytes is a stub) and it did not translate";

        // GFX10 the one console wave's LDS sync cannot cover (the shape
        // `emit::lower::tests::no_barrier_in_divergent_code` lowers and
        // refuses in halves): lanes with v0 = 0 write, every lane reads.
        const V_LSHLREV_V1_2_V0: u32 = 0x3402_0082; // v_lshlrev_b32 v1, 2, v0
        const SAVE_EXEC: u32 = 0xBE80_047E; // s_mov_b64 s[0:1], exec
        const CMPX_V0_EQ_0: u32 = 0x7DA4_0080; // v_cmpx_eq_u32 exec, 0, v0
        const RESTORE_EXEC: u32 = 0xBEFE_0400; // s_mov_b64 exec, s[0:1]
        const DS_WRITE_V1_V0: [u32; 2] = [0xD834_0000, 0x0000_0001]; // ds_write_b32 v1, v0
        const DS_READ_V2_V1_4: [u32; 2] = [0xD8D8_0004, 0x0200_0001]; // ds_read_b32 v2, v1 offset:4
        const S_ENDPGM: u32 = 0xBF81_0000;

        /// `s_cbranch_execz` over the next `words` words.
        fn skip(words: u32) -> u32 {
            0xBF88_0000 | words
        }

        /// The refused shape: a write and a read of LDS both inside a per-lane
        /// branch, so no group barrier can go between them.
        pub(super) fn divergent_lds() -> Vec<u32> {
            let mut w = vec![V_LSHLREV_V1_2_V0, SAVE_EXEC, CMPX_V0_EQ_0, skip(4)];
            w.extend(DS_WRITE_V1_V0);
            w.extend(DS_READ_V2_V1_4);
            w.push(RESTORE_EXEC);
            w.push(S_ENDPGM);
            w
        }

        /// The same accesses straight-line: the one barrier both host halves
        /// need can be placed, so the lowering admits it.
        pub(super) fn synced_lds() -> Vec<u32> {
            let mut w = vec![V_LSHLREV_V1_2_V0];
            w.extend(DS_WRITE_V1_V0);
            w.extend(DS_READ_V2_V1_4);
            w.push(S_ENDPGM);
            w
        }

        /// A console `DXBC` container of the family the refusals name: stub
        /// `DXIL` bitcode beside the `XDAT`-indexed native compute program.
        pub(super) fn console_compute(code: &[u32]) -> Vec<u8> {
            const RECORD: usize = 0x54;
            const STAGE_DATA: usize = 0x40;
            const SLOT_CS: usize = 0x60;
            const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
            let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

            // The FSSM payload: six graphics slots, then the compute record.
            let mut payload = 6u64.to_le_bytes().to_vec();
            payload.resize(SLOT_CS + 8, 0);
            for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
                payload[at..at + 8].copy_from_slice(&ABSENT.to_le_bytes());
            }
            let record = payload.len();
            payload[SLOT_CS..SLOT_CS + 8].copy_from_slice(&(record as u64).to_le_bytes());
            let code_at = record + RECORD + STAGE_DATA;
            payload.extend_from_slice(&(code_at as u64).to_le_bytes());
            payload.extend_from_slice(&(code.len() as u64 * 4).to_le_bytes());
            // flags at +0x14: wave64 (bit 5 clear, as the console writes it).
            payload.resize(record + 0x48, 0);
            // +0x4c LDS bytes: 512 (COMPUTE_PGM_RSRC2 bits 15-23 hold the
            // size in 512-byte granules).
            payload.extend_from_slice(&512u32.to_le_bytes());
            // +0x50 VGPRs used (bits 0-9).
            payload.extend_from_slice(&32u32.to_le_bytes());
            payload.resize(record + RECORD, 0);
            debug_assert_eq!(payload.len(), record + RECORD);
            // Stage data: COMPUTE_PGM_RSRC2 at +0x24 (user SGPRs 0, LDS 1
            // granule), the 64-thread group at +0x28.
            payload.resize(record + RECORD + STAGE_DATA, 0);
            let rsrc2 = 1u32 << 15 | 2 << 1;
            payload[record + RECORD + 0x24..record + RECORD + 0x28]
                .copy_from_slice(&rsrc2.to_le_bytes());
            for (i, n) in [64u32, 1, 1].into_iter().enumerate() {
                let at = record + RECORD + 0x28 + 4 * i;
                payload[at..at + 4].copy_from_slice(&n.to_le_bytes());
            }
            payload.extend(words(code));

            let mut fssm = b"FSSM".to_vec();
            fssm.extend_from_slice(&0x101u32.to_le_bytes());
            fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            fssm.extend_from_slice(&payload);

            let stream = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
            let mut xbch = b"XBCH".to_vec();
            xbch.extend_from_slice(&3u32.to_le_bytes());
            xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
            xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
            xbch.extend_from_slice(&stream);

            // The `DXIL` part: header (kind 5, SM 6.6), the XDAT table, the
            // blob, then the 4-byte stub the console leaves in place of the
            // bitcode.
            let mut part = vec![0u8; 0x18];
            part[..4].copy_from_slice(&(5u32 << 16 | 6 << 4 | 6).to_le_bytes());
            part[8..12].copy_from_slice(b"DXIL");
            part[0x0c..0x10].copy_from_slice(&1u32.to_le_bytes());
            part.extend_from_slice(b"XDAT");
            part.extend_from_slice(&1u32.to_le_bytes());
            part.extend_from_slice(&0x24u32.to_le_bytes());
            let entry = part.len();
            part.extend_from_slice(&[0u8; 12]);
            let blob_at = part.len();
            part.extend_from_slice(&xbch);
            let stub_at = part.len();
            part.extend_from_slice(&[0x42, 0x43, 0xC0, 0xDE]);
            // The program-size dword counts whole dwords, so the part (the
            // deflated blob's length is arbitrary) is padded to one.
            while part.len() % 4 != 0 {
                part.push(0);
            }
            part[entry..entry + 4].copy_from_slice(&0x0du32.to_le_bytes());
            part[entry + 4..entry + 8].copy_from_slice(&(blob_at as u32).to_le_bytes());
            part[entry + 8..entry + 12].copy_from_slice(&(xbch.len() as u32).to_le_bytes());
            part[0x10..0x14].copy_from_slice(&((stub_at - 8) as u32).to_le_bytes());
            part[0x14..0x18].copy_from_slice(&4u32.to_le_bytes());
            let dwords = (part.len() / 4) as u32;
            part[4..8].copy_from_slice(&dwords.to_le_bytes());

            // The container: header, one part offset, the part.
            let total = 0x20 + 4 + 8 + part.len();
            let mut out = b"DXBC".to_vec();
            out.extend_from_slice(&[0; 16]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&0x24u32.to_le_bytes());
            out.extend_from_slice(&FourCC::DXIL.0);
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
            out.extend_from_slice(&part);
            assert_eq!(out.len(), total);
            out
        }

        /// The halves the Windows build translates with under Wine (Boot
        /// #168: `host_wave32` and `narrow_waves` both set, D3DMetal).
        pub(super) fn wine_options() -> Options {
            Options {
                narrow_waves: true,
                host_wave32: true,
                ..Options::default()
            }
        }

        /// The compute program is in the container and is read out of it: the
        /// gap is not (a) "never parsed".
        #[test]
        fn the_compute_program_is_parsed_out_of_the_container() {
            let raw = console_compute(&divergent_lds());
            let c = Container::parse(&raw).expect("c54dxil: the constructed container parses");
            let part = c.part(FourCC::DXIL).expect("c54dxil: a DXIL part");
            let programs = native_programs(part.data).expect("c54dxil: the XDAT/FSSM blob decodes");
            assert_eq!(programs.len(), 1, "c54dxil: one program");
            let program = &programs[0];
            let threads = match &program.io {
                StageIo::Cs(cs) => cs.threads,
                other => panic!("c54dxil: a compute record, got {other:?}"),
            };
            assert_eq!(
                (program.stage, program.wave64, threads),
                (HwStage::Cs, true, [64, 1, 1]),
                "c54dxil: compute slot at payload + 0x60, kind 5, wave64, 64 threads"
            );
            assert_eq!(
                victory_shader::dxil::DxilProgram::parse(part.data)
                    .expect("c54dxil: a program header")
                    .bitcode
                    .len(),
                4,
                "c54dxil: the bitcode is a 4-byte stub, not a module"
            );
            assert!(
                !carries_real_dxil(&raw),
                "c54dxil: a 4-byte stub is below the {REAL_DXIL_BITCODE_FLOOR}-byte floor"
            );
        }

        /// The exact word Boot #168 counted: reproduced from the production
        /// selection function, not from a copy of the format string.
        #[test]
        fn the_compute_refusal_word_is_the_boot_168_one() {
            let raw = console_compute(&divergent_lds());
            let refused = select_stage_program(PipelineStage::Compute, &raw, None)
                .expect_err("c54dxil: no real module and no translation is a refusal");
            assert_eq!(
                refused.to_string(),
                UNTRANSLATED_COMPUTE,
                "c54dxil: the 169 compute refusals' word"
            );
        }

        /// The lowering is the gate: the same container's console program is
        /// refused by the one-console-wave LDS sync, and the sibling whose
        /// LDS accesses a barrier can order translates.
        #[test]
        fn the_compute_lowering_is_what_refuses() {
            let refused = translate_shader(&console_compute(&divergent_lds()), wine_options())
                .expect_err("c54dxil: divergent one-wave LDS has no barrier to place");
            let word = refused.to_string();
            assert!(
                word.contains("LDS one console wave64 shares without barriers"),
                "c54dxil: the measured family, got {word}"
            );

            // The admitted sibling: the same bytes minus the divergence that
            // hides the barrier. It translates, so the container family and
            // the compute lowering entry point both work; only the shapes the
            // halves' proof cannot cover refuse.
            let translated =
                translate_shader(&console_compute(&synced_lds()), wine_options())
                    .expect("c54dxil: a synced one-wave LDS compute program translates");
            let dxil = translated.host.dxil;
            assert!(
                victory_shader::dxil::DxilProgram::parse(
                    Container::parse(&dxil)
                        .expect("c54dxil: the translation is a container")
                        .part(FourCC::DXIL)
                        .expect("c54dxil: with a DXIL part")
                        .data
                )
                .expect("c54dxil: and a program header")
                .bitcode
                .len()
                    >= REAL_DXIL_BITCODE_FLOOR as usize,
                "c54dxil: the emitter writes a real module, not a stub"
            );

            // The pipeline boundary takes it: the same stage that refused the
            // stub container selects this translation from the *same* console
            // container, so no part of the registration path is missing for
            // compute — only the lowering of the shapes it cannot express.
            let console = console_compute(&synced_lds());
            let program = select_stage_program(PipelineStage::Compute, &console, Some(&dxil))
                .expect("c54dxil: a translated compute container is selected");
            assert_eq!(program.stage, PipelineStage::Compute);
            assert_eq!(program.entry, "main");
            assert_eq!(
                program.dxil, dxil,
                "c54dxil: the emitter's container is what the converter gets"
            );
        }
        /// A container with no native program at all is still a *named*
        /// refusal: the pipeline never hands the converter a 4-byte stub.
        #[test]
        fn a_container_without_a_program_is_a_named_refusal_not_a_stub() {
            let mut raw = console_compute(&synced_lds());
            // Retag the XDAT entry off the native kind (0x0d): the blob is
            // still there, but no program is indexed.
            let xdat = raw
                .windows(4)
                .position(|w| w == b"XDAT")
                .expect("c54dxil: the part has an XDAT table");
            let kind_at = xdat + 12;
            raw[kind_at..kind_at + 4].copy_from_slice(&0x0au32.to_le_bytes());
            let c = Container::parse(&raw).expect("c54dxil: still a container");
            assert!(
                native_programs(c.part(FourCC::DXIL).unwrap().data)
                    .expect("c54dxil: the part decodes")
                    .is_empty(),
                "c54dxil: no program is indexed"
            );
            let word = translate_shader(&raw, wine_options())
                .expect_err("c54dxil: a container without a compute program does not translate")
                .to_string();
            assert!(
                word.contains("without a vertex, pixel, compute, mesh or amplification program"),
                "c54dxil: the lowering's named refusal, got {word}"
            );
            assert_eq!(
                select_stage_program(PipelineStage::Compute, &raw, None)
                    .expect_err("c54dxil: no module, no translation")
                    .to_string(),
                UNTRANSLATED_COMPUTE,
                "c54dxil: the pipeline's named refusal, never a stub upload"
            );
        }
    }

    /// Cycle 61: the host translation and the in-guest translation are one
    /// implementation and one set of bytes.
    ///
    /// This is the differential half of the offload: the *host* path is driven
    /// exactly as the IPC handler drives it (request frame → `handle_request`
    /// → reply frame → `decode_reply`), and its result is compared with a
    /// direct call of the function the guest's fallback uses. The DXIL, the
    /// user-data entries, the samplers, the table entries the code reads, the
    /// used-resource list and therefore the `VSH3` cache entry must all be
    /// identical: a difference here is a difference in what the host and the
    /// guest run, not a wire disagreement.
    mod c61_host_offload {
        use super::c54_compute_dxil::{console_compute, synced_lds, wine_options};
        use victory_metal::shader_translate::{self, Reply};

        /// The host side of one standalone translation, as the IPC handler
        /// makes it.
        fn host_translation(
            container: &[u8],
            options: victory_shader::emit::Options,
        ) -> Reply {
            let request = shader_translate::encode_standalone_request(container, &options)
                .expect("the container fits one request");
            let reply = shader_translate::handle_request(&request);
            shader_translate::decode_reply(&reply).expect("the host's reply decodes")
        }

        #[test]
        fn a_translation_is_byte_identical_on_the_host_and_in_the_guest() {
            let container = console_compute(&synced_lds());
            let options = wine_options();
            let Reply::Standalone(host) = host_translation(&container, options) else {
                panic!("the fixture translates on the host");
            };
            let (local, local_used) = super::super::translate_with_used(&container, options)
                .expect("the fixture translates in the guest");

            // The artifact, field by field: the bytes the pipeline registers.
            assert!(!host.shader.host.dxil.is_empty(), "a real module travels");
            assert_eq!(host.shader.host.dxil, local.host.dxil, "DXIL");
            assert_eq!(host.shader.host.stage, local.host.stage, "stage");
            assert_eq!(
                host.shader.host.user_data, local.host.user_data,
                "user data"
            );
            assert_eq!(host.shader.host.samplers, local.host.samplers, "samplers");
            assert_eq!(
                host.shader.host.static_samplers, local.host.static_samplers,
                "static samplers"
            );
            assert_eq!(host.shader.table_reads, local.table_reads, "table reads");
            assert_eq!(host.used, local_used, "used resources");
            // The whole record: what the shader cache writes and what the
            // pipeline census publishes.
            assert_eq!(host.shader, local, "the translation's record");
            assert_eq!(
                victory_shader::record::encode_shader(&host.shader),
                victory_shader::record::encode_shader(&local),
                "the VSH3 entry is the same bytes either way"
            );
        }

        #[test]
        fn a_refusal_is_the_same_text_on_the_host_and_in_the_guest() {
            let container = console_compute(&super::c54_compute_dxil::divergent_lds());
            let options = wine_options();
            let Reply::Refused(reason) = host_translation(&container, options) else {
                panic!("the fixture is refused by the translator");
            };
            let local = super::super::translate_with_used(&container, options)
                .expect_err("the fixture is refused locally too");
            assert_eq!(reason, local.to_string());
            // A refusal crosses as the same cache entry: its own text.
            assert_eq!(
                victory_shader::record::encode_refusal(&reason),
                victory_shader::record::encode_refusal(&local.to_string())
            );
        }

        /// The linked (mesh/pixel) path is the same translation on both sides:
        /// the stage's record bytes, which are what the pipeline registers.
        #[test]
        fn a_linked_translation_is_the_same_on_the_host_and_in_the_guest() {
            let mesh = console_compute(&synced_lds());
            let options = wine_options();
            let request = shader_translate::encode_linked_request(&mesh, None, &options)
                .expect("the container fits one request");
            let reply = shader_translate::handle_request(&request);
            let host = shader_translate::decode_reply(&reply).expect("the host's reply decodes");
            let local = victory_shader::emit::translate_linked(&mesh, None, options);
            match (host, local) {
                (
                    Reply::Linked {
                        mesh: host_mesh,
                        pixel: host_pixel,
                    },
                    Ok((local_mesh, local_pixel)),
                ) => {
                    assert_eq!(
                        victory_shader::record::encode_host(&host_mesh),
                        victory_shader::record::encode_host(&local_mesh),
                        "the mesh stage's bytes"
                    );
                    assert_eq!(host_pixel.is_some(), local_pixel.is_some(), "a pixel stage");
                    if let (Some(host), Some(local)) = (host_pixel, local_pixel) {
                        assert_eq!(
                            victory_shader::record::encode_host(&host),
                            victory_shader::record::encode_host(&local),
                            "the pixel stage's bytes"
                        );
                    }
                }
                (Reply::Refused(host), Err(local)) => assert_eq!(host, local.to_string()),
                (host, local) => panic!("the two sides disagree: {host:?} vs {local:?}"),
            }
        }
    }

    /// Cycle 59: the cold translation parses the container and decodes its
    /// program once. `Shader::translated` used to translate (one parse) and
    /// then `with_resources` parsed the same bytes and ran `native_programs`
    /// a second time only for the used descriptors; the fused entry point
    /// returns that list from the translation's own parse.
    mod c59_cold_translation {
        use super::c54_compute_dxil::{console_compute, divergent_lds, synced_lds, wine_options};
        use victory_shader::emit::translate_shader;
        use victory_shader::{Container, FourCC, native_programs};

        /// The used list the program states, read from its own payload.
        fn used_of(container: &[u8]) -> Vec<victory_shader::UsedResource> {
            let c = Container::parse(container).expect("the container parses");
            native_programs(c.part(FourCC::DXIL).expect("a DXIL part").data)
                .expect("the program decodes")
                .into_iter()
                .next()
                .expect("one program")
                .used
        }

        #[test]
        fn one_parse_and_one_decode_carry_the_used_resources() {
            let container = console_compute(&synced_lds());
            let (parses, decodes) = super::super::translation_parses();
            let (translated, used) =
                super::super::translate_with_used(&container, wine_options())
                    .expect("the constructed compute program translates");
            let (parses_after, decodes_after) = super::super::translation_parses();
            assert_eq!(parses_after - parses, 1, "one container parse");
            assert_eq!(decodes_after - decodes, 1, "one program decode");
            assert_eq!(
                used,
                used_of(&container),
                "the used list is the translated program's own"
            );
            // The fused stages produce exactly the emitter's artifact, so the
            // one parse did not change what is translated.
            let expected =
                translate_shader(&container, wine_options()).expect("the emitter translates it");
            assert_eq!(translated, expected);
        }

        #[test]
        fn a_refusal_is_the_emitters_own() {
            let container = console_compute(&divergent_lds());
            let (parses, _) = super::super::translation_parses();
            let fused = super::super::translate_with_used(&container, wine_options())
                .expect_err("divergent one-wave LDS has no barrier to place");
            let (parses_after, _) = super::super::translation_parses();
            assert_eq!(parses_after - parses, 1, "one container parse");
            let emitter =
                translate_shader(&container, wine_options()).expect_err("the emitter refuses it");
            assert_eq!(fused.to_string(), emitter.to_string());
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// The slice a title's stream (or a pre-build's) is in need not be
    /// 8-aligned: its bytecode is read as it lies.
    #[test]
    fn a_stream_of_any_alignment_is_read() {
        let mut backing = [0u64; 5];
        // SAFETY: the 40 bytes of `backing`, one off its (aligned) start.
        let stream = unsafe { std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>().add(1), 32) };
        stream[..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader
        stream[8..16].copy_from_slice(&0x1000usize.to_le_bytes());
        stream[16..24].copy_from_slice(&7usize.to_le_bytes());
        assert_ne!(stream.as_ptr() as usize % 8, 0);
        let seen = std::cell::RefCell::new(Vec::new());
        read_stream(stream, |stage, code| {
            seen.borrow_mut().push((stage, code.code as usize, code.size));
            None
        });
        assert_eq!(*seen.borrow(), [("vertex", 0x1000, 7)]);
    }

    /// A spilled container leaves memory, is on disk whole, and one already
    /// there is kept rather than written again.
    #[cfg(windows)]
    #[test]
    fn spilled_containers_round_trip_through_their_file() {
        let dir = tempfile::tempdir().unwrap();
        let bytes: Vec<u8> = (0..5000u32).map(|i| (i * 31) as u8).collect();
        let full = *blake3::hash(&bytes).as_bytes();
        let s = Shader::new("pixel", &bytes);
        spill_to(dir.path(), &s, &full);
        assert!(s.container.lock().unwrap().is_empty(), "left memory");
        assert_eq!(s.spilled.get(), Some(&full));
        assert_eq!(crate::read_file(&spill_path(dir.path(), &full)).unwrap(), bytes);
        let again = Shader::new("pixel", &bytes);
        spill_to(dir.path(), &again, &full);
        assert!(again.container.lock().unwrap().is_empty() && again.spilled.get() == Some(&full));
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.lock().unwrap().clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    #[cfg(windows)]
    #[test]
    fn translation_lets_the_container_go() {
        // Not a container: it does not translate, and goes all the same.
        let s = Shader::new("compute", &[1, 2, 3]);
        assert!(s.translated().is_none());
        assert!(s.container.lock().unwrap().is_empty());
        assert_eq!(s.size, 3);
    }

    /// The stream layout Grand Theft Auto VI builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// The pre-build reads a stream as the title's creation does: the same
    /// shaders and state, so the same key and the same host pipeline name.
    #[cfg(windows)]
    #[test]
    fn a_prebuild_is_the_pipeline_the_title_creates() {
        let (vs, ps) = ([7u8; 9], [5u8; 6]);
        let name = c"TEXCOORD";
        // One input element: name, index 2, format 16, slot 1, offset 8.
        let mut element = [0u8; 32];
        element[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
        for (i, w) in [2u32, 16, 1, 8, 0, 0].iter().enumerate() {
            element[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        let mut stream = vec![0u8; 0x2b0];
        let put = |s: &mut Vec<u8>, at: usize, v: u64| {
            s[at..at + 8].copy_from_slice(&v.to_le_bytes())
        };
        let kinds = [(0x10, 1), (0x28, 2), (0x40, 3), (0x58, 4), (0x70, 5), (0x88, 8)];
        for (at, kind) in kinds.into_iter().chain([(0x210, 21), (0x250, 17)]) {
            put(&mut stream, at, kind);
        }
        put(&mut stream, 0x18, vs.as_ptr() as u64);
        put(&mut stream, 0x20, vs.len() as u64);
        put(&mut stream, 0x30, ps.as_ptr() as u64);
        put(&mut stream, 0x38, ps.len() as u64);
        put(&mut stream, 0x8c, 1 << 32); // independent blend
        put(&mut stream, 0x1d8, 9 | 0xffff_ffff << 32);
        put(&mut stream, 0x1e0, 10 | 3 << 32); // solid fill
        put(&mut stream, 0x254, 1);
        put(&mut stream, 0x260, 12);
        put(&mut stream, 0x268, element.as_ptr() as u64);
        put(&mut stream, 0x270, 1);
        put(&mut stream, 0x278, 14 | 4 << 32);
        put(&mut stream, 0x280, 15 | 87 << 32);
        put(&mut stream, 0x2a0, 1 << 32);
        put(&mut stream, 0x2a8, 16 | 40 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        // SAFETY: the stream points at live code and elements.
        let pre = unsafe { Prebuild::graphics(&stream) };
        let title = pipeline(p);
        assert_eq!(pre.key(), title.host.key);
        let state = title.host.graphics.as_deref().unwrap().describe();
        assert!(state.contains(r#"\"TEXCOORD\" 2 16 1 8 0 0"#), "{state}");
        assert_eq!(pre.describe(), format!("{:?}\t{state}", title.shaders));
        // Another state is another pipeline.
        put(&mut stream, 0x1e0, 10 | 2 << 32);
        // SAFETY: as above.
        assert_ne!(unsafe { Prebuild::graphics(&stream) }.key(), title.host.key);
    }

    #[test]
    fn screen_probe_ray_activation_skips_only_without_rays() {
        let with_name = b"prefix\0CS_ScreenProbes_ActivateRays\0suffix";
        let other = b"prefix\0CS_Other\0suffix";
        assert!(!idle_without_rays(with_name, false));
        assert!(idle_without_rays(with_name, true));
        assert!(!idle_without_rays(other, true));
    }

    /// The fields a translated stage states (task C32), built here from the
    /// producer's own `TranslationStats` so the renderer is what is under test.
    fn stage(
        stage: &'static str,
        stats: victory_shader::emit::TranslationStats,
        bind: census::BindFacts,
    ) -> census::StageTranslation {
        census::StageTranslation {
            stage,
            source: victory_shader::emit::StatsSource::Emit,
            stats: Ok(stats),
            bind,
        }
    }

    fn vertex_facts() -> census::StageTranslation {
        stage(
            "vs",
            victory_shader::emit::TranslationStats {
                stage: Some("vs"),
                instruction_count: 11,
                zero_stub_reads: 0,
                exp_pos0_count: 1,
                exp_pos0_en_mask: 0b0111,
                vertex_id_vgpr: Some(0),
                clip_eval: Some([
                    [-1.0, -1.0, 0.0, 1.0],
                    [3.0, -1.0, 0.0, 1.0],
                    [-1.0, 3.0, 0.0, 1.0],
                ]),
                ..victory_shader::emit::TranslationStats::default()
            },
            census::BindFacts {
                user_data_dwords: 8,
                root_cbvs: vec![1, 2],
                root_srvs: vec![0],
                root_uavs: Vec::new(),
                memory: true,
                memory_writes: false,
            },
        )
    }

    fn pixel_facts() -> census::StageTranslation {
        stage(
            "ps",
            victory_shader::emit::TranslationStats {
                stage: Some("ps"),
                instruction_count: 6,
                exp_mrt0_count: 1,
                exp_mrt0_compr: true,
                exp_mrt0_en_mask: 0b1111,
                reads_texture_count: 2,
                reads_interp_count: 1,
                reads_smem_count: 1,
                ..victory_shader::emit::TranslationStats::default()
            },
            census::BindFacts {
                user_data_dwords: 0,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: vec![4],
                memory: false,
                memory_writes: true,
            },
        )
    }

    /// Task C32: one registered pipeline's line states every field the census
    /// needs for a vertex and a pixel row — the stage, the seam, the counts, the
    /// evaluated clip space and the bind metadata — under the byte budget the
    /// `pso` members keep, one line.
    #[test]
    fn a_pipeline_row_states_every_field_for_both_stages() {
        let line = census::render_translation_stats(
            7,
            &[vertex_facts(), pixel_facts()],
            census::MAX_TRANSLATION_STATS_BYTES,
        );
        assert!(
            line.len() <= census::MAX_TRANSLATION_STATS_BYTES,
            "{} bytes",
            line.len()
        );
        assert!(!line.contains('\n'), "one line: {line}");
        for field in [
            "pipeline=7",
            "stage=vs",
            "src=emit",
            "inst=11",
            "mask=7",
            "clip=eval",
            "stage=ps",
            "mrt0=1",
            "mrt0_compr=1",
            "tex=2",
            "user_data_dwords=8",
            "root_cbvs=1,2",
            "root_srvs=0",
            "root_uavs=-",
            "memory=1",
            "memory_writes=0",
            "user_data_dwords=0",
            "root_uavs=4",
            "memory_writes=1",
        ] {
            assert!(line.contains(field), "missing {field}: {line}");
        }
        // Two rows: the vertex one first, as a pipeline registers them.
        let vs = line.find("stage=vs").expect("a vertex row");
        let ps = line.find("stage=ps").expect("a pixel row");
        assert!(vs < ps, "{line}");
    }

    /// Task C32B: the row states each zero-stub class with its bounded reason,
    /// so "which read loses the transform" is answered by the census, and a
    /// user-data read a constants block holds is not counted.
    #[test]
    fn a_row_states_zero_stub_classes_and_reasons() {
        use victory_shader::emit::{ZeroStubClass, ZeroStubCounts};

        let mut facts = vertex_facts();
        if let Ok(stats) = &mut facts.stats {
            stats.zero_stub_reads = 6;
            stats.zero_stub_classes = ZeroStubCounts {
                user_data: 1,
                descriptor: 5,
                ..ZeroStubCounts::default()
            };
            stats.zero_stub_reasons = vec![
                (ZeroStubClass::UserData, "uncovered_dword", 1),
                (ZeroStubClass::Descriptor, "untracked", 5),
            ];
        }
        let line = census::render_translation_stats(3, &[facts], 2048);
        assert!(!line.contains('\n'), "one line: {line}");
        for field in [
            "zero=6",
            "zud=1:uncovered_dword",
            "zds=5:untracked",
            "ztm=0",
            "zct=0",
        ] {
            assert!(line.contains(field), "missing {field}: {line}");
        }

        // A program whose user-data dword a constants block holds reads it
        // through the translated block: no stub, and the row says so.
        let mut held = vertex_facts();
        if let Ok(stats) = &mut held.stats {
            stats.zero_stub_reads = 0;
            stats.zero_stub_classes = ZeroStubCounts::default();
            stats.zero_stub_reasons.clear();
        }
        let ok = census::render_translation_stats(4, &[held], 2048);
        assert!(ok.contains("zero=0"), "{ok}");
        assert!(
            !ok.contains("zud="),
            "a program with no zero stubs states no class row: {ok}"
        );
        assert!(
            victory_shader::emit::ZeroStubClass::UserData.name() == "user_data",
            "the class keeps its stable name"
        );
        println!(
            "zerostub verdict: classes=stated reasons=stated held_user_data=read zero_stub=0"
        );
    }


    /// Task C32: a row that does not fit the budget is counted, not truncated
    /// silently, and the line never grows past the budget it is given.
    #[test]
    fn rows_past_the_budget_are_counted_as_omitted() {
        let line = census::render_translation_stats(7, &[vertex_facts(), pixel_facts()], 300);
        assert!(line.len() <= 300, "{} bytes: {line}", line.len());
        assert!(line.contains("omitted=1"), "{line}");
        assert!(
            line.contains("stage=vs"),
            "the row that fits is kept: {line}"
        );
        assert!(
            !line.contains("stage=ps"),
            "the row that does not is out: {line}"
        );

        // A budget too small for either row still states the omission.
        let tiny = census::render_translation_stats(7, &[vertex_facts(), pixel_facts()], 12);
        assert!(tiny.len() <= 12, "{tiny}");
        assert!(tiny.contains("omitted=2"), "{tiny}");
    }

    /// Task C32: a stage whose words did not decode prints its named class, and
    /// its bind metadata, instead of counts.
    #[test]
    fn a_refused_stage_row_names_its_class() {
        let mut facts = vertex_facts();
        facts.stats = Err(victory_shader::emit::StatsUnavailable::Undecodable);
        let line =
            census::render_translation_stats(7, &[facts], census::MAX_TRANSLATION_STATS_BYTES);
        assert!(
            line.contains("stage=vs src=emit unavailable=undecodable"),
            "{line}"
        );
        assert!(!line.contains("inst="), "no fabricated census: {line}");
        assert!(line.contains("user_data_dwords=8"), "{line}");
    }

    /// Task C32: registration reads the rows from the artifact's own DXIL, and
    /// says nothing when no translation was recorded.
    #[test]
    fn the_ledger_answers_by_the_artifacts_own_dxil() {
        assert_eq!(census::translation_stats_line(7, &[]), None);
        assert_eq!(
            census::translation_stats_line(7, &[b"never translated"]),
            None,
            "no record, no row: never one invented from a payload"
        );

        let mut translated = victory_shader::emit::TranslatedShader {
            host: victory_shader::emit::HostShader {
                stage: victory_shader::HwStage::Vs,
                dxil: b"a DXIL artifact of this test's own".to_vec(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: vec![2],
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_srv_bytes: Vec::new(),
                memory: false,
                memory_writes: false,
                view_addresses: false,
                heap: false,
                heap_writes: false,
                view_marks: false,
            },
            position_row: None,
            table_reads: Vec::new(),
            source: victory_shader::emit::StatsSource::Emit,
            stats: Ok(victory_shader::emit::program_translation_stats(
                &[0xBF81_0000],
                "vs",
            )),
        };
        census::remember_translation(&translated);
        let line = census::translation_stats_line(7, &[&translated.host.dxil])
            .expect("the artifact's facts are remembered");
        assert!(line.contains("pipeline=7"), "{line}");
        assert!(line.contains("stage=vs src=emit"), "{line}");
        assert!(line.contains("root_cbvs=2"), "{line}");
        assert!(line.contains("user_data_dwords=0"), "{line}");

        // A later record of the same artifact replaces the earlier one.
        translated.stats = Err(victory_shader::emit::StatsUnavailable::Undecodable);
        census::remember_translation(&translated);
        let line =
            census::translation_stats_line(7, &[&translated.host.dxil]).expect("still remembered");
        assert!(line.contains("unavailable=undecodable"), "{line}");
    }

    /// Cycle 42: creation never waits on translation or registration, so a
    /// description that cannot translate still becomes a valid, non-null COM
    /// pipeline state. The refusal is a state on that object, not a null out.
    #[test]
    fn creation_hands_out_a_non_null_pso_for_an_untranslatable_description() {
        let bytes = [0xde, 0xad, 0xbe, 0xef, 0x00, 0x01, 0x02, 0x03];
        let compute_desc = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: bytes.as_ptr(),
                size: bytes.len(),
            },
        };
        let iid = PIPELINE_IIDS[0];
        let mut compute: This = std::ptr::null();
        assert_eq!(
            create_compute(std::ptr::null(), &compute_desc, &iid, &mut compute),
            S_OK,
            "c42failsafe verdict: compute creation must be S_OK even when translation fails"
        );
        assert!(
            !compute.is_null(),
            "c42failsafe verdict: compute creation must write a non-null object"
        );

        let graphics_desc = GraphicsHead {
            root: std::ptr::null(),
            stages: std::array::from_fn(|_| Bytecode {
                code: bytes.as_ptr(),
                size: bytes.len(),
            }),
        };
        let mut graphics: This = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &graphics_desc, &iid, &mut graphics),
            S_OK,
            "c42failsafe verdict: graphics creation must be S_OK even when translation fails"
        );
        assert!(
            !graphics.is_null(),
            "c42failsafe verdict: graphics creation must write a non-null object"
        );

        // The same holds for a stream: creation keeps the description, and a
        // stage that cannot translate is decided on first bind, never here.
        let mut stream = [0u8; 24];
        stream[0..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader
        stream[8..16].copy_from_slice(&(bytes.as_ptr() as usize).to_le_bytes());
        stream[16..24].copy_from_slice(&(bytes.len() as usize).to_le_bytes());
        let stream_desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut from_stream: This = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &stream_desc, &iid, &mut from_stream),
            S_OK,
            "c42failsafe verdict: stream creation must be S_OK even when translation fails"
        );
        assert!(
            !from_stream.is_null(),
            "c42failsafe verdict: stream creation must write a non-null object"
        );

        object::release_ref(compute);
        object::release_ref(graphics);
        object::release_ref(from_stream);
    }

    fn refused_census() -> u64 {
        crate::native_metal::pso::census().refused
    }

    fn refusal_bucket(kind: &str, class: &str) -> u64 {
        crate::native_metal::pso::census()
            .refusals
            .get(&(kind, class))
            .copied()
            .unwrap_or(0)
    }

    /// A refusal is stored on the object and counted in the PSO census exactly
    /// once; a repeated bind keeps the first refusal and counts nothing.
    #[test]
    fn a_refusal_is_stored_and_counted_exactly_once() {
        let bytes = [0u8; 4];
        let desc = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: bytes.as_ptr(),
                size: bytes.len(),
            },
        };
        let iid = PIPELINE_IIDS[0];
        let mut out: This = std::ptr::null();
        assert_eq!(create_compute(std::ptr::null(), &desc, &iid, &mut out), S_OK);
        assert!(!out.is_null());

        let before = refused_census();
        let translation_before = refusal_bucket("compute", "translation");
        let host_refused_before = refusal_bucket("compute", "host-refused");
        {
            let p = pipeline(out);
            let mut state = p.native.lock().unwrap_or_else(|e| e.into_inner());
            state.refuse(Refusal::new(
                crate::native_metal::pso::AttemptKind::Compute,
                crate::native_metal::pso::RefusalClass::Translation,
                "c42 test-only failing translation",
            ));
            assert!(
                state.is_refused(),
                "c42failsafe verdict: a refused PSO must be marked Refused"
            );
            let after = refused_census();
            assert_eq!(
                after,
                before + 1,
                "c42failsafe verdict: a refusal must increment pipeline_refused once"
            );

            // A repeated bind of the same PSO is not a second attempt.
            state.refuse(Refusal::new(
                crate::native_metal::pso::AttemptKind::Compute,
                crate::native_metal::pso::RefusalClass::HostRefused,
                "a different refusal",
            ));
            assert_eq!(
                refused_census(),
                after,
                "c42failsafe verdict: a repeated bind must not count the refusal again"
            );
            let kept = state.refusal().expect("the refusal is kept");
            assert_eq!(
                kept.class(),
                crate::native_metal::pso::RefusalClass::Translation,
                "c42failsafe verdict: the first refusal must be the one kept"
            );
        }
        assert_eq!(
            refusal_bucket("compute", "translation") - translation_before,
            1,
            "c42failsafe verdict: census bucket compute/translation must move by one"
        );
        assert_eq!(
            refusal_bucket("compute", "host-refused") - host_refused_before,
            0,
            "c42failsafe verdict: a repeated bind must not move a second bucket"
        );
        object::release_ref(out);
    }

    /// Negative control: a pipeline that registered is ready, never refused,
    /// and a later refusal attempt does not overwrite it or move the census.
    #[test]
    fn a_registered_pipeline_is_never_marked_refused() {
        let mut state = Registration::Unasked;
        state.register(NativePipeline {
            id: 0xC42_0007,
            user_data: Arc::from(Vec::new()),
            placeholder: false,
        });
        assert_eq!(
            state.ready().map(|pipeline| pipeline.id),
            Some(0xC42_0007),
            "c42failsafe verdict: a registered pipeline must be ready"
        );
        assert!(
            !state.is_refused(),
            "c42failsafe verdict: a registered pipeline must not be marked Refused"
        );

        let before = refused_census();
        state.refuse(Refusal::new(
            crate::native_metal::pso::AttemptKind::Compute,
            crate::native_metal::pso::RefusalClass::Translation,
            "must not replace a registration",
        ));
        assert_eq!(
            refused_census(),
            before,
            "c42failsafe verdict: a registration must not be counted as a refusal"
        );
        assert!(
            state.ready().is_some() && !state.is_refused(),
            "c42failsafe verdict: a registration must survive a later refusal"
        );
    }

    /// A placeholder registration is a successful bind (ready) while keeping
    /// the refusal that caused it: the refusal stays counted and dispatch code
    /// can still name why the title's program did not run.
    #[test]
    fn a_placeholder_registration_is_ready_and_keeps_its_refusal() {
        let before = refused_census();
        let mut state = Registration::Unasked;
        let refusal = Refusal::new(
            crate::native_metal::pso::AttemptKind::Compute,
            crate::native_metal::pso::RefusalClass::Translation,
            "the console lowering refused",
        );
        state.placeholder(
            NativePipeline {
                id: 0xC70_0007,
                user_data: Arc::from(Vec::new()),
                placeholder: true,
            },
            refusal,
        );
        let ready = state.ready().expect("the placeholder bind is ready");
        assert_eq!(ready.id, 0xC70_0007);
        assert!(ready.placeholder);
        assert!(!state.is_refused(), "the bind itself did not fail");
        assert_eq!(
            state.refusal().map(Refusal::class),
            Some(crate::native_metal::pso::RefusalClass::Translation),
            "the reason the title's program did not run is kept"
        );
        assert_eq!(
            refused_census(),
            before,
            "the registrant already counted the refusal"
        );
    }

    /// A refusal the registrant already counted is stored without a second
    /// census entry (the host registration records its own outcome).
    #[test]
    fn a_registrant_counted_refusal_is_never_counted_twice() {
        let before = refused_census();
        let mut state = Registration::Unasked;
        state.refuse_counted(Refusal::new(
            crate::native_metal::pso::AttemptKind::Graphics,
            crate::native_metal::pso::RefusalClass::HostTranslation,
            "the host already counted this refusal",
        ));
        assert!(
            state.is_refused(),
            "c42failsafe verdict: a counted refusal must still mark the PSO Refused"
        );
        assert_eq!(
            refused_census(),
            before,
            "c42failsafe verdict: an already-counted refusal must not increment pipeline_refused again"
        );
    }
}

#[cfg(all(test, windows))]
mod depth_bounds_test;
