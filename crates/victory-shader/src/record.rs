//! The record one translation is written as: the host shader, the clip
//! position's provenance, the translation's numbers and the table entries the
//! program reads.
//!
//! One encoding serves every consumer of a translation: the guest's shader
//! cache entry (`victory_gpu::shader_cache`, `VSH3`) and the reply a native
//! ARM64 host sends back to the guest over the local IPC channel
//! (`victory_metal::shader_translate`). Both encode and decode with this
//! module, so a translation made on the host and one made in the guest are the
//! same bytes: `HostShader`'s fields are destructured by name below, which
//! makes a field added to the artifact a compile error here rather than a
//! silently dropped value on one side of the channel.
//!
//! Every field a published row states travels, so a decoded record states the
//! row the translation did. A refusal is its reason's text, so a host refusal
//! and a guest refusal are the same entry.
//!
//! The used-resource list (the console resources the program declares, which
//! the pipeline's bind metadata needs) is not part of a cache entry's key, so
//! it travels beside the record in its own fixed-width list ([`encode_used`],
//! [`decode_used`]).

use crate::emit::{
    HostShader, PositionRow, PositionSource, StaticSampler, StatsSource, StatsUnavailable,
    TranslatedShader, TranslationStats, UserData, ZeroStubClass, ZeroStubCounts,
};
use crate::native::{HwStage, ResourceType, RootType, UsedResource};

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

/// Little-endian words and length-prefixed lists; a refusal is its reason's
/// text. The entry a shader cache writes (version 5, with the zero-stub class
/// section) and the record a host translation sends back.
pub fn encode(translation: Result<&TranslatedShader, &str>) -> Vec<u8> {
    encode_record(translation, true)
}

/// [`encode`] of one translated artifact.
pub fn encode_shader(shader: &TranslatedShader) -> Vec<u8> {
    encode_record(Ok(shader), true)
}

/// [`encode`] of one bare host shader: the record of a stage a linked
/// translation produced, which has no clip row, no statistics and no table
/// list of its own (the standalone translation's cover it).
pub fn encode_host(shader: &HostShader) -> Vec<u8> {
    encode_record(
        Ok(&TranslatedShader {
            host: shader.clone(),
            position_row: None,
            source: StatsSource::Emit,
            stats: Err(StatsUnavailable::TranslationFailed),
            table_reads: Vec::new(),
        }),
        true,
    )
}

/// [`encode_host`]'s inverse: `None` for bytes that are not a record of a
/// translation carrying this record's host shader.
pub fn decode_host(bytes: &[u8]) -> Option<HostShader> {
    match decode(bytes)? {
        Ok(shader) => Some(shader.host),
        Err(_) => None,
    }
}

/// [`encode`] of a refusal: the reason's own text, which is what a cache entry
/// for a container that does not translate holds.
pub fn encode_refusal(reason: &str) -> Vec<u8> {
    encode_record(Err(reason), true)
}

/// The program's used resources: `count u32` then, per resource, eight words
/// (`kind`, `root`, `table_offset_dwords`, `lower_bound`, `stride`, `dwords`,
/// `user_data`, `slot`). The list travels beside a record, not inside one: it
/// is not part of what a cache entry is keyed on.
pub fn encode_used(used: &[UsedResource]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 8 * 4 * used.len());
    out.extend((used.len() as u32).to_le_bytes());
    for resource in used {
        for word in [
            resource_kind_code(resource.kind),
            root_code(resource.root),
            resource.table_offset_dwords,
            resource.lower_bound,
            resource.stride,
            u32::from(resource.dwords),
            u32::from(resource.user_data),
            u32::from(resource.slot),
        ] {
            out.extend(word.to_le_bytes());
        }
    }
    out
}

/// [`encode_used`]: `None` for a list that is truncated or names a kind or root
/// this translator does not know, never a guessed resource.
pub fn decode_used(bytes: &[u8]) -> Option<Vec<UsedResource>> {
    const ENTRY_LEN: usize = 8 * 4;
    let count = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
    let (list, rest) = bytes[4..].split_at_checked(count.checked_mul(ENTRY_LEN)?)?;
    if !rest.is_empty() {
        return None;
    }
    let mut used = Vec::with_capacity(count.min(1024));
    for entry in list.chunks_exact(ENTRY_LEN) {
        let word = |at: usize| u32::from_le_bytes(entry[at * 4..at * 4 + 4].try_into().unwrap());
        used.push(UsedResource {
            kind: resource_kind(word(0))?,
            root: root_type(word(1)),
            table_offset_dwords: word(2),
            lower_bound: word(3),
            stride: word(4),
            dwords: u8::try_from(word(5)).ok()?,
            user_data: u8::try_from(word(6)).ok()?,
            slot: u8::try_from(word(7)).ok()?,
        });
    }
    Some(used)
}

/// The [`ResourceType`] codes [`encode_used`] writes: the three named kinds,
/// then `6 + n` for `Other(n)` — the same shape [`root_code`] uses.
fn resource_kind_code(kind: ResourceType) -> u32 {
    match kind {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(x) => 6 + u32::from(x),
    }
}

fn resource_kind(code: u32) -> Option<ResourceType> {
    Some(match code {
        0 => ResourceType::Srv,
        1 => ResourceType::Sampler,
        2 => ResourceType::Cbv,
        3 => ResourceType::Uav,
        x => ResourceType::Other(u8::try_from(x.checked_sub(6)?).ok()?),
    })
}

/// The record [`encode`] writes. `classes` selects the trailing zero-stub
/// class section: an entry written before task C37 has none and decodes with
/// its total and no class.
pub fn encode_record(translation: Result<&TranslatedShader, &str>, classes: bool) -> Vec<u8> {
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

/// [`encode`]'s inverse: `None` for bytes that are not a record of this
/// encoding (or are damaged), the translation or its named refusal otherwise.
pub fn decode(bytes: &[u8]) -> Option<Result<TranslatedShader, String>> {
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
                    let class = *ZERO_STUB_CLASSES.get(usize::from(*r.take(1)?.first()?))?;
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
    use crate::emit::{StaticSampler, ZeroStubCounts};

    fn shader() -> TranslatedShader {
        TranslatedShader {
            host: HostShader {
                stage: HwStage::Ps,
                dxil: b"DXBC the translated module".to_vec(),
                user_data: vec![
                    UserData {
                        index: 8,
                        slot: 1,
                        root: RootType::Table,
                        dword: 0,
                    },
                    UserData {
                        index: 12,
                        slot: 3,
                        root: RootType::Descriptor,
                        dword: 4,
                    },
                ],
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
                memory_writes: false,
                view_addresses: true,
                heap: false,
                heap_writes: true,
                view_marks: false,
            },
            position_row: Some(PositionRow {
                sources: [PositionSource::Program; 4],
                fill_one: 0,
                reads_vertex_id: true,
                reads_stage_in: false,
            }),
            source: StatsSource::Emit,
            stats: Ok(TranslationStats {
                stage: Some("ps"),
                instruction_count: 9,
                unimplemented_op_count: 0,
                unimplemented_mnemonics: Vec::new(),
                zero_stub_reads: 2,
                exp_pos0_count: 1,
                exp_pos0_compr: true,
                exp_pos0_en_mask: 0xf,
                exp_pos0_done: true,
                exp_mrt0_count: 0,
                exp_mrt0_compr: false,
                exp_mrt0_en_mask: 0,
                reads_texture_count: 3,
                reads_interp_count: 2,
                reads_smem_count: 1,
                vertex_id_vgpr: Some(4),
                instance_id_vgpr: None,
                reads_sgpr_mask: 0x3,
                clip_eval: None,
                clip_eval_blocker: Some("no clip position".to_string()),
                zero_stub_classes: ZeroStubCounts::default(),
                zero_stub_reasons: Vec::new(),
            }),
            table_reads: vec![(0, 0), (0, 8), (3, 16)],
        }
    }

    /// The record a translation is written as reads back as the same
    /// translation: every field a row or a bind states survives, which is what
    /// a host translation sent over the channel and a guest translation made
    /// locally must agree on.
    #[test]
    fn a_record_reads_back_as_the_translation_it_was_written_from() {
        let shader = shader();
        let bytes = encode_shader(&shader);
        let decoded = decode(&bytes)
            .expect("a record of this encoding")
            .expect("the record is a translation");
        assert_eq!(decoded, shader);
        assert_eq!(
            encode_shader(&decoded),
            bytes,
            "re-encoding is the same bytes"
        );
    }

    /// A refusal is its reason's text, so a host refusal and a guest refusal
    /// are the same cache entry.
    #[test]
    fn a_refusal_reads_back_as_its_reason() {
        let reason = "GFX10 code at 0x8: v_nop is not supported";
        let bytes = encode_refusal(reason);
        assert_eq!(decode(&bytes), Some(Err(reason.to_string())));
        assert_eq!(decode(&bytes[..4]), Some(Err(String::new())));
    }

    /// The used-resource list travels beside the record and reads back exactly:
    /// the kinds, roots and offsets the bind metadata needs.
    #[test]
    fn a_used_list_reads_back_exactly() {
        let used = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 12,
                dwords: 4,
                user_data: 8,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Other(3),
                root: RootType::Other(9),
                table_offset_dwords: 8,
                lower_bound: 4,
                stride: 32,
                dwords: 8,
                user_data: 12,
                slot: 2,
            },
        ];
        let bytes = encode_used(&used);
        assert_eq!(decode_used(&bytes), Some(used));
        // A truncated list, a trailing byte and an unknown kind are refusals.
        assert_eq!(decode_used(&bytes[..bytes.len() - 1]), None);
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(decode_used(&trailing), None);
        let mut unknown = bytes.clone();
        unknown[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(decode_used(&unknown), None);
    }

    /// A damaged record is refused rather than read as a different
    /// translation: one edited byte can never name another stage's bytes.
    #[test]
    fn a_damaged_record_is_refused() {
        let bytes = encode_shader(&shader());
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None, "truncated");
        let mut wrong_magic = bytes.clone();
        wrong_magic[..4].copy_from_slice(b"VSH2");
        assert_eq!(decode(&wrong_magic), None, "not this magic");
    }
}
