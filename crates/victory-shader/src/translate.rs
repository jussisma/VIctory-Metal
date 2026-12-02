//! One translation, made once, beside the console resources it declares.
//!
//! [`with_used`] runs the stages `emit`'s own entry point
//! ([`crate::emit::translate_shader`]) runs — `prepare`'s parse, decode,
//! structurisation, resource tracking, I/O raising and the emitter — and
//! returns the program's used-resource list out of the same parse, so a caller
//! that needs both (the guest's shader cache, the native ARM64 host's
//! translation service) does not parse the container twice.
//!
//! It lives here, beside the translator, because two processes make the
//! translation: the Win64 guest (in-guest fallback,
//! `VICTORY_HOST_SHADER_TRANSLATE=0`) and the native ARM64 host
//! (`victory_metal::shader_translate`). Both call this one function, so
//! "host translation equals local translation" is the same code and the same
//! bytes, not two implementations held equal by a test.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::emit::{self, Options, TranslatedShader};
use crate::native::NativeProgram;
use crate::{Container, FourCC, HwStage, ShaderError, UsedResource};

/// Container parses and program decodes since the start of the process, so a
/// test can hold a translation to one of each (Cycle 59). Two relaxed counters
/// per cold translation cost nothing beside the translation itself.
static PARSES: AtomicU64 = AtomicU64::new(0);
static DECODES: AtomicU64 = AtomicU64::new(0);

/// Container parses and program decodes since the start of the process: a
/// translation does exactly one of each.
pub fn counts() -> (u64, u64) {
    (
        PARSES.load(Ordering::Relaxed),
        DECODES.load(Ordering::Relaxed),
    )
}

/// The stages ordered as one translation does them, with the used-resource
/// list the program's own metadata declares.
///
/// The stages are kept in step with `emit::translate_shader` by
/// `victory-gpu`'s `one_parse_and_one_decode_carry_the_used_resources`, which
/// holds both entry points equal on a translating and on a refusing container.
pub fn with_used(
    container: &[u8],
    options: Options,
) -> Result<(TranslatedShader, Vec<UsedResource>), ShaderError> {
    let c = parse_container(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = decode_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::As
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute, mesh or amplification program",
        })?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let (p, st) = crate::range::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = crate::io::raise(&p, &native)?;
    let st = st?;
    let translated = emit::emit_shader(&c, &native, &p, &st, &io, &res, options)?;
    Ok((translated, native.used))
}

fn parse_container(container: &[u8]) -> Result<Container<'_>, ShaderError> {
    PARSES.fetch_add(1, Ordering::Relaxed);
    Container::parse(container)
}

fn decode_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    DECODES.fetch_add(1, Ordering::Relaxed);
    crate::native::native_programs(part)
}
