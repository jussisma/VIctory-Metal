//! Host-side shader translation over the local IPC channel (Cycle 61).
//!
//! `victory-shader` is pure Rust with no Windows dependency, so the
//! console-container → DXIL translation it makes does not have to run in the
//! Win64 guest under Wine and Rosetta, where a cold translation pays a 10–15×
//! heap and instruction-translation penalty (Cycles 59 and 60: `c60-boot1`
//! spent 381.2 s on 5,059 cold translations). This module is the native ARM64
//! half: it decodes a translation request, runs
//! [`victory_shader::translate::with_used`] — the *same* function the guest's
//! in-guest fallback calls — and answers with the record
//! [`victory_shader::record`] defines, so the guest's shader cache entry
//! (`VSH3`) and its pipeline registration are byte-identical either way.
//!
//! # Frames
//!
//! | kind | direction | payload |
//! | ---: | --- | --- |
//! | 12 | guest to host | one [`encode_request`] frame |
//! | 130 | host to guest | one [`encode_reply`] frame |
//!
//! Both directions are bounded by [`MAX_SHADER_TRANSLATE_LEN`] (a console
//! container plus its translated module is far below it), and both use the
//! transport envelope of [`crate::ipc_host`]: one kind byte, a little-endian
//! `u32` length, then the payload.
//!
//! ## Request, magic `VSQ1`
//!
//! | offset | size | field |
//! | ---: | ---: | --- |
//! | 0 | 4 | magic `VSQ1` |
//! | 4 | 1 | version, `1` |
//! | 5 | 1 | operation: `0` standalone, `1` linked mesh/pixel |
//! | 6 | 2 | flags: bit 0 = a pixel container follows (operation 1) |
//! | 8 | 4 | translation options, one bit per [`Options`] field |
//! | 12 | 4 | translator build tag length (`victory_shader::SOURCE_HASH`) |
//! | 16 | T | the guest's build tag, ASCII |
//! | 16+T | 4 | first container length |
//! | 20+T | N | first container (the stage, or the mesh) |
//! | 20+T+N | 4 | second container length (operation 1; `0` = none) |
//! | 24+T+N | M | second container (the pixel shader) |
//!
//! The build tag is what makes "byte-identical" a checked property rather than
//! an assumption: `victory_shader::SOURCE_HASH` covers the translator's
//! sources, manifest and the lock file, so a host built from a different
//! revision refuses the request (`status 2`) and the guest translates locally
//! instead of caching an artifact a different translator made under this
//! translator's cache key.
//!
//! ## Reply, magic `VSR1`
//!
//! | offset | size | field |
//! | ---: | ---: | --- |
//! | 0 | 4 | magic `VSR1` |
//! | 4 | 1 | version, `1` |
//! | 5 | 1 | status: `0` ok, `1` refused by the translator, `2` bad request |
//! | 6 | 1 | operation, echoing the request |
//! | 7 | 1 | reserved, zero |
//! | 8 | … | body |
//!
//! A status `0` standalone body is `u32 used_len`, the used-resource list
//! ([`victory_shader::record::encode_used`]), then `u32 record_len` and the
//! translation's record. A status `0` linked body is `u32 mesh_len`, the mesh
//! record, then `u32 pixel_len` and the pixel record (`0` when the pair had
//! none). A status `1`/`2` body is `u32 reason_len` and the UTF-8 reason, which
//! is the translator's own bounded refusal text — a refusal crosses the channel
//! as the same cache entry the guest would have written locally.
//!
//! # Concurrency
//!
//! The transport serves one authenticated peer per connection, synchronously
//! ([`crate::ipc_host::IpcHost::serve_once`]), so a translation never shares a
//! mutex with a submission or a present: the guest opens
//! `victory_gpu::native_metal::client::SHADER_TRANSLATE_SOCKETS` dedicated
//! connections, each served on its own host thread, and
//! [`crate::ipc_host::IpcHost`] hands the kind 12 connection to this module's
//! own loop for the rest of its life.
//! Several shaders therefore translate at once on the ARM64 cores while the
//! render session keeps its own thread and its own connection.

use victory_shader::emit::{HostShader, Options};
use victory_shader::native::UsedResource;
use victory_shader::record;

/// Magic of a translation request payload.
pub const REQUEST_MAGIC: [u8; 4] = *b"VSQ1";
/// Magic of a translation reply payload.
pub const REPLY_MAGIC: [u8; 4] = *b"VSR1";
/// Version of both payloads. A host answers only the version it speaks.
pub const PAYLOAD_VERSION: u8 = 1;
/// Fixed length of a request's header, before the translator's build tag.
pub const REQUEST_HEADER_LEN: usize = 16;
/// Fixed length of a reply's header, before the body.
pub const REPLY_HEADER_LEN: usize = 8;
/// Operation: one container, one translated stage.
pub const OP_STANDALONE: u8 = 0;
/// Operation: a mesh shader and, optionally, the pixel shader that consumes its
/// outputs, re-lowered together under Metal's 32 KiB mesh-output budget.
pub const OP_LINKED: u8 = 1;
/// Request flag: a pixel container follows (operation [`OP_LINKED`]).
pub const FLAG_HAS_PIXEL: u16 = 1;
/// Reply status: the translation (and, for [`OP_LINKED`], both stages).
pub const STATUS_OK: u8 = 0;
/// Reply status: the translator refused, by name.
pub const STATUS_REFUSED: u8 = 1;
/// Reply status: the request payload was not a well-formed request.
pub const STATUS_BAD_REQUEST: u8 = 2;

/// The largest single console container a request may carry.
pub const MAX_CONTAINER_LEN: usize = 4 * 1024 * 1024;

/// Frame kind of one host-side shader translation (Cycle 61): a request frame
/// in, a [`KIND_SHADER_TRANSLATE_REPLY`] frame out.
///
/// Kind 11 already belongs to the title-memory map, so the translation channel
/// takes the next free kind.
pub const KIND_SHADER_TRANSLATE: u8 = 12;
/// Frame kind of a host-side shader-translation reply.
pub const KIND_SHADER_TRANSLATE_REPLY: u8 = 130;
/// Largest payload of a shader-translation frame, in either direction.
///
/// A console container plus its translated module is far below this; the bound
/// is generous because a mesh container carries the console ISA and the
/// translated `DXBC` it becomes travels back whole. It is still a bound, so a
/// hostile declared length is refused before any allocation.
pub const MAX_SHADER_TRANSLATE_LEN: usize = 8 * 1024 * 1024;

/// One translation request, decoded.
#[derive(Debug)]
pub enum Request<'a> {
    /// One stage's container and the options to translate it with.
    Standalone {
        container: &'a [u8],
        options: Options,
    },
    /// A mesh container, its optional pixel container, and the options.
    Linked {
        mesh: &'a [u8],
        pixel: Option<&'a [u8]>,
        options: Options,
    },
}

impl Request<'_> {
    /// Whether this is a linked pair request.
    pub fn operation(&self) -> u8 {
        match self {
            Self::Standalone { .. } => OP_STANDALONE,
            Self::Linked { .. } => OP_LINKED,
        }
    }
}

/// One translated stage from the host: the record's artifact beside the
/// console resources the same parse declared.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslatedStage {
    pub shader: victory_shader::emit::TranslatedShader,
    pub used: Vec<UsedResource>,
}

/// One translation reply, decoded.
#[derive(Debug)]
pub enum Reply {
    /// A standalone stage translated.
    Standalone(TranslatedStage),
    /// A linked mesh/pixel pair translated; `pixel` is `None` when the pair had
    /// no pixel shader.
    Linked {
        mesh: HostShader,
        pixel: Option<HostShader>,
    },
    /// The translator refused the container, for this reason (its own text).
    Refused(String),
}

/// The [`Options`] bits [`encode_request`] writes: one bit per field, in
/// declaration order.
fn option_bits(options: &Options) -> u32 {
    let fields = [
        options.view_marks,
        options.atomic_locks,
        options.atomic_lock_rounds,
        options.atomic_umax,
        options.bias_as_gradients,
        options.host_wave32,
        options.wave64_two_slot,
        options.narrow_waves,
        options.bvh_no_hit,
    ];
    fields
        .iter()
        .enumerate()
        .filter(|(_, on)| **on)
        .fold(0u32, |bits, (index, _)| bits | 1 << index)
}

/// [`option_bits`]'s inverse: `None` for a bit this version of the translator
/// does not know, never a guessed option.
fn options_from_bits(bits: u32) -> Option<Options> {
    const KNOWN: u32 = (1 << 9) - 1;
    if bits & !KNOWN != 0 {
        return None;
    }
    let on = |index: usize| bits & (1 << index) != 0;
    Some(Options {
        view_marks: on(0),
        atomic_locks: on(1),
        atomic_lock_rounds: on(2),
        atomic_umax: on(3),
        bias_as_gradients: on(4),
        host_wave32: on(5),
        wave64_two_slot: on(6),
        narrow_waves: on(7),
        bvh_no_hit: on(8),
    })
}

fn word(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn take_word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// One standalone translation request: the container and the options.
pub fn encode_standalone_request(
    container: &[u8],
    options: &Options,
) -> Result<Vec<u8>, &'static str> {
    Ok(encode_request(OP_STANDALONE, container, None, options)?)
}

/// One linked mesh/pixel translation request.
pub fn encode_linked_request(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    options: &Options,
) -> Result<Vec<u8>, &'static str> {
    match pixel {
        Some(pixel) => encode_request(OP_LINKED, mesh, Some(pixel), options),
        None => encode_request(OP_LINKED, mesh, None, options),
    }
}

fn encode_request(
    operation: u8,
    first: &[u8],
    second: Option<&[u8]>,
    options: &Options,
) -> Result<Vec<u8>, &'static str> {
    if first.is_empty() || first.len() > MAX_CONTAINER_LEN {
        return Err("the container length is outside the accepted range");
    }
    if second.is_some_and(|bytes| bytes.is_empty() || bytes.len() > MAX_CONTAINER_LEN) {
        return Err("the pixel container length is outside the accepted range");
    }
    // The translator build tag: the host refuses a request from a different
    // build rather than answer with an artifact this guest's cache key would
    // mislabel.
    let build = victory_shader::SOURCE_HASH.as_bytes();
    let mut out = Vec::with_capacity(
        REQUEST_HEADER_LEN + build.len() + first.len() + second.map_or(4, |b| 4 + b.len()),
    );
    out.extend_from_slice(&REQUEST_MAGIC);
    out.push(PAYLOAD_VERSION);
    out.push(operation);
    out.extend_from_slice(&u16::from(second.is_some()).to_le_bytes());
    word(&mut out, option_bits(options));
    word(&mut out, build.len() as u32);
    out.extend_from_slice(build);
    word(&mut out, first.len() as u32);
    out.extend_from_slice(first);
    if operation == OP_LINKED {
        word(&mut out, second.map_or(0, |bytes| bytes.len() as u32));
        if let Some(second) = second {
            out.extend_from_slice(second);
        }
    }
    Ok(out)
}

/// [`encode_request`]'s inverse: the request, or the reason the payload is not
/// one (which the host answers with [`STATUS_BAD_REQUEST`]).
pub fn decode_request(payload: &[u8]) -> Result<Request<'_>, &'static str> {
    if payload.len() < REQUEST_HEADER_LEN || payload[..4] != REQUEST_MAGIC {
        return Err("not a VSQ1 translation request");
    }
    if payload[4] != PAYLOAD_VERSION {
        return Err("unsupported translation request version");
    }
    let operation = payload[5];
    let flags = u16::from_le_bytes([payload[6], payload[7]]);
    if flags & !FLAG_HAS_PIXEL != 0 {
        return Err("unknown translation request flags");
    }
    let has_pixel = flags & FLAG_HAS_PIXEL != 0;
    let options = options_from_bits(take_word(payload, 8).ok_or("truncated options")?)
        .ok_or("unknown translation option bits")?;
    let build_len = take_word(payload, 12).ok_or("truncated translator build length")? as usize;
    let build_end = REQUEST_HEADER_LEN
        .checked_add(build_len)
        .ok_or("translator build length overflows")?;
    let build = payload
        .get(REQUEST_HEADER_LEN..build_end)
        .ok_or("truncated translator build tag")?;
    let first_len = take_word(payload, build_end).ok_or("truncated container length")? as usize;
    if first_len == 0 || first_len > MAX_CONTAINER_LEN {
        return Err("the container length is outside the accepted range");
    }
    let first_end = build_end
        .checked_add(4 + first_len)
        .ok_or("container length overflows")?;
    let first = payload
        .get(build_end + 4..first_end)
        .ok_or("truncated container")?;
    match operation {
        OP_STANDALONE => {
            if has_pixel {
                return Err("a standalone request carries no pixel container");
            }
            if build != victory_shader::SOURCE_HASH.as_bytes() {
                // Two translator builds would not necessarily produce the same
                // artifact, and the guest's cache key names one of them: refuse
                // the request so the guest translates with the translator it
                // was built from.
                return Err("the guest's translator build differs from the host's");
            }
            if payload.len() != first_end {
                return Err("trailing bytes after a standalone request");
            }
            Ok(Request::Standalone {
                container: first,
                options,
            })
        }
        OP_LINKED => {
            if build != victory_shader::SOURCE_HASH.as_bytes() {
                return Err("the guest's translator build differs from the host's");
            }
            let second_len =
                take_word(payload, first_end).ok_or("truncated pixel container length")? as usize;
            if second_len > MAX_CONTAINER_LEN {
                return Err("the pixel container length is outside the accepted range");
            }
            if has_pixel != (second_len != 0) {
                return Err("the pixel flag and the pixel container length disagree");
            }
            let second_end = first_end
                .checked_add(4 + second_len)
                .ok_or("container length overflows")?;
            if payload.len() != second_end {
                return Err("trailing bytes after a linked request");
            }
            let pixel = has_pixel.then(|| &payload[first_end + 4..second_end]);
            Ok(Request::Linked {
                mesh: first,
                pixel,
                options,
            })
        }
        _ => Err("unknown translation operation"),
    }
}

/// One reply header.
fn reply_header(out: &mut Vec<u8>, status: u8, operation: u8) {
    out.extend_from_slice(&REPLY_MAGIC);
    out.push(PAYLOAD_VERSION);
    out.push(status);
    out.push(operation);
    out.push(0);
}

fn blob(out: &mut Vec<u8>, bytes: &[u8]) {
    word(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

fn take_blob<'a>(bytes: &'a [u8], at: &mut usize) -> Option<&'a [u8]> {
    let len = take_word(bytes, *at)? as usize;
    let start = *at + 4;
    let end = start.checked_add(len)?;
    let blob = bytes.get(start..end)?;
    *at = end;
    Some(blob)
}

/// One refusal reply, with the translator's own reason text.
pub fn encode_refusal(reason: &str, operation: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(REPLY_HEADER_LEN + 4 + reason.len());
    reply_header(&mut out, STATUS_REFUSED, operation);
    blob(&mut out, reason.as_bytes());
    out
}

/// One bad-request reply, naming what the payload was not.
pub fn encode_bad_request(reason: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(REPLY_HEADER_LEN + 4 + reason.len());
    reply_header(&mut out, STATUS_BAD_REQUEST, 0);
    blob(&mut out, reason.as_bytes());
    out
}

/// The reply to a standalone translation: the record beside the used list.
pub fn encode_standalone_reply(stage: &TranslatedStage) -> Vec<u8> {
    let record = record::encode_shader(&stage.shader);
    let used = record::encode_used(&stage.used);
    let mut out = Vec::with_capacity(REPLY_HEADER_LEN + used.len() + record.len() + 8);
    reply_header(&mut out, STATUS_OK, OP_STANDALONE);
    blob(&mut out, &used);
    blob(&mut out, &record);
    out
}

/// The reply to a linked translation: the two stages' records.
pub fn encode_linked_reply(mesh: &HostShader, pixel: Option<&HostShader>) -> Vec<u8> {
    let mesh = record::encode_host(mesh);
    let pixel = pixel.map(record::encode_host);
    let mut out = Vec::with_capacity(
        REPLY_HEADER_LEN + mesh.len() + pixel.as_ref().map_or(8, |b| b.len() + 8),
    );
    reply_header(&mut out, STATUS_OK, OP_LINKED);
    blob(&mut out, &mesh);
    blob(&mut out, pixel.as_deref().unwrap_or_default());
    out
}

/// [`encode_reply`]'s inverse: the reply, or why the bytes are not one.
///
/// A refusal is a *reply*, not a decode error: the caller stores it as the
/// translation's own reason, so a host refusal and a local one are the same
/// cache entry.
pub fn decode_reply(payload: &[u8]) -> Result<Reply, String> {
    if payload.len() < REPLY_HEADER_LEN || payload[..4] != REPLY_MAGIC {
        return Err("not a VSR1 translation reply".to_string());
    }
    if payload[4] != PAYLOAD_VERSION {
        return Err("unsupported translation reply version".to_string());
    }
    let status = payload[5];
    let operation = payload[6];
    let mut at = REPLY_HEADER_LEN;
    let body = payload;
    match status {
        STATUS_REFUSED | STATUS_BAD_REQUEST => {
            let reason =
                take_blob(body, &mut at).ok_or_else(|| "truncated reply reason".to_string())?;
            if at != body.len() {
                return Err("trailing bytes after a reply reason".to_string());
            }
            let reason = std::str::from_utf8(reason)
                .map_err(|_| "the reply reason is not UTF-8".to_string())?;
            if status == STATUS_BAD_REQUEST {
                // A bad request is a protocol failure, not a translation
                // refusal: the guest falls back to a local translation instead
                // of caching a refusal the translator never stated. The host's
                // own text is kept, because it is what says which field was
                // wrong.
                return Err(format!("the host refused the request payload: {reason}"));
            }
            Ok(Reply::Refused(reason.to_string()))
        }
        STATUS_OK => match operation {
            OP_STANDALONE => {
                let used = take_blob(body, &mut at)
                    .ok_or_else(|| "truncated used-resource list".to_string())?;
                let used = record::decode_used(used)
                    .ok_or_else(|| "malformed used-resource list".to_string())?;
                let record = take_blob(body, &mut at)
                    .ok_or_else(|| "truncated translation record".to_string())?;
                if at != body.len() {
                    return Err("trailing bytes after a translation record".to_string());
                }
                match record::decode(record)
                    .ok_or_else(|| "malformed translation record".to_string())?
                {
                    Ok(shader) => Ok(Reply::Standalone(TranslatedStage { shader, used })),
                    // A host does not refuse with status 0; a record that
                    // carries a refusal is damage, not a translation.
                    Err(_) => Err("a successful reply carried a refusal record".to_string()),
                }
            }
            OP_LINKED => {
                let mesh =
                    take_blob(body, &mut at).ok_or_else(|| "truncated mesh record".to_string())?;
                let pixel =
                    take_blob(body, &mut at).ok_or_else(|| "truncated pixel record".to_string())?;
                if at != body.len() {
                    return Err("trailing bytes after a linked reply".to_string());
                }
                let stage = |bytes: &[u8]| -> Result<HostShader, &'static str> {
                    record::decode_host(bytes).ok_or("malformed stage record")
                };
                let mesh = stage(mesh)?;
                let pixel = if pixel.is_empty() {
                    None
                } else {
                    Some(stage(pixel)?)
                };
                Ok(Reply::Linked { mesh, pixel })
            }
            _ => Err("unknown reply operation".to_string()),
        },
        _ => Err("unknown reply status".to_string()),
    }
}

/// The reply to one request payload: the translation, or the named refusal.
///
/// This is the whole host-side translation service: the guest's container
/// bytes in, the record and used-resource list out. It touches no device, no
/// window and no session state, so it is equally usable from a session thread
/// and from a test.
pub fn handle_request(payload: &[u8]) -> Vec<u8> {
    let request = match decode_request(payload) {
        Ok(request) => request,
        Err(reason) => return encode_bad_request(reason),
    };
    match request {
        Request::Standalone { container, options } => {
            match victory_shader::translate::with_used(container, options) {
                Ok((shader, used)) => encode_standalone_reply(&TranslatedStage { shader, used }),
                Err(error) => encode_refusal(&error.to_string(), OP_STANDALONE),
            }
        }
        Request::Linked {
            mesh,
            pixel,
            options,
        } => match victory_shader::emit::translate_linked(mesh, pixel, options) {
            Ok((mesh, pixel)) => encode_linked_reply(&mesh, pixel.as_ref()),
            Err(error) => encode_refusal(&error.to_string(), OP_LINKED),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Options {
        Options {
            view_marks: true,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: true,
            host_wave32: true,
            wave64_two_slot: false,
            narrow_waves: true,
            bvh_no_hit: false,
        }
    }

    /// The options survive the wire exactly: a host must translate with the
    /// options the guest chose, or the artifacts differ.
    #[test]
    fn request_options_round_trip() {
        let container = b"DXBC a console container".to_vec();
        let payload = encode_standalone_request(&container, &options()).expect("encodes");
        match decode_request(&payload).expect("decodes") {
            Request::Standalone {
                container: got,
                options: got_options,
            } => {
                assert_eq!(got, container);
                assert_eq!(got_options, options());
            }
            other => panic!("expected a standalone request, got {other:?}"),
        }
        // An unknown option bit is refused, never guessed as off.
        let mut unknown = payload.clone();
        unknown[8..12].copy_from_slice(&(1u32 << 31).to_le_bytes());
        assert!(decode_request(&unknown).is_err());
    }

    /// A linked request carries both containers, and a pair without a pixel
    /// shader is stated, not inferred.
    #[test]
    fn linked_requests_carry_both_containers() {
        let mesh = b"DXBC mesh".to_vec();
        let pixel = b"DXBC pixel".to_vec();
        let payload = encode_linked_request(&mesh, Some(&pixel), &options()).expect("encodes");
        match decode_request(&payload).expect("decodes") {
            Request::Linked {
                mesh: got_mesh,
                pixel: Some(got_pixel),
                ..
            } => {
                assert_eq!(got_mesh, mesh);
                assert_eq!(got_pixel, pixel);
            }
            other => panic!("expected a linked request, got {other:?}"),
        }
        let alone = encode_linked_request(&mesh, None, &options()).expect("encodes");
        match decode_request(&alone).expect("decodes") {
            Request::Linked { pixel: None, .. } => {}
            other => panic!("expected a linked request without a pixel, got {other:?}"),
        }
        // A flag and a length that disagree are a malformed request.
        let mut broken = alone.clone();
        broken[6..8].copy_from_slice(&FLAG_HAS_PIXEL.to_le_bytes());
        assert!(decode_request(&broken).is_err());
    }

    /// A request from a translator of a different build is refused: two builds
    /// need not produce the same artifact, and the guest's cache key names the
    /// one it was built from.
    #[test]
    fn a_request_from_another_translator_build_is_refused() {
        let container = b"DXBC a console container".to_vec();
        let payload = encode_standalone_request(&container, &options()).expect("encodes");
        // The build tag sits right after the 16-byte header.
        let mut foreign = payload.clone();
        foreign[16..16 + victory_shader::SOURCE_HASH.len()].copy_from_slice(b"0000000000000000");
        let reply = handle_request(&foreign);
        assert_eq!(reply[5], STATUS_BAD_REQUEST);
        assert!(
            decode_reply(&reply).is_err(),
            "a build mismatch is no refusal"
        );
        // The untampered request still decodes.
        assert!(decode_request(&payload).is_ok());
    }

    /// A payload that is not a request is answered as one, by name, and never
    /// translated: the host does not guess a container out of stray bytes.
    #[test]
    fn a_malformed_request_is_refused_by_name() {
        for payload in [
            b"".to_vec(),
            b"VSQ1".to_vec(),
            b"NOPE and then some padding bytes".to_vec(),
            encode_bad_request("x"),
        ] {
            let reply = handle_request(&payload);
            assert_eq!(reply[5], STATUS_BAD_REQUEST, "{payload:?}");
            match decode_reply(&reply) {
                // A bad request is a transport-level refusal: the guest falls
                // back to a local translation instead of caching a refusal.
                Err(_) => {}
                other => panic!("expected a malformed-request reply, got {other:?}"),
            }
        }
    }

    /// A container that does not translate crosses the channel as the
    /// translator's own refusal text, which is the text the guest would have
    /// cached locally.
    #[test]
    fn a_refusal_travels_as_the_translators_own_text() {
        let container = b"DXBC but no program in here".to_vec();
        let payload = encode_standalone_request(&container, &options()).expect("encodes");
        let reply = handle_request(&payload);
        assert_eq!(reply[5], STATUS_REFUSED);
        let Reply::Refused(reason) = decode_reply(&reply).expect("decodes") else {
            panic!("expected a refusal");
        };
        let local = victory_shader::translate::with_used(&container, options())
            .expect_err("the same container refuses locally");
        assert_eq!(reason, local.to_string(), "the same refusal text");
        assert!(
            reason.starts_with("GFX10 code at 0x") || reason.contains("DXBC"),
            "{reason}"
        );
    }

    /// A translation's reply is the record of the same translation, and the
    /// used list beside it: the bytes a guest decodes into its cache entry.
    #[test]
    fn a_reply_decodes_to_the_translation_it_was_encoded_from() {
        let used = vec![UsedResource {
            kind: victory_shader::native::ResourceType::Cbv,
            root: victory_shader::native::RootType::Constants,
            table_offset_dwords: 0,
            lower_bound: 2,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 1,
        }];
        let shader = victory_shader::emit::TranslatedShader {
            host: HostShader {
                stage: victory_shader::native::HwStage::Vs,
                dxil: b"DXBC the module".to_vec(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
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
            source: victory_shader::emit::StatsSource::Emit,
            stats: Err(victory_shader::emit::StatsUnavailable::NoProgram),
            table_reads: vec![(0, 0)],
        };
        let reply = encode_standalone_reply(&TranslatedStage {
            shader: shader.clone(),
            used: used.clone(),
        });
        match decode_reply(&reply).expect("decodes") {
            Reply::Standalone(stage) => {
                assert_eq!(stage.shader, shader);
                assert_eq!(stage.used, used);
            }
            other => panic!("expected a translated stage, got {other:?}"),
        }
    }
}
