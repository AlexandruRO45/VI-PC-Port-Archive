//! Device methods 0x1c0, 0x1c8, 0x210 and 0x218: the console's pipeline
//! state serializers and deserializers.
//!
//! Serialization is not implemented: a title is never handed more state
//! than it gave us, so both serializers answer `E_ACCESSDENIED` instead of
//! manufacturing a format a retail runtime would then have to accept.
//! Deserialization is the useful direction. Compute state is the driver's
//! FSPX payload without its container; the payload is rebuilt here and put
//! in the ordinary shader container, so the normal translation and cache
//! path sees the same bytes as any other compute shader. Graphics state is
//! a fixed-function driver format whose blobs are kept verbatim until that
//! format is decoded; such a pipeline is deliberately lazy and drops draws
//! rather than guessing render state.
//!
//! The descriptions below are ABI input, not Rust references into trusted
//! memory. Every pair is therefore range-checked before it is copied. A
//! pair of size zero means "absent" even when its pointer is not null.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use super::{PIPELINE_IIDS, digest, shader};
use crate::object::{
    self, E_ACCESSDENIED, E_INVALIDARG, E_NOINTERFACE, E_POINTER, HRESULT, Iid, S_OK, This,
};
use victory_shader::{Container, FourCC};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;
#[cfg(windows)]
use windows::core::PCSTR;

/// The largest pair accepted. One pipeline's state is a handful of small
/// blobs; this bound is only a guard against a corrupt size making the copy
/// consume unbounded memory.
const MAX_PAIR_SIZE: u64 = 16 << 20;

/// A pointer/size pair in a serialized description.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Pair {
    data: *const u8,
    size: u64,
}

/// Device method 0x218's compute description: root signature, then the
/// dispatch state, opaque driver state, shader code and shader records.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputeDesc {
    root: This,
    kind0: Pair,
    kind1: Pair,
    kind6: Pair,
    kind7: Pair,
}

/// One serialized shader stage of a graphics pipeline: machine code and the
/// records that describe how it is bound.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct StageDesc {
    code: Pair,
    records: Pair,
}

/// Device method 0x1c8's graphics description: root signature, two fixed
/// function state blobs, then seven shader-stage blocks.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphicsDesc {
    root: This,
    state_a: Pair,
    state_b: Pair,
    stages: [StageDesc; 7],
}

const _: () = assert!(size_of::<Pair>() == 0x10);
const _: () = assert!(size_of::<ComputeDesc>() == 0x48);
const _: () = assert!(size_of::<StageDesc>() == 0x20);
const _: () = assert!(size_of::<GraphicsDesc>() == 0x108);
const _: () = assert!(std::mem::offset_of!(ComputeDesc, kind6) == 0x28);
const _: () = assert!(std::mem::offset_of!(GraphicsDesc, stages) == 0x28);

/// Copies `pair`, applying the ABI's absence and malformed-pair rules.
fn copied(pair: Pair) -> Result<Option<Vec<u8>>, ()> {
    if pair.size == 0 {
        return Ok(None);
    }
    if pair.data.is_null() || pair.size > MAX_PAIR_SIZE {
        return Err(());
    }
    let size = usize::try_from(pair.size).map_err(|_| ())?;
    // SAFETY: the caller passes a description whose non-null pair pointers
    // name `size` readable bytes, as the console ABI requires. The size is
    // capped above before the copy.
    Ok(Some(
        unsafe { std::slice::from_raw_parts(pair.data, size) }.to_vec(),
    ))
}

/// Logs one rejected deserialization with the shape every failure below shares.
macro_rules! rejection {
    ($pipeline:expr, $validator:expr, $reason:expr, $hresult:expr $(, $($fields:tt)*)?) => {
        tracing::debug!(
            pipeline = $pipeline,
            validator = $validator,
            reason = $reason,
            hresult = format_args!("{:#010x}", $hresult as u32),
            $($($fields)*)?
            "pipeline state deserialization rejected"
        );
    };
}

fn bad_pair_reason(pair: Pair) -> &'static str {
    match (pair.data.is_null(), pair.size > MAX_PAIR_SIZE) {
        (true, true) => "null data pointer and size over cap",
        (true, false) => "null data pointer",
        (false, true) => "size over cap",
        (false, false) => "size does not fit usize",
    }
}

fn log_bad_pair(pipeline: &'static str, pair_name: &str, pair: Pair) {
    rejection!(
        pipeline,
        "pair copy",
        bad_pair_reason(pair),
        E_INVALIDARG,
        pair = pair_name,
        size = pair.size,
        max_size = MAX_PAIR_SIZE,
        data_null = pair.data.is_null(),
    );
}

fn copy_logged(pipeline: &'static str, pair_name: &str, pair: Pair) -> Result<Option<Vec<u8>>, ()> {
    let copied = copied(pair);
    if copied.is_err() {
        log_bad_pair(pipeline, pair_name, pair);
    }
    copied
}

fn copy_stage_logged(
    pipeline: &'static str,
    index: usize,
    pair_name: &str,
    pair: Pair,
) -> Result<Option<Vec<u8>>, ()> {
    let copied = copied(pair);
    if copied.is_err() {
        log_bad_pair(pipeline, &format!("stage{index}.{pair_name}"), pair);
    }
    copied
}

fn required(pipeline: &'static str, pair_name: &str, copied: Option<Vec<u8>>) -> Option<Vec<u8>> {
    if copied.is_none() {
        rejection!(
            pipeline,
            "required pair",
            "absent (size zero)",
            E_INVALIDARG,
            pair = pair_name,
            size = 0,
        );
    }
    copied
}

/// Validates the output argument and interface before reading a
/// description. COM requires the output to be nulled on every failure that
/// gets far enough to have an output at all.
fn prepare_output(pipeline: &'static str, iid: *const Iid, out: *mut This) -> HRESULT {
    if out.is_null() {
        rejection!(pipeline, "output", "null output pointer", E_POINTER);
        return E_POINTER;
    }
    // SAFETY: the caller passes a writable output location.
    unsafe { out.write(std::ptr::null()) };
    if iid.is_null() {
        rejection!(pipeline, "interface", "null interface id", E_POINTER);
        E_POINTER
    } else if object::is(iid, &PIPELINE_IIDS) {
        S_OK
    } else {
        // SAFETY: checked non-null above; the caller passes an interface id.
        let iid = unsafe { &*iid };
        rejection!(
            pipeline,
            "interface",
            "unsupported interface",
            E_NOINTERFACE,
            iid = %object::guid_text(iid),
        );
        E_NOINTERFACE
    }
}

struct ComputeParts {
    state: Vec<u8>,
    opaque: Option<Vec<u8>>,
    code: Vec<u8>,
    records: Option<Vec<u8>>,
}

fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

/// The state of a serialized compute pipeline, or `None` when its
/// description is structurally inconsistent. Shader translation itself
/// remains lazy, just as it is for pipelines created the ordinary way.
fn read_compute(desc: *const ComputeDesc) -> Option<ComputeParts> {
    // SAFETY: the caller passes the console description or null.
    let desc = match unsafe { desc.as_ref() } {
        Some(desc) => desc,
        None => {
            rejection!("compute", "description", "null pointer", E_INVALIDARG);
            return None;
        }
    };
    let state = required(
        "compute",
        "kind0",
        copy_logged("compute", "kind0", desc.kind0).ok()?,
    )?;
    let opaque = copy_logged("compute", "kind1", desc.kind1).ok()?;
    let code = required(
        "compute",
        "kind6",
        copy_logged("compute", "kind6", desc.kind6).ok()?,
    )?;
    let records = copy_logged("compute", "kind7", desc.kind7).ok()?;
    // The dispatch packet's seven words are the only part of kind 0 the
    // translator consumes. Machine code is dword machine code, and a record
    // blob has the 0x18-byte FSPX metadata header before its records.
    if state.len() < 0x1c {
        rejection!(
            "compute",
            "kind0 length",
            "shorter than the seven-word dispatch packet",
            E_INVALIDARG,
            kind0_size = state.len(),
            kind0_hash = %hash(&state),
        );
        return None;
    }
    if code.len() % 4 != 0 {
        rejection!(
            "compute",
            "kind6 alignment",
            "size is not dword-aligned",
            E_INVALIDARG,
            kind6_size = code.len(),
            kind6_hash = %hash(&code),
        );
        return None;
    }
    if let Some(records) = &records {
        if records.len() < 0x18 {
            rejection!(
                "compute",
                "kind7 header",
                "shorter than the FSPX metadata header",
                E_INVALIDARG,
                kind7_size = records.len(),
                kind7_hash = %hash(records),
            );
            return None;
        }
        // FSPX names the code length in dwords. A mismatch cannot become a
        // valid shader payload, so this is a corrupt description rather
        // than merely a shader the host may refuse later.
        let record_code_dwords = le32(records, 8) as usize;
        if record_code_dwords != code.len() / 4 {
            rejection!(
                "compute",
                "kind7 code length",
                "record code length differs from kind6",
                E_INVALIDARG,
                record_code_dwords,
                kind6_size = code.len(),
                kind6_hash = %hash(&code),
                kind7_size = records.len(),
                kind7_hash = %hash(records),
            );
            return None;
        }
    }
    Some(ComputeParts {
        state,
        opaque,
        code,
        records,
    })
}

fn align16(at: usize) -> usize {
    (at + 15) & !15
}

fn put32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Rebuilds the FSPX payload whose parts a serialized compute description
/// carries separately: a 16-byte header, a 16-byte directory entry per
/// kind, then each blob 16-byte aligned.
fn fspx_payload(parts: &ComputeParts) -> Vec<u8> {
    let mut pieces: Vec<(u32, &[u8])> = vec![(0, &parts.state), (6, &parts.code)];
    if let Some(opaque) = &parts.opaque {
        pieces.insert(1, (1, opaque));
    }
    if let Some(records) = &parts.records {
        pieces.push((7, records));
    }

    let directory = 16 + 16 * pieces.len();
    let mut entries = Vec::with_capacity(pieces.len());
    let mut at = align16(directory);
    for (kind, bytes) in &pieces {
        entries.push((*kind, at, bytes.len()));
        at = align16(at + bytes.len());
    }

    let mut out = vec![0; at];
    out[..4].copy_from_slice(b"FSPX");
    put32(&mut out, 4, 1);
    put32(&mut out, 8, pieces.len() as u32);
    put32(&mut out, 12, at as u32);
    for (index, ((kind, at, size), (_, bytes))) in entries.iter().zip(&pieces).enumerate() {
        let entry = 16 + 16 * index;
        put32(&mut out, entry, *kind);
        put32(&mut out, entry + 4, *at as u32);
        put32(&mut out, entry + 8, *size as u32);
        out[*at..*at + bytes.len()].copy_from_slice(bytes);
    }
    out
}

/// Wraps one payload in the smallest standard shader container. The rest
/// of the emulator already knows how to translate and cache this form.
fn accc_container(payload: &[u8]) -> Vec<u8> {
    let parts_at = 0x20 + 4;
    let payload_at = parts_at + 8;
    let total = payload_at + 8 + payload.len();
    let mut out = vec![0; total];
    out[..4].copy_from_slice(b"DXBC");
    // Bytes 4..20 are the container's optional digest. It is not checked
    // for DXIL/ACCC input here and stays zero.
    put32(&mut out, 20, 1); // container version 1.0 (two little-endian u16s)
    put32(&mut out, 24, total as u32);
    put32(&mut out, 28, 1);
    put32(&mut out, 32, payload_at as u32);
    out[payload_at..payload_at + 4].copy_from_slice(b"ACCC");
    put32(&mut out, payload_at + 4, payload.len() as u32);
    out[payload_at + 8..].copy_from_slice(payload);
    out
}

fn hash(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_owned()
}

fn pair_len_hash(pair: Option<&[u8]>) -> (usize, String) {
    pair.map_or((0, "-".to_owned()), |bytes| (bytes.len(), hash(bytes)))
}

/// Device methods 0x1c0 and 0x210. Producing a console serialization needs
/// the driver-private fixed-function format; returning access denied is the
/// documented console behaviour for an unsupported privileged operation.
pub(crate) extern "system" fn serialize_denied(_: This, _: usize, _: usize, _: usize) -> HRESULT {
    E_ACCESSDENIED
}

fn trace_compute_entry(desc: *const ComputeDesc) {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    // SAFETY: null is checked by `as_ref`; a non-null description names
    // readable memory under the console ABI. Only scalar pair sizes are read.
    match unsafe { desc.as_ref() } {
        Some(desc) => tracing::trace!(
            pipeline = "compute",
            desc_null = false,
            kind0_size = desc.kind0.size,
            kind1_size = desc.kind1.size,
            kind6_size = desc.kind6.size,
            kind7_size = desc.kind7.size,
            "pipeline state deserialization entry"
        ),
        None => tracing::trace!(
            pipeline = "compute",
            desc_null = true,
            "pipeline state deserialization entry"
        ),
    }
}

/// Device method 0x218: deserializes a compute pipeline.
pub(crate) extern "system" fn compute(
    _: This,
    desc: *const ComputeDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    trace_compute_entry(desc);
    let valid = prepare_output("compute", iid, out);
    if valid != S_OK {
        return valid;
    }
    let Some(parts) = read_compute(desc) else {
        return E_INVALIDARG;
    };
    let payload = fspx_payload(&parts);
    let container = accc_container(&payload);
    let (kind0_size, kind0_hash) = pair_len_hash(Some(parts.state.as_slice()));
    let (kind1_size, kind1_hash) = pair_len_hash(parts.opaque.as_deref());
    let (kind6_size, kind6_hash) = pair_len_hash(Some(parts.code.as_slice()));
    let (kind7_size, kind7_hash) = pair_len_hash(parts.records.as_deref());
    tracing::debug!(
        kind0_size,
        kind0_hash = %kind0_hash,
        kind1_size,
        kind1_hash = %kind1_hash,
        kind6_size,
        kind6_hash = %kind6_hash,
        kind7_size,
        kind7_hash = %kind7_hash,
        container = container.len(),
        "compute pipeline state deserialized"
    );
    super::hand_out(
        vec![shader("compute", &container)],
        #[cfg(windows)]
        None,
        None,
        iid,
        out,
        "deserialized compute",
    )
}

/// One graphics stage retained from a serialized description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OfflineStage {
    pub(crate) code: Option<Vec<u8>>,
    pub(crate) records: Option<Vec<u8>>,
}

/// The retained console-side form of a serialized graphics pipeline. It is
/// not enough to build a safe host pipeline yet, but keeping it in the
/// object makes the lazy object inspectable and gives the later decoder all
/// of the input without touching title memory again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OfflineGraphics {
    pub(crate) state_a: Option<Vec<u8>>,
    pub(crate) state_b: Vec<u8>,
    pub(crate) stages: [Option<OfflineStage>; 7],
}

/// The two measured shapes of fixed-function state blob A: 380 or 464
/// bytes, followed by up to five or seven eight-byte records. Word zero is
/// a version/type tag whose low bits 3 and 4 vary.
fn state_a_shape(blob: &[u8]) -> bool {
    let size = blob.len();
    let measured = (380..=420).contains(&size) && (size - 380).is_multiple_of(8)
        || (464..=520).contains(&size) && (size - 464).is_multiple_of(8);
    measured && blob.len() >= 4 && (le32(blob, 0) & !0x18) == 0x4005_d800
}

/// Decoded input element of state blob B. The packed record is a byte
/// length, a NUL-terminated semantic name, then six dwords.
#[cfg(windows)]
struct SerializedInput {
    name: Vec<u8>,
    semantic_index: u32,
    format: u32,
    input_slot: u32,
    offset: u32,
    classification: u32,
    step_rate: u32,
}

#[cfg(windows)]
fn read_u32_or(bytes: &[u8], at: usize, default: u32) -> u32 {
    bytes
        .get(at..at + 4)
        .map(|v| u32::from_le_bytes(v.try_into().expect("four bytes")))
        .unwrap_or(default)
}

/// State blob B's input elements, or `None` when the packed list is
/// structurally inconsistent. Its fixed fields are read by the caller even
/// when there are no elements.
#[cfg(windows)]
fn serialized_inputs(blob: &[u8]) -> Option<Vec<SerializedInput>> {
    let count = read_u32_or(blob, 0x4c, 0) as usize;
    if count > 32 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut at = 0x50;
    for _ in 0..count {
        let length = read_u32_or(blob, at, 0) as usize;
        at = at.checked_add(4)?;
        if !(2..=256).contains(&length) || at.checked_add(length + 24)? > blob.len() {
            return None;
        }
        let mut name = blob[at..at + length].to_vec();
        if name.last() != Some(&0) || name[..length - 1].contains(&0) {
            return None;
        }
        name.pop();
        at += length;
        let element = SerializedInput {
            semantic_index: read_u32_or(blob, at, 0),
            format: read_u32_or(blob, at + 4, 0),
            input_slot: read_u32_or(blob, at + 8, 0),
            offset: read_u32_or(blob, at + 12, 0),
            classification: read_u32_or(blob, at + 16, 0),
            step_rate: read_u32_or(blob, at + 20, 0),
            name,
        };
        at += 24;
        out.push(element);
    }
    Some(out)
}

#[cfg(windows)]
fn rdna_blend_factor(factor: u32, alpha: bool) -> Option<D3D12_BLEND> {
    if alpha {
        match factor {
            2 => return Some(D3D12_BLEND_SRC_ALPHA),
            3 => return Some(D3D12_BLEND_INV_SRC_ALPHA),
            8 => return Some(D3D12_BLEND_DEST_ALPHA),
            9 => return Some(D3D12_BLEND_INV_DEST_ALPHA),
            _ => {}
        }
    }
    Some(match factor {
        0 => D3D12_BLEND_ZERO,
        1 => D3D12_BLEND_ONE,
        2 => D3D12_BLEND_SRC_COLOR,
        3 => D3D12_BLEND_INV_SRC_COLOR,
        4 => D3D12_BLEND_SRC_ALPHA,
        5 => D3D12_BLEND_INV_SRC_ALPHA,
        6 => D3D12_BLEND_DEST_ALPHA,
        7 => D3D12_BLEND_INV_DEST_ALPHA,
        8 => D3D12_BLEND_DEST_COLOR,
        9 => D3D12_BLEND_INV_DEST_COLOR,
        10 => D3D12_BLEND_SRC_ALPHA_SAT,
        13 => D3D12_BLEND_BLEND_FACTOR,
        14 => D3D12_BLEND_INV_BLEND_FACTOR,
        19 => D3D12_BLEND_SRC1_COLOR,
        20 => D3D12_BLEND_INV_SRC1_COLOR,
        _ => return None,
    })
}

#[cfg(windows)]
fn rdna_blend_op(op: u32) -> Option<D3D12_BLEND_OP> {
    Some(match op {
        0 => D3D12_BLEND_OP_ADD,
        1 => D3D12_BLEND_OP_SUBTRACT,
        2 => D3D12_BLEND_OP_MIN,
        3 => D3D12_BLEND_OP_MAX,
        4 => D3D12_BLEND_OP_REV_SUBTRACT,
        _ => return None,
    })
}

#[cfg(windows)]
fn rdna_target_blend(word: u32, write_mask: u32) -> Option<D3D12_RENDER_TARGET_BLEND_DESC> {
    let mut target = D3D12_RENDER_TARGET_BLEND_DESC {
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: (write_mask & 0xf) as u8,
        ..Default::default()
    };
    if word & 1 << 30 == 0 {
        return Some(target);
    }
    let separate = word & 1 << 29 != 0;
    let (cs, cf, cd) = (word & 31, word >> 5 & 7, word >> 8 & 31);
    let (asrc, af, ad) = if separate {
        (word >> 16 & 31, word >> 21 & 7, word >> 24 & 31)
    } else {
        (cs, cf, cd)
    };
    target.BlendEnable = true.into();
    target.SrcBlend = rdna_blend_factor(cs, false)?;
    target.DestBlend = rdna_blend_factor(cd, false)?;
    target.BlendOp = rdna_blend_op(cf)?;
    target.SrcBlendAlpha = rdna_blend_factor(asrc, true)?;
    target.DestBlendAlpha = rdna_blend_factor(ad, true)?;
    target.BlendOpAlpha = rdna_blend_op(af)?;
    Some(target)
}

#[cfg(windows)]
fn integer_dxgi(format: u32) -> bool {
    matches!(
        format,
        3 | 4
            | 7
            | 8
            | 12
            | 14
            | 17
            | 18
            | 25
            | 30
            | 32
            | 36
            | 38
            | 42
            | 43
            | 50
            | 52
            | 57
            | 59
            | 62
            | 64
    )
}

#[cfg(windows)]
fn rdna_stencil_op(op: u32, operand: u32) -> Option<D3D12_STENCIL_OP> {
    Some(match op {
        0 => D3D12_STENCIL_OP_KEEP,
        1 => D3D12_STENCIL_OP_ZERO,
        3 => D3D12_STENCIL_OP_REPLACE,
        5 if operand == 1 => D3D12_STENCIL_OP_INCR_SAT,
        6 if operand == 1 => D3D12_STENCIL_OP_DECR_SAT,
        7 => D3D12_STENCIL_OP_INVERT,
        8 if operand == 1 => D3D12_STENCIL_OP_INCR,
        9 if operand == 1 => D3D12_STENCIL_OP_DECR,
        _ => return None,
    })
}

/// Decodes the measured fixed-function blobs into the same owned state the
/// stream parser produces. Fields whose console encoding is not yet known
/// keep D3D12's defaults; an unrepresentable blend or depth/stencil block
/// leaves just that block at its defaults rather than discarding blob B.
#[cfg(windows)]
fn serialized_graphics_state(
    state_a: Option<&[u8]>,
    state_b: &[u8],
) -> Option<Box<super::host::GraphicsState>> {
    if state_b.len() < 0x50 {
        return None;
    }
    let inputs = serialized_inputs(state_b)?;
    let mut graphics = Box::new(super::host::GraphicsState::default());
    for i in 0..8 {
        let format = u32::from(state_b[0x10 + i]);
        graphics.targets.RTFormats[i] = DXGI_FORMAT(crate::resource::pc_format(format) as i32);
    }
    graphics.targets.NumRenderTargets = u32::from(state_b[0x25].min(8));
    graphics.sample_mask = read_u32_or(state_b, 0x1c, u32::MAX);
    graphics.depth_format =
        DXGI_FORMAT(crate::resource::pc_format(u32::from(state_b[0x24])) as i32);
    graphics.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(i32::from(state_b[0x26] & 0xf));
    graphics.samples.Count = u32::from(state_b[0x28]).max(1);
    graphics.names.clear();
    graphics.inputs.clear();
    for input in inputs {
        let name = std::ffi::CString::new(input.name).ok()?;
        graphics.inputs.push(D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: input.semantic_index,
            Format: DXGI_FORMAT(crate::resource::pc_format(input.format) as i32),
            InputSlot: input.input_slot,
            AlignedByteOffset: input.offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(input.classification as i32),
            InstanceDataStepRate: input.step_rate,
        });
        graphics.names.push(name);
    }
    // Rebase the input-element pointers after every name is owned by the
    // state; pushing `names` can move the vector's allocation.
    for (input, name) in graphics.inputs.iter_mut().zip(&graphics.names) {
        input.SemanticName = PCSTR(name.as_ptr().cast());
    }

    let Some(a) = state_a else {
        return Some(graphics);
    };
    let mesh_shift = match a.len() {
        n if (380..=420).contains(&n) && (n - 380) % 8 == 0 => 0,
        n if (464..=520).contains(&n) && (n - 464) % 8 == 0 => 84,
        _ => return Some(graphics),
    };
    let word = |at: usize| read_u32_or(a, mesh_shift + at, 0);
    let target_mask = word(0x78);
    let mut blend = graphics.blend;
    blend.IndependentBlendEnable = true.into();
    let mut blend_ok = true;
    for i in 0..graphics.targets.NumRenderTargets.min(8) as usize {
        let control = word(0xd0 + 4 * i);
        let mask = target_mask >> (4 * i);
        let control = if integer_dxgi(u32::from(state_b[0x10 + i])) {
            control & !(1 << 30)
        } else {
            control
        };
        if let Some(target) = rdna_target_blend(control, mask) {
            blend.RenderTarget[i] = target;
        } else {
            blend_ok = false;
        }
    }
    if blend_ok {
        graphics.blend = blend;
    }

    let clip = word(0x9c);
    let mode = word(0xa0);
    let depth_control = word(0xb8);
    let stencil_control = word(0xbc);
    let ref_mask = word(0xc0);
    let ref_mask_bf = word(0xc4);
    if clip & 1 << 19 != 0 && (clip >> 26 & 1) == (clip >> 27 & 1) {
        graphics.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
        graphics.rasterizer.CullMode = match mode & 3 {
            1 => D3D12_CULL_MODE_FRONT,
            2 => D3D12_CULL_MODE_BACK,
            _ => D3D12_CULL_MODE_NONE,
        };
        graphics.rasterizer.FrontCounterClockwise = (mode & 4 == 0).into();
        graphics.rasterizer.DepthClipEnable = (clip & 1 << 26 == 0).into();
    }
    if depth_control & (1 << 3) == 0 && depth_control >> 30 == 0 {
        let stencil = depth_control & 1 != 0;
        let operand_f = ref_mask >> 24;
        let operand_b = ref_mask_bf >> 24;
        let face = |ops: u32, func: u32, operand: u32| {
            Some(D3D12_DEPTH_STENCILOP_DESC {
                StencilFailOp: rdna_stencil_op(ops & 15, operand)?,
                StencilPassOp: rdna_stencil_op(ops >> 4 & 15, operand)?,
                StencilDepthFailOp: rdna_stencil_op(ops >> 8 & 15, operand)?,
                StencilFunc: D3D12_COMPARISON_FUNC((func + 1) as i32),
            })
        };
        let front = face(stencil_control, depth_control >> 8 & 7, operand_f);
        let back = if depth_control & 1 << 7 != 0 {
            face(stencil_control >> 12, depth_control >> 20 & 7, operand_b)
        } else {
            front
        };
        if !stencil
            || (front.is_some()
                && back.is_some()
                && ref_mask & 0x00ff_ff00 == ref_mask_bf & 0x00ff_ff00)
        {
            graphics.depth.DepthEnable = (depth_control & 2 != 0).into();
            graphics.depth.DepthWriteMask = if depth_control & 4 != 0 {
                D3D12_DEPTH_WRITE_MASK_ALL
            } else {
                D3D12_DEPTH_WRITE_MASK_ZERO
            };
            graphics.depth.DepthFunc = D3D12_COMPARISON_FUNC(((depth_control >> 4 & 7) + 1) as i32);
            graphics.depth.StencilEnable = stencil.into();
            if stencil {
                graphics.depth.StencilReadMask = (ref_mask >> 8) as u8;
                graphics.depth.StencilWriteMask = (ref_mask >> 16) as u8;
                graphics.depth.FrontFace = front.expect("checked above");
                graphics.depth.BackFace = back.expect("checked above");
            }
        }
    }
    Some(graphics)
}

/// Removes the three-VOP3 hash prologue pipeline-library programs carry.
/// The FSSM programs the translator already reads start at the first real
/// instruction instead.
fn shader_instructions(code: &[u8]) -> &[u8] {
    let word = |index: usize| -> Option<u32> {
        code.get(index * 4..index * 4 + 4)
            .map(|v| u32::from_le_bytes(v.try_into().expect("four bytes")))
    };
    // Each 12-byte prologue word is a VOP3 opcode word followed by a word
    // with this fixed shape and a hash literal. Most programs have three of
    // them; a measured variant has two, with real code starting at word 6.
    let prologue_word = |index: usize| {
        word(index).is_some_and(|w| w >> 16 == 0xd580)
            && word(index + 1).is_some_and(|w| w & 0xfffe_0100 == 0x03fe_0100)
    };
    if prologue_word(0) && prologue_word(3) {
        if prologue_word(6) {
            &code[36..]
        } else {
            &code[24..]
        }
    } else {
        code
    }
}

fn put64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// One compact 0x41 resource record. Its first 20 bytes already have the
/// layout of an FSSM used-resource entry; the remaining 12 bytes are the
/// constant padding/sentinel bytes `-1, 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompactResource {
    entry: [u8; 20],
    root: u32,
    lower_bound: u32,
    user_data: u8,
    slot: u8,
}

/// The interface metadata recovered from a compact stage-records blob.
/// Semantic input/output signatures are deliberately absent: neither the
/// 0x41 resource records nor the 0x42 view declarations carry them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CompactInterface {
    layout: Vec<[u8; 20]>,
    used: Vec<[u8; 20]>,
    digest: Option<[u8; 16]>,
    first_user_data: u8,
    wave32: bool,
    vgpr_granules: u32,
}

fn compact_root_sgprs(root: u32, user_data: u8, user_datas: &[u8]) -> Option<u32> {
    match root {
        // Root constants. The compact records name the first dword but not
        // the constant count. Where another parameter follows in user data,
        // the distance to it is exact; otherwise four dwords is the measured
        // allocation measured in the matching source containers. This is a
        // conservative fallback, not a claim that the compact format carries
        // the missing count.
        0 => Some({
            let next = user_datas.iter().copied().filter(|&u| u > user_data).min();
            next.map_or(2, |u| u32::from(u - user_data)).clamp(1, 32)
        }),
        // A root descriptor is a 64-bit address.
        1 => Some(2),
        // A descriptor-table or heap parameter is one 32-bit heap address.
        3 | 5 | 6 => Some(1),
        // Immediate samplers are embedded in the code. Their entries document
        // the sampler slots but cover no user SGPRs. Unknown root types are
        // not guessed.
        4 => Some(0),
        _ => None,
    }
}

fn put_entry32(entry: &mut [u8; 20], at: usize, value: u32) {
    entry[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Decodes the compact records shared by graphics stage blobs (kind 2) and
/// compute layout blobs (kind 3). Only the contiguous, well-formed record
/// prefix terminated by 0x43 is accepted; malformed or unknown bytes leave
/// tables empty rather than inventing bindings.
fn compact_interface(records: Option<&[u8]>) -> CompactInterface {
    let Some(records) = records else {
        return CompactInterface::default();
    };
    let head = match records.first() {
        Some(2) => 0x10,
        Some(3) => 0x18,
        _ => return CompactInterface::default(),
    };
    if records.len() < head + 20 {
        return CompactInterface::default();
    }
    let mut resources = Vec::new();
    let mut digest = None;
    let mut at = head;
    while at + 4 <= records.len() {
        match le32(records, at) {
            0x41 => {
                let Some(record) = records.get(at..at + 32) else {
                    return CompactInterface::default();
                };
                let entry: [u8; 20] = record[4..24].try_into().expect("20 bytes");
                resources.push(CompactResource {
                    entry,
                    root: u32::from(record[5]),
                    lower_bound: le32(record, 12),
                    user_data: record[21],
                    slot: record[22],
                });
                at += 32;
            }
            // View declarations corroborate resource types for the runtime
            // that produced them, but have no FSSM table representation here.
            0x42 => at += 32,
            0x43 => {
                let Some(bytes) = records.get(at + 4..at + 20) else {
                    return CompactInterface::default();
                };
                digest = Some(bytes.try_into().expect("16 bytes"));
                break;
            }
            _ => return CompactInterface::default(),
        }
    }
    let Some(digest) = digest else {
        return CompactInterface::default();
    };

    let user_datas: Vec<u8> = resources.iter().map(|r| r.user_data).collect();
    let mut layout: Vec<[u8; 20]> = Vec::new();
    for resource in &resources {
        let Some(sgprs) = compact_root_sgprs(resource.root, resource.user_data, &user_datas) else {
            continue;
        };
        // Measured source FSSM blobs carry one layout entry for each
        // compactly recorded binding, including several table ranges of one
        // root parameter. Deduplicate only exact duplicates; overlapping
        // user-data ranges still resolve to the same SGPRs, while preserving
        // the table offsets and base registers the compact blob does carry.
        let table_offset = le32(&resource.entry, 4);
        let key = (
            resource.root,
            table_offset,
            resource.lower_bound,
            resource.user_data,
            resource.slot,
        );
        if layout.iter().any(|e| {
            (
                u32::from_le_bytes(e[0..4].try_into().expect("four bytes")),
                u32::from_le_bytes(e[4..8].try_into().expect("four bytes")),
                u32::from_le_bytes(e[12..16].try_into().expect("four bytes")),
                e[16],
                e[17],
            ) == key
        }) {
            continue;
        }
        layout.push([0; 20]);
        let entry = layout.last_mut().expect("just pushed");
        put_entry32(entry, 0, resource.root);
        put_entry32(entry, 4, table_offset);
        put_entry32(entry, 8, sgprs);
        put_entry32(entry, 12, resource.lower_bound);
        entry[16] = resource.user_data;
        entry[17] = resource.slot;
    }

    let header = &records[..head];
    let meta = if head == 0x10 {
        (header[8], header[13])
    } else {
        // Compute's kind-3 head has eight more bytes first; the same two
        // metadata bytes then live at +0x10/+0x15 in the measured layout.
        (header[0x10], header[0x15])
    };
    CompactInterface {
        layout,
        used: resources.into_iter().map(|r| r.entry).collect(),
        digest: Some(digest),
        first_user_data: meta.1 & 0x7f,
        wave32: meta.1 & 0x80 != 0,
        vgpr_granules: u32::from(meta.0 >> 4) + 1,
    }
}

/// The metadata a complete source container can donate to one synthesized
/// stage container. Everything here is owned: the source container is only
/// borrowed while it is decoded.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SourceInterface {
    /// The compiler's full root-layout table. Compact records list only
    /// resources the pipeline variant actually reads.
    layout: Vec<[u8; 20]>,
    /// The compiler's used-resource rows, matched to compact rows to repair
    /// fields the compact encoding overloads (notably root descriptors).
    used: Vec<[u8; 20]>,
    /// The fixed-size stage-data area after the FSSM record.
    stage_data: Vec<u8>,
    /// Mesh shaders keep their LDS size in the record, outside stage data.
    mesh_lds: Option<u32>,
    /// `ISG1`, `OSG1` and `PSG1` parts present in the source container.
    signatures: Vec<([u8; 4], Vec<u8>)>,
}

fn opt32(bytes: &[u8], at: usize) -> Option<u32> {
    bytes
        .get(at..at.checked_add(4)?)
        .map(|b| u32::from_le_bytes(b.try_into().expect("four bytes")))
}

fn opt64(bytes: &[u8], at: usize) -> Option<u64> {
    bytes
        .get(at..at.checked_add(8)?)
        .map(|b| u64::from_le_bytes(b.try_into().expect("eight bytes")))
}

/// `payload[offset..offset + len]` with untrusted 64-bit bounds.
fn source_bytes(payload: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let len = usize::try_from(len).ok()?;
    payload.get(start..start.checked_add(len)?)
}

const XDAT_AT: usize = 0x18;
const XDAT_MAX_ENTRIES: u32 = 64;
const XDAT_NATIVE: u32 = 0x0d;
const XBCH_HEAD: usize = 0x18;
const FSSM_HEAD: usize = 0x10;
const FSSM_ABSENT: u64 = 0xdead_beef_dead_beef;
const FSSM_RECORD: u64 = 0x54;
const FSSM_ENTRY: u64 = 20;
/// Unpacked shader metadata is a few KiB in the databases; cap corrupt input.
const MAX_SOURCE_UNPACKED: u64 = 16 << 20;
const MAX_SOURCE_TABLE: u32 = 4096;

/// One FSSM table (root layout or used resources), bounds-checked.
fn source_table(payload: &[u8], at: u64, count: u32) -> Option<Vec<[u8; 20]>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if count > MAX_SOURCE_TABLE {
        return None;
    }
    let bytes = source_bytes(payload, at, u64::from(count) * FSSM_ENTRY)?;
    Some(
        bytes.as_chunks::<20>().0.to_vec(),
    )
}

/// The fixed stage-data size of a synthesized/source FSSM stage.
fn source_stage_data_size(stage: &str) -> usize {
    match stage {
        // Inputs, interpolation/system-value state, then eight export-patch
        // tables. The patch tables are deliberately not copied (below).
        "pixel" => 0x14c + 8 * (4 + 10 * 10 * 4),
        "mesh" => 0x45c,
        _ => 0x18c,
    }
}

/// The stage record of one uncompressed FSSM blob, if it has one.
fn source_fssm_stage(fssm: &[u8], stage: &str) -> Option<SourceInterface> {
    if fssm.get(..4) != Some(b"FSSM") || opt32(fssm, 4)? != 0x101 {
        return None;
    }
    let payload_len = opt64(fssm, 8)?;
    let payload = source_bytes(fssm, FSSM_HEAD as u64, payload_len)?;
    if opt64(payload, 0)? != 6 {
        return None;
    }
    let slot = match stage {
        "vertex" => 0x28,
        "pixel" => 0x30,
        "mesh" => 0x48,
        _ => return None,
    };
    let start = opt64(payload, slot)?;
    if start == FSSM_ABSENT {
        return None;
    }
    let record = source_bytes(payload, start, FSSM_RECORD)?;
    let stage_at = start.checked_add(FSSM_RECORD)?;
    let stage_len = source_stage_data_size(stage) as u64;
    let stage_data = source_bytes(payload, stage_at, stage_len)?.to_vec();
    let layout = source_table(payload, opt64(record, 0x28)?, opt32(record, 0x38)?)?;
    let used = source_table(payload, opt64(record, 0x30)?, opt32(record, 0x3c)?)?;
    Some(SourceInterface {
        layout,
        used,
        stage_data,
        mesh_lds: (stage == "mesh").then(|| opt32(record, 0x4c)).flatten(),
        signatures: Vec::new(),
    })
}

/// The first native FSSM blob of `dxil` that has `stage`.
fn source_native_interface(dxil: &[u8], stage: &str) -> Option<SourceInterface> {
    if dxil.get(XDAT_AT..XDAT_AT + 4) != Some(b"XDAT") {
        return None;
    }
    let count = opt32(dxil, XDAT_AT + 4)?.min(XDAT_MAX_ENTRIES);
    for index in 0..count as usize {
        let at = XDAT_AT + 12 + 12 * index;
        if opt32(dxil, at)? != XDAT_NATIVE {
            continue;
        }
        let blob = source_bytes(
            dxil,
            opt32(dxil, at + 4)?.into(),
            opt32(dxil, at + 8)?.into(),
        )?;
        if blob.get(..4) != Some(b"XBCH") || opt32(blob, 4)? != 3 {
            continue;
        }
        let packed = opt64(blob, 8)?;
        let unpacked = opt64(blob, 16)?;
        if unpacked > MAX_SOURCE_UNPACKED {
            continue;
        }
        let stream = source_bytes(blob, XBCH_HEAD as u64, packed)?;
        let Ok(fssm) =
            miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(stream, unpacked as usize)
        else {
            continue;
        };
        if fssm.len() as u64 != unpacked {
            continue;
        }
        if let Some(found) = source_fssm_stage(&fssm, stage) {
            return Some(found);
        }
    }
    None
}

/// Validates and decodes the metadata donor `digest` names. The resolver's
/// answer is not trusted: its own `HASH` part must carry the requested
/// digest, it must be a well-formed container, and its native metadata must
/// contain the stage being synthesized.
fn source_interface(container: &[u8], stage: &str, digest: &[u8; 16]) -> Option<SourceInterface> {
    let parsed = Container::parse(container).ok()?;
    let hash = parsed.part(FourCC::HASH)?;
    if hash.data.len() < 20 || hash.data[4..20] != *digest {
        return None;
    }
    let dxil = parsed.part(FourCC::DXIL)?;
    let mut found = source_native_interface(dxil.data, stage)?;
    for fourcc in [FourCC::ISG1, FourCC::OSG1, FourCC::PSG1] {
        if let Some(part) = parsed.part(fourcc) {
            found.signatures.push((fourcc.0, part.data.to_vec()));
        }
    }
    Some(found)
}

/// Keying shared by compact and compiler used-resource rows. Stride and
/// descriptor size are deliberately outside it: those are the overloaded
/// fields the source row repairs.
fn used_key(entry: &[u8; 20]) -> (u8, u8, u32, u32, u8, u8) {
    (
        entry[0],
        entry[1],
        u32::from_le_bytes(entry[4..8].try_into().expect("four bytes")),
        u32::from_le_bytes(entry[8..12].try_into().expect("four bytes")),
        entry[17],
        entry[18],
    )
}

/// Root-layout identity, outside the SGPR count the compact format does not
/// carry exactly.
fn layout_key(entry: &[u8; 20]) -> (u32, u32, u32, u8, u8) {
    (
        u32::from_le_bytes(entry[0..4].try_into().expect("four bytes")),
        u32::from_le_bytes(entry[4..8].try_into().expect("four bytes")),
        u32::from_le_bytes(entry[12..16].try_into().expect("four bytes")),
        entry[16],
        entry[17],
    )
}

/// Merges only interface metadata. The serialized pipeline's machine code
/// and compact binding evidence keep precedence: measured source containers
/// never have the same machine code as their pipeline-library programs, and
/// one digest can name several pipeline variants. The source compiler's
/// full root table comes first (compact rows not represented there are
/// appended), while compact used rows stay the authoritative set of
/// resources this variant reads and borrow only stride/descriptor-dword
/// corrections from their keyed source rows.
fn merge_source_tables(interface: &mut CompactInterface, source: &SourceInterface) {
    let mut layout = source.layout.clone();
    for entry in &interface.layout {
        if !layout.iter().any(|e| layout_key(e) == layout_key(entry)) {
            layout.push(*entry);
        }
    }
    interface.layout = layout;

    for entry in &mut interface.used {
        if let Some(source) = source
            .used
            .iter()
            .find(|source| used_key(source) == used_key(entry))
        {
            // Bytes 12..17 are stride (four bytes) plus descriptor dwords.
            // User-data and slot bytes after them remain the compact row's.
            entry[12..17].copy_from_slice(&source[12..17]);
        }
    }
}

/// Stage data safe to donate. Pixel export-patch tables are implementation
/// positions in the source machine code; applying them to the serialized
/// pipeline's different machine code would corrupt it. They stay absent,
/// while the input semantics and system-value state are copied. Vertex and
/// mesh stage data describe interface registers/configuration and have no
/// such code offsets.
fn merged_stage_data(stage: &str, source: Option<&SourceInterface>) -> Vec<u8> {
    let mut out = vec![0; source_stage_data_size(stage)];
    if let Some(source) = source {
        let copy = if stage == "pixel" {
            0x148usize
        } else {
            out.len()
        }
        .min(out.len())
        .min(source.stage_data.len());
        out[..copy].copy_from_slice(&source.stage_data[..copy]);
    }
    if stage == "pixel" {
        for mrt in 0..8 {
            put32(&mut out, 0x14c + mrt * 404, u32::MAX);
        }
    }
    out
}

fn dxbc_container(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
    let mut out = vec![0; total];
    out[..4].copy_from_slice(b"DXBC");
    // The container-header digest is not the HASH-part digest and is unknown
    // for a synthesized container. Keep it zero, as in the compute carrier.
    put32(&mut out, 20, 1);
    put32(&mut out, 24, total as u32);
    put32(&mut out, 28, parts.len() as u32);
    let mut at = table;
    for (index, (_, data)) in parts.iter().enumerate() {
        put32(&mut out, 0x20 + 4 * index, at as u32);
        out[at..at + 4].copy_from_slice(parts[index].0);
        put32(&mut out, at + 4, data.len() as u32);
        out[at + 8..at + 8 + data.len()].copy_from_slice(data);
        at += 8 + data.len();
    }
    out
}

/// Builds a minimal DXBC/DXIL/XDAT/XBCH/FSSM container around one native
/// graphics program. Compact 0x41 records become the authoritative set of
/// used resources, repaired where a resolved source container carries the
/// overloaded stride/descriptor-width fields. The source container also
/// donates its full root layout, semantic ISG1/OSG1/PSG1 parts and stage
/// I/O tables when the digest resolves. The serialized pipeline's machine
/// code always stays authoritative; source export-patch positions are not
/// copied because the two machine-code bodies are measurably different.
/// Without a resolver the compact-only container remains the conservative
/// fallback documented above.
fn native_graphics_container(
    stage: &'static str,
    program: &[u8],
    records: Option<&[u8]>,
) -> Vec<u8> {
    let code = shader_instructions(program);
    let mut interface = compact_interface(records);
    let source = interface.digest.and_then(|wanted| {
        let container = digest::resolve(&wanted)?;
        let found = source_interface(&container, stage, &wanted);
        if found.is_none() {
            tracing::debug!(stage, digest = %wanted.iter().map(|b| format!("{b:02x}")).collect::<String>(), "a resolved shader container is not a usable metadata donor");
        }
        found
    });
    if let Some(source) = &source {
        merge_source_tables(&mut interface, source);
    }
    let slot = match stage {
        "pixel" => 0x30,
        "vertex" => 0x28,
        "mesh" => 0x48,
        _ => 0,
    };
    let stage_data = source_stage_data_size(stage);
    let record_at = 0x68usize;
    let layout_at = record_at + 0x54 + stage_data;
    let used_at = layout_at + 20 * interface.layout.len();
    let code_at = used_at + 20 * interface.used.len();
    let mut payload = vec![0u8; code_at + code.len()];
    put64(&mut payload, 0, 6);
    for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        put64(&mut payload, at, 0xdead_beef_dead_beef);
    }
    put64(&mut payload, slot, record_at as u64);
    put64(&mut payload, record_at, code_at as u64);
    put64(&mut payload, record_at + 8, code.len() as u64);
    if !interface.layout.is_empty() {
        put64(&mut payload, record_at + 0x28, layout_at as u64);
        put32(
            &mut payload,
            record_at + 0x38,
            interface.layout.len() as u32,
        );
    }
    if !interface.used.is_empty() {
        put64(&mut payload, record_at + 0x30, used_at as u64);
        put32(&mut payload, record_at + 0x3c, interface.used.len() as u32);
    }
    // Byte 8's high nibble is the VGPR allocation granule count less one.
    // Byte 13's low seven bits are the first user-data dword and bit 7 is
    // the compact wave32 marker; wave32 allocates VGPRs in granules of 8.
    let _first_user_data = interface.first_user_data;
    let vgprs = interface.vgpr_granules * if interface.wave32 { 8 } else { 4 };
    put32(&mut payload, record_at + 0x50, vgprs.min(256));
    if interface.wave32 {
        put32(&mut payload, record_at + 0x14, 0x20);
    }
    let stage_bytes = merged_stage_data(stage, source.as_ref());
    payload[record_at + 0x54..record_at + 0x54 + stage_data].copy_from_slice(&stage_bytes);
    if let Some(lds) = source.as_ref().and_then(|source| source.mesh_lds) {
        put32(&mut payload, record_at + 0x4c, lds);
    }
    for (index, entry) in interface.layout.iter().enumerate() {
        payload[layout_at + 20 * index..layout_at + 20 * (index + 1)].copy_from_slice(entry);
    }
    for (index, entry) in interface.used.iter().enumerate() {
        payload[used_at + 20 * index..used_at + 20 * (index + 1)].copy_from_slice(entry);
    }
    payload[code_at..].copy_from_slice(code);

    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&payload);
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
    let mut xbch = b"XBCH".to_vec();
    xbch.extend_from_slice(&3u32.to_le_bytes());
    xbch.extend_from_slice(&(packed.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&packed);

    let blob_at = 0x24 + 12;
    let mut dxil = vec![0u8; blob_at + xbch.len()];
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    put32(&mut dxil, 0x1c, 1);
    put32(&mut dxil, 0x20, 0x24);
    put32(&mut dxil, 0x24, 0x0d);
    put32(&mut dxil, 0x28, blob_at as u32);
    put32(&mut dxil, 0x2c, xbch.len() as u32);
    dxil[blob_at..].copy_from_slice(&xbch);

    let hash_part = interface.digest.map(|digest| {
        let mut part = vec![0; 4];
        part.extend_from_slice(&digest);
        part
    });
    let mut parts = Vec::new();
    if let Some(source) = &source {
        for (fourcc, data) in &source.signatures {
            parts.push((fourcc, data.as_slice()));
        }
    }
    if let Some(hash) = hash_part.as_deref() {
        parts.push((b"HASH", hash));
    }
    parts.push((b"DXIL", dxil.as_slice()));
    dxbc_container(&parts)
}

fn stage_sizes(stages: &[StageDesc; 7]) -> String {
    stages
        .iter()
        .enumerate()
        .map(|(index, stage)| format!("{index}:{}:{}", stage.code.size, stage.records.size))
        .collect::<Vec<_>>()
        .join(",")
}

fn read_graphics(desc: *const GraphicsDesc) -> Option<OfflineGraphics> {
    // SAFETY: the caller passes the console description or null.
    let desc = match unsafe { desc.as_ref() } {
        Some(desc) => desc,
        None => {
            rejection!("graphics", "description", "null pointer", E_INVALIDARG);
            return None;
        }
    };
    let state_a = copy_logged("graphics", "state_a", desc.state_a).ok()?;
    let state_b = required(
        "graphics",
        "state_b",
        copy_logged("graphics", "state_b", desc.state_b).ok()?,
    )?;
    if let Some(blob) = &state_a
        && !state_a_shape(blob)
    {
        rejection!(
            "graphics",
            "state A shape",
            "size or tag does not match measured state blobs",
            E_INVALIDARG,
            state_a_size = blob.len(),
            state_a_hash = %hash(blob),
        );
        return None;
    }
    if state_b.len() < 0x50 {
        rejection!(
            "graphics",
            "state B length",
            "shorter than 0x50 bytes",
            E_INVALIDARG,
            state_b_size = state_b.len(),
            state_b_hash = %hash(&state_b),
        );
        return None;
    }

    let mut stages: [Option<OfflineStage>; 7] = std::array::from_fn(|_| None);
    let mut complete = 0;
    for (index, stage) in desc.stages.iter().enumerate() {
        let code = copy_stage_logged("graphics", index, "code", stage.code).ok()?;
        let records = copy_stage_logged("graphics", index, "records", stage.records).ok()?;
        if let Some(code) = &code
            && code.len() % 4 != 0
        {
            rejection!(
                "graphics",
                "stage code alignment",
                "size is not dword-aligned",
                E_INVALIDARG,
                stage = index,
                code_size = code.len(),
                code_hash = %hash(code),
            );
            return None;
        }
        if code.is_some() || records.is_some() {
            stages[index] = Some(OfflineStage { code, records });
            complete += 1;
        }
    }
    if complete == 0 {
        rejection!(
            "graphics",
            "stage coverage",
            "no stage has code or records",
            E_INVALIDARG,
            stages = %stage_sizes(&desc.stages),
        );
        return None;
    }
    Some(OfflineGraphics {
        state_a,
        state_b,
        stages,
    })
}

fn trace_graphics_entry(desc: *const GraphicsDesc) {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    // SAFETY: null is checked by `as_ref`; a non-null description names
    // readable memory under the console ABI. Only scalar pair sizes are read.
    match unsafe { desc.as_ref() } {
        Some(desc) => tracing::trace!(
            pipeline = "graphics",
            desc_null = false,
            state_a_size = desc.state_a.size,
            state_b_size = desc.state_b.size,
            stages = %stage_sizes(&desc.stages),
            "pipeline state deserialization entry"
        ),
        None => tracing::trace!(
            pipeline = "graphics",
            desc_null = true,
            "pipeline state deserialization entry"
        ),
    }
}

/// Device method 0x1c8: deserializes a graphics pipeline into a valid,
/// lazy pipeline object. Its blobs are validated and retained, but not
/// translated into host fixed-function state yet.
pub(crate) extern "system" fn graphics(
    _: This,
    desc: *const GraphicsDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    trace_graphics_entry(desc);
    let valid = prepare_output("graphics", iid, out);
    if valid != S_OK {
        return valid;
    }
    let Some(offline) = read_graphics(desc) else {
        return E_INVALIDARG;
    };
    let (a_size, a_hash) = pair_len_hash(offline.state_a.as_deref());
    let (b_size, b_hash) = pair_len_hash(Some(offline.state_b.as_slice()));
    let stages = offline
        .stages
        .iter()
        .enumerate()
        .filter_map(|(index, stage)| {
            stage.as_ref().map(|stage| {
                format!(
                    "{index}:{}:{}:{}:{}",
                    stage.code.as_ref().map_or(0, Vec::len),
                    stage
                        .code
                        .as_deref()
                        .map(hash)
                        .unwrap_or_else(|| "-".into()),
                    stage.records.as_ref().map_or(0, Vec::len),
                    stage
                        .records
                        .as_deref()
                        .map(hash)
                        .unwrap_or_else(|| "-".into())
                )
            })
        })
        .collect::<Vec<_>>()
        .join(",");
    let mut shaders = Vec::new();
    const STAGE_NAMES: [&str; 3] = ["pixel", "vertex", "mesh"];
    for (index, stage) in offline.stages.iter().enumerate() {
        let (Some(stage), Some(name)) = (stage, STAGE_NAMES.get(index).copied()) else {
            continue;
        };
        let Some(code) = stage.code.as_deref() else {
            continue;
        };
        let container = native_graphics_container(name, code, stage.records.as_deref());
        shaders.push(shader(name, &container));
    }
    #[cfg(windows)]
    let graphics_state =
        serialized_graphics_state(offline.state_a.as_deref(), offline.state_b.as_slice());
    tracing::debug!(
        state_a_size = a_size,
        state_a_hash = %a_hash,
        state_b_size = b_size,
        state_b_hash = %b_hash,
        stages = %stages,
        shaders = shaders.len(),
        "graphics pipeline state deserialized"
    );
    super::hand_out(
        shaders,
        #[cfg(windows)]
        graphics_state,
        Some(offline),
        iid,
        out,
        "deserialized graphics",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;
    use std::sync::Arc;
    use victory_shader::native::StageIo;
    use victory_shader::{Container, FourCC, HwStage, ResourceType, RootType};

    fn pair(bytes: &[u8]) -> Pair {
        Pair {
            data: bytes.as_ptr(),
            size: bytes.len() as u64,
        }
    }

    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    struct ComputeInput {
        state: Vec<u8>,
        opaque: Vec<u8>,
        code: Vec<u8>,
        records: Vec<u8>,
    }

    impl ComputeInput {
        fn new() -> Self {
            // Seven dispatch-packet words: threads 32x1x1, wave32, sixteen
            // VGPRs either way, and a nonzero COMPUTE_PGM_RSRC2.
            let state = words(&[0, 0, 0, 32 | 1 << 16, 1 | 0x10 << 16, 1, 0x9c]);
            let code = vec![0x00, 0x00, 0x81, 0xbf]; // s_endpgm
            let mut records = words(&[0x403, 0, code.len() as u32 / 4, 0, 0]);
            records.extend_from_slice(&[0x40, 4, 0, 0]);
            let mut hash_record = [0; 32];
            hash_record[0] = 0x43;
            records.extend_from_slice(&hash_record);
            let len = records.len() as u32 - 0x14;
            records[4..8].copy_from_slice(&len.to_le_bytes());
            Self {
                state,
                opaque: vec![0; 0x14],
                code,
                records,
            }
        }

        fn desc(&self) -> ComputeDesc {
            ComputeDesc {
                root: std::ptr::null(),
                kind0: pair(&self.state),
                kind1: pair(&self.opaque),
                kind6: pair(&self.code),
                kind7: pair(&self.records),
            }
        }
    }

    struct GraphicsInput {
        state_a: Vec<u8>,
        state_b: Vec<u8>,
        code: Vec<u8>,
        records: Vec<u8>,
    }

    impl GraphicsInput {
        fn new() -> Self {
            let mut state_a = vec![0; 380];
            state_a[..4].copy_from_slice(&0x4005_d800u32.to_le_bytes());
            let mut records = vec![0; 16];
            records[0] = 2;
            records[8] = 0x16;
            records[12] = 0x40;
            records[13] = 0x84;
            records[14] = 2;
            let mut resource = |kind: u8,
                                root: u8,
                                table_offset: u32,
                                register: u32,
                                stride: u32,
                                dwords: u8,
                                user_data: u8,
                                slot: u8| {
                let at = records.len();
                records.resize(at + 32, 0);
                records[at..at + 4].copy_from_slice(&0x41u32.to_le_bytes());
                records[at + 4] = kind;
                records[at + 5] = root;
                records[at + 8..at + 12].copy_from_slice(&table_offset.to_le_bytes());
                records[at + 12..at + 16].copy_from_slice(&register.to_le_bytes());
                records[at + 16..at + 20].copy_from_slice(&stride.to_le_bytes());
                records[at + 20] = dwords;
                records[at + 21] = user_data;
                records[at + 22] = slot;
                records[at + 24..at + 28].copy_from_slice(&u32::MAX.to_le_bytes());
            };
            resource(0, 3, 0, 13, 0x80, 4, 8, 0);
            resource(2, 0, 0, 500, 0, 4, 9, 1);
            let at = records.len();
            records.resize(at + 32, 0);
            records[at..at + 4].copy_from_slice(&0x43u32.to_le_bytes());
            for i in 0..16 {
                records[at + 4 + i] = i as u8 + 1;
            }
            let size = records.len() as u32 - 12;
            records[4..8].copy_from_slice(&size.to_le_bytes());
            Self {
                state_a,
                state_b: vec![0; 0x50],
                code: vec![0x00, 0x00, 0x81, 0xbf],
                records,
            }
        }

        fn desc(&self) -> GraphicsDesc {
            let absent = Pair {
                data: std::ptr::null(),
                size: 0,
            };
            let mut stages = [StageDesc {
                code: absent,
                records: absent,
            }; 7];
            stages[0] = StageDesc {
                code: pair(&self.code),
                records: pair(&self.records),
            };
            GraphicsDesc {
                root: std::ptr::null(),
                state_a: pair(&self.state_a),
                state_b: pair(&self.state_b),
                stages,
            }
        }
    }

    /// A one-row console signature part (`ISG1`/`OSG1` layout).
    fn test_signature(
        name: &[u8],
        system: u32,
        component: u32,
        register: u32,
        mask: u8,
    ) -> Vec<u8> {
        let mut out = vec![0; 8 + 32];
        put32(&mut out, 0, 1);
        put32(&mut out, 4, 8);
        put32(&mut out, 8 + 4, (8 + 32) as u32);
        put32(&mut out, 8 + 8, 0); // semantic index
        put32(&mut out, 8 + 12, system);
        put32(&mut out, 8 + 16, component);
        put32(&mut out, 8 + 20, register);
        out[8 + 24] = mask;
        out.extend_from_slice(name);
        out.push(0);
        out
    }

    fn test_layout(
        root: u32,
        table_offset: u32,
        sgprs: u32,
        base: u32,
        user_data: u8,
        slot: u8,
    ) -> [u8; 20] {
        let mut out = [0; 20];
        out[0..4].copy_from_slice(&root.to_le_bytes());
        out[4..8].copy_from_slice(&table_offset.to_le_bytes());
        out[8..12].copy_from_slice(&sgprs.to_le_bytes());
        out[12..16].copy_from_slice(&base.to_le_bytes());
        out[16] = user_data;
        out[17] = slot;
        out
    }

    /// The first 20 bytes of compact 0x41 record `index` in the standard
    /// graphics input (the FSSM-shaped part after the tag).
    fn test_compact_used(input: &GraphicsInput, index: usize) -> [u8; 20] {
        let at = 16 + 32 * index + 4;
        input.records[at..at + 20].try_into().expect("20 bytes")
    }

    struct TestSource {
        container: Vec<u8>,
        isg1: Vec<u8>,
        osg1: Vec<u8>,
    }

    /// A complete source container for the standard compact records. Its
    /// machine code, register allocation and export-patch positions are
    /// deliberately different from the serialized program: the merge must
    /// donate interface metadata without letting those implementation
    /// details replace pipeline facts.
    fn test_source(digest: [u8; 16], input: &GraphicsInput) -> TestSource {
        let stage = "pixel";
        let mut stage_data = vec![0; source_stage_data_size(stage)];
        // One generic input in signature row 0, plus nonzero system-value
        // state. A source patch offset is present too; it must not survive.
        stage_data[0x24] = 6;
        stage_data[0x25] = 0;
        stage_data[0x26] = 3;
        put32(&mut stage_data, 0x124, 1);
        put32(&mut stage_data, 0x134, 0x111);
        put32(&mut stage_data, 0x138, 0x222);
        put32(&mut stage_data, 0x148, 2);
        put32(&mut stage_data, 0x14c, 0);

        let mut used0 = test_compact_used(input, 0);
        used0[12..16].copy_from_slice(&0x40u32.to_le_bytes());
        used0[16] = 8;
        let used1 = test_compact_used(input, 1);
        let layout = [
            test_layout(3, 0, 1, 13, 8, 0),
            // The exact constant count the compact format cannot carry.
            test_layout(0, 0, 4, 500, 9, 1),
            // A root heap parameter no used-resource row names.
            test_layout(6, 0, 1, 0, 11, 0),
        ];
        let used = [used0, used1];
        let code = [0xde, 0xad, 0xbe, 0xef];

        let record_at = 0x68usize;
        let layout_at = record_at + 0x54 + stage_data.len();
        let used_at = layout_at + 20 * layout.len();
        let code_at = used_at + 20 * used.len();
        let mut payload = vec![0; code_at + code.len()];
        put64(&mut payload, 0, 6);
        for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            put64(&mut payload, at, 0xdead_beef_dead_beef);
        }
        put64(&mut payload, 0x30, record_at as u64);
        put64(&mut payload, record_at, code_at as u64);
        put64(&mut payload, record_at + 8, code.len() as u64);
        put64(&mut payload, record_at + 0x28, layout_at as u64);
        put64(&mut payload, record_at + 0x30, used_at as u64);
        put32(&mut payload, record_at + 0x38, layout.len() as u32);
        put32(&mut payload, record_at + 0x3c, used.len() as u32);
        put32(&mut payload, record_at + 0x50, 99 | 77 << 20);
        payload[record_at + 0x54..record_at + 0x54 + stage_data.len()].copy_from_slice(&stage_data);
        for (index, entry) in layout.iter().enumerate() {
            payload[layout_at + 20 * index..layout_at + 20 * (index + 1)].copy_from_slice(entry);
        }
        for (index, entry) in used.iter().enumerate() {
            payload[used_at + 20 * index..used_at + 20 * (index + 1)].copy_from_slice(entry);
        }
        payload[code_at..].copy_from_slice(&code);

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&fssm, 6);
        let mut xbch = b"XBCH".to_vec();
        xbch.extend_from_slice(&3u32.to_le_bytes());
        xbch.extend_from_slice(&(packed.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        xbch.extend_from_slice(&packed);
        let blob_at = 0x24 + 12;
        let mut dxil = vec![0; blob_at + xbch.len()];
        dxil[0x18..0x1c].copy_from_slice(b"XDAT");
        put32(&mut dxil, 0x1c, 1);
        put32(&mut dxil, 0x20, 0x24);
        put32(&mut dxil, 0x24, 0x0d);
        put32(&mut dxil, 0x28, blob_at as u32);
        put32(&mut dxil, 0x2c, xbch.len() as u32);
        dxil[blob_at..].copy_from_slice(&xbch);

        let isg1 = test_signature(b"TEXCOORD", 0, 3, 0, 3);
        let osg1 = test_signature(b"SV_Target", 64, 3, 0, 15);
        let mut hash_part = vec![0; 4];
        hash_part.extend_from_slice(&digest);
        let container = dxbc_container(&[
            (b"ISG1", isg1.as_slice()),
            (b"OSG1", osg1.as_slice()),
            (b"HASH", hash_part.as_slice()),
            (b"DXIL", dxil.as_slice()),
        ]);
        TestSource {
            container,
            isg1,
            osg1,
        }
    }

    type ComputeDeserialize =
        extern "system" fn(This, *const ComputeDesc, *const Iid, *mut This) -> HRESULT;
    type GraphicsDeserialize =
        extern "system" fn(This, *const GraphicsDesc, *const Iid, *mut This) -> HRESULT;
    type Serializer = extern "system" fn(This, usize, usize, usize) -> HRESULT;
    type Refcount = extern "system" fn(This) -> u32;

    fn release(pipeline: This) -> u32 {
        slot::<Refcount>(pipeline, 0x10)(pipeline)
    }

    #[test]
    fn device_slots_56_57_66_and_67_are_the_console_methods() {
        let device = crate::device::device();
        assert_eq!(
            slot::<Serializer>(device, 0x1c0)(device, 0, 0, 0),
            E_ACCESSDENIED
        );
        assert_eq!(
            slot::<Serializer>(device, 0x210)(device, 0, 0, 0),
            E_ACCESSDENIED
        );
        let input = ComputeInput::new();
        let desc = input.desc();
        assert_eq!(
            slot::<ComputeDeserialize>(device, 0x218)(
                device,
                &desc,
                &PIPELINE_IIDS[0],
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        let graphics = GraphicsInput::new();
        let desc = graphics.desc();
        assert_eq!(
            slot::<GraphicsDeserialize>(device, 0x1c8)(
                device,
                &desc,
                &PIPELINE_IIDS[0],
                std::ptr::null_mut()
            ),
            E_POINTER
        );
    }

    #[test]
    fn compute_com_validation_nulls_output_and_counts_references() {
        let device = crate::device::device();
        let input = ComputeInput::new();
        let desc = input.desc();
        let deserialize = slot::<ComputeDeserialize>(device, 0x218);

        let mut out = device;
        assert_eq!(
            deserialize(device, std::ptr::null(), &PIPELINE_IIDS[0], &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        let mut out = device;
        assert_eq!(
            deserialize(device, &desc, &[0; 16], &mut out),
            E_NOINTERFACE
        );
        assert!(out.is_null());
        let mut out = device;
        assert_eq!(
            deserialize(device, &desc, std::ptr::null(), &mut out),
            E_POINTER
        );
        assert!(out.is_null());
        assert_eq!(
            deserialize(device, &desc, &PIPELINE_IIDS[0], std::ptr::null_mut()),
            E_POINTER
        );

        let mut pipeline = std::ptr::null();
        assert_eq!(
            deserialize(device, &desc, &PIPELINE_IIDS[0], &mut pipeline),
            S_OK
        );
        assert!(!pipeline.is_null());
        assert_eq!(slot::<Refcount>(pipeline, 8)(pipeline), 2);
        assert_eq!(release(pipeline), 1);
        assert_eq!(release(pipeline), 0);
    }

    #[test]
    fn pair_rules_make_zero_absent_and_cap_present_pairs() {
        let wild = std::ptr::dangling::<u8>();
        assert!(
            copied(Pair {
                data: wild,
                size: 0
            })
            .unwrap()
            .is_none()
        );
        assert!(
            copied(Pair {
                data: std::ptr::null(),
                size: 1
            })
            .is_err()
        );
        assert!(
            copied(Pair {
                data: wild,
                size: MAX_PAIR_SIZE + 1
            })
            .is_err()
        );
        assert!(
            copied(Pair {
                data: wild,
                size: u64::MAX
            })
            .is_err()
        );
        let big = vec![0x5a; MAX_PAIR_SIZE as usize];
        let copied = copied(pair(&big)).unwrap().unwrap();
        assert_eq!(copied.len(), MAX_PAIR_SIZE as usize);
        assert_eq!((copied[0], copied[copied.len() - 1]), (0x5a, 0x5a));
    }

    #[test]
    fn compute_parts_become_the_fspx_program_in_an_accc_container() {
        let input = ComputeInput::new();
        let desc = input.desc();
        let parts = read_compute(&desc).expect("well-formed compute description");
        let payload = fspx_payload(&parts);
        assert_eq!(&payload[..4], b"FSPX");
        let container = accc_container(&payload);
        let parsed = Container::parse(&container).expect("valid container");
        assert_eq!(parsed.version, (1, 0));
        let accc = parsed.part(FourCC::ACCC).expect("ACCC part");
        assert_eq!(accc.data, payload);
        let programs = victory_shader::native_programs(accc.data).expect("valid FSPX");
        victory_shader::emit::translate(&container).expect("the synthetic shader translates");
        assert_eq!(programs.len(), 1);
        let program = &programs[0];
        assert_eq!(program.stage, HwStage::Cs);
        assert!(!program.wave64);
        assert_eq!(program.vgprs, 16);
        assert_eq!(program.code, input.code);
        let StageIo::Cs(io) = &program.io else {
            panic!("not a compute program");
        };
        assert_eq!((io.threads, io.rsrc2), ([32, 1, 1], 0x9c));
    }

    #[test]
    fn compute_descriptions_hand_out_pipelines_and_share_shader_containers() {
        let device = crate::device::device();
        let input = ComputeInput::new();
        let desc = input.desc();
        let deserialize = slot::<ComputeDeserialize>(device, 0x218);
        let (mut first, mut second) = (std::ptr::null(), std::ptr::null());
        assert_eq!(
            deserialize(device, &desc, &PIPELINE_IIDS[0], &mut first),
            S_OK
        );
        assert_eq!(
            deserialize(device, &desc, &PIPELINE_IIDS[0], &mut second),
            S_OK
        );
        assert!(!first.is_null());
        let first_pipeline = crate::pipeline::pipeline(first);
        let second_pipeline = crate::pipeline::pipeline(second);
        assert_eq!(first_pipeline.shaders.len(), 1);
        assert!(Arc::ptr_eq(
            &first_pipeline.shaders[0],
            &second_pipeline.shaders[0]
        ));
        let container = &first_pipeline.shaders[0].container;
        let parsed = Container::parse(container).expect("pipeline keeps the synthetic container");
        victory_shader::native_programs(parsed.part(FourCC::ACCC).expect("ACCC").data)
            .expect("FSPX");
        assert!(first_pipeline.offline.is_none());
        assert_eq!(release(first), 0);
        assert_eq!(release(second), 0);
    }

    #[test]
    fn malformed_compute_descriptions_are_rejected() {
        let input = ComputeInput::new();
        let rejected = |desc: &ComputeDesc| {
            assert!(read_compute(desc).is_none());
            let device = crate::device::device();
            let mut out = device;
            assert_eq!(
                compute(device, desc, &PIPELINE_IIDS[0], &mut out),
                E_INVALIDARG
            );
            assert!(out.is_null());
        };
        let mut desc = input.desc();
        desc.kind0.size = 0;
        rejected(&desc);
        let mut desc = input.desc();
        desc.kind6.size = 0;
        rejected(&desc);
        let mut desc = input.desc();
        desc.kind0.size = 0x1b;
        rejected(&desc);
        let mut desc = input.desc();
        desc.kind6.size = 3;
        rejected(&desc);
        let mut desc = input.desc();
        desc.kind1.data = std::ptr::null();
        rejected(&desc);
        let mut records = input.records.clone();
        records[8] = 2; // says two code dwords; kind 6 has one
        let mut desc = input.desc();
        desc.kind7 = pair(&records);
        rejected(&desc);
    }

    #[test]
    fn state_blob_a_must_have_a_measured_shape_and_tag() {
        let input = GraphicsInput::new();
        assert!(state_a_shape(&input.state_a));
        for size in [388, 420, 464, 472, 520] {
            let mut blob = vec![0; size];
            blob[..4].copy_from_slice(&0x4005_d810u32.to_le_bytes());
            assert!(state_a_shape(&blob), "{size}");
        }
        for size in [379, 421, 463, 521] {
            let mut blob = vec![0; size];
            blob[..4].copy_from_slice(&0x4005_d800u32.to_le_bytes());
            assert!(!state_a_shape(&blob), "{size}");
        }
        let mut tagged = input.state_a.clone();
        tagged[0] ^= 1;
        assert!(!state_a_shape(&tagged));
    }

    #[test]
    fn both_hash_prologue_lengths_are_stripped() {
        let word = |opcode: u32, shape: u32| {
            let mut out = Vec::new();
            out.extend_from_slice(&opcode.to_le_bytes());
            out.extend_from_slice(&shape.to_le_bytes());
            out.extend_from_slice(&0x1122_3344u32.to_le_bytes());
            out
        };
        let p = word(0xd580_0000, 0x03fe_0100);
        let end = [0x00, 0x00, 0x81, 0xbf];
        let mut two = p.clone();
        two.extend_from_slice(&p);
        two.extend_from_slice(&end);
        assert_eq!(shader_instructions(&two), end);
        let mut three = p.clone();
        three.extend_from_slice(&p);
        three.extend_from_slice(&p);
        three.extend_from_slice(&end);
        assert_eq!(shader_instructions(&three), end);
        let mut malformed = p;
        malformed.extend_from_slice(&end);
        assert_eq!(shader_instructions(&malformed), malformed.as_slice());
    }

    #[test]
    fn graphics_descriptions_hand_out_real_shader_bytecode_and_bind_safely() {
        let device = crate::device::device();
        let input = GraphicsInput::new();
        let desc = input.desc();
        let deserialize = slot::<GraphicsDeserialize>(device, 0x1c8);
        let mut pipeline = std::ptr::null();
        assert_eq!(
            deserialize(device, &desc, &PIPELINE_IIDS[0], &mut pipeline),
            S_OK
        );
        assert!(!pipeline.is_null());
        let object = crate::pipeline::pipeline(pipeline);
        assert_eq!(object.shaders.len(), 1);
        assert_eq!(object.shaders[0].stage, "pixel");
        let parsed = Container::parse(&object.shaders[0].container).expect("synthetic container");
        let dxil = parsed.part(FourCC::DXIL).expect("DXIL part");
        let programs = victory_shader::native_programs(dxil.data).expect("synthetic FSSM");
        assert_eq!(programs.len(), 1);
        assert_eq!(programs[0].stage, HwStage::Ps);
        assert_eq!(programs[0].code, input.code);
        assert!(!programs[0].wave64);
        assert_eq!(programs[0].vgprs, 16);
        assert_eq!(programs[0].used.len(), 2);
        assert_eq!(programs[0].used[0].kind, ResourceType::Srv);
        assert_eq!(programs[0].used[0].root, RootType::Table);
        assert_eq!(programs[0].used[0].table_offset_dwords, 0);
        assert_eq!(programs[0].used[0].lower_bound, 13);
        assert_eq!(programs[0].used[0].stride, 0x80);
        assert_eq!(programs[0].used[0].dwords, 4);
        assert_eq!(programs[0].used[0].user_data, 8);
        assert_eq!(programs[0].used[0].slot, 0);
        assert_eq!(programs[0].used[1].kind, ResourceType::Cbv);
        assert_eq!(programs[0].used[1].root, RootType::Constants);
        assert_eq!(programs[0].used[1].lower_bound, 500);
        assert_eq!(programs[0].layout.len(), 2);
        assert_eq!(programs[0].layout[0].root, RootType::Table);
        assert_eq!(programs[0].layout[0].sgprs, 1);
        assert_eq!(programs[0].layout[0].base_register, 13);
        assert_eq!(programs[0].layout[0].user_data, 8);
        assert_eq!(programs[0].layout[1].root, RootType::Constants);
        assert_eq!(programs[0].layout[1].sgprs, 2);
        assert_eq!(programs[0].layout[1].base_register, 500);
        assert_eq!(programs[0].layout[1].user_data, 9);
        let hash = parsed.part(FourCC::HASH).expect("HASH part");
        assert_eq!(&hash.data[..4], &[0; 4]);
        assert_eq!(&hash.data[4..20], &input.records[84..100]);
        let offline = object.offline.as_ref().expect("offline graphics state");
        assert_eq!(offline.state_a.as_deref(), Some(input.state_a.as_slice()));
        assert_eq!(offline.state_b, input.state_b);
        let stage = offline.stages[0].as_ref().expect("pixel stage");
        assert_eq!(stage.code.as_deref(), Some(input.code.as_slice()));
        assert_eq!(stage.records.as_deref(), Some(input.records.as_slice()));
        assert!(offline.stages[1..].iter().all(Option::is_none));
        crate::pipeline::bound(pipeline);
        #[cfg(windows)]
        assert!(crate::pipeline::host_pipeline(pipeline).is_none());
        assert_eq!(release(pipeline), 0);
    }

    #[test]
    fn resolved_source_metadata_is_merged_without_replacing_pipeline_facts() {
        let _guard = digest::TEST_LOCK.lock().unwrap();
        digest::reset_for_test();
        let input = GraphicsInput::new();
        let digest: [u8; 16] = input.records[84..100].try_into().expect("16 bytes");
        let source = test_source(digest, &input);
        let isg1 = source.isg1.clone();
        let osg1 = source.osg1.clone();
        let container = source.container.clone();
        digest::use_resolver(move |wanted| (wanted == &digest).then(|| container.clone()));

        let merged = native_graphics_container("pixel", &input.code, Some(&input.records));
        digest::reset_for_test();
        let parsed = Container::parse(&merged).expect("merged synthetic container");
        assert_eq!(
            parsed.part(FourCC::ISG1).map(|p| p.data),
            Some(isg1.as_slice())
        );
        assert_eq!(
            parsed.part(FourCC::OSG1).map(|p| p.data),
            Some(osg1.as_slice())
        );
        let dxil = parsed.part(FourCC::DXIL).expect("DXIL part");
        let programs = victory_shader::native_programs(dxil.data).expect("merged FSSM");
        assert_eq!(programs.len(), 1);
        let program = &programs[0];
        assert_eq!(program.stage, HwStage::Ps);
        // Machine code and compact wave/register facts are pipeline facts:
        // the source container's different implementation must not win.
        assert_eq!(program.code, input.code);
        assert!(!program.wave64);
        assert_eq!(program.vgprs, 16);

        // The source's full layout is present, including the exact constant
        // count and the heap parameter compact records do not represent.
        assert_eq!(program.layout.len(), 3);
        let constants = program
            .layout
            .iter()
            .find(|p| p.root == RootType::Constants && p.base_register == 500)
            .expect("root constants");
        assert_eq!(constants.sgprs, 4);
        assert!(
            program
                .layout
                .iter()
                .any(|p| p.root == RootType::SamplerHeap && p.user_data == 11)
        );

        // Compact rows still define the resources this variant reads; keyed
        // source rows repair only their overloaded stride/dword fields.
        assert_eq!(program.used.len(), 2);
        assert_eq!(program.used[0].stride, 0x40);
        assert_eq!(program.used[0].dwords, 8);
        assert_eq!(program.used[0].lower_bound, 13);
        assert_eq!(program.used[0].user_data, 8);
        assert_eq!(program.used[1].stride, 0);
        assert_eq!(program.used[1].dwords, 4);

        // Pixel interface rows and system-value state survive. The source's
        // export patch position does not: it refers to different machine code.
        let StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control,
            patches,
        } = &program.io
        else {
            panic!("not a pixel program");
        };
        assert_eq!(inputs.len(), 1);
        assert_eq!((inputs[0].row, inputs[0].mask), (0, 3));
        assert_eq!(*input_addr, 0x111);
        assert_eq!(*db_shader_control, 0x222);
        assert!(patches.is_empty());

        // The merged bytes are input to the ordinary parser and translator,
        // not merely to the test's own decoder.
        victory_shader::emit::translate(&merged).expect("merged pixel shader enters translation");
    }

    #[test]
    fn unresolved_or_invalid_sources_keep_the_compact_only_fallback() {
        let _guard = digest::TEST_LOCK.lock().unwrap();
        let input = GraphicsInput::new();
        let digest: [u8; 16] = input.records[84..100].try_into().expect("16 bytes");
        let source = test_source(digest, &input);

        // A resolver answer is validated, not trusted: malformed bytes and a
        // container carrying another digest are both rejected as donors.
        assert!(source_interface(b"not a container", "pixel", &digest).is_none());
        let mut wrong = source.container.clone();
        let parsed = Container::parse(&wrong).expect("fixture");
        let part_at = parsed.part(FourCC::HASH).expect("HASH").offset;
        wrong[part_at + 8 + 4] ^= 1;
        assert!(source_interface(&wrong, "pixel", &digest).is_none());

        digest::reset_for_test();
        let merged = native_graphics_container("pixel", &input.code, Some(&input.records));
        let parsed = Container::parse(&merged).expect("compact-only container");
        assert!(parsed.part(FourCC::ISG1).is_none());
        assert!(parsed.part(FourCC::OSG1).is_none());
        let dxil = parsed.part(FourCC::DXIL).expect("DXIL");
        let program = &victory_shader::native_programs(dxil.data).expect("FSSM")[0];
        assert_eq!(program.code, input.code);
        assert_eq!(program.used[0].stride, 0x80);
        assert_eq!(program.used[0].dwords, 4);
        assert_eq!(program.layout.len(), 2);
        assert_eq!(program.layout[1].sgprs, 2);
        let StageIo::Ps {
            inputs, patches, ..
        } = &program.io
        else {
            panic!("not a pixel program");
        };
        assert!(inputs.is_empty());
        assert!(patches.is_empty());
    }

    #[test]
    fn zero_sized_graphics_pairs_are_absent_even_with_nonnull_pointers() {
        let input = GraphicsInput::new();
        let mut desc = input.desc();
        desc.state_a.data = std::ptr::dangling::<u8>();
        desc.state_a.size = 0;
        let parsed = read_graphics(&desc).expect("state A is absent, not malformed");
        assert!(parsed.state_a.is_none());

        // Either half of a stage block may be present alone: the records
        // can name the original container even when the code pair is empty.
        let mut desc = input.desc();
        desc.stages[0].records.data = std::ptr::dangling::<u8>();
        desc.stages[0].records.size = 0;
        let parsed = read_graphics(&desc).expect("a code-only stage block");
        let stage = parsed.stages[0].as_ref().expect("stage");
        assert!(stage.code.is_some());
        assert!(stage.records.is_none());
        let mut desc = input.desc();
        desc.stages[0].code.data = std::ptr::dangling::<u8>();
        desc.stages[0].code.size = 0;
        let parsed = read_graphics(&desc).expect("a records-only stage block");
        let stage = parsed.stages[0].as_ref().expect("stage");
        assert!(stage.code.is_none());
        assert!(stage.records.is_some());
    }

    #[test]
    fn malformed_graphics_descriptions_are_rejected() {
        let input = GraphicsInput::new();
        assert!(read_graphics(&input.desc()).is_some());
        let rejected = |desc: &GraphicsDesc| {
            assert!(read_graphics(desc).is_none());
            let device = crate::device::device();
            let mut out = device;
            assert_eq!(
                graphics(device, desc, &PIPELINE_IIDS[0], &mut out),
                E_INVALIDARG
            );
            assert!(out.is_null());
        };
        let mut desc = input.desc();
        desc.state_b.size = 0;
        rejected(&desc);
        let mut desc = input.desc();
        desc.state_b.size = 0x4f;
        rejected(&desc);
        let mut desc = input.desc();
        desc.state_a.size = 421;
        rejected(&desc);
        let mut desc = input.desc();
        desc.stages[0].code.size = 3;
        rejected(&desc);
        let mut desc = input.desc();
        desc.stages[0].code.size = 0;
        desc.stages[0].records.size = 0;
        rejected(&desc);
    }

    #[test]
    fn graphics_com_validation_matrix_matches_compute() {
        let device = crate::device::device();
        let input = GraphicsInput::new();
        let desc = input.desc();
        let deserialize = slot::<GraphicsDeserialize>(device, 0x1c8);
        let mut out = device;
        assert_eq!(
            deserialize(device, std::ptr::null(), &PIPELINE_IIDS[0], &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        let mut out = device;
        assert_eq!(
            deserialize(device, &desc, &[0; 16], &mut out),
            E_NOINTERFACE
        );
        assert!(out.is_null());
        assert_eq!(
            deserialize(device, &desc, &PIPELINE_IIDS[0], std::ptr::null_mut()),
            E_POINTER
        );
    }
}
