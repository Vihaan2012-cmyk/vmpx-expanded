//! Static recovery of VMProtect-packed sections.
//!
//! # Real VMProtect 3.11 packed layout (reverse-engineered from genuine output)
//!
//! When "Pack the output file" is enabled, VMProtect strips the raw bytes of
//! every initialized section of the pre-pack image (`PointerToRawData == 0`,
//! `SizeOfRawData == 0`, `VirtualSize != 0`) and stores each section's bytes as
//! an independent **raw LZMA1 stream** inside the protector's own raw-data
//! section. The loader stub that places them is itself virtualized, so there is
//! **no plaintext descriptor table** (the earlier `PACKER_INFO` model — 8-byte
//! source/destination pairs, plaintext or rotating-key XOR — does not occur in
//! real output and has been removed).
//!
//! Each stream is a header-less LZMA1 stream with the standard VMProtect
//! properties `lc=3, lp=0, pb=2` and an end-of-stream marker. A stream's
//! decompressed length is the destination's original `SizeOfRawData`: usually
//! `VirtualSize` rounded up to `FileAlignment`, but *smaller* for a section with
//! a zero-initialised tail (e.g. `.data`), whose tail the loader zero-fills.
//! Streams are not stored in section order and carry no self-identifying
//! metadata, so they are recovered in two steps ([`enumerate_streams`],
//! [`bind_streams`]):
//!
//! 1. **Enumerate** — every zero-initialised offset in the protector's raw-data
//!    sections is probed, and each genuine EOS-terminated stream's exact length
//!    is found by [`stream_length`] (a monotone EOS-boundary binary search
//!    confirmed by [`section_stream_matches`]). `lzma-rs` decodes in multi-byte
//!    packets and buffers internally, so a prefix of a longer stream also
//!    decodes a shorter section's size cleanly; the EOS-boundary test is what
//!    pins each stream to its *one* true length.
//! 2. **Bind** — destinations are served smallest-rounded-size first (ties by
//!    RVA) and each claims the largest unclaimed stream that fits (ties by lowest
//!    file offset). This recovers the unique matching when sizes are distinct and
//!    keeps a section's own stream with it when a larger section stores fewer
//!    initialized bytes.
//!
//! # Soundness
//!
//! The number of genuine streams must equal the number of destinations, and
//! every destination must receive a stream no larger than its rounded size, or
//! the file is rejected. Each placed stream is a validated EOS-terminated LZMA1
//! stream, and the rebuilt image must reparse in memory and (via
//! `--conventional`) pass loader validation. The only residual, non-provable
//! choices — pairing equal-sized sections, and which shorter stream fills a
//! section with a zero-initialised tail — are surfaced as report warnings rather
//! than guessed silently. Any count/size/range/decode mismatch fails closed with
//! a precise error.

#![allow(clippy::doc_markdown)]

use std::{
    collections::HashMap,
    io::{self, BufRead, Read, Write},
};

use serde::Serialize;
use thiserror::Error;
use vmpx_pe::{FileOffset, PeError, PeImage, Rva, Section};

mod lzma_decode;
pub use lzma_decode::{
    LzmaState, decode_lzma1, decode_lzma1_snapshot, decode_lzma1_snapshot_at_input, resume_lzma1,
    with_decode,
};

pub mod crc_forge;

/// Decode a raw VMProtect LZMA1 section stream with the native decoder, bounded
/// by `cap` output bytes. `properties[0]` packs lc/lp/pb the standard way.
fn decode_native(properties: [u8; 5], payload: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    let props = u32::from(properties[0]);
    let (lc, lp, pb) = (props % 9, (props / 9) % 5, props / 45);
    decode_lzma1(payload, cap, lc, lp, pb)
        .map(|(out, _consumed)| out)
        .map_err(str::to_string)
}

/// Full decode of a *promoted* candidate using lzma-rust2's optimised range
/// decoder, which is materially faster than the crate's own decoder on large
/// streams. This is called only for candidates that already passed the cheap
/// custom-decoder prefix probe (i.e. genuine streams), so the per-call
/// dictionary allocation is paid roughly once per real stream, never per probe
/// -- the 64 MiB-dict-per-call cost that rules lzma-rust2 out of the probe scan
/// is a non-issue for the handful of final decodes.
///
/// Decodes a raw header-less LZMA1 stream to its EOS marker. Returns the
/// decompressed bytes and the number of compressed input bytes consumed (tight
/// to the stream's end, lookahead removed), or `None` on any fault or on an
/// output that runs past `max` with no marker (i.e. not a bounded section
/// stream). Byte-for-byte equivalent to [`decode_lzma1`] on genuine streams.
fn decode_full_fast(
    payload: &[u8],
    max: usize,
    lc: u32,
    lp: u32,
    pb: u32,
) -> Option<(Vec<u8>, usize)> {
    use lzma_rust2::{Action, LzmaStream, Status};
    // A back-reference can never point past the output produced so far, and the
    // output is bounded by `max`, so a window of `max` decodes correctly while
    // avoiding the protector's full 64 MiB dictionary allocation on smaller
    // sections. (Capped at the protector's real 64 MiB dict.)
    let dict = u32::try_from(max.min(0x0400_0000))
        .unwrap_or(0x0400_0000)
        .max(1 << 12);
    // The uncompressed size is unknown during locate, so decode to the EOS
    // marker (u64::MAX = size unknown).
    let mut stream = LzmaStream::new(u64::MAX, lc, lp, pb, dict, None).ok()?;
    let full_cap = max.saturating_add(LZMA_PACKET_SLACK);
    let mut out: Vec<u8> = Vec::new();
    let mut scratch = [0u8; 256 * 1024];
    let mut in_pos = 0usize;
    loop {
        // The full remaining payload is always available, so `Finish` is
        // truthful; the output buffer is what bounds each pass.
        let r = stream
            .process(&payload[in_pos..], &mut scratch, Action::Finish)
            .ok()?;
        in_pos += r.bytes_consumed;
        out.extend_from_slice(&scratch[..r.bytes_produced]);
        if out.len() > full_cap {
            return None; // ran past the bound with no EOS -> not a section stream
        }
        match r.status {
            Status::StreamEnd => break,
            // No progress and not finished: malformed, or needs input we don't
            // have (the payload is already the whole remainder).
            Status::Ok if r.bytes_consumed == 0 && r.bytes_produced == 0 => return None,
            Status::Ok => {}
        }
    }
    // The range coder reads a few bytes of lookahead past the real end; trim
    // them so the consumed length is tight to the stream boundary (the fast
    // scan's stream-to-stream chaining keys off this).
    let consumed = in_pos.saturating_sub(stream.unused_input().len());
    Some((out, consumed))
}

/// Encode `data` as a raw header-less VMProtect LZMA1 stream at reference ratio
/// (BT4 match finder + optimal parse). The `lc`/`lp`/`pb` and `dict_size` come
/// from the recovered packer table (`PackerTable::lzma_properties`), so this is
/// generalisable across samples -- nothing is hardcoded to one binary.
///
/// `end_marker` controls the 6-byte LZMA end-of-stream marker. VMProtect streams
/// are size-delimited -- the loader stores each decompressed size in its packer
/// table and decodes exactly that many bytes -- so the real VMProtect stream shape
/// has NO end marker. Pass `false` to match it (and recover ~6 bytes per stream
/// for an in-place rewrite); `true` keeps the self-terminating shape for callers
/// that need it.
///
/// # Errors
/// If the encoder fails to produce a stream.
pub fn encode_lzma1(
    data: &[u8],
    lc: u32,
    lp: u32,
    pb: u32,
    dict_size: u32,
) -> Result<Vec<u8>, String> {
    encode_lzma1_opt(data, lc, lp, pb, dict_size, true)
}

/// `encode_lzma1` with explicit control of the end-of-stream marker. See
/// `encode_lzma1`.
///
/// # Errors
/// If the encoder fails to produce a stream.
pub fn encode_lzma1_opt(
    data: &[u8],
    lc: u32,
    lp: u32,
    pb: u32,
    dict_size: u32,
    end_marker: bool,
) -> Result<Vec<u8>, String> {
    use lzma_rust2::{EncodeMode, LzmaOptions, LzmaWriter, MfType};
    let mut opts = LzmaOptions::with_preset(9);
    opts.lc = lc;
    opts.lp = lp;
    opts.pb = pb;
    opts.dict_size = dict_size.max(1 << 12);
    opts.mode = EncodeMode::Normal;
    opts.mf = MfType::Bt4;
    opts.nice_len = LzmaOptions::NICE_LEN_MAX; // 273 -- the "extreme" nice length
    let mut out = Vec::new();
    {
        let mut w = LzmaWriter::new_no_header(&mut out, &opts, end_marker).map_err(|e| e.to_string())?;
        w.write_all(data).map_err(|e| e.to_string())?;
        w.finish().map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// Outcome of repacking an image back into a packed PE: which streams were
/// rewritten in place, and which overflowed their original slot.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RepackReport {
    /// (section, destination RVA, recompressed byte length) written in place.
    pub rewritten: Vec<(String, u32, u32)>,
    /// (section, destination RVA, our length, original slot length) -- overflowed
    /// the original slot and was NOT written (the loader is virtualized, so an
    /// overflowing stream cannot be re-pointed in place).
    pub overflowed: Vec<(String, u32, u32, u32)>,
    /// File-offset ranges `[start, end)` of zeroed slot tails left after a stream
    /// recompressed smaller than its slot. The LZMA decoder stops at the
    /// decompressed size, so these bytes are never interpreted -- free "donor"
    /// bytes a CRC forge can set to any value, each covered by the self-check.
    pub free_tails: Vec<(usize, usize)>,
}

/// Repack a (possibly edited) mapped `image` back into the original packed PE,
/// recompressing EVERY recovered stream and writing each back at its original
/// file offset when the recompressed stream fits the original slot. The loader
/// decodes until EOS, so an equal-or-smaller stream in the same slot needs no
/// table/offset fix (there is no descriptor table). Overflowing streams are
/// reported, not written.
///
/// `original` is the packed PE; `image` is the full mapped image (SizeOfImage
/// bytes) with any edits applied at section destination RVAs.
///
/// # Errors
/// If the PE cannot be parsed/unpacked, the image is too small for a block, or a
/// stream fails to decode/encode.
pub fn repack_in_place(original: &[u8], image: &[u8]) -> Result<(Vec<u8>, RepackReport), String> {
    // VMPX_REPACK_ONLY=<section_name>: rewrite ONLY that stream (back-compat env).
    let only = std::env::var("VMPX_REPACK_ONLY").ok();
    let filter = only.as_ref().map(std::slice::from_ref);
    repack_streams(original, image, filter)
}

/// Repack `image` into the packed PE, recompressing only the streams whose
/// section name is in `only` (or every stream when `only` is `None`). Leaves
/// every other stream's original compressed bytes byte-identical -- the minimal
/// file diff needed for a targeted edit, which keeps CRC-forging cheap.
///
/// # Errors
/// If the PE cannot be parsed/unpacked, the image is too small for a block, or a
/// stream fails to decode/encode.
pub fn repack_streams(
    original: &[u8],
    image: &[u8],
    only: Option<&[String]>,
) -> Result<(Vec<u8>, RepackReport), String> {
    let pe = PeImage::parse(original).map_err(|e| e.to_string())?;
    let unpacked = unpack_to_mapped_image(original, UnpackLimits::default()).map_err(|e| e.to_string())?;
    let props = unpacked.report.packer_table.lzma_properties;
    let (lc, lp, pb) = lzma_lclppb(props);
    let dict = lzma_dict_size(props);

    let mut out = original.to_vec();
    let mut report = RepackReport::default();
    for block in &unpacked.report.blocks {
        if let Some(names) = only
            && !names.iter().any(|n| *n == block.section_name)
        {
            continue;
        }
        let dst = block.destination_rva.0 as usize;
        let dlen = block.decompressed_size as usize;
        let section_bytes = image
            .get(dst..dst + dlen)
            .ok_or_else(|| format!("image too small for block at dest {:#x}", block.destination_rva.0))?;
        let file_offset = pe.rva_to_file_offset(block.source_rva).map_err(|e| e.to_string())?.0 as usize;
        // Original slot length = bytes the original stream consumes.
        let (_, slot) = decode_lzma1(
            original.get(file_offset..).ok_or("source offset past end")?,
            dlen,
            lc,
            lp,
            pb,
        )
        .map_err(str::to_string)?;
        // VMProtect streams are size-delimited (no EOS marker); match that shape
        // so the recompressed stream fits the original slot. Diagnostic toggles:
        // VMPX_REPACK_EOS=1 re-adds the EOS marker; VMPX_REPACK_NO_TAILZERO=1 skips
        // clearing the slot tail.
        let eos = std::env::var("VMPX_REPACK_EOS").is_ok();
        let no_tailzero = std::env::var("VMPX_REPACK_NO_TAILZERO").is_ok();
        let recompressed = encode_lzma1_opt(section_bytes, lc, lp, pb, dict, eos)?;
        let name = block.section_name.clone();
        if recompressed.len() <= slot {
            if !no_tailzero {
                out.get_mut(file_offset..file_offset + slot)
                    .ok_or("slot write out of range")?
                    .fill(0); // clear the whole original slot first
            }
            out.get_mut(file_offset..file_offset + recompressed.len())
                .ok_or("slot write out of range")?
                .copy_from_slice(&recompressed);
            report.rewritten.push((name, block.destination_rva.0, u32::try_from(recompressed.len()).unwrap_or(0)));
            // The zeroed tail [recompressed.len(), slot) is free donor space.
            if recompressed.len() < slot {
                report.free_tails.push((file_offset + recompressed.len(), file_offset + slot));
            }
        } else {
            report.overflowed.push((
                name,
                block.destination_rva.0,
                u32::try_from(recompressed.len()).unwrap_or(0),
                u32::try_from(slot).unwrap_or(0),
            ));
        }
    }
    Ok((out, report))
}

/// Split `properties[0]` into `(lc, lp, pb)` the standard LZMA way.
#[must_use]
pub fn lzma_lclppb(properties: [u8; 5]) -> (u32, u32, u32) {
    let props = u32::from(properties[0]);
    (props % 9, (props / 9) % 5, props / 45)
}

/// Dictionary size from `properties[1..5]` (little-endian).
#[must_use]
pub fn lzma_dict_size(properties: [u8; 5]) -> u32 {
    u32::from_le_bytes([properties[1], properties[2], properties[3], properties[4]])
}

const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
/// Standard VMProtect packer LZMA properties: `lc=3, lp=0, pb=2`, 64 MiB dict.
const VMPROTECT_LZMA_PROPERTIES: [u8; 5] = [0x5D, 0x00, 0x00, 0x00, 0x04];
const MAX_PACKED_SECTIONS: usize = 256;
/// Upper bound on genuine streams enumerated before declaring the layout
/// unrecoverable.
const MAX_STREAMS: usize = 1024;
/// A single LZMA match emits at most 273 bytes; sinks get this slack so a final
/// packet overshoot never trips a spurious cap error.
const LZMA_PACKET_SLACK: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct UnpackLimits {
    pub max_image_size: usize,
    pub max_packed_sections: usize,
}

impl Default for UnpackLimits {
    fn default() -> Self {
        Self {
            max_image_size: 2 * 1024 * 1024 * 1024,
            max_packed_sections: MAX_PACKED_SECTIONS,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PackerLayoutKind {
    /// Real VMProtect 3.x layout: one header-less raw LZMA1 stream per section.
    RawLzma1Sections,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct PackerEntry {
    pub source_rva: Rva,
    pub destination_rva: Rva,
    pub decompressed_size: u32,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct PackerTable {
    pub kind: PackerLayoutKind,
    pub file_offset: FileOffset,
    pub lzma_properties: [u8; 5],
    pub entries: Vec<PackerEntry>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct UnpackedBlock {
    pub section_index: usize,
    pub section_name: String,
    pub source_rva: Rva,
    pub destination_rva: Rva,
    pub section_virtual_size: u32,
    pub destination_capacity: u32,
    pub decompressed_size: u32,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct UnpackReport {
    pub schema_version: u32,
    pub input_size: u64,
    pub output_size: u64,
    pub packed_sections: usize,
    pub packer_table: PackerTable,
    pub blocks: Vec<UnpackedBlock>,
    pub in_memory_reparsed: bool,
    pub disk_reparsed: bool,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct UnpackResult {
    pub image: Vec<u8>,
    pub report: UnpackReport,
}

#[derive(Debug, Error)]
pub enum UnpackError {
    #[error("[pe] {0}")]
    Pe(#[from] PeError),

    #[error("[locate] {0}")]
    Locate(String),

    #[error("[decompress] block {block} ({section}): {message}")]
    Decompress {
        block: usize,
        section: String,
        message: String,
    },

    #[error("[reconstruct] {0}")]
    Reconstruct(String),
}

fn round_up(value: u32, align: u32) -> Option<u32> {
    if align <= 1 {
        return Some(value);
    }
    let blocks = value.checked_add(align - 1)? / align;
    blocks.checked_mul(align)
}

fn lzma_source_offset(pe: &PeImage<'_>, rva: Rva) -> Option<usize> {
    let raw = usize::try_from(pe.rva_to_file_offset(rva).ok()?.0).ok()?;
    (pe.data().get(raw) == Some(&0)).then_some(raw)
}

#[cfg(test)]
struct BoundedWriter<'a> {
    destination: &'a mut [u8],
    written: usize,
}

#[cfg(test)]
impl Write for BoundedWriter<'_> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let remaining = self.destination.len().saturating_sub(self.written);
        if buffer.len() > remaining {
            return Err(io::Error::new(
                io::ErrorKind::FileTooLarge,
                "decompressed block exceeds destination section",
            ));
        }
        let end = self.written + buffer.len();
        self.destination[self.written..end].copy_from_slice(buffer);
        self.written = end;
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A capped sink that counts bytes and refuses to exceed `cap`.
struct CountingWriter {
    written: usize,
    cap: usize,
}

impl Write for CountingWriter {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if self.written + buffer.len() > self.cap {
            return Err(io::Error::new(io::ErrorKind::FileTooLarge, "cap exceeded"));
        }
        self.written += buffer.len();
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Presents a synthesized 13-byte LZMA header (`properties` + little-endian
/// `declared_size`) followed by `payload`, without copying the payload.
struct HeaderPayloadReader<'a> {
    header: [u8; 13],
    payload: &'a [u8],
    position: usize,
}

impl<'a> HeaderPayloadReader<'a> {
    fn new(properties: [u8; 5], declared_size: u64, payload: &'a [u8]) -> Self {
        let mut header = [0_u8; 13];
        header[..5].copy_from_slice(&properties);
        header[5..].copy_from_slice(&declared_size.to_le_bytes());
        Self {
            header,
            payload,
            position: 0,
        }
    }
}

impl Read for HeaderPayloadReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let available = self.fill_buf()?;
        let count = available.len().min(buffer.len());
        buffer[..count].copy_from_slice(&available[..count]);
        self.consume(count);
        Ok(count)
    }
}

impl BufRead for HeaderPayloadReader<'_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.position < self.header.len() {
            return Ok(&self.header[self.position..]);
        }
        let payload_position = self.position - self.header.len();
        Ok(self.payload.get(payload_position..).unwrap_or_default())
    }

    fn consume(&mut self, amount: usize) {
        let total = self.header.len().saturating_add(self.payload.len());
        self.position = self.position.saturating_add(amount).min(total);
    }
}

fn decode_into<W: Write>(
    properties: [u8; 5],
    declared_size: u64,
    payload: &[u8],
    output: &mut W,
) -> Result<(), String> {
    let mut input = HeaderPayloadReader::new(properties, declared_size, payload);
    let options = lzma_rs::decompress::Options {
        unpacked_size: lzma_rs::decompress::UnpackedSize::ReadFromHeader,
        memlimit: Some(256 * 1024 * 1024),
        allow_incomplete: false,
    };
    lzma_rs::lzma_decompress_with_options(&mut input, output, &options).map_err(|e| e.to_string())
}

/// Decode a header-less raw LZMA1 stream at `payload` under an explicit
/// `declared` size, returning the number of bytes produced (output is bounded
/// by `cap`).
fn decode_measured(
    properties: [u8; 5],
    declared: u64,
    payload: &[u8],
    cap: usize,
) -> Result<usize, String> {
    let mut sink = CountingWriter { written: 0, cap };
    decode_into(properties, declared, payload, &mut sink).map(|()| sink.written)
}

/// Validate a candidate stream start at `payload` in a single decode, returning
/// its `(decompressed length, compressed bytes consumed)` when it is a real raw
/// LZMA1 stream ending in an end-of-stream marker at a `file_alignment`-multiple
/// length within `max`. The compressed extent lets the enumerator skip the
/// stream's interior (whose every zero byte is a non-starting candidate).
/// Cheap prefilter window: a non-stream almost always faults (an LZ distance
/// exceeds the dictionary) within a few KiB of range-decoding, so a short probe
/// rejects the overwhelming majority at a fraction of a full section-sized decode.
const PROBE_PREFIX_DEFAULT: usize = 16 * 1024;

fn probe_prefix() -> usize {
    use std::sync::OnceLock;
    static P: OnceLock<usize> = OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("VMPX_PROBE_PREFIX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(PROBE_PREFIX_DEFAULT)
    })
}

/// Minimum high-entropy bytes (>= 0x80) required in the first 32 of a candidate
/// for the fast-path entropy pre-filter. Default 8; tunable for sweeps.
fn min_high_bytes() -> usize {
    use std::sync::OnceLock;
    static M: OnceLock<usize> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("VMPX_MIN_HIGH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
    })
}

fn stream_at(payload: &[u8], file_alignment: usize, max: usize) -> Option<(usize, usize)> {
    // The exhaustive scan is the sound fallback, so it never applies the entropy
    // heuristic -- it must be able to recover a genuine stream the fast path's
    // heuristic skipped.
    stream_at_full(payload, file_alignment, max, false).map(|(length, consumed, _)| (length, consumed))
}

/// Like [`stream_at`], but also returns the decoded bytes so the caller can cache
/// them and avoid a second decode in the placement phase. `heuristic` enables the
/// entropy pre-filter (fast path only); the exhaustive fallback passes `false`.
fn stream_at_full(
    payload: &[u8],
    file_alignment: usize,
    max: usize,
    heuristic: bool,
) -> Option<(usize, usize, Vec<u8>)> {
    if payload.first() != Some(&0) || file_alignment == 0 || payload.len() < 5 {
        return None;
    }
    // Free structural pre-check (no decode): an LZMA1 stream's *first* operation is
    // always a literal -- a match is impossible with empty output history -- so the
    // first `is_match` bit must decode to 0. With the initial range (0xFFFF_FFFF)
    // and probability (K_BIT_MODEL_TOTAL/2 = 1024), that bit is 0 iff the initial
    // range-coder code (payload[1..5], big-endian) is below the bound
    // (0xFFFF_FFFF >> 11) * 1024 = 0x7FFF_FC00. This rejects ~half of all zero-byte
    // candidates (any with the code's top bit effectively set) with a 4-byte
    // compare, cutting the dominant gap-scan decode cost in half. It is sound: a
    // genuine stream always passes.
    const FIRST_LITERAL_BOUND: u32 = (0xFFFF_FFFFu32 >> 11) * 1024;
    let code = u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]);
    if code >= FIRST_LITERAL_BOUND {
        return None;
    }
    // Entropy pre-check (no decode): a genuine LZMA1 compressed stream is
    // high-entropy -- roughly half of its bytes have the top bit set. The dominant
    // scan cost is candidates that sit in the protector's inter-stream gaps, which
    // are low-entropy string / symbol tables (ASCII, top bit clear); decoded as
    // LZMA they produce ~2 KiB of plausible literals before faulting. Requiring a
    // minimum count of high bytes in the first window rejects those for a 32-byte
    // scan instead of a multi-KiB decode. Real streams clear it comfortably
    // (observed >= 11 here); this is a heuristic, so the exhaustive fallback still
    // recovers any genuine stream it skips.
    const ENTROPY_WINDOW: usize = 32;
    if heuristic && payload.len() >= 1 + ENTROPY_WINDOW {
        let highs = payload[1..=ENTROPY_WINDOW].iter().filter(|&&b| b >= 0x80).count();
        if highs < min_high_bytes() {
            return None;
        }
    }
    let (lc, lp, pb) = lzma_lclppb(VMPROTECT_LZMA_PROPERTIES);
    let full_cap = max.saturating_add(LZMA_PACKET_SLACK);
    // The crate's own LZMA1 decoder writes incrementally and *returns at the EOS
    // marker* with the decompressed bytes and the compressed input consumed, so a
    // single decode yields the stream's exact length: it stops below `cap` only on
    // EOS (a non-stream faults, or runs to `cap` with no marker -> `length > max`).
    // That makes the old double-decode EOS-pin (`section_stream_matches`, needed
    // only for `lzma-rs`'s buffering) redundant.
    //
    // Prefilter: probe a short prefix first. A bad-distance fault rejects cheaply;
    // a short real stream hits its EOS inside the prefix and is validated here (no
    // re-decode); a longer candidate reaches the prefix cap and is promoted to the
    // full decode below. Crucially both probes decode into a thread-local reusable
    // buffer (`with_decode`): a rejected candidate allocates nothing, and only an
    // accepted stream copies its bytes out. The enumeration fires hundreds of
    // thousands of probes, so this is what lets the scan actually parallelize.
    let prefix = probe_prefix().min(full_cap);
    let valid = |length: usize| length > 0 && length <= max && length % file_alignment == 0;
    let decided = with_decode(payload, prefix, lc, lp, pb, |r| match r {
        // EOS inside the prefix: the whole (short) stream decoded here.
        Ok((out, consumed)) if out.len() < prefix => {
            Some(valid(out.len()).then(|| (out.len(), consumed, out.to_vec())))
        }
        Ok(_) => None,              // reached the prefix cap with no EOS -> promote
        Err(_) => Some(None),       // faulted -> not a stream start
    });
    if let Some(result) = decided {
        return result;
    }
    // Promoted to a full decode: this candidate is a genuine stream (it passed
    // the prefix probe without faulting). Decode it with lzma-rust2's faster
    // range decoder -- the dictionary allocation here is paid only for real
    // streams, not probes.
    decode_full_fast(payload, max, lc, lp, pb)
        .and_then(|(out, consumed)| valid(out.len()).then_some((out.len(), consumed, out)))
}

/// Structural test: does `payload` begin a raw LZMA1 stream whose EOS marker
/// sits *exactly* at `size` bytes, i.e. a stream that reconstructs a section of
/// exactly that size?
///
/// `lzma-rs` emits output in multi-byte packets and accumulates it internally,
/// so an output cap cannot bound a decode and a *prefix* of a larger stream
/// still decodes `size` bytes cleanly. The EOS boundary is pinned with two
/// decodes:
/// 1. a `size`-byte decode produces exactly `size` bytes — the final data
///    packet lands on `size` (so the stream is at least `size` long);
/// 2. a `size + 1` decode fails *reporting the end-of-stream marker* — proving
///    the stream ends at `size`. A prefix of a longer stream instead decodes
///    further (succeeds, or overshoots with a size-mismatch error) and a
///    non-stream faults on an LZ distance; none of these name the EOS marker.
fn section_stream_matches(properties: [u8; 5], payload: &[u8], size: usize) -> bool {
    if payload.first() != Some(&0) {
        return false;
    }
    if decode_measured(properties, size as u64, payload, size) != Ok(size) {
        return false;
    }
    matches!(
        decode_measured(properties, size as u64 + 1, payload, size + 512),
        Err(message) if message.contains("end-of-stream marker")
    )
}

/// Virtual-only initialized sections: the decompression destinations.
fn packed_sections(pe: &PeImage<'_>, limit: usize) -> Result<Vec<Section>, UnpackError> {
    let sections: Vec<_> = pe
        .sections
        .iter()
        .filter(|section| {
            section.pointer_to_raw_data.0 == 0
                && section.size_of_raw_data == 0
                && section.virtual_size != 0
                && section.characteristics & IMAGE_SCN_CNT_UNINITIALIZED_DATA == 0
        })
        .cloned()
        .collect();
    if sections.is_empty() {
        return Err(UnpackError::Locate(
            "no initialized virtual-only destination sections were found".to_owned(),
        ));
    }
    if sections.len() > limit {
        return Err(UnpackError::Locate(format!(
            "{} packed-section candidates exceed limit {limit}",
            sections.len()
        )));
    }
    Ok(sections)
}

/// File ranges of the protector's raw-data sections (where streams live).
fn raw_data_ranges(pe: &PeImage<'_>) -> Vec<(usize, usize)> {
    let len = pe.data().len();
    pe.sections
        .iter()
        .filter(|s| s.pointer_to_raw_data.0 != 0 && s.size_of_raw_data != 0)
        .filter_map(|s| {
            let start = usize::try_from(s.pointer_to_raw_data.0).ok()?;
            let end = start
                .checked_add(usize::try_from(s.size_of_raw_data).ok()?)?
                .min(len);
            (start < end).then_some((start, end))
        })
        .collect()
}

/// Capacity (bytes) available at `section` before the next section / image end.
fn destination_capacity(pe: &PeImage<'_>, section: &Section) -> Option<u32> {
    let next = pe
        .sections
        .iter()
        .filter_map(|c| (c.virtual_address.0 > section.virtual_address.0).then_some(c.virtual_address.0))
        .min()
        .unwrap_or(pe.optional.size_of_image);
    next.checked_sub(section.virtual_address.0)
}


/// Fast enumeration: VMProtect concatenates all streams back-to-back in one
/// high-entropy raw section. Probe that container *first* (ranges ordered by
/// ascending zero-density, so the compressed blob precedes zero-padded sections
/// like `.rdata`/`.data`), chain each stream to the next by its consumed extent,
/// and stop the instant `expected` streams are found. The zero-flood in
/// uncompressed sections is never probed because early-termination fires first.
///
/// Returns `None` if the fast path does not yield exactly `expected` streams, so
/// the caller falls back to the exhaustive scan — correctness is never traded for
/// speed.
fn enumerate_fast(
    pe: &PeImage<'_>,
    file_alignment: usize,
    max: usize,
    expected: usize,
) -> Option<Vec<(usize, u32, Vec<u8>)>> {
    use rayon::prelude::*;
    if expected == 0 {
        return None;
    }
    let data = pe.data();
    // Pick the packed container: the raw section with the lowest zero-density
    // (random compressed bytes, ~1/256 zeros) sorts before zero-padded
    // uncompressed sections. VMProtect concatenates every stream in this one
    // section, so all `expected` streams live inside it.
    let mut ranges = raw_data_ranges(pe);
    ranges.sort_by_key(|&(start, end)| {
        let span = end.saturating_sub(start);
        if span == 0 {
            return u64::MAX;
        }
        let zeros = data[start..end].iter().filter(|&&b| b == 0).count() as u64;
        zeros.saturating_mul(1_000_000) / span as u64
    });
    let (c_start, c_end) = *ranges.first()?;
    let span = c_end.saturating_sub(c_start);
    if span == 0 {
        return None;
    }

    // Multithreaded container-split: each thread owns a chunk and finds every
    // stream whose START falls in its chunk, chaining stream-to-stream and
    // decoding each exactly once. A thread that begins mid-stream scans forward
    // (cheap prefilter rejects) to the first clean start in its chunk; a straddling
    // stream is owned by the chunk its start lies in, so there is no double-claim.
    let threads = std::env::var("VMPX_UNPACK_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| rayon::current_num_threads())
        .max(1);
    let chunk = span.div_ceil(threads).max(1);
    let probe_count = std::sync::atomic::AtomicUsize::new(0);
    let mut streams: Vec<(usize, u32, usize, Vec<u8>)> = (0..threads)
        .into_par_iter()
        .flat_map_iter(|i| {
            let cs = c_start + i * chunk;
            let ce = (cs + chunk).min(c_end);
            let mut local: Vec<(usize, u32, usize, Vec<u8>)> = Vec::new();
            let mut probes = 0usize;
            if cs >= c_end {
                return local.into_iter();
            }
            let mut off = cs;
            while off < ce {
                if data[off] != 0 {
                    off += 1;
                    continue;
                }
                probes += 1;
                match stream_at_full(&data[off..], file_alignment, max, true) {
                    Some((length, consumed, bytes)) => {
                        if let Ok(len32) = u32::try_from(length) {
                            local.push((off, len32, consumed, bytes));
                        }
                        // Chain past this stream's compressed interior; a small
                        // margin guards the range coder's few-byte lookahead, so the
                        // scan re-finds the abutting next stream's leading zero.
                        off = off
                            .saturating_add(consumed.saturating_sub(file_alignment))
                            .max(off + 1);
                    }
                    None => off += 1,
                }
            }
            probe_count.fetch_add(probes, std::sync::atomic::Ordering::Relaxed);
            local.into_iter()
        })
        .collect();

    streams.sort_by_key(|&(off, _, _, _)| off);
    streams.dedup_by_key(|&mut (off, _, _, _)| off);

    if std::env::var_os("VMPX_PROFILE_UNPACK").is_some() {
        let probes = probe_count.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "[unpack] enumerate_fast: {threads} threads, {probes} probes over container [{c_start:#X},{c_end:#X}) -> {} streams (expected {expected})",
            streams.len()
        );
    }

    let streams: Vec<(usize, u32, Vec<u8>)> =
        streams.into_iter().map(|(o, l, _, b)| (o, l, b)).collect();
    (streams.len() == expected).then_some(streams)
}

/// Enumerates every genuine EOS-terminated raw LZMA1 stream (with its exact
/// decompressed length) in the protector's raw-data sections.
fn enumerate_exhaustive(
    pe: &PeImage<'_>,
    file_alignment: usize,
    max: usize,
) -> Result<Vec<(usize, u32)>, UnpackError> {
    let data = pe.data();
    // A raw LZMA1 stream starts with a zero byte (the range coder's ignored first
    // byte), so every zero byte in the packed region is a candidate start. The old
    // path validated ALL of them (each a trial decode, re-decoding from the start
    // in a binary search) -- and the overwhelming majority are zero bytes INSIDE a
    // real stream's compressed data, which never validate but are expensive to
    // reject. Instead, walk candidates in file order and, once a real stream
    // validates, SKIP past its compressed extent: its interior zero bytes cannot
    // start another (distinct streams do not overlap), so they need no probe. This
    // turns ~N probes (N = every zero byte) into ~(number of streams) decodes.
    let ranges = raw_data_ranges(pe);
    let mut candidates: Vec<usize> = ranges
        .iter()
        .flat_map(|&(start, end)| (start..end).filter(|&o| data[o] == 0))
        .collect();
    candidates.sort_unstable();
    let n_candidates = candidates.len();

    let mut streams: Vec<(usize, u32)> = Vec::new();
    let mut skip_to = 0usize;
    let mut probes = 0usize;
    for &offset in &candidates {
        if offset < skip_to {
            continue;
        }
        probes += 1;
        let Some((length, consumed)) = stream_at(&data[offset..], file_alignment, max) else {
            continue;
        };
        let Ok(len32) = u32::try_from(length) else { continue };
        streams.push((offset, len32));
        // Skip this stream's compressed interior; a small margin guards against the
        // range coder's few-byte lookahead so an abutting next stream is not missed.
        skip_to = offset.saturating_add(consumed.saturating_sub(file_alignment));
        if streams.len() > MAX_STREAMS {
            return Err(UnpackError::Locate(
                "too many candidate LZMA1 streams - layout is unrecoverable".to_owned(),
            ));
        }
    }
    // Deterministic order (ties in the greedy matcher break by file offset).
    streams.sort_unstable();
    if std::env::var_os("VMPX_PROFILE_UNPACK").is_some() {
        eprintln!(
            "[unpack] enumerate_streams: {n_candidates} zero-byte candidates, {probes} probed (rest skipped as stream interiors) -> {} streams",
            streams.len()
        );
    }
    Ok(streams)
}

/// Greedy claim of the largest unclaimed stream whose length is `<= bound` (ties
/// broken by lowest file offset). Returns the chosen stream index, or `None`.
fn claim_largest_fitting(streams: &[(usize, u32)], claimed: &[bool], bound: u32) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (si, &(_, length)) in streams.iter().enumerate() {
        if claimed[si] || length > bound {
            continue;
        }
        best = Some(match best {
            Some(b) if (streams[b].1, streams[si].0) >= (length, streams[b].0) => b,
            _ => si,
        });
    }
    best
}

/// Assigns one stream to each destination, returning the stream index bound to
/// each destination (parallel to `targets`/`caps`/`vas`) or `Err(di)` for a
/// destination with no fitting stream. Pure matching core of [`bind_streams`].
///
/// **Pass 1 (tight):** destinations are served in ascending rounded-size order
/// (`targets`, ties by ascending RVA `vas`) and each claims the largest unclaimed
/// stream no larger than its rounded `VirtualSize` — the greedy that recovers the
/// unique matching when sizes are distinct, and that keeps a section's own stream
/// with it when a larger section stores fewer initialized bytes (a
/// zero-initialised tail, so its stream is *smaller* than its rounded size).
///
/// **Pass 2 (capacity fallback):** a section whose original `SizeOfRawData`
/// carried raw padding *beyond* `VirtualSize` stores a stream *larger* than its
/// rounded `VirtualSize` (real output: `.rdata`, whose stream fills its mapped
/// slot to the next section). Pass 1 leaves such a section unmatched; it then
/// claims the largest unclaimed stream that still physically fits its mapped slot
/// (`<= caps[di]`), smallest-capacity-first. A stream fitting no remaining
/// capacity fails closed.
fn assign_streams(
    targets: &[u32],
    caps: &[u32],
    vas: &[u32],
    streams: &[(usize, u32)],
) -> Result<Vec<usize>, usize> {
    let count = targets.len();
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&i| (targets[i], vas[i]));
    let mut claimed = vec![false; streams.len()];
    let mut assigned: Vec<Option<usize>> = vec![None; count];
    for &di in &order {
        if let Some(si) = claim_largest_fitting(streams, &claimed, targets[di]) {
            claimed[si] = true;
            assigned[di] = Some(si);
        }
    }
    let mut leftover: Vec<usize> = order.iter().copied().filter(|&di| assigned[di].is_none()).collect();
    leftover.sort_by_key(|&di| (caps[di], vas[di]));
    for &di in &leftover {
        let si = claim_largest_fitting(streams, &claimed, caps[di]).ok_or(di)?;
        claimed[si] = true;
        assigned[di] = Some(si);
    }
    Ok(assigned.into_iter().map(|a| a.expect("every destination assigned")).collect())
}

/// Binds enumerated streams to destinations via [`assign_streams`], then surfaces
/// the residual, non-provable choices as warnings: a capacity-fallback bind (a
/// stream larger than its section's rounded `VirtualSize`), equal-sized section
/// groups (ordering heuristic), and a zero-initialised tail (a stream smaller
/// than its section). An unequal count, or a destination with no fitting stream,
/// fails closed.
fn bind_streams(
    pe: &PeImage<'_>,
    destinations: &[Section],
    targets: &[u32],
    caps: &[u32],
    streams: &[(usize, u32)],
) -> Result<(Vec<PackerEntry>, Vec<String>), UnpackError> {
    if streams.len() != destinations.len() {
        return Err(UnpackError::Locate(format!(
            "found {} raw LZMA1 stream(s) for {} destination section(s) - layout is ambiguous",
            streams.len(),
            destinations.len()
        )));
    }
    let vas: Vec<u32> = destinations.iter().map(|s| s.virtual_address.0).collect();
    let assigned = assign_streams(targets, caps, &vas, streams).map_err(|di| {
        UnpackError::Locate(format!(
            "destination {} (rounded size {:#X}, capacity {:#X}) has no fitting LZMA1 stream",
            destinations[di].name, targets[di], caps[di]
        ))
    })?;

    let mut warnings = Vec::new();
    // Capacity-fallback binds: stream longer than the section's rounded VirtualSize.
    for (di, section) in destinations.iter().enumerate() {
        let length = streams[assigned[di]].1;
        if length > targets[di] {
            warnings.push(format!(
                "section {:?} stores {length:#X} bytes, more than its rounded VirtualSize {:#X} \
                 (raw padding past VirtualSize); bound to the largest stream fitting its capacity \
                 {:#X}",
                section.name, targets[di], caps[di]
            ));
        }
    }
    // Equal-sized section groups (ordering heuristic).
    let mut shared: Vec<(u32, Vec<String>)> = Vec::new();
    for (di, section) in destinations.iter().enumerate() {
        let target = targets[di];
        if destinations.iter().zip(targets).filter(|(_, t)| **t == target).count() > 1 {
            match shared.iter_mut().find(|(t, _)| *t == target) {
                Some((_, names)) => names.push(section.name.clone()),
                None => shared.push((target, vec![section.name.clone()])),
            }
        }
    }
    for (target, names) in shared {
        warnings.push(format!(
            "sections {names:?} share rounded size {target:#X}; streams assigned by ascending \
             file offset to ascending section RVA"
        ));
    }
    // Zero-initialised tail: stream shorter than the section's rounded VirtualSize.
    let bss: Vec<String> = destinations
        .iter()
        .enumerate()
        .filter(|&(di, _)| streams[assigned[di]].1 < targets[di])
        .map(|(_, section)| section.name.clone())
        .collect();
    if !bss.is_empty() {
        warnings.push(format!(
            "sections {bss:?} reconstruct fewer bytes than their rounded size (zero-initialised \
             tail); bound to their stream by best fit"
        ));
    }

    let mut entries = Vec::with_capacity(destinations.len());
    for (di, section) in destinations.iter().enumerate() {
        let (offset, length) = streams[assigned[di]];
        let source_rva = pe
            .file_offset_to_rva(FileOffset(u64::try_from(offset).unwrap_or(u64::MAX)))
            .map_err(UnpackError::from)?;
        entries.push(PackerEntry {
            source_rva,
            destination_rva: section.virtual_address,
            decompressed_size: length,
        });
    }
    Ok((entries, warnings))
}

/// Locates the per-section raw LZMA1 streams and binds each to its destination.
///
/// # Errors
///
/// Returns an error when destinations are absent, a destination's rounded size
/// does not fit its capacity, the count of genuine streams differs from the
/// destination count, a destination has no fitting stream, or limits are
/// exceeded.
pub fn locate_packer_table(
    pe: &PeImage<'_>,
    limits: UnpackLimits,
) -> Result<(Vec<Section>, PackerTable, Vec<String>), UnpackError> {
    locate_with_cache(pe, limits).map(|(destinations, table, warnings, _)| (destinations, table, warnings))
}

/// Like [`locate_packer_table`], but also returns a cache of each stream's decoded
/// bytes keyed by its source file offset. The fast (multithreaded) path decodes
/// every stream while finding it, so placement reuses those bytes instead of
/// decoding a second time; the exhaustive fallback returns an empty cache and
/// placement decodes as before.
fn locate_with_cache(
    pe: &PeImage<'_>,
    limits: UnpackLimits,
) -> Result<(Vec<Section>, PackerTable, Vec<String>, HashMap<usize, Vec<u8>>), UnpackError> {
    let destinations = packed_sections(pe, limits.max_packed_sections)?;
    let file_alignment = pe.optional.file_alignment;

    // Each destination holds `VirtualSize` rounded to FileAlignment, and up to
    // its capacity (bytes before the next section). The rounded size is the tight
    // stream estimate; the capacity is the hard physical bound, since a section
    // whose original raw data was padded past VirtualSize stores a larger stream.
    let mut targets = Vec::with_capacity(destinations.len());
    let mut caps = Vec::with_capacity(destinations.len());
    let mut max_stream = 0usize;
    for section in &destinations {
        let rounded = round_up(section.virtual_size, file_alignment).ok_or_else(|| {
            UnpackError::Locate(format!("section {} rounded size overflows", section.name))
        })?;
        let capacity = destination_capacity(pe, section).ok_or_else(|| {
            UnpackError::Locate(format!("section {} capacity underflows", section.name))
        })?;
        if rounded > capacity {
            return Err(UnpackError::Locate(format!(
                "section {} rounded size {rounded:#X} exceeds capacity {capacity:#X}",
                section.name
            )));
        }
        let capacity_usize = usize::try_from(capacity).unwrap_or(usize::MAX);
        if capacity_usize > limits.max_image_size {
            return Err(UnpackError::Locate(format!(
                "section {} capacity {capacity:#X} exceeds image limit",
                section.name
            )));
        }
        targets.push(rounded);
        caps.push(capacity);
        max_stream = max_stream.max(capacity_usize);
    }

    let file_alignment = usize::try_from(file_alignment)
        .ok()
        .filter(|&a| a != 0)
        .ok_or_else(|| UnpackError::Locate("invalid file alignment".to_owned()))?;
    // A stream can be as large as a destination's capacity (raw padding past
    // VirtualSize), so the enumeration ceiling is the max capacity, not max
    // rounded size.
    //
    // Fast path first (container-first chaining + early-termination); it only
    // returns a set of exactly `expected` streams, and `bind_streams` is the
    // acceptance gate. On any miss (wrong count, a destination with no fitting
    // stream, a stray false positive) fall back to the exhaustive scan, which
    // preserves the original behavior and error messages exactly.
    let exhaustive = |()| -> Result<_, UnpackError> {
        let streams = enumerate_exhaustive(pe, file_alignment, max_stream)?;
        let (entries, warnings) = bind_streams(pe, &destinations, &targets, &caps, &streams)?;
        Ok((entries, warnings, HashMap::new()))
    };
    let (entries, warnings, stream_cache) =
        match enumerate_fast(pe, file_alignment, max_stream, destinations.len()) {
            Some(found) => {
                let streams: Vec<(usize, u32)> =
                    found.iter().map(|&(off, len, _)| (off, len)).collect();
                match bind_streams(pe, &destinations, &targets, &caps, &streams) {
                    Ok((entries, warnings)) => {
                        let cache: HashMap<usize, Vec<u8>> =
                            found.into_iter().map(|(off, _, bytes)| (off, bytes)).collect();
                        (entries, warnings, cache)
                    }
                    // Fast set did not bind (false positive / wrong pairing): fall
                    // back to the exhaustive scan, preserving original behavior.
                    Err(_) => exhaustive(())?,
                }
            }
            None => exhaustive(())?,
        };

    let file_offset = entries
        .iter()
        .filter_map(|e| pe.rva_to_file_offset(e.source_rva).ok())
        .min_by_key(|o| o.0)
        .unwrap_or(FileOffset(0));

    let table = PackerTable {
        kind: PackerLayoutKind::RawLzma1Sections,
        file_offset,
        lzma_properties: VMPROTECT_LZMA_PROPERTIES,
        entries,
    };
    Ok((destinations, table, warnings, stream_cache))
}

/// Restores packed initialized sections into an explicit RVA-layout image.
///
/// This output is an analysis artifact, not a conventional rebuilt PE.
///
/// # Errors
///
/// Returns an error for malformed PE structure, ambiguous packer metadata,
/// resource-limit violations, invalid LZMA streams, or overlapping/out-of-range
/// reconstruction data.
#[allow(clippy::too_many_lines)]
pub fn unpack_to_mapped_image(
    input: &[u8],
    limits: UnpackLimits,
) -> Result<UnpackResult, UnpackError> {
    let prof = std::env::var_os("VMPX_PROFILE_UNPACK").is_some();
    let t0 = std::time::Instant::now();
    let pe = PeImage::parse(input)?;
    let t_parse = t0.elapsed();
    let image_size = usize::try_from(pe.optional.size_of_image)
        .map_err(|_| UnpackError::Reconstruct("SizeOfImage cannot be represented".to_owned()))?;
    if image_size == 0 || image_size > limits.max_image_size {
        return Err(UnpackError::Reconstruct(format!(
            "SizeOfImage {image_size:#X} exceeds configured limit {:#X}",
            limits.max_image_size
        )));
    }
    let header_size = usize::try_from(pe.optional.size_of_headers)
        .map_err(|_| UnpackError::Reconstruct("SizeOfHeaders cannot be represented".to_owned()))?;
    if header_size > input.len() || header_size > image_size {
        return Err(UnpackError::Reconstruct(format!(
            "SizeOfHeaders {header_size:#X} exceeds input or output bounds"
        )));
    }
    let (packed, table, mut warnings, mut stream_cache) = locate_with_cache(&pe, limits)?;
    let t_locate = t0.elapsed();
    let mut output = vec![0_u8; image_size];
    output[..header_size].copy_from_slice(&input[..header_size]);

    for section in &pe.sections {
        if section.pointer_to_raw_data.0 == 0 || section.size_of_raw_data == 0 {
            continue;
        }
        let source = usize::try_from(section.pointer_to_raw_data.0).map_err(|_| {
            UnpackError::Reconstruct(format!("section {} raw offset is too large", section.name))
        })?;
        let size = usize::try_from(section.size_of_raw_data).map_err(|_| {
            UnpackError::Reconstruct(format!("section {} raw size is too large", section.name))
        })?;
        let destination = usize::try_from(section.virtual_address.0).map_err(|_| {
            UnpackError::Reconstruct(format!("section {} RVA is too large", section.name))
        })?;
        let source_end = source.checked_add(size).ok_or_else(|| {
            UnpackError::Reconstruct(format!("section {} source range overflows", section.name))
        })?;
        let destination_end = destination.checked_add(size).ok_or_else(|| {
            UnpackError::Reconstruct(format!(
                "section {} destination range overflows",
                section.name
            ))
        })?;
        let source_bytes = input.get(source..source_end).ok_or_else(|| {
            UnpackError::Reconstruct(format!(
                "section {} source range exceeds input",
                section.name
            ))
        })?;
        let destination_bytes = output
            .get_mut(destination..destination_end)
            .ok_or_else(|| {
                UnpackError::Reconstruct(format!(
                    "section {} destination range exceeds image",
                    section.name
                ))
            })?;
        destination_bytes.copy_from_slice(source_bytes);
    }

    let section_table = usize::try_from(pe.nt_headers_offset.0)
        .ok()
        .and_then(|offset| offset.checked_add(4 + 20))
        .and_then(|offset| offset.checked_add(usize::from(pe.coff.size_of_optional_header)))
        .ok_or_else(|| UnpackError::Reconstruct("section-table offset overflows".to_owned()))?;
    for section in &pe.sections {
        let section_header = section_table
            .checked_add(section.index.checked_mul(40).ok_or_else(|| {
                UnpackError::Reconstruct("section-header index overflows".to_owned())
            })?)
            .ok_or_else(|| {
                UnpackError::Reconstruct("section-header offset overflows".to_owned())
            })?;
        let raw_size_range = section_header + 16..section_header + 20;
        let raw_pointer_range = section_header + 20..section_header + 24;
        output
            .get_mut(raw_size_range)
            .ok_or_else(|| {
                UnpackError::Reconstruct("section raw-size field exceeds output".to_owned())
            })?
            .copy_from_slice(&section.virtual_size.to_le_bytes());
        output
            .get_mut(raw_pointer_range)
            .ok_or_else(|| {
                UnpackError::Reconstruct("section raw-pointer field exceeds output".to_owned())
            })?
            .copy_from_slice(&section.virtual_address.0.to_le_bytes());
    }

    let t_secmap = t0.elapsed();
    let destinations_by_rva: HashMap<_, _> = packed
        .iter()
        .map(|section| (section.virtual_address.0, section))
        .collect();
    let n_blocks = table.entries.len();
    let mut blocks = Vec::with_capacity(table.entries.len());
    for (block_index, entry) in table.entries.iter().enumerate() {
        let section = destinations_by_rva
            .get(&entry.destination_rva.0)
            .ok_or_else(|| {
                UnpackError::Reconstruct(format!(
                    "block {block_index} destination {} has no section",
                    entry.destination_rva
                ))
            })?;
        let source =
            lzma_source_offset(&pe, entry.source_rva).ok_or_else(|| UnpackError::Decompress {
                block: block_index,
                section: section.name.clone(),
                message: format!("source RVA {} is not a raw LZMA stream", entry.source_rva),
            })?;
        let destination = usize::try_from(entry.destination_rva.0).map_err(|_| {
            UnpackError::Reconstruct(format!("block {block_index} destination is too large"))
        })?;
        let capacity_u32 = destination_capacity(&pe, section)
            .filter(|capacity| *capacity >= entry.decompressed_size)
            .ok_or_else(|| {
                UnpackError::Reconstruct(format!(
                    "block {block_index} decompressed size exceeds destination capacity"
                ))
            })?;
        let expected = usize::try_from(entry.decompressed_size).map_err(|_| {
            UnpackError::Reconstruct(format!("block {block_index} size is too large"))
        })?;
        let destination_end = destination.checked_add(expected).ok_or_else(|| {
            UnpackError::Reconstruct(format!("block {block_index} destination overflows"))
        })?;
        let destination_bytes = output
            .get_mut(destination..destination_end)
            .ok_or_else(|| {
                UnpackError::Reconstruct(format!("block {block_index} destination exceeds image"))
            })?;
        // Fast path: the multithreaded locate already decoded this stream while
        // finding it, so reuse those bytes instead of decoding a second time. Only
        // decode here on a cache miss (the exhaustive fallback leaves the cache
        // empty) or if the cached length somehow disagrees with the bound size.
        let decoded = match stream_cache.remove(&source) {
            Some(bytes) if bytes.len() == expected => bytes,
            _ => {
                let decoded = decode_native(table.lzma_properties, &input[source..], expected)
                    .map_err(|message| UnpackError::Decompress {
                        block: block_index,
                        section: section.name.clone(),
                        message,
                    })?;
                if decoded.len() != expected {
                    return Err(UnpackError::Decompress {
                        block: block_index,
                        section: section.name.clone(),
                        message: format!(
                            "decoded {:#X} bytes, expected {expected:#X}",
                            decoded.len()
                        ),
                    });
                }
                decoded
            }
        };
        destination_bytes.copy_from_slice(&decoded);
        blocks.push(UnpackedBlock {
            section_index: section.index,
            section_name: section.name.clone(),
            source_rva: entry.source_rva,
            destination_rva: entry.destination_rva,
            section_virtual_size: section.virtual_size,
            destination_capacity: capacity_u32,
            decompressed_size: entry.decompressed_size,
        });
    }

    let t_decomp = t0.elapsed();
    PeImage::parse(&output).map_err(|error| {
        UnpackError::Reconstruct(format!("mapped output failed in-memory reparse: {error}"))
    })?;
    let t_reparse = t0.elapsed();
    if prof {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        eprintln!(
            "[unpack] parse={:.1}ms locate=+{:.1}ms section-map=+{:.1}ms decompress({n_blocks} blk)=+{:.1}ms reparse=+{:.1}ms  TOTAL={:.1}ms  (in={} MiB out={} MiB)",
            ms(t_parse),
            ms(t_locate - t_parse),
            ms(t_secmap - t_locate),
            ms(t_decomp - t_secmap),
            ms(t_reparse - t_decomp),
            ms(t_reparse),
            input.len() >> 20,
            output.len() >> 20,
        );
    }
    warnings.sort();
    let report = UnpackReport {
        schema_version: 2,
        input_size: u64::try_from(input.len()).unwrap_or(u64::MAX),
        output_size: u64::try_from(output.len()).unwrap_or(u64::MAX),
        packed_sections: packed.len(),
        packer_table: table,
        blocks,
        in_memory_reparsed: true,
        disk_reparsed: false,
        warnings,
    };
    Ok(UnpackResult {
        image: output,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode `plain` as a header-less raw LZMA1 stream (strip the 13-byte
    /// `.lzma` header `lzma-rs` writes) — the exact shape VMProtect stores.
    fn raw_lzma1(plain: &[u8]) -> Vec<u8> {
        let mut framed = Vec::new();
        lzma_rs::lzma_compress(&mut io::Cursor::new(plain), &mut framed).expect("compress");
        framed.split_off(13)
    }

    #[test]
    fn matches_a_real_raw_lzma1_section_stream() {
        // A stream decoding to exactly `size` bytes, followed by trailing bytes,
        // is recognised; sizes off by one are not.
        let payload = vec![0xAB_u8; 0x200];
        let mut stream = raw_lzma1(&payload);
        stream.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]); // trailing PE bytes
        assert!(section_stream_matches(
            VMPROTECT_LZMA_PROPERTIES,
            &stream,
            0x200
        ));
        assert!(!section_stream_matches(
            VMPROTECT_LZMA_PROPERTIES,
            &stream,
            0x1FF
        ));
        assert!(!section_stream_matches(
            VMPROTECT_LZMA_PROPERTIES,
            &stream,
            0x201
        ));
    }

    #[test]
    fn decode_measured_round_trips_raw_lzma1() {
        let plain: Vec<u8> = (0..0x400_u32).map(|i| (i ^ (i >> 3)) as u8).collect();
        let stream = raw_lzma1(&plain);
        assert_eq!(
            decode_measured(VMPROTECT_LZMA_PROPERTIES, plain.len() as u64, &stream, plain.len()),
            Ok(plain.len())
        );
    }

    #[test]
    fn rejects_prefix_of_a_longer_stream() {
        // A single long stream must match ONLY its true decompressed size, never
        // a shorter prefix — the real-world multi-section false positive where a
        // big section's stream also "decoded" to a smaller section's size.
        let plain: Vec<u8> = (0..0x2000_u32).map(|i| (i.wrapping_mul(2654435761) >> 11) as u8).collect();
        let mut stream = raw_lzma1(&plain);
        stream.extend_from_slice(&[0x90; 8]); // trailing bytes after the EOS
        assert!(section_stream_matches(VMPROTECT_LZMA_PROPERTIES, &stream, plain.len()));
        for prefix in [0x200_usize, 0x1000, plain.len() - 1, plain.len() + 1] {
            assert!(
                !section_stream_matches(VMPROTECT_LZMA_PROPERTIES, &stream, prefix),
                "prefix size {prefix:#X} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_non_stream_and_truncated_bytes() {
        // Arbitrary high-entropy bytes are not a clean EOS-terminated stream.
        let garbage: Vec<u8> = (0..0x400_u16).map(|i| (i.wrapping_mul(2654) >> 3) as u8).collect();
        assert!(!section_stream_matches(VMPROTECT_LZMA_PROPERTIES, &garbage, 0x200));

        // A valid stream with its tail removed must fail the exact-size decode.
        let payload = vec![0xCD_u8; 0x200];
        let mut stream = raw_lzma1(&payload);
        stream.truncate(stream.len() / 2);
        assert!(!section_stream_matches(VMPROTECT_LZMA_PROPERTIES, &stream, 0x200));
    }

    #[test]
    fn round_up_matches_file_alignment() {
        assert_eq!(round_up(0x156, 0x200), Some(0x200));
        assert_eq!(round_up(0xAA, 0x200), Some(0x200));
        assert_eq!(round_up(0xE7_1BC, 0x200), Some(0xE7_200));
        assert_eq!(round_up(0x200, 0x200), Some(0x200));
        assert_eq!(round_up(0, 0x200), Some(0));
    }

    #[test]
    fn assign_streams_recovers_tight_distinct_matching() {
        // Distinct rounded sizes, every stream == its section's rounded size.
        let targets = [0x200_u32, 0x2000, 0x10000];
        let caps = [0x1000_u32, 0x4000, 0x11000];
        let vas = [0x1000_u32, 0x4000, 0x20000];
        // Streams out of order; (offset, length).
        let streams = [(300_usize, 0x10000_u32), (100, 0x200), (200, 0x2000)];
        let assigned = assign_streams(&targets, &caps, &vas, &streams).expect("match");
        assert_eq!(streams[assigned[0]].1, 0x200);
        assert_eq!(streams[assigned[1]].1, 0x2000);
        assert_eq!(streams[assigned[2]].1, 0x10000);
    }

    #[test]
    fn assign_streams_binds_raw_padding_section_by_capacity() {
        // The real `.rdata` collision: a section whose stored stream (0x70C000)
        // exceeds its rounded VirtualSize (0x70B400) but fits its capacity
        // (0x70C000), beside a neighbour of nearly equal size (`.debug_r`) and a
        // tiny section (`.edata`) with a large page-aligned slot. Pass 1 binds the
        // tight matches and defers `.rdata`; the capacity fallback recovers it
        // rather than letting `.edata` grab the 0x400 stream.
        let targets = [0x200_u32, 0x70B400, 0x70B000];
        let caps = [0x1000_u32, 0x70C000, 0x70B000];
        let vas = [0x1000_u32, 0x1A3F000, 0xB52B000];
        let streams = [(10_usize, 0x200_u32), (20, 0x70B000), (30, 0x70C000)];
        let assigned = assign_streams(&targets, &caps, &vas, &streams).expect("match");
        assert_eq!(streams[assigned[0]].1, 0x200, "edata keeps its tight stream");
        assert_eq!(streams[assigned[1]].1, 0x70C000, "rdata binds its over-size stream by capacity");
        assert_eq!(streams[assigned[2]].1, 0x70B000, "debug_r keeps its exact stream");
    }

    #[test]
    fn assign_streams_fails_closed_when_no_capacity_fits() {
        // A stream larger than every remaining capacity must fail closed, not be
        // force-matched.
        let targets = [0x200_u32, 0x400];
        let caps = [0x1000_u32, 0x1000];
        let vas = [0x1000_u32, 0x2000];
        let streams = [(10_usize, 0x200_u32), (20, 0x2000)];
        assert!(assign_streams(&targets, &caps, &vas, &streams).is_err());
    }

    #[test]
    #[ignore = "requires the real 43 MB VMProtect plugin at E:/downloads/systems.original.xpl"]
    fn unpacks_real_multi_section_plugin() {
        let data = std::fs::read("E:/downloads/systems.original.xpl").expect("sample present");
        let result = unpack_to_mapped_image(&data, UnpackLimits::default()).expect("unpack");
        assert_eq!(result.report.blocks.len(), 23, "all 23 destinations bound");
        assert!(result.report.in_memory_reparsed);
        // `.rdata` stores raw padding past VirtualSize: 0x70C000 > round_up(0x70B2D0, 0x200).
        let rdata = result
            .report
            .blocks
            .iter()
            .find(|b| b.section_name == ".rdata")
            .expect(".rdata bound");
        assert_eq!(rdata.decompressed_size, 0x70C000);
        assert!(rdata.decompressed_size > rdata.section_virtual_size);
        assert!(rdata.decompressed_size <= rdata.destination_capacity);
        // The over-size bind is surfaced, not silent.
        assert!(result.report.warnings.iter().any(|w| w.contains(".rdata")));
    }

    #[test]
    fn bounded_writer_refuses_overflow() {
        let mut destination = [0_u8; 3];
        let mut writer = BoundedWriter {
            destination: &mut destination,
            written: 0,
        };
        assert_eq!(writer.write(b"abc").expect("fits"), 3);
        assert!(writer.write(b"d").is_err());
        assert_eq!(&destination, b"abc");
    }
}
