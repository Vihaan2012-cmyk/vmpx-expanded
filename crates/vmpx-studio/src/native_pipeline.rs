//! Native-graft-into-the-packed-PE pipeline (no re-virtualisation).
//!
//! Composes the built, tested pieces to land a NATIVE graft in the original
//! virtualised/packed PE:
//!   1. unpack to the mapped image,
//!   2. neutralise the guard sites over the regions we edit,
//!   3. seat the native graft stub in `.vmp2` and detour the site in `.text`,
//!   4. `repack_in_place` -> reinsert into the packed PE.
//!
//! This deliberately keeps the graft native, which sidesteps the VM-recovery
//! wall entirely -- it needs only the graft+detour, guard neutralisation, and the
//! repack writer, all of which are built.

use iced_x86::{
    BlockEncoder, BlockEncoderOptions, Code, Decoder, DecoderOptions, Instruction, InstructionBlock,
};
use vmpx_pe::PeImage;
use vmpx_unpack::{UnpackLimits, repack_in_place, repack_streams, unpack_to_mapped_image};
use vmpx_vm::neutralize_guard_sites;

use crate::graft::GraftMode;

/// Where the native stub lives and what to patch.
#[derive(Clone, Copy, Debug)]
pub struct NativePlacement {
    /// RVA of `.vmp2` (the stub's home -- executable, fits the repack budget).
    pub vmp2_rva: u32,
    /// Byte offset within `.vmp2` for the stub.
    pub vmp2_offset: u32,
}

/// Outcome of a native graft into the packed PE.
#[derive(Clone, Debug)]
pub struct NativeGraftReport {
    pub neutralized_sites: usize,
    pub stub_rva: u32,
    pub stub_len: usize,
    pub detour_site_rva: u32,
    pub detour_len: u32,
    /// Sections that overflowed their slot on repack (never `.vmp2`/`.text`).
    pub overflowed: Vec<String>,
}

/// Decode the head instructions at `rva` in the mapped image until a 5-byte
/// detour fits.
fn decode_head(image: &[u8], rva: u32, base: u64) -> Result<(Vec<Instruction>, u32), String> {
    let start = rva as usize;
    let code = image.get(start..).ok_or("site RVA past end of image")?;
    let mut decoder = Decoder::with_ip(64, code, base + u64::from(rva), DecoderOptions::NONE);
    let mut instrs = Vec::new();
    let mut consumed = 0u32;
    let mut insn = Instruction::default();
    while consumed < 5 {
        if !decoder.can_decode() {
            return Err("head reaches end of image before 5 bytes".to_owned());
        }
        decoder.decode_out(&mut insn);
        if insn.is_invalid() {
            return Err("head has an invalid instruction".to_owned());
        }
        consumed += insn.len() as u32;
        instrs.push(insn);
    }
    Ok((instrs, consumed))
}

fn encode_block(instrs: &[Instruction], at_va: u64) -> Result<Vec<u8>, String> {
    let block = InstructionBlock::new(instrs, at_va);
    BlockEncoder::encode(64, block, BlockEncoderOptions::NONE)
        .map(|e| e.code_buffer)
        .map_err(|e| format!("encode: {e}"))
}

/// One native graft to splice into the packed PE.
#[derive(Clone, Debug)]
pub struct NativeGraft {
    pub site_rva: u32,
    pub payload: Vec<u8>,
    pub mode: GraftMode,
}

/// Outcome of a multi-graft native build.
#[derive(Clone, Debug, Default)]
pub struct MultiGraftReport {
    pub neutralized_sites: usize,
    /// (site rva, stub rva) for each graft spliced in.
    pub placed: Vec<(u32, u32)>,
    /// (site rva, reason) for grafts that could not be placed.
    pub skipped: Vec<(u32, String)>,
    pub overflowed: Vec<String>,
    /// Free (zeroed) slot-tail file ranges `[start, end)` left by the repack --
    /// CRC-forge donor space, spread across the file's checkpoint slices.
    pub free_tails: Vec<(usize, usize)>,
}

/// Place one graft's stub (in `.vmp2` at `stub_rva`) and its detour (at the site)
/// into an already-unpacked mapped image. Returns the stub length. Does not
/// neutralise or repack.
fn place_native_graft(
    image: &mut [u8],
    base: u64,
    site_rva: u32,
    payload: &[u8],
    mode: GraftMode,
    stub_rva: u32,
) -> Result<usize, String> {
    let (head, consumed) = decode_head(image, site_rva, base)?;
    let stub_va = base + u64::from(stub_rva);
    let stub = match mode {
        GraftMode::Replace => payload.to_vec(), // stands alone; must return
        GraftMode::Prepend => {
            let mut s = payload.to_vec();
            let relo_va = stub_va + s.len() as u64;
            let back_va = base + u64::from(site_rva + consumed);
            let mut instrs = head.clone();
            instrs.push(
                Instruction::with_branch(Code::Jmp_rel32_64, back_va)
                    .map_err(|e| format!("back-jump: {e}"))?,
            );
            s.extend(encode_block(&instrs, relo_va)?);
            s
        }
    };
    let at = stub_rva as usize;
    image
        .get_mut(at..at + stub.len())
        .ok_or("stub does not fit the chosen .vmp2 window")?
        .copy_from_slice(&stub);

    let site_va = base + u64::from(site_rva);
    let detour = encode_block(
        &[Instruction::with_branch(Code::Jmp_rel32_64, stub_va).map_err(|e| format!("detour: {e}"))?],
        site_va,
    )?;
    if detour.len() as u32 > consumed {
        return Err(format!("detour {} bytes > head {consumed}", detour.len()));
    }
    // Do NOT NOP-pad the slack to `consumed`: after the jmp, those bytes are
    // unreachable (control transfers to the stub, and the original head runs
    // there). Leaving the original bytes in place keeps the .text edit to just the
    // 5-byte jmp -- critical on binaries with only a byte or two of repack-slot
    // headroom, where NOP padding would overflow the stream.
    let site = site_rva as usize;
    image
        .get_mut(site..site + detour.len())
        .ok_or("detour site out of range")?
        .copy_from_slice(&detour);
    Ok(stub.len())
}

/// Land a single native graft at `site_rva` and repack. Thin wrapper over the
/// multi-graft path.
///
/// # Errors
/// If unpack/parse fails, the head cannot be decoded, the stub does not fit, or
/// repack fails.
pub fn graft_native_into_packed_pe(
    original_pe: &[u8],
    site_rva: u32,
    payload: &[u8],
    mode: GraftMode,
    guard_rvas: &[u32],
    placement: NativePlacement,
) -> Result<(Vec<u8>, NativeGraftReport), String> {
    let grafts = [NativeGraft { site_rva, payload: payload.to_vec(), mode }];
    let (pe, report) =
        graft_natives_into_packed_pe(original_pe, &grafts, guard_rvas, placement.vmp2_rva, placement.vmp2_offset)?;
    if let Some(reason) = report.skipped.first().map(|(_, r)| r.clone()) {
        return Err(reason);
    }
    let &(site, stub_rva) = report.placed.first().ok_or("no graft placed")?;
    Ok((
        pe,
        NativeGraftReport {
            neutralized_sites: report.neutralized_sites,
            stub_rva,
            stub_len: 0,
            detour_site_rva: site,
            detour_len: 0,
            overflowed: report.overflowed,
        },
    ))
}

/// Splice every native graft into the packed PE in one unpack/repack pass:
/// unpack → neutralise guard sites → place each stub in `.vmp2` (packed back to
/// back from `base_offset`) + detour its site → `repack_in_place`.
///
/// # Errors
/// If unpack/parse or repack fails. Individual grafts that cannot be placed are
/// reported in `skipped`, not fatal.
pub fn graft_natives_into_packed_pe(
    original_pe: &[u8],
    grafts: &[NativeGraft],
    guard_rvas: &[u32],
    vmp2_rva: u32,
    base_offset: u32,
) -> Result<(Vec<u8>, MultiGraftReport), String> {
    let mut image = unpack_to_mapped_image(original_pe, UnpackLimits::default())
        .map_err(|e| e.to_string())?
        .image;
    let base = PeImage::parse(&image).map_err(|e| e.to_string())?.optional.image_base.0;

    let mut report = MultiGraftReport::default();
    report.neutralized_sites = neutralize_guard_sites(&mut image, guard_rvas)?.len();

    let mut offset = base_offset;
    for g in grafts.iter().filter(|g| !g.payload.is_empty()) {
        let stub_rva = vmp2_rva.saturating_add(offset);
        match place_native_graft(&mut image, base, g.site_rva, &g.payload, g.mode, stub_rva) {
            Ok(stub_len) => {
                report.placed.push((g.site_rva, stub_rva));
                // 16-byte-align the next stub.
                offset = offset.saturating_add(u32::try_from((stub_len + 15) & !15).unwrap_or(0));
            }
            Err(e) => report.skipped.push((g.site_rva, e)),
        }
    }

    let (new_pe, repack) = repack_in_place(original_pe, &image)?;
    report.overflowed = repack.overflowed.iter().map(|(name, ..)| name.clone()).collect();
    Ok((new_pe, report))
}

/// IMAGE_SCN_MEM_EXECUTE.
const SCN_EXECUTE: u32 = 0x2000_0000;

/// Find a code cave of at least `need` bytes inside an executable section whose
/// whole mapped span lies below `crc_floor` (so it is never in the image-CRC
/// range). A cave is a maximal run of `0x00`/`0xCC` padding; the longest one
/// across eligible sections is returned as its start RVA. Caves overlapping any
/// RVA in `avoid` (a detour site) are skipped.
fn find_stub_cave(image: &[u8], sections: &[vmpx_pe::Section], crc_floor: u32, need: usize, sites: &[u32]) -> Option<u32> {
    // Score: prefer a cave in a section that already holds a detour site (so only
    // that one stream is recompressed), then the smallest eligible section (avoid
    // recompressing the huge packed blob), then the largest usable run.
    let mut best: Option<(bool, u32, u32, usize)> = None; // (preferred, -span proxy, rva, len)
    for sec in sections {
        if sec.characteristics & SCN_EXECUTE == 0 {
            continue;
        }
        let start = sec.virtual_address.0;
        let span = sec.mapped_span();
        if start.checked_add(span).is_none_or(|end| end > crc_floor) {
            continue; // not fully below the image-CRC range
        }
        let holds_site = sites.iter().any(|&a| a >= start && a < start + span);
        let (s, e) = (start as usize, (start + span) as usize);
        let Some(bytes) = image.get(s..e.min(image.len())) else { continue };
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == 0x00 || bytes[i] == 0xCC {
                let run_start = i;
                let pad = bytes[i];
                while i < bytes.len() && bytes[i] == pad {
                    i += 1;
                }
                let run_rva = start + run_start as u32;
                let run_len = i - run_start;
                // Keep 16 bytes of leading alignment slack; avoid detour sites.
                let usable_rva = (run_rva + 15) & !15;
                let usable_len = run_len.saturating_sub((usable_rva - run_rva) as usize);
                let clashes = sites.iter().any(|&a| a >= run_rva && a < run_rva + run_len as u32);
                if !clashes && usable_len >= need {
                    // Rank: preferred first, then smaller section, then larger run.
                    let cand = (holds_site, u32::MAX - span, usable_rva, usable_len);
                    let better = match &best {
                        None => true,
                        Some(b) => (cand.0, cand.1, cand.3) > (b.0, b.1, b.3),
                    };
                    if better {
                        best = Some(cand);
                    }
                }
            } else {
                i += 1;
            }
        }
    }
    best.map(|(.., rva, _)| rva)
}

/// Which recovered stream (section) owns image RVA `rva`, if any.
fn owning_section(blocks: &[vmpx_unpack::UnpackedBlock], rva: u32) -> Option<String> {
    blocks.iter().find_map(|b| {
        let d = b.destination_rva.0;
        (rva >= d && rva < d + b.decompressed_size).then(|| b.section_name.clone())
    })
}

/// Splice native grafts into the packed PE, auto-placing the stub(s) in a code
/// cave of a non-image-CRC executable section (a `.text` cave, never the
/// protector's image-CRC'd region), then recompressing **only** the touched
/// streams in place -- the minimal file diff, so a captured CRC trace stays
/// valid and only the file-CRC needs forging.
///
/// `crc_floor` is the lowest RVA the image-CRC covers (stubs must sit below it);
/// pass `u32::MAX` if there is no image-CRC to avoid.
///
/// # Errors
/// If unpack/parse fails, no suitable cave is found, or repack fails. Grafts that
/// cannot be placed are reported in `skipped`, not fatal.
pub fn graft_natives_auto(
    original_pe: &[u8],
    grafts: &[NativeGraft],
    guard_rvas: &[u32],
    crc_floor: u32,
) -> Result<(Vec<u8>, MultiGraftReport), String> {
    let unpacked = unpack_to_mapped_image(original_pe, UnpackLimits::default()).map_err(|e| e.to_string())?;
    let blocks = unpacked.report.blocks.clone();
    let mut image = unpacked.image;
    let (base, sections) = {
        let pe = PeImage::parse(&image).map_err(|e| e.to_string())?;
        (pe.optional.image_base.0, pe.sections.clone())
    };

    let neutralized = neutralize_guard_sites(&mut image, guard_rvas)?.len();
    let base_image = image; // neutralised image, reused per placement trial

    let live: Vec<&NativeGraft> = grafts.iter().filter(|g| !g.payload.is_empty()).collect();
    if live.is_empty() {
        return Err("no machine-code grafts to splice".into());
    }
    // Budget the cave: payload + worst-case relocated head (32) + jmp (5) + align.
    let need: usize = live.iter().map(|g| ((g.payload.len() + 48 + 15) & !15)).sum();
    let sites: Vec<u32> = live.iter().map(|g| g.site_rva).collect();
    let site_sections: std::collections::BTreeSet<String> =
        sites.iter().filter_map(|&s| owning_section(&blocks, s)).collect();

    // Enumerate one candidate stub home per eligible executable section below the
    // image-CRC floor, then rank: homes in a detour site's own section first (so
    // only that stream is recompressed), then smaller sections (cheaper to repack),
    // then larger caves.
    let mut candidates: Vec<(u32, String, u32)> = sections
        .iter()
        .filter(|sec| sec.characteristics & SCN_EXECUTE != 0)
        .filter_map(|sec| {
            find_stub_cave(&base_image, std::slice::from_ref(sec), crc_floor, need, &sites)
                .map(|rva| (rva, sec.name.clone(), sec.mapped_span()))
        })
        .collect();
    candidates.sort_by_key(|(_, name, span)| {
        (if site_sections.contains(name) { 0 } else { 1 }, *span)
    });
    if candidates.is_empty() {
        return Err(format!("no executable code cave >= {need} bytes below the image-CRC floor {crc_floor:#x}"));
    }

    // Trial each candidate home: place, repack only the touched streams, and accept
    // the first that overflows nothing. Small-diff homes are tried first; a big-slot
    // section (e.g. the packed blob) is the always-fits fallback.
    let mut last_overflow: Vec<String> = Vec::new();
    for (cave, home, _) in &candidates {
        let mut img = base_image.clone();
        let mut placed = Vec::new();
        let mut skipped = Vec::new();
        let mut stub_rva = *cave;
        for g in &live {
            match place_native_graft(&mut img, base, g.site_rva, &g.payload, g.mode, stub_rva) {
                Ok(stub_len) => {
                    placed.push((g.site_rva, stub_rva));
                    stub_rva = stub_rva.saturating_add(u32::try_from((stub_len + 15) & !15).unwrap_or(0));
                }
                Err(e) => skipped.push((g.site_rva, e)),
            }
        }
        let mut touched: std::collections::BTreeSet<String> = site_sections.clone();
        touched.insert(home.clone());
        let only: Vec<String> = touched.into_iter().collect();
        let (new_pe, repack) = repack_streams(original_pe, &img, Some(&only))?;
        if repack.overflowed.is_empty() {
            return Ok((
                new_pe,
                MultiGraftReport {
                    neutralized_sites: neutralized,
                    placed,
                    skipped,
                    overflowed: Vec::new(),
                    free_tails: repack.free_tails.clone(),
                },
            ));
        }
        last_overflow = repack.overflowed.iter().map(|(n, ..)| n.clone()).collect();
    }
    Err(format!(
        "every stub placement overflowed a stream {last_overflow:?} -- no slot slack in this binary for a native graft of this size"
    ))
}
