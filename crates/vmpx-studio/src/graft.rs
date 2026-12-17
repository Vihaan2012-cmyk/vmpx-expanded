//! Graft engine: back up, (optionally neutralize via `vmpx auto`), and splice
//! caller-supplied machine code into an already-clean / devirtualized PE.
//!
//! The injection is a sound trampoline detour. For each graft site we:
//!   1. decode the head instructions until at least a 5-byte `jmp rel32` fits,
//!   2. emit a graft stub in a fresh executable `.vmpxgrf` section =
//!      `[user payload] ++ [head instrs re-encoded here] ++ [jmp back to site+N]`,
//!      with the head instructions and the back-jump relocated by iced's
//!      `BlockEncoder` (so rip-relative operands and branches stay correct),
//!   3. overwrite the site head with `jmp rel32 -> stub`, NOP-padding the slack.
//!
//! C-only grafts (no machine-code payload) are recorded and reported as skipped
//! -- compiling devirt C to native is a separate lane; the stub path is bytes.

use std::path::{Path, PathBuf};

use iced_x86::{
    BlockEncoder, BlockEncoderOptions, Code, Instruction, InstructionBlock,
};
use vmpx_disasm::decode_one;
use vmpx_pe::{PeImage, Rva};
use vmpx_rebuild::{AppendSection, append_section, next_section_rva};

/// CODE | MEM_EXECUTE | MEM_READ -- an executable, readable section.
const RX: u32 = 0x6000_0020;

/// How a graft relates to the original code at its site.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraftMode {
    /// Run the payload, then the original head instructions, then return to the
    /// rest of the function. Augments the function.
    #[default]
    Prepend,
    /// Run the payload only; the original body never executes. The payload must
    /// return on its own (end in `ret`). This *removes / replaces* the function.
    Replace,
}

/// One user graft attached to a site in the clean image.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Graft {
    /// RVA of the function / location the graft runs at (the detour site).
    pub site_rva: u32,
    /// Human label, used for the section log and the report.
    pub name: String,
    /// The devirtualized C the user inspected/edited -- intent, carried through
    /// to the report; not compiled here.
    pub c_source: String,
    /// Machine code executed at the site. Empty = a C-only graft, recorded but
    /// not injected.
    pub payload: Vec<u8>,
    /// Prepend (augment) or Replace (remove the original body).
    pub mode: GraftMode,
}

/// What a build run did.
#[derive(Clone, Debug, Default)]
pub struct BuildReport {
    pub backup: Option<PathBuf>,
    pub out: PathBuf,
    /// (site_rva, name) for each graft actually spliced in.
    pub injected: Vec<(u32, String)>,
    /// (site_rva, reason) for each graft that could not be injected.
    pub skipped: Vec<(u32, String)>,
    /// RVA of the appended graft section (0 if none).
    pub section_rva: u32,
    pub bytes_appended: usize,
}

/// A plan: splice `grafts` into `source_pe` (an already-clean PE) and write
/// `out_pe`, backing the source up first.
#[derive(Clone, Debug)]
pub struct BuildPlan {
    pub source_pe: PathBuf,
    pub out_pe: PathBuf,
    pub grafts: Vec<Graft>,
}

/// Timestamped backup path next to `src`: `name.ext.<unix>.bak`.
fn backup_path(src: &Path) -> PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut name = src.file_name().map(|s| s.to_os_string()).unwrap_or_default();
    name.push(format!(".{ts}.bak"));
    src.with_file_name(name)
}

/// Decoded head of a site: the whole instructions overwritten by the detour,
/// and how many bytes they span (>= 5).
struct Head {
    instrs: Vec<Instruction>,
    consumed: u32,
}

/// Decode instructions at `rva` until at least a 5-byte detour fits. Fails if the
/// code can't be decoded or runs off a mapped section before 5 bytes.
fn decode_head(pe: &PeImage<'_>, rva: u32) -> Result<Head, String> {
    let mut at = Rva(rva);
    let mut instrs = Vec::new();
    let mut consumed = 0u32;
    while consumed < 5 {
        let ins = decode_one(pe, at).map_err(|e| format!("decode head @ {at:?}: {e}"))?;
        consumed += u32::try_from(ins.bytes.len()).unwrap_or(0);
        instrs.push(ins.instruction);
        match ins.next_rva() {
            Some(n) => at = n,
            None => return Err("head reaches end of section before 5 bytes".to_owned()),
        }
    }
    Ok(Head { instrs, consumed })
}

/// Encode a 64-bit `jmp rel32` from `from_va` to `to_va`, NOP-padded to `slot`
/// bytes (the detour must fit the decoded head).
fn encode_detour(from_va: u64, to_va: u64, slot: u32) -> Result<Vec<u8>, String> {
    let ins = Instruction::with_branch(Code::Jmp_rel32_64, to_va)
        .map_err(|e| format!("detour encode: {e}"))?;
    let block = InstructionBlock::new(std::slice::from_ref(&ins), from_va);
    let enc = BlockEncoder::encode(64, block, BlockEncoderOptions::NONE)
        .map_err(|e| format!("detour encode: {e}"))?;
    let mut buf = enc.code_buffer;
    let len = u32::try_from(buf.len()).unwrap_or(u32::MAX);
    if len > slot {
        return Err(format!("detour is {len} bytes but head only spans {slot}"));
    }
    buf.resize(slot as usize, 0x90); // NOP-pad the slack
    Ok(buf)
}

/// Re-encode a graft's head + back-jump at `stub_va`, returning the stub bytes
/// (`user payload ++ relocated head ++ jmp back`).
fn build_stub(payload: &[u8], head: &Head, stub_va: u64, back_va: u64) -> Result<Vec<u8>, String> {
    let mut stub = payload.to_vec();
    let relo_va = stub_va + u64::try_from(stub.len()).unwrap_or(0);
    let mut instrs = head.instrs.clone();
    instrs.push(
        Instruction::with_branch(Code::Jmp_rel32_64, back_va)
            .map_err(|e| format!("back-jump encode: {e}"))?,
    );
    let block = InstructionBlock::new(&instrs, relo_va);
    let enc = BlockEncoder::encode(64, block, BlockEncoderOptions::NONE)
        .map_err(|e| format!("stub re-encode: {e}"))?;
    stub.extend_from_slice(&enc.code_buffer);
    Ok(stub)
}

struct Built {
    bytes: Vec<u8>,
    injected: Vec<(u32, String)>,
    skipped: Vec<(u32, String)>,
    section_rva: u32,
    appended: usize,
}

/// Splice every byte-payload graft into `input`, returning the rebuilt PE.
fn build_grafted(input: &[u8], grafts: &[&Graft]) -> Result<Built, String> {
    let pe = PeImage::parse(input).map_err(|e| format!("parse source PE: {e}"))?;
    let base = pe.optional.image_base.0;
    let section_rva = next_section_rva(input).map_err(|e| e.to_string())?.0;

    let mut payload: Vec<u8> = Vec::new();
    let mut patches: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut injected = Vec::new();
    let mut skipped = Vec::new();

    for g in grafts {
        let head = match decode_head(&pe, g.site_rva) {
            Ok(h) => h,
            Err(e) => {
                skipped.push((g.site_rva, e));
                continue;
            }
        };
        let stub_rva = section_rva + u32::try_from(payload.len()).unwrap_or(0);
        let stub_va = base + u64::from(stub_rva);
        let stub = match g.mode {
            // Replace: the payload stands alone and must return on its own; the
            // original head is dead, so it is neither relocated nor jumped back to.
            GraftMode::Replace => g.payload.clone(),
            GraftMode::Prepend => {
                let back_va = base + u64::from(g.site_rva + head.consumed);
                match build_stub(&g.payload, &head, stub_va, back_va) {
                    Ok(s) => s,
                    Err(e) => {
                        skipped.push((g.site_rva, e));
                        continue;
                    }
                }
            }
        };
        let site_va = base + u64::from(g.site_rva);
        let detour = match encode_detour(site_va, stub_va, head.consumed) {
            Ok(d) => d,
            Err(e) => {
                skipped.push((g.site_rva, e));
                continue;
            }
        };
        payload.extend_from_slice(&stub);
        while payload.len() % 16 != 0 {
            payload.push(0x90); // 16-byte-align each stub
        }
        patches.push((g.site_rva, detour));
        injected.push((g.site_rva, g.name.clone()));
    }

    if payload.is_empty() {
        return Err("no graft produced an injectable stub".to_owned());
    }

    // Name the graft section `.vmp2` so it blends with the protector's own vmp
    // sections rather than announcing itself. (The clean image's guards are
    // already neutralized, so there is no live checksum over this region.)
    let rebuilt = append_section(
        input,
        AppendSection { name: *b".vmp2\0\0\0", data: &payload, characteristics: RX },
    )
    .map_err(|e| format!("append graft section: {e}"))?;
    let mut out = rebuilt.bytes;

    // Resolve each site's file offset in the rebuilt image, then patch (collect
    // first so the PE borrow is dropped before we mutate `out`).
    let offsets: Vec<(usize, Vec<u8>)> = {
        let pe2 = PeImage::parse(&out).map_err(|e| format!("reparse rebuilt PE: {e}"))?;
        let mut v = Vec::new();
        for (site, detour) in patches {
            let off = pe2
                .rva_to_file_offset(Rva(site))
                .map_err(|e| format!("patch site {site:#x}: {e}"))?
                .0 as usize;
            v.push((off, detour));
        }
        v
    };
    for (off, detour) in offsets {
        let slot = out
            .get_mut(off..off + detour.len())
            .ok_or_else(|| format!("patch offset {off:#x} out of range"))?;
        slot.copy_from_slice(&detour);
    }

    let appended = payload.len();
    Ok(Built {
        bytes: out,
        injected,
        skipped,
        section_rva: rebuilt.section.rva.0,
        appended,
    })
}

/// Back up the source, splice in every byte-payload graft, and write the output.
/// `log` receives human progress lines.
///
/// # Errors
/// If backup, PE parsing/rebuild, or file writes fail.
pub fn apply_build(plan: &BuildPlan, mut log: impl FnMut(String)) -> Result<BuildReport, String> {
    if !plan.source_pe.exists() {
        return Err(format!("source PE not found: {}", plan.source_pe.display()));
    }
    // 1. Back up everything we might overwrite (the source, and a prior output).
    let backup = backup_path(&plan.source_pe);
    std::fs::copy(&plan.source_pe, &backup).map_err(|e| format!("backup source: {e}"))?;
    log(format!("backed up {} -> {}", plan.source_pe.display(), backup.display()));
    if plan.out_pe.exists() && plan.out_pe != plan.source_pe {
        let ob = backup_path(&plan.out_pe);
        std::fs::copy(&plan.out_pe, &ob).map_err(|e| format!("backup prior output: {e}"))?;
        log(format!("backed up prior output -> {}", ob.display()));
    }

    let input = std::fs::read(&plan.source_pe).map_err(|e| format!("read source: {e}"))?;

    let byte_grafts: Vec<&Graft> = plan.grafts.iter().filter(|g| !g.payload.is_empty()).collect();
    let mut skipped: Vec<(u32, String)> = plan
        .grafts
        .iter()
        .filter(|g| g.payload.is_empty())
        .map(|g| (g.site_rva, "C-only graft (no machine-code payload) -- not injected".to_owned()))
        .collect();

    if byte_grafts.is_empty() {
        log("no machine-code grafts; writing a clean copy of the (pre-neutralized) image".to_owned());
        std::fs::write(&plan.out_pe, &input).map_err(|e| format!("write output: {e}"))?;
        return Ok(BuildReport {
            backup: Some(backup),
            out: plan.out_pe.clone(),
            injected: Vec::new(),
            skipped,
            section_rva: 0,
            bytes_appended: 0,
        });
    }

    log(format!("splicing {} graft(s)...", byte_grafts.len()));
    let built = build_grafted(&input, &byte_grafts)?;
    skipped.extend(built.skipped);
    for (rva, name) in &built.injected {
        log(format!("  injected {name} @ {rva:#x}"));
    }
    for (rva, why) in &skipped {
        log(format!("  skipped {rva:#x}: {why}"));
    }
    std::fs::write(&plan.out_pe, &built.bytes).map_err(|e| format!("write output: {e}"))?;
    log(format!(
        "wrote {} ({} graft byte(s) in .vmp2 @ {:#x})",
        plan.out_pe.display(),
        built.appended,
        built.section_rva
    ));
    Ok(BuildReport {
        backup: Some(backup),
        out: plan.out_pe.clone(),
        injected: built.injected,
        skipped,
        section_rva: built.section_rva,
        bytes_appended: built.appended,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detour_is_five_bytes_min_and_padded() {
        // jmp rel32 is 5 bytes; a 7-byte head pads with two NOPs.
        let d = encode_detour(0x1000, 0x5000, 7).unwrap();
        assert_eq!(d.len(), 7);
        assert_eq!(d[0], 0xE9); // jmp rel32
        assert_eq!(&d[5..], &[0x90, 0x90]);
    }

    #[test]
    fn detour_rejects_too_small_slot() {
        assert!(encode_detour(0x1000, 0x5000, 4).is_err());
    }

    #[test]
    fn replace_graft_default_is_prepend() {
        // GraftMode defaults to Prepend so a plain Graft augments, never silently
        // deletes the original body.
        assert_eq!(Graft::default().mode, GraftMode::Prepend);
    }

    #[test]
    fn stub_prepends_payload_then_relocates_head() {
        // head = `mov eax, ebx` (89 d8), 2 bytes -- but detour needs 5, so this
        // test just checks the stub layout for a single-instruction head.
        let mut head_ins = Instruction::with2(
            Code::Mov_r32_rm32,
            iced_x86::Register::EAX,
            iced_x86::Register::EBX,
        )
        .unwrap();
        head_ins.set_ip(0x2000);
        let head = Head { instrs: vec![head_ins], consumed: 2 };
        let payload = vec![0x90, 0x90]; // user code: two NOPs
        let stub = build_stub(&payload, &head, 0x5000, 0x2002).unwrap();
        // payload first,
        assert_eq!(&stub[..2], &[0x90, 0x90]);
        // then the re-encoded mov (89 d8 or 8b c3),
        assert!(stub.len() > 2 + 2);
        // and it ends with a jmp rel32 back.
        assert!(stub.contains(&0xE9));
    }
}
