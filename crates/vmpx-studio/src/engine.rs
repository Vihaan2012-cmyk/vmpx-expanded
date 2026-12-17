//! Shared tool layer for the VMP Editor.
//!
//! A single stateful [`Engine`] implements every operation the editor can do --
//! load/inspect a packed target, read its bytecode and devirtualized C, attach
//! grafts, and build a grafted binary that passes the loader's self-integrity
//! CRC. Both front-ends drive it: the egui GUI (`bin/studio.rs`) and the MCP
//! stdio server (`mcp.rs`). Keeping the ops here means the two never drift.

use std::path::{Path, PathBuf};

use iced_x86::InstructionInfoFactory;
use serde::Serialize;
use vmpx_disasm::decode_one;
use vmpx_pe::{PeImage, Rva};
use vmpx_unpack::crc_forge::{Trace, forge};
use vmpx_unpack::{UnpackLimits, decode_lzma1, lzma_lclppb, repack_streams, unpack_to_mapped_image};

use crate::graft::{Graft, GraftMode};
use crate::native_pipeline::{NativeGraft, graft_natives_auto};
use crate::{ProgramModel, program_model};

/// One disassembled instruction line (address, raw bytes, text).
#[derive(Clone, Debug, Serialize)]
pub struct Line {
    pub rva: u32,
    pub bytes: String,
    pub text: String,
}

/// Outcome of a build: where it wrote, what it did, and whether the CRC was
/// forged so the output passes the loader's self-check.
#[derive(Clone, Debug, Serialize)]
pub struct BuildOutcome {
    pub out: String,
    pub backup: Option<String>,
    pub placed: usize,
    pub skipped: Vec<(u32, String)>,
    pub neutralized: usize,
    pub overflowed: Vec<String>,
    pub forged: bool,
    pub forge_note: String,
    pub diff_bytes: usize,
}

/// Default build-output path: insert `.grafted.packed` before the target's own
/// extension (keep `.dll`/`.xpl`/etc.; none stays none).
#[must_use]
pub fn default_build_out(target: &Path) -> PathBuf {
    let stem = target.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let name = match target.extension().and_then(|e| e.to_str()) {
        Some(e) => format!("{stem}.grafted.packed.{e}"),
        None => format!("{stem}.grafted.packed"),
    };
    target.with_file_name(name)
}

/// The editor's working state and operations.
#[derive(Default)]
pub struct Engine {
    pub target: Option<PathBuf>,
    pub original: Vec<u8>,
    pub mapped: Vec<u8>,
    pub model: Option<ProgramModel>,
    pub grafts: Vec<Graft>,
    pub out_path: Option<PathBuf>,
    /// CRC read-order trace (`csum_order` bytes) for this target, if captured.
    pub trace: Vec<u8>,
    /// Detected CRC consume points (read indices where the running CRC is used).
    /// Empty = use the single file-read-end point.
    pub cons_points: Vec<usize>,
    /// Path to the `vmpx` binary for out-of-process devirt.
    pub vmpx_bin: PathBuf,
    /// Path to the `resume_native` harness, for trace capture + checkpoint detect.
    pub resume_bin: PathBuf,
}

/// A captured CRC profile: the read-order trace plus the detected consume points.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, Default)]
pub struct CrcProfile {
    /// Read indices at which the loader consumes the running CRC (one per slice).
    pub cons_points: Vec<usize>,
    /// Trace sidecar filename (relative to the target), e.g. `csum_order.bin`.
    pub trace_file: String,
}

impl Engine {
    #[must_use]
    pub fn new() -> Self {
        let vmpx_bin = ["target/release/vmpx.exe", "target/release/vmpx"]
            .into_iter()
            .find(|p| Path::new(p).exists())
            .unwrap_or("vmpx")
            .into();
        let resume_bin = [
            "target/release/examples/resume_native.exe",
            "target/release/examples/resume_native",
        ]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or("resume_native")
        .into();
        Self { vmpx_bin, resume_bin, ..Default::default() }
    }

    /// Load a packed target: unpack it, build the program model, and keep the
    /// mapped image for bytecode views.
    ///
    /// # Errors
    /// If the file cannot be read, parsed, or unpacked.
    pub fn load_target(&mut self, path: impl AsRef<Path>) -> Result<&ProgramModel, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let model = program_model(&bytes)?;
        let mapped = unpack_to_mapped_image(&bytes, UnpackLimits::default())
            .map_err(|e| e.to_string())?
            .image;
        self.target = Some(path.to_path_buf());
        self.original = bytes;
        self.mapped = mapped;
        self.model = Some(model);
        // Auto-adopt a sidecar CRC profile + trace if present.
        self.cons_points.clear();
        let dir = path.parent().unwrap_or(Path::new("."));
        let profile = path.with_extension("crcprofile.json");
        if let Ok(j) = std::fs::read_to_string(&profile) {
            if let Ok(p) = serde_json::from_str::<CrcProfile>(&j) {
                if let Ok(t) = std::fs::read(dir.join(&p.trace_file)) {
                    self.trace = t;
                }
                self.cons_points = p.cons_points;
            }
        }
        if self.trace.is_empty() {
            // Fall back to a bare trace sidecar (no detected checkpoints).
            for name in ["csum_order.bin"] {
                if let Ok(t) = std::fs::read(dir.join(name)) {
                    self.trace = t;
                    break;
                }
            }
        }
        Ok(self.model.as_ref().unwrap())
    }

    /// Disassemble up to `count` instructions at `rva` from the mapped image.
    ///
    /// # Errors
    /// If nothing is loaded or the image cannot be parsed.
    pub fn bytecode(&self, rva: u32, count: usize) -> Result<Vec<Line>, String> {
        if self.mapped.is_empty() {
            return Err("no target loaded".into());
        }
        let pe = PeImage::parse(&self.mapped).map_err(|e| e.to_string())?;
        let mut factory = InstructionInfoFactory::new();
        let mut at = Rva(rva);
        let mut out = Vec::new();
        for _ in 0..count.min(4096) {
            let Ok(ins) = decode_one(&pe, at) else { break };
            let s = ins.summary(&mut factory);
            out.push(Line {
                rva: at.0,
                bytes: s.bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(""),
                text: s.text.clone(),
            });
            at = Rva(at.0 + u32::try_from(s.bytes.len()).unwrap_or(1));
        }
        Ok(out)
    }

    /// Devirtualize/decompile the function at `rva` to C (out-of-process `vmpx`).
    ///
    /// # Errors
    /// If no target is set or the `vmpx` invocation fails.
    pub fn devirt(&self, rva: u32) -> Result<String, String> {
        let target = self.target.as_ref().ok_or("no target loaded")?;
        let out = std::process::Command::new(&self.vmpx_bin)
            .args([
                "decompile",
                "--native",
                "--rva",
                &format!("{rva:#x}"),
                "--fast",
                &target.display().to_string(),
            ])
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// Attach (or replace) a graft at `site_rva`.
    pub fn attach_graft(&mut self, site_rva: u32, payload: Vec<u8>, mode: GraftMode, name: String, c_source: String) {
        self.grafts.retain(|g| g.site_rva != site_rva);
        self.grafts.push(Graft { site_rva, name, c_source, payload, mode });
    }

    /// Remove any graft at `site_rva`. Returns whether one was removed.
    pub fn remove_graft(&mut self, site_rva: u32) -> bool {
        let before = self.grafts.len();
        self.grafts.retain(|g| g.site_rva != site_rva);
        before != self.grafts.len()
    }

    /// Set the build output path (`None` = auto).
    pub fn set_output_path(&mut self, path: Option<PathBuf>) {
        self.out_path = path;
    }

    /// Resolve the effective output path for the current target.
    #[must_use]
    pub fn resolved_out(&self) -> Option<PathBuf> {
        if let Some(p) = &self.out_path {
            return Some(p.clone());
        }
        self.target.as_deref().map(default_build_out)
    }

    /// Build: splice native grafts into `.vmp2`, repack, and -- if a CRC trace is
    /// loaded -- forge the loader's self-integrity CRC so the output passes.
    /// Writes a `.bak` backup of the target first.
    ///
    /// # Errors
    /// If nothing is loaded, no graftable payloads, or any graft/repack/forge/IO
    /// step fails.
    pub fn build(&mut self) -> Result<BuildOutcome, String> {
        self.build_with_progress(|_, _| {})
    }

    /// Build, reporting staged progress via `progress(fraction 0..=1, label)`.
    /// Stages: unpack+graft+repack -> forge CRC -> write output.
    ///
    /// # Errors
    /// If nothing is loaded, no graftable payloads, or any graft/repack/forge/IO
    /// step fails.
    pub fn build_with_progress(
        &mut self,
        mut progress: impl FnMut(f32, &str),
    ) -> Result<BuildOutcome, String> {
        progress(0.05, "reading target");
        let target = self.target.clone().ok_or("no target loaded")?;
        let model = self.model.as_ref().ok_or("no target loaded")?;
        let guard_rvas = model.guard_rvas();
        let grafts: Vec<NativeGraft> = self
            .grafts
            .iter()
            .filter(|g| !g.payload.is_empty())
            .map(|g| NativeGraft { site_rva: g.site_rva, payload: g.payload.clone(), mode: g.mode })
            .collect();
        if grafts.is_empty() {
            return Err("no machine-code grafts to splice (attach a graft with a payload)".into());
        }

        // Stub home must sit below the image-CRC range; derive its floor from the
        // trace's image (tag-0) reads, else allow anywhere.
        let crc_floor = self.image_crc_floor();
        progress(0.2, "unpacking + grafting + repacking");
        let (mut new_pe, report) =
            graft_natives_auto(&self.original, &grafts, &guard_rvas, crc_floor)?;

        // CRC forge, when a trace is available.
        progress(0.6, "forging self-integrity CRC");
        let (forged, forge_note) = if self.trace.is_empty() {
            (false, "no CRC trace loaded -> output will trip the loader's self-check (capture a trace to forge)".into())
        } else {
            match self.forge_in_place(&mut new_pe, &report.free_tails) {
                Ok(n) => (true, n),
                Err(e) => (false, format!("CRC forge failed: {e}")),
            }
        };

        let diff_bytes = new_pe.iter().zip(&self.original).filter(|(a, b)| a != b).count();

        progress(0.9, "writing output");
        let out = self.resolved_out().unwrap_or_else(|| default_build_out(&target));
        let backup = {
            let b = target.with_extension("bak");
            std::fs::copy(&target, &b).ok().map(|_| b.display().to_string())
        };
        std::fs::write(&out, &new_pe).map_err(|e| format!("write {}: {e}", out.display()))?;
        progress(1.0, "done");

        Ok(BuildOutcome {
            out: out.display().to_string(),
            backup,
            placed: report.placed.len(),
            skipped: report.skipped.clone(),
            neutralized: report.neutralized_sites,
            overflowed: report.overflowed.clone(),
            forged,
            forge_note,
            diff_bytes,
        })
    }

    /// Lowest image RVA the self-check's image-CRC covers, from the trace's
    /// image (tag-0) reads. `u32::MAX` when no trace is loaded (no range to dodge).
    #[must_use]
    pub fn image_crc_floor(&self) -> u32 {
        if self.trace.is_empty() {
            return u32::MAX;
        }
        self.trace
            .chunks_exact(5)
            .filter(|r| r[0] == 0)
            .map(|r| u32::from_le_bytes([r[1], r[2], r[3], r[4]]))
            .min()
            .unwrap_or(u32::MAX)
    }

    /// Forge the reflected CRC-32 so `edited` matches the original's running CRC
    /// at every detected consume point. `free_tails` are extra donor ranges (the
    /// repack's zeroed slot tails), which land in whatever checkpoint slice the
    /// stream ends in -- the donors that make a multi-slice edit forgeable.
    /// Returns a human note on what it did.
    ///
    /// # Errors
    /// If donor discovery or the GF(2) solve fails.
    pub fn forge_in_place(&self, edited: &mut [u8], free_tails: &[(usize, usize)]) -> Result<String, String> {
        let trace = Trace::from_bytes(&self.trace);
        let end = trace.file_read_end();
        if end == 0 {
            return Err("trace has no file reads".into());
        }
        let mut cons: Vec<usize> = self.cons_points.clone();
        if !cons.contains(&end) {
            cons.push(end);
        }
        cons.sort_unstable();
        cons.dedup();
        let donors = collect_donors(&self.original, &trace, &cons, free_tails);
        if donors.len() < 8 {
            return Err(format!("only {} donor byte(s) available", donors.len()));
        }
        forge(&self.original, edited, &trace, &cons, &donors)?;
        Ok(format!(
            "forged file-CRC across {} checkpoint(s) with {} donor byte(s)",
            cons.len(),
            donors.len()
        ))
    }

    /// Capture the CRC profile for the current target from a native pre-CRC
    /// snapshot: record the read-order trace, then detect every consume point
    /// (one flip per slice). Writes `csum_order.bin`/`csum_steps.bin` and
    /// `<target>.crcprofile.json` next to the target, and loads them.
    ///
    /// # Errors
    /// If no target is loaded, the harness is missing, or a run fails.
    pub fn capture_crc_profile(&mut self, snap: &Path) -> Result<CrcProfile, String> {
        let target = self.target.clone().ok_or("no target loaded")?;
        let dir = target.parent().unwrap_or(Path::new(".")).to_path_buf();
        let t = target.display().to_string();
        let snap_s = snap.display().to_string();
        let dir_s = dir.display().to_string();
        // 1. Trace capture: run original vs original (no flip) with TRACE_CSUM.
        let out = std::process::Command::new(&self.resume_bin)
            .args([&snap_s, &t, &t, "40000000"])
            .env("TRACE_CSUM", "1")
            .env("CSUM_OUT", &dir_s)
            .output()
            .map_err(|e| format!("resume (trace): {e}"))?;
        if !out.status.success() {
            return Err(format!("trace run failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let order = std::fs::read(dir.join("csum_order.bin")).map_err(|e| e.to_string())?;
        let steps_raw = std::fs::read(dir.join("csum_steps.bin")).map_err(|e| e.to_string())?;
        let trace = Trace::from_bytes(&order);
        let steps: Vec<u64> = steps_raw
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let file_end = trace.file_read_end();
        // 2. Checkpoint detection: one flip per slice.
        let first_idx = |c: u64| steps.partition_point(|&s| s < c);
        let mut cons_points: Vec<usize> = Vec::new();
        let mut j = trace.entries.iter().position(|(t, _)| *t == 1).unwrap_or(0);
        for _ in 0..16 {
            let off = trace.entries[j].1;
            let step = self.diverge_step(&snap_s, &t, off)?;
            let Some(c) = step else { break };
            let k = first_idx(c).min(file_end);
            if !cons_points.contains(&k) {
                cons_points.push(k);
            }
            if k >= file_end {
                break;
            }
            j = k;
        }
        if !cons_points.contains(&file_end) {
            cons_points.push(file_end);
        }
        cons_points.sort_unstable();
        cons_points.dedup();
        let profile = CrcProfile { cons_points: cons_points.clone(), trace_file: "csum_order.bin".into() };
        std::fs::write(
            target.with_extension("crcprofile.json"),
            serde_json::to_string_pretty(&profile).unwrap(),
        )
        .map_err(|e| e.to_string())?;
        self.trace = order;
        self.cons_points = cons_points;
        Ok(profile)
    }

    /// Run the resume harness with one byte of the file flipped; return the
    /// divergence step, or `None` if the flipped file never diverged.
    fn diverge_step(&self, snap: &str, target: &str, off: u32) -> Result<Option<u64>, String> {
        let out = std::process::Command::new(&self.resume_bin)
            .args([snap, target, &format!("{off:#x}"), "40000000"])
            .output()
            .map_err(|e| format!("resume (flip): {e}"))?;
        let s = String::from_utf8_lossy(&out.stdout);
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("DIVERGED at step ") {
                let n = rest.split(':').next().unwrap_or("").trim();
                return Ok(n.parse().ok());
            }
        }
        Ok(None)
    }
}

/// Zero bytes in the PE header padding (between the section-header table and the
/// first real raw section) that the CRC reads before `cons`. These are covered by
/// the self-check but never interpreted by the loader, so forging them cannot
/// change behaviour. Returns up to `cap` offsets (empty if none / header unparsable).
fn header_padding_donors(orig: &[u8], trace: &Trace, cons: usize, cap: usize) -> Vec<usize> {
    let hdr = (|| -> Option<(usize, usize)> {
        let pe_off = u32::from_le_bytes(orig.get(0x3c..0x40)?.try_into().ok()?) as usize;
        let nsec = u16::from_le_bytes(orig.get(pe_off + 6..pe_off + 8)?.try_into().ok()?) as usize;
        let opt = u16::from_le_bytes(orig.get(pe_off + 20..pe_off + 22)?.try_into().ok()?) as usize;
        let sct = pe_off + 24 + opt;
        let headers_end = sct + nsec * 40;
        let mut first_raw = orig.len();
        for i in 0..nsec {
            if let Some(b) = orig.get(sct + i * 40 + 20..sct + i * 40 + 24) {
                let praw = u32::from_le_bytes(b.try_into().unwrap()) as usize;
                if praw != 0 {
                    first_raw = first_raw.min(praw);
                }
            }
        }
        (headers_end < first_raw).then_some((headers_end, first_raw))
    })();
    let Some((start, end)) = hdr else { return Vec::new() };
    let mut donors = Vec::new();
    for off in start..end {
        if orig.get(off).copied() == Some(0)
            && trace.first_read_index(u32::try_from(off).unwrap_or(u32::MAX)).is_some_and(|i| i < cons)
        {
            donors.push(off);
            if donors.len() >= cap {
                break;
            }
        }
    }
    donors
}

/// Bitmap of file offsets consumed by *some* LZMA stream decoder ("live"). Every
/// other CRC-covered byte is dead -- slot tails, inter-stream gaps, padding --
/// and a dead byte that is also zero in the original is padding we can forge
/// freely. Because we decompress every stream, we know this exactly.
fn live_bitmap(orig: &[u8]) -> Result<Vec<bool>, String> {
    let u = unpack_to_mapped_image(orig, UnpackLimits::default()).map_err(|e| e.to_string())?;
    let (lc, lp, pb) = lzma_lclppb(u.report.packer_table.lzma_properties);
    let pe = PeImage::parse(orig).map_err(|e| e.to_string())?;
    let mut live = vec![false; orig.len()];
    for b in &u.report.blocks {
        let fo = pe.rva_to_file_offset(b.source_rva).map_err(|e| e.to_string())?.0 as usize;
        let (_, consumed) = decode_lzma1(&orig[fo..], b.decompressed_size as usize, lc, lp, pb)
            .map_err(str::to_string)?;
        for x in live.iter_mut().take((fo + consumed).min(orig.len())).skip(fo) {
            *x = true;
        }
    }
    Ok(live)
}

/// Donor byte offsets for the forge, covering every checkpoint slice an edit may
/// touch. Combines: the repack's freed slot tails, header padding, and -- the
/// abundant source -- contiguous runs of dead (non-decoder-consumed) zero bytes,
/// which are padding safe to set to any value. For each slice boundary we grab a
/// couple of consecutive >=8-byte runs read in that slice, so the GF(2) solve has
/// an invertible block per constrained checkpoint.
fn collect_donors(
    orig: &[u8],
    trace: &Trace,
    cons: &[usize],
    free_tails: &[(usize, usize)],
) -> Vec<usize> {
    let last_cons = cons.last().copied().unwrap_or(0);
    let mut donors = header_padding_donors(orig, trace, last_cons, 64);
    for &(s, e) in free_tails {
        for off in s..e.min(s + 32) {
            donors.push(off);
        }
    }
    // Dead-zero padding runs, bucketed into the slice of their first read.
    if let Ok(live) = live_bitmap(orig) {
        // For each slice window (prev_cons, cons], collect up to 2 runs of >=8
        // consecutive dead-zero bytes read in that window.
        let mut taken_per_slice = vec![0usize; cons.len()];
        let mut off = 0usize;
        while off < orig.len() {
            if !live[off] && orig[off] == 0 {
                let start = off;
                while off < orig.len() && !live[off] && orig[off] == 0 {
                    off += 1;
                }
                let run = off - start;
                if run >= 8 {
                    if let Some(idx) = trace.first_read_index(u32::try_from(start).unwrap_or(u32::MAX)) {
                        if idx < last_cons {
                            // which slice does this run's read fall in?
                            let sl = cons.iter().position(|&c| idx < c).unwrap_or(cons.len() - 1);
                            if taken_per_slice[sl] < 2 {
                                for o in start..(start + 16).min(start + run) {
                                    donors.push(o);
                                }
                                taken_per_slice[sl] += 1;
                            }
                        }
                    }
                }
            } else {
                off += 1;
            }
        }
    }
    donors.sort_unstable();
    donors.dedup();
    donors
}

/// Edit the mapped image at `rva` with `bytes`, recompress only the streams that
/// own the touched range (minimal file diff), and optionally forge the CRC.
/// Returns the new packed bytes.
///
/// This is the proven app-section edit path (e.g. flip a string/const): the
/// diff is confined to the edited stream, which sits in the final CRC
/// checkpoint slice, so a single-consume forge makes it pass.
///
/// # Errors
/// If nothing is loaded, the edit is out of range, or repack/forge fails.
pub fn patch_image_and_repack(
    original: &[u8],
    rva: usize,
    bytes: &[u8],
    trace: Option<&[u8]>,
    cons_points: &[usize],
) -> Result<(Vec<u8>, Vec<String>, bool), String> {
    let mut unpacked =
        unpack_to_mapped_image(original, UnpackLimits::default()).map_err(|e| e.to_string())?;
    let end = rva + bytes.len();
    unpacked
        .image
        .get_mut(rva..end)
        .ok_or("edit range outside image")?
        .copy_from_slice(bytes);
    // Which streams own the touched range?
    let touched: Vec<String> = unpacked
        .report
        .blocks
        .iter()
        .filter(|b| {
            let d = b.destination_rva.0 as usize;
            let de = d + b.decompressed_size as usize;
            rva < de && end > d
        })
        .map(|b| b.section_name.clone())
        .collect();
    if touched.is_empty() {
        return Err("edit does not fall inside any recovered stream".into());
    }
    let (mut new_pe, report) = repack_streams(original, &unpacked.image, Some(&touched))?;
    if !report.overflowed.is_empty() {
        return Err(format!("stream overflowed its slot: {:?}", report.overflowed));
    }
    let forged = if let Some(tb) = trace {
        let t = Trace::from_bytes(tb);
        let end = t.file_read_end();
        let mut cons: Vec<usize> = cons_points.to_vec();
        if !cons.contains(&end) {
            cons.push(end);
        }
        cons.sort_unstable();
        cons.dedup();
        let donors = collect_donors(original, &t, &cons, &report.free_tails);
        forge(original, &mut new_pe, &t, &cons, &donors)?;
        true
    } else {
        false
    };
    Ok((new_pe, touched, forged))
}
