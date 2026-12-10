//! Layer 1: map a parsed `vmpx-pe` image into guest [`Memory`] and build a
//! minimal x64 user-mode environment (stack, TEB/PEB stubs, import-stub IAT)
//! so a single export can be invoked under the [`Emulator`].
//!
//! Containment is unchanged: nothing here reaches host memory. Imports are
//! given sentinel addresses only (Layer 2 emulates behaviour); a call into the
//! read-only stub region stops the run with an exec fault whose address the
//! caller resolves via [`LoadedImage::resolve_stub`].

use std::collections::BTreeMap;

use vmpx_pe::PeImage;

use crate::cpu::{Cpu, RSP};
use crate::emu::Emulator;
use crate::memory::{MapError, MemFault, Memory, PAGE_SIZE, Perm};

// Section characteristics bits controlling mapped permissions.
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;

// Win64 integer argument registers, in order (RCX, RDX, R8, R9).
const ARG_REGS: [usize; 4] = [1, 2, 8, 9];

// Fixed guest layout, placed far from any plausible image base so the sparse
// map never collides with the mapped image.
const STACK_REGION: u64 = 0x0000_0010_0000_0000;
const STUB_REGION: u64 = 0x0000_0020_0000_0000;
const TEB_REGION: u64 = 0x0000_0030_0000_0000;
const DEFAULT_STACK_SIZE: u64 = 256 * 1024;
// Synthetic return target; `run_until` detects it before executing there.
// `prepare` maps its page read-only (never executable): a protected entry reads
// the byte at its return address (an int3 probe) and an unmapped page faulted.
const RETURN_SENTINEL: u64 = 0x0000_0040_DEAD_0000;
const RETURN_PROBE_BYTE: u8 = 0x90;

// TEB/PEB field offsets (x64).
const TEB_STACK_BASE: u64 = 0x08;
const TEB_STACK_LIMIT: u64 = 0x10;
const TEB_SELF: u64 = 0x30;
const TEB_PID: u64 = 0x40;
const TEB_TID: u64 = 0x48;
const TEB_PEB_PTR: u64 = 0x60;
const PEB_BEING_DEBUGGED: u64 = 0x02;
const PEB_PROCESS_HEAP: u64 = 0x30;
const PEB_NT_GLOBAL_FLAG: u64 = 0xBC;
// PEB OS version block, consistent with KUSER_SHARED_DATA (Windows 10, build 19041).
const PEB_OS_MAJOR: u64 = 0x118;
// _HEAP.Flags / ForceFlags (Vista+ x64): a normal, non-debugged process heap is
// HEAP_GROWABLE with no force flags; a debugger adds the tail/free-check bits.
const HEAP_FLAGS: u64 = 0x70;
const HEAP_FORCE_FLAGS: u64 = 0x74;
const HEAP_GROWABLE: u32 = 0x2;
/// The process heap (`PEB.ProcessHeap` == `GetProcessHeap()`).
pub(crate) const PROCESS_HEAP: u64 = TEB_REGION + 0x1000;
const PEB_IMAGE_BASE: u64 = 0x10;
const PEB_LDR: u64 = 0x18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadError {
    Map(MapError),
    Fault(MemFault),
    Layout(&'static str),
}

impl From<MapError> for LoadError {
    fn from(e: MapError) -> Self {
        LoadError::Map(e)
    }
}
impl From<MemFault> for LoadError {
    fn from(e: MemFault) -> Self {
        LoadError::Fault(e)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub stack_size: u64,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { stack_size: DEFAULT_STACK_SIZE }
    }
}

/// A mapped image plus its execution environment. Holds [`Memory`] until an
/// emulator is built from it ([`LoadedImage::prepare`]).
pub struct LoadedImage {
    pub memory: Memory,
    pub image_base: u64,
    /// Entry-point VA (`None` when the image declares no entry point).
    pub entry: Option<u64>,
    /// Export name -> VA (forwarders excluded).
    pub exports: BTreeMap<String, u64>,
    /// Stub VA -> (dll, function); the sentinel written into each IAT slot.
    pub import_stubs: BTreeMap<u64, (String, String)>,
    pub gs_base: u64,
    pub stack_base: u64,
    pub stack_top: u64,
    /// 16-byte-aligned RSP before the synthetic return address is pushed.
    pub initial_rsp: u64,
}

fn round_up(v: u64) -> u64 {
    v.div_ceil(PAGE_SIZE) * PAGE_SIZE
}

fn section_perm(ch: u32) -> Perm {
    let mut p = 0u8;
    if ch & SCN_MEM_READ != 0 {
        p |= Perm::R.0;
    }
    if ch & SCN_MEM_WRITE != 0 {
        p |= Perm::W.0;
    }
    if ch & SCN_MEM_EXECUTE != 0 {
        p |= Perm::X.0;
    }
    if p == 0 {
        p = Perm::R.0;
    }
    Perm(p)
}

/// Map `pe` at its preferred base and build the minimal environment.
///
/// Relocations: the image is always mapped at its preferred `image_base`, so
/// the relocation delta is zero and nothing is patched. (A non-preferred base
/// would require applying the base-relocation table; not needed here.)
///
/// # Errors
/// On unaligned/overlapping maps, out-of-range raw data, or structural limits.
pub fn load(pe: &PeImage, opts: &LoadOptions) -> Result<LoadedImage, LoadError> {
    let report = pe.report();
    let image_base = report.optional.image_base.0;
    let file = pe.data();
    let mut mem = Memory::new();

    // Headers, clamped so they never overlap the first section.
    let first_rva = report
        .sections
        .iter()
        .map(|s| u64::from(s.virtual_address.0))
        .min()
        .unwrap_or(u64::MAX);
    let header_len = round_up(u64::from(report.optional.size_of_headers)).min(first_rva);
    if header_len > 0 {
        mem.map(image_base, header_len, Perm::R)?;
        let n = (report.optional.size_of_headers as usize).min(file.len());
        mem.poke(image_base, &file[..n])?;
    }

    // Sections at image_base + RVA; raw bytes copied, virtual tail left zero.
    for s in &report.sections {
        let rva = u64::from(s.virtual_address.0);
        if rva & (PAGE_SIZE - 1) != 0 {
            return Err(LoadError::Layout("section RVA is not page aligned"));
        }
        let va = image_base
            .checked_add(rva)
            .ok_or(LoadError::Layout("section VA overflows"))?;
        let span = round_up(u64::from(s.mapped_span()));
        if span == 0 {
            continue;
        }
        mem.map(va, span, section_perm(s.characteristics))?;
        let raw_ptr = s.pointer_to_raw_data.0 as usize;
        let raw_len = (s.size_of_raw_data as usize).min(s.mapped_span() as usize);
        if raw_len > 0 {
            let end = raw_ptr
                .checked_add(raw_len)
                .ok_or(LoadError::Layout("section raw range overflows"))?;
            if end > file.len() {
                return Err(LoadError::Layout("section raw range exceeds file"));
            }
            mem.poke(va, &file[raw_ptr..end])?;
        }
    }

    // Exports (skip forwarders and null RVAs).
    let mut exports = BTreeMap::new();
    if let Some(dir) = report.exports.as_ref() {
        for sym in &dir.symbols {
            if sym.forwarder.is_some() || sym.rva.0 == 0 {
                continue;
            }
            if let Some(name) = &sym.name {
                exports.insert(name.clone(), image_base + u64::from(sym.rva.0));
            }
        }
    }
    let entry = (report.optional.address_of_entry_point.0 != 0)
        .then(|| image_base + u64::from(report.optional.address_of_entry_point.0));

    // Import stubs: one sentinel per imported symbol in a read-only region.
    let mut import_stubs = BTreeMap::new();
    let total_imports: usize = report.imports.iter().map(|m| m.entries.len()).sum();
    if total_imports > 0 {
        let region_len = round_up((total_imports as u64) * 8);
        mem.map(STUB_REGION, region_len, Perm::R)?;
        let mut slot = 0u64;
        for module in &report.imports {
            for sym in &module.entries {
                let stub_va = STUB_REGION + slot * 8;
                let func = sym
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("#{}", sym.ordinal.unwrap_or(0)));
                let iat_va = image_base + u64::from(sym.iat_rva.0);
                mem.poke(iat_va, &stub_va.to_le_bytes())?;
                import_stubs.insert(stub_va, (module.name.clone(), func));
                slot += 1;
            }
        }
    }

    // TEB/PEB stubs with a clean no-debugger, bare-metal anti-debug state.
    // The return-address sentinel page is mapped later (read-only) in the stack setup.
    // IMAGE_FILE_DLL (0x2000): a DLL detonated standalone has no host EXE, so its
    // PEB.ImageBaseAddress must present a synthetic main-module base, not the DLL's.
    let is_dll = report.coff.characteristics & 0x2000 != 0;
    let teb = map_teb_peb(&mut mem, image_base, is_dll)?;

    // Stack region; RSP near top, 16-aligned, with slack below for red zone.
    let stack_base = STACK_REGION;
    let stack_size = round_up(opts.stack_size.max(PAGE_SIZE));
    let stack_top = stack_base + stack_size;
    mem.map(stack_base, stack_size, Perm::RW)?;
    let initial_rsp = (stack_top - 0x200) & !0xF;
    mem.poke(teb + TEB_STACK_BASE, &stack_top.to_le_bytes())?;
    mem.poke(teb + TEB_STACK_LIMIT, &stack_base.to_le_bytes())?;

    Ok(LoadedImage {
        memory: mem,
        image_base,
        entry,
        exports,
        import_stubs,
        gs_base: teb,
        stack_base,
        stack_top,
        initial_rsp,
    })
}

/// Map the TEB/PEB page (and the process-heap header page after it) with a clean
/// no-debugger, bare-metal anti-debug state; returns the TEB (the `gs:` base).
/// Synthetic main-module (host EXE) base for a standalone DLL detonation: the
/// standard x64 EXE default load address. Distinct from any DLL base so a
/// protector's "am I the main module?" check sees the DLL as a dependency.
const SYNTHETIC_HOST_EXE_BASE: u64 = 0x1_4000_0000;

fn map_teb_peb(mem: &mut Memory, image_base: u64, is_dll: bool) -> Result<u64, LoadError> {
    let teb = TEB_REGION;
    let peb = TEB_REGION + 0x400;
    let ldr = TEB_REGION + 0x800;
    mem.map(teb, PAGE_SIZE, Perm::RW)?;
    mem.poke(teb + TEB_SELF, &teb.to_le_bytes())?;
    // TEB.ClientId must match the IDs the APIs report (GetCurrentProcessId/
    // ThreadId, NtQueryInformationProcess/Thread): a protector that cross-checks
    // GetCurrentThreadId() against gs:[0x48] directly flags a mismatch as tampering.
    mem.poke(teb + TEB_PID, &crate::ntdll::FAKE_PID.to_le_bytes())?;
    mem.poke(teb + TEB_TID, &crate::ntdll::FAKE_TID.to_le_bytes())?;
    mem.poke(teb + TEB_PEB_PTR, &peb.to_le_bytes())?;
    mem.poke(peb + PEB_BEING_DEBUGGED, &[0u8])?;
    // Clean anti-debug state: NtGlobalFlag has no FLG_HEAP_* bits and the process
    // heap carries normal (non-debug) Flags/ForceFlags.
    mem.poke(peb + PEB_NT_GLOBAL_FLAG, &0u32.to_le_bytes())?;
    mem.poke(peb + PEB_OS_MAJOR, &10u32.to_le_bytes())?; // OSMajorVersion
    mem.poke(peb + PEB_OS_MAJOR + 8, &19041u16.to_le_bytes())?; // OSBuildNumber
    mem.poke(peb + PEB_OS_MAJOR + 12, &2u32.to_le_bytes())?; // OSPlatformId = NT
    mem.map(PROCESS_HEAP, PAGE_SIZE, Perm::RW)?;
    mem.poke(PROCESS_HEAP + HEAP_FLAGS, &HEAP_GROWABLE.to_le_bytes())?;
    mem.poke(PROCESS_HEAP + HEAP_FORCE_FLAGS, &0u32.to_le_bytes())?;
    mem.poke(peb + PEB_PROCESS_HEAP, &PROCESS_HEAP.to_le_bytes())?;
    // PEB.ImageBaseAddress is the MAIN EXE's base. For a DLL detonated on its own
    // (no host EXE) it must NOT equal the DLL's base, or a protector keying on
    // "am I the main module?" (VMProtect's mandatory-ASLR gate) misidentifies the
    // DLL as the EXE and aborts. Default a DLL to a synthetic host-EXE base; an EXE
    // is its own main module. `VMPX_PEB_IMAGEBASE` overrides either (set it equal to
    // the DLL base to restore the pre-fix behaviour).
    let peb_image_base = std::env::var("VMPX_PEB_IMAGEBASE")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(if is_dll { SYNTHETIC_HOST_EXE_BASE } else { image_base });
    mem.poke(peb + PEB_IMAGE_BASE, &peb_image_base.to_le_bytes())?;
    // When PEB.ImageBaseAddress names a synthetic host EXE (DLL detonated with no
    // real EXE), map a minimal valid PE64 image there so a protector that reads the
    // host EXE's header (SizeOfImage, section table) sees sane values instead of
    // faulting / computing garbage from unmapped reads.
    if peb_image_base != image_base {
        let size = std::env::var("VMPX_FAKE_EXE_SIZE")
            .ok()
            .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            .unwrap_or(0x0200_0000); // 32 MiB
        map_fake_host_exe(mem, peb_image_base, size)?;
    }
    mem.poke(peb + PEB_LDR, &ldr.to_le_bytes())?;
    // Optional protect-run command line: build an RTL_USER_PROCESS_PARAMETERS so the
    // CRT's argv/__wargv (which reads PEB.ProcessParameters.CommandLine, NOT
    // GetCommandLineW) sees the args. Offsets (x64): PEB.ProcessParameters=0x20;
    // RTL_USER_PROCESS_PARAMETERS.CommandLine (UNICODE_STRING) at 0x70 (Len u16,
    // MaxLen u16, Buffer @ +0x78).
    if let Ok(cmd) = std::env::var("VMPX_CMDLINE") {
        let params = teb + 0xC00;
        let buf = teb + 0xE00;
        let wide: Vec<u8> = cmd.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let len = wide.len() as u16;
        mem.poke(buf, &wide)?;
        mem.poke(buf + u64::from(len), &[0u8, 0u8])?;
        mem.poke(params + 0x70, &len.to_le_bytes())?; // CommandLine.Length
        mem.poke(params + 0x72, &(len + 2).to_le_bytes())?; // MaximumLength
        mem.poke(params + 0x78, &buf.to_le_bytes())?; // Buffer
        // ImagePathName (0x60) points at argv[0] too (good enough: the full buffer).
        mem.poke(params + 0x60, &len.to_le_bytes())?;
        mem.poke(params + 0x62, &(len + 2).to_le_bytes())?;
        mem.poke(params + 0x68, &buf.to_le_bytes())?;
        mem.poke(peb + 0x20, &params.to_le_bytes())?; // PEB.ProcessParameters
    }
    // PEB_LDR_DATA: three module lists, each an empty (self-linked) LIST_ENTRY.
    for list in [ldr + 0x10, ldr + 0x20, ldr + 0x30] {
        mem.poke(list, &list.to_le_bytes())?;
        mem.poke(list + 8, &list.to_le_bytes())?;
    }
    Ok(teb)
}

/// Map a minimal valid PE64 image at `base` (a synthetic host EXE) so a protector
/// that walks the main EXE's header finds plausible values. Lays down a DOS stub
/// (`MZ`, `e_lfanew`), a PE signature, a COFF header (x64, one section,
/// EXECUTABLE|LARGE_ADDRESS_AWARE), a PE32+ optional header (`ImageBase=base`,
/// `SizeOfImage=size`, GUI subsystem), and one RWX section spanning the image.
fn map_fake_host_exe(mem: &mut Memory, base: u64, size: u64) -> Result<(), LoadError> {
    let size = size.max(0x10000) & !0xFFF;
    mem.map(base, size, Perm::RWX)?;
    let lfanew: u32 = 0x80;
    mem.poke(base, b"MZ")?;
    mem.poke(base + 0x3C, &lfanew.to_le_bytes())?;
    let pe = base + u64::from(lfanew);
    mem.poke(pe, b"PE\0\0")?;
    // COFF file header.
    mem.poke(pe + 4, &0x8664u16.to_le_bytes())?; // Machine = x64
    mem.poke(pe + 6, &1u16.to_le_bytes())?; // NumberOfSections
    mem.poke(pe + 20, &0xF0u16.to_le_bytes())?; // SizeOfOptionalHeader (PE32+)
    mem.poke(pe + 22, &0x0022u16.to_le_bytes())?; // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
    // PE32+ optional header.
    let opt = pe + 24;
    mem.poke(opt, &0x020Bu16.to_le_bytes())?; // Magic = PE32+
    mem.poke(opt + 16, &0x1000u32.to_le_bytes())?; // AddressOfEntryPoint
    mem.poke(opt + 24, &base.to_le_bytes())?; // ImageBase
    mem.poke(opt + 32, &0x1000u32.to_le_bytes())?; // SectionAlignment
    mem.poke(opt + 36, &0x200u32.to_le_bytes())?; // FileAlignment
    let size32 = u32::try_from(size).unwrap_or(u32::MAX);
    mem.poke(opt + 56, &size32.to_le_bytes())?; // SizeOfImage
    mem.poke(opt + 60, &0x400u32.to_le_bytes())?; // SizeOfHeaders
    mem.poke(opt + 68, &3u16.to_le_bytes())?; // Subsystem = CONSOLE (benign)
    mem.poke(opt + 108, &16u32.to_le_bytes())?; // NumberOfRvaAndSizes
    // One section covering the whole image.
    let sec = opt + 0xF0;
    mem.poke(sec, b".text\0\0\0")?;
    mem.poke(sec + 8, &size32.to_le_bytes())?; // VirtualSize
    mem.poke(sec + 12, &0x1000u32.to_le_bytes())?; // VirtualAddress
    mem.poke(sec + 16, &size32.to_le_bytes())?; // SizeOfRawData
    mem.poke(sec + 20, &0x400u32.to_le_bytes())?; // PointerToRawData
    mem.poke(sec + 36, &0xE0000020u32.to_le_bytes())?; // CODE|EXECUTE|READ|WRITE
    Ok(())
}

impl LoadedImage {
    #[must_use]
    pub fn export(&self, name: &str) -> Option<u64> {
        self.exports.get(name).copied()
    }

    /// Resolve a stub VA (e.g. a fault address) to its (dll, function).
    #[must_use]
    pub fn resolve_stub(&self, addr: u64) -> Option<&(String, String)> {
        self.import_stubs.get(&addr)
    }

    /// The synthetic return target; pass to `run_until` to stop on return.
    #[must_use]
    pub fn return_sentinel(&self) -> u64 {
        RETURN_SENTINEL
    }

    /// Build an [`Emulator`] positioned at `rip` with Win64 integer `args`.
    ///
    /// A return sentinel is pushed so the function's final `ret` lands on
    /// [`LoadedImage::return_sentinel`]. Consumes the image's [`Memory`].
    ///
    /// # Errors
    /// If the stack write for the return sentinel faults.
    pub fn prepare(&mut self, rip: u64, args: &[u64]) -> Result<Emulator, LoadError> {
        let mut mem = std::mem::take(&mut self.memory);
        let sp = self.initial_rsp - 8;
        // A benign, non-0xCC byte: the caller's code is not breakpointed.
        if mem.map(RETURN_SENTINEL & !(PAGE_SIZE - 1), PAGE_SIZE, Perm::R).is_ok() {
            mem.poke(RETURN_SENTINEL, &[RETURN_PROBE_BYTE])?;
        }
        // VMPX_ENTRY_RET=<hex>: override the entry return address (perturbation test
        // for whether VMProtect checks that it points into a loaded module).
        let ret = std::env::var("VMPX_ENTRY_RET")
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
            .unwrap_or(RETURN_SENTINEL);
        mem.poke(sp, &ret.to_le_bytes())?;

        let mut cpu = Cpu::new(rip);
        // Real user-mode rflags has IF (bit 9) SET — interrupts are enabled and user
        // code cannot clear IF, so it is an environment-independent constant (0x202).
        // VMProtect folds the pushf'd flags into its VM key; IF=0 (the bare Cpu::new
        // default) diverges from silicon and fails the integrity hash.
        cpu.rflags = if std::env::var_os("VMPX_NOIF").is_some() { 2 } else { 0x202 };
        cpu.gs_base = self.gs_base;
        cpu.regs[RSP] = sp;
        for (i, &v) in args.iter().take(ARG_REGS.len()).enumerate() {
            cpu.regs[ARG_REGS[i]] = v;
        }
        Ok(Emulator::new(cpu, mem))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perms_track_characteristics() {
        // W-only section is writable but not executable or readable.
        let w = section_perm(SCN_MEM_WRITE);
        assert!(w.contains(Perm::W));
        assert!(!w.contains(Perm::X));
        assert!(!w.contains(Perm::R));
        // Code section: read + execute, not write.
        let rx = section_perm(SCN_MEM_READ | SCN_MEM_EXECUTE);
        assert!(rx.contains(Perm::RX));
        assert!(!rx.contains(Perm::W));
        // No access bits default to readable so the page is still usable.
        assert_eq!(section_perm(0), Perm::R);
    }
    fn peb_of(mem: &Memory) -> u64 {
        mem.read_uint(TEB_REGION + TEB_PEB_PTR, 8).unwrap()
    }

    #[test]
    fn peb_reports_no_debugger() {
        let mut mem = Memory::new();
        let teb = map_teb_peb(&mut mem, 0x1_4000_0000, false).unwrap();
        assert_eq!(teb, TEB_REGION);
        let peb = peb_of(&mem);
        assert_eq!(mem.read_uint(peb + PEB_BEING_DEBUGGED, 1).unwrap(), 0, "BeingDebugged");
        // NtGlobalFlag carries none of FLG_HEAP_ENABLE_TAIL_CHECK (0x10),
        // FLG_HEAP_ENABLE_FREE_CHECK (0x20), FLG_HEAP_VALIDATE_PARAMETERS (0x40).
        let flag = mem.read_uint(peb + PEB_NT_GLOBAL_FLAG, 4).unwrap();
        assert_eq!(flag & 0x70, 0, "no FLG_HEAP_* debug bits");
        assert_eq!(flag, 0);
    }

    #[test]
    fn process_heap_has_normal_flags() {
        let mut mem = Memory::new();
        map_teb_peb(&mut mem, 0x1_4000_0000, false).unwrap();
        let heap = mem.read_uint(peb_of(&mem) + PEB_PROCESS_HEAP, 8).unwrap();
        assert_eq!(heap, PROCESS_HEAP, "PEB.ProcessHeap == GetProcessHeap()");
        assert_eq!(mem.read_uint(heap + HEAP_FLAGS, 4).unwrap(), 0x2, "Flags = HEAP_GROWABLE");
        assert_eq!(mem.read_uint(heap + HEAP_FORCE_FLAGS, 4).unwrap(), 0, "ForceFlags clear");
    }
}
