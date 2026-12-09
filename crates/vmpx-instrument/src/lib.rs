//! Runtime instrumentation engine — the dynamic counterpart to the static
//! devirt lane. Drives the nine methods from a `.vmpx` config against a live
//! target:
//!
//! 1. verdict override · 2. input spoofing · 3. key substitution ·
//! 4. branch redirection · 5. native callback · 6. RIP redirect ·
//! 7. data substitution · 8. comms interception · 9. memory-overwrite engine,
//!
//! plus an event/automation layer. The pure decision logic (config parsing,
//! address resolution, the file resolver, the mock server, re-signing, event
//! conditions, value lowering) is unit-tested here; the live application of
//! PAGE_GUARD/VEH traps and process memory writes runs on Windows against a
//! real target.

pub mod agent;
pub mod asm;
pub mod cfg;
pub mod comms;
pub mod crypto;
pub mod data;
pub mod disasm;
pub mod env;
pub mod events;
pub mod net;
pub mod sink;

use std::path::Path;

use vmpx_instrument_config::Config;
use vmpx_instrument_config::schema::{MemWrite, Trigger};
use vmpx_instrument_rt::{MemoryAccess, Prot, RemoteProcess, SelfProcess};

use env::{Symbols, TokenBag, resolve_addr, resolve_value, scalar_u64};

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("address error: {0}")]
    Addr(String),
    #[error("runtime error: {0}")]
    Rt(#[from] vmpx_instrument_rt::RtError),
    #[error("config error: {0}")]
    Config(String),
    #[error("no target specified (need module / pid / process / window)")]
    NoTarget,
    #[error("target module {0:?} not found in the process")]
    ModuleNotFound(String),
    #[error("crypto error: {0}")]
    Crypto(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
}

impl From<vmpx_instrument_config::AddrError> for EngineError {
    fn from(e: vmpx_instrument_config::AddrError) -> Self {
        EngineError::Addr(e.to_string())
    }
}

/// One applied (or planned) instrumentation action, for logging / dry-run.
#[derive(Debug, Clone)]
pub struct Action {
    pub method: &'static str,
    pub detail: String,
}

impl Action {
    fn new(method: &'static str, detail: impl Into<String>) -> Self {
        Action {
            method,
            detail: detail.into(),
        }
    }
}

/// Which address space the engine acts on.
enum Target {
    /// This process (the engine running inside the target after injection).
    InProcess(SelfProcess),
    /// A remote process opened by handle.
    Remote(RemoteProcess),
}

/// The live instrumentation engine.
pub struct Engine {
    cfg: Config,
    target: Target,
    module_base: Option<u64>,
    in_process: bool,
    symbols: Symbols,
    tokens: TokenBag,
    actions: Vec<Action>,
    servers: Vec<comms::MockServer>,
    pipes: Vec<comms::PipeServer>,
    source: Option<String>,
}

impl Engine {
    /// Attach to the target described by the config's `target:` block. A `pid` /
    /// `process` / `window` target opens the process cross-process; a bare
    /// `module` target binds to this process (the engine running inside the
    /// target after injection); with neither, in-process against the main
    /// executable image.
    ///
    /// # Errors
    /// [`EngineError`] if the process/module is not found.
    pub fn attach(cfg: Config) -> Result<Self, EngineError> {
        let symbols = Symbols::from_config(&cfg);
        let t = &cfg.target;

        let (target, module_base, in_process): (Target, Option<u64>, bool) =
            if t.pid.is_some() || t.process.is_some() || t.window.is_some() {
                let pid = if let Some(p) = t.pid {
                    p
                } else if let Some(name) = &t.process {
                    vmpx_instrument_rt::find_process(name)?
                } else if let Some(title) = &t.window {
                    vmpx_instrument_rt::find_window_pid(title)?
                } else {
                    return Err(EngineError::NoTarget);
                };
                let proc = RemoteProcess::open(pid)?;
                let base = pick_module_base(&proc.modules()?, t.module.as_deref());
                (Target::Remote(proc), base, false)
            } else {
                // In-process: an explicit module, else the main executable image.
                let base = if let Some(module) = &t.module {
                    vmpx_instrument_rt::find_module(module)
                        .map(|m| m.base)
                        .ok_or_else(|| EngineError::ModuleNotFound(module.clone()))?
                } else {
                    vmpx_instrument_rt::main_module()
                        .map(|m| m.base)
                        .ok_or(EngineError::NoTarget)?
                };
                (Target::InProcess(SelfProcess), Some(base), true)
            };

        Ok(Engine {
            cfg,
            target,
            module_base,
            in_process,
            symbols,
            tokens: TokenBag::default(),
            actions: Vec::new(),
            servers: Vec::new(),
            pipes: Vec::new(),
            source: None,
        })
    }

    /// Record the config's raw source text, needed to hand off to the injected
    /// agent for the cross-process VEH/sink methods. The CLI supplies this.
    #[must_use]
    pub fn with_source(mut self, text: String) -> Self {
        self.source = Some(text);
        self
    }

    fn mem(&self) -> &dyn MemoryAccess {
        match &self.target {
            Target::InProcess(s) => s,
            Target::Remote(r) => r,
        }
    }

    /// A dry-run plan: every method's planned effect, resolving static values and
    /// naming deferred expressions, without attaching to a target. Works on any
    /// platform and never touches a process.
    #[must_use]
    pub fn plan(cfg: &Config) -> Vec<String> {
        let mut out = Vec::new();
        let t = &cfg.target;
        out.push(format!(
            "target: module={:?} pid={:?} process={:?} window={:?} stealth={}",
            t.module, t.pid, t.process, t.window, t.stealth
        ));
        let count = |n: usize, label: &str, lines: &mut Vec<String>| {
            if n > 0 {
                lines.push(format!("  {label}: {n}"));
            }
        };
        count(cfg.symbols.len(), "symbols", &mut out);
        count(cfg.verdict.len(), "verdict overrides (M1)", &mut out);
        count(cfg.spoof.len(), "input spoofs (M2)", &mut out);
        count(cfg.key_swap.len(), "key swaps (M3)", &mut out);
        count(cfg.branch.len(), "branch redirects (M4)", &mut out);
        count(cfg.callback.len(), "native callbacks (M5)", &mut out);
        count(cfg.redirect.len(), "RIP redirects (M6)", &mut out);
        if let Some(d) = &cfg.data {
            count(
                d.redirects.len() + d.plaintext_systems.len() + d.virtual_files.len(),
                "data substitutions (M7)",
                &mut out,
            );
            count(d.buffer_swaps.len(), "buffer swaps (M7)", &mut out);
            if d.sink.is_some() {
                out.push("  file sink (M7): 1".to_owned());
            }
        }
        if let Some(c) = &cfg.comms {
            count(c.ipc.len(), "ipc intercepts (M8)", &mut out);
            if let Some(n) = &c.network {
                if n.mock_server.is_some() {
                    out.push("  mock server (M8): 1".to_owned());
                }
                count(n.redirects.len(), "net redirects (M8)", &mut out);
                count(n.blocks.len(), "net blocks (M8)", &mut out);
                if n.sink.is_some() {
                    out.push("  net sink (M8): 1".to_owned());
                }
            }
        }
        if needs_injection(cfg) {
            out.push("  (needs in-process agent: will inject if attached cross-process)".to_owned());
        }
        if let Some(m) = &cfg.memory {
            count(m.writes.len(), "memory writes (M9)", &mut out);
            count(m.watches.len(), "watches (M9)", &mut out);
            count(m.scans.len(), "scans (M9)", &mut out);
        }
        count(cfg.events.len(), "events", &mut out);
        out
    }

    #[must_use]
    pub fn actions(&self) -> &[Action] {
        &self.actions
    }

    #[must_use]
    pub fn in_process(&self) -> bool {
        self.in_process
    }

    fn note(&mut self, method: &'static str, detail: impl Into<String>) {
        self.actions.push(Action::new(method, detail));
    }

    fn addr(&self, expr: &str) -> Result<u64, EngineError> {
        resolve_addr(expr, self.mem(), self.module_base, &self.symbols)
    }

    fn value(&self, spec: &vmpx_instrument_config::ValueSpec) -> Result<Vec<u8>, EngineError> {
        resolve_value(spec, self.mem(), self.module_base, &self.symbols, &self.tokens)
    }

    /// Apply every configured method in dependency order. Returns once the
    /// one-shot methods are applied and the persistent ones are armed (VEH traps
    /// in-process, background servers). Continuous polling triggers are serviced
    /// by [`Engine::pump`].
    ///
    /// # Errors
    /// [`EngineError`] on the first hard failure (an unresolved address, a failed
    /// write). Soft limitations (e.g. a VEH method requested cross-process) are
    /// recorded as actions and skipped.
    pub fn apply(&mut self) -> Result<(), EngineError> {
        // VEH traps (M4/5/6/7) and the in-process hooks (file/net sinks, file
        // redirection) can only run in the target's own address space. When the
        // config needs them and we are attached cross-process, inject the agent
        // and let it run the whole config in-process; the host does nothing else.
        if !self.in_process && needs_injection(&self.cfg) {
            return self.delegate_via_injection();
        }
        self.run_scans()?;
        self.run_spoofs()?;
        self.run_key_swaps()?;
        self.run_memory_writes()?;
        self.run_callbacks()?;
        self.run_branches()?;
        self.run_redirects()?;
        self.run_data()?;
        self.run_comms()?;
        self.run_events();
        Ok(())
    }

    /// Inject the agent DLL into the remote target with the config handed off on
    /// disk; the agent re-attaches in-process and runs the full config (where the
    /// VEH methods and the hooks work).
    fn delegate_via_injection(&mut self) -> Result<(), EngineError> {
        let Target::Remote(remote) = &self.target else {
            return Ok(());
        };
        let pid = remote.pid;
        let text = self
            .source
            .clone()
            .ok_or_else(|| EngineError::Other("config source text required for injection (use Engine::with_source)".into()))?;
        let handshake = agent::handshake_path(pid);
        std::fs::write(&handshake, text.as_bytes())?;
        let dll = agent_dll_path()?;
        vmpx_instrument_rt::inject_dll(remote, &dll)?;
        self.note(
            "inject",
            format!(
                "agent {dll} injected into pid {pid}; VEH methods + sinks + file redirection run in-process (handshake {})",
                handshake.display()
            ),
        );
        Ok(())
    }

    // ── Method 9: AOB / pointer scans (run first; they define symbols) ───────
    fn run_scans(&mut self) -> Result<(), EngineError> {
        let scans = self.cfg.memory.as_ref().map(|m| m.scans.clone()).unwrap_or_default();
        for scan in scans {
            if scan.ty == "aob" {
                let Some(pattern) = &scan.pattern else { continue };
                let aob = vmpx_instrument_config::Aob::parse(pattern)
                    .map_err(|e| EngineError::Config(e.to_string()))?;
                let base = self.module_base.ok_or(EngineError::NoTarget)?;
                // Scan the module image. Cap the read to a sane window.
                let size = 16 * 1024 * 1024;
                let bytes = self.mem().read(base, size).unwrap_or_default();
                if let Some(off) = aob.find(&bytes) {
                    let found = base + off as u64;
                    if let Some(name) = &scan.save_as {
                        self.symbols.set(name.clone(), found);
                    }
                    self.note("M9/scan", format!("{} -> {found:#x}", scan.save_as.as_deref().unwrap_or("?")));
                } else {
                    self.note("M9/scan", format!("pattern not found: {pattern}"));
                }
            } else {
                self.note("M9/scan", format!("{} scan is a frontier (skipped)", scan.ty));
            }
        }
        Ok(())
    }

    // ── Method 2: input spoofing ─────────────────────────────────────────────
    fn run_spoofs(&mut self) -> Result<(), EngineError> {
        let spoofs = self.cfg.spoof.clone();
        for sp in spoofs {
            let size = sp
                .struct_
                .size
                .as_ref()
                .and_then(scalar_u64)
                .unwrap_or(0x100) as usize;
            let mut buf = vec![0u8; size];
            for field in &sp.struct_.fields {
                let offset = field.offset.as_int().unwrap_or(0) as usize;
                let spec = vmpx_instrument_config::ValueSpec {
                    ty: field.ty,
                    data: None,
                    value: field.value.clone(),
                    source: field.source.clone(),
                    length: field.length,
                };
                let bytes = self.value(&spec)?;
                let end = (offset + bytes.len()).min(buf.len());
                if offset < buf.len() {
                    buf[offset..end].copy_from_slice(&bytes[..end - offset]);
                }
            }
            let base = self.mem().alloc(size, Prot::RW)?;
            self.mem().write(base, &buf)?;
            self.symbols.set(format!("spoof.{}", sp.name), base);
            self.symbols.set(format!("spoof.{}.address", sp.name), base);
            self.note("M2/spoof", format!("{} @ {base:#x} ({size} bytes)", sp.name));
            if let Some(install) = &sp.install {
                let slot = self.addr(&install.write_ptr_to)?;
                self.mem().write(slot, &base.to_le_bytes())?;
                self.note("M2/spoof", format!("installed ptr {base:#x} -> {slot:#x}"));
            }
        }
        Ok(())
    }

    // ── Method 3: key substitution + re-sign ─────────────────────────────────
    fn run_key_swaps(&mut self) -> Result<(), EngineError> {
        let swaps = self.cfg.key_swap.clone();
        for ks in swaps {
            let addr = self.addr(&ks.location)?;
            let mut key = std::fs::read(&ks.replacement)?;
            key.resize(ks.size, 0);
            self.mem().write(addr, &key)?;
            self.note("M3/key_swap", format!("{} bytes -> {addr:#x}", ks.size));
            for rs in &ks.resign {
                let data = std::fs::read(&rs.file)?;
                let pem = std::fs::read_to_string(&rs.private_key)?;
                let sig = crypto::sign_data_sha256(&data, &pem)?;
                let out = format!("{}.sig", rs.file);
                std::fs::write(&out, &sig)?;
                self.note("M3/resign", format!("{} -> {out} ({} bytes)", rs.file, sig.len()));
            }
        }
        Ok(())
    }

    // ── Methods 1 & 9: memory writes / verdict overrides ─────────────────────
    fn run_memory_writes(&mut self) -> Result<(), EngineError> {
        let mut writes: Vec<MemWrite> = self.cfg.verdict.clone();
        if let Some(m) = &self.cfg.memory {
            writes.extend(m.writes.clone());
        }
        for w in writes {
            let addr = self.addr(&w.address)?;
            let bytes = self.value(&w.value)?;
            match w.trigger {
                Trigger::Once => {
                    self.mem().write(addr, &bytes)?;
                    self.note("M1/write", format!("once {:#x} = {} bytes", addr, bytes.len()));
                }
                Trigger::Immediate => {
                    if self.in_process {
                        #[cfg(windows)]
                        {
                            vmpx_instrument_rt::veh::arm_mem_guard(addr & !0xFFF, vec![(addr, bytes.clone())])?;
                            self.mem().write(addr, &bytes)?;
                            self.note("M1/write", format!("immediate (VEH-pinned) {addr:#x}"));
                        }
                        #[cfg(not(windows))]
                        {
                            self.mem().write(addr, &bytes)?;
                        }
                    } else {
                        self.mem().write(addr, &bytes)?;
                        self.note(
                            "M1/write",
                            format!("immediate requested cross-process; wrote once {addr:#x} (VEH pinning needs injection)"),
                        );
                    }
                }
                Trigger::EveryFrame | Trigger::OnChange | Trigger::Conditional => {
                    self.mem().write(addr, &bytes)?;
                    self.note(
                        "M1/write",
                        format!("{:?} {addr:#x} applied once; call pump() to maintain", w.trigger),
                    );
                }
            }
        }
        Ok(())
    }

    // ── Method 5: native callback (in-process only) ──────────────────────────
    fn run_callbacks(&mut self) -> Result<(), EngineError> {
        let callbacks = self.cfg.callback.clone();
        for cb in callbacks {
            let func = self.addr(&cb.function)?;
            if let Some(gc) = &cb.guard_check {
                let expected = std::fs::read(&gc.expected)?;
                let actual = self.mem().read(func + gc.offset, gc.length)?;
                if actual != expected[..expected.len().min(gc.length)] {
                    self.note("M5/callback", format!("guard mismatch at {func:#x}; refusing call"));
                    continue;
                }
            }
            let mut args = [0u64; 4];
            for (i, a) in cb.args.iter().take(4).enumerate() {
                let bytes = self.value(a)?;
                let mut buf = [0u8; 8];
                buf[..bytes.len().min(8)].copy_from_slice(&bytes[..bytes.len().min(8)]);
                args[i] = u64::from_le_bytes(buf);
            }
            if self.in_process {
                #[cfg(windows)]
                {
                    let result = unsafe { call_win64(func, args) };
                    self.tokens.set("callback.result", result.to_le_bytes().to_vec());
                    self.note("M5/callback", format!("called {func:#x} -> {result:#x}"));
                }
                #[cfg(not(windows))]
                {
                    let _ = args;
                    self.note("M5/callback", "native call unsupported off Windows");
                }
            } else {
                self.note("M5/callback", format!("call {func:#x} needs in-process (inject) with 4-arg ABI"));
            }
        }
        Ok(())
    }

    /// Decode the function at `anchor` and return the address of its `index`-th
    /// conditional branch (the site the ZF-flip arms).
    fn find_branch_site(&self, anchor: u64, index: usize) -> Result<u64, EngineError> {
        // A single function body easily fits in 8 KiB; decoding stops at its ret.
        let code = self.mem().read(anchor, 8 * 1024)?;
        disasm::find_nth_jcc(&code, anchor, index).ok_or_else(|| {
            EngineError::Other(format!(
                "no conditional branch #{index} found in the function at {anchor:#x}"
            ))
        })
    }

    /// The `(taken_target, fallthrough)` edges of the jcc at `site`.
    fn jcc_edges(&self, site: u64) -> Result<(u64, u64), EngineError> {
        let code = self.mem().read(site, 16)?;
        disasm::jcc_edges(&code, site)
            .ok_or_else(|| EngineError::Other(format!("no conditional branch decoded at {site:#x}")))
    }

    // ── Method 4: branch redirection (in-process VEH) ────────────────────────
    fn run_branches(&mut self) -> Result<(), EngineError> {
        use vmpx_instrument_config::schema::BranchTarget;
        let branches = self.cfg.branch.clone();
        for b in branches {
            // `redirect_to = Some(dest)` -> SetRip(dest); `None` -> flip ZF.
            let (site, redirect_to): (u64, Option<u64>) = match &b.target {
                // Semantic lifter: build the CFG, classify returns, force the
                // deciding branch toward the authorized return.
                BranchTarget::Expr(e) if e == "verdict" => {
                    let Some(func_expr) = &b.function else {
                        self.note("M4/branch", "target: verdict needs a `function:`; skipped");
                        continue;
                    };
                    let anchor = self.addr(func_expr)?;
                    let want = verdict_of(b.authorized.as_ref());
                    let code = self.mem().read(anchor, 8 * 1024)?;
                    let Some(choice) = cfg::choose_verdict_branch(&code, anchor, want) else {
                        self.note("M4/branch", format!("verdict: no branch in fn {anchor:#x} cleanly decides {want:?}; skipped"));
                        continue;
                    };
                    self.note("M4/branch", format!("verdict({want:?}): fn {anchor:#x} -> branch {:#x}, force {} to {:#x}", choice.branch_ip, if choice.take { "taken" } else { "fallthrough" }, choice.authorized_dest()));
                    (choice.branch_ip, Some(choice.authorized_dest()))
                }
                BranchTarget::Expr(e) if e == "auto" => {
                    let Some(func_expr) = &b.function else {
                        self.note("M4/branch", "target: auto needs a `function:` to search; skipped");
                        continue;
                    };
                    let anchor = self.addr(func_expr)?;
                    let site = if let Some(sel) = &b.select {
                        let code = self.mem().read(anchor, 8 * 1024)?;
                        let sites = disasm::collect_jcc(&code, anchor);
                        let Some(site) = disasm::select_jcc(
                            &sites,
                            sel.cond.as_deref(),
                            sel.compares_reg.as_deref(),
                            sel.compares_imm,
                            sel.nth.unwrap_or(0),
                            sel.before_ret,
                        ) else {
                            self.note("M4/branch", format!("auto/select matched no branch in fn {anchor:#x} ({} candidates)", sites.len()));
                            continue;
                        };
                        self.note("M4/branch", format!("auto/select: fn {anchor:#x} -> {site:#x} (cond={:?} reg={:?} imm={:?} before_ret={})", sel.cond, sel.compares_reg, sel.compares_imm, sel.before_ret));
                        site
                    } else {
                        let idx = b.index.unwrap_or(0);
                        let site = self.find_branch_site(anchor, idx)?;
                        self.note("M4/branch", format!("auto: jcc #{idx} in fn {anchor:#x} -> {site:#x}"));
                        site
                    };
                    (site, self.force_dest(&b.force, site)?)
                }
                BranchTarget::Expr(e) => {
                    let site = self.addr(e)?;
                    (site, self.force_dest(&b.force, site)?)
                }
                BranchTarget::Structured { function_rva, branch_index } => {
                    let base = self.module_base.ok_or(EngineError::NoTarget)?;
                    let rva = function_rva.as_int().unwrap_or(0) as u64;
                    let site = self.find_branch_site(base + rva, *branch_index)?;
                    self.note("M4/branch", format!("structured: jcc #{branch_index} in fn {:#x} -> {site:#x}", base + rva));
                    (site, self.force_dest(&b.force, site)?)
                }
            };
            if self.in_process {
                #[cfg(windows)]
                {
                    use vmpx_instrument_rt::veh::{CodeAction, arm_code_trap};
                    let action = match redirect_to {
                        Some(dest) => CodeAction::SetRip(dest),
                        None => CodeAction::FlipZf,
                    };
                    arm_code_trap(site, action)?;
                    match redirect_to {
                        Some(dest) => self.note("M4/branch", format!("armed RIP-force @ {site:#x} -> {dest:#x}")),
                        None => self.note("M4/branch", format!("armed ZF-flip trap @ {site:#x}")),
                    }
                }
                #[cfg(not(windows))]
                self.note("M4/branch", "branch control unsupported off Windows");
            } else {
                self.note("M4/branch", format!("branch control @ {site:#x} needs in-process (inject)"));
            }
        }
        Ok(())
    }

    /// Resolve a `force: taken/not_taken` into the concrete successor address to
    /// `SetRip` to (condition-agnostic), or `None` for a plain ZF flip.
    fn force_dest(
        &self,
        force: &Option<vmpx_instrument_config::schema::BranchForce>,
        site: u64,
    ) -> Result<Option<u64>, EngineError> {
        use vmpx_instrument_config::schema::BranchForce;
        match force {
            None => Ok(None),
            Some(f) => {
                let (target, fallthrough) = self.jcc_edges(site)?;
                Ok(Some(match f {
                    BranchForce::Taken => target,
                    BranchForce::NotTaken => fallthrough,
                }))
            }
        }
    }

    // ── Method 6: RIP redirect (in-process VEH) ──────────────────────────────
    fn run_redirects(&mut self) -> Result<(), EngineError> {
        use vmpx_instrument_config::schema::RedirectMode;
        let redirects = self.cfg.redirect.clone();
        for r in redirects {
            let func = self.addr(&r.function)?;
            let shadow = if let Some(path) = &r.shadow {
                let bytes = std::fs::read(path)?;
                let at = self.mem().alloc(bytes.len().max(1), Prot::RWX)?;
                self.mem().write(at, &bytes)?;
                self.note("M6/redirect", format!("shadow {} bytes -> {at:#x}", bytes.len()));
                at
            } else if let Some(src_path) = &r.shadow_source {
                // Compile the assembly source at attach time. Two passes: size it
                // at ip=0, allocate (with slack), then assemble at the real base so
                // any position-dependent encodings resolve correctly.
                let src = std::fs::read_to_string(src_path)?;
                let probe = asm::assemble_text(&src, 0).map_err(EngineError::Other)?;
                let at = self.mem().alloc(probe.len() + 16, Prot::RWX)?;
                let bytes = asm::assemble_text(&src, at).map_err(EngineError::Other)?;
                self.mem().write(at, &bytes)?;
                self.note("M6/redirect", format!("shadow_source compiled {} bytes -> {at:#x}", bytes.len()));
                at
            } else {
                self.note("M6/redirect", "no shadow / shadow_source specified; skipped");
                continue;
            };
            if self.in_process {
                #[cfg(windows)]
                {
                    use vmpx_instrument_rt::veh::{CodeAction, arm_code_trap};
                    match r.mode {
                        RedirectMode::FullReplace | RedirectMode::Trampoline => {
                            arm_code_trap(func, CodeAction::SetRip(shadow))?;
                            self.note("M6/redirect", format!("{:?} {func:#x} -> shadow {shadow:#x}", r.mode));
                        }
                        RedirectMode::PostExec => {
                            let mut writes = Vec::new();
                            if let Some(pe) = &r.post_exec {
                                for w in &pe.after_return {
                                    let a = self.addr(&w.address)?;
                                    let v = self.value(&w.value)?;
                                    writes.push((a, v));
                                }
                            }
                            arm_code_trap(func, CodeAction::ApplyWrites(writes))?;
                            self.note("M6/redirect", format!("post_exec fixups armed @ {func:#x}"));
                        }
                    }
                }
                #[cfg(not(windows))]
                self.note("M6/redirect", "RIP redirect unsupported off Windows");
            } else {
                self.note("M6/redirect", format!("redirect {func:#x} -> {shadow:#x} needs in-process (inject)"));
            }
        }
        Ok(())
    }

    // ── Method 7: data substitution + file sink ──────────────────────────────
    fn run_data(&mut self) -> Result<(), EngineError> {
        let Some(section) = self.cfg.data.clone() else { return Ok(()) };

        // Post-decrypt buffer swaps are plain memory reads/writes, so they work
        // in- or cross-process; run them first.
        self.run_buffer_swaps(&section)?;

        let resolver = data::FileResolver::from_section(&section);
        let has_rules = resolver.rule_count() > 0;
        let sink = section.sink.clone();
        self.note("M7/data", format!("{} file rule(s)", resolver.rule_count()));
        if let Some(s) = &sink {
            self.note("file-sink", format!("enabled (log={:?}, filter={:?})", s.log, s.filter));
        }

        if !has_rules && sink.is_none() {
            return Ok(());
        }

        if self.in_process {
            #[cfg(windows)]
            {
                if let Some(s) = &sink {
                    sink::init_file_sink(s.log.clone(), s.filter.clone());
                }
                if let Some(base) = self.module_base {
                    let ansi = sink.as_ref().is_none_or(|s| s.ansi);
                    match data::install_file_hooks(base, resolver, ansi) {
                        Ok(()) => self.note("M7/data", "CreateFileW/A IAT hooks installed"),
                        Err(e) => self.note("M7/data", format!("hook not installed: {e}")),
                    }
                }
            }
            #[cfg(not(windows))]
            let _ = resolver;
        } else {
            self.note("M7/data", "file redirection + file sink need in-process (inject); delegating");
        }
        Ok(())
    }

    // ── Method 7: post-decrypt buffer swap ────────────────────────────────────
    fn run_buffer_swaps(
        &mut self,
        section: &vmpx_instrument_config::schema::DataSection,
    ) -> Result<(), EngineError> {
        for bs in &section.buffer_swaps {
            let replacement = std::fs::read(&bs.replacement)?;
            let n = bs.replacement_size.unwrap_or(replacement.len()).min(replacement.len());
            let payload = &replacement[..n];
            match bs.detect.method.as_str() {
                // Signature match: scan a region for the decrypted buffer's magic
                // bytes, then overwrite in place.
                "bytes" | "signature" => {
                    let Some(sig) = &bs.detect.bytes else {
                        self.note("M7/buffer_swap", "signature detect without `bytes`; skipped");
                        continue;
                    };
                    let sig: Vec<u8> = sig.iter().map(|&b| b as u8).collect();
                    let (scan_base, scan_len) = self.scan_window(bs.detect.region.as_deref())?;
                    let hay = self.mem().read(scan_base, scan_len).unwrap_or_default();
                    match find_subslice(&hay, &sig) {
                        Some(off) => {
                            let addr = scan_base + off as u64;
                            self.mem().write(addr, payload)?;
                            self.note("M7/buffer_swap", format!("signature hit @ {addr:#x}; wrote {} bytes", payload.len()));
                        }
                        None => self.note("M7/buffer_swap", "signature not found in scan window"),
                    }
                }
                // Explicit region: overwrite at a resolved address.
                "region" => {
                    let Some(region) = &bs.detect.region else {
                        self.note("M7/buffer_swap", "region detect without `region`; skipped");
                        continue;
                    };
                    let addr = self.addr(region)?;
                    self.mem().write(addr, payload)?;
                    self.note("M7/buffer_swap", format!("region @ {addr:#x}; wrote {} bytes", payload.len()));
                }
                // Post-decrypt return hook: fire the overwrite when the decrypt
                // routine returns, pinning `region` to the replacement.
                "function" => {
                    let (Some(func), Some(region)) = (&bs.detect.function, &bs.detect.region) else {
                        self.note("M7/buffer_swap", "function detect needs both `function` and `region`; skipped");
                        continue;
                    };
                    let faddr = self.addr(func)?;
                    let raddr = self.addr(region)?;
                    let bytes = payload.to_vec();
                    if self.in_process {
                        #[cfg(windows)]
                        {
                            use vmpx_instrument_rt::veh::{CodeAction, arm_code_trap};
                            arm_code_trap(faddr, CodeAction::ApplyWrites(vec![(raddr, bytes)]))?;
                            self.note("M7/buffer_swap", format!("post-decrypt trap @ {faddr:#x} -> write {raddr:#x}"));
                        }
                        #[cfg(not(windows))]
                        let _ = bytes;
                    } else {
                        self.note("M7/buffer_swap", format!("post-decrypt trap @ {faddr:#x} needs in-process (inject)"));
                    }
                }
                other => self.note("M7/buffer_swap", format!("unknown detect method {other:?}; skipped")),
            }
        }
        Ok(())
    }

    /// A `(base, len)` scan window: the resolved `region` start with a 1 MiB
    /// window, or the whole module image (capped at 16 MiB).
    fn scan_window(&self, region: Option<&str>) -> Result<(u64, usize), EngineError> {
        if let Some(r) = region {
            Ok((self.addr(r)?, 1024 * 1024))
        } else {
            let base = self.module_base.ok_or(EngineError::NoTarget)?;
            Ok((base, 16 * 1024 * 1024))
        }
    }

    // ── Method 8: comms interception ──────────────────────────────────────────
    fn run_comms(&mut self) -> Result<(), EngineError> {
        let comms = self.cfg.comms.clone();
        let Some(comms) = comms else { return Ok(()) };
        for ipc in &comms.ipc {
            self.note("M8/ipc", format!("intercept {} -> reply {}", ipc.intercept, ipc.respond_with));
            // Live delivery: if a pipe is named, stand up a responder serving the
            // lowered reply payload.
            if let Some(pipe) = &ipc.pipe {
                let mut payload = Vec::new();
                for spec in &ipc.reply_data {
                    payload.extend(self.value(spec)?);
                }
                match comms::serve_pipe(pipe, payload.clone()) {
                    Ok(server) => {
                        self.note("M8/ipc", format!("pipe responder on {pipe} ({} reply bytes)", payload.len()));
                        self.pipes.push(server);
                    }
                    Err(e) => self.note("M8/ipc", format!("pipe {pipe} not served: {e}")),
                }
            }
        }
        if let Some(net) = &comms.network {
            if let Some(mock) = &net.mock_server {
                match comms::MockServer::start(mock) {
                    Ok(server) => {
                        self.note("M8/mock", format!("serving on {} ({} route(s))", server.addr(), mock.routes.len()));
                        self.servers.push(server);
                    }
                    Err(e) => self.note("M8/mock", format!("bind failed: {e}")),
                }
            }
            for r in &net.redirects {
                self.note("M8/net", format!("redirect {} -> {}", r.from, r.to));
            }
            for b in &net.blocks {
                self.note("M8/net", format!("block {}", b.host));
            }

            // Net sink + connect steering (in-process `ws2_32!connect` hook).
            let (policy, dropped) = net::NetPolicy::from_network(net);
            for d in dropped {
                self.note("M8/net", format!("dropped {d}"));
            }
            let want_hook = net.sink.is_some() || !policy.is_empty();
            if let Some(s) = &net.sink {
                self.note("net-sink", format!("enabled (log={:?}, filter={:?})", s.log, s.filter));
            }
            if want_hook {
                if self.in_process {
                    #[cfg(windows)]
                    {
                        if let Some(s) = &net.sink {
                            sink::init_net_sink(s.log.clone(), s.filter.clone());
                        }
                        if let Some(base) = self.module_base {
                            match net::install_connect_hook(base, policy) {
                                Ok(()) => self.note("M8/net", "ws2_32!connect hook installed"),
                                Err(e) => self.note("M8/net", format!("connect hook not installed: {e}")),
                            }
                        }
                    }
                } else {
                    self.note("M8/net", "net sink + connect steering need in-process (inject); delegating");
                }
            }
        }
        Ok(())
    }

    // ── Events / automation ───────────────────────────────────────────────────
    fn run_events(&mut self) {
        let events = self.cfg.events.clone();
        for ev in events {
            let when = events::parse_when(&ev.when);
            let cond = ev.condition.as_deref().and_then(events::parse_condition);
            self.note(
                "event",
                format!("{}: when {:?}{}", ev.name, when, if cond.is_some() { " [conditional]" } else { "" }),
            );
        }
    }

    /// Re-apply polling triggers (`every_frame` / `on_change` / `conditional`)
    /// once. Call in a loop while the target runs. In-process `immediate` writes
    /// are maintained by the VEH and need no pump.
    ///
    /// # Errors
    /// [`EngineError`] on a failed resolution or write.
    pub fn pump(&mut self) -> Result<(), EngineError> {
        let mut writes: Vec<MemWrite> = Vec::new();
        if let Some(m) = &self.cfg.memory {
            writes.extend(m.writes.iter().filter(|w| {
                matches!(w.trigger, Trigger::EveryFrame | Trigger::OnChange | Trigger::Conditional)
            }).cloned());
        }
        for w in writes {
            let addr = self.addr(&w.address)?;
            let bytes = self.value(&w.value)?;
            let apply = match (w.trigger, &w.condition) {
                (Trigger::Conditional, Some(c)) => {
                    let cur = self.mem().read_u64(addr).unwrap_or(0) as i128;
                    let target = c.value.as_int().unwrap_or(0);
                    use vmpx_instrument_config::schema::CmpOp;
                    match c.op {
                        CmpOp::Eq => cur == target,
                        CmpOp::Neq => cur != target,
                        CmpOp::Gt => cur > target,
                        CmpOp::Lt => cur < target,
                    }
                }
                (Trigger::OnChange, _) => self.mem().read(addr, bytes.len()).map(|cur| cur != bytes).unwrap_or(true),
                _ => true,
            };
            if apply {
                self.mem().write(addr, &bytes)?;
            }
        }
        Ok(())
    }
}

/// Interpret a branch `authorized:` scalar as a [`cfg::Verdict`]. An integer
/// means `eax == N`; `"zero"` means `== 0`; anything else (incl. the default)
/// means non-zero.
fn verdict_of(s: Option<&vmpx_instrument_config::value::Scalar>) -> cfg::Verdict {
    match s {
        Some(sc) if sc.as_int().is_some() => cfg::Verdict::Eq(sc.as_int().unwrap() as i64),
        Some(sc) if sc.as_str() == Some("zero") => cfg::Verdict::Zero,
        _ => cfg::Verdict::NonZero,
    }
}

/// First offset of `needle` in `hay`, or `None`.
fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn pick_module_base(modules: &[vmpx_instrument_rt::Module], want: Option<&str>) -> Option<u64> {
    if let Some(name) = want {
        let lower = name.to_ascii_lowercase();
        if let Some(m) = modules.iter().find(|m| m.name.to_ascii_lowercase() == lower) {
            return Some(m.base);
        }
    }
    modules.first().map(|m| m.base)
}

/// Call a Win64 function pointer with up to four integer arguments (rcx, rdx,
/// r8, r9). In-process only.
#[cfg(windows)]
unsafe fn call_win64(func: u64, args: [u64; 4]) -> u64 {
    let f: unsafe extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(func) };
    unsafe { f(args[0], args[1], args[2], args[3]) }
}

/// Does this config need an in-process agent (VEH traps, the file/net sinks, or
/// file redirection) that cannot run cross-process via plain memory R/W?
#[must_use]
pub fn needs_injection(cfg: &Config) -> bool {
    if !cfg.branch.is_empty() || !cfg.callback.is_empty() || !cfg.redirect.is_empty() {
        return true;
    }
    if cfg.verdict.iter().any(|w| w.trigger == Trigger::Immediate) {
        return true;
    }
    if let Some(m) = &cfg.memory
        && m.writes.iter().any(|w| w.trigger == Trigger::Immediate)
    {
        return true;
    }
    if let Some(d) = &cfg.data
        && (d.sink.is_some()
            || !d.redirects.is_empty()
            || !d.plaintext_systems.is_empty()
            || !d.virtual_files.is_empty())
    {
        return true;
    }
    if let Some(c) = &cfg.comms
        && let Some(n) = &c.network
        && (n.sink.is_some() || !n.redirects.is_empty() || !n.blocks.is_empty())
    {
        return true;
    }
    false
}

/// Locate the injectable agent DLL: the `VMPX_INSTRUMENT_AGENT` override, else
/// `vmpx_instrument.dll` beside the running executable.
fn agent_dll_path() -> Result<String, EngineError> {
    if let Ok(p) = std::env::var("VMPX_INSTRUMENT_AGENT") {
        return Ok(p);
    }
    let exe = std::env::current_exe()?;
    let dll = exe
        .parent()
        .map(|d| d.join("vmpx_instrument.dll"))
        .ok_or_else(|| EngineError::Other("cannot locate executable directory for agent DLL".into()))?;
    if !dll.exists() {
        return Err(EngineError::Other(format!(
            "agent DLL not found at {} (build the vmpx-instrument cdylib, or set VMPX_INSTRUMENT_AGENT)",
            dll.display()
        )));
    }
    Ok(dll.to_string_lossy().into_owned())
}

/// Collected file-sink lines observed so far (in-process only; cross-process
/// output goes to the configured `log` file).
#[must_use]
pub fn file_sink_lines() -> Vec<String> {
    sink::file_lines()
}

/// Collected net-sink lines observed so far.
#[must_use]
pub fn net_sink_lines() -> Vec<String> {
    sink::net_lines()
}

/// Parse a `.vmpx` config file from disk.
///
/// # Errors
/// [`EngineError`] if the file cannot be read or parsed.
pub fn load_config(path: &Path) -> Result<Config, EngineError> {
    Ok(load_config_with_text(path)?.0)
}

/// Parse a `.vmpx` config file, returning both the parsed config and its raw
/// source text (the text is needed to hand off to the injected agent).
///
/// # Errors
/// [`EngineError`] if the file cannot be read or parsed.
pub fn load_config_with_text(path: &Path) -> Result<(Config, String), EngineError> {
    let text = std::fs::read_to_string(path)?;
    let cfg = vmpx_instrument_config::parse(&text).map_err(|e| EngineError::Config(e.to_string()))?;
    Ok((cfg, text))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: &str = r#"
target:
  module: "protected.dll"
  stealth: 1
symbols:
  MANAGER_RVA: 0x1A2B3C
  VERDICT_OFS: 0x100
spoof:
  - name: "fake_lease"
    struct:
      size: 0x100
      fields:
        - { offset: 0x08, type: u8, value: 1 }
memory:
  writes:
    - address: "module + MANAGER_RVA -> deref + VERDICT_OFS"
      value: { type: u8, data: 1 }
      trigger: immediate
  scans:
    - type: aob
      pattern: "48 8B ?? ?? ?? ?? ?? 48 83 C0 8C"
      save_as: "verdict_getter"
comms:
  network:
    mock_server:
      bind: "127.0.0.1:0"
      routes:
        - method: POST
          path: "/api/activate"
          response: { status: 200, body: { status: "active" } }
events:
  - name: "verdict_forced"
    when: memory_write("structs.LicenseManager.verdict")
    condition: "structs.LicenseManager.verdict == 0"
"#;

    const SINKS: &str = r#"
target:
  process: "protected.exe"
data:
  sink:
    log: "out/file_opens.log"
comms:
  network:
    sink:
      log: "out/connects.log"
"#;

    #[test]
    fn plan_lists_every_method() {
        let cfg = vmpx_instrument_config::parse(FULL).unwrap();
        let plan = Engine::plan(&cfg);
        let joined = plan.join("\n");
        assert!(joined.contains("input spoofs (M2): 1"), "{joined}");
        assert!(joined.contains("memory writes (M9): 1"), "{joined}");
        assert!(joined.contains("scans (M9): 1"), "{joined}");
        assert!(joined.contains("mock server (M8): 1"), "{joined}");
        assert!(joined.contains("events: 1"), "{joined}");
    }

    #[test]
    fn plan_lists_sinks_and_injection_note() {
        let cfg = vmpx_instrument_config::parse(SINKS).unwrap();
        let joined = Engine::plan(&cfg).join("\n");
        assert!(joined.contains("file sink (M7): 1"), "{joined}");
        assert!(joined.contains("net sink (M8): 1"), "{joined}");
        assert!(joined.contains("needs in-process agent"), "{joined}");
    }

    #[test]
    fn needs_injection_covers_veh_and_sinks() {
        // Sinks alone need injection.
        assert!(needs_injection(&vmpx_instrument_config::parse(SINKS).unwrap()));
        // A plain `once` memory write (data-only) does not.
        let plain = "memory:\n  writes:\n    - address: \"module + 0x10\"\n      value: { type: u8, data: 1 }\n      trigger: once\n";
        assert!(!needs_injection(&vmpx_instrument_config::parse(plain).unwrap()));
        // A branch redirect does.
        let branch = "branch:\n  - target: \"module + 0x1000\"\n    force: taken\n";
        assert!(needs_injection(&vmpx_instrument_config::parse(branch).unwrap()));
    }
}
