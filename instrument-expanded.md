# vmprotect-instrumented

[← back to vmpx-expanded](README.md)

This tool instruments running VMProtect-protected binaries. It's the dynamic
counterpart to the static lane: a declarative `.vmpx` config of composable methods
(force a verdict, swap a key, redirect a branch or function, substitute data, mock
comms) applied to a live target. Addresses are expressions
(`module + MANAGER_RVA -> deref + VERDICT_OFS`), not literals.

```bash
vmpx instrument config.vmpx                       # plan only — attaches to nothing, runs nothing
vmpx instrument config.vmpx --apply               # attach + apply (Windows; DANGEROUS)
vmpx instrument config.vmpx --apply --run-secs 60 # keep servicing polling triggers
```

Plan-only by default; `--apply` is the explicit, warned opt-in — the dynamic
counterpart to `--nativeexec`.

A minimal loader GUI lists every `.vmpx` detected under the working directory and
plans one on click: `cargo run -p vmpx-ui --bin vmpx-loader`.

## The nine methods

All nine are **transient and code-non-modifying**: the PAGE_GUARD + VEH mechanism
changes only the saved thread context and page protection, never code bytes, so
the target's CRC integrity checks still pass. Data-only methods (spoof, key swap,
memory writes) touch heap/`.data`, which the protector does not checksum.

```mermaid
flowchart TD
    CFG[.vmpx config] --> P[parse · YAML-subset]
    P --> ATT{attach}
    ATT -->|module · in-process after inject| SELF[SelfProcess]
    ATT -->|pid / process / window| REM[RemoteProcess · OpenProcess]
    SELF --> RES[resolve symbols + address expressions]
    REM --> RES
    RES --> SCAN[M9 · AOB scans define symbols]
    SCAN --> SPOOF[M2 · alloc + build + install fake object]
    SPOOF --> KEY[M3 · swap modulus · raw-RSA re-sign]
    KEY --> MEM[M1/M9 · verdict + memory writes]
    MEM --> CB[M5 · native callback · win64 args]
    CB --> BR[M4 · branch flip · VEH ZF]
    BR --> RIP[M6 · RIP redirect → shadow]
    RIP --> DATA[M7 · CreateFileW/A redirect + virtual files + file sink]
    DATA --> COMMS[M8 · mock server + connect redirect/block + net sink]
    COMMS --> EV[events · when/condition/action]
    REM -.needs VEH / hooks.-> INJ[inject agent DLL → re-attach in-process]
    INJ --> SELF
    subgraph veh[in-process VEH dispatcher]
      direction LR
      G[PAGE_GUARD] --> S[single-step] --> R[re-apply + re-arm]
    end
    subgraph sinks[in-process IAT hooks]
      direction LR
      FH[CreateFileW/A] --> FS[file sink]
      CH[ws2_32!connect] --> NS[net sink]
    end
    MEM -.immediate.-> veh
    BR -.-> veh
    RIP -.-> veh
    DATA -.-> sinks
    COMMS -.-> sinks
```

| method | what it does | status |
|---|---|---|
| **1 · Verdict override** | pin an authorization flag; `immediate` trigger re-applies it after every write via the VEH | ✅ |
| **2 · Input spoofing** | allocate a structurally valid fake object, populate its fields, install the pointer | ✅ |
| **3 · Key substitution** | overwrite the embedded modulus; **offline raw-RSA re-sign** of data files (PKCS#1 PEM → `sig = digest^d mod n`) | ✅ |
| **4 · Branch redirection** | force a branch (precise `SetRip` to the chosen successor, condition-agnostic); cross-process via agent inject | ✅ explicit · `auto` by `index` · heuristic `select:{cond,compares_reg,compares_imm,before_ret}` · **`verdict`** — a path-sensitive constant-propagation CFG lifter classifies every return (through register copies / shared epilogues, not just flat constant returns) and picks the deciding branch + direction toward `authorized:` |
| **5 · Native callback** | call the target's own auth function with crafted win64 args; optional guard-byte check | ✅ in-proc + inject |
| **6 · RIP redirect** | route a function to a devirtualized shadow copy — full-replace / trampoline / post-exec | ✅ precompiled shadow **and** `shadow_source` — an x86-64 assembler (iced `code_asm`) covering integer (all GP widths, full `[base+index*scale+disp]`, labels + `jcc`, mov/lea/movzx/movsx, ALU, shifts, mul/div, setcc, push/pop/call/ret), **SSE/SSE2** (xmm, scalar+packed, conversions, movd/movq), **x87** basics, and **common AVX** (vmov*/vaddsd/vxorps/…); the long tail is reachable via a precompiled `shadow` .bin |
| **7 · Data substitution** | file resolver (redirect / plaintext / virtual) via `CreateFileW`/`A` hook; **post-decrypt buffer swap** (signature / region / return-hook) | ✅ |
| **7 · File sink** | log every path the target opens (`CreateFileW`/`A`), with substring filter; `log` file is the cross-process channel | ✅ |
| **8 · Comms interception** | mock HTTP server; `ws2_32!connect` redirect + block (numeric **and DNS-name**, resolved via OS); IPC reply delivered on a **named pipe** | ✅ |
| **8 · Net sink** | log every outbound `connect` (`host:port`), with substring filter; `log` file is the cross-process channel | ✅ |
| **9 · Memory-overwrite engine** | general writes with `once` / `immediate` / `every_frame` / `on_change` / `conditional` triggers; AOB + pointer scans; watches | ✅ writes/scans/watches · ☐ pointer-scan |
| **Events / automation** | `when` (memory_write / api_call / event) + `condition` + `action` | ✅ parse/register · ◐ live firing |

The `.vmpx` schema (every section, with examples) is the single source of truth
in [`e:\fun\vmpx-runtime-methods.md`](README.md); the engine's `examples/`
directory carries a minimal `verdict.vmpx`, a full multi-method `full.vmpx`, and
a read-only `sinks.vmpx` (file + net sinks only).

## Static ↔ dynamic, and in-process ↔ cross-process

- **Static vs dynamic.** The static lane recovers *what* a function does; this
  lane *acts* on a running target, using that output to be precise rather than
  guess.
- **In-process vs cross-process.** A `pid`/`process`/`window` target is driven
  cross-process (`OpenProcess` + `ReadProcessMemory`/`WriteProcessMemory`), where
  the data-only methods work directly. The VEH methods and the IAT hooks (file/net
  sinks, `CreateFileW`/`A`, `ws2_32!connect`) need the target's own address space,
  so when the config requires them the engine injects its agent DLL
  (`vmpx_instrument.dll`), which re-attaches in-process and runs the whole config;
  the sink `log` files are the channel back. A `module` target binds in-process
  directly. `needs_injection()` decides, and the plan prints it ahead of time.

## Soundness & safety discipline

- **Plan-first.** Default is plan-only. `--apply` is required to touch a process,
  and prints a warning naming what it does.
- **Authorization is yours.** This lane executes and modifies live software. It
  is for malware analysis in isolated VMs, auditing software you own or are
  authorised to analyse, interoperability research, QA of your own product, and
  preservation — never to defeat licensing on software you have no right to.
- **Labeled, not silent.** Every applied method is recorded; anything that could
  not be delivered (a signature miss, a pipe that won't bind, a host that won't
  resolve) is reported, not faked. Branch choice is decoded, not guessed —
  `verdict`'s path-sensitive lifter returns `None` when the CFG doesn't separate
  cleanly, rather than forcing a wrong one.
- **Observe before you steer.** The file and net sinks change nothing — they
  only record what the target opens and dials. A sink-only config (see
  `examples/sinks.vmpx`) is the read-only first pass before any patching.
- **Air-gapped.** Like the rest of the project, the engine pulls no network
  crates; the mock server and re-signer are pure std / `num-bigint`.

## Crates

- **`vmpx-instrument-config`** — platform-agnostic: the `.vmpx` schema, a
  dependency-free YAML-subset parser, the address resolver, AOB patterns.
- **`vmpx-instrument-rt`** — Windows primitives: process/self memory, the VEH
  PAGE_GUARD dispatcher, a reusable IAT lookup/patch, module enumeration,
  injection (raw Win32 FFI).
- **`vmpx-instrument`** — the engine: nine methods, file/net sinks, the hooks and
  named-pipe responder, the mock server, the raw-RSA re-signer, the event layer,
  and the iced-backed `disasm`/`cfg`/`asm`. Builds as a `lib` and a `cdylib` (the
  injectable agent `vmpx_instrument.dll`, found beside the exe or via
  `VMPX_INSTRUMENT_AGENT`).
