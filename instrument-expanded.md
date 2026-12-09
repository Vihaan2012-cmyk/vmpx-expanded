# vmprotect-instrumented

[← back to vmpx-expanded](README.md)

The static lane never runs the sample; this is the **dynamic** lane. Once a
function has been devirtualized, *runtime instrumentation* uses what the static
analysis recovered — struct layouts, function RVAs, branch sites, the embedded
key — to observe and steer a running target: force a verdict, feed a crafted
input through the target's own verified code, swap a key, flip a branch, route a
function through a devirtualized shadow copy, serve plaintext data, or answer a
license server locally.

It is **config-driven**. A single declarative `.vmpx` file describes the target
and the methods; the engine parses it, resolves every address against the live
process, and applies the methods in dependency order. Nothing is hard-coded —
addresses are expressions (`module + MANAGER_RVA -> deref + VERDICT_OFS`), not
literals baked into a build.

```bash
# Plan only — parse the config, resolve nothing, attach to nothing, run nothing:
vmpx instrument config.vmpx

# Apply — attach to the live target and apply every method (Windows; DANGEROUS):
vmpx instrument config.vmpx --apply
vmpx instrument config.vmpx --apply --run-secs 60   # keep servicing polling triggers
```

`vmpx instrument` is **plan-only by default**: without `--apply` it reads the
config and prints what it *would* do without touching any process. `--apply` is
the explicit, warned opt-in that attaches to and modifies a live process — the
dynamic counterpart to `--nativeexec` on the static side.

## The nine methods

All nine are **transient and code-non-modifying** where it matters: the
PAGE_GUARD + VEH mechanism changes only the saved thread context and page
protection, never code bytes, so the target's own CRC integrity checks still
pass. Data-only methods (spoof, key swap, memory writes) touch heap/`.data`,
which the protector does not checksum.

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

Two independent axes, like the Themida lane's unpack/devirt split:

- **Static vs dynamic.** The static lane recovers *what* a function does without
  running it; this lane *acts* on a running target. Devirtualization output
  (struct layouts, RVAs, the branch map) is the input that makes the dynamic
  methods precise rather than guessed.
- **In-process vs cross-process.** A `pid` / `process` / `window` target is
  driven **cross-process** (`OpenProcess` + `ReadProcessMemory` /
  `WriteProcessMemory` / `VirtualProtectEx`): data-only methods (verdict once,
  spoof, key swap, memory writes, mock server) work directly. The **VEH**
  methods — `immediate` pinning, branch flip, RIP redirect, the 4-arg native
  call — and the **in-process hooks** — `CreateFileW`/`A` redirect, the file
  sink, the `ws2_32!connect` redirect/block and net sink — run in the target's
  own address space. When the config needs any of them and the target is
  cross-process, the engine **injects its own agent DLL** (`vmpx_instrument.dll`,
  the crate's `cdylib`): it writes the config to a handshake file keyed by the
  target PID, `LoadLibrary`-injects the DLL, and the agent's `DllMain` re-attaches
  **in-process** and runs the whole config where those mechanisms work. The sink
  `log` files are the channel back to the host. A `module` target (or no target
  selector) binds in-process directly, no injection needed. `needs_injection()`
  decides this, and the plan prints it ahead of time.

## Soundness & safety discipline

- **Plan-first.** Default is plan-only. `--apply` is required to touch a process,
  and prints a warning naming what it does.
- **Authorization is yours.** This lane executes and modifies live software. It
  is for malware analysis in isolated VMs, auditing software you own or are
  authorised to analyse, interoperability research, QA of your own product, and
  preservation — never to defeat licensing on software you have no right to.
- **Labeled, not silent.** Every applied method is recorded as an action; a
  method that could not be delivered (a signature that did not match, a pipe that
  could not bind, a `to` host that would not resolve) is reported, not faked. A
  cross-process config that needs the in-process mechanisms is delivered by
  injecting the agent, and the injection itself is recorded. Branch choice is
  decoded, not guessed: `auto`/`select`/`verdict` all run on the function's real
  instructions, and `verdict`'s path-sensitive lifter returns `None` (reported,
  not forced) when the CFG does not separate cleanly into authorized/unauthorized
  returns, or when its bounded state budget trips. `shadow_source` is assembled at
  attach time by the integer+SSE/AVX/x87 assembler; DNS-name
  `connect` redirects resolve through the OS resolver (a local `getaddrinfo`, not
  a network crate). The named-pipe IPC responder stops cleanly (overlapped
  `ConnectNamedPipe` + a stop event), so it does not outlive the engine.
- **Observe before you steer.** The file and net sinks change nothing — they
  only record what the target opens and dials. A sink-only config (see
  `examples/sinks.vmpx`) is the read-only first pass before any patching.
- **Air-gapped.** Like the rest of the project, the engine pulls no network
  crates; the mock server and re-signer are pure std / `num-bigint`.

## Crates

`vmpx-instrument-config` is the platform-agnostic front half — the `.vmpx`
schema, a dependency-free YAML-subset parser, the address-expression resolver,
and AOB patterns (fully unit-tested, no target needed). `vmpx-instrument-rt` is
the Windows runtime layer — process/self memory, `VirtualProtect`, the VEH
PAGE_GUARD/single-step dispatcher, a reusable IAT lookup/patch primitive, module
enumeration, injection (raw Win32 FFI, so it opts out of the workspace
`unsafe_code = forbid`). `vmpx-instrument` is the engine: the nine methods, the
file/net sinks, the `CreateFileW`/`A` and `ws2_32!connect` hooks, the named-pipe
IPC responder, the mock server, the raw-RSA re-signer, the event layer, and the
iced-backed analysis/codegen — `disasm` (jcc enumeration + semantic selection),
`cfg` (the verdict-branch CFG lifter), and `asm` (the `shadow_source` assembler).
It builds both as a normal
`lib` (linked by the CLI) and as a `cdylib` — the injectable agent
(`vmpx_instrument.dll`) whose `DllMain` re-runs a config in-process. `vmpx
instrument` is the front-end command.

The engine finds the agent DLL beside the running executable (override with
`VMPX_INSTRUMENT_AGENT`); a normal `cargo build` emits it next to `vmpx.exe`.
