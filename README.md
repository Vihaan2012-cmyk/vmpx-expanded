<h1 align="center">vmpx-expanded</h1>

<p align="center">
  Static devirtualization, unpacking, and clean-PE recovery for VMProtect-protected
  x64 Windows binaries — with an experimental Themida/Oreans lane.
</p>

<p align="center">
  <code>Rust</code> · <code>static-first</code> · the sample is never executed natively
</p>

<p align="center">
  <b>vmpx-expanded</b> &nbsp;·&nbsp;
  <a href="themida-expanded.md">Themida Expanded</a> &nbsp;·&nbsp;
  <a href="instrument-expanded.md">vmprotect-instrumented</a> &nbsp;·&nbsp;
  <a href="vmp-editor.md">VMP Editor</a> &nbsp;·&nbsp;
  <a href="CONTRIBUTING.md">Contributing</a> &nbsp;·&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT license</a>
</p>

<p align="center">
  <b>⚖️ <a href="TERMS_OF_USE.md">Terms of Use</a> — read before use.</b>
  Authorized security research, interoperability, and analysis of software you own
  or are permitted to analyze only.
</p>

---

Carries a VMProtect-protected PE to a clean, behaviour-preserving one — unpack,
entry-point recovery, import reconstruction, native relocation, and VM
devirtualization — in one command, and raises the result back to C. Unpacking,
OEP, and import recovery are **fully static** (no emulator, no native run); the
protected sample is never executed.

## Quick start

No subcommand needed — point `vmpx` at a file and it walks you through recovery:

```sh
vmpx VMProtect.exe recovered.exe
```

```
  ┌──────────────────────────────────────────────────────────┐
  │ vmpx  guided recovery                                     │
  └──────────────────────────────────────────────────────────┘
   target  VMProtect.exe
   format  PE32+ x64 · 47.2 MB · 6 sections · packed

   1 · operation      (★ = recommended for this target)
     ★ 1  Unpack          static-unpack packed sections to a mapped image
     ★ 2  Devirtualise    recover VM-protected functions to C
     ★ 4  Recover imports inventory + rebuild the import table
       14  Follow          symbolic follower: dispatch/roles/imports by execution
       … 21 subcommands, grouped …
   2 · engine     ★ experimental (follower)   ·   proven
   3 · execution  ★ symbolic   ·   static   ·   dynamic   ·   native (confirms)
```

Or one line — every subcommand is still directly available:

```sh
vmpx auto protected.dll clean.exe --dir out --log   # detect → unpack → recover → clean PE
```

`--log` prints the per-step trace (also written to `out/clean.log`).

## What it does

- **Unpack** a packed `.exe`/`.dll` to a mapped analysis image — *static* LZMA, no emulator
- **Recover the OEP** with no symbols/PDB/DWARF — *static* evidence ranking
- **Rebuild the import table (IAT)** from the encrypted `.idata` — *static*
- **Rebuild** the section layout + data directories; **strip every `.vmp*`**; **relocate** mutated natives verbatim
- **Devirtualize VM functions → C**, and **decompile native → C** (per-function, or whole-image recompilable C)
- **Two engines** (proven / experimental follower) × **four execution modes** (static / symbolic / dynamic / native)
- **Honest tiers** — every function labeled with the assumptions it rests on (N1 complete · N2 proven · N3 proven-equivalent)
- **Clean, behaviour-preserving PE out**, with a no-dangling-reference proof before writing
- **Edit a protected binary in place** → [VMP Editor](vmp-editor.md); **experimental Themida/Oreans** → [Themida Expanded](themida-expanded.md)

> The three heavy lifts of unpacking — depack, OEP, imports — are all static for
> VMProtect. The dynamic lane (a contained emulator, or `--nativeexec`) is an
> *alternative observed tier* for emulated-depack packers and import-protection
> stubs — never required for a VMProtect target.

## How it works

vmpx recovers a virtualized function in five stages — the same spine whether the
output is one function or a whole clean PE:

1. **Discover VM entries.** Scan for the `push imm ; call <stub>` entry shape and
   group entries by bootstrap profile (the VMProtect 3.12 GUI has 131 entries
   behind a single profile).
2. **Recover the dispatch.** Two engines:
   - *proven* — backward-slice the bootstrap trace to the register-indirect
     dispatch and recover the **decode codec** (keyed transform + rolling key)
     statically;
   - *experimental (follower)* — **execute** the VM with `rsp` concrete and every
     other register symbolic, folding `add r11, rsp` so the stack-relative handler
     table resolves, and land on the real `jmp reg` — then hand that site back to
     the proven extraction.
3. **Lift handlers to IR.** Each handler becomes a width-typed IR effect (operand
   decode, VSP delta, flags); the VM is run symbolically with **caller state
   symbolic** to recover the function CFG — branches decided by folding opaque
   predicates, not by guessing inputs.
4. **Optimize.** Copy-propagation, dead-store elimination, MBA simplification,
   flag/condition recovery, and reducible-CFG structuring collapse the VM soup
   into readable C.
5. **Emit.** Per-function C, whole-image recompilable C (`--emit-direct`), or a
   rebuilt clean PE — each function tagged with the assumptions it rests on.

Every rewrite is **gated**: a load after a possibly-aliasing store, an unresolved
branch, or an ambiguous dispatch *fails closed* rather than emitting a guess.

## Example — VMProtect 3.12 GUI

`VMProtect.exe` is itself virtualized with VMProtect 3.12, so its own protection
engine is the hardest real target. vmpx discovers **131 VM entries** behind one
bootstrap profile:

```console
$ vmpx vm-list VMProtect.exe.mapped.bin
[vm] 131 entries grouped into 1 bootstrap profiles (3020 stub candidates checked)
[vm] instance 0 bootstrap=0x9328DC entries=1 seeds=1
  entry=0x28E687F  seed=0x6B344415  call=0x2DB357B  bootstrap=0x9328DC  confidence=85
  entry=0x21E2C04  seed=0x492FD2BA  call=0x2DF207F                       confidence=75
  … 129 more …
```

A VM entry is a `push imm ; call <mutated stub>` whose call target decodes into
the `.#d;` VM-data section — a dead end for linear disassembly:

```asm
0x28E687F:  push 6B344415h          ; encrypted VM seed
            call 02DB357Bh          ; → mutated bootstrap stub (non-linear decode)
```

The experimental *follower* engine executes the VM with `rsp` concrete — so the
stack-relative handler table folds and the dispatch loop appears, roles and all,
with no host and no native run (real output):

```console
$ vmpx follow VMProtect.exe.mapped.bin --rva 0x2476B50 --roles   # experimental engine
[follow] from 0x2476b50: 229 transfer(s), 3146 step(s), 85 image read(s)
  VM: 1 dispatch site, 11 virtual instrs, 8 handlers, lead 0x22202f2 (jmp rsi)
      VIP = r10   (0x143306e59 → 0x143306eec)
      VSP = rbp   (0x7ffefffffff8 → 0x7ffefffffff0)
      key = r11   (rolling)
  stop: CONTEXT-DEPENDENT — indirect branch via rax needs [0x7ffefffffd28]+0x3a
                            (a caller-supplied value)
```

The follower recovered the VM's roles **by executing it**, and stopped *honestly*
at the one transfer that genuinely depends on caller state — it never guesses a
value to push through. The proven engine, by contrast, whole-function-devirts the
tractable entries to C directly.

The 3.12 GUI engine is the **active frontier**: most entries follow like the one
above; a few of the largest still hit a symbolic-expression-growth cap and fail
closed (the next lever). The honest current state is the status table below.

## Engines & execution modes

vmpx has two recovery engines, selectable per run (proven is the default):

| engine | resolves dispatch by | guarantee |
|---|---|---|
| **proven** | static backward-slice of the bootstrap trace → recovered dispatch *codec* | sound; fails closed when the trace has no register-indirect terminus |
| **experimental (follower)** | **executing** the VM with `rsp` concrete; folds `add r11,rsp`; lands on the real `jmp reg` | strictly additive — runs only where proven fails, then re-enters the proven extraction from the relocated dispatch |

The follower only ever turns a *failure* into a success: enable it with
`--engine experimental` (menu) or `VMPX_FOLLOWER_BOOTSTRAP=1`, and the proven path
is byte-identical when it is off.

Execution modes are global (accepted on any subcommand):

| mode | flag | what it means |
|---|---|---|
| **static** | *(default)* | no execution; the sound path |
| **symbolic** | `--symex` | symbolic decode when static handler recovery fails; the follower |
| **dynamic** | *(per-op detonate)* | in-process sandbox emulator — safe, Observed-tier |
| **native** | `--nativeexec` | runs the untrusted target on the real CPU (DANGEROUS; confirms first) |

## Pipeline

```mermaid
flowchart LR
  P[Protected PE] --> U[unpack → mapped image<br/>static LZMA]
  U --> O[recover OEP] --> I[rebuild IAT<br/>from encrypted .idata] --> S[strip every .vmp*]
  S --> G[relocate natives + devirtualize VM]
  G --> E{engine}
  E -->|proven| K[Clean PE]
  E -->|experimental<br/>follower| K
  K --> V[prove no dangling refs] --> DC[decompile → C]
  DC --> OUT{format}
  OUT -->|--emit-direct| EC[flat recompilable C]
  OUT -->|--dialect c / pseudo| SC[structured per-function]
```

## Status

| capability | status |
|---|---|
| Unpack a packed `.dll`/`.exe` to an analysis image (static LZMA) | ✅ |
| Recover the original entry point (OEP) with no symbols, PDB, or DWARF | ✅ |
| Rebuild the section layout and data directories | ✅ |
| Strip every `.vmp*` section — VM, mutated stubs, packed original | ✅ |
| Relocate mutated native functions out of the protector, verbatim | ✅ |
| Recover and rebind the import table (IAT) from the encrypted `.idata` | ✅ |
| Devirtualize VM functions to C (proven engine) | ✅ |
| Follower engine: resolve bootstrap/roles by execution where the static tracer bails | ⚗️ experimental |
| Prove no dangling reference into stripped space before writing | ✅ |
| Prove the rebuilt code equivalent to the original at the PE level | ☐ planned |

## Soundness

- **Fail closed** — every step refuses rather than guesses; a stall is recorded
  with its cause.
- **Labeled, not silent** — anything unproven becomes a named assumption on that
  entry.
- **Self-checks where they run** — IR round-trip, C re-evaluation, linkage check;
  each result records which ran. A function that reads hardware state has no fixed
  value to evaluate and reports *not evaluable*, not a pass. *Emitted* is not
  *fully verified*.
- **Honest tiers** — **N1** CFG-complete (every path reaches a VM exit under any
  labeled assumption) · **N2** proven (N1 with an *empty* assumption set) · **N3**
  proven-equivalent (bit-exact vs a ground-truth build via the `diff-original` SMT
  gate). Observed/experimental completions are counted separately, never folded
  into N2.

## Commands

```bash
cargo build --release

# guided (no subcommand)
vmpx <image> [out]                         # the interactive recovery menu

# recover
vmpx auto <protected> <clean> --dir out    # detect → unpack → recover → clean PE
vmpx unpack <packed> <mapped.bin>          # static-unpack to an analysis image
vmpx decompile <image> --wf --rva 0x…      # devirtualize a VM function to C
vmpx imports <image>                       # recover + rebuild the import table
vmpx oep / strip / clean / generic-unpack  # entry point · strip · proof-gated clean

# inspect
vmpx report <image> --all --threads 16     # tiered static-analysis report
vmpx vm-list <image>                       # discover VM entry stubs
vmpx info / detect

# experimental engine (follower)
vmpx follow <image> --roles                # VM roles (VIP/VSP/key) by execution
vmpx follow <image> --stubs                # import-stub resolution
vmpx follow <image> --rva 0x… --enumerate  # fork undecidable branches, all termini

# verify
vmpx verify-equiv <image> / diff-original <protected> <original> / verify

# modes (global; native confirms):  --symex  --nativeexec  --bf
```

`report`, `decompile`, `follow`, and `vm-list` analyse only — they write and run
nothing (except under `--nativeexec`). Desktop front end:
`cargo run --release -p vmpx-ui`.

## Edit a protected binary in place — VMP Editor

A native desktop workbench (egui) + a headless MCP server over the same engine,
for inspecting a packed binary and editing it **in place**: recover source, attach
a data edit or a native graft, and write a **standalone** protected binary that
still passes the protector's own self-integrity check (no launcher). It forges the
loader's reflected CRC-32 as a GF(2) linear solve over the captured read order,
using dead padding bytes as donors.

```bash
vmpx-studio <target>          # the GUI workbench
vmpx-studio --mcp             # headless MCP (stdio) server exposing the same tools
```

**→ [VMP Editor](vmp-editor.md)** — the two edit paths, CRC forging over GF(2),
automatic checkpoint detection, dead-zero donors, and native-graft placement.

## Experimental: Themida / Oreans

The same engine handles **Oreans SecureEngine** (Themida / WinLicense / Code
Virtualizer), auto-detected by its marker sections — **no separate command**,
`vmpx auto` routes to it. Unpacking there needs the protector's own loader to run
(emulated in the sandbox, or `--nativeexec`), so the lane is **experimental**.

**→ [Themida Expanded](themida-expanded.md)** — the SecureEngine lane, its
unpack/snapshot/devirt stages, and where it stands.

## Crates

`vmpx-pe`/`-disasm`/`-detect`/`-unpack` (file + instruction layers, static unpack,
the symbolic follower); `vmpx-vm` (VM model, codec recovery, symbolic execution,
CFG, the follower bootstrap fallback); `vmpx-vmlift` (CFG→IR); `vmpx-decompile`
(IR→C); `vmpx-verify`/`-solvers` (equivalence); `vmpx-mutation`/`-demutate`/
`-tournament` (native mutation); `vmpx-rebuild`/`-recompile`/`-emulate` (emission +
emulation); `vmpx-instrument-config`/`-rt`/`-instrument` (runtime-instrumentation
lane); `vmpx-studio` (the VMP Editor GUI + MCP server, with the CRC-forge engine);
`vmpx-cli` (front end).

## Related work

VMProtect devirtualization has strong prior art; vmpx's niche is **static-first
recovery with fail-closed soundness tiers and an end-to-end clean-PE rebuild**.

| project | approach | relation |
|---|---|---|
| [NoVmp](https://github.com/can1357/NoVmp) · VTIL | static x64 VMP 3.x → VTIL → optimized | closest prior art; best-effort (no soundness labels), needs pre-unpacked input. vmpx adds fail-closed tiers, unpack, and a clean rebuild. |
| [Mergen](https://github.com/NaC-L/Mergen) · LLVM | asm → LLVM IR, optimize-while-lifting | strongest simplification engine; lift-focused, concrete-driven. vmpx shares the "refuse ambiguous targets" stance; differs by emitting honest tiers + a PE. |
| [Salwan VMProtect-devirt](https://github.com/JonathanSalwan/VMProtect-devirtualization) · Triton | dynamic: trace → symbolic expr → LLVM-IR | defeats SMC/key/operand encryption by *running* the code; recovers pure functions, doesn't scale to CFG under unknown inputs. vmpx uses execution (the follower) only as an additive oracle. |

## Legal and ethical use

For defensive malware analysis in isolated VMs, instruction, lawful
incident-response work, and openly published research. Do not use it against
software you do not own or have written permission to analyse, to defeat licensing
or DRM, or to distribute unpacked malware. Lawful possession and, where it applies,
written authorisation are the user's responsibility. MIT licensed.

See the full **[Terms of Use](TERMS_OF_USE.md)** for the binding conditions of use,
authorization and ownership requirements, prohibited uses, and the dual-use,
no-warranty, and liability terms that apply to the whole project.
