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
- **Recover strings** — the static unpack exposes a protected image's strings in the clear (no emulation); for targets that enabled VMProtect string protection, the `.svmpstr` RC4 records are reversed back to plaintext
- **Rebuild** the section layout + data directories; **strip every `.vmp*`**; **relocate** mutated natives verbatim
- **Devirtualize VM functions → C**, and **decompile native → C** (per-function, or whole-image recompilable C)
- **Two engines** (proven / experimental follower) × **four execution modes** (static / symbolic / dynamic / native)
- **Honest tiers** — every function labeled with the assumptions it rests on (N1 complete · N2 proven · N3 proven-equivalent)
- **Clean, behaviour-preserving PE out**, with a no-dangling-reference proof before writing
- **Emit DWARF** (`--emit-dwarf`) — the rebuilt PE carries real `.debug_*` sections (a named subprogram + PC range per recovered function), so the output is debuggable and symbol-matchable in gdb / IDA / Ghidra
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
   - *experimental (follower)* — **symbolically execute** the VM (a static
     interpreter, no real CPU) with `rsp` concrete and every other register
     symbolic, folding `add r11, rsp` so the stack-relative handler
     table resolves, and land on the real `jmp reg` — then hand that site back to
     the proven extraction. On a **shared-dispatcher** VM (VMProtect's own 3.12
     GUI: every handler returns to one `jmp rsi` through encrypted `push;ret`
     computed jumps the static walk can't follow), the follower threads it to the
     end and the **threaded engine** emits the per-handler program — where the
     static recovery gives a single block.
3. **Lift handlers to IR.** Each handler becomes a width-typed IR effect (operand
   decode, VSP delta, flags); the VM is run symbolically with **caller state
   symbolic** to recover the function CFG — branches decided by folding opaque
   predicates, not by guessing inputs.
4. **Optimize.** Collapse the VM soup into readable C through, in order:
   copy-propagation and dead-store elimination; **algebraic MBA folds** (the
   byte-lane recompose, `(a|b)&(~a|~b)→a^b`, two's-complement, truncate/extend
   width laws); **SSA temporaries** — a value the symbolic executor must abstract
   at the growth ceiling becomes a named temp `t{N}` with a bounded definition,
   so an accumulating program reads as straight-line SSA instead of one giant
   inlined blob; **operand naming** — a popped VM-stack cell renders as `s{j}`;
   **CSE** — a repeated sub-expression is named once (a 200 KB byte-lane blob →
   ~1.5 KB); **SMT gate-collapse** — a bitwise gate of ≤3 variables is proven
   equivalent to its minimal algebraic-normal form by **z3** before it is
   accepted (so a 4 KB per-byte NAND/NOR/XOR gate becomes `t2 ^ 0xc1e04d6a`);
   then flag/condition recovery and reducible-CFG structuring.
5. **Emit.** Readable **three-address C** (one operation per line), whole-image
   recompilable C (`--emit-direct`), or a rebuilt clean PE — each function tagged
   with the assumptions it rests on. Optionally a **gcc round-trip** (`VMPX_REOPT=
   <0-3>` + `VMPX_DIALECT`): re-compile the recovered C at `-O0…3` so gcc does the
   whole-function CSE / DCE / strength-reduction, then re-decompile its output in
   the chosen dialect — gcc cleans the ordinary redundancy, the SMT pass cracks
   the MBA, and the two compose.

Every rewrite is **gated**: a load after a possibly-aliasing store, an unresolved
branch, or an ambiguous dispatch *fails closed* rather than emitting a guess.

## Translation engine

The five stages above are **fold-first** — they recover a function as *expressions*,
and the symbolic fold is what collapses the VM. The **translation engine**
(`vmpx_vmlift::translate_vm_cfg`) is the complementary emitter: a faithful per-op
**binary translator** that lowers the VM to x86 directly, degrading toward faithful
x86 instead of dropping a function that won't fold.

- **Per-op lowering.** Each VM op becomes x86/C against a concrete VSP stack machine
  — operand decode, VSP delta and flags emitted literally, no symbolic recovery
  required. It still **fails closed**: an unsupported handler semantic or width
  combination is *refused*, never approximated.
- **Indirect on unresolved.** The CFG pass resolves the branches it can into
  **direct** edges; a dispatch target it can't concretize is emitted as a faithful
  indirect branch (`indirect_on_unresolved`) and the function is still accepted,
  rather than dropped for one unresolved edge.
- **gcc finishes it.** The translated unit rides the same **gcc round-trip** — `-O2`
  collapses the VSP push/pop stack machine into registers and DCEs the dead flags —
  then re-decompiles to clean structured C. gcc can't de-flatten a dispatch loop, so
  the direct edges resolved above are the ones it can structure.

`auto` runs translation as a fallback lane: the floating-point islands VMProtect
keeps native (it threads FP math through the VM but never virtualizes it) are lifted
to clean `f64` C when the VM-dispatch recovery captures nothing, and
`VMPX_EMIT_TRANSLATED` runs the full per-entry translator for an x86-coverage
artifact.

## String recovery

Strings come back on two levels, both without running the host:

- **From unpacking (automatic).** VMProtect packs the whole image; the static
  unpacker decompresses and decrypts the sections, so a protected binary's
  strings are plaintext in the mapped analysis image — no emulation, no keys to
  find. Unpacking `VMProtect.exe` itself (3.12, self-protected) yields **~1.1M
  printable strings**, with its own `VMProtect Ultimate` / `Demo Version` edition
  text and the full licensing/activation UI all in the clear.
- **From `.svmpstr` RC4 (for string-protected targets).** When a target enabled
  VMProtect's string protection (`VMProtectDecryptStringA/W`), those specific
  strings are stored as encrypted records and decrypted on demand by an embedded
  routine. That routine is a keyed stream cipher (RC4) with the key in the image,
  so each record is reversible — `decrypt_svmpstr` locates the decryptor and
  record and recovers the plaintext (proven on `win.xpl`: 14 strings + a 614-entry
  import table). This is the layer the whole-image unpack does **not** touch,
  because the dev opted those strings into per-string encryption.

> So "decrypt the strings" is usually already done by the unpack. The RC4
> reverser is only for targets that turned on VMProtect's own string protection —
> the protector's binaries don't string-encrypt themselves.

## Import recovery

Imports come back on two levels, both static — no emulator, no native run:

- **Rebuild the IAT (automatic).** VMProtect encrypts the import directory; the
  static unpacker reconstructs and rebinds the import table straight from the
  encrypted `.idata` (proven on `win.xpl`: a 614-entry table). The names come out
  of the image — there are no bound imports to observe at runtime.
- **Custom static thunk recovery (for protected imports).** With import protection
  on, VMProtect replaces each `call [import]` with a `call <stub>` that hides the
  target behind a *computed-`ret`* dispatch (`add [rsp], N ; ret` — a non-linear
  jump no linear disassembler follows). Our resolver follows the stub through its
  unconditional `jmp`s, resolves the `ret` target **symbolically**, and binds the
  original import name *only when it proves the stub behaves exactly as*
  `call [import]`: the `ret` target is a load of a real IAT slot, arguments and
  callee-saved registers are preserved, and the stack is left as a direct call
  would. Anything it can't prove stays `unresolved` with its reason.

> Same stance as the rest of the tool: the thunk resolver is proof-gated. A stub
> becomes a named import only when it is *provably* equivalent to one — the hard
> cases fail closed rather than mislabel.

## Example — a function from VMProtect's own GUI VM

`VMProtect.exe` (the [VMProtect demo](https://vmpsoft.com/vmprotect) itself) is
packed and virtualized with **VMProtect 3.12 (Ultimate)**, so its own engine is the
hardest real target: vmpx finds **131 VM entries** behind one bootstrap profile.
Take one, RVA `0x2476b50`. Its VM program is 147 bytes of
encrypted bytecode that `r10` (VIP) walks — opaque to any disassembler:

```
fa ce 72 af d0 72 2d cd  ae 5f cb ff a0 0e d2 72
7b e4 e6 26 96 b6 42 95  c9 b2 37 96 84 73 97 90
8f 96 20 d3 97 20 8f 58  9c f0 d3 bf 3b 7a f3 59
…  147 bytes @ VA 0x143306e59
```

The follower *symbolically* executes that VM (static — `rsp` concrete, no real CPU)
and emits the recovered function as C:

```console
$ VMPX_THREADED=1 VMPX_FOLLOWER_BOOTSTRAP=1 VMPX_EMIT_C=1 \
    vmpx decompile --translate --rva 0x2476b50 VMProtect.exe.mapped.bin
```

→ the recovered C is the complete function, *including* the full x86 EFLAGS
reconstruction VMProtect emits after every arithmetic op. Adding `VMPX_REOPT=2`
runs a `gcc -O2` round-trip that proves that flag block dead and deletes it
(~80 lines). The 147 opaque bytes are then just this (readable rendering):

```c
// vm_2476b50 — recovered from 11 virtual instructions / 8 handlers
void vm_2476b50(uint32_t r8, uint64_t r9, uint64_t r11, uint64_t rbx, uint64_t *out) {
    // transform (VMProtect's byte-lane MBA gate-trees folded back to 3 ops)
    uint32_t x = (r8 ^ 0x97869135) + 1;
    x = (x ^ 0xcd958a88) + 0x78203c24;
    uint8_t  mix = (uint8_t)(r9 ^ x);              // low byte mixed into the result

    // the 23-slot VM-stack frame this handler writes (zeroed slots omitted)
    out[0]  = 0x14234b638;  out[4] = rbx;  out[5] = 0xffff17ffffffff18;
    out[6]  = 0x14234b640;  out[9] = r11;  out[10] = out[15] = r11 - 1;
    out[11] = out[12] = mem64(0x7fff00000008);
    out[13] = mem64(0x7fff00000004);  out[14] = mem64(0x7fff00000006);
    out[16] = 0x14234b648;
    out[20] = mix;  out[21] = mix | (mix << 16);  out[22] = mem64(0x7ffefffffff0);
}
```

Full artifacts — [encrypted bytecode](examples/vmprotect-gui/vm_2476b50.bytecode.hex) ·
[recovered C](examples/vmprotect-gui/vm_2476b50.recovered.c) ·
[recovered pseudocode](examples/vmprotect-gui/vm_2476b50.pseudo.c)

The follower stops *honestly* at the one transfer that genuinely needs caller
state (an indirect branch via `rax`), never guessing a value to push through. The
whole GUI engine devirts the same way — **29 functions, 18,321 virtual instructions,
~90% of handlers recovered clean** — while a few of the largest still hit a
symbolic-expression-growth cap and fail closed (the next lever).

## Engines & execution modes

vmpx has two recovery engines, selectable per run (proven is the default):

| engine | resolves dispatch by | guarantee |
|---|---|---|
| **proven** | static backward-slice of the bootstrap trace → recovered dispatch *codec* | sound; fails closed when the trace has no register-indirect terminus |
| **experimental (follower)** | **symbolically executing** the VM (static interpreter, no real CPU) with `rsp` concrete; folds `add r11,rsp`; lands on the real `jmp reg` | strictly additive — runs only where proven fails, then re-enters the proven extraction from the relocated dispatch |

The follower only ever turns a *failure* into a success: enable it with
`--engine experimental` (menu) or `VMPX_FOLLOWER_BOOTSTRAP=1`, and the proven path
is byte-identical when it is off.

Either engine feeds the **translator** — the per-op VM→x86/C lowerer
(`decompile --translate`) that rewrites each recovered virtual instruction as
native code and emits it as C (the step that produced the example above). It is
the pure *translation* stance: a faithful per-virtual-op machine, with no guessing
at high-level intent.

Execution modes are global (accepted on any subcommand):

| mode | flag | what it means |
|---|---|---|
| **static** | *(default)* | no execution; the sound path |
| **symbolic** | `--symex` | symbolic decode when static handler recovery fails; the follower |
| **dynamic** | *(per-op detonate)* | in-process sandbox emulator — safe, Observed-tier |
| **native** | `--nativeexec` | runs the untrusted target on the real CPU (DANGEROUS; confirms first) |

## Pipeline

```mermaid
flowchart TD
  P[Protected PE] --> DET{detect protector}
  DET -->|VMProtect| VU[static LZMA unpack]
  DET -->|"Themida / Oreans<br/>(experimental)"| TU[emulated-unpack to OEP<br/>loader must run]
  VU --> M[mapped analysis image]
  TU --> M
  M --> O[recover OEP]
  O --> I[rebuild IAT<br/>from encrypted .idata]
  I --> S[strip every .vmp*<br/>relocate natives]
  S --> D[devirtualize VM]
  D --> E{engine}
  E -->|proven| K[Clean PE]
  E -->|experimental follower| K
  K --> V[prove no dangling refs]
  V --> DC[decompile → C]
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
| Recover strings — plaintext from the unpack; RC4 `.svmpstr` decryption for string-protected targets | ✅ |
| Devirtualize VM functions to C (proven engine) | ✅ |
| Collapse MBA gates to minimal form, SMT-verified (z3) | ✅ |
| gcc-optimize round-trip — re-compile the recovered C at `-O0…3`, re-decompile in any dialect | ✅ |
| Follower engine: resolve bootstrap/roles by symbolic execution where the static tracer bails | ⚗️ experimental |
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
vmpx follow <image> --roles                # VM roles (VIP/VSP/key) by symbolic execution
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
