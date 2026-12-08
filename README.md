<h1 align="center">vmpx-expanded</h1>

<p align="center">
  <b>Static devirtualization and unpacking for VMProtect-protected x64 Windows binaries.</b><br>
  Strip the protector, recover the entry point and imports, devirtualize the
  guards — in one command.
</p>

<p align="center">
  <code>Rust</code> · <code>static-first</code> · the sample is never executed natively
</p>

<p align="center">
  <b>vmpx-expanded</b> &nbsp;·&nbsp;
  <a href="#themida-expanded">Themida Expanded</a> &nbsp;·&nbsp;
  <a href="CONTRIBUTING.md">Contributing</a> &nbsp;·&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT license</a>
</p>

---

A fork of [vmpx](https://github.com/skyboundfs/vmpx) that carries the pipeline all
the way to a clean, behaviour-preserving PE. The original stops short of emitting a
binary; this fork adds the final stages — entry-point recovery, import
reconstruction, native relocation, guard devirtualization — behind one command.

> **Roadmap:** a sibling static deobfuscator for the [Tigress](https://tigress.wtf/)
> C obfuscator is planned — see [tigress-expanded.md](tigress-expanded.md).

## Quick start

```sh
vmpx auto protected.dll clean.exe --dir out --log
```

One command runs the whole pipeline and reports each stage:

```
[vmpx] » ▶ start   Devirtualizing protected.dll
[vmpx] » i info    27 sections, image base 0x36b9a0000, 1259 import symbol(s)
[vmpx] » i info    protection: VmprotectLikely
[vmpx] » ▶ start   Analysing the application's protector references
[vmpx] » i info    reached 21 protector target(s): 14 guard(s), 7 mutated native(s)
[vmpx] » ▶ start   Rebuilding directories and stripping the protector   prev 69 ms
[vmpx] » ▶ start   Relocating mutated native functions                  prev 424 ms
[vmpx] » ▶ start   Devirtualizing guard functions                       prev 1.4 s
[vmpx] » ▶ start   Rebuilding the application import table              prev 69.1 s
[vmpx] » ▶ start   Verifying and writing                                prev 168 ms
[vmpx] » · file    out/clean.exe                                        204376064 bytes
[vmpx] » ✓ success clean PE written, 2 residual reference(s)            in 72.4 s
```

It analyses the binary and **chooses its own settings and targets** — the guard
and mutated-native addresses are discovered, not supplied. `--log` prints the
full per-step trace; a complete transcript is always written to `out/clean.log`.
With a packed input it unpacks first; `--snapshot <VMPXSNP1>` recovers the
application's imports (otherwise it asks before writing an image that will not
run). It never executes the protected sample — a contained software emulator
supplies a separate observed-only result, and that is the only thing that runs code.

## What it does

One command runs the whole chain, from a protected PE to a clean one:

```mermaid
flowchart TD
    A[Protected PE] --> DET{SecureEngine detected?<br/>.winlice / .themida / .vm_sec}
    DET -->|yes · Themida / WinLicense / Code Virtualizer| SE1[emulated-unpack to OEP]
    SE1 --> SE2[rebuild clean PE + census VM stubs]
    SE2 --> SE3[devirtualize the Oreans VM]
    SE3 --> K[Clean PE]
    DET -->|no · VMProtect| B[unpack]
    B --> C[analyse protector references]
    C --> D[rebuild layout + directories]
    D --> E[recover OEP]
    E --> F[strip every .vmp*]
    F --> G[relocate mutated natives]
    G --> H[devirtualize guards]
    H --> I[rebind IAT]
    I --> J[verify no dangling refs]
    J --> K
    K --> DC[decompile --native]
    UNP[Unprotected / recovered PE] --> DC
    DC --> OUT{output format}
    OUT -->|--emit-direct| EC[flat recompilable C<br/>whole image]
    OUT -->|--dialect pseudo / c| SC[structured source<br/>per-function · --all · --group]
```

The SecureEngine (Themida) lane is detailed in [Themida Expanded](#themida-expanded).
The native decompile route raises a clean/unprotected PE back to source — `--emit-direct`
for faithful recompilable C over the whole image, or `--dialect pseudo`/`c` for
structured per-function output (`--all` for every function, `--group` to split by use).

## Where it stands

What the pipeline can do today, end to end:

| capability | status |
|---|---|
| Unpack a packed `.dll`/`.exe` to an analysis image | ✅ |
| Recover the original entry point (OEP) with no symbols, PDB, or DWARF | ✅ |
| Rebuild the section layout and data directories | ✅ |
| Strip every `.vmp*` section — VM, mutated stubs, packed original | ✅ |
| Relocate mutated native functions out of the protector, verbatim | ✅ |
| Recover and rebind the import table (IAT) from the encrypted `.idata` | ✅ |
| Annotate recovered code (timing, integrity, memory, import semantics) | ✅ |
| Prove no dangling reference into stripped space before writing | ✅ |
| Report each entry with the assumptions it rests on — or none (*proven*) | ✅ |
| Prove the rebuilt code equivalent to the original at the PE level | ☐ planned |

Each recovered VM entry is reported with the assumptions it rests on, never as a
single headline number — an entry counts as *proven* only when it closes with an
**empty** assumption set (nothing taken on trust).

## Soundness discipline

The parts worth knowing before trusting any output:

- **Fail closed.** Every recovery step refuses rather than guessing. A stall is
  recorded with its cause and the entry stays incomplete.
- **Labeled, not silent.** Anything unproven becomes a named assumption attached
  to that entry's result.
- **Self-checks, where they can run.** Each emitted function is put through an IR
  round-trip (the structured program against its own IR on random vectors), a
  C-text re-evaluation under real C typing and UB rules, and a linkage check
  against the independently unrolled recovered paths. The round-trip only runs
  when the function's values are evaluable: one that reads hardware state
  (`cpuid`, `gs`/TEB, `rdtsc`) has no fixed value to evaluate, so that check
  reports *not evaluable* rather than a pass — such a function is compile- and
  (partially) C-checked but **not round-trip-verified**. Each result records
  which checks actually ran; *emitted* is not *fully verified*.
- **Honest widening.** Where abstract interpretation must generalize, it widens to
  an explicit unknown rather than narrowing to a convenient value, and the
  resulting imprecision shows up as a refusal downstream instead of as output.

## Build

## Capabilities

Recovery is reported in **honest tiers**, never as a single pass/fail — every
completed function is labeled with the assumptions its recovery depended on:

- **N1 — CFG-complete:** every path through the virtualized function reaches a VM
  exit, under any labeled assumption.
- **N2 — proven:** N1 with an *empty* assumption set.
- **N3 — proven-equivalent:** bit-exact against a ground-truth build via the SMT
  equivalence gate (`diff-original`).
- **Experimental / observed tiers:** completions that depend on a single
  detonation (observed branch targets, recursion depths, globals) or on an
  unproven assumption; counted and labeled separately, never folded into N2.

What the engine recovers from a VMProtect-protected image:

- **VM handler discovery and dispatch-codec recovery** — the per-handler
  bytecode-fetch / key-schedule, recovered structurally (never guessed).
- **Symbolic VM execution** with cross-profile transitions, nested VM entries
  (`pushfq`- and `push`-led re-entry stubs), and cut-point **loop segmentation**
  for input-dependent loops.
- **VM↔native SSE/FP chains** — VMProtect runs floating-point natively around the
  integer VM; the lifter follows the VM→native→VM hand-off and models Win64 calls.
- **Anti-analysis, handled soundly (not just detected):** CPUID / RDTSC /
  timestamp and PEB/TEB/API-return environment gates are resolved by *both-target
  over-approximation* (no path dropped, no guard rewritten); the init-time
  rewrite of declared-read-only `.vmp` pages is handled by a volatility veto plus
  post-init **snapshot serving**.
- **Ground-truth differential (`diff-original`):** a function recovered from the
  protected binary is compared, path by path, against the same function lifted
  from an unprotected build, and proven bit-exact under an explicit
  calling-convention policy — a false *proven* is treated as catastrophic, so the
  gate fails closed on any doubt.

### Commands

`vmpx auto` runs the whole pipeline in one command — it detects the protector
(VMProtect **or** Oreans SecureEngine), unpacks, strips, recovers the OEP,
relocates natives, devirtualizes guards, and emits a clean PE, prompting only
when a choice matters (`--no-prompt` takes the default every time). The recovery
settings (`--serve-ro`, snapshots, the init folds) are turned on automatically —
you no longer wire them by hand:

```bash
cargo build --release

# One command: detect -> unpack -> recover -> clean PE.
vmpx auto <protected.exe> recovered.exe --dir out --no-prompt

# Tiered static report over discovered VM entries.
cargo run -p vmpx-cli -- report <image> --all --threads 4

# Ground-truth differential against an unprotected build.
cargo run -p vmpx-cli -- diff-original <protected> <original>
```

`vmpx auto` already unpacks and emits a clean PE for VMProtect and SecureEngine
targets; full devirtualization of every virtualized function (across the whole
image) is the frontier the staged roadmap is still working toward.

```bash
cargo run -p vmpx-cli -- --help
```

Useful entry points:

```bash
# tiered report over every discovered VM entry
vmpx report <image> --all --threads 16 --serve-ro

# raise recovered functions to C-like pseudocode
VMPX_DECOMPILE_SERVE_RO=1 vmpx decompile <image> --rva 0x...

# discover VM entry stubs and bootstrap profiles
vmpx vm-list <image>
```

`report` and `decompile` write nothing and execute nothing; they analyse. (The
one exception is `--nativeexec` below, which deliberately runs the target.)

### Recovery modes (global flags)

Three flags, accepted on **every** subcommand, change how recovery runs:

```bash
# Symbolic-execution decode: when static handler/role recovery fails, recover the
# decode codec symbolically (lift_native_block + Expr::simplify) -- VMProtect's
# reversible key/VIP data-mutation cancels under simplification. Also enables the
# multi-stage/semantic codec. (sets VMPX_SYMBOLIC_DECODE + MULTI_STAGE_CODEC_RECOVERY)
vmpx auto <image> <out> --symex
vmpx decompile <image> --rva 0x... --symex

# Best-effort / brute force: push PAST the default escalation to the most
# aggressive, coverage-maximal config. Implies --symex and turns on the
# completeness levers that are off by default because they trade soundness/speed
# for coverage (stalled-block-exit assumption, retry-every-tainted-block,
# taint-try-resolve, deeper nested cap). The extra coverage is UNPROVEN.
vmpx auto <image> <out> --bf

# Native execution (DANGEROUS, explicit opt-in): obtain the mapped analysis image
# by running the target NATIVELY -- its own loader self-unpacks/decrypts -- and
# dumping it, instead of the sandbox emulator. This EXECUTES UNTRUSTED CODE on the
# real CPU, in a SEPARATE helper process (never inside vmpx); a warning is printed.
# DLLs use in-process LoadLibrary; EXEs use CreateProcess + ReadProcessMemory.
# auto/decompile consume the native dump; native-dump is the standalone form.
vmpx auto <image> <out> --nativeexec
vmpx decompile <image> --rva 0x... --nativeexec
vmpx native-dump <target> <dump.bin> --nativeexec   # [wait_ms] 3rd arg for EXEs
```

There is also a desktop front end, `vmpx-ui`, which drives the CLI and renders
its JSON reports — pick a binary, tick the flags, set the environment, run:

```bash
cargo run --release -p vmpx-ui
```

## Themida Expanded

The same engine handles **Oreans SecureEngine** — Themida, WinLicense, and Code
Virtualizer — not just VMProtect. There is **no separate command**: `vmpx auto`
auto-detects SecureEngine (by its marker sections `.winlice` / `.themida` /
`.vm_sec`) and routes to the recovery lane automatically.

```bash
# Auto-detects Themida/WinLicense/Code Virtualizer and recovers it:
vmpx auto <protected.exe> recovered.exe --dir out --no-prompt
```

The SecureEngine lane mirrors the VMProtect chain, but unpacks by emulation and
ends in a VM-devirtualization stage instead of a guard pass:

```mermaid
flowchart TD
    A[Protected PE<br/>Themida · WinLicense · Code Virtualizer] --> B[detect SecureEngine<br/>.winlice / .themida / .vm_sec]
    B --> C[emulated-unpack to OEP<br/>in-sandbox, no native run]
    C --> D[validate byte-exact<br/>vs native dump]
    D --> E[rebuild clean PE + flat mapped image]
    E --> F[census .winlice VM entry stubs]
    F --> G{devirtualize the Oreans VM}
    G --> H[extract dispatch profile<br/>VIP · VSP · key · context]
    H --> I[trace + classify handlers<br/>→ VmHandlerSemantic]
    I --> J[recover the VM-function CFG]
    J --> K[lift CFG → native + verify]
```

### Where the SecureEngine lane stands

| capability | status |
|---|---|
| Detect SecureEngine (Themida / WinLicense / Code Virtualizer) and route automatically | ✅ |
| Emulated-unpack to the OEP in the sandbox — no native execution | ✅ |
| Validate the unpacked image **byte-exact** against a native dump | ✅ |
| Rebuild a clean PE + flat mapped image | ✅ |
| Census the `.winlice` VM entry stubs (the devirtualization targets) | ✅ |
| Extract each function's VM dispatch profile (VIP / VSP / key / context) | ✅ |
| Trace VM handlers and classify them into structured semantics | ✅ |
| Recover each VM function's CFG from its handler trace | ✅ |
| Lift a recovered VM CFG to native code and verify | ✅ back-end |
| End-to-end devirtualization of a recovered VM function | ☐ frontier |

SecureEngine is packed by an emulated `.boot` unpacker (which decrypts the real
sections and fills a RWX `.winlice` region at run time), so the static VMProtect
unpacker does not apply. Instead the lane **emulated-unpacks to the OEP inside the
sandbox** — no native execution — then rebuilds a clean PE and censuses the
`.winlice` VM entry stubs (the devirtualization targets). The emulated unpack is
**validated byte-exact against a native dump** of the same binary.

What the recovery lane does today:

- **Detect** SecureEngine and pick the emulated-unpack method automatically.
- **Unpack to OEP** faithfully (the in-memory image matches a native run), with a
  library of SecureEngine runtime shims (SID/ACL/token/elevation, locale, thread,
  registry, device, MAC) so init reaches the OEP without fail-closing.
- **Rebuild** a clean PE + flat mapped image, and **census** the VM entry stubs.

The Oreans VM is the same *class* as VMProtect's (handler-table dispatch with a
VIP/VSP/key/context), so it reuses the structural VM discovery, the semantic
symbolic decode (`--symex`), the `Expr` simplifier, and the SMT gate — the
reversible key/VIP mutations cancel under simplification exactly as VMProtect's
do. Full devirtualization of the recovered VM functions is the active frontier.

### Settings that silently change the result

Some knobs widen what completes rather than erroring when left out — omit one and
the number just gets worse, never an error:

| for | pass | otherwise |
|---|---|---|
| `report` | `--serve-ro` | read-only image bytes go unresolved, so fewer than half the entries reach a complete control-flow graph |
| `decompile` | `VMPX_DECOMPILE_SERVE_RO=1` (no `--serve-ro` flag here) | CFG reads incomplete; one line instead of code |
| `--dynamic` | `--volatility-snapshot <snap>` | silent zero — bare detonation never finishes init |
| building that snapshot | the init-snapshot example + `VMPX_SNAPSHOT_OUT`, and raise `VMPX_STACK_KB` | 8 MiB default overflows the guest stack → truncated snapshot |
| the init folds | leave `VMPX_NOACCEL` / `VMPX_NOLZMA` **unset** | the LZMA init never finishes |
| `VMPX_INSTRUCTION_LIMIT` | a multiplier, not an absolute | base is 512 on `report`, 100000 on `decompile` |

## Crates

`vmpx-pe`, `vmpx-disasm`, `vmpx-detect`, `vmpx-unpack` cover the file and
instruction layers. `vmpx-vm` holds the VM model, handler/codec recovery,
symbolic execution and CFG recovery; `vmpx-vmlift` lifts a recovered CFG to IR;
`vmpx-decompile` raises IR to C; `vmpx-verify` and `vmpx-solvers` provide the
equivalence machinery; `vmpx-mutation`, `vmpx-demutate` and `vmpx-tournament`
address native mutation; `vmpx-rebuild`, `vmpx-recompile` and `vmpx-emulate`
cover image emission and contained emulation. `vmpx-cli` is the front end.

## Design documents

Stage designs live in [`docs/superpowers/specs/`](docs/superpowers/specs/) —
native reintegration, generalized OEP recovery, the mutation engine, and the
dynamic engine.

## Legal and ethical use

This software is intended exclusively for:

- Defensive malware analysis in isolated laboratory VMs
- Academic and classroom instruction in reverse engineering
- Incident-response work where the analyst has lawful possession of the sample
- Security research published openly

You must not use this tool:

- Against software you do not own or do not have written permission to analyse
- To defeat licensing or DRM on commercial software
- To distribute unpacked malware binaries to parties who would not otherwise
  have lawful access

Nothing here is a grant of permission to analyse a particular binary. Lawful
possession and, where it applies, written authorisation are the user's
responsibility.

MIT licensed, as the upstream project.
