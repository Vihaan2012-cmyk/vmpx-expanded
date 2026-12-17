<h1 align="center">vmpx-expanded</h1>

<p align="center">
  Static devirtualization and unpacking for VMProtect-protected x64 Windows binaries.
</p>

<p align="center">
  <code>Rust</code> · <code>static-first</code> · the sample is never executed natively
</p>

<p align="center">
  <b>vmpx-expanded</b> &nbsp;·&nbsp;
  <a href="themida-expanded.md">Themida Expanded</a> &nbsp;·&nbsp;
  <a href="instrument-expanded.md">vmprotect-instrumented</a> &nbsp;·&nbsp;
  <a href="#vmp-editor">VMP Editor</a> &nbsp;·&nbsp;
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

Carries VMProtect recovery to a clean, behaviour-preserving PE — entry-point
recovery, import reconstruction, native relocation, and guard devirtualization —
in one command.

## Quick start

```sh
vmpx auto protected.dll clean.exe --dir out --log
```

Detects the protector, unpacks, strips every `.vmp*`, recovers the OEP and IAT,
devirtualizes guards, and writes a clean PE — discovering its own targets and
settings. `--log` prints the per-step trace (also written to `out/clean.log`).
The protected sample is never run; a contained emulator supplies a separate
observed-only result.

## Pipeline

```mermaid
flowchart TD
    A[Protected PE] --> DET{SecureEngine detected?<br/>.winlice / .themida / .vm_sec}
    DET -->|yes · Themida / WinLicense / Code Virtualizer| SU{unpack to OEP}
    SU -->|sandbox emulation · default<br/>STATIC-safe, no native run| SE1[emulated-detonate to OEP]
    SU -->|--nativeexec · DANGEROUS<br/>DYNAMIC, real CPU| SN[native-exec dump]
    SE1 -.->|--save-snapshot / --snapshot| SNAP[(post-init snapshot)]
    SE1 --> SE2[rebuild clean PE + census VM stubs]
    SN --> SE2
    SE2 --> SE3[devirtualize the Oreans VM<br/>--symex static · --dynamic traced]
    SE3 --> K[Clean PE]
    DET -->|no · VMProtect| VU{unpack}
    VU -->|static lzma / sandbox<br/>STATIC-safe, no native run| B[unpack to analysis image]
    VU -->|--nativeexec · DANGEROUS<br/>DYNAMIC, real CPU| VN[native-exec dump]
    B --> C[analyse protector references]
    VN --> C
    C --> D[rebuild layout + directories]
    D --> E[recover OEP]
    E --> F[strip every .vmp*]
    F --> G[relocate mutated natives]
    G --> H[devirtualize guards]
    H --> I[rebind IAT<br/>detonate for imports · --save-snapshot/--snapshot]
    I --> J[verify no dangling refs]
    J --> K
    K --> DC[decompile --native]
    UNP[Unprotected / recovered PE] --> DC
    DC --> OUT{output format}
    OUT -->|--emit-direct| EC[flat recompilable C<br/>whole image]
    OUT -->|--dialect pseudo / c| SC[structured source<br/>per-function · --all · --group]
```

The native decompile route raises a clean PE back to source: `--emit-direct` for
recompilable C over the whole image, `--dialect pseudo`/`c` for structured
per-function output.

## Status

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

## Soundness

- **Fail closed** — every step refuses rather than guesses; a stall is recorded
  with its cause.
- **Labeled, not silent** — anything unproven becomes a named assumption on that
  entry.
- **Self-checks where they run** — IR round-trip, C re-evaluation, linkage check;
  each result records which ran. A function that reads hardware state has no fixed
  value to evaluate and reports *not evaluable*, not a pass. *Emitted* is not
  *fully verified*.
- **Honest widening** — generalization widens to an explicit unknown, surfacing as
  a downstream refusal instead of a convenient value.

## Capabilities

Recovery is reported in **honest tiers**, never a single pass/fail — every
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
  over-approximation* (no path dropped, no guard rewritten); the init-time rewrite
  of declared-read-only `.vmp` pages is handled by a volatility veto plus post-init
  **snapshot serving**.
- **Ground-truth differential (`diff-original`):** a function recovered from the
  protected binary is compared, path by path, against the same function lifted from
  an unprotected build, and proven bit-exact under an explicit calling-convention
  policy — a false *proven* is treated as catastrophic, so the gate fails closed on
  any doubt.

## Commands

```bash
cargo build --release

vmpx auto <protected.exe> recovered.exe --dir out --no-prompt   # detect → unpack → recover → clean PE
vmpx report <image> --all --threads 16 --serve-ro               # tiered report over VM entries
vmpx decompile <image> --rva 0x...                              # raise to C-like pseudocode
vmpx diff-original <protected> <original>                       # ground-truth differential
vmpx vm-list <image>                                            # discover VM entry stubs
```

`report` and `decompile` analyse only — they write and run nothing (except
`--nativeexec`). Desktop front end: `cargo run --release -p vmpx-ui`.

### Recovery modes (global flags, accepted on every subcommand)

```bash
vmpx auto <image> <out> --symex        # symbolic decode when static handler recovery fails
vmpx auto <image> <out> --bf           # best-effort, maximal coverage (UNPROVEN); implies --symex
vmpx auto <image> <out> --nativeexec   # DANGEROUS: run the target natively to self-unpack, then dump
```

`--nativeexec` executes untrusted code on the real CPU in a separate helper
process (never inside vmpx), and prints a warning.

## Lanes

- **[Themida Expanded](themida-expanded.md)** — Oreans SecureEngine (Themida /
  WinLicense / Code Virtualizer). Auto-detected by its marker sections; routes to
  emulated-unpack to OEP, clean PE, and Oreans-VM devirtualization.
- **[vmprotect-instrumented](instrument-expanded.md)** — the dynamic lane. A
  declarative `.vmpx` config of nine composable methods, applied via a transient
  PAGE_GUARD + VEH mechanism that never modifies code bytes (so CRC checks pass).
  Plan-only by default; `--apply` is the explicit, warned opt-in.

```bash
vmpx instrument config.vmpx          # plan only — attaches to nothing, runs nothing
vmpx instrument config.vmpx --apply  # attach + apply (Windows; DANGEROUS)
```

## VMP Editor

A native desktop workbench (egui) for inspecting a packed binary and editing it
**in place** — recovering source, attaching changes, and writing a standalone
protected binary that still passes the protector's own self-integrity check.

<p align="center">
  <img src="docs/assets/vmp-editor.png" alt="VMP Editor: streams tree, protected disassembly, recovered C, and the graft panel on a VMProtect-packed target" width="100%">
</p>

The three panes mirror a code browser: the **program tree** (sections / streams /
VM entries) on the left, the **Listing** (real protected disassembly) and the
**Decompiler** (recovered C) in the center, and the **Grafts** dock on the right.
A staged progress bar reports each build phase, and the output name is
user-choosable (it keeps the target's own extension — `.dll`/`.xpl`/…, not forced
to `.exe`).

**Two edit paths, both producing a standalone binary that passes the loader's
self-check:**

- **Data / behavior edit** — change any byte of recovered code, a string, or a
  constant; the editor recompresses only the owning stream (minimal diff) and
  re-balances the protector's self-integrity CRC so the file still validates.
- **Native graft** — attach machine code at a site; the editor places a detour +
  stub in a non-integrity-checked code cave, repacks only the touched streams, and
  re-balances the CRC across **every** checkpoint.

**How the CRC is defeated without a launcher.** The demo protector computes a
reflected CRC-32 over its own file on disk and *consumes* the running value at a
handful of checkpoints to drive later execution (checksum-as-continuation), so
there is no single branch to flip. Because CRC-32 is linear over GF(2), the editor
forges it: it captures the loader's read order once (via a native pre-CRC snapshot
replayed in the emulator), auto-detects the checkpoints, and solves — over GF(2) —
for a set of **donor** bytes that zero the running-CRC delta at each checkpoint.

> **Note — the CRC-profile capture requires one native execution of the target.**
> The read-order trace is produced by taking a native pre-CRC snapshot of the
> target (it runs on a real CPU up to the point just before the integrity check),
> which is then replayed in the emulator. This one capture step per target is *not*
> static; everything after it — editing, repacking, checkpoint detection, and the
> forge — is static. Only run a target natively when you are authorized to and in a
> contained environment.
The donors are *dead* file bytes: because every packed stream is decompressed, the
editor knows exactly which bytes the decoder consumes versus which are padding /
slot-tails, and the padding bytes are safe to set to any value. The result is a
genuinely standalone file — no runtime interception, no patched check.

Both front-ends drive the same engine:

```bash
vmpx-studio  <target>          # the GUI workbench
vmpx-studio --mcp              # headless MCP (stdio) server exposing the same tools
```

The MCP server exposes `load_target`, `list_sections` / `list_streams` /
`list_vm_entries`, `get_bytecode`, `get_devirt`, `attach_graft` / `remove_graft`,
`set_output_path`, `capture_crc_profile`, `patch_image`, and `build` — so an agent
can inspect and edit a target programmatically.

> The editor's CRC forging and native-graft features target binaries you own or
> are authorized to analyze. See the [Terms of Use](TERMS_OF_USE.md).

## Crates

`vmpx-pe`/`-disasm`/`-detect`/`-unpack` (file + instruction layers); `vmpx-vm`
(VM model, codec recovery, symbolic execution, CFG); `vmpx-vmlift` (CFG→IR);
`vmpx-decompile` (IR→C); `vmpx-verify`/`-solvers` (equivalence);
`vmpx-mutation`/`-demutate`/`-tournament` (native mutation);
`vmpx-rebuild`/`-recompile`/`-emulate` (emission + emulation);
`vmpx-instrument-config`/`-rt`/`-instrument` (runtime-instrumentation lane);
`vmpx-studio` (the VMP Editor GUI + MCP server, with the CRC-forge engine);
`vmpx-cli` (front end).

## Legal and ethical use

For defensive malware analysis in isolated VMs, instruction, lawful
incident-response work, and openly published research. Do not use it against
software you do not own or have written permission to analyse, to defeat
licensing or DRM, or to distribute unpacked malware. Lawful possession and, where
it applies, written authorisation are the user's responsibility. MIT licensed.

See the full **[Terms of Use](TERMS_OF_USE.md)** for the binding conditions of use,
authorization and ownership requirements, prohibited uses, and the dual-use,
no-warranty, and liability terms that apply to the whole project.
