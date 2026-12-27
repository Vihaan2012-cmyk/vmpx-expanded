<h1 align="center">Themida Expanded</h1>

<p align="center">
  The same engine, pointed at <b>Oreans SecureEngine</b> — Themida, WinLicense,
  and Code Virtualizer. <b>Experimental lane.</b>
</p>

<p align="center">
  <a href="README.md">vmpx-expanded</a> &nbsp;·&nbsp;
  <a href="TERMS_OF_USE.md">Terms of Use</a>
</p>

---

> **Experimental.** Unlike the VMProtect lane, SecureEngine unpacking needs the
> protector's own loader to run (there is no static LZMA unpack), so this lane is
> not static-first and not at the VMProtect lane's maturity. Detection, unpack,
> clean rebuild, and VM census are solid; end-to-end devirtualization of a
> recovered Oreans VM function is the frontier.

There is **no separate command**: `vmpx auto` auto-detects SecureEngine (by its
marker sections `.winlice` / `.themida` / `.vm_sec`) and routes to the recovery
lane automatically.

```bash
# Auto-detects Themida/WinLicense/Code Virtualizer and recovers it:
vmpx auto <protected.exe> recovered.exe --dir out --no-prompt
```

The lane mirrors the VMProtect five-stage spine (discover → recover dispatch →
lift handlers → optimize → emit; see the [main README](README.md#how-it-works)),
but **unpacking requires the protector's own loader to run** and it ends in a
VM-devirtualization stage instead of a guard pass. The **static / dynamic**
distinction shows up twice: how the image is unpacked (safe sandbox vs real-CPU
native), and how the VM is recovered (symbolic vs traced).

```mermaid
flowchart TD
    A[Protected PE<br/>Themida · WinLicense · Code Virtualizer] --> B[detect SecureEngine<br/>.winlice / .themida / .vm_sec]
    B --> M{unpack to OEP<br/>the loader must run}
    M -->|sandbox emulation<br/>safe · default| C[emulated-detonate to OEP]
    M -->|--nativeexec<br/>real CPU · DANGEROUS| N[native-exec in a helper process<br/>self-unpack + ReadProcessMemory dump]
    C -.->|--save-snapshot| SNAP[(post-init snapshot)]
    SNAP -.->|--snapshot · skip re-detonation| C
    C --> V[validate byte-exact vs native dump]
    N --> V
    V --> R[rebuild clean PE + flat mapped image]
    R --> F[census .winlice VM entry stubs]
    F --> G{devirtualize the Oreans VM}
    G -->|static · symbolic<br/>--symex| H1[dispatch profile + Expr-simplify decode]
    G -->|dynamic · traced<br/>--dynamic| H2[trace handlers during a run]
    H1 --> I[classify handlers → VmHandlerSemantic]
    H2 --> I
    I --> J[recover the VM-function CFG]
    J --> K[lift CFG → native + verify]
```

- **Unpack — sandbox (static-safe, default):** emulated-detonate to OEP in-process,
  no native execution. **Dynamic (`--nativeexec`, DANGEROUS):** run the real binary
  in a separate helper process and dump it via `ReadProcessMemory` — ground truth,
  but it executes untrusted code on the real CPU.
- **Snapshot (`--save-snapshot` / `--snapshot`):** capture the post-init state once,
  then reuse it to skip the (minutes-long) detonation on later runs.
- **Devirt — static (`--symex`):** recover the VM symbolically from the mapped image
  (dispatch profile + `Expr` simplify). **Dynamic (`--dynamic`):** trace the handler
  stream during a detonation run. Both feed the same classify → CFG → lift back-end.

## Where the SecureEngine lane stands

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

SecureEngine is packed by an emulated `.boot` unpacker (no static lzma unpack), so
the lane emulated-unpacks to the OEP in the sandbox — validated byte-exact against
a native dump — then rebuilds a clean PE and censuses the `.winlice` VM entry
stubs. Runtime shims (SID/ACL/token, locale, thread, registry, device, MAC) let
init reach the OEP without fail-closing.

The Oreans VM is the same *class* as VMProtect's (handler-table dispatch with a
VIP/VSP/key/context), so it reuses the structural VM discovery, the semantic
symbolic decode (`--symex`), the `Expr` simplifier, and the SMT gate. Full
devirtualization of the recovered VM functions is the active frontier.

## Settings that silently change the result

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
