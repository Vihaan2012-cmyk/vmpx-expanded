<h1 align="center">VMP Editor</h1>

<p align="center">
  Inspect a packed binary and edit it <b>in place</b> — recover source, attach
  changes, and write a standalone protected binary that still passes the
  protector's own self-integrity check.
</p>

<p align="center">
  <a href="README.md">vmpx-expanded</a> &nbsp;·&nbsp;
  <a href="TERMS_OF_USE.md">Terms of Use</a>
</p>

---

The VMP Editor (`vmpx-studio`) is a native desktop workbench (egui) with a
Ghidra-style layout, plus a headless MCP stdio server. Both front-ends drive one
shared engine, so a human and an agent get exactly the same operations.

> **Static except one step.** Loading, decompressing, editing, repacking,
> checkpoint detection, and the CRC forge are all static. The *only* non-static
> step is a one-time **CRC-profile capture** (a native pre-CRC snapshot), needed
> once per target to learn the loader's read order — see
> [Trace capture](#trace-capture-requires-one-native-execution). Everything after
> it is static.

<p align="center">
  <img src="docs/assets/vmp-editor.png" alt="VMP Editor: streams tree, protected disassembly, recovered C, and the graft panel on a VMProtect-packed target" width="100%">
</p>

The three panes mirror a code browser: the **program tree** (sections / streams /
VM entries) on the left, the **Listing** (real protected disassembly) and the
**Decompiler** (recovered C) in the center, and the **Grafts** dock on the right.
A staged progress bar reports each build phase, and the output name is
user-choosable — it keeps the target's own extension (`.dll` / `.xpl` / …), not
forced to `.exe`.

## Two edit paths

Both produce a **standalone** binary — no launcher, no runtime interception — that
passes the loader's self-integrity check.

- **Data / behavior edit** (`patch_image`) — change any byte of recovered code, a
  string, or a constant. The editor recompresses only the owning stream (a minimal
  file diff) and re-balances the self-integrity CRC so the file still validates.
- **Native graft** (`build`) — attach machine code at a site. The editor places a
  detour + stub in a non-integrity-checked code cave, repacks only the touched
  streams, and re-balances the CRC across **every** checkpoint.

## Usage

```bash
vmpx-studio  <target>          # the GUI workbench
vmpx-studio --mcp              # headless MCP (stdio) server exposing the same tools
```

The MCP server exposes: `load_target`, `list_sections` / `list_streams` /
`list_vm_entries`, `get_bytecode`, `get_devirt`, `attach_graft` / `remove_graft`,
`set_output_path`, `load_trace`, `capture_crc_profile`, `patch_image`, and
`build`. A minimal session:

```jsonc
// 1. load + inspect
{"method":"tools/call","params":{"name":"load_target","arguments":{"path":"target.vmp.exe"}}}
// 2. (once per target) capture the CRC profile from a native pre-CRC snapshot
{"method":"tools/call","params":{"name":"capture_crc_profile","arguments":{"snapshot":"target.nsnap"}}}
// 3a. data edit: flip a string byte, forge, write
{"method":"tools/call","params":{"name":"patch_image","arguments":{"rva":"0x505e","bytes_hex":"42"}}}
// 3b. or native graft: attach machine code, then build
{"method":"tools/call","params":{"name":"attach_graft","arguments":{"rva":"0x1760","payload_hex":"48 B8 .. C6 00 42"}}}
{"method":"tools/call","params":{"name":"build","arguments":{}}}
```

---

# Technical details

## The obstacle: a self-integrity CRC, consumed as a continuation

VMProtect's loader opens **its own file on disk**, maps it, and computes a
**reflected CRC-32** (poly `0xEDB88320`, the zlib/PNG table) over the file. This is
a VMProtect integrity-check feature — the same mechanism in demo and retail builds,
which share the protection core. It does
not compare the result to a stored constant and branch. Instead it *consumes* the
running CRC value at a handful of **checkpoints** to drive later execution —
"checksum-as-continuation". Flipping a file byte makes the virtualized loader reach
a *different* VM handler, so there is no single branch to patch and no stored
expected value to match: the checksum must be bit-exact or the VM derails.

A naïve single-value CRC "fix-up" fails here, because the value is read at several
points, each covering a contiguous slice of the read order. For the target used to
develop and validate this there are **four** consume points; the editor detects
however many a given binary has (see below).

## Forging the CRC as linear algebra over GF(2)

The reflected CRC-32 byte step is `crc = (crc >> 8) ^ T[(crc ^ byte) & 0xff]`. The
table map `x -> T[x]` is GF(2)-linear, so the whole step — and therefore the entire
running CRC — is a GF(2)-**linear** function of the input bytes (the init value is
the only affine part and cancels in a difference). Consequences the editor exploits:

- The **delta** between the edited and original running CRC is a pure linear
  function of the byte deltas, *independent of the actual byte values*. Non-file
  reads (e.g. image reads) carry zero delta and only propagate state, so their
  values are not even needed.
- Propagation through zero-delta bytes is an **invertible** map: driving the
  running delta to zero at the end of a slice forces it to zero at every later
  position in that slice, including its consume point.

To forge, the editor picks a set of program-irrelevant **donor** bytes and solves,
over GF(2), for donor values that zero the running-CRC delta at *every* checkpoint.
The solver is Gaussian elimination over a `Vec<u64>` bitset (so the donor count is
unbounded), with one invertible 32-bit correction block per constrained checkpoint.
Module: [`vmpx-unpack::crc_forge`](crates/vmpx-unpack/src/crc_forge.rs).

## Automatic checkpoint detection

The consume points are detected automatically from a **step-annotated** read-order
trace (`csum_order.bin` + `csum_steps.bin`). Because reads happen in increasing
step order and a checkpoint consumes the running CRC at a fixed step, each
checkpoint is a *step threshold* on the read sequence. So detection is one flip per
slice (≈ K runs, not K·log N):

1. Flip the first file read → the divergence step is the first checkpoint's consume.
2. The next slice begins at the first read whose step ≥ that consume.
3. Flip that read → the next checkpoint; repeat until the final read.

The result (consume read-indices) is written to `<target>.crcprofile.json` and
auto-adopted on load.

## Donors: dead-zero padding (the key to multi-slice edits)

A forge needs free bytes in **every** checkpoint slice an edit touches. The editor's
donor sources, in order of use:

- **Repack free tails** — when a recompressed stream is smaller than its original
  slot, the zeroed tail is free (the LZMA decoder stops at the decompressed size).
- **Header padding** — zero bytes between the section-header table and the first
  real raw section; covered by the CRC, never interpreted.
- **Dead-zero padding** — the abundant source. *Because the editor decompresses
  every stream*, it knows exactly which file bytes are **live** (consumed by some
  LZMA decoder) and which are **dead** (slot tails, inter-stream gaps, alignment
  padding). A dead byte that is also zero in the original is padding, safe to set to
  any value. On the validated target this is ~184 k bytes in one mid-file slice alone —
  so even a recompression that spills changes across several slices stays forgeable.

The editor buckets donor runs by the slice of their first read and takes a
consecutive ≥8-byte run per constrained checkpoint, guaranteeing an invertible block
for each. Code: `live_bitmap` + `collect_donors` in
[`engine.rs`](crates/vmpx-studio/src/engine.rs).

## Minimal-diff repack

`repack_streams(only)` recompresses only the streams a given edit touches, leaving
every other stream byte-identical — the minimal file diff, which keeps the captured
CRC trace valid and keeps the forge small. It also reports the freed slot tails as
donor space. Appending a new section is deliberately avoided: it would change the
file length and the read order, invalidating the trace.

## Native-graft placement

For a detour + stub graft the editor is deliberate about *where* the stub lives and
*how* the detour is written:

- **Intelligent, trial-and-check placement.** Candidate code caves (runs of
  `0x00`/`0xCC` in executable sections below the image-CRC range) are ranked —
  prefer the detour site's own section (one stream recompressed), then smaller
  sections, then larger caves — and each candidate is actually repacked and rejected
  if any stream overflows its slot. A big-slot section (the packed blob) is the
  always-fits fallback.
- **No-NOP-pad detour.** After a 5-byte `jmp rel32`, the trailing head bytes are
  unreachable (control goes to the stub, where the original head is relocated). The
  editor leaves the *original* bytes there instead of `0x90` padding, so `.text`
  changes by only the 5-byte jump — critical on binaries with a byte or two of
  repack-slot headroom, where NOP padding would overflow the stream.

Code: `graft_natives_auto` in
[`native_pipeline.rs`](crates/vmpx-studio/src/native_pipeline.rs).

## Trace capture requires one native execution

> The CRC-profile capture is the one **non-static** step. The read-order trace is
> produced by taking a **native pre-CRC snapshot** of the target — it runs on a real
> CPU up to the point just before the integrity check — which is then replayed in
> the emulator (past the protector's anti-emulation bail) to record the exact bytes
> the CRC reads, in order. Everything after it — editing, repacking, checkpoint
> detection, and the forge — is static. **Only run a target natively when you are
> authorized to and in a contained environment.**

Tooling: `vmpx-nativedump … snap` captures the snapshot;
[`resume_native`](crates/vmpx-emulate/examples/resume_native.rs) replays it,
records the trace, and serves as the forge's validation oracle (flip a byte →
divergence = covered; a forged file shows **no divergence** through the check).

## Scope and limits

What this **is**: a forge for VMProtect's self-integrity **file-CRC** — VMProtect's
integrity check that CRC-32s the protected file on disk. That mechanism is the
same in demo and retail builds. App sections (`.text` / `.rdata` / `.data`) live
below the image-CRC range and are file-CRC-only, so the forge fully covers behavior
edits and native grafts into them.

What this is **not**:

- **Not a general VMProtect anti-tamper defeat.** It handles *one* check — the
  file-integrity CRC. It does nothing about debugger/VM detection, timing checks,
  import protection, licensing, or any other VMProtect defense.
- **Image-CRC out of scope.** A separate CRC covers the protector's own high-RVA
  section over the *unpacked image*; editing that region (the protector's code or
  the VM bytecode itself, as opposed to the application) is not forged here, and the
  file-only resume oracle cannot even validate it (its image is the original).

Per-binary caveats:

- **Validated on one target** (a demo-protected x64 PE). The mechanism is believed
  the same across builds, but retail has not been independently validated here.
- **One per-binary input**: the checksum read-loop instruction the trace hook
  watches is currently a constant for the validated target; a different protected
  binary would need that read-point located before capture. Everything else —
  checkpoint detection, donor discovery, the forge — is already per-binary automatic.
- Binaries with no slot slack and no usable code cave cannot host a native graft in
  place; the editor reports this honestly rather than writing a broken file.

---

> The editor's CRC forging and native-graft features are for binaries you own or are
> authorized to analyze, in a contained environment. See the
> [Terms of Use](TERMS_OF_USE.md).
