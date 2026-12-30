//! Inversion-of-control seam for the symbolic-decode fallback.
//!
//! The symbolic codec recovery lives in `vmpx-mutation`, which depends on this
//! crate — so `vmpx-vm` cannot call it directly without a dependency cycle.
//! Instead a provider closure is installed at runtime (by the top-level binary,
//! which depends on both). When bootstrap role-assignment finds no valid dispatch
//! and `VMPX_SYMBOLIC_DECODE` is set, `bootstrap.rs` consults the provider to
//! recover a candidate decode codec for the operator to read. The result is an
//! *unproven* candidate (it follows opaque-predicate arms), surfaced as a
//! diagnostic, never fed into a proof.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use iced_x86::Register;
use vmpx_pe::{PeImage, Rva};

use crate::KeyedTransformCodec;

/// Programmatic override for the symbolic-decode opt-in, set by the top-level
/// binary (e.g. the `--symex` flag) so callers need not mutate the environment.
/// OR'd with the `VMPX_SYMBOLIC_DECODE` env toggle in [`symbolic_decode_enabled`].
static SYMBOLIC_DECODE_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Enable (or clear) the symbolic-decode fallback for this run, independent of
/// the `VMPX_SYMBOLIC_DECODE` environment variable. See [`symbolic_decode_enabled`].
pub fn set_symbolic_decode(enabled: bool) {
    SYMBOLIC_DECODE_OVERRIDE.store(enabled, Ordering::Relaxed);
}

/// Programmatic override for `MULTI_STAGE_CODEC_RECOVERY` (the two-stage handler
/// codec + semantic-decode path), set by the top-level binary (`--symex`) so
/// callers need not mutate the environment. OR'd with the env toggle in
/// [`multi_stage_codec_enabled`].
static MULTI_STAGE_CODEC_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Enable (or clear) multi-stage/semantic codec recovery for this run,
/// independent of the `MULTI_STAGE_CODEC_RECOVERY` environment variable.
pub fn set_multi_stage_codec(enabled: bool) {
    MULTI_STAGE_CODEC_OVERRIDE.store(enabled, Ordering::Relaxed);
}

/// Whether multi-stage/semantic codec recovery is enabled for this run.
#[must_use]
pub fn multi_stage_codec_enabled() -> bool {
    MULTI_STAGE_CODEC_OVERRIDE.load(Ordering::Relaxed)
        || std::env::var_os("MULTI_STAGE_CODEC_RECOVERY").is_some()
}

/// Concrete native dispatch edges (dispatch-site VA -> observed target VAs) captured
/// by a `--dynamic` detonation. A VMProtect VM with a runtime/stack-relative handler
/// table defeats static dispatch resolution (the table index is clobbered before the
/// load); this oracle lets the whole-function walk follow the handler chain the real
/// run actually took. Installed by the top-level binary; read by the mutation crate's
/// whole-function devirt. None when no dynamic run fed it.
static DISPATCH_ORACLE: std::sync::RwLock<Option<std::collections::BTreeMap<u64, Vec<u64>>>> =
    std::sync::RwLock::new(None);

/// Install the concrete dispatch edges observed by a detonation.
pub fn set_dispatch_oracle(edges: std::collections::BTreeMap<u64, Vec<u64>>) {
    if let Ok(mut g) = DISPATCH_ORACLE.write() {
        *g = Some(edges);
    }
}

/// Clear the dispatch oracle (end of a run).
pub fn clear_dispatch_oracle() {
    if let Ok(mut g) = DISPATCH_ORACLE.write() {
        *g = None;
    }
}

/// Concrete target VAs observed at dispatch site `site_va`, if an oracle is installed.
#[must_use]
pub fn dispatch_targets(site_va: u64) -> Option<Vec<u64>> {
    DISPATCH_ORACLE
        .read()
        .ok()
        .and_then(|g| g.as_ref().and_then(|m| m.get(&site_va).cloned()))
}

/// Whether a dispatch oracle is installed for this run.
#[must_use]
pub fn has_dispatch_oracle() -> bool {
    DISPATCH_ORACLE.read().ok().is_some_and(|g| g.is_some())
}

/// Programmatic override for the aggressive, coverage-maximal recovery preset
/// (the `--bf` flag). When set, the completeness levers that are off by default
/// because they trade soundness or speed for coverage -- stalled-block-exit
/// assumption, retry-every-tainted-block, taint-try-resolve, and a deeper nested
/// cap -- are all turned on, pushing recovery past the normal escalation. The
/// results are UNPROVEN (follow opaque arms / assume exits); the sound default
/// path is unchanged when this is off.
static AGGRESSIVE_RECOVERY_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Enable (or clear) the aggressive coverage-maximal recovery preset for this run.
pub fn set_aggressive_recovery(enabled: bool) {
    AGGRESSIVE_RECOVERY_OVERRIDE.store(enabled, Ordering::Relaxed);
}

/// Whether the aggressive coverage-maximal recovery preset is on for this run.
#[must_use]
pub fn aggressive_recovery() -> bool {
    AGGRESSIVE_RECOVERY_OVERRIDE.load(Ordering::Relaxed)
}

/// DANGEROUS opt-in: run the target through NATIVE execution (real CPU) instead
/// of the in-process sandbox emulator, where a detonation step would otherwise
/// emulate. This EXECUTES UNTRUSTED CODE natively and removes vmpx's default
/// sandbox-only safety; it is armed only by the explicit `--nativeexec` flag.
/// Off by default. The native-detonation backend consults this seam.
static NATIVE_EXEC_OVERRIDE: AtomicBool = AtomicBool::new(false);

/// Arm (or clear) native execution of the target. See [`NATIVE_EXEC_OVERRIDE`].
pub fn set_native_exec(enabled: bool) {
    NATIVE_EXEC_OVERRIDE.store(enabled, Ordering::Relaxed);
}

/// Whether native execution of the target is armed for this run.
#[must_use]
pub fn native_exec_enabled() -> bool {
    NATIVE_EXEC_OVERRIDE.load(Ordering::Relaxed)
}

/// `(image, entry_rva, handler_register, key_candidates) -> candidate codec`.
pub type SymbolicCodecProvider = dyn for<'a, 'b> Fn(&'a PeImage<'b>, Rva, Register, &[Register]) -> Option<KeyedTransformCodec>
    + Send
    + Sync;

static PROVIDER: OnceLock<Box<SymbolicCodecProvider>> = OnceLock::new();

/// Install the symbolic-decode fallback. Idempotent — a later install is ignored,
/// so the first wins (the top-level binary installs once at startup).
pub fn set_symbolic_codec_provider(provider: Box<SymbolicCodecProvider>) {
    let _ = PROVIDER.set(provider);
}

/// Whether the opt-in symbolic-decode fallback is enabled for this run.
#[must_use]
pub fn symbolic_decode_enabled() -> bool {
    SYMBOLIC_DECODE_OVERRIDE.load(Ordering::Relaxed)
        || std::env::var_os("VMPX_SYMBOLIC_DECODE").is_some()
}

/// Consult the installed provider, if any, for a candidate decode codec.
#[must_use]
pub fn symbolic_codec(
    pe: &PeImage,
    entry: Rva,
    handler: Register,
    key_candidates: &[Register],
) -> Option<KeyedTransformCodec> {
    let provider = PROVIDER.get()?;
    provider(pe, entry, handler, key_candidates)
}

/// `(image, handler_rva, vsp_register, context_register) -> net composed effect`.
/// Symbolically lifts an UNRECOGNIZED handler's own native body to its net VM
/// stack/context writes + VSP delta, so a handler outside the hardcoded
/// `VmHandlerSemantic` catalogue can still be executed/translated as a fused
/// transform. Lives in `vmpx-mutation` (the native-lift algebra); installed here
/// to avoid the dependency cycle. UNPROVEN (the composition follows a handler's
/// conditional fallthrough and assumes stack-disjoint), so it is gated on the
/// multi-stage opt-in and labeled, never fed into a proof.
pub type ComposedTransformProvider = dyn for<'a, 'b> Fn(&'a PeImage<'b>, Rva, Register, Register) -> Option<crate::ComposedTransformMetadata>
    + Send
    + Sync;

static COMPOSED_PROVIDER: OnceLock<Box<ComposedTransformProvider>> = OnceLock::new();

/// Install the generic composed-transform lift. Idempotent (first install wins).
pub fn set_composed_transform_provider(provider: Box<ComposedTransformProvider>) {
    let _ = COMPOSED_PROVIDER.set(provider);
}

/// Consult the installed provider for an unrecognized handler's net effect. Only
/// consulted under the multi-stage opt-in, so the default (proven) path is
/// unchanged and a run without the provider behaves exactly as before.
#[must_use]
pub fn composed_transform(
    pe: &PeImage,
    handler: Rva,
    vsp: Register,
    context: Register,
) -> Option<crate::ComposedTransformMetadata> {
    if !multi_stage_codec_enabled() {
        return None;
    }
    let provider = COMPOSED_PROVIDER.get()?;
    provider(pe, handler, vsp, context)
}
