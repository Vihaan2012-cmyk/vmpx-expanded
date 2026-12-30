use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};

use iced_x86::{InstructionInfoFactory, Register};
use serde::Serialize;
use vmpx_disasm::{
    CfgLimits, DirectJumpTraceLimits, DirectJumpTraceStop, DirectJumpTraceStopKind, DisasmError,
    RegisterDispatchProofLimits, trace_direct_jump_fragments,
};
use vmpx_pe::{PeImage, Rva, Va};

use crate::dispatch_extract::writes_register;
use crate::{
    BitWidth, BytecodeDecodeError, BytecodeDirection, DecodedVmInstruction,
    DispatchExtractionCandidate, DispatchExtractionReport, EffectKnowledge, HandlerEffectRoles,
    HandlerEffectSummary, HandlerMemoryRegion, HandlerRegisterRoles, HandlerSliceConfig,
    HandlerValueFlowProof, KeyedOperandCodecReport, KeyedTransformCodec, LinearDecodeStop,
    LinearVmDecodeReport, NativeBackwardSlice, NativeCallAnalysisReport, NativeCallBoundarySpec,
    RecoveryStatus, RelativeDispatchCodec, RelativeDispatchState, RelativeThreadedCodec,
    StackCheckRoles, TableChecksumHandlerReport, VmExitReport, VmHandlerAnalysis,
    VmHandlerDecodeSpec, VmHandlerSemantic, VmSemanticMetadata,
    analyze_keyless_native_call_handler, analyze_native_call_handler,
    analyze_table_checksum_handler, analyze_vm_exit, backward_slice_handler_trace,
    classify_handler_effects, extract_handler_effects_keyed, extract_operand_codecs_mode,
    extract_relative_dispatch_codecs_with_stack_check, prove_handler_value_flow,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HandlerCodecRecoveryConfig {
    pub roles: HandlerRegisterRoles,
    pub bytecode_direction: BytecodeDirection,
    pub effect_roles: Option<HandlerEffectRoles>,
    pub live_out_registers: Vec<Register>,
    pub live_out_rflags: u32,
    pub trace_limits: DirectJumpTraceLimits,
    pub proof_limits: RegisterDispatchProofLimits,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VmProfileRoleResolutionConfig {
    pub roles: HandlerRegisterRoles,
    pub bytecode_direction: BytecodeDirection,
    pub vsp_candidates: Vec<Register>,
    pub context_base: Register,
    pub trace_limits: DirectJumpTraceLimits,
    pub proof_limits: RegisterDispatchProofLimits,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct VmProfileRoleCandidateReport {
    pub vsp_register: String,
    pub viable: bool,
    pub recovery: HandlerCodecRecoveryReport,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct VmProfileRoleResolutionReport {
    pub schema_version: u32,
    pub first_handler: Rva,
    pub status: RecoveryStatus,
    pub selected_vsp_register: Option<String>,
    pub candidates: Vec<VmProfileRoleCandidateReport>,
    pub diagnostics: Vec<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResolvedVmProfileRoles {
    pub handler_roles: HandlerRegisterRoles,
    pub effect_roles: HandlerEffectRoles,
    pub bytecode_direction: BytecodeDirection,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VmProfileRoleResolution {
    pub report: VmProfileRoleResolutionReport,
    pub recovered: Option<ResolvedVmProfileRoles>,
}

/// Register a table-indexed dispatch reads its base from, and whether the
/// handler's own native trace leaves that register untouched.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TableDispatchFacts {
    pub register: Register,
    pub preserved: bool,
}

/// Bootstrap-proven table anchor that table-indexed handlers inherit as a live-in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GlobalTableBase {
    pub register: Register,
    pub base: Va,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct HandlerCodecRecoveryReport {
    pub schema_version: u32,
    pub entry: Rva,
    pub status: RecoveryStatus,
    pub trace_fragments: usize,
    pub decoded_instructions: usize,
    pub trace_stop: DirectJumpTraceStop,
    pub slice: NativeBackwardSlice,
    pub dispatch_analysis: DispatchExtractionReport,
    pub operand_analysis: KeyedOperandCodecReport,
    pub dispatch: Option<RelativeDispatchCodec>,
    pub operand: Option<KeyedTransformCodec>,
    pub effects: Option<HandlerEffectSummary>,
    pub handler_analysis: Option<VmHandlerAnalysis>,
    pub value_flow: Option<HandlerValueFlowProof>,
    pub native_call: Option<NativeCallAnalysisReport>,
    pub table_checksum: Option<TableChecksumHandlerReport>,
    pub vm_exit: Option<VmExitReport>,
    pub semantic_metadata: Option<VmSemanticMetadata>,
    pub boundary_spec: Option<NativeCallBoundarySpec>,
    pub decode_spec: Option<VmHandlerDecodeSpec>,
    #[serde(skip)]
    pub table_dispatch: Option<TableDispatchFacts>,
    pub confidence: u8,
    /// Conditional branches the trace walked through by taking the fallthrough,
    /// when the clean attempt failed and the labeled retry succeeded. Non-empty
    /// means this specification holds only on those arms, so every entry that
    /// decodes through it carries
    /// [`crate::VmCfgAssumption::AssumesHandlerConditionalArm`].
    pub conditional_arms: Vec<Rva>,
    pub diagnostics: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct LinearHandlerRecoveryReport {
    pub schema_version: u32,
    pub decode: LinearVmDecodeReport,
    pub handler_recoveries: BTreeMap<Va, HandlerCodecRecoveryReport>,
}

#[derive(Debug, thiserror::Error)]
pub enum LinearHandlerRecoveryError {
    #[error("handler VA {handler} is outside the input image")]
    HandlerOutsideImage {
        handler: Va,
        partial: Box<LinearHandlerRecoveryReport>,
    },

    #[error("native handler recovery failed at {handler}: {source}")]
    NativeHandler {
        handler: Va,
        #[source]
        source: DisasmError,
        partial: Box<LinearHandlerRecoveryReport>,
    },

    #[error("bytecode recovery failed at handler {handler}: {source}")]
    Bytecode {
        handler: Va,
        #[source]
        source: BytecodeDecodeError,
        partial: Box<LinearHandlerRecoveryReport>,
    },
}

impl LinearHandlerRecoveryError {
    #[must_use]
    pub fn partial_report(&self) -> &LinearHandlerRecoveryReport {
        match self {
            Self::HandlerOutsideImage { partial, .. }
            | Self::NativeHandler { partial, .. }
            | Self::Bytecode { partial, .. } => partial,
        }
    }
}

/// Whether a section can hold the origin of a protector bytecode stream. VMProtect
/// bytecode is data the VM interpreter reads, so it lives in an initialized
/// section (`.vmp0`, or a relaid-out standard data section) — not necessarily the
/// executable section that holds the native handlers. The only hard requirement
/// is that the section is file-backed (not pure zero-fill), so the bytes provably
/// exist; a VIP seeded into an uninitialized (`.bss`-style) range is refused.
fn section_can_hold_bytecode(characteristics: u32) -> bool {
    const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
    characteristics & IMAGE_SCN_CNT_UNINITIALIZED_DATA == 0
}

fn is_linear_decodable_semantic(semantic: VmHandlerSemantic) -> bool {
    semantic != VmHandlerSemantic::Unknown && !semantic.ends_linear_block()
}

fn codec_recovery_status(
    dispatch_candidates: usize,
    operand_candidates: usize,
    rejected_operands: usize,
) -> RecoveryStatus {
    if dispatch_candidates == 0 {
        RecoveryStatus::Failed
    } else if dispatch_candidates > 1 || operand_candidates > 1 {
        RecoveryStatus::Ambiguous
    } else if rejected_operands > 0 {
        RecoveryStatus::PartiallyRecovered
    } else {
        RecoveryStatus::Recovered
    }
}

fn is_dispatch_only_effect(
    effects: &HandlerEffectSummary,
    operand_candidates: usize,
    handler_rebase: Option<Va>,
) -> bool {
    // A static handler anchor is one way to reach a dispatch-only handler, but
    // plain relative threading leaves the handler register untouched before the
    // encoded load and is equally dispatch-only. Extraction already rejects any
    // handler-register write that is not a proven static anchor, so the rebase
    // is recorded as evidence rather than used as a requirement here.
    let _ = handler_rebase;
    operand_candidates == 0
        && effects.vsp_delta == Some(0)
        && effects.vsp_adjustments.is_empty()
        && effects.memory.iter().all(|effect| {
            matches!(
                effect.region,
                HandlerMemoryRegion::Bytecode | HandlerMemoryRegion::NativeStackScratch
            )
        })
        && !effects.captures_native_flags_to_vsp
        && !effects.pushes_pre_adjustment_vsp
        && !effects.loads_vsp_from_top
        && !effects.loads_vip_from_vsp
        && !effects.resets_key_from_vip
        && effects.arithmetic_operations.is_empty()
        && effects.diagnostics.is_empty()
}

/// A keyless VM has no rolling key to reset, and a handler that reloads VIP from
/// the VM stack re-enters the table dispatch only if the static table anchor is
/// re-established on the traced path ahead of the proven table-indexed dispatch.
fn apply_keyless_reentry_facts(
    effects: &mut HandlerEffectSummary,
    trace: &vmpx_disasm::DirectJumpTrace,
    dispatch: &DispatchExtractionCandidate,
) {
    if dispatch.codec.table.is_none() || !effects.loads_vip_from_vsp {
        return;
    }
    let Some(anchor) = dispatch.handler_rebase_rva else {
        return;
    };
    let anchored = dispatch.postlude.is_some()
        || trace
            .instructions()
            .take_while(|decoded| decoded.rva != dispatch.encoded_load)
            .any(|decoded| decoded.rva == anchor);
    if anchored {
        effects.resets_key_from_vip = true;
        effects.reinitializes_handler_base = true;
    }
}

/// Runs the bounded native handler pipeline and selects codecs only when each
/// recovered role is unambiguous.
///
/// # Errors
///
/// Propagates invalid entry, decode, or postlude-proof setup errors. Ordinary
/// extraction failures remain diagnostics with a non-recovered status.
#[allow(clippy::too_many_lines)]
/// Recovers a handler's codecs.
///
/// The trace is NOT continued past a conditional branch, and two ways of doing
/// that have been tried and reverted. Both were caught by
/// `postlude_dispatch::inexact_postlude_shapes_are_not_recognized`.
///
/// 1. Walk one arm and label the result. A postlude can then be stitched out of
///    instructions no execution runs, so the specification is WRONG rather than
///    unproven.
/// 2. Walk both arms and accept only what they agree on. With at most one
///    conditional the two arms are every path, so agreement does prove the
///    decoded stream is path-insensitive -- but it discards WHICH arm the
///    predicate selects, and the stack-check postlude recogniser depends on
///    exactly that. It accepted `jb` where the shape requires `ja`.
///
/// So the trace stopping at a conditional is load-bearing, not a limitation: a
/// VMProtect handler's conditional is sometimes a junk predicate joining two
/// fragments and sometimes a real guard the recogniser reads, and nothing in the
/// trace alone separates them. A fix has to prove a given predicate is opaque
/// before crossing it, rather than crossing all of them.
///
/// This is the largest single blocker left -- 162 of 197 handler refusals stop
/// at a ConditionalBranch, and "no popped-target transition recovered" (171) and
/// "trace does not terminate through the recovered handler register" (128) are
/// symptoms of the same truncation.
///
/// # Errors
///
/// Propagates a decode failure at the handler entry.
/// Where the dispatch actually starts on a native-call RESUME path.
///
/// After the call the VM restores its role registers with `pop`, and puts junk
/// writes to those same registers in between:
///
/// ```text
/// mov rsp,[rbp-10h] ; cmc ; dec r15w ; mov rbp,[rbp-8] ; mov [rbp],rax
/// pop rbx ; pop r15 ; adc r10b,dil ; bt r10w,r13w ; pop r10 ; sub r10,4 ; jmp
/// ```
///
/// An extractor reading from the raw resume point sees every role "modified
/// before the encoded load" -- `pop r15` for the handler, `pop r10` for the VIP,
/// `pop rbx` for the key -- which is true, and is exactly why a native-call
/// handler was never recoverable on its return path. The codec lives AFTER the
/// restore.
///
/// Returns the address just past the last leading `pop <role>`, and only when
/// ALL THREE dispatch roles are restored there; otherwise `resume` unchanged, so
/// no other shape changes behaviour. Trimming can only lose definitions the
/// codec would then be missing, and the codec shapes are exact, so a wrong trim
/// refuses rather than mis-recovers.
fn resume_after_role_restore(
    pe: &PeImage<'_>,
    resume: Rva,
    roles: HandlerRegisterRoles,
    limits: DirectJumpTraceLimits,
) -> Rva {
    let Ok(trace) = trace_direct_jump_fragments(pe, resume, limits) else {
        return resume;
    };
    let mut remaining: BTreeSet<iced_x86::Register> =
        [roles.vip, roles.rolling_key, roles.handler]
            .into_iter()
            .map(crate::dispatch_extract::canonical)
            .collect();
    let mut after = None;
    for decoded in trace.instructions() {
        let instruction = &decoded.instruction;
        if instruction.mnemonic() == iced_x86::Mnemonic::Pop
            && instruction.op0_kind() == iced_x86::OpKind::Register
            && remaining.remove(&crate::dispatch_extract::canonical(instruction.op0_register()))
        {
            after = decoded.next_rva();
            if remaining.is_empty() {
                break;
            }
        }
    }
    if remaining.is_empty() {
        after.unwrap_or(resume)
    } else {
        resume
    }
}


/// Process-global memo of handler-codec recoveries. Every guard of one VM
/// re-recovers the same handlers, and the recovery is a deterministic function
/// of the handler's bytes and config, so caching it lets guards after the first
/// skip it (worth minutes across a thousand-guard image). The key is a content
/// hash of the handler's bytes, not its address, so two different images that
/// happen to share a base and RVA never alias (the address-keyed version
/// contaminated the synthetic-PE tests); the config is compared too. The `Mutex`
/// makes it safe for the parallel guard devirtualization.
type HandlerCodecMemo =
    HashMap<u64, (HandlerCodecRecoveryConfig, HandlerCodecRecoveryReport)>;
static HANDLER_CODEC_MEMO: OnceLock<Mutex<HandlerCodecMemo>> = OnceLock::new();

/// VMPX_CODEC_STATS=1: tally handler-codec cache hits/misses so the recovery
/// redundancy across guards is visible (a low hit rate means the per-instance
/// handler duplication defeats the content+RVA key).
fn codec_stat(hit: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VMPX_CODEC_STATS").is_some()) {
        return;
    }
    static HITS: AtomicU64 = AtomicU64::new(0);
    static MISS: AtomicU64 = AtomicU64::new(0);
    let counter = if hit { &HITS } else { &MISS };
    let n = counter.fetch_add(1, Relaxed) + 1;
    let (h, m) = (HITS.load(Relaxed), MISS.load(Relaxed));
    if (h + m) % 200 == 0 {
        eprintln!("[codec-cache] hits={h} misses={m} hit_rate={:.0}%", 100.0 * h as f64 / (h + m) as f64);
    }
    let _ = n;
}

/// A cheap FNV-1a hash of up to 1 KiB of the handler's bytes, enough to tell
/// distinct handlers apart. `None` when the bytes are not addressable.
fn handler_content_key(pe: &PeImage<'_>, entry: Rva) -> Option<u64> {
    let offset = pe.rva_to_file_offset(entry).ok()?.0 as usize;
    let bytes = pe.data().get(offset..(offset + 1024).min(pe.data().len()))?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    // Fold the RVA in so two identical byte windows at different addresses (a
    // handler and its padding-identical neighbour) stay distinct.
    Some(hash ^ u64::from(entry.0))
}

thread_local! {
    /// (nanoseconds, count) in actual handler recovery (cache misses), for profiling.
    static RECOVER_STATS: std::cell::Cell<(u128, u64)> = const { std::cell::Cell::new((0, 0)) };
}
/// Misses where the handler bytes WERE cached but under a different `config` --
/// i.e. a re-recovery the cache key's config component forced.
static CONFIG_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (recovery nanoseconds, recovery count, config-forced re-recoveries) on this thread.
#[must_use]
pub fn handler_recover_stats() -> (u128, u64, u64) {
    let (ns, n) = RECOVER_STATS.with(std::cell::Cell::get);
    (ns, n, CONFIG_MISS.load(std::sync::atomic::Ordering::Relaxed))
}

pub fn reset_handler_recover_stats() {
    RECOVER_STATS.with(|c| c.set((0, 0)));
    CONFIG_MISS.store(0, std::sync::atomic::Ordering::Relaxed);
}

pub fn recover_handler_codecs(
    pe: &PeImage<'_>,
    entry: Rva,
    config: &HandlerCodecRecoveryConfig,
) -> Result<HandlerCodecRecoveryReport, DisasmError> {
    let key = handler_content_key(pe, entry);
    let memo = HANDLER_CODEC_MEMO.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(key) = key {
        let cached = {
            let cache = memo.lock().unwrap_or_else(|e| e.into_inner());
            match cache.get(&key) {
                Some((cached_config, report)) if cached_config == config => Some(report.clone()),
                Some(_) => {
                    CONFIG_MISS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    None
                }
                None => None,
            }
        };
        if let Some(report) = cached {
            codec_stat(true);
            return Ok(report);
        }
    }
    codec_stat(false);
    let _rt = std::time::Instant::now();
    let report = recover_handler_codecs_inner(pe, entry, config)?;
    RECOVER_STATS.with(|c| {
        let (ns, n) = c.get();
        c.set((ns + _rt.elapsed().as_nanos(), n + 1));
    });
    if let Some(key) = key
        && let Ok(mut cache) = memo.lock()
    {
        cache.insert(key, (config.clone(), report.clone()));
    }
    Ok(report)
}

fn recover_handler_codecs_inner(
    pe: &PeImage<'_>,
    entry: Rva,
    config: &HandlerCodecRecoveryConfig,
) -> Result<HandlerCodecRecoveryReport, DisasmError> {
    // No arm walk here any more. Following one arm of a handler's conditional
    // was built, labeled and measured at +0 on N1 across all 814 entries -- and
    // `postlude_dispatch::inexact_postlude_shapes_are_not_recognized` then
    // caught what it cost: a handler whose stack-check guard compares the WRONG
    // register used to refuse, and instead got recovered by walking past the
    // guard to the dispatch head. A fail-closed shape check is worth more than a
    // labeled path that buys nothing, so the retry is gone rather than special-
    // cased.
    recover_handler_codecs_once(pe, entry, config)
}

fn recover_handler_codecs_once(
    pe: &PeImage<'_>,
    entry: Rva,
    config: &HandlerCodecRecoveryConfig,
) -> Result<HandlerCodecRecoveryReport, DisasmError> {
    let trace = trace_direct_jump_fragments(pe, entry, config.trace_limits)?;
    let conditional_arms = trace.conditional_continuations.clone();
    let slice = backward_slice_handler_trace(
        &trace,
        &HandlerSliceConfig {
            live_out_registers: config.live_out_registers.clone(),
            live_out_rflags: config.live_out_rflags,
        },
    );
    let mut dispatch_analysis = extract_relative_dispatch_codecs_with_stack_check(
        pe,
        &trace,
        &slice,
        config.roles,
        config.bytecode_direction,
        config.proof_limits,
        config.effect_roles.map(|roles| StackCheckRoles {
            vsp: roles.vsp,
            context_base: roles.context_base,
        }),
    )?;
    let dispatch_sources: BTreeSet<_> = dispatch_analysis
        .candidates
        .iter()
        .map(|candidate| candidate.encoded_load)
        .collect();
    let keyless = !dispatch_analysis.candidates.is_empty()
        && dispatch_analysis
            .candidates
            .iter()
            .all(|candidate| candidate.codec.table.is_some());
    let mut operand_analysis = extract_operand_codecs_mode(
        &trace,
        &slice,
        config.roles,
        &dispatch_sources,
        config.bytecode_direction,
        keyless,
    );

    let mut table_checksum = None;
    let mut checksum_semantic = false;
    let mut semantic_metadata = None;
    if dispatch_analysis.candidates.is_empty()
        && operand_analysis.candidates.is_empty()
        && trace.stop.kind == DirectJumpTraceStopKind::ConditionalBranch
        && let Some(effect_roles) = config.effect_roles
    {
        let analysis = analyze_table_checksum_handler(
            pe,
            entry,
            config.roles,
            effect_roles.vsp,
            config.bytecode_direction,
            &config.live_out_registers,
            config.trace_limits,
            config.proof_limits,
        )?;
        if let Some(recovered) = analysis.recovered {
            let Some(recovered_dispatch) = recovered.report.dispatch_analysis.clone() else {
                unreachable!("recovered checksum handler must retain dispatch evidence")
            };
            dispatch_analysis = recovered_dispatch;
            semantic_metadata = Some(VmSemanticMetadata::TableChecksum(
                recovered.metadata.clone(),
            ));
            checksum_semantic = true;
            table_checksum = Some(recovered.report);
        } else {
            table_checksum = Some(analysis.report);
        }
    }

    let mut vm_exit = None;
    let mut vm_exit_semantic = false;
    if dispatch_analysis.candidates.is_empty()
        && trace.stop.kind == DirectJumpTraceStopKind::Return
        && let Some(effect_roles) = config.effect_roles
    {
        let report = analyze_vm_exit(pe, entry, effect_roles.vsp, config.trace_limits)?;
        vm_exit_semantic = report.status == RecoveryStatus::Recovered;
        vm_exit = Some(report);
    }

    let mut native_call = None;
    let mut native_call_semantic = false;
    let mut native_call_resume_diagnostic = None;
    if dispatch_analysis.candidates.is_empty()
        && trace.stop.kind == DirectJumpTraceStopKind::ConditionalBranch
        && let [selector] = operand_analysis.candidates.as_slice()
        && selector.codec.width == BitWidth::W8
        && selector.full_register_value_proven
        && let Some(effect_roles) = config.effect_roles
    {
        let analysis = analyze_native_call_handler(
            pe,
            entry,
            config.roles,
            effect_roles.vsp,
            selector.decoded_register_id,
            selector.key_update,
            CfgLimits {
                max_blocks: config.trace_limits.max_fragments,
                max_instructions: config.trace_limits.max_instructions,
                max_instructions_per_block: config.trace_limits.max_instructions_per_fragment,
            },
        )?;
        if let Some(recovered) = analysis.recovered {
            if let Some(dispatch_source) = recovered.report.dispatch_source {
                let resume_trace = trace_direct_jump_fragments(
                    pe,
                    resume_after_role_restore(
                        pe,
                        dispatch_source,
                        config.roles,
                        config.trace_limits,
                    ),
                    config.trace_limits,
                )?;
                let resume_slice = backward_slice_handler_trace(
                    &resume_trace,
                    &HandlerSliceConfig {
                        live_out_registers: config.live_out_registers.clone(),
                        live_out_rflags: config.live_out_rflags,
                    },
                );
                let resume_dispatch = extract_relative_dispatch_codecs_with_stack_check(
                    pe,
                    &resume_trace,
                    &resume_slice,
                    config.roles,
                    config.bytecode_direction,
                    config.proof_limits,
                    None,
                )?;
                if resume_dispatch.candidates.len() == 1 {
                    dispatch_analysis = resume_dispatch;
                    native_call_semantic = true;
                } else {
                    native_call_resume_diagnostic = Some(format!(
                        "native-call return path recovered {} dispatch codecs",
                        resume_dispatch.candidates.len()
                    ));
                }
            } else {
                native_call_resume_diagnostic =
                    Some("recovered native-call proof has no dispatch source".to_owned());
            }
            native_call = Some(recovered.report);
        } else {
            native_call = Some(analysis.report);
        }
    }

    if native_call.is_none()
        && dispatch_analysis.candidates.is_empty()
        && trace.stop.kind == DirectJumpTraceStopKind::ConditionalBranch
        && operand_analysis.candidates.is_empty()
        && let Some(effect_roles) = config.effect_roles
    {
        let raw_operand = extract_operand_codecs_mode(
            &trace,
            &slice,
            config.roles,
            &BTreeSet::new(),
            config.bytecode_direction,
            true,
        );
        if let [selector] = raw_operand.candidates.as_slice()
            && selector.codec.width == BitWidth::W8
            && selector.full_register_value_proven
        {
            let mut resumed = None;
            let mut resume_error = None;
            let analysis = analyze_keyless_native_call_handler(
                pe,
                entry,
                config.roles,
                effect_roles.vsp,
                selector.decoded_register_id,
                selector.encoded_load,
                i64::from(selector.codec.width.bytes()),
                config.bytecode_direction,
                CfgLimits {
                    max_blocks: config.trace_limits.max_fragments,
                    max_instructions: config.trace_limits.max_instructions,
                    max_instructions_per_block: config.trace_limits.max_instructions_per_fragment,
                },
                |resume| {
                    let extracted = (|| {
                        let resume_trace = trace_direct_jump_fragments(
                            pe,
                            resume_after_role_restore(pe, resume, config.roles, config.trace_limits),
                            config.trace_limits,
                        )?;
                        let resume_slice = backward_slice_handler_trace(
                            &resume_trace,
                            &HandlerSliceConfig {
                                live_out_registers: config.live_out_registers.clone(),
                                live_out_rflags: config.live_out_rflags,
                            },
                        );
                        extract_relative_dispatch_codecs_with_stack_check(
                            pe,
                            &resume_trace,
                            &resume_slice,
                            config.roles,
                            config.bytecode_direction,
                            config.proof_limits,
                            None,
                        )
                    })();
                    let report = match extracted {
                        Ok(report) => report,
                        Err(error) => {
                            resume_error = Some(error);
                            return Err("native-call return path is not decodable".to_owned());
                        }
                    };
                    let resolved = match report.candidates.as_slice() {
                        // A table dispatch keeps its base register; a relative
                        // one has none, and this path only ever used the
                        // register to protect a base. Both are accepted.
                        [candidate]
                            if candidate.postlude.is_none()
                                && !candidate.vip_rebased_before_source =>
                        {
                            Some((
                                candidate.encoded_load,
                                candidate.terminal_dispatch,
                                candidate.table_register,
                            ))
                        }
                        _ => None,
                    };
                    let Some(resolved) = resolved else {
                        let why = report.candidates.first().map_or_else(
                            || "no candidate".to_owned(),
                            |candidate| {
                                format!(
                                    "table={} postlude={} vip_rebased={} table_register={:?}",
                                    candidate.codec.table.is_some(),
                                    candidate.postlude.is_some(),
                                    candidate.vip_rebased_before_source,
                                    candidate.table_register,
                                )
                            },
                        );
                        return Err(format!(
                            "native-call return path recovered {} dispatch codecs, none a plain keyless table dispatch [{why}]{}",
                            report.candidates.len(),
                            report.rejected_sources.first().map_or(String::new(), |rejection| {
                                format!(" (first rejection at {}: {})", rejection.encoded_load, rejection.reason)
                            })
                        ));
                    };
                    resumed = Some(report);
                    Ok(resolved)
                },
            )?;
            if let Some(error) = resume_error {
                return Err(error);
            }
            match (analysis.recovered, resumed) {
                (Some(recovered), Some(resume_dispatch)) => {
                    dispatch_analysis = resume_dispatch;
                    operand_analysis = raw_operand;
                    native_call_semantic = true;
                    native_call = Some(recovered.report);
                }
                _ => {
                    native_call_resume_diagnostic = analysis.report.diagnostics.first().cloned();
                    native_call = Some(analysis.report);
                }
            }
        } else {
            // The keyless fallback exists so a native-call handler whose body
            // spans the call -- and whose rolling key is therefore restored by a
            // `pop` the operand model cannot pair -- can still be recovered. When
            // even that finds no selector, say so: silence here reads exactly
            // like "this is not a native-call handler".
            native_call_resume_diagnostic = Some(format!(
                "keyless native-call selector not recovered: {} candidate(s){}",
                raw_operand.candidates.len(),
                raw_operand
                    .rejected_sources
                    .first()
                    .map_or(String::new(), |rejection| format!(
                        ", first rejection: {}",
                        rejection.reason
                    )),
            ));
        }
    }

    let mut diagnostics = Vec::new();
    if let Some(diagnostic) = native_call_resume_diagnostic {
        diagnostics.push(diagnostic);
    }
    if dispatch_analysis.candidates.len() != 1 && !vm_exit_semantic {
        diagnostics.push(format!(
            "expected one dispatch codec, recovered {}",
            dispatch_analysis.candidates.len()
        ));
    }
    diagnostics.extend(dispatch_analysis.rejected_sources.iter().map(|rejection| {
        format!(
            "dispatch source {}: {}",
            rejection.encoded_load, rejection.reason
        )
    }));
    if operand_analysis.candidates.len() > 1 {
        diagnostics.push(format!(
            "multiple operand codecs remain: {}",
            operand_analysis.candidates.len()
        ));
    }
    diagnostics.extend(
        operand_analysis
            .rejected_sources
            .iter()
            .map(|rejection| format!("operand {}: {}", rejection.encoded_load, rejection.reason)),
    );
    let dispatch = (dispatch_analysis.candidates.len() == 1)
        .then(|| dispatch_analysis.candidates[0].codec.clone());
    let dispatch_rebases_vip = dispatch_analysis
        .candidates
        .first()
        .is_some_and(|candidate| candidate.vip_rebased_before_source);
    let operand = match operand_analysis.candidates.as_slice() {
        [candidate] => Some(candidate.codec.clone()),
        _ => None,
    };
    let codec_status = codec_recovery_status(
        dispatch_analysis.candidates.len(),
        operand_analysis.candidates.len(),
        operand_analysis.rejected_sources.len(),
    );
    let (effects, handler_analysis, value_flow) = if vm_exit_semantic {
        match vm_exit.as_ref() {
            Some(report) => {
                let mut evidence = report.evidence.clone();
                evidence.push(
                    "VM machinery terminates after restoring native architectural state".to_owned(),
                );
                (
                    None,
                    Some(VmHandlerAnalysis {
                        entry,
                        semantic: VmHandlerSemantic::VmExit,
                        operand_width: None,
                        input_width: None,
                        operation_width: None,
                        resize: None,
                        stack_delta: None,
                        vip_delta: None,
                        rolling_key_effect: None,
                        flags_effect: EffectKnowledge::Modified,
                        confidence: report.confidence,
                        evidence: evidence.clone(),
                    }),
                    Some(HandlerValueFlowProof {
                        schema_version: 1,
                        semantic: VmHandlerSemantic::VmExit,
                        proven: true,
                        producer: report.stack_switch,
                        consumer: report.native_return,
                        evidence,
                    }),
                )
            }
            None => (None, None, None),
        }
    } else if checksum_semantic {
        match (
            table_checksum.as_ref(),
            dispatch_analysis.candidates.as_slice(),
            semantic_metadata.as_ref(),
        ) {
            (
                Some(report),
                [dispatch_candidate],
                Some(VmSemanticMetadata::TableChecksum(metadata)),
            ) => {
                let vip_delta = i32::try_from(dispatch_candidate.vip_delta).ok();
                let mut evidence = report.evidence.clone();
                evidence.push(
                    "native counted loop is represented as one semantic checksum operation"
                        .to_owned(),
                );
                (
                    None,
                    Some(VmHandlerAnalysis {
                        entry,
                        semantic: VmHandlerSemantic::TableChecksum,
                        operand_width: None,
                        input_width: None,
                        operation_width: Some(metadata.checksum_width),
                        resize: None,
                        stack_delta: Some(metadata.vsp_delta),
                        vip_delta,
                        rolling_key_effect: None,
                        flags_effect: EffectKnowledge::Preserved,
                        confidence: report.confidence,
                        evidence: evidence.clone(),
                    }),
                    Some(HandlerValueFlowProof {
                        schema_version: 1,
                        semantic: VmHandlerSemantic::TableChecksum,
                        proven: true,
                        producer: report.pointer_load,
                        consumer: report.output_store,
                        evidence,
                    }),
                )
            }
            _ => (None, None, None),
        }
    } else if native_call_semantic {
        match (
            native_call.as_ref(),
            dispatch_analysis.candidates.as_slice(),
        ) {
            (Some(report), [dispatch_candidate]) => {
                let total_vip_delta = operand_analysis
                    .candidates
                    .first()
                    .and_then(|operand| operand.vip_delta.checked_add(dispatch_candidate.vip_delta))
                    .and_then(|delta| i32::try_from(delta).ok());
                let mut evidence = report.evidence.clone();
                evidence.push("decoded W8 operand selects the Win64 argument count".to_owned());
                (
                    None,
                    Some(VmHandlerAnalysis {
                        entry,
                        semantic: VmHandlerSemantic::NativeCall,
                        operand_width: Some(BitWidth::W8),
                        input_width: None,
                        operation_width: None,
                        resize: None,
                        stack_delta: None,
                        vip_delta: total_vip_delta,
                        rolling_key_effect: None,
                        flags_effect: EffectKnowledge::Unknown,
                        confidence: report.confidence,
                        evidence: evidence.clone(),
                    }),
                    Some(HandlerValueFlowProof {
                        schema_version: 1,
                        semantic: VmHandlerSemantic::NativeCall,
                        proven: true,
                        producer: report.target_load,
                        consumer: report.call_site,
                        evidence,
                    }),
                )
            }
            _ => (None, None, None),
        }
    } else {
        match (config.effect_roles, dispatch_analysis.candidates.as_slice()) {
            (Some(roles), [dispatch_candidate]) => {
                let mut effects = extract_handler_effects_keyed(
                    &trace,
                    &slice,
                    roles,
                    config.roles,
                    dispatch_candidate.semantic_end(),
                    dispatch_candidate.codec.table.is_none(),
                );
                apply_keyless_reentry_facts(&mut effects, &trace, dispatch_candidate);
                let operand_width = operand.as_ref().map(|codec| codec.width);
                let operand_vip_delta = match operand_analysis.candidates.as_slice() {
                    [] => Some(0_i64),
                    [candidate] => Some(candidate.vip_delta),
                    _ => None,
                };
                let total_vip_delta = operand_vip_delta.and_then(|operand_delta| {
                    operand_delta
                        .checked_add(dispatch_candidate.vip_delta)
                        .and_then(|delta| i32::try_from(delta).ok())
                });
                let mut analysis =
                    classify_handler_effects(entry, &effects, operand_width, total_vip_delta);
                let dispatch_only = analysis.semantic == VmHandlerSemantic::Unknown
                    && is_dispatch_only_effect(
                        &effects,
                        operand_analysis.candidates.len(),
                        dispatch_candidate.handler_rebase,
                    );
                if dispatch_only {
                    analysis.semantic = VmHandlerSemantic::Dispatch;
                    analysis.operation_width = None;
                    analysis.stack_delta = Some(0);
                    analysis.flags_effect = EffectKnowledge::Preserved;
                    analysis.confidence = 100;
                    analysis.evidence.push(
                        "native handler only establishes a static handler anchor and performs threaded dispatch"
                            .to_owned(),
                    );
                }
                let (operand_consumer, operand_register, operand_full_register_value_proven) =
                    match operand_analysis.candidates.as_slice() {
                        [candidate] => (
                            candidate.first_consumer,
                            Some(candidate.decoded_register_id),
                            candidate.full_register_value_proven,
                        ),
                        _ => (None, None, false),
                    };
                let proof = if dispatch_only {
                    HandlerValueFlowProof {
                        schema_version: 1,
                        semantic: VmHandlerSemantic::Dispatch,
                        proven: true,
                        producer: dispatch_candidate.handler_rebase_rva,
                        consumer: Some(dispatch_candidate.handler_update),
                        evidence: vec![
                            "static handler anchor reaches the relative dispatch update without program-level effects"
                                .to_owned(),
                        ],
                    }
                } else {
                    prove_handler_value_flow(
                        &trace,
                        &slice,
                        &effects,
                        &analysis,
                        operand_consumer,
                        operand_register,
                        operand_full_register_value_proven,
                    )
                };
                if analysis.semantic != VmHandlerSemantic::Unknown && !proof.proven {
                    analysis.evidence.extend(proof.evidence.iter().cloned());
                    analysis.semantic = VmHandlerSemantic::Unknown;
                    analysis.operation_width = None;
                    analysis.confidence = 0;
                }
                (Some(effects), Some(analysis), Some(proof))
            }
            _ => (None, None, None),
        }
    };
    let mut decode_spec = match (&dispatch, &handler_analysis) {
        (Some(dispatch), Some(analysis))
            if codec_status == RecoveryStatus::Recovered
                && !dispatch_rebases_vip
                && is_linear_decodable_semantic(analysis.semantic) =>
        {
            Some(VmHandlerDecodeSpec {
                semantic: analysis.semantic,
                semantic_metadata: semantic_metadata.clone(),
                input_width: analysis.input_width,
                operation_width: analysis.operation_width,
                resize: analysis.resize,
                operand: operand.clone(),
                dispatch: dispatch.clone(),
                handler_base: dispatch_analysis.candidates[0].handler_rebase,
                vsp_delta: analysis.stack_delta,
                flags_effect: analysis.flags_effect,
                confidence: analysis.confidence,
            })
        }
        _ => None,
    };
    // Generic handler lift: the semantic is outside the hardcoded catalogue (so
    // the match above produced no spec), but the DISPATCH recovered -- so the walk
    // can still advance if we supply the handler's EFFECT. Consult the installed
    // composed-transform provider (it symbolically lifts the handler's own native
    // body). The spec carries `ComposedTransform` metadata, which the symbolic
    // executor and the translator apply in place of a recognized semantic. Gated
    // on the multi-stage opt-in inside `composed_transform`; UNPROVEN, so low
    // confidence and labeled.
    if decode_spec.is_none()
        && codec_status == RecoveryStatus::Recovered
        && !dispatch_rebases_vip
        && let Some(dispatch) = &dispatch
        && let Some(effect_roles) = config.effect_roles
        && let Some(ct) = crate::symbolic_hook::composed_transform(
            pe,
            entry,
            effect_roles.vsp,
            effect_roles.context_base,
        )
    {
        let vsp_delta = i32::try_from(ct.vsp_delta).ok();
        decode_spec = Some(VmHandlerDecodeSpec {
            semantic: VmHandlerSemantic::Unknown,
            semantic_metadata: Some(VmSemanticMetadata::ComposedTransform(ct)),
            input_width: None,
            operation_width: None,
            resize: None,
            operand: operand.clone(),
            dispatch: dispatch.clone(),
            handler_base: dispatch_analysis.candidates[0].handler_rebase,
            vsp_delta,
            flags_effect: EffectKnowledge::Unknown,
            confidence: 20,
        });
    }
    let boundary_spec = if native_call_semantic {
        match (&operand, &dispatch, &native_call) {
            (Some(operand), Some(dispatch), Some(report))
                if report.status == RecoveryStatus::Recovered
                    && report.selector_outcomes.len() == 256 =>
            {
                Some(NativeCallBoundarySpec {
                    codec: RelativeThreadedCodec {
                        operand: operand.clone(),
                        dispatch: dispatch.clone(),
                    },
                    outcomes: report.selector_outcomes.clone(),
                })
            }
            _ => None,
        }
    } else {
        None
    };
    let mut status = if vm_exit_semantic {
        RecoveryStatus::Recovered
    } else {
        codec_status
    };
    if config.effect_roles.is_some() && decode_spec.is_none() && status == RecoveryStatus::Recovered
    {
        if handler_analysis.as_ref().is_some_and(|analysis| {
            analysis.semantic != VmHandlerSemantic::Unknown
                && !is_linear_decodable_semantic(analysis.semantic)
        }) {
            diagnostics.push(
                "control-flow semantic recovered; successor state requires CFG exploration"
                    .to_owned(),
            );
        } else {
            diagnostics
                .push("handler codecs recovered but semantic effects remain unknown".to_owned());
            // Say WHY it is unknown. The analysis records which classification
            // clause refused, but in its own `evidence`, which no caller of this
            // reads -- so the one refusal a reader actually sees carried none of
            // it. Says plainly when the analysis was never produced, too, since
            // that is a different problem from a classification that ran and
            // matched nothing.
            match handler_analysis.as_ref() {
                Some(analysis) => diagnostics.extend(
                    analysis
                        .evidence
                        .iter()
                        .filter(|line| line.starts_with("no semantic candidate matched"))
                        .cloned(),
                ),
                None => diagnostics
                    .push("no handler analysis was produced for this handler".to_owned()),
            }
        }
        status = RecoveryStatus::PartiallyRecovered;
    }
    let confidence = match status {
        RecoveryStatus::Recovered => 100,
        RecoveryStatus::PartiallyRecovered => 70,
        _ => 0,
    };
    if let Some(spec) = &mut decode_spec {
        spec.confidence = spec.confidence.min(confidence);
    }
    let table_dispatch = match dispatch_analysis.candidates.as_slice() {
        [candidate] => candidate.table_register.map(|register| {
            let mut factory = InstructionInfoFactory::new();
            TableDispatchFacts {
                register,
                preserved: !trace
                    .instructions()
                    .any(|decoded| writes_register(&mut factory, &decoded.instruction, register)),
            }
        }),
        _ => None,
    };
    Ok(HandlerCodecRecoveryReport {
        schema_version: 12,
        entry,
        status,
        trace_fragments: trace.fragments.len(),
        decoded_instructions: trace.decoded_instructions,
        trace_stop: trace.stop,
        slice,
        dispatch_analysis,
        operand_analysis,
        dispatch,
        operand,
        effects,
        handler_analysis,
        value_flow,
        native_call,
        table_checksum,
        vm_exit,
        semantic_metadata,
        boundary_spec,
        decode_spec,
        table_dispatch,
        confidence,
        conditional_arms,
        diagnostics,
    })
}

fn profile_role_candidate_is_viable(recovery: &HandlerCodecRecoveryReport) -> bool {
    let codecs_complete = codec_recovery_status(
        recovery.dispatch_analysis.candidates.len(),
        recovery.operand_analysis.candidates.len(),
        recovery.operand_analysis.rejected_sources.len(),
    ) == RecoveryStatus::Recovered;
    codecs_complete
        && recovery
            .handler_analysis
            .as_ref()
            .is_some_and(|analysis| analysis.semantic != VmHandlerSemantic::Unknown)
        && recovery
            .value_flow
            .as_ref()
            .is_some_and(|proof| proof.proven)
}

/// Resolves an ambiguous VSP register by demanding that the first handler of
/// the new VM profile has proven semantic effects under exactly one candidate.
/// No candidate is selected merely because it permits bytecode decoding.
///
/// # Errors
///
/// Propagates native trace decoding errors from the first handler.
pub fn resolve_vm_profile_roles(
    pe: &PeImage<'_>,
    first_handler: Rva,
    config: &VmProfileRoleResolutionConfig,
) -> Result<VmProfileRoleResolution, DisasmError> {
    let mut reports = Vec::new();
    let mut viable = Vec::new();
    let mut examined = BTreeSet::new();
    for vsp in config.vsp_candidates.iter().copied() {
        if !examined.insert(vsp) {
            continue;
        }
        let recovery = recover_handler_codecs(
            pe,
            first_handler,
            &HandlerCodecRecoveryConfig {
                roles: config.roles,
                bytecode_direction: config.bytecode_direction,
                effect_roles: Some(HandlerEffectRoles {
                    vsp,
                    context_base: config.context_base,
                }),
                live_out_registers: vec![
                    vsp,
                    config.roles.handler,
                    config.roles.vip,
                    config.roles.rolling_key,
                ],
                live_out_rflags: 0,
                trace_limits: config.trace_limits,
                proof_limits: config.proof_limits,
            },
        )?;
        let is_viable = profile_role_candidate_is_viable(&recovery);
        if is_viable {
            viable.push(vsp);
        }
        reports.push(VmProfileRoleCandidateReport {
            vsp_register: format!("{vsp:?}"),
            viable: is_viable,
            recovery,
        });
    }
    let (status, selected, diagnostics) = match viable.as_slice() {
        [vsp] => (RecoveryStatus::Recovered, Some(*vsp), Vec::new()),
        [] => (
            RecoveryStatus::Failed,
            None,
            vec!["no VSP candidate produced proven first-handler semantics".to_owned()],
        ),
        _ => (
            RecoveryStatus::Ambiguous,
            None,
            vec![format!(
                "{} VSP candidates produced proven first-handler semantics",
                viable.len()
            )],
        ),
    };
    let report = VmProfileRoleResolutionReport {
        schema_version: 1,
        first_handler,
        status,
        selected_vsp_register: selected.map(|vsp| format!("{vsp:?}")),
        candidates: reports,
        diagnostics,
    };
    let recovered = selected.map(|vsp| ResolvedVmProfileRoles {
        handler_roles: config.roles,
        effect_roles: HandlerEffectRoles {
            vsp,
            context_base: config.context_base,
        },
        bytecode_direction: config.bytecode_direction,
    });
    Ok(VmProfileRoleResolution { report, recovered })
}

fn linear_report(
    instructions: Vec<DecodedVmInstruction>,
    final_state: RelativeDispatchState,
    cumulative_vsp_delta: Option<i64>,
    stop_reason: LinearDecodeStop,
    unresolved_handler: Option<Va>,
    handler_recoveries: BTreeMap<Va, HandlerCodecRecoveryReport>,
) -> LinearHandlerRecoveryReport {
    LinearHandlerRecoveryReport {
        schema_version: 1,
        decode: LinearVmDecodeReport {
            schema_version: 2,
            instructions,
            final_state,
            cumulative_vsp_delta,
            stop_reason,
            unresolved_handler,
        },
        handler_recoveries,
    }
}

/// Recovers each native handler on demand and decodes a bounded straight-line
/// VM stream without an externally authored handler table.
///
/// Repeated complete decoder states terminate exploration. A handler whose
/// codecs or semantic effects remain unresolved is retained in the report and
/// produces `MissingHandlerSpec`; the decoder never invents an operation.
///
/// # Errors
///
/// Returns structured native-disassembly, address, or bytecode errors.
pub fn recover_and_decode_linear_vm_stream(
    pe: &PeImage<'_>,
    initial_state: RelativeDispatchState,
    config: &HandlerCodecRecoveryConfig,
    max_instructions: usize,
) -> Result<LinearHandlerRecoveryReport, LinearHandlerRecoveryError> {
    recover_and_decode_linear_vm_stream_with_table(
        pe,
        initial_state,
        config,
        max_instructions,
        None,
    )
}

/// Binds the bootstrap-proven table anchor into a table-indexed spec that has no
/// anchor of its own. The handler must read its table from the same register the
/// bootstrap anchored and never write it, otherwise the spec is refused.
fn bind_table_base(
    mut spec: VmHandlerDecodeSpec,
    facts: Option<TableDispatchFacts>,
    global: Option<GlobalTableBase>,
) -> Result<VmHandlerDecodeSpec, String> {
    let Some(global) = global else {
        return Ok(spec);
    };
    let Some(table) = spec.dispatch.table.as_mut() else {
        return Ok(spec);
    };
    if table.table_base.is_some() {
        return Ok(spec);
    }
    match facts {
        Some(facts) if facts.register == global.register && facts.preserved => {
            table.table_base = Some(global.base);
            Ok(spec)
        }
        Some(facts) if facts.register != global.register => Err(format!(
            "handler dispatches through table register {:?}, bootstrap anchored {:?}",
            facts.register, global.register
        )),
        Some(_) => Err("handler writes the dispatch table register".to_owned()),
        None => Err("handler table register is not recovered".to_owned()),
    }
}

/// Like [`recover_and_decode_linear_vm_stream`], threading the bootstrap-proven
/// table anchor into every table-indexed handler that lacks its own. With
/// `global_table` set, a table-indexed handler whose table register cannot be
/// proven equal to the anchor and unmodified is refused (`MissingHandlerSpec`).
///
/// # Errors
///
/// Returns structured native-disassembly, address, or bytecode errors.
pub fn recover_and_decode_linear_vm_stream_with_table(
    pe: &PeImage<'_>,
    initial_state: RelativeDispatchState,
    config: &HandlerCodecRecoveryConfig,
    max_instructions: usize,
    global_table: Option<GlobalTableBase>,
) -> Result<LinearHandlerRecoveryReport, LinearHandlerRecoveryError> {
    recover_and_decode_linear_vm_stream_cached(
        pe,
        initial_state,
        config,
        max_instructions,
        global_table,
        &mut LinearDecodeCache::default(),
        None,
    )
}

/// Handler recoveries shared across the blocks of one function, so each native
/// handler is analyzed once. A handler recovered by an earlier call is absent
/// from later reports' `handler_recoveries`; look it up in `recoveries`.
#[derive(Clone, Debug, Default)]
pub struct LinearDecodeCache {
    specs: BTreeMap<Va, VmHandlerDecodeSpec>,
    /// Handlers without a decode spec, mapped to whether they are a proven boundary.
    unspecced: BTreeMap<Va, bool>,
    pub recoveries: BTreeMap<Va, HandlerCodecRecoveryReport>,
}

/// Like [`recover_and_decode_linear_vm_stream_with_table`], reusing handler
/// recoveries from `cache` and adding newly recovered ones to it.
///
/// # Errors
///
/// Returns structured native-disassembly, address, or bytecode errors.
#[allow(clippy::too_many_lines)]
pub fn recover_and_decode_linear_vm_stream_cached(
    pe: &PeImage<'_>,
    initial_state: RelativeDispatchState,
    config: &HandlerCodecRecoveryConfig,
    max_instructions: usize,
    global_table: Option<GlobalTableBase>,
    cache: &mut LinearDecodeCache,
    deadline: Option<std::time::Instant>,
) -> Result<LinearHandlerRecoveryReport, LinearHandlerRecoveryError> {
    let mut instructions = Vec::new();
    let mut seen = BTreeSet::new();
    let mut state = initial_state;
    let mut cumulative_vsp_delta = Some(0_i64);
    let mut handler_recoveries = BTreeMap::new();
    // Protector bytecode is data the interpreter reads, not code it executes, so
    // VMProtect keeps it in an initialized data section (`.vmp0`, or standard
    // sections such as `.pdata`/`.idata` after relayout) distinct from the
    // executable section holding the native handlers. Containment to that origin
    // section is what catches drift; the only requirement on the origin is that
    // it is a real, file-backed (initialized) section so the bytes provably
    // exist. A VIP that lands in no section, or in a pure zero-fill (.bss) range,
    // has a wrong seed or decode offset and is refused.
    let bytecode_origin_section = pe
        .optional
        .image_base
        .checked_rva_of(initial_state.vip)
        .and_then(|rva| {
            pe.sections
                .iter()
                .find(|section| {
                    section.contains_mapped_rva(rva)
                        && section_can_hold_bytecode(section.characteristics)
                })
                .map(|section| section.index)
        });

    for _ in 0..max_instructions {
        if deadline.is_some_and(|at| std::time::Instant::now() >= at) {
            return Ok(linear_report(
                instructions,
                state,
                cumulative_vsp_delta,
                LinearDecodeStop::Deadline,
                None,
                handler_recoveries,
            ));
        }
        if !seen.insert(state) {
            return Ok(linear_report(
                instructions,
                state,
                cumulative_vsp_delta,
                LinearDecodeStop::RepeatedState,
                None,
                handler_recoveries,
            ));
        }
        // Protector bytecode stays inside the single initialized section that
        // holds the entry stream. A VIP that starts in no such section, or leaves
        // its origin section, means the decoder state has drifted, so the stream
        // is refused instead of being reported as a decoded program.
        if bytecode_origin_section.is_none() {
            return Ok(linear_report(
                Vec::new(),
                state,
                cumulative_vsp_delta,
                LinearDecodeStop::BytecodeSectionEscape,
                None,
                handler_recoveries,
            ));
        }
        if let Some(origin) = bytecode_origin_section {
            let escaped = pe
                .optional
                .image_base
                .checked_rva_of(state.vip)
                .is_none_or(|rva| {
                    !pe.sections
                        .iter()
                        .any(|section| section.index == origin && section.contains_mapped_rva(rva))
                });
            if escaped {
                return Ok(linear_report(
                    instructions,
                    state,
                    cumulative_vsp_delta,
                    LinearDecodeStop::BytecodeSectionEscape,
                    None,
                    handler_recoveries,
                ));
            }
        }
        let spec = if let Some(spec) = cache.specs.get(&state.handler) {
            spec.clone()
        } else if let Some(&control_boundary) = cache.unspecced.get(&state.handler) {
            return Ok(linear_report(
                instructions,
                state,
                cumulative_vsp_delta,
                if control_boundary {
                    LinearDecodeStop::ControlFlowBoundary
                } else {
                    LinearDecodeStop::MissingHandlerSpec
                },
                (!control_boundary).then_some(state.handler),
                handler_recoveries,
            ));
        } else {
            let Some(handler_rva) = pe.optional.image_base.checked_rva_of(state.handler) else {
                let partial = linear_report(
                    instructions,
                    state,
                    cumulative_vsp_delta,
                    LinearDecodeStop::InvalidHandlerAddress,
                    Some(state.handler),
                    handler_recoveries,
                );
                return Err(LinearHandlerRecoveryError::HandlerOutsideImage {
                    handler: state.handler,
                    partial: Box::new(partial),
                });
            };
            let recovery_at = std::time::Instant::now();
            let mut recovery = match recover_handler_codecs(pe, handler_rva, config) {
                Ok(recovery) => recovery,
                Err(source) => {
                    let partial = linear_report(
                        instructions,
                        state,
                        cumulative_vsp_delta,
                        LinearDecodeStop::NativeHandlerError,
                        Some(state.handler),
                        handler_recoveries,
                    );
                    return Err(LinearHandlerRecoveryError::NativeHandler {
                        handler: state.handler,
                        source,
                        partial: Box::new(partial),
                    });
                }
            };
            if let Some(boundary) = recovery.boundary_spec.as_mut()
                && let Some(table) = boundary.codec.dispatch.table.as_mut()
                && table.table_base.is_none()
                && let Some(global) = global_table
            {
                if recovery
                    .table_dispatch
                    .is_some_and(|facts| facts.register == global.register)
                {
                    table.table_base = Some(global.base);
                } else {
                    recovery.boundary_spec = None;
                    recovery.diagnostics.push(
                        "native-call table register does not match the bootstrap anchor".to_owned(),
                    );
                }
            }
            let spec = match recovery.decode_spec.clone() {
                Some(spec) => match bind_table_base(spec, recovery.table_dispatch, global_table) {
                    Ok(spec) => Some(spec),
                    Err(reason) => {
                        recovery.diagnostics.push(format!(
                            "table base cannot be bound from the bootstrap anchor: {reason}"
                        ));
                        None
                    }
                },
                None => None,
            };
            let codecs_complete = codec_recovery_status(
                recovery.dispatch_analysis.candidates.len(),
                recovery.operand_analysis.candidates.len(),
                recovery.operand_analysis.rejected_sources.len(),
            ) == RecoveryStatus::Recovered;
            let semantic = recovery
                .handler_analysis
                .as_ref()
                .map(|analysis| analysis.semantic);
            let boundary_transport_proven = match semantic {
                Some(VmHandlerSemantic::VmExit) => recovery
                    .vm_exit
                    .as_ref()
                    .is_some_and(|report| report.status == RecoveryStatus::Recovered),
                Some(VmHandlerSemantic::NativeCall) => {
                    codecs_complete && recovery.boundary_spec.is_some()
                }
                Some(_) => codecs_complete,
                None => false,
            };
            let control_boundary = boundary_transport_proven
                && recovery
                    .value_flow
                    .as_ref()
                    .is_some_and(|proof| proof.proven)
                && recovery
                    .handler_analysis
                    .as_ref()
                    .is_some_and(|analysis| analysis.semantic.ends_linear_block());
            crate::cfg::note_decode_slow("recover_handler_codecs", recovery_at);
            cache.recoveries.insert(state.handler, recovery.clone());
            handler_recoveries.insert(state.handler, recovery);
            let Some(spec) = spec else {
                if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
                    let r = &handler_recoveries[&state.handler];
                    eprintln!(
                        "[walk] NO SPEC handler={:#x} status={:?} disp_cands={} op_cands={} op_rej={} sem={:?}",
                        state.handler.0, r.status,
                        r.dispatch_analysis.candidates.len(),
                        r.operand_analysis.candidates.len(),
                        r.operand_analysis.rejected_sources.len(),
                        r.handler_analysis.as_ref().map(|a| a.semantic),
                    );
                    for d in r.dispatch_analysis.rejected_sources.iter().take(6) {
                        eprintln!("    [disp-rej] {d:?}");
                    }
                    eprintln!("    [stop] {:?}", r.trace_stop);
                    if let Ok(hr) = u32::try_from(state.handler.0.wrapping_sub(pe.optional.image_base.0)) {
                        let mut rva = Rva(hr);
                        for _ in 0..40 {
                            let Ok(di) = vmpx_disasm::decode_one(pe, rva) else { break };
                            eprintln!("    [h] {:#x}: {}", di.va.0, di.instruction);
                            let fc = di.instruction.flow_control();
                            if matches!(fc, iced_x86::FlowControl::Return
                                | iced_x86::FlowControl::IndirectBranch
                                | iced_x86::FlowControl::UnconditionalBranch) {
                                break;
                            }
                            rva = Rva(rva.0 + di.instruction.len() as u32);
                        }
                    }
                }
                cache.unspecced.insert(state.handler, control_boundary);
                return Ok(linear_report(
                    instructions,
                    state,
                    cumulative_vsp_delta,
                    if control_boundary {
                        LinearDecodeStop::ControlFlowBoundary
                    } else {
                        LinearDecodeStop::MissingHandlerSpec
                    },
                    (!control_boundary).then_some(state.handler),
                    handler_recoveries,
                ));
            };
            cache.specs.insert(state.handler, spec.clone());
            spec
        };
        if std::env::var_os("VMPX_DIAG_BOOTSTRAP").is_some() {
            let d = &spec.dispatch.displacement;
            eprintln!(
                "[walk] handler={:#x} vip={:#x} key={:#x} disp_w={:?} inkey={:?} tf={:?} upd={:?} abs={:?} tbl={}",
                state.handler.0, state.vip.0, state.rolling_key, d.width,
                d.input_key_operation,
                d.transforms.transforms.iter().map(|t| (t.op, t.operand)).collect::<Vec<_>>(),
                d.update_key_operation, spec.dispatch.absolute_base, spec.dispatch.table.is_some(),
            );
        }
        let instruction = match spec.decode_direction(pe, state, config.bytecode_direction) {
            Ok(instruction) => instruction,
            Err(source) => {
                let partial = linear_report(
                    instructions,
                    state,
                    cumulative_vsp_delta,
                    LinearDecodeStop::BytecodeError,
                    Some(state.handler),
                    handler_recoveries,
                );
                return Err(LinearHandlerRecoveryError::Bytecode {
                    handler: state.handler,
                    source,
                    partial: Box::new(partial),
                });
            }
        };
        cumulative_vsp_delta = match (cumulative_vsp_delta, instruction.vsp_delta) {
            (Some(current), Some(delta)) => {
                if let Some(next) = current.checked_add(i64::from(delta)) {
                    Some(next)
                } else {
                    let source = BytecodeDecodeError::Address {
                        va: state.vip,
                        message: "cumulative VSP delta overflows".to_owned(),
                    };
                    let partial = linear_report(
                        instructions,
                        state,
                        cumulative_vsp_delta,
                        LinearDecodeStop::BytecodeError,
                        Some(state.handler),
                        handler_recoveries,
                    );
                    return Err(LinearHandlerRecoveryError::Bytecode {
                        handler: state.handler,
                        source,
                        partial: Box::new(partial),
                    });
                }
            }
            _ => None,
        };
        state = instruction.state_after;
        instructions.push(instruction);
    }

    Ok(linear_report(
        instructions,
        state,
        cumulative_vsp_delta,
        LinearDecodeStop::InstructionLimit,
        None,
        handler_recoveries,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytecode_origin_accepts_initialized_sections_and_rejects_bss() {
        const EXEC_READ_CODE: u32 = 0x6000_0020; // .text / .vmp2 / .vmp3
        const INIT_READ_DATA: u32 = 0x4000_0040; // .vmp0 / .pdata / .idata
        const UNINIT_DATA: u32 = 0x0000_0080; // .bss (pure zero-fill)
        const UNINIT_PLUS_READ: u32 = 0xC000_0080; // uninitialized but readable
        // Protector bytecode lives in initialized sections, executable or not.
        assert!(section_can_hold_bytecode(EXEC_READ_CODE));
        assert!(section_can_hold_bytecode(INIT_READ_DATA));
        // A zero-fill (uninitialized) section cannot back bytecode: fail closed.
        assert!(!section_can_hold_bytecode(UNINIT_DATA));
        assert!(!section_can_hold_bytecode(UNINIT_PLUS_READ));
    }

    #[test]
    fn ambiguous_or_rejected_operands_are_not_executable_statuses() {
        assert_eq!(codec_recovery_status(1, 2, 0), RecoveryStatus::Ambiguous);
        assert_eq!(
            codec_recovery_status(1, 1, 1),
            RecoveryStatus::PartiallyRecovered
        );
        assert_eq!(codec_recovery_status(1, 0, 0), RecoveryStatus::Recovered);
        assert_eq!(codec_recovery_status(0, 0, 0), RecoveryStatus::Failed);
        assert_eq!(codec_recovery_status(2, 0, 0), RecoveryStatus::Ambiguous);
    }
}
