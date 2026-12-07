//! Assemble a minimal VmCfg by hand and lift it to native via the existing
//! `lift_decoded_cfg` back-end -- the exact plumbing the Oreans devirt assembly
//! layer will use (classified handlers -> DecodedVmInstruction -> VmBasicBlock ->
//! VmCfg -> lift). This demo lifts a one-block program (push a constant, VM-exit)
//! to confirm the back-end drives from outside the crate's tests.
use std::collections::{BTreeMap, BTreeSet};

use vmpx_pe::{Rva, Va};
use vmpx_recompile::CodeAddress;
use vmpx_vm::{
    BitWidth, BlockExit, DecodedVmInstruction, EffectKnowledge, NativeCallSelectorOutcome,
    NativeFrameSource, RecoveryStatus, RelativeDispatchState, SymbolicExecutionLimits, VmBasicBlock,
    VmCfg, VmCfgLimits, VmExitReport, VmExitRestoreSlot, VmHandlerSemantic, X64NativeRegister,
};
use vmpx_vmlift::{DecodedCfgInput, lift_decoded_cfg};

const EXIT_HANDLER: Va = Va(0xE0);
const ADDRESS: u64 = 0x1_8000_0000;

fn state(vip: u64, handler: Va) -> RelativeDispatchState {
    RelativeDispatchState { vip: Va(vip), rolling_key: 0, handler }
}

fn ins(semantic: VmHandlerSemantic, operand: Option<u64>, vsp_delta: i32) -> DecodedVmInstruction {
    DecodedVmInstruction {
        state_before: state(0x10, Va(0x20)),
        encoded_bytes: Vec::new(),
        semantic,
        semantic_metadata: None,
        input_width: None,
        operation_width: Some(BitWidth::W64),
        resize: None,
        operand,
        vsp_delta: Some(vsp_delta),
        flags_effect: EffectKnowledge::Preserved,
        confidence: 100,
        state_after: state(0x14, Va(0x30)),
    }
}

fn block(
    key: u64,
    address: Option<u64>,
    mut instructions: Vec<DecodedVmInstruction>,
    exit: BlockExit,
) -> (Va, VmBasicBlock) {
    let last_handler = if exit == BlockExit::VmExit { EXIT_HANDLER } else { Va(0x30) };
    if let Some(last) = instructions.last_mut() {
        last.state_after = state(0x14, last_handler);
    }
    (
        Va(key),
        VmBasicBlock {
            start: state(key, EXIT_HANDLER),
            address: address.map(Va),
            instructions,
            exit,
            boundary_handler: None,
            native_call: None,
            vm_exit: None,
        },
    )
}

fn frame() -> Vec<NativeFrameSource> {
    let mut cells = vec![
        NativeFrameSource::Register { register: X64NativeRegister::Rdx },
        NativeFrameSource::Register { register: X64NativeRegister::Rcx },
    ];
    cells.extend(
        X64NativeRegister::ALL[1..]
            .iter()
            .map(|register| NativeFrameSource::Register { register: *register }),
    );
    cells.push(NativeFrameSource::Rflags);
    cells
}

fn exits() -> BTreeMap<Va, VmExitReport> {
    let report = VmExitReport {
        schema_version: 2,
        entry: Rva(0x1000),
        status: RecoveryStatus::Recovered,
        stack_switch: None,
        restored_registers: Vec::new(),
        restore_slots: X64NativeRegister::ALL
            .into_iter()
            .enumerate()
            .map(|(index, register)| VmExitRestoreSlot {
                register,
                stack_offset: u32::try_from(index).expect("small") * 8,
                pop: Rva(0x1001),
            })
            .collect(),
        flags_restore: Some(Rva(0x1010)),
        flags_stack_offset: Some(120),
        native_return: Some(Rva(0x1011)),
        return_stack_offset: Some(128),
        frame_size: Some(136),
        confidence: 100,
        evidence: Vec::new(),
        diagnostics: Vec::new(),
    };
    BTreeMap::from([(EXIT_HANDLER, report)])
}

fn main() {
    use VmHandlerSemantic as S;
    let blocks = vec![block(
        0xA0,
        Some(0x900),
        vec![ins(S::ConstantPush, Some(0xCAFE_BABE), -8)],
        BlockExit::VmExit,
    )];
    let cfg = VmCfg {
        entry: Va(0xA0),
        blocks: blocks.into_iter().collect(),
        edges: Vec::new(),
        stalls: Vec::new(),
        discharge_refusal: None,
        limit_hit: None,
        visits: 0,
        frame_cells_known: 17,
        frame_note: None,
        assumptions: BTreeSet::new(),
        nested_entry_stubs: BTreeMap::new(),
    };
    let frame = frame();
    let exits = exits();
    let calls: BTreeMap<Va, NativeCallSelectorOutcome> = BTreeMap::new();
    let input = DecodedCfgInput {
        cfg: &cfg,
        frame: &frame,
        top_offset: 0,
        image_base: 0,
        exits: &exits,
        native_calls: &calls,
        memory: None,
        limits: SymbolicExecutionLimits::default(),
        target_limits: VmCfgLimits::default(),
        max_expanded_blocks: 64,
    };
    match lift_decoded_cfg(&input, CodeAddress(ADDRESS)) {
        Ok(lifted) => {
            println!(
                "LIFT OK: {} bytes, {} blocks, {} exit paths, {} loops, {} conditional branches",
                lifted.replacement.compiled.bytes.len(),
                lifted.blocks.len(),
                lifted.exit_paths,
                lifted.loops,
                lifted.conditional_branches
            );
            let d = iced_x86::Decoder::with_ip(
                64,
                &lifted.replacement.compiled.bytes,
                ADDRESS,
                iced_x86::DecoderOptions::NONE,
            );
            let mnems: Vec<String> =
                d.into_iter().take(40).map(|i| format!("{:?}", i.mnemonic())).collect();
            println!("  native mnemonics: {}", mnems.join(" "));
        }
        Err(e) => println!("LIFT FAILED: {e:?}"),
    }
}
