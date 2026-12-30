//! Generic handler lift (the composed-transform producer).
//!
//! Symbolically composes an UNRECOGNIZED VM handler's own native body into its
//! net VM stack/context writes plus net VSP delta, as a
//! [`vmpx_vm::ComposedTransformMetadata`] the symbolic executor and the
//! translator apply in place of a hardcoded `VmHandlerSemantic`. Installed into
//! `vmpx-vm` through the composed-transform provider hook (which lives there to
//! break the dependency cycle: the native-lift algebra is in this crate).
//!
//! The composition mirrors the `handlerbody` example: lift each straight-line
//! native block to [`vmpx_disasm::BlockSemantics`], forward register inputs and
//! stores through an ordered memory log, and fold read-only image-backed loads.
//!
//! UNPROVEN: it follows the handler's conditional fallthrough and assumes the
//! handler's VM-stack writes do not alias external memory. Gated on the
//! multi-stage opt-in by the consumer; surfaced at low confidence; never fed
//! into a proof.

use std::collections::BTreeMap;

use iced_x86::{FlowControl, Register};
use vmpx_disasm::{
    BlockSemantics, DirectJumpTraceLimits, Flag, FlagState, Gpr, trace_direct_jump_fragments,
};
use vmpx_pe::{ImageBase, PeImage, Rva, Va};
use vmpx_vm::{BitWidth, ComposedTransformMetadata, ComposedWrite, Expr, ExprKind};

use crate::lift_native_block;

/// Max native instructions composed before giving up (a handler body is small).
const MAX_INSNS: usize = 512;

struct Img<'a> {
    data: &'a [u8],
    base: ImageBase,
}

impl Img<'_> {
    fn read(&self, va: u64, bits: u32) -> Option<u64> {
        let rva = self.base.checked_rva_of(Va(va))?;
        let off = rva.0 as usize;
        let wb = (bits / 8) as usize;
        if wb == 0 || off.checked_add(wb)? > self.data.len() {
            return None;
        }
        let mut v = 0u64;
        for i in 0..wb {
            v |= u64::from(self.data[off + i]) << (8 * i);
        }
        Some(v)
    }
}

/// Rewrite `Load` leaves against the ordered store log (most-recent same
/// address+width wins), then fold any still-constant read-only image load.
fn forward(e: &Expr, mem: &[(Expr, Expr, u32)], img: &Img) -> Expr {
    let rebuilt = match &e.kind {
        ExprKind::Const { .. } | ExprKind::Register { .. } => e.clone(),
        ExprKind::Load { address } => {
            let a = forward(address, mem, img).simplify();
            let w = e.width.bits();
            for (saddr, sval, sw) in mem.iter().rev() {
                if *sw == w && *saddr == a {
                    return sval.clone();
                }
            }
            if let ExprKind::Const { value } = &a.kind
                && let Some(v) = img.read(*value, w)
            {
                return Expr::constant(e.width, v);
            }
            Expr::load(e.width, a)
        }
        ExprKind::Unary { op, value } => Expr::unary(*op, forward(value, mem, img)),
        ExprKind::Binary { op, left, right } => {
            Expr::binary(*op, forward(left, mem, img), forward(right, mem, img))
                .unwrap_or_else(|_| e.clone())
        }
        ExprKind::Extract { value, lsb } => {
            Expr::extract(e.width, *lsb, forward(value, mem, img)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Concat { high, low } => {
            Expr::concat(forward(high, mem, img), forward(low, mem, img)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Resize { op, value } => {
            Expr::resize(*op, e.width, forward(value, mem, img)).unwrap_or_else(|_| e.clone())
        }
        ExprKind::Intrinsic { name, arguments } => Expr::intrinsic(
            e.width,
            name.clone(),
            arguments.iter().map(|a| forward(a, mem, img)).collect(),
        ),
    };
    rebuilt.simplify()
}

fn subst(e: &Expr, repl: &BTreeMap<String, Expr>) -> Expr {
    e.substitute(repl).unwrap_or_else(|_| e.clone())
}

/// Map an iced register to its `Gpr`, or `None` for a non-GPR.
fn gpr_of(register: Register) -> Option<Gpr> {
    Some(match register.full_register() {
        Register::RAX => Gpr::Rax,
        Register::RCX => Gpr::Rcx,
        Register::RDX => Gpr::Rdx,
        Register::RBX => Gpr::Rbx,
        Register::RSP => Gpr::Rsp,
        Register::RBP => Gpr::Rbp,
        Register::RSI => Gpr::Rsi,
        Register::RDI => Gpr::Rdi,
        Register::R8 => Gpr::R8,
        Register::R9 => Gpr::R9,
        Register::R10 => Gpr::R10,
        Register::R11 => Gpr::R11,
        Register::R12 => Gpr::R12,
        Register::R13 => Gpr::R13,
        Register::R14 => Gpr::R14,
        Register::R15 => Gpr::R15,
        _ => return None,
    })
}

fn bitwidth_of(bits: u32) -> Option<BitWidth> {
    Some(match bits {
        8 => BitWidth::W8,
        16 => BitWidth::W16,
        32 => BitWidth::W32,
        64 => BitWidth::W64,
        _ => return None,
    })
}

/// Split `reg` or `reg + disp` into the base register name and signed
/// displacement; `None` for any other shape (so a non-affine address is not
/// mistaken for a stack/context slot).
fn split_base_disp(e: &Expr) -> Option<(String, i64)> {
    match &e.simplify().kind {
        ExprKind::Register { name } => Some((name.clone(), 0)),
        ExprKind::Binary {
            op: vmpx_vm::BinaryOp::Add,
            left,
            right,
        } => match (&left.kind, &right.kind) {
            (ExprKind::Register { name }, ExprKind::Const { value })
            | (ExprKind::Const { value }, ExprKind::Register { name }) => {
                Some((name.clone(), *value as i64))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Symbolically compose the handler at `handler_rva` into its net effect, or
/// `None` when any block is unmodeled or no VM stack/context write survives.
#[must_use]
pub fn compose_handler_transform(
    pe: &PeImage<'_>,
    handler_rva: Rva,
    vsp: Register,
    context: Register,
) -> Option<ComposedTransformMetadata> {
    let vsp_gpr = gpr_of(vsp)?;
    let ctx_gpr = gpr_of(context)?;
    let vsp_in = vsp_gpr.input_name();
    let ctx_in = ctx_gpr.input_name();

    let img = Img { data: pe.data(), base: pe.optional.image_base };
    let limits = DirectJumpTraceLimits {
        follow_conditional_fallthrough: true,
        max_conditional_continuations: 64,
        ..DirectJumpTraceLimits::default()
    };
    let trace = trace_direct_jump_fragments(pe, handler_rva, limits).ok()?;

    let mut regs: BTreeMap<Gpr, Expr> =
        Gpr::ALL.iter().map(|&g| (g, Expr::register(BitWidth::W64, &g.input_name()))).collect();
    let mut flags: BTreeMap<Flag, Expr> = BTreeMap::new();
    let mut mem: Vec<(Expr, Expr, u32)> = Vec::new();

    let mut seen = 0usize;
    for ins in trace.instructions() {
        if seen >= MAX_INSNS {
            break;
        }
        seen += 1;
        if ins.instruction.flow_control() != FlowControl::Next {
            // The dispatch tail / terminator: not part of the data effect.
            continue;
        }
        let sem: BlockSemantics<Expr> = lift_native_block(&ins.bytes, u64::from(ins.rva.0)).ok()?;
        let mut repl: BTreeMap<String, Expr> =
            Gpr::ALL.iter().map(|&g| (g.input_name(), regs[&g].clone())).collect();
        for (f, e) in &flags {
            repl.insert(format!("{}_in", f.name()), e.clone());
        }
        let mut next = regs.clone();
        for (g, e) in &sem.regs {
            next.insert(*g, forward(&subst(e, &repl), &mem, &img));
        }
        let mut nflags = flags.clone();
        for (f, st) in &sem.flags {
            match st {
                FlagState::Value(e) => {
                    nflags.insert(*f, forward(&subst(e, &repl), &mem, &img));
                }
                FlagState::Clobbered => {
                    nflags.remove(f);
                }
            }
        }
        for w in &sem.writes {
            let a = forward(&subst(&w.address, &repl), &mem, &img);
            let v = forward(&subst(&w.value, &repl), &mem, &img);
            mem.push((a, v, w.width.bits()));
        }
        regs = next;
        flags = nflags;
    }

    // Net VSP delta: the final VSP register must be `vsp_in + delta`.
    let vsp_final = regs.get(&vsp_gpr)?.simplify();
    let (base, disp) = split_base_disp(&vsp_final)?;
    if base != vsp_in {
        return None;
    }
    let vsp_delta = i32::try_from(disp).ok()?;

    // Normalize the VSP/context base register names to the ones the symbolic
    // executor's composed-value evaluator recognizes (`vsp_initial` / `rbp_in`),
    // so a VM whose roles use other registers still maps its loads correctly.
    let norm: BTreeMap<String, Expr> = [
        (vsp_in.clone(), Expr::register(BitWidth::W64, "vsp_initial")),
        (ctx_in.clone(), Expr::register(BitWidth::W64, "rbp_in")),
    ]
    .into_iter()
    .collect();

    // Net writes: last-write-wins per (address, width).
    let mut net: BTreeMap<(String, u32), (Expr, Expr)> = BTreeMap::new();
    for (a, v, w) in &mem {
        net.insert((format!("{a:?}"), *w), (a.clone(), v.clone()));
    }

    let mut stack_writes: Vec<ComposedWrite> = Vec::new();
    let mut context_writes: Vec<ComposedWrite> = Vec::new();
    for ((_, w), (a, v)) in net {
        let Some((wbase, woff)) = split_base_disp(&a) else { continue };
        let Some(width) = bitwidth_of(w) else { continue };
        let value = subst(&v, &norm);
        let write = ComposedWrite { offset: woff, width, value };
        if wbase == vsp_in {
            stack_writes.push(write);
        } else if wbase == ctx_in {
            context_writes.push(write);
        }
        // Any other base is an external-memory write, not VM-internal state; it
        // is left out of the VM effect (the handler's guest-memory side effect,
        // if any, is not part of the operand-stack transform).
    }

    if stack_writes.is_empty() && context_writes.is_empty() {
        return None;
    }
    if std::env::var_os("VMPX_DIAG_COMPOSED").is_some() {
        eprintln!(
            "[composed] handler={:#x} stack_writes={} ctx_writes={} vsp_delta={vsp_delta}",
            handler_rva.0,
            stack_writes.len(),
            context_writes.len()
        );
    }
    Some(ComposedTransformMetadata { stack_writes, context_writes, vsp_delta })
}

/// Install [`compose_handler_transform`] as `vmpx-vm`'s composed-transform
/// provider, so an unrecognized handler is lifted generically during CFG
/// recovery. Idempotent (the top-level binary installs once at startup).
pub fn install_composed_transform_provider() {
    vmpx_vm::set_composed_transform_provider(Box::new(compose_handler_transform));
}
