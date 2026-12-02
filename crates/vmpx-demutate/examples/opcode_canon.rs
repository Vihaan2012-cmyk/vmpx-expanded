//! TRUE self-VM opcode count via SEMANTIC de-mutation. The 131 observed handler
//! copies are per-handler MUTATED emissions of a small opcode set; surface syntax
//! can't collapse them. This lifts each handler block, DE-MUTATES its VM-stack
//! store values + VSP update (SMT-verified), abstracts the per-handler mutation
//! constants, and canonicalizes on the resulting structure -- so polymorphic
//! copies of one opcode map to one signature. Cross-tabs against the dynamic
//! stack contract (dvsp,reads,writes) as an independent check.
//! usage: opcode_canon <image> <opcode_db.json>
use std::collections::BTreeMap;

use vmpx_demutate::pipeline::demutate;
use vmpx_mutation::{CfgOptions, ProblemClass, recover_native_cfg_pe_with};
use vmpx_tournament::Elo;
use vmpx_vm::{Expr, ExprKind};
use vmpx_pe::{PeImage, Rva};

// Does this subtree read the VM stack (a Load rooted at r9)? Subtrees that do NOT
// are operand-decode (bytecode fetch + key/VIP mixing) or constants -- the part
// that varies per handler but does NOT define the opcode. They collapse to `IMM`.
fn reads_stack(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Load { address } => refs_reg(address, "r9") || reads_stack(address),
        ExprKind::Const { .. } | ExprKind::Register { .. } => false,
        ExprKind::Unary { value, .. } | ExprKind::Extract { value, .. }
        | ExprKind::Resize { value, .. } => reads_stack(value),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            reads_stack(left) || reads_stack(right)
        }
        ExprKind::Intrinsic { arguments, .. } => arguments.iter().any(reads_stack),
    }
}

// Structural fingerprint keyed on the STACK-OPERAND structure. A subtree with no
// stack load is the opcode's immediate/operand (decoded from bytecode) and
// collapses to `IMM`; the kept structure is how the opcode combines stack loads --
// which IS the opcode (push-imm, add, load-indirect, ...). Constants -> `K`,
// commutative operands sorted for reassociation-invariance.
fn fingerprint(e: &Expr, out: &mut String) {
    if !reads_stack(e) {
        out.push_str("IMM");
        return;
    }
    match &e.kind {
        ExprKind::Const { .. } => out.push('K'),
        ExprKind::Register { name } => {
            out.push('@');
            // strip a trailing _in / width suffix noise, keep the base reg id.
            out.push_str(name.split(['_']).next().unwrap_or(name));
        }
        ExprKind::Unary { op, value } => {
            out.push_str(&format!("U{op:?}("));
            fingerprint(value, out);
            out.push(')');
        }
        ExprKind::Binary { op, left, right } => {
            let (mut a, mut b) = (String::new(), String::new());
            fingerprint(left, &mut a);
            fingerprint(right, &mut b);
            // sort operands of commutative ops for reassociation-invariance.
            let commutative = matches!(format!("{op:?}").as_str(), "Add" | "Mul" | "And" | "Or" | "Xor");
            if commutative && a > b {
                std::mem::swap(&mut a, &mut b);
            }
            out.push_str(&format!("B{op:?}({a},{b})"));
        }
        ExprKind::Load { address } => {
            out.push_str("L(");
            fingerprint(address, out);
            out.push(')');
        }
        ExprKind::Intrinsic { name, arguments } => {
            out.push_str(&format!("I{name}("));
            for a in arguments {
                fingerprint(a, out);
                out.push(',');
            }
            out.push(')');
        }
        ExprKind::Extract { value, .. } => {
            out.push_str("X(");
            fingerprint(value, out);
            out.push(')');
        }
        ExprKind::Concat { high, low } => {
            out.push_str("C(");
            fingerprint(high, out);
            out.push(',');
            fingerprint(low, out);
            out.push(')');
        }
        ExprKind::Resize { op, value } => {
            out.push_str(&format!("R{op:?}("));
            fingerprint(value, out);
            out.push(')');
        }
    }
}

fn best_demutate(e: &Expr, elo: &Elo) -> Expr {
    if std::env::var("CANON_FAST").is_ok() {
        return e.clone();
    }
    ProblemClass::RANKED
        .iter()
        .filter_map(|&c| demutate(e, c, elo))
        .min_by_key(|x| x.node_count_bounded(4000))
        .unwrap_or_else(|| e.clone())
}

fn refs_reg(e: &Expr, prefix: &str) -> bool {
    match &e.kind {
        ExprKind::Register { name } => name.starts_with(prefix),
        ExprKind::Unary { value, .. } | ExprKind::Load { address: value, .. }
        | ExprKind::Extract { value, .. } | ExprKind::Resize { value, .. } => refs_reg(value, prefix),
        ExprKind::Binary { left, right, .. } | ExprKind::Concat { high: left, low: right } => {
            refs_reg(left, prefix) || refs_reg(right, prefix)
        }
        ExprKind::Intrinsic { arguments, .. } => arguments.iter().any(|a| refs_reg(a, prefix)),
        ExprKind::Const { .. } => false,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("image");
    let db_txt = std::fs::read_to_string(&a[2]).expect("db");
    let pe = PeImage::parse(&bytes).unwrap();
    let elo = Elo::new();

    // (rva, dynamic-contract) from the json keys (quote-delimited), no json dep.
    let mut entries: Vec<(u64, (i64, i64, i64))> = Vec::new();
    for tok in db_txt.split('"') {
        let Some(hex) = tok.strip_prefix("0x") else { continue };
        if hex.is_empty() || !hex.chars().all(|c| c.is_ascii_hexdigit()) { continue }
        let Ok(rva) = u64::from_str_radix(hex, 16) else { continue };
        if entries.iter().any(|(r, _)| *r == rva) { continue }
        let dv = field(&db_txt, hex, "dvsp");
        let rd = field(&db_txt, hex, "reads");
        let wr = field(&db_txt, hex, "writes");
        entries.push((rva, (dv, rd, wr)));
    }

    let mut classes: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut by_contract: BTreeMap<(i64, i64, i64), Vec<String>> = BTreeMap::new();
    let mut failed = 0;

    // Graceful degradation: a may-alias load yields an honest opaque value instead
    // of refusing the block (readable-decompile tier, not x86-equivalence proof).
    let opts = CfgOptions { opaque_unprovable_load: true, model_xmm: true, model_calls: true, ..CfgOptions::default() };

    for (rva, contract) in &entries {
        // Recover the handler's FULL intra-handler CFG to the `jmp rbx` dispatch --
        // VMProtect peppers handlers with junk direct jumps and opaque-predicate
        // jccs, so a single straight-line block captures only the decode preamble.
        let cfg = match recover_native_cfg_pe_with(&pe, Rva(*rva as u32), opts) {
            Ok(c) => c,
            Err(_) => { failed += 1; continue; }
        };
        // The opcode's observable effect = its stores into the VM stack across ALL
        // blocks. De-mutate each stored value, abstract the per-handler mutation
        // constants, canonicalize as a sorted multiset (reassociation-invariant).
        let mut parts: Vec<String> = Vec::new();
        let mut any_store = false;
        for b in cfg.blocks.values() {
            let Some(sem) = &b.semantics else { continue };
            for w in &sem.writes {
                // The VM-stack push/pop writes are exactly the stores through the
                // persistent VSP register (r9): VMProtect keeps VSP in r9 across the
                // whole (heavily mutated, ~80-block) handler, while scratch spills
                // use rsp and other regs. Restricting to r9-rooted stores isolates
                // the opcode's real stack effect from the mutation noise.
                let addr = &w.address;
                let vm_stack = refs_reg(addr, "r9") && !refs_reg(addr, "rsp");
                if vm_stack {
                    any_store = true;
                    let v = best_demutate(&w.value, &elo);
                    let mut f = String::new();
                    fingerprint(&v, &mut f);
                    parts.push(format!("st{:?}={}", w.width, f));
                }
            }
        }
        if std::env::var("CANON_PROBE").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) == Some(*rva) {
            eprintln!("PROBE {:#x}: {} blocks", rva, cfg.blocks.len());
            for (ba, b) in &cfg.blocks {
                let nst = b.semantics.as_ref().map_or(0, |s| s.writes.len());
                eprintln!("  block {:#x} term={:?} stores={}", ba, b.terminator, nst);
                if let Some(s) = &b.semantics {
                    for w in &s.writes {
                        let mut f = String::new(); fingerprint(&w.address, &mut f);
                        eprintln!("      store{:?} @ {}", w.width, f);
                    }
                }
            }
        }
        parts.sort();
        parts.dedup();
        let sig = if parts.is_empty() { "<no-stack-effect>".to_string() } else { parts.join("|") };
        if std::env::var("CANON_DUMP").is_ok() {
            eprintln!("H {:#x} blocks={} store={} sig={}", rva, cfg.blocks.len(), any_store, sig);
        }
        classes.entry(sig.clone()).or_default().push(*rva);
        by_contract.entry(*contract).or_default().push(sig);
    }

    println!("handlers lifted: {} ({} failed)", entries.len() - failed, failed);
    println!("TRUE distinct opcodes (de-mutated, constant-abstracted): {}\n", classes.len());
    let mut by_size: Vec<_> = classes.iter().collect();
    by_size.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (sig, members) in by_size.iter().take(40) {
        let s: String = sig.chars().take(90).collect();
        println!("[{:2} copies] {}", members.len(), s);
    }
    // independent cross-check: do same dynamic-contract handlers share a signature?
    let mut consistent = 0;
    let mut split = 0;
    for sigs in by_contract.values() {
        let uniq: std::collections::BTreeSet<_> = sigs.iter().collect();
        if uniq.len() == 1 { consistent += 1; } else { split += 1; }
    }
    println!(
        "\ncross-check vs dynamic contract: {consistent} contracts map to ONE de-mutated signature, {split} split"
    );
}

// crude value-after-key scan in the flat json for this rva's object.
fn field(txt: &str, hex: &str, key: &str) -> i64 {
    let anchor = format!("0x{hex}");
    let Some(start) = txt.find(&anchor) else { return 0 };
    let window = &txt[start..(start + 400).min(txt.len())];
    let Some(k) = window.find(&format!("\"{key}\"")) else { return 0 };
    let rest = &window[k + key.len() + 2..];
    let digits: String = rest
        .chars()
        .skip_while(|c| !c.is_ascii_digit() && *c != '-')
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().unwrap_or(0)
}
