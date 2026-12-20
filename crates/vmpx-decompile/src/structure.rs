//! Control-flow structuring: dominator-based natural loops + post-dominator
//! merge points. Anything it cannot prove is reported as `Err`, and the caller
//! falls back to the flat labelled-goto form for the whole function.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::ir::{Cond, NodeId, Term};
use crate::opt::{LBlock, Stmt};

struct LoopCtx {
    header: NodeId,
    exit: Option<NodeId>,
    body: BTreeSet<NodeId>,
    /// The loop has several exit edges and `exit` is their common post-dominator;
    /// blocks on the exit regions between the body and that point are emitted
    /// inline rather than refused as an out-of-loop jump.
    multi_exit: bool,
}

pub struct Structurer<'a> {
    blocks: &'a BTreeMap<NodeId, LBlock>,
    entry: NodeId,
    dom: BTreeMap<NodeId, BTreeSet<NodeId>>,
    headers: BTreeMap<NodeId, BTreeSet<NodeId>>,
    done: HashSet<NodeId>,
    entered: HashSet<NodeId>,
    /// Blocks currently on the emission call-stack. A target that lands back on
    /// one is a cycle not reducible to a loop (irreducible) -- goto fallback.
    on_path: HashSet<NodeId>,
    /// Remaining tail-duplications. A block reached a second time off the current
    /// path (a DAG reconvergence that is not the structured merge) is re-emitted
    /// into this path instead of forcing a goto; the budget bounds code growth.
    dup_budget: usize,
    loops: Vec<LoopCtx>,
    start: std::time::Instant,
}

fn succs(b: &LBlock) -> Vec<NodeId> {
    match &b.term {
        Term::Goto(t) => vec![*t],
        Term::Branch { then, els, .. } => {
            if then == els {
                vec![*then]
            } else {
                vec![*then, *els]
            }
        }
        Term::Return(_) => vec![],
    }
}

impl<'a> Structurer<'a> {
    pub fn new(blocks: &'a BTreeMap<NodeId, LBlock>, entry: NodeId) -> Self {
        let ids: Vec<NodeId> = blocks.keys().copied().collect();
        let all: BTreeSet<NodeId> = ids.iter().copied().collect();
        let mut preds: BTreeMap<NodeId, Vec<NodeId>> = ids.iter().map(|i| (*i, vec![])).collect();
        for (id, b) in blocks {
            for s in succs(b) {
                preds.entry(s).or_default().push(*id);
            }
        }
        let mut dom: BTreeMap<NodeId, BTreeSet<NodeId>> =
            ids.iter().map(|i| (*i, all.clone())).collect();
        dom.insert(entry, BTreeSet::from([entry]));
        loop {
            let mut changed = false;
            for id in &ids {
                if *id == entry {
                    continue;
                }
                let mut it = preds[id].iter().map(|p| dom[p].clone());
                let mut new = it.next().unwrap_or_default();
                for s in it {
                    new = new.intersection(&s).copied().collect();
                }
                new.insert(*id);
                if new != dom[id] {
                    dom.insert(*id, new);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // natural loops: back edge u -> h where h dominates u
        let mut headers: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
        for (u, b) in blocks {
            for h in succs(b) {
                if dom[u].contains(&h) {
                    let body = headers.entry(h).or_insert_with(|| BTreeSet::from([h]));
                    let mut stack = vec![*u];
                    while let Some(x) = stack.pop() {
                        if body.insert(x) {
                            stack.extend(preds[&x].iter().copied());
                        }
                    }
                }
            }
        }
        Self {
            blocks,
            entry,
            dom,
            headers,
            done: HashSet::new(),
            entered: HashSet::new(),
            on_path: HashSet::new(),
            dup_budget: 512,
            loops: Vec::new(),
            start: std::time::Instant::now(),
        }
    }

    pub fn run(mut self) -> Result<Vec<Stmt>, String> {
        let out = self.chain(self.entry, None)?;
        let reachable = self.reachable();
        if let Some(missed) = reachable.iter().find(|n| !self.done.contains(n)) {
            return Err(format!(
                "block {missed:#x} was not placed by the structurer"
            ));
        }
        let _ = &self.dom;
        Ok(simplify(out))
    }

    fn reachable(&self) -> BTreeSet<NodeId> {
        let mut seen = BTreeSet::new();
        let mut st = vec![self.entry];
        while let Some(n) = st.pop() {
            if seen.insert(n) {
                st.extend(succs(&self.blocks[&n]));
            }
        }
        seen
    }

    /// The single structured exit of a multi-exit loop: the nearest node OUTSIDE
    /// the loop body that post-dominates the header (every path leaving the loop
    /// reconverges there). `None` if the exits never reconverge (all paths return
    /// through different sinks), which the caller treats as unstructurable.
    fn loop_exit_pdom(&self, header: NodeId, body: &BTreeSet<NodeId>) -> Option<NodeId> {
        const EXIT: NodeId = u64::MAX;
        // Region = everything reachable from the header (through and past the loop).
        let mut region: BTreeSet<NodeId> = BTreeSet::new();
        let mut st = vec![header];
        while let Some(x) = st.pop() {
            if region.insert(x) {
                st.extend(succs(&self.blocks[&x]));
            }
        }
        let nodes: Vec<NodeId> = region.iter().copied().collect();
        let succ_of = |x: NodeId| -> Vec<NodeId> {
            let s = succs(&self.blocks[&x]);
            if s.is_empty() { vec![EXIT] } else { s }
        };
        let mut all: BTreeSet<NodeId> = region.clone();
        all.insert(EXIT);
        let mut pdom: BTreeMap<NodeId, BTreeSet<NodeId>> =
            all.iter().map(|x| (*x, all.clone())).collect();
        pdom.insert(EXIT, BTreeSet::from([EXIT]));
        loop {
            if self.start.elapsed().as_secs() >= 12 {
                return None;
            }
            let mut changed = false;
            for x in &nodes {
                let mut it = succ_of(*x).into_iter().map(|s| pdom[&s].clone());
                let mut new = it.next().unwrap_or_default();
                for s in it {
                    new = new.intersection(&s).copied().collect();
                }
                new.insert(*x);
                if new != pdom[x] {
                    pdom.insert(*x, new);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // The immediate post-dominator of the header that lies OUTSIDE the loop
        // body: among the header's strict post-dominators that are not loop-body
        // nodes and not the function exit, the one closest to the header (largest
        // post-dominator set).
        pdom[&header]
            .iter()
            .filter(|p| **p != header && **p != EXIT && !body.contains(p))
            .max_by_key(|p| pdom[p].len())
            .copied()
    }

    /// First node where `then` and `els` re-join, computed on the region graph in
    /// which loop continue/break targets and enclosing merges are sinks.
    fn merge_point(&self, n: NodeId, merge: Option<NodeId>) -> Option<NodeId> {
        let mut sinks: HashSet<NodeId> = HashSet::new();
        if let Some(m) = merge {
            sinks.insert(m);
        }
        for l in &self.loops {
            sinks.insert(l.header);
            if let Some(e) = l.exit {
                sinks.insert(e);
            }
        }
        // Edges INTO a sink go to a pseudo-node (SINK bit set) that leaves the
        // region, so a branch block that is itself a loop header is handled too.
        const EXIT: NodeId = u64::MAX;
        const SINK: NodeId = 1 << 63;
        let redirect = |s: NodeId| -> NodeId { if sinks.contains(&s) { s | SINK } else { s } };
        let mut region: BTreeSet<NodeId> = BTreeSet::new();
        let mut st = vec![n];
        while let Some(x) = st.pop() {
            if !region.insert(x) {
                continue;
            }
            if x & SINK != 0 {
                continue;
            }
            st.extend(succs(&self.blocks[&x]).into_iter().map(redirect));
        }
        let nodes: Vec<NodeId> = region.iter().copied().collect();
        let succ_of = |x: NodeId| -> Vec<NodeId> {
            if x & SINK != 0 {
                return vec![EXIT];
            }
            let s: Vec<NodeId> = succs(&self.blocks[&x]).into_iter().map(redirect).collect();
            if s.is_empty() { vec![EXIT] } else { s }
        };
        let mut all: BTreeSet<NodeId> = nodes.iter().copied().collect();
        all.insert(EXIT);
        let mut pdom: BTreeMap<NodeId, BTreeSet<NodeId>> =
            all.iter().map(|x| (*x, all.clone())).collect();
        pdom.insert(EXIT, BTreeSet::from([EXIT]));
        loop {
            if self.start.elapsed().as_secs() >= 12 {
                return None; // deadline: bail to goto-form rather than hang
            }
            let mut changed = false;
            for x in &nodes {
                let mut it = succ_of(*x).into_iter().map(|s| pdom[&s].clone());
                let mut new = it.next().unwrap_or_default();
                for s in it {
                    new = new.intersection(&s).copied().collect();
                }
                new.insert(*x);
                if new != pdom[x] {
                    pdom.insert(*x, new);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // immediate post-dominator: the strict pdom with the largest pdom set
        pdom[&n]
            .iter()
            .filter(|p| **p != n)
            .max_by_key(|p| pdom[p].len())
            .copied()
            .filter(|p| *p != EXIT)
            .map(|p| p & !SINK)
    }

    fn lower_stmts(&self, id: NodeId) -> Vec<Stmt> {
        self.blocks[&id].stmts.clone()
    }

    /// Structure the path starting at `start`, cleaning up the on-path set this
    /// frame added when it returns (so a sibling arm sees a reconvergence as a
    /// DAG join to duplicate, not as an on-stack cycle).
    fn chain(&mut self, start: NodeId, merge: Option<NodeId>) -> Result<Vec<Stmt>, String> {
        let mut pushed = Vec::new();
        let r = self.chain_inner(start, merge, &mut pushed);
        for n in &pushed {
            self.on_path.remove(n);
        }
        r
    }

    fn chain_inner(
        &mut self,
        start: NodeId,
        merge: Option<NodeId>,
        pushed: &mut Vec<NodeId>,
    ) -> Result<Vec<Stmt>, String> {
        // Budget: pathological control flow can make the recursive structuring
        // (each level recomputing post-dominators) blow up. When the work exceeds
        // this bound, bail to the honest goto-form fallback instead of hanging.
        if self.start.elapsed().as_secs() >= 12 {
            return Err("structuring time budget exceeded".to_owned());
        }
        let mut out = Vec::new();
        let mut n = start;
        loop {
            if Some(n) == merge {
                return Ok(out);
            }
            if let Some(top) = self.loops.last() {
                if n == top.header {
                    out.push(Stmt::Continue);
                    return Ok(out);
                }
                if Some(n) == top.exit {
                    out.push(Stmt::Break);
                    return Ok(out);
                }
                if !top.body.contains(&n) && !top.multi_exit {
                    return Err(format!(
                        "jump from loop to {n:#x}, which is not its single exit"
                    ));
                }
                // A multi-exit loop falls through here for an exit-region block:
                // it is emitted inline below and breaks when it reaches `exit`.
            }
            if self.on_path.contains(&n) {
                return Err(format!("block {n:#x} on a cycle not reducible to a loop"));
            }
            if self.done.contains(&n) {
                // A second arrival off the current path: a DAG reconvergence. Emit
                // the tail again (tail duplication) rather than a goto; the budget
                // bounds code growth and falls back to goto when exhausted.
                if self.dup_budget == 0 {
                    return Err(format!(
                        "block {n:#x} reached twice (duplication budget exhausted)"
                    ));
                }
                self.dup_budget -= 1;
                // If the reconvergence point is itself a loop header, clone the
                // whole loop: reset its body's emission state so the loop machinery
                // re-runs for this copy. Duplicating a loop is sound (each path runs
                // the loop exactly as the CFG would); the budget bounds the growth.
                if let Some(body) = self.headers.get(&n).cloned() {
                    for b in &body {
                        self.done.remove(b);
                        self.entered.remove(b);
                    }
                }
            }
            self.on_path.insert(n);
            pushed.push(n);
            if self.headers.contains_key(&n) && !self.entered.contains(&n) {
                self.entered.insert(n);
                let body_set = self.headers[&n].clone();
                let mut exits: BTreeSet<NodeId> = BTreeSet::new();
                for b in &body_set {
                    for s in succs(&self.blocks[b]) {
                        if !body_set.contains(&s) {
                            exits.insert(s);
                        }
                    }
                }
                if exits.len() > 1 && std::env::var_os("VMPX_DUMP_EXITS").is_some() {
                    for e in &exits {
                        let t = format!("{:?}", self.blocks[e].term);
                        let preds_in_body = body_set
                            .iter()
                            .filter(|b| succs(&self.blocks[b]).contains(e))
                            .count();
                        eprintln!(
                            "[exits {n:#x}] exit {e:#x} stmts={} edges_from_body={preds_in_body} term={}",
                            self.blocks[e].stmts.len(),
                            t.chars().take(60).collect::<String>()
                        );
                    }
                }
                // A single-exit loop uses that exit directly. A multi-exit loop
                // (several edges leaving the body to different targets) is given
                // the loop's common post-dominator as its single structured exit;
                // the small exit-region blocks between the body and that point are
                // emitted inline (tail-duplicated) until they reach it. If the
                // exits never reconverge (all return), there is no post-dominator
                // and we fall back to the goto form.
                let exit = if exits.len() > 1 {
                    match self.loop_exit_pdom(n, &body_set) {
                        Some(pd) => Some(pd),
                        None => {
                            return Err(format!(
                                "loop at {n:#x} has {} exits with no common post-dominator",
                                exits.len()
                            ));
                        }
                    }
                } else {
                    exits.iter().next().copied()
                };
                self.loops.push(LoopCtx {
                    header: n,
                    exit,
                    body: body_set,
                    multi_exit: exits.len() > 1,
                });
                let body = self.loop_body(n)?;
                self.loops.pop();
                out.push(Stmt::Loop(body));
                match exit {
                    Some(e) => {
                        n = e;
                        continue;
                    }
                    None => return Ok(out),
                }
            }
            let (stmts, next) = self.block_and_term(n, merge)?;
            out.extend(stmts);
            match next {
                Next::Done => return Ok(out),
                Next::Go(m) => n = m,
            }
        }
    }

    /// Emits the loop header block (first iteration entry) and what follows it
    /// inside the loop. The caller has temporarily disabled the header check.
    fn loop_body(&mut self, header: NodeId) -> Result<Vec<Stmt>, String> {
        let (mut stmts, next) = self.block_and_term(header, None)?;
        if let Next::Go(m) = next {
            let rest = self.chain(m, None)?;
            stmts.extend(rest);
        }
        Ok(stmts)
    }

    fn block_and_term(
        &mut self,
        n: NodeId,
        merge: Option<NodeId>,
    ) -> Result<(Vec<Stmt>, Next), String> {
        self.done.insert(n);
        let mut out = self.lower_stmts(n);
        let term = self.blocks[&n].term.clone();
        match term {
            Term::Return(v) => {
                out.push(Stmt::Return(v));
                Ok((out, Next::Done))
            }
            Term::Goto(t) => Ok((out, Next::Go(t))),
            Term::Branch { cond, then, els } => {
                if then == els {
                    return Ok((out, Next::Go(then)));
                }
                let m = self.merge_point(n, merge);
                let t_arm = self.chain(then, m)?;
                let e_arm = self.chain(els, m)?;
                out.push(Stmt::If {
                    cond,
                    then: t_arm,
                    els: e_arm,
                });
                Ok((
                    out,
                    match m {
                        Some(m) => Next::Go(m),
                        None => Next::Done,
                    },
                ))
            }
        }
    }
}

enum Next {
    Done,
    Go(NodeId),
}

// ------------------------------------------------------------------ peepholes

fn strip_tail_continue(body: &mut Vec<Stmt>) {
    if matches!(body.last(), Some(Stmt::Continue)) {
        body.pop();
    }
    if let Some(Stmt::If { then, els, .. }) = body.last_mut() {
        strip_tail_continue(then);
        strip_tail_continue(els);
    }
}

fn simplify(stmts: Vec<Stmt>) -> Vec<Stmt> {
    stmts.into_iter().map(simplify_one).collect()
}

fn negate(c: &Cond) -> Cond {
    c.negate()
}

fn simplify_one(s: Stmt) -> Stmt {
    match s {
        Stmt::If { cond, then, els } => {
            let then = simplify(then);
            let els = simplify(els);
            if then.is_empty() && !els.is_empty() {
                Stmt::If {
                    cond: negate(&cond),
                    then: els,
                    els: vec![],
                }
            } else {
                Stmt::If { cond, then, els }
            }
        }
        Stmt::Loop(body) => {
            let mut body = simplify(body);
            strip_tail_continue(&mut body);
            // do { ...; if (c) {} else break; } while (c)
            if let Some(Stmt::If { cond, then, els }) = body.last() {
                if then.is_empty() && matches!(els.as_slice(), [Stmt::Break]) {
                    let cond = cond.clone();
                    body.pop();
                    return Stmt::DoWhile { body, cond };
                }
                if els.is_empty() && matches!(then.as_slice(), [Stmt::Break]) {
                    let cond = negate(cond);
                    body.pop();
                    return Stmt::DoWhile { body, cond };
                }
            }
            if let Some(Stmt::If { cond, then, els }) = body.first() {
                if els.is_empty() && matches!(then.as_slice(), [Stmt::Break]) {
                    let cond = negate(cond);
                    let rest = body[1..].to_vec();
                    return Stmt::While { cond, body: rest };
                }
                // if (c) break; else { rest }  ==  while (!c) { rest }
                if matches!(then.as_slice(), [Stmt::Break]) && !els.is_empty() && body.len() == 1 {
                    return Stmt::While {
                        cond: negate(cond),
                        body: els.clone(),
                    };
                }
            }
            Stmt::Loop(body)
        }
        other => other,
    }
}

#[cfg(test)]
mod dup_tests {
    use super::*;
    use crate::ir::Cond;
    use vmpx_vm::{BitWidth, Expr};

    fn cond() -> Cond {
        Cond::Cmp {
            op: crate::ir::Cmp::Eq,
            a: Expr::register(BitWidth::W64, "rax"),
            b: Expr::constant(BitWidth::W64, 0),
        }
    }
    fn br(id: NodeId, then: NodeId, els: NodeId) -> LBlock {
        LBlock { id, stmts: vec![], term: Term::Branch { cond: cond(), then, els } }
    }
    fn go(id: NodeId, t: NodeId) -> LBlock {
        LBlock { id, stmts: vec![], term: Term::Goto(t) }
    }
    fn ret(id: NodeId) -> LBlock {
        LBlock { id, stmts: vec![], term: Term::Return(vec![("rax".into(), Expr::register(BitWidth::W64, "rax"))]) }
    }
    fn run(blocks: Vec<LBlock>, entry: NodeId) -> Result<Vec<Stmt>, String> {
        let m: BTreeMap<NodeId, LBlock> = blocks.into_iter().map(|b| (b.id, b)).collect();
        Structurer::new(&m, entry).run()
    }

    /// A cross-join (shared tail reached by two paths that is NOT the fork's
    /// post-dominator) used to force a goto. Tail duplication now structures it.
    #[test]
    fn tail_duplication_structures_a_cross_join() {
        // 0 -> {1, 2};  1 -> 3;  2 -> {3, 4};  3 -> 4(join);  4 -> ret
        // Node 3 is reached from 1 and from 2 -> reconvergence off the 0-fork path.
        let blocks = vec![
            br(0, 1, 2),
            go(1, 3),
            br(2, 3, 4),
            go(3, 4),
            ret(4),
        ];
        let r = run(blocks, 0);
        assert!(r.is_ok(), "cross-join should structure via duplication, got {r:?}");
    }

    /// A loop with two exit edges to different targets that reconverge used to
    /// force a goto ("has 2 exits"). The common-post-dominator exit structures it.
    #[test]
    fn multi_exit_loop_structures_via_postdominator() {
        // 0: loop header -> {1(body), 2(exitA)}
        // 1: body -> {0(back-edge), 3(exitB)}
        // 2 -> 4;  3 -> 4;  4 -> ret    (exits A and B reconverge at 4)
        let blocks = vec![
            br(0, 1, 2),
            br(1, 0, 3),
            go(2, 4),
            go(3, 4),
            ret(4),
        ];
        let r = run(blocks, 0);
        assert!(r.is_ok(), "multi-exit loop should structure, got {r:?}");
    }
}
