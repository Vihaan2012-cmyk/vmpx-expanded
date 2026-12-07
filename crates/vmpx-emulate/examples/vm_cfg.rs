//! Reconstruct a VM function's CFG from its captured handler trace (devirt step 4).
//!
//! The ordered handler sequence (from vm_func_capture) is a single executed path;
//! its distinct handlers are CFG nodes and its consecutive transitions are edges.
//! Collapsing linear chains (out-deg 1 -> successor in-deg 1) yields basic blocks;
//! out-deg>=2 nodes are VM conditional branches and DFS back-edges are loops. The
//! block CFG -- not the 27k linear trace -- is what the decode+lift back-end
//! (lift_decoded_cfg) consumes, so loops are structured instead of unrolled.
//!
//! usage: vm_cfg <handler_seq.txt>
use std::collections::{BTreeMap, BTreeSet};

fn main() {
    let path = std::env::args().nth(1).expect("usage: vm_cfg <seq.txt>");
    let seq: Vec<u64> = std::fs::read_to_string(&path)
        .expect("read seq")
        .lines()
        .filter_map(|l| u64::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
        .collect();
    let distinct: BTreeSet<u64> = seq.iter().copied().collect();
    println!("trace length={}  distinct handlers={}", seq.len(), distinct.len());

    let mut succ: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    let mut pred: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    let mut edge_count: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    for w in seq.windows(2) {
        let (a, b) = (w[0], w[1]);
        succ.entry(a).or_default().insert(b);
        pred.entry(b).or_default().insert(a);
        *edge_count.entry((a, b)).or_default() += 1;
    }
    let out = |n: u64| succ.get(&n).map_or(0, BTreeSet::len);
    let inn = |n: u64| pred.get(&n).map_or(0, BTreeSet::len);
    let edges: usize = succ.values().map(BTreeSet::len).sum();
    println!("CFG nodes={}  distinct edges={}", distinct.len(), edges);

    let branches: Vec<u64> = distinct.iter().copied().filter(|&n| out(n) >= 2).collect();
    let merges: Vec<u64> = distinct.iter().copied().filter(|&n| inn(n) >= 2).collect();
    let terminals: Vec<u64> = distinct.iter().copied().filter(|&n| out(n) == 0).collect();
    let entry = seq[0];
    println!(
        "entry={entry:#x}  branch nodes(out>=2)={}  merge nodes(in>=2)={}  terminals={}",
        branches.len(),
        merges.len(),
        terminals.len()
    );

    // Basic-block starts: entry, every merge, every branch target.
    let mut block_start: BTreeSet<u64> = BTreeSet::new();
    block_start.insert(entry);
    block_start.extend(&merges);
    for &b in &branches {
        if let Some(s) = succ.get(&b) {
            block_start.extend(s);
        }
    }
    let mut blocks: Vec<(u64, usize, usize)> = Vec::new();
    for &st in &block_start {
        let mut cur = st;
        let mut len = 1usize;
        while out(cur) == 1 {
            let nxt = *succ[&cur].iter().next().unwrap();
            if block_start.contains(&nxt) || inn(nxt) != 1 {
                break;
            }
            len += 1;
            cur = nxt;
        }
        blocks.push((st, len, out(cur)));
    }
    println!("basic blocks={}", blocks.len());
    blocks.sort_by_key(|b| std::cmp::Reverse(b.1));
    println!("--- longest basic blocks (straight-line handler runs) ---");
    for (st, len, outs) in blocks.iter().take(8) {
        println!("  block @{st:#x}  len={len}  -> {outs} succ");
    }

    // Back-edges via iterative DFS from entry.
    let (white, grey, black) = (0u8, 1u8, 2u8);
    let mut color: BTreeMap<u64, u8> = BTreeMap::new();
    let mut backedges = 0u64;
    let mut stack: Vec<(u64, Vec<u64>, usize)> = Vec::new();
    let kids = |n: u64| succ.get(&n).map(|s| s.iter().copied().collect::<Vec<_>>()).unwrap_or_default();
    color.insert(entry, grey);
    stack.push((entry, kids(entry), 0));
    while let Some((node, children, idx)) = stack.last_mut() {
        if *idx < children.len() {
            let nxt = children[*idx];
            *idx += 1;
            match color.get(&nxt).copied().unwrap_or(white) {
                c if c == white => {
                    color.insert(nxt, grey);
                    let k = kids(nxt);
                    stack.push((nxt, k, 0));
                }
                c if c == grey => backedges += 1, // grey = on the DFS stack -> back-edge
                _ => {}
            }
        } else {
            color.insert(*node, black);
            stack.pop();
        }
    }
    println!("loop back-edges (reachable from entry DFS)={backedges}");

    let mut hot: Vec<_> = edge_count.iter().collect();
    hot.sort_by_key(|(_, c)| std::cmp::Reverse(**c));
    println!("--- hottest edges (inner loops) ---");
    for ((a, b), c) in hot.iter().take(8) {
        println!("  {a:#x} -> {b:#x}  x{c}");
    }
}
