//! Devirtualise using a captured snapshot as the oracle: seed the engine with
//! the snapshot's concrete registers + live memory (stack holding the VM's
//! pushed handler table), then symbolically walk. This closes the voices38
//! frontier (`r10_in`, the stack handler-table base) that a cold static start
//! leaves open -- the "supply the captured state -> fully static walk" flow.
//!
//! Usage: devirt_snap <pe> <snap> [budget]

use vmpx_ge::engine::Engine;
use vmpx_ge::ir::Width;
use vmpx_ge::mem::Image;
use vmpx_ge::state::State;

fn u64le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: devirt_snap <pe> <snap> [budget]");
        std::process::exit(2);
    }
    let pe = std::fs::read(&args[1]).expect("read pe");
    let snap = std::fs::read(&args[2]).expect("read snap");
    let budget: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    assert_eq!(&snap[..8], b"VMPXSNP1", "not a vmpx snapshot");

    // Cpu: 16 regs, then rip, rflags, undef, gs_base, then xmm[32], mxcsr.
    let regs: Vec<u64> = (0..16).map(|i| u64le(&snap, 8 + i * 8)).collect();
    let rip = u64le(&snap, 8 + 128);
    let rflags = u64le(&snap, 8 + 136);
    // Memory starts after the Cpu block: 8(magic)+128+32+256+4 = 428.
    let mut off = 428usize;
    let npages = u64le(&snap, off) as usize;
    off += 8;

    let mut image = Image::from_pe(&pe).expect("parse pe");
    for _ in 0..npages {
        let base = u64le(&snap, off);
        off += 8; // base
        off += 1; // perm byte
        let data = snap[off..off + 4096].to_vec();
        off += 4096;
        image.set_page(base, data);
    }
    eprintln!("snapshot: rip={rip:#x} pages={npages} rsp={:#x} r10={:#x}", regs[4], regs[10]);

    let eng = Engine::new(image);
    let initial = {
        let mut dag = eng.ge.dag.borrow_mut();
        let mut st = State::entry(&mut dag, rip);
        for (i, &v) in regs.iter().enumerate() {
            st.regs[i] = dag.konst(Width::W64, v);
        }
        // Seed the modelled flags from rflags so conditionals resolve concretely.
        for (slot, bit) in [(0u8, 0u32), (1, 2), (2, 4), (3, 6), (4, 7), (5, 11)] {
            st.flags[slot as usize] = dag.konst(Width::W8, (rflags >> bit) & 1);
        }
        st
    };

    let trace = eng.run_from(initial, budget);
    println!("steps           : {}", trace.steps.len());
    println!("forks           : {}", trace.forks);
    println!("stops           : {:?}", trace.stops);
    println!("frontier ({}):", trace.frontier.len());
    for f in trace.frontier.iter().take(20) {
        println!("  - {f}");
    }
    let n = trace.steps.len();
    println!("--- first 16 steps ---");
    for (ip, t) in trace.steps.iter().take(16) {
        println!("  {ip:#x}: {t}");
    }
    if n > 16 {
        println!("--- last 16 steps ---");
        for (ip, t) in trace.steps.iter().skip(n.saturating_sub(16)) {
            println!("  {ip:#x}: {t}");
        }
    }
}
