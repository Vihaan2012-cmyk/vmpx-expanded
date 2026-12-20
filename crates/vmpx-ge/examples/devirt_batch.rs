//! Run the devirt engine over every function in a binary (RVAs from a file),
//! classify each, and emit clean recoveries. Reports how many functions the
//! engine fully reassembles cold vs. how many hit the frontier (flattening
//! fragments that need their caller's context).
//!
//! Usage: devirt_batch <pe> <rva_list> <budget> <out_dir>

use std::io::Write;

use vmpx_ge::engine::{Engine, Stop};
use vmpx_ge::mem::Image;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: devirt_batch <pe> <rva_list> <budget> <out_dir>");
        std::process::exit(2);
    }
    let file = std::fs::read(&args[1]).expect("read pe");
    let list = std::fs::read_to_string(&args[2]).expect("read rva list");
    let budget: usize = args[3].parse().unwrap_or(4000);
    let out_dir = &args[4];
    std::fs::create_dir_all(out_dir).ok();

    let image = Image::from_pe(&file).expect("parse pe");
    let base = image.base;
    let mut eng = Engine::new(image);

    let rvas: Vec<u64> = list
        .lines()
        .filter_map(|l| u64::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok())
        .collect();

    let (mut clean, mut partial, mut empty) = (0usize, 0usize, 0usize);
    for &rva in &rvas {
        eng.reset();
        let trace = eng.run(base + rva, budget);
        let returned = trace.stops.iter().any(|s| matches!(s, Stop::Returned));
        let fully = trace.frontier.is_empty() && returned;
        if fully && !trace.results.is_empty() {
            clean += 1;
            let body = eng.render(&trace, &format!("native_{rva:x}"));
            emit(out_dir, rva, &body);
        } else if returned || !trace.results.is_empty() {
            partial += 1;
        } else {
            empty += 1;
        }
    }
    let n = rvas.len();
    println!("functions         : {n}");
    println!("cleanly recovered : {clean}  ({:.1}%)", 100.0 * clean as f64 / n as f64);
    println!("partial (frontier): {partial}");
    println!("no return cold    : {empty}");
}

fn emit(dir: &str, rva: u64, body: &str) {
    let path = format!("{dir}/fn_{rva:x}.c");
    let Ok(mut f) = std::fs::File::create(&path) else { return };
    let _ = write!(f, "{body}");
}
