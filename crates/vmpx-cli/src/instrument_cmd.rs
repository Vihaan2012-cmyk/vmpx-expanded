//! `vmpx instrument` — drive the runtime instrumentation engine from a `.vmpx`
//! config. Plan-only by default (attaches to nothing, runs nothing); `--apply`
//! attaches to the target and applies the methods.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;
use vmpx_instrument::Engine;

pub fn run(config: &Path, apply: bool, run_secs: u64) -> anyhow::Result<()> {
    let (cfg, text) = vmpx_instrument::load_config_with_text(config)
        .map_err(|e| anyhow::anyhow!(e.to_string()))
        .with_context(|| format!("loading {}", config.display()))?;

    println!("[instrument] plan for {}:", config.display());
    for line in Engine::plan(&cfg) {
        println!("{line}");
    }

    if !apply {
        println!(
            "\n[instrument] plan-only (no target attached, nothing applied). Re-run with --apply to act."
        );
        return Ok(());
    }

    eprintln!(
        "\n[instrument] WARNING: --apply attaches to and modifies a LIVE process. Only do this on a\n\
         target you are authorised to analyse. The engine writes process memory, installs\n\
         interception traps, and may inject an agent DLL for the in-process methods."
    );

    let mut engine = Engine::attach(cfg)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .with_source(text);
    engine
        .apply()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;

    println!(
        "\n[instrument] applied ({}):",
        if engine.in_process() {
            "in-process"
        } else {
            "cross-process"
        }
    );
    for a in engine.actions() {
        println!("  [{}] {}", a.method, a.detail);
    }

    if run_secs > 0 {
        println!("\n[instrument] servicing polling triggers for {run_secs}s (Ctrl-C to stop)...");
        let deadline = Instant::now() + Duration::from_secs(run_secs);
        while Instant::now() < deadline {
            engine
                .pump()
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    // Report any sink activity observed in-process. Cross-process sink output is
    // written to the config's `log` files by the injected agent.
    let files = vmpx_instrument::file_sink_lines();
    if !files.is_empty() {
        println!("\n[instrument] file sink ({} event(s)):", files.len());
        for l in files.iter().take(200) {
            println!("  {l}");
        }
    }
    let nets = vmpx_instrument::net_sink_lines();
    if !nets.is_empty() {
        println!("\n[instrument] net sink ({} event(s)):", nets.len());
        for l in nets.iter().take(200) {
            println!("  {l}");
        }
    }
    Ok(())
}
