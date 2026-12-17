//! MCP stdio server front-end for the VMP Editor.
//!
//! Speaks newline-delimited JSON-RPC 2.0 (the MCP stdio transport) and drives the
//! shared [`Engine`]. Every editor operation is a tool: inspect (load/sections/
//! streams/VM-entries/bytecode/devirt), edit (attach/remove graft, output path,
//! image patch), and build (graft + repack + CRC forge). `screenshot` is only
//! meaningful in the GUI front-end and reports so here.
//!
//! Run with `vmpx-studio --mcp`.

use std::io::{BufRead, Write};

use serde_json::{Value, json};

use crate::engine::{Engine, patch_image_and_repack};
use crate::graft::GraftMode;

const PROTOCOL_VERSION: &str = "2024-11-05";

/// Run the MCP server loop on stdin/stdout until EOF.
pub fn serve() {
    let mut engine = Engine::new();
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                let _ = send(&mut out, &error_resp(&Value::Null, -32700, &format!("parse error: {e}")));
                continue;
            }
        };
        // Notifications (no id) get no response.
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        if id.is_none() {
            continue; // e.g. notifications/initialized
        }
        let id = id.unwrap();
        let resp = handle(&mut engine, method, req.get("params"), &id);
        let _ = send(&mut out, &resp);
    }
}

fn send(out: &mut impl Write, v: &Value) -> std::io::Result<()> {
    writeln!(out, "{v}")?;
    out.flush()
}

fn error_resp(id: &Value, code: i64, msg: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":msg}})
}

fn ok_resp(id: &Value, result: Value) -> Value {
    json!({"jsonrpc":"2.0","id":id,"result":result})
}

/// A tool result as MCP content (text), optionally an error.
fn tool_result(id: &Value, text: String, is_error: bool) -> Value {
    ok_resp(id, json!({"content":[{"type":"text","text":text}],"isError":is_error}))
}

fn handle(engine: &mut Engine, method: &str, params: Option<&Value>, id: &Value) -> Value {
    match method {
        "initialize" => ok_resp(
            id,
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "vmp-editor", "version": env!("CARGO_PKG_VERSION")}
            }),
        ),
        "tools/list" => ok_resp(id, json!({"tools": tool_specs()})),
        "tools/call" => {
            let name = params.and_then(|p| p.get("name")).and_then(Value::as_str).unwrap_or("");
            let args = params.and_then(|p| p.get("arguments")).cloned().unwrap_or_else(|| json!({}));
            match call_tool(engine, name, &args) {
                Ok(text) => tool_result(id, text, false),
                Err(e) => tool_result(id, e, true),
            }
        }
        "ping" => ok_resp(id, json!({})),
        _ => error_resp(id, -32601, &format!("method not found: {method}")),
    }
}

fn arg_str(a: &Value, k: &str) -> Result<String, String> {
    a.get(k).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| format!("missing string arg `{k}`"))
}
fn arg_u32(a: &Value, k: &str) -> Result<u32, String> {
    let v = a.get(k).ok_or_else(|| format!("missing arg `{k}`"))?;
    if let Some(s) = v.as_str() {
        let s = s.trim_start_matches("0x");
        u32::from_str_radix(s, 16).map_err(|e| format!("bad hex `{k}`: {e}"))
    } else {
        v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| format!("bad u32 `{k}`"))
    }
}
fn parse_hex(s: &str) -> Vec<u8> {
    let c: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    (0..c.len() / 2).map(|i| u8::from_str_radix(&c[i * 2..i * 2 + 2], 16).unwrap_or(0)).collect()
}

fn call_tool(engine: &mut Engine, name: &str, a: &Value) -> Result<String, String> {
    match name {
        "load_target" => {
            let path = arg_str(a, "path")?;
            let m = engine.load_target(&path)?;
            Ok(json!({
                "image_base": m.image_base,
                "size_of_image": m.size_of_image,
                "packer": m.packer_kind,
                "sections": m.sections.len(),
                "streams": m.streams.len(),
                "vm_entries": m.vm_entries.len(),
                "trace_loaded": !engine.trace.is_empty(),
            }).to_string())
        }
        "list_sections" => {
            let m = engine.model.as_ref().ok_or("no target loaded")?;
            Ok(serde_json::to_string(&m.sections).unwrap())
        }
        "list_streams" => {
            let m = engine.model.as_ref().ok_or("no target loaded")?;
            Ok(serde_json::to_string(&m.streams).unwrap())
        }
        "list_vm_entries" => {
            let m = engine.model.as_ref().ok_or("no target loaded")?;
            Ok(serde_json::to_string(&m.vm_entries).unwrap())
        }
        "get_bytecode" => {
            let rva = arg_u32(a, "rva")?;
            let count = a.get("count").and_then(Value::as_u64).unwrap_or(40) as usize;
            Ok(serde_json::to_string(&engine.bytecode(rva, count)?).unwrap())
        }
        "get_devirt" => {
            let rva = arg_u32(a, "rva")?;
            engine.devirt(rva)
        }
        "attach_graft" => {
            let rva = arg_u32(a, "rva")?;
            let payload = parse_hex(&arg_str(a, "payload_hex").unwrap_or_default());
            let mode = match a.get("mode").and_then(Value::as_str) {
                Some("replace") => GraftMode::Replace,
                _ => GraftMode::Prepend,
            };
            let nm = a.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
            let code = a.get("c_source").and_then(Value::as_str).unwrap_or("").to_owned();
            engine.attach_graft(rva, payload, mode, nm, code);
            Ok(format!("attached graft @ {rva:#x} ({} total)", engine.grafts.len()))
        }
        "remove_graft" => {
            let rva = arg_u32(a, "rva")?;
            Ok(if engine.remove_graft(rva) { format!("removed graft @ {rva:#x}") } else { "no such graft".into() })
        }
        "set_output_path" => {
            let p = arg_str(a, "path")?;
            engine.set_output_path(if p.trim().is_empty() { None } else { Some(p.into()) });
            Ok(format!("output -> {}", engine.resolved_out().map(|p| p.display().to_string()).unwrap_or_default()))
        }
        "load_trace" => {
            let p = arg_str(a, "path")?;
            engine.trace = std::fs::read(&p).map_err(|e| e.to_string())?;
            Ok(format!("loaded {} byte CRC trace", engine.trace.len()))
        }
        "capture_crc_profile" => {
            let snap = arg_str(a, "snapshot")?;
            let p = engine.capture_crc_profile(std::path::Path::new(&snap))?;
            Ok(serde_json::to_string(&p).unwrap())
        }
        "patch_image" => {
            let rva = arg_u32(a, "rva")? as usize;
            let bytes = parse_hex(&arg_str(a, "bytes_hex")?);
            let out_path = engine.resolved_out().ok_or("no target loaded")?;
            let trace = (!engine.trace.is_empty()).then(|| engine.trace.clone());
            let cons = engine.cons_points.clone();
            let (new_pe, touched, forged) =
                patch_image_and_repack(&engine.original, rva, &bytes, trace.as_deref(), &cons)?;
            let diff = new_pe.iter().zip(&engine.original).filter(|(x, y)| x != y).count();
            std::fs::write(&out_path, &new_pe).map_err(|e| e.to_string())?;
            Ok(json!({
                "out": out_path.display().to_string(),
                "touched_streams": touched,
                "diff_bytes": diff,
                "crc_forged": forged,
            }).to_string())
        }
        "build" => {
            let o = engine.build()?;
            Ok(serde_json::to_string(&o).unwrap())
        }
        "screenshot" => Err("screenshot is only available in the GUI front-end (run vmpx-studio without --mcp)".into()),
        _ => Err(format!("unknown tool: {name}")),
    }
}

fn tool_specs() -> Value {
    let s = |props: Value, req: Value| json!({"type":"object","properties":props,"required":req});
    let rva = json!({"type":"string","description":"RVA, hex (0x...) or decimal"});
    json!([
        {"name":"load_target","description":"Load and unpack a VMProtect-packed PE; builds the program model. Auto-adopts a sidecar <target>.csum_order.bin CRC trace if present.","inputSchema":s(json!({"path":{"type":"string"}}),json!(["path"]))},
        {"name":"list_sections","description":"List the target's PE sections (name, rva, size, flags).","inputSchema":s(json!({}),json!([]))},
        {"name":"list_streams","description":"List recovered packed streams (section, source/dest rva, sizes).","inputSchema":s(json!({}),json!([]))},
        {"name":"list_vm_entries","description":"List discovered VM entries (rva, seed, confidence, guard signal).","inputSchema":s(json!({}),json!([]))},
        {"name":"get_bytecode","description":"Disassemble up to `count` instructions at `rva` from the mapped image.","inputSchema":s(json!({"rva":rva,"count":{"type":"integer"}}),json!(["rva"]))},
        {"name":"get_devirt","description":"Devirtualize/decompile the function at `rva` to C.","inputSchema":s(json!({"rva":rva}),json!(["rva"]))},
        {"name":"attach_graft","description":"Attach a native graft at `rva`. payload_hex = machine code; mode prepend|replace.","inputSchema":s(json!({"rva":rva,"payload_hex":{"type":"string"},"mode":{"type":"string","enum":["prepend","replace"]},"name":{"type":"string"},"c_source":{"type":"string"}}),json!(["rva"]))},
        {"name":"remove_graft","description":"Remove the graft at `rva`.","inputSchema":s(json!({"rva":rva}),json!(["rva"]))},
        {"name":"set_output_path","description":"Set the build output path (empty = auto, keeps the target's extension).","inputSchema":s(json!({"path":{"type":"string"}}),json!(["path"]))},
        {"name":"load_trace","description":"Load a CRC read-order trace (csum_order.bin) for CRC forging.","inputSchema":s(json!({"path":{"type":"string"}}),json!(["path"]))},
        {"name":"capture_crc_profile","description":"From a native pre-CRC snapshot, record the read-order trace and auto-detect every CRC consume point (one flip per slice). Writes csum_order.bin + <target>.crcprofile.json and loads them. Requires the resume_native harness.","inputSchema":s(json!({"snapshot":{"type":"string"}}),json!(["snapshot"]))},
        {"name":"patch_image","description":"Edit the mapped image at `rva` with bytes_hex, recompress only the owning stream(s), forge the CRC if a trace is loaded, and write the output. The proven app-section edit path.","inputSchema":s(json!({"rva":rva,"bytes_hex":{"type":"string"}}),json!(["rva","bytes_hex"]))},
        {"name":"build","description":"Splice attached native grafts into .vmp2, repack, forge the loader CRC if a trace is loaded, and write the output (backs up the target).","inputSchema":s(json!({}),json!([]))},
        {"name":"screenshot","description":"Capture the editor window (GUI front-end only).","inputSchema":s(json!({"path":{"type":"string"}}),json!([]))}
    ])
}
