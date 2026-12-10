//! Serde model of the `.vmpx` runtime-instrumentation config. Mirrors the schema
//! in `instrument-expanded.md`. Every section is optional so a three-line config
//! parses as readily as a full multi-method one.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::value::{Scalar, ValueSpec};

/// Top-level `.vmpx` document.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Config {
    /// Human-readable description, shown by the loader GUI in place of the path.
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub target: Target,
    /// Named constants used in address expressions (`MANAGER_RVA`, offsets, ...).
    #[serde(default)]
    pub symbols: BTreeMap<String, Scalar>,
    #[serde(default)]
    pub verdict: Vec<MemWrite>,
    #[serde(default)]
    pub spoof: Vec<Spoof>,
    #[serde(default)]
    pub key_swap: Vec<KeySwap>,
    #[serde(default)]
    pub branch: Vec<Branch>,
    #[serde(default)]
    pub callback: Vec<Callback>,
    #[serde(default)]
    pub redirect: Vec<Redirect>,
    #[serde(default)]
    pub data: Option<DataSection>,
    #[serde(default)]
    pub comms: Option<Comms>,
    #[serde(default)]
    pub memory: Option<MemorySection>,
    #[serde(default)]
    pub structs: BTreeMap<String, StructDef>,
    #[serde(default)]
    pub events: Vec<Event>,
}

// ── Target ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Target {
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub window: Option<String>,
    #[serde(default)]
    pub process: Option<String>,
    /// 0 none, 1 moderate, 2 paranoid.
    #[serde(default)]
    pub stealth: u8,
}

// ── Trigger / comparison ──────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    #[default]
    Once,
    EveryFrame,
    OnChange,
    Immediate,
    Conditional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CmpOp {
    Eq,
    Neq,
    Gt,
    Lt,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Condition {
    pub op: CmpOp,
    pub value: Scalar,
}

// ── Method 1 / 9: memory writes ───────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct MemWrite {
    pub address: String,
    pub value: ValueSpec,
    #[serde(default)]
    pub trigger: Trigger,
    /// For `conditional`: the watched address.
    #[serde(default)]
    pub watch_addr: Option<String>,
    #[serde(default)]
    pub condition: Option<Condition>,
}

// ── Method 2: input spoofing ──────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Spoof {
    pub name: String,
    #[serde(rename = "struct")]
    pub struct_: SpoofStruct,
    #[serde(default)]
    pub install: Option<SpoofInstall>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpoofStruct {
    #[serde(default)]
    pub size: Option<Scalar>,
    #[serde(default)]
    pub fields: Vec<SpoofField>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpoofField {
    pub offset: Scalar,
    #[serde(rename = "type")]
    pub ty: crate::value::ValueType,
    #[serde(default)]
    pub value: Option<Scalar>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub length: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpoofInstall {
    pub write_ptr_to: String,
}

// ── Method 3: key substitution ────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct KeySwap {
    pub location: String,
    pub size: usize,
    pub replacement: String,
    #[serde(default)]
    pub resign: Vec<Resign>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Resign {
    pub file: String,
    pub private_key: String,
    #[serde(default)]
    pub scheme: Option<String>,
}

// ── Method 4: branch redirection ──────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Branch {
    /// `"auto"`, an address expression, or a structured `{function_rva, branch_index}`.
    pub target: BranchTarget,
    #[serde(default)]
    pub force: Option<BranchForce>,
    #[serde(default)]
    pub method: Option<String>,
    /// For `target: auto` — the function to search (an address expression). The
    /// engine decodes it and picks the conditional branch at `index`.
    #[serde(default)]
    pub function: Option<String>,
    /// For `target: auto` — which conditional branch in `function` (0-based).
    #[serde(default)]
    pub index: Option<usize>,
    /// For `target: auto` — semantic selection of the branch instead of a raw
    /// positional `index`.
    #[serde(default)]
    pub select: Option<BranchSelect>,
    /// For `target: verdict` — the authorized return value the lifter steers the
    /// function toward: an integer (`eax == N`) or the string `"nonzero"`. The
    /// engine builds the CFG, classifies each return, and forces the deciding
    /// branch toward the authorized return. Defaults to `"nonzero"`.
    #[serde(default)]
    pub authorized: Option<Scalar>,
}

/// Pick the deciding branch by what it is, not just its position: the condition
/// mnemonic (`je`, `jne`, `jz`, …) and/or the register or immediate of the
/// `cmp`/`test` that sets its flags. `before_ret` takes the last match (the one
/// nearest the function's return — usually the final verdict) over `nth`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct BranchSelect {
    #[serde(default)]
    pub cond: Option<String>,
    #[serde(default)]
    pub compares_reg: Option<String>,
    #[serde(default)]
    pub compares_imm: Option<i64>,
    #[serde(default)]
    pub nth: Option<usize>,
    #[serde(default)]
    pub before_ret: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum BranchTarget {
    Expr(String),
    Structured {
        function_rva: Scalar,
        #[serde(default)]
        branch_index: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchForce {
    Taken,
    NotTaken,
}

// ── Method 5: native callback ─────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Callback {
    pub function: String,
    #[serde(default)]
    pub abi: Option<String>,
    #[serde(default)]
    pub guard_check: Option<GuardCheck>,
    #[serde(default)]
    pub args: Vec<ValueSpec>,
    #[serde(default)]
    pub preconditions: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GuardCheck {
    #[serde(default)]
    pub offset: u64,
    pub expected: String,
    pub length: usize,
}

// ── Method 6: RIP redirect ────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Redirect {
    pub function: String,
    #[serde(default)]
    pub shadow: Option<String>,
    #[serde(default)]
    pub shadow_source: Option<String>,
    #[serde(default)]
    pub mode: RedirectMode,
    #[serde(default)]
    pub trampoline: Option<Trampoline>,
    #[serde(default)]
    pub post_exec: Option<PostExec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedirectMode {
    #[default]
    FullReplace,
    Trampoline,
    PostExec,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Trampoline {
    pub resume_at: String,
    #[serde(default)]
    pub stub: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PostExec {
    #[serde(default)]
    pub after_return: Vec<MemWrite>,
}

// ── Method 7: data substitution ───────────────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
pub struct DataSection {
    #[serde(default)]
    pub redirects: Vec<FileRedirect>,
    #[serde(default)]
    pub buffer_swaps: Vec<BufferSwap>,
    #[serde(default)]
    pub plaintext_systems: Vec<PlaintextSystem>,
    #[serde(default)]
    pub virtual_files: Vec<VirtualFile>,
    #[serde(default)]
    pub hot_reload: Option<HotReload>,
    /// File sink: log every file the target opens (path + access mode).
    #[serde(default)]
    pub sink: Option<FileSink>,
}

/// Observability sink for file opens (hooks `CreateFileW`/`CreateFileA`). Records
/// each opened path; writes lines to `log` when set (the cross-process channel),
/// and always keeps a capped in-memory ring the engine can report.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct FileSink {
    /// Append each event to this file. Required for cross-process use (the
    /// injected agent writes here; the host reads it back).
    #[serde(default)]
    pub log: Option<String>,
    /// Only record paths containing this substring (case-insensitive).
    #[serde(default)]
    pub filter: Option<String>,
    /// Also hook `CreateFileA` (ANSI opens). Defaults to true.
    #[serde(default = "default_true")]
    pub ansi: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct FileRedirect {
    pub original: String,
    pub replacement: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BufferSwap {
    pub detect: BufferDetect,
    pub replacement: String,
    #[serde(default)]
    pub replacement_size: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BufferDetect {
    pub method: String,
    #[serde(default)]
    pub function: Option<String>,
    #[serde(default)]
    pub bytes: Option<Vec<i64>>,
    #[serde(default)]
    pub region: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlaintextSystem {
    pub original: String,
    pub plaintext: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VirtualFile {
    pub path: String,
    #[serde(default)]
    pub content: Vec<i64>,
    #[serde(default)]
    pub attributes: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HotReload {
    #[serde(default)]
    pub watch: Option<String>,
    #[serde(default)]
    pub on_change: Option<String>,
}

// ── Method 8: comms interception ──────────────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Comms {
    #[serde(default)]
    pub ipc: Vec<IpcIntercept>,
    #[serde(default)]
    pub network: Option<Network>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IpcIntercept {
    #[serde(rename = "type", default)]
    pub ty: Option<String>,
    pub intercept: String,
    pub respond_with: String,
    #[serde(default)]
    pub reply_data: Vec<ValueSpec>,
    /// Named pipe to answer (e.g. `\\.\pipe\vendor_lic`). When set, the engine
    /// stands up a local pipe server replying with the lowered `reply_data`.
    #[serde(default)]
    pub pipe: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Network {
    #[serde(default)]
    pub redirects: Vec<NetRedirect>,
    #[serde(default)]
    pub blocks: Vec<NetBlock>,
    #[serde(default)]
    pub mock_server: Option<MockServer>,
    /// Net sink: log every outbound `connect` (endpoint + action).
    #[serde(default)]
    pub sink: Option<NetSink>,
}

/// Observability sink for outbound connections (hooks `ws2_32!connect`). Records
/// each `host:port` the target dials; `log` is the cross-process channel.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct NetSink {
    #[serde(default)]
    pub log: Option<String>,
    /// Only record endpoints containing this substring (case-insensitive).
    #[serde(default)]
    pub filter: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NetRedirect {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NetBlock {
    pub host: String,
    #[serde(default)]
    pub response: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MockServer {
    pub bind: String,
    #[serde(default)]
    pub routes: Vec<MockRoute>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MockRoute {
    pub method: String,
    pub path: String,
    #[serde(default)]
    pub response: Option<MockResponse>,
    #[serde(default)]
    pub file: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MockResponse {
    #[serde(default = "default_status")]
    pub status: u16,
    #[serde(default)]
    pub body: Option<serde_json::Value>,
}

fn default_status() -> u16 {
    200
}

// ── Method 9 extras: watches / scans ──────────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MemorySection {
    #[serde(default)]
    pub writes: Vec<MemWrite>,
    #[serde(default)]
    pub watches: Vec<Watch>,
    #[serde(default)]
    pub scans: Vec<Scan>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Watch {
    pub address: String,
    #[serde(default)]
    pub log: bool,
    #[serde(default)]
    pub log_callstack: bool,
    #[serde(default)]
    pub history: Option<usize>,
    #[serde(default)]
    pub condition: Option<Condition>,
    #[serde(default)]
    pub action: Option<WatchAction>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WatchAction {
    #[serde(default)]
    pub write: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Scan {
    #[serde(rename = "type")]
    pub ty: String,
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub region: Option<String>,
    #[serde(default)]
    pub save_as: Option<String>,
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub depth: Option<usize>,
    #[serde(default)]
    pub max_offset: Option<u64>,
    #[serde(default)]
    pub output: Option<String>,
}

// ── Struct definitions ────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct StructDef {
    #[serde(default)]
    pub base: Option<String>,
    #[serde(default)]
    pub fields: BTreeMap<String, StructField>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StructField {
    pub offset: Scalar,
    #[serde(rename = "type")]
    pub ty: String,
    #[serde(default)]
    pub deref_as: Option<String>,
}

// ── Events & automation ───────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct Event {
    pub name: String,
    pub when: String,
    #[serde(default)]
    pub condition: Option<String>,
    #[serde(default)]
    pub action: Vec<EventAction>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EventAction {
    #[serde(default)]
    pub write: Option<WriteAction>,
    #[serde(default)]
    pub log: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WriteAction {
    pub address: String,
    pub value: Scalar,
}
