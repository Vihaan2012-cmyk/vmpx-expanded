//! CFG graph page for the VMP Editor.
//!
//! Builds a basic-block control-flow graph from the current function's listing
//! (each `Line` is one instruction; we re-decode its bytes with iced-x86 to get
//! flow control + branch targets), lays the blocks out top-down in layers
//! (BN/IDA/Ghidra style, NOT force-directed), and renders them on a pan/zoom
//! canvas with Binary-Ninja-like colored nodes and edges. Additive: the Listing
//! view is unchanged; this is a separate page toggled in the center panel.
//!
//! Polish slice: barycenter edge-crossing minimization, a corner minimap,
//! curved back-edges for loops, lane-offset edge routing, and double-click a
//! `call`/`jmp` target inside a node to follow it (returns the rva to navigate).

use eframe::egui::text::LayoutJob;
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2, pos2, vec2};
use iced_x86::{Decoder, DecoderOptions, FlowControl};
use std::collections::{BTreeSet, HashMap, VecDeque};

use crate::{Line, asm_spans, tf};

// --- Binary Ninja-ish graph palette ---
const GRAPH_BG: Color32 = Color32::from_rgb(0x1a, 0x1d, 0x23);
const NODE_BG: Color32 = Color32::from_rgb(0x2a, 0x2f, 0x38);
const NODE_BORDER: Color32 = Color32::from_rgb(0x45, 0x4c, 0x59);
const NODE_ENTRY_BORDER: Color32 = Color32::from_rgb(0x4e, 0xc9, 0xb0); // teal accent
const HEADER_COL: Color32 = Color32::from_rgb(0x4e, 0xc9, 0xb0);
const ADDR_DIM: Color32 = Color32::from_rgb(0x70, 0x78, 0x85);
const E_UNCOND: Color32 = Color32::from_rgb(0x6f, 0x86, 0xa8); // neutral bluish
const E_TAKEN: Color32 = Color32::from_rgb(0x7e, 0xc0, 0x7e); // green = branch taken
const E_FALL: Color32 = Color32::from_rgb(0xd0, 0x81, 0x70); // red = fallthrough
const E_BACK: Color32 = Color32::from_rgb(0xd7, 0xba, 0x7d); // gold = loop / back edge
const LINK_HL: Color32 = Color32::from_rgb(0x2f, 0x3a, 0x48); // hovered follow-line fill

const CHAR_W: f32 = 7.3;
const LINE_H: f32 = 15.0;
const PAD_X: f32 = 8.0;
const PAD_Y: f32 = 6.0;
const H_GAP: f32 = 40.0;
const V_GAP: f32 = 46.0;
const FONT: f32 = 12.0;

// Minimap (screen-space, not zoomed).
const MM_W: f32 = 170.0;
const MM_H: f32 = 120.0;
const MM_MARGIN: f32 = 10.0;

#[derive(Clone, Copy, PartialEq)]
enum EdgeKind {
    Uncond,
    Taken,
    Fall,
}

struct GNode {
    start: u32,
    /// (rva, text, optional in-image branch/call target for click-to-follow)
    lines: Vec<(u32, String, Option<u32>)>,
    rect: Rect, // graph-space (zoom 1.0) rect
    layer: usize,
}

struct GEdge {
    from: usize,
    to: usize,
    kind: EdgeKind,
}

pub struct GraphView {
    pan: Vec2,
    zoom: f32,
    built_for: Option<u32>,
    nodes: Vec<GNode>,
    edges: Vec<GEdge>,
    bounds: Rect,
    needs_fit: bool,
}

impl Default for GraphView {
    fn default() -> Self {
        Self {
            pan: Vec2::ZERO,
            zoom: 1.0,
            built_for: None,
            nodes: Vec::new(),
            edges: Vec::new(),
            bounds: Rect::NOTHING,
            needs_fit: false,
        }
    }
}

struct Insn {
    rva: u32,
    text: String,
    flow: FlowControl,
    target: Option<u32>,
}

fn hex_to_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut i = 0;
    while i + 2 <= s.len() {
        if let Ok(v) = u8::from_str_radix(&s[i..i + 2], 16) {
            out.push(v);
        }
        i += 2;
    }
    out
}

fn decode_insns(listing: &[Line]) -> Vec<Insn> {
    let mut out = Vec::with_capacity(listing.len());
    for l in listing {
        let bytes = hex_to_bytes(&l.bytes);
        if bytes.is_empty() {
            out.push(Insn { rva: l.rva, text: l.text.clone(), flow: FlowControl::Next, target: None });
            continue;
        }
        let mut dec = Decoder::with_ip(64, &bytes, l.rva as u64, DecoderOptions::NONE);
        let ins = dec.decode();
        let flow = ins.flow_control();
        let target = match flow {
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                let t = ins.near_branch_target();
                if t != 0 { Some(t as u32) } else { None }
            }
            _ => None,
        };
        out.push(Insn { rva: l.rva, text: l.text.clone(), flow, target });
    }
    out
}

/// Sample a cubic Bézier into a polyline (for curved back-edges).
fn cubic(p0: Pos2, p1: Pos2, p2: Pos2, p3: Pos2, n: usize) -> Vec<Pos2> {
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            let a = u * u * u;
            let b = 3.0 * u * u * t;
            let c = 3.0 * u * t * t;
            let d = t * t * t;
            pos2(
                a * p0.x + b * p1.x + c * p2.x + d * p3.x,
                a * p0.y + b * p1.y + c * p2.y + d * p3.y,
            )
        })
        .collect()
}

impl GraphView {
    pub fn request_fit(&mut self) {
        self.needs_fit = true;
    }

    fn rebuild(&mut self, listing: &[Line]) {
        self.nodes.clear();
        self.edges.clear();
        self.bounds = Rect::NOTHING;
        if listing.is_empty() {
            return;
        }
        let insns = decode_insns(listing);
        // Per-line follow targets (branches AND calls) come from the listing.
        let line_target: HashMap<u32, Option<u32>> =
            listing.iter().map(|l| (l.rva, l.target)).collect();

        // Leaders: entry, every in-range branch target, and the instruction after
        // every terminator.
        let rvas: BTreeSet<u32> = insns.iter().map(|i| i.rva).collect();
        let mut leaders: BTreeSet<u32> = BTreeSet::new();
        if let Some(f) = insns.first() {
            leaders.insert(f.rva);
        }
        for (idx, i) in insns.iter().enumerate() {
            let term = matches!(
                i.flow,
                FlowControl::ConditionalBranch
                    | FlowControl::UnconditionalBranch
                    | FlowControl::Return
                    | FlowControl::IndirectBranch
            );
            if let Some(t) = i.target {
                if rvas.contains(&t) {
                    leaders.insert(t);
                }
            }
            if term {
                if let Some(nx) = insns.get(idx + 1) {
                    leaders.insert(nx.rva);
                }
            }
        }

        // Split into blocks.
        struct B {
            start: u32,
            items: Vec<(u32, String, Option<u32>)>,
            last_flow: FlowControl,
            last_target: Option<u32>,
        }
        let mut blocks: Vec<B> = Vec::new();
        for i in &insns {
            if blocks.is_empty() || leaders.contains(&i.rva) {
                blocks.push(B { start: i.rva, items: Vec::new(), last_flow: i.flow, last_target: i.target });
            }
            let b = blocks.last_mut().unwrap();
            let follow = line_target.get(&i.rva).copied().flatten();
            b.items.push((i.rva, i.text.clone(), follow));
            b.last_flow = i.flow;
            b.last_target = i.target;
        }
        let n = blocks.len();
        if n == 0 {
            return;
        }
        let start2idx: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.start, k)).collect();

        // Edges from each block's terminator.
        let mut edges: Vec<GEdge> = Vec::new();
        for (bi, b) in blocks.iter().enumerate() {
            match b.last_flow {
                FlowControl::ConditionalBranch => {
                    if let Some(t) = b.last_target {
                        if let Some(&ti) = start2idx.get(&t) {
                            edges.push(GEdge { from: bi, to: ti, kind: EdgeKind::Taken });
                        }
                    }
                    if bi + 1 < n {
                        edges.push(GEdge { from: bi, to: bi + 1, kind: EdgeKind::Fall });
                    }
                }
                FlowControl::UnconditionalBranch => {
                    if let Some(t) = b.last_target {
                        if let Some(&ti) = start2idx.get(&t) {
                            edges.push(GEdge { from: bi, to: ti, kind: EdgeKind::Uncond });
                        }
                    }
                }
                FlowControl::Return | FlowControl::IndirectBranch => {}
                _ => {
                    if bi + 1 < n {
                        edges.push(GEdge { from: bi, to: bi + 1, kind: EdgeKind::Uncond });
                    }
                }
            }
        }

        // Node sizes.
        let mut w = vec![0.0f32; n];
        let mut h = vec![0.0f32; n];
        for (k, b) in blocks.iter().enumerate() {
            let mut maxlen = 8usize; // header "xxxxxxxx"
            for (_, t, _) in &b.items {
                maxlen = maxlen.max(8 + 2 + t.chars().count());
            }
            w[k] = maxlen as f32 * CHAR_W + 2.0 * PAD_X;
            h[k] = (1 + b.items.len()) as f32 * LINE_H + 2.0 * PAD_Y;
        }

        // Layer each block by BFS distance from the entry (shortest path); back
        // edges simply point upward. Unreachable blocks go in a trailing layer.
        let mut succ = vec![Vec::<usize>::new(); n];
        let mut pred = vec![Vec::<usize>::new(); n];
        for e in &edges {
            succ[e.from].push(e.to);
            pred[e.to].push(e.from);
        }
        let mut layer = vec![usize::MAX; n];
        layer[0] = 0;
        let mut q = VecDeque::new();
        q.push_back(0usize);
        while let Some(u) = q.pop_front() {
            for &v in &succ[u] {
                if layer[v] == usize::MAX {
                    layer[v] = layer[u] + 1;
                    q.push_back(v);
                }
            }
        }
        // Blocks unreachable from the entry via resolved edges (common when the
        // function uses indirect dispatch -- e.g. VMProtect's `jmp rbx` -- so the
        // static successors can't be computed) would otherwise ALL collapse into
        // one trailing layer and render as a single flat horizontal row. Chain them
        // downward instead: each unreachable block sits one layer below its nearest
        // resolved predecessor, else below the previous block in address order -- so
        // a dispatch-heavy function reads as a vertical column, not a smear.
        let mut maxl = layer.iter().filter(|&&l| l != usize::MAX).copied().max().unwrap_or(0);
        for i in 0..n {
            if layer[i] == usize::MAX {
                let by_pred = pred[i]
                    .iter()
                    .filter(|&&p| layer[p] != usize::MAX)
                    .map(|&p| layer[p] + 1)
                    .max();
                let lv = by_pred.unwrap_or(maxl + 1);
                layer[i] = lv;
                maxl = maxl.max(lv);
            }
        }
        let nl = layer.iter().copied().max().unwrap_or(0) + 1;
        let mut order = vec![Vec::<usize>::new(); nl];
        for (i, &l) in layer.iter().enumerate() {
            order[l].push(i);
        }

        // Barycenter sweeps to reduce edge crossings (deterministic).
        let mut col = vec![0usize; n];
        let recol = |order: &[Vec<usize>], col: &mut [usize]| {
            for row in order {
                for (k, &nd) in row.iter().enumerate() {
                    col[nd] = k;
                }
            }
        };
        recol(&order, &mut col);
        for _ in 0..4 {
            // down-sweep: order each layer by the mean column of its predecessors
            for li in 1..nl {
                let keys: Vec<(f32, usize)> = order[li]
                    .iter()
                    .map(|&nd| {
                        let ps: Vec<usize> = pred[nd].iter().copied().filter(|&p| layer[p] == li - 1).collect();
                        let key = if ps.is_empty() {
                            col[nd] as f32
                        } else {
                            ps.iter().map(|&p| col[p] as f32).sum::<f32>() / ps.len() as f32
                        };
                        (key, nd)
                    })
                    .collect();
                let mut ks = keys;
                ks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                order[li] = ks.into_iter().map(|(_, nd)| nd).collect();
                recol(&order, &mut col);
            }
            // up-sweep: order each layer by the mean column of its successors
            for li in (0..nl.saturating_sub(1)).rev() {
                let keys: Vec<(f32, usize)> = order[li]
                    .iter()
                    .map(|&nd| {
                        let ss: Vec<usize> = succ[nd].iter().copied().filter(|&s| layer[s] == li + 1).collect();
                        let key = if ss.is_empty() {
                            col[nd] as f32
                        } else {
                            ss.iter().map(|&s| col[s] as f32).sum::<f32>() / ss.len() as f32
                        };
                        (key, nd)
                    })
                    .collect();
                let mut ks = keys;
                ks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                order[li] = ks.into_iter().map(|(_, nd)| nd).collect();
                recol(&order, &mut col);
            }
        }

        // Position: layers stacked vertically, nodes in a layer spread and centered.
        let mut rects = vec![Rect::NOTHING; n];
        let mut y = 0.0f32;
        for row in &order {
            if row.is_empty() {
                continue;
            }
            let lh = row.iter().map(|&i| h[i]).fold(0.0, f32::max);
            let tw: f32 = row.iter().map(|&i| w[i]).sum::<f32>() + H_GAP * (row.len().saturating_sub(1) as f32);
            let mut x = -tw / 2.0;
            for &i in row {
                rects[i] = Rect::from_min_size(pos2(x, y), vec2(w[i], h[i]));
                x += w[i] + H_GAP;
            }
            y += lh + V_GAP;
        }

        let mut bounds = Rect::NOTHING;
        for r in &rects {
            bounds = bounds.union(*r);
        }

        let mut nodes = Vec::with_capacity(n);
        for (k, b) in blocks.into_iter().enumerate() {
            nodes.push(GNode { start: b.start, lines: b.items, rect: rects[k], layer: layer[k] });
        }
        self.nodes = nodes;
        self.edges = edges;
        self.bounds = bounds;
        self.needs_fit = true;
    }

    fn fit(&mut self, view: Rect) {
        if self.nodes.is_empty() || !self.bounds.is_finite() {
            self.pan = Vec2::ZERO;
            self.zoom = 1.0;
            return;
        }
        let bw = self.bounds.width().max(1.0);
        let bh = self.bounds.height().max(1.0);
        let zx = (view.width() - 40.0) / bw;
        let zy = (view.height() - 40.0) / bh;
        self.zoom = zx.min(zy).clamp(0.15, 1.5);
        self.pan = (view.center() - view.min) - self.bounds.center().to_vec2() * self.zoom;
    }

    /// Render the graph. Returns `Some(rva)` when the user double-clicks a
    /// `call`/`jmp` target inside a node (the caller navigates to it).
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        listing: &[Line],
        sel: Option<u32>,
        names: &HashMap<u32, String>,
    ) -> Option<u32> {
        if self.built_for != sel {
            self.rebuild(listing);
            self.built_for = sel;
        }
        let size = ui.available_size();
        let resp = ui.allocate_response(size, egui::Sense::click_and_drag());
        let rect = resp.rect;
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, GRAPH_BG);

        if self.nodes.is_empty() {
            let msg = if sel.is_some() {
                "no basic blocks decoded for this location"
            } else {
                "select a function to view its control-flow graph"
            };
            painter.text(rect.center(), egui::Align2::CENTER_CENTER, msg, egui::FontId::proportional(14.0), ADDR_DIM);
            return None;
        }

        if self.needs_fit {
            self.fit(rect);
            self.needs_fit = false;
        }

        let ptr = ui.input(|i| i.pointer.hover_pos());
        let dbl = resp.double_clicked();

        // Minimap screen rect (top-right corner).
        let mm_rect = Rect::from_min_size(
            pos2(rect.max.x - MM_W - MM_MARGIN, rect.min.y + MM_MARGIN),
            vec2(MM_W, MM_H),
        );
        let ptr_in_mm = ptr.is_some_and(|p| mm_rect.contains(p));

        // Minimap mapping (graph-space bounds -> minimap inner rect).
        let mm_inner = mm_rect.shrink(6.0);
        let bw = self.bounds.width().max(1.0);
        let bh = self.bounds.height().max(1.0);
        let mm_scale = (mm_inner.width() / bw).min(mm_inner.height() / bh);
        let g_to_mm = |p: Pos2| mm_inner.min + (p - self.bounds.min) * mm_scale;

        // Interaction: minimap recenter takes precedence over graph pan/zoom.
        if ptr_in_mm && (resp.dragged() || resp.is_pointer_button_down_on()) {
            if let Some(p) = ptr {
                let gp = self.bounds.min + (p - mm_inner.min) / mm_scale.max(1e-6);
                self.pan = (rect.size() * 0.5) - gp.to_vec2() * self.zoom;
            }
        } else {
            if resp.dragged() {
                self.pan += resp.drag_delta();
            }
            if resp.hovered() && !ptr_in_mm {
                let scroll = ui.input(|i| i.raw_scroll_delta.y);
                if scroll != 0.0 {
                    let mouse = ptr.unwrap_or(rect.center());
                    let old = self.zoom;
                    let nz = (old * (1.0 + scroll * 0.0015)).clamp(0.15, 3.0);
                    let gp = (mouse - rect.min - self.pan) / old;
                    self.zoom = nz;
                    self.pan = (mouse - rect.min) - gp * nz;
                }
            }
        }

        let origin = rect.min;
        let pan = self.pan;
        let zoom = self.zoom;
        let to_screen = |p: Pos2| origin + pan + p.to_vec2() * zoom;

        // Edges, drawn under nodes.
        for (ei, e) in self.edges.iter().enumerate() {
            let fr = self.nodes[e.from].rect;
            let tr = self.nodes[e.to].rect;
            let col = match e.kind {
                EdgeKind::Uncond => E_UNCOND,
                EdgeKind::Taken => E_TAKEN,
                EdgeKind::Fall => E_FALL,
            };
            let back = self.nodes[e.to].layer <= self.nodes[e.from].layer && e.to != e.from;
            let b = to_screen(tr.center_top());
            if back {
                // Curved loop edge bulging to the right, in loop (gold) color.
                let a = to_screen(fr.center_bottom());
                let bulge = (fr.width().max(tr.width()) * 0.5 + 60.0) * zoom;
                let x = a.x.max(b.x) + bulge;
                let pts = cubic(a, pos2(x, a.y), pos2(x, b.y), b, 22);
                painter.add(egui::Shape::line(pts, Stroke::new(1.6 * zoom, E_BACK)));
                let s = 5.0 * zoom;
                painter.add(egui::Shape::convex_polygon(
                    vec![b, b + vec2(-s, -s), b + vec2(s, -s)],
                    E_BACK,
                    Stroke::NONE,
                ));
            } else {
                // Orthogonal 3-segment routing with a small per-edge lane offset.
                let a = to_screen(fr.center_bottom());
                let lane = ((ei % 5) as f32 - 2.0) * 3.0 * zoom;
                let mid_y = (a.y + b.y) * 0.5;
                let pts = [a, pos2(a.x + lane, mid_y), pos2(b.x + lane, mid_y), b];
                for seg in pts.windows(2) {
                    painter.line_segment([seg[0], seg[1]], Stroke::new(1.5 * zoom, col));
                }
                let s = 5.0 * zoom;
                painter.add(egui::Shape::convex_polygon(
                    vec![b, b + vec2(-s, -s), b + vec2(s, -s)],
                    col,
                    Stroke::NONE,
                ));
            }
        }

        // Nodes.
        let fsize = FONT * zoom;
        let mut nav: Option<u32> = None;
        for (i, nd) in self.nodes.iter().enumerate() {
            let r = Rect::from_min_size(to_screen(nd.rect.min), nd.rect.size() * zoom);
            if !rect.intersects(r) {
                continue;
            }
            painter.rect_filled(r, 4.0 * zoom, NODE_BG);
            let bcol = if i == 0 { NODE_ENTRY_BORDER } else { NODE_BORDER };
            painter.rect_stroke(r, 4.0 * zoom, Stroke::new(1.0_f32, bcol));
            let x = r.min.x + PAD_X * zoom;
            let mut ly = r.min.y + PAD_Y * zoom;
            // Header: block start address.
            {
                let mut job = LayoutJob::default();
                job.wrap.max_width = f32::INFINITY;
                job.append(&format!("{:08x}", nd.start), 0.0, tf(fsize, HEADER_COL));
                if let Some(n) = names.get(&nd.start) {
                    job.append(&format!("  {n}"), 0.0, tf(fsize, Color32::from_rgb(0xdc, 0xdc, 0xaa)));
                }
                let g = ui.fonts(|f| f.layout_job(job));
                painter.galley(pos2(x, ly), g, Color32::WHITE);
                ly += LINE_H * zoom;
            }
            // Body: colored disassembly; a line with a follow target is clickable.
            for (rva, text, target) in &nd.lines {
                let line_rect = Rect::from_min_size(pos2(r.min.x, ly), vec2(r.width(), LINE_H * zoom));
                let hot = target.is_some() && !ptr_in_mm && ptr.is_some_and(|p| line_rect.contains(p));
                if hot {
                    painter.rect_filled(line_rect, 0.0, LINK_HL);
                    if dbl {
                        nav = *target;
                    }
                }
                let mut job = LayoutJob::default();
                job.wrap.max_width = f32::INFINITY;
                job.append(&format!("{rva:08x}  "), 0.0, tf(fsize, ADDR_DIM));
                asm_spans(&mut job, text, fsize);
                let g = ui.fonts(|f| f.layout_job(job));
                painter.galley(pos2(x, ly), g, Color32::WHITE);
                ly += LINE_H * zoom;
            }
        }

        // Minimap overlay (drawn on top).
        if self.nodes.len() > 1 {
            painter.rect_filled(mm_rect, 3.0, Color32::from_rgba_unmultiplied(0x10, 0x12, 0x16, 220));
            painter.rect_stroke(mm_rect, 3.0, Stroke::new(1.0_f32, NODE_BORDER));
            for nd in &self.nodes {
                let a = g_to_mm(nd.rect.min);
                let b = g_to_mm(nd.rect.max);
                painter.rect_filled(Rect::from_two_pos(a, b), 0.0, NODE_BORDER);
            }
            // Viewport rectangle: the graph region currently visible.
            let g_tl = pos2(-pan.x / zoom, -pan.y / zoom);
            let g_br = pos2((rect.width() - pan.x) / zoom, (rect.height() - pan.y) / zoom);
            let vp = Rect::from_two_pos(g_to_mm(g_tl), g_to_mm(g_br)).intersect(mm_inner);
            if vp.is_positive() {
                painter.rect_stroke(vp, 0.0, Stroke::new(1.2, NODE_ENTRY_BORDER));
            }
        }

        nav
    }
}
