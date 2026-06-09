"""
mcts_debug.py — MCTS visual debugger instrumentation.

Provides:
  - MctsTraceConfig   : settings for what/how much to record
  - MctsTracer        : collects structured JSON events during a search
  - mcts_search_traced: drop-in instrumented version of server.py's mcts_move()
  - export_mcts_trace_html: write a self-contained HTML replay file

When a tracer is NOT provided all instrumentation is bypassed and the original
mcts_move() in server.py continues to be used unchanged.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ── Trace configuration ────────────────────────────────────────────────────────

@dataclass
class MctsTraceConfig:
    enabled: bool = True

    # Tree-size limits (keep visualisation readable on a 15×15 board)
    max_depth: int = 3          # nodes deeper than this are not drawn
    top_k_children: int = 5     # only the top-k children by prior are expanded in viz
    record_every: int = 1       # record every Nth simulation (1 = all)
    max_events: int = 2000      # hard cap on total events


# ── Tracer ─────────────────────────────────────────────────────────────────────

class MctsTracer:
    """Collects structured JSON events during an MCTS search."""

    def __init__(self, config: Optional[MctsTraceConfig] = None):
        self.cfg = config or MctsTraceConfig()
        self.events: List[Dict[str, Any]] = []
        self._sim_counter = 0  # increments each full simulation

    # ── internal helpers ──────────────────────────────────────────────────

    def _at_cap(self) -> bool:
        return len(self.events) >= self.cfg.max_events

    def _should_record(self) -> bool:
        """True if this simulation index should be recorded."""
        if not self.cfg.enabled:
            return False
        if self._at_cap():
            return False
        return (self._sim_counter % self.cfg.record_every) == 0

    @staticmethod
    def _node_id(path: List[int]) -> str:
        """Stable string ID from the action path from root, e.g. 'root/(7,7)/(8,8)'."""
        if not path:
            return "root"
        parts = ["root"] + [f"({a//15},{a%15})" for a in path]
        return "/".join(parts)

    @staticmethod
    def _node_label(action: int, N: int, Q: float, P: float) -> str:
        r, c = divmod(action, 15)
        return f"({r},{c})\nN={N} Q={Q:.2f} P={P:.2f}"

    # ── public recording methods ──────────────────────────────────────────

    def begin_sim(self):
        """Called at the start of each simulation loop iteration."""
        self._sim_counter += 1

    def record_init_root(self, root_value: float, n_children: int):
        """Called once after the root is expanded."""
        if not self.cfg.enabled or self._at_cap():
            return
        self.events.append({
            "type": "init_root",
            "sim": 0,
            "root_value": round(root_value, 4),
            "n_children": n_children,
            "log": f"Root expanded: NN value={root_value:+.3f}, {n_children} children",
        })

    def record_select(self, path_actions: List[int]):
        """Called after selection finishes; path_actions is the list of actions from root."""
        if not self._should_record():
            return
        path_ids = [self._node_id(path_actions[:i]) for i in range(len(path_actions) + 1)]
        moves = " → ".join(f"({a//15},{a%15})" for a in path_actions) if path_actions else "root"
        self.events.append({
            "type": "select",
            "sim": self._sim_counter,
            "path": path_ids,
            "log": f"Sim {self._sim_counter}: selected root → {moves}",
        })

    def record_expand(self, path_actions: List[int], action: int,
                      N: int, Q: float, P: float, depth: int):
        """Called when a new leaf is expanded (or terminal is reached)."""
        if not self._should_record():
            return
        if depth > self.cfg.max_depth:
            return
        parent_id = self._node_id(path_actions)
        node_id   = self._node_id(path_actions + [action])
        r, c = divmod(action, 15)
        self.events.append({
            "type": "expand",
            "sim": self._sim_counter,
            "parent": parent_id,
            "node": node_id,
            "move": [r, c],
            "depth": depth,
            "label": self._node_label(action, N, Q, P),
            "stats": {"N": N, "Q": round(Q, 4), "P": round(P, 4)},
        })

    def record_eval(self, path_actions: List[int], value: float, is_terminal: bool):
        """Called after NN evaluation (or terminal scoring) of a leaf."""
        if not self._should_record():
            return
        node_id = self._node_id(path_actions)
        kind = "terminal" if is_terminal else "NN"
        self.events.append({
            "type": "eval",
            "sim": self._sim_counter,
            "node": node_id,
            "value": round(value, 4),
            "is_terminal": is_terminal,
            "log": f"Sim {self._sim_counter}: {kind} eval at {node_id} → value={value:+.3f}",
        })

    def record_backup(self, path_actions: List[int], nodes_stats: List[Dict]):
        """Called after backup. nodes_stats is a list of dicts with node id + N/Q/W/P."""
        if not self._should_record():
            return
        path_ids = [self._node_id(path_actions[:i]) for i in range(len(path_actions) + 1)]
        updates = {ns["id"]: {k: v for k, v in ns.items() if k != "id"} for ns in nodes_stats}
        self.events.append({
            "type": "backup",
            "sim": self._sim_counter,
            "path": path_ids,
            "updates": updates,
            "log": f"Sim {self._sim_counter}: backup value through {len(path_ids)} nodes",
        })

    def record_root_summary(self, children_stats: List[Dict]):
        """Called once after all simulations. children_stats: list of top children."""
        if not self.cfg.enabled:
            return
        self.events.append({
            "type": "root_summary",
            "sim": self._sim_counter,
            "children": children_stats,
            "log": "Final root visit distribution",
        })


# ── Instrumented MCTS (mirrors server.py's mcts_move exactly) ─────────────────

def mcts_search_traced(
    board,
    current_player: int,
    model_infer_fn,          # callable(board, player) → (logits_np, value_float)
    candidate_moves_fn,      # callable(board) → list of (r,c)
    check_win_fn,            # callable(board, r, c, player) → bool
    board_size: int = 15,
    c_puct: float = 1.5,
    simulations: int = 200,
    temperature: float = 0.3,
    tracer: Optional[MctsTracer] = None,
):
    """
    AlphaZero-style MCTS that is identical to server.py's mcts_move() but with
    optional tracing calls inserted at each phase.

    Returns: ((row, col), win_prob)
    """
    import numpy as np

    N_MOVES = board_size * board_size

    # ── local helpers copied from server.py (no changes) ──────────────────

    def _masked_softmax(logits, mask):
        logits = logits.copy()
        logits[~mask] = -1e9
        logits -= logits.max()
        p = np.exp(logits) * mask
        s = p.sum()
        return p / s if s > 0 else mask.astype(np.float32) / max(mask.sum(), 1)

    class _Node:
        __slots__ = ("prior", "to_play", "visit_count", "value_sum", "children")
        def __init__(self, prior=0.0, to_play=1):
            self.prior       = float(prior)
            self.to_play     = to_play
            self.visit_count = 0
            self.value_sum   = 0.0
            self.children    = {}
        @property
        def expanded(self):
            return bool(self.children)
        def value(self):
            return self.value_sum / self.visit_count if self.visit_count else 0.0

    def _expand(node, brd, logits):
        moves = candidate_moves_fn(brd)
        if not moves:
            return
        mask = np.zeros(N_MOVES, dtype=bool)
        for r, c in moves:
            mask[r * board_size + c] = True
        priors = _masked_softmax(logits, mask)
        next_player = -node.to_play
        for r, c in moves:
            a = r * board_size + c
            node.children[a] = _Node(prior=priors[a], to_play=next_player)

    def _select_child(node):
        parent_visits = max(1, node.visit_count)
        best_action, best_child, best_score = None, None, -float("inf")
        for action, child in node.children.items():
            q = -child.value()
            u = c_puct * child.prior * math.sqrt(parent_visits) / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_action, best_child, best_score = action, child, score
        return best_action, best_child

    def _backpropagate(path_nodes, value):
        for node in reversed(path_nodes):
            node.visit_count += 1
            node.value_sum   += value
            value = -value

    # ── root expansion ─────────────────────────────────────────────────────
    root = _Node(to_play=current_player)
    logits, root_value = model_infer_fn(board, current_player)
    _expand(root, board, logits)

    if not root.children:
        return None, (root_value + 1) / 2

    # Trace: init root
    if tracer:
        tracer.record_init_root(root_value, len(root.children))

    # ── simulation loop ────────────────────────────────────────────────────
    # We keep a parallel structure that maps _Node objects → their action path
    # so we can build stable node IDs without touching the node objects themselves.
    node_paths: Dict[int, List[int]] = {id(root): []}

    for _ in range(max(1, simulations)):
        if tracer:
            tracer.begin_sim()

        scratch = board.copy()
        node    = root
        path_nodes  = [node]
        path_actions: List[int] = []   # actions taken from root

        # ── SELECT ──────────────────────────────────────────────────────
        while node.expanded:
            parent_player = node.to_play
            action, node  = _select_child(node)
            r, c = divmod(action, board_size)
            scratch[r, c] = parent_player
            path_actions.append(action)
            path_nodes.append(node)

            # Register path for this node (for stable IDs)
            if id(node) not in node_paths:
                node_paths[id(node)] = list(path_actions)

            if check_win_fn(scratch, r, c, parent_player):
                # Terminal: stop selecting
                break
            if not np.any(scratch == 0):
                break

        # Trace: selection path
        if tracer:
            tracer.record_select(path_actions)

        # ── EVALUATE / EXPAND ────────────────────────────────────────────
        leaf_path = list(path_actions)  # actions that identify this leaf

        # Check terminal
        last_action = path_actions[-1] if path_actions else None
        is_terminal = False
        leaf_value  = 0.0

        if last_action is not None:
            lr, lc = divmod(last_action, board_size)
            parent_player = path_nodes[-2].to_play if len(path_nodes) >= 2 else current_player
            if check_win_fn(scratch, lr, lc, parent_player):
                is_terminal = True
                leaf_value  = -1.0   # the node at leaf just lost (opponent won)
            elif not np.any(scratch == 0):
                is_terminal = True
                leaf_value  = 0.0    # draw

        if not is_terminal:
            new_logits, leaf_value = model_infer_fn(scratch, node.to_play)
            _expand(node, scratch, new_logits)

            # Trace: expansion of new leaf children (top-k by prior)
            if tracer and tracer.cfg.enabled:
                depth = len(leaf_path)
                if depth <= tracer.cfg.max_depth and not tracer._at_cap():
                    # Sort children by prior, take top-k
                    top_children = sorted(
                        node.children.items(),
                        key=lambda kv: kv[1].prior,
                        reverse=True,
                    )[: tracer.cfg.top_k_children]
                    for act, child in top_children:
                        tracer.record_expand(
                            leaf_path, act,
                            N=child.visit_count,
                            Q=child.value(),
                            P=child.prior,
                            depth=depth + 1,
                        )

        # Trace: eval
        if tracer:
            tracer.record_eval(leaf_path, leaf_value, is_terminal)

        # ── BACKUP ──────────────────────────────────────────────────────
        _backpropagate(path_nodes, leaf_value)

        # Trace: backup with updated stats
        if tracer and tracer._should_record():
            nodes_stats = []
            for i, pnode in enumerate(path_nodes):
                pid = node_paths.get(id(pnode), path_actions[:i])
                action_here = path_actions[i] if i < len(path_actions) else None
                prior = pnode.prior if hasattr(pnode, "prior") else 0.0
                stat = {
                    "id":  MctsTracer._node_id(pid),
                    "N":   pnode.visit_count,
                    "Q":   round(pnode.value(), 4),
                    "W":   round(pnode.value_sum, 4),
                    "P":   round(prior, 4),
                }
                nodes_stats.append(stat)
            tracer.record_backup(path_actions, nodes_stats)

    # ── pick move ──────────────────────────────────────────────────────────
    actions = np.array(list(root.children.keys()), dtype=np.int64)
    visits  = np.array([root.children[a].visit_count for a in actions], dtype=np.float64)

    if temperature < 1e-2:
        chosen = int(actions[np.argmax(visits)])
    else:
        weights = visits ** (1.0 / temperature)
        if weights.sum() <= 0:
            weights = np.array([root.children[a].prior for a in actions], dtype=np.float64)
        weights /= weights.sum()
        chosen = int(np.random.choice(actions, p=weights))

    # Trace: root summary (top-k children by visit count)
    if tracer:
        top = sorted(root.children.items(), key=lambda kv: kv[1].visit_count, reverse=True)
        summary = []
        for act, child in top[: tracer.cfg.top_k_children * 2]:
            r, c = divmod(act, board_size)
            summary.append({
                "move": [r, c],
                "N": child.visit_count,
                "Q": round(child.value(), 4),
                "P": round(child.prior, 4),
            })
        tracer.record_root_summary(summary)

    win_prob = (root.value() + 1) / 2
    return divmod(chosen, board_size), float(win_prob)


# ── HTML exporter ──────────────────────────────────────────────────────────────

def export_mcts_trace_html(events: List[Dict], output_path: str = "mcts_trace.html"):
    """
    Write a self-contained HTML file with embedded event JSON.
    Open in any browser — no server required.
    """
    events_json = json.dumps(events, ensure_ascii=False, indent=None)

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>MCTS Trace Replay</title>
<style>
  :root {
    --bg: #0e0e12; --panel: #16161c; --border: #2a2a3a;
    --accent: #c9a84c; --accent2: #7c5cbf;
    --select: #4c9bc9; --expand: #4caf7c; --eval: #e07c3c; --backup: #c94c7c;
    --text: #c8c8d4; --muted: #55556a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: 'IBM Plex Mono', 'Courier New', monospace; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }

  /* ── toolbar ── */
  #toolbar {
    display: flex; align-items: center; gap: 10px; padding: 8px 14px;
    background: var(--panel); border-bottom: 1px solid var(--border);
    flex-shrink: 0; flex-wrap: wrap;
  }
  #toolbar h1 { font-size: 0.85rem; letter-spacing: 0.2em; color: var(--accent); margin-right: 6px; }
  .tbtn {
    padding: 5px 14px; font-size: 0.72rem; letter-spacing: 0.08em;
    background: transparent; border: 1px solid var(--border); color: var(--text);
    border-radius: 3px; cursor: pointer; transition: all 0.15s;
  }
  .tbtn:hover { border-color: var(--accent); color: var(--accent); }
  .tbtn.active { border-color: var(--accent); background: rgba(201,168,76,0.12); color: var(--accent); }
  #eventCounter { font-size: 0.72rem; color: var(--muted); }
  #speedWrap { display: flex; align-items: center; gap: 6px; font-size: 0.7rem; color: var(--muted); margin-left: auto; }
  #speedWrap input[type=range] { width: 90px; accent-color: var(--accent); }
  .legend { display: flex; gap: 10px; font-size: 0.65rem; align-items: center; }
  .leg { display: flex; align-items: center; gap: 4px; }
  .leg-dot { width: 10px; height: 10px; border-radius: 50%; }

  /* ── main area ── */
  #main { display: flex; flex: 1; overflow: hidden; }

  /* ── tree panel ── */
  #treePanel { flex: 1; overflow: auto; position: relative; }
  #treeSvg { display: block; }

  /* ── right panel ── */
  #rightPanel {
    width: 300px; flex-shrink: 0; border-left: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
  }

  /* ── board panel ── */
  #boardSection {
    padding: 10px; border-bottom: 1px solid var(--border);
    display: flex; flex-direction: column; align-items: center; gap: 6px;
  }
  #boardSection h3 { font-size: 0.68rem; letter-spacing: 0.15em; color: var(--muted); }
  canvas#miniBoard { border: 1px solid var(--border); }

  /* ── event log ── */
  #logSection { flex: 1; overflow: auto; padding: 10px; }
  #logSection h3 { font-size: 0.68rem; letter-spacing: 0.15em; color: var(--muted); margin-bottom: 8px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }
  .log-entry {
    padding: 6px 8px; border-radius: 3px; margin-bottom: 5px;
    font-size: 0.68rem; border-left: 3px solid var(--border);
    background: rgba(255,255,255,0.02);
  }
  .log-entry.select  { border-color: var(--select); }
  .log-entry.expand  { border-color: var(--expand); }
  .log-entry.eval    { border-color: var(--eval); }
  .log-entry.backup  { border-color: var(--backup); }
  .log-entry.init_root { border-color: var(--accent); }
  .log-entry.root_summary { border-color: var(--accent2); }
  .log-type { font-size: 0.6rem; letter-spacing: 0.15em; text-transform: uppercase; margin-bottom: 3px; }
  .log-type.select  { color: var(--select); }
  .log-type.expand  { color: var(--expand); }
  .log-type.eval    { color: var(--eval); }
  .log-type.backup  { color: var(--backup); }
  .log-type.init_root { color: var(--accent); }
  .log-type.root_summary { color: var(--accent2); }
  .log-msg { color: var(--text); word-break: break-all; }

  /* ── SVG node styles ── */
  .node-box { rx: 6; ry: 6; fill: var(--panel); stroke: var(--border); stroke-width: 1.5; }
  .node-box.root  { stroke: var(--accent); stroke-width: 2; }
  .node-box.select-hl  { stroke: var(--select);  stroke-width: 2.5; fill: rgba(76,155,201,0.12); }
  .node-box.expand-hl  { stroke: var(--expand);  stroke-width: 2.5; fill: rgba(76,175,124,0.14); }
  .node-box.eval-hl    { stroke: var(--eval);    stroke-width: 2.5; fill: rgba(224,124,60,0.14); }
  .node-box.backup-hl  { stroke: var(--backup);  stroke-width: 2.5; fill: rgba(201,76,124,0.12); }
  .node-text { fill: var(--text); font-size: 10px; font-family: 'IBM Plex Mono', monospace; text-anchor: middle; }
  .node-move { fill: var(--accent); font-size: 11px; font-weight: bold; }
  .edge { stroke: var(--border); stroke-width: 1.2; fill: none; }
  .edge.select-hl { stroke: var(--select); stroke-width: 2.5; }
  .edge.backup-hl { stroke: var(--backup); stroke-width: 2; stroke-dasharray: 4 3; }
</style>
</head>
<body>

<div id="toolbar">
  <h1>MCTS TRACE</h1>
  <button class="tbtn" id="btnReset" onclick="resetReplay()">&#9664;&#9664; Reset</button>
  <button class="tbtn" id="btnStep"  onclick="stepBack()">&#9668; Back</button>
  <button class="tbtn" id="btnPlay"  onclick="togglePlay()">&#9654; Play</button>
  <button class="tbtn" id="btnFwd"   onclick="stepForward()">&#9658; Step</button>
  <button class="tbtn" id="btnEnd"   onclick="goToEnd()">&#9654;&#9654; End</button>

  <span id="eventCounter">0 / 0</span>

  <div class="legend">
    <div class="leg"><div class="leg-dot" style="background:var(--select)"></div>Select</div>
    <div class="leg"><div class="leg-dot" style="background:var(--expand)"></div>Expand</div>
    <div class="leg"><div class="leg-dot" style="background:var(--eval)"></div>Eval</div>
    <div class="leg"><div class="leg-dot" style="background:var(--backup)"></div>Backup</div>
  </div>

  <div id="speedWrap">
    Speed: <input type="range" id="speedSlider" min="50" max="2000" step="50" value="500"/>
    <span id="speedVal">500ms</span>
  </div>
</div>

<div id="main">
  <div id="treePanel">
    <svg id="treeSvg"></svg>
  </div>

  <div id="rightPanel">
    <div id="boardSection">
      <h3>BOARD VIEW</h3>
      <canvas id="miniBoard" width="225" height="225"></canvas>
    </div>
    <div id="logSection">
      <h3>EVENT LOG</h3>
      <div id="logList"></div>
    </div>
  </div>
</div>

<script>
// ── Embedded event data ──────────────────────────────────────────────────
const EVENTS = """ + events_json + r""";

const BOARD_SIZE = 15;
const CELL = 15;  // mini board cell size

// ── State ────────────────────────────────────────────────────────────────
let curIdx    = -1;   // current event index (-1 = before first)
let playing   = false;
let playTimer = null;

// Tree layout state: accumulated knowledge of nodes + edges
// Built incrementally by replaying events 0..curIdx
let treeNodes = {};   // id -> {id, move, stats, x, y, depth, children:[id]}
let treeEdges = [];   // [{from, to, type}]
let hlSelect  = [];   // node IDs highlighted as selection path
let hlExpand  = null; // node ID highlighted as expansion
let hlEval    = null; // node ID highlighted as eval leaf
let hlBackup  = [];   // node IDs highlighted as backup path

// Layout constants
const NODE_W = 80, NODE_H = 48;
const H_GAP  = 14, V_GAP = 60;

// ── Replay engine ────────────────────────────────────────────────────────

function resetReplay() {
  stopPlay();
  curIdx     = -1;
  treeNodes  = {};
  treeEdges  = [];
  hlSelect   = []; hlExpand = null; hlEval = null; hlBackup = [];
  renderAll();
  updateCounter();
  clearLog();
  drawMiniBoard(null, null, null);
}

function stepForward() {
  if (curIdx >= EVENTS.length - 1) return;
  curIdx++;
  applyEvent(EVENTS[curIdx]);
  renderAll();
  updateCounter();
}

function stepBack() {
  if (curIdx < 0) return;
  curIdx--;
  // Rebuild from scratch up to curIdx
  rebuildUpTo(curIdx);
  renderAll();
  updateCounter();
}

function goToEnd() {
  stopPlay();
  while (curIdx < EVENTS.length - 1) {
    curIdx++;
    applyEvent(EVENTS[curIdx]);
  }
  renderAll();
  updateCounter();
}

function rebuildUpTo(idx) {
  treeNodes = {}; treeEdges = [];
  hlSelect = []; hlExpand = null; hlEval = null; hlBackup = [];
  clearLog();
  for (let i = 0; i <= idx; i++) applyEvent(EVENTS[i]);
}

function togglePlay() {
  if (playing) {
    stopPlay();
  } else {
    if (curIdx >= EVENTS.length - 1) resetReplay();
    playing = true;
    document.getElementById('btnPlay').textContent = '⏸ Pause';
    scheduleNext();
  }
}

function stopPlay() {
  playing = false;
  document.getElementById('btnPlay').textContent = '▶ Play';
  if (playTimer) { clearTimeout(playTimer); playTimer = null; }
}

function scheduleNext() {
  const delay = parseInt(document.getElementById('speedSlider').value) || 500;
  playTimer = setTimeout(() => {
    if (!playing) return;
    if (curIdx >= EVENTS.length - 1) { stopPlay(); return; }
    stepForward();
    scheduleNext();
  }, delay);
}

// ── Event application ────────────────────────────────────────────────────

function ensureRoot() {
  if (!treeNodes['root']) {
    treeNodes['root'] = { id: 'root', move: null, stats: {N:0, Q:0, P:0}, depth: 0, children: [] };
  }
}

function applyEvent(ev) {
  hlSelect = []; hlExpand = null; hlEval = null; hlBackup = [];
  ensureRoot();

  if (ev.type === 'init_root') {
    treeNodes['root'].stats = { N: 0, Q: ev.root_value ?? 0, P: 1 };
    appendLog(ev);

  } else if (ev.type === 'select') {
    hlSelect = ev.path || [];
    // Ensure path nodes exist (may have been expanded before)
    for (const nid of hlSelect) ensureNodeExists(nid);
    appendLog(ev);

  } else if (ev.type === 'expand') {
    const parentId = ev.parent;
    const nodeId   = ev.node;
    ensureNodeExists(parentId);

    if (!treeNodes[nodeId]) {
      const depth = (ev.depth != null) ? ev.depth : (parentId.split('/').length);
      treeNodes[nodeId] = {
        id: nodeId, move: ev.move, stats: ev.stats || {N:0,Q:0,P:0},
        depth: depth, children: []
      };
      // register edge
      if (!treeEdges.find(e => e.from === parentId && e.to === nodeId)) {
        treeEdges.push({ from: parentId, to: nodeId, type: 'tree' });
      }
      // register as child of parent
      if (!treeNodes[parentId].children.includes(nodeId)) {
        treeNodes[parentId].children.push(nodeId);
      }
    } else {
      // Update stats on re-visit
      if (ev.stats) treeNodes[nodeId].stats = ev.stats;
    }
    hlExpand = nodeId;
    appendLog(ev);

  } else if (ev.type === 'eval') {
    hlEval = ev.node;
    ensureNodeExists(ev.node);
    // Store eval value on node for display
    if (treeNodes[ev.node]) treeNodes[ev.node].evalValue = ev.value;
    appendLog(ev);

  } else if (ev.type === 'backup') {
    hlBackup = ev.path || [];
    // Update node stats from backup updates
    if (ev.updates) {
      for (const [nid, stats] of Object.entries(ev.updates)) {
        if (treeNodes[nid]) treeNodes[nid].stats = { ...treeNodes[nid].stats, ...stats };
        else ensureNodeExists(nid);
      }
    }
    appendLog(ev);

  } else if (ev.type === 'root_summary') {
    appendLog(ev);
    // Update root children visit counts from summary
    if (ev.children) {
      for (const c of ev.children) {
        const [r, col] = c.move;
        const cid = `root/(${r},${col})`;
        if (treeNodes[cid]) {
          treeNodes[cid].stats = { N: c.N, Q: c.Q, P: c.P };
        }
      }
    }
  }
}

function ensureNodeExists(nid) {
  if (!nid || treeNodes[nid]) return;
  // Parse move from ID like "root/(7,7)/(8,8)"
  const parts = nid.split('/');
  const depth = parts.length - 1;
  let move = null;
  if (parts.length > 1) {
    const last = parts[parts.length - 1];
    const m = last.match(/\((\d+),(\d+)\)/);
    if (m) move = [parseInt(m[1]), parseInt(m[2])];
  }
  treeNodes[nid] = { id: nid, move, stats: {N:0,Q:0,P:0}, depth, children: [] };
  const parentId = parts.slice(0, -1).join('/') || 'root';
  if (parentId && parentId !== nid && treeNodes[parentId]) {
    if (!treeNodes[parentId].children.includes(nid)) treeNodes[parentId].children.push(nid);
    if (!treeEdges.find(e => e.from === parentId && e.to === nid)) {
      treeEdges.push({ from: parentId, to: nid, type: 'tree' });
    }
  }
}

// ── Layout ───────────────────────────────────────────────────────────────

function computeLayout() {
  // Simple top-down layout: group nodes by depth, position left-to-right
  const byDepth = {};
  for (const node of Object.values(treeNodes)) {
    const d = node.depth || 0;
    if (!byDepth[d]) byDepth[d] = [];
    byDepth[d].push(node);
  }

  const maxDepth = Math.max(...Object.keys(byDepth).map(Number));
  let totalW = 0;

  for (let d = 0; d <= maxDepth; d++) {
    const nodes = byDepth[d] || [];
    const rowW  = nodes.length * (NODE_W + H_GAP) - H_GAP;
    if (rowW > totalW) totalW = rowW;
  }

  for (let d = 0; d <= maxDepth; d++) {
    const nodes = byDepth[d] || [];
    const rowW  = nodes.length * (NODE_W + H_GAP) - H_GAP;
    const startX = (totalW - rowW) / 2 + 20;
    nodes.forEach((node, i) => {
      node.x = startX + i * (NODE_W + H_GAP);
      node.y = 20 + d * (NODE_H + V_GAP);
    });
  }

  return { totalW: totalW + 40, totalH: 20 + (maxDepth + 1) * (NODE_H + V_GAP) + 20 };
}

// ── SVG rendering ─────────────────────────────────────────────────────────

function renderTree() {
  const svg = document.getElementById('treeSvg');
  if (Object.keys(treeNodes).length === 0) { svg.innerHTML = ''; return; }

  const { totalW, totalH } = computeLayout();
  svg.setAttribute('width',  Math.max(totalW, 400));
  svg.setAttribute('height', Math.max(totalH, 200));
  svg.innerHTML = '';

  const hlSelectSet = new Set(hlSelect);
  const hlBackupSet = new Set(hlBackup);

  // Build edge id sets for highlighting
  const hlSelectEdges = new Set();
  const hlBackupEdges = new Set();
  for (let i = 1; i < hlSelect.length; i++)
    hlSelectEdges.add(hlSelect[i-1] + '→' + hlSelect[i]);
  for (let i = 1; i < hlBackup.length; i++)
    hlBackupEdges.add(hlBackup[i-1] + '→' + hlBackup[i]);

  // Draw edges first (behind nodes)
  for (const e of treeEdges) {
    const from = treeNodes[e.from];
    const to   = treeNodes[e.to];
    if (!from || !to) continue;

    const x1 = from.x + NODE_W / 2;
    const y1 = from.y + NODE_H;
    const x2 = to.x   + NODE_W / 2;
    const y2 = to.y;

    const key = e.from + '→' + e.to;
    let cls = 'edge';
    if (hlSelectEdges.has(key)) cls += ' select-hl';
    else if (hlBackupEdges.has(key)) cls += ' backup-hl';

    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    const mx   = (x1 + x2) / 2;
    path.setAttribute('d', `M ${x1} ${y1} C ${x1} ${y1+20}, ${x2} ${y2-20}, ${x2} ${y2}`);
    path.setAttribute('class', cls);
    svg.appendChild(path);
  }

  // Draw nodes
  for (const node of Object.values(treeNodes)) {
    const x = node.x, y = node.y;
    const nid = node.id;

    let boxCls = 'node-box';
    if      (nid === 'root')         boxCls += ' root';
    if      (hlExpand === nid)       boxCls = 'node-box expand-hl';
    else if (hlEval   === nid)       boxCls = 'node-box eval-hl';
    else if (hlSelectSet.has(nid))   boxCls = 'node-box select-hl';
    else if (hlBackupSet.has(nid))   boxCls = 'node-box backup-hl';

    const g   = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    const box = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    box.setAttribute('x', x); box.setAttribute('y', y);
    box.setAttribute('width', NODE_W); box.setAttribute('height', NODE_H);
    box.setAttribute('class', boxCls);
    g.appendChild(box);

    // Move label (top)
    const moveLabel = node.move ? `(${node.move[0]},${node.move[1]})` : 'root';
    const evalStr   = (node.evalValue != null) ? ` v=${node.evalValue.toFixed(2)}` : '';
    const t1 = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t1.setAttribute('x', x + NODE_W / 2);
    t1.setAttribute('y', y + 14);
    t1.setAttribute('class', 'node-text node-move');
    t1.textContent = moveLabel + evalStr;
    g.appendChild(t1);

    // Stats (bottom)
    const stats = node.stats || {};
    const t2 = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t2.setAttribute('x', x + NODE_W / 2);
    t2.setAttribute('y', y + 27);
    t2.setAttribute('class', 'node-text');
    t2.setAttribute('fill', 'var(--muted)');
    t2.textContent = `N=${stats.N ?? 0} Q=${(stats.Q ?? 0).toFixed(2)}`;
    g.appendChild(t2);

    const t3 = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    t3.setAttribute('x', x + NODE_W / 2);
    t3.setAttribute('y', y + 40);
    t3.setAttribute('class', 'node-text');
    t3.setAttribute('fill', 'var(--muted)');
    t3.textContent = `P=${(stats.P ?? 0).toFixed(3)}`;
    g.appendChild(t3);

    svg.appendChild(g);
  }
}

// ── Mini board ────────────────────────────────────────────────────────────

function drawMiniBoard(expandMove, selectPath, rootSummary) {
  const canvas = document.getElementById('miniBoard');
  const ctx    = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = '#1a1a22';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Grid
  ctx.strokeStyle = '#2a2a3a';
  ctx.lineWidth = 0.8;
  for (let i = 0; i < BOARD_SIZE; i++) {
    const x = i * CELL + CELL / 2;
    const y = i * CELL + CELL / 2;
    ctx.beginPath(); ctx.moveTo(x, CELL/2); ctx.lineTo(x, (BOARD_SIZE-0.5)*CELL); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(CELL/2, y); ctx.lineTo((BOARD_SIZE-0.5)*CELL, y); ctx.stroke();
  }

  // Root summary: top moves as heat dots
  if (rootSummary) {
    const maxN = Math.max(...rootSummary.map(c => c.N), 1);
    for (const c of rootSummary) {
      const [r, col] = c.move;
      const cx = col * CELL + CELL / 2;
      const cy = r   * CELL + CELL / 2;
      const alpha = 0.2 + 0.6 * (c.N / maxN);
      ctx.globalAlpha = alpha;
      ctx.fillStyle   = '#7c5cbf';
      ctx.beginPath(); ctx.arc(cx, cy, CELL * 0.38, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = 1;
    }
  }

  // Selection path
  if (selectPath) {
    for (const nid of selectPath) {
      const m = nid.match(/\((\d+),(\d+)\)/g);
      if (!m) continue;
      const last = m[m.length - 1].match(/\((\d+),(\d+)\)/);
      if (!last) continue;
      const r = parseInt(last[1]), col = parseInt(last[2]);
      const cx = col * CELL + CELL / 2, cy = r * CELL + CELL / 2;
      ctx.strokeStyle = '#4c9bc9'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(cx, cy, CELL * 0.3, 0, Math.PI * 2); ctx.stroke();
    }
  }

  // Expand / eval move
  if (expandMove) {
    const [r, col] = expandMove;
    const cx = col * CELL + CELL / 2, cy = r * CELL + CELL / 2;
    ctx.fillStyle = '#4caf7c';
    ctx.beginPath(); ctx.arc(cx, cy, CELL * 0.42, 0, Math.PI * 2); ctx.fill();
  }
}

function getBoardHighlights() {
  let expandMove   = null;
  let selectPath   = hlSelect.length ? hlSelect : null;
  let rootSummary  = null;

  if (hlExpand && treeNodes[hlExpand]) {
    expandMove = treeNodes[hlExpand].move;
  } else if (hlEval && treeNodes[hlEval]) {
    expandMove = treeNodes[hlEval].move;
  }

  // Check if last event was root_summary
  if (curIdx >= 0 && EVENTS[curIdx].type === 'root_summary') {
    rootSummary = EVENTS[curIdx].children;
  }

  return { expandMove, selectPath, rootSummary };
}

// ── Event log ─────────────────────────────────────────────────────────────

const MAX_LOG_ENTRIES = 80;

function appendLog(ev) {
  const list = document.getElementById('logList');
  const el   = document.createElement('div');
  el.className = `log-entry ${ev.type}`;

  let msg = ev.log || JSON.stringify(ev, null, 2);
  if (ev.type === 'expand') {
    const s = ev.stats || {};
    msg = `${ev.node}\nN=${s.N} Q=${(s.Q||0).toFixed(3)} P=${(s.P||0).toFixed(3)}`;
  } else if (ev.type === 'backup' && ev.updates) {
    const lines = Object.entries(ev.updates).map(([id, s]) =>
      `${id.split('/').pop()}: N=${s.N} Q=${(s.Q||0).toFixed(3)}`);
    msg = (ev.log || 'backup') + '\n' + lines.join('\n');
  } else if (ev.type === 'root_summary' && ev.children) {
    msg = 'Root top moves:\n' + ev.children.slice(0,5).map(c =>
      `(${c.move[0]},${c.move[1]}) N=${c.N} Q=${c.Q.toFixed(3)}`).join('\n');
  }

  el.innerHTML = `<div class="log-type ${ev.type}">${ev.type.replace('_',' ')}  sim=${ev.sim??0}</div>`
               + `<div class="log-msg">${escHtml(msg)}</div>`;
  list.prepend(el);

  // Trim log
  while (list.children.length > MAX_LOG_ENTRIES) list.removeChild(list.lastChild);
}

function clearLog() {
  document.getElementById('logList').innerHTML = '';
}

function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── Combined render ────────────────────────────────────────────────────────

function renderAll() {
  renderTree();
  const { expandMove, selectPath, rootSummary } = getBoardHighlights();
  drawMiniBoard(expandMove, selectPath, rootSummary);
}

// ── Counter ───────────────────────────────────────────────────────────────

function updateCounter() {
  document.getElementById('eventCounter').textContent =
    `Event ${curIdx + 1} / ${EVENTS.length}`;
}

// ── Speed slider ──────────────────────────────────────────────────────────
document.getElementById('speedSlider').addEventListener('input', function() {
  document.getElementById('speedVal').textContent = this.value + 'ms';
});

// ── Init ─────────────────────────────────────────────────────────────────
resetReplay();
</script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[mcts_debug] HTML trace written to: {output_path}  ({len(events)} events)")
    return output_path
