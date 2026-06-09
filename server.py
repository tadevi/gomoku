"""
server.py — Flask API backend for the Caro game UI.
Compatible với model từ gomoku-imitation-v2.ipynb (PolicyValueNet / imit_best.pt).
"""

import os
from threading import Lock
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Config ────────────────────────────────────────────────────────────────────

BOARD_SIZE   = 15
WIN_LEN      = 5
N_MOVES      = BOARD_SIZE * BOARD_SIZE
BN_MOMENTUM  = 0.01   # khớp với notebook (imit + self-play) — ảnh hưởng running stats ở eval
AI_USE_MCTS  = os.getenv("AI_USE_MCTS", "1").lower() not in ("0", "false", "no")
MCTS_SIMS    = int(os.getenv("MCTS_SIMS", "80"))
MCTS_CPUCT   = float(os.getenv("MCTS_CPUCT", "1.5"))
MCTS_RADIUS  = int(os.getenv("MCTS_RADIUS", "3"))

# Thử load theo thứ tự ưu tiên
CKPT_CANDIDATES = [
    Path("imit_best.pt"),             # phase 1 imitation v2 checkpoint
    Path("gomoku_ckpt.pt"),           # phase 2 full checkpoint
    Path("gomoku_best.pt"),           # phase 2 weights-only
    Path("checkpoints/best_model.pt"),
]

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# ── Model — khớp với notebook ─────────────────────────────────────────────────

class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch, momentum=BN_MOMENTUM)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch, momentum=BN_MOMENTUM)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, channels=160, blocks=5):
        super().__init__()
        self.channels = channels
        self.blocks   = blocks
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # Policy head
        self.p_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.p_bn   = nn.BatchNorm2d(2, momentum=BN_MOMENTUM)
        self.p_fc   = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, N_MOVES)
        # Value head
        self.v_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.v_bn   = nn.BatchNorm2d(1, momentum=BN_MOMENTUM)
        self.v_fc1  = nn.Linear(BOARD_SIZE * BOARD_SIZE, 64)
        self.v_fc2  = nn.Linear(64, 1)

    def forward(self, x):
        x = self.tower(self.stem(x))
        p = F.relu(self.p_bn(self.p_conv(x)))
        p = self.p_fc(p.flatten(1))
        v = F.relu(self.v_bn(self.v_conv(x)))
        v = F.leaky_relu(self.v_fc1(v.flatten(1)), 0.1)
        v = torch.tanh(self.v_fc2(v)).squeeze(-1)
        return p, v

# ── Load model ────────────────────────────────────────────────────────────────

def _strip_compile_prefix(sd):
    """torch.compile thêm prefix _orig_mod. vào keys — strip nó ra."""    
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    return sd

def load_model():
    for path in CKPT_CANDIDATES:
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

        if not isinstance(ckpt, dict):
            # raw state_dict
            channels = _detect_channels(ckpt)
            blocks   = _detect_blocks(ckpt)
            model    = PolicyValueNet(channels=channels, blocks=blocks).to(DEVICE)
            model.load_state_dict(_strip_compile_prefix(ckpt))
            print(f"✅ Loaded weights: {path}  channels={channels}  blocks={blocks}")
        elif "net_state" in ckpt:
            # phase 1 imitation checkpoint
            cfg   = ckpt.get("cfg", {})
            ch    = cfg.get("channels", 160)
            bl    = cfg.get("blocks",   5)
            model = PolicyValueNet(channels=ch, blocks=bl).to(DEVICE)
            model.load_state_dict(_strip_compile_prefix(ckpt["net_state"]))
            ep    = ckpt.get("epoch", "?")
            vl    = ckpt.get("val_loss", None)
            vl_s  = f"{vl:.4f}" if isinstance(vl, (int, float)) else "?"
            print(f"✅ Loaded phase-1 checkpoint: {path}  "
                  f"ch={ch} bl={bl}  epoch={ep}  val_loss={vl_s}")
        elif "best_net_state" in ckpt:
            # phase 2 self-play checkpoint
            arch  = dict(ckpt.get("net_arch", {"channels": 160, "blocks": 5}))
            arch  = {k: v for k, v in arch.items() if k in ("channels", "blocks")}
            model = PolicyValueNet(**arch).to(DEVICE)
            model.load_state_dict(_strip_compile_prefix(ckpt["best_net_state"]))
            it    = ckpt.get("iteration", "?")
            print(f"✅ Loaded phase-2 checkpoint: {path}  arch={arch}  iter={it}")
        else:
            # fallback: assume raw state_dict wrapped in dict (imit weights_only save)
            channels = _detect_channels(ckpt)
            blocks   = _detect_blocks(ckpt)
            model    = PolicyValueNet(channels=channels, blocks=blocks).to(DEVICE)
            model.load_state_dict(_strip_compile_prefix(ckpt))
            print(f"✅ Loaded weights (fallback): {path}  channels={channels}  blocks={blocks}")

        model.eval()
        return model

    print("⚠️  No checkpoint found — AI sẽ chơi random!")
    return PolicyValueNet().to(DEVICE)


def _detect_channels(sd):
    """Đọc số channels từ stem conv weight shape."""
    key = "stem.0.weight"   # (channels, 3, 3, 3)
    if key in sd:
        return sd[key].shape[0]
    return 128


def _detect_blocks(sd):
    """Đếm số ResBlock từ keys tower.N.* — dùng max idx + 1 để an toàn."""
    indices = set()
    for k in sd:
        if k.startswith("tower."):
            idx = int(k.split(".")[1])
            indices.add(idx)
    return (max(indices) + 1) if indices else 5


MODEL = load_model()

# ── Game helpers ──────────────────────────────────────────────────────────────

def empty_board():
    return np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)


def check_win(board, r, c, player):
    for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        cnt = 1
        rr, cc = r + dr, c + dc
        while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == player:
            cnt += 1; rr += dr; cc += dc
        rr, cc = r - dr, c - dc
        while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == player:
            cnt += 1; rr -= dr; cc -= dc
        if cnt >= WIN_LEN:
            return True
    return False


def valid_moves(board):
    rs, cs = np.where(board == 0)
    return list(zip(rs.tolist(), cs.tolist()))


def board_to_tensor(board: np.ndarray, current_player: int) -> torch.Tensor:
    """3-channel encode giống notebook: [me, opp, side-to-move]."""
    ch0 = (board ==  current_player).astype(np.float32)
    ch1 = (board == -current_player).astype(np.float32)
    ch2 = np.ones_like(ch0) if current_player == 1 else np.zeros_like(ch0)
    t   = torch.from_numpy(np.stack([ch0, ch1, ch2], axis=0))
    return t.to(DEVICE)


def find_winning_move(board, player):
    """Tìm nước thắng ngay / nước cần chặn."""
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r, c] == 0:
                board[r, c] = player
                won = check_win(board, r, c, player)
                board[r, c] = 0
                if won:
                    return (r, c)
    return None

def _masked_softmax(logits, mask):
    logits = logits.copy()
    logits[~mask] = -1e9
    logits -= logits.max()
    p = np.exp(logits) * mask
    s = p.sum()
    return p / s if s > 0 else mask.astype(np.float32) / max(mask.sum(), 1)


def _net_infer(board_np, current_player):
    with torch.no_grad():
        x = board_to_tensor(board_np, current_player).unsqueeze(0)
        logits, v = MODEL(x)
        return logits.squeeze(0).cpu().numpy(), float(v.item())


def candidate_moves(board, radius=MCTS_RADIUS):
    """Limit search to empty cells near existing stones; use center on empty board."""
    stones = np.argwhere(board != 0)
    if len(stones) == 0:
        mid = BOARD_SIZE // 2
        return [(mid, mid)]

    seen = set()
    for r, c in stones:
        for rr in range(max(0, r - radius), min(BOARD_SIZE, r + radius + 1)):
            for cc in range(max(0, c - radius), min(BOARD_SIZE, c + radius + 1)):
                if board[rr, cc] == 0:
                    seen.add((rr, cc))
    return list(seen) if seen else valid_moves(board)


class MCTSNode:
    def __init__(self, prior=0.0, to_play=1):
        self.prior = float(prior)
        self.to_play = to_play
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}

    @property
    def expanded(self):
        return bool(self.children)

    def value(self):
        return self.value_sum / self.visit_count if self.visit_count else 0.0


def _expand_node(node, board, logits):
    moves = candidate_moves(board)
    if not moves:
        return

    mask = np.zeros(N_MOVES, dtype=bool)
    for r, c in moves:
        mask[r * BOARD_SIZE + c] = True

    priors = _masked_softmax(logits, mask)
    next_player = -node.to_play
    for r, c in moves:
        action = r * BOARD_SIZE + c
        node.children[action] = MCTSNode(prior=priors[action], to_play=next_player)


def _select_child(node, c_puct=MCTS_CPUCT):
    parent_visits = max(1, node.visit_count)
    best_action, best_child, best_score = None, None, -float("inf")
    for action, child in node.children.items():
        # Child value is from the opponent perspective, so negate for parent.
        q_score = -child.value()
        u_score = c_puct * child.prior * np.sqrt(parent_visits) / (1 + child.visit_count)
        score = q_score + u_score
        if score > best_score:
            best_action, best_child, best_score = action, child, score
    return best_action, best_child


def _backpropagate(path, value):
    for node in reversed(path):
        node.visit_count += 1
        node.value_sum += value
        value = -value


def mcts_move(board, current_player, temperature=0.3, simulations=MCTS_SIMS):
    """AlphaZero-style MCTS using the network policy as priors and value at leaves."""
    root = MCTSNode(to_play=current_player)
    logits, root_value = _net_infer(board, current_player)
    _expand_node(root, board, logits)

    if not root.children:
        return None, (root_value + 1) / 2

    for _ in range(max(1, simulations)):
        scratch = board.copy()
        node = root
        path = [node]

        while node.expanded:
            parent_player = node.to_play
            action, node = _select_child(node)
            r, c = divmod(action, BOARD_SIZE)
            scratch[r, c] = parent_player
            path.append(node)

            if check_win(scratch, r, c, parent_player):
                value = -1.0  # side to move at child has just lost
                _backpropagate(path, value)
                break
            if not np.any(scratch == 0):
                _backpropagate(path, 0.0)
                break
        else:
            logits, value = _net_infer(scratch, node.to_play)
            _expand_node(node, scratch, logits)
            _backpropagate(path, value)

    actions = np.array(list(root.children.keys()), dtype=np.int64)
    visits = np.array([root.children[a].visit_count for a in actions], dtype=np.float64)

    if temperature < 1e-2:
        chosen = int(actions[np.argmax(visits)])
    else:
        weights = visits ** (1.0 / temperature)
        if weights.sum() <= 0:
            weights = np.array([root.children[a].prior for a in actions], dtype=np.float64)
        weights = weights / weights.sum()
        chosen = int(np.random.choice(actions, p=weights))

    win_prob = (root.value() + 1) / 2
    return divmod(chosen, BOARD_SIZE), float(win_prob)


# ── Game state ────────────────────────────────────────────────────────────────

SESSIONS = {}
SESSIONS_LOCK = Lock()

def make_game(mode="human_vs_ai", first_player="human"):
    human_player = 1 if first_player == "human" else -1
    return {
        "board": empty_board(),
        "over": False,
        "winner": None,
        "moves": [],
        "mode": mode,
        "first_player": first_player,
        "human_player": human_player,
        "ai_player": -human_player,
        "current_player": 1,
        "lock": Lock(),
    }

def reset_game(game, mode="human_vs_ai", first_player="human"):
    human_player = 1 if first_player == "human" else -1
    game["board"]          = empty_board()
    game["over"]           = False
    game["winner"]         = None
    game["moves"]          = []
    game["mode"]           = mode
    game["first_player"]   = first_player
    game["human_player"]   = human_player
    game["ai_player"]      = -human_player
    game["current_player"] = 1   # black always starts

def create_session(mode="human_vs_ai", first_player="human"):
    session_id = uuid4().hex
    SESSIONS[session_id] = make_game(mode, first_player)
    return session_id, SESSIONS[session_id]

def get_session(session_id):
    if not session_id:
        return None
    with SESSIONS_LOCK:
        return SESSIONS.get(session_id)

def get_or_create_session(session_id=None, mode="human_vs_ai", first_player="human"):
    with SESSIONS_LOCK:
        if session_id and session_id in SESSIONS:
            return session_id, SESSIONS[session_id], False
        new_session_id, game = create_session(mode, first_player)
        return new_session_id, game, True

# ── AI move (rule override + MCTS) ────────────────────────────────────────────

def ai_move(board, temperature=0.0, current_player=-1, simulations=MCTS_SIMS, **_):
    """Pick a move for *current_player* (1 or -1).  Returns ((r,c), win_prob)."""
    vmoves = valid_moves(board)
    if not vmoves:
        return None, 0.5

    winning = find_winning_move(board, current_player)
    if winning is not None:
        return winning, 1.0

    blocking = find_winning_move(board, -current_player)
    if blocking is not None:
        return blocking, 0.5

    if AI_USE_MCTS:
        return mcts_move(board, current_player, temperature=temperature, simulations=simulations)

    logits, value = _net_infer(board, current_player)

    mask = (board.reshape(-1) == 0)
    probs = _masked_softmax(logits, mask)

    if temperature < 1e-2:
        idx = int(np.argmax(probs))
    else:
        probs = probs ** (1.0 / temperature)
        probs /= probs.sum()
        idx = int(np.random.choice(N_MOVES, p=probs))

    r, c     = divmod(idx, BOARD_SIZE)
    win_prob = (value + 1) / 2   # tanh [-1,1] → [0,1]
    return (r, c), win_prob

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_file(Path("index.html"))


@app.route("/api/new_game", methods=["POST"])
def new_game():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "human_vs_ai")
    first_player = data.get("first_player", "human")
    session_id = data.get("session_id")
    mcts_sims = int(data.get("mcts_sims", MCTS_SIMS))
    if mode not in ("human_vs_ai", "ai_vs_ai"):
        mode = "human_vs_ai"
    if first_player not in ("human", "ai"):
        first_player = "human"
    if mode == "ai_vs_ai":
        first_player = "ai"
    session_id, game, _ = get_or_create_session(session_id, mode, first_player)
    with game["lock"]:
        reset_game(game, mode, first_player)
        board = game["board"]
        ai_move_payload = None
        win_prob = 0.5

        if mode == "human_vs_ai" and first_player == "ai":
            ai_pos, win_prob = ai_move(board, current_player=game["ai_player"], simulations=mcts_sims)
            if ai_pos is not None:
                ar, ac = ai_pos
                board[ar, ac] = game["ai_player"]
                game["moves"].append({"player": "ai", "row": ar, "col": ac})
                ai_move_payload = {"row": ar, "col": ac}
                game["current_player"] = game["human_player"]

    return jsonify({
        "status": "ok",
        "session_id": session_id,
        "board": board.tolist(),
        "mode": mode,
        "first_player": first_player,
        "human_player": game["human_player"],
        "ai_player": game["ai_player"],
        "ai_move": ai_move_payload,
        "win_prob": win_prob,
    })


@app.route("/api/move", methods=["POST"])
def move():
    data        = request.get_json(silent=True) or {}
    session_id  = data.get("session_id")
    r, c        = int(data["row"]), int(data["col"])
    mcts_sims   = int(data.get("mcts_sims", MCTS_SIMS))
    game        = get_session(session_id)

    if game is None:
        return jsonify({"error": "Session not found. Start a new game."}), 404

    with game["lock"]:
        if game["over"]:
            return jsonify({"error": "Game is already over"}), 400

        board = game["board"]
        human_player = game.get("human_player", 1)
        ai_player = game.get("ai_player", -1)
        if game.get("current_player", human_player) != human_player:
            return jsonify({"error": "It is not the human player's turn"}), 400
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE) or board[r, c] != 0:
            return jsonify({"error": "Invalid move"}), 400

        board[r, c] = human_player
        game["moves"].append({"player": "human", "row": r, "col": c})
        game["current_player"] = ai_player

        if check_win(board, r, c, human_player):
            game["over"] = True; game["winner"] = "human"
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": "human", "ai_move": None, "win_prob": 0.0})

        if not valid_moves(board):
            game["over"] = True; game["winner"] = "draw"
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": "draw", "ai_move": None, "win_prob": 0.5})

        # AI move
        ai_pos, win_prob = ai_move(board, simulations=mcts_sims, current_player=ai_player)
        if ai_pos is None:
            game["over"] = True; game["winner"] = "draw"
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": "draw", "ai_move": None, "win_prob": 0.5})

        ar, ac = ai_pos
        board[ar, ac] = ai_player
        game["moves"].append({"player": "ai", "row": ar, "col": ac})
        game["current_player"] = human_player

        if check_win(board, ar, ac, ai_player):
            game["over"] = True; game["winner"] = "ai"
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": "ai", "ai_move": {"row": ar, "col": ac},
                            "win_prob": win_prob})

        return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": False, "winner": None,
                        "ai_move": {"row": ar, "col": ac}, "win_prob": win_prob})


@app.route("/api/status", methods=["GET"])
def status():
    info = {
        "model":      "PolicyValueNet",
        "device":     str(DEVICE),
        "board_size": BOARD_SIZE,
        "channels":   MODEL.channels,
        "blocks":     MODEL.blocks,
        "sessions":   len(SESSIONS),
        "mcts":        AI_USE_MCTS,
        "mcts_sims":   MCTS_SIMS,
        "mcts_cpuct":  MCTS_CPUCT,
        "mcts_radius": MCTS_RADIUS,
    }
    ckpt_found = next((str(p) for p in CKPT_CANDIDATES if p.exists()), None)
    if ckpt_found:
        info["checkpoint"] = ckpt_found
    return jsonify(info)


# ── AI vs AI step ─────────────────────────────────────────────────────────────

@app.route("/api/ai_step", methods=["POST"])
def ai_step():
    """Advance one move in ai_vs_ai mode.  The server tracks whose turn it is."""
    data        = request.get_json(silent=True) or {}
    session_id  = data.get("session_id")
    mcts_sims   = int(data.get("mcts_sims", MCTS_SIMS))
    game        = get_session(session_id)

    if game is None:
        return jsonify({"error": "Session not found. Start a new game."}), 404

    with game["lock"]:
        if game["mode"] != "ai_vs_ai":
            return jsonify({"error": "Not in ai_vs_ai mode"}), 400
        if game["over"]:
            return jsonify({"error": "Game is already over"}), 400

        board  = game["board"]
        player = game["current_player"]           # 1 or -1
        label  = "ai_1" if player == 1 else "ai_2"

        pos, win_prob = ai_move(board, simulations=mcts_sims, current_player=player)
        if pos is None:
            game["over"] = True; game["winner"] = "draw"
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": "draw", "ai_move": None,
                            "player": label, "win_prob": 0.5})

        r, c = pos
        board[r, c] = player
        game["moves"].append({"player": label, "row": r, "col": c})

        if check_win(board, r, c, player):
            game["over"] = True; game["winner"] = label
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": label,
                            "ai_move": {"row": r, "col": c},
                            "player": label, "win_prob": win_prob})

        if not valid_moves(board):
            game["over"] = True; game["winner"] = "draw"
            return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": True,
                            "winner": "draw",
                            "ai_move": {"row": r, "col": c},
                            "player": label, "win_prob": win_prob})

        # Flip turn
        game["current_player"] = -player

        return jsonify({"session_id": session_id, "board": board.tolist(), "game_over": False, "winner": None,
                        "ai_move": {"row": r, "col": c},
                        "player": label, "win_prob": win_prob})


# ── MCTS Trace endpoint ───────────────────────────────────────────────────────

@app.route("/api/mcts_trace", methods=["POST"])
def mcts_trace():
    """
    Run an instrumented MCTS search and return the event list as JSON.

    POST body (all optional):
      session_id  – existing session to use for board state
      board       – 15×15 flat/nested list (overrides session board)
      player      – 1 or -1 (default -1 = AI)
      simulations – override MCTS_SIMS
      max_depth   – tracer max_depth (default 3)
      top_k       – tracer top_k_children (default 5)
      record_every– tracer record_every (default 1)
      max_events  – tracer max_events (default 2000)
    """
    try:
        from mcts_debug import MctsTraceConfig, MctsTracer, mcts_search_traced
    except ImportError as exc:
        return jsonify({"error": f"mcts_debug.py not found: {exc}"}), 500

    data = request.get_json(silent=True) or {}

    # --- resolve board state ---
    board_np = None
    session_id = data.get("session_id")
    game = get_session(session_id) if session_id else None
    if game:
        with game["lock"]:
            board_np = game["board"].copy()
            player = game["current_player"]
    if board_np is None:
        raw = data.get("board")
        if raw:
            board_np = np.array(raw, dtype=np.int8).reshape(BOARD_SIZE, BOARD_SIZE)
        else:
            board_np = empty_board()
        player = int(data.get("player", -1))

    sims        = int(data.get("simulations", MCTS_SIMS))
    temperature = float(data.get("temperature", 0.3))

    cfg = MctsTraceConfig(
        enabled       = True,
        max_depth     = int(data.get("max_depth",    3)),
        top_k_children= int(data.get("top_k",        5)),
        record_every  = int(data.get("record_every", 1)),
        max_events    = int(data.get("max_events", 2000)),
    )
    tracer = MctsTracer(cfg)

    try:
        move, win_prob = mcts_search_traced(
            board              = board_np,
            current_player     = player,
            model_infer_fn     = _net_infer,
            candidate_moves_fn = candidate_moves,
            check_win_fn       = check_win,
            board_size         = BOARD_SIZE,
            c_puct             = MCTS_CPUCT,
            simulations        = sims,
            temperature        = temperature,
            tracer             = tracer,
        )
    except Exception as exc:
        import traceback
        return jsonify({"error": str(exc), "traceback": traceback.format_exc()}), 500

    result = {
        "events":      tracer.events,
        "n_events":    len(tracer.events),
        "move":        list(move) if move else None,
        "win_prob":    win_prob,
        "simulations": sims,
        "root_player": player,   # who moves at root (1 or -1); needed by board visualiser
    }
    return jsonify(result)


# ── Debug HTML page ───────────────────────────────────────────────────────────

@app.route("/debug")
def debug_page():
    from pathlib import Path
    p = Path("mcts_debug.html")
    if p.exists():
        return send_file(p)
    return "<h2>mcts_debug.html not found</h2><p>Make sure it is in the same directory as server.py.</p>", 404


if __name__ == "__main__":
    print(f"Starting Gomoku AI server on http://localhost:5000  (device={DEVICE})")
    print(f"  MCTS debug UI  → http://localhost:5000/debug")
    print(f"  MCTS trace API → POST http://localhost:5000/api/mcts_trace")
    app.run(debug=False, host="0.0.0.0", port=5000)
