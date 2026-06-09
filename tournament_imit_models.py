#!/usr/bin/env python3
"""Round-robin evaluator for imit_best.pt backup models.

Default tournament:
  - models: imit_best.pt and imit_best.pt.bak[N]
  - every pair plays 10 seeded random center-7x7 openings
  - both colors are played for every opening
  - each move uses 200 MCTS simulations plus immediate win/block shortcuts

Example:
    python3 tournament_imit_models.py

Useful faster smoke test:
    python3 tournament_imit_models.py --sims 20 --openings 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BOARD_SIZE = 15
WIN_LEN = 5
N_MOVES = BOARD_SIZE * BOARD_SIZE
BN_MOMENTUM = 0.01

Move = Tuple[int, int]


# ── Model architecture, matching server.py / notebooks ───────────────────────

class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch, momentum=BN_MOMENTUM)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch, momentum=BN_MOMENTUM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, channels: int = 160, blocks: int = 5):
        super().__init__()
        self.channels = channels
        self.blocks = blocks
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.p_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(2, momentum=BN_MOMENTUM)
        self.p_fc = nn.Linear(2 * BOARD_SIZE * BOARD_SIZE, N_MOVES)
        self.v_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(1, momentum=BN_MOMENTUM)
        self.v_fc1 = nn.Linear(BOARD_SIZE * BOARD_SIZE, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.tower(self.stem(x))
        p = F.relu(self.p_bn(self.p_conv(x)))
        p = self.p_fc(p.flatten(1))
        v = F.relu(self.v_bn(self.v_conv(x)))
        v = F.leaky_relu(self.v_fc1(v.flatten(1)), 0.1)
        v = torch.tanh(self.v_fc2(v)).squeeze(-1)
        return p, v


def strip_compile_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    return sd


def detect_channels(sd: Dict[str, torch.Tensor]) -> int:
    key = "stem.0.weight"
    return int(sd[key].shape[0]) if key in sd else 160


def detect_blocks(sd: Dict[str, torch.Tensor]) -> int:
    indices = set()
    for k in sd:
        if k.startswith("tower."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                indices.add(int(parts[1]))
    return max(indices) + 1 if indices else 5


def state_dict_from_checkpoint(ckpt: object) -> Tuple[Dict[str, torch.Tensor], Dict[str, int], str]:
    """Return (state_dict, architecture, human_info)."""
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)!r}")

    if "net_state" in ckpt:
        sd = strip_compile_prefix(ckpt["net_state"])
        cfg = dict(ckpt.get("cfg", {}))
        arch = {
            "channels": int(cfg.get("channels", detect_channels(sd))),
            "blocks": int(cfg.get("blocks", detect_blocks(sd))),
        }
        epoch = ckpt.get("epoch", "?")
        val_loss = ckpt.get("val_loss", None)
        loss_s = f", val_loss={val_loss:.4f}" if isinstance(val_loss, (int, float)) else ""
        return sd, arch, f"phase1 epoch={epoch}{loss_s}"

    if "best_net_state" in ckpt:
        sd = strip_compile_prefix(ckpt["best_net_state"])
        cfg = dict(ckpt.get("net_arch", {}))
        arch = {
            "channels": int(cfg.get("channels", detect_channels(sd))),
            "blocks": int(cfg.get("blocks", detect_blocks(sd))),
        }
        iteration = ckpt.get("iteration", "?")
        return sd, arch, f"phase2 iteration={iteration}"

    # Raw state_dict saved as a dict.
    sd = strip_compile_prefix(ckpt)  # type: ignore[arg-type]
    arch = {"channels": detect_channels(sd), "blocks": detect_blocks(sd)}
    return sd, arch, "raw state_dict"


@dataclass
class PlayerModel:
    name: str
    path: Path
    model: PolicyValueNet
    device: torch.device
    info: str
    infer_calls: int = 0

    @torch.no_grad()
    def infer(self, board: np.ndarray, current_player: int) -> Tuple[np.ndarray, float]:
        self.infer_calls += 1
        x = board_to_tensor(board, current_player, self.device).unsqueeze(0)
        logits, value = self.model(x)
        return logits.squeeze(0).detach().cpu().numpy(), float(value.item())


def load_player_model(path: Path, device: torch.device) -> PlayerModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state_dict, arch, info = state_dict_from_checkpoint(ckpt)
    model = PolicyValueNet(**arch).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return PlayerModel(name=path.name, path=path, model=model, device=device, info=f"{info}, arch={arch}")


# ── Game helpers ──────────────────────────────────────────────────────────────

def empty_board() -> np.ndarray:
    return np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)


def board_to_tensor(board: np.ndarray, current_player: int, device: torch.device) -> torch.Tensor:
    ch0 = (board == current_player).astype(np.float32)
    ch1 = (board == -current_player).astype(np.float32)
    ch2 = np.ones_like(ch0) if current_player == 1 else np.zeros_like(ch0)
    return torch.from_numpy(np.stack([ch0, ch1, ch2], axis=0)).to(device)


def check_win(board: np.ndarray, r: int, c: int, player: int) -> bool:
    for dr, dc in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        count = 1
        rr, cc = r + dr, c + dc
        while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == player:
            count += 1
            rr += dr
            cc += dc
        rr, cc = r - dr, c - dc
        while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == player:
            count += 1
            rr -= dr
            cc -= dc
        if count >= WIN_LEN:
            return True
    return False


def valid_moves(board: np.ndarray) -> List[Move]:
    rs, cs = np.where(board == 0)
    return list(zip(rs.tolist(), cs.tolist()))


def find_winning_move(board: np.ndarray, player: int) -> Optional[Move]:
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r, c] != 0:
                continue
            board[r, c] = player
            won = check_win(board, r, c, player)
            board[r, c] = 0
            if won:
                return (r, c)
    return None


def candidate_moves(board: np.ndarray, radius: int) -> List[Move]:
    stones = np.argwhere(board != 0)
    if len(stones) == 0:
        mid = BOARD_SIZE // 2
        return [(mid, mid)]

    seen = set()
    for r, c in stones:
        for rr in range(max(0, int(r) - radius), min(BOARD_SIZE, int(r) + radius + 1)):
            for cc in range(max(0, int(c) - radius), min(BOARD_SIZE, int(c) + radius + 1)):
                if board[rr, cc] == 0:
                    seen.add((rr, cc))
    return list(seen) if seen else valid_moves(board)


def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64, copy=True)
    logits[~mask] = -1e9
    logits -= logits.max()
    probs = np.exp(logits) * mask
    total = probs.sum()
    if total <= 0:
        return mask.astype(np.float64) / max(int(mask.sum()), 1)
    return probs / total


# ── MCTS ──────────────────────────────────────────────────────────────────────

class MCTSNode:
    def __init__(self, prior: float = 0.0, to_play: int = 1):
        self.prior = float(prior)
        self.to_play = int(to_play)
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, MCTSNode] = {}

    @property
    def expanded(self) -> bool:
        return bool(self.children)

    def value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count else 0.0


def expand_node(node: MCTSNode, board: np.ndarray, logits: np.ndarray, radius: int) -> None:
    moves = candidate_moves(board, radius)
    if not moves:
        return

    mask = np.zeros(N_MOVES, dtype=bool)
    for r, c in moves:
        mask[r * BOARD_SIZE + c] = True

    priors = masked_softmax(logits, mask)
    next_player = -node.to_play
    for r, c in moves:
        action = r * BOARD_SIZE + c
        node.children[action] = MCTSNode(prior=float(priors[action]), to_play=next_player)


def select_child(node: MCTSNode, c_puct: float) -> Tuple[int, MCTSNode]:
    parent_visits = max(1, node.visit_count)
    best_action: Optional[int] = None
    best_child: Optional[MCTSNode] = None
    best_score = -float("inf")
    for action, child in node.children.items():
        q_score = -child.value()  # child value is from the opponent perspective
        u_score = c_puct * child.prior * math.sqrt(parent_visits) / (1 + child.visit_count)
        score = q_score + u_score
        if score > best_score:
            best_action = action
            best_child = child
            best_score = score
    if best_action is None or best_child is None:
        raise RuntimeError("select_child called on a node without children")
    return best_action, best_child


def backpropagate(path: Sequence[MCTSNode], value: float) -> None:
    for node in reversed(path):
        node.visit_count += 1
        node.value_sum += value
        value = -value


def mcts_move(
    player_model: PlayerModel,
    board: np.ndarray,
    current_player: int,
    simulations: int,
    c_puct: float,
    radius: int,
    temperature: float,
) -> Optional[Move]:
    root = MCTSNode(to_play=current_player)
    logits, _root_value = player_model.infer(board, current_player)
    expand_node(root, board, logits, radius)
    if not root.children:
        return None

    for _ in range(max(1, simulations)):
        scratch = board.copy()
        node = root
        path = [node]

        while node.expanded:
            parent_player = node.to_play
            action, node = select_child(node, c_puct)
            r, c = divmod(action, BOARD_SIZE)
            scratch[r, c] = parent_player
            path.append(node)

            if check_win(scratch, r, c, parent_player):
                backpropagate(path, -1.0)  # side to move at child just lost
                break
            if not np.any(scratch == 0):
                backpropagate(path, 0.0)
                break
        else:
            logits, value = player_model.infer(scratch, node.to_play)
            expand_node(node, scratch, logits, radius)
            backpropagate(path, value)

    actions = np.array(list(root.children.keys()), dtype=np.int64)
    visits = np.array([root.children[int(a)].visit_count for a in actions], dtype=np.float64)
    if temperature < 1e-2:
        chosen = int(actions[np.argmax(visits)])
    else:
        weights = visits ** (1.0 / temperature)
        if weights.sum() <= 0:
            weights = np.array([root.children[int(a)].prior for a in actions], dtype=np.float64)
        weights = weights / weights.sum()
        chosen = int(np.random.choice(actions, p=weights))
    return divmod(chosen, BOARD_SIZE)


def choose_move(
    player_model: PlayerModel,
    board: np.ndarray,
    current_player: int,
    simulations: int,
    c_puct: float,
    radius: int,
    temperature: float,
) -> Optional[Move]:
    if not np.any(board == 0):
        return None

    winning = find_winning_move(board, current_player)
    if winning is not None:
        return winning

    blocking = find_winning_move(board, -current_player)
    if blocking is not None:
        return blocking

    return mcts_move(player_model, board, current_player, simulations, c_puct, radius, temperature)


# ── Tournament ────────────────────────────────────────────────────────────────

@dataclass
class Standing:
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    points: float = 0.0
    as_black: int = 0
    as_white: int = 0
    moves_total: int = 0

    @property
    def score_rate(self) -> float:
        return self.points / self.games if self.games else 0.0


@dataclass
class GameResult:
    black: str
    white: str
    opening_index: int
    winner: int  # 1 black, -1 white, 0 draw
    moves: int
    opening_moves: List[Move]
    elapsed_sec: float


def natural_model_key(path: Path) -> Tuple[int, int, str]:
    # imit_best.pt first, then imit_best.pt.bak, then imit_best.pt.bak2, ...
    if path.name == "imit_best.pt":
        return (0, 0, path.name)
    m = re.fullmatch(r"imit_best\.pt\.bak(\d*)", path.name)
    if m:
        suffix = m.group(1)
        return (1, int(suffix) if suffix else 1, path.name)
    return (2, 0, path.name)


def find_imit_models(root: Path, pattern: str) -> List[Path]:
    paths = []
    for path in root.glob(pattern):
        if path.is_file() and (path.name == "imit_best.pt" or re.fullmatch(r"imit_best\.pt\.bak\d*", path.name)):
            paths.append(path)
    return sorted(paths, key=natural_model_key)


def generate_openings(n_openings: int, opening_plies: int, seed: int) -> List[Tuple[np.ndarray, List[Move], int]]:
    """Generate seeded openings from random legal cells in the center 7x7.

    Returns (board, move_list, next_player).  Stones alternate from black/player 1.
    """
    rng = np.random.default_rng(seed)
    center = BOARD_SIZE // 2
    lo = center - 3
    hi = center + 3
    center_cells = [(r, c) for r in range(lo, hi + 1) for c in range(lo, hi + 1)]

    openings: List[Tuple[np.ndarray, List[Move], int]] = []
    seen = set()
    attempts = 0
    while len(openings) < n_openings:
        attempts += 1
        if attempts > n_openings * 1000:
            raise RuntimeError("Could not generate enough unique openings")

        board = empty_board()
        moves: List[Move] = []
        player = 1
        available = center_cells.copy()
        for _ in range(opening_plies):
            idx = int(rng.integers(len(available)))
            r, c = available.pop(idx)
            board[r, c] = player
            moves.append((r, c))
            player = -player

        key = tuple(moves)
        if key in seen:
            continue
        seen.add(key)
        openings.append((board, moves, player))
    return openings


def play_game(
    black: PlayerModel,
    white: PlayerModel,
    opening_board: np.ndarray,
    next_player: int,
    simulations: int,
    c_puct: float,
    radius: int,
    temperature: float,
    max_moves: int,
) -> Tuple[int, int]:
    board = opening_board.copy()
    current_player = next_player
    moves_played = int(np.count_nonzero(board))

    # Opening is normally too short to be terminal, but keep this safe for custom plies.
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            p = int(board[r, c])
            if p and check_win(board, r, c, p):
                return p, moves_played

    while moves_played < max_moves and np.any(board == 0):
        model = black if current_player == 1 else white
        move = choose_move(model, board, current_player, simulations, c_puct, radius, temperature)
        if move is None:
            return 0, moves_played
        r, c = move
        if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE) or board[r, c] != 0:
            raise RuntimeError(f"Illegal move from {model.name}: {(r, c)}")

        board[r, c] = current_player
        moves_played += 1
        if check_win(board, r, c, current_player):
            return current_player, moves_played
        current_player = -current_player

    return 0, moves_played


def update_standings(standings: Dict[str, Standing], result: GameResult) -> None:
    black_s = standings[result.black]
    white_s = standings[result.white]
    black_s.games += 1
    white_s.games += 1
    black_s.as_black += 1
    white_s.as_white += 1
    black_s.moves_total += result.moves
    white_s.moves_total += result.moves

    if result.winner == 1:
        black_s.wins += 1
        white_s.losses += 1
        black_s.points += 1.0
    elif result.winner == -1:
        white_s.wins += 1
        black_s.losses += 1
        white_s.points += 1.0
    else:
        black_s.draws += 1
        white_s.draws += 1
        black_s.points += 0.5
        white_s.points += 0.5


def result_to_row(result: GameResult) -> Dict[str, object]:
    return {
        "black": result.black,
        "white": result.white,
        "opening_index": result.opening_index,
        "winner": result.winner,
        "winner_name": result.black if result.winner == 1 else result.white if result.winner == -1 else "draw",
        "moves": result.moves,
        "opening_moves": " ".join(f"{r},{c}" for r, c in result.opening_moves),
        "elapsed_sec": f"{result.elapsed_sec:.3f}",
    }


def print_standings(standings: Dict[str, Standing]) -> None:
    ranked = sorted(standings.items(), key=lambda kv: (-kv[1].score_rate, -kv[1].points, kv[0]))
    print("\n=== Standings ===")
    print(f"{'#':>2}  {'model':<22} {'pts':>6} {'games':>5} {'score%':>7} {'W-D-L':>11} {'B/W':>9} {'avg_moves':>9}")
    for rank, (name, s) in enumerate(ranked, 1):
        avg_moves = s.moves_total / s.games if s.games else 0.0
        wdl = f"{s.wins}-{s.draws}-{s.losses}"
        bw = f"{s.as_black}/{s.as_white}"
        print(f"{rank:>2}  {name:<22} {s.points:>6.1f} {s.games:>5} {100*s.score_rate:>6.1f}% {wdl:>11} {bw:>9} {avg_moves:>9.1f}")
    if ranked:
        print(f"\nStrongest by score rate: {ranked[0][0]} ({100*ranked[0][1].score_rate:.1f}%)")


def save_outputs(out_prefix: Path, standings: Dict[str, Standing], results: List[GameResult]) -> None:
    csv_path = out_prefix.with_suffix(".games.csv")
    json_path = out_prefix.with_suffix(".summary.json")

    with csv_path.open("w", newline="") as f:
        fieldnames = ["black", "white", "opening_index", "winner", "winner_name", "moves", "opening_moves", "elapsed_sec"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result_to_row(result))

    ranked = sorted(standings.items(), key=lambda kv: (-kv[1].score_rate, -kv[1].points, kv[0]))
    payload = {
        "strongest": ranked[0][0] if ranked else None,
        "standings": [
            {
                "model": name,
                "games": s.games,
                "wins": s.wins,
                "draws": s.draws,
                "losses": s.losses,
                "points": s.points,
                "score_rate": s.score_rate,
                "as_black": s.as_black,
                "as_white": s.as_white,
                "avg_moves": s.moves_total / s.games if s.games else 0.0,
            }
            for name, s in ranked
        ],
        "games_csv": str(csv_path),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved games:   {csv_path}")
    print(f"Saved summary: {json_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Find strongest imit_best.pt backup model by MCTS round-robin.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Directory containing imit_best.pt files")
    parser.add_argument("--pattern", default="imit_best.pt*", help="Glob pattern under --root")
    parser.add_argument("--sims", type=int, default=200, help="MCTS simulations per move")
    parser.add_argument("--openings", type=int, default=10, help="Number of random center-7x7 openings per pair")
    parser.add_argument("--opening-plies", type=int, default=4, help="Random plies per opening before models take over")
    parser.add_argument("--seed", type=int, default=42, help="Opening RNG seed")
    parser.add_argument("--c-puct", type=float, default=1.25, help="MCTS exploration constant")
    parser.add_argument("--radius", type=int, default=3, help="MCTS candidate move radius around stones")
    parser.add_argument("--temperature", type=float, default=0.0, help="Root visit sampling temperature; 0 = deterministic argmax")
    parser.add_argument("--max-moves", type=int, default=N_MOVES, help="Declare draw after this many total board moves")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Torch device")
    parser.add_argument("--out-prefix", type=Path, default=Path("imit_tournament"), help="Output prefix for CSV/JSON")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.set_grad_enabled(False)

    device = choose_device(args.device)
    model_paths = find_imit_models(args.root, args.pattern)
    if len(model_paths) < 2:
        raise SystemExit(f"Need at least 2 models, found {len(model_paths)} under {args.root} matching {args.pattern!r}")

    games_total = (len(model_paths) * (len(model_paths) - 1) // 2) * args.openings * 2
    print(f"Device: {device}")
    print(f"Models: {len(model_paths)}")
    print(f"Tournament: {args.sims} sims, {args.openings} openings x 2 colors per pair = {games_total} games")

    models = []
    for path in model_paths:
        player = load_player_model(path, device)
        models.append(player)
        print(f"  - {player.name}: {player.info}")

    openings = generate_openings(args.openings, args.opening_plies, args.seed)
    print(f"Openings: {len(openings)} random center-7x7 openings, {args.opening_plies} plies each, seed={args.seed}")

    standings = {m.name: Standing() for m in models}
    results: List[GameResult] = []
    game_no = 0
    start_all = time.perf_counter()

    for i, model_a in enumerate(models):
        for model_b in models[i + 1:]:
            for opening_idx, (opening_board, opening_moves, next_player) in enumerate(openings):
                for black, white in [(model_a, model_b), (model_b, model_a)]:
                    game_no += 1
                    t0 = time.perf_counter()
                    winner, moves = play_game(
                        black=black,
                        white=white,
                        opening_board=opening_board,
                        next_player=next_player,
                        simulations=args.sims,
                        c_puct=args.c_puct,
                        radius=args.radius,
                        temperature=args.temperature,
                        max_moves=args.max_moves,
                    )
                    elapsed = time.perf_counter() - t0
                    result = GameResult(
                        black=black.name,
                        white=white.name,
                        opening_index=opening_idx,
                        winner=winner,
                        moves=moves,
                        opening_moves=list(opening_moves),
                        elapsed_sec=elapsed,
                    )
                    results.append(result)
                    update_standings(standings, result)

                    winner_name = black.name if winner == 1 else white.name if winner == -1 else "draw"
                    print(
                        f"[{game_no:>4}/{games_total}] {black.name} (B) vs {white.name} (W) "
                        f"open={opening_idx:02d} winner={winner_name} moves={moves} time={elapsed:.1f}s",
                        flush=True,
                    )

            # Show incremental ranking after each pair finishes.
            print_standings(standings)

    total_elapsed = time.perf_counter() - start_all
    print(f"\nTotal time: {total_elapsed/60:.1f} min")
    print_standings(standings)
    save_outputs(args.out_prefix, standings, results)

    print("\nInference calls:")
    for m in models:
        print(f"  {m.name}: {m.infer_calls:,}")


if __name__ == "__main__":
    main()
