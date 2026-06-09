#!/usr/bin/env python3
"""Compare two MCTS simulation counts using the same Gomoku model.

This is similar to tournament_imit_models.py, but instead of comparing multiple
model checkpoints it loads one model and pits two agents against each other:
  - model + --sims1 simulations per move
  - model + --sims2 simulations per move

Each opening is played twice, swapping black/white, so color advantage is
balanced.

Examples:
    python3 compare_sims.py --model imit_best.pt --sims1 100 --sims2 200
    python3 compare_sims.py --model imit_best.pt.bak9 --sims1 50 --sims2 200 --openings 3
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from tournament_imit_models import (
    N_MOVES,
    Move,
    PlayerModel,
    Standing,
    choose_device,
    choose_move,
    check_win,
    empty_board,
    generate_openings,
    load_player_model,
    print_standings,
    update_standings,
)


@dataclass
class SimGameResult:
    black: str
    white: str
    black_sims: int
    white_sims: int
    opening_index: int
    winner: int  # 1 black, -1 white, 0 draw
    moves: int
    opening_moves: List[Move]
    elapsed_sec: float


def clone_player_for_sims(base: PlayerModel, sims: int, label: str) -> PlayerModel:
    """Create a logical player sharing the loaded net but with separate stats/name."""
    return PlayerModel(
        name=f"{label}:{base.path.name}@{sims}sims",
        path=base.path,
        model=base.model,
        device=base.device,
        info=f"{base.info}, sims={sims}",
    )


def play_game_with_sims(
    black: PlayerModel,
    white: PlayerModel,
    black_sims: int,
    white_sims: int,
    opening_board: np.ndarray,
    next_player: int,
    c_puct: float,
    radius: int,
    temperature: float,
    max_moves: int,
) -> Tuple[int, int]:
    board = opening_board.copy()
    current_player = next_player
    moves_played = int(np.count_nonzero(board))

    # Opening is normally too short to be terminal, but keep this safe for custom plies.
    for r in range(board.shape[0]):
        for c in range(board.shape[1]):
            p = int(board[r, c])
            if p and check_win(board, r, c, p):
                return p, moves_played

    while moves_played < max_moves and np.any(board == 0):
        model = black if current_player == 1 else white
        simulations = black_sims if current_player == 1 else white_sims
        move = choose_move(model, board, current_player, simulations, c_puct, radius, temperature)
        if move is None:
            return 0, moves_played
        r, c = move
        if not (0 <= r < board.shape[0] and 0 <= c < board.shape[1]) or board[r, c] != 0:
            raise RuntimeError(f"Illegal move from {model.name}: {(r, c)}")

        board[r, c] = current_player
        moves_played += 1
        if check_win(board, r, c, current_player):
            return current_player, moves_played
        current_player = -current_player

    return 0, moves_played


def result_to_row(result: SimGameResult) -> Dict[str, object]:
    return {
        "black": result.black,
        "white": result.white,
        "black_sims": result.black_sims,
        "white_sims": result.white_sims,
        "opening_index": result.opening_index,
        "winner": result.winner,
        "winner_name": result.black if result.winner == 1 else result.white if result.winner == -1 else "draw",
        "moves": result.moves,
        "opening_moves": " ".join(f"{r},{c}" for r, c in result.opening_moves),
        "elapsed_sec": f"{result.elapsed_sec:.3f}",
    }


def save_outputs(out_prefix: Path, standings: Dict[str, Standing], results: List[SimGameResult]) -> None:
    csv_path = out_prefix.with_suffix(".games.csv")
    json_path = out_prefix.with_suffix(".summary.json")

    with csv_path.open("w", newline="") as f:
        fieldnames = [
            "black",
            "white",
            "black_sims",
            "white_sims",
            "opening_index",
            "winner",
            "winner_name",
            "moves",
            "opening_moves",
            "elapsed_sec",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result_to_row(result))

    ranked = sorted(standings.items(), key=lambda kv: (-kv[1].score_rate, -kv[1].points, kv[0]))
    payload = {
        "strongest": ranked[0][0] if ranked else None,
        "standings": [
            {
                "player": name,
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
    parser = argparse.ArgumentParser(description="Compare two MCTS simulation counts using one model checkpoint.")
    parser.add_argument("--model", type=Path, default=Path("imit_best.pt"), help="Model checkpoint path")
    parser.add_argument("--sims1", type=int, required=True, help="MCTS simulations per move for player 1")
    parser.add_argument("--sims2", type=int, required=True, help="MCTS simulations per move for player 2")
    parser.add_argument("--openings", type=int, default=10, help="Number of random center-7x7 openings")
    parser.add_argument("--opening-plies", type=int, default=4, help="Random plies per opening before agents take over")
    parser.add_argument("--seed", type=int, default=42, help="Opening RNG seed")
    parser.add_argument("--c-puct", type=float, default=1.5, help="MCTS exploration constant")
    parser.add_argument("--radius", type=int, default=3, help="MCTS candidate move radius around stones")
    parser.add_argument("--temperature", type=float, default=0.0, help="Root visit sampling temperature; 0 = deterministic argmax")
    parser.add_argument("--max-moves", type=int, default=N_MOVES, help="Declare draw after this many total board moves")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Torch device")
    parser.add_argument("--out-prefix", type=Path, default=Path("sims_compare"), help="Output prefix for CSV/JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sims1 < 1 or args.sims2 < 1:
        raise SystemExit("--sims1 and --sims2 must be >= 1")
    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}")

    np.random.seed(args.seed)
    torch.set_grad_enabled(False)

    device = choose_device(args.device)
    base = load_player_model(args.model, device)
    player1 = clone_player_for_sims(base, args.sims1, "sims1")
    player2 = clone_player_for_sims(base, args.sims2, "sims2")
    players = [player1, player2]

    games_total = args.openings * 2
    print(f"Device: {device}")
    print(f"Model:  {args.model} ({base.info})")
    print(f"Match:  {player1.name} vs {player2.name}")
    print(f"Games:  {args.openings} openings x 2 colors = {games_total} games")

    openings = generate_openings(args.openings, args.opening_plies, args.seed)
    print(f"Openings: {len(openings)} random center-7x7 openings, {args.opening_plies} plies each, seed={args.seed}")

    standings = {p.name: Standing() for p in players}
    results: List[SimGameResult] = []
    start_all = time.perf_counter()
    game_no = 0

    for opening_idx, (opening_board, opening_moves, next_player) in enumerate(openings):
        for black, white, black_sims, white_sims in [
            (player1, player2, args.sims1, args.sims2),
            (player2, player1, args.sims2, args.sims1),
        ]:
            game_no += 1
            t0 = time.perf_counter()
            winner, moves = play_game_with_sims(
                black=black,
                white=white,
                black_sims=black_sims,
                white_sims=white_sims,
                opening_board=opening_board,
                next_player=next_player,
                c_puct=args.c_puct,
                radius=args.radius,
                temperature=args.temperature,
                max_moves=args.max_moves,
            )
            elapsed = time.perf_counter() - t0
            result = SimGameResult(
                black=black.name,
                white=white.name,
                black_sims=black_sims,
                white_sims=white_sims,
                opening_index=opening_idx,
                winner=winner,
                moves=moves,
                opening_moves=list(opening_moves),
                elapsed_sec=elapsed,
            )
            results.append(result)
            update_standings(standings, result)  # SimGameResult has the fields update_standings needs.

            winner_name = black.name if winner == 1 else white.name if winner == -1 else "draw"
            print(
                f"[{game_no:>4}/{games_total}] {black.name} (B) vs {white.name} (W) "
                f"open={opening_idx:02d} winner={winner_name} moves={moves} time={elapsed:.1f}s",
                flush=True,
            )

    total_elapsed = time.perf_counter() - start_all
    print(f"\nTotal time: {total_elapsed/60:.1f} min")
    print_standings(standings)
    save_outputs(args.out_prefix, standings, results)

    print("\nInference calls:")
    for p in players:
        print(f"  {p.name}: {p.infer_calls:,}")


if __name__ == "__main__":
    main()
