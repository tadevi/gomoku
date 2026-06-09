# Caro2 — Gomoku/Caro AI Website

This folder clones the playable Caro website logic from `/Users/kiet.lt/Desktop/caro` and adjusts the backend model defaults to match `/Users/kiet.lt/Downloads/gomoku-imitation-v2.ipynb`:

- 15×15 board
- 3-channel encode: `[me, opp, side-to-move]`
- `PolicyValueNet` with 128 channels and **5 residual blocks**
- BatchNorm momentum `0.01`
- Policy head: 225 moves
- Value head: LeakyReLU(0.1) + tanh

## Files

- `server.py` — Flask API, session/game logic, rule overrides, MCTS, model loading
- `index.html` — browser UI copied from the original Caro site
- `requirements.txt` — Python dependencies

## Model checkpoint

Put the checkpoint exported by `gomoku-imitation-v2.ipynb` at:

```text
/Users/kiet.lt/Desktop/caro2/imit_best.pt
```

The server first tries to load `imit_best.pt`. If the checkpoint contains `cfg = {"channels": 128, "blocks": 5, ...}`, that architecture is used automatically. If no checkpoint exists, the server starts with random weights so the website still runs, but the AI will not be trained.

## Run

```bash
cd /Users/kiet.lt/Desktop/caro2
python3 -m pip install -r requirements.txt
python3 server.py
```

Then open <http://localhost:5000>.

Optional runtime knobs:

```bash
AI_USE_MCTS=1 MCTS_SIMS=96 MCTS_CPUCT=1.5 MCTS_RADIUS=2 python3 server.py
```
