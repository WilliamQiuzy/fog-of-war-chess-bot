"""Which of its moves a strong ladder team plays: a small model fitted to archived games.

For positions of games between teams rated MIN_RATING or more, every legal move gets a few numbers
(the tuned evaluation after it for the mover, capture, check, what the reply could then win by
captures, the piece moved) and a multinomial logit is fitted to the move that was played.
    PYTHONPATH=. python move-model.py GAMES MIN_RATING OUT.npz
"""
import json, math, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

HOME = Path.home()
NAMES = ["eval/100", "capture", "check", "reply wins/100", "pawn", "knight", "bishop", "rook", "queen"]
MAX_MOVES = 112

def one_game(moves: list[str]):
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    weights = pywrap.read_eval_weights(HOME / "fow/runs/eval-v1/eval.json")
    board = FowBoard()
    rng = random.Random(" ".join(moves[:12]))
    out = []
    for ply, uci in enumerate(moves):
        played = chess.Move.from_uci(uci)
        if ply >= 6 and rng.random() < 0.34:
            legal = list(fow_moves(board))
            if played in legal and 2 <= len(legal) <= MAX_MOVES:
                rows = np.zeros((len(legal), len(NAMES)), dtype=np.float32)
                mover = board.turn
                for i, move in enumerate(legal):
                    capture = board.piece_at(move.to_square) is not None or board.is_en_passant(move)
                    piece = board.piece_at(move.from_square).piece_type
                    board.push(move)
                    fen = board.fen()
                    king = board.king(not mover)
                    own = board.king(mover)
                    if own is None or board.is_attacked_by(not mover, own):
                        rows[i, 0] = -30.0  # leaves the king to be taken
                    else:
                        rows[i, 0] = -pywrap.evaluate(fen, weights) / 100.0
                        rows[i, 3] = pywrap.capture_gain(fen) / 100.0
                    rows[i, 1] = capture
                    rows[i, 2] = king is not None and board.is_attacked_by(mover, king)
                    if piece <= 5:
                        rows[i, 3 + piece] = 1.0
                    board.pop()
                rows[:, 0] -= rows[:, 0].max()
                out.append((rows, legal.index(played)))
        board.push(played)
    return out

def collect(games: int, floor: float):
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    picked = []
    for shard in reversed(_shard_paths(HOME / "fow/data/replays", "compact")):
        for record in iter_shard_records(shard):
            if min(rating.get(record.get("whitePlayerId"), 0), rating.get(record.get("blackPlayerId"), 0)) >= floor and len(record["moves"]) >= 20:
                picked.append(record["moves"])
        if len(picked) >= games:
            break
    picked = picked[:games]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one_game, picked, chunksize=8))
    return results

def fit(x, mask, y, columns, steps=60):
    xs = torch.from_numpy(x[:, :, columns]); ms = torch.from_numpy(mask); ys = torch.from_numpy(y)
    w = torch.zeros(len(columns), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")
    def nll():
        logits = (xs @ w).masked_fill(~ms, -1e9)
        return torch.nn.functional.cross_entropy(logits, ys)
    def closure():
        opt.zero_grad(); loss = nll(); loss.backward(); return loss
    if columns:
        opt.step(closure)
    return w.detach().numpy()

def score(x, mask, y, columns, w):
    logits = torch.from_numpy(x[:, :, columns]) @ torch.from_numpy(w) if columns else torch.zeros(x.shape[:2])
    logits = logits.masked_fill(~torch.from_numpy(mask), -1e9)
    return float(torch.nn.functional.cross_entropy(logits, torch.from_numpy(y))), float((logits.argmax(1) == torch.from_numpy(y)).float().mean())

if __name__ == "__main__":
    games, floor, out = int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    if not out.exists():
        results = collect(games, floor)
        positions = [(g, rows, label) for g, game in enumerate(results) for rows, label in game]
        x = np.zeros((len(positions), MAX_MOVES, len(NAMES)), dtype=np.float32)
        mask = np.zeros((len(positions), MAX_MOVES), dtype=bool)
        y = np.zeros(len(positions), dtype=np.int64); game = np.zeros(len(positions), dtype=np.int64)
        for i, (g, rows, label) in enumerate(positions):
            x[i, :len(rows)] = rows; mask[i, :len(rows)] = True; y[i] = label; game[i] = g
        np.savez_compressed(out, x=x, mask=mask, y=y, game=game)
    data = np.load(out)
    x, mask, y, game = data["x"], data["mask"], data["y"], data["game"]
    x[:, :, 0] = np.maximum(x[:, :, 0], -30.0)
    held = game % 4 == 0
    print(f"{len(y)} positions from {game.max() + 1} games; {mask.sum() / len(y):.1f} moves each; held out {held.sum()}")
    for title, columns in (("uniform", []), ("capture, check", [1, 2]), ("evaluation", [0]), ("evaluation, capture, check", [0, 1, 2]),
                           ("+ what the reply wins", [0, 1, 2, 3]), ("+ piece moved", [0, 1, 2, 3, 4, 5, 6, 7, 8])):
        w = fit(x[~held], mask[~held], y[~held], columns)
        nll, top = score(x[held], mask[held], y[held], columns, w)
        print(f"  {title:28s} held-out log-loss {nll:.4f} | first choice right {top:5.1%} | " + ", ".join(f"{NAMES[c]} {v:+.2f}" for c, v in zip(columns, w)))
