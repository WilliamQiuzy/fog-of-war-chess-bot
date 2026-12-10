#!/usr/bin/env python3
"""Our errors the reply can see: what are they, and did the live network know?  A look before any veto is built.

    PYTHONPATH=~/fow-sprint/repo python insight.py LEADERBOARD OURS_DIR CHECKPOINT [US=Preface]

From a ruler set of our own games (build_truth.py shards: inputs, true board, truth labels).  An error in
sight is a move whose regret exceeds what the move before had offered by 0.10 or more and after which the
reply can win a pawn or more by a capture at once, or take the king.  Each is put in one kind:

  king         the move leaves our king to be taken
  walk-unseen  the moved man lands on a square an enemy man attacks, and we see none of the attackers
  walk-seen    the same with an attacker in our view
  other        the capture is elsewhere (a man left hanging, a line opened)

and for each kind the live network's own outputs for that move are read from the same inputs the bot had:
``danger`` at the destination (its truth-taught guess that an enemy man attacks the square now) and ``risk``
(that the move loses the king).  Against them the same outputs for our moves that cost nothing, so that a
threshold's catch and its false alarms can be read off.  One-off analysis script; nothing is chosen here.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np
import torch

from sprint.bot.model_io import load_net
from sprint.train.model import build_planes

ERROR, PAWN = 0.10, 100
STEPS, UNKNOWN = 250, 255
INPUTS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "ply", "clock")
PIECE = {1: chess.PAWN, 2: chess.KNIGHT, 3: chess.BISHOP, 4: chess.ROOK, 5: chess.QUEEN, 6: chess.KING}
WORTH = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def attackers(board: np.ndarray, square: int) -> list[int]:
    """Squares of the enemy men that attack ``square`` on the canonical true board (we are White at the bottom)."""
    position = chess.Board(None)
    for sq, code in enumerate(board):
        if 1 <= code <= 6:
            position.set_piece_at(sq, chess.Piece(PIECE[int(code)], chess.WHITE))
        elif 7 <= code <= 12:
            position.set_piece_at(sq, chess.Piece(PIECE[int(code) - 6], chess.BLACK))
    return list(position.attackers(chess.BLACK, square))


def main() -> None:
    leaderboard, folder, checkpoint = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    mine = index[next(p["id"] for p in players if p["name"] == us)]
    model = load_net(checkpoint)
    torch.set_num_threads(2)
    rows = defaultdict(list)
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            n = len(pointer) - 1
            owner = np.repeat(np.arange(n), np.diff(pointer))
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            played_index = data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64)
            hit = flat == played_index[owner]
            played, hang = np.full(n, UNKNOWN, dtype=np.int64), np.zeros(n, dtype=np.int64)
            played[owner[hit]] = truth[hit]
            hang[owner[hit]] = data["legal_hang"].astype(np.int64)[hit] * 4
            good = (best >= 0) & (played != UNKNOWN)
            regret = np.where(good, (best - played) / STEPS, 0.0)
            game, ply = data["game"], data["ply"].astype(np.int64)
            before = np.zeros(n)
            follows = np.zeros(n, dtype=bool)
            follows[1:] = (game[1:] == game[:-1]) & (ply[1:] == ply[:-1] + 1)
            before[follows] = regret[:-1][follows[1:]]
            fresh = regret - np.minimum(regret, before)
            pick = np.flatnonzero((data["team"] == mine) & good)
            batch = {name: torch.from_numpy(np.ascontiguousarray(data[name][pick])) for name in INPUTS}
            with torch.no_grad():
                out = model(build_planes(batch))
            danger_net = torch.sigmoid(out["danger"]).reshape(len(pick), 64).numpy()
            risk_net = torch.sigmoid(out["risk"]).reshape(len(pick), -1).numpy() if getattr(model, "has_risk", False) else np.zeros((len(pick), 4096))
            to, frm = data["move_to"][pick].astype(np.int64), data["move_from"][pick].astype(np.int64)
            board, seen_now, danger_true = data["board"][pick], data["obs"][pick][:, -1, :], data["danger"][pick]
            for k, i in enumerate(pick):
                segment = slice(pointer[i], pointer[i + 1])
                elsewhere = known[segment] & (flat[segment] % 64 != to[k])
                other_best = truth[segment][elsewhere].max() if elsewhere.any() else -1
                rows["regret"].append(float(regret[i]))
                rows["elsewhere"].append(float((best[i] - other_best) / STEPS) if other_best >= 0 else np.nan)
                rows["victim"].append(WORTH.get(int(board[k, to[k]]) - 6, 0) if board[k, to[k]] >= 7 else 0)
                sight = fresh[i] >= ERROR and (hang[i] >= PAWN or bool(data["move_loses"][i]))
                kind = "safe" if (regret[i] < 0.03 and hang[i] == 0 and not data["move_loses"][i]) else "between"
                unseen = seen_any = False
                if sight:
                    if data["move_loses"][i]:
                        kind = "king"
                    elif danger_true[k, to[k]]:
                        who = attackers(board[k], int(to[k]))
                        seen_any = any(8 <= seen_now[k, sq] <= 13 for sq in who)
                        kind = "walk-seen" if seen_any else "walk-unseen"
                    else:
                        kind = "other"
                rows["kind"].append(kind)
                rows["version"].append(int(data["version"][i]))
                rows["fresh"].append(float(fresh[i]))
                rows["hang"].append(int(hang[i]))
                rows["danger_net"].append(float(danger_net[k, to[k]]))
                rows["danger_true"].append(bool(danger_true[k, to[k]]))
                rows["risk_net"].append(float(risk_net[k, frm[k] * 64 + to[k]]))
                rows["man"].append(WORTH.get(int(board[k, frm[k]]), 0))
                rows["capture"].append(bool(board[k, to[k]] >= 7))
    table = {key: np.asarray(values) for key, values in rows.items()}
    n = len(table["kind"])
    print(f"{n} of our moves in {folder.name}; network {checkpoint.parent.name}")
    for version in sorted(set(table["version"])):
        of = table["version"] == version
        print(f"\n=== v{version}: {of.sum()} moves")
        print(f"  {'kind':12s} | a 1000 | mean size | mean capture open | the moved man (P1 N/B3 R5 Q9, mean) | network: danger at the destination (mean; quartiles) | risk (mean)")
        for kind in ("king", "walk-unseen", "walk-seen", "other", "safe"):
            mask = of & (table["kind"] == kind)
            if mask.sum() == 0:
                continue
            d = table["danger_net"][mask]
            q = np.percentile(d, [25, 50, 75])
            print(f"  {kind:12s} | {1000 * mask.sum() / of.sum():6.1f} |   {100 * table['fresh'][mask].mean():5.1f}%  |        {table['hang'][mask].mean():5.0f} cp     |"
                  f"                {table['man'][mask].mean():4.1f}                 |        {d.mean():.2f}; {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}                        | {table['risk_net'][mask].mean():.3f}")
    print("\n=== what a threshold on the network's danger at the destination would catch (both versions; moves of a knight or more, not captures)")
    heavy = (table["man"] >= 3) & ~table["capture"]
    walk, safe = heavy & (table["kind"] == "walk-unseen"), heavy & (table["kind"] == "safe")
    truly = heavy & table["danger_true"]
    print(f"  walk-unseen {walk.sum()}, safe {safe.sum()}; of our safe moves {table['danger_true'][safe].mean():.0%} go to a square that IS attacked (and cost nothing)")
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        print(f"  danger >= {threshold:.1f}: catches {(table['danger_net'][walk] >= threshold).mean():4.0%} of the walk-ins, flags {(table['danger_net'][safe] >= threshold).mean():4.0%} of the safe moves"
              f" ({(table['danger_net'][heavy] >= threshold).mean():4.0%} of all such moves)")
    print("\n=== walk-ins into unseen fire by the man moved and by whether the move is a capture (both versions); network's danger at the destination: median")
    for label, low, high in (("pawn", 1, 2), ("knight or bishop", 3, 4), ("rook", 5, 6), ("queen", 9, 10), ("king", 0, 1)):
        for capture in (False, True):
            pick = (table["kind"] == "walk-unseen") & (table["man"] >= low) & (table["man"] < high) & (table["capture"] == capture)
            base = (table["kind"] == "safe") & (table["man"] >= low) & (table["man"] < high) & (table["capture"] == capture)
            if pick.sum():
                print(f"  {label:17s} {'capture' if capture else 'quiet  '}: {pick.sum():3d} walk-ins, mean size {100 * table['fresh'][pick].mean():4.1f}%, danger {np.median(table['danger_net'][pick]):.2f}"
                      f" | {base.sum():5d} safe moves of the kind, danger median {np.median(table['danger_net'][base]) if base.sum() else float('nan'):.2f}, mean {table['danger_net'][base].mean() if base.sum() else float('nan'):.2f}"
                      f" | of ALL such moves played, {pick.sum() / max(((table['man'] >= low) & (table['man'] < high) & (table['capture'] == capture)).sum(), 1):.1%} are walk-ins")
    print("\n=== thresholds again, captures and quiet moves apart (men of a knight or more)")
    for capture in (False, True):
        walk = (table["man"] >= 3) & (table["capture"] == capture) & (table["kind"] == "walk-unseen")
        safe = (table["man"] >= 3) & (table["capture"] == capture) & (table["kind"] == "safe")
        every = (table["man"] >= 3) & (table["capture"] == capture)
        print(f"  {'captures' if capture else 'quiet moves'}: {walk.sum()} walk-ins (sum of sizes {table['fresh'][walk].sum():.1f}), {safe.sum()} safe, {every.sum()} in all")
        for threshold in (0.3, 0.5, 0.7, 0.85, 0.95):
            flagged = every & (table["danger_net"] >= threshold)
            print(f"    danger >= {threshold:.2f}: catches {(table['danger_net'][walk] >= threshold).mean():4.0%} of the walk-ins ({table['fresh'][walk & flagged].sum() / max(table['fresh'][walk].sum(), 1e-9):4.0%} of their size),"
                  f" flags {(table['danger_net'][safe] >= threshold).mean():4.0%} of the safe ones; of the moves it flags {walk[flagged].mean() if flagged.sum() else 0:4.0%} are walk-ins")
    print("\n=== captures that lose material if the man is retaken (mover worth more than what it takes), by the network's danger at the square (both versions)")
    print("  danger bin    |   n | walk-ins | regret of the capture as played | regret of the BEST move to another square (the least a veto would cost)")
    risky = table["capture"] & (table["man"] > table["victim"]) & (table["man"] >= 3) & ~np.isnan(table["elsewhere"])
    for low, high in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)):
        pick = risky & (table["danger_net"] >= low) & (table["danger_net"] < high)
        if pick.sum():
            print(f"  {low:.2f} to {high:.2f} | {pick.sum():3d} |   {(table['kind'][pick] == 'walk-unseen').mean():4.0%}   |             {100 * table['regret'][pick].mean():5.2f}%              |"
                  f"          {100 * table['elsewhere'][pick].mean():5.2f}%   (the capture is the best move in {(table['regret'][pick] < 0.005).mean():.0%})")
    even = table["capture"] & (table["man"] <= table["victim"]) & (table["man"] >= 3)
    print(f"  for scale: captures of an equal or dearer man: {even.sum()}, walk-ins {(table['kind'][even] == 'walk-unseen').mean():.1%}, regret {100 * table['regret'][even].mean():.2f}%")
    np.savez_compressed(folder.parent / (folder.name + "-insight.npz"), **{key: (values.astype(str) if values.dtype == object else values) for key, values in table.items()})
    print("\n=== the same for the king: the network's risk for the move played")
    king, rest = table["kind"] == "king", table["kind"] == "safe"
    for threshold in (0.02, 0.05, 0.1, 0.2, 0.4):
        print(f"  risk >= {threshold:.2f}: catches {(table['risk_net'][king] >= threshold).mean():4.0%} of {king.sum()} king losses, flags {(table['risk_net'][rest] >= threshold).mean():5.1%} of the safe moves")


if __name__ == "__main__":
    main()
