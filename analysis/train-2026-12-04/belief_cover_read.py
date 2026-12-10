#!/usr/bin/env python3
"""The belief's word on hidden cover beside the network's and the truth: belief_cover.py's rows read with the labels.

    PYTHONPATH=~/fow-sprint/repo python belief_cover_read.py OURS_DIR CHECKPOINT OUT_NPZ COVER_JSONL [COVER_JSONL ...]

For every decision of ours with a replayed belief: each legal move of a man other than the king that is a capture
of a cheaper man, or a quiet move of a knight or more.  For its destination: is it truly attacked by an enemy
man, does the mover see an attacker, what share of the belief's weight has it attacked (belief_cover.py), what
does the live network's `danger` head say; and the move's truth: its loss against the best move, whether the
reply wins a pawn or more at once (a mine, as in ruler_mines.py), whether it was played.

Printed: both guessers' calibration and sharpness on the squares that matter (captures the mover cannot check),
what each said of the mines we stepped on, and how well each tells a mine from a good capture.  One-off
analysis script; nothing is chosen here.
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
from sprint.data.build_dataset import game_index_for
from sprint.train.model import build_planes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import INPUTS, STEPS, UNKNOWN, WORTH  # noqa: E402
from ruler_mines import ERROR, GOOD, PAWN, position  # noqa: E402

US = "<team-player-id>"
HOME = {**{sq: 1 for sq in range(48, 56)}, 56: 4, 63: 4, 57: 2, 62: 2, 58: 3, 61: 3, 59: 5, 60: 6}
BINS = ((0.0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.85), (0.85, 0.95), (0.95, 1.01))


def collect(folder: Path, checkpoint: Path, cover: dict[tuple[int, int], dict]) -> dict[str, np.ndarray]:
    model = load_net(checkpoint)
    torch.set_num_threads(2)
    mine_team = json.loads((folder / "teams.json").read_text())[US]
    worth = np.asarray([WORTH.get(code, 0) for code in range(13)])
    rows = defaultdict(list)
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            hang = data["legal_hang"].astype(np.int64) * 4
            n = len(pointer) - 1
            owner = np.repeat(np.arange(n), np.diff(pointer))
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            played_index = data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64)
            game, ply, color = data["game"].astype(np.int64), data["ply"].astype(np.int64), data["color"].astype(np.int64)
            pick = np.asarray([i for i in np.flatnonzero((data["team"] == mine_team) & (best >= 0)) if (int(game[i]), int(ply[i])) in cover], dtype=np.int64)
            if len(pick) == 0:
                continue
            batch = {name: torch.from_numpy(np.ascontiguousarray(data[name][pick])) for name in INPUTS}
            with torch.no_grad():
                head = torch.sigmoid(model(build_planes(batch))["danger"]).reshape(len(pick), 64).numpy()
            board, latest, danger, memory = data["board"], data["obs"][:, -1, :], data["danger"], data["seen_type"]
            for k, i in enumerate(pick):
                row = cover[(int(game[i]), int(ply[i]))]
                belief, narrow = np.asarray(row["attacked"]), np.asarray(row.get("attacked16") or row["attacked"])
                if not color[i]:
                    belief, narrow = belief[np.arange(64) ^ 56], narrow[np.arange(64) ^ 56]   # the true board's squares into the mover's frame
                place = None
                for e in range(pointer[i], pointer[i + 1]):
                    frm, to = int(flat[e] // 64), int(flat[e] % 64)
                    man, target = int(board[i][frm]), int(board[i][to])
                    capture = target >= 7
                    if not known[e] or man == 6 or (capture and worth[target - 6] >= worth[man]) or (not capture and worth[man] < 3):
                        continue
                    status, unseen = 3, False
                    if danger[i, to]:
                        place = place or position(board[i])
                        takers = list(place.attackers(chess.BLACK, to))
                        unseen = not any(8 <= latest[i][sq] <= 13 for sq in takers)
                        status = 2
                        for sq in takers:
                            kind = int(board[i][sq]) - 6
                            status = min(status, 0 if memory[i][sq] == kind else (1 if HOME.get(sq) == kind else 2))
                    loss = (best[i] - truth[e]) / STEPS
                    segment = np.arange(pointer[i], pointer[i + 1])
                    others = segment[known[segment] & (flat[segment] % 64 != to)]
                    edge = (truth[e] - truth[others].max()) / STEPS if len(others) else 1.0   # over the best move to another square
                    for key, value in (("version", data["version"][i]), ("game", game[i]), ("ply", ply[i]), ("played", flat[e] == played_index[i]), ("capture", capture),
                                       ("man", worth[man]), ("victim", worth[target - 6] if capture else 0), ("loss", loss), ("edge", edge), ("hang", hang[e]),
                                       ("attacked", bool(danger[i, to])), ("unseen", unseen), ("status", status), ("belief", belief[to]), ("narrow", narrow[to]), ("head", head[k, to]),
                                       ("coverage16", row.get("coverage16", np.nan)),
                                       ("particles", row["particles"]), ("coverage", row["coverage"]), ("truth_weight", row["truth"])):
                        rows[key].append(value)
    return {key: np.asarray(values) for key, values in rows.items()}


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score[positive | ~positive]) if len(np.unique(score)) < len(score) else ():   # mean ranks for ties
        tie = score == value
        ranks[tie] = ranks[tie].mean()
    a, b = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - a * (a + 1) / 2) / max(a * b, 1))


def calibration(title: str, t: dict[str, np.ndarray], mask: np.ndarray) -> None:
    print(f"\n=== {title}: {int(mask.sum())} moves, truly attacked {t['attacked'][mask].mean():.0%}")
    print("  said        |  the belief: moves, truly attacked  |  the network: moves, truly attacked")
    for low, high in BINS:
        cells = []
        for key in ("belief", "head"):
            pick = mask & (t[key] >= low) & (t[key] < high)
            cells.append(f"{int(pick.sum()):6d}  {t['attacked'][pick].mean():5.0%}" if pick.sum() else "     0      -")
        print(f"  {low:.2f}-{high:.2f}   |        {cells[0]}              |        {cells[1]}")
    truth = t["attacked"][mask].astype(float)
    for key, label in (("belief", "the belief"), ("head", "the network")):
        p = np.clip(t[key][mask], 0.005, 0.995)
        print(f"  {label:12s} log loss {-(truth * np.log(p) + (1 - truth) * np.log(1 - p)).mean():.3f}, Brier {((p - truth) ** 2).mean():.3f}, AUC {auc(t[key][mask], truth > 0):.3f}")
    p = np.clip(0.5 * (t["belief"][mask] + t["head"][mask]), 0.005, 0.995)
    print(f"  {'their mean':12s} log loss {-(truth * np.log(p) + (1 - truth) * np.log(1 - p)).mean():.3f}, Brier {((p - truth) ** 2).mean():.3f}, AUC {auc(p, truth > 0):.3f}")


def main() -> None:
    folder, checkpoint, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cover = {}
    for path in sys.argv[4:]:
        for line in open(path):
            row = json.loads(line)
            cover[(game_index_for(row["id"]), row["ply"])] = row
    t = collect(folder, checkpoint, cover)
    np.savez_compressed(out_path, **t)
    blind = t["capture"] & (t["unseen"] | ~t["attacked"])
    mine = t["attacked"] & t["unseen"] & (t["loss"] >= ERROR) & (t["hang"] >= PAWN)
    good = t["loss"] <= GOOD
    quiet = ~t["capture"] & (t["unseen"] | ~t["attacked"])
    print(f"{len(cover)} decisions with a replayed belief; {len(t['loss'])} moves kept; median particles {np.median([r['particles'] for r in cover.values()]):.0f},"
          f" front coverage median {np.median([r['coverage'] for r in cover.values()]):.2f}, weight on the true board median {np.median([r['truth'] for r in cover.values()]):.3f}")
    calibration("captures of a cheaper man the mover cannot check (no cover in view): is the square attacked?", t, blind)
    calibration("quiet moves of a knight or more to squares with no attacker in view", t, quiet)
    for title, kind in (("captures", blind), ("quiet moves", quiet)):
        print(f"\n=== {title}: what each said of the square, by what the move really was (mean; quartiles)")
        for label, pick in (("mine, played", kind & mine & t["played"]), ("mine, open and not played", kind & mine & ~t["played"]), ("good, played", kind & good & t["played"]),
                            ("good, open and not played", kind & good & ~t["played"])):
            if pick.sum() == 0:
                continue
            b, h = t["belief"][pick], t["head"][pick]
            qb, qh = np.percentile(b, [25, 50, 75]), np.percentile(h, [25, 50, 75])
            print(f"  {label:26s} {int(pick.sum()):6d} | belief {b.mean():.2f}; {qb[0]:.2f} {qb[1]:.2f} {qb[2]:.2f} | network {h.mean():.2f}; {qh[0]:.2f} {qh[1]:.2f} {qh[2]:.2f}"
                  f" | truly attacked {t['attacked'][pick].mean():4.0%} | belief under 0.10: {np.mean(b < 0.10):4.0%}, network under 0.10: {np.mean(h < 0.10):4.0%}")
        both = kind & (mine | good)
        if (both & mine).sum() and (both & good).sum():
            print(f"  telling a mine from a good move among the open ones (AUC): belief {auc(t['belief'][both], mine[both]):.3f}, network {auc(t['head'][both], mine[both]):.3f},"
                  f" their mean {auc(0.5 * (t['belief'][both] + t['head'][both]), mine[both]):.3f}")
    if np.isfinite(t["coverage16"]).any():
        seen16 = np.isfinite(t["coverage16"])
        print(f"\n=== the adviser's view (the 16 heaviest particles; median coverage {np.nanmedian(t['coverage16']):.2f} of the weight) against the whole belief, captures the mover cannot check")
        for label, pick in (("all open", blind & seen16), ("truly attacked", blind & seen16 & t["attacked"]), ("not attacked", blind & seen16 & ~t["attacked"]),
                            ("mine, played", blind & seen16 & mine & t["played"]), ("mine, not played", blind & seen16 & mine & ~t["played"]),
                            ("good, played", blind & seen16 & good & t["played"])):
            if pick.sum() == 0:
                continue
            b, w = t["belief"][pick], t["narrow"][pick]
            print(f"  {label:18s} {int(pick.sum()):5d} | whole belief {b.mean():.3f}, the 16 {w.mean():.3f} | the 16 say under 0.02 where the whole says 0.10+: {np.mean((w < 0.02) & (b >= 0.10)):5.1%}"
                  f" | the 16 say 0.98+ where the whole says under 0.90: {np.mean((w >= 0.98) & (b < 0.90)):5.1%}")
        truth = t["attacked"][blind & seen16].astype(float)
        for key, label in (("belief", "whole belief"), ("narrow", "the 16")):
            q = np.clip(t[key][blind & seen16], 0.005, 0.995)
            print(f"  {label:12s} log loss {-(truth * np.log(q) + (1 - truth) * np.log(1 - q)).mean():.3f}, AUC {auc(t[key][blind & seen16], truth > 0):.3f}")
        print("  the played blind-capture mines: whole belief / the 16 / network, one by one: "
              + "; ".join(f"{t['belief'][i]:.2f}/{t['narrow'][i]:.2f}/{t['head'][i]:.2f}" for i in np.flatnonzero(blind & seen16 & mine & t["played"])))
    print("\n=== the mines we stepped on, by version and by what could be known of the taker: belief / network (median), events")
    for version in np.unique(t["version"]):
        for title, kind in (("captures", blind), ("quiet", quiet)):
            cells = []
            for status, label in ((0, "remembered"), (1, "at home"), (2, "secret")):
                pick = kind & mine & t["played"] & (t["version"] == version) & (t["status"] == status)
                cells.append(f"{label}: {np.median(t['belief'][pick]):.2f} / {np.median(t['head'][pick]):.2f} ({int(pick.sum())})" if pick.sum() else f"{label}: - (0)")
            print(f"  v{int(version)} {title:8s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
