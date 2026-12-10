#!/usr/bin/env python3
"""How far self-play training moved the heads it did not train.

    python head-drift.py BEFORE.pt AFTER.pt SHARD.npz [ROWS=4000]

Runs both networks on the same decisions of real ladder games (one dataset shard) and prints, for
each, the losses of the belief and check heads against the truth, how the risk head rates the
moves that really lost the king, and how often the policy's first choice is the move played;
then how far the two networks' outputs are apart.  Seconds on a laptop.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf

from sprint.bot.model_io import load_net
from sprint.data import features as F
from sprint.train.model import build_planes

INPUTS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "ply", "clock")


def main(before: Path, after: Path, shard: Path, rows: int) -> int:
    with np.load(shard) as data:
        total = data["ply"].shape[0]
        pick = np.sort(np.random.default_rng(0).choice(total, size=min(rows, total), replace=False))
        arrays = {name: data[name][pick] for name in (*INPUTS, "board", "in_check", "move_from", "move_to", "move_loses")}
        pointer = data["legal_ptr"].astype(np.int64)
        flat = data["legal_flat"].astype(np.int64)
    legal = torch.zeros(len(pick), 4096, dtype=torch.bool)
    for row, index in enumerate(pick):
        legal[row, torch.from_numpy(flat[pointer[index]:pointer[index + 1]])] = True
    batch = {name: torch.from_numpy(np.ascontiguousarray(array.astype(np.int32) if array.dtype == np.uint16 else array))
             for name, array in arrays.items()}
    planes = build_planes(batch)
    board = batch["board"].to(torch.int64)
    enemy = torch.where(board >= F.BOARD_ENEMY, board - F.BOARD_ENEMY + 1, torch.zeros_like(board))
    hidden = batch["obs"][:, -1] == F.OBS_UNKNOWN
    played = batch["move_from"].to(torch.int64) * 64 + batch["move_to"].to(torch.int64)
    in_check = batch["in_check"]
    lost = batch["move_loses"]
    index = torch.arange(len(pick))

    outputs = {}
    for name, path in (("before", before), ("after", after)):
        model = load_net(path)
        with torch.no_grad():
            parts = [model(planes[start:start + 500]) for start in range(0, len(pick), 500)]
        out = {key: torch.cat([part[key].float() for part in parts]) for key in ("policy", "belief", "check", "risk")}
        outputs[name] = out
        belief_each = nnf.cross_entropy(out["belief"], enemy, reduction="none")
        guess = out["belief"].argmax(dim=1)
        risk = torch.sigmoid(out["risk"])[index, played]
        logits = out["policy"].masked_fill(~legal, float("-inf"))
        check = torch.sigmoid(out["check"].reshape(-1))
        print(f"{name:6s} belief loss {float((belief_each * hidden).sum() / hidden.sum()):.4f}  "
              f"hidden enemy found {float((guess == enemy)[hidden & (enemy > 0)].float().mean()):.3f}  "
              f"check loss {float(nnf.binary_cross_entropy(check, in_check.float())):.4f}  "
              f"check recall {float((check > 0.5)[in_check].float().mean()):.3f}  "
              f"risk of played move: king lost {float(risk[lost].mean()):.3f} (n={int(lost.sum())}), else {float(risk[~lost].mean()):.4f}  "
              f"policy = move played {float((logits.argmax(dim=1) == played).float().mean()):.3f}")

    a, b = outputs["before"], outputs["after"]
    log_a, log_b = nnf.log_softmax(a["belief"], dim=1), nnf.log_softmax(b["belief"], dim=1)
    belief_kl = (log_a.exp() * (log_a - log_b)).sum(dim=1)
    pa = nnf.log_softmax(a["policy"].masked_fill(~legal, float("-inf")), dim=1)
    pb = nnf.log_softmax(b["policy"].masked_fill(~legal, float("-inf")), dim=1)
    policy_kl = torch.where(legal, pb.exp() * (pb - pa), torch.zeros_like(pa)).sum(dim=1)
    risk_a, risk_b = torch.sigmoid(a["risk"])[legal], torch.sigmoid(b["risk"])[legal]
    check_a, check_b = torch.sigmoid(a["check"].reshape(-1)), torch.sigmoid(b["check"].reshape(-1))
    print(f"apart  belief KL a hidden square {float(belief_kl[hidden].mean()):.4f}  "
          f"check |difference| {float((check_a - check_b).abs().mean()):.4f}  "
          f"risk |difference| a legal move {float((risk_a - risk_b).abs().mean()):.4f} "
          f"(correlation {float(torch.corrcoef(torch.stack([risk_a, risk_b]))[0, 1]):.3f})  "
          f"policy: same first choice {float((pa.argmax(dim=1) == pb.argmax(dim=1)).float().mean()):.3f}, "
          f"KL(after | before) {float(policy_kl.mean()):.3f} nats at temperature 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser(),
                          int(sys.argv[4]) if len(sys.argv) > 4 else 4000))
