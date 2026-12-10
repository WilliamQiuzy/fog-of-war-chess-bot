"""Does a line's effect carry from one set of teams to another?  The model of fit.py, but every line gets two
effects: one when a team of group A plays it and one when a team of group B does (teams split at random,
several splits).  Only lines without captures (the mover's own choice, not a reply to a gift) played 150+ times
by each group.  Reports the correlation of the two sets of effects and the spread of effects net of noise.
    python split.py K
One-off analysis code, not repository code."""
import random, sys
from collections import Counter

import chess
import numpy as np
import torch

from load import load

K = int(sys.argv[1])
games = load()
counts = Counter()
for g in games:
    counts[(g["white"], g["whiteVersion"])] += 1
    counts[(g["black"], g["blackVersion"])] += 1


def version_key(g, side):
    key = (g[side], g[side + "Version"])
    return key if counts[key] >= 40 else (g[side], "other")


def quiet_line(g, offset):
    board = chess.Board()
    own = []
    for t, uci in enumerate(g["moves"][:2 * K]):
        move = chess.Move.from_uci(uci)
        if t % 2 == offset:
            if board.piece_at(move.to_square) is not None or board.is_en_passant(move):
                return None
            own.append(uci)
        board.push(move)
    return tuple(own) if len(own) == K else None


lines = [(quiet_line(g, 0), quiet_line(g, 1)) for g in games]
teams = sorted({version_key(g, s) for g in games for s in ("white", "black")}, key=str)
team_index = {t: i for i, t in enumerate(teams)}
names = sorted({g["white"] for g in games} | {g["black"] for g in games})
tw = torch.tensor([team_index[version_key(g, "white")] for g in games])
tb = torch.tensor([team_index[version_key(g, "black")] for g in games])
y = torch.tensor([{"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[g["result"]] for g in games])
elo = 400 / np.log(10)
for seed in range(6):
    rng = random.Random(seed)
    order = names[:]
    rng.shuffle(order)
    group = {n: i % 2 for i, n in enumerate(order)}
    index = {}
    use = Counter()
    for g, (lw, lb) in zip(games, lines):
        if lw: use[(0, lw, group[g["white"]])] += 1
        if lb: use[(1, lb, group[g["black"]])] += 1
    keep = [(c, l) for (c, l, grp) in use if grp == 0 and use[(c, l, 0)] >= 150 and use[(c, l, 1)] >= 150]
    for c, l in keep:
        for grp in (0, 1):
            index[(c, l, grp)] = len(index) + 1
    iw = torch.tensor([index.get((0, lw, group[g["white"]]), 0) for g, (lw, lb) in zip(games, lines)])
    ib = torch.tensor([index.get((1, lb, group[g["black"]]), 0) for g, (lw, lb) in zip(games, lines)])
    strength = torch.zeros(len(teams), requires_grad=True)
    effect = torch.zeros(len(index) + 1, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimiser = torch.optim.LBFGS([strength, effect, bias], lr=1.0, max_iter=400, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        z = bias + strength[tw] - strength[tb] + effect[iw] - effect[ib]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum") + 0.5 * (effect ** 2).sum() + 0.05 * (strength ** 2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    e = effect.detach().numpy() * elo
    a = np.array([e[index[(c, l, 0)]] for c, l in keep])
    b = np.array([e[index[(c, l, 1)]] for c, l in keep])
    n = np.array([min(use[(c, l, 0)], use[(c, l, 1)]) for c, l in keep])
    print(f"split {seed}: {len(keep)} lines; correlation of the two groups' effects {np.corrcoef(a, b)[0, 1]:+.2f}; spread (sd) {a.std():.0f} and {b.std():.0f} Elo; covariance root {np.sign(np.cov(a, b)[0, 1]) * abs(np.cov(a, b)[0, 1]) ** 0.5:+.0f} Elo")
