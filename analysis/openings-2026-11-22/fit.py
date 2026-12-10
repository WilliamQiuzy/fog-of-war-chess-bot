"""Do opening lines matter beyond who plays them?  Logistic model of the result:
logit P(White wins) = c + strength[White team, version] - strength[Black team, version] + line_w[White's first K own moves] - line_b[Black's first K own moves],
ridge on the line effects, fitted on games between teams rated 1700+ (capped per pairing).  A line is its mover's own
moves only.  Reports each frequent line's effect in Elo with a bootstrap interval over games.
    python fit.py K [MIN_GAMES]
One-off analysis code, not repository code."""
import sys
from collections import Counter

import numpy as np
import torch

from load import load

K = int(sys.argv[1])
LEAST = int(sys.argv[2]) if len(sys.argv) > 2 else 250
games = load()


def version_key(g, side, counts):
    key = (g[side], g[side + "Version"])
    return key if counts[key] >= 40 else (g[side], "other")


counts = Counter()
for g in games:
    counts[(g["white"], g["whiteVersion"])] += 1
    counts[(g["black"], g["blackVersion"])] += 1
lines_w = Counter(tuple(g["moves"][0::2][:K]) for g in games)
lines_b = Counter(tuple(g["moves"][1::2][:K]) for g in games)
teams = sorted({version_key(g, s, counts) for g in games for s in ("white", "black")}, key=str)
team_index = {t: i for i, t in enumerate(teams)}
wl = [l for l, n in lines_w.items() if n >= LEAST]
bl = [l for l, n in lines_b.items() if n >= LEAST]
w_index = {l: i + 1 for i, l in enumerate(wl)}
b_index = {l: i + 1 for i, l in enumerate(bl)}
tw = torch.tensor([team_index[version_key(g, "white", counts)] for g in games])
tb = torch.tensor([team_index[version_key(g, "black", counts)] for g in games])
lw = torch.tensor([w_index.get(tuple(g["moves"][0::2][:K]), 0) for g in games])
lb = torch.tensor([b_index.get(tuple(g["moves"][1::2][:K]), 0) for g in games])
y = torch.tensor([{"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[g["result"]] for g in games])


def fit(rows, ridge=2.0, steps=400):
    strength = torch.zeros(len(teams), requires_grad=True)
    white = torch.zeros(len(wl) + 1, requires_grad=True)
    black = torch.zeros(len(bl) + 1, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimiser = torch.optim.LBFGS([strength, white, black, bias], lr=1.0, max_iter=steps, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        z = bias + strength[tw[rows]] - strength[tb[rows]] + white[lw[rows]] - black[lb[rows]]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y[rows], reduction="sum")
        loss = loss + ridge * ((white ** 2).sum() + (black ** 2).sum()) + 0.05 * (strength ** 2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return white.detach().numpy().copy(), black.detach().numpy().copy(), float(bias)


everything = torch.arange(len(games))
white, black, bias = fit(everything)
rng = np.random.default_rng(4)
boots = [fit(torch.tensor(rng.integers(0, len(games), len(games)))) for _ in range(30)]
elo = 400 / np.log(10)
print(f"{len(games)} games, {len(teams)} team-versions, K={K}: {len(wl)} White lines and {len(bl)} Black lines with {LEAST}+ games; White's edge {bias * elo:+.0f} Elo")
for name, lines, effect, index, counter, which in (("White", wl, white, w_index, lines_w, 0), ("Black", bl, black, b_index, lines_b, 1)):
    rows = []
    for l in lines:
        i = index[l]
        samples = np.array([b[which][i] - b[which][0] for b in boots]) * elo
        rows.append(((effect[i] - effect[0]) * elo, np.percentile(samples, 5), np.percentile(samples, 95), counter[l], " ".join(l)))
    print(f"-- {name} lines, effect in Elo against the unlisted lines (90% interval), games")
    for e, lo, hi, n, l in sorted(rows, reverse=True):
        print(f"   {e:+5.0f}  ({lo:+5.0f} to {hi:+5.0f})  n={n:5d}  {l}")
