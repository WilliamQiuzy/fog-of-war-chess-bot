"""The induced-error model: P(reply) proportional to exp(a * network score + weight of the reply's error cell),
fitted to the decisions of a1-build.py by maximum likelihood, one in five games held out.  An error cell is
(what the reply costs: 1, 2-3, 4-6, 7+ points of regret, or the king) x (how: walks in, leaves a man that was
already attacked, other) x (what the mover knew of the man that takes: in view, remembered, at home, secret,
secret and moved on the ply just before).
Prints, on the held-out games: log loss per decision of the network alone, rescaled, and with the cells; the
network's and the model's predicted error counts against the errors played, by cell; how concentrated the
played errors are in the model's ranking; and whether the expected regret of a decision is calibrated.
    python a1-fit.py build-24.npz [model.json]
One-off analysis code, not repository code."""
import json, sys, zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
from induce import BUCKETS, KINDS, STATUS, cells, cell_name as name


def load(path):
    data = np.load(path)
    dec, rows = data["decisions"], data["rows"]
    held = np.array([zlib.crc32(str(i).encode()) % 5 == 0 for i in data["ids"]])
    return data, dec, rows, held


def tensors(dec, rows, cell):
    counts = dec[:, 4]
    index = np.repeat(np.arange(len(dec)), counts)       # decision of every reply row, rows in decision order
    order = np.concatenate([np.arange(f, f + c) for f, c in zip(dec[:, 3], counts)])
    played = dec[:, 3] + dec[:, 5]
    lookup = np.full(len(rows), -1, dtype=np.int64)
    lookup[order] = np.arange(len(order))
    return (torch.tensor(rows[order, 0], dtype=torch.float64), torch.tensor(cell[order]), torch.tensor(index), torch.tensor(lookup[played]), order)


def log_probabilities(score, cell, index, n, scale, weight):
    z = scale * score + torch.where(cell >= 0, weight[cell.clamp(min=0)], torch.zeros((), dtype=torch.float64))
    top = torch.full((n,), -1e30, dtype=torch.float64).scatter_reduce(0, index, z, "amax")
    total = torch.zeros(n, dtype=torch.float64).scatter_add(0, index, torch.exp(z - top[index]))
    return z - top[index] - torch.log(total)[index]


def fit(score, cell, index, played, n, n_cells, with_cells, ridge=1e-4):
    scale = torch.ones((), dtype=torch.float64, requires_grad=True)
    weight = torch.zeros(n_cells, dtype=torch.float64, requires_grad=with_cells)
    params = [scale] + ([weight] if with_cells else [])
    opt = torch.optim.LBFGS(params, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = -log_probabilities(score, cell, index, n, scale, weight)[played].mean() + ridge * (weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return scale.detach(), weight.detach()


if __name__ == "__main__":
    data, dec, rows, held = load(HERE / sys.argv[1])
    cell = cells(rows)
    n_cells = len(BUCKETS) * len(KINDS) * len(STATUS)
    level = np.abs(dec[:, 2]) <= 2
    test = held[dec[:, 0]]
    print(f"{len(data['ids'])} games ({held.sum()} held out), {len(dec)} decisions ({level.mean():.0%} at level material), {len(rows)} replies")

    def part(mask):
        d = dec[mask]
        return tensors(d, rows, cell) + (len(d), d)

    tr, te = part(~test & level), part(test & level)
    one, zero = torch.ones((), dtype=torch.float64), torch.zeros(n_cells, dtype=torch.float64)
    a_only, _ = fit(*tr[:4], tr[5], n_cells, False)
    a_full, w_full = fit(*tr[:4], tr[5], n_cells, True)
    score, cl, index, played, order, n, d = te
    variants = {"network as trained": (one, zero), f"network, scores x {float(a_only):.2f}": (a_only, zero), f"with error cells (scores x {float(a_full):.2f})": (a_full, w_full)}
    logp = {k: log_probabilities(score, cl, index, n, *v) for k, v in variants.items()}
    print("held-out log loss per decision at level material:")
    for k, lp in logp.items():
        print(f"   {k:40s} {-float(lp[played].mean()):.4f}")
    r = rows[order]
    regret, c = r[:, 3], cl.numpy()
    is_played = np.zeros(len(r), dtype=bool); is_played[played.numpy()] = True
    p_net, p_fit = np.exp(logp["network as trained"].numpy()), np.exp(list(logp.values())[2].numpy())
    print(f"held-out: {n} decisions; replies with an error cell {np.mean(c >= 0) * len(r) / n:.2f} per decision")
    print("by cell: open per 1000 decisions | played per 1000 | network expects | model expects | weight")
    for k in range(n_cells):
        m = c == k
        if m.sum() < 200:
            continue
        print(f"   {name(k):45s} open {1000 * m.sum() / n:7.1f} | played {1000 * is_played[m].sum() / n:6.2f} ({is_played[m].sum():4d}) | network {1000 * p_net[m].sum() / n:6.2f} | model {1000 * p_fit[m].sum() / n:6.2f} | {float(w_full[k]):+.2f}")
    big = (c >= 0) & (regret >= 2)
    for label, m in (("all errors of 2+ points", big), ("walk-ins of 2+", big & (r[:, 4] == 1)), ("left attacked, 2+", big & (r[:, 4] == 2))):
        print(f"{label}: open {m.sum() / n:.2f} per decision, played {1000 * is_played[m].sum() / n:.1f} per 1000, network expects {1000 * p_net[m].sum() / n:.1f}, model {1000 * p_fit[m].sum() / n:.1f}")
        for tag, p in (("network", p_net), ("model", p_fit)):
            rank = np.argsort(-p[m])
            hit = is_played[m][rank]
            total = max(1, hit.sum())
            shares = [hit[: max(1, int(f * len(hit)))].sum() / total for f in (0.01, 0.05, 0.2)]
            probs = p[m][is_played[m]]
            print(f"      {tag:8s} played errors in its top 1% / 5% / 20% of open errors: {shares[0]:.0%} / {shares[1]:.0%} / {shares[2]:.0%}; "
                  f"played errors it gave 10%+: {np.mean(probs >= 0.1):.0%}, 3%+: {np.mean(probs >= 0.03):.0%}, under 1%: {np.mean(probs < 0.01):.0%}")
            edges = [0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.01]
            line = []
            for lo, hi in zip(edges, edges[1:]):
                b = (p[m] >= lo) & (p[m] < hi)
                if b.sum():
                    line.append(f"{lo:g}-{hi:g}: n={b.sum()}, said {p[m][b].mean():.4f}, played {is_played[m][b].mean():.4f}")
            print("         " + " | ".join(line))
    # the expected regret of a decision, capped at 9 points a reply, against what was played
    cost = np.minimum(regret, 9.0) * (regret >= 2)
    idx = index.numpy()
    for tag, p in (("network", p_net), ("model", p_fit)):
        expected = np.bincount(idx, weights=p * cost, minlength=n)
        realised = cost[played.numpy()]
        rank = np.argsort(expected)
        tenths = np.array_split(rank, 10)
        print(f"expected points lost per decision ({tag}): mean said {expected.mean():.4f}, realised {realised.mean():.4f}; by tenth of what it said (said / realised): "
              + " ".join(f"{expected[t].mean():.3f}/{realised[t].mean():.3f}" for t in tenths))
    if len(sys.argv) > 2:
        (HERE / sys.argv[2]).write_text(json.dumps({"scale": float(a_full), "weights": [float(x) for x in w_full], "buckets": BUCKETS, "kinds": KINDS, "status": STATUS}))
