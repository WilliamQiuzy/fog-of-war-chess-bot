"""Can the error of the search's value be learned?  Fits (true value - search value) of every legal move on what
the bot knows (g-build.py rows), five folds by game, and re-picks on the held-out games by value + correction.
Reports the true value (depth-4 search of the real position, squashed like the search's own values) of the
picks: the bot's own, the correction's at several strengths, and the best move there was.
    python g-fit-mlp.py DATA.npz [TRAIN_ALSO.npz ...]        (a small network in torch; g-fit.py is the same with boosted trees)
The first file is evaluated by cross-validation; further files only add training rows to every fold.
One-off analysis code, not repository code."""
import sys

import numpy as np
import torch


def load(path):
    d = np.load(path, allow_pickle=False)
    return d["decisions"], d["rows"], list(d["names"]), d["opponents"]


dec, rows, names, opponents = load(sys.argv[1])
extra = [load(p) for p in sys.argv[2:]]
drop = {"true"} | set(a for a in sys.argv if a.startswith("-"))
feature = [i for i, n in enumerate(names) if n != "true"]
V, L, EXTRA, TRUE = names.index("v"), names.index("l"), names.index("extra"), names.index("true")
game_of_row = np.zeros(len(rows), dtype=np.int64)
for d in dec:
    game_of_row[d[4]:d[4] + d[5]] = d[0]
n_games = int(dec[:, 0].max()) + 1
rng = np.random.default_rng(3)
fold = rng.permutation(n_games) % 5
correction = np.zeros(len(rows))
for k in range(5):
    train = fold[game_of_row] != k
    X = [rows[train][:, feature]] + [e[1][:, feature] for e in extra]
    y = [rows[train][:, TRUE] - rows[train][:, V]] + [e[1][:, TRUE] - e[1][:, V] for e in extra]
    Xa, ya = np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.float32)
    mean, sd = Xa.mean(0), Xa.std(0) + 1e-6
    torch.manual_seed(k)
    net = torch.nn.Sequential(torch.nn.Linear(len(feature), 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    Xt, yt = torch.tensor((Xa - mean) / sd), torch.tensor(ya)
    steps = 12 * (len(Xt) // 2048)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    for step in range(steps):
        idx = torch.randint(0, len(Xt), (2048,))
        loss = torch.nn.functional.huber_loss(net(Xt[idx]).squeeze(1), yt[idx], delta=0.5)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        correction[~train] = net(torch.tensor((rows[~train][:, feature] - mean) / sd)).squeeze(1).numpy()
resid = rows[:, TRUE] - rows[:, V]
print(f"{n_games} games, {len(dec)} decisions, {len(rows)} moves; value error: mean {resid.mean():+.3f}, sd {resid.std():.3f}; held-out R2 of the correction {1 - ((resid - correction) ** 2).sum() / ((resid - resid.mean()) ** 2).sum():.3f}")
for name in ("far", "queen", "king", "knight", "pawn"):
    i = names.index(name)
    on = rows[:, i] > 0
    print(f"   {name:7s}: moves with it: error {resid[on].mean():+.3f}, correction {correction[on].mean():+.3f} | without: error {resid[~on].mean():+.3f}, correction {correction[~on].mean():+.3f}")

STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)


def picks(d):
    block = slice(d[4], d[4] + d[5])
    r, c = rows[block], correction[block]
    allowed = r[:, L] <= r[:, L].min() + 1e-9
    out = {"bot": r[d[6], TRUE], "best": r[allowed][:, TRUE].max(), "any best": r[:, TRUE].max()}
    for a in STRENGTHS:
        score = np.where(allowed, r[:, V] + r[:, EXTRA] + a * c, -9.0)
        j = int(score.argmax())
        out[a] = r[j, TRUE]
        out[("changed", a)] = float(j != d[6])
        out[("far", a)] = r[j, names.index("far")]
        out[("queen", a)] = r[j, names.index("queen")]
        out[("king", a)] = r[j, names.index("king")]
        out[("victim", a)] = float(r[j, names.index("victim")] > 0)
    return out


def report(label, mask):
    sample = [picks(d) for d in dec[mask]]
    games = dec[mask][:, 0]
    if len(sample) < 50:
        return
    print(f"{label}: {len(sample)} decisions in {len(set(games))} games")
    print(f"   bot's own pick: true value {np.mean([s['bot'] for s in sample]):+.4f}; best allowed move {np.mean([s['best'] for s in sample]):+.4f}")
    boot = np.random.default_rng(5)
    ids = sorted(set(games))
    by_game = {g: [s for s, gg in zip(sample, games) if gg == g] for g in ids}
    for a in STRENGTHS:
        diff = [s[a] - s["bot"] for s in sample]
        resamples = []
        for _ in range(300):
            chosen = boot.choice(ids, len(ids))
            vals = [s[a] - s["bot"] for g in chosen for s in by_game[g]]
            resamples.append(np.mean(vals))
        lo, hi = np.percentile(resamples, [2.5, 97.5])
        print(f"   value + {a:4.2f} x correction: true value {np.mean([s[a] for s in sample]):+.4f} ({np.mean(diff):+.4f} against the bot, {lo:+.4f} to {hi:+.4f}); "
              f"changed {np.mean([s[('changed', a)] for s in sample]):5.1%}; picks: far half {np.mean([s[('far', a)] for s in sample]):.0%}, queen {np.mean([s[('queen', a)] for s in sample]):.0%}, king {np.mean([s[('king', a)] for s in sample]):.0%}, captures {np.mean([s[('victim', a)] for s in sample]):.0%}")


level = (np.abs(dec[:, 2]) <= 2) & (dec[:, 3] == 0)
report("all decisions", np.ones(len(dec), dtype=bool))
report("level material, not in check", level)
