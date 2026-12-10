"""Does a stronger chess evaluation predict fog-game results better than eval-v4?  Held-out games of positions-sf:
result log loss from eval-v4's static score, Stockfish's depth-8 score, and both (logistic fits on the other games)."""
import importlib.util, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path.home() / "fow-sprint"
spec = importlib.util.spec_from_file_location("sf_fit", ROOT / "runs/analysis/eval-sf-2026-11-22/sf-fit.py")
sf_fit = importlib.util.module_from_spec(spec); spec.loader.exec_module(sf_fit)
from sprint.train.tune_eval import SCORE_PER_LOGIT

arrays, names = sf_fit.load(ROOT / "data/positions-sf")
board, feat, phase = (torch.from_numpy(arrays[k]) for k in ("board", "feat", "phase"))
with torch.no_grad():
    v4 = sf_fit.model_from_file(str(ROOT / "runs/eval-v4/eval.json"), len(names))(board, feat, phase).double().numpy()
sf = np.clip(arrays["sf"].astype(np.float64), -1500, 1500) / SCORE_PER_LOGIT
result = arrays["result"].astype(np.float64) / 2.0
games = arrays["game"]
phase_np = arrays["phase"].astype(np.float64)
print(f"{len(games)} positions, {len(set(games.tolist()))} games; correlation v4/Stockfish {np.corrcoef(v4, sf)[0, 1]:.3f}; phase range {phase_np.min():.0f}..{phase_np.max():.0f}")


def fit(columns, rows):
    x = torch.tensor(np.column_stack(columns)[rows]); y = torch.tensor(result[rows])
    w = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([w], max_iter=200)
    def closure():
        optimiser.zero_grad()
        z = x @ w[:-1] + w[-1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
        loss.backward(); return loss
    optimiser.step(closure)
    return w.detach().numpy()


def loss(columns, w, rows):
    z = np.column_stack(columns)[rows] @ w[:-1] + w[-1]
    p = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
    return -(result[rows] * np.log(p) + (1 - result[rows]) * np.log(1 - p))


models = {"eval-v4 static": [v4], "Stockfish depth 8": [sf], "both": [v4, sf],
          "both, tanh too": [v4, sf, np.tanh(v4 / 2), np.tanh(sf / 2)]}
folds = 5
per = {name: np.zeros(len(games)) for name in models}
for fold in range(folds):
    held = games % folds == fold
    for name, columns in models.items():
        w = fit(columns, ~held)
        per[name][held] = loss(columns, w, held)
subsets = {"all": np.ones(len(games), bool), "level (|v4| under 100 cp)": np.abs(v4 * SCORE_PER_LOGIT) < 100,
           "ahead or behind 100-400": (np.abs(v4 * SCORE_PER_LOGIT) >= 100) & (np.abs(v4 * SCORE_PER_LOGIT) < 400)}
ids = np.unique(games)
rng = np.random.default_rng(0)
for label, mask in subsets.items():
    print(f"{label}: {mask.sum()} positions")
    for name in models:
        print(f"   {name:18s} {per[name][mask].mean():.4f}")
    # game-level bootstrap of (v4 - both)
    gap = (per["eval-v4 static"] - per["both"]) * mask
    by_game = np.bincount(np.searchsorted(ids, games), weights=gap, minlength=len(ids))
    count = np.bincount(np.searchsorted(ids, games), weights=mask.astype(float), minlength=len(ids))
    draws = [by_game[s].sum() / count[s].sum() for s in (rng.integers(0, len(ids), len(ids)) for _ in range(300))]
    print(f"   eval-v4 minus both: {gap.sum() / mask.sum():+.4f} (95% {np.percentile(draws, 2.5):+.4f} to {np.percentile(draws, 97.5):+.4f})")
