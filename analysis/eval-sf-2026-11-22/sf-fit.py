"""Fits the tuned evaluation (the model of sprint.train.tune_eval, same features, same file format) to
Stockfish's scores instead of ladder results, on the rows of sf-data.py.  Reports on held-out games, for the
fitted weights and for an existing evaluation file: the error against Stockfish in the search's own utility
(tanh(score / 600)), the correlation with Stockfish's score, and the log loss of the game's result.
    PYTHONPATH=. python sf-fit.py DATA_DIR OUT_DIR [--compare EVAL.json] [--mix W] [--epochs N]
--mix W: the target is W * Stockfish + (1 - W) * the game's result, both as utilities (1: Stockfish alone).
One-off analysis script, not repository code.
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from sprint.search import pywrap
from sprint.train.tune_eval import SCORE_PER_LOGIT, UNIT, EvalModel

CLIP = 1500.0


def load(directory):
    parts = {key: [] for key in ("board", "feat", "phase", "sf", "result", "game")}
    names = None
    for path in sorted(Path(directory).glob("sf-*.npz")):
        with np.load(path) as shard:
            names = [str(n) for n in shard["names"]]
            for key in parts:
                parts[key].append(shard[key])
    return {key: np.concatenate(value) for key, value in parts.items()}, names


def model_from_file(path, features):
    flat = torch.tensor(pywrap.read_eval_weights(path), dtype=torch.float32) / (SCORE_PER_LOGIT * UNIT)
    model = EvalModel(features)
    squares = 2 * 6 * 64
    with torch.no_grad():
        model.piece.zero_()
        model.square.copy_(flat[:squares].reshape(2, 6, 64))
        model.own.copy_(flat[squares:squares + 2 * features].reshape(2, features))
        model.other.copy_(flat[squares + 2 * features:squares + 4 * features].reshape(2, features))
        model.tempo.copy_(flat[-2:])
    return model


def judge(model, data, rows):
    with torch.no_grad():
        z = model(data["board"][rows], data["feat"][rows], data["phase"][rows])
    sf = data["sf"][rows]
    utility, target = torch.tanh(z / 2), torch.tanh(sf / 2)
    error = float(((utility - target) ** 2).mean())
    score, truth = (z * SCORE_PER_LOGIT).clamp(-CLIP, CLIP), (sf * SCORE_PER_LOGIT)
    corr = float(torch.corrcoef(torch.stack([score, truth]))[0, 1])
    result = data["result"][rows]
    p = torch.sigmoid(z).clamp(1e-6, 1 - 1e-6)
    loss = float(-(result * torch.log(p) + (1 - result) * torch.log(1 - p)).mean())
    return error, corr, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data"); parser.add_argument("out")
    parser.add_argument("--compare", action="append", default=[])
    parser.add_argument("--mix", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--decay", type=float, default=1e-5)
    args = parser.parse_args()
    torch.manual_seed(0)
    arrays, names = load(args.data)
    data = {"board": torch.from_numpy(arrays["board"]), "feat": torch.from_numpy(arrays["feat"]), "phase": torch.from_numpy(arrays["phase"]),
            "sf": torch.from_numpy(arrays["sf"]).float().clamp(-CLIP, CLIP) / SCORE_PER_LOGIT, "result": torch.from_numpy(arrays["result"]).float() / 2.0}
    games = torch.from_numpy(arrays["game"])
    held = games % 20 == 0
    train, test = torch.nonzero(~held).squeeze(1), torch.nonzero(held).squeeze(1)
    print(f"{len(games)} positions of {len(set(arrays['game'].tolist()))} games ({len(test)} held out), {len(names)} features")
    sf = arrays["sf"].astype(np.float64)
    print(f"Stockfish's score: mean {sf.mean():+.0f}, |score| median {np.median(np.abs(sf)):.0f}, beyond 300 in {np.mean(np.abs(sf) > 300):.0%}")
    for path in args.compare:
        error, corr, loss = judge(model_from_file(path, len(names)), data, test)
        print(f"   {Path(path).parent.name:12s}: error against Stockfish {error:.4f}, correlation {corr:.3f}, result log loss {loss:.4f}")
    model = EvalModel(len(names))
    target = args.mix * torch.tanh(data["sf"] / 2) + (1 - args.mix) * (2 * data["result"] - 1)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    batch = 16384
    for epoch in range(args.epochs):
        order = train[torch.randperm(len(train))]
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            optimiser.zero_grad()
            z = model(data["board"][rows], data["feat"][rows], data["phase"][rows])
            loss = ((torch.tanh(z / 2) - target[rows]) ** 2).mean() + model.penalty(args.decay, args.decay)
            loss.backward()
            optimiser.step()
        if epoch % 10 == 9 or epoch == args.epochs - 1:
            error, corr, result_loss = judge(model, data, test)
            print(f"   epoch {epoch + 1:3d}: error against Stockfish {error:.4f}, correlation {corr:.3f}, result log loss {result_loss:.4f}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps({"features": names, "unit": UNIT, "weights": model.flat_weights()}) + "\n")
    piece = (model.piece.detach() * SCORE_PER_LOGIT).round().tolist()
    print("   piece values (full board / bare board):", [[int(v) for v in row] for row in piece])
    top = sorted(zip(names, (model.own.detach()[0] * SCORE_PER_LOGIT).tolist(), (model.other.detach()[0] * SCORE_PER_LOGIT).tolist()), key=lambda t: -abs(t[1]))[:12]
    print("   largest feature weights (own, other; full board):", [(n, round(a), round(b)) for n, a, b in top])
    print(f"   written {out / 'eval.json'}")
