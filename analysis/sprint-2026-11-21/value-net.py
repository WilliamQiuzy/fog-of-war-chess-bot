"""Does a network predict who wins a fogged game from the true position better than the tuned evaluation?

Same rows, target, row weights and held-out games as sprint.train.tune_eval (whose report gives the tuned
evaluation's held-out log loss), so the numbers compare directly.
    PYTHONPATH=. python value-net.py NAME KIND FIRST SECOND EPOCHS [DATA]
KIND: board (piece on each square only), feat (+ the evaluation's feature counts), grid (transformer, a ceiling).
"""
import json, math, sys, time
from pathlib import Path

import torch

from sprint.train import tune_eval

HOME = Path.home()
name, kind, first, second, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
reference = json.loads((HOME / "fow/runs/eval-v4/report.json").read_text())
args = reference["args"]
directory = Path(sys.argv[6]) if len(sys.argv) > 6 else Path(args["data"])
device = torch.device("cuda")
torch.manual_seed(0)

arrays, names = tune_eval.load_positions(directory, None)
ratings = tune_eval.load_team_ratings(Path(args["teams"]).expanduser(), Path(args["leaderboard"]).expanduser())
data = {key: torch.from_numpy(arrays[key]).to(device) for key in ("board", "feat", "phase")}
data["target"] = torch.from_numpy(arrays["result"]).to(device).to(torch.float32) / 2.0
data["weight"] = tune_eval.row_weights(torch.from_numpy(arrays["white_team"]).to(device),
                                       torch.from_numpy(arrays["black_team"]).to(device), ratings, float(args["rating_centre"]))
train_rows, val_rows = tune_eval.split_by_game(torch.from_numpy(arrays["game"]).to(device), int(args["holdout_every"]))
print(f"{name}: {len(train_rows)} rows, {len(val_rows)} held out, {len(names)} features; tuned evaluation held-out "
      f"{json.dumps({k: round(v, 4) for k, v in reference['val_loss'].items()})}", flush=True)


class Value(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.square = torch.nn.Embedding(64 * 13, first)
        self.feat = torch.nn.Linear(data["feat"].shape[1], first) if kind == "feat" else None
        self.dense = torch.nn.Linear(first, second)
        self.out = torch.nn.Linear(second, 1)
        self.register_buffer("offset", torch.arange(64) * 13)
        torch.nn.init.normal_(self.square.weight, std=0.05)

    def forward(self, board, feat):
        hidden = self.square(board.long() + self.offset).sum(dim=1)
        if self.feat is not None:
            hidden = hidden + self.feat(feat.float() / 8.0)
        return self.out(torch.relu(self.dense(torch.relu(hidden))))[:, 0]


class Grid(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.piece = torch.nn.Embedding(13, first)
        self.position = torch.nn.Parameter(torch.zeros(64, first))
        layer = torch.nn.TransformerEncoderLayer(first, 8, 4 * first, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, second, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(first)
        self.out = torch.nn.Linear(first, 1)
        torch.nn.init.normal_(self.position, std=0.02)

    def forward(self, board, feat):
        hidden = self.norm(self.encoder(self.piece(board.long()) + self.position))
        return self.out(hidden.mean(dim=1))[:, 0]


model = (Grid() if kind == "grid" else Value()).to(device)
amp = kind == "grid"
batch = 4096 if amp else 16384
steps = max(1, int(epochs * len(train_rows) / batch))
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4 if amp else 1e-3, weight_decay=1e-5)
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=5e-4 if amp else 1e-3, total_steps=steps, pct_start=0.05)


def held_out(rows):
    total = weight = 0.0
    losses_all = []
    model.eval()
    with torch.no_grad():
        for chunk in rows.split(32768):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(data["board"][chunk], data["feat"][chunk])
            losses = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), data["target"][chunk], reduction="none")
            losses_all.append(losses)
            total += float((losses * data["weight"][chunk]).sum())
            weight += float(data["weight"][chunk].sum())
    model.train()
    return total / max(weight, 1e-12), torch.cat(losses_all)


started = time.time()
for step in range(steps):
    rows = train_rows[torch.randint(len(train_rows), (batch,), device=device)]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(data["board"][rows], data["feat"][rows])
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), data["target"][rows], reduction="none")
    w = data["weight"][rows]
    loss = (losses * w).sum() / w.sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    schedule.step()
    if step % max(1, steps // 8) == 0 or step == steps - 1:
        print(f"{name}: step {step}/{steps} loss {float(loss):.4f} held-out {held_out(val_rows[::8])[0]:.4f} ({time.time() - started:.0f} s)", flush=True)

final, losses = held_out(val_rows)
report = {"name": name, "kind": kind, "first": first, "second": second, "epochs": epochs, "held_out": final,
          "tuned": reference["val_loss"]}
weight = data["weight"][val_rows]
phase = data["phase"][val_rows].long()
for label, low, high in (("opening", 20, 25), ("middle", 10, 20), ("ending", 0, 10)):
    pick = (phase >= low) & (phase < high)
    report[label] = float((losses[pick] * weight[pick]).sum() / weight[pick].sum())
out = HOME / "fow/runs" / name
out.mkdir(parents=True, exist_ok=True)
torch.save({"model": model.state_dict(), "kind": kind, "first": first, "second": second}, out / "value.pt")
(out / "report.json").write_text(json.dumps(report, indent=1))
print(f"{name}: FINAL held-out {final:.4f} (tuned evaluation {reference['val_loss']['all']:.4f}, material only "
      f"{reference['val_loss']['material']:.4f}) | by phase opening {report['opening']:.4f} middle {report['middle']:.4f} ending {report['ending']:.4f}", flush=True)
