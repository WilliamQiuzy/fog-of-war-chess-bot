#!/usr/bin/env python3
"""Train the observation-history network on encoded arena replays.

    python -m sprint.train.train --data ~/fow-sprint/data/dataset --out ~/fow-sprint/runs/v0 \
        --leaderboard ~/fow-sprint/data/leaderboard.json --steps 20000

The whole dataset is loaded onto the training device.  Metrics go to
``metrics.jsonl``; ``ckpt-last.pt`` is rewritten at every evaluation and
``ckpt-best.pt`` whenever the held-out policy loss improves (the held-out truth loss, when the
data carries truth labels).  ``--resume`` continues from ``ckpt-last.pt`` (weights, optimizer
state and step count).

``--init CKPT`` starts a new run from the weights of a checkpoint, which may lack the heads a
bot can do without (a network from before the truth head gets a fresh one).  With
``--freeze-trunk`` only the truth head learns and the batch-norm statistics stay where they were:
the control arm that asks whether the head can be fitted on top of an unchanged network.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch

from sprint.train.data import Samples, load_team_ratings, policy_weights, split_by_game
from sprint.train.model import LOSS_WEIGHTS, OPTIONAL_HEADS, TRUTH_HEAD, FogNet, build_planes, compute_losses

LOG = logging.getLogger("train")
DEFAULT_RATING = 1800.0
MAX_TEAMS = 4096
# Whose moves the policy imitates (data.policy_weights); main() sets it from the command line.
POLICY: dict[str, Any] = {"centre": 1800.0, "width": 100.0, "by_result": (0.5, 0.7, 1.0)}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def learning_rate(step: int, base: float, warmup: int, total: int) -> float:
    """Linear warm-up followed by a cosine decay to zero."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def load_init(model: FogNet, path: Path, device: torch.device) -> None:
    """Start ``model`` from the weights in a checkpoint, refusing one that is not this network (heads a bot can do without aside)."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if "model" not in saved:
        raise ValueError(f"{path} holds no network weights")
    try:
        missing, unexpected = model.load_state_dict(saved["model"], strict=False)
    except RuntimeError as error:  # a tensor of another size: a network of another width
        raise ValueError(f"{path} does not fit the network: {error}") from error
    if unexpected or any(not name.startswith(OPTIONAL_HEADS) for name in missing):
        raise ValueError(f"{path} does not fit the network: missing={missing}, unexpected={unexpected}")


def freeze_trunk(model: FogNet) -> None:
    """Leave only the truth head to learn (``_train_mode`` keeps the trunk's batch-norm statistics where they are)."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(TRUTH_HEAD))


def _train_mode(model: FogNet) -> None:
    """``model.train()``, except that a frozen trunk stays in evaluation mode: batch-norm statistics move in train mode."""
    model.train()
    if not any(parameter.requires_grad for parameter in (*model.stem.parameters(), *model.tower.parameters())):
        model.stem.eval()
        model.tower.eval()


def _forward(
    model: FogNet,
    samples: Samples,
    rows: torch.Tensor,
    ratings: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    batch = samples.batch(rows)
    weights = policy_weights(batch, ratings, **POLICY)
    planes = build_planes(batch)
    if device.type == "cuda":
        planes = planes.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(planes)
    else:
        out = model(planes)
    return compute_losses(out, batch, weights)


@torch.no_grad()
def evaluate(
    model: FogNet,
    samples: Samples,
    rows: torch.Tensor,
    ratings: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    """Size-weighted average of every loss and metric over ``rows``."""
    model.eval()
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        losses, metrics = _forward(model, samples, chunk, ratings, device)
        values = {**{f"loss_{name}": float(loss) for name, loss in losses.items()}, **metrics}
        for name, value in values.items():
            if not math.isnan(value):
                totals[name] = totals.get(name, 0.0) + value * len(chunk)
                counts[name] = counts.get(name, 0) + len(chunk)
    _train_mode(model)
    return {name: totals[name] / counts[name] for name in totals}


def _save(path: Path, state: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--leaderboard", type=Path, default=None, help="leaderboard JSON for team ratings")
    parser.add_argument("--policy-centre", type=float, default=POLICY["centre"],
                        help="a mover's rating at which its moves count half as moves to imitate")
    parser.add_argument("--policy-width", type=float, default=POLICY["width"], help="how sharply that falls off (rating points)")
    parser.add_argument("--policy-result", type=float, nargs=3, default=list(POLICY["by_result"]), metavar=("LOST", "DREW", "WON"),
                        help="weight of a move by how its game ended for the mover")
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--holdout-every", type=int, default=50, help="one game in this many is validation")
    parser.add_argument("--resume", action="store_true", help="continue from ckpt-last.pt in --out")
    parser.add_argument("--init", type=Path, default=None, metavar="CKPT",
                        help="start from the weights in this checkpoint (not with --resume); heads it lacks start fresh")
    parser.add_argument("--truth-weight", type=float, default=None, metavar="W",
                        help=f"weight of the truth loss (default: {LOSS_WEIGHTS['truth']})")
    parser.add_argument("--freeze-trunk", action="store_true",
                        help="train only the truth head; the rest of the network, batch-norm statistics included, stays as it is")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.init is not None and args.resume:
        parser.error("--init and --resume do not go together: --resume continues a run of this directory, --init starts a new one")
    if args.truth_weight is not None and not (math.isfinite(args.truth_weight) and args.truth_weight >= 0.0):
        parser.error("--truth-weight must be a number that is not negative")
    if args.truth_weight is not None:
        LOSS_WEIGHTS["truth"] = args.truth_weight
    POLICY.update(centre=args.policy_centre, width=args.policy_width, by_result=tuple(args.policy_result))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data, out = args.data.expanduser(), args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    samples = Samples.load(data, device, args.limit_shards)
    if args.freeze_trunk and samples.legal_truth is None:
        parser.error("--freeze-trunk trains the truth head alone: the data in --data carries no truth labels")
    if args.leaderboard is not None:
        ratings = load_team_ratings(data / "teams.json", args.leaderboard.expanduser()).to(device)
    else:
        ratings = torch.full((MAX_TEAMS,), DEFAULT_RATING, device=device)
    train_rows, val_rows = split_by_game(samples.tensors["game"], args.holdout_every)
    config = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    config.update(device=str(device), samples=len(samples), train=len(train_rows), val=len(val_rows), truth_weight=LOSS_WEIGHTS["truth"])
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    LOG.info("config %s", json.dumps(config))

    model = FogNet(channels=args.channels, blocks=args.blocks).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    if args.init is not None:
        load_init(model, args.init.expanduser(), device)
        LOG.info("initialised from %s", args.init)
    if args.freeze_trunk:
        freeze_trunk(model)
        _train_mode(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    first_step = 0
    best = float("inf")
    best_by = "loss_truth" if samples.legal_truth is not None else "loss_policy"  # the held-out loss that makes a checkpoint the best
    if args.resume:
        saved = torch.load(out / "ckpt-last.pt", map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_step, best = int(saved["step"]), float(saved.get("best", best))
        LOG.info("resumed from step %d", first_step)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + first_step)
    started = time.monotonic()
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
        for step in range(first_step, args.steps):
            rate = learning_rate(step, args.lr, args.warmup, args.steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            picks = torch.randint(len(train_rows), (args.batch,), generator=generator).to(device)
            losses, metrics = _forward(model, samples, train_rows[picks], ratings, device)
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            done = step + 1
            if done % args.log_every == 0 or done == args.steps:
                elapsed = time.monotonic() - started
                row = {"step": done, "lr": rate,
                       "samples_per_s": round((done - first_step) * args.batch / max(elapsed, 1e-9)),
                       **{f"loss_{name}": float(loss.detach()) for name, loss in losses.items()}, **metrics}
                log.write(json.dumps({"split": "train", **row}) + "\n")
                log.flush()
                LOG.info("step %d loss %.4f policy_top1 %.3f (%d samples/s)", done, row["loss_total"],
                         metrics["policy_top1"], row["samples_per_s"])
            if done % args.eval_every == 0 or done == args.steps:
                summary = evaluate(model, samples, val_rows, ratings, device, args.batch)
                log.write(json.dumps({"split": "val", "step": done, **summary}) + "\n")
                log.flush()
                LOG.info("eval step %d %s", done, json.dumps({k: round(v, 4) for k, v in summary.items()}))
                improved = summary.get(best_by, float("inf")) < best
                best = min(best, summary.get(best_by, float("inf")))
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
                         "step": done, "eval": summary, "best": best}
                _save(out / "ckpt-last.pt", state)
                if improved or not (out / "ckpt-best.pt").exists():
                    _save(out / "ckpt-best.pt", state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
