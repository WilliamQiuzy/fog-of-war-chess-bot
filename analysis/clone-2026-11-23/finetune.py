#!/usr/bin/env python3
"""Fine-tune the base FogNet to imitate one team's own decisions (CLONE_TEAM=gg Greek Gift, kv Knight Vision).

    cd ~/fow-sprint/repo && PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/finetune.py --name full-lr1e-4 --lr 1e-4 --epochs 5

Training rows are the team's decisions in the training games (every one, whatever the result,
each with weight one).  ``--mode full`` trains the whole network; ``--mode head`` trains only the
policy and promotion heads on a frozen trunk.  ``--loss all`` is the base trainer's own sum of
losses (``compute_losses``), ``--loss policy`` the move loss alone (policy + 0.1 * promotion).
The checkpoint kept is the one with the best top-1 on the validation games (never the test games).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import gglib
from sprint.train.model import LOSS_WEIGHTS, FogNet, build_planes
from sprint.train.train import learning_rate

LOG = logging.getLogger("finetune")
HEAD_PREFIXES = ("policy_from.", "policy_to.", "promo.")
GRAD_CLIP = 5.0


@torch.no_grad()
def validate(model: FogNet, split: gglib.Split, rows: np.ndarray, device: torch.device, batch_size: int,
             focus: int | None = None) -> dict[str, float]:
    """Bot-style top-1/top-3 plus losses and other-head accuracies on ``rows`` (network left in eval mode).

    ``select`` is the number checkpoints are compared on: top-1 over the decisions of versions
    ``focus`` and later when a focus version is given, else top-1 over all of ``rows``.
    """
    model.eval()
    index = torch.from_numpy(rows)
    ranks: list[np.ndarray] = []
    loss_sums: dict[str, float] = {}
    count_sums: dict[str, np.ndarray] = {}
    for start in range(0, len(index), batch_size):
        batch = gglib.to_device(split.samples.batch(index[start:start + batch_size]), device)
        out = model(build_planes(batch))
        rank, _ = gglib.played_rank(out, batch)
        ranks.append(rank.cpu().numpy())
        size = int(rank.shape[0])
        losses, counts = gglib.lean_losses(out, batch)
        for name, value in losses.items():  # belief/promo/risk are per-batch ratios; size-weighting is close enough
            loss_sums[name] = loss_sums.get(name, 0.0) + float(value) * size
        for name, pair in counts.items():
            count_sums[name] = count_sums.get(name, 0) + pair.cpu().numpy().astype(np.float64)
    rank_all = np.concatenate(ranks)
    summary = {f"loss_{name}": total / len(rank_all) for name, total in loss_sums.items()}
    summary.update({name: float(pair[0] / max(pair[1], 1.0)) for name, pair in count_sums.items()})
    recent = split.rows["version"][rows] >= (27 if focus is None else focus)  # 27: Greek Gift's newer versions
    late = split.rows["ply"][rows] >= 20
    summary.update(top1=float((rank_all == 0).mean()), top3=float((rank_all < 3).mean()), n=int(len(rank_all)),
                   top1_focus=float((rank_all[recent] == 0).mean()) if recent.any() else float("nan"),
                   top3_focus=float((rank_all[recent] < 3).mean()) if recent.any() else float("nan"),
                   n_focus=int(recent.sum()), focus_version=27 if focus is None else focus,
                   top1_focus_ply20plus=float((rank_all[recent & late] == 0).mean()) if (recent & late).any() else float("nan"),
                   n_focus_ply20plus=int((recent & late).sum()))
    summary["select"] = summary["top1"] if focus is None else summary["top1_focus"]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="run folder under runs/<team>-clone")
    parser.add_argument("--init", type=Path, default=gglib.BASE_CHECKPOINT)
    parser.add_argument("--mode", choices=("full", "head"), default="full")
    parser.add_argument("--loss", choices=("all", "policy"), default="all")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--evals-per-epoch", type=int, default=2)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-minutes", type=float, default=None, help="stop training after this much wall time")
    parser.add_argument("--train-percent", type=int, default=100,
                        help="use only this share of the training games (by stable game hash), for a learning curve")
    parser.add_argument("--train-min-version", type=int, default=None,
                        help="train only on the team's decisions from this version of it onwards")
    parser.add_argument("--focus-version", type=int, default=None,
                        help="choose the checkpoint by validation top-1 on decisions of this version and later")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    out = gglib.RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    train, val = gglib.load_split(gglib.split("train")), gglib.load_split(gglib.split("val"))
    train_rows, val_rows = train.targets, val.targets
    if args.train_min_version is not None:
        train_rows = train_rows[train.rows["version"][train_rows] >= args.train_min_version]
    if args.train_percent < 100:  # // 12 keeps this independent of the validation rule (hash % 12)
        train_rows = train_rows[(train.rows["game"][train_rows] // 12) % 100 < args.train_percent]
    saved = torch.load(args.init, map_location="cpu", weights_only=True)
    base_config: dict[str, Any] = dict(saved.get("config", {}))
    model = gglib.load_model(args.init, device)
    absent: tuple[str, ...] = model.absent  # heads the base checkpoint does not have: not trained, not saved
    for name, parameter in model.named_parameters():
        if name in absent or (args.mode == "head" and not name.startswith(HEAD_PREFIXES)):
            parameter.requires_grad_(False)
    trained_losses = [name for name in LOSS_WEIGHTS if not any(key.startswith(f"{name}_") for key in absent)]
    if set(trained_losses) != {"policy", "value", "belief", "danger", "check", "promo", "risk"}:
        raise SystemExit(f"gglib.lean_losses does not cover this checkpoint's heads: {trained_losses}")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = max(1, round(args.epochs * steps_per_epoch))
    eval_every = max(1, steps_per_epoch // args.evals_per_epoch)
    settings = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    settings.update(train_decisions=int(len(train_rows)), val_decisions=int(len(val_rows)),
                    train_games=int(len(np.unique(train.rows["game"][train_rows]))), val_games=int(len(val.games["g_id"])),
                    team=gglib.TEAM,
                    train_versions={str(int(version)): int(count) for version, count in
                                    zip(*np.unique(train.rows["version"][train_rows], return_counts=True))},
                    steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                    trainable_parameters=int(sum(parameter.numel() for parameter in trainable)),
                    absent_parameters=list(absent),
                    losses=trained_losses if args.loss == "all" and args.mode == "full" else ["policy", "promo"])
    # load_net reads "channels" and "blocks" from the config; keep the base's and add ours under one key.
    config = {**base_config, "finetune": settings}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    LOG.info("settings %s", json.dumps(settings))

    best: dict[str, Any] = {"top1": -1.0, "ce": float("inf"), "step": -1}
    started = time.monotonic()
    rng = np.random.default_rng(args.seed)
    order = np.empty(0, dtype=np.int64)
    cursor = 0

    def checkpoint(step: int, summary: dict[str, float]) -> None:
        improved = (summary["select"], -summary["loss_policy"]) > (best["top1"], -best["ce"])
        if improved:
            best.update(top1=summary["select"], ce=summary["loss_policy"], step=step)
            state = {"model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                               if name not in absent},
                     "config": config, "step": step, "eval": summary}
            temp = out / "ckpt-best.tmp"
            torch.save(state, temp)
            temp.replace(out / "ckpt-best.pt")
        LOG.info("val step %d top1 %.4f top3 %.4f ce %.4f | v%d+ top1 %.4f top3 %.4f ply20+ %.4f | value_acc %.3f risk_recall %.3f%s",
                 step, summary["top1"], summary["top3"], summary["loss_policy"], summary["focus_version"],
                 summary["top1_focus"], summary["top3_focus"], summary["top1_focus_ply20plus"],
                 summary["value_acc"], summary["risk_recall"], "  *best" if improved else "")

    with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
        summary = validate(model, val, val_rows, device, 1024, args.focus_version)
        log.write(json.dumps({"split": "val", "step": 0, "minutes": 0.0, **summary}) + "\n")
        checkpoint(0, summary)
        for step in range(total_steps):
            if cursor + args.batch > len(order):  # new pass over the training decisions
                order = np.concatenate([order[cursor:], rng.permutation(train_rows)])
                cursor = 0
            picks = torch.from_numpy(order[cursor:cursor + args.batch])
            cursor += args.batch
            rate = learning_rate(step, args.lr, args.warmup, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            model.train(args.mode == "full")  # a frozen trunk keeps its batch-norm statistics
            batch = gglib.to_device(train.samples.batch(picks), device)
            losses, _ = gglib.lean_losses(model(build_planes(batch)), batch)
            if args.loss == "all" and args.mode == "full":  # the base trainer's sum, over the heads the base has
                loss = sum(LOSS_WEIGHTS[name] * losses[name] for name in trained_losses)
            else:
                loss = losses["policy"] + LOSS_WEIGHTS["promo"] * losses["promo"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            optimizer.step()

            done = step + 1
            minutes = (time.monotonic() - started) / 60.0
            if done % 50 == 0 or done == total_steps:
                row = {"split": "train", "step": done, "lr": rate, "minutes": round(minutes, 2),
                       "samples_per_s": round(done * args.batch / max(minutes * 60.0, 1e-9)),
                       **{f"loss_{name}": float(value.detach()) for name, value in losses.items()}}
                log.write(json.dumps(row) + "\n")
                log.flush()
                LOG.info("step %d/%d lr %.2e loss_policy %.4f loss_value %.4f (%d samples/s, %.1f min)", done, total_steps,
                         rate, row["loss_policy"], row["loss_value"], row["samples_per_s"], minutes)
            out_of_time = args.max_minutes is not None and minutes >= args.max_minutes
            if done % eval_every == 0 or done == total_steps or out_of_time:
                summary = validate(model, val, val_rows, device, 1024, args.focus_version)
                log.write(json.dumps({"split": "val", "step": done, "minutes": round(minutes, 2), **summary}) + "\n")
                log.flush()
                checkpoint(done, summary)
            if out_of_time:
                LOG.info("stopping at step %d: time limit", done)
                break
    result = {"name": args.name, "best_step": best["step"], "best_val_select": best["top1"], "best_val_ce": best["ce"],
              "minutes": round((time.monotonic() - started) / 60.0, 2), "settings": settings}
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    LOG.info("done %s", json.dumps({key: value for key, value in result.items() if key != "settings"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
