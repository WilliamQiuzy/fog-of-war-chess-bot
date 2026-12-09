#!/usr/bin/env python3
"""The learner: starts the actors, turns their rows into policy updates, publishes the policy.

    python -m sprint.rl.learner --run ~/fow-sprint/runs/rl-a --start ~/fow-sprint/runs/box-v3-risk-128x10/ckpt-best.pt \
        --actors 56 --actor-devices cuda:1,cuda:1,cuda:0 --device cuda:0 --hours 3

An iteration waits for ``--rows`` new rows, estimates advantages with the full-board critic, takes
one clipped policy-gradient pass (none during the first ``--warmup`` iterations, while the critic
is still untrained), trains the critic, and rewrites ``policy/latest.pt`` for the actors.  Every
``--snapshot-every`` iterations the policy is also kept as ``policy/snap-<version>.pt`` and added
to ``policy/pool.json``: the actors draw opponents from that pool and the judge plays its members.

It ends after ``--hours`` of training (or ``--iterations``), or when a file named ``STOP`` appears
in the run folder; it then writes a last snapshot and names it in ``FINAL``.  ``--resume``
continues a run from its ``policy/state.pt``.  One JSON line per iteration goes to ``metrics.jsonl``.

The policy is held near an anchor: the policy the run starts from, or with ``--anchor-every N``
the policy as it stood at the last multiple of N updates.  A run that starts from a policy already
trained (``--start`` a snapshot of an earlier run) names the imitation network its opponents play
from with ``--imitation`` and can take that run's snapshots as opponents with ``--seed-pool``.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import multiprocessing
import os
import shutil
import time
from collections.abc import Callable, Sequence
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch

from sprint.bot.model_io import OPTIONAL_HEADS
from sprint.rl import actor
from sprint.rl.critic import BoardCritic
from sprint.rl.kinds import KINDS
from sprint.rl.ppo import (CRITIC_FIELDS, POLICY_FIELDS, PPOSettings, advantages, critic_update, evaluate_values,
                           explained_variance, policy_update, use_amp)
from sprint.rl.rollout import load_shards, pending, rows_in
from sprint.train.model import FogNet

LOG = logging.getLogger("learner")
TRAINING_FIELDS = (*POLICY_FIELDS, *CRITIC_FIELDS)
POLL_SECONDS = 0.5
JOIN_SECONDS = 30.0
WARMUP_CRITIC_EPOCHS = 3


def save_atomically(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def policy_state(model: FogNet, config: dict[str, int], version: int) -> dict[str, Any]:
    """What a policy file holds; ``sprint.bot.model_io.load_net`` reads it as a checkpoint."""
    return {"model": {name: values.detach().cpu() for name, values in model.state_dict().items()},
            "config": config, "version": version}


def write_pool(folder: Path, names: list[str]) -> None:
    temporary = folder / ".pool.json.tmp"
    temporary.write_text(json.dumps({"snapshots": names}) + "\n")
    os.replace(temporary, folder / "pool.json")


def seed_pool(folder: Path, sources: Sequence[Path]) -> list[str]:
    """Copy policy files of an earlier run into ``folder`` as ``seed-<name>``; returns the new names.

    They are opponents for the actors only: the judge plays ``snap-*`` files.
    """
    names = [f"seed-{source.name}" for source in sources]
    if len(set(names)) != len(names):
        raise ValueError("two pool seeds have the same file name")
    for source, name in zip(sources, names):
        shutil.copyfile(source, folder / name)
    return names


def parse_cpus(text: str | None) -> list[int]:
    """'0-3,8' -> [0, 1, 2, 3, 8]; an empty list when nothing is given."""
    cpus: list[int] = []
    for part in (text or "").split(","):
        if "-" in part:
            low, high = part.split("-")
            cpus.extend(range(int(low), int(high) + 1))
        elif part.strip():
            cpus.append(int(part))
    return cpus


def game_statistics(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    """How the learning seat fared against each kind of opponent in the finished games."""
    stats: dict[str, float] = {"games": float(len(arrays["g_kind"]))}
    if len(arrays["g_kind"]):
        stats["plies"] = float(arrays["g_plies"].mean())
        stats["king_taken"] = float(arrays["g_decided"].mean())
    for kind, name in enumerate(KINDS):
        chosen = arrays["g_kind"] == kind
        stats[f"games_{name}"] = float(chosen.sum())
        if chosen.any():
            stats[f"score_{name}"] = float((arrays["g_score"][chosen] + 1.0).mean() / 2.0)  # share of the points
    return stats


def load_weights(model: FogNet, saved: dict[str, Any], source: Path) -> None:
    """Load a checkpoint's weights, refusing one that is not this network (heads the bots can do without aside)."""
    missing, unexpected = model.load_state_dict(saved["model"], strict=False)
    if unexpected or any(not name.startswith(OPTIONAL_HEADS) for name in missing):
        raise ValueError(f"{source} does not fit the network: missing={missing}, unexpected={unexpected}")


class Learner:
    """The networks, their optimisers and the bookkeeping of one run."""

    def __init__(self, start: Path, device: torch.device, settings: PPOSettings, lr: float, critic_lr: float,
                 warmup: int, seed: int, imitation: Path | None = None, anchor_every: int = 0) -> None:
        saved = torch.load(start, map_location="cpu", weights_only=True)
        stored = saved.get("config", {})
        self.config = {"channels": int(stored.get("channels", 128)), "blocks": int(stored.get("blocks", 10))}
        self.device = device
        self.settings = settings
        self.warmup = warmup
        self.model = FogNet(**self.config)
        load_weights(self.model, saved, start)
        self.reference = copy.deepcopy(self.model).requires_grad_(False)  # the anchor the policy is held near
        self.imitation = copy.deepcopy(self.model).requires_grad_(False)  # what the fixed opponents play from
        if imitation is not None:
            other = torch.load(imitation, map_location="cpu", weights_only=True)
            theirs = other.get("config", {})
            if {"channels": int(theirs.get("channels", 128)), "blocks": int(theirs.get("blocks", 10))} != self.config:
                raise ValueError(f"{imitation} is not a network of the shape of {start}")
            load_weights(self.imitation, other, imitation)
        self.apart = imitation is not None or anchor_every > 0  # the anchor is, or will be, another policy
        self.anchor_every = anchor_every
        self.anchor_version = 0  # the policy version the anchor is a copy of
        self.critic = BoardCritic()
        for network in (self.model, self.reference, self.imitation, self.critic):
            network.to(device)
            if device.type == "cuda":
                network.to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)
        self.scaler = torch.amp.GradScaler(device.type, enabled=use_amp(device))
        self.critic_scaler = torch.amp.GradScaler(device.type, enabled=use_amp(device))
        self.generator = torch.Generator().manual_seed(seed)
        self.version = 0
        self.iteration = 0
        self.snapshots: list[str] = []
        self.trained_seconds = 0.0

    def state(self) -> dict[str, Any]:
        return {"model": self.model.state_dict(), "critic": self.critic.state_dict(),
                "reference": self.reference.state_dict(), "anchor_version": self.anchor_version,
                "optimizer": self.optimizer.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(),
                "version": self.version, "iteration": self.iteration, "snapshots": self.snapshots,
                "trained_seconds": self.trained_seconds}

    def restore(self, path: Path) -> None:
        saved = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(saved["model"])
        self.critic.load_state_dict(saved["critic"])
        if "reference" in saved:  # states from before the anchor could move hold none: it is the start
            self.reference.load_state_dict(saved["reference"])
            self.anchor_version = int(saved.get("anchor_version", 0))
        self.optimizer.load_state_dict(saved["optimizer"])
        self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        self.version, self.iteration = int(saved["version"]), int(saved["iteration"])
        self.snapshots = list(saved["snapshots"])
        self.trained_seconds = float(saved["trained_seconds"])

    def iterate(self, arrays: dict[str, np.ndarray]) -> dict[str, float]:
        """One iteration on freshly collected rows; returns its metrics."""
        data = {name: torch.from_numpy(arrays[name]).to(self.device) for name in TRAINING_FIELDS}
        values = evaluate_values(self.critic, data)
        advantage, target = advantages(arrays["reward"], arrays["done"], values.cpu().numpy(), self.settings.lam)
        advantage_t = torch.from_numpy(advantage).to(self.device)
        target_t = torch.from_numpy(target).to(self.device)
        metrics: dict[str, float] = {
            "rows": float(len(advantage)), "explained": explained_variance(values, target_t),
            "advantage_spread": float(advantage.std()),
            "version_lag": float(self.version - arrays["version"].mean()),
        }
        warming = self.iteration < self.warmup
        if not warming:
            metrics.update(policy_update(self.model, self.reference, self.optimizer, self.scaler, data, advantage_t,
                                         self.settings, self.generator,
                                         imitation=self.imitation if self.apart else None))
            self.version += 1
        metrics["anchor_version"] = float(self.anchor_version)  # the anchor this iteration's update was held to
        if not warming and self.anchor_every > 0 and self.version % self.anchor_every == 0:
            self.reference.load_state_dict(self.model.state_dict())
            self.anchor_version = self.version
        metrics.update(critic_update(self.critic, self.critic_optimizer, self.critic_scaler, data, target_t,
                                     self.settings.minibatch, WARMUP_CRITIC_EPOCHS if warming else 1,
                                     self.generator))
        self.iteration += 1
        return metrics

    def publish(self, policy: Path, snapshot: bool) -> None:
        """Rewrite latest.pt and the resume state; with ``snapshot`` also keep this version in the pool."""
        state = policy_state(self.model, self.config, self.version)
        save_atomically(policy / "latest.pt", state)
        name = f"snap-{self.version:06d}.pt"
        if snapshot and name not in self.snapshots:
            save_atomically(policy / name, state)
            self.snapshots = [*self.snapshots, name]
            write_pool(policy, self.snapshots)
        save_atomically(policy / "state.pt", self.state())


def wait_for_rows(folder: Path, wanted: int, stop: Path, deadline: float,
                  alive: Callable[[], int]) -> list[Path] | None:
    """The oldest shards holding at least ``wanted`` rows.

    None if the run is told to stop, its time is up, or no actor is left to write rows.
    """
    while True:
        found, rows = [], 0
        for path in pending(folder):
            found.append(path)
            rows += rows_in(path)
            if rows >= wanted:
                return found
        if stop.exists() or time.monotonic() >= deadline:
            return None
        if alive() == 0:
            LOG.error("every actor has died; see %s", folder.parent / "actors")
            return None
        time.sleep(POLL_SECONDS)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True, help="the checkpoint the policy starts from")
    parser.add_argument("--imitation", type=Path, default=None,
                        help="the imitation checkpoint the fixed opponents play from (default: --start)")
    parser.add_argument("--anchor-every", type=int, default=0,
                        help="policy updates after which the anchor becomes the current policy (0: it stays at --start)")
    parser.add_argument("--seed-pool", type=Path, nargs="*", default=[],
                        help="policy files of an earlier run to start the snapshot pool with")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actors", type=int, default=2)
    parser.add_argument("--actor-devices", default="cpu", help="comma-separated; actors take them in turn")
    parser.add_argument("--actor-cpus", default=None, help="cores to pin actors to, e.g. 0-55 (Linux)")
    parser.add_argument("--envs", type=int, default=256, help="games per actor")
    parser.add_argument("--shard-rows", type=int, default=8192)
    parser.add_argument("--mix", type=float, nargs=4, default=[0.40, 0.20, 0.10, 0.30],
                        metavar=("SELF", "SNAPSHOT", "IMITATION", "PUNISHER"))
    parser.add_argument("--rows", type=int, default=400_000, help="rows per iteration")
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--magnet", type=float, default=0.05)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=0.5, help="of the learning policy's move distribution")
    parser.add_argument("--warmup", type=int, default=2, help="first iterations that train the critic only")
    parser.add_argument("--snapshot-every", type=int, default=10)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--iterations", type=int, default=None, help="stop after this many (default: by --hours)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.run = args.run.expanduser()
    if (args.run / "policy" / "latest.pt").exists() and not args.resume:
        parser.error(f"{args.run} already holds a run; pass --resume or pick another folder")
    return args


def start_actors(args: argparse.Namespace, offset: int) -> list[BaseProcess]:
    devices = [name.strip() for name in args.actor_devices.split(",") if name.strip()]
    cpus = parse_cpus(args.actor_cpus)
    context = multiprocessing.get_context("spawn")
    workers = []
    for index in range(args.actors):
        config = actor.ActorConfig(run=str(args.run), worker=index, device=devices[index % len(devices)],
                                   envs=args.envs, seed=args.seed + 1000 * offset, shard_rows=args.shard_rows,
                                   mix=tuple(args.mix), max_pending=max(8, 3 * args.rows // (2 * args.shard_rows)),
                                   temperature=args.temperature,
                                   cpu=cpus[index % len(cpus)] if cpus else None)
        process = context.Process(target=actor.main, args=(config,), name=f"actor-{index}")
        process.start()
        workers.append(process)
    LOG.info("started %d actors", len(workers))
    return workers


def train(args: argparse.Namespace, learner: Learner, workers: list[BaseProcess], log: TextIO) -> None:
    """Iterate until the time or iteration budget is spent, STOP appears, or no actor is left."""
    policy, shards, stop = args.run / "policy", args.run / "shards", args.run / "STOP"
    budget = args.hours * 3600.0
    last = learner.iteration + args.iterations if args.iterations is not None else None

    def alive() -> int:
        return sum(process.is_alive() for process in workers)

    running = len(workers)
    while learner.trained_seconds < budget and not stop.exists() and (last is None or learner.iteration < last):
        waited = time.monotonic()
        paths = wait_for_rows(shards, args.rows, stop, waited + budget - learner.trained_seconds, alive)
        if paths is None:
            return
        if alive() < running:
            running = alive()
            LOG.error("only %d of %d actors are still running; see %s", running, len(workers), args.run / "actors")
        collected = time.monotonic()
        arrays = load_shards(paths)
        for path in paths:
            path.unlink()
        metrics = learner.iterate(arrays)
        learned = learner.iteration - args.warmup
        learner.publish(policy, snapshot=learned > 0 and learned % args.snapshot_every == 0)
        finished = time.monotonic()
        learner.trained_seconds += finished - waited
        row = {"iteration": learner.iteration, "version": learner.version, **metrics, **game_statistics(arrays),
               "wait_s": round(collected - waited, 2), "train_s": round(finished - collected, 2),
               "hours": round(learner.trained_seconds / 3600.0, 4),
               "actors_alive": alive()}
        log.write(json.dumps(row) + "\n")
        log.flush()
        LOG.info("iteration %d (v%d): %d rows in %.0f s + %.0f s; vs imitation %.3f, punisher %.3f, snapshot %.3f; "
                 "entropy %.3f, to anchor (v%d) %.4f, to imitation %.4f, moved %.4f, explained %.2f",
                 learner.iteration, learner.version, int(metrics["rows"]), collected - waited, finished - collected,
                 row.get("score_imitation", float("nan")), row.get("score_punisher", float("nan")),
                 row.get("score_snapshot", float("nan")), metrics.get("entropy", float("nan")),
                 int(metrics["anchor_version"]), metrics.get("to_anchor", float("nan")),
                 metrics.get("to_imitation", float("nan")), metrics.get("moved", float("nan")), metrics["explained"])


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run, policy, shards, stop = args.run, args.run / "policy", args.run / "shards", args.run / "STOP"
    policy.mkdir(parents=True, exist_ok=True)
    shards.mkdir(parents=True, exist_ok=True)
    settings = PPOSettings(clip=args.clip, magnet=args.magnet, entropy=args.entropy, lam=args.lam,
                           minibatch=args.minibatch, epochs=args.epochs, target_kl=args.target_kl,
                           temperature=args.temperature)
    torch.manual_seed(args.seed)
    learner = Learner(args.start.expanduser(), torch.device(args.device), settings, args.lr, args.critic_lr,
                      args.warmup, args.seed, imitation=args.imitation.expanduser() if args.imitation else None,
                      anchor_every=args.anchor_every)
    if args.resume:
        learner.restore(policy / "state.pt")
        for leftover in pending(shards):  # rows of the policy before the stop: too stale to learn from
            leftover.unlink()
        stop.unlink(missing_ok=True)
        (run / "FINAL").unlink(missing_ok=True)
        LOG.info("resumed at iteration %d, version %d", learner.iteration, learner.version)
    else:
        save_atomically(policy / "imitation.pt", policy_state(learner.imitation, learner.config, 0))
        learner.snapshots = seed_pool(policy, [source.expanduser() for source in args.seed_pool])
        learner.publish(policy, snapshot=True)
    record = {key: ([str(item) for item in value] if isinstance(value, list) and value and isinstance(value[0], Path)
                    else str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    (run / "config.json").write_text(json.dumps(record, indent=1) + "\n")

    workers = start_actors(args, learner.iteration)
    try:
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log:
            train(args, learner, workers, log)
    finally:
        stop.touch()
        learner.publish(policy, snapshot=True)
        (run / "FINAL").write_text(f"snap-{learner.version:06d}.pt\n")
        patience = time.monotonic() + JOIN_SECONDS
        for process in workers:
            process.join(timeout=max(0.0, patience - time.monotonic()))
            if process.is_alive():
                process.terminate()
        LOG.info("stopped after %.2f h, iteration %d, version %d", learner.trained_seconds / 3600.0,
                 learner.iteration, learner.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
