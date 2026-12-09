"""An actor process: many games at once, the network alone choosing every move.

Each game pits the learning policy against one kind of opponent: itself (both seats learn), an
earlier snapshot of itself, the imitation policy it started from, or the punisher.  Every step
gathers the decisions due in all games, runs each network once over its share, plays the moves and
keeps the learning seats' rows; finished games go to the learner as shard files.  The learning
policy and its snapshots play at the run's ``temperature``; the imitation policy and the punisher
at temperatures drawn per game.

Files in the run folder: ``policy/latest.pt`` (reloaded whenever the learner rewrites it),
``policy/imitation.pt``, ``policy/pool.json`` (snapshots to draw opponents from), ``shards/``,
and ``STOP``, whose appearance ends the actor.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import numpy as np
import torch

from sprint.rl import punisher
from sprint.rl.game import Decision, FogGame
from sprint.rl.kinds import IMITATION, KINDS, PUNISHER, SELF, SNAPSHOT
from sprint.rl.moves import encode_moves, pad_moves
from sprint.rl.ppo import policy_log_probs
from sprint.rl.rollout import INPUT_FIELDS, INPUT_TYPES, RowBuffer, make_row, pending
from sprint.train.model import FogNet

LOG = logging.getLogger("actor")
LATEST, START = "latest", "imitation"
SNAPSHOT_SLOTS = ("snapshot-a", "snapshot-b")
SYNC_STEPS = 8  # steps between looks at latest.pt and STOP
POOL_STEPS = 300  # steps between fresh draws of the two snapshot opponents
REPORT_SECONDS = 60.0
PAUSE_SECONDS = 0.5
# What the punisher may be like in a game: drawn afresh for each.
UPTAKES = (0.6, 0.8, 1.0)
SIGHTS = (0.5, 0.8, 1.0)
TEMPERATURES = (0.7, 1.0)
IMITATION_TEMPERATURES = (0.5, 1.0)  # the plain imitation opponent: sharpened like the learner, or as trained


@dataclass(frozen=True)
class ActorConfig:
    run: str
    worker: int
    device: str = "cpu"
    envs: int = 256
    seed: int = 0
    shard_rows: int = 8192
    mix: tuple[float, float, float, float] = (0.40, 0.20, 0.10, 0.30)  # self, snapshot, imitation, punisher
    max_pending: int = 100  # shard files waiting for the learner before the actor pauses
    temperature: float = 0.5  # of the learning policy and its snapshots
    cpu: int | None = None  # pin the process to this core (Linux)
    max_steps: int | None = None  # for tests: stop after this many steps


@dataclass
class Table:
    """One game and who sits at it."""

    game: FogGame
    kind: int
    learner: chess.Color | None  # the learning seat; None when both seats learn
    slot: str = START  # the other seat's network
    temperature: float = 1.0  # at which the other seat samples, when it is not a punisher
    style: punisher.Punisher | None = None
    rows: dict = field(default_factory=lambda: {chess.WHITE: [], chess.BLACK: []})

    def learns(self, side: chess.Color) -> bool:
        return self.learner is None or self.learner == side


def read_policy(path: Path, device: torch.device) -> tuple[FogNet, int]:
    """A policy file as a network in evaluation mode, and its version."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved.get("config", {})
    model = FogNet(channels=int(config.get("channels", 128)), blocks=int(config.get("blocks", 10)))
    model.load_state_dict(saved["model"], strict=False)
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model, int(saved.get("version", 0))


def stack_inputs(decisions: list[Decision], encoded: list[tuple[np.ndarray, np.ndarray]],
                 device: torch.device) -> dict[str, torch.Tensor]:
    """The decisions' network inputs and their (already encoded) move lists as one batch on ``device``."""
    arrays = {}
    for name in INPUT_FIELDS:
        stacked = np.stack([decision.inputs[name] for decision in decisions])
        arrays[name] = stacked.astype(INPUT_TYPES[name]) if name in INPUT_TYPES else stacked
    arrays["mv_index"], arrays["mv_promo"], arrays["mv_count"] = pad_moves(encoded)
    return {name: torch.from_numpy(np.ascontiguousarray(values)).to(device) for name, values in arrays.items()}


class Actor:
    def __init__(self, config: ActorConfig) -> None:
        self.config = config
        self.run = Path(config.run)
        self.device = torch.device(config.device)
        self.rng = np.random.default_rng([config.seed, config.worker])
        self._parent = os.getppid()
        self.nets: dict[str, FogNet] = {}
        self.nets[START], _ = read_policy(self.run / "policy" / "imitation.pt", self.device)
        self.nets[LATEST], self.version = read_policy(self.run / "policy" / "latest.pt", self.device)
        self._latest_stamp = self._stamp(self.run / "policy" / "latest.pt")
        self.buffer = RowBuffer()
        self.shards = 0
        self.games = 0
        self.plies = 0
        self._draw_snapshots()
        self.tables = [self._new_table() for _ in range(config.envs)]

    # ------------------------------------------------------------------ files

    @staticmethod
    def _stamp(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except FileNotFoundError:
            return -1

    def stop_requested(self) -> bool:
        """STOP has appeared, or the process that started this actor is gone."""
        return (self.run / "STOP").exists() or os.getppid() != self._parent

    def _sync(self) -> None:
        path = self.run / "policy" / "latest.pt"
        stamp = self._stamp(path)
        if stamp == self._latest_stamp:
            return
        try:
            self.nets[LATEST], self.version = read_policy(path, self.device)
            self._latest_stamp = stamp
        except Exception as error:  # noqa: BLE001 - keep playing with the weights in hand, try again later
            LOG.warning("could not reload %s: %r", path, error)

    def _draw_snapshots(self) -> None:
        """Pick this actor's two snapshot opponents afresh from the pool."""
        try:
            names = json.loads((self.run / "policy" / "pool.json").read_text())["snapshots"]
        except (OSError, ValueError, KeyError) as error:
            LOG.warning("no snapshot pool: %r", error)
            return
        for slot in SNAPSHOT_SLOTS:
            if not names:
                break
            name = names[int(self.rng.integers(len(names)))]
            try:
                self.nets[slot], _ = read_policy(self.run / "policy" / name, self.device)
            except Exception as error:  # noqa: BLE001 - the slot keeps what it had
                LOG.warning("could not load snapshot %s: %r", name, error)

    # ------------------------------------------------------------------ games

    def _new_table(self) -> Table:
        kind = int(self.rng.choice(len(KINDS), p=np.asarray(self.config.mix) / sum(self.config.mix)))
        slots = [slot for slot in SNAPSHOT_SLOTS if slot in self.nets]
        if kind == SNAPSHOT and not slots:
            kind = IMITATION
        if kind == SELF:
            return Table(FogGame(), kind, None)
        learner = chess.WHITE if self.rng.random() < 0.5 else chess.BLACK
        if kind == SNAPSHOT:
            return Table(FogGame(), kind, learner, slot=slots[int(self.rng.integers(len(slots)))],
                         temperature=self.config.temperature)
        if kind == PUNISHER:
            style = punisher.Punisher(float(self.rng.choice(UPTAKES)), float(self.rng.choice(SIGHTS)),
                                      float(self.rng.choice(TEMPERATURES)))
            return Table(FogGame(), kind, learner, style=style)
        return Table(FogGame(), kind, learner, temperature=float(self.rng.choice(IMITATION_TEMPERATURES)))

    def _finish(self, table: Table) -> None:
        game = table.game
        for side in (chess.WHITE, chess.BLACK):
            if table.learns(side):
                self.buffer.add_chain(table.rows[side], game.score(side))
        seat = chess.WHITE if table.learner is None else table.learner
        self.buffer.add_game(table.kind, game.score(seat), game.plies, game.result[1] == "King capturable")
        self.games += 1

    def _opponent_move(self, table: Table, decision: Decision, log_probs: np.ndarray) -> int:
        """A non-learning seat's move from its network's log-probabilities (at the run's temperature)."""
        temperature = table.style.temperature if table.style is not None else table.temperature
        scaled = log_probs * (self.config.temperature / temperature)
        weights = np.exp(scaled - scaled.max())
        weights /= weights.sum()
        if table.style is not None:
            return punisher.choose(table.game.board, decision.moves, weights, table.style, self.rng)
        return int(self.rng.choice(len(weights), p=weights))

    @torch.no_grad()
    def step(self) -> None:
        """One move in every game."""
        decisions = [table.game.decision() for table in self.tables]
        encoded = [encode_moves(decision.moves, decision.side) for decision in decisions]
        groups: dict[str, list[int]] = {}
        for index, (table, decision) in enumerate(zip(self.tables, decisions)):
            groups.setdefault(LATEST if table.learns(decision.side) else table.slot, []).append(index)
        chosen: list[chess.Move | None] = [None] * len(self.tables)
        for net, members in groups.items():
            batch = stack_inputs([decisions[index] for index in members], [encoded[index] for index in members],
                                 self.device)
            log_probs = policy_log_probs(self.nets[net], batch, self.config.temperature)
            log_probs = log_probs.cpu().numpy().astype(np.float64)
            for row, index in enumerate(members):
                table, decision = self.tables[index], decisions[index]
                own = log_probs[row, :len(decision.moves)]
                if net == LATEST:
                    weights = np.exp(own - own.max())
                    action = int(self.rng.choice(len(own), p=weights / weights.sum()))
                    table.rows[decision.side].append(
                        make_row(decision, encoded[index], action, float(own[action]), table.kind, self.version))
                else:
                    action = self._opponent_move(table, decision, own)
                chosen[index] = decision.moves[action]
        for index, table in enumerate(self.tables):
            table.game.play(chosen[index])
            self.plies += 1
            if table.game.result is not None:
                self._finish(table)
                self.tables[index] = self._new_table()

    # ------------------------------------------------------------------ loop

    def _flush(self) -> None:
        folder = self.run / "shards"
        self.buffer.flush(folder, f"w{self.config.worker:03d}-{self.shards:07d}")
        self.shards += 1
        while len(pending(folder)) > self.config.max_pending and not self.stop_requested():
            time.sleep(PAUSE_SECONDS)

    def loop(self) -> None:
        started = reported = time.monotonic()
        steps = 0
        while self.config.max_steps is None or steps < self.config.max_steps:
            if steps % SYNC_STEPS == 0:
                if self.stop_requested():
                    break
                self._sync()
            if steps % POOL_STEPS == POOL_STEPS - 1:
                self._draw_snapshots()
            self.step()
            steps += 1
            if len(self.buffer) >= self.config.shard_rows:
                self._flush()
            now = time.monotonic()
            if now - reported >= REPORT_SECONDS:
                reported = now
                LOG.info("worker %d: %d steps, %d games, %.0f plies/s, version %d", self.config.worker, steps,
                         self.games, self.plies / (now - started), self.version)


def main(config: ActorConfig) -> None:
    """Entry point of an actor process."""
    log_folder = Path(config.run) / "actors"
    log_folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        filename=str(log_folder / f"w{config.worker:03d}.log"))
    if config.cpu is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {config.cpu})
        except OSError as error:  # an unpinned actor still works
            LOG.warning("worker %d could not be pinned to core %d: %r", config.worker, config.cpu, error)
    torch.set_num_threads(1)
    try:
        Actor(config).loop()
    except Exception:  # noqa: BLE001 - the log is the only place an actor can say why it died
        LOG.exception("worker %d died", config.worker)
        raise
