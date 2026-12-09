#!/usr/bin/env python3
"""How often would a bot configuration lose its king on the spot, in positions from real games?

    python -m sprint.arena.hazard --checkpoint NET --side B --games runs/arena/x/pair*.json \
        --variant base --variant "soft:risk_rule=2,risk_strength=1" --workers 40 --out runs/hazard/x.json

A game is replayed from one side's point of view: the bot is shown that side's
observations and its moves are forced to the ones played, so its belief is the
one it would have had.  At some of that side's decisions (the last ``--late``
and ``--early`` random earlier ones) every variant is asked for its move at full
thinking time, and the true board says whether that move leaves the king
capturable.  All variants see the same positions, so they are compared pair by
pair: this resolves differences in king safety that a 400-game match cannot.
It says nothing about whether a variant plays worse chess otherwise.

A variant is ``name[:option=value,...]``; ``guide.NAME`` sets a network
guidance strength instead of a search option.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import torch

from sprint.bot.hybrid_bot import HybridPlayer
from sprint.bot.model_io import load_net
from sprint.starter_rules import FowBoard, observation

LOG = logging.getLogger("hazard")
QUICK_SCALE = 0.01  # thinking time at the decisions that are not tested
SITUATIONS = ("quiet", "hidden_check", "visible_check")
KEPT_STATS = ("check_mass", "check_target", "p_loss", "value", "particles", "degraded")


def parse_variant(text: str) -> tuple[str, dict[str, float], dict[str, float]]:
    """``name:opt=1,guide.thin_strength=0.6`` as (name, search options, guidance)."""
    name, _, settings = text.partition(":")
    options: dict[str, float] = {}
    guidance: dict[str, float] = {}
    for item in filter(None, settings.split(",")):
        key, _, value = item.partition("=")
        target, key = (guidance, key[len("guide."):]) if key.startswith("guide.") else (options, key)
        target[key] = float(value)
    if not name:
        raise ValueError(f"variant without a name: {text!r}")
    return name, options, guidance


def last_stats(log: io.StringIO) -> dict[str, Any]:
    """What the bot reported about the decision it has just made (its last log line)."""
    lines = log.getvalue().rstrip("\n").rsplit("\n", 1)
    try:
        stats = json.loads(lines[-1])
    except ValueError:
        return {}
    return {key: stats[key] for key in KEPT_STATS if key in stats}


def loses_king(board: FowBoard, move: chess.Move) -> bool:
    """Whether the side to move is capturable after ``move``; ``board`` is left as it was."""
    mover = board.turn
    board.push(move)
    try:
        king = board.king(mover)
        return king is None or board.is_attacked_by(not mover, king)
    finally:
        board.pop()


def situation(board: FowBoard, view: str) -> str:
    """What the side to move faces: no check, a check it cannot see, or one it can."""
    king = board.king(board.turn)
    checkers = list(board.attackers(not board.turn, king)) if king is not None else []
    if not checkers:
        return "quiet"
    return "visible_check" if any(view[square] != "?" for square in checkers) else "hidden_check"


def test_plies(own_plies: list[int], late: int, early: int, rng: random.Random) -> set[int]:
    """The side's last ``late`` decisions and ``early`` random earlier ones."""
    chosen = set(own_plies[-late:]) if late > 0 else set()
    rest = [ply for ply in own_plies if ply not in chosen]
    return chosen | set(rng.sample(rest, min(early, len(rest))))


def replay_game(job: tuple[str, str, str, list[str], int, int, int]) -> list[dict[str, Any]]:
    """One row per tested decision: the situation and, per variant, the move and whether it was fatal."""
    path, side_name, checkpoint, variants, late, early, seed = job
    torch.set_num_threads(1)  # as in the bot; the default would take every core in every worker
    replay = json.loads(Path(path).read_text())
    white = replay["white"] == side_name if side_name in ("A", "B") else replay.get("whitePlayerId") == side_name
    side = chess.WHITE if white else chess.BLACK
    index = 0 if white else 1
    frames = replay["frames"]
    moves = [chess.Move.from_uci(frame["move"]) for frame in frames[1:]]
    own_plies = [ply for ply in range(len(moves)) if (ply % 2 == 0) == white]
    tested = test_plies(own_plies, late, early, random.Random(seed))
    model = load_net(Path(checkpoint))
    players = {}
    for text in variants:
        name, options, guidance = parse_variant(text)
        players[name] = HybridPlayer(side, model, seed=seed, options=options, guidance=guidance, log=io.StringIO())
    board = FowBoard()
    rows: list[dict[str, Any]] = []
    for ply, played in enumerate(moves):
        view = observation(board, side)
        for player in players.values():
            player.observe(view)
        if board.turn == side:
            clock = float(frames[ply]["clocks"][index])
            row = {"game": replay["id"], "ply": ply, "situation": situation(board, view),
                   "played_fatal": loses_king(board, played), "variants": {}}
            for name, player in players.items():
                player.scale = 1.0 if ply in tested else QUICK_SCALE
                move = player.choose(clock)
                if ply in tested:
                    row["variants"][name] = {"move": move.uci(), "fatal": loses_king(board, move),
                                             **last_stats(player.log)}
                player.record(played)
            if ply in tested:
                rows.append(row)
        board.push(played)
    return rows


def summarize(rows: list[dict[str, Any]], names: list[str]) -> dict[str, Any]:
    """Fatal choices per variant, by situation, and each variant against the first, position by position."""
    base = names[0]
    summary: dict[str, Any] = {"decisions": len(rows), "played_fatal": sum(row["played_fatal"] for row in rows),
                               "by_situation": {s: sum(row["situation"] == s for row in rows) for s in SITUATIONS}}
    for name in names:
        fatal = [row for row in rows if row["variants"][name]["fatal"]]
        entry: dict[str, Any] = {"fatal": len(fatal), "rate": round(len(fatal) / max(1, len(rows)), 5),
                                 "fatal_by_situation": {s: sum(row["situation"] == s for row in fatal) for s in SITUATIONS}}
        if name != base:
            entry["fixed_vs_" + base] = sum(row["variants"][base]["fatal"] and not row["variants"][name]["fatal"]
                                            for row in rows)
            entry["broken_vs_" + base] = sum(row["variants"][name]["fatal"] and not row["variants"][base]["fatal"]
                                             for row in rows)
        summary[name] = entry
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--side", required=True, help="A or B for local replays, a team id for ladder replays")
    parser.add_argument("--games", nargs="+", required=True)
    parser.add_argument("--variant", action="append", required=True, help="first one is the reference")
    parser.add_argument("--late", type=int, default=6)
    parser.add_argument("--early", type=int, default=4)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    names = [parse_variant(text)[0] for text in args.variant]
    if len(set(names)) != len(names):
        parser.error("variant names must differ")
    jobs = [(path, args.side, str(args.checkpoint.expanduser()), args.variant, args.late, args.early, number)
            for number, path in enumerate(args.games)]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, game_rows in enumerate(pool.map(replay_game, jobs), 1):
            rows.extend(game_rows)
            if done % 20 == 0:
                LOG.info("%d of %d games: %s", done, len(jobs), json.dumps(summarize(rows, names)))
    summary = summarize(rows, names)
    out = args.out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
