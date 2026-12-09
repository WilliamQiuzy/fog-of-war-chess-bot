#!/usr/bin/env python3
"""Small local arena: paired-colour matches between two bot commands.

    python -m sprint.arena.local --a "python -m sprint.bot.net_bot --checkpoint X" \
        --b "python starter/baseline.py" --pairs 20 --base 20 --increment 0.2 --out runs/arena/x

Each pair is two games with colours swapped.  Games run through the official
referee without turn freezing or resource limits, so this is for development
screening only: it shows crashes, illegal moves, timeouts and rough strength.
``{seed}`` in a command is replaced by a per-game seed.  Matches started with
the same ``--seed-base`` share their seeds and so their opening luck: give each
match of a comparison its own base, or compare against a control with the same one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sprint.arena.metrics import SideStats, replay_stats
from sprint.starter_rules import run_match

LOG = logging.getLogger("arena")
REPO = Path(__file__).resolve().parents[2]
DEFAULT_SEED_BASE = 1000
OPPONENT_SEED_OFFSET = 500_000  # bot B's seeds start this far above bot A's


@dataclass(frozen=True)
class GameResult:
    pair: int
    a_is_white: bool
    result: str
    reason: str
    plies: int
    failed_side: str | None
    a_seconds_per_move: float
    a_stats: SideStats = SideStats()
    b_stats: SideStats = SideStats()
    moves_digest: str = ""

    @property
    def a_points(self) -> float:
        if self.result == "1/2-1/2":
            return 0.5
        return 1.0 if (self.result == "1-0") == self.a_is_white else 0.0

    @property
    def a_failed(self) -> bool:
        return self.failed_side == ("white" if self.a_is_white else "black")


def game_seeds(pair: int, seed_base: int = DEFAULT_SEED_BASE) -> tuple[int, int]:
    """Seeds of bot A and bot B for both games of a pair."""
    if pair < 0 or seed_base < 0:
        raise ValueError(f"pair and seed base must not be negative: {pair}, {seed_base}")
    seed = seed_base + pair
    return seed, seed + OPPONENT_SEED_OFFSET


def bot_commands(command_a: str, command_b: str, pair: int,
                 seed_base: int = DEFAULT_SEED_BASE) -> tuple[list[str], list[str]]:
    """Both commands as argument lists, each with its own seed in place of ``{seed}``.

    ``{pair}`` becomes a number the two bots share (bot A's seed), e.g. for ``--book {pair}``.
    """
    seed_a, seed_b = game_seeds(pair, seed_base)
    return (shlex.split(command_a.replace("{seed}", str(seed_a)).replace("{pair}", str(seed_a))),
            shlex.split(command_b.replace("{seed}", str(seed_b)).replace("{pair}", str(seed_a))))


def _play(job: tuple[int, bool, str, str, float, float, int, str | None, int]) -> GameResult:
    pair, a_is_white, command_a, command_b, base, increment, max_plies, out, seed_base = job
    argv_a, argv_b = bot_commands(command_a, command_b, pair, seed_base)
    white, black = (argv_a, argv_b) if a_is_white else (argv_b, argv_a)
    replay = run_match(white, black, base, increment, max_plies=max_plies,
                       white_name="A" if a_is_white else "B", black_name="B" if a_is_white else "A")
    frames = replay["frames"]
    side = 0 if a_is_white else 1
    own_moves = [ply for ply in range(len(frames) - 1) if ply % 2 == side]
    used = sum(frames[ply]["clocks"][side] + increment - frames[ply + 1]["clocks"][side] for ply in own_moves)
    if out is not None:
        name = f"pair{pair:04d}-{'aw' if a_is_white else 'ab'}.json"
        (Path(out) / name).write_text(json.dumps(replay) + "\n")
    stats = replay_stats(replay)
    a_side, b_side = ("white", "black") if a_is_white else ("black", "white")
    digest = hashlib.sha256(" ".join(frame["move"] for frame in frames[1:]).encode()).hexdigest()[:16]
    return GameResult(pair, a_is_white, replay["result"], replay["reason"], len(frames) - 1,
                      replay.get("failedSide"), used / max(1, len(own_moves)), stats[a_side], stats[b_side], digest)


def summarize(games: list[GameResult]) -> dict[str, Any]:
    """Score of bot A with the facts needed to judge whether the number means anything."""
    def record(selected: list[GameResult]) -> dict[str, Any]:
        wins = sum(game.a_points == 1.0 for game in selected)
        draws = sum(game.a_points == 0.5 for game in selected)
        return {"games": len(selected), "wins": wins, "draws": draws, "losses": len(selected) - wins - draws,
                "score": round(sum(game.a_points for game in selected) / max(1, len(selected)), 4)}

    reasons: dict[str, int] = {}
    for game in games:
        reasons[game.reason] = reasons.get(game.reason, 0) + 1
    return {
        # Deterministic bots replay the same game: a score over few distinct games is weak evidence.
        "distinct_games": len({(game.a_is_white, game.moves_digest) for game in games}),
        "overall": record(games),
        "a_white": record([game for game in games if game.a_is_white]),
        "a_black": record([game for game in games if not game.a_is_white]),
        "a_failures": sum(game.a_failed for game in games),
        "b_failures": sum(game.failed_side is not None and not game.a_failed for game in games),
        "reasons": reasons,
        "mean_plies": round(sum(game.plies for game in games) / max(1, len(games)), 1),
        "a_seconds_per_move": round(sum(game.a_seconds_per_move for game in games) / max(1, len(games)), 3),
        "a_blunders": sum((game.a_stats for game in games), SideStats()).rates(),
        "b_blunders": sum((game.b_stats for game in games), SideStats()).rates(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="command of the bot being measured")
    parser.add_argument("--b", required=True, help="command of the opponent")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--base", type=float, default=180.0)
    parser.add_argument("--increment", type=float, default=2.0)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE,
                        help="first seed; matches with the same base share their opening luck")
    parser.add_argument("--out", type=Path, default=None, help="directory for replays and summary.json")
    args = parser.parse_args(argv)
    if args.seed_base < 0 or args.pairs > OPPONENT_SEED_OFFSET:
        parser.error(f"--seed-base must not be negative and --pairs at most {OPPONENT_SEED_OFFSET}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.chdir(REPO)  # bot commands are written relative to the repository root
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))
    os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    out = None
    if args.out is not None:
        out = str(args.out.expanduser())
        Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(pair, a_white, args.a, args.b, args.base, args.increment, args.max_plies, out, args.seed_base)
            for pair in range(args.pairs) for a_white in (True, False)]
    games: list[GameResult] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for game in pool.map(_play, jobs):
            games.append(game)
            LOG.info("pair %d %s: %s (%s, %d plies)", game.pair, "A=white" if game.a_is_white else "A=black",
                     game.result, game.reason, game.plies)
    summary = summarize(games)
    summary["config"] = {"a": args.a, "b": args.b, "pairs": args.pairs, "base": args.base,
                         "increment": args.increment, "max_plies": args.max_plies, "seed_base": args.seed_base}
    if out is not None:
        (Path(out) / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        (Path(out) / "games.jsonl").write_text("".join(json.dumps(asdict(game)) + "\n" for game in games))
    sys.stdout.write(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
