#!/usr/bin/env python3
"""Misty (github.com/brianhliou/misty) behind the course protocol: a sparring opponent.

    ~/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed 1

Misty is an independent Fog of War engine on the Obscuro design: exact belief
enumeration, knowledge-limited subgames, GT-CFR, Stockfish leaves.  It is GPL
software installed apart from this repository and is never part of a
submission; this file only translates between the two protocols.

A course observation becomes Misty's ``Observation``: the squares that are not
``?`` are its visibility mask and the pieces on them its visible pieces.  Both
rule sets show the same squares (own pieces, every destination of an own
pseudo-legal move, the pawn an en passant capture would take).  Two things the
course protocol does not state are inferred:
  * which of my squares was vacated (my move) or lost (their capture);
  * where a capturing piece landed: on the square of the piece it took, unless
    that square is now seen empty (en passant).  After an en passant capture
    whose square is not in view this guess is wrong.
The course ends a game as soon as a king could be taken, so Misty never gets to
play the capture; nothing here needs to know.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, TextIO

import chess

from sprint.bot import protocol
from sprint.starter_rules import ObservationTracker

DEFAULT_PROFILE = "v1.6"  # the newest tagged Misty release
DEFAULT_BELIEF_CAP = 4_000_000  # positions Misty may hold; its live service uses 16 million
FALLBACK_SECONDS = 5.0  # Misty's own budget for a move when it is given no clock
STOCKFISH = "/usr/games/stockfish"
# What Misty's live worker sets before building the engine (scripts/live_move_worker.py).
ENGINE_ENVIRONMENT = {
    "FOW_BOTTOMK_EXPANSION": "1",
    "FOW_V2_CLOCK_TIME": "1",
    "FOW_REQUIRE_RUST": "1",
    "PYTHON_ENGINE_STOCKFISH_TIME_CAP_SECONDS": "0.05",
    "PYTHON_ENGINE_STOCKFISH_SLACK_SECONDS": "0.05",
    "RAYON_NUM_THREADS": "2",  # the arena gives a bot two cores
}


def observation_fields(view: str, own_before: set[int], side: chess.Color, *, own_move: bool) -> dict[str, Any]:
    """The arguments of Misty's ``Observation`` for one course observation.

    ``own_before`` are the squares my pieces stood on at the previous observation.
    """
    pieces = {square: chess.Piece.from_symbol(symbol) for square, symbol in enumerate(view) if symbol not in "?-"}
    own_after = {square for square, piece in pieces.items() if piece.color == side}
    gone = own_before - own_after
    vacated = min(gone) if gone else None
    landing = None
    if not own_move and vacated is not None and view[vacated] != "-":
        landing = vacated
    return {
        "visibility_mask": chess.SquareSet(square for square, symbol in enumerate(view) if symbol != "?"),
        "visible_pieces": pieces,
        "own_capture_square": vacated,
        "opp_capture_landing_square": landing,
    }


def build_strategy(seed: int, profile: str, belief_cap: int) -> Any:
    """Misty's engine at a named profile, configured as its live worker configures it."""
    for name, value in ENGINE_ENVIRONMENT.items():
        os.environ.setdefault(name, value)
    if os.path.exists(STOCKFISH):
        os.environ.setdefault("FOW_STOCKFISH", STOCKFISH)
    from fow_chess import engine_profile  # noqa: PLC0415 - Misty is only installed on the sparring box

    return engine_profile.PROFILES[profile].build_strategy(
        seed=seed, time_budget_seconds=FALLBACK_SECONDS, p_max_size=belief_cap)


class MistyPlayer:
    """Feeds Misty every observation in its own terms and asks it for the move."""

    def __init__(self, side: chess.Color, increment: float, strategy: Any, log: TextIO) -> None:
        self.side = side
        self.increment_ms = int(increment * 1000)
        self.strategy = strategy
        self.log = log
        self.tracker = ObservationTracker(side)
        self.own: set[int] = set()
        self.views = 0
        self.view = ""
        self.last_move: chess.Move | None = None
        self.observed_at = time.monotonic()
        strategy.reset(side)

    def observe(self, view: str) -> None:
        from fow_chess.observation import Observation  # noqa: PLC0415

        self.observed_at = time.monotonic()
        self.tracker.observe(view)
        index, self.views, self.view = self.views, self.views + 1, view
        if index > 0:  # observation `index` follows ply `index - 1`; White plays the even plies
            mine = ((index - 1) % 2 == 0) == (self.side == chess.WHITE)
            seen = Observation(**observation_fields(view, self.own, self.side, own_move=mine))
            if mine:
                self.strategy.observe_own_move(self.last_move, seen)
            else:
                self.strategy.observe_opp_move(seen)
        self.own = {square for square, symbol in enumerate(view) if symbol.isalpha() and symbol.isupper() == self.side}

    def choose(self, clock: float) -> chess.Move:
        from fow_chess.selfplay import PerspectiveView  # noqa: PLC0415

        fields = observation_fields(self.view, self.own, self.side, own_move=True)
        # The prompt was sent with the observation just processed: that update ran on my clock.
        remaining = clock - (time.monotonic() - self.observed_at)
        view = PerspectiveView(
            perspective=self.side, own_legal_moves=self.tracker.legal_moves(),
            visible_squares=fields["visibility_mask"], visible_piece_map=fields["visible_pieces"],
            clock_remaining_ms=max(1, int(remaining * 1000)), increment_ms=self.increment_ms)
        started = time.monotonic()
        move = self.strategy.pick_move(view)
        self.log.write(f"[misty] ply {self.views - 1} {move.uci()} clock {remaining:.1f}s "
                       f"update {started - self.observed_at:.2f}s pick {time.monotonic() - started:.2f}s\n")
        self.log.flush()
        return move

    def record(self, move: chess.Move) -> None:
        self.tracker.record_move(move)
        self.last_move = move


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--belief-cap", type=int, default=DEFAULT_BELIEF_CAP)
    args = parser.parse_args(argv)
    # Only protocol lines may reach the referee: everything else that prints goes to stderr.
    referee = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    strategy = build_strategy(args.seed, args.profile, args.belief_cap)  # before `ready`: imports and Stockfish

    def make_player(side: chess.Color, base: float, increment: float) -> MistyPlayer:
        return MistyPlayer(side, increment, strategy, sys.stderr)

    protocol.run(make_player, stdout=referee)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
