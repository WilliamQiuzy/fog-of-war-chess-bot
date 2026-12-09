"""The arena's stdin/stdout protocol, kept apart from any playing strength.

    fow                      -> (nothing)
    w 180 2                  -> ready
    <64-char observation>    -> (nothing; one arrives before every ply)
    <remaining seconds>      -> move e2e4

Anything other than ``ready`` and one ``move`` per clock prompt on stdout loses
the game, and so does a crash.  So whatever the player does, this loop answers
every prompt with a legal move: it keeps its own observation tracker and falls
back to a random legal move if the player raises, stalls on an observation, or
returns something illegal.  Diagnostics go to stderr only.
"""
from __future__ import annotations

import random
import sys
import traceback
from collections.abc import Callable
from typing import Protocol, TextIO

import chess

from sprint.starter_rules import ObservationTracker

OBSERVATION_CHARACTERS = frozenset("?-PNBRQKpnbrqk")


class Player(Protocol):
    """A move chooser.  ``record`` reports the move that was actually sent."""

    def observe(self, view: str) -> None: ...

    def choose(self, clock: float) -> chess.Move: ...

    def record(self, move: chess.Move) -> None: ...


PlayerFactory = Callable[[chess.Color, float, float], Player]


def _is_observation(line: str) -> bool:
    return len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS


def _report(stderr: TextIO, where: str) -> None:
    stderr.write(f"[protocol] {where} failed; using fallback\n{traceback.format_exc()}")
    stderr.flush()


def run(
    make_player: PlayerFactory,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    """Play one game on the given streams (the process streams by default)."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    if stdin.readline().strip().lower() != "fow":
        return
    header = stdin.readline().split()
    if len(header) != 3 or header[0].lower() not in ("w", "b"):
        return
    side = header[0].lower() == "w"
    player: Player | None
    try:
        player = make_player(side, float(header[1]), float(header[2]))
    except Exception:  # noqa: BLE001 - a broken player must not forfeit the game
        _report(stderr, "player start-up")
        player = None
    tracker = ObservationTracker(side)
    fallback = random.Random()
    stdout.write("ready\n")
    stdout.flush()

    for raw in stdin:
        line = raw.strip()
        if _is_observation(line):
            tracker.observe(line)
            if player is not None:
                try:
                    player.observe(line)
                except Exception:  # noqa: BLE001
                    _report(stderr, "observe")
                    player = None  # its state is no longer trustworthy
            continue
        try:
            clock = float(line)
        except ValueError:
            continue
        if tracker.current is None:
            continue  # a clock before any observation cannot be answered
        legal = tracker.legal_moves()
        if not legal:
            return
        move: chess.Move | None = None
        if player is not None:
            try:
                move = player.choose(clock)
            except Exception:  # noqa: BLE001
                _report(stderr, "choose")
                player = None
        if move not in legal:
            if player is not None:
                stderr.write(f"[protocol] player returned {move!r}, which is not legal; using fallback\n")
                stderr.flush()
                player = None
            move = fallback.choice(legal)
        tracker.record_move(move)
        stdout.write(f"move {move.uci()}\n")
        stdout.flush()
        if player is not None:
            try:
                player.record(move)
            except Exception:  # noqa: BLE001
                _report(stderr, "record")
                player = None
