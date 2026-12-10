"""The belief + search bot: a particle filter over the hidden position and a
time-bounded search over its particles (sprint/search), behind the protocol loop.

    python -m sprint.bot.search_bot [--seed N] [--max-particles N] [--threads N] [--budget-scale X]
                                    [--variety N] [--book N] [--book-as COLOUR] [--repertoire NAME]
                                    [--engine PATH] [--option NAME=VALUE ...]

``--variety N`` plays each of the first N moves at random (by ``--seed``) among the
moves the search rates within a hair of its best and no riskier: two seeds then
play different games, which a self-play comparison needs and a prepared opponent
dislikes.  The default 0 always plays the search's first choice.

``--book N`` is for test matches between bots that would otherwise repeat one game:
the first two moves follow opening line N (``book_line``) unless the search finds the
book move riskier or clearly worse.  Give both bots of a game the same N.  With
``--book-as white`` only White follows its line and Black opens as it would on its own.

``--repertoire NAME`` opens with a prepared set-up (``REPERTOIRES``) where the bot's
colour has one: until it is built or eight moves have passed, the set-up's next move is
played unless the search finds it riskier or more than ``SETUP_MARGIN`` worse, or it
puts a piece where a pawn in view takes it.  It comes before ``--book`` and
``--variety``, which still apply to a move the set-up leaves to the search.

``--engine PATH`` names a UCI chess engine (Stockfish) that may overrule the search (``engine_adviser``).
Once the search has chosen a move of its own, the engine rates the best ``engine_moves`` of the search's
table on the ``engine_particles`` heaviest particles of the belief (``engine_nodes`` nodes a call), and the
engine's best is played instead when it stands ``engine_veto`` (in win probability) above the search's move.
The adviser takes ``engine_share`` of the move's search time, and only asks when the search finds our
material at least ``engine_from`` (centipawns); ``engine_threads`` are for the engine, and ``engine_aversion``
above 0 makes its average over the particles risk-averse.  These are the player's own ``--option`` names, not
the library's.  Without ``--engine`` nothing changes.

A subclass may add a second opinion that does not use the belief (``_second_opinion``: the hybrid bot's truth
head, ``--truth-checkpoint``).  ``truth_weight`` is its share in every decision the engine is asked about, in
the engine's win probability, and ``truth_thin`` adds that much of the share of the belief's weight the engine's
particles did not cover (so the weight is ``min(1, truth_weight + truth_thin * (1 - coverage))``).  Without an
engine answer and with ``truth_weight`` above 0 the second opinion decides alone, by the same margin; the search
then keeps all its time.  Both options are the player's own too, and 0 (the default) changes nothing.

``--option`` sets any numeric library option (see OPTIONS in sprint/search/capi.cpp),
for example ``--option trust=0.3`` or ``--option prior_capture_weight=4``.

Run it from the repository root (or with the root on PYTHONPATH).  One short
JSON line of search statistics per move goes to stderr; stdout carries only the
protocol.

Time: the arena pauses the process between its turns, so the belief update of
both observations that precede a clock prompt is paid from the same clock as
the search.  A move may cost clamp(0.03 * clock + 1.5, 0.05, 8.0) * scale
seconds in total and never more than clock - 2 s; with the clock nearly gone the
search gets a few tens of milliseconds.  The three numbers are the time plan;
``--option time_share=X``, ``time_base`` and ``time_cap`` replace them, and
``--option belief_particles=N`` stands for ``--max-particles N`` (the other options
are the search library's).

Observations are held back until the move is asked for.  ``SearchPlayer.prepare``
runs first, so a subclass with a network can hand the engine its priors
(``set_square_prior``, ``set_check_probability``, ``set_root_prior``) while the
belief has not yet processed what the network has already seen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import chess

from sprint.bot.protocol import PlayerFactory, run
from sprint.search.pywrap import (SearchEngine, read_eval_net, read_eval_weights, read_opponent_former,
                                  read_opponent_net, read_opponent_teams)
from sprint.starter_rules import ObservationTracker

DEFAULT_MAX_PARTICLES = 20000
# The belief may hold max_particles only while the clock can pay for its
# updates (about 0.2 s per 100k particles when the fog is thick): below these
# clocks it is thinned further.  (clock in seconds, particles)
PARTICLE_LIMITS = ((30.0, 20_000), (10.0, 5_000))
DEFAULT_THREADS = 2
TIME_SHARE = 0.03  # of the remaining clock, per move
TIME_BASE_SECONDS = 1.5
MIN_MOVE_SECONDS = 0.05
MAX_MOVE_SECONDS = 8.0
MAX_TIME_SHARE = 0.5  # of the clock for one move: anything above is a typing mistake
RESERVE_SECONDS = 2.0  # never planned away: a time-out is a loss
PANIC_SECONDS = 0.03  # search budget once the reserve is all that is left
OVERHEAD_SECONDS = 0.01  # Python, pipes and JSON around one search call
RECOVERY_SHARE = 0.02  # of the clock, for one belief recovery
RECOVERY_SECONDS = (0.05, 1.0)
LOG_KEYS = ("move", "depth", "value", "p_loss", "p_hidden", "particles", "used", "nodes", "ms", "belief_ms",
            "degraded", "recoveries", "check_mass", "check_target", "prior_ess", "solve")
PIECE_VALUES = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 100}
# The guess of who the opponent is (a team-aware opponent network): this share of the prior stays with "anybody
# else", and the belief's evidence counts at this exponent (it is gathered on the heaviest particles only).
OPPONENT_OTHER = 0.3
OPPONENT_TEMPER = 1.0
VARIETY_MARGIN = 0.02  # in search value (a pawn is about 0.16): how much worse a varied opening move may be
# Sound first moves for --book; a line is two different ones of a side, in either order.
BOOK_WHITE = ("e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "g2g3", "b2b3", "e2e3", "d2d3", "c2c3")
BOOK_BLACK = ("e7e5", "d7d5", "c7c5", "g8f6", "b8c6", "g7g6", "b7b6", "e7e6", "d7d6", "c7c6")
# In search value: a book move this much worse than the search's choice is not played.  Two pawns: a bot
# with the tuned evaluation rates most first moves a good half-pawn below its favourite, and at 0.12 it
# opened 1.d4 in three games out of four whatever the book said.
BOOK_MARGIN = 0.3
SETUP_MOVES = 8  # own moves: a set-up still unfinished after that many is dropped
# A set-up move may stand this far below the search's choice.  The search rates taking back on d5 with the
# queen up to 0.23 above taking back with the pawn, which is what a set-up is there to overrule; a knight
# given for a pawn costs 0.29.
SETUP_MARGIN = 0.25
# In the set-up's moves the adviser is not asked about a queen move onto a square that the other side attacks
# in this share of the belief's weight or more.  It rates a lost queen little below a lost pawn (its win
# probability is flat from two pawns down), and the belief knows a natural developing move it never saw for
# 0.3 when it is there in most games: 4.Qxd4 into ...Nc6, three ladder games, all lost.
QUEEN_RISK = 0.15
RISK_PARTICLES = 1000  # the heaviest particles the share is counted on: milliseconds
# In the set-up's moves a pawn does not step onto a square that none of our men covers but the queen while a
# knight still at home can cover it first and the search rates that knight move this near its own choice.  A
# pawn that takes there leaves the queen to take back into a knight we never saw (4.Qxd4 Nxd4), or attacks
# the c3 knight, which may not move off the a5-e1 diagonal: 3.d4 taken scored 3 of 9 on the ladder (v13).
# Just under a pawn: on the ladder's clock the search has 3.Nf3 0.11 below 3.d4 with nothing of Black's in
# sight, and 2.Nf3 0.18 below 2.d4 after 1.e4 e5, which stays the search's and the adviser's business.
KNIGHT_MARGIN = 0.15


# Prepared knowledge of lines one opponent repeats (2026-12-08).  Knight Vision v37 samples its first ten moves
# and is exactly repeatable after ply 20; as White it has played one and the same game against our set-up.  The
# trail is a hash of the views our moves were chosen on and of the moves we played; where the table holds it, the
# entry names the move to play, the true position to continue from, or both.  Only a game that is the stored one
# from our seat, move for move, reaches an entry.
PREPARED_FILE = Path(__file__).with_name("prepared.json")
KEY_MOVES = 24  # own moves whose key is logged, to check the table against a ladder game


def trail_start(side: chess.Color) -> bytes:
    return b"white" if side == chess.WHITE else b"black"


def trail_at(trail: bytes, view: str) -> bytes:
    """The key of a turn: all our turns before it and the view this move is chosen on."""
    return hashlib.blake2b(trail + b"|" + view.encode(), digest_size=16).digest()


def trail_after(key: bytes, uci: str) -> bytes:
    """The trail once ``uci`` was played at the turn with ``key``."""
    return hashlib.blake2b(key + b">" + uci.encode(), digest_size=16).digest()


def load_prepared(path: Path) -> dict[str, dict]:
    """key (hex) -> {"move": uci, "fens": positions, "weights": theirs}; empty when the file is absent or not what it should be."""
    try:
        table = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(table, dict):
        return {}
    return {key: entry for key, entry in table.items() if isinstance(entry, dict)}
PEAK_MEMORY_UNIT = 1 if sys.platform == "darwin" else 1024  # ru_maxrss is bytes on macOS, KiB on Linux


@dataclass(frozen=True)
class TimePlan:
    """A move may cost clamp(share * clock + base, MIN_MOVE_SECONDS, cap) seconds, times the budget scale.

    With an increment of i seconds the clock of a bot that spends every allowance in full settles
    at (i - base) / share, so base has to stay below the increment for that to be above zero.
    """

    share: float = TIME_SHARE
    base: float = TIME_BASE_SECONDS
    cap: float = MAX_MOVE_SECONDS

    def __post_init__(self) -> None:
        if not (0.0 <= self.share <= MAX_TIME_SHARE and self.base >= 0.0 and self.cap > 0.0):
            raise ValueError(f"not a time plan: {self}")


DEFAULT_PLAN = TimePlan()
TIME_OPTIONS = {"time_share": "share", "time_base": "base", "time_cap": "cap"}  # option name -> TimePlan field
BELIEF_OPTION = "belief_particles"  # the player's max_particles, for bots configured by options alone
MAX_ENGINE_SHARE = 0.9  # of the search time for the adviser: anything above leaves the search nothing


@dataclass(frozen=True)
class AdviserPlan:
    """How the engine adviser (``--engine``) is used: the ``engine_*`` options, by field.

    The engine rates the best ``moves`` of the search's table on the ``particles`` heaviest particles
    (``nodes`` nodes a call) and its best replaces the search's move when it is ``veto`` (in win
    probability) better or more.  It takes ``share`` of the move's search time, and is asked only when the
    search finds our material (centipawns) at least ``from_material``.  ``threads`` are for the engine.
    With ``aversion`` above 0 its values over the particles are averaged risk-averse, as the search's own are.
    ``net`` and ``net_thin`` are the share of the second opinion (a subclass's, see ``SearchPlayer._second_opinion``)
    in a decision: ``net``, plus ``net_thin`` times the share of the belief's weight that the engine's particles
    left out.
    """

    particles: int = 16
    nodes: int = 20000
    moves: int = 6
    veto: float = 0.10
    share: float = 0.3
    from_material: float = -1e9
    threads: int = 1
    aversion: float = 0.0
    net: float = 0.0
    net_thin: float = 0.0

    def __post_init__(self) -> None:
        if not (self.particles >= 1 and self.nodes >= 1 and self.moves >= 1 and self.threads >= 1 and self.veto >= 0.0
                and 0.0 <= self.share <= MAX_ENGINE_SHARE and not math.isnan(self.from_material)
                and self.aversion >= 0.0 and self.net >= 0.0 and self.net_thin >= 0.0):
            raise ValueError(f"not an adviser plan: {self}")

    def net_weight(self, coverage: float) -> float:
        """The second opinion's share of a decision where the engine's particles held ``coverage`` of the belief's weight."""
        return min(1.0, max(0.0, self.net + self.net_thin * (1.0 - coverage)))  # in this order: a NaN comes out as 0


ENGINE_OPTIONS = {"engine_particles": "particles", "engine_nodes": "nodes", "engine_moves": "moves",
                  "engine_veto": "veto", "engine_share": "share", "engine_from": "from_material",
                  "engine_threads": "threads", "engine_aversion": "aversion",
                  "truth_weight": "net", "truth_thin": "net_thin"}  # option name -> AdviserPlan field
ENGINE_COUNTS = ("particles", "nodes", "moves", "threads")  # the fields that are whole numbers


@dataclass(frozen=True)
class Setup:
    """An opening set-up of one colour: ``moves`` in order, each the first move of its man; ``captures``
    are pawn captures played before the next of them whenever they are moves."""

    moves: tuple[str, ...]
    captures: tuple[str, ...] = ()


# Set-ups for --repertoire, by name and colour; a colour without one opens as the search likes.
# "slav": on the ladder (v10, 571 games as Black, always 1...d5) the queen left home three times in the first
# eight moves of every fifth game, which scored 37% where 56% was expected, and taking back on d5 with it
# after 1.e4 scored 13 points under expectation.  Among teams rated 1700+ this set-up (bishop out before
# ...e6, a pawn takes back on d5) is Black's best-scoring one.  runs/analysis/target2000-2026-11-28.
REPERTOIRES: dict[str, dict[chess.Color, Setup]] = {
    "slav": {chess.BLACK: Setup(("c7c6", "d7d5", "c8f5", "e7e6", "b8d7", "g8f6"),
                                captures=("c6d5", "e6d5", "d5e4"))},
    # "triangle": "slav" with the bishop left at home.  On f5 nothing of ours covers it, and by 12-05 teams
    # kept a queen or bishop on d3 for it out of our sight: taken at once in 13 of v12's 150 games as Black,
    # 1 point from them.  Here every piece lands on a covered square.  runs/analysis/train-2026-12-04.
    "triangle": {chess.BLACK: Setup(("c7c6", "d7d5", "e7e6", "b8d7", "g8f6"),
                                    captures=("c6d5", "e6d5", "d5e4"))},
}
HOME = {square: piece.symbol() for square, piece in chess.Board().piece_map().items()}  # who starts where


def split_options(options: Mapping[str, float]) -> tuple[TimePlan, dict[str, float]]:
    """The time plan the ``time_*`` options describe, and the options that are the search library's."""
    plan = TimePlan(**{TIME_OPTIONS[name]: float(value) for name, value in options.items() if name in TIME_OPTIONS})
    return plan, {name: value for name, value in options.items() if name not in TIME_OPTIONS}


def split_engine_options(options: Mapping[str, float]) -> tuple[AdviserPlan, dict[str, float]]:
    """The adviser plan the ``engine_*`` options describe, and the options that are the search library's."""
    named = {ENGINE_OPTIONS[name]: float(value) for name, value in options.items() if name in ENGINE_OPTIONS}
    try:
        plan = AdviserPlan(**{field: int(value) if field in ENGINE_COUNTS else value for field, value in named.items()})
    except OverflowError as error:  # a count of infinity
        raise ValueError(f"not an adviser plan: {error}") from error
    return plan, {name: value for name, value in options.items() if name not in ENGINE_OPTIONS}


def queen_walk_ins(candidates: Sequence[str], searched: str, view: str, particles: Sequence[tuple[str, float]],
                   side: chess.Color, risk: float = QUEEN_RISK) -> list[str]:
    """The candidates that put our queen on a square the other side attacks in ``risk`` of the belief or more.

    ``view`` is our own view of the board (64 characters from a1), read only for where our queen stands;
    the share is of the weight of the RISK_PARTICLES heaviest particles whose key names a position.  The
    search's own move ``searched`` is never among them, and without a readable belief nothing is.
    """
    queen = "Q" if side == chess.WHITE else "q"
    moves = [uci for uci in candidates
             if uci != searched and len(view) == 64 and view[chess.parse_square(uci[:2])] == queen]
    if not moves:
        return []
    from sprint.bot.engine_adviser import particle_board  # where the particle keys are read
    heaviest = sorted(((key, weight) for key, weight in particles if math.isfinite(weight) and weight > 0.0),
                      key=lambda particle: particle[1], reverse=True)[:RISK_PARTICLES]
    attacked = {chess.parse_square(uci[2:4]): 0.0 for uci in moves}
    total = 0.0
    for key, weight in heaviest:
        try:
            board = particle_board(key)
        except ValueError:
            continue
        total += weight
        for square in attacked:
            if board.is_attacked_by(not side, square):
                attacked[square] += weight
    if not total > 0.0:
        return []
    return [uci for uci in moves if attacked[chess.parse_square(uci[2:4])] >= risk * total]


def knights_first(pawn_move: str, view: str, side: chess.Color) -> list[str]:
    """The moves of our knights still at home that cover the square the pawn's step ``pawn_move`` goes to.

    Only when, after the step, the queen is the one man of ours that covers the square (the king does not
    count); [] for any other move.  ``view`` is our own view of the board, read for our men alone.
    """
    move = chess.Move.from_uci(pawn_move)
    pawn, knight = ("P", "N") if side == chess.WHITE else ("p", "n")
    if len(view) != 64 or view[move.from_square] != pawn or view[move.to_square] != "-":
        return []
    board = chess.Board(None)
    for square, symbol in enumerate(view):
        if symbol.isalpha() and symbol.isupper() == (side == chess.WHITE):
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.set_piece_at(move.to_square, board.remove_piece_at(move.from_square))
    covering = {board.piece_type_at(square) for square in board.attackers(side, move.to_square)} - {chess.KING}
    if covering != {chess.QUEEN}:
        return []
    near = chess.BB_KNIGHT_ATTACKS[move.to_square]  # from these squares a knight covers it
    return sorted(chess.Move(home, square).uci()
                  for home, symbol in HOME.items() if symbol == knight and view[home] == knight
                  for square in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[home] & near)
                  if not (view[square].isalpha() and view[square].isupper() == (side == chess.WHITE)))


def overrule(chosen: str, candidates: Sequence[str], values: Mapping[str, float], veto: float) -> tuple[str, float]:
    """(the move to play, how far the best rated candidate stands above ``chosen``).

    The best candidate replaces ``chosen`` when it is ``veto`` better or more; a tie keeps ``chosen``, and
    with no value for ``chosen`` it stands.
    """
    if chosen not in values:
        return chosen, 0.0
    best = max((move for move in candidates if move in values), key=lambda move: (values[move], move == chosen))
    gain = values[best] - values[chosen]
    return (best, gain) if best != chosen and gain >= veto else (chosen, gain)


def blend(values: Mapping[str, float], second: Mapping[str, float] | None, weight: float) -> dict[str, float]:
    """``values`` with every move's value pulled towards ``second``'s by ``weight`` (clamped to 0..1).

    A copy of ``values`` as it is when there is no weight, no second opinion, or one that says nothing of a move
    that ``values`` has: half a second opinion would rank the moves it knows above the ones it does not.
    """
    weight = min(max(weight, 0.0), 1.0)
    if not weight > 0.0 or second is None or any(move not in second for move in values):
        return dict(values)
    return {move: (1.0 - weight) * value + weight * second[move] for move, value in values.items()}


def book_line(number: int, side: chess.Color) -> list[str]:
    """The two moves opening line ``number`` gives ``side``; one number fixes the lines of both colours."""
    rng = random.Random(number)
    white, black = rng.sample(BOOK_WHITE, 2), rng.sample(BOOK_BLACK, 2)
    return white if side == chess.WHITE else black


def book_for(book: int | None, book_as: str | None, side: chess.Color) -> int | None:
    """The ``--book`` line of a bot playing ``side``: none when ``--book-as`` names the other colour."""
    return book if book_as in (None, chess.COLOR_NAMES[side]) else None


def move_seconds(clock: float, scale: float = 1.0, plan: TimePlan = DEFAULT_PLAN) -> float:
    """Wall-clock allowance for one whole move (belief update and search)."""
    planned = min(max(plan.share * clock + plan.base, MIN_MOVE_SECONDS), plan.cap) * scale
    return max(min(planned, clock - RESERVE_SECONDS), PANIC_SECONDS)


def peak_memory_mib() -> int:
    """The most memory this process has held so far (the arena's limit is 4096 MiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * PEAK_MEMORY_UNIT // (1024 * 1024)


def particle_budget(clock: float, max_particles: int) -> int:
    """Particles the belief may keep at this clock: ``max_particles``, fewer when time is short."""
    budget = max_particles
    for below, limit in PARTICLE_LIMITS:
        if clock < below:
            budget = min(budget, limit)
    return budget


def search_seconds(clock: float, scale: float, already_spent: float, plan: TimePlan = DEFAULT_PLAN) -> float:
    """What is left of that allowance for the search itself."""
    return max(move_seconds(clock - already_spent, scale, plan) - already_spent - OVERHEAD_SECONDS, PANIC_SECONDS)


class SearchPlayer:
    """A ``sprint.bot.protocol.Player`` that never raises and never returns an illegal move."""

    def __init__(
        self,
        side: chess.Color,
        seed: int = 1,
        max_particles: int = DEFAULT_MAX_PARTICLES,
        threads: int = DEFAULT_THREADS,
        budget_scale: float = 1.0,
        options: dict[str, float] | None = None,
        log: TextIO | None = None,
        variety: int = 0,
        eval_weights: Sequence[int] | None = None,
        book: int | None = None,
        opponent_net: tuple | None = None,
        opponent_former: tuple | None = None,
        opponent_teams: "np.ndarray | None" = None,
        repertoire: str | None = None,
        eval_net: bytes | None = None,
        eval_net_heavy: bytes | None = None,
        engine_path: str | None = None,
    ) -> None:
        self.side = side
        self.variety = variety
        self.book = book_line(book, side) if book is not None else []
        self.setup: Setup | None = REPERTOIRES.get(repertoire, {}).get(side) if repertoire is not None else None
        self.setup_move: str | None = None  # this turn's move, when it is the set-up's
        self.deferred: str | None = None  # this turn's pawn move, when a knight went before it
        self.prepared = load_prepared(PREPARED_FILE)
        self.trail = trail_start(side)  # our turns so far: the views they were chosen on and the moves
        self.turn_key: bytes | None = None  # this turn's key
        self.prep: dict | None = None  # this turn's prepared entry as logged, when there is one
        self.scale = budget_scale
        options = dict(options or {})
        if BELIEF_OPTION in options:
            max_particles = max(1, int(options.pop(BELIEF_OPTION)))
        self.max_particles = max_particles
        self.log = sys.stderr if log is None else log
        self.tracker = ObservationTracker(side)  # the protocol's own notion of a legal move
        self.rng = random.Random(seed)
        self.moves = 0
        self.fallbacks = 0
        self.belief_seconds = 0.0  # time already spent on this move before the search starts
        self.pending: list[str] = []  # observations the belief has not been given yet
        self.engine: SearchEngine | None = None
        self.adviser: "EngineAdviser | None" = None  # a chess engine's second opinion, with --engine
        self.advice: dict | None = None  # what it said about this turn's move, for the log
        if repertoire is not None and repertoire not in REPERTOIRES:  # the search's own openings still play
            self._problem(f"repertoire {repertoire!r} is not one of {sorted(REPERTOIRES)}")
        try:
            self.plan, options = split_options(options)
        except ValueError as error:  # the usual plan still plays
            self.plan, options = DEFAULT_PLAN, {name: value for name, value in options.items() if name not in TIME_OPTIONS}
            self._problem(f"time plan: {error}")
        try:
            self.adviser_plan, options = split_engine_options(options)
        except ValueError as error:  # the usual plan still plays
            self.adviser_plan = AdviserPlan()
            options = {name: value for name, value in options.items() if name not in ENGINE_OPTIONS}
            self._problem(f"engine adviser plan: {error}")
        try:
            self.engine = SearchEngine(side, seed=seed, max_particles=max_particles, threads=threads)
        except Exception as error:  # noqa: BLE001 - play on without the engine
            self._problem(f"engine start-up: {error!r}")
        for name, value in options.items() if self.engine is not None else ():
            try:
                self.engine.set_option(name, value)
            except Exception as error:  # noqa: BLE001 - a mistyped option must not cost the engine
                self._problem(f"option {name}={value}: {error!r}")
        if self.engine is not None and eval_weights is not None:
            try:
                self.engine.set_eval_weights(eval_weights)
            except Exception as error:  # noqa: BLE001 - the hand-written evaluation still plays
                self._problem(f"evaluation weights: {error!r}")
        if eval_net is not None and eval_weights is None:  # the net corrects the tuned evaluation and no other
            self._problem("evaluation net: not used without evaluation weights")
        elif self.engine is not None and eval_net is not None:
            try:
                self.engine.set_eval_net(eval_net)
            except Exception as error:  # noqa: BLE001 - the tuned evaluation alone still plays
                self._problem(f"evaluation net: {error!r}")
        if self.engine is not None and eval_net_heavy is not None and eval_weights is not None:
            try:
                self.engine.set_eval_net_heavy(eval_net_heavy)
            except Exception as error:  # noqa: BLE001 - large beliefs are searched with the tuned evaluation alone
                self._problem(f"evaluation net for large beliefs: {error!r}")
        if self.engine is not None and opponent_net is not None:
            try:
                self.engine.set_opponent_net(opponent_net)
            except Exception as error:  # noqa: BLE001 - the hand-written opponent model still plays
                self._problem(f"opponent network: {error!r}")
        # Who is the opponent?  A team-aware network comes with the teams' vectors (the last row: anybody else).
        # The belief weighs each by what it observes and the network is told the outcome after every move.
        self._teams = None
        self.opponent_guess: tuple[int, float] | None = None   # (row of the likeliest team, its probability)
        if self.engine is not None and opponent_net is not None and opponent_teams is not None:
            try:
                self.engine.set_opponent_teams(opponent_teams)
                self.engine.set_opponent_context(opponent_teams[-1])
                self._teams = opponent_teams
            except Exception as error:  # noqa: BLE001 - the network then plays without names
                self._problem(f"opponent teams: {error!r}")
        if self.engine is not None and opponent_net is not None and opponent_former is not None:
            try:
                self.engine.set_opponent_former(opponent_former)
            except Exception as error:  # noqa: BLE001 - the plain network still plays
                self._problem(f"opponent former: {error!r}")
        self._prior_bonus = self._repetition_penalty = 0.0
        if self.engine is not None and (variety > 0 or self.book or self.setup is not None):
            self._prior_bonus = self.engine.get_option("prior_bonus")
            self._repetition_penalty = self.engine.get_option("repetition_penalty")
        if engine_path is not None:
            self.adviser = self._start_adviser(engine_path)
        self.waited: float | None = None  # seconds idle before our first turn; as Black, the other side's first move
        self._idle_from = (time.monotonic(), time.process_time())  # start-up is over

    def _start_adviser(self, path: str) -> "EngineAdviser | None":
        """The engine adviser on ``path`` (a dead one if the engine will not start), or None if it cannot be made."""
        try:
            # Imported here: a bot not asked for an engine does not need the module (a packaged one may lack it).
            from sprint.bot.engine_adviser import EngineAdviser

            return EngineAdviser(path, threads=self.adviser_plan.threads, log=self.log)
        except Exception as error:  # noqa: BLE001 - play on without the adviser
            self._problem(f"engine adviser: {error!r}")
            return None

    # ------------------------------------------------------------------ protocol

    def observe(self, view: str) -> None:
        self.tracker.observe(view)
        self.pending.append(view)

    def prepare(self, clock: float) -> None:
        """Called when a move is asked for, before the pending observations reach the belief.

        For subclasses: the place to give ``self.engine`` this turn's priors.  The
        time it takes comes out of the move's allowance.
        """

    def _update_belief(self, clock: float) -> None:
        """prepare(), then the pending observations in order."""
        if self.engine is not None:
            try:
                recovery = min(max(RECOVERY_SHARE * clock, RECOVERY_SECONDS[0]), RECOVERY_SECONDS[1])
                self.engine.set_option("recovery_seconds", recovery)
                self.engine.set_option("max_particles", particle_budget(clock, self.max_particles))
                self.prepare(clock)
            except Exception as error:  # noqa: BLE001 - a broken prior must not cost the move
                self._problem(f"prepare: {error!r}")
        pending, self.pending = self.pending, []
        for view in pending:
            if self.engine is None:
                return
            try:
                self.engine.observe(view)
            except Exception as error:  # noqa: BLE001
                self._problem(f"observe: {error!r}")
                self.engine = None  # its belief is out of step from here on
        self._guess_opponent()

    def _guess_opponent(self) -> None:
        """Tell the network who the opponent probably is: the teams' vectors weighted by the belief's evidence."""
        if self.engine is None or self._teams is None:
            return
        try:
            evidence = self.engine.opponent_evidence()
            if len(evidence) != len(self._teams):
                return
            rows = len(evidence)
            score = [OPPONENT_TEMPER * (value - max(evidence)) for value in evidence]
            prior = [(1.0 - OPPONENT_OTHER) / (rows - 1)] * (rows - 1) + [OPPONENT_OTHER]
            weight = [p * math.exp(max(x, -700.0)) for p, x in zip(prior, score)]
            total = sum(weight)
            share = [w / total for w in weight]
            best = max(range(rows), key=share.__getitem__)
            self.opponent_guess = (best, share[best])
            self.engine.set_opponent_context([sum(share[row] * float(self._teams[row][k]) for row in range(rows))
                                              for k in range(len(self._teams[0]))])
        except Exception as error:  # noqa: BLE001 - the last guess stays
            self._problem(f"opponent guess: {error!r}")

    def choose(self, clock: float) -> chess.Move:
        if self.waited is None:  # our first turn: wall time since start-up less our own processor time
            self.waited = max(0.0, time.monotonic() - self._idle_from[0] - (time.process_time() - self._idle_from[1]))
        started = time.perf_counter()
        legal = self.tracker.legal_moves()
        self._update_belief(clock)
        self.belief_seconds += time.perf_counter() - started
        budget = search_seconds(clock, self.scale, self.belief_seconds, self.plan)
        advised = self._adviser_alive()  # it takes its share of the time
        # No adviser to ask, but a second opinion that is wanted and there: it decides alone, and costs the search nothing.
        asking = advised or (self.adviser_plan.net > 0 and self._second_ready())
        search_budget = budget * (1.0 - self.adviser_plan.share) if advised else budget
        move, stats, self.setup_move, self.advice = None, {}, None, None
        self.deferred = None
        entry = self._prepared()
        if self.engine is not None:
            try:
                uci, stats = self.engine.choose(clock, search_budget)
                searched = uci
                self.setup_move = self._from_setup(uci)
                if self.setup_move is not None:
                    uci = self.setup_move
                else:
                    booked = self._from_book(uci) if self.moves < len(self.book) else uci
                    uci = self._vary(uci) if booked == uci and self.moves < self.variety else booked
                if asking and uci == searched and self.setup_move is None:  # the search's own move, to the adviser
                    uci = self._advise(searched, budget * self.adviser_plan.share, legal)
                if self.setup_move is None:
                    uci = self._knight_first(uci, searched)
                wanted = entry.get("move") if entry is not None else None
                if isinstance(wanted, str) and chess.Move.from_uci(wanted) in legal:  # the prepared move plays
                    uci, self.advice, self.deferred = wanted, None, None
                    self.prep["move"] = wanted
                move = chess.Move.from_uci(uci)
            except Exception as error:  # noqa: BLE001
                self._problem(f"choose: {error!r}")
        if move not in legal:
            if move is not None:
                self._problem(f"engine move {move.uci()} is not legal here")
            move, self.setup_move, self.advice = self._fallback(legal), None, None
            self.deferred = None
        self.moves += 1
        if self.turn_key is not None:
            self.trail = trail_after(self.turn_key, move.uci())
        self._report(move, clock, budget, stats)
        return move

    def _prepared(self) -> dict | None:
        """This turn's prepared entry, the belief already continued from its position if it names one."""
        self.prep, self.turn_key = None, None
        try:
            self.turn_key = trail_at(self.trail, self.tracker.current or "")
            entry = self.prepared.get(self.turn_key.hex())
            if entry is None:
                return None
            window = entry.get("wait")  # an entry for an opponent known by the time its first move took
            if window is not None and not (self.waited is not None and window[0] <= self.waited <= window[1]):
                return None
            self.prep = {}
            fens = entry.get("fens")
            if isinstance(fens, list) and fens and self.engine is not None:
                self.engine.reset(fens, entry.get("weights"))
                self.prep["known"] = len(fens)
            return entry
        except Exception as error:  # noqa: BLE001 - the turn goes on without it
            self._problem(f"prepared: {error!r}")
            return None

    def record(self, move: chess.Move) -> None:
        self.tracker.record_move(move)
        self.belief_seconds = 0.0
        if self.engine is not None:
            try:
                self.engine.record_move(move.uci())
            except Exception as error:  # noqa: BLE001
                self._problem(f"record: {error!r}")
                self.engine = None

    def close(self) -> None:
        """Let go of what the player started besides the search library's handle: the engine adviser's process."""
        if self.adviser is None:
            return
        try:
            self.adviser.close()
        except Exception as error:  # noqa: BLE001 - nothing to lose by now
            self._problem(f"engine adviser close: {error!r}")

    # ------------------------------------------------------------------ helpers

    def _barred(self, candidates: list[str], searched: str) -> list[str]:
        """The candidates the adviser is not asked about: in the set-up's moves, the queen's walk-ins."""
        if self.moves >= SETUP_MOVES:
            return []
        return queen_walk_ins(candidates, searched, self.tracker.current or "", self.engine.particles(), self.side)

    def _knight_first(self, uci: str, searched: str) -> str:
        """In the set-up's moves: the knight move that goes before the pawn's step ``uci``, else ``uci`` itself.

        The knight move must be no riskier than the search's own choice ``searched``, searched to the end, at
        most KNIGHT_MARGIN below it, and not onto a square a pawn in view takes on (``knights_first``).
        """
        if self.moves >= SETUP_MOVES:
            return uci
        try:
            view = self.tracker.current or ""
            table = {entry["m"]: entry for entry in self.engine.last_decision()["top"]}
            ready = [table[move] for move in knights_first(uci, view, self.side)
                     if move in table and self._worth_playing(table[move], table[searched], KNIGHT_MARGIN)
                     and not self._into_a_pawn(move, view)]
            if ready:
                self.deferred = uci
                return max(ready, key=self._score)["m"]
        except Exception as error:  # noqa: BLE001 - the move stands
            self._problem(f"knight first: {error!r}")
        return uci

    def _candidates(self, top: list[dict], chosen: str) -> list[str]:
        """What the adviser is asked about: the best ``engine_moves`` of the search's table still in contention and
        no likelier to lose the king than ``chosen`` (as in ``_vary``), and ``chosen`` itself in any case."""
        table = {entry["m"]: entry for entry in top}
        best = table[chosen]
        contenders = sorted((entry for entry in top if entry.get("f", 1) and entry["l"] <= best["l"]),
                            key=self._score, reverse=True)
        moves = [entry["m"] for entry in contenders[:self.adviser_plan.moves]]
        return moves if chosen in moves else [*moves[:self.adviser_plan.moves - 1], chosen]

    def _adviser_alive(self) -> bool:
        """Whether there is an engine adviser to ask."""
        return self.adviser is not None and getattr(self.adviser, "alive", True)

    def _second_ready(self) -> bool:
        """For subclasses: whether ``_second_opinion`` can answer.  The base class has none."""
        return False

    def _second_opinion(self, candidates: list[str]) -> dict[str, float] | None:
        """For subclasses: a value (win probability, as the adviser's) for every candidate that does not use the
        belief, or None without one.  It may raise: the player carries on without it."""
        return None

    def _ask_second(self, candidates: list[str]) -> dict[str, float] | None:
        """The second opinion on ``candidates``; None when there is none or it failed (a problem line)."""
        try:
            return self._second_opinion(candidates)
        except Exception as error:  # noqa: BLE001 - what the engine says stands alone
            self._problem(f"second opinion: {error!r}")
            return None

    def _decide(self, searched: str, candidates: list[str], values: Mapping[str, float],
                legal: list[chess.Move]) -> tuple[str, float]:
        """(the move ``overrule`` plays on these values, its gain), which must be legal."""
        played, gain = overrule(searched, candidates, values, self.adviser_plan.veto)
        if chess.Move.from_uci(played) not in legal:
            raise ValueError(f"the adviser's move {played} is not legal here")
        return played, gain

    def _advise(self, searched: str, seconds: float, legal: list[chess.Move]) -> str:
        """The move to play instead of the search's own ``searched``, or ``searched`` itself.

        Only with the search's material value at least ``engine_from``; trouble of any kind leaves the
        search's move standing.  What the adviser said goes to the log line.  A second opinion (see
        ``truth_weight``) is blended into the adviser's values before ``overrule`` sees them, and
        decides alone where the adviser gave none (``"net": 1.0`` in the log line).
        """
        plan = self.adviser_plan
        try:
            decision = self.engine.last_decision()
            if decision.get("material", 0) < plan.from_material:
                return searched
            candidates = self._candidates(decision["top"], searched)
            barred = self._barred(candidates, searched)
            candidates = [move for move in candidates if move not in barred]
            started = time.perf_counter()
            asked = self._adviser_alive()
            answer = None
            if asked:
                answer = self.adviser.advise(self.engine.particles(), candidates, seconds=seconds,
                                             max_particles=plan.particles, nodes=plan.nodes, aversion=plan.aversion)
            spent = (time.perf_counter() - started) * 1000.0
            if answer is None:  # no particle could be used (asked, and nothing learnt), or nobody was asked
                if asked:
                    self.advice = {"n": 0, "cov": 0.0, "ms": round(spent), "from": searched, "to": searched, "gain": 0.0}
                second = self._ask_second(candidates) if plan.net > 0 else None
                if second is None:
                    return searched
                played, gain = self._decide(searched, candidates, second, legal)
                self.advice = {"n": 0, "cov": 0.0, "ms": round((time.perf_counter() - started) * 1000.0), "from": searched,
                               "to": played, "gain": round(gain, 3), "net": 1.0}
                return played
            values = answer["values"]
            coverage = answer.get("coverage", 0.0)
            weight = plan.net_weight(coverage)
            second = self._ask_second(candidates) if weight > 0.0 else None
            played, gain = self._decide(searched, candidates, blend(values, second, weight), legal)
            self.advice = {"n": answer.get("used", 0), "cov": round(coverage, 3),
                           "ms": round(answer.get("ms", spent)), "from": searched, "to": played, "gain": round(gain, 3)}
            if barred:
                self.advice["barred"] = barred
            if second is not None and all(move in second for move in values):  # it really went into the values
                self.advice["net"] = round(weight, 2)
            return played
        except Exception as error:  # noqa: BLE001 - the search's own move still plays
            self._problem(f"engine adviser: {error!r}")
            self.advice = None
            return searched

    def _score(self, entry: dict) -> float:
        """What the search maximised ("q"); for a library from before it said so, the terms known here."""
        if "q" in entry:
            return entry["q"]
        return entry["v"] + self._prior_bonus * entry["p"] - self._repetition_penalty * entry["r"]

    def _vary(self, chosen: str) -> str:
        """One of the moves as good as ``chosen`` (within VARIETY_MARGIN) and no likelier to lose at once."""
        table = {entry["m"]: entry for entry in self.engine.last_decision()["top"]}
        best = table[chosen]
        equals = sorted(
            uci for uci, entry in table.items()  # "f": still searched at the last depth (always, without finalists)
            if entry.get("f", 1) and entry["l"] <= best["l"]
            and self._score(entry) >= self._score(best) - VARIETY_MARGIN
        )
        return self.rng.choice(equals) if equals else chosen

    def _from_book(self, chosen: str) -> str:
        """This move's book move, unless the search finds it riskier or clearly worse than ``chosen``."""
        table = {entry["m"]: entry for entry in self.engine.last_decision()["top"]}
        wanted, best = table.get(self.book[self.moves]), table[chosen]
        return wanted["m"] if wanted is not None and self._worth_playing(wanted, best) else chosen

    def _worth_playing(self, wanted: dict, best: dict, margin: float = BOOK_MARGIN) -> bool:
        """Whether a prepared move may replace the search's choice: searched to the end, no riskier, near in value."""
        return (bool(wanted.get("f", 1)) and wanted["l"] <= best["l"]
                and self._score(wanted) >= self._score(best) - margin)

    def _into_a_pawn(self, uci: str, view: str) -> bool:
        """Whether a piece (not a pawn) would land on a square that an enemy pawn in view attacks."""
        move = chess.Move.from_uci(uci)
        pawn = "P" if self.side == chess.BLACK else "p"
        covered_from = chess.SquareSet(chess.BB_PAWN_ATTACKS[self.side][move.to_square])
        return view[move.from_square].lower() != "p" and any(view[square] == pawn for square in covered_from)

    def _from_setup(self, chosen: str) -> str | None:
        """The set-up's move for this turn; None once it is over, or when no move of it is to be played now.

        The candidates are the set-up's captures that one of our pawns can make, then the first of its
        moves whose man still stands at home; a later one never jumps the queue (in "slav" the bishop
        goes out before ...e6).  A candidate is not played when the search finds it riskier or more than
        SETUP_MARGIN worse than its own choice, or when it puts a piece where a pawn in view takes it.
        """
        view = self.tracker.current or ""
        if self.setup is None or self.moves >= SETUP_MOVES or len(view) != 64:
            return None
        try:
            pawn = "p" if self.side == chess.BLACK else "P"
            captures = [uci for uci in self.setup.captures if view[chess.parse_square(uci[:2])] == pawn]
            at_home = [uci for uci in self.setup.moves
                       if view[chess.parse_square(uci[:2])] == HOME.get(chess.parse_square(uci[:2]))]
            table = {entry["m"]: entry for entry in self.engine.last_decision()["top"]}
            best = table[chosen]
            for uci in (*captures, *at_home[:1]):
                wanted = table.get(uci)
                if (wanted is not None and self._worth_playing(wanted, best, SETUP_MARGIN)
                        and not self._into_a_pawn(uci, view)):
                    return uci
        except Exception as error:  # noqa: BLE001 - the search's choice still plays
            self._problem(f"set-up: {error!r}")
        return None

    def _fallback(self, legal: list[chess.Move]) -> chess.Move:
        """Without the engine: take the most valuable piece in sight, else anything."""
        self.fallbacks += 1
        view = self.tracker.current or ""
        best = max(PIECE_VALUES.get(view[move.to_square].lower(), 0) for move in legal)
        return self.rng.choice([move for move in legal if PIECE_VALUES.get(view[move.to_square].lower(), 0) == best])

    def _problem(self, text: str) -> None:
        self.log.write(f"[search_bot] problem: {text}\n")
        self.log.flush()

    def _report_extras(self) -> dict[str, int]:
        """For subclasses: more fields for this move's log line."""
        return {}

    def _report(self, move: chess.Move, clock: float, budget: float, stats: dict) -> None:
        line = {key: stats[key] for key in LOG_KEYS if key in stats}
        if self.opponent_guess is not None:
            line["opp"], line["opp_p"] = self.opponent_guess[0], round(self.opponent_guess[1], 3)
        if self.setup is not None and self.moves <= SETUP_MOVES:  # this move was the set-up's, or not ("-")
            line["setup"] = self.setup_move or "-"
        if self.advice is not None:  # the engine adviser was asked
            line["eng"] = self.advice
        if self.deferred is not None:  # a knight went before this pawn move
            line["deferred"] = self.deferred
        if self.prep is not None:  # a prepared entry applied
            line["prep"] = self.prep
        if self.turn_key is not None and self.moves <= KEY_MOVES:
            line["key"] = self.turn_key.hex()[:8]
        if self.moves == 1 and self.waited is not None:
            line["wait"] = round(self.waited, 3)
        line.update(n=self.moves, sent=move.uci(), clock=round(clock, 2), budget=round(budget, 3),
                    fallbacks=self.fallbacks, rss=peak_memory_mib(), **self._report_extras())
        self.log.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.log.flush()


def _option(text: str) -> tuple[str, float]:
    name, separator, value = text.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    return name, float(value)


def run_closing(make_player: PlayerFactory) -> None:
    """``run`` one game, and however it ends close what the players made for it hold open (the engine adviser).

    The protocol loop makes the player itself, so this is where the bots' ``main`` gets hold of it.  After an
    adviser whose engine hung and was killed the process is left by hand: the engine library's thread for such
    an engine never ends, and Python would wait for it.
    """
    made: list[SearchPlayer] = []
    failure = None

    def make(side: chess.Color, base: float, increment: float) -> SearchPlayer:
        made.append(make_player(side, base, increment))
        return made[-1]

    try:
        run(make)
    except BaseException:
        failure = sys.exc_info()
        raise
    finally:
        for player in made:
            player.close()
        if any(getattr(getattr(player, "adviser", None), "hung", False) for player in made):
            if failure is not None:
                traceback.print_exception(*failure)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0 if failure is None else 1)


def load_eval_weights(path: Path | None, name: str) -> list[int] | None:
    """The tuned evaluation's weights from ``path``; None (the hand-written evaluation) without a usable file."""
    if path is None:
        return None
    try:
        return read_eval_weights(path.expanduser())
    except Exception as error:  # noqa: BLE001 - a bad file must not forfeit the game
        sys.stderr.write(f"[{name}] could not load the evaluation weights ({error!r}); using the built-in ones\n")
        return None


def load_eval_net(path: Path | None, name: str) -> bytes | None:
    """The evaluation net from ``path``; None (the tuned evaluation alone) without a usable file."""
    if path is None:
        return None
    try:
        return read_eval_net(path.expanduser())
    except Exception as error:  # noqa: BLE001 - a bad file must not forfeit the game
        sys.stderr.write(f"[{name}] could not load the evaluation net ({error!r}); using the weights alone\n")
        return None


def load_opponent_net(path: Path | None, name: str) -> tuple | None:
    """The learned opponent model from ``path``; None (the hand-written model) without a usable file."""
    if path is None:
        return None
    try:
        return read_opponent_net(path.expanduser())
    except Exception as error:  # noqa: BLE001 - a bad file must not forfeit the game
        sys.stderr.write(f"[{name}] could not load the opponent network ({error!r}); using the hand-written model\n")
        return None


def load_opponent_teams(path: Path | None, name: str):
    """The team vectors of a team-aware opponent network from ``path``; None without a usable file."""
    if path is None:
        return None
    try:
        return read_opponent_teams(path.expanduser())
    except Exception as error:  # noqa: BLE001 - a bad file must not forfeit the game
        sys.stderr.write(f"[{name}] could not load the opponent teams ({error!r}); the network plays without names\n")
        return None


def load_opponent_former(path: Path | None, name: str) -> tuple | None:
    """The larger opponent model from ``path``; None (the plain network alone) without a usable file."""
    if path is None:
        return None
    try:
        return read_opponent_former(path.expanduser())
    except Exception as error:  # noqa: BLE001 - a bad file must not forfeit the game
        sys.stderr.write(f"[{name}] could not load the opponent former ({error!r}); using the plain network\n")
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-particles", type=int, default=DEFAULT_MAX_PARTICLES)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--budget-scale", type=float, default=1.0)
    parser.add_argument("--variety", type=int, default=0, help="first moves chosen at random among near-equal ones")
    parser.add_argument("--book", type=int, default=None, help="test matches: open with line N (see book_line)")
    parser.add_argument("--book-as", choices=chess.COLOR_NAMES, default=None, help="--book only when playing this colour")
    parser.add_argument("--repertoire", choices=sorted(REPERTOIRES), default=None,
                        help="open with this set-up where the colour has one (see REPERTOIRES)")
    parser.add_argument("--engine", default=None, metavar="PATH",
                        help="a UCI chess engine (Stockfish) that may overrule the search's move (see engine_adviser)")
    parser.add_argument("--option", type=_option, action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--eval-weights", type=Path, default=None, help="eval.json from sprint.train.tune_eval")
    parser.add_argument("--eval-net", type=Path, default=None,
                        help="net.bin from sprint.train.eval_net, added to the --eval-weights evaluation")
    parser.add_argument("--eval-net-heavy", type=Path, default=None,
                        help="a (smaller) net.bin for beliefs of more particles than --option net_max_particles")
    parser.add_argument("--opponent-net", type=Path, default=None, help="opp.bin from sprint.train.train_opp")
    parser.add_argument("--opponent-former", type=Path, default=None, help="former.bin from sprint.train.train_opp")
    parser.add_argument("--opponent-teams", type=Path, default=None, help="teams.bin: the teams a team-aware opp.bin knows")
    args = parser.parse_args(argv)
    if (args.eval_net is not None or args.eval_net_heavy is not None) and args.eval_weights is None:
        parser.error("--eval-net needs --eval-weights: the net corrects the tuned evaluation")
    eval_weights = load_eval_weights(args.eval_weights, "search_bot")
    eval_net = load_eval_net(args.eval_net, "search_bot")
    eval_net_heavy = load_eval_net(args.eval_net_heavy, "search_bot")
    opponent_net = load_opponent_net(args.opponent_net, "search_bot")
    opponent_former = load_opponent_former(args.opponent_former, "search_bot")
    opponent_teams = load_opponent_teams(args.opponent_teams, "search_bot")
    run_closing(
        lambda side, base, increment: SearchPlayer(
            side,
            seed=args.seed,
            max_particles=args.max_particles,
            threads=args.threads,
            budget_scale=args.budget_scale,
            options=dict(args.option),
            variety=args.variety,
            eval_weights=eval_weights,
            book=book_for(args.book, args.book_as, side),
            opponent_net=opponent_net,
            opponent_former=opponent_former,
            opponent_teams=opponent_teams,
            repertoire=args.repertoire,
            eval_net=eval_net,
            eval_net_heavy=eval_net_heavy,
            engine_path=args.engine,
        )
    )


if __name__ == "__main__":
    main()
