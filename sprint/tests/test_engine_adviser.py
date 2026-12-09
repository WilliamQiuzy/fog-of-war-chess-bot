"""The engine adviser: a chess engine's second opinion on the search's move, taken on the heaviest particles.

Run from the repository root (the search library from the environment, never a build):

    PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=... ../.venv/bin/python -m pytest -p no:cacheprovider \
        sprint/tests/test_engine_adviser.py

The tests that need a chess engine look for ``stockfish`` on the PATH and at the usual install paths and skip
without one.  The player's decisions (which moves are asked about, when the adviser may overrule the search)
are tested with a fake adviser and a fake search, so they do not depend on any engine's opinion.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import signal
import sys
import threading
import time
import types
from collections.abc import Iterator
from pathlib import Path

import chess
import pytest

from sprint.bot import engine_adviser, search_bot
from sprint.bot.engine_adviser import (EngineAdviser, engine_board, king_lost, particle_board, unscored_value,
                                       weighted_values, win_probability)
from sprint.bot.search_bot import (AdviserPlan, SearchPlayer, blend, book_line, knights_first, overrule,
                                   queen_walk_ins, split_engine_options)
from sprint.search import pywrap
from sprint.search.testkit import referee

ENGINE_PATHS = ("/opt/homebrew/bin/stockfish", "/usr/games/stockfish", "/usr/local/bin/stockfish")

# White to move.  ...Nxh5 punishes the queen move; the knight move is sound.
HANGS = "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/P7/1PPP1PPP/RNBQKBNR w KQkq - 1 3"
# The same two moves where the queen move is mate (1.e4 f6 2.d4 g5 3.Qh5#).
MATES = "rnbqkbnr/ppppp2p/5p2/6p1/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3"
QUEEN, KNIGHT = "d1h5", "g1f3"
PINNED = "4r1k1/8/8/8/8/8/4B3/4K3 w - - 0 1"  # the bishop on e2 is pinned: moving it leaves the king attacked
IN_CHECK = "4r1k1/8/8/8/8/8/8/R3K2R w KQ - 0 1"  # castling is out of check: no chess move, perhaps a referee's one
TAKES_KING = "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1"  # the side not to move is in check: nothing for an engine to rate
NO_KING = "4k3/8/8/8/8/8/8/R7 w - - 0 1"  # White has no king
NINE_PAWNS = "4k3/pppppppp/p7/8/8/8/PPPPPPPP/4K3 w - - 0 1"


@pytest.fixture(scope="session")
def stockfish() -> str:
    path = shutil.which("stockfish") or next((p for p in ENGINE_PATHS if os.path.exists(p)), None)
    if path is None:
        pytest.skip("no Stockfish binary on this machine")
    return path


@pytest.fixture
def adviser(stockfish: str) -> Iterator[EngineAdviser]:
    adviser = EngineAdviser(stockfish, log=io.StringIO())
    assert adviser.alive, adviser.log.getvalue()
    yield adviser
    adviser.close()


def key_of(fen: str) -> str:
    """The particle key of a position: 64 board characters, side to move, castling, en passant (fowsearch.h)."""
    board = chess.Board(fen)
    squares = "".join(piece.symbol() if piece else "-" for piece in map(board.piece_at, chess.SQUARES))
    ep = chess.square_name(board.ep_square) if board.ep_square is not None else "-"
    return f"{squares}/{'w' if board.turn else 'b'}/{board.castling_xfen()}/{ep}"


# --------------------------------------------------------------------------- the pure parts


def test_a_win_probability_is_logistic_in_centipawns_and_clamped() -> None:
    assert win_probability(0) == pytest.approx(0.5)
    assert win_probability(100) == pytest.approx(1 / (1 + math.exp(-0.368208)))
    assert win_probability(-100) == pytest.approx(1 - win_probability(100))
    assert win_probability(1500) == win_probability(10_000) == pytest.approx(1 / (1 + math.exp(-5.52312)))
    assert win_probability(-1500) == win_probability(-10_000)
    assert win_probability(-1500) < win_probability(-1499) < win_probability(0) < win_probability(1499)


def test_a_particle_key_is_read_as_the_position_it_names() -> None:
    board = particle_board(key_of(chess.STARTING_FEN))
    assert board.fen() == chess.STARTING_FEN
    after = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    assert particle_board(key_of(after.fen())).fen() == after.fen()
    assert particle_board(key_of("r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1")).castling_xfen() == "Kq"
    for malformed in ("", "nonsense", key_of(chess.STARTING_FEN)[:-3], "/".join(key_of(HANGS).split("/")[:3]),
                      key_of(HANGS).replace("n", "x", 1), key_of(HANGS).replace("/w/", "/x/")):
        with pytest.raises(ValueError):
            particle_board(malformed)


def test_an_engine_is_only_given_positions_it_does_not_die_on() -> None:
    assert engine_board(key_of(HANGS)) is not None
    assert engine_board(key_of("4r1k1/8/8/8/1b6/8/8/4K3 w - - 0 1")) is not None  # an impossible check: a position
    assert engine_board(key_of("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1")) is not None  # castling rights are cleaned up
    two_kings, pawn_on_the_back_rank = "4k3/8/8/8/8/8/8/K3K3 w - - 0 1", "4k3/8/8/8/8/8/8/P3K3 w - - 0 1"
    for refused in (TAKES_KING, NO_KING, NINE_PAWNS, two_kings, pawn_on_the_back_rank):
        assert engine_board(key_of(refused)) is None, refused
    assert engine_board("nonsense") is None and engine_board("") is None


def test_the_king_is_lost_when_it_stands_attacked_or_is_gone_after_the_move() -> None:
    pinned = chess.Board(PINNED)
    assert king_lost(pinned, chess.Move.from_uci("e2d3")) and not king_lost(pinned, chess.Move.from_uci("e1f1"))
    assert king_lost(chess.Board(NO_KING), chess.Move.from_uci("a1a2"))
    assert pinned.fen() == PINNED and not pinned.move_stack  # the position it was given is left alone


def test_a_candidate_that_is_no_chess_move_is_worth_nothing_everything_or_the_worst() -> None:
    worst = 0.12
    pinned = chess.Board(PINNED)
    assert unscored_value(pinned, chess.Move.from_uci("e2d3"), worst) == 0.0  # the king is left attacked
    assert unscored_value(chess.Board(TAKES_KING), chess.Move.from_uci("e1e8"), worst) == 1.0  # the king is taken
    in_check = chess.Board(IN_CHECK)
    assert chess.Move.from_uci("e1g1") not in in_check.legal_moves
    assert unscored_value(in_check, chess.Move.from_uci("e1g1"), worst) == worst  # castling out of check: the worst
    assert unscored_value(pinned, chess.Move.from_uci("a2a3"), worst) == worst  # no such pawn in this particle
    assert unscored_value(pinned, chess.Move.from_uci("e1f1"), None) is None  # nothing to compare with


def test_values_are_averaged_over_the_particles_by_weight() -> None:
    rows = [(0.9, {"a": 1.0, "b": 0.0}), (0.1, {"a": 0.0, "b": 1.0})]
    assert weighted_values(rows) == pytest.approx({"a": 0.9, "b": 0.1})
    unnormalised = [(3.0, {"a": 0.8, "b": 0.2}), (1.0, {"a": 0.0, "b": 0.6})]  # weights need not add up to one
    assert weighted_values(unnormalised) == pytest.approx({"a": 0.6, "b": 0.3})
    assert weighted_values([(0.25, {"a": 0.7})]) == pytest.approx({"a": 0.7})
    assert weighted_values([]) == {}
    assert weighted_values([(0.0, {"a": 0.7})]) == {}  # no weight, no opinion


def test_a_risk_averse_average_counts_the_particles_where_a_move_fails_for_more() -> None:
    rows = [(0.5, {"risky": 1.0, "steady": 0.6}), (0.5, {"risky": 0.2, "steady": 0.6})]
    assert weighted_values(rows) == pytest.approx({"risky": 0.6, "steady": 0.6})  # the same on average
    averse = weighted_values(rows, aversion=3.0)
    assert averse["steady"] == pytest.approx(0.6)  # a sure thing is worth what it is
    assert 0.2 < averse["risky"] < 0.6 - 0.05  # between its worst and its average, well under the average
    expected = 0.5 * (1.0 - math.log(0.5 * math.exp(-3.0 * 1.0) + 0.5 * math.exp(-3.0 * -0.6)) / 3.0)
    assert averse["risky"] == pytest.approx(expected)  # the certain win probability with the same exponential utility
    assert weighted_values(rows, aversion=0.0) == pytest.approx(weighted_values(rows))
    assert weighted_values(rows, aversion=1e-6)["risky"] == pytest.approx(0.6, abs=1e-4)  # no aversion: the average
    assert weighted_values([(0.0, {"a": 0.7})], aversion=3.0) == {}


# --------------------------------------------------------------------------- with a chess engine


def test_a_queen_thrown_away_is_rated_far_below_a_quiet_developing_move(adviser: EngineAdviser) -> None:
    answer = adviser.advise([(key_of(HANGS), 1.0)], [QUEEN, KNIGHT], seconds=5.0)
    assert answer["used"] == 1 and answer["coverage"] == pytest.approx(1.0) and answer["ms"] > 0
    assert set(answer["values"]) == {QUEEN, KNIGHT}
    assert answer["values"][KNIGHT] > answer["values"][QUEEN] + 0.3
    assert 0.0 <= answer["values"][QUEEN] < 0.2 and 0.4 < answer["values"][KNIGHT] < 0.7


def test_the_heavier_of_two_disagreeing_particles_decides(adviser: EngineAdviser) -> None:
    alone = {name: adviser.advise([(key_of(fen), 1.0)], [QUEEN, KNIGHT], seconds=5.0)["values"]
             for name, fen in (("hangs", HANGS), ("mates", MATES))}
    assert alone["hangs"][KNIGHT] > alone["hangs"][QUEEN] and alone["mates"][QUEEN] > 0.9 > alone["mates"][KNIGHT]
    for hangs, mates in ((0.9, 0.1), (0.1, 0.9)):
        answer = adviser.advise([(key_of(HANGS), hangs), (key_of(MATES), mates)], [QUEEN, KNIGHT], seconds=5.0)
        assert answer["used"] == 2 and answer["coverage"] == pytest.approx(1.0)
        for move in (QUEEN, KNIGHT):
            assert answer["values"][move] == pytest.approx(hangs * alone["hangs"][move] + mates * alone["mates"][move],
                                                           abs=0.05)
        assert (answer["values"][KNIGHT] > answer["values"][QUEEN]) == (hangs > mates)


def test_with_no_time_left_the_heaviest_particle_is_still_used_and_only_that_one(adviser: EngineAdviser) -> None:
    particles = [(key_of(MATES), 0.1), (key_of(HANGS), 0.9)]  # not sorted: the heaviest comes first all the same
    answer = adviser.advise(particles, [QUEEN, KNIGHT], seconds=0.0)
    assert answer["used"] == 1 and answer["coverage"] == pytest.approx(0.9)
    assert answer["values"][KNIGHT] > answer["values"][QUEEN]  # the heavy particle: the one with the hanging queen


def test_only_the_heaviest_max_particles_are_used(adviser: EngineAdviser) -> None:
    particles = [(key_of(MATES), 0.2), (key_of(HANGS), 0.5), (key_of(chess.STARTING_FEN), 0.3)]
    answer = adviser.advise(particles, [KNIGHT], seconds=5.0, max_particles=2)
    assert answer["used"] == 2 and answer["coverage"] == pytest.approx(0.8)
    assert adviser.advise(particles, [KNIGHT], seconds=5.0, max_particles=0) is None


def test_particles_that_are_no_position_or_that_an_engine_refuses_are_skipped_without_a_restart(
    adviser: EngineAdviser,
) -> None:
    refused = [("nonsense", 0.1), (key_of(HANGS)[:-3], 0.1), (key_of(TAKES_KING), 0.1), (key_of(NO_KING), 0.1),
               (key_of(NINE_PAWNS), 0.1), (key_of(HANGS).replace("n", "x", 1), 0.1)]
    answer = adviser.advise([*refused, (key_of(HANGS), 0.4)], [QUEEN, KNIGHT], seconds=5.0)
    assert answer["used"] == 1 and answer["coverage"] == pytest.approx(0.4 / 1.0)
    assert answer["values"][KNIGHT] > answer["values"][QUEEN]
    assert adviser.alive and adviser.restarts == 0
    assert adviser.advise(refused, [QUEEN, KNIGHT], seconds=5.0) is None  # nothing to go on


def test_the_engine_is_asked_once_per_particle_about_the_chess_legal_candidates_within_the_limits(
    adviser: EngineAdviser,
) -> None:
    calls = []
    real = adviser.engine.analyse

    def analyse(board, limit, **options):
        calls.append((board.fen(), limit, options))
        return real(board, limit, **options)

    adviser.engine.analyse = analyse
    answer = adviser.advise([(key_of(PINNED), 1.0)], ["e2d3", "e1f1", "e1d1"], seconds=3.0, nodes=777)
    (fen, limit, options), = calls
    assert fen == PINNED and limit.nodes == 777 and 0.02 <= limit.time <= 3.0
    # The pinned bishop's move is no chess move: it is not put to the engine.
    assert options["root_moves"] == [chess.Move.from_uci("e1f1"), chess.Move.from_uci("e1d1")]
    assert options["multipv"] == 2
    assert answer["values"]["e2d3"] == 0.0 and answer["values"]["e1f1"] > 0.0  # it is worth nothing: the king is lost
    calls.clear()
    adviser.advise([(key_of(PINNED), 1.0)], ["e1f1"], seconds=0.0)
    assert calls[0][1].time == 0.02  # one call never gets less than this, however little is left


def test_a_candidate_that_is_no_chess_move_in_a_particle_is_valued_by_the_kings_fate_there(
    adviser: EngineAdviser,
) -> None:
    answer = adviser.advise([(key_of(IN_CHECK), 1.0)], ["e1g1", "e1f2", "e1d1", "a1a8"], seconds=5.0)
    values = answer["values"]
    assert set(values) == {"e1g1", "e1f2", "e1d1", "a1a8"}
    assert values["e1f2"] > 0.0 and values["e1d1"] > 0.0  # rated by the engine
    assert values["e1g1"] == pytest.approx(min(values["e1f2"], values["e1d1"]))  # castling out of check: the worst
    assert values["a1a8"] == 0.0  # the rook goes elsewhere and the king stays in check


def test_a_candidate_nobody_can_rate_makes_the_particle_useless_but_one_all_lost_does_not(
    adviser: EngineAdviser,
) -> None:
    # Every candidate leaves the king attacked: nothing for the engine to rate, every value known (0.0).
    answer = adviser.advise([(key_of(PINNED), 1.0)], ["e2d3"], seconds=5.0)
    assert answer["values"] == {"e2d3": 0.0} and answer["used"] == 1
    # Castling out of check is no chess move and is the only candidate: no engine value to take as "the worst".
    assert adviser.advise([(key_of(IN_CHECK), 1.0)], ["e1g1"], seconds=5.0) is None


def test_bad_arguments_give_no_answer_instead_of_an_error(adviser: EngineAdviser) -> None:
    assert adviser.advise([(key_of(HANGS), 1.0)], [], seconds=1.0) is None
    assert adviser.advise(None, [KNIGHT], seconds=1.0) is None
    assert adviser.advise([(key_of(HANGS), 1.0)], ["zzzz"], seconds=1.0) is None
    assert adviser.advise([(key_of(HANGS), -1.0), (key_of(MATES), float("nan"))], [KNIGHT], seconds=1.0) is None
    answer = adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT, "zzzz", KNIGHT], seconds=5.0)  # one bad, one twice
    assert set(answer["values"]) == {KNIGHT}
    assert adviser.alive
    assert len([line for line in adviser.log.getvalue().splitlines() if "problem" in line]) >= 1


def test_a_dead_engine_is_restarted_and_the_adviser_goes_on(adviser: EngineAdviser) -> None:
    os.kill(adviser.engine.protocol.transport.get_pid(), signal.SIGKILL)
    particles = [(key_of(HANGS), 0.6), (key_of(MATES), 0.4)]
    answer = adviser.advise(particles, [QUEEN, KNIGHT], seconds=5.0)  # the particle in hand is lost, the next is not
    assert adviser.alive and adviser.restarts == 1
    assert answer is not None and answer["used"] == 1 and answer["coverage"] == pytest.approx(0.4)
    assert len(adviser.log.getvalue().splitlines()) == 1 and "restart" in adviser.log.getvalue()
    assert adviser.advise(particles, [QUEEN, KNIGHT], seconds=5.0)["used"] == 2  # and it works again


def test_an_engine_that_cannot_be_restarted_leaves_the_adviser_dead_for_good(adviser: EngineAdviser) -> None:
    os.kill(adviser.engine.protocol.transport.get_pid(), signal.SIGKILL)
    adviser.path = "/no/such/engine"
    assert adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT], seconds=5.0) is None
    assert adviser.alive is False
    lines = len(adviser.log.getvalue().splitlines())
    assert adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT], seconds=5.0) is None and adviser.alive is False
    adviser.close()
    assert len(adviser.log.getvalue().splitlines()) == lines  # asked again, it stays quiet


def test_an_engine_that_keeps_failing_is_given_up_after_a_few_restarts(adviser: EngineAdviser) -> None:
    particles = [(key_of(HANGS), 1.0)]
    for failure in range(1, engine_adviser.MAX_RESTARTS + 1):
        os.kill(adviser.engine.protocol.transport.get_pid(), signal.SIGKILL)
        assert adviser.advise(particles, [KNIGHT], seconds=5.0) is None  # the one particle is lost
        assert adviser.alive and adviser.restarts == failure
    os.kill(adviser.engine.protocol.transport.get_pid(), signal.SIGKILL)
    assert adviser.advise(particles, [KNIGHT], seconds=5.0) is None
    assert adviser.alive is False and adviser.engine is None  # one failure too many: it costs the clock no more
    assert adviser.restarts == engine_adviser.MAX_RESTARTS and "given up" in adviser.log.getvalue()
    assert adviser.advise(particles, [KNIGHT], seconds=5.0) is None


# An engine that answers the handshake and then nothing: not "go", not "stop", not "quit".
HUNG_ENGINE = """#!{python}
import sys, time
for line in sys.stdin:
    word = (line.split() or [""])[0]
    if word == "uci":
        print("id name Hung", flush=True)
        print("option name MultiPV type spin default 1 min 1 max 500", flush=True)
        print("uciok", flush=True)
    elif word == "isready":
        print("readyok", flush=True)
    elif word == "go":
        while True:
            time.sleep(60)
"""


def gone(pid: int) -> bool:
    """The process is no more (waited for up to two seconds)."""
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def test_an_engine_that_hangs_is_killed_at_once_and_costs_one_short_timeout(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    stub = tmp_path / "hung"
    stub.write_text(HUNG_ENGINE.format(python=sys.executable))
    stub.chmod(0o755)
    monkeypatch.setattr(engine_adviser, "CALL_TIMEOUT_SECONDS", 0.3)
    log = io.StringIO()
    adviser = EngineAdviser(str(stub), log=log)
    request.addfinalizer(adviser.close)  # whatever fails below, no engine thread is left to keep pytest from exiting
    assert adviser.alive and not adviser.hung, log.getvalue()
    pid = adviser.engine.protocol.transport.get_pid()
    started = time.monotonic()
    assert adviser.advise([(key_of(HANGS), 0.6), (key_of(MATES), 0.4)], [QUEEN, KNIGHT], seconds=0.2) is None
    assert time.monotonic() - started < 0.2 + 0.3 + 0.4  # its limit and the call's slack: no quit waited for, no restart
    assert adviser.alive is False and adviser.hung and adviser.restarts == 0 and adviser.engine is None
    assert gone(pid)
    for _ in range(100):  # the library's thread for the engine ends too, or Python could not exit
        if not any(f"pid={pid}" in thread.name for thread in threading.enumerate()):
            break
        time.sleep(0.02)
    else:
        pytest.fail("the engine library's thread is still there")
    assert len(log.getvalue().splitlines()) == 1 and "hung" in log.getvalue()
    assert adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT], seconds=0.2) is None  # and it stays out of the game
    adviser.close()


def test_a_call_may_overrun_its_limit_by_less_than_the_start_up_may(adviser: EngineAdviser) -> None:
    assert adviser.engine.timeout == engine_adviser.CALL_TIMEOUT_SECONDS <= 1.0 < engine_adviser.ENGINE_TIMEOUT_SECONDS


class Hung:
    """A player whose adviser had to be killed (or not)."""

    def __init__(self, hung: bool) -> None:
        self.adviser = types.SimpleNamespace(hung=hung)
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize(("hung", "fails", "left"), [(True, False, [0]), (True, True, [1]), (False, False, []),
                                                     (False, True, [])])
def test_after_a_killed_engine_the_bot_leaves_by_hand_for_the_librarys_thread_never_ends(
        monkeypatch: pytest.MonkeyPatch, hung: bool, fails: bool, left: list[int]) -> None:
    player, exits = Hung(hung), []

    def game(make) -> None:
        make(chess.WHITE, 180.0, 2.0)
        if fails:
            raise RuntimeError("the protocol loop broke")

    monkeypatch.setattr(search_bot, "run", game)
    monkeypatch.setattr(search_bot.os, "_exit", exits.append)
    if fails:
        with pytest.raises(RuntimeError):
            search_bot.run_closing(lambda side, base, increment: player)
    else:
        search_bot.run_closing(lambda side, base, increment: player)
    assert player.closed == 1 and exits == left


def test_closing_twice_is_safe_and_an_adviser_that_is_closed_says_nothing(adviser: EngineAdviser) -> None:
    assert adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT], seconds=5.0) is not None
    adviser.close()
    adviser.close()
    assert adviser.alive is False and adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT], seconds=5.0) is None


def test_an_engine_that_does_not_exist_is_a_dead_adviser_not_an_error() -> None:
    log = io.StringIO()
    adviser = EngineAdviser("/no/such/stockfish", log=log)
    assert adviser.alive is False
    assert adviser.advise([(key_of(HANGS), 1.0)], [KNIGHT], seconds=1.0) is None
    adviser.close()
    adviser.close()
    assert len(log.getvalue().splitlines()) == 1 and "/no/such/stockfish" in log.getvalue()
    assert EngineAdviser("/no/such/stockfish").alive is False  # without a log it is silent, and still not an error
    program = shutil.which("true")  # exists, starts, and says nothing a chess engine would
    if program:
        assert EngineAdviser(program, log=io.StringIO()).alive is False


# ------------------------------------------------------------ the player's side: a fake search and a fake adviser


START_VIEW = referee.observation(referee.FowBoard(), chess.WHITE)


def entry(uci: str, score: float, loss: float = 0.0, **more: float) -> dict:
    return {"m": uci, "v": score, "q": score, "p": 0.0, "r": 0, "l": loss, **more}


class StubEngine:
    """Stands in for the search library: one fixed choice, one fixed table, one fixed belief."""

    def __init__(self, chosen: str, top: list[dict], material: float | None = 0.0) -> None:
        self.chosen, self.top, self.material = chosen, top, material
        self.budgets: list[float] = []

    def set_option(self, name: str, value: float) -> None:
        pass

    def observe(self, view: str) -> None:
        pass

    def choose(self, clock: float, budget: float) -> tuple[str, dict]:
        self.budgets.append(budget)
        return self.chosen, {}

    def last_decision(self) -> dict:
        return {"top": self.top} if self.material is None else {"top": self.top, "material": self.material}

    def particles(self) -> list[tuple[str, float]]:
        return [("belief", 1.0)]

    def record_move(self, uci: str) -> None:
        pass


class FakeAdviser:
    """Answers from a table (or fails); remembers how it was asked."""

    def __init__(self, values: dict[str, float] | None = None, error: Exception | None = None,
                 answer: dict | None = None, alive: bool = True) -> None:
        self.values, self.error, self.answer, self.alive = values or {}, error, answer, alive
        self.calls: list[dict] = []
        self.closed = 0

    def advise(self, particles, candidates, seconds, max_particles=16, nodes=20000, aversion=0.0):
        self.calls.append({"particles": particles, "candidates": list(candidates), "seconds": seconds,
                           "max_particles": max_particles, "nodes": nodes, "aversion": aversion})
        if self.error is not None:
            raise self.error
        if self.answer is not None:
            return self.answer
        return {"values": {move: self.values.get(move, 0.5) for move in candidates}, "used": 3, "coverage": 0.81234,
                "ms": 12.6}

    def close(self) -> None:
        self.closed += 1


# g1f3 stands further below the choice than KNIGHT_MARGIN: the opening's "knight first" keeps out of these tests
TABLE = [entry("e2e4", 0.30), entry("d2d4", 0.29), entry("g1f3", 0.14), entry("c2c4", 0.50, f=0),
         entry("b1c3", 0.07, loss=0.5), entry("a2a3", 0.01), entry("h2h3", 0.0)]


def stubbed(chosen: str = "e2e4", top: list[dict] | None = None, material: float | None = 0.0,
            adviser: FakeAdviser | None = None, options: dict[str, float] | None = None,
            **more) -> tuple[SearchPlayer, StubEngine, io.StringIO]:
    """A White player whose search is a StubEngine that always chooses ``chosen`` and whose adviser is ``adviser``."""
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, max_particles=200, threads=1, log=log, options=options, **more)
    player.engine = StubEngine(chosen, TABLE if top is None else top, material)
    player.adviser = adviser
    player.observe(START_VIEW)
    return player, player.engine, log


def last_line(log: io.StringIO) -> dict:
    return [json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")][-1]


def test_engine_options_stay_with_the_player_and_the_rest_go_to_the_search_library() -> None:
    plan, rest = split_engine_options({"engine_particles": 8.0, "engine_nodes": 5000, "engine_moves": 3,
                                       "engine_veto": 0.2, "engine_share": 0.4, "engine_from": -50,
                                       "engine_threads": 2, "max_depth": 3, "time_share": 0.06})
    assert plan == AdviserPlan(particles=8, nodes=5000, moves=3, veto=0.2, share=0.4, from_material=-50, threads=2)
    assert isinstance(plan.particles, int) and isinstance(plan.nodes, int) and isinstance(plan.threads, int)
    assert rest == {"max_depth": 3, "time_share": 0.06}
    assert split_engine_options({}) == (AdviserPlan(), {})
    assert AdviserPlan() == AdviserPlan(particles=16, nodes=20000, moves=6, veto=0.10, share=0.3, from_material=-1e9,
                                        threads=1)
    for bad in ({"engine_share": 0.95}, {"engine_share": -0.1}, {"engine_moves": 0}, {"engine_particles": 0},
                {"engine_nodes": 0}, {"engine_veto": -0.1}, {"engine_threads": 0}, {"engine_from": float("nan")},
                {"engine_nodes": float("inf")}):
        with pytest.raises(ValueError):
            split_engine_options(bad)


def test_engine_options_never_reach_the_search_library(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    real = pywrap.SearchEngine.set_option

    def set_option(self, name: str, value: float) -> None:
        asked.append(name)
        real(self, name, value)

    monkeypatch.setattr(pywrap.SearchEngine, "set_option", set_option)
    every = {"engine_particles": 8, "engine_nodes": 5000, "engine_moves": 3, "engine_veto": 0.2, "engine_share": 0.4,
             "engine_from": -50, "engine_threads": 2, "max_depth": 1}
    for path in (None, "/no/such/stockfish"):
        log = io.StringIO()
        player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, budget_scale=0.03, log=log,
                              options=dict(every), engine_path=path)
        player.observe(START_VIEW)
        player.choose(30.0)
        assert "[search_bot] problem" not in log.getvalue()
        assert player.adviser_plan == AdviserPlan(particles=8, nodes=5000, moves=3, veto=0.2, share=0.4,
                                                  from_material=-50, threads=2)
    assert "max_depth" in asked and not [name for name in asked if name.startswith("engine_")]


def test_a_bad_engine_option_costs_only_the_adviser_plan() -> None:
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, log=log,
                          options={"engine_share": 7, "engine_veto": 0.3, "max_depth": 1})
    assert player.adviser_plan == AdviserPlan() and player.engine.get_option("max_depth") == 1
    assert "[search_bot] problem" in log.getvalue() and "engine" in log.getvalue()
    player.observe(START_VIEW)
    assert player.choose(30.0) in referee.fow_moves(referee.FowBoard())


def test_overrule_takes_the_best_candidate_only_when_it_clears_the_margin() -> None:
    values = {"a": 0.50, "b": 0.75, "c": 0.60}
    assert overrule("a", ["a", "b", "c"], values, 0.25) == ("b", 0.25)  # "or more"
    assert overrule("a", ["a", "b", "c"], values, 0.26) == ("a", 0.25)
    assert overrule("a", ["a", "b", "c"], values, 0.0) == ("b", 0.25)
    assert overrule("b", ["a", "b", "c"], values, 0.0) == ("b", 0.0)
    assert overrule("a", ["a", "b"], {"a": 0.5, "b": 0.5}, 0.0) == ("a", 0.0)  # a tie keeps the search's move
    assert overrule("b", ["a", "b"], {"a": 0.5, "b": 0.5}, 0.0) == ("b", 0.0)
    assert overrule("a", ["a", "b"], {"b": 0.9}, 0.0) == ("a", 0.0)  # nothing known of the search's move: it stands
    assert overrule("a", ["a", "b", "c"], {"a": 0.5, "c": 0.7}, 0.0) == ("c", pytest.approx(0.2))  # b was not rated


def test_the_adviser_is_asked_about_the_best_few_moves_still_in_contention() -> None:
    fake = FakeAdviser()
    player, search, log = stubbed(adviser=fake, options={"engine_moves": 3, "engine_particles": 5, "engine_nodes": 999,
                                                         "engine_share": 0.25})
    player.choose(60.0)
    (call,) = fake.calls
    # c2c4 was dropped before the last depth and b1c3 risks the king more than e2e4: neither is in contention.
    assert call["candidates"] == ["e2e4", "d2d4", "g1f3"]
    assert call["particles"] == [("belief", 1.0)] and call["max_particles"] == 5 and call["nodes"] == 999
    budget = last_line(log)["budget"]
    assert call["seconds"] == pytest.approx(budget * 0.25, abs=0.002)
    assert search.budgets == [pytest.approx(budget * 0.75, abs=0.002)]  # and the search has the rest
    fake = FakeAdviser()
    player, _, _ = stubbed(adviser=fake)  # the defaults: six moves, so everything in contention (five of the table)
    player.choose(60.0)
    assert fake.calls[0]["candidates"] == ["e2e4", "d2d4", "g1f3", "a2a3", "h2h3"]
    assert fake.calls[0]["max_particles"] == 16 and fake.calls[0]["nodes"] == 20000


def test_the_search_moves_is_always_among_the_candidates() -> None:
    fake = FakeAdviser()
    player, _, _ = stubbed(chosen="a2a3", adviser=fake, options={"engine_moves": 2})
    player.choose(60.0)
    assert fake.calls[0]["candidates"] == ["e2e4", "a2a3"]  # it takes the place of the last one
    fake = FakeAdviser()
    player, _, _ = stubbed(chosen="c2c4", adviser=fake, options={"engine_moves": 2})  # out of contention, but chosen
    player.choose(60.0)
    assert "c2c4" in fake.calls[0]["candidates"] and len(fake.calls[0]["candidates"]) == 2
    fake = FakeAdviser()
    player, _, _ = stubbed(adviser=fake, options={"engine_moves": 1})
    player.choose(60.0)
    assert fake.calls[0]["candidates"] == ["e2e4"]


def test_the_adviser_overrules_the_search_by_the_margin_and_the_log_says_so() -> None:
    fake = FakeAdviser({"e2e4": 0.5, "g1f3": 0.7})
    player, _, log = stubbed(adviser=fake)
    move = player.choose(60.0)
    assert move.uci() == "g1f3"
    line = last_line(log)
    assert line["sent"] == "g1f3" and line["fallbacks"] == 0
    assert line["eng"] == {"n": 3, "cov": 0.812, "ms": 13, "from": "e2e4", "to": "g1f3", "gain": 0.2}
    fake = FakeAdviser({"e2e4": 0.5, "g1f3": 0.55})  # better, but by less than 0.10
    player, _, log = stubbed(adviser=fake)
    assert player.choose(60.0).uci() == "e2e4"
    assert last_line(log)["eng"] == {"n": 3, "cov": 0.812, "ms": 13, "from": "e2e4", "to": "e2e4", "gain": 0.05}
    fake = FakeAdviser({"e2e4": 0.25, "g1f3": 0.75})  # exactly the margin: "or more"
    player, _, _ = stubbed(adviser=fake, options={"engine_veto": 0.5})
    assert player.choose(60.0).uci() == "g1f3"
    fake = FakeAdviser({"e2e4": 0.25, "g1f3": 0.75})
    player, _, _ = stubbed(adviser=fake, options={"engine_veto": 1.0})  # a margin nothing but 0 against 1 reaches
    assert player.choose(60.0).uci() == "e2e4"


def test_the_aversion_option_reaches_the_adviser_and_is_none_unless_asked_for() -> None:
    fake = FakeAdviser({"e2e4": 0.5})
    player, _, _ = stubbed(adviser=fake)
    player.choose(60.0)
    assert fake.calls[0]["aversion"] == 0.0 and AdviserPlan().aversion == 0.0
    fake = FakeAdviser({"e2e4": 0.5})
    player, _, _ = stubbed(adviser=fake, options={"engine_aversion": 3})
    player.choose(60.0)
    assert fake.calls[0]["aversion"] == 3.0
    for bad in ({"engine_aversion": -1.0}, {"engine_aversion": float("nan")}):
        with pytest.raises(ValueError):
            split_engine_options(bad)


def test_with_no_veto_the_advisers_best_always_plays_and_ties_keep_the_search_move() -> None:
    player, _, _ = stubbed(adviser=FakeAdviser({"e2e4": 0.50, "d2d4": 0.501}), options={"engine_veto": 0})
    assert player.choose(60.0).uci() == "d2d4"
    player, _, log = stubbed(adviser=FakeAdviser({"e2e4": 0.5, "d2d4": 0.5, "g1f3": 0.5}), options={"engine_veto": 0})
    assert player.choose(60.0).uci() == "e2e4" and last_line(log)["eng"]["gain"] == 0.0


def test_an_answer_of_none_keeps_the_search_move_and_is_logged_as_no_particles() -> None:
    fake = FakeAdviser()
    fake.advise = lambda *args, **kwargs: None  # no particle could be used
    player, _, log = stubbed(adviser=fake, options={"engine_veto": 0})
    assert player.choose(60.0).uci() == "e2e4"
    eng = last_line(log)["eng"]
    assert eng["n"] == 0 and eng["cov"] == 0.0 and eng["from"] == eng["to"] == "e2e4" and eng["gain"] == 0.0
    assert eng["ms"] >= 0 and "problem" not in log.getvalue()


def test_an_adviser_that_fails_changes_nothing_and_says_so() -> None:
    for error in (RuntimeError("engine blew up"), KeyError("values")):
        fake = FakeAdviser(error=error)
        player, search, log = stubbed(adviser=fake, options={"engine_veto": 0})
        assert player.choose(60.0).uci() == "e2e4"
        line = last_line(log)
        assert "eng" not in line and line["sent"] == "e2e4" and line["fallbacks"] == 0
        assert "[search_bot] problem: engine adviser" in log.getvalue()
        assert len(fake.calls) == 1
    for answer in ({"values": None}, {"coverage": 0.5}, "values"):  # an answer that is none
        player, _, log = stubbed(adviser=FakeAdviser(answer=answer), options={"engine_veto": 0})
        assert player.choose(60.0).uci() == "e2e4" and "eng" not in last_line(log)
        assert "problem: engine adviser" in log.getvalue()
    terse = FakeAdviser(answer={"values": {"e2e4": 0.2, "g1f3": 0.9}})
    player, _, log = stubbed(adviser=terse, options={"engine_veto": 0})
    assert player.choose(60.0).uci() == "g1f3"  # an answer that says only what the player needs is enough
    assert last_line(log)["eng"]["to"] == "g1f3"


def test_a_move_the_adviser_likes_that_is_not_legal_is_not_played() -> None:
    top = [entry("e2e4", 0.10), entry("e2e5", 0.09)]  # e2e5 is no move of the start position
    player, _, log = stubbed(top=top, adviser=FakeAdviser({"e2e5": 0.99}), options={"engine_veto": 0})
    assert player.choose(60.0).uci() == "e2e4"
    line = last_line(log)
    assert line["fallbacks"] == 0 and "eng" not in line and "problem: engine adviser" in log.getvalue()


def test_the_search_gets_the_reduced_budget_only_while_the_adviser_is_alive() -> None:
    alive = FakeAdviser()
    player, search, log = stubbed(adviser=alive)
    player.choose(60.0)
    full = last_line(log)["budget"]
    assert search.budgets[0] == pytest.approx(full * 0.7, abs=0.002)
    dead = FakeAdviser(alive=False)
    player, search, log = stubbed(adviser=dead)
    player.choose(60.0)
    assert search.budgets[0] == pytest.approx(last_line(log)["budget"], abs=0.002) and not dead.calls
    assert "eng" not in last_line(log)
    player, search, log = stubbed(adviser=None, options={"engine_share": 0.5})  # an option alone changes nothing
    player.choose(60.0)
    assert search.budgets[0] == pytest.approx(last_line(log)["budget"], abs=0.002) and "eng" not in last_line(log)


def test_the_adviser_is_consulted_only_from_the_material_the_option_names() -> None:
    cases = ((0.0, 0, True), (0.0, 1, False), (250.0, 200, True), (-250.0, -200, False),
             (None, 0, True), (None, 1, False), (0.0, -1e9, True), (0.0, 1e6, False))  # None: no "material" key at all
    for material, engine_from, consulted in cases:
        fake = FakeAdviser()
        player, search, log = stubbed(material=material, adviser=fake, options={"engine_from": engine_from})
        player.choose(60.0)
        assert bool(fake.calls) == consulted, (material, engine_from)
        assert ("eng" in last_line(log)) == consulted
        # The search is cut to its share all the same: the material is not known before it has run.
        assert search.budgets[0] == pytest.approx(last_line(log)["budget"] * 0.7, abs=0.002)


def test_a_move_from_the_book_or_the_variety_is_not_the_searchs_own_and_is_left_alone() -> None:
    booked = book_line(11, chess.WHITE)[0]
    top = [entry("a2a3", 0.10), entry(booked, 0.10)]
    fake = FakeAdviser({"a2a3": 0.9})
    player, _, log = stubbed(chosen="a2a3", top=top, adviser=fake, options={"engine_veto": 0}, book=11)
    assert player.choose(60.0).uci() == booked and not fake.calls and "eng" not in last_line(log)
    fake = FakeAdviser()
    player, _, log = stubbed(chosen="a2a3", top=[entry("a2a3", 0.10), entry("b2b3", 0.10)], adviser=fake,
                             options={"engine_veto": 0}, variety=3)
    player.rng = types.SimpleNamespace(choice=lambda moves: moves[-1])  # the variety picks b2b3 over the search's a2a3
    assert player.choose(60.0).uci() == "b2b3" and not fake.calls and "eng" not in last_line(log)


def test_a_book_move_the_search_chose_as_well_cannot_be_told_from_the_searchs_own() -> None:
    """What the player cannot see: the book and the variety hand back the search's move when it is also theirs."""
    booked = book_line(11, chess.WHITE)[0]
    other = next(uci for uci in ("d2d4", "e2e4") if uci != booked)
    fake = FakeAdviser({booked: 0.1, other: 0.9})
    player, _, log = stubbed(chosen=booked, top=[entry(booked, 0.10), entry(other, 0.09)], adviser=fake,
                             options={"engine_veto": 0}, book=11)
    move = player.choose(60.0)
    assert len(fake.calls) == 1 and "eng" in last_line(log) and move.uci() == other  # the adviser may leave the book


def test_a_set_up_move_is_not_the_searchs_own_even_when_the_search_chose_it_too() -> None:
    def black(chosen: str, adviser: FakeAdviser) -> tuple[SearchPlayer, io.StringIO]:
        log = io.StringIO()
        player = SearchPlayer(chess.BLACK, max_particles=200, threads=1, repertoire="slav", log=log,
                              options={"engine_veto": 0})
        player.engine = StubEngine(chosen, [entry("g8f6", 0.10), entry("c7c6", 0.05), entry("d7d5", 0.09)])
        player.adviser = adviser
        board = referee.FowBoard()
        player.observe(referee.observation(board, chess.BLACK))
        board.push_uci("e2e4")
        player.observe(referee.observation(board, chess.BLACK))
        return player, log

    for chosen in ("g8f6", "c7c6"):  # the set-up's c7c6 plays in both cases
        fake = FakeAdviser({"g8f6": 0.9})
        player, log = black(chosen, fake)
        assert player.choose(60.0).uci() == "c7c6" and not fake.calls and "eng" not in last_line(log)
        assert last_line(log)["setup"] == "c7c6"


def sicilian_key(second: str) -> str:
    """The particle after 1.e4 c5 2.Nc3 <second> 3.d4 cxd4, White to move: the pawn on d4 is all White sees of it."""
    board = chess.Board()
    for uci in ("e2e4", "c7c5", "b1c3", second, "d2d4", "c5d4"):
        board.push_uci(uci)
    return key_of(board.fen())


SICILIAN_VIEW = sicilian_key("g8f6").split("/")[0]  # only our own men are read from it
SICILIAN = [(sicilian_key("g8f6"), 0.4), (sicilian_key("b8c6"), 0.3), (sicilian_key("e7e6"), 0.3)]


def test_a_queen_move_onto_a_square_the_belief_has_attacked_is_a_walk_in() -> None:
    """4.Qxd4 loses the queen to a knight on c6 that White cannot see: 3 of v12's and v13's ladder games, all lost."""
    candidates = ["g1e2", "d1d4", "c3d5", "c1d2"]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, SICILIAN, chess.WHITE) == ["d1d4"]
    # d5 is attacked in most of the belief (knight f6, pawn e6), but a knight is not a queen: the adviser's business
    assert "c3d5" not in queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, SICILIAN, chess.WHITE)
    rare = [(sicilian_key("g8f6"), 0.9), (sicilian_key("b8c6"), 0.1)]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, rare, chess.WHITE) == []  # under QUEEN_RISK
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, rare, chess.WHITE, risk=0.1) == ["d1d4"]  # "or more"
    assert queen_walk_ins(candidates, "d1d4", SICILIAN_VIEW, SICILIAN, chess.WHITE) == []  # the search's own move stands
    assert search_bot.QUEEN_RISK == 0.15


def test_walk_ins_are_counted_on_what_can_be_read_and_nothing_is_barred_without_it() -> None:
    candidates = ["g1e2", "d1d4"]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, [("belief", 1.0)], chess.WHITE) == []  # no position at all
    mixed = [("belief", 5.0), (sicilian_key("b8c6"), 0.3), (sicilian_key("g8f6"), 0.7), (sicilian_key("e7e6"), 0.0),
             (sicilian_key("d7d6"), float("nan"))]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, mixed, chess.WHITE) == ["d1d4"]  # 0.3 of the 1.0 readable
    assert queen_walk_ins(candidates, "g1e2", "", SICILIAN, chess.WHITE) == []  # no view: we do not know our queen
    assert queen_walk_ins([], "g1e2", SICILIAN_VIEW, SICILIAN, chess.WHITE) == []
    # the share is of the weight that was read, whatever it sums to (the heaviest 1000 of 40,000 hold far less than 1)
    scaled = [(key, weight * 0.01) for key, weight in SICILIAN]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, scaled, chess.WHITE) == ["d1d4"]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, [(sicilian_key("g8f6"), 0.009),
                                                              (sicilian_key("b8c6"), 0.001)], chess.WHITE) == []
    odd = [(sicilian_key("b8c6"), float("inf")), (sicilian_key("b8c6"), -4.0), (sicilian_key("g8f6"), 1.0)]
    assert queen_walk_ins(candidates, "g1e2", SICILIAN_VIEW, odd, chess.WHITE) == []  # neither counts as weight
    black = sicilian_key("b8c6").split("/")[0]
    # a5 is attacked by nothing of White's; White's own d1d4 is no move of Black's queen
    assert queen_walk_ins(["d8a5", "d1d4"], "g8f6", black, SICILIAN, chess.BLACK) == []
    scandinavian = chess.Board()  # 1.e4 d5 2.exd5: Black's queen takes back on d5, where a knight on c3 would take it
    for uci in ("e2e4", "d7d5", "e4d5"):
        scandinavian.push_uci(uci)
    knight = scandinavian.copy()
    knight.set_piece_at(chess.C3, knight.remove_piece_at(chess.B1))
    belief = [(key_of(scandinavian.fen()), 0.8), (key_of(knight.fen()), 0.2)]
    view = key_of(scandinavian.fen()).split("/")[0]
    assert queen_walk_ins(["d8d5", "g8f6"], "g8f6", view, belief, chess.BLACK) == ["d8d5"]
    assert queen_walk_ins(["d8d5", "g8f6"], "g8f6", view, belief, chess.WHITE) == []  # not White's queen


def test_in_the_set_up_moves_the_adviser_is_not_asked_about_a_queen_walk_in() -> None:
    table = [entry("g1f3", 0.10), entry("d1d4", 0.09), entry("b1c3", 0.08)]
    fake = FakeAdviser({"g1f3": 0.2, "d1d4": 0.9, "b1c3": 0.21})
    player, engine, log = stubbed("g1f3", table, adviser=fake)
    engine.particles = lambda: list(SICILIAN)
    assert player.choose(60.0).uci() == "g1f3"
    assert fake.calls[0]["candidates"] == ["g1f3", "b1c3"]
    assert last_line(log)["eng"]["barred"] == ["d1d4"] and last_line(log)["eng"]["to"] == "g1f3"
    fake.values = {"g1f3": 0.2, "d1d4": 0.1, "b1c3": 0.9}  # the adviser's own choice among the rest still plays
    player.moves = search_bot.SETUP_MOVES - 1  # the last of the set-up's moves
    assert player.choose(60.0).uci() == "b1c3"
    assert fake.calls[1]["candidates"] == ["g1f3", "b1c3"]
    assert last_line(log)["eng"]["barred"] == ["d1d4"] and last_line(log)["eng"]["to"] == "b1c3"
    player.moves = search_bot.SETUP_MOVES  # past the opening the adviser weighs the queen's risk itself, as before
    assert player.choose(60.0).uci() == "b1c3"
    assert fake.calls[2]["candidates"] == ["g1f3", "d1d4", "b1c3"]
    assert last_line(log)["eng"]["to"] == "b1c3" and "barred" not in last_line(log)["eng"]
    fake = FakeAdviser({"g1f3": 0.2, "d1d4": 0.9})  # a belief nobody can read bars nothing
    player, engine, _ = stubbed("g1f3", table, adviser=fake)
    player.choose(60.0)
    assert fake.calls[0]["candidates"] == ["g1f3", "d1d4", "b1c3"]


# ------------------------------------------------------------ a knight goes before a pawn that only the queen covers


def view_after(colour: chess.Color, *moves: str) -> str:
    """What ``colour`` sees after these moves from the start."""
    board = referee.FowBoard()
    for uci in moves:
        board.push(chess.Move.from_uci(uci))
    return referee.observation(board, colour)


OPEN_SICILIAN = view_after(chess.WHITE, "e2e4", "c7c5", "b1c3", "b8c6")  # nothing of Black's is in sight


def test_a_knight_at_home_can_cover_the_square_a_pawn_steps_to_when_only_the_queen_does() -> None:
    """3.d4 cxd4 leaves the queen to take back (4.Qxd4 Nxd4) or the c3 knight to the pawn: 3 points of 9, v13."""
    assert knights_first("d2d4", OPEN_SICILIAN, chess.WHITE) == ["g1e2", "g1f3"]  # not g1h3, not the knight on c3
    assert knights_first("d2d4", START_VIEW, chess.WHITE) == ["g1f3"]  # e2 is taken, b1c3 does not cover d4
    assert knights_first("e2e4", START_VIEW, chess.WHITE) == []  # nobody covers e4: not the queen's to take back on
    assert knights_first("d2d3", START_VIEW, chess.WHITE) == []  # pawns cover d3
    assert knights_first("d2d4", view_after(chess.WHITE, "e2e4", "c7c5", "g1f3", "b8c6"), chess.WHITE) == []  # the knight is there
    assert knights_first("d2d4", view_after(chess.WHITE, "e2e4", "e7e5", "c2c3", "b8c6"), chess.WHITE) == []  # a pawn covers d4
    assert knights_first("d2d4", view_after(chess.WHITE, "e2e4", "c7c5", "f1c4", "b8c6", "c4b3", "g8f6",
                                            "c1e3", "e7e6"), chess.WHITE) == []  # a bishop covers d4
    assert knights_first("e4d5", view_after(chess.WHITE, "e2e4", "d7d5"), chess.WHITE) == []  # a capture is no step
    # nor is taking back on d4 with the queen alone behind the pawn (1.d4 c5 2.c3 cxd4 3.cxd4)
    assert knights_first("c3d4", view_after(chess.WHITE, "d2d4", "c7c5", "c2c3", "c5d4"), chess.WHITE) == []
    # a knight that has left home is not sent back there: after 1.Nh3 nothing at home covers d4
    assert knights_first("d2d4", view_after(chess.WHITE, "g1h3", "e7e5"), chess.WHITE) == []
    lone = ["-"] * 64  # king e3, queen d1, pawn d3, knight g1: the king beside d4 does not count as cover
    for square, symbol in ((chess.E3, "K"), (chess.D1, "Q"), (chess.D3, "P"), (chess.G1, "N")):
        lone[square] = symbol
    assert knights_first("d3d4", "".join(lone), chess.WHITE) == ["g1e2", "g1f3"]
    assert knights_first("d1d4", OPEN_SICILIAN, chess.WHITE) == []  # not a pawn
    assert knights_first("d2d4", "", chess.WHITE) == [] and knights_first("d2d4", OPEN_SICILIAN[:63], chess.WHITE) == []
    assert knights_first("d7d5", OPEN_SICILIAN, chess.WHITE) == []  # no pawn of ours stands there
    black = view_after(chess.BLACK, "g1f3")
    assert knights_first("d7d5", black, chess.BLACK) == ["g8f6"]  # the same for Black
    assert knights_first("d7d5", black, chess.WHITE) == [] and knights_first("d2d4", black, chess.BLACK) == []
    assert search_bot.KNIGHT_MARGIN == 0.15


def test_in_the_set_up_moves_a_knight_goes_before_a_pawn_that_only_the_queen_covers() -> None:
    def white(chosen: str, table: list[dict], moves: int = 2, view: str = OPEN_SICILIAN,
              adviser: FakeAdviser | None = None) -> tuple[SearchPlayer, io.StringIO]:
        player, _, log = stubbed(chosen, table, adviser=adviser)
        player.observe(view)
        player.moves = moves
        return player, log

    table = [entry("d2d4", 0.10), entry("f1c4", 0.09), entry("g1f3", -0.01), entry("g1e2", -0.02)]  # 3.Nf3: 0.11 below
    player, log = white("d2d4", table)
    assert player.tracker.current == OPEN_SICILIAN
    assert player.choose(60.0).uci() == "g1f3"  # the better of the two knight moves
    assert last_line(log)["deferred"] == "d2d4" and last_line(log)["sent"] == "g1f3"
    player.engine.chosen = "f1c4"  # the next turn starts clean
    assert player.choose(60.0).uci() == "f1c4" and "deferred" not in last_line(log)
    better = [entry("d2d4", 0.10), entry("g1f3", -0.02), entry("g1e2", 0.0)]  # the better knight move, whatever its name
    assert white("d2d4", better)[0].choose(60.0).uci() == "g1e2"
    player, log = white("f1c4", table)  # another move than the pawn's: nothing to do
    assert player.choose(60.0).uci() == "f1c4" and "deferred" not in last_line(log)
    far = [entry("d2d4", 0.10), entry("g1f3", -0.08), entry("g1e2", -0.051)]  # more than KNIGHT_MARGIN below the search
    player, log = white("d2d4", far)
    assert player.choose(60.0).uci() == "d2d4" and "deferred" not in last_line(log)
    near = [entry("d2d4", 0.10), entry("g1f3", -0.08), entry("g1e2", -0.04)]  # 0.14 below: near enough
    assert white("d2d4", near)[0].choose(60.0).uci() == "g1e2"
    risky = [entry("d2d4", 0.10), entry("g1f3", 0.10, loss=0.01), entry("g1e2", 0.10, f=0)]  # riskier; not searched to the end
    player, log = white("d2d4", risky)
    assert player.choose(60.0).uci() == "d2d4" and "deferred" not in last_line(log)
    player, log = white("d2d4", table, moves=search_bot.SETUP_MOVES - 1)  # the last of the set-up's moves
    assert player.choose(60.0).uci() == "g1f3"
    player, log = white("d2d4", table, moves=search_bot.SETUP_MOVES)  # past the opening the search plays as before
    assert player.choose(60.0).uci() == "d2d4" and "deferred" not in last_line(log)
    pawn = list(OPEN_SICILIAN)  # a pawn in view on g4 takes on f3: the other knight move goes first
    pawn[chess.G4] = "p"
    player, log = white("d2d4", table, view="".join(pawn))
    assert player.choose(60.0).uci() == "g1e2" and last_line(log)["deferred"] == "d2d4"
    # the adviser's pawn move waits too, and the margin is counted from the search's own choice
    fake = FakeAdviser({"f1c4": 0.2, "d2d4": 0.9})
    player, log = white("f1c4", table, adviser=fake)
    assert player.choose(60.0).uci() == "g1f3"
    assert last_line(log)["eng"]["to"] == "d2d4" and last_line(log)["deferred"] == "d2d4"
    # 0.07 below the adviser's pawn move but 0.17 below the search's own choice: too far
    wide = [entry("f1c4", 0.20), entry("d2d4", 0.10), entry("g1f3", 0.03)]
    player, log = white("f1c4", wide, adviser=FakeAdviser({"f1c4": 0.2, "d2d4": 0.9}))
    assert player.choose(60.0).uci() == "d2d4" and "deferred" not in last_line(log)
    player, log = white("d2d4", [entry("d2d4", 0.10)])  # no knight move in the table: the pawn goes
    assert player.choose(60.0).uci() == "d2d4" and "deferred" not in last_line(log)


def test_a_set_up_move_is_never_deferred_and_trouble_leaves_the_move_standing(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def always(uci: str, view: str, side: chess.Color) -> list[str]:
        asked.append(uci)
        return ["g8f6"]

    monkeypatch.setattr(search_bot, "knights_first", always)
    log = io.StringIO()
    player = SearchPlayer(chess.BLACK, max_particles=200, threads=1, repertoire="triangle", log=log)
    player.engine = StubEngine("g8f6", [entry("g8f6", 0.10), entry("c7c6", 0.05), entry("d7d5", 0.09)])
    player.observe(view_after(chess.BLACK, "e2e4"))
    assert player.choose(60.0).uci() == "c7c6" and not asked and "deferred" not in last_line(log)

    def broken(uci: str, view: str, side: chess.Color) -> list[str]:
        raise RuntimeError("no view")

    monkeypatch.setattr(search_bot, "knights_first", broken)
    table = [entry("d2d4", 0.10), entry("g1f3", 0.09)]
    player, _, log = stubbed("d2d4", table)
    assert player.choose(60.0).uci() == "d2d4" and "deferred" not in last_line(log)
    assert "problem: knight first" in log.getvalue() and player.fallbacks == 0
    monkeypatch.setattr(search_bot, "knights_first", lambda uci, view, side: ["g1g3"])  # no move at all
    player, _, log = stubbed("d2d4", [entry("d2d4", 0.10), entry("g1g3", 0.09)])
    player.choose(60.0)  # the fallback plays, and the line does not claim a knight went first
    assert player.fallbacks == 1 and "deferred" not in last_line(log)


def test_the_player_closes_the_adviser_and_closing_twice_is_safe() -> None:
    fake = FakeAdviser()
    player, _, _ = stubbed(adviser=fake)
    player.close()
    player.close()
    assert fake.closed >= 1
    SearchPlayer(chess.WHITE, max_particles=200, threads=1, log=io.StringIO()).close()  # no adviser: nothing to do


# ------------------------------------------------------------ a second opinion that does not use the belief: the truth head


def second_opinion(player: SearchPlayer, values: dict[str, float] | None = None, error: Exception | None = None,
                   ready: bool = True, exact: bool = False) -> list[list[str]]:
    """Gives the player a second opinion that rates every candidate from ``values`` (0.5 where it says nothing); the
    candidates it is asked about.  ``exact``: answer with ``values`` as they are.  It raises ``error`` when given one."""
    asked: list[list[str]] = []

    def opinion(candidates: list[str]) -> dict[str, float] | None:
        asked.append(list(candidates))
        if error is not None:
            raise error
        if values is None:
            return None
        return dict(values) if exact else {move: values.get(move, 0.5) for move in candidates}

    player._second_opinion = opinion
    player._second_ready = lambda: ready
    return asked


ENGINE_SAYS = {"e2e4": 0.5, "g1f3": 0.7}  # alone, the engine moves from e2e4 to g1f3 (0.2 better, the margin is 0.10)


def test_blend_mixes_the_two_values_of_every_move_by_the_weight() -> None:
    values, second = {"a": 0.2, "b": 0.8}, {"a": 1.0, "b": 0.0, "c": 0.5}
    assert blend(values, second, 0.0) == values and blend(values, second, 0.0) is not values  # a copy, untouched
    assert blend(values, second, 1.0) == {"a": 1.0, "b": 0.0}  # the moves of ``values`` only
    assert blend(values, second, 0.25) == pytest.approx({"a": 0.75 * 0.2 + 0.25 * 1.0, "b": 0.75 * 0.8})
    assert blend(values, second, 0.5) == pytest.approx({"a": 0.6, "b": 0.4})
    assert blend({}, second, 0.5) == {}
    assert values == {"a": 0.2, "b": 0.8} and second == {"a": 1.0, "b": 0.0, "c": 0.5}  # nothing was changed in place


def test_blend_leaves_the_values_alone_without_a_usable_second_opinion() -> None:
    values = {"a": 0.2, "b": 0.8}
    assert blend(values, None, 0.5) == values
    assert blend(values, {"a": 1.0}, 0.5) == values and blend(values, {"a": 1.0}, 0.5) is not values  # b is missing
    assert blend(values, {}, 1.0) == values
    assert blend(values, {"a": 1.0, "b": 0.0}, float("nan")) == values  # a weight that is no number is no weight


def test_blend_clamps_the_weight_to_zero_and_one() -> None:
    values, second = {"a": 0.2, "b": 0.8}, {"a": 1.0, "b": 0.0}
    assert blend(values, second, 1.7) == blend(values, second, 1.0) == {"a": 1.0, "b": 0.0}
    assert blend(values, second, -0.4) == values
    assert blend(values, second, float("inf")) == {"a": 1.0, "b": 0.0}
    assert blend(values, second, float("-inf")) == values


def test_truth_options_stay_with_the_player_and_never_reach_the_search_library(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, rest = split_engine_options({"truth_weight": 0.25, "truth_thin": 0.5, "engine_veto": 0.2, "max_depth": 3})
    assert plan == AdviserPlan(veto=0.2, net=0.25, net_thin=0.5) and rest == {"max_depth": 3}
    assert AdviserPlan().net == 0.0 and AdviserPlan().net_thin == 0.0 and split_engine_options({}) == (AdviserPlan(), {})
    for bad in ({"truth_weight": -0.1}, {"truth_thin": -0.1}, {"truth_weight": float("nan")}, {"truth_thin": float("nan")}):
        with pytest.raises(ValueError):
            split_engine_options(bad)
    asked: list[str] = []
    real = pywrap.SearchEngine.set_option

    def set_option(self, name: str, value: float) -> None:
        asked.append(name)
        real(self, name, value)

    monkeypatch.setattr(pywrap.SearchEngine, "set_option", set_option)
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, budget_scale=0.03, log=log,
                          options={"truth_weight": 0.25, "truth_thin": 0.5, "max_depth": 1})
    player.observe(START_VIEW)
    player.choose(30.0)
    assert "[search_bot] problem" not in log.getvalue() and player.adviser_plan == AdviserPlan(net=0.25, net_thin=0.5)
    assert "max_depth" in asked and not [name for name in asked if name.startswith(("truth_", "engine_"))]
    log = io.StringIO()  # and a bad value costs the adviser plan, as the engine options do
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, log=log,
                          options={"truth_weight": -1, "engine_veto": 0.3, "max_depth": 1})
    assert player.adviser_plan == AdviserPlan() and player.engine.get_option("max_depth") == 1
    assert "[search_bot] problem" in log.getvalue() and "adviser plan" in log.getvalue()


def test_the_networks_weight_in_a_decision_grows_where_the_belief_is_thin() -> None:
    plan = AdviserPlan(net=0.25, net_thin=0.5)
    assert plan.net_weight(0.2) == pytest.approx(0.65)  # 0.25 + 0.5 * (1 - 0.2)
    assert plan.net_weight(1.0) == pytest.approx(0.25) and plan.net_weight(0.0) == pytest.approx(0.75)
    assert AdviserPlan(net=0.8, net_thin=0.5).net_weight(0.2) == 1.0  # never above 1
    assert AdviserPlan(net_thin=0.5).net_weight(0.4) == pytest.approx(0.3) and AdviserPlan().net_weight(0.0) == 0.0
    # a coverage that is no number gives the network no say, as blend treats such a weight
    assert AdviserPlan(net=0.25, net_thin=0.5).net_weight(float("nan")) == 0.0 and AdviserPlan().net_weight(float("nan")) == 0.0
    answer = {"values": dict(ENGINE_SAYS), "used": 3, "coverage": 0.2, "ms": 12.6}
    player, _, log = stubbed(adviser=FakeAdviser(answer=answer), options={"truth_weight": 0.25, "truth_thin": 0.5})
    asked = second_opinion(player, {"g1f3": 0.1})
    player.choose(60.0)
    assert len(asked) == 1 and last_line(log)["eng"]["net"] == 0.65


def test_the_second_opinion_is_blended_into_the_engines_values_before_the_margin_decides() -> None:
    fake = FakeAdviser(ENGINE_SAYS)
    player, _, log = stubbed(adviser=fake, options={"truth_weight": 0.5})
    asked = second_opinion(player, {"e2e4": 0.9, "g1f3": 0.1})  # blended: e2e4 0.70, g1f3 0.40, the rest 0.5
    assert player.choose(60.0).uci() == "e2e4"  # the engine alone would have played g1f3
    assert asked == [fake.calls[0]["candidates"]] == [["e2e4", "d2d4", "g1f3", "a2a3", "h2h3"]]
    assert last_line(log)["eng"] == {"n": 3, "cov": 0.812, "ms": 13, "from": "e2e4", "to": "e2e4", "gain": 0.0, "net": 0.5}
    player, _, log = stubbed(adviser=FakeAdviser(ENGINE_SAYS), options={"truth_weight": 0.5})
    second_opinion(player, {"d2d4": 1.0})  # blended: d2d4 0.75, g1f3 0.60, e2e4 0.50
    assert player.choose(60.0).uci() == "d2d4"
    line = last_line(log)
    assert line["sent"] == "d2d4" and line["fallbacks"] == 0
    assert line["eng"] == {"n": 3, "cov": 0.812, "ms": 13, "from": "e2e4", "to": "d2d4", "gain": 0.25, "net": 0.5}
    player, _, log = stubbed(adviser=FakeAdviser(ENGINE_SAYS), options={"truth_weight": 0.5, "engine_veto": 0.3})
    second_opinion(player, {"d2d4": 1.0})  # the same blend, 0.25 better: under this margin
    assert player.choose(60.0).uci() == "e2e4" and last_line(log)["eng"]["to"] == "e2e4" and last_line(log)["eng"]["net"] == 0.5


def test_with_no_weight_the_second_opinion_is_never_asked_and_the_log_line_has_no_net() -> None:
    cases = ({}, {"truth_weight": 0}, {"truth_thin": 0.5}, {"truth_thin": 0.0, "truth_weight": 0.0})
    for options in cases:  # truth_thin alone counts for nothing where the answer's coverage is 1
        coverage = 1.0 if "truth_thin" in options else 0.812
        fake = FakeAdviser(answer={"values": dict(ENGINE_SAYS), "used": 3, "coverage": coverage, "ms": 12.6})
        player, _, log = stubbed(adviser=fake, options=options)
        asked = second_opinion(player, {"e2e4": 1.0, "g1f3": 0.0})
        assert player.choose(60.0).uci() == "g1f3" and asked == [], options
        eng = last_line(log)["eng"]
        assert "net" not in eng and eng == {"n": 3, "cov": round(coverage, 3), "ms": 13, "from": "e2e4", "to": "g1f3", "gain": 0.2}
    player, _, log = stubbed(adviser=FakeAdviser(ENGINE_SAYS), options={"truth_weight": 0.5})  # the base class has none
    assert player.choose(60.0).uci() == "g1f3" and "net" not in last_line(log)["eng"]
    assert SearchPlayer._second_opinion(player, ["e2e4"]) is None and SearchPlayer._second_ready(player) is False


def test_a_second_opinion_that_raises_leaves_the_engines_values_and_writes_a_problem_line() -> None:
    fake = FakeAdviser(ENGINE_SAYS)
    player, _, log = stubbed(adviser=fake, options={"truth_weight": 0.5})
    asked = second_opinion(player, error=RuntimeError("network blew up"))
    assert player.choose(60.0).uci() == "g1f3" and len(asked) == 1  # the engine alone decides
    line = last_line(log)
    assert line["fallbacks"] == 0 and line["eng"] == {"n": 3, "cov": 0.812, "ms": 13, "from": "e2e4", "to": "g1f3", "gain": 0.2}
    problems = [text for text in log.getvalue().splitlines() if "problem" in text]
    assert len(problems) == 1 and "[search_bot] problem" in problems[0] and "network blew up" in problems[0]


def test_a_second_opinion_that_says_nothing_or_too_little_changes_nothing() -> None:
    for answer, exact in ((None, False), ({"e2e4": 0.9, "g1f3": 0.1}, True)):  # nothing at all; no word on d2d4, a2a3, h2h3
        player, _, log = stubbed(adviser=FakeAdviser(ENGINE_SAYS), options={"truth_weight": 0.5})
        asked = second_opinion(player, answer, exact=exact)
        assert player.choose(60.0).uci() == "g1f3" and len(asked) == 1
        assert "net" not in last_line(log)["eng"] and "problem" not in log.getvalue()


def test_with_no_engine_advice_the_second_opinion_decides_alone_through_the_same_margin() -> None:
    player, search, log = stubbed(adviser=None, options={"truth_weight": 0.3})
    asked = second_opinion(player, {"d2d4": 0.9})  # e2e4 0.5: 0.4 better, past the margin of 0.10
    assert player.choose(60.0).uci() == "d2d4" and asked == [["e2e4", "d2d4", "g1f3", "a2a3", "h2h3"]]
    line = last_line(log)
    eng = line["eng"]
    assert isinstance(eng.pop("ms"), int) and eng == {"n": 0, "cov": 0.0, "from": "e2e4", "to": "d2d4", "gain": 0.4, "net": 1.0}
    assert line["sent"] == "d2d4" and line["fallbacks"] == 0 and "problem" not in log.getvalue()
    assert search.budgets == [pytest.approx(line["budget"], abs=0.002)]  # the search keeps all of its time
    player, _, log = stubbed(adviser=None, options={"truth_weight": 0.3})
    second_opinion(player, {"d2d4": 0.55})  # 0.05 better: under the margin
    assert player.choose(60.0).uci() == "e2e4"
    assert last_line(log)["eng"]["to"] == "e2e4" and last_line(log)["eng"]["gain"] == 0.05 and last_line(log)["eng"]["net"] == 1.0
    player, _, _ = stubbed(adviser=None, options={"truth_weight": 0.3, "engine_veto": 0.0})  # a tie keeps the search's move
    second_opinion(player, {})
    assert player.choose(60.0).uci() == "e2e4"


def test_the_second_opinion_decides_alone_when_the_adviser_is_dead_or_has_nothing_to_say() -> None:
    dead = FakeAdviser(alive=False)
    player, search, log = stubbed(adviser=dead, options={"truth_weight": 0.3})
    second_opinion(player, {"d2d4": 0.9})
    assert player.choose(60.0).uci() == "d2d4" and not dead.calls
    assert last_line(log)["eng"]["net"] == 1.0 and search.budgets[0] == pytest.approx(last_line(log)["budget"], abs=0.002)
    silent = FakeAdviser()
    silent.advise = lambda *args, **kwargs: None  # no particle could be used
    player, search, log = stubbed(adviser=silent, options={"truth_weight": 0.3})
    second_opinion(player, {"d2d4": 0.9})
    assert player.choose(60.0).uci() == "d2d4"
    eng = last_line(log)["eng"]
    assert eng["n"] == 0 and eng["cov"] == 0.0 and eng["from"] == "e2e4" and eng["to"] == "d2d4" and eng["net"] == 1.0
    assert search.budgets[0] == pytest.approx(last_line(log)["budget"] * 0.7, abs=0.002)  # it was asked, so it had its share
    player, _, log = stubbed(adviser=FakeAdviser(alive=False))  # without a weight a dead adviser is as it was: nothing
    asked = second_opinion(player, {"d2d4": 0.9})
    assert player.choose(60.0).uci() == "e2e4" and asked == [] and "eng" not in last_line(log)


def test_the_second_opinion_alone_is_asked_only_when_it_is_there_wanted_and_the_search_chose_the_move() -> None:
    player, search, log = stubbed(adviser=None, options={"truth_weight": 0.3})
    asked = second_opinion(player, {"d2d4": 0.9}, ready=False)  # no truth network
    assert player.choose(60.0).uci() == "e2e4" and asked == [] and "eng" not in last_line(log)
    assert search.budgets[0] == pytest.approx(last_line(log)["budget"], abs=0.002)
    player, _, log = stubbed(adviser=None)  # no weight
    asked = second_opinion(player, {"d2d4": 0.9})
    assert player.choose(60.0).uci() == "e2e4" and asked == [] and "eng" not in last_line(log)
    player, _, log = stubbed(adviser=None, options={"truth_weight": 0.3, "engine_from": 0}, material=-250.0)
    asked = second_opinion(player, {"d2d4": 0.9})  # the search finds us too far behind: the gate is the engine's own
    assert player.choose(60.0).uci() == "e2e4" and asked == [] and "eng" not in last_line(log)
    booked = book_line(11, chess.WHITE)[0]
    player, _, log = stubbed(chosen="a2a3", top=[entry("a2a3", 0.10), entry(booked, 0.10)], adviser=None,
                             options={"truth_weight": 0.3, "engine_veto": 0}, book=11)
    asked = second_opinion(player, {"a2a3": 0.9})  # a book move is not the search's own
    assert player.choose(60.0).uci() == booked and asked == [] and "eng" not in last_line(log)
    player, _, log = stubbed(adviser=None, options={"truth_weight": 0.3})
    asked = second_opinion(player, error=ValueError("no forward pass"))
    assert player.choose(60.0).uci() == "e2e4" and len(asked) == 1 and "eng" not in last_line(log)
    assert "[search_bot] problem" in log.getvalue() and "no forward pass" in log.getvalue()
    player, _, log = stubbed(adviser=None, options={"truth_weight": 0.3})
    player._second_ready = lambda: True  # the base class's own second opinion is none
    assert player.choose(60.0).uci() == "e2e4" and "eng" not in last_line(log)


def test_an_adviser_that_fails_leaves_the_search_move_standing_whatever_the_second_opinion_says() -> None:
    player, _, log = stubbed(adviser=FakeAdviser(error=RuntimeError("engine blew up")),
                             options={"truth_weight": 0.3, "engine_veto": 0})
    asked = second_opinion(player, {"d2d4": 0.9})
    assert player.choose(60.0).uci() == "e2e4" and asked == []
    assert "eng" not in last_line(log) and "problem: engine adviser" in log.getvalue()


def test_a_second_opinion_move_that_is_not_legal_is_not_played() -> None:
    top = [entry("e2e4", 0.10), entry("e2e5", 0.09)]  # e2e5 is no move of the start position
    player, _, log = stubbed(top=top, adviser=None, options={"truth_weight": 0.3, "engine_veto": 0})
    second_opinion(player, {"e2e5": 0.99})
    assert player.choose(60.0).uci() == "e2e4"
    line = last_line(log)
    assert line["fallbacks"] == 0 and "eng" not in line and "problem: engine adviser" in log.getvalue()


# ------------------------------------------------------------ the player with the real search and a real engine


def spy_on_search(player: SearchPlayer) -> list[tuple[float, str]]:
    """(budget, move) of every call the player makes to the library's search."""
    seen: list[tuple[float, str]] = []
    real = player.engine.choose

    def choose(clock: float, budget: float) -> tuple[str, dict]:
        uci, stats = real(clock, budget)
        seen.append((budget, uci))
        return uci, stats

    player.engine.choose = choose
    return seen


def turns(player: SearchPlayer, count: int) -> Iterator[chess.Move]:
    """The player's moves against quiet replies; the caller sees each before it is recorded."""
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.WHITE))
    for _ in range(count):
        move = player.choose(60.0)
        assert move in referee.fow_moves(board)
        yield move
        player.record(move)
        board.push(move)
        player.observe(referee.observation(board, chess.WHITE))
        board.push(next(reply for reply in referee.fow_moves(board) if not board.is_capture(reply)))
        player.observe(referee.observation(board, chess.WHITE))


def real_player(path: str | None, **options: float) -> tuple[SearchPlayer, io.StringIO]:
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=300, threads=1, budget_scale=0.05, log=log,
                          options={"max_depth": 2, **options}, engine_path=path)
    return player, log


def stat_lines(log: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")]


def test_without_an_engine_path_the_player_plays_the_searchs_move_with_its_whole_budget() -> None:
    player, log = real_player(None, engine_veto=0)
    seen = spy_on_search(player)
    played = [move.uci() for move in turns(player, 3)]
    lines = stat_lines(log)
    assert player.adviser is None and played == [uci for _, uci in seen] == [line["sent"] for line in lines]
    assert all("eng" not in line for line in lines) and "problem" not in log.getvalue()
    assert [budget for budget, _ in seen] == [pytest.approx(line["budget"], abs=0.002) for line in lines]


def test_with_an_engine_every_move_is_advised_from_the_best_few_candidates(stockfish: str) -> None:
    player, log = real_player(stockfish, engine_veto=0, engine_moves=4, engine_share=0.4)
    seen = spy_on_search(player)
    for number, move in enumerate(turns(player, 3)):
        decision = player.engine.last_decision()
        searched = seen[number][1]
        best = next(item for item in decision["top"] if item["m"] == searched)
        contenders = sorted((item for item in decision["top"] if item.get("f", 1) and item["l"] <= best["l"]),
                            key=player._score, reverse=True)
        allowed = {item["m"] for item in contenders[:4]} | {searched}
        eng = stat_lines(log)[number]["eng"]
        line = stat_lines(log)[number]
        assert move.uci() in allowed and line["sent"] == move.uci() == eng["to"] and eng["from"] == searched
        assert eng["n"] >= 1 and 0.0 < eng["cov"] <= 1.0 and eng["ms"] >= 0 and eng["gain"] >= 0.0
        assert seen[number][0] == pytest.approx(line["budget"] * 0.6, abs=0.002)  # the search keeps 60%
    assert "problem" not in log.getvalue()
    player.close()
    assert player.adviser.alive is False


def test_a_margin_nothing_reaches_always_keeps_the_searchs_move(stockfish: str) -> None:
    player, log = real_player(stockfish, engine_veto=1.0, engine_moves=20)
    seen = spy_on_search(player)
    played = [move.uci() for move in turns(player, 3)]
    assert played == [uci for _, uci in seen]
    lines = stat_lines(log)
    assert all(line["eng"]["to"] == line["eng"]["from"] == line["sent"] and line["eng"]["n"] >= 1 for line in lines)
    player.close()


def test_a_player_whose_engine_cannot_start_plays_on_with_its_whole_budget() -> None:
    player, log = real_player("/no/such/stockfish", engine_veto=0)
    seen = spy_on_search(player)
    played = [move.uci() for move in turns(player, 2)]
    lines = stat_lines(log)
    assert played == [uci for _, uci in seen] and all("eng" not in line for line in lines)
    assert player.adviser.alive is False and "problem" in log.getvalue()
    assert [budget for budget, _ in seen] == [pytest.approx(line["budget"], abs=0.002) for line in lines]


def test_the_adviser_is_not_consulted_with_the_material_below_the_option(stockfish: str) -> None:
    player, log = real_player(stockfish, engine_veto=0, engine_from=1e6)
    seen = spy_on_search(player)
    played = [move.uci() for move in turns(player, 2)]
    assert played == [uci for _, uci in seen] and all("eng" not in line for line in stat_lines(log))
    player.close()


def test_a_hybrid_player_takes_the_engine_too(stockfish: str) -> None:
    from sprint.bot.hybrid_bot import HybridPlayer

    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, None, seed=3, max_particles=300, threads=1, budget_scale=0.05, log=log,
                          options={"max_depth": 2, "engine_veto": 0, "engine_share": 0.5}, engine_path=stockfish)
    assert player.adviser is not None and player.adviser.alive and player.adviser_plan.share == 0.5
    played = [move.uci() for move in turns(player, 2)]
    lines = stat_lines(log)
    assert [line["sent"] for line in lines] == played and all("eng" in line for line in lines)
    assert "problem" not in log.getvalue()
    player.close()


# --------------------------------------------------------------------------- the bots as programs


def run_bot_once(main, arguments: list[str], monkeypatch: pytest.MonkeyPatch,
                 capsys: pytest.CaptureFixture) -> list[str]:
    """One move through the protocol on the process streams; the stderr lines."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"fow\nw 60 1\n{START_VIEW}\n60\n"))
    main(arguments)
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0] == "ready" and captured.out.splitlines()[1].startswith("move ")
    return captured.err.splitlines()


def count_closes(monkeypatch: pytest.MonkeyPatch) -> list[EngineAdviser]:
    closed: list[EngineAdviser] = []
    real = engine_adviser.EngineAdviser.close

    def close(self: EngineAdviser) -> None:
        closed.append(self)
        real(self)

    monkeypatch.setattr(engine_adviser.EngineAdviser, "close", close)
    return closed


BOT_FLAGS = ["--max-particles", "300", "--threads", "1", "--budget-scale", "0.05", "--option", "max_depth=2",
             "--option", "engine_veto=0"]


def test_the_search_bot_takes_an_engine_on_the_command_line_and_closes_it(
    stockfish: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    closed = count_closes(monkeypatch)
    err = run_bot_once(search_bot.main, ["--engine", stockfish, *BOT_FLAGS], monkeypatch, capsys)
    lines = [json.loads(line) for line in err if line.startswith("{")]
    assert len(lines) == 1 and "eng" in lines[0] and not [line for line in err if "problem" in line]
    assert len(closed) == 1 and closed[0].alive is False  # the process is gone once the game is over
    closed.clear()
    err = run_bot_once(search_bot.main, BOT_FLAGS, monkeypatch, capsys)  # without the flag: no adviser at all
    assert "eng" not in json.loads(err[-1]) and not closed


def test_the_search_bot_closes_the_engine_when_the_game_ends_in_an_error(
    stockfish: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = count_closes(monkeypatch)

    def broken(make_player) -> None:
        make_player(chess.WHITE, 60.0, 1.0)
        raise RuntimeError("the protocol loop failed")

    monkeypatch.setattr(search_bot, "run", broken)
    with pytest.raises(RuntimeError, match="protocol loop"):
        search_bot.main(["--engine", stockfish, *BOT_FLAGS])
    assert len(closed) == 1 and closed[0].alive is False


def test_the_hybrid_bot_takes_an_engine_on_the_command_line_and_closes_it(
    stockfish: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    torch = pytest.importorskip("torch")
    from sprint.bot import hybrid_bot
    from sprint.train.model import FogNet

    torch.manual_seed(0)
    checkpoint = tmp_path / "ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, checkpoint)
    closed = count_closes(monkeypatch)
    err = run_bot_once(hybrid_bot.main, ["--checkpoint", str(checkpoint), "--engine", stockfish, *BOT_FLAGS],
                       monkeypatch, capsys)
    lines = [json.loads(line) for line in err if line.startswith("{")]
    assert len(lines) == 1 and "eng" in lines[0] and not [line for line in err if "problem" in line]
    assert len(closed) == 1 and closed[0].alive is False
    monkeypatch.setattr(search_bot, "run", lambda make: (make(chess.WHITE, 60.0, 1.0), 1 / 0))
    closed.clear()
    with pytest.raises(ZeroDivisionError):
        hybrid_bot.main(["--checkpoint", str(checkpoint), "--engine", stockfish, *BOT_FLAGS])
    assert len(closed) == 1
