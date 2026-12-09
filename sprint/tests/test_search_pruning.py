"""The search's optional pruning: what it must still find, and that it saves work.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_pruning.py

Without the options the alpha-beta inside a particle returns the exact value of its depth-limited
tree.  ``null_reduction`` (a pass, then a shallower search) and ``late_reduction`` (null windows,
late quiet moves a ply short) give that up for depth.
"""
from __future__ import annotations

import chess
import pytest

from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine, debug_search
from sprint.starter_rules import FowBoard
from sprint.tests.test_search_features import random_game

WIN_BOUND = 29000  # eval.hpp: at or above this a king capture is forced
PRUNED = {"null_reduction": 2, "late_reduction": 1}
# Ra8 and the king has nowhere to go: whatever Black plays, the rook takes it.
BACK_RANK = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
# The same threat against the side to move (Rd8 next): only luft or a guard of d8 saves the king.
BACK_RANK_DEFENCE = "6k1/5ppp/8/8/8/8/r7/3R2K1 b - - 0 1"
# Nothing but a free queen to take.
FREE_QUEEN = "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1"


def positions(count: int, plies: int = 24) -> list[str]:
    """Positions out of random games, far enough in for there to be something to capture."""
    fens = []
    for seed in range(count):
        board = FowBoard()
        for uci in random_game(seed, plies):
            board.push(chess.Move.from_uci(uci))
        king = board.king(not board.turn)
        if king is not None and not board.is_attacked_by(board.turn, king):
            fens.append(board.fen())
    return fens


def test_the_table_changes_no_value_of_the_exact_search() -> None:
    for fen in positions(12):
        plain, _ = debug_search(fen, 4)
        tabled, _ = debug_search(fen, 4, table_megabytes=8)
        assert plain == tabled, fen


def test_null_windows_alone_change_no_value() -> None:
    # Below the depths where anything is reduced, the pruned search only searches later moves
    # with a null window first, and a move that beats alpha again in full.
    for fen in positions(12):
        for depth in (1, 2):
            assert debug_search(fen, depth, **PRUNED)[0] == debug_search(fen, depth)[0], (fen, depth)


@pytest.mark.parametrize("depth", [3, 4, 5, 6])
def test_pruning_still_finds_the_forced_win(depth: int) -> None:
    plain, _ = debug_search(BACK_RANK, depth)
    pruned, _ = debug_search(BACK_RANK, depth, **PRUNED)
    assert plain == pruned == 30000 - 2


@pytest.mark.parametrize("depth", [4, 5, 6])
def test_pruning_still_finds_the_only_defence(depth: int) -> None:
    plain, _ = debug_search(BACK_RANK_DEFENCE, depth)
    pruned, _ = debug_search(BACK_RANK_DEFENCE, depth, **PRUNED)
    assert plain > -WIN_BOUND and pruned > -WIN_BOUND


def test_pruning_still_takes_what_is_free() -> None:
    for depth in (3, 4, 5):  # rook takes queen: a rook up, where the exact search ends as well
        pruned, plain = debug_search(FREE_QUEEN, depth, **PRUNED)[0], debug_search(FREE_QUEEN, depth)[0]
        assert pruned > 400 and abs(pruned - plain) <= 30


def test_pruned_values_stay_close_to_the_exact_ones() -> None:
    fens = positions(40)
    close = 0
    for fen in fens:
        plain, _ = debug_search(fen, 4)
        pruned, _ = debug_search(fen, 4, **PRUNED)
        assert (plain >= WIN_BOUND) == (pruned >= WIN_BOUND) or abs(plain) >= WIN_BOUND, fen  # no win invented
        close += abs(plain - pruned) <= 50
    assert close >= 0.8 * len(fens)


def test_pruning_saves_most_of_the_work() -> None:
    fens = positions(10)
    plain = sum(debug_search(fen, 5, table_megabytes=8)[1] for fen in fens)
    pruned = sum(debug_search(fen, 5, table_megabytes=8, **PRUNED)[1] for fen in fens)
    assert pruned < 0.5 * plain


def test_the_engine_takes_the_options_and_gets_deeper_on_the_same_nodes() -> None:
    fen = positions(1, plies=30)[0]
    depths = {}
    for name, options in (("plain", {}), ("pruned", PRUNED)):
        engine = SearchEngine(chess.WHITE if " w " in fen else chess.BLACK, seed=1, max_particles=100, threads=1)
        engine.reset([fen])
        engine.set_option("tt_megabytes", 8)
        engine.set_option("max_nodes", 400_000)
        for option, value in options.items():
            engine.set_option(option, value)
            assert engine.get_option(option) == value
        move, stats = engine.choose(60.0, 60.0)
        board = chess.Board(fen)
        assert chess.Move.from_uci(move) in board.pseudo_legal_moves
        depths[name] = stats["depth"]
    assert depths["pruned"] > depths["plain"]


def test_changing_the_pruning_empties_the_tables() -> None:
    # What a pruned search stored is not what the exact search would have: after switching pruning off
    # on a live engine the values must be the exact search's again.
    fen = positions(1, plies=30)[0]
    side = chess.WHITE if " w " in fen else chess.BLACK

    def table(engine: SearchEngine) -> list:
        engine.choose(60.0, 60.0)
        return [(entry["m"], entry["v"]) for entry in engine.last_decision()["top"]]

    fresh = SearchEngine(side, seed=1, max_particles=100, threads=1)
    fresh.reset([fen])
    for name, value in (("tt_megabytes", 8), ("max_depth", 4)):
        fresh.set_option(name, value)
    exact = table(fresh)
    reused = SearchEngine(side, seed=1, max_particles=100, threads=1)
    reused.reset([fen])
    for name, value in (("tt_megabytes", 8), ("max_depth", 4), *PRUNED.items()):
        reused.set_option(name, value)
    table(reused)
    for name in PRUNED:
        reused.set_option(name, 0)
    assert table(reused) == exact


def test_a_build_from_before_a_function_existed_still_loads() -> None:
    # Bots keep playing on the library they were packaged or pinned with, whatever the wrapper has learned since.
    class OlderBuild:
        def __getattr__(self, name: str) -> object:
            if name == "fowsearch_debug_search":
                raise AttributeError(name)
            return type("Function", (), {})()

    pywrap._declare(OlderBuild())
