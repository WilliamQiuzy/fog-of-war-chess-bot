"""Move choice over a belief: safety, tactics, the hidden-check model, the clock.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider -rP \
        sprint/tests/test_search_choose.py

Environment:
    FOW_CHOOSE_POSITIONS  positions of the timing / legality sweep (default 300)
    FOW_CHOOSE_PARTICLES  belief size in that sweep (default 2000)
    FOW_CHOOSE_THREADS    search threads in that sweep (default 2)
    FOW_CHOOSE_BENCH      positions for the depth / speed benchmark (default 0: skipped);
                          each costs about 15 s per thread count
    FOW_CHOOSE_BENCH_THREADS  thread counts it runs with (default 1,2)

Positions are set up as explicit particle sets (``SearchEngine.reset``); what a
side can see in them, and what loses a king, is always asked of the referee.
"""
from __future__ import annotations

import os
import random
import statistics
import time
from pathlib import Path

import pytest

from sprint.search.pywrap import SearchEngine, SearchError, build_library, capture_moves, library_version
from sprint.search.testkit import POLICIES, chess, key_to_fen, play_reference_game, played_frames, referee

POSITIONS = int(os.environ.get("FOW_CHOOSE_POSITIONS", 300))
PARTICLES = int(os.environ.get("FOW_CHOOSE_PARTICLES", 2000))
THREADS = int(os.environ.get("FOW_CHOOSE_THREADS", 2))
BENCH_POSITIONS = int(os.environ.get("FOW_CHOOSE_BENCH", 0))
BENCH_BUDGETS = (0.1, 1.0, 4.0)
BENCH_THREADS = tuple(int(item) for item in os.environ.get("FOW_CHOOSE_BENCH_THREADS", "1,2").split(","))
# What the benchmark compares: the plain search, the transposition table, and the table
# plus "use a depth that was cut short for the particles it finished".
BENCH_SETUPS = {
    "plain": {"tt_megabytes": 0, "mix_partial_depth": 0, "start_fraction": 1.0},
    "table": {"tt_megabytes": 64, "mix_partial_depth": 0, "start_fraction": 1.0},
    "table+mix": {"tt_megabytes": 64, "mix_partial_depth": 1, "start_fraction": 0.0},
}
SWEEP_BUDGETS = (0.01, 0.05, 0.2)
MAX_OVERSHOOT_SECONDS = 0.25  # generous: the machine is shared
LONG = 60.0  # a budget that never binds; depth is limited by max_depth instead

# White rook on e2 shields the king from the rook on e8; the queen on a2 is bait.
# The three particles differ only on squares White cannot see.
PINNED = (
    "4r2k/8/8/8/8/8/q3R3/4K3 w - - 0 1",
    "1n2r2k/8/8/8/8/8/q3R3/4K3 w - - 0 1",
    "2n1r2k/8/8/8/8/8/q3R3/4K3 w - - 0 1",
)
# A queen that nothing defends, wherever the black king is hiding.
FREE_QUEEN = (
    "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1",
    "6k1/8/8/3q4/8/8/8/3RK3 w - - 0 1",
    "1k6/8/8/3q4/8/8/8/3RK3 w - - 0 1",
)
# Qd3-d8 attacks the king on g8 along the back rank but stops defending the
# knight on h7, which the king then takes: a knight lost if Black knows.
# In HIDDEN no black piece can move to d8, so Black does not see the queen;
# in VISIBLE the bishop on e7 does (and takes it).
HIDDEN_CHECK = "6k1/pbp2ppN/8/q7/8/3QP3/5PPP/6K1 w - - 0 1"
VISIBLE_CHECK = "6k1/p1p1bppN/8/q7/8/3QP3/5PPP/6K1 w - - 0 1"
CHECK = "d3d8"
# The same idea with colours reversed, for the black side of the code.
HIDDEN_CHECK_BLACK = "6k1/5ppp/3qp3/8/Q7/8/PBP2PPn/6K1 b - - 0 1"
CHECK_BLACK = "d6d1"


# The queen can take the pawn on d5.  Nothing guards it in the first position; in the second a
# bishop White cannot see does, and the queen goes for a pawn.
PAWN_FREE = "r1b5/7k/8/3p4/8/8/8/3Q2K1 w - - 0 1"
PAWN_GUARDED = "r7/1b5k/8/3p4/8/8/8/3Q2K1 w - - 0 1"
PAWN = "d1d5"


# d2-d3 (or d4) opens the bishop's diagonal onto the rook on h6, which Black cannot know: nothing of
# Black's can move to c1.  In the second position the rook is on h8 instead; in the third a rook on
# c8 sees the bishop.  White sees the same in the first two.
STALK = "6k1/8/7r/8/8/8/3P4/2B3K1 w - - 0 1"
STALK_ELSEWHERE = "6kr/8/8/8/8/8/3P4/2B3K1 w - - 0 1"
STALK_SEEN = "2r3k1/8/7r/8/8/8/3P4/2B3K1 w - - 0 1"


@pytest.fixture(scope="session", autouse=True)
def library() -> Path:
    return build_library()


def _engine(fens, white: bool = True, weights=None, **options: float) -> SearchEngine:
    engine = SearchEngine(white, seed=1, max_particles=100_000)
    engine.reset(list(fens), weights)
    for name, value in options.items():
        engine.set_option(name, value)
    return engine


def _moves(engine: SearchEngine) -> dict[str, dict]:
    return {entry["m"]: entry for entry in engine.last_decision()["top"]}


def _loses_king(fen: str, uci: str) -> bool:
    """After the move the opponent, now to move, attacks the mover's king."""
    board = referee.FowBoard(fen)
    mover = board.turn
    board.push_uci(uci)
    king = board.king(mover)
    return king is None or board.is_attacked_by(not mover, king)


def _legal(fen: str) -> set[str]:
    return {move.uci() for move in referee.fow_moves(referee.FowBoard(fen))}


def _sees(fen: str, uci: str, square: int) -> bool:
    """Whether the side that did not move sees ``square`` after the move."""
    board = referee.FowBoard(fen)
    board.push_uci(uci)
    return referee.observation(board, board.turn)[square] != "?"


# --------------------------------------------------------------------------- safety


def test_fixture_particles_look_alike_to_the_side_to_move() -> None:
    for fens, white in ((PINNED, True), (FREE_QUEEN, True), ((HIDDEN_CHECK, VISIBLE_CHECK), True)):
        views = {referee.observation(referee.FowBoard(fen), white) for fen in fens}
        assert len(views) == 1, fens
        assert len({frozenset(_legal(fen)) for fen in fens}) == 1


@pytest.mark.parametrize("budget", [0.0, 0.02, 0.5])
@pytest.mark.parametrize("loss_rule", [1, 0])
def test_never_plays_a_move_that_loses_in_every_particle(budget: float, loss_rule: int) -> None:
    legal = _legal(PINNED[0])
    losing = {uci for uci in legal if all(_loses_king(fen, uci) for fen in PINNED)}
    safe = {uci for uci in legal if not any(_loses_king(fen, uci) for fen in PINNED)}
    assert "e2a2" in losing and len(losing) >= 6 and {"e2e8", "e1d1"} <= safe
    with _engine(PINNED, loss_rule=loss_rule) as engine:
        uci, stats = engine.choose(100.0, budget)
        table = _moves(engine)
        assert set(table) == legal
        assert all(table[move]["l"] == pytest.approx(1.0) for move in losing)
        assert all(table[move]["l"] == 0.0 for move in safe)
        if budget > 0 or loss_rule == 1:  # without any search only the loss rule protects
            assert uci in safe, (uci, stats)
    with _engine(PINNED, loss_rule=loss_rule, max_depth=3) as engine:
        assert engine.choose(100.0, LONG)[0] == "e2e8"  # takes the rook, with check


def test_immediate_loss_is_the_weight_of_the_losing_particles() -> None:
    # In the second particle a knight on h3, unseen, covers f2: Kf2 loses there and only there.
    fens = (PINNED[0], "4r2k/8/8/8/8/7n/q3R3/4K3 w - - 0 1")
    assert referee.observation(referee.FowBoard(fens[0]), True) == referee.observation(referee.FowBoard(fens[1]), True)
    assert not _loses_king(fens[0], "e1f2") and _loses_king(fens[1], "e1f2")
    with _engine(fens, weights=[3.0, 1.0]) as engine:
        engine.choose(100.0, 0.05)
        table = _moves(engine)
        assert table["e1f2"]["l"] == pytest.approx(0.25)
        assert table["e1d1"]["l"] == 0.0 and table["e2a2"]["l"] == pytest.approx(1.0)


def test_loss_tolerance_decides_between_safety_and_value() -> None:
    # Kf2 is safe in 3 of 4 particles; everything else safe is worth the same.  With a
    # tolerance of 0 the 25% risk is never taken, whatever the values say.
    fens = (PINNED[0], "4r2k/8/8/8/8/7n/q3R3/4K3 w - - 0 1")
    with _engine(fens, weights=[3.0, 1.0], loss_tolerance=0.0, max_depth=2) as engine:
        uci, _ = engine.choose(100.0, LONG)
        assert _moves(engine)[uci]["l"] == 0.0


def test_outside_risk_is_ignored_until_it_is_given_a_strength() -> None:
    with _engine((PINNED[0],), loss_tolerance=0.0, max_depth=2) as engine:
        first, _ = engine.choose(100.0, LONG)
        engine.set_root_risk({first: 0.9})
        again, _ = engine.choose(100.0, LONG)
        assert again == first
        entry = _moves(engine)[first]
        assert entry["o"] == pytest.approx(0.9) and entry["c"] == entry["l"] == 0.0


def test_outside_risk_rules_out_a_move_the_belief_calls_safe() -> None:
    # One particle, so the belief sees no danger in the move it likes best; the network does.
    with _engine((PINNED[0],), loss_tolerance=0.0, max_depth=2, risk_strength=0.5) as engine:
        first, _ = engine.choose(100.0, LONG)
        assert _moves(engine)[first]["o"] == -1.0  # no outside risk was given
        engine.set_root_risk({first: 0.8})
        second, _ = engine.choose(100.0, LONG)
        table = _moves(engine)
        assert second != first
        assert table[first]["l"] == 0.0 and table[first]["c"] == pytest.approx(0.4)  # 0.5 * 0 + 0.5 * 0.8
        assert table[second]["c"] == 0.0 and table[second]["o"] == -1.0


def test_outside_risk_is_blended_with_the_particles_and_then_forgotten() -> None:
    # Kf2 loses in the particle with a quarter of the weight.
    fens = (PINNED[0], "4r2k/8/8/8/8/7n/q3R3/4K3 w - - 0 1")
    with _engine(fens, weights=[3.0, 1.0], risk_strength=0.25) as engine:
        engine.set_root_risk({"e1f2": 0.65, "e1d1": 0.0})
        engine.choose(100.0, 0.05)
        table = _moves(engine)
        assert table["e1f2"]["l"] == pytest.approx(0.25)
        assert table["e1f2"]["c"] == pytest.approx(0.75 * 0.25 + 0.25 * 0.65)
        assert table["e1d1"]["o"] == 0.0 and table["e1d1"]["c"] == 0.0
        engine.set_root_risk(None)
        engine.choose(100.0, 0.05)
        assert _moves(engine)["e1f2"]["o"] == -1.0


def test_caution_prices_a_reply_that_checks_from_the_fog() -> None:
    # After d2d3 the bishop can check from a5, a square White does not see; after h2h3 the pawn still blocks.
    fen = "7k/8/1b6/8/8/8/3P3P/4K3 w - - 0 1"
    board = referee.FowBoard(fen)
    board.push_uci("d2d3")
    board.push_uci("b6a5")
    assert board.is_attacked_by(False, board.king(True)) and referee.observation(board, True)[chess.A5] == "?"
    gaps = {}
    for caution in (0.0, 0.3):
        with _engine((fen,), max_depth=3, caution=caution) as engine:
            engine.choose(100.0, LONG)
            table = _moves(engine)
            gaps[caution] = table["h2h3"]["v"] - table["d2d3"]["v"]
    assert gaps[0.3] > gaps[0.0] + 0.15


def test_caution_stands_down_while_the_king_may_already_be_attacked() -> None:
    # White is in check from the rook in one of two equally likely worlds: getting out comes first, and
    # the values are the ones the search gives without caution.
    fens = ("7k/8/1b6/8/8/8/3P3P/r3K3 w - - 0 1", "7k/8/1b6/8/8/8/3P3P/4K3 w - - 0 1")
    assert referee.observation(referee.FowBoard(fens[0]), True) == referee.observation(referee.FowBoard(fens[1]), True)
    tables = []
    for caution in (0.0, 0.3):
        with _engine(fens, max_depth=3, caution=caution) as engine:
            engine.choose(100.0, LONG)
            tables.append({move: entry["v"] for move, entry in _moves(engine).items()})
    assert tables[0] == tables[1]


def test_exposure_scale_decides_how_much_an_open_king_costs() -> None:
    # The white king must leave the first rank.  Ke2 and Kf2 keep the same material; they differ in how
    # many open lines reach the king, so the gap between their values moves with the weight of exposure.
    fen = "3q2k1/5ppp/8/8/8/8/6PP/r4K1R w - - 0 1"
    values = {}
    for scale in (0.0, 1.0, 4.0):
        with _engine((fen,), max_depth=1, exposure_scale=scale) as engine:
            engine.choose(100.0, LONG)
            table = _moves(engine)
            values[scale] = table["f1e2"]["v"] - table["f1f2"]["v"]
    assert values[4.0] != values[1.0] != values[0.0]  # the option reaches the evaluation
    with _engine((fen,)) as engine:
        assert engine.get_option("exposure_scale") == 1.0


def test_risk_rule_one_takes_the_larger_of_the_two_estimates() -> None:
    # Kf2 loses in a quarter of the belief.  Whichever estimate is higher counts, scaled outside risk included.
    fens = (PINNED[0], "4r2k/8/8/8/8/7n/q3R3/4K3 w - - 0 1")
    with _engine(fens, weights=[3.0, 1.0], risk_rule=1, risk_strength=1.0) as engine:
        engine.set_root_risk({"e1f2": 0.1, "e1d1": 0.4})
        engine.choose(100.0, 0.05)
        table = _moves(engine)
        assert table["e1f2"]["c"] == pytest.approx(0.25)  # the particles know better
        assert table["e1d1"]["l"] == 0.0 and table["e1d1"]["c"] == pytest.approx(0.4)  # the network knows better
        engine.set_option("risk_strength", 0.5)
        engine.set_root_risk({"e1d1": 0.4})
        engine.choose(100.0, 0.05)
        assert _moves(engine)["e1d1"]["c"] == pytest.approx(0.2)


def test_risk_rule_two_ranks_the_moves_the_belief_allows_and_never_readmits_one_it_excludes() -> None:
    # Kf2 loses in a quarter of the belief, so with no tolerance it stays excluded whatever the network says.
    fens = (PINNED[0], "4r2k/8/8/8/8/7n/q3R3/4K3 w - - 0 1")
    with _engine(fens, weights=[3.0, 1.0], loss_tolerance=0.0, max_depth=2, risk_rule=2, risk_strength=1.0) as engine:
        first, _ = engine.choose(100.0, LONG)
        safe = {move for move, entry in _moves(engine).items() if entry["l"] == 0.0}
        assert first in safe and len(safe) > 1
        engine.set_root_risk({**{move: 0.9 for move in safe}, "e1f2": 0.0})
        again, _ = engine.choose(100.0, LONG)
        table = _moves(engine)
        assert again in safe  # the network calling Kf2 safe does not bring it back
        assert table["e1f2"]["c"] == pytest.approx(0.25) and table[again]["c"] == 0.0
        engine.set_option("risk_strength", 3.0)
        engine.set_root_risk({first: 1.0})  # three units off the favourite's score: any other allowed move wins
        second, _ = engine.choose(100.0, LONG)
        assert second in safe and second != first


def test_a_move_the_opponent_cannot_see_is_also_met_by_the_reply_it_would_have_played_anyway() -> None:
    """d2-d3 opens the bishop onto the rook on h6, which cannot move; nothing of Black's sees c1.  A Black that
    knew would push g6-g5 and give up a pawn instead; one that does not know plays what it would have played."""
    fen = "k7/7p/6pr/7p/7P/8/3P4/2B3K1 w - - 0 1"
    board = referee.FowBoard(fen)
    before = referee.observation(board, chess.BLACK)
    board.push_uci("d2d3")
    board.turn = chess.BLACK
    assert referee.observation(board, chess.BLACK) == before  # Black sees no difference

    def values(unaware: float) -> dict[str, float]:
        engine = _engine([fen], max_depth=3, unaware=unaware)
        engine.choose(LONG, LONG)
        return {uci: entry["v"] for uci, entry in _moves(engine).items()}

    knowing, half, blind = values(0.0), values(0.5), values(1.0)
    assert blind["d2d3"] > knowing["d2d3"] + 0.2  # the rook is worth far more than the pawn
    assert half["d2d3"] == pytest.approx((knowing["d2d3"] + blind["d2d3"]) / 2, abs=1e-3)  # a plain blend
    for uci in knowing:  # never worth less than against the best reply
        assert blind[uci] >= knowing[uci] - 1e-6
    assert blind["g1f1"] == pytest.approx(knowing["g1f1"], abs=0.05)  # unseen as well, but it threatens nothing


def test_aversion_can_grow_with_a_lead_and_shrink_with_a_deficit() -> None:
    """Ahead, a gamble risks what is already won; behind, there is less to lose."""
    ahead = ("r1b5/7k/8/3p4/8/8/8/3Q1RK1 w - - 0 1", "r7/1b5k/8/3p4/8/8/8/3Q1RK1 w - - 0 1")  # the fixture plus a rook
    behind = ("r1b4n/7k/8/3p4/8/8/8/3Q2K1 w - - 0 1", "r6n/1b5k/8/3p4/8/8/8/3Q2K1 w - - 0 1")  # ... plus a knight of theirs
    for fens in (ahead, behind):
        assert referee.observation(referee.FowBoard(fens[0]), chess.WHITE) == referee.observation(
            referee.FowBoard(fens[1]), chess.WHITE)

    def discount(fens, slope: float) -> float:
        """How much aversion 2 takes off the risky capture's mean value."""
        values = []
        for aversion in (0.0, 2.0):
            engine = _engine(fens, weights=[0.9, 0.1], max_depth=2, aversion=aversion, aversion_slope=slope, trust=0.0)
            engine.choose(LONG, LONG)
            values.append(_moves(engine)[PAWN]["v"])
        return values[0] - values[1]

    assert discount(ahead, 1.0) > discount(ahead, 0.0) + 0.01 > 0.01
    assert 0.0 < discount(behind, 1.0) < discount(behind, 0.0) - 0.005


def test_a_hidden_attack_on_a_piece_is_worth_what_the_opponent_may_overlook() -> None:
    assert referee.observation(referee.FowBoard(STALK), chess.WHITE) == referee.observation(
        referee.FowBoard(STALK_ELSEWHERE), chess.WHITE)

    def run(fens, strength: float, weights=None) -> tuple[str, dict[str, dict]]:
        engine = _engine(fens, weights=weights, max_depth=2, stalk_strength=strength)
        move, _ = engine.choose(LONG, LONG)
        return move, _moves(engine)

    _, plain = run([STALK], 0.0)
    assert plain["d2d3"]["s"] == 0.0  # not looked at without a strength
    chosen, table = run([STALK], 0.3)
    assert chosen in ("d2d3", "d2d4")
    assert table["d2d3"]["s"] == pytest.approx(500.0) and table["g1f1"]["s"] == 0.0  # a rook nobody guards
    assert table["d2d3"]["v"] == pytest.approx(plain["d2d3"]["v"])  # the value itself is the search's, as before
    assert table["d2d3"]["q"] - table["d2d3"]["v"] == pytest.approx(0.3 * 500.0 / 600.0, abs=0.02)
    _, mixed = run([STALK, STALK_ELSEWHERE], 0.3, weights=[0.5, 0.5])
    assert mixed["d2d3"]["s"] == pytest.approx(250.0)  # only where the rook stands on the diagonal
    _, seen = run([STALK_SEEN], 0.3)
    assert seen["d2d3"]["s"] == 0.0  # the rook on c8 sees the bishop: no surprise to count on
    # A guarded piece is worth only what is left after it is taken back: rook for bishop here ...
    _, guarded = run(["6k1/6p1/7r/8/8/8/3P4/2B3K1 w - - 0 1"], 0.3)
    assert guarded["d2d3"]["s"] == pytest.approx(500.0 - 330.0)
    # ... and nothing when the piece that would take is the dearer one (a queen for a guarded knight).
    _, dear = run(["6k1/6p1/7n/8/8/8/3P4/2Q3K1 w - - 0 1"], 0.3)
    assert dear["d2d3"]["s"] == 0.0


def test_aversion_fixture_is_what_it_claims() -> None:
    assert referee.observation(referee.FowBoard(PAWN_FREE), chess.WHITE) == referee.observation(
        referee.FowBoard(PAWN_GUARDED), chess.WHITE)
    for fen, recaptured in ((PAWN_FREE, False), (PAWN_GUARDED, True)):
        board = referee.FowBoard(fen)
        board.push_uci(PAWN)
        assert any(move.to_square == chess.D5 for move in referee.fow_moves(board)) == recaptured


def test_aversion_weighs_the_particles_where_the_move_goes_wrong_more() -> None:
    def values(aversion: float, weights=(0.9, 0.1), fens=(PAWN_FREE, PAWN_GUARDED)) -> dict[str, float]:
        engine = _engine(fens, weights=list(weights), max_depth=2, aversion=aversion)
        engine.choose(LONG, LONG)
        return {uci: entry["v"] for uci, entry in _moves(engine).items()}

    mean, mild, averse = values(0.0), values(1.0), values(4.0)
    assert mean[PAWN] > mean["g1f1"]  # nine times in ten a pawn for nothing: better than a king move
    assert averse[PAWN] < averse["g1f1"]  # ... unless the tenth time counts for more
    for uci in mean:  # never a higher value, and lower the more the particles disagree
        assert averse[uci] <= mild[uci] + 1e-9 and mild[uci] <= mean[uci] + 1e-9
    assert mean[PAWN] - averse[PAWN] > 0.1 > mean["g1f1"] - averse["g1f1"]
    # Particles that agree leave nothing to be averse to.
    alone, alone_averse = values(0.0, (1.0,), (PAWN_FREE,)), values(4.0, (1.0,), (PAWN_FREE,))
    assert alone.keys() == alone_averse.keys() and all(abs(alone[uci] - alone_averse[uci]) < 1e-6 for uci in alone)


@pytest.mark.parametrize("risk", [{"e1f2": 1.5}, {"e1f2": float("nan")}, {"zz": 0.1}])
def test_malformed_outside_risk_is_refused(risk: dict) -> None:
    with _engine((PINNED[0],)) as engine:
        with pytest.raises(SearchError):
            engine.set_root_risk(risk)


# --------------------------------------------------------------------------- finalists


def test_without_finalists_every_move_stays_in_the_running() -> None:
    with _engine(FREE_QUEEN, max_depth=4) as engine:
        engine.choose(100.0, LONG)
        assert all(entry["f"] == 1 for entry in _moves(engine).values())


def test_finalists_are_the_best_moves_of_depth_two_and_the_choice_is_among_them() -> None:
    with _engine(FREE_QUEEN, max_depth=2, prior_bonus=0.0) as engine:
        engine.choose(100.0, LONG)
        shallow = _moves(engine)
    ranked = sorted(shallow, key=lambda move: -shallow[move]["v"])
    with _engine(FREE_QUEEN, max_depth=4, prior_bonus=0.0, finalists=3) as engine:
        uci, stats = engine.choose(100.0, LONG)
        table = _moves(engine)
        kept = {move for move, entry in table.items() if entry["f"] == 1}
        assert stats["depth"] == 4 and len(kept) == 3 and uci in kept
        assert all(shallow[move]["v"] >= shallow[ranked[3]]["v"] for move in kept)  # ties aside, the top three
        for move, entry in table.items():  # a move that was dropped keeps the value it had at depth two
            if move not in kept:
                assert entry["v"] == pytest.approx(shallow[move]["v"])
        assert uci == max(kept, key=lambda move: table[move]["v"])
    with _engine(FREE_QUEEN, max_depth=2, finalists=3) as engine:  # nothing is narrowed before depth three
        engine.choose(100.0, LONG)
        assert all(entry["f"] == 1 for entry in _moves(engine).values())


def test_finalists_never_include_a_move_the_loss_rule_excludes() -> None:
    legal = _legal(PINNED[0])
    losing = {uci for uci in legal if all(_loses_king(fen, uci) for fen in PINNED)}
    with _engine(PINNED, max_depth=3, finalists=len(legal) - 1) as engine:
        uci, _ = engine.choose(100.0, LONG)
        kept = {move for move, entry in _moves(engine).items() if entry["f"] == 1}
        assert kept and not (kept & losing) and uci in kept


def test_narrowing_spends_less_time_on_the_same_depth() -> None:
    def nodes(finalists: int) -> int:
        with _engine(FREE_QUEEN, max_depth=4, finalists=finalists) as engine:
            return engine.choose(100.0, LONG)[1]["nodes"]
    assert nodes(2) < 0.6 * nodes(0)


# --------------------------------------------------------------------------- tactics


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_takes_a_free_piece(depth: int) -> None:
    with _engine(FREE_QUEEN, max_depth=depth) as engine:
        uci, stats = engine.choose(100.0, LONG)
        table = _moves(engine)
        assert uci == "d1d5" and stats["depth"] == depth
        assert all(table["d1d5"]["v"] > entry["v"] + 0.3 for move, entry in table.items() if move != "d1d5")


def test_prefers_the_capture_even_without_time_to_search() -> None:
    with _engine(FREE_QUEEN) as engine:
        uci, stats = engine.choose(100.0, 0.0)
        assert uci == "d1d5" and stats["depth"] == 0


def test_quiescence_moves_are_exactly_the_captures_and_queening_pushes() -> None:
    """gen_captures is the one move generator written outside the verified engine."""
    positions = 0
    seen = {"en_passant": 0, "promotion_capture": 0, "queening_push": 0}
    for index, name in enumerate(("en_passant", "promotion", "mixed", "corner_capture", "castle", "uniform_safe") * 5):
        moves, frames, _, _ = play_reference_game(POLICIES[name], f"captures:{index}")
        board = referee.FowBoard()
        for ply in range(len(moves) + 1):
            wanted = set()
            for move in referee.fow_moves(board):
                if board.is_capture(move) and move.promotion in (None, chess.QUEEN, chess.KNIGHT):
                    wanted.add(move.uci())
                    seen["en_passant"] += board.is_en_passant(move)
                    seen["promotion_capture"] += move.promotion is not None
                elif move.promotion == chess.QUEEN:
                    wanted.add(move.uci())
                    seen["queening_push"] += 1
            got = capture_moves(board.fen(en_passant="fen"))
            assert len(got) == len(set(got)) and set(got) == wanted, (board.fen(), sorted(got), sorted(wanted))
            positions += 1
            if ply < len(moves):
                board.push_uci(moves[ply])
    print(f"capture generator: {positions} positions, {seen}")
    assert positions > 2000 and all(seen.values()), seen


# --------------------------------------------------------------------------- hidden check


def test_hidden_check_fixture_is_what_it_claims() -> None:
    assert not _sees(HIDDEN_CHECK, CHECK, chess.D8) and _sees(VISIBLE_CHECK, CHECK, chess.D8)
    assert not _sees(HIDDEN_CHECK_BLACK, CHECK_BLACK, chess.D1)
    for fen, check in ((HIDDEN_CHECK, CHECK), (VISIBLE_CHECK, CHECK), (HIDDEN_CHECK_BLACK, CHECK_BLACK)):
        board = referee.FowBoard(fen)
        mover = board.turn
        board.push_uci(check)
        assert board.is_attacked_by(mover, board.king(not mover))  # it is a check
        assert not board.is_attacked_by(not mover, board.king(mover))  # and not suicide


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize(("fen", "white", "check"), [(HIDDEN_CHECK, True, CHECK), (HIDDEN_CHECK_BLACK, False, CHECK_BLACK)])
def test_finds_the_hidden_check_when_it_trusts_the_fog(depth: int, fen: str, white: bool, check: str) -> None:
    with _engine([fen], white, trust=0.5, max_depth=depth) as engine:
        uci, _ = engine.choose(100.0, LONG)
        trusting = _moves(engine)
        assert uci == check and trusting[check]["h"] == pytest.approx(1.0)
    with _engine([fen], white, trust=0.0, max_depth=depth) as engine:
        uci, _ = engine.choose(100.0, LONG)
        careful = _moves(engine)
        assert uci != check  # under plain minimax the check just loses the knight
        assert careful[check]["v"] < -0.2 < 0.1 < trusting[check]["v"]
        quiet = [move for move in careful if careful[move]["h"] == 0.0]
        assert all(careful[move]["v"] == pytest.approx(trusting[move]["v"], abs=1e-4) for move in quiet)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_prefers_the_solid_move_when_the_check_is_visible(depth: int) -> None:
    values = {}
    for trust in (0.5, 0.0):
        with _engine([VISIBLE_CHECK], trust=trust, max_depth=depth) as engine:
            uci, _ = engine.choose(100.0, LONG)
            table = _moves(engine)
            assert uci != CHECK and table[CHECK]["h"] == 0.0
            assert not _loses_king(VISIBLE_CHECK, uci)
            values[trust] = table
    # Trust changes nothing when the opponent sees the attacker.
    assert values[0.5][CHECK]["v"] == values[0.0][CHECK]["v"] < -0.8
    assert values[0.5] == values[0.0]


def test_hidden_check_value_grows_with_trust_and_mixes_over_particles() -> None:
    seen = []
    for trust in (0.0, 0.25, 0.5, 1.0):
        with _engine([HIDDEN_CHECK], trust=trust, max_depth=2) as engine:
            engine.choose(100.0, LONG)
            seen.append(_moves(engine)[CHECK]["v"])
    assert seen == sorted(seen) and seen[-1] > 0.8  # an unaware opponent almost always loses the king
    assert seen[2] == pytest.approx((seen[0] + seen[3]) / 2, abs=1e-3)  # the blend is linear in trust
    with _engine([HIDDEN_CHECK, VISIBLE_CHECK], weights=[1.0, 3.0], max_depth=2) as engine:
        uci, _ = engine.choose(100.0, LONG)
        table = _moves(engine)
        assert table[CHECK]["h"] == pytest.approx(0.25)
        assert uci != CHECK  # visible, and losing the queen, in three particles out of four


def test_a_hidden_check_that_captures_can_be_trusted_less() -> None:
    """The opponent sees its piece go: on the ladder such checks win the king half as often as quiet ones."""
    fen = "3n2k1/pbp2ppN/8/q7/8/3QP3/5PPP/6K1 w - - 0 1"  # as HIDDEN_CHECK, with a knight to take on d8
    assert not _sees(fen, CHECK, chess.D8)

    def value(**options: float) -> float:
        with _engine([fen], max_depth=2, **options) as engine:
            engine.choose(100.0, LONG)
            return _moves(engine)[CHECK]["v"]

    wary, trusting = value(trust=0.0), value(trust=0.5)
    assert trusting > wary + 0.1
    assert value(trust=0.5, trust_capture=0.0) == pytest.approx(wary, abs=1e-6)
    assert value(trust=0.0, trust_capture=0.5) == pytest.approx(trusting, abs=1e-6)
    assert value(trust=0.5, trust_capture=-1.0) == pytest.approx(trusting, abs=1e-6)  # the default: no difference
    with _engine([HIDDEN_CHECK], max_depth=2, trust=0.5, trust_capture=0.0) as engine:  # a quiet check is unaffected
        engine.choose(100.0, LONG)
        quiet = _moves(engine)[CHECK]["v"]
    with _engine([HIDDEN_CHECK], max_depth=2, trust=0.5) as engine:
        engine.choose(100.0, LONG)
        assert _moves(engine)[CHECK]["v"] == pytest.approx(quiet, abs=1e-6)


def test_a_hidden_check_by_a_piece_the_opponent_was_looking_at_can_be_trusted_less() -> None:
    """It sees the piece gone and looks for it: among teams rated 1600+ a quiet check from the fog won the king
    33% of the time when the checker had been out of view, 10% when the checked side had been looking at it."""
    fen = "6k1/pbp2ppN/8/q2Q4/8/4P3/5PPP/6K1 w - - 0 1"  # as HIDDEN_CHECK, the queen where Black's bishop and queen see it
    move = "d5d8"
    assert referee.observation(referee.FowBoard(fen), False)[chess.D5] == "Q" and not _sees(fen, move, chess.D8)

    def value(position: str = fen, uci: str = move, **options: float) -> float:
        with _engine([position], max_depth=2, **options) as engine:
            engine.choose(100.0, LONG)
            return _moves(engine)[uci]["v"]

    wary, trusting = value(trust=0.0), value(trust=0.5)
    assert trusting > wary + 0.1
    assert value(trust=0.5, trust_seen=0.0) == pytest.approx(wary, abs=1e-6)
    assert value(trust=0.0, trust_seen=0.5) == pytest.approx(trusting, abs=1e-6)
    assert value(trust=0.5, trust_seen=-1.0) == pytest.approx(trusting, abs=1e-6)  # the default: no difference
    # a checker that comes out of the fog is unaffected
    assert value(HIDDEN_CHECK, CHECK, trust=0.5, trust_seen=0.0) == pytest.approx(value(HIDDEN_CHECK, CHECK, trust=0.5), abs=1e-6)


# --------------------------------------------------------------------------- root prior, options, determinism


def test_root_prior_breaks_near_ties_but_not_tactics() -> None:
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    with _engine([start], max_depth=2) as engine:
        plain, _ = engine.choose(100.0, LONG)
        table = _moves(engine)
        rival = next(move for move in sorted(table) if move != plain and table[plain]["v"] - table[move]["v"] < 0.04)
        engine.set_root_prior({rival: 0.9, plain: 0.1, "e2e5": 0.5})  # an illegal entry is ignored
        nudged, _ = engine.choose(100.0, LONG)
        assert nudged == rival and _moves(engine)[rival]["p"] == pytest.approx(0.9)
        assert _moves(engine)[rival]["v"] == table[rival]["v"]  # the bonus is not part of the value
        engine.set_root_prior(None)
        assert engine.choose(100.0, LONG)[0] == plain
    with _engine(FREE_QUEEN, max_depth=2) as engine:
        engine.set_root_prior({"e1e2": 1.0})
        uci, stats = engine.choose(100.0, LONG)
        assert uci == "d1d5"
        assert stats["mismatched"] == 0 and stats["used"] == stats["searched"] == len(FREE_QUEEN)


# Two rooks and a queen against a bishop: Ra1-a3 puts a rook where the bishop takes it for nothing.
FAR_AHEAD = "6k1/5ppp/8/8/1b6/8/5PPP/R2Q1RK1 w - - 0 1"


def test_prior_fade_keeps_the_prior_from_outweighing_a_piece_in_a_decided_position() -> None:
    # tanh has flattened the rook to a few hundredths of utility up here; a flat bonus for the move the
    # network likes is worth more than that, and the bot gives the rook away.
    blunder, favourite = "a1a3", {"a1a3": 0.9}
    with _engine([FAR_AHEAD], max_depth=2, prior_bonus=0.15) as engine:
        engine.set_root_prior(favourite)
        assert engine.choose(100.0, LONG)[0] == blunder
        table = _moves(engine)
        best = max(entry["v"] for entry in table.values())
        assert 0.0 < best - table[blunder]["v"] < 0.1  # a rook, squashed
    with _engine([FAR_AHEAD], max_depth=2, prior_bonus=0.15, prior_fade=1.0) as engine:
        engine.set_root_prior(favourite)
        uci, _ = engine.choose(100.0, LONG)
        table = _moves(engine)
        assert uci != blunder and table[uci]["v"] == pytest.approx(max(entry["v"] for entry in table.values()), abs=0.02)
        assert engine.get_option("prior_fade") == 1.0


def test_prior_fade_leaves_a_level_position_alone() -> None:
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    scores = []
    for fade in (0.0, 1.0):
        with _engine([start], max_depth=2, prior_bonus=0.15, prior_fade=fade) as engine:
            engine.set_root_prior({"g1f3": 0.6, "e2e4": 0.4})
            engine.choose(100.0, LONG)
            scores.append({move: entry["q"] for move, entry in _moves(engine).items()})
    assert all(scores[1][move] == pytest.approx(score, abs=0.005) for move, score in scores[0].items())


def _own_placements(penalty: float, turns: int = 12) -> list[str]:
    """White has only king moves (the pawns are blocked); Black's king just steps e8-d8-e8.

    Returns White's own piece placement after each of its moves.
    """
    board = referee.FowBoard("4k3/8/8/p1p5/P1P5/8/8/6K1 w - - 0 1")
    placements = []
    with SearchEngine(True, seed=1, max_particles=5000) as engine:
        engine.reset([board.fen()])
        engine.set_option("max_depth", 2)
        engine.set_option("repetition_penalty", penalty)
        for _ in range(turns):
            uci, _ = engine.choose(100.0, LONG)
            engine.record_move(uci)
            board.push_uci(uci)
            placements.append("".join(char if char.isupper() else "-" for char in referee.make_frame(board, (0, 0))["board"]))
            engine.observe(referee.observation(board, True))
            board.push_uci("e8d8" if board.king(chess.BLACK) == chess.E8 else "d8e8")
            engine.observe(referee.observation(board, True))
    return placements


def test_repetition_penalty_stops_the_shuffle() -> None:
    """Nothing in the search knows about threefold repetition; the root penalty is what avoids it."""
    def most_repeated(placements: list[str]) -> int:
        return max(placements.count(placement) for placement in placements)

    assert most_repeated(_own_placements(0.0)) >= 4  # left alone it steps back and forth
    assert most_repeated(_own_placements(0.03)) <= 2
    with _engine(FREE_QUEEN, repetition_penalty=0.5, max_depth=2) as engine:
        assert engine.choose(100.0, LONG)[0] == "d1d5"  # a first visit costs nothing


@pytest.mark.parametrize("fen, winning", [("4k3/8/8/p1p5/P1P5/8/8/5QK1 w - - 0 1", True),
                                          ("3qk3/8/8/p1p5/P1P5/8/8/6K1 w - - 0 1", False)])
def test_a_repeated_placement_counts_as_part_of_a_draw(fen: str, winning: bool) -> None:
    """Going back to where my pieces stood before is, in part, agreeing to a draw: bad when winning, good when losing."""
    board = referee.FowBoard(fen)
    with SearchEngine(True, seed=1, max_particles=5000) as engine:
        engine.reset([board.fen()])
        for name, value in (("max_depth", 2), ("repetition_penalty", 0.0), ("repetition_draw", 0.25)):
            engine.set_option(name, value)
        engine.choose(100.0, LONG)
        first = _moves(engine)["g1h1"]
        assert first["r"] == 0 and first["q"] == pytest.approx(first["v"], abs=1e-4)  # a first visit is no draw
        engine.record_move("g1h1")
        board.push_uci("g1h1")
        engine.observe(referee.observation(board, True))
        board.push_uci("e8f8")
        engine.observe(referee.observation(board, True))
        engine.choose(100.0, LONG)
        back = _moves(engine)["h1g1"]
        assert back["r"] == 1 and back["q"] == pytest.approx(0.75 * back["v"], abs=1e-4)
        assert (back["v"] > 0.3) == winning and (back["q"] < back["v"]) == winning


@pytest.mark.parametrize("fen", ["4k3/8/8/p1p5/P1P5/8/8/5QK1 w - - 0 1", "3qk3/8/8/p1p5/P1P5/8/8/6K1 w - - 0 1"])
def test_the_draw_share_of_a_repetition_can_be_kept_for_decided_games(fen: str) -> None:
    """About level, going back is left alone; the further from level, the more of the full share applies."""
    def back(threshold: float) -> dict:
        board = referee.FowBoard(fen)
        with SearchEngine(True, seed=1, max_particles=5000) as engine:
            engine.reset([board.fen()])
            for name, value in (("max_depth", 2), ("repetition_penalty", 0.0), ("repetition_draw", 0.5),
                                ("repetition_draw_from", threshold)):
                engine.set_option(name, value)
            engine.choose(100.0, LONG)
            engine.record_move("g1h1")
            board.push_uci("g1h1")
            engine.observe(referee.observation(board, True))
            board.push_uci("e8f8")
            engine.observe(referee.observation(board, True))
            engine.choose(100.0, LONG)
            return _moves(engine)["h1g1"]

    everywhere = back(0.0)
    assert everywhere["r"] == 1 and everywhere["q"] == pytest.approx(0.5 * everywhere["v"], abs=1e-4)
    value = abs(everywhere["v"])
    assert 0.3 < value < 0.99
    left_alone = back(value + 0.5 * (1.0 - value))   # the game is not that far from level
    assert left_alone["q"] == pytest.approx(left_alone["v"], abs=1e-4)
    partly = back(value / 2)                         # some of the way from the threshold to +-1
    part = (value - value / 2) / (1.0 - value / 2)
    assert partly["q"] == pytest.approx(partly["v"] * (1.0 - 0.5 * part), abs=1e-3)


def test_particles_with_another_move_list_are_left_out() -> None:
    """Cannot happen with a consistent belief; a debug build aborts instead."""
    if library_version().endswith("debug"):
        pytest.skip("the debug library treats this as a fatal error")
    other = "4k3/8/8/3q4/8/8/8/R3K3 w - - 0 1"  # my rook stands somewhere else
    with _engine([FREE_QUEEN[0], other], weights=[1.0, 5.0]) as engine:
        uci, stats = engine.choose(100.0, 0.05)
        assert stats["mismatched"] == 1 and stats["searched"] == stats["used"] == 1
        assert uci == "d1d5"  # a move of the particle the move list came from


def test_fixed_depth_search_is_deterministic_and_thread_independent() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "determinism")
    played = played_frames(frames)
    stop = next(ply for ply in range(16, len(played)) if played[ply].turn == "w")

    def run(threads: int) -> tuple[str, list]:
        with SearchEngine(True, seed=5, max_particles=300, threads=threads) as engine:
            for ply in range(stop + 1):
                engine.observe(played[ply].white)
                if ply < stop and played[ply].turn == "w":
                    engine.record_move(moves[ply])
            engine.set_option("max_depth", 2)
            uci, stats = engine.choose(100.0, LONG)
            assert stats["depth"] == 2 and stats["used"] == stats["searched"] == engine.particle_count()
            return uci, engine.last_decision()["top"]

    assert run(1) == run(1) == run(2)


def _two_kinds_of_belief() -> tuple[list[str], list[float]]:
    """Six heavy positions in which d5 is free for the knight, fifty light ones in which a bishop White
    cannot see covers it; each kind carries half the weight.  Black pawns out of White's view tell them apart."""
    import itertools

    files = "abcdgh"

    def rank7(pawns: tuple[str, ...], bishop: bool) -> str:
        row = ""
        empty = 0
        for file in "abcdefgh":
            if file in pawns:
                row += (str(empty) if empty else "") + "p"
                empty = 0
            else:
                empty += 1
        row += str(empty) if empty else ""
        return f"4k1b1/{row}/8/8/8/2N5/8/4K3 w - - 0 1" if bishop else f"4k3/{row}/8/8/8/2N5/8/4K3 w - - 0 1"

    free = [rank7((file,), False) for file in files]
    covered = [rank7(pawns, True) for size in (2, 3, 4) for pawns in itertools.combinations(files, size)]
    return free + covered, [len(covered) / len(free)] * len(free) + [1.0] * len(covered)


def test_a_cut_depth_can_stand_on_a_fair_sample_instead_of_the_heaviest_particles() -> None:
    fens, weights = _two_kinds_of_belief()

    def run(**options: float) -> dict:
        with SearchEngine(True, seed=3, max_particles=1000, threads=1) as engine:
            engine.reset(fens, weights)
            for name, value in {"prior_bonus": 0.0, "trust": 0.0, **options}.items():
                engine.set_option(name, value)
            engine.choose(100.0, LONG)
            decision = engine.last_decision()
            return {"depth": decision["depth"], "used": decision["used"], "searched": decision["searched"], "nodes": decision["nodes"],
                    "d5": next(entry["v"] for entry in decision["top"] if entry["m"] == "c3d5")}

    one, whole = run(max_depth=1), run(max_depth=2)
    assert whole["used"] == whole["searched"] == len(fens)
    assert run(max_depth=2, search_order=1)["d5"] == pytest.approx(whole["d5"], abs=1e-9)   # a finished depth: the order is no matter
    # Depth 2 cut after a fifth of its work.  Heaviest first, what is finished are the six free positions and
    # a few of the others: the knight's move looks far better than the belief as a whole says.
    limit = one["nodes"] + (whole["nodes"] - one["nodes"]) // 5
    heaviest = run(max_depth=2, max_nodes=limit, partial_second=1)
    assert heaviest["depth"] == 2 and 8 <= heaviest["used"] < len(fens) // 2
    assert heaviest["d5"] > whole["d5"] + 0.2
    # In sampling order about as many particles are a fair sample of the belief, the light ones counting for
    # those left out: the value is near the one all the particles give.
    sampled = run(max_depth=2, max_nodes=limit, partial_second=1, search_order=1)
    assert sampled["depth"] == 2 and 8 <= sampled["used"] < len(fens) // 2
    assert abs(sampled["d5"] - whole["d5"]) < 0.3 * abs(heaviest["d5"] - whole["d5"])


def test_anytime_rule_when_a_depth_is_cut_short() -> None:
    """A node limit stands in for the clock, so the cut falls at the same place every run."""
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "anytime")
    played = played_frames(frames)
    stop = next(ply for ply in range(16, len(played)) if played[ply].turn == "w")
    board = referee.FowBoard(key_to_fen(played[stop].key))

    def run(**options: float) -> dict:
        with SearchEngine(True, seed=5, max_particles=200, threads=1) as engine:
            for ply in range(stop + 1):
                engine.observe(played[ply].white)
                if ply < stop and played[ply].turn == "w":
                    engine.record_move(moves[ply])
            for name, value in options.items():
                engine.set_option(name, value)
            uci, stats = engine.choose(100.0, LONG)
            assert chess.Move.from_uci(uci) in referee.fow_moves(board)
            return dict(stats, table=engine.last_decision()["top"])

    one, two = run(max_depth=1), run(max_depth=2)
    assert one["depth"] == 1 and two["depth"] == 2 and two["nodes"] > 1.5 * one["nodes"] > 8192
    assert one["searched"] == one["used"] > 20

    # Cut inside depth 2: the values are those of depth 1, on every particle.
    cut = run(max_nodes=(one["nodes"] + two["nodes"]) // 2)
    assert cut["depth"] == 1 and cut["started"] == 2 and cut["used"] == cut["searched"] and cut["deeper"] == 0
    assert cut["table"] == one["table"]
    # Optionally the particles that depth 2 did finish (the heaviest) contribute their deeper values.
    mixed = run(max_nodes=(one["nodes"] + two["nodes"]) // 2, mix_partial_depth=1)
    assert mixed["depth"] == 1 and 0 < mixed["deeper"] < mixed["searched"] == mixed["used"]
    assert mixed["table"] != one["table"]
    # Or depth 2 stands on the particles it finished alone: the reply to my move counts for more than breadth.
    second = run(max_nodes=(one["nodes"] + two["nodes"]) // 2, partial_second=1)
    assert second["depth"] == 2 and 0 < second["used"] < second["searched"] and second["table"] != one["table"]
    # ... unless it finished next to nothing (here: a cut just after depth 1).
    barely = run(max_nodes=one["nodes"] + 2048, partial_second=1)
    assert barely["depth"] == 1 and barely["table"] == one["table"]
    # Cut inside depth 1: the same finished particles for every move, fewer than all.
    early = run(max_nodes=one["nodes"] // 2)
    assert early["depth"] == 1 and 0 < early["used"] < early["searched"]
    # No time at all: no search, still a legal and safe move.
    none = run(max_nodes=1)
    assert none["used"] <= 1 and none["p_loss"] <= none["min_p_loss"] + 0.03


def test_a_depth_that_does_not_fit_is_searched_on_the_heaviest_particles_instead() -> None:
    """Depth 3 on a third of the belief sees what depth 2 on all of it cannot: the reply after the reply."""
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "anytime")
    played = played_frames(frames)
    stop = next(ply for ply in range(16, len(played)) if played[ply].turn == "w")

    def run(budget: float, **options: float) -> dict:
        with SearchEngine(True, seed=5, max_particles=400, threads=1) as engine:
            for ply in range(stop + 1):
                engine.observe(played[ply].white)
                if ply < stop and played[ply].turn == "w":
                    engine.record_move(moves[ply])
            for name, value in options.items():
                engine.set_option(name, value)
            _, stats = engine.choose(100.0, budget)
            return stats

    full = run(LONG, max_depth=3)
    assert full["depth"] == 3 and full["used"] == full["searched"] > 100
    # With the option but all the time in the world nothing is given up.
    assert run(LONG, max_depth=3, deepen_fraction=0.2)["used"] == full["searched"]
    # Budgets that depth 3 does not fit in on everything: with the option it stands on the heaviest particles.
    seconds = full["ms"] / 1000.0
    gained = 0
    for share in (0.4, 0.55, 0.7):
        plain = run(share * seconds, max_depth=3)
        deeper = run(share * seconds, max_depth=3, deepen_fraction=0.15)
        assert plain["depth"] <= 2 or plain["used"] == plain["searched"]
        if deeper["depth"] == 3 and plain["depth"] == 2:
            assert 0.15 * deeper["searched"] <= deeper["used"] < deeper["searched"]
            gained += 1
    assert gained >= 2
    # Too little done is not used: the complete depth below it stands.
    scarce = run(0.4 * seconds, max_depth=3, deepen_fraction=0.95)
    assert scarce["depth"] == 2 and scarce["used"] == scarce["searched"]


def test_transposition_table_changes_speed_not_values() -> None:
    """Entries are used only at the depth they were searched to, so the values stay exact."""
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "determinism")
    played = played_frames(frames)
    stop = next(ply for ply in range(16, len(played)) if played[ply].turn == "w")

    def run(megabytes: int, threads: int, depth: int) -> tuple[str, list, int]:
        with SearchEngine(True, seed=5, max_particles=120, threads=threads) as engine:
            for ply in range(stop + 1):
                engine.observe(played[ply].white)
                if ply < stop and played[ply].turn == "w":
                    engine.record_move(moves[ply])
            engine.set_option("max_depth", depth)
            engine.set_option("tt_megabytes", megabytes)
            uci, stats = engine.choose(100.0, LONG)
            assert stats["depth"] == depth and stats["used"] == stats["searched"]
            return uci, engine.last_decision()["top"], stats["nodes"]

    for depth in (2, 3, 4):
        plain = run(0, 1, depth)
        table = run(8, 1, depth)
        assert plain[:2] == table[:2], depth
        assert plain[:2] == run(8, 2, depth)[:2], depth
        if depth >= 3:  # transpositions and remembered best replies only exist from here on
            assert table[2] < 0.9 * plain[2], (depth, plain[2], table[2])
    print(f"depth 4 nodes: {plain[2]} without the table, {table[2]} with it ({plain[2] / table[2]:.2f}x)")


def test_calls_out_of_order_are_refused() -> None:
    with SearchEngine(True, seed=1, max_particles=100) as engine:
        with pytest.raises(SearchError):
            engine.choose(100.0, 0.01)  # nothing observed
        with pytest.raises(SearchError):
            engine.set_option("no_such_option", 1.0)
        assert engine.get_option("trust") == 0.3  # the default, from arena data
        engine.set_option("trust", 0.25)
        assert engine.get_option("trust") == 0.25
        engine.observe(referee.observation(referee.FowBoard(), True))
        uci, _ = engine.choose(100.0, 0.01)
        engine.record_move(uci)
        board = referee.FowBoard()
        board.push_uci(uci)
        engine.observe(referee.observation(board, True))
        with pytest.raises(SearchError):
            engine.choose(100.0, 0.01)  # Black is to move


# --------------------------------------------------------------------------- legality and the clock


def test_single_degraded_particle_still_gives_a_legal_move() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "degraded")
    played = played_frames(frames)
    for white in (True, False):
        target = next(ply for ply in range(30, len(played)) if (played[ply].turn == "w") == white)
        with SearchEngine(white, seed=2, max_particles=50) as engine:
            engine.set_option("rebuild_target", 1)
            if not white:  # the first observation is always of White to move
                engine.observe(played[0].black)
            engine.observe(played[target].white if white else played[target].black)  # nothing explains it
            stats = engine.stats()
            assert stats["degraded"] and stats["particles"] == 1
            for budget in (0.0, 0.05):
                uci, report = engine.choose(100.0, budget)
                board = referee.FowBoard(key_to_fen(played[target].key))
                assert chess.Move.from_uci(uci) in referee.fow_moves(board), (uci, report)
                assert report["degraded"] is True


def _sweep_positions(count: int):
    """(engine at a position where it is to move, true board) from seeded games."""
    index = 0
    produced = 0
    while produced < count:
        seed = f"sweep:{index}"
        white = index % 2 == 0
        moves, frames, _, _ = play_reference_game(POLICIES[("uniform_safe", "mixed", "king_walk")[index % 3]], seed)
        played = played_frames(frames)
        index += 1
        with SearchEngine(white, seed=index, max_particles=PARTICLES, threads=THREADS) as engine:
            for ply, frame in enumerate(played):
                engine.observe(frame.white if white else frame.black)
                if (frame.turn == "w") != white:
                    continue
                if ply % 3 == 0:  # every third of my turns is a test position
                    yield engine, referee.FowBoard(key_to_fen(frame.key))
                    produced += 1
                    if produced >= count:
                        return
                engine.record_move(moves[ply])


def test_sweep_legal_moves_no_certain_loss_and_time_budget() -> None:
    rng = random.Random(1)
    overshoot: dict[float, list[float]] = {budget: [] for budget in SWEEP_BUDGETS}
    depths: dict[float, list[int]] = {budget: [] for budget in SWEEP_BUDGETS}
    degraded = 0
    for number, (engine, board) in enumerate(_sweep_positions(POSITIONS)):
        budget = SWEEP_BUDGETS[number % len(SWEEP_BUDGETS)]
        started = time.perf_counter()
        uci, stats = engine.choose(100.0, budget)
        elapsed = time.perf_counter() - started
        overshoot[budget].append(elapsed - budget)
        depths[budget].append(stats["depth"])
        degraded += stats["degraded"]
        assert chess.Move.from_uci(uci) in referee.fow_moves(board), (uci, board.fen(), stats)
        assert stats["mismatched"] == 0 and stats["used"] <= stats["searched"] <= stats["particles"]
        assert (stats["depth"] >= 1) == (stats["used"] >= 1)
        # Never a move that loses the king in every particle while another does not.
        assert stats["p_loss"] <= stats["min_p_loss"] + engine.get_option("loss_tolerance") + 1e-9, stats
        if number % 10 == 0 and stats["loss_coverage"] == 1.0:  # the loss weights, re-derived with the referee
            table = _moves(engine)
            particles = engine.particles()
            for move in rng.sample(sorted(table), min(4, len(table))):
                lost = sum(weight for key, weight in particles if _loses_king(key_to_fen(key), move))
                assert table[move]["l"] == pytest.approx(lost, abs=2e-4), (move, stats)
    print(f"sweep: {POSITIONS} positions, {PARTICLES} particles, {THREADS} threads, {degraded} from a degraded belief")
    worst = 0.0
    for budget in SWEEP_BUDGETS:
        values = sorted(overshoot[budget])
        worst = max(worst, values[-1])
        print(
            f"  budget {1000 * budget:5.0f} ms: overshoot median {1000 * statistics.median(values):6.1f} ms, "
            f"p90 {1000 * values[int(0.9 * (len(values) - 1))]:6.1f} ms, p99 {1000 * values[int(0.99 * (len(values) - 1))]:6.1f} ms, "
            f"max {1000 * values[-1]:6.1f} ms; depth mean {statistics.mean(depths[budget]):.2f} "
            f"(min {min(depths[budget])}, max {max(depths[budget])})"
        )
    assert worst < MAX_OVERSHOOT_SECONDS


@pytest.mark.skipif(BENCH_POSITIONS <= 0, reason="FOW_CHOOSE_BENCH is not set")
def test_benchmark_depth_and_speed_with_a_full_belief() -> None:
    """Depth reached and nodes per second when the belief really holds PARTICLES particles."""
    rows: dict[tuple[float, int], list[dict]] = {}
    positions = 0
    for engine, _ in _sweep_positions(100 * BENCH_POSITIONS):
        if engine.particle_count() < PARTICLES:
            continue
        positions += 1
        for threads in BENCH_THREADS:
            engine.set_option("threads", threads)
            for name, setup in BENCH_SETUPS.items():
                for budget in BENCH_BUDGETS:
                    for option, value in setup.items():
                        engine.set_option(option, value)  # also empties the table: every call starts cold
                    started = time.perf_counter()
                    _, stats = engine.choose(100.0, budget)
                    stats["elapsed"] = time.perf_counter() - started
                    rows.setdefault((budget, threads, name), []).append(stats)
        if positions >= BENCH_POSITIONS:
            break
    print(f"benchmark: {positions} positions with {PARTICLES} particles (search set {PARTICLES})")
    for (budget, threads, name), entries in sorted(rows.items()):
        depths = sorted(entry["depth"] for entry in entries)
        partial = sum(entry["used"] < entry["searched"] for entry in entries)
        deeper = statistics.mean(entry["deeper"] / max(1, entry["searched"]) for entry in entries)
        print(
            f"  budget {budget:4.1f} s, {threads} thread(s), {name:9s}: depth median {statistics.median(depths):.1f} "
            f"mean {statistics.mean(depths):.2f} (min {depths[0]}, max {depths[-1]}), plus {100 * deeper:4.1f}% of the "
            f"particles one ply deeper; depth 1 partial in {partial} of {len(entries)}; "
            f"{statistics.mean(entry['knps'] for entry in entries):.0f} knps; used "
            f"{statistics.mean(entry['elapsed'] for entry in entries):.2f} s, overshoot max "
            f"{1000 * max(entry['elapsed'] - budget for entry in entries):.1f} ms"
        )
    assert positions > 0
