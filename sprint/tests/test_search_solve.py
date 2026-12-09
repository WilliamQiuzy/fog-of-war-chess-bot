"""The best root moves once more, as a game in which neither side sees everything (solve.hpp).

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_solve.py
"""
from __future__ import annotations

import time

import chess
import numpy as np
import pytest

from sprint.search import pywrap
from sprint.starter_rules import FowBoard

# My payoffs; one side picks the row, the other the column.  Value 1/5: whoever maximises
# plays its first choice two times in five, and so does whoever minimises.
SKEWED = [[2.0, -1.0], [-1.0, 1.0]]


# --------------------------------------------------------------------------- the solver by itself


def test_moves_they_cannot_tell_apart_get_one_reply() -> None:
    # rows: my root moves, all unseen; columns: their replies
    values, strategy = pywrap.debug_solve("theirs", SKEWED, iterations=4000)
    assert strategy == pytest.approx([0.4, 0.6], abs=0.02)
    assert values == pytest.approx([0.2, 0.2], abs=0.03)     # neither move is better against their mixture


def test_replies_i_cannot_tell_apart_get_one_answer() -> None:
    # rows: their replies to my one root move, all unseen; columns: my answers
    values, _ = pywrap.debug_solve("mine", SKEWED, iterations=4000)
    assert values == pytest.approx([0.2], abs=0.03)          # seeing the reply would be worth 1: the worse of 2 and 1


def test_an_opponent_that_follows_the_model_gets_the_best_answer_to_it() -> None:
    values, _ = pywrap.debug_solve("mine", SKEWED, model_share=1.0, model=[0.5, 0.5])
    assert values == pytest.approx([0.5], abs=1e-6)          # the first answer: (2 - 1) / 2; the second: 0
    values, _ = pywrap.debug_solve("mine", SKEWED, model_share=1.0, model=[0.0, 1.0])
    assert values == pytest.approx([1.0], abs=1e-6)
    # half model (always the first reply), half free: the free half does best to play the second reply
    # every time, which leaves the coin above
    values, _ = pywrap.debug_solve("mine", SKEWED, iterations=4000, model_share=0.5, model=[1.0, 0.0])
    assert values == pytest.approx([0.5], abs=0.03)


def test_a_model_opponent_does_not_guess_my_move() -> None:
    # they always answer with their first reply: my first move earns 2 against it, my second -1
    values, _ = pywrap.debug_solve("theirs", SKEWED, model_share=1.0, model=[1.0, 0.0])
    assert values == pytest.approx([2.0, -1.0], abs=1e-6)


def test_a_move_i_would_not_play_is_still_met_with_their_best_reply() -> None:
    # rows: my root moves, each seen (an infoset of theirs apiece); columns: their replies.  The second move
    # is the worse one, so my strategy drops it -- its value must still be what their best reply leaves.
    values, strategy = pywrap.debug_solve("seen", [[1.0, 0.5], [0.4, -1.0]], iterations=500)
    assert values == pytest.approx([0.5, -1.0], abs=0.02)
    assert strategy[0] > 0.95


def test_an_opponent_unsure_of_my_strategy_answers_every_move_it_cannot_tell_apart() -> None:
    # with the doubt far above my strategy they answer an even mixture of my two moves: their second reply
    # (the first leaves me 1/2 on average, the second 0), whatever I would rather have them expect
    values, _ = pywrap.debug_solve("theirs", SKEWED, iterations=500, tremble=1000.0)
    assert values == pytest.approx([-1.0, 1.0], abs=0.02)


# Two moves of mine they cannot tell apart.  The second is a shade better if left alone (0.05 against 0) and
# lost to their first reply; that reply costs them 0.4 if I made my first move instead.
RISKY = [[0.4, 0.0], [-1.0, 0.05]]


def test_my_strategy_and_not_the_values_says_which_of_two_like_looking_moves_is_safe() -> None:
    values, strategy = pywrap.debug_solve("theirs", RISKY, iterations=4000)
    assert values[0] == pytest.approx(values[1], abs=0.02)   # they give that reply just often enough to level the two
    assert strategy == pytest.approx([1.05 / 1.45, 0.4 / 1.45], abs=0.03)   # ... which takes my playing the safe one most


def test_what_the_caller_adds_to_a_move_shapes_my_strategy_and_not_the_values() -> None:
    level = [[0.5, 0.5], [0.45, 0.45]]
    values, strategy = pywrap.debug_solve("seen", level, iterations=500)
    assert strategy[0] > 0.95
    values, strategy = pywrap.debug_solve("seen", level, iterations=500, bonus=[0.0, 0.1])
    assert strategy[1] > 0.95 and values == pytest.approx([0.5, 0.45], abs=1e-6)


def test_with_open_cards_every_move_and_every_reply_is_met_on_its_own() -> None:
    # my two moves seen: they pick the reply that is worst for each; their two replies seen: I pick the best answer to each
    assert pywrap.debug_solve_open("theirs", SKEWED) == pytest.approx([-1.0, -1.0])
    assert pywrap.debug_solve_open("mine", SKEWED) == pytest.approx([1.0])
    assert pywrap.debug_solve_open("mine", SKEWED, model_share=1.0, model=[0.5, 0.5]) == pytest.approx([1.5])
    assert pywrap.debug_solve_open("mine", SKEWED, model_share=0.5, model=[0.5, 0.5]) == pytest.approx([1.25])


def test_the_solver_takes_only_well_formed_games() -> None:
    with pytest.raises(pywrap.SearchError):
        pywrap.debug_solve("mine", [[1.0, 0.0], [0.0]])
    with pytest.raises(pywrap.SearchError):
        pywrap.debug_solve("neither", SKEWED)


# --------------------------------------------------------------------------- on the board


def _likes(ucis: list[str], mover_white: bool, liking: float = 9.0):
    """A one-unit network that plays these replies, each as often as the others, and hardly anything else."""
    flat = np.zeros(pywrap.opp_flat_size(1, 1), dtype=np.float32)
    bias1 = pywrap.OPP_TOKENS
    flat[bias1] = 1.0                 # the unit is always on
    flat[bias1 + 1] = 1.0             # and the second layer passes it through
    flip = 0 if mover_white else 56
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        flat[bias1 + 3 + ((move.from_square ^ flip) * 64 + (move.to_square ^ flip))] = liking
    return 1, 1, flat


def _table(fen: str, net, **options: float) -> tuple[str, dict, dict]:
    """(move chosen, every root move's entry, the decision) with the solver's settings wide open."""
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=1)
    engine.reset([fen])
    settings = {"max_depth": 3, "trust": 0.0, "unaware": 0.0, "prior_bonus": 0.0, "solve_moves": 64,
                "solve_answers": 8, **options}
    for name, value in settings.items():
        engine.set_option(name, value)
    engine.set_opponent_net(net)
    uci, _ = engine.choose(100.0, 30.0)
    decision = engine.last_decision()
    return uci, {entry["m"]: entry for entry in decision["top"]}, decision


# d2-d3 opens the bishop's line to the rook on h6, which cannot move; Black does not see the bishop.
# Only ...g5 (shutting the line) saves the rook.
TRAPPED_ROOK = "k7/7p/6pr/7p/7P/8/3P4/2B3K1 w - - 0 1"


def test_it_is_off_unless_asked_for() -> None:
    _, plain, decision = _table(TRAPPED_ROOK, _likes(["a8b8"], mover_white=False))
    assert "solve" not in decision
    assert all(entry["z"] == -9.0 for entry in plain.values())


def test_a_move_they_do_not_see_is_worth_what_their_usual_reply_leaves() -> None:
    sleeps = _likes(["a8b8"], mover_white=False)         # a king move: the rook stays where the bishop takes it
    parries = _likes(["g6g5"], mover_white=False)        # the one move that saves it
    _, plain, _ = _table(TRAPPED_ROOK, sleeps)
    chosen, hopeful, decision = _table(TRAPPED_ROOK, sleeps, solve=1.0, solve_model=1.0)
    assert decision["solve"]["n"] == 1 and decision["solve"]["m"] == len(plain)
    assert hopeful["d2d3"]["z"] > plain["d2d3"]["v"] + 0.3                  # most of a rook, in utility
    # ... but none of that is the hiding's doing: an opponent that sleeps would sleep with open cards too.
    # The move's value moves by what the hiding is worth and no more.
    assert hopeful["d2d3"]["zo"] == pytest.approx(hopeful["d2d3"]["z"], abs=0.02)
    assert hopeful["d2d3"]["v"] == pytest.approx(plain["d2d3"]["v"] + hopeful["d2d3"]["z"] - hopeful["d2d3"]["zo"], abs=1e-3)
    favourite = max(entry["zp"] for entry in hopeful.values())
    assert hopeful[chosen]["f"] == 1 and hopeful[chosen]["zp"] >= 0.5 * favourite   # my strategy there plays it
    assert sum(entry["zp"] for entry in hopeful.values()) == pytest.approx(1.0, abs=0.01)
    assert all(entry["f"] == (1 if entry["zp"] >= 0.5 * favourite else 0) for entry in hopeful.values())
    _, sober, _ = _table(TRAPPED_ROOK, parries, solve=1.0, solve_model=1.0)
    assert sober["d2d3"]["z"] < plain["d2d3"]["v"] + 0.05                   # an opponent that parries leaves nothing
    # an opponent free to do its worst knows what stands behind the pawn and shuts the line whatever I play
    _, wary, _ = _table(TRAPPED_ROOK, sleeps, solve=1.0, solve_model=0.0)
    assert wary["d2d3"]["z"] < plain["d2d3"]["v"] + 0.05
    _, half, _ = _table(TRAPPED_ROOK, sleeps, solve=1.0, solve_model=0.5)
    assert wary["d2d3"]["z"] + 0.1 < half["d2d3"]["z"] < hopeful["d2d3"]["z"] - 0.1


# Two lines wait behind two pawns: d2-d3 uncovers the bishop on c1 against the rook on h6 (shut in; only
# ...g5 helps), e2-e3 the bishop on f1 against the rook on a6 (which has to move).  Black sees neither pawn
# move, so it cannot know which to parry, and no single reply parries both.
TWO_LINES = "1k6/7p/r5pr/7p/7P/8/3PP3/2B2BK1 w - - 0 1"


def test_two_unseen_threats_cannot_both_be_parried() -> None:
    quiet = _likes(["b8b7"], mover_white=False)
    _, plain, _ = _table(TWO_LINES, quiet)
    for move in ("d2d3", "e2e3"):
        assert plain[move]["v"] < 0.2                                        # the search parries whichever I play
    chosen, solved, decision = _table(TWO_LINES, quiet, solve=1.0, solve_model=0.0, solve_tremble=0.0, solve_iterations=3000)
    assert decision["solve"]["theirs"] < decision["solve"]["m"]              # some of my moves look alike to them
    for move in ("d2d3", "e2e3"):
        assert solved[move]["z"] > solved[move]["zo"] + 0.1                  # a rook, some of the time
        assert solved[move]["v"] > plain[move]["v"] + 0.1
    assert chosen in ("d2d3", "d2d4", "e2e3", "e2e4")                        # every one of them opens a line


# Black's pawns can each come up two squares unseen: ...b5 hits the knight on c4, ...g5 the knight on f4.
# I will not know which came, and one move cannot take both knights away; with one of them out of the
# pawns' reach first, one answer does.
TWO_KNIGHTS = "7k/pp4pp/8/8/2N2N2/8/6PP/6K1 w - - 0 1"


def test_a_reply_i_will_not_see_costs_what_one_answer_cannot_cover() -> None:
    either = _likes(["b7b5", "g7g5"], mover_white=False)
    _, plain, _ = _table(TWO_KNIGHTS, either)
    chosen, solved, decision = _table(TWO_KNIGHTS, either, solve=1.0, solve_model=1.0)
    assert decision["solve"]["shared"] >= 1
    assert solved["g1h1"]["z"] < solved["g1h1"]["zo"] - 0.1                 # waiting: a knight, every other time
    assert solved["g1h1"]["v"] == pytest.approx(plain["g1h1"]["v"] + solved["g1h1"]["z"] - solved["g1h1"]["zo"], abs=1e-3)
    assert solved["f4d3"]["z"] > solved["f4d3"]["zo"] - 0.02                # one knight away first: nothing to lose
    assert solved["f4d3"]["v"] > solved["g1h1"]["v"] + 0.1
    assert chess.Move.from_uci(chosen).from_square in (chess.C4, chess.F4)
    _, half, _ = _table(TWO_KNIGHTS, either, solve=0.5, solve_model=1.0)    # half of it: half the correction
    assert half["g1h1"]["v"] == pytest.approx(plain["g1h1"]["v"] + 0.5 * (half["g1h1"]["z"] - half["g1h1"]["zo"]), abs=1e-3)
    # The same against an opponent free to choose which pawn comes.  It sees none of my moves; unsure of
    # what I play it sends a pawn, which costs it nothing, and waiting is what that punishes.
    _, wary, _ = _table(TWO_KNIGHTS, either, solve=1.0, solve_model=0.0, solve_tremble=1.0, solve_iterations=2000)
    assert wary["f4d3"]["z"] > wary["g1h1"]["z"] + 0.1
    # Sure of my strategy -- which does not wait -- it has no need to, and waiting looks as good as the rest.
    _, sure, _ = _table(TWO_KNIGHTS, either, solve=1.0, solve_model=0.0, solve_tremble=0.0, solve_iterations=2000)
    assert sure["g1h1"]["z"] > wary["g1h1"]["z"] + 0.1


def test_a_reply_i_would_see_can_be_answered() -> None:
    # the same with white pawns on a4 and h4, which could take on b5 and g5: either pawn's arrival is in view
    seen = "7k/pp4pp/8/8/P1N2N1P/8/6P1/6K1 w - - 0 1"
    either = _likes(["b7b5", "g7g5"], mover_white=False)
    _, plain, _ = _table(seen, either)
    _, solved, _ = _table(seen, either, solve=1.0, solve_model=1.0)
    assert solved["g1h1"]["z"] > solved["g1h1"]["zo"] - 0.02
    assert solved["g1h1"]["v"] > plain["g1h1"]["v"] - 0.02


def test_the_solve_keeps_to_its_share_of_the_time() -> None:
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=1)
    engine.reset([TWO_KNIGHTS])
    engine.set_opponent_net(_likes(["b7b5", "g7g5"], mover_white=False))
    settings = {"solve": 1.0, "solve_moves": 64, "solve_particles": 4096, "solve_depth": 6, "solve_answers": 8,
                "solve_iterations": 1000000, "solve_share": 0.5, "solve_model": 0.5, "solve_aversion": 2.0,
                "solve_tremble": 0.5}
    for name, value in settings.items():
        engine.set_option(name, value)
        assert engine.get_option(name) == value
    started = time.perf_counter()
    uci, _ = engine.choose(100.0, 0.4)
    assert time.perf_counter() - started < 0.8 and chess.Move.from_uci(uci) in FowBoard(TWO_KNIGHTS).pseudo_legal_moves


def test_several_particles_and_threads_give_the_values_of_one() -> None:
    def values(threads: int) -> dict:
        engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=threads)
        # the truth and two positions that look the same to White
        engine.reset([TWO_KNIGHTS, "7k/1p4pp/p7/8/2N2N2/8/6PP/6K1 w - - 0 1", "6k1/pp4pp/8/8/2N2N2/8/6PP/6K1 w - - 0 1"],
                     [0.5, 0.25, 0.25])
        for name, value in {"max_depth": 3, "trust": 0.0, "unaware": 0.0, "prior_bonus": 0.0, "solve": 1.0,
                            "solve_moves": 6, "solve_model": 0.5}.items():
            engine.set_option(name, value)
        engine.set_opponent_net(_likes(["b7b5", "g7g5"], mover_white=False))
        engine.choose(100.0, 30.0)
        decision = engine.last_decision()
        assert decision["solve"]["n"] == 3 and decision["solve"]["m"] == 6
        return {entry["m"]: entry["z"] for entry in decision["top"] if entry["z"] != -9.0}

    one, two = values(1), values(2)
    assert len(one) == 6 and one == pytest.approx(two, abs=1e-6)


# --------------------------------------------------------------------------- fewer replies (solve_replies)


def test_few_replies_keep_their_best_ones_and_the_ones_that_bite() -> None:
    # the model likes a move that does nothing; the pawn moves that hit a knight are kept for what they do
    idle = _likes(["a7a6"], mover_white=False)
    settings = {"solve": 1.0, "solve_model": 0.0, "solve_tremble": 1.0, "solve_iterations": 2000}
    _, whole, all_of_it = _table(TWO_KNIGHTS, idle, **settings)
    _, few, some = _table(TWO_KNIGHTS, idle, solve_replies=2, **settings)
    assert 0 < some["solve"]["nodes"] < 0.8 * all_of_it["solve"]["nodes"]
    assert few["f4d3"]["z"] > few["g1h1"]["z"] + 0.1                        # waiting is still what a pawn punishes
    for move in ("g1h1", "f4d3"):
        assert few[move]["z"] == pytest.approx(whole[move]["z"], abs=0.05)
        assert few[move]["zo"] == pytest.approx(whole[move]["zo"], abs=0.05)


def test_few_replies_keep_the_parry_of_a_threat_they_would_see() -> None:
    # with open cards Black shuts the line or moves the rook; among few replies those must still be there,
    # or hiding the threat would look worthless
    quiet = _likes(["b8b7"], mover_white=False)
    settings = {"solve": 1.0, "solve_model": 0.0, "solve_tremble": 0.0, "solve_iterations": 3000}
    _, solved, decision = _table(TWO_LINES, quiet, solve_replies=2, **settings)
    assert decision["solve"]["theirs"] < decision["solve"]["m"]              # moves that look alike still share a reply
    for move in ("d2d3", "e2e3"):
        assert solved[move]["z"] > solved[move]["zo"] + 0.1


def test_the_replies_left_out_give_their_share_to_one_that_stays() -> None:
    # four idle moves the model likes equally and nothing else: whichever stay stand for all four
    idle = _likes(["a7a6", "a7a5", "h7h6", "h7h5"], mover_white=False)
    _, whole, _ = _table(TWO_KNIGHTS, idle, solve=1.0, solve_model=1.0)
    _, few, _ = _table(TWO_KNIGHTS, idle, solve=1.0, solve_model=1.0, solve_replies=1)
    for move in ("g1h1", "f4d3"):
        assert few[move]["z"] == pytest.approx(whole[move]["z"], abs=0.03)
