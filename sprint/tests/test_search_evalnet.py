"""The evaluation net: its file, its integer arithmetic, and its way into the search and the bots.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_evalnet.py

The arithmetic is redone here in plain Python from the fitting rows of game_features (the board
from the mover's side, the feature counts, the phase); the library has to give the same number
for every position, rounding included.  A net is read through the evaluation: the score with it
minus the score without it.
"""
from __future__ import annotations

import io
import json
import random
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import chess
import pytest

from sprint.bot import search_bot
from sprint.bot.search_bot import SearchPlayer, load_eval_net
from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine, SearchError
from sprint.starter_rules import FowBoard, observation, run_match
from sprint.tests.test_search_features import random_game

REPO = Path(__file__).resolve().parents[2]
NAMES = pywrap.eval_layout()
K = len(NAMES)
COUNT = pywrap.eval_weight_count()
UNIT = 16
MAGIC = b"FOWNET1\0"
HEADER = 24
QA, QB, DENSE_SHIFT, SCORE = 255, 1024, 6, 300
DEN = QA * QA * QB
DENSE = 2 * K + 1  # the mover's features, the other side's, the phase
PIECE_LIMIT = 1023
BOUND = 29000 - 1  # kWinBound - 1
PIECE_VALUES = (100, 320, 330, 500, 950, 0)
OWN_KNIGHT, THEIR_KNIGHT = 1, 7  # board code - 1
# One free capture: a rook or a knight (test_search_features).
ROOK_OR_KNIGHT = "4k3/8/8/1r3n2/8/8/8/1R2KR2 w - - 0 1"


@dataclass(frozen=True)
class Net:
    hidden: int
    out_bias: int
    piece: list[list[int]]  # [(board code - 1) * 64 + square from the mover's side][unit]
    dense: list[list[int]]  # [input][unit]; no rows: a net without dense inputs
    bias: list[int]
    out: list[int]


def encode(net: Net, names: bytes | None = None) -> bytes:
    """The file of a net; ``names`` replaces the feature-name text a net with dense inputs carries."""
    text = (" ".join(NAMES).encode() if net.dense else b"") if names is None else names
    values = [weight for rows in (net.piece, net.dense, [net.bias], [net.out]) for row in rows for weight in row]
    return (MAGIC + struct.pack("<4i", net.hidden, len(net.dense), net.out_bias, len(text))
            + struct.pack(f"<{len(values)}h", *values) + text)


def zero_net(hidden: int, dense: bool = False) -> Net:
    return Net(hidden, 0, [[0] * hidden for _ in range(768)], [[0] * hidden for _ in range(DENSE if dense else 0)],
               [0] * hidden, [0] * hidden)


def random_net(seed: int, hidden: int, dense: bool) -> Net:
    """Weights of both signs, a few of them at the limits, and some rows of nothing but zeros."""
    rng = random.Random(seed)

    def rows(count: int, spread: int, limits: tuple[int, int], extreme: float) -> list[list[int]]:
        out = []
        for _ in range(count):
            row = [0] * hidden if rng.random() < 0.1 else [rng.randint(-spread, spread) for _ in range(hidden)]
            if any(row) and rng.random() < extreme:
                row[rng.randrange(hidden)] = rng.choice(limits)
            out.append(row)
        return out

    return Net(hidden, rng.randint(-200, 200), rows(768, 40, (-PIECE_LIMIT, PIECE_LIMIT), 0.25),
               rows(DENSE, 300, (-32768, 32767), 0.1) if dense else [],
               [rng.randint(-100, 355) for _ in range(hidden)], [rng.randint(-600, 600) for _ in range(hidden)])


def net_from_row(net: Net, board: list[int], feats: list[int], phase: int) -> int:
    """The net's arithmetic, redone here from one fitting row."""
    summed = [0] * net.hidden
    for square, code in enumerate(board):
        if code:
            summed = [total + weight for total, weight in zip(summed, net.piece[(code - 1) * 64 + square])]
    assert all(-32768 <= total <= 32767 for total in summed)  # what the limit on a piece weight is for
    if net.dense:
        assert len(net.dense) == len(feats) + 1 == DENSE
        mixed = [0] * net.hidden
        for value, row in zip(feats + [phase], net.dense):
            if value:
                mixed = [total + value * weight for total, weight in zip(mixed, row)]
        # Python's >> and // round down, which is what the format asks for.
        summed = [total + ((extra + (1 << (DENSE_SHIFT - 1))) >> DENSE_SHIFT) for total, extra in zip(summed, mixed)]
    units = [min(max(total + bias, 0), QA) for total, bias in zip(summed, net.bias)]
    weighted = sum(unit * weight * unit for unit, weight in zip(units, net.out))
    return (weighted * SCORE + DEN // 2) // DEN + net.out_bias


def start_row() -> tuple[list[int], list[int], int]:
    """The fitting row of the start position."""
    _, boards, feats, phases = pywrap.game_features(["e2e4"])
    return list(boards[:64]), list(feats[:2 * K]), phases[0]


def material_weights() -> list[int]:
    """A tuned evaluation that counts the pieces and nothing else."""
    weights = [0] * COUNT
    for end in range(2):
        for kind, value in enumerate(PIECE_VALUES):
            for square in range(64):
                weights[end * 384 + kind * 64 + square] = value * UNIT
    return weights


def knight_net() -> Net:
    """A side that has a knight is 3000 centipawns better off for it."""
    net = zero_net(16)
    for square in range(64):
        net.piece[OWN_KNIGHT * 64 + square][0] = QA
        net.piece[THEIR_KNIGHT * 64 + square][1] = QA
    net.out[0], net.out[1] = 10 * QB, -10 * QB
    return net


def bias_net(out_bias: int) -> Net:
    """Says the same of every position: whoever is to move is that much better off."""
    return replace(zero_net(16), out_bias=out_bias)


def added(fen: str, weights: list[int], net: Net) -> int:
    """What a net adds to the tuned score of a position."""
    return pywrap.evaluate(fen, weights, encode(net)) - pywrap.evaluate(fen, weights)


# --------------------------------------------------------------------------- the arithmetic


@pytest.mark.parametrize("dense", (False, True), ids=("pieces", "pieces+features"))
@pytest.mark.parametrize("hidden", (16, 256))
def test_every_position_of_a_game_scores_as_the_arithmetic_says(hidden: int, dense: bool) -> None:
    net = random_net(7 * hidden + dense, hidden, dense)
    data = encode(net)
    movers = set()
    for seed in range(3):
        rng = random.Random(500 + seed)
        weights = [rng.randint(-400, 400) for _ in range(COUNT)]
        moves = random_game(seed, plies=80)
        rows, boards, feats, phases = pywrap.game_features(moves)
        assert rows == len(moves)
        board = FowBoard()
        for row, uci in enumerate(moves):
            expected = net_from_row(net, list(boards[64 * row:64 * row + 64]),
                                    list(feats[2 * K * row:2 * K * (row + 1)]), phases[row])
            tuned = pywrap.evaluate(board.fen(), weights)
            assert abs(tuned + expected) < BOUND  # nothing here is cut off at the win bound
            assert pywrap.evaluate(board.fen(), weights, data) - tuned == expected, (row, board.fen())
            movers.add(board.turn)
            board.push(chess.Move.from_uci(uci))
    assert movers == {chess.WHITE, chess.BLACK}


def test_a_net_of_zeros_changes_no_score() -> None:
    rng = random.Random(11)
    weights = [rng.randint(-400, 400) for _ in range(COUNT)]
    nets = [encode(zero_net(16)), encode(zero_net(32, dense=True))]
    board = FowBoard()
    for uci in random_game(5, plies=40):
        for data in nets:
            assert pywrap.evaluate(board.fen(), weights, data) == pywrap.evaluate(board.fen(), weights), board.fen()
        board.push(chess.Move.from_uci(uci))


def test_without_a_net_the_score_is_the_tuned_one() -> None:
    weights = material_weights()
    assert pywrap.evaluate(ROOK_OR_KNIGHT, weights, None) == pywrap.evaluate(ROOK_OR_KNIGHT, weights) == 180
    assert pywrap.evaluate(ROOK_OR_KNIGHT, weights, b"") == 180


def test_the_score_is_rounded_to_the_nearest_centipawn_below_zero_as_above() -> None:
    weights = [0] * COUNT
    net = zero_net(16)
    net.bias[0] = QA  # one unit, fully on: the net says out * 300 / 1024
    for out, expected in ((1, 0), (2, 1), (-1, 0), (-2, -1), (5, 1), (-5, -1), (6, 2), (-6, -2), (1024, 300)):
        net.out[0] = out
        assert added(chess.STARTING_FEN, weights, net) == expected, out
    assert added(chess.STARTING_FEN, weights, replace(net, out_bias=-7)) == 300 - 7


def test_a_dense_input_is_shifted_down_with_rounding_towards_minus_infinity() -> None:
    weights = [0] * COUNT
    board, feats, phase = start_row()
    assert phase == 24
    net = zero_net(16, dense=True)
    net.out[:] = [32767] * 16
    net.bias[:] = [1] * 16
    # The phase alone: 24 * -2 = -48, and (-48 + 32) >> 6 is -1, so every unit is at 0.  Cutting the
    # fraction off instead would leave them at 1 and the net at 2 centipawns.
    net.dense[2 * K][:] = [-2] * 16
    assert net_from_row(net, board, feats, phase) == 0 and added(chess.STARTING_FEN, weights, net) == 0
    net.dense[2 * K][:] = [-1] * 16  # -24: (-24 + 32) >> 6 is 0
    assert net_from_row(net, board, feats, phase) == 2 and added(chess.STARTING_FEN, weights, net) == 2
    # A feature of each side: both have their two castling rights.
    net.dense[2 * K][:] = [0] * 16
    net.dense[NAMES.index("CASTLING")][:] = [32 * 100] * 16  # 2 * 3200 / 64 = +100
    net.dense[K + NAMES.index("CASTLING")][:] = [-32 * 60] * 16  # and -60
    expected = (16 * 41 * 41 * 32767 * SCORE + DEN // 2) // DEN  # every unit at 1 + 100 - 60
    assert net_from_row(net, board, feats, phase) == expected and added(chess.STARTING_FEN, weights, net) == expected


def test_thirty_two_pieces_at_the_limit_still_fit_the_sums() -> None:
    weights = [0] * COUNT
    net = zero_net(16)
    for row in net.piece:
        row[0], row[1] = PIECE_LIMIT, -PIECE_LIMIT
    net.bias[0], net.bias[1] = -32 * PIECE_LIMIT + 200, 32767  # at the start: 200 and 31
    net.out[0], net.out[1] = 4 * QB, -8 * QB
    expected = ((200 * 200 * 4 * QB - 31 * 31 * 8 * QB) * SCORE + DEN // 2) // DEN
    assert net_from_row(net, *start_row()) == expected
    assert added(chess.STARTING_FEN, weights, net) == expected
    net.piece[5][0] = PIECE_LIMIT + 1  # one more and they would not: such a file is not a net
    with pytest.raises(SearchError):
        pywrap.evaluate(chess.STARTING_FEN, weights, encode(net))


def test_the_widest_net_at_full_output_is_summed_in_sixty_four_bits() -> None:
    weights = [0] * COUNT
    net = zero_net(1024)
    net.bias[:] = [32767] * 1024
    net.out[:] = [32767] * 1024
    # Every unit at 255 with the largest weight: 32767 * 300 centipawns before the bias takes it back.
    assert added(chess.STARTING_FEN, weights, replace(net, out_bias=100 - 32767 * SCORE)) == 100
    net.out[:] = [-32768] * 1024
    assert added(chess.STARTING_FEN, weights, replace(net, out_bias=32768 * SCORE - 100)) == -100


def test_the_sum_is_cut_off_just_inside_the_win_bound() -> None:
    weights = material_weights()
    tuned = pywrap.evaluate(ROOK_OR_KNIGHT, weights)
    assert tuned == 180  # two rooks against a rook and a knight
    for out_bias, expected in ((BOUND - tuned, BOUND), (BOUND - tuned + 1, BOUND), (BOUND - tuned - 1, BOUND - 1),
                               (-BOUND - tuned, -BOUND), (-BOUND - tuned - 1, -BOUND), (-BOUND - tuned + 1, -BOUND + 1),
                               (2**31 - 1, BOUND), (-2**31, -BOUND)):
        assert pywrap.evaluate(ROOK_OR_KNIGHT, weights, encode(bias_net(out_bias))) == expected, out_bias
    loud = zero_net(16)
    loud.bias[:] = [QA] * 16
    loud.out[:] = [32767] * 16
    assert pywrap.evaluate(ROOK_OR_KNIGHT, weights, encode(replace(loud, out_bias=2**31 - 1))) == BOUND
    loud.out[:] = [-32768] * 16
    assert pywrap.evaluate(ROOK_OR_KNIGHT, weights, encode(replace(loud, out_bias=-2**31))) == -BOUND


# --------------------------------------------------------------------------- the file


def malformed() -> dict[str, bytes]:
    plain, full = zero_net(16), zero_net(16, dense=True)
    good, names = encode(plain), " ".join(NAMES).encode()
    short = replace(full, dense=full.dense[:-1])
    high = zero_net(16)
    high.piece[700][3] = -PIECE_LIMIT - 1
    return {
        "nothing but a header": good[:HEADER],
        "less than a header": good[:HEADER - 1],
        "another magic": b"FOWNET2\0" + good[8:],
        "no units": encode(zero_net(0)),
        "too few units": encode(zero_net(8)),
        "units not in sixteens": encode(zero_net(24)),
        "too many units": encode(zero_net(1040)),
        "a negative number of units": good[:8] + struct.pack("<i", -16) + good[12:],
        "one dense input too few": encode(short),
        "a negative number of dense inputs": good[:12] + struct.pack("<i", -1) + good[16:],
        "two bytes short": good[:-2],
        "a byte too long": good + b"\0",
        "the header of a wider net": good[:8] + struct.pack("<i", 32) + good[12:],
        "names of other features": encode(full, names.replace(b"VISION", b"VISIOM")),
        "names in another order": encode(full, " ".join(NAMES[1:] + NAMES[:1]).encode()),
        "a name missing": encode(full, " ".join(NAMES[:-1]).encode()),
        "names cut short": encode(full)[:-1],
        "no names": encode(full, b""),
        "a negative length of names": encode(full)[:20] + struct.pack("<i", -1) + encode(full)[24:],
        "names it has no use for": encode(plain, names),
        "a piece weight beyond the limit": encode(high),
    }


def test_the_good_files_behind_the_malformed_ones_are_accepted() -> None:
    weights = [0] * COUNT
    for net in (zero_net(16), zero_net(16, dense=True), zero_net(1024), zero_net(1024, dense=True)):
        assert pywrap.evaluate(chess.STARTING_FEN, weights, encode(net)) == 0


@pytest.mark.parametrize("what", sorted(malformed()))
def test_a_malformed_net_is_refused(what: str, tmp_path: Path) -> None:
    data = malformed()[what]
    with pytest.raises(SearchError):
        pywrap.evaluate(chess.STARTING_FEN, [0] * COUNT, data)
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as engine:
        with pytest.raises(SearchError):
            engine.set_eval_net(data)
    path = tmp_path / "net.bin"
    path.write_bytes(data)
    with pytest.raises(SearchError) as refused:
        pywrap.read_eval_net(path)
    assert str(path) in str(refused.value)


def test_a_net_file_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    for name, net in (("plain.bin", random_net(1, 16, False)), ("full.bin", random_net(2, 32, True))):
        path = tmp_path / name
        path.write_bytes(encode(net))
        assert pywrap.read_eval_net(path) == encode(net)
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")
    with pytest.raises(SearchError):  # to the library no bytes mean no net; a file of none is not a net
        pywrap.read_eval_net(empty)
    with pytest.raises(OSError):
        pywrap.read_eval_net(tmp_path / "missing.bin")


def test_a_net_needs_the_tuned_weights_it_corrects() -> None:
    data = encode(zero_net(16))
    with pytest.raises(SearchError):
        pywrap.evaluate(chess.STARTING_FEN, None, data)
    with pytest.raises(SearchError):
        pywrap.evaluate(chess.STARTING_FEN, [0] * (COUNT - 1), data)
    with pytest.raises(SearchError):
        pywrap.evaluate("not a position", [0] * COUNT, data)


# --------------------------------------------------------------------------- the search


def test_the_search_follows_the_net_it_is_given() -> None:
    # By material the rook is the piece to take.  With a net that prizes knights the knight is, even though
    # the rook is then taken back; without the net, or without the weights it corrects, it is the rook again.
    weights, net = material_weights(), encode(knight_net())
    assert added(ROOK_OR_KNIGHT, weights, knight_net()) == -3000
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as engine:
        engine.set_option("max_depth", 2)
        engine.set_option("prior_bonus", 0.0)
        engine.set_option("tt_megabytes", 8)  # what it remembers was scored by the evaluation of the time
        engine.reset([ROOK_OR_KNIGHT])
        engine.set_eval_weights(weights)
        move, before = engine.choose(100.0, 5.0)
        assert move == "b1b5"
        engine.set_eval_net(net)
        move, during = engine.choose(100.0, 5.0)
        assert move == "f1f5" and during["value"] != before["value"]
        with pytest.raises(SearchError):
            engine.set_eval_net(net[:-2])
        assert engine.choose(100.0, 5.0)[0] == "f1f5"  # a refused net leaves the one in force
        engine.set_eval_weights(None)
        assert engine.choose(100.0, 5.0)[0] == "b1b5"  # the hand-written evaluation has no net
        engine.set_eval_weights(weights)
        assert engine.choose(100.0, 5.0)[0] == "f1f5"
        engine.set_eval_net(None)
        move, after = engine.choose(100.0, 5.0)
        assert move == "b1b5" and after["value"] == before["value"]
        engine.set_eval_net(net)
        engine.set_eval_net(b"")
        assert engine.choose(100.0, 5.0)[0] == "b1b5"


def test_a_margin_leaves_the_net_out_only_far_outside_the_window() -> None:
    weights, net = material_weights(), encode(knight_net())
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as engine:
        engine.set_option("max_depth", 2)
        engine.set_option("prior_bonus", 0.0)
        engine.set_option("tt_megabytes", 8)
        engine.reset([ROOK_OR_KNIGHT])
        engine.set_eval_weights(weights)
        engine.set_eval_net(net)
        move, always = engine.choose(100.0, 5.0)
        assert move == "f1f5" and engine.get_option("net_margin") == 0
        engine.set_option("net_margin", 28000)  # wider than any score: the net is asked everywhere, as without a margin
        wide_move, wide = engine.choose(100.0, 5.0)
        assert (wide_move, wide["value"], wide["nodes"]) == (move, always["value"], always["nodes"])
        engine.set_option("net_margin", 1)  # the net only inside the window: still a search, and a legal move
        assert len(engine.choose(100.0, 5.0)[0]) >= 4
        # A net that says nothing is the tuned evaluation at any margin.
        engine.set_eval_net(encode(zero_net(16)))
        silent_move, silent = engine.choose(100.0, 5.0)
        engine.set_eval_net(None)
        engine.set_option("net_margin", 0)
        plain_move, plain = engine.choose(100.0, 5.0)
        assert (silent_move, silent["value"], silent["nodes"]) == (plain_move, plain["value"], plain["nodes"])


def test_beyond_its_largest_belief_the_net_is_left_out_of_the_whole_search() -> None:
    weights, net = material_weights(), encode(knight_net())
    two = [ROOK_OR_KNIGHT, ROOK_OR_KNIGHT.replace("4k3", "3k4")]  # the other king may stand on either square
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as engine:
        engine.set_option("max_depth", 2)
        engine.set_option("prior_bonus", 0.0)
        engine.set_option("tt_megabytes", 8)
        engine.reset(two)
        engine.set_eval_weights(weights)
        plain_move, plain = engine.choose(100.0, 5.0)
        engine.set_eval_net(net)
        net_move, with_net = engine.choose(100.0, 5.0)
        assert (plain_move, net_move) == ("b1b5", "f1f5") and plain["particles"] == 2
        assert engine.get_option("net_max_particles") == 0
        engine.set_option("net_max_particles", 1)  # two particles are beyond it: the tuned evaluation alone, tables and all
        move, without = engine.choose(100.0, 5.0)
        assert (move, without["value"], without["nodes"]) == (plain_move, plain["value"], plain["nodes"])
        engine.set_option("net_max_particles", 2)
        move, again = engine.choose(100.0, 5.0)
        assert (move, again["value"], again["nodes"]) == (net_move, with_net["value"], with_net["nodes"])


def test_large_beliefs_can_have_a_net_of_their_own() -> None:
    weights, net = material_weights(), encode(knight_net())
    two = [ROOK_OR_KNIGHT, ROOK_OR_KNIGHT.replace("4k3", "3k4")]
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as engine:
        engine.set_option("max_depth", 2)
        engine.set_option("prior_bonus", 0.0)
        engine.set_option("tt_megabytes", 8)
        engine.reset(two)
        engine.set_eval_weights(weights)
        plain_move, plain = engine.choose(100.0, 5.0)
        engine.set_option("net_max_particles", 1)
        engine.set_eval_net(encode(zero_net(16)))  # for one particle: says nothing
        assert engine.choose(100.0, 5.0)[0] == plain_move == "b1b5"
        engine.set_eval_net_heavy(net)  # for more: prizes knights
        move, heavy = engine.choose(100.0, 5.0)
        assert move == "f1f5" and heavy["value"] != plain["value"]
        engine.reset([ROOK_OR_KNIGHT])  # one particle: the first net again, tables and all
        assert engine.choose(100.0, 5.0)[0] == "b1b5"
        engine.reset(two)
        with pytest.raises(SearchError):
            engine.set_eval_net_heavy(net[:-2])
        assert engine.choose(100.0, 5.0)[0] == "f1f5"  # a refused net leaves the one in force
        engine.set_eval_net_heavy(None)
        move, after = engine.choose(100.0, 5.0)
        assert (move, after["value"], after["nodes"]) == (plain_move, plain["value"], plain["nodes"])


def test_a_net_in_one_engine_is_nobody_elses() -> None:
    weights, net = material_weights(), encode(knight_net())
    plain = pywrap.evaluate(ROOK_OR_KNIGHT), pywrap.evaluate(ROOK_OR_KNIGHT, weights)
    searched = pywrap.debug_search(ROOK_OR_KNIGHT, 2)
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as netted, \
            SearchEngine(True, seed=1, max_particles=10, threads=1) as other:
        for engine in (netted, other):
            engine.set_option("max_depth", 2)
            engine.set_option("prior_bonus", 0.0)
            engine.reset([ROOK_OR_KNIGHT])
            engine.set_eval_weights(weights)
        netted.set_eval_net(net)
        assert netted.choose(100.0, 5.0)[0] == "f1f5"
        assert other.choose(100.0, 5.0)[0] == "b1b5"
        assert netted.choose(100.0, 5.0)[0] == "f1f5"
        # Nor do the calls that take no engine see what a search left behind, or leave anything themselves.
        assert pywrap.debug_search(ROOK_OR_KNIGHT, 2) == searched
        assert pywrap.evaluate(ROOK_OR_KNIGHT, weights, net) == plain[1] - 3000
        assert (pywrap.evaluate(ROOK_OR_KNIGHT), pywrap.evaluate(ROOK_OR_KNIGHT, weights)) == plain
        assert pywrap.debug_search(ROOK_OR_KNIGHT, 2) == searched
        assert netted.choose(100.0, 5.0)[0] == "f1f5"


# --------------------------------------------------------------------------- the bots


def first_move(**arguments: object) -> tuple[dict, str]:
    """(statistics line, whole log) of a player's first move as White."""
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, budget_scale=0.05, log=log, **arguments)
    player.observe(observation(FowBoard(), chess.WHITE))
    player.choose(30.0)
    return json.loads(log.getvalue().splitlines()[-1]), log.getvalue()


def test_the_player_hands_the_net_to_the_engine_after_the_weights() -> None:
    weights = material_weights()
    plain, _ = first_move(eval_weights=weights)
    assert abs(plain["value"]) < 0.5
    # A net that gives whoever is to move 3000 centipawns: the value is all but decided, one way or the other
    # (a score that is not a king taken stays just short of 1).
    netted, log = first_move(eval_weights=weights, eval_net=encode(bias_net(3000)))
    assert abs(netted["value"]) > 0.9 and netted["fallbacks"] == 0 and "problem" not in log
    quiet, log = first_move(eval_weights=weights, eval_net=encode(zero_net(16)))
    assert abs(quiet["value"]) < 0.5 and "problem" not in log


def test_the_player_says_so_when_a_net_cannot_be_used() -> None:
    weights = material_weights()
    broken, log = first_move(eval_weights=weights, eval_net=encode(bias_net(3000))[:-2])
    assert "problem: evaluation net" in log and abs(broken["value"]) < 0.5 and broken["fallbacks"] == 0
    alone, log = first_move(eval_net=encode(bias_net(3000)))
    assert "problem: evaluation net" in log and abs(alone["value"]) < 0.5 and alone["fallbacks"] == 0


def test_a_net_file_that_cannot_be_used_does_not_stop_the_bot(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    good, bad = tmp_path / "net.bin", tmp_path / "bad.bin"
    good.write_bytes(encode(random_net(3, 16, True)))
    bad.write_bytes(good.read_bytes()[:-1])
    assert load_eval_net(None, "search_bot") is None
    assert load_eval_net(good, "search_bot") == good.read_bytes()
    assert capsys.readouterr().err == ""
    assert load_eval_net(bad, "search_bot") is None and load_eval_net(tmp_path / "missing.bin", "search_bot") is None
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("[search_bot] could not load the evaluation net") == 2


def write_files(tmp_path: Path, net: Net) -> tuple[Path, Path]:
    """(eval.json, net.bin) for a bot to start with."""
    weights, path = tmp_path / "eval.json", tmp_path / "net.bin"
    weights.write_text(json.dumps({"features": NAMES, "weights": material_weights()}))
    path.write_bytes(encode(net))
    return weights, path


def test_a_net_without_weights_is_an_error_when_the_bot_starts(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    _, net = write_files(tmp_path, zero_net(16))
    with pytest.raises(SystemExit) as stopped:
        search_bot.main(["--eval-net", str(net)])
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "--eval-net" in captured.err and "--eval-weights" in captured.err


def test_a_bot_process_started_with_a_net_plays_by_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights, net = write_files(tmp_path, bias_net(3000))
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.chdir(REPO)
    bot = [sys.executable, "-m", "sprint.bot.search_bot", "--seed", "4", "--threads", "1", "--budget-scale", "0.1",
           "--max-particles", "2000", "--eval-weights", str(weights)]
    base = [sys.executable, "starter/baseline.py", "--seed", "9"]
    values = {}
    for name, arguments in (("plain", []), ("netted", ["--eval-net", str(net)])):
        replay = run_match(bot + arguments, base, base=30, increment=0.5, max_plies=4)
        assert "failedSide" not in replay, replay.get("reason")
        stderr = replay.get("privateDiagnostics", {}).get("white", "")
        assert "problem" not in stderr and "could not load" not in stderr and "[protocol]" not in stderr
        lines = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
        assert len(lines) == 2 and all(line["fallbacks"] == 0 and line["depth"] >= 1 for line in lines)
        assert [line["sent"] for line in lines] == [replay["frames"][ply]["move"] for ply in (1, 3)]
        values[name] = abs(lines[0]["value"])
    assert values["plain"] < 0.5 and values["netted"] > 0.9


def test_the_hybrid_bot_takes_a_net_and_its_self_test_checks_the_file(tmp_path: Path,
                                                                     capsys: pytest.CaptureFixture) -> None:
    torch = pytest.importorskip("torch")
    from sprint.bot import hybrid_bot
    from sprint.train.model import FogNet

    torch.manual_seed(0)
    checkpoint = tmp_path / "ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, checkpoint)
    weights, net = write_files(tmp_path, random_net(4, 16, True))
    assert hybrid_bot.self_test(checkpoint, weights, eval_net=net) == []
    bad = tmp_path / "bad.bin"
    bad.write_bytes(net.read_bytes()[:-8])
    problems = hybrid_bot.self_test(checkpoint, weights, eval_net=bad)
    assert len(problems) == 1 and problems[0].startswith("evaluation net:")
    problems = hybrid_bot.self_test(checkpoint, eval_net=net)
    assert problems and all("evaluation net" in problem for problem in problems)

    with pytest.raises(SystemExit) as passed:
        hybrid_bot.main(["--checkpoint", str(checkpoint), "--eval-weights", str(weights), "--eval-net", str(net),
                         "--self-test"])
    assert passed.value.code == 0
    with pytest.raises(SystemExit) as failed:
        hybrid_bot.main(["--checkpoint", str(checkpoint), "--eval-weights", str(weights), "--eval-net", str(bad),
                         "--self-test"])
    assert failed.value.code == 1 and "evaluation net" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stopped:
        hybrid_bot.main(["--checkpoint", str(checkpoint), "--eval-net", str(net)])
    assert stopped.value.code == 2

    log = io.StringIO()
    player = hybrid_bot.HybridPlayer(chess.WHITE, hybrid_bot.load_net(checkpoint), threads=1, budget_scale=0.05, log=log,
                                     max_particles=200, eval_weights=material_weights(),
                                     eval_net=encode(bias_net(3000)))
    player.observe(observation(FowBoard(), chess.WHITE))
    player.choose(30.0)
    line = json.loads(log.getvalue().splitlines()[-1])
    assert abs(line["value"]) > 0.9 and line["fallbacks"] == 0 and "problem" not in log.getvalue()
