"""The tuned evaluation: its feature counts, the fitting rows, and the score built from them.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_features.py

A feature of a position is read through the evaluation itself: with a weight of
one centipawn on that feature alone, the score is the count.
"""
from __future__ import annotations

import random

import chess
import pytest

from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine, SearchError
from sprint.starter_rules import FowBoard, fow_moves, observation

NAMES = pywrap.eval_layout()
K = len(NAMES)
COUNT = pywrap.eval_weight_count()
UNIT = 16
FULL_PHASE = 24
PSQ = 2 * 6 * 64


def one_hot(name: str, other: bool = False) -> list[int]:
    weights = [0] * COUNT
    for end in range(2):
        weights[PSQ + (2 * K if other else 0) + end * K + NAMES.index(name)] = UNIT
    return weights


def feature(fen: str, name: str, other: bool = False) -> int:
    """The count for the side to move (or the other side) in a position."""
    return pywrap.evaluate(fen, one_hot(name, other))


def features(fen: str, other: bool = False) -> dict[str, int]:
    return {name: value for name in NAMES if (value := feature(fen, name, other))}


def random_game(seed: int, plies: int = 60) -> list[str]:
    rng = random.Random(seed)
    board = FowBoard()
    moves: list[str] = []
    while len(moves) < plies:
        king = board.king(not board.turn)
        if king is None or board.is_attacked_by(board.turn, king):
            break
        legal = list(fow_moves(board))
        if not legal:
            break
        move = rng.choice(legal)
        moves.append(move.uci())
        board.push(move)
    return moves


def test_layout_names_are_distinct_and_sized() -> None:
    assert len(set(NAMES)) == K and K >= 40
    assert COUNT == PSQ + 4 * K + 2


def test_lines_into_the_king_are_split_by_what_its_side_sees() -> None:
    # King g1 behind f2 g2 h2: the first rank is open, and only f1 and h1 are seen.
    fen = "3r2k1/8/8/8/8/8/5PPP/6K1 w - - 0 1"
    got = features(fen)
    assert got["RANK_UNSEEN_1"] == 5 and got["RANK_SEEN_1"] == 2
    assert "RANK_UNSEEN_2" not in got and "FILE_UNSEEN_1" not in got and "DIAG_UNSEEN_1" not in got
    assert got["SHELTER_NEAR"] == 3
    # A rook on f1 looks down the whole rank.
    guarded = features("3r2k1/8/8/8/8/8/5PPP/5RK1 w - - 0 1")
    assert "RANK_UNSEEN_1" not in guarded and guarded["RANK_SEEN_1"] == 1
    # Two heavy pieces switch on the second count; no heavy piece, no count at all.
    assert features("3rr1k1/8/8/8/8/8/5PPP/6K1 w - - 0 1")["RANK_UNSEEN_2"] == 5
    assert "RANK_UNSEEN_1" not in features("3b2k1/8/8/8/8/8/5PPP/6K1 w - - 0 1")


def test_the_other_side_has_its_own_counts() -> None:
    fen = "3r2k1/8/8/8/8/8/5PPP/6K1 b - - 0 1"
    assert feature(fen, "RANK_UNSEEN_1", other=True) == 5
    # Black's king: d8 holds its own rook, so the rank is open from e8 to f8 and h8.
    assert "RANK_UNSEEN_1" not in features(fen)  # White has no rook or queen


def test_check_is_told_apart_by_whether_the_checker_is_seen() -> None:
    unseen = "6k1/8/8/8/8/8/5PPP/r5K1 w - - 0 1"
    assert features(unseen)["IN_CHECK_UNSEEN"] == 1 and "IN_CHECK_SEEN" not in features(unseen)
    seen = "6k1/8/8/8/3Q4/8/5PPP/r5K1 w - - 0 1"  # the queen looks at a1
    assert features(seen)["IN_CHECK_SEEN"] == 1 and "IN_CHECK_UNSEEN" not in features(seen)


def test_checks_the_enemy_could_give_are_counted_by_whether_they_would_be_seen() -> None:
    # The rook can drop to d1, a square White does not see; with a white rook on f1 it would be seen.
    assert features("3r2k1/8/8/8/8/8/5PPP/6K1 w - - 0 1")["UNSEEN_CHECK_ROOK"] == 1
    guarded = features("3r2k1/8/8/8/8/8/5PPP/5RK1 w - - 0 1")
    assert "UNSEEN_CHECK_ROOK" not in guarded and "SEEN_CHECKS" not in guarded  # d1 no longer reaches the king
    seen = features("3r2k1/8/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert "UNSEEN_CHECK_ROOK" not in seen and seen["SEEN_CHECKS"] == 1
    # A queen has both ways in: d1 along the rank and d4 on the diagonal... which f2 blocks.
    assert features("3q2k1/8/8/8/8/8/5PPP/6K1 w - - 0 1")["UNSEEN_CHECK_QUEEN"] == 1
    assert features("6k1/8/8/8/8/8/5PPP/3n2K1 w - - 0 1").get("UNSEEN_CHECK_KNIGHT", 0) == 0  # e3, b2, c3, f2: none checks
    knight = features("6k1/8/8/8/3n4/8/5PPP/6K1 w - - 0 1")  # e2 is out of sight, f3 is where the f-pawn can go
    assert knight["UNSEEN_CHECK_KNIGHT"] == 1 and knight["SEEN_CHECKS"] == 1


def test_unseen_pieces_bearing_on_the_king_or_on_a_piece() -> None:
    near = features("6k1/8/8/8/4n3/8/5PPP/6K1 w - - 0 1")
    assert near["ZONE_KNIGHT"] == 1 and near["ZONE_UNSEEN"] == 1
    stalked = features("4k3/1b6/8/3N4/8/8/8/4K3 w - - 0 1")
    assert stalked["STALKED_MINOR"] == 1 and stalked["HANGING_KNIGHT"] == 1
    # Once the bishop is in sight the knight is merely attacked.
    assert "STALKED_MINOR" not in features("4k3/1b6/8/3N4/8/8/8/1R2K3 w - - 0 1")
    assert features("4k3/1b6/8/3Q4/8/8/8/4K3 b - - 0 1", other=True).get("STALKED_QUEEN", 0) == 0  # the queen sees b7
    assert features("4k3/8/2n5/8/3Q4/8/8/4K3 w - - 0 1")["STALKED_QUEEN"] == 1


def test_pieces_that_nothing_of_their_own_guards() -> None:
    # The queen on h5 guards the knight on d5 along the rank; nothing guards the queen or the rook on a1.
    got = features("4k3/8/8/3N3Q/8/8/1P6/R3K3 w - - 0 1")
    assert got["LOOSE_QUEEN"] == 1 and got["LOOSE_ROOK"] == 1 and "LOOSE_MINOR" not in got
    assert got["LOOSE_FAR"] == 1  # the queen stands in the far half of the board, the rook does not
    alone = features("4k3/8/8/3N4/8/8/1P6/R3K3 w - - 0 1")
    assert alone["LOOSE_MINOR"] == 1 and alone["LOOSE_FAR"] == 1 and alone["LOOSE_ROOK"] == 1
    assert not any(name.startswith("LOOSE") for name in features("4k3/8/8/3N4/8/8/1P6/R3K3 w - - 0 1", other=True))
    # A pawn guards as well as a piece does; so does the king.
    assert "LOOSE_MINOR" not in features("4k3/8/8/3N4/4P3/8/8/4K3 w - - 0 1")
    assert "LOOSE_ROOK" not in features("4k3/8/8/8/8/8/8/3RK3 w - - 0 1")


def test_loose_pieces_passed_pawns_and_rook_files() -> None:
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    assert features(fen)["HANGING_PAWN"] == 1  # e5: attacked by the knight, guarded by nothing
    assert "HANGING_PAWN" not in features(fen, other=True)
    pawns = "4k3/p7/8/4P3/8/8/8/R3K3 w Q - 0 1"
    got = features(pawns)
    assert got["PASSED_5"] == 1 and got["ISOLATED"] == 1 and got["CASTLING"] == 1
    assert got["ROOK_HALF_OPEN"] == 1 and "ROOK_OPEN" not in got
    assert features(pawns, other=True)["PASSED_2"] == 1
    assert features("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")["ROOK_OPEN"] == 1
    assert features("4k3/8/8/2n5/3P4/8/8/3RK3 b - - 0 1")["MINOR_BY_PAWN"] == 1


@pytest.mark.parametrize("seed", range(8))
def test_what_a_side_sees_is_what_the_referee_shows_it(seed: int) -> None:
    board = FowBoard()
    for uci in random_game(300 + seed, plies=70):
        board.push(chess.Move.from_uci(uci))
        king = board.king(not board.turn)
        if king is None or board.is_attacked_by(board.turn, king):
            break
        for side in (board.turn, not board.turn):
            view = observation(board, side)
            own, enemy = ("PNBRQK", "pnbrqk") if side == chess.WHITE else ("pnbrqk", "PNBRQK")
            other = side != board.turn
            assert feature(board.fen(), "VISION", other) == sum(ch != "?" and ch not in own for ch in view), board.fen()
            assert feature(board.fen(), "ENEMY_SEEN", other) == sum(ch in enemy for ch in view), board.fen()


@pytest.mark.parametrize("seed", range(6))
def test_a_position_and_its_mirror_image_score_the_same(seed: int) -> None:
    rng = random.Random(100 + seed)
    weights = [rng.randint(-400, 400) for _ in range(COUNT)]
    board = FowBoard()
    for uci in random_game(seed):
        board.push(chess.Move.from_uci(uci))
        mirrored = board.mirror()
        assert pywrap.evaluate(board.fen(), weights) == pywrap.evaluate(mirrored.fen(), weights), board.fen()


def score_from_row(board: list[int], feats: list[int], phase: int, weights: list[int]) -> int:
    """The evaluation's arithmetic, redone here from one fitting row."""
    ends = []
    for end in range(2):
        total = weights[PSQ + 4 * K + end]
        for i in range(K):
            total += weights[PSQ + end * K + i] * feats[i] + weights[PSQ + 2 * K + end * K + i] * feats[K + i]
        for square, code in enumerate(board):
            if 1 <= code <= 6:
                total += weights[end * 384 + (code - 1) * 64 + square]
            elif code >= 7:
                total -= weights[end * 384 + (code - 7) * 64 + (square ^ 56)]
        ends.append(total)
    mixed = ends[0] * phase + ends[1] * (FULL_PHASE - phase)
    magnitude = abs(mixed) // (FULL_PHASE * UNIT)
    return magnitude if mixed >= 0 else -magnitude


@pytest.mark.parametrize("seed", range(4))
def test_fitting_rows_reproduce_the_score_of_every_position(seed: int) -> None:
    rng = random.Random(200 + seed)
    weights = [rng.randint(-400, 400) for _ in range(COUNT)]
    moves = random_game(seed, plies=80)
    rows, boards, feats, phases = pywrap.game_features(moves)
    assert rows == len(moves)
    board = FowBoard()
    for row, uci in enumerate(moves):
        expected = score_from_row(list(boards[64 * row:64 * row + 64]), list(feats[2 * K * row:2 * K * (row + 1)]),
                                  phases[row], weights)
        assert pywrap.evaluate(board.fen(), weights) == expected, (row, board.fen())
        board.push(chess.Move.from_uci(uci))


def test_fitting_rows_show_the_board_from_the_movers_side() -> None:
    rows, boards, _, phases = pywrap.game_features(["e2e4", "e7e5"])
    assert rows == 2 and list(phases[:2]) == [FULL_PHASE, FULL_PHASE]
    first, second = list(boards[:64]), list(boards[64:128])
    assert first[chess.E1] == 6 and first[chess.E2] == 1 and first[chess.E8] == 12
    # Black to move: its own king is on "e1" of its view, White's pawn on e4 shows on "e5".
    assert second[chess.E1] == 6 and second[chess.E8] == 12 and second[chess.E5] == 7 and second[chess.E4] == 0


def test_a_move_that_cannot_be_played_is_refused() -> None:
    with pytest.raises(SearchError):
        pywrap.game_features(["e2e4", "e2e4"])
    with pytest.raises(SearchError):
        pywrap.evaluate(chess.STARTING_FEN, [0] * (COUNT - 1))


def test_weights_file_must_match_the_library(tmp_path) -> None:
    import json

    good = tmp_path / "eval.json"
    good.write_text(json.dumps({"features": NAMES, "weights": list(range(COUNT))}))
    assert pywrap.read_eval_weights(good) == list(range(COUNT))
    for features, weights in ((NAMES + ["NO_SUCH_FEATURE"], [0] * (COUNT + 4)), (NAMES, [0] * (COUNT - 1)),
                              (NAMES[:-1] + NAMES[:1], [0] * COUNT)):
        stale = tmp_path / "stale.json"
        stale.write_text(json.dumps({"features": features, "weights": weights}))
        with pytest.raises(SearchError):
            pywrap.read_eval_weights(stale)


def test_weights_fitted_before_a_feature_existed_score_as_if_it_weighed_nothing(tmp_path) -> None:
    import json

    rng = random.Random(9)
    older = [name for name in NAMES if name not in ("VISION", "CASTLING")]
    values = [rng.randint(-400, 400) for _ in range(PSQ + 4 * len(older) + 2)]
    path = tmp_path / "older.json"
    path.write_text(json.dumps({"features": older, "weights": values}))
    full = pywrap.read_eval_weights(path)
    assert len(full) == COUNT and full[:PSQ] == values[:PSQ] and full[-2:] == values[-2:]
    for block in range(4):
        for name in NAMES:
            got = full[PSQ + block * K + NAMES.index(name)]
            assert got == (values[PSQ + block * len(older) + older.index(name)] if name in older else 0)


def test_the_search_follows_the_weights_it_is_given() -> None:
    # One free capture: a rook or a knight.  The hand-written evaluation takes the rook; weights
    # that prize knights above everything take the knight, and clearing them takes the rook again.
    fen = "4k3/8/8/1r3n2/8/8/8/1R2KR2 w - - 0 1"
    knights_only = [0] * COUNT
    for end in range(2):
        for square in range(64):
            knights_only[end * 384 + 1 * 64 + square] = 900 * UNIT
    with SearchEngine(True, seed=1, max_particles=10, threads=1) as engine:
        engine.set_option("max_depth", 2)
        engine.set_option("prior_bonus", 0.0)
        engine.reset([fen])
        assert engine.choose(100.0, 5.0)[0] == "b1b5"
        engine.set_eval_weights(knights_only)
        assert engine.choose(100.0, 5.0)[0] == "f1f5"
        engine.set_eval_weights(None)
        assert engine.choose(100.0, 5.0)[0] == "b1b5"
        with pytest.raises(SearchError):
            engine.set_eval_weights([1, 2, 3])


def test_the_bit_counting_build_is_loaded_only_where_the_cpu_can_run_it(tmp_path, monkeypatch) -> None:
    fast = tmp_path / "libfowsearch-popcnt.so"
    info = tmp_path / "cpuinfo"
    monkeypatch.setattr(pywrap, "POPCNT_LIBRARY", fast)
    monkeypatch.setattr(pywrap, "CPU_INFO", info)
    assert pywrap.default_library() == pywrap.DEFAULT_LIBRARY  # no such build, no CPU information
    fast.write_bytes(b"")
    assert pywrap.default_library() == pywrap.DEFAULT_LIBRARY  # the build alone is not enough
    info.write_text("processor\t: 0\nflags\t\t: fpu sse2 ssse3 cx16\n")
    assert not pywrap.cpu_counts_bits() and pywrap.default_library() == pywrap.DEFAULT_LIBRARY
    info.write_text("processor\t: 0\nmodel name\t: popcnt-less\nflags\t\t: fpu sse2 popcnt cx16\n")
    assert pywrap.cpu_counts_bits() and pywrap.default_library() == fast
    fast.unlink()
    assert pywrap.default_library() == pywrap.DEFAULT_LIBRARY


def test_the_wide_vector_build_needs_both_its_instructions(tmp_path, monkeypatch) -> None:
    fast, wide, info = tmp_path / "libfowsearch-popcnt.so", tmp_path / "libfowsearch-avx2.so", tmp_path / "cpuinfo"
    monkeypatch.setattr(pywrap, "POPCNT_LIBRARY", fast)
    monkeypatch.setattr(pywrap, "AVX2_LIBRARY", wide)
    monkeypatch.setattr(pywrap, "CPU_INFO", info)
    fast.write_bytes(b"")
    wide.write_bytes(b"")
    assert pywrap.default_library() == pywrap.DEFAULT_LIBRARY  # no CPU information
    info.write_text("processor\t: 0\nflags\t\t: fpu sse2 popcnt cx16\n")
    assert pywrap.default_library() == fast
    info.write_text("processor\t: 0\nflags\t\t: fpu sse2 avx2 cx16\n")
    assert pywrap.default_library() == pywrap.DEFAULT_LIBRARY  # avx2 without popcnt: neither copy
    info.write_text("processor\t: 0\nflags\t\t: fpu sse2 popcnt avx avx2 cx16\n")
    assert pywrap.default_library() == wide
    wide.unlink()
    assert pywrap.default_library() == fast
