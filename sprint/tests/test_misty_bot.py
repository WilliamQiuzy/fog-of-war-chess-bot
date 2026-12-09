"""Translating course observations into what the Misty engine expects.

Only the translation is tested here; it needs neither Misty nor Stockfish.
"""
from __future__ import annotations

import chess

from sprint.opponents.misty_bot import observation_fields
from sprint.starter_rules import FowBoard, observation


def view_after(fen: str, uci: str, side: chess.Color) -> tuple[str, str]:
    """``side``'s observation before and after ``uci`` is played from ``fen``."""
    board = FowBoard(fen)
    before = observation(board, side)
    board.push_uci(uci)
    return before, observation(board, side)


def own_squares(view: str, side: chess.Color) -> set[int]:
    return {square for square, symbol in enumerate(view) if symbol.isalpha() and symbol.isupper() == side}


def test_mask_and_pieces_are_exactly_the_squares_the_course_shows() -> None:
    before, after = view_after(chess.STARTING_FEN, "e2e4", chess.WHITE)
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=True)
    assert set(fields["visibility_mask"]) == {square for square in range(64) if after[square] != "?"}
    assert fields["visible_pieces"][chess.E4] == chess.Piece(chess.PAWN, chess.WHITE)
    assert all(after[square] not in "?-" for square in fields["visible_pieces"])
    assert len(fields["visible_pieces"]) == 16  # nothing of Black's is in view yet


def test_my_own_move_reports_the_square_i_left_and_no_landing() -> None:
    before, after = view_after(chess.STARTING_FEN, "g1f3", chess.WHITE)
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=True)
    assert fields["own_capture_square"] == chess.G1
    assert fields["opp_capture_landing_square"] is None


def test_their_quiet_move_takes_nothing() -> None:
    before, after = view_after("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "g8f6", chess.WHITE)
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=False)
    assert fields["own_capture_square"] is None and fields["opp_capture_landing_square"] is None


def test_a_capture_i_can_see_lands_on_the_square_of_the_piece_it_took() -> None:
    # Black's knight takes the pawn on e4, which the pawn on d3 still watches.
    before, after = view_after("rnbqkb1r/pppppppp/5n2/8/4P3/3P4/PPP2PPP/RNBQKBNR b KQkq - 0 2", "f6e4", chess.WHITE)
    assert after[chess.E4] == "n"
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=False)
    assert fields["own_capture_square"] == chess.E4 and fields["opp_capture_landing_square"] == chess.E4


def test_a_capture_i_cannot_see_is_still_taken_to_land_there() -> None:
    # The bishop on a6 is taken by the b7 pawn; nothing of White's reaches a6 afterwards.
    before, after = view_after("rnbqkbnr/pppppppp/B7/8/8/4P3/PPPP1PPP/RNBQK1NR b KQkq - 0 1", "b7a6", chess.WHITE)
    assert after[chess.A6] == "?"
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=False)
    assert fields["own_capture_square"] == chess.A6 and fields["opp_capture_landing_square"] == chess.A6


def test_en_passant_seen_as_an_empty_square_has_no_landing_there() -> None:
    # White's e-pawn has just gone two squares; the d4 pawn takes it in passing.  The knight on c3 sees e4 empty.
    before, after = view_after("rnbqkbnr/ppp1pppp/8/8/3pP3/2N5/PPPP1PPP/R1BQKBNR b KQkq e3 0 1", "d4e3", chess.WHITE)
    assert after[chess.E4] == "-"
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=False)
    assert fields["own_capture_square"] == chess.E4 and fields["opp_capture_landing_square"] is None


def test_en_passant_out_of_view_is_taken_for_an_ordinary_capture() -> None:
    # The known limitation: nothing of White's reaches e4, so the pawn looks as if it was taken where it stood.
    before, after = view_after("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQR1K1 b kq e3 0 1", "d4e3", chess.WHITE)
    assert after[chess.E4] == "?"
    fields = observation_fields(after, own_squares(before, chess.WHITE), chess.WHITE, own_move=False)
    assert fields["opp_capture_landing_square"] == chess.E4


def test_black_sees_the_same_translation_from_its_side() -> None:
    before, after = view_after("rnbqkbnr/pppp1ppp/8/4p3/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2", "d4e5", chess.BLACK)
    fields = observation_fields(after, own_squares(before, chess.BLACK), chess.BLACK, own_move=False)
    assert fields["own_capture_square"] == chess.E5
    assert fields["visible_pieces"].get(chess.E8) == chess.Piece(chess.KING, chess.BLACK)
