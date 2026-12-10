"""Fast observation for the FoW variant, validated against the referee's `observation` (see selfcheck()).

Read-only helper for the scientist-2026-12-03 analysis; not repo code.
"""
from __future__ import annotations

import chess

BB_SQUARES = chess.BB_SQUARES
PAWN_ATT = chess.BB_PAWN_ATTACKS
RANK_2 = chess.BB_RANK_2
RANK_7 = chess.BB_RANK_7


def visible_mask(board: chess.Board, side: bool) -> int:
    own = board.occupied_co[side]
    other = board.occupied_co[not side]
    occ = board.occupied
    vis = own
    pawns = board.pawns & own
    rest = own & ~pawns
    not_own = ~own & chess.BB_ALL
    attacks_mask = board.attacks_mask
    for sq in chess.scan_forward(rest):
        vis |= attacks_mask(sq) & not_own
    ep = board.ep_square if side == board.turn else None
    if side:
        single = (pawns << 8) & ~occ & chess.BB_ALL
        double = ((single & chess.BB_RANK_3) << 8) & ~occ
    else:
        single = (pawns >> 8) & ~occ
        double = ((single & chess.BB_RANK_6) >> 8) & ~occ
    vis |= single | double
    for sq in chess.scan_forward(pawns):
        att = PAWN_ATT[side][sq]
        vis |= att & other
        if ep is not None and att & BB_SQUARES[ep] and not occ & BB_SQUARES[ep]:
            # python-chess pseudo-legal ep: capturer on rank 5 (white) / 4 (black); the victim sits behind the ep square
            rank = chess.square_rank(sq)
            if (side and rank == 4) or (not side and rank == 3):
                victim = ep - 8 if side else ep + 8
                vis |= BB_SQUARES[ep] | BB_SQUARES[victim]
    return vis


def observation_fast(board: chess.Board, side: bool) -> str:
    vis = visible_mask(board, side)
    out = []
    piece_at = board.piece_at
    for sq in range(64):
        if vis >> sq & 1:
            p = piece_at(sq)
            out.append(p.symbol() if p else '-')
        else:
            out.append('?')
    return ''.join(out)


def board_string(board: chess.Board) -> str:
    piece_at = board.piece_at
    return ''.join((piece_at(sq).symbol() if piece_at(sq) else '-') for sq in range(64))


def selfcheck(games, limit_plies=400):
    """Compare with the referee on every ply of the given move lists. Returns (positions, mismatches)."""
    from sprint.starter_rules import FowBoard, observation
    n = bad = 0
    for moves in games:
        b = FowBoard()
        for i, m in enumerate(moves[:limit_plies]):
            for side in (True, False):
                n += 1
                if observation(b, side) != observation_fast(b, side):
                    bad += 1
            b.push(chess.Move.from_uci(m))
        for side in (True, False):
            n += 1
            if observation(b, side) != observation_fast(b, side):
                bad += 1
    return n, bad
