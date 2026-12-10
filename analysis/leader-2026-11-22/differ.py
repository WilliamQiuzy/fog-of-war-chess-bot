"""Where the team's move and v9's choice differ (seat-replay.py output, level material, not in check): what the
two moves are and what they leave behind on the true board, paired.
    PYTHONPATH=. python differ.py SEAT.jsonl
One-off analysis script, not repository code.
"""
import collections, json, random, sys
from multiprocessing import Pool

import chess

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def open_attacks(board, white, fow_moves, observation):
    """(short, long): a hidden winning attack is open to `white`, to move in `board` (as in shape.py)."""
    short = long = False
    for move in fow_moves(board):
        mover = board.piece_at(move.from_square)
        if mover is None or board.piece_at(move.to_square) is not None:
            continue
        after = board.copy(); after.push(move)
        if after.king(not white) is None or after.piece_at(move.to_square) is None:
            continue
        if observation(after, not white)[move.to_square] != "?":
            continue
        for target in after.attacks(move.to_square):
            piece = after.piece_at(target)
            if piece is None or piece.color == white or piece.piece_type not in WORTH:
                continue
            if target in board.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                continue
            if WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target):
                if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                    long = True
                else:
                    short = True
                break
        if short and long:
            break
    return short, long


def describe(fen, uci, fow_moves, observation, FowBoard):
    board = FowBoard(fen)
    white = board.turn
    move = chess.Move.from_uci(uci)
    mover = board.piece_at(move.from_square)
    forward = (chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) * (1 if white else -1)
    out = {"moves a " + NAMES[mover.piece_type]: 1.0, "capture": float(board.piece_at(move.to_square) is not None),
           "ranks forward": float(forward), "goes back": float(forward < 0)}
    after = board.copy(); after.push(move)
    if after.king(white) is None or after.king(not white) is None:
        return out
    pieces = [sq for sq, p in after.piece_map().items() if p.color == white and p.piece_type in WORTH]
    loose = [sq for sq in pieces if not after.is_attacked_by(white, sq)]
    out["unguarded pieces after"] = float(len(loose))
    out["pieces attacked after"] = float(sum(after.is_attacked_by(not white, sq) for sq in pieces))
    out["unguarded and attacked after"] = float(sum(after.is_attacked_by(not white, sq) for sq in loose))
    short, long = open_attacks(after, not white, fow_moves, observation)
    out["hidden winning attack open to them after, short"] = float(short)
    out["hidden winning attack open to them after, long"] = float(long)
    mine, theirs = observation(after, white), observation(after, not white)
    out["squares I see after"] = float(sum(ch != "?" for ch in mine))
    out["their pieces I see after"] = float(sum(mine[sq] != "?" for sq, p in after.piece_map().items() if p.color != white))
    out["my pieces they see after"] = float(sum(theirs[sq] != "?" for sq in pieces))
    out["lands in their view"] = float(theirs[move.to_square] != "?")
    out["lands guarded"] = float(after.is_attacked_by(white, move.to_square))
    out["lands attacked"] = float(after.is_attacked_by(not white, move.to_square))
    queen = [sq for sq, p in after.piece_map().items() if p.color == white and p.piece_type == chess.QUEEN]
    if queen:
        out["queen's rank from home after"] = float(chess.square_rank(queen[0]) if white else 7 - chess.square_rank(queen[0]))
    return out


def one(game):
    from sprint.starter_rules import FowBoard, fow_moves, observation
    rows = []
    for d in game["decisions"]:
        if abs(d["balance"]) > 2 or d["in_check"] or d["played"] == d["chosen"]:
            continue
        try:
            rows.append((describe(d["fen"], d["played"], fow_moves, observation, FowBoard),
                         describe(d["fen"], d["chosen"], fow_moves, observation, FowBoard)))
        except Exception:  # noqa: BLE001 - an odd position is skipped
            continue
    return rows


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    with Pool(3) as pool:
        per_game = pool.map(one, games, chunksize=4)
    rows = [r for g in per_game for r in g]
    keys = sorted({k for a, b in rows for k in list(a) + list(b)})
    print(f"== {games[0]['team']}: {len(rows)} decisions where the team's move and v9's choice differ (level material, not in check)")
    rng = random.Random(1)
    for key in keys:
        def mean(sample, which):
            values = [pair[which].get(key, 0.0) for pair in sample if key in pair[0] or key in pair[1] or key.startswith("moves a")]
            return sum(values) / max(1, len(values))
        team, v9 = mean(rows, 0), mean(rows, 1)
        sims = []
        for _ in range(400):
            pick = [per_game[rng.randrange(len(per_game))] for _ in per_game]
            sample = [r for g in pick for r in g]
            sims.append(mean(sample, 0) - mean(sample, 1))
        sims.sort()
        low, high = sims[10], sims[389]
        mark = " *" if low > 0 or high < 0 else ""
        print(f"   {key:50s} team {team:7.3f}   v9 {v9:7.3f}   difference {team - v9:+.3f} ({low:+.3f} to {high:+.3f}){mark}")
