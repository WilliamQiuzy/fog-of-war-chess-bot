"""Does it matter whether the attacker was in view before it struck?  In archived games between strong teams:
every quiet move to a square the opponent does not see that newly attacks a piece it would win (exposure-match.py's
definition), split by whether the moving piece stood in the opponent's view just before the move, and what
happened next: the attacked piece moved away, the attacker was taken, or the piece was taken a move later.
    PYTHONPATH=. python stealth-test.py MIN_RATING MAX_GAMES [PER_PAIR]
One-off analysis script, not repository code.
"""
import collections, glob, gzip, json, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def one(moves):
    from sprint.starter_rules import FowBoard, fow_moves, observation
    c = collections.Counter()
    truth = FowBoard()
    seen_at = {}    # square of a piece -> the last ply at which the other side saw it there (pieces tracked by square)
    played = [chess.Move.from_uci(m) for m in moves]
    for t, move in enumerate(played):
        white = truth.turn
        view_other = observation(truth, not white)
        for sq, piece in truth.piece_map().items():
            if piece.color == white and view_other[sq] != "?":
                seen_at[sq] = t
        mover = truth.piece_at(move.from_square)
        event = None
        if 12 <= t < len(played) - 2 and mover is not None and truth.piece_at(move.to_square) is None:
            after = truth.copy(); after.push(move)
            if after.king(not white) is not None and after.piece_at(move.to_square) is not None and observation(after, not white)[move.to_square] == "?":
                for target in after.attacks(move.to_square):
                    piece = after.piece_at(target)
                    if piece is None or piece.color == white or piece.piece_type not in WORTH:
                        continue
                    if target in truth.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                        continue
                    if WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target):
                        event = target
                        break
        if event is not None:
            last = seen_at.get(move.from_square)
            ago = None if last is None else t - last
            when = "in view just before" if ago == 0 else "seen within its last 3 moves" if ago is not None and ago <= 6 else "not seen for longer, or never"
            kind = ("long" if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short") + " | " + when
            reply, then = played[t + 1], played[t + 2]
            c[(kind, "n")] += 1
            if reply.from_square == event:
                c[(kind, "moved away")] += 1
            elif reply.to_square == move.to_square:
                c[(kind, "attacker taken")] += 1
            elif then.to_square == event:
                c[(kind, "piece taken")] += 1
            else:
                c[(kind, "left, not taken")] += 1
        # a piece that moves takes its record with it
        if move.from_square in seen_at:
            seen_at[move.to_square] = seen_at.pop(move.from_square)
        else:
            seen_at.pop(move.to_square, None)
        truth.push(move)
    return c


if __name__ == "__main__":
    floor, limit = float(sys.argv[1]), int(sys.argv[2])
    per_pair = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    strong = {k for k, v in rating.items() if v >= floor}
    pairs = collections.Counter()
    games = []
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz")), reverse=True):
        with gzip.open(path, "rt") as source:
            for line in source:
                d = json.loads(line)
                if d["white"] in strong and d["black"] in strong and d["tc"] == [180.0, 2.0] and len(d["moves"]) >= 30 and d["createdAt"] >= "2026-11-01":
                    key = tuple(sorted((d["white"], d["black"])))
                    if pairs[key] < per_pair:
                        pairs[key] += 1
                        games.append(d["moves"])
        if len(games) >= limit * 3:
            break
    random.Random(11).shuffle(games)
    games = games[:limit]
    total = collections.Counter()
    with Pool(3) as pool:
        for c in pool.imap_unordered(one, games, chunksize=8):
            total.update(c)
    print(f"{len(games)} games between teams rated {floor:.0f}+ ({len(pairs)} pairings)")
    for kind in sorted({k[0] for k in total}):
        n = total[(kind, "n")]
        print(f"   {kind:46s} {n:5d} attacks: piece moved away {total[(kind, 'moved away')] / n:.0%}, attacker taken {total[(kind, 'attacker taken')] / n:.0%}, "
              f"piece taken next move {total[(kind, 'piece taken')] / n:.0%}, left and not taken {total[(kind, 'left, not taken')] / n:.0%}")
