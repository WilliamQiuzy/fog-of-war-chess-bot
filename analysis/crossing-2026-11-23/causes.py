"""Independent reference of the crossing's bookkeeping (two explicit boards, the referee's own observation(),
fow_moves membership; the event test is cross.best_net, itself checked against seat-multi.py's judge in
test_cross.py) run on a random sample of (our book, test game) pairs:
1. it must agree with cross.py on outcome and stop ply;
2. it says what the opponent saw differently when a crossing diverged.
    python causes.py [PAIRS_PER_COLOUR]
One-off analysis code, not repository code.
"""
import json, pickle, random, sys
from collections import Counter
from pathlib import Path

import chess

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import cross
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}


def material(board, side):
    return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())


def judge(truth, move):
    white = truth.turn
    after = truth.copy(); after.push(move)
    king = after.king(white)
    gained = material(after, white) - material(truth, white)
    if king is None or after.is_attacked_by(not white, king):
        return gained - 1000
    best = 0
    for reply in fow_moves(after):
        nxt = after.copy(); nxt.push(reply)
        their = nxt.king(not white)
        if their is None or nxt.is_attacked_by(white, their):
            continue
        got = material(nxt, not white) - material(after, not white)
        if got > best:
            best = max(best, got - pywrap.capture_gain(nxt.fen()))
    return gained - best


def cause(a, b, us):
    mine = (lambda ch: ch.isupper()) if us else (lambda ch: ch.islower())
    ours = any(mine(x) and x != y for x, y in zip(a, b))        # a man of ours it sees now and did not see there
    theirs = any(mine(y) and x != y for x, y in zip(a, b))      # a man of the archived opponent's it saw then
    kind = "both" if ours and theirs else "a man of ours seen" if ours else "the archived man missing" if theirs else "empty / unseen squares only"
    return kind


def reference(book, us, g):
    """(outcome, ply, cause or None, when)"""
    opp = not us
    moves = [chess.Move.from_uci(u) for u in g["moves"]]
    S, O = FowBoard(), FowBoard()
    t = 0
    differed = None            # first observation that differed: (kind, when)
    book = list(book)
    while True:
        if S.turn == us:
            if not book:
                return "book_end", t, None, None
            if t >= len(moves):
                return "game_end", t, None, None
            move = chess.Move.from_uci(book.pop(0))
            if move not in fow_moves(S):
                return "book_illegal", t, None, None
            S.push(move); O.push(moves[t]); t += 1
            king = S.king(us)
            if king is None or S.is_attacked_by(opp, king):
                return "L", t, None, None
            net = cross.best_net(S)          # equal to the full maximum wherever it reaches 200 (test_cross.py)
            if net >= 200:
                return ("L" if material(S, us) - net <= -200 else "even"), t, None, None
        else:
            a, b = observation(S, opp), observation(O, opp)
            if differed is None and a != b:
                differed = (cause(a, b, us), "before its own move")
            if differed is not None:
                return "diverged", t, differed[0], differed[1], a == b   # a == b: a before-own-move-only check would not have stopped here
            if t >= len(moves):
                return "game_end", t, None, None
            if moves[t] not in fow_moves(S):
                return "opp_illegal", t, None, None
            S.push(moves[t]); O.push(moves[t]); t += 1
            king = S.king(opp)
            if king is None or S.is_attacked_by(us, king):
                return "W", t, None, None
            net = cross.best_net(S)          # equal to the full maximum wherever it reaches 200 (test_cross.py)
            if net >= 200:
                return ("W" if material(S, us) + net >= 200 else "even"), t, None, None
            a, b = observation(S, opp), observation(O, opp)
            if a != b:
                differed = (cause(a, b, us), "right after its own move")


if __name__ == "__main__":
    pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    rng = random.Random(9)
    lines = []
    for us in (True, False):
        books, games = data["books"][us], data["pool"]["test"][not us]
        kinds, whens, outcomes = Counter(), Counter(), Counter()
        naive_later = 0
        for _ in range(pairs):
            b, g = rng.choice(books), rng.choice(games)
            ref = reference(b["book"], us, g)
            fast = cross.cross([chess.Move.from_uci(u) for u in b["book"]], us, cross.Game(g, not us))
            assert ref[:2] == fast[:2], (b["id"], g["id"], ref, fast[:5])
            outcomes[ref[0]] += 1
            if ref[0] == "diverged":
                kinds[ref[2]] += 1; whens[ref[3]] += 1
                naive_later += ref[4]
        n = sum(kinds.values())
        lines.append(f"{'White' if us else 'Black'}: {pairs} random (our book, test game) pairs: reference and cross.py agree on all; outcomes {dict(outcomes)}")
        lines.append("   what differed in the first differing view: " + ", ".join(f"{k} {100.0 * v / n:.0f}%" for k, v in kinds.most_common()))
        lines.append("   that view was sent: " + ", ".join(f"{k} {100.0 * v / n:.0f}%" for k, v in whens.most_common())
                     + f"; divergences a before-own-move-only check would have missed at that ply: {naive_later} of {n} ({100.0 * naive_later / n:.1f}%)")
    print("\n".join(lines))
    (HERE / "causes.txt").write_text("\n".join(lines) + "\n")
