"""Checks of cross.py: fast observation against the referee's, legality shortcut, clean judge against the
original, the mandatory self-crossing sanity test, and hand-made observation-equality cases.
    PYTHONPATH=.:$HOME/fow-sprint/runs/analysis/openings-2026-11-22 python .../test_cross.py
"""
import glob, json, random, sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).parent))
import cross
from cross import Game, best_net, cross as run, judge, key_string, legal as is_legal, obs_key
from load import load
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}


def original_judge(truth, move):
    """seat-multi.py's judge, verbatim but for the mover taken from the board."""
    white = truth.turn

    def material(board, side):
        return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())
    after = truth.copy(); after.push(move)
    king = after.king(white)
    gained = material(after, white) - material(truth, white)
    if king is None or after.is_attacked_by(not white, king):
        return [gained - 1000, 1]
    best = 0
    for reply in fow_moves(after):
        nxt = after.copy(); nxt.push(reply)
        their = nxt.king(not white)
        if their is None or nxt.is_attacked_by(white, their):
            continue
        got = material(nxt, not white) - material(after, not white)
        if got > best:
            best = max(best, got - pywrap.capture_gain(nxt.fen()))
    return [gained - best, 0]


def test_observation_and_judge(games):
    rng = random.Random(1)
    positions = judged = nets = 0
    for g in games:
        board = FowBoard()
        for uci in g["moves"]:
            for side in (True, False):
                assert key_string(board, side) == observation(board, side), (board.fen(), side)
            other = board.copy(stack=False)
            assert (obs_key(board, True) == obs_key(other, True))
            legal = fow_moves(board)
            if legal and board.king(True) is not None and board.king(False) is not None:
                # legality shortcut on the legal moves and on random other moves
                for move in legal:
                    assert is_legal(board, move)
                for _ in range(30):
                    move = chess.Move(rng.randrange(64), rng.randrange(64))
                    assert is_legal(board, move) == (move in legal), (board.fen(), move)
                king = board.king(board.turn)
                for target in (0, 7, 56, 63, 2, 6, 58, 62):      # castling notations in particular
                    move = chess.Move(king, target)
                    assert is_legal(board, move) == (move in legal), (board.fen(), move)
                # judge on every capture / promotion and a few quiet moves
                sample = [m for m in legal if board.is_capture(m) or m.promotion] + rng.sample(legal, min(3, len(legal)))
                top = 0
                for move in sample:
                    mine, theirs = judge(board, move), original_judge(board, move)
                    assert list(mine) == theirs, (board.fen(), move, mine, theirs)
                    judged += 1
                if rng.random() < 0.15:   # best_net against the full maximum
                    full = max(original_judge(board, m)[0] for m in legal)
                    fast = best_net(board)
                    assert (fast >= 200) == (full >= 200) and (fast < 200 or fast == full), (board.fen(), fast, full)
                    nets += 1
            positions += 1
            board.push(chess.Move.from_uci(uci))
    print(f"observation: {positions} positions x 2 sides equal to the referee's; judge equal on {judged} moves; best_net on {nets} positions")


def test_self_crossing(games, label):
    """Crossing a game's own moves for one colour with that same game runs to the end with no divergence."""
    cross.EVENTS = False
    count = 0
    for g in games:
        moves = [chess.Move.from_uci(u) for u in g["moves"]]
        for us in (True, False):
            G = Game(g, not us, limit=None)
            book = moves[0::2] if us else moves[1::2]
            out = run(book, us, G)
            assert out[0] in ("book_end", "game_end") and out[1] == len(moves), (g["id"], us, out[:2], len(moves))
            count += 1
    cross.EVENTS = True
    # with the events on, the same crossing may stop at W / L / even but never diverges or is illegal
    kinds = {}
    for g in games:
        moves = [chess.Move.from_uci(u) for u in g["moves"]]
        for us in (True, False):
            out = run((moves[0::2] if us else moves[1::2])[:cross.MAX_OWN], us, Game(g, not us))
            assert out[0] in ("book_end", "game_end", "W", "L", "even"), (g["id"], us, out[:2])
            kinds[out[0]] = kinds.get(out[0], 0) + 1
    print(f"self-crossing ({label}): {count} seat-games run to the end, no divergence; with events on: {kinds}")


def test_hand_made():
    mv = chess.Move.from_uci
    cross.EVENTS = True
    # the opponent is White in the archived game and never sees a man: 1.d4 Nc6 2.Bg5 Nb8 3.e3 Nc6 4.Bh4 Nb8 5.Nf3 Nc6
    g = {"id": "hand", "white": "Opp", "black": "X", "moves": ["d2d4", "b8c6", "c1g5", "c6b8", "e2e3", "b8c6", "g5h4", "c6b8", "g1f3", "b8c6"]}
    G = Game(g, True)
    # (a) control: a different book the opponent never sees keeps the crossing exact to the book's end
    out = run([mv("b7b6"), mv("c8b7"), mv("b7c8")], False, G)
    assert out[:2] == ("book_end", 7), out[:2]
    #     ... a pawn on b5 is seen by the f1 bishop once e3 is played (f1-a6 diagonal): diverged at ply 6
    out = run([mv("a7a6"), mv("b7b6"), mv("b6b5")], False, G)
    assert out[:2] == ("diverged", 6), out[:2]
    #     ... and a pawn on a4 is "seen" by absence: a2-a4 is no longer a move, so a4 turns from '-' to '?'
    out = run([mv("a7a5"), mv("a5a4"), mv("b8c6")], False, G)
    assert out[:2] == ("diverged", 4), out[:2]
    # (b) a hidden man changes a slider's visible squares: our g-pawn on g5 blocks the c1 bishop's diagonal
    #     (g5 shows a pawn, h6 is no longer seen) -> diverged at White's second turn (ply 2)
    out = run([mv("g7g5"), mv("a7a6")], False, G)
    assert out[:2] == ("diverged", 2), out[:2]
    S, O = FowBoard(), FowBoard()
    for a, b in ((mv("d2d4"), mv("d2d4")), (mv("g7g5"), mv("a7a6"))):
        S.push(a); O.push(b)
    assert observation(S, True) != observation(O, True) and observation(S, True)[chess.H6] == "?" and observation(O, True)[chess.H6] == "-"
    assert observation(S, True)[chess.G5] == "p" and (obs_key(S, True) != obs_key(O, True))
    # (c) the view differs only right after the opponent's own move: 1...Nf6 is unseen from c1, 2.Bg5 then sees
    #     the knight on f6 (in the archived game f6 is empty and e7 shows a pawn), 2...Ng8 hides it again.
    #     Before each of White's own moves the views are equal; the one sent before our move was not.
    book = [mv("g8f6"), mv("f6g8"), mv("a7a6")]
    S, O = FowBoard(), FowBoard()
    line_s = ["d2d4", "g8f6", "c1g5", "f6g8"]
    line_o = g["moves"][:4]
    before_own, after_own = [], []
    for ply in range(4):
        (before_own if ply % 2 == 0 else after_own).append(observation(S, True) == observation(O, True))
        S.push(mv(line_s[ply])); O.push(mv(line_o[ply]))
    before_own.append(observation(S, True) == observation(O, True))
    assert before_own == [True, True, True] and after_own == [True, False], (before_own, after_own)
    out = run(book, False, G)
    assert out[:2] == ("diverged", 4), out[:2]
    # (d) W: the opponent's bishop walks onto a square our hidden pawn attacks (2.Bg5 with our pawn on f6;
    #     a pawn on h6 would have been seen from c1 and is a divergence instead)
    out = run([mv("h7h6"), mv("a7a6")], False, G)
    assert out[:2] == ("diverged", 2), out[:2]
    out = run([mv("f7f6"), mv("a7a6")], False, G)
    assert out[0] == "W" and out[1] == 3 and out[4] >= 200, out[:5]
    # (e) L: our book puts a knight where the bishop takes it for nothing: 1...Nf6 2.Bg5 Ne4?? is not capturable,
    #     so use 1...Nh6 (seen from c1 -> diverged before any loss) and a queen walk instead: 1...e5 is seen by d4
    out = run([mv("e7e5"), mv("a7a6")], False, G)
    assert out[:2] == ("diverged", 2), out[:2]
    # we are White; archived: 1.Nc3 e5 2.Nb1 Qh4 3.Nc3 Bc5 4.Nb1 Nf6 (Black never sees a man)
    g2 = {"id": "hand2", "white": "X", "black": "Opp", "moves": ["b1c3", "e7e5", "c3b1", "d8h4", "b1c3", "f8c5", "c3b1", "g8f6"]}
    G2 = Game(g2, False)
    out = run([mv("b1c3"), mv("c3b1"), mv("g1f3"), mv("a2a3")], True, G2)
    assert out[:3] == ("W", 6, "W") and out[4] == 950, out[:5]      # 3.Nf3 is unseen; after 3...Bc5 the knight takes the queen
    out = run([mv("b1c3"), mv("c3b1"), mv("f2f3"), mv("a2a3")], True, G2)
    assert out[:3] == ("L", 5, "king"), out[:5]                     # 3.f3 opens e1-h4: our king is capturable
    out = run([mv("a2a3"), mv("a3a4"), mv("a4a5"), mv("h2h3")], True, G2)
    # 1.a3 e5 opens f8-a3: Black is sent a view with our a3 pawn right after its own move; 2.a4 hides it again,
    # so the views before Black's own moves are all equal -- still not exact from ply 3 on
    assert out[:2] == ("diverged", 3), out[:2]
    print("hand-made cases pass (control, slider blocked by a hidden man, view differing only after the opponent's own move, W, L)")


if __name__ == "__main__":
    games = load()
    rng = random.Random(5)
    sample = rng.sample(games, 60)
    test_hand_made()
    test_observation_and_judge(sample[:40])
    test_self_crossing(rng.sample(games, 300), "archive")
    ours = []
    for path in sorted(glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json")))[:150]:
        d = json.load(open(path))
        ours.append({"id": d["id"], "white": d["white"], "black": d["black"], "moves": [f["move"] for f in d["frames"][1:]]})
    test_self_crossing(ours, "our ladder games")
    print("all checks pass")
