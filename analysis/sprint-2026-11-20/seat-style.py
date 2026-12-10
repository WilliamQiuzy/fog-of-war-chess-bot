"""seat-detail outputs side by side: at level material and overall, how often a piece or the king is lost, how often
the bot plays the team's move, gives a check from the fog, and puts its queen in the far half.
    python seat-style.py seat-detail-A.json seat-detail-B.json ...
"""
import json, sys
from pathlib import Path
import chess
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
def facts(fen, uci):
    board = chess.Board(fen); white = board.turn
    move = chess.Move.from_uci(uci)
    piece = board.piece_at(move.from_square).piece_type
    rank = chess.square_rank(move.to_square) if white else 7 - chess.square_rank(move.to_square)
    board.push(move)
    king = board.king(not white)
    check = king is not None and board.is_attacked_by(white, king)
    return piece, rank, check
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
for name in sys.argv[1:]:
    data = json.loads(Path(name).read_text())
    for label, keep in (("level material", lambda b: -1 <= b <= 1), ("all", lambda b: True)):
        n = piece = king = same = checks = far = queen = tpiece = tking = tchecks = tfar = tqueen = 0
        for r in data["rows"]:
            board, turn = r["fen"].split()[0], r["fen"].split()[1]
            bal = sum(VALUE[c.lower()] * (1 if c.isupper() == (turn == "w") else -1) for c in board if c.isalpha())
            if not keep(bal):
                continue
            n += 1
            piece += lose(r["ours"], r["best"]); king += r["ours"][0]; same += r["move"] == r["played"]
            tpiece += lose(r["theirs"], r["best"]); tking += r["theirs"][0]
            p, rank, check = facts(r["fen"], r["move"]); checks += check; queen += p == chess.QUEEN; far += p == chess.QUEEN and rank >= 4
            p, rank, check = facts(r["fen"], r["played"]); tchecks += check; tqueen += p == chess.QUEEN; tfar += p == chess.QUEEN and rank >= 4
        tail = data["setting"].split("deepen_fraction=0.15")[-1].strip(",") or "v8b"
        print(f"{tail:12s} {label:14s} {n:6d} moves | piece lost avoidably {1000 * piece / n:5.1f} (teams {1000 * tpiece / n:5.1f}) | king {1000 * king / n:5.1f} ({1000 * tking / n:5.1f}) | same move {same / n:5.1%} | gives check {1000 * checks / n:5.1f} ({1000 * tchecks / n:5.1f}) | queen moves {1000 * queen / n:5.1f} ({1000 * tqueen / n:5.1f}), to the far half {1000 * far / n:5.1f} ({1000 * tfar / n:5.1f})")
