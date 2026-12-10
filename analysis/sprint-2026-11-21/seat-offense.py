"""seat-detail's positions read for what is WON, not lost: in strong teams' seats, how often the team's move and
our bot's move win a piece, take the enemy king when it can be taken, and capture on a square they could not see.
    python seat-offense.py SEAT-DETAIL.json
"""
import json, sys
from pathlib import Path

import chess

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
data = json.loads(Path(sys.argv[1]).read_text())
rows = data["rows"]
key = "2" if "ours2" in rows[0] else ""


def facts(row):
    board = chess.Board(row["fen"])
    white = board.turn
    balance = sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in row["fen"].split()[0] if c.isalpha())
    king = board.king(not white)
    takeable = king is not None and board.is_attacked_by(white, king)
    out = {"level": -1 <= balance <= 1, "takeable": takeable, "best": row["best" + key]}
    for who, uci, judged in (("team", row["played"], row["theirs" + key]), ("ours", row["move"], row["ours" + key])):
        move = chess.Move.from_uci(uci)
        victim = board.piece_at(move.to_square)
        capture = victim is not None and victim.color != white
        # the view is 64 characters, rank 1 first; "?" is a square the mover does not see
        seen = row["view"][chess.square_rank(move.to_square) * 8 + chess.square_file(move.to_square)] != "?"
        out[who] = {"king": capture and victim.piece_type == chess.KING, "capture": capture, "blind": capture and not seen,
                    "worth": VALUE[victim.symbol().lower()] if capture else 0, "lost_king": judged[0], "net": max(judged[1], -1000)}
    return out


facts_of = [facts(row) for row in rows]
for label, pick in (("level material", [f for f in facts_of if f["level"]]), ("all positions", facts_of)):
    n = len(pick)
    print(f"== {label}: {n} moves")
    for who in ("team", "ours"):
        won = sum(f[who]["net"] >= 300 and not f[who]["lost_king"] for f in pick)
        can = [f for f in pick if f["best"] >= 300]
        converted = sum(f[who]["net"] >= 300 and not f[who]["lost_king"] for f in can)
        kings = [f for f in pick if f["takeable"]]
        took_king = sum(f[who]["king"] for f in kings)
        captures = sum(f[who]["capture"] for f in pick)
        blind = [f for f in pick if f[who]["blind"]]
        blind_good = sum(f[who]["net"] >= 100 and not f[who]["lost_king"] for f in blind)
        blind_bad = sum(f[who]["net"] <= -300 or f[who]["lost_king"] for f in blind)
        print(f"   {who}: wins a piece {1000 * won / n:5.1f} per 1000 | when one can be won ({len(can)}): takes it {converted / max(1, len(can)):4.0%}"
              f" | enemy king takeable ({len(kings)}): takes it {took_king / max(1, len(kings)):4.0%}"
              f" | captures {1000 * captures / n:5.1f} per 1000, on unseen squares {1000 * len(blind) / n:5.1f} (good {blind_good}, bad {blind_bad})"
              f" | mean net {sum(f[who]['net'] for f in pick) / n:+6.1f} cp")
