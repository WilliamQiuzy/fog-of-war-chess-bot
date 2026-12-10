"""Our own ladder games under the seat analysis's stricter judge: per 1000 level-material moves, how often we and
our opponents lose a piece that could have been kept, win one, and how the piece was lost (was the taker in view?).
    PYTHONPATH=. python own-judge.py MIN_VERSION ACTIVE.json
"""
import glob, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
UNIT = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def one(path):
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    version = d.get("whiteVersion") if we_white else d.get("blackVersion")
    opponent = d["black"] if we_white else d["white"]
    truth = FowBoard()
    rows = []
    moves = [frame["move"] for frame in d["frames"][1:]]
    for t, uci in enumerate(moves):
        white = t % 2 == 0

        def sound(move):
            victim = truth.piece_at(move.to_square)
            took = VALUE[victim.piece_type] if victim is not None and victim.color != white else (100 if truth.is_en_passant(move) else 0)
            if move.promotion:
                took += VALUE[move.promotion] - 100
            after = truth.copy()
            after.push(move)
            king = after.king(white)
            if king is None or after.is_attacked_by(not white, king):
                return True, took - 1000, None
            worst, taker = 0, None
            for reply in fow_moves(after):
                target = after.piece_at(reply.to_square)
                if target is None or target.color != white:
                    continue
                nxt = after.copy()
                nxt.push(reply)
                theirs = nxt.king(not white)
                if theirs is None or nxt.is_attacked_by(white, theirs):
                    continue
                loss = VALUE[target.piece_type] - pywrap.capture_gain(nxt.fen())
                if loss > worst:
                    worst, taker = loss, reply
            return False, took - worst, taker

        legal = list(fow_moves(truth))
        played = chess.Move.from_uci(uci)
        best = max(sound(move)[1] for move in legal)
        lost_king, net, taker = sound(played)
        fen = truth.fen()
        balance = sum(UNIT[c.lower()] * (1 if c.isupper() == white else -1) for c in fen.split()[0] if c.isalpha())
        view = observation(truth, white)
        seen = None
        if taker is not None:   # was the piece that takes in the mover's view before the move?
            square = taker.from_square
            seen = view[chess.square_rank(square) * 8 + chess.square_file(square)] != "?"
        onto = taker is not None and taker.to_square == played.to_square
        rows.append({"id": d["id"], "fen": fen, "uci": uci, "taker": taker.uci() if taker else None, "view": view, "us": white == we_white, "version": version, "opponent": opponent, "ply": t, "level": -1 <= balance <= 1,
                     "best": best, "net": max(net, -1000), "king": lost_king, "seen": seen, "onto": onto,
                     "piece": truth.piece_at(played.from_square).symbol().lower() if truth.piece_at(played.from_square) else "?"})
        truth.push(played)
    return rows


if __name__ == "__main__":
    floor = int(sys.argv[1])
    rating = {k: v[1] for k, v in json.loads(Path(sys.argv[2]).read_text()).items()}
    paths = glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [row for game in pool.map(one, paths) for row in game if (row["version"] or 0) >= floor]
    for bucket, low, high in (("1900+", 1900, 9999), ("1700-1899", 1700, 1900), ("<1700", 0, 1700)):
        for who in (True, False):
            pick = [r for r in rows if r["us"] == who and r["level"] and low <= rating.get(r["opponent"], 1500) < high]
            n = max(1, len(pick))
            lost = [r for r in pick if not r["king"] and r["net"] <= -300 and r["best"] >= -100]
            won = sum(not r["king"] and r["net"] >= 300 for r in pick)
            king = sum(r["king"] for r in pick)
            unseen = sum(r["seen"] is False for r in lost)
            onto = sum(r["onto"] for r in lost)
            pieces = defaultdict(int)
            for r in lost:
                pieces[r["piece"]] += 1
            print(f"against {bucket:9s} {'we  ' if who else 'they'}: {len(pick):5d} level moves | lose a piece avoidably {1000 * len(lost) / n:5.1f} per 1000 "
                  f"(taker not in view {unseen}/{len(lost)}, moved onto the attacked square {onto}/{len(lost)}, moved piece {dict(pieces)}) | win a piece {1000 * won / n:5.1f} | leave the king to be taken {1000 * king / n:4.1f}")
    events = [r for r in rows if r["us"] and r["level"] and rating.get(r["opponent"], 1500) >= 1700 and not r["king"] and r["net"] <= -300 and r["best"] >= -100]
    Path(sys.argv[3]).write_text(json.dumps(events))
    for r in events:
        print(f"{r['id']} v{r['version']} vs {r['opponent'][:18]:18s} ply {r['ply']:3d} {r['uci']} ({r['piece']}) net {r['net']} best {r['best']} taker {r['taker']} {'IN VIEW' if r['seen'] else 'unseen'}{' onto its square' if r['onto'] else ''} | {r['fen']}")
