"""Rows for learning how far the search's value of a move is from the truth.  From a seat replay (seat-replay.py:
at every decision the search's table for every legal move and a depth-4 search of the true position after
each), one row per legal move with only what the bot can know when it decides -- the table's own numbers,
the move, its own men and the enemy men in view -- next to the true value.
    PYTHONPATH=. python g-build.py SEAT.jsonl OUT.npz [TRUTH4.jsonl]
With TRUTH4 (relabel.py) the true value is the tuned evaluation's search instead of the hand-written one's.
Columns are listed in NAMES; `decision` rows hold game, ply, balance, in check, first row, rows, chosen, played.
One-off analysis code, not repository code."""
import json, math, sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
NAMES = ("v", "l", "gp", "gf", "ga", "contender", "extra", "v_gap", "pawn", "knight", "bishop", "rook", "queen", "king",
         "victim", "to_rank", "from_rank", "centre", "guards", "seen_attackers", "cheapest_seen", "escapes", "fog_knight",
         "fog_ray", "fog_near", "loose_after", "loose_before", "own_points", "seen_enemy", "ply", "particles", "depth",
         "moves", "v_best", "v_spread", "worth", "far", "castle", "true")
SCALE = 600.0


def squash(cp):
    return math.tanh(max(-3000.0, min(3000.0, cp)) / SCALE)


TRUTH4 = {}


def relabel(path):
    if path:
        for text in open(path):
            row = json.loads(text)
            TRUTH4[row["id"]] = row["truth4"]


def one(line):
    from sprint.starter_rules import FowBoard, observation
    game = json.loads(line)
    out, decisions = [], []
    relabelled = TRUTH4.get(game["id"])
    for d in game["decisions"]:
        table, truth = d["table"], d["truth"]
        if TRUTH4:
            if relabelled is None:
                continue
            truth = {u: [None, None, cp] for u, cp in relabelled.get(str(d["ply"]), {}).items()}
        if not table or d["chosen"] not in table:
            continue
        board = FowBoard(d["fen"])
        white = board.turn
        view = observation(board, white)
        seen = chess.Board(None)        # what the mover knows: its own men and the enemy men in view
        for sq, p in board.piece_map().items():
            if p.color == white or view[sq] != "?":
                seen.set_piece_at(sq, p)
        seen.turn = white
        own = [sq for sq, p in seen.piece_map().items() if p.color == white]
        least = min(e[2] for e in table.values())
        allowed = [e[1] for e in table.values() if e[2] <= least + 1e-9]
        v_best, v_spread = max(allowed), float(np.std(allowed))

        def loose(b):
            return sum(1 for sq, p in b.piece_map().items() if p.color == white and p.piece_type not in (chess.PAWN, chess.KING) and not b.attackers(white, sq))

        loose_before = loose(seen)
        own_points = sum(WORTH[seen.piece_at(sq).piece_type] for sq in own)
        seen_enemy = sum(1 for p in seen.piece_map().values() if p.color != white)
        first = len(out)
        index = {}
        for uci, e in table.items():
            if uci not in truth or truth[uci][2] is None:
                continue
            move = chess.Move.from_uci(uci)
            piece = seen.piece_at(move.from_square)
            if piece is None:
                continue
            victim = seen.piece_at(move.to_square)
            after = seen.copy(stack=False)
            after.remove_piece_at(move.from_square)
            after.set_piece_at(move.to_square, chess.Piece(move.promotion or piece.piece_type, white))
            to = move.to_square
            # squares I will see after the move, near enough: where my men attack, and the squares they stand on
            mine = chess.SquareSet()
            for sq, p in after.piece_map().items():
                if p.color == white:
                    mine.add(sq)
                    mine |= after.attacks(sq)
            knight_fog = sum(1 for sq in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[to]) if sq not in mine)
            near_fog = sum(1 for sq in chess.SquareSet(chess.BB_KING_ATTACKS[to]) if sq not in mine)
            lines = chess.SquareSet(chess.BB_DIAG_ATTACKS[to][chess.BB_DIAG_MASKS[to] & after.occupied] | chess.BB_RANK_ATTACKS[to][chess.BB_RANK_MASKS[to] & after.occupied] | chess.BB_FILE_ATTACKS[to][chess.BB_FILE_MASKS[to] & after.occupied])
            line_fog = sum(1 for sq in lines if sq not in mine and after.piece_at(sq) is None)
            attackers = [after.piece_at(sq).piece_type for sq in after.attackers(not white, to)]
            rank = lambda sq: chess.square_rank(sq) if white else 7 - chess.square_rank(sq)
            kind = piece.piece_type
            out.append([e[1], e[2], e[3], e[5] if len(e) > 5 else 0.0, e[6] if len(e) > 6 else 0.0, e[4], e[0] - e[1], e[1] - v_best,
                        kind == chess.PAWN, kind == chess.KNIGHT, kind == chess.BISHOP, kind == chess.ROOK, kind == chess.QUEEN, kind == chess.KING,
                        WORTH[victim.piece_type] if victim else 0, rank(to), rank(move.from_square), abs(chess.square_file(to) - 3.5),
                        len(after.attackers(white, to)), len(attackers), min((WORTH[a] for a in attackers), default=10),
                        bool(seen.attackers(not white, move.from_square)), knight_fog, line_fog, near_fog, loose(after), loose_before, own_points,
                        seen_enemy, d["ply"], math.log10(max(1, d["particles"] or 1)), d["depth"] or 0, len(table), v_best, v_spread, WORTH[kind],
                        rank(to) >= 4, kind == chess.KING and abs(chess.square_file(to) - chess.square_file(move.from_square)) == 2,
                        squash(truth[uci][2])])
            index[uci] = len(out) - 1 - first
        if d["chosen"] in index:
            decisions.append([d["ply"], d["balance"], int(d["in_check"]), first, len(out) - first, index[d["chosen"]], index.get(d["played"], -1)])
        else:
            del out[first:]
    return game["id"], game["opponent"], decisions, np.asarray(out, dtype=np.float32).reshape(-1, len(NAMES))


if __name__ == "__main__":
    lines = open(sys.argv[1]).read().splitlines()
    ids, opponents, decisions, rows, first = [], [], [], [], 0
    with Pool(3, initializer=relabel, initargs=(sys.argv[3] if len(sys.argv) > 3 else None,)) as pool:
        for gid, opponent, decs, block in pool.imap(one, lines, chunksize=2):
            decisions += [[len(ids), d[0], d[1], d[2], d[3] + first] + d[4:] for d in decs]
            first += len(block)
            ids.append(gid); opponents.append(opponent); rows.append(block)
    np.savez_compressed(sys.argv[2], ids=np.array(ids), opponents=np.array(opponents), decisions=np.asarray(decisions, dtype=np.int32),
                        rows=np.concatenate(rows), names=np.array(NAMES))
    print(len(ids), "games", len(decisions), "decisions", first, "rows")
