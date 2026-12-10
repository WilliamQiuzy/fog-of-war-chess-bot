"""Independent full-information judge: Stockfish (depth D, 1 thread) on every true position of a game.

Not the bot's own evaluation (the incumbent's judges were eval-v4 depth 4 = the bot's own taste).
Input: a JSON list of {"id", "moves": [...], "white", "black", ...}; output JSONL, one line per game:
  {"id", ..., "cp": [score of the side to move, centipawns, mate -> +-10000] per position before each ply,
   "best": [engine best move per position], "mat": [white - black material per position]}
The terminal position (a king can be taken) is not analysed.
Usage: python sfjudge.py GAMES.json OUT.jsonl DEPTH [SECONDS_LIMIT]
"""
from __future__ import annotations

import json
import sys
import time

import chess
import chess.engine

from sprint.starter_rules import FowBoard

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def material(board: chess.Board) -> int:
    total = 0
    for piece_type, value in VAL.items():
        total += value * (len(board.pieces(piece_type, True)) - len(board.pieces(piece_type, False)))
    return total


def main() -> None:
    games = json.load(open(sys.argv[1]))
    out_path, depth = sys.argv[2], int(sys.argv[3])
    limit_s = float(sys.argv[4]) if len(sys.argv) > 4 else 540.0
    done = set()
    try:
        with open(out_path) as f:
            for line in f:
                done.add(json.loads(line)['id'])
    except FileNotFoundError:
        pass
    engine = chess.engine.SimpleEngine.popen_uci('/opt/homebrew/bin/stockfish')
    engine.configure({'Threads': 1, 'Hash': 64})
    started = time.time()
    n_pos = 0
    with open(out_path, 'a') as out:
        for g in games:
            if g['id'] in done:
                continue
            if time.time() - started > limit_s:
                break
            board = FowBoard()
            cps, bests, mats = [], [], []
            ok = True
            for m in g['moves']:
                # skip analysis when the position is not a chess position (opponent king attackable = game over)
                opp_king = board.king(not board.turn)
                if opp_king is None or board.is_attacked_by(board.turn, opp_king):
                    cps.append(None); bests.append(None); mats.append(material(board))
                else:
                    try:
                        # a fresh board without the move stack: FoW histories contain moves that are illegal in
                        # chess (castling out of or through an attack), which crash the engine if replayed to it
                        info = engine.analyse(chess.Board(board.fen()), chess.engine.Limit(depth=depth))
                        score = info['score'].pov(board.turn)
                        cp = score.score(mate_score=10000)
                        pv = info.get('pv') or []
                        cps.append(cp); bests.append(pv[0].uci() if pv else None); mats.append(material(board))
                        n_pos += 1
                    except Exception as error:  # engine refused the position
                        print('engine error at', g['id'], len(cps), board.fen(), repr(error)[:80], file=sys.stderr)
                        cps.append(None); bests.append(None); mats.append(material(board))
                        try:
                            engine.quit()
                        except Exception:
                            pass
                        engine = chess.engine.SimpleEngine.popen_uci('/opt/homebrew/bin/stockfish')
                        engine.configure({'Threads': 1, 'Hash': 64})
                board.push(chess.Move.from_uci(m))
            row = {k: v for k, v in g.items() if k != 'moves'}
            row.update(moves=g['moves'], cp=cps, best=bests, mat=mats, depth=depth)
            out.write(json.dumps(row) + '\n')
            out.flush()
    engine.quit()
    print('positions', n_pos, 'seconds', round(time.time() - started, 1))


if __name__ == '__main__':
    main()
