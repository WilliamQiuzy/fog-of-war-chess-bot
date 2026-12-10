"""E2: re-pick from the live bot's own stored decision tables under other final-choice rules, judged on the true
board by Stockfish (an independent judge; the incumbent's re-pick tests used the bot's own evaluation or a
one-move piece count).

Input: runs/judge-net/judge-time-v10.jsonl (the replayed v10 bot's table for every decision of 221 ladder games;
per move [score q, value v, king-loss share l, contender f, outside risk o, h, prior p]).
Rules compared, all inside the bot's lexicographic king rule (least l among contenders):
  live      the table's own choice (score = value + prior bonus + risk terms)
  value     highest value v (no prior bonus, no risk-head term)
  fade      v + (q - v) * (1 - best_v^2)          (prior_fade=1 as specified in search.hpp)
  tie       highest v; the score q only breaks ties within 0.01 of the best v
Usage: python e2_repick.py OUT.jsonl [TABLE=double] [SECONDS=500] [BANDS=ahead|all]
"""
from __future__ import annotations

import json
import math
import sys
import time

import chess
import chess.engine

SRC = '~/fow-sprint/runs/judge-net/judge-time-v10.jsonl'
SF = '/opt/homebrew/bin/stockfish'


def wp(cp: float) -> float:
    cp = max(-1500.0, min(1500.0, cp))
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def picks(table):
    moves = table['moves']
    contenders = {m: e for m, e in moves.items() if e[3]}
    if not contenders:
        contenders = moves
    least = min(e[2] for e in contenders.values())
    allowed = {m: e for m, e in contenders.items() if e[2] <= least + 1e-9}
    best_v = max(e[1] for e in allowed.values())
    out = {'live': table['chosen']}
    out['value'] = max(allowed, key=lambda m: allowed[m][1])
    slope = 1.0 - min(1.0, best_v * best_v)
    out['fade'] = max(allowed, key=lambda m: allowed[m][1] + (allowed[m][0] - allowed[m][1]) * slope)
    near = {m: e for m, e in allowed.items() if e[1] >= best_v - 0.01}
    out['tie'] = max(near, key=lambda m: near[m][0])
    return out, best_v


def main():
    out_path = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else 'double'
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 500.0
    bands = sys.argv[4] if len(sys.argv) > 4 else 'ahead'
    engine = chess.engine.SimpleEngine.popen_uci(SF)
    engine.configure({'Threads': 1, 'Hash': 64})
    cache = {}

    def after_value(board: chess.Board, uci: str):
        """Win probability for the mover after `uci` on the true board; 0 if the move leaves the king to be taken."""
        key = (board.fen(), uci)
        if key in cache:
            return cache[key]
        move = chess.Move.from_uci(uci)
        mover = board.turn
        nxt = board.copy(stack=False)
        nxt.push(move)
        king = nxt.king(mover)
        if king is None or nxt.is_attacked_by(not mover, king):
            cache[key] = (0.0, True)
            return cache[key]
        other = nxt.king(not mover)
        if other is None or nxt.is_attacked_by(mover, other) and False:
            pass
        try:
            info = engine.analyse(chess.Board(nxt.fen()), chess.engine.Limit(depth=10))
            cp = info['score'].pov(nxt.turn).score(mate_score=10000)
            cache[key] = (1.0 - wp(cp), False)
        except Exception:
            cache[key] = (None, False)
        return cache[key]

    started = time.time()
    done = set()
    try:
        for line in open(out_path):
            done.add(json.loads(line)['id'])
    except FileNotFoundError:
        pass
    n = 0
    with open(out_path, 'a') as out, open(SRC) as src:
        for line in src:
            if time.time() - started > limit:
                break
            g = json.loads(line)
            if g['id'] in done:
                continue
            rows = []
            for d in g['decisions']:
                bal = d['balance']
                if bands == 'ahead' and bal < 2:
                    continue
                if bands == 'level' and not (-1 <= bal <= 1):
                    continue
                table = d['tables'].get(which)
                if not table or not table.get('moves'):
                    continue
                chosen, best_v = picks(table)
                from sprint.starter_rules import FowBoard
                board = FowBoard(d['fen'])
                distinct = set(chosen.values()) | {d['played']}
                if len(distinct) == 1 and bands != 'ahead':
                    continue
                values = {}
                bad = False
                for uci in distinct:
                    if chess.Move.from_uci(uci) not in board.pseudo_legal_moves:
                        bad = True
                        break
                    values[uci] = after_value(board, uci)
                if bad or any(v[0] is None for v in values.values()):
                    continue
                try:
                    info = engine.analyse(chess.Board(board.fen()), chess.engine.Limit(depth=10))
                    before = wp(info['score'].pov(board.turn).score(mate_score=10000))
                except Exception:
                    engine = chess.engine.SimpleEngine.popen_uci(SF)
                    engine.configure({'Threads': 1, 'Hash': 64})
                    continue
                row = {'ply': d['ply'], 'balance': bal, 'before': before, 'best_v': round(best_v, 4), 'particles': table.get('particles'), 'depth': table.get('depth'),
                       'played': d['played'], 'played_after': values[d['played']][0], 'played_king': values[d['played']][1]}
                for name, uci in chosen.items():
                    row[name] = uci
                    row[name + '_after'] = values[uci][0]
                    row[name + '_king'] = values[uci][1]
                    row[name + '_prior'] = table['moves'][uci][6]
                    row[name + '_v'] = table['moves'][uci][1]
                rows.append(row)
            out.write(json.dumps({'id': g['id'], 'opponent': g['opponent'], 'points': g['points'], 'rows': rows}) + '\n')
            out.flush()
            n += 1
    engine.quit()
    print('games', n, 'seconds', round(time.time() - started, 1))


if __name__ == '__main__':
    main()
