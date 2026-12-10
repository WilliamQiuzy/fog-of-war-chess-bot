"""E3: how good is the live bot's chess when it KNOWS the board?

Decisions of the replayed live v10 bot (runs/judge-net/judge-time-v10.jsonl, table "live") whose belief holds at most
MAXP particles are taken from ply 9 on; the true position is then (all but) known to the bot, so what is measured is
the engine, not the fog.  Stockfish depth 10 MultiPV 5 on the true board, as in the public study of Greek Gift
(github.com/ernjg/fog-of-war-chess-bots, docs/greek-gift/engine.md: Greek Gift top-1 55-63%, top-3 ~80%, median loss
15-25 cp when it deviates, on 89 known positions).

Usage: python e3_known_board.py OUT.jsonl [MAXP=1] [SECONDS=400]
"""
from __future__ import annotations

import json
import sys
import time

import chess
import chess.engine

SRC = '~/fow-sprint/runs/judge-net/judge-time-v10.jsonl'
SF = '/opt/homebrew/bin/stockfish'


def main():
    out_path = sys.argv[1]
    maxp = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 400.0
    engine = chess.engine.SimpleEngine.popen_uci(SF)
    engine.configure({'Threads': 1, 'Hash': 64})
    started = time.time()
    n = 0
    with open(out_path, 'w') as out, open(SRC) as src:
        for line in src:
            if time.time() - started > limit:
                break
            g = json.loads(line)
            for d in g['decisions']:
                table = d['tables'].get('live')
                if not table or d['ply'] < 9 or table.get('particles', 99) > maxp:
                    continue
                board = chess.Board(d['fen'])
                if not board.is_valid():
                    continue
                legal = [m.uci() for m in board.legal_moves]
                if len(legal) < 2:
                    continue
                try:
                    infos = engine.analyse(board, chess.engine.Limit(depth=10), multipv=min(5, len(legal)))
                except Exception:
                    engine = chess.engine.SimpleEngine.popen_uci(SF)
                    engine.configure({'Threads': 1, 'Hash': 64})
                    continue
                ranked = [(info['pv'][0].uci(), info['score'].pov(board.turn).score(mate_score=10000)) for info in infos if info.get('pv')]
                row = {'id': g['id'], 'ply': d['ply'], 'balance': d['balance'], 'particles': table['particles'], 'depth': table.get('depth'),
                       'played': d['played'], 'chosen': table['chosen'], 'ranked': ranked, 'legal': len(legal)}
                for name in ('played', 'chosen'):
                    uci = row[name]
                    listed = [i for i, (m, _) in enumerate(ranked) if m == uci]
                    if listed:
                        row[name + '_rank'] = listed[0] + 1
                        row[name + '_cp_loss'] = ranked[0][1] - ranked[listed[0]][1]
                    elif uci in legal:
                        nxt = board.copy(stack=False)
                        nxt.push(chess.Move.from_uci(uci))
                        try:
                            info = engine.analyse(chess.Board(nxt.fen()), chess.engine.Limit(depth=9))
                            cp = -info['score'].pov(nxt.turn).score(mate_score=10000)
                            row[name + '_rank'] = 6
                            row[name + '_cp_loss'] = ranked[0][1] - cp
                        except Exception:
                            row[name + '_rank'] = None
                    else:
                        row[name + '_rank'] = 0  # not a chess-legal move (leaves the king in check etc.)
                out.write(json.dumps(row) + '\n')
                n += 1
    engine.quit()
    print('decisions', n, 'seconds', round(time.time() - started, 1))


if __name__ == '__main__':
    main()
