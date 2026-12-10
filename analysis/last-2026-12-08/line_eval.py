"""One archived game with Stockfish on the true board: at each move of ours, the engine's value of the move played
and of its best move (pawns, our side), and its best line.  Light: NODES a position, one thread.

    PYTHONPATH=~/fow-sprint/repo python line_eval.py REPLAYS GAME_ID STOCKFISH [NODES=400000] [FROM_PLY=0]

Scratch (2026-12-08): where does our repeated loss to Knight Vision go wrong, seen with full information?
"""
import sys
from pathlib import Path

import chess
import chess.engine

from sprint.data.replay_store import _shard_paths, iter_shard_records

US = "<team-player-id>"
replays, wanted, binary = Path(sys.argv[1]).expanduser(), sys.argv[2], sys.argv[3]
nodes = int(sys.argv[4]) if len(sys.argv) > 4 else 400000
start = int(sys.argv[5]) if len(sys.argv) > 5 else 0
record = next(record for shard in _shard_paths(replays, "compact") for record in iter_shard_records(shard) if record.get("id") == wanted)
ours = chess.WHITE if record["whitePlayerId"] == US else chess.BLACK
engine = chess.engine.SimpleEngine.popen_uci(binary)
engine.configure({"Threads": 1, "Hash": 64})
board = chess.Board()
for ply, uci in enumerate(record["moves"]):
    move = chess.Move.from_uci(uci)
    if board.turn == ours and ply >= start:
        if not board.is_valid() or board.is_game_over():
            print(ply, uci, "position not one the engine takes:", board.status())
        else:
            best = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=2)
            top = best[0]["score"].pov(ours).score(mate_score=10000) / 100
            if move in board.legal_moves:
                played = engine.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=[move])
                value = played["score"].pov(ours).score(mate_score=10000) / 100
            else:
                value = float("nan")
            line = " ".join(m.uci() for m in best[0]["pv"][:7])
            flag = " <<<" if top - value >= 1.0 else ""
            print(f"move {ply // 2 + 1:2d} played {uci} {value:+6.2f} | best {best[0]['pv'][0].uci()} {top:+6.2f} | {line}{flag}")
    if move not in board.pseudo_legal_moves:
        break
    board.push(move)
engine.quit()
