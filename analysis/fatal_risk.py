"""What did the risk head think of the moves that lost our king?

    python fatal_risk.py <checkpoint> <A|B|team id> <replay.json> [...]

For every game the side lost by leaving its king capturable: the network's risk for the move it played,
the lowest risk among its legal moves, and whether the move the network rated safest was in fact safe.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import chess
import torch

from sprint.arena.metrics import replay_stats
from sprint.bot.encoder import LiveEncoder
from sprint.bot.model_io import load_net, predict
from sprint.data import features as F
from sprint.starter_rules import FowBoard, fow_moves, observation

torch.set_num_threads(4)
model = load_net(Path(sys.argv[1]))
who = sys.argv[2]
BANDS = (0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01)
kinds = Counter()
played_band = {kind: Counter() for kind in ("walked_in", "failed_hidden", "failed_visible")}
safest_safe = Counter()
safe_existed = Counter()
for path in sys.argv[3:]:
    replay = json.load(open(path))
    white = replay["white"] == who if who in ("A", "B") else replay.get("whitePlayerId") == who
    side = chess.WHITE if white else chess.BLACK
    if replay["reason"] != "King capturable" or (replay["result"] == "1-0") == white:
        continue
    stats = replay_stats(replay)["white" if white else "black"]
    kind = next((name for name in played_band if getattr(stats, name)), None)
    if kind is None:
        continue
    frames = replay["frames"]
    board = FowBoard()
    encoder = LiveEncoder(side)
    for ply, frame in enumerate(frames[1:]):
        encoder.observe(observation(board, side))
        move = chess.Move.from_uci(frame["move"])
        last = ply == len(frames) - 2
        if board.turn == side:
            if last:
                risk = predict(model, encoder.inputs(60.0))["risk"]
                legal = list(fow_moves(board))
                by_move = {m: float(risk[F.policy_index(m.from_square, m.to_square, side)]) for m in legal}
                def loses(m):
                    b = board.copy(stack=False); b.push(m); k = b.king(side)
                    return k is None or b.is_attacked_by(not side, k)
                safest = min(by_move, key=by_move.get)
                kinds[kind] += 1
                played_band[kind][next(i for i, edge in enumerate(BANDS) if by_move[move] < edge)] += 1
                safest_safe[kind] += not loses(safest)
                safe_existed[kind] += any(not loses(m) for m in legal)
            encoder.record_move(move)
        board.push(move)
names = ["<0.5%", "0.5-2%", "2-5%", "5-10%", "10-20%", "20-40%", ">40%"]
for kind, n in kinds.items():
    print(f"{kind}: {n} lost games | a safe move existed in {safe_existed[kind]} | the move the network rated safest was safe in {safest_safe[kind]}")
    print("   network risk of the fatal move played: " + ", ".join(f"{names[i]}: {played_band[kind][i]}" for i in range(len(names))))
