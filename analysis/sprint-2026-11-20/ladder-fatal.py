"""Our ladder losses: what the belief held at the move after which the king was taken.

    WHO=Preface PYTHONPATH=. python ladder-fatal.py FOLDER [max_particles]
"""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

WHO = os.environ.get("WHO", "Preface")
HOME = Path.home()

def one_game(job):
    path, size = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard
    torch.set_num_threads(1)
    game = json.loads(Path(path).read_text())
    white = game["white"] == WHO
    if game["result"] != ("0-1" if white else "1-0") or game.get("reason") != "King capturable":
        return None
    model = load_net(HOME / "fow/runs/box-v2-128x10/ckpt-best.pt")
    side = "white" if white else "black"
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), max_particles=size)
    truth = FowBoard()
    frames = game["frames"]
    last = None
    for t, frame in enumerate(frames):
        player.observe(frame[side])
        if t == len(frames) - 1:
            break
        played = chess.Move.from_uci(frames[t + 1]["move"])
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
            if player.engine is None:
                return None
            if t + 1 == len(frames) - 1:  # our last move: the reply took the king
                keys = [key for key, _ in player.engine.particles()]
                weights = player.engine.search_weights()
                total = sum(weights)
                order = sorted(range(len(keys)), key=lambda i: -weights[i])[:4000]
                covered = sum(weights[i] for i in order)
                king = truth.king(white)
                in_check_true = truth.is_attacked_by(not white, king)
                check_mass = lose_mass = 0.0
                safe = {}
                legal = list(truth.pseudo_legal_moves)
                for i in order:
                    board = chess.Board(key_to_fen(keys[i]))
                    k = board.king(white)
                    if k is not None and board.is_attacked_by(not white, k):
                        check_mass += weights[i]
                    board.push(played)
                    k = board.king(white)
                    if k is None or board.is_attacked_by(not white, k):
                        lose_mass += weights[i]
                stats = player.engine.stats()
                last = {"game": Path(path).stem, "opponent": game["black" if white else "white"], "particles": len(keys),
                        "truth_weight": player.engine.weight_of(truth.fen()) / max(total, 1e-300) if total else 0.0,
                        "in_check": bool(in_check_true), "check_mass": check_mass / covered, "said_loses": lose_mass / covered,
                        "degraded": bool(stats.get("degraded")), "recoveries": stats.get("recoveries", 0),
                        "own_move": t // 2 + 1, "piece": truth.piece_at(played.from_square).symbol().lower()}
            player.record(played)
        truth.push(played)
    return last

if __name__ == "__main__":
    folder = HOME / "fow/runs/arena" / sys.argv[1]
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [row for row in pool.map(one_game, [(str(p), size) for p in sorted(folder.glob("*.json"))]) if row]
    print(f"{len(rows)} games lost by king capture (belief of at most {size})")
    for row in sorted(rows, key=lambda r: r["said_loses"]):
        print(f"  {row['game']} vs {row['opponent'][:18]:18s} move {row['own_move']:3d} {row['piece']} | particles {row['particles']:6d} | truth weight {row['truth_weight']:.2e} | "
              f"king attacked: {'yes' if row['in_check'] else 'no '} (belief {row['check_mass']:.2f}) | belief: this move loses the king {row['said_loses']:.2f} | degraded {int(row['degraded'])} recoveries {row['recoveries']}")
    n = len(rows)
    print("truth in the belief:", sum(r["truth_weight"] > 0 for r in rows), "of", n, "| belief gave the fatal move under 5%:", sum(r["said_loses"] < 0.05 for r in rows),
          "| 5-30%:", sum(0.05 <= r["said_loses"] < 0.3 for r in rows), "| over 30%:", sum(r["said_loses"] >= 0.3 for r in rows))
