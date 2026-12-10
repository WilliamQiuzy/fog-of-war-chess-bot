"""Do checks from the fog win less often when the checked side was in check on its previous move too?"""
import json, os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess
ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))

def one_game(moves):
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard(); out = []
    last_checked = {True: -9, False: -9}  # ply at which each colour was last to move with its king attacked
    previous_capture = False
    for t, uci in enumerate(moves):
        white = board.turn
        move = chess.Move.from_uci(uci)
        king = board.king(white)
        attackers = list(board.attackers(not white, king)) if king is not None else []
        if attackers:
            view = observation(board, white)
            hidden = all(view[a] == "?" for a in attackers)
            board.push(move); k = board.king(white)
            lost = k is None or board.is_attacked_by(not white, k); board.pop()
            if hidden:
                out.append((t - last_checked[white] == 2, previous_capture, bool(lost)))
            last_checked[white] = t
        previous_capture = board.piece_at(move.to_square) is not None
        board.push(move)
    return out

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    jobs = []; per_pair = defaultdict(int)
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            w, b = record.get("whitePlayerId"), record.get("blackPlayerId")
            pair = tuple(sorted((str(w), str(b))))
            if min(rating.get(w, 0), rating.get(b, 0)) >= 1750 and len(record["moves"]) >= 20 and per_pair[pair] < 60:
                per_pair[pair] += 1; jobs.append(record["moves"])
        if len(jobs) >= 10000: break
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3))) as pool:
        rows = [r for g in pool.map(one_game, jobs[:10000], chunksize=16) for r in g]
    rate = lambda g: f"{len(g)}: king lost {sum(r[2] for r in g) / max(1, len(g)):.1%}"
    print("unseen checks among 1750+ teams:", rate(rows))
    for again in (False, True):
        for capture in (False, True):
            print(f"   checked on its previous move too: {again!s:5s} | check came with a capture: {capture!s:5s} | {rate([r for r in rows if r[0] == again and r[1] == capture])}")
