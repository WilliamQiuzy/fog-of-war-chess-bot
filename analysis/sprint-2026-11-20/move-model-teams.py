"""The move model of move-model.py fitted separately to each of the strongest teams' own moves."""
import importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess
import numpy as np

HOME = Path.home()
spec = importlib.util.spec_from_file_location("move_model", HOME / "fow/runs/logs/move-model.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)

def team_game(job):
    moves, white = job
    rows = mm.one_game(moves)
    return rows, white

def one_side(job):
    """Positions of one game in which the given colour moved."""
    moves, white = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    import random
    weights = pywrap.read_eval_weights(HOME / "fow/runs/eval-v1/eval.json")
    board = FowBoard(); out = []
    rng = random.Random(" ".join(moves[:12]))
    for ply, uci in enumerate(moves):
        played = chess.Move.from_uci(uci)
        if ply >= 6 and (ply % 2 == 0) == white and rng.random() < 0.5:
            legal = list(fow_moves(board))
            if played in legal and 2 <= len(legal) <= mm.MAX_MOVES:
                rows = np.zeros((len(legal), len(mm.NAMES)), dtype=np.float32)
                mover = board.turn
                for i, move in enumerate(legal):
                    capture = board.piece_at(move.to_square) is not None or board.is_en_passant(move)
                    board.push(move)
                    fen = board.fen()
                    king, own = board.king(not mover), board.king(mover)
                    if own is None or board.is_attacked_by(not mover, own):
                        rows[i, 0] = -30.0
                    else:
                        rows[i, 0] = -pywrap.evaluate(fen, weights) / 100.0
                        rows[i, 3] = pywrap.capture_gain(fen) / 100.0
                    rows[i, 1] = capture
                    rows[i, 2] = king is not None and board.is_attacked_by(mover, king)
                    board.pop()
                rows[:, 0] = np.maximum(rows[:, 0] - rows[:, 0].max(), -30.0)
                out.append((rows, legal.index(played)))
        board.push(played)
    return out

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    per_team, top = int(sys.argv[1]), int(sys.argv[2])
    board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
    players = sorted((p for p in board["players"] if p.get("rating") is not None), key=lambda p: -p["rating"])[:top]
    wanted = {p["id"]: [] for p in players}
    for shard in reversed(_shard_paths(HOME / "fow/data/replays", "compact")):
        for record in iter_shard_records(shard):
            if len(record["moves"]) < 24:
                continue
            for key, white in (("whitePlayerId", True), ("blackPlayerId", False)):
                team = record.get(key)
                if team in wanted and len(wanted[team]) < per_team:
                    wanted[team].append((record["moves"], white))
        if all(len(v) >= per_team for v in wanted.values()):
            break
    with ProcessPoolExecutor(max_workers=10) as pool:
        for p in players:
            jobs = wanted[p["id"]]
            positions = [item for game in pool.map(one_side, jobs, chunksize=4) for item in game]
            n = len(positions)
            if n < 200:
                print(f"{str(p.get('name'))[:22]:22s} {p['rating']:6.0f}: too few positions ({n})"); continue
            x = np.zeros((n, mm.MAX_MOVES, len(mm.NAMES)), dtype=np.float32); mask = np.zeros((n, mm.MAX_MOVES), dtype=bool); y = np.zeros(n, dtype=np.int64)
            for i, (rows, label) in enumerate(positions):
                x[i, :len(rows)] = rows; mask[i, :len(rows)] = True; y[i] = label
            held = np.arange(n) % 4 == 0
            line = f"{str(p.get('name'))[:22]:22s} {p['rating']:6.0f} n={n:5d}"
            base, _ = mm.score(x[held], mask[held], y[held], [], np.zeros(0, dtype=np.float32))
            for title, columns in (("eval", [0]), ("capture+check", [1, 2]), ("all three", [0, 1, 2])):
                w = mm.fit(x[~held], mask[~held], y[~held], columns)
                nll, first = mm.score(x[held], mask[held], y[held], columns, w)
                line += f" | {title}: gain {base - nll:.2f} [" + " ".join(f"{v:+.2f}" for v in w) + f"] top {first:.0%}"
            print(line)
