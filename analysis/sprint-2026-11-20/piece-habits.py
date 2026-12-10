"""How strong teams keep their pieces (moves 8-40), next to how often they lose one: share of pieces nothing
guards, pieces in the far half, queen habits, and how far forward a moved piece lands.
    FOW_ROOT=... PYTHONPATH=. python piece-habits.py GAMES [arena match folder, side label A/B] ...
"""
import json, os, sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
PAIR_CAP = 60
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

def one_game(job):
    moves, white_id, black_id = job
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    out = {white_id: Counter(), black_id: Counter()}
    for t, uci in enumerate(moves):
        white = board.turn
        team = white_id if white else black_id
        move = chess.Move.from_uci(uci)
        if 16 <= t < 80:
            s = out[team]
            s["moves"] += 1
            pieces = [sq for sq in chess.SQUARES if (p := board.piece_at(sq)) is not None and p.color == white and p.piece_type not in (chess.PAWN, chess.KING)]
            far = lambda sq: (chess.square_rank(sq) >= 4) == white
            view = observation(board, white)
            for sq in pieces:
                s["pieces"] += 1
                guarded = bool(board.attackers(white, sq))
                s["loose"] += not guarded
                s["far"] += far(sq)
                s["loose_far"] += far(sq) and not guarded
            queens = board.pieces(chess.QUEEN, white)
            for sq in queens:
                s["queens"] += 1
                s["queen_far"] += far(sq)
                s["queen_loose"] += not board.attackers(white, sq)
                home = chess.square_rank(sq) == (0 if white else 7)
                s["queen_home"] += home
            mover = board.piece_at(move.from_square)
            s["piece_moves"] += mover.piece_type not in (chess.PAWN, chess.KING)
            s["queen_moves"] += mover.piece_type == chess.QUEEN
            s["captures"] += board.piece_at(move.to_square) is not None
            if mover.piece_type not in (chess.PAWN, chess.KING):
                s["lands_far"] += far(move.to_square)
                s["lands_unseen_before"] += view[move.to_square] == "?"   # never true: a destination is always seen
                after = board.copy(); after.push(move)
                s["lands_guarded"] += bool(after.attackers(white, move.to_square))
            victim = board.piece_at(move.to_square)
        board.push(move)
    return {team: dict(c) for team, c in out.items()}

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    games = int(sys.argv[1])
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: str(p.get("name")) for p in board["players"]}
    jobs = []; per_pair = defaultdict(int)
    if games > 0:
        for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
            for record in iter_shard_records(shard):
                w, b = record.get("whitePlayerId"), record.get("blackPlayerId")
                pair = tuple(sorted((str(w), str(b))))
                if min(rating.get(w, 0), rating.get(b, 0)) >= 1750 and len(record["moves"]) >= 20 and per_pair[pair] < PAIR_CAP:
                    per_pair[pair] += 1; jobs.append((record["moves"], w, b))
            if len(jobs) >= games:
                break
    for folder, label in zip(sys.argv[2::2], sys.argv[3::2]):
        tag = f"OURS:{Path(folder).name}:{label}"
        names[tag] = f"{Path(folder).name} side {label}"; rating[tag] = 9999
        for path in sorted(Path(folder).expanduser().glob("pair*-a?.json")):
            g = json.loads(path.read_text())
            ours_white = g["white"] == label
            jobs.append(([f["move"] for f in g["frames"][1:]], tag if ours_white else "x", tag if not ours_white else "x"))
    total = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        for result in pool.map(one_game, jobs, chunksize=16):
            for team, counts in result.items():
                total[team].update(counts)
    print(f"{'team':26s} rating | pieces nothing guards | pieces in far half (unguarded there) | queen: far, unguarded, on home rank | moves by a piece, by the queen | a moved piece lands: far half, guarded | captures")
    for team in sorted(total, key=lambda k: -rating.get(k, 0)):
        s = total[team]
        if team == "x" or s["moves"] < 2500 and not team.startswith("OURS"):
            continue
        n, pc, q, pm = s["moves"], max(1, s["pieces"]), max(1, s["queens"]), max(1, s["piece_moves"])
        print(f"{names.get(team, team)[:26]:26s} {rating.get(team, 0):6.0f} | {s['loose'] / pc:5.1%} | {s['far'] / pc:5.1%} ({s['loose_far'] / pc:4.1%}) | {s['queen_far'] / q:5.1%} {s['queen_loose'] / q:5.1%} {s['queen_home'] / q:5.1%} | {s['piece_moves'] / n:5.1%} {s['queen_moves'] / n:5.1%} | {s['lands_far'] / pm:5.1%} {s['lands_guarded'] / pm:5.1%} | {s['captures'] / n:5.1%}")
