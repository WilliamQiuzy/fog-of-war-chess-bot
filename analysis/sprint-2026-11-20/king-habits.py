"""Where strong teams keep their king, and how exposed it is, against how often they face checks from the fog.
    FOW_ROOT=... PYTHONPATH=. python king-habits.py GAMES [own games folder, team name]
"""
import json, os, sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
PAIR_CAP = 60

def one_game(job):
    moves, white_id, black_id = job
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    out = {white_id: Counter(), black_id: Counter()}
    castled = {True: None, False: None}
    for t, uci in enumerate(moves):
        white = board.turn
        team = white_id if white else black_id
        move = chess.Move.from_uci(uci)
        if board.piece_at(move.from_square).piece_type == chess.KING and abs(chess.square_file(move.from_square) - chess.square_file(move.to_square)) == 2 and castled[white] is None:
            castled[white] = t // 2
        if 20 <= t < 80:  # the middle of the game: moves 10 to 40
            king = board.king(white)
            if king is not None:
                s = out[team]
                rank = chess.square_rank(king) if white else 7 - chess.square_rank(king)
                file = chess.square_file(king)
                s["moves"] += 1
                s[f"rank{min(rank, 3)}"] += 1
                s["corner"] += rank == 0 and file in (0, 1, 6, 7)
                s["centre_files"] += file in (3, 4)
                view = observation(board, white)
                # pawns of its own right in front of the king (three squares)
                front = [chess.square(f, chess.square_rank(king) + (1 if white else -1)) for f in (file - 1, file, file + 1)
                         if 0 <= f <= 7 and 0 <= chess.square_rank(king) + (1 if white else -1) <= 7]
                s["shelter"] += sum(1 for sq in front if board.piece_at(sq) == chess.Piece(chess.PAWN, white))
                # squares on open lines into the king that its side does not see
                unseen = 0
                for delta in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    f, r = chess.square_file(king) + delta[0], chess.square_rank(king) + delta[1]
                    while 0 <= f <= 7 and 0 <= r <= 7:
                        sq = chess.square(f, r)
                        if view[sq] == "?":
                            unseen += 1
                        if board.piece_at(sq) is not None:
                            break
                        f += delta[0]; r += delta[1]
                s["unseen_line_squares"] += unseen
                s["king_moved"] += board.piece_at(move.from_square).piece_type == chess.KING
                attackers = list(board.attackers(not white, king))
                s["hidden_checks"] += bool(attackers) and all(view[a] == "?" for a in attackers)
                s["pieces_seen"] += sum(1 for sq in chess.SQUARES if view[sq] not in "?-" and view[sq].isupper() != white)
                s["squares_seen"] += sum(1 for sq in chess.SQUARES if view[sq] != "?")
                s["queens_on"] += bool(board.pieces(chess.QUEEN, white))
        board.push(move)
    for white, team in ((True, white_id), (False, black_id)):
        out[team]["games"] += 1
        out[team]["castled"] += castled[white] is not None
        out[team]["castle_move"] += castled[white] or 0
    return {team: dict(counts) for team, counts in out.items()}

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    games = int(sys.argv[1])
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: str(p.get("name")) for p in board["players"]}
    jobs = []; per_pair = defaultdict(int)
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            w, b = record.get("whitePlayerId"), record.get("blackPlayerId")
            pair = tuple(sorted((str(w), str(b))))
            if min(rating.get(w, 0), rating.get(b, 0)) >= 1750 and len(record["moves"]) >= 20 and per_pair[pair] < PAIR_CAP:
                per_pair[pair] += 1; jobs.append((record["moves"], w, b))
        if len(jobs) >= games:
            break
    if len(sys.argv) > 3:
        for path in sorted(Path(sys.argv[2]).expanduser().glob("*.json")):
            g = json.loads(path.read_text())
            if "frames" not in g:
                continue
            ours_white = g["white"] == sys.argv[3]
            jobs.append(([f["move"] for f in g["frames"][1:]], "OURS" if ours_white else "their-" + g["white"], "OURS" if not ours_white else "their-" + g["black"]))
        names["OURS"] = sys.argv[3] + " (ours)"; rating["OURS"] = 9999
    total = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        for result in pool.map(one_game, jobs, chunksize=16):
            for team, counts in result.items():
                total[team].update(counts)
    print(f"{'team':22s} rating | fog checks /1000 | king: back rank, 2nd, further | corner | d/e file | shelter pawns | unseen squares on its lines | king moves | castled (move) | squares seen | enemy pieces seen")
    for team in sorted(total, key=lambda k: -rating.get(k, 0)):
        s = total[team]; n = s["moves"]
        if n < 2500 and team != "OURS":
            continue
        print(f"{names.get(team, team)[:22]:22s} {rating.get(team, 0):6.0f} | {1000 * s['hidden_checks'] / n:6.1f} | {s['rank0'] / n:4.0%} {s['rank1'] / n:4.0%} {(s['rank2'] + s['rank3']) / n:4.0%} | {s['corner'] / n:4.0%} | {s['centre_files'] / n:4.0%} | {s['shelter'] / n:4.2f} | {s['unseen_line_squares'] / n:5.2f} | {s['king_moved'] / n:5.1%} | {s['castled'] / max(1, s['games']):4.0%} ({s['castle_move'] / max(1, s['castled']):4.1f}) | {s['squares_seen'] / n:5.1f} | {s['pieces_seen'] / n:4.2f}")
