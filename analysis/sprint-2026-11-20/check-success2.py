"""When does a check from where the opponent does not see win the king at once?

Over archived games between teams rated MIN or more (at most PAIR_CAP per pair of teams): every position
in which the side to move has its king attacked only by pieces it does not see.  How often its move
leaves the king there, against the share of its moves that would (what a mover blind to the check does
at random), by the checked team's rating, the checking piece and whether the check came with a capture.
    FOW_ROOT=... PYTHONPATH=. python check-success.py GAMES MIN
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
PAIR_CAP = int(os.environ.get("PAIR_CAP", 60))

def one_game(job):
    moves, white_id, black_id = job
    from sprint.starter_rules import FowBoard, fow_moves, observation
    board = FowBoard()
    out = []
    previous_capture = False
    previous = None       # (from, to, whether the other side saw the piece where it stood before it moved)
    for t, uci in enumerate(moves):
        white = board.turn
        move = chess.Move.from_uci(uci)
        king = board.king(white)
        attackers = list(board.attackers(not white, king)) if king is not None else []
        if attackers:
            view = observation(board, white)
            if all(view[a] == "?" for a in attackers):
                legal = list(fow_moves(board))
                stay = 0
                for reply in legal:
                    board.push(reply)
                    k = board.king(white)
                    stay += k is None or board.is_attacked_by(not white, k)
                    board.pop()
                board.push(move)
                k = board.king(white)
                lost = k is None or board.is_attacked_by(not white, k)
                board.pop()
                piece = board.piece_at(attackers[0]).symbol().lower()
                distance = max(abs(chess.square_file(attackers[0]) - chess.square_file(king)), abs(chess.square_rank(attackers[0]) - chess.square_rank(king)))
                if previous is None or previous[1] not in attackers:
                    origin = "discovered"
                else:
                    origin = "the checker was in view before it moved" if previous[2] else "the checker came out of the fog"
                out.append((white_id if white else black_id, black_id if white else white_id, stay / max(1, len(legal)), bool(lost),
                            piece, distance, previous_capture, len(attackers), board.piece_at(move.from_square).piece_type == chess.KING, origin))
        previous_capture = board.piece_at(move.to_square) is not None
        previous = (move.from_square, move.to_square, observation(board, not white)[move.from_square] != "?")
        board.push(move)
    return out

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    games, floor = int(sys.argv[1]), float(sys.argv[2])
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: str(p.get("name")) for p in board["players"]}
    jobs = []; per_pair = defaultdict(int)
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            w, b = record.get("whitePlayerId"), record.get("blackPlayerId")
            pair = tuple(sorted((str(w), str(b))))
            if min(rating.get(w, 0), rating.get(b, 0)) >= floor and len(record["moves"]) >= 20 and per_pair[pair] < PAIR_CAP:
                per_pair[pair] += 1
                jobs.append((record["moves"], w, b))
        if len(jobs) >= games:
            break
    jobs = jobs[:games]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=16) for row in game]
    n = len(rows)
    rate = lambda g: sum(r[3] for r in g) / max(1, len(g))
    blind = lambda g: sum(r[2] for r in g) / max(1, len(g))
    print(f"{len(jobs)} games between teams rated {floor:.0f}+: {n} unseen checks; the king was lost after {rate(rows):.1%}; a mover picking at random would lose it after {blind(rows):.1%}")
    print("  by the share of the checked side's moves that leave the king there:")
    for low, high in ((0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)):
        g = [r for r in rows if low <= r[2] < high]
        if g:
            print(f"     {low:4.2f}-{high:4.2f}: {len(g):6d} | lost {rate(g):5.1%} | ratio to blind {rate(g) / max(1e-9, blind(g)):.2f}")
    print("  by checking piece:", {p: f"{len(g)}: {rate(g):.0%}" for p in "qrbnpk" for g in [[r for r in rows if r[4] == p]] if g})
    print("  by distance of the checker:", {d: f"{len(g)}: {rate(g):.0%}" for d in (1, 2, 3, 4, 5, 6, 7) for g in [[r for r in rows if r[5] == d]] if g})
    print("  check came with a capture:", {str(c): f"{len(g)}: {rate(g):.0%}" for c in (False, True) for g in [[r for r in rows if r[6] == c]]})
    for origin in sorted({r[9] for r in rows}):
        g = [r for r in rows if r[9] == origin]; quiet = [r for r in g if not r[6]]
        print(f"  {origin:42s} {len(g):6d}: lost {rate(g):5.1%} (blind {blind(g):4.0%}) | quiet ones {len(quiet):6d}: lost {rate(quiet):5.1%}")
        for label, low, high in (("checked team rated 1900+", 1900, 9999), ("1750-1899", 1750, 1900), ("below 1750", 0, 1750)):
            h = [r for r in quiet if low <= rating.get(r[0], 0) < high]
            if h:
                print(f"        quiet, {label:26s} {len(h):6d}: lost {rate(h):5.1%} (blind {blind(h):4.0%})")
    print("  attackers:", {a: f"{len(g)}: {rate(g):.0%}" for a in (1, 2) for g in [[r for r in rows if r[7] == a]] if g})
    print("  the checked side moved its king:", f"{sum(r[8] for r in rows) / n:.1%}")
    print("  by checked team (rating): lost | by checking team: won")
    for team in sorted({r[0] for r in rows} | {r[1] for r in rows}, key=lambda k: -rating.get(k, 0)):
        faced = [r for r in rows if r[0] == team]; given = [r for r in rows if r[1] == team]
        if len(faced) >= 150 or len(given) >= 150:
            print(f"     {names.get(team, '?')[:20]:20s} {rating.get(team, 0):5.0f} | faced {len(faced):5d}: lost {rate(faced):5.1%} (blind {blind(faced):4.0%}) | gave {len(given):5d}: won {rate(given):5.1%} (blind would lose {blind(given):4.0%})")
