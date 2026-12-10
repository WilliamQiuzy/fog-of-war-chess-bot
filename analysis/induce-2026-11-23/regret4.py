"""(regret4.py: regret.py with the tuned evaluation, eval-v4, as the judge; needs FOW_SEARCH_LIBRARY = the libs/s5 copy.)
Regret accounting on the true board: at every ply of a game, the value (depth-4 search of the real position,
squashed as the search does) of the move played against the best legal move, for both sides -- who gives away
how much, in what kind of move, and what the mover knew of the man that punishes it (induce.py).
    PYTHONPATH=. python regret.py own OUT.jsonl MIN_VERSION FLOOR        (our ladder games)
    PYTHONPATH=. python regret.py TEAM.jsonl OUT.jsonl MIN_VERSION FLOOR [GAMES]   (extract.py files, e.g. gg.jsonl)
One line a game: team, opponent, the team's colour, and rows [ply, mover is the team, mover's lead in points,
regret, value of the move played, kind, status, one-capture regret].  One-off analysis code."""
import glob, json, math, os, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
DEPTH = 4
SEARCH = None


def squash(cp):
    return math.tanh(max(-3000.0, min(3000.0, cp)) / 600.0)


def one(game):
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    import induce
    from oracle import tuned_search
    global SEARCH
    if SEARCH is None:
        SEARCH = tuned_search(4)
    board = FowBoard()
    know = induce.Knowledge.start(board)
    team_white = game["side"] == "white"
    rows = []
    for t, uci in enumerate(game["moves"]):
        if board.king(True) is None or board.king(False) is None:
            break
        white = board.turn
        move = chess.Move.from_uci(uci)
        view = observation(board, white)
        lead = sum(induce.WORTH[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())
        recs = induce.replies(board, know, view, fow_moves, t)
        best, mine, cell = -2.0, None, (0, -1, 0)
        for r, row in recs:
            after = board.copy(stack=False); after.push(r)
            if after.king(not white) is None:
                value = 1.0
            else:
                try:
                    value = squash(-SEARCH(after.fen(), DEPTH))
                except pywrap.SearchError:
                    continue
            best = max(best, value)
            if r.from_square == move.from_square and r.to_square == move.to_square:
                mine, cell = value, (row[3], row[4], row[2])
        if mine is not None:
            rows.append([t, int(white == team_white), lead, round(best - mine, 4), round(mine, 4), cell[0], cell[1], cell[2]])
        after = board.copy(stack=False); after.push(move)
        if after.king(True) is None or after.king(False) is None:
            break
        know = know.push(board, move, after, t, {True: observation(after, True), False: observation(after, False)})
        board = after
    return {"id": game["id"], "team": game[game["side"]], "opponent": game["black" if team_white else "white"], "side": game["side"], "rows": rows}


if __name__ == "__main__":
    source, out, least, floor = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 6
    lb = json.load(open(ROOT / "data/leaderboard-20261123T2050Z.json"))
    rating = {(r.get("name") or r.get("teamName")): r["rating"] for r in [v for v in lb.values() if isinstance(v, list)][0] if r.get("rating") is not None}
    games = []
    if source == "own":
        for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
            g = json.load(open(path))
            side = "white" if g["white"] == "Preface" else "black"
            games.append({"id": g["id"], "white": g["white"], "black": g["black"], "side": side, "whiteVersion": g["whiteVersion"],
                          "blackVersion": g["blackVersion"], "moves": [f["move"] for f in g["frames"][1:]]})
    else:
        games = [json.loads(line) for line in open(source)]
    keep = []
    for g in games:
        other = g["black"] if g["side"] == "white" else g["white"]
        if g[g["side"] + "Version"] >= least and rating.get(other, 0.0) >= floor and len(g["moves"]) >= 20:
            keep.append(g)
    random.Random(7).shuffle(keep)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    jobs = [g for g in keep[:limit] if g["id"] not in done]
    print(f"{len(keep)} games qualify, {len(jobs)} to do", flush=True)
    with Pool(int(os.environ.get("WORKERS", 3))) as pool, out.open("a") as sink:
        for n, row in enumerate(pool.imap_unordered(one, jobs)):
            sink.write(json.dumps(row) + "\n"); sink.flush()
            if n % 20 == 0:
                print(n, flush=True)
