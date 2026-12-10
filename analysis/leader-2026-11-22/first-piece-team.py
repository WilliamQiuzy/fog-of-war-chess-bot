"""Who is first a piece up in a team's archived games, what that is worth, and how the first piece goes --
first-piece.py's classification, for the team's own first losses and for its opponents'.
    PYTHONPATH=. python first-piece-team.py TEAM.jsonl MIN_VERSION MIN_OPPONENT_RATING [MAX_GAMES]
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
SPRINT = ROOT / "runs/analysis/sprint-2026-11-21"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), SPRINT / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def frames_of(game):
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    def frame(move):
        text = "".join((board.piece_at(sq).symbol() if board.piece_at(sq) else "-") for sq in range(64))
        return {"move": move, "board": text, "white": observation(board, True), "black": observation(board, False)}
    frames = [frame(None)]
    for uci in game["moves"]:
        board.push(chess.Move.from_uci(uci))
        frames.append(frame(uci))
    return frames


def one(game):
    fp = load("first-piece")
    white = game["side"] == "white"
    g = {"frames": frames_of(game)}
    series = [fp.balance(f["board"], white) for f in g["frames"]]
    first = fp.first_up(series)
    points = {"1-0": 1.0, "0-1": 0.0}.get(game["result"], 0.5)
    points = points if white else 1 - points
    who = "nobody" if first is None else "team" if first[1] > 0 else "opponent"
    detail = None
    try:
        if who == "team":
            detail = fp.analyse(g, not white)      # the opponent lost the first piece
        elif who == "opponent":
            detail = fp.analyse(g, white)
    except Exception:  # noqa: BLE001 - an odd game is skipped
        detail = None
    return who, points, detail, len(game["moves"])


if __name__ == "__main__":
    source, least, floor = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 100000
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    games = []
    for line in source.open():
        g = json.loads(line)
        other = g["black"] if g["side"] == "white" else g["white"]
        if g[g["side"] + "Version"] >= least and g["tc"] == [180.0, 2.0] and rating.get(other, 0.0) >= floor and len(g["moves"]) >= 20:
            games.append(g)
    random.Random(7).shuffle(games)
    games = games[:limit]
    with Pool(3) as pool:
        rows = pool.map(one, games, chunksize=8)
    team = games[0][games[0]["side"]]
    n = len(rows)
    print(f"== {team}: {n} games against teams rated {floor:.0f}+, score {sum(r[1] for r in rows) / n:.1%}")
    for who in ("team", "opponent", "nobody"):
        sub = [r for r in rows if r[0] == who]
        if sub:
            print(f"   first a piece up: {who:8s} {len(sub):4d} games ({len(sub) / n:.0%}), the team scores {sum(r[1] for r in sub) / len(sub):.0%} of them")
    for who, title in (("team", "how the team wins the first piece"), ("opponent", "how the team loses the first piece")):
        details = [r[2] for r in rows if r[0] == who and r[2] is not None]
        if not details:
            continue
        m = len(details)
        share = lambda key: ", ".join(f"{k} {v / m:.0%}" for k, v in collections.Counter(key(d) for d in details).most_common(7))
        print(f"   {title} ({m}):")
        print("      how: " + share(lambda d: d["how"]))
        print("      taker in the loser's view: " + share(lambda d: "seen" if d["seen"] else "unseen") + " | taker: " + share(lambda d: ("long " if d["long"] else "short ") + d["taker"]))
        print("      victim: " + share(lambda d: d["victim"]) + " | avoidable at the last move: " + share(lambda d: "yes" if d["avoidable"] else "no"))
        print("      ply: " + share(lambda d: "<30" if d["ply"] < 30 else "30-59" if d["ply"] < 60 else "60-89" if d["ply"] < 90 else "90+")
              + " | balance before: " + share(lambda d: "ahead 2+" if d["before"] >= 2 else "level" if d["before"] >= -1 else "behind 2+"))
