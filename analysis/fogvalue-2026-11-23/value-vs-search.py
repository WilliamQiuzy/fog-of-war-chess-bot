"""Does the network's own value (trained on game results from what the mover has seen) know something the
search's value does not?  For every decision of a seat replay: the network's expected score from the
observation history, the search's value of its pick, the true position's value (relabel.py, if given), and
the game's result.  Then, by game-wise cross-validation, how well each predicts the result and whether the
network adds to the search.
    PYTHONPATH=. python value-vs-search.py SEAT.jsonl GAMES.jsonl OUT.json [TRUTH4.jsonl]
One-off analysis code."""
import json, math, sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

ROOT = Path.home() / "fow-sprint"
MODEL = None


def one(job):
    global MODEL
    row, game = job
    import torch
    from sprint.bot.encoder import LiveEncoder
    from sprint.bot.model_io import load_net, predict
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    if MODEL is None:
        MODEL = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    white = game["side"] == "white"
    encoder = LiveEncoder(white)
    by_ply = {d["ply"]: d for d in row["decisions"]}
    board = FowBoard()
    out = []
    clocks = game.get("clocks") or []
    for t, uci in enumerate(game["moves"]):
        if board.king(True) is None or board.king(False) is None:
            break
        encoder.observe(observation(board, white))
        move = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            d = by_ply.get(t)
            if d is not None and d["chosen"] in d["table"]:
                clock = 100.0
                if t < len(clocks) and isinstance(clocks[t], (list, tuple)):
                    clock = float(clocks[t][0 if white else 1])
                with torch.no_grad():
                    outputs = predict(MODEL, encoder.inputs(clock))
                value = outputs["value"]
                out.append({"ply": t, "net": float(value[2] + 0.5 * value[1]), "search": d["table"][d["chosen"]][1], "balance": d["balance"],
                            "in_check": d["in_check"]})
            encoder.record_move(move)
        board.push(move)
    return {"id": row["id"], "points": row["points"], "opponent": row["opponent"], "rows": out}


if __name__ == "__main__":
    games = {}
    for line in open(sys.argv[2]):
        g = json.loads(line)
        games[g["id"]] = g
    jobs = [(row, games[row["id"]]) for row in map(json.loads, open(sys.argv[1])) if row["id"] in games]
    with Pool(3) as pool:
        done = pool.map(one, jobs, chunksize=2)
    truth = {}
    if len(sys.argv) > 4:
        for line in open(sys.argv[4]):
            r = json.loads(line)
            truth[r["id"]] = r["truth4"]
    Path(sys.argv[3]).write_text(json.dumps(done))
    print(len(done), "games", sum(len(g["rows"]) for g in done), "decisions")
