"""Final-choice candidates judged on ladder games they were not picked from.

rule-replay.py found two settings that lose pieces in our version-9 games: the king rule's zero tolerance and the
network's square prior in the search weights.  That run searched the second setting in the same engine after the
first (warm tables), and both settings were picked on those games.  Here every setting has its own bot, all of them
fed the game's observations and the moves really played, on the games of other versions and on version-9 games played
since.  Every legal move is judged on the true board: the one-move judge of first-piece.py, whether it leaves our
king to be taken, and a depth-4 search of the true position after it.
    PYTHONPATH=. python judge-replay.py OUT.jsonl SCALE VERSION[,VERSION...]
One line a game, appended as games finish; games already in OUT, and the games of rule-replay-v9.jsonl, are skipped.

Decided before the run (judge-sim.py): the candidates are the live table with tolerance 0.01, the bot without the
square prior, and that bot's table with tolerance 0.01.  A candidate passes if, at level material (within 2), it
loses a piece less often than the live rule in at least 90% of resamples of the games, and gives the king away no
more often over all decisions.
"""
import importlib.util, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
HERE = Path(__file__).resolve().parent
ENGINES = {"live": {}, "noprior": {"weight_strength": 0.0}}
ORACLE_DEPTH = 4
SEEN = HERE / "rule-replay-v9.jsonl"


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def last_stats(log):
    lines = [text for text in log.getvalue().splitlines() if text.startswith("{")]
    log.seek(0); log.truncate()
    return json.loads(lines[-1]) if lines else {}


def one(job):
    path, white, scale = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    torch.set_num_threads(1)
    fp, fb = load("first-piece"), load("first-piece-belief")
    game = json.loads(Path(path).read_text())
    frames, side = game["frames"], "white" if white else "black"
    net = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    logs = {name: io.StringIO() for name in ENGINES}
    players = {name: HybridPlayer(white, net, seed=1, threads=2, log=logs[name], budget_scale=scale, options={**fb.V9, "prior_threads": 2},
                                  guidance=guide, eval_weights=weights, opponent_net=opponent) for name, guide in ENGINES.items()}
    truth = FowBoard()
    rows = []
    for t, frame in enumerate(frames[:-1]):
        for player in players.values():
            player.observe(frame[side])
        played = chess.Move.from_uci(frames[t + 1]["move"])
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            tables = {}
            for name, player in players.items():
                chosen = player.choose(clock)
                if player.engine is None:
                    break
                stats = last_stats(logs[name])
                tables[name] = {"chosen": chosen.uci(), "depth": stats.get("depth"), "particles": stats.get("particles"),
                                "moves": {e["m"]: [e["q"], e["v"], e["l"], e["f"], e["o"], e["h"], e["p"]]
                                          for e in player.engine.last_decision().get("top", [])}}
                player.record(played)
            if len(tables) < len(players):
                break
            judged = {}
            for move in fow_moves(truth):
                after = truth.copy(); after.push(move)
                king = after.king(white)
                gone = king is None or after.is_attacked_by(not white, king)   # the move leaves our king to be taken
                try:
                    deep = -pywrap.debug_search(after.fen(), ORACLE_DEPTH, 16, 2, 1)[0]
                except pywrap.SearchError:
                    deep = None
                judged[move.uci()] = [fp.judge(truth, move, white), int(gone), deep]
            mine = truth.king(white)
            rows.append({"ply": t, "played": played.uci(), "balance": fp.balance(frame["board"], white), "fen": truth.fen(),
                         "in_check": mine is not None and truth.is_attacked_by(not white, mine), "tables": tables, "truth": judged})
        truth.push(played)
    points = {"1-0": 1.0, "0-1": 0.0}.get(game["result"], 0.5)
    return {"id": Path(path).stem, "version": game["whiteVersion"] if white else game["blackVersion"], "opponent": game["black"] if white else game["white"],
            "points": points if white else 1 - points, "decisions": rows}


if __name__ == "__main__":
    out, scale = Path(sys.argv[1]), float(sys.argv[2])
    versions = [int(v) for v in sys.argv[3].split(",")]
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    done |= {json.loads(line)["id"] for line in SEEN.read_text().splitlines()} if SEEN.exists() else set()
    jobs = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        version = g["whiteVersion"] if white else g["blackVersion"]
        if version in versions and path.stem not in done:
            jobs.append((versions.index(version), str(path), white, scale))
    jobs = [job[1:] for job in sorted(jobs)]   # the versions in the order given
    print(f"{len(jobs)} games to replay", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as pool, out.open("a") as handle:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            handle.write(json.dumps(row) + "\n"); handle.flush()
            print(f"{count} of {len(jobs)}: {row['id']} v{row['version']} {len(row['decisions'])} decisions", flush=True)
