"""The evaluation net judged on our real ladder games (after sprint-2026-11-21/judge-replay.py).

Local matches against v10 cannot say what a change is worth against the field: what decides a ladder
game is the first piece, mostly lost to a piece the bot did not see, and v10 does not attack from
hiding as the field does.  Here every setting has its own bot; all are fed the observations and the
moves really played of our version-10 ladder games (played after the net's fitting data ends), and
every legal move of every decision is judged on the true board: the one-move judge of
first-piece.py (what the move takes less what one reply wins), whether it leaves our king to be
taken, and a depth-4 search of the true position (with the tuned evaluation alone, so that judge
leans towards the live bot).
    PYTHONPATH=. python judge-net.py OUT.jsonl SCALE VERSION[,VERSION...] [LIMIT]
One line a game, appended as games finish; games already in OUT are skipped.  WORKERS [4] games at once.

Decided before the run (judge-net-sim.py): a setting passes if, at level material (within 2), it
loses a piece less often than the live bot in at least 90% of resamples of the games, and gives the
king away no more often over all decisions.  One-off analysis script, not repository code.
"""
import importlib.util, io, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
OLD = ROOT / "runs/analysis/sprint-2026-11-21"
NETS = ROOT / "runs"
# name -> (net for every belief or for the small ones, net for the large ones, extra options, share of SCALE);
# the set is chosen by the environment variable SET.
SETS = {
    "nets": {
        "live": (None, None, {}, 1.0),
        "net": ("evalnet-g1", None, {"net_margin": 400}, 1.0),
        "gated": ("evalnet-g1", None, {"net_margin": 400, "net_max_particles": 400}, 1.0),
        "heavy": (None, "evalnet-s5", {"net_margin": 400, "net_max_particles": 400}, 1.0),
    },
    # The same bot with half and with twice the time: what thinking longer is worth against the field's hidden pieces.
    "time": {"live": (None, None, {}, 1.0), "half": (None, None, {}, 0.5), "double": (None, None, {}, 2.0)},
    # Keeping a won game won (2026-12-01): values flatten when a side is far ahead and the bonus for the move the
    # network likes decides.  The squashing centred on the standing (all of it, half of it); caution about what the
    # belief holds possible, only from a piece ahead; both, and both with the caution doubled.  (Fading the prior
    # bonus is not in the set: re-picked from the live tables it loses as many pieces when ahead and more when
    # behind -- among equal values the network's taste is better than none.)
    "convert": {
        "live": (None, None, {}, 1.0),
        "strict": (None, None, {"value_center": 1.0, "hang_possible": 0.6, "hang_possible_queen": 3.0, "hang_from": 300.0}, 1.0),
        "centre": (None, None, {"value_center": 1.0}, 1.0),
        "half": (None, None, {"value_center": 0.5}, 1.0),
        "wary": (None, None, {"hang_possible": 0.3, "hang_possible_queen": 2.0, "hang_from": 300.0}, 1.0),
        "both": (None, None, {"value_center": 1.0, "hang_possible": 0.3, "hang_possible_queen": 2.0, "hang_from": 300.0}, 1.0),
    },
}
ENGINES = SETS[os.environ.get("SET", "nets")]
ORACLE_DEPTH = 4


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), OLD / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def last_stats(log):
    lines = [text for text in log.getvalue().splitlines() if text.startswith("{")]
    log.seek(0); log.truncate()
    return json.loads(lines[-1]) if lines else {}


def net_file(name):
    for folder in (NETS / name, NETS / "evalnet" / name):  # the box, the Mac
        if (folder / "net.bin").exists():
            return folder / "net.bin"
    raise FileNotFoundError(name)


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
    players = {}
    for name, (light, heavy, extra, share) in ENGINES.items():
        players[name] = HybridPlayer(
            white, net, seed=1, threads=1, log=logs[name], budget_scale=scale * share, options={**fb.V9, "prior_threads": 2, **extra},
            guidance={"weight_strength": 0.0}, eval_weights=weights, opponent_net=opponent,
            eval_net=pywrap.read_eval_net(net_file(light)) if light else None,
            eval_net_heavy=pywrap.read_eval_net(net_file(heavy)) if heavy else None)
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
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    jobs = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        version = g["whiteVersion"] if white else g["blackVersion"]
        if version in versions and path.stem not in done:
            jobs.append((str(path), white, scale))
    random.Random(12).shuffle(jobs)  # a run cut short is still a fair sample of the games
    jobs = jobs[:limit]
    print(f"{len(jobs)} games to replay", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as pool, out.open("a") as handle:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except Exception as error:  # noqa: BLE001 - one bad game must not end the run
                print(f"{count} of {len(jobs)}: failed with {error!r}", flush=True)
                continue
            handle.write(json.dumps(row) + "\n"); handle.flush()
            print(f"{count} of {len(jobs)}: {row['id']} v{row['version']} {len(row['decisions'])} decisions", flush=True)
