"""Every decision of our ladder games of one version, replayed through the live bot with the moves really played:
the bot's own table (score, value, chance of losing the king at once) for every move, the same table from a second
search whose particle weights leave the network's square prior out, and each move's net on the true board (the
one-move judge of first-piece.py).  rule-sim.py reads the result and tries final-choice rules on it.
    PYTHONPATH=. python rule-replay.py VERSION OUT.jsonl [SCALE]
One line a game, appended as games finish; games already in OUT are skipped.
"""
import importlib.util, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
HERE = Path(__file__).resolve().parent
PV = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
THIN = 0.3


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def one(job):
    path, white, scale = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer, square_log_prior
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    torch.set_num_threads(1)
    fp, fb = load("first-piece"), load("first-piece-belief")
    game = json.loads(Path(path).read_text())
    frames, side = game["frames"], "white" if white else "black"
    log = io.StringIO()
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=log, budget_scale=scale,
                          options={**fb.V9, "prior_threads": 2}, eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")))
    truth = FowBoard()
    rows = []
    for t, frame in enumerate(frames[:-1]):
        player.observe(frame[side])
        played = chess.Move.from_uci(frames[t + 1]["move"])
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            chosen = player.choose(clock)
            engine = player.engine
            if engine is None:
                break
            lines = [text for text in log.getvalue().splitlines() if text.startswith("{")]
            stats = json.loads(lines[-1]) if lines else {}
            log.seek(0); log.truncate()
            live = {e["m"]: e for e in engine.last_decision().get("top", [])}
            plain = {}
            if player._outputs is not None:
                engine.set_square_prior(square_log_prior(player._outputs, player.side), THIN, 0.0)
                engine.choose(clock, stats.get("budget", 2.0))
                plain = {e["m"]: e for e in engine.last_decision().get("top", [])}
            moves = {}
            for move in fow_moves(truth):
                a, b = live.get(move.uci(), {}), plain.get(move.uci(), {})
                after = truth.copy(); after.push(move)
                king = after.king(white)
                gone = king is None or after.is_attacked_by(not white, king)   # the move leaves our king to be taken
                moves[move.uci()] = [a.get("q"), a.get("v"), a.get("l"), b.get("q"), b.get("v"), b.get("l"), fp.judge(truth, move, white), int(gone)]
            mine = truth.king(white)
            rows.append({"ply": t, "played": played.uci(), "chosen": chosen.uci(), "particles": stats.get("particles"), "depth": stats.get("depth"),
                         "balance": fp.balance(frame["board"], white), "fen": truth.fen(), "moves": moves,
                         "in_check": mine is not None and truth.is_attacked_by(not white, mine)})
            player.record(played)
        truth.push(played)
    opponent = game["black"] if white else game["white"]
    points = {"1-0": 1.0, "0-1": 0.0}.get(game["result"], 0.5)
    return {"id": Path(path).stem, "opponent": opponent, "points": points if white else 1 - points, "decisions": rows}


if __name__ == "__main__":
    version, out = int(sys.argv[1]), Path(sys.argv[2])
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    jobs = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) == version and path.stem not in done:
            jobs.append((str(path), white, scale))
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 5))) as pool, out.open("a") as handle:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            handle.write(json.dumps(row) + "\n"); handle.flush()
            print(f"{count} of {len(jobs)}: {row['id']} {len(row['decisions'])} decisions", flush=True)
