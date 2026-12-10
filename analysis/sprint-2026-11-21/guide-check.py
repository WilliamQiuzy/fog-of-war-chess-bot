"""Does the network's guess at the hidden squares still help once the learned opponent model weighs the belief?

Replays belief-teams.py's balanced sample of games against strong teams from the other side's seat with the live
settings.  At each of the seat's moves the weights the search would use are taken under several strengths of the
square prior (weight_strength) and of the check probability (check_strength), and scored on (a) the weight on the
true position and (b) how well "the reply to this move wins material by captures" is predicted, for the move the
seat really played (not chosen by our bot, so no setting is favoured) and for a few other legal moves.
    FOW_ROOT=~/fow-sprint PYTHONPATH=. python guide-check.py GAMES_PER_TEAM OUT.json
"""
import importlib.util, io, json, math, os, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow-sprint"))
HERE = Path(__file__).resolve().parent
VARIANTS = {"live 0.3/0.5": (0.3, 0.5), "weight 0": (0.0, 0.5), "weight 0.15": (0.15, 0.5), "weight 0.6": (0.6, 0.5),
            "check 0": (0.3, 0.0), "both 0": (0.0, 0.0)}
THIN = 0.3
SEARCH_SET = 2000
OTHERS = 4          # other legal moves judged at each turn, drawn at random
LOSES = 200         # net centipawns the reply wins for a move to count as losing material
BINS = (0.0, 0.01, 0.05, 0.2, 0.5, 1.01)


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def one_game(job):
    number, moves, white, team = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer, square_log_prior
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import board_key
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    fb = load("first-piece-belief")
    options = {**fb.V9, "prior_threads": 1}
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=1, log=io.StringIO(), options=options,
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")))
    rng = random.Random(number)
    truth = FowBoard()
    rows = []
    for t in range(len(moves) + 1):
        player.observe(observation(truth, white))
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            player._clock, player._outputs = 120.0, None
            player._update_belief(120.0)
            engine, outputs = player.engine, player._outputs
            if engine is None or outputs is None:
                break
            particles = engine.particles()
            keys = [key for key, _ in particles]
            where = {key: i for i, key in enumerate(keys)}
            index = where.get(board_key(truth))
            prior = square_log_prior(outputs, player.side)
            weights = {}
            for name, (weight_strength, check_strength) in VARIANTS.items():
                engine.set_square_prior(prior, THIN, weight_strength)
                engine.set_check_probability(outputs["check"], check_strength)
                weights[name] = engine.search_weights()
            weights["belief"] = [w for _, w in particles]
            tops, needed = {}, set()
            for name, w in weights.items():
                top = sorted(range(len(w)), key=lambda i: -w[i])[:SEARCH_SET]
                tops[name] = (top, sum(w[i] for i in top) or 1.0)
                needed.update(top)
            legal = list(fow_moves(truth))
            others = [m for m in legal if m != played]
            rng.shuffle(others)
            judged = []
            for move in [played] + others[:OTHERS]:
                after = truth.copy()
                victim = truth.piece_at(move.to_square)
                took = fb.CP[victim.symbol().lower()] if victim is not None else (100 if truth.is_en_passant(move) else 0)
                after.push(move)
                king = after.king(white)
                if king is None or after.is_attacked_by(not white, king):
                    continue  # a move that gives the king away is the king rule's business, not this judge's
                true_loss = pywrap.capture_gain(after.fen()) - took
                loss = {}
                for i in needed:
                    fen, got = fb.after_fen(keys[i].split("/")[0], move, white)
                    loss[i] = pywrap.capture_gain(fen) - got
                said = {name: sum(weights[name][i] for i in top if loss[i] >= LOSES) / mass for name, (top, mass) in tops.items()}
                judged.append((move == played, true_loss >= LOSES, said))
            truth_weight = {name: (weights[name][index] / (sum(weights[name]) or 1.0) if index is not None else 0.0) for name in weights}
            in_set = {name: index is not None and index in set(tops[name][0]) for name in weights}
            rows.append({"team": team, "particles": len(keys), "truth": truth_weight, "in_set": in_set, "moves": judged})
            player.record(played)
        truth.push(played)
    return rows


def report(rows, title):
    print(f"== {title}: {len(rows)} positions")
    names = list(VARIANTS) + ["belief"]
    for name in names:
        n = len(rows)
        log_weight = sum(math.log(max(r["truth"][name], 1e-6)) for r in rows) / n
        gone = sum(r["truth"][name] <= 0 for r in rows) / n
        out = sum(not r["in_set"][name] for r in rows) / n
        line = f"  {name:13s} log truth weight {log_weight:7.3f} | truth not in the belief {gone:5.1%}, not in the search set {out:5.1%}"
        for label, want in (("played", True), ("other", False)):
            pairs = [(said[name], lost) for r in rows for is_played, lost, said in r["moves"] if is_played == want]
            if not pairs:
                continue
            clip = lambda p: min(max(p, 1e-3), 1 - 1e-3)
            loss = -sum(math.log(clip(p)) if y else math.log(1 - clip(p)) for p, y in pairs) / len(pairs)
            cells = []
            for low, high in zip(BINS, BINS[1:]):
                cell = [(p, y) for p, y in pairs if low <= p < high]
                cells.append(f"{sum(y for _, y in cell) / len(cell):4.0%}/{len(cell):<5d}" if cell else "   -      ")
            line += f" | {label}: log-loss {loss:.4f}, true rate where it said <1%, 1-5, 5-20, 20-50, 50+: " + " ".join(cells)
        print(line)


if __name__ == "__main__":
    per_team, out = int(sys.argv[1]), Path(sys.argv[2])
    sample = json.loads((HERE / "belief-teams-sample-12-1850.json").read_text())
    taken, jobs = defaultdict(int), []
    for moves, white, team in sample:
        if taken[team] < per_team:
            taken[team] += 1
            jobs.append((len(jobs), moves, white, team))
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 8))) as pool:
        for done, game in enumerate(pool.map(one_game, jobs)):
            rows.extend(game)
            if (done + 1) % 20 == 0:
                print(f"... {done + 1} of {len(jobs)} games", flush=True)
    out.write_text(json.dumps(rows))
    report(rows, "all")
    report([r for r in rows if r["particles"] >= 2000], "belief of 2000 or more")
    report([r for r in rows if r["particles"] < 2000], "belief under 2000")
