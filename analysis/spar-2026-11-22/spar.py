"""Matches against a sparring partner that knows more than it should: bot B is v9, except that before a share
of its moves (`sight`) its belief is replaced by the true position.  Local opponents see our pieces no better
than v9 does and so punish a piece left in harm's way less often than the ladder's strong teams; this one
punishes whatever really is there, as often as asked.

Both bots run in this process (no subprocesses, no clock: every move gets the same budget), under the
referee's own rules.  Paired colours and the shared two-move opening book as in sprint.arena.local; games
are written as pairNNNN-aw.json / -ab.json with the usual frames, so the match tools read them.

    PYTHONPATH=. python spar.py NAME PAIRS SEED_BASE SIGHT "A OPTIONS" ["B OPTIONS"]
    options: name=value,name=value on top of v9's (e.g. hang_aversion=0.45); "-" for none.  Three names are not
    search options: eval=N plays with runs/eval-vN/eval.json, guide.NAME=X sets a network guidance value
    (e.g. guide.weight_strength=0), and engine=1 gives the bot the Stockfish on this machine as its adviser
    (sprint.bot.engine_adviser; its settings are the engine_* options).  Two more name files from the
    environment: truth=1 gives the bot the checkpoint TRUTH_NET as its second opinion (the truth head; its
    weight is the truth_* options), opp=1 the opponent model OPP_NET in place of runs/opp-a.
    environment: WORKERS (4), SCALE (0.2: about 1.2 s a move), FOW_SEARCH_LIBRARY, TRUTH_NET, OPP_NET
One-off analysis script, not repository code.
"""
import io, json, os, random, shutil, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
CLOCK = 100.0
MAX_PLIES = 400
OPPONENT_SEED_OFFSET = 500_000


def parse(text):
    return {} if text in ("", "-") else {item.split("=")[0]: float(item.split("=")[1]) for item in text.split(",")}


def search_summary(player):
    """How the bot's searches went, from its own log: decisions, depths, and what the hidden-information solve did."""
    rows = []
    for line in player.log.getvalue().splitlines():
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    rows = [row for row in rows if "depth" in row]
    solves = [row["solve"] for row in rows if row.get("solve")]
    middle = lambda values: sorted(values)[len(values) // 2] if values else None
    advice = [row["eng"] for row in rows if row.get("eng")]
    return {"decisions": len(rows), "depth": middle([row["depth"] for row in rows]), "solved": len(solves),
            "solve_particles": middle([x["n"] for x in solves]), "solve_ms": middle([x["ms"] for x in solves]),
            "solve_nodes": middle([x["nodes"] for x in solves]), "advised": len(advice),
            "overruled": sum(x["from"] != x["to"] for x in advice), "advice_ms": middle([x["ms"] for x in advice]),
            "advice_particles": middle([x["n"] for x in advice]), "second": sum("net" in x for x in advice), "problems": sum(line.startswith("[") for line in player.log.getvalue().splitlines())}


def play(job):
    pair, a_white, a_options, b_options, sight, scale, seed_base, out = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, make_frame, observation, outcome, position_key
    torch.set_num_threads(1)
    net = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    evals = {}

    def eval_weights(version):
        if version not in evals:
            evals[version] = pywrap.read_eval_weights(ROOT / f"runs/eval-v{version}/eval.json")
        return evals[version]

    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    named = {"truth": os.environ.get("TRUTH_NET"), "opp": os.environ.get("OPP_NET")}
    for options in (a_options, b_options):
        for key, path in named.items():
            if options.get(key) and not path:
                raise SystemExit(f"{key}=1 needs {'TRUTH_NET' if key == 'truth' else 'OPP_NET'} in the environment")
    truth_net = load_net(Path(named["truth"]).expanduser()) if named["truth"] else None
    other_opponent = pywrap.read_opponent_net(str(Path(named["opp"]).expanduser())) if named["opp"] else None
    seed = seed_base + pair
    truth = FowBoard()
    rng = random.Random(seed * 2 + a_white)
    seen = {"moves": 0, "clear": 0}

    def make(name, white):
        given = dict(a_options if name == "A" else b_options)
        version = int(given.pop("eval", 4))
        guidance = {key[len("guide."):]: given.pop(key) for key in list(given) if key.startswith("guide.")}
        adviser = (shutil.which("stockfish") or "/usr/games/stockfish") if given.pop("engine", 0) else None
        second = truth_net if given.pop("truth", 0) else None
        model = other_opponent if given.pop("opp", 0) else opponent
        options = {**V9, **given}
        player = HybridPlayer(white, net, seed=seed if name == "A" else seed + OPPONENT_SEED_OFFSET, threads=2,
                              budget_scale=scale, options=options, log=io.StringIO(), variety=6, eval_weights=eval_weights(version),
                              book=seed, opponent_net=model, guidance=guidance or None, engine_path=adviser, truth_model=second)
        if name == "B" and sight > 0.0 and player.engine is not None:
            search = player.engine.choose

            def clear_sighted(clock, budget):
                seen["moves"] += 1
                if rng.random() < sight:
                    seen["clear"] += 1
                    player.engine.reset([truth.fen()])
                return search(clock, budget)

            player.engine.choose = clear_sighted
        return player

    players = {True: make("A" if a_white else "B", True), False: make("B" if a_white else "A", False)}
    repetitions = Counter({position_key(truth): 1})
    clocks = [CLOCK, CLOCK]
    frames = [make_frame(truth, clocks)]
    result, reason = "1/2-1/2", "Move limit reached"
    while len(truth.move_stack) < MAX_PLIES:
        terminal = outcome(truth, repetitions)
        if terminal is not None:
            result, reason = terminal
            break
        for side in (True, False):
            players[side].observe(observation(truth, side))
        mover = players[truth.turn]
        move = mover.choose(CLOCK)
        if move not in fow_moves(truth):   # cannot happen: the player answers from its own legal list
            result, reason = ("0-1" if truth.turn else "1-0"), "Illegal move"
            break
        mover.record(move)
        truth.push(move)
        repetitions[position_key(truth)] += 1
        frames.append(make_frame(truth, clocks, move.uci()))
    replay = {"white": "A" if a_white else "B", "black": "B" if a_white else "A", "result": result, "reason": reason,
              "frames": frames, "sight": sight, "clear": seen, "fallbacks": {name: p.fallbacks for name, p in (("white", players[True]), ("black", players[False]))},
              "search": {name: search_summary(p) for name, p in (("white", players[True]), ("black", players[False]))}}
    for player in players.values():   # the adviser's engine process, if it has one
        player.close()
    (Path(out) / f"pair{pair:04d}-{'aw' if a_white else 'ab'}.json").write_text(json.dumps(replay) + "\n")
    points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == a_white)
    return pair, a_white, points, reason, len(frames) - 1


if __name__ == "__main__":
    name, pairs, seed_base, sight = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    a_options, b_options = parse(sys.argv[5]), parse(sys.argv[6] if len(sys.argv) > 6 else "-")
    out = ROOT / "runs/arena-spar" / name
    out.mkdir(parents=True, exist_ok=True)
    done = {p.name for p in out.glob("pair*.json")}
    scale = float(os.environ.get("SCALE", 0.2))
    jobs = [(pair, a_white, a_options, b_options, sight, scale, seed_base, str(out)) for pair in range(pairs) for a_white in (True, False)
            if f"pair{pair:04d}-{'aw' if a_white else 'ab'}.json" not in done]
    (out / "config.json").write_text(json.dumps({"a": a_options, "b": b_options, "sight": sight, "pairs": pairs, "seed_base": seed_base, "scale": scale}))
    print(f"{name}: {len(jobs)} games to play ({len(done)} there already)", flush=True)
    total = 0.0
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as pool:
        futures = [pool.submit(play, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            pair, a_white, points, reason, plies = future.result()
            total += points
            print(f"{count}: pair {pair} {'A=white' if a_white else 'A=black'} {points} ({reason}, {plies} plies) | A {total / count:.1%}", flush=True)
