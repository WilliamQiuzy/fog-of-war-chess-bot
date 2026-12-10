"""Would the belief be sharper if it knew a little chess?  Replays our ladder games through v9's belief; at each
of our turns every particle is given three counts on its own board -- their pieces we can take with profit by
a piece of ours they see (they left it knowingly), the same by a piece they do not see, and our pieces they
can take with profit -- and the true position's weight is scored after multiplying each particle's weight by
a^knowing * b^unknowing * c^threats.  a = b = c = 1 is the belief as it is.
    PYTHONPATH=. python weigh.py TEAM.jsonl GAMES MIN_VERSION OUT.json
One-off analysis script, not repository code.
"""
import io, itertools, json, math, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}
WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
LIMIT = 3000


def counts(board, me, observation):
    """(knowing, unknowing, threats) for one position, `me` to move."""
    theirs = observation(board, not me)
    knowing = unknowing = threats = 0
    for sq, piece in board.piece_map().items():
        if piece.piece_type not in WORTH:
            continue
        attackers = board.attackers(not piece.color, sq)
        if not attackers:
            continue
        guarded = bool(board.attackers(piece.color, sq))
        cheap = [a for a in attackers if VALUE[board.piece_at(a).piece_type] < VALUE[piece.piece_type] or not guarded]
        cheap = [a for a in cheap if board.piece_at(a).piece_type != chess.KING or not guarded]
        if not cheap:
            continue
        if piece.color == me:
            threats += 1
        elif any(theirs[a] != "?" for a in cheap):
            knowing += 1
        else:
            unknowing += 1
    return knowing, unknowing, threats


def one(game):
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import board_key, key_to_fen
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    white = game["side"] == "white"
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=io.StringIO(),
                          budget_scale=0.05, options=V9, eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")))
    truth = FowBoard()
    rows = []
    for t, uci in enumerate(game["moves"][:-1]):
        player.observe(observation(truth, white))
        played = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white:
            player.choose(100.0)
            if player.engine is None:
                break
            particles = player.engine.particles()
            key = board_key(truth)
            if 2 <= len(particles) <= LIMIT and any(k == key for k, _ in particles):
                total = sum(w for _, w in particles)
                table = {}
                for k, w in particles:
                    c = counts(FowBoard(key_to_fen(k)), white, observation)
                    table[c] = table.get(c, 0.0) + w / total
                rows.append({"ply": t, "n": len(particles), "truth": list(counts(truth, white, observation)),
                             "weight": next(w for k, w in particles if k == key) / total,
                             "mass": [[list(c), m] for c, m in table.items()]})
            player.record(played)
        truth.push(played)
    return rows


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    games = [g for g in games if g[g["side"] + "Version"] >= int(sys.argv[3])]
    random.Random(9).shuffle(games)
    games = games[:int(sys.argv[2])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 3))) as pool:
        rows = [r for g in pool.map(one, games) for r in g]
    Path(sys.argv[4]).write_text(json.dumps(rows))
    print(f"{len(games)} games, {len(rows)} decisions with 2 to {LIMIT} particles and the true position among them")
    n = len(rows)
    for label, index in (("their pieces left knowingly", 0), ("left unknowingly", 1), ("our pieces they can take", 2)):
        said = sum(sum(m * c[index] for c, m in r["mass"]) for r in rows) / n
        true = sum(r["truth"][index] for r in rows) / n
        some = sum(sum(m for c, m in r["mass"] if c[index] > 0) for r in rows) / n
        true_some = sum(r["truth"][index] > 0 for r in rows) / n
        print(f"   {label:28s} belief expects {said:.3f} a position (some in {some:.1%}); true {true:.3f} (some in {true_some:.1%})")

    def score(a, b, c):
        total = 0.0
        for r in rows:
            k, u, t = r["truth"]
            norm = sum(m * a ** ck * b ** cu * c ** ct for (ck, cu, ct), m in r["mass"])
            total += math.log(r["weight"] * a ** k * b ** u * c ** t / norm)
        return total / n

    base = score(1, 1, 1)
    print(f"   mean log weight of the true position as it is: {base:.4f}")
    results = []
    for a, b, c in itertools.product((1.0, 0.6, 0.4, 0.25, 0.15, 0.08), (1.0, 0.8, 0.6, 0.4), (1.0, 1.3, 1.7, 2.2, 3.0)):
        results.append((score(a, b, c), a, b, c))
    results.sort(reverse=True)
    for s, a, b, c in results[:8]:
        print(f"   a={a:.2f} b={b:.2f} c={c:.2f}: {s:.4f} ({s - base:+.4f})")
    for a, b, c in ((0.25, 1, 1), (1, 0.6, 1), (1, 1, 1.7)):
        print(f"   one at a time a={a} b={b} c={c}: {score(a, b, c) - base:+.4f}")
