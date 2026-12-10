"""first-piece.py, second look: the live bot replayed to the move after which the first piece went, and what its
belief held there.  For the move played and for every other move: the share of the belief in which the reply wins
material by captures alone (the one-move judge of first-piece.py, run on every particle), under the belief's own
weights and under the weights the search uses on the particles it searches; the weight of the true position; what
the replayed bot chooses; and what a rule would choose that refuses moves the belief says lose material too often.
    PYTHONPATH=. python first-piece-belief.py VERSION OUT.json [GAME_ID ...]
"""
import importlib.util, io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
HERE = Path(__file__).resolve().parent
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0, "null_reduction": 2,
      "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05,
      "prior_threads": 4, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12, "time_share": 0.05, "tt_megabytes": 64,
      "unaware": 0.3}
CP = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 950, "k": 0}
SEARCH_SET = 2000   # the search thins a larger belief to its heaviest particles
SAMPLE = 3000       # particles (heaviest first) on which every move is judged; the played move is judged on all
LOSES = 200         # centipawns the reply wins for a move to count as losing material
TAUS = (0.02, 0.05, 0.1, 0.2)


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def after_fen(squares, move, white):
    """(FEN after our move in this particle, centipawns it took).  Castling and en passant included; rights are
    dropped, the capture judge does not use them."""
    b = list(squares)
    piece, target = b[move.from_square], b[move.to_square]
    took = CP[target.lower()] if target != "-" else 0
    if piece.lower() == "p" and target == "-" and chess.square_file(move.from_square) != chess.square_file(move.to_square):
        b[chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))] = "-"; took = 100
    if piece.lower() == "k" and abs(chess.square_file(move.from_square) - chess.square_file(move.to_square)) == 2:
        rank = chess.square_rank(move.from_square)
        short = chess.square_file(move.to_square) == 6
        rook_from, rook_to = chess.square(7 if short else 0, rank), chess.square(5 if short else 3, rank)
        b[rook_to], b[rook_from] = b[rook_from], "-"
    b[move.to_square] = (chess.piece_symbol(move.promotion).upper() if white else chess.piece_symbol(move.promotion)) if move.promotion else piece
    b[move.from_square] = "-"
    rows = []
    for rank in range(7, -1, -1):
        row, run = "", 0
        for c in b[8 * rank:8 * rank + 8]:
            if c == "-":
                run += 1
            else:
                row += (str(run) if run else "") + c; run = 0
        rows.append(row + (str(run) if run else ""))
    return "/".join(rows) + (" b" if white else " w") + " - - 0 1", took


def one(job):
    path, white = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    torch.set_num_threads(1)
    fp = load("first-piece")
    game = json.loads(Path(path).read_text())
    r = fp.analyse(game, white)
    if r is None:
        return None
    target = r["ply"] - 2
    frames, side = game["frames"], "white" if white else "black"
    truth = FowBoard()
    for f in frames[1:target + 1]:
        truth.push(chess.Move.from_uci(f["move"]))
    player = HybridPlayer(white, load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"), seed=1, threads=2, log=io.StringIO(), options=dict(V9),
                          eval_weights=pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json"),
                          opponent_net=pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin")))
    for t, frame in enumerate(frames):
        player.observe(frame[side])
        if t == target:
            break
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
            player.record(chess.Move.from_uci(frames[t + 1]["move"]))
    chosen = player.choose(frames[target]["clocks"][0 if white else 1])
    stats = json.loads([line for line in player.log.getvalue().splitlines() if line.startswith("{")][-1])
    engine = player.engine
    decision = engine.last_decision()
    particles = engine.particles()
    search = engine.search_weights()
    truth_weight = engine.weight_of(truth.fen())
    played = chess.Move.from_uci(frames[target + 1]["move"])
    order = sorted(range(len(particles)), key=lambda i: -particles[i][1])
    total = sum(w for _, w in particles) or 1.0

    def losses(move, indices):
        out = []
        for i in indices:
            fen, took = after_fen(particles[i][0].split("/")[0], move, white)
            out.append(pywrap.capture_gain(fen) - took)
        return out

    everywhere = losses(played, range(len(particles)))
    p_belief = sum(particles[i][1] for i in range(len(particles)) if everywhere[i] >= LOSES) / total
    heavy = sorted(range(len(search)), key=lambda i: -search[i])[:SEARCH_SET] if len(search) == len(particles) else []
    mass = sum(search[i] for i in heavy) or 1.0
    p_search = sum(search[i] for i in heavy if everywhere[i] >= LOSES) / mass if heavy else None
    sample = order[:SAMPLE]
    covered = sum(particles[i][1] for i in sample) or 1.0
    moves = {}
    entries = {e["m"]: e for e in decision.get("top", [])}
    for move in fow_moves(truth):
        loss = losses(move, sample)
        p = sum(particles[i][1] for i, x in zip(sample, loss) if x >= LOSES) / covered
        mean = sum(particles[i][1] * max(0, x) for i, x in zip(sample, loss)) / covered
        e = entries.get(move.uci(), {})
        moves[move.uci()] = {"p": p, "mean": mean, "true": fp.judge(truth, move, white), "v": e.get("v"), "q": e.get("q"), "l": e.get("l"),
                             "f": e.get("f")}
    allowed = [m for m, x in moves.items() if x["f"]] or list(moves)
    floor = min(moves[m]["p"] for m in allowed)
    rule = {}
    for tau in TAUS:
        kept = [m for m in allowed if moves[m]["p"] <= floor + tau]
        pick = max(kept, key=lambda m: (moves[m]["q"] if moves[m]["q"] is not None else -9.0))
        rule[str(tau)] = {"move": pick, "true": moves[pick]["true"], "p": moves[pick]["p"]}
    return {**r, "id": Path(path).stem, "played": played.uci(), "chosen": chosen.uci(), "depth": stats.get("depth"),
            "particles": len(particles), "searched": stats.get("used"), "truth_weight": truth_weight, "truth_rank": None if truth_weight <= 0 else
            1 + sum(1 for _, w in particles if w > truth_weight), "p_belief": p_belief, "p_search": p_search, "p_sample": moves[played.uci()]["p"],
            "p_floor": floor, "moves": moves, "rule": rule, "value": stats.get("value"), "fen": truth.fen()}


if __name__ == "__main__":
    version, out = int(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    jobs = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) == version and (not only or path.stem in only):
            jobs.append((str(path), white))
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as pool:
        for row in pool.map(one, jobs):
            if row is None:
                continue
            rows.append(row)
            m = row["moves"]
            print(f"{row['id']} ply {row['ply']:3d} {row['how']:22s} {'seen  ' if row['seen'] else 'UNSEEN'} played {row['played']} (replay {row['chosen']}{' same' if row['chosen'] == row['played'] else ''}) "
                  f"depth {row['depth']} on {row['searched']} of {row['particles']} | truth weight {row['truth_weight']:.4f} | belief says the move loses material: "
                  f"{row['p_belief']:.0%} (search set {'-' if row['p_search'] is None else format(row['p_search'], '.0%')}), safest move {row['p_floor']:.0%} | "
                  + " ".join(f"rule {tau}: {x['move']} {x['true']:+d}" for tau, x in row["rule"].items()), flush=True)
    out.write_text(json.dumps(rows))
    print(len(rows), "decisions written to", out)
