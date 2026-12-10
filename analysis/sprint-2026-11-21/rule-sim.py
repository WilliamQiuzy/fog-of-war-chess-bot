"""Final-choice rules tried on rule-replay.py's tables: which move each rule would send, and what that move does on
the true board (king given away, material lost by the one-move judge).

A rule = which search's table (live weights, or weights without the network's square prior) and a tolerance on the
king rule: among the moves whose chance of losing the king at once is within the tolerance of the smallest, the best
score.  Tolerance 0 is what the live bot runs; "none" drops the king rule and takes the best score.
    python rule-sim.py REPLAY.jsonl
"""
import json, sys
from collections import defaultdict

TOLERANCES = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, None)
LOSES = 300   # net centipawns for "lost a piece"


def pick(moves, table, tolerance):
    """Move chosen from one search's columns (0: live, 3: without the square prior)."""
    scored = {m: x for m, x in moves.items() if x[table] is not None and x[table + 2] is not None}
    if not scored:
        return None
    floor = min(x[table + 2] for x in scored.values())
    kept = scored if tolerance is None else {m: x for m, x in scored.items() if x[table + 2] <= floor + tolerance}
    return max(kept, key=lambda m: kept[m][table])


def run(games, title, keep=lambda d, g: True):
    decisions = [(d, g) for g in games for d in g["decisions"] if keep(d, g)]
    n = len(decisions)
    if not n:
        return
    print(f"== {title}: {n} decisions in {len(games)} games")
    base = None
    for table, label in ((0, "live weights"), (3, "no square prior")):
        for tolerance in TOLERANCES:
            king = piece = total = changed = agree = better = worse = 0
            for d, g in decisions:
                moves = d["moves"]
                move = pick(moves, table, tolerance)
                reference = pick(moves, 0, 0.0)
                if move is None or reference is None:
                    continue
                x, r = moves[move], moves[reference]
                king += x[7]
                piece += (not x[7]) and x[6] <= -LOSES
                total += -1000 if x[7] else x[6]
                changed += move != reference
                agree += move == d["chosen"]
                gain = (-1000 if x[7] else x[6]) - (-1000 if r[7] else r[6])
                better += gain >= 200; worse += gain <= -200
            name = f"{label}, tolerance {'none' if tolerance is None else tolerance}"
            print(f"  {name:34s} king given away {1000 * king / n:6.1f} per 1000 | piece lost {1000 * piece / n:6.1f} | mean net {total / n:+7.1f} cp"
                  f" | differs from the live rule in {changed / n:5.1%}: better by a piece or more {better}, worse {worse} | same as the replay's move {agree / n:5.1%}")


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    run(games, "all")
    run(games, "level material (within 2)", lambda d, g: abs(d["balance"]) <= 2)
    run(games, "king not attacked now", lambda d, g: not d["in_check"])
    run(games, "king attacked now", lambda d, g: d["in_check"])
    run(games, "belief of 2000 or more", lambda d, g: (d["particles"] or 0) >= 2000)
    run(games, "belief under 2000", lambda d, g: (d["particles"] or 0) < 2000)
    # How often the king rule overrides the best score, and by how much.
    over = gap = n = 0
    for g in games:
        for d in g["decisions"]:
            a, b = pick(d["moves"], 0, 0.0), pick(d["moves"], 0, None)
            if a is None:
                continue
            n += 1
            if a != b:
                over += 1; gap += d["moves"][b][0] - d["moves"][a][0]
    print(f"the king rule (tolerance 0) sends a move other than the best score in {over / n:.1%} of {n} decisions; mean score given up there {gap / max(over, 1):.3f}")
