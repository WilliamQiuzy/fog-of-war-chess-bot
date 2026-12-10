"""Second look at rule-replay.py's tables: how sure the differences between final-choice rules are (games resampled),
whether the moves that lose a piece had a safe alternative and how far below its choice the bot scored it, and what
each rule sends at the 38 moves after which the opponent won the first piece.
    python rule-dig.py REPLAY.jsonl FIRST_PIECE_BELIEF.json
"""
import importlib.util, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rule_sim", HERE / "rule-sim.py")
sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)
pick, LOSES = sim.pick, sim.LOSES
RULES = {"live": (0, 0.0), "tolerance 0.01": (0, 0.01), "no square prior": (3, 0.0), "no square prior, tolerance 0.01": (3, 0.01),
         "no square prior, tolerance 0.05": (3, 0.05)}
GAPS = (-9.0, 0.0, 0.02, 0.05, 0.1, 0.3, 9.0)
RESAMPLES = 2000


def outcome(x):
    return -1000 if x[7] else x[6]


def counts(game, table, tolerance, keep):
    """(decisions, kings given away, pieces lost, net centipawns) of one rule over one game."""
    n = king = piece = net = 0
    for d in game["decisions"]:
        if not keep(d):
            continue
        move = pick(d["moves"], table, tolerance)
        if move is None:
            continue
        x = d["moves"][move]
        n += 1; king += x[7]; piece += (not x[7]) and x[6] <= -LOSES; net += outcome(x)
    return n, king, piece, net


def intervals(games, title, keep=lambda d: True):
    print(f"== {title}: difference from the live rule, per 1000 decisions, with the middle 95% of {RESAMPLES} resamples of the games")
    per_game = {name: [counts(g, *rule, keep) for g in games] for name, rule in RULES.items()}
    rng = random.Random(1)
    draws = [[rng.randrange(len(games)) for _ in games] for _ in range(RESAMPLES)]
    for name in list(RULES)[1:]:
        def diff(indices, column):
            n = sum(per_game["live"][i][0] for i in indices) or 1
            return 1000 * sum(per_game[name][i][column] - per_game["live"][i][column] for i in indices) / n
        line = f"  {name:34s}"
        for label, column, scale in (("king given away", 1, 1), ("piece lost", 2, 1), ("net cp per decision", 3, 0.001)):
            point = diff(range(len(games)), column) * scale
            spread = sorted(diff(draw, column) * scale for draw in draws)
            low, high = spread[int(0.025 * RESAMPLES)], spread[int(0.975 * RESAMPLES)]
            above = sum(x > 0 for x in spread) / RESAMPLES
            line += f" | {label} {point:+6.2f} ({low:+6.2f} to {high:+6.2f}; above zero in {above:4.0%})"
        print(line)


def alternatives(games, title, keep=lambda d: True):
    """Of the live rule's moves that lose a piece: was there a move at least 200 cp better on the true board, and how
    far below its choice did the bot score the best-scored such move."""
    lost = none = 0
    cells = [0] * (len(GAPS) - 1)
    for g in games:
        for d in g["decisions"]:
            if not keep(d):
                continue
            moves = d["moves"]
            move = pick(moves, 0, 0.0)
            if move is None or moves[move][7] or moves[move][6] > -LOSES:
                continue
            lost += 1
            better = [m for m, x in moves.items() if x[0] is not None and outcome(x) >= outcome(moves[move]) + 200]
            if not better:
                none += 1
                continue
            gap = moves[move][0] - max(moves[m][0] for m in better)
            for i, (low, high) in enumerate(zip(GAPS, GAPS[1:])):
                if low <= gap < high:
                    cells[i] += 1
    print(f"== {title}: {lost} moves lose a piece; no move was 200 cp better in {none}; where one was, the bot scored it below its choice by")
    print("   " + ", ".join(f"{'under 0 (king rule)' if low < -1 else f'{low}-{high}' if high < 9 else f'over {low}'}: {c}"
                            for (low, high), c in zip(zip(GAPS, GAPS[1:]), cells)))


def first_pieces(games, rows):
    """The 38 decisions after which the opponent won the first piece: what each rule sends there."""
    by_id = {g["id"]: g for g in games}
    print(f"== the {len(rows)} moves after which the opponent won the first piece")
    for name, rule in RULES.items():
        same = saved = worse = missing = 0
        for r in rows:
            d = next((d for d in by_id.get(r["id"], {"decisions": []})["decisions"] if d["ply"] == r["ply"] - 2), None)
            if d is None or r["played"] not in d["moves"]:
                missing += 1
                continue
            move = pick(d["moves"], *rule)
            if move is None:
                missing += 1
                continue
            gain = outcome(d["moves"][move]) - outcome(d["moves"][r["played"]])
            same += move == r["played"]; saved += gain >= 200; worse += gain <= -200
        print(f"  {name:34s} sends the game's move in {same}, a move 200 cp better in {saved}, 200 cp worse in {worse}, not replayed {missing}")


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    total = sum(len(g["decisions"]) for g in games)
    agree = sum(d["chosen"] == d["played"] for g in games for d in g["decisions"])
    depth = sorted(d["depth"] or 0 for g in games for d in g["decisions"])
    print(f"{total} decisions; the replay sends the game's move in {agree / total:.1%}; median depth {depth[len(depth) // 2]}")
    intervals(games, "all")
    intervals(games, "level material (within 2)", lambda d: abs(d["balance"]) <= 2)
    intervals(games, "we are behind by 3 or more", lambda d: d["balance"] <= -3)
    intervals(games, "we are ahead by 3 or more", lambda d: d["balance"] >= 3)
    alternatives(games, "all")
    alternatives(games, "level material (within 2)", lambda d: abs(d["balance"]) <= 2)
    for label, low, high in (("against 1900+", 1900, 9999), ("against 1700-1899", 1700, 1900), ("against under 1700", 0, 1700)):
        pass
    first_pieces(games, json.loads(Path(sys.argv[2]).read_text()))
