"""Tables of the pooled (history-matched) estimate from evalbooks.py's pickles.  Appends to report-pooled.txt.
    python analyse_pooled.py
One-off analysis code, not repository code.
"""
import json, pickle, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NAMED = ["Greek Gift", "Knight Vision", "Farsight", "Strongly Invisible"]
NAMES = ["W", "L", "even", "unsupported", "book_end", "book_illegal", "game_end", "opp_illegal"]
OUT = []


def say(text=""):
    print(text, flush=True)
    OUT.append(text)


def load(name):
    path = HERE / name
    return pickle.load(open(path, "rb")) if path.exists() else None


def support(row, us, k):
    return 100.0 * row["support"].get(2 * k - 1 if us else 2 * k, 0.0)


def balance(mass):
    return 100.0 * (mass[0] - mass[1])


def value(row):
    rest = 1.0 - row["mass"][0] - row["mass"][1]
    return row["vmass"] / rest if rest > 1e-9 else 0.0


def cut(row, us, own):
    """Mass by outcome with the book cut to `own` own moves (later W / L do not count)."""
    limit = 2 * own + (0 if us else 1)
    w = sum(m for team, code, ply, count, m, v in row["rows"] if code == 0 and ply <= limit)
    l = sum(m for team, code, ply, count, m, v in row["rows"] if code == 1 and ply <= limit)
    return w, l


def by_team(row, us, own=None):
    limit = 99 if own is None else 2 * own + (0 if us else 1)
    teams = sorted({r[0] for r in row["rows"]})
    n = 15
    out = {}
    for name in NAMED + ["rest"]:
        pick = (lambda t: t == name) if name != "rest" else (lambda t: t not in NAMED)
        size = 1 if name != "rest" else n - len(NAMED)
        w = sum(m for team, code, ply, count, m, v in row["rows"] if pick(team) and code == 0 and ply <= limit) * n / size
        l = sum(m for team, code, ply, count, m, v in row["rows"] if pick(team) and code == 1 and ply <= limit) * n / size
        out[name] = (100 * w, 100 * l, 100 * (w - l))
    return out


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return f"[{lo:+.2f}, {hi:+.2f}]"


def main():
    say("== 6. Pooled (history-matched) estimate, test half: mass per 100 with every team weighing 1/15")
    say("   (the opponent's move at a history is drawn from all of its team's test games with that exact observation history;")
    say("    'unsupported' = no game of the team has the history; W / L only count while supported)")
    base = {True: load("pooled-baseline-white.pkl"), False: load("pooled-baseline-black.pkl")}
    stats = {}
    for own in (15, 12):
        for us in (True, False):
            rows = base[us]
            if rows is None:
                continue
            wl = np.array([cut(r, us, own) for r in rows]) * 100.0
            bal = wl[:, 0] - wl[:, 1]
            rng = np.random.default_rng(2)
            bs = [bal[rng.integers(0, len(bal), len(bal))].mean() for _ in range(2000)]
            stats[(own, us)] = (bal.mean(), np.std(bs), wl[:, 0].mean(), wl[:, 1].mean())
            masses = np.array([r["mass"] for r in rows]) * 100.0
            say(f"ours as played, {own} own moves, {'White' if us else 'Black'} ({len(rows)} books): W {wl[:, 0].mean():5.2f}  L {wl[:, 1].mean():5.2f}  W-L {bal.mean():+6.2f} {interval(bs)} (over books)"
                + (f"  stop value {np.mean([value(r) for r in rows]):+.1f}; ends: " + ", ".join(f"{NAMES[i]} {masses[:, i].mean():.1f}" for i in range(8) if masses[:, i].mean() >= 0.05) if own == 15 else ""))
            if own == 15:
                say("      mass still supported after our move 1/2/3/5/8/12: " + "/".join(f"{np.mean([support(r, us, k) for r in rows]):.0f}%" for k in (1, 2, 3, 5, 8, 12)))
        if (own, True) in stats and (own, False) in stats:
            a, b = stats[(own, True)], stats[(own, False)]
            say(f"ours as played, {own} own moves, both colours: W {(a[2] + b[2]) / 2:5.2f}  L {(a[3] + b[3]) / 2:5.2f}  W-L {(a[0] + b[0]) / 2:+6.2f} +- {1.96 * np.hypot(a[1], b[1]) / 2:.2f}")
    for us in (True, False):
        rows = base[us]
        if rows is None:
            continue
        per = [by_team(r, us, 12) for r in rows]
        say(f"   per team, ours as played (12 own moves), {'White' if us else 'Black'}: " + "; ".join(f"{t} W {np.mean([p[t][0] for p in per]):.2f} L {np.mean([p[t][1] for p in per]):.2f} W-L {np.mean([p[t][2] for p in per]):+.2f}" for t in NAMED + ["rest"]))
    say()

    teams = load("teams-pooled-test.pkl")
    if teams:
        meta = {(r["name"], r["white"]): r for r in json.load(open(HERE / "teams-books.json"))}
        say("-- other teams' most common first-12-own-move sequences as our book (all 15 teams' test games, the team itself included)")
        for us in (True, False):
            say(f"   as {'White' if us else 'Black'}   (ours as played, 12 own moves: W-L {stats[(12, us)][0]:+.2f})")
            for r in teams["white" if us else "black"]:
                m = meta[(r["name"], us)]
                bs = np.array([balance(b[0]) for b in r["boot"]]) if r.get("boot") else None
                say(f"      {r['name']:17s} W {100 * r['mass'][0]:5.2f} L {100 * r['mass'][1]:5.2f} W-L {balance(r['mass']):+6.2f} {interval(bs) if bs is not None else ''} value {value(r):+6.1f}  supported after 3/5/8/12: "
                    + "/".join(f"{support(r, us, k):.0f}%" for k in (3, 5, 8, 12)) + f"  book end {100 * r['mass'][4]:.0f}%  {' '.join(m['book'])}")
        say()

    for part in ("design", "test"):
        res = load(f"designed-pooled-{part}.pkl")
        if not res:
            continue
        say(f"-- designed books, {part} half")
        diffs = {}
        for us in (True, False):
            for r in res.get("white" if us else "black", []):
                bs = np.array([balance(b[0]) for b in r["boot"]]) if r.get("boot") else None
                say(f"   {'White' if us else 'Black'} {r['name']:12s} W {100 * r['mass'][0]:5.2f} L {100 * r['mass'][1]:5.2f} W-L {balance(r['mass']):+6.2f} {interval(bs) if bs is not None else ''} value {value(r):+6.1f}  "
                    f"supported after 3/5/8/12: " + "/".join(f"{support(r, us, k):.0f}%" for k in (3, 5, 8, 12))
                    + "  ends: " + ", ".join(f"{NAMES[i]} {100 * r['mass'][i]:.1f}" for i in range(8) if r["mass"][i] >= 0.0005))
                if part == "test" and r["name"].startswith("best") and (12, us) in stats:
                    own = len([x for x in json.load(open(HERE / "designed-books.json")) if x["name"] == r["name"] and x["white"] == us][0]["book"])
                    ours = stats[(12 if own <= 12 else 15, us)]
                    point = balance(r["mass"]) - ours[0]
                    se = np.hypot(np.std(bs) if bs is not None else 0.0, ours[1])
                    diffs[(r["name"], us)] = (point, se)
                    say(f"      minus ours as played: {point:+.2f} per 100, +- {1.96 * se:.2f} (designed: game bootstrap; ours: book bootstrap; added in quadrature)")
                    per = by_team(r, us)
                    say("      per team: " + "; ".join(f"{t} W {per[t][0]:.2f} L {per[t][1]:.2f} W-L {per[t][2]:+.2f}" for t in NAMED + ["rest"]))
                    teams = sorted({x[0] for x in r["rows"]})
                    cell = lambda t, c: 1500.0 * sum(m for team, code, ply, count, m, v in r["rows"] if team == t and code == c)
                    say("      every team (W / L / unsupported per 100 of its own mass): " + "; ".join(f"{t} {cell(t, 0):.0f}/{cell(t, 1):.0f}/{cell(t, 3):.0f}" for t in teams))
        for name in sorted({k[0] for k in diffs}):
            if (name, True) in diffs and (name, False) in diffs:
                point = (diffs[(name, True)][0] + diffs[(name, False)][0]) / 2
                se = np.hypot(diffs[(name, True)][1], diffs[(name, False)][1]) / 2
                say(f"   {name}: both colours, designed minus ours as played, pooled, test half: {point:+.2f} per 100 +- {1.96 * se:.2f}")
        say()
    (HERE / "report-pooled.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
