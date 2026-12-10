"""Tables of the crossing study from the .npz files of runbooks.py (and design-*.json).  Writes report.txt.
    python analyse.py
One-off analysis code, not repository code.
"""
import json, pickle, sys
from collections import Counter
from pathlib import Path

import chess
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
OUTCOMES = ["W", "L", "even", "diverged", "book_end", "book_illegal", "game_end", "opp_illegal"]
NAMED = ["Greek Gift", "Knight Vision", "Farsight", "Strongly Invisible"]
REPS = 400
OUT = []


def say(text=""):
    print(text, flush=True)
    OUT.append(text)


def load(name):
    path = HERE / name
    return dict(np.load(path, allow_pickle=False)) if path.exists() else None


def exact_after(ply, outcome, k, us):
    """Still exact after our k-th own move: the opponent's turn that follows it passed the divergence check."""
    return ply >= 2 * k + (0 if us else 1)


def horizon(d, us, own):
    """W and L masks with the book cut to `own` own moves."""
    limit = 2 * own + (0 if us else 1)
    return (d["outcome"] == 0) & (d["ply"] <= limit), (d["outcome"] == 1) & (d["ply"] <= limit)


def strata(team):
    return [np.flatnonzero(team == t) for t in sorted(set(team))]


def resample_columns(rng, groups, n):
    """Multiplicity of every game after resampling the games of each team with replacement."""
    mult = np.zeros(n, np.float32)
    for g in groups:
        np.add.at(mult, rng.choice(g, len(g)), 1.0)
    return mult


def resample_rows(rng, n):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float32)


class Table:
    """W / L / stop-value matrices [book, game] of one run; statistics under row and column multiplicities."""

    def __init__(self, d, us, own=None, rows=None, cols=None):
        outcome, ply, value = d["outcome"], d["ply"], d["value"]
        if rows is not None:
            outcome, ply, value = outcome[rows], ply[rows], value[rows]
        if cols is not None:
            outcome, ply, value = outcome[:, cols], ply[:, cols], value[:, cols]
        w, l = outcome == 0, outcome == 1
        if own is not None:
            limit = 2 * own + (0 if us else 1)
            w, l = w & (ply <= limit), l & (ply <= limit)
        other = outcome >= 2
        self.W, self.L, self.O = w.astype(np.float32), l.astype(np.float32), other.astype(np.float32)
        self.V = value.astype(np.float32) * self.O
        self.team = d["team"] if cols is None else d["team"][cols]
        self.shape = self.W.shape
        self.groups = strata(self.team)

    def at(self, r=None, c=None):
        r = np.ones(self.shape[0], np.float32) if r is None else r
        c = np.ones(self.shape[1], np.float32) if c is None else c
        n = float(r.sum()) * float(c.sum())
        w, l, v, o = (float(r @ (m @ c)) for m in (self.W, self.L, self.V, self.O))
        return 100.0 * w / n, 100.0 * l / n, 100.0 * (w - l) / n, (v / o if o else 0.0)

    def boot(self, mode="both", seed=1, reps=None):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(reps or REPS):
            r = resample_rows(rng, self.shape[0]) if mode in ("books", "both") and self.shape[0] > 1 else None
            c = resample_columns(rng, self.groups, self.shape[1]) if mode in ("games", "both") else None
            out.append(self.at(r, c))
        return np.array(out)


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return f"[{lo:+.2f}, {hi:+.2f}]"


def describe(label, d, us, own=None):
    table = Table(d, us, own)
    point = table.at()
    both = table.boot("both")
    text = (f"{label:34s} n={table.W.size:7d}  W {point[0]:5.2f}  L {point[1]:5.2f}  W-L {point[2]:+6.2f} {interval(both[:, 2])}  "
            f"stop value {point[3]:+6.1f} {interval(both[:, 3])}")
    if table.shape[0] > 1:
        books, games = table.boot("books"), table.boot("games")
        text += f" | W-L over books {interval(books[:, 2])}, over games {interval(games[:, 2])}"
    say(text)
    return point, both


def window(d, us, label):
    ply, outcome = d["ply"].astype(int), d["outcome"]
    n = ply.size
    say(f"-- {label}: {d['outcome'].shape[0]} books x {d['outcome'].shape[1]} games = {n} crossings")
    say("   stopped as: " + ", ".join(f"{OUTCOMES[i]} {100.0 * (outcome == i).sum() / n:.1f}%" for i in range(8) if (outcome == i).any()))
    for k in (1, 2, 3, 5, 8, 12):
        alive = exact_after(ply, outcome, k, us)
        gone = ~alive
        why = ", ".join(f"{OUTCOMES[i]} {100.0 * (gone & (outcome == i)).sum() / n:.1f}" for i in (3, 5, 1, 0, 2, 4, 6, 7) if (gone & (outcome == i)).any())
        say(f"   still exact after our move {k:2d}: {100.0 * alive.mean():5.1f}%   (stopped before: {why})")
    own_moves = (ply + (1 if us else 0)) // 2      # own moves made before the stop
    qs = np.percentile(ply, [10, 25, 50, 75, 90, 99])
    say(f"   stop ply: mean {ply.mean():.1f}, 10/25/50/75/90/99% = {'/'.join(str(int(q)) for q in qs)}; own moves made before the stop: mean {own_moves.mean():.2f}")
    hist = Counter(ply.ravel().tolist())
    say("   stop ply share: " + " ".join(f"{p}:{100.0 * c / n:.1f}%" for p, c in sorted(hist.items()) if 100.0 * c / n >= 0.5))


def per_team(d, us, own=None, rows=None):
    out = {}
    for name in NAMED + ["rest"]:
        cols = np.flatnonzero(d["team"] == name) if name != "rest" else np.flatnonzero(~np.isin(d["team"], NAMED))
        out[name] = Table(d, us, own, rows, cols).at() + (len(cols),)
    return out


def reality(data):
    """Our real ladder games against 1850+ teams: the first clean-count event by ply 30 (same detector as the crossing)."""
    from cross import best_net, material
    from sprint.starter_rules import FowBoard
    out = {}
    for us in (True, False):
        rows = []
        for b in data["books"][us]:
            if (b["opponent_rating"] or 0) < 1850:
                continue
            S = FowBoard()
            event = None
            series = [0]
            for t, uci in enumerate(b["moves"][:32]):
                S.push(chess.Move.from_uci(uci))
                series.append(material(S, us))
                if event is not None or t >= 30:
                    continue
                ours = (t % 2 == 0) == us
                mover, other = (us, not us) if ours else (not us, us)
                king = S.king(mover)
                if king is None or S.is_attacked_by(other, king):
                    event = ("L" if ours else "W", t + 1, "king")
                    continue
                if S.king(other) is None:
                    continue
                net = best_net(S)
                bal = material(S, us)
                if net >= 200 and ((not ours and bal + net >= 200) or (ours and bal - net <= -200)):
                    event = ("L" if ours else "W", t + 1, "piece")
            realised = None
            for t in range(1, min(31, len(series) - 1)):
                if abs(series[t]) >= 200 and abs(series[t + 1]) >= 200 and (series[t] > 0) == (series[t + 1] > 0):
                    realised = ("W" if series[t] > 0 else "L", t)
                    break
            points = {"1-0": 1.0, "0-1": 0.0}.get(b["result"], 0.5)
            rows.append({"event": event, "realised": realised, "points": points if us else 1 - points, "opponent": b["opponent"], "plies": len(b["moves"])})
        out[us] = rows
    return out


def main():
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    base = {True: load("baseline-white.npz"), False: load("baseline-black.npz")}
    say("== 1. Window length: our real openings (first 15 own moves of each v9/v10 ladder game) as books, test half")
    for us in (True, False):
        window(base[us], us, "we are White" if us else "we are Black")
    say()
    say("== 2. Baseline 'ours as played' on the test half (W, L, W-L per 100 crossings; 95% intervals; stop value in cp, depth 4, non-W/L stops)")
    points = {}
    for own in (15, 12):
        for us in (True, False):
            points[(own, us)] = describe(f"ours, {own} own moves, {'White' if us else 'Black'}", base[us], us, own)
        both = (points[(own, True)][1] + points[(own, False)][1]) / 2
        p = [(a + b) / 2 for a, b in zip(points[(own, True)][0], points[(own, False)][0])]
        say(f"{'ours, %d own moves, both colours' % own:34s}            W {p[0]:5.2f}  L {p[1]:5.2f}  W-L {p[2]:+6.2f} {interval(both[:, 2])}  stop value {p[3]:+6.1f} {interval(both[:, 3])}")
    for us in (True, False):
        d = base[us]
        lit = d["lit"]
        n = lit.size
        say(f"   {'White' if us else 'Black'}: of all crossings, L by king left capturable {100.0 * ((d['outcome'] == 1) & (lit == 3)).sum() / n:.2f}%, L by a piece {100.0 * ((d['outcome'] == 1) & (lit == 2)).sum() / n:.2f}%, "
            f"W by king {100.0 * ((d['outcome'] == 0) & (lit == 3)).sum() / n:.2f}%, W by a piece {100.0 * ((d['outcome'] == 0) & (lit == 1)).sum() / n:.2f}%, "
            f"'even' stops (a recapture, not a win) literal-W {100.0 * ((d['outcome'] == 2) & (lit == 1)).sum() / n:.2f}% literal-L {100.0 * ((d['outcome'] == 2) & (lit == 2)).sum() / n:.2f}%")
    say()
    say("   Reality check: our real v9/v10 ladder games against teams rated 1850+, first clean-count event by ply 30")
    real = reality(data)
    for us in (True, False):
        rows = real[us]
        n = len(rows)
        ev = Counter(r["event"][0] if r["event"] else "none" for r in rows)
        kings = Counter((r["event"][0], r["event"][2]) for r in rows if r["event"])
        rl = Counter(r["realised"][0] if r["realised"] else "none" for r in rows)
        by = lambda limit: (sum(1 for r in rows if r["event"] and r["event"][0] == "W" and r["event"][1] <= limit), sum(1 for r in rows if r["event"] and r["event"][0] == "L" and r["event"][1] <= limit))
        say(f"   {'White' if us else 'Black'} ({n} games): W {ev['W']} ({100.0 * ev['W'] / n:.0f}%), L {ev['L']} ({100.0 * ev['L'] / n:.0f}%), none {ev['none']}; W-L {100.0 * (ev['W'] - ev['L']) / n:+.1f} per 100 "
            f"[W king {kings[('W', 'king')]}, L king {kings[('L', 'king')]}]; by ply 6/10/16/24: " + ", ".join(f"W {by(k)[0]} L {by(k)[1]}" for k in (6, 10, 16, 24))
            + f"; material really 200+ up for two plies by ply 30: us {rl['W']}, them {rl['L']}, nobody {rl['none']}")
    rows = real[True] + real[False]
    n = len(rows)
    ev = Counter(r["event"][0] if r["event"] else "none" for r in rows)
    rng = np.random.default_rng(3)
    score = np.array([1 if r["event"] and r["event"][0] == "W" else -1 if r["event"] else 0 for r in rows])
    bs = [100.0 * score[rng.integers(0, n, n)].mean() for _ in range(REPS)]
    say(f"   both colours ({n} games): W {100.0 * ev['W'] / n:.1f}%, L {100.0 * ev['L'] / n:.1f}%, W-L {100.0 * (ev['W'] - ev['L']) / n:+.1f} per 100 {interval(bs)}")
    for who in ("W", "L", "none"):
        sub = [r["points"] for r in rows if (r["event"][0] if r["event"] else "none") == who]
        if sub:
            say(f"      we score {100.0 * np.mean(sub):.0f}% of the {len(sub)} games with first event {who}")
    say()

    teams = {True: load("teams-white.npz"), False: load("teams-black.npz")}
    if teams[True] is not None:
        say("== 3. Other teams' most common first-12-own-move sequences as our book, test half (crossings against the same team excluded)")
        meta = json.load(open(HERE / "teams-books.json"))
        for us in (True, False):
            d = teams[us]
            sub = [r for r in meta if r["white"] == us]
            say(f"-- as {'White' if us else 'Black'}   (ours as played, 12 own moves: W-L {points[(12, us)][0][2]:+.2f})")
            for i, r in enumerate(sub):
                keep = np.flatnonzero(d["team"] != r["team"])
                table = Table(d, us, None, [i], keep)
                p, g = table.at(), table.boot("games")
                ply = d["ply"][i][keep].astype(int)
                ex = [100.0 * exact_after(ply, None, k, us).mean() for k in (3, 5, 8, 12)]
                say(f"   {r['name']:17s} played {r['count']:3d}/{r['of']:3d}  W {p[0]:5.2f} L {p[1]:5.2f} W-L {p[2]:+6.2f} {interval(g[:, 2])} value {p[3]:+6.1f}  exact after 3/5/8/12: "
                    + "/".join(f"{e:.0f}%" for e in ex) + f"  {' '.join(r['book'])}")
        say()

    best = json.load(open(HERE / "designed-books.json")) if (HERE / "designed-books.json").exists() else None
    if best:
        say("== 4. Designed books (beam search on the design half), next to 'ours as played' cut to the same number of own moves")
        diffs = {}
        for part in ("design", "test"):
            for us in (True, False):
                d = load(f"designed-{part}-{'white' if us else 'black'}.npz")
                if d is None:
                    continue
                names = [str(x) for x in d["book_name"]]
                say(f"-- {part} half, as {'White' if us else 'Black'}")
                for i, name in enumerate(names):
                    table = Table(d, us, None, [i])
                    p, g = table.at(), table.boot("games")
                    ex = [100.0 * exact_after(d["ply"][i].astype(int), None, k, us).mean() for k in (3, 5, 8, 12)]
                    o, lit = d["outcome"][i], d["lit"][i]
                    say(f"   {name:14s} W {p[0]:5.2f} L {p[1]:5.2f} W-L {p[2]:+6.2f} {interval(g[:, 2])} value {p[3]:+6.1f} {interval(g[:, 3])}  exact after 3/5/8/12: " + "/".join(f"{e:.0f}%" for e in ex)
                        + f"  [W by king {100.0 * ((o == 0) & (lit == 3)).mean():.2f}, by piece {100.0 * ((o == 0) & (lit != 3)).mean():.2f}; L by king {100.0 * ((o == 1) & (lit == 3)).mean():.2f}, by piece {100.0 * ((o == 1) & (lit != 3)).mean():.2f}]")
                    if part == "test" and name.startswith("best"):
                        # paired difference against ours as played: the same resampled test games for both, our books resampled too
                        b = base[us]
                        own = len([r for r in best if r["name"] == name and r["white"] == us][0]["book"])
                        ours = Table(b, us, own)
                        assert (b["game_id"] == d["game_id"]).all()
                        rng = np.random.default_rng(7)
                        ds = []
                        for _ in range(REPS):
                            c = resample_columns(rng, ours.groups, ours.shape[1])
                            ds.append(table.at(None, c)[2] - ours.at(resample_rows(rng, ours.shape[0]), c)[2])
                        point = p[2] - ours.at()[2]
                        diffs[(name, us)] = (point, np.array(ds))
                        say(f"      minus ours as played ({own} own moves): W-L {point:+.2f} per 100 {interval(ds)}")
        for name in sorted({k[0] for k in diffs}):
            if (name, True) in diffs and (name, False) in diffs:
                point = (diffs[(name, True)][0] + diffs[(name, False)][0]) / 2
                ds = (diffs[(name, True)][1] + diffs[(name, False)][1]) / 2
                say(f"   {name}: both colours, designed minus ours as played on the test half: {point:+.2f} per 100 {interval(ds)}  -> mark (+5) {'MET' if point >= 5 else 'NOT met'}")
        say()
        say("== 5. Per opponent team on the test half (W / L / W-L per 100, n games per book)")
        for us in (True, False):
            d = load(f"designed-test-{'white' if us else 'black'}.npz")
            names = [str(x) for x in d["book_name"]]
            i = [j for j, nm in enumerate(names) if nm.startswith("best")][0]
            own = len([r for r in best if r["name"] == names[i] and r["white"] == us][0]["book"])
            ours, mine = per_team(base[us], us, own), per_team(d, us, None, [i])
            say(f"-- as {'White' if us else 'Black'}: team | ours as played ({own} own moves) | {names[i]}")
            for team in NAMED + ["rest"]:
                a, b = ours[team], mine[team]
                say(f"   {team:20s} n={a[4]:4d} | W {a[0]:5.2f} L {a[1]:5.2f} W-L {a[2]:+6.2f} | W {b[0]:5.2f} L {b[1]:5.2f} W-L {b[2]:+6.2f}")
            say(f"   every team, {names[i]} (W / L per 100 of its {int((d['team'] == d['team'][0]).sum())} test games): " + "; ".join(
                f"{t} {100.0 * (d['outcome'][i][d['team'] == t] == 0).mean():.1f}/{100.0 * (d['outcome'][i][d['team'] == t] == 1).mean():.1f}" for t in sorted(set(d["team"].tolist()))))
    (HERE / "report.txt").write_text("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
